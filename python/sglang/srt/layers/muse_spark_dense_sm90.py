"""Hopper (sm90) kernels for Muse Spark's dense projections and FP32 router, used at the token counts where they
measured faster than SGLang's GEMMs on H200 (CUDA graphs, cold L2, as the layer runs them; plans in _PLANS). Other token
counts, shapes, dtypes and GPUs run stock. SGLANG_MUSE_SPARK_DENSE_GEMM=0 turns all of it off.

Shapes (one TP8 rank; caller):
  qkv_proj          x [m, 8192] @ W [2304, 8192]^T BF16    QKVOGateParallelLinear.forward
  o_proj            x [m, 1024] @ W [8192, 1024]^T BF16    OProjLinearMethod
  pre_expert_proj   x [m, 8192] @ W [4096, 8192]^T BF16    MuseSpark1xMoE._forward_experts
  post_expert_proj  x [m, 4096] @ W [1024, 4096]^T BF16    gemm_local (this rank's row slice)
  router            x [m, 8192] BF16 @ (hi + lo) [256, 8192]^T, FP32 out    MuseSpark1xRouter.forward_split2
                    x [m, 8192] FP32 @ W [256, 8192]^T FP32 (m <= 8)        MuseSpark1xRouter.forward_with

Kernels (the weights are read in place, row-major [N, K]: no repack, no second copy):
  wg_gemm        TMA + wgmma, warp-specialized, weight rows as M and tokens as N (swap-AB), K split over a cluster
                 sized to fill one wave, FP32 partials summed through DSMEM in rank order and rounded once to BF16 (as
                 cuBLAS rounds once). DUAL: the router's hi and lo into one FP32 accumulator. PAIR: pre_expert_proj
                 and the router (hi and lo tiles, added in FP32) in one grid.
  router_small   the router up to 32 tokens: mma.sync, K split over an 8-CTA cluster, weights staged by bulk copies.
  pooler_router  pre_expert_proj and the FP32 router (stock's FP32 F.linear products: FP32 FMAs on the FP32 input and
                 weight) in one launch, up to 8 tokens.
  lt_retile      qkv_proj at m 185..200, 210..216 and 231..256, o_proj at m 2048..16384 and pre_expert_proj at m
                 145..159 and 161..184, where they stay on cuBLAS: cuBLASLt's own non-split algo for the shape with
                 only its output tile (or cluster) changed: qkv 96x64 -> 80x64 (one wave of 116 CTAs instead of 96),
                 its 4x1 / 4x2 cluster picks -> 1x1, o -> 144x128 (custom option 2, 1x2 cluster), pre_expert_proj:
                 64x80 -> 128x40 1x1 at 145..159, the heuristic list's first custom-option-0 entry -> 128x64 at 161..184. A non-split algo sums
                 each output's K in one fixed order whatever its tile, so the result is bit-identical to F.linear.
Numerics: stock's products (the hi/lo pair is MuseSpark1xRouter._build_split2's, kept row-major), another summation
order, fixed, so the outputs are deterministic. Written for this patch; no third-party code.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

logger = logging.getLogger(__name__)

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
namespace cg = cooperative_groups;

// Internal linkage: two builds of this file in one process must not bind each other's template statics.
namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ------------------------------------------------------------------------------------------------------------------
// router_small: out[m, 256] FP32 = x[m, 8192] @ (hi + lo)^T for m <= 32 (TW 8-token tiles).
// Swap-AB mma.sync m16n8k16: 16 weight rows per CTA as M, tokens as N; K split over an 8-CTA cluster (1024 each) and
// the 8 warps of a CTA (128 each). The CTA's 16 hi and 16 lo row segments arrive by bulk async copies into padded smem
// rows (2 KB + 64 B: conflict-free 16-byte reads) while x is read into registers. k is permuted the same way for x
// and the weights inside each 32-wide chunk: thread (g = lane / 4, q = lane % 4) owns k 8q .. 8q+7, so one 16-byte
// read holds the fragments of both k16 steps. The 8 warps sum in smem, each CTA pushes its partials to the owning
// rank's smem, and the owner sums the 8 ranks in rank order. The push waits on a split cluster barrier armed at the
// start, so no CTA writes into a peer's smem before the peer runs.
constexpr int R_N = 256, R_K = 8192, R_CL = 8, R_KCTA = R_K / R_CL, R_CPW = R_KCTA / 32 / 8;
constexpr int R_STRIDE = R_KCTA + 32;          // bf16 per smem row (2 KB + 64 B)
constexpr int R_TILE = 16 * R_STRIDE * 2;      // bytes per 16-row tile; hi then lo
constexpr int R_SMEM = 2 * R_TILE;

template <int TW>
__global__ void __cluster_dims__(R_CL, 1, 1) __launch_bounds__(256)
router_small(const __nv_bfloat16* __restrict__ hi, const __nv_bfloat16* __restrict__ lo,
             const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int m) {
  constexpr int MT = TW * 8, PER = MT * 2;  // PER: tile elements each rank finishes
  extern __shared__ __align__(128) unsigned char rsm[];
  __shared__ float part[8][MT * 17];
  __shared__ float red[R_CL][PER];
  __shared__ __align__(8) uint64_t bar;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, q = lane % 4;
  const int kl = warp * (R_CPW * 32) + 8 * q;  // k within the CTA's slice
  const uint32_t bb = smem_u32(&bar);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bb) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // This CTA has started; the wait before the DSMEM push makes sure every target CTA has too.
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 0) {
    if (lane == 0)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                   :: "r"(bb), "r"(32 * R_KCTA * 2) : "memory");
    __syncwarp();
    const int r = lane & 15, h = lane >> 4;
    const __nv_bfloat16* src = (h ? lo : hi) + (size_t)(blockIdx.y * 16 + r) * R_K + rank * R_KCTA;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(rsm) + h * R_TILE + r * R_STRIDE * 2), "l"(src), "r"(R_KCTA * 2), "r"(bb) : "memory");
  }
  uint4 b[R_CPW][TW];  // x B fragments [chunk][token tile]
#pragma unroll
  for (int c = 0; c < R_CPW; c++)
#pragma unroll
    for (int t = 0; t < TW; t++) {
      const int tok = t * 8 + g;
      b[c][t] = tok < m ? ldg_nc(x + (size_t)tok * R_K + rank * R_KCTA + kl + c * 32) : make_uint4(0, 0, 0, 0);
    }
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra W_%=;\n}"
               :: "r"(bb) : "memory");
  float acc[TW][4];
#pragma unroll
  for (int t = 0; t < TW; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
#pragma unroll
  for (int c = 0; c < R_CPW; c++)
#pragma unroll
    for (int h = 0; h < 2; h++) {  // A fragments read per chunk (all at once spills at TW = 4)
      const uint4* p = reinterpret_cast<const uint4*>(rsm + h * R_TILE + (g * R_STRIDE + kl + c * 32) * 2);
      const uint4 u = p[0], v = p[R_STRIDE];  // rows g, g + 8
#pragma unroll
      for (int t = 0; t < TW; t++) {
        const uint4& bx = b[c][t];
        mma16816(acc[t], u.x, v.x, u.y, v.y, bx.x, bx.y);  // step 0: k 8q .. 8q+3
        mma16816(acc[t], u.z, v.z, u.w, v.w, bx.z, bx.w);  // step 1: k 8q+4 .. 8q+7
      }
    }
  // C fragment: c0 (row g, token 2q), c1 (row g, token 2q+1), c2 (row g+8, token 2q), c3 (row g+8, token 2q+1).
#pragma unroll
  for (int t = 0; t < TW; t++) {
    const int tok = t * 8 + 2 * q;
    part[warp][tok * 17 + g] = acc[t][0];
    part[warp][(tok + 1) * 17 + g] = acc[t][1];
    part[warp][tok * 17 + g + 8] = acc[t][2];
    part[warp][(tok + 1) * 17 + g + 8] = acc[t][3];
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // all ranks have started: their smem is live
  for (int e = threadIdx.x; e < MT * 16; e += 256) {  // e = token * 16 + row
    float s = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; wi++) s += part[wi][(e / 16) * 17 + e % 16];
    *cluster.map_shared_rank(&red[rank][e % PER], e / PER) = s;
  }
  cluster.sync();
  for (int e = threadIdx.x; e < PER; e += 256) {
    float s = 0.f;
#pragma unroll
    for (int src = 0; src < R_CL; src++) s += red[src][e];
    const int eg = rank * PER + e, tok = eg / 16;
    if (tok < m) out[(size_t)tok * R_N + blockIdx.y * 16 + eg % 16] = s;
  }
}

// ------------------------------------------------------------------------------------------------------------------
// wg_gemm: out[m, N] = x[m, K] @ W[N, K]^T (DUAL: @ (W + W2)^T, FP32 out) with TMA + wgmma.
// CTA tile: BM = 64 * MB * NCW weight rows x BN tokens; grid (S, N / BM, ceil(m / BN)), cluster (S, 1, 1): the S CTAs
// split the 64-wide K blocks, leave FP32 partials in their idle smem ring, and each finishes 1/S of the tile from all
// S partials in rank order. Tokens >= m are never stored.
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
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1,
                                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {  // K-major, 128B swizzle, 8-row groups 1024 B apart
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(addr), "r"(rank));
  return ra;
}
__device__ __forceinline__ float4 ld_dsmem(uint32_t ra) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(ra));
  return v;
}
template <int BN> __device__ __forceinline__ void wgmma_bn(float* d, uint64_t da, uint64_t db);
WGMMA_FNS

// DEEP (qkv_proj at m <= 32, behind the boundary norm): a 16-stage ring of which only the first 12 stages' weights go
// out before griddepcontrol.wait. The deeper ring keeps the weights streaming past the norm; holding 4 stages back
// keeps the norm's own loads from queueing behind the weight flood (16 of 16 before the wait: no gain).
template <int BN, int MB, int NCW, bool DUAL, bool DEEP = false> struct Cfg {
  static constexpr int BM = 64 * MB * NCW;              // weight rows per CTA
  static constexpr int WB1 = BM * 128;                   // one weight tile per stage (64 k)
  static constexpr int WB = WB1 * (DUAL ? 2 : 1);
  static constexpr int SB = WB + BN * 128;               // + the x tile
  static constexpr int ST0 = (200 * 1024) / SB;
  static constexpr int ST = ST0 > (DEEP ? 16 : 8) ? (DEEP ? 16 : 8) : ST0;  // ring stages
  static constexpr int PW = DEEP ? 12 : ST;               // stages whose weights load before griddepcontrol.wait
  static constexpr int PS = BM + 4;                      // partial tile [token][row] row stride (floats)
  static_assert(BN * PS * 4 <= ST * SB, "the partial tile must fit in the ring");
  static constexpr int SMEM = ST * SB + 1024 + 2 * ST * 8;
  static constexpr int THREADS = 128 * (1 + NCW);
};

template <int BM, int PS, int S, bool F32>
__device__ __forceinline__ void finish(const float* part, void* __restrict__ out, int mv, int N, int row0, int tok0,
                                       int rank, int tid, int nthr) {
  constexpr int R4 = BM / 4;
  const int E = mv * R4, e0 = E * rank / S, e1 = E * (rank + 1) / S;
  const uint32_t pbase = smem_u32(part);
  uint32_t rb[S];
#pragma unroll
  for (int q = 0; q < S; ++q) rb[q] = S == 1 ? pbase : mapa(pbase, q);
  for (int e = e0 + tid; e < e1; e += nthr) {
    const int tok = e / R4, n4 = e % R4;
    const uint32_t off = (uint32_t)(tok * PS + n4 * 4) * 4;
    float4 v[S];
#pragma unroll
    for (int q = 0; q < S; ++q)
      v[q] = S == 1 ? *reinterpret_cast<const float4*>(part + tok * PS + n4 * 4) : ld_dsmem(rb[q] + off);
    float4 a = v[0];
#pragma unroll
    for (int q = 1; q < S; ++q) { a.x += v[q].x; a.y += v[q].y; a.z += v[q].z; a.w += v[q].w; }
    const size_t o = (size_t)(tok0 + tok) * N + row0 + n4 * 4;
    if (F32) {
      *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + o) = a;
    } else {
      __nv_bfloat162 l2 = __floats2bfloat162_rn(a.x, a.y), h2 = __floats2bfloat162_rn(a.z, a.w);
      *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&l2), *reinterpret_cast<uint32_t*>(&h2));
    }
  }
}

// A router tile's finish: (sum of the ranks' hi partials) + (sum of their lo partials), as forward_split2 adds its
// two FP32 GEMMs. Rows n and n + BM / 2 of the tile are expert rrow0 + n's hi and lo.
template <int BM, int PS, int S>
__device__ __forceinline__ void finish_hl(const float* part, float* __restrict__ out, int mv, int rrow0, int tok0,
                                          int rank, int tid, int nthr) {
  constexpr int H = BM / 2, R4 = H / 4, NE = 256;
  const int E = mv * R4, e0 = E * rank / S, e1 = E * (rank + 1) / S;
  const uint32_t pbase = smem_u32(part);
  uint32_t rb[S];
#pragma unroll
  for (int q = 0; q < S; ++q) rb[q] = S == 1 ? pbase : mapa(pbase, q);
  for (int e = e0 + tid; e < e1; e += nthr) {
    const int tok = e / R4, n4 = e % R4;
    const uint32_t off = (uint32_t)(tok * PS + n4 * 4) * 4, offl = off + H * 4;
    float4 h = make_float4(0.f, 0.f, 0.f, 0.f), l = h;
#pragma unroll
    for (int q = 0; q < S; ++q) {
      const float4 a = S == 1 ? *reinterpret_cast<const float4*>(part + tok * PS + n4 * 4) : ld_dsmem(rb[q] + off);
      const float4 b = S == 1 ? *reinterpret_cast<const float4*>(part + tok * PS + H + n4 * 4) : ld_dsmem(rb[q] + offl);
      if (q == 0) { h = a; l = b; }
      else { h.x += a.x; h.y += a.y; h.z += a.z; h.w += a.w; l.x += b.x; l.y += b.y; l.z += b.z; l.w += b.w; }
    }
    *reinterpret_cast<float4*>(out + (size_t)(tok0 + tok) * NE + rrow0 + n4 * 4) =
        make_float4(h.x + l.x, h.y + l.y, h.z + l.z, h.w + l.w);
  }
}

template <int BN, int MB, int NCW, bool DUAL, bool PAIR, bool DEEP>
__global__ void __launch_bounds__(128 * (1 + NCW), 1)
wg_gemm(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tw2,
        const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap txt, void* __restrict__ out, int m,
        int N, int KB, int tail_rows, int pdl, const __grid_constant__ CUtensorMap tlo, float* __restrict__ logits,
        int ny1) {
  using C = Cfg<BN, MB, NCW, DUAL, DEEP>;
  constexpr int BM = C::BM, ST = C::ST, SB = C::SB, PS = C::PS, NT = 128 * NCW;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + ST * SB);
  uint64_t* empty = full + ST;
  const int tid = threadIdx.x, wgi = tid / 128;
  const int S = gridDim.x, rank = blockIdx.x;
  const int row0 = blockIdx.y * BM, tok0 = blockIdx.z * BN;
  // PAIR: tiles from ny1 on are router tiles (BM / 2 rows of hi, then the same rows of lo).
  const bool rt = PAIR && (int)blockIdx.y >= ny1;  // compiled out of the plain instantiations
  const int rrow0 = ((int)blockIdx.y - ny1) * (BM / 2);
  const CUtensorMap* wa = rt ? &tw2 : &tw;  // selected, not branched: a branch here cost 2-5% in the pair launch
  const CUtensorMap* wb = rt ? &tlo : &tw;
  const int ra = rt ? rrow0 : row0, rb = rt ? rrow0 : row0 + BM / 2;
  const int kb0 = KB * rank / S, kb1 = KB * (rank + 1) / S;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(smem_u32(full + s), 1); mbar_init(smem_u32(empty + s), NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // A ragged last token tile loads only its rows (rounded up to 8) through its own map: TMA's zero fill is slow
  // (m = 64 on a 128-token tile took 1.3-1.6x as long as m = 128). The rows past them hold stale smem, never stored.
  const bool tail = tail_rows > 0 && blockIdx.z == gridDim.z - 1;
  const CUtensorMap* txp = tail ? &txt : &tx;
  const uint32_t sbytes = C::WB + (tail ? tail_rows : BN) * 128;
  uint64_t pol_w, pol_x;
  int ps = 0, pkb = kb0;  // the producer's ring slot, next k block, and phase
  uint32_t pph = 0;
  if (tid == 0) {  // the first ring fill goes out before the CTA-wide sync and the register hand-off
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    // With PDL, the first ring fill's weights (independent of the previous kernel) stream before griddepcontrol.wait,
    // the activations after it. Nothing is read from the previous kernel or written before the wait.
    if (pdl) {
      int k = pkb;
      for (int q = ps; k < kb1 && q < C::PW; ++k, ++q) {
        const uint32_t fb = smem_u32(full + q), dst = smem_u32(smem + q * SB);
        mbar_expect_tx(fb, sbytes);
        if constexpr (PAIR) {
          tma_load(dst, wa, fb, k * 64, ra, pol_w);
          tma_load(dst + BM / 2 * 128, wb, fb, k * 64, rb, pol_w);
        } else {
          tma_load(dst, &tw, fb, k * 64, row0, pol_w);
          if (DUAL) tma_load(dst + C::WB1, &tw2, fb, k * 64, row0, pol_w);
        }
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (; pkb < k; ++pkb, ++ps)
        tma_load(smem_u32(smem + ps * SB) + C::WB, txp, smem_u32(full + ps), pkb * 64, tok0, pol_x);
    }
    for (; pkb < kb1 && ps < ST; ++pkb, ++ps) {
      const uint32_t fb = smem_u32(full + ps), dst = smem_u32(smem + ps * SB);
      mbar_expect_tx(fb, sbytes);
      if constexpr (PAIR) {  // every tile as two BM / 2-row boxes: pooler rows, or router hi then lo rows
        tma_load(dst, wa, fb, pkb * 64, ra, pol_w);
        tma_load(dst + BM / 2 * 128, wb, fb, pkb * 64, rb, pol_w);
      } else {
        tma_load(dst, &tw, fb, pkb * 64, row0, pol_w);
        if (DUAL) tma_load(dst + C::WB1, &tw2, fb, pkb * 64, row0, pol_w);
      }
      tma_load(dst + C::WB, txp, fb, pkb * 64, tok0, pol_x);
    }
    if (ps == ST) { ps = 0; pph = 1; }
  }
  __syncthreads();
  if (wgi == 0) {  // producer warpgroup: one thread issues the TMA loads
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (tid == 0) {
      for (; pkb < kb1; ++pkb) {
        mbar_wait(smem_u32(empty + ps), pph ^ 1);
        const uint32_t fb = smem_u32(full + ps), dst = smem_u32(smem + ps * SB);
        mbar_expect_tx(fb, sbytes);
        if constexpr (PAIR) {  // every tile as two BM / 2-row boxes: pooler rows, or router hi then lo rows
          tma_load(dst, wa, fb, pkb * 64, ra, pol_w);
          tma_load(dst + BM / 2 * 128, wb, fb, pkb * 64, rb, pol_w);
        } else {
          tma_load(dst, &tw, fb, pkb * 64, row0, pol_w);
          if (DUAL) tma_load(dst + C::WB1, &tw2, fb, pkb * 64, row0, pol_w);
        }
        tma_load(dst + C::WB, txp, fb, pkb * 64, tok0, pol_x);
        if (++ps == ST) { ps = 0; pph ^= 1; }
      }
    }
    if (S > 1) { cluster_sync(); cluster_sync(); }
    return;
  }
  constexpr int CREG = NCW <= 2 ? 232 : 152;  // the registers the producer gave up (64K per SM, one CTA)
  static_assert(NCW <= 3, "4 consumer warpgroups do not fit the register file");
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CREG));
  const int cw = wgi - 1, lane = tid % 32, ct = tid - 128;
  float acc[MB][BN / 2];
#pragma unroll
  for (int i = 0; i < MB; ++i)
#pragma unroll
    for (int j = 0; j < BN / 2; ++j) acc[i][j] = 0.f;
  int s = 0, prev = -1; uint32_t ph = 0;
  for (int kb = kb0; kb < kb1; ++kb) {
    mbar_wait(smem_u32(full + s), ph);
    const uint32_t a0 = smem_u32(smem + s * SB) + cw * (MB * 64 * 128), b0 = smem_u32(smem + s * SB) + C::WB;
#pragma unroll
    for (int i = 0; i < MB; ++i)
#pragma unroll
      for (int j = 0; j < BN / 2; ++j) fence_reg(acc[i][j]);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t db = desc_sw128(b0 + kk * 32);
#pragma unroll
      for (int i = 0; i < MB; ++i) {
        wgmma_bn<BN>(acc[i], desc_sw128(a0 + i * 64 * 128 + kk * 32), db);
        if (DUAL) wgmma_bn<BN>(acc[i], desc_sw128(a0 + C::WB1 + i * 64 * 128 + kk * 32), db);
      }
    }
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int i = 0; i < MB; ++i)
#pragma unroll
      for (int j = 0; j < BN / 2; ++j) fence_reg(acc[i][j]);
    if (prev >= 0 && (tid % 128) == 0) mbar_arrive(smem_u32(empty + prev));
    prev = s;
    if (++s == ST) { s = 0; ph ^= 1; }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < MB; ++i)
#pragma unroll
    for (int j = 0; j < BN / 2; ++j) fence_reg(acc[i][j]);
  asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");  // every consumer is past the ring: reuse it
  float* part = reinterpret_cast<float*>(smem);
  const int warp = (tid % 128) / 32;
  // m64nN accumulator: row warp*16 + lane/4 (+8), token 8c + 2*(lane%4) (+1).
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
  if (S > 1) cluster_sync(); else asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
  const int mv = min(m - tok0, BN);
  switch (S) {
#define F(SS) \
  case SS: \
    if (rt) finish_hl<BM, PS, SS>(part, logits, mv, rrow0, tok0, rank, ct, NT); \
    else finish<BM, PS, SS, DUAL>(part, out, mv, N, row0, tok0, rank, ct, NT); \
    break;
    F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8)
#undef F
  }
  if (S > 1) cluster_sync();
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn = nullptr;
// 64-wide boxes of box_rows rows: BF16 with the 128B swizzle, or (fp32) FP32 unswizzled (256-byte rows).
static CUtensorMap make_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, bool fp32 = false) {
  if (!encode_fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) ==
                cudaSuccess && p);
    encode_fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * (fp32 ? 4 : 2)};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = encode_fn(&mp, fp32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                         const_cast<void*>(ptr), dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                         fp32 ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_128B,
                         CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return mp;
}

// The split S: as many CTAs as fit in one wave of S-CTA clusters (on H200, 30 clusters of 4 fit but 66 of 2).
template <typename K>
static int pick_split(K kernel, int smem, int threads, int tiles, int kb) {
  static int cap[9] = {0};
  if (!cap[1]) {
    for (int s = 1; s <= 8; ++s) {
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(s, 1, 1); cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = smem;
      cudaLaunchAttribute a[1];
      a[0].id = cudaLaunchAttributeClusterDimension;
      a[0].val.clusterDim.x = s; a[0].val.clusterDim.y = 1; a[0].val.clusterDim.z = 1;
      cfg.attrs = a; cfg.numAttrs = 1;
      int n = 0;
      cap[s] = cudaOccupancyMaxActiveClusters(&n, (void*)kernel, &cfg) == cudaSuccess ? n : 0;
    }
    cap[1] = cap[1] > 0 ? cap[1] : 1;
  }
  int best = 1;
  for (int s = 2; s <= 8 && s <= kb / 2; ++s)
    if (tiles <= cap[s] && tiles * s > tiles * best) best = s;
  return best;
}

template <int BN, int MB, int NCW, bool DUAL, bool PAIR = false, bool DEEP = false>
void gemm_launch(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& w2, torch::Tensor& out,
                 cudaStream_t st, int pdl, const torch::Tensor* lo = nullptr, torch::Tensor* logits = nullptr) {
  using C = Cfg<BN, MB, NCW, DUAL, DEEP>;
  auto kernel = wg_gemm<BN, MB, NCW, DUAL, PAIR, DEEP>;
  const int m = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(N % C::BM == 0 && K % 64 == 0, "wg_gemm: N must be a multiple of ", C::BM, " and K of 64");
  static bool init = false;
  if (!init) {
    TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess);
    init = true;
  }
  const int ny1 = N / C::BM, nyr = logits ? 2 * (int)w2.size(0) / C::BM : 0;  // pooler row tiles, router row tiles
  TORCH_CHECK(PAIR == (logits != nullptr) && (!PAIR || (!DUAL && (int)w2.size(0) % (C::BM / 2) == 0)));
  const int tiles = (ny1 + nyr) * ((m + BN - 1) / BN);
  const int S = pick_split(kernel, C::SMEM, C::THREADS, tiles, K / 64);
  const CUtensorMap tx = make_map(x.data_ptr(), m, K, BN);
  const int rem = m % BN, tail_rows = rem ? (rem + 7) / 8 * 8 : 0;
  const CUtensorMap txt = rem ? make_map(x.data_ptr(), m, K, tail_rows) : tx;
  const CUtensorMap tw = make_map(w.data_ptr(), N, K, PAIR ? C::BM / 2 : C::BM);
  const CUtensorMap tw2 = DUAL ? make_map(w2.data_ptr(), N, K, C::BM)
                         : logits ? make_map(w2.data_ptr(), w2.size(0), K, C::BM / 2) : tw;
  const CUtensorMap tlo = logits ? make_map(lo->data_ptr(), lo->size(0), K, C::BM / 2) : tw;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S, ny1 + nyr, (m + BN - 1) / BN);
  cfg.blockDim = dim3(C::THREADS);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = S; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = pdl ? 2 : 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, tw, tw2, tx, txt, out.data_ptr(), m, N, K / 64, tail_rows,
                                           pdl, tlo, logits ? logits->data_ptr<float>() : nullptr, ny1);
  TORCH_CHECK(e == cudaSuccess, "wg_gemm launch: ", cudaGetErrorString(e));
}

// ------------------------------------------------------------------------------------------------------------------
// The FP32 router's warp sums (pooler_router): a butterfly reduce-scatter over the lanes.
__device__ __forceinline__ float shfl_bfly(float v, int s) {
  float r;
  asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(s));
  return r;
}

// One reduce-scatter step over lane bit S with CNT live values: the lane keeps the half its bit selects.
template <int CNT, int S, int V>
__device__ __forceinline__ void bfly(float (&v)[V], int lane) {
  if constexpr (S >= 1) {
    if constexpr (CNT > 1) {
      constexpr int H = CNT / 2;
      const bool up = lane & S;
#pragma unroll
      for (int i = 0; i < H; i++) {
        const float send = up ? v[i] : v[i + H], keep = up ? v[i + H] : v[i];
        v[i] = keep + shfl_bfly(send, S);
      }
      bfly<H, S / 2>(v, lane);
    } else {
      v[0] += shfl_bfly(v[0], S);
      bfly<CNT, S / 2>(v, lane);
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------
// pooler_router: for m <= 8, pre_expert_proj and the FP32 router in one launch (otherwise two kernels on two streams):
//   out[m, 4096] BF16 = x[m, 8192] BF16 @ W[4096, 8192]^T     (mma.sync, FP32 accumulate, rounded once)
//   logits[m, 256] FP32 = xf[m, 8192] FP32 @ Wr[256, 8192]^T   (stock FP32 F.linear's products, a fixed order)
// 128 CTAs (one per SM), each with 32 pooler rows and 2 router rows. The WK warps split K; each is its own TMA producer
// over an NS-stage ring whose stage is one 64-wide k chunk of the four operands (x rows >= m zero-filled). Pooler:
// thread (g = lane / 4, t = lane % 4) reads the swizzled 16-byte chunks 2t and 2t+1 of rows g and g+8, the same k
// order for x, so each chunk is the A and B fragment of two m16n8k16 steps; warps sum in warp order. Router:
// The router sums K in 8 ranks of 1024 and those in 8 groups of 128 (a thread: 4 k by FMA); a 128-wide group is two
// chunks here (lanes 0-15 the first, 16-31 the second); the butterfly runs after the second, the groups of a rank
// accumulate in group order into gacc, the ranks in smem.
constexpr int PR_ROWS = 32, PR_RROWS = 2, PR_WB = PR_ROWS * 128, PR_XB = 8 * 128, PR_RWB = PR_RROWS * 256,
              PR_RXB = 8 * 256, PR_TX = PR_WB + PR_XB + PR_RWB + PR_RXB;
constexpr int PR_SB = (PR_TX + 1023) / 1024 * 1024;  // stage stride: the swizzled boxes need 1024-byte alignment

template <int WK, int NS>
__global__ void __launch_bounds__(32 * WK)
pooler_router(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx,
              const __grid_constant__ CUtensorMap trw, const __grid_constant__ CUtensorMap trx,
              __nv_bfloat16* __restrict__ out, float* __restrict__ logits, int m, int N, int K, int pdl) {
  extern __shared__ __align__(1024) uint8_t psm[];
  __shared__ float red[WK][PR_ROWS][8];
  __shared__ float rpart[8][PR_RROWS * 8];  // router partial per 1024-wide K rank
  __shared__ __align__(8) uint64_t bar[WK][NS];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int row0 = blockIdx.x * PR_ROWS, rrow0 = blockIdx.x * PR_RROWS;
  const int kbeg = warp * (K / WK), nch = K / WK / 64;
  const uint32_t sbase = smem_u32(psm), base = (sbase + 1023u & ~1023u) + warp * NS * PR_SB;
  const uint32_t b0 = smem_u32(&bar[warp][0]);
  uint64_t pol_w, pol_x;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
  if (lane == 0) {
    for (int s = 0; s < NS; s++) mbar_init(b0 + 8 * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncwarp();
  auto issue_w = [&](int c, int s) {  // lane 0 only: the stage's weights (they never depend on the previous kernel)
    const uint32_t st = base + s * PR_SB, b = b0 + 8 * s;
    const int k = kbeg + c * 64;
    mbar_expect_tx(b, PR_TX);
    tma_load(st, &tw, b, k, row0, pol_w);
    tma_load(st + PR_WB + PR_XB, &trw, b, k, rrow0, pol_w);
  };
  auto issue_x = [&](int c, int s) {  // lane 0 only: the stage's activations
    const uint32_t st = base + s * PR_SB, b = b0 + 8 * s;
    const int k = kbeg + c * 64;
    tma_load(st + PR_WB, &tx, b, k, 0, pol_x);
    tma_load(st + PR_WB + PR_XB + PR_RWB, &trx, b, k, 0, pol_x);
  };
  auto issue = [&](int c, int s) { issue_w(c, s); issue_x(c, s); };
  if (lane == 0)
    for (int s = 0; s < NS - 1 && s < nch; s++) issue_w(s, s);
  // Launched with PDL, the first weight stages stream while the previous kernel (the boundary norm that writes x and
  // xf) finishes; every thread waits for it before anything reads x or writes an output.
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (lane == 0)
    for (int s = 0; s < NS - 1 && s < nch; s++) issue_x(s, s);
  float acc[2][4] = {}, sv[PR_RROWS * 8], gacc = 0.f;  // sv[row * 8 + token]: this lane's 4-k term of the group
  // After the butterfly reduce-scatter (bfly) of 16 values, the lane holds value rbase (lanes l, l ^ 1 both).
  const int rbase = (lane & 16 ? 8 : 0) + (lane & 8 ? 4 : 0) + (lane & 4 ? 2 : 0) + (lane & 2 ? 1 : 0);
  const uint32_t o0 = ((2 * t) ^ g) * 16, o1 = ((2 * t + 1) ^ g) * 16;  // swizzled chunks 2t, 2t+1 (row & 7 == g)
  int s = 0;
  uint32_t ph = 0;
  for (int c = 0; c < nch; c++) {
    mbar_wait(b0 + 8 * s, ph);
    const uint32_t st = base + s * PR_SB;
    const uint8_t* sp = psm + (st - sbase);
    uint4 a[2][2][2], bx[2];  // [16-row tile][row g, g+8][chunk 2t, 2t+1]
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        a[r][h][0] = *reinterpret_cast<const uint4*>(sp + (r * 16 + h * 8 + g) * 128 + o0);
        a[r][h][1] = *reinterpret_cast<const uint4*>(sp + (r * 16 + h * 8 + g) * 128 + o1);
      }
    bx[0] = *reinterpret_cast<const uint4*>(sp + PR_WB + g * 128 + o0);
    bx[1] = *reinterpret_cast<const uint4*>(sp + PR_WB + g * 128 + o1);
    const float* rp = reinterpret_cast<const float*>(sp + PR_WB + PR_XB);
    const int par = c & 1, ko = 4 * lane - 64 * par;  // this lane's 4 k of the chunk, if (lane >> 4) == par
    const bool rown = (lane >> 4) == par;
    float4 rw[PR_RROWS], rx[8];
#pragma unroll
    for (int r = 0; r < PR_RROWS; r++)
      rw[r] = rown ? *reinterpret_cast<const float4*>(rp + r * 64 + ko) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < 8; q++)
      rx[q] = rown && q < m ? *reinterpret_cast<const float4*>(rp + PR_RROWS * 64 + q * 64 + ko)
                            : make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();  // every lane has read stage s - 1 (refilled next) and s
    if (lane == 0 && c + NS - 1 < nch) issue(c + NS - 1, s == 0 ? NS - 1 : s - 1);
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        mma16816(acc[r], a[r][0][j].x, a[r][1][j].x, a[r][0][j].y, a[r][1][j].y, bx[j].x, bx[j].y);
        mma16816(acc[r], a[r][0][j].z, a[r][1][j].z, a[r][0][j].w, a[r][1][j].w, bx[j].z, bx[j].w);
      }
    if (rown) {
#pragma unroll
      for (int r = 0; r < PR_RROWS; r++)
#pragma unroll
        for (int q = 0; q < 8; q++) {
          float v = rw[r].x * rx[q].x;
          v = fmaf(rw[r].y, rx[q].y, v);
          v = fmaf(rw[r].z, rx[q].z, v);
          sv[r * 8 + q] = fmaf(rw[r].w, rx[q].w, v);
        }
    }
    if (par) {  // group (r, w) complete: its 32-lane butterfly sum, then the group-order sum
      float v[PR_RROWS * 8];
#pragma unroll
      for (int i = 0; i < PR_RROWS * 8; i++) v[i] = sv[i];
      bfly<PR_RROWS * 8, 16>(v, lane);
      gacc += v[0];
      if ((c >> 1) % 8 == 7) {  // the 8 warps of this rank are in: store it, start the next
        if (!(lane & 1)) rpart[(kbeg + c * 64) / 1024][rbase] = gacc;
        gacc = 0.f;
      }
    }
    if (++s == NS) { s = 0; ph ^= 1; }
  }
  // C fragment: c0 (row g, token 2t), c1 (row g, token 2t+1), c2 / c3 (row g+8).
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][r * 16 + g + (i / 2) * 8][2 * t + i % 2] = acc[r][i];
  __syncthreads();
  for (int e = threadIdx.x; e < PR_ROWS * 8; e += 32 * WK) {
    const int tok = e / PR_ROWS, row = e % PR_ROWS;
    if (tok >= m) continue;
    float v = red[0][row][tok];
#pragma unroll
    for (int q = 1; q < WK; q++) v += red[q][row][tok];
    out[(size_t)tok * N + row0 + row] = __float2bfloat16_rn(v);
  }
  if (threadIdx.x < PR_RROWS * 8 && threadIdx.x % 8 < m) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < 8; q++) v += rpart[q][threadIdx.x];
    logits[(size_t)(threadIdx.x % 8) * 256 + rrow0 + threadIdx.x / 8] = v;
  }
}

}  // namespace

torch::Tensor router_small_fwd(torch::Tensor x, torch::Tensor hi, torch::Tensor lo) {
  const int m = x.size(0);
  TORCH_CHECK(m <= 32 && x.size(1) == R_K && hi.size(0) == R_N && x.is_contiguous());
  const at::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty({m, R_N}, x.options().dtype(torch::kFloat32));
  if (m == 0) return out;
  auto st = at::cuda::getCurrentCUDAStream();
  const dim3 grid(R_CL, R_N / 16);
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto hp = reinterpret_cast<const __nv_bfloat16*>(hi.data_ptr());
  auto lp = reinterpret_cast<const __nv_bfloat16*>(lo.data_ptr());
  const int tw = (m + 7) / 8;
#define RS(TW) \
  if (tw == TW) { \
    static const bool init = \
        cudaFuncSetAttribute(router_small<TW>, cudaFuncAttributeMaxDynamicSharedMemorySize, R_SMEM) == cudaSuccess; \
    TORCH_CHECK(init, "router_small: smem attribute"); \
    router_small<TW><<<grid, 256, R_SMEM, st>>>(hp, lp, xp, out.data_ptr<float>(), m); \
  }
  RS(1) RS(2) RS(3) RS(4)
#undef RS
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "router_small launch: ", cudaGetErrorString(e));
  return out;
}

// The pre-expert projection and the router in one launch: out BF16 = x @ w^T, logits FP32 = x @ hi^T + x @ lo^T.
// pdl: launched with PDL (its first weight stages stream before griddepcontrol.wait).
std::vector<torch::Tensor> wg_pair_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor hi, torch::Tensor lo,
                                       int64_t cfg, int64_t pdl) {
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && hi.is_contiguous() && lo.is_contiguous() &&
              x.scalar_type() == torch::kBFloat16 && hi.size(0) == 256 && lo.size(0) == 256);
  const at::cuda::CUDAGuard guard(x.device());
  const int m = x.size(0), N = w.size(0);
  auto out = torch::empty({m, N}, x.options());
  auto logits = torch::empty({m, 256}, x.options().dtype(torch::kFloat32));
  if (m == 0) return {out, logits};
  auto st = at::cuda::getCurrentCUDAStream();
#define L(BN, MB, NCW) \
  if (cfg == BN * 100 + MB * 10 + NCW) { \
    gemm_launch<BN, MB, NCW, false, true>(x, w, hi, out, st, (int)pdl, &lo, &logits); \
    return {out, logits}; \
  }
  L(32, 2, 1) L(64, 1, 2) L(128, 1, 2) L(256, 1, 2)
#undef L
  TORCH_CHECK(false, "wg_pair: no config ", cfg);
  return {out, logits};
}

// One launch for pre_expert_proj and the FP32 router at m <= 8 (see pooler_router), with PDL.
std::vector<torch::Tensor> pooler_router_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor xf, torch::Tensor rw) {
  const int m = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(m >= 1 && m <= 8 && xf.size(0) == m && xf.size(1) == K && w.size(1) == K && rw.size(1) == K &&
              N % PR_ROWS == 0 && N / PR_ROWS * PR_RROWS == rw.size(0) && rw.size(0) == 256 &&
              K == 8192);  // the router's K split: 8 ranks of 1024
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && xf.is_contiguous() && rw.is_contiguous() &&
              x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16 &&
              xf.scalar_type() == torch::kFloat32 && rw.scalar_type() == torch::kFloat32);
  const at::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty({m, N}, x.options());
  auto logits = torch::empty({m, 256}, xf.options());
  constexpr int WK = 4, NS = 4, SMEM = WK * NS * PR_SB + 1024;  // 129 KB: one CTA per SM
  static const bool init =
      cudaFuncSetAttribute(pooler_router<WK, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess;
  TORCH_CHECK(init, "pooler_router: smem attribute");
  const CUtensorMap tw = make_map(w.data_ptr(), N, K, PR_ROWS);
  const CUtensorMap tx = make_map(x.data_ptr(), m, K, 8);
  const CUtensorMap trw = make_map(rw.data_ptr(), 256, K, PR_RROWS, true);
  const CUtensorMap trx = make_map(xf.data_ptr(), m, K, 8, true);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / PR_ROWS);
  cfg.blockDim = dim3(32 * WK);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, pooler_router<WK, NS>, tw, tx, trw, trx,
                                           reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), logits.data_ptr<float>(),
                                           m, N, K, 1);
  TORCH_CHECK(e == cudaSuccess, "pooler_router launch: ", cudaGetErrorString(e));
  return {out, logits};
}

// lt_retile: out[m, N] BF16 = x[m, K] @ W[N, K]^T through cuBLASLt: the heuristic's first algo for the shape, asked
// with cuBLAS's default 32 MiB workspace (its pick then times as F.linear does; at torch's 1 MiB Lt workspace it picks
// other tiles), used only if it is not split-K and `cfgs` (flat (from, to, custom, cluster) rules) has a rule whose
// `from` is its output tile (-1: any): then CUBLASLT_ALGO_CONFIG_TILE_ID is set to `to` (and CUSTOM_OPTION /
// CLUSTER_SHAPE_ID to `custom` / `cluster` unless -1), and AlgoCheck must accept it within torch's Lt workspace
// (split-K would change the K summation order; a non-split algo's order does not depend on the tile). cfgs starting
// with -2 pick from the heuristic's whole list instead (see lt_plan). Plans are cached per (device, m, N, K, cfgs).
// False: no plan (or a misaligned pointer); the caller runs stock.
struct LtPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulAlgo_t algo;
  bool ok = false;
};
static std::map<std::pair<std::tuple<int, int64_t, int64_t, int64_t>, std::vector<int64_t>>, LtPlan> g_lt_plans;

static LtPlan& lt_plan(cublasLtHandle_t h, int dev, int64_t m, int64_t n, int64_t k,
                       const std::vector<int64_t>& cfgs) {
  const auto key = std::make_pair(std::make_tuple(dev, m, n, k), cfgs);
  auto it = g_lt_plans.find(key);
  if (it != g_lt_plans.end()) return it->second;
  LtPlan p;
  const cublasStatus_t S = CUBLAS_STATUS_SUCCESS;
  cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
  // out^T [N, m] = W . x^T column-major: W is K x N (ld K), x is K x m (ld K), out is N x m (ld N).
  bool ok = cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == S &&
            cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)) == S &&
            cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn)) == S &&
            cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, k, n, k) == S &&
            cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k) == S &&
            cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, n, m, n) == S;
  cublasLtMatmulPreference_t pref = nullptr;
  size_t ws = size_t(32) << 20;
  ok = ok && cublasLtMatmulPreferenceCreate(&pref) == S &&
       cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == S;
  cublasLtMatmulHeuristicResult_t res, chk;
  int got = 0;
  if (ok && !cfgs.empty() && cfgs[0] == -2) {
    // Pick mode, cfgs = (-2, to, custom, cluster) groups: the first non-split entry of the heuristic's own list
    // (1 MiB, then 32 MiB workspace preference) whose CUSTOM_OPTION is `custom` (kept), with its TILE_ID and
    // CLUSTER_SHAPE_ID set to `to` / `cluster`; the first group AlgoCheck accepts within torch's Lt workspace wins.
    cublasLtMatmulHeuristicResult_t hs[16];
    const size_t pws[2] = {size_t(1) << 20, size_t(32) << 20};
    for (size_t r = 0; !p.ok && r + 4 <= cfgs.size() && cfgs[r] == -2; r += 4) {
      for (int pi = 0; pi < 2 && !p.ok; ++pi) {
        size_t pw = pws[pi];
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &pw, sizeof(pw)) != S ||
            cublasLtMatmulAlgoGetHeuristic(h, p.op, p.a, p.b, p.c, p.c, pref, 16, hs, &got) != S)
          continue;
        for (int i = 0; i < got; ++i) {
          uint32_t sk = 0, cu = 0;
          size_t w = 0;
          if (hs[i].state != S) continue;
          cublasLtMatmulAlgoConfigGetAttribute(&hs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &w);
          cublasLtMatmulAlgoConfigGetAttribute(&hs[i].algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu), &w);
          if (sk > 1 || cu != (uint32_t)cfgs[r + 2]) continue;
          uint32_t tl = (uint32_t)cfgs[r + 1];
          uint16_t cl = (uint16_t)cfgs[r + 3];
          p.algo = hs[i].algo;
          p.ok = cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tl, sizeof(tl)) == S &&
                 cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl,
                                                      sizeof(cl)) == S &&
                 cublasLtMatmulAlgoCheck(h, p.op, p.a, p.b, p.c, p.c, &p.algo, &chk) == S &&
                 chk.workspaceSize <= at::cuda::getCUDABlasLtWorkspaceSize();
          break;  // only the first entry with this custom option
        }
      }
    }
  } else if (ok && cublasLtMatmulAlgoGetHeuristic(h, p.op, p.a, p.b, p.c, p.c, pref, 1, &res, &got) == S && got > 0) {
    uint32_t sk = 0, base = 0;
    size_t w = 0, r = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &w);
    cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &base, sizeof(base), &w);
    while (r + 4 <= cfgs.size() && cfgs[r] >= 0 && cfgs[r] != (int64_t)base) r += 4;
    const int64_t custom = r + 4 <= cfgs.size() ? cfgs[r + 2] : -1, cluster = r + 4 <= cfgs.size() ? cfgs[r + 3] : -1;
    uint32_t tl = r + 4 <= cfgs.size() ? (uint32_t)cfgs[r + 1] : 0, cu = (uint32_t)custom;
    uint16_t cl = (uint16_t)cluster;
    p.algo = res.algo;
    p.ok = sk <= 1 && r + 4 <= cfgs.size() &&
           cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tl, sizeof(tl)) == S &&
           (custom < 0 ||
            cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu)) == S) &&
           (cluster < 0 ||
            cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl)) == S) &&
           cublasLtMatmulAlgoCheck(h, p.op, p.a, p.b, p.c, p.c, &p.algo, &chk) == S &&
           chk.workspaceSize <= at::cuda::getCUDABlasLtWorkspaceSize();
  }
  if (pref) cublasLtMatmulPreferenceDestroy(pref);
  if (!p.ok) {
    if (p.op) cublasLtMatmulDescDestroy(p.op);
    for (auto l : {p.a, p.b, p.c})
      if (l) cublasLtMatrixLayoutDestroy(l);
    p = LtPlan();
  }
  return g_lt_plans.emplace(key, p).first->second;
}

bool lt_retile_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor out, std::vector<int64_t> cfgs) {
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16 &&
              out.scalar_type() == torch::kBFloat16 && x.is_contiguous() && w.is_contiguous() && out.is_contiguous());
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(w.size(1) == k && out.size(0) == m && out.size(1) == n);
  // The heuristic's algos assume 256-byte aligned operands (the preference's default).
  if (m == 0 || ((uintptr_t)x.data_ptr() | (uintptr_t)w.data_ptr() | (uintptr_t)out.data_ptr()) % 256) return false;
  const at::cuda::CUDAGuard guard(x.device());
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  const LtPlan& p = lt_plan(h, x.get_device(), m, n, k, cfgs);
  if (!p.ok) return false;
  float one = 1.f, zero = 0.f;
  return cublasLtMatmul(h, p.op, &one, w.data_ptr(), p.a, x.data_ptr(), p.b, &zero, out.data_ptr(), p.c,
                        out.data_ptr(), p.c, &p.algo, at::cuda::getCUDABlasLtWorkspace(),
                        at::cuda::getCUDABlasLtWorkspaceSize(), at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS;
}

// The plans of every m in [m_lo, m_hi] for one (n, k, cfgs), made now (host only: cuBLASLt heuristic queries and
// AlgoCheck, no launch, so also safe inside a CUDA-graph capture) instead of at each m's first call; the same plans
// lt_retile_fwd would make (same key, same queries).
void lt_warm(int64_t dev, int64_t m_lo, int64_t m_hi, int64_t n, int64_t k, std::vector<int64_t> cfgs) {
  const at::cuda::CUDAGuard guard((c10::DeviceIndex)dev);
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  for (int64_t m = m_lo; m <= m_hi; ++m) lt_plan(h, (int)dev, m, n, k, cfgs);
}

// cfg = BN * 100 + MB * 10 + NCW (13211: 3211 with the DEEP ring). dual: out FP32 = x @ (w + w2)^T (the router);
// else BF16 out = x @ w^T. pdl: launched with PDL.
torch::Tensor wg_gemm_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor w2, int64_t cfg, bool dual, int64_t pdl) {
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && w2.is_contiguous() && x.scalar_type() == torch::kBFloat16);
  const at::cuda::CUDAGuard guard(x.device());
  const int m = x.size(0), N = w.size(0);
  auto out = torch::empty({m, N}, x.options().dtype(dual ? torch::kFloat32 : torch::kBFloat16));
  if (m == 0) return out;
  auto st = at::cuda::getCurrentCUDAStream();
#define L(BN, MB, NCW, D) \
  if (cfg == BN * 100 + MB * 10 + NCW && dual == D) { \
    gemm_launch<BN, MB, NCW, D>(x, w, D ? w2 : w, out, st, (int)pdl); \
    return out; \
  }
  L(32, 1, 1, false) L(128, 1, 1, false) L(256, 1, 1, false)
  if (cfg == 13211 && !dual) {  // 3211 with the DEEP ring (qkv_proj)
    gemm_launch<32, 1, 1, false, false, true>(x, w, w, out, st, (int)pdl);
    return out;
  }
  L(32, 1, 1, true) L(64, 1, 1, true) L(128, 1, 1, true) L(256, 1, 1, true)
#undef L
  TORCH_CHECK(false, "wg_gemm: no config ", cfg);
  return out;
}
"""


def _wgmma_fns(ns):
    """wgmma.m64nNk16 bf16 -> f32, A and B from shared memory (K-major, 128B swizzle), one per N."""
    out = []
    for n in ns:
        r = n // 2
        regs = ", ".join(f"%{i}" for i in range(r))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
        out.append(
            f"template <> __device__ __forceinline__ void wgmma_bn<{n}>(float* d, uint64_t da, uint64_t db) {{\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{r}, %{r + 1}, '
            f'1, 1, 1, 0, 0;"\n'
            f'               : {outs} : "l"(da), "l"(db));\n}}\n'
        )
    return "".join(out)


CPP_SRC = """
torch::Tensor router_small_fwd(torch::Tensor x, torch::Tensor hi, torch::Tensor lo);
std::vector<torch::Tensor> pooler_router_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor xf, torch::Tensor rw);
torch::Tensor wg_gemm_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor w2, int64_t cfg, bool dual, int64_t pdl);
std::vector<torch::Tensor> wg_pair_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor hi, torch::Tensor lo,
                                       int64_t cfg, int64_t pdl);
bool lt_retile_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor out, std::vector<int64_t> cfgs);
void lt_warm(int64_t dev, int64_t m_lo, int64_t m_hi, int64_t n, int64_t k, std::vector<int64_t> cfgs);
"""
_FUNCTIONS = ["router_small_fwd", "pooler_router_fwd", "wg_gemm_fwd", "wg_pair_fwd", "lt_retile_fwd", "lt_warm"]
_ext = None
_build_error: Optional[str] = None
_build_lock = threading.Lock()
_build_pool: Optional[ThreadPoolExecutor] = None


def _module():
    global _ext
    if _ext is not None:
        return _ext
    with _build_lock:  # start_builds() may be building it on another thread
        if _ext is None:
            from torch.utils.cpp_extension import load_inline

            cuda = CUDA_SRC.replace("WGMMA_FNS", _wgmma_fns([32, 64, 128, 256]))
            flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
            # the name hashes sources and flags (SGLang versions share torch's extension cache)
            digest = hashlib.sha1("\0".join([CPP_SRC, cuda, *_FUNCTIONS, *flags]).encode()).hexdigest()[:12]
            _ext = load_inline(
                f"sglang_muse_spark_dense_sm90_{digest}",
                cpp_sources=CPP_SRC,
                cuda_sources=cuda,
                functions=_FUNCTIONS,
                extra_ldflags=["-lcuda", "-lcublasLt"],
                extra_cuda_cflags=flags,
            )
    return _ext


def start_builds() -> None:
    """Start the build in the background (at model construction), so nvcc runs while the weights load; available()
    after the load waits for it."""
    global _build_pool
    if _build_pool is None and _ext is None:
        _build_pool = ThreadPoolExecutor(1, thread_name_prefix="muse_dense_sm90_build")
        _build_pool.submit(available)


def available() -> bool:
    """On (SGLANG_MUSE_SPARK_DENSE_GEMM), on an sm90 GPU, and built. The JIT build (cached on disk) runs on the first
    call; call this at load time, not inside a CUDA-graph capture. A failed build is logged once and remembered, so
    every call site keeps its stock path."""
    global _build_error
    if _ext is not None:
        return True
    if _build_error is not None or not envs.SGLANG_MUSE_SPARK_DENSE_GEMM.get():
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    try:
        _module()
    except Exception as e:  # any build failure: the stock GEMMs
        _build_error = f"{type(e).__name__}: {str(e).strip()[:500]}"
        logger.warning("Muse dense GEMMs on sm90 failed to build (%s); using the stock GEMMs.", _build_error)
        return False
    return True


# The dispatch: per call site, (m_min, m_max, cfg) token ranges where the kernel measured faster than stock (see the
# module docstring); any other m runs stock. wg_gemm cfg = BN * 100 + MB * 10 + NCW: BN tokens per tile,
# 64 * MB * NCW weight rows per CTA; 13211 = 3211 with the DEEP ring (16 stages, 12 before the PDL wait).
#  - BF16 projections, by weight shape, end where a second token tile would start (with two, the K split drops to 1
#    and cuBLAS is 2-3x faster). qkv 1.08-1.15x cuBLAS, the post-expert slice 1.23-1.31x, o_proj ties alone and wins
#    behind attention (PDL); the full post_expert_proj [8192, 4096] loses. pre_expert_proj alone only from m 97: it
#    runs beside the router (side stream), and below that the pair is faster with cuBLAS.
#  - "pair": pre_expert_proj + router (hi|lo) in one launch, vs the two on two streams: 1.01-1.03x at 20..32,
#    1.11-1.31x at 33..128, 1.16x at 185..256 (at 129..184 it loses to cuBLAS + DUAL; at 161..184 the pooler
#    then runs the "pooler" lt pick). "pair_fp32": pooler_router.
#  - "router": router_small (cfg 0) up to 32 tokens, then wg_gemm DUAL with the token tile grown with m: 1.18-1.39x
#    stock at 1025..2048. Past 2048 the K split falls to 1 as soon as 4 x ceil(m / BN) tiles exceed one wave of
#    2-CTA clusters, and a partial last wave of K-whole CTAs costs a whole wave, so DUAL runs only at the counts
#    where its grid fills the GPU (132 SMs): 25611 at 2049..2304 and 3073..4096 (K split 2-3), 12811 at 2305..3072
#    and 4097..4224 (one wave), 25611 at 6913..8448 (one wave, >= 112 of 132 CTAs) and 15105..16384 (two waves):
#    1.03-1.41x single-call vs stock (0.98-1.02x at 2305..2400, as before). At the other counts above 2048 it
#    measured 0.62-0.99x (4224 on 25611, 4225, 5000, 8449, 9000, 10000, 12000, 14000, 14337, 14500): stock.
#    The FP32 router alone (m <= 8 without pre_expert_proj, which Muse Spark always has) runs stock.
#  - ("lt", N, K): lt_retile's (from, to, custom, cluster) configs (CUBLASLT_MATMUL_TILE_*, CUSTOM_OPTION,
#    CUBLASLT_CLUSTER_SHAPE_*; -1: any / keep) where the shape stays on cuBLAS.
#    qkv_proj: 96x64 (27) -> 80x64 (134) while the 80-row tiles fit one wave (29 x ceil(m / 64) <= 132 CTAs, m <= 256):
#    1.04-1.06x at m 241..256, bit-identical; past one wave 80x64 is 0.70-0.85x, and at 217..224 (the other m where
#    the heuristic picks 96x64) its time is bimodal, 0.91-1.00x, so those m keep stock. Where the heuristic's own
#    non-split pick has a multi-CTA cluster that costs it a wave, the same algo with a 1x1 cluster (bit-identical):
#    64x64 4x1 at 185..192 1.05-1.14x, 64x72 4x1 at 210..216 1.06-1.15x, 64x80 4x1 at 231..240 1.00-1.12x; and at
#    193..200 its 128x40 4x2 (35 us, a cliff vs 21 us at 201) as 64x104 1x1: 1.42-1.70x. Not 201..209 (1.00x) or
#    225..230 (1.00x); 208 is split-K on stock, so no bit-identical retile exists there. o_proj prefill ("o"): whatever the
#    heuristic's tile, one of _O_LT_TILES, the one with the fewest waves x tile area (its padding and last-wave
#    quantization; the heuristic's own m-fitted tiles run fewer TF/s), bit-identical
#    (SGLANG_MUSE_SPARK_DENSE_O_LT=0: stock). Elsewhere cuBLAS keeps its tile.
_PLANS = {
    (2304, 8192): ((1, 32, 13211), (33, 128, 12811)),  # qkv_proj (13211: 3211 with the DEEP ring)
    (8192, 1024): ((1, 32, 3211),),  # o_proj
    (4096, 8192): ((97, 128, 12811), (185, 256, 25611)),  # pre_expert_proj
    (1024, 4096): ((1, 8, 3211),),  # post_expert_proj, this rank's slice (gemm_local)
    "pair": ((20, 32, 3221), (33, 64, 6412), (65, 128, 12812), (185, 256, 25612)),
    "pair_fp32": ((1, 8, 0),),
    "router": ((0, 32, 0), (33, 64, 3211), (65, 192, 6411), (193, 2048, 12811), (2049, 2304, 25611),
               (2305, 3072, 12811), (3073, 4096, 25611), (4097, 4224, 12811), (6913, 8448, 25611),
               (15105, 16384, 25611)),
    ("lt", 2304, 8192): (  # qkv_proj, from-tile rules: the heuristic's tile (and cluster) -> TILE_*, cluster 1x1 (2)
        (185, 192, (15, 15, -1, 2)),  # 64x64 4x1 -> 1x1
        (193, 200, (396, 320, -1, 2)),  # 128x40 4x2 -> 64x104 1x1
        (210, 216, (317, 317, -1, 2)),  # 64x72 4x1 -> 1x1
        (231, 240, (318, 318, -1, 2)),  # 64x80 4x1 -> 1x1
        (241, 256, (27, 134, -1, -1)),  # 96x64 -> 80x64
    ),
    ("lt", 8192, 1024): ((2048, 16384, "o"),),  # o_proj, _o_tile (O_LT)
    ("lt", 4096, 8192): (  # pre_expert_proj unpaired (the router beside it on the side stream)
        (145, 159, (318, 396, -1, 2)),  # the heuristic's 64x80 2x1 -> 128x40 1x1 (32 x 4 tiles, one wave)
        (161, 184, "pooler"),  # _POOLER_LT (POOLER_LT)
    ),
}
# pre_expert_proj at 145..159 (unpaired, between the pair's bands): the heuristic's 64x80 2x1 as 128x40 1x1,
# bit-identical: 1.26-1.37x alone, the front (with the router beside it) 1.27-1.41x stock vs 1.18-1.19x before; 144
# and 160 are split-K on stock (no bit-identical retile), 129..143 have no faster one (136: 0.86x).
# pre_expert_proj at 161..184 (unpaired: the router runs beside it on the side stream): lt_retile pick mode, the first
# non-split entry of cuBLASLt's own heuristic list with custom option 0, re-tiled to 128x64 (32 x 3 tiles), no cluster,
# bit-identical: with the router beside it, 1.04x (168), 1.15x (176), 1.14x (184) over cuBLAS + DUAL (at 129..160
# 0.71-0.79x alone; inside the pair's bands it loses to the pair, 0.85-0.96x). SGLANG_MUSE_SPARK_DENSE_POOLER_LT=0: stock.
_POOLER_LT = (-2, 18, 0, 2)
# o_proj prefill tiles (rows x tokens, lt_retile rule): 144x128 custom option 2 in a 1x2 cluster, 128x160 option 1 (both
# configs the heuristic itself lists at some m).
_O_LT_TILES = ((144, 128, (-1, 184, 2, 5)), (128, 160, (-1, 29, 1, 3)))


@functools.lru_cache(maxsize=None)
def _o_tile(m: int, sms: int) -> Tuple[int, ...]:
    waves = lambda t: -(-(-(-8192 // t[0]) * -(-m // t[1])) // sms)  # noqa: E731
    return min(_O_LT_TILES, key=lambda t: waves(t) * t[0] * t[1])[2]
# PDL (the first ring fill's weights stream before griddepcontrol.wait) behind predecessors that trigger early: the
# boundary norm before qkv_proj and pre_expert_proj, attention before o_proj. Behind a late trigger it costs ~0.4 us,
# so the router and the post-expert slice run without.
_PDL_WEIGHTS = {(2304, 8192), (8192, 1024), (4096, 8192)}


def _cfg(key, m: int) -> Optional[int]:
    """The planned kernel config for (call site, token count), or None (stock; also until the module is built)."""
    if _ext is not None:
        for lo, hi, cfg in _PLANS.get(key, ()):
            if lo <= m <= hi:
                return cfg
    return None


def _ok(t: torch.Tensor, dtype: torch.dtype, k: int, n: int = -1) -> bool:
    """What the TMA maps and bulk copies need: [n (-1: any), k] dtype on the GPU, contiguous, 16-byte aligned."""
    return (
        t.is_cuda
        and t.dim() == 2
        and t.shape[1] == k
        and n in (-1, t.shape[0])
        and t.dtype == dtype
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


def _pdl(shape) -> int:
    return int(tuple(shape) in _PDL_WEIGHTS)


_lt_warmed = set()


def _lt_warm(shape, x: torch.Tensor, tile) -> None:
    """At a band's first call, the cuBLASLt plans of every m in the band (the qkv bands 185..192 .. 241..256, pooler
    145..159 and 161..184: one tile config per band), so no later m of the band queries the heuristic: 7..24 host-only
    plans at once, in the warmup or capture that first reaches the band, instead of one per new m mid-run. The o band (2048..16384, a tile
    per m) stays lazy; served m there are the prefill graphs' buckets."""
    key = (shape, x.device.index, tuple(tile))
    if key in _lt_warmed:
        return
    _lt_warmed.add(key)
    for lo, hi, _ in _PLANS.get(("lt",) + shape, ()):
        if lo <= x.shape[0] <= hi:
            _ext.lt_warm(x.device.index, lo, hi, shape[0], shape[1], list(tile))


def linear(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """x @ weight.T (BF16) where planned for (weight shape, token count), else None."""
    cfg = _cfg(tuple(weight.shape), x.shape[0])
    tile = _cfg(("lt",) + tuple(weight.shape), x.shape[0]) if cfg is None else None
    if (cfg is None and tile is None) or not (
        _ok(x, torch.bfloat16, weight.shape[1]) and _ok(weight, torch.bfloat16, weight.shape[1])
    ):
        return None
    if tile is not None:
        if tile == "o":  # o_proj prefill
            if not envs.SGLANG_MUSE_SPARK_DENSE_O_LT.get():
                return None
            tile = _o_tile(x.shape[0], torch.cuda.get_device_properties(x.device).multi_processor_count)
        else:
            if tile == "pooler":
                if not envs.SGLANG_MUSE_SPARK_DENSE_POOLER_LT.get():
                    return None
                tile = _POOLER_LT
            _lt_warm(tuple(weight.shape), x, tile)
        out = x.new_empty((x.shape[0], weight.shape[0]))
        return out if _ext.lt_retile_fwd(x, weight, out, tile) else None
    return _ext.wg_gemm_fwd(x, weight, weight, cfg, False, _pdl(weight.shape))


def router(x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> Optional[torch.Tensor]:
    """x @ (hi + lo).T with FP32 accumulation (FP32 out), hi/lo row-major [256, 8192] BF16, or None."""
    cfg = _cfg("router", x.shape[0])
    if cfg is None or not all(_ok(t, torch.bfloat16, 8192, n) for t, n in ((x, -1), (hi, 256), (lo, 256))):
        return None
    if cfg == 0:
        return _ext.router_small_fwd(x, hi, lo)
    return _ext.wg_gemm_fwd(x, hi, lo, cfg, True, 0)


def pre_expert_and_router(
    x: torch.Tensor, weight: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(x @ weight.T BF16, x @ (hi + lo).T FP32) from one launch, weight [4096, 8192] BF16, hi/lo row-major
    [256, 8192] BF16; None where unplanned."""
    cfg = _cfg("pair", x.shape[0])
    ts = ((x, -1), (weight, 4096), (hi, 256), (lo, 256))
    if cfg is None or not all(_ok(t, torch.bfloat16, 8192, n) for t, n in ts):
        return None
    out, logits = _ext.wg_pair_fwd(x, weight, hi, lo, cfg, _pdl(weight.shape))
    return out, logits


def pre_expert_and_router_fp32(
    x: torch.Tensor, weight: torch.Tensor, router_input: torch.Tensor, router_weight: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(x @ weight.T BF16, router_input @ router_weight.T FP32) from one launch, or None: x [m, 8192] BF16 with
    pre_expert_proj's weight [4096, 8192]; router_input [m, 8192] FP32 with the FP32 router weight [256, 8192], as
    MuseSpark1xRouter.forward runs it up to 8 tokens."""
    m = x.shape[0]
    if _cfg("pair_fp32", m) is None or not (
        _ok(x, torch.bfloat16, 8192)
        and _ok(weight, torch.bfloat16, 8192, 4096)
        and _ok(router_input, torch.float32, 8192, m)
        and _ok(router_weight, torch.float32, 8192, 256)
    ):
        return None
    out, logits = _ext.pooler_router_fwd(x, weight, router_input, router_weight)
    return out, logits


class OProjLinearMethod(UnquantizedLinearMethod):
    """o_proj's linear method: linear() where planned (no bias), else the stock BF16 GEMM. Launched with PDL, wg_gemm
    streams its weights while the attention kernel before it (which triggers early) still runs."""

    def apply(self, layer, x, bias=None):
        if bias is None:
            out = linear(x, layer.weight)
            if out is not None:
                return out
        return super().apply(layer, x, bias)
