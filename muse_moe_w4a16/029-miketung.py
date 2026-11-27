# okc: problem=muse_moe_w4a16
# vm byte diet step 1 (mk_vms6.py S6=1): S6-plane vm units (35840 B), exact; 8-bit fallback outside the S6 window.
# Portions derived from vjeux/okc-2026 (https://github.com/vjeux/okc-2026), Copyright vjeux,
# licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified.
"""Routed experts, NVFP4 weights x BF16 activations, fused grouped kernels (team miketung).

Pipeline per call (4 launches, all CUDA-graph safe, grids sized for the worst case):
  1. align:  one CTA buckets this GPU's routes by local expert (smem atomics), writes counts,
             offsets, a compact list of (expert, token-tile) work items and each route's slot.
  2. gemm1:  per work item x 16-row weight tile: swap-AB mma.sync m16n8k16 (weights = A, tokens = B),
             NVFP4 -> BF16 dequant in registers (bit tricks + bf16x2 scale multiply), FP32
             accumulate; each 16-row tile holds 8 gate rows + the matching 8 up rows, so
             silu(gate) * up is done in the epilogue -> inter (BF16, compact route order).
  3. gemm2:  same kernel on W2 with split-K partials (FP32).
  4. norm:   per token: sum split partials, (1 + w) scale, RMSNorm, routing weight, sum over slots.
Weights are repacked losslessly in prepare(): FP4 codes and E4M3 scales are only permuted so that
each lane's mma fragment is one 16-byte load (8 codes per 32-bit word) and its scales one 8-byte
load. Precision is unchanged (NVFP4 stays NVFP4; scales stay E4M3). All 256 experts are repacked, so any
local_start / local_count (incl. "full" sharding) is served by the same kernels; the fast path is unchanged."""

import math
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8]
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


H = 4096
I = 4096
TOP_K = 8
NLOCAL = 32
POST_NORM_EPS = 1e-8

_CUDA_SRC = r"""
#define AF_N2PRE 1
#define AF_TM 1
#define LB8 2
#define PDL 1
#define SC6R8 6
#define SC6R8B 7
#define SM_RIDX 1
#define SM_RIDX_MR1 0
#define SPEC_G2 1
#define SPEC_RK 1
#define XFR_G1ONLY 0
#define XFR_NBMAX 1
#define XFR_RING 2

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define PDL 1
static bool g_pdl = false;
struct FArgs { float* ss; const __nv_bfloat16* pnw; int nss; unsigned* flags; unsigned need1; unsigned need2;
               const int* rk_ids; int rk_nr, rk_ls, rk_nl, rk_w1; };
void set_pdl(bool v) { g_pdl = v; }
static int g_fine = 0;
void set_fine(int64_t v) { g_fine = (int)v; }
#define MAXNL 256
// meta layout (int32): [0,256) counts, [256,513) offsets, [520] num_items, [528, ...) items
#define META_CNT 0
#define META_OFF 256
#define META_NI 520
#define META_ITEMS 528

template<int FIXED_M = 0>
__global__ void __launch_bounds__(1024) align_kernel(const int* __restrict__ ids, int dynamic_n_routes, int local_start, int NL,
                             int T, int* __restrict__ meta, int* __restrict__ sorted_route,
                             int* __restrict__ route_pos, FArgs fa, int nflags) {
  const int n_routes = FIXED_M > 0 ? FIXED_M * 8 : dynamic_n_routes;
  constexpr int RK_CHUNKS = FIXED_M > 0 ? (FIXED_M * 8 + 31) / 32 : 16;
  __shared__ int cnt[MAXNL];
  __shared__ int off[MAXNL];
  __shared__ int order[MAXNL];
  int tid = threadIdx.x;
  asm volatile("griddepcontrol.launch_dependents;");
  if (tid < MAXNL) cnt[tid] = 0;
  if (fa.flags != nullptr) {
    for (int i = tid; i < nflags; i += blockDim.x) fa.flags[i] = 0u;
    for (int i = tid; i < fa.nss; i += blockDim.x) fa.ss[i] = 0.f;
  }
  __shared__ int dcc[16 * 32];
  if (fa.rk_ids != nullptr && tid < RK_CHUNKS * 32) dcc[tid] = 0;
  __syncthreads();
  if (fa.rk_ids != nullptr) {  // RK: rank = chunk-of-32 prefix + in-warp match rank (route order), = gemm1's in-CTA routing
    const int r = tid, c = tid >> 5;
    int e = r < n_routes ? ids[r] - local_start : -1;
    if ((unsigned)e >= (unsigned)NL) e = -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    const int rk = __popc(peers & ((1u << (tid & 31)) - 1u));
    if (e >= 0 && rk == 0 && c < RK_CHUNKS) dcc[c * 32 + e] = __popc(peers);
    __syncthreads();
    if (tid < 32) {
      int run = 0;
      for (int k = 0; k < RK_CHUNKS; ++k) { const int t = dcc[k * 32 + tid]; dcc[k * 32 + tid] = run; run += t; }
      cnt[tid] = tid < NL ? run : 0;
    }
    __syncthreads();
    if (r < n_routes) route_pos[r] = e >= 0 ? dcc[c * 32 + e] + rk : -1;
  } else {
  for (int r = tid; r < n_routes; r += blockDim.x) {
    int e = ids[r] - local_start;
    int p = -1;
    if (e >= 0 && e < NL) p = atomicAdd(&cnt[e], 1);
    route_pos[r] = p;
  }
  }
  __syncthreads();
  // expert-level LPT: emit experts by descending route count (ties by index), each expert's items adjacent
  if (T >= 32) {
    if (tid < MAXNL) {
      int ce = tid < NL ? cnt[tid] : -1, rk = 0;
      for (int k = 0; k < NL; ++k) { int ck = cnt[k]; rk += (ck > ce) || (ck == ce && k < tid); }
      if (tid < NL) order[rk] = tid;
    }
    __syncthreads();
  }
  if (tid < 32) {
    constexpr int EPL = MAXNL / 32;
    int c[EPL], s = 0, ni = 0;
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
      int e = tid * EPL + i < NL ? (T >= 32 ? order[tid * EPL + i] : tid * EPL + i) : NL;
      c[i] = e < NL ? cnt[e] : 0;
      s += c[i];
      ni += (c[i] + T - 1) / T;
    }
    int ss = s, nn = ni;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int t = __shfl_up_sync(0xffffffffu, ss, o), u = __shfl_up_sync(0xffffffffu, nn, o);
      if (tid >= o) { ss += t; nn += u; }
    }
    int base = ss - s, ib = nn - ni;
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
      int e = tid * EPL + i < NL ? (T >= 32 ? order[tid * EPL + i] : tid * EPL + i) : NL;
      if (e < NL) {
        off[e] = base;
        meta[META_OFF + e] = base;
        meta[META_CNT + e] = c[i];
        for (int t = 0; t < c[i]; t += T) { *reinterpret_cast<int4*>(meta + META_ITEMS + 4 * ib) = make_int4((e << 16) | t, min(T, c[i] - t), base + t, 0); ++ib; }
      }
      base += c[i];
    }
    if (tid == 31) { meta[META_NI] = nn; meta[META_OFF + NL] = ss; }
  }
  __syncthreads();
  for (int r = tid; r < n_routes; r += blockDim.x) {
    int p = route_pos[r];
    if (p >= 0) {
      int e = ids[r] - local_start;
      int c = off[e] + p;
      sorted_route[c] = r;
      route_pos[r] = c;
    }
  }
}

__device__ __forceinline__ uint32_t hmul2_bf16(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// two e4m3 scale bytes (lo = row gid, hi = row gid + 8) -> bf16x2 {s, s} for each row, times 2^119
#ifdef NSCALE
// prepare() stores every group scale as an unsigned normalized byte c (never 0, see _norm_scales) with
// bf16(|s| * 2^119) == (c << 4) + 0x7600 exactly; the scale sign is folded into the 16 weights' sign bits.
__device__ __forceinline__ void scales2(uint32_t two, uint32_t& sg, uint32_t& sg8) {
  sg = __byte_perm(two, 0, 0x4140) * 16u + 0x76007600u;  // {bf16(c_lo), bf16(c_hi)}: splat happens in the HMUL2 operand
  sg8 = sg;
}
#define SPLAT_SEL 1
#elif defined(FASTSCALE)
// prepare() verified every scale byte is positive, nonzero and finite: e4m3 -> f16 is exact and normal, and
// bf16(s * 2^119) = (f16 bits >> 3) + (231 << 7) exactly (exponent rebias 127 - 15 + 119, mantissa top 3 bits).
__device__ __forceinline__ void scales2(uint32_t two, uint32_t& sg, uint32_t& sg8) {
  uint32_t h2;
  unsigned short t = (unsigned short)(two & 0xFFFF);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(t));
  uint32_t b2 = ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
  sg = __byte_perm(b2, 0, 0x1010);
  sg8 = __byte_perm(b2, 0, 0x3232);
}
#else
__device__ __forceinline__ void scales2(uint32_t two, uint32_t& sg, uint32_t& sg8) {
  uint32_t h2;
  unsigned short t = (unsigned short)(two & 0xFFFF);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(t));
  __half2 hh = *reinterpret_cast<__half2*>(&h2);
  float2 f = __half22float2(hh);
  const float k = 6.646139978924579e35f;  // 2^119
  __nv_bfloat16 b0 = __float2bfloat16_rn(f.x * k);
  __nv_bfloat16 b1 = __float2bfloat16_rn(f.y * k);
  unsigned short u0 = *reinterpret_cast<unsigned short*>(&b0);
  unsigned short u1 = *reinterpret_cast<unsigned short*>(&b1);
  sg = (uint32_t)u0 | ((uint32_t)u0 << 16);
  sg8 = (uint32_t)u1 | ((uint32_t)u1 << 16);
}
#endif

// word layout (lossless bit permutation done in prepare): pairs A,B,C at bit offsets 6,3,0 with
// pattern {p..p+2 mag lo, p+9 sign lo, p+16..p+18 mag hi, p+25 sign hi}; pair D in the leftover bits.
// bf16 bits = mag << 6 | sign << 15 encodes e2m1 * 2^-126 exactly (incl. the 0.5 subnormal).
__device__ __forceinline__ void dequant(uint32_t w, uint32_t sg, uint32_t sg8, uint32_t* a) {
  const uint32_t P = 0x81C081C0u;
  uint32_t m0 = w & P;
  uint32_t m1 = __funnelshift_l(w, w, 10) & P;
  uint32_t m2 = __funnelshift_l(w, w, 13) & P;
  uint32_t m3 = ((w & 0x001B001Bu) * 0x1084u) & P;  // disjoint partial products (<<2, <<7, <<12): one IMAD
#ifdef SPLAT_SEL
  const __nv_bfloat162 S = *reinterpret_cast<const __nv_bfloat162*>(&sg);
  const __nv_bfloat162 lo = __low2bfloat162(S), hi = __high2bfloat162(S);
  auto hm = [](uint32_t x, __nv_bfloat162 b) { __nv_bfloat162 r = __hmul2_rn(*reinterpret_cast<__nv_bfloat162*>(&x), b); return *reinterpret_cast<uint32_t*>(&r); };
  a[0] = hm(m0, lo); a[1] = hm(m1, hi); a[2] = hm(m2, lo); a[3] = hm(m3, hi);
#else
  a[0] = hmul2_bf16(m0, sg);
  a[1] = hmul2_bf16(m1, sg8);
  a[2] = hmul2_bf16(m2, sg);
  a[3] = hmul2_bf16(m3, sg8);
#endif
}

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.lu.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ldg_stream1(const uint32_t* p) {
  uint32_t r;
  asm volatile("ld.global.lu.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint2 ldg_stream2(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.lu.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}

template <int NB, int U, int MR, int NBM, bool COH = false>
__device__ __forceinline__ void main_loop(float (&accout)[MR][NBM][4], const __nv_bfloat16* const (&xr)[NBM],
                                          const uint4* wp, const uint2* sp, size_t wstride, size_t sstride,
                                          int n, int g_begin, bool early_wait, const unsigned* wflag = nullptr, unsigned need = 0) {
  constexpr int NA = (NB == 1 && MR == 1) ? 2 : 1;
  float acc[MR][NA][NB][4];
#pragma unroll
  for (int r = 0; r < MR; ++r)
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][a][j][0] = acc[r][a][j][1] = acc[r][a][j][2] = acc[r][a][j][3] = 0.f;
  constexpr int SU = U >= 4 ? U / 4 : 1;  // scale words per stage (one uint2 covers 4 kgroups)
  uint4 wa[MR][U], wb[MR][U];
  uint2 sa[MR][SU], sb[MR][SU];
  int gcur = 0;
  auto load = [&](uint4 (*w)[U], uint2 (*s)[SU], int g) {
#pragma unroll
    for (int r = 0; r < MR; ++r) {
#pragma unroll
      for (int u = 0; u < U; ++u) w[r][u] = ldg_stream(wp + r * wstride + (size_t)(g + u) * 32);
#pragma unroll
      for (int u = 0; u < SU; ++u) s[r][u] = ldg_stream2(sp + r * sstride + (size_t)((g >> 2) + u) * 32);
    }
  };
  const uint4* xp[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) xp[j] = reinterpret_cast<const uint4*>(xr[j] + g_begin * 64);
  auto compute = [&](uint4 (*w)[U], uint2 (*s)[SU], int goff) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      uint32_t a[MR][4][4];
#pragma unroll
      for (int r = 0; r < MR; ++r) {
        const int ka = gcur + goff + u;  // absolute kgroup within the slice: selects the scale half-word
        uint32_t sw = ((ka & 3) < 2) ? s[r][u >> 2].x : s[r][u >> 2].y;
        sw >>= 16 * (ka & 1);
        uint32_t sg, sg8;
        scales2(sw, sg, sg8);
        dequant(w[r][u].x, sg, sg8, a[r][0]);
        dequant(w[r][u].y, sg, sg8, a[r][1]);
        dequant(w[r][u].z, sg, sg8, a[r][2]);
        dequant(w[r][u].w, sg, sg8, a[r][3]);
      }
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4* px = xp[j] + (goff + u) * 8;
        uint4 xa, xb;
        if constexpr (COH) {  // x = inter written by gemm1 during this kernel: coherent (weak) loads after the acquire
          asm volatile("ld.global.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xa.x), "=r"(xa.y), "=r"(xa.z), "=r"(xa.w) : "l"(px) : "memory");
          asm volatile("ld.global.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb.x), "=r"(xb.y), "=r"(xb.z), "=r"(xb.w) : "l"(px + 1) : "memory");
        } else {
        asm("ld.global.nc.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xa.x), "=r"(xa.y), "=r"(xa.z), "=r"(xa.w) : "l"(px));
        asm("ld.global.nc.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb.x), "=r"(xb.y), "=r"(xb.z), "=r"(xb.w) : "l"(px + 1));
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) {
          mma16816(acc[r][0][j], a[r][0][0], a[r][0][1], a[r][0][2], a[r][0][3], xa.x, xa.y);
          mma16816(acc[r][NA - 1][j], a[r][1][0], a[r][1][1], a[r][1][2], a[r][1][3], xa.z, xa.w);
          mma16816(acc[r][0][j], a[r][2][0], a[r][2][1], a[r][2][2], a[r][2][3], xb.x, xb.y);
          mma16816(acc[r][NA - 1][j], a[r][3][0], a[r][3][1], a[r][3][2], a[r][3][3], xb.z, xb.w);
        }
      }
    }
  };
  load(wa, sa, 0);
  if (wflag != nullptr) {
    unsigned v;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(wflag) : "memory"); } while (v < need);
  }
  else if (early_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
  for (int g = 0; g < n; g += 2 * U) {
    gcur = g;
    load(wb, sb, g + U);
    compute(wa, sa, 0);
    if (g + 2 * U < n) load(wa, sa, g + 2 * U);
    compute(wb, sb, U);
#pragma unroll
    for (int j = 0; j < NB; ++j) xp[j] += 2 * U * 8;
  }
#pragma unroll
  for (int r = 0; r < MR; ++r)
#pragma unroll
  for (int j = 0; j < NB; ++j)
#pragma unroll
    for (int c = 0; c < 4; ++c) accout[r][j][c] = acc[r][0][j][c] + (NA == 2 ? acc[r][NA - 1][j][c] : 0.f);
}

// CTA = 4 warps = (4/KSC) row tiles x KSC intra-CTA K slices (reduced through smem).
// Each warp: one 16-row weight tile x up to NBM*8 tokens (n-blocks used = ceil(ntok/8), dynamic).
// K = 4096 -> 64 kgroups of 64; each lane: one uint4 (4 ksteps x 8 codes) per kgroup,
// one uint2 of scales per 4 kgroups.
// GATED: rows 0-7 of a tile are gate rows, 8-15 the matching up rows; output silu(g)*u bf16
//        to out[(compact row) * I + rt*8 + gid].
// else:  output fp32 partial to out[ks][compact row][rt*16 + row].
// inline routing for tiny batches (<= 32 routes, one warp): replaces the align launch
struct IAArgs { const int* ids; int* route_pos; int* meta; int* sorted; int nr, ls, NL; };
// af lane, item A (ALLCOL, MSO persistent_experts idea): <= 8 tokens, <= 32 local experts. No align launch: every warp of every
// gemm1/gemm2/norm2 CTA builds this GPU's active-expert mask from topk_ids (<= 2 ids per lane, one-hot OR-reduce), item k =
// the k-th set bit; token t = column t of the n8 MMA block (x rows 0..M-1, no gather); inter/y row = k * 8 + t.
struct ACArgs { const int* ids; int nr, ls, NL; };
__device__ __forceinline__ int ac_ld(const int* p) {  // coherent (L2) load: ids are a graph input or a completed kernel's output
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned ac_mask(const ACArgs& ac, int lane, int& i0, int& i1) {
  i0 = lane < ac.nr ? ac_ld(ac.ids + lane) - ac.ls : -1;        // route lane       (token lane >> 3)
  i1 = lane + 32 < ac.nr ? ac_ld(ac.ids + lane + 32) - ac.ls : -1;  // route lane + 32  (token 4 + (lane >> 3))
  const unsigned b = ((unsigned)i0 < (unsigned)ac.NL ? (1u << (i0 & 31)) : 0u) | ((unsigned)i1 < (unsigned)ac.NL ? (1u << (i1 & 31)) : 0u);
  return __reduce_or_sync(0xffffffffu, b);
}
// AF_TM: token mask of local expert el (bit t = token t routes to el): two ballots + a byte fold. Columns of tokens outside it
// load a routed token's x row (same address: no extra L1 wavefront or footprint) and are never stored.
__device__ __forceinline__ unsigned ac_tm(int i0, int i1, int el) {
  const unsigned r0 = __ballot_sync(0xffffffffu, i0 == el), r1 = __ballot_sync(0xffffffffu, i1 == el);
  unsigned tm = 0u;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    tm |= ((r0 >> (8 * t)) & 0xFFu) ? (1u << t) : 0u;
    tm |= ((r1 >> (8 * t)) & 0xFFu) ? (1u << (t + 4)) : 0u;
  }
  return tm;
}

template <int NBM, int U, int KSC, int MR, bool GATED, bool IA = false, bool AC = false>
__global__ void __launch_bounds__(128, (NBM >= 8 && MR == 2) ? LB8 : (NBM >= 2 && MR == 2) ? (U == 2 ? 4 : 3) : 6) gemm_kernel(
    const __nv_bfloat16* __restrict__ X, const uint4* __restrict__ Wp, const uint2* __restrict__ Sp,
    const float* __restrict__ gs, const int* meta, const int* sorted_route,
    void* __restrict__ out, int RT, int kg_per_split, int out_rows, int e_base, IAArgs ia, FArgs fa, ACArgs ac) {
  constexpr int KG = 64;
  constexpr int T = NBM * 8;
  constexpr int RTC = 4 / KSC;
  __shared__ float red[(KSC > 1) ? 4 * MR * NBM * 4 * 32 : 1];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int el, t0, ntok, base;
  unsigned tm = 0xFFu;  // AC: tokens routed to the current item's expert (all M tokens without AF_TM)
  int cur_item = blockIdx.y;
  const bool FL = !IA && fa.flags != nullptr;
  __shared__ int s_info[4];
  __shared__ int s_rows[128];
  auto body = [&]() {
  if (GATED && !FL && fa.ss != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)
    for (int i = threadIdx.x; i < fa.nss; i += blockDim.x) fa.ss[i] = 0.f;
  int e = e_base + el;
  int nb = (ntok + 7) >> 3;
  constexpr bool RX = SM_RIDX && !GATED && !AC && (IA || MR == 2 || SM_RIDX_MR1) && NBM <= 4;  // RIDX (route-indexed y / ss)
  if constexpr (RX && !IA) {  // align's sorted_route: complete before gemm1's griddepcontrol.wait (as meta)
    if (lane < ntok) s_rows[32 * warp + lane] = sorted_route[base + lane];
    __syncwarp();
  }
  int rtl = warp / KSC, kp = warp % KSC;
  int rt0 = (blockIdx.x * RTC + rtl) * MR;
  int ks = blockIdx.z;
  int gid = lane >> 2, q = lane & 3;

  const __nv_bfloat16* xr[NBM];
#pragma unroll
  for (int j = 0; j < NBM; ++j) {
    int slot = 8 * j + gid;
    if (slot >= ntok) slot = 0;
    const int tt = ((tm >> ((8 * j + gid) & 31)) & 1u) ? (8 * j + gid) : (__ffs(tm) - 1);  // AC column token (or a routed stand-in)
    int row = AC ? (GATED ? tt : base + tt) : (IA && GATED) ? s_rows[slot] : GATED ? (sorted_route[base + slot] >> 3) : (base + slot);
    xr[j] = X + (size_t)row * 4096 + 16 * q;
  }
  int kgw = kg_per_split / KSC;
  int g_begin = ks * kg_per_split + kp * kgw;
  const uint4* wp = Wp + ((size_t)(e * RT + rt0) * KG + g_begin) * 32 + lane;
  const uint2* sp = Sp + ((size_t)(e * RT + rt0) * (KG / 4) + g_begin / 4) * 32 + lane;

  float pw0[MR], pw8[MR];
#pragma unroll
  for (int r = 0; r < MR; ++r) {
    pw0[r] = pw8[r] = 1.f;
    if (!GATED && fa.ss != nullptr) {
      int col = (rt0 + r) * 16 + gid;
      pw0[r] = 1.f + __bfloat162float(fa.pnw[col]); pw8[r] = 1.f + __bfloat162float(fa.pnw[col + 8]);
    }
  }
  float acc[MR][NBM][4];
#pragma unroll
  for (int r = 0; r < MR; ++r)
#pragma unroll
  for (int j = 0; j < NBM; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  int kgw_ = kgw;
  switch (nb) {
#define RUNCASE(NBX) case NBX: if (NBX <= NBM) main_loop<(NBX <= NBM ? NBX : 1), U, MR, NBM, !GATED>(acc, xr, wp, sp, (size_t)KG * 32, (size_t)(KG / 4) * 32, kgw_, g_begin, !GATED, (!GATED && FL) ? fa.flags + cur_item : nullptr, fa.need1); break;
    RUNCASE(1) RUNCASE(2) RUNCASE(3) RUNCASE(4) RUNCASE(5) RUNCASE(6) RUNCASE(7) RUNCASE(8)
#undef RUNCASE
    default: break;
  }
  if (!IA && MR == 1 && !(GATED && FL)) asm volatile("griddepcontrol.launch_dependents;");
  if (KSC > 1) {
    if (kp > 0) {
#pragma unroll
      for (int j = 0; j < NBM; ++j)
        if (j < nb)
#pragma unroll
          for (int r = 0; r < MR; ++r)
#pragma unroll
          for (int c = 0; c < 4; ++c) red[(((warp * MR + r) * NBM + j) * 4 + c) * 32 + lane] = acc[r][j][c];
    }
    __syncthreads();
    if (kp > 0) return;  // (from the per-item body)
#pragma unroll
    for (int k2 = 1; k2 < KSC; ++k2)
#pragma unroll
      for (int j = 0; j < NBM; ++j)
        if (j < nb)
#pragma unroll
          for (int r = 0; r < MR; ++r)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[r][j][c] += red[((((warp + k2) * MR + r) * NBM + j) * 4 + c) * 32 + lane];
  }

  float gsc = gs[e] * 128.0f;
  if (GATED) {
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
    for (int r = 0; r < MR; ++r) {
    int col = (rt0 + r) * 8 + gid;
#pragma unroll
    for (int j = 0; j < NBM; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int slot = 8 * j + 2 * q + h;
        if (AC ? (((tm >> (slot & 31)) & 1u) && slot < 8) : (slot < ntok)) {
          float gt = acc[r][j][h] * gsc, up = acc[r][j][2 + h] * gsc;
          float v = gt / (1.f + __expf(-gt)) * up;
          o[(size_t)(base + slot) * 4096 + col] = __float2bfloat16_rn(v);
        }
      }
    }
    }
    // ALLCOL: item k's ss rows (k * 8 .. + 7) are zeroed by its blockIdx.x == 0 CTA (warp 0, a barrier participant) before the
    // flag release below; gemm2 adds into them only after acquiring the item's flag.
    if (AC && blockIdx.x == 0 && fa.ss != nullptr && threadIdx.x < 8) fa.ss[base + threadIdx.x] = 0.f;
    if (FL) {
      asm volatile("bar.sync 1, %0;" :: "r"(RTC * 32) : "memory");  // the RTC writer warps (kp == 0) have stored
      if (threadIdx.x == 0) { __threadfence(); atomicAdd(fa.flags + cur_item, 1u); }
    }
  } else if (fa.ss != nullptr) {
    float* o = reinterpret_cast<float*>(out);
    float ssp[NBM][2];
#pragma unroll
    for (int j = 0; j < NBM; ++j) ssp[j][0] = ssp[j][1] = 0.f;
#pragma unroll
    for (int r = 0; r < MR; ++r) {
      int col = (rt0 + r) * 16 + gid;
      float w0 = 1.f + __bfloat162float(fa.pnw[col]), w8 = 1.f + __bfloat162float(fa.pnw[col + 8]);
#pragma unroll
      for (int j = 0; j < NBM; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          int slot = 8 * j + 2 * q + h;
          float y0 = acc[r][j][h] * gsc * w0, y8 = acc[r][j][2 + h] * gsc * w8;
          ssp[j][h] += y0 * y0 + y8 * y8;
          if (AC ? (((tm >> (slot & 31)) & 1u) && slot < 8) : (slot < ntok)) {
            if constexpr (RX) {
              const int orow = IA ? s_rows[slot] : s_rows[32 * warp + slot];
              o[(size_t)orow * 4096 + col] = y0;
              o[(size_t)orow * 4096 + col + 8] = y8;
            } else {
            o[(size_t)(base + slot) * 4096 + col] = y0;
            o[(size_t)(base + slot) * 4096 + col + 8] = y8;
            }
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NBM; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float v = ssp[j][h];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        int slot = 8 * j + 2 * q + h;
        if constexpr (RX) {
          if (gid == 0 && j < nb && slot < ntok) atomicAdd(fa.ss + (IA ? s_rows[slot] : s_rows[32 * warp + slot]), v);
        } else {
        if (gid == 0 && j < nb && (AC ? (((tm >> (slot & 31)) & 1u) && slot < 8) : (slot < ntok))) atomicAdd(fa.ss + base + slot, v);
        }
      }
  } else {
    float* o = reinterpret_cast<float*>(out) + (size_t)ks * out_rows * 4096;
#pragma unroll
    for (int r = 0; r < MR; ++r) {
    int col = (rt0 + r) * 16 + gid;
#pragma unroll
    for (int j = 0; j < NBM; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int slot = 8 * j + 2 * q + h;
        if (slot < ntok) {
          o[(size_t)(base + slot) * 4096 + col] = acc[r][j][h] * gsc;
          o[(size_t)(base + slot) * 4096 + col + 8] = acc[r][j][2 + h] * gsc;
        }
      }
    }
    }
  }
  };
  if constexpr (IA) {
    asm volatile("griddepcontrol.launch_dependents;");
    // <= 128 routes, one per thread; ranks by route order (deterministic, identical in every CTA)
    __shared__ int s_e[128];
    int r = threadIdx.x;
    int ev = -1;
    if (r < ia.nr) {
      ev = ia.ids[r] - ia.ls;
      if (ev < 0 || ev >= ia.NL) ev = -1;
    }
    s_e[r] = ev;
    if (r == 0) s_info[3] = 0;
    __syncthreads();
    bool valid = ev >= 0;
    int rank = 0, cnt = 0, off = 0, idx = 0;
    for (int k = 0; k < ia.nr; ++k) {
      int ek = s_e[k];
      bool same = ek == ev;
      rank += same && k < r;
      cnt += same;
      off += ek >= 0 && ek < ev;
    }
    __shared__ int s_first[128];
    s_first[r] = (valid && rank == 0) ? ev : -1;
    __syncthreads();
    for (int k = 0; k < ia.nr; ++k) {
      int fk = s_first[k];
      idx += fk >= 0 && fk < ev;
    }
    bool leader = valid && rank == 0;
    if (leader) atomicAdd(&s_info[3], 1);
    __syncthreads();
    if (GATED && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {  // gemm1 only: gemm2 (IA) recomputes the same ranks itself
      if (r < ia.nr) ia.route_pos[r] = valid ? off + rank : -1;
      if (valid) ia.sorted[off + rank] = r;
      if (leader) { ia.meta[META_CNT + ev] = cnt; ia.meta[META_OFF + ev] = off; *reinterpret_cast<int4*>(ia.meta + META_ITEMS + 4 * idx) = make_int4(ev << 16, min(T, cnt), off, 0); }
      if (r == 0) ia.meta[META_NI] = s_info[3];
    }
    __syncthreads();
    if ((int)blockIdx.y >= s_info[3]) {
      // gemm2 must not complete before gemm1 (norm2 reads gemm1's route_pos after waiting on gemm2 only)
      if (!GATED) asm volatile("griddepcontrol.wait;" ::: "memory");
      return;
    }
    const int nI = s_info[3];
    for (int it = blockIdx.y; it < nI; it += gridDim.y) {
      if (leader && idx == it) { s_info[0] = ev; s_info[1] = cnt; s_info[2] = off; }
      __syncthreads();
      if (valid && ev == s_info[0]) s_rows[rank] = (GATED || !SM_RIDX) ? (r >> 3) : r;  // IA gemm2 (always RX): route index
      __syncthreads();
      el = s_info[0]; t0 = 0; ntok = min(T, s_info[1]); base = s_info[2];
      body();
      __syncthreads();  // s_info / s_rows / red reuse
    }
    return;
  } else {
    if constexpr (AC) {
      // ALLCOL (<= 8 tokens, <= 32 local experts). gemm1 is launched plain (no in-call predecessor; its ids and x are graph
      // inputs or outputs of completed kernels) and releases gemm2 at entry; gemm2 reads only ids before its per-item acquire.
      if (GATED) asm volatile("griddepcontrol.launch_dependents;");
      int i0, i1;
      const unsigned mask = ac_mask(ac, lane, i0, i1);
      const int ni = __popc(mask);
      const unsigned all_tok = (1u << (ac.nr >> 3)) - 1u;
      unsigned m = mask;
      for (int k = 0; k < (int)blockIdx.y && m; ++k) m &= m - 1;  // lowest set bit of m = this CTA's first item
      // AC_MASK_READY
      for (int item = blockIdx.y; item < ni; item += gridDim.y) {
        cur_item = item;
        el = __ffs(m) - 1; t0 = 0; ntok = ac.nr >> 3; base = item * 8;
        tm = AF_TM ? ac_tm(i0, i1, el) : all_tok;
        body();
        __syncthreads();  // red reuse (AC)
        for (int k = 0; k < (int)gridDim.y && m; ++k) m &= m - 1;
      }
      return;
    }
    if (GATED) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (MR == 2 || (GATED && FL)) asm volatile("griddepcontrol.launch_dependents;");
    // CTAs loop over items y, y + gridDim.y, ... (grid.y sized near the expected item count: few early-exit CTAs to
    // churn through the tail and gate the dependent launch)
    if constexpr (MR == 1) {
      const int ni = meta[META_NI];
      for (int item = blockIdx.y; item < ni; item += gridDim.y) {
        cur_item = item;
        const int4 rec = *reinterpret_cast<const int4*>(meta + META_ITEMS + 4 * item);
        el = rec.x >> 16; t0 = rec.x & 0xFFFF;
        ntok = rec.y;
        base = rec.z;
        body();
        __syncthreads();  // red reuse
      }
    } else {  // verify: one item per CTA (grid.y = max_items), exactly the champion's path
      const int item = blockIdx.y;
      const int nI2 = meta[META_NI];
      if (item >= nI2) return;
      int it = meta[META_ITEMS + 4 * item];
      el = it >> 16; t0 = it & 0xFFFF;
      ntok = min(T, meta[META_CNT + el] - t0);
      base = meta[META_OFF + el] + t0;
      body();
      // overflow (grid.y < items, rare): this CTA also runs items y + k * gridDim.y
#pragma unroll 1
      for (int item2 = item + gridDim.y; item2 < nI2; item2 += gridDim.y) {
        __syncthreads();
        cur_item = item2;
        int it2 = meta[META_ITEMS + 4 * item2];
        el = it2 >> 16; t0 = it2 & 0xFFFF;
        ntok = min(T, meta[META_CNT + el] - t0);
        base = meta[META_OFF + el] + t0;
        body();
      }
    }
  }
}
// Round 8: retain the primary template for all other configurations. The two
// normalized-scale board specializations below preserve its MMA/reduction order.
#ifdef NSCALE
// XS: the W ring (gemm_r8_body, NB1 items) and the XS x tile (main_loop_r8, NB2 items) share this smem; a CTA runs one
// item at a time and the item loop's __syncthreads separates them.
__shared__ __align__(128) unsigned char zxfr_ring[4 * XFR_RING * 2304];
template <int NB, int U, int MR, int NBM, bool COH = false, bool R8 = true, int S6 = 0>
__device__ __forceinline__ void main_loop_r8(float (&accout)[MR][NBM][4], const __nv_bfloat16* const (&xr)[NBM],
                                          const uint4* wp, const uint2* sp, size_t wstride, size_t sstride,
                                          int n, int g_begin, bool early_wait, const unsigned* wflag = nullptr, unsigned need = 0, uint32_t xsb = 0u) {
  static_assert(R8 && U == 4 && MR == 1 && NBM == 2);
  constexpr bool XS = NB == 2 && !COH && S6 != 0;  // XS: gemm1 NB2 items read x from a CTA smem stage tile (x read once per CTA per stage)
  const uint32_t xs0 = XS ? (uint32_t)__cvta_generic_to_shared(zxfr_ring) : xsb;
  // read base xs0 + lane * 16, copy base xs0 + tid * 16 (= lane * 16 + warp * 512): both re-derived from %tid.x at each use
  constexpr int NA = (NB == 1 && MR == 1) ? 2 : 1;
  float acc[MR][NA][NB][4];
#pragma unroll
  for (int r = 0; r < MR; ++r)
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][a][j][0] = acc[r][a][j][1] = acc[r][a][j][2] = acc[r][a][j][3] = 0.f;
  constexpr int SU = U >= 4 ? U / 4 : 1;  // scale words per stage (one uint2 covers 4 kgroups)
  uint4 wa[MR][U], wb[MR][U];
  uint2 sa[MR][SU], sb[MR][SU];
  int gcur = 0;
  // SC6R8: a chunk = 2 stages (8 kgroups) of one lane = 3 words W0, W1 (even stage) and W2 (odd stage), each half (row g / g + 8)
  // holding two 6-bit fields v = c - 96 at bits 4..9 and 10..15 plus a 4-bit nibble at bits 0..3; the odd stage's kgroups 2 / 3
  // are rebuilt from the three nibbles (n6 carries W0 / W1's nibbles to the odd stage). S6 6: sp = the lane's (W0, W1) uint2 slot,
  // sq = its W2 u32 slot; S6 7: sp = the lane's W0 u32 slot, W1 / W2 at +32 / +64 u32.
  const uint32_t* sq = reinterpret_cast<const uint32_t*>(sp) + 64 - (int)(threadIdx.x & 31);
  uint32_t n6 = 0u;
  (void)sq; (void)n6;
  auto load = [&](uint4 (*w)[U], uint2 (*s)[SU], int g) {
#pragma unroll
    for (int r = 0; r < MR; ++r) {
#pragma unroll
      for (int u = 0; u < U; ++u) w[r][u] = ldg_stream(wp + r * wstride + (size_t)(g + u) * 32);
      if constexpr (S6 == 7) {
        const uint32_t* q = reinterpret_cast<const uint32_t*>(sp);
        if (g == U) { const uint32_t w2 = ldg_stream1(q + 64); s[r][0] = make_uint2(w2, w2); }
        else { const int o = (g == 0 ? 0 : 96); s[r][0] = make_uint2(ldg_stream1(q + o), ldg_stream1(q + o + 32)); }
      } else if constexpr (S6 == 6) {
        if (g == U) { const uint32_t w2 = ldg_stream1(sq); s[r][0] = make_uint2(w2, w2); }
        else s[r][0] = ldg_stream2(sp + (g == 0 ? 0 : 48));
      } else {
#pragma unroll
      for (int u = 0; u < SU; ++u) s[r][u] = ldg_stream2(sp + r * sstride + (size_t)((g >> 2) + u) * 32);
      }
    }
  };
  const uint4* xp[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) xp[j] = reinterpret_cast<const uint4*>(xr[j] + g_begin * 64);
  // XS: this thread's copy source = its own lane pointer of n-tile j = warp >> 1 (value select once; advanced with xp below,
  // so on the XS paths xp[] is dead: a runtime index would have put xp[] on the stack)
  const uint4* xsq0 = (threadIdx.x & 64u) ? xp[NB - 1] : xp[0];
  auto xs_issue = [&](uint32_t slot, int kg0) {  // XS: this thread's 4 chunks (kgroups kg0..kg0+3, relative to the CURRENT xp) -> slot
    unsigned t_; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t_));  // (volatile: not kept live across the loop)
    const unsigned wq = t_ >> 5;  // warp w copies n-tile j = w >> 1, half = w & 1 of its lanes
    const uint4* xsq = ((wq & 2u) ? xp[NB - 1] : xp[0]) + (wq & 1u);  // gemm1: select at issue time (xsq0 here spilled 2 regs on MoE)
    const uint32_t xsw = xs0 + t_ * 16u;
#pragma unroll
    for (int u = 0; u < U; ++u)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(xsw + slot + (uint32_t)(u * 2048)), "l"(xsq + (kg0 + u) * 8) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  auto compute = [&](uint4 (*w)[U], uint2 (*s)[SU], int goff) {
    if constexpr (XS) {  // XS: own copies of this stage landed + every warp done with the other slot
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      asm volatile("bar.sync 3, 128;" ::: "memory");
      if (goff == 0 || gcur + 2 * U < n) xs_issue(goff ? 0u : 8192u, goff + U);
    }
    unsigned t2_ = 0u; if constexpr (XS) asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t2_));
    uint32_t xsr = xs0 + (t2_ & 31u) * 16u + (goff ? 8192u : 0u);  // this stage's slot; laundered so its LDS stay below the barrier and are never merged across stages
    if constexpr (XS) asm volatile("" : "+r"(xsr) :: "memory");
#pragma unroll
    for (int u = 0; u < U; ++u) {
      uint32_t a[MR][4][4];
#pragma unroll
      for (int r = 0; r < MR; ++r) {
        const int ka = gcur + goff + u;  // absolute kgroup within the slice: selects the scale half-word
        uint32_t sw = ((ka & 3) < 2) ? s[r][u >> 2].x : s[r][u >> 2].y;
        uint32_t sg, sg8;
#ifdef NSCALE
        if constexpr (R8 && (S6 == 6 || S6 == 7)) {
          // bf16(|s| * 2^119) = 16 c + 0x7600 = 16 v + 0x7C00 (v = c - 96 in 0..63; 0x7C00 has no bit in 4..9): field at bits 4..9
          // -> (w & 0x03F003F0) | K, field at bits 10..15 -> ((w & 0xFC00FC00) >> 6) + K (LOP3 + LEA.HI); the same 2 ops as PRMT + LEA
          constexpr uint32_t KM = 0x03F003F0u, KO = 0xFC00FC00u, KC = 0x7C007C00u;
          const uint32_t W0 = s[r][0].x, W1 = s[r][0].y;  // odd stage: both W2
          if (goff == 0) {
            const uint32_t wv = (u < 2) ? W0 : W1;
            sg = (u & 1) ? ((wv & KO) >> 6) + KC : ((wv & KM) | KC);
            if (u == 3) n6 = ((W0 << 4) & 0x00F000F0u) | ((W1 << 8) & 0xFF0FFF0Fu);  // W0 nibble @ 4..7, W1 nibble @ 8..11
          } else if (u < 2) {
            sg = (u & 1) ? ((W0 & KO) >> 6) + KC : ((W0 & KM) | KC);
          } else if (u == 2) {
            sg = (n6 & KM) | KC;  // v = W0 nibble | (W1 nibble & 3) << 4
          } else {
            const uint32_t t3 = (n6 & 0x0C000C00u) | ((W0 << 12) & 0xF3FFF3FFu);  // v = W1 nibble >> 2 | W2 nibble << 2
            sg = ((t3 & KO) >> 6) + KC;
          }
          sg8 = sg;
        } else if constexpr (R8) {
          // g and goff are multiples of four: select the high bytes in PRMT.
          sg = __byte_perm(sw, 0, (u & 1) ? 0x4342 : 0x4140) * 16u + 0x76007600u;
          sg8 = sg;
        } else
#endif
        {
          sw >>= 16 * (ka & 1);
          scales2(sw, sg, sg8);
        }
        dequant(w[r][u].x, sg, sg8, a[r][0]);
        dequant(w[r][u].y, sg, sg8, a[r][1]);
        dequant(w[r][u].z, sg, sg8, a[r][2]);
        dequant(w[r][u].w, sg, sg8, a[r][3]);
      }
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4* px = xp[j] + (goff + u) * 8;
        uint4 xa, xb;
        if constexpr (XS) {  // XS: the same 2 x 16 B this lane would load, from the CTA tile
          const uint32_t xo = xsr + (uint32_t)((u * 2 + j) * 1024);
          asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xa.x), "=r"(xa.y), "=r"(xa.z), "=r"(xa.w) : "r"(xo));
          asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+512];" : "=r"(xb.x), "=r"(xb.y), "=r"(xb.z), "=r"(xb.w) : "r"(xo));
        } else if constexpr (COH) {  // x = inter written by gemm1 during this kernel: coherent (weak) loads after the acquire
          asm volatile("ld.global.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xa.x), "=r"(xa.y), "=r"(xa.z), "=r"(xa.w) : "l"(px) : "memory");
          asm volatile("ld.global.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb.x), "=r"(xb.y), "=r"(xb.z), "=r"(xb.w) : "l"(px + 1) : "memory");
        } else {
        asm("ld.global.nc.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xa.x), "=r"(xa.y), "=r"(xa.z), "=r"(xa.w) : "l"(px));
        asm("ld.global.nc.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb.x), "=r"(xb.y), "=r"(xb.z), "=r"(xb.w) : "l"(px + 1));
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) {
          mma16816(acc[r][0][j], a[r][0][0], a[r][0][1], a[r][0][2], a[r][0][3], xa.x, xa.y);
          mma16816(acc[r][NA - 1][j], a[r][1][0], a[r][1][1], a[r][1][2], a[r][1][3], xa.z, xa.w);
          mma16816(acc[r][0][j], a[r][2][0], a[r][2][1], a[r][2][2], a[r][2][3], xb.x, xb.y);
          mma16816(acc[r][NA - 1][j], a[r][3][0], a[r][3][1], a[r][3][2], a[r][3][3], xb.z, xb.w);
        }
      }
    }
  };
  load(wa, sa, 0);
  if (wflag != nullptr) {
    unsigned v;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(wflag) : "memory"); } while (v < need);
  }
  else if (early_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (XS) xs_issue(0u, 0);  // XS prologue
  for (int g = 0; g < n; g += 2 * U) {
    gcur = g;
    // wp/sp already name this iteration. All stage offsets stay immediate.
    load(wb, sb, R8 ? U : g + U);
    compute(wa, sa, 0);
    if (g + 2 * U < n) load(wa, sa, R8 ? 2 * U : g + 2 * U);
    compute(wb, sb, U);
#pragma unroll
    for (int j = 0; j < NB; ++j) xp[j] += 2 * U * 8;
    xsq0 += 2 * U * 8;  // XS
    if constexpr (R8) { wp += 2 * U * 32; if constexpr (S6 == 6) { sp += 48; sq += 96; } else if constexpr (S6 == 7) sp = reinterpret_cast<const uint2*>(reinterpret_cast<const uint32_t*>(sp) + 96); else sp += (2 * U / 4) * 32; }
  }
#pragma unroll
  for (int r = 0; r < MR; ++r)
#pragma unroll
  for (int j = 0; j < NB; ++j)
#pragma unroll
    for (int c = 0; c < 4; ++c) accout[r][j][c] = acc[r][0][j][c] + (NA == 2 ? acc[r][NA - 1][j][c] : 0.f);
  if constexpr (XS) asm volatile("cp.async.wait_all;" ::: "memory");  // XS
}

// bet D: main_loop_r8 with the per-warp 2-stage register ring replaced by a warp-private per-thread cp.async (LDGSTS) smem
// ring: XFR_RING slots x 2304 B per warp, XFR_RING - 1 stages in flight during compute at zero register cost. Each lane copies and
// reads only its own 16 B x 4 (+ its scale words), so the only synchronization is cp.async.wait_group; a slot is refilled only
// after compute() consumed its LDS results. Spec (S6) kernels only; x path as main_loop_r8.
template <int NB, int U, int MR, int NBM, bool COH = false, bool R8 = true, int S6 = 0>
__device__ __forceinline__ void main_loop_r8_ring(float (&accout)[MR][NBM][4], const __nv_bfloat16* const (&xr)[NBM],
                                          const uint4* wp, const uint2* sp, size_t wstride, size_t sstride,
                                          int n, int g_begin, bool early_wait, const unsigned* wflag, unsigned need, uint32_t rb) {
  static_assert(R8 && U == 4 && MR == 1 && NBM == 2 && (S6 == 6 || S6 == 7));
  constexpr int NA = (NB == 1 && MR == 1) ? 2 : 1;
  float acc[MR][NA][NB][4];
#pragma unroll
  for (int r = 0; r < MR; ++r)
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][a][j][0] = acc[r][a][j][1] = acc[r][a][j][2] = acc[r][a][j][3] = 0.f;
  constexpr int SU = U >= 4 ? U / 4 : 1;  // scale words per stage (one uint2 covers 4 kgroups)
  constexpr int NS = XFR_RING, SLOT = 2304;
  int gcur = 0;
  const int lane_ = (int)(threadIdx.x & 31);
  // SC6R8 chunk = 2 stages (8 kgroups) of one lane = 3 words W0, W1 (even stage) and W2 (odd stage), see main_loop_r8. S6 6: sp = the
  // lane's (W0, W1) uint2 slot, sq = its W2 u32 slot; S6 7: sp = the lane's W0 u32 slot, W1 / W2 at +32 / +64 u32.
  const uint32_t* sq = reinterpret_cast<const uint32_t*>(sp) + 64 - lane_;
  uint32_t n6 = 0u;
  (void)sq; (void)n6; (void)wstride; (void)sstride; (void)g_begin;
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const uint32_t soff = 2048u - 8u * (uint32_t)lane_;  // slot + 2048 + lane * 8 (rb carries lane * 16)
  uint32_t sl[NS];
#pragma unroll
  for (int i = 0; i < NS; ++i) sl[i] = rb + (uint32_t)(i * SLOT);
  // issue one stage into slot d: go = kgroup offset from the current chunk (0 / U / 2U / 3U / 4U, compile-time at every call)
  auto issue = [&](uint32_t d, int go) {
#pragma unroll
    for (int u = 0; u < U; ++u)
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(d + (uint32_t)(u * 512)), "l"(wp + (size_t)(go + u) * 32), "l"(pol) : "memory");
    const uint32_t ds = d + soff;
    const int c = go / (2 * U);
    const bool odd = ((go / U) & 1) != 0;
    if constexpr (S6 == 6) {
      if (odd) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(ds), "l"(sq + c * 96) : "memory");
      else asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(ds), "l"(sp + c * 48) : "memory");
    } else {
      const uint32_t* q = reinterpret_cast<const uint32_t*>(sp) + c * 96;
      if (odd) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(ds), "l"(q + 64) : "memory");
      else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(ds), "l"(q) : "memory");
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(ds + 4u), "l"(q + 32) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  auto lds = [&](uint32_t d, bool odd, uint4 (*w)[U], uint2 (*s)[SU]) {
#pragma unroll
    for (int u = 0; u < U; ++u)
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0][u].x), "=r"(w[0][u].y), "=r"(w[0][u].z), "=r"(w[0][u].w) : "r"(d + (uint32_t)(u * 512)) : "memory");
    const uint32_t ds = d + soff;
    if (odd) { uint32_t w2; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w2) : "r"(ds) : "memory"); s[0][0] = make_uint2(w2, w2); }
    else asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(s[0][0].x), "=r"(s[0][0].y) : "r"(ds) : "memory");
  };
  const uint4* xp[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) xp[j] = reinterpret_cast<const uint4*>(xr[j] + g_begin * 64);
  auto xld = [&](uint4 (&xs)[U][NB][2], int goff) {  // E3: the stage's x loads, issued before its cp.async wait
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4* px = xp[j] + (goff + u) * 8;
        uint4& xa = xs[u][j][0]; uint4& xb = xs[u][j][1];
        if constexpr (COH) {
          asm volatile("ld.global.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xa.x), "=r"(xa.y), "=r"(xa.z), "=r"(xa.w) : "l"(px) : "memory");
          asm volatile("ld.global.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb.x), "=r"(xb.y), "=r"(xb.z), "=r"(xb.w) : "l"(px + 1) : "memory");
        } else {
          asm("ld.global.nc.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xa.x), "=r"(xa.y), "=r"(xa.z), "=r"(xa.w) : "l"(px));
          asm("ld.global.nc.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb.x), "=r"(xb.y), "=r"(xb.z), "=r"(xb.w) : "l"(px + 1));
        }
      }
  };
  auto compute = [&](uint4 (*w)[U], uint2 (*s)[SU], int goff, const uint4 (&xs)[U][NB][2]) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      uint32_t a[MR][4][4];
#pragma unroll
      for (int r = 0; r < MR; ++r) {
        const int ka = gcur + goff + u;  // absolute kgroup within the slice: selects the scale half-word
        uint32_t sw = ((ka & 3) < 2) ? s[r][u >> 2].x : s[r][u >> 2].y;
        uint32_t sg, sg8;
#ifdef NSCALE
        if constexpr (R8 && (S6 == 6 || S6 == 7)) {
          // bf16(|s| * 2^119) = 16 c + 0x7600 = 16 v + 0x7C00 (v = c - 96 in 0..63; 0x7C00 has no bit in 4..9): field at bits 4..9
          // -> (w & 0x03F003F0) | K, field at bits 10..15 -> ((w & 0xFC00FC00) >> 6) + K (LOP3 + LEA.HI); the same 2 ops as PRMT + LEA
          constexpr uint32_t KM = 0x03F003F0u, KO = 0xFC00FC00u, KC = 0x7C007C00u;
          const uint32_t W0 = s[r][0].x, W1 = s[r][0].y;  // odd stage: both W2
          if (goff == 0) {
            const uint32_t wv = (u < 2) ? W0 : W1;
            sg = (u & 1) ? ((wv & KO) >> 6) + KC : ((wv & KM) | KC);
            if (u == 3) n6 = ((W0 << 4) & 0x00F000F0u) | ((W1 << 8) & 0xFF0FFF0Fu);  // W0 nibble @ 4..7, W1 nibble @ 8..11
          } else if (u < 2) {
            sg = (u & 1) ? ((W0 & KO) >> 6) + KC : ((W0 & KM) | KC);
          } else if (u == 2) {
            sg = (n6 & KM) | KC;  // v = W0 nibble | (W1 nibble & 3) << 4
          } else {
            const uint32_t t3 = (n6 & 0x0C000C00u) | ((W0 << 12) & 0xF3FFF3FFu);  // v = W1 nibble >> 2 | W2 nibble << 2
            sg = ((t3 & KO) >> 6) + KC;
          }
          sg8 = sg;
        } else if constexpr (R8) {
          // g and goff are multiples of four: select the high bytes in PRMT.
          sg = __byte_perm(sw, 0, (u & 1) ? 0x4342 : 0x4140) * 16u + 0x76007600u;
          sg8 = sg;
        } else
#endif
        {
          sw >>= 16 * (ka & 1);
          scales2(sw, sg, sg8);
        }
        dequant(w[r][u].x, sg, sg8, a[r][0]);
        dequant(w[r][u].y, sg, sg8, a[r][1]);
        dequant(w[r][u].z, sg, sg8, a[r][2]);
        dequant(w[r][u].w, sg, sg8, a[r][3]);
      }
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4 xa = xs[u][j][0], xb = xs[u][j][1];
#pragma unroll
        for (int r = 0; r < MR; ++r) {
          mma16816(acc[r][0][j], a[r][0][0], a[r][0][1], a[r][0][2], a[r][0][3], xa.x, xa.y);
          mma16816(acc[r][NA - 1][j], a[r][1][0], a[r][1][1], a[r][1][2], a[r][1][3], xa.z, xa.w);
          mma16816(acc[r][0][j], a[r][2][0], a[r][2][1], a[r][2][2], a[r][2][3], xb.x, xb.y);
          mma16816(acc[r][NA - 1][j], a[r][3][0], a[r][3][1], a[r][3][2], a[r][3][3], xb.z, xb.w);
        }
      }
    }
  };
  // E1 invariant: n % (2 * U) == 0 on every call (n = kg_per_split / KSC = 64 / KS / KSC; the spec launches that reach this
  // loop require KS == 1 and KSC is 1 / 2 / 4 -> n = 64 / 32 / 16), so the first in-loop issue (stage g + U) is always in range.
  // prefill NS - 1 stages (W / scales never depend on the flag or the PDL predecessor), then the wait, as main_loop_r8
#pragma unroll
  for (int i = 0; i < NS - 1; ++i) { if (i * U < n) issue(sl[i], i * U); else asm volatile("cp.async.commit_group;" ::: "memory"); }
  if (wflag != nullptr) {
    unsigned v;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(wflag) : "memory"); } while (v < need);
  }
  else if (early_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
  for (int g = 0; g < n; g += 2 * U) {
    gcur = g;
    { uint4 xs[U][NB][2]; xld(xs, 0);  // E3
    if (NS == 2 || g + (NS - 1) * U < n) issue(sl[NS - 1], (NS - 1) * U); else asm volatile("cp.async.commit_group;" ::: "memory");  // E1: n % 8 == 0
    asm volatile("cp.async.wait_group %0;" :: "n"(NS - 1) : "memory");
    { uint4 w[MR][U]; uint2 s[MR][SU]; lds(sl[0], false, w, s); compute(w, s, 0, xs); } }
    { uint4 xs[U][NB][2]; xld(xs, U);  // E3
    if (g + NS * U < n) issue(sl[0], NS * U); else asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group %0;" :: "n"(NS - 1) : "memory");
    { uint4 w[MR][U]; uint2 s[MR][SU]; lds(sl[1], true, w, s); compute(w, s, U, xs); } }
    { const uint32_t t0 = sl[0], t1 = sl[1];
#pragma unroll
      for (int i = 0; i + 2 < NS; ++i) sl[i] = sl[i + 2];
      sl[NS - 2] = t0; sl[NS - 1] = t1; }
#pragma unroll
    for (int j = 0; j < NB; ++j) xp[j] += 2 * U * 8;
    wp += 2 * U * 32; if constexpr (S6 == 6) { sp += 48; sq += 96; } else sp = reinterpret_cast<const uint2*>(reinterpret_cast<const uint32_t*>(sp) + 96);
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll
  for (int r = 0; r < MR; ++r)
#pragma unroll
  for (int j = 0; j < NB; ++j)
#pragma unroll
    for (int c = 0; c < 4; ++c) accout[r][j][c] = acc[r][0][j][c] + (NA == 2 ? acc[r][NA - 1][j][c] : 0.f);
}


template <int NBM, int U, int KSC, int MR, bool GATED, bool IA = false, bool AC = false, int FIXED_M = 0, int PGM = 0, int S6 = 0>
__device__ __forceinline__ void gemm_r8_body(
    const __nv_bfloat16* __restrict__ X, const uint4* __restrict__ Wp, const uint2* __restrict__ Sp,
    const float* __restrict__ gs, const int* meta, const int* sorted_route,
    void* __restrict__ out, int RT, int kg_per_split, int out_rows, int e_base, IAArgs ia, FArgs fa, ACArgs ac) {
  constexpr int KG = 64;
  constexpr int T = NBM * 8;
  constexpr int RTC = 4 / KSC;
#ifdef NSCALE
  constexpr bool R8 = (!IA && !AC && NBM == 2 && U == 4 && MR == 1 && ((GATED && KSC == 1) || (!GATED && (KSC == 2 || (KSC == 4 && PGM == 5)))));
#else
  constexpr bool R8 = false;
#endif
  __shared__ float red[(KSC > 1) ? 4 * MR * NBM * 4 * 32 : 1];
  constexpr bool XFR_ON = R8 && FIXED_M > 0 && S6 != 0 && XFR_RING > 0 && (!XFR_G1ONLY || GATED);  // ring: S6 spec kernels only
  uint32_t xfr_base = 0u;
  if constexpr (XFR_ON) { xfr_base = (uint32_t)__cvta_generic_to_shared(zxfr_ring); }  // XS: namespace-scope ring
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int el, t0, ntok, base;
  unsigned tm = 0xFFu;  // AC: tokens routed to the current item's expert (all M tokens without AF_TM)
  int cur_item = blockIdx.y;
  const bool FL = !IA && fa.flags != nullptr;
  __shared__ int s_info[4];
  __shared__ int s_rows[128];
  __shared__ int rk_cc[(GATED && MR == 1) ? 16 * 32 : 1];
  __shared__ int rk_off[(GATED && MR == 1) ? 32 : 1];
  __shared__ __align__(16) int rk_m[(GATED && MR == 1) ? 8 + 4 * 128 : 4];
  __shared__ int rk_srt[(GATED && MR == 1) ? 512 : 1];
  bool rk_self = false;
  auto body = [&]() {
  if constexpr (R8) {
    // Recompute warp-derived row/K indices per item instead of keeping them
    // live across the item loop. The volatile special-register read prevents hoisting.
    unsigned tid_now; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_now));
    warp = tid_now >> 5;
  }
  if (GATED && !FL && ((!GATED && FIXED_M > 0) || fa.ss != nullptr) && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)
    for (int i = threadIdx.x; i < fa.nss; i += blockDim.x) fa.ss[i] = 0.f;
  int e = e_base + el;
  int nb = (ntok + 7) >> 3;
  constexpr bool RX = SM_RIDX && !GATED && !AC && (IA || MR == 2 || SM_RIDX_MR1) && NBM <= 4;  // RIDX (route-indexed y / ss)
  if constexpr (RX && !IA) {  // align's sorted_route: complete before gemm1's griddepcontrol.wait (as meta)
    if (lane < ntok) s_rows[32 * warp + lane] = sorted_route[base + lane];
    __syncwarp();
  }
  int rtl = warp / KSC, kp = warp % KSC;
  int rt0 = (blockIdx.x * RTC + rtl) * MR;
  int ks = blockIdx.z;
  int gid = lane >> 2, q = lane & 3;

  const __nv_bfloat16* xr[NBM];
#pragma unroll
  for (int j = 0; j < NBM; ++j) {
    int slot = 8 * j + gid;
    if (slot >= ntok) slot = 0;
    const int tt = ((tm >> ((8 * j + gid) & 31)) & 1u) ? (8 * j + gid) : (__ffs(tm) - 1);  // AC column token (or a routed stand-in)
    int row = AC ? (GATED ? tt : base + tt) : (IA && GATED) ? s_rows[slot] : GATED ? (sorted_route[base + slot] >> 3) : (base + slot);
    xr[j] = X + (size_t)row * 4096 + 16 * q;
  }
  int kgw = kg_per_split / KSC;
  int g_begin = ks * kg_per_split + kp * kgw;
  const uint4* wp = Wp + ((size_t)(e * RT + rt0) * KG + g_begin) * 32 + lane;
  constexpr int S6M = (FIXED_M > 0 && R8) ? S6 : 0;  // SC6R8 only in the spec kernels (exact d16/d32); 3072 B per 16-row tile
  const uint2* sp = (S6M == 6) ? Sp + (size_t)(e * RT + rt0) * 384 + (size_t)(g_begin / 8) * 48 + lane
                  : (S6M == 7) ? reinterpret_cast<const uint2*>(reinterpret_cast<const uint32_t*>(Sp) + (size_t)(e * RT + rt0) * 768 + (size_t)(g_begin / 8) * 96 + lane)
                               : Sp + ((size_t)(e * RT + rt0) * (KG / 4) + g_begin / 4) * 32 + lane;

  float pw0[MR], pw8[MR];
#pragma unroll
  for (int r = 0; r < MR; ++r) {
    pw0[r] = pw8[r] = 1.f;
    if (!GATED && ((!GATED && FIXED_M > 0) || fa.ss != nullptr)) {
      int col = (rt0 + r) * 16 + gid;
      pw0[r] = 1.f + __bfloat162float(fa.pnw[col]); pw8[r] = 1.f + __bfloat162float(fa.pnw[col + 8]);
    }
  }
  float acc[MR][NBM][4];
#pragma unroll
  for (int r = 0; r < MR; ++r)
#pragma unroll
  for (int j = 0; j < NBM; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  int kgw_ = kgw;
  uint32_t xfr_rb = 0u;
  if constexpr (XFR_ON) { unsigned t_; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t_)); xfr_rb = xfr_base + (t_ >> 5) * (uint32_t)(XFR_RING * 2304) + (t_ & 31u) * 16u; }
  switch (nb) {
#define RUNCASE(NBX) case NBX: if (NBX <= NBM) if constexpr (R8 && S6M != 0 && XFR_RING > 0 && NBX <= XFR_NBMAX && (!XFR_G1ONLY || GATED)) main_loop_r8_ring<(NBX <= NBM ? NBX : 1), U, MR, NBM, !GATED, true, S6M>(acc, xr, wp, sp, (size_t)KG * 32, (size_t)(KG / 4) * 32, kgw_, g_begin, !GATED, (!GATED && FL) ? fa.flags + cur_item : nullptr, fa.need1, xfr_rb); else if constexpr (R8) main_loop_r8<(NBX <= NBM ? NBX : 1), U, MR, NBM, !GATED, true, S6M>(acc, xr, wp, sp, (size_t)KG * 32, (size_t)(KG / 4) * 32, kgw_, g_begin, !GATED, (!GATED && FL) ? fa.flags + cur_item : nullptr, fa.need1, xfr_base); else main_loop<(NBX <= NBM ? NBX : 1), U, MR, NBM, !GATED>(acc, xr, wp, sp, (size_t)KG * 32, (size_t)(KG / 4) * 32, kgw_, g_begin, !GATED, (!GATED && FL) ? fa.flags + cur_item : nullptr, fa.need1); break;
    RUNCASE(1) RUNCASE(2) RUNCASE(3) RUNCASE(4) RUNCASE(5) RUNCASE(6) RUNCASE(7) RUNCASE(8)
#undef RUNCASE
    default: break;
  }
  if constexpr (GATED && MR == 1) if (rk_self && cur_item == (int)blockIdx.y) { asm volatile("griddepcontrol.wait;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;"); }
  if (!IA && MR == 1 && !(GATED && FL)) asm volatile("griddepcontrol.launch_dependents;");
  if (KSC > 1) {
    if (kp > 0) {
#pragma unroll
      for (int j = 0; j < NBM; ++j)
        if (j < nb)
#pragma unroll
          for (int r = 0; r < MR; ++r)
#pragma unroll
          for (int c = 0; c < 4; ++c) red[(((warp * MR + r) * NBM + j) * 4 + c) * 32 + lane] = acc[r][j][c];
    }
    __syncthreads();
    if (kp > 0) return;  // (from the per-item body)
#pragma unroll
    for (int k2 = 1; k2 < KSC; ++k2)
#pragma unroll
      for (int j = 0; j < NBM; ++j)
        if (j < nb)
#pragma unroll
          for (int r = 0; r < MR; ++r)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[r][j][c] += red[((((warp + k2) * MR + r) * NBM + j) * 4 + c) * 32 + lane];
  }

  // align's metadata is immutable throughout this launch. Reload the compact
  // output row after compute so it does not occupy a register across the K loop.
  if constexpr (R8 && GATED) base = ((const volatile int*)meta)[META_ITEMS + 4 * cur_item + 2];
  float gsc = gs[e] * 128.0f;
  if (GATED) {
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
    for (int r = 0; r < MR; ++r) {
    int col = (rt0 + r) * 8 + gid;
#pragma unroll
    for (int j = 0; j < NBM; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int slot = 8 * j + 2 * q + h;
        if (AC ? (((tm >> (slot & 31)) & 1u) && slot < 8) : (slot < ntok)) {
          float gt = acc[r][j][h] * gsc, up = acc[r][j][2 + h] * gsc;
          float v = gt / (1.f + __expf(-gt)) * up;
          o[(size_t)(base + slot) * 4096 + col] = __float2bfloat16_rn(v);
        }
      }
    }
    }
    // ALLCOL: item k's ss rows (k * 8 .. + 7) are zeroed by its blockIdx.x == 0 CTA (warp 0, a barrier participant) before the
    // flag release below; gemm2 adds into them only after acquiring the item's flag.
    if (AC && blockIdx.x == 0 && ((!GATED && FIXED_M > 0) || fa.ss != nullptr) && threadIdx.x < 8) fa.ss[base + threadIdx.x] = 0.f;
    if (FL) {
      asm volatile("bar.sync 1, %0;" :: "r"(RTC * 32) : "memory");  // the RTC writer warps (kp == 0) have stored
      if (threadIdx.x == 0) { __threadfence(); atomicAdd(fa.flags + cur_item, 1u); }
    }
  } else if (((!GATED && FIXED_M > 0) || fa.ss != nullptr)) {
    float* o = reinterpret_cast<float*>(out);
    float ssp[NBM][2];
#pragma unroll
    for (int j = 0; j < NBM; ++j) ssp[j][0] = ssp[j][1] = 0.f;
#pragma unroll
    for (int r = 0; r < MR; ++r) {
      int col = (rt0 + r) * 16 + gid;
      float w0 = 1.f + __bfloat162float(fa.pnw[col]), w8 = 1.f + __bfloat162float(fa.pnw[col + 8]);
#pragma unroll
      for (int j = 0; j < NBM; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          int slot = 8 * j + 2 * q + h;
          float y0 = acc[r][j][h] * gsc * w0, y8 = acc[r][j][2 + h] * gsc * w8;
          ssp[j][h] += y0 * y0 + y8 * y8;
          if (AC ? (((tm >> (slot & 31)) & 1u) && slot < 8) : (slot < ntok)) {
            if constexpr (RX) {
              const int orow = IA ? s_rows[slot] : s_rows[32 * warp + slot];
              o[(size_t)orow * 4096 + col] = y0;
              o[(size_t)orow * 4096 + col + 8] = y8;
            } else {
            o[(size_t)(base + slot) * 4096 + col] = y0;
            o[(size_t)(base + slot) * 4096 + col + 8] = y8;
            }
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NBM; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float v = ssp[j][h];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        int slot = 8 * j + 2 * q + h;
        if constexpr (RX) {
          if (gid == 0 && j < nb && slot < ntok) atomicAdd(fa.ss + (IA ? s_rows[slot] : s_rows[32 * warp + slot]), v);
        } else {
        if (gid == 0 && j < nb && (AC ? (((tm >> (slot & 31)) & 1u) && slot < 8) : (slot < ntok))) atomicAdd(fa.ss + base + slot, v);
        }
      }
  } else {
    float* o = reinterpret_cast<float*>(out) + (size_t)ks * out_rows * 4096;
#pragma unroll
    for (int r = 0; r < MR; ++r) {
    int col = (rt0 + r) * 16 + gid;
#pragma unroll
    for (int j = 0; j < NBM; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int slot = 8 * j + 2 * q + h;
        if (slot < ntok) {
          o[(size_t)(base + slot) * 4096 + col] = acc[r][j][h] * gsc;
          o[(size_t)(base + slot) * 4096 + col + 8] = acc[r][j][2 + h] * gsc;
        }
      }
    }
    }
  }
  };
  if constexpr (IA) {
    asm volatile("griddepcontrol.launch_dependents;");
    // <= 128 routes, one per thread; ranks by route order (deterministic, identical in every CTA)
    __shared__ int s_e[128];
    int r = threadIdx.x;
    int ev = -1;
    if (r < ia.nr) {
      ev = ia.ids[r] - ia.ls;
      if (ev < 0 || ev >= ia.NL) ev = -1;
    }
    s_e[r] = ev;
    if (r == 0) s_info[3] = 0;
    __syncthreads();
    bool valid = ev >= 0;
    int rank = 0, cnt = 0, off = 0, idx = 0;
    for (int k = 0; k < ia.nr; ++k) {
      int ek = s_e[k];
      bool same = ek == ev;
      rank += same && k < r;
      cnt += same;
      off += ek >= 0 && ek < ev;
    }
    __shared__ int s_first[128];
    s_first[r] = (valid && rank == 0) ? ev : -1;
    __syncthreads();
    for (int k = 0; k < ia.nr; ++k) {
      int fk = s_first[k];
      idx += fk >= 0 && fk < ev;
    }
    bool leader = valid && rank == 0;
    if (leader) atomicAdd(&s_info[3], 1);
    __syncthreads();
    if (GATED && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {  // gemm1 only: gemm2 (IA) recomputes the same ranks itself
      if (r < ia.nr) ia.route_pos[r] = valid ? off + rank : -1;
      if (valid) ia.sorted[off + rank] = r;
      if (leader) { ia.meta[META_CNT + ev] = cnt; ia.meta[META_OFF + ev] = off; *reinterpret_cast<int4*>(ia.meta + META_ITEMS + 4 * idx) = make_int4(ev << 16, min(T, cnt), off, 0); }
      if (r == 0) ia.meta[META_NI] = s_info[3];
    }
    __syncthreads();
    if ((int)blockIdx.y >= s_info[3]) {
      // gemm2 must not complete before gemm1 (norm2 reads gemm1's route_pos after waiting on gemm2 only)
      if (!GATED) asm volatile("griddepcontrol.wait;" ::: "memory");
      return;
    }
    const int nI = s_info[3];
    for (int it = blockIdx.y; it < nI; it += gridDim.y) {
      if (leader && idx == it) { s_info[0] = ev; s_info[1] = cnt; s_info[2] = off; }
      __syncthreads();
      if (valid && ev == s_info[0]) s_rows[rank] = (GATED || !SM_RIDX) ? (r >> 3) : r;  // IA gemm2 (always RX): route index
      __syncthreads();
      el = s_info[0]; t0 = 0; ntok = min(T, s_info[1]); base = s_info[2];
      body();
      __syncthreads();  // s_info / s_rows / red reuse
    }
    return;
  } else {
    if constexpr (AC) {
      // ALLCOL (<= 8 tokens, <= 32 local experts). gemm1 is launched plain (no in-call predecessor; its ids and x are graph
      // inputs or outputs of completed kernels) and releases gemm2 at entry; gemm2 reads only ids before its per-item acquire.
      if (GATED) asm volatile("griddepcontrol.launch_dependents;");
      int i0, i1;
      const unsigned mask = ac_mask(ac, lane, i0, i1);
      const int ni = __popc(mask);
      const unsigned all_tok = (1u << (ac.nr >> 3)) - 1u;
      unsigned m = mask;
      for (int k = 0; k < (int)blockIdx.y && m; ++k) m &= m - 1;  // lowest set bit of m = this CTA's first item
      // AC_MASK_READY
      for (int item = blockIdx.y; item < ni; item += gridDim.y) {
        cur_item = item;
        el = __ffs(m) - 1; t0 = 0; ntok = ac.nr >> 3; base = item * 8;
        tm = AF_TM ? ac_tm(i0, i1, el) : all_tok;
        body();
        __syncthreads();  // red reuse (AC)
        for (int k = 0; k < (int)gridDim.y && m; ++k) m &= m - 1;
      }
      return;
    }
    if constexpr (GATED && MR == 1) rk_self = fa.rk_ids != nullptr && (int)(blockIdx.y * gridDim.x + blockIdx.x) < fa.rk_w1;
    if (!rk_self) {
    if (GATED) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (MR == 2 || (GATED && FL)) asm volatile("griddepcontrol.launch_dependents;");
    }
    // CTAs loop over items y, y + gridDim.y, ... (grid.y sized near the expected item count: few early-exit CTAs to
    // churn through the tail and gate the dependent launch)
    if constexpr (MR == 1) {
      if constexpr (GATED) if (rk_self) {
          // RK routing (<= 512 routes, <= 32 local experts) from graph inputs only, = align's deterministic ranks.
          // Keep the original four-slot arrays and clear footprint: shrinking them
          // perturbs R8 register allocation. Fixed nr still folds the active chunks.
          const int nr = FIXED_M > 0 ? FIXED_M * 8 : fa.rk_nr, lsr = fa.rk_ls, NLr = fa.rk_nl, nch = (nr + 31) >> 5;
          int ev[4], rk[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int c = warp + 4 * i, r = c * 32 + lane;
            ev[i] = (c < nch && r < nr) ? __ldcg(fa.rk_ids + r) - lsr : -1;
          }
          {  // XPF
            const int ncta = (int)(gridDim.x * gridDim.y), lin = (int)(blockIdx.y * gridDim.x + blockIdx.x), nl8 = (nr >> 3) * 64;
            for (int li = lin + ncta * (int)threadIdx.x; li < nl8 && threadIdx.x < 4; li += ncta * 4)
              asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(X) + (size_t)li * 128));
          }
          for (int i = threadIdx.x; i < 16 * 32; i += 128) rk_cc[i] = 0;
          __syncthreads();
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int c = warp + 4 * i;
            if ((unsigned)ev[i] >= (unsigned)NLr) ev[i] = -1;
            const unsigned peers = __match_any_sync(0xffffffffu, ev[i]);
            rk[i] = __popc(peers & ((1u << lane) - 1u));
            if (ev[i] >= 0 && rk[i] == 0 && c < nch) rk_cc[c * 32 + ev[i]] = __popc(peers);
          }
          __syncthreads();
          if (warp == 0) {
            int run = 0;
            for (int c = 0; c < nch; ++c) { const int t = rk_cc[c * 32 + lane]; rk_cc[c * 32 + lane] = run; run += t; }
            const int cnt = lane < NLr ? run : 0, nI = (cnt + T - 1) / T;
            int sc = cnt, sn = nI;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int a = __shfl_up_sync(0xffffffffu, sc, o), b = __shfl_up_sync(0xffffffffu, sn, o);
              if (lane >= o) { sc += a; sn += b; }
            }
            const int off = sc - cnt;
            int ib = sn - nI;
            rk_off[lane] = off;
            for (int t = 0; t < cnt; t += T) { *reinterpret_cast<int4*>(rk_m + 8 + 4 * ib) = make_int4((lane << 16) | t, min(T, cnt - t), off + t, 0); ++ib; }
            if (lane == 31) rk_m[0] = sn;
          }
          __syncthreads();
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int c = warp + 4 * i, r = c * 32 + lane;
            if (c < nch && r < nr && ev[i] >= 0) rk_srt[rk_off[ev[i]] + rk_cc[c * 32 + ev[i]] + rk[i]] = r;
          }
          __syncthreads();
          meta = rk_m - META_NI;
          sorted_route = rk_srt;
      }
      if constexpr ((PGM == 5 || PGM == 6) && !GATED) {
        const int fl = (int)fa.need2;  // LF (0 = all items)
        if (PGM == 6) asm volatile("griddepcontrol.launch_dependents;");  // hybrid main: let the fine grid in as soon as main is resident
        const int fni = ((const volatile int*)meta)[META_NI];
        const int fsplit = fl > 0 ? max(0, fni - fl) : (PGM == 5 ? 0 : fni);
        const int f0 = PGM == 5 ? fsplit : 0, f1 = PGM == 5 ? fni : fsplit;
        for (int item = f0 + (int)blockIdx.y; item < f1; item += gridDim.y) {
          cur_item = item;
          const int4 rec = *reinterpret_cast<const int4*>(meta + META_ITEMS + 4 * item);
          el = rec.x >> 16; t0 = rec.x & 0xFFFF;
          ntok = rec.y;
          base = rec.z;
          body();
          __syncthreads();  // red reuse
        }
        if (PGM == 5 && fl > 0 && blockIdx.x == 0 && blockIdx.y == 0) asm volatile("griddepcontrol.wait;" ::: "memory");  // fine done => main done
      } else {
      // Reload the immutable item count at each item boundary to avoid a spill.
      const int ni = meta[META_NI];
      for (int item = blockIdx.y; item < (R8 ? ((const volatile int*)meta)[META_NI] : ni); item += gridDim.y) {
        cur_item = item;
        const int4 rec = *reinterpret_cast<const int4*>(meta + META_ITEMS + 4 * item);
        el = rec.x >> 16; t0 = rec.x & 0xFFFF;
        ntok = rec.y;
        base = rec.z;
        body();
        __syncthreads();  // red reuse
      }
      }
      if constexpr (GATED) if (rk_self && (int)blockIdx.y >= rk_m[0]) { asm volatile("griddepcontrol.wait;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;"); }
    } else {  // verify: one item per CTA (grid.y = max_items), exactly the champion's path
      const int item = blockIdx.y;
      const int nI2 = meta[META_NI];
      if (item >= nI2) return;
      int it = meta[META_ITEMS + 4 * item];
      el = it >> 16; t0 = it & 0xFFFF;
      ntok = min(T, meta[META_CNT + el] - t0);
      base = meta[META_OFF + el] + t0;
      body();
      // overflow (grid.y < items, rare): this CTA also runs items y + k * gridDim.y
#pragma unroll 1
      for (int item2 = item + gridDim.y; item2 < nI2; item2 += gridDim.y) {
        __syncthreads();
        cur_item = item2;
        int it2 = meta[META_ITEMS + 4 * item2];
        el = it2 >> 16; t0 = it2 & 0xFFFF;
        ntok = min(T, meta[META_CNT + el] - t0);
        base = meta[META_OFF + el] + t0;
        body();
      }
    }
  }
}

template <>
__global__ void __launch_bounds__(128, 6) gemm_kernel<2,4,1,1,true,false,false>(
    const __nv_bfloat16* __restrict__ X, const uint4* __restrict__ Wp, const uint2* __restrict__ Sp,
    const float* __restrict__ gs, const int* meta, const int* sorted_route,
    void* __restrict__ out, int RT, int kg_per_split, int out_rows, int e_base, IAArgs ia, FArgs fa, ACArgs ac) {
  gemm_r8_body<2,4,1,1,true,false,false>(X, Wp, Sp, gs, meta, sorted_route, out, RT, kg_per_split, out_rows, e_base, ia, fa, ac);
}

template<int FIXED_M, int S6 = 0>
__global__ void __launch_bounds__(128, 6) gemm1_spec_kernel(
    const __nv_bfloat16* __restrict__ X, const uint4* __restrict__ Wp, const uint2* __restrict__ Sp,
    const float* __restrict__ gs, const int* meta, const int* sorted_route,
    void* __restrict__ out, int RT, int kg_per_split, int out_rows, int e_base, IAArgs ia, FArgs fa, ACArgs ac) {
  gemm_r8_body<2,4,1,1,true,false,false,FIXED_M,0,S6>(X, Wp, Sp, gs, meta, sorted_route, out, RT, kg_per_split, out_rows, e_base, ia, fa, ac);
}

template <>
__global__ void __launch_bounds__(128, 6) gemm_kernel<2,4,2,1,false,false,false>(
    const __nv_bfloat16* __restrict__ X, const uint4* __restrict__ Wp, const uint2* __restrict__ Sp,
    const float* __restrict__ gs, const int* meta, const int* sorted_route,
    void* __restrict__ out, int RT, int kg_per_split, int out_rows, int e_base, IAArgs ia, FArgs fa, ACArgs ac) {
  gemm_r8_body<2,4,2,1,false,false,false>(X, Wp, Sp, gs, meta, sorted_route, out, RT, kg_per_split, out_rows, e_base, ia, fa, ac);
}
template<int FIXED_M, int S6 = 0>
__global__ void __launch_bounds__(128, 6) gemm2_fine_kernel(
    const __nv_bfloat16* __restrict__ X, const uint4* __restrict__ Wp, const uint2* __restrict__ Sp,
    const float* __restrict__ gs, const int* meta, const int* sorted_route,
    void* __restrict__ out, int RT, int kg_per_split, int out_rows, int e_base, IAArgs ia, FArgs fa, ACArgs ac) {
  gemm_r8_body<2,4,4,1,false,false,false,FIXED_M,5,S6>(X, Wp, Sp, gs, meta, sorted_route, out, RT, kg_per_split, out_rows, e_base, ia, fa, ac);
}
template<int FIXED_M, int S6 = 0>
__global__ void __launch_bounds__(128, 6) gemm2_main_kernel(
    const __nv_bfloat16* __restrict__ X, const uint4* __restrict__ Wp, const uint2* __restrict__ Sp,
    const float* __restrict__ gs, const int* meta, const int* sorted_route,
    void* __restrict__ out, int RT, int kg_per_split, int out_rows, int e_base, IAArgs ia, FArgs fa, ACArgs ac) {
  gemm_r8_body<2,4,2,1,false,false,false,FIXED_M,6,S6>(X, Wp, Sp, gs, meta, sorted_route, out, RT, kg_per_split, out_rows, e_base, ia, fa, ac);
}
template<int FIXED_M, int S6 = 0>
__global__ void __launch_bounds__(128, 6) gemm2_spec_kernel(
    const __nv_bfloat16* __restrict__ X, const uint4* __restrict__ Wp, const uint2* __restrict__ Sp,
    const float* __restrict__ gs, const int* meta, const int* sorted_route,
    void* __restrict__ out, int RT, int kg_per_split, int out_rows, int e_base, IAArgs ia, FArgs fa, ACArgs ac) {
  // Dispatch proves fa.ss != nullptr; keep the flag-null test opaque so ptxas
  // preserves the two continuing R8 loops' register assignment and schedule.
  gemm_r8_body<2,4,2,1,false,false,false,FIXED_M,0,S6>(X, Wp, Sp, gs, meta, sorted_route, out, RT, kg_per_split, out_rows, e_base, ia, fa, ac);
}

#endif

template <int NBM, int U, int KSC, int MR, bool GATED, bool IA>
__device__ __forceinline__ void dummy_epi() {}


// fused-ss norm: grid (M, 8) x 64 threads x 8 columns; y already scaled by (1 + w), ss[route] = sum y^2
__global__ void __launch_bounds__(64) norm2_kernel(const float* y, const float* ss,
                                                  const int* route_pos, const float* __restrict__ topk_w,
                                                  __nv_bfloat16* __restrict__ out, float eps) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  int t = blockIdx.x, c0 = blockIdx.y * 512 + threadIdx.x * 8;
  int p[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) p[s] = route_pos[t * 8 + s];
  float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  // branch-free: every route's loads are issued together (invalid routes read row 0 and get weight 0)
  float4 v0[8], v1[8];
  float sv[8], tw[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int q = p[s] >= 0 ? p[s] : 0;
    const float4* py = reinterpret_cast<const float4*>(y + (size_t)q * 4096 + c0);
    v0[s] = py[0]; v1[s] = py[1];
    sv[s] = ss[q];
    tw[s] = topk_w[t * 8 + s];
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const bool ok = p[s] >= 0;  // select (not multiply): the unused row may hold anything, incl. NaN
    const float sc = ok ? tw[s] * rsqrtf(sv[s] * (1.f / 4096.f) + eps) : 0.f;
    if (!ok) { v0[s] = make_float4(0.f, 0.f, 0.f, 0.f); v1[s] = v0[s]; }
    o[0] += sc * v0[s].x; o[1] += sc * v0[s].y; o[2] += sc * v0[s].z; o[3] += sc * v0[s].w;
    o[4] += sc * v1[s].x; o[5] += sc * v1[s].y; o[6] += sc * v1[s].z; o[7] += sc * v1[s].w;
  }
  uint4 res;
  __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
  for (int i = 0; i < 8; ++i) rb[i] = __float2bfloat16_rn(o[i]);
  *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = res;
}

template<int FIXED_M>
__global__ void __launch_bounds__(64) norm2_spec_kernel(const float* y, const float* ss,
                                                  const int* route_pos, const float* __restrict__ topk_w,
                                                  __nv_bfloat16* __restrict__ out, float eps) {
  static_assert(FIXED_M == 16 || FIXED_M == 32);
  int t = blockIdx.x, c0 = blockIdx.y * 512 + threadIdx.x * 8;
  // Only graph-input weights may move above the wait. route_pos is produced by
  // align, two PDL links upstream, and remains coherent and after the wait.
  // Coherent asm also keeps the input loads above ACQBULK with CUDA 12.9;
  // the otherwise legal .nc version was rescheduled below it by ptxas.
  // Host dispatch proves both vector pointers are 16-byte aligned.
  float tw[8];
#pragma unroll
  for (int s = 0; s < 8; s += 4) {
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(tw[s]), "=f"(tw[s+1]), "=f"(tw[s+2]), "=f"(tw[s+3]) : "l"(topk_w + t * 8 + s) : "memory");
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  int p[8];
#pragma unroll
  for (int s = 0; s < 8; s += 4)
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(p[s]), "=r"(p[s+1]), "=r"(p[s+2]), "=r"(p[s+3]) : "l"(route_pos + t * 8 + s) : "memory");
  float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  // branch-free: every route's loads are issued together (invalid routes read row 0 and get weight 0)
  float4 v0[8], v1[8];
  float sv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int q = p[s] >= 0 ? p[s] : 0;
    const float4* py = reinterpret_cast<const float4*>(y + (size_t)q * 4096 + c0);
    v0[s] = py[0]; v1[s] = py[1];
    sv[s] = ss[q];

  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const bool ok = p[s] >= 0;  // select (not multiply): the unused row may hold anything, incl. NaN
    const float sc = ok ? tw[s] * rsqrtf(sv[s] * (1.f / 4096.f) + eps) : 0.f;
    if (!ok) { v0[s] = make_float4(0.f, 0.f, 0.f, 0.f); v1[s] = v0[s]; }
    o[0] += sc * v0[s].x; o[1] += sc * v0[s].y; o[2] += sc * v0[s].z; o[3] += sc * v0[s].w;
    o[4] += sc * v1[s].x; o[5] += sc * v1[s].y; o[6] += sc * v1[s].z; o[7] += sc * v1[s].w;
  }
  uint4 res;
  __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
  for (int i = 0; i < 8; ++i) rb[i] = __float2bfloat16_rn(o[i]);
  *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = res;
}

// ALLCOL norm2: the row of (token t, slot s) is popc(mask & ((1 << e) - 1)) * 8 + t (item = rank of e among the active local
// experts). ids are a graph input (MoE board) or the output of a kernel that completed before gemm1's plain launch (decode
// layer), never a PDL predecessor's output, so PRE reads them before griddepcontrol.wait (coherent loads). After the wait
// (gemm2 complete => every gemm1 flag increment done) CTA (0, 0) re-zeroes the per-item flags for the next call.
__device__ __forceinline__ int4 ac_ld4(const int* p) {
  int4 v;
  asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
template <bool PRE>
__global__ void __launch_bounds__(64) norm2ac_kernel(const float* y, const float* ss, ACArgs ac,
                                                    const float* __restrict__ topk_w, __nv_bfloat16* __restrict__ out,
                                                    float eps, unsigned* flags) {
  const int t = blockIdx.x, c0 = blockIdx.y * 512 + threadIdx.x * 8, lane = threadIdx.x & 31;
  unsigned mask = 0u;
  int4 ia = make_int4(0, 0, 0, 0), ib = ia;
  int j0_, j1_;
  if (PRE) { mask = ac_mask(ac, lane, j0_, j1_); ia = ac_ld4(ac.ids + t * 8); ib = ac_ld4(ac.ids + t * 8 + 4); }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (!PRE) { mask = ac_mask(ac, lane, j0_, j1_); ia = ac_ld4(ac.ids + t * 8); ib = ac_ld4(ac.ids + t * 8 + 4); }
  const int e8[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
  int p[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int e = e8[s] - ac.ls;
    p[s] = ((unsigned)e < (unsigned)ac.NL) ? __popc(mask & ((1u << (e & 31)) - 1u)) * 8 + t : -1;
  }
  float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float4 v0[8], v1[8];
  float sv[8], tw[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int q = p[s] >= 0 ? p[s] : 0;
    const float4* py = reinterpret_cast<const float4*>(y + (size_t)q * 4096 + c0);
    v0[s] = py[0]; v1[s] = py[1];
    sv[s] = ss[q];
    tw[s] = topk_w[t * 8 + s];
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const bool ok = p[s] >= 0;  // select (not multiply): the unused row may hold anything, incl. NaN
    const float sc = ok ? tw[s] * rsqrtf(sv[s] * (1.f / 4096.f) + eps) : 0.f;
    if (!ok) { v0[s] = make_float4(0.f, 0.f, 0.f, 0.f); v1[s] = v0[s]; }
    o[0] += sc * v0[s].x; o[1] += sc * v0[s].y; o[2] += sc * v0[s].z; o[3] += sc * v0[s].w;
    o[4] += sc * v1[s].x; o[5] += sc * v1[s].y; o[6] += sc * v1[s].z; o[7] += sc * v1[s].w;
  }
  uint4 res;
  __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
  for (int i = 0; i < 8; ++i) rb[i] = __float2bfloat16_rn(o[i]);
  *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = res;
  if (flags != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < 32) flags[threadIdx.x] = 0u;  // AC re-arm
}

static FArgs g_fa = {};
static ACArgs g_ac = {nullptr, 0, 0, 0};
void set_ac(torch::Tensor ids, int64_t ls, int64_t NL) { g_ac = ACArgs{ids.data_ptr<int>(), (int)ids.numel(), (int)ls, (int)NL}; }
void clear_ac() { g_ac.ids = nullptr; }
void norm2ac(torch::Tensor y, torch::Tensor ss, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor out, double eps,
             int64_t ls, int64_t NL, torch::Tensor flags) {
  auto st = at::cuda::getCurrentCUDAStream();
  int M = out.size(0);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(M, 8); lc.blockDim = dim3(64); lc.dynamicSmemBytes = 0; lc.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = at; lc.numAttrs = g_pdl ? 1 : 0;
  ACArgs a{ids.data_ptr<int>(), (int)ids.numel(), (int)ls, (int)NL};
  cudaLaunchKernelEx(&lc, norm2ac_kernel<AF_N2PRE != 0>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(), a,
                     (const float*)topk_w.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps,
                     reinterpret_cast<unsigned*>(flags.data_ptr<int>()));
}
void set_fa(torch::Tensor ss, torch::Tensor pnw, torch::Tensor flags, int64_t need1, int64_t need2) {
  g_fa = FArgs{ss.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr()), (int)ss.numel(),
               flags.numel() ? reinterpret_cast<unsigned*>(flags.data_ptr<int>()) : nullptr, (unsigned)need1, (unsigned)need2};
}
void clear_fa() { g_fa.ss = nullptr; g_fa.rk_ids = nullptr; }
static int g_rk_grid = 0;
// SC6R8 plane per matrix (gemm1 = w13, gemm2 = w2), set per call by kernel_fn from the state passed in; null -> champion layout
static const void* g_s6[2] = {nullptr, nullptr};
void set_s6(torch::Tensor a, torch::Tensor b) { g_s6[0] = a.numel() ? a.data_ptr() : nullptr; g_s6[1] = b.numel() ? b.data_ptr() : nullptr; }
void clear_s6() { g_s6[0] = g_s6[1] = nullptr; }
void set_rk(torch::Tensor ids, int64_t ls, int64_t NL, int64_t w1, int64_t grid) {
  g_rk_grid = (int)grid;
  g_fa.rk_ids = ids.data_ptr<int>(); g_fa.rk_nr = (int)ids.numel(); g_fa.rk_ls = (int)ls; g_fa.rk_nl = (int)NL; g_fa.rk_w1 = (int)w1;
}
// RIDX norm2: y / ss rows are route-indexed (row t*8+s). ids + topk_w are graph inputs: read before griddepcontrol.wait;
// after it only the local routes' rows are loaded (CTA-uniform branch, t = blockIdx.x). grid (M, N2Y) x 512/N2Y threads.
__global__ void __launch_bounds__(512) norm2r_kernel(const float* y, const float* ss, const int* ids, int ls, int NL,
                                                     const float* topk_w, __nv_bfloat16* __restrict__ out, float eps) {
  const int t = blockIdx.x, c0 = blockIdx.y * (blockDim.x * 8) + threadIdx.x * 8;
  bool ok[8];
  float tw[8];
  {
    const int4 ia = ac_ld4(ids + t * 8), ib = ac_ld4(ids + t * 8 + 4);  // coherent (L2) loads, as af's norm2ac
    const int e8[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
    const int4 wai = ac_ld4(reinterpret_cast<const int*>(topk_w) + t * 8), wbi = ac_ld4(reinterpret_cast<const int*>(topk_w) + t * 8 + 4);
    const float4 wa = make_float4(__int_as_float(wai.x), __int_as_float(wai.y), __int_as_float(wai.z), __int_as_float(wai.w));
    const float4 wb = make_float4(__int_as_float(wbi.x), __int_as_float(wbi.y), __int_as_float(wbi.z), __int_as_float(wbi.w));
    const float w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
    for (int s = 0; s < 8; ++s) { ok[s] = (unsigned)(e8[s] - ls) < (unsigned)NL; tw[s] = w8[s]; }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float4 v0[8], v1[8];
  float sv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    v0[s] = make_float4(0.f, 0.f, 0.f, 0.f); v1[s] = v0[s]; sv[s] = 1.f;
    if (ok[s]) {
      const float4* py = reinterpret_cast<const float4*>(y + (size_t)(t * 8 + s) * 4096 + c0);
      v0[s] = py[0]; v1[s] = py[1];
      sv[s] = ss[t * 8 + s];
    }
  }
  float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const float sc = ok[s] ? tw[s] * rsqrtf(sv[s] * (1.f / 4096.f) + eps) : 0.f;
    o[0] += sc * v0[s].x; o[1] += sc * v0[s].y; o[2] += sc * v0[s].z; o[3] += sc * v0[s].w;
    o[4] += sc * v1[s].x; o[5] += sc * v1[s].y; o[6] += sc * v1[s].z; o[7] += sc * v1[s].w;
  }
  uint4 res;
  __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
  for (int i = 0; i < 8; ++i) rb[i] = __float2bfloat16_rn(o[i]);
  *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = res;
}
void norm2r(torch::Tensor y, torch::Tensor ss, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor out, double eps,
            int64_t ls, int64_t NL, int64_t n2y) {
  auto st = at::cuda::getCurrentCUDAStream();
  int M = out.size(0);
  TORCH_CHECK(n2y == 4 || n2y == 8 || n2y == 16 || n2y == 32, "n2y");
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(M, (int)n2y); lc.blockDim = dim3(512 / (int)n2y); lc.dynamicSmemBytes = 0; lc.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = at; lc.numAttrs = g_pdl ? 1 : 0;
  cudaLaunchKernelEx(&lc, norm2r_kernel, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
                     (const int*)ids.data_ptr<int>(), (int)ls, (int)NL, (const float*)topk_w.data_ptr<float>(),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
}
void norm2(torch::Tensor y, torch::Tensor ss, torch::Tensor route_pos, torch::Tensor topk_w, torch::Tensor out, double eps) {
  auto st = at::cuda::getCurrentCUDAStream();
  int M = out.size(0);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(M, 8); lc.blockDim = dim3(64); lc.dynamicSmemBytes = 0; lc.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = at; lc.numAttrs = g_pdl ? 1 : 0;
  if (M == 16 && g_rk_grid == 132 && g_fa.rk_ids != nullptr &&
      (reinterpret_cast<uintptr_t>(route_pos.data_ptr()) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(topk_w.data_ptr()) & 15u) == 0) {
  cudaLaunchKernelEx(&lc, norm2_spec_kernel<16>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
                     (const int*)route_pos.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
    return;
  }
  if (M == 32 && g_rk_grid == 132 && g_fa.rk_ids != nullptr &&
      (reinterpret_cast<uintptr_t>(route_pos.data_ptr()) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(topk_w.data_ptr()) & 15u) == 0) {
  cudaLaunchKernelEx(&lc, norm2_spec_kernel<32>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
                     (const int*)route_pos.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
    return;
  }
  cudaLaunchKernelEx(&lc, norm2_kernel, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
                     (const int*)route_pos.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
}

// one CTA per token, 512 threads x 8 columns
__global__ void __launch_bounds__(512) norm_kernel(const float* ypart, int KS, int rows,
                                                   const int* route_pos,
                                                   const float* __restrict__ topk_w,
                                                   const __nv_bfloat16* __restrict__ pnw,
                                                   __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float red[16];
  int t = blockIdx.x, tid = threadIdx.x;
  int c0 = tid * 8;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float wn[8];
  {
    uint4 raw = *reinterpret_cast<const uint4*>(pnw + c0);
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) wn[i] = 1.f + __bfloat162float(b[i]);
  }
  float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int s = 0; s < 8; ++s) {
    int p = route_pos[t * 8 + s];
    if (p < 0) continue;  // uniform across the block
    float y[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < KS; ++k) {
      const float4* py = reinterpret_cast<const float4*>(ypart + ((size_t)k * rows + p) * 4096 + c0);
      float4 v0 = py[0], v1 = py[1];
      y[0] += v0.x; y[1] += v0.y; y[2] += v0.z; y[3] += v0.w;
      y[4] += v1.x; y[5] += v1.y; y[6] += v1.z; y[7] += v1.w;
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { y[i] *= wn[i]; ss += y[i] * y[i]; }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot += red[i];
    __syncthreads();
    float sc = topk_w[t * 8 + s] * rsqrtf(tot * (1.f / 4096.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] += sc * y[i];
  }
  uint4 res;
  __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
  for (int i = 0; i < 8; ++i) rb[i] = __float2bfloat16_rn(o[i]);
  *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = res;
}

void align(torch::Tensor ids, int64_t local_start, int64_t NL, int64_t T, torch::Tensor meta, torch::Tensor sorted_route,
           torch::Tensor route_pos, int64_t nflags) {
  auto st = at::cuda::getCurrentCUDAStream();
  if (g_rk_grid == 132 && g_fa.rk_ids != nullptr && NL <= 32 && T == 16 && ids.numel() == 16 * 8) {
  align_kernel<16><<<1, 1024, 0, st>>>(ids.data_ptr<int>(), (int)ids.numel(), (int)local_start, (int)NL, (int)T,
                                   meta.data_ptr<int>(), sorted_route.data_ptr<int>(), route_pos.data_ptr<int>(), g_fa, (int)nflags);
    return;
  }
  if (g_rk_grid == 132 && g_fa.rk_ids != nullptr && NL <= 32 && T == 16 && ids.numel() == 32 * 8) {
  align_kernel<32><<<1, 1024, 0, st>>>(ids.data_ptr<int>(), (int)ids.numel(), (int)local_start, (int)NL, (int)T,
                                   meta.data_ptr<int>(), sorted_route.data_ptr<int>(), route_pos.data_ptr<int>(), g_fa, (int)nflags);
    return;
  }
  align_kernel<0><<<1, 1024, 0, st>>>(ids.data_ptr<int>(), (int)ids.numel(), (int)local_start, (int)NL, (int)T,
                                   meta.data_ptr<int>(), sorted_route.data_ptr<int>(), route_pos.data_ptr<int>(), g_fa, (int)nflags);
}

static IAArgs g_ia = {nullptr, nullptr, nullptr, nullptr, 0, 0, 0};
void set_ia(torch::Tensor ids, torch::Tensor route_pos, torch::Tensor meta, torch::Tensor sorted_route, int64_t ls, int64_t NL) {
  g_ia = IAArgs{ids.data_ptr<int>(), route_pos.data_ptr<int>(), meta.data_ptr<int>(), sorted_route.data_ptr<int>(),
                (int)ids.numel(), (int)ls, (int)NL};
}
void clear_ia() { g_ia.ids = nullptr; }

template <int NBM, int U, int KSC, int MR, bool G>
static void launch_gemm(torch::Tensor X, torch::Tensor Wp, torch::Tensor Sp, torch::Tensor gs, torch::Tensor meta,
                        torch::Tensor sorted_route, torch::Tensor out, int RT, int KS, int max_items, int out_rows, int64_t e_base) {
  auto st = at::cuda::getCurrentCUDAStream();
  if constexpr (NBM == 2 && U == 4 && MR == 1 && (KSC == 2 || KSC == 4)) {
    if (g_ac.ids != nullptr) {
      TORCH_CHECK(g_ac.nr <= 64 && g_ac.NL <= 32 && KS == 1 && g_fa.flags != nullptr && g_fa.ss != nullptr, "ALLCOL: <= 8 tokens, <= 32 experts");
      dim3 grid(RT / (4 * MR / KSC), max_items, 1);
      cudaLaunchConfig_t lc = {};
      lc.gridDim = grid; lc.blockDim = dim3(128); lc.dynamicSmemBytes = 0; lc.stream = st;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
      // gemm1 plain (first kernel of the chain: reads graph inputs only), gemm2 a PDL dependent of gemm1
      lc.attrs = at; lc.numAttrs = (!G && g_pdl) ? 1 : 0;
      cudaLaunchKernelEx(&lc, gemm_kernel<NBM, U, KSC, MR, G, false, true>,
          reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
          reinterpret_cast<const uint2*>(Sp.data_ptr()), (const float*)gs.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
          (const int*)sorted_route.data_ptr<int>(), out.data_ptr(), (int)RT, 64, (int)out_rows, (int)e_base, IAArgs{}, g_fa, g_ac);
      return;
    }
  }
  TORCH_CHECK(g_ac.ids == nullptr, "ALLCOL config not instantiated");
  if (g_ia.ids != nullptr) {
    TORCH_CHECK(g_ia.nr <= 128 && NBM * 8 >= g_ia.nr / 8, "inline align needs <= 16 tokens, T >= M");
    dim3 grid(RT / (4 * MR / KSC), max_items, KS);
    if (!G) {
      // FIX (audit 10-25): gemm2 used to read meta[] written by gemm1's block (0,0,0) BEFORE its
      // griddepcontrol.wait (PDL race, ~5-10 us margin). It now derives (expert, count, offset) from
      // topk_ids itself, exactly as gemm1's inline routing does, so nothing it reads early is produced
      // by gemm1; inter is still read only after griddepcontrol.wait (main_loop early_wait).
      cudaLaunchConfig_t lc = {};
      lc.gridDim = grid; lc.blockDim = dim3(128); lc.dynamicSmemBytes = 0; lc.stream = st;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
      lc.attrs = at; lc.numAttrs = g_pdl ? 1 : 0;
      cudaLaunchKernelEx(&lc, gemm_kernel<NBM, U, KSC, MR, false, true>,
          reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
          reinterpret_cast<const uint2*>(Sp.data_ptr()), (const float*)gs.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
          (const int*)sorted_route.data_ptr<int>(), out.data_ptr(), (int)RT, (int)(64 / KS), (int)out_rows, (int)e_base, g_ia, g_fa, ACArgs{});
      return;
    }
    gemm_kernel<NBM, U, KSC, MR, G, true><<<grid, 128, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
        reinterpret_cast<const uint2*>(Sp.data_ptr()), gs.data_ptr<float>(), meta.data_ptr<int>(),
        sorted_route.data_ptr<int>(), out.data_ptr(), RT, 64 / KS, out_rows, (int)e_base, g_ia, g_fa, ACArgs{});
    return;
  }
  dim3 grid(RT / (4 * MR / KSC), max_items, KS);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = grid; lc.blockDim = dim3(128); lc.dynamicSmemBytes = 0; lc.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = at; lc.numAttrs = g_pdl ? 1 : 0;
#if SPEC_RK && defined(NSCALE)
  if constexpr (NBM == 2 && U == 4 && KSC == 1 && MR == 1 && G) {
    if (g_rk_grid == 132 && g_fa.rk_ids != nullptr && g_fa.rk_nl <= 32 && KS == 1) {
      if (X.size(0) == 16 && g_fa.rk_nr == 128) {
  cudaLaunchKernelEx(&lc, (g_s6[0] ? gemm1_spec_kernel<16, SC6R8> : gemm1_spec_kernel<16, 0>),
      reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
      reinterpret_cast<const uint2*>(g_s6[0] ? g_s6[0] : Sp.data_ptr()), (const float*)gs.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
      (const int*)sorted_route.data_ptr<int>(), out.data_ptr(), (int)RT, (int)(64 / KS), (int)out_rows, (int)e_base, IAArgs{}, g_fa, ACArgs{});
        return;
      }
      if (X.size(0) == 32 && g_fa.rk_nr == 256) {
  cudaLaunchKernelEx(&lc, (g_s6[0] ? gemm1_spec_kernel<32, SC6R8> : gemm1_spec_kernel<32, 0>),
      reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
      reinterpret_cast<const uint2*>(g_s6[0] ? g_s6[0] : Sp.data_ptr()), (const float*)gs.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
      (const int*)sorted_route.data_ptr<int>(), out.data_ptr(), (int)RT, (int)(64 / KS), (int)out_rows, (int)e_base, IAArgs{}, g_fa, ACArgs{});
        return;
      }
    }
  }
#endif
#if SPEC_G2 && defined(NSCALE)
  if constexpr (NBM == 2 && U == 4 && KSC == 2 && MR == 1 && !G) {
    if (g_rk_grid == 132 && g_fa.rk_ids != nullptr && g_fa.rk_nl <= 32 && KS == 1 && g_fa.flags != nullptr && g_fa.ss != nullptr) {
      if (g_fine != 0 && (g_fa.rk_nr == 128 || g_fa.rk_nr == 256)) {
        const bool m16 = g_fa.rk_nr == 128;
        FArgs f2 = g_fa; f2.need2 = g_fine > 0 ? (unsigned)g_fine : 0u;
        if (g_fine > 0) {
          lc.gridDim = dim3(grid.x, grid.y, 1);
          cudaLaunchKernelEx(&lc, g_s6[1] ? (m16 ? gemm2_main_kernel<16, SC6R8B> : gemm2_main_kernel<32, SC6R8B>) : (m16 ? gemm2_main_kernel<16> : gemm2_main_kernel<32>),
              reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
              reinterpret_cast<const uint2*>(g_s6[1] ? g_s6[1] : Sp.data_ptr()), (const float*)gs.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
              (const int*)sorted_route.data_ptr<int>(), out.data_ptr(), (int)RT, (int)(64 / KS), (int)out_rows, (int)e_base, IAArgs{}, f2, ACArgs{});
        }
        lc.gridDim = dim3(RT, g_fine > 0 ? g_fine : grid.y, 1);  // KSC 4 / MR 1: RT / (4 * MR / KSC) = RT CTAs per item
        cudaLaunchKernelEx(&lc, g_s6[1] ? (m16 ? gemm2_fine_kernel<16, SC6R8B> : gemm2_fine_kernel<32, SC6R8B>) : (m16 ? gemm2_fine_kernel<16> : gemm2_fine_kernel<32>),
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
            reinterpret_cast<const uint2*>(g_s6[1] ? g_s6[1] : Sp.data_ptr()), (const float*)gs.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
            (const int*)sorted_route.data_ptr<int>(), out.data_ptr(), (int)RT, (int)(64 / KS), (int)out_rows, (int)e_base, IAArgs{}, f2, ACArgs{});
        return;
      }
      if (g_fa.rk_nr == 128) {
  cudaLaunchKernelEx(&lc, (g_s6[1] ? gemm2_spec_kernel<16, SC6R8B> : gemm2_spec_kernel<16, 0>),
      reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
      reinterpret_cast<const uint2*>(g_s6[1] ? g_s6[1] : Sp.data_ptr()), (const float*)gs.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
      (const int*)sorted_route.data_ptr<int>(), out.data_ptr(), (int)RT, (int)(64 / KS), (int)out_rows, (int)e_base, IAArgs{}, g_fa, ACArgs{});
        return;
      }
      if (g_fa.rk_nr == 256) {
  cudaLaunchKernelEx(&lc, (g_s6[1] ? gemm2_spec_kernel<32, SC6R8B> : gemm2_spec_kernel<32, 0>),
      reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
      reinterpret_cast<const uint2*>(g_s6[1] ? g_s6[1] : Sp.data_ptr()), (const float*)gs.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
      (const int*)sorted_route.data_ptr<int>(), out.data_ptr(), (int)RT, (int)(64 / KS), (int)out_rows, (int)e_base, IAArgs{}, g_fa, ACArgs{});
        return;
      }
    }
  }
#endif
  cudaLaunchKernelEx(&lc, gemm_kernel<NBM, U, KSC, MR, G, false>,
      reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
      reinterpret_cast<const uint2*>(Sp.data_ptr()), (const float*)gs.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
      (const int*)sorted_route.data_ptr<int>(), out.data_ptr(), (int)RT, (int)(64 / KS), (int)out_rows, (int)e_base, IAArgs{}, g_fa, ACArgs{});
}

void gemm(torch::Tensor X, torch::Tensor Wp, torch::Tensor Sp, torch::Tensor gs, torch::Tensor meta,
          torch::Tensor sorted_route, torch::Tensor out, int64_t RT, int64_t KS, int64_t max_items,
          int64_t out_rows, int64_t T, int64_t U, int64_t KSC, int64_t MR, bool gated, int64_t e_base) {
#define GL(TT, UU, KK, MM)                                                                               \
  if (T == TT && U == UU && KSC == KK && MR == MM) {                                                     \
    if (gated) launch_gemm<TT / 8, UU, KK, MM, true>(X, Wp, Sp, gs, meta, sorted_route, out, RT, KS, max_items, out_rows, e_base); \
    else launch_gemm<TT / 8, UU, KK, MM, false>(X, Wp, Sp, gs, meta, sorted_route, out, RT, KS, max_items, out_rows, e_base);      \
    return;                                                                                              \
  }
  GL(16, 4, 2, 1) GL(16, 4, 4, 1) GL(16, 4, 1, 1) GL(16, 4, 2, 2) GL(16, 4, 4, 2) GL(16, 4, 1, 2)
  GL(32, 4, 2, 1) GL(32, 4, 1, 1) GL(32, 4, 2, 2) GL(32, 4, 1, 2) GL(32, 4, 4, 2) GL(32, 2, 1, 2) GL(32, 2, 2, 2) GL(16, 2, 1, 2) GL(16, 2, 2, 2)
  GL(64, 4, 1, 1) GL(64, 4, 2, 1) GL(64, 4, 1, 2) GL(64, 4, 2, 2)
  TORCH_CHECK(false, "unsupported T/U/KSC");
}

template <int NBM, int U, int KSC, int MR>
static void carve1() {
  cudaFuncSetAttribute(gemm_kernel<NBM, U, KSC, MR, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm_kernel<NBM, U, KSC, MR, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm_kernel<NBM, U, KSC, MR, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm_kernel<NBM, U, KSC, MR, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
}
// one smem carveout for every gemm template: gemm2 CTAs (KSC > 1 reduction smem) can then start on an SM while gemm1
// CTAs still run there (a carveout change needs the SM drained: verify gemm2 started only after gemm1's tail emptied SMs)
void carve_all() {
#if SPEC_G2 && defined(NSCALE)
  cudaFuncSetAttribute(gemm2_spec_kernel<16>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm2_spec_kernel<16, SC6R8B>, cudaFuncAttributePreferredSharedMemoryCarveout, XFR_RING > 0 ? 70 : 50);
  cudaFuncSetAttribute(gemm2_spec_kernel<32>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm2_spec_kernel<32, SC6R8B>, cudaFuncAttributePreferredSharedMemoryCarveout, XFR_RING > 0 ? 70 : 50);
  cudaFuncSetAttribute(gemm2_fine_kernel<16>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm2_fine_kernel<16, SC6R8B>, cudaFuncAttributePreferredSharedMemoryCarveout, XFR_RING > 0 ? 70 : 50);
  cudaFuncSetAttribute(gemm2_fine_kernel<32>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm2_fine_kernel<32, SC6R8B>, cudaFuncAttributePreferredSharedMemoryCarveout, XFR_RING > 0 ? 70 : 50);
  cudaFuncSetAttribute(gemm2_main_kernel<16>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm2_main_kernel<16, SC6R8B>, cudaFuncAttributePreferredSharedMemoryCarveout, XFR_RING > 0 ? 70 : 50);
  cudaFuncSetAttribute(gemm2_main_kernel<32>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm2_main_kernel<32, SC6R8B>, cudaFuncAttributePreferredSharedMemoryCarveout, XFR_RING > 0 ? 70 : 50);
#endif
#if SPEC_RK && defined(NSCALE)
  cudaFuncSetAttribute(gemm1_spec_kernel<16>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm1_spec_kernel<16, SC6R8>, cudaFuncAttributePreferredSharedMemoryCarveout, XFR_RING > 0 ? 70 : 50);
  cudaFuncSetAttribute(gemm1_spec_kernel<32>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm1_spec_kernel<32, SC6R8>, cudaFuncAttributePreferredSharedMemoryCarveout, XFR_RING > 0 ? 70 : 50);
#endif
#define CV(TT, UU, KK, MM) carve1<TT / 8, UU, KK, MM>();
  CV(16, 4, 2, 1) CV(16, 4, 4, 1) CV(16, 4, 1, 1) CV(16, 4, 2, 2) CV(16, 4, 4, 2) CV(16, 4, 1, 2)
  CV(32, 4, 2, 1) CV(32, 4, 1, 1) CV(32, 4, 2, 2) CV(32, 4, 1, 2) CV(32, 4, 4, 2) CV(32, 2, 1, 2) CV(32, 2, 2, 2) CV(16, 2, 1, 2) CV(16, 2, 2, 2)
  CV(64, 4, 1, 1) CV(64, 4, 2, 1) CV(64, 4, 1, 2) CV(64, 4, 2, 2)
#undef CV
  cudaFuncSetAttribute(gemm_kernel<2, 4, 2, 1, true, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm_kernel<2, 4, 2, 1, false, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  cudaFuncSetAttribute(gemm_kernel<2, 4, 4, 1, false, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
}

void norm(torch::Tensor ypart, int64_t KS, int64_t rows, torch::Tensor route_pos, torch::Tensor topk_w,
          torch::Tensor pnw, torch::Tensor out, double eps) {
  auto st = at::cuda::getCurrentCUDAStream();
  int M = out.size(0);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(M); lc.blockDim = dim3(512); lc.dynamicSmemBytes = 0; lc.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = at; lc.numAttrs = g_pdl ? 1 : 0;
  cudaLaunchKernelEx(&lc, norm_kernel, (const float*)ypart.data_ptr<float>(), (int)KS, (int)rows, (const int*)route_pos.data_ptr<int>(),
                     (const float*)topk_w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr()),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
}
"""

_CPP_SRC = r"""
void set_fine(int64_t v);
void align(torch::Tensor ids, int64_t local_start, int64_t NL, int64_t T, torch::Tensor meta, torch::Tensor sorted_route, torch::Tensor route_pos, int64_t nflags);
void gemm(torch::Tensor X, torch::Tensor Wp, torch::Tensor Sp, torch::Tensor gs, torch::Tensor meta,
          torch::Tensor sorted_route, torch::Tensor out, int64_t RT, int64_t KS, int64_t max_items,
          int64_t out_rows, int64_t T, int64_t U, int64_t KSC, int64_t MR, bool gated, int64_t e_base);
void norm(torch::Tensor ypart, int64_t KS, int64_t rows, torch::Tensor route_pos, torch::Tensor topk_w,
          torch::Tensor pnw, torch::Tensor out, double eps);
void set_ia(torch::Tensor ids, torch::Tensor route_pos, torch::Tensor meta, torch::Tensor sorted_route, int64_t ls, int64_t NL);
void clear_ia();
void set_pdl(bool v);
void set_fa(torch::Tensor ss, torch::Tensor pnw, torch::Tensor flags, int64_t need1, int64_t need2);
void clear_fa();
void set_rk(torch::Tensor ids, int64_t ls, int64_t NL, int64_t w1, int64_t grid);
void carve_all();
void set_s6(torch::Tensor a, torch::Tensor b);
void clear_s6();
void norm2(torch::Tensor y, torch::Tensor ss, torch::Tensor route_pos, torch::Tensor topk_w, torch::Tensor out, double eps);
void norm2r(torch::Tensor y, torch::Tensor ss, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor out, double eps, int64_t ls, int64_t NL, int64_t n2y);
void set_ac(torch::Tensor ids, int64_t ls, int64_t NL);
void clear_ac();
void norm2ac(torch::Tensor y, torch::Tensor ss, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor out, double eps,
             int64_t ls, int64_t NL, torch::Tensor flags);
"""

_ext = None
_AF_AMIN = 3   # smallest M on the ALLCOL path (align-free, all 8 token columns per active expert), up to M = 8
_SM_N2Y = 8    # norm2r grid.y (threads per CTA = 512 / N2Y)
_SC6R8 = 6     # gemm1 spec GEMM 6-bit scale-plane encoding (must match SC6R8 in _CUDA_SRC)
_SC6R8B = 7    # the same for gemm2 (SC6R8B)
_FAST_SCALES = False  # set by prepare(): every E4M3 scale byte positive, nonzero and finite
_NSCALE = True  # set by prepare(): no zero / NaN group scale -> normalized unsigned scale bytes (see _norm_scales)


def _get_ext():
    global _ext
    if _ext is None:
        mode = "ns" if _NSCALE else "fs" if _FAST_SCALES else "ex"
        _ext = load_inline(
            name=("okc_moe_sm_" + mode) + "_v8t",
            cpp_sources=_CPP_SRC, cuda_sources=_CUDA_SRC,
            functions=["align", "gemm", "norm", "set_ia", "clear_ia", "set_fa", "clear_fa", "set_rk", "set_s6", "clear_s6", "carve_all", "norm2", "set_pdl", "set_ac", "clear_ac", "norm2ac", "norm2r", "set_fine"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"]
            + {"ns": ["-DNSCALE"], "fs": ["-DFASTSCALE"], "ex": []}[mode],
            verbose=False)
    return _ext


def _scales_fast_ok(sf):
    b = sf.view(torch.uint8)
    # Every E4M3 scale must be positive, nonzero, and finite for the exact FASTSCALE bit trick.
    return bool(torch.all((b & 0x80) == 0) and torch.all(b != 0) and torch.all(b != 0x7F))


def _repack_codes(w, gated):
    """w uint8 [R, K/2] (low nibble = even k) -> int32 [RT, K/64, 32 lanes, 4 words] (bit layout: see dequant)."""
    R, KB = w.shape
    K = KB * 2
    codes = torch.stack((w & 0xF, w >> 4), -1).reshape(R, K).to(torch.int64)
    if gated:  # tile rt: rows 0-7 gate rows 8rt.., rows 8-15 up rows I+8rt..
        codes = codes.view(2, R // 16, 8, K).permute(1, 0, 2, 3)
    else:
        codes = codes.view(R // 16, 2, 8, K)
    RT = R // 16
    # [rt, h, gid, G, q, s, jhi, jlo] -> [rt, G, gid, q, s, h, jhi, jlo]
    c = codes.reshape(RT, 2, 8, K // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 1, 6, 7).contiguous()
    word = torch.zeros(c.shape[:-3], dtype=torch.int64, device=w.device)

    def src(k, t):  # source bit of target bit t for output register k (see dequant: d8 layout)
        if k == 0:
            return t
        if k == 1:
            return (t - 10) % 32
        if k == 2:
            return (t - 13) % 32
        cs = [t - a for a in (2, 7, 12) if (t - a) in (0, 1, 3, 4, 16, 17, 19, 20)]
        assert len(cs) == 1
        return cs[0]
    for h in range(2):
        for jhi in range(2):
            P = h + 2 * jhi
            for jlo in range(2):
                cc = c[..., h, jhi, jlo]
                hb = 16 * jlo
                for i in range(3):
                    word |= ((cc >> i) & 1) << src(P, 6 + i + hb)
                word |= ((cc >> 3) & 1) << src(P, 15 + hb)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.view(RT, K // 64, 32, 4).contiguous()


def _norm_scales(sf):
    """e4m3 bytes [R, K/16] -> (uint8 c [R, K/16], sign bool [R, K/16]). For s != 0 and not NaN:
    bf16(|s| * 2^119) == (c << 4) + 0x7600 bit-exactly (c = normalized exponent+10 << 3 | 3-bit mantissa, never 0)."""
    b = sf.view(torch.uint8).to(torch.int32)
    sign = (b >> 7) & 1
    E = (b >> 3) & 0xF
    M = b & 7
    # normal: 2^(E-7) * 1.M ; subnormal (E == 0): M * 2^-9 = 1.f * 2^(p - 9), p = floor(log2 M)
    p = torch.where(M >= 4, 2, torch.where(M >= 2, 1, 0))
    Ms = torch.where(M >= 4, (M - 4) * 2, torch.where(M >= 2, (M - 2) * 4, 0))
    Ep = torch.where(E > 0, E - 7, p - 9) + 10
    Mp = torch.where(E > 0, M, Ms)
    c = (Ep << 3) | Mp
    return c.to(torch.uint8), sign.bool()


def _scales_norm_ok(sf):
    b = sf.view(torch.uint8)
    zero = ((b & 0x7F) == 0).any().item()
    nan = ((b & 0x7F) == 0x7F).any().item()
    return not (zero or nan)


def _check_norm_table():
    """all 256 e4m3 bytes (minus zero/NaN): the kernel's (c << 4) + 0x7600 must equal bf16(|s| * 2^119)."""
    b = torch.arange(256, dtype=torch.uint8)
    keep = ((b & 0x7F) != 0) & ((b & 0x7F) != 0x7F)
    sf = b.view(torch.float8_e4m3fn)
    c, sign = _norm_scales(sf.view(1, -1))
    got = ((c.to(torch.int32) << 4) + 0x7600).to(torch.int16).view(torch.bfloat16).float().view(-1)
    want = (sf.float().abs() * 2.0 ** 119).to(torch.bfloat16).float()
    assert torch.equal(got[keep], want[keep]), "normalized scale table mismatch"
    assert torch.equal(sign.view(-1), (b >> 7).bool()), "sign mismatch"


def _repack_scales(sf, gated):
    """sf e4m3 [R, K/16] -> uint8 [RT, K/256, 32 lanes, 4 gg, 2 h]."""
    R, KG16 = sf.shape
    K = KG16 * 16
    s = sf.view(torch.uint8)
    if _NSCALE:
        s, _ = _norm_scales(sf)
    if gated:
        s = s.view(2, R // 16, 8, KG16).permute(1, 0, 2, 3)
    else:
        s = s.view(R // 16, 2, 8, KG16)
    RT = R // 16
    # group index = 16*G4 + 4*gg + q ; [rt, h, gid, G4, gg, q] -> [rt, G4, gid, q, gg, h]
    s = s.reshape(RT, 2, 8, K // 256, 4, 4).permute(0, 3, 2, 5, 4, 1).contiguous()
    return s.view(RT, K // 256, 32, 8)


def _fold_sign(w, sf):
    """flip the sign of every weight whose group scale is negative (|s| is stored): lossless, products unchanged."""
    _, sign = _norm_scales(sf)
    m = sign.to(torch.uint8).repeat_interleave(8, dim=1) * 0x88  # 16 codes = 8 bytes per group
    return w ^ m


# ---------------------------------------------------------------------------------------------------------------------
# Persistent verify kernel (VB_MINM <= M <= 384, <= 32 local experts, normalized scales): RS-wgmma consumer warpgroups fed
# by a weight TMA producer and an x producer, x pre-gathered into the wgmma B layout, SwiGLU written straight into phase B's
# B layout, stream-K over stages, per-K-block gemm1 -> gemm2 readiness.
# Per call, every CTA (one per SM): routing in smem -> x gather (this CTA's share of all jobs' rows) -> phase A stages
# (W13, 256 rows x 256 K each) -> phase B stages (W2) -> per-token finalize (sum of squares recomputed from y, fixed order).
# Job = (local expert, <= 64 consecutive routes of it). Unit = (job, 256-row block) = 16 stages. Warpgroup q of a CTA owns
# rows 64q..64q+63 of every unit; warp w of it = one 16-row tile of sm_rk2's repack (same codes, same d8 dequant).
# Deterministic: no floating-point atomics; split units are summed by their finisher in CTA order.
# Scratch: vb_flags (int32, self-cleaning: zero at entry and exit of every call; the last CTA to exit zeroes the cross-CTA
# counters after every other CTA has passed its last read; a split unit's counter is reset by its finisher).
def _vb_wgmma_src():
    out = []
    for n in range(1, 9):
        regs = ", ".join("%%%d" % i for i in range(4 * n))
        a = ", ".join("%%%d" % i for i in range(4 * n + 1, 4 * n + 5))
        cons = ", ".join('"+f"(d[%d][%d])' % (i // 4, i % 4) for i in range(4 * n))
        body = ""
        for nm, sd in (("mma0", 0), ("mma", 1)):
            asm = "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, %d, 1, 1, 0;" % (8 * n, regs, a, 4 * n, sd)
            body += ('  static __device__ __forceinline__ void %s(float (&d)[8][4], const uint32_t* a, uint64_t desc) {\n'
                     '    asm volatile("%s" : %s : "l"(desc), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]));\n  }\n'
                     % (nm, asm, cons))
        out.append("template <> struct WG<%d> {\n%s};\n" % (n, body))
    return "template <int NTT> struct WG;\n" + "".join(out)


_VB_SRC = r"""
#define VB_ARR1 1
#define VB_BORD 0
#define VB_CG 1
#define VB_CGU 2
#define VB_DBG 0
#define VB_DREL 4
#define VB_EBAR 0
#define VB_HLW 0
#define VB_NX 3
#define VB_REORD 0
#define VB_RG 1
#define VB_SK 1
#define VB_WDLY 2
#define VB_WREL3 0
#define VB_WREL6 0
#define VB_XW 1
#define VL_BXA 0
#define VL_DBGB 1
#define VL_EFX 1
#define VL_EPD 0
#define VL_EPX 1
#define VL_ES 0
#define VL_FZC 1
#define VL_LRI 1
#define VL_NC 0
#define VL_NCP 0
#define VL_NFS 1
#define VL_NK 0
#define VL_NOPOLL 0
#define VL_PD 2
#define VL_PDMAX 2
#define VL_RTS 1
#define VL_SILT 1
#define VL_W0D 300
#define VL_XG 0
#define VL_XZ 1  // XZ: exit-free flag zeroing by the last finalize claimer

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef VL_ZD5
#define VL_ZD5 0  // D5: 35584-B stage records, 5.33-bit scale fields + per-warp-stage base word (exact)
#endif
#define VL_FXB 1  // vb split-unit partials in BF16
#define VL_FXU 1  // vb finisher partner loop rolled
namespace vb {
#define VB_FD3 1  // FD3: every finalize item claimed when the WG is free (0 = static items)
constexpr int XRU = VB_CG ? 8 : 1;  // F_XR count per padded row of a job (CG: 64 units per 8-row block)
constexpr int NWG = 4, NCW = 16, NT = NCW * 32, NTL = NT + (VB_RG ? 128 : 64) + (VB_HLW ? 32 : 0) + (VL_ES ? 64 : 0);  // 4 consumer WGs + weight / x producer warps (+2 idle)
constexpr int NS = 3, NX = VB_NX, NTM = 8;            // NTM: n-tiles of the largest job
constexpr int SB = 36864, XS = 32768, FT = 64;                  // weight stage, x slot (64 tokens x 256 K), job tokens
constexpr int SBR = VL_ZD5 ? 35584 : SB;                        // D5: global stage record bytes (smem slot stays SB)
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 128;
constexpr int SPA = 512, SPB = 256;                             // stages per job: 32 units x 16 (A), 16 x 16 (B)
constexpr int F_XR = 0, F_DA = JMAX, F_DB = F_DA + JMAX * 16, F_FX = F_DB + JMAX, F_EX = F_FX + 2 * JMAX * 32 * 4;
constexpr int F_ZERO = F_FX;  // fix counters: [phase][unit][wg] (A units <= JMAX * 32)                                    // [0, F_ZERO) zeroed by the last CTA; F_FX.. by finishers
constexpr int FIXW = NTM * 512;                                 // floats per (CTA slot, WG): [nt 8][128 thr][4]

struct P {
  const unsigned char* wA; const unsigned char* wB; const float* gsA; const float* gsB; const __nv_bfloat16* pnw;
  const __nv_bfloat16* x; const int* ids; const float* tw;
  __nv_bfloat16* xA; __nv_bfloat16* xB; float* y; float* fix; float* ssp;  // ssp: [route row][256 tiles] y^2 partials
  __nv_bfloat16* out; int* flags; unsigned long long* dbg;
  int M, ls, nl; float eps;
};
struct Sm {
  uint64_t wf[NS], we[NS], xf[NX], xe[NX], gd, hf[NWG], he[NWG];  // hf/he: release hand-off (VB_DREL 2)
  int hq[NWG], hn[NWG];
  int rq[NWG][64], rc[NWG];
  int ab[136], abB[136], bpj[8], bkey[8][16];  // VB_BORD: A range start per CTA; phase-B stage order per job of this CTA's B range
  signed char bperm[8][16];
  uint64_t bpr;  // VB_DREL 4: per-WG release queue (thread 0 appends, helper lane drains), rc = count | 0x10000 at end
  int wc[NCW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], jrow[JMAX + 1], ex0[33], jf0[33];
  uint32_t cp[2][JMAX + 1];
  int nJ, last, rg[4], sb0, dseg, lsg[4];
  short ent[EMAX], pos[EMAX];
  float fr[NWG][4][8];
  int fi[NWG];  // FD2: claimed finalize item per WG
};
extern __shared__ __align__(1024) unsigned char vbsm[];

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ int atom_rel(int* p, int v) { int o; asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
__device__ __forceinline__ void red_rel(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint4 ldcg4(const void* p) {
  uint4 r; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ float4 ldcgf4(const float* p) {
  float4 r; asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ void mb_init(uint64_t* b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(n)); }
__device__ __forceinline__ void mb_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t par) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" :: "r"(su32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void bulk(unsigned char* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_w(unsigned char* dst, const void* src, uint32_t bytes, uint64_t* bar) {  // weights
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)), "l"(0x12F0000000000000ull) : "memory");
}
// = xoff(npad, 2 t4 + (g & 1), ((ub * 16 + q) * 8 + g) & ~1) for q < 16, g < 8, t4 < 4 (default K permutation, !VL_NK)
__device__ __forceinline__ uint32_t xoff_fast(int npad, int ub, int q, int g, int t4) {
  const int G = (ub & 1) * 2 + (q >> 3), t = (q & 7) >> 1, i = (q & 1) * 2 + ((g >> 2) & 1), half = (g >> 1) & 1;
  const int kk = 2 * (4 * G + i) + half;
  return (uint32_t)(ub >> 1) * (uint32_t)npad * 512u + (uint32_t)((kk * 8 + 2 * t4 + (g & 1)) * 16 + 4 * t);
}
__device__ __forceinline__ void stk_v4(void* a, const uint32_t (&w)[4]) {  // PX16: one full 16-B xB chunk, same L2 policy
  asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(a), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ float tanh_ap(float x) { float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x)); return t; }
__device__ __forceinline__ void ldpz2(float2& v, const float* a, unsigned on) {  // FZR: predicated zero-fill ld.cg
  asm volatile("{ .reg .pred q; setp.ne.b32 q, %3, 0; mov.f32 %0, 0f00000000; mov.f32 %1, 0f00000000; @q ld.global.cg.v2.f32 {%0, %1}, [%2]; }"
               : "=f"(v.x), "=f"(v.y) : "l"(a), "r"(on) : "memory");
}
__device__ __forceinline__ void ldpz4(float4& v, const float* a, unsigned on) {
  asm volatile("{ .reg .pred q; setp.ne.b32 q, %5, 0; mov.f32 %0, 0f00000000; mov.f32 %1, 0f00000000; mov.f32 %2, 0f00000000; mov.f32 %3, 0f00000000; @q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4]; }"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a), "r"(on) : "memory");
}
__device__ __forceinline__ void stk_bf16x2(void* a, float lo, float hi) {   // PK2: packed (lo, hi) bf16x2, same L2 policy as stk_bf16
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(a), "r"(*reinterpret_cast<const uint32_t*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void stk_bf16(void* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void stk_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void stp_f32(float* a, float v, bool pr) {  // predicated store (no branch region)
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q st.global.L2::cache_hint.b32 [%0], %1, %3;\n}\n" :: "l"(a), "f"(v), "r"((int)pr), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __noinline__ void w0d_spin() { const unsigned long long t0 = gtime(); while (gtime() - t0 < (unsigned long long)VL_W0D) { } }
#define BDBG(k) do { if (VB_DBG && p.dbg) p.dbg[blockIdx.x * 16 + (k)] = gtime(); } while (0)
// extra stamps (VB_DBG 1 only; the area after the 16 slots): 0 ids used, 1 1st sync, 2 scan sync, 3 consumer 1st B stage,
// 4 WG3 A end, 5 WG3 B end, 6 x-producer 1st A slot signalled
#define XDBG(k) do { if (VB_DBG == 1 && p.dbg) p.dbg[gridDim.x * 16 + blockIdx.x * 8 + (k)] = gtime(); } while (0)
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// K-major, no-swizzle B descriptor: core matrices of 8 rows x 16 B; K-adjacent ones 128 B apart, 8-row groups 4096 B apart
__device__ __forceinline__ uint64_t xdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(4096 >> 4) << 32);
}
__device__ __forceinline__ uint32_t hm2(uint32_t x, __nv_bfloat162 b) {
  __nv_bfloat162 r = __hmul2_rn(*reinterpret_cast<__nv_bfloat162*>(&x), b); return *reinterpret_cast<uint32_t*>(&r);
}
// Round 5: unchanged lossless d8 code bits; select the scale half in PRMT directly.
// Each 8-weight word: 5 LOP3 + 2 SHF + 1 IMAD + 4 HMUL2. PRMT + LEA
// for its scale pair are shared across the four words of one K64 group.
__device__ __forceinline__ void dqg(uint32_t w, uint32_t sg, uint32_t* a) {  // D5: scale pair already built
  const __nv_bfloat162 S2 = *reinterpret_cast<const __nv_bfloat162*>(&sg);
  const __nv_bfloat162 lo = __low2bfloat162(S2), hi = __high2bfloat162(S2);
  const uint32_t Pm = 0x81C081C0u;
  a[0] = hm2(w & Pm, lo);
  a[1] = hm2(__funnelshift_l(w, w, 10) & Pm, hi);
  a[2] = hm2(__funnelshift_l(w, w, 13) & Pm, lo);
  a[3] = hm2(((w & 0x001B001Bu) * 0x1084u) & Pm, hi);
}
__device__ __forceinline__ void dq(uint32_t w, uint32_t sw, uint32_t* a, int HI) {
  const uint32_t sg = __byte_perm(sw, 0, HI ? 0x4342 : 0x4140) * 16u + 0x76007600u;
  const __nv_bfloat162 S2 = *reinterpret_cast<const __nv_bfloat162*>(&sg);
  const __nv_bfloat162 lo = __low2bfloat162(S2), hi = __high2bfloat162(S2);
  const uint32_t Pm = 0x81C081C0u;
  a[0] = hm2(w & Pm, lo);
  a[1] = hm2(__funnelshift_l(w, w, 10) & Pm, hi);
  a[2] = hm2(__funnelshift_l(w, w, 13) & Pm, lo);
  a[3] = hm2(((w & 0x001B001Bu) * 0x1084u) & Pm, hi);
}
// VL_NK: same decode, scale pair (row g, row g + 8) taken from bytes 2 HI, 2 HI + 1 of sw
template <int HI>
__device__ __forceinline__ void dqs(uint32_t w, uint32_t sw, uint32_t* a) {
  const uint32_t sg = __byte_perm(sw, 0, HI ? 0x4342 : 0x4140) * 16u + 0x76007600u;
  const __nv_bfloat162 S2 = *reinterpret_cast<const __nv_bfloat162*>(&sg);
  const __nv_bfloat162 lo = __low2bfloat162(S2), hi = __high2bfloat162(S2);
  const uint32_t Pm = 0x81C081C0u;
  a[0] = hm2(w & Pm, lo);
  a[1] = hm2(__funnelshift_l(w, w, 10) & Pm, hi);
  a[2] = hm2(__funnelshift_l(w, w, 13) & Pm, lo);
  a[3] = hm2(((w & 0x001B001Bu) * 0x1084u) & Pm, hi);
}
__WGMMA_STRUCTS__
// stage cost by n-tiles (stream-K weights): phase A, phase B
// fitted on per-CTA phase durations (fitcost.py, vb_a4 stamps at bs 64/128/256, no intercept): A 1.20-1.23 us / stage at 1 n-tile
// 1..4 n-tiles fitted (vb_a4 stamps); 5..8 extrapolated linearly (refit after the first 64-token build)
__device__ __forceinline__ uint32_t scost(int pb, int cnt) {
  const int nt = (cnt + 7) >> 3;
  constexpr unsigned long long TA = 0xA59B90887F736E64ull, TB = 0xBCAFA3968A7D7164ull;  // cost table A (ct_A) / B = S2b2c TB halfway refit 100 113 125 138 150 163 175 188
  return (uint32_t)(((pb ? TB : TA) >> (8 * (nt - 1))) & 255ull);
}
// byte offset of (token n, real k) inside one job's x/inter block (npad rows): [stage 16][n8][kk 32][8 rows][8 bf16]
// with the K permutation of sm_rk2's code repack (word i of lane t covers k = 16 t + 4 i + 0..3 inside each 64-K group)
__device__ __forceinline__ uint32_t xoff(int npad, int n, int k) {
  const int st = k >> 8, cc = k & 255, G = cc >> 6, r = cc & 63, t = r >> 4, rem = r & 15;
  const int i = rem >> 2, half = (rem >> 1) & 1, e = rem & 1;
  const int kk = 2 * (4 * G + i) + half, v = 2 * t + e;
  return (uint32_t)st * npad * 512u + (uint32_t)((((n >> 3) * 32 + kk) * 8 + (n & 7)) * 16 + v * 2);
}
__device__ __forceinline__ int stage_at(const Sm& S, int pb, uint32_t x) {
  if (S.nJ == 0) return 0;  // no local route: empty plan (fix 10-28, vl_stack1b)
  const uint32_t* cp = S.cp[pb];
  int lo = 0, hi = S.nJ;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (cp[mid] <= x) lo = mid; else hi = mid; }
  return lo * (pb ? SPB : SPA) + (int)((x - cp[lo]) / scost(pb, S.jC[lo]));
}
__device__ __forceinline__ void range_of(const Sm& S, int pb, int c, int G, int& g0, int& g1) {
  const int spj = pb ? SPB : SPA, n = S.nJ * spj;
  const uint32_t tot = S.cp[pb][S.nJ];
  g0 = c == 0 ? 0 : stage_at(S, pb, (uint32_t)(((unsigned long long)tot * c) / G));
  g1 = c == G - 1 ? n : stage_at(S, pb, (uint32_t)(((unsigned long long)tot * (c + 1)) / G));
  if (g1 < g0) g1 = g0;
}

__device__ __forceinline__ void range32(const Sm& S, int pb, int k, int G, int& a0, int& a1) {  // = range_of (VB_SK), 32-bit
  const uint32_t tot = S.cp[pb][S.nJ];
  const int n = S.nJ * (pb ? SPB : SPA);
  a0 = k == 0 ? 0 : stage_at(S, pb, (tot * (uint32_t)k) / (uint32_t)G);
  a1 = k == G - 1 ? n : stage_at(S, pb, (tot * (uint32_t)(k + 1)) / (uint32_t)G);
  if (a1 < a0) a1 = a0;
}
// deferred release (VB_DREL): a unit's epilogue stores are released one wgmma group into this warpgroup's NEXT segment (or at
// the phase end), so the release waits for stores that have long drained instead of stalling the pipeline at the unit end
__device__ __forceinline__ void flush_pend(const P& p, int& pend, int wg, int wt) {
  if (pend < 0) return;  // (the proxy fence ran right after the epilogue stores: inside a wgmma pipeline it stalls ~2-3 us)
  const unsigned long long t0 = VB_DBG ? gtime() : 0ull;
  asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
  if (wt == 0) red_rel(p.flags + pend, 1);
  if (VB_DBG && p.dbg && threadIdx.x == 0) {
    __syncwarp(1u);
    p.dbg[blockIdx.x * 16 + 8] += gtime() - t0;  // per-CTA flush cost (WG0 thread 0: barrier + release)
    p.dbg[blockIdx.x * 16 + 9] += 1;
  }
  pend = -1;
}
// phase-A order of a CTA's range [g0, g1) (VB_REORD): [sp, g1) then [g0, sp), sp = first stage of a trailing partial unit;
// the CTA holding that unit's stage 0 otherwise reaches it last, and the unit's epilogue lands at the phase end
__device__ __forceinline__ int split_pt(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (VB_REORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ __forceinline__ int ord_at(int g0, int g1, int sp, int i) { return (i < g1 - sp) ? sp + i : g0 + (i - (g1 - sp)); }
// VB_DREL 2: a unit's release is handed to a helper lane (lanes 1..4 of the weight-producer warp, one per consumer
// warpgroup) through a 2-entry smem queue: the consumers never execute the gpu-scope release (MEMBAR) themselves.
// Every consumer thread arrives on the entry's full barrier after its own stores (mbarrier arrive = release.cta); the helper
// acquires it, then red.release.gpu (cumulative). idx < 0 = end of this warpgroup's work.
__device__ __forceinline__ void mb_wait_s(uint64_t* b, uint32_t par) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 1000000;\n @!p bra W_%=;\n}\n" :: "r"(su32(b)), "r"(par) : "memory");
}
// one-entry hand-off per warpgroup: only thread 0 of the WG tracks the use count (smem) and waits for the helper to have taken
// the previous entry; the other threads just arrive (their arrival for use n+1 cannot complete the phase before thread 0's)
__device__ __forceinline__ void hrel(Sm& S, int idx, int wg, int wt) {
  if (VB_EBAR) asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");  // diagnostic: keep the unit-end WG barrier
  if (wt == 0) {
    const int n = S.hn[wg];
    if (n > 0) mb_wait(&S.he[wg], (uint32_t)((n - 1) & 1));
    S.hq[wg] = idx; S.hn[wg] = n + 1;
  }
  mb_arrive(&S.hf[wg]);
}
__device__ __forceinline__ void hput(Sm& S, int idx, int wg) {  // VB_DREL 3: called by WG thread 0 after the WG barrier
  const int n = S.hn[wg];
  if (n > 0) mb_wait(&S.he[wg], (uint32_t)((n - 1) & 1));
  S.hq[wg] = idx; S.hn[wg] = n + 1;
  mb_arrive(&S.hf[wg]);
}
__device__ __forceinline__ void st_rel_cta(int* a, int v) { asm volatile("st.release.cta.shared::cta.b32 [%0], %1;" :: "r"(su32(a)), "r"(v) : "memory"); }
__device__ __forceinline__ int ld_acq_cta(const int* a) { int v; asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(v) : "r"(su32(a)) : "memory"); return v; }
// VB_DREL 4: thread 0 of a WG (after the WG barrier) appends the flag to its WG's queue; no wait, no loop in the consumer path
// (a spin loop there made ptxas spill the stage counter inside the wgmma loop). Queue full (> 64 releases): inline release.
__device__ __forceinline__ void relx(const P& p, Sm& S, int idx, int wg) {
  if (VB_DREL == 3) { hput(S, idx, wg); return; }
  if (VL_LRI && S.lsg[wg]) { red_rel(p.flags + idx, 1); return; }  // last segment: release now (nothing left to overlap)
  if (VB_DREL == 4) {
    const int n = S.rc[wg];
    if (n < 64) { S.rq[wg][n] = idx; st_rel_cta(&S.rc[wg], n + 1); return; }
  }
  red_rel(p.flags + idx, 1);
}
// VB_BORD: phase-B K-stage order per job. B stage st of ANY B unit of job j needs A units 2st, 2st+1 of that job, which finish
// spread over the A phase (each A CTA works through its own slice of the job's units at the same time). Visiting a B unit's
// 16 K-stages in the order their A units are expected to finish (cost from the finishing CTA's range start; a split A unit
// finishes at its stage-0 holder's range end) cuts the phase-B x waits. Only the producers use the order (the consumer
// accumulates whatever stage arrives); fixed per call (static ranges) -> deterministic.
__device__ __forceinline__ uint32_t acost(const Sm& S, int gs) {
  if (gs >= S.nJ * SPA) return S.cp[0][S.nJ];
  const int j = gs >> 9;
  return S.cp[0][j] + (uint32_t)(gs & 511) * scost(0, S.jC[j]);
}
__device__ __forceinline__ uint32_t adone(const Sm& S, int j, int a, int G) {
  const int us = j * SPA + a * 16;
  int lo = 0, hi = G;  // last CTA k with ab[k] <= us
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (S.ab[mid] <= us) lo = mid; else hi = mid; }
  const int end = min(us + 16, S.ab[lo + 1]);
  return acost(S, end) - acost(S, S.ab[lo]);
}
// VB_BORD 2: positions of a B unit cut by CTA range boundaries are rotated so the share at a CTA's range START (run first,
// right after its phase A) gets the earliest-ready K-stages; the share at a range END (run last) the latest ones.
// rotation = the smallest boundary inside the unit (same value in every CTA: from the shared abB table).
__device__ __forceinline__ int bcut(const Sm& S, int gu, int G) {
  const int lo0 = gu * 16;
  int lo = 0, hi = G;  // first CTA k with abB[k] > lo0
  while (lo < hi) { const int mid = (lo + hi) >> 1; if (S.abB[mid] <= lo0) lo = mid + 1; else hi = mid; }
  return (lo < G && S.abB[lo] < lo0 + 16) ? (S.abB[lo] & 15) : 0;
}
__device__ __forceinline__ int bp_st(const Sm& S, int j, int pos, int gu = -1) {
  if (VB_BORD == 2 && gu >= 0) pos = (pos - bcut(S, gu, gridDim.x)) & 15;
#pragma unroll
  for (int k = 0; k < 8; ++k) if (S.bpj[k] == j) return S.bperm[k][pos];
  return pos;
}
// slot release: VB_ARR1 = lane 0 of each consumer warp after __syncwarp (count NCW), else every consumer thread (count NT)
// (called only right after a warp-aligned wgmma instruction: every lane of the warp has passed its consuming point; a
// __syncwarp here would make ptxas serialize the wgmmas, C7513)
__device__ __forceinline__ void slot_free(uint64_t* b) {
  if (!VB_ARR1 || (threadIdx.x & 31) == 0) mb_arrive(b);
}
// ---- one segment (stages [s0, s1) of unit u of job j) for this warpgroup; NTT n-tiles
template <int NTT, bool PB>
__device__ __forceinline__ void seg(const P& p, Sm& S, unsigned char* wring, unsigned char* xring, int j, int ub, int s0,
                                    int s1, int& seq, int& pend) {
  const int c = blockIdx.x, G = gridDim.x;  // special registers (not kept live across the stage loop)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  const int g = lane >> 2, t4 = lane & 3;
  // epilogue scalars (expert global scale; phase B: 1 + post_norm_w of this lane's two rows) loaded ahead of the
  // stage loop, so their latency hides under the MMAs instead of stalling the epilogue (same expressions: bit-exact)
  float ew0, ew8 = 0.f;
  {
    const float gsc = __ldg((PB ? p.gsB : p.gsA) + p.ls + S.jE[j]) * 128.0f;
    if (PB) {
      const int n0 = (ub * 16 + wg * 4 + wp) * 16 + g;
      ew0 = (1.f + __bfloat162float(p.pnw[n0])) * gsc;
      ew8 = (1.f + __bfloat162float(p.pnw[n0 + 8])) * gsc;
    } else {
      ew0 = gsc;
    }
  }
  float d[NTM][4];  // first written by a scale-d = 0 wgmma (the peeled first stage); only d[0..NTT) live
  constexpr int NCX = (VL_NCP == 0 || (VL_NCP == 1 && !PB) || (VL_NCP == 2 && PB)) ? VL_NC : 0;  // diagnostic phase selector
  constexpr int PD = (NTT <= VL_PDMAX) ? VL_PD : 2;  // guard above fixes PD=2
  // Round 6: eight pair buffers, four pairs per commit. Decode/fence/issue
  // remains pairwise; wait-1 retires each group before its buffers are reused.
  constexpr int GP = 4;
  uint32_t af[GP * PD][2][4];
  int xprev = -1;
  const uint32_t xr0 = su32(xring);
  // Keep the complete descriptor as one 64-bit asm operand. Reconstructing it
  // from a low word plus an immediate in every MMA caused repeated SASS UMOVs.
  const uint64_t xd0 = xdesc(xr0);
  const unsigned char* wb0 = wring + (wg * 4 + wp) * 2048 + lane * 16;
#if VL_ZD5
  const unsigned char* sc0 = wring + 32768 + (wg * 4 + wp) * 172 + lane * 4;
  const unsigned char* sb0 = wring + 32768 + (wg * 4 + wp) * 172 + 128 + (lane / 3) * 4;
  const unsigned char* sq0 = wring + 32768 + 16 * 172 + (wg * 4 + wp) * 4;
  const uint32_t oA = 32768u + (uint32_t)(wg * 4 + wp) * 172u + (uint32_t)lane * 4u, oB = 32768u + (uint32_t)(wg * 4 + wp) * 172u + 128u + (uint32_t)(lane / 3) * 4u,
                 oQ = 32768u + 16u * 172u + (uint32_t)(wg * 4 + wp) * 4u;
  const uint32_t sh3 = 5u * (uint32_t)(lane % 3);
#else
  const unsigned char* sc0 = wring + 32768 + (wg * 4 + wp) * 256 + (VL_NK ? g * 32 : lane * 8);
#endif
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = (unsigned)seq % NS, xs = (unsigned)seq % NX;
    mb_wait(S.wf + ws, ((unsigned)seq / NS) & 1u);
    mb_wait(S.xf + xs, ((unsigned)seq / NX) & 1u);
    if (VB_DBG && seq == 0 && tid == 0 && p.dbg) p.dbg[blockIdx.x * 16 + 7] = gtime();
    if (VB_DBG == 1 && VL_DBGB && PB && tid == 0 && p.dbg && seq == S.sb0) XDBG(3);
    const unsigned char* wb = wb0 + ws * SB;
#if   VL_ZD5
    const uint32_t scA = *reinterpret_cast<const uint32_t*>(sc0 + ws * SB);
    const uint32_t scB = *reinterpret_cast<const uint32_t*>(sb0 + ws * SB);
    const uint32_t scC = *reinterpret_cast<const uint32_t*>(sq0 + ws * SB);
#else
    const uint2 sc = *reinterpret_cast<const uint2*>(sc0 + ws * SB);
#endif
    uint64_t xd = xd0 + (uint32_t)(xs * (XS >> 4));  // slot s: + s * XS >> 4 (no carry: smem < 256 KB)
    uint4 cwn = *reinterpret_cast<const uint4*>(wb);
#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {  // one K64 group (four K16 MMAs, half a commit group), next group prefetched
      const uint4 cw = cwn;
      if (kg < 3) cwn = *reinterpret_cast<const uint4*>(wb + (kg + 1) * 512);
      else if (VB_WREL3) slot_free(S.we + ws);  // the stage's last LDS is done (scales were read at the stage start)
#if   VL_ZD5
      uint32_t sg;  // 2 ops for kgroups 0-2 (and + lea / lea.hi), 3 for kgroup 3 (shr + and + lea)
      if (kg == 0) asm("{\n .reg .b32 t;\n and.b32 t, %1, 0x001F001F;\n mad.lo.u32 %0, t, 16, %2;\n}" : "=r"(sg) : "r"(scA), "r"(scC));
      else if (kg == 1) asm("{\n .reg .b32 t;\n and.b32 t, %1, 0x03E003E0;\n mad.hi.u32 %0, t, 0x80000000, %2;\n}" : "=r"(sg) : "r"(scA), "r"(scC));
      else if (kg == 2) asm("{\n .reg .b32 t;\n and.b32 t, %1, 0x7C007C00;\n mad.hi.u32 %0, t, 0x04000000, %2;\n}" : "=r"(sg) : "r"(scA), "r"(scC));
      else asm("{\n .reg .b32 t;\n shr.b32 t, %1, %3;\n and.b32 t, t, 0x001F001F;\n mad.lo.u32 %0, t, 16, %2;\n}" : "=r"(sg) : "r"(scB), "r"(scC), "r"(sh3));
#else
      const uint32_t sw = (kg < 2) ? sc.x : sc.y;
#endif
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int gi = 2 * kg + h;
        if (NCX == 2) {  // diagnostic: no dequant (raw code words as A fragments), wgmma kept
          const uint32_t w0 = h ? cw.z : cw.x, w1 = h ? cw.w : cw.y;
          af[gi % (GP * PD)][0][0] = w0; af[gi % (GP * PD)][0][1] = w0; af[gi % (GP * PD)][0][2] = w0; af[gi % (GP * PD)][0][3] = w0;
          af[gi % (GP * PD)][1][0] = w1; af[gi % (GP * PD)][1][1] = w1; af[gi % (GP * PD)][1][2] = w1; af[gi % (GP * PD)][1][3] = w1;
        } else if (NCX != 1) {
#if   VL_ZD5
          dqg(h ? cw.z : cw.x, sg, af[gi % (GP * PD)][0]);
          dqg(h ? cw.w : cw.y, sg, af[gi % (GP * PD)][1]);
#else
          dq(h ? cw.z : cw.x, sw, af[gi % (GP * PD)][0], kg & 1);
          dq(h ? cw.w : cw.y, sw, af[gi % (GP * PD)][1], kg & 1);
#endif
        }
        if (!VB_WREL6 && !VB_ARR1 && gi == 7) slot_free(S.we + ws);  // this thread's codes / scales of the stage are consumed (every thread arrives)
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int s = 2 * gi + jj;
          if (NCX == 3) { asm volatile("" :: "r"(af[gi % (GP * PD)][jj][0]), "r"(af[gi % (GP * PD)][jj][1]), "r"(af[gi % (GP * PD)][jj][2]), "r"(af[gi % (GP * PD)][jj][3])); }
          if (NCX == 1 || NCX == 3) { if (FIRST && s == 0) { _Pragma("unroll") for (int q = 0; q < NTM * 4; ++q) d[q >> 2][q & 3] = 0.f; } }
          else if (FIRST && s == 0) WG<NTT>::mma0(d, af[0][0], xd);
          else WG<NTT>::mma(d, af[gi % (GP * PD)][jj], xd + (uint32_t)(16 * s));
        }
        // VB_WREL6: free the weight slot right after group 6's wgmmas are issued (they consumed the last LDS.128 of the
        // stage; group 7's words are already in registers): asm volatile order keeps the arrive after the consuming issue
        if ((VB_WREL6 && gi == 6) || (VB_ARR1 && !VB_WREL6 && !VB_WREL3 && gi == 7)) slot_free(S.we + ws);  // after this group's wgmma issue
        // Commit after four pairs (eight MMAs); keep the newest group pending.
        // The retired group's four pair buffers can now be reused.
        if ((gi + 1) % GP == 0) { wg_commit(); wg_wait<PD - 1>(); }
        if (gi == GP - 1 && !FIRST) {  // gi=3: the first new eight-MMA group
          // has committed and wait-1 retired the previous stage's last group.
          // The peeled first stage has no previous x slot; every steady stage does.
          slot_free(S.xe + xprev);
          xprev = -1;
        }
        if (VB_DREL == 1 && FIRST && gi == 3) flush_pend(p, pend, wg, wt);
      }
    }
    xprev = xs;
    ++seq;
  };
  const int seqe = seq + (s1 - s0);  // the stage counter drives the loop (one live register instead of two)
  stage(std::true_type{});
#pragma unroll 1
  while (seq < seqe) stage(std::false_type{});
  wg_wait<0>();
  slot_free(S.xe + xprev);
  const int u = j * (PB ? 16 : 32) + ub;
  const int bar = 2 + wg;
  if (s0 > 0 || s1 < 16) {
    // finisher: phase B (and phase A without VB_REORD) the share holding stage 0, at the end of its CTA's range; phase A with
    // VB_REORD the share holding stage 15 (both shares of a 2-way split run early in their CTAs). Partials are summed in
    // ascending CTA order after the finisher's own (deterministic for any number of shares).
    constexpr bool UP = PB || !VB_REORD;  // the other shares sit in later CTAs
    if (UP ? (s0 > 0) : (s1 < 16)) {  // not the finisher: store this share's partial sums (plain stores) and count it
#if VL_FXB
      // FXB: this share's split-K partial held in BF16 (two bf16x2 words per n-tile; the finisher adds it in fp32)
      __nv_bfloat16* fb = reinterpret_cast<__nv_bfloat16*>(p.fix) + (((uint32_t)((PB ? G : 0) + c) * 4u + (uint32_t)wg) * (uint32_t)FIXW + (uint32_t)wt * 4u);  // FXA
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        uint32_t lo, hi;  // cvt.rn.bf16x2.f32 d, a, b puts a in the upper half: element order (d0, d1) / (d2, d3) as fp32 had it
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(d[nt][1]), "f"(d[nt][0]));
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(d[nt][3]), "f"(d[nt][2]));
        *reinterpret_cast<uint2*>(fb + nt * 512) = make_uint2(lo, hi);
      }
#else
      float* fb = p.fix + (((uint32_t)((PB ? G : 0) + c) * 4u + (uint32_t)wg) * (uint32_t)FIXW + (uint32_t)wt * 4u);  // FXA
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(d[nt][0], d[nt][1], d[nt][2], d[nt][3]);
#endif
      asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
      if (wt == 0) relx(p, S, F_FX + ((PB ? JMAX * 32 : 0) + u) * 4 + wg, wg);
      return;
    }
    // vb_run enforces 1 <= G <= 256. With at least one job, tot/G >= the
    // largest stage cost (SPB=256, SPA=512), so every CTA range is nonempty.
    // stage_at(x) < end iff x < cost(end). Thus the last contributing CTA is
    // ceil(cost(end)*G/tot)-1. The mirrored rule uses cost(start+1).
    // JMAX=128 bounds edge*G below 2^32 in either phase.
    int nsh;
    if (UP) {
      const uint32_t edge = S.cp[PB][j] + (uint32_t)((ub + 1) * 16) * scost(PB, S.jC[j]);
      const uint32_t tot = S.cp[PB][S.nJ];
      nsh = (int)((edge * (uint32_t)G - 1u) / tot) - c;
    } else {
      const uint32_t edge = S.cp[PB][j] + (uint32_t)(ub * 16 + 1) * scost(PB, S.jC[j]);
      const uint32_t tot = S.cp[PB][S.nJ];
      nsh = c - (int)((edge * (uint32_t)G - 1u) / tot);
    }
    if (wt == 0) { while (ld_acq(p.flags + F_FX + ((PB ? JMAX * 32 : 0) + u) * 4 + wg) < nsh) { } }
    asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
    const int k0 = UP ? c + 1 : c - nsh;
#if VL_FXU  // FXU: partner loop rolled (no hoisted, spilled partner-slot addresses)
#pragma unroll 1
#endif
    for (int k = k0; k < k0 + nsh; ++k) {
#if VL_FXB
      // FXB: partner share's BF16 partial, widened to fp32 (exact) and added in fp32
      const __nv_bfloat16* fb = reinterpret_cast<const __nv_bfloat16*>(p.fix) + (((uint32_t)((PB ? G : 0) + k) * 4u + (uint32_t)wg) * (uint32_t)FIXW + (uint32_t)wt * 4u);  // FXA
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        uint2 v;  // same load form as the fp32 path's ldcgf4 (asm volatile ld.global.cg + memory clobber): identical ordering
        asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(fb + nt * 512) : "memory");
        d[nt][0] += __uint_as_float(v.x << 16); d[nt][1] += __uint_as_float(v.x & 0xFFFF0000u);
        d[nt][2] += __uint_as_float(v.y << 16); d[nt][3] += __uint_as_float(v.y & 0xFFFF0000u);
      }
#else
      const float* fb = p.fix + (((uint32_t)((PB ? G : 0) + k) * 4u + (uint32_t)wg) * (uint32_t)FIXW + (uint32_t)wt * 4u);  // FXA
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const float4 v = ldcgf4(fb + nt * 512);
        d[nt][0] += v.x; d[nt][1] += v.y; d[nt][2] += v.z; d[nt][3] += v.w;
      }
#endif
    }
    if (wt == 0) p.flags[F_FX + ((PB ? JMAX * 32 : 0) + u) * 4 + wg] = 0;  // self-cleaning: only this WG reads it
  }
  // ---- epilogue of a whole unit: warp wp of WG wg = tile rt (16 rows) of the expert
  const int cnt = S.jC[j], rt = ub * 16 + wg * 4 + wp;
  if (!PB) {
    const int npad = ((cnt + 7) >> 3) << 3, col = rt * 8 + g;
    const float gsc = ew0;  // loaded before the stage loop
    unsigned char* xb = reinterpret_cast<unsigned char*>(p.xB) + (size_t)S.jrow[j] * 8192;
    {  // PX16: lane (g, t4) of warp q holds feature P(rt*8 + g) = element g of chunk kk(ub, q) for tokens 2 t4 + h
      const int q = wg * 4 + wp, tq = (g >> 1) & 3;
      const bool od = (g & 1) != 0;
      const int kk = 2 * (4 * ((ub & 1) * 2 + (q >> 3)) + ((q >> 1) & 3)) + (q & 1);
      unsigned char* xq = xb + (size_t)(ub >> 1) * (size_t)npad * 512u + (uint32_t)((kk * 8 + 2 * t4 + (od ? 1 : 0)) * 16);
#pragma unroll
      for (int n4 = 0; n4 < NTT; n4 += 4) {
        uint32_t w[4];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int nt = n4 + jj;
          if (nt < NTT) {
            float vv[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float gt = d[nt][h] * gsc, up = d[nt][2 + h] * gsc;
              const float sl = VL_SILT ? 0.5f * gt * (1.f + tanh_ap(0.5f * gt)) : (VL_EPX ? __fdividef(gt, 1.f + __expf(-gt)) : gt / (1.f + __expf(-gt)));
              vv[h] = sl * up;
            }
            const float rcv = __shfl_xor_sync(0xffffffffu, od ? vv[0] : vv[1], 4);   // partner lane ^ 4 = g ^ 1, same t4
            const float lo = od ? rcv : vv[0], hi = od ? vv[1] : rcv;
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
            w[jj] = *reinterpret_cast<const uint32_t*>(&b2);
          } else {
            w[jj] = 0u;
          }
        }
        // 4x4 transpose over tq = g >> 1 (lane bits 3, 4): afterwards lane tq holds word c of lane c for n-tile n4 + tq
#pragma unroll
        for (int r = 1; r <= 2; r <<= 1) {
#pragma unroll
          for (int a = 0; a < 4; ++a) {
            if (a & r) continue;
            const bool hl = (tq & r) != 0;
            const uint32_t snd = hl ? w[a] : w[a ^ r];
            const uint32_t got = __shfl_xor_sync(0xffffffffu, snd, r * 8);
            if (hl) w[a] = got; else w[a ^ r] = got;
          }
        }
        if (n4 + tq < NTT && VL_EPD != 1) stk_v4(xq + (size_t)(n4 + tq) * 4096, w);
      }
    }
    if (false)
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {   // PK2: lane pairs (g, g ^ 1) = adjacent K (e bit): one 4-B bf16x2 store per lane per n-tile
      float vv[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float gt = d[nt][h] * gsc, up = d[nt][2 + h] * gsc;
        const float sl = VL_SILT ? 0.5f * gt * (1.f + tanh_ap(0.5f * gt)) : (VL_EPX ? __fdividef(gt, 1.f + __expf(-gt)) : gt / (1.f + __expf(-gt)));  // EPX: no IEEE-division slow path
        vv[h] = sl * up;
      }
      const bool od = (g & 1) != 0;
      const float rcv = __shfl_xor_sync(0xffffffffu, od ? vv[0] : vv[1], 4);   // partner lane ^ 4 = g ^ 1, same t4
      const float lo = od ? rcv : vv[0], hi = od ? vv[1] : rcv;
      if (VL_EPD != 1) stk_bf16x2(xb + nt * 4096, lo, hi);
    }
    if (VL_EFX) asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
    if (wt == 0) {
      const unsigned long long t0 = VB_DBG ? gtime() : 0ull;
      relx(p, S, F_DA + j * 16 + (ub >> 1), wg);
      if (VB_DBG && p.dbg && wg == 0) p.dbg[blockIdx.x * 16 + 8] += gtime() - t0;
    }
  } else {
    const int js = S.jS[j], n0 = rt * 16 + g;
    const float w0 = ew0, w8 = ew8;  // loaded before the stage loop
    {  // all products, then the 3 shuffle rounds over every (n-tile, h) at once, then predicated stores: no branch regions
      float yv[NTT][2][2], sv[NTT][2];
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          yv[nt][h][0] = d[nt][h] * w0; yv[nt][h][1] = d[nt][2 + h] * w8;
          sv[nt][h] = yv[nt][h][0] * yv[nt][h][0] + yv[nt][h][1] * yv[nt][h][1];
        }
#pragma unroll
      for (int o = 4; o <= 16; o <<= 1)
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
          for (int h = 0; h < 2; ++h) sv[nt][h] += __shfl_xor_sync(0xffffffffu, sv[nt][h], o);
      float* yb = p.y + (size_t)(js + 2 * t4) * 4096 + n0;
      float* sb = p.ssp + (size_t)(js + 2 * t4) * 256 + rt;
      const int cl = cnt - 2 * t4;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int m = nt * 8 + h;
          const bool ok = m < cl && VL_EPD != 1;
          stp_f32(yb + m * 4096, yv[nt][h][0], ok);
          stp_f32(yb + m * 4096 + 8, yv[nt][h][1], ok);
          stp_f32(sb + m * 256, sv[nt][h], ok && g == 0);
        }
    }
    if (false)
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = nt * 8 + 2 * t4 + h;
        const float y0 = d[nt][h] * w0, y8 = d[nt][2 + h] * w8;
        float sq = y0 * y0 + y8 * y8;  // this tile's 16 columns of token n: reduced over the 8 row groups (fixed order)
        if (VL_EPD != 3) {
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        }
        if (n < cnt && VL_EPD != 1) {
          stk_f32(p.y + (size_t)(js + n) * 4096 + n0, y0);
          stk_f32(p.y + (size_t)(js + n) * 4096 + n0 + 8, y8);
          if (g == 0) stk_f32(p.ssp + (size_t)(js + n) * 256 + rt, sq);
        }
      }
    asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
    if (wt == 0) {
      const unsigned long long t0 = VB_DBG ? gtime() : 0ull;
      relx(p, S, F_DB + j, wg);
      if (VB_DBG && p.dbg && wg == 0) p.dbg[blockIdx.x * 16 + 9] += gtime() - t0;
    }
  }
}

// x gather loop (rows [q0, q1) of all jobs -> xA), threads gt of GT
template <int GT, int U2 = 2>
__device__ __forceinline__ void gather_rows(const P& p, const Sm& S, int gt, int q0, int q1, int nJ) {
      // item = (row, 64-K group, i): 4 x 8 B loads (words 8 t + 2 i, + 1) -> 2 x 16 B stores (half 0 / 1); a thread's two items'
  // loads are issued before their stores (stores may alias later loads: one dependent L2 round trip per pair otherwise)
  const int n_it = (q1 - q0) * 256;
  for (int b0 = gt; b0 < n_it; b0 += U2 * GT) {
    uint2 v[U2][4];
    unsigned char* dst[U2];
    int kk0[U2], np[U2], rr[U2];
#pragma unroll
    for (int u2 = 0; u2 < U2; ++u2) {
      const int it = b0 + u2 * GT;
      dst[u2] = nullptr;
      if (it < n_it) {
        const int q = q0 + (it >> 8), G6 = (it >> 2) & 63, i = it & 3;
        int j = 0, hi = nJ;  // last job with jrow[j] <= q
        while (hi - j > 1) { const int mid = (j + hi) >> 1; if (S.jrow[mid] <= q) j = mid; else hi = mid; }
        const int r = q - S.jrow[j], cnt = S.jC[j];
        np[u2] = ((cnt + 7) >> 3) << 3; rr[u2] = r; kk0[u2] = G6 * 64 + 4 * i;
        dst[u2] = reinterpret_cast<unsigned char*>(p.xA) + (size_t)S.jrow[j] * 8192;
        if (r < cnt) {
          const uint2* src = reinterpret_cast<const uint2*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * 4096 + G6 * 64) + i;
#pragma unroll
          for (int tt = 0; tt < 4; ++tt) {
            uint2 w2; asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(w2.x), "=r"(w2.y) : "l"(src + 4 * tt) : "memory");
            v[u2][tt] = w2;
          }
        } else {
#pragma unroll
          for (int tt = 0; tt < 4; ++tt) v[u2][tt] = make_uint2(0u, 0u);
        }
      }
    }
#pragma unroll
    for (int u2 = 0; u2 < U2; ++u2)
      if (dst[u2] != nullptr) {
        *reinterpret_cast<uint4*>(dst[u2] + xoff(np[u2], rr[u2], kk0[u2])) = make_uint4(v[u2][0].x, v[u2][1].x, v[u2][2].x, v[u2][3].x);
        *reinterpret_cast<uint4*>(dst[u2] + xoff(np[u2], rr[u2], kk0[u2] + 2)) = make_uint4(v[u2][0].y, v[u2][1].y, v[u2][2].y, v[u2][3].y);
      }
  }
}
// CG: 4 x 4 word transpose among lanes {rr + 8 t}: lane t gets word t of every t'' (out[k] = in_k[t])
__device__ __forceinline__ uint32_t sel4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int k) {
  return (k & 2) ? ((k & 1) ? a3 : a2) : ((k & 1) ? a1 : a0);
}
__device__ __forceinline__ uint4 tr4(uint4 v, int t) {
  const uint32_t m0 = sel4(v.x, v.y, v.z, v.w, t);
  const uint32_t m1 = __shfl_xor_sync(0xffffffffu, sel4(v.x, v.y, v.z, v.w, t ^ 1), 8);
  const uint32_t m2 = __shfl_xor_sync(0xffffffffu, sel4(v.x, v.y, v.z, v.w, t ^ 2), 16);
  const uint32_t m3 = __shfl_xor_sync(0xffffffffu, sel4(v.x, v.y, v.z, v.w, t ^ 3), 24);
  return make_uint4(sel4(m0, m1, m2, m3, t), sel4(m0, m1, m2, m3, t ^ 1), sel4(m0, m1, m2, m3, t ^ 2), sel4(m0, m1, m2, m3, t ^ 3));
}
// CG: units [u0, u1) of this CTA (unit u = 8-row block u >> 6 of the padded row space, 64-K group u & 63), warp-strided
template <int UB>
__device__ __forceinline__ void gather_cg(const P& p, const Sm& S, int warp, int lane, int u0, int u1, int nJ) {
  const int rr = lane & 7, t = lane >> 3;
#pragma unroll 1
  for (int ub = u0 + warp; ub < u1; ub += UB * NCW) {
    uint4 v[UB][2];
    uint32_t dof[UB];
#pragma unroll
    for (int k = 0; k < UB; ++k) {
      const int u = ub + k * NCW;
      v[k][0] = make_uint4(0u, 0u, 0u, 0u); v[k][1] = v[k][0]; dof[k] = 0u;
      if (u < u1) {  // warp-uniform
        const int G6 = u & 63, q8 = (u >> 6) * 8;
        int j = 0, hi = nJ;  // last job with jrow[j] <= q8 (jobs are 8-row aligned: the whole block is in job j)
        while (hi - j > 1) { const int mid = (j + hi) >> 1; if (S.jrow[mid] <= q8) j = mid; else hi = mid; }
        const int r = q8 + rr - S.jrow[j], cnt = S.jC[j], np = ((cnt + 7) >> 3) << 3;
        dof[k] = (uint32_t)S.jrow[j] * 8192u + (uint32_t)(G6 >> 2) * (uint32_t)np * 512u
                 + (uint32_t)((((r >> 3) * 32 + 8 * (G6 & 3) + t) * 8 + rr) * 16);
        if (r < cnt) {
          const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * 4096 + G6 * 64 + 16 * t);
          v[k][0] = __ldcg(src); v[k][1] = __ldcg(src + 1);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < UB; ++k) {
      if (ub + k * NCW < u1) {  // warp-uniform (shuffles inside)
        const uint4 o0 = tr4(v[k][0], t), o1 = tr4(v[k][1], t);
        unsigned char* d = reinterpret_cast<unsigned char*>(p.xA) + dof[k];
        *reinterpret_cast<uint4*>(d) = o0;          // kk = 8 G + t      (a = 0)
        *reinterpret_cast<uint4*>(d + 512) = o1;    // kk = 8 G + 4 + t  (a = 1)
      }
    }
  }
}
template <bool PB>
__device__ __forceinline__ void phase(const P& p, Sm& S, unsigned char* wring, unsigned char* xring, int& seq, int& qn) {
  const int G = gridDim.x, c = blockIdx.x;
  const int g0 = S.rg[2 * PB], g1 = S.rg[2 * PB + 1];
  const int ul = PB ? 4 : 5;
  int pend = -1;
  const int sp = split_pt(PB, g0, g1);
#pragma unroll 1
  for (int i = 0; i < g1 - g0;) {
    const int gs = ord_at(g0, g1, sp, i), ge = (i < g1 - sp) ? g1 : sp;  // end of the current sub-range
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int j = u >> ul, ub = u & ((1 << ul) - 1);
    if (VL_LRI && (threadIdx.x & 127) == 0) S.lsg[threadIdx.x >> 7] = (i + (s1 - s0) >= g1 - g0);  // this WG's last segment of the phase
    switch ((S.jC[j] + 7) >> 3) {  // every n-tile variant inlined: ptxas serializes all wgmmas if any pipeline lacks registers (C7512)
      case 1: seg<1, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 2: seg<2, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 3: seg<3, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 4: seg<4, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 5: seg<5, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 6: seg<6, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 7: seg<7, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      default: seg<8, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
    }
    i += s1 - s0;
  }
  if (VB_DREL == 1) flush_pend(p, pend, (threadIdx.x >> 7), threadIdx.x & 127);
}

template<int FIXED_M = 0>
__global__ void __launch_bounds__(NTL, 1) vb_kernel(P p) {
  const int ROUTE_M = FIXED_M > 0 ? FIXED_M : p.M;
  Sm& S = *reinterpret_cast<Sm*>(vbsm);
  unsigned char* wring = vbsm + ((sizeof(Sm) + 1023) / 1024) * 1024;
  unsigned char* xring = wring + NS * SB;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = gridDim.x, c = blockIdx.x;
  if (tid == 0) BDBG(0);
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) { mb_init(S.wf + k, 1); mb_init(S.we + k, VB_ARR1 ? NCW : NT); }
    for (int k = 0; k < NX; ++k) { mb_init(S.xf + k, 1); mb_init(S.xe + k, VB_ARR1 ? NCW : NT); }
    mb_init(&S.gd, 1);
    S.dseg = 0;
    mb_init(&S.bpr, 1);
    for (int k = 0; k < NWG; ++k) { mb_init(&S.hf[k], VB_DREL == 3 ? 1 : 128); mb_init(&S.he[k], 1); S.hn[k] = 0; S.rc[k] = 0; }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int li = c * NTL + tid; li < ROUTE_M * 64; li += G * NTL)  // every x row into L2 (the gather reads them right after routing)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  // ---- routing (identical in every CTA): consumer warp w owns routes [w * CH, w * CH + CH), counts per expert
  const int E = ROUTE_M * 8;
  const int CH = FIXED_M == 256 ? ((p.M * 8 + NCW - 1) / NCW + 31) / 32 * 32 : ((E + NCW - 1) / NCW + 31) / 32 * 32;  // routes per warp (<= 192)
  // Narrow constant propagation preserves all 32 HGMMA core spans on CUDA 12.9.
  // Keep G dynamic: folding it perturbs stage scheduling; dispatch still checks 132.
  const int CH_SCAN = FIXED_M == 128 ? ((p.M * 8 + NCW - 1) / NCW + 31) / 32 * 32 : CH;
  int er[6];
  unsigned pmk[6];  // pass-1 match masks, reused by the compaction
#pragma unroll
  for (int k = 0; k < 6; ++k) { er[k] = -1; pmk[k] = 0u; }
  if (warp < NCW) {
    S.wc[warp][lane] = 0;
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 6; ++k) {  // every id load issued before the first use (one DRAM round trip)
      const int r = warp * CH_SCAN + 32 * k + lane;
      if (32 * k < CH_SCAN && r < E && r < (warp + 1) * CH_SCAN) er[k] = __ldcg(p.ids + r);
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int r = warp * CH_SCAN + 32 * k + lane;
      if (32 * k < CH_SCAN) {
        if (r < E && r < (warp + 1) * CH_SCAN) { const int e = er[k] - p.ls; er[k] = (e >= 0 && e < p.nl) ? e : -1; } else er[k] = -1;
        const unsigned pe = __match_any_sync(0xffffffffu, er[k]);
        pmk[k] = pe;
        if (er[k] >= 0 && lane == __ffs(pe) - 1) S.wc[warp][er[k]] += __popc(pe);
        __syncwarp();
      }
    }
    if (tid == 0) XDBG(0);
  }
  __syncthreads();
  if (tid == 0) XDBG(1);
  if (warp == 0) {
    int wv[NCW], cn = 0;
#pragma unroll
    for (int w = 0; w < NCW; ++w) { wv[w] = S.wc[w][lane]; cn += wv[w]; }
    const int nj = (cn + FT - 1) / FT;
    int ic = cn, ij = nj;
#pragma unroll
    for (int dd = 1; dd < 32; dd <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, ic, dd), b = __shfl_up_sync(0xffffffffu, ij, dd);
      if (lane >= dd) { ic += a; ij += b; }
    }
    const int o = ic - cn, jb = ij - nj;
    S.ex0[lane] = o; S.jf0[lane] = jb;
    int ob = o;
#pragma unroll
    for (int w = 0; w < NCW; ++w) { S.wc[w][lane] = ob; ob += wv[w]; }
    for (int q = 0; q < nj; ++q) {  // balanced split of a hot expert into nj jobs of <= FT tokens
      const int a0 = cn * q / nj, a1 = cn * (q + 1) / nj;
      S.jE[jb + q] = lane; S.jS[jb + q] = o + a0; S.jC[jb + q] = a1 - a0;
    }
    if (lane == 31) { S.nJ = ij; S.ex0[32] = ic; S.jf0[32] = ij; }
    __syncwarp();
    const int nJ = __shfl_sync(0xffffffffu, ij, 31);
    // padded row base of every job in xA / xB and the stream-K cost prefixes (warp scans over jobs)
    int carry = 0;
    uint32_t ca = 0, cb = 0;
    for (int j0 = 0; j0 < nJ; j0 += 32) {
      const int jj = j0 + lane;
      const int cntj = jj < nJ ? S.jC[jj] : 0;
      int v = jj < nJ ? ((cntj + 7) >> 3) << 3 : 0;
      uint32_t va = jj < nJ ? scost(0, cntj) * SPA : 0u, vbb = jj < nJ ? scost(1, cntj) * SPB : 0u;
      int iv = v; uint32_t ia = va, ib = vbb;
#pragma unroll
      for (int dd = 1; dd < 32; dd <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, iv, dd);
        const uint32_t b = __shfl_up_sync(0xffffffffu, ia, dd), b2 = __shfl_up_sync(0xffffffffu, ib, dd);
        if (lane >= dd) { iv += a; ia += b; ib += b2; }
      }
      if (jj < nJ) { S.jrow[jj] = carry + iv - v; S.cp[0][jj] = ca + ia - va; S.cp[1][jj] = cb + ib - vbb; }
      carry += __shfl_sync(0xffffffffu, iv, 31); ca += __shfl_sync(0xffffffffu, ia, 31); cb += __shfl_sync(0xffffffffu, ib, 31);
    }
    if (lane == 0) { S.jrow[nJ] = carry; S.cp[0][nJ] = ca; S.cp[1][nJ] = cb; }
  }
  __syncthreads();
  if (tid == 0) XDBG(2);
  if (warp < NCW) {  // compact rows: expert order, route order within an expert (deterministic)
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int r = warp * CH + 32 * k + lane;
      if (32 * k < CH) {
        const unsigned pe = pmk[k];
        if (er[k] >= 0) {
          const int row = S.wc[warp][er[k]] + __popc(pe & ((1u << lane) - 1u));
          S.pos[r] = (short)row; S.ent[row] = (short)r;
        } else if (r < E && r < (warp + 1) * CH) {
          S.pos[r] = -1;
        }
        __syncwarp();
        if (er[k] >= 0 && lane == __ffs(pe) - 1) S.wc[warp][er[k]] += __popc(pe);
        __syncwarp();
      }
    }
  }
  // ranges = range_of's (same integers: tot * cc < 2^32), one boundary per lane; the weight producer starts streaming without
  // waiting for the compaction; the x producer (bar 6) and the consumers (bar 7, also orders their compaction) wait for S.rg
  if (warp == NCW) {
    if (lane < 4) {
      const int pb = lane >> 1, cc = c + (lane & 1), n = S.nJ * (pb ? SPB : SPA);
      const uint32_t tot = S.cp[pb][S.nJ];
      S.rg[lane] = cc == 0 ? 0 : (cc == G ? n : stage_at(S, pb, (tot * (uint32_t)cc) / (uint32_t)G));
    }
    __syncwarp();
    if (lane < 2 && S.rg[2 * lane + 1] < S.rg[2 * lane]) S.rg[2 * lane + 1] = S.rg[2 * lane];
    __syncwarp();
    if (VB_DBG && p.dbg && lane < 4) p.dbg[blockIdx.x * 16 + 10 + lane] = (unsigned long long)S.rg[lane];
    if (lane == 0) XDBG(7);
    if (!VL_ES) asm volatile("bar.arrive 6, 64;" ::: "memory");
    asm volatile("bar.arrive 7, %0;" :: "n"(NT + (VL_ES ? 128 : 32)) : "memory");
  } else if (warp == NCW + 1 && !VL_ES) {
    asm volatile("bar.sync 6, 64;" ::: "memory");
  } else if (warp < NCW || (VL_ES && warp >= NCW + 1)) {  // consumers (+ VL_ES: x producer and gather warps); not VB_RG's idle warps
    asm volatile("bar.sync 7, %0;" :: "n"(NT + (VL_ES ? 128 : 32)) : "memory");
  }
  if (VL_RTS) __syncthreads();  // diagnostic: RT ranges + a full CTA barrier (RG + RT hang bisect)
  if (tid == 0) BDBG(1);
  const int nJ = S.nJ;
  if (warp >= NCW) {
  // 512*112 + 128*32 = 640*96 = 61440 registers; the proven RTS
  // CTA barrier above precedes every role's redistribution.
  asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
  if (warp == NCW) {
    if ((VB_DREL == 2 || VB_DREL == 3) && lane >= 1 && lane <= NWG) {  // release helpers (one lane per consumer warpgroup)
      const int wg = lane - 1;
      for (int n = 0;; ++n) {
        mb_wait_s(&S.hf[wg], (uint32_t)(n & 1));
        const int idx = S.hq[wg];
        mb_arrive(&S.he[wg]);
        if (idx < 0) break;
        red_rel(p.flags + idx, 1);
      }
    }
    if (lane == 0) {
      if (VB_WDLY == 1) mb_wait(&S.gd, 0u);  // this CTA's gather is released
      w0d_spin();  // W stage-0 issue paced ~VL_W0D ns after the gather/hand-off start so weight bursts don't delay the latency-bound x hand-off; exact.
      int n = 0;
      for (int pb = 0; pb < 2; ++pb) {
        const int g0 = S.rg[2 * pb], g1 = S.rg[2 * pb + 1], spj = pb ? SPB : SPA;
        const unsigned char* base = pb ? p.wB : p.wA;
        const int sp = split_pt(pb, g0, g1);
        if (VB_BORD && pb) mb_wait(&S.bpr, 0u);
        for (int i = 0; i < g1 - g0; ++i, ++n) {
          const int gs = ord_at(g0, g1, sp, i), ws = n % NS, j = gs / spj;
          if (n >= NS) mb_wait(S.we + ws, (uint32_t)(((n / NS) & 1) ^ 1));
          if (VB_WDLY >= 2 && n == VB_WDLY - 1) mb_wait(&S.gd, 0u);  // first WDLY-1 stages at once, the rest after this CTA's gather (gather loads not queued behind the whole weight burst)
          const int sst = (VB_BORD && pb) ? bp_st(S, j, gs & 15, gs >> 4) : (gs & 15);
          const size_t blk = (size_t)(p.ls + S.jE[j]) * spj + ((gs - j * spj) & ~15) + sst;
          bulk_w(wring + ws * SB, base + blk * SBR, SBR, S.wf + ws);
        }
      }
    }
  } else if (warp == NCW + 1 && VB_XW) {  // ---- x producer (whole warp, VB_XW): phase-B readiness of the next 16 stages
    // polled by 16 lanes in one round trip (ballot), so a per-stage acquire never sits in front of each bulk copy;
    // lane 0 issues the copies
    int n = 0;
    for (int pb = 0; pb < 2; ++pb) {
      const int g0 = S.rg[2 * pb], g1 = S.rg[2 * pb + 1], spj = pb ? SPB : SPA;
      const unsigned char* base = reinterpret_cast<const unsigned char*>((pb && !VL_BXA) ? p.xB : p.xA);  // VL_BXA: diagnostic, phase B reads xA (wrong)
      int curj = -1, rdy = 0;
      const int sp = split_pt(pb, g0, g1);
      if (VB_BORD && pb) mb_wait(&S.bpr, 0u);
      for (int i = 0; i < g1 - g0; ++i, ++n) {
        const int gs = ord_at(g0, g1, sp, i), xs = n % NX, j = gs / spj;
        const int st = (VB_BORD && pb) ? bp_st(S, j, gs & 15, gs >> 4) : (gs & 15);
        const int npad = ((S.jC[j] + 7) >> 3) << 3;
        if (!pb && j != curj) {
          curj = j;
          if (lane == 0) {
            while (ld_acq(p.flags + F_XR + j) < npad * XRU) { }
            asm volatile("fence.proxy.async.global;" ::: "memory");  // xA rows of job j (all written before its count)
          }
        }
        if (pb && i >= rdy && !VL_NOPOLL) {
          for (;;) {
            const int ii = i + lane;
            bool ok = false;
            if (lane < 16 && ii < g1 - g0) {
              const int gs2 = ord_at(g0, g1, sp, ii), j2 = gs2 / spj;
              const int st2 = VB_BORD ? bp_st(S, j2, gs2 & 15, gs2 >> 4) : (gs2 & 15);
              ok = ld_acq(p.flags + F_DA + j2 * 16 + st2) >= 8;
            }
            const unsigned m = __ballot_sync(0xffffffffu, ok) & 0xFFFFu;
            const int r = __ffs(~m) - 1;  // consecutive ready stages from i (16 if all)
            if (r > 0) { rdy = i + r; break; }
            __nanosleep(64);
          }
          __syncwarp();
          if (VB_DBG && p.dbg && lane == 0 && i == 0) p.dbg[blockIdx.x * 16 + 14] = gtime();
          if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");  // xB of the stages just found ready
        }
        if (lane == 0) {
          if (n >= NX) mb_wait(S.xe + xs, (uint32_t)(((n / NX) & 1) ^ 1));
          bulk(xring + xs * XS, base + (size_t)S.jrow[j] * 8192 + (size_t)st * npad * 512, (uint32_t)npad * 512u, S.xf + xs);
        }
        __syncwarp();
      }
    }
  } else if (warp == NCW + 1) {  // ---- x producer (lane 0 only): each stage's x slice (xA: after the gather; xB: after its 2 A units)
    if (lane == 0) {
      int n = 0;
      for (int pb = 0; pb < 2; ++pb) {
        const int g0 = S.rg[2 * pb], g1 = S.rg[2 * pb + 1], spj = pb ? SPB : SPA;
        const unsigned char* base = reinterpret_cast<const unsigned char*>(pb ? p.xB : p.xA);
        int curj = -1;
        const int sp = split_pt(pb, g0, g1);
        if (VB_BORD && pb) mb_wait(&S.bpr, 0u);
        for (int i = 0; i < g1 - g0; ++i, ++n) {
          const int gs = ord_at(g0, g1, sp, i), xs = n % NX, j = gs / spj;
          const int st = (VB_BORD && pb) ? bp_st(S, j, gs & 15, gs >> 4) : (gs & 15);
          const int npad = ((S.jC[j] + 7) >> 3) << 3;
          if (!pb && j != curj) {
            curj = j;
            while (ld_acq(p.flags + F_XR + j) < npad * XRU) { if (VB_HLW) __nanosleep(32); }
            asm volatile("fence.proxy.async.global;" ::: "memory");  // xA rows of job j (all written before its count)
          }
          if (pb) {
            if (VB_DBG == 2 && p.dbg) {  // [a] first poll ready, [b] spun, [c] spin ns over spun, [d] proxy fence ns
              unsigned long long* xd = p.dbg + gridDim.x * 16 + blockIdx.x * 8 + 4;
              const unsigned long long tw0 = gtime();
              if (ld_acq(p.flags + F_DA + j * 16 + st) >= 8) xd[0] += 1;
              else { xd[1] += 1; while (ld_acq(p.flags + F_DA + j * 16 + st) < 8) { } xd[2] += gtime() - tw0; }
              const unsigned long long tf0 = gtime();
              asm volatile("fence.proxy.async.global;" ::: "memory");
              xd[3] += gtime() - tf0;
              p.dbg[blockIdx.x * 16 + 15] += gtime() - tw0;
            } else if (VB_DBG && p.dbg) {  // B-phase x readiness wait (ns, summed over this CTA's B stages): slot 15
              const unsigned long long tw0 = gtime();
              while (ld_acq(p.flags + F_DA + j * 16 + st) < 8) { }
              p.dbg[blockIdx.x * 16 + 15] += gtime() - tw0;
            } else {
              while (ld_acq(p.flags + F_DA + j * 16 + st) < 8) { if (VB_HLW) __nanosleep(32); }
            }
            if (VB_DBG && p.dbg && i == 0) p.dbg[blockIdx.x * 16 + 14] = gtime();
          }
          if (pb) asm volatile("fence.proxy.async.global;" ::: "memory");  // xB slice of this stage (other CTAs' epilogues)
          if (n >= NX) mb_wait(S.xe + xs, (uint32_t)(((n / NX) & 1) ^ 1));
          bulk(xring + xs * XS, base + (size_t)S.jrow[j] * 8192 + (size_t)st * npad * 512, (uint32_t)npad * 512u, S.xf + xs);
        }
      }
    }
  } else if (VB_DREL == 4 && !VB_HLW && warp == NCW + 2) {  // HS: release helpers on their own (formerly idle) warp
    if (VB_DREL == 4 && !VB_HLW && lane >= 1 && lane <= NWG) {  // release helper: drain this WG's queue in order
      const int wg = lane - 1;
      for (int n = 0;;) {
        const int v = ld_acq_cta(&S.rc[wg]), cnt = v & 0xFFFF;
        for (; n < cnt; ++n) red_rel(p.flags + S.rq[wg][n], 1);
        if (v & 0x10000) break;
        __nanosleep(64);
      }
    }
  } else if (VB_HLW && warp == NCW + 2) {  // ---- release helper warp (lane 0): drains all 4 WG queues in order
    if (lane == 0) {
      int n[NWG] = {0, 0, 0, 0}, done = 0;
      while (done != (1 << NWG) - 1) {
        bool any = false;
#pragma unroll
        for (int wg = 0; wg < NWG; ++wg) {
          const int v = ld_acq_cta(&S.rc[wg]), cnt = v & 0xFFFF;
          for (; n[wg] < cnt; ++n[wg]) { red_rel(p.flags + S.rq[wg][n[wg]], 1); any = true; }
          if (v & 0x10000) done |= 1 << wg;
        }
        if (!any) __nanosleep(32);
      }
    }
  } else if (VL_ES && warp >= NCW + 2) {  // ---- VL_ES gather warps: this CTA's share of all jobs' rows -> xA, then release
    const int R = S.jrow[nJ], gt = tid - (NT + 64);
    const int q0 = (int)((long long)R * c / G), q1 = (int)((long long)R * (c + 1) / G);
    gather_rows<64, 4>(p, S, gt, q0, q1, nJ);
    if (gt == 0) BDBG(6);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("bar.sync 8, 64;" ::: "memory");
    if (gt == 0) {
      int jj = 0;
      for (int q = q0; q < q1;) {
        while (S.jrow[jj + 1] <= q) ++jj;
        const int e2 = min(q1, S.jrow[jj + 1]);
        red_rel(p.flags + F_XR + jj, e2 - q);
        q = e2;
      }
      BDBG(2);
    }
  }
  // the producer warpgroup is done: its warps exit (everything after the role merge is consumer-only)
  asm volatile("exit;" ::: "memory");
  } else {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  {
    // ---- x gather: this CTA's share of all jobs' padded rows -> xA (K-permuted wgmma B layout); pad rows are zeros
    {
      const int gt = tid;
      constexpr int GT = NT;
      const int R = (VL_XG || VL_ES) ? (p.M >> 30) : S.jrow[nJ];  // XG / ES: no rows here (opaque zero keeps the consumer codegen of the gather build)
      const int q0 = (int)((uint32_t)(R * 8) * (uint32_t)c / (uint32_t)G), q1 = (int)((uint32_t)(R * 8) * (uint32_t)(c + 1) / (uint32_t)G);  // units (R * 8 * G < 2^32)
      gather_cg<VB_CGU>(p, S, warp, lane, q0, q1, nJ);
      if (tid == 0) BDBG(6);
      if (!VL_XG && !VL_ES) asm volatile("fence.proxy.async.global;" ::: "memory");
      asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
      if (tid == 0) {  // count this CTA's rows per job (release covers every consumer thread's stores via the barrier)
        int jj = 0;
        for (int q = q0; q < q1;) {  // rows (CG: units, XRU per row)
          while (S.jrow[jj + 1] * XRU <= q) ++jj;
          const int e2 = min(q1, S.jrow[jj + 1] * XRU);
          red_rel(p.flags + F_XR + jj, e2 - q);
          q = e2;
        }
        mb_arrive(&S.gd);
        BDBG(2);
      }
    }
    int seq = 0, qn = 0;
    phase<false>(p, S, wring, xring, seq, qn);
    if (tid == 0) { BDBG(3); S.sb0 = seq; }
    if (tid == 384) XDBG(4);
    phase<true>(p, S, wring, xring, seq, qn);
    if (tid == 384) XDBG(5);
    if (VB_DREL == 2) hrel(S, -1, warp >> 2, tid & 127);
    if (VB_DREL == 3 && (tid & 127) == 0) hput(S, -1, warp >> 2);
    if (VB_DREL == 4 && (tid & 127) == 0) st_rel_cta(&S.rc[warp >> 2], S.rc[warp >> 2] | 0x10000);
    if (tid == 0) BDBG(4);
  }
  __syncwarp();
  asm volatile("setmaxnreg.dec.sync.aligned.u32 96;" ::: "memory");
  }
  if (!VL_NFS) __syncthreads();
  // ---- finalize: item = (token, 1024-column quarter), one per consumer warpgroup at a time; each route's sum of squares
  // = its 256 tile partials summed in a fixed order (deterministic)
  if (warp < NCW) {
    const int wg = warp >> 2, wt = tid & 127, wl = warp & 3, bar = 2 + wg;
    int sit = c * NWG + wg;  // kill switch path: static items
    int ncl = -1;  // FZC: prefetched next claim (thread wt == 0)
    const int qsh = (p.M * 4 > NWG * G) ? 1 : 2;  // FQ: log2 items per token (2 quarters, 1 halves when quarters exceed the WGs)
    const int nit = p.M << qsh;
    for (;;) {  // FD3: claim when free
      if (wt == 0) S.fi[wg] = VB_FD3 ? ((VL_FZC && ncl >= 0) ? ncl : atomicAdd(p.flags + F_EX + 1, 1)) : sit;
      sit += G * NWG;
      asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");  // S.fi visible (read below precedes the body's last barrier)
      const int item = S.fi[wg];
      if (item >= nit) {
        if (item == nit + NWG * G - 1) {  // XZ: globally last claim -> every WG passed its last flag read
          if (wt == 0) asm volatile("fence.acq_rel.gpu;" ::: "memory");
          asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
          for (int i = wt; i < F_ZERO; i += 128) p.flags[i] = 0;
          if (wt == 0) { p.flags[F_EX] = 0; p.flags[F_EX + 1] = 0; }
        }
        break;
      }
      const int t = item >> qsh, qq = (item & ((1 << qsh) - 1)) << (2 - qsh);  // FQ: first quarter of the item
      const int myr = lane < 8 ? (int)S.pos[t * 8 + lane] : -1;   // FZR: route slots before the poll
      const float mytw = lane < 8 ? __ldg(p.tw + t * 8 + lane) : 0.f;
      if (wt < 8) {
        const int r = S.pos[t * 8 + wt];
        if (r >= 0) {
          int e = 0;
          while (S.ex0[e + 1] <= r) ++e;
          int jj = S.jf0[e];
          while (jj + 1 < S.jf0[e + 1] && S.jS[jj + 1] <= r) ++jj;
          while (ld_acq(p.flags + F_DB + jj) < 64) { }
        }
      }
      asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
      const unsigned vmk = __ballot_sync(0xffffffffu, myr >= 0);  // lanes >= 8 hold -1
      const int nv = __popc(vmk);
      int rk[8];
      float wk[8];
      {
        unsigned mm = vmk;
#pragma unroll
        for (int k = 0; k < 8; ++k) {  // k-th valid slot in ascending slot order (= the old compaction order)
          const int sk = mm ? __ffs(mm) - 1 : 0;
          mm &= mm - 1u;
          rk[k] = __shfl_sync(0xffffffffu, myr, sk);
          wk[k] = __shfl_sync(0xffffffffu, mytw, sk);
        }
      }
      const int c0 = qq * 1024 + wt * 8;
      float2 pv[8];
      float4 ya[4], yb[4];
#pragma unroll
      for (int k = 0; k < 8; ++k) {  // one wave: 8 ssp partials + y of the first 4 routes, predicated zero-fill
        const unsigned on = k < nv ? 1u : 0u;
        const int r = k < nv ? rk[k] : 0;
        ldpz2(pv[k], p.ssp + (size_t)r * 256 + 2 * wt, on);
        if (k < 4) { const float* yr = p.y + (size_t)r * 4096 + c0; ldpz4(ya[k], yr, on); ldpz4(yb[k], yr + 4, on); }
      }
      asm volatile("" ::: "memory");
      if (VL_FZC && VB_FD3 && wt == 0) ncl = atomicAdd(p.flags + F_EX + 1, 1);  // FZC: next claim under the gathers
      float ps[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        ps[k] = pv[k].x + pv[k].y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ps[k] += __shfl_xor_sync(0xffffffffu, ps[k], o);
      }
      if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) S.fr[wg][wl][k] = ps[k];
      }
      asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
#pragma unroll 1
      for (int cq = c0; cq < c0 + (1024 << (2 - qsh)); cq += 1024) {  // FQ4: 1 quarter (qsh 2) or 2 quarters (half item, qsh 1)
      if (cq != c0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { const unsigned on = k < nv ? 1u : 0u; const float* yr = p.y + (size_t)(k < nv ? rk[k] : 0) * 4096 + cq; ldpz4(ya[k], yr, on); ldpz4(yb[k], yr + 4, on); }
      }
      float o8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (k < nv) {
          const float ss = ((S.fr[wg][0][k] + S.fr[wg][1][k]) + S.fr[wg][2][k]) + S.fr[wg][3][k];
          const float sc = wk[k] * rsqrtf(ss * (1.f / 4096.f) + p.eps);
          float4 a, b;
          if (k < 4) { a = ya[k]; b = yb[k]; } else { const float* yr = p.y + (size_t)rk[k] * 4096 + cq; a = ldcgf4(yr); b = ldcgf4(yr + 4); }
          o8[0] += sc * a.x; o8[1] += sc * a.y; o8[2] += sc * a.z; o8[3] += sc * a.w;
          o8[4] += sc * b.x; o8[5] += sc * b.y; o8[6] += sc * b.z; o8[7] += sc * b.w;
        }
      }
      uint4 res;
      __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
      for (int i = 0; i < 8; ++i) rb[i] = __float2bfloat16_rn(o8[i]);
      *reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + cq) = res;
      }  // FQ4 quarter loop
      asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");  // S.fr reuse (and every thread read S.fi before the next claim)
    }
  }
  // XZ: no exit chain (the last finalize claimer zeroed the counters); every warp exits on its own
}
}  // namespace vb

static size_t vb_smem() { return ((sizeof(vb::Sm) + 1023) / 1024) * 1024 + (size_t)vb::NS * vb::SB + (size_t)vb::NX * vb::XS; }
int64_t vb_smem_bytes() { return (int64_t)vb_smem(); }

void vb_run(torch::Tensor wA, torch::Tensor wB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor pnw, torch::Tensor x,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor xA, torch::Tensor xB, torch::Tensor y, torch::Tensor fix,
            torch::Tensor ssp, torch::Tensor out, torch::Tensor flags, torch::Tensor dbg, int64_t ls, int64_t nl, double eps, int64_t grid) {
  TORCH_CHECK(grid >= 1 && grid <= 256, "Build B stream-K requires 1 <= grid <= 256");
  vb::P p;
  p.wA = (const unsigned char*)wA.data_ptr(); p.wB = (const unsigned char*)wB.data_ptr();
  p.gsA = gsA.data_ptr<float>(); p.gsB = gsB.data_ptr<float>(); p.pnw = (const __nv_bfloat16*)pnw.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.ids = ids.data_ptr<int>(); p.tw = tw.data_ptr<float>();
  p.xA = (__nv_bfloat16*)xA.data_ptr(); p.xB = (__nv_bfloat16*)xB.data_ptr(); p.y = y.data_ptr<float>(); p.fix = fix.data_ptr<float>(); p.ssp = ssp.data_ptr<float>();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.flags = flags.data_ptr<int>();
  p.dbg = dbg.numel() > 0 ? (unsigned long long*)dbg.data_ptr() : nullptr;
  p.M = (int)x.size(0); p.ls = (int)ls; p.nl = (int)nl; p.eps = (float)eps;
  static bool attr = false;
  const size_t sm = vb_smem();
  if (!attr) {
    cudaFuncSetAttribute(vb::vb_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  vb::vb_kernel<0><<<(int)grid, vb::NTL, sm, st>>>(p);
}
""".replace("__WGMMA_STRUCTS__", _vb_wgmma_src())
_VB_CPP = r"""
void vb_run(torch::Tensor wA, torch::Tensor wB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor pnw, torch::Tensor x,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor xA, torch::Tensor xB, torch::Tensor y, torch::Tensor fix,
            torch::Tensor ssp, torch::Tensor out, torch::Tensor flags, torch::Tensor dbg, int64_t ls, int64_t nl, double eps, int64_t grid);
int64_t vb_smem_bytes();
"""
_VB_ON = 1      # 0 = never use the persistent verify kernel
_VB_MINM = 128  # smallest M on the persistent verify path
_vb_ext = None
_vb_ext5 = None


def _vb_build(zd5):
    return load_inline(
        name=("okc_moe_vb%d_fxb1_xzq4r_fxu1_epf1_pretx" % (5 if zd5 else 8)) + "_v8t",
        cpp_sources=_VB_CPP, cuda_sources=_VB_SRC, functions=["vb_run", "vb_smem_bytes"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "-DVL_ZD5=%d" % zd5],
        verbose=False)


def _vb_get_ext():
    """the vb kernel on the 8-bit scale stage records (36864 B per stage)."""
    global _vb_ext
    if _vb_ext is None:
        _vb_ext = _vb_build(0)
    return _vb_ext


def _vb_get_ext5():
    """the same vb kernel on the 5.33-bit scale-packed stage records (35584 B per stage, VL_ZD5 1)."""
    global _vb_ext5
    if _vb_ext5 is None:
        _vb_ext5 = _vb_build(1)
    return _vb_ext5


def _px16_perm(dev, I=4096):
    """PX16: new phase-A feature f = ub*128 + q*8 + g takes original feature P(f) (gate row P, up row I + P)."""
    f = torch.arange(I, device=dev)
    ub, q, g = f // 128, (f % 128) // 8, f % 8
    P = ub * 128 + 64 * (q >> 3) + 16 * (g >> 1) + 4 * ((q >> 1) & 3) + 2 * (q & 1) + (g & 1)
    assert torch.equal(torch.sort(P).values, f)
    return torch.cat([P, P + I])


def _px16_pack(weights):
    """vb-private sm_rk2 pack of W13 with rows gathered by _px16_perm (lossless; same codes/scales per row)."""
    idx = _px16_perm(weights["w13"].device)
    cp, sp = [], []
    for e in range(weights["w13"].shape[0]):
        w13 = _fold_sign(weights["w13"][e], weights["w13_sf"][e]) if _NSCALE else weights["w13"][e]
        cp.append(_repack_codes(w13[idx].contiguous(), True))
        sp.append(_repack_scales(weights["w13_sf"][e].view(torch.uint8)[idx].contiguous().view(weights["w13_sf"].dtype), True))
    return torch.stack(cp).contiguous(), torch.stack(sp).contiguous()


def _vb_stages(wp, sp, units):
    """sm_rk2 codes [E, RT, 64, 32, 4] int32 + scales [E, RT, 16, 32, 8] uint8 -> [E, units, 16 stages, 36 KB]:
    per stage the 16 tiles' 2 KB of codes (4 kgroups) then their 256 B of scales (lossless permutation)."""
    E = wp.shape[0]
    c = wp.view(E, units, 16, 16, 4, 32, 4).permute(0, 1, 3, 2, 4, 5, 6).contiguous().view(torch.uint8).reshape(E, units, 16, 32768)
    s = sp.view(E, units, 16, 16, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous().reshape(E, units, 16, 4096)
    return torch.cat((c, s), dim=3).contiguous()


def _zd5_pack(st):
    """D5: [E, U, 16, 36864] stage records -> ([E, U, 16, 35584] uint8, bad[E] bool). Codes unchanged; per (stage, warp) base
    b = 120, or the warp-stage minimum c when it is below 120; fields v = c - b must fit 5 bits, else the expert is marked bad.
    Verified by decoding every packed scale back with the kernel's arithmetic."""
    E, U = st.shape[0], st.shape[1]
    dev = st.device
    lane = torch.arange(32, device=dev, dtype=torch.int64)
    r, q = (lane % 3) * 5, lane // 3
    out = torch.empty((E, U, 16, 35584), dtype=torch.uint8, device=dev)
    bad = torch.zeros(E, dtype=torch.bool, device=dev)
    for e in range(E):
        c = st[e, :, :, 32768:].reshape(U, 16, 16, 32, 8).to(torch.int64)   # [unit, stage, warp, lane, 2 kg + h]
        cmin = c.amin(dim=(3, 4)); cmax = c.amax(dim=(3, 4))
        b = torch.minimum(cmin, torch.full_like(cmin, 120))
        bad[e] = bool(((cmax - b) > 31).any()) or bool((b < 1).any())
        v = (c - b[..., None, None]).clamp(0, 31)
        A = v[..., 0] | (v[..., 1] << 16) | (v[..., 2] << 5) | (v[..., 3] << 21) | (v[..., 4] << 10) | (v[..., 5] << 26)
        b3 = (v[..., 6] << r) | (v[..., 7] << (16 + r))
        B = torch.zeros((U, 16, 16, 11), dtype=torch.int64, device=dev)
        B.index_add_(3, q, b3)
        C = ((b << 4) + 0x7600) * 0x00010001
        # exactness: the kernel's decode of every field == (c << 4) + 0x7600 per half
        def dec(word, sh):
            t = (word >> sh) & 0x001F001F
            return (t * 16 + C[..., None]) & 0xFFFFFFFF
        want = ((c << 4) + 0x7600)
        got = torch.stack([dec(A, 0), dec(A, 5), dec(A, 10), dec(B[..., q], r)], dim=-1)   # [U, 16, 16, 32, 4 kg]
        ok = torch.equal(got & 0xFFFF, want[..., 0::2]) and torch.equal(got >> 16, want[..., 1::2])
        if not ok and not bool(bad[e]):
            raise RuntimeError("zd5 pack verification failed for expert %d" % e)
        sc = torch.cat((A, B), dim=3).to(torch.int32).contiguous().view(torch.uint8).reshape(U, 16, 16 * 172)
        out[e, :, :, :32768] = st[e, :, :, :32768]
        out[e, :, :, 32768:32768 + 2752] = sc
        out[e, :, :, 32768 + 2752:] = C.to(torch.int64).to(torch.int32).contiguous().view(torch.uint8).reshape(U, 16, 64)
    return out, bad


def _vb_kernel_fn(data, state, x, ids, tw, M, ls, nl):
    d5 = "vbA5" in state and not bool(state["vb5_bad"][ls:ls + nl].any())
    ext = _vb_get_ext5() if d5 else _vb_get_ext()
    dev = x.device
    nr = M * TOP_K
    rows = nr + 8 * min(128, 32 + nr // 32 + 1)  # padded rows of all jobs, upper bound
    xA = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
    xB = torch.empty((rows, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((nr, H), dtype=torch.float32, device=dev)
    fix = torch.empty((2 * state["vb_grid"] * 4 * 8 * 512,), dtype=torch.float32, device=dev)
    ssp = torch.empty((nr, 256), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    ext.vb_run(state["vbA5"] if d5 else state["vbA"], state["vbB5"] if d5 else state["vbB"], state["gs13"], state["gs2"], state["pnw"], x, ids, tw, xA, xB, y, fix, ssp, out,
               state["vb_flags"], state["vb_dbg"], ls, nl, POST_NORM_EPS, state["vb_grid"])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Persistent kernel for M <= 8 (<= 32 local experts, normalized scales): 36 KB full-K units, all warps K-split on one unit,
# x in registers, routing per CTA, cross-phase prefill, finalize recomputing each route's sum of squares.
# Per call: every CTA (one per SM) routes in smem -> phase A units (job, 16-row gate/up block) -> phase B units (job,
# 16-row block of W2) -> per-token finalize. Jobs = (local expert, <= 8 consecutive routes of it), expert order.
# Scratch: vm_flags (int32): doneA[64] | doneB[64] | exit counter. Self-cleaning: all zero at entry and at exit of every
# call (the last CTA to exit zeroes them after every other CTA has passed its last flag read); never carries data.
_VM_SRC = r"""
#ifndef VM_V8T
#define VM_V8T 0  // V8 empty-barrier refills in the tiny vm<1> (see the Python header)
#endif
#define SPEC_T1 0
#define SPEC_VF 1
#define SPEC_VI 1
#define VM_DBG 0
#define VM_F1 2
#define VM_FIN 1
#define VM_HW 1
#define VM_IW 1
#define VM_NOPF 1
#define VM_NRBW 1
#define VM_NS 3
#define VM_NW 8
#define VM_SLP 1
#define VM_T16 0
#define VM_TGD 0
#define VM_TGNP 0
#define VM_TGR 0
#define VM_TGS 32
#define VM_TGST 2
#define VM_WSER 0

#ifndef SPEC_D1
#define SPEC_D1 1
#endif
#ifndef SPEC_V1
#define SPEC_V1 1
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
// v4 knobs
#ifndef VM_XZ
#define VM_XZ 0   // x registers: tokens >= cnt are zeros (no load), phase-A x through the nc path
#endif
#ifndef VM_FPF
#define VM_FPF 0  // FINPF: the CTA's first finalize item's positions / route weights load before the release sync
#endif
#ifndef VM_WSBL
#define VM_WSBL 0  // 1 = the CTA's last WSBLK phase-B unit epilogues run on compute warps 0..WSBLK-1 (not the helper)
#endif
#ifndef VM_WSBLK
#define VM_WSBLK 1
#endif
#ifndef VM_S6
#define VM_S6 0  // unit scales as the SC6R8 6-bit plane (35840-B units)
#endif
#ifndef VM_SCV
#define VM_SCV 0  // scales: the unit's KPW/4 uint2 words per lane as explicit ld.shared.v2 (no split 16-bit LDS, no conflicts)
#endif
#ifndef VM_X0
#define VM_X0 0   // each compute warp derives its first phase-A job's tokens from topk_ids (M <= 8) and loads x before routing
#endif
#ifndef VM_FSLP
#define VM_FSLP 1  // nanosleep in the finalize doneB polls (0 = spin)
#endif
#ifndef VM_XS1
#define VM_XS1 0  // M == 1 phase-A job switches keep xr (same token row)
#endif
#ifndef VM_RR
#define VM_RR 0  // mW2: red.release helper releases (non-IL)
#endif
#ifndef VM_DEF
#define VM_DEF 0
#endif
#ifndef VM_TG
#define VM_TG 0  // A->B hand-off through sentinel-poisoned inter (no doneA release / acquire)
#endif
#ifndef VM_IL
#define VM_IL 0  // job-interleaved unit order: CTA c takes units c, c + G, ... of the job-major A list, then of the B list
#endif
#ifndef VM_ARV
#define VM_ARV 0  // per-unit barrier = arrive (others) + sync (issuer); ids 1 + q % NS; 2 = issuer rotates
#endif
#ifndef VM_XST
#define VM_XST 0  // FIXED_M == 1 phase-B x staged in smem by a dedicated warp (bulk copy per job)
#endif
#ifndef VM_XSTN
#define VM_XSTN 0  // null: XST scaffolding only (stage warp idles, phase B as D5c)
#endif
#ifndef VM_XSP
#define VM_XSP 128  // stage warp poll sleep (ns)
#endif
#ifndef VM_GB
#define VM_GB 0  // tail: no per-job doneB flags; one grid barrier (counter by launch generation, last arriver bumps the
                 // generation), then the column finalize; ss double-buffered by generation; doneA zeroed after the barrier
                 // (no exit counter / last-CTA zeroing). Persistent scratch vm_ctr: gen | bc[2] | ss[2][256] (no outputs)
#endif
namespace vm {
// nonzero iff some bf16 half of w is 0xFFFF (exact: a borrow into the high half needs a low half == 0xFFFF)
__device__ __forceinline__ uint32_t tgbad(uint32_t w) { return (~w - 0x00010001u) & w & 0x80008000u; }
__device__ __forceinline__ uint32_t tgbad4(uint4 v) { return tgbad(v.x) | tgbad(v.y) | tgbad(v.z) | tgbad(v.w); }
constexpr int NW = VM_NW, NT = NW * 32, KPW = 64 / NW, CPT = 4096 / NT, NTL = NT + (VM_HW ? 32 : 0), NRB = VM_HW ? 4 : 2;
constexpr int JT = VM_T16 ? 16 : 8, RW = VM_T16 ? 8 : 4, X1P = 64 * KPW + 8;  // job tokens, partial floats per lane, x1 row pitch
constexpr int NS = VM_NS;
constexpr int UC = 32768, USC = VM_S6 ? 3072 : 4096, UB = UC + USC;  // one unit: 16 rows x 4096 K codes (64 kgroups x 32 lanes x 16 B) + scales
constexpr int RBA = 512, RBB = 256;                   // 16-row blocks per expert: W13 (gate/up interleaved by 8), W2
constexpr int MAXR = 256, MAXJ = 64;                  // routes (M <= 32), jobs (<= 32 experts + 256 / 8)
constexpr int FL_A = 0, FL_B = 64, FL_X = 128, FL_SS = 160;  // flag offsets: doneA[j], doneB[j], exit counter, ss[row] (fp32 bits)
constexpr int NFL = FL_SS + MAXR;
constexpr int NTL1 = NTL + (VM_XST ? 32 : 0);   // vm<1> block: + the x-stage warp
constexpr int XSB = VM_XST ? 8 * 8192 : 0;      // vm<1> extra dynamic smem: one 8 KB inter row per job (M == 1: <= 8 jobs)
static_assert(!VM_WSBL || VM_WSBLK <= NRB, "WSBLK <= NRB");

struct P {
  const unsigned char* wA; const unsigned char* wB; const float* gsA; const float* gsB; const __nv_bfloat16* pnw;
  const __nv_bfloat16* x; const int* ids; const float* tw;
  __nv_bfloat16* inter; float* y; __nv_bfloat16* out; int* flags; unsigned long long* dbg; int* ctr;
  int M, ls, nl; float eps; int zero;
};
struct Sm {
  uint64_t full[NS], rf[4], re[4];
  alignas(16) float red[NRB][NW][32][RW];  // (16-B aligned for any NS: float4 partials)
  int wc[NW][32];
  int off[33], jf[33];
  int jE[MAXJ], jS[MAXJ], jC[MAXJ];
  short ent[MAXR], pos[MAXR];
  float fr[NW][8];
  int rdy[MAXJ];
  int nJ, last, pre;
  unsigned ec[NS];
#if VM_XST
  uint64_t xb[8];  // per-job stage barrier (one bulk copy each, parity 0 only)
#endif
  int gen;  // GB: this launch's generation (read at entry; bumped only by the barrier's last arriver)  // WSER: per-slot release counters (monotone)
};
extern __shared__ __align__(128) unsigned char vsm[];

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ uint4 ldcg4(const void* p) {
  uint4 r; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ float4 ldcgf4(const float* p) {
  float4 r; asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t par) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" :: "r"(su32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void issue(unsigned char* dst, const unsigned char* src, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(UB) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(su32(dst)), "l"(src), "r"(UB), "r"(su32(bar)), "l"(0x12F0000000000000ull) : "memory");
}
__device__ __forceinline__ void stk_bf16(void* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void stk_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void relfence() {
  __threadfence();
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define VDBG(k) do { if (VM_DBG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtime(); } while (0)

__device__ __forceinline__ uint32_t hm2(uint32_t x, __nv_bfloat162 b) {
  __nv_bfloat162 r = __hmul2_rn(*reinterpret_cast<__nv_bfloat162*>(&x), b); return *reinterpret_cast<uint32_t*>(&r);
}
// same code bit layout and normalized scale bytes as the sm_rk2 kernels (d8 layout, NSCALE): 7 INT + 2 IMAD per 8 codes
__device__ __forceinline__ void dq(uint32_t w, __nv_bfloat162 lo, __nv_bfloat162 hi, uint32_t* a) {
  const uint32_t Pm = 0x81C081C0u;
  a[0] = hm2(w & Pm, lo);
  a[1] = hm2(__funnelshift_l(w, w, 10) & Pm, hi);
  a[2] = hm2(__funnelshift_l(w, w, 13) & Pm, lo);
  a[3] = hm2(((w & 0x001B001Bu) * 0x1084u) & Pm, hi);
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// one unit's MMAs for this warp: 16 rows x its 512-K slice x (1 or 2) n8 tiles; o[0..3] tile 0, o[4..7] tile 1
template <bool TWO>
__device__ __forceinline__ void unit_mma(const unsigned char* wsl, int warp, int lane, const uint4 (&xr)[2 * KPW],
                                         const __nv_bfloat16* x1r, float* o) {
#if VM_S6
  static_assert(KPW == 8, "S6 vm units: one warp = one 2-stage S6 chunk");
  uint2 s6w; uint32_t s6z;  // S6: chunk `warp` = stages 2w, 2w+1: (W0, W1) at +0, W2 at +256 (mode 6)
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(s6w.x), "=r"(s6w.y) : "r"(su32(wsl + UC + warp * 384 + lane * 8)) : "memory");
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(s6z) : "r"(su32(wsl + UC + warp * 384 + 256 + lane * 4)) : "memory");
  const uint32_t s6n = ((s6w.x << 4) & 0x00F000F0u) | ((s6w.y << 8) & 0xFF0FFF0Fu);
  const uint32_t s6t = (s6n & 0x0C000C00u) | ((s6z << 12) & 0xF3FFF3FFu);
#elif VM_SCV
  uint2 scv[(KPW + 3) / 4];
#pragma unroll
  for (int i = 0; i < (KPW + 3) / 4; ++i)
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(scv[i].x), "=r"(scv[i].y)
                 : "r"(su32(wsl + UC + ((((warp * KPW) >> 2) + i) * 32 + lane) * 8)) : "memory");
#endif
  float acc[4][4], ac1[2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) ac1[i][0] = ac1[i][1] = ac1[i][2] = ac1[i][3] = 0.f;
#pragma unroll
  for (int k = 0; k < KPW; ++k) {
    const int G = warp * KPW + k;  // kgroup (64 K) of the unit
    const uint4 w = *reinterpret_cast<const uint4*>(wsl + (G * 32 + lane) * 16);
#if VM_S6
    // exact SC6R8 decode (= _s6_dec / _s6_pack decE, decO): even stage kgroup u from W0 (u < 2) / W1; odd stage from W2, n6, t3
    uint32_t sg;
    if ((k >> 2) == 0) {
      const uint32_t ww = (k & 3) < 2 ? s6w.x : s6w.y;
      sg = (k & 1) ? (((ww & 0xFC00FC00u) >> 6) + 0x7C007C00u) : ((ww & 0x03F003F0u) | 0x7C007C00u);
    } else if ((k & 3) < 2) {
      sg = (k & 1) ? (((s6z & 0xFC00FC00u) >> 6) + 0x7C007C00u) : ((s6z & 0x03F003F0u) | 0x7C007C00u);
    } else {
      sg = (k & 1) ? (((s6t & 0xFC00FC00u) >> 6) + 0x7C007C00u) : ((s6n & 0x03F003F0u) | 0x7C007C00u);
    }
#else
#if VM_SCV
    const uint2 sc = scv[k >> 2];
#else
    const uint2 sc = *reinterpret_cast<const uint2*>(wsl + UC + ((G >> 2) * 32 + lane) * 8);
#endif
    uint32_t sw = ((k & 3) < 2) ? sc.x : sc.y;
    sw >>= 16 * (k & 1);
    const uint32_t sg = __byte_perm(sw, 0, 0x4140) * 16u + 0x76007600u;
#endif
    const __nv_bfloat162 S2 = *reinterpret_cast<const __nv_bfloat162*>(&sg);
    const __nv_bfloat162 lo = __low2bfloat162(S2), hi = __high2bfloat162(S2);
    uint32_t a[4][4];
    dq(w.x, lo, hi, a[0]); dq(w.y, lo, hi, a[1]); dq(w.z, lo, hi, a[2]); dq(w.w, lo, hi, a[3]);
    mma(acc[0], a[0], xr[2 * k].x, xr[2 * k].y);
    mma(acc[1], a[1], xr[2 * k].z, xr[2 * k].w);
    mma(acc[2], a[2], xr[2 * k + 1].x, xr[2 * k + 1].y);
    mma(acc[3], a[3], xr[2 * k + 1].z, xr[2 * k + 1].w);
    if constexpr (TWO) {
      const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + k * 64), c1 = *reinterpret_cast<const uint4*>(x1r + k * 64 + 8);
      mma(ac1[0], a[0], c0.x, c0.y);
      mma(ac1[1], a[1], c0.z, c0.w);
      mma(ac1[0], a[2], c1.x, c1.y);
      mma(ac1[1], a[3], c1.z, c1.w);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] = acc[0][i] + acc[1][i] + acc[2][i] + acc[3][i];
#pragma unroll
  for (int i = 0; i < 4; ++i) o[4 + i] = ac1[0][i] + ac1[1][i];
}
// one unit's epilogue (one warp): sum the 8 warp partials, then SwiGLU -> inter (phase A) or (1 + w)-scaled y (phase B).
// rel != nullptr: arrive on it once the partials are read (the buffer is free again)
__device__ __forceinline__ void stk_inter(void* a, __nv_bfloat16 v) {
#if   VM_TG && VM_TGST == 2
  asm volatile("st.relaxed.gpu.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
#else
  stk_bf16(a, v);
#endif
}
template<int FIXED_M>
__device__ __forceinline__ void epi_unit(const P& p, const Sm& S, int bb, bool PB, int j, int rb, int lane, uint64_t* rel,
                                         bool pre = false, float pgs = 0.f, float pw0 = 0.f, float pw8 = 0.f) {
  const int g = lane >> 2, qd = lane & 3;
  const int cnt = FIXED_M == 1 ? 1 : S.jC[j], js = S.jS[j], e = p.ls + S.jE[j];
  const int ntl = cnt > 8 ? 2 : 1;
  float4 sm[RW / 4];
#pragma unroll
  for (int t = 0; t < RW / 4; ++t) {
    sm[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t < ntl) {
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 v = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][4 * t]);
        sm[t].x += v.x; sm[t].y += v.y; sm[t].z += v.z; sm[t].w += v.w;
      }
    }
  }
  if (rel != nullptr) {
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(rel)) : "memory");
  }
  if (!PB) {
    const float gsc = __ldg(p.gsA + e) * 128.0f;
#pragma unroll
    for (int t = 0; t < RW / 4; ++t)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 8 * t + 2 * qd + h;
        if (tk < cnt) {
          const float gt = (h ? sm[t].y : sm[t].x) * gsc, up = (h ? sm[t].w : sm[t].z) * gsc;
          stk_inter(p.inter + (size_t)(js + tk) * 4096 + rb * 8 + g, __float2bfloat16_rn(__fdividef(gt, 1.f + __expf(-gt)) * up));  // EPX port
        }
      }
  } else {
    const int n0 = rb * 16 + g;
    const float gsc = (pre ? pgs : __ldg(p.gsB + e)) * 128.0f;
    const float w0 = pre ? pw0 : 1.f + __bfloat162float(p.pnw[n0]), w8 = pre ? pw8 : 1.f + __bfloat162float(p.pnw[n0 + 8]);
#pragma unroll
    for (int t = 0; t < RW / 4; ++t)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 8 * t + 2 * qd + h;
        if (tk < cnt) {
          stk_f32(p.y + (size_t)(js + tk) * 4096 + n0, (h ? sm[t].y : sm[t].x) * gsc * w0);
          stk_f32(p.y + (size_t)(js + tk) * 4096 + n0 + 8, (h ? sm[t].w : sm[t].z) * gsc * w8);
        }
        {
          const float a0 = (h ? sm[t].y : sm[t].x) * gsc * w0, a1 = (h ? sm[t].w : sm[t].z) * gsc * w8;
          float sq = a0 * a0 + a1 * a1;
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
#if VM_GB
          if (g == 0 && tk < cnt) atomicAdd(reinterpret_cast<float*>(p.ctr + 4 + (S.gen & 1) * MAXR) + js + tk, sq);
#else
          if (g == 0 && tk < cnt) atomicAdd(reinterpret_cast<float*>(p.flags + FL_SS) + js + tk, sq);
#endif
        }
      }
  }
}

template<int FIXED_M>
__global__ void __launch_bounds__(FIXED_M == 1 ? NTL1 : NTL, 1) vm_kernel(P p) {
  constexpr bool XSTON = VM_XST && VM_XSTN == 0 && FIXED_M == 1;  // phase-B x from the smem stage
  constexpr bool XSTW = VM_XST && VM_XSTN != 1 && FIXED_M == 1;   // the stage warp copies (XSTN 2: copies only, B as D5c)
  if constexpr (FIXED_M > 0) p.M = FIXED_M;
  Sm& S = *reinterpret_cast<Sm*>(vsm);
  unsigned char* ring = vsm + ((sizeof(Sm) + 127) / 128) * 128;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = FIXED_M > 0 ? 132 : (int)gridDim.x, c = blockIdx.x;
  VDBG(0);
  if (warp == NW) {  // FAST1: M <= 8 -> every touched local expert is exactly one job, in expert order, so the
    // CTA's first phase-A units follow from the touched-expert mask alone; issue them before routing
    const int E8 = p.M * 8;
    const int ev0 = lane < E8 ? __ldg(p.ids + lane) : -1, ev1 = lane + 32 < E8 ? __ldg(p.ids + lane + 32) : -1;
    if (lane == 0) {
      for (int k = 0; k < NS; ++k) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.full + k)));
      if constexpr (FIXED_M == 1 && VM_V8T) {  // V8T: per-slot empty barriers (one arrival per compute warp), after the x-stage area
        for (int k = 0; k < NS; ++k) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(reinterpret_cast<uint64_t*>(ring + NS * UB + XSB) + k)), "n"(NW));
      }
      for (int k = 0; k < 4; ++k) {
        if constexpr (FIXED_M == 1 && VM_V8T) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(S.rf + k)), "n"(NW));
        else
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.rf + k)));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.re + k)));
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    uint32_t m = 0;
    { const int e = ev0 - p.ls; if (lane < E8 && e >= 0 && e < p.nl) m |= 1u << e; }
    { const int e = ev1 - p.ls; if (lane + 32 < E8 && e >= 0 && e < p.nl) m |= 1u << e; }
    m = __reduce_or_sync(0xffffffffu, m);
    if (lane == 0) {
      // D1 first slots are job zero: c + 2*132 <= 395 < RBA.
      // An arbitrary observed route is not enough: m must include all eight routes
      // so that __ffs(m)-1 is the smallest LOCAL expert, including duplicates.
      int n;
#if SPEC_D1
      if constexpr (FIXED_M == 1 && VM_IL && NS <= 3) {
        static_assert(RBA > 2 * 132 + 131, "D1 prefill: the first NS IL slots of every CTA must belong to job 0");
        n = m ? min(VM_F1, NS) : 0;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (m) {
#pragma unroll
          for (int i = 0; i < min(VM_F1, NS); ++i) {
            const int e = __ffs(m) - 1, v = c + i * G;
            issue(ring + i * UB,
                  p.wA + (size_t)(unsigned)(p.ls + e) * (RBA * UB) + (size_t)(unsigned)v * UB,
                  S.full + i);
          }
        }
      } else
#endif
      {
        const int NA1 = __popc(m) * RBA;
        const int v0 = (int)((long long)NA1 * c / G), v1 = (int)((long long)NA1 * (c + 1) / G);
        n = p.M <= JT ? min(VM_F1, min(NS, VM_IL ? (c < NA1 ? (NA1 - 1 - c) / G + 1 : 0) : v1 - v0)) : 0;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        for (int i = 0; i < n; ++i) {
          const int v = VM_IL ? c + i * G : v0 + i, e = (int)__fns(m, 0, (v >> 9) + 1);
          issue(ring + i * UB, p.wA + ((size_t)(p.ls + e) * RBA + (v & 511)) * (size_t)UB, S.full + i);
        }
      }
      S.pre = n > 0 ? n : 0;
    }
    if constexpr (FIXED_M == 1) {
      // The helper already has the expert mask. Compact to one row per expert
      // while the compute warps fetch x; duplicate routes keep separate weights.
      const int row = __popc(m & ((1u << lane) - 1u));
      S.off[lane] = row; S.jf[lane] = row;
      if (m & (1u << lane)) {
        S.jE[row] = lane; S.jS[row] = row; S.jC[row] = 1; S.ent[row] = 0;
      }
      if (lane == 0) { const int n = __popc(m); S.nJ = n; S.off[32] = n; S.jf[32] = n; }
      if (lane < 8) {
        const int e = ev0 - p.ls;
        S.pos[lane] = e >= 0 && e < p.nl ? __popc(m & ((1u << e) - 1u)) : -1;
      }
    }
  }
#if VM_XST
  if (FIXED_M == 1 && warp == NW + 1) {
    if (lane == 0) {
      for (int k = 0; k < 8; ++k) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.xb + k)));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
  }
#endif
  if (false) {
    for (int k = 0; k < NS; ++k) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.full + k)));
    for (int k = 0; k < 4; ++k) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.rf + k)));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.re + k)));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  uint4 xr[2 * KPW];
  int x0j = -1;
#if VM_X0
  int x0e0 = -1, x0e1 = -1;  // ids[lane], ids[lane + 32] (reused by routing: warps 0 / 1 hold routes 0..63)
  if constexpr (FIXED_M == 1) {
    if (warp < NW) {
      if (lane < 4) {
        const uint4* xs = reinterpret_cast<const uint4*>(p.x + warp * (64 * KPW) + 16 * lane);
#pragma unroll
        for (int k = 0; k < KPW; ++k) { xr[2 * k] = __ldg(xs + k * 8); xr[2 * k + 1] = __ldg(xs + k * 8 + 1); }
      } else {
#pragma unroll
        for (int k = 0; k < 2 * KPW; ++k) xr[k] = make_uint4(0u, 0u, 0u, 0u);
      }
      x0j = 0;
    }
  } else if (warp < NW && p.M <= JT) {  // generic multi-token routing
    const int E8 = p.M * 8, gq = lane >> 2, tq = lane & 3;
    const int e0v = lane < E8 ? __ldcg(p.ids + lane) - p.ls : -1, e1v = lane + 32 < E8 ? __ldcg(p.ids + lane + 32) - p.ls : -1;
    x0e0 = e0v; x0e1 = e1v;
    const bool l0 = e0v >= 0 && e0v < p.nl, l1 = e1v >= 0 && e1v < p.nl;
    const uint32_t m = __reduce_or_sync(0xffffffffu, (l0 ? 1u << e0v : 0u) | (l1 ? 1u << e1v : 0u));
    const int NA1 = __popc(m) * RBA;
    const int v0 = (int)((long long)NA1 * c / G), v1 = (int)((long long)NA1 * (c + 1) / G);
    if (VM_IL ? c < NA1 : v1 > v0) {
      const int jx = VM_IL ? 0 : v0 >> 9, ex = (int)__fns(m, 0, jx + 1);
      const uint32_t bm0 = __ballot_sync(0xffffffffu, l0 && e0v == ex), bm1 = __ballot_sync(0xffffffffu, l1 && e1v == ex);
      const int c0 = __popc(bm0), cnt = FIXED_M == 1 ? 1 : c0 + __popc(bm1);
      if (gq < cnt) {
        const int r = gq < c0 ? (int)__fns(bm0, 0, gq + 1) : 32 + (int)__fns(bm1, 0, gq - c0 + 1);
        const uint4* xs = reinterpret_cast<const uint4*>(p.x + (size_t)(r >> 3) * 4096 + warp * (64 * KPW) + 16 * tq);
#pragma unroll
        for (int k = 0; k < KPW; ++k) { xr[2 * k] = __ldg(xs + k * 8); xr[2 * k + 1] = __ldg(xs + k * 8 + 1); }
      } else {
#pragma unroll
        for (int k = 0; k < 2 * KPW; ++k) xr[k] = make_uint4(0u, 0u, 0u, 0u);
      }
      x0j = jx;
    }
  }
#endif
  // ---- routing (identical in every CTA): route r = t * 8 + s, warp r >> 5 counts its 32 routes per expert
  const int E = p.M * 8;
  constexpr int ROUTE_WARPS = FIXED_M > 0 ? (FIXED_M * 8 + 31) / 32 : NW;
  int er = -1, rkw = 0;
  unsigned peers = 0;
  if constexpr (FIXED_M != 1) {
  if (warp < ROUTE_WARPS) {
    const int r = tid;
#if VM_X0
    if (r < E) {
      const int e = (p.M <= JT && warp < 2) ? (warp == 0 ? x0e0 : x0e1) : __ldcg(p.ids + r) - p.ls;
      er = (e >= 0 && e < p.nl) ? e : -1;
    }
#else
    if (r < E) { const int e = __ldcg(p.ids + r) - p.ls; er = (e >= 0 && e < p.nl) ? e : -1; }
#endif
    peers = __match_any_sync(0xffffffffu, er);
    rkw = __popc(peers & ((1u << lane) - 1u));
    S.wc[warp][lane] = 0;
    __syncwarp();
    if (er >= 0 && rkw == 0) S.wc[warp][er] = __popc(peers);
  }
  for (int li = c * NT + tid; li < p.M * 64; li += G * NT)  // x rows into L2 (128 B lines), read by every job's first unit
    asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  __syncthreads();
  if (warp == 0) {
    int wv[ROUTE_WARPS], cn = 0;
#pragma unroll
    for (int w = 0; w < ROUTE_WARPS; ++w) { wv[w] = S.wc[w][lane]; cn += wv[w]; }
    if constexpr (FIXED_M == 1) cn = cn > 0 ? 1 : 0;
    const int nj = (cn + JT - 1) / JT;
    int ic = cn, ij = nj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, ic, d), b = __shfl_up_sync(0xffffffffu, ij, d);
      if (lane >= d) { ic += a; ij += b; }
    }
    const int o = ic - cn, jb = ij - nj;
    S.off[lane] = o; S.jf[lane] = jb;
    int ob = o;
#pragma unroll
    for (int w = 0; w < ROUTE_WARPS; ++w) { S.wc[w][lane] = ob; ob += wv[w]; }  // per-warp row base
    for (int q = 0; q < nj; ++q) { S.jE[jb + q] = lane; S.jS[jb + q] = o + JT * q; S.jC[jb + q] = min(JT, cn - JT * q); }
    if (lane == 31) { S.nJ = ij; S.off[32] = ic; S.jf[32] = ij; }
  }
  }
  __syncthreads();
  const int nJ = S.nJ;
  const int NA = nJ * RBA, NB = nJ * RBB;
  const int a0 = (int)((long long)NA * c / G), a1 = (int)((long long)NA * (c + 1) / G);
  const int b0 = (int)((long long)NB * c / G), b1 = (int)((long long)NB * (c + 1) / G);
#if VM_IL
  // every CTA works through every job in job order: job j's A units finish ~(j+1)/nJ into phase A, so the CTA's first B
  // units (job 0) never wait; job j's B units come after all earlier jobs' B units
  const int nA = c < NA ? (NA - 1 - c) / G + 1 : 0, NBC = c < NB ? (NB - 1 - c) / G + 1 : 0, nTot = nA + NBC;
  auto cle = [&](int x) -> int { return x > c ? (x - c - 1) / G + 1 : 0; };  // this CTA's units with list index < x
#define VA(q) (c + (q) * G)
#define VB(q) (c + ((q) - nA) * G)
#else
  const int nA = a1 - a0, NBC = b1 - b0, nTot = nA + NBC;
#define VA(q) (a0 + (q))
#define VB(q) (b0 + (q) - nA)
#endif
  auto src_of = [&](int q) -> const unsigned char* {
    if (q < nA) { const int v = VA(q), j = v >> 9; return p.wA + ((size_t)(p.ls + S.jE[j]) * RBA + (v & 511)) * (size_t)UB; }
    const int v = VB(q), j = v >> 8; return p.wB + ((size_t)(p.ls + S.jE[j]) * RBB + (v & 255)) * (size_t)UB;
  };
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) S.ec[k] = 0u;
    // TG never reads shared doneA readiness. M=1 has at most eight jobs; D stays runtime.
    for (int k = 0; k < ((SPEC_VI && FIXED_M == 8 && VM_TG) ? 0 : ((SPEC_T1 && FIXED_M == 1) ? 8 : MAXJ)); ++k) S.rdy[k] = 0;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (!VM_DEF) for (int q = VM_F1 ? S.pre : 0; q < NS && q < nTot; ++q) issue(ring + q * UB, src_of(q), S.full + q);
  }
  if constexpr (FIXED_M != 1) {
  if (warp < ROUTE_WARPS && er >= 0) {  // compact rows: expert order, route order within an expert (deterministic)
    const int row = S.wc[warp][er] + (FIXED_M == 1 ? 0 : rkw);
    S.pos[tid] = (short)row;
    if constexpr (SPEC_VF && FIXED_M == 8) {
      // M=8 has at most 64 compact rows: ent[0..63] remains the x gather map.
      // ent[64..127] is otherwise unused and survives through the B phase.
      // Use the full split-job formula; counts and expert distribution stay runtime.
      S.ent[64 + tid] = (short)(S.jf[er] + (row - S.off[er]) / JT);
    }
    if (FIXED_M != 1 || rkw == 0) S.ent[row] = (short)tid;
  } else if (warp < ROUTE_WARPS && tid < E) {
    S.pos[tid] = -1;
  }
  __syncthreads();
  }
  VDBG(1);
  const int g = lane >> 2, qd = lane & 3;
  if (warp == NW) {  // ---- helper warp: unit epilogues in order, phase releases
#if VM_GB
    {  // launch generation (only the helper's B epilogues use it before the end; its load latency hides behind phase A)
      int gq = 0;
      if (lane == 0) gq = __ldcg(p.ctr);
      gq = __shfl_sync(0xffffffffu, gq, 0);
      if (lane == 0) S.gen = gq;
      __syncwarp();
    }
#endif
    const int Nh = nTot - (VM_WSBL ? min(VM_WSBLK, NBC) : 0);  // WSBL: the last units' epilogues run on compute warps
#pragma unroll 1
    for (int q = 0; q < Nh; ++q) {
      const bool PB = q >= nA;
      const int v = PB ? VB(q) : VA(q);
      const int j = PB ? (v >> 8) : (v >> 9), rb = PB ? (v & 255) : (v & 511);
      const int bb = q % NRB;
      mbar_wait(S.rf + bb, (uint32_t)((q / NRB) & 1));
      epi_unit<FIXED_M>(p, S, bb, PB, j, rb, lane, S.re + bb);
      if (!PB) {
#if VM_IL
        // With IL, the first unit after this CTA's last A unit is already
        // beyond nJ*RBA, so it must have a different job index as well.
        if (!(VM_TG && !VM_TGR) && ((SPEC_D1 && FIXED_M == 1 ? false : q == nA - 1) || (VA(q + 1) >> 9) != j)) {  // this CTA's last A unit of job j: release the job's units
          relfence();
          __syncwarp();
          // This is an existing job: (j+1)*RBA <= NA and > c.
          // Preserve the fence, warp sync, atomic and the lower-end clamp.
          if (lane == 0) atomicAdd(p.flags + FL_A + j,
              (SPEC_D1 && FIXED_M == 1 ? ((j + 1) * RBA - c - 1) / G + 1
                                      : cle(min(NA, (j + 1) * RBA))) - cle(j * RBA));
        }
        if (false) {
#else
        if (!(VM_TG && !VM_TGR) && q == nA - 1) {  // this CTA's phase-A epilogues are all stored (this warp wrote every one of them)
#endif
          if (VM_DBG && lane == 0 && p.dbg) p.dbg[blockIdx.x * 8 + 6] = gtime();  // helper: A epilogues done (before the fence)
#if VM_RR
          __syncwarp();
          if (lane == 0) {
            const int jl = (a1 - 1) >> 9;
            for (int jj = a0 >> 9; jj <= jl; ++jj)
              asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p.flags + FL_A + jj), "r"(min(a1, (jj + 1) * RBA) - max(a0, jj * RBA)) : "memory");
#else
          relfence();
          __syncwarp();
          if (lane == 0) {
            const int jl = (a1 - 1) >> 9;
            for (int jj = a0 >> 9; jj <= jl; ++jj) atomicAdd(p.flags + FL_A + jj, min(a1, (jj + 1) * RBA) - max(a0, jj * RBA));
#endif
            if (VM_DBG && p.dbg) p.dbg[blockIdx.x * 8 + 2] = gtime();  // A released
          }
        }
      }
    }
#if VM_WSBL || VM_GB
    if (!VM_GB) __threadfence();  // (B released by thread 0 after the CTA-wide sync below, with the compute warps' last epilogues)
    if (false) {
#else
    __syncwarp();
    if (lane == 0 && NBC > 0) {
      if (!VM_RR || VM_IL) relfence();
#endif
#if VM_IL
      for (int jj = 0; jj < nJ; ++jj) { const int n = cle(min(NB, (jj + 1) * RBB)) - cle(jj * RBB); if (n > 0) atomicAdd(p.flags + FL_B + jj, n); }
#else
      const int jl = (b1 - 1) >> 8;
#if VM_RR && !VM_WSBL && !VM_GB
      for (int jj = b0 >> 8; jj <= jl; ++jj)
        asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p.flags + FL_B + jj), "r"(min(b1, (jj + 1) * RBB) - max(b0, jj * RBB)) : "memory");
#else
      for (int jj = b0 >> 8; jj <= jl; ++jj) atomicAdd(p.flags + FL_B + jj, min(b1, (jj + 1) * RBB) - max(b0, jj * RBB));
#endif
#endif
    }
#if VM_XST
  } else if (FIXED_M == 1 && warp == NW + 1) {  // ---- x-stage warp: job j's inter row -> smem once doneA[j] is complete
    if (XSTW && lane == 0) {
      unsigned char* xsm = ring + NS * UB;
#pragma unroll 1
      for (int jj = 0; jj < nJ; ++jj) {
        const int* f = p.flags + FL_A + jj;
        for (;;) { int v_; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v_) : "l"(f) : "memory"); if (v_ >= RBA) break; __nanosleep(VM_XSP); }
        (void)ld_acq(f);  // acquire (observes the complete count): orders the copy after every CTA's inter stores of job jj
        asm volatile("fence.proxy.async.global;" ::: "memory");  // generic-proxy data -> this thread's async-proxy read
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(S.xb + jj)), "r"(8192) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(su32(xsm + jj * 8192)), "l"(p.inter + (size_t)S.jS[jj] * 4096), "r"(8192), "r"(su32(S.xb + jj)) : "memory");
      }
    }
    __syncwarp();
#endif
  } else {
  // ---- phases A and B over one unit sequence q (B's units prefill the ring during A's tail)
  int curj = x0j, curph = x0j >= 0 ? 0 : -1;  // X0: the first job's x is already in xr
  auto loadx = [&](bool pb, int jx, uint4 (&dst)[2 * KPW]) {  // tokens >= cnt are zeros
    const int cnt = FIXED_M == 1 ? 1 : S.jC[jx];
    if (g < cnt) {
      const int rr = S.jS[jx] + g;
      const __nv_bfloat16* row = pb ? p.inter + (size_t)rr * 4096 : p.x + (size_t)(S.ent[rr] >> 3) * 4096;
      const uint4* xs = reinterpret_cast<const uint4*>(row + warp * (64 * KPW) + 16 * qd);
      if (pb) {
#pragma unroll
        for (int k = 0; k < KPW; ++k) { dst[2 * k] = ldcg4(xs + k * 8); dst[2 * k + 1] = ldcg4(xs + k * 8 + 1); }
      } else {
#pragma unroll
        for (int k = 0; k < KPW; ++k) { dst[2 * k] = __ldg(xs + k * 8); dst[2 * k + 1] = __ldg(xs + k * 8 + 1); }
      }
    } else {
#pragma unroll
      for (int k = 0; k < 2 * KPW; ++k) dst[k] = make_uint4(0u, 0u, 0u, 0u);
    }
  };
  (void)loadx;
#if VM_WSBL
  float lgs = 0.f, lw0 = 0.f, lw8 = 0.f;
  const int qwl = nTot - min(VM_WSBLK, NBC);  // first unit whose epilogue stays on a compute warp
#endif
  const unsigned char* wsl = nullptr;
  auto body = [&](auto pbc, const int q) {  // one unit; phase compile-time
    constexpr bool PB = decltype(pbc)::value;
    const int v = PB ? VB(q) : VA(q);
    const int j = PB ? (v >> 8) : (v >> 9), rb = PB ? (v & 255) : (v & 511);
    if (j != curj || (int)PB != curph) {
      if (!VM_HW && PB && curph == 0) {  // first B unit: release this CTA's phase-A units (all A epilogues are done: barrier)
        __syncthreads();
        if (tid == 0) {
          __threadfence();
          const int jl = (a1 - 1) >> 9;
          for (int jj = a0 >> 9; jj <= jl && nA > 0; ++jj)
            atomicAdd(p.flags + FL_A + jj, min(a1, (jj + 1) * RBA) - max(a0, jj * RBA));
        }
        VDBG(2);
      }
      const int prevph = curph, prevj = curj;
      curj = j; curph = PB;
      if (VM_XS1 && !PB && p.M == 1 && prevph == 0 && (FIXED_M == 1 || S.jC[j] == S.jC[prevj])) {
        // M == 1: a job's phase-A x rows are all token 0's row, so a job with the same row count has the same xr: no reload
      } else
      {
      if (PB && !VM_TG && !(XSTON && j < 8)) {  // a job without a stage slot (never at M == 1) keeps the global hand-off
        if (lane == 0) {
          int r_;
          asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(r_) : "r"(su32(&S.rdy[j])) : "memory");
          if (!r_) {
            while (ld_acq(p.flags + FL_A + j) < RBA) { if (VM_SLP) __nanosleep(64); }
            asm volatile("st.release.cta.shared::cta.b32 [%0], %1;" :: "r"(su32(&S.rdy[j])), "r"(1) : "memory");
          }
        }
        if (false)
        if (lane == 0) { while (ld_acq(p.flags + FL_A + j) < RBA) { if (VM_SLP) __nanosleep(64); } }  // (ld.acquire = LDG + CCTL.IVALL: an L1 flush per poll)
        __syncwarp();
      }
#if VM_XZ
#if VM_TG
      if (PB) {  // the x slice is ready when no half is the sentinel; wait on one word per lane, then reload
        const int cntx = FIXED_M == 1 ? 1 : S.jC[j];
        loadx(true, j, xr);
        if (g < cntx) {
          const uint4* xs0 = reinterpret_cast<const uint4*>(p.inter + (size_t)(S.jS[j] + g) * 4096 + warp * (64 * KPW) + 16 * qd);
          for (;;) {
            uint32_t bm = 0u;
#pragma unroll
            for (int k = 0; k < 2 * KPW; ++k) bm |= (tgbad4(xr[k]) != 0u) ? (1u << k) : 0u;
            if (!bm) break;
            if (VM_TGS) __nanosleep(VM_TGS);
#pragma unroll
            for (int k = 0; k < 2 * KPW; ++k) if ((bm >> k) & 1u) xr[k] = ldcg4(xs0 + (k >> 1) * 8 + (k & 1));
          }
        }
        __syncwarp();
        if (false)
        for (;;) {
          loadx(true, j, xr);
          int bk = -1;
          if (g < cntx) {
#pragma unroll
            for (int k = 0; k < 2 * KPW; ++k) { if (bk < 0 && tgbad4(xr[k]) != 0u) bk = k; }
          }
          if (!__any_sync(0xffffffffu, bk >= 0)) break;
          if (bk >= 0) {
            const uint4* pw = reinterpret_cast<const uint4*>(p.inter + (size_t)(S.jS[j] + g) * 4096 + warp * (64 * KPW) + 16 * qd) + (bk >> 1) * 8 + (bk & 1);
            while (tgbad4(ldcg4(pw)) != 0u) { if (VM_TGS) __nanosleep(VM_TGS); }
          }
          __syncwarp();
        }
      } else
#endif
      loadx(PB, j, xr);
#if VM_DEF
      if (q == 0 && tid == 0) {  // deferred ring fill: after this warp's x loads are in the memory queue
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        for (int k = VM_F1 ? S.pre : 0; k < NS && k < nTot; ++k) issue(ring + k * UB, src_of(k), S.full + k);
      }
#endif
      }
      if (false) {
#endif
      const int cnt = S.jC[j], rr = S.jS[j] + (g < cnt ? g : 0);
      const __nv_bfloat16* row = PB ? p.inter + (size_t)rr * 4096 : p.x + (size_t)(S.ent[rr] >> 3) * 4096;
      const uint4* xs = reinterpret_cast<const uint4*>(row + warp * (64 * KPW) + 16 * qd);
#if VM_XZ
      if (g < cnt) {
        if (PB) {
#pragma unroll
          for (int k = 0; k < KPW; ++k) { xr[2 * k] = ldcg4(xs + k * 8); xr[2 * k + 1] = ldcg4(xs + k * 8 + 1); }
        } else {
#pragma unroll
          for (int k = 0; k < KPW; ++k) { xr[2 * k] = __ldg(xs + k * 8); xr[2 * k + 1] = __ldg(xs + k * 8 + 1); }
        }
      } else {
#pragma unroll
        for (int k = 0; k < 2 * KPW; ++k) xr[k] = make_uint4(0u, 0u, 0u, 0u);
      }
#else
      if (XSTON && PB && j < 8) {  // the stage warp's bulk copy of this job's inter row (all lanes: same token row at M == 1)
        mbar_wait(S.xb + j, 0u);
        const uint32_t xq = su32(ring + NS * UB + j * 8192 + (warp * (64 * KPW) + 16 * qd) * 2);
#pragma unroll
        for (int k = 0; k < 2 * KPW; ++k)  // asm volatile like D5c's ldcg4 (keeps the loads at the switch, not sunk into the MMAs)
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[k].x), "=r"(xr[k].y), "=r"(xr[k].z), "=r"(xr[k].w)
                       : "r"(xq + (uint32_t)(((k >> 1) * 8 + (k & 1)) * 16)) : "memory");
      } else {
#pragma unroll
      for (int k = 0; k < KPW; ++k) { xr[2 * k] = ldcg4(xs + k * 8); xr[2 * k + 1] = ldcg4(xs + k * 8 + 1); }
      }
#endif
      }
    }
#if VM_WSBL
    if (warp < VM_WSBLK && PB && q == nTot - 1 - warp) {  // this warp's own last-unit epilogue: constants now
      const int n0l = rb * 16 + g;
      lgs = __ldg(p.gsB + p.ls + S.jE[j]);
      lw0 = 1.f + __bfloat162float(p.pnw[n0l]); lw8 = 1.f + __bfloat162float(p.pnw[n0l + 8]);
    }
#endif
    const int sl = q % NS;
    mbar_wait(S.full + sl, (uint32_t)((q / NS) & 1));
    wsl = ring + sl * UB;
    float o8[8];
    unit_mma<false>(wsl, warp, lane, xr, nullptr, o8);
    if constexpr (FIXED_M == 1 && VM_V8T) {  // V8T: this warp's reads of slot sl are done -> one release arrival on em[sl]
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(reinterpret_cast<uint64_t*>(ring + NS * UB + XSB) + sl)) : "memory");
    }
    const int bq = q % NRB;
    if (VM_NRBW || q >= NRB) mbar_wait(S.re + bq, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has read this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bq][warp][lane][0]) = make_float4(o8[0], o8[1], o8[2], o8[3]);
#if VM_HW && VM_ARV
    bool v8t_done = false;
    if constexpr (FIXED_M == 1 && VM_V8T) {
#if VM_WSBL
      v8t_done = q < qwl;
#else
      v8t_done = true;
#endif
      if (v8t_done) {
        const int iw = VM_ARV == 2 ? q % NW : VM_ARV >= 3 ? VM_ARV - 2 : 0;
        __syncwarp();  // this warp's partials of unit q are stored
        if (lane == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(S.rf + bq)) : "memory");
        if (warp == iw && lane == 0 && q + NS < nTot) {
          mbar_wait(reinterpret_cast<uint64_t*>(ring + NS * UB + XSB) + sl, (uint32_t)((q / NS) & 1));  // every warp done with slot sl
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          issue(ring + sl * UB, src_of(q + NS), S.full + sl);
        }
      }
    }
    if (!v8t_done) {
      const int iw = VM_ARV == 2 ? q % NW : VM_ARV >= 3 ? VM_ARV - 2 : 0;  // ARV k >= 3 -> issuer warp k - 2  // issuing warp of this unit
      bool sy = warp == iw;
#if VM_WSBL
      sy = sy || (q >= qwl && warp < VM_WSBLK);  // WSBL epilogue warps read every warp's partials of their unit
#endif
      if (sy) asm volatile("barrier.sync %0, %1;" :: "r"(1 + sl), "n"(NT) : "memory");
      else asm volatile("barrier.arrive %0, %1;" :: "r"(1 + sl), "n"(NT) : "memory");
      if (warp == iw && lane == 0) {
        if (q + NS < nTot) {
          if (!VM_NOPF) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          issue(ring + sl * UB, src_of(q + NS), S.full + sl);
        }
#if VM_WSBL
        if (q < qwl)
#endif
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(S.rf + bq)) : "memory");
      }
    }
    if (false) {
#else
    asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");  // slot sl consumed by every compute warp; partials written
    if (tid == VM_IW * 32) {
      if (!VM_WSER && q + NS < nTot) {
        if (!VM_NOPF) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // (slot only read by LDS: WAR ordered by bar.sync)
        issue(ring + sl * UB, src_of(q + NS), S.full + sl);
      }
#if VM_WSBL
      if (q < qwl)
#endif
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(S.rf + bq)) : "memory");
    }
    if (false) {
#endif
      epi_unit<FIXED_M>(p, S, q & 1, PB, j, rb, lane, nullptr);
    }
  };
#pragma unroll 1
  for (int q = 0; q < nA; ++q) body(std::false_type{}, q);
  VDBG(7);  // compute warps: phase-A units done
#pragma unroll 1
  for (int q = nA; q < nTot; ++q) body(std::true_type{}, q);
#if VM_WSBL
  if (warp < VM_WSBLK && warp < NBC) {  // the CTA's last B units: epilogues here, not behind the helper's queue
    const int q = nTot - 1 - warp, v = VB(q);
    epi_unit<FIXED_M>(p, S, q % NRB, true, v >> 8, v & 255, lane, nullptr, true, lgs, lw0, lw8);
  }
#endif
  }  // compute warps
  // ---- release: phase A (if this CTA had no B units) and phase B (HW: done by the helper warp)
  constexpr int FSEG = 4096 / (NT * 4);  // column segments per token (thread = 4 columns)
#if VM_FIN && VM_FPF
  // FINPF: the CTA's first finalize item's routing positions and route weights are inputs: load them now
  const bool hasp = c < p.M * FSEG;
  const int tkp = hasp ? c / FSEG : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = qvp[s] >= 0 ? __ldg(p.tw + tkp * 8 + s) : 0.f;
  }
#endif
  __syncthreads();
#if VM_HW && VM_WSBL && !VM_GB
  if (tid == 0 && NBC > 0) {  // every B epilogue of this CTA (helper + compute warps) is stored and fenced
    relfence();
#if VM_IL
    for (int jj = 0; jj < nJ; ++jj) { const int n = cle(min(NB, (jj + 1) * RBB)) - cle(jj * RBB); if (n > 0) atomicAdd(p.flags + FL_B + jj, n); }
#else
    const int jl = (b1 - 1) >> 8;
    for (int jj = b0 >> 8; jj <= jl; ++jj) atomicAdd(p.flags + FL_B + jj, min(b1, (jj + 1) * RBB) - max(b0, jj * RBB));
#endif
  }
#endif
  VDBG(3);
  // ---- column finalize: item = (token, NT*4 columns), every CTA; ss[row] from the B epilogues' atomics
#if VM_GB
  if (tid == 0) {  // grid barrier: every CTA's B epilogues (helper + compute warps, ordered by the CTA sync above) are stored
    int* bc = p.ctr + 1 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == G - 1) atomicAdd(p.ctr, 1);  // next generation (no CTA of this launch reads p.ctr again)
    while (ld_acq(bc) < G) { if (VM_FSLP) __nanosleep(32); }
  }
  __syncthreads();
  VDBG(4);
  if (c == 0) {  // phase A / B are over everywhere: nobody reads doneA again in this launch; next launch's bc / ss copy
    for (int i = tid; i < 64; i += NTL) p.flags[FL_A + i] = 0;
    const int gn = (S.gen + 1) & 1;
    if (tid == 0) p.ctr[1 + gn] = 0;
    for (int i = tid; i < MAXR; i += NTL) p.ctr[4 + gn * MAXR + i] = 0;
  }
  const float* ssv = reinterpret_cast<const float*>(p.ctr + 4 + (S.gen & 1) * MAXR);
#else
  const float* ssv = reinterpret_cast<const float*>(p.flags + FL_SS);
#endif
  #pragma unroll
  for (int it = c; it < p.M * FSEG; it += G) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + (tid & (NT - 1)) * 4;
    if (!VM_GB && tid < 8) {
      const int r = S.pos[tk * 8 + tid];
      if (r >= 0) {
        int jj;
        if constexpr (SPEC_VF && FIXED_M == 8) {
          jj = S.ent[64 + tk * 8 + tid];
        } else {
          int e = 0;
          while (S.off[e + 1] <= r) ++e;
          jj = S.jf[e] + (r - S.off[e]) / JT;
        }
        while (ld_acq(p.flags + FL_B + jj) < RBB) { if (VM_SLP && VM_FSLP) __nanosleep(32); }
      }
    }
    if (!VM_GB) { __syncthreads(); VDBG(4); }
    int qv[8];
    float wv[8];
#if VM_FPF
    if (it == c) {
#pragma unroll
      for (int s = 0; s < 8; ++s) { qv[s] = qvp[s]; wv[s] = wvp[s]; }
    } else
#endif
    {
#pragma unroll
      for (int s = 0; s < 8; ++s) { qv[s] = S.pos[tk * 8 + s]; wv[s] = qv[s] >= 0 ? __ldg(p.tw + tk * 8 + s) : 0.f; }
    }
    float sv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {  // all loads first
      sv[s] = qv[s] >= 0 ? __ldcg(ssv + qv[s]) : 0.f;
      // At M=1 a valid compact row is 0..7 and col is 0..4095.
      yv[s] = qv[s] >= 0 ? ldcgf4(p.y + (SPEC_D1 && FIXED_M == 1 ? (size_t)(unsigned)(qv[s] * 4096 + col) : (size_t)qv[s] * 4096 + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#if VM_TG && !VM_TGNP && !VM_TGD
    if (tid < NT) {
#pragma unroll
      for (int s = 0; s < 8; ++s)
        if (qv[s] >= 0) *reinterpret_cast<uint2*>(p.inter + (size_t)qv[s] * 4096 + col) = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
    }
#endif
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qv[s] >= 0) {
        const float r = wv[s] * rsqrtf(sv[s] * (1.f / 4096.f) + p.eps);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    if (tid < NT) {
      __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
      uint2 o;
      o.x = *reinterpret_cast<uint32_t*>(&o0);
      o.y = *reinterpret_cast<uint32_t*>(&o1);
      *reinterpret_cast<uint2*>(p.out + (size_t)tk * 4096 + col) = o;
    }
  }
  VDBG(5);
#if VM_GB
  return;
#endif
  // ---- self-cleaning exit: the last CTA out zeroes every flag (all others have passed their last flag read)
  __syncthreads();
  if (tid == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(p.flags + FL_X) : "memory");
    S.last = (old == G - 1);
  }
  __syncthreads();
  if (S.last) {
    for (int i = tid; i < NFL; i += NTL) p.flags[i] = 0;
  }
}
}  // namespace vm

static size_t vm_smem() { return ((sizeof(vm::Sm) + 127) / 128) * 128 + (size_t)vm::NS * vm::UB; }

void vm_run(torch::Tensor wA, torch::Tensor wB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor pnw, torch::Tensor x,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor flags,
            torch::Tensor dbg, torch::Tensor ctr, int64_t ls, int64_t nl, double eps, int64_t grid) {
  vm::P p;
  p.wA = (const unsigned char*)wA.data_ptr(); p.wB = (const unsigned char*)wB.data_ptr();
  p.gsA = gsA.data_ptr<float>(); p.gsB = gsB.data_ptr<float>(); p.pnw = (const __nv_bfloat16*)pnw.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.ids = ids.data_ptr<int>(); p.tw = tw.data_ptr<float>();
  p.inter = (__nv_bfloat16*)inter.data_ptr(); p.y = y.data_ptr<float>(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.flags = flags.data_ptr<int>(); p.dbg = dbg.numel() > 0 ? (unsigned long long*)dbg.data_ptr() : nullptr;
  p.ctr = ctr.data_ptr<int>();
  p.M = (int)x.size(0); p.zero = 0; p.ls = (int)ls; p.nl = (int)nl; p.eps = (float)eps;
  static bool attr = false;
  const size_t sm = vm_smem();
  if (!attr) {
    cudaFuncSetAttribute(vm::vm_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaFuncSetAttribute(vm::vm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm + vm::XSB + (VM_V8T ? 32 : 0));
#if SPEC_V1
    cudaFuncSetAttribute(vm::vm_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
#endif
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (p.M == 1 && grid == 132) vm::vm_kernel<1><<<(int)grid, vm::NTL1, sm + vm::XSB + (VM_V8T ? 32 : 0), st>>>(p);
#if SPEC_V1
  else if (p.M == 8 && grid == 132) vm::vm_kernel<8><<<(int)grid, vm::NTL, sm, st>>>(p);
#endif
  else vm::vm_kernel<0><<<(int)grid, vm::NTL, sm, st>>>(p);
}
"""
_VM_CPP = r"""
void vm_run(torch::Tensor wA, torch::Tensor wB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor pnw, torch::Tensor x,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor flags,
            torch::Tensor dbg, torch::Tensor ctr, int64_t ls, int64_t nl, double eps, int64_t grid);
"""
# kill switches (compile-time, all baked into the extension name)
_VM_ON = 1      # 0 = never use the persistent kernel
_VM_MAXM = 8    # largest M on the persistent path
_VM_TMAXM = 4   # M <= _VM_TMAXM runs the second (tiny) build
# per-build knobs: main build (M > _VM_TMAXM) and tiny build
_VM_BUILD = {False: {"ARV": 0, "DEF": 1, "FPF": 1, "FSLP": 0, "GB": 0, "IL": 0, "RR": 1, "SCV": 1, "TG": 1, "WSBL": 0, "WSBLK": 1,
                     "X0": 0, "XS1": 0, "XZ": 1, "SPEC_V1": 1, "SPEC_D1": 0},
             True: {"ARV": 5, "DEF": 0, "FPF": 0, "FSLP": 1, "GB": 1, "IL": 1, "RR": 0, "SCV": 0, "TG": 0, "WSBL": 1, "WSBLK": 2,
                    "X0": 1, "XS1": 1, "XZ": 0, "SPEC_V1": 0, "SPEC_D1": 1, "XST": 1, "XSTN": 0, "V8T": 1}}
_vm_exts = {}
_VM_S6 = 1  # 1 = S6-plane vm units when the weights fit the S6 window (else the 8-bit units)
_vm_s6_on = bool(_VM_S6)  # prepare(): the variant this weight set uses (optimistic build first)


def _vm_get_ext(tiny=None, s6=None):
    if s6 is None:
        s6 = _vm_s6_on
    if tiny is None:  # prepare(): build both modules (the tiny one on a second thread)
        import threading
        th = threading.Thread(target=_vm_get_ext, args=(True, s6))
        th.start()
        r = _vm_get_ext(False, s6)
        th.join()
        assert (True, s6) in _vm_exts
        return r
    if (tiny, s6) not in _vm_exts:
        kv = dict(_VM_BUILD[tiny], **({"S6": 1} if s6 else {}))
        _vm_exts[(tiny, s6)] = load_inline(
            name=(("okc_moe_vms6_" if s6 else "okc_moe_vm8_") + ("tiny_v8t" if tiny else "main_v8t")) + "_v8t",
            cpp_sources=_VM_CPP, cuda_sources=_VM_SRC, functions=["vm_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"]
            + [("-D%s=%d" if k.startswith("SPEC_") else "-DVM_%s=%d") % (k, v) for k, v in kv.items()],
            verbose=False)
    return _vm_exts[(tiny, s6)]


def _vm_units6(wp, pl):
    """S6: codes [E, RT, 64, 32, 4] int32 + mode-6 S6 plane [E, RT, 3072] -> [E, RT, 35840] (one bulk copy per tile)."""
    E, RT = wp.shape[0], wp.shape[1]
    return torch.cat((wp.view(torch.uint8).reshape(E, RT, 32768), pl.reshape(E, RT, 3072)), dim=2).contiguous()


def _vm_units(wp, sp):
    """sm_rk2's per-tile codes [E, RT, 64, 32, 4] int32 + scales [E, RT, 16, 32, 8] uint8 -> [E, RT, 36 KB] (one bulk copy per tile)."""
    E, RT = wp.shape[0], wp.shape[1]
    return torch.cat((wp.view(torch.uint8).reshape(E, RT, 32768), sp.reshape(E, RT, 4096)), dim=2).contiguous()


def _vm_kernel_fn(data, state, x, ids, tw, M, ls, nl):
    ext = _vm_get_ext(M <= _VM_TMAXM, state.get("vm_s6", False))
    dev = x.device
    nr = M * TOP_K
    # main build: sentinel-poisoned persistent inter (TG hand-off); tiny build: a per-call buffer
    inter = state["vm_inter"][:nr] if M > _VM_TMAXM else torch.empty((nr, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((nr, H), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    ext.vm_run(state["vmA"], state["vmB"], state["gs13"], state["gs2"], state["pnw"], x, ids, tw, inter, y, out,
               state["vm_flags"], state["vm_dbg"], state["vm_ctr"], ls, nl, POST_NORM_EPS, state["vm_grid"])
    return out


def _vm_inter_buf(dev):  # 256 rows = 2 MB: a large-pool segment of its own (a < 1 MB block would shift the per-call small-pool tensors)
    return torch.full((256, I), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)


def prepare(weights):
    dev = weights["w13"].device
    global _NSCALE, _ext
    import threading
    _vm_thr = threading.Thread(target=_vm_get_ext) if _VM_ON else None
    if _vm_thr is not None:
        _vm_thr.start()
    _vb_thr = threading.Thread(target=_vb_get_ext) if _VB_ON else None
    if _vb_thr is not None:
        _vb_thr.start()
    _vb_thr5 = threading.Thread(target=_vb_get_ext5) if _VB_ON else None
    if _vb_thr5 is not None:
        _vb_thr5.start()
    ns = _scales_norm_ok(weights["w13_sf"]) and _scales_norm_ok(weights["w2_sf"])
    if ns:
        _check_norm_table()
    if ns != _NSCALE:
        _NSCALE, _ext = ns, None
    w13p, s13p, w2p, s2p = [], [], [], []
    for e in range(weights["w13"].shape[0]):
        w13 = _fold_sign(weights["w13"][e], weights["w13_sf"][e]) if _NSCALE else weights["w13"][e]
        w2 = _fold_sign(weights["w2"][e], weights["w2_sf"][e]) if _NSCALE else weights["w2"][e]
        w13p.append(_repack_codes(w13, True))
        s13p.append(_repack_scales(weights["w13_sf"][e], True))
        w2p.append(_repack_codes(w2, False))
        s2p.append(_repack_scales(weights["w2_sf"][e], False))
    st = {
        "w13": torch.stack(w13p).contiguous(), "s13": torch.stack(s13p).contiguous(),
        "w2": torch.stack(w2p).contiguous(), "s2": torch.stack(s2p).contiguous(),
        "gs13": weights["w13_gs"].float().contiguous(),
        "gs2": weights["w2_gs"].float().contiguous(),
        "pnw": weights["post_norm_w"].contiguous(),
        "af_flags": torch.zeros(64, dtype=torch.int32, device=dev),  # self-cleaning scratch: ALLCOL per-item gemm1->gemm2 flags, all-zero at every call's entry and exit (norm2ac re-zeroes after its wait), no data
        "af_dummy": torch.zeros(16, dtype=torch.int32, device=dev),
    }
    del w13p, s13p, w2p, s2p
    global _FAST_SCALES
    fast = (not _NSCALE) and _scales_fast_ok(weights["w13_sf"]) and _scales_fast_ok(weights["w2_sf"])
    if fast != _FAST_SCALES:
        _FAST_SCALES, _ext = fast, None
    _get_ext().carve_all()
    if _vm_thr is not None:
        _vm_thr.join()
    _s6_planes(st)
    if _VM_ON and _NSCALE:
        global _vm_s6_on
        a6 = (st["s6A"] if _SC6R8 == 6 and "s6A" in st and st["s6A"].numel() else _s6_pack(st["s13"], 6)) if _VM_S6 else None
        b6 = _s6_pack(st["s2"], 6) if (_VM_S6 and a6 is not None) else None
        if a6 is not None and b6 is not None:  # S6: every scale of both matrices inside the S6 window
            st["vmA"] = _vm_units6(st["w13"], a6)
            st["vmB"] = _vm_units6(st["w2"], b6)
            st["vm_s6"] = True
        else:  # fallback: today's 8-bit units and the unchanged vm build
            st["vmA"] = _vm_units(st["w13"], st["s13"])
            st["vmB"] = _vm_units(st["w2"], st["s2"])
            st["vm_s6"] = False
        del a6, b6
        if st["vm_s6"] != _vm_s6_on:
            _vm_s6_on = st["vm_s6"]
            _vm_get_ext()
        # self-cleaning scratch: doneA[64] | doneB[64] | exit counter | ss[256] (fp32 bits); all zero at every call's entry
        # and exit (the last CTA to exit re-zeroes them), never carries data between calls. Test-only: _vm_flags_zero(state).
        st["vm_flags"] = torch.zeros(512, dtype=torch.int32, device=dev)
        # TG: persistent inter, every half 0xFFFF (sentinel) at entry and exit of every call; carries no data
        st["vm_inter"] = _vm_inter_buf(dev)
        st["vm_ctr"] = torch.zeros(4 + 2 * 256, dtype=torch.int32, device=dev)  # GB: gen | bc[2] | ss[2][256] (persistent, no outputs)
        st["vm_dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)  # kernel debug stamps (off)
        st["vm_grid"] = torch.cuda.get_device_properties(dev).multi_processor_count
    if _vb_thr is not None:
        _vb_thr.join()
    if _vb_thr5 is not None:
        _vb_thr5.join()
    if _VB_ON and _NSCALE:
        st["vbA"] = _vb_stages(*_px16_pack(weights), 32)
        st["vbB"] = _vb_stages(st["w2"], st["s2"], 16)
        # self-cleaning scratch: per-job x-ready / per-(job, K-stage) A-done / per-job B-done counters, per-(unit, WG) split-unit
        # counters and the exit counter; all zero at every call's entry and exit (the last CTA to exit zeroes the per-job ones,
        # each split unit's finisher resets its own), never carries data. Test-only check: every state key "*_flags" is zero.
        # scale-packed copies of the stage records (+ the experts that must keep the 8-bit records)
        st["vbA5"], badA = _zd5_pack(st["vbA"]); st["vbB5"], badB = _zd5_pack(st["vbB"])
        st["vb5_bad"] = (badA | badB).cpu()
        torch.cuda.empty_cache()
        st["vb_flags"] = torch.zeros(40960, dtype=torch.int32, device=dev)
        st["vb_dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)  # kernel debug stamps (off)
        st["vb_grid"] = torch.cuda.get_device_properties(dev).multi_processor_count
    torch.cuda.synchronize()
    return st


_GY_F = 0.8  # non-IA grid.y = ~F x expected items (distinct experts + M/T)
_IA_P = 3  # IA grid.y per token
_IA_MAXR = 16  # inline routing only for <= 2 tokens (per-CTA cost grows with routes)


_MR_FINE = 1  # fine/hybrid gemm2: last 1 gemm2 items as row-split fine tiles
# d16/d32 (9 <= M <= 64, nl <= 32): first-wave gemm1 CTAs route in-CTA (overlap align)
_PERS_MINM = 17  # persistent gemm1 grid (all CTAs resident, no later waves) on the RK path for M >= this
_RK_W1 = 6  # resident gemm1 CTAs per SM (r8 <2,4,1,1,G>: 80 regs x 128 thr, co-residency audit)


def _config(M):
    """(token cap T, unroll U, gemm1 KSC, gemm2 KSC, gemm2 grid split KS, gemm1 MR, gemm2 MR)"""
    if M <= 2:
        return 16, 4, 2, 4, 1, 1, 1
    if M <= 8:
        return 16, 4, 2, 2, 1, 1, 1
    if M <= 16:
        return 16, 4, 1, 2, 1, 1, 1
    if M <= 64:
        return 16, 4, 1, 2, 1, 1, 1
    if M > 128:  # gemm2 intra-CTA K split 1
        return 32, 2, 1, 1, 1, 2, 2
    return 32, 2, 1, 2, 1, 2, 2


def _allcol(ext, x, ids, tw, state, M, ls, nl, T, U, KSC1, KSC2, MR1, MR2):
    """item A: no align launch; item k = k-th active local expert, inter/y row = k * 8 + token."""
    nr = M * TOP_K
    ni = min(nl, nr)  # active local experts (items) at most
    rows = 8 * ni
    dev = x.device
    inter = torch.empty((rows, I), dtype=torch.bfloat16, device=dev)
    ss = torch.empty(rows, dtype=torch.float32, device=dev)
    ypart = torch.empty((1, rows, H), dtype=torch.float32, device=dev)
    est = NLOCAL * (1 - (1 - 1 / NLOCAL) ** M) + M / T
    if M <= 2:
        gy = min(ni, _IA_P * M)
    else:
        gy = min(ni, int(math.ceil((_GY_F if M >= 8 else 2.0) * est)) + (1 if M >= 8 else 2))
    ext.set_pdl(True)
    flags, dummy = state["af_flags"], state["af_dummy"]
    ext.set_fa(ss, state["pnw"], flags, (2 * I // 16) // (4 * MR1 // KSC1), 0)
    ext.set_ac(ids, ls, nl)
    ext.gemm(x, state["w13"], state["s13"], state["gs13"], dummy, dummy, inter, 2 * I // 16, 1, gy, rows, T, U, KSC1, MR1, True, ls)
    ext.gemm(inter, state["w2"], state["s2"], state["gs2"], dummy, dummy, ypart, H // 16, 1, gy, rows, T, U, KSC2, MR2, False, ls)
    ext.clear_ac()
    ext.clear_fa()
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    ext.norm2ac(ypart, ss, ids, tw, out, POST_NORM_EPS, ls, nl, flags)
    return out


def kernel_fn(data, state):
    ext = _get_ext()
    cfg = data["config"]
    ls, nl = int(cfg["local_start"]), int(cfg["local_count"])
    assert 0 <= ls and 1 <= nl <= 256 and ls + nl <= state["gs13"].shape[0]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert M < 65536  # token-tile start is packed in 16 bits
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    if _VB_ON and "vbA" in state and _VB_MINM <= M <= 384 and nl <= 32:
        return _vb_kernel_fn(data, state, x, ids, tw, M, ls, nl)
    if _VM_ON and "vmA" in state and M <= _VM_MAXM and nl <= 32:
        return _vm_kernel_fn(data, state, x, ids, tw, M, ls, nl)
    T, U, KSC1, KSC2, KS, MR1, MR2 = _config(M)
    nr = M * TOP_K
    if _AF_AMIN <= M <= 8 and nl <= 32 and KS == 1 and (T, U, MR1, MR2, KSC1) == (16, 4, 1, 1, 2) and KSC2 in (2, 4):
        return _allcol(ext, x, ids, tw, state, M, ls, nl, T, U, KSC1, KSC2, MR1, MR2)
    n_ne = min(nl, nr)  # nonempty experts
    max_items = min(nl * ((M + T - 1) // T), (nr + n_ne * (T - 1)) // T)
    dev = x.device
    meta = torch.empty(528 + 5 * max_items, dtype=torch.int32, device=dev)  # int4 item records + per-item flags  # (records: x4 below)
    sorted_route = torch.empty(nr, dtype=torch.int32, device=dev)
    route_pos = torch.empty(nr, dtype=torch.int32, device=dev)
    inter = torch.empty((nr, I), dtype=torch.bfloat16, device=dev)
    ia = nr <= _IA_MAXR and T >= M  # tiny batch: gemm1 does the routing itself (no align launch)
    rk = not ia and 9 <= M <= 64 and nl <= 32 and (T, U, KSC1, KSC2, KS, MR1, MR2) == (16, 4, 1, 2, 1, 1, 1)
    est = NLOCAL * (1 - (1 - 1 / NLOCAL) ** M) + M / T  # expected items (uniform routing)
    # M < 8: few, highly variable items -> generous grid (a CTA doing 2 items costs a full extra pass: near M=4 cliff)
    gy = min(max_items, int(math.ceil(1.0 * est)) + 2) if MR1 != 1 else min(max_items, int(math.ceil((_GY_F if M >= 8 else 2.0) * est)) + (1 if M >= 8 else 2))
    ext.set_pdl(True)
    fn = KS == 1
    use_fl = fn and not ia
    flags = meta[528 + 4 * max_items:] if use_fl else meta[:0]
    if fn:
        ss = torch.empty(nr, dtype=torch.float32, device=dev)
        ext.set_fa(ss, state["pnw"], flags, (2 * I // 16) // (4 * MR1 // KSC1), 0)
    if rk:
        sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
        ext.set_rk(ids, ls, nl, _RK_W1 * sm_count, sm_count)
    if ia:
        ext.set_ia(ids, route_pos, meta, sorted_route, ls, nl)
        gy = min(max_items, _IA_P * M)  # IA CTAs loop over items y, y + gy, ... (no early-exit CTA churn)
    else:
        ext.align(ids, ls, nl, T, meta, sorted_route, route_pos, max_items if use_fl else 0)
    gy1 = gy
    if rk and M >= _PERS_MINM:  # persistent: (6 x SMs) // 128 CTAs per column, all rk_self (<= rk_w1) and resident
        gy1 = min(gy, max(1, _RK_W1 * torch.cuda.get_device_properties(dev).multi_processor_count // (2 * I // 16 // 4)))
    s6 = rk and "s6A" in state and (state["s6A"].numel() or state["s6B"].numel())
    if s6:
        ext.set_s6(state["s6A"], state["s6B"])
    ext.gemm(x, state["w13"], state["s13"], state["gs13"], meta, sorted_route, inter,
             2 * I // 16, 1, gy1, nr, T, U, KSC1, MR1, True, ls)
    ypart = torch.empty((KS, nr, H), dtype=torch.float32, device=dev)
    ext.set_fine(_MR_FINE if rk else 0)  # fine gemm2 tiles: 0 = off, -1 = all-fine, LF > 0 = hybrid (last LF items fine)
    ext.gemm(inter, state["w2"], state["s2"], state["gs2"], meta, sorted_route, ypart,
             H // 16, KS, gy, nr, T, U, KSC2, MR2, False, ls)
    if s6:
        ext.clear_s6()
    if ia:
        ext.clear_ia()
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    if fn:
        ext.clear_fa()
        if (ia or MR2 == 2) and T <= 32:  # == the gemm2 template's RX predicate (NBM <= 4)
            ext.norm2r(ypart, ss, ids, tw, out, POST_NORM_EPS, ls, nl, _SM_N2Y)
        else:
            ext.norm2(ypart, ss, route_pos, tw, out, POST_NORM_EPS)
    else:
        ext.norm(ypart, KS, nr, route_pos, tw, state["pnw"], out, POST_NORM_EPS)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# SC6R8: lossless 6-bit block-scale planes for the sm_rk2 R8 spec GEMMs. Built per matrix in prepare() from the
# normalized R8 scale arrays [E, RT, 16 stages, 32 lanes, 8 B = [kgroup 4][row half 2]] (bytes c, bf16 = 16 c + 0x7600). A matrix
# with any c outside [96, 159] (some |scale| < 4) gets an empty plane: its spec kernel then runs the champion layout and code.
# Exactness: the kernel's bit ops are emulated on every element and compared with 16 c + 0x7600 before a plane is accepted.
# Per 16-row tile and 2-stage chunk: 384 B instead of 512 B (scale bytes -25%, total weight bytes -2.8%).
_S6_B = 96


def _s6_i32(w):
    """int64 holding uint32 values -> int32 with the same bits."""
    return torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)


def _s6_words(v):
    """v [..., 4 kgroups, 2 halves] -> int64 words [..., 2]: word i = per half h: v(2i, h) << 4 | v(2i + 1, h) << 10 (+16 for h = 1)."""
    v = v.to(torch.int64)
    lo = (v[..., 0::2, 0] << 4) | (v[..., 1::2, 0] << 10)
    hi = (v[..., 0::2, 1] << 4) | (v[..., 1::2, 1] << 10)
    return lo | (hi << 16)


def _s6_dec(w, u):
    """the kernel's direct decode of kgroup parity u from a word (int64 holding a uint32)."""
    return (((w & 0xFC00FC00) >> 6) + 0x7C007C00) if (u & 1) else ((w & 0x03F003F0) | 0x7C007C00)


def _s6_pack(sp, mode):
    """sp [E, RT, 16, 32, 8] uint8 (normalized c) -> plane [E, RT, 3072] uint8 in the mode's chunk layout, or None (out of window)."""
    E, RT = sp.shape[0], sp.shape[1]
    flat = sp.reshape(E * RT, 16, 32, 8)
    if int(flat.min()) < _S6_B or int(flat.max()) > _S6_B + 63:
        return None
    outp = torch.empty((E * RT, 3072), dtype=torch.uint8, device=sp.device)
    M32 = 0xFFFFFFFF
    for i in range(0, E * RT, 4096):
        c = flat[i:i + 4096]
        n = c.shape[0]
        v = (c.to(torch.int32) - _S6_B).view(n, 16, 32, 4, 2)
        cc = v.to(torch.int64) + _S6_B
        ref = (((cc[..., 1] << 4) + 0x7600) << 16) | ((cc[..., 0] << 4) + 0x7600)  # champion decode, [n, 16, 32, 4]
        ve, vo = v[:, 0::2], v[:, 1::2]                     # even / odd stage of each chunk [n, 8, 32, 4, 2]
        We, W2 = _s6_words(ve), _s6_words(vo)[..., 0]       # W0, W1 [n, 8, 32, 2]; W2 [n, 8, 32] (odd kgroups 0, 1)
        v2, v3 = vo[..., 2, :].to(torch.int64), vo[..., 3, :].to(torch.int64)  # odd kgroups 2 / 3 [n, 8, 32, 2 halves]
        na, nb, nc = v2 & 15, (v2 >> 4) | ((v3 & 3) << 2), v3 >> 2   # W0 / W1 / W2 nibbles
        W0 = We[..., 0] | na[..., 0] | (na[..., 1] << 16)
        W1 = We[..., 1] | nb[..., 0] | (nb[..., 1] << 16)
        W2 = W2 | nc[..., 0] | (nc[..., 1] << 16)
        decE = torch.stack([_s6_dec(W0 if u < 2 else W1, u) for u in range(4)], -1)
        n6 = (((W0 << 4) & M32) & 0x00F000F0) | (((W1 << 8) & M32) & 0xFF0FFF0F)
        t3 = (n6 & 0x0C000C00) | (((W2 << 12) & M32) & 0xF3FFF3FF)
        decO = torch.stack([_s6_dec(W2, 0), _s6_dec(W2, 1), (n6 & 0x03F003F0) | 0x7C007C00, ((t3 & 0xFC00FC00) >> 6) + 0x7C007C00], -1)
        assert torch.equal(decE, ref[:, 0::2]) and torch.equal(decO, ref[:, 1::2]), "SC6R8 decode not exact"
        if mode == 7:  # three u32 planes per chunk: W0 [32 lanes] | W1 [32] | W2 [32]
            pl = _s6_i32(torch.cat([W0, W1, W2], 2))
        else:          # (W0, W1) uint2 plane [32 lanes] | W2 u32 plane [32]
            pl = _s6_i32(torch.cat([torch.stack([W0, W1], -1).reshape(n, 8, 64), W2], 2))
        outp[i:i + n] = pl.view(torch.uint8).reshape(n, 3072)
    return outp.view(E, RT, 3072)


def _s6_selftest(dev):
    """every field value 0..63 in every slot (stage parity, kgroup, half) of a chunk decodes exactly (both encodings)."""
    vals = torch.arange(64, dtype=torch.int32, device=dev)
    for mode in (6, 7):
        for slot in range(16):
            v = torch.full((64, 16, 32, 4, 2), 37, dtype=torch.int32, device=dev)
            v[:, slot >> 3, :, (slot >> 1) & 3, slot & 1] = vals[:, None]
            assert _s6_pack((v + _S6_B).to(torch.uint8).view(1, 64, 16, 32, 8), mode) is not None


def _s6_planes(st):
    """state["s6A"] / ["s6B"]: the gemm1 / gemm2 planes, or empty tensors (that matrix keeps the champion layout)."""
    st.pop("s6A", None); st.pop("s6B", None)
    if not ((_SC6R8 or _SC6R8B) and _NSCALE):
        return st
    dev = st["s13"].device
    _s6_selftest(dev)
    e = torch.empty(0, dtype=torch.uint8, device=dev)
    a = _s6_pack(st["s13"], _SC6R8) if _SC6R8 else None
    b = _s6_pack(st["s2"], _SC6R8B) if _SC6R8B else None
    st["s6A"] = a if a is not None else e
    st["s6B"] = b if b is not None else e
    torch.cuda.synchronize()
    return st
# mk_xz XZ=1 RLX=1 FQ=4
