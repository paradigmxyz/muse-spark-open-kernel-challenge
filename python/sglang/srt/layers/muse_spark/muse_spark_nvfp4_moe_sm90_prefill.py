"""Routed NVFP4 expert MLP for 480+ tokens on sm_90a (H100 / H200), built with NVRTC at first use."""

import ctypes
from typing import TypedDict

import torch

from sglang.srt.layers.muse_spark.muse_spark_moe_share import WAIT_S
from sglang.srt.layers.muse_spark.muse_spark_sm90_launch import (
    _BF16_CVT,
    _BMUL,
    _BMULH,
    _DEC8,
    _DONE_WAIT,
    _GRIDDEP,
    _SCALE2,
    _SCALE4,
    _TYPES,
    _WGMMA_SYNC,
    Kernels,
    tensor_map,
    wgmma_fn,
)

# fmt: off

_UNROLL2 = r"""#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll"""
_ROUTE_HEAD = r"""  __shared__ int base[32];
  griddep_wait();
  griddep_launch();
  const int tid = threadIdx.x, b = blockIdx.x;
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) base[tid] = __ldcg(ccnt + b * 32 + tid);
  __syncthreads();"""
_CODE_LOAD = r"""    c0 = *(const uint4*)(p + (MODE == 1 ? lw : 2 * lw) * 512 + lane * 16);
    c1 = *(const uint4*)(p + (MODE == 1 ? 8 + lw : 2 * lw + 1) * 512 + lane * 16);
    sv = *(const u32*)(p + 16 * 512 + lw * 128 + lane * 4);"""
_FRAG_REGS = r"""  u32 A[2][2][4];
  u32 sa, sb;
  const u32 k16 = blockDim.x / 24;  // 16, unknown to ptxas"""
_DEC_SCALES = r"""  u32 kc = k16 * 264u + 4u;  // dec8's multiplier 4228, opaque to the compiler
  asm("" : "+r"(kc));
  auto scales = [&](u32 sv) {
    if (FASTS) scale4_pair(sv, k16, sa, sb);
    else { u32 a0, a1, b0, b1; scale2(sv, a0, a1); scale2(sv >> 16, b0, b1); sa = __byte_perm(a0, a1, 0x5410); sb = __byte_perm(b0, b1, 0x5410); }
  };"""
_MARLIN_EPI = r"""  // Marlin's epilogue (marlin_template.h, write_result): FP32 accumulator rounded to BF16, then times the global
  // scale in BF16. GS holds stock's preprocessed BF16(scale) * 2^119 widened to FP32, so f2bf is exact on it.
  const u32 gs = f2bf(gsr) * 0x10001u;"""
_DONE_PUB = r"""    if (dcount) {  // publish this warp's slice of the unit; down waits for all slices
      __syncwarp();  // orders every lane's stores before lane 0's gpu-scope release
      if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(dcount) : "memory");
    }"""
_WG_REDUCE = r"""    bar(wgbar, 128);  // each warpgroup reduces its 4 warps (no barrier across warpgroups)
    for (int t = threadIdx.x & 127; t < len; t += 128) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) s += red[w * 128 + t];
      atomicAdd(sumsq + start + t, s);
    }
    bar(wgbar, 128);  // red is free again
    if (dcount && (threadIdx.x & 127) == 0)  // this warpgroup's Y rows and sums of squares of the item are out
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(dcount) : "memory");"""
_WG_PARAMS = r"""    const __grid_constant__ TMap tmx32, const __grid_constant__ TMap tmw, const __grid_constant__ TMap tms,
    const float* __restrict__ GS, const int* __restrict__ units,
    const int* __restrict__ nunits, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,"""
_WG_SMEM = r"""  constexpr int TT = MODE == 1 ? 512 : 256, TP = MODE == 1 ? 256 : 128, NRT = TP / 8;
  extern __shared__ unsigned char wg_smem_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(wg_smem_raw);
  const u32 sbase = (raw + 1023) & ~1023u;
  unsigned char* smem = wg_smem_raw + (sbase - raw);"""
_MBAR_INIT = r"""  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int b = 0; b < ST; ++b) { mbar_init(bars + 8 * b, 1); mbar_init(bars + 8 * (ST + b), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();"""
_RING_ST = r"""    int b = g0 % ST, ph = (g0 / ST) & 1;
    int bprev = b == 0 ? ST - 1 : b - 1;
    u64 dcur = wg_desc(sbase + b * WGS_SB);  // + WGS_SB >> 4 per stage: the 14-bit address field never carries
    fetch(b, ph, q0, q1, nv);
    scales(nv);"""
_PREP_A_HEAD = r"""  __shared__ int last;
  const int tid = threadIdx.x, b = blockIdx.x;
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) cnt[tid] = 0;
  for (int i = b * 1024 + tid; i < ndone; i += gridDim.x * 1024) done[i] = 0;
  __syncthreads();"""
_PREP_A_RANK = r"""    sumsq[p] = 0.f;
    const int e = ids[p] - lstart;
    pos[p] = (e >= 0 && e < N_LOCAL) ? atomicAdd(&cnt[e], 1) : -1;"""
_PREP_A_TICKET = r"""  __syncthreads();
  if (tid < 32) ccnt[b * 32 + tid] = cnt[tid];
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();"""

class Weights(TypedDict):
  w13: (
    torch.Tensor
  )  # gate then up rows, packed E2M1
  w13_sf: torch.Tensor  # float8_e4m3fn
  w13_gs: torch.Tensor  # Marlin's global scale by stock's preprocessing, BF16(scale) * 2^119
  w2: torch.Tensor
  w2_sf: torch.Tensor
  w2_gs: torch.Tensor  # the same for down
  post_norm_w: torch.Tensor

KD = 4096  # D_HIDDEN == D_EXPERT
N_LOCAL = 32  # experts on this GPU

LARGE_MIN = 480
UNIT_TOKENS = 128
PREP_PAIRS = 4096
A2P_MIN_PAIRS = 65536
A2P_PAIRS = 1024
N48_MIN = 512
WGS_MAX = 24
WGT_STAGES = 6
WGS_STAGES = {1: 6, 2: 12}
WGS_CTAS = {1: 2, 2: 1}
NSTEP = KD // 64
FIN_NAME = "moe_final_c<2, 3, 6>"

_SRC = r"""
""" + _TYPES + r"""
#define NSTEP 64
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

""" + _BMUL + r"""
// two E4M3 scales (low 16 bits of v: rows r0, r0+8) -> bf16x2 (s, s) * 2^7, exact. With codes at 2^-126 the MMA operand is
// code * scale * 2^-119 (Marlin's placement), so the FP32 accumulator overflows only where Marlin's does
""" + _SCALE2 + r"""
""" + _GRIDDEP + r"""
""" + _BF16_CVT + r"""
// One warp (lane = local expert): experts by count (largest first) -> off[e], the unit table (expert, first position, count <= tc) in rank order and nunits[0].
__device__ __forceinline__ void units_warp(const int* cnt, int* off, int* order, int tc, int* __restrict__ units,
                                           int* __restrict__ nunits) {
  const int tid = threadIdx.x & 31;
  const unsigned F = 0xffffffffu;
  const int c = cnt[tid];
  int r = 0;
#pragma unroll 8
  for (int j = 0; j < 32; ++j) {
    const int cj = __shfl_sync(F, c, j);
    r += cj > c || (cj == c && j < tid);
  }
  int inc = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (tid >= d) inc += v; }
  off[tid] = inc - c;
  order[r] = tid;
  __syncwarp();
  const int e = order[tid];
  const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, inc - c, e);
  const int nu = (ce + tc - 1) / tc;
  int ub = nu;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (tid >= d) ub += v; }
  if (tid == 31) nunits[0] = ub;
  int u = ub - nu;
  for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }
  __syncwarp();
}

__device__ __forceinline__ void bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

// moe_final_c<D, G, MINB>: out[t] = sum over token t's local routes of tw * y (1 + w) / rms(y (1 + w)), y = Y[pos].
// Item = (token, half of the columns); its local slots are compacted in slot order and added G at a time, in that order.
template <int D, int G, int MINB>
__global__ void __launch_bounds__(256, MINB) moe_final_c(const u16* __restrict__ Y, const int* __restrict__ pos,
    const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out,
    const int nitems) {
  __shared__ __align__(16) int sp[D + 1][8];
  __shared__ __align__(16) float sw[D + 1][8];
  __shared__ int clp[8];
  __shared__ float clw[8];
  __shared__ int cln;
  const int col = (blockIdx.x & 1) * 2048 + threadIdx.x * 8;
  const uint4 wv = *(const uint4*)(nw1 + col);
  const u32 wr[4] = {wv.x, wv.y, wv.z, wv.w};
  float wf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) { wf[2 * i] = bf2f((u16)(wr[i] & 0xFFFF)); wf[2 * i + 1] = bf2f((u16)(wr[i] >> 16)); }
  const int tid = threadIdx.x;
  auto stage_in = [&](int w, int b) {  // 4-B copies: pos / tw may be views at any 4-B offset
    if (tid < 16 && w < nitems) {
      const int t = w >> 1;
      const u32 dst = (u32)__cvta_generic_to_shared(tid < 8 ? (void*)&sp[b][tid] : (void*)&sw[b][tid - 8]);
      const void* src = tid < 8 ? (const void*)(pos + t * 8 + tid) : (const void*)(tw + t * 8 + tid - 8);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
    }
    cp_commit();
  };
  int w = blockIdx.x;
#pragma unroll
  for (int d = 0; d < D; ++d) stage_in(w + d * (int)gridDim.x, d);
  griddep_wait();
  for (int k = 0; w < nitems; ++k, w += gridDim.x) {
    stage_in(w + D * (int)gridDim.x, (k + D) % (D + 1));
    cp_wait<D>();
    __syncthreads();  // item k's pos / tw landed; every thread is past item k - 1's reads of the list
    const int b = k % (D + 1), t = w >> 1;
    if (tid < 8) {
      const int p = sp[b][tid];
      const unsigned msk = __ballot_sync(0xffu, p >= 0);
      if (p >= 0) { const int r = __popc(msk & ((1u << tid) - 1u)); clp[r] = p; clw[r] = sw[b][tid]; }
      if (tid == 0) cln = __popc(msk);
    }
    __syncthreads();
    const int n = cln;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int j0 = 0; j0 < n; j0 += G) {
      uint4 yv[G];
      float sv[G];
#pragma unroll
      for (int j = 0; j < G; ++j) {
        if (j0 + j < n) { const int p = clp[j0 + j]; yv[j] = __ldcg((const uint4*)(Y + (size_t)p * KD + col)); sv[j] = __ldcg(sumsq + p); }
      }
#pragma unroll
      for (int j = 0; j < G; ++j) {
        if (j0 + j < n) {
          const float r = clw[j0 + j] * rsqrtf(sv[j] * (1.0f / KD) + 1e-8f);
          const u32 yr[4] = {yv[j].x, yv[j].y, yv[j].z, yv[j].w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc[2 * i] += bf2f((u16)(yr[i] & 0xFFFF)) * wf[2 * i] * r;
            acc[2 * i + 1] += bf2f((u16)(yr[i] >> 16)) * wf[2 * i + 1] * r;
          }
        }
      }
    }
    uint4 v;
    v.x = (u32)f2bf(acc[0]) | ((u32)f2bf(acc[1]) << 16);
    v.y = (u32)f2bf(acc[2]) | ((u32)f2bf(acc[3]) << 16);
    v.z = (u32)f2bf(acc[4]) | ((u32)f2bf(acc[5]) << 16);
    v.w = (u32)f2bf(acc[6]) | ((u32)f2bf(acc[7]) << 16);
    *(uint4*)(out + (size_t)t * KD + col) = v;
  }
}
"""

_WG_EPI_LOADS = r"""  const int lane = threadIdx.x & 31, r0 = lane >> 2, c = lane & 3;
  const int pr = rt * 8 + lw;
  // asm volatile keeps these epilogue loads ahead of the main loop
  float gsr;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr) : "l"(GS + e));
  u32 wv0 = 0, wv1 = 0;  // down: BF16(1 + w)
  if (MODE == 2) {
    const u16* wp = nw1 + 32 * pr + r0;
    u16 a, b, c2, d;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(a) : "l"(wp));
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(b) : "l"(wp + 8));
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(c2) : "l"(wp + 16));
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(d) : "l"(wp + 24));
    wv0 = (u32)a | ((u32)b << 16);
    wv1 = (u32)c2 | ((u32)d << 16);
  }
"""
# gate/up epilogue in stock Marlin's rounding order: FP32 -> BF16, x global scale (BF16), SiLU(gate) x up -> BF16
# inter rows; moe_wgt and moe_wgs keep ONE text (a row runs on either).
_EPI_GATE_UP_R1 = r"""      const int tk = 8 * i + 2 * c;
      const u32 g0 = bmul(bf2pack(acc[0][4 * i], acc[0][4 * i + 1]), gs), u0 = bmul(bf2pack(acc[1][4 * i], acc[1][4 * i + 1]), gs);
      const u32 g1 = bmul(bf2pack(acc[0][4 * i + 2], acc[0][4 * i + 3]), gs), u1 = bmul(bf2pack(acc[1][4 * i + 2], acc[1][4 * i + 3]), gs);
      const u32 h0 = bf2pack(wg_silu(bflo(g0)) * bflo(u0), wg_silu(bfhi(g0)) * bfhi(u0));
      const u32 h1 = bf2pack(wg_silu(bflo(g1)) * bflo(u1), wg_silu(bfhi(g1)) * bfhi(u1));
      const bool odd = r0 & 1;
      const u32 rcv = __shfl_xor_sync(0xffffffffu, odd ? h0 : h1, 4);
      const u32 lo2 = odd ? rcv : h0, hi2 = odd ? h1 : rcv;
      const int sl = odd ? f1 - 1 : f0;
      if (tk < len) *(u32*)(inter + (size_t)(start + tk) * KD + sl) = __byte_perm(lo2, hi2, 0x5410);
      if (tk + 1 < len) *(u32*)(inter + (size_t)(start + tk + 1) * KD + sl) = __byte_perm(lo2, hi2, 0x7632);
"""
# down epilogue: as gate/up's (ONE text), then the output rows and each row's squares for the norm
_EPI_DOWN_R1 = r"""      const int tk = 8 * i + 2 * c;
      const u32 ya = bmul(bf2pack(acc[0][4 * i], acc[0][4 * i + 1]), gs), yb = bmul(bf2pack(acc[0][4 * i + 2], acc[0][4 * i + 3]), gs);
      const u32 yc = bmul(bf2pack(acc[1][4 * i], acc[1][4 * i + 1]), gs), yd = bmul(bf2pack(acc[1][4 * i + 2], acc[1][4 * i + 3]), gs);
      v[2 * i] = 0.f;
      v[2 * i + 1] = 0.f;
      const u32 stg = dstg + (i & 1) * 512;  // 2 buffers: block i + 1's __syncwarp orders block i's reads before block i + 2's writes
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(stg + (lane & 7) * 64 + (((lane >> 3) ^ ((lane >> 1) & 3)) << 4)), "r"(ya), "r"(yb), "r"(yc), "r"(yd) : "memory");
      __syncwarp();
      const int t2 = lane >> 2;
      uint4 q;
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                   : "r"(stg + t2 * 64 + (((lane & 3) ^ ((t2 >> 1) & 3)) << 4)) : "memory");
      if (8 * i + t2 < len) *(uint4*)(Y + (size_t)(start + 8 * i + t2) * KD + 32 * pr + 8 * (lane & 3)) = q;
      if (tk < len) {
        const float z0 = bflo(ya) * w0, z1 = bflo(yb) * w1, z2 = bflo(yc) * w2, z3 = bflo(yd) * w3;
        v[2 * i] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
      }
      if (tk + 1 < len) {
        const float z0 = bfhi(ya) * w0, z1 = bfhi(yb) * w1, z2 = bfhi(yc) * w2, z3 = bfhi(yd) * w3;
        v[2 * i + 1] = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
      }
"""
_WGS_ITEM_STEPS = r"""    step(q0, q1, n0, n1, true, false);
    for (int s = 1; s + 1 < NSTEP; s += 2) {
      step(n0, n1, q0, q1, false, false);
      step(q0, q1, n0, n1, false, false);
    }
    step(n0, n1, q0, q1, false, true);
    wg_wait<0>();
    wg_pin<4 * NB>(acc);
    if (lane == 0) mbar_arrive(bars + 8 * (ST + bprev));
"""
_PREP_A_PARAMS = """(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, int tc, int* __restrict__ units, int* __restrict__ nunits,
    int* __restrict__ pos, float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ ccnt,
    int* __restrict__ ticket, int* __restrict__ units2, int* __restrict__ nunits2) {"""

_WG_ITEM_PARAMS = """(const int e, const int start, const int len, const int rt, const int g0,
    const float* __restrict__ GS, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
    const u16* __restrict__ nw1, const u32 sbase, const unsigned char* smem, const u32 bars, float* red,
    const int lw, const int wgbar, int* __restrict__ dcount) {
"""

_WG_ITEM_ARGS = (
  "e, start, len, rt, g0, GS, inter, Y, sumsq, nw1, sbase, smem, bars, "
  "red + (cw >> 2) * 512, cw, 1 + (cw >> 2), "
)
_WGT_ITEM_ARGS = _WG_ITEM_ARGS + "done ? done + u : nullptr"
_WGS_ITEM_ARGS = _WG_ITEM_ARGS + "done ? done + ub + u : nullptr"

def _scatter_ranks(name: str, pairs: str) -> str:
  return f"""__global__ void __launch_bounds__(1024) {name}(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, const int* __restrict__ ccnt, int* __restrict__ stok, int* __restrict__ pos) {{
{_ROUTE_HEAD}
  const int p1 = min(npairs, (b + 1) * {pairs});
  for (int p = b * {pairs} + tid; p < p1; p += 1024) {{
    const int rk = pos[p];
    if (rk >= 0) {{ const int q = base[ids[p] - lstart] + rk; stok[q] = p >> 3; pos[p] = q; }}
  }}
}}
"""

_SRC_WG = (
  f"#define PREP_PAIRS {PREP_PAIRS}\n#define A2P_PAIRS {A2P_PAIRS}\n#define WAIT_NS {WAIT_S * 10**9}ull\n"
  + r"""
typedef unsigned long long u64;
// done_wait polls *c >= need every ns nanoseconds; a count that never comes traps after WAIT_NS (no hang)
""" + _DONE_WAIT + r"""
// shared-memory matrix descriptor: K-major, 128B swizzle, 8-row groups 1024 B apart
__device__ __forceinline__ u64 wg_desc(u32 a) {
  return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
""" + _WGMMA_SYNC + r"""
// a * one half of s in both halves
""" + _BMULH + r"""
// One code word (8 E2M1 codes, layout _BITS_N8) -> 4 scaled A-fragment registers; (a4, a5) are placed without carries by one masked multiply by kc
""" + _DEC8 + r"""
// Four E4M3 scale bytes -> two registers of two bf16 scales each (x 2^7, as scale2); exact for positive normal E4M3 (host-checked).
""" + _SCALE4 + r"""
"""
  + "".join(wgmma_fn(n) for n in (32, 48, 64, 96, 128))
  + (r"""
template <int N> __device__ __forceinline__ void wgn(float* d, const u32* a, u64 b) {
  if constexpr (N == 32) wg32(d, a, b);
  else if constexpr (N == 64) wg64(d, a, b);
  else if constexpr (N == 48) wg48(d, a, b);
  else if constexpr (N == 96) wg96(d, a, b);
  else wg128(d, a, b);
}
// stops the compiler moving accumulator accesses across wgmma issue / wait points (else ptxas serializes)
template <int R> __device__ __forceinline__ void wg_pin(float (&acc)[2][R]) {
""" + _UNROLL2 + r"""
    for (int i = 0; i < R; ++i) asm volatile("" : "+f"(acc[t][i]) :: "memory");
}

// xg[pos[p]] = x[p / 8] for every local pair p (pos: expert-sorted, contiguous per unit), each 64-wide K step in the decoded fragments' K order.
__global__ void __launch_bounds__(256) moe_xgather(const u32* __restrict__ x, const int* __restrict__ pos, int npairs,
                                                    uint4* __restrict__ xg) {
  griddep_wait();
  griddep_launch();
  const int lane = threadIdx.x & 31;
  for (int p = blockIdx.x * 8 + (threadIdx.x >> 5); p < npairs; p += gridDim.x * 8) {
    const int q = __ldcg(pos + p);
    if (q < 0) continue;
    const u32* src = x + (size_t)(p >> 3) * (KD / 2);
    uint4* dst = xg + (size_t)q * (KD / 8);
#pragma unroll 4
    for (int i = lane; i < KD / 8; i += 32) {
      const u32* w = src + (i >> 3) * 32 + (i & 7);
      dst[i] = make_uint4(w[0], w[8], w[16], w[24]);
    }
  }
}

// Second routing kernel: pos[p] from bucket rank to final position; stok[position] = token.
""" + _scatter_ranks("moe_prep_b", "PREP_PAIRS") + r"""
// moe_prep_b behind moe_prep_a2p: CTAs of A2P_PAIRS pairs
""" + _scatter_ranks("moe_prep_b1k", "A2P_PAIRS") + r"""
struct __align__(64) TMap { u64 v[16]; };  // CUtensorMap, passed by value (__grid_constant__)
__device__ __forceinline__ void mbar_init(u32 a, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 a, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(u32 a, u32 parity) {
  u32 ok;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void tma_2d(u32 dst, const TMap* tm, int c0, int c1, u32 bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(u32 dst, const TMap* tm, int c0, int c1, int c2, u32 bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}

__device__ __forceinline__ u32 wg_word(const uint4& q, int j) { return j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w; }
// two floats -> bf16x2 rounded to nearest even (one F2FP), lo in bits 0-15, hi in 16-31
__device__ __forceinline__ u32 bf2pack(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float bflo(u32 v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bfhi(u32 v) { return __uint_as_float(v & 0xFFFF0000u); }
template <int N> __device__ __forceinline__ void wg_rs(float* v, const bool hi, const int x) {
#pragma unroll
  for (int k = 0; k < N / 2; ++k) {
    const float send = hi ? v[k] : v[k + N / 2], keep = hi ? v[k + N / 2] : v[k];
    v[k] = keep + __shfl_xor_sync(0xffffffffu, send, x);
  }
}
// SiLU in FP32 of a BF16-rounded gate, sgl_kernel silu_and_mul's expression: x / (1 + expf(-x))
__device__ __forceinline__ float wg_silu(float g) { return g / (1.0f + expf(-g)); }

// Stage ring: buffer b = [token tile 128 x 64 bf16, 128B-swizzled (16 KB)][16 tiles' codes, 512 B each][8 tile pairs' scales, 128 B each]; mbarriers full[b] (TMA bytes), empty[b] (8 consumer warps).
#define WG_XB 16384
#define WG_SB (WG_XB + 16 * 512 + 8 * 128)

// Consumer side of one item: unit of <= 32 Q tokens, wgmma N = NW (32 Q, or 48 at Q = 2), ring stages from g0.
template <int MODE, int Q, int ST, bool FASTS, int NW>
__device__ __forceinline__ void wg_titem""" + _WG_ITEM_PARAMS + _WG_EPI_LOADS + r"""  float acc[2][16 * Q];
""" + _UNROLL2 + r"""
    for (int i = 0; i < 16 * Q; ++i) acc[t][i] = 0.f;
  wg_pin<16 * Q>(acc);
  uint4 q0, q1, n0, n1;
  u32 nv;
  auto fetch = [&](int b, int ph, uint4& c0, uint4& c1, u32& sv) {
    mbar_wait(bars + 8 * b, ph);
    const unsigned char* p = smem + b * WG_SB + WG_XB;
""" + _CODE_LOAD + r"""
  };
""" + _FRAG_REGS + r"""
  const u32 k64 = k16 << 2;
""" + _DEC_SCALES + r"""
  // The capture list is deliberate: [&], or dropping the unused k16 / k64, changes register allocation
  auto decode = [&q0, &sa, &kc, &A, &q1, &sb, &k16, &k64](int j, int buf) {
    dec8(wg_word(q0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);
    dec8(wg_word(q1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);
  };
  int b = g0 % ST, ph = (g0 / ST) & 1;
  fetch(b, ph, q0, q1, nv);
  scales(nv);
  decode(0, 0);
  for (int s = 0; s < NSTEP; ++s) {
    const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);
    const u64 d0 = wg_desc(sbase + b * WG_SB);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wg_fence();
      wgn<NW>(acc[0], A[j & 1][0], d0 + 2 * j);
      wgn<NW>(acc[1], A[j & 1][1], d0 + 2 * j);
      wg_commit();
      wg_wait<1>();  // block j - 1 done: A[(j + 1) & 1] free (j = 0: all of step s - 1 done)
      if (j == 0 && s > 0 && lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));
      if (j == 2 && s + 1 < NSTEP) fetch(bn, pn, n0, n1, nv);
      if (j < 3) {
        decode(j + 1, (j + 1) & 1);
      } else if (s + 1 < NSTEP) {
        q0 = n0;
        q1 = n1;
        scales(nv);
        decode(0, 0);
      }
    }
    b = bn;
    ph = pn;
  }
  wg_wait<0>();
  wg_pin<16 * Q>(acc);
  if (lane == 0) mbar_arrive(bars + 8 * (ST + (b == 0 ? ST - 1 : b - 1)));
""" + _MARLIN_EPI + r"""
  if (MODE == 1) {
    const int f0 = 16 * pr + r0, f1 = f0 + 8;
#pragma unroll
    for (int i = 0; i < 4 * Q; ++i) {
""" + _EPI_GATE_UP_R1 + r"""    }
""" + _DONE_PUB + r"""
  } else {
    const int fa = 32 * pr + r0;
    const u32 dstg = sbase + ST * WG_SB + 16 * ST + 8 * 128 * 4 + lw * 1024;
    const float w0 = bflo(wv0), w1 = bfhi(wv0), w2 = bflo(wv1), w3 = bfhi(wv1);  // BF16(1 + w), widened
    constexpr int NV = 8 * Q;
    float v[NV];
#pragma unroll
    for (int i = 0; i < 4 * Q; ++i) {
""" + _EPI_DOWN_R1 + r"""    }
    // sum over the 8 lanes of each c (r0) by xor 4, 8, 16 (the same pairings as a butterfly, so the same FP32 sums)
    wg_rs<NV>(v, r0 & 1, 4);
    wg_rs<NV / 2>(v, (r0 >> 1) & 1, 8);
    wg_rs<NV / 4>(v, r0 >> 2, 16);
    const int rv = ((r0 & 1) << 2) | (r0 & 2) | (r0 >> 2);
#pragma unroll
    for (int k = 0; k < Q; ++k) {
      const int m = Q * rv + k;
      red[((threadIdx.x >> 5) & 3) * 128 + 8 * (m >> 1) + 2 * c + (m & 1)] = v[k];
    }
""" + _WG_REDUCE + r"""
  }
}

// WG_RDY (a build of its own, _KERNELS_R): gate/up waits per unit on the share's unit pull; else the plain kernels.
#ifdef WG_RDY
#define WG_RDY_ARG , const int* __restrict__ rdy
#else
#define WG_RDY_ARG
#endif
// MODE 1 (gate/up), item = (unit, 8 tile pairs): inter[pos][slot] = bf16(silu(gate) * up), slot = the feature's place in the fragments' K order (host-permuted rows).
// MODE 2 (down): Y[pos][row] = bf16 y, sumsq[pos] += sum (y * bf16(1 + w))^2 (reduced per warpgroup, one atomic per token).
// done (optional): gate/up warps add 1 per item (8 x 32 per unit); a down producer waits for that count before the unit's TMA (no grid-wide wait, so down starts on SMs the gate/up tail frees); down warpgroups add 1 per item (2 x 16 more: 288 = down done, which the share push waits for).
template <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool N48 = false, bool D8 = false>
__global__ void __launch_bounds__(384, 1) moe_wgt(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,
""" + _WG_PARAMS + r"""
    const u16* __restrict__ nw1, int* __restrict__ done WG_RDY_ARG) {
  static_assert(EPI == 20 && NH && D8, "one epilogue and one code layout are built");
""" + _WG_SMEM + r"""
  const u32 bars = sbase + ST * WG_SB;
  float* red = (float*)(smem + ST * WG_SB + 16 * ST);
""" + _MBAR_INIT + r"""
#ifdef WG_RDY
  if (MODE == 2 && !done) griddep_wait();  // gate/up: per-unit waits on rdy below
#else
  if (MODE == 1 || !done) griddep_wait();  // down with counters: per-unit waits below instead
#endif
  griddep_launch();
  const int total = nunits[0] * NRT;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int g = 0;
      for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int u = item / NRT, rt = item % NRT;
        const int e = units[3 * u], start = units[3 * u + 1], nq = (units[3 * u + 2] + 31) >> 5;
        const TMap* tm = nq == 1 ? &tmx32 : nq == 2 ? &tmx64 : &tmx;
        const u32 xbytes = (nq == 1 ? 32 : nq == 2 ? 64 : 128) * 128;
        if (MODE == 2 && done) {  // wait until gate/up wrote this unit's rows
          done_wait(done + u, 8 * 32, 128);
          asm volatile("fence.proxy.async.global;" ::: "memory");  // then read them with TMA (async proxy)
        }
#ifdef WG_RDY
        if (MODE == 1) {  // this unit's xg rows landed (the share's unit pull counts them)
          // The TMA box may span rows of later units still landing (moe_wgs too): only rows < len are stored.
          done_wait(rdy + u, units[3 * u + 2], 64);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
#endif
        for (int s = 0; s < NSTEP; ++s, ++g) {
          const int b = g % ST;
          if (g >= ST) mbar_wait(bars + 8 * (ST + b), ((g / ST) & 1) ^ 1);
          const u32 fb = bars + 8 * b, sb = sbase + b * WG_SB;
          mbar_expect(fb, WG_SB - WG_XB + xbytes);
          tma_2d(sb, tm, 64 * s, start, fb);
          if (MODE == 1) {
            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 8 * rt, fb);
            tma_3d(sb + WG_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);
          } else {
            tma_3d(sb + WG_XB, &tmw, 0, s, e * TT + 16 * rt, fb);
          }
          tma_3d(sb + WG_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");  // 128 x 40 + 256 x 232 = 64,512 of the SM's 65,536
  const int cw = warp - 4;
  int g0 = 0;
  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {
    const int u = item / NRT, rt = item % NRT;
    const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];
    const int nq = (len + 31) >> 5;
    if (nq >= 4) wg_titem<MODE, 4, ST, FASTS, 128>(""" + _WGT_ITEM_ARGS + r""");
    else if (nq == 3) wg_titem<MODE, 3, ST, FASTS, 96>(""" + _WGT_ITEM_ARGS + r""");
    else if constexpr (N48) {
      if (len > 48) wg_titem<MODE, 2, ST, FASTS, 64>(""" + _WGT_ITEM_ARGS + r""");
      else wg_titem<MODE, 2, ST, FASTS, 48>(""" + _WGT_ITEM_ARGS + r""");
    }
    else if (nq == 2) wg_titem<MODE, 2, ST, FASTS, 64>(""" + _WGT_ITEM_ARGS + r""");
    else wg_titem<MODE, 1, ST, FASTS, 32>(""" + _WGT_ITEM_ARGS + r""");
  }
}

""")
)

_SRC_WGS = (
  f"#define N_LOCAL {N_LOCAL}\n"
  f"#define WGS_MAX {WGS_MAX}\n#define WGS_GU_CTAS {WGS_CTAS[1]}\n#define WGS_DN_CTAS {WGS_CTAS[2]}\n"
  + "".join(wgmma_fn(n) for n in (8, 16, 24))
  + (r"""
#define WGS_XB 4096
#define WGS_SB (WGS_XB + 16 * 512 + 8 * 128)
template <int N> __device__ __forceinline__ void wgs(float* d, const u32* a, u64 b) {
  if constexpr (N == 8) wg8(d, a, b);
  else if constexpr (N == 16) wg16(d, a, b);
  else wg24(d, a, b);
}

// wg_titem for a unit of <= 8 NB tokens (wgmma N = 8 NB) on moe_wgs's ring. KB == 2: two k16 blocks a group.
template <int MODE, int NB, int ST, bool FASTS, int KB>
__device__ __forceinline__ void wg_sitem""" + _WG_ITEM_PARAMS + _WG_EPI_LOADS + r"""  float acc[2][4 * NB];
""" + _UNROLL2 + r"""
    for (int i = 0; i < 4 * NB; ++i) acc[t][i] = 0.f;
  wg_pin<4 * NB>(acc);
  uint4 q0, q1, n0, n1;
  u32 nv;
  auto fetch = [&](int b, int ph, uint4& c0, uint4& c1, u32& sv) {
    mbar_wait(bars + 8 * b, ph);
    const unsigned char* p = smem + b * WGS_SB + WGS_XB;
""" + _CODE_LOAD + r"""
  };
""" + _FRAG_REGS + r"""
""" + _DEC_SCALES + r"""
  static_assert(NSTEP % 2 == 0 && NSTEP >= 4, "the ring walk peels step 0 and step NSTEP - 1 around step pairs");
  if constexpr (KB == 2) {
    u32 AK[2][2][2][4];
    auto dqk = [&](int j, u32 (&a)[2][4], const uint4& c0, const uint4& c1) {
      dec8(wg_word(c0, j), sa, kc, a[0][0], a[0][1], a[0][2], a[0][3]);
      dec8(wg_word(c1, j), sb, kc, a[1][0], a[1][1], a[1][2], a[1][3]);
    };
""" + _RING_ST + r"""
    dqk(0, AK[0][0], q0, q1);
    dqk(1, AK[0][1], q0, q1);
    auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {
      const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);
      wg_fence();
      wgs<8 * NB>(acc[0], AK[0][0][0], dcur);
      wgs<8 * NB>(acc[1], AK[0][0][1], dcur);
      wgs<8 * NB>(acc[0], AK[0][1][0], dcur + 2);
      wgs<8 * NB>(acc[1], AK[0][1][1], dcur + 2);
      wg_commit();
      wg_wait<1>();  // previous step's second group done: AK[1] free, previous stage released
      if (!first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));
      if (!last) fetch(bn, pn, m0, m1, nv);
      dqk(2, AK[1][0], c0, c1);
      dqk(3, AK[1][1], c0, c1);
      wg_fence();
      wgs<8 * NB>(acc[0], AK[1][0][0], dcur + 4);
      wgs<8 * NB>(acc[1], AK[1][0][1], dcur + 4);
      wgs<8 * NB>(acc[0], AK[1][1][0], dcur + 6);
      wgs<8 * NB>(acc[1], AK[1][1][1], dcur + 6);
      wg_commit();
      wg_wait<1>();  // this step's first group done: AK[0] free
      if (!last) {
        scales(nv);
        dqk(0, AK[0][0], m0, m1);
        dqk(1, AK[0][1], m0, m1);
      }
      bprev = b;
      dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);
      b = bn;
      ph = pn;
    };
""" + _WGS_ITEM_STEPS + r"""  } else {  // wg_titem's operations and order
    auto decodeq = [&](int j, int buf, const uint4& c0, const uint4& c1) {
      dec8(wg_word(c0, j), sa, kc, A[buf][0][0], A[buf][0][1], A[buf][0][2], A[buf][0][3]);
      dec8(wg_word(c1, j), sb, kc, A[buf][1][0], A[buf][1][1], A[buf][1][2], A[buf][1][3]);
    };
""" + _RING_ST + r"""
    decodeq(0, 0, q0, q1);
    auto step = [&](const uint4& c0, const uint4& c1, uint4& m0, uint4& m1, const bool first, const bool last) {
      const int bn = b + 1 == ST ? 0 : b + 1, pn = ph ^ (bn == 0);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wg_fence();
        wgs<8 * NB>(acc[0], A[j & 1][0], dcur + 2 * j);
        wgs<8 * NB>(acc[1], A[j & 1][1], dcur + 2 * j);
        wg_commit();
        wg_wait<1>();
        if (j == 0 && !first && lane == 0) mbar_arrive(bars + 8 * (ST + bprev));
        if (j == 2 && !last) fetch(bn, pn, m0, m1, nv);
        if (j < 3) decodeq(j + 1, (j + 1) & 1, c0, c1);
        else if (!last) { scales(nv); decodeq(0, 0, m0, m1); }
      }
      bprev = b;
      dcur = bn == 0 ? dcur - (u64)((ST - 1) * (WGS_SB >> 4)) : dcur + (u64)(WGS_SB >> 4);
      b = bn;
      ph = pn;
    };
""" + _WGS_ITEM_STEPS + r"""  }
""" + _MARLIN_EPI + r"""
  if (MODE == 1) {
    const int f0 = 16 * pr + r0, f1 = f0 + 8;
#pragma unroll
    for (int i = 0; i < NB; ++i) {
""" + _EPI_GATE_UP_R1 + r"""    }
""" + _DONE_PUB + r"""
  } else {
    const int fa = 32 * pr + r0;
    const u32 dstg = sbase + ST * WGS_SB + 16 * ST + 8 * 128 * 4 + lw * 1024;
    const float w0 = bflo(wv0), w1 = bfhi(wv0), w2 = bflo(wv1), w3 = bfhi(wv1);  // BF16(1 + w), widened
    constexpr int NV = 2 * NB;
    float v[NV];
#pragma unroll
    for (int i = 0; i < NB; ++i) {
""" + _EPI_DOWN_R1 + r"""    }
    // sum over the 8 lanes of each c (r0) by xor 4, 8, 16: moe_wgt's butterfly run as an all-reduce (same pairings, FP32 sums)
#pragma unroll
    for (int k = 0; k < NV; ++k) {
      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 4);
      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 8);
      v[k] += __shfl_xor_sync(0xffffffffu, v[k], 16);
    }
    if (r0 == 0) {
#pragma unroll
      for (int k = 0; k < NV; ++k) red[((threadIdx.x >> 5) & 3) * 128 + 8 * (k >> 1) + 2 * c + (k & 1)] = v[k];
    }
""" + _WG_REDUCE + r"""
  }
}

// moe_wgt for units of at most WGS_MAX tokens, on 32-row token tiles. Its down grid, the last GEMM before moe_final_c,
// must not finish before moe_wgt's: the last CTA to finish issuing TMAs (wgs_exit_ticket) waits for it.
__device__ int wgs_exit_ticket;
template <int MODE, int ST, bool FASTS, int EPI = 0, bool NH = false, bool EXITW = false, bool BK = false, bool D8 = false, int KB = 0>
__global__ void __launch_bounds__(384, MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) moe_wgs(const __grid_constant__ TMap tmx, const __grid_constant__ TMap tmx64,
""" + _WG_PARAMS + r"""
    const u16* __restrict__ nw1, int* __restrict__ done WG_RDY_ARG) {
  static_assert(EPI == 20 && NH && BK && D8 && EXITW == (MODE == 2), "one form is built");
""" + _WG_SMEM + r"""
  const u32 bars = sbase + ST * WGS_SB;
  float* red = (float*)(smem + ST * WGS_SB + 16 * ST);
""" + _MBAR_INIT + r"""
  if (!done) griddep_wait();  // gate/up: the preceding moe_wgt waited for the gather before triggering this grid; down: waits below
  griddep_launch();
  const int ub = nunits[0], total = nunits[1] * NRT;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int g = 0;
      for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int u = item / NRT, rt = item % NRT;
        const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1];
        if (MODE == 2 && done) {
          done_wait(done + ub + u, 8 * 32, 128);
          asm volatile("fence.proxy.async.global;" ::: "memory");  // gate/up's rows are then read with TMA (async proxy)
        }
#ifdef WG_RDY
        if (MODE == 1) {  // moe_wgt triggers this launch before any row has landed
          done_wait(rdy + ub + u, units[3 * (ub + u) + 2], 64);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
#endif
        for (int s = 0; s < NSTEP; ++s, ++g) {
          const int b = g % ST;
          if (g >= ST) mbar_wait(bars + 8 * (ST + b), ((g / ST) & 1) ^ 1);
          const u32 fb = bars + 8 * b, sb = sbase + b * WGS_SB;
          mbar_expect(fb, WGS_SB);
          tma_2d(sb, &tmx32, 64 * s, start, fb);
          if (MODE == 1) {
            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 8 * rt, fb);
            tma_3d(sb + WGS_XB + 8 * 512, &tmw, 0, s, e * TT + 256 + 8 * rt, fb);
          } else {
            tma_3d(sb + WGS_XB, &tmw, 0, s, e * TT + 16 * rt, fb);
          }
          tma_3d(sb + WGS_XB + 16 * 512, &tms, 0, s, e * TP + 8 * rt, fb);
        }
      }
      if constexpr (MODE == 2) {
        if (atomicAdd(&wgs_exit_ticket, 1) == (int)gridDim.x - 1) {
          griddep_wait();  // so the grid still can't complete before moe_wgt's down grid
          wgs_exit_ticket = 0;  // every CTA has its ticket: reset for the next launch
        }
      }
    }
    return;
  }
  // consumer registers: at 2 CTAs per SM 128 x 40 + 256 x 96 = 29,696 of a CTA's 32,768; else as moe_wgt
  if ((MODE == 1 ? WGS_GU_CTAS : WGS_DN_CTAS) == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n" ::: "memory");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = warp - 4;
  int g0 = 0;
  for (int item = blockIdx.x; item < total; item += gridDim.x, g0 += NSTEP) {
    const int u = item / NRT, rt = item % NRT;
    const int e = units[3 * (ub + u)], start = units[3 * (ub + u) + 1], len = units[3 * (ub + u) + 2];
    const int nq = (len + 7) >> 3;
    if (nq >= 3) wg_sitem<MODE, 3, ST, FASTS, KB>(""" + _WGS_ITEM_ARGS + r""");
    else if (nq == 2) wg_sitem<MODE, 2, ST, FASTS, KB>(""" + _WGS_ITEM_ARGS + r""");
    else wg_sitem<MODE, 1, ST, FASTS, KB>(""" + _WGS_ITEM_ARGS + r""");
  }
}

__device__ __forceinline__ void units_split(const int* __restrict__ units, const int* __restrict__ nunits,
                                            int* __restrict__ units2, int* __restrict__ nunits2) {
  const int tid = threadIdx.x;
  const unsigned F = 0xffffffffu, lt = (1u << tid) - 1u;
  const int nu = nunits[0];
  int nb = 0;
  for (int i0 = 0; i0 < nu; i0 += 32) {
    const int i = i0 + tid;
    nb += __popc(__ballot_sync(F, i < nu && units[3 * i + 2] > WGS_MAX));
  }
  int pb = 0, ps = nb;
  for (int i0 = 0; i0 < nu; i0 += 32) {
    const int i = i0 + tid;
    const bool ok = i < nu;
    const int uexp = ok ? units[3 * i] : 0, ustart = ok ? units[3 * i + 1] : 0, ulen = ok ? units[3 * i + 2] : 0;
    const bool big = ok && ulen > WGS_MAX;
    const unsigned bb = __ballot_sync(F, big), bs = __ballot_sync(F, ok && !big);
    if (ok) {
      const int dst = big ? pb + __popc(bb & lt) : ps + __popc(bs & lt);
      units2[3 * dst] = uexp; units2[3 * dst + 1] = ustart; units2[3 * dst + 2] = ulen;
    }
    pb += __popc(bb); ps += __popc(bs);
  }
  if (tid == 0) { nunits2[0] = nb; nunits2[1] = nu - nb; }
}

// First routing kernel, CTAs of PREP_PAIRS pairs: pos[p] = rank of pair p in this CTA's bucket of its expert (-1: not on this GPU; 32 experts = a warp's lanes); zeroes sumsq, done. Last CTA (ticket): per-CTA starts + unit tables.
__global__ void __launch_bounds__(1024) moe_prep_a2""" + _PREP_A_PARAMS + r"""
  __shared__ int cnt[32], off[32], order[32];
""" + _PREP_A_HEAD + r"""
  const int p1 = min(npairs, (b + 1) * PREP_PAIRS);
  for (int p = b * PREP_PAIRS + tid; p < p1; p += 1024) {
""" + _PREP_A_RANK + r"""
  }
""" + _PREP_A_TICKET + r"""
  if (tid < 32) {
    int c = 0;
    for (int j = 0; j < (int)gridDim.x; ++j) { const int v = __ldcg(ccnt + j * 32 + tid); ccnt[j * 32 + tid] = c; c += v; }
    cnt[tid] = c;
    __syncwarp();
    units_warp(cnt, off, order, tc, units, nunits);
    units_split(units, nunits, units2, nunits2);
    for (int j = 0; j < (int)gridDim.x; ++j) ccnt[j * 32 + tid] += off[tid];
    if (tid == 0) *ticket = 0;
  }
}

// moe_prep_a2 from 65,536 pairs: CTAs of A2P_PAIRS pairs.
__global__ void __launch_bounds__(1024) moe_prep_a2p""" + _PREP_A_PARAMS + r"""
  __shared__ int cnt[32], off[32], order[32];
  __shared__ int part[32][33];
""" + _PREP_A_HEAD + r"""
  const int p1 = min(npairs, (b + 1) * A2P_PAIRS);
  for (int p = b * A2P_PAIRS + tid; p < p1; p += 1024) {
""" + _PREP_A_RANK + r"""
  }
""" + _PREP_A_TICKET + r"""
  {
    const int w = tid >> 5, e = tid & 31, nbk = (int)gridDim.x, per = (nbk + 31) >> 5;
    const int j0 = min(nbk, w * per), j1 = min(nbk, j0 + per);
    int s = 0;
    for (int j = j0; j < j1; ++j) s += __ldcg(ccnt + j * 32 + e);
    part[w][e] = s;
    __syncthreads();
    int c = 0;
    for (int u = 0; u < w; ++u) c += part[u][e];
    if (w == 31) cnt[e] = c + s;
    for (int j = j0; j < j1; ++j) { const int v = __ldcg(ccnt + j * 32 + e); ccnt[j * 32 + e] = c; c += v; }
    __syncthreads();
  }
  if (tid < 32) {
    units_warp(cnt, off, order, tc, units, nunits);
    units_split(units, nunits, units2, nunits2);
  }
  __syncthreads();
  for (int i = tid; i < (int)gridDim.x * 32; i += 1024) ccnt[i] += off[i & 31];
  if (tid == 0) *ticket = 0;
}

""")
)

def _wgt_name(mode: int, fast: bool, n48: bool) -> str:
  """moe_wgt's instance; fast = the integer scale path prepare() found exact."""
  f, n = ("true" if v else "false" for v in (fast, n48))
  return f"moe_wgt<{mode}, {WGT_STAGES}, {f}, 20, true, {n}, true>"

def _wgs_name(mode: int, fast: bool) -> str:
  """moe_wgs's instance; gate/up runs with KB 2."""
  f = "true" if fast else "false"
  tail = "false, true, true, 2" if mode == 1 else "true, true, true"
  return f"moe_wgs<{mode}, {WGS_STAGES[mode]}, {f}, 20, true, {tail}>"

def _ring_smem(stages: int, tile_bytes: int) -> int:
  """CTA shared memory: alignment slack, per stage a token tile + 8 KB of codes + 1 KB of scales + 2 mbarriers, the sum-of-squares area and 8 KB of epilogue staging."""
  return 1024 + stages * (tile_bytes + 8 * 1152) + 16 * stages + 8 * 128 * 4 + 8192

WGT_SMEM = _ring_smem(WGT_STAGES, 16384)
WGS_SMEM = {mode: _ring_smem(st, 4096) for mode, st in WGS_STAGES.items()}
# a register cap for this one instance: it changes the schedule, not the arithmetic
_NVCC_OPTS = {_wgs_name(1, True): ["--maxrregcount=112"]}

def _source(name: str):
  """Kernel `name`'s CUDA text and compile options."""
  if name == FIN_NAME:
    return _SRC, {}
  # wgmma + TMA: sm_90a
  src = (
    _SRC
    + _SRC_WG
    + (_SRC_WGS if name.startswith(("moe_wgs", "moe_prep_a2")) else "")
  )
  return src, {"compute_capability": "90a", "nvcc_options": _NVCC_OPTS.get(name)}

_KERNELS = Kernels("muse_spark_nvfp4_moe_sm90_prefill", _source)
_launch = _KERNELS.launch

def _source_r(name: str):
  """_source() with WG_RDY: gate/up for the share's unit pull."""
  src, opts = _source(name)
  return src, {**opts, "nvcc_options": (opts["nvcc_options"] or []) + ["-DWG_RDY"]}

_KERNELS_R = Kernels("muse_spark_nvfp4_moe_sm90_prefill", _source_r)
_launch_r = _KERNELS_R.launch

def _tmap_rows(t: torch.Tensor, rows: int = 128) -> ctypes.Array:
  """Token tiles of a bf16 [n, 4096] tensor: `rows` x 64 per box, 128B swizzle (the wgmma B layout)."""
  # data type 9 = BFLOAT16, swizzle 3 = 128B
  return tensor_map(t, 9, (KD, t.shape[0]), (t.stride(0) * 2,), (64, rows), 3)

def _fin_ctas(sms: int) -> int:
  """Persistent grid of moe_final_c: SMs x its resident CTAs (256 threads), even (a CTA keeps its half)."""
  c = sms * _KERNELS.occupancy(FIN_NAME, 0, 256)
  return c - (c & 1)

# _BITS_N8[i][b] = bit of the packed 32-bit word holding bit b of code a_i (dec8's layout)
_BITS_N8 = (
  (6, 7, 8, 15),
  (22, 23, 24, 31),
  (28, 29, 30, 5),
  (12, 13, 14, 21),
  (4, 0, 1, 3),
  (20, 16, 17, 19),
  (25, 26, 27, 2),
  (9, 10, 11, 18),
)

def _row_perm(device) -> torch.Tensor:
  """Gate/up row order (each half): a row's index is its feature's place in the down GEMM's fragment K order, where the gate/up GEMM stores it."""
  t = torch.arange(KD // 16, device=device)[:, None]
  r = torch.arange(16, device=device)[None, :]
  f = (64 * (t >> 2) + 16 * ((r & 7) >> 1) + 4 * (t & 3) + 2 * (r >> 3) + (r & 1)).reshape(-1)
  return torch.cat([f, f + KD])

def _pack_codes(w: torch.Tensor) -> torch.Tensor:
  """uint8 [N, K/2] (low nibble = even k) -> uint8 [N/16, 64, 32, 16]: per (16-row tile, 64-wide K step) the m16n8k16 A fragments, bits placed per _BITS_N8."""
  n = w.shape[0]
  codes = torch.stack((w & 0xF, w >> 4), -1).reshape(n, KD)
  c = codes.view(n // 16, 2, 8, 64, 4, 4, 4).to(torch.int64)
  hv = ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3))
  word = torch.zeros_like(c[:, 0, ..., 0])
  for (h, v), bits in zip(hv, _BITS_N8):
    for b, bit in enumerate(bits):
      word |= ((c[:, h, ..., v] >> b) & 1) << bit
  by = torch.stack([((word >> (8 * i)) & 0xFF).to(torch.uint8) for i in range(4)], -1)
  return by.permute(0, 2, 1, 3, 4, 5).contiguous().view(n // 16, 64, 32, 16)

def _pack_scales(sf: torch.Tensor, mode: int) -> torch.Tensor:
  """float8_e4m3fn [N, 256] -> uint8 [pairs, 64, 32, 4]: per (tile pair, 64-wide K step). Pairs: (t, 256 + t) gate/up, (2t, 2t + 1) down."""
  n = sf.shape[0]
  s = sf.view(torch.uint8).view(n // 16, 2, 8, 64, 4)
  if mode == 1:
    s = s.view(2, n // 32, 2, 8, 64, 4)
  else:
    s = s.view(n // 32, 2, 2, 8, 64, 4).transpose(0, 1)
  return s.permute(1, 4, 3, 5, 0, 2).contiguous().view(n // 32, 64, 32, 4)

def prepare(weights: Weights) -> dict:
  """Pack this GPU's expert weights, encode their tensor maps, compile the kernels: one layer's state."""
  n = N_LOCAL
  dev = weights["w13"].device
  pm = _row_perm(dev)
  # the kernels' integer scale conversion (FASTS) is exact for positive normal E4M3: sign 0, exponent 1..15, not NaN 0x7F
  fast = all(
    bool(((b & 0x80) == 0).all() and ((b & 0x78) != 0).all() and (b != 0x7F).all())
    for b in (
      weights["w13_sf"][:n].view(torch.uint8),
      weights["w2_sf"][:n].view(torch.uint8),
    )
  )
  state = {
    "w13p8": torch.stack([_pack_codes(weights["w13"][e][pm]) for e in range(n)]),
    "s13p": torch.stack(
      [_pack_scales(weights["w13_sf"][e][pm], 1) for e in range(n)]
    ),
    "gs13": weights["w13_gs"][:n].float().contiguous(),
    "w2n8": torch.stack([_pack_codes(weights["w2"][e]) for e in range(n)]),
    "s2": torch.stack([_pack_scales(weights["w2_sf"][e], 2) for e in range(n)]),
    "gs2": weights["w2_gs"][:n].float().contiguous(),
    # BF16(1 + w), as SGLang computes the norm weight
    "nw1": (1.0 + weights["post_norm_w"].float()).to(torch.bfloat16).contiguous(),
    # routing's last-CTA counter (the kernels reset it)
    "ticket": torch.zeros(1, dtype=torch.int32, device=dev),
    "fast": fast,
  }
  # tensor maps (uint16) over codes and scales; a box = one K step of 8 or 16 tiles, or of 8 pairs
  for codes, scales, tiles, box_tiles in (
    ("w13p8", "s13p", 512, 8),
    ("w2n8", "s2", 256, 16),
  ):
    state["tm_" + codes] = tensor_map(state[codes], 1, (256, NSTEP, N_LOCAL * tiles), (512, 512 * NSTEP), (256, 1, box_tiles), 0)
    state["tm_" + scales] = tensor_map(state[scales], 1, (64, NSTEP, N_LOCAL * tiles // 2), (128, 128 * NSTEP), (64, 1, 8), 0)
  for mode in (1, 2):
    _KERNELS.get(_wgt_name(mode, fast, False), WGT_SMEM)
    _KERNELS.get(_wgt_name(mode, fast, True), WGT_SMEM)
    _KERNELS.get(_wgs_name(mode, fast), WGS_SMEM[mode])
  for name in ("moe_xgather", "moe_prep_a2", "moe_prep_b"):
    _KERNELS.get(name)
  # compiles FIN_NAME
  _fin_ctas(torch.cuda.get_device_properties(dev).multi_processor_count)
  torch.cuda.synchronize()
  return state

def route_prep(topk_ids: torch.Tensor, topk_weights: torch.Tensor, local_start: int, state: dict) -> dict:
  """Routing only (no hidden states), so it can run early on a side stream."""
  ids = topk_ids.contiguous()
  m = ids.shape[0]
  p = m * 8
  max_units = N_LOCAL + (p + UNIT_TOKENS - 1) // UNIT_TOKENS
  dev = ids.device
  iw = torch.empty(4 * max_units + 1 + 2 * p, dtype=torch.int32, device=dev)
  o = 3 * max_units
  units, nunits, done = iw[:o], iw[o : o + 1], iw[o + 1 : o + 1 + max_units]
  stok, pos = (iw[o + 1 + max_units : o + 1 + max_units + p], iw[o + 1 + max_units + p :])
  iw2 = torch.empty(o + 2, dtype=torch.int32, device=dev)
  units2, nunits2 = iw2[:o], iw2[o:]
  sumsq = torch.empty(p, dtype=torch.float32, device=dev)
  a2p = p >= A2P_MIN_PAIRS
  nb = -(-p // (A2P_PAIRS if a2p else PREP_PAIRS))
  ccnt = torch.empty(nb * 32, dtype=torch.int32, device=dev)
  _launch(
    "moe_prep_a2p" if a2p else "moe_prep_a2",
    (nb, 1, 1),
    (1024, 1, 1),
    [
      ids, p, local_start, None, UNIT_TOKENS,
      units, nunits, pos, sumsq, done,
      max_units, ccnt, state["ticket"], units2, nunits2,
    ],
  )
  _launch("moe_prep_b1k" if a2p else "moe_prep_b", (nb, 1, 1), (1024, 1, 1), [ids, p, local_start, None, ccnt, stok, pos], pdl=True)
  return {
    "m": m,
    "max_units": max_units,
    "units2": units2,
    "nunits2": nunits2,
    "pos": pos,
    "stok": stok,  # the token of each xg row (the share's unit pull)
    "sumsq": sumsq,
    "done": done,
    "tw": topk_weights.contiguous(),
  }

def experts(x: torch.Tensor, prep: dict, state: dict) -> torch.Tensor:
  """Gather, gate/up and down GEMMs and the weighted norm-sum for prep's routes: bfloat16 [T, 4096]."""
  x = x.contiguous()
  m, max_units, fast = prep["m"], prep["max_units"], state["fast"]
  p = m * 8
  dev = x.device
  sms = torch.cuda.get_device_properties(dev).multi_processor_count
  xg = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
  _launch("moe_xgather", (min((p + 7) // 8, 8 * sms), 1, 1), (256, 1, 1), [x, prep["pos"], p, xg], pdl=True)
  inter = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
  y = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
  out = torch.empty((m, KD), dtype=torch.bfloat16, device=dev)
  for mode, codes, scales, gs, xin, items in (
    (1, "tm_w13p8", "tm_s13p", "gs13", xg, 32),
    (2, "tm_w2n8", "tm_s2", "gs2", inter, 16),
  ):
    args = [
      _tmap_rows(xin), _tmap_rows(xin, 64), _tmap_rows(xin, 32),
      state[codes], state[scales], state[gs],
      prep["units2"], prep["nunits2"],
      inter, y, prep["sumsq"], state["nw1"], prep["done"],
    ]
    _launch(_wgt_name(mode, fast, m >= N48_MIN), (min(max_units * items, sms), 1, 1), (384, 1, 1), args, WGT_SMEM, pdl=True)
    _launch(_wgs_name(mode, fast), (min(max_units * items, WGS_CTAS[mode] * sms), 1, 1), (384, 1, 1), args, WGS_SMEM[mode], pdl=True)
  _launch(
    FIN_NAME,
    (min(2 * m, _fin_ctas(sms)), 1, 1),
    (256, 1, 1),
    [y, prep["pos"], prep["tw"], prep["sumsq"], state["nw1"], out, 2 * m],
    pdl=True,
  )
  return out
