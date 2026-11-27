# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0.
# Derived from https://github.com/vjeux/okc-2026 (commit f35a41ee1c13).
# Copyright 2026 vjeux. Modified for SGLang serving integration, 2026.
# See http://www.apache.org/licenses/LICENSE-2.0
"""FP8 prefill attention for Muse Spark's full-attention layers (SM90), in place of FA3's plain-prefill call.

Same operands and arithmetic as FA3 (E4M3 Q.K^T, FP32 accumulation, P = exp2(s c - (m c - 8)) rounded to E4M3), except
that l sums the rounded P: a common row scale the per-head RMSNorm after it cancels. Outside the tested contract
(_eligible) it returns None and FA3 runs.
"""

import logging

import torch

from sglang.srt.layers.muse_spark_switches import MUSE_SPARK_PREFILL_ATTN
from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_full_prefill_graph

logger = logging.getLogger(__name__)

TILE_KEYS = 128
TILE_BYTES = (8192, 9216)  # K tile (128 x 64), V^T tile (72 x 128), E4M3
Q_BLOCK = 24  # query tokens per CTA
MAX_REQS = 64  # per call (each CTA scans the earlier requests)
LOG2E = 1.4426950408889634
RAW_TOL = 0.08  # self-check rel. L2 to FP32 (rounded-P denominator: row scale <= 2^-4)
STATS = {}  # try_attend outcomes: "ok" or why FA3 ran

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__

namespace msp_pf {
constexpr int NK = 128;
constexpr int TILE_K = NK * 64;
constexpr int TILE_V = 72 * NK;         // V^T: 64 dims, ones row (denominator), 7 zero rows
constexpr int STAGE = TILE_K + TILE_V;  // 1024-aligned
constexpr int ASTAGES = 8;
constexpr int NWG = 3;                  // consumer warpgroups (8 tokens x 8 heads each)
constexpr int QBT = 8 * NWG;
constexpr int RR_HAND = 24;             // exps before the next warpgroup's softmax turn opens
constexpr int SMEM = 1024 + 1024 + 4096 * NWG + ASTAGES * STAGE;
#define POFF 8.f                        // P = 2^8 at the row maximum, as FA3

struct Args {
  const uint8_t* q;     // [T, 16, 64] e4m3
  uint8_t* kt;          // staged K tiles: (b, h, t) at 2 * base(b) + h * nt(b) + t
  uint8_t* vt;
  const int* seqs;      // [B] keys per request (cached prefix + new)
  const int* cuq;       // [B + 1] query row offsets
  __nv_bfloat16* out;   // [T, 16, 64]: O / l
  int* cnt;             // launch counter
  int window, cap;      // cap: tiles kt / vt hold
  int zero;             // 0: first QK step's scale-d, opaque to the compiler
  float c;              // softmax scale * log2(e)
};

struct Req { int row0, L, first, nk, nt, base; };
// rows [row0, +L), keys [first, +nk), nt tiles per kv head from tile 2 * base
DEVI Req req_of(const Args& p, int b) {
  Req r{0, 0, 0, 0, 0, 0};
  for (int j = 0; j <= b; ++j) {
    const int S = p.seqs[j], L = p.cuq[j + 1] - p.cuq[j];
    const int first = p.window ? max(0, S - L - p.window + 1) : 0;
    const int nt = (S - first + NK - 1) / NK;
    if (j < b) {
      r.base += nt;
    } else {
      r.row0 = p.cuq[j]; r.L = L; r.first = first; r.nk = S - first; r.nt = nt;
    }
  }
  return r;
}

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint32_t bar, uint32_t n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(n) : "memory"); }
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nWAIT_%=:\nmbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n@!P1 bra WAIT_%=;\n}\n"
               ::"r"(bar), "r"(parity) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
DEVI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
template <int N> DEVI void fence_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
template <int N> DEVI void fence_u(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");
}
// wgmma descriptors, K-major, 64B / 128B swizzle
DEVI uint64_t desc_sw64(uint32_t a) { return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62); }
DEVI uint64_t desc_sw128(uint32_t a) { return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62); }

#define D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define D16(i) D4(i), D4(i + 4), D4(i + 8), D4(i + 12)
#define R0_31 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, " \
              "%24, %25, %26, %27, %28, %29, %30, %31"
// S (64 x 128, FP32) += Q . K^T (E4M3, smem)
DEVI void wgmma_qk(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {" R0_31 ", %32, %33, %34, %35, %36, %37, %38, %39, "
               "%40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, "
               "%61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
               : D16(0), D16(16), D16(32), D16(48)
               : "l"(da), "l"(db), "r"(scale_d));
}
// O (64 dims + denominator, FP32) += P (E4M3, registers) . V
DEVI void wgmma_pv(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {" R0_31 ", %32, %33, %34, %35}, "
               "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
               : D16(0), D16(16), D4(32)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}

DEVI uint32_t pack_e4m3x4(float p0, float p1, float p2, float p3) {  // round to nearest even, saturating
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(p1), "f"(p0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(p3), "f"(p2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

// grid (tiles, 1, B): one 128-key tile, both kv heads. V^T keys are permuted per 32-key chunk so the QK^T accumulators
// are the P.V A operand; the ones row sums P. Keys past the request's end are zero.
__global__ void __launch_bounds__(256) stage_kernel(Args p, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                    const int* __restrict__ page_table, int ldpt) {
  const int tile = blockIdx.x, b = blockIdx.z;
  const Req rq = req_of(p, b);
  if (tile >= rq.nt || 2 * (rq.base + rq.nt) > p.cap) return;
  constexpr int VP = 68;
  __shared__ __align__(16) uint8_t vs[2][NK * VP];
  for (int i = threadIdx.x; i < NK * 8; i += 256) {  // 128 keys x 8 x 16 B (chunks 0-3: head 0)
    const int r = i >> 3, c8 = i & 7, h = c8 >> 2, c = c8 & 3;
    const int j = tile * NK + r;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < rq.nk) {  // page size 1: the page table holds cache rows
      const long row = (long)page_table[(long)b * ldpt + rq.first + j];
      kv = *reinterpret_cast<const uint4*>(kc + row * 128 + c8 * 16);
      vv = *reinterpret_cast<const uint4*>(vc + row * 128 + c8 * 16);
    }
    uint8_t* ko = p.kt + ((size_t)(2 * rq.base + h * rq.nt) + tile) * TILE_K;
    *reinterpret_cast<uint4*>(ko + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;
    uint32_t* vw = reinterpret_cast<uint32_t*>(vs[h] + r * VP + c * 16);
    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;
  }
  __syncthreads();
  // V^T by 4x4 byte transposes in registers
  const int h = threadIdx.x >> 7, dg = (threadIdx.x >> 3) & 15, cc = threadIdx.x & 7;
  const int d0 = 4 * dg, kb = (cc >> 1) * 32 + (cc & 1) * 16;
  uint32_t w[4][4];  // [dim][word]
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t* r0 = reinterpret_cast<const uint32_t*>(vs[h] + (kb + 2 * q) * VP + d0);
    const uint32_t a0 = r0[0], a1 = r0[VP / 4], a2 = r0[8 * VP / 4], a3 = r0[9 * VP / 4];  // keys 2q, 2q+1, 2q+8, 2q+9
    const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a2, a3, 0x5140);
    const uint32_t t2 = __byte_perm(a0, a1, 0x7362), t3 = __byte_perm(a2, a3, 0x7362);
    w[0][q] = __byte_perm(t0, t1, 0x5410);
    w[1][q] = __byte_perm(t0, t1, 0x7632);
    w[2][q] = __byte_perm(t2, t3, 0x5410);
    w[3][q] = __byte_perm(t2, t3, 0x7632);
  }
  uint8_t* vo = p.vt + ((size_t)(2 * rq.base + h * rq.nt) + tile) * TILE_V;
#pragma unroll
  for (int dd = 0; dd < 4; ++dd) {
    const int d = d0 + dd;
    *reinterpret_cast<uint4*>(vo + d * 128 + ((cc ^ (d & 7)) << 4)) = make_uint4(w[dd][0], w[dd][1], w[dd][2], w[dd][3]);
  }
  if (threadIdx.x < 128) {  // ones row (d = 64) and 7 zero rows
    const int hh = threadIdx.x >> 6, dr = 64 + ((threadIdx.x >> 3) & 7), c2 = threadIdx.x & 7;
    const uint32_t one = dr == 64 ? 0x38383838u : 0u;  // e4m3 1.0
    uint8_t* vo2 = p.vt + ((size_t)(2 * rq.base + hh * rq.nt) + tile) * TILE_V;
    *reinterpret_cast<uint4*>(vo2 + dr * 128 + ((c2 ^ (dr & 7)) << 4)) = make_uint4(one, one, one, one);
  }
}

struct State {
  float o[36];  // O; column 64: the denominator
  float mA, mB;
};
struct Ctx {
  const Args& p;
  uint32_t bars;
  int wg, lane, t4;
  int kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last, t_begin, t_end;
  uint64_t dq, dk0, dv0;  // this warpgroup's Q, ring stage 0's K / V
};
// ring stage and phase of tile t (stage 0 holds t_begin)
DEVI int ring_stage(const Ctx& cx, int t) { return (int)((uint32_t)(t - cx.t_begin) & (uint32_t)(ASTAGES - 1)); }
DEVI uint32_t ring_phase(const Ctx& cx, int t) { return ((uint32_t)(t - cx.t_begin) >> 3) & 1u; }

DEVI void issue_qk(const Ctx& cx, float* sacc, int stage) {
  const uint64_t dk = cx.dk0 + (uint64_t)((uint32_t)stage * (uint32_t)(STAGE >> 4));
  fence_f<64>(sacc);
  wg_fence();
  wgmma_qk(sacc, cx.dq, dk, cx.p.zero);
  wgmma_qk(sacc, cx.dq + 2, dk + 2, 1);
  wg_commit();
  fence_f<64>(sacc);
}
DEVI void issue_pv(const Ctx& cx, float* o, uint32_t (&pa)[4][4], int stage) {
  const uint64_t dv = cx.dv0 + (uint64_t)((uint32_t)stage * (uint32_t)(STAGE >> 4));
  fence_u<16>(&pa[0][0]);
  fence_f<36>(o);
  wg_fence();
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) wgmma_pv(o, pa[cc], dv + 2 * cc, 1);
  wg_commit();
  fence_f<36>(o);
}

// Online softmax of one tile; warpgroups take turns on the exp2 units (named barriers 4..4+NWG-1).
template <bool MASK>
DEVI void softmax_tile(const Ctx& cx, State& st, float* sacc, int k0, uint32_t (&pa)[4][4], float& scA, float& scB) {
  if constexpr (MASK) {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int key = k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1);
      const bool bad = (i & 2) ? (key > cx.kmaxB || key < cx.kminB) : (key > cx.kmaxA || key < cx.kminA);
      if (bad) sacc[i] = -INFINITY;
    }
  }
  const float c = cx.p.c;
#define MX4(o) fmaxf(fmaxf(sacc[(o)], sacc[(o) + 1]), fmaxf(sacc[(o) + 4], sacc[(o) + 5]))
  const float a0 = fmaxf(MX4(0), MX4(8)), a1 = fmaxf(MX4(16), MX4(24)), a2 = fmaxf(MX4(32), MX4(40)), a3 = fmaxf(MX4(48), MX4(56));
  const float b0 = fmaxf(MX4(2), MX4(10)), b1 = fmaxf(MX4(18), MX4(26)), b2 = fmaxf(MX4(34), MX4(42)), b3 = fmaxf(MX4(50), MX4(58));
#undef MX4
  float tmA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), tmB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  float nmA = st.mA, nmB = st.mB;
  scA = 1.f; scB = 1.f;
  // exact skip: no row maximum grew (rescale 1)
  if (__any_sync(0xffffffffu, (tmA > st.mA) || (tmB > st.mB))) {
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = exp2f((st.mA - nmA) * c); scB = exp2f((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = nmA * c - POFF, offB = nmB * c - POFF;
  bar_sync(4 + cx.wg, 256);  // my turn
  fence_f<64>(sacc);
#pragma unroll
  for (int i = 0; i < RR_HAND; ++i) sacc[i] = exp2f(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
  fence_f<RR_HAND>(sacc);
  bar_arrive(4 + (cx.wg + 1 == NWG ? 0 : cx.wg + 1), 256);  // next turn overlaps my remaining exps
#pragma unroll
  for (int i = RR_HAND; i < 64; ++i) sacc[i] = exp2f(fmaf(sacc[i], c, (i & 2) ? -offB : -offA));
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const float* x = sacc + 16 * cc;
    pa[cc][0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[cc][1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[cc][2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[cc][3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}
DEVI void softmax_at(const Ctx& cx, State& st, float* sacc, int t, uint32_t (&pa)[4][4], float& scA, float& scB) {
  const int k0 = t * NK;
  if ((k0 + NK - 1 > cx.nk - cx.L + cx.q_first) || (cx.p.window && k0 < cx.nk - cx.L + cx.q_last - cx.p.window + 1))
    softmax_tile<true>(cx, st, sacc, k0, pa, scA, scB);
  else
    softmax_tile<false>(cx, st, sacc, k0, pa, scA, scB);
}
DEVI void rescale_o(State& st, float scA, float scB) {
  if (!__all_sync(0xffffffffu, scA == 1.f && scB == 1.f)) {
#pragma unroll
    for (int jj = 0; jj < 9; ++jj) {
      st.o[4 * jj] *= scA; st.o[4 * jj + 1] *= scA;
      st.o[4 * jj + 2] *= scB; st.o[4 * jj + 3] *= scB;
    }
  }
}
DEVI void release_stage(const Ctx& cx, int stage) {
  __syncwarp();
  if (cx.lane == 0) mbar_arrive(cx.bars + 8 * ASTAGES + 8 * stage);
}
// QK(t) with P.V(t-1), softmax(t) while P.V(t-1) drains; two P register sets alternate
DEVI void pipe_step(const Ctx& cx, State& st, float* sacc, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  const int s = ring_stage(cx, t), sp = ring_stage(cx, t - 1);
  mbar_wait(cx.bars + 8 * s, ring_phase(cx, t));
  issue_qk(cx, sacc, s);
  issue_pv(cx, st.o, pin, sp);
  wg_wait<1>();  // QK(t) done, P.V(t-1) may run
  float scA, scB;
  softmax_at(cx, st, sacc, t, pout, scA, scB);
  wg_wait<0>();  // P.V(t-1) done
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sp);
  rescale_o(st, scA, scB);
}
DEVI void pipe_last(const Ctx& cx, State& st, uint32_t (&pin)[4][4]) {
  const int sl = ring_stage(cx, cx.t_end);
  issue_pv(cx, st.o, pin, sl);
  wg_wait<0>();
  fence_u<16>(&pin[0][0]);
  fence_f<36>(st.o);
  release_stage(cx, sl);
}
DEVI void attn_pipe(const Ctx& cx, State& st, float* sacc) {
  const int tb = cx.t_begin, te = cx.t_end;
  if (tb > te) return;
  uint32_t p0[4][4], p1[4][4];
  {
    const int s = ring_stage(cx, tb);
    mbar_wait(cx.bars + 8 * s, ring_phase(cx, tb));
    issue_qk(cx, sacc, s);
    wg_wait<0>();
    float scA, scB;
    softmax_at(cx, st, sacc, tb, p0, scA, scB);  // O is zero: no rescale
  }
  int t = tb + 1;
  for (; t + 1 <= te; t += 2) {
    pipe_step(cx, st, sacc, t, p0, p1);
    pipe_step(cx, st, sacc, t + 1, p1, p0);
  }
  if (t <= te) {
    pipe_step(cx, st, sacc, t, p0, p1);
    pipe_last(cx, st, p1);
  } else {
    pipe_last(cx, st, p0);
  }
}

// grid (query blocks, 2 kv heads, B): QBT tokens x 8 query heads. Warpgroup 0 fills the ring, 1..NWG compute.
__global__ void __launch_bounds__(128 * (NWG + 1), 1) attn_kernel(Args p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* base = smem_raw + (((raw + 1023) & ~1023u) - raw);
  const uint32_t bars = smem_u32(base);  // full[ASTAGES], empty[ASTAGES]
  uint8_t* qs = base + 1024;
  uint8_t* ring = qs + 4096 * NWG;
  const int h = blockIdx.y, b = blockIdx.z;
  if ((blockIdx.x | h | b) == 0 && threadIdx.x == 0) atomicAdd(p.cnt, 1);
  const Req rq = req_of(p, b);
  const int L = rq.L, nk = rq.nk, nqb = (L + QBT - 1) / QBT;
  if ((int)blockIdx.x >= nqb || 2 * (rq.base + rq.nt) > p.cap) return;
  const int qb = nqb - 1 - blockIdx.x;  // heaviest (latest) query blocks first
  const int q_first = qb * QBT;
  const int q_last = min(q_first + QBT - 1, L - 1);
  const int kmax_last = nk - L + q_last;
  const int kmin_first = p.window ? max(0, nk - L + q_first - p.window + 1) : 0;
  const int t_begin = kmin_first / NK, t_end = kmax_last / NK;
  const size_t tb0 = (size_t)(2 * rq.base + h * rq.nt);
  if (threadIdx.x == 0) {
    for (int s = 0; s < ASTAGES; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * ASTAGES + 8 * s, 4 * NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 128) {  // producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (threadIdx.x == 0) {
      int s = 0;
      uint32_t ph = 0;
      for (int t = t_begin; t <= t_end; ++t) {
        mbar_wait(bars + 8 * ASTAGES + 8 * s, ph ^ 1);
        const uint32_t full = bars + 8 * s;
        mbar_expect_tx(full, STAGE);
        const uint32_t dst = smem_u32(ring + s * STAGE);
        bulk_g2s(dst, p.kt + (tb0 + t) * TILE_K, TILE_K, full);
        bulk_g2s(dst + TILE_K, p.vt + (tb0 + t) * TILE_V, TILE_V, full);
        if (++s == ASTAGES) { s = 0; ph ^= 1; }
      }
    }
    return;
  }
  // consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  for (int i = ctid; i < 64 * NWG * 4; i += 128 * NWG) {  // Q row r = (token q_first + r/8, head 8h + r%8)
    const int r = i >> 2, c = i & 3;
    const int tok = q_first + (r >> 3);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < L) v = *reinterpret_cast<const uint4*>(p.q + (((size_t)rq.row0 + tok) * 16 + 8 * h + (r & 7)) * 64 + c * 16);
    *reinterpret_cast<uint4*>(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_sync(1, 128 * NWG);
  // rows A = (token q_first + 8wg + 2w, head g), B = next token
  const int tokA = q_first + 8 * wg + 2 * w, tokB = tokA + 1;
  const int kmaxA = nk - L + tokA, kmaxB = nk - L + tokB;
  const int kminA = p.window ? kmaxA - p.window + 1 : -1, kminB = p.window ? kmaxB - p.window + 1 : -1;
  State st;
#pragma unroll
  for (int i = 0; i < 36; ++i) st.o[i] = 0.f;
  st.mA = -1e30f; st.mB = -1e30f;
  const int wgu = __shfl_sync(0xffffffffu, wg, 0);  // warp-uniform: descriptors stay on the uniform datapath
  Ctx cx{p, bars, wg, lane, t4, kmaxA, kmaxB, kminA, kminB, nk, L, q_first, q_last,
         __shfl_sync(0xffffffffu, t_begin, 0), __shfl_sync(0xffffffffu, t_end, 0),
         desc_sw64(smem_u32(qs + wgu * 64 * 64)), desc_sw64(smem_u32(ring)), desc_sw128(smem_u32(ring + TILE_K))};
  float s0[64];
  if (wg == NWG - 1 && t_begin <= t_end) bar_arrive(4, 256);  // warpgroup 0 takes the first turn
  attn_pipe(cx, st, s0);
  float* o = st.o;
  // the denominator (column 64) is in each quad's t4 == 0 lane
  const float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  const int head = 8 * h + g;
  // O / l in BF16, FA3's output
  const float iA = 1.f / lA, iB = 1.f / lB;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int tok = half ? tokB : tokA;
    if (tok >= L) continue;
    const size_t trow = (size_t)rq.row0 + tok;
    const float il = half ? iB : iA;
    __nv_bfloat16* op = p.out + trow * 1024 + head * 64;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj)
      *reinterpret_cast<__nv_bfloat162*>(op + 8 * jj + 2 * t4) =
          __floats2bfloat162_rn(o[4 * jj + 2 * half] * il, o[4 * jj + 2 * half + 1] * il);
  }
}
}  // namespace msp_pf

// kt / vt: staging scratch; ntk / nqb: grid bounds. Returns the launch error.
int64_t run(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seqs,
            torch::Tensor cuq, torch::Tensor out, torch::Tensor kt, torch::Tensor vt, torch::Tensor cnt, int64_t ntk,
            int64_t nqb, int64_t window, double c) {
  using namespace msp_pf;
  Args a;
  a.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  a.kt = reinterpret_cast<uint8_t*>(kt.data_ptr());
  a.vt = reinterpret_cast<uint8_t*>(vt.data_ptr());
  a.seqs = seqs.data_ptr<int>();
  a.cuq = cuq.data_ptr<int>();
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.cnt = cnt.data_ptr<int>();
  a.window = (int)window;
  const int64_t ck = kt.numel() / TILE_K, cv = vt.numel() / TILE_V;
  a.cap = (int)(ck < cv ? ck : cv);
  a.zero = 0;
  a.c = (float)c;
  const unsigned B = (unsigned)seqs.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  stage_kernel<<<dim3((unsigned)ntk, 1, B), 256, 0, stream>>>(a, reinterpret_cast<const uint8_t*>(kc.data_ptr()),
      reinterpret_cast<const uint8_t*>(vc.data_ptr()), page_table.data_ptr<int>(), (int)page_table.stride(0));
  attn_kernel<<<dim3((unsigned)nqb, 2, B), 128 * (NWG + 1), SMEM, stream>>>(a);
  return (int64_t)cudaGetLastError();
}
"""

CPP_SRC = """
int64_t run(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seqs,
            torch::Tensor cuq, torch::Tensor out, torch::Tensor kt, torch::Tensor vt, torch::Tensor cnt, int64_t ntk,
            int64_t nqb, int64_t window, double c);
"""

_MOD = None  # the extension; False after a failed build or self-check (FA3 serves)
_SCRATCH = {}  # device -> (kt, vt, counter): shared by all layers, reserved before capture
_NUM_SMS = {}


def _build():
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="sglang_muse_spark_prefill_90a",
        cpp_sources=CPP_SRC,
        cuda_sources=CUDA_SRC,
        functions=["run"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
        verbose=False,
    )


def launch(q8, k_cache, v_cache, page_table, seqs, cuq, out, *, seq_lens, q_lens, scaling, window=0):
    """Stage and attend; seq_lens / q_lens (host copies) size the grids only."""
    kt, vt, cnt = _SCRATCH[str(q8.device)]
    ntk = max(-(-(min(s, n + window - 1) if window else s) // TILE_KEYS) for s, n in zip(seq_lens, q_lens))
    nqb = -(-max(q_lens) // Q_BLOCK)
    return _MOD.run(q8, k_cache, v_cache, page_table, seqs, cuq, out, kt, vt, cnt, ntk, nqb, window, scaling * LOG2E)


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def _rms(x):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)


def _self_check(device, scaling):
    """Ours and FA3 vs an FP32 reference on the same E4M3 bytes: two ragged requests, permuted page table, RoPE-like
    codes so a mask, row or head error moves a row by ~10%. (rel L2, worst RMSNormed row: ours, FA3) or None."""
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

    g = torch.Generator(device=device)
    g.manual_seed(7)
    fp8 = torch.float8_e4m3fn
    q_lens, seq_lens, W = [300, 77], [300, 2077], 2100
    T, rows = sum(q_lens), 2 * W + 64
    freq = 10000.0 ** (-torch.arange(32, device=device) / 32)

    def code(pos):
        a = pos.float()[:, None] * freq
        return torch.cat([a.cos(), a.sin()], -1)

    pt = torch.randperm(rows, generator=g, device=device)[: 2 * W].view(2, W).to(torch.int32)
    kc = torch.zeros(rows, 1, 2, 64, device=device)  # FA3's paged view, page size 1
    q = torch.empty(T, 16, 64, device=device)
    ref = torch.empty(T, 16, 64, device=device)
    vc = torch.randn(rows, 1, 2, 64, generator=g, device=device).to(fp8)
    for b, (L, S) in enumerate(zip(q_lens, seq_lens)):
        r0 = sum(q_lens[:b])
        kc[pt[b, :S].long()] = code(torch.arange(S, device=device))[:, None, None]
        pos = torch.arange(S - L, S, device=device)[:, None] - torch.arange(16, device=device)  # [L, 16]
        q[r0:r0 + L] = code(pos.reshape(-1)).view(L, 16, 64) * 3.3
    kc, q8 = kc.to(fp8), q.to(fp8)
    for b, (L, S) in enumerate(zip(q_lens, seq_lens)):  # causal FP32 reference
        r0, keys = sum(q_lens[:b]), pt[b, :S].long()
        s = torch.einsum("lhgd,shd->lhgs", q8[r0:r0 + L].float().view(L, 2, 8, 64), kc[keys, 0].float()) * scaling
        bad = torch.arange(S, device=device)[None] > torch.arange(S - L, S, device=device)[:, None]
        p = s.masked_fill(bad[:, None, None], float("-inf")).softmax(-1)
        ref[r0:r0 + L] = torch.einsum("lhgs,shd->lhgd", p, vc[keys, 0].float()).reshape(L, 16, 64)
    fa = flash_attn_with_kvcache(q=q8, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=torch.tensor(
        seq_lens, dtype=torch.int32, device=device), cu_seqlens_q=torch.tensor([0, q_lens[0], T], dtype=torch.int32,
        device=device), max_seqlen_q=max(q_lens), softmax_scale=scaling, causal=True, window_size=(-1, -1), ver=3)
    fa = fa[0] if isinstance(fa, tuple) else fa
    out = torch.empty((T, 16, 64), dtype=torch.bfloat16, device=device)
    if launch(q8, kc, vc, pt, torch.tensor(seq_lens, dtype=torch.int32, device=device), torch.tensor(
            [0, q_lens[0], T], dtype=torch.int32, device=device), out, seq_lens=seq_lens, q_lens=q_lens, scaling=scaling):
        return None
    if not bool(out.isfinite().all()):
        return 1e9, 1e9, 0.0
    worst = [float((_rms(x) - _rms(ref)).abs().amax()) for x in (out, fa)]
    return _rel(out, ref), *worst


def _capturing():
    """Would this call be captured (full prefill graph or a capturing stream)? The breakable eager break is not."""
    if is_in_full_prefill_graph() or torch.cuda.is_current_stream_capturing():
        return True
    try:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
            _is_stream_capturing,
        )

        return _is_stream_capturing(torch.cuda.current_stream())
    except Exception:  # no cuda-python: torch's answer stands
        return False


def backend_reason(backend, layer):
    """'' when this attention backend and layer are inside the tested contract, else the first failed check."""
    if backend.__class__.__name__ != "FlashAttentionBackend" or backend.fa_impl_ver != 3:
        return "backend"
    if backend.page_size != 1 or backend.kv_cache_dtype != torch.float8_e4m3fn:
        return "cache"
    if backend.use_mla or backend.topk > 1 or backend.local_attn_builder is not None or backend.fa_skip_kv_cache:
        return "mode"
    if getattr(backend, "kv_cache_is_mxfp8", False) or layer.logit_cap or layer.attn_type.name != "DECODER":
        return "layer"
    if layer.k_scale is not None or layer.v_scale is not None or layer.is_cross_attention:
        return "layer"
    return "window" if layer.sliding_window_size not in (None, -1) else ""


class MuseSparkPrefillAttention:
    """Plain-prefill attention for one Muse Spark full-attention layer (sliding-window layers keep FA3)."""

    def __init__(self, *, num_q_heads, num_kv_heads, head_dim, window, scaling):
        self.supported = (num_q_heads, num_kv_heads, head_dim, window) == (16, 2, 64, 0)
        self.scaling = scaling

    def prepare(self, *, device, max_context_len):
        """Build, self-check and reserve the shared staging scratch once, before graph capture."""
        global _MOD
        if not (MUSE_SPARK_PREFILL_ATTN and self.supported) or _MOD is False:
            return
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device.type != "cuda" or torch.version.cuda is None or torch.cuda.get_device_capability(device)[0] != 9:
            return
        key = str(device)
        if key in _SCRATCH:
            return
        try:
            if _MOD is None:
                _MOD = _build()
            tiles = 2 * -(-int(max_context_len) // TILE_KEYS)  # one request of the full context (both kv heads)
            _SCRATCH[key] = (*(torch.empty(tiles * n, dtype=torch.uint8, device=device) for n in TILE_BYTES),
                             torch.zeros(1, dtype=torch.int32, device=device))
            _NUM_SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count
            err = _self_check(device, self.scaling)
            # no worse than FA3 on its worst (row, head) beyond BF16 output rounding
            if err is None or not (err[0] < RAW_TOL and err[1] <= 1.5 * err[2] + 0.01):
                raise RuntimeError(f"self-check error {err}")
            logger.info("Muse Spark prefill attention: on (self-check %.4f, worst row %.4f vs FA3 %.4f, %d tiles)", *err, tiles)
        except Exception:
            logger.exception("Muse Spark prefill attention: off; FA3 serves prefill")
            _SCRATCH.pop(key, None)
            _MOD = False

    def _eligible(self, fb, layer, backend, q, k_cache, v_cache, page_table, seqs, cuq, plain):
        """(seq_lens, q_lens) if inside the tested contract, else the reason FA3 runs."""
        if not (_MOD and self.supported):
            return "off"
        if not plain or getattr(fb.forward_mode, "name", None) != "EXTEND":
            return "mode"
        if _capturing():
            return "capture"  # a graph would freeze the host-derived grids: capture FA3
        why = backend_reason(backend, layer)
        if why:
            return why
        q_lens, seq_cpu = fb.extend_seq_lens_cpu, fb.seq_lens_cpu
        if q_lens is None or seq_cpu is None or not 0 < len(q_lens) <= MAX_REQS or len(seq_cpu) != len(q_lens):
            return "meta"
        seq_lens, q_lens = [int(s) for s in seq_cpu.tolist()], [int(n) for n in q_lens]
        B, T = len(q_lens), q.shape[0]
        if (
            sum(q_lens) != T
            or min(q_lens) < 1
            or any(n > s for n, s in zip(q_lens, seq_lens))
            or q.dtype != torch.float8_e4m3fn
            or q.numel() != T * 1024
            or page_table.dtype != torch.int32
            or page_table.dim() != 2
            or page_table.shape[0] != B
            or page_table.stride(1) != 1
            or page_table.shape[1] < max(seq_lens)  # the kernel reads entries j < S
            or seqs.dtype != torch.int32
            or tuple(seqs.shape) != (B,)
            or not seqs.is_contiguous()
            or cuq.dtype != torch.int32
            or tuple(cuq.shape) != (B + 1,)
            or not cuq.is_contiguous()
            or k_cache.dtype != torch.float8_e4m3fn
            or v_cache.dtype != k_cache.dtype
            or tuple(k_cache.shape[1:]) != (1, 2, 64)
            or tuple(v_cache.shape[1:]) != (1, 2, 64)
            or not (k_cache.is_contiguous() and v_cache.is_contiguous())
        ):
            return "shape"
        key = str(q.device)
        kt = _SCRATCH.get(key, (None,))[0]
        if kt is None or 2 * sum(-(-s // TILE_KEYS) for s in seq_lens) * TILE_BYTES[0] > kt.numel():
            return "scratch"
        # no key splits: the query blocks alone must fill two waves
        if 2 * sum(-(-n // Q_BLOCK) for n in q_lens) < 2 * _NUM_SMS[key]:
            return "waves"
        return seq_lens, q_lens

    def try_attend(self, fb, layer, backend, q, k_cache, v_cache, page_table, seqs, cuq, *, plain, out=None):
        """FA3's paged extend call: O / l [T, 16, 64] BF16 (in ``out`` if it fits), or None."""
        global _MOD
        try:
            meta = self._eligible(fb, layer, backend, q, k_cache, v_cache, page_table, seqs, cuq, plain)
            if isinstance(meta, str):
                return _count(meta, q, None)
            seq_lens, q_lens = meta
            T = q.shape[0]
            if out is None or out.dtype != torch.bfloat16 or tuple(out.shape) != (T, 16, 64) or not out.is_contiguous():
                out = torch.empty((T, 16, 64), dtype=torch.bfloat16, device=q.device)
            err = launch(q.contiguous().view(T, 16, 64), k_cache, v_cache, page_table, seqs, cuq, out,
                         seq_lens=seq_lens, q_lens=q_lens, scaling=layer.scaling)
        except Exception:  # outside the tested contract: FA3 from now on
            logger.exception("Muse Spark prefill attention: error; FA3 from now on")
            _MOD = False
            return _count("error", q, None)
        if err:  # nothing ran
            logger.error("Muse Spark prefill attention: launch error %d; FA3 from now on", err)
            _MOD = False
            return _count("error", q, None)
        return _count("ok", q, out)


def _count(what, q, out):
    """Count an outcome; log the first of each kind."""
    STATS[what] = STATS.get(what, 0) + 1
    if STATS[what] == 1:
        logger.info("Muse Spark prefill attention: first %s (%d query rows)", what if out is not None else "FA3: " + what, q.shape[0])
    return out
