# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Routed experts for decode and verify batches (NVFP4 weights, BF16 activations).

Three persistent kernel builds on one weight layout (``prepare_layer`` repacks each
expert's NVFP4 codes and FP8 scales into 576-byte tiles of 16 rows x 64 inputs):

* ``mma1`` (up to 8 tokens) and ``mma2`` (up to MMA2_MAX tokens): mma.sync kernels;
* ``wgmma`` (larger batches, up to MMAX tokens per launch): wgmma kernels with TMA
  weight loads, a cross-CTA sync and a dataflow combine of the expert outputs.

Each launch routes the batch to this rank's 32 experts, runs gate_up, SwiGLU and
down per expert with the weights dequantized in registers, applies the
post-expert RMSNorm and the routing weight and sums each token's routes. The
CUDA sources are Python %-templates (``%%`` is a literal percent sign).
"""

import torch
from cuda.bindings import driver as _cu

from sglang.srt.layers.muse_spark_hopper.kernels import nvrtc as _nv

# Layer shape: 32 local experts (256 over EP8), hidden and intermediate size 4096.
N_LOCAL = 32
D = 4096
# Per CTA: STAGES shared-memory pipeline stages of CAP bytes (weight tiles + activations);
# 4 x 54,272 B plus the routing tables fit in SM90's 227 KB of shared memory.
STAGES = 4
CAP = 54272
# NMAX tokens of one expert per pass; MMAX tokens per launch (5 passes of 64; larger batches
# take several launches; the 8 x MMAX routes of a launch live in shared memory, see _smem).
NMAX = 64
MMAX = 320
# NCW compute warps plus one producer warp.
NCW = 8
NTHREADS = 288
# 32-bit words per expert of the token bitmask (MMAX / 32) and shared bytes of routing info.
MW_MAX = 10
INFO_BYTES = 2304


def _smem(cfg):
    return cfg["STAGES"] * cfg["CAP"] + 8 * cfg["MMAX"] * 4 + 2 * 32 * cfg["MW_MAX"] * 4 + INFO_BYTES + 2 * cfg["STAGES"] * 8


_CFG_BIG = dict(STAGES=STAGES, CAP=CAP, MMAX=MMAX, MW_MAX=MW_MAX, CTAS=1)
_CFG_SMALL = dict(STAGES=2, CAP=CAP, MMAX=16, MW_MAX=1, CTAS=2)
_SMALL = ("mma1", "mma2")
XG_ROW_BYTES = 8192 + 16 * (4096 // 256)
NPMAX = (MMAX + NMAX - 1) // NMAX
# Work split (tuning constants of the kernels on SM90; none depends on the serving load):
# the last POOL_PCT % of the work units are handed out dynamically from batches of
# POOL_MIN_M tokens on (POOL_TAIL: size of the last units; MMA_* the same for the mma
# builds); experts with at least WG_MIN tokens use wgmma; NEQ is an expert's fixed cost in
# token units when balancing; experts with up to XDIRECT tokens read activations in place;
# ONE_UNITS: (gate_up, down) tiles per pool unit of mma1 (True) and mma2 (False).
POOL_PCT = 12
POOL_MIN_M = 64
POOL_TAIL = 8
WG_MIN = 17
NEQ = 48
MMA_POOL_PCT = 15
MMA_POOL_MIN_M = 9
# Launch with programmatic dependent launch (the kernel waits before reading its inputs).
PDL_ONE = True
ONE_UNITS = {True: (4, 2), False: (8, 4)}
XDIRECT = 8
# Token tiles of the two mma builds.
MMA_NT = (1, 2)

# CUDA text shared by both templates: types, layout constants, PTX helpers and FP4 dequantization.
_CU_PRELUDE = r'''
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

#define DEV __device__ __forceinline__

// NCW compute warps; STAGES shared-memory stages of CAP bytes; NMAX tokens per expert pass and MMAX per launch;
// weights in 576-byte groups (GRP), NGRP groups per 16-row tile; NTMAX: most 8-token tiles of one mma round.
#define NCW 8
#define STAGES %(STAGES)d
#define CAP %(CAP)d
#define NMAX %(NMAX)d
#define MMAX %(MMAX)d
#define MW_MAX %(MW_MAX)d
#define LISTMAX (8 * MMAX)
#define GRP 576
#define NGRP 64
#define PASS_BYTES (NMAX * (8192 + 256))
#define NPMAX %(NPMAX)d
#define NTMAX %(NTMAX)d

// Shared memory after the stages: route list, per-expert token bitmasks and their prefix counts, routing info, mbarriers.
#define LIST_OFF (STAGES * CAP)
#define MASK_OFF (LIST_OFF + LISTMAX * 4)
#define WPRE_OFF (MASK_OFF + 32 * MW_MAX * 4)
#define INFO_OFF (WPRE_OFF + 32 * MW_MAX * 4)
#define BAR_OFF (INFO_OFF + %(INFO_BYTES)d)

// Routing info (int offsets into INFO_OFF).
#define I_CNT 0
#define I_OFF 32
#define I_AE 65
#define I_AN 97
#define I_ANP 129
#define I_ASEG 161
#define I_ACB 193
#define I_ABASE 225
#define I_NACT 257
#define I_POS 258
#define I_EBASE 280
#define I_POOL0 314
#define I_ETOT 315
#define I_DESC 320
#define NDESC 8
#define I_GS 464
'''

_CU_HELPERS = r'''
DEV u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEV void mbar_init(u64* b, u32 c) { asm volatile("mbarrier.init.shared::cta.b64 [%%0], %%1;" :: "r"(smem_u32(b)), "r"(c) : "memory"); }
DEV void mbar_expect_tx(u64* b, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%%0], %%1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
DEV void mbar_arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%%0];" :: "r"(smem_u32(b)) : "memory"); }
DEV void mbar_wait(u64* b, u32 par) {
  asm volatile("{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%%0], %%1;\n\t"
               "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}" :: "r"(smem_u32(b)), "r"(par) : "memory");
}
DEV u64 pol_first() { u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %%0, 1.0;" : "=l"(p)); return p; }
DEV u64 pol_last() { u64 p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %%0, 1.0;" : "=l"(p)); return p; }
DEV void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%%0], [%%1], %%2, [%%3], %%4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEV void fence_rel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV u32 prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %%0, %%1, %%2, %%3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
// c plus zero (gridDim.x < 2^24): hides the constant from the compiler so that a multiply by it stays one IMAD.
DEV u32 opaque(u32 c) { return c + (gridDim.x >> 24); }
// Scale code (two FP8-derived bytes) to a pair of BF16 scales: v * 16 + 0x7600 per half.
DEV u32 scl_bf(u32 v) {
  u32 r;
  asm("mad.lo.u32 %%0, %%1, %%2, %%3;" : "=r"(r) : "r"(v), "r"(opaque(16u)), "r"(0x76007600u));
  return r;
}
DEV u32 hmul2(u32 a, u32 b) { u32 r; asm("mul.rn.bf16x2 %%0, %%1, %%2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV void mma16816(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV u16 f2bf(float v) { u16 r; asm("cvt.rn.bf16.f32 %%0, %%1;" : "=h"(r) : "f"(v)); return r; }
DEV u32 f2bf2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %%0, %%1, %%2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEV float bfr(float v) { return __uint_as_float(((u32)f2bf(v)) << 16); }
DEV float mepi(float acc, float sc) { return bfr(bfr(acc) * sc); }
DEV float swiglu(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }
DEV u32 ld_acquire(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %%0, [%%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV float4 ldcg_f4(const float4* p) {
  float4 v; asm volatile("ld.global.cg.v4.f32 {%%0,%%1,%%2,%%3}, [%%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v;
}

DEV u32 rotr_sh(u32 w, int n) { return __funnelshift_r(w, w, n); }
// Dequantize one 32-bit word of FP4 codes into four BF16x2 MMA operands scaled by sg (rows 0-7) and sg8 (rows 8-15).
DEV void dq(u32 w, u32 sg, u32 sg8, u32 (&a)[4]) {
  u32 r0 = w & 0x81C081C0u;
  u32 r1 = rotr_sh(w, 3) & 0x81C081C0u;
  u32 r2 = ((w & 0x001B001Bu) * 0x4108u) & 0x81C081C0u;
  u32 r3 = rotr_sh(w, 6) & 0x81C081C0u;
  a[0] = hmul2(r0, sg); a[1] = hmul2(r1, sg8); a[2] = hmul2(r2, sg); a[3] = hmul2(r3, sg8);
}
DEV u32 imul(u32 a, u32 b) { u32 r; asm("mul.lo.u32 %%0, %%1, %%2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
// dq with the multiplier 0x4108 passed in as opaque(0x4108u), so the compiler emits one IMAD for it.
DEV void dqk(u32 w, u32 sg, u32 sg8, u32 (&a)[4], u32 mul) {
  u32 r0 = w & 0x81C081C0u;
  u32 r1 = rotr_sh(w, 3) & 0x81C081C0u;
  u32 r2 = imul(w & 0x001B001Bu, mul) & 0x81C081C0u;
  u32 r3 = rotr_sh(w, 6) & 0x81C081C0u;
  a[0] = hmul2(r0, sg); a[1] = hmul2(r1, sg8); a[2] = hmul2(r2, sg); a[3] = hmul2(r3, sg8);
}

// A routed position: active expert slot, tile, pass.
struct Pos { int a, l, p; };
'''

# The mma.sync tile loops (also used by the wgmma build for experts below WG_MIN tokens) and the grid barrier.
_CU_TILES = r'''
DEV void grid_barrier(u32* gbar, int tid) {
  __syncthreads();
  if (tid == 0) {
    unsigned long long* cnt = (unsigned long long*)(gbar + 2);
    const unsigned long long G = gridDim.x;
    fence_rel();
    const unsigned long long v = atomicAdd(cnt, 1ull);
    const unsigned long long target = (v / G + 1ull) * G;
    unsigned long long cur;
    do { asm volatile("ld.acquire.gpu.global.u64 %%0, [%%1];" : "=l"(cur) : "l"(cnt) : "memory"); } while (cur < target);
    fence_rel();
  }
  __syncthreads();
}

template <int NT, int SPLIT, int NGB>
DEV void groups(const unsigned char* wp, const unsigned char* sp, const unsigned char* xp, const int (&xrow)[NT],
                float (&accs)[NT][SPLIT][4]) {
  uint4 wv[NGB];
  u32 scl[NGB];
#pragma unroll
  for (int q = 0; q < NGB; ++q) { wv[q] = *(const uint4*)(wp + q * GRP); scl[q] = *(const u16*)(sp + q * GRP); }
#pragma unroll
  for (int q = 0; q < NGB; ++q) {
    u32 sg = scl_bf(prmt(scl[q], 0u, 0x4040u));
    u32 sg8 = scl_bf(prmt(scl[q], 0u, 0x4141u));
    u32 a0[4], a1[4], a2[4], a3[4];
    dq(wv[q].x, sg, sg8, a0); dq(wv[q].y, sg, sg8, a1); dq(wv[q].z, sg, sg8, a2); dq(wv[q].w, sg, sg8, a3);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const unsigned char* xq = xp + xrow[nt] + q * 128;
      uint4 b0 = *(const uint4*)xq;
      uint4 b1 = *(const uint4*)(xq + 16);
      mma16816(accs[nt][0], a0, b0.x, b0.y);
      mma16816(accs[nt][1 %% SPLIT], a1, b0.z, b0.w);
      mma16816(accs[nt][2 %% SPLIT], a2, b1.x, b1.y);
      mma16816(accs[nt][3 %% SPLIT], a3, b1.z, b1.w);
    }
  }
}

template <int NT, int SPLIT, int GW, int D>
DEV void stage_pipe(const unsigned char* wp, const unsigned char* sp, const unsigned char* xp, const int (&xrow)[NT],
                    float (&accs)[NT][SPLIT][4]) {
  const u32 mul = opaque(0x4108u);
  uint4 wv[GW]; u32 scl[GW];
#pragma unroll
  for (int q = 0; q < D && q < GW; ++q) { wv[q] = *(const uint4*)(wp + q * GRP); scl[q] = *(const u16*)(sp + q * GRP); }
#pragma unroll
  for (int q = 0; q < GW; ++q) {
    if (q + D < GW) { wv[q + D] = *(const uint4*)(wp + (q + D) * GRP); scl[q + D] = *(const u16*)(sp + (q + D) * GRP); }
    u32 sg = scl_bf(prmt(scl[q], 0u, 0x4040u));
    u32 sg8 = scl_bf(prmt(scl[q], 0u, 0x4141u));
    u32 a0[4], a1[4], a2[4], a3[4];
    dqk(wv[q].x, sg, sg8, a0, mul); dqk(wv[q].y, sg, sg8, a1, mul); dqk(wv[q].z, sg, sg8, a2, mul); dqk(wv[q].w, sg, sg8, a3, mul);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const unsigned char* xq = xp + xrow[nt] + q * 128;
      uint4 b0 = *(const uint4*)xq;
      uint4 b1 = *(const uint4*)(xq + 16);
      mma16816(accs[nt][0], a0, b0.x, b0.y);
      mma16816(accs[nt][1 %% SPLIT], a1, b0.z, b0.w);
      mma16816(accs[nt][2 %% SPLIT], a2, b1.x, b1.y);
      mma16816(accs[nt][3 %% SPLIT], a3, b1.z, b1.w);
    }
  }
}

'''

# Bulk copy of one round's weight tiles into a stage, and decoding of a pool element into a position.
_CU_STAGE = r'''
DEV u32 stage_bytes(const Round& rd) { return (u32)(rd.r * (rd.kc >> 6) * GRP) + rd.xb; }
DEV void issue_w(unsigned char* sm, const Round& rd, int ks, int slot, int lane, const unsigned char* Wg, int TILES, u64 pol) {
  u64* full = (u64*)(sm + BAR_OFF);
  const int G = rd.kc >> 6;
  const u32 tb = G * GRP;
  if (lane < rd.r) {
    const unsigned char* src = Wg + (((size_t)rd.e * TILES + rd.tile0 + lane) * NGRP + (size_t)ks * G) * GRP;
    bulk_g2s(smem_u32(sm + slot * CAP + lane * tb), src, tb, smem_u32(&full[slot]), pol);
  }
}
DEV Pos decode_elem_t(const int* info, int idx, int sh) {
  const int na = info[I_NACT];
  int a = 0;
  while (a + 1 < na && (info[I_EBASE + a + 1] >> sh) <= idx) ++a;
  int rel = idx - (info[I_EBASE + a] >> sh);
  int np = info[I_ANP + a];
  Pos pos; pos.a = a;
  if (np == 1) { pos.l = rel; pos.p = 0; }
  else { int tb = rel / (8 * np), rem = rel - tb * 8 * np; pos.p = rem >> 3; pos.l = tb * 8 + (rem & 7); }
  return pos;
}
'''

_A_HEAD = r'''
#define NTHREADS 288
// Fixed cost of an expert round in token units when balancing work.
#define NEQ %(NEQ)d
// Experts with up to XDIRECT tokens read their activations in place (no gathered copy).
#define XDIRECT %(XDIRECT)d
// Tiles per work unit of the dynamically handed-out pool: gate_up and down.
#define POOL_UNIT1 %(PU1)d
#define POOL_UNIT2 %(PU2)d

'''

_A_ROUTING = r'''
DEV int choose_kc(int n) { return 8 * 8 * GRP + n * (2 * 512 + 16) <= CAP ? 512 : 256; }
DEV int elem_cost(int n) { return n + NEQ; }

struct Round { int e, n, np, kc, nst, xs, lb, tile0, r, wk, sidx, kcn, xcs; u32 seg, xb; bool direct; };

DEV void round_params(const int* info, const Pos& pos, const Pos& end, int TILES, Round& rd, int rforce = 0) {
  rd.e = info[I_AE + pos.a];
  int ne = info[I_AN + pos.a];
  rd.np = info[I_ANP + pos.a];
  rd.n = min(NMAX, ne - pos.p * NMAX);
  rd.kc = choose_kc(rd.n);
  rd.nst = rd.kc == 512 ? 8 : 16;
  rd.xs = 2 * rd.kc + 16;
  rd.lb = info[I_OFF + rd.e] + pos.p * NMAX;
  rd.seg = (u32)info[I_ASEG + pos.a] + (u32)pos.p * PASS_BYTES;
  rd.sidx = pos.a * NPMAX + pos.p;
  rd.tile0 = pos.l;
  int lim;
  if (rd.np == 1) lim = (end.a == pos.a) ? end.l : TILES;
  else {
    int be = (pos.l & ~7) + 8;
    lim = (end.a == pos.a && end.p == pos.p && (end.l & ~7) == (pos.l & ~7)) ? end.l : be;
  }
  if (rforce) rd.r = rforce;
  else {
    const int rr = min(8, lim - pos.l);
    rd.r = rr >= 8 ? 8 : (rr >= 4 ? 4 : (rr >= 2 ? 2 : 1));
  }
  int wk = rd.r == 1 ? 8 : (rd.r == 2 ? 4 : (rd.r <= 4 ? 2 : 1));
  rd.kcn = rd.kc;
  rd.direct = TILES == 512 && rd.n <= XDIRECT;
  if (rd.kcn == 512) {
    while (rd.kc < 4096 && rd.r * 2 * rd.kc <= 4096 && rd.r * 2 * rd.kc * 9 + rd.n * (4 * rd.kc + 32) <= CAP) rd.kc *= 2;
  }
  rd.nst = rd.kc == 4096 ? 1 : (rd.kc == 2048 ? 2 : (rd.kc == 1024 ? 4 : (rd.kc == 512 ? 8 : 16)));
  rd.xcs = rd.n * (2 * rd.kcn + 16);
  rd.xs = rd.direct ? 2 * rd.kc + 16 : 2 * rd.kcn + 16;
  rd.xb = rd.direct ? (u32)rd.n * (u32)(2 * rd.kc) : (u32)(rd.kc / rd.kcn) * (u32)rd.xcs;
  rd.wk = min(wk, rd.kc >> 6);
}
DEV void find_pos3(u32 t0, u32 t1, u32 t2, bool act, int a_idx, u32 cbase, u32 tot_e, int cb, int n, int np, int TILES,
                   int nact, int lane, Pos (&pr)[3]) {
  const u32 tg[3] = {t0, t1, t2};
  int va[3], vl[3], vp[3];
  unsigned hit[3];
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    hit[q] = __ballot_sync(0xffffffffu, act && cbase <= tg[q] && tg[q] < cbase + tot_e);
    u32 rem = tg[q] - cbase;
    int a = a_idx, l = 0, p = 0;
    if (np <= 1) {
      const u32 c = (u32)elem_cost(n);
      l = (int)((rem + c - 1) / c);
    } else {
      int tb = (int)(rem / (u32)cb);
      rem -= (u32)tb * (u32)cb;
      int t = 0;
      for (; p < np; ++p) {
        const int nn = min(NMAX, n - p * NMAX);
        const u32 c = (u32)elem_cost(nn);
        if (rem < 8u * c) { t = (int)((rem + c - 1) / c); break; }
        rem -= 8u * c;
      }
      if (t == 8) { t = 0; if (++p == np) { p = 0; ++tb; } }
      l = tb * 8 + t;
    }
    if (l == TILES) { l = 0; ++a; }
    va[q] = a; vl[q] = l; vp[q] = p;
  }
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int src = hit[q] ? __ffs(hit[q]) - 1 : 0;
    const int a = __shfl_sync(0xffffffffu, va[q], src), l = __shfl_sync(0xffffffffu, vl[q], src), p = __shfl_sync(0xffffffffu, vp[q], src);
    pr[q].a = hit[q] ? a : nact; pr[q].l = hit[q] ? l : 0; pr[q].p = hit[q] ? p : 0;
  }
}

DEV void build_routing(const int* __restrict__ ids, int M, int ls, int lc, int TILES, unsigned char* sm, int tid, int pool_pct,
                       float gsv, int gsoff) {
  u32* mask = (u32*)(sm + MASK_OFF);
  u32* wpre = (u32*)(sm + WPRE_OFF);
  int* info = (int*)(sm + INFO_OFF);
  int* list = (int*)(sm + LIST_OFF);
  const int MW = (M + 31) >> 5;
  constexpr int IPT = (8 * MMAX + NTHREADS - 1) / NTHREADS;
  int idv[IPT];
#pragma unroll
  for (int j = 0; j < IPT; ++j) { const int i = tid + j * NTHREADS; idv[j] = i < M * 8 ? ids[i] - ls : -1; }
  for (int i = tid; i < 32 * MW_MAX; i += NTHREADS) mask[i] = 0u;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < IPT; ++j) {
    const int i = tid + j * NTHREADS, e = idv[j];
    if ((unsigned)e < (unsigned)lc) { int t = i >> 3; atomicOr(&mask[e * MW_MAX + (t >> 5)], 1u << (t & 31)); }
  }
  __syncthreads();
  if (tid < 32) {
    const int lane = tid;
    u32 run = 0;
    for (int w = 0; w < MW; ++w) { wpre[lane * MW_MAX + w] = run; run += __popc(mask[lane * MW_MAX + w]); }
    const int n = (int)run;
    const bool act = n > 0;
    const unsigned bal = __ballot_sync(0xffffffffu, act);
    const int a_idx = __popc(bal & ((1u << lane) - 1u));
    const int nact = __popc(bal);
    int np = 0, cb = 0;
    u32 sz = 0;
    if (act) {
      np = (n + NMAX - 1) / NMAX;
      for (int p = 0; p < np; ++p) {
        int nn = min(NMAX, n - p * NMAX);
        cb += 8 * elem_cost(nn);
        sz += p + 1 < np ? (u32)PASS_BYTES : (u32)nn * (u32)(8192 + 16 * (4096 / choose_kc(nn)));
      }
    }
    const u32 tot_e = (u32)(TILES / 8) * (u32)cb;
    const int ne_el = act ? TILES * np : 0;
    int s0 = n, s1 = (int)tot_e, s2 = ne_el, s3 = (int)sz;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y0 = __shfl_up_sync(0xffffffffu, s0, o), y1 = __shfl_up_sync(0xffffffffu, s1, o);
      const int y2 = __shfl_up_sync(0xffffffffu, s2, o), y3 = __shfl_up_sync(0xffffffffu, s3, o);
      if (lane >= o) { s0 += y0; s1 += y1; s2 += y2; s3 += y3; }
    }
    const int off = s0 - n, ebase = s2 - ne_el;
    const u32 cbase = (u32)s1 - tot_e, sbase = (u32)s3 - sz;
    const int etot = __shfl_sync(0xffffffffu, s2, 31);
    const u32 total = (u32)__shfl_sync(0xffffffffu, s1, 31);
    info[I_CNT + lane] = n;
    info[I_OFF + lane] = off;
    if (lane == 31) info[I_OFF + 32] = off + n;
    if (act) {
      info[I_AE + a_idx] = lane; info[I_AN + a_idx] = n; info[I_ANP + a_idx] = np;
      info[I_ASEG + a_idx] = (int)sbase; info[I_ACB + a_idx] = cb; info[I_ABASE + a_idx] = (int)cbase;
      info[I_EBASE + a_idx] = ebase;
    }
    if (lane == 0) { info[I_NACT] = nact; info[I_ETOT] = etot; info[I_EBASE + nact] = etot; }
    if (pool_pct >= 0) {
    const u32 stot = (total * (u32)(100 - pool_pct)) / 100u;
    u32 lo = (stot * (u32)blockIdx.x) / (u32)gridDim.x, hi = (stot * (u32)(blockIdx.x + 1)) / (u32)gridDim.x;
    Pos pr3[3];
    find_pos3(lo, hi, stot, act, a_idx, cbase, tot_e, cb, n, np, TILES, nact, lane, pr3);
    const Pos p0 = pr3[0], p1 = pr3[1], pp = pr3[2];
    __syncwarp();
    if (lane == 0) {
      info[I_POS] = p0.a; info[I_POS + 1] = p0.l; info[I_POS + 2] = p0.p;
      info[I_POS + 3] = p1.a; info[I_POS + 4] = p1.l; info[I_POS + 5] = p1.p;
      int pidx = etot;
      if (pp.a < nact) {
        int npp = info[I_ANP + pp.a];
        pidx = info[I_EBASE + pp.a] + (npp == 1 ? pp.l : (pp.l >> 3) * 8 * npp + pp.p * 8 + (pp.l & 7));
      }
      info[I_POOL0] = pidx;
    }
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < IPT; ++j) {
    const int i = tid + j * NTHREADS, e = idv[j];
    if ((unsigned)e < (unsigned)lc) {
      int t = i >> 3, w = t >> 5;
      int pos = info[I_OFF + e] + (int)wpre[e * MW_MAX + w] + __popc(mask[e * MW_MAX + w] & ((1u << (t & 31)) - 1u));
      list[pos] = i;
    }
  }
  if (tid < 32) ((float*)(sm + INFO_OFF))[I_GS + gsoff + tid] = gsv * 128.f;
  __syncthreads();
}

'''

_A_ROUND = r'''
template <int NT>
DEV void run_round(const int PHASE, unsigned char* sm, const Round& rd, int warp, int lane, int& slot, u32& ph,
                   const float* __restrict__ gs, const float* __restrict__ nw, unsigned char* interg, float* zbuf, float* ss) {
  u64* full = (u64*)(sm + BAR_OFF);
  u64* empty = full + STAGES;
  const int* list = (const int*)(sm + LIST_OFF);
  const int wk = rd.wk;
  const int lwk = wk == 8 ? 3 : (wk == 4 ? 2 : (wk == 2 ? 1 : 0));
  const int ti = warp >> lwk, kk = warp & (wk - 1);
  const bool active = ti < rd.r;
  const int G = rd.kc >> 6, gw = G >> lwk, xs = rd.xs;
  const int g = lane >> 2, c = lane & 3;
  const int tile = rd.tile0 + ti;
  float f0 = 0.f, f1 = 0.f, fsc = 0.f;
  if (active && kk == 0) {
    fsc = ((const float*)(sm + INFO_OFF))[I_GS + (PHASE - 1) * 32 + rd.e];
    if (PHASE == 1) { f0 = fsc; }
    else { f0 = __ldg(nw + 16 * tile + g); f1 = __ldg(nw + 16 * tile + g + 8); }
  }
  constexpr int SPLIT = NT == 1 ? 4 : (NT <= 4 ? 2 : 1);
  float accs[NT][SPLIT][4];
#pragma unroll
  for (int i = 0; i < NT; ++i)
#pragma unroll
    for (int h = 0; h < SPLIT; ++h) { accs[i][h][0] = 0.f; accs[i][h][1] = 0.f; accs[i][h][2] = 0.f; accs[i][h][3] = 0.f; }
  int xrow[NT];
#pragma unroll
  const int xk = rd.direct ? kk * gw * 128 : ((kk * gw) >> 3) * rd.xcs + ((kk * gw) & 7) * 128;
  for (int nt = 0; nt < NT; ++nt) xrow[nt] = (nt < NT - 1 ? nt * 8 + g : min(nt * 8 + g, rd.n - 1)) * xs + c * 32 + xk;
  const int woff = (ti * G + kk * gw) * GRP;
  const int xoff = rd.r * G * GRP;
  for (int ks = 0; ks < rd.nst; ++ks) {
    mbar_wait(&full[slot], ph);
    if (active) {
      const unsigned char* st = sm + slot * CAP;
      const unsigned char* wp = st + woff + lane * 16;
      const unsigned char* sp = st + woff + 512 + lane * 2;
      const unsigned char* xp = st + xoff;
      if (NT <= 2) {
        if (gw == 8) stage_pipe<NT, SPLIT, 8, 2>(wp, sp, xp, xrow, accs);
        else if (gw == 4) stage_pipe<NT, SPLIT, 4, 2>(wp, sp, xp, xrow, accs);
        else if (gw == 2) stage_pipe<NT, SPLIT, 2, 1>(wp, sp, xp, xrow, accs);
        else stage_pipe<NT, SPLIT, 1, 1>(wp, sp, xp, xrow, accs);
      } else if (gw >= 4) {
        for (int gi = 0; gi < gw; gi += 4) groups<NT, SPLIT, 4>(wp + gi * GRP, sp + gi * GRP, xp + gi * 128, xrow, accs);
      } else {
        for (int gi = 0; gi < gw; ++gi) groups<NT, SPLIT, 1>(wp + gi * GRP, sp + gi * GRP, xp + gi * 128, xrow, accs);
      }
    }
    __syncwarp();
    if (ks + 1 < rd.nst || wk == 1) {
      if (lane == 0) mbar_arrive(&empty[slot]);
      if (++slot == STAGES) { slot = 0; ph ^= 1u; }
    }
  }
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; ++i)
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      float t = accs[i][0][v];
#pragma unroll
      for (int h = 1; h < SPLIT; ++h) t += accs[i][h][v];
      acc[i][v] = t;
    }
  if (wk > 1) {
    float4* red = (float4*)(sm + slot * CAP);
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (active && kk > 0) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) red[((ti * wk + kk) * NT + nt) * 32 + lane] = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (active && kk == 0) {
      for (int q = 1; q < wk; ++q) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          float4 v = red[((ti * wk + q) * NT + nt) * 32 + lane];
          acc[nt][0] += v.x; acc[nt][1] += v.y; acc[nt][2] += v.z; acc[nt][3] += v.w;
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
    if (++slot == STAGES) { slot = 0; ph ^= 1u; }
  }
  if (active && kk == 0) {
  if (PHASE == 1) {
    const int j = 8 * tile + g;
    const int ks = j >> (rd.kcn == 512 ? 9 : 8), kin = j & (rd.kcn - 1);
    const int xsn = 2 * rd.kcn + 16;
    unsigned char* dst = interg + rd.seg + (u32)ks * (u32)rd.xcs + kin * 2;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        int tp = nt * 8 + 2 * c + q;
        if (tp < rd.n) {
          float hg = mepi(acc[nt][q], f0), hu = mepi(acc[nt][2 + q], f0);
          float v = swiglu(hg, hu);
          *(u16*)(dst + tp * xsn) = f2bf(v);
        }
      }
    }
  } else {
    const int j0 = 16 * tile + g, j1 = j0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        int tp = nt * 8 + 2 * c + q;
        bool ok = tp < rd.n;
        float z0 = mepi(acc[nt][q], fsc) * f0, z1 = mepi(acc[nt][2 + q], fsc) * f1;
        int pid = ok ? list[rd.lb + tp] : 0;
        if (ok) { zbuf[(size_t)pid * 4096 + j0] = z0; zbuf[(size_t)pid * 4096 + j1] = z1; }
        float s = ok ? z0 * z0 + z1 * z1 : 0.f;
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        if (g == 0 && ok) ss[(size_t)pid * 256 + tile] = s;
      }
    }
  }
  }
}

DEV void dispatch(const int PHASE, int ntl, unsigned char* sm, const Round& rd, int warp, int lane, int& slot, u32& ph,
                  const float* gs, const float* nw, unsigned char* interg, float* zbuf, float* ss) {
  switch (ntl < NTMAX ? ntl : NTMAX) {
    case 1: run_round<1>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#if NTMAX >= 2
    case 2: run_round<2>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 3
    case 3: run_round<3>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 4
    case 4: run_round<4>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 5
    case 5: run_round<5>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 6
    case 6: run_round<6>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 7
    case 7: run_round<7>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 8
    case 8: run_round<8>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
  }
}

'''

_A_MAIN = r'''
DEV void issue_x(const int PHASE, unsigned char* sm, const Round& rd, int ks, int slot, int lane, const unsigned char* Xg,
                 const unsigned char* __restrict__ Xsrc, u64 pol) {
  u64* full = (u64*)(sm + BAR_OFF);
  unsigned char* dst0 = sm + slot * CAP + rd.r * (rd.kc >> 6) * GRP;
  if (PHASE == 1 && rd.direct) {
    const int* list = (const int*)(sm + LIST_OFF);
    const u32 rb = (u32)rd.kc * 2u;
    for (int j = lane; j < rd.n; j += 32)
      bulk_g2s(smem_u32(dst0 + j * rd.xs), Xsrc + (size_t)(list[rd.lb + j] >> 3) * 8192 + (size_t)ks * rb, rb,
               smem_u32(&full[slot]), pol);
  } else if (lane == 31) {
    bulk_g2s(smem_u32(dst0), Xg + rd.seg + (u32)ks * rd.xb, rd.xb, smem_u32(&full[slot]), pol);
  }
}
DEV void wait_segment(const u32* gcnt, const Round& rd, int lane) {
  if (lane == 31) {
    while (ld_acquire(gcnt + rd.sidx) < (u32)rd.n) { }
    fence_proxy_async();
  }
  __syncwarp();
}
DEV void wait_expert(const u32* ecnt, int sidx, int lane) {
  if (lane == 31) {
    while (ld_acquire(ecnt + sidx) < 512u) { }
    fence_proxy_async();
  }
  __syncwarp();
}

DEV void moe_body1(const unsigned char* __restrict__ Xsrc, unsigned char* Xg, const int* __restrict__ ids,
                   const float* __restrict__ tw, const unsigned char* __restrict__ W13, const unsigned char* __restrict__ W2,
                   const float* __restrict__ gs13, const float* __restrict__ gs2, const float* __restrict__ nw,
                   unsigned char* interg, float* zbuf, float* ss, u16* out, u32* gbar, u32* gcnt, u32* pool, int M, int ls,
                   int lc) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  u64* full = (u64*)(sm + BAR_OFF);
  u64* empty = full + STAGES;
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* ssp = ss;
  u32* ecnt = gcnt + 32 * NPMAX;
  const float gsv = tid < 32 ? gs13[tid] : 0.f, gsv2 = tid < 32 ? gs2[tid] : 0.f;
  griddep_wait();
  build_routing(ids, M, ls, lc, 512, sm, tid, -1, gsv, 0);
  if (tid < 32) ((float*)(sm + INFO_OFF))[I_GS + 32 + tid] = gsv2 * 128.f;
  __syncthreads();
  const int* info = (const int*)(sm + INFO_OFF);
  const int* list = (const int*)(sm + LIST_OFF);

  if (warp == NCW) {
    const u64 pf = pol_first(), pl = pol_last();
    int* desc = (int*)(sm + INFO_OFF) + I_DESC;
    int slot = 0; u32 ph = 0;
    int k = 0, phase = 1;
    const int etot1 = info[I_ETOT], etot2 = etot1 >> 1;
    int px = 0, pe = 0;
    bool first = true;
    auto gen = [&](Round& rd) -> bool {
      const int sh = phase - 1, U = phase == 1 ? POOL_UNIT1 : POOL_UNIT2, et = phase == 1 ? etot1 : etot2;
      if (px >= pe) {
        int i = 0;
        if (lane == 0) i = (phase == 1 && first) ? (int)blockIdx.x : (int)atomicAdd(pool + sh, 1u) + (phase == 1 ? (int)gridDim.x : 0);
        if (phase == 1) first = false;
        i = __shfl_sync(0xffffffffu, i, 0);
        if (i < et / U) { px = i * U; pe = px + U; } else { px = et; pe = et; }
        if (px >= et) return false;
        pe = min(pe, et);
      }
      Pos q = decode_elem_t(info, px, sh);
      const int np = info[I_ANP + q.a];
      const int eb = info[I_EBASE + q.a] >> sh;
      const int rel = px - eb;
      const int bound = np == 1 ? (info[I_EBASE + q.a + 1] >> sh) : eb + (rel / 8 + 1) * 8;
      const int r = min(pe, bound) - px;
      px += r;
      round_params(info, q, q, phase == 1 ? 512 : 256, rd, r);
      if (lane == 0) { int* d = desc + (k %% NDESC) * 4; d[0] = q.a; d[1] = q.l; d[2] = q.p; d[3] = r | (phase << 8); }
      return true;
    };
    Round rd;
    bool have = gen(rd);
    int ks = 0;
    while (true) {
      if (!have) {
        if (phase == 2) break;
        mbar_wait(&empty[slot], ph ^ 1u);
        if (lane == 0) { int* d = desc + (k %% NDESC) * 4; d[0] = -3; d[3] = 0; mbar_expect_tx(&full[slot], 0u); }
        __syncwarp();
        ++k;
        if (++slot == STAGES) { slot = 0; ph ^= 1u; }
        phase = 2; ks = 0; px = 0; pe = 0;
        have = gen(rd);
        continue;
      }
      mbar_wait(&empty[slot], ph ^ 1u);
      if (lane == 0) mbar_expect_tx(&full[slot], stage_bytes(rd));
      __syncwarp();
      if (phase == 1) {
        issue_w(sm, rd, ks, slot, lane, W13, 512, rd.np > 1 ? pl : pf);
        if (ks == 0 && !rd.direct) wait_segment(gcnt, rd, lane);
        issue_x(1, sm, rd, ks, slot, lane, Xg, Xsrc, pl);
      } else {
        issue_w(sm, rd, ks, slot, lane, W2, 256, rd.np > 1 ? pl : pf);
        if (ks == 0) wait_expert(ecnt, rd.sidx, lane);
        issue_x(2, sm, rd, ks, slot, lane, interg, Xsrc, pl);
      }
      if (++slot == STAGES) { slot = 0; ph ^= 1u; }
      if (++ks == rd.nst) { ks = 0; ++k; have = gen(rd); }
    }
    mbar_wait(&empty[slot], ph ^ 1u);
    if (lane == 0) { int* d = desc + (k %% NDESC) * 4; d[0] = -1; mbar_expect_tx(&full[slot], 0u); }
    __syncwarp();
  } else {
    {
      const int P = info[I_OFF + 32], na = info[I_NACT];
      for (int q = blockIdx.x; q < P; q += gridDim.x) {
        int a = 0;
        while (a + 1 < na && info[I_OFF + info[I_AE + a + 1]] <= q) ++a;
        int rel = q - info[I_OFF + info[I_AE + a]];
        int p = rel / NMAX, j = rel - p * NMAX;
        int n = min(NMAX, info[I_AN + a] - p * NMAX);
        if (n <= XDIRECT) continue;
        int kc = choose_kc(n), xs = 2 * kc + 16;
        unsigned char* dst = Xg + (u32)info[I_ASEG + a] + (u32)p * PASS_BYTES + (u32)j * xs;
        const uint4* src = (const uint4*)(Xsrc + (size_t)(list[q] >> 3) * 8192);
        for (int i = tid; i < 512; i += 256) {
          int kq = i * 8, ksi = kq / kc, kin = kq - ksi * kc;
          *(uint4*)(dst + (u32)ksi * (u32)(n * xs) + kin * 2) = src[i];
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (tid == 0) { fence_rel(); atomicAdd(gcnt + a * NPMAX + p, 1u); }
      }
    }
    int slot = 0; u32 ph = 0;
    const int* desc = (const int*)(sm + INFO_OFF) + I_DESC;
    int csidx = -1, ccnt = 0;
    for (int k = 0;; ++k) {
      mbar_wait(&full[slot], ph);
      const volatile int* d = desc + (k %% NDESC) * 4;
      const int d0 = d[0], d3 = d[3];
      const int phs = d0 >= 0 ? (d3 >> 8) : 0;
      const int nsidx = phs == 1 ? d0 * NPMAX + d[2] : -2;
      if (nsidx != csidx) {
        if (csidx >= 0) {
          asm volatile("bar.sync 1, 256;" ::: "memory");
          if (tid == 0) { fence_rel(); atomicAdd(ecnt + csidx, (u32)ccnt); }
        }
        csidx = nsidx; ccnt = 0;
      }
      if (d0 == -1) break;
      if (d0 == -3) {
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[slot]);
        if (++slot == STAGES) { slot = 0; ph ^= 1u; }
        continue;
      }
      Pos pos = {d0, d[1], d[2]};
      Round rd;
      round_params(info, pos, pos, phs == 1 ? 512 : 256, rd, d3 & 255);
      if (phs == 1) ccnt += rd.r;
      dispatch(phs, (rd.n + 7) >> 3, sm, rd, warp, lane, slot, ph, gs13, nw, interg, zbuf, ssp);
    }
  }

  grid_barrier(gbar, tid);
  if (blockIdx.x == 0) { for (int i = tid; i < 2 * 32 * NPMAX; i += NTHREADS) gcnt[i] = 0u; if (tid == 0) { pool[0] = 0u; pool[1] = 0u; } }
  if (warp < 8) {
    for (int u = blockIdx.x + gridDim.x * warp; u < M * 32; u += gridDim.x * 8) {
      const int t = u >> 5, col = (u & 31) * 128 + lane * 4, i0 = t * 8;
      const int e = lane < 8 ? ids[i0 + lane] - ls : -1;
      const bool okl = (unsigned)e < (unsigned)lc;
      const float wl = okl ? tw[i0 + lane] : 0.f;
      const unsigned m = __ballot_sync(0xffffffffu, okl);
      float4 v[8];
#pragma unroll
      for (int q = 0; q < 8; ++q)
        v[q] = ((m >> q) & 1u) ? ldcg_f4((const float4*)(zbuf + (size_t)(i0 + q) * 4096 + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        if ((m >> q) & 1u) {
          const float* sp = ssp + (size_t)(i0 + q) * 256 + lane * 8;
          const float4 p0 = ldcg_f4((const float4*)sp), p1 = ldcg_f4((const float4*)(sp + 4));
          float tot = ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
          const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f), w = __shfl_sync(0xffffffffu, wl, q);
          s0 += (v[q].x * r) * w; s1 += (v[q].y * r) * w; s2 += (v[q].z * r) * w; s3 += (v[q].w * r) * w;
        }
      }
      *(uint2*)(out + (size_t)t * 4096 + col) = make_uint2(f2bf2(s0, s1), f2bf2(s2, s3));
    }
  }
}

extern "C" __global__ void __launch_bounds__(NTHREADS, %(CTAS)d)
moe_gemm_one(const unsigned char* X, unsigned char* Xg, const int* ids, const float* tw, const unsigned char* W13,
          const unsigned char* W2, const float* gs13, const float* gs2, const float* nw, unsigned char* interg, float* zbuf,
          float* ss, u16* out, u32* gbar, u32* gcnt, u32* pool, long long M, long long ls, long long lc) {
  moe_body1(X, Xg, ids, tw, W13, W2, gs13, gs2, nw, interg, zbuf, ss, out, gbar, gcnt, pool, (int)M, (int)ls, (int)lc);
}

'''

_W_HEAD = r'''
// 8 compute warps, the producer warp, the cross-CTA sync warp and the combine warp.
#define NTHREADS 352
// Experts with at least WG_MIN tokens in a pass use wgmma; POOL_TAIL: tiles per unit at the end of the pool.
#define WG_MIN %(WG_MIN)d
#define POOL_TAIL %(POOL_TAIL)d
#define I_PERM 360
#define I_RANK 392

'''

_W_ROUTING = r'''
DEV u32 mbar_test(u64* b, u32 par) {
  u32 r;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.shared::cta.b64 P1, [%%1], %%2;\n\tselp.u32 %%0, 1, 0, P1;\n\t}"
               : "=r"(r) : "r"(smem_u32(b)), "r"(par) : "memory");
  return r;
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %%0;" :: "n"(K) : "memory"); }
DEV void fence_r(u32& r) { asm volatile("" : "+r"(r) :: "memory"); }
DEV void fence_f(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
%(WGMMA)s

DEV bool use_wg(int n) { return n >= WG_MIN; }
DEV int npad8(int n) { return n <= 16 ? 16 : (n <= 32 ? 32 : (n <= 48 ? 48 : 64)); }
DEV int choose_kc(int n) {
  return use_wg(n) ? (8 * 8 * GRP + npad8(n) * 1024 <= CAP ? 512 : 256) : (8 * 8 * GRP + n * (2 * 512 + 16) <= CAP ? 512 : 256);
}
DEV u32 chunk_bytes(int n, int kc) { return use_wg(n) ? (u32)(npad8(n) * kc * 2) : (u32)(n * (2 * kc + 16)); }
// Cost of one tile-round in balancing units by pass size (up to 16, 32, 64 tokens): gate_up (C) and down (D).
#define COST_C2 62
#define COST_C3 88
#define COST_C4 100
#define COST_D2 58
#define COST_D3 75
#define COST_D4 95
DEV int elem_cost(int n, int TILES) {
  return n <= 8 ? 48 : (TILES == 512 ? (n <= 16 ? COST_C2 : (n <= 32 ? COST_C3 : COST_C4))
                                     : (n <= 16 ? COST_D2 : (n <= 32 ? COST_D3 : COST_D4)));
}

DEV bool pos_eq(const Pos& x, const Pos& y) { return x.a == y.a && x.l == y.l && x.p == y.p; }

struct Round { int e, n, np, kc, nst, xs, lb, tile0, r, wk, sidx; u32 seg, xb; };

DEV void round_params(const int* info, const Pos& pos, const Pos& end, int TILES, Round& rd, int rforce = 0) {
  rd.e = info[I_AE + pos.a];
  int ne = info[I_AN + pos.a];
  rd.np = info[I_ANP + pos.a];
  rd.n = min(NMAX, ne - pos.p * NMAX);
  rd.kc = choose_kc(rd.n);
  rd.nst = rd.kc == 512 ? 8 : 16;
  rd.xs = 2 * rd.kc + 16;
  rd.xb = chunk_bytes(rd.n, rd.kc);
  rd.lb = info[I_OFF + rd.e] + pos.p * NMAX;
  rd.seg = (u32)info[I_ASEG + pos.a] + (u32)pos.p * PASS_BYTES;
  rd.sidx = pos.a * NPMAX + pos.p;
  rd.tile0 = pos.l;
  int lim;
  if (rd.np == 1) lim = (end.a == pos.a) ? end.l : TILES;
  else {
    int be = (pos.l & ~7) + 8;
    lim = (end.a == pos.a && end.p == pos.p && (end.l & ~7) == (pos.l & ~7)) ? end.l : be;
  }
  rd.r = rforce ? rforce : min(8, lim - pos.l);
  int wk = rd.r == 1 ? 8 : (rd.r == 2 ? 4 : (rd.r <= 4 ? 2 : 1));
  rd.wk = min(wk, rd.kc >> 6);
}
DEV void next_round(const int* info, int TILES, Pos& pos, int r) {
  const int np = info[I_ANP + pos.a];
  if (np == 1) {
    pos.l += r;
    if (pos.l == TILES) { pos.l = 0; ++pos.a; }
    return;
  }
  int t = (pos.l & 7) + r;
  if (t < 8) { pos.l += r; return; }
  int b = pos.l & ~7;
  if (pos.p + 1 < np) { ++pos.p; pos.l = b; }
  else { pos.p = 0; pos.l = b + 8; if (pos.l == TILES) { pos.l = 0; ++pos.a; } }
}

DEV int warp_excl_scan(int v, int lane) {
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
  return x - v;
}

DEV Pos find_pos(u32 target, bool act, int a_idx, u32 cbase, u32 tot_e, int cb, int n, int np, int TILES, int nact, int lane) {
  unsigned hit = __ballot_sync(0xffffffffu, act && cbase <= target && target < cbase + tot_e);
  Pos pos;
  pos.a = nact; pos.l = 0; pos.p = 0;
  int v0 = 0, v1 = 0, v2 = 0;
  if (hit) {
    int src = __ffs(hit) - 1;
    if (lane == src) {
      u32 rem = target - cbase;
      int a = a_idx, l, p = 0;
      if (np == 1) {
        u32 c = (u32)elem_cost(n, TILES);
        l = (int)((rem + c - 1) / c);
        if (l == TILES) { l = 0; ++a; }
      } else {
        int tb = (int)(rem / (u32)cb);
        rem -= (u32)tb * (u32)cb;
        int t = 0;
        while (true) {
          int nn = min(NMAX, n - p * NMAX);
          u32 c = (u32)elem_cost(nn, TILES);
          if (rem < 8u * c) { t = (int)((rem + c - 1) / c); break; }
          rem -= 8u * c;
          ++p;
        }
        if (t == 8) { t = 0; if (++p == np) { p = 0; ++tb; } }
        l = tb * 8 + t;
        if (l == TILES) { l = 0; ++a; }
      }
      v0 = a; v1 = l; v2 = p;
    }
    pos.a = __shfl_sync(0xffffffffu, v0, src);
    pos.l = __shfl_sync(0xffffffffu, v1, src);
    pos.p = __shfl_sync(0xffffffffu, v2, src);
  }
  return pos;
}

#define RT_OFF (64 * NPMAX)
DEV void build_routing(const int* __restrict__ ids, int M, int ls, int lc, int TILES, unsigned char* sm, int tid, int pool_pct,
                       float gsv, int gsoff, const u32* rt) {
  const bool reuse = TILES == 256;
  u32* mask = (u32*)(sm + MASK_OFF);
  u32* wpre = (u32*)(sm + WPRE_OFF);
  int* info = (int*)(sm + INFO_OFF);
  int* list = (int*)(sm + LIST_OFF);
  const int MW = (M + 31) >> 5;
  constexpr int IPT = (8 * MMAX + NTHREADS - 1) / NTHREADS;
  int idv[IPT];
#pragma unroll
  for (int j = 0; j < IPT; ++j) { const int i = tid + j * NTHREADS; idv[j] = (!reuse && i < M * 8) ? ids[i] - ls : -1; }
  if (!reuse) { for (int i = tid; i < 32 * MW_MAX; i += NTHREADS) mask[i] = 0u; }
  else if (tid == 0) { while (ld_acquire(rt) == 0u) { } }
  __syncthreads();
  if (!reuse) {
#pragma unroll
    for (int j = 0; j < IPT; ++j) {
      const int i = tid + j * NTHREADS, e = idv[j];
      if ((unsigned)e < (unsigned)lc) { int t = i >> 3; atomicOr(&mask[e * MW_MAX + (t >> 5)], 1u << (t & 31)); }
    }
  } else {
    const int P = (int)__ldcg(rt + 33);
    for (int i = tid; i < P; i += NTHREADS) list[i] = (int)__ldcg(rt + 64 + i);
  }
  __syncthreads();
  if (tid < 32) {
    const int lane = tid;
    u32 run = 0;
    if (!reuse) { for (int w = 0; w < MW; ++w) { wpre[lane * MW_MAX + w] = run; run += __popc(mask[lane * MW_MAX + w]); } }
    else run = __ldcg(rt + 1 + lane);
    const int n = (int)run;
    const bool act = n > 0;
    const int off = warp_excl_scan(n, lane);
    const unsigned bal = __ballot_sync(0xffffffffu, act);
    const int nact = __popc(bal);
    int np = 0, cb = 0;
    u32 sz = 0;
    if (act) {
      np = (n + NMAX - 1) / NMAX;
      for (int p = 0; p < np; ++p) {
        int nn = min(NMAX, n - p * NMAX);
        cb += 8 * elem_cost(nn, TILES);
        sz += use_wg(nn) ? (p + 1 < np ? (u32)PASS_BYTES : (u32)npad8(nn) * 8192u) : (u32)nn * (u32)(8192 + 16 * (4096 / choose_kc(nn)));
      }
    }
    const u32 tot_e = (u32)(TILES / 8) * (u32)cb;
    const int ne_el = act ? TILES * np : 0;
    const int key = act ? n : -1;
    int a_idx = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) { const int kj = __shfl_sync(0xffffffffu, key, j); a_idx += (kj > key) || (kj == key && j < lane); }
    info[I_PERM + a_idx] = lane;
    info[I_RANK + lane] = a_idx;
    __syncwarp();
    const int src = info[I_PERM + lane];
    const u32 r_tot = __shfl_sync(0xffffffffu, tot_e, src);
    const int r_ne = __shfl_sync(0xffffffffu, ne_el, src);
    const u32 r_sz = __shfl_sync(0xffffffffu, sz, src);
    const u32 r_cb = (u32)warp_excl_scan((int)r_tot, lane);
    const int r_eb = warp_excl_scan(r_ne, lane);
    const u32 r_sb = (u32)warp_excl_scan((int)r_sz, lane);
    const u32 cbase = __shfl_sync(0xffffffffu, r_cb, a_idx);
    const int ebase = __shfl_sync(0xffffffffu, r_eb, a_idx);
    const u32 sbase = __shfl_sync(0xffffffffu, r_sb, a_idx);
    const int etot = __shfl_sync(0xffffffffu, r_eb + r_ne, 31);
    const u32 total = __shfl_sync(0xffffffffu, r_cb + r_tot, 31);
    info[I_CNT + lane] = n;
    info[I_OFF + lane] = off;
    if (lane == 31) info[I_OFF + 32] = off + n;
    if (act) {
      info[I_AE + a_idx] = lane; info[I_AN + a_idx] = n; info[I_ANP + a_idx] = np;
      info[I_ASEG + a_idx] = (int)sbase; info[I_ACB + a_idx] = cb; info[I_ABASE + a_idx] = (int)cbase;
      info[I_EBASE + a_idx] = ebase;
    }
    if (lane == 0) { info[I_NACT] = nact; info[I_ETOT] = etot; info[I_EBASE + nact] = etot; }
    const u32 stot = (total * (u32)(100 - pool_pct)) / 100u;
    u32 lo = (stot * (u32)blockIdx.x) / (u32)gridDim.x, hi = (stot * (u32)(blockIdx.x + 1)) / (u32)gridDim.x;
    Pos p0 = find_pos(lo, act, a_idx, cbase, tot_e, cb, n, np, TILES, nact, lane);
    Pos p1 = find_pos(hi, act, a_idx, cbase, tot_e, cb, n, np, TILES, nact, lane);
    Pos pp = find_pos(stot, act, a_idx, cbase, tot_e, cb, n, np, TILES, nact, lane);
    __syncwarp();
    if (lane == 0) {
      info[I_POS] = p0.a; info[I_POS + 1] = p0.l; info[I_POS + 2] = p0.p;
      info[I_POS + 3] = p1.a; info[I_POS + 4] = p1.l; info[I_POS + 5] = p1.p;
      int pidx = etot;
      if (pp.a < nact) {
        int npp = info[I_ANP + pp.a];
        pidx = info[I_EBASE + pp.a] + (npp == 1 ? pp.l : (pp.l >> 3) * 8 * npp + pp.p * 8 + (pp.l & 7));
      }
      info[I_POOL0] = pidx;
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < IPT; ++j) {
    const int i = tid + j * NTHREADS, e = idv[j];
    if ((unsigned)e < (unsigned)lc) {
      int t = i >> 3, w = t >> 5;
      int pos = info[I_OFF + e] + (int)wpre[e * MW_MAX + w] + __popc(mask[e * MW_MAX + w] & ((1u << (t & 31)) - 1u));
      list[pos] = i;
    }
  }
  if (tid < 32) ((float*)(sm + INFO_OFF))[I_GS + gsoff + tid] = gsv * 128.f;
  __syncthreads();
}

'''

_W_ROUND = r'''
template <int NT>
DEV void run_round(const int PHASE, unsigned char* sm, const Round& rd, int warp, int lane, int& slot, u32& ph,
                   const float* __restrict__ gs, const float* __restrict__ nw, unsigned char* interg, float* zbuf, float* ss) {
  u64* full = (u64*)(sm + BAR_OFF);
  u64* empty = full + STAGES;
  const int* list = (const int*)(sm + LIST_OFF);
  const int wk = rd.wk;
  const int lwk = wk == 8 ? 3 : (wk == 4 ? 2 : (wk == 2 ? 1 : 0));
  const int ti = warp >> lwk, kk = warp & (wk - 1);
  const bool active = __all_sync(0xffffffffu, ti < rd.r);
  const int G = rd.kc >> 6, gw = G >> lwk, xs = rd.xs;
  const int g = lane >> 2, c = lane & 3;
  const int tile = rd.tile0 + ti;
  float f0 = 0.f, f1 = 0.f, fsc = 0.f;
  if (active && kk == 0) {
    fsc = ((const float*)(sm + INFO_OFF))[I_GS + (PHASE - 1) * 32 + rd.e];
    if (PHASE == 1) { f0 = fsc; }
    else { f0 = __ldg(nw + 16 * tile + g); f1 = __ldg(nw + 16 * tile + g + 8); }
  }
  constexpr int SPLIT = NT == 1 ? 4 : (NT <= 4 ? 2 : 1);
  float accs[NT][SPLIT][4];
#pragma unroll
  for (int i = 0; i < NT; ++i)
#pragma unroll
    for (int h = 0; h < SPLIT; ++h) { accs[i][h][0] = 0.f; accs[i][h][1] = 0.f; accs[i][h][2] = 0.f; accs[i][h][3] = 0.f; }
  int xrow[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) xrow[nt] = (nt < NT - 1 ? nt * 8 + g : min(nt * 8 + g, rd.n - 1)) * xs + c * 32 + kk * gw * 128;
  const int woff = (ti * G + kk * gw) * GRP;
  const int xoff = 8 * G * GRP;
  for (int ks = 0; ks < rd.nst; ++ks) {
    mbar_wait(&full[slot], ph);
    if (active) {
      const unsigned char* st = sm + slot * CAP;
      const unsigned char* wp = st + woff + lane * 16;
      const unsigned char* sp = st + woff + 512 + lane * 2;
      const unsigned char* xp = st + xoff;
      if (NT <= 2) {
        if (gw == 8) stage_pipe<NT, SPLIT, 8, 2>(wp, sp, xp, xrow, accs);
        else if (gw == 4) stage_pipe<NT, SPLIT, 4, 2>(wp, sp, xp, xrow, accs);
        else if (gw == 2) stage_pipe<NT, SPLIT, 2, 1>(wp, sp, xp, xrow, accs);
        else stage_pipe<NT, SPLIT, 1, 1>(wp, sp, xp, xrow, accs);
      } else if (gw >= 4) {
        for (int gi = 0; gi < gw; gi += 4) groups<NT, SPLIT, 4>(wp + gi * GRP, sp + gi * GRP, xp + gi * 128, xrow, accs);
      } else {
        for (int gi = 0; gi < gw; ++gi) groups<NT, SPLIT, 1>(wp + gi * GRP, sp + gi * GRP, xp + gi * 128, xrow, accs);
      }
    }
    __syncwarp();
    if (ks + 1 < rd.nst || wk == 1) {
      if (lane == 0) mbar_arrive(&empty[slot]);
      if (++slot == STAGES) { slot = 0; ph ^= 1u; }
    }
  }
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; ++i)
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      float t = accs[i][0][v];
#pragma unroll
      for (int h = 1; h < SPLIT; ++h) t += accs[i][h][v];
      acc[i][v] = t;
    }
  if (wk > 1) {
    float4* red = (float4*)(sm + slot * CAP);
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (active && kk > 0) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) red[((ti * wk + kk) * NT + nt) * 32 + lane] = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (active && kk == 0) {
      for (int q = 1; q < wk; ++q) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          float4 v = red[((ti * wk + q) * NT + nt) * 32 + lane];
          acc[nt][0] += v.x; acc[nt][1] += v.y; acc[nt][2] += v.z; acc[nt][3] += v.w;
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
    if (++slot == STAGES) { slot = 0; ph ^= 1u; }
  }
  if (active && kk == 0) {
  if (PHASE == 1) {
    const int j = 8 * tile + g;
    const int ks = j >> (rd.kc == 512 ? 9 : 8), kin = j & (rd.kc - 1);
    unsigned char* dst = interg + rd.seg + (u32)ks * (u32)(rd.n * xs) + kin * 2;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        int tp = nt * 8 + 2 * c + q;
        if (tp < rd.n) {
          float hg = mepi(acc[nt][q], f0), hu = mepi(acc[nt][2 + q], f0);
          float v = swiglu(hg, hu);
          *(u16*)(dst + tp * xs) = f2bf(v);
        }
      }
    }
  } else {
    const int j0 = 16 * tile + g, j1 = j0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        int tp = nt * 8 + 2 * c + q;
        bool ok = tp < rd.n;
        float z0 = mepi(acc[nt][q], fsc) * f0, z1 = mepi(acc[nt][2 + q], fsc) * f1;
        int pid = ok ? list[rd.lb + tp] : 0;
        if (ok) { zbuf[(size_t)pid * 4096 + j0] = z0; zbuf[(size_t)pid * 4096 + j1] = z1; }
        if (ss) {
          float s = ok ? z0 * z0 + z1 * z1 : 0.f;
          s += __shfl_xor_sync(0xffffffffu, s, 4);
          s += __shfl_xor_sync(0xffffffffu, s, 8);
          s += __shfl_xor_sync(0xffffffffu, s, 16);
          if (g == 0 && ok) ss[(size_t)pid * 256 + tile] = s;
        }
      }
    }
  }
  }
}

DEV void wg_dqr(uint4 wv, u32 scl, u32 (&a)[4][4], u32 mul) {
  u32 sg = scl_bf(prmt(scl, 0u, 0x4040u));
  u32 sg8 = scl_bf(prmt(scl, 0u, 0x4141u));
  dqk(wv.x, sg, sg8, a[0], mul); dqk(wv.y, sg, sg8, a[1], mul); dqk(wv.z, sg, sg8, a[2], mul); dqk(wv.w, sg, sg8, a[3], mul);
}
template <int N>
DEV void wg_issue(float (&acc)[N / 2], u32 (&a)[4][4], u32 dlo, int q) {
#pragma unroll
  for (int s = 0; s < 4; ++s) { fence_r(a[s][0]); fence_r(a[s][1]); fence_r(a[s][2]); fence_r(a[s][3]); }
  wg_fence();
  wgmma_rs4(acc, a, ((u64)(128u >> 4) << 32) | (u64)(dlo + (u32)(8 * q * N)));
  wg_commit();
}

template <int N>
DEV void run_round_wg(const int PHASE, unsigned char* sm, const Round& rd, int warp, int lane, int& slot, u32& ph,
                      const float* __restrict__ gs, const float* __restrict__ nw, unsigned char* interg, float* zbuf, float* ss) {
  constexpr int G = N == 16 ? 8 : 4;
  constexpr u32 XOFF = 8 * G * GRP;
  u64* full = (u64*)(sm + BAR_OFF);
  u64* empty = full + STAGES;
  const int* list = (const int*)(sm + LIST_OFF);
  const int wg = warp >> 2, wi = warp & 3;
  const bool ksp = rd.r <= 4;
  const int ti = ksp ? wi : warp;
  const bool has = ti < rd.r;
  const int g = lane >> 2, c = lane & 3;
  const int tile = rd.tile0 + ti;
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  const bool hasu = __all_sync(0xffffffffu, has);
  const unsigned char* wb = sm + ti * G * GRP + lane * 16;
  const unsigned char* sb = sm + ti * G * GRP + 512 + lane * 2;
  const u32 sm0 = smem_u32(sm);
  u32 a0[4][4], a1[4][4];
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int v = 0; v < 4; ++v) { a0[s][v] = 0u; a1[s][v] = 0u; }
  bool first = true;
  u32 pp = 0;
  const u32 mul = opaque(0x4108u);
  for (int k4 = 0; k4 < rd.nst; k4 += STAGES) {
#pragma unroll
    for (int j = 0; j < STAGES; ++j) {
      mbar_wait(&full[j], pp);
      if (!ksp || (j & 1) == wg) {
        const u32 dlo = (((sm0 + (u32)(j * CAP) + XOFF) & 0x3FFFFu) >> 4) | ((u32)((N * 16) >> 4) << 16);
        const unsigned char* wp = wb + j * CAP;
        const unsigned char* sp = sb + j * CAP;
        uint4 wvs[G]; u32 scs[G];
        if (hasu) {
#pragma unroll
          for (int q = 0; q < G; ++q) { wvs[q] = *(const uint4*)(wp + q * GRP); scs[q] = *(const u16*)(sp + q * GRP); }
        }
#pragma unroll
        for (int q = 0; q < G; q += 2) {
          if (hasu) wg_dqr(wvs[q], scs[q], a0, mul);
          wg_issue<N>(acc, a0, dlo, q);
          wg_wait<1>();
          if (q == 0) {
            if (!first) { __syncwarp(); if (lane == 0) mbar_arrive(&empty[ksp ? (j + 2) & 3 : (j + 3) & 3]); }
            first = false;
          }
          if (hasu) wg_dqr(wvs[q + 1], scs[q + 1], a1, mul);
          wg_issue<N>(acc, a1, dlo, q + 1);
          wg_wait<1>();
#pragma unroll
          for (int s = 0; s < 4; ++s) { fence_r(a0[s][0]); fence_r(a0[s][1]); fence_r(a0[s][2]); fence_r(a0[s][3]); }
        }
      } else {
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[j]);
      }
    }
    pp ^= 1u;
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < N / 2; ++i) fence_f(acc[i]);
  const int last = (ksp && wg == 0) ? 2 : 3;
  if (ksp) {
    float4* red = (float4*)(sm + 3 * CAP);
    if (wg == 0) { __syncwarp(); if (lane == 0) mbar_arrive(&empty[last]); }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (wg == 1 && has) {
#pragma unroll
      for (int i = 0; i < N / 8; ++i) red[(wi * (N / 8) + i) * 32 + lane] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (wg == 0 && has) {
#pragma unroll
      for (int i = 0; i < N / 8; ++i) {
        float4 v = red[(wi * (N / 8) + i) * 32 + lane];
        acc[4 * i] += v.x; acc[4 * i + 1] += v.y; acc[4 * i + 2] += v.z; acc[4 * i + 3] += v.w;
      }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (wg == 1) { __syncwarp(); if (lane == 0) mbar_arrive(&empty[last]); }
  } else {
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[last]);
  }
  slot = 0; ph = 0u;
  if (!has || (ksp && wg == 1)) return;
  const float sc = ((const float*)(sm + INFO_OFF))[I_GS + (PHASE - 1) * 32 + rd.e];
  if (PHASE == 1) {
    const float f0 = sc;
    const int j = 8 * tile + g;
    const int ks = j >> (rd.kc == 512 ? 9 : 8), kin = j & (rd.kc - 1);
    const int E = kin & 63, blk = (kin >> 6) * 8 + ((E >> 1) & 7), pos = ((E >> 4) << 1) | (E & 1);
    unsigned char* dst = interg + rd.seg + (u32)ks * rd.xb + (u32)blk * (u32)(N * 16) + pos * 2;
#pragma unroll
    for (int nt = 0; nt < N / 8; ++nt) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        int tp = nt * 8 + 2 * c + q;
        if (tp < rd.n) {
          float hg = mepi(acc[4 * nt + q], f0), hu = mepi(acc[4 * nt + 2 + q], f0);
          float v = swiglu(hg, hu);
          *(u16*)(dst + tp * 16) = f2bf(v);
        }
      }
    }
  } else {
    const float f0 = nw[16 * tile + g], f1 = nw[16 * tile + g + 8];
    const int j0 = 16 * tile + g, j1 = j0 + 8;
#pragma unroll
    for (int nt = 0; nt < N / 8; ++nt) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        int tp = nt * 8 + 2 * c + q;
        bool ok = tp < rd.n;
        float z0 = mepi(acc[4 * nt + q], sc) * f0, z1 = mepi(acc[4 * nt + 2 + q], sc) * f1;
        int pid = ok ? list[rd.lb + tp] : 0;
        if (ok) { zbuf[(size_t)pid * 4096 + j0] = z0; zbuf[(size_t)pid * 4096 + j1] = z1; }
        if (ss) {
          float s = ok ? z0 * z0 + z1 * z1 : 0.f;
          s += __shfl_xor_sync(0xffffffffu, s, 4);
          s += __shfl_xor_sync(0xffffffffu, s, 8);
          s += __shfl_xor_sync(0xffffffffu, s, 16);
          if (g == 0 && ok) ss[(size_t)pid * 256 + tile] = s;
        }
      }
    }
  }
}

DEV void dispatch(const int PHASE, int ntl, unsigned char* sm, const Round& rd, int warp, int lane, int& slot, u32& ph,
                  const float* gs, const float* nw, unsigned char* interg, float* zbuf, float* ss) {
  if (use_wg(rd.n)) {
    if (npad8(rd.n) == 32) run_round_wg<32>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss);
    else if (npad8(rd.n) == 48) run_round_wg<48>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss);
    else run_round_wg<64>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss);
    return;
  }
  switch (ntl < NTMAX ? ntl : NTMAX) {
    case 1: run_round<1>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#if NTMAX >= 2
    case 2: run_round<2>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 3
    case 3: run_round<3>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 4
    case 4: run_round<4>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 5
    case 5: run_round<5>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 6
    case 6: run_round<6>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 7
    case 7: run_round<7>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
#if NTMAX >= 8
    case 8: run_round<8>(PHASE, sm, rd, warp, lane, slot, ph, gs, nw, interg, zbuf, ss); break;
#endif
  }
}

'''

_W_MAIN = r'''
// Weight stage load: a full 8-tile round with one TMA tensor copy, smaller rounds per tile.
DEV void issue_wt(unsigned char* sm, const Round& rd, int ks, int slot, int lane, const unsigned char* Wg, int TILES, u64 pol,
                  const unsigned char* tmap) {
  if (rd.r == 8) {
    if (lane == 0) {
      u64* full = (u64*)(sm + BAR_OFF);
      const int G = rd.kc >> 6;
      const unsigned char* tm = tmap + (G == 4 ? 128 : 0);
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%%0], [%%1, {%%2, %%3, %%4}], [%%5], %%6;"
                   :: "r"(smem_u32(sm + slot * CAP)), "l"(tm), "r"(0), "r"(ks * G), "r"(rd.e * TILES + rd.tile0),
                      "r"(smem_u32(&full[slot])), "l"(pol) : "memory");
    }
  } else {
    issue_w(sm, rd, ks, slot, lane, Wg, TILES, pol);
  }
}
DEV void issue_x(unsigned char* sm, const Round& rd, int ks, int slot, int lane, const unsigned char* Xg, u64 pol) {
  u64* full = (u64*)(sm + BAR_OFF);
  if (lane == 31) {
    const u32 xb = rd.xb;
    bulk_g2s(smem_u32(sm + slot * CAP + 8 * (rd.kc >> 6) * GRP), Xg + rd.seg + (u32)ks * xb, xb, smem_u32(&full[slot]), pol);
  }
}
DEV void wait_segment(const u32* gcnt, const Round& rd, int lane) {
  if (lane == 31) {
    while (ld_acquire(gcnt) < gridDim.x) { }
    fence_proxy_async();
  }
  __syncwarp();
}
static_assert(NPMAX <= 2 * MW_MAX, "per-(expert, pass) tile counts live in the routing's mask/wpre scratch");


__device__ __noinline__ void combine_tok(const int* __restrict__ ids, const float* __restrict__ tw, int M, int ls, int lc, int lane) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int* info = (const int*)(sm + INFO_OFF);
  const int* list = (const int*)(sm + LIST_OFF);
  int* tsx = (int*)(sm + WPRE_OFF);
  float* twt = (float*)(sm + WPRE_OFF + 256);
  const int G9 = (int)gridDim.x;
  const int nt = (int)blockIdx.x < M ? (M - 1 - (int)blockIdx.x) / G9 + 1 : 0;
  for (int j = 0; j < nt; ++j) {
    const int i = ((int)blockIdx.x + j * G9) * 8 + lane;
    const int e = ids[i] - ls;
    int sx = -1;
    if ((unsigned)e < (unsigned)lc) {
      const int o = info[I_OFF + e];
      int lo = o, hi = info[I_OFF + e + 1] - 1;
      while (lo < hi) { const int mid = (lo + hi) >> 1; if (list[mid] < i) lo = mid + 1; else hi = mid; }
      sx = info[I_RANK + e] * NPMAX + (lo - o) / NMAX;
    }
    tsx[j * 8 + lane] = sx;
    twt[j * 8 + lane] = tw[i];
  }
}
__device__ __noinline__ void combine_tail(const int* __restrict__ ids, const float* __restrict__ tw, const float* zbuf, const float* ss, u16* out,
                   u32* gbar, u32* gcnt, u32* pool, int M, int ls, int lc) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int* info = (const int*)(sm + INFO_OFF);
  const int* list = (const int*)(sm + LIST_OFF);
  u32* g2c = gcnt + RT_OFF + 192;
  {
      if (warp < NCW) {
        float* red = (float*)sm;
        const int* tsx = (const int*)(sm + WPRE_OFF);
        const float* twt = (const float*)(sm + WPRE_OFF + 256);
        volatile int* tpk = (volatile int*)(sm + 2048 + 512);
        const int G9 = (int)gridDim.x;
        const int nt = (int)blockIdx.x < M ? (M - 1 - (int)blockIdx.x) / G9 + 1 : 0;
        asm volatile("bar.sync 4, 288;" ::: "memory");
        u32 dm = 0u;
        int left = nt;
        for (int r = 0; left > 0; ++r) {
          if (warp == 0) {
            int p0 = -1, p1 = -1;
            while (p0 < 0) {
              for (int j = 0; j < nt; ++j) {
                if ((dm >> j) & 1u) continue;
                const int sx = lane < 8 ? tsx[j * 8 + lane] : -1;
                u32 v = 256u;
                if (sx >= 0) asm volatile("ld.relaxed.gpu.global.u32 %%0, [%%1];" : "=r"(v) : "l"(g2c + sx) : "memory");
                if (__all_sync(0xffffffffu, v >= 256u)) { if (p0 < 0) p0 = j; }
              }
            }
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            if (lane == 0) { tpk[2 * (r & 1)] = p0; tpk[2 * (r & 1) + 1] = p1; }
          }
          asm volatile("bar.sync 1, 256;" ::: "memory");
          const int j = tpk[2 * (r & 1)], jb = tpk[2 * (r & 1) + 1];
          dm |= 1u << j;
          --left;
          if (jb >= 0) { dm |= 1u << jb; --left; }
          if (left == 0) asm volatile("bar.arrive 3, 288;" ::: "memory");
          const int i0 = ((int)blockIdx.x + j * G9) * 8;
          const float wt = lane < 8 ? twt[j * 8 + lane] : 0.f;
          unsigned m = __ballot_sync(0xffffffffu, lane < 8 && tsx[j * 8 + (lane & 7)] >= 0);
          float acc[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) acc[i] = 0.f;
          while (m) {
            int kq[4];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) { kq[jj] = m ? __ffs(m) - 1 : -1; m &= m - 1u; }
            float4 v[4][4];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
              if (kq[jj] >= 0) {
                const float4* zp = (const float4*)(zbuf + (size_t)(i0 + kq[jj]) * 4096 + tid * 16);
#pragma unroll
                for (int q = 0; q < 4; ++q) v[jj][q] = ldcg_f4(zp + q);
              }
            }
            float sq[4];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
              sq[jj] = 0.f;
              if (kq[jj] >= 0) {
#pragma unroll
                for (int q = 0; q < 4; ++q) sq[jj] += v[jj][q].x * v[jj][q].x + v[jj][q].y * v[jj][q].y + v[jj][q].z * v[jj][q].z + v[jj][q].w * v[jj][q].w;
              }
#pragma unroll
              for (int o = 16; o > 0; o >>= 1) sq[jj] += __shfl_xor_sync(0xffffffffu, sq[jj], o);
            }
            if (lane == 0) { red[warp * 4] = sq[0]; red[warp * 4 + 1] = sq[1]; red[warp * 4 + 2] = sq[2]; red[warp * 4 + 3] = sq[3]; }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            float tot[4];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
              tot[jj] = 0.f;
#pragma unroll
              for (int w = 0; w < 8; ++w) tot[jj] += red[w * 4 + jj];
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
              if (kq[jj] >= 0) {
                const float r = rsqrtf(tot[jj] * (1.f / 4096.f) + 1e-8f), c = __shfl_sync(0xffffffffu, wt, kq[jj]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  acc[4 * q] += (v[jj][q].x * r) * c; acc[4 * q + 1] += (v[jj][q].y * r) * c;
                  acc[4 * q + 2] += (v[jj][q].z * r) * c; acc[4 * q + 3] += (v[jj][q].w * r) * c;
                }
              }
            }
          }
          uint4 o0, o1;
          o0.x = f2bf2(acc[0], acc[1]); o0.y = f2bf2(acc[2], acc[3]); o0.z = f2bf2(acc[4], acc[5]); o0.w = f2bf2(acc[6], acc[7]);
          o1.x = f2bf2(acc[8], acc[9]); o1.y = f2bf2(acc[10], acc[11]); o1.z = f2bf2(acc[12], acc[13]); o1.w = f2bf2(acc[14], acc[15]);
          uint4* op = (uint4*)(out + (size_t)(i0 >> 3) * 4096 + tid * 16);
          op[0] = o0; op[1] = o1;
        }
        if (nt == 0) asm volatile("bar.arrive 3, 288;" ::: "memory");
      } else if (warp == NCW + 1) {
        asm volatile("bar.sync 3, 288;" ::: "memory");
        unsigned long long v9 = 0ull;
        // Lane 0's acquire fence follows its own atomic, before the shuffle hands the count to the warp.
        if (lane == 0) { fence_rel(); v9 = atomicAdd((unsigned long long*)(gbar + 2), 1ull); fence_rel(); }
        v9 = __shfl_sync(0xffffffffu, v9, 0);
        if ((v9 + 1ull) %% (unsigned long long)gridDim.x == 0ull) {
          fence_rel();
          for (int i = lane; i < 64 * NPMAX; i += 32) gcnt[i] = 0u;
          for (int i = lane; i <= 32 * NPMAX; i += 32) gcnt[RT_OFF + i] = 0u;
          for (int i = lane; i < 32 * NPMAX; i += 32) g2c[i] = 0u;
          if (lane == 0) { pool[0] = 0u; pool[1] = 0u; }
        }
      }
  }
}
DEV void moe_body1(const unsigned char* __restrict__ Xsrc, unsigned char* Xg, const int* __restrict__ ids,
                   const float* __restrict__ tw, const unsigned char* __restrict__ W13, const unsigned char* __restrict__ W2,
                   const float* __restrict__ gs13, const float* __restrict__ gs2, const float* __restrict__ nw,
                   unsigned char* interg, float* zbuf, float* ss, u16* out, u32* gbar, u32* gcnt, u32* pool, int M, int ls,
                   int lc, int pool_pct, const unsigned char* __restrict__ tmaps) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  u64* full = (u64*)(sm + BAR_OFF);
  u64* empty = full + STAGES;
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCW); }
    { u64* q9 = (u64*)((int*)(sm + INFO_OFF) + 432); for (int i = 0; i < 4; ++i) { mbar_init(&q9[i], NCW); mbar_init(&q9[4 + i], 1); } }
    { u64* q9 = (u64*)((int*)(sm + INFO_OFF) + 448); mbar_init(&q9[0], 1); mbar_init(&q9[1], 1); mbar_init(&q9[2], 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const float gsv = tid < 32 ? gs13[tid] : 0.f, gsv2 = tid < 32 ? gs2[tid] : 0.f;
  griddep_wait();
  if (tid == 0) {
    const u32 tot = (u32)M * 8192u;
    const u32 per = ((tot + gridDim.x - 1) / gridDim.x + 255u) & ~255u;
    const u32 lo = blockIdx.x * per;
    if (lo < tot) asm volatile("cp.async.bulk.prefetch.L2.global [%%0], %%1;" :: "l"(Xsrc + lo), "r"(min(per, tot - lo)) : "memory");
  }
  build_routing(ids, M, ls, lc, 512, sm, tid, pool_pct, gsv, 0, gcnt + RT_OFF);
  if (tid < 32) ((float*)(sm + INFO_OFF))[I_GS + 32 + tid] = gsv2 * 128.f;
  __syncthreads();
  const int* info = (const int*)(sm + INFO_OFF);
  const int* list = (const int*)(sm + LIST_OFF);
  const Pos start = {info[I_POS], info[I_POS + 1], info[I_POS + 2]};
  const Pos end = {info[I_POS + 3], info[I_POS + 4], info[I_POS + 5]};
  u32* kcnt = gcnt + 32 * NPMAX;
  u32* g2c = gcnt + RT_OFF + 192;
  u32* rl = gcnt + RT_OFF;
  float* ssk = M >= 128 ? nullptr : ss;

  if (warp == NCW) {
    const u64 pf = pol_first(), pl = pol_last();
    int* seg = (int*)(sm + MASK_OFF);
    for (int i = lane; i < 32 * NPMAX; i += 32) seg[i] = 0;
    __syncwarp();
    int* desc = (int*)(sm + INFO_OFF) + I_DESC;
    int pool0 = info[I_POOL0], etot = info[I_ETOT];
    int slot = 0; u32 ph = 0;
    Pos pos = start;
    bool in_static = true;
    int k = 0, px = 0, pe = 0, phase = 1, TL = 512;
    bool creq = false, g2f = true;
    int ncl = 0;
    u64* cb9 = (u64*)((int*)(sm + INFO_OFF) + 448);
    const volatile int* cw9 = (const volatile int*)(sm + INFO_OFF) + 454;
    int nsidx = 0;
    for (int a = 0; a < info[I_NACT]; ++a) nsidx += info[I_ANP + a];
    auto gen = [&](Round& rd) -> bool {
      if (in_static) {
        if (!pos_eq(pos, end)) {
          round_params(info, pos, end, 512, rd);
          if (lane == 0) { int* d = desc + (k %% NDESC) * 4; d[0] = pos.a; d[1] = pos.l; d[2] = pos.p; d[3] = rd.r | (1 << 8); seg[rd.sidx] += rd.r; }
          next_round(info, 512, pos, rd.r);
          if (!creq && pos_eq(pos, end)) { if (lane == 0) mbar_arrive(&cb9[0]); creq = true; }
          return true;
        }
        in_static = false;
      }
      if (phase == 2) {
        int i = 0;
        if (g2f) {
          mbar_wait(&cb9[2], 0u);
          i = cw9[1];
        } else {
          if (lane == 0) i = (int)atomicAdd(pool + 1, 1u);
          i = __shfl_sync(0xffffffffu, i, 0);
        }
        if (i >= 32 * nsidx) { g2f = false; return false; }
        u32 v = 0;
        if (g2f) {
          v = (u32)cw9[2];
          g2f = false;
        } else {
          if (lane == 31) { while ((v = ld_acquire(rl + 1 + (i >> 5))) == 0u) { } fence_proxy_async(); }
          v = __shfl_sync(0xffffffffu, v, 31);
        }
        const int sidx = (int)v - 1, a = sidx / NPMAX;
        Pos q = {a, (i & 31) * 8, sidx - a * NPMAX};
        round_params(info, q, q, 256, rd, 8);
        if (lane == 0) { int* d = desc + (k %% NDESC) * 4; d[0] = q.a; d[1] = q.l; d[2] = q.p; d[3] = 8 | (2 << 8); }
        return true;
      }
      if (px >= pe) {
        int i = 0;
        if (lane == 0) {
          if (!creq) mbar_arrive(&cb9[0]);
          mbar_wait(&cb9[1], (u32)ncl & 1u);
          i = cw9[0];
        }
        creq = false;
        ++ncl;
        i = __shfl_sync(0xffffffffu, i, 0);
        const int EA = (((etot - pool0) * 3) / 4) & ~7, nA = EA >> 3;
        if (i < nA) { px = pool0 + 8 * i; pe = px + 8; }
        else { px = pool0 + EA + POOL_TAIL * (i - nA); pe = px + POOL_TAIL; }
        if (px >= etot) return false;
        pe = min(pe, etot);
        if (lane == 0) mbar_arrive(&cb9[0]);
        creq = true;
      }
      const int sh = phase - 1;
      Pos q = decode_elem_t(info, px, sh);
      const int np = info[I_ANP + q.a];
      const int eb = info[I_EBASE + q.a] >> sh;
      const int rel = px - eb;
      const int bound = np == 1 ? (info[I_EBASE + q.a + 1] >> sh) : eb + (rel / 8 + 1) * 8;
      const int r = min(pe, bound) - px;
      px += r;
      round_params(info, q, q, TL, rd, r);
      if (lane == 0) { int* d = desc + (k %% NDESC) * 4; d[0] = q.a; d[1] = q.l; d[2] = q.p; d[3] = r | (phase << 8); if (phase == 1) seg[rd.sidx] += r; }
      return true;
    };
    auto desc_round = [&](int kk, Round& rd) {
      const int* d = desc + (kk %% NDESC) * 4;
      Pos q = {d[0], d[1], d[2]};
      round_params(info, q, q, 512, rd, d[3] & 255);
    };
    Round rd;
    bool have = gen(rd);
    int ks = 0, pre = 0;
    bool xok = false;
    while (have && pre < STAGES) {
      if (lane == 0) mbar_expect_tx(&full[slot], stage_bytes(rd));
      __syncwarp();
      issue_wt(sm, rd, ks, slot, lane, W13, 512, rd.np > 1 ? pl : pf, tmaps);
      ++pre;
      if (++slot == STAGES) { slot = 0; ph ^= 1u; }
      if (++ks == rd.nst) { ks = 0; ++k; have = gen(rd); }
    }
    {
      int kk = 0, ks2 = 0;
      Round r2;
      if (pre > 0) desc_round(0, r2);
      for (int i = 0; i < pre; ++i) {
        if (ks2 == 0 && !xok) { wait_segment(gcnt, r2, lane); xok = true; }
        issue_x(sm, r2, ks2, i, lane, Xg, pl);
        if (++ks2 == r2.nst) { ks2 = 0; ++kk; if (i + 1 < pre) desc_round(kk, r2); }
      }
    }
    int sc = pre;
    while (true) {
      if (!have) {
        if (phase == 2) break;
        u32 ok = 0u;
        if (lane == 0) ok = mbar_test(&cb9[2], 0u);
        const bool nb = __shfl_sync(0xffffffffu, ok, 0) != 0u;
        for (int b = 0; b < (nb ? 0 : 8); ++b) {
          mbar_wait(&empty[slot], ph ^ 1u);
          if (lane == 0) { if (b == 0) { int* d = desc + (k %% NDESC) * 4; d[0] = -3; d[3] = 0; } mbar_expect_tx(&full[slot], 0u); }
          __syncwarp();
          if (++slot == STAGES) { slot = 0; ph ^= 1u; }
        }
        if (!nb) ++k;
        phase = 2; TL = 256; ks = 0; px = 0; pe = 0; pool0 = 0; etot = info[I_ETOT] >> 1;
        have = gen(rd);
        continue;
      }
      mbar_wait(&empty[slot], ph ^ 1u);
      if (phase == 1 && ks == 0 && !xok) { wait_segment(gcnt, rd, lane); xok = true; }
      if (lane == 0) mbar_expect_tx(&full[slot], stage_bytes(rd));
      __syncwarp();
      issue_wt(sm, rd, ks, slot, lane, phase == 1 ? W13 : W2, TL, rd.np > 1 ? pl : pf, phase == 1 ? tmaps : tmaps + 256);
      issue_x(sm, rd, ks, slot, lane, phase == 1 ? Xg : interg, pl);
      if (++slot == STAGES) { slot = 0; ph ^= 1u; }
      if (++ks == rd.nst) { ks = 0; ++k; have = gen(rd); }
    }
    mbar_wait(&empty[slot], ph ^ 1u);
    if (lane == 0) { int* d = desc + (k %% NDESC) * 4; d[0] = -1; mbar_expect_tx(&full[slot], 0u); }
    __syncwarp();
  } else if (warp == NCW + 1) {
    asm volatile("bar.sync 2, 288;" ::: "memory");
    if (lane == 0) { fence_rel(); atomicAdd(gcnt, 1u); }
    __syncwarp();
    u64* q9 = (u64*)((int*)(sm + INFO_OFF) + 432);
    const volatile int* r9 = (const volatile int*)(sm + INFO_OFF) + 424;
    for (int q = 0;; ++q) {
      const int pi = q & 3;
      mbar_wait(&q9[pi], (u32)(q >> 2) & 1u);
      const int sidx = r9[2 * pi], cnt = r9[2 * pi + 1];
      if (sidx < 0) break;
      if (lane == 0 && sidx >= 32 * NPMAX) {
        fence_rel();
        atomicAdd(gcnt + RT_OFF + 192 + (sidx - 32 * NPMAX), (u32)cnt);
      } else if (lane == 0) {
        fence_rel();
        const u32 old = atomicAdd(kcnt + sidx, (u32)cnt);
        if (old + (u32)cnt == 512u) {
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          const u32 j = atomicAdd(rl, 1u);
          asm volatile("st.release.gpu.global.u32 [%%0], %%1;" :: "l"(rl + 1 + j), "r"((u32)sidx + 1u) : "memory");
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&q9[4 + pi]);
    }
  } else if (warp == NCW + 2) {
    if (M >= 128 && M <= 8 * (int)gridDim.x) {
      if (lane < 8) combine_tok(ids, tw, M, ls, lc, lane);
      __syncwarp();
      asm volatile("bar.arrive 4, 288;" ::: "memory");
    }
    if (lane == 0) {
      u64* q9 = (u64*)((int*)(sm + INFO_OFF) + 448);
      volatile int* r9 = (volatile int*)(sm + INFO_OFF) + 454;
      const int p0 = info[I_POOL0], et = info[I_ETOT];
      const int EA = (((et - p0) * 3) / 4) & ~7, nA = EA >> 3;
      for (int c = 0;; ++c) {
        mbar_wait(&q9[0], (u32)c & 1u);
        const int i = (int)atomicAdd(pool, 1u);
        r9[0] = i;
        mbar_arrive(&q9[1]);
        if ((i < nA ? p0 + 8 * i : p0 + EA + POOL_TAIL * (i - nA)) >= et) break;
      }
      int ns = 0;
      for (int a = 0; a < info[I_NACT]; ++a) ns += info[I_ANP + a];
      const int j = (int)atomicAdd(pool + 1, 1u);
      u32 v = 0u;
      if (j < 32 * ns) {
        const u32* e = rl + 1 + (j >> 5);
        do { asm volatile("ld.relaxed.gpu.global.u32 %%0, [%%1];" : "=r"(v) : "l"(e) : "memory"); } while (v == 0u);
        v = ld_acquire(e);
        fence_proxy_async();
      }
      r9[1] = j;
      r9[2] = (int)v;
      mbar_arrive(&q9[2]);
    }
    __syncwarp();
  } else if (warp > NCW) {
  } else {
    {
      const int P = info[I_OFF + 32];
      for (int it = blockIdx.x * 256 + tid; it < P * 64; it += gridDim.x * 256) {
        const int grp = it / P, q = it - grp * P;
        int e = 0;
        while (info[I_OFF + e + 1] <= q) ++e;
        const int a = info[I_RANK + e];
        int rel = q - info[I_OFF + e];
        int p = rel / NMAX, j = rel - p * NMAX;
        int n = min(NMAX, info[I_AN + a] - p * NMAX);
        int kc = choose_kc(n), xs = 2 * kc + 16;
        const uint4* src = (const uint4*)(Xsrc + (size_t)(list[q] >> 3) * 8192) + grp * 8;
        uint4 v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = src[u];
        const int ksi = (grp * 64) / kc, gq = grp - ksi * (kc >> 6);
        unsigned char* segp = Xg + (u32)info[I_ASEG + a] + (u32)p * PASS_BYTES;
        if (use_wg(n)) {
          const int Np = npad8(n);
          u32 w[32];
#pragma unroll
          for (int u = 0; u < 8; ++u) { w[4 * u] = v[u].x; w[4 * u + 1] = v[u].y; w[4 * u + 2] = v[u].z; w[4 * u + 3] = v[u].w; }
          unsigned char* d0 = segp + (u32)j * 16 + (u32)ksi * (u32)(Np * kc * 2) + (u32)(gq * 8) * (u32)(Np * 16);
#pragma unroll
          for (int b = 0; b < 8; ++b) *(uint4*)(d0 + b * Np * 16) = make_uint4(w[b], w[8 + b], w[16 + b], w[24 + b]);
        } else {
          unsigned char* d0 = segp + (u32)j * xs + (u32)ksi * (u32)(n * xs) + gq * 128;
#pragma unroll
          for (int u = 0; u < 8; ++u) *(uint4*)(d0 + u * 16) = v[u];
        }
      }
      asm volatile("bar.arrive 2, 288;" ::: "memory");
    }
    int slot = 0; u32 ph = 0;
    const int* desc = (const int*)(sm + INFO_OFF) + I_DESC;
    int csidx = -1, ccnt = 0;
    int pubk = 0;
    for (int k = 0;; ++k) {
      mbar_wait(&full[slot], ph);
      const volatile int* d = desc + (k %% NDESC) * 4;
      const int d0 = d[0], d3 = d[3];
      const int nsidx = (d0 >= 0 && ((d3 >> 8) == 1 || (M >= 128 && M <= 8 * (int)gridDim.x))) ? d0 * NPMAX + d[2] + ((d3 >> 8) == 2 ? 32 * NPMAX : 0) : -2;
      if (nsidx != csidx) {
        if (csidx >= 0) {
          u64* q9 = (u64*)((int*)(sm + INFO_OFF) + 432);
          int* r9 = (int*)(sm + INFO_OFF) + 424;
          const int pi = pubk & 3;
          if (tid == 0) { mbar_wait(&q9[4 + pi], ((u32)(pubk >> 2) & 1u) ^ 1u); r9[2 * pi] = csidx; r9[2 * pi + 1] = ccnt; }
          __syncwarp();
          if (lane == 0) mbar_arrive(&q9[pi]);
          ++pubk;
        }
        csidx = nsidx; ccnt = 0;
      }
      if (d0 == -1) break;
      if (d0 == -3) {
        for (int b = 0; b < 8; ++b) {
          if (b) mbar_wait(&full[slot], ph);
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty[slot]);
          if (++slot == STAGES) { slot = 0; ph ^= 1u; }
        }
        continue;
      }
      const int phs = d3 >> 8;
      Pos pos = {d0, d[1], d[2]};
      Round rd;
      round_params(info, pos, pos, phs == 1 ? 512 : 256, rd, d3 & 255);
      ccnt += rd.r;
      dispatch(phs, (rd.n + 7) >> 3, sm, rd, warp, lane, slot, ph, gs13, nw, interg, zbuf, ssk);
    }
    {
      u64* q9 = (u64*)((int*)(sm + INFO_OFF) + 432);
      int* r9 = (int*)(sm + INFO_OFF) + 424;
      const int pi = pubk & 3;
      if (tid == 0) { mbar_wait(&q9[4 + pi], ((u32)(pubk >> 2) & 1u) ^ 1u); r9[2 * pi] = -1; r9[2 * pi + 1] = 0; }
      __syncwarp();
      if (lane == 0) mbar_arrive(&q9[pi]);
    }
  }
    if (M >= 128 && M <= 8 * (int)gridDim.x) {
      combine_tail(ids, tw, zbuf, ss, out, gbar, gcnt, pool, M, ls, lc);
      return;
    }
    const int t0c = blockIdx.x;
    int e0c = -1; float w0c = 0.f;
    if (M >= 128 && t0c < M && tid < 256 && lane < 8) { e0c = ids[t0c * 8 + lane] - ls; w0c = tw[t0c * 8 + lane]; }
    grid_barrier(gbar, tid);
    if (blockIdx.x == 0) {
      for (int i = tid; i < 64 * NPMAX; i += NTHREADS) gcnt[i] = 0u;
      for (int i = tid; i < 32 * NPMAX; i += NTHREADS) gcnt[RT_OFF + 1 + i] = 0u;
      if (tid == 0) { pool[0] = 0u; pool[1] = 0u; gcnt[RT_OFF] = 0u; }
    }
    if (M >= 128) {
      float* red = (float*)sm;
      if (tid < 256) {
        for (int t = blockIdx.x; t < M; t += gridDim.x) {
          const int i0 = t * 8;
          int e = e0c; float wt = w0c;
          if (t != t0c) { e = lane < 8 ? ids[i0 + lane] - ls : -1; wt = lane < 8 ? tw[i0 + lane] : 0.f; }
          const bool okl = lane < 8 && (unsigned)e < (unsigned)lc;
          unsigned m = __ballot_sync(0xffffffffu, okl);
          float acc[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) acc[i] = 0.f;
          while (m) {
            int kq[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { kq[j] = m ? __ffs(m) - 1 : -1; m &= m - 1u; }
            float4 v[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (kq[j] >= 0) {
                const float4* zp = (const float4*)(zbuf + (size_t)(i0 + kq[j]) * 4096 + tid * 16);
#pragma unroll
                for (int q = 0; q < 4; ++q) v[j][q] = ldcg_f4(zp + q);
              }
            }
            float sq[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              sq[j] = 0.f;
              if (kq[j] >= 0) {
#pragma unroll
                for (int q = 0; q < 4; ++q) sq[j] += v[j][q].x * v[j][q].x + v[j][q].y * v[j][q].y + v[j][q].z * v[j][q].z + v[j][q].w * v[j][q].w;
              }
#pragma unroll
              for (int o = 16; o > 0; o >>= 1) sq[j] += __shfl_xor_sync(0xffffffffu, sq[j], o);
            }
            if (lane == 0) { red[warp * 4] = sq[0]; red[warp * 4 + 1] = sq[1]; red[warp * 4 + 2] = sq[2]; red[warp * 4 + 3] = sq[3]; }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            float tot[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              tot[j] = 0.f;
#pragma unroll
              for (int w = 0; w < 8; ++w) tot[j] += red[w * 4 + j];
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (kq[j] >= 0) {
                const float r = rsqrtf(tot[j] * (1.f / 4096.f) + 1e-8f), c = __shfl_sync(0xffffffffu, wt, kq[j]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  acc[4 * q] += (v[j][q].x * r) * c; acc[4 * q + 1] += (v[j][q].y * r) * c;
                  acc[4 * q + 2] += (v[j][q].z * r) * c; acc[4 * q + 3] += (v[j][q].w * r) * c;
                }
              }
            }
          }
          uint4 o0, o1;
          o0.x = f2bf2(acc[0], acc[1]); o0.y = f2bf2(acc[2], acc[3]); o0.z = f2bf2(acc[4], acc[5]); o0.w = f2bf2(acc[6], acc[7]);
          o1.x = f2bf2(acc[8], acc[9]); o1.y = f2bf2(acc[10], acc[11]); o1.z = f2bf2(acc[12], acc[13]); o1.w = f2bf2(acc[14], acc[15]);
          uint4* op = (uint4*)(out + (size_t)t * 4096 + tid * 16);
          op[0] = o0; op[1] = o1;
        }
      }
    } else if (warp < 8) {
      for (int u = blockIdx.x + gridDim.x * warp; u < M * 32; u += gridDim.x * 8) {
        const int t = u >> 5, col = (u & 31) * 128 + lane * 4, i0 = t * 8;
        const int e = lane < 8 ? ids[i0 + lane] - ls : -1;
        const bool okl = (unsigned)e < (unsigned)lc;
        const float wl = okl ? tw[i0 + lane] : 0.f;
        const unsigned m = __ballot_sync(0xffffffffu, okl);
        float4 v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
          v[k] = ((m >> k) & 1u) ? ldcg_f4((const float4*)(zbuf + (size_t)(i0 + k) * 4096 + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          if ((m >> k) & 1u) {
            const float* sp = ss + (size_t)(i0 + k) * 256 + lane * 8;
            const float4 p0 = ldcg_f4((const float4*)sp), p1 = ldcg_f4((const float4*)(sp + 4));
            float tot = ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
            const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f), w = __shfl_sync(0xffffffffu, wl, k);
            a0 += (v[k].x * r) * w; a1 += (v[k].y * r) * w; a2 += (v[k].z * r) * w; a3 += (v[k].w * r) * w;
          }
        }
        *(uint2*)(out + (size_t)t * 4096 + col) = make_uint2(f2bf2(a0, a1), f2bf2(a2, a3));
      }
    }
}


extern "C" __global__ void __launch_bounds__(NTHREADS, %(CTAS)d)
moe_gemm_one(const unsigned char* X, unsigned char* Xg, const int* ids, const float* tw, const unsigned char* W13,
             const unsigned char* W2, const float* gs13, const float* gs2, const float* nw, unsigned char* interg, float* zbuf,
             float* ss, u16* out, u32* gbar, u32* gcnt, u32* pool, long long M, long long ls, long long lc, long long pp,
             const unsigned char* tmaps) {
  moe_body1(X, Xg, ids, tw, W13, W2, gs13, gs2, nw, interg, zbuf, ss, out, gbar, gcnt, pool, (int)M, (int)ls, (int)lc, (int)pp, tmaps);
}
'''

# mma1 / mma2 builds.
_SRC_A = _CU_PRELUDE + _A_HEAD + _CU_HELPERS + _A_ROUTING + _CU_TILES + _A_ROUND + _CU_STAGE + _A_MAIN
# wgmma build.
_SRC_W = _CU_PRELUDE + _W_HEAD + _CU_HELPERS + _W_ROUTING + _CU_TILES + _W_ROUND + _CU_STAGE + _W_MAIN


def _check(r):
    err = r[0] if isinstance(r, tuple) else r
    if int(err) != 0:
        raise RuntimeError(f"CUDA driver/NVRTC error {err}")
    if isinstance(r, tuple):
        return r[1] if len(r) == 2 else r[1:]
    return None


def _wgmma_src():
    """wgmma_rs4 for N = 16, 32, 48, 64: four m64nNk16 BF16 wgmmas (A in registers, B in shared memory) in one asm."""
    out = []
    for n in (16, 32, 48, 64):
        nr = n // 2
        d = ", ".join(f"%{i}" for i in range(nr))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        a_ops = ", ".join(f'"r"(a[{s_}][{v}])' for s_ in range(4) for v in range(4))
        lines = [f'"{{\\n.reg .pred p;\\n.reg .b64 d1, d2, d3;\\nsetp.ne.b32 p, 1, 0;\\n"',
                 f'"add.s64 d1, %{nr + 16}, {2 * n};\\nadd.s64 d2, %{nr + 16}, {4 * n};\\nadd.s64 d3, %{nr + 16}, {6 * n};\\n"']
        for s_ in range(4):
            dd = f"%{nr + 16}" if s_ == 0 else f"d{s_}"
            aa = ", ".join(f"%{nr + 4 * s_ + v}" for v in range(4))
            lines.append(f'"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{d}}}, {{{aa}}}, {dd}, p, 1, 1, 0;\\n"')
        lines.append('"}\\n"')
        out.append(f'DEV void wgmma_rs4(float (&d)[{nr}], const u32 (&a)[4][4], u64 desc) {{\n'
                   f'  asm volatile(' + "\n    ".join(lines) + f'\n    : {cons} : {a_ops}, "l"(desc));\n}}\n')
    return "".join(out)


_COMMON = dict(NMAX=NMAX, NEQ=NEQ, INFO_BYTES=INFO_BYTES, NPMAX=NPMAX)


MMA2_MAX = 63


def _build_cfg(name):
    if name == "mma2":
        return dict(STAGES=2, CAP=CAP, MMAX=MMA2_MAX, MW_MAX=(MMA2_MAX + 31) // 32, CTAS=2)
    return _CFG_SMALL if name in _SMALL else _CFG_BIG


# Threads per CTA: the wgmma build adds two warps (64 threads), one that signals
# finished rounds to the other CTAs (the cross-CTA sync) and one that runs the
# dataflow combine of the expert outputs; the mma builds use NTHREADS.
_BUILD_THREADS = {"mma1": NTHREADS, "mma2": NTHREADS, "wgmma": NTHREADS + 64}


def _sources():
    """{build name: (CUDA source, kernel names)} of the three builds."""
    src = {}
    for nt in MMA_NT:
        nm = f"mma{nt}"
        small = dict(NMAX=16, NPMAX=(MMA2_MAX + 15) // 16) if nt == 2 else {}
        units = ONE_UNITS[nt == 1]
        src[nm] = (
            _SRC_A
            % dict(
                _COMMON,
                **small,
                NTMAX=nt,
                XDIRECT=XDIRECT,
                PU1=units[0],
                PU2=units[1],
                **_build_cfg(nm),
            ),
            ("moe_gemm_one",),
        )
    src["wgmma"] = (
        _SRC_W
        % dict(
            _COMMON,
            POOL_TAIL=POOL_TAIL,
            WG_MIN=WG_MIN,
            WGMMA=_wgmma_src(),
            NTMAX=(WG_MIN - 1 + 7) // 8,
            **_build_cfg("wgmma"),
        ),
        ("moe_gemm_one",),
    )
    return src


class _NvrtcBuild:
    """One source compiled with NVRTC (cubin cached by nvrtc.compile_cubin); launched with cuLaunchKernelEx."""

    def __init__(self, name, src, fnames):
        self.smem = _smem(_build_cfg(name))
        self.ctas = _build_cfg(name)["CTAS"]
        self.nthreads = _BUILD_THREADS[name]
        self.module = _nv.load_module(_nv.compile_cubin(src, f"muse_moe_{name}"))
        self.fns = {}
        attr = _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        for fn in fnames:
            f = _check(_cu.cuModuleGetFunction(self.module, fn.encode()))
            _check(_cu.cuFuncSetAttribute(f, attr, self.smem))
            # The kernels sync across the whole grid, so every CTA must be resident at once.
            occ = _check(_cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, self.nthreads, self.smem))
            if occ < self.ctas:
                raise RuntimeError(f"Muse Spark Hopper MoE {name}/{fn}: {occ} CTAs per SM fit, the grid needs {self.ctas}")
            self.fns[fn] = f

    def launch(self, fn, grid, stream, args, pdl=False):
        _nv.launch(self.fns[fn], grid * self.ctas, self.nthreads, stream, _nv.pointers(args), smem=self.smem, pdl=pdl)


_BUILDS = None
_COUNTERS = {}


def builds():
    """Compile (or load from the cubin cache) the three builds: mma1, mma2 and wgmma."""
    global _BUILDS
    if _BUILDS is None:
        _BUILDS = {name: _NvrtcBuild(name, src, fnames) for name, (src, fnames) in _sources().items()}
    return _BUILDS


def _counters(dev):
    """Per-device work counters, one set per build."""
    key = (dev.type, dev.index)
    c = _COUNTERS.get(key)
    if c is None:
        def one():
            return {"gbar": torch.zeros(4, dtype=torch.int32, device=dev),
                    "gcnt": torch.zeros(64 * NPMAX + 64 + 8 * MMAX, dtype=torch.int32, device=dev),
                    "pool": torch.zeros(2, dtype=torch.int32, device=dev),
                    "ss1": torch.zeros(2 * MMAX * 8, dtype=torch.float32, device=dev)}
        c = {name: one() for name in ("wgmma",) + tuple(f"mma{nt}" for nt in MMA_NT)}
        _COUNTERS[key] = c
    return c


def _tmaps(w13p, w2p):
    """TMA tensor maps of the repacked weights for the wgmma build (8- and 4-tile boxes)."""
    raw = b""
    for t in (w13p, w2p):
        ntiles = t.shape[0] * t.shape[1]
        for G in (8, 4):
            m = _check(_cu.cuTensorMapEncodeTiled(
                _cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, t.data_ptr(),
                [_cu.cuuint64_t(144), _cu.cuuint64_t(64), _cu.cuuint64_t(ntiles)],
                [_cu.cuuint64_t(576), _cu.cuuint64_t(64 * 576)],
                [_cu.cuuint32_t(144), _cu.cuuint32_t(G), _cu.cuuint32_t(8)],
                [_cu.cuuint32_t(1), _cu.cuuint32_t(1), _cu.cuuint32_t(1)],
                _cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, _cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
                _cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                _cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE))
            raw += b"".join(int(v).to_bytes(8, "little") for v in m.opaque)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(w13p.device)


@torch.no_grad()
def prepare_layer(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, norm_weight):
    """One layer's local experts in the kernels' layout, built from SGLang's tensors (the caller frees those)."""
    if tuple(w13.shape) != (N_LOCAL, 2 * D, D // 2) or tuple(w2.shape) != (N_LOCAL, D, D // 2):
        raise ValueError(f"expected 32 local experts of 4096 x 4096, got w13 {tuple(w13.shape)} w2 {tuple(w2.shape)}")
    dev = w13.device
    w13p = _repack(w13, w13_sf, True)
    w2p = _repack(w2, w2_sf, False)
    return {
        "w13p": w13p,
        "w2p": w2p,
        "gs13": w13_gs.to(torch.bfloat16).float().contiguous(),
        "gs2": w2_gs.to(torch.bfloat16).float().contiguous(),
        "nw": norm_weight.to(torch.bfloat16).float().contiguous(),
        "nsm": torch.cuda.get_device_properties(dev).multi_processor_count,
        "counters": _counters(dev),
        "tmaps": _tmaps(w13p, w2p),
    }


def run(state, x, ids, tw, local_start):
    """out[t] = sum over t's routes to this rank's experts of w * norm(expert(x[t])); [T, 4096] BF16."""
    M = x.shape[0]
    out = torch.empty((M, D), dtype=torch.bfloat16, device=x.device)
    for t0 in range(0, M, MMAX):
        t1 = min(M, t0 + MMAX)
        n = t1 - t0
        name = "mma1" if n <= 8 else ("mma2" if n <= MMA2_MAX else "wgmma")
        _run_two(name, x[t0:t1], ids[t0:t1], tw[t0:t1], out[t0:t1], state, local_start, N_LOCAL)
    return out


def _run_two(name, x, ids, tw, out, state, ls, lc):
    M = x.shape[0]
    dev = x.device
    nb = M * 8 * XG_ROW_BYTES + (N_LOCAL * 64 * 8192 if name == "wgmma" else 0)
    xg = torch.empty((nb,), dtype=torch.uint8, device=dev)
    interg = torch.empty((nb,), dtype=torch.uint8, device=dev)
    zbuf = torch.empty((M * 8, D), dtype=torch.float32, device=dev)
    ss = torch.empty((M * 8 * 256,), dtype=torch.float32, device=dev)
    b = builds()[name]
    c = state["counters"][name]
    pp = (POOL_PCT if M >= POOL_MIN_M else 0) if name == "wgmma" else (MMA_POOL_PCT if M >= MMA_POOL_MIN_M else 0)
    stream = torch.cuda.current_stream(dev).cuda_stream
    g = state["nsm"]
    if name == "wgmma":
        b.launch("moe_gemm_one", g, stream,
                 (x.data_ptr(), xg.data_ptr(), ids.data_ptr(), tw.data_ptr(), state["w13p"].data_ptr(), state["w2p"].data_ptr(),
                  state["gs13"].data_ptr(), state["gs2"].data_ptr(), state["nw"].data_ptr(), interg.data_ptr(), zbuf.data_ptr(),
                  ss.data_ptr(), out.data_ptr(), c["gbar"].data_ptr(), c["gcnt"].data_ptr(), c["pool"].data_ptr(),
                  M, ls, lc, pp, state["tmaps"].data_ptr()), pdl=PDL_ONE)
        return
    b.launch("moe_gemm_one", g, stream,
             (x.data_ptr(), xg.data_ptr(), ids.data_ptr(), tw.data_ptr(), state["w13p"].data_ptr(), state["w2p"].data_ptr(),
              state["gs13"].data_ptr(), state["gs2"].data_ptr(), state["nw"].data_ptr(), interg.data_ptr(), zbuf.data_ptr(),
              ss.data_ptr(), out.data_ptr(), c["gbar"].data_ptr(), c["gcnt"].data_ptr(), c["pool"].data_ptr(),
              M, ls, lc), pdl=PDL_ONE)

_POS = {(0, 0): (6, 7, 8, 15), (0, 1): (22, 23, 24, 31), (1, 0): (9, 10, 11, 18), (1, 1): (25, 26, 27, 2),
        (0, 2): (3, 4, 0, 1), (0, 3): (19, 20, 16, 17), (1, 2): (12, 13, 14, 21), (1, 3): (28, 29, 30, 5)}


def _scale_luts(device):
    b = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    v = b.view(torch.float8_e4m3fn).float()
    mag = v.abs()
    nz = (mag > 0) & torch.isfinite(mag)
    safe = torch.where(nz, mag, torch.ones_like(mag))
    ex = torch.floor(torch.log2(safe))
    m8 = torch.round((safe / torch.exp2(ex) - 1.0) * 8.0)
    assert bool(((1.0 + m8 / 8.0) * torch.exp2(ex) == safe).all())
    e5 = torch.where(nz, (ex + 10.0) * 8.0 + m8, torch.zeros_like(ex)).to(torch.int32)
    assert int(e5.max()) < 256 and int(e5[nz].min()) >= 8
    flip = torch.where(nz & (v < 0), 8, 0).to(torch.uint8)
    return e5.to(torch.uint8).to(device), flip.to(device), (~nz).to(device)


_BANK_POOL = {}


def _bank_pool(dev):
    """One private memory pool per device, alive as long as the server, for the engine's banks."""
    key = (dev.type, dev.index)
    pool = _BANK_POOL.get(key)
    if pool is None:
        pool = _BANK_POOL[key] = torch.cuda.MemPool()
    return pool


def _repack(w, sf, interleave):
    """w uint8 [E, R, K/2], sf e4m3 [E, R, K/16] -> uint8 [E, R/16, K/64, 576]."""
    E, R, Kh = w.shape
    K = Kh * 2
    dev = w.device
    e5_lut, flip_lut, zero_lut = _scale_luts(dev)
    with torch.cuda.use_mem_pool(_bank_pool(dev)):
        out = torch.empty((E, R // 16, K // 64, 576), dtype=torch.uint8, device=dev)
    pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        _repack_into(out, w, sf, interleave, e5_lut, flip_lut, zero_lut)
    del pool
    return out


def _repack_into(out, w, sf, interleave, e5_lut, flip_lut, zero_lut):
    E, R, Kh = w.shape
    K = Kh * 2
    dev = w.device
    perm = None
    if interleave:
        i = torch.arange(R // 16, device=dev).view(-1, 1)
        j = torch.arange(8, device=dev).view(1, -1)
        perm = torch.cat((8 * i + j, R // 2 + 8 * i + j), dim=1).reshape(-1)
    for e in range(E):
        we = w[e]
        se = sf[e].view(torch.uint8)
        if perm is not None:
            we = we[perm]
            se = se[perm]
        codes = torch.stack((we & 15, we >> 4), dim=-1).reshape(R, K // 16, 16)
        sidx = se.long()
        codes = codes ^ flip_lut[sidx].unsqueeze(-1)
        codes = torch.where(zero_lut[sidx].unsqueeze(-1), torch.zeros_like(codes), codes)
        cw = codes.reshape(R // 16, 2, 8, K // 64, 4, 4, 4).permute(0, 3, 2, 4, 5, 1, 6).to(torch.int64)
        word = torch.zeros(cw.shape[:5], dtype=torch.int64, device=dev)
        for (h, jj), (p0, p1, p2, p3) in _POS.items():
            nib = cw[..., h, jj]
            word |= ((nib & 1) << p0) | (((nib >> 1) & 1) << p1) | (((nib >> 2) & 1) << p2) | (((nib >> 3) & 1) << p3)
        word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
        wb = word.contiguous().view(torch.uint8).reshape(R // 16, K // 64, 512)
        sb = e5_lut[sidx].reshape(R // 16, 2, 8, K // 64, 4).permute(0, 3, 2, 4, 1).reshape(R // 16, K // 64, 64)
        out[e, :, :, :512] = wb
        out[e, :, :, 512:] = sb
        del we, se, codes, sidx, cw, word, wb, sb


