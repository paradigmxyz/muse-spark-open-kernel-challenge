# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Routed NVFP4 experts for prefill chunks, on the same resident weight layout as moe_w4a16.

Per call: route the tokens to this rank's 32 experts (``moe_route_ids_cta``), plan
128-row tiles per expert (``moe_plan``), gather the routed rows with the pre-expert
RMSNorm applied (``moe_norm_gather``), run both projections and SwiGLU as one
persistent wgmma GEMM over the tiles (``moe_gemm12``, NVFP4 weights dequantized in
registers, TMA loads), then apply the post-expert norm and the routing weights and
sum each token's routes (``moe_combine``). BF16 activations and stock's rounding
points throughout.
"""

import struct as _struct

import torch
from cuda.bindings import driver as _cu

from sglang.srt.layers.muse_spark_hopper.kernels import nvrtc as _nv

N_LOCAL = 32
D = 4096
TN = 128
STAGES = 6
A_BYTES = 9216
STAGE_BYTES = 26624
EPI_OFF = STAGES * STAGE_BYTES
EPI_BYTES = 32768
RED_OFF = EPI_OFF + 2 * EPI_BYTES
SCHED_OFF = RED_OFF + 2 * 4 * 128 * 4
BAR_OFF = SCHED_OFF + 128
SMEM_GEMM = BAR_OFF + (2 * STAGES + 8) * 8 + 1024
NVS = (128, 64, 32)

_SRC = r'''// Prefill MoE kernels. A Python percent-template: double percent signs are literal.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;
#define DEV __device__ __forceinline__

#define NE 32
#define DM 4096
#define KG 64
#define STAGES %(STAGES)d
#define A_BYTES 9216
#define STAGE_BYTES 26624
#define EPI_OFF (STAGES * STAGE_BYTES)
#define EPI_BYTES 32768
#define RED_OFF (EPI_OFF + 2 * EPI_BYTES)
#define SCHED_OFF (RED_OFF + 2 * 4 * 128 * 4)
#define BAR_OFF (SCHED_OFF + 128)
#define NVAR %(NVAR)d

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
DEV u64 pol_last() { u64 p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %%0, 1.0;" : "=l"(p)); return p; }
DEV u64 pol_first() { u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %%0, 1.0;" : "=l"(p)); return p; }
DEV void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%%0], [%%1], %%2, [%%3], %%4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
struct __align__(64) Tmap { u64 d[16]; };
DEV void tma3d(u32 dst, const Tmap* tm, int kg, int tile0, u32 bar, u64 pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%%0], [%%1, {%%2, %%3, %%4}], [%%5], %%6;"
               :: "r"(dst), "l"((u64)tm), "r"(0), "r"(kg), "r"(tile0), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_s2g(void* dst, u32 src, u32 bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%%0], [%%1], %%2;" :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEV void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DEV void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DEV void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %%0, %%1;" :: "r"(id), "r"(n) : "memory"); }
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV u32 prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %%0, %%1, %%2, %%3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV u32 hmul2(u32 a, u32 b) { u32 r; asm("mul.rn.bf16x2 %%0, %%1, %%2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV u16 f2bf(float v) { u16 r; asm("cvt.rn.bf16.f32 %%0, %%1;" : "=h"(r) : "f"(v)); return r; }
DEV u32 f2bf2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %%0, %%1, %%2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEV float bf_lo(u32 v) { return __uint_as_float(v << 16); }
DEV float bf_hi(u32 v) { return __uint_as_float(v & 0xFFFF0000u); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %%0;" :: "n"(K) : "memory"); }
DEV void fence_r(u32& r) { asm volatile("" : "+r"(r) :: "memory"); }
DEV void fence_f(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
%(WGMMA)s

DEV u32 rotr_sh(u32 w, int n) { return __funnelshift_r(w, w, n); }
DEV void dq(u32 w, u32 sg, u32 sg8, u32 (&a)[4]) {
  const u32 r0 = w & 0x81C081C0u;
  const u32 r1 = rotr_sh(w, 3) & 0x81C081C0u;
  const u32 r2 = ((w & 0x001B001Bu) * 0x4108u) & 0x81C081C0u;
  const u32 r3 = rotr_sh(w, 6) & 0x81C081C0u;
  a[0] = hmul2(r0, sg); a[1] = hmul2(r1, sg8); a[2] = hmul2(r2, sg); a[3] = hmul2(r3, sg8);
}
DEV u32 scale_lo(u32 s) { return prmt(s, 0u, 0x4040u) * 16u + 0x76007600u; }
DEV u32 scale_hi(u32 s) { return prmt(s, 0u, 0x4141u) * 16u + 0x76007600u; }

#define DESC_SW128 ((1ull << 62) | (64ull << 32) | (1ull << 16))

template <int N>
DEV void consume_tile(u8* sm, float (&acc)[2][64], int& slot, u32& ph, int slab0, int lane, u64* full, u64* empty) {
  constexpr bool DBL = (N == 32);
#pragma unroll
  for (int s = 0; s < 2; ++s)
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[s][i] = 0.f;
  u32 fa[2][2][4], fb[2][2][4];
  int prev = -1;
  for (int q = 0; q < (DBL ? KG / 2 : KG); ++q) {
    mbar_wait(&full[slot], ph);
    const u8* st = sm + slot * STAGE_BYTES;
#pragma unroll
    for (int sub = 0; sub < (DBL ? 2 : 1); ++sub) {
      const u8* sa = st + sub * 13312;
      const u8* sbb = st + (DBL ? (sub ? 22528 : 9216) : A_BYTES);
      const uint4 w0 = *(const uint4*)(sa + slab0 * 576 + lane * 16);
      const u32 s0 = *(const u16*)(sa + slab0 * 576 + 512 + lane * 2);
      const uint4 w1 = *(const uint4*)(sa + (slab0 + 4) * 576 + lane * 16);
      const u32 s1 = *(const u16*)(sa + (slab0 + 4) * 576 + 512 + lane * 2);
      const u32 g0 = scale_lo(s0), g08 = scale_hi(s0), g1 = scale_lo(s1), g18 = scale_hi(s1);
      const u64 dsc = DESC_SW128 | (u64)((smem_u32(sbb) & 0x3FFFFu) >> 4);
      dq(w0.x, g0, g08, fa[0][0]); dq(w1.x, g1, g18, fa[1][0]);
      dq(w0.y, g0, g08, fa[0][1]); dq(w1.y, g1, g18, fa[1][1]);
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
          for (int r = 0; r < 4; ++r) fence_r(fa[a][b][r]);
      wg_fence();
      wgmma_rs<N>(acc[0], fa[0][0], dsc);
      wgmma_rs<N>(acc[1], fa[1][0], dsc);
      wgmma_rs<N>(acc[0], fa[0][1], dsc + 2);
      wgmma_rs<N>(acc[1], fa[1][1], dsc + 2);
      wg_commit();
      wg_wait<1>();
      if (sub == 0 && prev >= 0) { __syncwarp(); if (lane == 0) mbar_arrive(&empty[prev]); }
      dq(w0.z, g0, g08, fb[0][0]); dq(w1.z, g1, g18, fb[1][0]);
      dq(w0.w, g0, g08, fb[0][1]); dq(w1.w, g1, g18, fb[1][1]);
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
          for (int r = 0; r < 4; ++r) fence_r(fb[a][b][r]);
      wg_fence();
      wgmma_rs<N>(acc[0], fb[0][0], dsc + 4);
      wgmma_rs<N>(acc[1], fb[1][0], dsc + 4);
      wgmma_rs<N>(acc[0], fb[0][1], dsc + 6);
      wgmma_rs<N>(acc[1], fb[1][1], dsc + 6);
      wg_commit();
      wg_wait<1>();
    }
    prev = slot;
    if (++slot == STAGES) { slot = 0; ph ^= 1u; }
  }
  wg_wait<0>();
#pragma unroll
  for (int s = 0; s < 2; ++s)
#pragma unroll
    for (int i = 0; i < 64; ++i) fence_f(acc[s][i]);
  __syncwarp();
  if (lane == 0) mbar_arrive(&empty[prev]);
}

DEV u32 mepi2(float lo, float hi, u32 sc2) { return hmul2(f2bf2(lo, hi), sc2); }
DEV u32 bf2dup(float s) { const u32 b = f2bf(s); return b | (b << 16); }
DEV float silu_mul(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }

template <int N>
DEV void epi1(u8* epi, const float (&acc)[2][64], float sc, int wi, int g, int c) {
  const u32 sc2 = bf2dup(sc);
  const u32 stg = smem_u32(epi + 16384) + (u32)(wi * 32 + 4 * g + c) * 8u;
#pragma unroll
  for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
    for (int jn = 0; jn < N / 8; ++jn) {
      const u32 g01 = mepi2(acc[sl][4 * jn], acc[sl][4 * jn + 1], sc2);
      const u32 u01 = mepi2(acc[sl][4 * jn + 2], acc[sl][4 * jn + 3], sc2);
      asm volatile("st.shared.v2.u32 [%%0], {%%1, %%2};" :: "r"(stg + (u32)jn * 1024u), "r"(g01), "r"(u01) : "memory");
    }
    const int E = 8 * (wi + 4 * sl) + g;
    const int blk = (E >> 1) & 7, pos = ((E >> 4) << 1) | (E & 1);
#pragma unroll 4
    for (int jn = 0; jn < N / 8; ++jn) {
      const int t = 8 * jn + 2 * c;
      u32 g01, u01;
      asm volatile("ld.shared.v2.u32 {%%0, %%1}, [%%2];" : "=r"(g01), "=r"(u01) : "r"(stg + (u32)jn * 1024u) : "memory");
      const float v0 = silu_mul(bf_lo(g01), bf_lo(u01));
      const float v1 = silu_mul(bf_hi(g01), bf_hi(u01));
      *(u16*)(epi + t * 128 + ((blk ^ (t & 7)) << 4) + pos * 2) = f2bf(v0);
      *(u16*)(epi + (t + 1) * 128 + ((blk ^ ((t + 1) & 7)) << 4) + pos * 2) = f2bf(v1);
    }
  }
}

DEV int yoff(int t, int col) { return t * 256 + ((((col >> 3) ^ (t & 7)) << 4) | ((col & 7) << 1)); }
template <int N>
DEV void epi2(u8* epi, float* red, const float (&acc)[2][64], float sc, const float* __restrict__ nw, int fbase, int wi,
              int g, int c) {
  const u32 sc2 = bf2dup(sc);
  const int col0 = 16 * wi + g, col1 = 16 * (wi + 4) + g;
  const float w00 = nw[fbase + col0], w08 = nw[fbase + col0 + 8];
  const float w10 = nw[fbase + col1], w18 = nw[fbase + col1 + 8];
#pragma unroll
  for (int jn = 0; jn < N / 8; ++jn) {
    const int t = 8 * jn + 2 * c;
    float part0 = 0.f, part1 = 0.f;
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      const int col = sl ? col1 : col0;
      const float w0 = sl ? w10 : w00, w8 = sl ? w18 : w08;
      const u32 y01 = mepi2(acc[sl][4 * jn], acc[sl][4 * jn + 1], sc2);
      const u32 y23 = mepi2(acc[sl][4 * jn + 2], acc[sl][4 * jn + 3], sc2);
      const u16 b0 = (u16)(y01 & 0xFFFFu), b1 = (u16)(y01 >> 16), b2 = (u16)(y23 & 0xFFFFu), b3 = (u16)(y23 >> 16);
      *(u16*)(epi + yoff(t, col)) = b0;
      *(u16*)(epi + yoff(t + 1, col)) = b1;
      *(u16*)(epi + yoff(t, col + 8)) = b2;
      *(u16*)(epi + yoff(t + 1, col + 8)) = b3;
      const float y0 = __uint_as_float((u32)b0 << 16), y1 = __uint_as_float((u32)b1 << 16);
      const float y2 = __uint_as_float((u32)b2 << 16), y3 = __uint_as_float((u32)b3 << 16);
      const float a0 = y0 * w0, a1 = y1 * w0, a2 = y2 * w8, a3 = y3 * w8;
      part0 += a0 * a0 + a2 * a2;
      part1 += a1 * a1 + a3 * a3;
    }
    part0 += __shfl_xor_sync(0xffffffffu, part0, 4);
    part0 += __shfl_xor_sync(0xffffffffu, part0, 8);
    part0 += __shfl_xor_sync(0xffffffffu, part0, 16);
    part1 += __shfl_xor_sync(0xffffffffu, part1, 4);
    part1 += __shfl_xor_sync(0xffffffffu, part1, 8);
    part1 += __shfl_xor_sync(0xffffffffu, part1, 16);
    if (g == 0) { red[wi * 128 + t] = part0; red[wi * 128 + t + 1] = part1; }
  }
}

DEV u32 ld_acquire(const int* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %%0, [%%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

struct EpiDesc { u64 dst; u32 bytes; int tile; int kind; int pad; };
extern "C" __global__ void __launch_bounds__(384, 1)
moe_gemm12(const __grid_constant__ Tmap tm13, const __grid_constant__ Tmap tm2, const float* __restrict__ gs13,
           const float* __restrict__ gs2, const u8* __restrict__ XG, u8* __restrict__ INTER, u8* __restrict__ Y, float* __restrict__ ssp,
           const float* __restrict__ nw, int* __restrict__ meta, const int4* __restrict__ tiles, int* __restrict__ tcnt,
           int* __restrict__ tcnt2, int rcap, int wfirst) {
  extern __shared__ __align__(1024) u8 smraw[];
  u8* sm = smraw + ((1024u - (smem_u32(smraw) & 1023u)) & 1023u);
  u64* full = (u64*)(sm + BAR_OFF);
  u64* empty = full + STAGES;
  u64* sfull = empty + STAGES;
  u64* sempty = sfull + 2;
  u64* efull = sempty + 2;
  u64* eempty = efull + 2;
  int* sitem = (int*)(sm + SCHED_OFF);
  EpiDesc* edesc = (EpiDesc*)(sm + SCHED_OFF + 16);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8); }
    for (int s = 0; s < 2; ++s) { mbar_init(&sfull[s], 1); mbar_init(&sempty[s], 8); mbar_init(&efull[s], 1); mbar_init(&eempty[s], 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  griddep_wait();
  griddep_launch();
  const int I1 = meta[96], total = meta[96] + meta[97];
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (tid == 0) {
      const u64 pw = wfirst ? pol_first() : pol_last(), px = pol_last();
      int slot = 0; u32 ph = 1u;
      int sp = 0; u32 sph = 1u;
      for (;;) {
        int it = atomicAdd(&meta[100], 1);
        if (it >= total) it = -1;
        mbar_wait(&sempty[sp], sph);
        sitem[sp] = it;
        mbar_arrive(&sfull[sp]);
        if (++sp == 2) { sp = 0; sph ^= 1u; }
        if (it < 0) break;
        const bool g2 = it >= I1;
        const int loc = g2 ? it - I1 : it;
        const int j = g2 ? loc >> 4 : loc >> 5, m = g2 ? (loc & 15) : (loc & 31);
        const int4 td = tiles[j];
        const int e = (td.z >> 8) & 255;
        if (g2) {
          while (ld_acquire(tcnt + j) < 32u) { }
          fence_proxy_async_global();
        }
        const Tmap* tma = g2 ? &tm2 : &tm13;
        const int tile0 = (g2 ? e * 256 : e * 512) + 16 * m;
        const u8* bsrc = (g2 ? (const u8*)INTER : XG) + (u64)td.x * 8192u;
        const u32 bb = (u32)td.y * 128u;
        if (td.y == 32) {
          for (int q = 0; q < KG; q += 2) {
            mbar_wait(&empty[slot], ph);
            u8* st = sm + slot * STAGE_BYTES;
            mbar_expect_tx(&full[slot], 2u * (A_BYTES + 4096u));
            tma3d(smem_u32(st), tma, q, tile0, smem_u32(&full[slot]), pw);
            bulk_g2s(smem_u32(st + 9216), bsrc + (u64)q * 4096u, 4096u, smem_u32(&full[slot]), px);
            tma3d(smem_u32(st + 13312), tma, q + 1, tile0, smem_u32(&full[slot]), pw);
            bulk_g2s(smem_u32(st + 22528), bsrc + (u64)(q + 1) * 4096u, 4096u, smem_u32(&full[slot]), px);
            if (++slot == STAGES) { slot = 0; ph ^= 1u; }
          }
        } else {
          for (int q = 0; q < KG; ++q) {
            mbar_wait(&empty[slot], ph);
            u8* st = sm + slot * STAGE_BYTES;
            mbar_expect_tx(&full[slot], A_BYTES + bb);
            tma3d(smem_u32(st), tma, q, tile0, smem_u32(&full[slot]), pw);
            bulk_g2s(smem_u32(st + A_BYTES), bsrc + (u64)q * bb, bb, smem_u32(&full[slot]), px);
            if (++slot == STAGES) { slot = 0; ph ^= 1u; }
          }
        }
      }
    } else if (tid == 32) {
      u32 eph = 0u;
      for (;;) {
        mbar_wait(&efull[0], eph);
        mbar_wait(&efull[1], eph);
        eph ^= 1u;
        const EpiDesc d0 = edesc[0], d1 = edesc[1];
        if (d0.kind < 0) break;
        bulk_s2g((void*)d0.dst, smem_u32(sm + EPI_OFF), d0.bytes);
        bulk_s2g((void*)d1.dst, smem_u32(sm + EPI_OFF + EPI_BYTES), d1.bytes);
        bulk_commit();
        bulk_wait_read0();
        mbar_arrive(&eempty[0]);
        mbar_arrive(&eempty[1]);
        bulk_wait0();
        fence_proxy_async_global();
        __threadfence();
        atomicAdd((d0.kind == 1 ? tcnt : tcnt2) + d0.tile, 1);
      }
      bulk_wait0();
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const int cw = (warp - 4) >> 2, wi = warp & 3;
    const int g = lane >> 2, c = lane & 3;
    const int slab0 = 8 * cw + wi;
    const bool leader = (wi == 0) && (lane == 0);
    u8* epi = sm + EPI_OFF + cw * EPI_BYTES;
    float* red = (float*)(sm + RED_OFF) + cw * 512;
    int slot = 0; u32 ph = 0u;
    int sp = 0; u32 sph = 0u;
    u32 eph = 1u;
    float acc[2][64];
    for (;;) {
      mbar_wait(&sfull[sp], sph);
      const int it = sitem[sp];
      __syncwarp();
      if (lane == 0) mbar_arrive(&sempty[sp]);
      if (++sp == 2) { sp = 0; sph ^= 1u; }
      if (it < 0) {
        if (leader) {
          mbar_wait(&eempty[cw], eph);
          edesc[cw].kind = -1;
          mbar_arrive(&efull[cw]);
        }
        break;
      }
      const bool g2 = it >= I1;
      const int loc = g2 ? it - I1 : it;
      const int j = g2 ? loc >> 4 : loc >> 5, m = g2 ? (loc & 15) : (loc & 31);
      const int4 td = tiles[j];
      const int e = (td.z >> 8) & 255, nt = td.z & 255, N = td.y;
      const float sc = g2 ? gs2[e] : gs13[e];
%(DISPATCH_CONSUME)s
      mbar_wait(&eempty[cw], eph);
      eph ^= 1u;
      const int q2 = 2 * m + cw;
      if (!g2) {
%(DISPATCH_EPI1)s
      } else {
%(DISPATCH_EPI2)s
      }
      fence_async_smem();
      named_bar(1 + cw, 128);
      if (g2) {
        for (int t = wi * 32 + lane; t < nt; t += 128)
          ssp[(u64)(td.w + t) * 32u + q2] = red[t] + red[128 + t] + red[256 + t] + red[384 + t];
        __threadfence();
        named_bar(1 + cw, 128);
      }
      if (leader) {
        EpiDesc d;
        if (!g2) { d.dst = (u64)(INTER + (u64)td.x * 8192u + (u64)q2 * (u64)N * 128u); d.bytes = (u32)N * 128u; d.kind = 1; }
        else { d.dst = (u64)(Y + ((u64)q2 * (u64)rcap + (u64)td.w) * 256u); d.bytes = (u32)nt * 256u; d.kind = 2; }
        d.tile = j;
        d.pad = 0;
        edesc[cw] = d;
        mbar_arrive(&efull[cw]);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
moe_route_ids_cta(const int* __restrict__ ids, int* __restrict__ lrank, int* __restrict__ cnt, int T, int ls) {
  __shared__ int scnt[NE], sbase[NE];
  griddep_wait();
  const int tid = threadIdx.x;
  if (tid < NE) scnt[tid] = 0;
  __syncthreads();
  const int t = blockIdx.x * 32 + (tid >> 3), slot = tid & 7;
  int le = -1, r = 0;
  if (t < T) {
    le = ids[t * 8 + slot] - ls;
    if ((unsigned)le < (unsigned)NE) r = atomicAdd(&scnt[le], 1); else le = -1;
  }
  __syncthreads();
  if (tid < NE && scnt[tid] > 0) sbase[tid] = atomicAdd(&cnt[tid], scnt[tid]);
  __syncthreads();
  if (t < T) lrank[t * 8 + slot] = le >= 0 ? ((le << 16) | (sbase[le] + r)) : -1;
}

DEV float bf2f16(u32 v16) { return __uint_as_float(v16 << 16); }
extern "C" __global__ void __launch_bounds__(128)
moe_norm_gather(const u16* __restrict__ P, const u16* __restrict__ gamma, unsigned eps_bits,
                const int* __restrict__ lrank, const int* __restrict__ meta, const int4* __restrict__ tiles,
                u8* __restrict__ XG, int T) {
  __shared__ float buf[4];
  griddep_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if ((int)blockIdx.x >= T) {
    const int j = blockIdx.x - T;
    if (j >= meta[64]) return;
    const int4 td = tiles[j];
    const int nv = td.y, nt = td.z & 255;
    const u64 gs = (u64)nv * 128u;
    for (int r = nt + warp; r < nv; r += 4) {
      u8* drow = XG + (u64)td.x * 8192u + (u64)r * 128u;
      const int sw = r & 7;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int n = lane + 32 * i;
        *(uint4*)(drow + (u64)(n >> 3) * gs + (((n & 7) ^ sw) << 4)) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }
  const int t = blockIdx.x;
  const int lr = lane < 8 ? lrank[t * 8 + lane] : -1;
  const u32 mask = __ballot_sync(0xffffffffu, lr >= 0);
  if (mask == 0u) return;
  const u16* xr = P + (u64)t * 4096u;
  float xv[32];
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = tid + j * 128;
    const uint2 u = *reinterpret_cast<const uint2*>(xr + (u64)i * 4u);
    const u32 p[2] = {u.x, u.y};
#pragma unroll
    for (int ii = 0; ii < 4; ++ii) {
      const float v = bf2f16((p[ii >> 1] >> (16 * (ii & 1))) & 0xffffu);
      xv[j * 4 + ii] = v;
      s = fmaf(v, v, s);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s = s + __shfl_down_sync(0xffffffffu, s, off);
  if (lane == 0 && warp >= 2) buf[warp - 2] = s;
  named_bar(1, 128);
  if (lane == 0 && warp < 2) s = s + buf[warp];
  named_bar(1, 128);
  if (lane == 0 && warp == 1) buf[0] = s;
  named_bar(1, 128);
  if (lane == 0 && warp == 0) buf[3] = (s + buf[0]) / 4096.0f;
  named_bar(1, 128);
  const float rstd = rsqrtf(buf[3] + __uint_as_float(eps_bits));
  u32 o[8][2];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = tid + j * 128;
    const uint2 u = *reinterpret_cast<const uint2*>(gamma + (u64)i * 4u);
    const u32 g[2] = {u.x, u.y};
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const float y0 = bf2f16(g[q] & 0xffffu) * (rstd * xv[j * 4 + 2 * q]);
      const float y1 = bf2f16(g[q] >> 16) * (rstd * xv[j * 4 + 2 * q + 1]);
      o[j][q] = (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
    }
  }
  for (u32 mm = mask; mm; mm &= mm - 1) {
    const int k = __ffs(mm) - 1;
    const int lk = __shfl_sync(0xffffffffu, lr, k);
    const int e = lk >> 16, rk = lk & 0xFFFF;
    const int4 td = tiles[meta[104 + e] + (rk >> 7)];
    const int r = rk & 127;
    u8* drow = XG + (u64)td.x * 8192u + (u64)r * 128u;
    const u64 gs = (u64)td.y * 128u;
    const int sw = r & 7;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int i = tid + j * 128;
      const int p0 = 2 * (i & 15);
      u8* gp = drow + (u64)(i >> 4) * gs;
      *(u32*)(gp + (((p0 & 7) ^ sw) << 4) + ((p0 >> 3) << 2)) = o[j][0];
      *(u32*)(gp + ((((p0 + 1) & 7) ^ sw) << 4) + (((p0 + 1) >> 3) << 2)) = o[j][1];
    }
  }
}

__constant__ int NVS[NVAR] = {%(NVLIST)s};
extern "C" __global__ void moe_plan(int* __restrict__ cnt, int* __restrict__ meta, int4* __restrict__ tiles, int* __restrict__ tcnt,
                         int* __restrict__ tcnt2) {
  griddep_wait();
  const int e = threadIdx.x;
  const int n = cnt[e];
  cnt[e] = 0;
  const int full = n >> 7, rem = n & 127;
  int tv = 0;
#pragma unroll
  for (int v = 1; v < NVAR; ++v)
    if (rem <= NVS[v]) tv = v;
  const int ntl = full + (rem > 0 ? 1 : 0);
  const int nrows = full * 128 + (rem > 0 ? NVS[tv] : 0);
  int a = n;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int x = __shfl_up_sync(0xffffffffu, a, off);
    if (e >= off) a += x;
  }
  const int off_e = a - n;
  int rank = 0;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const int nk = __shfl_sync(0xffffffffu, n, k);
    rank += (nk > n || (nk == n && k < e)) ? 1 : 0;
  }
  int tb = 0, rb = 0, tt = 0;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const int rk = __shfl_sync(0xffffffffu, rank, k);
    const int tk = __shfl_sync(0xffffffffu, ntl, k), wk = __shfl_sync(0xffffffffu, nrows, k);
    if (rk < rank) { tb += tk; rb += wk; }
    tt += tk;
  }
  meta[e] = off_e;
  meta[32 + e] = n;
  meta[104 + e] = tb;
  if (e == 0) { meta[64] = tt; meta[96] = tt * 32; meta[97] = tt * 16; meta[100] = 0; meta[101] = 0; }
  for (int i = e; i < tt; i += 32) { tcnt[i] = 0; tcnt2[i] = 0; }
  for (int k = 0; k < full; ++k)
    tiles[tb + k] = make_int4(rb + 128 * k, 128, 128 | (e << 8), off_e + 128 * k);
  if (rem > 0) tiles[tb + full] = make_int4(rb + 128 * full, NVS[tv], rem | (e << 8), off_e + 128 * full);
}

extern "C" __global__ void __launch_bounds__(128)
moe_combine(const uint4* __restrict__ Y, const float* __restrict__ ssp, const float* __restrict__ nw, const int* __restrict__ lrank,
            const float* __restrict__ tw, const int* __restrict__ meta, uint4* __restrict__ OUT, int T, int rcap,
            const int* __restrict__ tcnt2) {
  const int q = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t = blockIdx.x;
  const int lr = lane < 8 ? lrank[t * 8 + lane] : -1;
  const float wt = lane < 8 ? tw[t * 8 + lane] : 0.f;
  int pos = -1, swk = 0;
  float cr = 0.f;
  if (lr >= 0) {
    swk = lr & 7;
    const int e = lr >> 16, rk = lr & 0xFFFF;
    pos = meta[e] + rk;
    const int* tc = tcnt2 + meta[104 + e] + (rk >> 7);
    while (ld_acquire(tc) < 16u) { }
  }
  __syncwarp();
  const u32 mask = __ballot_sync(0xffffffffu, lr >= 0);
  for (u32 mm = mask; mm; mm &= mm - 1) {
    const int k = __ffs(mm) - 1;
    const int p = __shfl_sync(0xffffffffu, pos, k);
    float s = ssp[(u64)p * 32u + lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (lane == k) cr = rsqrtf(s * (1.f / DM) + 1e-8f);
  }
  const int hb = lane >> 4, cl = lane & 15;
#pragma unroll 1
  for (int hf = 0; hf < 2; ++hf) {
    float nwv[2][8];
#pragma unroll
    for (int mm2 = 0; mm2 < 2; ++mm2) {
      const int f0 = 256 * (4 * q + 2 * hf + mm2) + 8 * lane;
      const float4 n0 = *(const float4*)(nw + f0), n1 = *(const float4*)(nw + f0 + 4);
      nwv[mm2][0] = n0.x; nwv[mm2][1] = n0.y; nwv[mm2][2] = n0.z; nwv[mm2][3] = n0.w;
      nwv[mm2][4] = n1.x; nwv[mm2][5] = n1.y; nwv[mm2][6] = n1.z; nwv[mm2][7] = n1.w;
    }
    float o[2][8];
#pragma unroll
    for (int mm2 = 0; mm2 < 2; ++mm2)
#pragma unroll
      for (int i = 0; i < 8; ++i) o[mm2][i] = 0.f;
    for (u32 mm = mask; mm; mm &= mm - 1) {
      const int k = __ffs(mm) - 1;
      const int p = __shfl_sync(0xffffffffu, pos, k);
      const float rs = __shfl_sync(0xffffffffu, cr, k), ww = __shfl_sync(0xffffffffu, wt, k);
      const int key = __shfl_sync(0xffffffffu, swk, k);
      uint4 raw[2];
#pragma unroll
      for (int mm2 = 0; mm2 < 2; ++mm2) {
        const int ht = 2 * (4 * q + 2 * hf + mm2) + hb;
        raw[mm2] = Y[((u64)ht * (u64)rcap + (u64)p) * 16u + (cl ^ key)];
      }
#pragma unroll
      for (int mm2 = 0; mm2 < 2; ++mm2) {
        const u32 rr[4] = {raw[mm2].x, raw[mm2].y, raw[mm2].z, raw[mm2].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[mm2][2 * i] += ((bf_lo(rr[i]) * nwv[mm2][2 * i]) * rs) * ww;
          o[mm2][2 * i + 1] += ((bf_hi(rr[i]) * nwv[mm2][2 * i + 1]) * rs) * ww;
        }
      }
    }
#pragma unroll
    for (int mm2 = 0; mm2 < 2; ++mm2)
      OUT[(u64)t * 512u + 32u * (4 * q + 2 * hf + mm2) + lane] =
          make_uint4(f2bf2(o[mm2][0], o[mm2][1]), f2bf2(o[mm2][2], o[mm2][3]), f2bf2(o[mm2][4], o[mm2][5]),
                     f2bf2(o[mm2][6], o[mm2][7]));
  }
}
'''


def _wgmma_src():
    out = ["template <int N> DEV void wgmma_rs(float (&d)[64], const u32 (&a)[4], u64 desc);"]
    for n in NVS:
        nr = n // 2
        regs = ", ".join(f"%{i}" for i in range(nr))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        out.append(f'template <> DEV void wgmma_rs<{n}>(float (&d)[64], const u32 (&a)[4], u64 desc) {{\n'
                   f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
                   f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
                   f'{{%{nr}, %{nr + 1}, %{nr + 2}, %{nr + 3}}}, %{nr + 4}, p, 1, 1, 0;\\n}}\\n"\n'
                   f'    : {cons} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}}\n')
    return "\n".join(out)


def _chain(fmt):
    s = ""
    for i, n in enumerate(NVS):
        s += ("      if" if i == 0 else "      else if") + f" (N == {n}) " + fmt.format(n=n) + "\n"
    return s.rstrip("\n")


def source():
    return _SRC % dict(
        STAGES=STAGES, WGMMA=_wgmma_src(), NVAR=len(NVS), NVLIST=", ".join(str(n) for n in NVS),
        DISPATCH_CONSUME=_chain("consume_tile<{n}>(sm, acc, slot, ph, slab0, lane, full, empty);"),
        DISPATCH_EPI1=_chain("epi1<{n}>(epi, acc, sc, wi, g, c);"),
        DISPATCH_EPI2=_chain("epi2<{n}>(epi, red, acc, sc, nw, 128 * q2, wi, g, c);"))


FNS = ("moe_route_ids_cta", "moe_plan", "moe_norm_gather", "moe_gemm12", "moe_combine")
NL = N_LOCAL
_MOD = None
_STATE = {}


class _Module:
    def __init__(self):
        self.module = _nv.load_module(_nv.compile_cubin(source(), "muse_moe_prefill"))
        self.fns = {}
        attr = _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        for fn in FNS:
            f = _nv.check(_cu.cuModuleGetFunction(self.module, fn.encode()))
            if fn == "moe_gemm12":
                _nv.check(_cu.cuFuncSetAttribute(f, attr, SMEM_GEMM))
            self.fns[fn] = f

    def launch(self, fn, grid, block, stream, args, smem=0, pdl=False, tmaps=()):
        _nv.launch(self.fns[fn], grid, block, stream, tuple(tmaps) + _nv.pointers(args), smem=smem, pdl=pdl)


def build():
    global _MOD
    if _MOD is None:
        _MOD = _Module()
    return _MOD


class DirectCombine:
    """Context manager: the next run() inside it writes its combine straight into the
    reduce-scatter slots of ``target`` (an ers.ERS) instead of returning partial sums.
    ``taken`` tells the caller whether run() used it."""

    def __init__(self, target):
        self.target, self.taken = target, False

    def __enter__(self):
        global _armed
        _armed = self
        return self

    def __exit__(self, *exc):
        global _armed
        _armed = None


_armed = None


class PreGather:
    """Context manager: the next run() inside it calls ``fn(p, lrank)`` once the tokens are
    routed and before its gather reads ``p`` (ers.Pull fills the routed rows there). ``taken``
    tells the caller whether run() called it."""

    def __init__(self, fn):
        self.fn, self.taken = fn, False

    def __enter__(self):
        global _pre_gather
        _pre_gather = self
        return self

    def __exit__(self, *exc):
        global _pre_gather
        _pre_gather = None


_pre_gather = None


def _take_pre_gather():
    global _pre_gather
    pre, _pre_gather = _pre_gather, None
    if pre is not None:
        pre.taken = True
    return pre
_DMOD = None
_DIRECT_SRC = r'''// The direct combine: moe_combine's arithmetic line for line, but each token's row goes straight
// into its owner rank's reduce-scatter slot (symmetric memory, see ers.py), with a ready flag per row.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned char u8;
#define DEV __device__ __forceinline__
#define DM 4096
DEV u32 f2bf2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEV float bf_lo(u32 v) { return __uint_as_float(v << 16); }
DEV float bf_hi(u32 v) { return __uint_as_float(v & 0xFFFF0000u); }
DEV u32 ld_acquire(const int* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }

// row as moe_combine writes it.
extern "C" __global__ void __launch_bounds__(128)
moe_combine_d(const uint4* __restrict__ Y, const float* __restrict__ ssp, const float* __restrict__ nw, const int* __restrict__ lrank,
              const float* __restrict__ tw, const int* __restrict__ meta, uint4* __restrict__ OUT, int T, int rcap,
              const int* __restrict__ tcnt2, const u64* __restrict__ peers, int rank) {
  const int q = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int m = T >> 3, dr = (rank + 1 + (int)blockIdx.x) & 7, j = (int)blockIdx.x >> 3;
  const int t = dr * m + j;
  const int lr = lane < 8 ? lrank[t * 8 + lane] : -1;
  const float wt = lane < 8 ? tw[t * 8 + lane] : 0.f;
  int pos = -1, swk = 0;
  float cr = 0.f;
  if (lr >= 0) {
    swk = lr & 7;
    const int e = lr >> 16, rk = lr & 0xFFFF;
    pos = meta[e] + rk;
    const int* tc = tcnt2 + meta[104 + e] + (rk >> 7);
    while (ld_acquire(tc) < 16u) { }
  }
  __syncwarp();
  const u32 mask = __ballot_sync(0xffffffffu, lr >= 0);
  if (threadIdx.x == 0) ((u8*)peers[8 + dr])[j * 8 + rank] = mask ? 1 : 0;
  if (mask == 0u) {
    if (OUT)
#pragma unroll
      for (int k = 0; k < 4; ++k) OUT[(u64)t * 512u + 128u * q + 32u * k + lane] = make_uint4(0u, 0u, 0u, 0u);
    if (threadIdx.x == 0 && dr != rank) __threadfence_system();
    return;
  }
  for (u32 mm = mask; mm; mm &= mm - 1) {
    const int k = __ffs(mm) - 1;
    const int p = __shfl_sync(0xffffffffu, pos, k);
    float s = ssp[(u64)p * 32u + lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (lane == k) cr = rsqrtf(s * (1.f / DM) + 1e-8f);
  }
  uint4* D = (uint4*)peers[dr] + ((u64)rank * (u64)m + (u64)j) * 512u;
  const int hb = lane >> 4, cl = lane & 15;
#pragma unroll 1
  for (int hf = 0; hf < 2; ++hf) {
    float nwv[2][8];
#pragma unroll
    for (int mm2 = 0; mm2 < 2; ++mm2) {
      const int f0 = 256 * (4 * q + 2 * hf + mm2) + 8 * lane;
      const float4 n0 = *(const float4*)(nw + f0), n1 = *(const float4*)(nw + f0 + 4);
      nwv[mm2][0] = n0.x; nwv[mm2][1] = n0.y; nwv[mm2][2] = n0.z; nwv[mm2][3] = n0.w;
      nwv[mm2][4] = n1.x; nwv[mm2][5] = n1.y; nwv[mm2][6] = n1.z; nwv[mm2][7] = n1.w;
    }
    float o[2][8];
#pragma unroll
    for (int mm2 = 0; mm2 < 2; ++mm2)
#pragma unroll
      for (int i = 0; i < 8; ++i) o[mm2][i] = 0.f;
    for (u32 mm = mask; mm; mm &= mm - 1) {
      const int k = __ffs(mm) - 1;
      const int p = __shfl_sync(0xffffffffu, pos, k);
      const float rs = __shfl_sync(0xffffffffu, cr, k), ww = __shfl_sync(0xffffffffu, wt, k);
      const int key = __shfl_sync(0xffffffffu, swk, k);
      uint4 raw[2];
#pragma unroll
      for (int mm2 = 0; mm2 < 2; ++mm2) {
        const int ht = 2 * (4 * q + 2 * hf + mm2) + hb;
        raw[mm2] = Y[((u64)ht * (u64)rcap + (u64)p) * 16u + (cl ^ key)];
      }
#pragma unroll
      for (int mm2 = 0; mm2 < 2; ++mm2) {
        const u32 rr[4] = {raw[mm2].x, raw[mm2].y, raw[mm2].z, raw[mm2].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[mm2][2 * i] += ((bf_lo(rr[i]) * nwv[mm2][2 * i]) * rs) * ww;
          o[mm2][2 * i + 1] += ((bf_hi(rr[i]) * nwv[mm2][2 * i + 1]) * rs) * ww;
        }
      }
    }
#pragma unroll
    for (int mm2 = 0; mm2 < 2; ++mm2) {
      const uint4 v = make_uint4(f2bf2(o[mm2][0], o[mm2][1]), f2bf2(o[mm2][2], o[mm2][3]), f2bf2(o[mm2][4], o[mm2][5]),
                                 f2bf2(o[mm2][6], o[mm2][7]));
      D[32u * (4 * q + 2 * hf + mm2) + lane] = v;
      if (OUT) OUT[(u64)t * 512u + 32u * (4 * q + 2 * hf + mm2) + lane] = v;
    }
  }
  if (dr != rank) __threadfence_system();
}
'''


class _DirectModule(_Module):
    """DIRECT's combine in a module of its own (the default module's source stays as it is); PDL as _Module."""

    def __init__(self):
        self.module = _nv.load_module(_nv.compile_cubin(_DIRECT_SRC, "muse_moe_combine_d"))
        self.fns = {"moe_combine_d": _nv.check(_cu.cuModuleGetFunction(self.module, b"moe_combine_d"))}


def build_direct():
    global _DMOD
    if _DMOD is None:
        _DMOD = _DirectModule()
    return _DMOD


def _tmap(wp):
    """TMA view of a repacked expert bank uint8 [E, R/16, 64, 576] as uint32 [tiles][64][144], boxes of 16 tiles."""
    tiles = wp.shape[0] * wp.shape[1]
    assert wp.is_contiguous() and wp.shape[2] == 64 and wp.shape[3] == 576
    return _nv.check(_cu.cuTensorMapEncodeTiled(
        _cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, wp.data_ptr(),
        [_cu.cuuint64_t(144), _cu.cuuint64_t(64), _cu.cuuint64_t(tiles)],
        [_cu.cuuint64_t(576), _cu.cuuint64_t(64 * 576)],
        [_cu.cuuint32_t(144), _cu.cuuint32_t(1), _cu.cuuint32_t(16)],
        [_cu.cuuint32_t(1), _cu.cuuint32_t(1), _cu.cuuint32_t(1)],
        _cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        _cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
        _cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        _cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE))


def _device_state(dev):
    key = (dev.type, dev.index)
    if key not in _STATE:
        _STATE[key] = {"cnt": torch.zeros(NL, dtype=torch.int32, device=dev),
                       "nsm": torch.cuda.get_device_properties(dev).multi_processor_count}
    return _STATE[key]


def prepare_layer(m8_state):
    """Tensor maps over the expert banks moe_w4a16.prepare_layer made, and the global scales x 2^7."""
    _device_state(m8_state["w13p"].device)
    return {
        "tm13": _tmap(m8_state["w13p"]),
        "tm2": _tmap(m8_state["w2p"]),
        "gs13x": (m8_state["gs13"] * 128.0).contiguous(),
        "gs2x": (m8_state["gs2"] * 128.0).contiguous(),
        "nw": m8_state["nw"],
        "keep": (m8_state["w13p"], m8_state["w2p"]),
    }


def run(st, p, ids, tw, local_start, norm):
    """[T, 4096] BF16 routed-expert output of this rank."""
    T = p.shape[0]
    dev = p.device
    global _armed
    direct = None
    if _armed is not None:
        direct, _armed.taken, _armed = _armed.target, True, None
    out = torch.empty((T, D), dtype=torch.bfloat16, device=dev) if direct is None else direct.direct_out(T)
    if T == 0:
        return out
    mod = build()
    ds = _device_state(dev)
    gamma, eps = norm
    rcap = 8 * T
    rows = 8 * T + NL * TN
    ntmax = (8 * T) // TN + NL
    lrank = torch.empty((T, 8), dtype=torch.int32, device=dev)
    meta = torch.empty(160, dtype=torch.int32, device=dev)
    tiles = torch.empty((ntmax, 4), dtype=torch.int32, device=dev)
    tcnt = torch.empty(2 * ntmax, dtype=torch.int32, device=dev)
    tcnt2 = tcnt[ntmax:]
    xg = torch.empty(rows * 8192, dtype=torch.uint8, device=dev)
    inter = torch.empty(rows * 8192, dtype=torch.uint8, device=dev)
    y = torch.empty(32 * rcap * 128, dtype=torch.bfloat16, device=dev)
    ssp = torch.empty((rcap, 32), dtype=torch.float32, device=dev)
    s = torch.cuda.current_stream(dev).cuda_stream
    mod.launch("moe_route_ids_cta", (T + 31) // 32, 256, s,
               (ids.data_ptr(), lrank.data_ptr(), ds["cnt"].data_ptr(), T, local_start))
    mod.launch("moe_plan", 1, 32, s,
               (ds["cnt"].data_ptr(), meta.data_ptr(), tiles.data_ptr(), tcnt.data_ptr(), tcnt2.data_ptr()), pdl=True)
    pre = _take_pre_gather()
    if pre is not None:
        pre.fn(p, lrank)
    mod.launch("moe_norm_gather", T + ntmax, 128, s,
               (p.data_ptr(), gamma.data_ptr(), _struct.unpack("<I", _struct.pack("<f", float(eps)))[0],
                lrank.data_ptr(), meta.data_ptr(), tiles.data_ptr(), xg.data_ptr(), T), pdl=True)
    mod.launch("moe_gemm12", ds["nsm"], 384, s,
               (st["gs13x"].data_ptr(), st["gs2x"].data_ptr(), xg.data_ptr(), inter.data_ptr(), y.data_ptr(),
                ssp.data_ptr(), st["nw"].data_ptr(), meta.data_ptr(), tiles.data_ptr(), tcnt.data_ptr(),
                tcnt2.data_ptr(), rcap, 1 if T <= 1024 else 0),
               smem=SMEM_GEMM, pdl=True, tmaps=(st["tm13"], st["tm2"]))
    if direct is not None:
        build_direct().launch("moe_combine_d", T, 128, s,
                              (y.data_ptr(), ssp.data_ptr(), st["nw"].data_ptr(), lrank.data_ptr(), tw.data_ptr(),
                               meta.data_ptr(), 0, T, rcap, tcnt2.data_ptr(),
                               direct.peers.data_ptr(), direct.rank), pdl=True)
        return out
    mod.launch("moe_combine", T, 128, s,
               (y.data_ptr(), ssp.data_ptr(), st["nw"].data_ptr(), lrank.data_ptr(), tw.data_ptr(), meta.data_ptr(),
                out.data_ptr(), T, rcap, tcnt2.data_ptr()), pdl=True)
    return out
