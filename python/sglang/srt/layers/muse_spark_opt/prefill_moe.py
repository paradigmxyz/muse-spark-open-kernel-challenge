import hashlib
import os
import tempfile
import time
import torch
from torch.utils import cpp_extension
C1_HID = 4096
C1_NEXP = 32
C1_NVS = tuple(range(8, 257, 8))
C1_META_TILES = 304
C1B_TL = (264, 64, 5)
C1B_TL_GEMM_WORDS = 4 * 264 * 64 * 5
C1_NVCC = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++17", "-lineinfo", "--expt-relaxed-constexpr"]
_C1_CUH = r"""#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stddef.h>
#define DEVI __device__ __forceinline__
namespace c1 {
constexpr int HID = 4096;
constexpr int NEXP = 32;
constexpr int GRP = 576;
constexpr int BLK_G = 8 * GRP;
constexpr int NGRP = HID / 64;
constexpr int NST = 4;
constexpr int SLOT = BLK_G + 128 * 256;
constexpr int STG_BYTES = 256 * 256;
constexpr int MAX_TILES = 1024;
constexpr int NCW = 8;
constexpr int CT0 = 128;
constexpr int NTHR = CT0 + 32 * NCW;
constexpr int RED_BYTES = NCW * 256 * 4;
constexpr int SMEM_BYTES = NST * SLOT + STG_BYTES + RED_BYTES + 2 * NST * 8 + 16 + 16;
constexpr int UNIT_A = NGRP * BLK_G;
constexpr long long WATCHDOG_NS = 200000000LL;
constexpr int ROW_BYTES = HID * 2;
#define C1_NV_LIST(X) X(0, 8) X(1, 16) X(2, 24) X(3, 32) X(4, 40) X(5, 48) X(6, 56) X(7, 64) \
                      X(8, 72) X(9, 80) X(10, 88) X(11, 96) X(12, 104) X(13, 112) X(14, 120) X(15, 128) \
                      X(16, 136) X(17, 144) X(18, 152) X(19, 160) X(20, 168) X(21, 176) X(22, 184) X(23, 192) \
                      X(24, 200) X(25, 208) X(26, 216) X(27, 224) X(28, 232) X(29, 240) X(30, 248) X(31, 256)
constexpr int NNV = 32;
__host__ __device__ constexpr int nv_size(int v) { return 8 * (v + 1); }
__host__ __device__ constexpr int kg_of(int n) { return n <= 32 ? 4 : n <= 96 ? 2 : 1; }
struct Tile { int e, q0, n, nv, row0, pad0, pad1, pad2; };
struct Meta {
  int err, ntiles, npairs, rows, nord, ticket, pad0[2];
  int cnt_acc[NEXP];
  int ord_e[NEXP], ord_t0[NEXP], ord_nt[NEXP], ord_ts[NEXP + 1], pad1[7];
  int cnt[NEXP], off[NEXP], qsz[NEXP], ftile[NEXP];
  Tile tiles[MAX_TILES];
  int claim, gdone, pad3[30];
  int done1[MAX_TILES];
};
static_assert(offsetof(Meta, tiles) == 304 * 4, "C1_META_TILES");
DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVI void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI uint64_t global_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEVI void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
DEVI bool mbar_try_wait(uint64_t* b, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return ok != 0;
}
DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEVI void bulk_s2g(void* dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
               :: "l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
}
DEVI void prefetch_l2_bulk(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DEVI void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DEVI void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
template <int R> DEVI void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(R)); }
template <int R> DEVI void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(R)); }
DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEVI void red_release_add(int* a, int v) { asm volatile("red.release.gpu.add.s32 [%0], %1;" :: "l"(a), "r"(v) : "memory"); }
DEVI int ld_acquire(const int* a) {
  int v;
  asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
DEVI bool is_aborted(const int* a) { return *reinterpret_cast<const volatile int*>(a) != 0; }
DEVI void flag_error(int* abort_s, int* err, int code) {
  atomicCAS(err, 0, code | ((int)blockIdx.x << 8) | ((int)(threadIdx.x >> 5) << 24));
  *reinterpret_cast<volatile int*>(abort_s) = 1;
}
DEVI bool wait_bounded(uint64_t* bar, uint32_t parity, int* abort_s, int* err, int code) {
  if (mbar_try_wait(bar, parity)) return true;
  const uint64_t t0 = global_ns();
  for (;;) {
    if (mbar_try_wait(bar, parity)) return true;
    if (is_aborted(abort_s)) return false;
    if ((long long)(global_ns() - t0) > WATCHDOG_NS) { flag_error(abort_s, err, code); return false; }
  }
}
DEVI uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
DEVI uint32_t scale_bcast(uint32_t two_bytes, uint32_t sel) { return __byte_perm(two_bytes, 0u, sel) * 16u + 0x77807780u; }
DEVI void decode_word(uint32_t w, uint32_t s_g, uint32_t s_g8, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r10 = __funnelshift_l(w, w, 10);
  const uint32_t r2 = w >> 2;
  const uint32_t l4 = w * 16u;
  const uint32_t l6 = w * 64u;
  a[0] = bmul2(w & M, s_g);
  a[1] = bmul2(r10 & M, s_g8);
  a[2] = bmul2(l4 & M, s_g);
  a[3] = bmul2((r2 ^ l6) & M, s_g8);
}
DEVI void decode_group(const uint4& q, uint32_t s_g, uint32_t s_g8, uint32_t (&a)[4][4]) {
  decode_word(q.x, s_g, s_g8, a[0]); decode_word(q.y, s_g, s_g8, a[1]);
  decode_word(q.z, s_g, s_g8, a[2]); decode_word(q.w, s_g, s_g8, a[3]);
}
DEVI uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32);
}
DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEVI void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
template <int NT>
DEVI void wg_fence_acc(float (&d)[NT][4]) {
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(d[j][i]) :: "memory");
}
template <int KG>
DEVI void wg_fence_a(uint32_t (&a)[KG][4][4]) {
#pragma unroll
  for (int g = 0; g < KG; ++g)
#pragma unroll
    for (int w = 0; w < 4; ++w)
#pragma unroll
      for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[g][w][i]) :: "memory");
}
template <int N>
DEVI void wgmma_tile(float (&d)[N / 8][4], const uint32_t (&a)[4], uint64_t desc);
//@@WGMMA_TILES@@
DEVI int expert_of_pair(const int* s_off, const int* s_cnt, int q) {
  int e = 0;
#pragma unroll 1
  for (int f = 1; f < NEXP; ++f) if (s_off[f] <= q && s_cnt[f] > 0) e = f;
  return e;
}
DEVI int find_unit(const Meta& m, int nb, int u, int& e, int& tile, int& b) {
  int r = 0;
  while (r + 1 < m.nord && u >= m.ord_ts[r + 1] * nb) ++r;
  const int nt = m.ord_nt[r];
  const int loc = u - m.ord_ts[r] * nb;
  b = loc / nt;
  tile = m.ord_t0[r] + (loc - b * nt);
  e = m.ord_e[r];
  return r;
}
struct GParams {
  const uint8_t* wA;
  const float* gs;
  const uint8_t* img_in;
  uint8_t* img_out;
  const Meta* m;
  int* err;
  const float* w1p;
  float* part;
  int pf;
  int dbg;
};
struct MidParams {
  GParams g[2];
  int* claim;
  int* gdone;
  int* done1;
  const __nv_bfloat16* x;
  const int* pair_slot;
  int2* slot_rv;
  int S;
  int fg;
  unsigned long long* tl;
};
constexpr int TL_CTA = 264, TL_U = 64, TL_F = 5;
}
"""
_C1_KERNELS_CUH = r"""#pragma once
#include "c1.cuh"
namespace c1 {
template <int GEMM, int N, int EPI = 1, int RSTR = 256, int STGB = STG_BYTES>
DEVI void epilogue_unit(const GParams& p, uint8_t* stg, int* abort_s, int warp, int lane, int e, int b, const Tile& t,
                        float (&ac)[N / 8][4]) {
  constexpr int NT = N / 8;
  const int g = lane >> 2, tq = lane & 3;
  const int ctid = (int)threadIdx.x - CT0;
  if (ctid == 0) bulk_wait_read0();
  named_bar_sync(1, 32 * NCW);
  const float gsc = p.gs[e] * 128.0f;
  if constexpr (GEMM == 1) {
    const int wi = 4 * warp + (g >> 1);
    const int line = wi & 7, qd = wi >> 3;
    const bool ev = (g & 1) == 0;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const float g0 = ac[j][0] * gsc, u0 = ac[j][2] * gsc, g1 = ac[j][1] * gsc, u1 = ac[j][3] * gsc;
      const float v0 = (EPI == 2 ? g0 / (1.0f + __expf(-g0)) : __fdividef(g0, 1.0f + __expf(-g0))) * u0;
      const float v1 = (EPI == 2 ? g1 / (1.0f + __expf(-g1)) : __fdividef(g1, 1.0f + __expf(-g1))) * u1;
      const float send = ev ? v1 : v0;
      const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
      const float lo = ev ? v0 : recv, hi = ev ? recv : v1;
      const int n = 8 * j + 2 * tq + (ev ? 0 : 1);
      const __nv_bfloat162 w2 = __floats2bfloat162_rn(lo, hi);
      *reinterpret_cast<__nv_bfloat162*>(stg + (line * N + n) * 16 + qd * 4) = w2;
    }
  } else {
    const int c0 = 16 * warp + g;
    __nv_bfloat16* sy = reinterpret_cast<__nv_bfloat16*>(stg);
    float* red = reinterpret_cast<float*>(stg + STGB);
    const float wl = p.w1p[128 * b + c0], wh = p.w1p[128 * b + c0 + 8];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int n0 = 8 * j + 2 * tq;
      const __nv_bfloat16 y0 = __float2bfloat16_rn(ac[j][0] * gsc), y1 = __float2bfloat16_rn(ac[j][1] * gsc);
      const __nv_bfloat16 y2 = __float2bfloat16_rn(ac[j][2] * gsc), y3 = __float2bfloat16_rn(ac[j][3] * gsc);
      sy[n0 * 128 + c0] = y0;
      sy[(n0 + 1) * 128 + c0] = y1;
      sy[n0 * 128 + c0 + 8] = y2;
      sy[(n0 + 1) * 128 + c0 + 8] = y3;
      const float z0 = __bfloat162float(y0) * wl, z2 = __bfloat162float(y2) * wh;
      const float z1 = __bfloat162float(y1) * wl, z3 = __bfloat162float(y3) * wh;
      float s0 = z0 * z0 + z2 * z2, s1 = z1 * z1 + z3 * z3;
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
      }
      if (g == 0) { red[warp * RSTR + n0] = s0; red[warp * RSTR + n0 + 1] = s1; }
    }
  }
  fence_proxy_async_smem();
  named_bar_sync(1, 32 * NCW);
  if (ctid == 0 && !is_aborted(abort_s)) {
    constexpr uint32_t bytes = GEMM == 1 ? 128u * N : 256u * N;
    bulk_s2g(p.img_out + (size_t)t.row0 * ROW_BYTES + (size_t)b * bytes, stg, bytes);
    bulk_commit();
  }
  if constexpr (GEMM == 2) {
    const float* red = reinterpret_cast<const float*>(stg + STGB);
    if (ctid < N && !is_aborted(abort_s)) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < NCW; ++w) tot += red[w * RSTR + ctid];
      p.part[(size_t)(t.row0 + ctid) * 32 + b] = tot;
    }
  }
}
template <int KG>
DEVI void decode_stage(const uint8_t* st, int warp, int lane, uint32_t (&a)[KG][4][4]) {
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int gg = 0; gg < KG; ++gg) {
    const uint8_t* wp = st + gg * BLK_G + warp * GRP;
    const uint4 q = *reinterpret_cast<const uint4*>(wp + lane * 16);
    const uint32_t sc = *reinterpret_cast<const uint16_t*>(wp + 512 + tq * 16 + g * 2);
    decode_group(q, scale_bcast(sc, 0x4040u), scale_bcast(sc, 0x4141u), a[gg]);
  }
}
template <int GEMM, int N>
DEVI void consume_unit(const GParams& p, uint8_t* ring, uint8_t* stg, uint64_t* full, uint64_t* empty, int* abort_s,
                       uint32_t& it, int warp, int lane, int e, int b, const Tile& t) {
  constexpr int NT = N / 8, KG = kg_of(N);
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
  for (int i = 0; i < NGRP / KG; ++i, ++it) {
    const int slot = (int)(it % NST);
    (void)__all_sync(0xffffffffu, wait_bounded(&full[slot], (it / NST) & 1u, abort_s, p.err, 1));
    const uint8_t* st = ring + slot * SLOT;
    uint32_t a[KG][4][4];
    wg_fence_acc<NT>(acc);
    decode_stage<KG>(st, warp, lane, a);
    const uint32_t b0 = smem_u32(st + KG * BLK_G);
    wgmma_fence();
#pragma unroll
    for (int gg = 0; gg < KG; ++gg)
#pragma unroll
      for (int s = 0; s < 4; ++s)
        wgmma_tile<N>(acc, a[gg][s], wg_desc(b0 + (uint32_t)((gg * 4 + s) * 32 * N), 16u * N, 128u));
    wgmma_commit();
    wgmma_wait0();
    wg_fence_acc<NT>(acc);
    wg_fence_a<KG>(a);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
  }
  epilogue_unit<GEMM, N>(p, stg, abort_s, warp, lane, e, b, t, acc);
}
template <int N, int KG, bool NEXT>
DEVI void pipe_step(const GParams& p, uint8_t* ring, uint64_t* full, uint64_t* empty, int* abort_s, uint32_t it,
                    int warp, int lane, float (&acc)[N / 8][4], uint32_t (&cur)[KG][4][4], uint32_t (&nxt)[KG][4][4]) {
  constexpr int NT = N / 8;
  const int slot = (int)(it % NST);
  const uint32_t b0 = smem_u32(ring + slot * SLOT + KG * BLK_G);
  wg_fence_acc<NT>(acc);
  wgmma_fence();
#pragma unroll
  for (int gg = 0; gg < KG; ++gg)
#pragma unroll
    for (int s = 0; s < 4; ++s)
      wgmma_tile<N>(acc, cur[gg][s], wg_desc(b0 + (uint32_t)((gg * 4 + s) * 32 * N), 16u * N, 128u));
  wgmma_commit();
  if constexpr (NEXT) {
    const uint32_t it1 = it + 1;
    const int slot1 = (int)(it1 % NST);
    (void)__all_sync(0xffffffffu, wait_bounded(&full[slot1], (it1 / NST) & 1u, abort_s, p.err, 1));
    decode_stage<KG>(ring + slot1 * SLOT, warp, lane, nxt);
  }
  wgmma_wait0();
  wg_fence_acc<NT>(acc);
  wg_fence_a<KG>(cur);
  __syncwarp();
  if (lane == 0) mbar_arrive(&empty[slot]);
}
constexpr int S1P = 66;
template <int GEMM, int N>
DEVI void stage_out(const GParams& p, uint8_t* stg, uint64_t* sb, uint32_t ku, int* abort_s, int warp, int lane,
                    int e, float (&ac)[N / 8][4]) {
  constexpr int NT = N / 8;
  const int g = lane >> 2, tq = lane & 3;
  (void)__all_sync(0xffffffffu, wait_bounded(&sb[1], (ku & 1u) ^ 1u, abort_s, p.err, 3));
  const float gsc = p.gs[e] * 128.0f;
  if constexpr (GEMM == 1) {
    const int k = 8 * warp + g;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int n0 = 8 * j + 2 * tq;
      const __nv_bfloat162 w0 = __floats2bfloat162_rn(ac[j][0] * gsc, ac[j][2] * gsc);
      const __nv_bfloat162 w1 = __floats2bfloat162_rn(ac[j][1] * gsc, ac[j][3] * gsc);
      *reinterpret_cast<__nv_bfloat162*>(stg + (n0 * S1P + k) * 4) = w0;
      *reinterpret_cast<__nv_bfloat162*>(stg + ((n0 + 1) * S1P + k) * 4) = w1;
    }
  } else {
    const int c0 = 16 * warp + g;
    __nv_bfloat16* sy = reinterpret_cast<__nv_bfloat16*>(stg);
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int n0 = 8 * j + 2 * tq;
      sy[n0 * 128 + c0] = __float2bfloat16_rn(ac[j][0] * gsc);
      sy[(n0 + 1) * 128 + c0] = __float2bfloat16_rn(ac[j][1] * gsc);
      sy[n0 * 128 + c0 + 8] = __float2bfloat16_rn(ac[j][2] * gsc);
      sy[(n0 + 1) * 128 + c0 + 8] = __float2bfloat16_rn(ac[j][3] * gsc);
    }
  }
  fence_proxy_async_smem();
  __syncwarp();
  if (lane == 0) mbar_arrive(&sb[0]);
}
template <int GEMM>
DEVI void epilogue_work(const GParams& p, uint8_t* stg, float* wsm, uint64_t* sb, uint32_t ku, int* abort_s, int wid,
                        int b, const Tile& t) {
  const int N = nv_size(t.nv);
  (void)wait_bounded(&sb[0], ku & 1u, abort_s, p.err, 4);
  if constexpr (GEMM == 1) {
    uint8_t* out = p.img_out + (size_t)t.row0 * ROW_BYTES + (size_t)b * 128 * N;
    for (int idx = wid; idx < t.n * 8; idx += 96) {
      const int L = idx / t.n, n = idx - L * t.n;
      uint32_t w[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint2 gu = *reinterpret_cast<const uint2*>(stg + (n * S1P + 2 * (8 * q + L)) * 4);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.x));
        const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.y));
        const float v0 = __fdividef(a.x, 1.0f + __expf(-a.x)) * a.y;
        const float v1 = __fdividef(c.x, 1.0f + __expf(-c.x)) * c.y;
        const __nv_bfloat162 h = __floats2bfloat162_rn(v0, v1);
        w[q] = *reinterpret_cast<const uint32_t*>(&h);
      }
      if (!is_aborted(abort_s))
        *reinterpret_cast<uint4*>(out + ((size_t)L * N + n) * 16) = make_uint4(w[0], w[1], w[2], w[3]);
    }
  } else {
    if (wid == 0 && !is_aborted(abort_s)) {
      bulk_s2g(p.img_out + (size_t)t.row0 * ROW_BYTES + (size_t)b * 256 * N, stg, 256u * N);
      bulk_commit();
    }
    for (int c = wid; c < 128; c += 96) wsm[c] = p.w1p[128 * b + c];
    named_bar_sync(2, 96);
    for (int n = wid; n < t.n; n += 96) {
      const uint4* row = reinterpret_cast<const uint4*>(stg + n * 256);
      float ss = 0.0f;
#pragma unroll 4
      for (int q = 0; q < 16; ++q) {
        const uint4 v = row[q];
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[h]));
          const float z0 = f.x * wsm[8 * q + 2 * h], z1 = f.y * wsm[8 * q + 2 * h + 1];
          ss += z0 * z0 + z1 * z1;
        }
      }
      if (!is_aborted(abort_s)) p.part[(size_t)(t.row0 + n) * 32 + b] = ss;
    }
    if (wid == 0) bulk_wait_read0();
  }
  named_bar_sync(2, 96);
  if (wid == 0) mbar_arrive(&sb[1]);
}
template <int GEMM, int N, int EPI = 1>
DEVI void consume_unit_pipe(const GParams& p, uint8_t* ring, uint8_t* stg, uint64_t* full, uint64_t* empty,
                            int* abort_s, uint32_t& it, int warp, int lane, int e, int b, const Tile& t,
                            uint64_t* sb = nullptr, uint32_t ku = 0) {
  constexpr int NT = N / 8, KG = kg_of(N), NSTG = NGRP / KG;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
  uint32_t a0[KG][4][4], a1[KG][4][4];
  {
    const int slot = (int)(it % NST);
    (void)__all_sync(0xffffffffu, wait_bounded(&full[slot], (it / NST) & 1u, abort_s, p.err, 1));
    decode_stage<KG>(ring + slot * SLOT, warp, lane, a0);
  }
#pragma unroll 1
  for (int i = 0; i < NSTG - 2; i += 2) {
    pipe_step<N, KG, true>(p, ring, full, empty, abort_s, it, warp, lane, acc, a0, a1);
    ++it;
    pipe_step<N, KG, true>(p, ring, full, empty, abort_s, it, warp, lane, acc, a1, a0);
    ++it;
  }
  pipe_step<N, KG, true>(p, ring, full, empty, abort_s, it, warp, lane, acc, a0, a1);
  ++it;
  pipe_step<N, KG, false>(p, ring, full, empty, abort_s, it, warp, lane, acc, a1, a0);
  ++it;
  if constexpr (EPI == 3)
    stage_out<GEMM, N>(p, stg, sb, ku, abort_s, warp, lane, e, acc);
  else if constexpr (EPI != 0)
    epilogue_unit<GEMM, N, EPI>(p, stg, abort_s, warp, lane, e, b, t, acc);
}
template <int GEMM, int MODE, int EPI>
__global__ void __launch_bounds__(NTHR, 1) c1_gemm(GParams p) {
  constexpr int NB = GEMM == 1 ? 64 : 32;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;
  uint8_t* stg = smem + NST * SLOT;
  uint64_t* full = reinterpret_cast<uint64_t*>(stg + STG_BYTES + RED_BYTES);
  uint64_t* empty = full + NST;
  uint64_t* sb = empty + NST;
  int* abort_s = reinterpret_cast<int*>(sb + 2);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], NCW); }
    mbar_init(&sb[0], NCW);
    mbar_init(&sb[1], 1);
    *abort_s = 0;
    fence_barrier_init();
  }
  __syncthreads();
  const Meta& m = *p.m;
  const int r_hi = (p.dbg & 4096) ? (m.pad0[1] < m.nord ? m.pad0[1] : m.nord) : m.nord;
  const int nunits = r_hi > 0 ? m.ord_ts[r_hi] * NB : 0;
  if (warp < 4) {
    if constexpr (EPI == 3) {
      setmaxnreg_dec<40>();
      if (warp >= 1) {
        const int wid = (int)threadIdx.x - 32;
        float* wsm = reinterpret_cast<float*>(stg + STG_BYTES);
        uint32_t ku = 0;
        for (int u = blockIdx.x; u < nunits; u += gridDim.x, ++ku) {
          int e, tile, b;
          find_unit(m, NB, u, e, tile, b);
          const Tile t = m.tiles[tile];
          epilogue_work<GEMM>(p, stg, wsm, sb, ku, abort_s, wid, b, t);
        }
        if (wid == 0) bulk_wait0();
        return;
      }
    } else {
      setmaxnreg_dec<40>();
    }
    if (threadIdx.x != 0) return;
    uint32_t it = 0;
    bool bad = false;
    const uint32_t pf = (uint32_t)p.pf;
    const uint8_t* a_next = nullptr;
    if (blockIdx.x < (unsigned)nunits && pf) {
      int e0, t0, b0;
      find_unit(m, NB, blockIdx.x, e0, t0, b0);
      prefetch_l2_bulk(p.wA + (size_t)(e0 * NB + b0) * UNIT_A, pf < (uint32_t)UNIT_A ? pf : (uint32_t)UNIT_A);
    }
    for (int u = blockIdx.x; u < nunits && !bad; u += gridDim.x) {
      int e, tile, b;
      find_unit(m, NB, u, e, tile, b);
      const Tile t = m.tiles[tile];
      const int N = nv_size(t.nv), KG = kg_of(N);
      const uint32_t abytes = (uint32_t)(KG * BLK_G), bbytes = (uint32_t)(KG * 128 * N);
      const uint8_t* a_src = p.wA + (size_t)(e * NB + b) * UNIT_A;
      const uint8_t* b_src = p.img_in + (size_t)t.row0 * ROW_BYTES;
      a_next = nullptr;
      if (pf && u + (int)gridDim.x < nunits) {
        int e1, t1, b1;
        find_unit(m, NB, u + gridDim.x, e1, t1, b1);
        a_next = p.wA + (size_t)(e1 * NB + b1) * UNIT_A;
      }
      for (int i = 0; i < NGRP / KG; ++i, ++it) {
        const int slot = (int)(it % NST);
        if (pf) {
          const uint32_t lo = (uint32_t)i * abytes + pf, hi = lo + abytes;
          if (lo < (uint32_t)UNIT_A) prefetch_l2_bulk(a_src + lo, (hi < (uint32_t)UNIT_A ? hi : (uint32_t)UNIT_A) - lo);
          if (hi > (uint32_t)UNIT_A && a_next != nullptr) {
            const uint32_t l2 = lo > (uint32_t)UNIT_A ? lo - (uint32_t)UNIT_A : 0u;
            prefetch_l2_bulk(a_next + l2, hi - (uint32_t)UNIT_A - l2);
          }
        }
        if (!wait_bounded(&empty[slot], ((it / NST) & 1u) ^ 1u, abort_s, p.err, 2)) { bad = true; break; }
        const bool cb = !(p.dbg & 1), ca = !(p.dbg & 2);
        mbar_expect_tx(&full[slot], (ca ? abytes : 0u) + (cb ? bbytes : 0u));
        if (ca) bulk_g2s(ring + slot * SLOT, a_src + (size_t)i * abytes, abytes, &full[slot]);
        if (cb) bulk_g2s(ring + slot * SLOT + abytes, b_src + (size_t)i * bbytes, bbytes, &full[slot]);
      }
    }
    for (uint32_t j = it > (uint32_t)NST ? it - (uint32_t)NST : 0u; j < it; ++j) {
      const uint64_t t0 = global_ns();
      while (!mbar_try_wait(&full[j % NST], (j / NST) & 1u) && (long long)(global_ns() - t0) <= WATCHDOG_NS) {}
    }
    return;
  }
  setmaxnreg_inc<232>();
  const int cw = warp - 4;
  uint32_t it = 0, ku = 0;
  for (int u = blockIdx.x; u < nunits; u += gridDim.x, ++ku) {
    int e, tile, b;
    find_unit(m, NB, u, e, tile, b);
    const Tile t = m.tiles[tile];
    if constexpr (MODE == 1) {
      const int KG = kg_of(nv_size(t.nv));
      for (int i = 0; i < NGRP / KG; ++i, ++it) {
        const int slot = (int)(it % NST);
        (void)__all_sync(0xffffffffu, wait_bounded(&full[slot], (it / NST) & 1u, abort_s, p.err, 1));
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[slot]);
      }
    } else {
      switch (t.nv) {
#define C1_CASE(V, NN)                                                                               \
  case V:                                                                                            \
    if constexpr (MODE == 2)                                                                         \
      { if constexpr (EPI == 1 || EPI == 3 || NN > 128) consume_unit_pipe<GEMM, NN, EPI>(p, ring, stg, full, empty, abort_s, it, cw, lane, e, b, t, sb, ku); \
        else consume_unit_pipe<GEMM, NN, 1>(p, ring, stg, full, empty, abort_s, it, cw, lane, e, b, t); }  \
    else                                                                                             \
      consume_unit<GEMM, NN>(p, ring, stg, full, empty, abort_s, it, cw, lane, e, b, t);             \
    break;
        C1_NV_LIST(C1_CASE)
#undef C1_CASE
        default: break;
      }
    }
  }
  if (threadIdx.x == CT0) bulk_wait0();
}
constexpr int NST_S = 3;
constexpr int SLOT_S = 2 * BLK_G + 128 * 128;
constexpr int STG_S = 64 * 256;
constexpr int RSTR_S = 64;
constexpr int SMEM_S = NST_S * SLOT_S + STG_S + NCW * RSTR_S * 4 + 2 * NST_S * 8 + 16;
template <int GEMM, int N>
DEVI void consume_small(const GParams& p, uint8_t* ring, uint8_t* stg, uint64_t* full, uint64_t* empty, int* abort_s,
                        uint32_t& it, int warp, int lane, int e, int b, const Tile& t) {
  constexpr int NT = N / 8, KG = 2;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
  for (int i = 0; i < NGRP / KG; ++i, ++it) {
    const int slot = (int)(it % NST_S);
    (void)__all_sync(0xffffffffu, wait_bounded(&full[slot], (it / NST_S) & 1u, abort_s, p.err, 1));
    const uint8_t* st = ring + slot * SLOT_S;
    uint32_t a[KG][4][4];
    wg_fence_acc<NT>(acc);
    decode_stage<KG>(st, warp, lane, a);
    const uint32_t b0 = smem_u32(st + KG * BLK_G);
    wgmma_fence();
#pragma unroll
    for (int gg = 0; gg < KG; ++gg)
#pragma unroll
      for (int s = 0; s < 4; ++s)
        wgmma_tile<N>(acc, a[gg][s], wg_desc(b0 + (uint32_t)((gg * 4 + s) * 32 * N), 16u * N, 128u));
    wgmma_commit();
    wgmma_wait0();
    wg_fence_acc<NT>(acc);
    wg_fence_a<KG>(a);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
  }
  epilogue_unit<GEMM, N, 1, RSTR_S, STG_S>(p, stg, abort_s, warp, lane, e, b, t, acc);
}
template <int GEMM>
__global__ void __launch_bounds__(NTHR, 2) c1_gemm_small(GParams p) {
  constexpr int NB = GEMM == 1 ? 64 : 32;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;
  uint8_t* stg = smem + NST_S * SLOT_S;
  uint64_t* full = reinterpret_cast<uint64_t*>(stg + STG_S + NCW * RSTR_S * 4);
  uint64_t* empty = full + NST_S;
  int* abort_s = reinterpret_cast<int*>(empty + NST_S);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST_S; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], NCW); }
    *abort_s = 0;
    fence_barrier_init();
  }
  __syncthreads();
  const Meta& m = *p.m;
  const int r0 = m.pad0[1] < m.nord ? m.pad0[1] : m.nord;
  const int u_lo = m.nord > 0 ? m.ord_ts[r0] * NB : 0, u_hi = m.nord > 0 ? m.ord_ts[m.nord] * NB : 0;
  if (warp < 4) {
    setmaxnreg_dec<32>();
    if (threadIdx.x != 0) return;
    uint32_t it = 0;
    bool bad = false;
    for (int u = u_lo + (int)blockIdx.x; u < u_hi && !bad; u += gridDim.x) {
      int e, tile, b;
      find_unit(m, NB, u, e, tile, b);
      const Tile t = m.tiles[tile];
      const uint32_t abytes = 2u * BLK_G, bbytes = 2u * 128u * (uint32_t)nv_size(t.nv);
      const uint8_t* a_src = p.wA + (size_t)(e * NB + b) * UNIT_A;
      const uint8_t* b_src = p.img_in + (size_t)t.row0 * ROW_BYTES;
      for (int i = 0; i < NGRP / 2; ++i, ++it) {
        const int slot = (int)(it % NST_S);
        if (!wait_bounded(&empty[slot], ((it / NST_S) & 1u) ^ 1u, abort_s, p.err, 2)) { bad = true; break; }
        mbar_expect_tx(&full[slot], abytes + bbytes);
        bulk_g2s(ring + slot * SLOT_S, a_src + (size_t)i * abytes, abytes, &full[slot]);
        bulk_g2s(ring + slot * SLOT_S + abytes, b_src + (size_t)i * bbytes, bbytes, &full[slot]);
      }
    }
    for (uint32_t j = it > (uint32_t)NST_S ? it - (uint32_t)NST_S : 0u; j < it; ++j) {
      const uint64_t t0 = global_ns();
      while (!mbar_try_wait(&full[j % NST_S], (j / NST_S) & 1u) && (long long)(global_ns() - t0) <= WATCHDOG_NS) {}
    }
    return;
  }
  setmaxnreg_inc<104>();
  const int cw = warp - 4;
  uint32_t it = 0;
  for (int u = u_lo + (int)blockIdx.x; u < u_hi; u += gridDim.x) {
    int e, tile, b;
    find_unit(m, NB, u, e, tile, b);
    const Tile t = m.tiles[tile];
    switch (t.nv) {
#define C1_CASE_S(V, NN)                                                                             \
  case V:                                                                                            \
    if constexpr (NN <= 64) consume_small<GEMM, NN>(p, ring, stg, full, empty, abort_s, it, cw, lane, e, b, t); \
    break;
      C1_NV_LIST(C1_CASE_S)
#undef C1_CASE_S
      default: break;
    }
  }
  if (threadIdx.x == CT0) bulk_wait0();
}
constexpr int SMEM_MID = NST_S * SLOT_S + STG_S + NCW * RSTR_S * 4 + 2 * NST_S * 8 + 2 * 8 + 16 + 16 + 4 * NEXP * 4;
DEVI int mid_gch(int P, int nctas) {
  const long long items = (long long)P * NGRP;
  const long long per = (items + nctas - 1) / nctas;
  const int g = (int)((per + 255) / 256) * 256;
  return g > 256 ? g : 256;
}
DEVI void mid_gather(const MidParams& mp, const Meta& m, const int* se, int c, int gch, int ctid) {
  const int* s_off = se;
  const int* s_cnt = se + NEXP;
  const int* s_q = se + 2 * NEXP;
  const int* s_ft = se + 3 * NEXP;
  const int P = m.npairs;
  const long long total = (long long)P * NGRP, i1 = (long long)(c + 1) * gch < total ? (long long)(c + 1) * gch : total;
  uint8_t* img = const_cast<uint8_t*>(mp.g[0].img_in);
  for (long long i = (long long)c * gch + ctid; i < i1; i += 32 * NCW) {
    const int G = (int)(i / P), q = (int)(i - (long long)G * P);
    const int e = expert_of_pair(s_off, s_cnt, q);
    const int r = q - s_off[e];
    const int slot = mp.pair_slot[(size_t)e * mp.S + r];
    const int j = r / s_q[e], n = r - j * s_q[e];
    const Tile t = m.tiles[s_ft[e] + j];
    const int N = nv_size(t.nv);
    if (G == 0) mp.slot_rv[slot] = make_int2((t.row0 + n) * 32 + t.nv, t.row0 * 32 + n);
    const uint4* src = reinterpret_cast<const uint4*>(mp.x + (size_t)(slot >> 3) * HID + G * 64);
    uint32_t w[32];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4 v = __ldg(src + k);
      w[4 * k] = v.x; w[4 * k + 1] = v.y; w[4 * k + 2] = v.z; w[4 * k + 3] = v.w;
    }
    uint8_t* dst = img + (size_t)t.row0 * ROW_BYTES + (size_t)G * 128 * N + (size_t)n * 16;
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc)
        *reinterpret_cast<uint4*>(dst + (size_t)(s4 * 2 + cc) * 16 * N) =
            make_uint4(w[2 * s4 + cc], w[8 + 2 * s4 + cc], w[16 + 2 * s4 + cc], w[24 + 2 * s4 + cc]);
  }
}
constexpr long long MID_TOTAL_SPIN_NS = WATCHDOG_NS;
template <int GEMM, int N>
DEVI void epilogue_mid(const GParams& p, uint8_t* stg, uint64_t* sbar, unsigned long long* sdesc, int* abort_s,
                       uint32_t& kh, int warp, int lane, int e, int b, int tile, const Tile& t, float (&ac)[N / 8][4]) {
  constexpr int NT = N / 8;
  const int g = lane >> 2, tq = lane & 3;
  const int ctid = (int)threadIdx.x - CT0;
  const float gsc = p.gs[e] * 128.0f;
  if constexpr (GEMM == 1) {
    (void)__all_sync(0xffffffffu, wait_bounded(&sbar[1], (kh & 1u) ^ 1u, abort_s, p.err, 6));
    const int wi = 4 * warp + (g >> 1);
    const int line = wi & 7, qd = wi >> 3;
    const bool ev = (g & 1) == 0;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const float g0 = __bfloat162float(__float2bfloat16_rn(ac[j][0] * gsc));
      const float u0 = __bfloat162float(__float2bfloat16_rn(ac[j][2] * gsc));
      const float g1 = __bfloat162float(__float2bfloat16_rn(ac[j][1] * gsc));
      const float u1 = __bfloat162float(__float2bfloat16_rn(ac[j][3] * gsc));
      const float v0 = __fdividef(g0, 1.0f + __expf(-g0)) * u0;
      const float v1 = __fdividef(g1, 1.0f + __expf(-g1)) * u1;
      const float send = ev ? v1 : v0;
      const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
      const float lo = ev ? v0 : recv, hi = ev ? recv : v1;
      const int n = 8 * j + 2 * tq + (ev ? 0 : 1);
      *reinterpret_cast<__nv_bfloat162*>(stg + (line * N + n) * 16 + qd * 4) = __floats2bfloat162_rn(lo, hi);
    }
    fence_proxy_async_smem();
    named_bar_sync(1, 32 * NCW);
    if (ctid == 0) {
      sdesc[0] = (unsigned long long)(p.img_out + (size_t)t.row0 * ROW_BYTES + (size_t)b * 128 * N);
      sdesc[1] = (unsigned long long)(128u * N) | ((unsigned long long)(uint32_t)tile << 32);
      mbar_arrive(&sbar[0]);
    }
    ++kh;
  } else {
    constexpr int NH = (N + 63) / 64;
    const int c0 = 16 * warp + g;
    __nv_bfloat16* sy = reinterpret_cast<__nv_bfloat16*>(stg);
    float* red = reinterpret_cast<float*>(stg + STG_S);
    const float wl = p.w1p[128 * b + c0], wh = p.w1p[128 * b + c0 + 8];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      const int nh = N - 64 * h < 64 ? N - 64 * h : 64;
      (void)__all_sync(0xffffffffu, wait_bounded(&sbar[1], (kh & 1u) ^ 1u, abort_s, p.err, 6));
      if (h > 0) named_bar_sync(1, 32 * NCW);
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int j = 8 * h + jj;
        if (j < NT) {
          const int n0 = 8 * jj + 2 * tq;
          const __nv_bfloat16 y0 = __float2bfloat16_rn(ac[j][0] * gsc), y1 = __float2bfloat16_rn(ac[j][1] * gsc);
          const __nv_bfloat16 y2 = __float2bfloat16_rn(ac[j][2] * gsc), y3 = __float2bfloat16_rn(ac[j][3] * gsc);
          sy[n0 * 128 + c0] = y0;
          sy[(n0 + 1) * 128 + c0] = y1;
          sy[n0 * 128 + c0 + 8] = y2;
          sy[(n0 + 1) * 128 + c0 + 8] = y3;
          const float z0 = __bfloat162float(y0) * wl, z2 = __bfloat162float(y2) * wh;
          const float z1 = __bfloat162float(y1) * wl, z3 = __bfloat162float(y3) * wh;
          float s0 = z0 * z0 + z2 * z2, s1 = z1 * z1 + z3 * z3;
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
          }
          if (g == 0) { red[warp * RSTR_S + n0] = s0; red[warp * RSTR_S + n0 + 1] = s1; }
        }
      }
      fence_proxy_async_smem();
      named_bar_sync(1, 32 * NCW);
      if (ctid == 0) {
        sdesc[0] = (unsigned long long)(p.img_out + (size_t)t.row0 * ROW_BYTES + (size_t)b * 256 * N + (size_t)h * 64 * 256);
        sdesc[1] = (unsigned long long)(256u * (uint32_t)nh) | (0xFFFFFFFFull << 32);
        mbar_arrive(&sbar[0]);
      }
      ++kh;
      if (ctid < nh && !is_aborted(abort_s)) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NCW; ++w) tot += red[w * RSTR_S + ctid];
        p.part[(size_t)(t.row0 + 64 * h + ctid) * 32 + b] = tot;
      }
    }
  }
}
__host__ __device__ constexpr int kg_mid(int n) { return n <= 64 ? 2 : 1; }
template <int GEMM, int N>
DEVI void consume_mid(const GParams& p, uint8_t* ring, uint8_t* stg, uint64_t* full, uint64_t* empty, uint64_t* sbar,
                      unsigned long long* sdesc, int* abort_s, uint32_t& it, uint32_t& kh, int warp, int lane, int e,
                      int b, int tile, const Tile& t) {
  constexpr int NT = N / 8, KG = kg_mid(N);
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
  for (int i = 0; i < NGRP / KG; ++i, ++it) {
    const int slot = (int)(it % NST_S);
    (void)__all_sync(0xffffffffu, wait_bounded(&full[slot], (it / NST_S) & 1u, abort_s, p.err, 1));
    const uint8_t* st = ring + slot * SLOT_S;
    uint32_t a[KG][4][4];
    wg_fence_acc<NT>(acc);
    decode_stage<KG>(st, warp, lane, a);
    const uint32_t b0 = smem_u32(st + KG * BLK_G);
    wgmma_fence();
#pragma unroll
    for (int gg = 0; gg < KG; ++gg)
#pragma unroll
      for (int s = 0; s < 4; ++s)
        wgmma_tile<N>(acc, a[gg][s], wg_desc(b0 + (uint32_t)((gg * 4 + s) * 32 * N), 16u * N, 128u));
    wgmma_commit();
    wgmma_wait0();
    wg_fence_acc<NT>(acc);
    wg_fence_a<KG>(a);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
  }
  epilogue_mid<GEMM, N>(p, stg, sbar, sdesc, abort_s, kh, warp, lane, e, b, tile, t, acc);
}
DEVI int mid_order(int c, int U1, bool ilv) {
  if (!ilv) return c;
  const int base = c < U1 ? 0 : U1, len = c < U1 ? U1 : U1 / 2, k = c - base;
  return base + ((k & 1) ? len - 1 - (k >> 1) : (k >> 1));
}
DEVI int mid_unit(const Meta& m, int U1, int u, int& e, int& tile, int& b) {
  const int gm = u < U1 ? 0 : 1;
  find_unit(m, gm ? 32 : 64, gm ? u - U1 : u, e, tile, b);
  return gm;
}
template <int V>
__global__ void __launch_bounds__(NTHR, 2) c1_mid(MidParams mp) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;
  uint8_t* stg = smem + NST_S * SLOT_S;
  uint64_t* full = reinterpret_cast<uint64_t*>(stg + STG_S + NCW * RSTR_S * 4);
  uint64_t* empty = full + NST_S;
  uint64_t* sbar = empty + NST_S;
  unsigned long long* sdesc = reinterpret_cast<unsigned long long*>(sbar + 2);
  int* uq = reinterpret_cast<int*>(sdesc + 2);
  int* abort_s = uq + NST_S;
  int* s_u = abort_s + 1;
  int* se = s_u + 3;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int* err = mp.g[0].err;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST_S; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], NCW); }
    mbar_init(&sbar[0], 1);
    mbar_init(&sbar[1], 1);
    *abort_s = 0;
    fence_barrier_init();
  }
  __syncthreads();
  const Meta& m = *mp.g[0].m;
  const int U1 = m.nord > 0 ? m.ord_ts[m.nord] * 64 : 0;
  const int gch = mid_gch(m.npairs, (int)gridDim.x);
  const int NG = mp.fg && m.nord > 0 ? (int)(((long long)m.npairs * NGRP + gch - 1) / gch) : 0;
  const int total = NG + U1 + U1 / 2;
  unsigned long long* tlh = mp.tl ? mp.tl + ((size_t)blockIdx.x * TL_U) * TL_F : nullptr;
  if (warp < 4) {
    setmaxnreg_dec<32>();
    if (warp == 1) {
      if (lane != 0) return;
      for (uint32_t k = 0;; ++k) {
        if (!wait_bounded(&sbar[0], k & 1u, abort_s, err, 5)) break;
        const unsigned long long dst = sdesc[0], d1 = sdesc[1];
        const uint32_t bytes = (uint32_t)(d1 & 0xFFFFFFFFull);
        const int tile = (int)(uint32_t)(d1 >> 32);
        if (bytes == 0) break;
        if (!is_aborted(abort_s)) {
          bulk_s2g(reinterpret_cast<void*>(dst), stg, bytes);
          bulk_commit();
        }
        bulk_wait_read0();
        mbar_arrive(&sbar[1]);
        if (tile >= 0) {
          bulk_wait0();
          fence_proxy_async_global();
          red_release_add(mp.done1 + tile, 1);
        }
      }
      bulk_wait0();
      return;
    }
    if (threadIdx.x != 0) return;
    if (tlh) tlh[0] = global_ns();
    const bool ilv = (mp.g[0].dbg & 32768) != 0;
    uint64_t spin_ns = 0, gspin_ns = 0;
    bool gok = false;
    uint32_t it = 0;
    bool bad = false;
    for (int k = 0; !bad; ++k) {
      const int c = atomicAdd(mp.claim, 1);
      if (c < NG) {
        const int slot = (int)(it % NST_S);
        if (!wait_bounded(&empty[slot], ((it / NST_S) & 1u) ^ 1u, abort_s, err, 2)) break;
        uq[slot] = -(2 + c);
        mbar_arrive(&full[slot]);
        ++it;
        continue;
      }
      if (c >= total) {
        const int slot = (int)(it % NST_S);
        if (wait_bounded(&empty[slot], ((it / NST_S) & 1u) ^ 1u, abort_s, err, 2)) {
          uq[slot] = -1;
          mbar_arrive(&full[slot]);
          ++it;
        }
        break;
      }
      const int u = mid_order(c - NG, U1, ilv);
      int e, tile, b;
      const int gm = mid_unit(m, U1, u, e, tile, b);
      const Tile t = m.tiles[tile];
      const int KG = kg_mid(nv_size(t.nv));
      const uint32_t abytes = (uint32_t)KG * BLK_G, bbytes = (uint32_t)KG * 128u * (uint32_t)nv_size(t.nv);
      const uint8_t* a_src = (gm ? mp.g[1].wA : mp.g[0].wA) + (size_t)(e * (gm ? 32 : 64) + b) * UNIT_A;
      const uint8_t* b_src = (gm ? mp.g[1].img_in : mp.g[0].img_in) + (size_t)t.row0 * ROW_BYTES;
      const int nstg = NGRP / KG;
      for (int i = 0; i < nstg; ++i, ++it) {
        const int slot = (int)(it % NST_S);
        if (!wait_bounded(&empty[slot], ((it / NST_S) & 1u) ^ 1u, abort_s, err, 2)) { bad = true; break; }
        if (i == 0) {
          uq[slot] = u;
          if (tlh && it == 0) tlh[1] = global_ns();
        }
        mbar_expect_tx(&full[slot], abytes + bbytes);
        bulk_g2s(ring + slot * SLOT_S, a_src + (size_t)i * abytes, abytes, &full[slot]);
        if (gm == 0 && !gok && NG > 0) {
          if (ld_acquire(mp.gdone) < NG) {
            const uint64_t t0 = global_ns();
            while (ld_acquire(mp.gdone) < NG) {
              if (is_aborted(abort_s)) break;
              if ((long long)(global_ns() - t0) > MID_TOTAL_SPIN_NS) { flag_error(abort_s, err, 9); break; }
              __nanosleep(32);
            }
            gspin_ns += global_ns() - t0;
          }
          fence_proxy_async_global();
          gok = true;
        }
        if (gm == 1 && i == 0) {
          if (ld_acquire(mp.done1 + tile) < 64) {
            const uint64_t t0 = global_ns();
            while (ld_acquire(mp.done1 + tile) < 64) {
              if (is_aborted(abort_s)) break;
              if ((long long)(global_ns() - t0) > MID_TOTAL_SPIN_NS) { flag_error(abort_s, err, 7); break; }
              __nanosleep(64);
            }
            spin_ns += global_ns() - t0;
          }
          fence_proxy_async_global();
        }
        bulk_g2s(ring + slot * SLOT_S + abytes, b_src + (size_t)i * bbytes, bbytes, &full[slot]);
      }
    }
    for (uint32_t j = it > (uint32_t)NST_S ? it - (uint32_t)NST_S : 0u; j < it; ++j) {
      const uint64_t t0 = global_ns();
      while (!mbar_try_wait(&full[j % NST_S], (j / NST_S) & 1u) && (long long)(global_ns() - t0) <= WATCHDOG_NS) {}
    }
    if (tlh) { tlh[(TL_U - 1) * TL_F] = spin_ns; tlh[(TL_U - 1) * TL_F + 1] = gspin_ns; }
    return;
  }
  setmaxnreg_inc<104>();
  const int cw = warp - 4;
  const int ctid = (int)threadIdx.x - CT0;
  uint32_t it = 0, ku = 0, kh = 0;
  if (ctid < NEXP) {
    se[ctid] = m.off[ctid]; se[NEXP + ctid] = m.cnt[ctid]; se[2 * NEXP + ctid] = m.qsz[ctid];
    se[3 * NEXP + ctid] = m.ftile[ctid];
  }
  for (;; ++ku) {
    const int slot = (int)(it % NST_S);
    (void)__all_sync(0xffffffffu, wait_bounded(&full[slot], (it / NST_S) & 1u, abort_s, err, 1));
    if (ctid == 0) *reinterpret_cast<volatile int*>(s_u) = is_aborted(abort_s) ? -1 : *reinterpret_cast<volatile int*>(&uq[slot]);
    named_bar_sync(2, 32 * NCW);
    const int u = *reinterpret_cast<volatile int*>(s_u);
    if (u == -1) break;
    const unsigned long long ts0 = tlh ? global_ns() : 0ull;
    if (u <= -2) {
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[slot]);
      ++it;
      mid_gather(mp, m, se, -(u + 2), gch, ctid);
      named_bar_sync(1, 32 * NCW);
      if (ctid == 0) {
        __threadfence();
        atomicAdd(mp.gdone, 1);
      }
      if (tlh && ctid == 0 && ku + 2 < (uint32_t)TL_U) {
        unsigned long long* en = tlh + (size_t)(1 + ku) * TL_F;
        en[0] = ts0; en[1] = global_ns(); en[2] = 0; en[3] = 0; en[4] = 0x12ull;
      }
      continue;
    }
    int e, tile, b;
    const int gm = mid_unit(m, U1, u, e, tile, b);
    const Tile t = m.tiles[tile];
    switch (gm * 16 + t.nv) {
#define C1_CASE_M(V, NN)                                                                                          \
  case V:                                                                                                         \
    consume_mid<1, NN>(mp.g[0], ring, stg, full, empty, sbar, sdesc, abort_s, it, kh, cw, lane, e, b, tile, t); \
    break;                                                                                                        \
  case 16 + V:                                                                                                    \
    consume_mid<2, NN>(mp.g[1], ring, stg, full, empty, sbar, sdesc, abort_s, it, kh, cw, lane, e, b, tile, t); \
    break;
      C1_CASE_M(0, 8) C1_CASE_M(1, 16) C1_CASE_M(2, 24) C1_CASE_M(3, 32)
      C1_CASE_M(4, 40) C1_CASE_M(5, 48) C1_CASE_M(6, 56) C1_CASE_M(7, 64)
#undef C1_CASE_M
      default: flag_error(abort_s, err, 8); break;
    }
    if (tlh && ctid == 0 && ku + 2 < (uint32_t)TL_U) {
      unsigned long long* en = tlh + (size_t)(1 + ku) * TL_F;
      en[0] = ts0; en[1] = global_ns(); en[2] = 0; en[3] = 0;
      en[4] = ((unsigned long long)u << 20) | ((unsigned long long)nv_size(t.nv) << 8) | (0x10ull + (unsigned long long)gm);
    }
  }
  if (ctid == 0) {
    (void)wait_bounded(&sbar[1], (kh & 1u) ^ 1u, abort_s, err, 6);
    sdesc[1] = 0;
    mbar_arrive(&sbar[0]);
    if (tlh) { tlh[2] = global_ns(); tlh[4] = ku; }
  }
}
}
"""
_C1_MISC_CU = r"""#include "c1.cuh"
namespace c1 {
__global__ void __launch_bounds__(256) c1_route(const int* __restrict__ ids, int S, int ls, int cap_rows, int tmax,
                                                Meta* __restrict__ m, int2* __restrict__ slot_rv,
                                                int* __restrict__ pair_slot) {
  __shared__ int s_last;
  __shared__ int s_nt[NEXP];
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * blockDim.x;
  for (int s0 = blockIdx.x * blockDim.x + (threadIdx.x & ~31); s0 < S; s0 += stride) {
    const int s = s0 + lane;
    int e = NEXP;
    if (s < S) { const int l = ids[s] - ls; if (l >= 0 && l < NEXP) e = l; }
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    const int leader = __ffs(peers) - 1;
    int base = 0;
    if (lane == leader && e < NEXP) base = atomicAdd(&m->cnt_acc[e], __popc(peers));
    base = __shfl_sync(0xffffffffu, base, leader);
    if (s < S) {
      const int r = base + __popc(peers & ((1u << lane) - 1u));
      if (e < NEXP) pair_slot[(size_t)e * S + r] = s;
      else slot_rv[s] = make_int2(-1, 0);
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) s_last = atomicAdd(&m->ticket, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!s_last || threadIdx.x >= 32) return;
  __threadfence();
  const int e = lane;
  const int c = atomicAdd(&m->cnt_acc[e], 0);
  m->cnt_acc[e] = 0;
  const int nt = c > 0 ? (c + tmax - 1) / tmax : 0;
  const int q = c > 0 ? (c + nt - 1) / nt : 1;
  const int v = (q + 7) / 8 - 1;
  const int rows_e = nt * nv_size(v);
  int off = c, ft = nt, rw = rows_e;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, off, o), b = __shfl_up_sync(0xffffffffu, ft, o),
              d = __shfl_up_sync(0xffffffffu, rw, o);
    if (lane >= o) { off += a; ft += b; rw += d; }
  }
  const int npairs = __shfl_sync(0xffffffffu, off, 31), ntiles = __shfl_sync(0xffffffffu, ft, 31),
            rows = __shfl_sync(0xffffffffu, rw, 31);
  off -= c; ft -= nt; rw -= rows_e;
  const bool ok = ntiles <= MAX_TILES && rows <= cap_rows;
  m->cnt[e] = c; m->off[e] = off; m->qsz[e] = q; m->ftile[e] = c > 0 ? ft : -1;
  if (ok) {
    for (int j = 0; j < nt; ++j) {
      Tile& t = m->tiles[ft + j];
      t.e = e; t.q0 = off + j * q; t.n = c - j * q < q ? c - j * q : q; t.nv = v; t.row0 = rw + j * nv_size(v);
      m->done1[ft + j] = 0;
    }
  }
  int rank = 0;
  for (int f = 0; f < NEXP; ++f) {
    const int cf = __shfl_sync(0xffffffffu, c, f);
    rank += (cf > c || (cf == c && f < e)) ? 1 : 0;
  }
  const int nord = __popc(__ballot_sync(0xffffffffu, c > 0));
  const int nsplit64 = __popc(__ballot_sync(0xffffffffu, c > 64));
  if (c > 0) s_nt[rank] = nt;
  __syncwarp();
  int ts = lane < nord ? s_nt[lane] : 0;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, ts, o);
    if (lane >= o) ts += a;
  }
  if (c > 0 && ok) { m->ord_e[rank] = e; m->ord_t0[rank] = ft; m->ord_nt[rank] = nt; }
  if (lane < nord) m->ord_ts[lane + 1] = ts;
  if (lane == 0) {
    m->ord_ts[0] = 0;
    m->nord = ok ? nord : 0;
    m->pad0[1] = ok ? nsplit64 : 0;
    m->ntiles = ok ? ntiles : 0;
    m->npairs = ok ? npairs : 0;
    m->rows = rows;
    m->err = ok ? 0 : 1000;
    m->ticket = 0;
    m->claim = 0;
    m->gdone = 0;
  }
}
__global__ void __launch_bounds__(256) c1_gather(const __nv_bfloat16* __restrict__ x, const Meta* __restrict__ m,
                                                 const int* __restrict__ pair_slot, int S, int2* __restrict__ slot_rv,
                                                 uint8_t* __restrict__ img) {
  __shared__ int s_off[NEXP], s_cnt[NEXP], s_q[NEXP], s_ft[NEXP];
  if (threadIdx.x < NEXP) {
    s_off[threadIdx.x] = m->off[threadIdx.x]; s_cnt[threadIdx.x] = m->cnt[threadIdx.x];
    s_q[threadIdx.x] = m->qsz[threadIdx.x]; s_ft[threadIdx.x] = m->ftile[threadIdx.x];
  }
  __syncthreads();
  const int P = m->npairs;
  const long long total = (long long)P * NGRP;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
    const int G = (int)(i / P), q = (int)(i - (long long)G * P);
    const int e = expert_of_pair(s_off, s_cnt, q);
    const int r = q - s_off[e];
    const int slot = pair_slot[(size_t)e * S + r];
    const int j = r / s_q[e], n = r - j * s_q[e];
    const Tile t = m->tiles[s_ft[e] + j];
    const int N = nv_size(t.nv);
    if (G == 0) slot_rv[slot] = make_int2((t.row0 + n) * 32 + t.nv, t.row0 * 32 + n);
    const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)(slot >> 3) * HID + G * 64);
    uint32_t w[32];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4 v = __ldg(src + k);
      w[4 * k] = v.x; w[4 * k + 1] = v.y; w[4 * k + 2] = v.z; w[4 * k + 3] = v.w;
    }
    uint8_t* dst = img + (size_t)t.row0 * ROW_BYTES + (size_t)G * 128 * N + (size_t)n * 16;
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
      for (int c = 0; c < 2; ++c)
        *reinterpret_cast<uint4*>(dst + (size_t)(s4 * 2 + c) * 16 * N) =
            make_uint4(w[2 * s4 + c], w[8 + 2 * s4 + c], w[16 + 2 * s4 + c], w[24 + 2 * s4 + c]);
  }
}
__global__ void __launch_bounds__(128) c1_finalize(const Meta* __restrict__ m, const int2* __restrict__ slot_rv,
                                                   const float* __restrict__ tw, const uint8_t* __restrict__ yimg,
                                                   const float* __restrict__ part, const float* __restrict__ w1p,
                                                   __nv_bfloat16* __restrict__ out) {
  __shared__ float s_coef[8];
  __shared__ long long s_row[8];
  __shared__ int s_n[8];
  __shared__ int s_cnt;
  const int tok = blockIdx.x;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x, k = lane >> 2, i = lane & 3;
    const int s = tok * 8 + k;
    const int2 rv = m->nord > 0 ? slot_rv[s] : make_int2(-1, 0);
    const float w = rv.x >= 0 ? tw[s] : 0.0f;
    float ss = 0.0f;
    if (rv.x >= 0) {
      const size_t pr = (size_t)(rv.x >> 5);
      const float4 a = __ldg(reinterpret_cast<const float4*>(part + pr * 32) + 2 * i);
      const float4 c = __ldg(reinterpret_cast<const float4*>(part + pr * 32) + 2 * i + 1);
      ss = ((a.x + a.y) + (a.z + a.w)) + ((c.x + c.y) + (c.z + c.w));
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const unsigned live = __ballot_sync(0xffffffffu, rv.x >= 0 && i == 0);
    if (rv.x >= 0 && i == 0) {
      const int pos = __popc(live & ((1u << lane) - 1u));
      s_coef[pos] = w * rsqrtf(ss * (1.0f / 4096.0f) + 1e-8f);
      s_row[pos] = (long long)rv.y * 256;
      s_n[pos] = nv_size(rv.x & 31);
    }
    if (lane == 0) s_cnt = __popc(live);
  }
  __syncthreads();
  const int c0 = threadIdx.x * 32;
  const int cnt = s_cnt;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.0f;
#pragma unroll 1
  for (int k = 0; k < cnt; ++k) {
    const float coef = s_coef[k];
    const uint4* yr = reinterpret_cast<const uint4*>(yimg + s_row[k] + (long long)(c0 >> 7) * 256 * s_n[k] +
                                                     (c0 & 127) * 2);
    uint4 v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] = yr[q];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t u[4] = {v[q].x, v[q].y, v[q].z, v[q].w};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[h]));
        o[8 * q + 2 * h] += coef * f.x;
        o[8 * q + 2 * h + 1] += coef * f.y;
      }
    }
  }
  uint32_t rr[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float2 wv = *reinterpret_cast<const float2*>(w1p + c0 + 2 * i);
    const __nv_bfloat162 h = __floats2bfloat162_rn(o[2 * i] * wv.x, o[2 * i + 1] * wv.y);
    rr[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * HID + c0);
#pragma unroll
  for (int q = 0; q < 4; ++q) dst[q] = make_uint4(rr[4 * q], rr[4 * q + 1], rr[4 * q + 2], rr[4 * q + 3]);
}
}
void c1_launch_gemm1(cudaStream_t st, const c1::GParams& p, int nsm);
void c1_launch_gemm2(cudaStream_t st, const c1::GParams& p, int nsm);
void c1_launch_mid(cudaStream_t st, const c1::MidParams& p, int nsm);
extern "C" long long c1_meta_ints() { return (long long)(sizeof(c1::Meta) / 4); }
extern "C" long long c1_meta_tiles() { return (long long)(offsetof(c1::Meta, tiles) / 4); }
extern "C" long long c1_run(long long stages, long long x, long long ids, long long tw, long long M, long long ls,
                            long long w13b, long long w2b, long long gs13, long long gs2, long long w1p, long long meta,
                            long long slot_e, long long slot_r, long long pair_slot, long long part, long long img_a,
                            long long img_b, long long out, long long cap_rows, long long pf, long long nsm,
                            long long stream, long long dbg, long long tmax, long long tl) {
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  c1::Meta* m = reinterpret_cast<c1::Meta*>(meta);
  int2* srv = reinterpret_cast<int2*>(slot_e);
  int* ps = reinterpret_cast<int*>(pair_slot);
  uint8_t* ia = reinterpret_cast<uint8_t*>(img_a);
  uint8_t* ib = reinterpret_cast<uint8_t*>(img_b);
  const int n_sm = (int)nsm, S = (int)M * 8;
  if ((stages & 1) && S > 0) {
    int g = (S + 255) / 256;
    if (g > 2 * n_sm) g = 2 * n_sm;
    c1::c1_route<<<g, 256, 0, st>>>(reinterpret_cast<const int*>(ids), S, (int)ls, (int)cap_rows, (int)tmax, m, srv,
                                     ps);
  }
  const bool mid = (dbg & 16384) != 0 && (stages & 12) == 12;
  const bool midg = mid && (stages & 2) && !(dbg & 8192);
  if ((stages & 2) && !midg)
    c1::c1_gather<<<n_sm * 8, 256, 0, st>>>(reinterpret_cast<const __nv_bfloat16*>(x), m, ps, S, srv, ia);
  c1::GParams p;
  p.m = m; p.err = reinterpret_cast<int*>(meta); p.w1p = reinterpret_cast<const float*>(w1p);
  p.part = reinterpret_cast<float*>(part); p.pf = (int)pf; p.dbg = (int)dbg;
  if (mid) {
    c1::MidParams mp;
    mp.g[0] = p; mp.g[1] = p;
    mp.g[0].wA = reinterpret_cast<const uint8_t*>(w13b); mp.g[0].gs = reinterpret_cast<const float*>(gs13);
    mp.g[0].img_in = ia; mp.g[0].img_out = ib;
    mp.g[1].wA = reinterpret_cast<const uint8_t*>(w2b); mp.g[1].gs = reinterpret_cast<const float*>(gs2);
    mp.g[1].img_in = ib; mp.g[1].img_out = ia;
    mp.claim = &m->claim;
    mp.gdone = &m->gdone;
    mp.done1 = &m->done1[0];
    mp.x = reinterpret_cast<const __nv_bfloat16*>(x);
    mp.pair_slot = ps;
    mp.slot_rv = srv;
    mp.S = S;
    mp.fg = midg ? 1 : 0;
    mp.tl = reinterpret_cast<unsigned long long*>(tl);
    c1_launch_mid(st, mp, n_sm);
    stages &= ~14LL;
  }
  if (stages & 4) {
    p.wA = reinterpret_cast<const uint8_t*>(w13b); p.gs = reinterpret_cast<const float*>(gs13);
    p.img_in = ia; p.img_out = ib;
    c1_launch_gemm1(st, p, n_sm);
  }
  if (stages & 8) {
    p.wA = reinterpret_cast<const uint8_t*>(w2b); p.gs = reinterpret_cast<const float*>(gs2);
    p.img_in = ib; p.img_out = ia;
    c1_launch_gemm2(st, p, n_sm);
  }
  if ((stages & 16) && M > 0)
    c1::c1_finalize<<<(int)M, 128, 0, st>>>(m, srv, reinterpret_cast<const float*>(tw), ia,
                                             reinterpret_cast<const float*>(part), reinterpret_cast<const float*>(w1p),
                                             reinterpret_cast<__nv_bfloat16*>(out));
  return (long long)cudaGetLastError();
}
"""
_C1_G_CU = r"""#include "c1_kernels.cuh"
void C1_LAUNCH_NAME(cudaStream_t st, const c1::GParams& p, int nsm) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(c1::c1_gemm<C1_GEMM, 2, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, c1::SMEM_BYTES);
    cudaFuncSetAttribute(c1::c1_gemm_small<C1_GEMM>, cudaFuncAttributeMaxDynamicSharedMemorySize, c1::SMEM_S);
    attr = true;
  }
  c1::c1_gemm<C1_GEMM, 2, 3><<<nsm, c1::NTHR, c1::SMEM_BYTES, st>>>(p);
  if (p.dbg & 4096) c1::c1_gemm_small<C1_GEMM><<<2 * nsm, c1::NTHR, c1::SMEM_S, st>>>(p);
}
"""
_C1_MID_CU = r"""#include "c1_kernels.cuh"
void c1_launch_mid(cudaStream_t st, const c1::MidParams& p, int nsm) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(c1::c1_mid<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, c1::SMEM_MID);
    attr = true;
  }
  c1::c1_mid<0><<<2 * nsm, c1::NTHR, c1::SMEM_MID, st>>>(p);
}
extern "C" long long c1_mid_attr(long long which) {
  cudaFuncAttributes a;
  cudaFuncSetAttribute(c1::c1_mid<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, c1::SMEM_MID);
  if (cudaFuncGetAttributes(&a, c1::c1_mid<0>) != cudaSuccess) return -1;
  if (which == 0) return a.numRegs;
  if (which == 1) return (long long)a.localSizeBytes;
  int n = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, c1::c1_mid<0>, c1::NTHR, c1::SMEM_MID);
  return which == 2 ? n : (long long)c1::SMEM_MID;
}
"""
_C1_BIND_CPP = r"""#include <pybind11/pybind11.h>
extern "C" {
long long c1_meta_ints();
long long c1_meta_tiles();
long long c1_mid_attr(long long which);
long long c1_run(long long stages, long long x, long long ids, long long tw, long long M, long long ls, long long w13b,
                 long long w2b, long long gs13, long long gs2, long long w1p, long long meta, long long slot_e,
                 long long slot_r, long long pair_slot, long long part, long long img_a, long long img_b,
                 long long out, long long cap_rows, long long pf, long long nsm, long long stream, long long dbg,
                 long long tmax, long long tl);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("meta_ints", &c1_meta_ints);
  mod.def("meta_tiles", &c1_meta_tiles);
  mod.def("mid_attr", &c1_mid_attr);
  mod.def("run", &c1_run);
}
"""
def _wgmma_tiles_src(ns=C1_NVS):
    out = []
    for n in ns:
        nt = n // 8
        nreg = 4 * nt
        dl = ", ".join("%" + str(i) for i in range(nreg))
        al = ", ".join("%" + str(nreg + i) for i in range(4))
        outs = ", ".join('"+f"(d[%d][%d])' % (j, i) for j in range(nt) for i in range(4))
        out.append(
            "template <>\n"
            "DEVI void wgmma_tile<%d>(float (&d)[%d][4], const uint32_t (&a)[4], uint64_t desc) {\n" % (n, nt)
            + '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n' % (nreg + 5)
            + '      "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n"\n'
            % (n, dl, al, nreg + 4)
            + "      : " + outs + "\n"
            + '      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n}')
    return "\n".join(out)
def c1_sources():
    g = _C1_G_CU
    return {
        "c1.cuh": _C1_CUH.replace("//@@WGMMA_TILES@@", _wgmma_tiles_src()),
        "c1_kernels.cuh": _C1_KERNELS_CUH,
        "c1_misc.cu": _C1_MISC_CU,
        "c1_g1.cu": "#define C1_GEMM 1\n#define C1_LAUNCH_NAME c1_launch_gemm1\n" + g,
        "c1_g2.cu": "#define C1_GEMM 2\n#define C1_LAUNCH_NAME c1_launch_gemm2\n" + g,
        "c1_mid.cu": _C1_MID_CU,
        "bind.cpp": _C1_BIND_CPP,
    }
C1_LAST_SRC_DIR = None
def write_sources(src_dir, files):
    import fcntl
    os.makedirs(src_dir, exist_ok=True)
    sources = []
    with open(os.path.join(src_dir, ".write.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for fn, txt in files.items():
            path = os.path.join(src_dir, fn)
            if not (os.path.exists(path) and open(path).read() == txt):
                tmp = f"{path}.{os.getpid()}.tmp"
                with open(tmp, "w") as f:
                    f.write(txt)
                os.replace(tmp, path)
            if fn.endswith((".cu", ".cpp")):
                sources.append(path)
    return sources
def c1_build(base="muse_spark_prefill_moe", extra_flags=(), verbose=False):
    files = c1_sources()
    flags = C1_NVCC + list(extra_flags)
    blob = "".join(k + files[k] for k in sorted(files)) + repr(flags)
    name = f"{base}_{hashlib.sha1(blob.encode()).hexdigest()[:12]}"
    src_dir = os.path.join(tempfile.gettempdir(), "muse_spark_prefill_moe_src", name)
    sources = write_sources(src_dir, files)
    global C1_LAST_SRC_DIR
    C1_LAST_SRC_DIR = src_dir
    t0 = time.time()
    mod = cpp_extension.load(name=name, sources=sources, extra_cflags=["-O2", "-std=c++17"],
                             extra_cuda_cflags=flags, extra_include_paths=[src_dir], with_cuda=True, verbose=verbose)
    return mod, time.time() - t0
_DEC_MASK = 0x81C081C0
_DEC_BITS = (6, 7, 8, 15, 22, 23, 24, 31)
def _decode_word_py(w):
    rot = ((w << 10) | (w >> 22)) & 0xFFFFFFFF
    return (w & _DEC_MASK, rot & _DEC_MASK, (w << 4) & _DEC_MASK, ((w >> 2) ^ (w << 6)) & _DEC_MASK)
def _word_to_bytes_py(w):
    c = 0
    for i, o in enumerate(_decode_word_py(w)):
        for j, d in enumerate(_DEC_BITS):
            c |= ((o >> d) & 1) << (8 * i + j)
    return c
def _gf2_encode_luts():
    cols = [_word_to_bytes_py(1 << j) for j in range(32)]
    rows = [[(cols[j] >> r) & 1 for j in range(32)] + [int(k == r) for k in range(32)] for r in range(32)]
    for c in range(32):
        p = next(i for i in range(c, 32) if rows[i][c])
        rows[c], rows[p] = rows[p], rows[c]
        for i in range(32):
            if i != c and rows[i][c]:
                rows[i] = [a ^ b for a, b in zip(rows[i], rows[c])]
    inv_cols = [sum(rows[j][32 + k] << j for j in range(32)) for k in range(32)]
    luts = [[0] * 256 for _ in range(4)]
    for i in range(4):
        for b in range(256):
            w = 0
            for j in range(8):
                if (b >> j) & 1:
                    w ^= inv_cols[8 * i + j]
            luts[i][b] = w
    for i in range(4):
        for b in (0, 1, 0x0F, 0x10, 0x5A, 0x88, 0xF7, 0xFF):
            assert _word_to_bytes_py(luts[i][b]) == b << (8 * i)
    return luts
_GF2_LUTS = None
def _repack_indices(kind, device):
    n_rows = 8192 if kind == "w13" else 4096
    tiles = n_rows // 16
    def ar(n, dim, ndim):
        shape = [1] * ndim
        shape[dim] = n
        return torch.arange(n, device=device).view(shape)
    T, G, g, t, s, i = (ar(tiles, 0, 6), ar(64, 1, 6), ar(8, 2, 6), ar(4, 3, 6), ar(4, 4, 6), ar(4, 5, 6))
    hi = (i % 2) == 1
    if kind == "w13":
        row = torch.where(hi, 4096 + 8 * T + g, 8 * T + g)
    else:
        row = torch.where(hi, 16 * T + 8 + g, 16 * T + g)
    kbyte = 32 * G + 8 * t + 2 * s + (i >= 2).long()
    idx = (row * 2048 + kbyte).expand(tiles, 64, 8, 4, 4, 4).reshape(-1)
    T5, G5, t5, g5, r5 = (ar(tiles, 0, 5), ar(64, 1, 5), ar(4, 2, 5), ar(8, 3, 5), ar(2, 4, 5))
    if kind == "w13":
        srow = torch.where(r5 == 1, 4096 + 8 * T5 + g5, 8 * T5 + g5)
    else:
        srow = torch.where(r5 == 1, 16 * T5 + 8 + g5, 16 * T5 + g5)
    sidx = (srow * 256 + 4 * G5 + t5).expand(tiles, 64, 4, 8, 2).reshape(-1)
    return idx, sidx
def _decode_mismatches(words, b):
    w = words.long() & 0xFFFFFFFF
    m = _DEC_MASK
    rot = ((w << 10) | (w >> 22)) & 0xFFFFFFFF
    outs = (w & m, rot & m, (w << 4) & m, ((w >> 2) ^ (w << 6)) & m)
    bad = torch.zeros((), dtype=torch.int64, device=w.device)
    for i, o in enumerate(outs):
        byte = ((o >> 6) & 7) | ((o >> 12) & 8) | ((o >> 18) & 0x70) | ((o >> 24) & 0x80)
        bad += (byte != b[:, i]).sum()
    return bad
def repack_block_major(codes, scales, kind, check=True):
    global _GF2_LUTS
    if _GF2_LUTS is None:
        _GF2_LUTS = _gf2_encode_luts()
    device = codes.device
    vals = [[v - (1 << 32) if v >= (1 << 31) else v for v in row] for row in _GF2_LUTS]
    lut = torch.tensor(vals, dtype=torch.int32, device=device)
    n_rows = 8192 if kind == "w13" else 4096
    tiles = n_rows // 16
    nb = tiles // 8
    E = codes.shape[0]
    idx, sidx = _repack_indices(kind, device)
    out = torch.empty((E, nb, 64, 8, 576), dtype=torch.uint8, device=device)
    tmp = torch.empty((tiles, 64, 576), dtype=torch.uint8, device=device)
    bad = torch.zeros((), dtype=torch.int64, device=device)
    sc = scales.view(torch.uint8)
    for e in range(E):
        b = codes[e].reshape(-1)[idx].view(-1, 4).long()
        words = lut[0][b[:, 0]] ^ lut[1][b[:, 1]] ^ lut[2][b[:, 2]] ^ lut[3][b[:, 3]]
        tmp[:, :, :512].copy_(words.view(tiles, 64, 128).view(torch.uint8))
        tmp[:, :, 512:].copy_(sc[e].reshape(-1)[sidx].view(tiles, 64, 64))
        out[e].copy_(tmp.view(nb, 8, 64, 576).transpose(1, 2))
        if check:
            bad += _decode_mismatches(words, b)
        del b, words
    sf_lo, sf_hi = int(sc.min().item()), int(sc.max().item())
    return out, int(bad.item()), (sf_lo, sf_hi)
class C1Moe:
    def __init__(self, ext, w13b, w2b, gs13, gs2, w1p, max_m, device, pf=0):
        assert int(ext.meta_tiles()) == C1_META_TILES
        self.ext = ext
        self.w13b, self.w2b = w13b.contiguous(), w2b.contiguous()
        self.gs13 = gs13.float().contiguous()
        self.gs2 = gs2.float().contiguous()
        self.w1p = w1p.float().contiguous()
        self.device = device
        self.pf = pf
        self.dbg = 0
        self.tmax = 256
        self.small_m = 1024
        self.mid_m = 1024
        self.mid_tmax = 64
        self.tl = None
        self.nsm = torch.cuda.get_device_properties(device).multi_processor_count
        self.meta = torch.zeros(int(ext.meta_ints()), dtype=torch.int32, device=device)
        self.max_m = 0
        self._alloc(max_m)
    def _alloc(self, m):
        s = 8 * m
        self.max_m = m
        self.cap_rows = 2 * s + 1024
        dev = self.device
        self.slot_e = torch.empty(2 * s, dtype=torch.int32, device=dev)
        self.slot_r = torch.empty(s, dtype=torch.int32, device=dev)
        self.pair_slot = torch.empty(C1_NEXP * s, dtype=torch.int32, device=dev)
        self.part = torch.empty(self.cap_rows * 32, dtype=torch.float32, device=dev)
        self.img_a = torch.empty(self.cap_rows * 8192, dtype=torch.uint8, device=dev)
        self.img_b = torch.empty(self.cap_rows * 8192, dtype=torch.uint8, device=dev)
    def timeline(self, on=True):
        self.tl = torch.zeros(C1B_TL_GEMM_WORDS + 8, dtype=torch.int64, device=self.device) if on else None
    def forward(self, x, ids, tw, ls=0, stages=31, out=None):
        m = x.shape[0]
        assert 8 <= self.mid_tmax <= 64 and self.mid_tmax % 8 == 0
        if self.tl is not None:
            self.tl.zero_()
        if m > self.max_m:
            self._alloc(m)
        x = x.contiguous()
        if ids.dtype != torch.int32:
            ids = ids.to(torch.int32)
        ids = ids.contiguous()
        tw = tw.float().contiguous()
        if out is None:
            out = torch.empty((m, C1_HID), dtype=torch.bfloat16, device=x.device)
        assert x.dtype == torch.bfloat16 and x.shape[1] == C1_HID and ids.shape == (m, 8) and tw.shape == (m, 8)
        rc = self.ext.run(stages, x.data_ptr(), ids.data_ptr(), tw.data_ptr(), m, int(ls), self.w13b.data_ptr(),
                          self.w2b.data_ptr(), self.gs13.data_ptr(), self.gs2.data_ptr(), self.w1p.data_ptr(),
                          self.meta.data_ptr(), self.slot_e.data_ptr(), self.slot_r.data_ptr(),
                          self.pair_slot.data_ptr(), self.part.data_ptr(), self.img_a.data_ptr(),
                          self.img_b.data_ptr(), out.data_ptr(), self.cap_rows, self.pf, self.nsm,
                          torch.cuda.current_stream(self.device).cuda_stream,
                          self.dbg | ((16384 if m <= self.mid_m else 4096 if m <= self.small_m else 0)),
                          self.mid_tmax if m <= self.mid_m else self.tmax, 0 if self.tl is None else self.tl.data_ptr())
        if rc:
            raise RuntimeError(f"C1 launch error {rc}")
        return out
    def info(self):
        h = self.meta[:4].tolist()
        return h[0], h[1], h[2], h[3]
    def self_test(self, ms=(1, 64, 300, 753, 1024), seed=7, tol=1.5e-2):
        dev = self.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        worst, ok = 0.0, True
        saved = self.mid_m
        try:
            for m in ms:
                x = torch.randn((m, C1_HID), generator=gen, device=dev).to(torch.bfloat16)
                ids = torch.stack([torch.randperm(256, generator=gen, device=dev)[:8] for _ in range(m)])
                ids = ids.to(torch.int32).contiguous()
                tw = torch.rand((m, 8), generator=gen, device=dev)
                tw = (tw / tw.sum(-1, keepdim=True)).float().contiguous()
                self.mid_m = max(saved, m)
                a = self.forward(x, ids, tw, 0).float()
                ok = ok and self.info()[0] == 0
                self.mid_m = 0
                b = self.forward(x, ids, tw, 0).float()
                ok = ok and self.info()[0] == 0
                rel = float((a - b).norm() / b.norm().clamp_min(1e-12)) if bool(b.abs().sum() > 0) else float(a.abs().sum())
                worst = max(worst, rel)
        finally:
            self.mid_m = saved
        return ok and worst < tol, worst
