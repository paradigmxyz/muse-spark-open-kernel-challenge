# Derived work. Base: https://github.com/vjeux/okc-2026 (muse_moe_w4a16.py), Copyright (c) 2026 vjeux,
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modifications Copyright (c) 2026 Madhavan113, same license.
# Upstream NOTICE (https://github.com/Madhavan113/kerneloptimizer/blob/HEAD/NOTICE; this file is its
# muse_moe_w4a16/submission.py):
#   Open Kernel Challenge submissions in this repository (muse_attention_decode/submission.py,
#   muse_moe_w4a16/submission.py, muse_bf16_proj/submission.py, muse_decode_layer/submission.py, muse_prefill_layer/submission.py)
#   are derived works based on https://github.com/vjeux/okc-2026, Copyright (c) 2026 vjeux,
#   licensed under the Apache License, Version 2.0. Modifications Copyright (c) 2026 Madhavan113.
#   The previous original kernels are kept as */submission_ours.py (same license).
"""NVFP4 W4A16 MoE kernels for Muse Spark on Hopper, on one repacked weight bank that replaces Marlin's copy at load.

SGLANG_MUSE_SPARK_W4A16_MOE=0 keeps the stock Marlin path. Every layer the kernels cannot represent (other GPUs, expert
counts, shapes, norm forms, scale ranges) stays on Marlin, and a failed build or self-test turns the path off.
"""
import logging
import os

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import muse_spark_w4a16_moe_prefill as moe_prefill
from sglang.srt.layers.muse_spark import muse_spark_w4a16_moe_steal as moe_steal
from torch.utils.cpp_extension import load_inline

logger = logging.getLogger(__name__)

CUDA_SRC = r'''#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define SILU_DIV(a, b) __fdividef((a), (b))
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
namespace w4a16 {
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
constexpr int HD = 4096, ID = 4096;
constexpr int NW = 16, NT = NW * 32;
constexpr int NTL = NT + 64;
constexpr int WGS_GRIDX = 1;
#define TIDX threadIdx.x
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
constexpr int SK_T = 8;
constexpr int RED_W = 4;
constexpr int FT_T = 64;  // tokens per full job (wgmma N)
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
#ifndef FP4MOE_MMAX
#define FP4MOE_MMAX 384
#endif
#ifndef FP4MOE_DONEJ
#define FP4MOE_DONEJ 136
#endif
// Ints reserved for the xready flags (16 per job). 4096 caps MMAX at 1728; the big build may raise it (SGLANG_FP4MOE_BIGMMAX).
#ifndef FP4MOE_XRI
#define FP4MOE_XRI 4096
#endif
constexpr int MMAX = FP4MOE_MMAX, EMAX = MMAX * 8;
constexpr int JDIV = 64;
constexpr int JMAX = 32 + EMAX / JDIV + 8;
static_assert(JMAX <= 512 && JMAX * 16 <= FP4MOE_XRI, "JMAX scratch bounds");
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;
  const unsigned char* wAf; const unsigned char* wBf;
  const unsigned char* wAu; const unsigned char* wBu;
  const unsigned char* wAn; const unsigned char* wBn;
  const unsigned char* wAs; const unsigned char* wBs;
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  int* xready;
  int* doneAs;
  uint32_t zero;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  const float* logits;
  const float* rbias;
  const int* lsp;
  int* gid_out;
  const float* rsp;
  int M, lo, nloc;
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
  unsigned long long* dbg;
  short* rt;  // unused, always null
};
struct Smem {
  uint32_t lut[256];
  float red[1][1][1][RED_W];
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
  int wgr[4];
  int wgd[4];
  int wseg[16];
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX];
  int forder[1];
  int njF, njS, unit;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[1];  // unused
  int unit_next, unit_next2;
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
};
#define ENT(p, i) S.ent[i]
#define POS(p, i) S.pos[i]
#define RS_T(tok) 1.f
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
#define TOPKW(i) __ldca(p.topk_w + (i))
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}
__device__ void route(const Params& p, Smem& S) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  {
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldca(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
  }
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      ENT(p, q) = (short)i;
      POS(p, i) = (short)q;
    } else if (i < i1) {
      POS(p, i) = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}
__device__ __forceinline__ float probe_q(float v) {
  return v;
}
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
#ifndef FP4MOE_WGSNX
#define FP4MOE_WGSNX 3
#endif
#ifndef FP4MOE_WGSNS
#define FP4MOE_WGSNS 3
#endif
constexpr int WGS_NS = FP4MOE_WGSNS;
#ifndef FP4MOE_DET
#define FP4MOE_DET 1  // fixed fp32 add order for units split over 3+ CTAs (0 = arrival order)
#endif
constexpr int WGS_NX = FP4MOE_WGSNX;
constexpr int WGS_NT = FT_T / 8;
#ifndef FP4MOE_SC6
#define FP4MOE_SC6 0  // WGS pieces carry 6-bit scales (768 B instead of 1024 B); packed only if every scale byte is in 0x40..0x7F
#endif
constexpr int WGS_PIECE = FP4MOE_SC6 ? 8960 : 9216;
constexpr int WGS_NWG = 4;
constexpr int WGS_H = WGS_NWG == 2 ? 1 : 0;
constexpr int WGS_UNIT = WGS_NWG * WGS_PIECE;
constexpr int WGS_STAGE_BYTES = 4 * WGS_PIECE;
constexpr int WGS_R16 = 4 * WGS_NWG;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = WGS_NS, BX_F = 2 * WGS_NS, BX_E = BX_F + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = WGS_H ? 288 : 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * WGS_NWG * WGS_FIXW + 2 * WGS_SLOTS * WGS_NWG + FP4MOE_DONEJ * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * WGS_NWG * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * WGS_NWG * WGS_FIXW) + pb * WGS_SLOTS * WGS_NWG;
}
#define FP4MOE_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#define FP4MOE_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {FP4MOE_WGSA};
constexpr int WGS_CB[8] = {FP4MOE_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  if (cnt > 64) return (int)(((pb ? WGS_PB : WGS_PA) >> 56) & 255ull) * 13 / 8;  // wide job ~1.6x a 64-token job
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
#define SPIN_GUARD(cond) do { while (cond) __nanosleep(32); } while (0)
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]),
"=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]),
"+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
"=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
"+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
"=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
"+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 64) : "memory");
  asm volatile("bar.sync 8, 64;\n" ::: "memory");
  if ((TIDX & 31) != 0) return;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int ws = 0, n = 0;
  uint32_t wph = 0;
  unsigned long long wring_wait = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = (pb ? 4 : 5) + WGS_H;
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) {
        unsigned long long tr0 = 0;
        wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      }
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << (ubl - WGS_H)) + (ub >> WGS_H)) * 16 + st)) * (size_t)WGS_STAGE_BYTES
                                 + (size_t)(ub & WGS_H) * WGS_UNIT;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_UNIT) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * WGS_UNIT)), "l"(src), "r"(WGS_UNIT), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 64) : "memory");
  if ((TIDX & 31) == 0) { wgs_ranges(p, S); }
  __syncwarp();
  __threadfence_block();
  asm volatile("bar.arrive 8, 64;\n" ::: "memory");
  asm volatile("bar.sync 9, %0;\n" ::"n"(NT + 32) : "memory");
  if ((TIDX & 31) == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if ((TIDX & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * WGS_UNIT;
  int xs = 0, n = 0;
  uint32_t xph = 0;
  unsigned long long xwaitA = 0, xwaitB = 0, xstallB = 0, xring_wait = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = (pb ? 4 : 5) + WGS_H;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8, ntt = 1;
    uint32_t rmask = 0;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) {
        unsigned long long tr0 = 0;
        wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      }
      unsigned long long tw0 = 0;
      if (j != curj) {
        curj = j;
        ntt = (S.jC[j] + 7) >> 3;
        npad = ntt << 3;
        rmask = 0;
        jb = xsrc + (size_t)S.jrow[j] * HD;
      }
      if (!pb && !(rmask & (1u << st))) {
        SPIN_GUARD(ld_acquire(p.xready + j * 16 + st) < ntt);
        rmask |= (1u << st);
      }
      if (pb && !(rmask & (1u << st))) {
        SPIN_GUARD(ld_acquire(p.doneAs + j * 16 + st) < 8);
        rmask |= (1u << st);
      }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
  if (0 && p.dbg) {
    unsigned long long* d = p.dbg + (size_t)gridDim.x * 8 + (size_t)blockIdx.x * 4;
    d[0] = xwaitA; d[1] = xwaitB; d[2] = xstallB; d[3] = xring_wait;
  }
}
struct WgsCur { int n; };
__device__ __forceinline__ uint4 wgs_load_xchunk(const __nv_bfloat16* x_row, int st, int G) {
  const uint32_t* w = reinterpret_cast<const uint32_t*>(x_row) + st * 128;
  const int bG = ((G & 6) << 2) | ((G >> 3) << 1) | (G & 1);
  return make_uint4(__ldca(w + bG), __ldca(w + bG + 32), __ldca(w + bG + 64), __ldca(w + bG + 96));
}
__device__ void wgs_gather_st4k(const Params& p, Smem& S, unsigned char* stg) {
  static_assert(NT == 512, "wgs_gather_st4k: two 256-thread half-CTAs");
  static_assert(2 * 8 * 33 * sizeof(uint4) <= WGS_NX * WGS_XS, "transpose buffer fits in xring");
  const int tid = TIDX, nj = S.njF + S.njS;
  const int ntiles = S.jrow[nj] >> 3;
  const int nblk = ntiles * 16;
  const int half = tid >> 8, htid = tid & 255;
  const int hw = htid >> 5, lane = htid & 31;
  uint4* sm_tile = reinterpret_cast<uint4*>(stg) + half * (8 * 33);
  for (int b0 = (int)blockIdx.x * 2; b0 < nblk; b0 += (int)gridDim.x * 2) {
    const int blk = b0 + half;
    int j = 0, ntt = 1, nt = 0, st = 0;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (blk < nblk) {
      st = blk / ntiles;
      const int tl = blk - st * ntiles;
      const int r0 = tl << 3;
      while (S.jrow[j + 1] <= r0) ++j;
      const int cnt = S.jC[j];
      ntt = (cnt + 7) >> 3;
      nt = (r0 - S.jrow[j]) >> 3;
      const int r = nt * 8 + hw;
      if (r < cnt) {
        const int tok = ENT(p, S.jS[j] + r) >> 3;
        val = wgs_load_xchunk(p.x + (size_t)tok * HD, st, lane);
      }
    }
    sm_tile[hw * 33 + lane] = val;
    CTA_SYNC();
    if (blk < nblk) {
      const int kb = htid >> 3, i = htid & 7;
      const uint4 out_v = sm_tile[i * 33 + kb];
      uint4* dst_blk = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + (st * ntt + nt) * 256;
      dst_blk[htid] = out_v;
    }
    CTA_SYNC();
    if (htid == 0 && blk < nblk) {
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + j * 16 + st), "r"(1) : "memory");
    }
  }
}
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = TIDX & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gsct = gsc * RS_T(ENT(p, jst + tk) >> 3);
        const float gt = d4[h] * gsct, up = d4[2 + h] * gsct;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
      }
    }
  }
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1);
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = TIDX, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = (PB ? 4 : 5) + WGS_H;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> (1 + WGS_H))), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * WGS_NWG + wg;
  constexpr bool DF = (2 >> (PB ? 1 : 0)) & 1;
  if constexpr (DF) {
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) {
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    SPIN_GUARD(ld_acquire(fc) < 16);
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  pd.kind = 0;
  } else {
  if (wt == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
    S.wglast[wg] = old + pd.nst == 16;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  const bool last = S.wglast[wg];
  pd.kind = 0;
  if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * WGS_NWG + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * WGS_R16 + wg * 4 + wp;
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> (1 + WGS_H))), "r"(1) : "memory");
  }
}
template <bool PB>
__device__ __forceinline__ bool wgs_is_fin(const Smem& S, int u, int s0, int s1) {
  (void)S; (void)u;
  return PB ? s0 == 0 : s1 == 16;
}
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd, WgsCur& wc, WgsCur& xc) {
  const int tid = TIDX, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  (void)wc; (void)xc;
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = (PB ? 4 : 5) + WGS_H;
  const uint32_t k16c = 16u + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * WGS_UNIT);
  float d[WGS_NT][4];
  constexpr int GS = (NTT <= 0) ? 4 : (NTT > 8 ? 1 : 2);
  constexpr int NB = 1 + 1;
  uint32_t af[NB][GS][4];
  int prev = -1;
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * WGS_UNIT;
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    (void)g;
#if FP4MOE_SC6
    // 8 scale bytes of this lane, each stored as v = byte - 0x40 (6 bits): plane W (uint32 per thread) | plane H (uint16 per thread)
    uint2 sc8;
    {
      const uint32_t w6 = *reinterpret_cast<const uint32_t*>(pc + 8192 + (wp * 32 + lane) * 4);
      const uint32_t h6 = *reinterpret_cast<const uint16_t*>(pc + 8192 + 512 + (wp * 32 + lane) * 2);
      const uint32_t v5 = ((w6 >> 30) & 3u) | ((h6 & 15u) << 2);
      sc8.x = ((w6 & 63u) | (((w6 >> 6) & 63u) << 8) | (((w6 >> 12) & 63u) << 16) | (((w6 >> 18) & 63u) << 24)) | 0x40404040u;
      sc8.y = (((w6 >> 24) & 63u) | (v5 << 8) | (((h6 >> 4) & 63u) << 16) | (((h6 >> 10) & 63u) << 24)) | 0x40404040u;
    }
#else
    const uint2 sc8 = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#endif
    const uint32_t sgp0 = __byte_perm(sc8.x, 0u, 0x4040u | 0u | (1u << 8)) * k16c + 0x5C005C00u;
    const uint32_t sgp1 = __byte_perm(sc8.x, 0u, 0x4040u | 2u | (3u << 8)) * k16c + 0x5C005C00u;
    const uint32_t sgp2 = __byte_perm(sc8.y, 0u, 0x4040u | 0u | (1u << 8)) * k16c + 0x5C005C00u;
    const uint32_t sgp3 = __byte_perm(sc8.y, 0u, 0x4040u | 2u | (3u << 8)) * k16c + 0x5C005C00u;
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sgp = js == 0 ? sgp0 : js == 1 ? sgp1 : js == 2 ? sgp2 : sgp3;
          af[ci % NB][jj][0] = bmul2l(r0, sgp); af[ci % NB][jj][1] = bmul2h(r1, sgp);
          af[ci % NB][jj][2] = bmul2l(r2, sgp); af[ci % NB][jj][3] = bmul2h(r3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci % NB][jj][0], af[ci % NB][jj][1], af[ci % NB][jj][2], af[ci % NB][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 1 - 1) {
          if (prev >= 0) {
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        if (FIRST && ci == 3 && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (0 & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
  if (slot >= 0) {
    if (FP4MOE_DET && s0 && s1 < 16) {  // fp32 adds of a 3+ part unit in a fixed order (2 parts are exact either way)
      int b0, b1;
      wgs_range(S, S.njF + S.njS, PB, wgs_cta_of(S, PB, (u << 4) + 15, gridDim.x), gridDim.x, b0, b1);
      if (wt == 0) SPIN_GUARD(ld_acquire(wgs_cnt(p, PB) + slot * WGS_NWG + wg) < s0 + ((u + 1) << 4) - b0);
      asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    }
    float* fb = wgs_fix(p, PB) + (size_t)(slot * WGS_NWG + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = WgsPend{(((2 >> (PB ? 1 : 0)) & 1) && wgs_is_fin<PB>(S, u, s0, s1)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * WGS_R16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq, int& k,
                                          WgsCur& wc, WgsCur& xc) {
  constexpr int UBL = (PB ? 4 : 5) + WGS_H;
  WgsPend pd{0, 0, 0, 0};
  (void)k;
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << (9 + WGS_H);
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << (8 + WGS_H);
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 + WGS_H - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  if (nj == 0) { g0 = g1 = 0; return; }
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 + WGS_H - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
__device__ __forceinline__ void wgs_jrow(Smem& S) {
  const int tid = TIDX;
  const int nj = S.njF + S.njS;
  int carry = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + tid;
    const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
    int incl = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
    if (j < nj) S.jrow[j] = carry + incl - v;
    carry += __shfl_sync(0xffffffffu, incl, 31);
  }
  if (tid == 0) S.jrow[nj] = carry;
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 + WGS_H - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 + WGS_H - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = TIDX;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < (1 ? 0 : 256); i += NT) {
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
    S.preissued = 0;
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
  route(p, S);
    if (tid < 32) wgs_jrow(S);
  CTA_SYNC();
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 64) : "memory");
  {
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
  wgs_gather_st4k(p, S, reinterpret_cast<unsigned char*>(xbuf) + WGS_NS * WGS_UNIT);
  asm volatile("bar.sync 9, %0;\n" ::"n"(NT + 32) : "memory");
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0, wk = 0;
    WgsCur wc, xc;
    wc.n = xc.n = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq, wk, wc, xc);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq, wk, wc, xc);
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
  }
  {
    static_assert(HD % (NT * 8) == 0, "whole float4 pairs per thread");
    constexpr int F4 = HD / (NT * 4);
    (void)F4;
    float* red = reinterpret_cast<float*>(xbuf);
    static_assert(1024 + 8 * HD * sizeof(float) <= WGS_NS * WGS_UNIT + WGS_NX * WGS_XS, "ycache fits in freed ring smem");
    float4* ycache = reinterpret_cast<float4*>(reinterpret_cast<unsigned char*>(xbuf) + 1024);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = POS(p, tk * 8 + sl);
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ycache[sl * 1024 + tid] = a;
          ycache[sl * 1024 + NT + tid] = b;
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = TOPKW(tk * 8 + sl) * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4 a = ycache[sl * 1024 + tid], b = ycache[sl * 1024 + NT + tid];
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();
    }
  }
}
__host__ __device__ constexpr size_t smem_total_bytes() {
  const size_t base = ((sizeof(Smem) + 127) / 128) * 128;
  return base + (size_t)WGS_NS * WGS_UNIT + (size_t)WGS_NX * WGS_XS;
}
__device__ __constant__ size_t d_smem_total_bytes = smem_total_bytes();
// Every build: Smem + weight ring + x ring must fit the 227 KB opt-in limit. BIGMMAX 2048 uses exactly 232448 B, so any new Smem
// field (or a larger MMAX) fails here at compile time instead of at launch.
static_assert(smem_total_bytes() <= 232448, "smem: Smem + weight ring + x ring must fit 227 KB (232448 B)");
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t moe_smem_bytes() {
  return w4a16::smem_total_bytes();
}
static void moe_run_impl(std::vector<torch::Tensor>& w, std::vector<torch::Tensor>& scratch, torch::Tensor x,
                         const int* ids_ptr, const float* tw_ptr, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid,
                         const float* logits, const float* rbias, const int* lsp, int* gid_out, const float* rsp) {
  w4a16::Params p;
  p.logits = logits; p.rbias = rbias; p.lsp = lsp; p.gid_out = gid_out; p.rsp = rsp;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  TORCH_CHECK(w.size() > 13, "FP4MOE_WGS needs the WGS weight copies (w[12], w[13])");
  p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr();
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)w4a16::EMAX + (size_t)w4a16::EMAX * w4a16::HD + w4a16::WGS_FIXF,
              "FP4MOE_WGS needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = ids_ptr; p.topk_w = tw_ptr;
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
  TORCH_CHECK(((uintptr_t)ids_ptr & 15) == 0, "topk_ids must be 16 B aligned and contiguous");
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 512 + FP4MOE_XRI + w4a16::EMAX, "scratch[0] needs the flag ints + second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 512 + FP4MOE_XRI);
  p.ybuf = p.ss + w4a16::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)w4a16::EMAX + 2 * (size_t)w4a16::WGS_XROWS) * w4a16::HD,
              "FP4MOE_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)w4a16::EMAX * w4a16::HD;
  p.xB = p.xA + (size_t)w4a16::WGS_XROWS * w4a16::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)w4a16::EMAX * w4a16::HD + (size_t)2 * w4a16::WGS_SLOTS * 4 * w4a16::WGS_FIXW) + 2 * w4a16::WGS_SLOTS * 4;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.rt = nullptr;
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
  static bool attr = false;
  static long long resident = 0;  // CTAs that fit at once: the grid barrier and doneA spins need every CTA resident
  size_t sm = moe_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(w4a16::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(w4a16::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess, "smem attribute ", (int)sm, ": ", cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
    int dev = 0, nsm = 0, occ0 = 0, occ1 = 0;
    cudaError_t eo = cudaGetDevice(&dev);
    if (eo == cudaSuccess) eo = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    if (eo == cudaSuccess) eo = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ0, w4a16::moe_fused<false>, w4a16::NTL, sm);
    if (eo == cudaSuccess) eo = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, w4a16::moe_fused<true>, w4a16::NTL, sm);
    TORCH_CHECK(eo == cudaSuccess, "occupancy query: ", cudaGetErrorString(eo));
    resident = (long long)nsm * (long long)(occ0 < occ1 ? occ0 : occ1);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
      size_t dev_sm = 0;
      cudaError_t es = cudaMemcpyFromSymbol(&dev_sm, w4a16::d_smem_total_bytes, sizeof(size_t));
      TORCH_CHECK(es == cudaSuccess && dev_sm == sm, "host/device smem mismatch: host=", sm, " device=", dev_sm);
    }
    attr = true;
  }
  TORCH_CHECK((long long)grid * w4a16::WGS_GRIDX <= resident, "moe_fused grid ", (long long)grid * w4a16::WGS_GRIDX,
              " CTAs > ", resident, " co-resident: the grid barrier would hang");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  {
    // PDL: griddepcontrol.wait is the kernel's first statement
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(grid * w4a16::WGS_GRIDX));
    cfg.blockDim = dim3(w4a16::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= 64) cudaLaunchKernelEx(&cfg, w4a16::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, w4a16::moe_fused<false>, p);
  }
}
void moe_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  TORCH_CHECK(ids.is_contiguous() && tw.is_contiguous(), "topk_ids / topk_weights must be contiguous");
  moe_run_impl(w, scratch, x, (const int*)ids.data_ptr(), (const float*)tw.data_ptr(), out, lo, nloc, grid,
               nullptr, nullptr, nullptr, nullptr, nullptr);
}
'''

CPP_SRC = r"""
#include <torch/extension.h>
void moe_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
"""

MMAX = 384


EMAX = MMAX * 8


def _scales_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


_EXTS = {}


def _ext(defines=()):
    """The extension for one set of -D flags (the macros the CUDA source reads)."""
    defines = tuple(defines)
    if defines not in _EXTS:
        import hashlib
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        tag = hashlib.sha1((CUDA_SRC + "\0" + CPP_SRC + "\0" + "_".join(defines)).encode()).hexdigest()[:16]
        _EXTS[defines] = load_inline(
            name=f"muse_spark_w4a16_moe_{tag}_sm{arch}",
            cpp_sources=CPP_SRC.replace('"""', ''),
            cuda_sources=CUDA_SRC,
            functions=["moe_run"],
            extra_cuda_cflags=[
                "-O3",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "-lineinfo",
                *defines,
            ],
            verbose=False,
        )
    return _EXTS[defines]


_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


def _stored_pos():
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[R]
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _build_kperm3_tables():
    pi = []
    for p in range(256):
        s, c = p >> 4, p & 15
        lg, j = s >> 2, s & 3
        t = (c >> 1) & 3
        i = (c & 1) | ((c >> 3) << 1)
        pi.append(16 * (4 * t + j) + 4 * lg + i)
    assert sorted(pi) == list(range(256)), "KPERM3 pi must be a bijection on 0..255"
    inv_pi = [0] * 256
    for p, k in enumerate(pi):
        inv_pi[k] = p
    b_g = [((G & 6) << 2) | ((G >> 3) << 1) | (G & 1) for G in range(32)]
    assert sorted(b_g) == list(range(32)), "KPERM3 B(G) must be a bijection on 0..31"
    for G in range(32):
        for m in range(4):
            for d in range(2):
                assert pi[8 * G + 2 * m + d] == 2 * (32 * m + b_g[G]) + d
    return pi, inv_pi, b_g


_KPERM3_PI, _KPERM3_INV_PI, _KPERM3_BG = _build_kperm3_tables()


def _kperm3_indices(I, dev):
    pi_t = torch.tensor(_KPERM3_PI, dtype=torch.long, device=dev)
    inv_pi_t = torch.tensor(_KPERM3_INV_PI, dtype=torch.long, device=dev)
    k_idx = (torch.arange(16, dtype=torch.long, device=dev)[:, None] * 256 + pi_t[None, :]).reshape(-1)
    inv_k_idx = (torch.arange(16, dtype=torch.long, device=dev)[:, None] * 256 + inv_pi_t[None, :]).reshape(-1)
    assert int(torch.unique(k_idx).numel()) == 4096
    rb = torch.arange(I // 8, dtype=torch.long, device=dev)
    g = torch.arange(8, dtype=torch.long, device=dev)
    pc = 8 * rb[:, None] + g[None, :]
    c_log = ((pc >> 8) << 8) + pi_t[pc & 255]
    assert int(torch.unique(c_log).numel()) == I
    rows_a = torch.stack((c_log, I + c_log), 1).reshape(-1)
    assert int(torch.unique(rows_a).numel()) == 2 * I
    return k_idx, inv_k_idx, rows_a


def _pack_codes_nat(codes, rows, k_idx=None):
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
    if k_idx is not None:
        nib = nib.index_select(1, k_idx)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _sc6_ok(*sfs):
    """SC6 is lossless only if every scale byte is in 0x40..0x7F (real checkpoint, layers 1/15/30/45/60: 100%, <= 58 distinct)."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True


def _sc6_planes(s):
    """s: uint8 [nub, 16, 4, 1024] (8 bytes per (wp, lane)) -> uint8 [nub, 16, 4, 768]: plane W (4 B per thread) then plane H (2 B)."""
    v = s.reshape(*s.shape[:3], 128, 8).to(torch.int64) - 0x40
    bits = (v << (6 * torch.arange(8, device=s.device))).sum(-1)
    sh = lambda x, n: torch.stack([(x >> (8 * i)) & 255 for i in range(n)], -1).to(torch.uint8).flatten(-2)
    return torch.cat([sh(bits & 0xFFFFFFFF, 4), sh(bits >> 32, 2)], dim=-1)


def _wgs_copy(codes, sf, rows, kperm3=False, k_idx=None, sc6=False):
    wn = _pack_codes_nat(codes, rows, k_idx=k_idx if kperm3 else None)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4).permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows).view(nub, 4, 4, 2, 8, 16, 4, 4)
    if kperm3:
        # [nub(0), S(5), q(1), wp(2), g(4)
        s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    else:
        s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)
    if sc6:
        s = _sc6_planes(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _cat_into(make, n):
    """torch.cat([make(i) for i in range(n)]), same bytes, without stranding memory. Built at load, each layer's
    bank used to land inside a segment the caching allocator kept from a freed temporary or from the previous layer's
    freed raw weights (the 280 MiB w2 bank inside the 512 MiB raw w13 block), and the rest of that segment could never be
    returned: ~0.23 GiB per layer, ~14 GiB per GPU over 62 layers, taken from the KV pool that is sized after load.
    So the output gets its own exact-size segment (empty_cache first) and each piece is copied in and freed at once."""
    first = make(0)
    m = first.shape[0]
    torch.cuda.empty_cache()
    out = torch.empty((n * m,) + tuple(first.shape[1:]), dtype=first.dtype, device=first.device)
    out[:m].copy_(first)
    del first
    for i in range(1, n):
        out[i * m:(i + 1) * m].copy_(make(i))
    return out


def _build_wgs_copies(weights, lo, cnt, rowsA, rowsB, kperm3=False, k_idx=None, sc6=False):
    w12 = _cat_into(lambda i: _wgs_copy(weights["w13"][lo + i], weights["w13_sf"][lo + i], rowsA, kperm3=kperm3, k_idx=k_idx, sc6=sc6), cnt)
    w13 = _cat_into(lambda i: _wgs_copy(weights["w2"][lo + i], weights["w2_sf"][lo + i], rowsB, kperm3=kperm3, k_idx=k_idx, sc6=sc6), cnt)
    return w12, w13


JMAX = 32 + EMAX // 64 + 8


WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16


WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)


def _make_scratch(dev):
    xrows, fixf = WGS_XROWS, WGS_FIXF
    return [
        torch.zeros(8 + 4608 + EMAX, dtype=torch.int32, device=dev),  # ctr[8] + doneA[512] +
        torch.zeros(EMAX + EMAX * 4096 + fixf, dtype=torch.float32, device=dev),
        torch.zeros((EMAX + 2 * xrows) * 4096, dtype=torch.bfloat16, device=dev),
    ]


def _reset_scratch_flags(state):
    scr = state["scratch"]
    scr[0].zero_()
    scr[1][:EMAX].zero_()
    tail0 = EMAX + EMAX * 4096
    if scr[1].numel() > tail0:
        scr[1][tail0:].zero_()


_E2M1_LUT = None


def _dequant_nvfp4_fp32(q_u8, sf_e4m3, gs_f32):
    global _E2M1_LUT
    if _E2M1_LUT is None or _E2M1_LUT.device != q_u8.device:
        _E2M1_LUT = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
            device=q_u8.device,
        )
    lo = _E2M1_LUT[(q_u8 & 0xF).long()]
    hi = _E2M1_LUT[(q_u8 >> 4).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(q_u8.shape[0], -1)
    scales = sf_e4m3.float().repeat_interleave(16, dim=-1)
    return vals * scales * gs_f32.float()


def _ref_fp32(data, weights):
    cfg = data["config"]
    x = data["hidden_states"].float()
    out = torch.zeros_like(x)
    ids = data["topk_ids"].long()
    tw = data["topk_weights"].float()
    nw = 1.0 + weights["post_norm_w"].float()
    lo, hi = cfg["local_start"], cfg["local_start"] + cfg["local_count"]
    for e in torch.unique(ids).tolist():
        if not (lo <= e < hi):
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        w13 = _dequant_nvfp4_fp32(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e])
        h = x[tok] @ w13.T
        inter = torch.nn.functional.silu(h[:, :4096]) * h[:, 4096:]
        w2 = _dequant_nvfp4_fp32(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e])
        y = (inter @ w2.T) * nw
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out.index_add_(0, tok, y * tw[tok, slot].unsqueeze(1))
    return out.to(torch.bfloat16)


def _gen_input(bs, seed, dev, skew=False):
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((bs, 4096), generator=gen, device=dev).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=dev)
    z = torch.randn((256,), generator=gen, device=dev)
    u = torch.rand((256,), generator=gen, device=dev).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    if skew:
        # Force hot local experts spanning
        scores[:min(bs, 76), 0] += 10.0
        if bs > 70:
            scores[min(bs, 70):min(bs, 128), 1] += 10.0
        scores[:min(bs, 20), 2] += 10.0
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {
        "hidden_states": x,
        "topk_ids": ids.to(torch.int32),
        "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
        "config": {
            "bs": bs, "d_hidden": 4096, "d_expert": 4096, "n_experts": 256,
            "local_start": 0, "local_count": 32, "top_k": 8, "sharding": "ep8",
        },
    }


def _assert_moe_close(out, ref, tag, bs, skew=False):
    if not bool(torch.isfinite(out).all()):
        raise AssertionError(f"W4A16 MoE non-finite output ({tag}) at bs={bs} (skew={skew})")
    r_f32 = ref.float()
    diff = out.float() - r_f32
    rel = float(diff.norm() / r_f32.norm().clamp(min=1e-12))
    if not (rel < 1.2e-2):
        raise AssertionError(f"W4A16 MoE FP32 self-test failed ({tag}) at bs={bs} (skew={skew}): rel_L2={rel:.4e}")
    rows_diff = diff.reshape(-1, r_f32.shape[-1]).norm(dim=-1)
    rows_ref = r_f32.reshape(-1, r_f32.shape[-1]).norm(dim=-1)
    row_floor = (0.1 * rows_ref.mean()).clamp(min=1e-12)
    worst_row = float((rows_diff / torch.maximum(rows_ref, row_floor)).max())
    if not (worst_row < 6.0e-2):
        raise AssertionError(
            f"W4A16 MoE FP32 row self-test failed ({tag}) at bs={bs} (skew={skew}): worst_row={worst_row:.4e}"
        )
    return rel, worst_row


# ---- SGLang integration ----
_RAWIDS = True
# Raw router ids save two
_RAWIDS_MAXM = 256
_BROKEN = None  # first install failure
_SCR = {}
_TESTED = False
_NATIVE = ("gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale")  # Muse's raw names
_COUNT = [0, 0, 0.0]  # layers on our bank
_D_HIDDEN, _D_EXPERT, _N_LOCAL, _N_GLOBAL, _TOP_K = 4096, 4096, 32, 256, 8
# Self-test sizes
_ST_M = (8, 1, 256, 753, 2000)
# M > MMAX runs
_BIG_MMAX = 1536
_BIG_DEFS = (f"-DFP4MOE_MMAX={_BIG_MMAX}", "-DFP4MOE_WGSNS=2", "-DFP4MOE_WGSNX=2", "-DFP4MOE_DONEJ=512")

def _hopper():
    """The kernels need wgmma and Hopper's shared memory: every other GPU stays on stock."""
    return torch.cuda.is_available() and tuple(torch.cuda.get_device_capability()) == (9, 0)


def _say(msg):
    logger.info(msg)


def _scratch(dev):
    key = str(dev)
    if key not in _SCR:
        _SCR[key] = _make_scratch(dev)
    return _SCR[key]


def _big_scratch(dev):
    """Its own buffers: done flags from one build must never meet the other's offsets."""
    key = str(dev) + "/big"
    if key not in _SCR:
        e = _BIG_MMAX * 8
        fixf = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 512 * 16
        xrows = e + 8 * (32 + e // 32 + 8)
        _SCR[key] = [
            torch.zeros(8 + 512 + 4096 + e, dtype=torch.int32, device=dev),
            torch.zeros(e + e * 4096 + fixf, dtype=torch.float32, device=dev),
            torch.zeros((e + 2 * xrows) * 4096, dtype=torch.bfloat16, device=dev),
        ]
    return _SCR[key]


def _norm_weight(layer):
    """post_norm_w as the kernel wants it (it forms 1 + w), or a reason it can't represent this norm."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    norm = getattr(layer, "post_expert_norm", None)
    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale):
        return None, f"norm form {type(norm).__name__}"
    if abs(float(norm.eps) - 1e-8) > 1e-12:
        return None, f"norm eps {norm.eps}"  # the kernel has 1e-8
    eff = norm._get_effective_weight()
    if eff is None:
        return torch.zeros(_D_HIDDEN, dtype=torch.bfloat16), None
    return (eff.detach().float() - 1.0).to(torch.bfloat16), None


def _reason(layer):
    if not _hopper():
        return "needs Hopper"
    if not hasattr(layer, "_forward_marlin"):
        return "not a Muse experts layer"
    if not layer.moe_runner_config.is_gated or layer.top_k != _TOP_K:
        return "not gated top-8"
    if layer.global_num_experts != _N_GLOBAL or layer.num_local_experts != _N_LOCAL:
        return f"experts {layer.global_num_experts}/{layer.num_local_experts}"
    if layer.params_dtype != torch.bfloat16:
        return f"params {layer.params_dtype}"
    if getattr(layer, "w13_bias", None) is not None or getattr(layer, "w2_bias", None) is not None:
        return "bias"
    want = ((32, 8192, 2048), (32, 8192, 256), (32, 4096, 2048), (32, 4096, 256))
    got = tuple(tuple(t.shape) for t in (layer.w13_weight, layer.w13_weight_scale, layer.w2_weight, layer.w2_weight_scale))
    if got != want:
        return f"shapes {got}"
    if layer.w13_weight_scale_2.shape != (32,) or layer.w2_weight_scale_2.shape != (32,):
        return f"global scale {tuple(layer.w13_weight_scale_2.shape)}"
    return None


def _weights(layer, dev):
    sf = lambda t: t.data.to(dev).contiguous().view(torch.uint8).view(torch.float8_e4m3fn)
    return {
        "w13": layer.w13_weight.data.to(dev).contiguous().view(torch.uint8),
        "w13_sf": sf(layer.w13_weight_scale),
        "w13_gs": layer.w13_weight_scale_2.data.to(dev).float().contiguous(),
        "w2": layer.w2_weight.data.to(dev).contiguous().view(torch.uint8),
        "w2_sf": sf(layer.w2_weight_scale),
        "w2_gs": layer.w2_weight_scale_2.data.to(dev).float().contiguous(),
    }


def _bank(weights, normw, dev, sc6=False):
    lut = (
        torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float() * 2.0**64
    ).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32).contiguous()
    d = torch.empty(16, dtype=torch.uint8, device=dev)
    I, cnt = _D_EXPERT, _N_LOCAL
    rowsB = torch.arange(_D_HIDDEN, device=dev)
    # the kernels read only w[2,5,6,7,12,13]
    k_idx, _, rowsA = _kperm3_indices(I, dev)
    w12, w13 = _build_wgs_copies(weights, 0, cnt, rowsA, rowsB, kperm3=True, k_idx=k_idx, sc6=sc6)
    return [d, d, weights["w13_gs"], d, d, weights["w2_gs"], lut, normw, d, d, d, d, w12, w13]


def _prefill_install(st, weights, normw, dev):
    """Large-batch prefill path (moe_prefill); FP32-reference self-test once per process; any failure turns it off, the W4A16 MoE stays."""
    try:
        k_idx, _, rowsA = _kperm3_indices(_D_EXPERT, dev)
        moe_prefill.setup(st, dev, k_idx, rowsA)
        if not moe_prefill.TESTED:
            d = _gen_input(moe_prefill.MIN_T, 9300, dev)
            out = moe_prefill.run(st, d["hidden_states"], d["topk_ids"].contiguous(), d["topk_weights"].contiguous())
            rel, worst = _assert_moe_close(out, _ref_fp32(d, dict(weights, post_norm_w=normw)), "moe_prefill", moe_prefill.MIN_T)
            _say(f"prefill path self-test M={moe_prefill.MIN_T} rel={rel:.2e} worst_row={worst:.2e}")
            moe_prefill.TESTED = True
    except Exception as ex:  # noqa: BLE001
        st["prefill"] = None
        moe_prefill.off()
        _say(f"prefill path off: {ex!r}")


def _run(st, x, ids, tw, lo=0):
    """ids: rotated so this rank's experts are 0..31 (lo 0), or raw global ids with lo = the
    rank's first expert: route() keeps id - lo in [0, nloc) and drops the rest, the same local ids either way."""
    M = x.shape[0]
    if lo == 0 and M >= moe_prefill.MIN_T and moe_prefill.ON and st.get("prefill") is not None:  # raw ids
        return moe_prefill.run(st, x, ids, tw)
    out = torch.empty((M, _D_HIDDEN), dtype=torch.bfloat16, device=x.device)
    big = M > MMAX and st["big_defs"] is not None
    ext = _ext(st["big_defs"] if big else st["defs"])
    scratch, step = (st["big_scratch"], _BIG_MMAX) if big else (st["scratch"], MMAX)
    for m0 in range(0, M, step):
        m1 = min(M, m0 + step)
        ext.moe_run(st["w"], scratch, x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1], lo, _N_LOCAL, st["grid"])
    return out


def _rawids_check(st):
    """RAWIDS fails closed: raw global ids + lo must give bit-identical output to the rotated ids, else rotate."""
    global _RAWIDS, _RAWIDS_MAXM
    if not _RAWIDS:
        return
    last_m = 0
    for M in (8, 64, 256):
        d = _gen_input(M, 9300 + M, st["w"][7].device)
        loc = d["topk_ids"].to(torch.int32).contiguous()
        raw = ((loc + st["lo"]) & (_N_GLOBAL - 1)).contiguous()  # the router's global ids
        tw = d["topk_weights"].to(torch.float32).contiguous()
        if raw.data_ptr() & 15 or not torch.equal(_run(st, d["hidden_states"], loc, tw), _run(st, d["hidden_states"], raw, tw, st["lo"])):
            if last_m > 0:
                _RAWIDS_MAXM = min(_RAWIDS_MAXM, last_m)
            else:
                _RAWIDS = False
            _say(f"rawids: M={M} raw ids differ from rotated, cap={_RAWIDS_MAXM if _RAWIDS else 0}")
            return
        last_m = M
    _say("rawids: bit-identical at M=8/64/256, on")


def _selftest(st, weights, normw):
    """FP32 reference on this layer's real weights, once per process, before Marlin's copy is given up."""
    dev = normw.device
    refw = dict(weights, post_norm_w=normw)
    for M in _ST_M:
        d = _gen_input(M, 9100 + M, dev)
        out = _run(st, d["hidden_states"], d["topk_ids"].contiguous(), d["topk_weights"].contiguous())
        rel, worst = _assert_moe_close(out, _ref_fp32(d, refw), "w4a16_moe", M)
        _say(f"selftest M={M} rel={rel:.2e} worst_row={worst:.2e}")
    _rawids_check(st)
    _reset_scratch_flags({"scratch": st["scratch"]})
    if st["big_scratch"] is not None:
        s0, s1, _ = st["big_scratch"]
        s0.zero_()
        tail = _BIG_MMAX * 8 * 4097
        s1[:_BIG_MMAX * 8].zero_()
        s1[tail:].zero_()


def _install(layer):
    global _TESTED
    import time

    t0 = time.perf_counter()
    why = _reason(layer)
    if why:
        return why
    drop = envs.SGLANG_MUSE_SPARK_W4A16_MOE_DROP_NATIVE.get()
    if drop:  # the previous layer's raw
        torch.cuda.empty_cache()
    normw, why = _norm_weight(layer)
    if why:
        return why
    dev = torch.device("cuda", torch.cuda.current_device())
    weights = _weights(layer, dev)
    if not _scales_prmt_exact(weights["w13_sf"], weights["w2_sf"]):
        return "scales outside the PRMT range (0x08..0x7E)"
    normw = normw.to(dev).contiguous()
    sc6 = _sc6_ok(weights["w13_sf"], weights["w2_sf"])
    st = {
        "defs": ("-DFP4MOE_SC6=1",) if sc6 else (),
        "w": _bank(weights, normw, dev, sc6),
        "scratch": _scratch(dev),
        "big_defs": None,
        "big_scratch": None,
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
        "lo": int(layer.local_expert_offset),
        "sc6": sc6,
    }
    st["big_defs"] = tuple(st["defs"]) + _BIG_DEFS
    st["big_scratch"] = _big_scratch(dev)
    if sc6 and moe_prefill.ON:
        _prefill_install(st, weights, normw, dev)
    if not _TESTED:
        _selftest(st, weights, normw)
        _TESTED = True
    del weights
    layer._w4a16_moe = st
    empty = lambda t: torch.nn.Parameter(t.data.new_empty(0), requires_grad=False)
    layer.w13_weight, layer.w13_weight_scale = empty(layer.w13_weight), empty(layer.w13_weight_scale)
    layer.w2_weight, layer.w2_weight_scale = empty(layer.w2_weight), empty(layer.w2_weight_scale)
    if drop:
        # Muse's _process_weights_for_marlin keeps the raw
        for name in _NATIVE:
            if torch.is_tensor(getattr(layer, name, None)):
                setattr(layer, name, empty(getattr(layer, name)))
    torch.cuda.empty_cache()  # the raw weights' segments
    _COUNT[2] += time.perf_counter() - t0
    return None


def install(layer):
    """Replace Marlin's copy with ours at load. False = stay on stock Marlin for this layer (nothing changed)."""
    global _BROKEN
    if not envs.SGLANG_MUSE_SPARK_W4A16_MOE.get() or _BROKEN:
        return False
    try:
        why = _install(layer)
    except Exception as ex:  # a failed build
        _BROKEN = why = repr(ex)
        layer._w4a16_moe = None
    if why:
        _COUNT[1] += 1
        _say(f"layer stays on Marlin: {why}")
        return False
    _COUNT[0] += 1
    if _COUNT[0] % 20 == 1:
        _say(f"layers on the W4A16 bank: {_COUNT[0]}, on Marlin: {_COUNT[1]}, {_COUNT[2]:.1f} s")
    return True


def forward(layer, x, topk_scores, topk_ids):
    """hidden_states after the pre-expert norm -> BF16 [T, 4096]: experts, post-expert norm and top-k sum."""
    st = layer._w4a16_moe
    x = x.contiguous()
    if x.shape[0] == 0:
        return x.new_zeros((0, _D_HIDDEN))
    if not st.get("norm_bound"):  # bound at the first
        st["w"][7] = _norm_weight(layer)[0].to(x.device).contiguous()
        st["norm_bound"] = True
    tw = topk_scores.to(torch.float32).contiguous()
    if moe_steal.eligible(st, x.shape[0]):  # idle ranks compute
        return moe_steal.run(st, x, topk_ids.to(torch.int32).contiguous(), tw)
    # Pass the router's int32 ids
    if _RAWIDS and x.shape[0] <= _RAWIDS_MAXM and topk_ids.dtype == torch.int32 and topk_ids.is_contiguous() and not topk_ids.data_ptr() & 15:
        return _run(st, x, topk_ids, tw, st["lo"])
    ids = ((topk_ids.to(torch.int32) - st["lo"]) & (_N_GLOBAL - 1)).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    return _run(st, x, ids, tw)
