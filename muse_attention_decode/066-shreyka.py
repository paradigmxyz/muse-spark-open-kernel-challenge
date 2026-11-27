# okc: problem=muse_attention_decode
"""One fused kernel per call: QK-norm (+RoPE), FP8 cache write, split-K paged attention over the
flat token space (balanced across CTAs), last-arriver combine, RMSNorm x sigmoid(gate)."""

from typing import TypedDict

import os
import torch
from torch.utils.cpp_extension import load_inline


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


CUDA_SRC = r"""
#define N1_A ((N1_MASK & 1) != 0)
#define N1_B ((N1_MASK & 2) != 0)
#define N1_C ((N1_MASK & 4) != 0)
#define N1_D ((N1_MASK & 8) != 0)

#define N1_SL1MB 2
#define N1_SK8MB 2

#define J5_FT 0
#define L8_SYM 0
#define L8_FLAG 0
#define L8_SL1G 0
#define L8_SL1Q 0
#define SL4_DIRECT 0
#define P2_ABL 0
#define P2_MINB 6
#ifndef P2_D
#define P2_D 0
#endif
#define SL4_DIRECT_FOR(nw) (SL4_DIRECT == 1 || (SL4_DIRECT == 8 && (nw) == 8) || ((P2_D & 1) && (nw) == 4))
#ifndef S4_E
#define S4_E 0
#endif
#ifndef T9_WS
#define T9_WS 0
#endif
#define T9_TS 0
#ifndef T9_PW
#define T9_PW 4
#endif
#ifndef T9_EB
#define T9_EB 0
#endif
#define T9_RT 0
#define T9_CR 104
#define T9_PR (T9_PW >= 16 ? 24 : 32)
#ifndef U6_PI
#define U6_PI 0
#endif
#ifndef U6_TF
#define U6_TF 0
#endif
#define U6_KF 0
#define U6_DI 0
#define U6_NR 0
#define U6_EE 0
#define U6_FT 0
#define T9_PTW 0
#define Q1_WB 16
#define WB1_ST 0
#define WB1_TW 0
#define WB1_ABL 0
#define WB1_NS 32
#ifndef WB1_E
#define WB1_E 0
#endif
#ifndef WB1_OF
#define WB1_OF 0
#endif
#define WB1_LG 0
#define WB1_C 8
#define WB1_SB -46
#ifndef ID4_H1
#define ID4_H1 0
#endif
#ifndef ID4_AD
#define ID4_AD 0
#endif
#ifndef ID4_MK
#define ID4_MK 0
#endif
#define ID4_PA 0
#ifndef ID4_RQ
#define ID4_RQ 0
#endif
#define ID4_PH 0
#define ID4_ON (ID4_H1 || ID4_AD || ID4_MK || ID4_PA || ID4_RQ || ID4_PH)
#define ID5_PS 0
#ifndef ID5_ML
#define ID5_ML 0
#endif
#ifndef ID5_LQ
#define ID5_LQ 0
#endif
#ifndef ID5_OQ
#define ID5_OQ 0
#endif
#define ID5_GA 0
#define ID5_ON (ID5_PS || ID5_ML || ID5_LQ || ID5_OQ || ID5_GA)
#define ID5_SB (16 * (2 * (ID5_PS ? 1 : 0) + (ID5_GA ? 1 : 0)))   // id5: stash bytes per thread (PS 32, GA 16)
#ifndef Q1_O
#define Q1_O 0
#endif
#ifndef CUSCOPE_INIT
#define CUSCOPE_INIT()
#define CUSCOPE_BEGIN(t)
#define CUSCOPE_END(t)
#define CUSCOPE_MARK(t, p)
#define CUSCOPE_TILE(x, y)
#define CUSCOPE_FINISH()
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#ifdef SL3_PARAMS
struct Params {
  const int* seq_lens; const int* page_table; int pts, page, window, HQ;
  const __nv_bfloat16* qkv; const int64_t* cache_loc;
  uint8_t* kc; uint8_t* vc; const float* k_scale; const float* v_scale; const float* inv_freq; __nv_bfloat16* out;
  int HKV, B; float qk_factor, sm_scale;
  float* ws; float* ws2; int* cnt;
  int minch, L_, flat, minch2, amode, spn;
  long long* dbg;
};
#elif defined(N1_PRM) && N1_PRM
struct Params {
  const int* seq_lens; const int* page_table; const __nv_bfloat16* qkv; const int64_t* cache_loc;
  const float* k_scale; const float* v_scale; int HQ, HKV, page, window;
  int pts; float qk_factor, sm_scale; int B; const float* inv_freq; uint8_t* kc; uint8_t* vc; __nv_bfloat16* out;
  float* ws; float* ws2; int* cnt; int minch, L_, flat, minch2, amode, spn;
  long long* dbg; int* tab; int cont; float* wsf;
};
#else
struct Params {
  const __nv_bfloat16* qkv; const int64_t* cache_loc;
  uint8_t* kc; uint8_t* vc; const float* k_scale; const float* v_scale;
  const int* page_table; const int* seq_lens; const float* inv_freq;
  __nv_bfloat16* out; float* ws; float* ws2; int* cnt;
  int B, HQ, HKV, page, window, pts, minch, L_, flat, minch2, amode, spn; float qk_factor, sm_scale;
  long long* dbg;
  int* tab; int cont;
  float* wsf;
};
#endif
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define T6ST(i, v) do { } while (0)
#define T6MS(i, v) do { } while (0)
#define T6X(...)
#ifndef E2_AT
#define E2_AT 0   // fork e2: g2m EA atomic on a per-lane address (no ptxas warp aggregation: no early result wait)
#endif
#ifndef E2_GS
#define E2_GS 0   // fork e2: g2m gate sigmoid before the DONE poll
#endif
#ifndef E2_WS
#define E2_WS 0   // fork e2: g2m fold weights through shared memory, no per-slot break
#endif
#ifndef E2_CK
#define E2_CK 0   // fork e2: g2m sentinel check as an unsigned max tree
#endif
#ifndef T6_DR
#define T6_DR 0
#endif
#ifndef T6_PM
#define T6_PM 0
#endif
#define X2_ST 0
#ifndef X2_CH
#define X2_CH 0
#endif
#ifndef X2_CHB
#define X2_CHB 17
#endif
#ifndef X2_MB
#define X2_MB 10
#endif
#define X2_ER 0
#define X2_CA 0
#ifndef X2_EA
#define X2_EA 0
#endif
#ifndef X2_FC
#define X2_FC 0
#endif
#define X2_DP 0
#define X2MS(i, v) do { } while (0)
#define X2MS2(i, v) do { } while (0)
#define X2X(...)
#if X2_CH || X2_ST || X2_ER || X2_CA || X2_EA || X2_FC || X2_DP
#define X2_LBM , ((X2_CHV) < 32 ? X2_MB : 8)
#else
#define X2_LBM
#endif
#ifndef T6_IL
#define T6_IL 0
#endif
template <int N> __device__ __forceinline__ uint32_t e2_umax(const uint32_t (&a)[N]) {   // fork e2: pairwise max tree
  uint32_t t[N];
#pragma unroll
  for (int i = 0; i < N; ++i) t[i] = a[i];
#pragma unroll
  for (int st = 1; st < N; st <<= 1) {
#pragma unroll
    for (int i = 0; i + st < N; i += 2 * st) t[i] = max(t[i], t[i + st]);
  }
  return t[0];
}
__device__ __forceinline__ void t6_st32(void* a, uint32_t v) { asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void t6_st64(void* a, uint32_t x, uint32_t y) { asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1, %2};" :: "l"(a), "r"(x), "r"(y) : "memory"); }
__device__ __forceinline__ uint32_t t6_ld32(const void* a) { uint32_t v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v; }
__device__ __forceinline__ uint2 t6_ld64(const void* a) { uint2 v; asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory"); return v; }
#if T6_DR & 1
#define T6_STH(a, v) do { const __half2 h_ = (v); t6_st32((a), *(const uint32_t*)&h_); } while (0)
#define T6_STF2(a, v) do { const float2 f_ = (v); t6_st64((a), __float_as_uint(f_.x), __float_as_uint(f_.y)); } while (0)
#define T6_STU2(a, v) do { const uint2 u_ = (v); t6_st64((a), u_.x, u_.y); } while (0)
#define T6_RED(a, v) asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(a), "r"((uint32_t)(v)) : "memory")
#else
#define T6_STH(a, v) (*(a) = (v))
#define T6_STF2(a, v) (*(a) = (v))
#define T6_STU2(a, v) (*(a) = (v))
#define T6_RED(a, v) red_rel_add((a), (v))
#endif
#define B1_ST 0
#define B1_AB 0
#ifndef B1_MK
#define B1_MK 0
#endif
#define B1_NB 0
#define B1_KV 0
#define B1_VL 0
#ifndef VT1_S4
#define VT1_S4 0
#endif
#define VT1_UN 0
#define VT1_SW 0
#ifndef VT1_SG
#define VT1_SG 0
#endif
#ifdef OKC_KDEBUG
#define STAMP(i) do { if (p.dbg && tid == 0 && (!B1_ST || (i) == 0 || (i) == 6 || (i) == 7)) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + (i)] = gtime(); } while (0)
#define DBGX(...) __VA_ARGS__
#else
#define STAMP(i) do { } while (0)
#define DBGX(...)
#endif


#define DEV __device__ __forceinline__
#ifndef C1_ON
#define C1_ON 0
#endif
#ifndef C1_X
#define C1_X 0
#endif
#ifndef OF8_OF
#define OF8_OF 0
#endif
#define OF8_ML 0
#define OF8_EH 0
#define OF8_SH 0
#define OF8_ST 0
#define OF8_LF 0
#ifndef OF8_SW
#define OF8_SW 0
#endif
#define OF8_SE 0
#ifndef OF8_RQ
#define OF8_RQ 0
#endif
#define OF8_SP 0
DEV float of8_rsq(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV void of8_spin(uint32_t bar) { asm volatile("{\n.reg .pred P;\nOF8SP%=:\nmbarrier.test_wait.parity.shared::cta.b64 P, [%0], 0;\n@!P bra OF8SP%=;\n}\n" :: "r"(bar) : "memory"); }
DEV float4 of8_lds4f(uint32_t a) { float4 v; asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory"); return v; }
DEV unsigned long long of8_ck(uint32_t dep) {   // of8: %clock64 read after a setp consuming dep (backward branch: never if-converted)
  unsigned long long c;
  asm volatile("{\n.reg .pred p;\nOF8C%=:\nsetp.eq.u32 p, %1, 0x7fc00001;\n@p bra OF8C%=;\nmov.u64 %0, %%clock64;\n}\n" : "=l"(c) : "r"(dep) : "memory");
  return c;
}
#define PE1T(i, dep) do { } while (0)
#define PE1TC(c, i) do { } while (0)
#define PE1_DECL(cond)
#define PE1_OUT() do { } while (0)
#define PE1_K2EI 0
#ifndef PE1_S8CI
#define PE1_S8CI 0
#endif
#ifndef PE1_S4CI
#define PE1_S4CI 0
#endif
DEV void t8_sc(float ang, float* sn, float* cs) {
  const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
  __sincosf((float)fma(-kq, 6.283185307179586, ad), sn, cs);
}

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void cp16(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
DEV void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV uint32_t pack4(float a, float b, float c, float d) {
  unsigned short lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV unsigned short pack2(float a, float b) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
DEV void mma16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV uint32_t up_lo(uint32_t x) { uint32_t r; unsigned short h = (unsigned short)(x & 0xffff);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h)); return r; }
DEV uint32_t up_hi(uint32_t x) { uint32_t r; unsigned short h = (unsigned short)(x >> 16);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h)); return r; }
DEV uint32_t e8b13(uint32_t x) { return ((x & 0x7F007F00u) >> 1) | (x & 0x80008000u); }
DEV uint32_t e8b02(uint32_t x) { return e8b13(x << 8); }
DEV uint32_t hmul2s(uint32_t a, uint32_t b) { uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t up_lo1(uint32_t x) { uint32_t r; asm("{\n .reg .b16 l_, h_;\n mov.b32 {l_, h_}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l_;\n}\n" : "=r"(r) : "r"(x)); return r; }
DEV uint32_t up_hi1(uint32_t x) { uint32_t r; asm("{\n .reg .b16 l_, h_;\n mov.b32 {l_, h_}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h_;\n}\n" : "=r"(r) : "r"(x)); return r; }
#if ID5_ON
DEV uint32_t id5_undef() { uint32_t u; asm("" : "=r"(u)); return u; }   // id5: a register with no defined value
#endif
#if ID4_ON
template <int OFF> DEV void id4_ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {   // id4: ldmatrix at a + OFF (immediate)
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a), "n"(OFF));
}
template <int OFF> DEV void id4_ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4+%5];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a), "n"(OFF));
}
template <int OFF> DEV void id4_waitp(uint32_t bar) {   // id4: mb_waitp(bar + OFF, 0)
  asm volatile("{\n.reg .pred P;\nID4W%=:\nmbarrier.try_wait.parity.shared.b64 P, [%0+%1], 0;\n@!P bra ID4W%=;\n}\n" :: "r"(bar), "n"(OFF) : "memory");
}
#endif
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEV uint32_t h2pack(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }
DEV float2 s4_lds2f(uint32_t a) { float2 v; asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a)); return v; }
DEV uint2 s4_lds2u(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
DEV uint4 s4_lds4u(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV void s4_stg4(void* p, uint4 v) { asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
DEV void s4_stg1(void* p, uint32_t v) { asm volatile("st.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV float s4_rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV uint32_t movt(uint32_t x) { uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r; }
DEV uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEV void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
DEV bool mb_tryp(uint32_t bar, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared.b64 P, [%1], %2;\nselp.u32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  return ok != 0;
}
DEV void mb_waitp_u(uint32_t bar, uint32_t par) { while (!__all_sync(0xffffffffu, mb_tryp(bar, par))) { } }
DEV void wg_m64n64k32_e4m3(float (&d)[8][4], const uint32_t* a, uint64_t desc, int accum) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
      "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
      "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
      "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accum));
}
DEV void wg_m64n8k32_e4m3(float (&d)[4], const uint32_t* a, uint64_t desc, int accum) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accum));
}
DEV void wg_m64n64k32_e4m3_ss(float (&d)[8][4], uint64_t da, uint64_t db, int accum) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "%32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
      "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
      "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
      "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
    : "l"(da), "l"(db), "r"(accum));
}
DEV void wg_m64n8k32_e4m3_ss(float (&d)[4], uint64_t da, uint64_t db, int accum) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(accum));
}
DEV uint32_t f2h2(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEV uint32_t ex2h2(uint32_t x) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r; }
DEV uint32_t h2e4(uint32_t h) { unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h)); return (uint32_t)r; }
DEV uint32_t hadd2u(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV float h2sum(uint32_t h) { __half2 v = *(__half2*)&h; float2 f = __half22float2(v); return f.x + f.y; }
DEV void wg_m64n64k16_tb(float (&d)[8][4], const uint32_t* a, uint64_t desc, int accum) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "{%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
      "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
      "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
      "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accum));
}
DEV void up2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(x));
}
DEV uint32_t hmax2u(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
#ifndef SG1_SL8
#define SG1_SL8 0
#endif
#define SG1_B4 0
#define SG1_G2 0
#define SG1_H3 0
#define SG1_L5 0
#define SG1_SIG(x) s4_rcp(1.f + ex2((x) * -1.4426950408889634f))   // sg1: branch-free sigmoid (approx ex2 + rcp, within BF16)
DEV void mb_init(uint32_t bar, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
DEV void cp_mb_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(bar) : "memory"); }
DEV void mb_waitp(uint32_t bar, uint32_t par) {
  asm volatile("{\n.reg .pred P;\nWAITP%=:\nmbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra WAITP%=;\n}\n" :: "r"(bar), "r"(par) : "memory");
}
DEV void mb_waits(uint32_t bar, uint32_t par) {
  mb_waitp(bar, par);
}
DEV uint32_t wb1_ck(uint32_t dep) {   // wb1: %clock read after the setp consuming dep (backward branch: never if-converted)
  uint32_t c;
  asm volatile("{\n.reg .pred p;\nWB1C%=:\nsetp.eq.u32 p, %1, 0x7fc00001;\n@p bra WB1C%=;\nmov.u32 %0, %%clock;\n}\n" : "=r"(c) : "r"(dep) : "memory");
  return c;
}
DEV uint32_t wb1_test(uint32_t bar) {   // wb1: mbarrier.test_wait (parity 0), non-blocking
  uint32_t ok;
  asm volatile("{\n.reg .pred P;\nmbarrier.test_wait.parity.shared::cta.b64 P, [%1], 0;\nselp.u32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(bar) : "memory");
  return ok;
}
DEV void mb_wait0(uint32_t bar) {
  asm volatile("{\n.reg .pred P;\nWAIT%=:\nmbarrier.try_wait.parity.shared.b64 P, [%0], 0;\n@!P bra WAIT%=;\n}\n" :: "r"(bar) : "memory");
}

DEV void tr4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t* r) {
  uint32_t t0 = __byte_perm(w0, w1, 0x5140), t1 = __byte_perm(w0, w1, 0x7362);
  uint32_t t2 = __byte_perm(w2, w3, 0x5140), t3 = __byte_perm(w2, w3, 0x7362);
  r[0] = __byte_perm(t0, t2, 0x5410); r[1] = __byte_perm(t0, t2, 0x7632);
  r[2] = __byte_perm(t1, t3, 0x5410); r[3] = __byte_perm(t1, t3, 0x7632);
}
DEV int swz(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }

constexpr int TILE = 64;
#define STEAL_ON 0
#define STEAL_MIN 3
#define WARM_TAIL 0
#define A1_STAGES 3
#define A1_W1 981
#define A1_W2 924
#define A1_FD 160
#define A1_MERGE2 1
#define A1_PF2 1
#define A1_DEFER 1
#define A1_WMIN 20
constexpr int STAGES = A1_STAGES;
constexpr int TILE_BYTES = TILE * 128;
constexpr int PFD = STAGES - 1;
constexpr int IDXR = 6;
DEV void cp4(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}

template <int L> struct Cfg {
  static constexpr int MT = (L * 8 + 15) / 16;
  static constexpr int NSPL = (L == 1) ? 2 : 1;
  static constexpr int NW = 2 * MT * NSPL;
  static constexpr int NT = NW * 32;
  static constexpr int TW = TILE / NSPL;
  static constexpr int ROWS = 8 * L;
  static constexpr int QROWS = MT * 16;
  static constexpr int OFF_Q = STAGES * 2 * TILE_BYTES;
  static constexpr int NEWR = (L == 1) ? 16 : 64;
  static constexpr int OFF_NEW = OFF_Q + 2 * QROWS * 64;
  static constexpr int OFF_IDX = OFF_NEW + 2 * NEWR * 128;
  static constexpr int OFF_F16 = ((OFF_IDX + IDXR * TILE * 4) + 1023) & ~1023;
  static constexpr int F16B = (L == 1) ? 0 : 2 * 64 * 128;
  static constexpr int MRG = (L == 1 && A1_MERGE2) ? 32 * 16 * 136 + 32 * 16 * 4 + 16 * 4 + 16 * 64 * 2 : 0;
  static constexpr int OFF_PRE = (OFF_F16 + F16B) > MRG ? (OFF_F16 + F16B) : MRG;
  static constexpr int MAXB = 120;
  static constexpr int SMEM = OFF_PRE + 2 * (MAXB + 1) * 4;
};

template <int L>
__device__ __forceinline__ void attn_body(const Params& p) {
  CUSCOPE_INIT(); CUSCOPE_BEGIN(1);
  using C = Cfg<L>;
  extern __shared__ __align__(1024) uint8_t smem[];
  int* pre = (int*)(smem + C::OFF_PRE);
  __shared__ int s_flag, s_flag2;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int grp = blockIdx.y, G = gridDim.y, nC = gridDim.x, ci = blockIdx.x;
  const int B = p.B, HKV = p.HKV, HQ = p.HQ;
  const int rowB = HKV * 64;
  const int qkvW = (2 * HQ + 2 * HKV) * 64;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float LOG2E = 1.4426950408889634f;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * LOG2E;

  STAMP(0);
  if (tid == 0 && blockIdx.y == 0) {
    const size_t qbytes = (size_t)B * p.L_ * qkvW * 2;
    const size_t per = ((qbytes + nC - 1) / nC + 15) & ~(size_t)15;
    size_t off = per * ci;
    if (off < qbytes) {
      uint32_t n = (uint32_t)min(per, qbytes - off);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)p.qkv + off), "r"(n));
    }
    if (ci == nC - 1) {
      uint32_t n = ((uint32_t)(B * p.L_ * 8) + 15) & ~15u;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.cache_loc), "r"(n));
    }
  }
  const int spn = p.spn;
  const int X1 = 1024 * spn, X2 = X1 + A1_W1 * spn;
  auto Wc = [&](int c) -> int {
    if (spn <= 0) return c * 1024;
    return c < spn ? c * 1024 : (c < 2 * spn ? X1 + (c - spn) * A1_W1 : X2 + (c - 2 * spn) * A1_W2);
  };
  auto invWc = [&](float x) -> float {
    if (spn <= 0) return x * (1.f / 1024.f);
    return x < (float)X1 ? x * (1.f / 1024.f) : (x < (float)X2 ? (float)spn + (x - (float)X1) * (1.f / A1_W1)
                                                                  : (float)(2 * spn) + (x - (float)X2) * (1.f / A1_W2));
  };
  __shared__ int s_wmode;
  int* spre = pre + C::MAXB + 1;
  if (warp == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int b = b0 + lane, n = 0;
      if (b < B) { int s = p.seq_lens[b]; int st = p.window ? max(0, s - p.window + 1) : 0; n = s - st; }
      int x = n;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
      if (b < B) pre[b] = run + x - n;
      run += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) pre[B] = run;
    __syncwarp();
    const bool wmode = !(p.flat && run >= nC * p.minch) && spn > 0 && run >= nC * p.minch && nC >= A1_WMIN * B;
    if (lane == 0) s_wmode = wmode;
    if (wmode) {
      const float Wt = (float)Wc(nC), sc = Wt / (float)run;
      int carry = -(1 << 30);
      for (int b0 = 0; b0 < B; b0 += 32) {
        int b = b0 + lane, f = -(1 << 30);
        if (b < B) f = (b == 0 ? 0 : (int)rintf(invWc((float)pre[b] * sc))) - b;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, f, o); if (lane >= o) f = max(f, y); }
        f = max(f, carry);
        if (b < B) spre[b] = min(f + b, nC - B + b);
        carry = __shfl_sync(0xffffffff, f, 31);
      }
      if (lane == 0) spre[B] = nC;
    } else {
    int CH0 = (run + max(1, nC - B) - 1) / max(1, nC - B); if (CH0 < p.minch) CH0 = p.minch;
    int srun = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int b = b0 + lane, n = 0;
      if (b < B) n = max(1, (pre[b + 1] - pre[b] + CH0 - 1) / CH0);
      int x = n;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
      if (b < B) spre[b] = srun + x - n;
      srun += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) spre[B] = srun;
    }
  }
  __syncthreads();
  STAMP(1);
  CUSCOPE_MARK(6, 1);
  const bool flat_ = p.flat && pre[B] >= nC * p.minch;
  const int Nall = pre[B];
  const int FDv = flat_ ? A1_FD : 0;
  const int Nv = Nall + B * FDv;
  auto V = [&](int bb) -> int { return pre[bb] + bb * FDv; };
  const float wscale = (float)Nv / (float)Wc(nC);
  auto Fl = [&](int c) -> int { return c >= nC ? Nv : min(Nv, (int)((float)Wc(c) * wscale)); };
  auto cta_of = [&](int tok) -> int {
    int c = min(nC - 1, max(0, (int)invWc((float)tok / wscale)));
    while (c > 0 && Fl(c) > tok) --c;
    while (c < nC - 1 && Fl(c + 1) <= tok) ++c;
    return c;
  };
  const int lo_flat = flat_ ? Fl(ci) : 0, hi_flat = flat_ ? Fl(ci + 1) : 0;
  int b = 0, b_first = 0;
  if (flat_) {
    if (lo_flat >= hi_flat) { CUSCOPE_END(1); CUSCOPE_FINISH(); return; }
    int lo = 0, hi = B - 1; while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (V(mid) <= lo_flat) lo = mid; else hi = mid - 1; } b_first = lo;
    lo = b_first; hi = B - 1; while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (V(mid) < hi_flat) lo = mid; else hi = mid - 1; } b = lo;
  } else {
    if (ci >= spre[B]) { CUSCOPE_END(1); CUSCOPE_FINISH(); return; }
    int lo = 0, hi = B - 1; while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (spre[mid] <= ci) lo = mid; else hi = mid - 1; } b = lo;
  }
  uint8_t* stage = smem;
  uint8_t* qs = smem + C::OFF_Q;
  uint8_t* nt_s = smem + C::OFF_NEW;
  const int h_w = (L == 1) ? (warp & 1) : (warp >> 2);

  int b_stop = flat_ ? b_first - 1 : b - 1;
  if (flat_ && tid == 0 && b > b_first && A1_PF2) {
    const int b2 = b - 1, nb2 = pre[b2 + 1] - pre[b2];
    if (nb2 > 0) {
      const int lo2 = max(lo_flat, V(b2)) - V(b2);
      const int pos2 = (p.window ? p.seq_lens[b2] - nb2 : 0) + lo2;
      const char* a = (const char*)(p.page_table + (size_t)b2 * p.pts + (p.page == 1 ? pos2 : pos2 / p.page));
      const char* a16 = (const char*)((uintptr_t)a & ~(uintptr_t)15);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(a16), "r"(1024u + 16u));
    }
  }
  int defb = -1;
  bool mo = false;
  for (int pass = 0; pass < 2; ++pass) {
  if (pass == 1) { if (defb < 0) break; b = defb; b_stop = defb - 1; mo = true; }
  for (; b > b_stop; --b) {
    const int Pb = pre[b], nb = pre[b + 1] - Pb, Vb = V(b);
    if (flat_ && (nb == 0 || Vb + nb <= lo_flat || Vb >= hi_flat)) continue;
    const int seq = p.window ? p.seq_lens[b] : nb;
    const int start = seq - nb;
    int first_cta, nsplit, split, lo, hi, cbase;
    if (flat_) {
      first_cta = cta_of(Vb); nsplit = cta_of(Vb + nb - 1) - first_cta + 1; split = ci - first_cta;
      lo = max(lo_flat, Vb) - Vb; hi = min(hi_flat, Vb + nb) - Vb; cbase = first_cta + b;
    } else {
      first_cta = spre[b]; nsplit = spre[b + 1] - first_cta; split = ci - first_cta;
      if (s_wmode) {
        const int fe = spre[b + 1];
        const float wb = (float)Wc(first_cta), wr = (float)(Wc(fe) - Wc(first_cta));
        auto T = [&](int c) -> int { return c >= fe ? nb : min(nb, (int)((float)nb * (((float)Wc(c) - wb) / wr))); };
        lo = T(ci); hi = T(ci + 1);
      } else {
        const int CHb = (nb + nsplit - 1) / nsplit;
        lo = min(nb, split * CHb); hi = min(nb, lo + CHb);
      }
      cbase = first_cta;
    }
    const bool is_last = (split == nsplit - 1);
    const int slot = cbase + split;
    CUSCOPE_MARK(6, 2);
    constexpr int CKT = 8;
    const bool steal = !flat_ && STEAL_ON;
    const int nchunk = (nb + CKT * TILE - 1) / (CKT * TILE);
    int* ccnt = p.cnt + 57344 + b * G + grp;
    __shared__ int s_ch[4];
    if (steal) {
      if (tid == 0) { s_ch[0] = atomicAdd(ccnt, 1); s_ch[1] = atomicAdd(ccnt, 1); s_ch[2] = atomicAdd(ccnt, 1); }
      __syncthreads();
    }
    auto tbase = [&](int vt) -> int {
      if (!steal) { const int t0 = vt * TILE; return t0 < hi - lo ? lo + t0 : -1; }
      const int c = s_ch[(vt / CKT) & 3];
      const int t0 = c * CKT * TILE + (vt % CKT) * TILE;
      return (c >= nchunk || t0 >= nb) ? -1 : t0;
    };
    const int seglen = nb;
    const int* ptab = p.page_table + (size_t)b * p.pts;
    const uint8_t* kbase = p.kc + grp * 128;
    const uint8_t* vbase = p.vc + grp * 128;

    constexpr int R2 = 2 * C::ROWS;
    constexpr int PBB = R2 * 136;
    if (!mo) {
    constexpr int TPT = C::NT / TILE;
    constexpr int CPT = 8 / TPT;
    const int my_tok = tid / TPT, my_c0 = (tid % TPT) * CPT;
    int* idxr = (int*)(smem + C::OFF_IDX);
    auto idx_issue = [&](int tile) {
      const int tb0 = tbase(tile);
      const int tend = steal ? nb : hi;
      for (int k = tid; k < TILE; k += C::NT) {
        int kk = tb0 + k;
        bool v = tb0 >= 0 && kk < tend;
        int pos = start + (v ? kk : 0);
        cp4(smem_u32(idxr + (tile % IDXR) * TILE + k), ptab + (p.page == 1 ? pos : pos / p.page), v);
      }
    };
    auto issue = [&](int tile) {
      const int slot_s = tile % STAGES;
      uint8_t* sk = stage + slot_s * 2 * TILE_BYTES;
      uint8_t* sv = sk + TILE_BYTES;
      const int* ir = idxr + (tile % IDXR) * TILE;
      const int ch = tid & 7;
      const int tb0 = tbase(tile);
      const int tend = steal ? nb : hi;
      #pragma unroll
      for (int c = 0; c < TILE * 8 / C::NT; ++c) {
        const int tk = (tid >> 3) + c * (C::NT / 8);
        const int kk = tb0 + tk;
        const bool v = tb0 >= 0 && kk < tend;
        int row = 0;
        if (v) { row = ir[tk]; if (p.page != 1) row = row * p.page + (start + kk) % p.page; }
        const size_t off = (size_t)row * rowB + ch * 16;
        cp16(smem_u32(sk + swz(tk, ch)), kbase + off, v);
        cp16(smem_u32(sv + swz(tk, ch)), vbase + off, v);
      }
    };
    for (int tl = 0; tl < STAGES - 1 + PFD; ++tl) if (tbase(tl) >= 0) idx_issue(tl);
    cp_commit();
    constexpr int KCH = (20 * L * 8 + C::NT - 1) / C::NT;
    const int nrows = L * 16 + (is_last ? L * 4 : 0);
    uint4 xr[KCH];
    int64_t crow_r[KCH];
    auto decode_row = [&](int r, int& j, int& kind, int& hl, int& col) {
      if (r < L * 16) { j = r >> 4; hl = r & 15; kind = 0; }
      else { int rr = r - L * 16; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hl = rr & 1; }
      col = kind == 0 ? (grp * 16 + hl) * 64 : kind == 1 ? (HQ + grp * 2 + hl) * 64 : (HQ + HKV + grp * 2 + hl) * 64;
    };
    #pragma unroll
    for (int k = 0; k < KCH; ++k) {
      int i = tid + k * C::NT, r = i >> 3, c8 = i & 7;
      xr[k] = make_uint4(0, 0, 0, 0); crow_r[k] = 0;
      if (r < nrows) {
        int j, kind, hl, col; decode_row(r, j, kind, hl, col);
        xr[k] = __ldg((const uint4*)(p.qkv + (size_t)(b * L + j) * qkvW + col + 8 * c8));
        if (kind) crow_r[k] = __ldg(p.cache_loc + b * L + j);
      }
    }
    cp_wait<0>();
    __syncthreads();
    STAMP(2);
    CUSCOPE_MARK(6, 3);
    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) { if (tbase(st) >= 0) issue(st); cp_commit(); }

    {
      const float* invf = p.inv_freq;
      #pragma unroll
      for (int k = 0; k < KCH; ++k) {
        int i = tid + k * C::NT, r = i >> 3, c8 = i & 7;
        bool valid = r < nrows;
        int j = 0, kind = 2, hl = 0, col = 0;
        if (valid) decode_row(r, j, kind, hl, col);
        float x[8];
        const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr[k];
        #pragma unroll
        for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
        float ss = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        if (!valid) continue;
        if (kind < 2) {
          float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int q = 0; q < 8; ++q) x[q] *= rs;
          if (invf) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
              float ang = __fmul_rn((float)(seq + j), invf[4 * c8 + q]);
              double ad = (double)ang;
              double kq = rint(ad * 0.15915494309189535);
              float ra = (float)fma(-kq, 6.283185307179586, ad);
              float sn, cs; __sincosf(ra, &sn, &cs);
              float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
              x[2 * q] = y0; x[2 * q + 1] = y1;
            }
          }
        }
        if (kind == 0) {
          int h = hl >> 3, R = j * 8 + (hl & 7);
          if constexpr (L == 1) {
            #pragma unroll
            for (int q = 0; q < 8; ++q) x[q] *= sl2;
            uint4 v = make_uint4(h2pack(x[0], x[1]), h2pack(x[2], x[3]), h2pack(x[4], x[5]), h2pack(x[6], x[7]));
            *(uint4*)(qs + ((h * 8 + R) * 64 + 8 * c8) * 2) = v;
          } else {
            *(uint2*)(qs + (h * C::QROWS + R) * 64 + 8 * c8) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
          }
        } else {
          float sc = 1.f / (kind == 1 ? kscale : vscale);
          uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
          uint8_t* dst = nt_s + (kind == 2 ? C::NEWR * 128 : 0);
          int byte = hl * 64 + 8 * c8;
          *(uint2*)(dst + swz(j, byte >> 4) + (byte & 15)) = v;
          *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow_r[k] * rowB + (grp * 2 + hl) * 64 + 8 * c8) = v;
        }
      }
      if (false) {
        for (int i = tid; i < 2 * (C::QROWS - C::ROWS) * 16; i += C::NT) {
          int h = i / ((C::QROWS - C::ROWS) * 16), rem = i % ((C::QROWS - C::ROWS) * 16);
          *(uint32_t*)(qs + (h * C::QROWS + C::ROWS + rem / 16) * 64 + (rem % 16) * 4) = 0u;
        }
      }
      if (is_last) {
        for (int i = tid; i < 2 * (C::NEWR - L) * 32; i += C::NT) {
          int kv = i / ((C::NEWR - L) * 32), rem = i % ((C::NEWR - L) * 32);
          *(uint32_t*)(nt_s + kv * C::NEWR * 128 + (L + rem / 32) * 128 + (rem % 32) * 4) = 0u;
        }
      }
    }
    __syncthreads();

    const int mt = (L == 1) ? 0 : (warp & 3);
    const int ws = (L == 1) ? (warp >> 1) : 0;
    uint32_t qa[2][4];
    if constexpr (L != 1) {
      const uint8_t* qh = qs + (h_w * C::QROWS + mt * 16) * 64;
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        qa[c][0] = *(const uint32_t*)(qh + g * 64 + 32 * c + 4 * t);
        qa[c][1] = *(const uint32_t*)(qh + (g + 8) * 64 + 32 * c + 4 * t);
        qa[c][2] = *(const uint32_t*)(qh + g * 64 + 32 * c + 16 + 4 * t);
        qa[c][3] = *(const uint32_t*)(qh + (g + 8) * 64 + 32 * c + 16 + 4 * t);
      }
    }
    const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
    float o[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    long long tA = 0, tB = 0, tC = 0;

    uint8_t* vt = smem + C::OFF_F16;
    auto build_vt = [&](const uint8_t* sv8) {
      #pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int blk = tid + k * C::NT;
        const int h = blk >> 8, dq = (blk >> 4) & 15, sq = blk & 15;
        const int kk = sq >> 3, half = (sq >> 2) & 1, tt = sq & 3;
        const int tb = 32 * kk + 16 * half + 2 * tt;
        const int rows[4] = {tb, tb + 1, tb + 8, tb + 9};
        const int ch = h * 4 + (dq >> 2), wb = 4 * (dq & 3);
        uint32_t w[4], r[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) w[q] = *(const uint32_t*)(sv8 + swz(rows[q], ch) + wb);
        tr4(w[0], w[1], w[2], w[3], r);
        const int slot = 4 * sq;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int d = 4 * dq + i;
          *(uint32_t*)(vt + h * 8192 + d * 128 + (((slot >> 4) ^ (d & 7)) << 4) + (slot & 15)) = r[i];
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    };
    auto compute = [&](const uint8_t* sk, const uint8_t* sv, int ntok, bool full, int pos0, bool newtile) {
      float s[8][4];
      const uint32_t skb = smem_u32(sk) + h_w * 64, vtb = smem_u32(vt) + h_w * 8192;
      DBGX(long long q0 = clock64();)
      wg_fence();
      wg_m64n64k32_e4m3(s, qa[0], wg_desc(skb), 0);
      wg_m64n64k32_e4m3(s, qa[1], wg_desc(skb + 32), 1);
      wg_commit();
      build_vt(sv);
      __syncthreads();
      wg_wait0();
      DBGX(long long q1 = clock64(); tA += q1 - q0;)
      if (!full) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
          #pragma unroll
          for (int e = 0; e < 4; ++e) {
            int r = n * 8 + 2 * t + (e & 1);
            int jr = (e < 2) ? jr0 : jr1;
            bool ok;
            if (newtile) ok = (r < L) && (r <= jr);
            else {
              ok = (r < ntok);
              if (p.window) ok = ok && (pos0 + r >= seq + jr - p.window + 1);
            }
            if (!ok) s[n][e] = -INFINITY;
          }
        }
      }
      float mx0 = -1e30f, mx1 = -1e30f;
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        mx0 = fmaxf(mx0, fmaxf(s[n][0], s[n][1]));
        mx1 = fmaxf(mx1, fmaxf(s[n][2], s[n][3]));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
      mx0 *= sl2; mx1 *= sl2;
      const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
      const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
      m0 = mn0; m1 = mn1;
      l0 *= c0; l1 *= c1;
      #pragma unroll
      for (int i = 0; i < 8; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
      const float b0 = 8.f - mn0, b1 = 8.f - mn1;
      uint32_t ph[8][2], hs0 = 0u, hs1 = 0u;
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        ph[n][0] = ex2h2(f2h2(fmaf(s[n][0], sl2, b0), fmaf(s[n][1], sl2, b0)));
        ph[n][1] = ex2h2(f2h2(fmaf(s[n][2], sl2, b1), fmaf(s[n][3], sl2, b1)));
        hs0 = hadd2u(hs0, ph[n][0]); hs1 = hadd2u(hs1, ph[n][1]);
      }
      l0 += h2sum(hs0); l1 += h2sum(hs1);
      uint32_t pa[2][4];
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        pa[kk][0] = h2e4(ph[4*kk][0]) | (h2e4(ph[4*kk+1][0]) << 16);
        pa[kk][1] = h2e4(ph[4*kk][1]) | (h2e4(ph[4*kk+1][1]) << 16);
        pa[kk][2] = h2e4(ph[4*kk+2][0]) | (h2e4(ph[4*kk+3][0]) << 16);
        pa[kk][3] = h2e4(ph[4*kk+2][1]) | (h2e4(ph[4*kk+3][1]) << 16);
      }
      DBGX(long long q2 = clock64(); tB += q2 - q1;)
      wg_fence();
      wg_m64n64k32_e4m3(o, pa[0], wg_desc(vtb), 1);
      wg_m64n64k32_e4m3(o, pa[1], wg_desc(vtb + 32), 1);
      wg_commit(); wg_wait0();
      DBGX(tC += clock64() - q2;)
    };

    uint32_t qb[4][2];
    float o1[4][4];
    float mq0 = -1e30f, mq1 = -1e30f, lq0 = 0.f, lq1 = 0.f;
    if constexpr (L == 1) {
      const uint8_t* qh = qs + (h_w * 8 + g) * 128;
      #pragma unroll
      for (int c = 0; c < 4; ++c) { qb[c][0] = *(const uint32_t*)(qh + (16 * c + 4 * t) * 2); qb[c][1] = *(const uint32_t*)(qh + (16 * c + 4 * t + 2) * 2); }
      #pragma unroll
      for (int i = 0; i < 4; ++i) o1[i][0] = o1[i][1] = o1[i][2] = o1[i][3] = 0.f;
    }
    auto compute1 = [&](const uint8_t* sk, const uint8_t* sv, int tok0, int ntok, bool need_mask, int pos0, bool newtile) {
      float s[2][4];
      #pragma unroll
      for (int st = 0; st < 2; ++st) {
        s[st][0] = s[st][1] = s[st][2] = s[st][3] = 0.f;
        if (st * 16 < ntok) {
          const int tb = tok0 + st * 16, mi = lane >> 3;
          const int row = tb + (mi & 1) * 8 + (lane & 7);
          #pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            uint32_t r[4];
            ldsm4(smem_u32(sk + swz(row, h_w * 4 + 2 * hf + (mi >> 1))), r[0], r[1], r[2], r[3]);
            #pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
              uint32_t a[4] = {up_lo(r[2 * cc]), up_lo(r[2 * cc + 1]), up_hi(r[2 * cc]), up_hi(r[2 * cc + 1])};
              mma16(s[st], a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
            }
          }
        }
      }
      float mx0 = -1e30f, mx1 = -1e30f;
      #pragma unroll
      for (int st = 0; st < 2; ++st) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          float v = s[st][e];
          if (need_mask) {
            int r = tok0 + st * 16 + g + ((e >> 1) << 3);
            bool ok = newtile ? (r < 1) : (r - tok0 < ntok && (!p.window || pos0 + r >= seq - p.window + 1));
            if (!ok) v = -INFINITY;
          }
          s[st][e] = v;
        }
        mx0 = fmaxf(mx0, fmaxf(s[st][0], s[st][2]));
        mx1 = fmaxf(mx1, fmaxf(s[st][1], s[st][3]));
      }
      #pragma unroll
      for (int o2 = 4; o2 < 32; o2 <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2));
      }
      float mn0 = fmaxf(mq0, mx0), mn1 = fmaxf(mq1, mx1);
      float c0 = ex2(mq0 - mn0), c1 = ex2(mq1 - mn1);
      mq0 = mn0; mq1 = mn1; lq0 *= c0; lq1 *= c1;
      #pragma unroll
      for (int i = 0; i < 4; ++i) { o1[i][0] *= c0; o1[i][1] *= c1; o1[i][2] *= c0; o1[i][3] *= c1; }
      #pragma unroll
      for (int st = 0; st < 2; ++st) {
        s[st][0] = ex2(s[st][0] - mn0); s[st][1] = ex2(s[st][1] - mn1);
        s[st][2] = ex2(s[st][2] - mn0); s[st][3] = ex2(s[st][3] - mn1);
        lq0 += s[st][0] + s[st][2]; lq1 += s[st][1] + s[st][3];
      }
      #pragma unroll
      for (int st = 0; st < 2; ++st) {
        if (st * 16 >= ntok) break;
        const int tb = tok0 + st * 16;
        uint32_t pb0 = movt(h2pack(s[st][0], s[st][1])), pb1 = movt(h2pack(s[st][2], s[st][3]));
        const int vrow = tb + ((lane >> 3) & 1) * 8 + (lane & 7);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t r[4];
          ldsm4t(smem_u32(sv + swz(vrow, h_w * 4 + 2 * hf + (lane >> 4))), r[0], r[1], r[2], r[3]);
          #pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            uint32_t e0 = __byte_perm(r[2 * cc], 0, 0x3120), e1 = __byte_perm(r[2 * cc + 1], 0, 0x3120);
            uint32_t a[4] = {up_lo(e0), up_hi(e0), up_lo(e1), up_hi(e1)};
            mma16(o1[2 * hf + cc], a, pb0, pb1);
          }
        }

      }
    };

    CUSCOPE_END(1); CUSCOPE_BEGIN(2);
    long long tw = 0, tc = 0, ti = 0;
    int ntiles = 0, newc_keep = 0;
    for (int it = 0; ; ++it) {
      DBGX(long long c0 = clock64();)
      cp_wait<STAGES - 2>();
      __syncthreads();
      const int tb_it = tbase(it);
      if (tb_it < 0) break;
      if ((it & 15) == 0) CUSCOPE_MARK(5, it);
      ++ntiles;
      if (steal && tid == 0 && it % CKT == 0) newc_keep = atomicAdd(ccnt, 1);
      DBGX(long long c1 = clock64();)
      DBGX(tw += c1 - c0;)
      {
        int tl = it + STAGES - 1;
        if (tbase(tl) >= 0) issue(tl);
        if (tbase(tl + PFD) >= 0) idx_issue(tl + PFD);
        cp_commit();
      }
      DBGX(long long c2 = clock64(); ti += c2 - c1;)
      const uint8_t* sk = stage + (it % STAGES) * 2 * TILE_BYTES;
      int tok0 = ws * C::TW;
      int rem = (steal ? nb : hi) - tb_it - tok0;
      int ntok = min(C::TW, rem);
      int pos0 = start + tb_it;
      bool need_mask = (rem < C::TW) || (p.window && pos0 < seq + (L - 1) - p.window + 1);
      if constexpr (L == 1) {
        if (ntok > 0) compute1(sk, sk + TILE_BYTES, tok0, ntok, need_mask, pos0, false);
      } else {
        if (!need_mask) compute(sk, sk + TILE_BYTES, TILE, true, pos0, false);
        else compute(sk, sk + TILE_BYTES, ntok, false, pos0, false);
      }
      DBGX(tc += clock64() - c2;)
      if (steal && tid == 0 && it % CKT == CKT - 1) s_ch[(it / CKT + 3) & 3] = newc_keep;
    }
    cp_wait<0>();
    CUSCOPE_END(2); CUSCOPE_BEGIN(3);
    STAMP(4);
    DBGX(if (p.dbg && tid == 0) { size_t o = ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16; p.dbg[o + 11] = tw; p.dbg[o + 12] = ti; p.dbg[o + 13] = tc; p.dbg[o + 14] = ntiles; p.dbg[o + 8] = tA; p.dbg[o + 9] = tB; p.dbg[o + 10] = tC; })
    if (is_last && ws == 0) {
      if constexpr (L == 1) compute1(nt_s, nt_s + C::NEWR * 128, 0, 16, true, seq, true);
      else {
        __syncthreads();
        compute(nt_s, nt_s + C::NEWR * 128, 32, false, seq, true);
      }
    }
    __syncthreads();

    float* red = (float*)stage;
    if constexpr (L == 1) {
      #pragma unroll
      for (int o2 = 4; o2 < 32; o2 <<= 1) { lq0 += __shfl_xor_sync(0xffffffff, lq0, o2); lq1 += __shfl_xor_sync(0xffffffff, lq1, o2); }
      float* rb = red + ((ws * 2 + h_w) * C::QROWS) * 66;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        rb[(2 * t) * 66 + 16 * i + 2 * g] = o1[i][0];
        rb[(2 * t + 1) * 66 + 16 * i + 2 * g] = o1[i][1];
        rb[(2 * t) * 66 + 16 * i + 2 * g + 1] = o1[i][2];
        rb[(2 * t + 1) * 66 + 16 * i + 2 * g + 1] = o1[i][3];
      }
      if (g == 0) { rb[(2 * t) * 66 + 64] = mq0; rb[(2 * t) * 66 + 65] = lq0; rb[(2 * t + 1) * 66 + 64] = mq1; rb[(2 * t + 1) * 66 + 65] = lq1; }
    } else {
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
      float* rb = red + ((ws * 2 + h_w) * C::QROWS + mt * 16) * 66;
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          int d = 8 * n + 2 * t + e;
          rb[g * 66 + d] = o[n][e];
          rb[(g + 8) * 66 + d] = o[n][2 + e];
        }
      }
      if (t == 0) { rb[g * 66 + 64] = m0; rb[g * 66 + 65] = l0; rb[(g + 8) * 66 + 64] = m1; rb[(g + 8) * 66 + 65] = l1; }
    }
    __syncthreads();
    uint8_t* wsp = (uint8_t*)p.ws + ((size_t)slot * G + grp) * PBB;
    for (int i = tid; i < R2 * 32; i += C::NT) {
      int hr = i >> 5, dp = i & 31, h = hr / C::ROWS, r = hr % C::ROWS;
      const float* a = red + (h * C::QROWS + r) * 66;
      float M, Ls, o0, o1;
      if (C::NSPL == 1) { M = a[64]; Ls = a[65]; o0 = a[2 * dp]; o1 = a[2 * dp + 1]; }
      else {
        const float* bb = red + ((2 + h) * C::QROWS + r) * 66;
        float ma = a[64], mb = bb[64]; M = fmaxf(ma, mb);
        float fa = ex2(ma - M), fb = ex2(mb - M);
        Ls = a[65] * fa + bb[65] * fb; o0 = a[2 * dp] * fa + bb[2 * dp] * fb; o1 = a[2 * dp + 1] * fa + bb[2 * dp + 1] * fb;
      }
      float inv = Ls > 0.f ? 1.f / Ls : 0.f;
      ((__half2*)wsp)[hr * 32 + dp] = __floats2half2_rn(o0 * inv, o1 * inv);
      if (dp == 0) ((float2*)(wsp + R2 * 128))[hr] = make_float2(M, Ls);
    }
    }
    if (!mo && flat_ && defb < 0 && b > b_first && A1_DEFER) {
      defb = b;
      __syncthreads();
      CUSCOPE_END(3);
      continue;
    }
    if (mo) CUSCOPE_BEGIN(3);
    __threadfence();
    __syncthreads();
    STAMP(5);
    CUSCOPE_MARK(7, 0);
    constexpr int GS = L == 1 ? 32 : 16;
    const int ngroups = (nsplit + GS - 1) / GS, grpi = split / GS;
    const int gfirst = grpi * GS, gsz = min(GS, nsplit - gfirst);
    const size_t pstride = (size_t)G * PBB;
    if (tid == 0) {
      int old = atomicAdd(p.cnt + ((b * G + grp) << 6) + grpi, 1);
      s_flag = (old == gsz - 1);
    }
    __syncthreads();
    STAMP(6);
    CUSCOPE_END(3);
    if (s_flag) {
      CUSCOPE_BEGIN(4);
      __threadfence();
      if (tid == 0) p.cnt[((b * G + grp) << 6) + grpi] = 0;
      const uint8_t* base0 = (const uint8_t*)p.ws + ((size_t)cbase * G + grp) * PBB;
      uint8_t* base2 = (uint8_t*)p.ws2 + ((size_t)cbase * G + grp) * PBB;
      auto merge = [&](const uint8_t* base, int n, bool final, uint8_t* ob) {
        constexpr int PARTS = C::NT / R2, DPP = 64 / PARTS;
        constexpr int SBM = (STAGES * 2 * TILE_BYTES) / PBB > 0 ? (STAGES * 2 * TILE_BYTES) / PBB : 1;
        float* sM = (float*)(stage + SBM * PBB); float* sL = sM + PARTS * R2; float* sS = sL + PARTS * R2;
        const uint32_t mbar = smem_u32(sS + PARTS * R2 + 2);
        const int r = tid % R2, part = tid / R2;
        if (tid == 0) { mb_init(mbar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
        __syncthreads();
        int mphase = 0;
        STAMP(8);
        float Mt = -1e30f, Lt = 0.f;
        float acc[DPP];
        #pragma unroll
        for (int d = 0; d < DPP; ++d) acc[d] = 0.f;
        #pragma unroll 1
        for (int s0 = 0; s0 < n; s0 += SBM) {
          const int nb = min(SBM, n - s0);
          for (int i = tid; i < nb * (PBB / 16); i += C::NT) {
            const int sp = i / (PBB / 16), off = i % (PBB / 16);
            cp16(smem_u32(stage + sp * PBB + off * 16), base + (size_t)(s0 + sp) * pstride + off * 16, true);
          }
          cp_commit(); cp_wait<0>(); __syncthreads();
          if (s0 == 0) STAMP(9);
          float bm = -1e30f;
          #pragma unroll 1
          for (int sp = 0; sp < nb; ++sp) bm = fmaxf(bm, ((const float2*)(stage + sp * PBB + R2 * 128))[r].x);
          const float Mn = fmaxf(Mt, bm), cr = ex2(Mt - Mn);
          Lt *= cr;
          #pragma unroll
          for (int d = 0; d < DPP; ++d) acc[d] *= cr;
          Mt = Mn;
          #pragma unroll 2
          for (int sp = 0; sp < nb; ++sp) {
            const float2 ml = ((const float2*)(stage + sp * PBB + R2 * 128))[r];
            const float w = ex2(ml.x - Mt) * ml.y;
            Lt += w;
            #pragma unroll
            for (int q = 0; q < DPP / 8; ++q) {
              const uint4 ov = *((const uint4*)(stage + sp * PBB + r * 128 + part * DPP * 2) + q);
              const __half2* hv = (const __half2*)&ov;
              #pragma unroll
              for (int e = 0; e < 4; ++e) { float2 f = __half22float2(hv[e]); acc[q * 8 + 2 * e] += w * f.x; acc[q * 8 + 2 * e + 1] += w * f.y; }
            }
          }
          __syncthreads();
        }
        STAMP(10);
        const float inv = Lt > 0.f ? 1.f / Lt : 0.f;
        STAMP(10);
        if (!final) {
          #pragma unroll
          for (int q = 0; q < DPP / 8; ++q) {
            uint4 v = make_uint4(h2pack(acc[q*8] * inv, acc[q*8+1] * inv), h2pack(acc[q*8+2] * inv, acc[q*8+3] * inv),
                                 h2pack(acc[q*8+4] * inv, acc[q*8+5] * inv), h2pack(acc[q*8+6] * inv, acc[q*8+7] * inv));
            *((uint4*)(ob + r * 128 + part * DPP * 2) + q) = v;
          }
          if (part == 0) *(float2*)(ob + R2 * 128 + r * 8) = make_float2(Mt, Lt);
          __syncthreads();
          return;
        }
        float ss = 0.f;
        #pragma unroll
        for (int d = 0; d < DPP; ++d) { acc[d] *= inv * vscale; ss += acc[d] * acc[d]; }
        sS[part * R2 + r] = ss;
        __syncthreads();
        ss = 0.f;
        #pragma unroll
        for (int j = 0; j < PARTS; ++j) ss += sS[j * R2 + r];
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const int h = r / C::ROWS, rr = r % C::ROWS, j = rr >> 3, qh = grp * 16 + h * 8 + (rr & 7);
        const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + part * DPP;
        __nv_bfloat16* op = p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + part * DPP;
        #pragma unroll
        for (int q = 0; q < DPP / 8; ++q) {
          uint4 gv = *((const uint4*)gp + q);
          const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
          uint32_t w4[4];
          #pragma unroll
          for (int e = 0; e < 4; ++e) {
            float2 gf = __bfloat1622float2(g2[e]);
            float y0 = acc[q*8+2*e] * rs / (1.f + __expf(-gf.x)), y1 = acc[q*8+2*e+1] * rs / (1.f + __expf(-gf.y));
            __nv_bfloat162 o2 = __floats2bfloat162_rn(y0, y1);
            w4[e] = *(uint32_t*)&o2;
          }
          *((uint4*)op + q) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
        }
        __syncthreads();
      };
      constexpr int SB = (STAGES * 2 * TILE_BYTES) / PBB > 0 ? (STAGES * 2 * TILE_BYTES) / PBB : 1;
      if (tid == 0 && ngroups == 1) p.cnt[57344 + b * G + grp] = 0;
      constexpr int MSB = (L == 1 && A1_MERGE2) ? 32 : SB;
      if (L == 1 && ngroups == 1 && nsplit <= MSB) {
      if constexpr (L == 1 && A1_MERGE2) {
        static_assert(C::NT == 128 && R2 == 16 && PBB == 2176, "merge2 layout");
        uint8_t* buf = smem;
        float* Wf = (float*)(smem + MSB * PBB);
        float* LI = Wf + MSB * R2;
        __nv_bfloat16* gsm = (__nv_bfloat16*)(LI + R2);
        {
          const uint8_t* gsrc = (const uint8_t*)(p.qkv + (size_t)b * qkvW + (HQ + 2 * HKV) * 64 + grp * 16 * 64);
          cp16(smem_u32((uint8_t*)gsm + tid * 16), gsrc + tid * 16, true);
        }
        for (int i = tid; i < nsplit * (PBB / 16); i += C::NT) {
          int sp = i / (PBB / 16), off = i - sp * (PBB / 16);
          cp16(smem_u32(buf + sp * PBB + off * 16), base0 + sp * pstride + off * 16, true);
        }
        cp_commit(); cp_wait<0>(); __syncthreads();
        CUSCOPE_MARK(7, 1);
        {
          const int hr = tid >> 3, j = tid & 7;
          float M = -1e30f;
          for (int sp = j; sp < nsplit; sp += 8) M = fmaxf(M, ((const float2*)(buf + sp * PBB + R2 * 128))[hr].x);
          M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 1)); M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 2));
          M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 4));
          float ls = 0.f;
          for (int sp = j; sp < nsplit; sp += 8) {
            const float2 ml = ((const float2*)(buf + sp * PBB + R2 * 128))[hr];
            const float f = ex2(ml.x - M) * ml.y;
            Wf[sp * R2 + hr] = f; ls += f;
          }
          ls += __shfl_xor_sync(0xffffffff, ls, 1); ls += __shfl_xor_sync(0xffffffff, ls, 2); ls += __shfl_xor_sync(0xffffffff, ls, 4);
          if (j == 0) LI[hr] = vscale / ls;
        }
        __syncthreads();
        CUSCOPE_MARK(7, 2);
        float a[4][2];
        #pragma unroll
        for (int k = 0; k < 4; ++k) a[k][0] = a[k][1] = 0.f;
        #pragma unroll 2
        for (int sp = 0; sp < nsplit; ++sp) {
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int hr = warp + 4 * k;
            const float f = Wf[sp * R2 + hr];
            const float2 o = __half22float2(((const __half2*)(buf + sp * PBB))[hr * 32 + lane]);
            a[k][0] += f * o.x; a[k][1] += f * o.y;
          }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int hr = warp + 4 * k, h = hr >> 3, r = hr & 7, qh = grp * 16 + h * 8 + r;
          const float li = LI[hr], a0 = a[k][0] * li, a1 = a[k][1] * li;
          float ss = a0 * a0 + a1 * a1;
          #pragma unroll
          for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
          const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          const __nv_bfloat162 gv = *(const __nv_bfloat162*)(gsm + (h * 8 + r) * 64 + 2 * lane);
          const float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
          *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
        }
      } else {
      __nv_bfloat16* gsm = (__nv_bfloat16*)nt_s;
      constexpr bool GSM = L == 1;
      constexpr int GCH = GSM ? L * 16 * 64 * 2 / 16 : 0;
      static_assert(GCH * 16 <= 2 * C::NEWR * 128, "gate smem");
      for (int i = tid; i < GCH; i += C::NT) {
        int j = i / 128, rem = i % 128;
        cp16(smem_u32((uint8_t*)gsm + i * 16), (const uint8_t*)(p.qkv + (size_t)(b * L + j) * qkvW + (HQ + 2 * HKV) * 64 + grp * 16 * 64) + rem * 16, true);
      }
      auto finish = [&](int hr, float a0, float a1) {
        int h = hr / C::ROWS, r = hr % C::ROWS;
        float ss = a0 * a0 + a1 * a1;
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
        float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        int j = r >> 3, qh = grp * 16 + h * 8 + (r & 7);
        __nv_bfloat162 gv = GSM ? *(const __nv_bfloat162*)(gsm + (j * 16 + h * 8 + (r & 7)) * 64 + 2 * lane)
            : *(const __nv_bfloat162*)(p.qkv + (size_t)(b * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + 2 * lane);
        float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
        *(__nv_bfloat162*)(p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
      };
      {
        uint8_t* buf = stage;
        for (int i = tid; i < nsplit * (PBB / 16); i += C::NT) {
          int sp = i / (PBB / 16), off = i % (PBB / 16);
          cp16(smem_u32(buf + sp * PBB + off * 16), base0 + sp * pstride + off * 16, true);
        }
        cp_commit(); cp_wait<0>(); __syncthreads();
        STAMP(9);
        CUSCOPE_MARK(7, 1);
        float* Wf = (float*)qs;
        float* LI = Wf + SB * R2;
        for (int hr = tid; hr < R2; hr += C::NT) {
          float M = -1e30f;
          #pragma unroll 4
          for (int sp = 0; sp < nsplit; ++sp) M = fmaxf(M, ((const float2*)(buf + sp * PBB + R2 * 128))[hr].x);
          float ls = 0.f;
          #pragma unroll 4
          for (int sp = 0; sp < nsplit; ++sp) {
            float2 ml = ((const float2*)(buf + sp * PBB + R2 * 128))[hr];
            float f = ex2(ml.x - M) * ml.y;
            Wf[sp * R2 + hr] = f; ls += f;
          }
          LI[hr] = vscale / ls;
        }
        __syncthreads();
        STAMP(10);
        CUSCOPE_MARK(7, 2);
        for (int hr = warp; hr < R2; hr += C::NW) {
          float a0 = 0.f, a1 = 0.f;
          #pragma unroll 4
          for (int sp = 0; sp < nsplit; ++sp) {
            float f = Wf[sp * R2 + hr];
            float2 o = __half22float2(((const __half2*)(buf + sp * PBB))[hr * 32 + lane]);
            a0 += f * o.x; a1 += f * o.y;
          }
          float li = LI[hr];
          finish(hr, a0 * li, a1 * li);
        }
      }
      }
      }
      else if (ngroups == 1) {
        merge(base0, nsplit, true, nullptr);
      } else {
        merge(base0 + gfirst * pstride, gsz, false, base2 + grpi * pstride);
        __threadfence();
        __syncthreads();
        if (tid == 0) { int old = atomicAdd(p.cnt + 32768 + b * G + grp, 1); s_flag2 = (old == ngroups - 1); }
        __syncthreads();
        if (s_flag2) {
          __threadfence();
          if (tid == 0) { p.cnt[32768 + b * G + grp] = 0; p.cnt[57344 + b * G + grp] = 0; }
          merge(base2, ngroups, true, nullptr);
        }
      }
      STAMP(7);
      CUSCOPE_END(4);
    }
    __syncthreads();
  }
  }
  CUSCOPE_FINISH();
}

template <int L>
__global__ void __launch_bounds__(Cfg<L>::NT, (L == 1 ? 3 : 2)) attn_kernel(Params p) { attn_body<L>(p); }

#define A1_PDL 1
#define A1_CW1 1000
#define A1_CW2 975
constexpr int AF1M_SMEM = 32 * 2176 + 32 * 16 * 4 + 16 * 4 + 16 * 64 * 2;
constexpr int AF1P_CNT = 58368, AF1P_CNT2 = 59392;
DEV uint32_t ld_acq(const int* a) {
  uint32_t v;
  if (AF1P_RLX) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  else asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
DEV void fence_acq() { if (AF1P_RLX) asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEV void red_rel_add(int* a, uint32_t v) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(a), "r"(v) : "memory"); }
DEV bool af1p_done(uint32_t v) { return v != 0u && (v & 0xffu) == ((v >> 8) & 0xffu); }
DEV bool fk8m_done(uint32_t v) { return (v & 0xffffu) == 0x8000u; }
template <bool FK> DEV uint32_t poll_done(const int* a) {
  uint32_t v = 0u;
  for (int i = 0; i < (1 << 24); ++i) {
    v = ld_acq(a);
    if (FK ? fk8m_done(v) : af1p_done(v)) break;
    if (AF1P_NS > 0) __nanosleep(AF1P_NS);
  }
  fence_acq();
  return v;
}
__device__ __noinline__ void attn_fb1(Params p) { attn_body<1>(p); }

#if N1_D
__global__ void __launch_bounds__(Cfg<1>::NT, 3) af1c_kernel(Params p) {
  CUSCOPE_INIT(); CUSCOPE_BEGIN(1);
  constexpr int L = 1;
  using C = Cfg<1>;
  extern __shared__ __align__(1024) uint8_t smem[];
  int* pre = (int*)(smem + C::OFF_PRE);
  __shared__ int s_cont;
  __shared__ int s_lastf;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int grp = blockIdx.y, G = gridDim.y, nC = gridDim.x, cix = blockIdx.x;
  const int B = p.B, HKV = p.HKV, HQ = p.HQ;
  const int rowB = HKV * 64;
  const int qkvW = (2 * HQ + 2 * HKV) * 64;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  if (tid == 0 && blockIdx.y == 0) {
    const size_t qbytes = (size_t)B * qkvW * 2;
    const size_t per = ((qbytes + nC - 1) / nC + 15) & ~(size_t)15;
    const size_t off = per * cix;
    if (off < qbytes) {
      uint32_t n = (uint32_t)min(per, qbytes - off);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)p.qkv + off), "r"(n));
    }
    if (cix == nC - 1) {
      uint32_t n = ((uint32_t)(B * 8) + 15) & ~15u;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.cache_loc), "r"(n));
    }
  }
  const int spn = p.spn;
  const int X1 = 1024 * spn, X2 = X1 + A1_CW1 * spn;
  const int ci = cix;
  auto Wc = [&](int c) -> int {
    if (spn <= 0) return c * 1024;
    return c < spn ? c * 1024 : (c < 2 * spn ? X1 + (c - spn) * A1_CW1 : X2 + (c - 2 * spn) * A1_CW2);
  };
  auto invWc = [&](float x) -> float {
    if (spn <= 0) return x * (1.f / 1024.f);
    return x < (float)X1 ? x * (1.f / 1024.f) : (x < (float)X2 ? (float)spn + (x - (float)X1) * (1.f / A1_CW1)
                                                                  : (float)(2 * spn) + (x - (float)X2) * (1.f / A1_CW2));
  };
  if (warp == 0) {
    int run = 0, nmn = 0x7fffffff, nmx = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int n = 0;
      if (b < B) { n = p.seq_lens[b]; nmn = min(nmn, n); nmx = max(nmx, n); }
      int x = n;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
      if (b < B) pre[b] = run + x - n;
      run += __shfl_sync(0xffffffff, x, 31);
    }
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { nmn = min(nmn, __shfl_xor_sync(0xffffffff, nmn, o)); nmx = max(nmx, __shfl_xor_sync(0xffffffff, nmx, o)); }
    bool cont = false;
    if (!p.window && run >= nC * 64) {
      const float wsc = (float)run / (float)Wc(nC);
      const int minr = (int)(wsc * (float)(spn > 0 ? A1_CW2 : 1024)) - 2, maxr = (int)(wsc * 1024.f) + 2;
      cont = minr >= 64 && maxr <= nmn && (nmx + minr - 1) / minr + 1 <= 32;
    }
    if (lane == 0) { pre[B] = run; s_cont = cont; }
  }
  __syncthreads();
  if (!s_cont) {
    if (ci == 0) for (int b = tid; b < B; b += C::NT) p.tab[(b * G + grp) * 2 + 1] = 0;
    if (ci == 0) {
      __syncthreads();
      if (tid == 0) for (int b = 0; b < B; ++b) red_rel_add(p.cnt + AF1P_CNT + b * G + grp, 0x80000000u);
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    CUSCOPE_END(1); CUSCOPE_FINISH();
    attn_fb1(p);
    return;
  }
  CUSCOPE_MARK(6, 1);
  const int N = pre[B];
  const float wsc = (float)N / (float)Wc(nC);
  auto F = [&](int c) -> int { return c >= nC ? N : min(N, (int)((float)Wc(c) * wsc)); };
  auto ctaof = [&](int tok) -> int {
    int c = min(nC - 1, max(0, (int)invWc((float)tok / wsc)));
    while (c > 0 && F(c) > tok) --c;
    while (c < nC - 1 && F(c + 1) <= tok) ++c;
    return c;
  };
  const int lo = F(ci), hi = F(ci + 1);
  int bA = 0;
  { int a = 0, z = B - 1; while (a < z) { int m = (a + z + 1) >> 1; if (pre[m] <= lo) a = m; else z = m - 1; } bA = a; }
  const int nA = pre[bA + 1] - pre[bA];
  const int a0 = lo - pre[bA], a1 = min(hi, pre[bA + 1]) - pre[bA];
  const bool two = hi > pre[bA + 1];
  const int bB = two ? bA + 1 : bA;
  const int nB = pre[bB + 1] - pre[bB];
  const int b1 = two ? hi - pre[bB] : 0;
  const bool lastA = (a1 == nA), lastB = two && (b1 == nB);
  const int ntA = (a1 - a0 + TILE - 1) / TILE, ntT = ntA + (b1 + TILE - 1) / TILE;
  if (tid == 0) {
    if (a0 == 0) { p.tab[(bA * G + grp) * 2] = ci + bA; p.tab[(bA * G + grp) * 2 + 1] = ctaof(pre[bA + 1] - 1) - ci + 1; }
    if (two) { p.tab[(bB * G + grp) * 2] = ci + bB; p.tab[(bB * G + grp) * 2 + 1] = ctaof(pre[bB + 1] - 1) - ci + 1; }
  }
  constexpr int NTB = 2 * C::NEWR * 128;
  uint8_t* stage = smem;
  uint8_t* qbuf = smem + C::OFF_Q;
  uint8_t* ntb = qbuf + 4096;
  int* idxr = (int*)(ntb + 2 * NTB);
  float* red = (float*)((uint8_t*)idxr + IDXR * TILE * 4);
  static_assert(C::OFF_Q + 4096 + 2 * NTB + IDXR * TILE * 4 + 2 * 2 * 8 * 66 * 4 <= C::OFF_PRE, "af1c smem");
  auto tseg = [&](int tile, int& bb, int& tb0, int& tend) {
    if (tile < ntA) { bb = bA; tb0 = a0 + tile * TILE; tend = a1; } else { bb = bB; tb0 = (tile - ntA) * TILE; tend = b1; }
  };
  const int* ptA = p.page_table + (size_t)bA * p.pts;
  const int* ptB = p.page_table + (size_t)bB * p.pts;
  auto idx_issue = [&](int tile) {
    int bb, tb0, tend; tseg(tile, bb, tb0, tend);
    const int* ptb = tile < ntA ? ptA : ptB;
    for (int k = tid; k < TILE; k += C::NT) {
      const int kk = tb0 + k; const bool v = kk < tend; const int pos = v ? kk : 0;
      cp4(smem_u32(idxr + (tile % IDXR) * TILE + k), ptb + (p.page == 1 ? pos : pos / p.page), v);
    }
  };
  const uint8_t* kbase = p.kc + grp * 128;
  const uint8_t* vbase = p.vc + grp * 128;
  auto issue = [&](int tile) {
    int bb, tb0, tend; tseg(tile, bb, tb0, tend);
    uint8_t* sk = stage + (tile % STAGES) * 2 * TILE_BYTES;
    uint8_t* sv = sk + TILE_BYTES;
    const int* ir = idxr + (tile % IDXR) * TILE;
    const int ch = tid & 7;
    #pragma unroll
    for (int c = 0; c < TILE * 8 / C::NT; ++c) {
      const int tk = (tid >> 3) + c * (C::NT / 8);
      const int kk = tb0 + tk;
      const bool v = kk < tend;
      int row = 0;
      if (v) { row = ir[tk]; if (p.page != 1) row = row * p.page + kk % p.page; }
      const size_t off = (size_t)row * rowB + ch * 16;
      cp16(smem_u32(sk + swz(tk, ch)), kbase + off, v);
      cp16(smem_u32(sv + swz(tk, ch)), vbase + off, v);
    }
  };
  for (int tl = 0; tl < STAGES - 1 + PFD && tl < ntT; ++tl) idx_issue(tl);
  cp_commit();
  constexpr int RPS = 20, KC2 = (2 * RPS * 8 + C::NT - 1) / C::NT;
  uint4 xr[KC2];
  int64_t crow[KC2];
  auto rowinfo = [&](int r, int& sg, int& kind, int& hl, int& col, bool& valid) {
    sg = r >= RPS; const int rr = r - sg * RPS;
    valid = (sg == 0 || two) && (rr < 16 || (sg ? lastB : lastA));
    if (rr < 16) { kind = 0; hl = rr; } else { const int r2 = rr - 16; kind = 1 + ((r2 >> 1) & 1); hl = r2 & 1; }
    col = kind == 0 ? (grp * 16 + hl) * 64 : kind == 1 ? (HQ + grp * 2 + hl) * 64 : (HQ + HKV + grp * 2 + hl) * 64;
  };
  #pragma unroll
  for (int k = 0; k < KC2; ++k) {
    const int i = tid + k * C::NT, r = i >> 3, c8 = i & 7;
    xr[k] = make_uint4(0, 0, 0, 0); crow[k] = 0;
    if (r < 2 * RPS) {
      int sg, kind, hl, col; bool valid; rowinfo(r, sg, kind, hl, col, valid);
      if (valid) {
        const int bb = sg ? bB : bA;
        xr[k] = __ldg((const uint4*)(p.qkv + (size_t)bb * qkvW + col + 8 * c8));
        if (kind) crow[k] = __ldg(p.cache_loc + bb);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();
  CUSCOPE_MARK(6, 3);
  #pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) { if (st < ntT) issue(st); cp_commit(); }
  #pragma unroll
  for (int k = 0; k < KC2; ++k) {
    const int i = tid + k * C::NT, r = i >> 3, c8 = i & 7;
    int sg = 0, kind = 2, hl = 0, col = 0; bool valid = false;
    if (r < 2 * RPS) rowinfo(r, sg, kind, hl, col, valid);
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr[k];
    #pragma unroll
    for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    if (!valid) continue;
    if (kind < 2) {
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 8; ++q) x[q] *= rs;
      if (p.inv_freq) {
        const int sq = sg ? nB : nA;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          float ang = __fmul_rn((float)sq, p.inv_freq[4 * c8 + q]);
          double ad = (double)ang;
          double kq = rint(ad * 0.15915494309189535);
          float ra = (float)fma(-kq, 6.283185307179586, ad);
          float sn, cs; __sincosf(ra, &sn, &cs);
          float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
          x[2 * q] = y0; x[2 * q + 1] = y1;
        }
      }
    }
    if (kind == 0) {
      const int h = hl >> 3, R = hl & 7;
      #pragma unroll
      for (int q = 0; q < 8; ++q) x[q] *= sl2;
      *(uint4*)(qbuf + sg * 2048 + ((h * 8 + R) * 64 + 8 * c8) * 2) =
          make_uint4(h2pack(x[0], x[1]), h2pack(x[2], x[3]), h2pack(x[4], x[5]), h2pack(x[6], x[7]));
    } else {
      const float sc = 1.f / (kind == 1 ? kscale : vscale);
      const uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
      uint8_t* dst = ntb + sg * NTB + (kind == 2 ? C::NEWR * 128 : 0);
      const int byte = hl * 64 + 8 * c8;
      *(uint2*)(dst + swz(0, byte >> 4) + (byte & 15)) = v;
      *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow[k] * rowB + (grp * 2 + hl) * 64 + 8 * c8) = v;
    }
  }
  for (int i = tid; i < 2 * 2 * (C::NEWR - 1) * 32; i += C::NT) {
    const int sg = i / (2 * (C::NEWR - 1) * 32), rem = i % (2 * (C::NEWR - 1) * 32);
    if (!(sg ? lastB : lastA)) continue;
    const int kv = rem / ((C::NEWR - 1) * 32), r2 = rem % ((C::NEWR - 1) * 32);
    *(uint32_t*)(ntb + sg * NTB + kv * C::NEWR * 128 + (1 + r2 / 32) * 128 + (r2 % 32) * 4) = 0u;
  }
  __syncthreads();

  const int h_w = warp & 1, ws = warp >> 1;
  uint32_t qb[4][2];
  float o1[4][4];
  float mq0, mq1, lq0, lq1;
  auto loadq = [&](int sg) {
    const uint8_t* qh = qbuf + sg * 2048 + (h_w * 8 + g) * 128;
    #pragma unroll
    for (int c = 0; c < 4; ++c) { qb[c][0] = *(const uint32_t*)(qh + (16 * c + 4 * t) * 2); qb[c][1] = *(const uint32_t*)(qh + (16 * c + 4 * t + 2) * 2); }
    #pragma unroll
    for (int i = 0; i < 4; ++i) o1[i][0] = o1[i][1] = o1[i][2] = o1[i][3] = 0.f;
    mq0 = mq1 = -1e30f; lq0 = lq1 = 0.f;
  };
  auto compute1 = [&](const uint8_t* sk, const uint8_t* sv, int tok0, int ntok, bool need_mask, bool newtile) {
    float s[2][4];
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
      s[st][0] = s[st][1] = s[st][2] = s[st][3] = 0.f;
      if (st * 16 < ntok) {
        const int tb = tok0 + st * 16, mi = lane >> 3;
        const int row = tb + (mi & 1) * 8 + (lane & 7);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t r[4];
          ldsm4(smem_u32(sk + swz(row, h_w * 4 + 2 * hf + (mi >> 1))), r[0], r[1], r[2], r[3]);
          #pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            uint32_t a[4] = {up_lo(r[2 * cc]), up_lo(r[2 * cc + 1]), up_hi(r[2 * cc]), up_hi(r[2 * cc + 1])};
            mma16(s[st], a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
          }
        }
      }
    }
    float mx0 = -1e30f, mx1 = -1e30f;
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        float v = s[st][e];
        if (need_mask) {
          const int r = tok0 + st * 16 + g + ((e >> 1) << 3);
          const bool ok = newtile ? (r < 1) : (r - tok0 < ntok);
          if (!ok) v = -INFINITY;
        }
        s[st][e] = v;
      }
      mx0 = fmaxf(mx0, fmaxf(s[st][0], s[st][2]));
      mx1 = fmaxf(mx1, fmaxf(s[st][1], s[st][3]));
    }
    #pragma unroll
    for (int o2 = 4; o2 < 32; o2 <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2));
    }
    const float mn0 = fmaxf(mq0, mx0), mn1 = fmaxf(mq1, mx1);
    const float c0 = ex2(mq0 - mn0), c1 = ex2(mq1 - mn1);
    mq0 = mn0; mq1 = mn1; lq0 *= c0; lq1 *= c1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { o1[i][0] *= c0; o1[i][1] *= c1; o1[i][2] *= c0; o1[i][3] *= c1; }
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
      s[st][0] = ex2(s[st][0] - mn0); s[st][1] = ex2(s[st][1] - mn1);
      s[st][2] = ex2(s[st][2] - mn0); s[st][3] = ex2(s[st][3] - mn1);
      lq0 += s[st][0] + s[st][2]; lq1 += s[st][1] + s[st][3];
    }
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
      if (st * 16 >= ntok) break;
      const int tb = tok0 + st * 16;
      const uint32_t pb0 = movt(h2pack(s[st][0], s[st][1])), pb1 = movt(h2pack(s[st][2], s[st][3]));
      const int vrow = tb + ((lane >> 3) & 1) * 8 + (lane & 7);
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t r[4];
        ldsm4t(smem_u32(sv + swz(vrow, h_w * 4 + 2 * hf + (lane >> 4))), r[0], r[1], r[2], r[3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const uint32_t e0 = __byte_perm(r[2 * cc], 0, 0x3120), e1 = __byte_perm(r[2 * cc + 1], 0, 0x3120);
          uint32_t a[4] = {up_lo(e0), up_hi(e0), up_lo(e1), up_hi(e1)};
          mma16(o1[2 * hf + cc], a, pb0, pb1);
        }
      }
    }
  };
  constexpr int R2c = 2 * C::ROWS, PBc = R2c * 136;
  auto flush = [&](int sg) {
    const int bb = sg ? bB : bA;
    if ((sg ? lastB : lastA) && ws == 0) compute1(ntb + sg * NTB, ntb + sg * NTB + C::NEWR * 128, 0, 16, true, true);
    #pragma unroll
    for (int o2 = 4; o2 < 32; o2 <<= 1) { lq0 += __shfl_xor_sync(0xffffffff, lq0, o2); lq1 += __shfl_xor_sync(0xffffffff, lq1, o2); }
    float* rb = red + ((ws * 2 + h_w) * 8) * 66;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      rb[(2 * t) * 66 + 16 * i + 2 * g] = o1[i][0];
      rb[(2 * t + 1) * 66 + 16 * i + 2 * g] = o1[i][1];
      rb[(2 * t) * 66 + 16 * i + 2 * g + 1] = o1[i][2];
      rb[(2 * t + 1) * 66 + 16 * i + 2 * g + 1] = o1[i][3];
    }
    if (g == 0) { rb[(2 * t) * 66 + 64] = mq0; rb[(2 * t) * 66 + 65] = lq0; rb[(2 * t + 1) * 66 + 64] = mq1; rb[(2 * t + 1) * 66 + 65] = lq1; }
    __syncthreads();
    uint8_t* wsp = (uint8_t*)p.ws + ((size_t)(ci + bb) * G + grp) * PBc;
    for (int i = tid; i < R2c * 32; i += C::NT) {
      const int hr = i >> 5, dp = i & 31, h = hr >> 3, r = hr & 7;
      const float* xa = red + (h * 8 + r) * 66;
      const float* xb2 = red + ((2 + h) * 8 + r) * 66;
      const float ma = xa[64], mb = xb2[64], M = fmaxf(ma, mb);
      const float fa = ex2(ma - M), fb = ex2(mb - M);
      const float Ls = xa[65] * fa + xb2[65] * fb;
      const float y0 = xa[2 * dp] * fa + xb2[2 * dp] * fb, y1 = xa[2 * dp + 1] * fa + xb2[2 * dp + 1] * fb;
      const float inv = Ls > 0.f ? 1.f / Ls : 0.f;
      ((__half2*)wsp)[hr * 32 + dp] = __floats2half2_rn(y0 * inv, y1 * inv);
      if (dp == 0) ((float2*)(wsp + R2c * 128))[hr] = make_float2(M, Ls);
    }
    __syncthreads();
    if (tid == 0) {
      const bool first = sg ? two : (a0 == 0);
      const int nblobs = ctaof(pre[bb + 1] - 1) - ci + 1;
      red_rel_add(p.cnt + AF1P_CNT + bb * G + grp, first ? 1u + ((uint32_t)nblobs << 8) + ((uint32_t)(ci + bb) << 16) : 1u);
    }
  };
  loadq(0);
  if (AF1P_TRIG >= ntT) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  CUSCOPE_END(1); CUSCOPE_BEGIN(2);
  for (int it = 0; ; ++it) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (it >= ntT) break;
    if ((it & 15) == 0) CUSCOPE_MARK(5, it);
    {
      const int tl = it + STAGES - 1;
      if (tl < ntT) issue(tl);
      if (tl + PFD < ntT) idx_issue(tl + PFD);
      cp_commit();
    }
    if (it == ntA) { CUSCOPE_MARK(6, 9); flush(0); loadq(1); }
    if (AF1P_TRIG >= 0 && AF1P_TRIG < ntT && it == ntT - AF1P_TRIG) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int bb, tb0, tend; tseg(it, bb, tb0, tend);
    const uint8_t* sk = stage + (it % STAGES) * 2 * TILE_BYTES;
    const int tok0 = ws * C::TW, rem = tend - tb0 - tok0, ntok = min(C::TW, rem);
    if (ntok > 0) compute1(sk, sk + TILE_BYTES, tok0, ntok, rem < C::TW, false);
  }
  cp_wait<0>();
  if (!AF1P || AF1P_TRIG < 0 || AF1P_TRIG == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  CUSCOPE_END(2); CUSCOPE_BEGIN(3);
  flush(two ? 1 : 0);
  CUSCOPE_END(3);
  CUSCOPE_FINISH();
}
#endif


#if N1_D
__global__ void __launch_bounds__(128) af1m_kernel(Params p) {
  constexpr int R2c = 16, PBc = 2176;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = p.HKV / 2, bg = blockIdx.x, bb = bg / G, grp = bg - bb * G;
  const int HQ = p.HQ, HKV = p.HKV, qkvW = (2 * HQ + 2 * HKV) * 64;
  uint8_t* buf = smem;
  float* Wf = (float*)(smem + 32 * PBc);
  float* LI = Wf + 32 * R2c;
  __nv_bfloat16* gsm = (__nv_bfloat16*)(LI + R2c);
  {
    const uint8_t* gsrc = (const uint8_t*)(p.qkv + (size_t)bb * qkvW + (HQ + 2 * HKV) * 64 + grp * 16 * 64);
    cp16(smem_u32((uint8_t*)gsm + tid * 16), gsrc + tid * 16, true);
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int base = p.tab[bg * 2], ns = p.tab[bg * 2 + 1];
  if (ns <= 0) return;
  const float vscale = *p.v_scale;
  const uint8_t* base0 = (const uint8_t*)p.ws + ((size_t)base * G + grp) * PBc;
  const size_t pstride = (size_t)G * PBc;
  for (int i = tid; i < ns * (PBc / 16); i += 128) {
    const int sp = i / (PBc / 16), off = i - sp * (PBc / 16);
    cp16(smem_u32(buf + sp * PBc + off * 16), base0 + sp * pstride + off * 16, true);
  }
  cp_commit(); cp_wait<0>(); __syncthreads();
  {
    const int hr = tid >> 3, j = tid & 7;
    float M = -1e30f;
    for (int sp = j; sp < ns; sp += 8) M = fmaxf(M, ((const float2*)(buf + sp * PBc + R2c * 128))[hr].x);
    M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 1)); M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 2));
    M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 4));
    float ls = 0.f;
    for (int sp = j; sp < ns; sp += 8) {
      const float2 ml = ((const float2*)(buf + sp * PBc + R2c * 128))[hr];
      const float f = ex2(ml.x - M) * ml.y;
      Wf[sp * R2c + hr] = f; ls += f;
    }
    ls += __shfl_xor_sync(0xffffffff, ls, 1); ls += __shfl_xor_sync(0xffffffff, ls, 2); ls += __shfl_xor_sync(0xffffffff, ls, 4);
    if (j == 0) LI[hr] = vscale / ls;
  }
  __syncthreads();
  float a[4][2];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k][0] = a[k][1] = 0.f;
  #pragma unroll 2
  for (int sp = 0; sp < ns; ++sp) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int hr = warp + 4 * k;
      const float f = Wf[sp * R2c + hr];
      const float2 o = __half22float2(((const __half2*)(buf + sp * PBc))[hr * 32 + lane]);
      a[k][0] += f * o.x; a[k][1] += f * o.y;
    }
  }
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int hr = warp + 4 * k, h = hr >> 3, r = hr & 7, qh = grp * 16 + h * 8 + r;
    const float li = LI[hr], x0 = a[k][0] * li, x1 = a[k][1] * li;
    float ss = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 gv = *(const __nv_bfloat162*)(gsm + (h * 8 + r) * 64 + 2 * lane);
    const float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
    *(__nv_bfloat162*)(p.out + (size_t)bb * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(x0 * rs * g0, x1 * rs * g1);
  }
}
#endif


#if N1_D
__global__ void __launch_bounds__(32 * (16 / AF1P_NSL)) af1p_kernel(Params p) {
  constexpr int R2c = 16, PBc = 2176, RPC = 16 / AF1P_NSL;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = p.HKV / 2, bg = blockIdx.x / AF1P_NSL, slice = blockIdx.x - bg * AF1P_NSL, bb = bg / G, grp = bg - bb * G;
  const int HQ = p.HQ, HKV = p.HKV, qkvW = (2 * HQ + 2 * HKV) * 64;
  const int hr = slice * RPC + warp, h = hr >> 3, r = hr & 7, qh = grp * 16 + h * 8 + r;
  const __nv_bfloat162 gv = *(const __nv_bfloat162*)(p.qkv + (size_t)bb * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + 2 * lane);
  const float vscale = *p.v_scale;
  uint32_t v = 0u;
  if (lane == 0) v = poll_done<false>(p.cnt + AF1P_CNT + bg);
  v = __shfl_sync(0xffffffff, v, 0);
  const int ns = AF1P_DIAG ? 0 : (int)((v >> 8) & 0xffu), base = (int)((v >> 16) & 0x7fffu);
  if (ns > 0) {
    const uint8_t* b0 = (const uint8_t*)p.ws + ((size_t)base * G + grp) * PBc + hr * 128 + lane * 4;
    const size_t pstride = (size_t)G * PBc;
    uint32_t ov[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) ov[j] = j < ns ? __ldcg((const uint32_t*)(b0 + j * pstride)) : 0u;
    float2 ml = make_float2(-1e30f, 0.f);
    if (lane < ns) ml = __ldcg((const float2*)((const uint8_t*)p.ws + ((size_t)(base + lane) * G + grp) * PBc + R2c * 128 + hr * 8));
    float M = ml.x;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
    const float w = lane < ns ? ml.y * ex2(ml.x - M) : 0.f;
    float ls = w;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, o2);
    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float wj = __shfl_sync(0xffffffff, w, j);
      if (j < ns) { const float2 o = __half22float2(*(const __half2*)&ov[j]); a0 += wj * o.x; a1 += wj * o.y; }
    }
    const float li = vscale / ls, x0 = a0 * li, x1 = a1 * li;
    float ss = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
    *(__nv_bfloat162*)(p.out + (size_t)bb * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(x0 * rs * g0, x1 * rs * g1);
  }
  if (lane == 0) {
    const int old = atomicAdd(p.cnt + AF1P_CNT2 + bg, 1);
    if (old == AF1P_NSL * RPC - 1) { p.cnt[AF1P_CNT + bg] = 0; p.cnt[AF1P_CNT2 + bg] = 0; }
  }
}
#endif



DEV uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV uint32_t cl_size() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(r)); return r; }
DEV void cl_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEV void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
DEV void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEV void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void st_cl2(uint32_t a, float x, float y) { asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory"); }
DEV uint32_t mapa(uint32_t addr, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r; }
DEV float2 ld_cl2(uint32_t a) { float2 v; asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a)); return v; }
struct SkCfg {
  static constexpr int NT = 256, NW = 8;
  static constexpr int Q = 0;
  static constexpr int NEW = Q + 2048;
  static constexpr int BAR = NEW + 2 * 16 * 128;
  static constexpr int SLOT = BAR + 64;
  static constexpr int EXTRA = SLOT;
  static int smem(int maxt) { return maxt * 2 * TILE_BYTES + EXTRA + 64 * 136; }
  static int smem(int maxt, int cl, int nw) { return maxt * 2 * TILE_BYTES + EXTRA + cl * (nw / 2) * ((16 + cl - 1) / cl) * 136; }
};
struct SkfCfg {
  static constexpr int NT = 256, NW = 8;
  static constexpr int Q = 0;
  static constexpr int NEW = Q + 2048;
  static constexpr int IDX = NEW + 2 * 16 * 128;
  static constexpr int PART = IDX + 512 * 4;
  static constexpr int BAR = PART + 16 * 68 * 4;
  static constexpr int GATE = IDX;
  static constexpr int EXTRA = BAR + 64;
  static int smem(int maxt) { return maxt * 2 * TILE_BYTES + EXTRA; }
};


template <int NW>
__global__ void __launch_bounds__(NW * 32, (NW == 8 ? 2 : 3)) sk1_kernel(Params p) {
  using C = SkCfg;
  constexpr int NT = NW * 32, NS = NW / 2;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int CL = cl_size(), rk = cl_rank();
  const int b = blockIdx.x / CL, grp = blockIdx.y;
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  const int maxt = p.minch;
  uint8_t* stage = smem;
  uint8_t* ex = smem + maxt * 2 * TILE_BYTES;
  uint8_t* qs = ex + C::Q;
  uint8_t* nt_s = ex + C::NEW;
  const uint32_t bar0 = smem_u32(ex + C::BAR);
  uint8_t* slot = ex + C::SLOT;
  STAMP(0);
  cl_arrive_relaxed();
  if (tid == 0) {
    for (int i = 0; i < maxt; ++i) mb_init(bar0 + 8 * i, NT);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const int seq = __ldg(p.seq_lens + b);
  const int n = min(seq, p.window - 1), start = seq - n;
  const int TPC = ((p.window + CL - 1) / CL + TILE - 1) / TILE * TILE;
  const int lo = min(n, rk * TPC), hi = min(n, lo + TPC), ntok = hi - lo, ntl = (ntok + TILE - 1) / TILE;
  const bool is_last = rk == CL - 1;
  const int* ptab = p.page_table + (size_t)b * p.pts;
  constexpr int CPT = TILE * 8 / NT, MAXE = (NT == 256 ? 4 : 4) * CPT;
  int pe[MAXE];
  #pragma unroll
  for (int e = 0; e < MAXE; ++e) {
    const int tl = e / CPT, kk = tl * TILE + (tid >> 3) + (e % CPT) * (NT / 8);
    pe[e] = 0;
    if (tl < maxt && kk < ntok) { int pos = start + lo + kk; pe[e] = __ldg(ptab + (p.page == 1 ? pos : pos / p.page)); }
  }
  const int nrows = 16 + (is_last ? 4 : 0);
  constexpr int XK = (160 + NT - 1) / NT;
  uint4 xra[XK]; int64_t crow = __ldg(p.cache_loc + b);
  #pragma unroll
  for (int kx = 0; kx < XK; ++kx) {
    const int xr_ = (tid + kx * NT) >> 3, xc_ = tid & 7;
    xra[kx] = make_uint4(0, 0, 0, 0);
    if (xr_ < nrows) {
      int col;
      if (xr_ < 16) col = (grp * 16 + xr_) * 64;
      else { int rr = xr_ - 16; col = ((1 + (rr >> 1)) == 1 ? HQ : HQ + HKV) * 64 + (grp * 2 + (rr & 1)) * 64; }
      xra[kx] = __ldg((const uint4*)(p.qkv + (size_t)b * qkvW + col + 8 * xc_));
    }
  }
  {
    const int ch = tid & 7;
    const uint8_t* kbase = p.kc + grp * 128;
    const uint8_t* vbase = p.vc + grp * 128;
    #pragma unroll
    for (int tl = 0; tl < MAXE / CPT; ++tl) {
      if (tl >= ntl) break;
      uint8_t* sk = stage + tl * 2 * TILE_BYTES;
      uint8_t* sv = sk + TILE_BYTES;
      #pragma unroll
      for (int c = 0; c < CPT; ++c) {
        const int tk = (tid >> 3) + c * (NT / 8), kk = tl * TILE + tk;
        const bool v = kk < ntok;
        int row = 0;
        if (v) { row = pe[tl * CPT + c]; if (p.page != 1) row = row * p.page + (start + lo + kk) % p.page; }
        const size_t off = (size_t)row * rowB + ch * 16;
        cp16(smem_u32(sk + swz(tk, ch)), kbase + off, v);
        cp16(smem_u32(sv + swz(tk, ch)), vbase + off, v);
      }
      cp_mb_arrive(bar0 + 8 * tl);
    }
  }
  STAMP(2);
  float rcs = 1.f, rsn = 0.f;
  if (p.inv_freq) {
    const float ang = __fmul_rn((float)seq, p.inv_freq[lane]);
    const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
    __sincosf((float)fma(-kq, 6.283185307179586, ad), &rsn, &rcs);
  }
  #pragma unroll
  for (int kx = 0; kx < XK; ++kx) {
    const int x_r = (tid + kx * NT) >> 3, x_c8 = tid & 7;
    int x_kind = 0, x_hl = x_r;
    if (x_r >= 16) { int rr = x_r - 16; x_kind = 1 + (rr >> 1); x_hl = rr & 1; }
    const uint4 xr = xra[kx];
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
    #pragma unroll
    for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    float rc4[4], rs4[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) { rc4[q] = __shfl_sync(0xffffffff, rcs, 4 * x_c8 + q); rs4[q] = __shfl_sync(0xffffffff, rsn, 4 * x_c8 + q); }
    if (x_r < nrows) {
      if (x_kind < 2) {
        float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= rs;
        if (p.inv_freq) {
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float cs = rc4[q], sn = rs4[q];
            float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
            x[2 * q] = y0; x[2 * q + 1] = y1;
          }
        }
      }
      if (x_kind == 0) {
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= sl2;
        int h = x_hl >> 3, R = x_hl & 7;
        *(uint4*)(qs + ((h * 8 + R) * 64 + 8 * x_c8) * 2) = make_uint4(h2pack(x[0], x[1]), h2pack(x[2], x[3]), h2pack(x[4], x[5]), h2pack(x[6], x[7]));
      } else {
        float sc = 1.f / (x_kind == 1 ? kscale : vscale);
        uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
        uint8_t* dst = nt_s + (x_kind == 2 ? 16 * 128 : 0);
        int byte = x_hl * 64 + 8 * x_c8;
        *(uint2*)(dst + swz(0, byte >> 4) + (byte & 15)) = v;
        *(uint2*)((x_kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + x_hl) * 64 + 8 * x_c8) = v;
      }
    }
  }
  if (is_last) for (int i = tid; i < 2 * 15 * 32; i += NT) {
    int kv = i / (15 * 32), rem = i % (15 * 32);
    *(uint32_t*)(nt_s + kv * 16 * 128 + (1 + rem / 32) * 128 + (rem % 32) * 4) = 0u;
  }
  __syncthreads();
  STAMP(3);
  const int h = warp & 1, ts = warp >> 1;
  uint32_t qb[4][2];
  {
    const uint8_t* qh = qs + (h * 8 + g) * 128;
    #pragma unroll
    for (int c = 0; c < 4; ++c) { qb[c][0] = *(const uint32_t*)(qh + (16 * c + 4 * t) * 2); qb[c][1] = *(const uint32_t*)(qh + (16 * c + 4 * t + 2) * 2); }
  }
  float o1[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) o1[i][0] = o1[i][1] = o1[i][2] = o1[i][3] = 0.f;
  float mq0 = -1e30f, mq1 = -1e30f, lq0 = 0.f, lq1 = 0.f;
  auto tile = [&](const uint8_t* sk, const uint8_t* sv, int nt, bool newtile, int roff) {
    float s[4][4];
    const int mi = lane >> 3;
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
      s[st][0] = s[st][1] = s[st][2] = s[st][3] = 0.f;
      if (st * 16 < nt) {
        const int row = roff + st * 16 + (mi & 1) * 8 + (lane & 7);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t r[4];
          ldsm4(smem_u32(sk + swz(row, h * 4 + 2 * hf + (mi >> 1))), r[0], r[1], r[2], r[3]);
          #pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            uint32_t a[4] = {up_lo(r[2 * cc]), up_lo(r[2 * cc + 1]), up_hi(r[2 * cc]), up_hi(r[2 * cc + 1])};
            mma16(s[st], a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
          }
        }
      }
    }
    float mx0 = -1e30f, mx1 = -1e30f;
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
      if (newtile || nt < 64) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) { int r = st * 16 + g + ((e >> 1) << 3); if (r >= nt) s[st][e] = -INFINITY; }
      }
      mx0 = fmaxf(mx0, fmaxf(s[st][0], s[st][2]));
      mx1 = fmaxf(mx1, fmaxf(s[st][1], s[st][3]));
    }
    #pragma unroll
    for (int o2 = 4; o2 < 32; o2 <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2)); }
    const float mn0 = fmaxf(mq0, mx0), mn1 = fmaxf(mq1, mx1);
    const float c0 = ex2(mq0 - mn0), c1 = ex2(mq1 - mn1);
    mq0 = mn0; mq1 = mn1; lq0 *= c0; lq1 *= c1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { o1[i][0] *= c0; o1[i][1] *= c1; o1[i][2] *= c0; o1[i][3] *= c1; }
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
      s[st][0] = ex2(s[st][0] - mn0); s[st][1] = ex2(s[st][1] - mn1);
      s[st][2] = ex2(s[st][2] - mn0); s[st][3] = ex2(s[st][3] - mn1);
      lq0 += s[st][0] + s[st][2]; lq1 += s[st][1] + s[st][3];
    }
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
      if (st * 16 >= nt) break;
      uint32_t pb0 = movt(h2pack(s[st][0], s[st][1])), pb1 = movt(h2pack(s[st][2], s[st][3]));
      const int vrow = roff + st * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t r[4];
        ldsm4t(smem_u32(sv + swz(vrow, h * 4 + 2 * hf + (lane >> 4))), r[0], r[1], r[2], r[3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t e0 = __byte_perm(r[2 * cc], 0, 0x3120), e1 = __byte_perm(r[2 * cc + 1], 0, 0x3120);
          uint32_t a[4] = {up_lo(e0), up_hi(e0), up_lo(e1), up_hi(e1)};
          mma16(o1[2 * hf + cc], a, pb0, pb1);
        }
      }
    }
  };
  const int nh = (ntok + 31) / 32;
  if (is_last && ts == nh % NS) tile(nt_s, nt_s + 16 * 128, 1, true, 0);
  for (int vh = ts; vh < nh; vh += NS) {
    const int tl = vh >> 1;
    mb_wait0(bar0 + 8 * tl);
    const uint8_t* sk = stage + tl * 2 * TILE_BYTES;
    tile(sk, sk + TILE_BYTES, min(32, ntok - vh * 32), false, (vh & 1) * 32);
  }
  STAMP(4);
  #pragma unroll
  for (int o2 = 4; o2 < 32; o2 <<= 1) { lq0 += __shfl_xor_sync(0xffffffff, lq0, o2); lq1 += __shfl_xor_sync(0xffffffff, lq1, o2); }
  const int RPR = (16 + CL - 1) / CL, NSL = CL * NS;
  __nv_bfloat162 gv0 = __floats2bfloat162_rn(0.f, 0.f);
  if (warp < RPR && rk * RPR + warp < 16) {
    const int hr = rk * RPR + warp, qh = grp * 16 + (hr >> 3) * 8 + (hr & 7);
    gv0 = *(const __nv_bfloat162*)(p.qkv + (size_t)b * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + 2 * lane);
  }
  cl_wait();
  {
    const int sl = rk * NS + ts, NR = NSL * RPR;
    const float il0 = lq0 > 0.f ? 1.f / lq0 : 0.f, il1 = lq1 > 0.f ? 1.f / lq1 : 0.f;
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int hr = h * 8 + 2 * t + rr, owner = hr / RPR, row = sl * RPR + hr % RPR;
      const float il = rr ? il1 : il0;
      const uint32_t base = mapa(smem_u32(slot + row * 128), owner);
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(base + (16 * i + 2 * g) * 2), "r"(h2pack(o1[i][rr] * il, o1[i][2 + rr] * il)) : "memory");
      if (g == 0) st_cl2(mapa(smem_u32(slot + NR * 128 + row * 8), owner), rr ? mq1 : mq0, rr ? lq1 : lq0);
    }
  }
  STAMP(5);
  cl_sync();
  STAMP(6);
  {
    const int NR = NSL * RPR;
    const float2* mlb = (const float2*)(slot + NR * 128);
    float* red = (float*)stage;
    const int per = (NSL + NW - 1) / NW, q0 = warp * per, q1 = min(NSL, q0 + per);
    for (int ew = 0; ew < RPR; ++ew) {
      if (rk * RPR + ew >= 16) break;
      float M = -1e30f;
      for (int q = lane; q < NSL; q += 32) M = fmaxf(M, mlb[q * RPR + ew].x);
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
      float a0 = 0.f, a1 = 0.f, lw = 0.f;
      for (int q = q0; q < q1; ++q) {
        const float2 ml = mlb[q * RPR + ew];
        const float w = ex2(ml.x - M) * ml.y;
        const float2 ov = __half22float2(*(const __half2*)(slot + (q * RPR + ew) * 128 + 4 * lane));
        a0 += w * ov.x; a1 += w * ov.y; lw += w;
      }
      *(float2*)(red + (ew * NW + warp) * 66 + 2 * lane) = make_float2(a0, a1);
      if (lane == 0) red[(ew * NW + warp) * 66 + 64] = lw;
    }
  }
  __syncthreads();
  for (int ew = warp; ew < RPR; ew += NW) {
    const int hr = rk * RPR + ew;
    if (hr >= 16) break;
    const int qh = grp * 16 + (hr >> 3) * 8 + (hr & 7);
    __nv_bfloat162 gv = gv0;
    if (ew != warp) gv = *(const __nv_bfloat162*)(p.qkv + (size_t)b * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + 2 * lane);
    const float* red = (const float*)stage;
    float a0 = 0.f, a1 = 0.f, Ls = 0.f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) { const float2 v = *(const float2*)(red + (ew * NW + w) * 66 + 2 * lane); a0 += v.x; a1 += v.y; Ls += red[(ew * NW + w) * 66 + 64]; }
    float inv = vscale / Ls;
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
    float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
    *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
  }
  STAMP(7);
}


#define SK1F_SPLIT 0
#define SK1F_POLL 0
#define SK1F_SEPM 1
constexpr int SK8BM_CNT = 60928, SK8BM_CNT2 = 61184;
#define SK1F_PDL 1
__global__ void __launch_bounds__(256) sk8bm_kernel(Params p);
#define SK1F_LEAN 1
#define SK1F_RTQUAL __forceinline__
#define SK1F_WARM2 0
#define SK1F_ALLISS 1
#define SK1F_HT 1
#define SK1F_VALU 0
#define SK1F_LZ 1
#define SK1F_LM 1
#ifdef CUSCOPE_MAGIC
#define CS_TRP ((void*)&cuscope_tr_)
#define CS_TRBIND(trp) cuscope::Tracer& cuscope_tr_ = *(cuscope::Tracer*)(trp)
#else
#define CS_TRP nullptr
#define CS_TRBIND(trp)
#endif
__device__ SK1F_RTQUAL void sk1f_rowtail(const float* part, uint8_t* wsb, int* cntp, __nv_bfloat16* outp, uint32_t gvb,
                                          int CL, int RPR, int ew, int hr, int NCL, int ci, float vscale, int dry, int pstr,
                                          uint8_t* stg, void* trp = nullptr) {
  CS_TRBIND(trp);
  const int lane = threadIdx.x & 31;
  float2 ml = make_float2(-1e30f, 0.f);
  if (lane < CL) ml = *(const float2*)(part + (lane * RPR + ew) * 68 + 64);
  float M = ml.x;
  #pragma unroll
  for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
  const float w = lane < CL ? ex2(ml.x - M) : 0.f;
  float Ls = w * ml.y;
  #pragma unroll
  for (int o2 = 16; o2; o2 >>= 1) Ls += __shfl_xor_sync(0xffffffff, Ls, o2);
  float a0 = 0.f, a1 = 0.f;
  #pragma unroll 4
  for (int q = 0; q < CL; ++q) {
    const float wq = __shfl_sync(0xffffffff, w, q);
    const float2 o = *(const float2*)(part + (q * RPR + ew) * 68 + 2 * lane);
    a0 += wq * o.x; a1 += wq * o.y;
  }
  float Lf = Ls;
  if (SK1F_POLL && NCL > 1 && !dry) {
    if (ci != 0) {
      uint8_t* dst = wsb + (size_t)ci * pstr;
      const float il = Ls > 0.f ? 1.f / Ls : 0.f;
      *(uint32_t*)(dst + hr * 128 + lane * 4) = h2pack(a0 * il, a1 * il);
      if (lane == 0) *(float2*)(dst + 2048 + hr * 8) = make_float2(M, Ls);
      __syncwarp();
      if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cntp) : "memory");
      return;
    }
    if (lane == 0) {
      int c;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(cntp) : "memory"); } while (c < NCL - 1);
    }
    __syncwarp();
    const uint32_t sb = smem_u32(stg);
    #pragma unroll 1
    for (int q = 1 + (lane >> 3); q < NCL; q += 4)
      cp16(sb + q * 128 + (lane & 7) * 16, wsb + (size_t)q * pstr + hr * 128 + (lane & 7) * 16, true);
    cp_commit();
    const float2 mlq = lane == 0 ? make_float2(M, Ls) :
                       lane < NCL ? __ldcg((const float2*)(wsb + (size_t)lane * pstr + 2048 + hr * 8)) : make_float2(-1e30f, 0.f);
    float Mq = mlq.x;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) Mq = fmaxf(Mq, __shfl_xor_sync(0xffffffff, Mq, o2));
    const float wq = mlq.y > 0.f ? ex2(mlq.x - Mq) * mlq.y : 0.f;
    float Lq = wq;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) Lq += __shfl_xor_sync(0xffffffff, Lq, o2);
    const float w0 = ex2(M - Mq);
    a0 *= w0; a1 *= w0;
    cp_wait<0>();
    __syncwarp();
    #pragma unroll 1
    for (int q = 1; q < NCL; ++q) {
      const float wqq = __shfl_sync(0xffffffff, wq, q);
      const float2 f = __half22float2(*(const __half2*)(stg + q * 128 + lane * 4));
      a0 += wqq * f.x; a1 += wqq * f.y;
    }
    Lf = Lq;
    if (lane == 0) *cntp = 0;
  } else if (NCL > 1) {
    uint8_t* dst = wsb + (size_t)ci * pstr;
    const float il = Ls > 0.f ? 1.f / Ls : 0.f;
    if (!dry) CUSCOPE_MARK(14, ci);
    if (!dry) {
      *(uint32_t*)(dst + hr * 128 + lane * 4) = h2pack(a0 * il, a1 * il);
      if (lane == 0) *(float2*)(dst + 2048 + hr * 8) = make_float2(M, Ls);
    }
    __syncwarp();
    int old = NCL - 1;
    if (!dry) {
      if (lane == 0) asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cntp) : "memory");
      old = __shfl_sync(0xffffffff, old, 0);
    }
    if (!dry) CUSCOPE_MARK(15, old);
    if (old != NCL - 1) return;
    if (SK1F_LM) {
      __syncwarp();
      const uint32_t sb = smem_u32(stg);
      #pragma unroll 1
      for (int q = lane >> 3; q < NCL; q += 4)
        cp16(sb + q * 128 + (lane & 7) * 16, wsb + (size_t)q * pstr + hr * 128 + (lane & 7) * 16, true);
      cp_commit();
      const float2 mlq = lane < NCL ? __ldcg((const float2*)(wsb + (size_t)lane * pstr + 2048 + hr * 8)) : make_float2(-1e30f, 0.f);
      float Mq = mlq.x;
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) Mq = fmaxf(Mq, __shfl_xor_sync(0xffffffff, Mq, o2));
      const float wq = mlq.y > 0.f ? ex2(mlq.x - Mq) * mlq.y : 0.f;
      float Lq = wq;
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) Lq += __shfl_xor_sync(0xffffffff, Lq, o2);
      cp_wait<0>();
      __syncwarp();
      if (!dry) CUSCOPE_MARK(16, 0);
      a0 = 0.f; a1 = 0.f;
      #pragma unroll 4
      for (int q = 0; q < NCL; ++q) {
        const float wqq = __shfl_sync(0xffffffff, wq, q);
        const float2 f = __half22float2(*(const __half2*)(stg + q * 128 + lane * 4));
        a0 += wqq * f.x; a1 += wqq * f.y;
      }
      Lf = Lq;
    } else {
    if (!dry) __threadfence();
    const float2 mlq0 = __ldcg((const float2*)(wsb + (size_t)(lane < NCL ? lane : 0) * pstr + 2048 + hr * 8));
    uint32_t hv[32];
    #pragma unroll
    for (int q = 0; q < 32; ++q) hv[q] = __ldcg((const unsigned int*)(wsb + (size_t)(q < NCL ? q : 0) * pstr + hr * 128) + lane);
    const float2 mlq = lane < NCL ? mlq0 : make_float2(-1e30f, 0.f);
    float Mq = mlq.x;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) Mq = fmaxf(Mq, __shfl_xor_sync(0xffffffff, Mq, o2));
    const float wq = mlq.y > 0.f ? ex2(mlq.x - Mq) * mlq.y : 0.f;
    float Lq = wq;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) Lq += __shfl_xor_sync(0xffffffff, Lq, o2);
    a0 = 0.f; a1 = 0.f;
    #pragma unroll
    for (int q = 0; q < 32; ++q) { const float wqq = __shfl_sync(0xffffffff, wq, q); const float2 f = __half22float2(*(__half2*)&hv[q]); a0 += wqq * f.x; a1 += wqq * f.y; }
    Lf = Lq;
    }
  }
  const float inv = vscale / Lf;
  a0 *= inv; a1 *= inv;
  float ss = a0 * a0 + a1 * a1;
  #pragma unroll
  for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
  const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162 gv = *(const __nv_bfloat162*)&gvb;
  const float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
  const __nv_bfloat162 r = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
  if (!dry) {
    *(__nv_bfloat162*)(outp + 2 * lane) = r;
    if (!SK1F_POLL && NCL > 1 && lane == 0) *cntp = 0;
  }
}

template <int NW, bool LEAN = false>
__global__ void __launch_bounds__(NW * 32, 2) sk1f_kernel(Params p) {
  using C = SkfCfg;
  constexpr int NT = NW * 32, NS = NW / 2;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int CL = LEAN ? 16 : (int)cl_size(), rk = cl_rank(), NCL = max(1, p.flat);
  int cid, b, ci;
  if (LEAN) { cid = blockIdx.x >> 4; b = 0; ci = cid; while (ci >= NCL) { ci -= NCL; ++b; } }
  else { cid = blockIdx.x / CL; b = cid / NCL; ci = cid % NCL; }
  const int grp = blockIdx.y;
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  const int maxt = p.minch;
  uint8_t* stage = smem;
  uint8_t* ex = smem + maxt * 2 * TILE_BYTES;
  uint8_t* qs = ex + C::Q;
  uint8_t* nt_s = ex + C::NEW;
  int* idx = (int*)(ex + C::IDX);
  float* part = (float*)(ex + C::PART);
  const uint32_t bar0 = smem_u32(ex + C::BAR);
  CUSCOPE_INIT();
  CUSCOPE_BEGIN(1);
  STAMP(0);
  CUSCOPE_MARK(11, 0);
  const uint32_t pmbar = bar0 + 56;
  const int RPR = 16 / CL;
  if (tid == 0) {
    for (int i = 0; i < maxt; ++i) mb_init(bar0 + 8 * i, (p.window || (LEAN && SK1F_ALLISS && maxt != 4)) ? NT : 64);
    mb_init(pmbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(pmbar), "r"(CL * RPR * 66 * 4) : "memory");
  }
  const bool sepm = !LEAN && SK1F_SEPM && p.amode;
  if (!sepm) cl_arrive_relaxed();
  if (sepm) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // g4: sk8bm (L = 1) resident early, one per freed SM
  uint8_t* gsm1 = ex + C::GATE;
  if (NCL > 1 && !sepm) {
    for (int i = tid; i < 128; i += NT) cp16(smem_u32(gsm1 + i * 16), (const uint8_t*)(p.qkv + (size_t)b * qkvW + (HQ + 2 * HKV) * 64 + grp * 16 * 64) + i * 16, true);
    cp_commit();
  }
  const bool is_last_e = (ci == NCL - 1) && (rk == CL - 1);
  const int nrows = 16 + (is_last_e ? 4 : 0);
  constexpr int XK = (160 + NT - 1) / NT;
  uint4 xra[XK]; int64_t crow = __ldg(p.cache_loc + b);
  #pragma unroll
  for (int kx = 0; kx < XK; ++kx) {
    const int xr_ = (tid + kx * NT) >> 3, xc_ = tid & 7;
    xra[kx] = make_uint4(0, 0, 0, 0);
    if (xr_ < nrows) {
      int col;
      if (xr_ < 16) col = (grp * 16 + xr_) * 64;
      else { int rr = xr_ - 16; col = ((1 + (rr >> 1)) == 1 ? HQ : HQ + HKV) * 64 + (grp * 2 + (rr & 1)) * 64; }
      xra[kx] = __ldg((const uint4*)(p.qkv + (size_t)b * qkvW + col + 8 * xc_));
    }
  }
  const int seq = __ldg(p.seq_lens + b);
  const int* ptab = p.page_table + (size_t)b * p.pts;
  const int sts = tid >> 6, r0 = (tid & 63) >> 3, chh = tid & 7;
  int lo = 0, hi = 0;
  int e0[8], e1[8];
  int ent0 = 0, ent1 = 0;
  const int whL = (tid >> 5) & 1, rqL = lane >> 3;
  const bool allis = LEAN && SK1F_ALLISS && maxt != 4;
  if (LEAN) {
    const int capc = p.pts;
    const int cper = (capc + NCL - 1) / NCL, clo = min(capc, ci * cper), chi = min(capc, clo + cper);
    const int TPC = (chi - clo + 15) >> 4;
    lo = min(chi, clo + rk * TPC); hi = min(chi, lo + TPC);
    const int ntc = hi - lo;
    if (allis) {
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int j = lane + 32 * u, tl = j >> 3, kk = tl * TILE + 32 * ((j >> 2) & 1) + 4 * warp + (j & 3);
        const int e = (tl < maxt && kk < ntc) ? __ldg(ptab + lo + kk) : 0;
        if (u == 0) ent0 = e; else ent1 = e;
      }
    } else {
    const int ka = sts * TILE + 32 * whL + lane, kb = ka + NS * TILE;
    if (ka < ntc) ent0 = __ldg(ptab + lo + ka);
    if (kb < ntc) ent1 = __ldg(ptab + lo + kb);
    }
  } else if (!p.window) {
    const int capc = p.pts * p.page;
    const int cper = (capc + NCL - 1) / NCL, clo = min(capc, ci * cper), chi = min(capc, clo + cper);
    const int TPC = (chi - clo + CL - 1) / CL;
    lo = min(chi, clo + rk * TPC); hi = min(chi, lo + TPC);
    const int ntc = hi - lo;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int ka = sts * TILE + r0 + 8 * q, kb = (sts + NS) * TILE + r0 + 8 * q;
      e0[q] = ka < ntc ? __ldg(ptab + (p.page == 1 ? lo + ka : (lo + ka) / p.page)) : 0;
      e1[q] = kb < ntc ? __ldg(ptab + (p.page == 1 ? lo + kb : (lo + kb) / p.page)) : 0;
    }
  }
  const int n = (!LEAN && p.window) ? min(seq, p.window - 1) : seq, start = seq - n;
  if (!LEAN && p.window) {
    const int TPC = ((p.window + CL - 1) / CL + TILE - 1) / TILE * TILE;
    lo = min(n, rk * TPC); hi = min(n, lo + TPC);
  } else {
    hi = min(hi, n); lo = min(lo, hi);
  }
  CUSCOPE_MARK(12, seq & 0x3FFF);
  const int ntok = hi - lo, ntl = (ntok + TILE - 1) / TILE;
  const bool is_last = (ci == NCL - 1) && (rk == CL - 1);
  auto pte8 = [&](int tl, int* e) {
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int kk = tl * TILE + r0 + 8 * q;
      e[q] = 0;
      if (tl < ntl && kk < ntok) { int pos = start + lo + kk; e[q] = __ldg(ptab + (p.page == 1 ? pos : pos / p.page)); }
    }
  };
  const uint8_t* kbase = p.kc + grp * 128;
  const uint8_t* vbase = p.vc + grp * 128;
  const bool ring = maxt == 4;
  auto slot = [&](int tl) { return ring ? (tl & 3) : tl; };
  auto issueL = [&](int tl, int ent) {
    uint8_t* sk = stage + slot(tl) * 2 * TILE_BYTES;
    uint8_t* sv = sk + TILE_BYTES;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int tk = 32 * whL + rqL + 4 * q, kk = tl * TILE + tk;
      const int row = __shfl_sync(0xffffffff, ent, rqL + 4 * q);
      const bool v = kk < ntok;
      const size_t off = (size_t)(v ? row : 0) * rowB + chh * 16;
      cp16(smem_u32(sk + swz(tk, chh)), kbase + off, v);
      cp16(smem_u32(sv + swz(tk, chh)), vbase + off, v);
    }
    cp_mb_arrive(bar0 + 8 * slot(tl));
  };
  auto entL = [&](int tl) {
    const int kk = tl * TILE + 32 * whL + lane;
    return (tl < ntl && kk < ntok) ? __ldg(ptab + lo + kk) : 0;
  };
  auto issue = [&](int tl, const int* e) {
    uint8_t* sk = stage + slot(tl) * 2 * TILE_BYTES;
    uint8_t* sv = sk + TILE_BYTES;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int tk = r0 + 8 * q, kk = tl * TILE + tk;
      const bool v = kk < ntok;
      int row = 0;
      if (v) { row = e[q]; if (p.page != 1) row = row * p.page + (start + lo + kk) % p.page; }
      const size_t off = (size_t)row * rowB + chh * 16;
      cp16(smem_u32(sk + swz(tk, chh)), kbase + off, v);
      cp16(smem_u32(sv + swz(tk, chh)), vbase + off, v);
    }
    cp_mb_arrive(bar0 + 8 * slot(tl));
  };
  constexpr int CPT = TILE * 8 / NT, MAXE = 4 * CPT;
  int pe[MAXE];
  if (!LEAN && p.window) {
    #pragma unroll
    for (int e = 0; e < MAXE; ++e) {
      const int tl = e / CPT, kk = tl * TILE + (tid >> 3) + (e % CPT) * (NT / 8);
      pe[e] = 0;
      if (tl < maxt && kk < ntok) { int pos = start + lo + kk; pe[e] = __ldg(ptab + (p.page == 1 ? pos : pos / p.page)); }
    }
  }
  if (!LEAN && p.window) {
    const int ch = tid & 7;
    #pragma unroll
    for (int tl = 0; tl < MAXE / CPT; ++tl) {
      if (tl >= ntl) break;
      uint8_t* sk = stage + tl * 2 * TILE_BYTES;
      uint8_t* sv = sk + TILE_BYTES;
      #pragma unroll
      for (int c = 0; c < CPT; ++c) {
        const int tk = (tid >> 3) + c * (NT / 8), kk = tl * TILE + tk;
        const bool v = kk < ntok;
        int row = 0;
        if (v) { row = pe[tl * CPT + c]; if (p.page != 1) row = row * p.page + (start + lo + kk) % p.page; }
        const size_t off = (size_t)row * rowB + ch * 16;
        cp16(smem_u32(sk + swz(tk, ch)), kbase + off, v);
        cp16(smem_u32(sv + swz(tk, ch)), vbase + off, v);
      }
      cp_mb_arrive(bar0 + 8 * tl);
    }
  } else {
    if (allis) {
      CUSCOPE_MARK(13, ent0 & 0x3FFF);
      #pragma unroll
      for (int tl = 0; tl < 6; ++tl) {
        if (tl >= ntl) break;
        uint8_t* sk = stage + tl * 2 * TILE_BYTES;
        uint8_t* sv = sk + TILE_BYTES;
        #pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          const int j = 8 * tl + 4 * pp + (lane >> 3);
          const int row = __shfl_sync(0xffffffff, j < 32 ? ent0 : ent1, j & 31);
          const int tk = 32 * pp + 4 * warp + (lane >> 3), kk = tl * TILE + tk;
          const bool v = kk < ntok;
          const size_t off = (size_t)(v ? row : 0) * rowB + chh * 16;
          cp16(smem_u32(sk + swz(tk, chh)), kbase + off, v);
          cp16(smem_u32(sv + swz(tk, chh)), vbase + off, v);
        }
        cp_mb_arrive(bar0 + 8 * tl);
      }
    } else if (LEAN) {
      CUSCOPE_MARK(13, ent0 & 0x3FFF);
      if (sts < ntl) issueL(sts, ent0);
      if (sts + NS < ntl && sts + NS < maxt) issueL(sts + NS, ent1);
    } else {
    CUSCOPE_MARK(13, e0[0] & 0x3FFF);
    if (sts < ntl) issue(sts, e0);
    if (!SK1F_SPLIT && sts + NS < ntl && sts + NS < maxt) issue(sts + NS, e1);
    }
  }
  STAMP(2);
  CUSCOPE_END(1);
  CUSCOPE_BEGIN(2);
  #pragma unroll
  for (int kx = 0; kx < XK; ++kx) {
    const int x_r = (tid + kx * NT) >> 3, x_c8 = tid & 7;
    int x_kind = 0, x_hl = x_r;
    if (x_r >= 16) { int rr = x_r - 16; x_kind = 1 + (rr >> 1); x_hl = rr & 1; }
    const uint4 xr = xra[kx];
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
    #pragma unroll
    for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    if (x_r < nrows) {
      if (x_kind < 2) {
        float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= rs;
        if (p.inv_freq) {
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            float ang = __fmul_rn((float)seq, p.inv_freq[4 * x_c8 + q]);
            double ad = (double)ang;
            double kq = rint(ad * 0.15915494309189535);
            float ra = (float)fma(-kq, 6.283185307179586, ad);
            float sn, cs; __sincosf(ra, &sn, &cs);
            float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
            x[2 * q] = y0; x[2 * q + 1] = y1;
          }
        }
      }
      if (x_kind == 0) {
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= sl2;
        int h = x_hl >> 3, R = x_hl & 7;
        *(uint4*)(qs + ((h * 8 + R) * 64 + 8 * x_c8) * 2) = make_uint4(h2pack(x[0], x[1]), h2pack(x[2], x[3]), h2pack(x[4], x[5]), h2pack(x[6], x[7]));
      } else {
        float sc = 1.f / (x_kind == 1 ? kscale : vscale);
        uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
        uint8_t* dst = nt_s + (x_kind == 2 ? 16 * 128 : 0);
        int byte = x_hl * 64 + 8 * x_c8;
        *(uint2*)(dst + swz(0, byte >> 4) + (byte & 15)) = v;
        *(uint2*)((x_kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + x_hl) * 64 + 8 * x_c8) = v;
      }
    }
  }
  if (is_last) for (int i = tid; i < 2 * 15 * 32; i += NT) {
    int kv = i / (15 * 32), rem = i % (15 * 32);
    *(uint32_t*)(nt_s + kv * 16 * 128 + (1 + rem / 32) * 128 + (rem % 32) * 4) = 0u;
  }
  __syncthreads();
  if (SK1F_SPLIT && !p.window && sts + NS < ntl && sts + NS < maxt) issue(sts + NS, e1);
  STAMP(3);
  const int G = gridDim.y;
  uint8_t* wsb = (uint8_t*)p.ws + (size_t)((b * G + grp) * NCL) * 2176;
  int* cntp = p.cnt + 53248 + ((b * G + grp) * 16 + rk * RPR + warp) * 32;
  CUSCOPE_END(2);
  CUSCOPE_BEGIN(3);
  const int h = warp & 1, ts = warp >> 1;
  uint32_t qb[4][2];
  {
    const uint8_t* qh = qs + (h * 8 + g) * 128;
    #pragma unroll
    for (int c = 0; c < 4; ++c) { qb[c][0] = *(const uint32_t*)(qh + (16 * c + 4 * t) * 2); qb[c][1] = *(const uint32_t*)(qh + (16 * c + 4 * t + 2) * 2); }
  }
  float o1[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) o1[i][0] = o1[i][1] = o1[i][2] = o1[i][3] = 0.f;
  float mq0 = -1e30f, mq1 = -1e30f, lq0 = 0.f, lq1 = 0.f;
  auto tile = [&](const uint8_t* sk, const uint8_t* sv, int nt, bool newtile, int roff) {
    float s[4][4];
    const int mi = lane >> 3;
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
      s[st][0] = s[st][1] = s[st][2] = s[st][3] = 0.f;
      if (st * 16 < nt) {
        const int row = roff + st * 16 + (mi & 1) * 8 + (lane & 7);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t r[4];
          ldsm4(smem_u32(sk + swz(row, h * 4 + 2 * hf + (mi >> 1))), r[0], r[1], r[2], r[3]);
          #pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            uint32_t a[4] = {up_lo(r[2 * cc]), up_lo(r[2 * cc + 1]), up_hi(r[2 * cc]), up_hi(r[2 * cc + 1])};
            mma16(s[st], a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
          }
        }
      }
    }
    float mx0 = -1e30f, mx1 = -1e30f;
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
      if (newtile || nt < 64) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) { int r = st * 16 + g + ((e >> 1) << 3); if (r >= nt) s[st][e] = -INFINITY; }
      }
      mx0 = fmaxf(mx0, fmaxf(s[st][0], s[st][2]));
      mx1 = fmaxf(mx1, fmaxf(s[st][1], s[st][3]));
    }
    #pragma unroll
    for (int o2 = 4; o2 < 32; o2 <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2)); }
    const float mn0 = fmaxf(mq0, mx0), mn1 = fmaxf(mq1, mx1);
    const float c0 = ex2(mq0 - mn0), c1 = ex2(mq1 - mn1);
    mq0 = mn0; mq1 = mn1; lq0 *= c0; lq1 *= c1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { o1[i][0] *= c0; o1[i][1] *= c1; o1[i][2] *= c0; o1[i][3] *= c1; }
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
      s[st][0] = ex2(s[st][0] - mn0); s[st][1] = ex2(s[st][1] - mn1);
      s[st][2] = ex2(s[st][2] - mn0); s[st][3] = ex2(s[st][3] - mn1);
      lq0 += s[st][0] + s[st][2]; lq1 += s[st][1] + s[st][3];
    }
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
      if (st * 16 >= nt) break;
      uint32_t pb0 = movt(h2pack(s[st][0], s[st][1])), pb1 = movt(h2pack(s[st][2], s[st][3]));
      const int vrow = roff + st * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t r[4];
        ldsm4t(smem_u32(sv + swz(vrow, h * 4 + 2 * hf + (lane >> 4))), r[0], r[1], r[2], r[3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t e0 = __byte_perm(r[2 * cc], 0, 0x3120), e1 = __byte_perm(r[2 * cc + 1], 0, 0x3120);
          uint32_t a[4] = {up_lo(e0), up_hi(e0), up_lo(e1), up_hi(e1)};
          mma16(o1[2 * hf + cc], a, pb0, pb1);
        }
      }
    }
  };

  const uint32_t hrow = (uint32_t)((((lane >> 3) & 1) * 8 + (lane & 7)) * 128);
  const uint32_t hoff0 = hrow + (uint32_t)(((h * 4 + (lane >> 4)) ^ (lane & 7)) << 4);
  const uint32_t hoff1 = hrow + (uint32_t)(((h * 4 + 2 + (lane >> 4)) ^ (lane & 7)) << 4);
  const bool vmode = SK1F_HT && SK1F_VALU && allis;
  auto htile = [&](uint32_t kb, uint32_t vb, int nt, bool one) {
    float s[2][4];
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
      s[st][0] = s[st][1] = s[st][2] = s[st][3] = 0.f;
      if (st == 1 && one) break;
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t r[4];
        ldsm4(kb + st * 2048 + (hf ? hoff1 : hoff0), r[0], r[1], r[2], r[3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t a[4];
          if (SK1F_VALU) { a[0] = e8b02(r[2 * cc]); a[1] = e8b02(r[2 * cc + 1]); a[2] = e8b13(r[2 * cc]); a[3] = e8b13(r[2 * cc + 1]); }
          else { a[0] = up_lo1(r[2 * cc]); a[1] = up_lo1(r[2 * cc + 1]); a[2] = up_hi1(r[2 * cc]); a[3] = up_hi1(r[2 * cc + 1]); }
          mma16(s[st], a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
        }
      }
    }
    if (nt < 32) {
      #pragma unroll
      for (int st = 0; st < 2; ++st) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) { const int r = st * 16 + g + ((e >> 1) << 3); if (r >= nt) s[st][e] = -INFINITY; }
      }
    }
    float mx0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
    float mx1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
    #pragma unroll
    for (int o2 = 4; o2 < 32; o2 <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2)); }
    if (!SK1F_LZ || __any_sync(0xffffffff, (mx0 > mq0) | (mx1 > mq1))) {
      const float mn0 = fmaxf(mq0, mx0), mn1 = fmaxf(mq1, mx1);
      const float c0 = ex2(mq0 - mn0), c1 = ex2(mq1 - mn1);
      mq0 = mn0; mq1 = mn1; lq0 *= c0; lq1 *= c1;
      #pragma unroll
      for (int i = 0; i < 4; ++i) { o1[i][0] *= c0; o1[i][1] *= c1; o1[i][2] *= c0; o1[i][3] *= c1; }
    }
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
      s[st][0] = ex2(s[st][0] - mq0); s[st][1] = ex2(s[st][1] - mq1);
      s[st][2] = ex2(s[st][2] - mq0); s[st][3] = ex2(s[st][3] - mq1);
      lq0 += s[st][0] + s[st][2]; lq1 += s[st][1] + s[st][3];
    }
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
      if (st == 1 && one) break;
      const uint32_t pb0 = movt(h2pack(s[st][0], s[st][1])), pb1 = movt(h2pack(s[st][2], s[st][3]));
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t r[4];
        ldsm4t(vb + st * 2048 + (hf ? hoff1 : hoff0), r[0], r[1], r[2], r[3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t a[4];
          if (SK1F_VALU) { a[0] = e8b02(r[2 * cc]); a[1] = e8b13(r[2 * cc]); a[2] = e8b02(r[2 * cc + 1]); a[3] = e8b13(r[2 * cc + 1]); }
          else {
            const uint32_t e0 = __byte_perm(r[2 * cc], 0, 0x3120), e1 = __byte_perm(r[2 * cc + 1], 0, 0x3120);
            a[0] = up_lo1(e0); a[1] = up_hi1(e0); a[2] = up_lo1(e1); a[3] = up_hi1(e1);
          }
          mma16(o1[2 * hf + cc], a, pb0, pb1);
        }
      }
    }
  };
  if (vmode) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t x = qb[c][0], y = qb[c][1];
      qb[c][0] = hmul2s(__byte_perm(x, y, 0x5410), 0x5C005C00u); qb[c][1] = hmul2s(__byte_perm(x, y, 0x7632), 0x5C005C00u);
    }
  }
  const float vso = vmode ? 256.f * vscale : vscale;
  if (allis) {
    if (SK1F_WARM2 && warp == NW - 1 && NCL > 1)
      sk1f_rowtail(part, (uint8_t*)p.ws, p.cnt, p.out, 0u, CL, RPR, 0, 0, NCL, 0, vscale, 1, 2176, (uint8_t*)part);
    #pragma unroll 1
    for (int hx = ts; hx < 2 * ntl; hx += NS) {
      const int tl = hx >> 1, roff = 32 * (hx & 1), nt = min(32, ntok - tl * TILE - roff);
      if (nt <= 0) break;
      CUSCOPE_MARK(8, hx);
      mb_waitp(bar0 + 8 * tl, 0);
      CUSCOPE_MARK(9, hx);
      const uint8_t* sk = stage + tl * 2 * TILE_BYTES;
      if (SK1F_HT) htile(smem_u32(sk) + roff * 128, smem_u32(sk) + TILE_BYTES + roff * 128, nt, false); else tile(sk, sk + TILE_BYTES, nt, false, roff);
      CUSCOPE_MARK(10, hx);
    }
  } else
  for (int tl = ts; tl < ntl; tl += NS) {
    int en[8], enL = 0;
    if (ring) { if (LEAN) enL = entL(tl + 4); else pte8(tl + 4, en); }
    CUSCOPE_MARK(8, tl);
    mb_waitp(bar0 + 8 * slot(tl), ring ? ((tl >> 2) & 1) : 0);
    CUSCOPE_MARK(9, tl);
    const uint8_t* sk = stage + slot(tl) * 2 * TILE_BYTES;
    tile(sk, sk + TILE_BYTES, min(TILE, ntok - tl * TILE), false, 0);
    CUSCOPE_MARK(10, tl);
    if (ring && tl + 4 < ntl) {
      asm volatile("bar.sync %0, 64;\n" :: "r"(1 + ts) : "memory");
      if (LEAN) issueL(tl + 4, enL); else issue(tl + 4, en);
    }
  }
  if (WARM_TAIL && !p.window && warp >= 4 && warp < 4 + RPR)
    sk1f_rowtail(part, (uint8_t*)p.qkv, cntp, p.out, 0u, CL, RPR, warp - 4, rk * RPR + warp - 4, NCL, 0, vscale, 1, 0, stage + 18432 + (warp - 4) * 4096);
  if (is_last && ts == NS - 1) { if (vmode) htile(smem_u32(nt_s), smem_u32(nt_s) + 16 * 128, 1, true); else tile(nt_s, nt_s + 16 * 128, 1, true, 0); }
  STAMP(4);
  CUSCOPE_END(3);
  CUSCOPE_BEGIN(4);
  #pragma unroll
  for (int o2 = 4; o2 < 32; o2 <<= 1) { lq0 += __shfl_xor_sync(0xffffffff, lq0, o2); lq1 += __shfl_xor_sync(0xffffffff, lq1, o2); }
  __syncthreads();
  float* red = (float*)stage;
  {
    float* rb = red + ((ts * 2 + h) * 8) * 68;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      *(float2*)(rb + (2 * t) * 68 + 16 * i + 2 * g) = make_float2(o1[i][0], o1[i][2]);
      *(float2*)(rb + (2 * t + 1) * 68 + 16 * i + 2 * g) = make_float2(o1[i][1], o1[i][3]);
    }
    if (g == 0) { *(float2*)(rb + (2 * t) * 68 + 64) = make_float2(mq0, lq0); *(float2*)(rb + (2 * t + 1) * 68 + 64) = make_float2(mq1, lq1); }
  }
  float* wts = red + NS * 16 * 68;
  __nv_bfloat162 gv0 = __floats2bfloat162_rn(0.f, 0.f);
  if (warp < RPR) {
    const int hr = rk * RPR + warp, qh = grp * 16 + (hr >> 3) * 8 + (hr & 7);
    gv0 = *(const __nv_bfloat162*)(p.qkv + (size_t)b * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + 2 * lane);
  }
  __syncthreads();
  if (tid < 16) {
    float M = -1e30f;
    #pragma unroll
    for (int q = 0; q < NS; ++q) M = fmaxf(M, red[(q * 16 + tid) * 68 + 64]);
    float Ls = 0.f;
    #pragma unroll
    for (int q = 0; q < NS; ++q) { const float f = ex2(red[(q * 16 + tid) * 68 + 64] - M); wts[tid * NS + q] = f; Ls += f * red[(q * 16 + tid) * 68 + 65]; }
    wts[16 * NS + 2 * tid] = M; wts[16 * NS + 2 * tid + 1] = Ls;
  }
  __syncthreads();
  if (sepm) {
    uint8_t* dst = (uint8_t*)p.ws + ((size_t)(b * G + grp) * NCL + ci) * 2176;
    if (NT == 256) {
      const int hr = tid >> 4, q4 = tid & 15;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      #pragma unroll
      for (int q = 0; q < NS; ++q) {
        const float f = wts[hr * NS + q];
        const float4 o = *(const float4*)(red + (q * 16 + hr) * 68 + 4 * q4);
        acc.x += f * o.x; acc.y += f * o.y; acc.z += f * o.z; acc.w += f * o.w;
      }
      const float Ls = wts[16 * NS + 2 * hr + 1], il = Ls > 0.f ? __frcp_rn(Ls) : 0.f;
      *(uint2*)(dst + hr * 128 + q4 * 8) = make_uint2(h2pack(acc.x * il, acc.y * il), h2pack(acc.z * il, acc.w * il));
      if (q4 == 0) *(float2*)(dst + 2048 + hr * 8) = make_float2(wts[16 * NS + 2 * hr], Ls);
    }
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    CUSCOPE_END(4);
    CUSCOPE_FINISH();
    return;
  }
  STAMP(5);
  CUSCOPE_END(4);
  CUSCOPE_BEGIN(5);
  cl_wait();
  for (int i = tid; i < 16 * 17; i += NT) {
    const int hr = i / 17, q4 = i % 17, owner = hr / RPR;
    const uint32_t rb_ = smem_u32(part + (rk * RPR + (hr % RPR)) * 68);
    const uint32_t rmb = mapa(pmbar, owner);
    if (q4 < 16) {
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      #pragma unroll
      for (int q = 0; q < NS; ++q) {
        const float f = wts[hr * NS + q];
        const float4 o = *(const float4*)(red + (q * 16 + hr) * 68 + 4 * q4);
        acc.x += f * o.x; acc.y += f * o.y; acc.z += f * o.z; acc.w += f * o.w;
      }
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                   :: "r"(mapa(rb_ + 16 * q4, owner)), "f"(acc.x), "f"(acc.y), "f"(acc.z), "f"(acc.w), "r"(rmb) : "memory");
    } else {
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                   :: "r"(mapa(rb_ + 64 * 4, owner)), "f"(wts[16 * NS + 2 * hr]), "f"(wts[16 * NS + 2 * hr + 1]), "r"(rmb) : "memory");
    }
  }
  mb_waitp(pmbar, 0);
  STAMP(6);
  CUSCOPE_END(5);
  CUSCOPE_BEGIN(6);
  if (warp < RPR) {
    const int hr = rk * RPR + warp, qh = grp * 16 + (hr >> 3) * 8 + (hr & 7);
    CUSCOPE_BEGIN(7);
    sk1f_rowtail(part, wsb, cntp, p.out + (size_t)b * HQ * 64 + qh * 64, *(const uint32_t*)&gv0, CL, RPR, warp, hr, NCL, ci, vso, 0, 2176, stage + 18432 + warp * 4096, CS_TRP);
    CUSCOPE_END(7);
  }
  CUSCOPE_END(6);
  STAMP(7);
  CUSCOPE_FINISH();
}

#if N1_D
int64_t sk_clusters8(int64_t cl, int64_t maxt) {
  cudaFuncSetAttribute(sk1f_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, SkfCfg::smem(8));
  cudaFuncSetAttribute(sk1f_kernel<8>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cl * 64, 1); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = SkfCfg::smem(maxt);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  int n = 0;
  cudaOccupancyMaxActiveClusters(&n, sk1f_kernel<8>, &cfg);
  return n;
}
#endif

#if N1_D
int64_t sk_clusters(int64_t cl, int64_t maxt) {
  cudaFuncSetAttribute(sk1_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, SkCfg::smem(8));
  cudaFuncSetAttribute(sk1_kernel<4>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cl * 64, 1); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = SkCfg::smem(maxt);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  int n = 0;
  cudaOccupancyMaxActiveClusters(&n, sk1_kernel<4>, &cfg);
  return n;
}
#endif


#if N1_D
void attn_sk(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
             int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t cl,
             double qk_factor, double sm_scale, torch::Tensor dbg, int64_t nw) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = invf.numel() ? invf.data_ptr<float>() : nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = L;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(sk1_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, SkCfg::smem(8));
               cudaFuncSetAttribute(sk1_kernel<8>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
               cudaFuncSetAttribute(sk1_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, SkCfg::smem(8));
               cudaFuncSetAttribute(sk1_kernel<4>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }
  const int maxt = (((window + cl - 1) / cl) + TILE - 1) / TILE;
  p.minch = maxt;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * cl, HKV / 2); cfg.blockDim = dim3(nw * 32); cfg.dynamicSmemBytes = SkCfg::smem(maxt, cl, nw);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  if (nw == 4) cudaLaunchKernelEx(&cfg, sk1_kernel<4>, p); else cudaLaunchKernelEx(&cfg, sk1_kernel<8>, p);
}
#endif


#if N1_D
void attn_sk1f(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
             int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t cl,
             double qk_factor, double sm_scale, torch::Tensor dbg, int64_t nw, int64_t ncl, torch::Tensor ws, torch::Tensor cnt) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.flat = ncl; p.ws = ws.numel() ? ws.data_ptr<float>() : nullptr; p.cnt = cnt.data_ptr<int>();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = invf.numel() ? invf.data_ptr<float>() : nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = L;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(sk1f_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, SkfCfg::smem(8));
               cudaFuncSetAttribute(sk1f_kernel<8>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
               cudaFuncSetAttribute(sk1f_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, SkfCfg::smem(8));
               cudaFuncSetAttribute(sk1f_kernel<4>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
               cudaFuncSetAttribute(sk1f_kernel<8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SkfCfg::smem(8));
               cudaFuncSetAttribute(sk1f_kernel<8, true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }
  int maxt = window ? (((window + cl - 1) / cl) + TILE - 1) / TILE : 4;
  if (!window) { const long long tpc = ((long long)pt.size(1) * page + (long long)ncl * cl - 1) / ((long long)ncl * cl); const int mt = (int)((tpc + TILE - 1) / TILE); if (mt <= 6) maxt = max(mt, 2); }
  p.minch = maxt;
  cudaLaunchConfig_t cfg = {};
  const bool sepm = SK1F_SEPM && cl == 1 && nw == 8 && !window;
  p.amode = sepm ? 1 : 0;
  cfg.gridDim = dim3(B * ncl * cl, HKV / 2); cfg.blockDim = dim3(nw * 32); cfg.dynamicSmemBytes = SkfCfg::smem(maxt);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = sepm ? 0 : 1;
  const bool lean = SK1F_LEAN && page == 1 && !window && nw == 8 && cl == 16 && !sepm;
  if (lean) cudaLaunchKernelEx(&cfg, sk1f_kernel<8, true>, p);
  else if (nw == 4) cudaLaunchKernelEx(&cfg, sk1f_kernel<4>, p); else cudaLaunchKernelEx(&cfg, sk1f_kernel<8>, p);
  if (sepm) {
    static bool init2 = false;
    if (!init2) { cudaFuncSetAttribute(sk8bm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, G4_SK1F_EARLY ? G4_SK8BM_SMEM : 288 * 128); init2 = true; }
    cudaLaunchConfig_t c2 = {};
    c2.gridDim = dim3(16, B * (HKV / 2)); c2.blockDim = dim3(256); c2.stream = cfg.stream;
    c2.dynamicSmemBytes = G4_SK1F_EARLY ? ((int)ncl * 128 > G4_SK8BM_SMEM ? (int)ncl * 128 : G4_SK8BM_SMEM) : (int)ncl * 128;
    cudaLaunchAttribute a2[1];
    a2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a2[0].val.programmaticStreamSerializationAllowed = SK1F_PDL;
    c2.attrs = a2; c2.numAttrs = 1;
    Params pm = p; pm.L_ = 1; pm.sm_scale = 1.f;
    cudaLaunchKernelEx(&c2, sk8bm_kernel, pm);
  }
}
#endif



#define VS3_RS 0
#define SK8_RS(nwg) ((nwg) >= 4 ? (VS3_RS ? 16 : 8) : ((nwg) == 2 && VS3_RS ? 8 : 4))
DEV uint4 vs3_cv(uint32_t a, uint32_t b) {
  return make_uint4(up_lo(a), up_hi(a), up_lo(b), up_hi(b));
}
#define VS3_LEAN 1
DEV int j1_ldg(const int* a) { int v; asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(a)); return v; }   // j1: plain (L1 path) load
DEV uint32_t vs3_clid() { uint32_t r; asm("mov.u32 %0, %%clusterid.x;" : "=r"(r)); return r; }
DEV int vs3_cdiv(int x, int cl) {
  return cl == 16 ? (x + 15) >> 4 : cl == 2 ? (x + 1) >> 1 : cl == 3 ? (x + 2) / 3 : cl == 4 ? (x + 3) >> 2 : cl == 8 ? (x + 7) >> 3 : (x + cl - 1) / cl;
}
#define VS3_PRO 1
#define VS3_SP 0
#define VS4_SPL 1
#define VS4_NE 0
#define VS4_SG 1
#define VS4_F16 0
#define VS4_CC 1
#ifndef U4_PM
#define U4_PM 0
#endif
#define U4_SK 0
#define U4_NB2 0
#define U4_PI 0
#define U4_XW 0
#define U4_XMB 1
#define U4XW_ON(nwg, pg1) (U4_XW && VS4_SPL && VS4_CC && (pg1) && (nwg) == 2 && !VS4_FW)
#define VS4_FW 0
#define VS4_DPS 1
#define VS4_DP 0
#define VS3_DP 0
#define VS3_ER 1
#define VS3_H 1
DEV void vs3_hss(uint32_t (&d)[8][2], uint64_t adesc, uint64_t desc, int accum) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
    "%16, %17, p, 1, 1;\n}\n"
    : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]),
      "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1]), "+r"(d[7][0]), "+r"(d[7][1])
    : "l"(adesc), "l"(desc), "r"(accum));
}
DEV void vs3_n72(float (&d)[9][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
    "{%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
      "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
      "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
      "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
      "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
DEV uint32_t vs3_hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV uint32_t vs3_h2bc(float x) { __half2 h = __float2half2_rn(x); return *(uint32_t*)&h; }
DEV uint64_t vs3_dmk(uint32_t lo) { return ((uint64_t)0x40000040u << 32) | lo; }
DEV int swz64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }
DEV uint64_t wg_desc64(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
struct Sk8Cfg {
  static constexpr int NT = 128;
  static constexpr int TB = 64 * 64;
  static constexpr int Q = 0;
  static constexpr int NEW = Q + 4096;
  static constexpr int VT = NEW + 2 * TB;
  static constexpr int GATE = VT + 2 * TB;
  static constexpr int BAR = GATE + 2048;
  static constexpr int EXTRA = BAR + 64;
  static int smem(int maxt) { return maxt * 2 * TB + EXTRA; }
  static constexpr int vt_off(int) { return VT; }
  static constexpr int gate_off(int nwg) { return VT + nwg * (VS3_SP ? 4 : 2) * TB; }
  static constexpr int bar_off(int nwg) { return gate_off(nwg) + (nwg == 1 ? 2048 : 4096); }
  static constexpr int bar_sz(int nwg) { return nwg > 1 ? 256 : 64; }
  static constexpr int ones_off(int nwg) { return (bar_off(nwg) + bar_sz(nwg) + 1023) & ~1023; }
  static constexpr int extra(int nwg) { return VS3_H ? ones_off(nwg) + 2048 : bar_off(nwg) + bar_sz(nwg); }
  static int smemw(int maxt, int nwg) { return maxt * 2 * TB + extra(nwg); }
};

#define T9WS_ON(nwg, pg1) (T9_WS && VS3_H && VS3_ER && !VS3_SP && !VS4_FW && (nwg) == 4 && (pg1))
#ifndef U9_F8
#define U9_F8 0
#endif
#define U9_C 6
#define U9_TH 2
#define U9_SB -46
#ifndef U9_FT
#define U9_FT 0
#endif
#ifndef U9_PX
#define U9_PX 0
#endif
#define U9_SP 0
#ifndef U9_LB
#define U9_LB 0
#endif
#if U9_F8
static_assert(U9_C + U9_TH <= 8, "u9: e4m3 code headroom (P <= 2^8.75)");
#endif
#ifndef V1_F8
#define V1_F8 0
#endif
#define V1_C 6
#define V1_TH 2
#define V1_SB -46
#define V1_LB 1
#define V1_FT 1
#define V1_PX 1
#define V1_NB 0
#if V1_F8
static_assert(V1_C + V1_TH <= 8, "v1: e4m3 code headroom (P <= 2^8.75)");
#endif
// ld4 (wave 12): code diet in sk8<4,true> (the V1F instance only; group b flags via OKC_LD4, in its module name)
#ifndef LD4_SW
#define LD4_SW 0   // producer block laid out right after the front: consumers enter a block that returns, the producer text follows it
#endif
#ifndef LD4_MK
#define LD4_MK 0   // generic tile mask from one 64-bit key range per q row: one PRMT (sign-replicated bytes) + one LOP3 per score register
#endif
#ifndef LD4_PR
#define LD4_PR 0   // consumer prologue: the two qkv-row passes as one rolled loop (the second pass runs warm code)
#endif
#ifndef LD4_ZN
#define LD4_ZN 0   // rank 1's new-tile zeroing (rows 8..63 of the new K / V tiles) as 16 B stores, no integer division
#endif
#if LD4_SW
static_assert(!U6_DI && !U6_KF && !U6_EE && !T9_RT, "ld4 SW: the producer copy carries only the plain T9_PW >= 8 path");
#endif
#if LD4_PR
static_assert(!U6_NR, "ld4 PR: the rolled passes carry no U6 NR break");
#endif
// mi1 (wave 11): MIO relief in sk8<4,true> (the V1F instance only; group b flags via OKC_MI1, in its module name)
#define MI1_B1 0   // B1: speculative max: lane-local max vs running max + MI1_TAU, warp vote; skip the 2 SHFL + offset update + rescale on a hit
#ifndef MI1_B2
#define MI1_B2 0   // B2: producer issues tile t only after tile t - MI1_B2 landed (0: off)
#endif
#define MI1_BW 0   // B2 wait: 0 = the slot mbarrier of tile t - D, 1 = per-thread cp.async groups (wait_group D - 1)
#ifndef MI1_VT
#define MI1_VT 0   // B3: conflict-free V^T STSM rows (dims in natural order; lane-dependent PRMT selectors)
#endif
#ifndef MI1_TP
#define MI1_TP 0   // B3: TF3 staging with the 16 B halves of chunks 4..7 swapped (conflict-free fold LDS.128)
#endif
#ifndef MI1_MK
#define MI1_MK 0   // B3: single-octet masks in the V1F loop: bit 1 = count 56..63 (rank 1's last tile), bit 2 = window edge in keys 0..7 (rank 0's first tile)
#endif
#if MI1_B2
static_assert(MI1_B2 >= 2 && MI1_B2 <= 15, "mi1 B2: in-flight bound");
#endif
DEV uint32_t u9_sch(uint32_t s, uint32_t sl2h, uint32_t ncq) {
  uint32_t y, r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(y) : "r"(s), "r"(sl2h), "r"(ncq));   // y = x + C + 7 + SB / 800 >= 0
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(y), "r"(0x48004800u), "r"(0x64006400u));   // 1024 + round(8 y)
  return r;
}
DEV uint32_t u9_hsub2(uint32_t a, uint32_t b) { uint32_t r; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
#if WB1_E
static_assert(WB1_C >= 0 && WB1_C <= 8, "wb1: e4m3 code headroom (exact max: P <= 2^C, code <= 120)");
constexpr uint32_t wb1_f16c(float v) {   // f16x2 bits of a positive normal constant (round to nearest even), both halves
  int e = 0; float m = v;
  while (m >= 2.f) { m *= 0.5f; ++e; }
  while (m < 1.f) { m *= 2.f; --e; }
  const float f = (m - 1.f) * 1024.f;
  uint32_t mi = (uint32_t)f; const float r = f - (float)mi;
  if (r > 0.5f || (r == 0.5f && (mi & 1u))) ++mi;
  if (mi == 1024u) { mi = 0u; ++e; }
  const uint32_t h = ((uint32_t)(e + 15) << 10) | mi;
  return h | (h << 16);
}
// x: f16x2 scores (token; q rows 2t, 2t + 1) of this lane, masked keys = -inf. Out: x = the PV B fragments (movmatrix of f16 P),
// m0 / m1 = the max of rows 2t / 2t + 1 that P is relative to (exact f32 value of the f16 code offset).
template <int N>
DEV void wb1_codes(uint32_t (&x)[N], float& m0, float& m1) {
  static_assert(N == 4 || N == 8, "wb1_codes: 4 or 8 score registers");
  const uint32_t a0 = hmax2u(x[0], x[1]), a1 = hmax2u(x[2], hmax2u(x[3], 0xf753f753u));   // floor -29984: an all-masked warp stays finite
  uint32_t m;
  if constexpr (N == 8) m = hmax2u(hmax2u(a0, a1), hmax2u(hmax2u(x[4], x[5]), hmax2u(x[6], x[7])));
  else m = hmax2u(a0, a1);
  m = hmax2u(m, __shfl_xor_sync(0xffffffffu, m, 4));
  m = hmax2u(m, __shfl_xor_sync(0xffffffffu, m, 8));
  m = hmax2u(m, __shfl_xor_sync(0xffffffffu, m, 16));
  constexpr float KC = (float)WB1_C + 7.f + WB1_SB / 800.f;
  const uint32_t nq = u9_hsub2(wb1_f16c(KC), m);            // code offsets C + 7 + SB/800 - m (f16), rows 2t | 2t + 1
  #pragma unroll
  for (int i = 0; i < N; ++i) x[i] = movt(u9_sch(x[i], 0x3c003c00u, nq) * 128u - 0x320000u);   // (0x6400 + n) halves -> n << 7
  const float2 nf = __half22float2(*(const __half2*)&nq);
  m0 = KC + (float)(8 - WB1_C) - nf.x; m1 = KC + (float)(8 - WB1_C) - nf.y;
}
#endif
DEV void u9_pv8(float (&d)[9][4], const uint32_t (&a)[4], uint64_t desc, int sd = 1) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
    "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
      "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
      "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
      "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
      "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <int NWG, bool PG1 = false>
__global__ void __launch_bounds__(128 * NWG + (T9WS_ON(NWG, PG1) ? 32 * T9_PW : 0) + (U4XW_ON(NWG, PG1) ? 64 : 0), (NWG == 2 ? (U4XW_ON(NWG, PG1) ? U4_XMB : N1_SK8MB) : 4 / NWG)) sk8_kernel(Params p) {
  using C = Sk8Cfg;
  constexpr bool WS = T9WS_ON(NWG, PG1);
  constexpr int NT = 128 * NWG, NW = 4 * NWG, L = 8, RS = WS ? 16 : SK8_RS(NWG);
  constexpr bool HH = VS3_H && NWG >= ((J5_HH && PG1) ? 2 : 4);
  constexpr bool FWC = VS4_FW && PG1 && NWG >= 2;
  constexpr int NI = FWC ? (NWG >= 4 ? 128 : 32) : 0, NTP = NT - NI;
  constexpr bool SPL = VS4_SPL && VS4_CC && PG1 && NWG == 2 && !FWC;
  constexpr bool U9F = U9_F8 && SPL && VS3_H && VS3_ER && !VS3_SP && J5_HH;
  constexpr bool V1F = V1_F8 && WS && VS3_H && VS3_ER && !VS3_SP && NWG == 4 && PG1;   // v1: FP8 tile chain (sk8<4,true> t9 instance)
#if MI1_B1 || MI1_B2 || MI1_VT || MI1_TP || MI1_MK   // mi1 (sk8<4,true> only); declared only when used (b1's note: an unused constexpr local can move register allocation)
  constexpr bool MI1B1 = MI1_B1 && V1F && V1_PX == 1, MI1VT = MI1_VT && V1F, MI1MK = MI1_MK && V1F;
  constexpr bool MI1B2 = MI1_B2 && V1F && T9_PW >= 8, MI1TP = MI1_TP && V1F;
#endif
#if LD4_SW || LD4_MK || LD4_PR || LD4_ZN   // ld4 (sk8<4,true> only)
  constexpr bool LD4SW = LD4_SW && V1F && T9_PW >= 8, LD4MK = LD4_MK && V1F, LD4PR = LD4_PR && V1F, LD4ZN = LD4_ZN && V1F;
#endif
  constexpr bool XW = U4XW_ON(NWG, PG1) && SPL;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wtid = tid & 127;
  constexpr bool T9S = T9_TS && HH && NWG == 4 && PG1;
  PE1_DECL(SPL && U9F)   // pe1: front stamps (lab only)
#define T9W(i) do { if constexpr (T9S) { if (wtid == 0 && wg <= 4 && p.dbg) p.dbg[65536 + ((size_t)(blockIdx.x * gridDim.y + blockIdx.y) * 5 + wg) * 48 + (i)] = clock64(); } } while (0)
  T9W(47);
#define U6W(i) do { if constexpr (T9S) { if (lane == 0 && p.dbg) p.dbg[65536 + ((size_t)(blockIdx.x * gridDim.y + blockIdx.y) * 5 + 4) * 48 + (i)] = clock64(); } } while (0)
#define U4ST(c, i) DBGX(do { if ((!B1_ST || (i) == 0) && SPL && p.dbg && (c)) p.dbg[(size_t)65536 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 128 + (i)] = gtime(); } while (0);)
#define U4CK(c, i) DBGX(do { if ((!B1_ST || (i) >= 80) && SPL && p.dbg && (c)) p.dbg[(size_t)65536 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 128 + (i)] = clock64(); } while (0);)
#define VT1SW (VT1_SW && U9F)   // vt1: WG0 stages, WG1 folds + pushes
#define VT1UN (VT1_UN && U9F)   // vt1: unnormalized f16 push
#define VT1SNO (VT1SW ? 7168 : 2 * C::TB)   // vt1: new-key scores (WG0's V^T buffer under SW)
#define VT1X(k) (xr + (k) * 128)
#define B1S(i) DBGX(do { if (B1_ST && U9F && lane == 0) *(volatile uint32_t*)(stage + 7 * C::TB + 2048 + warp * 128 + 4 * (i)) = (uint32_t)clock64(); } while (0);)   // b1 ST: smem, flushed at the end
  CUSCOPE_INIT();
  CUSCOPE_TILE(blockIdx.x, blockIdx.y);
  CUSCOPE_BEGIN(1);
  if constexpr (T9S) { if (tid == 0 && p.dbg) p.dbg[65536 + ((size_t)(blockIdx.x * gridDim.y + blockIdx.y) * 5 + 4) * 48 + 1] = gtime(); }
  const int CL = (VS4_CC && PG1 && NWG == 2) ? 16 : cl_size(), rk = cl_rank(), NCL = NWG > 1 ? 1 : p.flat;
  const int cid = (PG1 && !(J5_SKID && VS4_CC && NWG == 2)) ? (int)vs3_clid() : blockIdx.x / CL, b = cid / NCL, ci = cid % NCL, kvh = blockIdx.y;
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  const int maxt = p.minch;
  const int RPR = PG1 ? vs3_cdiv(64, CL) : (64 + CL - 1) / CL;
  const int NOWN = max(0, min(RPR, 64 - rk * RPR));
  constexpr int MLO = 72 * 128;
  uint8_t* stage = smem;
  uint8_t* ex = smem + maxt * 2 * C::TB;
  uint8_t* qs = ex + C::Q;
  uint8_t* nt_s = ex + C::NEW;
  uint8_t* vt = ex + C::VT + wg * (VS3_SP ? 4 : 2) * C::TB;
  __nv_bfloat16* gsm = (__nv_bfloat16*)(ex + C::gate_off(NWG));
  float* part = (float*)smem;
  const uint32_t bar0 = smem_u32(ex + C::bar_off(NWG));
  uint8_t* slot = ex + C::extra(NWG);
  const uint32_t onesb = smem_u32(ex + C::ones_off(NWG));
  STAMP(0);
  U4ST(tid == 0, 0); U4CK(tid == 0, 80);
  DBGX(if (B1_ST && U9F) { for (int i_ = tid; i_ < 256; i_ += blockDim.x) ((volatile uint32_t*)(stage + 7 * C::TB + 2048))[i_] = 0u; })
  DBGX(if (SPL && p.dbg && tid == 0) { unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[(size_t)65536 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 128 + 81] = sm_ + 1; })
  const int seq = __ldg(p.seq_lens + b);
  uint32_t t9pw = 0;
  if constexpr (T9_PTW && HH && NWG == 4 && PG1) {
    const int wl = WS ? tid - NT : tid - 480;
    if (wl >= 0 && wl < 32 && (size_t)wl * 16384 < (size_t)p.pts) {
      const int* a_ = p.page_table + (size_t)b * p.pts + (size_t)wl * 16384;
      if (T9_PTW == 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(a_) : "memory");
      else asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(t9pw) : "l"(a_) : "memory");
    }
  }

#ifdef SL2_PTW
  if (tid == 0) {
    const int* pr = p.page_table + (size_t)b * p.pts; uint32_t d0, d1;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(d0) : "l"(pr));
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(d1) : "l"(pr + p.pts - 1));
  }
#endif
  if (tid == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.out + (size_t)b * L * HQ * 64 + kvh * 512) : "memory");   // output page translation early
  const bool PUSH = NWG > 1 || (NCL == 1 && CL <= p.minch2);
  const bool MBP = PUSH && NWG > 1;
  const uint32_t mbr = bar0 + 8 * RS;
  const bool is_last = (ci == NCL - 1) && (rk == CL - 1);
#ifdef SL3_NEWALL
  const bool NEWOWN = NWG > 1;
#else
  const bool NEWOWN = (VS4_CC && PG1 && NWG >= 4) ? false : (NWG > 1 && CL == 16);
#endif
  const bool DP = VS4_DP && NWG == 2 && NEWOWN;
  const int NPT = DP ? CL * NWG : CL;
#ifdef SL2_DBG_P1
  const int nrows = 64 + ((is_last || NWG > 1) ? 16 : 0);
#else
  const int nrows = 64 + ((is_last || NEWOWN) ? 16 : 0);
#endif
  constexpr int XK = (80 * 8 + NTP - 1) / NTP;
  uint4 xra[XK];
  int64_t crowa[XK];
  #pragma unroll
  for (int kx = 0; kx < XK; ++kx) {
    const int r = (tid + kx * NTP) >> 3, c8 = tid & 7;
    xra[kx] = make_uint4(0, 0, 0, 0); crowa[kx] = 0;
    if (!SPL && tid < NTP && r < nrows) {
      if (r >= 64 && is_last) crowa[kx] = __ldg(p.cache_loc + b * L + ((r - 64) >> 1));
      int j, col;
      if (r < 64) { j = r >> 3; col = (kvh * 8 + (r & 7)) * 64; }
      else { int rr = r - 64; j = rr >> 1; col = ((rr & 1) ? HQ + HKV : HQ) * 64 + kvh * 64; }
      xra[kx] = __ldg((const uint4*)(p.qkv + (size_t)(b * L + j) * qkvW + col + 8 * c8));
    }
  }
  uint4 xs = make_uint4(0, 0, 0, 0); int64_t crs = 0; float4 ifs = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (SPL) {
    const int stid = XW ? tid - NT : tid;
    const int sr = stid >> 3, c8 = stid & 7, r = sr < 4 ? rk * 4 + sr : 64 + rk;
    if (XW ? (unsigned)stid < 40u : tid < 40) {
      int j, col;
      if (r < 64) { j = r >> 3; col = (kvh * 8 + (r & 7)) * 64; }
      else { const int rr = r - 64; j = rr >> 1; col = ((rr & 1) ? HQ + HKV : HQ) * 64 + kvh * 64; crs = __ldg(p.cache_loc + b * L + j); }
      xs = __ldg((const uint4*)(p.qkv + (size_t)(b * L + j) * qkvW + col + 8 * c8));
    }
    if (XW ? (unsigned)stid < 64u : tid < 64) ifs = __ldg((const float4*)(p.inv_freq + 4 * c8));
  }
  const bool use_tab = (VS4_CC && PG1 && NWG > 1) ? true : (p.inv_freq && (NWG > 1 || CL <= 8));
  float ifr = 0.f;
  float4 ifq = make_float4(0.f, 0.f, 0.f, 0.f);
  if (p.inv_freq) { if (use_tab) ifr = __ldg(p.inv_freq + (tid & 31)); else ifq = __ldg((const float4*)(p.inv_freq + 4 * (tid & 7))); }
  for (int i = tid; i < NOWN * 8; i += NT) {
    const int rr = i >> 3, c = i & 7, R = rk * RPR + rr, j = R >> 3, qh = kvh * 8 + (R & 7);
    cp16(smem_u32((uint8_t*)gsm + rr * 128 + c * 16), (const uint8_t*)(p.qkv + (size_t)(b * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64) + c * 16, true);
  }
  cp_commit();
  constexpr bool U6PI = U6_PI && WS && T9_PW >= 8 && T9_EB && !T9_RT;
  constexpr bool U6TF = U6_TF && WS && T9_PW >= 8 && HH && NWG == 4 && PG1 && !VS4_F16 && !VS3_DP;
  constexpr bool U6FT = U6_FT && WS && T9_PW >= 8 && HH;
  constexpr bool U6DI = U6_DI && WS && T9_PW == 8;
  constexpr bool U6NR = U6_NR && WS && T9_PW >= 8;
  constexpr bool U6KF = U6_KF && WS && T9_PW >= 8 && HH && VS3_ER;
#if U6_PI
  if (U6PI && tid == NT) {
    for (int i = 0; i < RS; ++i) mb_init(bar0 + 8 * i, 32 * T9_PW);
  }
#endif
#if U6_TF
  if (U6TF && tid == 0) { int* tk_ = (int*)(ex + C::bar_off(NWG) + 208); tk_[0] = tk_[1] = tk_[2] = tk_[3] = 0; tk_[4] = tk_[5] = tk_[6] = tk_[7] = 0; }
#endif
  if (tid == 0) {
#if U6_PI
    if (!U6PI)
#endif
    for (int i = 0; i < RS; ++i) mb_init(bar0 + 8 * i, (WS && T9_PW >= 8) ? 32 * T9_PW : 128);
    constexpr bool FLAGI = L8_FLAG && J5_RF && SPL;
    if (MBP) mb_init(mbr, (FLAGI && !DP) ? NPT : 1);
    if (SPL) mb_init(mbr + 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (MBP && !(FLAGI && !DP)) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbr), "r"(NPT * NOWN * 136) : "memory");
    if (SPL) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbr + 8), "r"(80 * 64) : "memory");
  }
  if (U4_NB2 && SPL && HH && tid < 64) {
    const int r = tid >> 2, w = tid & 3;
    *(uint32_t*)(ex + C::ones_off(NWG) + r * 128 + (r & 7) * 16 + w * 4) = 0x3c003c00u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (PUSH) cl_arrive_relaxed();
  PE1T(9, 0u);
  U4ST(lane == 0 && warp < 8, 16 + warp);
  if (tid >= NT) T9W(21);
  if constexpr (T9S) { if (tid >= NT) { if (seq == -7) asm volatile("trap;"); T9W(23); } }   // u6: seq landed (producer, before the CTA barrier)
#if U6_PI
  if constexpr (U6PI) {
    if (tid < NT) asm volatile("bar.sync 6, %0;\n" :: "n"(NT + 32 * T9_PW) : "memory");
    else asm volatile("bar.arrive 6, %0;\n" :: "n"(NT + 32 * T9_PW) : "memory");
  } else
#endif
  if constexpr (WS && T9_EB) {
    if (tid < NT) asm volatile("bar.arrive 6, %0;\n" :: "n"(NT + 32 * T9_PW) : "memory");
    else asm volatile("bar.sync 6, %0;\n" :: "n"(NT + 32 * T9_PW) : "memory");
  } else
  __syncthreads();
  if (tid < NT) T9W(34);
  PE1T(8, 0u);
  U4ST(tid == 0, 2);
  if constexpr (XW) {
    if (tid >= NT) {
      const int stid = tid - NT;
      uint2 pv_ = make_uint2(0u, 0u); uint32_t pd_ = 0;
      {
        const int sr = stid >> 3, c8 = stid & 7, r = sr < 4 ? rk * 4 + sr : 64 + rk;
        float x[8];
        const __nv_bfloat162* xb = (const __nv_bfloat162*)&xs;
        #pragma unroll
        for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
        float ss = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        int j, kind;
        if (r < 64) { j = r >> 3; kind = 0; } else { const int rr = r - 64; j = rr >> 1; kind = 1 + (rr & 1); }
        if (kind < 2) {
          const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int q = 0; q < 8; ++q) x[q] *= rs;
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            float cs, sn;
            const float ang = __fmul_rn((float)(seq + j), q == 0 ? ifs.x : q == 1 ? ifs.y : q == 2 ? ifs.z : ifs.w);
            const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
            __sincosf((float)fma(-kq, 6.283185307179586, ad), &sn, &cs);
            const float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
            x[2 * q] = y0; x[2 * q + 1] = y1;
          }
        }
        const float sc = kind == 0 ? 1.f : 1.f / (kind == 1 ? kscale : vscale);
        const uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
        if (stid < 40) {
          pd_ = kind == 0 ? smem_u32(qs + swz64(r, c8 >> 1) + 8 * (c8 & 1))
                          : smem_u32(nt_s + (kind == 2 ? C::TB : 0) + swz64(j, c8 >> 1) + 8 * (c8 & 1));
          if (kind > 0) *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crs * rowB + kvh * 64 + 8 * c8) = v;
          pv_ = v;
        }
      }
      U4ST(tid == NT, 1);
      cl_wait();
      U4ST(tid == NT, 3);
      if (stid < 40) {
        #pragma unroll 4
        for (int tg = 0; tg < 16; ++tg)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                       :: "r"(mapa(pd_, tg)), "r"(pv_.x), "r"(pv_.y), "r"(mapa(mbr + 8, tg)) : "memory");
      }
      U4ST(tid == NT, 4);
      return;
    }
  }
  CUSCOPE_END(1);
  CUSCOPE_BEGIN(9);
  PE1T(1, seq);
  const int n = p.window ? min(seq, p.window - 1) : seq, start = seq - n;
  const int cper = (n + NCL - 1) / NCL, clo = min(n, ci * cper), chi = min(n, clo + cper);
  const int TPC = PG1 ? vs3_cdiv(chi - clo, CL) : (chi - clo + CL - 1) / CL;
  const int lo = min(chi, clo + rk * TPC), hi = min(chi, lo + TPC), ntok = hi - lo, ntl = (ntok + TILE - 1) / TILE;
  const int* ptab = p.page_table + (size_t)b * p.pts;
  DBGX(if (SPL) { if (seq == -7) asm volatile("trap;"); })
  DBGX(if (B1_ST && U9F && p.dbg && tid == 0) { p.dbg[(size_t)65536 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 128 + 90] = rk + 1; p.dbg[(size_t)65536 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 128 + 91] = ntl + 1; })
  U4ST(lane == 0, 48 + warp);
  constexpr int MAXE = 2 * RS / NWG;
  int pe[MAXE];
  #pragma unroll
  for (int e = 0; e < MAXE; ++e) {
    const int tl = wg + NWG * (e >> 1), kk = tl * TILE + (wtid >> 2) + (e & 1) * 32;
    pe[e] = 0;
    if (!FWC && !WS && kk < ntok && !(U4_SK && SPL && wg == 0 && wtid < 64)) { int pos = start + lo + kk; pe[e] = __ldg(ptab + (PG1 || p.page == 1 ? pos : pos / p.page)); }
  }
  PE1T(2, ntok);
  const uint8_t* kbase = p.kc + kvh * 64;
  const uint8_t* vbase = p.vc + kvh * 64;
  auto issue = [&](int tl, int e0, int e1, int vw = -1) {
    const int w_ = vw < 0 ? wtid : vw;
    const int ch = w_ & 3;
    uint8_t* sk = stage + (tl & (RS - 1)) * 2 * C::TB;
    uint8_t* sv = sk + C::TB;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int tk = (w_ >> 2) + c * 32, kk = tl * TILE + tk;
      const bool v = kk < ntok;
      int row = 0;
      if (v) { row = c ? e1 : e0; if (!PG1 && p.page != 1) row = row * p.page + (start + lo + kk) % p.page; }
      const size_t off = (size_t)row * rowB + ch * 16;
      cp16(smem_u32(sk + swz64(tk, ch)), kbase + off, v);
      cp16(smem_u32(sv + swz64(tk, ch)), vbase + off, v);
    }
    cp_mb_arrive(bar0 + 8 * (tl & (RS - 1)));
  };
  auto pte = [&](int tl, int c) -> int {
    const int kk = tl * TILE + (wtid >> 2) + c * 32;
    if (tl >= ntl || kk >= ntok) return 0;
    const int pos = start + lo + kk;
    return __ldg(ptab + (PG1 || p.page == 1 ? pos : pos / p.page));
  };
  if constexpr (WS) {
#if LD4_SW
    if constexpr (!LD4SW)   // ld4 SW: the producer warps run the copy of this block after the consumer block (end of the kernel)
#endif
    if (tid >= NT) {
      if constexpr (T9S) { if (seq == -7) asm volatile("trap;"); }
      T9W(22);
      T9W(46);
      if constexpr (T9_PW == 1) {
        int ea[RS], eb[RS];
        #pragma unroll
        for (int tl = 0; tl < RS; ++tl) {
          const int k0 = tl * TILE + lane, k1 = k0 + 32;
          ea[tl] = (tl < ntl && k0 < ntok) ? __ldg(ptab + start + lo + k0) : 0;
          eb[tl] = (tl < ntl && k1 < ntok) ? __ldg(ptab + start + lo + k1) : 0;
        }
        if constexpr (T9S) { if ((ea[0] | eb[0]) == -7) asm volatile("trap;"); }
        T9W(0);
        #pragma unroll
        for (int tl = 0; tl < RS; ++tl) {
          if (tl < ntl) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
              const int vw = lane + 32 * v, src = vw >> 2;
              const int e0 = __shfl_sync(0xffffffff, ea[tl], src), e1 = __shfl_sync(0xffffffff, eb[tl], src);
              issue(tl, e0, e1, vw);
            }
          }
          T9W(4 + tl);
        }
      } else if constexpr (T9_PW >= 8) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(T9_PR) : "memory");
        constexpr int NPT_ = 32 * T9_PW, NP = T9_PW / 4, NJ = 4 / NP;
        const int ptid = tid - NT, vw = ptid & 127, u = ptid >> 7, ch = vw & 3;
        int* ent = (int*)(ex + C::extra(NWG) + 72 * 136);
        int e_[1024 / NPT_];
        #pragma unroll
        for (int k = 0; k < 1024 / NPT_; ++k) { const int kk = ptid + k * NPT_; e_[k] = kk < ntok ? __ldg(ptab + start + lo + kk) : 0; }
        if constexpr (T9_RT) {
          const int j = ptid >> 5;
          const float ang = __fmul_rn((float)(seq + j), ifr);
          const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
          float sn, cs; __sincosf((float)fma(-kq, 6.283185307179586, ad), &sn, &cs);
          ((float2*)(ex + C::VT))[ptid] = make_float2(cs, sn);
          asm volatile("bar.arrive 5, %0;\n" :: "n"(NT + NPT_) : "memory");
        }
        #pragma unroll
        for (int k = 0; k < 1024 / NPT_; ++k) { const int kk = ptid + k * NPT_; if (kk < ntok) ent[kk] = e_[k]; }
        asm volatile("bar.sync 7, %0;\n" :: "n"(NPT_) : "memory");
        T9W(0);
        #pragma unroll 1
        for (int tl = 0; tl < ntl; ++tl) {
#if MI1_B2
          if constexpr (MI1B2) {   // mi1 B2: at most MI1_B2 tiles in flight (WS: tile tl uses slot tl and its barrier's phase 0)
            if constexpr (MI1_BW) cp_wait<MI1_B2 - 1>();
            else if (tl >= MI1_B2) mb_waitp(bar0 + 8 * (tl - MI1_B2), 0);
          }
#endif
          uint8_t* sk = stage + tl * 2 * C::TB;
          #pragma unroll
          for (int jj = 0; jj < NJ; ++jj) {
            const int j = u * NJ + jj, c = j >> 1, kv = j & 1;
            const int tk = (vw >> 2) + c * 32, kk = tl * TILE + tk;
            const bool v = kk < ntok;
            const int row = v ? ent[kk] : 0;
            cp16(smem_u32(sk + kv * C::TB + swz64(tk, ch)), (kv ? vbase : kbase) + (size_t)row * rowB + ch * 16, v);
          }
          cp_mb_arrive(bar0 + 8 * tl);
#if MI1_B2
          if constexpr (MI1B2 && MI1_BW) cp_commit();
#endif
          T9W(4 + tl);
        }
        (void)t9pw;
      } else {
        const int ptid = tid - NT;
        int ea[RS], eb[RS];
        #pragma unroll
        for (int tl = 0; tl < RS; ++tl) {
          const int k0 = tl * TILE + (ptid >> 2), k1 = k0 + 32;
          ea[tl] = (tl < ntl && k0 < ntok) ? __ldg(ptab + start + lo + k0) : 0;
          eb[tl] = (tl < ntl && k1 < ntok) ? __ldg(ptab + start + lo + k1) : 0;
        }
        if constexpr (T9S) { if ((ea[0] | eb[0]) == -7) asm volatile("trap;"); }
        T9W(0);
        #pragma unroll
        for (int tl = 0; tl < RS; ++tl) {
          if (tl < ntl) issue(tl, ea[tl], eb[tl], ptid);
          T9W(4 + tl);
        }
      }
      asm volatile("cp.async.wait_all;\n" ::: "memory");   // every issued row landed (the mbarrier arrivals fire on completion)
      T9W(20);
      if constexpr (T9S) {
        if (wtid == 0 && p.dbg) {
          long long* w_ = p.dbg + 65536 + ((size_t)(blockIdx.x * gridDim.y + blockIdx.y) * 5 + 4) * 48;
          unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));
          w_[2] = sm_ + 1; w_[3] = ntl;
        }
      }
      return;
    }
#if LD4_SW
    if (!LD4SW || tid < NT)
#endif
    if constexpr (T9_PW >= 8) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(T9_CR) : "memory");
  }
#if LD4_SW
  if (!LD4SW || tid < NT) {   // ld4 SW: the consumer block (returns); the producer text after it is laid out next to the front
#endif
#if U4_PM
  if constexpr (SPL) {
    CUSCOPE_BEGIN(21);
    uint2 pv_ = make_uint2(0u, 0u); uint32_t pd_ = 0;
    if (tid < 64) {
      const int sr = tid >> 3, c8 = tid & 7, r = sr < 4 ? rk * 4 + sr : 64 + rk;
      float x[8];
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xs;
      #pragma unroll
      for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
      ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
      int j, kind;
      if (r < 64) { j = r >> 3; kind = 0; } else { const int rr = r - 64; j = rr >> 1; kind = 1 + (rr & 1); }
      if (kind < 2) {
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= rs;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          float cs, sn;
          const float ang = __fmul_rn((float)(seq + j), q == 0 ? ifs.x : q == 1 ? ifs.y : q == 2 ? ifs.z : ifs.w);
          const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
          __sincosf((float)fma(-kq, 6.283185307179586, ad), &sn, &cs);
          const float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
          x[2 * q] = y0; x[2 * q + 1] = y1;
        }
      }
      const float sc = kind == 0 ? 1.f : 1.f / (kind == 1 ? kscale : vscale);
      const uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
      if (tid < 40) {
        pd_ = kind == 0 ? smem_u32(qs + swz64(r, c8 >> 1) + 8 * (c8 & 1))
                        : smem_u32(nt_s + (kind == 2 ? C::TB : 0) + swz64(j, c8 >> 1) + 8 * (c8 & 1));
        if (kind > 0) *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crs * rowB + kvh * 64 + 8 * c8) = v;
        pv_ = v;
      }
    }
    PE1T(3, pv_.x);
    cl_wait();
    PE1T(10, 0u);
    U4ST(lane == 0, 56 + warp);
    if (tid < 40) {
      #pragma unroll 4
      for (int tg = 0; tg < 16; ++tg)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(mapa(pd_, tg)), "r"(pv_.x), "r"(pv_.y), "r"(mapa(mbr + 8, tg)) : "memory");
    }
#else
  if constexpr (SPL) {
    CUSCOPE_BEGIN(21);
    cl_wait();
    U4ST(lane == 0, 56 + warp);
    if (tid < 64) {
      const int sr = tid >> 3, c8 = tid & 7, r = sr < 4 ? rk * 4 + sr : 64 + rk;
      float x[8];
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xs;
      #pragma unroll
      for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
      ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
      int j, kind;
      if (r < 64) { j = r >> 3; kind = 0; } else { const int rr = r - 64; j = rr >> 1; kind = 1 + (rr & 1); }
      if (kind < 2) {
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= rs;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          float cs, sn;
          const float ang = __fmul_rn((float)(seq + j), q == 0 ? ifs.x : q == 1 ? ifs.y : q == 2 ? ifs.z : ifs.w);
          t8_sc(ang, &sn, &cs);
          const float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
          x[2 * q] = y0; x[2 * q + 1] = y1;
        }
      }
      const float sc = kind == 0 ? 1.f : 1.f / (kind == 1 ? kscale : vscale);
      const uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
      if (tid < 40) {
        const uint32_t dst = kind == 0 ? smem_u32(qs + swz64(r, c8 >> 1) + 8 * (c8 & 1))
                                       : smem_u32(nt_s + (kind == 2 ? C::TB : 0) + swz64(j, c8 >> 1) + 8 * (c8 & 1));
        if (kind > 0) *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crs * rowB + kvh * 64 + 8 * c8) = v;
        #pragma unroll 4
        for (int tg = 0; tg < 16; ++tg)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                       :: "r"(mapa(dst, tg)), "r"(v.x), "r"(v.y), "r"(mapa(mbr + 8, tg)) : "memory");
      }
    }
#endif
    U4ST(tid == 0 && !XW, 4);
    CUSCOPE_END(21);
  }
  if constexpr (FWC) {
    if (tid >= NTP) {
      const int itid = tid - NTP;
      if constexpr (NI == 128) {
        int ea[RS], eb[RS];
        #pragma unroll
        for (int tl = 0; tl < RS; ++tl) {
          const int k0 = tl * TILE + (itid >> 2), k1 = k0 + 32;
          ea[tl] = (tl < ntl && k0 < ntok) ? __ldg(ptab + start + lo + k0) : 0;
          eb[tl] = (tl < ntl && k1 < ntok) ? __ldg(ptab + start + lo + k1) : 0;
        }
        CUSCOPE_BEGIN(19);
        if ((ea[0] | eb[0]) == -7) asm volatile("trap;");
        CUSCOPE_END(19);
        CUSCOPE_BEGIN(20);
        #pragma unroll
        for (int tl = 0; tl < RS; ++tl) if (tl < ntl) issue(tl, ea[tl], eb[tl], itid);
        CUSCOPE_END(20);
      } else {
        int ea[RS], eb[RS];
        #pragma unroll
        for (int tl = 0; tl < RS; ++tl) {
          const int k0 = tl * TILE + lane, k1 = k0 + 32;
          ea[tl] = (tl < ntl && k0 < ntok) ? __ldg(ptab + start + lo + k0) : 0;
          eb[tl] = (tl < ntl && k1 < ntok) ? __ldg(ptab + start + lo + k1) : 0;
        }
        CUSCOPE_BEGIN(19);
        if ((ea[0] | eb[0]) == -7) asm volatile("trap;");
        CUSCOPE_END(19);
        CUSCOPE_BEGIN(20);
        #pragma unroll
        for (int tl = 0; tl < RS; ++tl) {
          if (tl < ntl) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
              const int vw = lane + 32 * v, src = vw >> 2;
              const int e0 = __shfl_sync(0xffffffff, ea[tl], src), e1 = __shfl_sync(0xffffffff, eb[tl], src);
              issue(tl, e0, e1, vw);
            }
          }
        }
        CUSCOPE_END(20);
      }
    }
  } else
  if (!(VS3_PRO && NWG >= 4) && !(U4_PI && U4_PM && SPL && tid < 64) && !(PE1_K2EI && U4_PM && SPL && tid >= 64)) {
    DBGX(if (SPL) { if ((pe[0] | pe[1]) == -7) asm volatile("trap;"); })
    U4ST(lane == 0, 24 + warp);
    PE1T(4, pe[0] ^ pe[1]);
    #pragma unroll
    for (int e = 0; e < MAXE / 2; ++e) { const int tl = wg + NWG * e; if (tl < ntl) issue(tl, pe[2 * e], pe[2 * e + 1]); }
    U4ST(lane == 0, 32 + warp);
    PE1T(5, 0u);
  }
  CUSCOPE_END(9);
  CUSCOPE_BEGIN(10);
  float2* rtab = (float2*)(ex + C::VT);
  if (WS && T9_RT && tid < NTP) {
    asm volatile("bar.sync 5, %0;\n" :: "n"(NT + 32 * T9_PW) : "memory");
  } else
  if (!SPL && use_tab && tid < NTP) {
    #pragma unroll
    for (int k2 = 0; k2 < (256 + NTP - 1) / NTP; ++k2) {
      const int idx = tid + k2 * NTP, j = idx >> 5;
      if (idx >= 256) break;
      const float ang = __fmul_rn((float)(seq + j), ifr);
      const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
      float sn, cs; __sincosf((float)fma(-kq, 6.283185307179586, ad), &sn, &cs);
      rtab[idx] = make_float2(cs, sn);
    }
    if constexpr (FWC) asm volatile("bar.sync 9, %0;\n" :: "r"(NTP) : "memory"); else if constexpr (WS) asm volatile("bar.sync 8, 512;\n" ::: "memory"); else __syncthreads();
  }
  T9W(35);
  if constexpr (T9S) { if (tid < NT && xra[0].x == 0x7fc07fc1u && seq == -7) asm volatile("trap;"); T9W(37); }   // u6: qkv rows landed
  STAMP(2);
  CUSCOPE_END(10);
  CUSCOPE_BEGIN(2);
#if LD4_PR
  if constexpr (LD4PR) {   // ld4 PR: the same row text, one rolled loop (consumers only: SPL off, tid < NTP)
    static_assert(XK == 2, "ld4 PR: two qkv-row passes");
    #pragma unroll 1
    for (int kx = 0; kx < 2; ++kx) {
    const int r = (tid + kx * NTP) >> 3, c8 = tid & 7;
    const uint4 xr = kx ? xra[1] : xra[0];
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
    #pragma unroll
    for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    if (r < nrows) {
      int j, kind;
      if (r < 64) { j = r >> 3; kind = 0; } else { int rr = r - 64; j = rr >> 1; kind = 1 + (rr & 1); }
      if (kind < 2) {
        float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= rs;
        if (p.inv_freq) {
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            float cs, sn;
            if (use_tab) { const float2 csn = rtab[j * 32 + 4 * c8 + q]; cs = csn.x; sn = csn.y; }
            else {
              const float ang = __fmul_rn((float)(seq + j), q == 0 ? ifq.x : q == 1 ? ifq.y : q == 2 ? ifq.z : ifq.w);
              const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
              __sincosf((float)fma(-kq, 6.283185307179586, ad), &sn, &cs);
            }
            float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
            x[2 * q] = y0; x[2 * q + 1] = y1;
          }
        }
      }
      if (kind == 0) {
#ifdef SL3_QREG
        *(uint2*)(qs + r * 64 + 8 * c8) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
#else
        *(uint2*)(qs + swz64(r, c8 >> 1) + 8 * (c8 & 1)) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
#endif
      } else {
        float sc = 1.f / (kind == 1 ? kscale : vscale);
        uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
        uint8_t* dst = nt_s + (kind == 2 ? C::TB : 0);
        *(uint2*)(dst + swz64(j, c8 >> 1) + 8 * (c8 & 1)) = v;
        const int64_t crow = kx ? crowa[1] : crowa[0];
        if (is_last) *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + kvh * 64 + 8 * c8) = v;
      }
    }
    }
  } else
#endif
  #pragma unroll
  for (int kx = 0; kx < XK; ++kx) {
    if (SPL || tid >= NTP) break;
    const int r = (tid + kx * NTP) >> 3, c8 = tid & 7;
    const uint4 xr = xra[kx];
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
    #pragma unroll
    for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    if (r < nrows) {
      int j, kind;
      if (r < 64) { j = r >> 3; kind = 0; } else { int rr = r - 64; j = rr >> 1; kind = 1 + (rr & 1); }
      if (kind < 2) {
        float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= rs;
        if (p.inv_freq) {
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            float cs, sn;
            if (use_tab) { const float2 csn = rtab[j * 32 + 4 * c8 + q]; cs = csn.x; sn = csn.y; }
            else {
              const float ang = __fmul_rn((float)(seq + j), q == 0 ? ifq.x : q == 1 ? ifq.y : q == 2 ? ifq.z : ifq.w);
              const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
              __sincosf((float)fma(-kq, 6.283185307179586, ad), &sn, &cs);
            }
            float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
            x[2 * q] = y0; x[2 * q + 1] = y1;
          }
        }
      }
      if (kind == 0) {
#ifdef SL3_QREG
        *(uint2*)(qs + r * 64 + 8 * c8) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
#else
        *(uint2*)(qs + swz64(r, c8 >> 1) + 8 * (c8 & 1)) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
#endif
      } else {
        float sc = 1.f / (kind == 1 ? kscale : vscale);
        uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
        uint8_t* dst = nt_s + (kind == 2 ? C::TB : 0);
        *(uint2*)(dst + swz64(j, c8 >> 1) + 8 * (c8 & 1)) = v;
        const int64_t crow = crowa[kx];
        if (is_last) *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + kvh * 64 + 8 * c8) = v;
      }
    }
  }
  if constexpr (U9F) {
    *(uint32_t*)(ex + C::VT + (tid >> 7) * 2 * C::TB + 4096 + (tid & 127) * 4) = 0x38383838u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
#if V1_F8
  if constexpr (V1F) {
    *(uint32_t*)(ex + C::VT + (tid >> 7) * 2 * C::TB + 4096 + (tid & 127) * 4) = 0x38383838u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
#endif
  if (HH && !U9F && tid < 64 && !(U4_NB2 && SPL)) {
    const int r = tid >> 2, w = tid & 3;
    *(uint32_t*)(ex + C::ones_off(NWG) + r * 128 + (r & 7) * 16 + w * 4) = 0x3c003c00u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
#if LD4_ZN
  if constexpr (LD4ZN) {   // ld4 ZN: bytes [512, 4096) of the new K and V tiles (rows 8..63), 224 x 16 B each
    if (is_last && !NEWOWN && tid < 448) { const int kv = tid >= 224; *(uint4*)(nt_s + kv * C::TB + 512 + (tid - 224 * kv) * 16) = make_uint4(0u, 0u, 0u, 0u); }
  } else
#endif
  if (is_last && !NEWOWN && tid < NTP) for (int i = tid; i < 2 * 56 * 16; i += NTP) {
    int kv = i / (56 * 16), rem = i % (56 * 16);
    *(uint32_t*)(nt_s + kv * C::TB + (8 + rem / 16) * 64 + (rem % 16) * 4) = 0u;
  }
  T9W(36);
  U4ST(lane == 0, 40 + warp);
  if constexpr (WS) asm volatile("bar.sync 8, 512;\n" ::: "memory"); else if constexpr (XW && !U4_NB2) asm volatile("bar.sync 8, 256;\n" ::: "memory"); else if constexpr (!(U4_NB2 && SPL)) __syncthreads();   // t9: consumers only (u4 NB2: none)
  if (VS3_PRO && NWG >= 4 && !FWC && !WS) {
    #pragma unroll
    for (int e = 0; e < MAXE / 2; ++e) { const int tl = wg + NWG * e; if (tl < ntl) issue(tl, pe[2 * e], pe[2 * e + 1]); }
  }
  U4ST(tid == 0, 5);
  STAMP(3);
  CUSCOPE_END(2);
  if constexpr (SPL) {
    CUSCOPE_BEGIN(22);
    mb_waits(mbr + 8, 0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // ... visible to the S wgmma (async proxy)
    STAMP(8);
    U4ST(wtid == 0, 6 + wg);
    CUSCOPE_END(22);
  }
  if (VS4_NE && NEWOWN && !DP) {
    float* sn = (float*)(nt_s + 2048);
    #pragma unroll 1
    for (int it = tid; it < RPR * 64; it += NT) {
          const int dc = it & 7, jj = (it >> 3) & 7, rr = it >> 6, R = rk * RPR + rr;
          const uint2 qv = *(const uint2*)(qs + swz64(R, dc >> 1) + 8 * (dc & 1));
          const uint2 kv = *(const uint2*)(nt_s + swz64(jj, dc >> 1) + 8 * (dc & 1));
          float acc = 0.f;
          #pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint32_t qh2 = (h & 1) ? up_hi(h < 2 ? qv.x : qv.y) : up_lo(h < 2 ? qv.x : qv.y);
            const uint32_t kh2 = (h & 1) ? up_hi(h < 2 ? kv.x : kv.y) : up_lo(h < 2 ? kv.x : kv.y);
            const float2 qf = __half22float2(*(const __half2*)&qh2), kf = __half22float2(*(const __half2*)&kh2);
            acc = fmaf(qf.x, kf.x, acc); acc = fmaf(qf.y, kf.y, acc);
          }
          acc += __shfl_xor_sync(0xffffffff, acc, 1); acc += __shfl_xor_sync(0xffffffff, acc, 2); acc += __shfl_xor_sync(0xffffffff, acc, 4);
          if (dc == 0) sn[rr * 8 + jj] = jj <= (R >> 3) ? acc * sl2 : -INFINITY;
    }
  }
  const int mt = warp & 3;
#ifdef SL3_QKEEP
  uint32_t qa[2][4];
  {
    const uint8_t* qh = qs + (mt * 16) * 64;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      qa[c][0] = *(const uint32_t*)(qh + g * 64 + 32 * c + 4 * t);
      qa[c][1] = *(const uint32_t*)(qh + (g + 8) * 64 + 32 * c + 4 * t);
      qa[c][2] = *(const uint32_t*)(qh + g * 64 + 32 * c + 16 + 4 * t);
      qa[c][3] = *(const uint32_t*)(qh + (g + 8) * 64 + 32 * c + 16 + 4 * t);
    }
  }
#endif
  const uint32_t qa_addr = smem_u32(qs + (mt * 16 + g) * 64 + 4 * t), qsb = smem_u32(qs);
  auto load_qa = [&](uint32_t (&q)[2][4]) {
#ifdef SL3_QKEEP
    #pragma unroll
    for (int c = 0; c < 2; ++c) { q[c][0] = qa[c][0]; q[c][1] = qa[c][1]; q[c][2] = qa[c][2]; q[c][3] = qa[c][3]; }
#else
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(q[c][0]) : "r"(qa_addr + 32 * c));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(q[c][1]) : "r"(qa_addr + 512 + 32 * c));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(q[c][2]) : "r"(qa_addr + 32 * c + 16));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(q[c][3]) : "r"(qa_addr + 512 + 32 * c + 16));
    }
#endif
  };
  const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
  constexpr int NO = HH ? 9 : 8;
  float o[NO][4];
  #pragma unroll
  for (int i = 0; i < NO; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  uint32_t nm0 = 0x7b537b53u, nm1 = 0x7b537b53u;
#if V1_F8
  uint32_t v1mh = 0xfb53fb53u, v1q0 = 0u, v1q1 = 0u;
#endif
#if U9_F8
  uint32_t mh = 0xfc00fc00u;
  uint32_t nq0 = 0u, nq1 = 0u;
#endif
  const uint32_t sl2h = vs3_h2bc(sl2);
  const uint32_t vtb0 = smem_u32(vt);
  const uint32_t dlo_v = ((vtb0 & 0x3FFFF) >> 4) | (((onesb - vtb0) >> 4) << 16);
#define VS3_VD(kk) vs3_dmk(dlo_v + (kk) * 128u - (kk) * (128u << 16))
#if U9_F8
  const int u9lm = lane >> 3, u9li = lane & 7;
  const uint32_t u9_ldo = (uint32_t)swz64(16 * (u9lm >> 1) + 8 * (u9lm & 1) + u9li, warp & 3);
  const uint32_t u9_sto = vtb0 + (uint32_t)swz64(16 * (warp & 3) + 2 * u9li + (u9lm & 1), u9lm >> 1);
  constexpr uint32_t bd1s0 = 0x6420u, bd1s1 = 0x7531u;
#endif
#if V1_F8
  const uint32_t v1_ldo = (uint32_t)swz64(16 * ((lane >> 3) >> 1) + 8 * ((lane >> 3) & 1) + (lane & 7), warp & 3);
  // mi1 VT: STSM matrix (lane >> 3) row r holds dim 2r + ((i & 1) ^ (r >> 2)): rows {0,2,4,6,9,11,13,15} (+1) are 8 distinct
  // 16 B bank groups under swz64 (v1: rows 2r + (i & 1), 2-way). Threads g >= 4 swap their even / odd dim words (selector).
  const uint32_t v1_sto = vtb0 + (uint32_t)swz64(16 * (warp & 3) + 2 * (lane & 7) + (((lane >> 3) & 1) ^ ((lane >> 2) & 1)), (lane >> 3) >> 1);
  const uint32_t mi1sel = (lane & 16) ? 0x7531u : 0x6420u;
#endif
  auto build_vt = [&](const uint8_t* sv8) {
    #pragma unroll
    for (int kq = 0; kq < 2; ++kq) {
      const int item = wtid + kq * 128, tok = item >> 2, c4 = item & 3;
      const uint4 x = *(const uint4*)(sv8 + swz64(tok, c4));
      uint8_t* dst = vt + tok * 128;
      *(uint4*)(dst + (((2 * c4) ^ (tok & 7)) << 4)) = vs3_cv(x.x, x.y);
      *(uint4*)(dst + (((2 * c4 + 1) ^ (tok & 7)) << 4)) = vs3_cv(x.z, x.w);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  };
  int t9k = 0;
  auto compute = [&](const uint8_t* sk, const uint8_t* sv, int ntk, bool full, int pos0, bool newtile, int rtl = 1 << 30, int rn0 = 0, int rn1 = 0) {
#if V1_F8
    if constexpr (HH && V1F) {
    (void)rtl; (void)rn0; (void)rn1;
    uint32_t sh[8][2];
    const uint32_t skb = smem_u32(sk);
    wg_fence();
    vs3_hss(sh, wg_desc64(qsb), wg_desc64(skb), 0);
    vs3_hss(sh, wg_desc64(qsb + 32), wg_desc64(skb + 32), 1);
    wg_commit();
    {
      uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
      const uint32_t svb = smem_u32(sv) + v1_ldo;
      ldsm4t(svb, r0, r1, r2, r3);
      ldsm4t(svb + 2048u, r4, r5, r6, r7);
      if constexpr (MI1VT) {
        const uint32_t s0 = mi1sel, s1 = mi1sel ^ 0x1111u;
        stsm4(v1_sto, __byte_perm(r0, r1, s0), __byte_perm(r0, r1, s1), __byte_perm(r2, r3, s0), __byte_perm(r2, r3, s1));
        stsm4(v1_sto ^ 32u, __byte_perm(r4, r5, s0), __byte_perm(r4, r5, s1), __byte_perm(r6, r7, s0), __byte_perm(r6, r7, s1));
      } else
      {
      stsm4(v1_sto, __byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531), __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
      stsm4(v1_sto ^ 32u, __byte_perm(r4, r5, 0x6420), __byte_perm(r4, r5, 0x7531), __byte_perm(r6, r7, 0x6420), __byte_perm(r6, r7, 0x7531));
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    wg_wait0();
    if (!V1_LB) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    STAMP(11);
    if (t9k < 5) T9W(6 + 6 * t9k);
    // mi1 MK (b1's MK in the V1F loop; newtile is false here): a count of 56..63 keys (bit 1: rank 1's last tile) or a window
    // edge inside keys 0..7 (bit 2: rank 0's first tile) masks one octet only; anything else takes the generic mask below.
    const int mi1lx = p.window ? seq + (L - 1) - p.window + 1 - pos0 : -(1 << 30);   // keys below mi1lx may be window-masked (some q row)
    const bool mi1fe = (MI1MK && (MI1_MK & 2)) && ntk >= TILE && mi1lx <= 8, mi1fc = (MI1MK && (MI1_MK & 1)) && mi1lx <= 0 && ntk >= TILE - 8;
#define MI1_MASK8(NN) do { _Pragma("unroll") for (int e = 0; e < 2; ++e) { \
      const int r = (NN) * 8 + 2 * t, jr = e ? jr1 : jr0, lim = p.window ? seq + jr - p.window + 1 - pos0 : -(1 << 30); \
      const bool ok0 = r < ntk && r >= lim, ok1 = r + 1 < ntk && r + 1 >= lim; \
      sh[NN][e] = (ok0 ? (sh[NN][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[NN][e] & 0xffff0000u) : 0xfc000000u); } } while (0)
    if (!full && mi1fe) MI1_MASK8(0);
    else if (!full && mi1fc) MI1_MASK8(7);
    else
#undef MI1_MASK8
    if (!full) {
      if constexpr (LD4MK) {
        // ld4 MK: the tile keys r a q row jr sees form one range [max(lim, 0), min(ntk, 64)): one 64-bit mask per row, shifted
        // to this lane's keys (bit 8 nn + k = key 8 nn + 2 t + k); each score register (keys 8 nn + 2 t, + 1) is masked by one
        // PRMT (bytes nn of w << 7 / w << 6, sign-replicated: 0xffff per valid key) and one LOP3 (masked keys -> f16 -inf).
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int jr = e ? jr1 : jr0;
          const int lim = p.window ? seq + jr - p.window + 1 - pos0 : -(1 << 30);
          const int lo_ = min(max(lim, 0), 64), hi_ = min(max(ntk, 0), 64);
          const uint64_t bl = lo_ >= 64 ? ~0ull : (1ull << lo_) - 1ull, bh = hi_ >= 64 ? ~0ull : (1ull << hi_) - 1ull;
          const uint64_t w = (bh & ~bl) >> (2 * t), x0 = w << 7, x1 = w << 6;
          #pragma unroll
          for (int nn = 0; nn < 8; ++nn) {
            const uint32_t a = nn < 4 ? (uint32_t)x0 : (uint32_t)(x0 >> 32), b_ = nn < 4 ? (uint32_t)x1 : (uint32_t)(x1 >> 32);
            constexpr uint32_t S0 = 8u | 0u, S1 = 8u | 4u;
            const uint32_t sel = ((S0 + (nn & 3)) * 0x11u) | (((S1 + (nn & 3)) * 0x11u) << 8);
            uint32_t mk;
            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mk) : "r"(a), "r"(b_), "r"(sel));
            sh[nn][e] = (sh[nn][e] & mk) | (0xfc00fc00u & ~mk);
          }
        }
      } else {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = nn * 8 + 2 * t, jr = e ? jr1 : jr0;
          const int lim = p.window ? seq + jr - p.window + 1 - pos0 : -(1 << 30);
          const bool ok0 = newtile ? (r < L && r <= jr) : (r < ntk && r >= lim);
          const bool ok1 = newtile ? (r + 1 < L && r + 1 <= jr) : (r + 1 < ntk && r + 1 >= lim);
          sh[nn][e] = (ok0 ? (sh[nn][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][e] & 0xffff0000u) : 0xfc000000u);
        }
      }
      }
    }
    uint32_t q8[2][4];
    {
      constexpr float KC = (float)V1_C + 7.f + V1_SB / 800.f;
      const bool first = V1_FT && m0 < -1e29f && m1 < -1e29f;
      if constexpr (V1_PX) {
        const uint32_t x0 = hmax2u(hmax2u(hmax2u(sh[0][0], sh[1][0]), hmax2u(sh[2][0], sh[3][0])), hmax2u(hmax2u(sh[4][0], sh[5][0]), hmax2u(sh[6][0], sh[7][0])));
        const uint32_t x1 = hmax2u(hmax2u(hmax2u(sh[0][1], sh[1][1]), hmax2u(sh[2][1], sh[3][1])), hmax2u(hmax2u(sh[4][1], sh[5][1]), hmax2u(sh[6][1], sh[7][1])));
        uint32_t y = hmax2u(__byte_perm(x0, x1, 0x5410), __byte_perm(x0, x1, 0x7632));   // rows g | g + 8 over this lane
        bool upd = true;
        {
        y = hmax2u(y, __shfl_xor_sync(0xffffffff, y, 1)); y = hmax2u(y, __shfl_xor_sync(0xffffffff, y, 2));
        y = hmul2s(y, sl2h);
        }
        if constexpr (V1_PX == 2) {   // packed lazy: only when a row's max grows by > 2^TH
          const uint32_t dd = u9_hsub2(y, v1mh);
          upd = __any_sync(0xffffffff, !(fmaxf(__low2float(*(const __half2*)&dd), __high2float(*(const __half2*)&dd)) <= (float)V1_TH));
        }
        if (upd) {
          v1mh = hmax2u(v1mh, y);
          const uint32_t nq = u9_hsub2(vs3_h2bc(KC), v1mh);
          v1q0 = __byte_perm(nq, nq, 0x1010); v1q1 = __byte_perm(nq, nq, 0x3232);
          const float me0 = KC - __low2float(*(const __half2*)&nq), me1 = KC - __high2float(*(const __half2*)&nq);
          if (!first) {
            const float c0 = ex2(m0 - me0), c1 = ex2(m1 - me1);
            #pragma unroll
            for (int i = 0; i < NO; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
          }
          m0 = me0; m1 = me1;
        }
      } else {
        uint32_t x0 = sh[0][0], x1 = sh[0][1];
        #pragma unroll
        for (int nn = 1; nn < 8; ++nn) { x0 = hmax2u(x0, sh[nn][0]); x1 = hmax2u(x1, sh[nn][1]); }
        const uint32_t ym = hmax2u(vs3_hfma2(x0, sl2h, nm0), vs3_hfma2(x1, sl2h, nm1));
        const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
        if (__any_sync(0xffffffff, !(hmf <= (float)V1_TH))) {
          float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
          float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
          mx0 *= sl2; mx1 *= sl2;
          const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
          v1q0 = vs3_h2bc(KC - mn0); v1q1 = vs3_h2bc(KC - mn1);
          const float me0 = KC - __low2float(*(const __half2*)&v1q0), me1 = KC - __low2float(*(const __half2*)&v1q1);
          if (!first) {
            const float c0 = ex2(m0 - me0), c1 = ex2(m1 - me1);
            #pragma unroll
            for (int i = 0; i < NO; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
          }
          m0 = me0; m1 = me1; nm0 = vs3_h2bc(-me0); nm1 = vs3_h2bc(-me1);
        }
      }
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) { sh[nn][0] = u9_sch(sh[nn][0], sl2h, v1q0); sh[nn][1] = u9_sch(sh[nn][1], sl2h, v1q1); }
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        q8[kk][0] = __byte_perm(sh[4 * kk][0], sh[4 * kk + 1][0], 0x6420); q8[kk][1] = __byte_perm(sh[4 * kk][1], sh[4 * kk + 1][1], 0x6420);
        q8[kk][2] = __byte_perm(sh[4 * kk + 2][0], sh[4 * kk + 3][0], 0x6420); q8[kk][3] = __byte_perm(sh[4 * kk + 2][1], sh[4 * kk + 3][1], 0x6420);
      }
    }
    STAMP(12);
    if (t9k < 5) T9W(7 + 6 * t9k);
    if (V1_LB) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    wg_fence();
    u9_pv8(o, q8[0], wg_desc64(vtb0));
    u9_pv8(o, q8[1], wg_desc64(vtb0 + 32));
    wg_commit(); wg_wait0();
    STAMP(13);
    if (t9k < 5) T9W(8 + 6 * t9k);
    if (!V1_NB) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    if (t9k < 5) T9W(9 + 6 * t9k);
    } else
#endif
#if U9_F8
    if constexpr (HH && U9F) {
    uint32_t sh[8][2];
    const uint32_t skb = smem_u32(sk);
    B1S(1);
    wg_fence();
    vs3_hss(sh, wg_desc64(qsb), wg_desc64(skb), 0);
    if (B1_AB != 4) vs3_hss(sh, wg_desc64(qsb + 32), wg_desc64(skb + 32), 1);
    B1S(2);
    wg_commit();
    B1S(3);
    if (B1_AB != 5 && !B1_VL && !(B1_KV == 2 && U9F)) {
      uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
      const uint32_t svb = smem_u32(sv) + u9_ldo;
      ldsm4t(svb, r0, r1, r2, r3);
      ldsm4t(svb + 2048u, r4, r5, r6, r7);
      stsm4(u9_sto, __byte_perm(r0, r1, bd1s0), __byte_perm(r0, r1, bd1s1), __byte_perm(r2, r3, bd1s0), __byte_perm(r2, r3, bd1s1));
      stsm4(u9_sto ^ 32u, __byte_perm(r4, r5, bd1s0), __byte_perm(r4, r5, bd1s1), __byte_perm(r6, r7, bd1s0), __byte_perm(r6, r7, bd1s1));
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    B1S(4);
    wg_wait0();
    B1S(5);
    if (!U9_LB) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");   // S read K, VT complete: the slot is free
    STAMP(11);
    U4ST(wtid == 0 && t9k == 0, 10 + wg); U4CK(wtid == 0 && t9k == 0, 66 + wg);
    if (!U9_LB && !WS && rtl < ntl) issue(rtl, rn0, rn1);
    const int b1lx = p.window ? seq + (L - 1) - p.window + 1 - pos0 : -(1 << 30);   // b1 MK: keys below b1lx may be window-masked (some q row)
    const bool b1fe = !newtile && ntk >= TILE && b1lx <= 8, b1fc = !newtile && b1lx <= 0 && ntk >= TILE - 8;
#define B1_MASK8(NN) do { _Pragma("unroll") for (int e = 0; e < 2; ++e) { \
      const int r = (NN) * 8 + 2 * t, jr = e ? jr1 : jr0, lim = p.window ? seq + jr - p.window + 1 - pos0 : -(1 << 30); \
      const bool ok0 = r < ntk && r >= lim, ok1 = r + 1 < ntk && r + 1 >= lim; \
      sh[NN][e] = (ok0 ? (sh[NN][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[NN][e] & 0xffff0000u) : 0xfc000000u); } } while (0)
    if (!full && b1fe) B1_MASK8(0);        // window edge only (rank 0's first tile): keys 0..7
    else if (!full && b1fc) B1_MASK8(7);   // count only (a 56..63-key tile): keys 56..63
    else
#undef B1_MASK8
    if (!full) {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = nn * 8 + 2 * t, jr = e ? jr1 : jr0;
          const int lim = p.window ? seq + jr - p.window + 1 - pos0 : -(1 << 30);
          const bool ok0 = newtile ? (r < L && r <= jr) : (r < ntk && r >= lim);
          const bool ok1 = newtile ? (r + 1 < L && r + 1 <= jr) : (r + 1 < ntk && r + 1 >= lim);
          sh[nn][e] = (ok0 ? (sh[nn][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][e] & 0xffff0000u) : 0xfc000000u);
        }
      }
    }
    B1S(6);
    uint32_t q8[2][4];
    {
      const uint32_t x0 = hmax2u(hmax2u(hmax2u(sh[0][0], sh[1][0]), hmax2u(sh[2][0], sh[3][0])), hmax2u(hmax2u(sh[4][0], sh[5][0]), hmax2u(sh[6][0], sh[7][0])));
      const uint32_t x1 = hmax2u(hmax2u(hmax2u(sh[0][1], sh[1][1]), hmax2u(sh[2][1], sh[3][1])), hmax2u(hmax2u(sh[4][1], sh[5][1]), hmax2u(sh[6][1], sh[7][1])));
      uint32_t y = hmax2u(__byte_perm(x0, x1, 0x5410), __byte_perm(x0, x1, 0x7632));
      y = hmax2u(y, __shfl_xor_sync(0xffffffff, y, 1)); y = hmax2u(y, __shfl_xor_sync(0xffffffff, y, 2));
      mh = hmax2u(mh, hmul2s(y, sl2h));
      constexpr float KC = (float)U9_C + 7.f + U9_SB / 800.f;
      const uint32_t nq = u9_hsub2(vs3_h2bc(KC), mh);
      nq0 = __byte_perm(nq, nq, 0x1010); nq1 = __byte_perm(nq, nq, 0x3232);
      {
        const float me0 = KC - __low2float(*(const __half2*)&nq), me1 = KC - __high2float(*(const __half2*)&nq);
        const bool first = (J5_FT || U9_FT) && m0 < -1e29f && m1 < -1e29f;
        if (!first) {
          const float c0 = ex2(m0 - me0), c1 = ex2(m1 - me1);
          #pragma unroll
          for (int i = 0; i < NO; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
        }
        m0 = me0; m1 = me1;
      }
      B1S(7);
      #pragma unroll
      for (int nn = 0; nn < (U9_SP ? 4 : 8); ++nn) { sh[nn][0] = u9_sch(sh[nn][0], sl2h, nq0); sh[nn][1] = u9_sch(sh[nn][1], sl2h, nq1); }
      #pragma unroll
      for (int kk = 0; kk < (U9_SP ? 1 : 2); ++kk) {
        q8[kk][0] = __byte_perm(sh[4 * kk][0], sh[4 * kk + 1][0], 0x6420); q8[kk][1] = __byte_perm(sh[4 * kk][1], sh[4 * kk + 1][1], 0x6420);
        q8[kk][2] = __byte_perm(sh[4 * kk + 2][0], sh[4 * kk + 3][0], 0x6420); q8[kk][3] = __byte_perm(sh[4 * kk + 2][1], sh[4 * kk + 3][1], 0x6420);
      }
    }
    STAMP(12);
    U4ST(wtid == 0 && t9k == 0, 12 + wg); U4CK(wtid == 0 && t9k == 0, 68 + wg);
    B1S(8);
    if (U9_LB) {
      asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");   // VT complete (every warp's 16 dims)
      B1S(9);
      if (!WS && rtl < ntl) issue(rtl, rn0, rn1);
    }
    wg_fence();
    B1S(10);
    u9_pv8(o, q8[0], wg_desc64(vtb0));
    B1S(11);
    if (U9_SP) {
      #pragma unroll
      for (int nn = 4; nn < 8; ++nn) { sh[nn][0] = u9_sch(sh[nn][0], sl2h, nq0); sh[nn][1] = u9_sch(sh[nn][1], sl2h, nq1); }
      q8[1][0] = __byte_perm(sh[4][0], sh[5][0], 0x6420); q8[1][1] = __byte_perm(sh[4][1], sh[5][1], 0x6420);
      q8[1][2] = __byte_perm(sh[6][0], sh[7][0], 0x6420); q8[1][3] = __byte_perm(sh[6][1], sh[7][1], 0x6420);
      wg_fence();
    }
    if (B1_AB != 2) u9_pv8(o, q8[1], wg_desc64(vtb0 + 32));
    B1S(12);
    wg_commit();
    B1S(13);
    wg_wait0();
    B1S(14);
    STAMP(13);
    if (!B1_NB || rtl - RS + NWG < ntl) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");   // VT rebuilt / slot refilled next (b1 NB: only if this WG has another tile)
    B1S(15);
    } else
#endif
    if constexpr (HH) {
    uint32_t sh[8][2];
    const uint32_t skb = smem_u32(sk);
    wg_fence();
    vs3_hss(sh, wg_desc64(qsb), wg_desc64(skb), 0);
    vs3_hss(sh, wg_desc64(qsb + 32), wg_desc64(skb + 32), 1);
    wg_commit();
    build_vt(sv);
    wg_wait0();
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");   // S read K, the V^T build read V: the slot is free
    STAMP(11);
    U4ST(wtid == 0 && t9k == 0, 10 + wg); U4CK(wtid == 0 && t9k == 0, 66 + wg);
    if (t9k < 2) T9W(40 + t9k);
    if (!WS && rtl < ntl) issue(rtl, rn0, rn1);
    if (t9k < 5) T9W(6 + 6 * t9k);
    if (!full) {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = nn * 8 + 2 * t, jr = e ? jr1 : jr0;
          const int lim = p.window ? seq + jr - p.window + 1 - pos0 : -(1 << 30);
          const bool ok0 = newtile ? (r < L && r <= jr) : (r < ntk && r >= lim);
          const bool ok1 = newtile ? (r + 1 < L && r + 1 <= jr) : (r + 1 < ntk && r + 1 >= lim);
          sh[nn][e] = (ok0 ? (sh[nn][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][e] & 0xffff0000u) : 0xfc000000u);
        }
      }
    }
    {
      uint32_t x0 = sh[0][0], x1 = sh[0][1];
      #pragma unroll
      for (int nn = 1; nn < 8; ++nn) { x0 = hmax2u(x0, sh[nn][0]); x1 = hmax2u(x1, sh[nn][1]); }
      const uint32_t ym = hmax2u(vs3_hfma2(x0, sl2h, nm0), vs3_hfma2(x1, sl2h, nm1));
      const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
      if (__any_sync(0xffffffff, !(hmf <= 8.f))) {
        float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
        float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        mx0 *= sl2; mx1 *= sl2;
        const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
        const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
        const bool first = J5_FT && m0 < -1e29f && m1 < -1e29f;
        m0 = mn0; m1 = mn1; nm0 = vs3_h2bc(-mn0); nm1 = vs3_h2bc(-mn1);
        if (!first) {
        #pragma unroll
        for (int i = 0; i < NO; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
        }
      }
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) { sh[nn][0] = ex2h2(vs3_hfma2(sh[nn][0], sl2h, nm0)); sh[nn][1] = ex2h2(vs3_hfma2(sh[nn][1], sl2h, nm1)); }
    }
    STAMP(12);
    U4ST(wtid == 0 && t9k == 0, 12 + wg); U4CK(wtid == 0 && t9k == 0, 68 + wg);
    if (t9k < 5) T9W(7 + 6 * t9k);
    wg_fence();
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t pa[4] = {sh[2 * kk][0], sh[2 * kk][1], sh[2 * kk + 1][0], sh[2 * kk + 1][1]};
      vs3_n72(o, pa, VS3_VD(kk));
    }
    wg_commit(); wg_wait0();
    STAMP(13);
    if (t9k < 5) T9W(8 + 6 * t9k);
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");   // V^T rebuilt / slot refilled next
    if (t9k < 5) T9W(9 + 6 * t9k);
    } else {
    (void)rtl; (void)rn0; (void)rn1;
    float s[8][4];
    const uint32_t skb = smem_u32(sk), vtb = smem_u32(vt);
#ifdef SL2_PFENCE
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
#ifdef SL2_OPFENCE
    fence_acc(s); fence_acc(o);
#endif
#ifdef SL3_QREG
    uint32_t qr[2][4];
    load_qa(qr);
    wg_fence();
    wg_m64n64k32_e4m3(s, qr[0], wg_desc64(skb), 0);
    wg_m64n64k32_e4m3(s, qr[1], wg_desc64(skb + 32), 1);
#else
    wg_fence();
    wg_m64n64k32_e4m3_ss(s, wg_desc64(qsb), wg_desc64(skb), 0);
    wg_m64n64k32_e4m3_ss(s, wg_desc64(qsb + 32), wg_desc64(skb + 32), 1);
#endif
    wg_commit();
#ifdef SL2_OPFENCE
    fence_acc(s);
#endif
    build_vt(sv);
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    wg_wait0();
#ifdef SL2_OPFENCE
    fence_acc(s);
#endif
    if (!full) {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          int r = nn * 8 + 2 * t + (e & 1);
          int jr = (e < 2) ? jr0 : jr1;
          bool ok = newtile ? (r < L && r <= jr) : (r < ntk && (!p.window || pos0 + r >= seq + jr - p.window + 1));
          if (!ok) s[nn][e] = -INFINITY;
        }
      }
    }
    float mx0 = -1e30f, mx1 = -1e30f;
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) { mx0 = fmaxf(mx0, fmaxf(s[nn][0], s[nn][1])); mx1 = fmaxf(mx1, fmaxf(s[nn][2], s[nn][3])); }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    mx0 *= sl2; mx1 *= sl2;
    const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
    m0 = mn0; m1 = mn1; l0 *= c0; l1 *= c1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
    const float b0 = -mn0, b1 = -mn1;
    uint32_t ph[8][2], hs0 = 0u, hs1 = 0u;
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
      ph[nn][0] = ex2h2(f2h2(fmaf(s[nn][0], sl2, b0), fmaf(s[nn][1], sl2, b0)));
      ph[nn][1] = ex2h2(f2h2(fmaf(s[nn][2], sl2, b1), fmaf(s[nn][3], sl2, b1)));
      hs0 = hadd2u(hs0, ph[nn][0]); hs1 = hadd2u(hs1, ph[nn][1]);
    }
    l0 += h2sum(hs0); l1 += h2sum(hs1);
#ifdef SL2_OPFENCE
    fence_acc(o);
#endif
    wg_fence();
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t pa[4] = {ph[2 * kk][0], ph[2 * kk][1], ph[2 * kk + 1][0], ph[2 * kk + 1][1]};
      wg_m64n64k16_tb(o, pa, wg_desc(vtb + kk * 2048), 1);
    }
#ifdef SL2_OPFENCE
    fence_acc(o);
#endif
    wg_commit(); wg_wait0();
#ifdef SL2_OPFENCE
    fence_acc(o);
#endif
#if defined(SL2_OPFENCE) || defined(SL2_PHFENCE)
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) asm volatile("" : "+r"(ph[nn][0]), "+r"(ph[nn][1]) :: "memory");   // A regs live until the wait
#endif
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");   // V^T rebuilt / slot refilled next
    }
  };
  auto compute_new = [&]() {
    float s4[4];
    const uint32_t nkb = smem_u32(nt_s), vtb = smem_u32(vt);
#ifdef SL3_QREG
    uint32_t qr[2][4];
    load_qa(qr);
    wg_fence();
    wg_m64n8k32_e4m3(s4, qr[0], wg_desc64(nkb), 0);
    wg_m64n8k32_e4m3(s4, qr[1], wg_desc64(nkb + 32), 1);
#else
    wg_fence();
    wg_m64n8k32_e4m3_ss(s4, wg_desc64(qsb), wg_desc64(nkb), 0);
    wg_m64n8k32_e4m3_ss(s4, wg_desc64(qsb + 32), wg_desc64(nkb + 32), 1);
#endif
    wg_commit();
    if (wtid < 64) {
      const int tok = wtid >> 2, c4 = wtid & 3;
      const uint4 x = *(const uint4*)(nt_s + C::TB + swz64(tok, c4));
      uint8_t* dst = vt + tok * 128;
      *(uint4*)(dst + (((2 * c4) ^ (tok & 7)) << 4)) = vs3_cv(x.x, x.y);
      *(uint4*)(dst + (((2 * c4 + 1) ^ (tok & 7)) << 4)) = vs3_cv(x.z, x.w);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    wg_wait0();
    #pragma unroll
    for (int e = 0; e < 4; ++e) { const int r = 2 * t + (e & 1); if (r > ((e < 2) ? jr0 : jr1)) s4[e] = -INFINITY; }
    float mx0 = fmaxf(s4[0], s4[1]), mx1 = fmaxf(s4[2], s4[3]);
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    mx0 *= sl2; mx1 *= sl2;
    if constexpr (HH) {
#if V1_F8
    if constexpr (V1F) {
    constexpr float KC = (float)V1_C + 7.f + V1_SB / 800.f;
    const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
    v1q0 = vs3_h2bc(KC - mn0); v1q1 = vs3_h2bc(KC - mn1);
    const float me0 = KC - __low2float(*(const __half2*)&v1q0), me1 = KC - __low2float(*(const __half2*)&v1q1);
    { const __half2 h_ = __floats2half2_rn(mn0, mn1); v1mh = *(const uint32_t*)&h_; }
    const float c0 = ex2(m0 - me0), c1 = ex2(m1 - me1);
    m0 = me0; m1 = me1; nm0 = vs3_h2bc(-me0); nm1 = vs3_h2bc(-me1);
    #pragma unroll
    for (int i = 0; i < NO; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
    const uint32_t p0 = ex2h2(f2h2(fmaf(s4[0], sl2, (float)V1_C - me0), fmaf(s4[1], sl2, (float)V1_C - me0)));
    const uint32_t p1 = ex2h2(f2h2(fmaf(s4[2], sl2, (float)V1_C - me1), fmaf(s4[3], sl2, (float)V1_C - me1)));
    wg_fence();
    const uint32_t pa[4] = {p0, p1, 0u, 0u};
    vs3_n72(o, pa, VS3_VD(0));
    (void)vtb;
    } else {
#endif
    const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
    const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
    m0 = mn0; m1 = mn1; nm0 = vs3_h2bc(-mn0); nm1 = vs3_h2bc(-mn1);
    #pragma unroll
    for (int i = 0; i < NO; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
    const uint32_t p0 = ex2h2(f2h2(fmaf(s4[0], sl2, -mn0), fmaf(s4[1], sl2, -mn0)));
    const uint32_t p1 = ex2h2(f2h2(fmaf(s4[2], sl2, -mn1), fmaf(s4[3], sl2, -mn1)));
    wg_fence();
    const uint32_t pa[4] = {p0, p1, 0u, 0u};
    vs3_n72(o, pa, VS3_VD(0));
    (void)vtb;
#if V1_F8
    }
#endif
    } else {
    const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
    m0 = mn0; m1 = mn1; l0 *= c0; l1 *= c1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
    const uint32_t p0 = ex2h2(f2h2(fmaf(s4[0], sl2, -mn0), fmaf(s4[1], sl2, -mn0)));
    const uint32_t p1 = ex2h2(f2h2(fmaf(s4[2], sl2, -mn1), fmaf(s4[3], sl2, -mn1)));
    l0 += h2sum(p0); l1 += h2sum(p1);
    wg_fence();
    const uint32_t pa[4] = {p0, p1, 0u, 0u};
    wg_m64n64k16_tb(o, pa, wg_desc(vtb), 1);
    }
    wg_commit(); wg_wait0();
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
  };
#ifdef SL3_P2
  if (false) { compute_new(); }
#else
#if U6_NR == 2
  if (U6NR && !NEWOWN && is_last && wg == NWG - 2) {
    const int r = 64 + (wtid >> 3), c8 = tid & 7;
    const uint4 xr = xra[1];
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
    #pragma unroll
    for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const int rr = r - 64, j = rr >> 1, kind = 1 + (rr & 1);
    if (kind < 2) {
      float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 8; ++q) x[q] *= rs;
      if (p.inv_freq) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 csn = rtab[j * 32 + 4 * c8 + q];
          const float cs = csn.x, sn = csn.y;
          float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
          x[2 * q] = y0; x[2 * q + 1] = y1;
        }
      }
    }
    float sc = 1.f / (kind == 1 ? kscale : vscale);
    uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
    uint8_t* dst = nt_s + (kind == 2 ? C::TB : 0);
    *(uint2*)(dst + swz64(j, c8 >> 1) + 8 * (c8 & 1)) = v;
    *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crowa[1] * rowB + kvh * 64 + 8 * c8) = v;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");   // every WG2 thread is done with the table before its V^T builds
    asm volatile("bar.arrive 11, 256;\n" ::: "memory");
  }
  if (U6NR && !NEWOWN && is_last && wg == NWG - 1) {
    *(uint32_t*)(nt_s + C::TB + (8 + (wtid >> 4)) * 64 + (wtid & 15) * 4) = 0u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync 11, 256;\n" ::: "memory");
  }
#elif U6_NR
  if (U6NR && !NEWOWN && is_last && wg == NWG - 1) {
    {
      const int r = 64 + (wtid >> 3), c8 = tid & 7;
      const uint4 xr = xra[1];
      float x[8];
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
      #pragma unroll
      for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
      ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
      const int rr = r - 64, j = rr >> 1, kind = 1 + (rr & 1);
      if (kind < 2) {
        float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= rs;
        if (p.inv_freq) {
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            float cs, sn;
            const float ang = __fmul_rn((float)(seq + j), q == 0 ? ifq.x : q == 1 ? ifq.y : q == 2 ? ifq.z : ifq.w);
            const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
            __sincosf((float)fma(-kq, 6.283185307179586, ad), &sn, &cs);
            float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
            x[2 * q] = y0; x[2 * q + 1] = y1;
          }
        }
      }
      float sc = 1.f / (kind == 1 ? kscale : vscale);
      uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
      uint8_t* dst = nt_s + (kind == 2 ? C::TB : 0);
      *(uint2*)(dst + swz64(j, c8 >> 1) + 8 * (c8 & 1)) = v;
      *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crowa[1] * rowB + kvh * 64 + 8 * c8) = v;
    }
    for (int i = wtid; i < 2 * 56 * 16; i += 128) {
      int kv = i / (56 * 16), rem = i % (56 * 16);
      *(uint32_t*)(nt_s + kv * C::TB + (8 + rem / 16) * 64 + (rem % 16) * 4) = 0u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // generic writes -> the async proxy (compute_new's wgmma)
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
  }
#endif
  if (!NEWOWN && is_last && wg == NWG - 1) { CUSCOPE_BEGIN(8); compute_new(); CUSCOPE_END(8); }
#endif
  T9W(0);
  for (int tl = wg; tl < ntl; tl += NWG) {
    const int n0 = WS ? 0 : pte(tl + RS, 0), n1 = WS ? 0 : pte(tl + RS, 1);
    t9k = (tl - wg) / NWG;
    if (t9k < 5) T9W(4 + 6 * t9k);
    CUSCOPE_BEGIN(4);
    mb_waitp(bar0 + 8 * (tl & (RS - 1)), (tl / RS) & 1);
    B1S(0);
    CUSCOPE_END(4);
    if (t9k < 5) T9W(5 + 6 * t9k);
    if (tl == wg) STAMP(1);
    PE1TC(tl == wg, 6);
    if (tl == wg) { U4ST(wtid == 0, 8 + wg); U4CK(wtid == 0, 64 + wg); }
    CUSCOPE_BEGIN(3);
    const uint8_t* sk = stage + (tl & (RS - 1)) * 2 * C::TB;
    const int ntk = min(TILE, ntok - tl * TILE);
    const int pos0 = start + lo + tl * TILE;
    const bool full = ntk == TILE && (!p.window || pos0 >= seq + (L - 1) - p.window + 1);
    if constexpr (HH && VS3_ER) {
    if (B1_AB == 1 && U9F && wg == 1) { } else
    compute(sk, sk + C::TB, ntk, full, pos0, false, tl + RS, n0, n1);
    CUSCOPE_END(3);
    } else {
    compute(sk, sk + C::TB, ntk, full, pos0, false);
    CUSCOPE_END(3);
    if (tl + RS < ntl) issue(tl + RS, n0, n1);
    }
  }
  STAMP(4);
  B1S(16);
  U4ST(wtid == 0, 14 + wg); U4CK(wtid == 0, 70 + wg);
  T9W(1);
  if constexpr (T9S) {
    if (wtid == 0 && p.dbg) {
      long long* w_ = p.dbg + 65536 + ((size_t)(blockIdx.x * gridDim.y + blockIdx.y) * 5 + wg) * 48;
      unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));
      w_[2] = sm_ + 1; w_[3] = wg < ntl ? (ntl - wg + NWG - 1) / NWG : 0; w_[38] = rk + 1;
    }
  }
  CUSCOPE_BEGIN(5);
  if constexpr (HH) {
  l0 = o[8][0]; l1 = o[8][2];
#if U9_F8
  if constexpr (U9F) { m0 -= (float)U9_C; m1 -= (float)U9_C; }
#endif
#if V1_F8
  if constexpr (V1F) { m0 -= (float)V1_C; m1 -= (float)V1_C; }
#endif
  } else {
  l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
  l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
  }
  if constexpr (NWG > 1) {
    if (J5_RF && SPL && !DP && L8_SYM) {
      CUSCOPE_BEGIN(11);
      float2* xo1 = (float2*)(stage + 2 * C::TB);
      float2* xo0 = (float2*)(stage + 4 * C::TB);
      float2* xml = (float2*)(stage + 6 * C::TB);
      const int rrs = wg ? 0 : 1;
      float2* xw = wg ? xo1 : xo0;
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) xw[nn * 128 + wtid] = make_float2(o[nn][2 * rrs], o[nn][2 * rrs + 1]);
      xml[wg * 128 + wtid] = rrs ? make_float2(m1, l1) : make_float2(m0, l0);
      STAMP(9);
      asm volatile("bar.sync 10, 256;\n" ::: "memory");
      B1S(17);
      {
        const int rr = wg;
        const float2* xs = wg ? xo0 : xo1;
        const float2 mlo = xml[(1 - wg) * 128 + wtid];
        const float ma = rr ? m1 : m0, la = rr ? l1 : l0;
        const float M = fmaxf(ma, mlo.x);
        const float fa = ex2(ma - M), fb = ex2(mlo.x - M);
        const float Lr = la * fa + mlo.y * fb;
        const float ir = Lr > 0.f ? __fdividef(1.f, Lr) : 0.f;
        const float ga = fa * ir, gb = fb * ir;
        const int R = mt * 16 + g + 8 * rr, owner = R / RPR, srow = rk * RPR + R % RPR;
        uint32_t x[8];
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) {
          const float2 v = xs[nn * 128 + wtid];
          x[nn] = h2pack(fmaf(o[nn][2 * rr], ga, v.x * gb), fmaf(o[nn][2 * rr + 1], ga, v.y * gb));
        }
        const uint32_t ra = smem_u32(slot + srow * 128 + 32 * t), rmb = mapa(mbr, owner);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(mapa(ra, owner)),
                     "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(rmb) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(mapa(ra + 16, owner)),
                     "r"(x[4]), "r"(x[5]), "r"(x[6]), "r"(x[7]), "r"(rmb) : "memory");
        if (t == 0) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                                 :: "r"(mapa(smem_u32(slot + MLO + srow * 8), owner)), "f"(M), "f"(Lr), "r"(rmb) : "memory");
      }
      STAMP(10);
      B1S(18);
      {
        float* sn = (float*)(ex + C::VT + 2 * C::TB);
        const int it = tid;
        const int dc = it & 7, jj = (it >> 3) & 7, rr = it >> 6, R = rk * RPR + rr;
        const uint2 qv = *(const uint2*)(qs + swz64(R, dc >> 1) + 8 * (dc & 1));
        const uint2 kv = *(const uint2*)(nt_s + swz64(jj, dc >> 1) + 8 * (dc & 1));
        float acc = 0.f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
          const uint32_t qh2 = (h & 1) ? up_hi(h < 2 ? qv.x : qv.y) : up_lo(h < 2 ? qv.x : qv.y);
          const uint32_t kh2 = (h & 1) ? up_hi(h < 2 ? kv.x : kv.y) : up_lo(h < 2 ? kv.x : kv.y);
          const float2 qf = __half22float2(*(const __half2*)&qh2), kf = __half22float2(*(const __half2*)&kh2);
          acc = fmaf(qf.x, kf.x, acc); acc = fmaf(qf.y, kf.y, acc);
        }
        acc += __shfl_xor_sync(0xffffffff, acc, 1); acc += __shfl_xor_sync(0xffffffff, acc, 2); acc += __shfl_xor_sync(0xffffffff, acc, 4);
        if (dc == 0 && rr < RPR) sn[rr * 8 + jj] = jj <= (R >> 3) ? acc * sl2 : -INFINITY;
      }
      cp_wait<0>();
      __syncthreads();
      CUSCOPE_END(11);
    } else if (J5_RF && SPL && !DP) {
      CUSCOPE_BEGIN(11);
      float4* xr = (float4*)(stage + 2 * C::TB);
      if (wg == (VT1SW ? 0 : 1)) {
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) VT1X(nn)[wtid] = make_float4(o[nn][0], o[nn][1], o[nn][2], o[nn][3]);
        VT1X(8)[wtid] = make_float4(m0, l0, m1, l1);
        DBGX(if (p.dbg && tid == 128) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 14] = gtime();)
        B1S(17);
        asm volatile("bar.arrive 10, 256;\n" ::: "memory");
        if constexpr (B1_NB && U9F) asm volatile("bar.sync 2, 128;\n" ::: "memory");   // b1 NB: every WG1 warp's PV done before sn overwrites V^T rows
        float* sn = (float*)(ex + C::VT + VT1SNO);
        #pragma unroll 1
        for (int it = wtid; it < RPR * 64; it += 128) {
          const int dc = it & 7, jj = (it >> 3) & 7, rr = it >> 6, R = rk * RPR + rr;
          const uint2 qv = *(const uint2*)(qs + swz64(R, dc >> 1) + 8 * (dc & 1));
          const uint2 kv = *(const uint2*)(nt_s + swz64(jj, dc >> 1) + 8 * (dc & 1));
          float acc = 0.f;
          #pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint32_t qh2 = (h & 1) ? up_hi(h < 2 ? qv.x : qv.y) : up_lo(h < 2 ? qv.x : qv.y);
            const uint32_t kh2 = (h & 1) ? up_hi(h < 2 ? kv.x : kv.y) : up_lo(h < 2 ? kv.x : kv.y);
            const float2 qf = __half22float2(*(const __half2*)&qh2), kf = __half22float2(*(const __half2*)&kh2);
            acc = fmaf(qf.x, kf.x, acc); acc = fmaf(qf.y, kf.y, acc);
          }
          acc += __shfl_xor_sync(0xffffffff, acc, 1); acc += __shfl_xor_sync(0xffffffff, acc, 2); acc += __shfl_xor_sync(0xffffffff, acc, 4);
          if (dc == 0) sn[rr * 8 + jj] = jj <= (R >> 3) ? acc * sl2 : -INFINITY;
        }
        B1S(27);
      } else {
        STAMP(9);
        asm volatile("bar.sync 10, 256;\n" ::: "memory");
        B1S(17);
        float4 q4[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) q4[k] = VT1X(k)[wtid];
        const float M0 = fmaxf(m0, q4[8].x), M1 = fmaxf(m1, q4[8].z);
        const float fa0 = ex2(m0 - M0), fb0 = ex2(q4[8].x - M0), fa1 = ex2(m1 - M1), fb1 = ex2(q4[8].z - M1);
        const float L0 = l0 * fa0 + q4[8].y * fb0, L1 = l1 * fa1 + q4[8].w * fb1;
        const float i0 = VT1UN ? 0.0078125f : L0 > 0.f ? __fdividef(1.f, L0) : 0.f, i1 = VT1UN ? 0.0078125f : L1 > 0.f ? __fdividef(1.f, L1) : 0.f;   // vt1 UN: 2^-7, exact
        const float ga0 = fa0 * i0, gb0 = fb0 * i0, ga1 = fa1 * i1, gb1 = fb1 * i1;
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int R = mt * 16 + g + 8 * rr, owner = R / RPR, srow = rk * RPR + R % RPR;
          const float ga = rr ? ga1 : ga0, gb = rr ? gb1 : gb0;
          uint32_t x[8];
          #pragma unroll
          for (int nn = 0; nn < 8; ++nn)
            x[nn] = h2pack(fmaf(o[nn][2 * rr], ga, (rr ? q4[nn].z : q4[nn].x) * gb), fmaf(o[nn][2 * rr + 1], ga, (rr ? q4[nn].w : q4[nn].y) * gb));
          const uint32_t ra = smem_u32(slot + srow * 128 + 32 * t), rmb = mapa(mbr, owner);
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(mapa(ra, owner)),
                       "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(rmb) : "memory");
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(mapa(ra + 16, owner)),
                       "r"(x[4]), "r"(x[5]), "r"(x[6]), "r"(x[7]), "r"(rmb) : "memory");
          if (t == 0) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                                   :: "r"(mapa(smem_u32(slot + MLO + srow * 8), owner)), "f"(VT1UN ? (rr ? M1 : M0) + 7.f : (rr ? M1 : M0)), "f"(VT1UN ? (rr ? L1 : L0) * 0.0078125f : (rr ? L1 : L0)), "r"(rmb) : "memory");
        }
        STAMP(10);
        B1S(18);
      }
      cp_wait<0>();
      if constexpr (XW) asm volatile("bar.sync 8, 256;\n" ::: "memory"); else
      __syncthreads();
      B1S(28);
      CUSCOPE_END(11);
    } else if (PUSH && DP) {
      CUSCOPE_BEGIN(14);
      cp_wait<0>();
      if constexpr (!SPL) cl_wait();
      if (VS4_DPS && NWG == 2) {
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int R = mt * 16 + g + 8 * rr;
          const float lv = rr ? l1 : l0, il = lv > 0.f ? __frcp_rn(lv) : 0.f;
          #pragma unroll
          for (int nn = 0; nn < 8; ++nn) *(uint32_t*)(vt + R * 128 + ((nn ^ (R & 7)) << 4) + 4 * t) = h2pack(o[nn][2 * rr] * il, o[nn][2 * rr + 1] * il);
          if (t == 0) {
            const int owner = R / RPR, srow = (rk * NWG + wg) * RPR + R % RPR;
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                         :: "r"(mapa(smem_u32(slot + 64 * NWG * 128 + srow * 8), owner)), "f"(rr ? m1 : m0), "f"(lv), "r"(mapa(mbr, owner)) : "memory");
          }
        }
        asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int it = wtid + 128 * k, R = it >> 3, c = it & 7, owner = R / RPR, srow = (rk * NWG + wg) * RPR + R % RPR;
          const uint4 v = *(const uint4*)(vt + R * 128 + ((c ^ (R & 7)) << 4));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(mapa(smem_u32(slot + srow * 128 + c * 16), owner)),
                       "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(mapa(mbr, owner)) : "memory");
        }
      } else
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int R = mt * 16 + g + 8 * rr, owner = R / RPR, srow = (rk * NWG + wg) * RPR + R % RPR;
        const float lv = rr ? l1 : l0, il = lv > 0.f ? __frcp_rn(lv) : 0.f;
        const uint32_t base = mapa(smem_u32(slot + srow * 128), owner), rmb = mapa(mbr, owner);
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(base + (8 * nn + 2 * t) * 2),
                       "r"(h2pack(o[nn][2 * rr] * il, o[nn][2 * rr + 1] * il)), "r"(rmb) : "memory");
        if (t == 0) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                                 :: "r"(mapa(smem_u32(slot + 64 * NWG * 128 + srow * 8), owner)), "f"(rr ? m1 : m0), "f"(lv), "r"(rmb) : "memory");
      }
      if (NEWOWN) {
        float* sn = (float*)(nt_s + 2048);
        #pragma unroll 1
        for (int it = tid; it < RPR * 64; it += NT) {
          const int dc = it & 7, jj = (it >> 3) & 7, rr = it >> 6, R = rk * RPR + rr;
          const uint2 qv = *(const uint2*)(qs + swz64(R, dc >> 1) + 8 * (dc & 1));
          const uint2 kv = *(const uint2*)(nt_s + swz64(jj, dc >> 1) + 8 * (dc & 1));
          float acc = 0.f;
          #pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint32_t qh2 = (h & 1) ? up_hi(h < 2 ? qv.x : qv.y) : up_lo(h < 2 ? qv.x : qv.y);
            const uint32_t kh2 = (h & 1) ? up_hi(h < 2 ? kv.x : kv.y) : up_lo(h < 2 ? kv.x : kv.y);
            const float2 qf = __half22float2(*(const __half2*)&qh2), kf = __half22float2(*(const __half2*)&kh2);
            acc = fmaf(qf.x, kf.x, acc); acc = fmaf(qf.y, kf.y, acc);
          }
          acc += __shfl_xor_sync(0xffffffff, acc, 1); acc += __shfl_xor_sync(0xffffffff, acc, 2); acc += __shfl_xor_sync(0xffffffff, acc, 4);
          if (dc == 0) sn[rr * 8 + jj] = jj <= (R >> 3) ? acc * sl2 : -INFINITY;
        }
      }
      __syncthreads();
      CUSCOPE_END(14);
#if U6_TF
    } else if (U6TF && PUSH) {
      {
        float* xw = (float*)(stage + (wg + 4 * (mt >> 1)) * 2 * C::TB + (mt & 1) * 4096);
        float2* mlw = (float2*)(ex + C::VT + wg * 2 * C::TB + mt * 128);
        if constexpr (MI1TP) {   // mi1 TP: the two 16 B halves of 32 B chunks 4..7 swapped (the fold's LDS.128 then cover all 32 banks)
          #pragma unroll
          for (int nn = 0; nn < 8; ++nn) {
            const int k_ = nn ^ g, f_ = 8 * k_ + ((2 * t) ^ (k_ & 4));
            *(float2*)(xw + g * 64 + f_) = make_float2(o[nn][0], o[nn][1]);
            *(float2*)(xw + (g + 8) * 64 + f_) = make_float2(o[nn][2], o[nn][3]);
          }
        } else
        {
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) {
          *(float2*)(xw + g * 64 + 8 * (nn ^ g) + 2 * t) = make_float2(o[nn][0], o[nn][1]);
          *(float2*)(xw + (g + 8) * 64 + 8 * (nn ^ g) + 2 * t) = make_float2(o[nn][2], o[nn][3]);
        }
        }
        if (t == 0) { mlw[g] = make_float2(m0, l0); mlw[g + 8] = make_float2(m1, l1); }
      }
      T9W(45);
      asm volatile("bar.sync %0, 128;\n" :: "r"(12 + mt) : "memory");   // the group's 4 warps staged
      if (mt == 0 && wtid == 0) U6W(25);
      if constexpr (!SPL) cl_wait();
      {
        const int lr = 4 * wg + (lane >> 3), c = lane & 7, R = mt * 16 + lr;
        float2 mw[NWG];
        float M = -1e30f;
        #pragma unroll
        for (int w = 0; w < NWG; ++w) { mw[w] = ((const float2*)(ex + C::VT + w * 2 * C::TB + mt * 128))[lr]; M = fmaxf(M, mw[w].x); }
        float acc[8], Ls = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.f;
        #pragma unroll
        for (int w = 0; w < NWG; ++w) {
          const float f = ex2(mw[w].x - M);
          Ls += f * mw[w].y;
          const float4* src = (const float4*)((const float*)(stage + (w + 4 * (mt >> 1)) * 2 * C::TB + (mt & 1) * 4096) + lr * 64 + 8 * (c ^ (lr & 7)));
          const int h_ = MI1TP ? ((c ^ (lr & 7)) >> 2) & 1 : 0;
          const float4 a = src[h_], bq = src[h_ ^ 1];
          acc[0] += f * a.x; acc[1] += f * a.y; acc[2] += f * a.z; acc[3] += f * a.w;
          acc[4] += f * bq.x; acc[5] += f * bq.y; acc[6] += f * bq.z; acc[7] += f * bq.w;
        }
        const float il = Ls > 0.f ? ((S4_E & 32) ? s4_rcp(Ls) : __frcp_rn(Ls)) : 0.f;
        int owner, srow;
        if (((S4_E & 32) && PG1 && NWG == 4) && CL <= 4) { owner = (R >= RPR) + (R >= 2 * RPR) + (R >= 3 * RPR); srow = rk * RPR + R - owner * RPR; }
        else { owner = R / RPR; srow = rk * RPR + R % RPR; }
        const uint32_t ra = mapa(smem_u32(slot + srow * 128 + c * 16), owner), rmb = mapa(mbr, owner);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(ra),
                     "r"(h2pack(acc[0] * il, acc[1] * il)), "r"(h2pack(acc[2] * il, acc[3] * il)),
                     "r"(h2pack(acc[4] * il, acc[5] * il)), "r"(h2pack(acc[6] * il, acc[7] * il)), "r"(rmb) : "memory");
        if (c == 0) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                                 :: "r"(mapa(smem_u32(slot + MLO + srow * 8), owner)), "f"(M), "f"(Ls), "r"(rmb) : "memory");
      }
      if (mt == 0 && wtid == 0) U6W(28);
      cp_wait<0>();
      if (CL > 4) asm volatile("bar.sync 8, 512;\n" ::: "memory");   // other cluster sizes: gate rows read across threads
      T9W(44);
#endif
    } else if (PUSH) {
      CUSCOPE_BEGIN(11);
      if constexpr (WS) asm volatile("bar.sync 8, 512;\n" ::: "memory"); else __syncthreads();   // t9: consumers only
      T9W(45);
      CUSCOPE_END(11);
      CUSCOPE_BEGIN(12);
      float* xw = (float*)stage + wg * 4096;
#if defined(SL2_MLB_Q)
      float2* mlb = (float2*)(ex + C::Q);
#elif defined(SL2_MLB_VT)
      float2* mlb = (float2*)(ex + C::VT + 2 * C::TB);
#else
      float2* mlb = (float2*)(ex + (NEWOWN ? C::VT + 2 * C::TB : C::Q));
#endif
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        *(float2*)(xw + r0 * 64 + 8 * (nn ^ (r0 & 7)) + 2 * t) = make_float2(o[nn][0], o[nn][1]);
        *(float2*)(xw + r1 * 64 + 8 * (nn ^ (r1 & 7)) + 2 * t) = make_float2(o[nn][2], o[nn][3]);
      }
      if (t == 0) { mlb[wg * 64 + mt * 16 + g] = make_float2(m0, l0); mlb[wg * 64 + mt * 16 + g + 8] = make_float2(m1, l1); }
      CUSCOPE_END(12);
      CUSCOPE_BEGIN(13);
      cp_wait<0>();
      if constexpr (WS) asm volatile("bar.sync 8, 512;\n" ::: "memory"); else __syncthreads();   // t9: consumers only
      if constexpr (!SPL) cl_wait();
      CUSCOPE_END(13);
      STAMP(9);
      CUSCOPE_BEGIN(14);
#ifdef SL3_FOLD2
      if (NT == 256) {
        float2 mw2[2][NWG];
        float4 a2[2][NWG], b2[2][NWG];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int it = tid + u * NT, R = it >> 3, c = it & 7;
          #pragma unroll
          for (int w = 0; w < NWG; ++w) {
            mw2[u][w] = mlb[w * 64 + R];
            const float4* src = (const float4*)((const float*)stage + w * 4096 + R * 64 + 8 * (c ^ (R & 7)));
            a2[u][w] = src[0]; b2[u][w] = src[1];
          }
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int it = tid + u * NT, R = it >> 3, c = it & 7;
          float M = -1e30f;
          #pragma unroll
          for (int w = 0; w < NWG; ++w) M = fmaxf(M, mw2[u][w].x);
          float acc[8], Ls = 0.f;
          #pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] = 0.f;
          #pragma unroll
          for (int w = 0; w < NWG; ++w) {
            const float f = ex2(mw2[u][w].x - M);
            Ls += f * mw2[u][w].y;
            const float4 a = a2[u][w], bq = b2[u][w];
            acc[0] += f * a.x; acc[1] += f * a.y; acc[2] += f * a.z; acc[3] += f * a.w;
            acc[4] += f * bq.x; acc[5] += f * bq.y; acc[6] += f * bq.z; acc[7] += f * bq.w;
          }
          const float il = Ls > 0.f ? __frcp_rn(Ls) : 0.f;
          const int owner = R / RPR, srow = rk * RPR + R % RPR;
          const uint32_t ra = mapa(smem_u32(slot + srow * 128 + c * 16), owner), rmb = mapa(mbr, owner);
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(ra),
                       "r"(h2pack(acc[0] * il, acc[1] * il)), "r"(h2pack(acc[2] * il, acc[3] * il)),
                       "r"(h2pack(acc[4] * il, acc[5] * il)), "r"(h2pack(acc[6] * il, acc[7] * il)), "r"(rmb) : "memory");
          if (c == 0) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                                   :: "r"(mapa(smem_u32(slot + MLO + srow * 8), owner)), "f"(M), "f"(Ls), "r"(rmb) : "memory");
        }
      } else
#endif
      #pragma unroll 1
      for (int it = tid; it < 512; it += NT) {
        const int R = it >> 3, c = it & 7;
        float2 mw[NWG];
        float M = -1e30f;
        #pragma unroll
        for (int w = 0; w < NWG; ++w) { mw[w] = mlb[w * 64 + R]; M = fmaxf(M, mw[w].x); }
        float acc[8], Ls = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.f;
        #pragma unroll
        for (int w = 0; w < NWG; ++w) {
          const float f = ex2(mw[w].x - M);
          Ls += f * mw[w].y;
          const float4* src = (const float4*)((const float*)stage + w * 4096 + R * 64 + 8 * (c ^ (R & 7)));
          const float4 a = src[0], bq = src[1];
          acc[0] += f * a.x; acc[1] += f * a.y; acc[2] += f * a.z; acc[3] += f * a.w;
          acc[4] += f * bq.x; acc[5] += f * bq.y; acc[6] += f * bq.z; acc[7] += f * bq.w;
        }
        const float il = Ls > 0.f ? (((S4_E & 32) && PG1 && NWG == 4) ? s4_rcp(Ls) : __frcp_rn(Ls)) : 0.f;
#ifdef SL3_DBG_SELF
        const int owner = rk, srow = R;
#else
        int owner, srow;
        if (((S4_E & 32) && PG1 && NWG == 4) && CL <= 4) {
          owner = (R >= RPR) + (R >= 2 * RPR) + (R >= 3 * RPR); srow = rk * RPR + R - owner * RPR;
        } else { owner = R / RPR; srow = rk * RPR + R % RPR; }
#endif
        const uint32_t ra = mapa(smem_u32(slot + srow * 128 + c * 16), owner), rmb = mapa(mbr, owner);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(ra),
                     "r"(h2pack(acc[0] * il, acc[1] * il)), "r"(h2pack(acc[2] * il, acc[3] * il)),
                     "r"(h2pack(acc[4] * il, acc[5] * il)), "r"(h2pack(acc[6] * il, acc[7] * il)), "r"(rmb) : "memory");
        if (c == 0) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                                 :: "r"(mapa(smem_u32(slot + MLO + srow * 8), owner)), "f"(M), "f"(Ls), "r"(rmb) : "memory");
      }
      STAMP(10);
      T9W(44);
      CUSCOPE_END(14);
      CUSCOPE_BEGIN(15);
      if (NEWOWN && !VS4_NE) {
        float* sn = (float*)(DP ? nt_s + 2048 : ex + C::VT);
        #pragma unroll 1
        for (int it = tid; it < RPR * 64; it += NT) {
          const int dc = it & 7, jj = (it >> 3) & 7, rr = it >> 6, R = rk * RPR + rr;
#ifdef SL3_QREG
          const uint2 qv = *(const uint2*)(qs + R * 64 + 8 * dc);
#else
          const uint2 qv = *(const uint2*)(qs + swz64(R, dc >> 1) + 8 * (dc & 1));
#endif
          const uint2 kv = *(const uint2*)(nt_s + swz64(jj, dc >> 1) + 8 * (dc & 1));
          float acc = 0.f;
          #pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint32_t qh2 = (h & 1) ? up_hi(h < 2 ? qv.x : qv.y) : up_lo(h < 2 ? qv.x : qv.y);
            const uint32_t kh2 = (h & 1) ? up_hi(h < 2 ? kv.x : kv.y) : up_lo(h < 2 ? kv.x : kv.y);
            const float2 qf = __half22float2(*(const __half2*)&qh2), kf = __half22float2(*(const __half2*)&kh2);
            acc = fmaf(qf.x, kf.x, acc); acc = fmaf(qf.y, kf.y, acc);
          }
          acc += __shfl_xor_sync(0xffffffff, acc, 1); acc += __shfl_xor_sync(0xffffffff, acc, 2); acc += __shfl_xor_sync(0xffffffff, acc, 4);
          if (dc == 0) sn[rr * 8 + jj] = jj <= (R >> 3) ? acc * sl2 : -INFINITY;
        }
        __syncthreads();
      }
      CUSCOPE_END(15);
    } else {
    __syncthreads();
    if (wg > 0) {
      float* xb = (float*)stage + (wg - 1) * 64 * 66 + (mt * 16) * 66;
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) { const int d = 8 * nn + 2 * t + e; xb[g * 66 + d] = o[nn][e]; xb[(g + 8) * 66 + d] = o[nn][2 + e]; }
      }
      if (t == 0) { xb[g * 66 + 64] = m0; xb[g * 66 + 65] = l0; xb[(g + 8) * 66 + 64] = m1; xb[(g + 8) * 66 + 65] = l1; }
    }
    __syncthreads();
    if (wg == 0) {
      #pragma unroll 1
      for (int w = 1; w < NWG; ++w) {
        const float* xb = (const float*)stage + (w - 1) * 64 * 66 + (mt * 16) * 66;
        const float mb0 = xb[g * 66 + 64], lb0 = xb[g * 66 + 65], mb1 = xb[(g + 8) * 66 + 64], lb1 = xb[(g + 8) * 66 + 65];
        const float M0 = fmaxf(m0, mb0), M1 = fmaxf(m1, mb1);
        const float fa0 = ex2(m0 - M0), fb0 = ex2(mb0 - M0), fa1 = ex2(m1 - M1), fb1 = ex2(mb1 - M1);
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) {
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int d = 8 * nn + 2 * t + e;
            o[nn][e] = o[nn][e] * fa0 + xb[g * 66 + d] * fb0;
            o[nn][2 + e] = o[nn][2 + e] * fa1 + xb[(g + 8) * 66 + d] * fb1;
          }
        }
        m0 = M0; m1 = M1; l0 = l0 * fa0 + lb0 * fb0; l1 = l1 * fa1 + lb1 * fb1;
      }
    }
    __syncthreads();
    }
  }
  if (PUSH) {
    if constexpr (NWG == 1) {
    cp_wait<0>();
    cl_wait();
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int R = mt * 16 + g + 8 * rr, owner = R / RPR, srow = rk * RPR + R % RPR;
      const float il = (rr ? l1 : l0) > 0.f ? 1.f / (rr ? l1 : l0) : 0.f;
      const uint32_t base = mapa(smem_u32(slot + srow * 128), owner);
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn)
        asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(base + (8 * nn + 2 * t) * 2), "r"(h2pack(o[nn][2 * rr] * il, o[nn][2 * rr + 1] * il)) : "memory");
      if (t == 0) st_cl2(mapa(smem_u32(slot + MLO + srow * 8), owner), rr ? m1 : m0, rr ? l1 : l0);
    }
    }
    STAMP(5);
    CUSCOPE_END(5);
    float sgv[4] = {0.f, 0.f, 0.f, 0.f};
    constexpr bool S4K2 = ((S4_E & 4) || (VT1_S4 && U9F)) && L8_EPI2 && J5_EPI && J5_RF && SPL;
    constexpr bool S4K4 = (S4_E & 8) && PG1 && NWG == 4;
    const bool s4k2 = S4K2 && MBP && !DP && NEWOWN && NPT == 16;
    const bool s4k4 = S4K4 && MBP && !DP && !NEWOWN && NPT <= 4;
    if (VS4_SG && MBP && NPT <= 16 && !s4k4) {
      const int rr = (L8_EPI2 && J5_EPI && !DP && NPT == 16) ? warp : 2 * warp + (lane >> 4), hl = lane & 15;
      if (rr < NOWN) {
        const int dA = SPL ? 16 * (hl & 3) + 2 * (hl >> 2) : 4 * hl, dB = SPL ? dA + 8 : 4 * hl + 2;
        const uint2 gr = make_uint2(*(const uint32_t*)(gsm + rr * 64 + dA), *(const uint32_t*)(gsm + rr * 64 + dB));
        const float2 g0 = __bfloat1622float2(*(const __nv_bfloat162*)&gr.x), g1 = __bfloat1622float2(*(const __nv_bfloat162*)&gr.y);
#if VT1_SG
        if constexpr (U9F) {   // vt1 SG: branch-free sigmoid (approx ex2 + rcp, within BF16), the 4 chains overlap
          sgv[0] = s4_rcp(1.f + ex2(g0.x * -1.4426950408889634f)); sgv[1] = s4_rcp(1.f + ex2(g0.y * -1.4426950408889634f));
          sgv[2] = s4_rcp(1.f + ex2(g1.x * -1.4426950408889634f)); sgv[3] = s4_rcp(1.f + ex2(g1.y * -1.4426950408889634f));
        } else
#endif
        {
        sgv[0] = __frcp_rn(1.f + __expf(-g0.x)); sgv[1] = __frcp_rn(1.f + __expf(-g0.y));
        sgv[2] = __frcp_rn(1.f + __expf(-g1.x)); sgv[3] = __frcp_rn(1.f + __expf(-g1.y));
        }
      }
    }
    CUSCOPE_BEGIN(6);
    constexpr bool EPI2 = L8_EPI2 && J5_EPI;
    const bool warm = L8_WARM && J5_EPI && SPL && (EPI2 ? warp >= 4 : warp >= 2);
    uint32_t s4mla = 0, s4hva = 0, s4vv[4] = {0u, 0u, 0u, 0u};
    float4 s4sv = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
    float s4sg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, s4ivs = ((SG1_B4 & 1) && PG1 && NWG == 4) ? s4_rcp(vscale) : 1.f / vscale;   // sg1 B4
    __nv_bfloat16* s4o = p.out;
    if (s4k2) {
      const int h = lane >> 4, hl = lane & 15, rr = warm ? warp - 4 : warp, rrc = rr < NOWN ? rr : 0;
      const int dA = 16 * (hl & 3) + 2 * (hl >> 2), dB = dA + 8;
      s4mla = smem_u32(slot + MLO + (8 * h * RPR + rrc) * 8); s4hva = smem_u32(slot + (8 * h * RPR + rrc) * 128 + hl * 8);
      s4sv = *(const float4*)((const float*)(ex + C::VT + VT1SNO) + rrc * 8 + 4 * h);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int jj = 4 * h + k;
        s4vv[k] = (uint32_t)*(const uint16_t*)(nt_s + C::TB + swz64(jj, dA >> 4) + (dA & 15)) |
                  ((uint32_t)*(const uint16_t*)(nt_s + C::TB + swz64(jj, dB >> 4) + (dB & 15)) << 16);
      }
      const int R = rk * RPR + rrc, j = R >> 3, qh = kvh * 8 + (R & 7);
      s4o = p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + (h ? dB : dA);
      asm volatile("" : "+r"(s4mla), "+r"(s4hva), "+r"(s4vv[0]), "+r"(s4vv[1]), "+r"(s4vv[2]), "+r"(s4vv[3]),
                   "+f"(s4sv.x), "+f"(s4sv.y), "+f"(s4sv.z), "+f"(s4sv.w), "+l"(s4o), "+f"(s4ivs));
    }
    if (s4k4) {
      const int sub = lane & 7, rr = 4 * warp + (lane >> 3), rrc = rr < NOWN ? rr : 0;
      s4mla = smem_u32(slot + MLO + rrc * 8); s4hva = smem_u32(slot + rrc * 128 + sub * 16);
      const uint4 gr = *(const uint4*)(gsm + rrc * 64 + 8 * sub);
      const uint32_t gw[4] = {gr.x, gr.y, gr.z, gr.w};
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gf = __bfloat1622float2(*(const __nv_bfloat162*)&gw[e]);
        s4sg[2 * e] = s4_rcp(1.f + ex2(gf.x * -1.4426950408889634f)); s4sg[2 * e + 1] = s4_rcp(1.f + ex2(gf.y * -1.4426950408889634f));
      }
      const int R = rk * RPR + rrc, j = R >> 3, qh = kvh * 8 + (R & 7);
      s4o = p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + 8 * sub;
      asm volatile("" : "+r"(s4mla), "+r"(s4hva), "+f"(s4sg[0]), "+f"(s4sg[1]), "+f"(s4sg[2]), "+f"(s4sg[3]),
                   "+f"(s4sg[4]), "+f"(s4sg[5]), "+f"(s4sg[6]), "+f"(s4sg[7]), "+l"(s4o), "+f"(s4ivs));
    }
    B1S(24);
    if (MBP) {
      if (warm) { }
      else mb_waits(mbr, 0);
    } else cl_sync();
    CUSCOPE_END(6);
    STAMP(6);
    B1S(19);
    T9W(43);
    CUSCOPE_BEGIN(7);
    if (s4k4) {
      if (4 * warp < NOWN) {
        const bool act = 4 * warp + (lane >> 3) < NOWN;
        const uint32_t mst = RPR * 8, hst = RPR * 128;
        float2 ml[4]; uint4 hv[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          ml[q] = make_float2(-1e30f, 0.f); hv[q] = make_uint4(0u, 0u, 0u, 0u);
          if (q < NPT) { ml[q] = s4_lds2f(s4mla + q * mst); hv[q] = s4_lds4u(s4hva + q * hst); }
        }
        const float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
        float acc[8], Ls = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float w = ex2(ml[q].x - M) * ml[q].y;
          Ls += w;
          const uint32_t hw[4] = {hv[q].x, hv[q].y, hv[q].z, hv[q].w};
          #pragma unroll
          for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(*(const __half2*)&hw[e]); acc[2 * e] = fmaf(w, f.x, acc[2 * e]); acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]); }
        }
        float ss = fmaf(acc[0], acc[0], acc[1] * acc[1]) + fmaf(acc[2], acc[2], acc[3] * acc[3]) + (fmaf(acc[4], acc[4], acc[5] * acc[5]) + fmaf(acc[6], acc[6], acc[7] * acc[7]));
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        const float c = Ls * s4ivs;
        const float rs = rsqrtf(fmaf(ss, 1.f / 64.f, 1e-5f * c * c));
        uint32_t ow[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) { const __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[2 * e] * rs * s4sg[2 * e], acc[2 * e + 1] * rs * s4sg[2 * e + 1]); ow[e] = *(const uint32_t*)&o2; }
        if (act) s4_stg4(s4o, make_uint4(ow[0], ow[1], ow[2], ow[3]));
      }
    } else
    if (VS4_DP && MBP && NPT > 16) {
      const float2* mlp = (const float2*)(slot + 64 * NWG * 128);
      const int hl = lane & 15, h = lane >> 4;
      #pragma unroll 1
      for (int rr = warp; rr < NOWN; rr += NW) {
        const float2 ml = lane < NPT ? mlp[lane * RPR + rr] : make_float2(-1e30f, 0.f);
        float M = ml.x;
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
        float sv[8];
        if (NEWOWN) {
          const float* sn = (const float*)(nt_s + 2048) + rr * 8;
          const float4 s0 = *(const float4*)sn, s1 = *(const float4*)(sn + 4);
          sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w; sv[4] = s1.x; sv[5] = s1.y; sv[6] = s1.z; sv[7] = s1.w;
          M = fmaxf(M, fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3])), fmaxf(fmaxf(sv[4], sv[5]), fmaxf(sv[6], sv[7]))));
        }
        const float w = ex2(ml.x - M) * ml.y;
        float Ls = w;
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) Ls += __shfl_xor_sync(0xffffffff, Ls, o2);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        if (NEWOWN) {
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const float pj = ex2(sv[jj] - M);
            Ls += pj;
            if (h == 0) {
              const uint32_t vv = *(const uint32_t*)(nt_s + C::TB + swz64(jj, hl >> 2) + 4 * (hl & 3));
              const uint32_t v01 = up_lo(vv), v23 = up_hi(vv);
              const float2 f0 = __half22float2(*(const __half2*)&v01), f1 = __half22float2(*(const __half2*)&v23);
              a0 = fmaf(pj, f0.x, a0); a1 = fmaf(pj, f0.y, a1); a2 = fmaf(pj, f1.x, a2); a3 = fmaf(pj, f1.y, a3);
            }
          }
        }
        #pragma unroll 1
        for (int q = 0; q < 16; ++q) {
          const int qq = 16 * h + q;
          const float wq = __shfl_sync(0xffffffff, w, qq);
          if (qq < NPT) {
            const uint2 hv = *(const uint2*)(slot + (qq * RPR + rr) * 128 + hl * 8);
            const float2 f0 = __half22float2(*(const __half2*)&hv.x), f1 = __half22float2(*(const __half2*)&hv.y);
            a0 += wq * f0.x; a1 += wq * f0.y; a2 += wq * f1.x; a3 += wq * f1.y;
          }
        }
        a0 += __shfl_xor_sync(0xffffffff, a0, 16); a1 += __shfl_xor_sync(0xffffffff, a1, 16);
        a2 += __shfl_xor_sync(0xffffffff, a2, 16); a3 += __shfl_xor_sync(0xffffffff, a3, 16);
        const float inv = __fdividef(vscale, Ls);
        a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
        float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        #pragma unroll
        for (int o2 = 8; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        if (h == 0) {
          const int R = rk * RPR + rr, j = R >> 3, qh = kvh * 8 + (R & 7);
          const uint2 gr = *(const uint2*)(gsm + rr * 64 + 4 * hl);
          const float2 g0 = __bfloat1622float2(*(const __nv_bfloat162*)&gr.x), g1 = __bfloat1622float2(*(const __nv_bfloat162*)&gr.y);
          const __nv_bfloat162 o0 = __floats2bfloat162_rn(a0 * rs * __frcp_rn(1.f + __expf(-g0.x)), a1 * rs * __frcp_rn(1.f + __expf(-g0.y)));
          const __nv_bfloat162 o1 = __floats2bfloat162_rn(a2 * rs * __frcp_rn(1.f + __expf(-g1.x)), a3 * rs * __frcp_rn(1.f + __expf(-g1.y)));
          *(uint2*)(p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + 4 * hl) = make_uint2(*(const uint32_t*)&o0, *(const uint32_t*)&o1);
        }
      }
    } else if (MBP) {
      const float2* mlp = (const float2*)(slot + (DP ? 64 * NWG * 128 : MLO));
      const int hl = lane & 15, hb = lane & 16;
      const bool RFm = SPL && !DP;
      const int dA = RFm ? 16 * (hl & 3) + 2 * (hl >> 2) : 4 * hl, dB = RFm ? dA + 8 : 4 * hl + 2;
      if (s4k2) {
      const int h = lane >> 4, rr = warm ? warp - 4 : warp;
      if (rr < NOWN) {
        const uint32_t mst = RPR * 8, hst = RPR * 128;
        float mq[8], lq2[8];
        uint2 hv[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) { const float2 ml = s4_lds2f(s4mla + q * mst); mq[q] = ml.x; lq2[q] = ml.y; hv[q] = s4_lds2u(s4hva + q * hst); }
        const float sv[4] = {s4sv.x, s4sv.y, s4sv.z, s4sv.w};
        float t4[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) t4[q] = fmaxf(fmaxf(mq[q], mq[q + 4]), sv[q]);
        float M = fmaxf(fmaxf(t4[0], t4[1]), fmaxf(t4[2], t4[3]));
        M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 16));
        float l2[2] = {0.f, 0.f}, x2[2] = {0.f, 0.f}, y2[2] = {0.f, 0.f}, z2[2] = {0.f, 0.f}, u2[2] = {0.f, 0.f};
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
          const float wx = ex2(mq[q] - M), w = VT1UN ? wx : wx * lq2[q];   // vt1 UN: rows carry their own sum
          const float2 f0 = __half22float2(*(const __half2*)&hv[q].x), f1 = __half22float2(*(const __half2*)&hv[q].y);
          l2[q & 1] = VT1UN ? fmaf(wx, lq2[q], l2[q & 1]) : l2[q & 1] + w; x2[q & 1] = fmaf(w, f0.x, x2[q & 1]); y2[q & 1] = fmaf(w, f0.y, y2[q & 1]);
          z2[q & 1] = fmaf(w, f1.x, z2[q & 1]); u2[q & 1] = fmaf(w, f1.y, u2[q & 1]);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float pj = ex2(sv[k] - M);
          const uint32_t v01 = up_lo(s4vv[k]), v23 = up_hi(s4vv[k]);
          const float2 f0 = __half22float2(*(const __half2*)&v01), f1 = __half22float2(*(const __half2*)&v23);
          l2[k & 1] += pj; x2[k & 1] = fmaf(pj, f0.x, x2[k & 1]); y2[k & 1] = fmaf(pj, f0.y, y2[k & 1]);
          z2[k & 1] = fmaf(pj, f1.x, z2[k & 1]); u2[k & 1] = fmaf(pj, f1.y, u2[k & 1]);
        }
        float Ls = l2[0] + l2[1], a0 = x2[0] + x2[1], a1 = y2[0] + y2[1], a2 = z2[0] + z2[1], a3 = u2[0] + u2[1];
        Ls += __shfl_xor_sync(0xffffffff, Ls, 16); a0 += __shfl_xor_sync(0xffffffff, a0, 16); a1 += __shfl_xor_sync(0xffffffff, a1, 16);
        a2 += __shfl_xor_sync(0xffffffff, a2, 16); a3 += __shfl_xor_sync(0xffffffff, a3, 16);
        STAMP(13);
        B1S(25);
        float ss = fmaf(a0, a0, a1 * a1) + fmaf(a2, a2, a3 * a3);
        #pragma unroll
        for (int o2 = 8; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
        const float c = Ls * s4ivs;
        const float rs = rsqrtf(fmaf(ss, 1.f / 64.f, 1e-5f * c * c));
        STAMP(15);
        B1S(26);
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(a0 * rs * sgv[0], a1 * rs * sgv[1]);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(a2 * rs * sgv[2], a3 * rs * sgv[3]);
        if (!warm) s4_stg1(s4o, h ? *(const uint32_t*)&o1 : *(const uint32_t*)&o0);
      }
      } else
      if (EPI2 && !DP && NPT == 16) {
      const int h = lane >> 4;
      #pragma unroll 1
      for (int rw = warm ? warp - 4 : warp; rw < NOWN; rw += NW) {
        const int rr = rw;
        float mq[8], lq2[8];
        uint2 hv[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
          const int qq = 8 * h + q;
          const float2 ml = mlp[qq * RPR + rr]; mq[q] = ml.x; lq2[q] = ml.y;
          hv[q] = *(const uint2*)(slot + (qq * RPR + rr) * 128 + hl * 8);
        }
        float sv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        if (NEWOWN) {
          const float* sn = (const float*)(J5_RF && SPL ? ex + C::VT + VT1SNO : (VS4_NE ? nt_s + 2048 : ex + C::VT)) + rr * 8 + 4 * h;
          const float4 s0 = *(const float4*)sn;
          sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w;
        }
        float t4[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) t4[q] = fmaxf(fmaxf(mq[q], mq[q + 4]), sv[q]);
        float M = fmaxf(fmaxf(t4[0], t4[1]), fmaxf(t4[2], t4[3]));
        M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 16));
        float l2[2] = {0.f, 0.f}, x2[2] = {0.f, 0.f}, y2[2] = {0.f, 0.f}, z2[2] = {0.f, 0.f}, u2[2] = {0.f, 0.f};
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
          const float wx = ex2(mq[q] - M), w = VT1UN ? wx : wx * lq2[q];   // vt1 UN: rows carry their own sum
          const float2 f0 = __half22float2(*(const __half2*)&hv[q].x), f1 = __half22float2(*(const __half2*)&hv[q].y);
          l2[q & 1] = VT1UN ? fmaf(wx, lq2[q], l2[q & 1]) : l2[q & 1] + w; x2[q & 1] = fmaf(w, f0.x, x2[q & 1]); y2[q & 1] = fmaf(w, f0.y, y2[q & 1]);
          z2[q & 1] = fmaf(w, f1.x, z2[q & 1]); u2[q & 1] = fmaf(w, f1.y, u2[q & 1]);
        }
        if (NEWOWN) {
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int jj = 4 * h + k;
            const float pj = ex2(sv[k] - M);
            const uint32_t vv = RFm ? ((uint32_t)*(const uint16_t*)(nt_s + C::TB + swz64(jj, dA >> 4) + (dA & 15)) |
                                       ((uint32_t)*(const uint16_t*)(nt_s + C::TB + swz64(jj, dB >> 4) + (dB & 15)) << 16))
                                    : *(const uint32_t*)(nt_s + C::TB + swz64(jj, hl >> 2) + 4 * (hl & 3));
            const uint32_t v01 = up_lo(vv), v23 = up_hi(vv);
            const float2 f0 = __half22float2(*(const __half2*)&v01), f1 = __half22float2(*(const __half2*)&v23);
            l2[k & 1] += pj; x2[k & 1] = fmaf(pj, f0.x, x2[k & 1]); y2[k & 1] = fmaf(pj, f0.y, y2[k & 1]);
            z2[k & 1] = fmaf(pj, f1.x, z2[k & 1]); u2[k & 1] = fmaf(pj, f1.y, u2[k & 1]);
          }
        }
        float Ls = l2[0] + l2[1], a0 = x2[0] + x2[1], a1 = y2[0] + y2[1], a2 = z2[0] + z2[1], a3 = u2[0] + u2[1];
        Ls += __shfl_xor_sync(0xffffffff, Ls, 16); a0 += __shfl_xor_sync(0xffffffff, a0, 16); a1 += __shfl_xor_sync(0xffffffff, a1, 16);
        a2 += __shfl_xor_sync(0xffffffff, a2, 16); a3 += __shfl_xor_sync(0xffffffff, a3, 16);
        const float inv = __fdividef(vscale, Ls);
        a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
        STAMP(13);
        B1S(25);
        float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        #pragma unroll
        for (int o2 = 8; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        STAMP(15);
        B1S(26);
        const int R = rk * RPR + rr, j = R >> 3, qh = kvh * 8 + (R & 7);
        float s0, s1, s2, s3;
        if (VS4_SG && rr == warp) { s0 = sgv[0]; s1 = sgv[1]; s2 = sgv[2]; s3 = sgv[3]; }
        else {
          const uint2 gr = make_uint2(*(const uint32_t*)(gsm + rr * 64 + dA), *(const uint32_t*)(gsm + rr * 64 + dB));
          const float2 g0 = __bfloat1622float2(*(const __nv_bfloat162*)&gr.x), g1 = __bfloat1622float2(*(const __nv_bfloat162*)&gr.y);
          s0 = __frcp_rn(1.f + __expf(-g0.x)); s1 = __frcp_rn(1.f + __expf(-g0.y)); s2 = __frcp_rn(1.f + __expf(-g1.x)); s3 = __frcp_rn(1.f + __expf(-g1.y));
        }
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(a0 * rs * s0, a1 * rs * s1);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(a2 * rs * s2, a3 * rs * s3);
        __nv_bfloat16* orow = p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64;
        if (!warm) {
          if (RFm) { if (h == 0) *(uint32_t*)(orow + dA) = *(const uint32_t*)&o0; else *(uint32_t*)(orow + dB) = *(const uint32_t*)&o1; }
          else if (h == 0) *(uint2*)(orow + 4 * hl) = make_uint2(*(const uint32_t*)&o0, *(const uint32_t*)&o1);
        }
        if (warm) break;
      }
      } else
      if (!DP && NPT == 16) {
      #pragma unroll 1
      for (int rr = warm ? 2 * (warp - 2) + (lane >> 4) : 2 * warp + (lane >> 4); rr < NOWN; rr += 2 * NW) {
        float mq[16], lq2[16];
        uint2 hv[16];
        #pragma unroll
        for (int q = 0; q < 16; ++q) {
          const float2 ml = mlp[q * RPR + rr]; mq[q] = ml.x; lq2[q] = ml.y;
          hv[q] = *(const uint2*)(slot + (q * RPR + rr) * 128 + hl * 8);
        }
        float sv[8];
        #pragma unroll
        for (int jj = 0; jj < 8; ++jj) sv[jj] = -1e30f;
        if (NEWOWN) {
          const float* sn = (const float*)(J5_RF && SPL ? ex + C::VT + VT1SNO : (VS4_NE ? nt_s + 2048 : ex + C::VT)) + rr * 8;
          const float4 s0 = *(const float4*)sn, s1 = *(const float4*)(sn + 4);
          sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w; sv[4] = s1.x; sv[5] = s1.y; sv[6] = s1.z; sv[7] = s1.w;
        }
        float t8[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) t8[q] = fmaxf(fmaxf(mq[q], mq[q + 8]), sv[q]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) t8[q] = fmaxf(t8[q], t8[q + 4]);
        const float M = fmaxf(fmaxf(t8[0], t8[1]), fmaxf(t8[2], t8[3]));
        float l4[4] = {0.f, 0.f, 0.f, 0.f}, x4[4] = {0.f, 0.f, 0.f, 0.f}, y4[4] = {0.f, 0.f, 0.f, 0.f}, z4[4] = {0.f, 0.f, 0.f, 0.f}, u4[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int q = 0; q < 16; ++q) {
          const float w = ex2(mq[q] - M) * lq2[q];
          const float2 f0 = __half22float2(*(const __half2*)&hv[q].x), f1 = __half22float2(*(const __half2*)&hv[q].y);
          l4[q & 3] += w; x4[q & 3] = fmaf(w, f0.x, x4[q & 3]); y4[q & 3] = fmaf(w, f0.y, y4[q & 3]);
          z4[q & 3] = fmaf(w, f1.x, z4[q & 3]); u4[q & 3] = fmaf(w, f1.y, u4[q & 3]);
        }
        if (NEWOWN) {
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const float pj = ex2(sv[jj] - M);
            const uint32_t vv = RFm ? ((uint32_t)*(const uint16_t*)(nt_s + C::TB + swz64(jj, dA >> 4) + (dA & 15)) |
                                       ((uint32_t)*(const uint16_t*)(nt_s + C::TB + swz64(jj, dB >> 4) + (dB & 15)) << 16))
                                    : *(const uint32_t*)(nt_s + C::TB + swz64(jj, hl >> 2) + 4 * (hl & 3));
            const uint32_t v01 = up_lo(vv), v23 = up_hi(vv);
            const float2 f0 = __half22float2(*(const __half2*)&v01), f1 = __half22float2(*(const __half2*)&v23);
            l4[jj & 3] += pj; x4[jj & 3] = fmaf(pj, f0.x, x4[jj & 3]); y4[jj & 3] = fmaf(pj, f0.y, y4[jj & 3]);
            z4[jj & 3] = fmaf(pj, f1.x, z4[jj & 3]); u4[jj & 3] = fmaf(pj, f1.y, u4[jj & 3]);
          }
        }
        const float Ls = (l4[0] + l4[1]) + (l4[2] + l4[3]);
        const float inv = __fdividef(vscale, Ls);
        const float a0 = ((x4[0] + x4[1]) + (x4[2] + x4[3])) * inv, a1 = ((y4[0] + y4[1]) + (y4[2] + y4[3])) * inv;
        const float a2 = ((z4[0] + z4[1]) + (z4[2] + z4[3])) * inv, a3 = ((u4[0] + u4[1]) + (u4[2] + u4[3])) * inv;
        STAMP(13);
        float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        #pragma unroll
        for (int o2 = 8; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        STAMP(15);
        const int R = rk * RPR + rr, j = R >> 3, qh = kvh * 8 + (R & 7);
        float s0, s1, s2, s3;
        if (VS4_SG && rr < 2 * NW) { s0 = sgv[0]; s1 = sgv[1]; s2 = sgv[2]; s3 = sgv[3]; }
        else {
          const uint2 gr = make_uint2(*(const uint32_t*)(gsm + rr * 64 + dA), *(const uint32_t*)(gsm + rr * 64 + dB));
          const float2 g0 = __bfloat1622float2(*(const __nv_bfloat162*)&gr.x), g1 = __bfloat1622float2(*(const __nv_bfloat162*)&gr.y);
          s0 = __frcp_rn(1.f + __expf(-g0.x)); s1 = __frcp_rn(1.f + __expf(-g0.y)); s2 = __frcp_rn(1.f + __expf(-g1.x)); s3 = __frcp_rn(1.f + __expf(-g1.y));
        }
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(a0 * rs * s0, a1 * rs * s1);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(a2 * rs * s2, a3 * rs * s3);
        __nv_bfloat16* orow = p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64;
        if (!warm) {
        if (RFm) { *(uint32_t*)(orow + dA) = *(const uint32_t*)&o0; *(uint32_t*)(orow + dB) = *(const uint32_t*)&o1; }
        else *(uint2*)(orow + 4 * hl) = make_uint2(*(const uint32_t*)&o0, *(const uint32_t*)&o1);
        }
        if (warm) break;
      }
      }
      #pragma unroll 1
      for (int rr = (J5_EPI && !DP && NPT == 16) ? NOWN : 2 * warp + (lane >> 4); rr < NOWN; rr += 2 * NW) {
        CUSCOPE_BEGIN(16);
        const float2 ml = hl < NPT ? mlp[hl * RPR + rr] : make_float2(-1e30f, 0.f);
        float M = ml.x;
        #pragma unroll
        for (int o2 = 8; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
        float sv[8];
        const float Mold = M;
        if (NEWOWN) {
          const float* sn = (const float*)((DP || VS4_NE) ? nt_s + 2048 : (RFm ? ex + C::VT + 2 * C::TB : ex + C::VT)) + rr * 8;
          const float4 s0 = *(const float4*)sn, s1 = *(const float4*)(sn + 4);
          sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w; sv[4] = s1.x; sv[5] = s1.y; sv[6] = s1.z; sv[7] = s1.w;
          M = fmaxf(M, fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3])), fmaxf(fmaxf(sv[4], sv[5]), fmaxf(sv[6], sv[7]))));
        }
        const float w = ex2(ml.x - M) * ml.y;
        float Ls = w;
        #pragma unroll
        for (int o2 = 8; o2; o2 >>= 1) Ls += __shfl_xor_sync(0xffffffff, Ls, o2);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        if (NEWOWN) {
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
#ifdef SL2_DBG_NOB
            const float pj = 0.f;
#else
            const float pj = ex2(sv[jj] - M);
#endif
            Ls += pj;
            const uint32_t vv = RFm ? ((uint32_t)*(const uint16_t*)(nt_s + C::TB + swz64(jj, dA >> 4) + (dA & 15)) |
                                       ((uint32_t)*(const uint16_t*)(nt_s + C::TB + swz64(jj, dB >> 4) + (dB & 15)) << 16))
                                    : *(const uint32_t*)(nt_s + C::TB + swz64(jj, hl >> 2) + 4 * (hl & 3));
            const uint32_t v01 = up_lo(vv), v23 = up_hi(vv);
            const float2 f0 = __half22float2(*(const __half2*)&v01), f1 = __half22float2(*(const __half2*)&v23);
            a0 = fmaf(pj, f0.x, a0); a1 = fmaf(pj, f0.y, a1); a2 = fmaf(pj, f1.x, a2); a3 = fmaf(pj, f1.y, a3);
          }
        }
        CUSCOPE_END(16);
        CUSCOPE_BEGIN(17);
#ifdef SL2_EPI_U4
        #pragma unroll 4
#else
        #pragma unroll 1
#endif
        for (int q = 0; q < NPT; ++q) {
          const float wq = __shfl_sync(0xffffffff, w, hb + q);
          const uint2 hv = *(const uint2*)(slot + (q * RPR + rr) * 128 + hl * 8);
          const float2 f0 = __half22float2(*(const __half2*)&hv.x), f1 = __half22float2(*(const __half2*)&hv.y);
          a0 += wq * f0.x; a1 += wq * f0.y; a2 += wq * f1.x; a3 += wq * f1.y;
        }
        CUSCOPE_END(17);
        CUSCOPE_BEGIN(18);
        const float inv = __fdividef(vscale, Ls);
        a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
        float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        #pragma unroll
        for (int o2 = 8; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const int R = rk * RPR + rr, j = R >> 3, qh = kvh * 8 + (R & 7);
        float s0, s1, s2, s3;
        if (VS4_SG && rr < 2 * NW) { s0 = sgv[0]; s1 = sgv[1]; s2 = sgv[2]; s3 = sgv[3]; }
        else {
          const uint2 gr = make_uint2(*(const uint32_t*)(gsm + rr * 64 + dA), *(const uint32_t*)(gsm + rr * 64 + dB));
          const float2 g0 = __bfloat1622float2(*(const __nv_bfloat162*)&gr.x), g1 = __bfloat1622float2(*(const __nv_bfloat162*)&gr.y);
          s0 = __frcp_rn(1.f + __expf(-g0.x)); s1 = __frcp_rn(1.f + __expf(-g0.y)); s2 = __frcp_rn(1.f + __expf(-g1.x)); s3 = __frcp_rn(1.f + __expf(-g1.y));
        }
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(a0 * rs * s0, a1 * rs * s1);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(a2 * rs * s2, a3 * rs * s3);
#ifdef SL2_DBG_DUMP
        { const __nv_bfloat162 d0 = __floats2bfloat162_rn(Mold, M), d1 = __floats2bfloat162_rn(Ls, ml.x), d2 = __floats2bfloat162_rn(ml.y, a0);
          if (hl == 0) *(uint2*)(p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64) = make_uint2(*(const uint32_t*)&d0, *(const uint32_t*)&d1);
          else if (hl == 1) *(uint2*)(p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + 4) = make_uint2(*(const uint32_t*)&d2, *(const uint32_t*)&d2);
          else *(uint2*)(p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + 4 * hl) = make_uint2(*(const uint32_t*)&o0, *(const uint32_t*)&o1); }
#else
        if (RFm) { __nv_bfloat16* orow = p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64;
                   *(uint32_t*)(orow + dA) = *(const uint32_t*)&o0; *(uint32_t*)(orow + dB) = *(const uint32_t*)&o1; }
        else *(uint2*)(p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + 4 * hl) = make_uint2(*(const uint32_t*)&o0, *(const uint32_t*)&o1);
#endif
        CUSCOPE_END(18);
      }
    } else
    {
      const float2* mlp = (const float2*)(slot + MLO);
      const int sub = lane & 7;
      for (int r0 = warp * 4; r0 < RPR; r0 += NW * 4) {
        const int rr = r0 + (lane >> 3);
        const bool act = rr < RPR;
        const int rrc = act ? rr : r0;
        float M = -1e30f;
        for (int q = 0; q < CL; ++q) M = fmaxf(M, mlp[q * RPR + rrc].x);
        float acc[8], Ls = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.f;
        #pragma unroll 4
        for (int q = 0; q < CL; ++q) {
          const float2 ml = mlp[q * RPR + rrc];
          const float w = ex2(ml.x - M) * ml.y;
          Ls += w;
          const uint4 ov = *(const uint4*)(slot + (q * RPR + rrc) * 128 + sub * 16);
          const __half2* hv = (const __half2*)&ov;
          #pragma unroll
          for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(hv[e]); acc[2 * e] += w * f.x; acc[2 * e + 1] += w * f.y; }
        }
        const float inv = vscale / Ls;
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) { acc[e] *= inv; ss += acc[e] * acc[e]; }
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        if (act) {
          const int R = rk * RPR + rr, j = R >> 3, qh = kvh * 8 + (R & 7);
          const uint4 gv = *(const uint4*)(gsm + rr * 64 + sub * 8);
          const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
          uint32_t w4[4];
          #pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 gf = __bfloat1622float2(g2[e]);
            __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[2 * e] * rs / (1.f + __expf(-gf.x)), acc[2 * e + 1] * rs / (1.f + __expf(-gf.y)));
            w4[e] = *(uint32_t*)&o2;
          }
          *(uint4*)(p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + sub * 8) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
        }
      }
    }
    PE1_OUT();
    STAMP(7);
    B1S(20);
    DBGX(if (B1_ST && U9F && p.dbg) { __syncwarp(); p.dbg[(size_t)65536 + 8192 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 256 + warp * 32 + lane] = ((volatile uint32_t*)(stage + 7 * C::TB + 2048))[warp * 32 + lane]; })
    T9W(42);
    if constexpr (T9S) { if (wtid == 0 && p.dbg) p.dbg[65536 + ((size_t)(blockIdx.x * gridDim.y + blockIdx.y) * 5 + wg) * 48 + 39] = gtime(); }
    CUSCOPE_END(7);
    CUSCOPE_FINISH();
    return;
  }
  constexpr int PS = 68;
  if (wg == 0) {
    float* rb = part + (mt * 16) * PS;
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int d = 8 * nn + 2 * t + e;
        rb[g * PS + d] = o[nn][e];
        rb[(g + 8) * PS + d] = o[nn][2 + e];
      }
    }
    if (t == 0) { rb[g * PS + 64] = m0; rb[g * PS + 65] = l0; rb[(g + 8) * PS + 64] = m1; rb[(g + 8) * PS + 65] = l1; }
  }
  cp_wait<0>();
  __syncthreads();
  STAMP(5);
  CUSCOPE_END(5);
  CUSCOPE_BEGIN(6);
  cl_sync();
  CUSCOPE_END(6);
  STAMP(6);
  CUSCOPE_BEGIN(7);
  auto final_row = [&](int rr, int R, float a0, float a1, float Ls) {
    const int j = R >> 3, qh = kvh * 8 + (R & 7);
    float inv = vscale / Ls;
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
    float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    __nv_bfloat162 gv = *(const __nv_bfloat162*)(gsm + rr * 64 + 2 * lane);
    float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
    *(__nv_bfloat162*)(p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
  };
  __shared__ int s_last;
  float* wsb = p.ws + (size_t)((b * HKV + kvh) * NCL) * 64 * 66;
  for (int rr = warp; rr < RPR; rr += NW) {
    const int R = rk * RPR + rr;
    const uint32_t pbase = smem_u32(part) + R * PS * 4;
    float2 ml = make_float2(-1e30f, 0.f);
    if (lane < CL) ml = ld_cl2(mapa(pbase + 64 * 4, lane));
    float M = ml.x;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
    float w = lane < CL ? ex2(ml.x - M) : 0.f;
    float Ls = w * ml.y;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) Ls += __shfl_xor_sync(0xffffffff, Ls, o2);
    float2 ov[16];
    #pragma unroll
    for (int q = 0; q < 16; ++q) ov[q] = q < CL ? ld_cl2(mapa(pbase + 2 * lane * 4, q)) : make_float2(0.f, 0.f);
    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) { float wq = __shfl_sync(0xffffffff, w, q); a0 += wq * ov[q].x; a1 += wq * ov[q].y; }
    if (NCL == 1) { final_row(rr, R, a0, a1, Ls); }
    else {
      float* dst = wsb + ((size_t)ci * 64 + R) * 66;
      *(float2*)(dst + 2 * lane) = make_float2(a0, a1);
      if (lane == 0) *(float2*)(dst + 64) = make_float2(M, Ls);
    }
  }
  if (NCL > 1) {
    __threadfence();
    __syncthreads();
    cl_sync();
    if (rk == 0 && tid == 0) { int old = atomicAdd(p.cnt + 49152 + b * HKV + kvh, 1); s_last = (old == NCL - 1); }
    cl_sync();
    uint32_t flag_addr = mapa(smem_u32(&s_last), 0);
    uint32_t lastv; asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(lastv) : "r"(flag_addr));
    if (lastv) {
      __threadfence();
      for (int rr = warp; rr < RPR; rr += NW) {
        const int R = rk * RPR + rr;
        float2 ml = make_float2(-1e30f, 0.f);
        if (lane < NCL) ml = __ldcg((const float2*)(wsb + ((size_t)lane * 64 + R) * 66 + 64));
        float M = ml.x;
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
        float w = lane < NCL ? ex2(ml.x - M) : 0.f;
        float Ls = w * ml.y;
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) Ls += __shfl_xor_sync(0xffffffff, Ls, o2);
        float a0 = 0.f, a1 = 0.f;
        for (int q0 = 0; q0 < NCL; q0 += 8) {
          float2 ob[8];
          #pragma unroll
          for (int u = 0; u < 8; ++u) ob[u] = (q0 + u < NCL) ? __ldcg((const float2*)(wsb + ((size_t)(q0 + u) * 64 + R) * 66 + 2 * lane)) : make_float2(0.f, 0.f);
          #pragma unroll
          for (int u = 0; u < 8; ++u) { float wq = __shfl_sync(0xffffffff, w, (q0 + u) & 31); if (q0 + u < NCL) { a0 += wq * ob[u].x; a1 += wq * ob[u].y; } }
        }
        final_row(rr, R, a0, a1, Ls);
      }
      if (rk == 0 && tid == 0) p.cnt[49152 + b * HKV + kvh] = 0;
    }
  }
  STAMP(7);
  CUSCOPE_END(7);
  cl_sync();
  CUSCOPE_FINISH();
#if LD4_SW
  return;
  }   // ld4 SW: end of the consumer block
  if constexpr (LD4SW) {   // ld4 SW: the t9 producer warps (the WS block's T9_PW >= 8 text; U6 DI / KF / EE and T9 RT are off)
    if constexpr (T9S) { if (seq == -7) asm volatile("trap;"); }
    T9W(22);
    T9W(46);
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(T9_PR) : "memory");
    constexpr int NPT_ = 32 * T9_PW, NP = T9_PW / 4, NJ = 4 / NP;
    const int ptid = tid - NT, vw = ptid & 127, u = ptid >> 7, ch = vw & 3;
    int* ent = (int*)(ex + C::extra(NWG) + 72 * 136);
    int e_[1024 / NPT_];
    #pragma unroll
    for (int k = 0; k < 1024 / NPT_; ++k) { const int kk = ptid + k * NPT_; e_[k] = kk < ntok ? __ldg(ptab + start + lo + kk) : 0; }
    #pragma unroll
    for (int k = 0; k < 1024 / NPT_; ++k) { const int kk = ptid + k * NPT_; if (kk < ntok) ent[kk] = e_[k]; }
    asm volatile("bar.sync 7, %0;\n" :: "n"(NPT_) : "memory");
    T9W(0);
    #pragma unroll 1
    for (int tl = 0; tl < ntl; ++tl) {
      if constexpr (MI1B2) {   // mi1 B2: at most MI1_B2 tiles in flight (WS: tile tl uses slot tl and its barrier's phase 0)
        if constexpr (MI1_BW) cp_wait<MI1_B2 - 1>();
        else if (tl >= MI1_B2) mb_waitp(bar0 + 8 * (tl - MI1_B2), 0);
      }
      uint8_t* sk = stage + tl * 2 * C::TB;
      #pragma unroll
      for (int jj = 0; jj < NJ; ++jj) {
        const int j = u * NJ + jj, c = j >> 1, kv = j & 1;
        const int tk = (vw >> 2) + c * 32, kk = tl * TILE + tk;
        const bool v = kk < ntok;
        const int row = v ? ent[kk] : 0;
        cp16(smem_u32(sk + kv * C::TB + swz64(tk, ch)), (kv ? vbase : kbase) + (size_t)row * rowB + ch * 16, v);
      }
      cp_mb_arrive(bar0 + 8 * tl);
      if constexpr (MI1B2 && MI1_BW) cp_commit();
      T9W(4 + tl);
    }
    (void)t9pw;
    asm volatile("cp.async.wait_all;\n" ::: "memory");   // every issued row landed (the mbarrier arrivals fire on completion)
    T9W(20);
    if constexpr (T9S) {
      if (wtid == 0 && p.dbg) {
        long long* w_ = p.dbg + 65536 + ((size_t)(blockIdx.x * gridDim.y + blockIdx.y) * 5 + 4) * 48;
        unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));
        w_[2] = sm_ + 1; w_[3] = ntl;
      }
    }
  }
#endif
}

#if N1_D
__global__ void __launch_bounds__(128, 4) fk8_kernel(Params p) {
  using C = Sk8Cfg;
  constexpr int NT = C::NT, L = 8;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int ci = blockIdx.x, nC = gridDim.x, kvh = blockIdx.y, B = p.B;
  __shared__ int s_pre[121], s_spre[121], s_last;
  if (warp == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int bb = b0 + lane, nn = 0;
      if (bb < B) { int sq = p.seq_lens[bb]; nn = p.window ? min(sq, p.window - 1) : sq; }
      int x = nn;
      #pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o2); if (lane >= o2) x += y; }
      if (bb < B) s_pre[bb] = run + x - nn;
      run += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) s_pre[B] = run;
    __syncwarp();
    const int nT = p.minch2;
    const long long Nl = max(1, run);
    int srun = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int bb = b0 + lane, x0 = 0;
      if (bb < B) {
        const int a0 = (int)(((long long)s_pre[bb] * nT + Nl / 2) / Nl), a1 = (int)(((long long)s_pre[bb + 1] * nT + Nl / 2) / Nl);
        x0 = max(1, a1 - a0);
      }
      int x = x0;
      #pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o2); if (lane >= o2) x += y; }
      if (bb < B) s_spre[bb] = srun + x - x0;
      srun += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) s_spre[B] = srun;
  }
  __syncthreads();
  if (ci >= s_spre[B]) return;
  int b = 0;
  { int lo2 = 0, hi2 = B - 1; while (lo2 < hi2) { int mid = (lo2 + hi2 + 1) >> 1; if (s_spre[mid] <= ci) lo2 = mid; else hi2 = mid - 1; } b = lo2; }
  const int first_cta = s_spre[b], nsplit = s_spre[b + 1] - first_cta, split = ci - first_cta;
  DBGX(if (p.dbg && tid == 0) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 15] = b * 100 + blockIdx.y;)
  const int CL = 1, rk = 0;
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  const int maxt = p.minch;
  uint8_t* stage = smem;
  uint8_t* ex = smem + maxt * 2 * C::TB;
  uint8_t* qs = ex + C::Q;
  uint8_t* nt_s = ex + C::NEW;
  uint8_t* vt = ex + C::VT;
  __nv_bfloat16* gsm = (__nv_bfloat16*)(ex + C::GATE);
  float* part = (float*)smem;
  const uint32_t bar0 = smem_u32(ex + C::BAR);
  STAMP(0);
  if (tid == 0) {
    for (int i = 0; i < maxt; ++i) mb_init(bar0 + 8 * i, NT);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const int seq = __ldg(p.seq_lens + b);
  const int n = p.window ? min(seq, p.window - 1) : seq, start = seq - n;
  const int CKT = p.amode > 0 ? p.amode : 4;
  const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
  int* ccnt = p.cnt + 36864 + b * HKV + kvh;
  __shared__ int s_ch[3];
  if (tid == 0) { s_ch[0] = atomicAdd(ccnt, 1); s_ch[1] = atomicAdd(ccnt, 1); }
  __syncthreads();
  auto tile_base = [&](int vt) -> int {
    const int c = s_ch[(vt / CKT) % 3];
    return c >= nchunk ? -1 : c * CKT * TILE + (vt % CKT) * TILE;
  };
  const int lo = 0, ntok = n;
  const bool is_last = split == nsplit - 1;
  const int* ptab = p.page_table + (size_t)b * p.pts;
  constexpr int MAXE = 4 * 2;
  int pe[MAXE];
  #pragma unroll
  for (int e = 0; e < MAXE; ++e) {
    const int tb0 = tile_base(e >> 1), kk = tb0 + (tid >> 2) + (e & 1) * 32;
    pe[e] = 0;
    if (tb0 >= 0 && kk < ntok) { int pos = start + kk; pe[e] = __ldg(ptab + (p.page == 1 ? pos : pos / p.page)); }
  }
  const int nrows = 64 + (is_last ? 16 : 0);
  constexpr int XK = 80 * 8 / NT;
  uint4 xra[XK];
  #pragma unroll
  for (int kx = 0; kx < XK; ++kx) {
    const int r = (tid + kx * NT) >> 3, c8 = tid & 7;
    xra[kx] = make_uint4(0, 0, 0, 0);
    if (r < nrows) {
      int j, col;
      if (r < 64) { j = r >> 3; col = (kvh * 8 + (r & 7)) * 64; }
      else { int rr = r - 64; j = rr >> 1; col = ((rr & 1) ? HQ + HKV : HQ) * 64 + kvh * 64; }
      xra[kx] = __ldg((const uint4*)(p.qkv + (size_t)(b * L + j) * qkvW + col + 8 * c8));
    }
  }
  const uint8_t* kbase = p.kc + kvh * 64;
  const uint8_t* vbase = p.vc + kvh * 64;
  auto issue = [&](int tl, int e0, int e1) {
    const int ch = tid & 3;
    uint8_t* sk = stage + (tl & 3) * 2 * C::TB;
    uint8_t* sv = sk + C::TB;
    const int tb0 = tile_base(tl);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int tk = (tid >> 2) + c * 32, kk = tb0 + tk;
      const bool v = tb0 >= 0 && kk < ntok;
      int row = 0;
      if (v) { row = c ? e1 : e0; if (p.page != 1) row = row * p.page + (start + kk) % p.page; }
      const size_t off = (size_t)row * rowB + ch * 16;
      cp16(smem_u32(sk + swz64(tk, ch)), kbase + off, v);
      cp16(smem_u32(sv + swz64(tk, ch)), vbase + off, v);
    }
    cp_mb_arrive(bar0 + 8 * (tl & 3));
  };
  auto pte = [&](int tl, int c) -> int {
    const int tb0 = tile_base(tl), kk = tb0 + (tid >> 2) + c * 32;
    if (tb0 < 0 || kk >= ntok) return 0;
    const int pos = start + kk;
    return __ldg(ptab + (p.page == 1 ? pos : pos / p.page));
  };
  #pragma unroll
  for (int tl = 0; tl < 4; ++tl) if (tile_base(tl) >= 0) issue(tl, pe[2 * tl], pe[2 * tl + 1]);
  STAMP(2);
  #pragma unroll
  for (int kx = 0; kx < XK; ++kx) {
    const int r = (tid + kx * NT) >> 3, c8 = tid & 7;
    const uint4 xr = xra[kx];
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
    #pragma unroll
    for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    if (r < nrows) {
      int j, kind;
      if (r < 64) { j = r >> 3; kind = 0; } else { int rr = r - 64; j = rr >> 1; kind = 1 + (rr & 1); }
      if (kind < 2) {
        float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= rs;
        if (p.inv_freq) {
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            float ang = __fmul_rn((float)(seq + j), p.inv_freq[4 * c8 + q]);
            double ad = (double)ang;
            double kq = rint(ad * 0.15915494309189535);
            float ra = (float)fma(-kq, 6.283185307179586, ad);
            float sn, cs; __sincosf(ra, &sn, &cs);
            float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
            x[2 * q] = y0; x[2 * q + 1] = y1;
          }
        }
      }
      if (kind == 0) {
        *(uint2*)(qs + r * 64 + 8 * c8) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
      } else {
        float sc = 1.f / (kind == 1 ? kscale : vscale);
        uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
        uint8_t* dst = nt_s + (kind == 2 ? C::TB : 0);
        *(uint2*)(dst + swz64(j, c8 >> 1) + 8 * (c8 & 1)) = v;
        const int64_t crow = __ldg(p.cache_loc + b * L + j);
        *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + kvh * 64 + 8 * c8) = v;
      }
    }
  }
  if (is_last) for (int i = tid; i < 2 * 56 * 16; i += NT) {
    int kv = i / (56 * 16), rem = i % (56 * 16);
    *(uint32_t*)(nt_s + kv * C::TB + (8 + rem / 16) * 64 + (rem % 16) * 4) = 0u;
  }
  __syncthreads();
  STAMP(3);
  const int mt = warp;
  uint32_t qa[2][4];
  {
    const uint8_t* qh = qs + (mt * 16) * 64;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      qa[c][0] = *(const uint32_t*)(qh + g * 64 + 32 * c + 4 * t);
      qa[c][1] = *(const uint32_t*)(qh + (g + 8) * 64 + 32 * c + 4 * t);
      qa[c][2] = *(const uint32_t*)(qh + g * 64 + 32 * c + 16 + 4 * t);
      qa[c][3] = *(const uint32_t*)(qh + (g + 8) * 64 + 32 * c + 16 + 4 * t);
    }
  }
  const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
  float o[8][4];
  #pragma unroll
  for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  auto build_vt = [&](const uint8_t* sv8) {
    #pragma unroll
    for (int kq = 0; kq < 2; ++kq) {
      const int item = tid + kq * NT, tok = item >> 2, c4 = item & 3;
      const uint4 x = *(const uint4*)(sv8 + swz64(tok, c4));
      uint8_t* dst = vt + tok * 128;
      *(uint4*)(dst + (((2 * c4) ^ (tok & 7)) << 4)) = make_uint4(up_lo(x.x), up_hi(x.x), up_lo(x.y), up_hi(x.y));
      *(uint4*)(dst + (((2 * c4 + 1) ^ (tok & 7)) << 4)) = make_uint4(up_lo(x.z), up_hi(x.z), up_lo(x.w), up_hi(x.w));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  };
  auto compute = [&](const uint8_t* sk, const uint8_t* sv, int ntk, bool full, int pos0, bool newtile) {
    float s[8][4];
    const uint32_t skb = smem_u32(sk), vtb = smem_u32(vt);
    wg_fence();
    wg_m64n64k32_e4m3(s, qa[0], wg_desc64(skb), 0);
    wg_m64n64k32_e4m3(s, qa[1], wg_desc64(skb + 32), 1);
    wg_commit();
    build_vt(sv);
    __syncthreads();
    wg_wait0();
    if (!full) {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          int r = nn * 8 + 2 * t + (e & 1);
          int jr = (e < 2) ? jr0 : jr1;
          bool ok = newtile ? (r < L && r <= jr) : (r < ntk && (!p.window || pos0 + r >= seq + jr - p.window + 1));
          if (!ok) s[nn][e] = -INFINITY;
        }
      }
    }
    float mx0 = -1e30f, mx1 = -1e30f;
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) { mx0 = fmaxf(mx0, fmaxf(s[nn][0], s[nn][1])); mx1 = fmaxf(mx1, fmaxf(s[nn][2], s[nn][3])); }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    mx0 *= sl2; mx1 *= sl2;
    const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
    m0 = mn0; m1 = mn1; l0 *= c0; l1 *= c1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
    const float b0 = -mn0, b1 = -mn1;
    uint32_t ph[8][2], hs0 = 0u, hs1 = 0u;
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
      ph[nn][0] = ex2h2(f2h2(fmaf(s[nn][0], sl2, b0), fmaf(s[nn][1], sl2, b0)));
      ph[nn][1] = ex2h2(f2h2(fmaf(s[nn][2], sl2, b1), fmaf(s[nn][3], sl2, b1)));
      hs0 = hadd2u(hs0, ph[nn][0]); hs1 = hadd2u(hs1, ph[nn][1]);
    }
    l0 += h2sum(hs0); l1 += h2sum(hs1);
    wg_fence();
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t pa[4] = {ph[2 * kk][0], ph[2 * kk][1], ph[2 * kk + 1][0], ph[2 * kk + 1][1]};
      wg_m64n64k16_tb(o, pa, wg_desc(vtb + kk * 2048), 1);
    }
    wg_commit(); wg_wait0();
    __syncthreads();
  };
  for (int tl = 0; ; ++tl) {
    const int tb0 = tile_base(tl);
    if (tb0 < 0) break;
    int newc = 0;
    if (tid == 0 && tl % CKT == 0) newc = atomicAdd(ccnt, 1);
    const int n0 = pte(tl + 4, 0), n1 = pte(tl + 4, 1);
    mb_waitp(bar0 + 8 * (tl & 3), (tl >> 2) & 1);
    const uint8_t* sk = stage + (tl & 3) * 2 * C::TB;
    const int ntk = min(TILE, ntok - tb0);
    const int pos0 = start + tb0;
    const bool full = ntk == TILE && (!p.window || pos0 >= seq + (L - 1) - p.window + 1);
    compute(sk, sk + C::TB, ntk, full, pos0, false);
    if (tid == 0 && tl % CKT == 0) s_ch[(tl / CKT + 2) % 3] = newc;
    if (tile_base(tl + 4) >= 0) issue(tl + 4, n0, n1);
  }
  if (is_last) compute(nt_s, nt_s + C::TB, 8, false, seq, true);
  STAMP(4);
  l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
  l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
  constexpr int PBB = 64 * 136;
  uint8_t* blob = (uint8_t*)p.ws + ((size_t)ci * HKV + kvh) * PBB;
  {
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    const int r0 = mt * 16 + g, r1 = r0 + 8;
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
      *(uint32_t*)(blob + r0 * 128 + (8 * nn + 2 * t) * 2) = h2pack(o[nn][0] * i0, o[nn][1] * i0);
      *(uint32_t*)(blob + r1 * 128 + (8 * nn + 2 * t) * 2) = h2pack(o[nn][2] * i1, o[nn][3] * i1);
    }
    if (t == 0) { *(float2*)(blob + 64 * 128 + r0 * 8) = make_float2(m0, l0); *(float2*)(blob + 64 * 128 + r1 * 8) = make_float2(m1, l1); }
  }
  __threadfence();
  __syncthreads();
  STAMP(5);
  if (tid == 0) { int old = atomicAdd(p.cnt + 40960 + b * HKV + kvh, 1); s_last = (old == nsplit - 1); }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  STAMP(6);
  {
    const size_t pstride = (size_t)HKV * PBB;
    const uint8_t* base = (const uint8_t*)p.ws + ((size_t)first_cta * HKV + kvh) * PBB;
    const int r = tid >> 1, half = tid & 1;
    float M = -1e30f, Ls = 0.f;
    for (int s0 = 0; s0 < nsplit; s0 += 8) {
      float2 mlb[8];
      #pragma unroll
      for (int u = 0; u < 8; ++u) mlb[u] = (s0 + u < nsplit) ? __ldcg((const float2*)(base + (s0 + u) * pstride + 64 * 128 + r * 8)) : make_float2(-1e30f, 0.f);
      #pragma unroll
      for (int u = 0; u < 8; ++u) { float Mn = fmaxf(M, mlb[u].x); Ls = Ls * ex2(M - Mn) + mlb[u].y * ex2(mlb[u].x - Mn); M = Mn; }
    }
    float acc[32];
    #pragma unroll
    for (int d = 0; d < 32; ++d) acc[d] = 0.f;
    for (int s0 = 0; s0 < nsplit; s0 += 4) {
      float2 mlb[4]; uint4 ovb[4][4];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint8_t* bl = base + (size_t)min(s0 + u, nsplit - 1) * pstride;
        mlb[u] = __ldcg((const float2*)(bl + 64 * 128 + r * 8));
        #pragma unroll
        for (int q = 0; q < 4; ++q) ovb[u][q] = __ldcg((const uint4*)(bl + r * 128 + half * 64) + q);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (s0 + u >= nsplit) break;
        const float w = ex2(mlb[u].x - M) * mlb[u].y;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const __half2* hv = (const __half2*)&ovb[u][q];
          #pragma unroll
          for (int e = 0; e < 4; ++e) { float2 f = __half22float2(hv[e]); acc[q * 8 + 2 * e] += w * f.x; acc[q * 8 + 2 * e + 1] += w * f.y; }
        }
      }
    }
    const float inv = vscale / Ls;
    float ss = 0.f;
    #pragma unroll
    for (int d = 0; d < 32; ++d) { acc[d] *= inv; ss += acc[d] * acc[d]; }
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const int j = r >> 3, qh = kvh * 8 + (r & 7);
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + half * 32;
    __nv_bfloat16* op = p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + half * 32;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint4 gv = *((const uint4*)gp + q);
      const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
      uint32_t w4[4];
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        float2 gf = __bfloat1622float2(g2[e]);
        __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[q * 8 + 2 * e] * rs / (1.f + __expf(-gf.x)), acc[q * 8 + 2 * e + 1] * rs / (1.f + __expf(-gf.y)));
        w4[e] = *(uint32_t*)&o2;
      }
      *((uint4*)op + q) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
    }
    if (tid == 0) { p.cnt[40960 + b * HKV + kvh] = 0; p.cnt[36864 + b * HKV + kvh] = 0; }
  }
  STAMP(7);
}
#endif


struct Fk8bCfg {
  static constexpr int NT = 256;
  static constexpr int TB = 64 * 128;
  static constexpr int Q = 0;
  static constexpr int NEW = Q + 8192;
  static constexpr int VT = NEW + 2 * TB;
  static constexpr int GATE = VT + 2 * TB;
  static constexpr int BAR = GATE;
  static constexpr int EXTRA = BAR + 64;
  static int smem(int maxt) { return maxt * 2 * TB + EXTRA; }
};

#if N1_D
__global__ void __launch_bounds__(256, 2) fk8b_kernel(Params p) {
  using C = Fk8bCfg;
  constexpr int NT = C::NT, L = 8;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int ci = blockIdx.x, nC = gridDim.x, grp = blockIdx.y, G2 = gridDim.y, B = p.B;
  const int h_w = warp >> 2;
  __shared__ int s_pre[121], s_spre[121], s_last;
  if (warp == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int bb = b0 + lane, nn = 0;
      if (bb < B) { int sq = p.seq_lens[bb]; nn = p.window ? min(sq, p.window - 1) : sq; }
      int x = nn;
      #pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o2); if (lane >= o2) x += y; }
      if (bb < B) s_pre[bb] = run + x - nn;
      run += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) s_pre[B] = run;
    __syncwarp();
    const int nT = p.minch2;
    const long long Nl = max(1, run);
    int srun = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int bb = b0 + lane, x0 = 0;
      if (bb < B) {
        const int a0 = (int)(((long long)s_pre[bb] * nT + Nl / 2) / Nl), a1 = (int)(((long long)s_pre[bb + 1] * nT + Nl / 2) / Nl);
        x0 = max(1, a1 - a0);
      }
      int x = x0;
      #pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o2); if (lane >= o2) x += y; }
      if (bb < B) s_spre[bb] = srun + x - x0;
      srun += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) s_spre[B] = srun;
  }
  __syncthreads();
  if (ci >= s_spre[B]) return;
  int b = 0;
  { int lo2 = 0, hi2 = B - 1; while (lo2 < hi2) { int mid = (lo2 + hi2 + 1) >> 1; if (s_spre[mid] <= ci) lo2 = mid; else hi2 = mid - 1; } b = lo2; }
  const int first_cta = s_spre[b], nsplit = s_spre[b + 1] - first_cta, split = ci - first_cta;
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  const int maxt = p.minch;
  uint8_t* stage = smem;
  uint8_t* ex = smem + maxt * 2 * C::TB;
  uint8_t* qs = ex + C::Q;
  uint8_t* nt_s = ex + C::NEW;
  uint8_t* vt = ex + C::VT;
  const uint32_t bar0 = smem_u32(ex + C::BAR);
  constexpr int CKT = 4, MAXS = 128, PBB = 128 * 136;
  __shared__ int s_ch[3], s_bc;
  STAMP(0);
  if (tid == 0) {
    for (int i = 0; i < 2 * maxt; ++i) mb_init(bar0 + 8 * i, NT);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const int mt = warp & 3;
  const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
  const uint8_t* kbase = p.kc + grp * 128;
  const uint8_t* vbase = p.vc + grp * 128;
  const uint64_t dbase = wg_desc(smem_u32(smem) + h_w * 64), dvt = wg_desc(smem_u32(vt) + h_w * 8192);
  const int tkA = tid >> 3, chT = tid & 7;
  const uint32_t soffA = swz(tkA, chT), soffB = swz(tkA + 32, chT), stage_u = smem_u32(stage);
  uint32_t vsrc[2], vdst0[2], vdst1[2];
  #pragma unroll
  for (int kq = 0; kq < 2; ++kq) {
    const int item = (tid & 127) + kq * 128, tok = item >> 2, c4 = item & 3;
    vsrc[kq] = swz(tok, h_w * 4 + c4);
    vdst0[kq] = h_w * 8192 + tok * 128 + (((2 * c4) ^ (tok & 7)) << 4);
    vdst1[kq] = h_w * 8192 + tok * 128 + (((2 * c4 + 1) ^ (tok & 7)) << 4);
  }
  const bool page1 = p.page == 1;
  int gbase = 0;
  int vb = b;
  for (int visit = 0; ; ++visit) {
    const bool home = visit == 0;
    const bool is_last = home && split == nsplit - 1;
    const int n = s_pre[vb + 1] - s_pre[vb];
    const int seq = __ldg(p.seq_lens + vb);
    const int start = seq - n;
    const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
    int* ccnt = p.cnt + 36864 + vb * G2 + grp;
    if (tid == 0) { s_ch[0] = atomicAdd(ccnt, 1); s_ch[1] = atomicAdd(ccnt, 1); }
    __syncthreads();
    auto tile_base = [&](int vt_) -> int {
      const int c = s_ch[(vt_ / CKT) % 3];
      return c >= nchunk ? -1 : c * CKT * TILE + (vt_ % CKT) * TILE;
    };
    const bool any = tile_base(0) >= 0;
    if (any || is_last) {
    const int ntok = n;
    const int* ptab = p.page_table + (size_t)vb * p.pts;
    const int nrows = 128 + (is_last ? 32 : 0);
    constexpr int XK = 160 * 8 / NT;
    uint4 xra[XK];
    #pragma unroll
    for (int kx = 0; kx < XK; ++kx) {
      const int r = (tid + kx * NT) >> 3, c8 = tid & 7;
      xra[kx] = make_uint4(0, 0, 0, 0);
      if (r < nrows) {
        int j, col;
        if (r < 128) { j = r >> 4; col = (grp * 16 + (r & 15)) * 64; }
        else { int rr = r - 128; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (grp * 2 + (rr & 1)) * 64; }
        xra[kx] = __ldg((const uint4*)(p.qkv + (size_t)(vb * L + j) * qkvW + col + 8 * c8));
      }
    }
    auto issue_tb = [&](int gt, int tb0, int e0, int e1) {
      const uint32_t base = stage_u + (gt & 3) * 2 * C::TB;
      const bool v0 = tb0 + tkA < ntok, v1 = tb0 + tkA + 32 < ntok;
      int r0 = e0, r1 = e1;
      if (!page1) { r0 = r0 * p.page + (start + tb0 + tkA) % p.page; r1 = r1 * p.page + (start + tb0 + tkA + 32) % p.page; }
      const uint8_t* k0 = kbase + (size_t)(v0 ? r0 : 0) * rowB + chT * 16;
      const uint8_t* k1 = kbase + (size_t)(v1 ? r1 : 0) * rowB + chT * 16;
      cp16(base + soffA, k0, v0);
      cp16(base + C::TB + soffA, k0 + (vbase - kbase), v0);
      cp16(base + soffB, k1, v1);
      cp16(base + C::TB + soffB, k1 + (vbase - kbase), v1);
      cp_mb_arrive(bar0 + 8 * (gt & 3));
    };
    auto issue = [&](int tl, int e0, int e1) { issue_tb(gbase + tl, tile_base(tl), e0, e1); };
    auto pte_tb = [&](int tb0, int c) -> int {
      const int kk = tb0 + tkA + c * 32;
      if (tb0 < 0 || kk >= ntok) return 0;
      const int pos = start + kk;
      return __ldg(ptab + (page1 ? pos : pos / p.page));
    };
    constexpr int MAXE = 4 * 2;
    int pe[MAXE];
    #pragma unroll
    for (int e = 0; e < MAXE; ++e) {
      pe[e] = pte_tb(tile_base(e >> 1), e & 1);
    }
    #pragma unroll
    for (int tl = 0; tl < 4; ++tl) if (tile_base(tl) >= 0) issue(tl, pe[2 * tl], pe[2 * tl + 1]);
    STAMP(2);
    #pragma unroll
    for (int kx = 0; kx < XK; ++kx) {
      const int r = (tid + kx * NT) >> 3, c8 = tid & 7;
      const uint4 xr = xra[kx];
      float x[8];
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
      #pragma unroll
      for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
      ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
      if (r < nrows) {
        int j, kind, hl;
        if (r < 128) { j = r >> 4; kind = 0; hl = r & 15; } else { int rr = r - 128; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hl = rr & 1; }
        if (kind < 2) {
          float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int q = 0; q < 8; ++q) x[q] *= rs;
          if (p.inv_freq) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
              float ang = __fmul_rn((float)(seq + j), p.inv_freq[4 * c8 + q]);
              double ad = (double)ang;
              double kq = rint(ad * 0.15915494309189535);
              float ra = (float)fma(-kq, 6.283185307179586, ad);
              float sn, cs; __sincosf(ra, &sn, &cs);
              float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
              x[2 * q] = y0; x[2 * q + 1] = y1;
            }
          }
        }
        if (kind == 0) {
          *(uint2*)(qs + ((hl >> 3) * 64 + j * 8 + (hl & 7)) * 64 + 8 * c8) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
        } else {
          float sc = 1.f / (kind == 1 ? kscale : vscale);
          uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
          uint8_t* dst = nt_s + (kind == 2 ? C::TB : 0);
          const int byte = hl * 64 + 8 * c8;
          *(uint2*)(dst + swz(j, byte >> 4) + (byte & 15)) = v;
          const int64_t crow = __ldg(p.cache_loc + vb * L + j);
          *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + hl) * 64 + 8 * c8) = v;
        }
      }
    }
    if (is_last) for (int i = tid; i < 2 * 56 * 32; i += NT) {
      int kv = i / (56 * 32), rem = i % (56 * 32);
      *(uint32_t*)(nt_s + kv * C::TB + (8 + rem / 32) * 128 + (rem % 32) * 4) = 0u;
    }
    __syncthreads();
    STAMP(3);
    uint32_t qa[2][4];
    {
      const uint8_t* qh = qs + (h_w * 64 + mt * 16) * 64;
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        qa[c][0] = *(const uint32_t*)(qh + g * 64 + 32 * c + 4 * t);
        qa[c][1] = *(const uint32_t*)(qh + (g + 8) * 64 + 32 * c + 4 * t);
        qa[c][2] = *(const uint32_t*)(qh + g * 64 + 32 * c + 16 + 4 * t);
        qa[c][3] = *(const uint32_t*)(qh + (g + 8) * 64 + 32 * c + 16 + 4 * t);
      }
    }
    float o[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  auto build_vt = [&](const uint8_t* sv8) {
    #pragma unroll
    for (int kq = 0; kq < 2; ++kq) {
      const uint4 x = *(const uint4*)(sv8 + vsrc[kq]);
      uint4 y0, y1;
      up2(x.x, y0.x, y0.y); up2(x.y, y0.z, y0.w); up2(x.z, y1.x, y1.y); up2(x.w, y1.z, y1.w);
      *(uint4*)(vt + vdst0[kq]) = y0;
      *(uint4*)(vt + vdst1[kq]) = y1;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  };
  auto compute = [&](const uint8_t* sk, const uint8_t* sv, int ntk, bool full, int pos0, bool newtile) {
    float s[8][4];
    const uint64_t dk = dbase + ((uint32_t)(sk - smem) >> 4), dv = dvt;
    wg_fence();
    wg_m64n64k32_e4m3(s, qa[0], dk, 0);
    wg_m64n64k32_e4m3(s, qa[1], dk + 2, 1);
    wg_commit();
    build_vt(sv);
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + h_w) : "memory");
    wg_wait0();
    if (!full) {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          int r = nn * 8 + 2 * t + (e & 1);
          int jr = (e < 2) ? jr0 : jr1;
          bool ok = newtile ? (r < L && r <= jr) : (r < ntk && (!p.window || pos0 + r >= seq + jr - p.window + 1));
          if (!ok) s[nn][e] = -INFINITY;
        }
      }
    }
    uint32_t ph[8][2], hs0 = 0u, hs1 = 0u;
    {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        ph[nn][0] = f2h2(ex2(fmaf(s[nn][0], sl2, -m0)), ex2(fmaf(s[nn][1], sl2, -m0)));
        ph[nn][1] = f2h2(ex2(fmaf(s[nn][2], sl2, -m1)), ex2(fmaf(s[nn][3], sl2, -m1)));
      }
      uint32_t hq[8];
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) hq[nn] = hmax2u(ph[nn][0], ph[nn][1]);
      #pragma unroll
      for (int w2 = 4; w2; w2 >>= 1)
        #pragma unroll
        for (int nn = 0; nn < w2; ++nn) hq[nn] = hmax2u(hq[nn], hq[nn + w2]);
      const uint32_t hm = hq[0];
      __half2 hmh = *(__half2*)&hm;
      const float hmf = fmaxf(__low2float(hmh), __high2float(hmh));
      const bool bad = __any_sync(0xffffffff, !(hmf <= 256.f));
      if (bad) {
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) { mx0 = fmaxf(mx0, fmaxf(s[nn][0], s[nn][1])); mx1 = fmaxf(mx1, fmaxf(s[nn][2], s[nn][3])); }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        mx0 *= sl2; mx1 *= sl2;
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
        m0 = mn0; m1 = mn1; l0 *= c0; l1 *= c1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) {
          ph[nn][0] = f2h2(ex2(fmaf(s[nn][0], sl2, -m0)), ex2(fmaf(s[nn][1], sl2, -m0)));
          ph[nn][1] = f2h2(ex2(fmaf(s[nn][2], sl2, -m1)), ex2(fmaf(s[nn][3], sl2, -m1)));
        }
      }
      #pragma unroll
      for (int nn = 0; nn < 4; ++nn) { hq[nn] = hadd2u(ph[nn][0], ph[nn + 4][0]); hq[nn + 4] = hadd2u(ph[nn][1], ph[nn + 4][1]); }
      hs0 = hadd2u(hadd2u(hq[0], hq[1]), hadd2u(hq[2], hq[3])); hs1 = hadd2u(hadd2u(hq[4], hq[5]), hadd2u(hq[6], hq[7]));
    }
    l0 += h2sum(hs0); l1 += h2sum(hs1);
    wg_fence();
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t pa[4] = {ph[2 * kk][0], ph[2 * kk][1], ph[2 * kk + 1][0], ph[2 * kk + 1][1]};
      wg_m64n64k16_tb(o, pa, dv + kk * 128, 1);
    }
    wg_commit(); wg_wait0();
  };
    int units = 0, tl = 0;
    int pend_tb = -1, pend_n0 = 0, pend_n1 = 0;
    for (; ; ++tl) {
      const int tb0 = tile_base(tl);
      if (tb0 < 0) break;
      if (tl % CKT == 0) ++units;
      int newc = 0;
      if (tid == 0 && tl % CKT == 0) newc = atomicAdd(ccnt, 1);
      const int tb4 = tile_base(tl + 4);
      const int n0 = pte_tb(tb4, 0), n1 = pte_tb(tb4, 1);
      const int gt = gbase + tl;
      mb_waitp(bar0 + 8 * (gt & 3), (gt >> 2) & 1);
      const uint8_t* sk = stage + (gt & 3) * 2 * C::TB;
      const int ntk = min(TILE, ntok - tb0);
      const int pos0 = start + tb0;
      const bool full = ntk == TILE && (!p.window || pos0 >= seq + (L - 1) - p.window + 1);
      compute(sk, sk + C::TB, ntk, full, pos0, false);
      if (tid == 0 && tl % CKT == 0) s_ch[(tl / CKT + 2) % 3] = newc;
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar0 + 8 * (4 + (gt & 3))) : "memory");
      if (pend_tb >= 0) {
        const int pg = gt - 1;
        mb_waitp(bar0 + 8 * (4 + (pg & 3)), (pg >> 2) & 1);
        issue_tb(pg + 4, pend_tb, pend_n0, pend_n1);
      }
      pend_tb = tb4; pend_n0 = n0; pend_n1 = n1;
    }
    gbase += tl;
    if (is_last) { compute(nt_s, nt_s + C::TB, 8, false, seq, true); ++units; }
    STAMP(4);
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    uint8_t* wsb = (uint8_t*)p.ws + (size_t)(vb * G2 + grp) * MAXS * PBB;
    if (tid == 0) s_bc = atomicAdd(p.cnt + 45056 + vb * G2 + grp, 1);
    __syncthreads();
    uint8_t* blob = wsb + (size_t)s_bc * PBB;
    {
      const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
      const int r0 = h_w * 64 + mt * 16 + g, r1 = r0 + 8;
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        *(uint32_t*)(blob + r0 * 128 + (8 * nn + 2 * t) * 2) = h2pack(o[nn][0] * i0, o[nn][1] * i0);
        *(uint32_t*)(blob + r1 * 128 + (8 * nn + 2 * t) * 2) = h2pack(o[nn][2] * i1, o[nn][3] * i1);
      }
      if (t == 0) { *(float2*)(blob + 128 * 128 + r0 * 8) = make_float2(m0, l0); *(float2*)(blob + 128 * 128 + r1 * 8) = make_float2(m1, l1); }
    }
    __threadfence();
    __syncthreads();
    STAMP(5);
    if (tid == 0) { int old = atomicAdd(p.cnt + 40960 + vb * G2 + grp, units); s_bc = (old + units == nchunk + 1); }
    __syncthreads();
    if (s_bc) {
      __threadfence();
      STAMP(6);
      const int nparts = *(volatile int*)(p.cnt + 45056 + vb * G2 + grp);
      const size_t pstride = PBB;
      const uint8_t* base = wsb;
      const int nsplit2 = nparts;
    const int r = tid >> 1, half = tid & 1;
    float M = -1e30f, Ls = 0.f;
    for (int s0 = 0; s0 < nsplit2; s0 += 8) {
      float2 mlb[8];
      #pragma unroll
      for (int u = 0; u < 8; ++u) mlb[u] = (s0 + u < nsplit2) ? __ldcg((const float2*)(base + (s0 + u) * pstride + 128 * 128 + r * 8)) : make_float2(-1e30f, 0.f);
      #pragma unroll
      for (int u = 0; u < 8; ++u) { float Mn = fmaxf(M, mlb[u].x); Ls = Ls * ex2(M - Mn) + mlb[u].y * ex2(mlb[u].x - Mn); M = Mn; }
    }
    float acc[32];
    #pragma unroll
    for (int d = 0; d < 32; ++d) acc[d] = 0.f;
    for (int s0 = 0; s0 < nsplit2; s0 += 4) {
      float2 mlb[4]; uint4 ovb[4][4];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint8_t* bl = base + (size_t)min(s0 + u, nsplit2 - 1) * pstride;
        mlb[u] = __ldcg((const float2*)(bl + 128 * 128 + r * 8));
        #pragma unroll
        for (int q = 0; q < 4; ++q) ovb[u][q] = __ldcg((const uint4*)(bl + r * 128 + half * 64) + q);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (s0 + u >= nsplit2) break;
        const float w = ex2(mlb[u].x - M) * mlb[u].y;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const __half2* hv = (const __half2*)&ovb[u][q];
          #pragma unroll
          for (int e = 0; e < 4; ++e) { float2 f = __half22float2(hv[e]); acc[q * 8 + 2 * e] += w * f.x; acc[q * 8 + 2 * e + 1] += w * f.y; }
        }
      }
    }
    const float inv = vscale / Ls;
    float ss = 0.f;
    #pragma unroll
    for (int d = 0; d < 32; ++d) { acc[d] *= inv; ss += acc[d] * acc[d]; }
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const int hh = r >> 6, RR = r & 63, j = RR >> 3, qh = grp * 16 + hh * 8 + (RR & 7);
    const __nv_bfloat16* gp = p.qkv + (size_t)(vb * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + half * 32;
    __nv_bfloat16* op = p.out + (size_t)(vb * L + j) * HQ * 64 + qh * 64 + half * 32;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint4 gv = *((const uint4*)gp + q);
      const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
      uint32_t w4[4];
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        float2 gf = __bfloat1622float2(g2[e]);
        __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[q * 8 + 2 * e] * rs / (1.f + __expf(-gf.x)), acc[q * 8 + 2 * e + 1] * rs / (1.f + __expf(-gf.y)));
        w4[e] = *(uint32_t*)&o2;
      }
      *((uint4*)op + q) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
    }
    }
    __syncthreads();
    }
    if (warp == 0) {
      int nb2 = -1;
      for (int d0 = 1; d0 < B && nb2 < 0; d0 += 32) {
        const int d = d0 + lane;
        bool ok = false;
        int cand = 0;
        if (d < B) {
          cand = (b + visit + d) % B;
          const int nn = s_pre[cand + 1] - s_pre[cand];
          const int nck = (nn + CKT * TILE - 1) / (CKT * TILE);
          ok = *(volatile int*)(p.cnt + 36864 + cand * G2 + grp) < nck - STEAL_MIN;
        }
        const unsigned bal = __ballot_sync(0xffffffff, ok);
        if (bal) nb2 = __shfl_sync(0xffffffff, cand, __ffs(bal) - 1);
      }
      if (lane == 0) s_bc = nb2;
    }
    __syncthreads();
    if (s_bc < 0) break;
    vb = s_bc;
    __syncthreads();
  }
  STAMP(7);
  if (tid == 0) {
    __threadfence();
    const int tot = s_spre[B] * G2;
    if (atomicAdd(p.cnt + 49000, 1) == tot - 1) {
      for (int i = 0; i < B * G2; ++i) { p.cnt[36864 + i] = 0; p.cnt[40960 + i] = 0; p.cnt[45056 + i] = 0; }
      p.cnt[49000] = 0;
    }
  }
}
#endif


#if N1_D
void attn_fk8b(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
               torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
               int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t nc,
               double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr(); p.ws = ws.data_ptr<float>(); p.cnt = cnt.data_ptr<int>();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = 8; p.minch = 4; p.minch2 = nc;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(fk8b_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Fk8bCfg::smem(4)); init = true; }
  fk8b_kernel<<<dim3(nc + B, HKV / 2), Fk8bCfg::NT, Fk8bCfg::smem(4), at::cuda::getCurrentCUDAStream()>>>(p);
}
#endif


#define FK8P_R 4
#define FK8P_WS 1
#define FK8P_PREG 32
#define FK8P_CREG 104
#define DMK(lo) dmk(lo)
#define FK8P_P4 1
#define FK8P_N72 1
DEV void wg_m64n64k32_e4m3_hss(uint32_t (&d)[8][2], uint64_t adesc, uint64_t desc, int accum) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
    "%16, %17, p, 1, 1;\n}\n"
    : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]),
      "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1]), "+r"(d[7][0]), "+r"(d[7][1])
    : "l"(adesc), "l"(desc), "r"(accum));
}
// fork vf3: first k-step of S (scale-d 0) with write-only outputs: the "+r" form made the stale accumulator registers
DEV void wg_m64n64k32_e4m3_hss0(uint32_t (&d)[8][2], uint64_t adesc, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
    "%16, %17, 0, 1, 1;\n"
    : "=r"(d[0][0]), "=r"(d[0][1]), "=r"(d[1][0]), "=r"(d[1][1]), "=r"(d[2][0]), "=r"(d[2][1]), "=r"(d[3][0]), "=r"(d[3][1]),
      "=r"(d[4][0]), "=r"(d[4][1]), "=r"(d[5][0]), "=r"(d[5][1]), "=r"(d[6][0]), "=r"(d[6][1]), "=r"(d[7][0]), "=r"(d[7][1])
    : "l"(adesc), "l"(desc));
}
#define P8 1
#ifndef P8_TH
#define P8_TH 8
#endif
#ifndef P8_C
#define P8_C 0
#endif
#define P8_PROD 0
#define P8_VTH 9216
#define P8_ABL_NOCVT 0
#define VX_LDT 1
#define VX_DB 0
#define VX_LATE 0
#define P8_ABL_NOTR 0
DEV uint32_t pk8(uint32_t w0, uint32_t w1) {
  if (P8_ABL_NOCVT) return __byte_perm(w0, w1, 0x7531);
  uint32_t r;
  asm("{\n.reg .b16 l, h;\ncvt.rn.satfinite.e4m3x2.f16x2 l, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 h, %2;\nmov.b32 %0, {l, h};\n}\n"
      : "=r"(r) : "r"(w0), "r"(w1));
  return r;
}
DEV void wg_m64n72k32_e4m3_rs(float (&d)[9][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
    "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
      "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
      "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
      "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
      "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
struct Fk8pCfg {
  static constexpr int NT = FK8P_WS ? 384 : 288, R = FK8P_R;
  static constexpr int TB = 64 * 128;
  static constexpr int RING = 0;
  static constexpr int NEW = RING + R * 2 * TB;
  static constexpr int NEWV = 1024;
  static constexpr int VT = NEW + 2048;
  static constexpr int VTH = 16384;
  static constexpr int ONES = VT + 2 * VTH;
  static constexpr int QH = 4096, Q = ONES + 2048 + ((P8 && !P8_PROD && VX_LDT && VX_DB) ? 2048 : 0);
  static constexpr int META = Q + 8192;
  static constexpr int BAR = META + R * 16 + 16;
  static constexpr int SMEM = BAR + 2 * R * 8;
};
DEV void fk_nbar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEV void fk_narrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEV uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV uint64_t dmk(uint32_t lo) { return ((uint64_t)0x40000040u << 32) | lo; }
DEV void wg_m64n72k16_tb(float (&d)[9][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
    "{%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
      "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
      "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
      "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
      "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
DEV uint32_t h2bc(float x) { __half2 h = __float2half2_rn(x); return *(uint32_t*)&h; }
DEV void wg_m64n64k32_e4m3_h(uint32_t (&d)[8][2], const uint32_t* a, uint64_t desc, int accum) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
    "{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
    : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]),
      "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1]), "+r"(d[7][0]), "+r"(d[7][1])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accum));
}
DEV void fk_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEV void cp16z(uint32_t dst, const void* src, uint32_t sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}

#define FK8P_MINB 2
#define VF4_POLY 0
#define VF4_FMS 0
#define NCK(nn) (((nn) + FK8P_CKT * 64 - 1) / (FK8P_CKT * 64))
#define VF4_VALU 0
DEV uint32_t hsub2u(uint32_t a, uint32_t b) { uint32_t r; asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t hmul2u(uint32_t a, uint32_t b) { uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t ex2poly(uint32_t x) {
  x = hmax2u(x, 0xCB80CB80u);
  const uint32_t r = hadd2u(x, 0x66006600u);
  const uint32_t f = hsub2u(x, hsub2u(r, 0x66006600u));
  uint32_t q = hfma2u(f, 0x2B1B2B1Bu, 0x33B033B0u);
  q = hfma2u(q, f, 0x398C398Cu);
  q = hfma2u(q, f, 0x3C003C00u);
  const uint32_t e = ((r + 0x000F000Fu) << 10) & 0x7C007C00u;
  return hmul2u(q, e);
}
#define VF3_NOLAST 0
#define VF3_NOCP 0
#define VF3_NOPT 0
#define VF3_NOGATHER 0
#define FK8P_STEALMIN STEAL_MIN
#define FM_NB 4
#define FK8P_CKT 4
#if defined(CUSCOPE_HEADER_WORDS)
#define FK8P_FIN() cuscope_tr_.finish(false)
#else
#define FK8P_FIN()
#endif
#if N1_D
__global__ void __launch_bounds__(384, FK8P_MINB) fk8p_kernel(Params p) {
  using C = Fk8pCfg;
  constexpr int L = 8, R = C::R, CKT = FK8P_CKT, MAXS = 128, PBB = 128 * 136;
  extern __shared__ __align__(1024) uint8_t smem[];
  CUSCOPE_INIT();
  CUSCOPE_BEGIN(1);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ci = blockIdx.x, grp = blockIdx.y, G2 = gridDim.y, B = p.B;
  __shared__ int s_pre[121], s_spre[121], s_bc;
  if (warp == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int bb = b0 + lane, nn = 0;
      if (bb < B) nn = p.seq_lens[bb];
      int x = nn;
      #pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o2); if (lane >= o2) x += y; }
      if (bb < B) s_pre[bb] = run + x - nn;
      run += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) s_pre[B] = run;
    __syncwarp();
    const int nT = p.minch2;
    const long long Nl = max(1, run);
    int srun = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int bb = b0 + lane, x0 = 0;
      if (bb < B) {
        const int a0 = (int)(((long long)s_pre[bb] * nT + Nl / 2) / Nl), a1 = (int)(((long long)s_pre[bb + 1] * nT + Nl / 2) / Nl);
        x0 = max(1, a1 - a0);
      }
      int x = x0;
      #pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o2); if (lane >= o2) x += y; }
      if (bb < B) s_spre[bb] = srun + x - x0;
      srun += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) s_spre[B] = srun;
  }
  const uint32_t bar0 = smem_u32(smem + C::BAR);
  if (tid == 0) {
    for (int i = 0; i < R; ++i) { mb_init(bar0 + 8 * i, (FK8P_WS && FK8P_P4) ? 129 : 33); mb_init(bar0 + 8 * (R + i), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  CUSCOPE_END(1);
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // fk8m CTAs may take the SMs fk8p leaves
  if (ci >= s_spre[B]) { FK8P_FIN(); return; }
  int b = 0;
  { int lo2 = 0, hi2 = B - 1; while (lo2 < hi2) { int mid = (lo2 + hi2 + 1) >> 1; if (s_spre[mid] <= ci) lo2 = mid; else hi2 = mid - 1; } b = lo2; }
  const int first_cta = s_spre[b], nsplit = s_spre[b + 1] - first_cta, split = ci - first_cta;
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  int4* meta = (int4*)(smem + C::META);
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(FK8P_PREG) : "memory");
    const int pw = warp - 8;
    if (VF3_NOCP) for (int i = tid - 256; i < R * 2 * C::TB / 16; i += 128) ((uint4*)(smem + C::RING))[i] = make_uint4(0, 0, 0, 0);
    const int rs = lane >> 3, ch = lane & 7;
    const uint32_t o0 = pw * 2048 + rs * 128 + ((ch ^ rs) << 4), o1 = pw * 2048 + rs * 128 + ((ch ^ (rs + 4)) << 4);
    const uint32_t ring = smem_u32(smem + C::RING);
    const uint8_t* kb = p.kc + grp * 128 + ch * 16;
    const uint8_t* vbp = p.vc + grp * 128 + ch * 16;
    volatile int* s_pc = (volatile int*)(meta + R);
    int gk = 0, vb = b;
    int pre = -1;
    for (int visit = 0; ; ++visit) {
      CUSCOPE_BEGIN(6);
      const int n = s_pre[vb + 1] - s_pre[vb];
      const int start = __ldg(p.seq_lens + vb) - n;
      const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
#define CKB(c) ((c) * (CKT * TILE))
#define CKN(c) CKT
      int* ccnt = p.cnt + 36864 + vb * G2 + grp;
      const int* ptab = p.page_table + (size_t)vb * p.pts;
      static_assert(CKT == 4, "VF3_PTC: 4 tiles per chunk");
      auto ldc = [&](int c, int k) -> int {
        const int kq = CKB(c) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
        int r = 0;
        if (!VF3_NOPT && c < nchunk && 2 * (lane >> 4) + k < CKN(c) && kq < n) {
          const int pos = start + kq;
          if (p.page == 1) r = __ldg(ptab + pos);
          else r = __ldg(ptab + pos / p.page) * p.page + pos % p.page;
        }
        return r;
      };
      auto ld = [&](int c, int tt) -> int {
        const int kq = c * (CKT * TILE) + tt * TILE + pw * 16 + (lane & 15);
        int r = 0;
        if (!VF3_NOPT && c < nchunk && kq < n) {
          const int pos = start + kq;
          if (p.page == 1) r = __ldg(ptab + pos);
          else r = __ldg(ptab + pos / p.page) * p.page + pos % p.page;
        }
        return r;
      };
      if (pw == 0 && lane == 0) { s_pc[0] = pre >= 0 ? pre : atomicAdd(ccnt, 1); s_pc[1] = atomicAdd(ccnt, 1); }
      fk_nbar(4, 128);
      int ci2 = 0;
      int cA = s_pc[0];
      int units = 0, t = 0;
      int pend = nchunk;
      int e0 = ldc(cA, 0), e1 = ldc(cA, 1), f0 = 0, f1 = 0;
      while (cA < nchunk) {
        if (t == 0) {
          ++units;
          if (pw == 0 && lane == 0) pend = (s_pc[(ci2 + 1) % 3] < nchunk) ? atomicAdd(ccnt, 1) : nchunk;
          { const int cn = s_pc[(ci2 + 1) % 3]; f0 = ldc(cn, 0); f1 = ldc(cn, 1); }
        }
        int cN = cA, tN = t + 1;
        const bool endc = tN == CKN(cA) || CKB(cA) + tN * TILE >= n;
        if (endc) { cN = s_pc[(ci2 + 1) % 3]; tN = 0; }
        const int esel = (t & 1) ? e1 : e0, ebase = 16 * (t >> 1);
        const int tb = CKB(cA) + t * TILE;
        const int nv = min(TILE, n - tb) - pw * 16;
        const int slot = gk % R;
        if (gk >= R) mb_waitp(bar0 + 8 * (R + slot), ((gk / R) - 1) & 1);
        const uint32_t sb = ring + slot * 2 * C::TB;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int r = __shfl_sync(0xffffffff, esel, ebase + 4 * q + rs);
          const uint32_t sz = (!VF3_NOGATHER && 4 * q + rs < nv) ? 16u : 0u;
          const uint32_t d = sb + ((q & 1) ? o1 : o0) + q * 512;
          if (!VF3_NOCP) {
          cp16z(d, kb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
          cp16z(d + C::TB, vbp + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
          }
        }
        cp_mb_arrive(bar0 + 8 * slot);
        if (pw == 0 && lane == 0) { meta[slot] = make_int4(tb, 0, 0, 0); fk_arrive(bar0 + 8 * slot); }
        ++gk;
        if (endc) {
          if (pw == 0 && lane == 0) s_pc[(ci2 + 2) % 3] = (int)pend;
          fk_nbar(4, 128); ci2 = (ci2 + 1) % 3; cA = cN;
          e0 = f0; e1 = f1;
        }
        t = tN;
      }
      if (pw == 0) {
        int nb2 = -1;
        int c0 = 0;
        for (int d0 = 1; d0 < B && nb2 < 0; d0 += 32) {
          const int d = d0 + lane;
          bool ok = false;
          int cand = 0;
          if (d < B) {
            cand = (b + visit + d) % B;
            const int nn = s_pre[cand + 1] - s_pre[cand];
            const int nck = NCK(nn);
            ok = *(volatile int*)(p.cnt + 36864 + cand * G2 + grp) < nck - FK8P_STEALMIN;
          }
          unsigned bal = __ballot_sync(0xffffffff, ok);
          while (bal && nb2 < 0) {
            const int src = __ffs(bal) - 1; bal &= bal - 1;
            const int cd = __shfl_sync(0xffffffff, cand, src);
            int c = 0;
            if (lane == 0) c = atomicAdd(p.cnt + 36864 + cd * G2 + grp, 1);
            c = __shfl_sync(0xffffffff, c, 0);
            const int nn = s_pre[cd + 1] - s_pre[cd];
            if (c < NCK(nn)) { nb2 = cd; c0 = c; }
          }
        }
        if (lane == 0) s_pc[3] = nb2 < 0 ? -1 : ((c0 << 8) | nb2);
      }
      fk_nbar(4, 128);
      const int nb2 = s_pc[3] < 0 ? -1 : (s_pc[3] & 255);
      pre = s_pc[3] < 0 ? -1 : (s_pc[3] >> 8);
      {
        const int slot = gk % R;
        if (gk >= R) mb_waitp(bar0 + 8 * (R + slot), ((gk / R) - 1) & 1);
        if (pw == 0 && lane == 0) meta[slot] = make_int4(-1, units, nb2, 0);
        __syncwarp();
        fk_arrive(bar0 + 8 * slot);
        if (pw == 0 && lane == 0) fk_arrive(bar0 + 8 * slot);
        ++gk;
      }
      fk_nbar(4, 128);
      CUSCOPE_END(6);
      if (nb2 < 0) break;
      vb = nb2;
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(FK8P_CREG) : "memory");
  const int g = lane >> 2, t = lane & 3;
  const int h_w = warp >> 2, mt = warp & 3;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  const uint32_t sl2h = h2bc(sl2);
  uint8_t* qs = smem + C::Q;
  uint8_t* nt_s = smem + C::NEW;
  uint8_t* vt = smem + C::VT;
  const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
  const uint32_t dlo_k = ((smem_u32(smem + C::RING) + h_w * 64) & 0x3FFFF) >> 4 | 0x10000u;
  const uint32_t dlo_v = ((smem_u32(vt) + h_w * C::VTH) & 0x3FFFF) >> 4 | ((uint32_t)((C::ONES - C::VT - h_w * C::VTH) >> 4) << 16);
  if (!(VX_LDT && VX_DB) && tid < 64) { const int r = tid >> 2, w = tid & 3; *(uint32_t*)(smem + C::ONES + r * 128 + (r & 7) * 16 + w * 4) = 0x3c003c00u; }
  for (int i = tid; i < ((VX_LDT && VX_DB) ? 1024 : 512); i += 256) *(uint32_t*)(vt + (i >> 8) * P8_VTH + 8192 + (i & 255) * 4) = 0x38383838u;
  const uint32_t dlo_v8 = ((smem_u32(vt) + h_w * P8_VTH) & 0x3FFFF) >> 4 | 0x10000u;
#define VDESC8(kk) DMK(dlo_v8 + vx_dvo + (kk) * 2u)
  int vxb = 0;
  uint32_t vx_dvo = 0u;
  const uint32_t vx_loff = (uint32_t)((16 * ((lane >> 3) >> 1) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + (((h_w * 4 + (warp & 3)) ^ (lane & 7)) << 4));
  const uint32_t vx_st0 = smem_u32(vt + h_w * P8_VTH) + (uint32_t)((16 * (warp & 3) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4));
  const int vtok = (tid & 127) >> 2, vc4 = tid & 3;
  const uint32_t vsrc0 = swz(vtok, h_w * 4 + vc4);
  const uint32_t vdst00 = h_w * C::VTH + vtok * 128 + (((2 * vc4) ^ (vtok & 7)) << 4);
  int kc = 0;
  int vb = b;
  for (int visit = 0; ; ++visit) {
    const bool is_last = visit == 0 && split == nsplit - 1;
    CUSCOPE_BEGIN(2);
    const int n = s_pre[vb + 1] - s_pre[vb];
    const int seq = __ldg(p.seq_lens + vb);
    const int start = seq - n;
    const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
    {
      const int nrows = 128 + (is_last ? 32 : 0);
      constexpr int XK = 5;
      uint4 xra[XK];
      #pragma unroll
      for (int kx = 0; kx < XK; ++kx) {
        const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
        xra[kx] = make_uint4(0, 0, 0, 0);
        if (r < nrows) {
          int j, col;
          if (r < 128) { j = r >> 4; col = (grp * 16 + (r & 15)) * 64; }
          else { int rr = r - 128; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (grp * 2 + (rr & 1)) * 64; }
          xra[kx] = __ldg((const uint4*)(p.qkv + (size_t)(vb * L + j) * qkvW + col + 8 * c8));
        }
      }
      #pragma unroll
      for (int kx = 0; kx < XK; ++kx) {
        const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
        const uint4 xr = xra[kx];
        float x[8];
        const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
        #pragma unroll
        for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
        float ss = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        if (r < nrows) {
          int j, kind, hl;
          if (r < 128) { j = r >> 4; kind = 0; hl = r & 15; } else { int rr = r - 128; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hl = rr & 1; }
          if (kind < 2) {
            float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            #pragma unroll
            for (int q = 0; q < 8; ++q) x[q] *= rs;
            if (p.inv_freq) {
              #pragma unroll
              for (int q = 0; q < 4; ++q) {
                float ang = __fmul_rn((float)(seq + j), p.inv_freq[4 * c8 + q]);
                double ad = (double)ang;
                double kq = rint(ad * 0.15915494309189535);
                float ra = (float)fma(-kq, 6.283185307179586, ad);
                float sn, cs; __sincosf(ra, &sn, &cs);
                float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
                x[2 * q] = y0; x[2 * q + 1] = y1;
              }
            }
          }
          if (kind == 0) {
            const int qm = j * 8 + (hl & 7);
            *(uint2*)(qs + (hl >> 3) * C::QH + qm * 64 + ((((c8 >> 1) ^ ((qm >> 1) & 3))) << 4) + (c8 & 1) * 8) =
              make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
          } else {
            float sc = 1.f / (kind == 1 ? kscale : vscale);
            uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
            uint8_t* dst = nt_s + (kind == 2 ? C::NEWV : 0);
            const int byte = hl * 64 + 8 * c8;
            *(uint2*)(dst + swz(j, byte >> 4) + (byte & 15)) = v;
            const int64_t crow = __ldg(p.cache_loc + vb * L + j);
            *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + hl) * 64 + 8 * c8) = v;
          }
        }
      }
      if (!FK8P_N72 && is_last) for (int i = tid; i < 2 * 56 * 32; i += 256) {
        int kv = i / (56 * 32), rem = i % (56 * 32);
        *(uint32_t*)(nt_s + kv * C::TB + (8 + rem / 32) * 128 + (rem % 32) * 4) = 0u;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    fk_nbar(1, 256);
    CUSCOPE_END(2);
    CUSCOPE_BEGIN(3);
    const uint32_t dqa = (smem_u32(qs + h_w * C::QH) & 0x3FFFF) >> 4 | 0x10000u;
#define QDESC(off) (((uint64_t)0x80000020u << 32) | (dqa + (off)))
    constexpr int NO = 9;
    float o[NO][4];
    #pragma unroll
    for (int i = 0; i < NO; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f;
    float la[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t nm0 = 0x7b537b53u, nm1 = 0x7b537b53u;
    uint32_t nc0 = nm0, nc1 = nm1;
#define NC0 nc0
#define NC1 nc1
    auto build_vt = [&](const uint8_t* sv8, bool newtile, int half = 0) {
      #pragma unroll
      for (int kq = 0; kq < 2; ++kq) {
        uint4 x = *(const uint4*)(sv8 + vsrc0 + kq * 4096);
        if (FK8P_N72 && newtile && (kq || vtok >= 8)) x = make_uint4(0, 0, 0, 0);
        uint4 y0, y1;
        up2(x.x, y0.x, y0.y); up2(x.y, y0.z, y0.w); up2(x.z, y1.x, y1.y); up2(x.w, y1.z, y1.w);
        *(uint4*)(vt + vdst00 + half * 8192 + kq * 4096) = y0;
        *(uint4*)(vt + (vdst00 ^ 16u) + half * 8192 + kq * 4096) = y1;
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    };
    auto mask_t = [&](uint32_t (&sh)[8][2], int ntk, bool newtile) {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = nn * 8 + 2 * t;
          const int jr = e ? jr1 : jr0;
          const bool ok0 = newtile ? (r < L && r <= jr) : (r < ntk);
          const bool ok1 = newtile ? (r + 1 < L && r + 1 <= jr) : (r + 1 < ntk);
          sh[nn][e] = (ok0 ? (sh[nn][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][e] & 0xffff0000u) : 0xfc000000u);
        }
      }
    };
    auto compute2 = [&](const uint8_t* skA, const uint8_t* svA, int ntkA, const uint8_t* skB, const uint8_t* svB, int ntkB,
                        bool hb, bool newtile, uint32_t relA, uint32_t relB) {
      uint32_t sa[8][2], sb[8][2];
      const uint32_t dkA = dlo_k + ((uint32_t)(skA - smem) >> 4), dkB = dlo_k + ((uint32_t)(skB - smem) >> 4);
      auto vx_tr = [&]() {
        const uint32_t a0 = smem_u32(svA) + vx_loff, b0 = smem_u32(svB) + vx_loff;
        #pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
          uint32_t r0, r1, r2, r3;
          ldsm4t((pp < 2 ? a0 : b0) + (pp & 1) * 4096, r0, r1, r2, r3);
          if (newtile) { if (pp) r0 = 0u; r1 = r2 = r3 = 0u; }
          stsm4((vx_st0 + (VX_DB ? (uint32_t)vxb * 18432u : 0u)) ^ (uint32_t)(pp << 5), __byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      };
      if (!P8_ABL_NOTR && !VX_LATE) vx_tr();
      wg_fence();
      wg_m64n64k32_e4m3_hss0(sa, QDESC(0), DMK(dkA));
      wg_m64n64k32_e4m3_hss(sa, QDESC(2), DMK(dkA + 2), 1);
      wg_m64n64k32_e4m3_hss0(sb, QDESC(0), DMK(dkB));
      wg_m64n64k32_e4m3_hss(sb, QDESC(2), DMK(dkB + 2), 1);
      wg_commit();
      if (!P8_ABL_NOTR && VX_LATE) vx_tr();
      fk_nbar(2 + h_w, 128);
      wg_wait0();
      if (relA) { __syncwarp(); if (lane == 0) { fk_arrive(relA); if (relB) fk_arrive(relB); } }
      if (ntkA < TILE) mask_t(sa, ntkA, newtile);
      if (ntkB < TILE) mask_t(sb, ntkB, false);
      {
        uint32_t xa0 = sa[0][0], xa1 = sa[0][1], xb0 = sb[0][0], xb1 = sb[0][1];
        #pragma unroll
        for (int nn = 1; nn < 8; ++nn) { xa0 = hmax2u(xa0, sa[nn][0]); xa1 = hmax2u(xa1, sa[nn][1]); xb0 = hmax2u(xb0, sb[nn][0]); xb1 = hmax2u(xb1, sb[nn][1]); }
        const uint32_t x0 = hmax2u(xa0, xb0), x1 = hmax2u(xa1, xb1);
        const uint32_t ym = hmax2u(hfma2u(x0, sl2h, nm0), hfma2u(x1, sl2h, nm1));
        const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
        if (__any_sync(0xffffffff, !(hmf <= (float)(P8 ? P8_TH : 8)))) {
          float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
          float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
          mx0 *= sl2; mx1 *= sl2;
          const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
          const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
          m0 = mn0; m1 = mn1;
          nm0 = h2bc(-mn0); nm1 = h2bc(-mn1);
          nc0 = h2bc((float)P8_C - mn0); nc1 = h2bc((float)P8_C - mn1);
          #pragma unroll
          for (int i = 0; i < NO; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
        }
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) {
          if (nn < VF4_POLY) { sa[nn][0] = ex2poly(hfma2u(sa[nn][0], sl2h, NC0)); sa[nn][1] = ex2poly(hfma2u(sa[nn][1], sl2h, NC1)); }
          else { sa[nn][0] = ex2h2(hfma2u(sa[nn][0], sl2h, NC0)); sa[nn][1] = ex2h2(hfma2u(sa[nn][1], sl2h, NC1)); }
        }
      }
      if (P8_PROD && newtile) {
        const uint8_t* vn = nt_s + C::NEWV;
        const uint32_t a4[4] = {sa[0][0], sa[0][1], 0u, 0u};
        #pragma unroll
        for (int nb = 0; nb < 9; ++nb) {
          uint32_t b0 = 0x3c003c00u;
          if (nb < 8) {
            const int dcol = h_w * 64 + 8 * nb + g;
            const uint32_t v0 = vn[swz(2 * t, dcol >> 4) + (dcol & 15)], v1 = vn[swz(2 * t + 1, dcol >> 4) + (dcol & 15)];
            uint32_t hi; up2(v0 | (v1 << 8), b0, hi);
          }
          mma16(o[nb], a4, b0, 0u);
        }
      } else {
        uint32_t q8[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          q8[kk][0] = pk8(sa[4 * kk][0], sa[4 * kk + 1][0]); q8[kk][1] = pk8(sa[4 * kk][1], sa[4 * kk + 1][1]);
          q8[kk][2] = pk8(sa[4 * kk + 2][0], sa[4 * kk + 3][0]); q8[kk][3] = pk8(sa[4 * kk + 2][1], sa[4 * kk + 3][1]);
        }
        wg_fence();
        wg_m64n72k32_e4m3_rs(o, q8[0], VDESC8(0));
        wg_m64n72k32_e4m3_rs(o, q8[1], VDESC8(1));
        wg_commit();
      }
      if (!(P8 && P8_PROD && newtile)) {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        if (nn < VF4_POLY) { sb[nn][0] = ex2poly(hfma2u(sb[nn][0], sl2h, NC0)); sb[nn][1] = ex2poly(hfma2u(sb[nn][1], sl2h, NC1)); }
        else { sb[nn][0] = ex2h2(hfma2u(sb[nn][0], sl2h, NC0)); sb[nn][1] = ex2h2(hfma2u(sb[nn][1], sl2h, NC1)); }
      }
      {
        uint32_t q8[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          q8[kk][0] = pk8(sb[4 * kk][0], sb[4 * kk + 1][0]); q8[kk][1] = pk8(sb[4 * kk][1], sb[4 * kk + 1][1]);
          q8[kk][2] = pk8(sb[4 * kk + 2][0], sb[4 * kk + 3][0]); q8[kk][3] = pk8(sb[4 * kk + 2][1], sb[4 * kk + 3][1]);
        }
        wg_fence();
        wg_m64n72k32_e4m3_rs(o, q8[0], VDESC8(2));
        wg_m64n72k32_e4m3_rs(o, q8[1], VDESC8(3));
        wg_commit();
      }
      }
      wg_wait0();
    };
    int units = 0, nxt = -1;
    for (;;) {
      const int slotA = kc % R;
      mb_waitp(bar0 + 8 * slotA, (kc / R) & 1);
      const int4 mdA = meta[slotA];
      if (mdA.x < 0) {
        ++kc; units = mdA.y; nxt = mdA.z;
        __syncwarp();
        if (lane == 0) fk_arrive(bar0 + 8 * (R + slotA));
        break;
      }
      const int slotB = (kc + 1) % R;
      mb_waitp(bar0 + 8 * slotB, ((kc + 1) / R) & 1);
      const int4 mdB = meta[slotB];
      const bool hb = mdB.x >= 0;
      kc += hb ? 2 : 1;
      const uint8_t* skA = smem + C::RING + slotA * 2 * C::TB;
      const uint8_t* skB = hb ? smem + C::RING + slotB * 2 * C::TB : skA;
      compute2(skA, skA + C::TB, min(TILE, n - mdA.x), skB, skB + C::TB, hb ? min(TILE, n - mdB.x) : 0, hb, false,
               bar0 + 8 * (R + slotA), hb ? bar0 + 8 * (R + slotB) : 0u);
    }
    if (!VF3_NOLAST && is_last) { compute2(nt_s, nt_s + C::NEWV, 8, nt_s, nt_s + C::NEWV, 0, false, true, 0u, 0u); ++units; }
    CUSCOPE_END(3);
    const float l0 = o[8][0], l1 = o[8][2];
    bool vf2_merged = false;
    if (units > 0) {
      CUSCOPE_BEGIN(4);
      uint8_t* wsb = (uint8_t*)p.ws + (size_t)(vb * G2 + grp) * MAXS * PBB;
      if (tid == 0) s_bc = atomicAdd(p.cnt + 45056 + vb * G2 + grp, 1);
      fk_nbar(1, 256);
      uint8_t* blob = wsb + (size_t)s_bc * PBB;
      {
        const float i0 = l0 > 0.f ? (VF4_VALU ? 256.f : 1.f) / l0 : 0.f, i1 = l1 > 0.f ? (VF4_VALU ? 256.f : 1.f) / l1 : 0.f;
        const int r0 = h_w * 64 + mt * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int D = 0; D < 4; ++D) {
          *(uint2*)(blob + r0 * 128 + (16 * D + 4 * t) * 2) = make_uint2(h2pack(o[2 * D][0] * i0, o[2 * D + 1][0] * i0), h2pack(o[2 * D][1] * i0, o[2 * D + 1][1] * i0));
          *(uint2*)(blob + r1 * 128 + (16 * D + 4 * t) * 2) = make_uint2(h2pack(o[2 * D][2] * i1, o[2 * D + 1][2] * i1), h2pack(o[2 * D][3] * i1, o[2 * D + 1][3] * i1));
        }
        if (t == 0) { *(float2*)(blob + 128 * 128 + r0 * 8) = make_float2(m0, l0); *(float2*)(blob + 128 * 128 + r1 * 8) = make_float2(m1, l1); }
      }
      __threadfence();
      fk_nbar(1, 256);
      if (tid == 0) red_rel_add(p.cnt + 40960 + vb * G2 + grp, (uint32_t)units + (is_last ? 0x8000u - (uint32_t)(nchunk + 1) : 0u) + (1u << 16));
      CUSCOPE_END(4);
      if (false) {
        CUSCOPE_BEGIN(5);
        vf2_merged = true;
        CUSCOPE_BEGIN(7);

        __threadfence();
        const int nparts = *(volatile int*)(p.cnt + 45056 + vb * G2 + grp);
        const uint8_t* base = wsb;
        const int r = tid >> 1, half = tid & 1;
        if (nparts <= 32) {
          uint8_t* sm_w = smem + C::VT;
          uint8_t* sm_g = smem + C::VT + 16384;
          const int hh = r >> 6, RR = r & 63, j = RR >> 3, qh = grp * 16 + hh * 8 + (RR & 7);
          const __nv_bfloat16* gp = p.qkv + (size_t)(vb * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + half * 32;
          const uint32_t gdst = smem_u32(sm_g + r * 128 + half * 64);
          #pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(gdst + 16 * q), "l"(gp + 8 * q) : "memory");
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          CUSCOPE_END(7);
          CUSCOPE_BEGIN(8);
          float2 mlv[32];
          #pragma unroll
          for (int u = 0; u < 32; ++u) mlv[u] = (u < nparts) ? __ldcg((const float2*)(base + u * PBB + 128 * 128 + r * 8)) : make_float2(-1e30f, 0.f);
          float M = -1e30f;
          #pragma unroll
          for (int u = 0; u < 32; ++u) M = fmaxf(M, mlv[u].x);
          float Ls = 0.f;
          #pragma unroll
          for (int u = 0; u < 32; ++u) {
            const float w = mlv[u].y * ex2(mlv[u].x - M);
            Ls += w;
            if (half == 0 && u < nparts) ((float*)sm_w)[u * 128 + r] = w;
          }
          __syncwarp();
          CUSCOPE_END(8);
          CUSCOPE_BEGIN(9);
          float acc[32];
          #pragma unroll
          for (int d = 0; d < 32; ++d) acc[d] = 0.f;
          for (int s0 = 0; s0 < nparts; s0 += FM_NB) {
            uint4 ov[FM_NB][4];
            #pragma unroll
            for (int u = 0; u < FM_NB; ++u) {
              const uint8_t* bl = base + (size_t)min(s0 + u, nparts - 1) * PBB + r * 128 + half * 64;
              #pragma unroll
              for (int q = 0; q < 4; ++q) ov[u][q] = __ldcg((const uint4*)bl + q);
            }
            #pragma unroll
            for (int u = 0; u < FM_NB; ++u) {
              const float w = (s0 + u < nparts) ? ((const float*)sm_w)[(s0 + u) * 128 + r] : 0.f;
              #pragma unroll
              for (int q = 0; q < 4; ++q) {
                const __half2* hv = (const __half2*)&ov[u][q];
                #pragma unroll
                for (int e = 0; e < 4; ++e) { float2 f = __half22float2(hv[e]); acc[q * 8 + 2 * e] += w * f.x; acc[q * 8 + 2 * e + 1] += w * f.y; }
              }
            }
          }
          CUSCOPE_END(9);
          CUSCOPE_BEGIN(10);
          const float inv = vscale / Ls;
          float ss = 0.f;
          #pragma unroll
          for (int d = 0; d < 32; ++d) { acc[d] *= inv; ss += acc[d] * acc[d]; }
          ss += __shfl_xor_sync(0xffffffff, ss, 1);
          const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          asm volatile("cp.async.wait_all;\n" ::: "memory");
          __nv_bfloat16* op = p.out + (size_t)(vb * L + j) * HQ * 64 + qh * 64 + half * 32;
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            uint4 gv = *(const uint4*)(sm_g + r * 128 + half * 64 + 16 * q);
            const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
            uint32_t w4[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
              float2 gf = __bfloat1622float2(g2[e]);
              __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[q * 8 + 2 * e] * rs / (1.f + __expf(-gf.x)), acc[q * 8 + 2 * e + 1] * rs / (1.f + __expf(-gf.y)));
              w4[e] = *(uint32_t*)&o2;
            }
            *((uint4*)op + q) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
          }
          CUSCOPE_END(10);
        } else
        {
        float M = -1e30f, Ls = 0.f;
        for (int s0 = 0; s0 < nparts; s0 += 8) {
          float2 mlb[8];
          #pragma unroll
          for (int u = 0; u < 8; ++u) mlb[u] = (s0 + u < nparts) ? __ldcg((const float2*)(base + (s0 + u) * PBB + 128 * 128 + r * 8)) : make_float2(-1e30f, 0.f);
          #pragma unroll
          for (int u = 0; u < 8; ++u) { float Mn = fmaxf(M, mlb[u].x); Ls = Ls * ex2(M - Mn) + mlb[u].y * ex2(mlb[u].x - Mn); M = Mn; }
        }
        float acc[32];
        #pragma unroll
        for (int d = 0; d < 32; ++d) acc[d] = 0.f;
        for (int s0 = 0; s0 < nparts; s0 += 2) {
          float2 mlb[2]; uint4 ovb[2][4];
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            const uint8_t* bl = base + (size_t)min(s0 + u, nparts - 1) * PBB;
            mlb[u] = __ldcg((const float2*)(bl + 128 * 128 + r * 8));
            #pragma unroll
            for (int q = 0; q < 4; ++q) ovb[u][q] = __ldcg((const uint4*)(bl + r * 128 + half * 64) + q);
          }
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            if (s0 + u >= nparts) break;
            const float w = ex2(mlb[u].x - M) * mlb[u].y;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
              const __half2* hv = (const __half2*)&ovb[u][q];
              #pragma unroll
              for (int e = 0; e < 4; ++e) { float2 f = __half22float2(hv[e]); acc[q * 8 + 2 * e] += w * f.x; acc[q * 8 + 2 * e + 1] += w * f.y; }
            }
          }
        }
        const float inv = vscale / Ls;
        float ss = 0.f;
        #pragma unroll
        for (int d = 0; d < 32; ++d) { acc[d] *= inv; ss += acc[d] * acc[d]; }
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const int hh = r >> 6, RR = r & 63, j = RR >> 3, qh = grp * 16 + hh * 8 + (RR & 7);
        const __nv_bfloat16* gp = p.qkv + (size_t)(vb * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + half * 32;
        __nv_bfloat16* op = p.out + (size_t)(vb * L + j) * HQ * 64 + qh * 64 + half * 32;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          uint4 gv = *((const uint4*)gp + q);
          const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
          uint32_t w4[4];
          #pragma unroll
          for (int e = 0; e < 4; ++e) {
            float2 gf = __bfloat1622float2(g2[e]);
            __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[q * 8 + 2 * e] * rs / (1.f + __expf(-gf.x)), acc[q * 8 + 2 * e + 1] * rs / (1.f + __expf(-gf.y)));
            w4[e] = *(uint32_t*)&o2;
          }
          *((uint4*)op + q) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
        }
        }
      }
    }
    if (vf2_merged) { CUSCOPE_END(5); }
    fk_nbar(1, 256);
    if (nxt < 0) break;
    vb = nxt;
  }
  if (tid == 0) {
    __threadfence();
    const int tot = s_spre[B] * G2;
    s_bc = atomicAdd(p.cnt + 49000, 1) == tot - 1;
  }
  fk_nbar(1, 256);
  if (s_bc) {
    for (int i = tid; i < B * G2; i += 256) {
      p.cnt[36864 + i] = 0;
    }
    if (tid == 0) p.cnt[49000] = 0;
  }
  FK8P_FIN();
}
#endif


#if N1_D
__global__ void __launch_bounds__(128) fk8m_kernel(Params p) {
  constexpr int L = 8, PBB = 128 * 136, MAXS = 128;
  const int G2 = p.HKV / 2;
  const int slice = blockIdx.x & 7, rg = blockIdx.x >> 3;
  const int vb = rg / G2, grp = rg - vb * G2;
  const int tid = threadIdx.x, row = slice * 16 + (tid >> 3), d8 = tid & 7;
  const int HQ = p.HQ, HKV = p.HKV, qkvW = (2 * HQ + 2 * HKV) * 64;
  const int hh = row >> 6, RR = row & 63, j = RR >> 3, qh = grp * 16 + hh * 8 + (RR & 7);
  const uint4 gv = __ldg((const uint4*)(p.qkv + (size_t)(vb * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + d8 * 8));
  asm volatile("griddepcontrol.wait;\n" ::: "memory");   // fk8p's partials and counts (the gate is an input: loaded above)
  const int nparts = __ldcg(p.cnt + 61440 + rg);
  const uint8_t* base = (const uint8_t*)p.ws + (size_t)rg * MAXS * PBB;
  float M = -1e30f, Ls = 0.f, acc[8];
  #pragma unroll
  for (int d = 0; d < 8; ++d) acc[d] = 0.f;
  for (int s0 = 0; s0 < nparts || (VF4_FMS && s0 == 0); s0 += 16) {
    float2 ml[16]; uint4 ov[16];
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
      ml[u] = make_float2(-1e30f, 0.f); ov[u] = make_uint4(0, 0, 0, 0);
      if (s0 + u < nparts) {
        const uint8_t* bl = base + (size_t)(s0 + u) * PBB;
        ml[u] = __ldcg((const float2*)(bl + 128 * 128 + row * 8));
        ov[u] = __ldcg((const uint4*)(bl + row * 128 + d8 * 16));
      }
    }
    float Mn = M;
    #pragma unroll
    for (int u = 0; u < 16; ++u) Mn = fmaxf(Mn, ml[u].x);
    const float c = ex2(M - Mn);
    Ls *= c;
    #pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] *= c;
    M = Mn;
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
      const float w = ml[u].y * ex2(ml[u].x - M);
      Ls += w;
      const __half2* hv = (const __half2*)&ov[u];
      #pragma unroll
      for (int e = 0; e < 4; ++e) { float2 f = __half22float2(hv[e]); acc[2 * e] += w * f.x; acc[2 * e + 1] += w * f.y; }
    }
  }
  const float inv = *p.v_scale / Ls;
  float ss = 0.f;
  #pragma unroll
  for (int d = 0; d < 8; ++d) { acc[d] *= inv; ss += acc[d] * acc[d]; }
  ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
  uint32_t w4[4];
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    float2 gf = __bfloat1622float2(g2[e]);
    __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[2 * e] * rs / (1.f + __expf(-gf.x)), acc[2 * e + 1] * rs / (1.f + __expf(-gf.y)));
    w4[e] = *(uint32_t*)&o2;
  }
  *(uint4*)(p.out + (size_t)(vb * L + j) * HQ * 64 + qh * 64 + d8 * 8) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
}
#endif


#if N1_D
__global__ void __launch_bounds__(128) fk8q_kernel(Params p) {
  constexpr int L = 8, PBB = 128 * 136, MAXS = 128;
  const int G2 = p.HKV / 2;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rg = blockIdx.x >> 5, slice = blockIdx.x & 31, vb = rg / G2, grp = rg - vb * G2;
  const int row = slice * 4 + warp;
  const int HQ = p.HQ, HKV = p.HKV, qkvW = (2 * HQ + 2 * HKV) * 64;
  const int hh = row >> 6, RR = row & 63, j = RR >> 3, qh = grp * 16 + hh * 8 + (RR & 7);
  const __nv_bfloat162 gv = *(const __nv_bfloat162*)(p.qkv + (size_t)(vb * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + 2 * lane);
  const float vscale = *p.v_scale;
  uint32_t v = 0u;
  if (lane == 0) v = AF1P_DIAG ? ld_acq(p.cnt + 40960 + rg) : poll_done<true>(p.cnt + 40960 + rg);
  v = __shfl_sync(0xffffffff, v, 0);
  const int nparts = AF1P_DIAG ? 20 : (int)(v >> 16);
  const uint8_t* base = (const uint8_t*)p.ws + (size_t)rg * MAXS * PBB;
  float M = -1e30f, Ls = 0.f, a0 = 0.f, a1 = 0.f;
  for (int s0 = 0; s0 < nparts; s0 += 32) {
    const int ns = min(32, nparts - s0);
    uint32_t ov[32];
    #pragma unroll
    for (int u = 0; u < 32; ++u) ov[u] = u < ns ? __ldcg((const uint32_t*)(base + (size_t)(s0 + u) * PBB + row * 128 + lane * 4)) : 0u;
    float2 ml = make_float2(-1e30f, 0.f);
    if (lane < ns) ml = __ldcg((const float2*)(base + (size_t)(s0 + lane) * PBB + 128 * 128 + row * 8));
    float Mn = ml.x;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) Mn = fmaxf(Mn, __shfl_xor_sync(0xffffffff, Mn, o2));
    Mn = fmaxf(Mn, M);
    const float c = ex2(M - Mn);
    Ls *= c; a0 *= c; a1 *= c; M = Mn;
    const float w = lane < ns ? ml.y * ex2(ml.x - M) : 0.f;
    float ls = w;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, o2);
    Ls += ls;
    #pragma unroll
    for (int u = 0; u < 32; ++u) {
      const float wu = __shfl_sync(0xffffffff, w, u);
      if (u < ns) { const float2 o = __half22float2(*(const __half2*)&ov[u]); a0 += wu * o.x; a1 += wu * o.y; }
    }
  }
  const float inv = vscale / Ls, x0 = a0 * inv, x1 = a1 * inv;
  float ss = x0 * x0 + x1 * x1;
  #pragma unroll
  for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
  const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
  *(__nv_bfloat162*)(p.out + (size_t)(vb * L + j) * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(x0 * rs * g0, x1 * rs * g1);
  if (lane == 0) {
    const int old = atomicAdd(p.cnt + 60416 + rg, 1);
    if (old == 127) { p.cnt[40960 + rg] = 0; p.cnt[45056 + rg] = 0; p.cnt[60416 + rg] = 0; }
  }
}
#endif


#if N1_D
void attn_fk8p(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
               torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
               int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t nc,
               double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr(); p.ws = ws.data_ptr<float>(); p.cnt = cnt.data_ptr<int>();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = 8; p.minch = 4; p.minch2 = nc;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(fk8p_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Fk8pCfg::SMEM); init = true; }
  fk8p_kernel<<<dim3(nc + B, HKV / 2), Fk8pCfg::NT, Fk8pCfg::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(B * (HKV / 2) * 8); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cfg.gridDim = dim3(B * (HKV / 2) * 32);
    cudaLaunchKernelEx(&cfg, fk8q_kernel, p);
  }
}
#endif


#if N1_D
void attn_fk8(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
              int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t nc,
              double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt, int64_t ckt) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.amode = ckt;
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = invf.numel() ? invf.data_ptr<float>() : nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr(); p.ws = ws.data_ptr<float>(); p.cnt = cnt.data_ptr<int>();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = 8; p.minch = 4; p.minch2 = nc;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(fk8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Sk8Cfg::smem(4)); init = true; }
  fk8_kernel<<<dim3(nc + B, HKV), Sk8Cfg::NT, Sk8Cfg::smem(4), at::cuda::getCurrentCUDAStream()>>>(p);
}
#endif


#if N1_D
int64_t sk8_clusters(int64_t cl, int64_t maxt) {
  cudaFuncSetAttribute(sk8_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, Sk8Cfg::smem(8));
  cudaFuncSetAttribute(sk8_kernel<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cl * 64, 1); cfg.blockDim = dim3(Sk8Cfg::NT); cfg.dynamicSmemBytes = Sk8Cfg::smem(maxt);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  int n = 0;
  cudaOccupancyMaxActiveClusters(&n, sk8_kernel<1>, &cfg);
  return n;
}
#endif

#if N1_A
int64_t sk8w_clusters(int64_t cl) {
  cudaFuncSetAttribute(sk8_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, Sk8Cfg::smemw(SK8_RS(2), 2) + 72 * 136);
  cudaFuncSetAttribute(sk8_kernel<2>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cl * 64, 1); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = Sk8Cfg::smemw(SK8_RS(2), 2) + 72 * 136;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  int n = 0;
  cudaOccupancyMaxActiveClusters(&n, sk8_kernel<2>, &cfg);
  return n;
}
#endif

#if (N1_A || N1_B || N1_D)
void attn_sk8(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
              int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t cl,
              double qk_factor, double sm_scale, torch::Tensor dbg, int64_t ncl, torch::Tensor ws, torch::Tensor cnt, int64_t amode, int64_t nwg) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.amode = amode;
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = invf.numel() ? invf.data_ptr<float>() : nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = 8; p.flat = ncl; p.minch2 = (int)(amode >> 8); amode &= 255; p.amode = amode;
  p.ws = ws.numel() ? ws.data_ptr<float>() : nullptr; p.cnt = cnt.data_ptr<int>();
  static bool init = false;
  if (!init) {
#if N1_D
    cudaFuncSetAttribute(sk8_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, Sk8Cfg::smemw(4, 1) + 72 * 136);
#endif
#if N1_D
    cudaFuncSetAttribute(sk8_kernel<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
#endif
#if N1_A
    cudaFuncSetAttribute(sk8_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, Sk8Cfg::smemw(SK8_RS(2), 2) + 72 * 136 * ((VS3_DP || VS4_DP) ? 2 : 1));
#endif
#if N1_A
    cudaFuncSetAttribute(sk8_kernel<2>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
#endif
#if N1_B
    cudaFuncSetAttribute(sk8_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, Sk8Cfg::smemw(SK8_RS(4), 4) + 72 * 136 * (VS3_DP ? 4 : 1));
#endif
#if N1_B
    cudaFuncSetAttribute(sk8_kernel<4>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
#endif
#if N1_A
    cudaFuncSetAttribute(sk8_kernel<2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Sk8Cfg::smemw(SK8_RS(2), 2) + 72 * 136 * ((VS3_DP || VS4_DP) ? 2 : 1));
#endif
#if N1_A
    cudaFuncSetAttribute(sk8_kernel<2, true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
#endif
#if N1_B
    cudaFuncSetAttribute(sk8_kernel<4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Sk8Cfg::smemw(T9WS_ON(4, true) ? 16 : SK8_RS(4), 4) + 72 * 136 * (VS3_DP ? 4 : 1) + ((T9WS_ON(4, true) && T9_PW >= 8) ? 4096 : 0));
#endif
#if N1_B
    cudaFuncSetAttribute(sk8_kernel<4, true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
#endif
    init = true; }
  bool lean = VS3_LEAN && page == 1 && ncl == 1 && (!VS4_CC || (p.inv_freq && ((nwg == 2 && cl == 16) || (nwg == 4 && cl != 16))));
  if (T9WS_ON(4, true) && nwg == 4 && cl < 2) lean = false;
  const bool t9ws = T9WS_ON(4, true) && nwg == 4 && lean;
  const int maxt = t9ws ? 16 : SK8_RS((int)nwg);
  p.minch = maxt;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * ncl * cl, HKV); cfg.blockDim = dim3(128 * nwg + (t9ws ? 32 * T9_PW : 0) + ((U4XW_ON(2, true) && nwg == 2 && lean) ? 64 : 0)); cfg.dynamicSmemBytes = Sk8Cfg::smemw(maxt, nwg) + (ncl == 1 ? 72 * 136 * ((VS3_DP && nwg > 1) || (VS4_DP && nwg == 2) ? nwg : 1) : 0) + ((t9ws && T9_PW >= 8) ? 4096 : 0);
  cfg.numAttrs = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
#if N1_B
  if (nwg == 4) { if (lean) cudaLaunchKernelEx(&cfg, sk8_kernel<4, true>, p); else cudaLaunchKernelEx(&cfg, sk8_kernel<4>, p); }
#endif
#if N1_A
  if (nwg == 2) { if (lean) cudaLaunchKernelEx(&cfg, sk8_kernel<2, true>, p); else cudaLaunchKernelEx(&cfg, sk8_kernel<2>, p); }
#endif
#if N1_D
  if (nwg != 2 && nwg != 4) cudaLaunchKernelEx(&cfg, sk8_kernel<1>, p);
#endif
}
#endif



#define SK8B_VALU 1
DEV uint32_t e4h_b13(uint32_t x) { return ((x & 0x7F007F00u) >> 1) | (x & 0x80008000u); }
DEV uint32_t e4h_b02(uint32_t x) { return e4h_b13(x << 8); }
#define SK8B_PRE 0
#define SK8B_H 1
#define SK8B_D 3
#define SK8B_NF 1
#define SK8B_NEWX 64
#define SK8B_EP2 1
#define SK8B_NTAFTER 1
#define SK8B_PUSH 1
#define SK8B_DP 0
#define SK8B_N72 1
#define SK8B_LEAN 1
#define SK8B_D0A 2
#define SK8B_EARLY 0
#define SK8B_D0 4
#define SK8B_BULK 0
#define SK8B_SEPM 1
#define SK8B_TSTAMP 0
#define SK8B_LATE 0
#define SK8B_W0 16
#define SK8B_W1 16
#define SK8B_PDL 1
#define I5_FDBG 0
#define I5_HALFB ((4 * 2 * Sk8bCfg::TB + Sk8bCfg::EXTRA + 1023) / 1024 * 1024)
struct Sk8bCfg {
  static constexpr int NT = 256;
  static constexpr int TB = 64 * 128;
  static constexpr int Q = 0;
  static constexpr int NEW = Q + 8192;
  static constexpr int VT = NEW + 2 * TB;
  static constexpr int GATE = VT + 2 * TB;
  static constexpr int BAR = GATE + 2048;
  static constexpr int EXTRA = BAR + 128;
  static int smem(int maxt) { return maxt * 2 * TB + EXTRA; }
};

template <bool LEAN = false>
__global__ void __launch_bounds__((LEAN && I5_FUSE) ? 512 : 256, (LEAN && I5_FUSE) ? 1 : 2) sk8b_kernel(Params p) {
  using C = Sk8bCfg;
  constexpr int NT = C::NT, L = 8;
  constexpr bool FUSE = LEAN && I5_FUSE;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const int half = FUSE ? (int)(threadIdx.x >> 8) : 0;
  uint8_t* smem = smem_raw + (FUSE ? half * I5_HALFB : 0);
  const int tid = FUSE ? (int)(threadIdx.x & 255) : (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int bwg = 1 + 2 * half;
  const int h_w = warp >> 2, mt = warp & 3;
  const int CL = LEAN ? 1 : (int)cl_size(), rk = LEAN ? 0 : (int)cl_rank(), NCL = p.flat;
  int cid, b, ci;
  if (LEAN) { cid = FUSE ? 2 * (int)blockIdx.x + half : (int)blockIdx.x; b = 0; ci = cid; while (ci >= NCL) { ci -= NCL; ++b; } }
  else { cid = blockIdx.x / CL; b = cid / NCL; ci = cid % NCL; }
  const int grp = blockIdx.y, G2 = gridDim.y;
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  const int maxt = 4;
  const int RPR = 128 / CL;
  uint8_t* stage = smem;
  uint8_t* ex = smem + maxt * 2 * C::TB;
  uint8_t* qs = ex + C::Q;
  uint8_t* nt_s = ex + C::NEW;
  uint8_t* vt = ex + C::VT;
  __nv_bfloat16* gsm = (__nv_bfloat16*)(ex + C::GATE);
  float* part = (float*)smem;
  const uint32_t bar0 = smem_u32(ex + C::BAR);
  CUSCOPE_INIT();
  CUSCOPE_BEGIN(1);
  STAMP(0);
  if (tid == 0) {
    for (int i = 0; i < maxt; ++i) mb_init(bar0 + 8 * i, NT);
    for (int i = 0; i < 4; ++i) mb_init(bar0 + 32 + 8 * i, NT);     // "empty": slot i consumed by every thread
    if (SK8B_PUSH) mb_init(bar0 + 64, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (SK8B_PUSH) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar0 + 64), "r"(SK8B_BULK ? 128 * 144 : 128 * 136) : "memory");
  }
  const bool sepm = LEAN || (SK8B_SEPM && p.amode);
  if (SK8B_SEPM && (!SK8B_LATE || SK8BM_POLL == 2) && sepm) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // sk8bm may get resident early (f4: SK8BM_POLL=2 measured +3.1 us: pollers beside the stream)
  if (!sepm) for (int i = tid; i < RPR * 8; i += NT) {
    const int rr = i >> 3, c = i & 7, R = rk * RPR + rr, RR = R & 63, j = RR >> 3, qh = grp * 16 + (R >> 6) * 8 + (RR & 7);
    cp16(smem_u32((uint8_t*)gsm + rr * 128 + c * 16), (const uint8_t*)(p.qkv + (size_t)(b * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64) + c * 16, true);
  }
  cp_commit();
  const bool is_last_e = (ci == NCL - 1) && (rk == CL - 1);
  const int nrows = 128 + (is_last_e ? 32 : 0);
  constexpr int XK = 160 * 8 / NT;
  uint4 xra[XK];
  #pragma unroll
  for (int kx = 0; kx < XK; ++kx) {
    const int r = (tid + kx * NT) >> 3, c8 = tid & 7;
    xra[kx] = make_uint4(0, 0, 0, 0);
    if (r < nrows) {
      int j, col;
      if (r < 128) { j = r >> 4; col = (grp * 16 + (r & 15)) * 64; }
      else { int rr = r - 128; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (grp * 2 + (rr & 1)) * 64; }
      xra[kx] = __ldg((const uint4*)(p.qkv + (size_t)(b * L + j) * qkvW + col + 8 * c8));
    }
  }
  asm volatile("" ::: "memory");                   // qkv row loads go out before the KV gathers
  const int seq = __ldg(p.seq_lens + b);
  const int* ptab = p.page_table + (size_t)b * p.pts;
  const int tkA = tid >> 3, chT = tid & 7;
  const int capc = LEAN ? p.pts : p.pts * p.page, capv = capc + SK8B_NEWX;
  int cper = (capv + NCL - 1) / NCL, clo = min(capv, ci * cper), chi = min(capv, clo + cper);
  if (SK8B_SEPM && sepm) {
    const int T = (capv + TILE - 1) / TILE, H = (FUSE ? 2 * (int)gridDim.x : (int)gridDim.x) >> 1, n0 = min(NCL, max(0, H - b * NCL));
    const int W = n0 * SK8B_W0 + (NCL - n0) * SK8B_W1;
    auto bt = [&](int c) { return (T * (min(c, n0) * SK8B_W0 + max(0, c - n0) * SK8B_W1)) / W; };
    clo = min(capv, bt(ci) * TILE); chi = min(capv, bt(ci + 1) * TILE); cper = chi - clo;
  }
  const int TPC = LEAN ? chi - clo : (chi - clo + CL - 1) / CL;
  const int lo = min(capc, min(chi, clo + rk * TPC)), hic = min(capc, min(chi, lo + TPC)), ntc = hic - lo;
  int pe[8];
  int ent4 = 0;
  int entL = 0;
  if (LEAN) {
    const int kk = (lane >> 3) * TILE + 32 * ((lane >> 2) & 1) + 4 * warp + (lane & 3);
    entL = kk < ntc ? __ldg(ptab + lo + kk) : 0;
    if (I5_PF) { const int k4 = 4 * TILE + 32 * ((lane >> 2) & 1) + 4 * warp + (lane & 3); ent4 = (lane < 8 && k4 < ntc) ? __ldg(ptab + lo + k4) : 0; }
  } else {
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int kk = (e >> 1) * TILE + tkA + (e & 1) * 32;
    pe[e] = kk < ntc ? __ldg(ptab + (p.page == 1 ? lo + kk : (lo + kk) / p.page)) : 0;
  }
  }
  const int n = seq, start = 0;
  const int hi = min(hic, n), ntok = max(0, hi - lo), ntl = (ntok + TILE - 1) / TILE;
  const bool is_last = (ci == NCL - 1) && (rk == CL - 1);
  auto pte = [&](int tl, int c) -> int {
    const int kk = tl * TILE + tkA + c * 32;
    if (tl >= ntl || kk >= ntok) return 0;
    const int pos = start + lo + kk;
    return __ldg(ptab + (p.page == 1 ? pos : pos / p.page));
  };
  auto pteL = [&](int tl) -> int {
    const int kk = tl * TILE + 32 * ((lane >> 2) & 1) + 4 * warp + (lane & 3);
    return (lane < 8 && tl < ntl && kk < ntok) ? __ldg(ptab + lo + kk) : 0;
  };
  const uint32_t soffA = swz(tkA, chT), soffB = swz(tkA + 32, chT), stage_u = smem_u32(stage);
  auto issue = [&](int tl, int e0, int e1) {
    const uint8_t* kbase = p.kc + grp * 128;
    const uint8_t* vbase = p.vc + grp * 128;
    const uint32_t base = stage_u + (tl & 3) * 2 * C::TB;
    const int kk0 = tl * TILE + tkA;
    const bool v0 = kk0 < ntok, v1 = kk0 + 32 < ntok;
    int r0 = e0, r1 = e1;
    if (!LEAN && p.page != 1) { r0 = r0 * p.page + (start + lo + kk0) % p.page; r1 = r1 * p.page + (start + lo + kk0 + 32) % p.page; }
    const uint8_t* k0 = kbase + (size_t)(v0 ? r0 : 0) * rowB + chT * 16;
    const uint8_t* k1 = kbase + (size_t)(v1 ? r1 : 0) * rowB + chT * 16;
    cp16(base + soffA, k0, v0);
    cp16(base + C::TB + soffA, k0 + (vbase - kbase), v0);
    cp16(base + soffB, k1, v1);
    cp16(base + C::TB + soffB, k1 + (vbase - kbase), v1);
    cp_mb_arrive(bar0 + 8 * (tl & 3));
  };
  auto eL = [&](int tl, int c) { return __shfl_sync(0xffffffff, entL, 8 * tl + 4 * c + (lane >> 3)); };
  if (!SK8B_PRE) {
    #pragma unroll
    for (int tl = 0; tl < SK8B_D0A; ++tl) if (tl < ntl) { if (LEAN) issue(tl, eL(tl, 0), eL(tl, 1)); else issue(tl, pe[2 * tl], pe[2 * tl + 1]); }
  }
  STAMP(2);
  CUSCOPE_END(1);
  CUSCOPE_BEGIN(2);
  #pragma unroll
  for (int kx = 0; kx < XK; ++kx) {
    const int r = (tid + kx * NT) >> 3, c8 = tid & 7;
    const uint4 xr = xra[kx];
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
    #pragma unroll
    for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    if (r < nrows) {
      int j, kind, hl;
      if (r < 128) { j = r >> 4; kind = 0; hl = r & 15; } else { int rr = r - 128; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hl = rr & 1; }
      if (kind < 2) {
        float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= rs;
        if (p.inv_freq) {
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            float ang = __fmul_rn((float)(seq + j), p.inv_freq[4 * c8 + q]);
            double ad = (double)ang;
            double kq = rint(ad * 0.15915494309189535);
            float ra = (float)fma(-kq, 6.283185307179586, ad);
            float sn, cs; __sincosf(ra, &sn, &cs);
            float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
            x[2 * q] = y0; x[2 * q + 1] = y1;
          }
        }
      }
      if (kind == 0) {
        *(uint2*)(qs + ((hl >> 3) * 64 + j * 8 + (hl & 7)) * 64 + 8 * c8) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
      } else {
        float sc = 1.f / (kind == 1 ? kscale : vscale);
        uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
        uint8_t* dst = nt_s + (kind == 2 ? C::TB : 0);
        const int byte = hl * 64 + 8 * c8;
        *(uint2*)(dst + swz(j, byte >> 4) + (byte & 15)) = v;
        const int64_t crow = __ldg(p.cache_loc + b * L + j);
        *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + hl) * 64 + 8 * c8) = v;
      }
    }
  }
  if (is_last) for (int i = tid; i < 2 * 56 * 32; i += NT) {
    int kv = i / (56 * 32), rem = i % (56 * 32);
    *(uint32_t*)(nt_s + kv * C::TB + (8 + rem / 32) * 128 + (rem % 32) * 4) = 0u;
  }
  if (LEAN && SK8B_H && SK8B_N72 && tid < 64) { const int r = tid >> 2, w = tid & 3; *(uint32_t*)(ex + C::GATE + r * 128 + (r & 7) * 16 + w * 4) = 0x3c003c00u; }
  if (FUSE) asm volatile("bar.sync %0, 256;\n" :: "r"(5 + half) : "memory"); else __syncthreads();
  STAMP(3);
  CUSCOPE_END(2);
  CUSCOPE_BEGIN(3);
  uint32_t qa[2][4];
  {
    const uint8_t* qh = qs + (h_w * 64 + mt * 16) * 64;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      qa[c][0] = *(const uint32_t*)(qh + g * 64 + 32 * c + 4 * t);
      qa[c][1] = *(const uint32_t*)(qh + (g + 8) * 64 + 32 * c + 4 * t);
      qa[c][2] = *(const uint32_t*)(qh + g * 64 + 32 * c + 16 + 4 * t);
      qa[c][3] = *(const uint32_t*)(qh + (g + 8) * 64 + 32 * c + 16 + 4 * t);
    }
  }
  {
    #pragma unroll
    for (int tl = SK8B_PRE ? 0 : SK8B_D0A; tl < SK8B_D0; ++tl) if (tl < ntl) { if (LEAN) issue(tl, eL(tl, 0), eL(tl, 1)); else issue(tl, pe[2 * tl], pe[2 * tl + 1]); }
  }
  const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
  constexpr bool N72 = LEAN && SK8B_H && SK8B_N72;
  float o[9][4];
  #pragma unroll
  for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  uint32_t vsrc0, vdst00;
  {
    const int item = tid & 127, tok = item >> 2, c4 = item & 3;
    vsrc0 = swz(tok, h_w * 4 + c4);
    vdst00 = h_w * 8192 + tok * 128 + (((2 * c4) ^ (tok & 7)) << 4);
  }
  const uint32_t dlo_k = ((smem_u32(smem) + h_w * 64) & 0x3FFFF) >> 4 | 0x10000u;
  const uint32_t dlo_v = N72 ? (((smem_u32(vt) + h_w * 8192) & 0x3FFFF) >> 4 | ((uint32_t)((C::GATE - C::VT - h_w * 8192) >> 4) << 16))
                             : (((smem_u32(vt) + h_w * 8192) & 0x3FFFF) >> 4 | 0x10000u);
  const uint32_t sl2h = h2bc(sl2);
  uint32_t nm0 = 0x7b537b53u, nm1 = 0x7b537b53u;
  auto compute = [&](const uint8_t* sk, const uint8_t* sv, int ntk, bool full, int pos0, bool newtile, uint32_t rel = 0u) {
    uint32_t sh[8][2];
    const uint32_t dk = dlo_k + ((uint32_t)(sk - smem) >> 4);
    wg_fence();
    wg_m64n64k32_e4m3_h(sh, qa[0], dmk(dk), 0);
    wg_m64n64k32_e4m3_h(sh, qa[1], dmk(dk + 2), 1);
    wg_commit();
    #pragma unroll
    for (int kq = 0; kq < 2; ++kq) {
      const uint4 x = *(const uint4*)(sv + vsrc0 + kq * 4096);
      uint4 y0, y1;
      y0.x = e4h_b02(x.x); y0.y = e4h_b13(x.x); y0.z = e4h_b02(x.y); y0.w = e4h_b13(x.y);
      y1.x = e4h_b02(x.z); y1.y = e4h_b13(x.z); y1.z = e4h_b02(x.w); y1.w = e4h_b13(x.w);
      *(uint4*)(vt + vdst00 + kq * 4096) = y0;
      *(uint4*)(vt + (vdst00 ^ 16u) + kq * 4096) = y1;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if (I5_FDBG & 1) { int bt_; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(bt_)); asm volatile("bar.sync %0, 128;\n" :: "r"((bt_ >> 7) + 1) : "memory"); }   // = bwg + h_w, no live register
    else asm volatile("bar.sync %0, 128;\n" :: "r"(bwg + h_w) : "memory");
    wg_wait0();
    if (SK8B_EARLY && rel) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(rel) : "memory");   // K read, V converted: slot free
    if (!full) {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = nn * 8 + 2 * t;
          const int jr = e ? jr1 : jr0;
          const bool ok0 = newtile ? (r < L && r <= jr) : (r < ntk);
          const bool ok1 = newtile ? (r + 1 < L && r + 1 <= jr) : (r + 1 < ntk);
          sh[nn][e] = (ok0 ? (sh[nn][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][e] & 0xffff0000u) : 0xfc000000u);
        }
      }
    }
    {
      uint32_t x0 = sh[0][0], x1 = sh[0][1];
      #pragma unroll
      for (int nn = 1; nn < 8; ++nn) { x0 = hmax2u(x0, sh[nn][0]); x1 = hmax2u(x1, sh[nn][1]); }
      if (I5_PP == 2) asm volatile("bar.sync %0, 256;\n" :: "r"(3 + h_w) : "memory");
      const uint32_t ym = hmax2u(hfma2u(x0, sl2h, nm0), hfma2u(x1, sl2h, nm1));
      const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
      if (__any_sync(0xffffffff, !(hmf <= 8.f))) {
        float mx0 = fmaxf(__low2float(*(__half2*)&x0), __high2float(*(__half2*)&x0));
        float mx1 = fmaxf(__low2float(*(__half2*)&x1), __high2float(*(__half2*)&x1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        mx0 *= sl2; mx1 *= sl2;
        const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
        const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
        m0 = mn0; m1 = mn1; l0 *= c0; l1 *= c1;
        nm0 = h2bc(-mn0); nm1 = h2bc(-mn1);
        #pragma unroll
        for (int i = 0; i < (N72 ? 9 : 8); ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
      }
      if (I5_PP == 1) asm volatile("bar.sync %0, 256;\n" :: "r"(3 + h_w) : "memory");
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) { sh[nn][0] = ex2h2(hfma2u(sh[nn][0], sl2h, nm0)); sh[nn][1] = ex2h2(hfma2u(sh[nn][1], sl2h, nm1)); }
      if (I5_PP) asm volatile("bar.arrive %0, 256;\n" :: "r"(4 - h_w) : "memory");   // the other head's turn
      if (!N72) {
        uint32_t hq[8];
        #pragma unroll
        for (int nn = 0; nn < 4; ++nn) { hq[nn] = hadd2u(sh[nn][0], sh[nn + 4][0]); hq[nn + 4] = hadd2u(sh[nn][1], sh[nn + 4][1]); }
        l0 += h2sum(hadd2u(hadd2u(hq[0], hq[1]), hadd2u(hq[2], hq[3]))); l1 += h2sum(hadd2u(hadd2u(hq[4], hq[5]), hadd2u(hq[6], hq[7])));
      }
    }
    wg_fence();
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t pa[4] = {sh[2 * kk][0], sh[2 * kk][1], sh[2 * kk + 1][0], sh[2 * kk + 1][1]};
      if (N72) wg_m64n72k16_tb(o, pa, dmk(dlo_v + kk * 128u - kk * (128u << 16)));
      else wg_m64n64k16_tb(*(float (*)[8][4])o, pa, dmk(dlo_v + kk * 128), 1);
    }
    wg_commit();
    if (!I5_OV) wg_wait0();
  };
  if (I5_PP && h_w == 1) asm volatile("bar.arrive 3, 256;\n" ::: "memory");   // head 0 takes the first turn
  if (!SK8B_NTAFTER && is_last) compute(nt_s, nt_s + C::TB, 8, false, seq, true);
  int pn0 = 0, pn1 = 0;
  for (int tl = 0; tl < ntl; ++tl) {
    int n0 = 0, n1 = 0;
    if (tl + SK8B_D + 1 >= 4) { if (LEAN) n0 = (I5_PF && tl == 0) ? ent4 : pteL(tl + SK8B_D + 1); else { n0 = pte(tl + SK8B_D + 1, 0); n1 = pte(tl + SK8B_D + 1, 1); } }
    CUSCOPE_MARK(8, tl);
    if (SK8B_SEPM && SK8B_LATE == 2 && sepm && tl == ntl - 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // b1i: ~1 tile before the end
    mb_waitp(bar0 + 8 * (tl & 3), (tl >> 2) & 1);
    CUSCOPE_MARK(9, tl);
    const uint8_t* sk = stage + (tl & 3) * 2 * C::TB;
    const int ntk = min(TILE, ntok - tl * TILE);
    const int pos0 = start + lo + tl * TILE;
    const bool full = (LEAN && I5_MICRO) ? ntk == TILE : ntk == TILE && (!p.window || pos0 >= seq + (L - 1) - p.window + 1);
    compute(sk, sk + C::TB, ntk, full, pos0, false);
    CUSCOPE_MARK(10, tl);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar0 + 32 + 8 * (tl & 3)) : "memory");
    const int nx = tl + SK8B_D;
    if (nx < ntl && nx >= SK8B_D0) {
      int e0 = pn0, e1 = pn1;
      if (SK8B_D0 < 4 && nx < 4) {
        if (LEAN) { e0 = eL(nx, 0); e1 = eL(nx, 1); }
        else {
        e0 = nx == 1 ? pe[2] : nx == 2 ? pe[4] : pe[6];
        e1 = nx == 1 ? pe[3] : nx == 2 ? pe[5] : pe[7];
        }
      } else {
        mb_waitp(bar0 + 32 + 8 * (nx & 3), ((nx - 4) >> 2) & 1);
        if (LEAN) { e0 = __shfl_sync(0xffffffff, pn0, lane >> 3); e1 = __shfl_sync(0xffffffff, pn0, 4 + (lane >> 3)); }
      }
      issue(nx, e0, e1);
    }
    pn0 = n0; pn1 = n1;
  }
  if (SK8B_NTAFTER && is_last) compute(nt_s, nt_s + C::TB, 8, false, seq, true);
  if (I5_OV) wg_wait0();
  if (I5_PP && h_w == 0) asm volatile("bar.sync 3, 256;\n" ::: "memory");     // consume head 1's last hand-off
  const bool dpub = SK8B_SEPM && SK8B_DP && sepm;
  if (FUSE) asm volatile("bar.sync %0, 256;\n" :: "r"(5 + half) : "memory");   // this half's warps done with its ring
  else if (!dpub && !(SK8B_SEPM && I5_EPI == 2 && sepm)) __syncthreads();
  STAMP(4);
  CUSCOPE_END(3);
  CUSCOPE_BEGIN(4);
  if (N72) { l0 = o[8][0]; l1 = o[8][2]; }
  else {
  l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
  l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
  }
  if (sepm && !dpub) {
    int tx_, bx_, by_;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tx_)); asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(bx_)); asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(by_));
    const int hf_ = FUSE ? (tx_ >> 8) : 0, tl_ = tx_ & 255, ln_ = tl_ & 31, wp_ = tl_ >> 5;
    uint8_t* stg = smem_raw + (FUSE ? hf_ * I5_HALFB : 0);
    const int R0 = (wp_ >> 2) * 64 + (wp_ & 3) * 16 + (ln_ >> 2), t = ln_ & 3, tid = tl_;
    const int cid_ = FUSE ? 2 * bx_ + hf_ : bx_, b = cid_ / NCL, ci = cid_ - b * NCL, grp = by_;
    float il0, il1;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(il0) : "f"(l0)); asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(il1) : "f"(l1));
    if (!(l0 > 0.f)) il0 = 0.f;
    if (!(l1 > 0.f)) il1 = 0.f;
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
      *(uint32_t*)(stg + R0 * 144 + (4 * nn + t) * 4) = h2pack(o[nn][0] * il0, o[nn][1] * il0);
      *(uint32_t*)(stg + (R0 + 8) * 144 + (4 * nn + t) * 4) = h2pack(o[nn][2] * il1, o[nn][3] * il1);
    }
    if (t == 0) { *(float2*)(stg + 18432 + R0 * 8) = make_float2(m0, l0); *(float2*)(stg + 18432 + (R0 + 8) * 8) = make_float2(m1, l1); }
    cp_wait<0>();
    __syncthreads();
    uint8_t* dst = (uint8_t*)p.ws + ((size_t)(b * G2 + grp) * NCL + (I5_TL ? 0 : ci)) * 17408;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = tid + k * NT, R = i >> 3, pc = i & 7;
      *(uint4*)(dst + (I5_TL ? ((size_t)R * NCL + ci) * 128 : (size_t)R * 128) + pc * 16) = *(const uint4*)(stg + R * 144 + pc * 16);
    }
    if (tid < 128) *(float2*)(dst + (I5_TL ? (size_t)NCL * 16384 + ((size_t)tid * NCL + ci) * 8 : 16384 + tid * 8)) = *(const float2*)(stg + 18432 + tid * 8);
    if (SK8B_LATE) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    STAMP(7);
    CUSCOPE_END(4);
    CUSCOPE_FINISH();
    return;
  }
  if (dpub) {
    uint8_t* dst = (uint8_t*)p.ws + ((size_t)(b * G2 + grp) * NCL + ci) * 17408;
    const int R0 = h_w * 64 + mt * 16 + g;
    const float il0 = l0 > 0.f ? __frcp_rn(l0) : 0.f, il1 = l1 > 0.f ? __frcp_rn(l1) : 0.f;
    const bool odd = t & 1;
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
      uint32_t w0, w1; int d;
      if (SK8B_H && SK8B_VALU) {
        const float s0 = odd ? o[nn][0] : o[nn][1], s1 = odd ? o[nn][2] : o[nn][3];
        const float r0 = __shfl_xor_sync(0xffffffff, s0, 1), r1 = __shfl_xor_sync(0xffffffff, s1, 1);
        d = 8 * nn + 4 * (t >> 1) + (odd ? 2 : 0);
        w0 = odd ? h2pack(r0 * il0, o[nn][1] * il0) : h2pack(o[nn][0] * il0, r0 * il0);
        w1 = odd ? h2pack(r1 * il1, o[nn][3] * il1) : h2pack(o[nn][2] * il1, r1 * il1);
      } else {
        d = 8 * nn + 2 * t;
        w0 = h2pack(o[nn][0] * il0, o[nn][1] * il0); w1 = h2pack(o[nn][2] * il1, o[nn][3] * il1);
      }
      *(uint32_t*)(dst + R0 * 128 + d * 2) = w0;
      *(uint32_t*)(dst + (R0 + 8) * 128 + d * 2) = w1;
    }
    if (t == 0) { *(float2*)(dst + 16384 + R0 * 8) = make_float2(m0, l0); *(float2*)(dst + 16384 + (R0 + 8) * 8) = make_float2(m1, l1); }
    if (SK8B_LATE) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    CUSCOPE_END(4);
    CUSCOPE_FINISH();
    return;
  }
  {
    float* rb = part + (h_w * 64 + mt * 16) * 66;
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int d = SK8B_H && SK8B_VALU ? 8 * nn + 4 * (t >> 1) + 2 * e + (t & 1) : 8 * nn + 2 * t + e;
        rb[g * 66 + d] = o[nn][e];
        rb[(g + 8) * 66 + d] = o[nn][2 + e];
      }
    }
    if (t == 0) { rb[g * 66 + 64] = m0; rb[g * 66 + 65] = l0; rb[(g + 8) * 66 + 64] = m1; rb[(g + 8) * 66 + 65] = l1; }
  }
  cp_wait<0>();
  __syncthreads();
  if (sepm) {
    uint8_t* dst = (uint8_t*)p.ws + ((size_t)(b * G2 + grp) * NCL + ci) * 17408;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = tid + k * NT, R = i >> 3, pc = i & 7;
      const float* src = part + R * 66;
      const float l = src[65], il = l > 0.f ? __frcp_rn(l) : 0.f;
      const float2 v0 = *(const float2*)(src + 8 * pc), v1 = *(const float2*)(src + 8 * pc + 2);
      const float2 v2 = *(const float2*)(src + 8 * pc + 4), v3 = *(const float2*)(src + 8 * pc + 6);
      *(uint4*)(dst + R * 128 + pc * 16) = make_uint4(h2pack(v0.x * il, v0.y * il), h2pack(v1.x * il, v1.y * il),
                                                       h2pack(v2.x * il, v2.y * il), h2pack(v3.x * il, v3.y * il));
    }
    if (tid < 128) *(float2*)(dst + 16384 + tid * 8) = *(const float2*)(part + tid * 66 + 64);
    if (SK8B_TSTAMP && tid == 0) {
      long long* tsa = (long long*)((uint8_t*)p.ws + (size_t)p.B * G2 * NCL * 17408);
      tsa[blockIdx.y * gridDim.x + blockIdx.x] = gtime();
      unsigned smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_));
      tsa[4096 + blockIdx.y * gridDim.x + blockIdx.x] = ((long long)ntl << 32) | smid_;
    }
    if (SK8B_LATE) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    STAMP(7);
    CUSCOPE_END(4);
    CUSCOPE_FINISH();
    return;
  }
  STAMP(5);
  CUSCOPE_END(4);
  CUSCOPE_BEGIN(5);
  cl_sync();
  STAMP(6);
  CUSCOPE_END(5);
  CUSCOPE_BEGIN(6);
  auto final_row = [&](int rr, int R, float a0, float a1, float Ls) {
    const int RR = R & 63, j = RR >> 3, qh = grp * 16 + (R >> 6) * 8 + (RR & 7);
    float inv = (SK8B_H && SK8B_VALU ? 256.f : 1.f) * vscale / Ls;
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
    float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    __nv_bfloat162 gv = *(const __nv_bfloat162*)(gsm + rr * 64 + 2 * lane);
    float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
    *(__nv_bfloat162*)(p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
  };
  __shared__ int s_last;
  float* wsb = p.ws + (size_t)((b * G2 + grp) * NCL) * 128 * 66;
  const bool ep2 = SK8B_EP2 && NCL > 1 && RPR <= 8;
  uint8_t* wsh = (uint8_t*)p.ws + (size_t)((b * G2 + grp) * NCL) * 17408;
  float kM = -1e30f, kL = 0.f, ka0 = 0.f, ka1 = 0.f;
  uint8_t* recv = ex + C::NEW;
  {
    const uint32_t rbar = bar0 + 64, recv_u = smem_u32(recv);
    for (int i = tid; i < 128 * 9; i += NT) {
      const int R = i / 9, pc = i - R * 9, owner = R / RPR, slot = rk * RPR + (R - owner * RPR);
      const float* src = part + R * 66;
      const uint32_t dst = mapa(recv_u + slot * 144 + pc * 16, owner), rmb = mapa(rbar, owner);
      if (pc < 8) {
        const float l = src[65], il = l > 0.f ? 1.f / l : 0.f;
        const float2 v0 = *(const float2*)(src + 8 * pc), v1 = *(const float2*)(src + 8 * pc + 2);
        const float2 v2 = *(const float2*)(src + 8 * pc + 4), v3 = *(const float2*)(src + 8 * pc + 6);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                     :: "r"(dst), "r"(h2pack(v0.x * il, v0.y * il)), "r"(h2pack(v1.x * il, v1.y * il)),
                        "r"(h2pack(v2.x * il, v2.y * il)), "r"(h2pack(v3.x * il, v3.y * il)), "r"(rmb) : "memory");
      } else {
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(dst), "f"(src[64]), "f"(src[65]), "r"(rmb) : "memory");
      }
    }
    CUSCOPE_MARK(14, 0);
    mb_waitp(rbar, 0);
    CUSCOPE_MARK(15, 0);
  }
  for (int rr = warp; rr < RPR; rr += 8) {
    const int R = rk * RPR + rr;
    const float2 ml = lane < CL ? *(const float2*)(recv + (lane * RPR + rr) * 144 + 128) : make_float2(-1e30f, 0.f);
    float M = ml.x;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
    const float pw = (lane < CL && ml.y > 0.f) ? ex2(ml.x - M) * ml.y : 0.f;
    float Ls = pw;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) Ls += __shfl_xor_sync(0xffffffff, Ls, o2);
    float a0 = 0.f, a1 = 0.f;
    #pragma unroll 4
    for (int q = 0; q < CL; ++q) {
      const float wq = __shfl_sync(0xffffffff, pw, q);
      const float2 f = __half22float2(*(const __half2*)(recv + (q * RPR + rr) * 144 + lane * 4));
      a0 += wq * f.x; a1 += wq * f.y;
    }
    CUSCOPE_MARK(16, 0);
    if (NCL == 1) { final_row(rr, R, a0, a1, Ls); }
    else if (ep2) {
      kM = M; kL = Ls; ka0 = a0; ka1 = a1;
      if (ci != 0) {
        uint8_t* dst = wsh + (size_t)ci * 17408;
        const float il = Ls > 0.f ? 1.f / Ls : 0.f;
        *(uint32_t*)(dst + R * 128 + lane * 4) = h2pack(a0 * il, a1 * il);
        if (lane == 0) *(float2*)(dst + 16384 + R * 8) = make_float2(M, Ls);
      }
    } else {
      float* dst = wsb + ((size_t)ci * 128 + R) * 66;
      *(float2*)(dst + 2 * lane) = make_float2(a0, a1);
      if (lane == 0) *(float2*)(dst + 64) = make_float2(M, Ls);
    }
  }
  if (ep2) {
    int* cntr = p.cnt + 50176 + (b * G2 + grp) * 16 + rk;
    CUSCOPE_MARK(11, 0);
    if (!SK8B_PUSH) cl_arrive_relaxed();
    if (ci != 0) {
      __syncthreads();
      if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cntr) : "memory");
    } else {
      if (tid == 0) {
        int c;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(cntr) : "memory"); } while (c < NCL - 1);
      }
      __syncthreads();
      CUSCOPE_MARK(12, 1);
      if (warp < RPR) {
        const int R = rk * RPR + warp;
        uint8_t* stg = ex + C::NEW + warp * 4096;
        const uint32_t sb = smem_u32(stg);
        #pragma unroll 1
        for (int q = 1 + (lane >> 3); q < NCL; q += 4)
          cp16(sb + q * 128 + (lane & 7) * 16, wsh + (size_t)q * 17408 + R * 128 + (lane & 7) * 16, true);
        cp_commit();
        const float2 mlq = lane == 0 ? make_float2(kM, kL) :
                           lane < NCL ? __ldcg((const float2*)(wsh + (size_t)lane * 17408 + 16384 + R * 8)) : make_float2(-1e30f, 0.f);
        float Mq = mlq.x;
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) Mq = fmaxf(Mq, __shfl_xor_sync(0xffffffff, Mq, o2));
        const float wq = mlq.y > 0.f ? ex2(mlq.x - Mq) * mlq.y : 0.f;
        float Lq = wq;
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) Lq += __shfl_xor_sync(0xffffffff, Lq, o2);
        const float w0 = ex2(kM - Mq);
        float a0 = ka0 * w0, a1 = ka1 * w0;
        cp_wait<0>();
        __syncwarp();
        #pragma unroll 1
        for (int q = 1; q < NCL; ++q) {
          const float wqq = __shfl_sync(0xffffffff, wq, q);
          const float2 f = __half22float2(*(const __half2*)(stg + q * 128 + lane * 4));
          a0 += wqq * f.x; a1 += wqq * f.y;
        }
        CUSCOPE_MARK(13, 0);
        final_row(warp, R, a0, a1, Lq);
      }
      if (tid == 0) *cntr = 0;
    }
    STAMP(7);
    CUSCOPE_END(6);
    if (!SK8B_PUSH) cl_wait();
    CUSCOPE_FINISH();
    return;
  }
  if (NCL > 1) {
    CUSCOPE_MARK(11, 0);
    cl_arrive();
    if (!SK8B_NF) __threadfence();
    __syncthreads();
    if (tid == 0) {
      int old;
      asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(p.cnt + 50176 + (b * G2 + grp) * 16 + rk) : "memory");
      s_last = (old == NCL - 1);
    }
    __syncthreads();
    CUSCOPE_MARK(12, s_last);
    if (s_last) {
      if (!SK8B_NF) __threadfence();
      CUSCOPE_MARK(13, 0);
      for (int rr = warp; rr < RPR; rr += 8) {
        const int R = rk * RPR + rr;
        float2 ml = make_float2(-1e30f, 0.f);
        if (lane < NCL) ml = __ldcg((const float2*)(wsb + ((size_t)lane * 128 + R) * 66 + 64));
        float M = ml.x;
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
        float w = lane < NCL ? ex2(ml.x - M) : 0.f;
        float Ls = w * ml.y;
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) Ls += __shfl_xor_sync(0xffffffff, Ls, o2);
        float a0 = 0.f, a1 = 0.f;
        float2 ob[32];
        #pragma unroll
        for (int u = 0; u < 32; ++u) ob[u] = (u < NCL) ? __ldcg((const float2*)(wsb + ((size_t)u * 128 + R) * 66 + 2 * lane)) : make_float2(0.f, 0.f);
        #pragma unroll
        for (int u = 0; u < 32; ++u) { float wq = __shfl_sync(0xffffffff, w, u); a0 += wq * ob[u].x; a1 += wq * ob[u].y; }
        final_row(rr, R, a0, a1, Ls);
      }
      if (tid == 0) p.cnt[50176 + (b * G2 + grp) * 16 + rk] = 0;
    }
    STAMP(7);
    CUSCOPE_END(6);
    cl_wait();
    CUSCOPE_FINISH();
    return;
  }
  STAMP(7);
  cl_sync();
}

#if (N1_A || N1_D)
__global__ void __launch_bounds__(256) sk8bm_kernel(Params p) {
  const int L = p.L_, PSTR = 16 * L * 136, MLO = 16 * L * 128;
  extern __shared__ __align__(128) uint8_t ostg[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int l2wx = p.spn == 0x4c31 ? L2_WM : 0;
  const bool l2wo = (int)blockIdx.x < l2wx;
  const int R = l2wo ? 0 : (int)blockIdx.x - l2wx, bg = blockIdx.y, G2 = p.HKV / 2, b = bg / G2, grp = bg - b * G2;
  const int NP = p.flat, HQ = p.HQ, HKV = p.HKV, qkvW = (2 * HQ + 2 * HKV) * 64;
  const int hk = R / (8 * L), rem = R - hk * 8 * L, j = rem >> 3, qh = grp * 16 + hk * 8 + (rem & 7);
  __shared__ float wsm[2 * 288];
  __shared__ float red[8][64];
  __shared__ float rm[8], rl[8];
  long long* tsb = (long long*)((uint8_t*)p.ws + (size_t)p.B * G2 * NP * PSTR) + 1024 + (blockIdx.y * gridDim.x + blockIdx.x) * 8;
  if (SK8B_TSTAMP && tid == 0) tsb[0] = gtime();
  uint32_t gvb = 0u;
  if (warp == 0) gvb = __ldg((const unsigned int*)(p.qkv + (size_t)(b * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64) + lane);
  const float vscale = *p.v_scale;
  if (!l2wo) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (SK8B_TSTAMP && tid == 0) tsb[1] = gtime();
  const uint8_t* base = (const uint8_t*)p.ws + (size_t)bg * NP * PSTR;
  const uint32_t ob = smem_u32(ostg);
  const bool tl8 = I5_TL && L == 8;
  __shared__ __align__(8) uint64_t i5bar;
  const uint32_t i5b = smem_u32(&i5bar);
  if (tl8) {
    if (tid == 0) {
      mb_init(i5b, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(i5b), "r"(NP * 128) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   :: "r"(ob), "l"(base + (size_t)R * NP * 128), "r"(NP * 128), "r"(i5b) : "memory");
    }
  } else {
  #pragma unroll 1
  for (int i = tid; i < NP * 8; i += 256) cp16(ob + i * 16, base + (size_t)(i >> 3) * PSTR + R * 128 + (i & 7) * 16, true);
  }
  cp_commit();
  float mx = -1e30f;
  {
    const int q1 = tid + 256;
    const uint8_t* mlb = base + (size_t)NP * MLO + (size_t)R * NP * 8;
    const float2 mlA = tid < NP ? __ldcg((const float2*)(tl8 ? mlb + (size_t)tid * 8 : base + (size_t)tid * PSTR + MLO + R * 8)) : make_float2(-1e30f, 0.f);
    const float2 mlB = q1 < NP ? __ldcg((const float2*)(tl8 ? mlb + (size_t)q1 * 8 : base + (size_t)q1 * PSTR + MLO + R * 8)) : make_float2(-1e30f, 0.f);
    if (tid < NP) { wsm[tid] = mlA.x; wsm[288 + tid] = mlA.y; }
    if (q1 < NP) { wsm[q1] = mlB.x; wsm[288 + q1] = mlB.y; }
    mx = fmaxf(mlA.x, mlB.x);
  }
  #pragma unroll
  for (int o2 = 16; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o2));
  if (lane == 0) rm[warp] = mx;
  __syncthreads();
  if (SK8B_TSTAMP >= 2 && tid == 0) tsb[4] = gtime();
  float M = rm[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) M = fmaxf(M, rm[w]);
  float ls = 0.f;
  #pragma unroll 1
  for (int q = tid; q < NP; q += 256) {
    const float l = wsm[288 + q], w = l > 0.f ? ex2(wsm[q] - M) * l : 0.f;
    wsm[q] = w; ls += w;
  }
  #pragma unroll
  for (int o2 = 16; o2; o2 >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, o2);
  if (lane == 0) rl[warp] = ls;
  cp_wait<0>();
  if (tl8) mb_waitp(i5b, 0);
  __syncthreads();
  if (SK8B_TSTAMP >= 2 && tid == 0) tsb[5] = gtime();
  {
    const int sub = lane >> 3, d8 = lane & 7;
    float acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.f;
    #pragma unroll 3
    for (int q = warp * 4 + sub; q < NP; q += 32) {
      const float wq = wsm[q];
      const uint4 v = *(const uint4*)(ostg + q * 128 + d8 * 16);
      const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(*(const __half2*)&vv[k]);
        acc[2 * k] += wq * f.x; acc[2 * k + 1] += wq * f.y;
      }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) { acc[k] += __shfl_xor_sync(0xffffffff, acc[k], 8); acc[k] += __shfl_xor_sync(0xffffffff, acc[k], 16); }
    if (SK8B_TSTAMP >= 2 && tid == 0) tsb[6] = gtime();
    if (sub == 0) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int kp = (I5_EPI && L == 8) ? ((k & 4) | ((k & 1) << 1) | ((k >> 1) & 1)) : k;
        red[warp][8 * d8 + kp] = acc[k];
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    float s0 = 0.f, s1 = 0.f, Ls = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { s0 += red[w][2 * lane]; s1 += red[w][2 * lane + 1]; Ls += rl[w]; }
    const float inv = p.sm_scale * vscale / Ls;
    s0 *= inv; s1 *= inv;
    float ss = s0 * s0 + s1 * s1;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 gv = *(const __nv_bfloat162*)&gvb;
    const float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
    if (!l2wo) *(__nv_bfloat162*)(p.out + (size_t)(b * L + j) * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(s0 * rs * g0, s1 * rs * g1);
    if (SK8B_TSTAMP && tid == 0) tsb[3] = gtime();
  }
}
#endif


#define J4_DBG 0
#define BS1_TS 0   // bs1 lab: j4 stamps (KDEBUG builds only; see lab/attn/bs1/bs1_patch1.py)
#ifndef BS1_BK
#define BS1_BK 0   // bs1: j4 publishes its partial rows (and BS1_ML 2: its (m, l)) by TMA bulk stores from smem (see lab/attn/bs1/bs1_patch2.py)
#endif
#define BS1_G 1    // bs1 (BK): bulk ops per warp (1) or per head (2: one thread after a 128-thread barrier)
#define BS1_ML 2   // bs1 (BK): 0 (m, l) as m64 (relaxed stores, [R][NCL]); 2 (m, l) inside each warp block's bulk op
#if BS1_BK
static_assert(BS1_ML == 0 || BS1_ML == 2, "bs1 ML");
static_assert(BS1_G == 1 || BS1_G == 2, "bs1 G");
static_assert(BS1_BK == 1 || (BS1_BK == 2 && BS1_ML == 2), "bs1 BK 2: plain stores in the ML 2 layout");
#endif
#define BS1_LY 0   // bs1 (BK 2): 0 per-source blobs, 1 tiles [R >> 4][s] (see lab/attn/bs1/bs1_patch4.py)
#define BS1_W16 0  // bs1 (BK 2): rows as 16 B stores (in-row order 64 (D >> 1) + 16 t4 + 8 (D & 1))
#define BS1_M16 0  // bs1 (BK 2): (m, l) of rows g and g + 8 as one 16 B store
static_assert(BS1_BK == 2 || (!BS1_LY && !BS1_W16 && !BS1_M16), "bs1: LY / W16 / M16 are BK 2 options");
#if BS1_BK == 2
// warp block b (16 rows R = 16 b + i) of source s: its rows' tile and its (m, l) tile
#define BS1_ROWT(s_, b_) ((uint8_t*)p.ws + (BS1_LY ? ((size_t)(b_) * NCL + (s_)) * 2048 : (size_t)(s_) * BS1_BLOB + (b_) * BS1_WB))
#define BS1_MLT(s_, b_) ((uint8_t*)p.ws + (BS1_LY ? (size_t)8 * NCL * 2048 + ((size_t)(b_) * NCL + (s_)) * 128 : (size_t)(s_) * BS1_BLOB + (b_) * BS1_WB + 2048))
#define BS1_MLO(i_) (BS1_M16 ? ((i_) & 7) * 16 + ((i_) >> 3) * 8 : (i_) * 8)
#endif
#if BS1_BK
#define BS1_WB (BS1_ML == 2 ? 2176 : 2048)   // bytes per warp block (16 rows of 128 B (+ 16 (m, l)))
#define BS1_BLOB (8 * BS1_WB)                // bytes per source CTA
#endif
#define BS1_PAD 0   // bs1: m64's [R][NCL] layout with row stride NCL + PAD sources (pad words stay sentinel)
static_assert(!BS1_PAD || !BS1_BK, "bs1 PAD: the m64 layout only");
#define BS1_NS (NCL + BS1_PAD)
#define J4_NT (J4_NWG * 128 + 128)
#define J4_NPUB ((J4_NWG == 4 && !J4_CMB) ? 2 : 1)
#define J4_NPAR (J4_NWG / 2)
struct J4Cfg {
  static constexpr int TB = 64 * 128;
  static constexpr int RING = 0;
  static constexpr int NEW = RING + J4_MAXT * 2 * TB;
  static constexpr int NEWV = 1024;
  static constexpr int VT = NEW + 2048;
  static constexpr int Q = VT + 4 * P8_VTH;
  static constexpr int BAR = Q + 8192;
  static constexpr int HND = (BAR + (J4_MAXT + 8) * 8 + 127) & ~127;
  static constexpr int SMEM = HND + 2 * 5 * 128 * 16;
};
static_assert(J4Cfg::VT % 1024 == 0, "VT must be 1024-aligned");
static_assert(J4Cfg::SMEM <= 232448, "j4 smem");
#ifndef T4_SB
#define T4_SB -46
#endif
#ifndef T4_G2
#define T4_G2 0
#endif
#ifndef T4_GC
#define T4_GC 6
#endif
#ifndef T4_GTH
#define T4_GTH 2
#endif
DEV uint32_t t4_sch(uint32_t s, uint32_t sl2h, uint32_t ncq) {
  uint32_t y, r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(y) : "r"(s), "r"(sl2h), "r"(ncq));   // x + 7 + SB / 800 >= 0
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(y), "r"(0x48004800u), "r"(0x64006400u));   // 1024 + round(8 y)
  return r;
}
#if T4_G2
#define G2_TH8 T4_GTH
#define G2_NC8(mn) h2bc((float)T4_GC + 7.f + T4_SB / 800.f - (mn))
#define G2_EX8(x, nc) t4_sch((x), sl2h, (nc))
#define G2_PK8(w0, w1) __byte_perm((w0), (w1), 0x6420)
#else
#define G2_TH8 P8_TH
#define G2_NC8(mn) h2bc((float)P8_C - (mn))
#define G2_EX8(x, nc) ex2h2(hfma2u((x), sl2h, (nc)))
#define G2_PK8(w0, w1) pk8((w0), (w1))
#endif
DEV void j4_rel(uint32_t bar) {
  asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(bar) : "memory");
}
#ifndef D2_ME
#define D2_ME 0   // d2: verify-1 full as ONE kernel: j4 publishes row-major ([R][132] f16 rows, then [R][132] (m, l)); CTA R < 128 merges output row R (no sk8bm)
#endif
#ifndef D2_PF
#define D2_PF 0   // d2: L2 prefetch of the (m, l) lines a reader polls (bit 1) and its gate line (bit 2): at kernel start by consumer warp 0, or (bit 4) by producer warp 0 after its tile issue
#endif
#define D2_RP 0   // d2: re-poison after the CTA barrier (warp 0: after the output store) instead of right after the rows are verified
#define D2_DP 0   // d2: a reader warp stops polling (m, l) alone once <= D2_DP of its words are missing; it then loads every row and re-polls the missing rows + (m, l) together
#if D2_ME
// z2-style sentinel merge: rows plain stores, (m, l) strong relaxed stores; readers poll only (m, l), load the rows once, re-check
// the 0xffffffff sentinel (an f16 / f32 NaN, never a valid partial) and re-poison what they read (one reader per word). The
// workspace is sentinel-filled at its first allocation. No MEMBAR, atomic, counter or grid barrier; polls are bounded (NaN, not a hang).
DEV void d2_st8(void* a, uint32_t x, uint32_t y) { asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1, %2};\n" :: "l"(a), "r"(x), "r"(y) : "memory"); }
DEV void d2_st16(void* a, uint32_t x) { asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "l"(a), "r"(x) : "memory"); }
DEV uint2 d2_ld8(const void* a) { uint2 v; asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory"); return v; }
DEV uint4 d2_ld16(const void* a) { uint4 v; asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory"); return v; }
#ifdef OKC_KDEBUG
DEV long long d2_gtd(uint32_t v) {   // a globaltimer read that cannot issue before v is available
  long long t;
  asm volatile("{\n.reg .pred zp;\nsetp.eq.u32 zp, %1, 0x7f123457;\n@zp trap;\nmov.u64 %0, %%globaltimer;\n}\n" : "=l"(t) : "r"(v) : "memory");
  return t;
}
#endif
#define D2X(i, v) DBGX(if (p.dbg && lane == 0) p.dbg[(size_t)(160 + ci) * 16 + (i)] = d2_gtd((uint32_t)(v));)   // rows 160 + ci: per-warp (m, l) seen
#define D2Y(i, v) DBGX(if (p.dbg && lane == 0) p.dbg[(size_t)(300 + ci) * 16 + (i)] = d2_gtd((uint32_t)(v));)   // rows 300 + ci: per-warp data verified, 8 end
#endif

#define SD1_JI 0   // sd1: j4 entry issue: tile 0 from registers, tiles 1..D-1 from bd1's stash by a rolled loop (needs BD1_JD)
#ifndef SD1_SW
#define SD1_SW 0   // sd1: cl1's CL1_SW in j4: consumer block first in the source, producer block after it (producer code laid out after the front)
#endif
#ifndef BD1_JD
#define BD1_JD 0   // bd1: j4 bounded in-flight producer: tiles 0..D-1 issued at entry, tile t + D issued once tile t has landed (0: every tile at entry)
#endif
#ifndef BD1_JP
#define BD1_JP 0   // bd1 (JD): where the V^T loop issues tile t + D: 0 right after tile t's landing wait, 1 after V^T(t)'s fence + arrive
#endif
#if BD1_JD
static_assert(BD1_JD >= 2 && BD1_JD <= 8, "bd1 JD: in-flight bound in tiles");
#define BD1X(...) __VA_ARGS__
#else
#define BD1X(...)
#endif
#if N1_A
#if BS1_TS && defined(OKC_KDEBUG)
DEV long long bs1_gt(uint32_t v) {   // a globaltimer read that cannot issue before v is available
  long long t;
  asm volatile("{\n.reg .pred zp;\nsetp.eq.u32 zp, %1, 0x7f123457;\n@zp trap;\nmov.u64 %0, %%globaltimer;\n}\n" : "=l"(t) : "r"(v) : "memory");
  return t;
}
DEV long long bs1_gm() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
#define BS1S(row, slot, v) do { if (p.dbg) p.dbg[(size_t)(row) * 16 + (slot)] = bs1_gt((uint32_t)(v)); } while (0)
#define BS1M(row, slot) do { if (p.dbg) p.dbg[(size_t)(row) * 16 + (slot)] = bs1_gm(); } while (0)
DEV long long bs1_ct(uint32_t v) {   // a clock64 read that cannot issue before v is available
  long long t;
  asm volatile("{\n.reg .pred zp;\nsetp.eq.u32 zp, %1, 0x7f123457;\n@zp trap;\nmov.u64 %0, %%clock64;\n}\n" : "=l"(t) : "r"(v) : "memory");
  return t;
}
DEV long long bs1_cm() { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
#define BS1C(row, slot) do { if (p.dbg) p.dbg[(size_t)(row) * 16 + (slot)] = bs1_cm(); } while (0)
#define BS1T(row, slot, v) do { if (p.dbg) p.dbg[(size_t)(row) * 16 + (slot)] = bs1_ct((uint32_t)(v)); } while (0)
#define BS1X(...) __VA_ARGS__
#else
#define BS1X(...)
#endif
__global__ void __launch_bounds__(J4_NT, 1) j4_kernel(Params p) {
  using C = J4Cfg;
  constexpr int L = 8, MAXT = J4_MAXT;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ci = blockIdx.x, NCL = gridDim.x;
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const uint32_t bar0 = smem_u32(smem + C::BAR);
  DBGX(long long* dbg = p.dbg ? p.dbg + (size_t)blockIdx.x * 16 : nullptr;)
  DBGX(if (dbg && tid == 0) dbg[0] = gtime();)
  const int capc = p.pts, capv = capc + SK8B_NEWX;
  const int T = (capv + J4_SPL - 1) / J4_SPL;
  const int lo = min(capc, ((T * ci) / NCL) * J4_SPL), hic = min(capc, ((T * (ci + 1)) / NCL) * J4_SPL), ntc = hic - lo;
  const bool is_last = ci == NCL - 1;
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // sk8bm (120 KB smem) lands on SMs as they free up
  constexpr int NE = (MAXT + 1) / 2;
  int e[NE];
  uint4 xra[5];
  int64_t crow = 0;
  const int pw = warp - 4 * J4_NWG;
  BS1X(if (tid == 128 * J4_NWG) BS1C(600 + ci, 12);)
  if (pw >= 0) {
    #pragma unroll
    for (int u = 0; u < NE; ++u) {
      const int kk = (2 * u + (lane >> 4)) * TILE + 16 * pw + (lane & 15);
      e[u] = kk < ntc ? __ldg(p.page_table + lo + kk) : 0;
    }
  } else if (tid < 256) {
    const int nrows = 128 + (is_last ? 32 : 0);
    #pragma unroll
    for (int kx = 0; kx < 5; ++kx) {
      const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
      xra[kx] = make_uint4(0, 0, 0, 0);
      if (r < nrows) {
        int j, col;
        if (r < 128) { j = r >> 4; col = (r & 15) * 64; }
        else { int rr = r - 128; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (rr & 1) * 64; }
        xra[kx] = __ldg((const uint4*)(p.qkv + (size_t)j * qkvW + col + 8 * c8));
      }
    }
    if (is_last) crow = __ldg(p.cache_loc + (tid >> 5));
    if (warp == 0 && ci < 128) {   // d2: reader CTA ci (output row ci) warms the (m, l) lines it polls and its gate line
      const uint8_t* mlr = (const uint8_t*)p.ws + (size_t)128 * BS1_NS * 128 + (size_t)ci * BS1_NS * 8;
      const uint8_t* la = (const uint8_t*)((uintptr_t)mlr & ~(uintptr_t)127) + lane * 128;
      if ((D2_PF & 1) && !(BS1_BK && BS1_ML == 2) && lane < 12 && la < mlr + NCL * 8) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(la) : "memory");
      if ((D2_PF & 2) && lane == 31)
        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.qkv + (size_t)((ci & 63) >> 3) * qkvW + (HQ + 2 * HKV) * 64 + ((ci >> 6) * 8 + (ci & 7)) * 64) : "memory");
    }
  }
  const int seq = __ldg(p.seq_lens);
  if (tid == 0) {
    for (int i = 0; i < MAXT; ++i) mb_init(bar0 + 8 * i, 128);
    for (int i = 0; i < 4; ++i) { mb_init(bar0 + 8 * (MAXT + i), 128); mb_init(bar0 + 8 * (MAXT + 4 + i), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  BS1X(if (tid == 128 * J4_NWG) { BS1M(600 + ci, 1); BS1S(600 + ci, 2, e[0]); BS1S(600 + ci, 3, seq); })
  const int hi = min(hic, seq), ntok = max(0, hi - lo), ntl = (ntok + TILE - 1) / TILE;
  const int TT = ntl + (is_last ? 1 : 0);
  if (pw < 0) {   // sd1 SW (cl1's layout): consumers first in the source, so the producer block below is laid out right after the front
  const int cw = __shfl_sync(0xffffffffu, warp, 0);
  const int h = (cw >> 2) & 1, par = cw >> 3, mt = cw & 3, g = lane >> 2, t4 = lane & 3;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  uint8_t* qs = smem + C::Q;
  uint8_t* nt_s = smem + C::NEW;
  if (tid < 256) {
    const int nrows = 128 + (is_last ? 32 : 0);
    #pragma unroll
    for (int kx = 0; kx < 5; ++kx) {
      const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
      const uint4 xr = xra[kx];
      float x[8];
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
      #pragma unroll
      for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
      ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
      if (r < nrows) {
        int j, kind, hl;
        if (r < 128) { j = r >> 4; kind = 0; hl = r & 15; } else { int rr = r - 128; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hl = rr & 1; }
        if (kind < 2) {
          const float rsq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int q = 0; q < 8; ++q) x[q] *= rsq;
        }
        if (kind == 0) {
          const int qm = j * 8 + (hl & 7);
          *(uint2*)(qs + (hl >> 3) * 4096 + qm * 64 + ((((c8 >> 1) ^ ((qm >> 1) & 3))) << 4) + (c8 & 1) * 8) =
            make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
        } else {
          const float sc = 1.f / (kind == 1 ? kscale : vscale);
          const uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
          uint8_t* dst = nt_s + (kind == 2 ? C::NEWV : 0);
          const int byte = hl * 64 + 8 * c8;
          *(uint2*)(dst + swz(j, byte >> 4) + (byte & 15)) = v;
          *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + hl * 64 + 8 * c8) = v;
        }
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  fk_nbar(2, 128 * J4_NWG);
  if (is_last && tid < 256) fk_narrive(1, 384);
  DBGX(if (dbg && tid == 0) dbg[2] = gtime();)
  const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
  const uint32_t sl2h = h2bc(sl2);
  const uint32_t dlo_k = ((smem_u32(smem + C::RING) + h * 64) & 0x3FFFF) >> 4 | 0x10000u;
  const uint32_t dlo_n = ((smem_u32(smem + C::NEW) + h * 64) & 0x3FFFF) >> 4 | 0x10000u;
  const uint32_t dlo_v = ((smem_u32(smem + C::VT) + h * P8_VTH) & 0x3FFFF) >> 4 | 0x10000u;
  const uint32_t dqa = (smem_u32(qs + h * 4096) & 0x3FFFF) >> 4 | 0x10000u;
#define J4_QDESC(off) (((uint64_t)0x80000020u << 32) | (dqa + (off)))
  float o[9][4];
  #pragma unroll
  for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m0 = -1e30f, m1 = -1e30f;
  uint32_t nm0 = 0x7b537b53u, nm1 = 0x7b537b53u, nc0 = nm0, nc1 = nm1;
  auto mask_t = [&](uint32_t (&sh)[8][2], int ntk, bool newtile) {
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
      #pragma unroll
      for (int ee = 0; ee < 2; ++ee) {
        const int r = nn * 8 + 2 * t4;
        const int jr = ee ? jr1 : jr0;
        const bool ok0 = newtile ? (r < L && r <= jr) : (r < ntk);
        const bool ok1 = newtile ? (r + 1 < L && r + 1 <= jr) : (r + 1 < ntk);
        sh[nn][ee] = (ok0 ? (sh[nn][ee] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][ee] & 0xffff0000u) : 0xfc000000u);
      }
    }
  };
  auto sissue = [&](uint32_t (&sx)[8][2], int t) {
    uint32_t dk = dlo_n;
    if (t < ntl) { if (!(J4_DBG & 1)) mb_waitp_u(bar0 + 8 * t, 0); dk = dlo_k + (uint32_t)((t * 2 * C::TB) >> 4); }
    wg_fence();
    wg_m64n64k32_e4m3_hss0(sx, J4_QDESC(0), DMK(dk));
    wg_m64n64k32_e4m3_hss(sx, J4_QDESC(2), DMK(dk + 2), 1);
    wg_commit();
  };
  uint32_t q8[2][4];
  float c0 = 1.f, c1 = 1.f;
  auto soft = [&](uint32_t (&sc)[8][2], int t) -> bool {
    const bool nt = t == ntl;
    const int ntk = nt ? 8 : min(TILE, ntok - t * TILE);
    if (ntk < TILE) mask_t(sc, ntk, nt);
    uint32_t x0 = sc[0][0], x1 = sc[0][1];
    #pragma unroll
    for (int nn = 1; nn < 8; ++nn) { x0 = hmax2u(x0, sc[nn][0]); x1 = hmax2u(x1, sc[nn][1]); }
    const uint32_t ym = hmax2u(hfma2u(x0, sl2h, nm0), hfma2u(x1, sl2h, nm1));
    const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
    const bool rsc = __any_sync(0xffffffff, !(hmf <= (float)P8_TH));
    if (rsc) {
      float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
      float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
      mx0 *= sl2; mx1 *= sl2;
      const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
      c0 = ex2(m0 - mn0); c1 = ex2(m1 - mn1);
      m0 = mn0; m1 = mn1;
      nm0 = h2bc(-mn0); nm1 = h2bc(-mn1);
      nc0 = h2bc((float)P8_C - mn0); nc1 = h2bc((float)P8_C - mn1);
    }
    #pragma unroll
    for (int nn = 0; nn < 8; ++nn) { sc[nn][0] = ex2h2(hfma2u(sc[nn][0], sl2h, nc0)); sc[nn][1] = ex2h2(hfma2u(sc[nn][1], sl2h, nc1)); }
    return rsc;
  };
  auto pack = [&](const uint32_t (&sc)[8][2]) {
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      q8[kk][0] = pk8(sc[4 * kk][0], sc[4 * kk + 1][0]); q8[kk][1] = pk8(sc[4 * kk][1], sc[4 * kk + 1][1]);
      q8[kk][2] = pk8(sc[4 * kk + 2][0], sc[4 * kk + 3][0]); q8[kk][3] = pk8(sc[4 * kk + 2][1], sc[4 * kk + 3][1]);
    }
  };
  auto pvissue = [&](int t) {
    mb_waitp_u(bar0 + 8 * (MAXT + (t & 3)), (t >> 2) & 1);
    const uint32_t dv = dlo_v + (uint32_t)(((t >> 1) & 1) * (2 * P8_VTH / 16)) + (uint32_t)(4 * (t & 1));
    wg_fence();
    wg_m64n72k32_e4m3_rs(o, q8[0], DMK(dv));
    wg_m64n72k32_e4m3_rs(o, q8[1], DMK(dv + 2));
    wg_commit();
  };
  if (par < TT) {
    uint32_t sx[8][2];
    sissue(sx, par);
    wg_wait0();
    DBGX(long long c0_ = clock64(); int kst = 0; if (dbg && tid == 0) dbg[3] = gtime();)
    soft(sx, par);
    pack(sx);
    int t = par + J4_NPAR;
    for (; t < TT; t += J4_NPAR) {
      sissue(sx, t);
      pvissue(t - J4_NPAR);
      wg_wait1();
      const bool rsc = soft(sx, t);
      wg_wait0();
      __syncwarp(); j4_rel(bar0 + 8 * (MAXT + 4 + ((t - J4_NPAR) & 3)));
      if (rsc) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
      }
      pack(sx);
      DBGX(if (dbg && tid == 0 && kst < 11) dbg[4 + kst] = clock64() - c0_; ++kst;)
    }
    pvissue(t - J4_NPAR);
    wg_wait0();
    BS1X(if ((tid & 127) == 0) { BS1S(600 + ci, 4 + (cw >> 2), __float_as_uint(o[0][0])); BS1T(1200 + ci, 10 + (cw >> 2), __float_as_uint(o[0][0])); })
  }
  static_assert(J4_NWG == 4 && J4_CMB, "L4_HAND needs J4_NWG 4, J4_CMB 1");
  {
    const int plate = TT > 0 ? ((TT - 1) & 1) : 0;
    uint4* hb = (uint4*)(smem + C::HND + h * 10240) + (tid & 127);
    if (par != plate) {
      const float l0 = o[8][0], l1 = o[8][2];
      float i0, i1;
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(i0) : "f"(l0)); asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(i1) : "f"(l1));
      if (!(l0 > 0.f)) i0 = 0.f;
      if (!(l1 > 0.f)) i1 = 0.f;
      uint32_t w[16];
      #pragma unroll
      for (int i = 0; i < 8; ++i) { w[2 * i] = h2pack(o[i][0] * i0, o[i][1] * i0); w[2 * i + 1] = h2pack(o[i][2] * i1, o[i][3] * i1); }
      #pragma unroll
      for (int k = 0; k < 4; ++k) hb[128 * k] = make_uint4(w[4 * k], w[4 * k + 1], w[4 * k + 2], w[4 * k + 3]);
      hb[512] = make_uint4(__float_as_uint(m0), __float_as_uint(m1), __float_as_uint(l0), __float_as_uint(l1));
      fk_narrive(4 + h, 256);
      return;
    }
    fk_nbar(4 + h, 256);
    DBGX(if (dbg && (tid & 127) == 0) dbg[60 + h] = gtime();)
    uint32_t w[16];
    #pragma unroll
    for (int k = 0; k < 4; ++k) { const uint4 a = hb[128 * k]; w[4 * k] = a.x; w[4 * k + 1] = a.y; w[4 * k + 2] = a.z; w[4 * k + 3] = a.w; }
    const uint4 a4 = hb[512];
    const float mb0 = __uint_as_float(a4.x), mb1 = __uint_as_float(a4.y);
    const float M0 = fmaxf(m0, mb0), M1 = fmaxf(m1, mb1);
    const float ca0 = ex2(m0 - M0), ca1 = ex2(m1 - M1);
    const float cb0 = ex2(mb0 - M0) * __uint_as_float(a4.z), cb1 = ex2(mb1 - M1) * __uint_as_float(a4.w);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 f0 = __half22float2(*(const __half2*)&w[2 * i]), f1 = __half22float2(*(const __half2*)&w[2 * i + 1]);
      o[i][0] = o[i][0] * ca0 + f0.x * cb0; o[i][1] = o[i][1] * ca0 + f0.y * cb0;
      o[i][2] = o[i][2] * ca1 + f1.x * cb1; o[i][3] = o[i][3] * ca1 + f1.y * cb1;
    }
    o[8][0] = o[8][0] * ca0 + cb0; o[8][2] = o[8][2] * ca1 + cb1;
    m0 = M0; m1 = M1;
    BS1X(if ((tid & 127) == 0) { BS1S(600 + ci, 8 + h, __float_as_uint(o[8][0])); BS1T(1200 + ci, 8 + h, __float_as_uint(o[8][0])); })
  }
  bool bs1_isso = false;   // bs1: this thread issued a bulk group (it waits for the smem reads before it exits)
  {
    const float l0 = o[8][0], l1 = o[8][2];
    float i0, i1;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(i0) : "f"(l0)); asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(i1) : "f"(l1));
    if (!(l0 > 0.f)) i0 = 0.f;
    if (!(l1 > 0.f)) i1 = 0.f;
    const int r0 = h * 64 + mt * 16 + g, r1 = r0 + 8;
    static_assert(J4_NPUB == 1 && L4_HAND, "d2: one partial per CTA; the merge uses the L4 handoff slots");
    {   // bs1 BK 2: plain stores into CTA-contiguous warp blocks (2 KB of rows per warp, then its (m, l))
      uint8_t* const gb = BS1_ROWT(ci, h * 4 + mt);
      #pragma unroll
      for (int D = 0; D < 4; ++D) {
        *(uint2*)(gb + g * 128 + 32 * D + 8 * t4) = make_uint2(h2pack(o[2 * D][0] * i0, o[2 * D][1] * i0), h2pack(o[2 * D + 1][0] * i0, o[2 * D + 1][1] * i0));
        *(uint2*)(gb + (g + 8) * 128 + 32 * D + 8 * t4) = make_uint2(h2pack(o[2 * D][2] * i1, o[2 * D][3] * i1), h2pack(o[2 * D + 1][2] * i1, o[2 * D + 1][3] * i1));
      }
      if (t4 == 0) {   // then the block's (m, l) (strong relaxed stores, as m64)
        uint8_t* const gm = BS1_MLT(ci, h * 4 + mt);
        d2_st8(gm + g * 8, __float_as_uint(m0), __float_as_uint(l0));
        d2_st8(gm + (g + 8) * 8, __float_as_uint(m1), __float_as_uint(l1));
      }
    }
    if (false) {
      uint8_t* const mlb = (uint8_t*)p.ws + (size_t)128 * BS1_NS * 128 + (size_t)ci * 8;
      d2_st8(mlb + (size_t)r0 * BS1_NS * 8, __float_as_uint(m0), __float_as_uint(l0));
      d2_st8(mlb + (size_t)r1 * BS1_NS * 8, __float_as_uint(m1), __float_as_uint(l1));
    }
  }
  DBGX(if (dbg && (tid & 127) == 0) dbg[h ? 63 : 15] = gtime();)
  BS1X(if (lane == 0) { BS1M(750 + ci, 4 * h + mt); BS1C(1200 + ci, 4 * h + mt); })
  // d2 merge: CTA ci < 128 owns output row R = ci (token j, q head qh); the 8 warps left (both heads' plate warpgroups) take NCL / 8 sources each
  if (ci >= 128) { if (bs1_isso) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); return; }
  {
    constexpr uint32_t SN = 0xffffffffu;
    constexpr int KS = 5;   // 4 sources per warp step: at most 20 sources per warp (NCL <= 160, host-checked)
    const int R = ci, w8 = warp & 7, sub = lane >> 3, d8 = lane & 7;
    const int nqw = (NCL + 7) >> 3, q0 = w8 * nqw, nq = min(nqw, NCL - q0);
    const int j = (R & 63) >> 3, qh = (R >> 6) * 8 + (R & 7);
    uint32_t gvb = 0u;
    if (w8 == 0) gvb = __ldg((const unsigned int*)(p.qkv + (size_t)j * qkvW + (HQ + 2 * HKV) * 64 + qh * 64) + lane);
    const float vsc = __ldg(p.v_scale);
    // bs1 BK 2: row R of source s in warp block R >> 4 (BS1_ROWT), its (m, l) in the block's (m, l) tile (BS1_MLT, BS1_MLO)
    uint8_t* const mlp = BS1_MLT(q0 + lane, R >> 4) + BS1_MLO(R & 15);
    uint8_t* const dp = BS1_ROWT(q0 + sub, R >> 4) + (R & 15) * 128 + d8 * 16;
#define BS1_KST (BS1_LY ? 4 * 2048 : 4 * BS1_BLOB)
#define BS1_SWK 0
    uint2 ml = make_uint2(0u, 0u);
    if (lane < nq) ml = d2_ld8(mlp);
    DBGX(int d2np = 1;)
    for (int it = 0; it < (1 << 22); ++it) {   // (m, l) words first: one warp instruction per round
      const bool ok = lane >= nq || (ml.x != SN && ml.y != SN);
      if (D2_DP ? __popc(__ballot_sync(0xffffffffu, !ok)) <= D2_DP : __all_sync(0xffffffffu, ok)) break;
      if (!ok) ml = d2_ld8(mlp);
      DBGX(++d2np;)
    }
    D2X(w8, ml.x);
    uint4 v[KS];
    #pragma unroll
    for (int k = 0; k < KS; ++k) v[k] = (4 * k + sub < nq) ? d2_ld16(dp + k * BS1_KST) : make_uint4(0u, 0u, 0u, 0u);
    for (int it = 0; it < (1 << 22); ++it) {   // bound: a lost word ends in NaN output (caught by the checks), never a hang
      uint32_t bad = 0u;
      #pragma unroll
      for (int k = 0; k < KS; ++k) bad |= (v[k].x == SN || v[k].y == SN || v[k].z == SN || v[k].w == SN) ? 1u << k : 0u;
      const bool mok = !D2_DP || lane >= nq || (ml.x != SN && ml.y != SN);
      if (!__any_sync(0xffffffffu, bad != 0u || !mok)) break;
      if (!mok) ml = d2_ld8(mlp);
      #pragma unroll
      for (int k = 0; k < KS; ++k) if (bad & (1u << k)) v[k] = d2_ld16(dp + k * BS1_KST);
      DBGX(++d2np;)
    }
    D2Y(w8, v[0].x ^ v[KS - 1].w);
#define D2_REPOISON() do { _Pragma("unroll") for (int k = 0; k < KS; ++k) if (4 * k + sub < nq) d2_st16(dp + k * BS1_KST, SN); if (lane < nq) d2_st8(mlp, SN, SN); } while (0)   // each word has one reader
    if (!D2_RP) D2_REPOISON();
    const float mq = lane < nq ? __uint_as_float(ml.x) : -1e30f, lq = lane < nq ? __uint_as_float(ml.y) : 0.f;
    float Mw = mq;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) Mw = fmaxf(Mw, __shfl_xor_sync(0xffffffffu, Mw, o2));
    const float wl = lq > 0.f ? ex2(mq - Mw) * lq : 0.f;
    float Lw = wl;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) Lw += __shfl_xor_sync(0xffffffffu, Lw, o2);
    float acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.f;
    #pragma unroll
    for (int k = 0; k < KS; ++k) {
      const float wq = __shfl_sync(0xffffffffu, wl, 4 * k + sub);   // 0 past nq (lq 0)
      const uint32_t vv[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float2 f = __half22float2(*(const __half2*)&vv[u]);
        acc[2 * u] = fmaf(wq, f.x, acc[2 * u]); acc[2 * u + 1] = fmaf(wq, f.y, acc[2 * u + 1]);
      }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) { acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 8); acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 16); }
    // warp (h, mt) record: 64 sums + (Mw, Lw) in the first 264 B of the L4 handoff bytes only this warp read (the other head may still compute)
    float* const red = (float*)(smem + C::Q + (w8 >> 2) * 4096 + (w8 & 3) * 512);   // bs1: q bytes (free after the loop)
    if (sub == 0) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) red[8 * (d8 ^ BS1_SWK) + ((k & 4) | ((k & 1) << 1) | ((k >> 1) & 1))] = acc[k];   // sk8bm's I5_EPI dim order
    }
    if (lane == 0) { red[64] = Mw; red[65] = Lw; }
    if (bs1_isso) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");   // bs1: smem reads done before this warp exits
    fk_nbar(6, 256);
    if (D2_RP && w8 != 0) D2_REPOISON();
    if (w8 != 0) return;
#define D2R(w) ((const float*)(smem + C::Q + ((w) >> 2) * 4096 + ((w) & 3) * 512))
    float M = D2R(0)[64];
    #pragma unroll
    for (int w = 1; w < 8; ++w) M = fmaxf(M, D2R(w)[64]);
    float s0 = 0.f, s1 = 0.f, Ls = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float cw = ex2(D2R(w)[64] - M);
      s0 = fmaf(cw, D2R(w)[2 * lane], s0); s1 = fmaf(cw, D2R(w)[2 * lane + 1], s1); Ls = fmaf(cw, D2R(w)[65], Ls);
    }
    float inv;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(Ls));   // approx (BF16-accurate): no IEEE div slowpath in group a
    inv *= vsc;
    s0 *= inv; s1 *= inv;
    float ss = s0 * s0 + s1 * s1;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 gv = *(const __nv_bfloat162*)&gvb;
    float g0, g1;   // sigmoid with rcp.approx (BF16-accurate)
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(g0) : "f"(1.f + __expf(-__bfloat162float(gv.x)))); asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(g1) : "f"(1.f + __expf(-__bfloat162float(gv.y))));
    const __nv_bfloat162 ov = __floats2bfloat162_rn(s0 * rs * g0, s1 * rs * g1);
    *(__nv_bfloat162*)(p.out + (size_t)j * HQ * 64 + qh * 64 + 2 * lane) = ov;
    D2Y(8, *(const uint32_t*)&ov);
    if (D2_RP) D2_REPOISON();
    DBGX(if (p.dbg && lane == 0) p.dbg[(size_t)(300 + ci) * 16 + 9] = d2np;)
  }
  return;
  }
  {   // sd1 SW: the producer block (the same text as under !SD1_SW above)
    const int rs = lane >> 3, ch = lane & 7;
    const uint32_t o0 = pw * 2048 + rs * 128 + ((ch ^ rs) << 4), o1 = pw * 2048 + rs * 128 + ((ch ^ (rs + 4)) << 4);
    const uint32_t ring = smem_u32(smem + C::RING);
    const uint8_t* kb = p.kc + ch * 16;
    const uint8_t* vb = p.vc + ch * 16;
    // bd1 JD: the page-table entries of tiles >= D wait in their own (still unused) ring slot: warp pw's 16 entries of tile t
    // at slot t + pw * 2048 (the first 64 B of the K bytes only warp pw's tile-t copies overwrite), entry 4q + rs at word
    // 4 rs + q, so one LDS.128 per lane returns its 4 rows when tile t is issued (the copies then overwrite the stash).
    #pragma unroll
    for (int u = 0; u < NE; ++u) {
      const int tl = 2 * u + (lane >> 4), i = lane & 15;
      if (tl >= (SD1_JI ? 1 : BD1_JD) && tl < ntl)
        asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(ring + tl * 2 * C::TB + pw * 2048 + ((i & 3) * 4 + (i >> 2)) * 4), "r"(e[u]) : "memory");
    }
    __syncwarp();
    #pragma unroll
    for (int t = 0; t < (SD1_JI ? 1 : MAXT); ++t) {   // sd1 JI: only tile 0 here; tiles 1..D-1 by the rolled loop below
      if (t < ntl && (!BD1_JD || t < BD1_JD)) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const bool ok = t * TILE + 16 * pw + 4 * q + rs < ntok;
          const int rv = __shfl_sync(0xffffffff, e[t >> 1], ((t & 1) << 4) + 4 * q + rs);
          const int r = ok ? rv : 0;
          const uint32_t sz = ok ? 16u : 0u;
          const uint32_t d = ring + t * 2 * C::TB + ((q & 1) ? o1 : o0) + q * 512;
          cp16z(d, kb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
          cp16z(d + C::TB, vb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
          BS1X(if (t == 0 && q == 3 && tid == 128 * J4_NWG) { BS1S(600 + ci, 0, r); BS1C(600 + ci, 13); })
        }
        cp_mb_arrive(bar0 + 8 * t);
      }
    }
    DBGX(if (dbg && tid == 128 * J4_NWG) dbg[1] = gtime();)
    auto bd1_issue = [&](int t) {   // bd1 JD: tile t from its stashed entries (same copies, rows and barrier as the loop above)
      uint4 ev;
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(ev.x), "=r"(ev.y), "=r"(ev.z), "=r"(ev.w) : "r"(ring + t * 2 * C::TB + pw * 2048 + rs * 16) : "memory");
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const bool ok = t * TILE + 16 * pw + 4 * q + rs < ntok;
        const int rv = (int)(q == 0 ? ev.x : q == 1 ? ev.y : q == 2 ? ev.z : ev.w);
        const int r = ok ? rv : 0;
        const uint32_t sz = ok ? 16u : 0u;
        const uint32_t d = ring + t * 2 * C::TB + ((q & 1) ? o1 : o0) + q * 512;
        cp16z(d, kb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
        cp16z(d + C::TB, vb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
      }
      cp_mb_arrive(bar0 + 8 * t);
    };
    DBGX(long long bd1ti = 0;)
    for (int i = tid - 128 * J4_NWG; i < 1024; i += 128) *(uint32_t*)(smem + C::VT + (i >> 8) * P8_VTH + 8192 + (i & 255) * 4) = 0x38383838u;
    const uint32_t loff = (uint32_t)((16 * ((lane >> 3) >> 1) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128);
    const uint32_t st0 = smem_u32(smem + C::VT) + (uint32_t)((16 * pw + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4));
    for (int t = 0; t < TT; ++t) {
      const bool nt = t == ntl;
      if (!nt) mb_waitp(bar0 + 8 * t, 0);
      else fk_nbar(1, 384);
      if (!BD1_JP && t + BD1_JD < ntl) { bd1_issue(t + BD1_JD); DBGX(bd1ti = gtime();) }
      if (t >= 4) mb_waitp(bar0 + 8 * (MAXT + 4 + (t & 3)), ((t >> 2) - 1) & 1);
      const uint32_t src = nt ? smem_u32(smem + C::NEW + C::NEWV) : ring + t * 2 * C::TB + C::TB;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t a0 = src + loff + (uint32_t)((((h * 4 + pw) ^ (lane & 7))) << 4);
        const uint32_t dst = st0 + (uint32_t)((((t >> 1) & 1) * 2 + h) * P8_VTH);
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
          uint32_t r0, r1, r2, r3;
          ldsm4t(a0 + q * 4096, r0, r1, r2, r3);
          if (nt) { if (q) r0 = 0u; r1 = r2 = r3 = 0u; }
          const uint32_t pp = (uint32_t)(2 * (t & 1) + q);
          stsm4(dst ^ (pp << 5), __byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531), __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      fk_arrive(bar0 + 8 * (MAXT + (t & 3)));
      if (BD1_JP && t + BD1_JD < ntl) { bd1_issue(t + BD1_JD); DBGX(bd1ti = gtime();) }
    }
    DBGX(if (p.dbg && tid == 128 * J4_NWG) { p.dbg[(size_t)(450 + ci) * 16 + 1] = gtime(); BD1X(p.dbg[(size_t)(450 + ci) * 16 + 0] = bd1ti;) })   // bd1: V^T loop done; last bounded issue
  }
}
#endif

constexpr int L3_FLG = 64512, L3_EPO = 65024, L3_ARR = 65025;
#define L3_NC (2 * L3_NS * 32)
#define L3_NT (L3_NC + 128)
#ifndef DT1_SK
#define DT1_SK 0         // dt1: decode-1 full as one kernel (in-kernel sentinel merge by CTAs R * DT1_RS, d2 data phase; no l3m node)
#endif
#ifndef DT1_RS
#define DT1_RS 8         // dt1 SK: reader CTA stride (output row R is folded by CTA R * DT1_RS)
#endif
#ifndef DT2_DYN
#define DT2_DYN 0        // dt2: consumer warps take 32-key jobs from a per-head smem counter (landing order; new-token tile = job 0), not round robin
#endif
#ifndef DT2_PC
#define DT2_PC 0         // dt2 (DYN): the 4 producer warps join their head's job pool after the issue (6 streams per head in the epilogue)
#endif
#ifndef DT2_LJ
#define DT2_LJ 0         // dt2 round 2 (DYN, no GA): the warp that took the last job leaves without a failed grab
#endif
#ifndef DT2_SP
#define DT2_SP 0         // dt2 (DYN): two htile copies (16-key and 32-key jobs) instead of one with a runtime width
#endif
#define DT2_DROW 8192    // dt2 KDEBUG: per-CTA job stamps at dbg rows DT2_DROW + 32 ci (the lab buffer holds DT2_DROW + 32 * 160 rows)
#define L3_NSE (L3_NS + (DT2_PC ? 2 : 0))   // streams per kv head combined in the epilogue
#if DT1_SK
DEV void dt1_st8(void* a, uint32_t x, uint32_t y) { asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1, %2};\n" :: "l"(a), "r"(x), "r"(y) : "memory"); }
DEV void dt1_st16(void* a, uint32_t x) { asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "l"(a), "r"(x) : "memory"); }
DEV uint2 dt1_ld8(const void* a) { uint2 v; asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory"); return v; }
DEV uint4 dt1_ld16(const void* a) { uint4 v; asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory"); return v; }
#endif
struct L3Cfg {
  static constexpr int TB = 64 * 128;
  static constexpr int RING = 0;
  static constexpr int NEW = RING + L3_MAXT * 2 * TB;
  static constexpr int Q = NEW + 4096;
  static constexpr int BAR = Q + 2048;
  static constexpr int P16 = BAR + 2 * L3_MAXT * 8;
  static constexpr int EPO = P16 + (L3_EARLY ? L3_NSE * 16 * (144 + 8) : 0);
  static constexpr int CTR = EPO + 16;   // dt2 DYN: the two per-head job counters
  static constexpr int SMEM = CTR + (DT2_DYN ? 16 : 0);
  static constexpr int RED = (L3_NS * 16 * 68 + 16 * L3_NS + 32) * 4;
  static constexpr int RS16 = 144;
};
static_assert(L3Cfg::RED <= L3_MAXT * 2 * L3Cfg::TB, "l3 red");
static_assert(L3Cfg::SMEM <= 232448, "l3 smem");

#if N1_A
__global__ void __launch_bounds__(L3_NT, 1) l3_kernel(Params p) {
  using C = L3Cfg;
  constexpr int MAXT = L3_MAXT, NS = L3_NS;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int ci = blockIdx.x, NCL = gridDim.x;
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const uint32_t bar0 = smem_u32(smem + C::BAR);
  DBGX(long long* dbg = p.dbg ? p.dbg + (size_t)blockIdx.x * 16 : nullptr;)
  DBGX(if (dbg && tid == 0) dbg[0] = gtime();)
  DBGX(long long* dck = p.dbg ? p.dbg + (size_t)(300 + blockIdx.x) * 16 : nullptr;)   // dt1: clock64 stamps
  DBGX(long long* dj = p.dbg ? p.dbg + (size_t)(DT2_DROW + 32 * blockIdx.x) * 16 : nullptr;)   // dt2: land / job / publish clocks
  DBGX(unsigned long long rk_ = 0;)   // dt2: publish rank (global debug counter)
  DBGX(if (dck && tid == 0) dck[0] = clock64();)
  const int capc = p.pts, capv = capc + L3_NEWX;
  const int T = (capv + L3_GR - 1) / L3_GR;
  const int lo = min(capc, (T * ci / NCL) * L3_GR), hic = min(capc, (T * (ci + 1) / NCL) * L3_GR), ntc = hic - lo;
  const bool is_last = ci == NCL - 1;
  constexpr int NE = (MAXT + 1) / 2;
  int e[NE];
  uint4 xra = make_uint4(0, 0, 0, 0);
  int64_t crow = 0;
  const int pw = warp - 2 * NS;
  const int nrows = 16 + (is_last ? 4 : 0);
  if (pw >= 0) {
    #pragma unroll
    for (int u = 0; u < NE; ++u) {
      const int kk = (2 * u + (lane >> 4)) * TILE + 16 * pw + (lane & 15);
      e[u] = kk < ntc ? __ldg(p.page_table + lo + kk) : 0;
    }
  } else if (tid < 160) {
    const int r = tid >> 3, c8 = tid & 7;
    if (r < nrows) {
      int col;
      if (r < 16) col = r * 64;
      else { const int rr = r - 16; col = ((rr >> 1) ? HQ + HKV : HQ) * 64 + (rr & 1) * 64; }
      xra = __ldg((const uint4*)(p.qkv + col + 8 * c8));
    }
    if (is_last) crow = __ldg(p.cache_loc);
  }
  const int seq = __ldg(p.seq_lens);
  DBGX(if (dj && tid == L3_NC) dj[440] = clock64();)   // dt2: front loads issued
  const bool skr = ci % DT1_RS == 0 && ci < 16 * DT1_RS;   // dt1 SK: this CTA folds output row skR after its own publish
  const int skR = ci / DT1_RS;
  if (skr && tid >= 32 && tid < 41) {   // PF: the row's (m, l) lines, L2-resident before the first poll
    const uintptr_t a0 = (uintptr_t)p.ws + (size_t)16 * NCL * 128 + (size_t)skR * NCL * 8;
    const uintptr_t l0 = a0 & ~(uintptr_t)127, l1 = (a0 + (size_t)NCL * 8 - 1) & ~(uintptr_t)127, la = l0 + 128 * (uintptr_t)(tid - 32);
    if (la <= l1) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(la) : "memory");
  }
  uint32_t skg = 0u;   // the row's gate (warp 0 of a reader CTA), loaded now so the final never waits on it
  float skv = 1.f;
  if (skr && warp == 0) { skg = __ldg((const unsigned int*)(p.qkv + (HQ + 2 * HKV) * 64 + skR * 64) + lane); skv = __ldg(p.v_scale); }
  if (tid == 0) {
    for (int i = 0; i < MAXT * (1 + L3_HB); ++i) mb_init(bar0 + 8 * i, L3_HB ? 64 : 128);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    ((int*)(smem + C::CTR))[0] = 0; ((int*)(smem + C::CTR))[1] = 0;
  }
  __syncthreads();
  const int hi = min(hic, seq), ntok = max(0, hi - lo), ntl = (ntok + TILE - 1) / TILE;
  DBGX(if (dj && tid == 0) { unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); dj[416] = sm_; dj[417] = ntok; dj[418] = is_last; dj[419] = ci; })
  DBGX(if (dj && tid == L3_NC) { dj[443] = clock64(); asm volatile("st.global.b32 [%0], %1;" :: "l"(dj + 445), "r"(e[0]) : "memory"); dj[441] = clock64();
                                 asm volatile("st.global.b32 [%0], %1;" :: "l"(dj + 446), "r"(seq) : "memory"); dj[442] = clock64(); })   // dt2: sync passed, e[0] here, seq here
  float o1[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) o1[i][0] = o1[i][1] = o1[i][2] = o1[i][3] = 0.f;
  float mq0 = -1e30f, mq1 = -1e30f, lq0 = 0.f, lq1 = 0.f;
  if (pw >= 0) {
    const int rs = lane >> 3, ch = lane & 7;
    const uint32_t o0 = pw * 2048 + rs * 128 + ((ch ^ rs) << 4), o1 = pw * 2048 + rs * 128 + ((ch ^ (rs + 4)) << 4);
    const uint32_t ring = smem_u32(smem + C::RING);
    const uint8_t* kb = p.kc + ch * 16;
    const uint8_t* vb = p.vc + ch * 16;
    #pragma unroll
    for (int tl = 0; tl < MAXT; ++tl) {
      if (tl < ntl) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const bool ok = tl * TILE + 16 * pw + 4 * q + rs < ntok;
          const int rv = __shfl_sync(0xffffffff, e[tl >> 1], ((tl & 1) << 4) + 4 * q + rs);
          const int r = ok ? rv : 0;
          const uint32_t sz = ok ? 16u : 0u;
          const uint32_t d = ring + tl * 2 * C::TB + ((q & 1) ? o1 : o0) + q * 512;
          cp16z(d, kb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
          cp16z(d + C::TB, vb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
        }
        cp_mb_arrive(bar0 + 8 * (L3_HB ? 2 * tl + (pw >> 1) : tl));
        DBGX(if (dbg && tid == L3_NC && tl == 0) dbg[7] = gtime();)
        DBGX(if (dj && tid == L3_NC && tl == 0) dj[24] = clock64();)
      }
    }
    DBGX(if (dbg && tid == L3_NC) dbg[1] = gtime();)
    DBGX(if (dj && lane == 0) dj[25 + pw] = clock64();)
  }
  {
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  uint8_t* qs = smem + C::Q;
  uint8_t* nt_s = smem + C::NEW;
  if (tid < 160) {
    const int x_r = tid >> 3, x_c8 = tid & 7;
    int x_kind = 0, x_hl = x_r;
    if (x_r >= 16) { const int rr = x_r - 16; x_kind = 1 + (rr >> 1); x_hl = rr & 1; }
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xra;
    #pragma unroll
    for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    if (x_r < nrows) {
      if (x_kind < 2) {
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= rs;
      }
      if (x_kind == 0) {
        #pragma unroll
        for (int q = 0; q < 8; ++q) x[q] *= sl2;
        const int h = x_hl >> 3, R = x_hl & 7;
        *(uint4*)(qs + ((h * 8 + R) * 64 + 8 * x_c8) * 2) = make_uint4(h2pack(x[0], x[1]), h2pack(x[2], x[3]), h2pack(x[4], x[5]), h2pack(x[6], x[7]));
      } else {
        const float sc = 1.f / (x_kind == 1 ? kscale : vscale);
        const uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
        uint8_t* dst = nt_s + (x_kind == 2 ? 16 * 128 : 0);
        const int byte = x_hl * 64 + 8 * x_c8;
        *(uint2*)(dst + swz(0, byte >> 4) + (byte & 15)) = v;
        *(uint2*)((x_kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + x_hl * 64 + 8 * x_c8) = v;
      }
    }
  }
  if (is_last && (!DT2_PC || pw < 0)) for (int i = tid; i < 2 * 15 * 32; i += L3_NC) {
    const int kv = i / (15 * 32), rem = i % (15 * 32);
    *(uint32_t*)(nt_s + kv * 16 * 128 + (1 + rem / 32) * 128 + (rem % 32) * 4) = 0u;
  }
  if (pw < 0) { fk_nbar(1, L3_NC); fk_narrive(2, L3_NT); }   // dt2 PC: q / new-token rows ready for the producer warps too
  else fk_nbar(2, L3_NT);
  DBGX(if (dbg && tid == 0) dbg[2] = gtime();)
  DBGX(if (dj && tid == 0) dj[29] = clock64();)
  const int h = warp & 1, ts = warp >> 1;
  uint32_t qb[4][2];
  {
    const uint8_t* qh = qs + (h * 8 + g) * 128;
    #pragma unroll
    for (int c = 0; c < 4; ++c) { qb[c][0] = *(const uint32_t*)(qh + (16 * c + 4 * t) * 2); qb[c][1] = *(const uint32_t*)(qh + (16 * c + 4 * t + 2) * 2); }
  }
  const uint32_t hrow = (uint32_t)((((lane >> 3) & 1) * 8 + (lane & 7)) * 128);
  const uint32_t hoff0 = hrow + (uint32_t)(((h * 4 + (lane >> 4)) ^ (lane & 7)) << 4);
  const uint32_t hoff1 = hrow + (uint32_t)(((h * 4 + 2 + (lane >> 4)) ^ (lane & 7)) << 4);
  auto htile = [&](uint32_t kb, uint32_t vb, int nt, bool one) {
    float s[2][4];
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
      s[st][0] = s[st][1] = s[st][2] = s[st][3] = 0.f;
      if (st == 1 && one) break;
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t r[4];
        ldsm4(kb + st * 2048 + (hf ? hoff1 : hoff0), r[0], r[1], r[2], r[3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t a[4] = {up_lo1(r[2 * cc]), up_lo1(r[2 * cc + 1]), up_hi1(r[2 * cc]), up_hi1(r[2 * cc + 1])};
          mma16(s[st], a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
        }
      }
    }
    if (nt < 32) {
      #pragma unroll
      for (int st = 0; st < 2; ++st) {
        #pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) { const int r = st * 16 + g + ((e2 >> 1) << 3); if (r >= nt) s[st][e2] = -INFINITY; }
      }
    }
    float mx0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
    float mx1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
    #pragma unroll
    for (int o2 = 4; o2 < 32; o2 <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2)); }
    if (__any_sync(0xffffffff, (mx0 > mq0) | (mx1 > mq1))) {
      const float mn0 = fmaxf(mq0, mx0), mn1 = fmaxf(mq1, mx1);
      const float c0 = ex2(mq0 - mn0), c1 = ex2(mq1 - mn1);
      mq0 = mn0; mq1 = mn1; lq0 *= c0; lq1 *= c1;
      #pragma unroll
      for (int i = 0; i < 4; ++i) { o1[i][0] *= c0; o1[i][1] *= c1; o1[i][2] *= c0; o1[i][3] *= c1; }
    }
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
      s[st][0] = ex2(s[st][0] - mq0); s[st][1] = ex2(s[st][1] - mq1);
      s[st][2] = ex2(s[st][2] - mq0); s[st][3] = ex2(s[st][3] - mq1);
      lq0 += s[st][0] + s[st][2]; lq1 += s[st][1] + s[st][3];
    }
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
      if (st == 1 && one) break;
      const uint32_t pb0 = movt(h2pack(s[st][0], s[st][1])), pb1 = movt(h2pack(s[st][2], s[st][3]));
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t r[4];
        ldsm4t(vb + st * 2048 + (hf ? hoff1 : hoff0), r[0], r[1], r[2], r[3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const uint32_t e0 = __byte_perm(r[2 * cc], 0, 0x3120), e1 = __byte_perm(r[2 * cc + 1], 0, 0x3120);
          uint32_t a[4] = {up_lo1(e0), up_hi1(e0), up_lo1(e1), up_hi1(e1)};
          mma16(o1[2 * hf + cc], a, pb0, pb1);
        }
      }
    }
  };
  const uint32_t ring = smem_u32(smem + C::RING);
  DBGX(long long dwi = 0, dwo = 0;)   // dt1: clock entering / leaving this warp's last tile wait
  DBGX(int dk_ = 0; long long* djw = dj ? dj + 32 + 32 * warp : nullptr;)   // dt2: per job: clock at grab / wait, wait out, htile end, job
  {
    const int nj = ((ntok + 31) >> 5) + (is_last ? 1 : 0);   // 32-key jobs of this head (+ the new-token tile, job 0 on the last CTA)
    int* const ctr = (int*)(smem + C::CTR) + h;
    #pragma unroll 1
    for (;;) {
      DBGX(dwi = clock64();)
      int j = 0;
      if (lane == 0) j = atomicAdd(ctr, 1);
      j = __shfl_sync(0xffffffffu, j, 0);
      if (j >= nj) break;
      const bool one = is_last && j == 0;   // the new-token tile needs no DRAM: whoever starts first takes it
      uint32_t kb = smem_u32(nt_s);
      int nt = 1;
      bool q16 = one;
      DBGX(int djk = 99;)
      if (!one) {
        const int hx = j - (is_last ? 1 : 0), tl = hx >> 1, roff = 32 * (hx & 1);
        nt = min(32, ntok - tl * TILE - roff);
        mb_waitp(bar0 + 8 * hx, 0);
        kb = ring + tl * 2 * C::TB + roff * 128;
        DBGX(djk = hx;)
      }
      DBGX(dwo = clock64();)
      if (q16) htile(kb, kb + (one ? 16 * 128 : C::TB), nt, true);   // dt2 SP: the 32-key body keeps its compile-time shape
      else htile(kb, kb + C::TB, nt, false);
      DBGX(if (djw && lane == 0 && dk_ < 8) { djw[4 * dk_] = dwi; djw[4 * dk_ + 1] = dwo; djw[4 * dk_ + 2] = clock64(); djw[4 * dk_ + 3] = djk; } ++dk_;)
      if (j == nj - 1) break;   // dt2 LJ: this warp took the last job; no failed grab after it
    }
  }
  DBGX(if (dj && lane == 0) dj[420 + warp] = dk_;)
  DBGX(if (dbg && tid == 0) dbg[3] = gtime();)
  DBGX(if (dck && lane == 0) { long long* wk_ = p.dbg + (size_t)(1024 + 4 * ci) * 16 + 4 * warp; wk_[0] = clock64(); wk_[1] = dwi; wk_[2] = dwo; })   // dt1: per consumer warp (<= 16)
  }
  const int h = warp & 1, ts = warp >> 1;
  #pragma unroll
  for (int o2 = 4; o2 < 32; o2 <<= 1) { lq0 += __shfl_xor_sync(0xffffffff, lq0, o2); lq1 += __shfl_xor_sync(0xffffffff, lq1, o2); }
  if (!(L3_EPI && L3_EARLY)) fk_nbar(1, L3_NC);
  DBGX(if (dbg && tid == 0) dbg[5] = gtime();)
  uint8_t* dst = (uint8_t*)p.ws + (size_t)ci * 2176;
  {
    uint8_t* r16 = smem + (L3_EARLY ? C::P16 : C::RING);
    float2* mls = (float2*)(r16 + L3_NSE * 16 * C::RS16);
    float il0, il1;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(il0) : "f"(lq0)); asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(il1) : "f"(lq1));
    if (!(lq0 > 0.f)) il0 = 0.f;
    if (!(lq1 > 0.f)) il1 = 0.f;
    const int row0 = ts * 16 + h * 8 + 2 * t;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      *(uint32_t*)(r16 + row0 * C::RS16 + (16 * i + 2 * g) * 2) = h2pack(o1[i][0] * il0, o1[i][2] * il0);
      *(uint32_t*)(r16 + (row0 + 1) * C::RS16 + (16 * i + 2 * g) * 2) = h2pack(o1[i][1] * il1, o1[i][3] * il1);
    }
    if (g == 0) { mls[row0] = make_float2(mq0, lq0); mls[row0 + 1] = make_float2(mq1, lq1); }
    DBGX(if (dj && lane == 0) dj[448 + warp] = clock64();)   // dt2: this warp's stream partial written
    fk_nbar(3, L3_NT);
    DBGX(if (dbg && tid == 0) { dbg[9] = gtime(); dck[10] = clock64(); })
    DBGX(if (dj && tid == 0) dj[30] = clock64();)
    DBGX(if (dj && tid == 1 * 32) dj[447] = clock64();)   // dt2: head 1's barrier passed (warp 1)
    if (tid < 256) {
      const int hr = tid >> 4, q4 = tid & 15;
      float2 ml[L3_NSE];
      #pragma unroll
      for (int q = 0; q < L3_NSE; ++q) ml[q] = mls[q * 16 + hr];
      float M = fmaxf(ml[0].x, ml[1].x);
      #pragma unroll
      for (int q = 2; q < L3_NSE; q += 2) M = fmaxf(M, fmaxf(ml[q].x, ml[q + 1].x));
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, Ls = 0.f;
      #pragma unroll
      for (int q = 0; q < L3_NSE; ++q) {
        const float w = ml[q].y > 0.f ? ex2(ml[q].x - M) * ml[q].y : 0.f;
        const uint2 v = *(const uint2*)(r16 + (q * 16 + hr) * C::RS16 + q4 * 8);
        const float2 f0 = __half22float2(*(const __half2*)&v.x), f1 = __half22float2(*(const __half2*)&v.y);
        Ls += w; a0 += w * f0.x; a1 += w * f0.y; a2 += w * f1.x; a3 += w * f1.y;
      }
      float il;
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(il) : "f"(Ls));
      if (!(Ls > 0.f)) il = 0.f;
      const uint2 ov = make_uint2(h2pack(a0 * il, a1 * il), h2pack(a2 * il, a3 * il));
      if (L3_MRG && L3_TL) {
        uint8_t* wsb = (uint8_t*)p.ws;
        *(uint2*)(wsb + ((size_t)hr * NCL + ci) * 128 + q4 * 8) = ov;
        if (q4 == 0) dt1_st8(wsb + (size_t)16 * NCL * 128 + ((size_t)hr * NCL + ci) * 8, __float_as_uint(M), __float_as_uint(Ls));
      } else {
        *(uint2*)(dst + hr * 128 + q4 * 8) = ov;
        if (q4 == 0) *(float2*)(dst + 2048 + hr * 8) = make_float2(M, Ls);
      }
    }
    DBGX(if (dj && tid == 0) { dj[31] = clock64(); dbg[10] = gtime(); rk_ = atomicAdd((unsigned long long*)(p.dbg + (size_t)(DT2_DROW - 1) * 16), 1ull); })
    if (pw >= 0) return;   // dt2 PC: the producer warps are done (the reader below is warps 0-7)
    if (skr) {   // dt1 SK: fold output row skR from the NCL published partials (replaces l3m)
      constexpr uint32_t SN = 0xffffffffu;
      constexpr int KS = 5;   // 4 rows per warp instruction, at most 20 rows per warp (NCL <= 160, host-checked)
      const int w8 = warp, sub = lane >> 3, d8 = lane & 7;
      const int nqw = (NCL + 7) >> 3, q0 = w8 * nqw, nq = min(nqw, NCL - q0);
      uint8_t* const wsb = (uint8_t*)p.ws;
      uint8_t* const mlp = wsb + (size_t)16 * NCL * 128 + ((size_t)skR * NCL + q0 + lane) * 8;
      uint8_t* const dp = wsb + ((size_t)skR * NCL + q0 + sub) * 128 + d8 * 16;
#define BS1_L3K 512
      DBGX(long long* skt = p.dbg ? p.dbg + (size_t)(160 + skR) * 16 : nullptr;)
      DBGX(long long* skc = p.dbg ? p.dbg + (size_t)(480 + skR) * 16 : nullptr;)
      DBGX(if (skt && tid == 0) { skt[0] = gtime(); skc[0] = clock64(); })
      uint2 ml = make_uint2(0u, 0u);
      if (lane < nq) ml = dt1_ld8(mlp);
      float g0, g1, ivs;   // sigmoid(gate) and 1 / vscale (fast rcp, BF16-accurate), fixed in registers before the poll
      {
        const __nv_bfloat162 gv = *(const __nv_bfloat162*)&skg;
        g0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gv.x))); g1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gv.y)));
        ivs = __fdividef(1.f, skv);
        asm volatile("" : "+f"(g0), "+f"(g1), "+f"(ivs));
      }
      uint4 v[KS];
      for (int it = 0; it < (1 << 22); ++it) {   // (m, l) words first; bound: a lost word ends in NaN output, never a hang
        const bool ok = lane >= nq || (ml.x != SN && ml.y != SN);
        if (__all_sync(0xffffffffu, ok)) break;
        if (!ok) ml = dt1_ld8(mlp);
      }
      DBGX(if (skt && tid == 0) { skt[7] = gtime(); skc[1] = clock64(); })
      #pragma unroll
      for (int k = 0; k < KS; ++k) v[k] = (4 * k + sub < nq) ? dt1_ld16(dp + k * BS1_L3K) : make_uint4(0u, 0u, 0u, 0u);
      const float mq = lane < nq ? __uint_as_float(ml.x) : -1e30f, lq = lane < nq ? __uint_as_float(ml.y) : 0.f;
      float Mw = mq;
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) Mw = fmaxf(Mw, __shfl_xor_sync(0xffffffffu, Mw, o2));
      const float wl = lq > 0.f ? ex2(mq - Mw) * lq : 0.f;
      float Lw = wl;
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) Lw += __shfl_xor_sync(0xffffffffu, Lw, o2);
      float wq[KS];
      #pragma unroll
      for (int k = 0; k < KS; ++k) wq[k] = __shfl_sync(0xffffffffu, wl, 4 * k + sub);   // 0 past nq (lq 0)
      for (int it = 0; it < (1 << 22); ++it) {   // re-poll any row chunk still holding the sentinel
        uint32_t bad = 0u;
        #pragma unroll
        for (int k = 0; k < KS; ++k) bad |= (v[k].x == SN || v[k].y == SN || v[k].z == SN || v[k].w == SN) ? 1u << k : 0u;
        if (!__any_sync(0xffffffffu, bad != 0u)) break;
        #pragma unroll
        for (int k = 0; k < KS; ++k) if (bad & (1u << k)) v[k] = dt1_ld16(dp + k * BS1_L3K);
      }
      DBGX(if (skt && tid == 0) { skt[9] = gtime(); skc[3] = clock64(); })
      #pragma unroll
      for (int k = 0; k < KS; ++k) if (4 * k + sub < nq) dt1_st16(dp + k * BS1_L3K, SN);   // re-poison: each word has one reader
      if (lane < nq) dt1_st8(mlp, SN, SN);
      float acc[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = 0.f;
      #pragma unroll
      for (int k = 0; k < KS; ++k) {
        const uint32_t vv[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          const float2 f = __half22float2(*(const __half2*)&vv[u]);
          acc[2 * u] = fmaf(wq[k], f.x, acc[2 * u]); acc[2 * u + 1] = fmaf(wq[k], f.y, acc[2 * u + 1]);
        }
      }
      #pragma unroll
      for (int k = 0; k < 8; ++k) { acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 8); acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 16); }
      float* const sacc = (float*)(smem + C::RING);   // the ring is dead: every tile was consumed before the publish barrier
      float2* const sml = (float2*)(smem + C::RING + 8 * 64 * 4);
      if (sub == 0) { *(float4*)(sacc + w8 * 64 + 8 * d8) = make_float4(acc[0], acc[1], acc[2], acc[3]); *(float4*)(sacc + w8 * 64 + 8 * d8 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]); }
      if (lane == 0) sml[w8] = make_float2(Mw, Lw);
      DBGX(if (skc) { __syncwarp(); if (lane == 0) skc[4 + w8] = clock64(); })
      fk_nbar(1, L3_NC);
      DBGX(if (skt && tid == 0) { skt[8] = gtime(); skc[12] = clock64(); })
      if (w8 == 0) {   // combine the 8 warps; division-free RMSNorm x gate
        float2 mw[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) mw[w] = sml[w];
        float mg[4] = {mw[0].x, mw[1].x, mw[2].x, mw[3].x};
        #pragma unroll
        for (int w = 4; w < 8; ++w) mg[w & 3] = fmaxf(mg[w & 3], mw[w].x);
        const float Mg = fmaxf(fmaxf(mg[0], mg[1]), fmaxf(mg[2], mg[3]));
        float s0a[2] = {0.f, 0.f}, s1a[2] = {0.f, 0.f}, lg[2] = {0.f, 0.f};
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          const float c = mw[w].y > 0.f ? ex2(mw[w].x - Mg) : 0.f;
          const float2 sa = *(const float2*)(sacc + w * 64 + 2 * lane);
          s0a[w & 1] += c * sa.x; s1a[w & 1] += c * sa.y; lg[w & 1] += c * mw[w].y;
        }
        const float s0 = s0a[0] + s0a[1], s1 = s1a[0] + s1a[1], tq = (lg[0] + lg[1]) * ivs;
        float ss = s0 * s0 + s1 * s1;
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
        const float rs = rsqrtf(fmaf(ss, 1.f / 64.f, 1e-5f * tq * tq));
        *(__nv_bfloat162*)(p.out + skR * 64 + 2 * lane) = __floats2bfloat162_rn(s0 * rs * g0, s1 * rs * g1);
        DBGX(if (skt && tid == 0) skt[11] = gtime();)
        DBGX(if (skc) { __syncwarp(); if (lane == 0) skc[13] = clock64(); })
      }
    }
  }
  DBGX(if (dck) { fk_nbar(1, L3_NC); if (tid == 0) dck[11] = clock64(); })
  DBGX(if (dbg && tid == 0) dbg[6] = gtime();)
  DBGX(if (dj && tid == 0) dj[432] = (long long)rk_ + 1;)
}
#endif


#define L3M_PW ((136 + L3_MW - 1) / L3_MW)
#if N1_A
__global__ void __launch_bounds__(L3_MW * 32) l3m_kernel(Params p) {
  constexpr int NWM = L3_MW;
  __shared__ __align__(16) float sacc[NWM][64];
  __shared__ float2 sml[NWM];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, R = blockIdx.x;
  const int NP = p.flat, HQ = p.HQ, HKV = p.HKV;
  const uint8_t* base = (const uint8_t*)p.ws;
  DBGX(long long* tsb = p.dbg ? p.dbg + (size_t)(160 + R) * 16 : nullptr;)
  DBGX(if (tsb && tid == 0) tsb[0] = gtime();)
  DBGX(long long* mck = p.dbg ? p.dbg + (size_t)(480 + R) * 16 : nullptr;)   // dt1: clock64 stamps
  DBGX(if (mck && tid == 0) mck[0] = clock64();)
  const uint32_t gvb = __ldg((const unsigned int*)(p.qkv + (HQ + 2 * HKV) * 64 + R * 64) + lane);
  const float vscale = *p.v_scale;
  extern __shared__ __align__(128) uint8_t l3stg[];
  __shared__ __align__(8) uint64_t l3bar;
  const uint32_t mbar = smem_u32(&l3bar), sb = smem_u32(l3stg);
  if (tid == 0) {
    mb_init(mbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  DBGX(if (tsb && tid == 0) tsb[7] = gtime();)
  if (tid == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbar), "r"(NP * 136) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(sb), "l"(base + (size_t)R * NP * 128), "r"(NP * 128), "r"(mbar) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(sb + NP * 128), "l"(base + (size_t)16 * NP * 128 + (size_t)R * NP * 8), "r"(NP * 8), "r"(mbar) : "memory");
  }
  mb_waitp(mbar, 0);
  DBGX(if (tsb && tid == 0) tsb[9] = gtime();)
  DBGX(if (mck && tid == 0) mck[3] = clock64();)
  uint32_t ov[L3M_PW];
  float2 ml[L3M_PW];
  #pragma unroll
  for (int k = 0; k < L3M_PW; ++k) {
    const int q = warp + NWM * k;
    ov[k] = 0u; ml[k] = make_float2(-1e30f, 0.f);
    if (q < NP) { ov[k] = *(const uint32_t*)(l3stg + q * 128 + lane * 4); ml[k] = *(const float2*)(l3stg + NP * 128 + q * 8); }
  }
  float mt[4] = {ml[0].x, ml[1].x, ml[2].x, ml[3].x};
  #pragma unroll
  for (int k = 4; k < L3M_PW; ++k) mt[k & 3] = fmaxf(mt[k & 3], ml[k].x);
  const float M = fmaxf(fmaxf(mt[0], mt[1]), fmaxf(mt[2], mt[3]));
  float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f}, lw[4] = {0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int k = 0; k < L3M_PW; ++k) {
    const float w = ml[k].y > 0.f ? ex2(ml[k].x - M) * ml[k].y : 0.f;
    const float2 f = __half22float2(*(const __half2*)&ov[k]);
    lw[k & 3] += w; a0[k & 3] += w * f.x; a1[k & 3] += w * f.y;
  }
  sacc[warp][2 * lane] = (a0[0] + a0[1]) + (a0[2] + a0[3]); sacc[warp][2 * lane + 1] = (a1[0] + a1[1]) + (a1[2] + a1[3]);
  if (lane == 0) sml[warp] = make_float2(M, (lw[0] + lw[1]) + (lw[2] + lw[3]));
  DBGX(if (mck) { __syncwarp(); if (lane == 0) mck[4 + warp] = clock64(); })
  __syncthreads();
  DBGX(if (tsb && tid == 0) tsb[8] = gtime();)
  DBGX(if (mck && tid == 0) mck[12] = clock64();)
  if (warp == 0) {
    float2 mw[NWM];
    #pragma unroll
    for (int w = 0; w < NWM; ++w) mw[w] = sml[w];
    float mg[4] = {mw[0].x, mw[1].x, mw[2].x, mw[3].x};
    #pragma unroll
    for (int w = 4; w < NWM; ++w) mg[w & 3] = fmaxf(mg[w & 3], mw[w].x);
    const float Mg = fmaxf(fmaxf(mg[0], mg[1]), fmaxf(mg[2], mg[3]));
    float s0a[2] = {0.f, 0.f}, s1a[2] = {0.f, 0.f}, lg[2] = {0.f, 0.f};
    #pragma unroll
    for (int w = 0; w < NWM; ++w) {
      const float c = mw[w].y > 0.f ? ex2(mw[w].x - Mg) : 0.f;
      const float2 sa = *(const float2*)&sacc[w][2 * lane];
      s0a[w & 1] += c * sa.x; s1a[w & 1] += c * sa.y; lg[w & 1] += c * mw[w].y;
    }
    const float s0_ = s0a[0] + s0a[1], s1_ = s1a[0] + s1a[1];
    const float Lg = lg[0] + lg[1];
    const float inv = vscale / Lg;
    const float s0 = s0_ * inv, s1 = s1_ * inv;
    float ss = s0 * s0 + s1 * s1;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 gv = *(const __nv_bfloat162*)&gvb;
    const float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
    *(__nv_bfloat162*)(p.out + R * 64 + 2 * lane) = __floats2bfloat162_rn(s0 * rs * g0, s1 * rs * g1);
    DBGX(if (tsb && tid == 0) tsb[11] = gtime();)
    DBGX(if (mck) { __syncwarp(); if (lane == 0) mck[13] = clock64(); })
  }
}
#endif

#if N1_D
int64_t sk8b_clusters(int64_t cl) {
  cudaFuncSetAttribute(sk8b_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, Sk8bCfg::smem(4));
  cudaFuncSetAttribute(sk8b_kernel<false>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cl * 64, 1); cfg.blockDim = dim3(Sk8bCfg::NT); cfg.dynamicSmemBytes = Sk8bCfg::smem(4);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  int n = 0;
  cudaOccupancyMaxActiveClusters(&n, sk8b_kernel<false>, &cfg);
  return n;
}
#endif


#if N1_D
void attn_sk8b(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
               torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
               int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t cl,
               double qk_factor, double sm_scale, torch::Tensor dbg, int64_t ncl, torch::Tensor ws, torch::Tensor cnt) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = invf.numel() ? invf.data_ptr<float>() : nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = 8; p.flat = ncl; p.minch = 4;
  p.ws = ws.numel() ? ws.data_ptr<float>() : nullptr; p.cnt = cnt.data_ptr<int>();
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(sk8b_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, Sk8bCfg::smem(4));
               cudaFuncSetAttribute(sk8b_kernel<false>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
               cudaFuncSetAttribute(sk8b_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, I5_FUSE ? 2 * I5_HALFB : Sk8bCfg::smem(4)); init = true; }
  const bool sepm = SK8B_SEPM && cl == 1;
  p.amode = sepm ? 1 : 0;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * ncl * cl, HKV / 2); cfg.blockDim = dim3(Sk8bCfg::NT); cfg.dynamicSmemBytes = Sk8bCfg::smem(4);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = sepm ? 0 : 1;
  const bool fuse = I5_FUSE && SK8B_LEAN && sepm && page == 1 && !window && (ncl % 2) == 0;
  if (SK8B_LEAN && sepm && page == 1 && !window && (fuse || !I5_FUSE)) {
    if (fuse) { cfg.gridDim.x = (unsigned)(B * ncl / 2); cfg.blockDim = dim3(512); cfg.dynamicSmemBytes = 2 * I5_HALFB; }
    cudaLaunchKernelEx(&cfg, sk8b_kernel<true>, p);
  }
  else cudaLaunchKernelEx(&cfg, sk8b_kernel<false>, p);
  if (sepm) {
    cudaLaunchConfig_t c2 = {};
    c2.gridDim = dim3(128, B * (HKV / 2)); c2.blockDim = dim3(256); c2.dynamicSmemBytes = G4_SK8BM_EARLY ? ((int)ncl * 128 > G4_SK8BM_SMEM ? (int)ncl * 128 : G4_SK8BM_SMEM) : (int)ncl * 128;
    static bool init2 = false;
    if (!init2) { cudaFuncSetAttribute(sk8bm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, G4_SK8BM_EARLY ? G4_SK8BM_SMEM : 288 * 128); init2 = true; }
    c2.stream = cfg.stream;
    cudaLaunchAttribute a2[1];
    a2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a2[0].val.programmaticStreamSerializationAllowed = SK8B_PDL;
    c2.attrs = a2; c2.numAttrs = 1;
    Params pm = p; pm.L_ = 8; pm.sm_scale = SK8B_H && SK8B_VALU ? 256.f : 1.f;
    if (fuse) pm.flat = (int)ncl / 2;
    cudaLaunchKernelEx(&c2, sk8bm_kernel, pm);
  }
}
#endif


template <int NW, int Q1V = 0>
__global__ void __launch_bounds__(NW * 32 + ((WB1_TW && NW == 4) ? 32 : 0), (NW == 4 ? ((P2_D & 32) ? P2_MINB : 4) : N1_SL1MB)) sl1_kernel(Params p) {
  constexpr int Q1VV = Q1V;
  constexpr int NT = NW * 32;
  constexpr int HS = NW / 4, NB = 4;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  constexpr bool J1F = NW == 4 || (J5_CL16 && NW == 8);
  constexpr bool J1V2 = (J1_FRONT & 12) == 12 && NW == 4;
  constexpr bool P2H = (P2_D & 96) && NW == 4 && J1F && !SL4_DIRECT_FOR(NW);
  constexpr bool P2Q = (P2_D & 64) && P2H;
  constexpr int P2NG = P2Q ? 2 : 4;
  constexpr bool P2NT = (P2_D & 1024) && P2H;
  constexpr bool P2VS = (P2_D & 256) && P2H;
  constexpr bool P2LQ = (P2_D & 8) && NW == 4;
  constexpr bool J1CW = (J1_FRONT & 2) && NW == 4 && (!SL4_DIRECT_FOR(NW) || (P2_D & 2));
  constexpr bool Q1W = (((Q1_O & 1) && !(Q1_O & 128)) || ((Q1_O & 128) && Q1VV == 1)) && P2Q && P2NT && NW == 4 && J1F && J1_OWN4;
  const bool q1w = Q1W && (!(Q1_O & 64) || p.B > Q1_WB);
  constexpr bool Q1E = (Q1_O & 8) && P2H;
  constexpr bool Q1C = (Q1_O & 16) && P2Q && P2NT && NW == 4 && J1F && J1_OWN4 && !Q1W;
  constexpr bool J1LD = (J1_FRONT & 16) && NW == 4;
  const int CL = J1F ? 16 : (int)cl_size(), rk = cl_rank();
  constexpr bool C1H = C1_ON && NW == 8 && J1F;
  constexpr bool C1S = C1H && (C1_X & 1), C1D = C1H && (C1_X & 2), C1U = C1H && (C1_X & 4);   // c1: cluster per (request, kv head): blockIdx.y = kv head, 16 tokens per warp, 64 B half rows
#if PE1_S8CI || PE1_S4CI
  constexpr bool PE1CI = (C1H && PE1_S8CI) || (NW == 4 && J1F && PE1_S4CI);   // pe1 CI: 16-CTA clusters along x (host-checked)
  const int b = PE1CI ? (int)(blockIdx.x >> 4) : J1F ? (int)vs3_clid() : blockIdx.x / CL, grp = C1H ? (int)(blockIdx.y >> 1) : blockIdx.y;
#else
  const int b = J1F ? (int)vs3_clid() : blockIdx.x / CL, grp = C1H ? (int)(blockIdx.y >> 1) : blockIdx.y;
#endif
  constexpr bool L8SE = L8_SEPI && NW == 8 && J1F;
  constexpr bool L8W1 = L8_WARM1 && NW == 8 && J1F;
  constexpr bool OF8O = OF8_OF && C1H && L8SE && C1U && C1D, OF8S = OF8_ST && C1H && L8SE;   // of8: HMMA owner fold, lab stamps
  unsigned long long of8t[20];
  long long of8g0 = 0;
  PE1_DECL((NW == 8 && C1H) || (NW == 4 && P2Q))   // pe1: front stamps (lab only)
  if constexpr (OF8S) {
    #pragma unroll
    for (int q = 0; q < 20; ++q) of8t[q] = 0ull;
    of8t[0] = of8_ck(0u);
    if (warp == 0) of8g0 = gtime();
  }
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const int blk = C1H ? warp : warp & 3, hsel = C1H ? (int)(blockIdx.y & 1) : HS == 2 ? (warp >> 2) : 0;
  uint8_t* wb = C1H ? smem + blk * 4096 : smem + blk * 8192;
  uint8_t* qs = smem + NB * 8192;
  float* slots = (float*)(qs + 2048);
  float* red = (float*)smem;
  const int RPR = 16 / CL;
  constexpr bool DIRECT = SL4_DIRECT_FOR(NW);
  uint8_t* dO = qs + 2048;
  float* dML = (float*)(qs + 2048 + 8192);
  constexpr int EXPB = 64 * 136;
  const uint32_t mbar = smem_u32(qs + 2048 + (DIRECT ? 8704 : 16 * 68 * 4));
  constexpr bool WB1S = (WB1_ST & 1) && P2Q && NW == 4, WB1T = WB1_TW && WB1S;   // wb1: stamps, timing warp
  constexpr bool WB1NO = (WB1_ABL & 2) && P2Q && NW == 4, WB1RV = (WB1_ABL & 4) && P2Q && NW == 4;
  constexpr bool WB1E = WB1_E && P2Q && NW == 4, WB1LG = WB1_LG && P2Q && NW == 4;   // wb1: e4m3-code softmax, lean gather
  constexpr bool WB1O = WB1_OF && P2Q && P2NT && J1F && J1_OWN4 && NW == 4 && !Q1W && !Q1C;   // wb1: one-warp HMMA owner fold
  constexpr bool WB1NP = (WB1_ABL & 9) && P2Q && NW == 4, WB1NS = (WB1_ABL & 17) && P2Q && NW == 4, WB1NX = (WB1_ABL & 33) && P2Q && NW == 4;
  uint32_t wbt[15];                                       // wb1 / wb2 lab stamps (11-14: per-group waits)
  long long wbg0 = 0;
  if constexpr (WB1S) { wbt[0] = wb1_ck(0u); for (int q = 1; q < 15; ++q) wbt[q] = wbt[0]; if constexpr (!WB1T) if (warp == 0) wbg0 = gtime(); }
  if constexpr (WB1T) if (warp == 4) {                   // wb1: timing warp: landing of each 32-row K / V group
    const long long gt0 = gtime();
    cl_arrive_relaxed();
    const uint32_t mb0 = smem_u32(smem + 4 * 8192 + 6416);   // = p2mb
    if (lane < 12) mb_init(mb0 + 32 * (lane / 3) + 8 * (lane % 3), 32);
    asm volatile("bar.arrive 1, 160;\n" ::: "memory");
    uint32_t cl_ = 0;
    if (lane < 8) {
      const uint32_t bar_ = mb0 + 32 * (lane & 3) + 8 * (lane >> 2);
      for (;;) { const uint32_t ok = wb1_test(bar_); cl_ = wb1_ck(ok); if (ok) break; __nanosleep(WB1_NS); }
    }
    __syncwarp();
    const long long ga = gtime(); long long gb; uint32_t cb_;
    do { __nanosleep(20); gb = gtime(); cb_ = wb1_ck(0u); } while (gb == ga);
    if (p.dbg) {
      long long* d_ = p.dbg + 131072 + ((size_t)blockIdx.x * 5 + 4) * 16;
      if (lane < 8) d_[lane] = (long long)cl_;
      if (lane == 8) { unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); d_[8] = (long long)wbt[0]; d_[9] = sm_; d_[10] = gt0; d_[12] = gb; d_[13] = (long long)cb_; }
    }
    return;
  }
  CUSCOPE_INIT();
  CUSCOPE_BEGIN(1);
  STAMP(0);
  DBGX(if (p.dbg && tid == 0) { unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 15] = sm_ + 1; })
  DBGX(__shared__ unsigned long long p2dv[3]; if (tid == 0) { p2dv[0] = 0; p2dv[1] = 0; p2dv[2] = 0; })
  const int seq = J1LD ? j1_ldg(p.seq_lens + b) : __ldg(p.seq_lens + b);
  if (tid == 0) {
    mb_init(mbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbar), "r"(((P2_ABL & 2) && NW == 4) ? 0 : DIRECT ? EXPB : P2H ? (P2Q ? 32 : 16) * 136 : C1H ? 16 * 136 : CL * RPR * 66 * 4) : "memory");
  }
  cl_arrive_relaxed();
  const __nv_bfloat16* qrow = p.qkv + (size_t)b * qkvW;
  uint4 xq = make_uint4(0, 0, 0, 0);
  constexpr bool SL1Q = L8_SL1Q && NW == 8;
  if (SL1Q) { const uint2 x2 = __ldg((const uint2*)(qrow + (grp * 16 + (tid >> 4)) * 64 + 4 * (tid & 15))); xq.x = x2.x; xq.y = x2.y; }
  else if (tid < 128) xq = __ldg((const uint4*)(qrow + (grp * 16 + (tid >> 3)) * 64 + 8 * (tid & 7)));
  const int kvr = lane >> 3, kvc = lane & 7;
  const uint4 xkv = __ldg((const uint4*)(qrow + ((kvr < 2 ? HQ : HQ + HKV) + grp * 2 + (kvr & 1)) * 64 + 8 * kvc));
  __nv_bfloat162 gv = __floats2bfloat162_rn(0.f, 0.f);
  if (warp < RPR) gv = *(const __nv_bfloat162*)(qrow + (HQ + 2 * HKV) * 64 + (grp * 16 + (C1H ? hsel * 8 + (rk & 7) : rk * RPR + warp)) * 64 + (OF8O ? 2 * lane : L8SE ? 4 * (lane & 15) + 2 * (lane >> 4) : Q1C ? 32 * (lane >> 4) + 4 * (lane & 7) + 2 * ((lane >> 3) & 1) : WB1O ? 16 * (lane & 3) + 2 * (lane >> 2) : 2 * lane));
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const int64_t crow = __ldg(p.cache_loc + b);
  float4 ifq = make_float4(0.f, 0.f, 0.f, 0.f);
  if (p.inv_freq) ifq = __ldg((const float4*)(p.inv_freq + 4 * (lane & 7)));
  float2 ifq2 = make_float2(0.f, 0.f);
  if (SL1Q && p.inv_freq) ifq2 = __ldg((const float2*)(p.inv_freq + 2 * (tid & 15)));
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  PE1T(1, seq);
  const int lo_pos = p.window ? max(0, seq - (p.window - 1)) : 0;
  const int T = seq - lo_pos + 1;
  const int TPC = NB * 32;
  const int wtok0 = C1H ? rk * TPC + blk * 16 : rk * TPC + blk * 32;
  const int nt = max(0, min(C1H ? 16 : 32, T - wtok0));
  const int myl = C1H ? (lane & 15) : lane;
  const int my_i = wtok0 + myl, my_pos = lo_pos + my_i;
  const bool my_valid = myl < nt, my_new = my_valid && my_pos == seq;
  int my_row = 0;
  if (my_valid && !my_new) {
    const int* pa = p.page_table + (size_t)b * p.pts + (p.page == 1 ? my_pos : my_pos / p.page);
    const int e = J1LD ? j1_ldg(pa) : __ldg(pa);
    my_row = p.page == 1 ? e : e * p.page + my_pos % p.page;
  }
  PE1T(2, my_pos);
  STAMP(1);
  CUSCOPE_END(1);
  CUSCOPE_BEGIN(2);
  if constexpr (SL1Q) {
    float x[4];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xq;
    #pragma unroll
    for (int q = 0; q < 2; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4); ss += __shfl_xor_sync(0xffffffff, ss, 8);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * sl2;
    #pragma unroll
    for (int q = 0; q < 4; ++q) x[q] *= rs;
    if (p.inv_freq) {
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float ang = __fmul_rn((float)seq, q == 0 ? ifq2.x : ifq2.y);
        float sn, cs; t8_sc(ang, &sn, &cs);
        const float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
        x[2 * q] = y0; x[2 * q + 1] = y1;
      }
    }
    *(uint2*)(qs + (((tid >> 4) * 64) + 4 * (tid & 15)) * 2) = make_uint2(h2pack(x[0], x[1]), h2pack(x[2], x[3]));
  } else
  {
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xq;
    #pragma unroll
    for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    if (tid < 128) {
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * sl2;
      #pragma unroll
      for (int q = 0; q < 8; ++q) x[q] *= rs;
      if (p.inv_freq) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float ang = __fmul_rn((float)seq, (q == 0 ? ifq.x : q == 1 ? ifq.y : q == 2 ? ifq.z : ifq.w));
          float sn, cs; t8_sc(ang, &sn, &cs);
          const float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
          x[2 * q] = y0; x[2 * q + 1] = y1;
        }
      }
      const int hl = tid >> 3;
      *(uint4*)(qs + ((hl * 64) + 8 * (tid & 7)) * 2) = make_uint4(h2pack(x[0], x[1]), h2pack(x[2], x[3]), h2pack(x[4], x[5]), h2pack(x[6], x[7]));
    }
  }
  CUSCOPE_END(2);
  CUSCOPE_BEGIN(3);
  PE1T(3, 0u);
  PE1T(4, my_row);
  const uint32_t p2mb = smem_u32(qs + 6416);
  if constexpr (WB1S) wbt[1] = wb1_ck((uint32_t)my_row);
  if constexpr (WB1T) asm volatile("bar.sync 1, 160;\n" ::: "memory"); else
  if constexpr (P2H) { if (lane < 3) mb_init(p2mb + 32 * blk + 8 * lane, 32); __syncwarp(); }
  {
    const uint8_t* kbase = p.kc + grp * 128;
    const uint8_t* vbase = p.vc + grp * 128;
    const int ch = lane & 7;
    if constexpr (C1H) {                                  // c1: 16 rows x 64 B (this head) of K and V, 4 lanes per row
      const int c4 = lane & 3;
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int r = (lane >> 2) + 8 * q;
        const int row = __shfl_sync(0xffffffff, my_row, r);
        const bool isnew = __shfl_sync(0xffffffff, (int)my_new, r);
        const size_t off = (size_t)row * rowB + hsel * 64 + c4 * 16;
        if (!isnew) { cp16(smem_u32(wb + swz64(r, c4)), kbase + off, r < nt); cp16(smem_u32(wb + 2048 + swz64(r, c4)), vbase + off, r < nt); }
      }
      cp_commit();
    } else if constexpr (HS == 1 && ((J1_FRONT & 4) || WB1LG)) {
      const int r0 = lane >> 3;
      const int rnew = seq - lo_pos - wtok0;
      const uint32_t sw0 = smem_u32(wb) + r0 * 128 + ((ch ^ r0) << 4), sw1 = smem_u32(wb) + (r0 + 4) * 128 + ((ch ^ (r0 + 4)) << 4);
      const uint8_t* kb = kbase + ch * 16;
      const uint8_t* vb = vbase + ch * 16;
      uint32_t rows[8];
      #pragma unroll
      for (int q = 0; q < 8; ++q) rows[q] = (uint32_t)__shfl_sync(0xffffffff, my_row, r0 + 4 * q);
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int r = r0 + 4 * q;
        if (r != rnew) cp16(((q & 1) ? sw1 : sw0) + (q >> 1) * 1024, kb + (uint64_t)rows[q] * (uint32_t)rowB, r < nt);
      }
      cp_commit();
      if constexpr (WB1LG) cp_mb_arrive(p2mb + 32 * blk);
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int r = r0 + 4 * q;
        if (r != rnew) cp16(((q & 1) ? sw1 : sw0) + (q >> 1) * 1024 + 4096, vb + (uint64_t)rows[q] * (uint32_t)rowB, r < nt);
        if ((J1_FRONT & 8) && q == 3) cp_commit();
      }
      cp_commit();
      if constexpr (WB1LG) cp_mb_arrive(p2mb + 32 * blk + 8);
      if constexpr (WB1S && WB1LG) wbt[2] = wb1_ck(0u);
    } else if constexpr (HS == 1) {
    #pragma unroll
    for (int q = 0; q < 8 / HS; ++q) {
      const int r = (lane >> 3) + 4 * (q + hsel * (8 / HS));
      const int row = __shfl_sync(0xffffffff, my_row, r);
      const bool isnew = __shfl_sync(0xffffffff, (int)my_new, r);
      if (!isnew) cp16(smem_u32(wb + swz(r, ch)), kbase + (size_t)row * rowB + ch * 16, r < nt);
    }
    cp_commit();
    if constexpr (P2H) cp_mb_arrive(p2mb + 32 * blk);
    #pragma unroll
    for (int q = 0; q < 8 / HS; ++q) {
      const int r = (lane >> 3) + 4 * (q + hsel * (8 / HS));
      const int row = __shfl_sync(0xffffffff, my_row, r);
      const bool isnew = __shfl_sync(0xffffffff, (int)my_new, r);
      if (!isnew) cp16(smem_u32(wb + 4096 + swz(r, ch)), vbase + (size_t)row * rowB + ch * 16, r < nt);
      if constexpr (P2VS) if (q == 3) cp_mb_arrive(p2mb + 32 * blk + 8);
    }
    cp_commit();
    if constexpr (P2H) cp_mb_arrive(p2mb + 32 * blk + (P2VS ? 16 : 8));
    if constexpr (WB1S) wbt[2] = wb1_ck(0u);
    } else if (L8_SL1G && NW == 8) {
    if (hsel == 1) {
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int r = (lane >> 3) + 4 * q;
        const int row = __shfl_sync(0xffffffff, my_row, r);
        const bool isnew = __shfl_sync(0xffffffff, (int)my_new, r);
        const bool v = r < nt;
        const size_t off = (size_t)row * rowB + ch * 16;
        if (!isnew) {
          cp16(smem_u32(wb + swz(r, ch)), kbase + off, v);
          cp16(smem_u32(wb + 4096 + swz(r, ch)), vbase + off, v);
        }
      }
    }
    cp_commit();
    } else {
    #pragma unroll
    for (int q = 0; q < 8 / HS; ++q) {
      const int r = (lane >> 3) + 4 * (q + hsel * (8 / HS));
      const int row = __shfl_sync(0xffffffff, my_row, r);
      const bool isnew = __shfl_sync(0xffffffff, (int)my_new, r);
      const bool v = r < nt;
      const size_t off = (size_t)row * rowB + ch * 16;
      if (!isnew) {
        cp16(smem_u32(wb + swz(r, ch)), kbase + off, v);
        cp16(smem_u32(wb + 4096 + swz(r, ch)), vbase + off, v);
      }
    }
    cp_commit();
    }
  }
  STAMP(2);
  PE1T(5, 0u);
  CUSCOPE_END(3);
  CUSCOPE_BEGIN(4);
  const unsigned newmask = __ballot_sync(0xffffffff, my_new);
  if (newmask && (C1H || hsel == 0)) {
    const int nr = __ffs(newmask) - 1;
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xkv;
    #pragma unroll
    for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    if (kvr < 2) {
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 8; ++q) x[q] *= rs;
      if (p.inv_freq) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float ang = __fmul_rn((float)seq, (q == 0 ? ifq.x : q == 1 ? ifq.y : q == 2 ? ifq.z : ifq.w));
          float sn, cs; t8_sc(ang, &sn, &cs);
          const float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
          x[2 * q] = y0; x[2 * q + 1] = y1;
        }
      }
    }
    const float sc = 1.f / (kvr < 2 ? kscale : vscale);
    const uint2 v8 = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
    const int byte = (kvr & 1) * 64 + 8 * kvc;
    if constexpr (C1H) {                                  // c1: this cluster's head only (the other head's cluster writes its half)
      if ((kvr & 1) == hsel) {
        *(uint2*)(wb + (kvr < 2 ? 0 : 2048) + swz64(nr, kvc >> 1) + 8 * (kvc & 1)) = v8;
        *(uint2*)((kvr < 2 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + (kvr & 1)) * 64 + 8 * kvc) = v8;
      }
    } else {
    *(uint2*)(wb + (kvr < 2 ? 0 : 4096) + swz(nr, byte >> 4) + (byte & 15)) = v8;
    *(uint2*)((kvr < 2 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + (kvr & 1)) * 64 + 8 * kvc) = v8;
    }
  }
  if constexpr (WB1T) asm volatile("bar.sync 0, 128;\n" ::: "memory"); else
  __syncthreads();
  PE1T(8, 0u);

  float g0e = 0.f, g1e = 0.f, ivse = 0.f;
#if SG1_SL8 & 4
  if constexpr (NW == 8 && C1H) {   // sg1: gates + 1/vscale at the front, under the KV wait
    g0e = SG1_SIG(__bfloat162float(gv.x)); g1e = SG1_SIG(__bfloat162float(gv.y)); ivse = s4_rcp(vscale);
    asm volatile("" : "+f"(g0e), "+f"(g1e), "+f"(ivse));
  }
#endif
  if constexpr (Q1E) {
    g0e = 1.f / (1.f + __expf(-__bfloat162float(gv.x))); g1e = 1.f / (1.f + __expf(-__bfloat162float(gv.y))); ivse = 1.f / vscale;
    asm volatile("" : "+f"(g0e), "+f"(g1e), "+f"(ivse));
  }
  if constexpr (P2H) {
  cl_wait();
  PE1T(9, 0u);
  if constexpr (WB1S) wbt[3] = wb1_ck(0u);
  uint8_t* hO = qs + 2048;
  float* hML = (float*)(qs + (P2Q ? 6144 : 4096));
  if (P2Q || warp < 2) {
    const int h = P2Q ? (warp & 1) : warp;
    uint32_t qh_[4][2];
    {
      const uint8_t* qh = qs + (h * 8 + g) * 128;
      #pragma unroll
      for (int c = 0; c < 4; ++c) { qh_[c][0] = *(const uint32_t*)(qh + (16 * c + 4 * t) * 2); qh_[c][1] = *(const uint32_t*)(qh + (16 * c + 4 * t + 2) * 2); }
    }
#if ID4_ON
    constexpr bool ID4H = ID4_H1 && P2Q && NW == 4, ID4A = ID4_AD && P2Q && NW == 4, ID4M = ID4_MK && P2Q && NW == 4 && (ID4_MK == 1 || WB1E);   // id4 (sl1<4> only; MK 2 needs WB1E)
    uint32_t id4k[P2NG][2], id4b[P2NG];                  // id4 AD: ldmatrix address of group i, half hf (st 0, K: st 1 +0x800, V +0x1000); its mbarriers
    if constexpr (ID4A) {                                 // row & 7 == lane & 7 for both st; chunk h * 4 + 2 hf + (lane >> 4): hf = 1 is offset ^ 32
      const uint32_t o0 = (uint32_t)swz(((lane >> 3) & 1) * 8 + (lane & 7), h * 4 + (lane >> 4)), sb = smem_u32(smem);
      #pragma unroll
      for (int i = 0; i < P2NG; ++i) { const int w = warp ^ i; id4k[i][0] = sb + w * 8192 + o0; id4k[i][1] = sb + w * 8192 + (o0 ^ 32u); id4b[i] = p2mb + 32 * w; }
    }
    constexpr bool ID4P = ID4_PH && P2Q && NW == 4 && WB1O;
    uint32_t id4q[3];                                     // id4 PH: row chunk slot (OF swizzle), (m, l) slot, first owner
    if constexpr (ID4P) {
      const int sq = 2 * rk + (warp >> 1);
      id4q[0] = smem_u32(hO + sq * 128 + 16 * (g ^ (sq & 7))); id4q[1] = smem_u32(hML + 2 * sq); id4q[2] = (uint32_t)(h * 8 + 2 * t);
      asm volatile("" : "+r"(id4q[0]), "+r"(id4q[1]), "+r"(id4q[2]));
    }
#endif
#if ID5_ON
    constexpr bool ID5S = ID5_PS && P2Q && NW == 4 && WB1O;   // id5 PS: this thread's push addresses, 32 B at qs + 6544 + 32 tid
    const uint32_t id5a = smem_u32(qs + 6544) + (uint32_t)ID5_SB * (uint32_t)tid;
    if constexpr (ID5S) {
      const int sq = 2 * rk + (warp >> 1);
      const uint32_t own = (uint32_t)(h * 8 + 2 * t);
      const uint32_t lo = smem_u32(hO + sq * 128 + 16 * (g ^ (sq & 7))), lm = smem_u32(hML + 2 * sq);
      const uint32_t b0 = mapa(mbar, own), b1 = mapa(mbar, own + 1u);
      asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(id5a), "r"(mapa(lo, own)), "r"(b0), "r"(mapa(lo, own + 1u)), "r"(b1) : "memory");
      asm volatile("st.shared.v4.u32 [%0+16], {%1, %2, %3, %4};\n" :: "r"(id5a), "r"(mapa(lm, own)), "r"(b0), "r"(mapa(lm, own + 1u)), "r"(b1) : "memory");
    }
    if constexpr (ID5_GA && ID4A) {                       // id5 GA: group 0 hf 1, group 1 hf 0 / 1 ldmatrix bases and group 1's mbarrier via the stash
      constexpr int GO = ID5_PS ? 32 : 0;
      asm volatile("st.shared.v4.u32 [%0+%5], {%1, %2, %3, %4};\n" :: "r"(id5a), "r"(id4k[0][1]), "r"(id4k[1][0]), "r"(id4k[1][1]), "r"(id4b[1]), "n"(GO) : "memory");
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4+%5];\n" : "=r"(id4k[0][1]), "=r"(id4k[1][0]), "=r"(id4k[1][1]), "=r"(id4b[1]) : "r"(id5a), "n"(GO) : "memory");
    }
#endif
    const int mi = lane >> 3;
    float s4[P2NG][2][4];
    #pragma unroll
    for (int i = 0; i < P2NG; ++i) {
      const int w = P2Q ? (warp ^ i) : i < 2 ? (h ^ i) : i;
#if ID4_ON
      if constexpr (ID4A) id4_waitp<0>(id4b[i]); else
#endif
      mb_waitp(p2mb + 32 * w, 0);
      if constexpr (WB1S) if (i < 2) wbt[11 + i] = wb1_ck(0u);
      const uint8_t* wbw = smem + w * 8192;
      const int ntw = max(0, min(32, T - (rk * TPC + 32 * w)));
      #pragma unroll
      for (int st = 0; st < 2; ++st) s4[i][st][0] = s4[i][st][1] = s4[i][st][2] = s4[i][st][3] = 0.f;
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        if constexpr (WB1NS) continue;
        uint32_t r[2][4];
#if ID4_ON
        if constexpr (ID4A) { id4_ldsm4<0>(id4k[i][hf], r[0][0], r[0][1], r[0][2], r[0][3]); id4_ldsm4<2048>(id4k[i][hf], r[1][0], r[1][1], r[1][2], r[1][3]); } else
#endif
        #pragma unroll
        for (int st = 0; st < 2; ++st)
          ldsm4(smem_u32(wbw + swz(st * 16 + (mi & 1) * 8 + (lane & 7), h * 4 + 2 * hf + (mi >> 1))), r[st][0], r[st][1], r[st][2], r[st][3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc)
          #pragma unroll
          for (int st = 0; st < 2; ++st) {
#if ID4_ON
            if constexpr (ID4H) {
              uint32_t a[4] = {up_lo1(r[st][2 * cc]), up_lo1(r[st][2 * cc + 1]), up_hi1(r[st][2 * cc]), up_hi1(r[st][2 * cc + 1])};
              mma16(s4[i][st], a, qh_[2 * hf + cc][0], qh_[2 * hf + cc][1]);
              continue;
            }
#endif
            uint32_t a[4] = {up_lo(r[st][2 * cc]), up_lo(r[st][2 * cc + 1]), up_hi(r[st][2 * cc]), up_hi(r[st][2 * cc + 1])};
            mma16(s4[i][st], a, qh_[2 * hf + cc][0], qh_[2 * hf + cc][1]);
          }
      }
#if ID4_ON
      if constexpr (ID4M) continue;
#endif
      #pragma unroll
      for (int st = 0; st < 2; ++st)
        #pragma unroll
        for (int e = 0; e < 4; ++e) { const int r = st * 16 + g + ((e >> 1) << 3); if (r >= ntw) s4[i][st][e] = -INFINITY; }
    }
#if ID4_ON
    if constexpr (ID4M && ID4_MK == 1) {                  // id4 MK: groups warp, warp ^ 1 are both full iff T covers group (warp | 1)
      if (T - rk * TPC < 32 * ((warp | 1) + 1)) {
        #pragma unroll
        for (int i = 0; i < P2NG; ++i) {
          const int ntw = max(0, min(32, T - (rk * TPC + 32 * (warp ^ i))));
          #pragma unroll
          for (int st = 0; st < 2; ++st)
            #pragma unroll
            for (int e = 0; e < 4; ++e) { const int r = st * 16 + g + ((e >> 1) << 3); if (r >= ntw) s4[i][st][e] = -INFINITY; }
        }
      }
    }
#endif
    if constexpr (WB1S) wbt[4] = wb1_ck(__float_as_uint(s4[P2NG - 1][1][3]));
    float m0 = -1e30f, m1 = -1e30f;
    uint32_t pb4[P2NG][2][2];
    float l0 = 0.f, l1 = 0.f;
#if WB1_E
    if constexpr (WB1E) {                                 // wb1 E: P as e4m3 codes (f16 bits n << 7), exact packed max
      uint32_t xf[4 * P2NG];
      #pragma unroll
      for (int i = 0; i < P2NG; ++i)
        #pragma unroll
        for (int st = 0; st < 2; ++st) { xf[4 * i + 2 * st] = h2pack(s4[i][st][0], s4[i][st][1]); xf[4 * i + 2 * st + 1] = h2pack(s4[i][st][2], s4[i][st][3]); }
      if constexpr (ID4M && ID4_MK == 2) {               // id4 MK 2: mask the packed pairs (token row st * 16 + g + 8 e2) of a partial group
        if (T - rk * TPC < 32 * ((warp | 1) + 1)) {
          #pragma unroll
          for (int i = 0; i < P2NG; ++i) {
            const int ntw = max(0, min(32, T - (rk * TPC + 32 * (warp ^ i))));
            #pragma unroll
            for (int st = 0; st < 2; ++st)
              #pragma unroll
              for (int e2 = 0; e2 < 2; ++e2) if (st * 16 + g + 8 * e2 >= ntw) xf[4 * i + 2 * st + e2] = 0xfc00fc00u;
          }
        }
      }
      wb1_codes<4 * P2NG>(xf, m0, m1);
      #pragma unroll
      for (int i = 0; i < P2NG; ++i)
        #pragma unroll
        for (int st = 0; st < 2; ++st) { pb4[i][st][0] = xf[4 * i + 2 * st]; pb4[i][st][1] = xf[4 * i + 2 * st + 1]; }
    } else
#endif
    {
    if constexpr (WB1NX) { m0 = m1 = 0.f; } else {
    #pragma unroll
    for (int i = 0; i < P2NG; ++i)
      #pragma unroll
      for (int st = 0; st < 2; ++st) { m0 = fmaxf(m0, fmaxf(s4[i][st][0], s4[i][st][2])); m1 = fmaxf(m1, fmaxf(s4[i][st][1], s4[i][st][3])); }
    #pragma unroll
    for (int o2 = 4; o2 < 32; o2 <<= 1) { m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, o2)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, o2)); }
    }
    #pragma unroll
    for (int i = 0; i < P2NG; ++i)
      #pragma unroll
      for (int st = 0; st < 2; ++st) {
        const float e0 = WB1NX ? s4[i][st][0] : ex2(s4[i][st][0] - m0), e1 = WB1NX ? s4[i][st][1] : ex2(s4[i][st][1] - m1),
                    e2 = WB1NX ? s4[i][st][2] : ex2(s4[i][st][2] - m0), e3 = WB1NX ? s4[i][st][3] : ex2(s4[i][st][3] - m1);
        if constexpr (!WB1NX) { l0 += e0 + e2; l1 += e1 + e3; }
        pb4[i][st][0] = movt(h2pack(e0, e1)); pb4[i][st][1] = movt(h2pack(e2, e3));
      }
    if constexpr (WB1NX) { l0 = l1 = 32.f; } else {
    #pragma unroll
    for (int o2 = 4; o2 < 32; o2 <<= 1) { l0 += __shfl_xor_sync(0xffffffff, l0, o2); l1 += __shfl_xor_sync(0xffffffff, l1, o2); }
    }
    }
    if constexpr (WB1S) wbt[5] = wb1_ck(pb4[P2NG - 1][1][1]);
    float oh[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) oh[i][0] = oh[i][1] = oh[i][2] = oh[i][3] = 0.f;
    #pragma unroll
    for (int i = 0; i < P2NG; ++i) {
      const int w = P2Q ? (warp ^ i) : i < 2 ? (h ^ i) : i;
      const uint8_t* wbw = smem + w * 8192;
      if constexpr (P2VS) {
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
          mb_waitp(p2mb + 32 * w + 8 + 8 * st, 0);
          #pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            uint32_t r[4];
            ldsm4t(smem_u32(wbw + 4096 + swz(st * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), h * 4 + 2 * hf + (lane >> 4))), r[0], r[1], r[2], r[3]);
            #pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
              const uint32_t e0 = __byte_perm(r[2 * cc], 0, 0x3120), e1 = __byte_perm(r[2 * cc + 1], 0, 0x3120);
              uint32_t a[4] = {up_lo(e0), up_hi(e0), up_lo(e1), up_hi(e1)};
              mma16(oh[2 * hf + cc], a, pb4[i][st][0], pb4[i][st][1]);
            }
          }
        }
        continue;
      }
      if constexpr ((P2_D & 128) != 0)
        asm volatile("{\n.reg .pred P;\nP2S%=:\nmbarrier.test_wait.parity.shared.b64 P, [%0], 0;\n@!P bra P2S%=;\n}\n" :: "r"(p2mb + 32 * w + 8) : "memory");
      else
#if ID4_ON
      if constexpr (ID4A) id4_waitp<8>(id4b[i]); else
#endif
      mb_waitp(p2mb + 32 * w + 8, 0);
      if constexpr (WB1S) if (i == P2NG - 1) wbt[6] = wb1_ck(0u);
      if constexpr (WB1S) if (i == 0) wbt[13] = wb1_ck(0u);
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        if constexpr (WB1NP) continue;
        uint32_t r[2][4];
#if ID4_ON
        if constexpr (ID4A) { id4_ldsm4t<4096>(id4k[i][hf], r[0][0], r[0][1], r[0][2], r[0][3]); id4_ldsm4t<6144>(id4k[i][hf], r[1][0], r[1][1], r[1][2], r[1][3]); } else
#endif
        #pragma unroll
        for (int st = 0; st < 2; ++st)
          ldsm4t(smem_u32(wbw + 4096 + swz(st * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), h * 4 + 2 * hf + (lane >> 4))), r[st][0], r[st][1], r[st][2], r[st][3]);
        #pragma unroll
        for (int st = 0; st < 2; ++st)
          #pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            const uint32_t e0 = __byte_perm(r[st][2 * cc], 0, 0x3120), e1 = __byte_perm(r[st][2 * cc + 1], 0, 0x3120);
#if ID4_ON
            if constexpr (ID4H) {
              uint32_t a[4] = {up_lo1(e0), up_hi1(e0), up_lo1(e1), up_hi1(e1)};
              mma16(oh[2 * hf + cc], a, pb4[i][st][0], pb4[i][st][1]);
              continue;
            }
#endif
            uint32_t a[4] = {up_lo(e0), up_hi(e0), up_lo(e1), up_hi(e1)};
            if constexpr (WB1RV) { a[0] = r[st][2 * cc]; a[1] = r[st][2 * cc] >> 8; a[2] = r[st][2 * cc + 1]; a[3] = r[st][2 * cc + 1] >> 8; }
            mma16(oh[2 * hf + cc], a, pb4[i][st][0], pb4[i][st][1]);
          }
      }
      if constexpr (WB1S) if (i == 0) wbt[14] = wb1_ck(__float_as_uint(oh[3][3]));
    }
    if constexpr (WB1E) {                                 // wb1 E: row sums of the f16 P by a ones-A HMMA (f32): rows 2t, 2t + 1
      float la[4] = {0.f, 0.f, 0.f, 0.f};
#if ID5_ON
      const uint32_t one[4] = {0x3c003c00u, ID5_LQ ? id5_undef() : 0x3c003c00u, 0x3c003c00u, ID5_LQ ? id5_undef() : 0x3c003c00u};   // id5 LQ: rows g + 8 unread
#else
      const uint32_t one[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
#endif
      #pragma unroll
      for (int i = 0; i < P2NG; ++i)
        #pragma unroll
        for (int st = 0; st < 2; ++st) mma16(la, one, pb4[i][st][0], pb4[i][st][1]);
      l0 = la[0]; l1 = la[1];
    }
    if constexpr (WB1S) wbt[7] = wb1_ck(__float_as_uint(oh[3][3]));
    DBGX(if (p.dbg && lane == 0) atomicMax(&p2dv[0], (unsigned long long)gtime()); if (p.dbg && lane == 0) atomicMax(&p2dv[1], (unsigned long long)gtime());)
    const bool anyv = T - (rk * TPC + (P2Q ? 32 * (warp & 2) : 0)) > 0;
    const int srcq = P2Q ? 2 * rk + (warp >> 1) : rk;
    const float mq0 = anyv ? m0 : -1e30f, mq1 = anyv ? m1 : -1e30f;
    const int k4 = g & 3, j4 = g >> 2;
#if ID5_ON
    uint32_t id5r[4], id5m[4];                            // id5 PS: {row slot, mbar} of owners 2t, 2t + 1; {(m, l) slot, mbar} likewise
    if constexpr (ID5S) {
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(id5r[0]), "=r"(id5r[1]), "=r"(id5r[2]), "=r"(id5r[3]) : "r"(id5a) : "memory");
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4+16];\n" : "=r"(id5m[0]), "=r"(id5m[1]), "=r"(id5m[2]), "=r"(id5m[3]) : "r"(id5a) : "memory");
    }
#endif
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      uint32_t x[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) x[i] = h2pack(oh[i][r], oh[i][r + 2]);
      if constexpr (!(P2_ABL & 16) && !P2NT) {
      const bool b0 = k4 & 1, b1 = k4 & 2;
      uint32_t s0 = b0 ? x[0] : x[1], s1 = b0 ? x[2] : x[3];
      s0 = __shfl_xor_sync(0xffffffffu, s0, 4); s1 = __shfl_xor_sync(0xffffffffu, s1, 4);
      if (b0) { x[0] = s0; x[2] = s1; } else { x[1] = s0; x[3] = s1; }
      uint32_t u0 = b1 ? x[0] : x[2], u1 = b1 ? x[1] : x[3];
      u0 = __shfl_xor_sync(0xffffffffu, u0, 8); u1 = __shfl_xor_sync(0xffffffffu, u1, 8);
      if (b1) { x[0] = u0; x[1] = u1; } else { x[2] = u0; x[3] = u1; }
      }
      const int owner = h * 8 + 2 * t + r;
      if constexpr ((P2_ABL & 2) != 0) { if (x[0] == 12345u && x[3] == 7u) hO[0] = (uint8_t)(x[1] + x[2]); continue; }
      if constexpr (WB1NO) { if (x[0] == 12345u && x[3] == 7u && (r ? l1 + mq1 : l0 + mq0) == 1.5f) hO[0] = (uint8_t)(x[1] + x[2]); continue; }
#if ID5_ON
      if constexpr (ID5S) {                               // id5 PS: stashed slot + mbarrier (mapa'd before the K wait)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                     :: "r"(id5r[2 * r]), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(id5r[2 * r + 1]) : "memory");
        if constexpr (!ID5_ML)
          if (g == 0)
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                         :: "r"(id5m[2 * r]), "f"(r ? mq1 : mq0), "f"(r ? l1 : l0), "r"(id5m[2 * r + 1]) : "memory");
        continue;
      }
      if constexpr (ID5_ML && P2Q && NW == 4) {           // id5 ML: row store only; both (m, l) after the loop
        const uint32_t rmb = mapa(mbar, owner);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                     :: "r"(mapa(smem_u32(hO + srcq * 128 + (WB1O ? 16 * (g ^ (srcq & 7)) : P2NT ? 16 * g : 32 * k4 + 16 * j4)), owner)), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(rmb) : "memory");
        continue;
      }
#endif
#if ID4_ON
      if constexpr (ID4P) {                               // id4 PH: precomputed slots, owner id4q[2] + r
        const uint32_t own = id4q[2] + r, rmb = mapa(mbar, own);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                     :: "r"(mapa(id4q[0], own)), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(rmb) : "memory");
        if (g == 0)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                       :: "r"(mapa(id4q[1], own)), "f"(r ? mq1 : mq0), "f"(r ? l1 : l0), "r"(rmb) : "memory");
        continue;
      }
#endif
      const uint32_t rmb = mapa(mbar, owner);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                   :: "r"(mapa(smem_u32(hO + srcq * 128 + (WB1O ? 16 * (g ^ (srcq & 7)) : P2NT ? 16 * g : 32 * k4 + 16 * j4)), owner)), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(rmb) : "memory");
#if ID4_ON
      if constexpr (ID4_PA && P2Q && NW == 4)            // id4 PA: lanes g == 0 store (m, l): predicate inside the asm, no reconvergence region
        asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %4, 0;\n@p st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n}\n"
                     :: "r"(mapa(smem_u32(hML + 2 * srcq), owner)), "f"(r ? mq1 : mq0), "f"(r ? l1 : l0), "r"(rmb), "r"((uint32_t)g) : "memory");
      else
#endif
      if (g == 0)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(mapa(smem_u32(hML + 2 * srcq), owner)), "f"(r ? mq1 : mq0), "f"(r ? l1 : l0), "r"(rmb) : "memory");
    }
#if ID5_ON
    if constexpr (ID5_ML && P2Q && NW == 4) {             // id5 ML: one g == 0 region for both (m, l) stores
      if (g == 0) {
        if constexpr (ID5S) {
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                       :: "r"(id5m[0]), "f"(mq0), "f"(l0), "r"(id5m[1]) : "memory");
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                       :: "r"(id5m[2]), "f"(mq1), "f"(l1), "r"(id5m[3]) : "memory");
        } else {
          #pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int owner = h * 8 + 2 * t + r;
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                         :: "r"(mapa(smem_u32(hML + 2 * srcq), owner)), "f"(r ? mq1 : mq0), "f"(r ? l1 : l0), "r"(mapa(mbar, owner)) : "memory");
          }
        }
      }
    }
#endif
    if constexpr (WB1S) wbt[8] = wb1_ck(0u);
  }
  } else {
  constexpr int NH = 2 / HS;
  uint32_t qb[NH][4][2];
  #pragma unroll
  for (int hh = 0; hh < NH; ++hh) {
    const int h = HS == 2 ? hsel : hh;
    const uint8_t* qh = qs + (h * 8 + g) * 128;
    #pragma unroll
    for (int c = 0; c < 4; ++c) { qb[hh][c][0] = *(const uint32_t*)(qh + (16 * c + 4 * t) * 2); qb[hh][c][1] = *(const uint32_t*)(qh + (16 * c + 4 * t + 2) * 2); }
  }
  CUSCOPE_END(4);
  CUSCOPE_BEGIN(5);
  if constexpr (J1CW) cl_wait();
  if constexpr (HS == 1 && J1V2) cp_wait<2>(); else
  if constexpr (HS == 1) cp_wait<1>(); else cp_wait<0>();
  if (HS == 2 && !C1H) asm volatile("bar.sync %0, 64;\n" :: "r"(1 + blk) : "memory"); else __syncwarp();
  CUSCOPE_END(5);
  CUSCOPE_BEGIN(6);
  STAMP(3);
  PE1T(6, 0u);
  if constexpr (OF8S && (OF8_ST & 2)) of8t[1] = of8_ck(0u);
  float o1[NH][4][4], s[NH][2][4], mq[NH][2], lq[NH][2];
  constexpr int NST = C1H ? 1 : 2;   // c1: 16 tokens per warp
  const int mi = lane >> 3;
  #pragma unroll
  for (int hh = 0; hh < NH; ++hh) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) o1[hh][i][0] = o1[hh][i][1] = o1[hh][i][2] = o1[hh][i][3] = 0.f;
    #pragma unroll
    for (int st = 0; st < (C1S ? 2 : NST); ++st) s[hh][st][0] = s[hh][st][1] = s[hh][st][2] = s[hh][st][3] = 0.f;
  }
  #pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    uint32_t r[2][NH][4];
    #pragma unroll
    for (int st = 0; st < NST; ++st)
      #pragma unroll
      for (int hh = 0; hh < NH; ++hh) {
        const int h = HS == 2 ? hsel : hh;
        ldsm4(smem_u32(C1H ? wb + swz64(st * 16 + (mi & 1) * 8 + (lane & 7), 2 * hf + (mi >> 1)) : wb + swz(st * 16 + (mi & 1) * 8 + (lane & 7), h * 4 + 2 * hf + (mi >> 1))), r[st][hh][0], r[st][hh][1], r[st][hh][2], r[st][hh][3]);
      }
    #pragma unroll
    for (int cc = 0; cc < 2; ++cc)
      #pragma unroll
      for (int st = 0; st < NST; ++st)
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
          uint32_t a[4] = {up_lo(r[st][hh][2 * cc]), up_lo(r[st][hh][2 * cc + 1]), up_hi(r[st][hh][2 * cc]), up_hi(r[st][hh][2 * cc + 1])};
          mma16(s[hh][C1S ? hf : st], a, qb[hh][2 * hf + cc][0], qb[hh][2 * hf + cc][1]);
        }
  }
  if constexpr (C1S) {
    #pragma unroll
    for (int e = 0; e < 4; ++e) s[0][0][e] += s[0][1][e];
  }
  STAMP(11);
  float mx[NH][2];
  #pragma unroll
  for (int hh = 0; hh < NH; ++hh) {
    mx[hh][0] = mx[hh][1] = -1e30f;
    #pragma unroll
    for (int st = 0; st < NST; ++st) {
      #pragma unroll
      for (int e = 0; e < 4; ++e) { const int r = st * 16 + g + ((e >> 1) << 3); if (r >= nt) s[hh][st][e] = -INFINITY; }
      mx[hh][0] = fmaxf(mx[hh][0], fmaxf(s[hh][st][0], s[hh][st][2])); mx[hh][1] = fmaxf(mx[hh][1], fmaxf(s[hh][st][1], s[hh][st][3]));
    }
  }
  #pragma unroll
  for (int o2 = 4; o2 < 32; o2 <<= 1)
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh) { mx[hh][0] = fmaxf(mx[hh][0], __shfl_xor_sync(0xffffffff, mx[hh][0], o2)); mx[hh][1] = fmaxf(mx[hh][1], __shfl_xor_sync(0xffffffff, mx[hh][1], o2)); }
  uint32_t pb[NH][2][2];
  #pragma unroll
  for (int hh = 0; hh < NH; ++hh) {
    lq[hh][0] = lq[hh][1] = 0.f;
    #pragma unroll
    for (int st = 0; st < NST; ++st) {
      const float e0 = ex2(s[hh][st][0] - mx[hh][0]), e1 = ex2(s[hh][st][1] - mx[hh][1]), e2 = ex2(s[hh][st][2] - mx[hh][0]), e3 = ex2(s[hh][st][3] - mx[hh][1]);
      lq[hh][0] += e0 + e2; lq[hh][1] += e1 + e3;
      pb[hh][st][0] = movt(h2pack(e0, e1)); pb[hh][st][1] = movt(h2pack(e2, e3));
    }
  }
  if constexpr (P2LQ) {
  #pragma unroll
  for (int o2 = 4; o2 < 32; o2 <<= 1)
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh) { lq[hh][0] += __shfl_xor_sync(0xffffffff, lq[hh][0], o2); lq[hh][1] += __shfl_xor_sync(0xffffffff, lq[hh][1], o2); }
  }
  if constexpr (OF8S && (OF8_ST & 2)) of8t[2] = of8_ck(__float_as_uint(lq[0][1]));
  STAMP(12);
  if constexpr (HS == 1 && !J1V2) { cp_wait<0>(); __syncwarp(); }
  DBGX(if (p.dbg && lane == 0) atomicMax(&p2dv[0], (unsigned long long)gtime());)
  if constexpr (HS == 1 && J1V2) {
  #pragma unroll
  for (int st = 0; st < NST; ++st) {
    if (st == 0) cp_wait<1>(); else cp_wait<0>();
    __syncwarp();
    #pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      uint32_t r[NH][4];
      #pragma unroll
      for (int hh = 0; hh < NH; ++hh) {
        const int h = HS == 2 ? hsel : hh;
        ldsm4t(smem_u32(C1H ? wb + 2048 + swz64(st * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), 2 * hf + (lane >> 4)) : wb + 4096 + swz(st * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), h * 4 + 2 * hf + (lane >> 4))), r[hh][0], r[hh][1], r[hh][2], r[hh][3]);
      }
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc)
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
          const uint32_t e0 = __byte_perm(r[hh][2 * cc], 0, 0x3120), e1 = __byte_perm(r[hh][2 * cc + 1], 0, 0x3120);
          uint32_t a[4] = {up_lo(e0), up_hi(e0), up_lo(e1), up_hi(e1)};
          mma16(o1[hh][2 * hf + cc], a, pb[hh][st][0], pb[hh][st][1]);
        }
    }
  }
  } else {
  #pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    uint32_t r[2][NH][4];
    #pragma unroll
    for (int st = 0; st < NST; ++st)
      #pragma unroll
      for (int hh = 0; hh < NH; ++hh) {
        const int h = HS == 2 ? hsel : hh;
        ldsm4t(smem_u32(C1H ? wb + 2048 + swz64(st * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), 2 * hf + (lane >> 4)) : wb + 4096 + swz(st * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), h * 4 + 2 * hf + (lane >> 4))), r[st][hh][0], r[st][hh][1], r[st][hh][2], r[st][hh][3]);
      }
    #pragma unroll
    for (int st = 0; st < NST; ++st)
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc)
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
          const uint32_t e0 = __byte_perm(r[st][hh][2 * cc], 0, 0x3120), e1 = __byte_perm(r[st][hh][2 * cc + 1], 0, 0x3120);
          uint32_t a[4] = {up_lo(e0), up_hi(e0), up_lo(e1), up_hi(e1)};
          if (!((P2_ABL & 8) && NW == 4)) mma16(o1[hh][2 * hf + cc], a, pb[hh][st][0], pb[hh][st][1]);
        }
  }
  }
  if constexpr (!P2LQ) {
  #pragma unroll
  for (int o2 = 4; o2 < 32; o2 <<= 1)
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh) { lq[hh][0] += __shfl_xor_sync(0xffffffff, lq[hh][0], o2); lq[hh][1] += __shfl_xor_sync(0xffffffff, lq[hh][1], o2); }
  }
  #pragma unroll
  for (int hh = 0; hh < NH; ++hh) { mq[hh][0] = nt > 0 ? mx[hh][0] : -1e30f; mq[hh][1] = nt > 0 ? mx[hh][1] : -1e30f; }
  STAMP(4);
  if constexpr (OF8S && (OF8_ST & 2)) of8t[3] = of8_ck(__float_as_uint(o1[0][3][3]));
  DBGX(if (p.dbg && lane == 0) atomicMax(&p2dv[1], (unsigned long long)gtime());)
  CUSCOPE_END(6);
  CUSCOPE_BEGIN(7);
  CUSCOPE_BEGIN(13);
  if constexpr (DIRECT) {
  if constexpr (!J1CW) cl_wait();
  {
    const int src = rk * NB + blk, k4 = g & 3, j4 = g >> 2;
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh) {
      const int h = HS == 2 ? hsel : hh;
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        uint32_t x[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = h2pack(o1[hh][i][r], o1[hh][i][r + 2]);
        const bool b0 = k4 & 1, b1 = k4 & 2;
        uint32_t s0 = b0 ? x[0] : x[1], s1 = b0 ? x[2] : x[3];
        s0 = __shfl_xor_sync(0xffffffffu, s0, 4); s1 = __shfl_xor_sync(0xffffffffu, s1, 4);
        if (b0) { x[0] = s0; x[2] = s1; } else { x[1] = s0; x[3] = s1; }
        uint32_t u0 = b1 ? x[0] : x[2], u1 = b1 ? x[1] : x[3];
        u0 = __shfl_xor_sync(0xffffffffu, u0, 8); u1 = __shfl_xor_sync(0xffffffffu, u1, 8);
        if (b1) { x[0] = u0; x[1] = u1; } else { x[2] = u0; x[3] = u1; }
        const int owner = h * 8 + 2 * t + r;
        const uint32_t rmb = mapa(mbar, owner);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                     :: "r"(mapa(smem_u32(dO + src * 128 + 32 * k4 + 16 * j4), owner)), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]),
                        "r"(rmb) : "memory");
        if (g == 0)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                       :: "r"(mapa(smem_u32(dML + 2 * src), owner)), "f"(mq[hh][r]), "f"(lq[hh][r]), "r"(rmb) : "memory");
      }
    }
  }
  CUSCOPE_END(13);
  } else {
  if (HS == 2 && !C1H) asm volatile("bar.sync %0, 64;\n" :: "r"(1 + blk) : "memory"); else __syncwarp();
  #pragma unroll
  for (int hh = 0; hh < NH; ++hh) {
    const int h = HS == 2 ? hsel : hh;
    float* rb = C1H ? (float*)wb : (float*)(smem + blk * 8192) + (h * 8) * 68;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      *(float2*)(rb + (2 * t) * 68 + 16 * i + 2 * g) = make_float2(o1[hh][i][0], o1[hh][i][2]);
      *(float2*)(rb + (2 * t + 1) * 68 + 16 * i + 2 * g) = make_float2(o1[hh][i][1], o1[hh][i][3]);
    }
    if (g == 0) { *(float2*)(rb + (2 * t) * 68 + 64) = make_float2(mq[hh][0], lq[hh][0]); *(float2*)(rb + (2 * t + 1) * 68 + 64) = make_float2(mq[hh][1], lq[hh][1]); }
  }
  CUSCOPE_END(13);
  CUSCOPE_BEGIN(14);
  if (!((P2_ABL & 1) && NW == 4)) __syncthreads();
  if constexpr (!J1CW) cl_wait();
  if constexpr (OF8S && (OF8_ST & 2)) of8t[4] = of8_ck(0u);
  CUSCOPE_END(14);
  CUSCOPE_BEGIN(15);
  if constexpr (C1H) {                                    // c1: thread = (head row tid >> 5, dims 2 lane, +1), 8 warp partials
    const int hr = tid >> 5;
    float2 ov[8], ml[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) { ml[w] = *(const float2*)(red + w * 1024 + hr * 68 + 64); ov[w] = *(const float2*)(red + w * 1024 + hr * 68 + 2 * lane); }
    float M = fmaxf(fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x)), fmaxf(fmaxf(ml[4].x, ml[5].x), fmaxf(ml[6].x, ml[7].x)));
    float ax = 0.f, ay = 0.f, Ls = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { const float mw = ex2(ml[w].x - M); ax = fmaf(mw, ov[w].x, ax); ay = fmaf(mw, ov[w].y, ay); Ls = fmaf(mw, ml[w].y, Ls); }
    const float iv = Ls > 0.f ? s4_rcp(Ls) : 0.f;        // pushed row = o / l in f16 (|o / l| <= max |v|), (m, l) in f32
    const uint32_t rmb = mapa(mbar, hr);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                 :: "r"(mapa(smem_u32(qs + 2048 + rk * 128 + 4 * (OF8O ? (lane ^ ((rk & 7) << 2)) : lane)), hr)), "r"(C1U ? h2pack(ax, ay) : h2pack(ax * iv, ay * iv)), "r"(rmb) : "memory");
    if (lane == 0)
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                   :: "r"(mapa(smem_u32(qs + 4096 + 8 * rk), hr)), "f"(M), "f"(Ls), "r"(rmb) : "memory");
    if constexpr (OF8S) of8t[5] = of8_ck(0u);
  } else
  {
    constexpr int NI = 256 / NT;
    float4 ov[NI][NB]; float2 ml[NI][NB];
    #pragma unroll
    for (int k = 0; k < NI; ++k) {
      const int i = tid + k * NT, hr = i >> 4, q4 = i & 15;
      #pragma unroll
      for (int w = 0; w < NB; ++w) {
        if ((P2_ABL & 1) && NW == 4) { ml[k][w] = make_float2(mq[0][w & 1], lq[0][w & 1]); ov[k][w] = make_float4(o1[0][w][0], o1[0][w][1], o1[1][w][2], o1[1][w][3]); continue; }
        ml[k][w] = *(const float2*)(red + w * 2048 + hr * 68 + 64);
        ov[k][w] = *(const float4*)(red + w * 2048 + hr * 68 + 4 * q4);
      }
    }
    #pragma unroll
    for (int k = 0; k < NI; ++k) {
      const int i = tid + k * NT, hr = i >> 4, q4 = i & 15, owner = hr / RPR;
      const uint32_t rb_ = smem_u32(slots + (rk * RPR + (hr % RPR)) * 68);
      const uint32_t rmb = mapa(mbar, owner);
      float M = fmaxf(fmaxf(ml[k][0].x, ml[k][1].x), fmaxf(ml[k][2].x, ml[k][3].x));
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      float Ls = 0.f;
      #pragma unroll
      for (int w = 0; w < NB; ++w) {
        const float mw = ex2(ml[k][w].x - M);
        acc.x = fmaf(mw, ov[k][w].x, acc.x); acc.y = fmaf(mw, ov[k][w].y, acc.y);
        acc.z = fmaf(mw, ov[k][w].z, acc.z); acc.w = fmaf(mw, ov[k][w].w, acc.w);
        Ls = fmaf(mw, ml[k][w].y, Ls);
      }
      if ((P2_ABL & 2) && NW == 4) { if (acc.x == 12345.f && Ls == 1.f) slots[0] = acc.y + acc.z + acc.w + M; continue; }
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                   :: "r"(mapa(rb_ + 16 * q4, owner)), "f"(acc.x), "f"(acc.y), "f"(acc.z), "f"(acc.w), "r"(rmb) : "memory");
      if (q4 == 0)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
                     :: "r"(mapa(rb_ + 64 * 4, owner)), "f"(M), "f"(Ls), "r"(rmb) : "memory");
    }
  }
  CUSCOPE_END(15);
  }
  }
  STAMP(5);
  DBGX(if (p.dbg && lane == 0) atomicMax(&p2dv[2], (unsigned long long)gtime());)
  CUSCOPE_END(7);
#if SG1_SL8
  float g0, g1, ivs;
  if constexpr (NW == 8 && C1H && (SG1_SL8 & 4)) { g0 = g0e; g1 = g1e; ivs = ivse; }
  else if constexpr (NW == 8 && C1H) {   // sg1: approx gates + 1/vscale after the push (the IEEE forms ran as serial slow-path regions)
    g0 = SG1_SIG(__bfloat162float(gv.x)); g1 = SG1_SIG(__bfloat162float(gv.y)); ivs = s4_rcp(vscale);
    if constexpr ((SG1_SL8 & 2) != 0) asm volatile("" : "+f"(g0), "+f"(g1), "+f"(ivs));   // computed before the owner wait
  } else {
    g0 = Q1E ? g0e : 1.f / (1.f + __expf(-__bfloat162float(gv.x))); g1 = Q1E ? g1e : 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
    ivs = Q1E ? ivse : 1.f / vscale;
  }
#else
  float g0 = Q1E ? g0e : 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = Q1E ? g1e : 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
  float ivs = Q1E ? ivse : 1.f / vscale;
#endif
  if constexpr ((Q1_O & 4) && NW == 4) asm volatile("" : "+f"(g0), "+f"(g1), "+f"(ivs));   // q1: gate computed before the wait
  if constexpr (DIRECT) {
  if constexpr ((P2_D & 4) && NW == 4)
    asm volatile("{\n.reg .pred P;\nP2W%=:\nmbarrier.test_wait.parity.shared.b64 P, [%0], 0;\n@!P bra P2W%=;\n}\n" :: "r"(mbar) : "memory");
  else mb_waitp(mbar, 0);
  STAMP(6);
  {
    constexpr int SPW = 64 / NW;
    float wq[SPW], lw[SPW], M = -1e30f;
    __half2 hv[SPW];
    #pragma unroll
    for (int q = 0; q < SPW; ++q) {
      const int sidx = warp * SPW + q;
      const float2 ml = *(const float2*)(dML + 2 * sidx); wq[q] = ml.x; lw[q] = ml.y;
      hv[q] = *(const __half2*)(dO + sidx * 128 + 4 * lane);
    }
    #pragma unroll
    for (int q = 0; q < SPW; ++q) M = fmaxf(M, wq[q]);
    float l4[4] = {0.f, 0.f, 0.f, 0.f}, x4[4] = {0.f, 0.f, 0.f, 0.f}, y4[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int q = 0; q < SPW; ++q) {
      const float w = ex2(wq[q] - M);
      const float2 o = __half22float2(hv[q]);
      l4[q & 3] = fmaf(w, lw[q], l4[q & 3]); x4[q & 3] = fmaf(w, o.x, x4[q & 3]); y4[q & 3] = fmaf(w, o.y, y4[q & 3]);
    }
    float* cb = (float*)smem;
    *(float2*)(cb + warp * 68 + 2 * lane) = make_float2((x4[0] + x4[1]) + (x4[2] + x4[3]), (y4[0] + y4[1]) + (y4[2] + y4[3]));
    if (lane == 0) *(float2*)(cb + warp * 68 + 64) = make_float2(M, (l4[0] + l4[1]) + (l4[2] + l4[3]));
    STAMP(8);
    __syncthreads();
    STAMP(9);
    if (warp == 0) {
      const int hr = rk;
      float mw[NW], Mt = -1e30f;
      #pragma unroll
      for (int w = 0; w < NW; ++w) { mw[w] = cb[w * 68 + 64]; Mt = fmaxf(Mt, mw[w]); }
      float Ls = 0.f, a0 = 0.f, a1 = 0.f;
      #pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float wt = ex2(mw[w] - Mt);
        const float2 a = *(const float2*)(cb + w * 68 + 2 * lane);
        Ls = fmaf(wt, cb[w * 68 + 65], Ls); a0 = fmaf(wt, a.x, a0); a1 = fmaf(wt, a.y, a1);
      }
      STAMP(10);
      const float inv = __fdividef(vscale, Ls);
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
      STAMP(11);
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + (grp * 16 + hr) * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
    }
  }
  } else if constexpr (WB1NO) {
  } else {
  CUSCOPE_BEGIN(8);
  const bool warm1 = L8W1 && warp == 4;
  if constexpr ((P2_D & 4) && NW == 4)
    asm volatile("{\n.reg .pred P;\nP2V%=:\nmbarrier.test_wait.parity.shared.b64 P, [%0], 0;\n@!P bra P2V%=;\n}\n" :: "r"(mbar) : "memory");
  else if (!warm1 && !(q1w && warp != 0) && !(C1H && rk >= 8) && !(WB1O && warp != 0) && !(OF8O && OF8_SW && warp != 0)) { if constexpr (OF8O && OF8_SP) of8_spin(mbar); else mb_waits(mbar, 0); }
  if constexpr (OF8S) of8t[6] = of8_ck(0u);
  if constexpr (WB1S) wbt[9] = wb1_ck(0u);
  CUSCOPE_END(8);
  CUSCOPE_BEGIN(9);
  STAMP(6);
  if ((P2_ABL & 4) && NW == 4) {
    if (warp == 0) {
      const float2 ml = *(const float2*)(slots + 64), a = *(const float2*)(slots + 2 * lane);
      const float inv = __fdividef(vscale, ml.y);
      const float a0 = a.x * inv, a1 = a.y * inv;
      float ss = a0 * a0 + a1 * a1;
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + (grp * 16 + rk) * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
    }
  } else
  if (NW == 4 && CL == 16) {
    if constexpr (WB1O) {
    if (warp == 0) {                                      // wb1 OF: the 32 f16 partial rows folded by 16 HMMAs (A rows = f16 weights)
      uint32_t bq[2][8][2];                               // B fragments [k-step: sources 16 kk ..][n-block: chunk j][b0, b1]
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int kk = q >> 2, j0 = 2 * (q & 3), src = 16 * kk + 8 * ((lane >> 3) & 1) + (lane & 7), ch = j0 + (lane >> 4);
        ldsm4t(smem_u32(qs + 2048 + src * 128 + 16 * (ch ^ (src & 7))), bq[kk][j0][0], bq[kk][j0][1], bq[kk][j0 + 1][0], bq[kk][j0 + 1][1]);
      }
      const float* hml = (const float*)(qs + 6144);
      float4 ml4[4];                                      // (m, l) of sources 2t + 8u, 2t + 8u + 1
      #pragma unroll
      for (int u = 0; u < 4; ++u) ml4[u] = *(const float4*)(hml + 2 * (2 * t + 8 * u));
      float M = fmaxf(fmaxf(fmaxf(ml4[0].x, ml4[0].z), fmaxf(ml4[1].x, ml4[1].z)), fmaxf(fmaxf(ml4[2].x, ml4[2].z), fmaxf(ml4[3].x, ml4[3].z)));
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1)); M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
      float cw[8], Lp = 0.f, Lq = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        cw[2 * u] = ex2(ml4[u].x - M); cw[2 * u + 1] = ex2(ml4[u].z - M);
        Lp = fmaf(cw[2 * u], ml4[u].y, Lp); Lq = fmaf(cw[2 * u + 1], ml4[u].w, Lq);
      }
      const uint32_t w0 = h2pack(cw[0], cw[1]), w1 = h2pack(cw[2], cw[3]), w2 = h2pack(cw[4], cw[5]), w3 = h2pack(cw[6], cw[7]);
#if ID5_ON
      const uint32_t ak0[4] = {w0, ID5_OQ ? id5_undef() : w0, w1, ID5_OQ ? id5_undef() : w1}, ak1[4] = {w2, ID5_OQ ? id5_undef() : w2, w3, ID5_OQ ? id5_undef() : w3};   // id5 OQ: rows g + 8 unread
#else
      const uint32_t ak0[4] = {w0, w0, w1, w1}, ak1[4] = {w2, w2, w3, w3};
#endif
      float dq[8][4];
      #pragma unroll
      for (int j = 0; j < 8; ++j) { dq[j][0] = dq[j][1] = dq[j][2] = dq[j][3] = 0.f; mma16(dq[j], ak0, bq[0][j][0], bq[0][j][1]); }
      #pragma unroll
      for (int j = 0; j < 8; ++j) mma16(dq[j], ak1, bq[1][j][0], bq[1][j][1]);
      float Ls = Lp + Lq;
      Ls += __shfl_xor_sync(0xffffffffu, Ls, 1); Ls += __shfl_xor_sync(0xffffffffu, Ls, 2);
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      #pragma unroll
      for (int j = 0; j < 8; j += 2) { s0 = fmaf(dq[j][0], dq[j][0], s0); s1 = fmaf(dq[j][1], dq[j][1], s1); s2 = fmaf(dq[j + 1][0], dq[j + 1][0], s2); s3 = fmaf(dq[j + 1][1], dq[j + 1][1], s3); }
      float ss = (s0 + s1) + (s2 + s3);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float c = Ls * ivs;
#if ID4_ON
      const float rs = (ID4_RQ && P2Q && NW == 4) ? of8_rsq(fmaf(ss, 1.f / 64.f, 1e-5f * c * c)) : rsqrtf(fmaf(ss, 1.f / 64.f, 1e-5f * c * c));   // id4 RQ
#else
      const float rs = rsqrtf(fmaf(ss, 1.f / 64.f, 1e-5f * c * c));
#endif
      float o0 = dq[0][0], o1 = dq[0][1];
      #pragma unroll
      for (int j = 1; j < 8; ++j) if (g == j) { o0 = dq[j][0]; o1 = dq[j][1]; }
      *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + (grp * 16 + rk) * 64 + 16 * t + 2 * g) = __floats2bfloat162_rn(o0 * rs * g0, o1 * rs * g1);
      if constexpr (WB1S) wbt[10] = wb1_ck(__float_as_uint(rs));
    }
    } else
    if (q1w) {
    if (warp == 0) {
      const int jq = lane >> 3, gq = lane & 7;
      const float* hml = (const float*)(qs + 6144);
      float4 mlq[4]; uint4 ovq[8];
      #pragma unroll
      for (int q = 0; q < 4; ++q) mlq[q] = *(const float4*)(hml + 4 * (4 * jq + q));
      #pragma unroll
      for (int q = 0; q < 8; ++q) ovq[q] = *(const uint4*)(qs + 2048 + (8 * jq + q) * 128 + 16 * gq);
      float M = fmaxf(fmaxf(fmaxf(mlq[0].x, mlq[0].z), fmaxf(mlq[1].x, mlq[1].z)), fmaxf(fmaxf(mlq[2].x, mlq[2].z), fmaxf(mlq[3].x, mlq[3].z)));
      M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 8)); M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 16));
      float acc[9];
      #pragma unroll
      for (int v = 0; v < 9; ++v) acc[v] = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float mq = (q & 1) ? mlq[q >> 1].z : mlq[q >> 1].x, lq = (q & 1) ? mlq[q >> 1].w : mlq[q >> 1].y;
        const float w = ex2(mq - M);
        acc[8] = fmaf(w, lq, acc[8]);
        const uint32_t u4[4] = {ovq[q].x, ovq[q].y, ovq[q].z, ovq[q].w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __half22float2(*(const __half2*)&u4[i]);
          acc[2 * i] = fmaf(w, f.x, acc[2 * i]); acc[2 * i + 1] = fmaf(w, f.y, acc[2 * i + 1]);
        }
      }
      STAMP(8);
      #pragma unroll
      for (int v = 0; v < 9; ++v) acc[v] += __shfl_xor_sync(0xffffffff, acc[v], 8);
      #pragma unroll
      for (int v = 0; v < 9; ++v) acc[v] += __shfl_xor_sync(0xffffffff, acc[v], 16);
      STAMP(10);
      const float Ls = acc[8];
      float a0 = jq == 0 ? acc[0] : jq == 1 ? acc[2] : jq == 2 ? acc[4] : acc[6];
      float a1 = jq == 0 ? acc[1] : jq == 1 ? acc[3] : jq == 2 ? acc[5] : acc[7];
      float rs;
      if constexpr ((Q1_O & 2) != 0) {
        float s0 = acc[0] * acc[0], s1 = acc[1] * acc[1];
        #pragma unroll
        for (int v = 2; v < 8; v += 2) { s0 = fmaf(acc[v], acc[v], s0); s1 = fmaf(acc[v + 1], acc[v + 1], s1); }
        float ss = s0 + s1;
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        STAMP(11);
        const float c = Ls * ivs;
        rs = rsqrtf(fmaf(ss, 1.f / 64.f, 1e-5f * c * c));
      } else {
        const float inv = __fdividef(vscale, Ls);
        float s0 = acc[0] * acc[0], s1 = acc[1] * acc[1];
        #pragma unroll
        for (int v = 2; v < 8; v += 2) { s0 = fmaf(acc[v], acc[v], s0); s1 = fmaf(acc[v + 1], acc[v + 1], s1); }
        float ss = (s0 + s1) * (inv * inv);
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        STAMP(11);
        rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * inv;
      }
      *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + (grp * 16 + rk) * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
    }
    } else {
    constexpr int SQ = P2Q ? 8 : 4;
    float wq4[SQ], lq4[SQ]; float2 ov4[SQ];
    #pragma unroll
    for (int q = 0; q < SQ; ++q) {
      const int sidx = warp * SQ + q;
      if constexpr (P2H) {
        const float2 ml = *(const float2*)((const float*)(qs + (P2Q ? 6144 : 4096)) + 2 * sidx); wq4[q] = ml.x; lq4[q] = ml.y;
        ov4[q] = __half22float2(*(const __half2*)(qs + 2048 + sidx * 128 + (P2NT ? 16 * (lane & 7) + 4 * (lane >> 3) : 4 * lane)));
        continue;
      }
      const float2 ml = *(const float2*)(slots + sidx * 68 + 64); wq4[q] = ml.x; lq4[q] = ml.y;
      ov4[q] = *(const float2*)(slots + sidx * 68 + 2 * lane);
    }
    float Mw = fmaxf(fmaxf(wq4[0], wq4[1]), fmaxf(wq4[2], wq4[3]));
    if constexpr (SQ == 8) Mw = fmaxf(Mw, fmaxf(fmaxf(wq4[4 % SQ], wq4[5 % SQ]), fmaxf(wq4[6 % SQ], wq4[7 % SQ])));
    float Lw = 0.f, xw = 0.f, yw = 0.f, Lw2 = 0.f, xw2 = 0.f, yw2 = 0.f;
    #pragma unroll
    for (int q = 0; q < SQ; q += 2) {
      const float w = ex2(wq4[q] - Mw), w2 = ex2(wq4[q + 1] - Mw);
      Lw = fmaf(w, lq4[q], Lw); xw = fmaf(w, ov4[q].x, xw); yw = fmaf(w, ov4[q].y, yw);
      Lw2 = fmaf(w2, lq4[q + 1], Lw2); xw2 = fmaf(w2, ov4[q + 1].x, xw2); yw2 = fmaf(w2, ov4[q + 1].y, yw2);
    }
    Lw += Lw2; xw += xw2; yw += yw2;
    float* cb = (float*)qs;
    *(float2*)(cb + warp * 68 + 2 * lane) = make_float2(xw, yw);
    if (lane == 0) *(float2*)(cb + warp * 68 + 64) = make_float2(Mw, Lw);
    STAMP(8);
    if constexpr (WB1T) asm volatile("bar.sync 0, 128;\n" ::: "memory"); else
    __syncthreads();
    STAMP(9);
    if (Q1C && warp == 0) {
      const int gq = lane & 7, jq = lane >> 3;
      float2 mlw[4]; float4 lo[4], hi[4];
      #pragma unroll
      for (int w = 0; w < 4; ++w) { mlw[w] = *(const float2*)(cb + w * 68 + 64); lo[w] = *(const float4*)(cb + w * 68 + 4 * gq); hi[w] = *(const float4*)(cb + w * 68 + 32 + 4 * gq); }
      const float Mt = fmaxf(fmaxf(mlw[0].x, mlw[1].x), fmaxf(mlw[2].x, mlw[3].x));
      float Ls = 0.f, a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float wt = ex2(mlw[w].x - Mt); Ls = fmaf(wt, mlw[w].y, Ls);
        a[0] = fmaf(wt, lo[w].x, a[0]); a[1] = fmaf(wt, lo[w].y, a[1]); a[2] = fmaf(wt, lo[w].z, a[2]); a[3] = fmaf(wt, lo[w].w, a[3]);
        a[4] = fmaf(wt, hi[w].x, a[4]); a[5] = fmaf(wt, hi[w].y, a[5]); a[6] = fmaf(wt, hi[w].z, a[6]); a[7] = fmaf(wt, hi[w].w, a[7]);
      }
      STAMP(10);
      float s0 = a[0] * a[0], s1 = a[1] * a[1];
      #pragma unroll
      for (int v = 2; v < 8; v += 2) { s0 = fmaf(a[v], a[v], s0); s1 = fmaf(a[v + 1], a[v + 1], s1); }
      float ss = s0 + s1;
      ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
      STAMP(11);
      const float c = Ls * ivs;
      const float rs = rsqrtf(fmaf(ss, 1.f / 64.f, 1e-5f * c * c));
      const float a0 = jq == 0 ? a[0] : jq == 1 ? a[2] : jq == 2 ? a[4] : a[6];
      const float a1 = jq == 0 ? a[1] : jq == 1 ? a[3] : jq == 2 ? a[5] : a[7];
      *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + (grp * 16 + rk) * 64 + 32 * (jq >> 1) + 4 * gq + 2 * (jq & 1)) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
    } else if (warp == 0) {
      float2 mlw[4], aw[4];
      #pragma unroll
      for (int w = 0; w < 4; ++w) { mlw[w] = *(const float2*)(cb + w * 68 + 64); aw[w] = *(const float2*)(cb + w * 68 + 2 * lane); }
      const float Mt = fmaxf(fmaxf(mlw[0].x, mlw[1].x), fmaxf(mlw[2].x, mlw[3].x));
      float Ls = 0.f, a0 = 0.f, a1 = 0.f;
      #pragma unroll
      for (int w = 0; w < 4; ++w) { const float wt = ex2(mlw[w].x - Mt); Ls = fmaf(wt, mlw[w].y, Ls); a0 = fmaf(wt, aw[w].x, a0); a1 = fmaf(wt, aw[w].y, a1); }
      STAMP(10);
      float rs;
      if constexpr ((Q1_O & 32) != 0) {
        float ss = fmaf(a0, a0, a1 * a1);
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
        STAMP(11);
        const float c = Ls * ivs;
        rs = rsqrtf(fmaf(ss, 1.f / 64.f, 1e-5f * c * c));
      } else {
      const float inv = __fdividef(vscale, Ls);
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
      STAMP(11);
      rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      }
      *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + (grp * 16 + rk) * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
      if constexpr (WB1S) wbt[10] = wb1_ck(__float_as_uint(rs));
    }
    }
  } else
  if (C1H && rk >= 8) { } else
  if ((L8SE || L8W1) && (warp == 0 || warm1)) {
    float a0, a1, Ls;
    if constexpr (OF8O) {                                 // of8: one-warp HMMA owner fold, 16 sources = one k-step, 8 n-blocks of 8 dims
      const float* hml = (const float*)(qs + 4096);
      float4 mA, mB;                                      // (m, l) of sources 2t, 2t+1 | 2t+8, 2t+9
      if constexpr (OF8_LF) { mA = of8_lds4f(smem_u32(hml + 4 * t)); mB = of8_lds4f(smem_u32(hml + 16 + 4 * t)); }   // of8 r2: ahead of the LDSM.T
      float4 ma[8];                                       // OF8_ML: all 16 (m, l) (broadcast)
      if constexpr (OF8_ML && OF8_LF) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) ma[u] = of8_lds4f(smem_u32(hml + 4 * u));
      }
      uint32_t bq[8][2];                                  // B fragments [n-block j = row chunk j][b0: sources 0-7, b1: sources 8-15]
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int src = 8 * ((lane >> 3) & 1) + (lane & 7), ch = 2 * q + (lane >> 4);
        ldsm4t(smem_u32(qs + 2048 + src * 128 + 16 * (ch ^ (src & 7))), bq[2 * q][0], bq[2 * q][1], bq[2 * q + 1][0], bq[2 * q + 1][1]);
      }
      if constexpr (!OF8_LF) { mA = *(const float4*)(hml + 4 * t); mB = *(const float4*)(hml + 16 + 4 * t); }
      if constexpr (OF8S && (OF8_ST & 2)) of8t[18] = of8_ck(__float_as_uint(mB.w));
      float M;
      if constexpr (OF8_ML) {                             // every lane reads all 16 (m, l): no shuffle before the weights
        if constexpr (!OF8_LF) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) ma[u] = *(const float4*)(hml + 4 * u);
        }
        float t8[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) t8[u] = fmaxf(ma[u].x, ma[u].z);
        M = fmaxf(fmaxf(fmaxf(t8[0], t8[1]), fmaxf(t8[2], t8[3])), fmaxf(fmaxf(t8[4], t8[5]), fmaxf(t8[6], t8[7])));
      } else {
        M = fmaxf(fmaxf(mA.x, mA.z), fmaxf(mB.x, mB.z));
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1)); M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
      }
      if constexpr (OF8S && (OF8_ST & 2)) of8t[7] = of8_ck(__float_as_uint(M));
      const float Mo = OF8_SH ? M + 4.f : M;              // OF8_SH: weights x 2^-4 (common factor: cancels in the RMS form)
      uint32_t w0, w1;
      float Lp;
      if constexpr (OF8_EH) {
        const uint32_t d0 = h2pack(mA.x - Mo, mA.z - Mo), d1 = h2pack(mB.x - Mo, mB.z - Mo);
        asm("ex2.approx.f16x2 %0, %1;" : "=r"(w0) : "r"(d0));
        asm("ex2.approx.f16x2 %0, %1;" : "=r"(w1) : "r"(d1));
        const float2 f0 = __half22float2(*(const __half2*)&w0), f1 = __half22float2(*(const __half2*)&w1);
        Lp = fmaf(f0.x, mA.y, f0.y * mA.w) + fmaf(f1.x, mB.y, f1.y * mB.w);
      } else {
        const float c0 = ex2(mA.x - Mo), c1 = ex2(mA.z - Mo), c2 = ex2(mB.x - Mo), c3 = ex2(mB.z - Mo);
        w0 = h2pack(c0, c1); w1 = h2pack(c2, c3);
        Lp = fmaf(c0, mA.y, c1 * mA.w) + fmaf(c2, mB.y, c3 * mB.w);
      }
      if constexpr (OF8S && (OF8_ST & 2)) of8t[8] = of8_ck(w1);
      if constexpr (OF8S && (OF8_ST & 2)) of8t[19] = of8_ck(bq[7][1]);
      const uint32_t ak[4] = {w0, w0, w1, w1};            // A: every row = the 16 f16 weights
      float dq[8][4];
      #pragma unroll
      for (int j = 0; j < 8; ++j) { dq[j][0] = dq[j][1] = dq[j][2] = dq[j][3] = 0.f; mma16(dq[j], ak, bq[j][0], bq[j][1]); }
      float Lw = Lp + __shfl_xor_sync(0xffffffffu, Lp, 1);
      Lw += __shfl_xor_sync(0xffffffffu, Lw, 2);
      if constexpr (OF8S && (OF8_ST & 2)) of8t[9] = of8_ck(__float_as_uint(dq[7][1]));
      float o0g = 0.f, o1g = 0.f;
      if constexpr (OF8_SE) {                             // of8 r2: n-block g by a 3-level select tree, gated before the RMS
        const bool s1 = (g & 1) != 0, s2 = (g & 2) != 0, s4 = (g & 4) != 0;
        const float x01 = s1 ? dq[1][0] : dq[0][0], x23 = s1 ? dq[3][0] : dq[2][0], x45 = s1 ? dq[5][0] : dq[4][0], x67 = s1 ? dq[7][0] : dq[6][0];
        const float y01 = s1 ? dq[1][1] : dq[0][1], y23 = s1 ? dq[3][1] : dq[2][1], y45 = s1 ? dq[5][1] : dq[4][1], y67 = s1 ? dq[7][1] : dq[6][1];
        o0g = (s4 ? (s2 ? x67 : x45) : (s2 ? x23 : x01)) * g0;
        o1g = (s4 ? (s2 ? y67 : y45) : (s2 ? y23 : y01)) * g1;
      }
      float ss;
      if constexpr (OF8_SH) {                             // ss on the tensor pipe: C fragments of the fold are the A / B fragments here
        uint32_t pk[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) pk[j] = h2pack(dq[j][0], dq[j][1]);
        float e[4][4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint32_t a2[4] = {pk[2 * q], pk[2 * q], pk[2 * q + 1], pk[2 * q + 1]};
          e[q][0] = e[q][1] = e[q][2] = e[q][3] = 0.f;
          mma16(e[q], a2, pk[2 * q], pk[2 * q + 1]);
        }
        ss = (e[0][0] + e[1][0]) + (e[2][0] + e[3][0]);
      } else {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j += 2) { s0 = fmaf(dq[j][0], dq[j][0], s0); s1 = fmaf(dq[j][1], dq[j][1], s1); s2 = fmaf(dq[j + 1][0], dq[j + 1][0], s2); s3 = fmaf(dq[j + 1][1], dq[j + 1][1], s3); }
        ss = (s0 + s1) + (s2 + s3);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      }
      if constexpr (OF8S && (OF8_ST & 2)) of8t[10] = of8_ck(__float_as_uint(ss));
      const float c = Lw * ivs;
      const float rs = OF8_RQ ? of8_rsq(fmaf(ss, 1.f / 64.f, 1e-5f * c * c)) : rsqrtf(fmaf(ss, 1.f / 64.f, 1e-5f * c * c));
      if constexpr (OF8S && (OF8_ST & 2)) of8t[11] = of8_ck(__float_as_uint(rs));
      __nv_bfloat162 ov2;
      if constexpr (OF8_SE) ov2 = __floats2bfloat162_rn(o0g * rs, o1g * rs);
      else {
      float o0 = dq[0][0], o1 = dq[0][1];
      #pragma unroll
      for (int j = 1; j < 8; ++j) if (g == j) { o0 = dq[j][0]; o1 = dq[j][1]; }
      ov2 = __floats2bfloat162_rn(o0 * rs * g0, o1 * rs * g1);
      }
      if constexpr (OF8S && (OF8_ST & 2)) of8t[12] = of8_ck(*(const uint32_t*)&ov2);
      if (!warm1) *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + (grp * 16 + hsel * 8 + rk) * 64 + 2 * lane) = ov2;
      if constexpr (OF8S) of8t[13] = of8_ck(0u);
    } else
    if constexpr (L8SE) {
      const int h = lane >> 4, hl = lane & 15;
      float wq[8], lq_[8];
      float4 ov[8];
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int qq = 8 * h + q;
        if constexpr (C1H) {
          const float2 ml = *(const float2*)(qs + 4096 + 8 * qq); wq[q] = ml.x; lq_[q] = ml.y;
          const uint2 u = *(const uint2*)(qs + 2048 + qq * 128 + 8 * hl);
          const float2 f0 = __half22float2(*(const __half2*)&u.x), f1 = __half22float2(*(const __half2*)&u.y);
          ov[q] = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
        const float2 ml = *(const float2*)(slots + qq * 68 + 64); wq[q] = ml.x; lq_[q] = ml.y;
        ov[q] = *(const float4*)(slots + qq * 68 + 4 * hl);
        }
      }
      float M = fmaxf(fmaxf(fmaxf(wq[0], wq[4]), fmaxf(wq[1], wq[5])), fmaxf(fmaxf(wq[2], wq[6]), fmaxf(wq[3], wq[7])));
      M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 16));
      if constexpr (OF8S && (OF8_ST & 2)) of8t[7] = of8_ck(__float_as_uint(M));
      float l2[2] = {0.f, 0.f}, x2[2] = {0.f, 0.f}, y2[2] = {0.f, 0.f}, z2[2] = {0.f, 0.f}, u2[2] = {0.f, 0.f};
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float w = (C1H && !C1U) ? ex2(wq[q] - M) * lq_[q] : ex2(wq[q] - M);
        l2[q & 1] = (C1H && !C1U) ? l2[q & 1] + w : fmaf(w, lq_[q], l2[q & 1]); x2[q & 1] = fmaf(w, ov[q].x, x2[q & 1]); y2[q & 1] = fmaf(w, ov[q].y, y2[q & 1]);
        z2[q & 1] = fmaf(w, ov[q].z, z2[q & 1]); u2[q & 1] = fmaf(w, ov[q].w, u2[q & 1]);
      }
      Ls = l2[0] + l2[1];
      float b0 = x2[0] + x2[1], b1 = y2[0] + y2[1], b2 = z2[0] + z2[1], b3 = u2[0] + u2[1];
      Ls += __shfl_xor_sync(0xffffffff, Ls, 16); b0 += __shfl_xor_sync(0xffffffff, b0, 16); b1 += __shfl_xor_sync(0xffffffff, b1, 16);
      b2 += __shfl_xor_sync(0xffffffff, b2, 16); b3 += __shfl_xor_sync(0xffffffff, b3, 16);
      if constexpr (OF8S && (OF8_ST & 2)) of8t[9] = of8_ck(__float_as_uint(b3));
      float rs;
      if constexpr (C1D) {
        float ss = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
        #pragma unroll
        for (int o2 = 8; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
        if constexpr (OF8S && (OF8_ST & 2)) of8t[10] = of8_ck(__float_as_uint(ss));
        const float c = Ls * ivs;
        rs = rsqrtf(fmaf(ss, 1.f / 64.f, 1e-5f * c * c));
      } else {
      const float inv = __fdividef(vscale, Ls);
      b0 *= inv; b1 *= inv; b2 *= inv; b3 *= inv;
      float ss = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
      #pragma unroll
      for (int o2 = 8; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
      rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      }
      if constexpr (OF8S && (OF8_ST & 2)) of8t[11] = of8_ck(__float_as_uint(rs));
      a0 = (h ? b2 : b0) * rs; a1 = (h ? b3 : b1) * rs;
      if constexpr (OF8S) {
        const __nv_bfloat162 ov2 = __floats2bfloat162_rn(a0 * g0, a1 * g1);
        if constexpr ((OF8_ST & 2) != 0) of8t[12] = of8_ck(*(const uint32_t*)&ov2);
        if (!warm1) *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + (grp * 16 + (C1H ? hsel * 8 + rk : rk)) * 64 + 4 * hl + 2 * h) = ov2;
        of8t[13] = of8_ck(0u);
      } else
      if (!warm1) *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + (grp * 16 + (C1H ? hsel * 8 + rk : rk)) * 64 + 4 * hl + 2 * h) = __floats2bfloat162_rn(a0 * g0, a1 * g1);
    } else {
      float wq[16], lq_[16];
      float2 ov[16];
      #pragma unroll
      for (int q = 0; q < 16; ++q) {
        const float2 ml = *(const float2*)(slots + q * 68 + 64); wq[q] = ml.x; lq_[q] = ml.y;
        ov[q] = *(const float2*)(slots + q * 68 + 2 * lane);
      }
      float t8[8];
      #pragma unroll
      for (int q = 0; q < 8; ++q) t8[q] = fmaxf(wq[q], wq[q + 8]);
      #pragma unroll
      for (int q = 0; q < 4; ++q) t8[q] = fmaxf(t8[q], t8[q + 4]);
      const float M = fmaxf(fmaxf(t8[0], t8[2]), fmaxf(t8[1], t8[3]));
      float l4[4] = {0.f, 0.f, 0.f, 0.f}, x4[4] = {0.f, 0.f, 0.f, 0.f}, y4[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int q = 0; q < 16; ++q) {
        const float w = ex2(wq[q] - M);
        l4[q & 3] = fmaf(w, lq_[q], l4[q & 3]); x4[q & 3] = fmaf(w, ov[q].x, x4[q & 3]); y4[q & 3] = fmaf(w, ov[q].y, y4[q & 3]);
      }
      Ls = (l4[0] + l4[1]) + (l4[2] + l4[3]);
      const float inv = __fdividef(vscale, Ls);
      a0 = ((x4[0] + x4[1]) + (x4[2] + x4[3])) * inv; a1 = ((y4[0] + y4[1]) + (y4[2] + y4[3])) * inv;
      float ss = a0 * a0 + a1 * a1;
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      if (!warm1) *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + (grp * 16 + rk) * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
    }
  } else
  if (warp < RPR) {
    CUSCOPE_BEGIN(10);
    const int hr = rk * RPR + warp;
    float wq[16], lq_[16], M = -1e30f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) {
      wq[q] = -1e30f; lq_[q] = 0.f;
      if (q < CL) { const float2 ml = *(const float2*)(slots + (q * RPR + warp) * 68 + 64); wq[q] = ml.x; lq_[q] = ml.y; }
    }
    float2 ov[16];
    #pragma unroll
    for (int q = 0; q < 16; ++q) ov[q] = q < CL ? *(const float2*)(slots + (q * RPR + warp) * 68 + 2 * lane) : make_float2(0.f, 0.f);
    {
      float t8[8];
      #pragma unroll
      for (int q = 0; q < 8; ++q) t8[q] = fmaxf(wq[q], wq[q + 8]);
      #pragma unroll
      for (int q = 0; q < 4; ++q) t8[q] = fmaxf(t8[q], t8[q + 4]);
      M = fmaxf(fmaxf(t8[0], t8[2]), fmaxf(t8[1], t8[3]));
    }
    float l4[4] = {0.f, 0.f, 0.f, 0.f}, x4[4] = {0.f, 0.f, 0.f, 0.f}, y4[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int q = 0; q < 16; ++q) {
      const float w = ex2(wq[q] - M);
      l4[q & 3] = fmaf(w, lq_[q], l4[q & 3]); x4[q & 3] = fmaf(w, ov[q].x, x4[q & 3]); y4[q & 3] = fmaf(w, ov[q].y, y4[q & 3]);
    }
    const float Ls = (l4[0] + l4[1]) + (l4[2] + l4[3]);
    CUSCOPE_END(10);
    CUSCOPE_BEGIN(11);
    float a0 = (x4[0] + x4[1]) + (x4[2] + x4[3]), a1 = (y4[0] + y4[1]) + (y4[2] + y4[3]);
    CUSCOPE_END(11);
    CUSCOPE_BEGIN(12);
    const float inv = __fdividef(vscale, Ls);
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    *(__nv_bfloat162*)(p.out + (size_t)b * HQ * 64 + (grp * 16 + hr) * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * rs * g0, a1 * rs * g1);
    CUSCOPE_END(12);
  }
  CUSCOPE_END(9);
  }
  if constexpr (WB1S) if (p.dbg && lane == 0) {            // wb1: stamps out
    if (warp != 0 || WB1NO) wbt[10] = wb1_ck(0u);
    long long* d_ = p.dbg + 131072 + ((size_t)blockIdx.x * 5 + warp) * 16;
    #pragma unroll
    for (int q = 0; q < 15; ++q) d_[q] = (long long)wbt[q];
    if constexpr (!WB1T) if (warp == 0) {                 // wb2: no timing warp: warp 0 aligns its CTA's clock to a globaltimer edge
      const long long ga = gtime(); long long gb; uint32_t cb_;
      do { __nanosleep(20); gb = gtime(); cb_ = wb1_ck(0u); } while (gb == ga);
      unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));
      long long* e_ = p.dbg + 131072 + ((size_t)blockIdx.x * 5 + 4) * 16;
      e_[9] = sm_; e_[10] = wbg0; e_[12] = gb; e_[13] = (long long)cb_;
    }
  }
  PE1_OUT();
  if constexpr (OF8S) if (p.dbg && lane == 0) {          // of8: stamps out; warp 0 then catches a globaltimer edge
    long long* d_ = p.dbg + 131072 + (((size_t)blockIdx.x * gridDim.y + blockIdx.y) * NW + warp) * 20;
    #pragma unroll
    for (int q = 0; q < 14; ++q) d_[q] = (long long)of8t[q];
    d_[18] = (long long)of8t[18]; d_[19] = (long long)of8t[19];
    if (warp == 0) {
      const long long ga = gtime(); long long gb; unsigned long long cb_;
      do { __nanosleep(20); gb = gtime(); cb_ = of8_ck(0u); } while (gb == ga);
      unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));
      d_[14] = gb; d_[15] = (long long)cb_; d_[16] = of8g0; d_[17] = (long long)sm_;
    }
  }
  STAMP(7);
  DBGX(if (p.dbg && tid == 0) { const size_t o_ = ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16; p.dbg[o_ + 13] = (long long)p2dv[0]; p.dbg[o_ + 14] = (long long)p2dv[1]; p.dbg[o_ + 12] = (long long)p2dv[2]; })
  CUSCOPE_FINISH();
}

#if (N1_A || N1_B)
int64_t sl1_clusters(int64_t cl, int64_t nw) {
  const int sm = 4 * 8192 + 2048 + (SL4_DIRECT_FOR(nw) ? 8704 : 16 * 68 * 4) + 16 + ((P2_D & 96) && nw == 4 ? 128 : 0) + (nw == 4 ? 128 * ID5_SB : 0);   // id5 PS / GA: stash
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cl * 64, 1); cfg.blockDim = dim3(nw * 32 + ((WB1_TW && nw == 4) ? 32 : 0)); cfg.dynamicSmemBytes = sm;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  int n = 0;
#if N1_B
  if (nw == 4) { cudaFuncSetAttribute(sl1_kernel<4>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaFuncSetAttribute(sl1_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); cudaOccupancyMaxActiveClusters(&n, sl1_kernel<4>, &cfg); }
#endif
#if N1_A
  if (nw != 4) { cudaFuncSetAttribute(sl1_kernel<8>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaFuncSetAttribute(sl1_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); cudaOccupancyMaxActiveClusters(&n, sl1_kernel<8>, &cfg); }
#endif
  return n;
}
#endif


#if (N1_A || N1_B)
void attn_sl1(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
              int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t cl, int64_t nw,
              double qk_factor, double sm_scale, torch::Tensor dbg) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = invf.numel() ? invf.data_ptr<float>() : nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = 1;
  TORCH_CHECK(!SL4_DIRECT_FOR(nw) || cl == 16, "sl4 direct push needs clusters of 16");
  TORCH_CHECK(!(J1_FRONT & 1) || nw != 4 || cl == 16, "j1 front: sl1<4> needs clusters of 16");
  TORCH_CHECK(!J5_CL16 || nw != 8 || cl == 16 || I3_SL8, "j5: sl1<8> J5_CL16 needs clusters of 16");
  const int sm = 4 * 8192 + 2048 + (SL4_DIRECT_FOR(nw) ? 8704 : 16 * 68 * 4) + 16 + ((P2_D & 96) && nw == 4 ? 128 : 0) + (nw == 4 ? 128 * ID5_SB : 0);   // id5 PS / GA: stash
  static bool init4 = false, init8 = false;
#if N1_B
  if (nw == 4 && !init4) { cudaFuncSetAttribute(sl1_kernel<4>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaFuncSetAttribute(sl1_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 8192 + 2048 + 128 * 66 * 4); init4 = true; }
#endif
#if N1_A
  if (nw == 8 && !init8) { cudaFuncSetAttribute(sl1_kernel<8>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaFuncSetAttribute(sl1_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 8192 + 2048 + 128 * 66 * 4); init8 = true; }
#endif
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * cl, (C1_ON && nw == 8) ? HKV : HKV / 2); cfg.blockDim = dim3(nw * 32 + ((WB1_TW && nw == 4) ? 32 : 0)); cfg.dynamicSmemBytes = sm;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
#if N1_B
  if (nw == 4 && (Q1_O & 128) && B > Q1_WB) {
    static bool init41 = false;
    if (!init41) { cudaFuncSetAttribute(sl1_kernel<4, 1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaFuncSetAttribute(sl1_kernel<4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 8192 + 2048 + 128 * 66 * 4); init41 = true; }
    cudaLaunchKernelEx(&cfg, sl1_kernel<4, 1>, p);
  } else
  if (nw == 4) cudaLaunchKernelEx(&cfg, sl1_kernel<4>, p);
#endif
#if N1_A
  if (nw != 4) cudaLaunchKernelEx(&cfg, sl1_kernel<8>, p);
#endif
}
#endif


#if N1_D
int64_t occ(int64_t L) {
  int n = 0;
  if (L == 99) { cudaFuncSetAttribute(fk8p_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Fk8pCfg::SMEM);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fk8p_kernel, Fk8pCfg::NT, Fk8pCfg::SMEM); return n; }
  if (L == 1) { cudaFuncSetAttribute(attn_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<1>::SMEM);
    cudaFuncSetAttribute(attn_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, attn_kernel<1>, Cfg<1>::NT, Cfg<1>::SMEM); }
  else { cudaFuncSetAttribute(attn_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<8>::SMEM);
    cudaFuncSetAttribute(attn_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, attn_kernel<8>, Cfg<8>::NT, Cfg<8>::SMEM); }
  return n;
}
#endif

#if N1_D
void attn(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
          torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
          torch::Tensor ws, torch::Tensor cnt, int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page,
          int64_t window, int64_t nctas, int64_t minch, double qk_factor, double sm_scale, torch::Tensor dbg, int64_t flat,
          torch::Tensor tab, torch::Tensor wsf) {
  Params p;
  p.wsf = wsf.numel() ? wsf.data_ptr<float>() : nullptr;
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = invf.numel() ? invf.data_ptr<float>() : nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr(); p.ws = ws.data_ptr<float>(); p.ws2 = ws.data_ptr<float>() + ws.numel() / 2; p.cnt = cnt.data_ptr<int>();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.pts = pt.size(1); p.minch = minch;
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = L; p.flat = (int)(flat & 1); p.cont = (int)((flat >> 1) & 1); p.spn = (int)(flat >> 8); p.tab = tab.numel() ? tab.data_ptr<int>() : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(nctas, HKV / 2);
  if (L == 1 && p.tab) {
    using C = Cfg<1>;
    static bool init2 = false;
    if (!init2) {
      cudaFuncSetAttribute(af1c_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
      cudaFuncSetAttribute(af1c_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(af1m_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, AF1M_SMEM);
      init2 = true;
    }
    af1c_kernel<<<grid, C::NT, C::SMEM, stream>>>(p);
    if (A1_FLATM && p.wsf) return;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(B * (HKV / 2)); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = AF1M_SMEM; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = A1_PDL ? 1 : 0;
    cfg.gridDim = dim3(B * (HKV / 2) * AF1P_NSL); cfg.blockDim = dim3(32 * (16 / AF1P_NSL)); cfg.dynamicSmemBytes = 0;
    cudaLaunchKernelEx(&cfg, af1p_kernel, p);
    return;
  }
  if (L == 1) {
    using C = Cfg<1>;
    static bool init = false;
    if (!init) { cudaFuncSetAttribute(attn_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM); cudaFuncSetAttribute(attn_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); init = true; }
    attn_kernel<1><<<grid, C::NT, C::SMEM, stream>>>(p);
  } else {
    using C = Cfg<8>;
    static bool init = false;
    if (!init) { cudaFuncSetAttribute(attn_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM); cudaFuncSetAttribute(attn_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); init = true; }
    attn_kernel<8><<<grid, C::NT, C::SMEM, stream>>>(p);
  }
}
#endif


#ifdef OKC_KDEBUG
#define G2ST(i, v) do { if (p.dbg) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + (i)] = (v); } while (0)
#define G2DBG(...) __VA_ARGS__
#else
#define G2ST(i, v) do { } while (0)
#define G2DBG(...)
#endif
#ifdef OKC_KDEBUG
#define J2S(i, f) do { if (p.dbg && (i) < 255) p.dbg[65536 + ((size_t)(blockIdx.x * gridDim.y + blockIdx.y) * 256 + (i)) * 16 + (f)] = clock64(); } while (0)
#define J2H(f, v) do { if (p.dbg) p.dbg[65536 + ((size_t)(blockIdx.x * gridDim.y + blockIdx.y) * 256 + 255) * 16 + (f)] = (v); } while (0)
#else
#define J2S(i, f) do { } while (0)
#define J2H(f, v) do { } while (0)
#endif
constexpr int G2_CH = 0, G2_DONE = 1024, G2_NP = 2048, G2_MW = 3072, G2_GT = 4096;
template <int L, int RO = 0> struct G2Cfg {
  static constexpr int R = RO ? RO : ((L == 1) ? G2_R1 : G2_R8);
  static constexpr int TB = 64 * 128;
  static constexpr int RING = 0;
  static constexpr int NEWR = (L == 1) ? 16 : 8;
  static constexpr int NEWV = NEWR * 128;
  static constexpr int NEW = RING + R * 2 * TB;
  static constexpr int VT = NEW + 2 * NEWV;
  static constexpr int VTB = (L == 1) ? 0 : 2 * P8_VTH;
  static constexpr int Q = VT + VTB;
  static constexpr int QH = 4096;
  static constexpr int QB = (L == 1) ? 2048 : 8192;
  static constexpr int RED = Q + QB;
  static constexpr int REDB = (L == 1) ? 8 * 8 * 66 * 4 : 0;
  static constexpr int META = RED + REDB;
  static constexpr int NX = META + R * 16 + 16;
  static constexpr int BAR = NX + 1040;
  static constexpr int SMEM = BAR + 2 * R * 8;
  static constexpr int ROWS = 16 * L;
  static constexpr int PBB = ROWS * 136;
};
#ifdef OKC_KDEBUG
__device__ __forceinline__ long long gtime_m() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
#define S1W(v) do { if ((v) == 0x7ffffffe) *(volatile long long*)&p.dbg[1] = 0; } while (0)
#endif
DEV int j2_atom(int* a, int v) {
  (void)v;
  return (int)atomicInc((unsigned*)a, 0x7fffffffu);
}
DEV int j2_atom_l0(int* a) {
  int r;
  asm volatile("{\n.reg .pred P;\n.reg .u32 L;\nmov.u32 L, %%laneid;\nsetp.eq.u32 P, L, 0;\nmov.u32 %0, 0;\n@P atom.global.inc.u32 %0, [%1], %2;\n}\n"
               : "=r"(r) : "l"(a), "r"(0x7fffffffu) : "memory");
  return r;
}
#ifndef S1_FL
#define S1_FL 0
#endif
#ifndef S1_QP
#define S1_QP 0
#endif
#ifndef S1_QP8
#define S1_QP8 0
#endif
#if S1_QP
#else
#endif
DEV void s1_entcp(uint32_t dst, const int* ptab, int ts, int ntc, int kt, int n, int pw, int lane) {
  const int kq = ts + kt * TILE + pw * 16 + (lane & 15);
  const bool ok = kt < ntc && kq < n;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(ptab + (ok ? kq : 0)), "r"(ok ? 4 : 0) : "memory");
}
DEV void s1_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEV void s1_tile(const Params& p, uint32_t slot, uint32_t tby, uint32_t bar, uint32_t meta, int esel, int ebase, int n0, int tb,
                 int my, int grp, int pw, int lane) {
  const int rs = lane >> 3, ch = lane & 7;
  const uint32_t o0 = pw * 2048 + rs * 128 + ((ch ^ rs) << 4);
  const uint8_t* kb = p.kc + grp * 128 + ch * 16;
  const uint8_t* vbp = p.vc + grp * 128 + ch * 16;
  const uint32_t rowB = (uint32_t)p.HKV * 64u;
  const int nv = min(TILE, n0 - tb) - pw * 16;
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const bool ok = 4 * q + rs < nv;
    const int rv = __shfl_sync(0xffffffff, esel, ebase + 4 * q + rs);
    const int r = ok ? rv : 0;
    const uint32_t sz = ok ? 16u : 0u;
    const uint32_t d = slot + ((q & 1) ? (o0 ^ 64u) : o0) + q * 512;
    cp16z(d, kb + (size_t)(uint32_t)r * rowB, sz);
    cp16z(d + tby, vbp + (size_t)(uint32_t)r * rowB, sz);
  }
  cp_mb_arrive(bar);
  if (pw == 0 && lane == 0) {
    asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};\n" :: "r"(meta), "r"(tb), "r"(my), "r"(0), "r"(0) : "memory");
    fk_arrive(bar);
  }
}
DEV int g2_nsplit(int b, int nc, int B) { return nc / B + (b < nc % B ? 1 : 0); }

template <int L, int RO = 0>
#define P4_UPL(x) up_lo1(x)
#define P4_UPH(x) up_hi1(x)
#define P4_VFRAG(a, x, y) const uint32_t e0 = __byte_perm(x, 0, 0x3120), e1 = __byte_perm(y, 0, 0x3120); uint32_t a[4] = {up_lo1(e0), up_hi1(e0), up_lo1(e1), up_hi1(e1)}
__global__ void __launch_bounds__(384, 2) g2_kernel(Params p) {
  using C = G2Cfg<L, RO>;
  constexpr int R = C::R, CKT = G2_CKT, MAXS = G2_MAXS, PBB = C::PBB;
  extern __shared__ __align__(1024) uint8_t smem[];
  CUSCOPE_INIT();
  CUSCOPE_BEGIN(1);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  G2DBG(if (tid == 0) { unsigned smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_)); J2H(0, (long long)smid_); J2H(1, clock64()); J2H(2, gtime()); })
  const int ci = blockIdx.x, grp = blockIdx.y, G2 = gridDim.y, B = p.B;
  __shared__ int s_pre[121], s_spre[121], s_bc;
  const int nc = G2_PROP ? (int)gridDim.x - B : (int)gridDim.x;
  int b = ci % B, split = ci / B, nsplit = g2_nsplit(b, nc, B);
  auto nsp = [&](int x) -> int { return G2_PROP ? s_spre[x + 1] - s_spre[x] : g2_nsplit(x, nc, B); };
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  int4* meta = (int4*)(smem + C::META);
  volatile int* s_pc = (volatile int*)(meta + R);
  const uint32_t bar0 = smem_u32(smem + C::BAR);
  int e0 = 0, e1 = 0, pend0 = 0, pend0b = 0;
  const int pw = warp - 8;
  if (!G2_PROP && warp >= 8 && !(S1_FL && L == 1)) {
    const int* ptab = p.page_table + (size_t)b * p.pts;
    const int lim = p.pts * p.page;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int kq = split * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
      int r = 0;
      if (2 * (lane >> 4) + k < CKT && kq < lim) r = (p.page == 1) ? __ldg(ptab + kq) : __ldg(ptab + kq / p.page) * p.page + kq % p.page;
      if (k) e1 = r; else e0 = r;
    }
    if (J2_ATOM & 2) { if (pw == 0) pend0 = j2_atom_l0(p.cnt + G2_CH + b * G2 + grp); }
    else if (pw == 0 && lane == 0) { pend0 = atomicAdd(p.cnt + G2_CH + b * G2 + grp, 1); if (G2_AHEAD == 3) pend0b = atomicAdd(p.cnt + G2_CH + b * G2 + grp, 1); }
    G2DBG(if (pw == 0 && lane == 0) { S1W(e0); J2H(8, gtime_m()); })
  }
#if S1_QP
  float s1ks = 1.f, s1vs = 1.f;
  if (L == 1 && warp < 8) {
    const int nrows = 16 + ((split == nsplit - 1) ? 4 : 0), r = tid >> 3, c8 = tid & 7;
    s1ks = __ldg(p.k_scale); s1vs = __ldg(p.v_scale);
    if (r < nrows) {
      int j, col;
      if (r < 16) { j = r >> 4; col = (grp * 16 + (r & 15)) * 64; }
      else { int rr = r - 16; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (grp * 2 + (rr & 1)) * 64; }
      const uint32_t sg = smem_u32(smem + C::RED);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sg + tid * 16), "l"(p.qkv + (size_t)(b * L + j) * qkvW + col + 8 * c8) : "memory");
      if (r >= 16) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sg + 4096 + tid * 8), "l"(p.cache_loc + b * L + j) : "memory");
    }
  }
#endif
  if (warp == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int bb = b0 + lane, nn = 0;
      if (bb < B) nn = p.seq_lens[bb];
      int x = nn;
      #pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o2); if (lane >= o2) x += y; }
      if (bb < B) s_pre[bb] = run + x - nn;
      run += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) s_pre[B] = run;
    G2DBG(if (lane == 0) { S1W(run); J2H(6, gtime_m()); })
  }
  if (tid == 0 && !(S1_FL && L == 1 && !G2_PROP)) {
    for (int i = 0; i < R; ++i) { mb_init(bar0 + 8 * i, 129); mb_init(bar0 + 8 * (R + i), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
#if S1_FL
  if (L == 1 && !G2_PROP) {
    if (warp == 0) s1_bar_arrive(5, 160);
    if (warp < 8) fk_nbar(0, 384);
  } else __syncthreads();
#else
  __syncthreads();
#endif
  G2DBG(if (tid == 0) J2H(7, gtime_m());)
  CUSCOPE_END(1);
  if (G2_TRIG) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // merge CTAs take the SMs this grid leaves
  if (warp >= 8) {
#if S1_FL
    if (L == 1 && !G2_PROP) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 48;\n" ::: "memory");
      volatile int* s1x = (volatile int*)(smem + C::NX);
      const int* ptab = p.page_table + (size_t)b * p.pts;
      const int s1n0 = __ldg(p.seq_lens + b);
      if (true) {
        const int lim = p.pts * p.page;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int kq = split * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
          int r = 0;
          if (2 * (lane >> 4) + k < CKT && kq < lim) r = (p.page == 1) ? __ldg(ptab + kq) : __ldg(ptab + kq / p.page) * p.page + kq % p.page;
          if (k) e1 = r; else e0 = r;
        }
        if (J2_ATOM & 2) { if (pw == 0) pend0 = j2_atom_l0(p.cnt + G2_CH + b * G2 + grp); } else if (pw == 0 && lane == 0) pend0 = atomicAdd(p.cnt + G2_CH + b * G2 + grp, 1);
      }
      if (pw == 0 && lane == 0) {
        for (int i = 0; i < R; ++i) { mb_init(bar0 + 8 * i, 129); mb_init(bar0 + 8 * (R + i), 8); }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      }
      fk_nbar(4, 128);
      s1_bar_arrive(0, 384);
      G2DBG(if (pw == 0 && lane == 0) J2H(11, gtime_m());)
      const bool s1full = true && p.page == 1 && s1n0 > split * (CKT * TILE) + (CKT - 1) * TILE;
      if (pw == 0 && lane == 0) s1x[2] = s1full ? s1n0 : -1;
      if (s1full) {
        const uint32_t rg = smem_u32(smem + C::RING);
        s1_tile(p, rg, C::TB, bar0, smem_u32(meta), e0, 0, s1n0, split * (CKT * TILE), 0, grp, pw, lane);
        G2DBG(if (pw == 0 && lane == 0) { S1W(e0); J2H(8, gtime_m()); J2S(0, 2); G2ST(1, gtime()); })
        if (pw == 0 && lane == 0) s_pc[0] = pend0 + nsplit;
        fk_nbar(4, 128);
        const int s1c = s_pc[0];
        G2DBG(if (pw == 0 && lane == 0) { S1W(s1c); J2H(10, gtime_m()); })
        if (s1c < (s1n0 + CKT * TILE - 1) / (CKT * TILE)) {
          s1_entcp(smem_u32(smem + C::NX) + 16 + 4 * (pw * 32 + lane), ptab, s1c * (CKT * TILE), CKT, 2 * (lane >> 4), s1n0, pw, lane);
          s1_entcp(smem_u32(smem + C::NX) + 16 + 512 + 4 * (pw * 32 + lane), ptab, s1c * (CKT * TILE), CKT, 2 * (lane >> 4) + 1, s1n0, pw, lane);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          if (J2_ATOM & 1) { if (pw == 0) pend0 = j2_atom_l0(p.cnt + G2_CH + b * G2 + grp); } else if (pw == 0 && lane == 0) pend0 = atomicAdd(p.cnt + G2_CH + b * G2 + grp, 1);
        }
        #pragma unroll 1
        for (int tt = 1; tt < CKT; ++tt) {
          s1_tile(p, rg + tt * 2 * C::TB, C::TB, bar0 + 8 * tt, smem_u32(meta + tt), (tt & 1) ? e1 : e0, 16 * (tt >> 1),
                  s1n0, split * (CKT * TILE) + tt * TILE, 0, grp, pw, lane);
          G2DBG(if (pw == 0 && lane == 0) J2S(tt, 2);)
        }
      }
      fk_nbar(5, 160);
    } else
#endif
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(L == 1 ? 48 : 32) : "memory");   // q=1 consumers need < 96
    const int rs = lane >> 3, ch = lane & 7;
    const uint32_t o0 = pw * 2048 + rs * 128 + ((ch ^ rs) << 4), o1 = pw * 2048 + rs * 128 + ((ch ^ (rs + 4)) << 4);
    const uint32_t ring = smem_u32(smem + C::RING);
    const uint8_t* kb = p.kc + grp * 128 + ch * 16;
    const uint8_t* vbp = p.vc + grp * 128 + ch * 16;
    int gk = 0, vb = b, vsplit = nsplit;
    int cA = split, pend = pend0, pend2 = pend0b;
#if S1_FL
    if (L == 1 && !G2_PROP && ((volatile int*)(smem + C::NX))[2] >= 0) {
      volatile int* s1x = (volatile int*)(smem + C::NX);
      gk = CKT; cA = s_pc[0];
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");   // the resolved chunk's entries (the flood's copies are never committed)
      e0 = s1x[4 + pw * 32 + lane]; e1 = s1x[4 + 128 + pw * 32 + lane];
    }
#endif
    if (pw == 0 && lane == 0) { G2ST(0, gtime()); T6ST(0, gtime()); }
    G2DBG(long long st_scan = 0; int st_fail = 0, st_ch = 0, st_sch = 0;)
    volatile int* s_nx = (volatile int*)(smem + C::NX);
    auto scan = [&]() {
      int nb2 = -1, c0 = 0;
      for (int att = 0; att < 2 && nb2 < 0; ++att) {
        int rem_l = 0, cand_l = 0;
        for (int d0 = 0; d0 < B; d0 += 32) {
          const int cand = d0 + lane;
          if (cand < B) {
            const int nn = s_pre[cand + 1] - s_pre[cand];
            const int r = (nn + CKT * TILE - 1) / (CKT * TILE) - nsp(cand) - *(volatile int*)(p.cnt + G2_CH + cand * G2 + grp);
            if (r > rem_l) { rem_l = r; cand_l = cand; }
          }
        }
        const int rmax = __reduce_max_sync(0xffffffffu, rem_l);
        if (rmax == 0) break;
        const unsigned msk = __ballot_sync(0xffffffffu, 2 * rem_l >= rmax);
        const int npos = __popc(msk);
        for (int j = 0; j < 4 && j < npos && nb2 < 0; ++j) {
          const int src = __fns(msk, 0, (ci + j) % npos + 1);
          const int cd = __shfl_sync(0xffffffff, cand_l, src);
          int c = 0;
          if (lane == 0) c = atomicAdd(p.cnt + G2_CH + cd * G2 + grp, 1);
          c = __shfl_sync(0xffffffff, c, 0) + nsp(cd);
          const int nn = s_pre[cd + 1] - s_pre[cd];
          if (c < (nn + CKT * TILE - 1) / (CKT * TILE)) { nb2 = cd; c0 = c; } G2DBG(else ++st_fail;)
        }
      }
      if (lane == 0) { s_nx[0] = nb2; s_nx[1] = c0; }
    };
    for (int visit = 0; ; ++visit) {
      CUSCOPE_BEGIN(6);
      const int n = s_pre[vb + 1] - s_pre[vb];
      const int start = __ldg(p.seq_lens + vb) - n;
      const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
      int* ccnt = p.cnt + G2_CH + vb * G2 + grp;
      const int* ptab = p.page_table + (size_t)vb * p.pts;
      auto ldc = [&](int c, int k) -> int {
        const int kq = c * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
        int r = 0;
        if (c < nchunk && 2 * (lane >> 4) + k < CKT && kq < n) {
          const int pos = start + kq;
          if (p.page == 1) r = __ldg(ptab + pos);
          else r = __ldg(ptab + pos / p.page) * p.page + pos % p.page;
        }
        return r;
      };
      if (G2_PROP && visit == 0) { e0 = ldc(cA, 0); e1 = ldc(cA, 1); if (pw == 0 && lane == 0) { pend = j2_atom(ccnt, 1); if (G2_AHEAD == 3) pend2 = j2_atom(ccnt, 1); } }
      int units = 0, t = 0, cN = -1, f0 = 0, f1 = 0, rsn = 0;
      bool known = false, inflight = true;
#if S1_FL
      if (L == 1 && !G2_PROP && visit == 0 && gk != 0) { units = 1; rsn = 1; }
#endif
      while (cA < nchunk) {
        const int ntc = min(CKT, (n - cA * (CKT * TILE) + TILE - 1) / TILE);
        if (t == 0) ++units;
        if (G2_AHEAD == 1 && t == 0 && !inflight) { if (pw == 0 && lane == 0) pend = j2_atom(ccnt, 1); inflight = true; }
        if (!known && t == max(0, ntc - (G2_AHEAD >= 2 ? 3 : 2))) {
          G2DBG(if (pw == 0 && lane == 0) J2S(gk, 8);)
          if (pw == 0 && lane == 0) s_pc[rsn & 1] = pend + vsplit;
          G2DBG(if (pw == 0 && lane == 0) J2S(gk, 9);)
          fk_nbar(4, 128);
          G2DBG(if (pw == 0 && lane == 0) J2S(gk, 10);)
          cN = s_pc[rsn & 1]; known = true; ++rsn; inflight = false;
          if (cN < nchunk) {
            if (G2_AHEAD == 2) { if (J2_ATOM & 1) { if (pw == 0) pend = j2_atom_l0(ccnt); } else if (pw == 0 && lane == 0) pend = atomicAdd(ccnt, 1); inflight = true; }
            if (G2_AHEAD == 3) { if (pw == 0 && lane == 0) { pend = pend2; pend2 = j2_atom(ccnt, 1); } inflight = true; }
            f0 = ldc(cN, 0); f1 = ldc(cN, 1);
          }
          G2DBG(if (pw == 0 && lane == 0) J2S(gk, 11);)
        }
        const int esel = (t & 1) ? e1 : e0, ebase = 16 * (t >> 1);
        const int tb = cA * (CKT * TILE) + t * TILE;
        const int nv = min(TILE, n - tb) - pw * 16;
        const int slot = gk % R;
        G2DBG(if (pw == 0 && lane == 0) J2S(gk, 0);)
        if (gk >= R) mb_waitp(bar0 + 8 * (R + slot), ((gk / R) - 1) & 1);
        G2DBG(if (pw == 0 && lane == 0) J2S(gk, 1); if (pw == 3 && lane == 0) J2S(gk, 13);)
        const uint32_t sb = ring + slot * 2 * C::TB;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const bool ok = 4 * q + rs < nv;
          const int rv = __shfl_sync(0xffffffff, esel, ebase + 4 * q + rs);
          const int r = ok ? rv : 0;
          const uint32_t sz = ok ? 16u : 0u;
          const uint32_t d = sb + ((q & 1) ? o1 : o0) + q * 512;
          cp16z(d, kb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
          cp16z(d + C::TB, vbp + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
        }
        cp_mb_arrive(bar0 + 8 * slot);
        if (pw == 0 && lane == 0) { meta[slot] = make_int4(tb, 0, 0, 0); fk_arrive(bar0 + 8 * slot); G2DBG(J2S(gk, 2);) }
        G2DBG(if (pw == 3 && lane == 0) J2S(gk, 12);)
        if (gk == 0 && pw == 0 && lane == 0) G2ST(1, gtime());
        G2DBG(if (gk == 0 && pw == 0 && lane == 0) { S1W(pend); J2H(9, gtime_m()); })
        ++gk;
        if (t + 1 == ntc) { cA = cN < nchunk ? cN : nchunk; e0 = f0; e1 = f1; t = 0; known = false; }
        else ++t;
      }
      if (pw == 0 && lane == 0 && visit == 0) G2ST(2, gtime());
      G2DBG(st_ch += units; if (visit > 0) st_sch += units; const long long t0s = gtime();)
      int npi = 0;
      if (J2_ATOM & 8) { if (G2_FL && pw == 0 && (units > 0 || visit == 0)) npi = j2_atom_l0(p.cnt + G2_NP + vb * G2 + grp); }
      else if (G2_FL && pw == 0 && lane == 0 && (units > 0 || visit == 0)) npi = atomicAdd(p.cnt + G2_NP + vb * G2 + grp, 1);
      if (pw == 0) scan();
      G2DBG(if (pw == 0 && lane == 0) { st_scan += gtime() - t0s; if (visit == 0) G2ST(3, gtime()); })
      fk_nbar(4, 128);
      const int nb2 = s_nx[0];
      cA = s_nx[1];
      if (nb2 >= 0) {
        const int n2 = s_pre[nb2 + 1] - s_pre[nb2];
        const int st2 = __ldg(p.seq_lens + nb2) - n2;
        const int* pt2 = p.page_table + (size_t)nb2 * p.pts;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int kq = cA * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
          int r = 0;
          if (2 * (lane >> 4) + k < CKT && kq < n2) { const int pos = st2 + kq; r = (p.page == 1) ? __ldg(pt2 + pos) : __ldg(pt2 + pos / p.page) * p.page + pos % p.page; }
          if (k) e1 = r; else e0 = r;
        }
        if (J2_ATOM & 4) { if (pw == 0) pend = j2_atom_l0(p.cnt + G2_CH + nb2 * G2 + grp); }
        else if (pw == 0 && lane == 0) { pend = atomicAdd(p.cnt + G2_CH + nb2 * G2 + grp, 1); if (G2_AHEAD == 3) pend2 = atomicAdd(p.cnt + G2_CH + nb2 * G2 + grp, 1); }
      }
      {
        const int slot = gk % R;
        G2DBG(if (pw == 0 && lane == 0) J2S(gk, 0);)
        if (gk >= R) mb_waitp(bar0 + 8 * (R + slot), ((gk / R) - 1) & 1);
        G2DBG(if (pw == 0 && lane == 0) J2S(gk, 1);)
        if (pw == 0 && lane == 0) meta[slot] = make_int4(-1, units, nb2, npi);
        __syncwarp();
        fk_arrive(bar0 + 8 * slot);
        if (pw == 0 && lane == 0) { fk_arrive(bar0 + 8 * slot); G2DBG(J2S(gk, 2); J2H(3, gk);) }
        ++gk;
      }
      fk_nbar(4, 128);
      CUSCOPE_END(6);
      T6X(if (nb2 < 0 && pw == 0 && lane == 0) { T6ST(4, visit + 1); T6ST(5, gtime()); })
      if (nb2 < 0) { if (pw == 0 && lane == 0) { G2ST(4, visit + 1); G2ST(5, gtime()); G2ST(8, st_ch); G2ST(9, st_fail); G2ST(10, st_scan); G2ST(11, st_sch); } break; }
      vb = nb2; vsplit = nsp(vb);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(L == 1 ? 96 : 104) : "memory");
  const int g = lane >> 2, t = lane & 3;
#if S1_QP
  const float kscale = (L == 1) ? s1ks : *p.k_scale, vscale = (L == 1) ? s1vs : *p.v_scale;
#else
  const float kscale = *p.k_scale, vscale = *p.v_scale;
#endif
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  uint8_t* qs = smem + C::Q;
  uint8_t* nt_s = smem + C::NEW;
  int kc = 0;
  int vb = b;
  G2DBG(long long st_pro = 0, st_fl = 0;)
  const int cw = __shfl_sync(0xffffffffu, warp, 0);
  const int h_w = (L == 8) ? (cw >> 2) : (cw & 1), mt = cw & 3, ws = cw >> 1;
  uint8_t* vt = smem + C::VT;
  const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
  const uint32_t sl2h = h2bc(sl2);
  const uint32_t dlo_k = ((smem_u32(smem + C::RING) + h_w * 64) & 0x3FFFF) >> 4 | 0x10000u;
  if (L == 8) for (int i = tid; i < 512; i += 256) *(uint32_t*)(vt + (i >> 8) * P8_VTH + 8192 + (i & 255) * 4) = 0x38383838u;
  const uint32_t dlo_v8 = ((smem_u32(vt) + h_w * P8_VTH) & 0x3FFFF) >> 4 | 0x10000u;
#define G2_VDESC8(kk) DMK(dlo_v8 + (kk) * 2u)
  const uint32_t vx_loff = (uint32_t)((16 * ((lane >> 3) >> 1) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + (((h_w * 4 + (cw & 3)) ^ (lane & 7)) << 4));
  const uint32_t vx_st0 = smem_u32(vt + h_w * P8_VTH) + (uint32_t)((16 * (cw & 3) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4));
  const uint32_t dqa = (smem_u32(qs + h_w * C::QH) & 0x3FFFF) >> 4 | 0x10000u;
#define G2_QDESC(off) (((uint64_t)0x80000020u << 32) | (dqa + (off)))
  for (int visit = 0; ; ++visit) {
    const bool is_last = visit == 0 && split == nsplit - 1;
    CUSCOPE_BEGIN(2);
    G2DBG(const long long t0p = gtime();)
    const int n = s_pre[vb + 1] - s_pre[vb];
    const int seq = __ldg(p.seq_lens + vb);
    const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
    {
      constexpr int QR = 16 * L, XK = (L == 8) ? 5 : 1;
      const int nrows = QR + (is_last ? 4 * L : 0);
#if S1_QP
      if (L == 1 && visit == 0) asm volatile("cp.async.wait_all;\n" ::: "memory");   // fork s1: the staged rows
#endif
      uint4 xra[XK];
      #pragma unroll
      for (int kx = 0; kx < XK; ++kx) {
        const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
        xra[kx] = make_uint4(0, 0, 0, 0);
        if (r < nrows) {
          int j, col;
          if (r < QR) { j = r >> 4; col = (grp * 16 + (r & 15)) * 64; }
          else { int rr = r - QR; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (grp * 2 + (rr & 1)) * 64; }
          xra[kx] = (S1_QP && L == 1 && visit == 0) ? *(const uint4*)(smem + C::RED + tid * 16) : __ldg((const uint4*)(p.qkv + (size_t)(vb * L + j) * qkvW + col + 8 * c8));
        }
      }
      #pragma unroll
      for (int kx = 0; kx < XK; ++kx) {
        const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
        const uint4 xr = xra[kx];
        float x[8];
        const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
        #pragma unroll
        for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
        float ss = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        if (r < nrows) {
          int j, kind, hl;
          if (r < QR) { j = r >> 4; kind = 0; hl = r & 15; } else { int rr = r - QR; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hl = rr & 1; }
          if (kind < 2) {
            float rsq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            #pragma unroll
            for (int q = 0; q < 8; ++q) x[q] *= rsq;
            if (p.inv_freq) {
              #pragma unroll
              for (int q = 0; q < 4; ++q) {
                float ang = __fmul_rn((float)(seq + j), p.inv_freq[4 * c8 + q]);
                double ad = (double)ang;
                double kq = rint(ad * 0.15915494309189535);
                float ra = (float)fma(-kq, 6.283185307179586, ad);
                float sn, cs; __sincosf(ra, &sn, &cs);
                float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
                x[2 * q] = y0; x[2 * q + 1] = y1;
              }
            }
          }
          if (kind == 0) {
            if (L == 8) {
              const int qm = j * 8 + (hl & 7);
              *(uint2*)(qs + (hl >> 3) * C::QH + qm * 64 + ((((c8 >> 1) ^ ((qm >> 1) & 3))) << 4) + (c8 & 1) * 8) =
                make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
            } else {
              #pragma unroll
              for (int q = 0; q < 8; ++q) x[q] *= sl2;
              *(uint4*)(qs + (hl * 64 + 8 * c8) * 2) = make_uint4(h2pack(x[0], x[1]), h2pack(x[2], x[3]), h2pack(x[4], x[5]), h2pack(x[6], x[7]));
            }
          } else {
            float sc = 1.f / (kind == 1 ? kscale : vscale);
            uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
            uint8_t* dst = nt_s + (kind == 2 ? C::NEWV : 0);
            const int byte = hl * 64 + 8 * c8;
            *(uint2*)(dst + swz(j, byte >> 4) + (byte & 15)) = v;
            const int64_t crow = (S1_QP && L == 1 && visit == 0) ? *(const int64_t*)(smem + C::RED + 4096 + tid * 8) : __ldg(p.cache_loc + vb * L + j);
            *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + hl) * 64 + 8 * c8) = v;
          }
        }
      }
      if (L == 1 && is_last) for (int i = tid; i < 2 * 15 * 8; i += 256) {
        const int kv = i / (15 * 8), rem = i % (15 * 8);
        *(uint4*)(nt_s + kv * C::NEWV + (1 + rem / 8) * 128 + (rem % 8) * 16) = make_uint4(0, 0, 0, 0);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    fk_nbar(1, 256);
    G2DBG(st_pro += gtime() - t0p;)
    CUSCOPE_END(2);
    CUSCOPE_BEGIN(3);
    int units = 0, nxt = -1, npi = 0;
    float o[9][4];
    #pragma unroll
    for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f;
    float la0 = 0.f, la1 = 0.f;
    uint32_t nm0 = 0x7b537b53u, nm1 = 0x7b537b53u;
    uint32_t nc0 = nm0, nc1 = nm1;
    if (L == 8) {
    auto mask_t = [&](uint32_t (&sh)[8][2], int ntk, bool newtile) {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = nn * 8 + 2 * t;
          const int jr = e ? jr1 : jr0;
          const bool ok0 = newtile ? (r < L && r <= jr) : (r < ntk);
          const bool ok1 = newtile ? (r + 1 < L && r + 1 <= jr) : (r + 1 < ntk);
          sh[nn][e] = (ok0 ? (sh[nn][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][e] & 0xffff0000u) : 0xfc000000u);
        }
      }
    };
    G2DBG(int st_ka = 0;)
    int j2_slotB = 0; uint32_t j2_parB = 0; bool j2_hb = false;
    auto compute2 = [&](const uint8_t* skA, const uint8_t* svA, int ntkA, const uint8_t* skB, const uint8_t* svB, int ntkB,
                        bool hb, bool newtile, uint32_t relA, uint32_t relB) {
      uint32_t sa[8][2], sb[8][2];
      const uint32_t dkA = dlo_k + ((uint32_t)(skA - smem) >> 4), dkB = dlo_k + ((uint32_t)(skB - smem) >> 4);
      auto vtr = [&]() {
        const uint32_t a0 = smem_u32(svA) + vx_loff, b0 = smem_u32(svB) + vx_loff;
        #pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
          uint32_t r0, r1, r2, r3;
          ldsm4t((pp < 2 ? a0 : b0) + (pp & 1) * 4096, r0, r1, r2, r3);
          if (newtile) { if (pp) r0 = 0u; r1 = r2 = r3 = 0u; }
          stsm4(vx_st0 ^ (uint32_t)(pp << 5), __byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      };
      {
      vtr();
      wg_fence();
      wg_m64n64k32_e4m3_hss0(sa, G2_QDESC(0), DMK(dkA));
      wg_m64n64k32_e4m3_hss(sa, G2_QDESC(2), DMK(dkA + 2), 1);
      wg_m64n64k32_e4m3_hss0(sb, G2_QDESC(0), DMK(dkB));
      wg_m64n64k32_e4m3_hss(sb, G2_QDESC(2), DMK(dkB + 2), 1);
      wg_commit();
      }
      fk_nbar(2 + h_w, 128);
      wg_wait0();
      if (!newtile) {
        __syncwarp();
        if (J2_SPLIT != 2) asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(relA) : "memory");
        if (hb) asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(relB) : "memory");
        G2DBG(if (lane == 0 && (cw & 3) == 0) { if (J2_SPLIT != 2) J2S(st_ka, cw ? 7 : 5); if (hb) J2S(st_ka + 1, cw ? 7 : 5); })
      }
      if (min(ntkA, ntkB) < TILE) {
        if (ntkA < TILE) mask_t(sa, ntkA, newtile);
        if (ntkB < TILE) mask_t(sb, ntkB, false);
      }
      {
        uint32_t xa0 = sa[0][0], xa1 = sa[0][1], xb0 = sb[0][0], xb1 = sb[0][1];
        #pragma unroll
        for (int nn = 1; nn < 8; ++nn) { xa0 = hmax2u(xa0, sa[nn][0]); xa1 = hmax2u(xa1, sa[nn][1]); xb0 = hmax2u(xb0, sb[nn][0]); xb1 = hmax2u(xb1, sb[nn][1]); }
        const uint32_t x0 = hmax2u(xa0, xb0), x1 = hmax2u(xa1, xb1);
        const uint32_t ym = hmax2u(hfma2u(x0, sl2h, nm0), hfma2u(x1, sl2h, nm1));
        const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
        if (__any_sync(0xffffffff, !(hmf <= (float)G2_TH8))) {
          float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
          float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
          mx0 *= sl2; mx1 *= sl2;
          const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
          const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
          m0 = mn0; m1 = mn1;
          nm0 = h2bc(-mn0); nm1 = h2bc(-mn1);
          nc0 = G2_NC8(mn0); nc1 = G2_NC8(mn1);
          #pragma unroll
          for (int i = 0; i < 9; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
        }
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) {
          if (nn < I4_POLY) { sa[nn][0] = ex2poly(hfma2u(sa[nn][0], sl2h, nc0)); sa[nn][1] = ex2poly(hfma2u(sa[nn][1], sl2h, nc1)); }
          else { sa[nn][0] = G2_EX8(sa[nn][0], nc0); sa[nn][1] = G2_EX8(sa[nn][1], nc1); }
        }
      }
      {
        uint32_t q8[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          q8[kk][0] = G2_PK8(sa[4 * kk][0], sa[4 * kk + 1][0]); q8[kk][1] = G2_PK8(sa[4 * kk][1], sa[4 * kk + 1][1]);
          q8[kk][2] = G2_PK8(sa[4 * kk + 2][0], sa[4 * kk + 3][0]); q8[kk][3] = G2_PK8(sa[4 * kk + 2][1], sa[4 * kk + 3][1]);
        }
        wg_fence();
        wg_m64n72k32_e4m3_rs(o, q8[0], G2_VDESC8(0));
        wg_m64n72k32_e4m3_rs(o, q8[1], G2_VDESC8(1));
        wg_commit();
      }
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
          if (nn < I4_POLY) { sb[nn][0] = ex2poly(hfma2u(sb[nn][0], sl2h, nc0)); sb[nn][1] = ex2poly(hfma2u(sb[nn][1], sl2h, nc1)); }
          else { sb[nn][0] = G2_EX8(sb[nn][0], nc0); sb[nn][1] = G2_EX8(sb[nn][1], nc1); }
        }
      {
        uint32_t q8[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          q8[kk][0] = G2_PK8(sb[4 * kk][0], sb[4 * kk + 1][0]); q8[kk][1] = G2_PK8(sb[4 * kk][1], sb[4 * kk + 1][1]);
          q8[kk][2] = G2_PK8(sb[4 * kk + 2][0], sb[4 * kk + 3][0]); q8[kk][3] = G2_PK8(sb[4 * kk + 2][1], sb[4 * kk + 3][1]);
        }
        wg_fence();
        wg_m64n72k32_e4m3_rs(o, q8[0], G2_VDESC8(2));
        wg_m64n72k32_e4m3_rs(o, q8[1], G2_VDESC8(3));
        wg_commit();
      }
      wg_wait0();
    };
    for (;;) {
      constexpr bool KCX = (R & (R - 1)) == 0 && R <= 8;
      static_assert(!I4_KC || KCX, "I4_KC needs a power-of-2 ring <= 8");
      constexpr int LRX = (R == 4 ? 2 : R == 8 ? 3 : R == 2 ? 1 : 0);
      const int slotA = KCX ? (kc & (R - 1)) : (kc % R);
      mb_waitp(bar0 + 8 * slotA, (KCX ? (kc >> LRX) : (kc / R)) & 1);
      const int4 mdA = meta[slotA];
      if (mdA.x < 0) {
        ++kc; units = mdA.y; nxt = mdA.z; npi = mdA.w;
        __syncwarp();
        if (lane == 0) fk_arrive(bar0 + 8 * (R + slotA));
        break;
      }
      const int slotB = KCX ? ((kc + 1) & (R - 1)) : ((kc + 1) % R);
      mb_waitp(bar0 + 8 * slotB, (KCX ? ((kc + 1) >> LRX) : ((kc + 1) / R)) & 1);
      const int4 mdB = meta[slotB];
      const bool hb = mdB.x >= 0;
      kc += hb ? 2 : 1;
      const uint8_t* skA = smem + C::RING + slotA * 2 * C::TB;
      const uint8_t* skB = hb ? smem + C::RING + slotB * 2 * C::TB : skA;
      compute2(skA, skA + C::TB, min(TILE, n - mdA.x), skB, skB + C::TB, hb ? min(TILE, n - mdB.x) : 0, hb, false,
               bar0 + 8 * (R + slotA), hb ? bar0 + 8 * (R + slotB) : 0u);
    }
    if (is_last) { compute2(nt_s, nt_s + C::NEWV, 8, nt_s, nt_s + C::NEWV, 0, false, true, 0u, 0u); ++units; }
    } else {
    uint32_t qb[4][2];
    {
      const uint8_t* qh = qs + (h_w * 8 + g) * 128;
      #pragma unroll
      for (int c = 0; c < 4; ++c) { qb[c][0] = *(const uint32_t*)(qh + (16 * c + 4 * t) * 2); qb[c][1] = *(const uint32_t*)(qh + (16 * c + 4 * t + 2) * 2); }
    }
    auto compute1 = [&](const uint8_t* sk, const uint8_t* sv, int tok0, int ntok, bool need_mask, bool newtile) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      const int mi = lane >> 3;
      const int row = tok0 + (mi & 1) * 8 + (lane & 7);
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t r[4];
        ldsm4(smem_u32(sk + swz(row, h_w * 4 + 2 * hf + (mi >> 1))), r[0], r[1], r[2], r[3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t a[4] = {P4_UPL(r[2 * cc]), P4_UPL(r[2 * cc + 1]), P4_UPH(r[2 * cc]), P4_UPH(r[2 * cc + 1])};
          mma16(s, a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
        }
      }
      if (need_mask) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int r = g + ((e >> 1) << 3);
          const bool ok = newtile ? (r < 1) : (r < ntok);
          if (!ok) s[e] = -INFINITY;
        }
      }
      float mx0 = fmaxf(s[0], s[2]), mx1 = fmaxf(s[1], s[3]);
      #pragma unroll
      for (int o2 = 4; o2 < 32; o2 <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2));
      }
      const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
      const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
      m0 = mn0; m1 = mn1; la0 *= c0; la1 *= c1;
      #pragma unroll
      for (int i = 0; i < 4; ++i) { o[i][0] *= c0; o[i][1] *= c1; o[i][2] *= c0; o[i][3] *= c1; }
      s[0] = ex2(s[0] - mn0); s[1] = ex2(s[1] - mn1); s[2] = ex2(s[2] - mn0); s[3] = ex2(s[3] - mn1);
      la0 += s[0] + s[2]; la1 += s[1] + s[3];
      const uint32_t pb0 = movt(h2pack(s[0], s[1])), pb1 = movt(h2pack(s[2], s[3]));
      const int vrow = tok0 + ((lane >> 3) & 1) * 8 + (lane & 7);
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t r[4];
        ldsm4t(smem_u32(sv + swz(vrow, h_w * 4 + 2 * hf + (lane >> 4))), r[0], r[1], r[2], r[3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          P4_VFRAG(a, r[2 * cc], r[2 * cc + 1]);
          mma16(o[2 * hf + cc], a, pb0, pb1);
        }
      }
    };
    auto compute1d = [&](const uint8_t* sk, const uint8_t* sv, int tok0, int ntok) {
      float s[2][4];
      const int mi = lane >> 3;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        s[u][0] = s[u][1] = s[u][2] = s[u][3] = 0.f;
        const int row = tok0 + 16 * u + (mi & 1) * 8 + (lane & 7);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t r[4];
          ldsm4(smem_u32(sk + swz(row, h_w * 4 + 2 * hf + (mi >> 1))), r[0], r[1], r[2], r[3]);
          #pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            uint32_t a[4] = {P4_UPL(r[2 * cc]), P4_UPL(r[2 * cc + 1]), P4_UPH(r[2 * cc]), P4_UPH(r[2 * cc + 1])};
            mma16(s[u], a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
          }
        }
      }
      if (ntok < 32) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          #pragma unroll
          for (int e = 0; e < 4; ++e) { const int r = 16 * u + g + ((e >> 1) << 3); if (r >= ntok) s[u][e] = -INFINITY; }
        }
      }
      float mx0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2])), mx1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
      if (__any_sync(0xffffffffu, (mx0 > m0 + 8.f) || (mx1 > m1 + 8.f))) {
      #pragma unroll
      for (int o2 = 4; o2 < 32; o2 <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2));
      }
      const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
      const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
      m0 = mn0; m1 = mn1; la0 *= c0; la1 *= c1;
      #pragma unroll
      for (int i = 0; i < 4; ++i) { o[i][0] *= c0; o[i][1] *= c1; o[i][2] *= c0; o[i][3] *= c1; }
      }
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        s[u][0] = ex2(s[u][0] - m0); s[u][1] = ex2(s[u][1] - m1); s[u][2] = ex2(s[u][2] - m0); s[u][3] = ex2(s[u][3] - m1);
        la0 += s[u][0] + s[u][2]; la1 += s[u][1] + s[u][3];
      }
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint32_t pb0 = movt(h2pack(s[u][0], s[u][1])), pb1 = movt(h2pack(s[u][2], s[u][3]));
        const int vrow = tok0 + 16 * u + ((lane >> 3) & 1) * 8 + (lane & 7);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t r[4];
          ldsm4t(smem_u32(sv + swz(vrow, h_w * 4 + 2 * hf + (lane >> 4))), r[0], r[1], r[2], r[3]);
          #pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            P4_VFRAG(a, r[2 * cc], r[2 * cc + 1]);
            mma16(o[2 * hf + cc], a, pb0, pb1);
          }
        }
      }
    };
    for (;;) {
      constexpr bool KC1 = (R & (R - 1)) == 0 && R <= 8;
      constexpr int LR1 = (R == 4 ? 2 : R == 8 ? 3 : R == 2 ? 1 : 0);
      const int slot = KC1 ? (kc & (R - 1)) : (kc % R);
      G2DBG(if (lane == 0 && (warp == 0 || warp == 4)) J2S(kc, warp ? 6 : 3);)
      mb_waitp(bar0 + 8 * slot, (KC1 ? (kc >> LR1) : (kc / R)) & 1);
      G2DBG(if (lane == 0 && (warp == 0 || warp == 4)) J2S(kc, warp ? 7 : 4);)
      const int4 md = meta[slot];
      ++kc;
      if (md.x < 0) {
        units = md.y; nxt = md.z; npi = md.w;
        __syncwarp();
        asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(bar0 + 8 * (R + slot)) : "memory");
        break;
      }
      const uint8_t* sk = smem + C::RING + slot * 2 * C::TB;
      {
        const int ntd = min(TILE, n - md.x) - 32 * (ws & 1);
        if ((((kc - 1) & 1) == (ws >> 1)) && ntd > 0) compute1d(sk, sk + C::TB, 32 * (ws & 1), ntd);
      }
      G2DBG(if (lane == 0 && (warp == 0 || warp == 4)) J2S(kc - 1, warp ? 14 : 5);)
      __syncwarp();
      asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(bar0 + 8 * (R + slot)) : "memory");
    }
    if (is_last) { if (ws == 0) compute1(nt_s, nt_s + C::NEWV, 0, 16, true, true); ++units; }
    }
    CUSCOPE_END(3);
    G2DBG(const long long t0f = gtime();)
    T6X(const long long t6f = gtime();)
    if (units > 0 || (G2_FL && visit == 0)) {
      CUSCOPE_BEGIN(4);
      uint8_t* wsb = (uint8_t*)p.ws + (size_t)(vb * G2 + grp) * MAXS * PBB;
      if (!G2_FL && tid == 0) s_bc = atomicAdd(p.cnt + G2_NP + vb * G2 + grp, 1);
      if (L == 1) {
        la0 += __shfl_xor_sync(0xffffffff, la0, 4); la0 += __shfl_xor_sync(0xffffffff, la0, 8); la0 += __shfl_xor_sync(0xffffffff, la0, 16);
        la1 += __shfl_xor_sync(0xffffffff, la1, 4); la1 += __shfl_xor_sync(0xffffffff, la1, 8); la1 += __shfl_xor_sync(0xffffffff, la1, 16);
        float* rb = (float*)(smem + C::RED) + ((ws * 2 + h_w) * 8) * 66;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          rb[(2 * t) * 66 + 16 * i + 2 * g] = o[i][0];
          rb[(2 * t + 1) * 66 + 16 * i + 2 * g] = o[i][1];
          rb[(2 * t) * 66 + 16 * i + 2 * g + 1] = o[i][2];
          rb[(2 * t + 1) * 66 + 16 * i + 2 * g + 1] = o[i][3];
        }
        if (g == 0) { rb[(2 * t) * 66 + 64] = m0; rb[(2 * t) * 66 + 65] = la0; rb[(2 * t + 1) * 66 + 64] = m1; rb[(2 * t + 1) * 66 + 65] = la1; }
      }
      fk_nbar(1, 256);
      uint8_t* blob = wsb + (size_t)(G2_FL ? npi : s_bc) * PBB;
      if (L == 1) {
        for (int i = tid; i < 16 * 32; i += 256) {
          const int hr = i >> 5, dp = i & 31, h = hr >> 3, r = hr & 7;
          const float* red = (const float*)(smem + C::RED);
          const float* xs[4] = {red + ((0 * 2 + h) * 8 + r) * 66, red + ((1 * 2 + h) * 8 + r) * 66, red + ((2 * 2 + h) * 8 + r) * 66, red + ((3 * 2 + h) * 8 + r) * 66};
          float M = -1e30f;
          #pragma unroll
          for (int w = 0; w < 4; ++w) M = fmaxf(M, xs[w][64]);
          float Ls = 0.f, y0 = 0.f, y1 = 0.f;
          #pragma unroll
          for (int w = 0; w < 4; ++w) { const float f = ex2(xs[w][64] - M); Ls += xs[w][65] * f; y0 += xs[w][2 * dp] * f; y1 += xs[w][2 * dp + 1] * f; }
          const float inv = Ls > 0.f ? (((SG1_G2 & 1) && L == 1) ? s4_rcp(Ls) : 1.f / Ls) : 0.f;   // sg1 G2
          T6_STH(&((__half2*)blob)[hr * 32 + dp], __floats2half2_rn(y0 * inv, y1 * inv));
          if (dp == 0) T6_STF2(&((float2*)(blob + 16 * 128))[hr], make_float2(M, Ls));
        }
      } else {
        const float l0 = o[8][0], l1 = o[8][2];
        const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
        const int r0 = h_w * 64 + mt * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int D = 0; D < 4; ++D) {
          T6_STU2((uint2*)(blob + r0 * 128 + (16 * D + 4 * t) * 2), make_uint2(h2pack(o[2 * D][0] * i0, o[2 * D + 1][0] * i0), h2pack(o[2 * D][1] * i0, o[2 * D + 1][1] * i0)));
          T6_STU2((uint2*)(blob + r1 * 128 + (16 * D + 4 * t) * 2), make_uint2(h2pack(o[2 * D][2] * i1, o[2 * D + 1][2] * i1), h2pack(o[2 * D][3] * i1, o[2 * D + 1][3] * i1)));
        }
        if (t == 0) { T6_STF2((float2*)(blob + 128 * 128 + r0 * 8), make_float2(m0, l0)); T6_STF2((float2*)(blob + 128 * 128 + r1 * 8), make_float2(m1, l1)); }
      }
      if (!(G2_FL & 2)) __threadfence();
      fk_nbar(1, 256);
      if (tid == 0) T6_RED(p.cnt + G2_DONE + vb * G2 + grp, (uint32_t)units + (G2_FL && visit == 0 ? 1u : 0u) + (is_last ? 0x8000u - (uint32_t)(nchunk + 1 + (G2_FL ? nsplit : 0)) : 0u) + (1u << 16));
      CUSCOPE_END(4);
    }
    fk_nbar(1, 256);
    T6X(if (nxt < 0 && tid == 0) { T6ST(6, t6f); T6ST(7, gtime()); })
    G2DBG(st_fl += gtime() - t0f; if (tid == 0 && visit == 0) G2ST(12, gtime());
          if (nxt < 0 && tid == 0) { G2ST(6, t0f); G2ST(7, gtime()); G2ST(13, st_pro); G2ST(14, st_fl); })
    if (nxt < 0) break;
    vb = nxt;
  }
  G2DBG(if (tid == 0) { J2H(4, clock64()); J2H(5, gtime()); })
  if (!G2_TRIG) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (tid == 0) {
    __threadfence();
    s_bc = atomicAdd(p.cnt + G2_GT, 1) == (int)gridDim.x * G2 - 1;
  }
  fk_nbar(1, 256);
  if (s_bc) {
    for (int i = tid; i < B * G2; i += 256) p.cnt[G2_CH + i] = 0;
    if (tid == 0) p.cnt[G2_GT] = 0;
  }
  T6X(if (tid == 0) T6ST(1, gtime());)
  CUSCOPE_FINISH();
}

#define J6_XS 0
#define J6_XH 0
#define J6_AH8 G2_AHEAD
DEV int g2t_nsplit(int b, int nc, int B) { return J6_XS ? max(1, nc / B - J6_XH) : nc / B + (b < nc % B ? 1 : 0); }
constexpr int G2_NONE = 0x7fffffff;
DEV int g2_nclaims(int P, int nt) {
  const int tr = nt - 4 * P;
  if (tr <= 0) return (nt + 3) >> 2;
  const int n1 = min(tr, G2_N1 * P), t2 = min(tr - n1, 2 * G2_N2 * P), a4 = tr - n1 - t2;
  return P + ((a4 + 3) >> 2) + ((t2 + 1) >> 1) + n1;
}
DEV void g2_tqc(int* q, int P, int nt) {
  const int tr = nt - 4 * P;
  if (tr <= 0) { const int b4 = (nt + 3) >> 2; q[0] = q[1] = q[2] = b4; q[3] = q[4] = nt; q[5] = q[6] = 0; return; }
  const int n1 = min(tr, G2_N1 * P), t2 = min(tr - n1, 2 * G2_N2 * P), a4 = tr - n1 - t2;
  const int b4 = P + ((a4 + 3) >> 2), b2 = b4 + ((t2 + 1) >> 1), t2e = 4 * P + a4;
  q[0] = b4; q[1] = b2; q[2] = b2 + n1; q[3] = t2e; q[4] = t2e + t2; q[5] = t2e - 2 * b4; q[6] = t2e + t2 - b2;
}
DEV int g2_res(int id, const volatile int* q) {
  if (id < q[0]) { const int ts = 4 * id; return (ts << 3) | min(4, q[3] - ts); }
  if (id < q[1]) { const int ts = 2 * id + q[5]; return (ts << 3) | min(2, q[4] - ts); }
  return id < q[2] ? ((id + q[6]) << 3) | 1 : G2_NONE;
}

DEV int s1_res(int id, const int* q) {
  if (id < q[0]) { const int ts = 4 * id; return (ts << 3) | min(4, q[3] - ts); }
  if (id < q[1]) { const int ts = 2 * id + q[5]; return (ts << 3) | min(2, q[4] - ts); }
  return id < q[2] ? ((id + q[6]) << 3) | 1 : G2_NONE;
}
template <int L, int RO = 0>
__global__ void __launch_bounds__(384, 2) g2t_kernel(Params p) {
  using C = G2Cfg<L, RO>;
  constexpr int R = C::R, CKT = G2_CKT, MAXS = G2_MAXS, PBB = C::PBB;
  constexpr bool TQ = J6_TQ1 && L == 1;
  constexpr int AH = (L == 8) ? J6_AH8 : G2_AHEAD;
  static_assert(!J6_TQ1 || (G2_CKT == 4 && AH == 2 && !G2_PROP), "J6_TQ1: 4-tile home chunks, two claims ahead, fixed mapping");
  static_assert(!J6_XS || !G2_PROP, "J6_XS: fixed home mapping");
#define G2_NCLB(bq, nn) (TQ ? (int)s_ncl[TQ ? (bq) : 0] : (((nn) + CKT * TILE - 1) / (CKT * TILE)))
#define G2_KQ(c, k) (TQ ? ((((c) >> 3) + 2 * (lane >> 4) + (k)) * TILE) : ((c) * (CKT * TILE) + (2 * (lane >> 4) + (k)) * TILE))
#define G2_NTC(c) (TQ ? ((c) & 7) : CKT)
  extern __shared__ __align__(1024) uint8_t smem[];
  CUSCOPE_INIT();
  CUSCOPE_BEGIN(1);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  G2DBG(if (tid == 0) { unsigned smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_)); J2H(0, (long long)smid_); J2H(1, clock64()); J2H(2, gtime()); })
  const int ci = blockIdx.x, grp = blockIdx.y, G2 = gridDim.y, B = p.B;
  __shared__ int s_pre[121], s_spre[(G2_PROP || !TQ) ? 121 : 1], s_bc;
  __shared__ int s_ncl[TQ ? 120 : 1], s_tq[TQ ? 8 : 1], s_xt;
  const int nc = G2_PROP ? (int)gridDim.x - B : (int)gridDim.x;
  int b = ci % B, split = ci / B, nsplit = g2t_nsplit(b, nc, B);
  auto nsp = [&](int x) -> int { return G2_PROP ? s_spre[x + 1] - s_spre[x] : g2t_nsplit(x, nc, B); };
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  int4* meta = (int4*)(smem + C::META);
  volatile int* s_pc = (volatile int*)(meta + R);
  const uint32_t bar0 = smem_u32(smem + C::BAR);
  int e0 = 0, e1 = 0, pend0 = 0, pend0b = 0;
  const int pw = warp - 8;
  if (!G2_PROP && warp >= 8 && !(J6_XS && split >= nsplit) && !(S1_FL && L == 1)) {
    const int* ptab = p.page_table + (size_t)b * p.pts;
    const int lim = p.pts * p.page;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int kq = split * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
      int r = 0;
      if (2 * (lane >> 4) + k < CKT && kq < lim) r = (p.page == 1) ? __ldg(ptab + kq) : __ldg(ptab + kq / p.page) * p.page + kq % p.page;
      if (k) e1 = r; else e0 = r;
    }
    if (J2_ATOM & 2) { if (pw == 0) pend0 = j2_atom_l0(p.cnt + G2_CH + b * G2 + grp); }
    else if (pw == 0 && lane == 0) { pend0 = atomicAdd(p.cnt + G2_CH + b * G2 + grp, 1); if (AH == 3) pend0b = atomicAdd(p.cnt + G2_CH + b * G2 + grp, 1); }
    G2DBG(if (pw == 0 && lane == 0) { S1W(e0); J2H(8, gtime_m()); })
  }
#if S1_QP
  float s1ks = 1.f, s1vs = 1.f;
  if (L == 1 && warp < 8) {
    const int nrows = 16 + ((split == nsplit - 1) ? 4 : 0), r = tid >> 3, c8 = tid & 7;
    s1ks = __ldg(p.k_scale); s1vs = __ldg(p.v_scale);
    if (r < nrows) {
      int j, col;
      if (r < 16) { j = r >> 4; col = (grp * 16 + (r & 15)) * 64; }
      else { int rr = r - 16; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (grp * 2 + (rr & 1)) * 64; }
      const uint32_t sg = smem_u32(smem + C::RED);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sg + tid * 16), "l"(p.qkv + (size_t)(b * L + j) * qkvW + col + 8 * c8) : "memory");
      if (r >= 16) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sg + 4096 + tid * 8), "l"(p.cache_loc + b * L + j) : "memory");
    }
  }
#endif
  if (warp == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int bb = b0 + lane, nn = 0;
      if (bb < B) nn = p.seq_lens[bb];
      int x = nn;
      #pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o2); if (lane >= o2) x += y; }
      if (bb < B) s_pre[bb] = run + x - nn;
      run += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) s_pre[B] = run;
    G2DBG(if (lane == 0) { S1W(run); J2H(6, gtime_m()); })
    if constexpr (TQ) {
      __syncwarp();
      for (int bb = lane; bb < B; bb += 32) s_ncl[bb] = g2_nclaims(nsp(bb), (s_pre[bb + 1] - s_pre[bb] + TILE - 1) / TILE);
      if (lane == 0 && !(J6_XS && split >= nsplit)) g2_tqc(s_tq, nsplit, (s_pre[b + 1] - s_pre[b] + TILE - 1) / TILE);
    }
  }
  if (tid == 0 && !(S1_FL && L == 1 && !G2_PROP)) {
    for (int i = 0; i < R; ++i) { mb_init(bar0 + 8 * i, 129); mb_init(bar0 + 8 * (R + i), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
#if S1_FL
  if (L == 1 && !G2_PROP) {
    if (warp == 0) s1_bar_arrive(5, 160);
    if (warp < 8) fk_nbar(0, 384);
  } else __syncthreads();
#else
  __syncthreads();
#endif
  G2DBG(if (tid == 0) J2H(7, gtime_m());)
  CUSCOPE_END(1);
  if (G2_TRIG) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // merge CTAs take the SMs this grid leaves
  if (warp >= 8) {
#if S1_FL
    if (L == 1 && !G2_PROP) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 48;\n" ::: "memory");
      volatile int* s1x = (volatile int*)(smem + C::NX);
      const int* ptab = p.page_table + (size_t)b * p.pts;
      const int s1n0 = __ldg(p.seq_lens + b);
      if (!(J6_XS && split >= nsplit)) {
        const int lim = p.pts * p.page;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int kq = split * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
          int r = 0;
          if (2 * (lane >> 4) + k < CKT && kq < lim) r = (p.page == 1) ? __ldg(ptab + kq) : __ldg(ptab + kq / p.page) * p.page + kq % p.page;
          if (k) e1 = r; else e0 = r;
        }
        if (J2_ATOM & 2) { if (pw == 0) pend0 = j2_atom_l0(p.cnt + G2_CH + b * G2 + grp); } else if (pw == 0 && lane == 0) pend0 = atomicAdd(p.cnt + G2_CH + b * G2 + grp, 1);
      }
      if (pw == 0 && lane == 0) {
        for (int i = 0; i < R; ++i) { mb_init(bar0 + 8 * i, 129); mb_init(bar0 + 8 * (R + i), 8); }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      }
      fk_nbar(4, 128);
      s1_bar_arrive(0, 384);
      G2DBG(if (pw == 0 && lane == 0) J2H(11, gtime_m());)
      const bool s1full = !(J6_XS && split >= nsplit) && p.page == 1 && s1n0 > split * (CKT * TILE) + (CKT - 1) * TILE;
      if (pw == 0 && lane == 0) s1x[2] = s1full ? s1n0 : -1;
      if (s1full) {
        const uint32_t rg = smem_u32(smem + C::RING);
        s1_tile(p, rg, C::TB, bar0, smem_u32(meta), e0, 0, s1n0, split * (CKT * TILE), 0, grp, pw, lane);
        G2DBG(if (pw == 0 && lane == 0) { S1W(e0); J2H(8, gtime_m()); J2S(0, 2); G2ST(1, gtime()); })
        if (pw == 0 && lane == 0) s_pc[0] = TQ ? [&]() { int q7[7]; g2_tqc(q7, nsplit, (s1n0 + TILE - 1) / TILE); return s1_res(pend0 + nsplit, q7); }() : pend0 + nsplit;
        fk_nbar(4, 128);
        const int s1c = s_pc[0];
        G2DBG(if (pw == 0 && lane == 0) { S1W(s1c); J2H(10, gtime_m()); })
        if (s1c < (TQ ? ((s1n0 + TILE - 1) / TILE) << 3 : (s1n0 + CKT * TILE - 1) / (CKT * TILE))) {
          s1_entcp(smem_u32(smem + C::NX) + 16 + 4 * (pw * 32 + lane), ptab, (TQ ? (s1c >> 3) * TILE : s1c * (CKT * TILE)), G2_NTC(s1c), 2 * (lane >> 4), s1n0, pw, lane);
          s1_entcp(smem_u32(smem + C::NX) + 16 + 512 + 4 * (pw * 32 + lane), ptab, (TQ ? (s1c >> 3) * TILE : s1c * (CKT * TILE)), G2_NTC(s1c), 2 * (lane >> 4) + 1, s1n0, pw, lane);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          if (J2_ATOM & 1) { if (pw == 0) pend0 = j2_atom_l0(p.cnt + G2_CH + b * G2 + grp); } else if (pw == 0 && lane == 0) pend0 = atomicAdd(p.cnt + G2_CH + b * G2 + grp, 1);
        }
        #pragma unroll 1
        for (int tt = 1; tt < CKT; ++tt) {
          s1_tile(p, rg + tt * 2 * C::TB, C::TB, bar0 + 8 * tt, smem_u32(meta + tt), (tt & 1) ? e1 : e0, 16 * (tt >> 1),
                  s1n0, split * (CKT * TILE) + tt * TILE, 0, grp, pw, lane);
          G2DBG(if (pw == 0 && lane == 0) J2S(tt, 2);)
        }
      }
      fk_nbar(5, 160);
    } else
#endif
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(L == 1 ? 48 : 32) : "memory");   // q=1 consumers need < 96
    const int rs = lane >> 3, ch = lane & 7;
    const uint32_t o0 = pw * 2048 + rs * 128 + ((ch ^ rs) << 4), o1 = pw * 2048 + rs * 128 + ((ch ^ (rs + 4)) << 4);
    const uint32_t ring = smem_u32(smem + C::RING);
    const uint8_t* kb = p.kc + grp * 128 + ch * 16;
    const uint8_t* vbp = p.vc + grp * 128 + ch * 16;
    int gk = 0, vb = b;
    int vsplit = nsplit;
#define G2_VSP vsplit
    int cA = (J6_XS && split >= nsplit) ? 0x10000000 : split, pend = pend0, pend2 = pend0b;
#if S1_FL
    if (L == 1 && !G2_PROP && ((volatile int*)(smem + C::NX))[2] >= 0) {
      volatile int* s1x = (volatile int*)(smem + C::NX);
      gk = CKT; cA = s_pc[0];
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");   // the resolved chunk's entries (the flood's copies are never committed)
      e0 = s1x[4 + pw * 32 + lane]; e1 = s1x[4 + 128 + pw * 32 + lane];
    }
#endif
    if (pw == 0 && lane == 0) { G2ST(0, gtime()); T6ST(0, gtime()); }
    G2DBG(long long st_scan = 0; int st_fail = 0, st_ch = 0, st_sch = 0;)
    volatile int* s_nx = (volatile int*)(smem + C::NX);
    auto scan = [&](bool first) {
      int nb2 = -1, c0 = 0;
      for (int att = 0; att < 2 && nb2 < 0; ++att) {
        int rem_l = 0, cand_l = 0;
        for (int d0 = 0; d0 < B; d0 += 32) {
          const int cand = d0 + lane;
          if (cand < B) {
            const int nn = s_pre[cand + 1] - s_pre[cand];
            const int r = G2_NCLB(cand, nn) - nsp(cand) - *(volatile int*)(p.cnt + G2_CH + cand * G2 + grp);
            if (r > rem_l && (!TQ || r >= G2_STK * (int)(gridDim.x / p.B))) { rem_l = r; cand_l = cand; }
          }
        }
        const int rmax = __reduce_max_sync(0xffffffffu, rem_l);
        if (rmax == 0) break;
        const unsigned msk = __ballot_sync(0xffffffffu, 2 * rem_l >= rmax);
        const int npos = __popc(msk);
        for (int j = 0; j < 4 && j < npos && nb2 < 0; ++j) {
          const int src = __fns(msk, 0, (ci + j) % npos + 1);
          const int cd = __shfl_sync(0xffffffff, cand_l, src);
          int c = 0;
          if (lane == 0) c = atomicAdd(p.cnt + G2_CH + cd * G2 + grp, 1);
          c = __shfl_sync(0xffffffff, c, 0) + nsp(cd);
          const int nn = s_pre[cd + 1] - s_pre[cd];
          if (c < G2_NCLB(cd, nn)) { nb2 = cd; c0 = c; } G2DBG(else ++st_fail;)
        }
      }
      if (lane == 0) {
        s_nx[0] = nb2; s_nx[1] = c0;
        if (TQ && nb2 >= 0) { g2_tqc(s_tq, nsp(nb2), (s_pre[nb2 + 1] - s_pre[nb2] + TILE - 1) / TILE); s_nx[1] = g2_res(c0, s_tq); }
      }
    };
    for (int visit = 0; ; ++visit) {
      CUSCOPE_BEGIN(6);
      const int n = s_pre[vb + 1] - s_pre[vb];
      const int start = TQ ? 0 : __ldg(p.seq_lens + vb) - n;
      const int nchunk = TQ ? ((n + TILE - 1) / TILE) << 3 : (n + CKT * TILE - 1) / (CKT * TILE);
      if (TQ && visit == 0 && !(S1_FL && gk != 0)) { const int nt = (n + TILE - 1) / TILE, ts = 4 * cA, k = min(4, nt - ts); cA = k > 0 ? (ts << 3) | k : G2_NONE; }
      int* ccnt = p.cnt + G2_CH + vb * G2 + grp;
      const int* ptab = p.page_table + (size_t)vb * p.pts;
      auto ldc = [&](int c, int k) -> int {
        const int kq = G2_KQ(c, k) + pw * 16 + (lane & 15);
        int r = 0;
        if (c < nchunk && 2 * (lane >> 4) + k < G2_NTC(c) && kq < n) {
          const int pos = start + kq;
          if (p.page == 1) r = __ldg(ptab + pos);
          else r = __ldg(ptab + pos / p.page) * p.page + pos % p.page;
        }
        return r;
      };
      if (G2_PROP && visit == 0) { e0 = ldc(cA, 0); e1 = ldc(cA, 1); if (pw == 0 && lane == 0) { pend = j2_atom(ccnt, 1); if (AH == 3) pend2 = j2_atom(ccnt, 1); } }
      int units = 0, t = 0, cN = -1, f0 = 0, f1 = 0, rsn = 0;
      bool known = false, inflight = true;
#if S1_FL
      if (L == 1 && !G2_PROP && visit == 0 && gk != 0) { units = 1; rsn = 1; }
#endif
      while (cA < nchunk) {
        const int ntc = TQ ? (cA & 7) : min(CKT, (n - cA * (CKT * TILE) + TILE - 1) / TILE);
        if (t == 0) ++units;
        if (AH == 1 && t == 0 && !inflight) { if (pw == 0 && lane == 0) pend = j2_atom(ccnt, 1); inflight = true; }
        if (!known && t == max(0, ntc - (AH >= 2 ? 3 : 2))) {
          G2DBG(if (pw == 0 && lane == 0) J2S(gk, 8);)
          if (pw == 0 && lane == 0) s_pc[rsn & 1] = TQ ? g2_res(pend + G2_VSP, s_tq) : pend + G2_VSP;
          G2DBG(if (pw == 0 && lane == 0) J2S(gk, 9);)
          fk_nbar(4, 128);
          G2DBG(if (pw == 0 && lane == 0) J2S(gk, 10);)
          cN = s_pc[rsn & 1]; known = true; ++rsn; inflight = false;
          if (cN < nchunk) {
            if (AH == 2) { if (J2_ATOM & 1) { if (pw == 0) pend = j2_atom_l0(ccnt); } else if (pw == 0 && lane == 0) pend = atomicAdd(ccnt, 1); inflight = true; }
            if (AH == 3) { if (pw == 0 && lane == 0) { pend = pend2; pend2 = j2_atom(ccnt, 1); } inflight = true; }
            f0 = ldc(cN, 0); f1 = ldc(cN, 1);
          }
          G2DBG(if (pw == 0 && lane == 0) J2S(gk, 11);)
        }
        const int esel = (t & 1) ? e1 : e0, ebase = 16 * (t >> 1);
        const int tb = TQ ? ((cA >> 3) + t) * TILE : cA * (CKT * TILE) + t * TILE;
        const int nv = min(TILE, n - tb) - pw * 16;
        const int slot = gk % R;
        G2DBG(if (pw == 0 && lane == 0) J2S(gk, 0);)
        if (gk >= R) mb_waitp(bar0 + 8 * (R + slot), ((gk / R) - 1) & 1);
        G2DBG(if (pw == 0 && lane == 0) J2S(gk, 1); if (pw == 3 && lane == 0) J2S(gk, 13);)
        const uint32_t sb = ring + slot * 2 * C::TB;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const bool ok = 4 * q + rs < nv;
          const int rv = __shfl_sync(0xffffffff, esel, ebase + 4 * q + rs);
          const int r = ok ? rv : 0;
          const uint32_t sz = ok ? 16u : 0u;
          const uint32_t d = sb + ((q & 1) ? o1 : o0) + q * 512;
          cp16z(d, kb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
          cp16z(d + C::TB, vbp + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
        }
        cp_mb_arrive(bar0 + 8 * slot);
        if (pw == 0 && lane == 0) { meta[slot] = make_int4(tb, 0, 0, 0); fk_arrive(bar0 + 8 * slot); G2DBG(J2S(gk, 2);) }
        G2DBG(if (pw == 3 && lane == 0) J2S(gk, 12);)
        if (gk == 0 && pw == 0 && lane == 0) G2ST(1, gtime());
        G2DBG(if (gk == 0 && pw == 0 && lane == 0) { S1W(pend); J2H(9, gtime_m()); })
        ++gk;
        if (t + 1 == ntc) { cA = cN < nchunk ? cN : nchunk; e0 = f0; e1 = f1; t = 0; known = false; }
        else ++t;
      }
      if (pw == 0 && lane == 0 && visit == 0) G2ST(2, gtime());
      G2DBG(st_ch += units; if (visit > 0) st_sch += units; const long long t0s = gtime();)
      int npi = 0;
      if (J2_ATOM & 8) { if (G2_FL && pw == 0 && (units > 0 || visit == 0)) npi = j2_atom_l0(p.cnt + G2_NP + vb * G2 + grp); }
      else if (G2_FL && pw == 0 && lane == 0 && (units > 0 || (visit == 0 && (!J6_XS || s_xt < 0)))) npi = atomicAdd(p.cnt + G2_NP + vb * G2 + grp, 1);
      if (pw == 0) scan(J6_XS && gk == 0 && s_xt >= 0);
      G2DBG(if (pw == 0 && lane == 0) { st_scan += gtime() - t0s; if (visit == 0) G2ST(3, gtime()); })
      fk_nbar(4, 128);
      const int nb2 = s_nx[0];
      cA = s_nx[1];
      if (nb2 >= 0) {
        const int n2 = s_pre[nb2 + 1] - s_pre[nb2];
        const int st2 = __ldg(p.seq_lens + nb2) - n2;
        const int* pt2 = p.page_table + (size_t)nb2 * p.pts;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int kq = G2_KQ(cA, k) + pw * 16 + (lane & 15);
          int r = 0;
          if (2 * (lane >> 4) + k < G2_NTC(cA) && kq < n2) { const int pos = st2 + kq; r = (p.page == 1) ? __ldg(pt2 + pos) : __ldg(pt2 + pos / p.page) * p.page + pos % p.page; }
          if (k) e1 = r; else e0 = r;
        }
        if (J2_ATOM & 4) { if (pw == 0) pend = j2_atom_l0(p.cnt + G2_CH + nb2 * G2 + grp); }
        else if (pw == 0 && lane == 0) { pend = atomicAdd(p.cnt + G2_CH + nb2 * G2 + grp, 1); if (AH == 3) pend2 = atomicAdd(p.cnt + G2_CH + nb2 * G2 + grp, 1); }
      }
      {
        const int slot = gk % R;
        G2DBG(if (pw == 0 && lane == 0) J2S(gk, 0);)
        if (gk >= R) mb_waitp(bar0 + 8 * (R + slot), ((gk / R) - 1) & 1);
        G2DBG(if (pw == 0 && lane == 0) J2S(gk, 1);)
        if (pw == 0 && lane == 0) meta[slot] = make_int4(-1, units, nb2, npi);
        __syncwarp();
        fk_arrive(bar0 + 8 * slot);
        if (pw == 0 && lane == 0) { fk_arrive(bar0 + 8 * slot); G2DBG(J2S(gk, 2); J2H(3, gk);) }
        ++gk;
      }
      fk_nbar(4, 128);
      CUSCOPE_END(6);
      T6X(if (nb2 < 0 && pw == 0 && lane == 0) { T6ST(4, visit + 1); T6ST(5, gtime()); })
      if (nb2 < 0) { if (pw == 0 && lane == 0) { G2ST(4, visit + 1); G2ST(5, gtime()); G2ST(8, st_ch); G2ST(9, st_fail); G2ST(10, st_scan); G2ST(11, st_sch); } break; }
      vb = nb2;
      vsplit = nsp(vb);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(L == 1 ? 96 : 104) : "memory");
  const int g = lane >> 2, t = lane & 3;
#if S1_QP
  const float kscale = (L == 1) ? s1ks : *p.k_scale, vscale = (L == 1) ? s1vs : *p.v_scale;
#else
  const float kscale = *p.k_scale, vscale = *p.v_scale;
#endif
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  uint8_t* qs = smem + C::Q;
  uint8_t* nt_s = smem + C::NEW;
  int kc = 0;
  int vb = b;
  G2DBG(long long st_pro = 0, st_fl = 0;)
  const int cw = __shfl_sync(0xffffffffu, warp, 0);
  const int h_w = (L == 8) ? (cw >> 2) : (cw & 1), mt = cw & 3, ws = cw >> 1;
  uint8_t* vt = smem + C::VT;
  const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
  const uint32_t sl2h = h2bc(sl2);
  const uint32_t dlo_k = ((smem_u32(smem + C::RING) + h_w * 64) & 0x3FFFF) >> 4 | 0x10000u;
  if (L == 8) for (int i = tid; i < 512; i += 256) *(uint32_t*)(vt + (i >> 8) * P8_VTH + 8192 + (i & 255) * 4) = 0x38383838u;
  const uint32_t dlo_v8 = ((smem_u32(vt) + h_w * P8_VTH) & 0x3FFFF) >> 4 | 0x10000u;
#define G2_VDESC8(kk) DMK(dlo_v8 + (kk) * 2u)
  const uint32_t vx_loff = (uint32_t)((16 * ((lane >> 3) >> 1) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + (((h_w * 4 + (cw & 3)) ^ (lane & 7)) << 4));
  const uint32_t vx_st0 = smem_u32(vt + h_w * P8_VTH) + (uint32_t)((16 * (cw & 3) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4));
  const uint32_t dqa = (smem_u32(qs + h_w * C::QH) & 0x3FFFF) >> 4 | 0x10000u;
#define G2_QDESC(off) (((uint64_t)0x80000020u << 32) | (dqa + (off)))
  for (int visit = (J6_XS && split >= nsplit) ? 1 : 0; ; ++visit) {
    const bool is_last = visit == 0 && split == nsplit - 1;
    CUSCOPE_BEGIN(2);
    G2DBG(const long long t0p = gtime();)
    const int n = s_pre[vb + 1] - s_pre[vb];
    const int seq = __ldg(p.seq_lens + vb);
    const int nchunk = G2_NCLB(vb, n);
    {
      constexpr int QR = 16 * L, XK = (L == 8) ? 5 : 1;
      const int nrows = QR + (is_last ? 4 * L : 0);
#if S1_QP
      if (L == 1 && visit == 0) asm volatile("cp.async.wait_all;\n" ::: "memory");   // fork s1: the staged rows
#endif
      uint4 xra[XK];
      #pragma unroll
      for (int kx = 0; kx < XK; ++kx) {
        const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
        xra[kx] = make_uint4(0, 0, 0, 0);
        if (r < nrows) {
          int j, col;
          if (r < QR) { j = r >> 4; col = (grp * 16 + (r & 15)) * 64; }
          else { int rr = r - QR; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (grp * 2 + (rr & 1)) * 64; }
          xra[kx] = (S1_QP && L == 1 && visit == 0) ? *(const uint4*)(smem + C::RED + tid * 16) : __ldg((const uint4*)(p.qkv + (size_t)(vb * L + j) * qkvW + col + 8 * c8));
        }
      }
      #pragma unroll
      for (int kx = 0; kx < XK; ++kx) {
        const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
        const uint4 xr = xra[kx];
        float x[8];
        const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
        #pragma unroll
        for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
        float ss = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        if (r < nrows) {
          int j, kind, hl;
          if (r < QR) { j = r >> 4; kind = 0; hl = r & 15; } else { int rr = r - QR; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hl = rr & 1; }
          if (kind < 2) {
            float rsq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            #pragma unroll
            for (int q = 0; q < 8; ++q) x[q] *= rsq;
            if (p.inv_freq) {
              #pragma unroll
              for (int q = 0; q < 4; ++q) {
                float ang = __fmul_rn((float)(seq + j), p.inv_freq[4 * c8 + q]);
                double ad = (double)ang;
                double kq = rint(ad * 0.15915494309189535);
                float ra = (float)fma(-kq, 6.283185307179586, ad);
                float sn, cs; __sincosf(ra, &sn, &cs);
                float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
                x[2 * q] = y0; x[2 * q + 1] = y1;
              }
            }
          }
          if (kind == 0) {
            if (L == 8) {
              const int qm = j * 8 + (hl & 7);
              *(uint2*)(qs + (hl >> 3) * C::QH + qm * 64 + ((((c8 >> 1) ^ ((qm >> 1) & 3))) << 4) + (c8 & 1) * 8) =
                make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
            } else {
              #pragma unroll
              for (int q = 0; q < 8; ++q) x[q] *= sl2;
              *(uint4*)(qs + (hl * 64 + 8 * c8) * 2) = make_uint4(h2pack(x[0], x[1]), h2pack(x[2], x[3]), h2pack(x[4], x[5]), h2pack(x[6], x[7]));
            }
          } else {
            float sc = 1.f / (kind == 1 ? kscale : vscale);
            uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
            uint8_t* dst = nt_s + (kind == 2 ? C::NEWV : 0);
            const int byte = hl * 64 + 8 * c8;
            *(uint2*)(dst + swz(j, byte >> 4) + (byte & 15)) = v;
            const int64_t crow = (S1_QP && L == 1 && visit == 0) ? *(const int64_t*)(smem + C::RED + 4096 + tid * 8) : __ldg(p.cache_loc + vb * L + j);
            *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + hl) * 64 + 8 * c8) = v;
          }
        }
      }
      if (L == 1 && is_last) for (int i = tid; i < 2 * 15 * 8; i += 256) {
        const int kv = i / (15 * 8), rem = i % (15 * 8);
        *(uint4*)(nt_s + kv * C::NEWV + (1 + rem / 8) * 128 + (rem % 8) * 16) = make_uint4(0, 0, 0, 0);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    fk_nbar(1, 256);
    G2DBG(st_pro += gtime() - t0p;)
    CUSCOPE_END(2);
    CUSCOPE_BEGIN(3);
    int units = 0, nxt = -1, npi = 0;
    float o[9][4];
    #pragma unroll
    for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f;
    float la0 = 0.f, la1 = 0.f;
    uint32_t nm0 = 0x7b537b53u, nm1 = 0x7b537b53u;
    uint32_t nc0 = nm0, nc1 = nm1;
    if (L == 8) {
    auto mask_t = [&](uint32_t (&sh)[8][2], int ntk, bool newtile) {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = nn * 8 + 2 * t;
          const int jr = e ? jr1 : jr0;
          const bool ok0 = newtile ? (r < L && r <= jr) : (r < ntk);
          const bool ok1 = newtile ? (r + 1 < L && r + 1 <= jr) : (r + 1 < ntk);
          sh[nn][e] = (ok0 ? (sh[nn][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][e] & 0xffff0000u) : 0xfc000000u);
        }
      }
    };
    G2DBG(int st_ka = 0;)
    int j2_slotB = 0; uint32_t j2_parB = 0; bool j2_hb = false;
    auto compute2 = [&](const uint8_t* skA, const uint8_t* svA, int ntkA, const uint8_t* skB, const uint8_t* svB, int ntkB,
                        bool hb, bool newtile, uint32_t relA, uint32_t relB) {
      uint32_t sa[8][2], sb[8][2];
      const uint32_t dkA = dlo_k + ((uint32_t)(skA - smem) >> 4), dkB = dlo_k + ((uint32_t)(skB - smem) >> 4);
      auto vtr = [&]() {
        const uint32_t a0 = smem_u32(svA) + vx_loff, b0 = smem_u32(svB) + vx_loff;
        #pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
          uint32_t r0, r1, r2, r3;
          ldsm4t((pp < 2 ? a0 : b0) + (pp & 1) * 4096, r0, r1, r2, r3);
          if (newtile) { if (pp) r0 = 0u; r1 = r2 = r3 = 0u; }
          stsm4(vx_st0 ^ (uint32_t)(pp << 5), __byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      };
      {
      vtr();
      wg_fence();
      wg_m64n64k32_e4m3_hss0(sa, G2_QDESC(0), DMK(dkA));
      wg_m64n64k32_e4m3_hss(sa, G2_QDESC(2), DMK(dkA + 2), 1);
      wg_m64n64k32_e4m3_hss0(sb, G2_QDESC(0), DMK(dkB));
      wg_m64n64k32_e4m3_hss(sb, G2_QDESC(2), DMK(dkB + 2), 1);
      wg_commit();
      }
      fk_nbar(2 + h_w, 128);
      wg_wait0();
      if (!newtile) {
        __syncwarp();
        if (J2_SPLIT != 2) asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(relA) : "memory");
        if (hb) asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(relB) : "memory");
        G2DBG(if (lane == 0 && (cw & 3) == 0) { if (J2_SPLIT != 2) J2S(st_ka, cw ? 7 : 5); if (hb) J2S(st_ka + 1, cw ? 7 : 5); })
      }
      if (min(ntkA, ntkB) < TILE) {
        if (ntkA < TILE) mask_t(sa, ntkA, newtile);
        if (ntkB < TILE) mask_t(sb, ntkB, false);
      }
      {
        uint32_t xa0 = sa[0][0], xa1 = sa[0][1], xb0 = sb[0][0], xb1 = sb[0][1];
        #pragma unroll
        for (int nn = 1; nn < 8; ++nn) { xa0 = hmax2u(xa0, sa[nn][0]); xa1 = hmax2u(xa1, sa[nn][1]); xb0 = hmax2u(xb0, sb[nn][0]); xb1 = hmax2u(xb1, sb[nn][1]); }
        const uint32_t x0 = hmax2u(xa0, xb0), x1 = hmax2u(xa1, xb1);
        const uint32_t ym = hmax2u(hfma2u(x0, sl2h, nm0), hfma2u(x1, sl2h, nm1));
        const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
        if (__any_sync(0xffffffff, !(hmf <= (float)P8_TH))) {
          float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
          float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
          mx0 *= sl2; mx1 *= sl2;
          const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
          const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
          m0 = mn0; m1 = mn1;
          nm0 = h2bc(-mn0); nm1 = h2bc(-mn1);
          nc0 = h2bc((float)P8_C - mn0); nc1 = h2bc((float)P8_C - mn1);
          #pragma unroll
          for (int i = 0; i < 9; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
        }
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) {
          if (nn < I4_POLY) { sa[nn][0] = ex2poly(hfma2u(sa[nn][0], sl2h, nc0)); sa[nn][1] = ex2poly(hfma2u(sa[nn][1], sl2h, nc1)); }
          else { sa[nn][0] = ex2h2(hfma2u(sa[nn][0], sl2h, nc0)); sa[nn][1] = ex2h2(hfma2u(sa[nn][1], sl2h, nc1)); }
        }
      }
      {
        uint32_t q8[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          q8[kk][0] = pk8(sa[4 * kk][0], sa[4 * kk + 1][0]); q8[kk][1] = pk8(sa[4 * kk][1], sa[4 * kk + 1][1]);
          q8[kk][2] = pk8(sa[4 * kk + 2][0], sa[4 * kk + 3][0]); q8[kk][3] = pk8(sa[4 * kk + 2][1], sa[4 * kk + 3][1]);
        }
        wg_fence();
        wg_m64n72k32_e4m3_rs(o, q8[0], G2_VDESC8(0));
        wg_m64n72k32_e4m3_rs(o, q8[1], G2_VDESC8(1));
        wg_commit();
      }
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
          if (nn < I4_POLY) { sb[nn][0] = ex2poly(hfma2u(sb[nn][0], sl2h, nc0)); sb[nn][1] = ex2poly(hfma2u(sb[nn][1], sl2h, nc1)); }
          else { sb[nn][0] = ex2h2(hfma2u(sb[nn][0], sl2h, nc0)); sb[nn][1] = ex2h2(hfma2u(sb[nn][1], sl2h, nc1)); }
        }
      {
        uint32_t q8[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          q8[kk][0] = pk8(sb[4 * kk][0], sb[4 * kk + 1][0]); q8[kk][1] = pk8(sb[4 * kk][1], sb[4 * kk + 1][1]);
          q8[kk][2] = pk8(sb[4 * kk + 2][0], sb[4 * kk + 3][0]); q8[kk][3] = pk8(sb[4 * kk + 2][1], sb[4 * kk + 3][1]);
        }
        wg_fence();
        wg_m64n72k32_e4m3_rs(o, q8[0], G2_VDESC8(2));
        wg_m64n72k32_e4m3_rs(o, q8[1], G2_VDESC8(3));
        wg_commit();
      }
      wg_wait0();
    };
    for (;;) {
      constexpr bool KCX = (R & (R - 1)) == 0 && R <= 8;
      static_assert(!I4_KC || KCX, "I4_KC needs a power-of-2 ring <= 8");
      constexpr int LRX = (R == 4 ? 2 : R == 8 ? 3 : R == 2 ? 1 : 0);
      const int slotA = KCX ? (kc & (R - 1)) : (kc % R);
      mb_waitp(bar0 + 8 * slotA, (KCX ? (kc >> LRX) : (kc / R)) & 1);
      const int4 mdA = meta[slotA];
      if (mdA.x < 0) {
        ++kc; units = mdA.y; nxt = mdA.z; npi = mdA.w;
        __syncwarp();
        if (lane == 0) fk_arrive(bar0 + 8 * (R + slotA));
        break;
      }
      const int slotB = KCX ? ((kc + 1) & (R - 1)) : ((kc + 1) % R);
      mb_waitp(bar0 + 8 * slotB, (KCX ? ((kc + 1) >> LRX) : ((kc + 1) / R)) & 1);
      const int4 mdB = meta[slotB];
      const bool hb = mdB.x >= 0;
      kc += hb ? 2 : 1;
      const uint8_t* skA = smem + C::RING + slotA * 2 * C::TB;
      const uint8_t* skB = hb ? smem + C::RING + slotB * 2 * C::TB : skA;
      compute2(skA, skA + C::TB, min(TILE, n - mdA.x), skB, skB + C::TB, hb ? min(TILE, n - mdB.x) : 0, hb, false,
               bar0 + 8 * (R + slotA), hb ? bar0 + 8 * (R + slotB) : 0u);
    }
    if (is_last) { compute2(nt_s, nt_s + C::NEWV, 8, nt_s, nt_s + C::NEWV, 0, false, true, 0u, 0u); ++units; }
    } else {
    uint32_t qb[4][2];
    {
      const uint8_t* qh = qs + (h_w * 8 + g) * 128;
      #pragma unroll
      for (int c = 0; c < 4; ++c) { qb[c][0] = *(const uint32_t*)(qh + (16 * c + 4 * t) * 2); qb[c][1] = *(const uint32_t*)(qh + (16 * c + 4 * t + 2) * 2); }
    }
    auto compute1 = [&](const uint8_t* sk, const uint8_t* sv, int tok0, int ntok, bool need_mask, bool newtile) {
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      const int mi = lane >> 3;
      const int row = tok0 + (mi & 1) * 8 + (lane & 7);
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t r[4];
        ldsm4(smem_u32(sk + swz(row, h_w * 4 + 2 * hf + (mi >> 1))), r[0], r[1], r[2], r[3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          uint32_t a[4] = {P4_UPL(r[2 * cc]), P4_UPL(r[2 * cc + 1]), P4_UPH(r[2 * cc]), P4_UPH(r[2 * cc + 1])};
          mma16(s, a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
        }
      }
      if (need_mask) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int r = g + ((e >> 1) << 3);
          const bool ok = newtile ? (r < 1) : (r < ntok);
          if (!ok) s[e] = -INFINITY;
        }
      }
      float mx0 = fmaxf(s[0], s[2]), mx1 = fmaxf(s[1], s[3]);
      #pragma unroll
      for (int o2 = 4; o2 < 32; o2 <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2));
      }
      const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
      const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
      m0 = mn0; m1 = mn1; la0 *= c0; la1 *= c1;
      #pragma unroll
      for (int i = 0; i < 4; ++i) { o[i][0] *= c0; o[i][1] *= c1; o[i][2] *= c0; o[i][3] *= c1; }
      s[0] = ex2(s[0] - mn0); s[1] = ex2(s[1] - mn1); s[2] = ex2(s[2] - mn0); s[3] = ex2(s[3] - mn1);
      la0 += s[0] + s[2]; la1 += s[1] + s[3];
      const uint32_t pb0 = movt(h2pack(s[0], s[1])), pb1 = movt(h2pack(s[2], s[3]));
      const int vrow = tok0 + ((lane >> 3) & 1) * 8 + (lane & 7);
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t r[4];
        ldsm4t(smem_u32(sv + swz(vrow, h_w * 4 + 2 * hf + (lane >> 4))), r[0], r[1], r[2], r[3]);
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          P4_VFRAG(a, r[2 * cc], r[2 * cc + 1]);
          mma16(o[2 * hf + cc], a, pb0, pb1);
        }
      }
    };
    auto compute1d = [&](const uint8_t* sk, const uint8_t* sv, int tok0, int ntok) {
      float s[2][4];
      const int mi = lane >> 3;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        s[u][0] = s[u][1] = s[u][2] = s[u][3] = 0.f;
        const int row = tok0 + 16 * u + (mi & 1) * 8 + (lane & 7);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t r[4];
          ldsm4(smem_u32(sk + swz(row, h_w * 4 + 2 * hf + (mi >> 1))), r[0], r[1], r[2], r[3]);
          #pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            uint32_t a[4] = {P4_UPL(r[2 * cc]), P4_UPL(r[2 * cc + 1]), P4_UPH(r[2 * cc]), P4_UPH(r[2 * cc + 1])};
            mma16(s[u], a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
          }
        }
      }
      if (ntok < 32) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          #pragma unroll
          for (int e = 0; e < 4; ++e) { const int r = 16 * u + g + ((e >> 1) << 3); if (r >= ntok) s[u][e] = -INFINITY; }
        }
      }
      float mx0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2])), mx1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
      if (__any_sync(0xffffffffu, (mx0 > m0 + 8.f) || (mx1 > m1 + 8.f))) {
      #pragma unroll
      for (int o2 = 4; o2 < 32; o2 <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2));
      }
      const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
      const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
      m0 = mn0; m1 = mn1; la0 *= c0; la1 *= c1;
      #pragma unroll
      for (int i = 0; i < 4; ++i) { o[i][0] *= c0; o[i][1] *= c1; o[i][2] *= c0; o[i][3] *= c1; }
      }
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        s[u][0] = ex2(s[u][0] - m0); s[u][1] = ex2(s[u][1] - m1); s[u][2] = ex2(s[u][2] - m0); s[u][3] = ex2(s[u][3] - m1);
        la0 += s[u][0] + s[u][2]; la1 += s[u][1] + s[u][3];
      }
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint32_t pb0 = movt(h2pack(s[u][0], s[u][1])), pb1 = movt(h2pack(s[u][2], s[u][3]));
        const int vrow = tok0 + 16 * u + ((lane >> 3) & 1) * 8 + (lane & 7);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t r[4];
          ldsm4t(smem_u32(sv + swz(vrow, h_w * 4 + 2 * hf + (lane >> 4))), r[0], r[1], r[2], r[3]);
          #pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            P4_VFRAG(a, r[2 * cc], r[2 * cc + 1]);
            mma16(o[2 * hf + cc], a, pb0, pb1);
          }
        }
      }
    };
    for (;;) {
      constexpr bool KC1 = (R & (R - 1)) == 0 && R <= 8;
      constexpr int LR1 = (R == 4 ? 2 : R == 8 ? 3 : R == 2 ? 1 : 0);
      const int slot = KC1 ? (kc & (R - 1)) : (kc % R);
      G2DBG(if (lane == 0 && (warp == 0 || warp == 4)) J2S(kc, warp ? 6 : 3);)
      mb_waitp(bar0 + 8 * slot, (KC1 ? (kc >> LR1) : (kc / R)) & 1);
      G2DBG(if (lane == 0 && (warp == 0 || warp == 4)) J2S(kc, warp ? 7 : 4);)
      const int4 md = meta[slot];
      ++kc;
      if (md.x < 0) {
        units = md.y; nxt = md.z; npi = md.w;
        __syncwarp();
        asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(bar0 + 8 * (R + slot)) : "memory");
        break;
      }
      const uint8_t* sk = smem + C::RING + slot * 2 * C::TB;
      {
        const int ntd = min(TILE, n - md.x) - 32 * (ws & 1);
        if ((((kc - 1) & 1) == (ws >> 1)) && ntd > 0) compute1d(sk, sk + C::TB, 32 * (ws & 1), ntd);
      }
      G2DBG(if (lane == 0 && (warp == 0 || warp == 4)) J2S(kc - 1, warp ? 14 : 5);)
      __syncwarp();
      asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(bar0 + 8 * (R + slot)) : "memory");
    }
    if (is_last) { if (ws == 0) compute1(nt_s, nt_s + C::NEWV, 0, 16, true, true); ++units; }
    }
    CUSCOPE_END(3);
    G2DBG(const long long t0f = gtime();)
    T6X(const long long t6f = gtime();)
    if (units > 0 || (G2_FL && visit == 0)) {
      CUSCOPE_BEGIN(4);
      uint8_t* wsb = (uint8_t*)p.ws + (size_t)(vb * G2 + grp) * MAXS * PBB;
      if (!G2_FL && tid == 0) s_bc = atomicAdd(p.cnt + G2_NP + vb * G2 + grp, 1);
      if (L == 1) {
        la0 += __shfl_xor_sync(0xffffffff, la0, 4); la0 += __shfl_xor_sync(0xffffffff, la0, 8); la0 += __shfl_xor_sync(0xffffffff, la0, 16);
        la1 += __shfl_xor_sync(0xffffffff, la1, 4); la1 += __shfl_xor_sync(0xffffffff, la1, 8); la1 += __shfl_xor_sync(0xffffffff, la1, 16);
        float* rb = (float*)(smem + C::RED) + ((ws * 2 + h_w) * 8) * 66;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          rb[(2 * t) * 66 + 16 * i + 2 * g] = o[i][0];
          rb[(2 * t + 1) * 66 + 16 * i + 2 * g] = o[i][1];
          rb[(2 * t) * 66 + 16 * i + 2 * g + 1] = o[i][2];
          rb[(2 * t + 1) * 66 + 16 * i + 2 * g + 1] = o[i][3];
        }
        if (g == 0) { rb[(2 * t) * 66 + 64] = m0; rb[(2 * t) * 66 + 65] = la0; rb[(2 * t + 1) * 66 + 64] = m1; rb[(2 * t + 1) * 66 + 65] = la1; }
      }
      fk_nbar(1, 256);
      uint8_t* blob = wsb + (size_t)(G2_FL ? npi : s_bc) * PBB;
      if (L == 1) {
        for (int i = tid; i < 16 * 32; i += 256) {
          const int hr = i >> 5, dp = i & 31, h = hr >> 3, r = hr & 7;
          const float* red = (const float*)(smem + C::RED);
          const float* xs[4] = {red + ((0 * 2 + h) * 8 + r) * 66, red + ((1 * 2 + h) * 8 + r) * 66, red + ((2 * 2 + h) * 8 + r) * 66, red + ((3 * 2 + h) * 8 + r) * 66};
          float M = -1e30f;
          #pragma unroll
          for (int w = 0; w < 4; ++w) M = fmaxf(M, xs[w][64]);
          float Ls = 0.f, y0 = 0.f, y1 = 0.f;
          #pragma unroll
          for (int w = 0; w < 4; ++w) { const float f = ex2(xs[w][64] - M); Ls += xs[w][65] * f; y0 += xs[w][2 * dp] * f; y1 += xs[w][2 * dp + 1] * f; }
          const float inv = Ls > 0.f ? (((SG1_G2 & 1) && L == 1) ? s4_rcp(Ls) : 1.f / Ls) : 0.f;   // sg1 G2
          T6_STH(&((__half2*)blob)[hr * 32 + dp], __floats2half2_rn(y0 * inv, y1 * inv));
          if (dp == 0) T6_STF2(&((float2*)(blob + 16 * 128))[hr], make_float2(M, Ls));
        }
      } else {
        const float l0 = o[8][0], l1 = o[8][2];
        const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
        const int r0 = h_w * 64 + mt * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int D = 0; D < 4; ++D) {
          T6_STU2((uint2*)(blob + r0 * 128 + (16 * D + 4 * t) * 2), make_uint2(h2pack(o[2 * D][0] * i0, o[2 * D + 1][0] * i0), h2pack(o[2 * D][1] * i0, o[2 * D + 1][1] * i0)));
          T6_STU2((uint2*)(blob + r1 * 128 + (16 * D + 4 * t) * 2), make_uint2(h2pack(o[2 * D][2] * i1, o[2 * D + 1][2] * i1), h2pack(o[2 * D][3] * i1, o[2 * D + 1][3] * i1)));
        }
        if (t == 0) { T6_STF2((float2*)(blob + 128 * 128 + r0 * 8), make_float2(m0, l0)); T6_STF2((float2*)(blob + 128 * 128 + r1 * 8), make_float2(m1, l1)); }
      }
      if (!(G2_FL & 2)) __threadfence();
      fk_nbar(1, 256);
      if (tid == 0) T6_RED(p.cnt + G2_DONE + vb * G2 + grp, (uint32_t)units + (G2_FL && visit == 0 ? 1u : 0u) + (is_last ? 0x8000u - (uint32_t)(nchunk + 1 + (G2_FL ? nsplit : 0)) : 0u) + (1u << 16));
      CUSCOPE_END(4);
    }
    fk_nbar(1, 256);
    T6X(if (nxt < 0 && tid == 0) { T6ST(6, t6f); T6ST(7, gtime()); })
    G2DBG(st_fl += gtime() - t0f; if (tid == 0 && visit == 0) G2ST(12, gtime());
          if (nxt < 0 && tid == 0) { G2ST(6, t0f); G2ST(7, gtime()); G2ST(13, st_pro); G2ST(14, st_fl); })
    if (nxt < 0) break;
    vb = nxt;
  }
  G2DBG(if (tid == 0) { J2H(4, clock64()); J2H(5, gtime()); })
  if (!G2_TRIG) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (tid == 0) {
    __threadfence();
    s_bc = atomicAdd(p.cnt + G2_GT, 1) == (int)gridDim.x * G2 - 1;
  }
  fk_nbar(1, 256);
  if (s_bc) {
    for (int i = tid; i < B * G2; i += 256) p.cnt[G2_CH + i] = 0;
    if (tid == 0) p.cnt[G2_GT] = 0;
  }
  T6X(if (tid == 0) T6ST(1, gtime());)
  CUSCOPE_FINISH();
}

#if X2_CH
#define X2_CHV CH
template <int L, int MWO = 0, int CH = 32>
#else
#define X2_CHV 32
template <int L, int MWO = 0>
#endif
__global__ void __launch_bounds__(32 * (MWO ? MWO : (L == 1 ? I3_G2M_W1 : I3_G2M_W8)) + ((T6_PM == 2 || T6_PM == 3) ? 32 : 0) X2_LBM) g2m_kernel(Params p) {
#if !X2_CH
  constexpr int CH = 32;
#endif
  using C = G2Cfg<L>;
  constexpr int MW = MWO ? MWO : (L == 1 ? I3_G2M_W1 : I3_G2M_W8);
  constexpr int PBB = C::PBB, MAXS = G2_MAXS, NSL = C::ROWS / MW;
  const int G2 = p.HKV / 2;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if T6_IL
  const int NRG = (int)gridDim.x / NSL, rg = blockIdx.x % NRG, slice = blockIdx.x / NRG, vb = rg / G2, grp = rg - vb * G2;
#else
  const int rg = blockIdx.x / NSL, slice = blockIdx.x - rg * NSL, vb = rg / G2, grp = rg - vb * G2;
#endif
  const int row = slice * MW + ((T6_PM == 2 || T6_PM == 3) ? min(warp, MW - 1) : warp);
  const int HQ = p.HQ, HKV = p.HKV, qkvW = (2 * HQ + 2 * HKV) * 64;
  const int hh = row / (8 * L), RR = row - hh * (8 * L), j = RR >> 3, qh = grp * 16 + hh * 8 + (RR & 7);
  const __nv_bfloat162 gv = *(const __nv_bfloat162*)(p.qkv + (size_t)(vb * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + 2 * lane);
  const float vscale = *p.v_scale;
  uint32_t v = 0u;
  T6X(if (tid == 0) T6MS(0, gtime());)
#if T6_PM == 4 || T6_PM == 5
  constexpr uint32_t SNT = 0xffffffffu;
  const __half2 e1g = __floats2half2_rn(__fdividef(1.f, 1.f + __expf(-__bfloat162float(gv.x))), __fdividef(1.f, 1.f + __expf(-__bfloat162float(gv.y))));
  X2X(int x2it = 0; X2MS(5, clock64());)
  {
    __shared__ uint32_t s_v;
    if (tid == 0) {
      const int* a = p.cnt + G2_DONE + rg;
      for (int i = 0; i < (1 << 24); ++i) { v = ld_acq(a); X2X(if (i == 0) X2MS(4, x2gt(v)); ++x2it;) if (fk8m_done(v)) break; if (p.amode) __nanosleep(p.amode); }
      s_v = v;
    }
    __syncthreads();
    v = s_v;
  }
  int old = 0;
  if (T6_PM == 4 && lane == 0) old = atomicAdd(p.cnt + G2_MW + rg, 1);
  // result broadcast (SHFL right behind the ATOMG) stalled warp 0 for the L2 round trip right after DONE; now `old` is waited on at the end
  if (tid == 0) old = atomicAdd(p.cnt + G2_MW + rg + lane, 1);
  const int nparts = min((int)(v >> 16), MAXS);
  T6X(if (tid == 0) { T6MS(1, gtime()); T6MS(5, nparts); T6MS(6, rg); })
  X2X(X2MS(6, x2clk(v)); X2MS(0, x2gt(v)); X2MS(3, x2it); X2MS(2, slice | (rg << 8) | (nparts << 16));
      { unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); X2MS(1, sm_); } int x2rt = 0;)
  const uint8_t* base = (const uint8_t*)p.ws + (size_t)rg * MAXS * PBB;
  float M = -1e30f, Ls = 0.f, a0 = 0.f, a1 = 0.f;
  { constexpr int x2p = 0;
  for (int s0 = 0; s0 < nparts; s0 += CH) {
    const int ns = min(CH, nparts - s0);
    uint32_t ov[CH];
    float2 ml = make_float2(-1e30f, 0.f);
    #pragma unroll
    for (int u = 0; u < CH; ++u) ov[u] = u < ns ? t6_ld32(base + (size_t)(s0 + u) * PBB + row * 128 + lane * 4) : 0u;
    uint2 mlu = make_uint2(__float_as_uint(-1e30f), 0u);
    if (lane < ns) mlu = t6_ld64(base + (size_t)(s0 + lane) * PBB + C::ROWS * 128 + row * 8);
    X2X(if (s0 == 0) { if (x2p == 0) X2MS(7, x2clk((uint32_t)ns)); else X2MS2(0, x2clk((uint32_t)ns)); })
    for (int it = 0; it < (1 << 22); ++it) {
      const bool bad = max(max(mlu.x, mlu.y), e2_umax(ov)) == SNT;
      if (!__any_sync(0xffffffff, bad)) break;
      X2X(++x2rt;)
      #pragma unroll
      for (int u = 0; u < CH; ++u) if (u < ns && ov[u] == SNT) ov[u] = t6_ld32(base + (size_t)(s0 + u) * PBB + row * 128 + lane * 4);
      if (lane < ns && (mlu.x == SNT || mlu.y == SNT)) mlu = t6_ld64(base + (size_t)(s0 + lane) * PBB + C::ROWS * 128 + row * 8);
    }
    ml = make_float2(__uint_as_float(mlu.x), __uint_as_float(mlu.y));
    X2X(if (s0 == 0) { const uint32_t d_ = mlu.x ^ ov[0] ^ ov[CH - 1]; if (x2p == 0) X2MS(8, x2clk(d_)); else X2MS2(1, x2clk(d_)); })
    int km_ = __float_as_int(ml.x); km_ = km_ >= 0 ? km_ : (km_ ^ 0x7fffffff);
    km_ = __reduce_max_sync(0xffffffff, km_);
    float Mn = __int_as_float(km_ >= 0 ? km_ : (km_ ^ 0x7fffffff));
    Mn = fmaxf(Mn, M);
    const float c = ex2(M - Mn);
    Ls *= c; a0 *= c; a1 *= c; M = Mn;
    const float w = lane < ns ? ml.y * ex2(ml.x - M) : 0.f;
    {
      __shared__ __align__(16) float s_e2w[MW][32];
      s_e2w[warp][lane] = w;
      __syncwarp();
      float b0 = 0.f, b1 = 0.f, d0 = 0.f, d1 = 0.f, la = 0.f, lb = 0.f;
      #pragma unroll
      for (int u0 = 0; u0 < CH; u0 += 4) {
        const float4 w4 = *(const float4*)&s_e2w[warp][u0];
        const float2 o0 = __half22float2(*(const __half2*)&ov[u0]), o1 = __half22float2(*(const __half2*)&ov[u0 + 1]);
        const float2 o2 = __half22float2(*(const __half2*)&ov[u0 + 2]), o3 = __half22float2(*(const __half2*)&ov[u0 + 3]);
        b0 += w4.x * o0.x; b1 += w4.x * o0.y; la += w4.x;
        d0 += w4.y * o1.x; d1 += w4.y * o1.y; lb += w4.y;
        b0 += w4.z * o2.x; b1 += w4.z * o2.y; la += w4.z;
        d0 += w4.w * o3.x; d1 += w4.w * o3.y; lb += w4.w;
      }
      a0 += b0 + d0; a1 += b1 + d1; Ls += la + lb;
      __syncwarp();
    }
  }
  X2X(if (x2p == 0) X2MS(10, x2clk(__float_as_uint(a0) ^ __float_as_uint(a1))); else X2MS2(3, x2clk(__float_as_uint(a0) ^ __float_as_uint(a1)));)
  }
  T6X(if (tid == 0) T6MS(2, gtime() + (long long)(a0 * 0.f));)
  const float inv = Ls > 0.f ? __fdividef(vscale, Ls) : 0.f, x0 = a0 * inv, x1 = a1 * inv;
  float ss = x0 * x0 + x1 * x1;
  #pragma unroll
  for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
  const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float2 e1gf = __half22float2(e1g);
  const float g0 = e1gf.x, g1 = e1gf.y;
  *(__nv_bfloat162*)(p.out + (size_t)(vb * L + j) * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(x0 * rs * g0, x1 * rs * g1);
  T6X(if (tid == 0) T6MS(3, gtime());)
  X2X(X2MS(11, x2clk(__float_as_uint(rs) ^ __float_as_uint(g0)));)
  {
    uint8_t* bw = (uint8_t*)base;
    for (int i = lane >> 3; i < nparts; i += 4) __stcg((uint4*)(bw + (size_t)i * PBB + row * 128 + (lane & 7) * 16), make_uint4(SNT, SNT, SNT, SNT));
    for (int i = lane; i < nparts; i += 32) __stcg((uint2*)(bw + (size_t)i * PBB + C::ROWS * 128 + row * 8), make_uint2(SNT, SNT));
  }
  X2X(X2MS(12, clock64()); X2MS(15, x2rt);)
  if (tid == 0) {
    if (old == NSL - 1) { p.cnt[G2_DONE + rg] = 0; p.cnt[G2_NP + rg] = 0; p.cnt[G2_MW + rg] = 0; }
    T6X(T6MS(4, gtime() + (old & 0));)
    X2X(X2MS(13, x2clk((uint32_t)old)); X2MS(14, x2gt((uint32_t)old));)
  }
}
#else
  if (p.spn & 1) {
    __shared__ uint32_t s_v;
    if (tid == 0) {
      const int* a = p.cnt + G2_DONE + rg;
      for (int i = 0; i < (1 << 24); ++i) { v = ld_acq(a); if (fk8m_done(v)) break; if (p.amode) __nanosleep(p.amode); }
      fence_acq();
      s_v = v;
    }
    __syncthreads();
    v = s_v;
  } else {
    if (lane == 0) {
      const int* a = p.cnt + G2_DONE + rg;
      for (int i = 0; i < (1 << 24); ++i) { v = ld_acq(a); if (fk8m_done(v)) break; if (p.amode) __nanosleep(p.amode); }
      fence_acq();
    }
    v = __shfl_sync(0xffffffff, v, 0);
  }
  const int nparts = min((int)(v >> 16), MAXS);
  T6X(if (tid == 0) { T6MS(1, gtime()); T6MS(5, nparts); T6MS(6, rg); })
  const uint8_t* base = (const uint8_t*)p.ws + (size_t)rg * MAXS * PBB;
  float M = -1e30f, Ls = 0.f, a0 = 0.f, a1 = 0.f;
  for (int s0 = 0; s0 < nparts; s0 += 32) {
    const int ns = min(32, nparts - s0);
    uint32_t ov[32];
    #pragma unroll
    for (int u = 0; u < 32; ++u) ov[u] = u < ns ? __ldcg((const uint32_t*)(base + (size_t)(s0 + u) * PBB + row * 128 + lane * 4)) : 0u;
    float2 ml = make_float2(-1e30f, 0.f);
    if (lane < ns) ml = __ldcg((const float2*)(base + (size_t)(s0 + lane) * PBB + C::ROWS * 128 + row * 8));
    float Mn = ml.x;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) Mn = fmaxf(Mn, __shfl_xor_sync(0xffffffff, Mn, o2));
    Mn = fmaxf(Mn, M);
    const float c = ex2(M - Mn);
    Ls *= c; a0 *= c; a1 *= c; M = Mn;
    const float w = lane < ns ? ml.y * ex2(ml.x - M) : 0.f;
    float ls = w;
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, o2);
    Ls += ls;
    #pragma unroll
    for (int u = 0; u < 32; ++u) {
      const float wu = __shfl_sync(0xffffffff, w, u);
      if (u < ns) { const float2 o = __half22float2(*(const __half2*)&ov[u]); a0 += wu * o.x; a1 += wu * o.y; }
    }
  }
  T6X(if (tid == 0) T6MS(2, gtime() + (long long)(a0 * 0.f));)
  const float inv = Ls > 0.f ? vscale / Ls : 0.f, x0 = a0 * inv, x1 = a1 * inv;
  float ss = x0 * x0 + x1 * x1;
  #pragma unroll
  for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
  const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
  *(__nv_bfloat162*)(p.out + (size_t)(vb * L + j) * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(x0 * rs * g0, x1 * rs * g1);
  T6X(if (tid == 0) T6MS(3, gtime());)
  if (lane == 0) {
    const int old = atomicAdd(p.cnt + G2_MW + rg, 1);
    if (old == C::ROWS - 1) { p.cnt[G2_DONE + rg] = 0; p.cnt[G2_NP + rg] = 0; p.cnt[G2_MW + rg] = 0; }
    T6X(if (tid == 0) T6MS(4, gtime() + (old & 0));)
  }
}
#endif

#if N1_C
namespace {
template <int L, int RO = 0, int MWO = 0, int TQK = 0>
void attn_g2_launch(Params p, int B, int HKV, int nc, int msm) {
  using C = G2Cfg<L, RO>;
  static bool init = false;
  if (!init) {
    if constexpr (TQK) cudaFuncSetAttribute(g2t_kernel<L, RO>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    else cudaFuncSetAttribute(g2_kernel<L, RO>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    init = true;
  }
  static int initm = 0;
  if (msm > initm) { cudaFuncSetAttribute(g2m_kernel<L, MWO>, cudaFuncAttributeMaxDynamicSharedMemorySize, msm); initm = msm; }
  if constexpr (TQK) g2t_kernel<L, RO><<<dim3(nc + (G2_PROP ? B : 0), HKV / 2), 384, C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  else g2_kernel<L, RO><<<dim3(nc + (G2_PROP ? B : 0), HKV / 2), 384, C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  { cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "g2_kernel launch: ", cudaGetErrorString(e)); }
  cudaLaunchConfig_t cfg = {};
  constexpr int MW = MWO ? MWO : (L == 1 ? I3_G2M_W1 : I3_G2M_W8);
  cfg.gridDim = dim3(B * (HKV / 2) * (C::ROWS / MW)); cfg.blockDim = dim3(32 * MW + ((T6_PM == 2 || T6_PM == 3) ? 32 : 0)); cfg.dynamicSmemBytes = msm > 0 ? msm : 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  { cudaError_t e = cudaLaunchKernelEx(&cfg, g2m_kernel<L, MWO>, p); TORCH_CHECK(e == cudaSuccess, "g2m_kernel launch: ", cudaGetErrorString(e)); }
}
}
#endif
#if N1_C
void attn_g2(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
             int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t nc,
             double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt,
             int64_t msm1, int64_t msm8, int64_t mns, int64_t mmode) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr(); p.ws = ws.data_ptr<float>(); p.cnt = cnt.data_ptr<int>();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = 0; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = L; p.minch = 4; p.minch2 = nc;
  p.amode = (int)mns; p.spn = (int)mmode;
  const int jmw1 = (int)((mmode >> 8) & 0xff), jr8b = (int)((mmode >> 16) & 0xff);
  if (L == 1) {
    if (jmw1 == 2) attn_g2_launch<1, 0, 2>(p, B, HKV, nc, (int)msm1);
    else if (jmw1 == 8) attn_g2_launch<1, 0, 8>(p, B, HKV, nc, (int)msm1);
    else if (jmw1 == 16) attn_g2_launch<1, 0, 16>(p, B, HKV, nc, (int)msm1);
    else if (L6_TQB && B <= L6_TQB) attn_g2_launch<1, 0, 0, 1>(p, B, HKV, nc, (int)msm1);
    else attn_g2_launch<1>(p, B, HKV, nc, (int)msm1);
  } else if (B < jr8b) attn_g2_launch<8, J3_R8LO>(p, B, HKV, nc, (int)msm8);
  else attn_g2_launch<8>(p, B, HKV, nc, (int)msm8);
}
#endif

#if N1_C
int64_t g2_smem(int64_t L) { return L == 1 ? G2Cfg<1>::SMEM : G2Cfg<8>::SMEM; }
#endif

#if N1_A
void attn_j4b(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out, int64_t HQ, int64_t HKV,
              double qk_factor, double sm_scale, torch::Tensor dbg, int64_t ncl, torch::Tensor ws) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.B = 1; p.HQ = HQ; p.HKV = HKV; p.page = 1; p.window = 0; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = 8; p.flat = ncl; p.minch = 4;
  p.ws = ws.data_ptr<float>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(j4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, J4Cfg::SMEM);
    cudaFuncSetAttribute(sk8bm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, G4_SK8BM_SMEM > 288 * 128 ? G4_SK8BM_SMEM : 288 * 128);
    init = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(ncl >= 128 && ncl <= 160, "d2: one reader CTA per output row, at most 20 sources per reader warp");
  j4_kernel<<<dim3((unsigned)ncl), dim3(J4_NT), J4Cfg::SMEM, st>>>(p);
  { cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "j4_kernel launch: ", cudaGetErrorString(e)); }
  return;   // d2: the merge runs inside j4 (no sk8bm node)
  cudaLaunchConfig_t c2 = {};
  c2.gridDim = dim3(128, 1); c2.blockDim = dim3(256);
  c2.dynamicSmemBytes = (int)ncl * J4_NPUB * 128 > G4_SK8BM_SMEM ? (int)ncl * J4_NPUB * 128 : G4_SK8BM_SMEM;
  c2.stream = st;
  cudaLaunchAttribute a2[1];
  a2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a2[0].val.programmaticStreamSerializationAllowed = 1;
  c2.attrs = a2; c2.numAttrs = 1;
  Params pm = p; pm.sm_scale = 1.f; pm.flat = (int)ncl * J4_NPUB;
  if (L2_WM) { pm.spn = 0x4c31; c2.gridDim = dim3(128 + L2_WM, 1); }
  cudaLaunchKernelEx(&c2, sk8bm_kernel, pm);
}
#endif

#if N1_A
int64_t j4_smem() { return J4Cfg::SMEM; }
#endif

#if N1_A
void attn_l3(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out, int64_t HQ, int64_t HKV,
             double qk_factor, double sm_scale, torch::Tensor dbg, int64_t ncl, torch::Tensor ws, int64_t amode, torch::Tensor cnt) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.B = 1; p.HQ = HQ; p.HKV = HKV; p.page = 1; p.window = 0; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = 1; p.flat = ncl; p.minch = 4;
  p.ws = ws.data_ptr<float>(); p.amode = (int)amode; p.cnt = cnt.data_ptr<int>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(l3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L3Cfg::SMEM);
    cudaFuncSetAttribute(sk8bm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, G4_SK8BM_SMEM > 288 * 128 ? G4_SK8BM_SMEM : 288 * 128);
    init = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(!DT1_SK || (ncl > 15 * DT1_RS && ncl <= 160), "dt1 SK: reader CTAs need 15 * DT1_RS < ncl <= 160 (all resident, 1 per SM)");
  l3_kernel<<<dim3((unsigned)ncl), dim3(L3_NT), L3Cfg::SMEM, st>>>(p);
  { cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "l3_kernel launch: ", cudaGetErrorString(e)); }
  if (DT1_SK) return;   // dt1 SK: the merge runs inside l3_kernel (one graph node)
  cudaLaunchConfig_t c2 = {};
  c2.gridDim = dim3(16, 1); c2.blockDim = dim3(L3_MRG ? L3_MW * 32 : 256);
  c2.dynamicSmemBytes = L3_MSMEM ? L3_MSMEM : ((int)ncl * 128 > G4_SK8BM_SMEM ? (int)ncl * 128 : G4_SK8BM_SMEM);
  c2.stream = st;
  cudaLaunchAttribute a2[1];
  a2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a2[0].val.programmaticStreamSerializationAllowed = 1;
  c2.attrs = a2; c2.numAttrs = 1;
  Params pm = p; pm.sm_scale = 1.f; pm.amode = 0;
  if (L3_MRG) {
    static bool init3 = false;
    if (!init3) { cudaFuncSetAttribute(l3m_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, G4_SK8BM_SMEM > 288 * 128 ? G4_SK8BM_SMEM : 288 * 128); init3 = true; }
    TORCH_CHECK(ncl <= L3_MW * L3M_PW, "l3m: too many partials");
    cudaLaunchKernelEx(&c2, l3m_kernel, pm);
  } else cudaLaunchKernelEx(&c2, sk8bm_kernel, pm);
}
#endif

#if N1_A
int64_t l3_smem() { return L3Cfg::SMEM; }
#endif


"""

CPP_SRC = """
void attn_l3(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out, int64_t HQ, int64_t HKV,
             double qk_factor, double sm_scale, torch::Tensor dbg, int64_t ncl, torch::Tensor ws, int64_t amode, torch::Tensor cnt);
int64_t l3_smem();
void attn_j4b(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out, int64_t HQ, int64_t HKV,
              double qk_factor, double sm_scale, torch::Tensor dbg, int64_t ncl, torch::Tensor ws);
int64_t j4_smem();
int64_t sl1_clusters(int64_t cl, int64_t nw);
void attn_sl1(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
              int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t cl, int64_t nw,
              double qk_factor, double sm_scale, torch::Tensor dbg);
int64_t occ(int64_t L);
int64_t sk8b_clusters(int64_t cl);
void attn_sk8b(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
               torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
               int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t cl,
               double qk_factor, double sm_scale, torch::Tensor dbg, int64_t ncl, torch::Tensor ws, torch::Tensor cnt);
int64_t sk_clusters8(int64_t cl, int64_t maxt);
void attn_fk8b(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
               torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
               int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t nc,
               double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt);
void attn_fk8p(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
               torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
               int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t nc,
               double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt);
void attn_fk8(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
              int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t nc,
              double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt, int64_t ckt);
int64_t sk8_clusters(int64_t cl, int64_t maxt);
void attn_sk8(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
              int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t cl,
              double qk_factor, double sm_scale, torch::Tensor dbg, int64_t ncl, torch::Tensor ws, torch::Tensor cnt, int64_t amode, int64_t nwg);
int64_t sk8w_clusters(int64_t cl);
int64_t sk_clusters(int64_t cl, int64_t maxt);
void attn_sk(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
             int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t cl,
             double qk_factor, double sm_scale, torch::Tensor dbg, int64_t nw);
void attn_sk1f(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
             int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t cl,
             double qk_factor, double sm_scale, torch::Tensor dbg, int64_t nw, int64_t ncl, torch::Tensor ws, torch::Tensor cnt);
void attn(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
          torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
          torch::Tensor ws, torch::Tensor cnt, int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page,
          int64_t window, int64_t nctas, int64_t minch, double qk_factor, double sm_scale, torch::Tensor dbg, int64_t flat,
          torch::Tensor tab, torch::Tensor wsf);
void attn_g2(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
             int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t nc,
             double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt,
             int64_t msm1, int64_t msm8, int64_t mns, int64_t mmode);
int64_t g2_smem(int64_t L);
"""

A1_FLATM = int(os.environ.get("OKC_A1_FLATM", 0))   # decode full: flat single-level atomic merge inside af1c (no af1m)
AF1P = int(os.environ.get("OKC_AF1P", 1))           # fork f4: decode full merge kernel polls per-request completion counters (af1p)
AF1P_NSL = int(os.environ.get("OKC_AF1P_NSL", 4))    # ... CTAs per (request, group)
AF1P_TRIG = int(os.environ.get("OKC_AF1P_TRIG", 1000))   # ... af1c PDL trigger: tiles before each CTA's end (1000 = at the start, -1 = at the end)
FK8P_POLL = int(os.environ.get("OKC_FK8P_POLL", 1))  # fork f4: fk8m polls per-request units counters instead of griddepcontrol.wait
SK8BM_POLL = int(os.environ.get("OKC_SK8BM_POLL", 0))  # fork f4: sk8bm polls the publish counter (verify-1 full): measured +0.7..+1.5 us, off
AF1P_NS = int(os.environ.get("OKC_AF1P_NS", 0))      # fork f4: nanosleep between polls (0: none)
AF1P_RLX = int(os.environ.get("OKC_AF1P_RLX", 1))    # fork f4: relaxed polls + one acquire fence (0: acquire load per poll)
AF1P_DIAG = int(os.environ.get("OKC_AF1P_DIAG", 0))  # fork f4: timing diagnostics (wrong output): af1p poll-only, fk8q no-poll
A1_NC = int(os.environ.get("OKC_A1_NC", 8))
FK8P_FLATM = int(os.environ.get("OKC_FK8P_FLATM", 0))   # verify full: flat atomic merge inside fk8p (no fk8m)
FK8P_NC = int(os.environ.get("OKC_FK8P_NC", 4))
RED_V4 = int(os.environ.get("OKC_RED_V4", 1))
G4_SK8BM_EARLY = int(os.environ.get("OKC_G4_SK8BM_EARLY", 1))
G4_SK8BM_SMEM = int(os.environ.get("OKC_G4_SK8BM_SMEM", 118784))
G4_SK1F_EARLY = int(os.environ.get("OKC_G4_SK1F_EARLY", 1))   # ... its dynamic smem (residency rule)   # g4: verify-1 full merge kernel launched early, 1 CTA per freed SM   # g4: af1c ranges interleaved over dispatch rounds   # g4: final owner waits spin on test_wait (sl1, sk8)
F2_KV2 = int(os.environ.get("OKC_F2_KV2", 1))   # f2: sl1 K rows / V rows as two cp.async groups (B >= 2)   # sk8 half-row gathers with .L2::128B (the sibling head CTA hits L2)
G2_R1 = int(os.environ.get("OKC_G2_R1", 4))
G2_R8 = int(os.environ.get("OKC_G2_R8", 5))   # i2: 5-slot verify ring (v32 full -1.1..-2.7 us)
G2_CKT = int(os.environ.get("OKC_G2_CKT", 4))
G2_LPT = int(os.environ.get("OKC_G2_LPT", 1))
G2_MAXS = int(os.environ.get("OKC_G2_MAXS", 320))
G2_TRIG = int(os.environ.get("OKC_G2_TRIG", 1))
G2_PROP = int(os.environ.get("OKC_G2_PROP", 0))
G2_AHEAD = int(os.environ.get("OKC_G2_AHEAD", 2))
J2_SPLIT = int(os.environ.get("OKC_J2_SPLIT", 0))   # fork j2
L6_TQB = int(os.environ.get("OKC_L6_TQB", 16))   # fork l6: g2t_kernel (j6 TQ1 shrinking claims) for q=1 at B <= 16 (d32 pays it back)
G2_N2 = int(os.environ.get("OKC_G2_N2", 3))
G2_N1 = int(os.environ.get("OKC_G2_N1", 0))
G2_STK = int(os.environ.get("OKC_G2_STK", 2))
J2_ATOM = int(os.environ.get("OKC_J2_ATOM", 3))     # fork j2: claim-ahead atomics (resolution + kernel start) not warp-aggregated
G2_FL = int(os.environ.get("OKC_G2_FL", 3))   # i1
I3_G2M = int(os.environ.get("OKC_I3_G2M", 1))
I3_G2M_W1 = int(os.environ.get("OKC_I3_G2M_W1", 4))
I3_G2M_W8 = int(os.environ.get("OKC_I3_G2M_W8", 4))
J5 = os.environ.get("OKC_J5", "J5_CL16=1,J5_RF=1,J5_EPI=1,J5_SKID=1,J5_HH=1")
L8 = os.environ.get("OKC_L8", "L8_EPI2=1,L8_WARM=1,L8_SEPI=1,L8_WARM1=1")   # l8: comma-separated NAME=V macro list (batch-1 sliding successor), part of the module name   # j5: comma-separated NAME=V macro list (batch-1 sliding levers), part of the module name
I3_SL8 = int(os.environ.get("OKC_I3_SL8", 0))                # i3: decode-1 sliding as clusters of 8 x 8-warp CTAs (sl1<8, 8>)
I3_SL8_MAXB = int(os.environ.get("OKC_I3_SL8_MAXB", 1))
J1_OWN4 = int(os.environ.get("OKC_J1_OWN4", 1))      # j1: sl1<4> owner fold of the 16 pushed partials split over the 4 warps
J1_FRONT = int(os.environ.get("OKC_J1_FRONT", 3))    # j1: sl1 front order (bits, see the CUDA macro)
I3_PRE = int(os.environ.get("OKC_I3_PRE", 0))   # i3: 1 = load sl1<8> first (lazy-loading code placement); own module name                # i3: compile the runtime g2m poll knobs
I3_G2M_SMEM1 = int(os.environ.get("OKC_I3_G2M_SMEM1", 0))    # i3: g2m dynamic smem at q=1 (0: leader)
I3_G2M_SMEM8 = int(os.environ.get("OKC_I3_G2M_SMEM8", 0))    # i3: g2m dynamic smem at q=8 (0: leader)
I3_G2M_NS = int(os.environ.get("OKC_I3_G2M_NS", 0))          # i3: g2m nanosleep between polls
I3_G2M_1P = int(os.environ.get("OKC_I3_G2M_1P", 1))          # i3: one g2m poller per CTA (bench 2-5: verify full -1.2..-3.6 us)
I4_UNI = int(os.environ.get("OKC_I4_UNI", 1))
I4_REL = int(os.environ.get("OKC_I4_REL", 1))
I4_KC = int(os.environ.get("OKC_I4_KC", 1 if (G2_R8 & (G2_R8 - 1)) == 0 else 0))   # mask/shift slot math needs a power-of-2 ring
I4_POLY = int(os.environ.get("OKC_I4_POLY", 0))
I5_PP = int(os.environ.get("OKC_I5_PP", 0))   # fork i5 knobs (sk8b, verify-1 full)
I5_OV = int(os.environ.get("OKC_I5_OV", 0))
I5_EPI = int(os.environ.get("OKC_I5_EPI", 1))
I5_FUSE = int(os.environ.get("OKC_I5_FUSE", 0))
I5_TL = int(os.environ.get("OKC_I5_TL", 0))
I5_MICRO = int(os.environ.get("OKC_I5_MICRO", 1))
I5_PF = int(os.environ.get("OKC_I5_PF", 0))
J3_MULTI = int(os.environ.get("OKC_J3_MULTI", 1))   # fork j3: runtime-selected g2 instantiations (compile)
J3_R8LO = int(os.environ.get("OKC_J3_R8LO", 4))     # fork j3: q=8 ring below OKC_J3_R8B (compile)
P1_DUAL = int(os.environ.get("OKC_P1_DUAL", 1))   # fork p1: q=1 g2/g2t consumers on two tiles at once
P1_LZ = int(os.environ.get("OKC_P1_LZ", 1))   # fork p1: lazy rescale in the dual fused step
P4_UP1 = int(os.environ.get("OKC_P4_UP1", 1))   # fork p4: q=1 conversions via mov.b32 {lo, hi}
P4_DUMN = int(os.environ.get("OKC_P4_DUMN", 240))   # fork p4: ALU-only chain length
J3_Q1 = int(os.environ.get("OKC_J3_Q1", 1))         # fork j3: UNI / REL / KC on the q=1 consumer (compile)
J3_MW1 = int(os.environ.get("OKC_J3_MW1", 0))       # fork j3 (runtime): g2m warps per CTA at q=1 (0: I3_G2M_W1; 2 / 8 / 16)
J3_R8B = int(os.environ.get("OKC_J3_R8B", 24))       # fork j3 (runtime): q=8 uses the J3_R8LO ring when B < this (0: never)
J4 = int(os.environ.get("OKC_J4", 1))              # fork j4: verify-1 full producer/consumer kernel (1 CTA/SM) + sk8bm
J4_PIPE = int(os.environ.get("OKC_J4_PIPE", 2))
L4_HAND = int(os.environ.get("OKC_L4_HAND", 1))   # fork l4: j4 parity hand-off combine (J4_MAXT 10 for its smem)
J4_MAXT = int(os.environ.get("OKC_J4_MAXT", 10 if L4_HAND else 11))
J4_NWG = int(os.environ.get("OKC_J4_NWG", 4))      # fork j4: consumer warpgroups (2: one per head; 4: two per head, alternate tiles)
J4_CREG = int(os.environ.get("OKC_J4_CREG", 112 if J4_NWG == 4 else 160))
J4_CMB = int(os.environ.get("OKC_J4_CMB", 1))
J4_SPL = int(os.environ.get("OKC_J4_SPL", 64))   # fork j4: CTA range granularity in tokens (32 or 64)
L3 = int(os.environ.get("OKC_L3", 1))   # fork l3: decode-1 full producer/consumer kernel (1 CTA/SM) + sk8bm (L = 1)
L3_MAXT = int(os.environ.get("OKC_L3_MAXT", 11))   # tiles resident per CTA (else sk1f)
L3_GR = int(os.environ.get("OKC_L3_GR", 8))   # CTA range granularity (tokens)
L3_NEWX = int(os.environ.get("OKC_L3_NEWX", 0))   # capacity tokens taken off the last CTA
L3_NS = int(os.environ.get("OKC_L3_NS", 4))   # consumer streams per kv head
L3_PWAIT = int(os.environ.get("OKC_L3_PWAIT", 1))   # producer waits for its last tile before exiting
L3_MSMEM = int(os.environ.get("OKC_L3_MSMEM", 0))   # sk8bm dynamic smem (0: j4's rule)
L3_TST = int(os.environ.get("OKC_L3_TST", 0))   # debug: sk8bm globaltimer stamps (SK8B_TSTAMP)
L3_MRG = int(os.environ.get("OKC_L3_MRG", 1))   # merge: 1 l3m, 0 sk8bm
L3_TL = int(os.environ.get("OKC_L3_TL", 1))   # partials row-major by output row, l3m bulk copies
L3_EARLY = int(os.environ.get("OKC_L3_EARLY", 1))   # stream partials written as each warp finishes
L3_MW = int(os.environ.get("OKC_L3_MW", 8))   # l3m warps
L3_HB = int(os.environ.get("OKC_L3_HB", 1))   # mbarrier per 32-key half tile
L3_EPI = int(os.environ.get("OKC_L3_EPI", 1))   # f16 stream partials + per-thread weights
L3_AMODE = int(os.environ.get("OKC_L3_AMODE", 0))   # fork l3 runtime bits (not in the module name): 1 dry epilogue warm-up by the producer warps, 2 per-thread stream weights
L2_WM = int(os.environ.get("OKC_L2_WM", 4))   # fork l2: warm-up-only sk8bm CTAs for verify-1 full (j4)
_J4_FULLNAME = "okc_attn_fa_j4" + f"_g2_r1{G2_R1}_g2_r8{G2_R8}_g2_ckt{G2_CKT}_g2_lpt{G2_LPT}_g2_maxs{G2_MAXS}_g2_trig{G2_TRIG}_g2_prop{G2_PROP}_g2_ahead{G2_AHEAD}_g2_nc0f{G2_FL}_i3m{I3_G2M}s8{I3_SL8}p{I3_PRE}w{I3_G2M_W1}x{I3_G2M_W8}_i4t0u{I4_UNI}r{I4_REL}k{I4_KC}w0p0y{I4_POLY}l0q0_i5pp{I5_PP}ov{I5_OV}e{I5_EPI}f{I5_FUSE}t{I5_TL}m{I5_MICRO}p{I5_PF}_j4p{J4_PIPE}r0c{J4_CREG}t{J4_MAXT}w{J4_NWG}m{J4_CMB}s{J4_SPL}" + f"_f{A1_FLATM}n{A1_NC}k{FK8P_FLATM}n{FK8P_NC}r{RED_V4}l0p{AF1P}s{AF1P_NSL}t{AF1P_TRIG}q{FK8P_POLL}m{SK8BM_POLL}z{AF1P_NS}x{AF1P_RLX}d{AF1P_DIAG}v6kv{F2_KV2}g4s0r0e{G4_SK8BM_EARLY}h{G4_SK8BM_SMEM // 1024}i{G4_SK1F_EARLY}" + f"_j1f{J1_FRONT}o{J1_OWN4}_j3q{J3_Q1}b{J3_R8B}m{J3_MULTI}l{J3_R8LO}_l3on{L3}maxt{L3_MAXT}gr{L3_GR}newx{L3_NEWX}ns{L3_NS}pwait{L3_PWAIT}msmem{L3_MSMEM}tst{L3_TST}mrg{L3_MRG}tl{L3_TL}early{L3_EARLY}prog0mw{L3_MW}dx0hb{L3_HB}epi{L3_EPI}" + f"_j2a{J2_ATOM}s{J2_SPLIT}" + f"_l6tq{L6_TQB}n{G2_N2}{G2_N1}s{G2_STK}" + f"_l2wm{L2_WM}"
_J4_FULLNAME += f"_l4h{L4_HAND}"
PE1_DEFAULT = "PE1_S8CI=1,PE1_S4CI=1"   # pe1: the shipped OKC_PE1 knob list (see the PE1 line below)
_J4_FULLNAME += f"_p1d{P1_DUAL}z{P1_LZ}e0"
_J4_FULLNAME += f"_p4e0d0n{P4_DUMN}u{P4_UP1}s0"   # fork p4   # fork p1
import hashlib as _hl
_J7_KW = {}
def _j7_load_inline(*a, **kw):   # j7: keep the leader's build flags for the h3 module
    _J7_KW.update(kw); return load_inline(*a, **kw)
_J4_NAME = "okc_attn_fa_m68sx_" + _hl.md5((_J4_FULLNAME + "_j5" + J5 + "_l8" + L8).encode()).hexdigest()[:16] + ("_dbg" if os.environ.get("OKC_KDEBUG") else "")   # j4: names over 200 chars fail to import
N7_LAYOUT = os.environ.get("OKC_N7_LAYOUT", "a|b|c|d")   # fork n7: module groups (parts a b c d)
N7_H3SLIM = int(os.environ.get("OKC_N7_H3SLIM", 1))   # fork n7: h3p module compiled with N1_MASK=0 (h3p kernels only)
N7_KSLIM = int(os.environ.get("OKC_N7_KSLIM", 1))   # fork n7: l9k module compiled with N1_MASK=0 (l5_kernel + its g2m<8> only)
N7_POOL = int(os.environ.get("OKC_N7_POOL", 0))   # fork n7: build threads (0: one per module)
N7_SALT = os.environ.get("OKC_N7_SALT", "")   # fork n7: added to every module name (forces a cold build to time prepare)
_N7_FUN = {'a': ['attn_sl1', 'sl1_clusters', 'attn_sk8', 'sk8w_clusters', 'attn_j4b', 'j4_smem', 'attn_l3', 'l3_smem'], 'b': ['attn_sl1', 'sl1_clusters', 'attn_sk8'], 'c': ['attn_g2', 'g2_smem'], 'd': ['attn', 'occ', 'sk_clusters8', 'attn_sk1f', 'attn_sk', 'sk_clusters', 'attn_sk8', 'sk8_clusters', 'attn_fk8', 'attn_fk8b', 'attn_sk8b', 'sk8b_clusters', 'attn_fk8p']}
_N7_XFD = {}   # fork n7: per-group extra nvcc flags
P2 = os.environ.get("OKC_P2", "P2_D=1088,Q1_O=40")   # p2: sl1<4> macro list (group b only; part of its module name via xf)
_N7_XFD["b"] = ",".join("-D" + x for x in P2.split(",") if x)
S4 = os.environ.get("OKC_S4", "S4_E=40")   # s4: epilogue audit macro list (groups a and b; part of their module names via xf)
_N7_XFD["a"] = ",".join("-D" + x for x in S4.split(",") if x)
_N7_XFD["b"] = ",".join(x for x in [_N7_XFD["b"], _N7_XFD["a"]] if x)
T9 = os.environ.get("OKC_T9", "T9_WS=1,T9_PW=8,T9_EB=1")   # t9: sk8<4,true> macro list (T9_WS, T9_TS, T9_PE; group b only; part of its module name)
_N7_XFD["b"] = ",".join(x for x in [_N7_XFD["b"]] + ["-D" + x for x in T9.split(",") if x] if x)
U6 = os.environ.get("OKC_U6", "U6_PI=1,U6_TF=3")   # u6: sk8<4,true> front/tail macro list (group b only; part of its module name)
_N7_XFD["b"] = ",".join(x for x in [_N7_XFD["b"]] + ["-D" + x for x in U6.split(",") if x] if x)
T8 = os.environ.get("OKC_T8", "")   # u5 (t8): B=1 sliding RoPE reduction macro list (group a only; part of its module name)
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + y for y in T8.split(",") if y] if x)
U4 = os.environ.get("OKC_U4", "U4_PM=1")   # u4: sk8<2,true> front macro list (group a only; part of its module name via xf)
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in U4.split(",") if x] if x)
U9 = os.environ.get("OKC_U9", "U9_F8=1,U9_LB=1,U9_FT=1,U9_PX=1")   # u9: sk8<2,true> tile-chain macro list (group a only; part of its module name via xf)
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in U9.split(",") if x] if x)
B1 = os.environ.get("OKC_B1", "")   # b1: sk8<2,true> tile-chain macro list (B1_MK, B1_NB, B1_WO, B1_KV; lab B1_ST, B1_AB; group a only, in its module name via xf)
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in B1.split(",") if x] if x)
VT1 = os.environ.get("OKC_VT1", "B1_MK=1,VT1_SG=1,VT1_S4=1")   # vt1: sk8<2,true> merge-tail macro list (VT1_S4, VT1_UN, VT1_SW; B1_MK may ride here); group a only, in its module name via xf
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in VT1.split(",") if x] if x)
C1 = os.environ.get("OKC_C1", "C1_ON=1,C1_X=7")   # c1: decode-1 sliding (sl1<8>) as two per-kv-head 16-clusters (group a only; part of its module name via xf; "" = m48 code)
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in C1.split(",") if x] if x)
D2 = os.environ.get("OKC_D2", "D2_ME=1,D2_PF=3")   # d2: verify-1 full as one kernel (j4 + in-kernel sentinel merge, no sk8bm) macro list (group a only; part of its module name via xf)
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in D2.split(",") if x] if x)
_D2_ME = any(x.split("=")[0] == "D2_ME" and x.split("=", 1)[1] != "0" for x in D2.split(",") if x)
DT1 = os.environ.get("OKC_DT1", "DT1_SK=1,DT1_RS=1")   # dt1: decode-1 full macro list (group a only; part of its module name via xf; "" = m49 code). SK: one kernel, in-kernel sentinel merge (no l3m node); RS: reader CTA stride; S2: l3 S as two 2-deep mma chains; M=2: l3m division-free final (only without SK)
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in DT1.split(",") if x] if x)
DT1_SK = int(dict((x.split("=", 1) + ["1"])[:2] for x in DT1.split(",") if x).get("DT1_SK", 0))
OF8 = os.environ.get("OKC_OF8", "OF8_OF=1,OF8_SW=1,OF8_RQ=1")   # of8: sl1<8> owner-tail macro list (OF8_OF, OF8_ML, OF8_EH, OF8_SH; lab OF8_ST), ',' '+' or ';' separated; group a only, in its module name via xf; "" = m59 code
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in OF8.replace("+", ",").replace(";", ",").split(",") if x] if x)
DT2 = os.environ.get("OKC_DT2", "DT2_DYN=1,DT2_SP=1,DT2_PC=1,DT2_LJ=1")   # dt2: l3 consumer-backlog macro list ('+' or ','; group a only, in its module name via xf; "" = m52 code). DYN: per-head job counter; PC: producer warps join the jobs
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in DT2.replace("+", ",").split(",") if x] if x)
V1 = os.environ.get("OKC_V1", "V1_F8=1")   # v1: sk8<4,true> FP8 tile-chain macro list (group b only; part of its module name via xf)
_N7_XFD["b"] = ",".join(x for x in [_N7_XFD["b"]] + ["-D" + x for x in V1.split(",") if x] if x)
WB1 = os.environ.get("OKC_WB1", "WB1_E=1,WB1_OF=1")   # wb1: sl1<4> macro list (group b only; part of its module name via xf; "" = m51 code)
_N7_XFD["b"] = ",".join(x for x in [_N7_XFD["b"]] + ["-D" + x for x in WB1.replace("+", ",").split(",") if x] if x)
MI1 = os.environ.get("OKC_MI1", "MI1_B2=4,MI1_VT=1,MI1_TP=1,MI1_MK=1")   # mi1: sk8<4,true> MIO relief macro list ('+', '/' or ','; MI1_B1, MI1_TAU, MI1_B2, MI1_BW, MI1_VT, MI1_TP, MI1_MK; group b only, in its module name via xf; "" = m58 code)
_N7_XFD["b"] = ",".join(x for x in [_N7_XFD["b"]] + ["-D" + x for x in MI1.replace("+", ",").replace("/", ",").split(",") if x] if x)
LD4 = os.environ.get("OKC_LD4", "LD4_SW=1,LD4_PR=1,LD4_ZN=1,LD4_MK=1")   # ld4: sk8<4,true> code-diet macro list ('+', '/' or ','; LD4_SW, LD4_MK, LD4_PR, LD4_ZN; group b only, in its module name via xf; "" = m62 code)
_N7_XFD["b"] = ",".join(x for x in [_N7_XFD["b"]] + ["-D" + x for x in LD4.replace("+", ",").replace("/", ",").split(",") if x] if x)
ID4 = os.environ.get("OKC_ID4", "ID4_H1=1,ID4_AD=1,ID4_MK=2,ID4_RQ=1")   # id4: sl1<4> post-landing instruction diet ('+', '/' or ','; ID4_H1, ID4_AD, ID4_MK, ID4_PA, ID4_RQ, ID4_PH; group b only, in its module name via xf; "" = m64 code)
_N7_XFD["b"] = ",".join(x for x in [_N7_XFD["b"]] + ["-D" + x for x in ID4.replace("+", ",").replace("/", ",").split(",") if x] if x)
ID5 = os.environ.get("OKC_ID5", "ID5_ML=1,ID5_LQ=1,ID5_OQ=1")   # id5: sl1<4> instruction diet round 2 ('+', '/' or ','; ID5_PS, ID5_ML, ID5_LQ, ID5_OQ; group b only, in its module name via xf; "" = m66 code)
_N7_XFD["b"] = ",".join(x for x in [_N7_XFD["b"]] + ["-D" + x for x in ID5.replace("+", ",").replace("/", ",").split(",") if x] if x)
BD1 = os.environ.get("OKC_BD1", "BD1_JD=6,BD1_JP=1")   # bd1: bounded in-flight producer ports macro list ('+', '/' or ','): BD1_JD, BD1_JP (j4) and BD1_UVT (sk8<2,true>) into group a's xf, BD1_HS (h3p<8>) into H3_FLAGS; each in its module's name; "" = m60 code (SASS-identical in all 45 functions)
_BD1_KV = [x for x in BD1.replace("+", ",").replace("/", ",").split(",") if x]
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in _BD1_KV if not x.startswith("BD1_HS")] if x)
BS1 = os.environ.get("OKC_BS1", "BS1_BK=2")   # bs1: j4 publish macro list ('+', '/' or ','): BS1_BK (1 TMA bulk-store publish, dead; 2 plain stores into CTA-contiguous 2 KB warp blocks, shipped) + its options (BS1_G, BS1_ML, BS1_LY, BS1_W16, BS1_M16, BS1_PAD), lab BS1_TS / BS1_TF (KDEBUG stamps); group a xf (module name); "" = m64's j4
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in BS1.replace("+", ",").replace("/", ",").split(",") if x] if x)
SD1 = os.environ.get("OKC_SD1", "SD1_SW=1")   # sd1: j4 / l3 SASS diet macro list ('+', '/' or ','): SD1_SW (j4 producer-first layout), SD1_JI, SD1_JQ, SD1_RU (bit 1 j4, bit 2 l3 reader loops), SD1_LI (l3 issue) into group a's xf (module name); "" = m62's j4 / l3 (SASS-identical)
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in SD1.replace("+", ",").replace("/", ",").split(",") if x] if x)
PE1 = os.environ.get("OKC_PE1", PE1_DEFAULT)   # pe1: batch-1 / B=16-32 sliding front macro list ('+', '/', ';' or ','): PE1_S8* (sl1<8>) and PE1_K2* (sk8<2,true>) into group a's xf, PE1_S4* (sl1<4>) into group b's, PE1_ST (lab stamps) into both; each in its module's name; "" = m64 code
_PE1_KV = [x for x in PE1.replace("+", ",").replace("/", ",").replace(";", ",").split(",") if x]
_N7_XFD["a"] = ",".join(x for x in [_N7_XFD["a"]] + ["-D" + x for x in _PE1_KV if x.startswith(("PE1_S8", "PE1_K2", "PE1_ST"))] if x)
_N7_XFD["b"] = ",".join(x for x in [_N7_XFD["b"]] + ["-D" + x for x in _PE1_KV if x.startswith(("PE1_S4", "PE1_ST"))] if x)
S3_VTA = int(os.environ.get("OKC_S3_VTA", 0))   # u5 (s3): sk8<4,true> V^T build from offsets computed once (group b only)
_N7_XFD["b"] += ",-DS3_VTA=1" if S3_VTA else ""
S1_FL = int(os.environ.get("OKC_S1_FL", 1))   # fork s1: home chunk before the CTA barrier, next chunk resolved first
S1_QP = int(os.environ.get("OKC_S1_QP", 1))   # fork s1: q=1 consumers' visit-0 rows at kernel start
S1_QP8 = int(os.environ.get("OKC_S1_QP8", 0))
S1_FL8 = int(os.environ.get("OKC_S1_FL8", 0))   # fork s1: S1_FL in l5 (verify full)
_N7_XFD["c"] = f"-DS1_FL={S1_FL},-DS1_QP={S1_QP}"
T6_ST = int(os.environ.get("OKC_T6_ST", 0))   # fork t6: per-CTA end stamps (lab only)
T6_PM = int(os.environ.get("OKC_T6_PM", 5))   # fork t6: progressive g2m
T6_DR = int(os.environ.get("OKC_T6_DR", 1))   # fork t6: drain items (bit mask)
T6_NS = int(os.environ.get("OKC_T6_NS", 0))   # fork t6: spare knob
T6_IL = int(os.environ.get("OKC_T6_IL", 1))   # fork t6: g2m CTA -> (request, slice) interleaved
T6_KN = {"ST": T6_ST, "PM": T6_PM, "DR": T6_DR, "NS": T6_NS, "IL": T6_IL}
T6_XF = [f"-DT6_{k_}={v_}" for k_, v_ in T6_KN.items() if v_]
_N7_XFD["c"] = ",".join([_N7_XFD["c"]] + T6_XF)
E1_Q1X = int(os.environ.get("OKC_E1_Q1X", 1))   # e1: x2's EA + FC in g2m<1> (group c, decode full)
E1_EPI = int(os.environ.get("OKC_E1_EPI", 1))   # e1: g2m gate sigmoid before the fold, __fdividef v-scale (groups c, k)
E1_RP = int(os.environ.get("OKC_E1_RP", 1))     # e1: g2m 16-B re-poison stores (groups c, k)
E1_XF = (["-DE1_EPI=1"] if E1_EPI else []) + (["-DE1_RP=1"] if E1_RP else [])   # e1: groups c and k (module names)
E2_KN = {k_: int(os.environ.get("OKC_E2_" + k_, d_)) for k_, d_ in (("AT", 1), ("GS", 1), ("WS", 1), ("CK", 1), ("RP", 0), ("SP", 0), ("PF", 0))}   # e2: g2m post-DONE chain knobs (groups c, k)
E1_XF += [f"-DE2_{k_}={v_}" for k_, v_ in E2_KN.items() if v_]   # e2: into groups c and k with e1's flags (module names)
_N7_XFD["c"] = ",".join([_N7_XFD["c"]] + E1_XF + (["-DX2_EA=1", "-DX2_FC=1"] if E1_Q1X else []))
T4_G2 = int(os.environ.get("OKC_T4_G2", 1))     # u5 (t4): g2<8> compute2 exps as e4m3 codes (group c; runs only with l5 off)
T4_GC = int(os.environ.get("OKC_T4_GC", 6))
T4_GTH = int(os.environ.get("OKC_T4_GTH", 2))
T4_SB = int(os.environ.get("OKC_T4_SB", -46))   # t4: code bias (1/100 codes)
assert T4_GC + T4_GTH <= 8, "t4: e4m3 code headroom (P <= 2^8.75)"
if T4_G2:
    _N7_XFD["c"] = ",".join(x for x in [_N7_XFD.get("c", ""), f"-DT4_G2=1,-DT4_GC={T4_GC},-DT4_GTH={T4_GTH},-DT4_SB={T4_SB}"] if x)
SG1 = os.environ.get("OKC_SG1", "SG1_SL8=7")   # sg1: IEEE rcp / div -> approx on scored epilogue chains ("" = m51 code)
_SG1_KV = [x for x in SG1.split(",") if x and x.split("=", 1)[1] != "0"]
_SG1_TO = {"SG1_SL8": "a", "SG1_B4": "b", "SG1_G2": "c", "SG1_GM": "ck", "SG1_H3": "h", "SG1_L5": "k"}
_SG1_F = {g_: ["-D" + x for x in _SG1_KV if g_ in _SG1_TO.get(x.split("=")[0], "abchk")] for g_ in "abchk"}
for g_ in "abc":
    _N7_XFD[g_] = ",".join(x for x in [_N7_XFD.get(g_, "")] + _SG1_F[g_] if x)
_N7_BIT = {"a": 1, "b": 2, "c": 4, "d": 8}
_N7_GROUPS = [g for g in N7_LAYOUT.split("|") if g]
assert sorted("".join(_N7_GROUPS)) == ["a", "b", "c", "d"], N7_LAYOUT
_J7_KW["extra_cuda_cflags"] = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", f"-DL2_WM={L2_WM}", f"-DA1_FLATM={A1_FLATM}", f"-DA1_NC={A1_NC}", f"-DFK8P_FLATM={FK8P_FLATM}", f"-DFK8P_NC={FK8P_NC}", f"-DRED_V4={RED_V4}", f"-DF2_KV2={F2_KV2}", f"-DG4_SK8BM_EARLY={G4_SK8BM_EARLY}", f"-DG4_SK8BM_SMEM={G4_SK8BM_SMEM}", f"-DG4_SK1F_EARLY={G4_SK1F_EARLY}", f"-DAF1P={AF1P}", f"-DAF1P_NSL={AF1P_NSL}", f"-DAF1P_TRIG={AF1P_TRIG}", f"-DFK8P_POLL={FK8P_POLL}", f"-DSK8BM_POLL={SK8BM_POLL}", f"-DAF1P_NS={AF1P_NS}", f"-DAF1P_RLX={AF1P_RLX}", f"-DAF1P_DIAG={AF1P_DIAG}", f"-DG2_R1={G2_R1}", f"-DG2_R8={G2_R8}", f"-DG2_CKT={G2_CKT}", f"-DG2_LPT={G2_LPT}", f"-DG2_MAXS={G2_MAXS}", f"-DG2_TRIG={G2_TRIG}", f"-DG2_PROP={G2_PROP}", f"-DG2_AHEAD={G2_AHEAD}", f"-DG2_FL={G2_FL}", f"-DI3_G2M={I3_G2M}", f"-DI3_SL8={I3_SL8}", f"-DI3_G2M_W1={I3_G2M_W1}", f"-DI3_G2M_W8={I3_G2M_W8}", f"-DI4_UNI={I4_UNI}", f"-DI4_REL={I4_REL}", f"-DI4_KC={I4_KC}", f"-DI4_POLY={I4_POLY}", f"-DI5_PP={I5_PP}", f"-DI5_OV={I5_OV}", f"-DI5_EPI={I5_EPI}", f"-DI5_FUSE={I5_FUSE}", f"-DI5_TL={I5_TL}", f"-DI5_MICRO={I5_MICRO}", f"-DI5_PF={I5_PF}", f"-DJ3_MULTI={J3_MULTI}", f"-DJ3_R8LO={J3_R8LO}", f"-DJ3_Q1={J3_Q1}", f"-DP1_DUAL={P1_DUAL}", f"-DP1_LZ={P1_LZ}", f"-DP4_DUMN={P4_DUMN}", f"-DP4_UP1={P4_UP1}", f"-DJ1_FRONT={J1_FRONT}", f"-DJ1_OWN4={J1_OWN4}", f"-DJ2_ATOM={J2_ATOM}", f"-DJ2_SPLIT={J2_SPLIT}", "-DJ6_TQ1=1", f"-DL6_TQB={L6_TQB}", f"-DG2_N2={G2_N2}", f"-DG2_N1={G2_N1}", f"-DG2_STK={G2_STK}", f"-DJ4_PIPE={J4_PIPE}", f"-DJ4_MAXT={J4_MAXT}", f"-DJ4_NWG={J4_NWG}", f"-DJ4_CREG={J4_CREG}", f"-DJ4_CMB={J4_CMB}", f"-DJ4_SPL={J4_SPL}", f"-DL4_HAND={L4_HAND}", f"-DL3_MAXT={L3_MAXT}", f"-DL3_GR={L3_GR}", f"-DL3_NEWX={L3_NEWX}", f"-DL3_NS={L3_NS}", f"-DL3_PWAIT={L3_PWAIT}", f"-DL3_MSMEM={L3_MSMEM}", f"-DL3_TST={L3_TST}", f"-DL3_MRG={L3_MRG}", f"-DL3_TL={L3_TL}", f"-DL3_EARLY={L3_EARLY}", f"-DL3_MW={L3_MW}", f"-DL3_HB={L3_HB}", f"-DL3_EPI={L3_EPI}"] + ([f"-DSK8B_TSTAMP=2"] if L3_TST else []) + [f"-D{x}" for x in J5.split(",") if x] + [f"-D{x}" for x in L8.split(",") if x] + (["-DOKC_KDEBUG"] if os.environ.get("OKC_KDEBUG") else [])
import time as _n7t
_N7_T0 = _n7t.time()
_N7_TIMES = {}
_N7_DBG = "_dbg" if os.environ.get("OKC_KDEBUG") else ""


def _n7_build(g):
    mask = sum(_N7_BIT[x] for x in g)
    xf = [f"-DN1_MASK={mask}"] + [x for x in os.environ.get("OKC_N7_XF_" + g, _N7_XFD.get(g, "")).split(",") if x]
    fun = []
    for x in g:
        fun += [n for n in _N7_FUN[x] if n not in fun]
    name = "okc_attn_fa_m68s" + g + "_" + _hl.md5((_J4_FULLNAME + "_j5" + J5 + "_l8" + L8 + str(xf) + N7_SALT).encode()).hexdigest()[:16] + _N7_DBG
    t0 = _n7t.time()
    m = load_inline(name, cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=fun,
                    extra_cuda_cflags=list(_J7_KW["extra_cuda_cflags"]) + xf, verbose=False)
    _N7_TIMES[g] = _n7t.time() - t0
    return m
# ==== H3 KNOBS ====
H3 = int(os.environ.get("OKC_H3", 1))   # h3: verify sliding B >= 2 (page 1, tp8): one-warpgroup 16-cluster kernel (0: the leader's sk8)
H3_MINBD = int(os.environ.get("OKC_H3_MINBD", 9))   # smallest batch dispatched to h3p. The rules (Nov 2026) require split-KV partial sums in
# BF16 / FP16 or wider: h3p<16> (B <= H3_PH8MINB) merges its cluster partials through e4m3 rows (H3_P8, which H3_PV8 needs),
# so B <= 8 runs sk8 (f32 partials) instead; B 9..16 runs h3p<8> with T2_NC=2, whose partials are f16.
H3_MAXB = int(os.environ.get("OKC_H3_MAXB", 16))   # h3: largest batch dispatched to h3 (clusters must be resident in one wave)
H3_ALIAS = int(os.environ.get("OKC_H3_ALIAS", 2))   # h3: 0 dedicated slots, 1 slots alias tile 0 (cluster barrier before the push), 2 alias for B > 16
H3_MINB = int(os.environ.get("OKC_H3_MINB", 5))   # h3: CTAs per SM asked of ptxas (aliasing instance)
H3_MINB0 = int(os.environ.get("OKC_H3_MINB0", 3))   # h3: CTAs per SM asked of ptxas (dedicated-slot instance)
H3_HH2 = int(os.environ.get("OKC_H3_HH2", 1))   # h3: B <= 16 instance computes both heads of a tile at once (needs H3_MINB0 <= 3)
H3_TO = int(os.environ.get("OKC_H3_TO", 0))   # h3: (WS) warp 2 issues K, warp 3 V, tile 0 before tile 1
H3_QL = int(os.environ.get("OKC_H3_QL", 0))   # h3: (B <= 16, WS) every CTA converts all 128 q rows (no DSMEM q push)
H3_PAD0 = int(os.environ.get("OKC_H3_PAD0", 0))   # h3: dynamic smem (KB) of the B <= 16 instance (80: at most 2 CTAs per SM)
H3_P8 = int(os.environ.get("OKC_H3_P8", 1))   # h3: partials pushed as e4m3 rows (half the DSMEM bytes)
H3_FL = int(os.environ.get("OKC_H3_FL", 2))   # h3: owner fold: 1 no shuffle chains, 2 + new keys before the wait, f16x2 partial sums
H3_DP = int(os.environ.get("OKC_H3_DP", 0))   # h3: partials in the C-fragment dim order; the B <= 16 instance pushes straight from registers
H3_ABL = int(os.environ.get("OKC_H3_ABL", 0))   # h3: ablation for stamps only (1 no ex2, 2 no PV, 4 no V^T conversion): wrong results
H3_PIPE = int(os.environ.get("OKC_H3_PIPE", 1))   # h3: (H3_HH2) S1 under softmax0, PV0 under softmax1
H3_WS = int(os.environ.get("OKC_H3_WS", 1))   # h3: warp-specialized front (warps 2, 3: page table + KV; warps 0, 1: q prologue + push)
H3_PH = int(os.environ.get("OKC_H3_PH", 1))   # j7: B <= 16: one 16-cluster per (request, kv head), 128 tokens of one head per CTA as one 128-key step (h3p_kernel)
H3_PH8MINB = int(os.environ.get("OKC_H3_PH8MINB", 8))   # j7: batches above this use the per-head 8-cluster instance (256 tokens per CTA, 2 steps)
H3_QLP = int(os.environ.get("OKC_H3_QLP", 1))   # j7 (h3p): warps 0, 1 convert all 64 q rows of the head (loads first; no DSMEM q push)
H3_EL = int(os.environ.get("OKC_H3_EL", 1))   # j7 (h3p): prologue global loads as volatile asm right after seq (ahead of the KV stream)
H3_QW4 = int(os.environ.get("OKC_H3_QW4", 1))   # j7 (h3p): RoPE table + the 64 q rows by all 4 warps while the page table is in flight
H3_PH8 = int(os.environ.get("OKC_H3_PH8", 1))   # j7: compile the per-head 8-cluster instance (B > H3_PH8MINB; 16.4-17.5 vs sk8 15.9 at verify-32)
H3_PVS = int(os.environ.get("OKC_H3_PVS", 0))   # j7 (h3p): tile 0's FP8 PV issued before tile 1's exps
H3_KV4 = int(os.environ.get("OKC_H3_KV4", 0))   # j7 (h3p): new k / v rows before the KV issue; all 4 warps issue the K / V tile halves
H3_DIAG = int(os.environ.get("OKC_H3_DIAG", 0))   # j7 stamps only: slot 3 = last V landed, slot 12 = first q row loads landed
H3_MINBP = int(os.environ.get("OKC_H3_MINBP", 5))   # j7: CTAs per SM asked of ptxas for h3p_kernel
H3_NOAL = int(os.environ.get("OKC_H3_NOAL", 1))   # j7: do not compile the aliasing instance (B > 16 never goes to h3)
H3_PV8 = int(os.environ.get("OKC_H3_PV8", 1))   # j7: (HH2) FP8 PV: P e4m3 from registers, V byte-transposed by LDSM.T + PRMT + STSM into K-major VT (m64n72k32)
H3_RP = int(os.environ.get("OKC_H3_RP", 1))   # l7 (h3p): partials pushed straight from registers ([t][D] words, owner remaps): no staging barriers
H3_NO1 = int(os.environ.get("OKC_H3_NO1", 0))   # l7 (h3p): no ones rows: PV m64n64, row sums from the f16 P in registers
H3_EXF = int(os.environ.get("OKC_H3_EXF", 0))   # l7 (h3p): first H3_EXF of 16 nn-columns (sb, then sa) per thread take 2^x on the FMA pipe
H3_LS = int(os.environ.get("OKC_H3_LS", 1))   # l7 (h3p<8>): step 1 K / V issued by all 4 warps under step 0 S wgmmas (warps 2, 3 issue only step 0 up front)
H3_BH = int(os.environ.get("OKC_H3_BH", 0))   # l7: B > H3_PH8MINB on h3p<8, 2>: both heads per 256-thread CTA, one 8-cluster per request, 128 B KV rows
H3_FLAGS = [f"-DH3_ALIAS={H3_ALIAS}", f"-DH3_MINB={H3_MINB}", f"-DH3_MINB0={H3_MINB0}", f"-DH3_HH2={H3_HH2}", f"-DH3_TO={H3_TO}", f"-DH3_QL={H3_QL}", f"-DH3_PAD0={H3_PAD0}", f"-DH3_P8={H3_P8}", f"-DH3_FL={H3_FL}", f"-DH3_DP={H3_DP}", f"-DH3_ABL={H3_ABL}", f"-DH3_PIPE={H3_PIPE}", f"-DH3_WS={H3_WS}", f"-DH3_PH={H3_PH}", f"-DH3_QLP={H3_QLP}", f"-DH3_EL={H3_EL}", f"-DH3_QW4={H3_QW4}", f"-DH3_PH8={H3_PH8}", f"-DH3_PVS={H3_PVS}", f"-DH3_KV4={H3_KV4}", f"-DH3_DIAG={H3_DIAG}", f"-DH3_MINBP={H3_MINBP}", f"-DH3_NOAL={H3_NOAL}", f"-DH3_PV8={H3_PV8}", f"-DH3_RP={H3_RP}", f"-DH3_NO1={H3_NO1}", f"-DH3_EXF={H3_EXF}", f"-DH3_LS={H3_LS}", f"-DH3_BH={H3_BH}"]
T2_NC = int(os.environ.get("OKC_T2_NC", 2))     # t2: h3p<8> (B > H3_PH8MINB) as 256 plain CTAs (no cluster attribute; 2 per SM): f16 partials to L2. 1: the last arriver of a (request, head) merges all 64 rows; 2: global barrier (generation counter), every CTA folds its 8 rows
T2_GP = int(os.environ.get("OKC_T2_GP", 1))     # t2 (NC1): every CTA loads the gate rows of the 64-row finalize before the arrival atomic
T2_UQ = int(os.environ.get("OKC_T2_UQ", 4))     # t2 (NC1): unroll of the finalize's 16-source loop
T2_ABL = int(os.environ.get("OKC_T2_ABL", 0))   # t2 (NC1) stamps only: 1 = no finalize (wrong output), 2 = finalize twice (cold vs warm code)
T2_FM = int(os.environ.get("OKC_T2_FM", 1))     # t2 (NC1): approximate reciprocals in the finalize
T2_WARM = int(os.environ.get("OKC_T2_WARM", 0)) # t2 (NC1): non-last CTAs run the finalize loop without stores (I-cache warm-up)
T2_IL = int(os.environ.get("OKC_T2_IL", 1))     # t2 (NC1): finalize with 4 rows interleaved per lane
T2_PF = int(os.environ.get("OKC_T2_PF", 1))     # t2 (NC1): global-only proxy fence, counter reset after the bulk issue
T2_PP = int(os.environ.get("OKC_T2_PP", 0))     # t2 (NC2): > 0 cycles between 4 pipelined counter polls, < 0 nanosleep between polls, 0 sequential
T2_CS = int(os.environ.get("OKC_T2_CS", 32))    # t2 (NC): counter stride in ints (32: one L2 line per (request, head))
T2_CAP = int(os.environ.get("OKC_T2_CAP", 0))   # t2 (NC2): dynamic smem (0: h3p<8>'s 44 KB, 1: 82 KB (<= 2 CTAs per SM), > 1: KB)
T2_EA = int(os.environ.get("OKC_T2_EA", 1))     # t2 (NC2): arrival atomic right after the publish (gate + new-key fold under it)
T2_MB = int(os.environ.get("OKC_T2_MB", 5))     # t2 (NC): h3p<8> launch-bound CTAs per SM (registers)
H3_FLAGS += [f"-DT2_NC={T2_NC}", f"-DT2_GP={T2_GP}", f"-DT2_UQ={T2_UQ}", f"-DT2_ABL={T2_ABL}", f"-DT2_FM={T2_FM}", f"-DT2_WARM={T2_WARM}", f"-DT2_IL={T2_IL}", f"-DT2_PF={T2_PF}", f"-DT2_PP={T2_PP}", f"-DT2_CS={T2_CS}", f"-DT2_CAP={T2_CAP}", f"-DT2_EA={T2_EA}", f"-DT2_MB={T2_MB}"] if T2_NC else []   # t2: leader flags (and module name) unchanged when off
V2_F8 = int(os.environ.get("OKC_V2_F8", 1))   # v2: h3p<8> (T2 NC instance): P as e4m3 codes on the FMA pipe (u9_sch), P = 2^(x - m + V2_C)
V2_PX = int(os.environ.get("OKC_V2_PX", 1))   # v2 (F8): exact packed-f16 max (balanced tree, 2 shuffles), code offsets in f16
V2_C = int(os.environ.get("OKC_V2_C", 6))     # v2 (F8): P scale 2^C
V2_SB = int(os.environ.get("OKC_V2_SB", -46)) # v2 (F8): code bias (1/100 codes)
H3_FLAGS += [f"-DV2_F8={V2_F8}", f"-DV2_PX={V2_PX}", f"-DV2_C={V2_C}", f"-DV2_SB={V2_SB}"] if V2_F8 else []   # v2: c21a flags (and module name) when off
Z2_ST = int(os.environ.get("OKC_Z2_ST", 0))   # z2 stamps (KDEBUG only): 1 = thread 0 waits on the arrival atomic for a stamp
Z2_TG = int(os.environ.get("OKC_Z2_TG", 2))   # z2: h3p<8> sentinel-tagged merge (no MEMBAR / arrival atomic / counter poll); 1 all words polled, 2 (m, l) polled first
Z2_NS = int(os.environ.get("OKC_Z2_NS", 0))   # z2 (TG): nanosleep between polls (0: none)
Z2_MK = int(os.environ.get("OKC_Z2_MK", 1))   # z2: h3p<8> mask fast paths (window-edge octet / count octet only)
Z2_PF = int(os.environ.get("OKC_Z2_PF", 1))   # z2 (TG): L2 prefetch of the polled (m, l) lines at kernel start
Z2_NK = int(os.environ.get("OKC_Z2_NK", 0))   # z2: h3p<8> gate + new-key fold precomputed into smem (1 prologue, 2 step-1 V wait)
Z2_NL = int(os.environ.get("OKC_Z2_NL", 0))   # z2: h3p<8> new-key smem loads before the publish (not behind its stores)
Z2_PS = int(os.environ.get("OKC_Z2_PS", 0))   # z2: h3p<8> partial publish staged through smem, coalesced 16 B stores
Z2_RP = int(os.environ.get("OKC_Z2_RP", 0))   # z2 (TG): re-poison after the output store instead of before the fold
Z2_DB = int(os.environ.get("OKC_Z2_DB", 0))   # z2 (TG): double-buffered workspace + per-group epoch: re-poison at the next launch's front
Z2_KN = {"Z2_ST": Z2_ST, "Z2_TG": Z2_TG, "Z2_NS": Z2_NS, "Z2_MK": Z2_MK, "Z2_PF": Z2_PF, "Z2_NK": Z2_NK, "Z2_NL": Z2_NL, "Z2_PS": Z2_PS, "Z2_DB": Z2_DB, "Z2_RP": Z2_RP}
H3_FLAGS += [f"-D{k_}={v_}" for k_, v_ in Z2_KN.items()] if any(Z2_KN.values()) else []   # z2: m47 flags (and module name) when off
H3_FLAGS += _SG1_F["h"]   # sg1
H3_FLAGS += ["-D" + x for x in _BD1_KV if x.startswith("BD1_HS")]   # bd1: h3p<8> step-1 issue spread (module h name via H3_FLAGS)
HF1 = os.environ.get("OKC_HF1", "HF1_PF=3/HF1_XE=1/HK1_KE=2/HK1_VS=4")   # hf1: h3p<8> front diet macros ('/', '+' or ','): HF1_PF (1 step 0's KV issued right behind the page rows, ahead of the RoPE / q prologue; 2 and warps 0, 1 alone run the prologue; 3 warps 2, 3 also build the new rows, warps 0, 1 the RoPE table and q rows), HF1_XE (the new rows' inputs staged in smem at entry) and hk1's HK1_KE / HK1_VS (step-1 issue split); into H3_FLAGS (module h name); "" = m62 code
H3_FLAGS += ["-D" + x for x in HF1.replace("+", ",").replace("/", ",").split(",") if x]   # hf1
# ==== H3 KNOBS END ====
H3_SRC = r"""
struct H3Cfg {
  static constexpr int TB = 64 * 64;
  static constexpr int TILE16 = 4 * TB;
  static constexpr int Q = 2 * TILE16;
  static constexpr int ONES = Q + 8192;
  static constexpr int MISC = ONES + 2048;
  static constexpr int NTK = MISC, NTV = MISC + 512;
  static constexpr int SN = MISC + 1024;
  static constexpr int BAR = MISC + 1280;
  static constexpr int MLL = MISC + 1536;
  static constexpr int SMEM = MISC + 2048;
  static constexpr int SLOT_BYTES = 16 * 8 * 128 + 16 * 8 * 8;
  static int smem(bool al) { return al ? SMEM : (SMEM + SLOT_BYTES > H3_PAD0 * 1024 ? SMEM + SLOT_BYTES : H3_PAD0 * 1024); }
  static constexpr int SLOT_TX = H3_P8 ? 16 * 8 * 64 + 16 * 8 * 8 : SLOT_BYTES;
  static constexpr int SROW = H3_P8 ? 64 : 128;
};
template <bool AL>
__global__ void __launch_bounds__(128, AL ? H3_MINB : H3_MINB0) h3_kernel(Params p) {
  using C = H3Cfg;
  constexpr int L = 8;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, mt = warp;
  const int rk = (int)cl_rank(), b = (int)vs3_clid();
  constexpr bool QL = H3_QL && !AL && H3_WS;
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const int myh = rk >> 3, myj = rk & 7;
  uint8_t* tiles = smem;
  uint8_t* qs = smem + C::Q;
  uint8_t* ones = smem + C::ONES;
  float2* rtab = (float2*)ones;
  uint8_t* slots = AL ? tiles : smem + C::SMEM;
  float2* mlp = (float2*)(AL ? ones : smem + C::SMEM + 16 * 8 * 128);
  float2* mll = (float2*)(smem + C::MLL);
  uint8_t* ntk = smem + C::NTK;
  uint8_t* ntv = smem + C::NTV;
  float* sn = (float*)(smem + C::SN);
  const uint32_t bar0 = smem_u32(smem + C::BAR), mbr = bar0 + 32, qbr = bar0 + 40;
  CUSCOPE_INIT();
  CUSCOPE_BEGIN(1);
  STAMP(0);
  const int seq = __ldg(p.seq_lens + b);
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  const float ifr = __ldg(p.inv_freq + lane);
  const int hl = lane & 15, rr0 = 2 * warp + (lane >> 4);
  const uint2 gq = __ldg((const uint2*)(p.qkv + (size_t)(b * L + myj) * qkvW + (HQ + 2 * HKV) * 64 + (myh * 8 + rr0) * 64 + 4 * hl));
  const int c8 = tid & 7;
  const int qh8 = tid >> 3;
  const uint4 xq0 = (QL && tid < 64) ? __ldg((const uint4*)(p.qkv + (size_t)(b * L + 0) * qkvW + (tid >> 3) * 64 + 8 * (tid & 7))) : make_uint4(0, 0, 0, 0);
  const uint4 xq = tid < 64 ? __ldg((const uint4*)(p.qkv + (size_t)(b * L + myj) * qkvW + (myh * 8 + qh8) * 64 + 8 * c8)) : make_uint4(0, 0, 0, 0);
  const int nr = tid >> 3, nj = nr >> 1, nkind = nr & 1;
  const uint4 xn = tid < 64 ? __ldg((const uint4*)(p.qkv + (size_t)(b * L + nj) * qkvW + (nkind ? HQ + HKV : HQ) * 64 + myh * 64 + 8 * c8)) : make_uint4(0, 0, 0, 0);
  const int nr2 = (tid + 64) >> 3, nj2 = nr2 >> 1, nkind2 = nr2 & 1;
  const uint4 xn2 = tid < 64 ? __ldg((const uint4*)(p.qkv + (size_t)(b * L + nj2) * qkvW + (nkind2 ? HQ + HKV : HQ) * 64 + myh * 64 + 8 * c8)) : make_uint4(0, 0, 0, 0);
  const int64_t crow = (myj == 7 && tid < 64) ? __ldg(p.cache_loc + b * L + nj) : 0;
  const int64_t crow2 = (myj == 7 && tid < 64) ? __ldg(p.cache_loc + b * L + nj2) : 0;
  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) mb_init(bar0 + 8 * i, H3_WS ? 32 : 64);
    mb_init(mbr, 1);
    mb_init(qbr, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbr), "r"(C::SLOT_TX) : "memory");
    if (!QL) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(qbr), "r"(8192) : "memory");
  }
  cl_arrive_relaxed();
  __syncthreads();
  CUSCOPE_END(1);
  CUSCOPE_BEGIN(2);
  const int n = min(seq, p.window - 1), start = seq - n;
  const int ntok = max(0, min(128, n - rk * 128)), ntile = (ntok + 63) >> 6;
  STAMP(1);
  if (H3_TO && warp >= 2) {
    CUSCOPE_BEGIN(8);
    const int kv = warp - 2, ch = lane & 7, hh = ch >> 2, c4 = ch & 3;
    const uint8_t* src = kv ? p.vc : p.kc;
    int pr[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) pr[i] = lane + 32 * i < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * 128 + lane + 32 * i) : 0;
    #pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      uint8_t* tb = tiles + tt * C::TILE16 + hh * 2 * C::TB + kv * C::TB;
      if (tt < ntile) {
        #pragma unroll
        for (int q = 0; q < 16; ++q) {
          const int r = (lane >> 3) + 4 * (q & 7), row = __shfl_sync(0xffffffff, pr[2 * tt + (q >> 3)], r), rr = (q >> 3) * 32 + r;
          cp16(smem_u32(tb + swz64(rr, c4)), src + (size_t)row * rowB + ch * 16, tt * 64 + rr < ntok);
        }
      }
      cp_mb_arrive(bar0 + 16 * tt + 8 * kv);
    }
    DBGX(if (p.dbg && tid == 64) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 2] = gtime();)
    cl_wait();
    CUSCOPE_END(8);
  } else if (warp >= 2) {
    CUSCOPE_BEGIN(8);
    const int tt = warp - 2, ch = lane & 7, hh = ch >> 2, c4 = ch & 3;
    const int ta = tt * 64 + lane;
    int ra = 0, rb = 0;
    if (ta < ntok) ra = __ldg(p.page_table + (size_t)b * p.pts + start + rk * 128 + ta);
    if (ta + 32 < ntok) rb = __ldg(p.page_table + (size_t)b * p.pts + start + rk * 128 + ta + 32);
    uint8_t* tb = tiles + tt * C::TILE16 + hh * 2 * C::TB;
    if (tt < ntile) {
      #pragma unroll
      for (int q = 0; q < 16; ++q) {
        const int r = (lane >> 3) + 4 * (q & 7), row = __shfl_sync(0xffffffff, q < 8 ? ra : rb, r), rr = (q >> 3) * 32 + r;
        cp16(smem_u32(tb + swz64(rr, c4)), p.kc + (size_t)row * rowB + ch * 16, tt * 64 + rr < ntok);
      }
    }
    cp_mb_arrive(bar0 + 16 * tt);
    if (tt < ntile) {
      #pragma unroll
      for (int q = 0; q < 16; ++q) {
        const int r = (lane >> 3) + 4 * (q & 7), row = __shfl_sync(0xffffffff, q < 8 ? ra : rb, r), rr = (q >> 3) * 32 + r;
        cp16(smem_u32(tb + C::TB + swz64(rr, c4)), p.vc + (size_t)row * rowB + ch * 16, tt * 64 + rr < ntok);
      }
    }
    cp_mb_arrive(bar0 + 16 * tt + 8);
    DBGX(if (p.dbg && tid == 64) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 2] = gtime();)
    cl_wait();
    CUSCOPE_END(8);
  } else {
    CUSCOPE_BEGIN(3);
    #pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
      const int j = warp + 2 * k2;
      const float ang = __fmul_rn((float)(seq + j), ifr);
      const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
      float sn_, cs; __sincosf((float)fma(-kq, 6.283185307179586, ad), &sn_, &cs);
      rtab[j * 32 + lane] = make_float2(cs, sn_);
    }
    asm volatile("bar.sync 1, 64;\n" ::: "memory");
    if constexpr (QL) {
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int R = (tid >> 3) + 8 * k, hq_ = R >> 6, jq = (R >> 3) & 7, qq = R & 7;
        const uint4 xv = k == 0 ? xq0 : __ldg((const uint4*)(p.qkv + (size_t)(b * L + jq) * qkvW + (hq_ * 8 + qq) * 64 + 8 * c8));
        float x[8];
        const __nv_bfloat162* xb = (const __nv_bfloat162*)&xv;
        #pragma unroll
        for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
        float ss = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 cs = rtab[jq * 32 + 4 * c8 + q];
          const float a = x[2 * q] * rs, c = x[2 * q + 1] * rs;
          x[2 * q] = a * cs.x - c * cs.y; x[2 * q + 1] = a * cs.y + c * cs.x;
        }
        *(uint2*)(qs + hq_ * 4096 + swz64(jq * 8 + qq, c8 >> 1) + 8 * (c8 & 1)) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
      }
    } else
    {
      float x[8];
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xq;
      #pragma unroll
      for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
      ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 cs = rtab[myj * 32 + 4 * c8 + q];
        const float a = x[2 * q] * rs, c = x[2 * q + 1] * rs;
        x[2 * q] = a * cs.x - c * cs.y; x[2 * q + 1] = a * cs.y + c * cs.x;
      }
      *(uint2*)(qs + myh * 4096 + swz64(myj * 8 + qh8, c8 >> 1) + 8 * (c8 & 1)) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint4 xv = it ? xn2 : xn;
      const int nj_ = it ? nj2 : nj, nk_ = it ? nkind2 : nkind;
      float x[8];
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xv;
      #pragma unroll
      for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
      ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
      if (nk_ == 0) {
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 cs = rtab[nj_ * 32 + 4 * c8 + q];
          const float a = x[2 * q] * rs, c = x[2 * q + 1] * rs;
          x[2 * q] = a * cs.x - c * cs.y; x[2 * q + 1] = a * cs.y + c * cs.x;
        }
      }
      const float sc = 1.f / (nk_ ? vscale : kscale);
      const uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
      *(uint2*)((nk_ ? ntv : ntk) + swz64(nj_, c8 >> 1) + 8 * (c8 & 1)) = v;
      if (myj == 7) *(uint2*)((nk_ ? p.vc : p.kc) + (size_t)(it ? crow2 : crow) * rowB + myh * 64 + 8 * c8) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync 1, 64;\n" ::: "memory");
    cl_wait();
    #pragma unroll
    for (int k4 = 0; k4 < (QL ? 0 : 8); ++k4) {
      const int it = tid + 64 * k4, dst = it & 15, ch = it >> 4, off = myh * 4096 + swz64(myj * 8 + (ch >> 2), ch & 3);
      const uint4 v = *(const uint4*)(qs + off);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(mapa(smem_u32(qs + off), dst)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(mapa(qbr, dst)) : "memory");
    }
    { const int r = tid >> 2, w = tid & 3; *(uint32_t*)(ones + r * 128 + (r & 7) * 16 + w * 4) = 0x3c003c00u; }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    STAMP(3);
    CUSCOPE_END(3);
  }
  CUSCOPE_BEGIN(4);
  const uint32_t qsb = smem_u32(qs), onesb = smem_u32(ones);
  if (!QL) mb_waitp(qbr, 0);
  STAMP(8);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  {
    float s4[4];
    const uint32_t nkb = smem_u32(ntk), qb = qsb + myh * 4096;
    wg_fence();
    wg_m64n8k32_e4m3_ss(s4, wg_desc64(qb), wg_desc64(nkb), 0);
    wg_m64n8k32_e4m3_ss(s4, wg_desc64(qb + 32), wg_desc64(nkb + 32), 1);
    wg_commit(); wg_wait0();
    if (mt == (myj >> 1)) {
      const int e = myj & 1;
      const float v0 = e ? s4[2] : s4[0], v1 = e ? s4[3] : s4[1];
      sn[g * 8 + 2 * t] = 2 * t <= myj ? v0 * sl2 : -INFINITY;
      sn[g * 8 + 2 * t + 1] = 2 * t + 1 <= myj ? v1 * sl2 : -INFINITY;
    }
  }
  const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
  const uint32_t sl2h = vs3_h2bc(sl2);
  const int tok0 = tid >> 2, c4v = tid & 3;
  auto push = [&](int hh, float m0, float l0, float m1, float l1) {
    const uint8_t* xh = tiles + C::TILE16 + hh * 8192;
    #pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const int it = tid + 128 * k2, R = it >> 2, c = it & 3, owner = hh * 8 + (R >> 3), srow = rk * 8 + (R & 7);
      const uint4 v = *(const uint4*)(xh + R * 64 + ((c ^ ((R >> 1) & 3)) << 4));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(mapa(smem_u32(slots + srow * 64 + c * 16), owner)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(mapa(mbr, owner)) : "memory");
    }
    if (t == 0) {
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int R = mt * 16 + g + 8 * rr, owner = hh * 8 + (R >> 3), srow = rk * 8 + (R & 7);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     :: "r"(mapa(smem_u32(mlp + srow), owner)), "f"(rr ? m1 : m0), "f"(rr ? l1 : l0), "r"(mapa(mbr, owner)) : "memory");
      }
    }
  };
  float mh1 = -1e30f, lh1 = 0.f, mh1b = -1e30f, lh1b = 0.f;
  if constexpr (!AL) {
    float o0[9][4], o1[9][4];
    #pragma unroll
    for (int i = 0; i < 9; ++i) { o0[i][0] = o0[i][1] = o0[i][2] = o0[i][3] = 0.f; o1[i][0] = o1[i][1] = o1[i][2] = o1[i][3] = 0.f; }
    float m00 = -1e30f, m01 = -1e30f, m10 = -1e30f, m11 = -1e30f;
    uint32_t nm00 = 0x7b537b53u, nm01 = 0x7b537b53u, nm10 = 0x7b537b53u, nm11 = 0x7b537b53u;
    auto smx = [&](auto fullc, uint32_t (&sh)[8][2], float (&o)[9][4], float& m0, float& m1, uint32_t& nm0, uint32_t& nm1, int ntk, int pos0) {
      constexpr bool FULL = decltype(fullc)::value;
      if constexpr (!FULL) {
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) {
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int r = nn * 8 + 2 * t, jr = e ? jr1 : jr0;
            const int lim = seq + jr - p.window + 1 - pos0;
            const bool ok0 = r < ntk && r >= lim, ok1 = r + 1 < ntk && r + 1 >= lim;
            sh[nn][e] = (ok0 ? (sh[nn][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][e] & 0xffff0000u) : 0xfc000000u);
          }
        }
      }
      uint32_t x0 = sh[0][0], x1 = sh[0][1];
      #pragma unroll
      for (int nn = 1; nn < 8; ++nn) { x0 = hmax2u(x0, sh[nn][0]); x1 = hmax2u(x1, sh[nn][1]); }
      const uint32_t ym = hmax2u(vs3_hfma2(x0, sl2h, nm0), vs3_hfma2(x1, sl2h, nm1));
      const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
      if (__any_sync(0xffffffff, !(hmf <= 8.f))) {
        float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
        float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        mx0 *= sl2; mx1 *= sl2;
        const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
        const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
        m0 = mn0; m1 = mn1; nm0 = vs3_h2bc(-mn0); nm1 = vs3_h2bc(-mn1);
        #pragma unroll
        for (int i = 0; i < 9; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
      }
      if constexpr ((H3_ABL & 1) != 0) {
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) { sh[nn][0] = vs3_hfma2(sh[nn][0], sl2h, nm0); sh[nn][1] = vs3_hfma2(sh[nn][1], sl2h, nm1); }
      } else {
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) { sh[nn][0] = ex2h2(vs3_hfma2(sh[nn][0], sl2h, nm0)); sh[nn][1] = ex2h2(vs3_hfma2(sh[nn][1], sl2h, nm1)); }
      }
    };
    const int lm_ = lane >> 3, li_ = lane & 7;
    const uint32_t ldo0 = (uint32_t)swz64(16 * (lm_ >> 1) + 8 * (lm_ & 1) + li_, mt), ldo1 = ldo0 + 2048u;
    const uint32_t sto0 = (uint32_t)swz64(16 * mt + 8 * (lm_ & 1) + li_, lm_ >> 1), sto1 = (uint32_t)swz64(16 * mt + 8 * (lm_ & 1) + li_, 2 + (lm_ >> 1));
    auto vld = [&](const uint8_t* sv, uint32_t (&r)[8]) {
      ldsm4t(smem_u32(sv) + ldo0, r[0], r[1], r[2], r[3]);
      ldsm4t(smem_u32(sv) + ldo1, r[4], r[5], r[6], r[7]);
    };
    auto vst = [&](uint8_t* vt, uint8_t* ones8, const uint32_t (&r)[8]) {
      if constexpr ((H3_ABL & 4) == 0) {
        stsm4(smem_u32(vt) + sto0, __byte_perm(r[0], r[1], 0x6420), __byte_perm(r[0], r[1], 0x7531), __byte_perm(r[2], r[3], 0x6420), __byte_perm(r[2], r[3], 0x7531));
        stsm4(smem_u32(vt) + sto1, __byte_perm(r[4], r[5], 0x6420), __byte_perm(r[4], r[5], 0x7531), __byte_perm(r[6], r[7], 0x6420), __byte_perm(r[6], r[7], 0x7531));
      }
      *(uint32_t*)(ones8 + tid * 4) = 0x38383838u;
    };
    auto pv8 = [&](float (&o)[9][4], const uint32_t (&sh)[8][2], uint32_t vtb) {
      uint32_t q8[2][4];
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        q8[kk][0] = pk8(sh[4 * kk][0], sh[4 * kk + 1][0]); q8[kk][1] = pk8(sh[4 * kk][1], sh[4 * kk + 1][1]);
        q8[kk][2] = pk8(sh[4 * kk + 2][0], sh[4 * kk + 3][0]); q8[kk][3] = pk8(sh[4 * kk + 2][1], sh[4 * kk + 3][1]);
      }
      wg_fence();
      if constexpr ((H3_ABL & 2) == 0) {
        wg_m64n72k32_e4m3_rs(o, q8[0], wg_desc64(vtb));
        wg_m64n72k32_e4m3_rs(o, q8[1], wg_desc64(vtb + 32));
      }
      wg_commit();
    };
    auto vtc = [&](uint8_t* sk, const uint4& xa, const uint4& xb) {
      uint8_t* d = sk + tok0 * 128;
      *(uint4*)(d + (((2 * c4v) ^ (tok0 & 7)) << 4)) = vs3_cv(xa.x, xa.y);
      *(uint4*)(d + (((2 * c4v + 1) ^ (tok0 & 7)) << 4)) = vs3_cv(xa.z, xa.w);
      d += 32 * 128;
      *(uint4*)(d + (((2 * c4v) ^ (tok0 & 7)) << 4)) = vs3_cv(xb.x, xb.y);
      *(uint4*)(d + (((2 * c4v + 1) ^ (tok0 & 7)) << 4)) = vs3_cv(xb.z, xb.w);
    };
    auto stage = [&](int hh, float (&o)[9][4]) {
      const float l0 = o[8][0], l1 = o[8][2];
      const float i0 = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1 = l1 > 0.f ? __frcp_rn(l1) : 0.f;
      uint8_t* xh = tiles + C::TILE16 + hh * 8192;
      const int r0 = mt * 16 + g, r1 = r0 + 8;
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        if (nn & 1) continue;
        const int D = nn >> 1;
        *(uint32_t*)(xh + r0 * 64 + ((D ^ ((r0 >> 1) & 3)) << 4) + 4 * t) = pack4(o[nn][0] * i0, o[nn + 1][0] * i0, o[nn][1] * i0, o[nn + 1][1] * i0);
        *(uint32_t*)(xh + r1 * 64 + ((D ^ ((r1 >> 1) & 3)) << 4) + 4 * t) = pack4(o[nn][2] * i1, o[nn + 1][2] * i1, o[nn][3] * i1, o[nn + 1][3] * i1);
      }
    };
    auto tile2 = [&](auto fullc, int tt) {
      uint8_t* sk0 = tiles + tt * C::TILE16;
      uint8_t* sk1 = sk0 + 2 * C::TB;
      const uint32_t skb0 = smem_u32(sk0), skb1 = smem_u32(sk1);
      const int ntk = min(64, ntok - tt * 64), pos0 = start + rk * 128 + tt * 64;
      mb_waitp(bar0 + 16 * tt, 0);
      STAMP(9 + 3 * tt);
      uint32_t sa[8][2], sb[8][2];
      wg_fence();
      vs3_hss(sa, wg_desc64(qsb), wg_desc64(skb0), 0);
      vs3_hss(sa, wg_desc64(qsb + 32), wg_desc64(skb0 + 32), 1);
      wg_commit();
      vs3_hss(sb, wg_desc64(qsb + 4096), wg_desc64(skb1), 0);
      vs3_hss(sb, wg_desc64(qsb + 4096 + 32), wg_desc64(skb1 + 32), 1);
      wg_commit();
      mb_waitp(bar0 + 16 * tt + 8, 0);
      STAMP(10 + 3 * tt);
      uint32_t vr0[8], vr1[8];
      vld(sk0 + C::TB, vr0);
      vld(sk1 + C::TB, vr1);
      wg_wait1();
      __syncthreads();
      vst(sk0, sk0 + C::TB, vr0);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      smx(fullc, sa, o0, m00, m01, nm00, nm01, ntk, pos0);
      wg_wait0();
      __syncthreads();
      pv8(o0, sa, skb0);
      vst(sk1, sk1 + C::TB, vr1);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      smx(fullc, sb, o1, m10, m11, nm10, nm11, ntk, pos0);
      __syncthreads();
      pv8(o1, sb, skb1);
      wg_wait0();
      STAMP(11 + 3 * tt);
    };
    #pragma unroll 1
    for (int tt = 0; tt < ntile; ++tt) {
      const int ntk = min(64, ntok - tt * 64), pos0 = start + rk * 128 + tt * 64;
      if (ntk == 64 && pos0 >= seq + (L - 1) - p.window + 1) tile2(std::true_type{}, tt); else tile2(std::false_type{}, tt);
    }
    stage(0, o0);
    stage(1, o1);
    __syncthreads();
    push(0, m00, o0[8][0], m01, o0[8][2]);
    mh1 = m10; lh1 = o1[8][0]; mh1b = m11; lh1b = o1[8][2];
  } else
  {
  #pragma unroll 1
  for (int hh = 0; hh < 2; ++hh) {
    float o[9][4];
    #pragma unroll
    for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f;
    uint32_t nm0 = 0x7b537b53u, nm1 = 0x7b537b53u;
    const uint32_t qb = qsb + hh * 4096;
    auto tile = [&](auto fullc, int tt) {
      constexpr bool FULL = decltype(fullc)::value;
      uint8_t* sk = tiles + tt * C::TILE16 + hh * 2 * C::TB;
      const uint32_t skb = smem_u32(sk);
      const int ntk = min(64, ntok - tt * 64), pos0 = start + rk * 128 + tt * 64;
      mb_waitp(bar0 + 16 * tt, 0);
      uint32_t sh[8][2];
      wg_fence();
      vs3_hss(sh, wg_desc64(qb), wg_desc64(skb), 0);
      vs3_hss(sh, wg_desc64(qb + 32), wg_desc64(skb + 32), 1);
      wg_commit();
      mb_waitp(bar0 + 16 * tt + 8, 0);
      const uint4 xa = *(const uint4*)(sk + C::TB + swz64(tok0, c4v));
      const uint4 xb = *(const uint4*)(sk + C::TB + swz64(tok0 + 32, c4v));
      wg_wait0();
      __syncthreads();
      {
        uint8_t* d = sk + tok0 * 128;
        *(uint4*)(d + (((2 * c4v) ^ (tok0 & 7)) << 4)) = vs3_cv(xa.x, xa.y);
        *(uint4*)(d + (((2 * c4v + 1) ^ (tok0 & 7)) << 4)) = vs3_cv(xa.z, xa.w);
        d += 32 * 128;
        *(uint4*)(d + (((2 * c4v) ^ (tok0 & 7)) << 4)) = vs3_cv(xb.x, xb.y);
        *(uint4*)(d + (((2 * c4v + 1) ^ (tok0 & 7)) << 4)) = vs3_cv(xb.z, xb.w);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if constexpr (!FULL) {
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) {
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int r = nn * 8 + 2 * t, jr = e ? jr1 : jr0;
            const int lim = seq + jr - p.window + 1 - pos0;
            const bool ok0 = r < ntk && r >= lim, ok1 = r + 1 < ntk && r + 1 >= lim;
            sh[nn][e] = (ok0 ? (sh[nn][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][e] & 0xffff0000u) : 0xfc000000u);
          }
        }
      }
      {
        uint32_t x0 = sh[0][0], x1 = sh[0][1];
        #pragma unroll
        for (int nn = 1; nn < 8; ++nn) { x0 = hmax2u(x0, sh[nn][0]); x1 = hmax2u(x1, sh[nn][1]); }
        const uint32_t ym = hmax2u(vs3_hfma2(x0, sl2h, nm0), vs3_hfma2(x1, sl2h, nm1));
        const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
        if (__any_sync(0xffffffff, !(hmf <= 8.f))) {
          float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
          float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
          mx0 *= sl2; mx1 *= sl2;
          const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
          const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
          m0 = mn0; m1 = mn1; nm0 = vs3_h2bc(-mn0); nm1 = vs3_h2bc(-mn1);
          #pragma unroll
          for (int i = 0; i < 9; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
        }
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) { sh[nn][0] = ex2h2(vs3_hfma2(sh[nn][0], sl2h, nm0)); sh[nn][1] = ex2h2(vs3_hfma2(sh[nn][1], sl2h, nm1)); }
      }
      __syncthreads();
      const uint32_t dlo = ((skb & 0x3FFFF) >> 4) | (((onesb - skb) >> 4) << 16);
      wg_fence();
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t pa[4] = {sh[2 * kk][0], sh[2 * kk][1], sh[2 * kk + 1][0], sh[2 * kk + 1][1]};
        vs3_n72(o, pa, vs3_dmk(dlo + kk * 128u - kk * (128u << 16)));
      }
      wg_commit(); wg_wait0();
    };
    #pragma unroll 1
    for (int tt = 0; tt < ntile; ++tt) {
      const int ntk = min(64, ntok - tt * 64), pos0 = start + rk * 128 + tt * 64;
      if (ntk == 64 && pos0 >= seq + (L - 1) - p.window + 1) tile(std::true_type{}, tt); else tile(std::false_type{}, tt);
    }
    const float l0 = o[8][0], l1 = o[8][2];
    const float i0 = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1 = l1 > 0.f ? __frcp_rn(l1) : 0.f;
    {
      uint8_t* xh = tiles + C::TILE16 + hh * 8192;
      const int r0 = mt * 16 + g, r1 = r0 + 8;
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        *(uint16_t*)(xh + r0 * 64 + (((nn >> 1) ^ ((r0 >> 1) & 3)) << 4) + 8 * (nn & 1) + 2 * t) = pack2(o[nn][0] * i0, o[nn][1] * i0);
        *(uint16_t*)(xh + r1 * 64 + (((nn >> 1) ^ ((r1 >> 1) & 3)) << 4) + 8 * (nn & 1) + 2 * t) = pack2(o[nn][2] * i1, o[nn][3] * i1);
      }
    }
    if (hh == 0) {
      if (AL) { if (t == 0) { mll[mt * 16 + g] = make_float2(m0, l0); mll[mt * 16 + g + 8] = make_float2(m1, l1); } }
      else { __syncthreads(); push(0, m0, l0, m1, l1); }
    } else { mh1 = m0; lh1 = l0; mh1b = m1; lh1b = l1; }
  }
  }
  STAMP(4);
  CUSCOPE_END(4);
  CUSCOPE_BEGIN(5);
  if (AL) cl_arrive();
  __syncthreads();
  if (AL) {
    cl_wait();
    { const float2 a = mll[mt * 16 + g], c = mll[mt * 16 + g + 8]; push(0, a.x, a.y, c.x, c.y); }
  }
  if constexpr (!(!AL && H3_HH2 && H3_DP)) push(1, mh1, lh1, mh1b, lh1b);
  STAMP(5);
  CUSCOPE_END(5);
  CUSCOPE_BEGIN(6);
  float sg[4];
  {
    const float2 g0 = __bfloat1622float2(*(const __nv_bfloat162*)&gq.x), g1 = __bfloat1622float2(*(const __nv_bfloat162*)&gq.y);
    sg[0] = __frcp_rn(1.f + __expf(-g0.x)); sg[1] = __frcp_rn(1.f + __expf(-g0.y)); sg[2] = __frcp_rn(1.f + __expf(-g1.x)); sg[3] = __frcp_rn(1.f + __expf(-g1.y));
  }
  float Mn, Ln = 0.f, nv0 = 0.f, nv1 = 0.f, nv2 = 0.f, nv3 = 0.f;
  {
    float sv[8];
    const float4 s0 = *(const float4*)(sn + rr0 * 8), s1 = *(const float4*)(sn + rr0 * 8 + 4);
    sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w; sv[4] = s1.x; sv[5] = s1.y; sv[6] = s1.z; sv[7] = s1.w;
    Mn = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3])), fmaxf(fmaxf(sv[4], sv[5]), fmaxf(sv[6], sv[7])));
    #pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const float pj = ex2(sv[jj] - Mn);
      Ln += pj;
      const uint32_t vv = *(const uint32_t*)(ntv + swz64(jj, hl >> 2) + 4 * (hl & 3));
      const uint32_t v01 = up_lo(vv), v23 = up_hi(vv);
      const float2 f0 = __half22float2(*(const __half2*)&v01), f1 = __half22float2(*(const __half2*)&v23);
      nv0 = fmaf(pj, f0.x, nv0); nv1 = fmaf(pj, f0.y, nv1); nv2 = fmaf(pj, f1.x, nv2); nv3 = fmaf(pj, f1.y, nv3);
    }
  }
  mb_waits(mbr, 0);
  STAMP(6);
  CUSCOPE_END(6);
  CUSCOPE_BEGIN(7);
  {
    float mq[16], wv[16];
    #pragma unroll
    for (int q = 0; q < 16; ++q) { const float2 v = mlp[q * 8 + rr0]; mq[q] = v.x; wv[q] = v.y; }
    float M = Mn;
    #pragma unroll
    for (int q = 0; q < 16; ++q) M = fmaxf(M, mq[q]);
    const float wn = ex2(Mn - M);
    float Ls = Ln * wn;
    #pragma unroll
    for (int q = 0; q < 16; ++q) { wv[q] = ex2(mq[q] - M) * wv[q]; Ls += wv[q]; }
    const float rinv = __frcp_rn(Ls);
    uint32_t acc0 = 0u, acc1 = 0u;
    #pragma unroll
    for (int q = 0; q < 16; ++q) {
      const uint32_t h8 = *(const uint32_t*)(slots + (q * 8 + rr0) * C::SROW + hl * 4);
      const uint32_t wh = vs3_h2bc(wv[q] * rinv);
      acc0 = vs3_hfma2(up_lo(h8), wh, acc0); acc1 = vs3_hfma2(up_hi(h8), wh, acc1);
    }
    const float2 A0 = __half22float2(*(const __half2*)&acc0), A1 = __half22float2(*(const __half2*)&acc1);
    const float cn = wn * rinv;
    float a0 = (A0.x + nv0 * cn) * vscale, a1 = (A0.y + nv1 * cn) * vscale, a2 = (A1.x + nv2 * cn) * vscale, a3 = (A1.y + nv3 * cn) * vscale;
    float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    #pragma unroll
    for (int o2 = 8; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(a0 * rs * sg[0], a1 * rs * sg[1]);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(a2 * rs * sg[2], a3 * rs * sg[3]);
    *(uint2*)(p.out + (size_t)(b * L + myj) * HQ * 64 + (myh * 8 + rr0) * 64 + 4 * hl) = make_uint2(*(const uint32_t*)&o0, *(const uint32_t*)&o1);
  }
  STAMP(7);
  DBGX(if (p.dbg && tid == 0) { unsigned s_; asm volatile("mov.u32 %0, %%smid;" : "=r"(s_)); p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 15] = s_ + 1; })
  CUSCOPE_END(7);
  CUSCOPE_FINISH();
}

DEV uint4 h3_ldv4(const void* a) { uint4 r; asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(a)); return r; }
DEV uint32_t h3_ldu32(const void* a) { uint32_t r; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(a)); return r; }
DEV int64_t h3_ld64(const void* a) { int64_t r; asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(r) : "l"(a)); return r; }
DEV int h3_lds32(const void* a) { int r; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(a)); return r; }
#define H3_LDV4(a) h3_ldv4(a)
#define H3_LDU32(a) h3_ldu32(a)
#define H3_LD64(a) h3_ld64(a)
#define H3_LDS32(a) h3_lds32(a)
DEV float h3_ldf(const void* a) { float r; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(a)); return r; }
#define H3_LDF(a) h3_ldf(a)
// hk1: rows 8 q + lane / 4 (q in [Q0, Q0 + NQ)) of tile TT's K (OFF 0) or V (OFF C::TB) half rows from SRC, page rows from
// ra / rb[NS - 1] (this warp's step-1 tile 2 + (warp & 1)); zero-filled past ntok, as the step-0 issue
#define HK1_ISS(TT, SRC, OFF, Q0, NQ) do { const int c4_ = lane & 3, r8_ = lane >> 2; \
    uint8_t* const tb_ = tiles + (TT) * C::TILE + (OFF); const uint8_t* const sr_ = (SRC) + myh * 64 + c4_ * 16; \
    _Pragma("unroll") for (int qq_ = 0; qq_ < (NQ); ++qq_) { \
      const int q_ = (Q0) + qq_, rr_ = 8 * q_ + r8_, row_ = __shfl_sync(0xffffffff, q_ < 4 ? ra[NS - 1] : rb[NS - 1], rr_ & 31); \
      cp16(smem_u32(tb_ + swz64(rr_, c4_)), sr_ + (size_t)row_ * rowB, (TT) * 64 + rr_ < ntok); } } while (0)
// hf1 stamps (KDEBUG only): dbg[32768 + unit * 16 + I] written by thread T
#define HF1X(I, T) DBGX(if (p.dbg && tid == (T)) p.dbg[32768 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + (I)] = gtime();)
DEV float t2_rcp(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
static_assert(V2_C + 2 <= 8, "v2: e4m3 code headroom (exact max: P <= 2^(C + 0.1))");
#define V2X(i) DBGX(if (p.dbg && tid == 0) p.dbg[65536 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + (i)] = gtime();)
#ifdef OKC_KDEBUG
DEV long long z2_gtd(uint32_t v) {   // z2 stamps: a globaltimer read that cannot issue before v is available
  long long t;
  asm volatile("{\n.reg .pred zp;\nsetp.eq.u32 zp, %1, 0x7f123457;\n@zp trap;\nmov.u64 %0, %%globaltimer;\n}\n" : "=l"(t) : "r"(v) : "memory");
  return t;
}
#endif
#define Z2_WSOFF
#define Z2_SNA *(const float4*)(sn + er * 8)
#define Z2_SNB *(const float4*)(sn + er * 8 + 4)
#define Z2_NVV(jj, np_) (DPL == 4 ? *(const uint32_t*)np_ : (uint32_t)*(const uint16_t*)np_)
DEV void z2_st8(void* a, uint32_t x, uint32_t y) { asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1, %2};\n" :: "l"(a), "r"(x), "r"(y) : "memory"); }
DEV uint2 z2_ld8(const void* a) { uint2 v; asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory"); return v; }
#define Z2X(i) DBGX(if (p.dbg && tid == 0) p.dbg[65536 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + (i)] = gtime();)
#define Z2XD(i, v) DBGX(if (p.dbg && tid == 0) p.dbg[65536 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + (i)] = z2_gtd((uint32_t)(v));)
#define Z2XV(i, v) DBGX(if (p.dbg && tid == 0) p.dbg[65536 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + (i)] = (long long)(v);)
DEV uint32_t h3_hadd2(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t h3_hsub2(uint32_t a, uint32_t b) { uint32_t r; asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t h3_hmul2(uint32_t a, uint32_t b) { uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t h3_ex2p(uint32_t x) {
  const uint32_t xc = hmax2u(x, 0xcb80cb80u);
  const uint32_t t = h3_hadd2(xc, 0x66006600u);
  const uint32_t f = h3_hsub2(xc, h3_hsub2(t, 0x66006600u));
  const uint32_t q = vs3_hfma2(vs3_hfma2(f, 0x33a133a1u, 0x39a139a1u), f, 0x3c003c00u);
  return h3_hmul2(q, (t - 0x65f165f1u) << 10);
}
template <int CL> struct H3PCfgT {
  static constexpr int NS = 16 / CL, TPC = 128 * NS, RPR = 64 / CL;
  static constexpr int TB = 64 * 64;
  static constexpr int TILE = 2 * TB;
  static constexpr int VT1 = 4608;
  static constexpr int Q = NS * 2 * TILE;
  static constexpr int RT = Q + 4096;
  static constexpr int NTK = RT + 2048, NTV = NTK + 512;
  static constexpr int SN = NTV + 512;
  static constexpr int BAR = SN + 256;
  static constexpr int SLOT = BAR + 128;
  static constexpr int MLP = SLOT + 4096;
  static constexpr int SMEM = MLP + 512;
  static constexpr int SLOT_TX = 4096 + 512;
  static constexpr int SMEM_AL = (SMEM + 1023) & ~1023;
  static constexpr int NCP = 64 * 128 + 512, NCH = 4 * NCP, NCM = SMEM_AL, SMEM_NC = NCM + NCH;
  static constexpr int SMEM_NCX = SMEM_NC + 64 * 17 * 4;
  static constexpr int SMEM_T2 = (T2_NC == 2 && !T2_CAP) ? SMEM : (T2_NC == 2 && T2_CAP > 1) ? T2_CAP * 1024 : SMEM_NCX;
};
#define BD1_HS 0   // bd1: h3p<8> step-1 issue spread (LS): 0 K + V under step 0's S; 1 K there, V after V^T(0)'s fence; 2 K there, V under PV(0)
template <int CL, int NH = 1>
__global__ void __launch_bounds__(128 * NH, NH == 2 ? 2 : ((T2_NC && CL == 8) ? T2_MB : H3_MINBP)) h3p_kernel(Params p) {
  using C = H3PCfgT<CL>;
  constexpr int NS = C::NS, RPR = C::RPR, TPC = C::TPC, RW = RPR / 4, LPR = 32 / RW, DPL = 64 / LPR;
  constexpr int L = 8;
  extern __shared__ __align__(1024) uint8_t smem_[];
  const int wg = NH == 2 ? (int)(threadIdx.x >> 7) : 0;
  uint8_t* smem = smem_ + wg * C::SMEM_AL;
  const int tid = threadIdx.x & 127, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, mt = warp;
  constexpr bool NC = T2_NC && CL == 8 && NH == 1;
  constexpr bool NC1 = NC && T2_NC == 1, NC2 = NC && T2_NC == 2;
  constexpr bool HKE = HK1_KE && H3_LS && NS == 2 && !H3_KV4 && NH == 1;   // hk1: the step-1 issue split (h3p<8> only)
  constexpr bool HPF = HF1_PF && NC2 && H3_LS && NS == 2 && !H3_KV4 && H3_QW4 && H3_QLP;   // hf1: producer-first front (h3p<8> only)
  constexpr bool HP2 = HPF && HF1_PF == 2;   // hf1 PF 2: warps 0, 1 run the whole prologue
  constexpr bool HP3 = HPF && HF1_PF == 3;   // hf1 PF 3: warps 2, 3 page rows + KV issue + new rows; warps 0, 1 RoPE table + all 64 q rows
  constexpr bool HQ8 = HP2 || HP3;   // hf1: warps 0, 1 hold all 64 q rows (QLP layout)
  constexpr bool HXE = HF1_XE && NC2 && H3_LS && NS == 2 && !H3_KV4;   // hf1 XE: the new rows' inputs staged in smem at entry (h3p<8> only)
  constexpr bool V2F = NC2;   // v2: e4m3-code exps only in h3p<8> under T2_NC 2 (B 9..16); h3p<16> keeps the MUFU path
  const int rk = NC ? (int)(blockIdx.x & (CL - 1)) : (int)cl_rank(), clid = NC ? (int)(blockIdx.x / CL) : (int)vs3_clid();
  const int b = NH == 2 ? clid : clid >> 1, myh = NH == 2 ? wg : clid & 1;
#define H3SYNC() do { if (NH == 2) asm volatile("bar.sync %0, 128;\n" :: "r"(2 + 2 * wg) : "memory"); else __syncthreads(); } while (0)
#define H3SYNC64() do { asm volatile("bar.sync %0, 64;\n" :: "r"(1 + 2 * wg) : "memory"); } while (0)
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const int R0 = rk * RPR, myj = R0 >> 3, myq = R0 & 7;
  const int er = RW == 1 ? warp : 2 * warp + (lane >> 4), dl = lane & (LPR - 1), d0 = DPL * dl;
  uint8_t* tiles = smem;
  uint8_t* qs = smem + C::Q;
  float2* rtab = (float2*)(smem + C::RT);
  uint8_t* ntk = smem + C::NTK;
  uint8_t* ntv = smem + C::NTV;
  float* sn = (float*)(smem + C::SN);
  uint8_t* slots = smem + C::SLOT;
  float2* mlp = (float2*)(smem + C::MLP);
  const uint32_t bar0 = smem_u32(smem + C::BAR), mbr = bar0 + 32 * NS, qbr = mbr + 8;
  STAMP(0);
  const int seq = H3_LDS32(p.seq_lens + b);
  if constexpr (NC2) {
    if (Z2_TG && (Z2_PF & 1) && tid < CL)   // z2 PF 1: the (m, l) lines this CTA polls, L2-resident before the first poll
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"((const uint8_t*)p.ws + (size_t)clid * (CL * C::NCP) + tid * C::NCP + 8192 + R0 * 8) : "memory");
    if (Z2_TG && (Z2_PF & 2) && tid >= 64)   // z2 PF 2: and its 64 data lines (source (tid >> 3) & 7, row R0 + (tid & 7))
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"((const uint8_t*)p.ws + (size_t)clid * (CL * C::NCP) + ((tid >> 3) & 7) * C::NCP + (R0 + (tid & 7)) * 128) : "memory");
  }
  const float kscale = H3_LDF(p.k_scale), vscale = H3_LDF(p.v_scale);
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  const float ifr = H3_LDF(p.inv_freq + lane);
  const __nv_bfloat16* gqp = p.qkv + (size_t)(b * L + myj) * qkvW + (HQ + 2 * HKV) * 64 + (myh * 8 + myq + er) * 64 + d0;
  const uint32_t gq = H3_LDU32(gqp), gq1 = DPL == 4 ? H3_LDU32(gqp + 2) : 0u;
  const int c8 = tid & 7, qr = tid >> 3;
  uint4 xqa[HQ8 ? 8 : 4];
  if constexpr (HQ8) {   // hf1 PF 2 / 3: warps 0, 1 load all 64 q rows (row 8 k + qr; QLP's layout), warps 2, 3 none
    #pragma unroll
    for (int k = 0; k < 8; ++k) xqa[k] = tid < 64 ? H3_LDV4((p.qkv + (size_t)(b * L + k) * qkvW + (myh * 8 + qr) * 64 + 8 * c8)) : make_uint4(0, 0, 0, 0);
  } else {
  #pragma unroll
  for (int k = 0; k < 4; ++k) xqa[k] = H3_LDV4((p.qkv + (size_t)(b * L + ((qr + 16 * k) >> 3)) * qkvW + (myh * 8 + ((qr + 16 * k) & 7)) * 64 + 8 * c8));
  }
  const uint4 xq = make_uint4(0, 0, 0, 0);
  const int tn = HP3 ? (tid ^ 64) : tid;   // hf1 PF 3: the new rows belong to warps 2, 3 (thread tid - 64 takes thread tid's rows)
  const int nr = tn >> 3, nj = nr >> 1, nkind = nr & 1;
  const uint4 xn = tn < 64 ? H3_LDV4((p.qkv + (size_t)(b * L + nj) * qkvW + (nkind ? HQ + HKV : HQ) * 64 + myh * 64 + 8 * c8)) : make_uint4(0, 0, 0, 0);
  const int nr2 = (tn + 64) >> 3, nj2 = nr2 >> 1, nkind2 = nr2 & 1;
  const uint4 xn2 = tn < 64 ? H3_LDV4((p.qkv + (size_t)(b * L + nj2) * qkvW + (nkind2 ? HQ + HKV : HQ) * 64 + myh * 64 + 8 * c8)) : make_uint4(0, 0, 0, 0);
  const bool wr = rk == CL - 1 && tn < 64;
  const int64_t crow = wr ? H3_LD64(p.cache_loc + b * L + nj) : 0;
  const int64_t crow2 = wr ? H3_LD64(p.cache_loc + b * L + nj2) : 0;
  if constexpr (HXE) {   // hf1 XE: stored before the first CTA barrier, so both loads issue at entry; read back by the same thread
    if (tn < 64) { uint4* const xs_ = (uint4*)(tiles + 3 * C::TILE + C::TB); xs_[tn] = xn; xs_[64 + tn] = xn2; }
  }
  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < 4 * NS; ++i) mb_init(bar0 + 8 * i, (HKE && HK1_VS == 4 && (i == 5 || i == 7)) ? 64 : 32);
    mb_init(mbr, 1);
    mb_init(qbr, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (!NC) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbr), "r"(C::SLOT_TX) : "memory");
    if (!H3_QLP) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(qbr), "r"(4096) : "memory");
  }
  if (!NC) cl_arrive_relaxed();
  DBGX(if (seq != -7) HF1X(0, 0))
  __syncthreads();
  const int n = min(seq, p.window - 1), start = seq - n;
  const int ntok = max(0, min(TPC, n - rk * TPC));
  STAMP(1);
  int ra[NS], rb[NS];
  constexpr bool LS = H3_LS && NS == 2 && !H3_KV4;
  if (LS) {
    if (warp >= 2) {
      const int ta = (warp - 2) * 64 + lane;
      ra[0] = ta < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta) : 0;
      rb[0] = ta + 32 < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta + 32) : 0;
    }
    const int ta = (2 + (HKE ? (warp & 1) : (warp >> 1))) * 64 + lane;   // hk1: warp w takes step-1 tile 2 + (w & 1)
    ra[NS - 1] = ta < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta) : 0;
    rb[NS - 1] = ta + 32 < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta + 32) : 0;
  } else if (NH == 2) {
    if (warp >= 2) {
      #pragma unroll
      for (int s_ = 0; s_ < NS; ++s_) {
        const int ta = (2 * s_ + wg) * 64 + lane;
        ra[s_] = ta < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta) : 0;
        rb[s_] = ta + 32 < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta + 32) : 0;
      }
    }
  } else if (H3_KV4 || warp >= 2) {
    #pragma unroll
    for (int s_ = 0; s_ < NS; ++s_) {
      const int ta = (H3_KV4 ? (warp + 4 * s_) >> 1 : 2 * s_ + warp - 2) * 64 + lane;
      ra[s_] = ta < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta) : 0;
      rb[s_] = ta + 32 < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta + 32) : 0;
    }
  }
  if constexpr (HPF) {
    if (warp >= 2) {   // hf1 PF: the producer block first (as m62's warp >= 2 branch below, which PF compiles out)
      HF1X(1, 64)
      const int c4 = lane & 3, r8 = lane >> 2;
      const uint8_t* kc = p.kc + myh * 64 + c4 * 16;
      const uint8_t* vc = p.vc + myh * 64 + c4 * 16;
      DBGX(if (ra[0] != 0x7fffffff) HF1X(2, 64))
      const int tt = warp - 2;
      uint8_t* tb = tiles + tt * C::TILE;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int rr = 8 * q + r8, row = __shfl_sync(0xffffffff, q < 4 ? ra[0] : rb[0], rr & 31);
        cp16(smem_u32(tb + swz64(rr, c4)), kc + (size_t)row * rowB, tt * 64 + rr < ntok);
      }
      cp_mb_arrive(bar0 + 16 * tt);
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int rr = 8 * q + r8, row = __shfl_sync(0xffffffff, q < 4 ? ra[0] : rb[0], rr & 31);
        cp16(smem_u32(tb + C::TB + swz64(rr, c4)), vc + (size_t)row * rowB, tt * 64 + rr < ntok);
      }
      cp_mb_arrive(bar0 + 16 * tt + 8);
      if (HKE && HK1_KE == 1) { const int tt = 2 + (warp & 1); HK1_ISS(tt, p.kc, 0, 0, 8); cp_mb_arrive(bar0 + 16 * tt); }   // hk1 KE 1
      DBGX(if (p.dbg && tid == 64) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 2] = gtime();)
      HF1X(3, 96)
      if constexpr (HP3) {   // hf1 PF 3: the new k / v rows (m62's code below, run by warps 2, 3 once warps 0, 1 have the RoPE table)
        asm volatile("bar.sync 5, 128;\n" ::: "memory");
        HF1X(7, 64)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
          const uint4 xv = HXE ? ((const uint4*)(tiles + 3 * C::TILE + C::TB))[64 * it + tn] : (it ? xn2 : xn);
          const int nj_ = it ? nj2 : nj, nk_ = it ? nkind2 : nkind;
          float x[8];
          const __nv_bfloat162* xb = (const __nv_bfloat162*)&xv;
          #pragma unroll
          for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
          float ss = 0.f;
          #pragma unroll
          for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
          ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
          if (nk_ == 0) {
            const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float2 cs = rtab[nj_ * 32 + 4 * c8 + q];
              const float a = x[2 * q] * rs, c = x[2 * q + 1] * rs;
              x[2 * q] = a * cs.x - c * cs.y; x[2 * q + 1] = a * cs.y + c * cs.x;
            }
          }
          const float sc = 1.f / (nk_ ? vscale : kscale);
          const uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
          *(uint2*)((nk_ ? ntv : ntk) + swz64(nj_, c8 >> 1) + 8 * (c8 & 1)) = v;
          if (wr) *(uint2*)((nk_ ? p.vc : p.kc) + (size_t)(it ? crow2 : crow) * rowB + myh * 64 + 8 * c8) = v;
        }
        HF1X(6, 64)
      }
    }
  }
  if constexpr (!HQ8) {   // hf1 PF 2 / 3: warps 0, 1 build the table and the q rows in their branch below
  #pragma unroll
  for (int k2 = 0; k2 < 2; ++k2) {
    const int j = warp + 4 * k2;
    const float ang = __fmul_rn((float)(seq + j), ifr);
    const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
    float sn_, cs; __sincosf((float)fma(-kq, 6.283185307179586, ad), &sn_, &cs);
    rtab[j * 32 + lane] = make_float2(cs, sn_);
  }
  H3SYNC();
  HF1X(4, 0)
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int R = qr + 16 * k, jq = R >> 3;
    float x[8];
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xqa[k];
    #pragma unroll
    for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
    ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 cs = rtab[jq * 32 + 4 * c8 + q];
      const float a = x[2 * q] * rs, c = x[2 * q + 1] * rs;
      x[2 * q] = a * cs.x - c * cs.y; x[2 * q + 1] = a * cs.y + c * cs.x;
    }
    *(uint2*)(qs + swz64(R, c8 >> 1) + 8 * (c8 & 1)) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
  }
  HF1X(5, 0)
  }
  DBGX(if (p.dbg && tid == 0) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 12] = gtime();)
  if (NH == 2 && warp >= 2) {
    const int c8 = lane & 7, r4 = lane >> 3, hh = c8 >> 2, kv = warp - 2;
    const uint8_t* src = (kv ? p.vc : p.kc) + c8 * 16;
    uint8_t* hb = smem_ + hh * C::SMEM_AL + kv * C::TB;
    const uint32_t ba0 = smem_u32(smem_ + C::BAR) + 8 * kv, ba1 = ba0 + C::SMEM_AL;
    #pragma unroll
    for (int s_ = 0; s_ < NS; ++s_) {
      const int tt = 2 * s_ + wg;
      uint8_t* tb = hb + tt * C::TILE;
      #pragma unroll
      for (int q = 0; q < 16; ++q) {
        const int rr = 4 * q + r4, row = __shfl_sync(0xffffffff, q < 8 ? ra[s_] : rb[s_], rr & 31);
        cp16(smem_u32(tb + swz64(rr, c8 & 3)), src + (size_t)row * rowB, tt * 64 + rr < ntok);
      }
      cp_mb_arrive(ba0 + 16 * tt);
      cp_mb_arrive(ba1 + 16 * tt);
    }
    if (!NC) cl_wait();
  } else if (warp >= 2) {
    if constexpr (!HPF) {   // hf1 PF: issued above, right behind the page rows
    HF1X(1, 64)
    const int c4 = lane & 3, r8 = lane >> 2;
    const uint8_t* kc = p.kc + myh * 64 + c4 * 16;
    const uint8_t* vc = p.vc + myh * 64 + c4 * 16;
    DBGX(if (ra[0] != 0x7fffffff) HF1X(2, 64))
    #pragma unroll
    for (int s_ = 0; s_ < (LS ? 1 : NS); ++s_) {
      const int tt = 2 * s_ + warp - 2;
      uint8_t* tb = tiles + tt * C::TILE;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int rr = 8 * q + r8, row = __shfl_sync(0xffffffff, q < 4 ? ra[s_] : rb[s_], rr & 31);
        cp16(smem_u32(tb + swz64(rr, c4)), kc + (size_t)row * rowB, tt * 64 + rr < ntok);
      }
      cp_mb_arrive(bar0 + 16 * tt);
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int rr = 8 * q + r8, row = __shfl_sync(0xffffffff, q < 4 ? ra[s_] : rb[s_], rr & 31);
        cp16(smem_u32(tb + C::TB + swz64(rr, c4)), vc + (size_t)row * rowB, tt * 64 + rr < ntok);
      }
      cp_mb_arrive(bar0 + 16 * tt + 8);
    }
    if (HKE && HK1_KE == 1) { const int tt = 2 + (warp & 1); HK1_ISS(tt, p.kc, 0, 0, 8); cp_mb_arrive(bar0 + 16 * tt); }   // hk1 KE 1
    DBGX(if (p.dbg && tid == 64) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 2] = gtime();)
    HF1X(3, 96)
    }
    if (!NC) cl_wait();
  } else {
    #pragma unroll
    for (int k2 = 0; k2 < ((H3_QW4 && !HQ8) ? 0 : 4); ++k2) {   // hf1 PF 2 / 3: warps 0, 1 build the whole table
      const int j = warp + 2 * k2;
      const float ang = __fmul_rn((float)(seq + j), ifr);
      const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
      float sn_, cs; __sincosf((float)fma(-kq, 6.283185307179586, ad), &sn_, &cs);
      rtab[j * 32 + lane] = make_float2(cs, sn_);
    }
    if (!H3_QW4 || HQ8) H3SYNC64();
    if constexpr (HP3) asm volatile("bar.arrive 5, 128;\n" ::: "memory");   // hf1 PF 3: the table is ready for warps 2, 3 (no wait here)
    if constexpr (!H3_QW4 || HQ8) {   // hf1 PF 2 / 3: the QLP q rows (all 64 by warps 0, 1)
    HF1X(4, 0)
    DBGX(if (p.dbg && tid == 0) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 12] = gtime();)
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x[8];
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xqa[k];
      #pragma unroll
      for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
      ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 cs = rtab[k * 32 + 4 * c8 + q];
        const float a = x[2 * q] * rs, c = x[2 * q + 1] * rs;
        x[2 * q] = a * cs.x - c * cs.y; x[2 * q + 1] = a * cs.y + c * cs.x;
      }
      *(uint2*)(qs + swz64(k * 8 + qr, c8 >> 1) + 8 * (c8 & 1)) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
    }
    HF1X(5, 0)
    }
    if (!H3_QLP && tid < 32) {
      float x[8];
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xq;
      #pragma unroll
      for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
      ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 cs = rtab[myj * 32 + 4 * c8 + q];
        const float a = x[2 * q] * rs, c = x[2 * q + 1] * rs;
        x[2 * q] = a * cs.x - c * cs.y; x[2 * q + 1] = a * cs.y + c * cs.x;
      }
      *(uint2*)(qs + swz64(myj * 8 + myq + qr, c8 >> 1) + 8 * (c8 & 1)) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
    }
    if (HKE && HK1_KE == 3) { const int tt = 2 + (warp & 1); HK1_ISS(tt, p.kc, 0, 0, 8); cp_mb_arrive(bar0 + 16 * tt); }   // hk1 KE 3
    if constexpr (!HP3) {   // hf1 PF 3: warps 2, 3 build the new rows
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint4 xv = HXE ? ((const uint4*)(tiles + 3 * C::TILE + C::TB))[64 * it + tn] : (it ? xn2 : xn);
      const int nj_ = it ? nj2 : nj, nk_ = it ? nkind2 : nkind;
      float x[8];
      const __nv_bfloat162* xb = (const __nv_bfloat162*)&xv;
      #pragma unroll
      for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
      ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
      if (nk_ == 0) {
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 cs = rtab[nj_ * 32 + 4 * c8 + q];
          const float a = x[2 * q] * rs, c = x[2 * q + 1] * rs;
          x[2 * q] = a * cs.x - c * cs.y; x[2 * q + 1] = a * cs.y + c * cs.x;
        }
      }
      const float sc = 1.f / (nk_ ? vscale : kscale);
      const uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
      *(uint2*)((nk_ ? ntv : ntk) + swz64(nj_, c8 >> 1) + 8 * (c8 & 1)) = v;
      if (wr) *(uint2*)((nk_ ? p.vc : p.kc) + (size_t)(it ? crow2 : crow) * rowB + myh * 64 + 8 * c8) = v;
    }
    HF1X(6, 0)
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    H3SYNC64();
    if (HKE && HK1_KE == 2) { const int tt = 2 + (warp & 1); HK1_ISS(tt, p.kc, 0, 0, 8); cp_mb_arrive(bar0 + 16 * tt); }   // hk1 KE 2
    DBGX(if (p.dbg && tid == 0) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 13] = gtime();)
    if (!NC) cl_wait();
    DBGX(if (p.dbg && tid == 0) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 14] = gtime();)
    #pragma unroll
    for (int k4 = 0; k4 < (H3_QLP ? 0 : 4); ++k4) {
      const int it = tid + 64 * k4, dst = it % CL, ch = it / CL, off = swz64(myj * 8 + myq + (ch >> 2), ch & 3);
      const uint4 v = *(const uint4*)(qs + off);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(mapa(smem_u32(qs + off), dst)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(mapa(qbr, dst)) : "memory");
    }
    if (!H3_DIAG) STAMP(3);
  }
  const uint32_t qsb = smem_u32(qs);
  if (!H3_QLP) mb_waitp(qbr, 0);
  STAMP(8);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  H3SYNC();
  {
    float s4[4];
    const uint32_t nkb = smem_u32(ntk);
    wg_fence();
    wg_m64n8k32_e4m3_ss(s4, wg_desc64(qsb), wg_desc64(nkb), 0);
    wg_m64n8k32_e4m3_ss(s4, wg_desc64(qsb + 32), wg_desc64(nkb + 32), 1);
    wg_commit(); wg_wait0();
    if (NC1) {
      float* sn64 = (float*)rtab;
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int R = mt * 16 + g + 8 * e, j = R >> 3;
        const float v0 = e ? s4[2] : s4[0], v1 = e ? s4[3] : s4[1];
        *(float2*)(sn64 + R * 8 + 2 * t) = make_float2(2 * t <= j ? v0 * sl2 : -INFINITY, 2 * t + 1 <= j ? v1 * sl2 : -INFINITY);
      }
    } else if (mt == (R0 >> 4)) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int gi = g + 8 * e - (R0 & 15);
        if (gi >= 0 && gi < RPR) {
          const float v0 = e ? s4[2] : s4[0], v1 = e ? s4[3] : s4[1];
          sn[gi * 8 + 2 * t] = 2 * t <= myj ? v0 * sl2 : -INFINITY;
          sn[gi * 8 + 2 * t + 1] = 2 * t + 1 <= myj ? v1 * sl2 : -INFINITY;
        }
      }
    }
  }
  const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
  const uint32_t sl2h = vs3_h2bc(sl2);
  constexpr int NO = H3_NO1 ? 8 : 9;
  float o[NO][4];
  #pragma unroll
  for (int i = 0; i < NO; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m0 = -1e30f, m1 = -1e30f;
  float ls0 = 0.f, ls1 = 0.f;
  uint32_t v2mh = 0xfc00fc00u;   // v2 PX: running max of s sl2 (f16), rows g | g + 8
  const int lm_ = lane >> 3, li_ = lane & 7;
  const uint32_t ldo0 = (uint32_t)swz64(16 * (lm_ >> 1) + 8 * (lm_ & 1) + li_, mt), ldo1 = ldo0 + 2048u;
  const uint32_t sto0 = (uint32_t)swz64(16 * mt + 8 * (lm_ & 1) + li_, lm_ >> 1), sto1 = (uint32_t)swz64(16 * mt + 8 * (lm_ & 1) + li_, 2 + (lm_ >> 1));
  auto vtr = [&](const uint8_t* sv, uint8_t* vt) {
    uint32_t r[8];
    ldsm4t(smem_u32(sv) + ldo0, r[0], r[1], r[2], r[3]);
    ldsm4t(smem_u32(sv) + ldo1, r[4], r[5], r[6], r[7]);
    return [&, r]() {
      stsm4(smem_u32(vt) + sto0, __byte_perm(r[0], r[1], 0x6420), __byte_perm(r[0], r[1], 0x7531), __byte_perm(r[2], r[3], 0x6420), __byte_perm(r[2], r[3], 0x7531));
      stsm4(smem_u32(vt) + sto1, __byte_perm(r[4], r[5], 0x6420), __byte_perm(r[4], r[5], 0x7531), __byte_perm(r[6], r[7], 0x6420), __byte_perm(r[6], r[7], 0x7531));
      if (!H3_NO1) *(uint32_t*)(vt + 4096 + tid * 4) = 0x38383838u;
    };
  };
  #pragma unroll
  for (int s_ = 0; s_ < NS; ++s_) {
    if (ntok <= 128 * s_) break;
    uint32_t sa[8][2], sb[8][2];
    const int pos0 = start + rk * TPC + 128 * s_, nk = ntok - 128 * s_;
    uint8_t* st = tiles + s_ * 2 * C::TILE;
    const uint32_t skb0 = smem_u32(st), skb1 = skb0 + C::TILE, bs = bar0 + 32 * s_;
    mb_waitp(bs, 0);
    STAMP(9 + 3 * s_);
    wg_fence();
    vs3_hss(sa, wg_desc64(qsb), wg_desc64(skb0), 0);
    vs3_hss(sa, wg_desc64(qsb + 32), wg_desc64(skb0 + 32), 1);
    wg_commit();
    mb_waitp(bs + 16, 0);
    vs3_hss(sb, wg_desc64(qsb), wg_desc64(skb1), 0);
    vs3_hss(sb, wg_desc64(qsb + 32), wg_desc64(skb1 + 32), 1);
    wg_commit();
    if (HKE && s_ == 0) {   // hk1: step 1's V tiles only (VS 4: rows [32 (warp >> 1), + 32) of tile 2 + (warp & 1); VS 2: the non-K pair)
      const int tt = 2 + (warp & 1);
      if (HK1_VS == 4) { HK1_ISS(tt, p.vc, C::TB, 4 * (warp >> 1), 4); cp_mb_arrive(bar0 + 16 * tt + 8); }
      else if ((warp >> 1) == (HK1_KE == 1 ? 0 : 1)) { HK1_ISS(tt, p.vc, C::TB, 0, 8); cp_mb_arrive(bar0 + 16 * tt + 8); }
    } else if (LS && s_ == 0 && (!BD1_HS || !(warp & 1))) {   // bd1 HS: only the K halves (warps 0, 2) here
      const int c4 = lane & 3, r8 = lane >> 2, tt = 2 + (warp >> 1), kv = warp & 1;
      const uint8_t* src = (kv ? p.vc : p.kc) + myh * 64 + c4 * 16;
      uint8_t* tb = tiles + tt * C::TILE + kv * C::TB;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int rr = 8 * q + r8, row = __shfl_sync(0xffffffff, q < 4 ? ra[NS - 1] : rb[NS - 1], rr & 31);
        cp16(smem_u32(tb + swz64(rr, c4)), src + (size_t)row * rowB, tt * 64 + rr < ntok);
      }
      cp_mb_arrive(bar0 + 16 * tt + 8 * kv);
    }
    mb_waitp(bs + 8, 0);
    mb_waitp(bs + 24, 0);
    STAMP(10 + 3 * s_);
    if constexpr (NC2) {   // z2 PF 4: this CTA's KV stream has landed: warm the 64 data lines its epilogue polls
      if ((Z2_PF & 4) && s_ == NS - 1 && tid >= 64)
        asm volatile("prefetch.global.L2 [%0];\n" :: "l"((const uint8_t*)p.ws + (size_t)clid * (CL * C::NCP) + ((tid >> 3) & 7) * C::NCP + (R0 + (tid & 7)) * 128) : "memory");
    }
    auto st0 = vtr(st + C::TB, st);
    wg_wait0();
    V2X(8 + 4 * s_);
    H3SYNC();
    st0();
    { auto st1 = vtr(st + C::TILE + C::TB, st + C::VT1); st1(); }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    V2X(9 + 4 * s_);
    const bool full = nk >= 128 && pos0 >= seq + (L - 1) - p.window + 1;
    const int z2lx = seq + (L - 1) - p.window + 1 - pos0;   // z2 MK: rows below z2lx may be window-masked (for some q row)
    const bool z2fe = V2F && nk >= 128 && z2lx <= 8, z2fc = V2F && z2lx <= 0 && nk >= 120;
#define Z2_MASK8(TT, NN) do { _Pragma("unroll") for (int e = 0; e < 2; ++e) { \
      const int r = (TT) * 64 + (NN) * 8 + 2 * t, jr = e ? jr1 : jr0, lim = seq + jr - p.window + 1 - pos0; \
      const bool ok0 = r < nk && r >= lim, ok1 = r + 1 < nk && r + 1 >= lim; \
      uint32_t& s2 = (TT) ? sb[NN][e] : sa[NN][e]; \
      s2 = (ok0 ? (s2 & 0xffffu) : 0xfc00u) | (ok1 ? (s2 & 0xffff0000u) : 0xfc000000u); } } while (0)
    if (!full && z2fe) Z2_MASK8(0, 0);        // window edge only (rank 0, step 0): rows 0..7
    else if (!full && z2fc) Z2_MASK8(1, 7);   // count only (a 120..127-key step): rows 120..127
    else
#undef Z2_MASK8
    if (!full) {
      #pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) {
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int r = tt * 64 + nn * 8 + 2 * t, jr = e ? jr1 : jr0;
            const int lim = seq + jr - p.window + 1 - pos0;
            const bool ok0 = r < nk && r >= lim, ok1 = r + 1 < nk && r + 1 >= lim;
            uint32_t& s2 = tt ? sb[nn][e] : sa[nn][e];
            s2 = (ok0 ? (s2 & 0xffffu) : 0xfc00u) | (ok1 ? (s2 & 0xffff0000u) : 0xfc000000u);
          }
        }
      }
    }
    uint32_t nm0, nm1;
    uint32_t v2qa[2][4], v2qb[2][4];
    if constexpr (V2F) {   // v2: P = 2^(x - m + C) as e4m3 codes on the FMA pipe; m = KC - nq exact in f32
      constexpr float KC = (float)V2_C + 7.f + V2_SB / 800.f;
      const uint32_t x0 = hmax2u(hmax2u(hmax2u(hmax2u(sa[0][0], sa[1][0]), hmax2u(sa[2][0], sa[3][0])), hmax2u(hmax2u(sa[4][0], sa[5][0]), hmax2u(sa[6][0], sa[7][0]))),
                                 hmax2u(hmax2u(hmax2u(sb[0][0], sb[1][0]), hmax2u(sb[2][0], sb[3][0])), hmax2u(hmax2u(sb[4][0], sb[5][0]), hmax2u(sb[6][0], sb[7][0]))));
      const uint32_t x1 = hmax2u(hmax2u(hmax2u(hmax2u(sa[0][1], sa[1][1]), hmax2u(sa[2][1], sa[3][1])), hmax2u(hmax2u(sa[4][1], sa[5][1]), hmax2u(sa[6][1], sa[7][1]))),
                                 hmax2u(hmax2u(hmax2u(sb[0][1], sb[1][1]), hmax2u(sb[2][1], sb[3][1])), hmax2u(hmax2u(sb[4][1], sb[5][1]), hmax2u(sb[6][1], sb[7][1]))));
      uint32_t y = hmax2u(__byte_perm(x0, x1, 0x5410), __byte_perm(x0, x1, 0x7632));   // (max of row g, max of row g + 8) over this lane
      y = hmax2u(y, __shfl_xor_sync(0xffffffff, y, 1)); y = hmax2u(y, __shfl_xor_sync(0xffffffff, y, 2));
      v2mh = hmax2u(v2mh, hmul2s(y, sl2h));             // running max of s sl2 (f16): the same product the codes use
      const uint32_t nq = u9_hsub2(vs3_h2bc(KC), v2mh);  // code offsets C + 7 + SB/800 - m (f16), rows g | g + 8
      const uint32_t nq0 = __byte_perm(nq, nq, 0x1010), nq1 = __byte_perm(nq, nq, 0x3232);
      const float me0 = KC - __low2float(*(const __half2*)&nq), me1 = KC - __high2float(*(const __half2*)&nq);
      if (s_ > 0) {   // f32 bookkeeping: rescale o by the change of the implied max
        const float c0 = ex2(m0 - me0), c1 = ex2(m1 - me1);
        #pragma unroll
        for (int i = 0; i < NO; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
      }
      m0 = me0; m1 = me1;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {   // A fragments in pk8's byte order: (key 2t, 2t+1) of nn = 4 kk | 4 kk + 1, then 4 kk + 2 | 4 kk + 3
        v2qa[kk][0] = __byte_perm(u9_sch(sa[4 * kk][0], sl2h, nq0), u9_sch(sa[4 * kk + 1][0], sl2h, nq0), 0x6420);
        v2qa[kk][1] = __byte_perm(u9_sch(sa[4 * kk][1], sl2h, nq1), u9_sch(sa[4 * kk + 1][1], sl2h, nq1), 0x6420);
        v2qa[kk][2] = __byte_perm(u9_sch(sa[4 * kk + 2][0], sl2h, nq0), u9_sch(sa[4 * kk + 3][0], sl2h, nq0), 0x6420);
        v2qa[kk][3] = __byte_perm(u9_sch(sa[4 * kk + 2][1], sl2h, nq1), u9_sch(sa[4 * kk + 3][1], sl2h, nq1), 0x6420);
        v2qb[kk][0] = __byte_perm(u9_sch(sb[4 * kk][0], sl2h, nq0), u9_sch(sb[4 * kk + 1][0], sl2h, nq0), 0x6420);
        v2qb[kk][1] = __byte_perm(u9_sch(sb[4 * kk][1], sl2h, nq1), u9_sch(sb[4 * kk + 1][1], sl2h, nq1), 0x6420);
        v2qb[kk][2] = __byte_perm(u9_sch(sb[4 * kk + 2][0], sl2h, nq0), u9_sch(sb[4 * kk + 3][0], sl2h, nq0), 0x6420);
        v2qb[kk][3] = __byte_perm(u9_sch(sb[4 * kk + 2][1], sl2h, nq1), u9_sch(sb[4 * kk + 3][1], sl2h, nq1), 0x6420);
      }
    } else
    {
      uint32_t x0 = hmax2u(sa[0][0], sb[0][0]), x1 = hmax2u(sa[0][1], sb[0][1]);
      #pragma unroll
      for (int nn = 1; nn < 8; ++nn) { x0 = hmax2u(x0, hmax2u(sa[nn][0], sb[nn][0])); x1 = hmax2u(x1, hmax2u(sa[nn][1], sb[nn][1])); }
      float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
      float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
      const float n0 = __half2float(__float2half_rn(fmaxf(m0, mx0 * sl2))), n1 = __half2float(__float2half_rn(fmaxf(m1, mx1 * sl2)));
      if (s_ > 0) {
        const float c0 = ex2(m0 - n0), c1 = ex2(m1 - n1);
        #pragma unroll
        for (int i = 0; i < NO; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
        ls0 *= c0; ls1 *= c1;
      }
      m0 = n0; m1 = n1;
      nm0 = vs3_h2bc(-m0); nm1 = vs3_h2bc(-m1);
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        const bool pa_ = nn + 8 < H3_EXF, pb_ = nn < H3_EXF;
        auto e2 = [&](uint32_t v, bool poly) { return (H3_ABL & 1) ? v : poly ? h3_ex2p(v) : ex2h2(v); };
        sa[nn][0] = e2(vs3_hfma2(sa[nn][0], sl2h, nm0), pa_); sa[nn][1] = e2(vs3_hfma2(sa[nn][1], sl2h, nm1), pa_);
        if (!H3_PVS) { sb[nn][0] = e2(vs3_hfma2(sb[nn][0], sl2h, nm0), pb_); sb[nn][1] = e2(vs3_hfma2(sb[nn][1], sl2h, nm1), pb_); }
      }
    }
    uint32_t qa[2][4], qb[2][4];
    if constexpr (V2F) {
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) { qa[kk][i] = v2qa[kk][i]; qb[kk][i] = v2qb[kk][i]; }
      }
    } else {
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      qa[kk][0] = pk8(sa[4 * kk][0], sa[4 * kk + 1][0]); qa[kk][1] = pk8(sa[4 * kk][1], sa[4 * kk + 1][1]);
      qa[kk][2] = pk8(sa[4 * kk + 2][0], sa[4 * kk + 3][0]); qa[kk][3] = pk8(sa[4 * kk + 2][1], sa[4 * kk + 3][1]);
      qb[kk][0] = pk8(sb[4 * kk][0], sb[4 * kk + 1][0]); qb[kk][1] = pk8(sb[4 * kk][1], sb[4 * kk + 1][1]);
      qb[kk][2] = pk8(sb[4 * kk + 2][0], sb[4 * kk + 3][0]); qb[kk][3] = pk8(sb[4 * kk + 2][1], sb[4 * kk + 3][1]);
    }
    }
    V2X(10 + 4 * s_);
    H3SYNC();
    V2X(11 + 4 * s_);
    const uint32_t vtb0 = skb0, vtb1 = skb0 + C::VT1;
    wg_fence();
    wg_m64n72k32_e4m3_rs(o, qa[0], wg_desc64(vtb0));
    wg_m64n72k32_e4m3_rs(o, qa[1], wg_desc64(vtb0 + 32));
    wg_m64n72k32_e4m3_rs(o, qb[0], wg_desc64(vtb1));
    wg_m64n72k32_e4m3_rs(o, qb[1], wg_desc64(vtb1 + 32));
    wg_commit();
    wg_wait0();
    STAMP(11 + 3 * s_);
  }
  if constexpr (V2F) { m0 -= (float)V2_C; m1 -= (float)V2_C; }   // v2: P carried 2^C (o and l alike): the max of unscaled P
  STAMP(4);
  uint8_t* const wsb = (uint8_t*)p.ws + Z2_WSOFF (size_t)clid * (CL * C::NCP);
  int* const cnt_ = p.cnt + clid * T2_CS;
  uint32_t t2old = 0;
  uint2 z2w[CL], z2m = make_uint2(0u, 0u);   // z2 TG: this thread's 8 data words (row R0 + er, dims d0..d0 + 3) and lanes dl < 8: (m, l) of source dl
  const uint8_t* const z2q = wsb + (R0 + er) * 128 + d0 * 2;
  const uint8_t* const z2mp = wsb + 8192 + (R0 + er) * 8 + (dl & 7) * C::NCP;
  if constexpr (NC) {
#define T2_END() do { STAMP(7); DBGX(if (p.dbg && tid == 0) { unsigned s_; asm volatile("mov.u32 %0, %%smid;" : "=r"(s_)); p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 15] = s_ + 1; }) } while (0)
    {
      uint8_t* mine = wsb + rk * C::NCP;
      const float l0 = o[NO - 1][0], l1 = o[NO - 1][2];
      const float i0 = l0 > 0.f ? ((SG1_H3 & 1) ? s4_rcp(l0) : __frcp_rn(l0)) : 0.f, i1 = l1 > 0.f ? ((SG1_H3 & 1) ? s4_rcp(l1) : __frcp_rn(l1)) : 0.f;   // sg1 H3 1 (NC only)
      #pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int R = mt * 16 + g + 8 * rr;
        const float iv = rr ? i1 : i0;
        #pragma unroll
        for (int D = 0; D < 4; ++D) {
          const __half2 h0 = __floats2half2_rn(o[2 * D][2 * rr] * iv, o[2 * D + 1][2 * rr] * iv);
          const __half2 h1 = __floats2half2_rn(o[2 * D][2 * rr + 1] * iv, o[2 * D + 1][2 * rr + 1] * iv);
          if (Z2_TG == 1) z2_st8(mine + R * 128 + (16 * D + 4 * t) * 2, *(const uint32_t*)&h0, *(const uint32_t*)&h1);
          else *(uint2*)(mine + R * 128 + (16 * D + 4 * t) * 2) = make_uint2(*(const uint32_t*)&h0, *(const uint32_t*)&h1);
        }
        if (t == 0) {
          if (Z2_TG) z2_st8(mine + 8192 + R * 8, __float_as_uint(rr ? m1 : m0), __float_as_uint(rr ? l1 : l0));
          else *(float2*)(mine + 8192 + R * 8) = make_float2(rr ? m1 : m0, rr ? l1 : l0);
        }
      }
    }
    STAMP(5);
    if (NC2 && (ntok == 0 || (T2_EA && !Z2_TG))) H3SYNC();
    Z2X(0);
    if constexpr (NC2) {   // z2 TG: first poll round right behind this thread's own stores; the gate / new-key work runs under it
      if (Z2_TG == 1 || Z2_TG == 3) {
        #pragma unroll
        for (int q = 0; q < CL; ++q) z2w[q] = z2_ld8(z2q + q * C::NCP);
      }
      if (dl < 8) z2m = z2_ld8(z2mp);
    }
    if (NC2 && T2_EA && !Z2_TG && tid == 0)
      asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;\n" : "=r"(t2old) : "l"(cnt_) : "memory");
    if (Z2_ST & 1) { Z2XD(1, t2old); }
  }
  if constexpr (NC1) {
    const int li = tid & 7, rq = tid >> 3;
    uint4 gt[4];
    auto gload = [&]() {
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int R = 16 * k + rq;
        gt[k] = H3_LDV4(p.qkv + (size_t)(b * L + (R >> 3)) * qkvW + (HQ + 2 * HKV) * 64 + (myh * 8 + (R & 7)) * 64 + 8 * li);
      }
    };
    if (T2_GP) gload();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // generic smem accesses before the bulk copies overwrite tiles / q
    H3SYNC();
    uint32_t old = 0;
    if (tid == 0) asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(cnt_) : "memory");
    const int last = __syncthreads_or(tid == 0 && old == CL - 1);
    STAMP(6);
    if (!last && !T2_WARM) { T2_END(); return; }
    if (last && tid == 0) {
      if (!T2_PF) *cnt_ = 0;
      if (T2_PF) asm volatile("fence.proxy.async.global;\n" ::: "memory");   // t2 PF: global-only proxy fence (no MEMBAR.GPU behind the reset store)
      else asm volatile("fence.proxy.async;\n" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbr), "r"(2 * C::NCH) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   :: "r"(smem_u32(smem)), "l"(wsb), "r"(C::NCH), "r"(mbr) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   :: "r"(smem_u32(smem + C::NCM)), "l"(wsb + C::NCH), "r"(C::NCH), "r"(mbr) : "memory");
      if (T2_PF) *cnt_ = 0;
    }
    {
      const int jj = tid >> 4, d4 = (tid & 15) * 4;
      const uint32_t v = *(const uint32_t*)(ntv + swz64(jj, d4 >> 4) + (d4 & 15));
      *(uint2*)(slots + jj * 128 + d4 * 2) = make_uint2(up_lo(v), up_hi(v));
    }
    if (!T2_GP) gload();
    H3SYNC();
    if (last) mb_waitp(mbr, 0);
#define T2_X(i) DBGX(if (p.dbg && tid == 0 && last) p.dbg[65536 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + (i)] = gtime();)
    T2_X(0);
    if (T2_ABL & 1) { T2_END(); return; }
    const float* sn64 = (const float*)rtab;
    #pragma unroll 1
    for (int rp = 0; rp < ((T2_ABL & 2) ? 2 : 1); ++rp)
    {
      uint32_t* wtab = (uint32_t*)(smem + C::SMEM_NC);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int R = 16 * k + rq;
        const uint8_t* bl = li < 4 ? smem + li * C::NCP : smem + C::NCM + (li - 4) * C::NCP;
        const float2 ml = *(const float2*)(bl + 8192 + R * 8);
        const float sv = sn64[R * 8 + li];
        float M = fmaxf(ml.x, sv);
        M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 1)); M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 2)); M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, 4));
        const float wq = ex2(ml.x - M) * ml.y, wk = ex2(sv - M);
        float Ls = wq + wk;
        Ls += __shfl_xor_sync(0xffffffff, Ls, 1); Ls += __shfl_xor_sync(0xffffffff, Ls, 2); Ls += __shfl_xor_sync(0xffffffff, Ls, 4);
        const float rinv = T2_FM ? t2_rcp(Ls) : __frcp_rn(Ls);
        wtab[R * 17 + li] = vs3_h2bc(wq * rinv);
        wtab[R * 17 + 8 + li] = vs3_h2bc(wk * rinv);
      }
      __syncwarp();
      if (rp == 0) T2_X(1);
      if (rp == 1) T2_X(4);
      uint32_t acc[4][4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) acc[k][0] = acc[k][1] = acc[k][2] = acc[k][3] = 0u;
      constexpr int UQ = T2_UQ;
      #pragma unroll UQ
      for (int q = 0; q < 16; ++q) {
        const uint8_t* base = (q < 8 ? (q < 4 ? smem + q * C::NCP : smem + C::NCM + (q - 4) * C::NCP) : slots + (q - 8) * 128) + 16 * li;
        const int rstr = q < 8 ? 128 : 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int R = 16 * k + rq;
          const uint32_t wh = wtab[R * 17 + q];
          const uint4 v = *(const uint4*)(base + R * rstr);
          acc[k][0] = vs3_hfma2(v.x, wh, acc[k][0]); acc[k][1] = vs3_hfma2(v.y, wh, acc[k][1]);
          acc[k][2] = vs3_hfma2(v.z, wh, acc[k][2]); acc[k][3] = vs3_hfma2(v.w, wh, acc[k][3]);
        }
      }
      if (rp == 0) { asm volatile("" :: "r"(acc[0][0]), "r"(acc[3][3])); T2_X(6); }
      if (rp == 1) { asm volatile("" :: "r"(acc[0][0]), "r"(acc[3][3])); T2_X(5); }
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int R = 16 * k + rq;
        float a[8], ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(*(const __half2*)&acc[k][i]); a[2 * i] = f.x * vscale; a[2 * i + 1] = f.y * vscale; }
        #pragma unroll
        for (int d = 0; d < 8; ++d) ss += a[d] * a[d];
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const __nv_bfloat162* gb = (const __nv_bfloat162*)&gt[k];
        uint32_t ow[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 gf = __bfloat1622float2(gb[i]);
          const __nv_bfloat162 ob = T2_FM ? __floats2bfloat162_rn(a[2 * i] * rs * t2_rcp(1.f + ex2(-1.4426950408889634f * gf.x)), a[2 * i + 1] * rs * t2_rcp(1.f + ex2(-1.4426950408889634f * gf.y)))
                                          : __floats2bfloat162_rn(a[2 * i] * rs * __frcp_rn(1.f + __expf(-gf.x)), a[2 * i + 1] * rs * __frcp_rn(1.f + __expf(-gf.y)));
          ow[i] = *(const uint32_t*)&ob;
        }
        if (last && rp == ((T2_ABL & 2) ? 1 : 0)) *(uint4*)(p.out + (size_t)(b * L + (R >> 3)) * HQ * 64 + (myh * 8 + (R & 7)) * 64 + 8 * li) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        else if (rp == 0 && ow[0] == 0x7fc17fc1u && ow[1] == 0x12345678u) p.cnt[2047] = 1;
      }
      if (rp == 0) T2_X(2);
      if (rp == 1) T2_X(7);
    }
    T2_X(3);
#undef T2_X
    T2_END();
    return;
#undef T2_END
  }
  if constexpr (!NC) {
  if (ntok == 0) H3SYNC();
  {
    const float l0 = H3_NO1 ? ls0 : o[NO - 1][0], l1 = H3_NO1 ? ls1 : o[NO - 1][2];
    const float i0 = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1 = l1 > 0.f ? __frcp_rn(l1) : 0.f;
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int R = mt * 16 + g + 8 * rr, owner = R / RPR, srow = rk * RPR + (R % RPR);
      const float iv = rr ? i1 : i0;
      uint32_t w[4];
      #pragma unroll
      for (int D = 0; D < 4; ++D) w[D] = pack4(o[2 * D][2 * rr] * iv, o[2 * D + 1][2 * rr] * iv, o[2 * D][2 * rr + 1] * iv, o[2 * D + 1][2 * rr + 1] * iv);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(mapa(smem_u32(slots + srow * 64 + t * 16), owner)), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(mapa(mbr, owner)) : "memory");
      if (t == 0)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     :: "r"(mapa(smem_u32(mlp + srow), owner)), "f"(rr ? m1 : m0), "f"(rr ? l1 : l0), "r"(mapa(mbr, owner)) : "memory");
    }
  }
  STAMP(5);
  }
  float sg[DPL];
  {
    const float2 g0 = __bfloat1622float2(*(const __nv_bfloat162*)&gq);
    sg[0] = __frcp_rn(1.f + __expf(-g0.x)); sg[1] = __frcp_rn(1.f + __expf(-g0.y));
    if constexpr (DPL == 4) {
      const float2 g1 = __bfloat1622float2(*(const __nv_bfloat162*)&gq1);
      sg[2] = __frcp_rn(1.f + __expf(-g1.x)); sg[3] = __frcp_rn(1.f + __expf(-g1.y));
    }
  }
  float Mn, Ln = 0.f, nv[DPL];
  #pragma unroll
  for (int d = 0; d < DPL; ++d) nv[d] = 0.f;
  {
    float sv[8];
    const float4 s0 = Z2_SNA, s1 = Z2_SNB;
    sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w; sv[4] = s1.x; sv[5] = s1.y; sv[6] = s1.z; sv[7] = s1.w;
    Mn = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3])), fmaxf(fmaxf(sv[4], sv[5]), fmaxf(sv[6], sv[7])));
    #pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const float pj = ex2(sv[jj] - Mn);
      Ln += pj;
      const uint8_t* np_ = ntv + swz64(jj, d0 >> 4) + (d0 & 15);
      const uint32_t vv = Z2_NVV(jj, np_);
      const uint32_t v01 = up_lo(vv);
      const float2 f0 = __half22float2(*(const __half2*)&v01);
      nv[0] = fmaf(pj, f0.x, nv[0]); nv[1] = fmaf(pj, f0.y, nv[1]);
      if constexpr (DPL == 4) {
        const uint32_t v23 = up_hi(vv);
        const float2 f1 = __half22float2(*(const __half2*)&v23);
        nv[2] = fmaf(pj, f1.x, nv[2]); nv[3] = fmaf(pj, f1.y, nv[3]);
      }
    }
  }
  uint2 gpv[NC2 ? CL : 1];
  float2 gml[NC2 ? CL : 1];
  if constexpr (NC2) {
    Z2X(7);
    DBGX(int z2np = 1;)
    if (Z2_TG == 2) {   // (m, l) words first: one 8-sector warp instruction per round
      for (int z2it = 0; z2it < (1 << 22); ++z2it) {
        const bool ok = dl >= 8 || (z2m.x != 0xffffffffu && z2m.y != 0xffffffffu);
        if (__all_sync(0xffffffffu, ok)) break;
        if (Z2_NS) __nanosleep(Z2_NS);
        if (!ok) z2m = z2_ld8(z2mp);
        DBGX(++z2np;)
      }
      DBGX(z2np += 1000;)
      #pragma unroll
      for (int q = 0; q < CL; ++q) z2w[q] = z2_ld8(z2q + q * C::NCP);
    }
    for (int z2it = 0; z2it < (1 << 22); ++z2it) {   // bound: a lost word ends in NaN output (caught by the checks), never a hang
      uint32_t bad = 0u;
      #pragma unroll
      for (int q = 0; q < CL; ++q) bad |= (z2w[q].x == 0xffffffffu || z2w[q].y == 0xffffffffu) ? 1u << q : 0u;
      if (dl < 8 && (z2m.x == 0xffffffffu || z2m.y == 0xffffffffu)) bad |= 0x100u;
      if (!bad) break;
      if (Z2_NS) __nanosleep(Z2_NS);
      #pragma unroll
      for (int q = 0; q < CL; ++q) if (bad & (1u << q)) z2w[q] = z2_ld8(z2q + q * C::NCP);
      if (bad & 0x100u) z2m = z2_ld8(z2mp);
      DBGX(++z2np;)
    }
    Z2XD(2, z2w[0].x ^ z2m.x);
    Z2XV(6, z2np);
    #pragma unroll
    for (int q = 0; q < CL; ++q) {
      gpv[q] = z2w[q];
      gml[q] = make_float2(__uint_as_float(__shfl_sync(0xffffffffu, z2m.x, (lane & 16) | q)), __uint_as_float(__shfl_sync(0xffffffffu, z2m.y, (lane & 16) | q)));
    }
    Z2X(4);
    Z2X(5);
    if (!Z2_DB && !Z2_RP) {
      #pragma unroll
      for (int q = 0; q < CL; ++q) z2_st8((void*)(z2q + q * C::NCP), 0xffffffffu, 0xffffffffu);   // re-poison: each word has one reader
      if (dl < 8) z2_st8((void*)z2mp, 0xffffffffu, 0xffffffffu);
    }
  } else
  if constexpr (NC2) {
    if (!T2_EA) H3SYNC();
    if (tid == 0) {
      Z2X(7);
      DBGX(int z2np = 0;)
      uint32_t old = t2old;
      if (!T2_EA) asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(cnt_) : "memory");
      const uint32_t tgt = (old & ~(uint32_t)(CL - 1)) + CL;
      if (old != tgt - 1) {
        const int* ca = cnt_;
        auto ldr = [&]() { uint32_t v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ca) : "memory"); return v; };
        if (T2_PP < 0) {
          uint32_t v;
          for (int it = 0; it < (1 << 22); ++it) { v = ldr(); if ((int)(v - tgt) >= 0) break; __nanosleep(-T2_PP); }
        } else if (T2_PP) {
          auto gap = [&]() { const long long c0 = clock64(); while (clock64() - c0 < T2_PP) { } };
          uint32_t v0 = ldr(); gap(); uint32_t v1 = ldr(); gap(); uint32_t v2 = ldr(); gap(); uint32_t v3 = ldr();
          for (int it = 0; it < (1 << 22); ++it) {
            if ((int)(v0 - tgt) >= 0) break; gap(); v0 = ldr();
            if ((int)(v1 - tgt) >= 0) break; gap(); v1 = ldr();
            if ((int)(v2 - tgt) >= 0) break; gap(); v2 = ldr();
            if ((int)(v3 - tgt) >= 0) break; gap(); v3 = ldr();
          }
        } else {
          uint32_t v;
          do { v = ldr(); DBGX(++z2np;) } while ((int)(v - tgt) < 0);
        }
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      }
      Z2XD(2, old);
      Z2XV(3, old);
      Z2XV(6, z2np);
    }
    H3SYNC();
    Z2X(4);
    const int R = R0 + er;
    #pragma unroll
    for (int q = 0; q < CL; ++q) {
      const uint8_t* bq = wsb + q * C::NCP;
      gpv[q] = __ldcg((const uint2*)(bq + R * 128 + d0 * 2));
      gml[q] = __ldcg((const float2*)(bq + 8192 + R * 8));
    }
    DBGX({ uint32_t z2z = 0; for (int q = 0; q < CL; ++q) z2z ^= gpv[q].x ^ gpv[q].y ^ __float_as_uint(gml[q].x) ^ __float_as_uint(gml[q].y); Z2XD(5, z2z); })
  } else {
    mb_waits(mbr, 0);
  }
  STAMP(6);
  {
    float mq[CL], wv[CL];
    #pragma unroll
    for (int q = 0; q < CL; ++q) { const float2 v = NC2 ? gml[NC2 ? q : 0] : mlp[q * RPR + er]; mq[q] = v.x; wv[q] = v.y; }
    float M = Mn;
    #pragma unroll
    for (int q = 0; q < CL; ++q) M = fmaxf(M, mq[q]);
    const float wn = ex2(Mn - M);
    float Ls = Ln * wn;
    #pragma unroll
    for (int q = 0; q < CL; ++q) { wv[q] = ex2(mq[q] - M) * wv[q]; Ls += wv[q]; }
    const float rinv = ((SG1_H3 & 4) && NC) ? s4_rcp(Ls) : __frcp_rn(Ls);   // sg1 H3 4
    uint32_t acc0 = 0u, acc1 = 0u;
    #pragma unroll
    for (int q = 0; q < CL; ++q) {
      const uint32_t wh = vs3_h2bc(wv[q] * rinv);
      if constexpr (NC2) {
        acc0 = vs3_hfma2(gpv[NC2 ? q : 0].x, wh, acc0); acc1 = vs3_hfma2(gpv[NC2 ? q : 0].y, wh, acc1);
      } else {
      const uint8_t* sp = slots + (q * RPR + er) * 64 + (H3_RP ? ((d0 >> 2) & 3) * 16 + (d0 >> 4) * 4 + (d0 & 3) : d0);
      const uint32_t h8 = DPL == 4 ? *(const uint32_t*)sp : (uint32_t)*(const uint16_t*)sp;
      acc0 = vs3_hfma2(up_lo(h8), wh, acc0);
      if constexpr (DPL == 4) acc1 = vs3_hfma2(up_hi(h8), wh, acc1);
      }
    }
    const float cn = wn * rinv;
    float a[DPL];
    { const float2 A0 = __half22float2(*(const __half2*)&acc0); a[0] = (A0.x + nv[0] * cn) * vscale; a[1] = (A0.y + nv[1] * cn) * vscale; }
    if constexpr (DPL == 4) { const float2 A1 = __half22float2(*(const __half2*)&acc1); a[2] = (A1.x + nv[2] * cn) * vscale; a[3] = (A1.y + nv[3] * cn) * vscale; }
    float ss = 0.f;
    #pragma unroll
    for (int d = 0; d < DPL; ++d) ss += a[d] * a[d];
    #pragma unroll
    for (int o2 = LPR / 2; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    __nv_bfloat16* op_ = p.out + (size_t)(b * L + myj) * HQ * 64 + (myh * 8 + myq + er) * 64 + d0;
    const __nv_bfloat162 ob0 = __floats2bfloat162_rn(a[0] * rs * sg[0], a[1] * rs * sg[1]);
    if constexpr (DPL == 4) {
      const __nv_bfloat162 ob1 = __floats2bfloat162_rn(a[2] * rs * sg[2], a[3] * rs * sg[3]);
      *(uint2*)op_ = make_uint2(*(const uint32_t*)&ob0, *(const uint32_t*)&ob1);
    } else {
      *(uint32_t*)op_ = *(const uint32_t*)&ob0;
    }
  }
  STAMP(7);
  if constexpr (NC2) {
    if (Z2_RP && !Z2_DB) {   // z2 RP: re-poison behind the output store
      #pragma unroll
      for (int q = 0; q < CL; ++q) z2_st8((void*)(z2q + q * C::NCP), 0xffffffffu, 0xffffffffu);
      if (dl < 8) z2_st8((void*)z2mp, 0xffffffffu, 0xffffffffu);
    }
  }
  DBGX(if (p.dbg && tid == 0) { unsigned s_; asm volatile("mov.u32 %0, %%smid;" : "=r"(s_)); p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 15] = s_ + 1; })
}
#define H3_K0 (!H3_PH)
#define H3_K1 (!H3_NOAL)
static void h3_attrs() {
  static bool init = false;
  if (init) return;
  cudaFuncSetAttribute(h3p_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, H3PCfgT<16>::SMEM);
  cudaFuncSetAttribute(h3p_kernel<16>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(h3p_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, T2_NC ? H3PCfgT<8>::SMEM_T2 : H3PCfgT<8>::SMEM);
  init = true;
}
static cudaLaunchConfig_t h3_cfg(int B, int al, cudaLaunchAttribute* attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * (al == 2 ? 32 : al == 4 ? 8 : 16), 1); cfg.blockDim = dim3(al == 4 ? 256 : 128);
  cfg.dynamicSmemBytes = al == 2 ? H3PCfgT<16>::SMEM : al == 3 ? (T2_NC ? H3PCfgT<8>::SMEM_T2 : H3PCfgT<8>::SMEM) : al == 4 ? 2 * H3PCfgT<8>::SMEM_AL : H3Cfg::smem(al != 0);
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = (al == 3 || al == 4) ? 8 : 16; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = (T2_NC && al == 3) ? 0 : 1;
  return cfg;
}
int64_t h3_clusters(int64_t al) {
  h3_attrs();
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = h3_cfg(64, (int)al, attr);
  int n = -1;
  if (al == 2) cudaOccupancyMaxActiveClusters(&n, h3p_kernel<16>, &cfg);
  if (al == 3) { if (T2_NC) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, h3p_kernel<8>, 128, H3PCfgT<8>::SMEM_T2); else cudaOccupancyMaxActiveClusters(&n, h3p_kernel<8>, &cfg); }
  return n;
}
void attn_h3(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
             int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t al,
             double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt) {
  Params p;
  memset(&p, 0, sizeof(p));
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  if (ws.numel()) { p.ws = ws.data_ptr<float>(); p.cnt = cnt.data_ptr<int>(); }
  TORCH_CHECK(!(T2_NC && al == 3) || (ws.numel() * 4 >= B * 2 * 8 * H3PCfgT<8>::NCP && cnt.numel() >= B * 2 * T2_CS), "t2: NC workspace");
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = invf.data_ptr<float>();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = 8;
  TORCH_CHECK(page == 1 && HKV == 2 && HQ == 16 && window >= 2 && window <= 2048 && invf.numel() >= 32, "h3: unsupported config");
  TORCH_CHECK((al == 0 && H3_K0) || (al == 1 && H3_K1) || (al == 2 && H3_PH) || (al == 3 && H3_PH && H3_PH8) || (al == 4 && H3_PH && H3_BH), "h3: instance not compiled");
  h3_attrs();
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = h3_cfg((int)B, (int)al, attr);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  if (al == 2) cudaLaunchKernelEx(&cfg, h3p_kernel<16>, p);
  if (al == 3) cudaLaunchKernelEx(&cfg, h3p_kernel<8>, p);
}
"""
H3_CPP = """
void attn_h3(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
             int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t al,
             double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt);
int64_t h3_clusters(int64_t al);
"""


def _n7_build_h3():
    xf = ["-DN1_MASK=0"] if N7_H3SLIM else []
    name = "okc_attn_fa_m68sh_" + _hl.md5((_J4_NAME + str(H3_FLAGS) + str(xf) + N7_SALT).encode()).hexdigest()[:16] + _N7_DBG
    t0 = _n7t.time()
    m = load_inline(name, cpp_sources=H3_CPP, cuda_sources=CUDA_SRC + H3_SRC, functions=["attn_h3", "h3_clusters"],
                    extra_cuda_cflags=list(_J7_KW["extra_cuda_cflags"]) + H3_FLAGS + xf, verbose=False)   # j7: own module
    _N7_TIMES["h"] = _n7t.time() - t0
    return m
# ==== L9 (fork l9): l5_kernel + host + g2m<8> copy in a third module ====
L5 = int(os.environ.get("OKC_L5", 1))          # fork l5/l9: verify full (g2<8>) as 1 CTA/SM with two chunk streams, own module
L5_AD = int(os.environ.get("OKC_L5_AD", 0))    # fork l5: tail adoption (measured: no gain)
L5_MAP = int(os.environ.get("OKC_L5_MAP", 0))  # fork l5: virtual CTA pairing per SM (0: ci, ci + grid; 1: 2 ci, 2 ci + 1)
L9K_FLAGS = [f"-DL5={L5}", f"-DL5_AD={L5_AD}", f"-DL5_MAP={L5_MAP}", f"-DS1_FL={S1_FL8}", f"-DS1_QP8={S1_QP8}"]   # fork s1 (l5: its own knob)
S8_POLY = int(os.environ.get("OKC_S8_POLY", 0))   # s8: exp column blocks (of 8) on the FMA pipe in l5's compute2 (module k only)
S8_PW = int(os.environ.get("OKC_S8_PW", 0))       # s8: consumer warpgroup mask with every exp on the FMA pipe
S8_RELU = int(os.environ.get("OKC_S8_RELU", 1))   # s8: clamp fused into the scale FMA (relu, offset 15)
S8_DEG = int(os.environ.get("OKC_S8_DEG", 3))     # s8: polynomial degree (3 or 2)
S8_ABL = int(os.environ.get("OKC_S8_ABL", 0))     # s8: ablation (wrong output): 1 = no 2^x at all
L9K_FLAGS += [f"-DS8_{k_}={v_}" for k_, v_ in (("POLY", S8_POLY), ("PW", S8_PW), ("RELU", S8_RELU), ("DEG", S8_DEG), ("ABL", S8_ABL))]
S8_EM = int(os.environ.get("OKC_S8_EM", 0))       # s8: unmasked exponent (one int op fewer per pair; RELU form only)
L9K_FLAGS += [f"-DS8_EM={S8_EM}"] if S8_EM else []
S8_VTA = int(os.environ.get("OKC_S8_VTA", 0))     # s8: pinned V-transpose offsets in l5's consumers
L9K_FLAGS += [f"-DS8_VTA={S8_VTA}"] if S8_VTA else []
S8_SCH = int(os.environ.get("OKC_S8_SCH", 1))     # s8: exps straight to e4m3 codes (Schraudolph) in l5's consumers
S8_SB = int(os.environ.get("OKC_S8_SB", -46))     # s8 (SCH): code bias, 1/100 codes
S8_C = int(os.environ.get("OKC_S8_C", 6))        # s8: P8_C override for module k (-1: the leader's 0)
S8_TH = int(os.environ.get("OKC_S8_TH", 2))      # s8: P8_TH override for module k (-1: the leader's 8); P <= 2^(TH + C) <= 448
L9K_FLAGS += T6_XF   # fork t6
L9K_FLAGS += E1_XF   # fork e1
X2_KN = {k_: int(os.environ.get("OKC_X2_" + k_, d_)) for k_, d_ in (("ST", 0), ("CH", 24), ("CHB", 17), ("MB", 9), ("ER", 0), ("CA", 0), ("EA", 1), ("FC", 1), ("DP", 0))}   # fork x2: g2m<8> knobs
L9K_FLAGS += [f"-DX2_{k_}={v_}" for k_, v_ in X2_KN.items() if v_ and (k_ not in ("CHB", "MB") or X2_KN["CH"])]
L9K_FLAGS += ([f"-DS8_SCH={S8_SCH}", f"-DS8_SB={S8_SB}"] if S8_SCH else []) + ([f"-DP8_C={S8_C}"] if S8_C >= 0 else []) + ([f"-DP8_TH={S8_TH}"] if S8_TH >= 0 else [])
L9K_FLAGS += _SG1_F["k"]   # sg1
L9K_SRC = r"""
// first tile's meta.y; own partial slot; end marker with nxt = -2 = "wait for another adopted visit or the terminal"). The
#define L5_VCI(s) (L5_MAP ? 2 * ci + (s) : ci + (s) * gx)
static_assert(G2_FL == 3 && G2_AHEAD == 2 && !G2_PROP && G2_CKT == 4, "l5 assumes the leader's g2 queue knobs");
#define S8_H3(op, a, b, c) ({ uint32_t r_; asm(op " %0, %1, %2, %3;" : "=r"(r_) : "r"(a), "r"(b), "r"(c)); r_; })
DEV uint32_t s8_sch(uint32_t s, uint32_t sl2h, uint32_t ncq) {
  const uint32_t y = S8_H3("fma.rn.relu.f16x2", s, sl2h, ncq);    // x + 7 + SB / 800 >= 0
  return S8_H3("fma.rn.f16x2", y, 0x48004800u, 0x64006400u);      // 1024 + round(8 y)
}
#define S8_NCP(mn) h2bc((float)P8_C + (S8_SCH ? 7.f + S8_SB / 800.f : (S8_RELU && !S8_ABL) ? 15.f : 0.f) - (mn))
template <int R> struct L5Cfg {
  using C = G2Cfg<8, R>;
  static constexpr int CS = (C::SMEM + 1023) & ~1023;
  static constexpr int SMEM = 2 * CS;
};
#define L5_MBW(bar, par) mb_waitp((bar), (par))
DEV void l5_st_meta(uint32_t a, int x, int y, int z, int w) {
  asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

#ifdef OKC_KDEBUG
#define L5ST(i, v) do { if (p.dbg) p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + (i)] = (v); } while (0)
#define L5H(f, v) do { if (p.dbg) p.dbg[65536 + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + (f)] = (v); } while (0)
#define L5T(s, gi, f, v) do { if (p.dbg && (gi) < 128) p.dbg[65536 + 8192 + (((size_t)(blockIdx.x * gridDim.y + blockIdx.y) * 2 + (s)) * 128 + (gi)) * 4 + (f)] = (v); } while (0)
#define L5DBG(...) __VA_ARGS__
#else
#define L5ST(i, v) do { } while (0)
#define L5DBG(...)
#endif
template <int R>
__global__ void __launch_bounds__(768, 1) l5_kernel(Params p) {
  using C = G2Cfg<8, R>;
  using LC = L5Cfg<R>;
  constexpr int CKT = G2_CKT, MAXS = G2_MAXS, PBB = C::PBB, L = 8, CS = LC::CS;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ci = blockIdx.x, grp = blockIdx.y, G2 = gridDim.y, B = p.B, gx = (int)gridDim.x;
  __shared__ int s_pre[121], s_bc[2];
  __shared__ volatile int s_pc[2][4];
  __shared__ volatile int s_nx[2][4];
  __shared__ volatile int s_ctl[4];
  __shared__ volatile int s_gko[8], s_op[8];
  const int nc = 2 * gx;
  auto nsp = [&](int x) -> int { return g2_nsplit(x, nc, B); };
  const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
  const uint32_t sm0 = smem_u32(smem);
  L5DBG(if (tid == 0) { unsigned smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_)); L5H(0, (long long)smid_); L5H(1, clock64()); L5H(2, gtime()); })
  int e0 = 0, e1 = 0, pend0 = 0;
  const int pq = warp - 16, ps = pq >> 2, pw = pq & 3;
  if (warp >= 16 && !S1_FL) {
    const int vci = L5_VCI(ps), b = vci % B, split = vci / B;
    const int* ptab = p.page_table + (size_t)b * p.pts;
    const int lim = p.pts * p.page;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int kq = split * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
      int r = 0;
      if (2 * (lane >> 4) + k < CKT && kq < lim) r = (p.page == 1) ? __ldg(ptab + kq) : __ldg(ptab + kq / p.page) * p.page + kq % p.page;
      if (k) e1 = r; else e0 = r;
    }
    if (pw == 0) pend0 = j2_atom_l0(p.cnt + G2_CH + b * G2 + grp);
    L5DBG(if (pw == 0 && lane == 0) { S1W(e0); L5H(8 + ps, gtime_m()); })
  }
  if (warp == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int bb = b0 + lane, nn = 0;
      if (bb < B) nn = p.seq_lens[bb];
      int x = nn;
      #pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o2); if (lane >= o2) x += y; }
      if (bb < B) s_pre[bb] = run + x - nn;
      run += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) s_pre[B] = run;
    L5DBG(if (lane == 0) { S1W(run); L5H(6, gtime_m()); })
  }
  if (tid < 8) { s_gko[tid] = -1; s_op[tid] = 0; }
  if (tid < 4) s_ctl[tid] = 0;
  if (tid == 0 && !S1_FL) {
    for (int s = 0; s < 2; ++s) {
      const uint32_t bb0 = sm0 + s * CS + C::BAR;
      for (int i = 0; i < R; ++i) { mb_init(bb0 + 8 * i, 129); mb_init(bb0 + 8 * (R + i), 8); }
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) { L5ST(0, gtime()); T6ST(0, gtime()); }
  X2X(if (tid == 0 && p.dbg) { unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 14] = sm_; })
  L5DBG(if (tid == 0) L5H(7, gtime_m());)
  if (G2_TRIG) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (warp >= 16) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const int s0 = __shfl_sync(0xffffffffu, ps, 0);
    auto sidx = [&]() -> int { return s0; };
    const int vci = L5_VCI(s0);
    int vb = vci % B;
    const int rs = lane >> 3, ch = lane & 7;
    const uint32_t o0 = pw * 2048 + rs * 128 + ((ch ^ rs) << 4);
    const uint8_t* kb = p.kc + grp * 128 + ch * 16;
    const uint8_t* vbp = p.vc + grp * 128 + ch * 16;
    constexpr int GM = 0x3fffffff;
    int gk = s0 << 30, vsplit = nsp(vb);
    const uint32_t own = sm0 + (uint32_t)s0 * (uint32_t)CS;
    int cA = vci / B, pend = pend0;
    auto marker = [&](uint32_t rr, int ix, int x, int y, int z, int w) {
      const int slot = ix % R;
      if (ix >= R) L5_MBW(rr + C::BAR + 8 * (R + slot), ((ix / R) - 1) & 1);
      if (pw == 0 && lane == 0) l5_st_meta(rr + C::META + 16 * slot, x, y, z, w);
      __syncwarp();
      fk_arrive(rr + C::BAR + 8 * slot);
      if (pw == 0 && lane == 0) fk_arrive(rr + C::BAR + 8 * slot);
    };
    auto scan = [&](const int s) {
      int nb2 = -1, c0 = 0;
      for (int att = 0; att < 2 && nb2 < 0; ++att) {
        int rem_l = 0, cand_l = 0;
        for (int d0 = 0; d0 < B; d0 += 32) {
          const int cand = d0 + lane;
          if (cand < B) {
            const int nn = s_pre[cand + 1] - s_pre[cand];
            const int r = (nn + CKT * TILE - 1) / (CKT * TILE) - nsp(cand) - *(volatile int*)(p.cnt + G2_CH + cand * G2 + grp);
            if (r > rem_l) { rem_l = r; cand_l = cand; }
          }
        }
        const int rmax = __reduce_max_sync(0xffffffffu, rem_l);
        if (rmax == 0) break;
        const unsigned msk = __ballot_sync(0xffffffffu, 2 * rem_l >= rmax);
        const int npos = __popc(msk);
        for (int j = 0; j < 4 && j < npos && nb2 < 0; ++j) {
          const int src = __fns(msk, 0, (L5_VCI(s) + j) % npos + 1);
          const int cd = __shfl_sync(0xffffffff, cand_l, src);
          int c = 0;
          if (lane == 0) c = atomicAdd(p.cnt + G2_CH + cd * G2 + grp, 1);
          c = __shfl_sync(0xffffffff, c, 0) + nsp(cd);
          const int nn = s_pre[cd + 1] - s_pre[cd];
          if (c < (nn + CKT * TILE - 1) / (CKT * TILE)) { nb2 = cd; c0 = c; }
        }
      }
      if (lane == 0) { s_nx[s][0] = nb2; s_nx[s][1] = c0; }
    };
    for (int visit = 0; ; ++visit) {
      const int n = s_pre[vb + 1] - s_pre[vb];
      const int start = __ldg(p.seq_lens + vb) - n;
      const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
      auto vbo = [&]() -> int { int x; asm volatile("mov.b32 %0, %1;" : "=r"(x) : "r"(vb)); return x; };
#define L5_CCNT (p.cnt + G2_CH + vbo() * G2 + grp)
#define L5_PTAB (p.page_table + (size_t)vbo() * p.pts)
      auto ldc = [&](int c, int k) -> int {
        const int kq = c * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
        int r = 0;
        if (c < nchunk && 2 * (lane >> 4) + k < CKT && kq < n) {
          const int pos = start + kq;
          const int* pt = L5_PTAB;
          if (p.page == 1) r = __ldg(pt + pos);
          else r = __ldg(pt + pos / p.page) * p.page + pos % p.page;
        }
        return r;
      };
      int units = 0, t = 0, cN = -1, f0 = 0, f1 = 0, rsn = 0;
      bool known = false;
      auto issue = [&](const uint32_t rb, const int gi, const int tt) {
        const int esel = (tt & 1) ? e1 : e0, ebase = 16 * (tt >> 1);
        const int tb = cA * (CKT * TILE) + tt * TILE;
        const int nv = min(TILE, n - tb) - pw * 16;
        const int slot = gi % R;
        if (gi >= R) L5_MBW(rb + C::BAR + 8 * (R + slot), ((gi / R) - 1) & 1);
        const uint32_t sb = rb + slot * 2 * C::TB;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const bool ok = 4 * q + rs < nv;
          const int rv = __shfl_sync(0xffffffff, esel, ebase + 4 * q + rs);
          const int r = ok ? rv : 0;
          const uint32_t sz = ok ? 16u : 0u;
          const uint32_t d = sb + ((q & 1) ? (o0 ^ 64u) : o0) + q * 512;
          cp16z(d, kb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
          cp16z(d + C::TB, vbp + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
        }
        cp_mb_arrive(rb + C::BAR + 8 * slot);
        if (pw == 0 && lane == 0) { l5_st_meta(rb + C::META + 16 * slot, tb, vb, 0, 0); fk_arrive(rb + C::BAR + 8 * slot); L5DBG(L5T(s0, gi, 0, gtime_m());) }
      };
      auto resolve = [&]() {
        const int s = sidx();
        if (pw == 0 && lane == 0) s_pc[s][rsn & 1] = (pend + vsplit) | ((L5_AD && s_ctl[0] != 0) ? (1 << 30) : 0);
        fk_nbar(7 + s, 128);
        cN = s_pc[s][rsn & 1]; known = true;
        ++rsn;
        const int cn = cN & GM;
        if (cn < nchunk) {
          if (pw == 0) pend = j2_atom_l0(L5_CCNT);
          f0 = ldc(cn, 0); f1 = ldc(cn, 1);
        }
      };
      while (cA < nchunk) {
        const int ntc = min(CKT, (n - cA * (CKT * TILE) + TILE - 1) / TILE);
        if (t == 0) ++units;
        if (!known && t == max(0, ntc - 3)) resolve();
        issue(sm0 + (uint32_t)(gk >> 30) * (uint32_t)CS, gk & GM, t);
        ++gk;
        if (t + 1 == ntc) {
          const int cn = cN & GM;
          cA = cn < nchunk ? cn : nchunk; e0 = f0; e1 = f1; t = 0; known = false;
          if (L5_AD && (cN >> 30) != 0 && cA < nchunk) {
            const int me = s0 * 4 + pw;
            const int gn = __shfl_sync(0xffffffffu, s_gko[me], 0);
            s_gko[me] = gk;
            s_op[me] = 1;
            gk = gn;
#ifdef OKC_KDEBUG
            if (pw == 0 && lane == 0 && (gk >> 30) != s0) { p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 5 + s0] += 1; }
#endif
          }
        } else ++t;
      }
      if (L5_AD && (gk >> 30) != s0) {
        const int me = s0 * 4 + pw;
        const int gn = __shfl_sync(0xffffffffu, s_gko[me], 0);
        if (lane == 0) s_gko[me] = gk;
        gk = gn;
      }
      const int s = sidx(), me = s * 4 + pw;
      const uint32_t oth = sm0 + (uint32_t)(s ^ 1) * (uint32_t)CS;
      __syncwarp();
      const bool op = L5_AD && s_op[me];
      int npi = 0, npi2 = 0;
      if (pw == 0 && lane == 0) {
        if (op) npi2 = atomicAdd(p.cnt + G2_NP + vb * G2 + grp, 1);
        if (units > 0 || visit == 0) npi = atomicAdd(p.cnt + G2_NP + vb * G2 + grp, 1);
      }
      if (pw == 0) scan(s);
      if (L5_AD && pw == 0 && lane == 0 && s_nx[s][0] < 0) {
        s_ctl[1 + s] = (gk & GM) + 1;
        for (int w = 0; w < 4; ++w) s_gko[(s ^ 1) * 4 + w] = (s << 30) | ((gk & GM) + 1);
        __threadfence_block();
        s_nx[s][2] = atomicAdd((int*)&s_ctl[0], 1);
      }
      if (pw == 0 && lane == 0 && s_nx[s][0] < 0) { L5ST(1 + s, gtime()); L5ST(7 + s, s_nx[s][2]); T6ST(2 + s, gtime()); }
      fk_nbar(7 + s, 128);
      const int nb2 = s_nx[s][0];
      const int ford = L5_AD ? s_nx[s][2] : 1;
      cA = s_nx[s][1];
      if (nb2 >= 0) {
        const int n2 = s_pre[nb2 + 1] - s_pre[nb2];
        const int st2 = __ldg(p.seq_lens + nb2) - n2;
        const int* pt2 = p.page_table + (size_t)nb2 * p.pts;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int kq = cA * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
          int r = 0;
          if (2 * (lane >> 4) + k < CKT && kq < n2) { const int pos = st2 + kq; r = (p.page == 1) ? __ldg(pt2 + pos) : __ldg(pt2 + pos / p.page) * p.page + pos % p.page; }
          if (k) e1 = r; else e0 = r;
        }
        if (pw == 0 && lane == 0) pend = atomicAdd(p.cnt + G2_CH + nb2 * G2 + grp, 1);
      }
      marker(own, gk & GM, -1, units, nb2 >= 0 ? nb2 : ((L5_AD && ford == 0) ? -2 : -1), npi);
      ++gk;
      if (op) {
        const int go = s_gko[me];
        marker(oth, go & GM, -1, 0, -2, npi2);
        __syncwarp();
        if (lane == 0) { s_gko[me] = go + 1; s_op[me] = 0; }
      }
      if (L5_AD && nb2 < 0 && ford == 1) {
        __syncwarp();
        marker(oth, s_gko[me] & GM, -2, 0, -1, 0);
      }
      fk_nbar(7 + s, 128);
      if (nb2 < 0) break;
      vb = nb2; vsplit = nsp(vb);
    }
#undef L5_CCNT
#undef L5_PTAB
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
#define S8_EXB(sx, nn) do { sx[nn][0] = s8_sch(sx[nn][0], sl2h, ncp0); sx[nn][1] = s8_sch(sx[nn][1], sl2h, ncp1); } while (0)
#define S8_PK(w0, w1) __byte_perm((w0), (w1), 0x6420)
  const int g = lane >> 2, t = lane & 3;
  const int cwf = __shfl_sync(0xffffffffu, warp, 0);
  const int team = cwf >> 3, cw = cwf & 7, ttid = tid & 255;
  const int TBR = 1 + team, WBR = 3 + 2 * team + (cw >> 2);
  uint8_t* rgn = smem + team * CS;
  const uint32_t bar0 = sm0 + team * CS + C::BAR;
  const int4* meta = (const int4*)(rgn + C::META);
  const int vci = L5_VCI(team), b = vci % B, split = vci / B, nsplit = nsp(b);
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
  uint8_t* qs = rgn + C::Q;
  uint8_t* nt_s = rgn + C::NEW;
  int kc = 0;
  int vb = b;
  const int h_w = cw >> 2, mt = cw & 3;
  uint8_t* vt = rgn + C::VT;
  const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
  const uint32_t sl2h = h2bc(sl2);
  const uint32_t dlo_k = ((smem_u32(rgn + C::RING) + h_w * 64) & 0x3FFFF) >> 4 | 0x10000u;
  for (int i = ttid; i < 512; i += 256) *(uint32_t*)(vt + (i >> 8) * P8_VTH + 8192 + (i & 255) * 4) = 0x38383838u;
  const uint32_t dlo_v8 = ((smem_u32(vt) + h_w * P8_VTH) & 0x3FFFF) >> 4 | 0x10000u;
#define L5_VDESC8(kk) DMK(dlo_v8 + (kk) * 2u)
  const uint32_t vx_loff = (uint32_t)((16 * ((lane >> 3) >> 1) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + (((h_w * 4 + (cw & 3)) ^ (lane & 7)) << 4));
  const uint32_t vx_st0 = smem_u32(vt + h_w * P8_VTH) + (uint32_t)((16 * (cw & 3) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4));
#define S8_LOFF vx_loff
#define S8_ST0 vx_st0
  const uint32_t dqa = (smem_u32(qs + h_w * C::QH) & 0x3FFFF) >> 4 | 0x10000u;
#define L5_QDESC(off) (((uint64_t)0x80000020u << 32) | (dqa + (off)))
  for (int visit = 0; ; ++visit) {
    const bool is_last = visit == 0 && split == nsplit - 1;
    const int n = s_pre[vb + 1] - s_pre[vb];
    const int seq = __ldg(p.seq_lens + vb);
    const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
    {
      constexpr int QR = 16 * L, XK = 5;
      const int nrows = QR + (is_last ? 4 * L : 0);
      uint4 xra[XK];
      #pragma unroll
      for (int kx = 0; kx < XK; ++kx) {
        const int r = (ttid + kx * 256) >> 3, c8 = ttid & 7;
        xra[kx] = make_uint4(0, 0, 0, 0);
        if (r < nrows) {
          int j, col;
          if (r < QR) { j = r >> 4; col = (grp * 16 + (r & 15)) * 64; }
          else { int rr = r - QR; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (grp * 2 + (rr & 1)) * 64; }
          xra[kx] = __ldg((const uint4*)(p.qkv + (size_t)(vb * L + j) * qkvW + col + 8 * c8));
        }
      }
      #pragma unroll
      for (int kx = 0; kx < XK; ++kx) {
        const int r = (ttid + kx * 256) >> 3, c8 = ttid & 7;
        const uint4 xr = xra[kx];
        float x[8];
        const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
        #pragma unroll
        for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
        float ss = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
        ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
        if (r < nrows) {
          int j, kind, hl;
          if (r < QR) { j = r >> 4; kind = 0; hl = r & 15; } else { int rr = r - QR; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hl = rr & 1; }
          if (kind < 2) {
            float rsq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            #pragma unroll
            for (int q = 0; q < 8; ++q) x[q] *= rsq;
          }
          if (kind == 0) {
            const int qm = j * 8 + (hl & 7);
            *(uint2*)(qs + (hl >> 3) * C::QH + qm * 64 + ((((c8 >> 1) ^ ((qm >> 1) & 3))) << 4) + (c8 & 1) * 8) =
              make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
          } else {
            float sc = 1.f / (kind == 1 ? kscale : vscale);
            uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
            uint8_t* dst = nt_s + (kind == 2 ? C::NEWV : 0);
            const int byte = hl * 64 + 8 * c8;
            *(uint2*)(dst + swz(j, byte >> 4) + (byte & 15)) = v;
            const int64_t crow = __ldg(p.cache_loc + vb * L + j);
            *(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + hl) * 64 + 8 * c8) = v;
          }
        }
      }
    }
    (void)seq;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    fk_nbar(TBR, 256);
    L5DBG(if (ttid == 0 && visit == 0) L5H(14 + team, gtime_m());)
    int units = 0, nxt = -1, npi = 0;
    float o[9][4];
    #pragma unroll
    for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f;
    uint32_t nm0 = 0x7b537b53u, nm1 = 0x7b537b53u;
    uint32_t nc0 = nm0, nc1 = nm1;
    uint32_t ncp0 = nm0, ncp1 = nm1;
    const bool s8w = (S8_PW >> (cwf >> 2)) & 1;
    auto mask_t = [&](uint32_t (&sh)[8][2], int ntk, bool newtile) {
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = nn * 8 + 2 * t;
          const int jr = e ? jr1 : jr0;
          const bool ok0 = newtile ? (r < L && r <= jr) : (r < ntk);
          const bool ok1 = newtile ? (r + 1 < L && r + 1 <= jr) : (r + 1 < ntk);
          sh[nn][e] = (ok0 ? (sh[nn][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][e] & 0xffff0000u) : 0xfc000000u);
        }
      }
    };
    auto compute2 = [&](const uint8_t* skA, const uint8_t* svA, int ntkA, const uint8_t* skB, const uint8_t* svB, int ntkB,
                        bool hb, bool newtile, uint32_t relA, uint32_t relB) {
      uint32_t sa[8][2], sb[8][2];
      const uint32_t dkA = dlo_k + ((uint32_t)(skA - rgn) >> 4), dkB = dlo_k + ((uint32_t)(skB - rgn) >> 4);
      {
        const uint32_t a0 = smem_u32(svA) + S8_LOFF, b0 = smem_u32(svB) + S8_LOFF;
        #pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
          uint32_t r0, r1, r2, r3;
          ldsm4t((pp < 2 ? a0 : b0) + (pp & 1) * 4096, r0, r1, r2, r3);
          if (newtile) { if (pp) r0 = 0u; r1 = r2 = r3 = 0u; }
          stsm4(S8_ST0 ^ (uint32_t)(pp << 5), __byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
      wg_fence();
      wg_m64n64k32_e4m3_hss0(sa, L5_QDESC(0), DMK(dkA));
      wg_m64n64k32_e4m3_hss(sa, L5_QDESC(2), DMK(dkA + 2), 1);
      wg_m64n64k32_e4m3_hss0(sb, L5_QDESC(0), DMK(dkB));
      wg_m64n64k32_e4m3_hss(sb, L5_QDESC(2), DMK(dkB + 2), 1);
      wg_commit();
      fk_nbar(WBR, 128);
      wg_wait0();
      if (!newtile) {
        __syncwarp();
        asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(relA) : "memory");
        if (hb) asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(relB) : "memory");
      }
      if (min(ntkA, ntkB) < TILE) {
        if (ntkA < TILE) mask_t(sa, ntkA, newtile);
        if (ntkB < TILE) mask_t(sb, ntkB, false);
      }
      {
        uint32_t xa0 = sa[0][0], xa1 = sa[0][1], xb0 = sb[0][0], xb1 = sb[0][1];
        #pragma unroll
        for (int nn = 1; nn < 8; ++nn) { xa0 = hmax2u(xa0, sa[nn][0]); xa1 = hmax2u(xa1, sa[nn][1]); xb0 = hmax2u(xb0, sb[nn][0]); xb1 = hmax2u(xb1, sb[nn][1]); }
        const uint32_t x0 = hmax2u(xa0, xb0), x1 = hmax2u(xa1, xb1);
        const uint32_t ym = hmax2u(hfma2u(x0, sl2h, nm0), hfma2u(x1, sl2h, nm1));
        const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
        if (__any_sync(0xffffffff, !(hmf <= (float)P8_TH))) {
          float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
          float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
          mx0 *= sl2; mx1 *= sl2;
          const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
          const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
          m0 = mn0; m1 = mn1;
          nm0 = h2bc(-mn0); nm1 = h2bc(-mn1);
          nc0 = h2bc((float)P8_C - mn0); nc1 = h2bc((float)P8_C - mn1);
          ncp0 = S8_NCP(mn0); ncp1 = S8_NCP(mn1);
          #pragma unroll
          for (int i = 0; i < 9; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
        }
        #pragma unroll
        for (int nn = 0; nn < 8; ++nn) { S8_EXB(sa, nn); }
      }
      {
        uint32_t q8[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          q8[kk][0] = S8_PK(sa[4 * kk][0], sa[4 * kk + 1][0]); q8[kk][1] = S8_PK(sa[4 * kk][1], sa[4 * kk + 1][1]);
          q8[kk][2] = S8_PK(sa[4 * kk + 2][0], sa[4 * kk + 3][0]); q8[kk][3] = S8_PK(sa[4 * kk + 2][1], sa[4 * kk + 3][1]);
        }
        wg_fence();
        wg_m64n72k32_e4m3_rs(o, q8[0], L5_VDESC8(0));
        wg_m64n72k32_e4m3_rs(o, q8[1], L5_VDESC8(1));
        wg_commit();
      }
      #pragma unroll
      for (int nn = 0; nn < 8; ++nn) { S8_EXB(sb, nn); }
      {
        uint32_t q8[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          q8[kk][0] = S8_PK(sb[4 * kk][0], sb[4 * kk + 1][0]); q8[kk][1] = S8_PK(sb[4 * kk][1], sb[4 * kk + 1][1]);
          q8[kk][2] = S8_PK(sb[4 * kk + 2][0], sb[4 * kk + 3][0]); q8[kk][3] = S8_PK(sb[4 * kk + 2][1], sb[4 * kk + 3][1]);
        }
        wg_fence();
        wg_m64n72k32_e4m3_rs(o, q8[0], L5_VDESC8(2));
        wg_m64n72k32_e4m3_rs(o, q8[1], L5_VDESC8(3));
        wg_commit();
      }
      wg_wait0();
    };
    constexpr bool KCX = (R & (R - 1)) == 0 && R <= 8;
    constexpr int LRX = (R == 4 ? 2 : R == 8 ? 3 : R == 2 ? 1 : 0);
    for (;;) {
      const int slotA = KCX ? (kc & (R - 1)) : (kc % R);
      mb_waitp(bar0 + 8 * slotA, (KCX ? (kc >> LRX) : (kc / R)) & 1);
      L5DBG(if (ttid == 0) L5T(team, kc, 1, gtime_m());)
      const int4 mdA = meta[slotA];
      if (mdA.x < 0) {
        ++kc; if (!L5_AD) units = mdA.y; nxt = mdA.z; npi = mdA.w;
        __syncwarp();
        if (lane == 0) fk_arrive(bar0 + 8 * (R + slotA));
        break;
      }
      const int slotB = KCX ? ((kc + 1) & (R - 1)) : ((kc + 1) % R);
      mb_waitp(bar0 + 8 * slotB, (KCX ? ((kc + 1) >> LRX) : ((kc + 1) / R)) & 1);
      L5DBG(if (ttid == 0) L5T(team, kc + 1, 1, gtime_m());)
      const int4 mdB = meta[slotB];
      const bool hb = mdB.x >= 0;
      kc += hb ? 2 : 1;
      if (L5_AD) units += ((mdA.x & (CKT * TILE - 1)) == 0) + (hb && (mdB.x & (CKT * TILE - 1)) == 0);
      const uint8_t* skA = rgn + C::RING + slotA * 2 * C::TB;
      const uint8_t* skB = hb ? rgn + C::RING + slotB * 2 * C::TB : skA;
      compute2(skA, skA + C::TB, min(TILE, n - mdA.x), skB, skB + C::TB, hb ? min(TILE, n - mdB.x) : 0, hb, false,
               bar0 + 8 * (R + slotA), hb ? bar0 + 8 * (R + slotB) : 0u);
    }
    if (is_last) { compute2(nt_s, nt_s + C::NEWV, 8, nt_s, nt_s + C::NEWV, 0, false, true, 0u, 0u); ++units; }
    T6X(const long long t6f = gtime();)
    if (units > 0 || visit == 0) {
      uint8_t* wsb = (uint8_t*)p.ws + (size_t)(vb * G2 + grp) * MAXS * PBB;
      fk_nbar(TBR, 256);
      uint8_t* blob = wsb + (size_t)npi * PBB;
      {
        const float l0 = o[8][0], l1 = o[8][2];
        const float i0 = l0 > 0.f ? ((SG1_L5 & 1) ? s4_rcp(l0) : 1.f / l0) : 0.f, i1 = l1 > 0.f ? ((SG1_L5 & 1) ? s4_rcp(l1) : 1.f / l1) : 0.f;   // sg1 L5
        const int r0 = h_w * 64 + mt * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int D = 0; D < 4; ++D) {
          T6_STU2((uint2*)(blob + r0 * 128 + (16 * D + 4 * t) * 2), make_uint2(h2pack(o[2 * D][0] * i0, o[2 * D + 1][0] * i0), h2pack(o[2 * D][1] * i0, o[2 * D + 1][1] * i0)));
          T6_STU2((uint2*)(blob + r1 * 128 + (16 * D + 4 * t) * 2), make_uint2(h2pack(o[2 * D][2] * i1, o[2 * D + 1][2] * i1), h2pack(o[2 * D][3] * i1, o[2 * D + 1][3] * i1)));
        }
        if (t == 0) { T6_STF2((float2*)(blob + 128 * 128 + r0 * 8), make_float2(m0, l0)); T6_STF2((float2*)(blob + 128 * 128 + r1 * 8), make_float2(m1, l1)); }
      }
      fk_nbar(TBR, 256);
      if (ttid == 0) T6_RED(p.cnt + G2_DONE + vb * G2 + grp, (uint32_t)units + (visit == 0 ? 1u : 0u) + (is_last ? 0x8000u - (uint32_t)(nchunk + 1 + nsplit) : 0u) + (1u << 16));
    }
    T6X(if (nxt < 0 && ttid == 0) { T6ST(4 + team, t6f); T6ST(6 + team, gtime()); })
    fk_nbar(TBR, 256);
    if (L5_AD && nxt == -2) {
      const int slot = KCX ? (kc & (R - 1)) : (kc % R);
      mb_waitp(bar0 + 8 * slot, (KCX ? (kc >> LRX) : (kc / R)) & 1);
      const int4 md = meta[slot];
      if (md.x >= 0) nxt = md.y;
      else {
        nxt = -1; ++kc;
        __syncwarp();
        if (lane == 0) fk_arrive(bar0 + 8 * (R + slot));
      }
    }
    if (nxt < 0) break;
    vb = nxt;
  }
  if (ttid == 0) L5ST(3 + team, gtime());
  T6X(if (ttid == 0) T6ST(10 + team, gtime());)
  if (ttid == 0) {
    __threadfence();
    s_bc[team] = atomicAdd(p.cnt + G2_GT, 1) == 2 * gx * G2 - 1;
  }
  fk_nbar(TBR, 256);
  if (s_bc[team]) {
    for (int i = ttid; i < B * G2; i += 256) p.cnt[G2_CH + i] = 0;
    if (ttid == 0) p.cnt[G2_GT] = 0;
  }
}
#undef L5_VDESC8
#undef L5ST
#undef L5_QDESC

namespace {
template <int R>
void l5_launch(Params p, int B, int HKV, int nc, int msm) {
  using C = G2Cfg<8>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(l5_kernel<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, L5Cfg<R>::SMEM); init = true; }
  static int initm = 0;
  if (msm > initm) {
    cudaFuncSetAttribute(g2m_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, msm);
    cudaFuncSetAttribute(g2m_kernel<8, 0, X2_CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, msm);
    initm = msm;
  }
  l5_kernel<R><<<dim3((nc + 1) / 2, HKV / 2), 768, L5Cfg<R>::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  { cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "l5_kernel launch: ", cudaGetErrorString(e)); }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * (HKV / 2) * (C::ROWS / I3_G2M_W8)); cfg.blockDim = dim3(32 * I3_G2M_W8 + ((T6_PM == 2 || T6_PM == 3) ? 32 : 0)); cfg.dynamicSmemBytes = msm > 0 ? msm : 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  if (B >= X2_CHB) { cudaError_t e = cudaLaunchKernelEx(&cfg, g2m_kernel<8, 0, X2_CH>, p); TORCH_CHECK(e == cudaSuccess, "g2m_kernel launch: ", cudaGetErrorString(e)); }
  else
  { cudaError_t e = cudaLaunchKernelEx(&cfg, g2m_kernel<8>, p); TORCH_CHECK(e == cudaSuccess, "g2m_kernel launch: ", cudaGetErrorString(e)); }
}
}
void attn_l9k(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
              int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t nc,
              double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt,
              int64_t msm1, int64_t msm8, int64_t mns, int64_t mmode) {
  TORCH_CHECK(L == 8, "attn_l9k: q=8 only");
  Params p;
  memset(&p, 0, sizeof(p));
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
  p.inv_freq = nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr(); p.ws = ws.data_ptr<float>(); p.cnt = cnt.data_ptr<int>();
  p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = 0; p.pts = pt.size(1);
  p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = L; p.minch = 4; p.minch2 = nc;
  p.amode = (int)mns; p.spn = (int)mmode;
  const int jr8b = (int)((mmode >> 16) & 0xff);
  if (B < jr8b) l5_launch<J3_R8LO>(p, B, HKV, nc, (int)msm8);
  else l5_launch<G2_R8>(p, B, HKV, nc, (int)msm8);
}
int64_t l9k_smem(int64_t lo) { return lo ? L5Cfg<J3_R8LO>::SMEM : L5Cfg<G2_R8>::SMEM; }
"""
L9K_CPP = """
void attn_l9k(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
              int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t nc,
              double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt,
              int64_t msm1, int64_t msm8, int64_t mns, int64_t mmode);
int64_t l9k_smem(int64_t lo);
"""


def _n7_build_l9k():
    xf = ["-DN1_MASK=0"] if N7_KSLIM else []
    name = "okc_attn_fa_m68sk_" + _hl.md5((_J4_NAME + str(L9K_FLAGS) + str(xf) + N7_SALT).encode()).hexdigest()[:16] + _N7_DBG
    t0 = _n7t.time()
    m = load_inline(name, cpp_sources=L9K_CPP, cuda_sources=CUDA_SRC + L9K_SRC, functions=["attn_l9k", "l9k_smem"],
                    extra_cuda_cflags=list(_J7_KW["extra_cuda_cflags"]) + L9K_FLAGS + xf, verbose=False)   # l9: own module
    _N7_TIMES["k"] = _n7t.time() - t0
    return m


from concurrent.futures import ThreadPoolExecutor as _N7Pool
with _N7Pool(N7_POOL or (len(_N7_GROUPS) + 1 + (1 if L5 else 0))) as _ex:   # submitted h3p, l9k, then c, d, a, b
    _fh3 = _ex.submit(_n7_build_h3)
    _fk = _ex.submit(_n7_build_l9k) if L5 else None
    _fg = {g: _ex.submit(_n7_build, g) for g in sorted(_N7_GROUPS, key=lambda g: ("c" not in g, "d" not in g, g))}
    _N7_MODS = {g: f.result() for g, f in _fg.items()}
    _mod_h3 = _fh3.result()
    _mod_l9k = _fk.result() if _fk is not None else None
_N7 = {x: _N7_MODS[g] for g in _N7_GROUPS for x in g}
_mA, _mB, _mC, _mD = _N7["a"], _N7["b"], _N7["c"], _N7["d"]
_mod = _mD
print(f"n7 prepare: layout {N7_LAYOUT} h3slim {N7_H3SLIM} kslim {N7_KSLIM}: total {_n7t.time() - _N7_T0:.1f} s; per module " +
      ", ".join(f"{k} {v:.1f} s" for k, v in _N7_TIMES.items()), flush=True)
# ==== L9 END ====

if I3_PRE == 1:
    _mA.sl1_clusters(16, 8)
_CNT = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")
_EMPTY = torch.empty(0, dtype=torch.float32, device="cuda")
_EMPTY_I = torch.empty(0, dtype=torch.int32, device="cuda")   # t2
_CNT_T2 = torch.zeros(32 * 64, dtype=torch.int32, device="cuda")   # t2 NC: arrival counter per (request, head), B * 2 <= 32
_EMPTYI = torch.empty(0, dtype=torch.int32, device="cuda")
_INVF = {}
DBG = []  # set DBG[:] = [int64 tensor] to record phase stamps
_WS = {}
SMS = torch.cuda.get_device_properties(0).multi_processor_count
import os
CTAS_PER_SM = {1: _mD.occ(1), 8: _mD.occ(8)}
print('sk8b clusters', {cl: _mD.sk8b_clusters(cl) for cl in (4, 8, 16)})
print('sk clusters', {cl: _mD.sk_clusters(cl, 2048 // cl // 64) for cl in (4, 8, 16)}, 'sk1<8> maxt4', {cl: _mD.sk_clusters8(cl, 4) for cl in (4, 8, 16)}, 'sk8', {cl: _mD.sk8_clusters(cl, 2048 // cl // 64) for cl in (4, 8, 16)})
print('sl1 clusters', {(cl, nw): (_mB if nw == 4 else _mA).sl1_clusters(cl, nw) for cl, nw in ((16, 4), (8, 8))})
print('occupancy', CTAS_PER_SM)
print('h3 clusters', {'ph': _mod_h3.h3_clusters(2), 'ph8': _mod_h3.h3_clusters(3), 'bh': _mod_h3.h3_clusters(4)})
if _mod_l9k is not None:
    print('l9k smem', {'lo': _mod_l9k.l9k_smem(1), 'hi': _mod_l9k.l9k_smem(0)})
G2 = int(os.environ.get("OKC_G2", 1))            # fork g2: persistent producer/consumer kernel for full layers at B >= G2_MINB
G2_MINB = int(os.environ.get("OKC_G2_MINB", 16))
G2_NC = int(os.environ.get("OKC_G2_NC", 264))     # CTAs per 132 SMs per kv pair
_CNT2 = torch.zeros(8192, dtype=torch.int32, device="cuda")
print('g2 smem', {L: _mC.g2_smem(L) for L in (1, 8)})
MINCH = {1: int(os.environ.get("OKC_MINCH1", 128)), 8: int(os.environ.get("OKC_MINCH8", 128))}
SK = int(os.environ.get("OKC_SK", 1))
SL1 = int(os.environ.get("OKC_SL1", 1))
SL1_CL = int(os.environ.get("OKC_SL1_CL", 0))
SL4_NW8MAXB = int(os.environ.get("OKC_SL4_NW8MAXB", 1))
OVERSUB = int(os.environ.get("OKC_OVERSUB", 1))
SK1F = int(os.environ.get("OKC_SK1F", 1))
SK1F_BH = int(os.environ.get("OKC_SK1F_BH", 4))
SK1F_CL = int(os.environ.get("OKC_SK1F_CL", 16))
SK1F_SEPM = int(os.environ.get("OKC_SK1F_SEPM", 0))   # g4 bench 5 (early sk8bm launch): 16.5 vs 13.3 us, off   # fork b1g: sk1f without clusters + separate merge kernel
SK1F_CLUSTERS = int(os.environ.get("OKC_SK1F_CLUSTERS", 14))
SK8 = int(os.environ.get("OKC_SK8", 1))
SK8_CL = int(os.environ.get("OKC_SK8_CL", 0))
SK8_PUSHMAX = int(os.environ.get("OKC_SK8_PUSHMAX", 8))     # push-merge (st.shared::cluster) up to this cluster size
SK8_NWG = int(os.environ.get("OKC_SK8_NWG", 0))             # sliding verify: warpgroups (tile streams) per sk8 CTA, 0 = auto
SK8_NWG_MAXB = int(os.environ.get("OKC_SK8_NWG_MAXB", 4))
SK8_NWG16 = int(os.environ.get("OKC_SK8_NWG16", 4))   # vs3: 4 warpgroups with clusters of 3
SK8_CL16 = int(os.environ.get("OKC_SK8_CL16", 3))    # vs3: clusters of 3 (32 x 4 do not fit 1 CTA/SM: doubled SMs straggle)
SK8_NWG32 = int(os.environ.get("OKC_SK8_NWG32", 4))
SK8_CL32 = int(os.environ.get("OKC_SK8_CL32", 2))
SK8_ATOMIC = int(os.environ.get("OKC_SK8_ATOMIC", 0))
FK8_SLIDE = int(os.environ.get("OKC_FK8_SLIDE", 0))
FK8_SLIDE_MINB = int(os.environ.get("OKC_FK8_SLIDE_MINB", 16))
FK8_SLIDE_CKT = int(os.environ.get("OKC_FK8_SLIDE_CKT", 0))
FK8 = int(os.environ.get("OKC_FK8", 1))
FK8B = int(os.environ.get("OKC_FK8B", 1))
FK8B_MINB = int(os.environ.get("OKC_FK8B_MINB", 16))
FK8P = int(os.environ.get("OKC_FK8P", 1))   # fork M: producer-warp variant of fk8b
FK8P_NC = int(os.environ.get("OKC_FK8P_NC", 264))   # fork vf2: fk8p CTAs per 132 SMs per kv pair (0: old rule)
FK8_OCC = int(os.environ.get("OKC_FK8_OCC", 4))
SK8B = int(os.environ.get("OKC_SK8B", 1))
SK8B_BH = int(os.environ.get("OKC_SK8B_BH", 4))
SK8B_CL = int(os.environ.get("OKC_SK8B_CL", 16))
SK8B_SEPM = int(os.environ.get("OKC_SK8B_SEPM", 1))   # fork b1g: sk8b without clusters + separate merge kernel
SK8B_CLUSTERS = int(os.environ.get("OKC_SK8B_CLUSTERS", 14))
SK8_FULL_BH = int(os.environ.get("OKC_SK8_FULL_BH", 4))
SK8_CLUSTERS = int(os.environ.get("OKC_SK8_CLUSTERS", 60))
SK_NW = int(os.environ.get("OKC_SK_NW", 0))
SK_CL = int(os.environ.get("OKC_SK_CL", 0))
FLATMIN = int(os.environ.get("OKC_FLATMIN", 10**9))
A1_FLAT = int(os.environ.get("OKC_A1_FLAT", 2))      # decode full (attn_kernel<1>): 1 flat partition, 2 per-request
A1_WSLOT = int(os.environ.get("OKC_A1_WSLOT", 1))    # ... weighted by dispatch slot (3 CTAs/SM)
A1_CONT = int(os.environ.get("OKC_A1_CONT", 1))      # decode full: af1c (flat partition, one tile stream across requests) + af1m
A1_CWSLOT = int(os.environ.get("OKC_A1_CWSLOT", 1))  # ... af1c slot weights A1_CW1/A1_CW2 (0: uniform flat ranges)
_TAB = {}


def _flatarg(L, nmax, nctas):
    if L != 1 or not A1_FLAT:
        return int(nmax >= FLATMIN * nctas)
    ws_ = A1_CWSLOT if A1_CONT else A1_WSLOT
    spn = SMS if (ws_ and CTAS_PER_SM[1] == 3 and nctas == 3 * SMS) else 0
    return (A1_FLAT if A1_FLAT == 1 else 0) | (spn << 8) | (2 if A1_CONT else 0)
MAXSPL = {1: int(os.environ.get("OKC_MAXSPL1", 1000)), 8: int(os.environ.get("OKC_MAXSPL8", 1000))}


def _tab(L, window, B, hkv):
    if L != 1 or window or not A1_CONT:
        return _EMPTYI
    t = _TAB.get((B, hkv))
    if t is None:
        t = _TAB[(B, hkv)] = torch.zeros(B * (hkv // 2) * 2, dtype=torch.int32, device="cuda")
    return t


_WSF = {}


def _wsf(L, window, B, hkv):
    """Flat-merge workspace for af1c: zero at allocation, re-zeroed by each request's last arriver."""
    if L != 1 or window or not A1_CONT or not A1_FLATM:
        return _EMPTY
    t = _WSF.get((B, hkv))
    if t is None:
        t = _WSF[(B, hkv)] = torch.zeros(B * (hkv // 2) * A1_NC * 16 * 65 + 64, dtype=torch.float32, device="cuda")
    return t


def _invf(theta):
    t = _INVF.get(theta)
    if t is None:
        t = _INVF[theta] = (1.0 / (theta ** (torch.arange(0, 64, 2, device="cuda").float() / 64))).contiguous()
    return t


def _j4_tiles(pts):   # fork j4: most 64-token tiles any CTA's range holds (capacity + the 64-token virtual tail, J4_SPL units)
    t = (pts + 64 + J4_SPL - 1) // J4_SPL
    return ((t + SMS - 1) // SMS * J4_SPL + 63) // 64


def _l3_tiles(pts):   # fork l3: most 64-token tiles any CTA's range holds (byte-balanced L3_GR units of capacity + L3_NEWX)
    t = (pts + L3_NEWX + L3_GR - 1) // L3_GR
    return ((t + SMS - 1) // SMS * L3_GR + 63) // 64


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    assert B <= 120 and L in (1, 8) and hkv % 2 == 0 and cfg["head_dim"] == 64 and hq == 8 * hkv
    pt = data["page_table"]
    window = cfg["window"]
    maxlen = pt.shape[1] * page
    nmax = B * (min(window, maxlen) if window else maxlen)
    osub = OVERSUB if (L == 1 and not window and B >= 8) else 1
    nctas = max(1, min(SMS * CTAS_PER_SM[L] * osub, B * MAXSPL[L], -(-nmax // MINCH[L])))
    if L == 8 and J4 and not window and B == 1 and hkv == 2 and page == 1 and _j4_tiles(pt.shape[1]) <= J4_MAXT:
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")   # fork j4
        wkey = ("j4", SMS)
        wsj = _WS.get(wkey)
        if wsj is None:
            wsj = _WS[wkey] = torch.empty(2 * SMS * 17408 // 4 + 16384, dtype=torch.float32, device="cuda")
            if _D2_ME: wsj.view(torch.int32).fill_(-1)   # d2: sentinels; each reader re-poisons what it read
        _mA.attn_j4b(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                      pt, data["seq_lens"], out, hq, hkv, cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY, SMS, wsj)
        return out
    if L == 8 and SK8B and not window and B * hkv <= SK8B_BH:
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")
        g2 = hkv // 2
        if SK8B_SEPM:                      # fork b1g: no clusters, 2 CTAs per SM, separate merge kernel sk8bm
            cl, ncl = 1, max(1, min(288, (2 * SMS) // (B * g2)))
        else:
            cl = SK8B_CL
            ncl = max(1, SK8B_CLUSTERS // (B * g2))
        wkey = ("sk8b", B, hkv, ncl, cl)
        ws8 = _WS.get(wkey)
        if ws8 is None:
            ws8 = _WS[wkey] = torch.empty(max(1, B * g2 * ncl * (17408 // 4 if cl == 1 else 128 * 66)) + 16384, dtype=torch.float32, device="cuda")
        _mD.attn_sk8b(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                       pt, data["seq_lens"], _EMPTY, out, B, hq, hkv, page, window, cl,
                       cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY, ncl, ws8, _CNT)
        return out
    if G2 and not window and B >= G2_MINB and B * hkv > 4 and B <= 120:   # fork g2
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")
        g2 = hkv // 2
        nc = max(B, G2_NC * SMS * 2 // hkv // 132)
        wkey = ("g2", nc, hkv, B, L)
        wsg = _WS.get(wkey)
        if wsg is None:
            wsg = _WS[wkey] = torch.empty(B * g2 * G2_MAXS * (16 * L * 136) // 4 + 64, dtype=torch.float32, device="cuda")
            if T6_PM: wsg.view(torch.int32).fill_(-1)   # fork t6: slot sentinels for the progressive merge
        (_mod_l9k.attn_l9k if (L == 8 and _mod_l9k is not None) else _mC.attn_g2)(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                     pt, data["seq_lens"], out, B, L, hq, hkv, page, nc,
                     cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY, wsg, _CNT2,
                     I3_G2M_SMEM1, I3_G2M_SMEM8, I3_G2M_NS, I3_G2M_1P | ((J3_MW1 & 0xff) << 8) | ((J3_R8B & 0xff) << 16))
        return out
    if L == 8 and window and FK8_SLIDE and B >= FK8_SLIDE_MINB and B <= 120:
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")
        nc = max(B, (SMS * FK8_OCC) // hkv)
        wkey = ("fk8", nc, hkv, B)
        ws8 = _WS.get(wkey)
        if ws8 is None:
            ws8 = _WS[wkey] = torch.empty((nc + B) * hkv * 64 * 136 // 4 + 64, dtype=torch.float32, device="cuda")
        _mD.attn_fk8(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                      pt, data["seq_lens"], _invf(cfg["rope_theta"]) if cfg["rope_theta"] else _EMPTY, out, B, hq, hkv, page, window, nc,
                      cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY, ws8, _CNT, FK8_SLIDE_CKT)
        return out
    if H3 and L == 8 and window and window <= 2048 and page == 1 and hkv == 2 and H3_MINBD <= B <= H3_MAXB and cfg["rope_theta"]:   # j7 (h3p); B >= H3_MINBD only (rules)
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")
        al = (2 if B <= H3_PH8MINB else (4 if H3_BH else 3)) if H3_PH else (1 if B > 16 else 0)
        wsn, cnn = _EMPTY, _EMPTY_I
        if T2_NC and al == 3:   # t2 NC: f16 partial blobs (8 x 8704 B per (request, head)) + arrival counters (zeroed once, reset by the last arriver)
            wsn = _WS.get(("z2" if Z2_TG else "t2", B))
            if wsn is None:
                if Z2_TG:   # z2 TG: every word starts as the sentinel 0xffffffff; readers re-poison after each launch (DB: two buffers + zeroed epochs)
                    n1 = B * 2 * 8 * 8704 // 4
                    wst = torch.full(((2 if Z2_DB else 1) * n1 + (B * 2 * 32 if Z2_DB else 0),), -1, dtype=torch.int32, device="cuda")
                    if Z2_DB:
                        wst[2 * n1:].zero_()
                    wsn = _WS[("z2", B)] = wst.view(torch.float32)
                else:
                    wsn = _WS[("t2", B)] = torch.empty(B * 2 * 8 * 8704 // 4, dtype=torch.float32, device="cuda")
            cnn = _CNT_T2
        _mod_h3.attn_h3(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                        pt, data["seq_lens"], _invf(cfg["rope_theta"]), out, B, hq, hkv, page, window, al,
                        cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY, wsn, cnn)
        return out
    if L == 8 and SK8 and ((window and window <= 2048) or B * hkv <= SK8_FULL_BH):
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")
        amode = 0
        if window and SK8_ATOMIC:
            cl, ncl, amode = 1, max(1, min(32, (SMS * 4) // (B * hkv))), 1
        elif window:
            cl, ncl = SK8_CL or (16 if B <= 4 else (SK8_CL16 if B <= 16 else SK8_CL32)), 1
        else:
            cl = 8 if B * hkv * 8 <= 8 * SK8_CLUSTERS else 4
            ncl = max(1, SK8_CLUSTERS // (B * hkv))
        wkey = ("sk8", B, hkv, ncl, amode)
        ws8 = _WS.get(wkey)
        if ws8 is None:
            ws8 = _WS[wkey] = (torch.zeros(B * hkv * 64 * 68, dtype=torch.float32, device="cuda") if amode else
                               torch.empty(max(1, B * hkv * ncl * 64 * 66) if ncl > 1 else 1, dtype=torch.float32, device="cuda"))
        _n1nwg = max(SK8_NWG or (2 if B <= SK8_NWG_MAXB else (SK8_NWG32 if B > 16 else SK8_NWG16)), 2 if cl < 4 else 1) if (window and ncl == 1 and not amode) else 1
        (_mA if _n1nwg == 2 else (_mB if _n1nwg == 4 else _mD)).attn_sk8(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                      pt, data["seq_lens"], _invf(cfg["rope_theta"]) if cfg["rope_theta"] else _EMPTY, out, B, hq, hkv, page,
                      window, cl, cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY, ncl, ws8, _CNT, amode | (SK8_PUSHMAX << 8),
                      _n1nwg)
        return out
    if L == 8 and not window and FK8B and FK8B_MINB <= B <= 120:
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")
        nc = max(B, (SMS * 2 * 2 // hkv) // B * B)
        if FK8P and FK8P_NC:   # fork vf2: fill every resident slot (proportional splits need no multiple of B)
            nc = max(B, FK8P_NC * SMS * 2 // hkv // 132)
        wkey = ("fk8b", nc, hkv, B)
        ws8 = _WS.get(wkey)
        if ws8 is None:
            ws8 = _WS[wkey] = (torch.zeros if FK8P_FLATM else torch.empty)(B * (hkv // 2) * 128 * 128 * 136 // 4 + 64, dtype=torch.float32, device="cuda")
        (_mD.attn_fk8p if FK8P else _mD.attn_fk8b)(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                       pt, data["seq_lens"], out, B, hq, hkv, page, window, nc,
                       cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY, ws8, _CNT)
        return out
    if L == 8 and not window and FK8 and B <= 120:
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")
        nc = max(B, (SMS * FK8_OCC) // hkv)
        wkey = ("fk8", nc, hkv, B)
        ws8 = _WS.get(wkey)
        if ws8 is None:
            ws8 = _WS[wkey] = torch.empty((nc + B) * hkv * 64 * 136 // 4 + 64, dtype=torch.float32, device="cuda")
        _mD.attn_fk8(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                      pt, data["seq_lens"], _EMPTY, out, B, hq, hkv, page, window, nc,
                      cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY, ws8, _CNT, 0)
        return out
    if L == 1 and L3 and not window and B == 1 and hkv == 2 and page == 1 and _l3_tiles(pt.shape[1]) <= L3_MAXT:
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")   # fork l3
        wkey = ("dt1sk" if DT1_SK else "l3", SMS)
        wsl = _WS.get(wkey)
        if wsl is None:
            if DT1_SK:   # dt1 SK: every word starts as the sentinel 0xffffffff; the in-kernel readers re-poison what they read
                wsl = _WS[wkey] = torch.full((SMS * 2176 // 4 + 16384,), -1, dtype=torch.int32, device="cuda").view(torch.float32)
            else:
                wsl = _WS[wkey] = torch.empty(SMS * 2176 // 4 + 16384, dtype=torch.float32, device="cuda")
        _mA.attn_l3(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                     pt, data["seq_lens"], out, hq, hkv, cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY, SMS, wsl, L3_AMODE, _CNT)
        return out
    if L == 1 and not window and SK1F and B * hkv <= SK1F_BH:
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")
        if SK1F_SEPM:                      # fork b1g: no clusters, 2 CTAs per SM, separate merge kernel (sk8bm, L = 1)
            cl, ncl = 1, max(1, min(288, (2 * SMS) // (B * hkv // 2)))
        else:
            cl = SK1F_CL
            ncl = max(1, min(32, SK1F_CLUSTERS // (B * hkv // 2)))
        wkey = ("sk1f", B, hkv, ncl, cl)
        ws1 = _WS.get(wkey)
        if ws1 is None:
            ws1 = _WS[wkey] = torch.empty(B * (hkv // 2) * ncl * 2176 // 4 + 16384, dtype=torch.float32, device="cuda")
        _mD.attn_sk1f(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                     pt, data["seq_lens"], _EMPTY, out, B, L, hq, hkv, page, 0, cl, cfg["qk_scale_factor"], cfg["sm_scale"],
                     DBG[0] if DBG else _EMPTY, 8, ncl, ws1, _CNT)
        return out
    if window and L == 1 and window <= 2048 and SL1:
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")
        cl = SL1_CL or 16
        nw = (window + cl - 1) // cl // 32 if window // cl >= 32 else 1
        nw = max(1, -(-window // cl) // 32)
        if nw == 4 and B <= SL4_NW8MAXB:
            nw = 8                                        # sl4: 2 warps per 32-token block (one kv head each)
        if I3_SL8 and not SL1_CL and B <= I3_SL8_MAXB and window <= 2048:
            cl, nw = 8, 8                                 # i3: sl1<8, 8>: 256 tokens per CTA, clusters of 8
        (_mB if nw == 4 else _mA).attn_sl1(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                      pt, data["seq_lens"], _invf(cfg["rope_theta"]) if cfg["rope_theta"] else _EMPTY, out, B, hq, hkv, page,
                      window, cl, nw, cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY)
        return out
    if window and L == 1 and window <= 2048 and SK:
        out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")
        cl = SK_CL or (8 if 4 < B <= 16 else 16)
        _mD.attn_sk(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                     pt, data["seq_lens"], _invf(cfg["rope_theta"]) if cfg["rope_theta"] else _EMPTY, out, B, L, hq, hkv, page,
                     window, cl, cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY, SK_NW or (4 if B > 16 else 8))
        return out
    key = (nctas, B, L, hkv)
    ws = _WS.get(key)
    if ws is None:
        ws = _WS[key] = torch.empty(2 * ((nctas + B + 1) * (hkv // 2) * 16 * L * 136 // 4 + 64), dtype=torch.float32, device="cuda")
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device="cuda")
    invf = _invf(cfg["rope_theta"]) if cfg["rope_theta"] else _EMPTY
    _mD.attn(data["qkv"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
              pt, data["seq_lens"], invf, out, ws, _CNT, B, L, hq, hkv, page, window, nctas, MINCH[L],
              cfg["qk_scale_factor"], cfg["sm_scale"], DBG[0] if DBG else _EMPTY, _flatarg(L, nmax, nctas), _tab(L, window, B, hkv), _wsf(L, window, B, hkv))
    return out
