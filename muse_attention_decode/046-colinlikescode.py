# okc: problem=muse_attention_decode
"""Gated attention decode over a paged FP8 cache in two CUDA kernels (compiled in-process with NVRTC):

attn_fwd: per (kv-head pair, stream-K slice of all requests' attended tokens): QK-norm (+RoPE) of the
          queries to FP8 E4M3, the step's new keys/values normalized, roped and stored into the cache,
          then a multistage cp.async gather of the paged K/V rows and an FP8 mma.sync flash-decode
          (online softmax, P in E4M3 as FA3 does), writing one partial (O, max, sum) per slice.
attn_combine: merges the partials of each query row, rmsnorm, sigmoid(gate), bf16 out."""

import ctypes
import math
from typing import TypedDict

import cupy as cp
import numpy as np
import torch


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


_SRC = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;

#define NT 128
#define TILE 64
#define STAGE_BYTES (TILE * 128)
#define INFINITY __int_as_float(0x7f800000)
#define PA 8      // page-table entries are fetched this many tiles ahead of their K/V
#define RING 16   // tiles of page-table entries kept in shared memory

__device__ __forceinline__ int swz(int r) { return ((r & 1) << 2) ^ (r & 6); }
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }

__device__ __forceinline__ const void* mad_ptr(const u8* base, int prow, u32 rowb) {
  unsigned long long r;
  asm("mad.wide.u32 %0, %1, %2, %3;\n" : "=l"(r) : "r"(prow), "r"(rowb), "l"(base));
  return (const void*)r;
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async4(u32 dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async4_z(u32 dst, const void* src, int ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp_async4_p(u32 dst, const void* src, int ok) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p cp.async.ca.shared.global [%0], [%1], 4;\n}\n"
               :: "r"(dst), "l"(src), "r"(ok));
}
__device__ __forceinline__ int ld_shared_i32(u32 a) {
  int v;
  asm volatile("ld.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ int ldg_i32_p(const int* p, int pred) {
  int v = 0;
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q ld.global.nc.s32 %0, [%1];\n}\n" : "=r"(v) : "l"(p), "r"(pred));
  return v;
}
__device__ __forceinline__ uint4 ld_shared_v4(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 ld_shared_u64(u32 a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_shared_v4(u32 a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma_f16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two e4m3 bytes (low byte first) -> f16x2
__device__ __forceinline__ u32 f8x2_f16x2(u32 x) {
  u32 r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((u16)x));
  return r;
}
__device__ __forceinline__ u32 f8x2_f16x2_hi(u32 x) {
  u32 r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((u16)(x >> 16)));
  return r;
}
// four floats -> four e4m3 bytes, x0 in the lowest byte
// low bytes of four floats (byte-domain e4m3 values from lexp8) -> one u32, byte i = x_i
__device__ __forceinline__ u32 pack_lo4(float x0, float x1, float x2, float x3) {
  const u32 lo = __byte_perm(__float_as_uint(x0), __float_as_uint(x1), 0x0040);
  const u32 hi = __byte_perm(__float_as_uint(x2), __float_as_uint(x3), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}
__device__ __forceinline__ u32 pack_e4m3(float x0, float x1, float x2, float x3) {
  u16 lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
  return (u32)lo | ((u32)hi << 16);
}
// sin / cos of an fp32 angle of any size: reduced modulo 2 pi in fp64 (error ~1e-10 at 1e6 rad), then the fast
// intrinsic (abs error ~4e-7 on [-pi, pi]); sincosf would take its slow Payne-Hanek path above ~1e5
__device__ __forceinline__ void fast_sincosf(float a, float* sn, float* cs) {
  const float k = rintf(a * 0.15915494309189535f);
  const float r = fmaf(-k, 6.28318548f, fmaf(-k, -1.74845553e-7f, a));
  asm("sin.approx.ftz.f32 %0, %2;\ncos.approx.ftz.f32 %1, %2;\n" : "=f"(*sn), "=f"(*cs) : "f"(r));
}
__device__ __forceinline__ void sincos_big(float a, float& sn, float& cs) {
  const double ad = (double)a;
  const double k = rint(ad * 0.15915494309189535);
  __sincosf((float)fma(-k, 6.283185307179586, ad), &sn, &cs);
}
__device__ __forceinline__ float2 e4m3x2_f2(u16 x) {  // two e4m3 bytes (low byte first) -> floats
  u32 h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h) : "h"(x));
  float2 r;
  asm("{\n.reg .f16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.f32.f16 %0, lo;\ncvt.f32.f16 %1, hi;\n}\n" : "=f"(r.x), "=f"(r.y) : "r"(h));
  return r;
}
__device__ __forceinline__ u32 pack_f16(float lo, float hi) {
  u32 r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ u32 pack_bf16(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rcp_f32(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rsqrt_f32(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float sigm(float x) {
  return rcp_f32(1.f + ex2(x * -1.4426950408889634f));
}
__device__ __forceinline__ float f16_lo(u32 w) { float f; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %1;\ncvt.f32.f16 %0, a;\n}\n" : "=f"(f) : "r"(w)); return f; }
__device__ __forceinline__ float f16_hi(u32 w) { float f; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %1;\ncvt.f32.f16 %0, b;\n}\n" : "=f"(f) : "r"(w)); return f; }
__device__ __forceinline__ float bf_lo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ void unpack8(uint4 r, float* x) {
  x[0] = bf_lo(r.x); x[1] = bf_hi(r.x); x[2] = bf_lo(r.y); x[3] = bf_hi(r.y);
  x[4] = bf_lo(r.z); x[5] = bf_hi(r.z); x[6] = bf_lo(r.w); x[7] = bf_hi(r.w);
}
__device__ __forceinline__ int scs_off(int f) {
  return ((f & ~3) ^ (24 * (f & 2))) + 2 * (f & 1);
}
__device__ __forceinline__ void rope8_cs(float* x, const float* cs_row, int cc) {
  const float4 f0 = ((const float4*)cs_row)[cc];
  const float4 f1 = ((const float4*)cs_row)[8 + (cc ^ 4)];
  float a0 = x[0], b0 = x[1], a1 = x[2], b1 = x[3];
  float a2 = x[4], b2 = x[5], a3 = x[6], b3 = x[7];
  x[0] = a0 * f0.x - b0 * f0.y; x[1] = a0 * f0.y + b0 * f0.x;
  x[2] = a1 * f0.z - b1 * f0.w; x[3] = a1 * f0.w + b1 * f0.z;
  x[4] = a2 * f1.x - b2 * f1.y; x[5] = a2 * f1.y + b2 * f1.x;
  x[6] = a3 * f1.z - b3 * f1.w; x[7] = a3 * f1.w + b3 * f1.z;
}


// ---------------- Hopper wgmma helpers (verify kernel) ----------------
// K-major / MN-major canonical layouts with 128-byte swizzle: rows of 128 B, 8-row groups 1024 B apart.
__device__ __forceinline__ unsigned long long gdesc(u32 addr) {
  return (unsigned long long)((addr & 0x3FFFF) >> 4) | (1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) |
         (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void fence_acc(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
// make every P fragment exist (in its own registers) before the PV wgmma chain is issued
__device__ __forceinline__ void fence_frag16(u32 (&r)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(r[i][j])::"memory");
}
__device__ __forceinline__ void fence_frag8(u32 (&r)[2][4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(r[i][j])::"memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_named(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
// S[64x64] (+)= Q[64x32] K[64x32]^T, both e4m3 K-major in shared memory
__device__ __forceinline__ void wgmma_qk(float* d, unsigned long long da, unsigned long long db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(da), "l"(db), "r"(acc));
}
// the same two wgmmas with the descriptors given as (lo, hi) 32-bit halves (only lo changes between tiles)
__device__ __forceinline__ void wgmma_qk_lh(float* d, u32 alo, u32 ahi, u32 blo, u32 bhi, int acc) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 da, db;\nsetp.ne.b32 p, %36, 0;\nmov.b64 da, {%32, %33};\nmov.b64 db, {%34, %35};\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "r"(acc));
}
__device__ __forceinline__ void wgmma_qk_h(u32* d, u32 alo, u32 ahi, u32 blo, u32 bhi, int acc) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 da, db;\nsetp.ne.b32 p, %20, 0;\nmov.b64 da, {%16, %17};\nmov.b64 db, {%18, %19};\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, da, db, p, 1, 1;\n}\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "r"(acc));
}
template <int N> __device__ __forceinline__ void fence_u32(u32* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");
}
__device__ __forceinline__ u32 hmax2u(u32 a, u32 b) { u32 r; asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ u32 hfma2u(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ float hmax_lohi(u32 a) {  // max of the two f16 halves, as f32
  float lo, hi;
  asm("{\n.reg .f16 l, h;\nmov.b32 {l, h}, %2;\ncvt.f32.f16 %0, l;\ncvt.f32.f16 %1, h;\n}\n" : "=f"(lo), "=f"(hi) : "r"(a));
  return fmaxf(lo, hi);
}
// reference max for the f16 byte-domain P: m_q >= m with 1632 - 8 m_q an exact f16 value (cb, splat into cbh);
// |cb| <= 2048 for any |m| <= 52, coarser steps beyond (clamped far outside what rmsnormed keys can reach)
__device__ __forceinline__ u32 f16x2_splat(float x) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(x)); return r; }
__device__ __forceinline__ float ref_quant_h(float m, u32& cbh) {
  const float k = ceilf(8.f * m);
  cbh = f16x2_splat(fminf(1632.f - k, 2048.f));
  return k * 0.125f;
}
__device__ __forceinline__ void wgmma_pv72_lh(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 blo, u32 bhi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 db;\nsetp.ne.b32 p, 1, 0;\nmov.b64 db, {%40, %41};\n"
               "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, db, p, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(blo), "r"(bhi));
}
// O[64x72] += P[64x32] (e4m3 registers, FA3 key order) [V | 1]^T[72x32] (e4m3, K-major, 64B swizzle in shared memory)
__device__ __forceinline__ void wgmma_pv72_e4m3(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 blo, u32 bhi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 db;\nsetp.ne.b32 p, 1, 0;\nmov.b64 db, {%40, %41};\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, db, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void ldsm_x4_t(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm_x4(u32 a, u32 r0, u32 r1, u32 r2, u32 r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
  u32 r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
// O[64x64] += P[64x16] (f16 registers) V[16x64] (f16, MN-major in shared memory)
__device__ __forceinline__ void wgmma_pv(float* d, u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}


// O[64x72] += P[64x16] (f16 registers) [V | 1][16x72] (f16, MN-major in shared memory; column 64 = ones)
__device__ __forceinline__ void wgmma_pv72(float* d, u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
// four e4m3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi)
__device__ __forceinline__ void f8x4_f16x4(u32 x, u32& lo, u32& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}


// ---------------- cluster / shared helpers ----------------
__device__ __forceinline__ u32 cluster_ctarank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ u32 cluster_nctarank() { u32 r; asm volatile("mov.u32 %0, %%cluster_nctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ u32 fast_udiv(u32 num, u32 den) {
  u32 q = (u32)((float)num * rcp_f32((float)den));
  q -= (q * den > num);
  q += ((q + 1u) * den <= num);
  return q;
}
__device__ __forceinline__ u32 div_ncl_magic(int ncl) {
  return (u32)(rcp_f32((float)ncl) * 1048576.f + 0.9375f);
}
__device__ __forceinline__ int div_ncl(int x, u32 mncl) {
  return (int)(((u32)x * mncl) >> 20);
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ u32 mapa_shared(u32 a, u32 rank) {
  u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ float ld_dsmem(u32 a) { float v; asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a)); return v; }
__device__ __forceinline__ void st_dsmem2(u32 a, float x, float y) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n" :: "r"(a), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ float2 ld_dsmem2(u32 a) {
  float2 v; asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a)); return v;
}

#define KARGS const u16* __restrict__ qkv, const i64* __restrict__ positions, const i64* __restrict__ cache_loc, \
    const int* __restrict__ seq_lens, const int* __restrict__ page_table, u8* __restrict__ k_cache, \
    u8* __restrict__ v_cache, const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p, \
    const float* __restrict__ inv_freq, float* __restrict__ part_o, float* __restrict__ part_ml, \
    int* __restrict__ meta, u16* __restrict__ out, int B, int Hkv, int qkv_stride, int maxp, int log2P, \
    int window, int rope, float qk_scale, float eps
#define KPASS qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale_p, v_scale_p, inv_freq, \
    part_o, part_ml, meta, out, B, Hkv, qkv_stride, maxp, log2P, window, rope, qk_scale, eps

// exclusive offsets of each request's attended range in the flattened token space -> sOff[0..B]
template <int NTH>
__device__ __forceinline__ void scan_offsets(const int* __restrict__ seq_lens, int* sOff, int* sW, int B, int L,
                                             int window, int hp = -1, int* meta = nullptr) {
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int kseg = ((NTH == 128 || hp >= 0) && B > 1) ? (L == 8 ? 9 : 3) : 0;
  const int G = (int)gridDim.x;
  if (B <= 32) {
    if (warp == 0) {
      int n = 0, nr = 0;
      if constexpr (NTH == 128) {
        const int s = ldg_i32_p(seq_lens + lane, lane < B);
        nr = (lane < B) ? ((s + L + TILE - 1) & ~(TILE - 1)) : 0;
        n = nr + ((lane + 1 < B && (u32)s * (u32)B >= (u32)(G << 10)) ? kseg * TILE : 0);
      } else if (lane < B) {
        const int s = seq_lens[lane];
        nr = s + L - (window ? max(0, s - window + 1) : 0);
        if (hp >= 0) nr = (nr + TILE - 1) & ~(TILE - 1);
        n = nr + ((lane + 1 < B && (i64)s * B >= (i64)G * 1024) ? kseg * TILE : 0);
      }
      int x = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (lane < B) sOff[lane + 1] = x;
      if (lane == 0) sOff[0] = 0;
      if (NTH == 128 || hp >= 0) {
        const int total = __shfl_sync(0xffffffffu, x, B - 1);
        const int ttot = total >> 6, cta = (int)blockIdx.x;
        const int quo = (int)fast_udiv((u32)ttot, (u32)G), rem = ttot - quo * G;
        const int tc0 = cta * quo + min(cta, rem);
        const int tc1 = tc0 + quo + (cta < rem ? 1 : 0);
        const int s0 = x - n;
        const int c0 = tc0 << 6, c1 = tc1 << 6;
        const u32 m_hi = __ballot_sync(0xffffffffu, lane < B && s0 + nr > c0);
        const u32 m_lo = __ballot_sync(0xffffffffu, lane < B && s0 < c1);
        if (lane == 0) {
          sW[0] = c0;
          sW[1] = c1;
          sW[2] = __ffs(m_hi) - 1;
          sW[3] = 31 - __clz(m_lo);
        }
      }
    }
    __syncthreads();
    return;
  }
  int carry = 0;
  for (int base = 0; base < B; base += NTH) {
    int bb = base + tid, n = 0;
    if constexpr (NTH == 128) {
      const int s = ldg_i32_p(seq_lens + bb, bb < B);
      if (bb < B)
        n = ((s + L + TILE - 1) & ~(TILE - 1)) + ((bb + 1 < B && (u32)s * (u32)B >= (u32)(G << 10)) ? kseg * TILE : 0);
    } else if (bb < B) {
      int s = seq_lens[bb];
      int st = window ? max(0, s - window + 1) : 0;
      n = s + L - st;
      if (hp >= 0) {
        n = (n + TILE - 1) & ~(TILE - 1);
        if (bb + 1 < B && (i64)s * B >= (i64)G * 1024) n += kseg * TILE;
      }
    }
    int x = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    if (lane == 31) sW[tid >> 5] = x;
    __syncthreads();
    int add = carry;
    for (int w = 0; w < (tid >> 5); ++w) add += sW[w];
    if (bb < B) sOff[bb + 1] = x + add;
#pragma unroll
    for (int w = 0; w < NTH / 32; ++w) carry += sW[w];
    __syncthreads();
  }
  if (tid == 0) sOff[0] = 0;
  __syncthreads();
  if (NTH == 128 || hp >= 0) {
    if (tid == 0) {
      const int total = sOff[B];
      const int ttot = total >> 6, cta = (int)blockIdx.x;
      const int quo = (int)fast_udiv((u32)ttot, (u32)G), rem = ttot - quo * G;
      const int tc0 = cta * quo + min(cta, rem);
      const int tc1 = tc0 + quo + (cta < rem ? 1 : 0);
      const int c0 = tc0 << 6, c1 = tc1 << 6;
      sW[0] = c0;
      sW[1] = c1;
      if (c0 < c1) {
        int blo = 0;
        while (blo + 1 < B) {
          const int s = seq_lens[blo], nr = (s + L + TILE - 1) & ~(TILE - 1);
          if (sOff[blo] + nr > c0) break;
          ++blo;
        }
        int bla = blo;
        while (bla + 1 < B && sOff[bla + 1] < c1) ++bla;
        sW[2] = blo;
        sW[3] = bla;
      }
    }
    __syncthreads();
  }
}

// rows of sRed ([ROWS][68]: O[64], max, sum) -> the partial of slot
template <int ROWS, int NTH>
__device__ __forceinline__ void write_partials(const float* sRed, float* __restrict__ part_o,
                                               float* __restrict__ part_ml, int slot, int npairs, int hp) {
  float* po = part_o + (size_t)(slot * npairs + hp) * ROWS * 64;
  float* pml = part_ml + (size_t)(slot * npairs + hp) * ROWS * 2;
  for (int i = threadIdx.x; i < ROWS * 16; i += NTH) {
    const int row = i >> 4, q = i & 15;
    *(float4*)(po + row * 64 + q * 4) = *(const float4*)(sRed + row * 68 + q * 4);
  }
  for (int row = threadIdx.x; row < ROWS; row += NTH)
    *(float2*)(pml + row * 2) = make_float2(sRed[row * 68 + 64], sRed[row * 68 + 65]);
}

// cluster of CL CTAs (one request): merge the CTAs' sRed rows over DSMEM, rmsnorm, sigmoid(gate), bf16 out
template <int L, int CL, int NTH>
__device__ __forceinline__ void cluster_out(const float* sRed, int b, int hp, int Hq, int Hkv,
                                            const u16* __restrict__ qkv, int qkv_stride, u16* __restrict__ out,
                                            float vscale, float eps) {
  constexpr int ROWS = 16 * L;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rank = (int)cluster_ctarank();
  for (int i = warp; i < ROWS / CL; i += NTH / 32) {
    const int row = rank + CL * i;
    const int kh = row / (8 * L), r = row % (8 * L), j = r >> 3, gq = r & 7;
    const int h = hp * 16 + kh * 8 + gq;
    const size_t tok = (size_t)b * L + j;
    const u32 gw = *(const u32*)(qkv + tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + 2 * lane);
    const u32 base = smem_u32(sRed + row * 68);
    float mm[CL], ll[CL];
    float2 oo[CL];
#pragma unroll
    for (int c = 0; c < CL; ++c) {
      const u32 a = mapa_shared(base, c);
      mm[c] = ld_dsmem(a + 256);
      ll[c] = ld_dsmem(a + 260);
      oo[c] = ld_dsmem2(a + 8 * lane);
    }
    float M = mm[0];
#pragma unroll
    for (int c = 1; c < CL; ++c) M = fmaxf(M, mm[c]);
    const float Mu = (M == -INFINITY) ? 0.f : M;
    float lsum = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int c = 0; c < CL; ++c) {
      const float w = ex2(mm[c] - Mu);
      lsum += w * ll[c];
      o0 += w * oo[c].x;
      o1 += w * oo[c].y;
    }
    const float inv = vscale * rcp_f32(lsum);
    o0 *= inv;
    o1 *= inv;
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
    const float y0 = o0 * rs * sigm(bf_lo(gw));
    const float y1 = o1 * rs * sigm(bf_hi(gw));
    *(u32*)(out + (tok * Hq + h) * 64 + 2 * lane) = pack_bf16(y0, y1);
  }
}

// new key/value rows of the block (norm, rope, quantize): row (kind, kh) of token j, 8 threads x 8 dims each
__device__ __forceinline__ void new_kv_row(uint4 raw, int kind, int jj, int cc, const float* sCS, int rope, float eps,
                                           float kscale, float vscale, uint2& packed) {
  float x[8];
  unpack8(raw, x);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  if (kind == 0) {
    const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= r;
    if (rope) rope8_cs(x, sCS + jj * 64, cc);
  }
  const float inv = rcp_f32(kind ? vscale : kscale);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= inv;
  packed.x = pack_e4m3(x[0], x[1], x[2], x[3]);
  packed.y = pack_e4m3(x[4], x[5], x[6], x[7]);
}

// ======================= verify (8 query tokens): wgmma, 2 warpgroups = 2 kv heads =======================
template <int STAGES, bool P1, int CL>
__device__ __forceinline__ void ver_body(KARGS) {
  constexpr int L = 8;
  constexpr int ROWS = 128;
  constexpr int NTV = 256;
  extern __shared__ u8 smem_raw[];
  u8* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  u8* sK = smem;                         // [STAGES][64 tok][128 B] e4m3, 128B swizzle
  u8* sV = sK + STAGES * STAGE_BYTES;
  u8* sQ = sV + STAGES * STAGE_BYTES;    // [64 rows][128 B] e4m3 (head kh at byte 64*kh), 128B swizzle
  u8* sVh = sQ + 8192;                   // [2][64 tok][64] f16, 128B swizzle
  u8* sOnes = sVh + 16384;               // ones column of [V | 1]
  float* sCS = (float*)(sOnes + 2048);   // [8][32][2]
  int* sPg = (int*)(sCS + L * 64);       // [RING][64]
  u8* sNew = (u8*)(sPg + RING * 64);     // [2][8][128] the block's new K and V rows
  int* sOff = (int*)(sNew + 2048);
  float* sRed = (float*)smem;            // after the loop: [128][68]
  __shared__ int sW[8];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int kh = tid >> 7, wtid = tid & 127, w4 = warp & 3;
  const int hp = blockIdx.y, npairs = gridDim.y;
  const int Hq = 8 * Hkv;
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  const float csc = qk_scale * kscale * 1.4426950408889634f;

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int ci = tid + 256 * i;
    const int r = (ci >> 3) & 7, phys = ci & 7;
    *(uint4*)(sOnes + ci * 16) = ((phys ^ r) == 0) ? make_uint4(0x3C00u, 0u, 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
  }

  const size_t row_bytes = (size_t)Hkv * 64;
  const u32 rowb = (u32)Hkv * 64u;
  const int cc = tid & 7, crow = tid >> 3;  // copy mapping: chunk, rows crow and crow + 32
  const u8* kg = k_cache + hp * 128 + cc * 16;
  const u8* vg = v_cache + hp * 128 + cc * 16;
  const int cp_off = crow * 128 + ((cc ^ (crow & 7)) << 4);
  const int vtok = wtid >> 1, vhalf = wtid & 1;
  const int vrd0 = vtok * 128 + (((4 * kh + 2 * vhalf) ^ (vtok & 7)) << 4);
  const int vrd1 = vtok * 128 + (((4 * kh + 2 * vhalf + 1) ^ (vtok & 7)) << 4);
  u8* vwr = sVh + kh * 8192 + vtok * 128;
  const int vw0 = ((4 * vhalf + 0) ^ (vtok & 7)) << 4, vw1 = ((4 * vhalf + 1) ^ (vtok & 7)) << 4;
  const int vw2 = ((4 * vhalf + 2) ^ (vtok & 7)) << 4, vw3 = ((4 * vhalf + 3) ^ (vtok & 7)) << 4;
  const unsigned long long dQ = gdesc(smem_u32(sQ) + 64 * kh);
  const unsigned long long dK = gdesc(smem_u32(sK) + 64 * kh);
  const u32 vh_addr = smem_u32(sVh + kh * 8192);
  const unsigned long long dV = gdesc(vh_addr) - (1ull << 16) +
                                ((unsigned long long)((smem_u32(sOnes) - vh_addr) >> 4) << 16);

  auto segment = [&](int b, int seq, int p0, int p1) {
    const int* pt = page_table + (size_t)b * maxp;
    const int ntiles = (p1 - p0 + TILE - 1) >> 6;
    auto issue_pages = [&](int k) {
      if (k < ntiles) {
        const int tp = p0 + k * TILE;
        if (P1) {
          if (tid < min(TILE, p1 - tp)) cp_async4(smem_u32(sPg + (k & (RING - 1)) * 64 + tid), pt + tp + tid);
        } else {
          const int fp = tp >> log2P, n = ((min(tp + TILE, p1) - 1) >> log2P) - fp + 1;
          if (tid < n) cp_async4(smem_u32(sPg + (k & (RING - 1)) * 64 + tid), pt + fp + tid);
        }
      }
    };
    auto issue = [&](int k, int sidx) {
      const int tp = p0 + k * TILE;
      const int* pg = sPg + (k & (RING - 1)) * 64;
      u8* dk = sK + sidx * STAGE_BYTES + cp_off;
      const u32 dst = smem_u32(dk);
      if (P1 && tp + TILE <= min(p1, seq)) {  // interior tile: every row is a cached row
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const size_t src = (size_t)(u32)pg[crow + 32 * i] * rowb;
          cp_async16(dst + i * 4096, kg + src, 16);
          cp_async16(dst + i * 4096 + STAGES * STAGE_BYTES, vg + src, 16);
        }
        return;
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int row = crow + 32 * i;
        const int p = tp + row;
        if (p >= seq && p < p1) {
          const int jn = p - seq;
          *(uint4*)(dk + i * 4096) = *(const uint4*)(sNew + jn * 128 + cc * 16);
          *(uint4*)(dk + i * 4096 + STAGES * STAGE_BYTES) = *(const uint4*)(sNew + 1024 + jn * 128 + cc * 16);
        } else {
          const bool ok = p < p1;
          int prow = 0;
          if (ok) prow = P1 ? pg[row] : (pg[(p >> log2P) - (tp >> log2P)] << log2P) + (p & ((1 << log2P) - 1));
          const size_t src = (size_t)(u32)prow * rowb;
          cp_async16(dst + i * 4096, kg + src, ok ? 16 : 0);
          cp_async16(dst + i * 4096 + STAGES * STAGE_BYTES, vg + src, ok ? 16 : 0);
        }
      }
    };

#pragma unroll 1
    for (int k = 0; k < PA; ++k) issue_pages(k);
    cp_commit();
    // raw loads first: queries (4 rows per thread), the new rows owned by this slice
    uint4 qraw[4];
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int rid = pass * 32 + crow;
      const int qkh = rid >> 6, r = rid & 63, j = r >> 3, gq = r & 7;
      qraw[pass] = *(const uint4*)(qkv + (size_t)(b * L + j) * qkv_stride + (hp * 16 + qkh * 8 + gq) * 64 + cc * 8);
    }
    const int njj = crow >> 2, nkind = crow & 1, nkh = (crow >> 1) & 1;
    const bool nact = (seq + njj >= p0) && (seq + njj < p1);
    uint4 nraw = make_uint4(0, 0, 0, 0);
    if (nact) nraw = *(const uint4*)(qkv + (size_t)(b * L + njj) * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + cc * 8);
    if (rope) {
      {
        const int j = tid >> 5, f = tid & 31;
        float a = (float)positions[b * L + j] * inv_freq[f];
        float sn, cs;
        fast_sincosf(a, &sn, &cs);
        *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
      }
      __syncthreads();
    }
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int rid = pass * 32 + crow;
      const int qkh = rid >> 6, r = rid & 63, j = r >> 3;
      float x[8];
      unpack8(qraw[pass], x);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= rs;
      if (rope) rope8_cs(x, sCS + j * 64, cc);
      uint2 wv;
      wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
      wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
      *(uint2*)(sQ + r * 128 + (((4 * qkh + (cc >> 1)) ^ (r & 7)) << 4) + (cc & 1) * 8) = wv;
    }
    {
      uint2 wv;
      new_kv_row(nraw, nkind, njj, cc, sCS, rope, eps, kscale, vscale, wv);
      if (nact) {
        *(uint2*)(sNew + nkind * 1024 + njj * 128 + nkh * 64 + cc * 8) = wv;
        u8* dst = (nkind ? v_cache : k_cache) + (size_t)cache_loc[b * L + njj] * row_bytes + (hp * 2 + nkh) * 64 + cc * 8;
        *(uint2*)dst = wv;
      }
    }
    cp_wait<0>();
    fence_async_smem();
    __syncthreads();
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {
      if (k < ntiles) issue(k, k);
      cp_commit();
    }

    int qlo[2], qhi[2];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int jq = 2 * w4 + hf;
      qhi[hf] = seq + jq;
      qlo[hf] = window ? seq + jq - window + 1 : 0;
    }
    float m_run[2] = {-INFINITY, -INFINITY};
    float o[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;

    int sidx = 0;
#pragma unroll 1
    for (int k = 0; k < ntiles; ++k) {
      cp_wait<STAGES - 2>();
      fence_async_smem();
      __syncthreads();
      issue_pages(k + PA);
      if (k + STAGES - 1 < ntiles) issue(k + STAGES - 1, sidx == 0 ? STAGES - 1 : sidx - 1);
      cp_commit();
      {
        const u8* vst = sV + sidx * STAGE_BYTES;
        const uint4 v0 = *(const uint4*)(vst + vrd0);
        const uint4 v1 = *(const uint4*)(vst + vrd1);
        wg_wait<0>();  // the previous tile's PV has finished reading sVh
        fence_acc<36>(o);
        uint4 h;
        f8x4_f16x4(v0.x, h.x, h.y); f8x4_f16x4(v0.y, h.z, h.w); *(uint4*)(vwr + vw0) = h;
        f8x4_f16x4(v0.z, h.x, h.y); f8x4_f16x4(v0.w, h.z, h.w); *(uint4*)(vwr + vw1) = h;
        f8x4_f16x4(v1.x, h.x, h.y); f8x4_f16x4(v1.y, h.z, h.w); *(uint4*)(vwr + vw2) = h;
        f8x4_f16x4(v1.z, h.x, h.y); f8x4_f16x4(v1.w, h.z, h.w); *(uint4*)(vwr + vw3) = h;
      }
      float s[32];
      const unsigned long long dKs = dK + (unsigned long long)((sidx * STAGE_BYTES) >> 4);
      fence_acc<32>(s);
      wg_fence();
      wgmma_qk(s, dQ, dKs, 0);
      wgmma_qk(s, dQ + 2, dKs + 2, 1);
      wg_commit();
      fence_acc<32>(s);
      fence_async_smem();
      bar_named(1 + kh, 128);
      wg_wait<0>();
      fence_acc<32>(s);

      const int tpos0 = p0 + k * TILE;
      if ((tpos0 + TILE > p1) || (tpos0 + TILE > seq + 1) || (window && tpos0 < seq + L - window)) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int pos = tpos0 + 8 * j + 2 * t + (e & 1);
            const int hf = e >> 1;
            const bool ok = pos < p1 && pos >= qlo[hf] && pos <= qhi[hf];
            if (!ok) s[4 * j + e] = -INFINITY;
          }
      }
      float m_new[2];
      bool grow = false;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        float t8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) t8[j] = fmaxf(s[4 * j + 2 * hf], s[4 * j + 2 * hf + 1]);
#pragma unroll
        for (int j = 0; j < 4; ++j) t8[j] = fmaxf(t8[j], t8[j + 4]);
        float mx = fmaxf(fmaxf(t8[0], t8[2]), fmaxf(t8[1], t8[3]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        m_new[hf] = fmaxf(m_run[hf], mx * csc);
        grow |= m_new[hf] > m_run[hf];
      }
      if (__any_sync(0xffffffffu, grow)) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const float mu = (m_new[hf] == -INFINITY) ? 0.f : m_new[hf];
          const float corr = ex2(m_run[hf] - mu);
          m_run[hf] = m_new[hf];
#pragma unroll
          for (int nt = 0; nt < 9; ++nt) {
            o[4 * nt + 2 * hf] *= corr;
            o[4 * nt + 2 * hf + 1] *= corr;
          }
        }
      }
      const float bias0 = 8.f - ((m_run[0] == -INFINITY) ? 0.f : m_run[0]);
      const float bias1 = 8.f - ((m_run[1] == -INFINITY) ? 0.f : m_run[1]);
      u32 pa[4][4];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        pa[j >> 1][2 * (j & 1)] = pack_f16(ex2(fmaf(s[4 * j], csc, bias0)), ex2(fmaf(s[4 * j + 1], csc, bias0)));
        pa[j >> 1][2 * (j & 1) + 1] =
            pack_f16(ex2(fmaf(s[4 * j + 2], csc, bias1)), ex2(fmaf(s[4 * j + 3], csc, bias1)));
      }
      fence_acc<36>(o);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        wgmma_pv72(o, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], dV + (unsigned long long)(kk * (2048 >> 4)));
      wg_commit();
      fence_acc<36>(o);
      sidx = (sidx == STAGES - 1) ? 0 : sidx + 1;
    }
    wg_wait<0>();
    fence_acc<36>(o);
    cp_wait<0>();
    __syncthreads();  // stages are free: sRed aliases them
    const float l0 = __shfl_sync(0xffffffffu, o[32], lane & ~3);
    const float l1 = __shfl_sync(0xffffffffu, o[34], lane & ~3);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int row = kh * 64 + 16 * w4 + 8 * hf + g;
      float* d = sRed + row * 68;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) *(float2*)(d + 8 * nt + 2 * t) = make_float2(o[4 * nt + 2 * hf], o[4 * nt + 2 * hf + 1]);
      if (t == 0) { d[64] = m_run[hf]; d[65] = hf ? l1 : l0; }
    }
    __syncthreads();
  };

  if constexpr (CL > 1) {
    const int b = blockIdx.x / CL, rank = blockIdx.x % CL;
    const int seq = seq_lens[b];
    const int st = window ? max(0, seq - window + 1) : 0;
    const int n = seq + L - st;
    const int chunk = (((n + CL - 1) >> 4) + 15) & ~15;
    segment(b, seq, st + min(n, rank * chunk), st + min(n, rank * chunk + chunk));
    cluster_sync();
    cluster_out<L, CL, NTV>(sRed, b, hp, Hq, Hkv, qkv, qkv_stride, out, vscale, eps);
    cluster_sync();
  } else {
    scan_offsets<NTV>(seq_lens, sOff, sW, B, L, window);
    const int total = sOff[B];
    int tpc = (total + gridDim.x - 1) / gridDim.x;
    tpc = (tpc + TILE - 1) / TILE * TILE;
    if (blockIdx.x == 0 && hp == 0) {
      for (int bb = tid; bb < B; bb += NTV) {
        int f = sOff[bb] / tpc, l2 = (sOff[bb + 1] - 1) / tpc;
        meta[2 * bb] = f + bb;
        meta[2 * bb + 1] = l2 - f + 1;
      }
    }
    const int c0 = blockIdx.x * tpc, c1 = min(c0 + tpc, total);
    if (c0 >= c1) return;
    int blo = 0, bhi = B - 1;
    while (blo < bhi) {
      int mid = (blo + bhi + 1) >> 1;
      if (sOff[mid] <= c0) blo = mid; else bhi = mid - 1;
    }
    for (int b = blo; b < B && sOff[b] < c1; ++b) {
      const int seq = seq_lens[b];
      const int st = window ? max(0, seq - window + 1) : 0;
      segment(b, seq, st + max(c0, sOff[b]) - sOff[b], st + min(c1, sOff[b + 1]) - sOff[b]);
      write_partials<ROWS, NTV>(sRed, part_o, part_ml, blockIdx.x + b, npairs, hp);
      __syncthreads();
    }
  }
}
template <bool P1> __global__ void __launch_bounds__(256, 2) attn_ver(KARGS) { ver_body<4, P1, 1>(KPASS); }
template <bool P1> __global__ void __launch_bounds__(256, 2) __cluster_dims__(8, 1, 1) attn_ver_cl(KARGS) {
  ver_body<4, P1, 8>(KPASS);
}

// ============ verify, warp-specialized: 4 consumer warpgroups (2 per kv head, alternating tiles) + 1 producer ====
// The producer warpgroup gathers each tile's K/V rows with cp.async into a VP_ST-stage ring and signals full[stage] as
// its copies land. Consumer warpgroup (kh, par) takes the tiles of parity par: converts its head's V to f16
// (MN-major B of the PV wgmma), runs QK / online softmax / PV, and releases the stage. The two warpgroups of a
// head merge their partials through shared memory at the end of each slice.
#define VP_ST 8     // K/V stages (even: stage parity = tile parity)
#define VP_ST_HS 6  // head-split cluster mode: smaller receive buffer leaves room for more stages
#define HS_DIRECT_MAX 4  // HS clusters up to this size push per-warpgroup records (no in-CTA merge)
#define VP_THREADS 640
#define VP_PA 8     // page entries are fetched this many tiles ahead of their rows
#define VP_RING 16
__device__ __forceinline__ void mbar_init(u32 a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n)); }
template <int OFF> __device__ __forceinline__ void mbar_arrive_one(u32 a) {
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\n@p mbarrier.arrive.shared::cta.b64 _, [%0 + %1];\n}\n"
               :: "r"(a), "n"(OFF) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 a, int parity) {
  u32 ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void rope8_pos(float* x, float pos, const float* __restrict__ inv_freq, int cc) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float sn, cs;
    sincosf(pos * inv_freq[cc * 4 + i], &sn, &cs);
    const float a = x[2 * i], b = x[2 * i + 1];
    x[2 * i] = a * cs - b * sn;
    x[2 * i + 1] = a * sn + b * cs;
  }
}

// CLU: one request per thread-block cluster (sliding windows; cluster size chosen at launch): the cluster's CTAs
// split the window, merge over DSMEM and write the gated output. Otherwise stream-K slices + attn_combine.
// HS (with CLU): the two kv heads of a pair go to separate clusters (blockIdx.y = 2 * pair + head); the four consumer
// warpgroups then all serve one head and take tiles of four parities (small batches: one tile each).
// ONE (one request on a full layer, stream-K grid): CTA c takes tiles c, c + G, c + 2G, ... of [0, seq + L), so its
// first page entries are requested while seq_lens is in flight (the table width only bounds those early requests)
// e4m3 P of attn_vp: P = 2^(s - m + VP_PB) with the reference max m moved only when a score exceeds it by VP_PT
// (log2), so P <= 2^8.8 < 448; FA3 uses offset 8 with an exact max (P <= 256)
#define VP_PB 5.f
#define VP_PT 3.8f
template <bool P1, bool CLU, bool HS, bool ONE = false> __global__ void __launch_bounds__(VP_THREADS, 1) attn_vp(KARGS) {
  constexpr int L = 8;
  const int TSTR = ONE ? (int)gridDim.x * TILE : TILE;  // distance between this CTA's consecutive tiles
  constexpr int ST = CLU ? (HS ? VP_ST_HS : 4) : VP_ST;   // K/V stages
  extern __shared__ u8 smem_raw[];
  u8* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  u8* sK = smem;                           // [ST][64 tok][128 B] e4m3, 128B swizzle (both heads)
  u8* sV8 = sK + ST * STAGE_BYTES;         // [ST][64 tok][128 B] e4m3, same layout
  u8* sVh = sV8 + ST * STAGE_BYTES;        // [4 warpgroups][64 tok][64] f16, 128B swizzle (MN-major B of PV)
  float* sMrg_early = (float*)(sVh + (ONE ? 2 : 4) * 8192);
  u8* sOnes = ONE ? (u8*)(sMrg_early + 2 * 64 * 68) : (sVh + 4 * 8192);  // ones column of [V | 1]
  u8* sQ = sOnes + ((CLU || ONE) ? 2048 : 8192);    // [64 rows][128 B] e4m3 (head kh at byte 64*kh), 128B swizzle
  int* sPg = (int*)(sQ + 8192);                      // [RING][64] page entries
  float* sMrg = ONE ? sMrg_early : (float*)(sPg + VP_RING * 64);        // [2 heads][64 rows][68]: partials of the par = 1 warpgroups
  float* sRecv = (float*)(sPg + VP_RING * 64) + (ONE ? 0 : 2 * 64 * 68);  // CLU: [ncl][rpc] 144-byte records pushed by the cluster's CTAs
  // HS with small clusters: every warpgroup pushes its own records into [sMrg, sGate) (<= 4 * 4 * 16 records)
  constexpr bool direct = HS;
  u16* sGate = (u16*)((u8*)sRecv + (CLU ? (HS ? 42 : 144) * 144 : 0));  // CLU: [rpc][64] gate logits of own rows
  float* sCS = (float*)(sGate + (CLU ? 64 * 64 : 0));  // CLU: [8 tokens][32 freqs] (cos, sin) of the RoPE angles
  const u32 bar0 = smem_u32(sCS + (CLU ? 512 : 0));    // full[ST], ekv[ST], newr, gate, cs: 8 B each
  int* sOff = (int*)(sCS + (CLU ? 512 : 0) + 2 * (2 * ST + 3));
  __shared__ int sW[VP_THREADS / 32];
  auto full = [&](int s) { return bar0 + 8 * s; };
  auto ekv = [&](int s) { return bar0 + 8 * (ST + s); };
  const u32 newr = bar0 + 8 * (2 * ST), gbar = bar0 + 8 * (2 * ST + 1), csb = bar0 + 8 * (2 * ST + 2);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int NPAR = HS ? 4 : 2;   // tile parities: consumer warpgroups per head
  constexpr int NR = HS ? 64 : 128;  // query rows of this CTA (HS: one kv head)
  const int hp = HS ? blockIdx.y >> 1 : blockIdx.y, npairs = HS ? gridDim.y >> 1 : gridDim.y;
  const int khc = HS ? (int)(blockIdx.y & 1) : 0;
  const int Hq = 8 * Hkv;
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  const u32 rowb = (u32)Hkv * 64u;
  const size_t row_bytes = (size_t)Hkv * 64;

  int b_first = 0, b_last = 0, c0 = 0, c1 = 0, rank = 0, ncl = 1;
  u32 mncl = 0;
  if constexpr (CLU) {
    rank = (int)cluster_ctarank();
    ncl = (int)cluster_nctarank();
    mncl = div_ncl_magic(ncl);
    b_first = b_last = div_ncl((int)blockIdx.x, mncl);
  }
  if constexpr (CLU) {  // the producer initializes the mbarriers before any global load of its own
    if (tid == VP_THREADS - 128) {
      for (int s = 0; s < ST; ++s) { mbar_init(full(s), 128); mbar_init(ekv(s), HS ? 4 : 8); }
      mbar_init(newr, 512);
      mbar_init(gbar, 128);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  // CLU or ONE: the slice's request is known up front, so the consumers load their raw queries / new rows before setup
  uint4 pre_q[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)}, pre_n = make_uint4(0, 0, 0, 0);
  int pre_seq = 0;
  if constexpr (CLU || ONE) {
    const int bq = CLU ? b_first : 0;
    if constexpr (ONE) {
      if (warp >= 16) {
        const int wtid = tid & 127, wlen = maxp << log2P;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int e = wtid + 128 * i, kt = e >> 6, r = e & 63, tp = blockIdx.x * TILE + kt * TSTR;
          int* dst = sPg + kt * 64 + r;
          if (P1) {
            cp_async4_p(smem_u32(dst), page_table + tp + r, tp + r < wlen);
          } else if (tp < wlen) {
            const int fp = tp >> log2P, np = ((min(tp + TILE, wlen) - 1) >> log2P) - fp + 1;
            cp_async4_p(smem_u32(dst), page_table + fp + r, r < np);
          }
          cp_commit(); cp_commit();
        }
      }
    }
    pre_seq = seq_lens[bq];
    if (warp < 16) {
      const int cw = warp >> 2, kh = HS ? khc : cw & 1, par = HS ? cw : cw >> 1, wtid = tid & 127, cc = wtid & 7;
      const int rr = CLU ? (((wtid >> 3) & ~7) | (((wtid >> 3) & 1) << 2) | ((wtid >> 4) & 3)) : (wtid >> 3);
#pragma unroll
      for (int pass = 0; pass < (HS ? 1 : 2); ++pass) {
        const int r = (HS ? 16 : 32) * par + pass * 16 + rr;
        pre_q[pass] = *(const uint4*)(qkv + (size_t)(bq * L + (r >> 3)) * qkv_stride + (hp * 16 + kh * 8 + (r & 7)) * 64 + cc * 8);
      }
      const int nr = HS ? wtid >> 3 : (kh * 128 + wtid) >> 3;
      const int njj = HS ? nr >> 1 : nr >> 2, nkind = HS ? nr & 1 : (nr >> 1) & 1, nkh = HS ? khc : nr & 1;
      if (par == 0)
        pre_n = *(const uint4*)(qkv + (size_t)(bq * L + njj) * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + cc * 8);
    }
  }

  // the producer does not wait for the consumers' setup: it arrives on barrier 10, the consumers sync on it
  if constexpr (CLU) { if (warp >= 16) bar_arrive_named(10, VP_THREADS); }
  if constexpr (CLU) {
    if (warp >= 16) {  // the producer's first VP_PA tiles of page entries, in one cp.async group (+ empty groups)
      const int wtid = tid & 127;
      const int st = window ? max(0, pre_seq - window + 1) : 0, n = pre_seq + L - st;
      const int chunk = (div_ncl(n + ncl - 1, mncl) + TILE - 1) & ~(TILE - 1);
      const int p0 = st + min(n, rank * chunk), p1 = st + min(n, rank * chunk + chunk);
      const int* pt = page_table + (size_t)b_first * maxp;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int e = wtid + 128 * i, kt = e >> 6, r = e & 63, tp = p0 + kt * TILE;
        int* dst = sPg + kt * 64 + r;
        if (P1) {
          cp_async4_p(smem_u32(dst), pt + tp + r, tp + r < p1);
        } else if (tp < p1) {
          const int fp = tp >> log2P, np = ((min(tp + TILE, p1) - 1) >> log2P) - fp + 1;
          cp_async4_p(smem_u32(dst), pt + fp + r, r < np);
        }
        cp_commit(); cp_commit();
      }
    }
  }

  if constexpr (CLU || ONE) {
    if (tid < 128) {
      const int r = (tid >> 3) & 7, phys = tid & 7;
      *(uint4*)(sOnes + tid * 16) = ((phys ^ r) == 0) ? make_uint4(0x3C00u, 0u, 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
    }
  } else {
    for (int ci = tid; ci < 512; ci += VP_THREADS) {
      const int r = (ci >> 3) & 7, phys = ci & 7;
      *(uint4*)(sOnes + ci * 16) = ((phys ^ r) == 0) ? make_uint4(0x3C00u, 0u, 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (!CLU && tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(full(s), 128); mbar_init(ekv(s), HS ? 4 : 8); }
    mbar_init(newr, 512);
    mbar_init(gbar, 128);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // this CTA's slices: requests b_first..b_last, request b covering positions range(b) = [p0, p1)
  if constexpr (CLU) {
    if (warp < 16) bar_named(10, VP_THREADS);  // the producer's mbarrier init and the ones column, before the consumers
  } else if constexpr (ONE) {
    __syncthreads();  // mbarrier/ones initialization before producer and consumer use
  } else {
    scan_offsets<VP_THREADS>(seq_lens, sOff, sW, B, L, 0, hp, meta);
    c0 = sW[0];
    c1 = sW[1];
    if (c0 >= c1) return;
    b_first = sW[2];
    b_last = sW[3];
  }
  auto range = [&](int b, int seq, int& p0, int& p1) {
    if constexpr (CLU) {
      const int st = window ? max(0, seq - window + 1) : 0;
      const int n = seq + L - st, chunk = (div_ncl(n + ncl - 1, mncl) + TILE - 1) & ~(TILE - 1);
      p0 = st + min(n, rank * chunk);
      p1 = st + min(n, rank * chunk + chunk);
    } else if constexpr (ONE) {
      p0 = blockIdx.x * TILE;
      p1 = seq + L;
    } else {
      p0 = max(c0, sOff[b]) - sOff[b];
      p1 = min(min(c1, sOff[b + 1]) - sOff[b], seq + L);
    }
  };
  // tiles of [p0, p1) at p0, p0 + TSTR, ...
  auto count_tiles = [&](int p0, int p1) { return ONE ? max(0, (p1 - p0 + TSTR - 1) / TSTR) : (p1 - p0 + TILE - 1) / TILE; };

  if (warp >= 16) {
    // ---------------- producer warpgroup: chunk cc of rows rp, rp + 16, rp + 32, rp + 48 of every tile ----------------
    // (8 threads per 128-byte row: each cp.async instruction covers four whole rows). Page entries go through a
    // shared ring, VP_PA tiles ahead of their rows.
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    constexpr bool WPG = !CLU && !ONE && P1;
    const int wtid = tid & 127, pw = wtid >> 5, l16 = lane & 15, cc = wtid & 7, rp = wtid >> 3;
    const int pg_r = 64 * (lane >> 4) + 4 * pw + (l16 & 3) + 16 * (l16 >> 2);
    const int cc_kv = HS ? (4 * khc + (wtid & 3)) : cc, rp_kv = HS ? (wtid >> 2) : rp;
    constexpr int KVP = HS ? 2 : 4, RSTR = HS ? 32 : 16;
    const u32 off0 = rp_kv * 128 + ((cc_kv ^ (rp_kv & 7)) << 4);
    const u32 spg_rp = smem_u32(sPg + rp_kv), spg_wt = smem_u32(sPg + (WPG ? pg_r : wtid));
    const u8* kg = k_cache + hp * 128 + cc_kv * 16;
    const u8* vg = v_cache + hp * 128 + cc_kv * 16;

    int it = 0, seg = 0;
    for (int b = b_first; b <= b_last; ++b, ++seg) {
      const int seq = (CLU || ONE) ? pre_seq : seq_lens[b];
      int p0, p1;
      range(b, seq, p0, p1);
      const int ntiles = count_tiles(p0, p1);
      const int* pt = page_table + (size_t)b * maxp;
      auto issue_pages = [&](int k) {
        if constexpr (WPG) {
          if (((k & 1) == 0) && k < ntiles) {
            const int tp = p0 + k * TSTR;
            const u32 dst = spg_wt + ((k & (VP_RING - 1)) << 8);
            cp_async4_z(dst, pt + tp + pg_r, tp + pg_r < p1);
          }
        } else if (k < ntiles) {
          const int tp = p0 + k * TSTR;
          const u32 dst = spg_wt + ((k & (VP_RING - 1)) << 8);
          if (P1) {
            cp_async4_p(dst, pt + tp + wtid, wtid < 64 && tp + wtid < p1);
          } else {
            const int fp = tp >> log2P, n = ((min(tp + TILE, p1) - 1) >> log2P) - fp + 1;
            cp_async4_p(dst, pt + fp + wtid, wtid < n);
          }
        }
      };
      if constexpr (!CLU && !ONE) {
        if (!WPG && b > b_first) bar_named(7, 128);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int e = wtid + 128 * i, kt = WPG ? (2 * i) : (e >> 6), r = WPG ? pg_r : (e & 63);
          const int tp = p0 + kt * TILE;
          int* dst = sPg + kt * 64 + r;
          if (P1) {
            cp_async4_p(smem_u32(dst), pt + tp + r, tp + r < p1);
          } else if (tp < p1) {
            const int fp = tp >> log2P, np = ((min(tp + TILE, p1) - 1) >> log2P) - fp + 1;
            cp_async4_p(smem_u32(dst), pt + fp + r, r < np);
          }
          cp_commit(); cp_commit();
        }
      }
    if constexpr (CLU) {  // gate logits of the output rows this CTA owns: rows rank + ncl * i
      for (int i = rp; rank + ncl * i < NR; i += 16) {
        const int R = rank + ncl * i, r = R & 63;
        const u16* src = qkv + (size_t)(b_first * L + (r >> 3)) * qkv_stride + (Hq + 2 * Hkv) * 64 +
                         (hp * 16 + (HS ? khc : R >> 6) * 8 + (r & 7)) * 64 + cc * 8;
        cp_async16(smem_u32(sGate + i * 64 + cc * 8), src, 16);
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(gbar) : "memory");
    }
      bool waited = false;
      const int k_wait = max(0, (seq - p0) >> 6);
#pragma unroll 1
      for (int k = 0; k < ntiles; ++k) {
        const int gk = it + k, s = (u32)gk % ST, tp = p0 + k * TSTR;
        cp_wait<VP_PA - 1>();
        if constexpr (WPG) __syncwarp();
        else bar_named(7, 128);  // every producer thread's page entries of tile k have landed
        const u32 pga = spg_rp + ((k & (VP_RING - 1)) << 8);
        const int* pg = sPg + (k & (VP_RING - 1)) * 64;
        int prow[KVP];
        if (P1 && tp + TILE <= p1) {
#pragma unroll
          for (int i = 0; i < KVP; ++i) prow[i] = ld_shared_i32(pga + 4 * RSTR * i);
        }
        mbar_wait(ekv(s), (((u32)gk / ST) & 1) ^ 1);
        if constexpr (ONE) {
          if (!waited && tp + TILE > seq) { mbar_wait(newr, seg & 1); waited = true; }
        } else {
          if (k == k_wait) mbar_wait(newr, seg & 1);
        }
        const u32 dko = smem_u32(sK + s * STAGE_BYTES) + off0;
        if (P1 && tp + TILE <= p1) {
          if constexpr (HS) {
            const size_t s0 = (size_t)(u32)prow[0] * rowb, s1 = (size_t)(u32)prow[1] * rowb;
            cp_async16(dko, kg + s0, 16);
            cp_async16(dko + 128 * RSTR, kg + s1, 16);
            cp_async16(dko + ST * STAGE_BYTES, vg + s0, 16);
            cp_async16(dko + ST * STAGE_BYTES + 128 * RSTR, vg + s1, 16);
          } else {
#pragma unroll
            for (int i = 0; i < KVP; ++i) {
              cp_async16(dko + i * (128 * RSTR), mad_ptr(kg, prow[i], rowb), 16);
              cp_async16(dko + ST * STAGE_BYTES + i * (128 * RSTR), mad_ptr(vg, prow[i], rowb), 16);
            }
          }
        } else {
          int prow[KVP];
#pragma unroll
          for (int i = 0; i < KVP; ++i) {
            const int r = rp_kv + RSTR * i, p = tp + r;
            prow[i] = 0;
            if (p < p1) prow[i] = P1 ? ld_shared_i32(pga + 4 * RSTR * i) : (pg[(p >> log2P) - (tp >> log2P)] << log2P) + (p & ((1 << log2P) - 1));
          }
#pragma unroll
          for (int i = 0; i < KVP; ++i) {
            const int r = rp_kv + RSTR * i;
            const bool ok = tp + r < p1;
            const size_t src = (size_t)(u32)prow[i] * rowb;
            cp_async16(dko + i * (128 * RSTR), kg + src, ok ? 16 : 0);
            cp_async16(dko + ST * STAGE_BYTES + i * (128 * RSTR), vg + src, ok ? 16 : 0);
          }
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(full(s)) : "memory");
        issue_pages(k + VP_PA);
        cp_commit();
        if constexpr (ONE) { if (k == max(0, ntiles - 6)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
      }
      if constexpr (ONE) { if (ntiles == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
      it += ntiles;
    }
    if constexpr (!CLU && !ONE) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    cp_wait<0>();
    return;
  }

  // ---------------- consumers: warpgroup cw = 2 * par + kh ----------------
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int cw = __shfl_sync(0xffffffffu, warp >> 2, 0), kh = HS ? khc : cw & 1, par = HS ? cw : cw >> 1;
  const int wtid = tid & 127, w4 = warp & 3, g = lane >> 2, t = lane & 3;
  u32 fbar0 = full(0);
  const float csc = qk_scale * kscale * 1.4426950408889634f, icsc = rcp_f32(csc);
  // wgmma descriptors as 32-bit halves: hi is the 1024-byte group stride and 128B swizzle, lo the address and LBO
  const u32 dhi = (u32)(gdesc(0) >> 32);
  u32 dq_lo = (u32)gdesc(smem_u32(sQ) + 64 * kh), dk_lo = (u32)gdesc(smem_u32(sK) + 64 * kh);
  const u32 vh_addr = (ONE && cw >= 2) ? smem_u32(sMrg + kh * 1024 * 4) : smem_u32(sVh + cw * 8192);
  // V^T for this warpgroup: [72 rows][64 B] e4m3, K-major B of the FP8 PV (64B swizzle: 16-byte chunk c of row n at
  // chunk c ^ ((n >> 1) & 3)); rows 0..63 = head dims, row 64 = ones (the tensor core sums P), rows 65..71 = 0.
  // Keys are in FA3's order (logical 4u + i of a 16-key block = physical 2u + (i & 1) + 8 (i >> 1)), so that the
  // QK accumulator registers are directly the e4m3 A fragments of the PV.
  const u32 dvt_lo = ((vh_addr & 0x3FFFF) >> 4) | (1u << 16), dvt_hi = 32u | (2u << 30);
  asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(vh_addr + 4096 + 4 * wtid), "r"(wtid < 16 ? 0x38383838u : 0u) : "memory");
  // transpose: warp w4 takes dims 16 w4 .. + 15 (chunk 4 kh + w4 of the V rows). ldmatrix.trans gives thread (g, t)
  // keys 2t, 2t+1 (+8, +9) x dims 2g, 2g+1; two byte permutes make the words of dims 2g / 2g+1 x logical keys
  // 4t..4t+3; stmatrix rows: matrix type 0 = dims 2r (r < 4) / 2r+1 (r >= 4), type 1 the others (conflict-free).
  u32 vrd = smem_u32(sV8) + lane * 128 + (((4 * kh + w4) ^ (lane & 7)) << 4);
  const int vmi = lane >> 3, vrr = lane & 7, vn = 16 * w4 + 2 * vrr + (((vrr >= 4) ? 1 : 0) ^ (vmi & 1));
  u32 vwr = vh_addr + vn * 64 + ((((vmi >> 1) ^ (vn >> 1)) & 3) << 4);
  const u32 vsel0 = (g < 4) ? 0x6420u : 0x7531u, vsel1 = vsel0 ^ 0x1111u;
  // queries: warpgroup (kh, par) normalizes rows 32 * par .. + 31 of head kh, 8 threads per row
  const int cc = wtid & 7, rr = CLU ? (((wtid >> 3) & ~7) | (((wtid >> 3) & 1) << 2) | ((wtid >> 4) & 3)) : (wtid >> 3);
  // new key/value rows: the par = 0 warpgroups, 8 threads per row
  const int nr = HS ? wtid >> 3 : (kh * 128 + wtid) >> 3, ncc = wtid & 7;
  const int njj = HS ? nr >> 1 : nr >> 2, nkind = HS ? nr & 1 : (nr >> 1) & 1, nkh = HS ? khc : nr & 1;
  int it = 0;
  for (int b = b_first; b <= b_last; ++b) {
    const int seq = (CLU || ONE) ? pre_seq : seq_lens[b];
    int p0, p1;
    range(b, seq, p0, p1);
    const int ntiles = count_tiles(p0, p1);
    {
      const bool has_new = ONE || (p1 > seq);
      uint4 qraw[2] = {pre_q[0], pre_q[1]}, nraw = pre_n;
      if constexpr (!CLU && !ONE) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int r = 32 * par + pass * 16 + rr, j = r >> 3, gq = r & 7;
          qraw[pass] = *(const uint4*)(qkv + (size_t)(b * L + j) * qkv_stride + (hp * 16 + kh * 8 + gq) * 64 + cc * 8);
        }
        if (par == 0 && has_new)
          nraw = *(const uint4*)(qkv + (size_t)(b * L + njj) * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + ncc * 8);
      }
      const bool nact = par == 0 && has_new && (seq + njj >= p0) && (seq + njj < p1) && (!ONE || (seq + njj - p0) % TSTR < TILE);
      if constexpr (CLU && HS) {
        if (rope && (w4 & 1) == 0) {
          const int pos_j = 2 * par + (w4 >> 1);
          float sn, cs;
          fast_sincosf((float)(seq + pos_j) * inv_freq[lane], &sn, &cs);
          *(float2*)(sCS + pos_j * 64 + scs_off(lane)) = make_float2(cs, sn);
        }
        const int r = 16 * par + rr, j = r >> 3;
        float x[8];
        unpack8(qraw[0], x);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] *= rs;
        if (rope) {
          if (has_new) bar_named(8, 512);
          else bar_named(1 + par, 128);
          rope8_cs(x, sCS + j * 64, cc);
        }
        uint2 wv;
        wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
        wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
        *(uint2*)(sQ + r * 128 + (((4 * kh + (cc >> 1)) ^ (r & 7)) << 4) + (cc & 1) * 8) = wv;
      } else {
        if (CLU && rope) {
          if (tid < 256) {
            float sn, cs;
            fast_sincosf((float)(seq + (tid >> 5)) * inv_freq[tid & 31], &sn, &cs);
            *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
          }
          bar_named(8, 512);
        }
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int r = 32 * par + pass * 16 + rr, j = r >> 3;
          float x[8];
          unpack8(qraw[pass], x);
          float ss = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
          ss += __shfl_xor_sync(0xffffffffu, ss, 1);
          ss += __shfl_xor_sync(0xffffffffu, ss, 2);
          ss += __shfl_xor_sync(0xffffffffu, ss, 4);
          const float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
          for (int i = 0; i < 8; ++i) x[i] *= rs;
          if (CLU && rope) rope8_cs(x, sCS + j * 64, cc);
          uint2 wv;
          wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
          wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
          *(uint2*)(sQ + r * 128 + (((4 * kh + (cc >> 1)) ^ (r & 7)) << 4) + (cc & 1) * 8) = wv;
        }
      }
      fence_async_smem();  // the query rows, before the cache stores below (the fence would wait for them)
      if (par == 0 && has_new) {  // the block's new key/value rows inside this slice -> the cache (the producer gathers them)
        float x[8];
        unpack8(nraw, x);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (nkind == 0) {
          const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
          for (int i = 0; i < 8; ++i) x[i] *= r;
          if (CLU && rope && nact) rope8_cs(x, sCS + njj * 64, ncc);
        }
        const float inv = rcp_f32(nkind ? vscale : kscale);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] *= inv;
        if (nact) {
          uint2 wv;
          wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
          wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
          u8* dst = (nkind ? v_cache : k_cache) + (size_t)cache_loc[b * L + njj] * row_bytes + (hp * 2 + nkh) * 64 + ncc * 8;
          *(uint2*)dst = wv;
        }
      }
      mbar_arrive(newr);
      if constexpr (HS) bar_named(9, 512);  // the four warpgroups have written the head's query rows
      else bar_named(5 + kh, 256);          // both warpgroups of head kh have written their query rows
    }

    const int jq0 = 2 * w4;
    const int qhi0 = seq + jq0, qhi1 = seq + jq0 + 1;
    const int qlo0 = (CLU && window) ? qhi0 - window + 1 : 0;
    float m_run[2] = {-INFINITY, -INFINITY};
    u32 cbh[2] = {0x66606660u, 0x66606660u};  // f16x2 byte-domain constants 1632 - 8 m_q (m_q = -inf: 1632)
    float thr[2] = {-INFINITY, -INFINITY};  // raw scores above (m_run + VP_PT) / csc trigger a rescale
    float o[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;
    // tiles [gk_lo, gk_hi) need no mask: past the window start and wholly before min(p1, seq + 1)
    const int gk_hi = ONE ? it + (min(p1, seq + 1) - TILE - p0 >= 0 ? (min(p1, seq + 1) - TILE - p0) / TSTR + 1 : 0)
                          : it + max(0, min(p1, seq + 1) - p0) / TILE;
    const int gk_lo = (CLU && window) ? it + (max(0, seq + L - window - p0 + TILE - 1) >> 6) : it;
#pragma unroll 1
    for (int gk = it + ((par - it) & (NPAR - 1)); gk < it + ntiles; gk += NPAR) {
      const int s = (u32)gk % ST;
      const u32 fb = fbar0 + 8 * s;
      asm volatile("" : "+r"(vrd), "+r"(vwr));
      if constexpr (ONE) { if (gk + 3 * NPAR >= it + ntiles) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
      mbar_wait(fb, ((u32)gk / ST) & 1);
      const u32 ra = vrd + s * STAGE_BYTES;
      u32 d0, d1, d2, d3, e0, e1, e2, e3;
      ldsm_x4_t(ra, d0, d1, d2, d3);
      ldsm_x4_t(ra + 32 * 128, e0, e1, e2, e3);
      wg_wait<0>();  // this warpgroup's previous PV has finished reading V^T
      fence_acc<36>(o);
      stsm_x4(vwr, prmt(d0, d1, vsel0), prmt(d0, d1, vsel1), prmt(d2, d3, vsel0), prmt(d2, d3, vsel1));
      stsm_x4(vwr ^ 32u, prmt(e0, e1, vsel0), prmt(e0, e1, vsel1), prmt(e2, e3, vsel0), prmt(e2, e3, vsel1));
      // S in f16 (scores are bounded by |q| |k| <= 8 * 8 / kscale: no overflow): two scores per register
      u32 sh[16];
      const u32 dks = dk_lo + s * (STAGE_BYTES >> 4);
      fence_u32<16>(sh);
      wg_fence();
      wgmma_qk_h(sh, dq_lo, dhi, dks, dhi, 0);
      wgmma_qk_h(sh, dq_lo + 2, dhi, dks + 2, dhi, 1);
      wg_commit();
      fence_u32<16>(sh);
      wg_wait<0>();
      fence_u32<16>(sh);
      mbar_arrive_one<8 * ST>(fb);  // K read by the QK, V read by the conversion: the stage is free

      if (gk >= gk_hi || (CLU && gk < gk_lo)) {
        const int tpos0 = p0 + (gk - it) * TSTR;
        if constexpr (CLU) {
          const int tpos = tpos0 + 2 * t;
          const int rem0 = min(p1 - 1, qhi0) - tpos, rem1 = min(p1 - 1, qhi1) - tpos;
          const int rlo0 = qlo0 - tpos;
#pragma unroll
          for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int c = 8 * j + (e & 1);
              if (!(((e >> 1) ? (c <= rem1) : (c <= rem0)) && (c - (e >> 1) >= rlo0)))
                sh[2 * j + (e >> 1)] = prmt(sh[2 * j + (e >> 1)], 0xFC00FC00u, (e & 1) ? 0x5410u : 0x3254u);
            }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int pos = tpos0 + 8 * j + 2 * t + (e & 1);
              const bool ok = pos < p1 && (pos <= ((e >> 1) ? qhi1 : qhi0));
              if (!ok) sh[2 * j + (e >> 1)] = prmt(sh[2 * j + (e >> 1)], 0xFC00FC00u, (e & 1) ? 0x5410u : 0x3254u);
            }
        }
      }
      // lazy rescale: P stays <= 2^14 in f16 until a row's max grows by 6; each thread checks its own scores
      // against the row threshold, and only a growing warp reduces the row maxima across the quad
      float tmx[2];
      bool grow = false;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const u32 m01 = hmax2u(sh[hf], sh[2 + hf]), m23 = hmax2u(sh[4 + hf], sh[6 + hf]);
        const u32 m45 = hmax2u(sh[8 + hf], sh[10 + hf]), m67 = hmax2u(sh[12 + hf], sh[14 + hf]);
        tmx[hf] = hmax_lohi(hmax2u(hmax2u(m01, m23), hmax2u(m45, m67)));
        grow |= tmx[hf] > thr[hf];
      }
      if ((CLU || ONE) && gk < it + NPAR) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          float mx = tmx[hf];
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const float m_new = ref_quant_h(mx * csc, cbh[hf]);
          m_run[hf] = m_new;
          thr[hf] = (m_new + VP_PT) * icsc;
        }
      } else if (__any_sync(0xffffffffu, grow)) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          float mx = tmx[hf];
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          u32 cbn;
          const float m_q = ref_quant_h(mx * csc, cbn);
          const bool up = m_q > m_run[hf];
          const float m_new = up ? m_q : m_run[hf];
          if (up) cbh[hf] = cbn;
          const float mu = (m_new == -INFINITY) ? 0.f : m_new;
          const float corr = ex2(m_run[hf] - mu);
          m_run[hf] = m_new;
          thr[hf] = (m_new + VP_PT) * icsc;
#pragma unroll
          for (int nt = 0; nt < 9; ++nt) {
            o[4 * nt + 2 * hf] *= corr;
            o[4 * nt + 2 * hf + 1] *= corr;
          }
        }
      }
      // P = 2^(s csc - m + VP_PB) <= 2^8.8 < 448 as e4m3, computed in the byte domain: an e4m3 byte is
      // 8 (log2 P + 7) with a linear mantissa, so one FFMA puts round(8 log2 P + 56) into the low mantissa bits of
      // MAGIC + ... (m is a multiple of 1/8, so the constant is an exact integer), one max clamps it at byte 0
      // (P < 2^-7, masked keys), and byte permutes pack it. Per-key error 3.3% rms about a common factor (exact
      // e4m3 rounding: 2.7%); the factor cancels, and the tensor core's row sum adds up the same e4m3 values.
      // f16 magic 1536 = 1.5 * 2^10: the rounded byte lands in the low mantissa bits (constant exact: |.| <= 2048)
      const u32 MAGH = 0x66006600u, csc8h = f16x2_splat(8.f * csc);
      const u32 cb0 = cbh[0], cb1 = cbh[1];
      u32 pa[2][4];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sh[2 * j] = hmax2u(hfma2u(sh[2 * j], csc8h, cb0), MAGH);
        sh[2 * j + 1] = hmax2u(hfma2u(sh[2 * j + 1], csc8h, cb1), MAGH);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j0 = 4 * h;
        pa[h][0] = prmt(sh[2 * j0], sh[2 * j0 + 2], 0x6420u);
        pa[h][1] = prmt(sh[2 * j0 + 1], sh[2 * j0 + 3], 0x6420u);
        pa[h][2] = prmt(sh[2 * j0 + 4], sh[2 * j0 + 6], 0x6420u);
        pa[h][3] = prmt(sh[2 * j0 + 5], sh[2 * j0 + 7], 0x6420u);
      }
      fence_async_smem();
      fence_acc<36>(o);
      wg_fence();
#pragma unroll
      for (int h = 0; h < 2; ++h) wgmma_pv72_e4m3(o, pa[h][0], pa[h][1], pa[h][2], pa[h][3], dvt_lo + 2 * h, dvt_hi);
      wg_commit();
      fence_acc<36>(o);
    }
    if constexpr (!CLU) { if (b == b_last && (!ONE || ntiles < 3 * NPAR)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
    u32 d_dst[2];
    int d_sidx = 0;
    if constexpr (direct) {
      const int rpc = div_ncl(NR + ncl - 1, mncl);
      d_sidx = cw * ncl + rank;
      const u32 rbase = smem_u32(sMrg) + d_sidx * (rpc * 144 + 16);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        int R = 16 * w4 + 8 * hf + g;
        asm volatile("" : "+r"(R));
        const int qR = div_ncl(R, mncl), rR = R - qR * ncl;
        d_dst[hf] = mapa_shared(rbase + qR * 144, rR);
      }
      asm volatile("" : "+r"(d_dst[0]), "+r"(d_dst[1]));
    }
    wg_wait<0>();
    fence_acc<36>(o);
    if (direct) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        u32 pk[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) pk[nt] = pack_bf16(o[4 * nt + 2 * hf], o[4 * nt + 2 * hf + 1]);
        const u32 dst = d_dst[hf];
        asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst + 32 * t), "r"(pk[0]), "r"(pk[1]),
                     "r"(pk[2]), "r"(pk[3]) : "memory");
        asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst + 32 * t + 16), "r"(pk[4]),
                     "r"(pk[5]), "r"(pk[6]), "r"(pk[7]) : "memory");
        if (t == 0)
          asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};\n" :: "r"(dst + 128 + 8 * ((d_sidx >> 3) & 1)), "f"(m_run[hf]), "f"(o[32 + 2 * hf]) : "memory");
      }
    } else if constexpr (HS) {
      // four warpgroups, one head: WG1 -> A, WG3 -> B; WG0 += A, WG2 += B; WG2 -> A; WG0 += A, normalized
      auto put_rows = [&](float* base) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          float* d = base + (16 * w4 + 8 * hf + g) * 68;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) *(float2*)(d + 8 * nt + 2 * t) = make_float2(o[4 * nt + 2 * hf], o[4 * nt + 2 * hf + 1]);
          if (t == 0) *(float2*)(d + 64) = make_float2(m_run[hf], o[32 + 2 * hf]);
        }
      };
      auto add_rows = [&](const float* base) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const float* sr = base + (16 * w4 + 8 * hf + g) * 68;
          const float m1 = sr[64], l1 = sr[65];
          const float m = fmaxf(m_run[hf], m1);
          const float mu = (m == -INFINITY) ? 0.f : m;
          const float a0 = ex2(m_run[hf] - mu), a1 = ex2(m1 - mu);
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const float2 v1 = *(const float2*)(sr + 8 * nt + 2 * t);
            o[4 * nt + 2 * hf] = o[4 * nt + 2 * hf] * a0 + v1.x * a1;
            o[4 * nt + 2 * hf + 1] = o[4 * nt + 2 * hf + 1] * a0 + v1.y * a1;
          }
          o[32 + 2 * hf] = o[32 + 2 * hf] * a0 + l1 * a1;
          m_run[hf] = m;
        }
      };
      float* rA = sMrg;
      float* rB = sMrg + 64 * 68;
      if (cw == 1) put_rows(rA);
      if (cw == 3) put_rows(rB);
      bar_named(9, 512);
      if (cw == 0) add_rows(rA);
      if (cw == 2) add_rows(rB);
      bar_named(9, 512);
      if (cw == 2) put_rows(rA);
      bar_named(9, 512);
      if (cw == 0) {
        add_rows(rA);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {  // normalize by the row sum (held by the quad's t == 0 lane)
          const float inv = o[32 + 2 * hf] > 0.f ? rcp_f32(o[32 + 2 * hf]) : 0.f;
          const float invq = __shfl_sync(0xffffffffu, inv, lane & ~3);
          const float lq = __shfl_sync(0xffffffffu, o[32 + 2 * hf], lane & ~3);
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) { o[4 * nt + 2 * hf] *= invq; o[4 * nt + 2 * hf + 1] *= invq; }
          o[32 + 2 * hf] = lq;
        }
      }
    } else if constexpr (ONE) {
    // merge the two warpgroups of head kh, write the slice's partial (O, max, sum)
    const int ewt = 32 * w4 + 4 * g + t;
    float4* sm_o = (float4*)sMrg + kh * 1024 + ewt;
    float4* sm_ml = (float4*)sMrg + 2048 + kh * 32 + 8 * w4 + g;
    if (par == 1) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
        sm_o[nt * 128] = make_float4(o[4 * nt], o[4 * nt + 1], o[4 * nt + 2], o[4 * nt + 3]);
      if (t == 0) *sm_ml = make_float4(m_run[0], o[32], m_run[1], o[34]);
    }
    bar_named(5 + kh, 256);
    if (par == 0) {
      const float4 ml1 = *sm_ml;
      const float m0 = fmaxf(m_run[0], ml1.x), mu0 = (m0 == -INFINITY) ? 0.f : m0;
      const float a0_0 = ex2(m_run[0] - mu0), a1_0 = ex2(ml1.x - mu0);
      const float m1 = fmaxf(m_run[1], ml1.z), mu1 = (m1 == -INFINITY) ? 0.f : m1;
      const float a0_1 = ex2(m_run[1] - mu1), a1_1 = ex2(ml1.z - mu1);
      const int prow0 = kh * 64 + 16 * w4 + g;
      const int slot = blockIdx.x + b;
      u32* po = (u32*)part_o + (size_t)(slot * npairs + hp) * 128 * 32 + prow0 * 32 + 4 * t;
      float* pml = part_ml + (size_t)(slot * npairs + hp) * 128 * 2 + prow0 * 2;
#pragma unroll
      for (int g2 = 0; g2 < 2; ++g2) {
        const float4 v0 = sm_o[(4 * g2 + 0) * 128];
        const float4 v1 = sm_o[(4 * g2 + 1) * 128];
        const float4 v2 = sm_o[(4 * g2 + 2) * 128];
        const float4 v3 = sm_o[(4 * g2 + 3) * 128];
        const int b0 = 16 * g2;
        *(uint4*)(po + 16 * g2) = make_uint4(
            pack_bf16(o[b0 + 0] * a0_0 + v0.x * a1_0, o[b0 + 1] * a0_0 + v0.y * a1_0),
            pack_bf16(o[b0 + 4] * a0_0 + v1.x * a1_0, o[b0 + 5] * a0_0 + v1.y * a1_0),
            pack_bf16(o[b0 + 8] * a0_0 + v2.x * a1_0, o[b0 + 9] * a0_0 + v2.y * a1_0),
            pack_bf16(o[b0 + 12] * a0_0 + v3.x * a1_0, o[b0 + 13] * a0_0 + v3.y * a1_0));
        *(uint4*)(po + 8 * 32 + 16 * g2) = make_uint4(
            pack_bf16(o[b0 + 2] * a0_1 + v0.z * a1_1, o[b0 + 3] * a0_1 + v0.w * a1_1),
            pack_bf16(o[b0 + 6] * a0_1 + v1.z * a1_1, o[b0 + 7] * a0_1 + v1.w * a1_1),
            pack_bf16(o[b0 + 10] * a0_1 + v2.z * a1_1, o[b0 + 11] * a0_1 + v2.w * a1_1),
            pack_bf16(o[b0 + 14] * a0_1 + v3.z * a1_1, o[b0 + 15] * a0_1 + v3.w * a1_1));
      }
      if (t == 0) {
        *(float2*)pml = make_float2(m0, o[32] * a0_0 + ml1.y * a1_0);
        *(float2*)(pml + 16) = make_float2(m1, o[34] * a0_1 + ml1.w * a1_1);
      }
    }
    } else {
    // merge the two warpgroups of head kh, write the slice's partial (O, max, sum)
    float* mrow[2];
    const int sc_swz = 8 * (t ^ ((g & 1) << 1));
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) mrow[hf] = sMrg + (kh * 64 + 16 * w4 + 8 * hf + g) * 68;
    if (par == 1) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        float* d = mrow[hf] + sc_swz;
        *(float4*)d = make_float4(o[0 + 2 * hf], o[1 + 2 * hf], o[4 + 2 * hf], o[5 + 2 * hf]);
        *(float4*)(d + 4) = make_float4(o[8 + 2 * hf], o[9 + 2 * hf], o[12 + 2 * hf], o[13 + 2 * hf]);
        *(float4*)(d + 32) = make_float4(o[16 + 2 * hf], o[17 + 2 * hf], o[20 + 2 * hf], o[21 + 2 * hf]);
        *(float4*)(d + 36) = make_float4(o[24 + 2 * hf], o[25 + 2 * hf], o[28 + 2 * hf], o[29 + 2 * hf]);
        if (t == 0) *(float2*)(mrow[hf] + 64) = make_float2(m_run[hf], o[32 + 2 * hf]);  // column 64: the row sum
      }
    }
    bar_named(5 + kh, 256);
    if (par == 0) {
      const int slot = blockIdx.x + b;
      u32* po = (u32*)part_o + (size_t)(slot * npairs + hp) * 128 * 32;
      float* pml = part_ml + (size_t)(slot * npairs + hp) * 128 * 2;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float2 ml1 = *(const float2*)(mrow[hf] + 64);
        const float m1 = ml1.x, l1 = ml1.y;
        const float m = fmaxf(m_run[hf], m1);
        const float mu = (m == -INFINITY) ? 0.f : m;
        const float a0 = ex2(m_run[hf] - mu), a1 = ex2(m1 - mu);
        const int prow = kh * 64 + 16 * w4 + 8 * hf + g;
        if constexpr (CLU) {  // merged row kept in o (normalized by its sum), max / sum in m_run / o[32 + 2 hf]
          const float lsum = o[32 + 2 * hf] * a0 + l1 * a1;
          const float inv = lsum > 0.f ? rcp_f32(lsum) : 0.f;
          const float invq = __shfl_sync(0xffffffffu, inv, lane & ~3);
#pragma unroll
          for (int g4 = 0; g4 < 4; ++g4) {
            const float4 v1 = *(const float4*)(mrow[hf] + sc_swz + 32 * (g4 >> 1) + 4 * (g4 & 1));
            const int b0 = 8 * g4 + 2 * hf;
            o[b0] = (o[b0] * a0 + v1.x * a1) * invq;
            o[b0 + 1] = (o[b0 + 1] * a0 + v1.y * a1) * invq;
            o[b0 + 4] = (o[b0 + 4] * a0 + v1.z * a1) * invq;
            o[b0 + 5] = (o[b0 + 5] * a0 + v1.w * a1) * invq;
          }
          m_run[hf] = m;
          o[32 + 2 * hf] = lsum;
        } else {
#pragma unroll
          for (int g2 = 0; g2 < 2; ++g2) {
            const float4 v0 = *(const float4*)(mrow[hf] + sc_swz + 32 * g2);
            const float4 v1 = *(const float4*)(mrow[hf] + sc_swz + 32 * g2 + 4);
            const int b0 = 16 * g2 + 2 * hf;
            *(uint4*)(po + prow * 32 + 16 * g2 + 4 * t) = make_uint4(
                pack_bf16(o[b0] * a0 + v0.x * a1, o[b0 + 1] * a0 + v0.y * a1),
                pack_bf16(o[b0 + 4] * a0 + v0.z * a1, o[b0 + 5] * a0 + v0.w * a1),
                pack_bf16(o[b0 + 8] * a0 + v1.x * a1, o[b0 + 9] * a0 + v1.y * a1),
                pack_bf16(o[b0 + 12] * a0 + v1.z * a1, o[b0 + 13] * a0 + v1.w * a1));
          }
          if (t == 0) *(float2*)(pml + prow * 2) = make_float2(m, o[32 + 2 * hf] * a0 + l1 * a1);
        }
      }
    }
    if constexpr (!CLU && !ONE) { if (b < b_last) bar_named(5 + kh, 256); }  // the merge rows are free again
    }
    if (CLU && !direct) {  // 144-byte records f16 O / l [64] | m | l of the merged rows
      bar_named(9, 512);  // every warp has read the par = 1 rows: the staging area is free
      if (HS ? cw == 0 : par == 0) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          u8* rec = (u8*)(sMrg + 32 * 68) + ((HS ? 0 : kh * 64) + 16 * w4 + 8 * hf + g) * 144;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) *(u32*)(rec + 2 * (8 * nt + 2 * t)) = pack_f16(o[4 * nt + 2 * hf], o[4 * nt + 2 * hf + 1]);
          if (t == 0) *(float2*)(rec + 128) = make_float2(m_run[hf], o[32 + 2 * hf]);
        }
      }
      bar_named(9, 512);
    }
    it += ntiles;
  }
  if constexpr (CLU) {
    // push each 144-byte record to its owner CTA (row R -> CTA R % ncl, slot rank, index R / ncl)
    const int bq = b_first, rpc = div_ncl(NR + ncl - 1, mncl);
    if (!direct) {
      const u8* recs = (const u8*)(sMrg + 32 * 68);
      const u32 rbase = smem_u32(sRecv);
      for (int e = tid; e < NR * 9; e += 512) {
        const int R = e / 9, c16 = e % 9, qR = div_ncl(R, mncl), rR = R - qR * ncl;
        const uint4 v = *(const uint4*)(recs + R * 144 + c16 * 16);
        const u32 dst = mapa_shared(rbase + (rank * rpc + qR) * 144 + c16 * 16, rR);
        asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
    }
    // every CTA of the cluster has pushed its rows: merge the rows this CTA owns (rank + ncl * i), one per warp
    mbar_wait(gbar, 0);
    const int uw = __shfl_sync(0xffffffffu, warp, 0);
    const float vs2 = vscale * vscale * (1.f / 64.f);
    if (direct && rpc > VP_THREADS / 32) {  // more owned rows than warps: two rows per warp in one pass
      // half-warp hh of warp uw merges row i = i0 + hh (i0 = 2 uw + 32 k), lane hl holds dims 4 hl .. 4 hl + 3
      // (record words of lanes 2 hl, 2 hl + 1 of the 32-lane layout): every owned row in one pass
      const int hl = lane & 15, hh = lane >> 4, hb = lane & 16;
      const int nrec = 4 * ncl, cst = rpc * 144 + 16;
      const u8* rb = (const u8*)sMrg;
      const int ocA = 4 * (((2 * hl) & 3) * 8 + ((2 * hl) >> 2)), ocB = 4 * (((2 * hl + 1) & 3) * 8 + ((2 * hl + 1) >> 2));
      float sg[4] = {0.f, 0.f, 0.f, 0.f};
      if (rank + ncl * (2 * uw + hh) < NR) {
        const uint2 gw = *(const uint2*)(sGate + (2 * uw + hh) * 64 + 4 * hl);
        sg[0] = vscale * sigm(bf_lo(gw.x)); sg[1] = vscale * sigm(bf_hi(gw.x));
        sg[2] = vscale * sigm(bf_lo(gw.y)); sg[3] = vscale * sigm(bf_hi(gw.y));
        asm volatile("" : "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]));
      }
      cluster_sync();
#pragma unroll 1
      for (int i0 = 2 * uw; rank + ncl * i0 < NR; i0 += 32) {
        const int i = i0 + hh;
        const bool act = rank + ncl * i < NR;
        const int R = rank + ncl * i, r = R & 63, j = r >> 3, gq = r & 7;
        const int h = hp * 16 + khc * 8 + gq;
        const size_t tok = (size_t)bq * L + j;
        if (i0 > 2 * uw && act) {
          const uint2 gw = *(const uint2*)(sGate + i * 64 + 4 * hl);
          sg[0] = vscale * sigm(bf_lo(gw.x)); sg[1] = vscale * sigm(bf_hi(gw.x));
          sg[2] = vscale * sigm(bf_lo(gw.y)); sg[3] = vscale * sigm(bf_hi(gw.y));
        }
        const u8* r0 = rb + (act ? i : i0) * 144;
        u32 qa[4], qb[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) { qa[c] = *(const u32*)(r0 + c * cst + ocA); qb[c] = *(const u32*)(r0 + c * cst + ocB); }
        float mc0 = -INFINITY, lc0 = 0.f, mc1 = -INFINITY, lc1 = 0.f;
        if (hl < nrec) {
          const float2 ml = *(const float2*)(r0 + hl * cst + 128 + 8 * ((hl >> 3) & 1));
          mc0 = ml.x; lc0 = ml.y;
        }
        if (hl + 16 < nrec) {
          const float2 ml = *(const float2*)(r0 + (hl + 16) * cst + 128 + 8 * (((hl + 16) >> 3) & 1));
          mc1 = ml.x; lc1 = ml.y;
        }
        float M = fmaxf(mc0, mc1);
#pragma unroll
        for (int sh = 8; sh; sh >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, sh));
        const float Mu = (M == -INFINITY) ? 0.f : M;
        const float ac0 = hl < nrec ? ex2(mc0 - Mu) : 0.f, ac1 = hl + 16 < nrec ? ex2(mc1 - Mu) : 0.f;
        float lsum = ac0 * lc0 + ac1 * lc1;
#pragma unroll
        for (int sh = 8; sh; sh >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, sh);
        float oa[4], pa4[4];
        {
          const float w0 = __shfl_sync(0xffffffffu, ac0, hb), w1 = __shfl_sync(0xffffffffu, ac0, hb | 1);
          const float w2 = __shfl_sync(0xffffffffu, ac0, hb | 2), w3 = __shfl_sync(0xffffffffu, ac0, hb | 3);
          oa[0] = w0 * bf_lo(qa[0]) + w2 * bf_lo(qa[2]); oa[1] = w0 * bf_hi(qa[0]) + w2 * bf_hi(qa[2]);
          oa[2] = w0 * bf_lo(qb[0]) + w2 * bf_lo(qb[2]); oa[3] = w0 * bf_hi(qb[0]) + w2 * bf_hi(qb[2]);
          pa4[0] = w1 * bf_lo(qa[1]) + w3 * bf_lo(qa[3]); pa4[1] = w1 * bf_hi(qa[1]) + w3 * bf_hi(qa[3]);
          pa4[2] = w1 * bf_lo(qb[1]) + w3 * bf_lo(qb[3]); pa4[3] = w1 * bf_hi(qb[1]) + w3 * bf_hi(qb[3]);
        }
#pragma unroll 1
        for (int c = 4; c < nrec; c += 4) {
          const u8* rc = r0 + c * cst;
          u32 va[4], vb[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) { va[e] = *(const u32*)(rc + e * cst + ocA); vb[e] = *(const u32*)(rc + e * cst + ocB); }
          const float src = c < 16 ? ac0 : ac1;
          const int cb = hb | (c & 15);
          const float w0 = __shfl_sync(0xffffffffu, src, cb), w1 = __shfl_sync(0xffffffffu, src, cb + 1);
          const float w2 = __shfl_sync(0xffffffffu, src, cb + 2), w3 = __shfl_sync(0xffffffffu, src, cb + 3);
          oa[0] += w0 * bf_lo(va[0]) + w2 * bf_lo(va[2]); oa[1] += w0 * bf_hi(va[0]) + w2 * bf_hi(va[2]);
          oa[2] += w0 * bf_lo(vb[0]) + w2 * bf_lo(vb[2]); oa[3] += w0 * bf_hi(vb[0]) + w2 * bf_hi(vb[2]);
          pa4[0] += w1 * bf_lo(va[1]) + w3 * bf_lo(va[3]); pa4[1] += w1 * bf_hi(va[1]) + w3 * bf_hi(va[3]);
          pa4[2] += w1 * bf_lo(vb[1]) + w3 * bf_lo(vb[3]); pa4[3] += w1 * bf_hi(vb[1]) + w3 * bf_hi(vb[3]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) oa[e] += pa4[e];
        float ss = oa[0] * oa[0] + oa[1] * oa[1] + oa[2] * oa[2] + oa[3] * oa[3];
#pragma unroll
        for (int sh = 8; sh; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
        const float sc2 = rsqrt_f32(ss * vs2 + eps * lsum * lsum);
        if (act)
          *(uint2*)(out + (tok * Hq + h) * 64 + 4 * hl) = make_uint2(pack_bf16(oa[0] * sc2 * sg[0], oa[1] * sc2 * sg[1]),
                                                                     pack_bf16(oa[2] * sc2 * sg[2], oa[3] * sc2 * sg[3]));
      }
    } else {
    float sg0 = 0.f, sg1 = 0.f;
    if (rank + ncl * uw < NR) {
      const u32 gw = *(const u32*)(sGate + uw * 64 + 2 * lane);
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      asm volatile("" : "+f"(sg0), "+f"(sg1));
    }
    cluster_sync();
    #pragma unroll 1
    for (int i = uw; rank + ncl * i < NR; i += 16) {
      const int R = rank + ncl * i, rkh = HS ? khc : R >> 6, r = R & 63, j = r >> 3, gq = r & 7;
      const int h = hp * 16 + rkh * 8 + gq;
      const size_t tok = (size_t)bq * L + j;
      u32 gw_i = 0;
      if (i > uw) gw_i = *(const u32*)(sGate + i * 64 + 2 * lane);
      const u8* rb = (const u8*)(direct ? sMrg : sRecv);
      const int nrec = direct ? 4 * ncl : ncl;  // direct: one record per (warpgroup, CTA), columns by lane
      const int ocol = direct ? 4 * ((lane & 3) * 8 + (lane >> 2)) : 4 * lane;
      const u8* r0 = rb + i * 144;
      const int cst = direct ? rpc * 144 + 16 : rpc * 144;
      // lane c < nrec <= 32 holds record c's max and sum; the warp reduces them, then sums the records' columns
      float mc = -INFINITY, lc = 0.f;
      if (lane < nrec) {
        const float2 ml = *(const float2*)(r0 + lane * cst + 128 + 8 * (direct ? ((lane >> 3) & 1) : 0));
        mc = ml.x;
        lc = ml.y;
      }
      const u8* rc0 = r0 + ocol;
      u32 ov0 = 0, ov1 = 0, ov2 = 0, ov3 = 0;
      if constexpr (direct) {
        ov0 = *(const u32*)rc0;
        ov1 = *(const u32*)(rc0 + cst);
        ov2 = *(const u32*)(rc0 + 2 * cst);
        ov3 = *(const u32*)(rc0 + 3 * cst);
      }
      float M = mc;
#pragma unroll
      for (int sh = 16; sh; sh >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, sh));
      const float Mu = (M == -INFINITY) ? 0.f : M;
      const float ac = lane < nrec ? ex2(mc - Mu) : 0.f;
      const float wc = ac * lc;
      float lsum = wc;
#pragma unroll
      for (int sh = 16; sh; sh >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, sh);
      float o0 = 0.f, o1 = 0.f, p0 = 0.f, p1 = 0.f;  // two independent sums over the records
      if constexpr (direct) {
        {
          const float w0 = __shfl_sync(0xffffffffu, ac, 0), w1 = __shfl_sync(0xffffffffu, ac, 1);
          const float w2 = __shfl_sync(0xffffffffu, ac, 2), w3 = __shfl_sync(0xffffffffu, ac, 3);
          o0 = w0 * bf_lo(ov0) + w2 * bf_lo(ov2);
          o1 = w0 * bf_hi(ov0) + w2 * bf_hi(ov2);
          p0 = w1 * bf_lo(ov1) + w3 * bf_lo(ov3);
          p1 = w1 * bf_hi(ov1) + w3 * bf_hi(ov3);
        }
#pragma unroll 1
        for (int c = 4; c < 4 * ncl; c += 4) {
          const u8* rc = rc0 + c * cst;
          const u32 v0 = *(const u32*)rc, v1 = *(const u32*)(rc + cst);
          const u32 v2 = *(const u32*)(rc + 2 * cst), v3 = *(const u32*)(rc + 3 * cst);
          const float w0 = __shfl_sync(0xffffffffu, ac, c), w1 = __shfl_sync(0xffffffffu, ac, c + 1);
          const float w2 = __shfl_sync(0xffffffffu, ac, c + 2), w3 = __shfl_sync(0xffffffffu, ac, c + 3);
          o0 += w0 * bf_lo(v0) + w2 * bf_lo(v2);
          o1 += w0 * bf_hi(v0) + w2 * bf_hi(v2);
          p0 += w1 * bf_lo(v1) + w3 * bf_lo(v3);
          p1 += w1 * bf_hi(v1) + w3 * bf_hi(v3);
        }
      } else {
#pragma unroll 4
        for (int c = 0; c < nrec; ++c) {
          const float w = __shfl_sync(0xffffffffu, wc, c);
          const u32 ov = *(const u32*)(r0 + c * cst + ocol);
          if (c & 1) { p0 += w * f16_lo(ov); p1 += w * f16_hi(ov); }
          else { o0 += w * f16_lo(ov); o1 += w * f16_hi(ov); }
        }
      }
      o0 += p0;
      o1 += p1;
      if (i > uw) {
        sg0 = vscale * sigm(bf_lo(gw_i));
        sg1 = vscale * sigm(bf_hi(gw_i));
      }
      // rmsnorm(o * inv) = o * inv * rsqrt(inv^2 mean(o^2) + eps): the square sum does not wait for the division
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int sh = 16; sh; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
      const float sc2 = rsqrt_f32(ss * vs2 + eps * lsum * lsum);
      *(u32*)(out + (tok * Hq + h) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
    }
  }
}

// ======================= decode (1 query token): mma.sync f16, 4 warps = 2 kv heads x 2 token halves ==========
template <int STAGES, bool P1, int CL, bool ONE = false>
__device__ __forceinline__ void dec_body(KARGS) {
  constexpr int L = 1;
  if constexpr (ONE) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  constexpr int ROWS = 16;
  constexpr int NTD = 128;
  extern __shared__ __align__(128) u8 smem[];
  u8* sK = smem;
  u8* sV = smem + STAGES * STAGE_BYTES;
  float* sMrg = (float*)smem;                        // after the loop: [2][8][68]
  float* sRed = (float*)(smem + 8192);               // after the loop: [16][68]
  float* sCS = (float*)(sV + STAGES * STAGE_BYTES);  // [32][2]
  int* sPg = (int*)(sCS + (CL > 1 ? 64 : 0));        // [RING][64]
  u8* sNew = (u8*)(sPg + RING * 64);                 // [2][128] new K and V rows
  u8* sQ = ONE ? (sNew + 2048) : (sV + (STAGES - 1) * STAGE_BYTES);
  int* sOff = (int*)(sNew + (ONE ? 6144 : 256));
  __shared__ int sW[4];

  const int tid = threadIdx.x, lane = tid & 31, warp = ONE ? (tid >> 5) : __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, t = lane & 3;
  const int hp = blockIdx.y, npairs = gridDim.y;
  const int Hq = 8 * Hkv;
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  const int kh = warp & 1, thalf = tid >> 6, tb = (warp >> 1) * 32;  // kv head, token half of each tile
  const size_t row_bytes = (size_t)Hkv * 64;
  const u32 rowb = (u32)Hkv * 64u;
  const int cc = tid & 7, crow = tid >> 3, hrow = crow & 7;
  const u8* kg = k_cache + hp * 128 + cc * 16;
  const u8* vg = v_cache + hp * 128 + cc * 16;
  const int cp_off = ONE ? ((tb + hrow) * 128 + ((cc ^ swz(hrow)) << 4)) : (crow * 128 + ((cc ^ swz(crow)) << 4));
  const int k_off = (tb + g) * 128 + (((4 * kh + t) ^ swz(g)) << 4);
  const int cb = 4 * kh + (g >> 1), bo = (g & 1) * 8;
  const int va_off = tb * 128 + (2 * t) * 128 + ((cb ^ swz(2 * t)) << 4) + bo;
  const int vb_off = tb * 128 + (2 * t + 1) * 128 + ((cb ^ swz(2 * t + 1)) << 4) + bo;

  // tiles at p0, p0 + TSTR, ... below p1 (ONE: TSTR = G tiles, CTA c takes tiles c, c + G, ...; otherwise one
  // contiguous slice); p1pg >= p1 bounds the page entries fetched ahead (it may be known before seq_lens lands)
  const int TSTR = ONE ? (int)gridDim.x * TILE : TILE;
  const u32 spg_cr = smem_u32(sPg + (ONE ? (tb + hrow) : crow)), spg_tid = smem_u32(sPg + (ONE ? (tb + lane) : tid));
  auto segment = [&](int b, int seq, int p0, int p1, int p1pg, bool is_last = true) {
    const int* pt = page_table + (size_t)b * maxp;
    const int ntiles_pg = (P1 && !ONE) ? 0 : (ONE ? (p1pg > p0 ? (int)fast_udiv((u32)(p1pg - p0 + TSTR - 1), (u32)TSTR) : 0) : ((p1pg - p0 + TILE - 1) >> 6));
    int ntiles = ONE ? 0 : ((p1 - p0 + TILE - 1) >> 6);
    const int k_int = (min(p1, seq) - p0) >> 6;
    auto issue_pages = [&](int k) {
      if constexpr (P1 && !ONE) {
        if ((k & 1) == 0) {
          const int tp = p0 + k * TILE;
          cp_async4_z(spg_tid + ((k & (RING - 1)) << 8), pt + tp + tid, tp + tid < p1pg);
        }
      } else if constexpr (ONE) {
        if ((tid & 63) < 32 && k < ntiles) {
          const int tp = p0 + k * TSTR + tb;
          const u32 dst = spg_tid + ((k & (RING - 1)) << 8);
          if (P1) {
            cp_async4_p(dst, pt + tp + lane, tp + lane < p1);
          } else {
            const int fp = tp >> log2P, n = ((min(tp + 32, p1) - 1) >> log2P) - fp + 1;
            cp_async4_p(dst, pt + fp + lane, lane < n && tp < p1);
          }
        }
      } else if (tid < 64 && k < ntiles_pg) {
        const int tp = p0 + k * TSTR;
        const u32 dst = spg_tid + ((k & (RING - 1)) << 8);
        if (P1) {
          cp_async4_p(dst, pt + tp + tid, tp + tid < p1pg);
        } else {
          const int fp = tp >> log2P, n = ((min(tp + TILE, p1pg) - 1) >> log2P) - fp + 1;
          cp_async4_p(dst, pt + fp + tid, tid < n);
        }
      }
    };
    auto issue = [&](int k, int sidx) {
      const int tp = p0 + k * TSTR;
      const u32 pga = spg_cr + ((k & (RING - 1)) << 8);
      const int* pg = sPg + (k & (RING - 1)) * 64;
      u8* dk = sK + sidx * STAGE_BYTES + cp_off;
      const u32 dst = smem_u32(dk);
      if (P1 && (ONE ? (tp + TILE <= min(p1, seq)) : (k < k_int))) {  // interior tile: every row is a cached row
        int prow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) prow[i] = ld_shared_i32(pga + (ONE ? 32 : 64) * i);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          cp_async16(dst + i * (ONE ? 1024 : 2048), mad_ptr(kg, prow[i], rowb), 16);
          cp_async16(dst + i * (ONE ? 1024 : 2048) + STAGES * STAGE_BYTES, mad_ptr(vg, prow[i], rowb), 16);
        }
        return;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = ONE ? (tb + hrow + 8 * i) : (crow + 16 * i);
        const int p = tp + row;
        if (p >= seq && p < p1) {
          *(uint4*)(dk + i * (ONE ? 1024 : 2048)) = *(const uint4*)(sNew + cc * 16);
          *(uint4*)(dk + i * (ONE ? 1024 : 2048) + STAGES * STAGE_BYTES) = *(const uint4*)(sNew + 128 + cc * 16);
        } else {
          const bool ok = p < p1;
          int prow = 0;
          if (ok) prow = P1 ? ld_shared_i32(pga + (ONE ? 32 : 64) * i) : (pg[(ONE ? tb : 0) + ((p >> log2P) - ((tp + (ONE ? tb : 0)) >> log2P))] << log2P) + (p & ((1 << log2P) - 1));
          const size_t src = (size_t)(u32)prow * rowb;
          cp_async16(dst + i * (ONE ? 1024 : 2048), kg + src, ok ? 16 : 0);
          cp_async16(dst + i * (ONE ? 1024 : 2048) + STAGES * STAGE_BYTES, vg + src, ok ? 16 : 0);
        }
      }
    };

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if constexpr (ONE) {
        const int kt = 2 * i + ((tid >> 5) & 1), r = tb + lane, tp = p0 + kt * TSTR;
        const u32 dst = smem_u32(sPg + kt * 64 + r);
        if (P1) {
          cp_async4_p(dst, pt + tp + r, kt < ntiles_pg && tp + r < p1pg);
        } else if (kt < ntiles_pg && tp + tb < p1pg) {
          const int fp = (tp + tb) >> log2P, n = ((min(tp + tb + 32, p1pg) - 1) >> log2P) - fp + 1;
          cp_async4_p(dst, pt + fp + lane, lane < n);
        }
      } else {
        const int e = tid + 128 * i, kt = e >> 6, r = e & 63, tp = p0 + kt * TSTR;
        const u32 dst = smem_u32(sPg + kt * 64 + r);
        if (P1) {
          cp_async4_z(dst, pt + tp + r, tp + r < p1pg);
        } else if (kt < ntiles_pg) {
          const int fp = tp >> log2P, n = ((min(tp + TILE, p1pg) - 1) >> log2P) - fp + 1;
          cp_async4_p(dst, pt + fp + r, r < n);
        }
      }
    }
    cp_commit();
    if (ONE) ntiles = p1 > p0 ? (int)fast_udiv((u32)(p1 - p0 + TSTR - 1), (u32)TSTR) : 0;  // after the early page requests: may wait for seq_lens
    const int qkh = tid >> 6, gq = (tid >> 3) & 7;
    const uint4 qraw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (hp * 16 + qkh * 8 + gq) * 64 + cc * 8);
    const bool own_new = seq >= p0 && seq < p1 && (!ONE || (seq - p0 - (ntiles - 1) * TSTR < TILE));
    const int nkind = (tid >> 3) & 1, nkh = (tid >> 4) & 1;
    uint4 nraw = make_uint4(0, 0, 0, 0);
    const int uw0 = ONE ? __shfl_sync(0xffffffffu, warp, 0) : warp;
    if (own_new && uw0 == 0)
      nraw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + cc * 8);
    if (CL > 1 && rope) {
      if (warp == 0) {
        float a = (float)positions[b] * inv_freq[tid];
        float sn, cs;
        fast_sincosf(a, &sn, &cs);
        *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
      }
      __syncthreads();
    }
    if (own_new && uw0 == 0) {  // the new token's rows first: a tile holding them copies them from sNew
      uint2 wv;
      new_kv_row(nraw, nkind, 0, cc, sCS, CL > 1 ? rope : 0, eps, kscale, vscale, wv);
      *(uint2*)(sNew + nkind * 128 + nkh * 64 + cc * 8) = wv;
      u8* dst = (nkind ? v_cache : k_cache) + (size_t)cache_loc[b] * row_bytes + (hp * 2 + nkh) * 64 + cc * 8;
      *(uint2*)dst = wv;
    }
    cp_wait<0>();
    __syncthreads();
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {  // the first K/V tiles go out before the queries are prepared
      if (k < ntiles) issue(k, k);
      cp_commit();
    }
    {
      float x[8];
      unpack8(qraw, x);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (CL > 1 && rope) rope8_cs(x, sCS, cc);
      uint4 w;
      w.x = pack_f16(x[0], x[1]);
      w.y = pack_f16(x[2], x[3]);
      w.z = pack_f16(x[4], x[5]);
      w.w = pack_f16(x[6], x[7]);
      const int qsw = 4 * ((cc & 1) ^ (gq & 1)) + (cc >> 1);
      *(uint4*)(sQ + qkh * 2048 + (gq * 16 + qsw) * 16) = make_uint4(w.x, 0u, w.y, 0u);
      *(uint4*)(sQ + qkh * 2048 + (gq * 16 + qsw + 8) * 16) = make_uint4(w.z, 0u, w.w, 0u);
    }
    __syncthreads();
    u32 qa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint4 q = ld_shared_v4(smem_u32(sQ + kh * 2048 + (g * 16 + 8 * (ks & 1) + 4 * ((ks >> 1) ^ (g & 1)) + t) * 16));
      qa[ks][0] = q.x; qa[ks][1] = q.y; qa[ks][2] = q.z; qa[ks][3] = q.w;
    }

    const float icsc = rcp_f32(csc);
    float m_run = -INFINITY, thr = -INFINITY, bias = 8.f, l_run = 0.f, o[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][e] = 0.f;

    const int k_pdl = (CL == 1 && !ONE && is_last) ? max(0, ntiles - 6) : -1;
    if constexpr (CL == 1 && !ONE) { if (ntiles == 0 && k_pdl == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
    int sidx = 0;
#pragma unroll 1
    for (int k = 0; k < ntiles; ++k) {
      if constexpr (CL == 1 && !ONE) { if (k == k_pdl) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
      cp_wait<STAGES - 2>();
      if constexpr (ONE) bar_named(1 + thalf, 64);
      else __syncthreads();
      const u8* Kst = sK + sidx * STAGE_BYTES;
      const u8* Vst = sV + sidx * STAGE_BYTES;
      float s[4][4];
      u32 kr[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 kw = ld_shared_v4(smem_u32(Kst + k_off + j * 1024));
        kr[j][0] = kw.x; kr[j][1] = kw.y; kr[j][2] = kw.z; kr[j][3] = kw.w;
        s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
      }
      issue_pages(k + PA);
      if (k + STAGES - 1 < ntiles) issue(k + STAGES - 1, sidx == 0 ? STAGES - 1 : sidx - 1);
      cp_commit();
      const int tpos0 = p0 + k * TSTR;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          u32 k0, k1;
          f8x4_f16x4(kr[j][ks], k0, k1);
          mma_f16(s[j], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], k0, k1);
        }
      const u32 vst_a = smem_u32(Vst) + va_off, vst_b = smem_u32(Vst) + vb_off;
      uint2 va, vbb, vc, vd;
      if constexpr (!ONE) {
        va = ld_shared_u64(vst_a); vbb = ld_shared_u64(vst_b);
        vc = ld_shared_u64(vst_a + 1024); vd = ld_shared_u64(vst_b + 1024);
      }
      if (tpos0 + TILE > p1) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (tpos0 + tb + 8 * j + 2 * t + e >= p1) s[j][e] = -INFINITY;
      }
      float mx = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                       fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
      // lazy rescale: the reference max moves only once a score exceeds it by more than 7.5 (P <= 2^15.5 fits f16)
      if (__any_sync(0xffffffffu, mx > thr)) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_run, mx * csc);
        const float mu = (m_new == -INFINITY) ? 0.f : m_new;
        if (__any_sync(0xffffffffu, m_new > m_run)) {
          const float corr = ex2(m_run - mu);
          l_run *= corr;
          const float c0 = __shfl_sync(0xffffffffu, corr, 8 * t);
          const float c1 = __shfl_sync(0xffffffffu, corr, 8 * t + 4);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            o[i][0] *= c0; o[i][1] *= c1;
            o[i][2] *= c0; o[i][3] *= c1;
          }
        }
        m_run = m_new;
        bias = 8.f - mu;
        thr = (m_new + 7.5f) * icsc;
      }
      if constexpr (ONE) {
        va = ld_shared_u64(vst_a); vbb = ld_shared_u64(vst_b);
        vc = ld_shared_u64(vst_a + 1024); vd = ld_shared_u64(vst_b + 1024);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          s[j][e] = ex2(fmaf(s[j][e], csc, bias));
      l_run += ((s[0][0] + s[0][1]) + (s[1][0] + s[1][1])) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]));
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const u32 pa0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
        const u32 pa2 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
        uint2 nva, nvbb, nvc, nvd;
        if (kk == 0) {
          nva = ld_shared_u64(vst_a + 2048); nvbb = ld_shared_u64(vst_b + 2048);
          nvc = ld_shared_u64(vst_a + 3072); nvd = ld_shared_u64(vst_b + 3072);
        }
        u32 xa[4], xb[4];
        xa[0] = __byte_perm(va.x, vbb.x, 0x5140); xa[1] = __byte_perm(va.x, vbb.x, 0x7362);
        xa[2] = __byte_perm(va.y, vbb.y, 0x5140); xa[3] = __byte_perm(va.y, vbb.y, 0x7362);
        xb[0] = __byte_perm(vc.x, vd.x, 0x5140); xb[1] = __byte_perm(vc.x, vd.x, 0x7362);
        xb[2] = __byte_perm(vc.y, vd.y, 0x5140); xb[3] = __byte_perm(vc.y, vd.y, 0x7362);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          u32 a0, a1, a2, a3;
          f8x4_f16x4(xa[i], a0, a1);
          f8x4_f16x4(xb[i], a2, a3);
          mma_f16(o[i], a0, a1, a2, a3, pa0, pa2);
        }
        if (kk == 0) { va = nva; vbb = nvbb; vc = nvc; vd = nvd; }
      }
      sidx = (sidx == STAGES - 1) ? 0 : sidx + 1;
    }
    cp_wait<0>();
    if constexpr (ONE) {
      if (thalf) bar_named(2, 64);
    } else {
      __syncthreads();  // stages are free: sMrg / sRed alias them
    }
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);
    float4* sm_base = ONE ? (float4*)(smem + kh * STAGE_BYTES + 4096) : ((float4*)sMrg + kh * 136);
    float4* sm_lane = sm_base + lane;
    float2* sml_g = (float2*)(sm_base + 128) + g;
    u32* d0 = nullptr;
    float2* pml = nullptr;
    if (warp >= 2) {
      sm_lane[0] = make_float4(o[0][0], o[0][1], o[0][2], o[0][3]);
      sm_lane[32] = make_float4(o[1][0], o[1][1], o[1][2], o[1][3]);
      sm_lane[64] = make_float4(o[2][0], o[2][1], o[2][2], o[2][3]);
      sm_lane[96] = make_float4(o[3][0], o[3][1], o[3][2], o[3][3]);
      if (t == 0) *sml_g = make_float2(m_run, l_run);
    } else {
      const int slot = ONE ? (int)blockIdx.x : (int)blockIdx.x + b;
      const size_t sbase = (size_t)(slot * npairs + hp) * ROWS + kh * 8;
      d0 = (u32*)part_o + (sbase + 2 * t) * 32 + 4 * g;
      pml = (CL > 1) ? (float2*)(sRed + (kh * 8 + g) * 68 + 64) : (float2*)(part_ml + (sbase + g) * 2);
      asm volatile("" : "+l"(d0), "+l"(pml));
    }
    bar_named((ONE ? 3 : 1) + kh, 64);
    if (warp < 2) {
      const float2 ml1 = *sml_g;
      const float4 s0 = sm_lane[0], s1 = sm_lane[32], s2 = sm_lane[64], s3 = sm_lane[96];
      const float m = fmaxf(m_run, ml1.x);
      const float mu = (m == -INFINITY) ? 0.f : m;
      const float a0_g = ex2(m_run - mu), a1_g = ex2(ml1.x - mu);
      const float a0_0 = __shfl_sync(0xffffffffu, a0_g, 8 * t);
      const float a1_0 = __shfl_sync(0xffffffffu, a1_g, 8 * t);
      const float a0_1 = __shfl_sync(0xffffffffu, a0_g, 8 * t + 4);
      const float a1_1 = __shfl_sync(0xffffffffu, a1_g, 8 * t + 4);
      *(uint4*)d0 = make_uint4(
          pack_bf16(o[0][0] * a0_0 + s0.x * a1_0, o[0][2] * a0_0 + s0.z * a1_0),
          pack_bf16(o[1][0] * a0_0 + s1.x * a1_0, o[1][2] * a0_0 + s1.z * a1_0),
          pack_bf16(o[2][0] * a0_0 + s2.x * a1_0, o[2][2] * a0_0 + s2.z * a1_0),
          pack_bf16(o[3][0] * a0_0 + s3.x * a1_0, o[3][2] * a0_0 + s3.z * a1_0));
      *(uint4*)(d0 + 32) = make_uint4(
          pack_bf16(o[0][1] * a0_1 + s0.y * a1_1, o[0][3] * a0_1 + s0.w * a1_1),
          pack_bf16(o[1][1] * a0_1 + s1.y * a1_1, o[1][3] * a0_1 + s1.w * a1_1),
          pack_bf16(o[2][1] * a0_1 + s2.y * a1_1, o[2][3] * a0_1 + s2.w * a1_1),
          pack_bf16(o[3][1] * a0_1 + s3.y * a1_1, o[3][3] * a0_1 + s3.w * a1_1));
      if (t == 0) *pml = make_float2(m, l_run * a0_g + ml1.y * a1_g);
    }
    if constexpr (!ONE && CL == 1) { if (!is_last) __syncthreads(); }
  };

  if constexpr (ONE) {
    // one request on a full layer: CTA c takes tiles c, c + G, c + 2G, ... of [0, seq + L). Their positions do not
    // depend on seq, so the first page entries go out while seq_lens is in flight (the table width only bounds
    // those early requests); every CTA writes its slot (no tile: max = -inf)
    segment(0, seq_lens[0], blockIdx.x * TILE, seq_lens[0] + L, maxp << log2P);
  } else if constexpr (CL > 1) {
    const int b = blockIdx.x / CL, rank = blockIdx.x % CL;
    const int seq = seq_lens[b];
    const int st = window ? max(0, seq - window + 1) : 0;
    const int n = seq + L - st;
    const int chunk = (((n + CL - 1) >> 4) + 15) & ~15;
    segment(b, seq, st + min(n, rank * chunk), st + min(n, rank * chunk + chunk), st + min(n, rank * chunk + chunk));
    cluster_sync();
    cluster_out<L, CL, NTD>(sRed, b, hp, Hq, Hkv, qkv, qkv_stride, out, vscale, eps);
    cluster_sync();
  } else {
    scan_offsets<NTD>(seq_lens, sOff, sW, B, L, 0, hp, meta);
    const int c0 = sW[0], c1 = sW[1];
    if (c0 >= c1) return;
    const int b_first = sW[2], b_last = sW[3];
    for (int b = b_first; b <= b_last; ++b) {
      const int seq = seq_lens[b];
      const int p1 = min(min(c1, sOff[b + 1]) - sOff[b], seq + L);
      segment(b, seq, max(c0, sOff[b]) - sOff[b], p1, p1, b == b_last);
    }
  }
}

// ---------------- branch B: DSMEM / mbarrier helpers ----------------
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void st_dsmem4(u32 a, float x, float y, float z, float w) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w)
               : "memory");
}
__device__ __forceinline__ void st_async2_u32(u32 a, u32 x, u32 y, u32 mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];\n"
               :: "r"(a), "r"(x), "r"(y), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async1_u32(u32 a, u32 x, u32 mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];\n"
               :: "r"(a), "r"(x), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async4_u32(u32 a, u32 x, u32 y, u32 z, u32 w, u32 mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async4(u32 a, float x, float y, float z, float w, u32 mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async2(u32 a, float x, float y, u32 mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               :: "r"(a), "f"(x), "f"(y), "r"(mbar) : "memory");
}
__device__ __forceinline__ void bulk_s2s(u32 dst_cluster, u32 src, u32 bytes, u32 mbar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst_cluster), "r"(src), "r"(bytes), "r"(mbar_cluster) : "memory");
}
__device__ __forceinline__ void bulk_commit_wait_read() {
  asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(u32 a, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(u32 a, u32 parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
template <bool P1> __global__ void __launch_bounds__(128, 3) attn_dcl(KARGS) {
  constexpr int STAGES = 4;
  constexpr int L = 1;
  constexpr int ROWS = 16;
  constexpr int NTD = 128;
  extern __shared__ __align__(128) u8 smem[];
  u8* sK = smem;
  u8* sV = smem + STAGES * STAGE_BYTES;
  float* sMrg = (float*)smem;                        // after the loop: [2][8][68]
  float* sRed = (float*)(smem + 8192);               // after the loop: [16][68]
  float* sCS = (float*)(sV + STAGES * STAGE_BYTES);  // [32][2]
  int* sPg = (int*)(sCS + 64);                       // [RING][64]
  u8* sNew = (u8*)(sPg + RING * 64);                 // [2][128] new K and V rows
  u8* sQ = sNew + 256;                               // [2][16][64] f16
  float* sRecv = (float*)(sQ + 4096);                // [ncl][rpc][36] rows pushed by the cluster's CTAs (<= 32)
  u16* sGate = (u16*)(sRecv + 32 * 36);              // [rpc][64] gate logits of the rows this CTA writes (<= 8)
  unsigned long long* sMbar = (unsigned long long*)(sGate + 8 * 64);

  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, t = lane & 3;
  const int hp = blockIdx.y, npairs = gridDim.y;
  const int Hq = 8 * Hkv;
  const int rank = (int)cluster_ctarank(), ncl = (int)cluster_nctarank();
  const u32 mncl = div_ncl_magic(ncl);
  const int b = div_ncl((int)blockIdx.x, mncl);
  if (tid == 0) {
    const int nown = rank < ROWS ? div_ncl(ROWS - rank + ncl - 1, mncl) : 0;
    mbar_init(smem_u32(sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(sMbar), (u32)(nown * ncl * 136));
  }
  cluster_arrive_relaxed();
  const int seq = seq_lens[b];
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  const int kh = warp & 1, thalf = tid >> 6, tb = (warp >> 1) * 32;  // kv head, token half of each tile
  const size_t row_bytes = (size_t)Hkv * 64;
  const u32 rowb = (u32)Hkv * 64u;
  const int cc = tid & 7, crow = tid >> 3, hrow = crow & 7;
  const u8* kg = k_cache + hp * 128 + cc * 16;
  const u8* vg = v_cache + hp * 128 + cc * 16;
  const int cp_off = (tb + hrow) * 128 + ((cc ^ swz(hrow)) << 4);
  const int k_off = (tb + g) * 128 + (((4 * kh + t) ^ swz(g)) << 4);
  const int cb = 4 * kh + (g >> 1), bo = (g & 1) * 8;
  const int va_off = tb * 128 + (2 * t) * 128 + ((cb ^ swz(2 * t)) << 4) + bo;
  const int vb_off = tb * 128 + (2 * t + 1) * 128 + ((cb ^ swz(2 * t + 1)) << 4) + bo;

  {
    const int st = window ? max(0, seq - window + 1) : 0;
    const int n = seq + L - st;
    const int chunk = (div_ncl(n + ncl - 1, mncl) + TILE - 1) & ~(TILE - 1);
    const int p0 = st + min(n, rank * chunk), p1 = st + min(n, rank * chunk + chunk);
    const int* pt = page_table + (size_t)b * maxp;
    const int ntiles = (p1 - p0 + TILE - 1) >> 6, k_int = (min(p1, seq) - p0) >> 6;
    const u32 spg_cr = smem_u32(sPg + tb + hrow), spg_tid = smem_u32(sPg + tb + lane);
    auto issue_pages = [&](int k) {
      if ((tid & 63) < 32 && k < ntiles) {
        const int tp = p0 + k * TILE + tb;
        const u32 dst = spg_tid + ((k & (RING - 1)) << 8);
        if (P1) {
          cp_async4_p(dst, pt + tp + lane, tp + lane < p1);
        } else {
          const int fp = tp >> log2P, n = ((min(tp + 32, p1) - 1) >> log2P) - fp + 1;
          cp_async4_p(dst, pt + fp + lane, lane < n && tp < p1);
        }
      }
    };
    auto issue = [&](int k, int sidx) {
      const int tp = p0 + k * TILE;
      const u32 pga = spg_cr + ((k & (RING - 1)) << 8);
      const int* pg = sPg + (k & (RING - 1)) * 64;
      u8* dk = sK + sidx * STAGE_BYTES + cp_off;
      const u32 dst = smem_u32(dk);
      if (P1 && k < k_int) {
        int prow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) prow[i] = ld_shared_i32(pga + 32 * i);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          cp_async16(dst + i * 1024, mad_ptr(kg, prow[i], rowb), 16);
          cp_async16(dst + i * 1024 + STAGES * STAGE_BYTES, mad_ptr(vg, prow[i], rowb), 16);
        }
        return;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = tb + hrow + 8 * i;
        const int p = tp + row;
        if (p >= seq && p < p1) {
          *(uint4*)(dk + i * 1024) = *(const uint4*)(sNew + cc * 16);
          *(uint4*)(dk + i * 1024 + STAGES * STAGE_BYTES) = *(const uint4*)(sNew + 128 + cc * 16);
        } else {
          const bool ok = p < p1;
          int prow = 0;
          if (ok) prow = P1 ? ld_shared_i32(pga + 32 * i) : (pg[tb + ((p >> log2P) - ((tp + tb) >> log2P))] << log2P) + (p & ((1 << log2P) - 1));
          const size_t src = (size_t)(u32)prow * rowb;
          cp_async16(dst + i * 1024, kg + src, ok ? 16 : 0);
          cp_async16(dst + i * 1024 + STAGES * STAGE_BYTES, vg + src, ok ? 16 : 0);
        }
      }
    };

    const int qkh = tid >> 6, gq = (tid >> 3) & 7;
    const uint4 qraw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (hp * 16 + qkh * 8 + gq) * 64 + cc * 8);
    const bool own_new = seq >= p0 && seq < p1;
    const int nkind = (tid >> 3) & 1, nkh = (tid >> 4) & 1;
    uint4 nraw = make_uint4(0, 0, 0, 0);
    if (own_new && warp == 0)
      nraw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + cc * 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int kt = 2 * i + ((tid >> 5) & 1), r = tb + lane, tp = p0 + kt * TILE;
      const u32 dst = smem_u32(sPg + kt * 64 + r);
      if (P1) {
        cp_async4_p(dst, pt + tp + r, tp + r < p1);
      } else if (tp + tb < p1) {
        const int fp = (tp + tb) >> log2P, np = ((min(tp + tb + 32, p1) - 1) >> log2P) - fp + 1;
        cp_async4_p(dst, pt + fp + lane, lane < np);
      }
    }
    if (rank + ncl * crow < ROWS) {  // gate logits of the rows this CTA owns
      const int R = rank + ncl * crow;
      cp_async16(smem_u32(sGate + crow * 64 + cc * 8),
                 qkv + (size_t)b * qkv_stride + (Hq + 2 * Hkv) * 64 + (hp * 16 + R) * 64 + cc * 8, 16);
    }
    cp_commit();
    if (rope && warp == 0) {  // RoPE of the new token (position seq): the warp that also writes the new rows
      float sn, cs;
      fast_sincosf((float)seq * inv_freq[tid], &sn, &cs);
      *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
      __syncwarp();
    }
    if (own_new && warp == 0) {
      uint2 wv;
      new_kv_row(nraw, nkind, 0, cc, sCS, rope, eps, kscale, vscale, wv);
      *(uint2*)(sNew + nkind * 128 + nkh * 64 + cc * 8) = wv;
    }
    float qx[8];
    {
      unpack8(qraw, qx);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += qx[i] * qx[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) qx[i] *= r;
    }
    cp_wait<0>();
    __syncthreads();  // page entries, gate, RoPE table and new rows are in place
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {
      if (k < ntiles) issue(k, k);
      cp_commit();
    }
    {
      if (rope) rope8_cs(qx, sCS, cc);
      uint4 w;
      w.x = pack_f16(qx[0], qx[1]);
      w.y = pack_f16(qx[2], qx[3]);
      w.z = pack_f16(qx[4], qx[5]);
      w.w = pack_f16(qx[6], qx[7]);
      const int qsw = 4 * ((cc & 1) ^ (gq & 1)) + (cc >> 1);
      *(uint4*)(sQ + qkh * 1024 + (gq * 8 + qsw) * 16) = w;
    }
    __syncthreads();
    u32 qa[4][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 q = ld_shared_v4(smem_u32(sQ + kh * 1024 + (g * 8 + 4 * (h ^ (g & 1)) + t) * 16));
      qa[2 * h][0] = q.x; qa[2 * h][1] = q.y;
      qa[2 * h + 1][0] = q.z; qa[2 * h + 1][1] = q.w;
    }

    const float icsc = rcp_f32(csc);
    float m_run = -INFINITY, thr = -INFINITY, bias = 8.f, l_run = 0.f, o[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][e] = 0.f;

    int sidx = 0;
#pragma unroll 1
    for (int k = 0; k < ntiles; ++k) {
      cp_wait<STAGES - 2>();
      bar_named(1 + thalf, 64);
      const u8* Kst = sK + sidx * STAGE_BYTES;
      const u8* Vst = sV + sidx * STAGE_BYTES;
      float s[4][4];
      u32 kr[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 kw = ld_shared_v4(smem_u32(Kst + k_off + j * 1024));
        kr[j][0] = kw.x; kr[j][1] = kw.y; kr[j][2] = kw.z; kr[j][3] = kw.w;
        s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
      }
      issue_pages(k + PA);
      if (k + STAGES - 1 < ntiles) issue(k + STAGES - 1, sidx == 0 ? STAGES - 1 : sidx - 1);
      cp_commit();
      const int tpos0 = p0 + k * TILE;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          u32 k0, k1;
          f8x4_f16x4(kr[j][ks], k0, k1);
          mma_f16(s[j], qa[ks][0], 0u, qa[ks][1], 0u, k0, k1);
        }
      const u32 vst_a = smem_u32(Vst) + va_off, vst_b = smem_u32(Vst) + vb_off;
      uint2 va = ld_shared_u64(vst_a), vbb = ld_shared_u64(vst_b);
      uint2 vc = ld_shared_u64(vst_a + 1024), vd = ld_shared_u64(vst_b + 1024);
      if (tpos0 + TILE > p1) {
        const int rem = p1 - (tpos0 + tb + 2 * t);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (8 * j + e >= rem) s[j][e] = -INFINITY;
      }
      float mx = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                       fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
      // lazy rescale: the reference max moves only once a score exceeds it by more than 7.5 (P <= 2^15.5 fits f16)
      if (__any_sync(0xffffffffu, mx > thr)) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_run, mx * csc);
        const float mu = (m_new == -INFINITY) ? 0.f : m_new;
        if (__any_sync(0xffffffffu, m_new > m_run)) {
          const float corr = ex2(m_run - mu);
          l_run *= corr;
          const float c0 = __shfl_sync(0xffffffffu, corr, 8 * t);
          const float c1 = __shfl_sync(0xffffffffu, corr, 8 * t + 4);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            o[i][0] *= c0; o[i][1] *= c1;
            o[i][2] *= c0; o[i][3] *= c1;
          }
        }
        m_run = m_new;
        bias = 8.f - mu;
        thr = (m_new + 7.5f) * icsc;
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int j = 2 * kk; j < 2 * kk + 2; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            s[j][e] = ex2(fmaf(s[j][e], csc, bias));
        const u32 pa0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
        const u32 pa2 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
        uint2 nva, nvbb, nvc, nvd;
        if (kk == 0) {
          nva = ld_shared_u64(vst_a + 2048); nvbb = ld_shared_u64(vst_b + 2048);
          nvc = ld_shared_u64(vst_a + 3072); nvd = ld_shared_u64(vst_b + 3072);
        }
        u32 xa[4], xb[4];
        xa[0] = __byte_perm(va.x, vbb.x, 0x5140); xa[1] = __byte_perm(va.x, vbb.x, 0x7362);
        xa[2] = __byte_perm(va.y, vbb.y, 0x5140); xa[3] = __byte_perm(va.y, vbb.y, 0x7362);
        xb[0] = __byte_perm(vc.x, vd.x, 0x5140); xb[1] = __byte_perm(vc.x, vd.x, 0x7362);
        xb[2] = __byte_perm(vc.y, vd.y, 0x5140); xb[3] = __byte_perm(vc.y, vd.y, 0x7362);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          u32 a0, a1, a2, a3;
          f8x4_f16x4(xa[i], a0, a1);
          f8x4_f16x4(xb[i], a2, a3);
          mma_f16(o[i], a0, a1, a2, a3, pa0, pa2);
        }
        if (kk == 0) { va = nva; vbb = nvbb; vc = nvc; vd = nvd; }
      }
      l_run += ((s[0][0] + s[0][1]) + (s[1][0] + s[1][1])) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]));
      sidx = (sidx == STAGES - 1) ? 0 : sidx + 1;
    }
    cp_wait<0>();
    if (thalf) bar_named(2, 64);
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);
    float4* sm_base = (float4*)(smem + kh * STAGE_BYTES + 4096);
    float4* sm_lane = sm_base + lane;
    float2* sml_g = (float2*)(sm_base + 128) + g;
    const int rpc = div_ncl(ROWS + ncl - 1, mncl);
    u32 dst_ml = 0, mb_ml = 0, dst0 = 0, mb0 = 0, dst1 = 0, mb1 = 0;
    if (warp >= 2) {
      sm_lane[0] = make_float4(o[0][0], o[0][1], o[0][2], o[0][3]);
      sm_lane[32] = make_float4(o[1][0], o[1][1], o[1][2], o[1][3]);
      sm_lane[64] = make_float4(o[2][0], o[2][1], o[2][2], o[2][3]);
      sm_lane[96] = make_float4(o[3][0], o[3][1], o[3][2], o[3][3]);
      if (t == 0) *sml_g = make_float2(m_run, l_run);
    } else {
      const u32 rbase = smem_u32(sRecv + rank * rpc * 36), mbase = smem_u32(sMbar);
      if (t == 0) {
        const int R = kh * 8 + g, li = div_ncl(R, mncl), owner = R - li * ncl;
        dst_ml = mapa_shared(rbase + li * 144 + 128, owner);
        mb_ml = mapa_shared(mbase, owner);
      }
      const int R0 = kh * 8 + 2 * t, li0 = div_ncl(R0, mncl), owner0 = R0 - li0 * ncl;
      dst0 = mapa_shared(rbase + li0 * 144 + 16 * g, owner0);
      mb0 = mapa_shared(mbase, owner0);
      const int R1 = R0 + 1, li1 = div_ncl(R1, mncl), owner1 = R1 - li1 * ncl;
      dst1 = mapa_shared(rbase + li1 * 144 + 16 * g, owner1);
      mb1 = mapa_shared(mbase, owner1);
      asm volatile("" : "+r"(dst_ml), "+r"(mb_ml), "+r"(dst0), "+r"(mb0), "+r"(dst1), "+r"(mb1));
    }
    bar_named(3 + kh, 64);
    cluster_wait();
    if (warp < 2) {
      const float2 ml1 = *sml_g;
      const float4 s0 = sm_lane[0], s1 = sm_lane[32], s2 = sm_lane[64], s3 = sm_lane[96];
      const float m = fmaxf(m_run, ml1.x);
      const float mu = (m == -INFINITY) ? 0.f : m;
      const float a0_g = ex2(m_run - mu), a1_g = ex2(ml1.x - mu);
      const float a0_0 = __shfl_sync(0xffffffffu, a0_g, 8 * t);
      const float a1_0 = __shfl_sync(0xffffffffu, a1_g, 8 * t);
      const float a0_1 = __shfl_sync(0xffffffffu, a0_g, 8 * t + 4);
      const float a1_1 = __shfl_sync(0xffffffffu, a1_g, 8 * t + 4);
      st_async4_u32(dst0,
                    pack_bf16(o[0][0] * a0_0 + s0.x * a1_0, o[0][2] * a0_0 + s0.z * a1_0),
                    pack_bf16(o[1][0] * a0_0 + s1.x * a1_0, o[1][2] * a0_0 + s1.z * a1_0),
                    pack_bf16(o[2][0] * a0_0 + s2.x * a1_0, o[2][2] * a0_0 + s2.z * a1_0),
                    pack_bf16(o[3][0] * a0_0 + s3.x * a1_0, o[3][2] * a0_0 + s3.z * a1_0), mb0);
      st_async4_u32(dst1,
                    pack_bf16(o[0][1] * a0_1 + s0.y * a1_1, o[0][3] * a0_1 + s0.w * a1_1),
                    pack_bf16(o[1][1] * a0_1 + s1.y * a1_1, o[1][3] * a0_1 + s1.w * a1_1),
                    pack_bf16(o[2][1] * a0_1 + s2.y * a1_1, o[2][3] * a0_1 + s2.w * a1_1),
                    pack_bf16(o[3][1] * a0_1 + s3.y * a1_1, o[3][3] * a0_1 + s3.w * a1_1), mb1);
      if (t == 0) st_async2(dst_ml, m, l_run * a0_g + ml1.y * a1_g, mb_ml);
    } else if (own_new && warp == 2) {
      const uint2 wv = *(const uint2*)(sNew + nkind * 128 + nkh * 64 + cc * 8);
      u8* dst = (nkind ? v_cache : k_cache) + (size_t)cache_loc[b] * row_bytes + (hp * 2 + nkh) * 64 + cc * 8;
      *(uint2*)dst = wv;
    }
  }
  {
    const int rpc = div_ncl(ROWS + ncl - 1, mncl);
    float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
    if (rank + ncl * warp < ROWS) {
      const u32 gw = *(const u32*)(sGate + warp * 64 + 2 * lane);
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      vs2 = vscale * vscale * (1.f / 64.f);
      asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
    }
    if (rank + ncl * warp < ROWS) {
      mbar_wait_cluster(smem_u32(sMbar), 0);
      const int i = warp, R = rank + ncl * i, h = hp * 16 + R;
      const int cst = rpc * 36;
      const u32* rc0 = (const u32*)(sRecv + i * 36) + lane;
      float mA = -INFINITY, lA = 0.f;
      if (lane < ncl) {
        const float2 ml = *(const float2*)(sRecv + (lane * rpc + i) * 36 + 32);
        mA = ml.x;
        lA = ml.y;
      }
      const u32 ov0 = rc0[0], ov1 = rc0[cst], ov2 = rc0[2 * cst], ov3 = rc0[3 * cst];
      float M = mA;
#pragma unroll
      for (int sh = 8; sh; sh >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, sh));
      const float Mu = (M == -INFINITY) ? 0.f : M;
      const float wA = lane < ncl ? ex2(mA - Mu) : 0.f;
      float lsum = wA * lA;
#pragma unroll
      for (int sh = 8; sh; sh >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, sh);
      const float w0 = __shfl_sync(0xffffffffu, wA, 0), w1 = __shfl_sync(0xffffffffu, wA, 1);
      const float w2 = __shfl_sync(0xffffffffu, wA, 2), w3 = __shfl_sync(0xffffffffu, wA, 3);
      float o0 = w0 * bf_lo(ov0) + w2 * bf_lo(ov2), o1 = w0 * bf_hi(ov0) + w2 * bf_hi(ov2);
      float p0 = w1 * bf_lo(ov1) + w3 * bf_lo(ov3), p1 = w1 * bf_hi(ov1) + w3 * bf_hi(ov3);
      int c = 4;
      for (; c + 3 < ncl; c += 4) {
        const u32 v0 = rc0[c * cst], v1 = rc0[(c + 1) * cst], v2 = rc0[(c + 2) * cst], v3 = rc0[(c + 3) * cst];
        const float wc0 = __shfl_sync(0xffffffffu, wA, c), wc1 = __shfl_sync(0xffffffffu, wA, c + 1);
        const float wc2 = __shfl_sync(0xffffffffu, wA, c + 2), wc3 = __shfl_sync(0xffffffffu, wA, c + 3);
        o0 += wc0 * bf_lo(v0) + wc2 * bf_lo(v2);
        o1 += wc0 * bf_hi(v0) + wc2 * bf_hi(v2);
        p0 += wc1 * bf_lo(v1) + wc3 * bf_lo(v3);
        p1 += wc1 * bf_hi(v1) + wc3 * bf_hi(v3);
      }
      for (; c < ncl; c += 2) {
        const u32 ovA = rc0[c * cst];
        const u32 ovB = (c + 1 < ncl) ? rc0[(c + 1) * cst] : 0u;
        const float wA_c = __shfl_sync(0xffffffffu, wA, c);
        const float wB_c = __shfl_sync(0xffffffffu, wA, c + 1);
        o0 += wA_c * bf_lo(ovA);
        o1 += wA_c * bf_hi(ovA);
        p0 += wB_c * bf_lo(ovB);
        p1 += wB_c * bf_hi(ovB);
      }
      o0 += p0;
      o1 += p1;
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int sh = 16; sh; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
      const float sc2 = rsqrt_f32(ss * vs2 + eps * lsum * lsum);
      *(u32*)(out + ((size_t)b * Hq + h) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
  }
}

template <bool P1> __global__ void __launch_bounds__(128, 3) attn_dec(KARGS) { dec_body<3, P1, 1>(KPASS); }
template <bool P1> __global__ void __launch_bounds__(128, 3) attn_dec1(KARGS) { dec_body<3, P1, 1, true>(KPASS); }
template <bool P1> __global__ void __launch_bounds__(128, 3) __cluster_dims__(8, 1, 1) attn_dec_cl(KARGS) {
  dec_body<4, P1, 8>(KPASS);
}

// one CTA per output row (token, q head), 16 lanes per group, blockDim.x / 16 groups: each group merges a strided
// subset of the row's partials online (four loads in flight), then the groups are merged; rmsnorm, sigmoid gate


__device__ __forceinline__ void cp_wait_dyn(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break;
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    default: cp_wait<7>(); break;
  }
}

// ======================= decode, sliding window: one cluster of CL CTAs per (request, kv-head pair) ===========
// Every K/V row of the CTA's slice is requested at once (page entries first, then one cp.async group); the new
// token's row is written into shared memory from registers. 8 warps = 2 kv heads x 4 groups of 32 tokens per pass
// of 128 tokens. The 4 warps of a kv head are merged in shared memory, then each CTA pushes one partial per output
// row into the shared memory of the CTA owning that row (DSMEM); one cluster barrier, then each CTA writes its rows.
template <int CL, int NTILE, bool P1>
__global__ void __launch_bounds__(256, 3) __cluster_dims__(CL, 1, 1) attn_dec_sl(KARGS) {
  constexpr int OWN = (16 + CL - 1) / CL, NPASS = NTILE / 2;
  extern __shared__ __align__(128) u8 smem[];
  u8* sK = smem;                                  // [NTILE][64][128] e4m3, swizzled 16-byte chunks
  u8* sV = sK + NTILE * STAGE_BYTES;
  u8* sQ = sV + NTILE * STAGE_BYTES;              // [2][16][64] f16 (rows 8..15 of each head unused)
  float* sCS = (float*)(sQ + 4096);               // [32][2]
  u32* sGate = (u32*)(sCS + 64);                  // [OWN][32]
  float* sRecv = (float*)(sGate + OWN * 32);      // [OWN][CL][36]: the cluster's 136B bf16x2 partials of this CTA's rows
  unsigned long long* sMbar = (unsigned long long*)(sRecv + OWN * CL * 36);
  // [4 token quarters][16 rows][68] per-warp partials: over the stages when they are large (one more barrier)
  constexpr bool ALIAS = NTILE >= 4;
  float* sPart = ALIAS ? (float*)smem : (float*)(sMbar + 2);

  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, t = lane & 3;
  const int hp = blockIdx.y;
  const int Hq = 8 * Hkv;
  const int b = blockIdx.x >> 4, rank = (int)cluster_ctarank();
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  if (tid == 0) {
    const int nown = (16 - rank + CL - 1) >> 4;  // rows r < 16 with r % CL == rank
    mbar_init(smem_u32(sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(sMbar), (u32)(nown * CL * 136));
  }
  cluster_arrive_relaxed();  // every CTA is running and its mbarrier initialized before anyone stores into it

  // ---- independent loads first
  if (warp < OWN && rank + CL * warp < 16) {
    const int row = rank + CL * warp, h = hp * 16 + row;
    cp_async4(smem_u32(sGate + warp * 32 + lane),
              qkv + (size_t)b * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + 2 * lane);
  }
  const int seq = seq_lens[b];
  const int cc = tid & 7, crow = tid >> 3;
  uint4 raw = make_uint4(0, 0, 0, 0);
  const int nkind = (tid >> 3) & 1, nkh = (tid >> 4) & 1;
  if (warp < 4) {
    const int qkh = warp >> 1, gq = (tid >> 3) & 7;
    raw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (hp * 16 + qkh * 8 + gq) * 64 + cc * 8);
  } else if (warp == 4) {
    raw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (Hq + nkind * Hkv + hp * 2 + nkh) * 64 + cc * 8);
  }
  uint2 wv_save = make_uint2(0, 0);
  if (rope && warp == 5) {
    float sn, cs;
    fast_sincosf((float)positions[b] * inv_freq[lane], &sn, &cs);
    *(float2*)(sCS + scs_off(lane)) = make_float2(cs, sn);
  } else if (P1 && warp == 6) {
    const int pfi = maxp - window + rank * 128 + lane * 4;
    if (pfi >= 0 && pfi < maxp)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(page_table + (size_t)b * maxp + pfi));
  }

  // ---- this CTA's slice [c0, c1) of the window [st, seq]; position seq is the new token
  const int st = window ? max(0, seq - window + 1) : 0;
  const int n = seq + 1 - st;
  const int chunk = (((n + CL - 1) >> 4) + 15) & ~15;
  const int c0 = st + min(n, rank * chunk), c1 = st + min(n, rank * chunk + chunk);
  const int cend = min(c1, seq);  // cached rows end
  float x[8];
  {
    const int* pt = page_table + (size_t)b * maxp;
    int prow[NTILE][2];
#pragma unroll
    for (int k = 0; k < NTILE; ++k)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int p = c0 + k * TILE + crow + 32 * i;
        prow[k][i] = P1 ? ldg_i32_p(pt + p, p < cend)
                        : ((ldg_i32_p(pt + (p >> log2P), p < cend) << log2P) + (p & ((1 << log2P) - 1)));
      }
    const u32 rowb = (u32)Hkv * 64u;
    const u8* kg = k_cache + hp * 128 + cc * 16;
    const u8* vg = v_cache + hp * 128 + cc * 16;
#pragma unroll
    for (int k = 0; k < NTILE; ++k)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int row = crow + 32 * i, p = c0 + k * TILE + row;
        const size_t src = (size_t)(u32)prow[k][i] * rowb;
        const u32 dst = smem_u32(sK + k * STAGE_BYTES + row * 128 + ((cc ^ swz(row)) << 4));
        if (p != seq) {
          cp_async16(dst, kg + src, p < cend ? 16 : 0);
          cp_async16(dst + NTILE * STAGE_BYTES, vg + src, p < cend ? 16 : 0);
        }
      }
    cp_commit();
  }
  if (warp < 4) {
    unpack8(raw, x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= r;
  }
  __syncthreads();
  if (warp < 4) {  // queries: rmsnorm (+rope) -> f16
    const int qkh = warp >> 1, gq = (tid >> 3) & 7;
    if (rope) rope8_cs(x, sCS, cc);
    uint4 w;
    w.x = pack_f16(x[0], x[1]);
    w.y = pack_f16(x[2], x[3]);
    w.z = pack_f16(x[4], x[5]);
    w.w = pack_f16(x[6], x[7]);
    const int qsw = 4 * ((cc & 1) ^ (gq & 1)) + (cc >> 1);
    *(uint4*)(sQ + qkh * 1024 + (gq * 8 + qsw) * 16) = w;
  } else if (warp == 4) {  // the new token's key/value rows, by the CTA whose slice holds position seq
    if (seq >= c0 && seq < c1) {
      uint2 wv;
      new_kv_row(raw, nkind, 0, cc, sCS, rope, eps, kscale, vscale, wv);
      const int rr = seq - c0, k = rr >> 6, row = rr & 63;
      *(uint2*)((nkind ? sV : sK) + k * STAGE_BYTES + row * 128 + (((nkh * 4 + (cc >> 1)) ^ swz(row)) << 4) +
                (cc & 1) * 8) = wv;
      wv_save = wv;
    }
  }
  cp_wait<0>();
  __syncthreads();

  const int kh = warp & 1, qq = warp >> 1, tb = 32 * (qq & 1);
  u32 qa[4][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 q = ld_shared_v4(smem_u32(sQ + kh * 1024 + (g * 8 + 4 * (h ^ (g & 1)) + t) * 16));
    qa[2 * h][0] = q.x; qa[2 * h][1] = q.y;
    qa[2 * h + 1][0] = q.z; qa[2 * h + 1][1] = q.w;
  }
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  const int k_off = (tb + g) * 128 + (((4 * kh + t) ^ swz(g)) << 4);
  const int cb = 4 * kh + (g >> 1), bo = (g & 1) * 8;
  const int va_off = tb * 128 + (2 * t) * 128 + ((cb ^ swz(2 * t)) << 4) + bo;
  const int vb_off = tb * 128 + (2 * t + 1) * 128 + ((cb ^ swz(2 * t + 1)) << 4) + bo;
  float m_run = -INFINITY, l_run = 0.f, o[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[i][e] = 0.f;

#pragma unroll
  for (int ps = 0; ps < NPASS; ++ps) {
    const int ti = 2 * ps + (qq >> 1);
    const int tpos0 = c0 + ti * TILE + tb;
    if (tpos0 >= c1) break;
    const u8* Kst = sK + ti * STAGE_BYTES;
    const u8* Vst = sV + ti * STAGE_BYTES;
    float s[4][4];
    u32 kr[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 kw = ld_shared_v4(smem_u32(Kst + k_off + j * 1024));
      kr[j][0] = kw.x; kr[j][1] = kw.y; kr[j][2] = kw.z; kr[j][3] = kw.w;
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
    }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        u32 k0, k1;
        f8x4_f16x4(kr[j][ks], k0, k1);
        mma_f16(s[j], qa[ks][0], 0u, qa[ks][1], 0u, k0, k1);
      }
    const u32 vst_a = smem_u32(Vst) + va_off, vst_b = smem_u32(Vst) + vb_off;
    uint2 va = ld_shared_u64(vst_a), vbb = ld_shared_u64(vst_b);
    uint2 vc = ld_shared_u64(vst_a + 1024), vd = ld_shared_u64(vst_b + 1024);
    if (tpos0 + 32 > c1) {
      const int rem = c1 - (tpos0 + 2 * t);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (8 * j + e >= rem) s[j][e] = -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fmaxf(s[j][0], s[j][1]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if (ps == 0) {
      m_run = mx * csc;
    } else {
      const float m_new = fmaxf(m_run, mx * csc);
      if (m_new > m_run) {
        const float mu = (m_new == -INFINITY) ? 0.f : m_new;
        const float corr = ex2(m_run - mu);
        l_run *= corr;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) { o[nt][0] *= corr; o[nt][1] *= corr; }
        m_run = m_new;
      }
    }
    const float bias = 8.f - ((m_run == -INFINITY) ? 0.f : m_run);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int j = 2 * kk; j < 2 * kk + 2; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          s[j][e] = ex2(fmaf(s[j][e], csc, bias));
      const u32 pa0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
      const u32 pa2 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      uint2 nva, nvbb, nvc, nvd;
      if (kk == 0) {
        nva = ld_shared_u64(vst_a + 2048); nvbb = ld_shared_u64(vst_b + 2048);
        nvc = ld_shared_u64(vst_a + 3072); nvd = ld_shared_u64(vst_b + 3072);
      }
      u32 xa[4], xb[4];
      xa[0] = __byte_perm(va.x, vbb.x, 0x5140); xa[1] = __byte_perm(va.x, vbb.x, 0x7362);
      xa[2] = __byte_perm(va.y, vbb.y, 0x5140); xa[3] = __byte_perm(va.y, vbb.y, 0x7362);
      xb[0] = __byte_perm(vc.x, vd.x, 0x5140); xb[1] = __byte_perm(vc.x, vd.x, 0x7362);
      xb[2] = __byte_perm(vc.y, vd.y, 0x5140); xb[3] = __byte_perm(vc.y, vd.y, 0x7362);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        u32 a0, a1, a2, a3;
        f8x4_f16x4(xa[i], a0, a1);
        f8x4_f16x4(xb[i], a2, a3);
        mma_f16(o[i], a0, a1, a2, a3, pa0, pa2);
      }
      if (kk == 0) { va = nva; vbb = nvbb; vc = nvc; vd = nvd; }
    }
    l_run += ((s[0][0] + s[0][1]) + (s[1][0] + s[1][1])) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]));
  }
  l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
  l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);

  // ---- per-warp partials -> shared memory; o[nt][e] holds output dim 16 t + 8 e + nt (the V fragments' order)
  if (ALIAS) __syncthreads();
  {
    float* d0 = sPart + (qq * 16 + kh * 8 + 2 * t) * 68 + 4 * g;
    *(float4*)d0 = make_float4(o[0][0], o[0][2], o[1][0], o[1][2]);
    *(float4*)(d0 + 32) = make_float4(o[2][0], o[2][2], o[3][0], o[3][2]);
    float* d1 = sPart + (qq * 16 + kh * 8 + 2 * t + 1) * 68 + 4 * g;
    *(float4*)d1 = make_float4(o[0][1], o[0][3], o[1][1], o[1][3]);
    *(float4*)(d1 + 32) = make_float4(o[2][1], o[2][3], o[3][1], o[3][3]);
    if (t == 0) *(float2*)(sPart + (qq * 16 + kh * 8 + g) * 68 + 64) = make_float2(m_run, l_run);
  }
  __syncthreads();
  // ---- merge the 4 warps of each row; push the CTA's partial into the row's owner: thread = (row, 4 dims)
  {
    const int row = tid >> 4, q4 = tid & 15, q4s = (q4 + 2 * (row & 1)) & 15, qoff = 4 * q4s;
    const float* sp = sPart + row * 68;  // quarter k of this row at sp + k * 16 * 68
    const float2 ml0 = *(const float2*)(sp + 64), ml1 = *(const float2*)(sp + 1088 + 64);
    const float2 ml2 = *(const float2*)(sp + 2176 + 64), ml3 = *(const float2*)(sp + 3264 + 64);
    const float M = fmaxf(fmaxf(ml0.x, ml1.x), fmaxf(ml2.x, ml3.x));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w0 = ex2(ml0.x - Mu), w1 = ex2(ml1.x - Mu), w2 = ex2(ml2.x - Mu), w3 = ex2(ml3.x - Mu);
    const float4 a = *(const float4*)(sp + qoff), b4 = *(const float4*)(sp + 1088 + qoff);
    const float4 c = *(const float4*)(sp + 2176 + qoff), d4 = *(const float4*)(sp + 3264 + qoff);
    const float4 v = make_float4(w0 * a.x + w1 * b4.x + w2 * c.x + w3 * d4.x, w0 * a.y + w1 * b4.y + w2 * c.y + w3 * d4.y,
                                 w0 * a.z + w1 * b4.z + w2 * c.z + w3 * d4.z, w0 * a.w + w1 * b4.w + w2 * c.w + w3 * d4.w);
    const int owner = row & (CL - 1), li = (u32)row / CL;
    const int qcol = ((q4s & 7) << 1) | (q4s >> 3);
    u32 dst = mapa_shared(smem_u32(sRecv + (li * CL + rank) * 36), owner);
    u32 mb = mapa_shared(smem_u32(sMbar), owner);
    u32 pv0 = pack_bf16(v.x, v.y), pv1 = pack_bf16(v.z, v.w);
    float lsum = w0 * ml0.y + w1 * ml1.y + w2 * ml2.y + w3 * ml3.y;
    asm volatile("" : "+r"(dst), "+r"(mb), "+r"(pv0), "+r"(pv1), "+f"(lsum));
    cluster_wait();
    st_async2_u32(dst + 8 * qcol, pv0, pv1, mb);
    if (q4 == 0) st_async2(dst + 128, M, lsum, mb);
  }

  // ---- merge this CTA's rows over the cluster
  if constexpr (OWN == 1 && CL == 16) {  // one row per CTA: 4 warps fold 4 partials each, warp 0 finishes
    if (warp >= 4) {
      if (warp == 4 && seq >= c0 && seq < c1) {
        const i64 cloc = cache_loc[b];
        *(uint2*)((nkind ? v_cache : k_cache) + (size_t)cloc * ((size_t)Hkv * 64) + (hp * 2 + nkh) * 64 + cc * 8) = wv_save;
      }
      return;
    }
    float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
    if (warp == 0) {
      const u32 gw = sGate[lane];
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      vs2 = vscale * vscale * (1.f / 64.f);
      asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
    }
    mbar_wait_cluster(smem_u32(sMbar), 0);
    float* sFin = sPart;
    const float* rp = sRecv;
    float M = rp[(lane & 15) * 36 + 32];
    u32 rv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) rv[k] = ((const u32*)(rp + (4 * warp + k) * 36))[lane];
#pragma unroll
    for (int o2 = 8; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    float o0 = 0.f, o1 = 0.f, ls = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float* pc = rp + (4 * warp + k) * 36;
      const float2 mlk = *(const float2*)(pc + 32);
      const float w = ex2(mlk.x - Mu);
      o0 += w * bf_lo(rv[k]);
      o1 += w * bf_hi(rv[k]);
      ls += w * mlk.y;
    }
    if (warp > 0) {
      *(float2*)(sFin + warp * 68 + 2 * lane) = make_float2(o0, o1);
      if (lane == 0) sFin[warp * 68 + 64] = ls;
    }
    bar_named(1, 128);
    if (warp == 0) {
      const float2 v1 = *(const float2*)(sFin + 1 * 68 + 2 * lane);
      const float2 v2 = *(const float2*)(sFin + 2 * 68 + 2 * lane);
      const float2 v3 = *(const float2*)(sFin + 3 * 68 + 2 * lane);
      const float l1 = sFin[1 * 68 + 64], l2 = sFin[2 * 68 + 64], l3 = sFin[3 * 68 + 64];
      o0 = (o0 + v1.x) + (v2.x + v3.x);
      o1 = (o1 + v1.y) + (v2.y + v3.y);
      ls = (ls + l1) + (l2 + l3);
      // rmsnorm(o * inv) = o * inv * rsqrt(inv^2 mean(o^2) + eps): the square sum does not wait for the division
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      const float sc2 = rsqrt_f32(ss * vs2 + eps * ls * ls);
      *(u32*)(out + ((size_t)b * Hq + hp * 16 + rank) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
  } else if (warp < OWN && rank + CL * warp < 16) {
    mbar_wait_cluster(smem_u32(sMbar), 0);
    const int row = rank + CL * warp;
    const float* rp = sRecv + warp * CL * 36;
    float mA = -INFINITY, lA = 0.f;
    if (lane < CL) { mA = rp[lane * 36 + 32]; lA = rp[lane * 36 + 33]; }
    float M = mA;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float wA = ex2(mA - Mu);
    float ls = wA * lA;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o2);
    float o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int c = 0; c < CL; ++c) {
      const float w = __shfl_sync(0xffffffffu, wA, c);
      const u32 v = ((const u32*)(rp + c * 36))[lane];
      o0 += w * bf_lo(v);
      o1 += w * bf_hi(v);
    }
    const float inv = vscale / ls;
    o0 *= inv;
    o1 *= inv;
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
    const u32 gw = sGate[warp * 32 + lane];
    const float y0 = o0 * rs / (1.f + __expf(-bf_lo(gw)));
    const float y1 = o1 * rs / (1.f + __expf(-bf_hi(gw)));
    *(u32*)(out + ((size_t)b * Hq + hp * 16 + row) * 64 + 2 * lane) = pack_bf16(y0, y1);
  }
}

// Decode sliding: a cluster per KV head, four warps per CTA, one 32-token quarter per warp.
// Two 64-token halves occupy the two 64-byte halves of each shared row. Query and output math are unchanged;
// splitting the heads doubles the available SM parallelism and halves the warps and shared memory per CTA.
template <int CL, int NTILE, bool P1>
__global__ void __launch_bounds__(128, 6) __cluster_dims__(CL, 1, 1) attn_dec_hs(KARGS) {
  constexpr int OWN = (8 + CL - 1) / CL, NPASS = NTILE / 2;
  extern __shared__ __align__(128) u8 smem[];
  u8* sK = smem;                                  // [NPASS][64][128], two 64-token halves packed into each row
  u8* sV = sK + NPASS * STAGE_BYTES;
  u8* sQ = sV + NPASS * STAGE_BYTES;              // eight queries, zero-padded HMMA fragments, XOR-swizzled 16-byte vectors
  float* sCS = (float*)(sQ + 2048);               // [32][2]
  u32* sGate = (u32*)(sCS + 64);                  // [OWN][32]
  float* sRecv = (float*)(sGate + OWN * 32);      // [OWN][CL][36]: the cluster's 136B bf16x2 partials of this CTA's rows
  unsigned long long* sMbar = (unsigned long long*)(sRecv + OWN * CL * 36);
  // [4 token quarters][8 rows][68] per-warp partials: over the stages when they are large (one more barrier)
  constexpr bool ALIAS = NTILE >= 4;
  float* sPart = ALIAS ? (float*)smem : (float*)(sMbar + 2);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int hp = blockIdx.y;
  const int Hq = 8 * Hkv;
  const int b = blockIdx.x >> 4, rank = (int)cluster_ctarank();
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  if (tid == 0) {
    const int nown = (8 - rank + CL - 1) >> 4;  // rows r < 8 with r % CL == rank
    mbar_init(smem_u32(sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(sMbar), (u32)(nown * CL * 136));
  }
  cluster_arrive_relaxed();  // every CTA is running and its mbarrier initialized before anyone stores into it

  // ---- independent loads first
  if (warp < OWN && rank + CL * warp < 8) {
    const int row = rank + CL * warp, h = hp * 8 + row;
    cp_async4(smem_u32(sGate + warp * 32 + lane),
              qkv + (size_t)b * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + 2 * lane);
  }
  const int seq = seq_lens[b];
  const int cc = tid & 7;
  uint4 raw = make_uint4(0, 0, 0, 0);
  const int nkind = (tid >> 3) & 1;
  if (tid < 64) {
    const int gq = tid >> 3;
    raw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (hp * 8 + gq) * 64 + cc * 8);
  } else if (tid < 80) {
    raw = *(const uint4*)(qkv + (size_t)b * qkv_stride + (Hq + nkind * Hkv + hp) * 64 + cc * 8);
  }
  uint2 wv_save = make_uint2(0, 0);
  if (rope && tid >= 96) {
    float sn, cs;
    fast_sincosf((float)positions[b] * inv_freq[tid - 96], &sn, &cs);
    *(float2*)(sCS + scs_off(tid - 96)) = make_float2(cs, sn);
  } else if (P1 && tid >= 80 && tid < 96) {
    const int pfi = maxp - window + rank * 128 + (tid - 80) * 8;
    if (pfi >= 0 && pfi < maxp)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(page_table + (size_t)b * maxp + pfi));
  }

  // ---- this CTA's slice [c0, c1) of the window [st, seq]; position seq is the new token
  const int st = window ? max(0, seq - window + 1) : 0;
  const int n = seq + 1 - st;
  const int chunk = (((n + CL - 1) >> 4) + 15) & ~15;
  const int c0 = st + min(n, rank * chunk), c1 = st + min(n, rank * chunk + chunk);
  const int cend = min(c1, seq);  // cached rows end
  {
    const int* pt = page_table + (size_t)b * maxp;
    const int rc = tid >> 2, dc = tid & 3;
    int prow[NPASS][4];
#pragma unroll
    for (int k = 0; k < NPASS; ++k)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int p = c0 + k * 128 + rc + 32 * i;
        prow[k][i] = P1 ? ldg_i32_p(pt + p, p < cend)
                        : ((ldg_i32_p(pt + (p >> log2P), p < cend) << log2P) + (p & ((1 << log2P) - 1)));
      }
    const u32 rowb = (u32)Hkv * 64u;
    const u8* kg = k_cache + hp * 64 + dc * 16;
    const u8* vg = v_cache + hp * 64 + dc * 16;
#pragma unroll
    for (int k = 0; k < NPASS; ++k)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int tok = rc + 32 * i, row = tok & 63, half = tok >> 6;
        const int p = c0 + k * 128 + tok;
        const size_t src = (size_t)(u32)prow[k][i] * rowb;
        const u32 dst = smem_u32(sK + k * STAGE_BYTES + row * 128 + (((4 * half + dc) ^ swz(row)) << 4));
        if (p != seq) {
          cp_async16(dst, kg + src, p < cend ? 16 : 0);
          cp_async16(dst + NPASS * STAGE_BYTES, vg + src, p < cend ? 16 : 0);
        }
      }
    cp_commit();
  }

  __syncthreads();
  if (tid < 64) {  // queries: rmsnorm (+rope) -> f16
    const int gq = tid >> 3;
    float x[8];
    unpack8(raw, x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= r;
    if (rope) rope8_cs(x, sCS, cc);
    uint4 w;
    w.x = pack_f16(x[0], x[1]);
    w.y = pack_f16(x[2], x[3]);
    w.z = pack_f16(x[4], x[5]);
    w.w = pack_f16(x[6], x[7]);
    // Materialize complete HMMA A fragments, including the zero dummy query rows. The XOR spreads the
    // 16-byte fragments over shared-memory banks; LDS.128 supplies contiguous registers directly.
    const int qsw = 4 * ((cc & 1) ^ (gq & 1)) + (cc >> 1);
    *(uint4*)(sQ + (gq * 8 + qsw) * 16) = w;
  } else if (tid < 96) {  // all lanes of warp 2 take part in the new-row norm; lanes 16..31 are unused
    if (seq >= c0 && seq < c1) {
      uint2 wv;
      new_kv_row(raw, nkind, 0, cc, sCS, rope, eps, kscale, vscale, wv);
      if (tid < 80) {
        const int rr = seq - c0, k = rr >> 7, row = rr & 63, half = (rr >> 6) & 1;
        *(uint2*)((nkind ? sV : sK) + k * STAGE_BYTES + row * 128 + (((half * 4 + (cc >> 1)) ^ swz(row)) << 4) +
                  (cc & 1) * 8) = wv;
        wv_save = wv;
      }
    }
  }

  cp_wait<0>();
  __syncthreads();

  const int kh = __shfl_sync(0xffffffffu, warp >> 1, 0), qq = __shfl_sync(0xffffffffu, warp, 0), tb = 32 * (qq & 1);
  u32 qa[4][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 q = ld_shared_v4(smem_u32(sQ + (g * 8 + 4 * (h ^ (g & 1)) + t) * 16));
    qa[2 * h][0] = q.x; qa[2 * h][1] = q.y;
    qa[2 * h + 1][0] = q.z; qa[2 * h + 1][1] = q.w;
  }
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  const int k_off = (tb + g) * 128 + (((4 * kh + t) ^ swz(g)) << 4);
  const int cb = 4 * kh + (g >> 1), bo = (g & 1) * 8;
  const int va_off = tb * 128 + (2 * t) * 128 + ((cb ^ swz(2 * t)) << 4) + bo;
  const int vb_off = tb * 128 + (2 * t + 1) * 128 + ((cb ^ swz(2 * t + 1)) << 4) + bo;
  float m_run = -INFINITY, l_run = 0.f, o[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[i][e] = 0.f;

#pragma unroll
  for (int ps = 0; ps < NPASS; ++ps) {
    const int ti = 2 * ps + (qq >> 1);
    const int tpos0 = c0 + ti * TILE + tb;
    if (tpos0 >= c1) break;
    const u8* Kst = sK + ps * STAGE_BYTES;
    const u8* Vst = sV + ps * STAGE_BYTES;
    float s[4][4];
    u32 kr[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 kw = ld_shared_v4(smem_u32(Kst + k_off + j * 1024));
      kr[j][0] = kw.x; kr[j][1] = kw.y; kr[j][2] = kw.z; kr[j][3] = kw.w;
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
    }
    // Reuse Q's fragment while four independent dot products cover the HMMA dependency latency.
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        u32 k0, k1;
        f8x4_f16x4(kr[j][ks], k0, k1);
        mma_f16(s[j], qa[ks][0], 0u, qa[ks][1], 0u, k0, k1);
      }
    if (tpos0 + 32 > c1) {
      const int rem = c1 - (tpos0 + 2 * t);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (8 * j + e >= rem) s[j][e] = -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fmaxf(s[j][0], s[j][1]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if (ps == 0) {
      m_run = mx * csc;
    } else {
      const float m_new = fmaxf(m_run, mx * csc);
      if (m_new > m_run) {
        const float mu = (m_new == -INFINITY) ? 0.f : m_new;
        const float corr = ex2(m_run - mu);
        l_run *= corr;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) { o[nt][0] *= corr; o[nt][1] *= corr; }
        m_run = m_new;
      }
    }
    const float bias = 8.f - ((m_run == -INFINITY) ? 0.f : m_run);
    const u32 vst_a = smem_u32(Vst) + va_off, vst_b = smem_u32(Vst) + vb_off;
    uint2 va = ld_shared_u64(vst_a), vbb = ld_shared_u64(vst_b);
    uint2 vc = ld_shared_u64(vst_a + 1024), vd = ld_shared_u64(vst_b + 1024);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int j = 2 * kk; j < 2 * kk + 2; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          s[j][e] = ex2(fmaf(s[j][e], csc, bias));
      const u32 pa0 = pack_f16(s[2 * kk][0], s[2 * kk][1]);
      const u32 pa2 = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      uint2 nva, nvbb, nvc, nvd;
      if (kk == 0) {
        nva = ld_shared_u64(vst_a + 2048); nvbb = ld_shared_u64(vst_b + 2048);
        nvc = ld_shared_u64(vst_a + 3072); nvd = ld_shared_u64(vst_b + 3072);
      }
      u32 xa[4], xb[4];
      xa[0] = __byte_perm(va.x, vbb.x, 0x5140); xa[1] = __byte_perm(va.x, vbb.x, 0x7362);
      xa[2] = __byte_perm(va.y, vbb.y, 0x5140); xa[3] = __byte_perm(va.y, vbb.y, 0x7362);
      xb[0] = __byte_perm(vc.x, vd.x, 0x5140); xb[1] = __byte_perm(vc.x, vd.x, 0x7362);
      xb[2] = __byte_perm(vc.y, vd.y, 0x5140); xb[3] = __byte_perm(vc.y, vd.y, 0x7362);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        u32 a0, a1, a2, a3;
        f8x4_f16x4(xa[i], a0, a1);
        f8x4_f16x4(xb[i], a2, a3);
        mma_f16(o[i], a0, a1, a2, a3, pa0, pa2);
      }
      if (kk == 0) { va = nva; vbb = nvbb; vc = nvc; vd = nvd; }
    }
    l_run += ((s[0][0] + s[0][1]) + (s[1][0] + s[1][1])) + ((s[2][0] + s[2][1]) + (s[3][0] + s[3][1]));
  }
  l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
  l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);

  // ---- per-warp partials -> shared memory; o[nt][e] holds output dim 16 t + 8 e + nt (the V fragments' order)
  if (ALIAS) __syncthreads();
  {
    float* d0 = sPart + (qq * 8 + 2 * t) * 68 + 4 * g;
    *(float4*)d0 = make_float4(o[0][0], o[0][2], o[1][0], o[1][2]);
    *(float4*)(d0 + 32) = make_float4(o[2][0], o[2][2], o[3][0], o[3][2]);
    float* d1 = sPart + (qq * 8 + 2 * t + 1) * 68 + 4 * g;
    *(float4*)d1 = make_float4(o[0][1], o[0][3], o[1][1], o[1][3]);
    *(float4*)(d1 + 32) = make_float4(o[2][1], o[2][3], o[3][1], o[3][3]);
    if (t == 0) *(float2*)(sPart + (qq * 8 + g) * 68 + 64) = make_float2(m_run, l_run);
  }
  __syncthreads();
  // ---- merge the 4 warps of each row; push the CTA's partial into the row's owner: thread = (row, 4 dims)
  {
    const int row = tid >> 4, q4 = tid & 15;
    const float* sp = sPart + row * 68;  // quarter k of this row at sp + k * 8 * 68
    const float2 ml0 = *(const float2*)(sp + 64), ml1 = *(const float2*)(sp + 544 + 64);
    const float2 ml2 = *(const float2*)(sp + 1088 + 64), ml3 = *(const float2*)(sp + 1632 + 64);
    const float M = fmaxf(fmaxf(ml0.x, ml1.x), fmaxf(ml2.x, ml3.x));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w0 = ex2(ml0.x - Mu), w1 = ex2(ml1.x - Mu), w2 = ex2(ml2.x - Mu), w3 = ex2(ml3.x - Mu);
    const float4 a = *(const float4*)(sp + 4 * q4), b4 = *(const float4*)(sp + 544 + 4 * q4);
    const float4 c = *(const float4*)(sp + 1088 + 4 * q4), d4 = *(const float4*)(sp + 1632 + 4 * q4);
    const float4 v = make_float4(w0 * a.x + w1 * b4.x + w2 * c.x + w3 * d4.x, w0 * a.y + w1 * b4.y + w2 * c.y + w3 * d4.y,
                                 w0 * a.z + w1 * b4.z + w2 * c.z + w3 * d4.z, w0 * a.w + w1 * b4.w + w2 * c.w + w3 * d4.w);
    const int owner = row & (CL - 1), li = (u32)row / CL;
    const int qcol = ((q4 & 7) << 1) | (q4 >> 3);
    u32 dst = mapa_shared(smem_u32(sRecv + (li * CL + rank) * 36), owner);
    u32 mb = mapa_shared(smem_u32(sMbar), owner);
    u32 pv0 = pack_bf16(v.x, v.y), pv1 = pack_bf16(v.z, v.w);
    float lsum = w0 * ml0.y + w1 * ml1.y + w2 * ml2.y + w3 * ml3.y;
    asm volatile("" : "+r"(dst), "+r"(mb), "+r"(pv0), "+r"(pv1), "+f"(lsum));
    cluster_wait();
    st_async2_u32(dst + 8 * qcol, pv0, pv1, mb);
    if (q4 == 0) st_async2(dst + 128, M, lsum, mb);
  }

  // ---- merge this CTA's rows over the cluster
  if (seq >= c0 && seq < c1 && tid >= 64 && tid < 80) {
    const i64 cloc = cache_loc[b];
    *(uint2*)((nkind ? v_cache : k_cache) + (size_t)cloc * ((size_t)Hkv * 64) + hp * 64 + cc * 8) = wv_save;
  }
  if constexpr (OWN == 1 && CL == 16) {
    if (rank >= 8) return;  // one row per owner CTA: warp w folds four partials, warp 0 finishes
    float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;  // sigmoid of the gate logits, while the peers' partials arrive
    if (qq == 0) {
      const u32 gw = sGate[lane];
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      vs2 = vscale * vscale * (1.f / 64.f);
      asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
    }
    mbar_wait_cluster(smem_u32(sMbar), 0);
    float* sFin = sPart;  // [4 warps][68]: the pre-merge rows are consumed
    const float* rp = sRecv;
    float M = rp[(lane & 15) * 36 + 32];
    u32 rv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) rv[k] = ((const u32*)(rp + (4 * qq + k) * 36))[lane];
#pragma unroll
    for (int o2 = 8; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    float o0 = 0.f, o1 = 0.f, ls = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float* pc = rp + (4 * qq + k) * 36;
      const float2 mlk = *(const float2*)(pc + 32);
      const float w = ex2(mlk.x - Mu);
      o0 += w * bf_lo(rv[k]);
      o1 += w * bf_hi(rv[k]);
      ls += w * mlk.y;
    }
    if (qq > 0) {
      *(float2*)(sFin + qq * 68 + 2 * lane) = make_float2(o0, o1);
      if (lane == 0) sFin[qq * 68 + 64] = ls;
    }
    __syncthreads();
    if (qq == 0) {
      const float2 v1 = *(const float2*)(sFin + 1 * 68 + 2 * lane);
      const float2 v2 = *(const float2*)(sFin + 2 * 68 + 2 * lane);
      const float2 v3 = *(const float2*)(sFin + 3 * 68 + 2 * lane);
      const float l1 = sFin[1 * 68 + 64], l2 = sFin[2 * 68 + 64], l3 = sFin[3 * 68 + 64];
      o0 = (o0 + v1.x) + (v2.x + v3.x);
      o1 = (o1 + v1.y) + (v2.y + v3.y);
      ls = (ls + l1) + (l2 + l3);
      // rmsnorm(o * inv) = o * inv * rsqrt(inv^2 mean(o^2) + eps): the square sum does not wait for the division
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      const float sc2 = rsqrt_f32(ss * vs2 + eps * ls * ls);
      *(u32*)(out + ((size_t)b * Hq + hp * 8 + rank) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
  } else if (warp < OWN && rank + CL * warp < 8) {
    mbar_wait_cluster(smem_u32(sMbar), 0);
    const int row = rank + CL * warp;
    const float* rp = sRecv + warp * CL * 36;
    float mA = -INFINITY, lA = 0.f;
    if (lane < CL) { mA = rp[lane * 36 + 32]; lA = rp[lane * 36 + 33]; }
    float M = mA;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float wA = ex2(mA - Mu);
    float ls = wA * lA;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o2);
    float o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int c = 0; c < CL; ++c) {
      const float w = __shfl_sync(0xffffffffu, wA, c);
      const u32 v = ((const u32*)(rp + c * 36))[lane];
      o0 += w * bf_lo(v);
      o1 += w * bf_hi(v);
    }
    const float inv = vscale / ls;
    o0 *= inv;
    o1 *= inv;
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
    const u32 gw = sGate[warp * 32 + lane];
    const float y0 = o0 * rs / (1.f + __expf(-bf_lo(gw)));
    const float y1 = o1 * rs / (1.f + __expf(-bf_hi(gw)));
    *(u32*)(out + ((size_t)b * Hq + hp * 8 + row) * 64 + 2 * lane) = pack_bf16(y0, y1);
  }
}

// ======================= verify, sliding window: one cluster of CL CTAs per (request, kv head) ================
// CTA = a slice of the window for ONE kv head; a stage holds 128 tokens' 64-byte K (and V) rows, two tokens per
// 128-byte shared-memory row (token r and 64 + r), so the 128B-swizzle wgmma layouts of the two-head kernel apply
// with the warpgroup index in place of the head index: warpgroup w takes tokens [64 w, 64 w + 64) of every stage.
// All stages are requested at once (processed last-first: the block's new tokens sit in the last stage of the last
// CTA and are ready early). Warpgroups are merged in shared memory, then each CTA pushes one partial per output row
// into the shared memory of the CTA owning it (st.async, counted on the owner's mbarrier).
template <int CL, int NSTG, bool P1>
__global__ void __launch_bounds__(256, 1) __cluster_dims__(CL, 1, 1) attn_ver_sl(KARGS) {
  constexpr int L = 8, OWN = 64 / CL;
  static_assert(CL == 16, "the final merge assumes 4 rows per CTA");
  extern __shared__ u8 smem_raw[];
  u8* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  u8* sK = smem;                         // [NSTG][64][128 B] e4m3, 128B swizzle
  u8* sV = sK + NSTG * STAGE_BYTES;
  u8* sQ = sV + NSTG * STAGE_BYTES;      // [64 rows][128 B] e4m3 (bytes 0..63), 128B swizzle
  u8* sVh = sQ + 8192;                   // [2][64 tok][64] f16, 128B swizzle
  u8* sOnes = sVh + 16384;               // ones column of [V | 1]
  float* sCS = (float*)(sOnes + 2048);   // [8][32][2]
  u32* sGate = (u32*)(sCS + L * 64);     // [OWN][32]
  float* sRecv = (float*)(sGate + OWN * 32);  // [CL source CTAs][OWN][68]
  unsigned long long* sMbar = (unsigned long long*)(sRecv + OWN * CL * 68);
  u8* sNew = (u8*)(sMbar + 2);           // [2 kinds][8 tokens][64] e4m3: the block's new key / value rows
  float* sPart = (float*)(sNew + 1024);  // [64][68] warpgroup 1 partials (own buffer: no pre-write barrier)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int wg = tid >> 7, wtid = tid & 127, w4 = warp & 3;
  const int kvh = blockIdx.y;
  const int Hq = 8 * Hkv;
  const int b = blockIdx.x >> 4, rank = (int)cluster_ctarank();
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  if (tid == 0) {
    mbar_init(smem_u32(sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(sMbar), (u32)(OWN * CL * 136));
  }
  cluster_arrive_relaxed();

  // ---- independent loads first: gate rows (cp.async), queries, new rows, positions
  for (int i = warp; i < OWN; i += 8) {
    const int row = rank + CL * i, j = row >> 3, gq = row & 7;
    cp_async4(smem_u32(sGate + i * 32 + lane),
              qkv + (size_t)(b * L + j) * qkv_stride + (Hq + 2 * Hkv) * 64 + (kvh * 8 + gq) * 64 + 2 * lane);
  }
  const int seq = seq_lens[b];
  const int cc = tid & 7, crow = tid >> 3;  // query / new-row mapping: 8 dims (cc) of rows crow, crow + 32
  uint4 qraw[2];
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int r = pass * 32 + crow, j = r >> 3, gq = r & 7;
    qraw[pass] = *(const uint4*)(qkv + (size_t)(b * L + j) * qkv_stride + (kvh * 8 + gq) * 64 + cc * 8);
  }
  // new rows: thread < 128 -> (kind = crow & 1, token jj = crow >> 1)
  const int njj = crow & 7, nkind = crow >> 3;
  uint4 nraw = make_uint4(0, 0, 0, 0);
  i64 cloc = 0;
  if (tid < 128) {
    nraw = *(const uint4*)(qkv + (size_t)(b * L + njj) * qkv_stride + (Hq + nkind * Hkv + kvh) * 64 + cc * 8);
    if (rank == CL - 1) cloc = cache_loc[b * L + njj];
  }
  const float rpos = rope ? (float)positions[b * L + (tid >> 5)] : 0.f;
  const float rfreq = rope ? inv_freq[tid & 31] : 0.f;
  // ---- this CTA's slice [c0, c1) of the cached rows [st, seq), split evenly; the block's L new rows are not in any
  // slice (2047 + 8 rows would overflow 16 x 128): every owner attends its rows to them in the final merge
  const int st = window ? max(0, seq - window + 1) : 0;
  const int chunk = (((seq - st + CL - 1) >> 4) + 15) & ~15;
  const int c0 = min(st + rank * chunk, seq);
  const int c1 = (rank == CL - 1) ? seq : min(st + (rank + 1) * chunk, seq);
  const int cend = c1;
  const int nstg = (c1 - c0 + 127) >> 7;
  {
    const int ct = tid & 3, ctok = tid >> 2;  // copy mapping: 16-byte chunk ct of tokens ctok, ctok + 64
    const int* pt = page_table + (size_t)b * maxp;
    int prow[NSTG][2];
#pragma unroll
    for (int s = 0; s < NSTG; ++s)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int p = c0 + s * 128 + ctok + 64 * i;
        prow[s][i] = P1 ? ldg_i32_p(pt + p, p < cend)
                        : ((ldg_i32_p(pt + (p >> log2P), p < cend) << log2P) + (p & ((1 << log2P) - 1)));
      }
    const u32 rowb = (u32)Hkv * 64u;
    const u8* kg = k_cache + kvh * 64 + ct * 16;
    const u8* vg = v_cache + kvh * 64 + ct * 16;
#pragma unroll
    for (int s = 0; s < NSTG; ++s)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int p = c0 + s * 128 + ctok + 64 * i;
        const size_t src = (size_t)(u32)prow[s][i] * rowb;
        u8* dk = sK + s * STAGE_BYTES + ctok * 128 + (((4 * i + ct) ^ (ctok & 7)) << 4);
        // cached rows from global memory; the block's new rows are stored from registers below; rows past the
        // slice are zeroed (masked, and V must not hold NaN bytes) without the async copy, so a stage without
        // cached rows is complete before the copies land
        if (p < cend) {
          cp_async16(smem_u32(dk), kg + src, 16);
          cp_async16(smem_u32(dk + NSTG * STAGE_BYTES), vg + src, 16);
        } else if (p >= c1 && s < nstg) {
          *(uint4*)dk = make_uint4(0, 0, 0, 0);
          *(uint4*)(dk + NSTG * STAGE_BYTES) = make_uint4(0, 0, 0, 0);
        }
      }
    cp_commit();
  }
  // RoPE angles and the ones column after the copies are out (sincosf takes its slow path at large angles)
  if (rope) {
    float sn, cs;
    fast_sincosf(rpos * rfreq, &sn, &cs);
    *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
  }
  if (tid >= 128) {  // ones column of [V | 1] (2 KB shared across kk = 0..3)
    const int ci = tid & 127, r = (ci >> 3) & 7, phys = ci & 7;
    *(uint4*)(sOnes + ci * 16) = ((phys ^ r) == 0) ? make_uint4(0x3C00u, 0u, 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {  // queries: rmsnorm (+rope) -> e4m3
    const int r = pass * 32 + crow, j = r >> 3;
    float x[8];
    unpack8(qraw[pass], x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= rs;
    if (rope) rope8_cs(x, sCS + j * 64, cc);
    uint2 wv;
    wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
    wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
    *(uint2*)(sQ + r * 128 + (((cc >> 1) ^ (r & 7)) << 4) + (cc & 1) * 8) = wv;
  }
  if (tid < 128) {  // the block's new key / value rows of this kv head
    float x[8];
    unpack8(nraw, x);
    if (nkind == 0) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) rope8_cs(x, sCS + njj * 64, cc);
    }
    const float inv = rcp_f32(nkind ? vscale : kscale);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= inv;
    uint2 wv;
    wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
    wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
    *(uint2*)(sNew + nkind * 512 + njj * 64 + cc * 8) = wv;
    if (rank == CL - 1)
      *(uint2*)((nkind ? v_cache : k_cache) + (size_t)cloc * ((size_t)Hkv * 64) + kvh * 64 + cc * 8) = wv;
  }
  // ---- per warpgroup: tokens [64 wg, 64 wg + 64) of each stage, last stage first
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  // V^T of this warpgroup's 64 tokens: [72 rows][64 B] e4m3, K-major B of the FP8 PV (64B swizzle), row 64 = ones;
  // transposed with ldmatrix.trans + byte permutes + stmatrix exactly as in attn_vp (dims 16 w4.. of chunk 4 wg + w4)
  const u32 vh_addr = smem_u32(sVh + wg * 8192);
  const u32 dvt_lo = ((vh_addr & 0x3FFFF) >> 4) | (1u << 16), dvt_hi = 32u | (2u << 30);
  const u32 vrd = lane * 128 + (((4 * wg + w4) ^ (lane & 7)) << 4);
  const int vmi = lane >> 3, vrr = lane & 7, vn = 16 * w4 + 2 * vrr + (((vrr >= 4) ? 1 : 0) ^ (vmi & 1));
  const u32 vwr = vh_addr + vn * 64 + ((((vmi >> 1) ^ (vn >> 1)) & 3) << 4);
  const u32 vsel0 = (g < 4) ? 0x6420u : 0x7531u, vsel1 = vsel0 ^ 0x1111u;
  asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(vh_addr + 4096 + 4 * wtid), "r"(wtid < 16 ? 0x38383838u : 0u) : "memory");
  const unsigned long long dQ = gdesc(smem_u32(sQ));
  const unsigned long long dK = gdesc(smem_u32(sK) + 64 * wg);
  int qlo[2], qhi[2];
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int jq = 2 * w4 + hf;
    qhi[hf] = min(c1 - 1, seq + jq);
    qlo[hf] = window ? seq + jq - window + 1 : 0;
  }
  float m_run[2] = {-INFINITY, -INFINITY};
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  cp_wait<0>();
  fence_async_smem();
  __syncthreads();
  // the final merge's half-1 warp of row rank + CL * (warp & 3) keeps the row's query dims 2 lane, 2 lane + 1 (sQ is
  // overwritten by the merge buffers)
  u16 qnew = 0;
  if (warp >= 4) {
    const int row = rank + CL * (warp & 3), qc = lane >> 2;
    qnew = *(const u16*)(sQ + row * 128 + (((qc >> 1) ^ (row & 7)) << 4) + (qc & 1) * 8 + 2 * (lane & 3));
  }
#pragma unroll 1
  for (int it = 0; it < nstg; ++it) {
    const int s = nstg - 1 - it;
    const int tpos0 = c0 + s * 128 + 64 * wg;
    if (tpos0 >= c1) continue;
    {
      const u32 ra = smem_u32(sV + s * STAGE_BYTES) + vrd;
      u32 d0, d1, d2, d3, e0, e1, e2, e3;
      ldsm_x4_t(ra, d0, d1, d2, d3);
      ldsm_x4_t(ra + 32 * 128, e0, e1, e2, e3);
      stsm_x4(vwr, prmt(d0, d1, vsel0), prmt(d0, d1, vsel1), prmt(d2, d3, vsel0), prmt(d2, d3, vsel1));
      stsm_x4(vwr ^ 32u, prmt(e0, e1, vsel0), prmt(e0, e1, vsel1), prmt(e2, e3, vsel0), prmt(e2, e3, vsel1));
    }
    float sc[32];
    const unsigned long long dKs = dK + (unsigned long long)((s * STAGE_BYTES) >> 4);
    int need_mask = (tpos0 + TILE > c1) || (tpos0 + TILE > seq + 1) || (window && tpos0 < seq + L - window);
    asm volatile("" : "+r"(need_mask));  // decided before the wgmmas (nothing scheduled between them)
    fence_acc<32>(sc);  // pin the accumulators: no compiler waits between the chained wgmmas
    wg_fence();
    wgmma_qk_lh(sc, (u32)dQ, (u32)(dQ >> 32), (u32)dKs, (u32)(dKs >> 32), 0);
    wgmma_qk_lh(sc, (u32)dQ + 2, (u32)(dQ >> 32), (u32)dKs + 2, (u32)(dKs >> 32), 1);
    wg_commit();
    fence_acc<32>(sc);
    wg_wait<0>();
    fence_acc<32>(sc);
    if (need_mask) {
      const int tpos = tpos0 + 2 * t;
      const int rem0 = qhi[0] - tpos, rem1 = qhi[1] - tpos;
      const int rlo0 = qlo[0] - tpos, rlo1 = qlo[1] - tpos;
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int c = 8 * j + (e & 1);
          const bool ok = (e >> 1) ? (c >= rlo1 && c <= rem1) : (c >= rlo0 && c <= rem0);
          if (!ok) sc[4 * j + e] = -INFINITY;
        }
    }
    float m_new[2];
    bool grow = false;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fmaxf(sc[4 * j + 2 * hf], sc[4 * j + 2 * hf + 1]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      m_new[hf] = fmaxf(m_run[hf], ceilf(mx * csc * 8.f) * 0.125f);  // multiple of 1/8: exact byte-domain constant
      grow |= m_new[hf] > m_run[hf];
    }
    if (it == 0) {
      m_run[0] = m_new[0];
      m_run[1] = m_new[1];
    } else if (__any_sync(0xffffffffu, grow)) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float mu = (m_new[hf] == -INFINITY) ? 0.f : m_new[hf];
        const float corr = ex2(m_run[hf] - mu);
        m_run[hf] = m_new[hf];
#pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
          o[4 * nt + 2 * hf] *= corr;
          o[4 * nt + 2 * hf + 1] *= corr;
        }
      }
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const float bias = 8.f - ((m_run[hf] == -INFINITY) ? 0.f : m_run[hf]);
      const float bK = fmaf(8.f, bias, 56.f + 12582912.f), csc8 = 8.f * csc;  // byte-domain e4m3 P (see attn_vp)
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) sc[4 * j + 2 * hf + e] = fmaxf(fmaf(sc[4 * j + 2 * hf + e], csc8, bK), 12582912.f);
    }
    u32 pa[2][4];  // e4m3 P (FA3 key order, P <= 256: the max is exact here)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j0 = 4 * h;
      pa[h][0] = pack_lo4(sc[4 * j0], sc[4 * j0 + 1], sc[4 * j0 + 4], sc[4 * j0 + 5]);
      pa[h][1] = pack_lo4(sc[4 * j0 + 2], sc[4 * j0 + 3], sc[4 * j0 + 6], sc[4 * j0 + 7]);
      pa[h][2] = pack_lo4(sc[4 * j0 + 8], sc[4 * j0 + 9], sc[4 * j0 + 12], sc[4 * j0 + 13]);
      pa[h][3] = pack_lo4(sc[4 * j0 + 10], sc[4 * j0 + 11], sc[4 * j0 + 14], sc[4 * j0 + 15]);
    }
    fence_async_smem();
    fence_frag8(pa);
    fence_acc<36>(o);
    wg_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h) wgmma_pv72_e4m3(o, pa[h][0], pa[h][1], pa[h][2], pa[h][3], dvt_lo + 2 * h, dvt_hi);
    wg_commit();
    fence_acc<36>(o);
    wg_wait<0>();
    fence_acc<36>(o);
    if (it + 1 < nstg) bar_named(1 + wg, 128);  // sVh is rewritten by the next stage
  }
  {
    float4* sm_wt = (float4*)sPart + wtid;
    float2* sml_base = (float2*)((float4*)sPart + 1024);
    u32 dst[2], mb[2];
    if (wg == 1) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = 16 * w4 + 8 * hf + g;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
          const int nt0 = 2 * g4, nt1 = 2 * g4 + 1;
          sm_wt[128 * (4 * hf + g4)] = make_float4(o[4 * nt0 + 2 * hf], o[4 * nt0 + 2 * hf + 1], o[4 * nt1 + 2 * hf], o[4 * nt1 + 2 * hf + 1]);
        }
        if (t == 0) sml_base[row] = make_float2(m_run[hf], o[32 + 2 * hf]);
      }
    } else {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = 16 * w4 + 8 * hf + g;
        const int owner = row & (CL - 1), li = row >> 4;
        dst[hf] = mapa_shared(smem_u32(sRecv + (rank * OWN + li) * 36), owner);
        mb[hf] = mapa_shared(smem_u32(sMbar), owner);
      }
      asm volatile("" : "+r"(dst[0]), "+r"(dst[1]), "+r"(mb[0]), "+r"(mb[1]));
    }
    __syncthreads();
    cluster_wait();  // every peer is running with its mbarrier initialized
    if (wg == 0) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = 16 * w4 + 8 * hf + g;
        float4 s4[4];
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) s4[g4] = sm_wt[128 * (4 * hf + g4)];
        const float2 ml1 = sml_base[row];
        const float M = fmaxf(m_run[hf], ml1.x);
        const float Mu = (M == -INFINITY) ? 0.f : M;
        const float a0 = ex2(m_run[hf] - Mu), a1 = ex2(ml1.x - Mu);
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const int b0 = 16 * g2 + 2 * hf;
          const float4 va = s4[2 * g2], vb = s4[2 * g2 + 1];
          st_async4_u32(dst[hf] + 64 * g2 + 16 * t,
                        pack_bf16(o[b0] * a0 + va.x * a1, o[b0 + 1] * a0 + va.y * a1),
                        pack_bf16(o[b0 + 4] * a0 + va.z * a1, o[b0 + 5] * a0 + va.w * a1),
                        pack_bf16(o[b0 + 8] * a0 + vb.x * a1, o[b0 + 9] * a0 + vb.y * a1),
                        pack_bf16(o[b0 + 12] * a0 + vb.z * a1, o[b0 + 13] * a0 + vb.w * a1), mb[hf]);
        }
        if (t == 0) st_async2(dst[hf] + 128, M, o[32 + 2 * hf] * a0 + ml1.y * a1, mb[hf]);
      }
    }
  }
  // ---- merge this CTA's rows over the cluster: warps (row i, half hf8) fold 8 partials each; half 1 first attends
  // the row to the block's new rows (causal: query token j sees new rows 0..j) while the peers' partials arrive
  {
    float* sFin = sPart;  // [4 rows][2 halves][68]: the warpgroup handover rows are consumed
    const int uw = __shfl_sync(0xffffffffu, warp, 0), i = uw & 3, hf8 = uw >> 2;
    const int row = rank + CL * i, j = row >> 3, gq = row & 7;
    float mN = -INFINITY, oN0 = 0.f, oN1 = 0.f, lN = 0.f;
    float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;  // gate sigmoids of the half-0 warp's row, while the peers' partials arrive
    if (hf8 == 0) {
      const u32 gw = sGate[i * 32 + lane];
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      vs2 = vscale * vscale * (1.f / 64.f);
      asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
    }
    if (hf8 == 1) {
      const float2 qf = e4m3x2_f2(qnew);
      float sN[L];
#pragma unroll
      for (int tk = 0; tk < L; ++tk) {
        const float2 kf = e4m3x2_f2(*(const u16*)(sNew + tk * 64 + 2 * lane));
        float d = qf.x * kf.x + qf.y * kf.y;
#pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o2);
        sN[tk] = d * csc;
        if (tk <= j) mN = fmaxf(mN, sN[tk]);
      }
#pragma unroll
      for (int tk = 0; tk < L; ++tk) {
        const float p = (tk <= j) ? ex2(sN[tk] + 8.f - mN) : 0.f;
        const float2 vf = e4m3x2_f2(*(const u16*)(sNew + 512 + tk * 64 + 2 * lane));
        oN0 += p * vf.x;
        oN1 += p * vf.y;
        lN += p;
      }
    }
    mbar_wait_cluster(smem_u32(sMbar), 0);
    const float* rp = sRecv + i * 36;
    const int lcol = (lane & 16) | ((lane & 3) << 2) | ((lane >> 2) & 3);
    float M = rp[(8 * hf8 + (lane & 7)) * OWN * 36 + 32];
#pragma unroll
    for (int o2 = 4; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
    M = fmaxf(M, mN);
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float wN = ex2(mN - Mu);
    float o0 = oN0 * wN, o1 = oN1 * wN, ls = lN * wN;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float* pc = rp + (8 * hf8 + k) * OWN * 36;
      const float2 mlk = *(const float2*)(pc + 32);
      const float w = ex2(mlk.x - Mu);
      const u32 v = ((const u32*)pc)[lcol];
      o0 += w * bf_lo(v);
      o1 += w * bf_hi(v);
      ls += w * mlk.y;
    }
    if (hf8 == 1) {
      *(float2*)(sFin + i * 68 + 2 * lane) = make_float2(o0, o1);
      if (lane == 0) *(float2*)(sFin + i * 68 + 64) = make_float2(ls, M);
    }
    bar_named(1 + i, 64);
    if (hf8 == 0) {
      const float2 ml1 = *(const float2*)(sFin + i * 68 + 64);
      const float M1 = ml1.y, Mt = fmaxf(M, M1);
      const float Mtu = (Mt == -INFINITY) ? 0.f : Mt;
      const float a0 = ex2(M - Mtu), a1 = ex2(M1 - Mtu);
      const float2 v = *(const float2*)(sFin + i * 68 + 2 * lane);
      o0 = o0 * a0 + v.x * a1;
      o1 = o1 * a0 + v.y * a1;
      ls = ls * a0 + ml1.x * a1;
      // rmsnorm(o * inv) = o * inv * rsqrt(inv^2 mean(o^2) + eps): the square sum does not wait for the division
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      const float sc2 = rsqrt_f32(ss * vs2 + eps * ls * ls);
      *(u32*)(out + ((size_t)(b * L + j) * Hq + kvh * 8 + gq) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
  }
}

// Verify sliding, low batch: two query-token groups per KV head, four real tokens per cluster.
// Tensor cores still use m64, but only 32 rows run softmax and enter the merge. Every cached/new key is attended.
template <int CL, int NSTG, bool P1>
__global__ void __launch_bounds__(256, 1) __cluster_dims__(CL, 1, 1) attn_ver_qs(KARGS) {
  constexpr int L = 8, OWN = 32 / CL;
  static_assert(CL == 16, "the final merge assumes 2 rows per CTA");
  extern __shared__ u8 smem_raw[];
  u8* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  u8* sK = smem;                         // [NSTG][64][128 B] e4m3, 128B swizzle
  u8* sV = sK + NSTG * STAGE_BYTES;
  u8* sQ = sV + NSTG * STAGE_BYTES;      // [64 rows][128 B] e4m3 (bytes 0..63), 128B swizzle
  u8* sVh = sQ + 8192;                   // [2][64 tok][64] f16, 128B swizzle
  u8* sOnes = sVh + 16384;               // ones column of [V | 1]
  float* sCS = (float*)(sOnes + 2048);   // [8][32][2]
  u32* sGate = (u32*)(sCS + L * 64);     // [OWN][32]
  float* sRecv = (float*)(sGate + OWN * 32);  // [CL source CTAs][OWN][68]
  unsigned long long* sMbar = (unsigned long long*)(sRecv + OWN * CL * 68);
  u8* sNew = (u8*)(sMbar + 2);           // [2 kinds][8 tokens][64] e4m3: the block's new key / value rows
  float* sPart = (float*)(sNew + 1024);  // [32][68] warpgroup 1 partials (own buffer: no pre-write barrier)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int wg = tid >> 7, wtid = tid & 127, w4 = warp & 3;
  const int kvh = blockIdx.y >> 1, qbase = (blockIdx.y & 1) * 4;
  const int Hq = 8 * Hkv;
  const int b = blockIdx.x >> 4, rank = (int)cluster_ctarank();
  const float kscale = *k_scale_p, vscale = *v_scale_p;
  if (tid == 0) {
    mbar_init(smem_u32(sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(sMbar), (u32)(OWN * CL * 136));
  }
  cluster_arrive_relaxed();

  // ---- independent loads first: gate rows (cp.async), queries, new rows, positions
  if (warp < OWN) {
    const int row = rank + CL * warp, j = qbase + (row >> 3), gq = row & 7;
    cp_async4(smem_u32(sGate + warp * 32 + lane),
              qkv + (size_t)(b * L + j) * qkv_stride + (Hq + 2 * Hkv) * 64 + (kvh * 8 + gq) * 64 + 2 * lane);
  }
  const int seq = seq_lens[b];
  const int cc = tid & 7, crow = tid >> 3;
  const int qrow = crow ^ ((((tid >> 4) ^ (tid >> 5)) & 1) * 6);
  uint4 qraw[2];
#pragma unroll
  for (int pass = 0; pass < 1; ++pass) {
    const int r = pass * 32 + qrow, j = qbase + (r >> 3), gq = r & 7;
    qraw[pass] = *(const uint4*)(qkv + (size_t)(b * L + j) * qkv_stride + (kvh * 8 + gq) * 64 + cc * 8);
  }
  // new rows: thread < 128 -> (kind = crow & 1, token jj = crow >> 1)
  const int njj = crow & 7, nkind = crow >> 3;
  uint4 nraw = make_uint4(0, 0, 0, 0);
  i64 cloc = 0;
  if (tid < 128) {
    nraw = *(const uint4*)(qkv + (size_t)(b * L + njj) * qkv_stride + (Hq + nkind * Hkv + kvh) * 64 + cc * 8);
    if (rank == CL - 1 && qbase == 0) cloc = cache_loc[b * L + njj];
  }
  const float rpos = rope ? (float)positions[b * L + (tid >> 5)] : 0.f;
  const float rfreq = rope ? inv_freq[tid & 31] : 0.f;
  // ---- this CTA's slice [c0, c1) of the cached rows [st, seq), split evenly; the block's L new rows are not in any
  // slice (2047 + 8 rows would overflow 16 x 128): every owner attends its rows to them in the final merge
  const int st = window ? max(0, seq - window + 1) : 0;
  const int chunk = (((seq - st + CL - 1) >> 4) + 15) & ~15;
  const int c0 = min(st + rank * chunk, seq);
  const int c1 = (rank == CL - 1) ? seq : min(st + (rank + 1) * chunk, seq);
  const int cend = c1;
  const int nstg = (c1 - c0 + 127) >> 7;
  {
    const int ct = tid & 3, ctok = tid >> 2;  // copy mapping: 16-byte chunk ct of tokens ctok, ctok + 64
    const int* pt = page_table + (size_t)b * maxp;
    int prow[NSTG][2];
#pragma unroll
    for (int s = 0; s < NSTG; ++s)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int p = c0 + s * 128 + ctok + 64 * i;
        prow[s][i] = P1 ? ldg_i32_p(pt + p, p < cend)
                        : ((ldg_i32_p(pt + (p >> log2P), p < cend) << log2P) + (p & ((1 << log2P) - 1)));
      }
    const u32 rowb = (u32)Hkv * 64u;
    const u8* kg = k_cache + kvh * 64 + ct * 16;
    const u8* vg = v_cache + kvh * 64 + ct * 16;
#pragma unroll
    for (int s = 0; s < NSTG; ++s)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int p = c0 + s * 128 + ctok + 64 * i;
        const size_t src = (size_t)(u32)prow[s][i] * rowb;
        u8* dk = sK + s * STAGE_BYTES + ctok * 128 + (((4 * i + ct) ^ (ctok & 7)) << 4);
        // cached rows from global memory; the block's new rows are stored from registers below; rows past the
        // slice are zeroed (masked, and V must not hold NaN bytes) without the async copy, so a stage without
        // cached rows is complete before the copies land
        if (p < cend) {
          cp_async16(smem_u32(dk), kg + src, 16);
          cp_async16(smem_u32(dk + NSTG * STAGE_BYTES), vg + src, 16);
        } else if (p >= c1 && s < nstg) {
          *(uint4*)dk = make_uint4(0, 0, 0, 0);
          *(uint4*)(dk + NSTG * STAGE_BYTES) = make_uint4(0, 0, 0, 0);
        }
      }
    cp_commit();
  }
  // RoPE angles and the ones column after the copies are out (sincosf takes its slow path at large angles)
  if (rope) {
    float sn, cs;
    fast_sincosf(rpos * rfreq, &sn, &cs);
    *(float2*)(sCS + (tid & ~31) * 2 + scs_off(tid & 31)) = make_float2(cs, sn);
  }
  if (tid >= 128) {  // ones column of [V | 1] (2 KB shared across kk = 0..3)
    const int ci = tid & 127, r = (ci >> 3) & 7, phys = ci & 7;
    *(uint4*)(sOnes + ci * 16) = ((phys ^ r) == 0) ? make_uint4(0x3C00u, 0u, 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < 1; ++pass) {  // queries: rmsnorm (+rope) -> e4m3
    const int r = pass * 32 + qrow, j = qbase + (r >> 3);
    float x[8];
    unpack8(qraw[pass], x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rs = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= rs;
    if (rope) rope8_cs(x, sCS + j * 64, cc);
    uint2 wv;
    wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
    wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
    const int qr = 16 * (r >> 3) + (r & 7);  // one real 8-head query row group in every warp
    *(uint2*)(sQ + qr * 128 + (((cc >> 1) ^ (qr & 7)) << 4) + (cc & 1) * 8) = wv;
  }
  if (tid >= 128) {  // the other 32 WGMMA rows are dummy queries, filled explicitly with zero by wg 1
    const int wt = tid & 127;
    const int r0 = (wt >> 2) ^ ((((wt >> 2) ^ (wt >> 4)) & 1) * 5), r = 16 * (r0 >> 3) + (r0 & 7) + 8, c = wt & 3;
    *(uint4*)(sQ + r * 128 + ((c ^ (r & 7)) << 4)) = make_uint4(0, 0, 0, 0);
  }
  if (tid < 128) {  // the block's new key / value rows of this kv head
    float x[8];
    unpack8(nraw, x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (nkind == 0) {
      const float r = rsqrt_f32(ss * (1.f / 64.f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) rope8_cs(x, sCS + njj * 64, cc);
    }
    const float inv = rcp_f32(nkind ? vscale : kscale);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= inv;
    uint2 wv;
    wv.x = pack_e4m3(x[0], x[1], x[2], x[3]);
    wv.y = pack_e4m3(x[4], x[5], x[6], x[7]);
    *(uint2*)(sNew + nkind * 512 + njj * 64 + cc * 8) = wv;
    if (rank == CL - 1 && qbase == 0)
      *(uint2*)((nkind ? v_cache : k_cache) + (size_t)cloc * ((size_t)Hkv * 64) + kvh * 64 + cc * 8) = wv;
  }
  // ---- per warpgroup: tokens [64 wg, 64 wg + 64) of each stage, last stage first
  const float csc = qk_scale * kscale * 1.4426950408889634f;
  // V^T of this warpgroup's 64 tokens: [72 rows][64 B] e4m3, K-major B of the FP8 PV (64B swizzle), row 64 = ones;
  // transposed with ldmatrix.trans + byte permutes + stmatrix exactly as in attn_vp (dims 16 w4.. of chunk 4 wg + w4)
  const u32 vh_addr = smem_u32(sVh + wg * 8192);
  const u32 dvt_lo = ((vh_addr & 0x3FFFF) >> 4) | (1u << 16), dvt_hi = 32u | (2u << 30);
  const u32 vrd = lane * 128 + (((4 * wg + w4) ^ (lane & 7)) << 4);
  const int vmi = lane >> 3, vrr = lane & 7, vn = 16 * w4 + 2 * vrr + (((vrr >= 4) ? 1 : 0) ^ (vmi & 1));
  const u32 vwr = vh_addr + vn * 64 + ((((vmi >> 1) ^ (vn >> 1)) & 3) << 4);
  const u32 vsel0 = (g < 4) ? 0x6420u : 0x7531u, vsel1 = vsel0 ^ 0x1111u;
  asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(vh_addr + 4096 + 4 * wtid), "r"(wtid < 16 ? 0x38383838u : 0u) : "memory");
  const unsigned long long dQ = gdesc(smem_u32(sQ));
  const unsigned long long dK = gdesc(smem_u32(sK) + 64 * wg);
  int qlo[2], qhi[2];
#pragma unroll
  for (int hf = 0; hf < 1; ++hf) {
    const int jq = qbase + w4;
    qhi[hf] = min(c1 - 1, seq + jq);
    qlo[hf] = window ? seq + jq - window + 1 : 0;
  }
  float m_run[2] = {-INFINITY, -INFINITY};
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  cp_wait<0>();
  fence_async_smem();
  __syncthreads();
  // the final merge's half-1 warp of row rank + CL * (warp & 3) keeps the row's query dims 2 lane, 2 lane + 1 (sQ is
  // overwritten by the merge buffers)
  u16 qnew = 0;
  if (warp >= 6) {
    const int row = rank + CL * (warp & 1), qr = 16 * (row >> 3) + (row & 7), qc = lane >> 2;
    qnew = *(const u16*)(sQ + qr * 128 + (((qc >> 1) ^ (qr & 7)) << 4) + (qc & 1) * 8 + 2 * (lane & 3));
  }
  for (int it = 0; it < (NSTG == 1 ? 1 : nstg); ++it) {
    const int s = (NSTG == 1) ? 0 : (nstg - 1 - it);
    const int tpos0 = c0 + s * 128 + 64 * wg;
    if (tpos0 >= c1) continue;
    {
      const u32 ra = smem_u32(sV + s * STAGE_BYTES) + vrd;
      u32 d0, d1, d2, d3, e0, e1, e2, e3;
      ldsm_x4_t(ra, d0, d1, d2, d3);
      ldsm_x4_t(ra + 32 * 128, e0, e1, e2, e3);
      stsm_x4(vwr, prmt(d0, d1, vsel0), prmt(d0, d1, vsel1), prmt(d2, d3, vsel0), prmt(d2, d3, vsel1));
      stsm_x4(vwr ^ 32u, prmt(e0, e1, vsel0), prmt(e0, e1, vsel1), prmt(e2, e3, vsel0), prmt(e2, e3, vsel1));
    }
    float sc[32];
    const unsigned long long dKs = dK + (unsigned long long)((s * STAGE_BYTES) >> 4);
    int need_mask = (tpos0 + TILE > c1) || (tpos0 + TILE > seq + 1) || (window && tpos0 < seq + L - window);
    asm volatile("" : "+r"(need_mask));  // decided before the wgmmas (nothing scheduled between them)
    fence_acc<32>(sc);  // pin the accumulators: no compiler waits between the chained wgmmas
    wg_fence();
    wgmma_qk_lh(sc, (u32)dQ, (u32)(dQ >> 32), (u32)dKs, (u32)(dKs >> 32), 0);
    wgmma_qk_lh(sc, (u32)dQ + 2, (u32)(dQ >> 32), (u32)dKs + 2, (u32)(dKs >> 32), 1);
    wg_commit();
    fence_acc<32>(sc);
    wg_wait<0>();
    fence_acc<32>(sc);
    if (need_mask) {
      const int tpos = tpos0 + 2 * t;
      const int rem0 = qhi[0] - tpos, rlo0 = qlo[0] - tpos;
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int c = 8 * j + e;
          if (c < rlo0 || c > rem0) sc[4 * j + e] = -INFINITY;
        }
    }
    u32 pa[2][4] = {};
    {  // one real row group per warp: softmax work is spread over all four SM subpartitions
    float m_new[2];
    bool grow = false;
#pragma unroll
    for (int hf = 0; hf < 1; ++hf) {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fmaxf(sc[4 * j + 2 * hf], sc[4 * j + 2 * hf + 1]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      m_new[hf] = fmaxf(m_run[hf], ceilf(mx * csc * 8.f) * 0.125f);  // multiple of 1/8: exact byte-domain constant
      grow |= m_new[hf] > m_run[hf];
    }
    if (it == 0) {
      m_run[0] = m_new[0];
    } else if (__any_sync(0xffffffffu, grow)) {
#pragma unroll
      for (int hf = 0; hf < 1; ++hf) {
        const float mu = (m_new[hf] == -INFINITY) ? 0.f : m_new[hf];
        const float corr = ex2(m_run[hf] - mu);
        m_run[hf] = m_new[hf];
#pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
          o[4 * nt + 2 * hf] *= corr;
          o[4 * nt + 2 * hf + 1] *= corr;
        }
      }
    }
#pragma unroll
    for (int hf = 0; hf < 1; ++hf) {
      const float bias = 8.f - ((m_run[hf] == -INFINITY) ? 0.f : m_run[hf]);
      const float bK = fmaf(8.f, bias, 56.f + 12582912.f), csc8 = 8.f * csc;  // byte-domain e4m3 P (see attn_vp)
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) sc[4 * j + 2 * hf + e] = fmaxf(fmaf(sc[4 * j + 2 * hf + e], csc8, bK), 12582912.f);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j0 = 4 * h;
      pa[h][0] = pack_lo4(sc[4 * j0], sc[4 * j0 + 1], sc[4 * j0 + 4], sc[4 * j0 + 5]);
      pa[h][1] = 0u;
      pa[h][2] = pack_lo4(sc[4 * j0 + 8], sc[4 * j0 + 9], sc[4 * j0 + 12], sc[4 * j0 + 13]);
      pa[h][3] = 0u;
    }
    }
    fence_async_smem();
    fence_frag8(pa);
    fence_acc<36>(o);
    wg_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h) wgmma_pv72_e4m3(o, pa[h][0], pa[h][1], pa[h][2], pa[h][3], dvt_lo + 2 * h, dvt_hi);
    wg_commit();
    fence_acc<36>(o);
    wg_wait<0>();
    fence_acc<36>(o);
    if (NSTG > 1 && it + 1 < nstg) bar_named(1 + wg, 128);  // sVh is rewritten by the next stage
  }
  {
    const int row = 8 * w4 + g;
    float4* sm_wt = (float4*)sPart + wtid;
    float2* sml_r = (float2*)((float4*)sPart + 512) + row;
    u32 dst = 0, mb = 0;
    if (wg == 1) {
#pragma unroll
      for (int g4 = 0; g4 < 4; ++g4) {
        const int nt0 = 2 * g4, nt1 = 2 * g4 + 1;
        sm_wt[128 * g4] = make_float4(o[4 * nt0], o[4 * nt0 + 1], o[4 * nt1], o[4 * nt1 + 1]);
      }
      if (t == 0) *sml_r = make_float2(m_run[0], o[32]);
    } else {
      const int owner = row & (CL - 1), li = row >> 4;
      dst = mapa_shared(smem_u32(sRecv + (rank * OWN + li) * 36), owner);
      mb = mapa_shared(smem_u32(sMbar), owner);
      asm volatile("" : "+r"(dst), "+r"(mb));
    }
    __syncthreads();
    cluster_wait();  // every peer is running with its mbarrier initialized
    if (wg == 0) {
      float4 s4[4];
#pragma unroll
      for (int g4 = 0; g4 < 4; ++g4) s4[g4] = sm_wt[128 * g4];
      const float2 ml1 = *sml_r;
      const float M = fmaxf(m_run[0], ml1.x);
      const float Mu = (M == -INFINITY) ? 0.f : M;
      const float a0 = ex2(m_run[0] - Mu), a1 = ex2(ml1.x - Mu);
#pragma unroll
      for (int g2 = 0; g2 < 2; ++g2) {
        const int b0 = 16 * g2;
        const float4 va = s4[2 * g2], vb = s4[2 * g2 + 1];
        st_async4_u32(dst + 64 * g2 + 16 * t,
                      pack_bf16(o[b0] * a0 + va.x * a1, o[b0 + 1] * a0 + va.y * a1),
                      pack_bf16(o[b0 + 4] * a0 + va.z * a1, o[b0 + 5] * a0 + va.w * a1),
                      pack_bf16(o[b0 + 8] * a0 + vb.x * a1, o[b0 + 9] * a0 + vb.y * a1),
                      pack_bf16(o[b0 + 12] * a0 + vb.z * a1, o[b0 + 13] * a0 + vb.w * a1), mb);
      }
      if (t == 0) st_async2(dst + 128, M, o[32] * a0 + ml1.y * a1, mb);
    }
  }
  // ---- four warps per output row: each folds four peers; the last warp also handles the new tokens
  {
    float* sFin = sPart;  // [2 rows][4 groups][68]
    const int uw = __shfl_sync(0xffffffffu, warp, 0), i = uw & 1, grp = uw >> 1;
    const int row = rank + CL * i, j = qbase + (row >> 3), gq = row & 7;
    float mN = -INFINITY, oN0 = 0.f, oN1 = 0.f, lN = 0.f;
    float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
    if (grp == 0) {
      const u32 gw = sGate[i * 32 + lane];
      sg0 = vscale * sigm(bf_lo(gw));
      sg1 = vscale * sigm(bf_hi(gw));
      vs2 = vscale * vscale * (1.f / 64.f);
      asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
    }
    if (grp == 3) {
      const float2 qf = e4m3x2_f2(qnew);
      float sN[L];
#pragma unroll
      for (int tk = 0; tk < L; ++tk) {
        const float2 kf = e4m3x2_f2(*(const u16*)(sNew + tk * 64 + 2 * lane));
        float d = qf.x * kf.x + qf.y * kf.y;
#pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o2);
        sN[tk] = d * csc;
        if (tk <= j) mN = fmaxf(mN, sN[tk]);
      }
#pragma unroll
      for (int tk = 0; tk < L; ++tk) {
        const float p = (tk <= j) ? ex2(sN[tk] + 8.f - mN) : 0.f;
        const float2 vf = e4m3x2_f2(*(const u16*)(sNew + 512 + tk * 64 + 2 * lane));
        oN0 += p * vf.x;
        oN1 += p * vf.y;
        lN += p;
      }
    }
    mbar_wait_cluster(smem_u32(sMbar), 0);
    const float* rp = sRecv + i * 36;
    const int lcol = (lane & 16) | ((lane & 3) << 2) | ((lane >> 2) & 3);
    float M = rp[(4 * grp + (lane & 3)) * OWN * 36 + 32];
    u32 rv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) rv[k] = ((const u32*)(rp + (4 * grp + k) * OWN * 36))[lcol];
#pragma unroll
    for (int sh = 2; sh; sh >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, sh));
    M = fmaxf(M, mN);
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float wN = ex2(mN - Mu);
    float o0 = oN0 * wN, o1 = oN1 * wN, ls = lN * wN;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float* pc = rp + (4 * grp + k) * OWN * 36;
      const float2 mlk = *(const float2*)(pc + 32);
      const float w = ex2(mlk.x - Mu);
      o0 += w * bf_lo(rv[k]);
      o1 += w * bf_hi(rv[k]);
      ls += w * mlk.y;
    }
    if (grp > 0) {
      float* fin = sFin + (i * 4 + grp) * 68;
      *(float2*)(fin + 2 * lane) = make_float2(o0, o1);
      if (lane == 0) *(float2*)(fin + 64) = make_float2(ls, M);
    }
    bar_named(1 + i, 128);
    if (grp == 0) {
      const float* rowFin = sFin + i * 4 * 68;
      float2 mlc[3];
      float Mt = M;
#pragma unroll
      for (int c = 1; c < 4; ++c) {
        mlc[c - 1] = *(const float2*)(rowFin + c * 68 + 64);
        Mt = fmaxf(Mt, mlc[c - 1].y);
      }
      const float Mtu = (Mt == -INFINITY) ? 0.f : Mt;
      const float w0 = ex2(M - Mtu);
      o0 *= w0; o1 *= w0; ls *= w0;
#pragma unroll
      for (int c = 1; c < 4; ++c) {
        const float w = ex2(mlc[c - 1].y - Mtu);
        const float2 v = *(const float2*)(rowFin + c * 68 + 2 * lane);
        o0 += w * v.x;
        o1 += w * v.y;
        ls += w * mlc[c - 1].x;
      }
      float ss = o0 * o0 + o1 * o1;
#pragma unroll
      for (int sh = 16; sh; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
      // Cancel the positive softmax denominator inside RMS normalization, retaining eps * L^2.
      const float sc2 = rsqrt_f32(ss * vs2 + eps * ls * ls);
      *(u32*)(out + ((size_t)(b * L + j) * Hq + kvh * 8 + gq) * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
    }
  }
}

// slots [fs, fs + ns) of request b, from the inputs alone (the attention grids cut their slices the same way)
__device__ __forceinline__ void slice_range(const int* __restrict__ seq_lens, int B, int L, int window, int G, int b,
                                            int& fs, int& ns) {
  const int lane = threadIdx.x & 31;
  const int kseg = (B > 1) ? (L == 8 ? 9 : 3) : 0;
  int tot = 0, before = 0, nb = 0;
  if (B <= 32) {
    const int s = ldg_i32_p(seq_lens + lane, lane < B);
    const int nr = (lane < B) ? ((s + L + TILE - 1) >> 6) : 0;
    const int n = nr + ((lane + 1 < B && (u32)s * (u32)B >= (u32)(G << 10)) ? kseg : 0);
    nb = __shfl_sync(0xffffffffu, nr, b);
    int x = n, y = lane < b ? n : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      x += __shfl_xor_sync(0xffffffffu, x, o);
      y += __shfl_xor_sync(0xffffffffu, y, o);
    }
    tot = x;
    before = y;
  } else {
#pragma unroll 1
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int bb = b0 + lane;
      const int s = ldg_i32_p(seq_lens + bb, bb < B);
      const int n = (bb < B) ? (((s + L + TILE - 1) >> 6) + ((bb + 1 < B && (u32)s * (u32)B >= (u32)(G << 10)) ? kseg : 0)) : 0;
      int x = n, y = bb < b ? n : 0;
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, o);
        y += __shfl_xor_sync(0xffffffffu, y, o);
      }
      tot += x;
      before += y;
    }
    nb = (seq_lens[b] + L + TILE - 1) >> 6;
  }
  const u32 quo = fast_udiv((u32)tot, (u32)G), rem = (u32)tot - quo * (u32)G, split = rem * (quo + 1u), q1 = max(quo, 1u);
  const bool bf_lt = (u32)before < split;
  const int f = (int)((bf_lt ? 0u : rem) + fast_udiv(bf_lt ? (u32)before : (u32)before - split, bf_lt ? quo + 1u : q1));
  const u32 last_t = (u32)(before + nb - 1);
  const bool lt_lt = last_t < split;
  const int l2 = (int)((lt_lt ? 0u : rem) + fast_udiv(lt_lt ? last_t : last_t - split, lt_lt ? quo + 1u : q1));
  fs = f + b;
  ns = l2 - f + 1;

}

__device__ __forceinline__ u32 ld_global_u32(const void* p) { u32 v; asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int po_col_off(int L, int q4) {
  return (L == 8) ? (((q4 & 8) << 1) | ((q4 & 3) << 2) | ((q4 >> 1) & 2)) : (q4 * 2);
}
__device__ __forceinline__ uint2 ld_global_u2_p(const u32* p, int ok) {
  uint2 v;
  asm volatile("{\n.reg .pred q;\nmov.b64 {%0, %1}, 0;\nsetp.ne.b32 q, %3, 0;\n@q ld.global.nc.v2.u32 {%0, %1}, [%2];\n}\n"
               : "=r"(v.x), "=r"(v.y) : "l"(p), "r"(ok));
  return v;
}
__device__ __forceinline__ float4 unpack_bf16x4(uint2 w) {
  return make_float4(bf_lo(w.x), bf_hi(w.x), bf_lo(w.y), bf_hi(w.y));
}
__device__ __forceinline__ float4 unpack_bf16x4_after(uint2 w, float dep) {
  asm volatile("" : "+r"(w.x), "+r"(w.y) : "f"(dep));
  return make_float4(bf_lo(w.x), bf_hi(w.x), bf_lo(w.y), bf_hi(w.y));
}
__device__ __forceinline__ float2 ld_global_f2_p(const float* p, int ok) {
  float2 v;
  asm volatile("{\n.reg .pred q;\nmov.f32 %0, 0fFF800000;\nmov.f32 %1, 0f00000000;\nsetp.ne.b32 q, %3, 0;\n@q ld.global.nc.v2.f32 {%0, %1}, [%2];\n}\n"
               : "=f"(v.x), "=f"(v.y) : "l"(p), "r"(ok));
  return v;
}
__device__ __forceinline__ float4 ld_global_f4_p(const float* p, int ok) {
  float4 v;
  asm volatile("{\n.reg .pred q;\nmov.b64 {%0, %1}, 0;\nmov.b64 {%2, %3}, 0;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];\n}\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "r"(ok));
  return v;
}


__device__ __forceinline__ void st_shared_f2(u32 a, float x, float y) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(a), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ float2 ld_shared_f2(u32 a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
  return v;
}

template <int PER>
__global__ void __launch_bounds__(128) __cluster_dims__(8, 1, 1) attn_combine_cl(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L_arg, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  constexpr int NG = 8, ncl = 8, L = 1;
  __shared__ float sacc[NG][64];
  __shared__ float2 sml[NG];
  __shared__ __align__(16) float sRecv[8][68];
  __shared__ unsigned long long sMbar;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), grp = tid >> 4, q4 = tid & 15;
  const int rank = (int)cluster_ctarank();
  const int row = (int)(blockIdx.x >> 3);
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), j = (L == 8) ? (tok & 7) : 0;
  if (rank == 0 && tid == 0) {
    mbar_init(smem_u32(&sMbar), 1);
    fence_mbar_init();
    mbar_expect_tx(smem_u32(&sMbar), (u32)(ncl * 264));
  }
  cluster_arrive_relaxed();
  const int ns = min(G, ((int)ld_global_u32(seq_lens) + L + TILE - 1) >> 6);
  u32 gw = 0;
  float vscale = 0.f;
  if (rank == 0 && warp == 0) {
    gw = ld_global_u32(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + 2 * lane);
    vscale = *v_scale_p;
  }
  float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
  if (rank == 0 && warp == 0) {
    sg0 = vscale * sigm(bf_lo(gw));
    sg1 = vscale * sigm(bf_hi(gw));
    vs2 = vscale * vscale * (1.f / 64.f);
  }
  asm volatile("{\n.reg .pred p;\nsetp.ge.s32 p, %3, 0;\n@p griddepcontrol.wait;\n}\n" : "+f"(sg0), "+f"(sg1), "+f"(vs2) : "r"(ns) : "memory");
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  float2 ml[PER];
  uint2 rv[PER];
  const int s_base = rank + ncl * grp;
  const size_t b0 = (size_t)(s_base * npairs + hp) * ROWS + prow;
  const size_t bstr = (size_t)(ncl * NG * npairs) * ROWS;
#pragma unroll
  for (int u = 0; u < PER; ++u) {
    const int ok = (s_base + u * ncl * NG) < ns;
    const size_t base = b0 + u * bstr;
    ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
    rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
  }
  float m = ml[0].x;
#pragma unroll
  for (int u = 1; u < PER; ++u) m = fmaxf(m, ml[u].x);
  const float mu = (m == -INFINITY) ? 0.f : m;
  float l = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int u = 0; u < PER; ++u) {
    const float c = ex2(ml[u].x - mu);
    l += ml[u].y * c;
    const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
  }
  *(float4*)&sacc[grp][q4 * 4] = acc;
  if (q4 == 0) sml[grp] = make_float2(m, l);
  u32 dst = 0, mb = 0;
  if (warp == 0) {
    dst = mapa_shared(smem_u32(&sRecv[rank][0]), 0);
    mb = mapa_shared(smem_u32(&sMbar), 0);
    asm volatile("" : "+r"(dst), "+r"(mb));
  }
  __syncthreads();
  cluster_wait();
  if (warp == 0) {
    const float2 mlg = sml[lane & 7];
    const float2 x0 = *(const float2*)&sacc[0][2 * lane], x1 = *(const float2*)&sacc[1][2 * lane];
    const float2 x2 = *(const float2*)&sacc[2][2 * lane], x3 = *(const float2*)&sacc[3][2 * lane];
    float M = mlg.x;
#pragma unroll
    for (int sh = 4; sh; sh >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, sh));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float wg = ex2(mlg.x - Mu);
    float lt = (lane < 8) ? (wg * mlg.y) : 0.f;
#pragma unroll
    for (int sh = 4; sh; sh >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, sh);
    const float2 x4 = *(const float2*)&sacc[4][2 * lane], x5 = *(const float2*)&sacc[5][2 * lane];
    const float2 x6 = *(const float2*)&sacc[6][2 * lane], x7 = *(const float2*)&sacc[7][2 * lane];
    const float w0 = __shfl_sync(0xffffffffu, wg, 0), w1 = __shfl_sync(0xffffffffu, wg, 1);
    const float w2 = __shfl_sync(0xffffffffu, wg, 2), w3 = __shfl_sync(0xffffffffu, wg, 3);
    const float w4 = __shfl_sync(0xffffffffu, wg, 4), w5 = __shfl_sync(0xffffffffu, wg, 5);
    const float w6 = __shfl_sync(0xffffffffu, wg, 6), w7 = __shfl_sync(0xffffffffu, wg, 7);
    float o0 = (w0 * x0.x + w2 * x2.x) + (w4 * x4.x + w6 * x6.x);
    float o1 = (w0 * x0.y + w2 * x2.y) + (w4 * x4.y + w6 * x6.y);
    float p0 = (w1 * x1.x + w3 * x3.x) + (w5 * x5.x + w7 * x7.x);
    float p1 = (w1 * x1.y + w3 * x3.y) + (w5 * x5.y + w7 * x7.y);
    o0 += p0;
    o1 += p1;
    st_async2(dst + 8 * lane, o0, o1, mb);
    if (lane == 0) st_async2(dst + 256, M, lt, mb);
  }
  if (rank == 0 && warp == 0) {
    mbar_wait_cluster(smem_u32(&sMbar), 0);
    float mA = -INFINITY, lA = 0.f;
    if (lane < ncl) {
      const float2 mlc = *(const float2*)&sRecv[lane][64];
      mA = mlc.x;
      lA = mlc.y;
    }
    const float2 x0 = *(const float2*)&sRecv[0][2 * lane], x1 = *(const float2*)&sRecv[1][2 * lane];
    const float2 x2 = *(const float2*)&sRecv[2][2 * lane], x3 = *(const float2*)&sRecv[3][2 * lane];
    float M = mA;
#pragma unroll
    for (int sh = 4; sh; sh >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, sh));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float wA = lane < ncl ? ex2(mA - Mu) : 0.f;
    float lt = wA * lA;
#pragma unroll
    for (int sh = 4; sh; sh >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, sh);
    const float2 x4 = *(const float2*)&sRecv[4][2 * lane], x5 = *(const float2*)&sRecv[5][2 * lane];
    const float2 x6 = *(const float2*)&sRecv[6][2 * lane], x7 = *(const float2*)&sRecv[7][2 * lane];
    const float w0 = __shfl_sync(0xffffffffu, wA, 0), w1 = __shfl_sync(0xffffffffu, wA, 1);
    const float w2 = __shfl_sync(0xffffffffu, wA, 2), w3 = __shfl_sync(0xffffffffu, wA, 3);
    const float w4 = __shfl_sync(0xffffffffu, wA, 4), w5 = __shfl_sync(0xffffffffu, wA, 5);
    const float w6 = __shfl_sync(0xffffffffu, wA, 6), w7 = __shfl_sync(0xffffffffu, wA, 7);
    float o0 = w0 * x0.x + w2 * x2.x + w4 * x4.x + w6 * x6.x;
    float o1 = w0 * x0.y + w2 * x2.y + w4 * x4.y + w6 * x6.y;
    float p0 = w1 * x1.x + w3 * x3.x + w5 * x5.x + w7 * x7.x;
    float p1 = w1 * x1.y + w3 * x3.y + w5 * x5.y + w7 * x7.y;
    o0 += p0;
    o1 += p1;
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float sc2 = rsqrt_f32(ss * vs2 + eps * lt * lt);
    *(u32*)(out + (size_t)row * 64 + 2 * lane) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
  }
}

// subset of the row's partials online (NLD loads in flight), then the groups are merged; rmsnorm, sigmoid gate
template <int NLD, bool IL> __global__ void __launch_bounds__(512) attn_combine2n(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L_arg, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  __shared__ float sacc[32][64];
  __shared__ float2 sml[32];
  const int L = IL ? 8 : L_arg;
  const int row = blockIdx.x;
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), b = (L == 8) ? (tok >> 3) : tok, j = (L == 8) ? (tok & 7) : 0;
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  const int tid = threadIdx.x, grp = tid >> 4, q4 = tid & 15, ngrp = 32;  // launched with 512 threads
  const int half_c = (tid & 31) >> 4, col_c = (L == 8) ? (((q4 & ~3) << 2) + (half_c << 3) + ((q4 & 3) << 1)) : (2 * (tid & 31));
  int fs, ns;
  if constexpr (IL) {  // one request, full layer: CTA c holds tiles c, c + G, ...
    fs = 0;
    ns = min(G, ((int)ld_global_u32(seq_lens) + L + TILE - 1) >> 6);
  }
  u32 gw = 0;
  float vscale = 0.f;
  if (tid < 32) {
    gw = ld_global_u32(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + col_c);
    vscale = *v_scale_p;
  }
  if constexpr (!IL) {
    slice_range(seq_lens, B, L, window, G, b, fs, ns);
    fs = __shfl_sync(0xffffffffu, fs, 0);
    ns = __shfl_sync(0xffffffffu, ns, 0);
  }
  float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;  // gate sigmoids, before the wait
  if (tid < 32) {
    sg0 = vscale * sigm(bf_lo(gw));
    sg1 = vscale * sigm(bf_hi(gw));
    vs2 = vscale * vscale * (1.f / 64.f);
  }
  asm volatile("{\n.reg .pred p;\nsetp.ge.s32 p, %3, 0;\n@p griddepcontrol.wait;\n}\n" : "+f"(sg0), "+f"(sg1), "+f"(vs2) : "r"(fs ^ ns) : "memory");
  float m = -INFINITY, l = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ns <= NLD * ngrp) {
    float2 ml[NLD];
    uint2 rv[NLD];
    const size_t b0 = (size_t)((fs + grp) * npairs + hp) * ROWS + prow;
    const size_t bstr = (size_t)(ngrp * npairs) * ROWS;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const size_t base = b0 + u * bstr;
      const int ok = (grp + u * ngrp) < ns;
      ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
      rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
    }
    m = ml[0].x;
#pragma unroll
    for (int u = 1; u < NLD; ++u) m = fmaxf(m, ml[u].x);
    const float mu = (m == -INFINITY) ? 0.f : m;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const float c = ex2(ml[u].x - mu);
      l += ml[u].y * c;
      const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
    }
  } else {
    for (int s0 = 0; s0 < ns; s0 += NLD * ngrp) {
      float2 ml[NLD];
      uint2 rv[NLD];
      const size_t b0 = (size_t)((fs + s0 + grp) * npairs + hp) * ROWS + prow;
      const size_t bstr = (size_t)(ngrp * npairs) * ROWS;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const int ok = (s0 + grp + u * ngrp) < ns;
        const size_t base = b0 + u * bstr;
        ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
        rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
      }
      float mn = ml[0].x;
#pragma unroll
      for (int u = 1; u < NLD; ++u) mn = fmaxf(mn, ml[u].x);
      if (s0 > 0) {
        mn = fmaxf(m, mn);
        const float mu = (mn == -INFINITY) ? 0.f : mn;
        const float a = ex2(m - mu);
        l *= a;
        acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
      }
      const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const float c = ex2(ml[u].x - mu);
        l += ml[u].y * c;
        const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
      }
      m = mn;
    }
  }
  if (L == 8) {
    *(float2*)&sacc[grp][2 * q4] = make_float2(acc.x, acc.y);
    *(float2*)&sacc[grp][32 + 2 * q4] = make_float2(acc.z, acc.w);
  } else {
    *(float4*)&sacc[grp][q4 * 4] = acc;
  }
  if (q4 == 0) sml[grp] = make_float2(m, l);
  __syncthreads();
  if (tid < 32) {  // lane g merges group g's (m, l); the 32 group vectors are summed with the lanes' weights
    const int lane = tid, scol = 2 * lane;
    const float2 ml0 = sml[lane];
    const float2 x0 = *(const float2*)&sacc[0][scol], x1 = *(const float2*)&sacc[1][scol];
    const float2 x2 = *(const float2*)&sacc[2][scol], x3 = *(const float2*)&sacc[3][scol];
    float M = ml0.x;
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w = ex2(ml0.x - Mu);
    float lt = w * ml0.y;
#pragma unroll
    for (int o = 16; o; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
    const float w0 = __shfl_sync(0xffffffffu, w, 0), w1 = __shfl_sync(0xffffffffu, w, 1);
    const float w2 = __shfl_sync(0xffffffffu, w, 2), w3 = __shfl_sync(0xffffffffu, w, 3);
    float2 oa[4] = {make_float2(w0 * x0.x, w0 * x0.y), make_float2(w1 * x1.x, w1 * x1.y),
                    make_float2(w2 * x2.x, w2 * x2.y), make_float2(w3 * x3.x, w3 * x3.y)};
#pragma unroll
    for (int g2 = 4; g2 < 32; ++g2) {  // four independent sums: no 32-long dependent chain
      const float wg = __shfl_sync(0xffffffffu, w, g2);
      const float2 x = *(const float2*)&sacc[g2][scol];
      oa[g2 & 3].x += wg * x.x;
      oa[g2 & 3].y += wg * x.y;
    }
    const float o0 = (oa[0].x + oa[1].x) + (oa[2].x + oa[3].x), o1 = (oa[0].y + oa[1].y) + (oa[2].y + oa[3].y);
    // rmsnorm(o * inv) = o * inv * rsqrt(inv^2 mean(o^2) + eps): the square sum does not wait for the division
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float sc2 = rsqrt_f32(ss * vs2 + eps * lt * lt);
    *(u32*)(out + (size_t)row * 64 + col_c) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
  }
}


// 4 output rows per 128-thread CTA (1 warp per row, 2 half-warps of 16 lanes per warp): zero shared memory!
template <int NLD, int L> __global__ void __launch_bounds__(128) attn_combine_w(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L_arg, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int half = lane >> 4, q4 = lane & 15, col = (L == 8) ? (((q4 & ~3) << 2) + (half << 3) + ((q4 & 3) << 1)) : (4 * q4 + 2 * half);
  const int row = 4 * (int)blockIdx.x + warp;
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), b = (L == 8) ? (tok >> 3) : tok, j = (L == 8) ? (tok & 7) : 0;
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  u32 gw = ld_global_u32(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + col);
  const float vscale = *v_scale_p;
  int fs, ns;
  slice_range(seq_lens, B, L, window, G, b, fs, ns);
  fs = __shfl_sync(0xffffffffu, fs, 0);
  ns = __shfl_sync(0xffffffffu, ns, 0);
  float sg0 = vscale * sigm(bf_lo(gw)), sg1 = vscale * sigm(bf_hi(gw)), vs2 = vscale * vscale * (1.f / 64.f);
  asm volatile("{\n.reg .pred p;\nsetp.ge.s32 p, %3, 0;\n@p griddepcontrol.wait;\n}\n" : "+f"(sg0), "+f"(sg1), "+f"(vs2) : "r"(fs ^ ns) : "memory");
  float m = -INFINITY, ls = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ns <= 2 * NLD) {
    float2 ml[NLD];
    uint2 rv[NLD];
    const size_t b0 = (size_t)((fs + half) * npairs + hp) * ROWS + prow;
    const size_t bstr = (size_t)(2 * npairs) * ROWS;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const int ok = (half + 2 * u) < ns;
      const size_t base = b0 + u * bstr;
      ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
      rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
    }
    float mn = ml[0].x;
#pragma unroll
    for (int u = 1; u < NLD; ++u) mn = fmaxf(mn, ml[u].x);
    mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
    const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const float c = ex2(ml[u].x - mu);
      ls += ml[u].y * c;
      const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
    }
  } else {
    constexpr int MLD = NLD > 3 ? 3 : NLD;
    for (int s0 = 0; s0 < ns; s0 += 2 * MLD) {
      float2 ml[MLD];
      uint2 rv[MLD];
      const size_t b0 = (size_t)((fs + s0 + half) * npairs + hp) * ROWS + prow;
      const size_t bstr = (size_t)(2 * npairs) * ROWS;
#pragma unroll
      for (int u = 0; u < MLD; ++u) {
        const int ok = (s0 + half + 2 * u) < ns;
        const size_t base = b0 + u * bstr;
        ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
        rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
      }
      float mn = ml[0].x;
#pragma unroll
      for (int u = 1; u < MLD; ++u) mn = fmaxf(mn, ml[u].x);
      mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
      if (s0 > 0) {
        mn = fmaxf(m, mn);
        const float mu = (mn == -INFINITY) ? 0.f : mn;
        const float a = ex2(m - mu);
        ls *= a;
        acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
      }
      const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
      for (int u = 0; u < MLD; ++u) {
        const float c = ex2(ml[u].x - mu);
        ls += ml[u].y * c;
        const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
      }
      m = mn;
    }
  }
  const float lsum = ls + __shfl_xor_sync(0xffffffffu, ls, 16);
  const float sx = __shfl_xor_sync(0xffffffffu, half ? acc.x : acc.z, 16);
  const float sy = __shfl_xor_sync(0xffffffffu, half ? acc.y : acc.w, 16);
  const float o0 = (half ? acc.z : acc.x) + sx;
  const float o1 = (half ? acc.w : acc.y) + sy;
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float sc2 = rsqrt_f32(ss * vs2 + eps * lsum * lsum);
  *(u32*)(out + (size_t)row * 64 + col) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
}


// 2 output rows per 256-thread CTA (4 warps = 8 half-warps of 16 lanes per row): 1 wave (128 CTAs) on decode 16 full!
template <int NLD, int L> __global__ void __launch_bounds__(256) attn_combine_2r4w(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L_arg, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  __shared__ float sacc[2][3][64];
  __shared__ float2 sml[2][3];
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int ri = warp >> 2, wi = warp & 3, half = lane >> 4, sg = 2 * wi + half, q4 = lane & 15, col = (L == 8) ? (((q4 & ~3) << 2) + (half << 3) + ((q4 & 3) << 1)) : (4 * q4 + 2 * half);
  const int row = 2 * (int)blockIdx.x + ri;
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), b = (L == 8) ? (tok >> 3) : tok, j = (L == 8) ? (tok & 7) : 0;
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  u32 gw = 0;
  float vscale = 0.f;
  if (wi == 0) {
    gw = ld_global_u32(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + col);
    vscale = *v_scale_p;
  }
  int fs, ns;
  slice_range(seq_lens, B, L, window, G, b, fs, ns);
  fs = __shfl_sync(0xffffffffu, fs, 0);
  ns = __shfl_sync(0xffffffffu, ns, 0);
  float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
  if (wi == 0) {
    sg0 = vscale * sigm(bf_lo(gw));
    sg1 = vscale * sigm(bf_hi(gw));
    vs2 = vscale * vscale * (1.f / 64.f);
    asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
  }
  asm volatile("{\n.reg .pred p;\nsetp.ge.s32 p, %0, 0;\n@p griddepcontrol.wait;\n}\n" :: "r"(fs ^ ns) : "memory");
  float m = -INFINITY, ls = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ns <= 8 * NLD) {
    float2 ml[NLD];
    uint2 rv[NLD];
    const size_t b0 = (size_t)((fs + sg) * npairs + hp) * ROWS + prow;
    const size_t bstr = (size_t)(8 * npairs) * ROWS;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const int ok = (sg + 8 * u) < ns;
      const size_t base = b0 + u * bstr;
      ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
      rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
    }
    m = ml[0].x;
#pragma unroll
    for (int u = 1; u < NLD; ++u) m = fmaxf(m, ml[u].x);
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
    const float mu = (m == -INFINITY) ? 0.f : m;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const float c = ex2(ml[u].x - mu);
      ls += ml[u].y * c;
      const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
    }
  } else {
    for (int s0 = 0; s0 < ns; s0 += 8 * NLD) {
      float2 ml[NLD];
      uint2 rv[NLD];
      const size_t b0 = (size_t)((fs + s0 + sg) * npairs + hp) * ROWS + prow;
      const size_t bstr = (size_t)(8 * npairs) * ROWS;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const int ok = (s0 + sg + 8 * u) < ns;
        const size_t base = b0 + u * bstr;
        ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
        rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
      }
      float mn = ml[0].x;
#pragma unroll
      for (int u = 1; u < NLD; ++u) mn = fmaxf(mn, ml[u].x);
      mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
      if (s0 > 0) {
        mn = fmaxf(m, mn);
        const float mu = (mn == -INFINITY) ? 0.f : mn;
        const float a = ex2(m - mu);
        ls *= a;
        acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
      }
      const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const float c = ex2(ml[u].x - mu);
        ls += ml[u].y * c;
        const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
      }
      m = mn;
    }
  }
  ls += __shfl_xor_sync(0xffffffffu, ls, 16);
  const float sx = __shfl_xor_sync(0xffffffffu, half ? acc.x : acc.z, 16);
  const float sy = __shfl_xor_sync(0xffffffffu, half ? acc.y : acc.w, 16);
  float o0 = (half ? acc.z : acc.x) + sx;
  float o1 = (half ? acc.w : acc.y) + sy;
  u32 sa = 0, sm = 0;
  u32* out_p = nullptr;
  if (wi > 0) {
    st_shared_f2(smem_u32(&sacc[ri][wi - 1][2 * lane]), o0, o1);
    if (lane == 0) st_shared_f2(smem_u32(&sml[ri][wi - 1]), m, ls);
  } else {
    sa = smem_u32(&sacc[ri][0][2 * lane]);
    sm = smem_u32(&sml[ri][0]);
    out_p = (u32*)(out + (size_t)row * 64 + col);
    asm volatile("" : "+r"(sa), "+r"(sm), "+l"(out_p));
  }
  bar_named(1 + ri, 128);
  if (wi == 0) {
    const float2 ml1 = ld_shared_f2(sm), ml2 = ld_shared_f2(sm + 8), ml3 = ld_shared_f2(sm + 16);
    const float2 v1 = ld_shared_f2(sa), v2 = ld_shared_f2(sa + 256), v3 = ld_shared_f2(sa + 512);
    const float M = fmaxf(fmaxf(m, ml1.x), fmaxf(ml2.x, ml3.x));
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w0 = ex2(m - Mu), w1 = ex2(ml1.x - Mu), w2 = ex2(ml2.x - Mu), w3 = ex2(ml3.x - Mu);
    o0 = (o0 * w0 + v1.x * w1) + (v2.x * w2 + v3.x * w3);
    o1 = (o1 * w0 + v1.y * w1) + (v2.y * w2 + v3.y * w3);
    const float lsum = (ls * w0 + ml1.y * w1) + (ml2.y * w2 + ml3.y * w3);
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float sc2 = rsqrt_f32(ss * vs2 + eps * lsum * lsum);
    *out_p = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
  }
}

// 2 output rows per 128-thread CTA (2 warps = 4 half-warps of 16 lanes per row): 1-warp shared handover + bar_named(64)
template <int NLD, int L> __global__ void __launch_bounds__(128) attn_combine_2w(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L_arg, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  __shared__ float sacc[2][64];
  __shared__ float2 sml[2];
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int ri = warp >> 1, wi = warp & 1, half = lane >> 4, sg = 2 * wi + half, q4 = lane & 15, col = (L == 8) ? (((q4 & ~3) << 2) + (half << 3) + ((q4 & 3) << 1)) : (4 * q4 + 2 * half);
  const int row = 2 * (int)blockIdx.x + ri;
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), b = (L == 8) ? (tok >> 3) : tok, j = (L == 8) ? (tok & 7) : 0;
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  u32 gw = 0;
  float vscale = 0.f;
  if (wi == 0) {
    gw = ld_global_u32(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + col);
    vscale = *v_scale_p;
  }
  int fs, ns;
  slice_range(seq_lens, B, L, window, G, b, fs, ns);
  fs = __shfl_sync(0xffffffffu, fs, 0);
  ns = __shfl_sync(0xffffffffu, ns, 0);
  float sg0 = 0.f, sg1 = 0.f, vs2 = 0.f;
  if (wi == 0) {
    sg0 = vscale * sigm(bf_lo(gw));
    sg1 = vscale * sigm(bf_hi(gw));
    vs2 = vscale * vscale * (1.f / 64.f);
    asm volatile("" : "+f"(sg0), "+f"(sg1), "+f"(vs2));
  }
  asm volatile("{\n.reg .pred p;\nsetp.ge.s32 p, %0, 0;\n@p griddepcontrol.wait;\n}\n" :: "r"(fs ^ ns) : "memory");
  float m = -INFINITY, ls = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ns <= 4 * NLD) {
    float2 ml[NLD];
    uint2 rv[NLD];
    const size_t b0 = (size_t)((fs + sg) * npairs + hp) * ROWS + prow;
    const size_t bstr = (size_t)(4 * npairs) * ROWS;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const int ok = (sg + 4 * u) < ns;
      const size_t base = b0 + u * bstr;
      ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
      rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
    }
    m = ml[0].x;
#pragma unroll
    for (int u = 1; u < NLD; ++u) m = fmaxf(m, ml[u].x);
    if constexpr (NLD <= 4) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
    const float mu = (m == -INFINITY) ? 0.f : m;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const float c = ex2(ml[u].x - mu);
      ls += ml[u].y * c;
      const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
    }
  } else {
    for (int s0 = 0; s0 < ns; s0 += 4 * NLD) {
      float2 ml[NLD];
      uint2 rv[NLD];
      const size_t b0 = (size_t)((fs + s0 + sg) * npairs + hp) * ROWS + prow;
      const size_t bstr = (size_t)(4 * npairs) * ROWS;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const int ok = (s0 + sg + 4 * u) < ns;
        const size_t base = b0 + u * bstr;
        ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
        rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
      }
      float mn = ml[0].x;
#pragma unroll
      for (int u = 1; u < NLD; ++u) mn = fmaxf(mn, ml[u].x);
      mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
      if (s0 > 0) {
        mn = fmaxf(m, mn);
        const float mu = (mn == -INFINITY) ? 0.f : mn;
        const float a = ex2(m - mu);
        ls *= a;
        acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
      }
      const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const float c = ex2(ml[u].x - mu);
        ls += ml[u].y * c;
        const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
      }
      m = mn;
    }
  }
  float o0, o1;
  if constexpr (NLD <= 4) {
    ls += __shfl_xor_sync(0xffffffffu, ls, 16);
    const float sx = __shfl_xor_sync(0xffffffffu, half ? acc.x : acc.z, 16);
    const float sy = __shfl_xor_sync(0xffffffffu, half ? acc.y : acc.w, 16);
    o0 = (half ? acc.z : acc.x) + sx;
    o1 = (half ? acc.w : acc.y) + sy;
  } else {
    const float m_ot = __shfl_xor_sync(0xffffffffu, m, 16);
    const float l_ot = __shfl_xor_sync(0xffffffffu, ls, 16);
    const float Mw = fmaxf(m, m_ot);
    const float Muw = (Mw == -INFINITY) ? 0.f : Mw;
    const float w_me = ex2(m - Muw), w_ot = ex2(m_ot - Muw);
    ls = ls * w_me + l_ot * w_ot;
    m = Mw;
    const float sx = __shfl_xor_sync(0xffffffffu, half ? acc.x : acc.z, 16);
    const float sy = __shfl_xor_sync(0xffffffffu, half ? acc.y : acc.w, 16);
    o0 = (half ? acc.z : acc.x) * w_me + sx * w_ot;
    o1 = (half ? acc.w : acc.y) * w_me + sy * w_ot;
  }
  if (wi == 1) {
    *(float2*)&sacc[ri][2 * lane] = make_float2(o0, o1);
    if (lane == 0) sml[ri] = make_float2(m, ls);
  }
  bar_named(1 + ri, 64);
  if (wi == 0) {
    const float2 x = *(const float2*)&sacc[ri][2 * lane];
    const float2 ml1 = sml[ri];
    const float M = fmaxf(m, ml1.x);
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w0 = ex2(m - Mu), w1 = ex2(ml1.x - Mu);
    const float l = ls * w0 + ml1.y * w1;
    o0 = o0 * w0 + x.x * w1;
    o1 = o1 * w0 + x.y * w1;
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float sc2 = rsqrt_f32(ss * vs2 + eps * l * l);
    *(u32*)(out + (size_t)row * 64 + col) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
  }
}

// one CTA per output row (token, q head): merge partials, rmsnorm, sigmoid gate
template <int NLD> __global__ void __launch_bounds__(128) attn_combine_sn(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const int* __restrict__ seq_lens,
    const u16* __restrict__ qkv, u16* __restrict__ out, const float* __restrict__ v_scale_p, int L, int Hq,
    int Hkv, int qkv_stride, float eps, int B, int G, int window) {
  __shared__ float sacc[3][64];
  __shared__ float2 sml[3];
  const int row = blockIdx.x;
  const int h = row & (Hq - 1), tok = row >> (__ffs(Hq) - 1), b = (L == 8) ? (tok >> 3) : tok, j = (L == 8) ? (tok & 7) : 0;
  const int hp = h >> 4, kh = (h >> 3) & 1, gq = h & 7;
  const int npairs = Hkv >> 1, ROWS = 16 * L;
  const int prow = kh * 8 * L + j * 8 + gq;
  const u32* po_q4 = (const u32*)part_o + po_col_off(L, threadIdx.x & 15);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int sg = tid >> 4, half = lane >> 4, q4 = lane & 15, col = (L == 8) ? (((q4 & ~3) << 2) + (half << 3) + ((q4 & 3) << 1)) : (4 * q4 + 2 * half);
  int fs, ns;
  slice_range(seq_lens, B, L, window, G, b, fs, ns);
  float sg0 = 0.f, sg1 = 0.f;
  if (warp == 0) {
    const u32 gw = *(const u32*)(qkv + (size_t)tok * qkv_stride + (Hq + 2 * Hkv) * 64 + h * 64 + col);
    sg0 = sigm(bf_lo(gw));
    sg1 = sigm(bf_hi(gw));
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // launched dependent on the attention grid
  float m = -INFINITY, ls = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ns <= 8 * NLD) {
    float2 ml[NLD];
    uint2 rv[NLD];
    const size_t b0 = (size_t)((fs + sg) * npairs + hp) * ROWS + prow;
    const size_t bstr = (size_t)(8 * npairs) * ROWS;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const int ok = (sg + 8 * u) < ns;
      const size_t base = b0 + u * bstr;
      ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
      rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
    }
    m = ml[0].x;
#pragma unroll
    for (int u = 1; u < NLD; ++u) m = fmaxf(m, ml[u].x);
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
    const float mu = (m == -INFINITY) ? 0.f : m;
#pragma unroll
    for (int u = 0; u < NLD; ++u) {
      const float c = ex2(ml[u].x - mu);
      ls += ml[u].y * c;
      const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
    }
  } else {
    for (int s0 = 0; s0 < ns; s0 += 8 * NLD) {
      float2 ml[NLD];
      uint2 rv[NLD];
      const size_t b0 = (size_t)((fs + s0 + sg) * npairs + hp) * ROWS + prow;
      const size_t bstr = (size_t)(8 * npairs) * ROWS;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const int ok = (s0 + sg + 8 * u) < ns;
        const size_t base = b0 + u * bstr;
        ml[u] = ld_global_f2_p(part_ml + base * 2, ok);
        rv[u] = ld_global_u2_p(po_q4 + base * 32, ok);
      }
      float mn = ml[0].x;
#pragma unroll
      for (int u = 1; u < NLD; ++u) mn = fmaxf(mn, ml[u].x);
      mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
      if (s0 > 0) {
        mn = fmaxf(m, mn);
        const float mu = (mn == -INFINITY) ? 0.f : mn;
        const float a = ex2(m - mu);
        ls *= a;
        acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
      }
      const float mu = (mn == -INFINITY) ? 0.f : mn;
#pragma unroll
      for (int u = 0; u < NLD; ++u) {
        const float c = ex2(ml[u].x - mu);
        ls += ml[u].y * c;
        const float4 vu = unpack_bf16x4_after(rv[u], c); acc.x += vu.x * c; acc.y += vu.y * c; acc.z += vu.z * c; acc.w += vu.w * c;
      }
      m = mn;
    }
  }
  ls += __shfl_xor_sync(0xffffffffu, ls, 16);
  const float sx = __shfl_xor_sync(0xffffffffu, half ? acc.x : acc.z, 16);
  const float sy = __shfl_xor_sync(0xffffffffu, half ? acc.y : acc.w, 16);
  float o0 = (half ? acc.z : acc.x) + sx;
  float o1 = (half ? acc.w : acc.y) + sy;
  if (warp > 0) {
    *(float2*)&sacc[warp - 1][2 * lane] = make_float2(o0, o1);
    if (lane == 0) sml[warp - 1] = make_float2(m, ls);
  }
  __syncthreads();
  if (warp == 0) {
    float2 mlw[3];
    float M = m;
#pragma unroll
    for (int w = 0; w < 3; ++w) {
      mlw[w] = sml[w];
      M = fmaxf(M, mlw[w].x);
    }
    const float Mu = (M == -INFINITY) ? 0.f : M;
    const float w0 = ex2(m - Mu);
    float l = ls * w0;
    o0 *= w0; o1 *= w0;
#pragma unroll
    for (int w = 0; w < 3; ++w) {
      const float ww = ex2(mlw[w].x - Mu);
      const float2 x = *(const float2*)&sacc[w][2 * lane];
      l += ww * mlw[w].y;
      o0 += ww * x.x;
      o1 += ww * x.y;
    }
    float ss = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float vscale = *v_scale_p;
    const float sc2 = vscale * rsqrt_f32(ss * (vscale * vscale * (1.f / 64.f)) + eps * l * l);
    *(u32*)(out + (size_t)row * 64 + col) = pack_bf16(o0 * sc2 * sg0, o1 * sc2 * sg1);
  }
}

"""

RMS_EPS = 1e-5
NUM_SMS = 132
_STATE = {}


def _module():
    mod = _STATE.get("mod")
    if mod is None:
        names = tuple(f"attn_dec<{p}>" for p in ("true", "false"))
        names += tuple(f"attn_vp<{p}, {c}>" for p in ("true", "false")
                       for c in ("true, false", "false, false", "true, true", "false, false, true"))
        names += tuple(f"attn_dcl<{p}>" for p in ("true", "false"))
        names += tuple(f"attn_dec1<{p}>" for p in ("true", "false"))
        names += tuple(f"attn_dec_sl<{cl}, {nt}, {p}>" for cl, nt in DEC_SL for p in ("true", "false"))
        names += tuple(f"attn_dec_hs<{cl}, {nt}, {p}>" for cl, nt in DEC_HS for p in ("true", "false"))
        names += tuple(f"attn_combine_w<{n}, {l}>" for n in (2, 3, 5) for l in (1, 8))
        names += tuple(f"attn_combine_2w<4, {l}>" for l in (1, 8))
        names += tuple(f"attn_combine_2r4w<4, {l}>" for l in (1, 8))
        names += ("attn_combine_cl<5>",)
        names += tuple(f"attn_combine2n<{n}, false>" for n in (4, 8))
        names += tuple(f"attn_combine2n<{n}, true>" for n in range(5, 10))
        names += tuple(f"attn_ver_sl<{cl}, {ns}, {p}>" for cl, ns in VER_SL for p in ("true", "false"))
        names += tuple(f"attn_ver_qs<{cl}, {ns}, {p}>" for cl, ns in VER_QS for p in ("true", "false"))
        mod = cp.RawModule(code=_SRC, options=("-std=c++17", "-arch=sm_90a"), name_expressions=names)
        _STATE["mod"] = mod
    return mod


def _inv_freq(theta, device):
    key = ("inv_freq", theta, str(device))
    if key not in _STATE:
        if theta:
            _STATE[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))).contiguous()
        else:
            _STATE[key] = torch.zeros(32, dtype=torch.float, device=device)
    return _STATE[key]


def _stream():
    ptr = torch.cuda.current_stream().cuda_stream
    s = _STATE.get(("stream", ptr))
    if s is None:
        s = _STATE[("stream", ptr)] = cp.cuda.ExternalStream(ptr)
    return s


class _LaunchAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("val", ctypes.c_uint * 16)]


class _LaunchConfig(ctypes.Structure):
    _fields_ = [("gx", ctypes.c_uint), ("gy", ctypes.c_uint), ("gz", ctypes.c_uint),
                ("bx", ctypes.c_uint), ("by", ctypes.c_uint), ("bz", ctypes.c_uint),
                ("smem", ctypes.c_uint), ("stream", ctypes.c_void_p),
                ("attrs", ctypes.POINTER(_LaunchAttr)), ("nattrs", ctypes.c_uint)]


_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
_CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6
_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14


def _libcuda():
    lib = _STATE.get("libcuda")
    if lib is None:
        lib = _STATE["libcuda"] = ctypes.CDLL("libcuda.so.1")
    return lib


def _cluster_config(fn, grid, block, smem, stream, cluster, pdl=False):
    attrs = (_LaunchAttr * 2)()
    n = 0
    if cluster > 1:
        attrs[n].id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attrs[n].val[0], attrs[n].val[1], attrs[n].val[2] = cluster, 1, 1
        n += 1
    if pdl:
        attrs[n].id = _CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attrs[n].val[0] = 1
        n += 1
    cfg = _LaunchConfig(grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, ctypes.c_void_p(stream),
                        ctypes.cast(attrs, ctypes.POINTER(_LaunchAttr)), n)
    return cfg, attrs


def _launch_cluster(fn, grid, block, smem, args, cluster, pdl=False):
    """cuLaunchKernelEx with a cluster dimension chosen at launch and/or a programmatic dependency on the
    previous kernel in the stream (cupy's launcher has no launch attributes)."""
    vals = [ctypes.c_int32(int(a)) if isinstance(a, np.int32) else ctypes.c_float(float(a))
            if isinstance(a, np.float32) else ctypes.c_uint64(int(a)) for a in args]
    ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
    cfg, attrs = _cluster_config(fn, grid, block, smem, torch.cuda.current_stream().cuda_stream, cluster, pdl)
    err = _libcuda().cuLaunchKernelEx(ctypes.byref(cfg), ctypes.c_void_p(fn.kernel.ptr), ptrs, None)
    if err:
        raise RuntimeError(f"cuLaunchKernelEx failed ({err})")


def _cluster_size(fn, smem, threads, batch, npairs, max_cluster=16):
    """Largest cluster size whose batch * npairs clusters are all resident at once."""
    key = ("cluster", fn.kernel.ptr, smem, batch, npairs, max_cluster)
    if key not in _STATE:
        _libcuda().cuFuncSetAttribute(ctypes.c_void_p(fn.kernel.ptr), _CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
        best = 1
        for c in range(2, max_cluster + 1):
            cfg, attr = _cluster_config(fn, (c * batch, npairs, 1), (threads, 1, 1), smem, None, c)
            n = ctypes.c_int(0)
            if _libcuda().cuOccupancyMaxActiveClusters(ctypes.byref(n), ctypes.c_void_p(fn.kernel.ptr),
                                                       ctypes.byref(cfg)) == 0 and n.value >= batch * npairs:
                best = c
        _STATE[key] = best
    return _STATE[key]


def _grid(batch, length, window, max_tokens, npairs, occ):
    """CTAs per kv-head pair: one wave at full occupancy, each slice at least a few tiles long."""
    per_req = (window + length - 1) if window else max_tokens
    total = batch * per_req
    cap = max(1, NUM_SMS * occ // npairs)
    if batch == 1 and length == 1 and not window:
        cap = max(1, NUM_SMS * 2 // npairs)  # one request: two CTAs per SM stream best (measured 264 vs 313)
    target = max(256, total // cap)
    return max(1, min(cap, (total + target - 1) // target))


def _fallback(data):
    """Plain PyTorch path for configurations the kernel does not cover."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)

    def rms(x, eps=RMS_EPS):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)

    def rope(x, p, theta):
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
        ang = p.float()[..., None] * inv_freq
        cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)

    q = rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = rms(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = rope(q, pos, cfg["rope_theta"]), rope(k, pos, cfg["rope_theta"])
    q = q.to(torch.bfloat16)
    table = data["page_table"].long()
    slots = data["cache_loc"].view(batch, length)
    k_cache = data["k_cache"].view(-1, hkv, d)
    v_cache = data["v_cache"].view(-1, hkv, d)
    k_scale, v_scale = data["k_scale"], data["v_scale"]
    k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)
    v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)
    t = torch.arange(table.shape[1] * page, device=q.device)
    out = torch.empty((batch, length, hq, d), dtype=torch.bfloat16, device=q.device)
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = k_cache[rows].float() * k_scale
        vals = v_cache[rows].float() * v_scale
        visible = t[None, :] <= pos[b][:, None]
        if cfg["window"]:
            visible &= t[None, :] > pos[b][:, None] - cfg["window"]
        att = torch.einsum("lkgd,skd->lkgs", q[b].view(length, hkv, hq // hkv, d).float(), keys) * cfg["sm_scale"]
        att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, hq, d)
    out = rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)


CLUSTER = 8  # CTAs per request on sliding-window layers (one thread-block cluster)
DEC_HS = ((16, 2),)
DEC_HS_MAX_BATCH = 3
DEC_SL = ((16, 2),)  # branch B decode sliding-window kernel: (cluster size, 64-token tiles per CTA)
VER_QS = ((16, 1),)
VER_QS_MAX_BATCH = 2
VER_SL = ((16, 2),)  # branch B verify sliding-window kernel: (cluster size, 128-token stages per CTA)
HEAD_SPLIT_MAX_BATCH = 1 << 20  # sliding verify (A's attn_vp clusters): separate clusters per kv head
VP_ST_HS = 6  # must match the kernel's VP_ST_HS
DEC_SL_MAX_BATCH = 15
VER_SL_MAX_BATCH = 4


def _sl_config(batch, window, length):
    """Branch-B sliding-window kernel for small batches: (name, cluster, tiles or stages, smem), or None."""
    if length == 1 and batch <= DEC_HS_MAX_BATCH:
        cl = 16
        nt = 2 * (-(-((-(-window // cl) + 15) // 16 * 16) // 128))
        if (cl, nt) in DEC_HS:
            own = -(-8 // cl)
            return "attn_dec_hs", cl, nt, nt * 8192 + 2048 + 256 + own * 128 + own * cl * 36 * 4 + 16 + (
                0 if nt >= 4 else 8 * 4 * 68 * 4)
    if length == 1 and batch <= DEC_SL_MAX_BATCH:
        cl = 16
        chunk = (-(-window // cl) + 15) // 16 * 16
        nt = -(-chunk // 64)
        if (cl, nt) in DEC_SL:
            own = -(-16 // cl)
            return "attn_dec_sl", cl, nt, nt * 2 * 8192 + 4096 + 256 + own * 128 + own * cl * 36 * 4 + 16 + (
                0 if nt >= 4 else 16 * 4 * 68 * 4)
    if length == 8 and window >= length and batch <= VER_QS_MAX_BATCH:
        cl = 16
        chunk = (-(-(window - 1) // cl) + 15) // 16 * 16
        ns = -(-chunk // 128)  # new keys are attended separately in the final merge
        if (cl, ns) in VER_QS:
            own = 32 // cl
            return "attn_ver_qs", cl, ns, (1024 + ns * 2 * 8192 + 8192 + 16384 + 2048 + 2048 + own * 128 +
                                          own * cl * 68 * 4 + 16 + 1024 + 32 * 68 * 4)
    if length == 8 and batch <= VER_SL_MAX_BATCH:
        cl = 16
        chunk = (-(-(window - 1) // cl) + 15) // 16 * 16
        ns = -(-(chunk + length) // 128)
        if (cl, ns) in VER_SL:
            own = 64 // cl
            return "attn_ver_sl", cl, ns, (1024 + ns * 2 * 8192 + 8192 + 16384 + 2048 + 2048 + own * 128 +
                                           own * cl * 68 * 4 + 16 + 1024 + 64 * 68 * 4)
    return None


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    if d != 64 or hq != 8 * hkv or hkv % 2 or length not in (1, 8) or page & (page - 1):
        return _fallback(data)
    qkv = data["qkv"].contiguous()
    device = qkv.device
    window = cfg["window"]
    page_table = data["page_table"]
    maxp = page_table.shape[1]
    npairs = hkv // 2
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    inv_freq = _inv_freq(cfg["rope_theta"], device)
    mod = _module()
    p1 = "true" if page == 1 else "false"
    cluster = bool(window)
    args = lambda part_o, part_ml, meta: (
        qkv.data_ptr(), data["positions"].data_ptr(), data["cache_loc"].data_ptr(),
        data["seq_lens"].data_ptr(), page_table.data_ptr(), data["k_cache"].data_ptr(),
        data["v_cache"].data_ptr(), data["k_scale"].data_ptr(), data["v_scale"].data_ptr(),
        inv_freq.data_ptr(), part_o.data_ptr(), part_ml.data_ptr(), meta.data_ptr(), out.data_ptr(),
        np.int32(batch), np.int32(hkv), np.int32(qkv.shape[-1]), np.int32(maxp),
        np.int32(page.bit_length() - 1), np.int32(window), np.int32(1 if cfg["rope_theta"] else 0),
        np.float32(cfg["sm_scale"] * cfg["qk_scale_factor"]), np.float32(RMS_EPS))
    sl = _sl_config(batch, window, length) if cluster else None
    if sl is not None:
        kname, cl, nt, smem = sl
        fwd = mod.get_function(f"{kname}<{cl}, {nt}, {p1}>")
        key = ("smem_sl", kname, cl, nt, p1)
        if _STATE.get(key, 0) < smem:
            fwd.max_dynamic_shared_size_bytes = smem
            if cl > 8:
                _libcuda().cuFuncSetAttribute(ctypes.c_void_p(fwd.kernel.ptr),
                                              _CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
            _STATE[key] = smem
        grid_y = npairs if kname == "attn_dec_sl" else hkv * (2 if kname == "attn_ver_qs" else 1)
        with _stream():
            fwd((batch * cl, grid_y, 1), (128 if kname == "attn_dec_hs" else 256, 1, 1), args(out, out, out), shared_mem=smem)
        return out
    hsplit = False
    if length == 1 and cluster:
        name, threads, occ = f"attn_dcl<{p1}>", 128, 3
        smem = 2 * 4 * 64 * 128 + 64 * 4 + 16 * 64 * 4 + 256 + 4096 + 32 * 36 * 4 + 8 * 64 * 2 + 16
    elif length == 1:
        name, threads, occ = f"attn_dec{'1' if batch == 1 and not window else ''}<{p1}>", 128, 3
        smem = 2 * 3 * 64 * 128 + 16 * 64 * 4 + (6400 if batch == 1 and not window else 256) + (batch + 1) * 4
    else:
        hsplit = cluster and batch <= HEAD_SPLIT_MAX_BATCH
        one = "" if cluster or batch != 1 or window else ", true"  # one request, full layer: interleaved tiles
        name, threads, occ = f"attn_vp<{p1}, {'true' if cluster else 'false'}, {'true' if hsplit else 'false'}{one}>", 640, 1
        stages = (VP_ST_HS if hsplit else 4) if cluster else 8
        smem = (1024 + 2 * stages * 64 * 128 + (2 if one else 4) * 8192 + (2048 if (cluster or one) else 8192) + 8192 + 2 * 64 * 68 * 4 + 16 * 64 * 4 +
                (((42 if hsplit else 144) * 144 + 64 * 64 * 2 + 512 * 4) if cluster else 0) + 8 * (2 * stages + 3) +
                (batch + 1) * 4)
    fwd = mod.get_function(name)
    key = ("smem", name)
    if _STATE.get(key, 0) < smem:
        fwd.max_dynamic_shared_size_bytes = smem
        _STATE[key] = smem
    if cluster:
        ny = npairs * (2 if length == 8 and hsplit else 1)
        ncl = _cluster_size(fwd, smem, threads, batch, ny, 8 if hsplit else 16)
        _launch_cluster(fwd, (batch * ncl, ny, 1), (threads, 1, 1), smem, args(out, out, out), ncl)
        return out
    if cluster:
        G = batch * CLUSTER
        part_o = part_ml = meta = out
    else:
        G = _grid(batch, length, window, maxp * page, npairs, occ)
        rows = 16 * length
        part_o = torch.empty((G + batch, npairs, rows, 32), dtype=torch.float32, device=device)
        part_ml = torch.empty((G + batch, npairs, rows, 2), dtype=torch.float32, device=device)
        meta = out
    with _stream():
        fwd((G, npairs, 1), (threads, 1, 1), args(part_o, part_ml, meta), shared_mem=smem)
        if not cluster:
            per_r = G // batch  # partials per request: few -> one pass of 128 threads, many -> 512 lanes, loads in flight
            if batch == 1 and length == 1 and not window:  # attn_dec1: 8-CTA cluster per row
                _launch_cluster(mod.get_function("attn_combine_cl<5>"),
                                (batch * length * hq * 8, 1, 1), (128, 1, 1), 0, (
                    part_o.data_ptr(), part_ml.data_ptr(), data["seq_lens"].data_ptr(), qkv.data_ptr(), out.data_ptr(),
                    data["v_scale"].data_ptr(), np.int32(length), np.int32(hq), np.int32(hkv), np.int32(qkv.shape[-1]),
                    np.float32(RMS_EPS), np.int32(batch), np.int32(G), np.int32(window)), 8, pdl=True)
                return out
            if batch == 1 and not window:
                comb = f"attn_combine2n<{min(9, max(5, (per_r + 31) // 32))}, true>"
            else:
                comb = f"attn_combine_w<2, {length}>" if per_r <= 2 else f"attn_combine_w<3, {length}>" if per_r <= 4 else f"attn_combine_w<5, {length}>" if per_r <= 8 else f"attn_combine_2w<4, {length}>" if per_r <= 13 else f"attn_combine_2r4w<4, {length}>" if per_r <= 27 else "attn_combine2n<8, false>" if per_r > 128 else "attn_combine2n<4, false>"
            cgrid = (batch * length * hq) // 4 if comb.startswith("attn_combine_w") else (batch * length * hq) // 2 if comb.startswith(("attn_combine_2w", "attn_combine_2r4w")) else (batch * length * hq)
            _launch_cluster(mod.get_function(comb),
                            (cgrid, 1, 1), (256 if comb.startswith("attn_combine_2r4w") else 128 if comb.startswith(("attn_combine_sn", "attn_combine_w", "attn_combine_2w")) else 512, 1, 1), 0, (
                part_o.data_ptr(), part_ml.data_ptr(), data["seq_lens"].data_ptr(), qkv.data_ptr(), out.data_ptr(),
                data["v_scale"].data_ptr(), np.int32(length), np.int32(hq), np.int32(hkv), np.int32(qkv.shape[-1]),
                np.float32(RMS_EPS), np.int32(batch), np.int32(G), np.int32(window)), 1, pdl=True)
    return out
