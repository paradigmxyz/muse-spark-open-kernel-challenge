# okc: problem=muse_attention_decode
"""att-4: one fused kernel for the whole attention step (QK-norm, RoPE, FP8 cache write, paged attention, gated
RMSNorm output).

Each CTA covers a range of 64-key tiles of one (request, KV-head pair) and both KV heads of the pair, so every page
table entry is read once and every K/V row is a full 128-byte line. Work is split evenly over clusters by the actual
lengths (read on the device), the cluster's CTAs split each segment, merge their partial softmax states through
distributed shared memory, and requests spread over several clusters are merged by the last cluster to finish (one
counter per row group). QK^T runs on FP8 tensor cores (queries rounded to E4M3 as FA3 does), PV on FP16 tensor cores
(E4M3 values convert exactly to FP16, probabilities stay FP16)."""

import math
import os

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cooperative_groups.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace cg = cooperative_groups;

#define DEVI __device__ __forceinline__
#ifndef ATT4_MINB
#define ATT4_MINB 2
#endif
#ifndef ATT4_NSV
#define ATT4_NSV 4
#endif
#ifndef ATT4_NSD
#define ATT4_NSD 5
#endif
#ifndef ATT4_NSW
#define ATT4_NSW 4
#endif
#ifndef ATT4_PACK16
#define ATT4_PACK16 0
#endif
#ifndef ATT4_SIGNAL
#define ATT4_SIGNAL 0
#endif
#ifndef ATT4_XPH
#define ATT4_XPH 16
#endif
#ifndef ATT4_PPMODE
#define ATT4_PPMODE 2
#endif
#ifndef ATT4_PINGPONG
#define ATT4_PINGPONG 1
#endif

constexpr int TK = 64;          // keys per tile
constexpr int ROWB = 128;       // bytes of one token's K (or V) for a KV-head pair
constexpr int STAGE = TK * ROWB * 2;  // K tile + V tile
constexpr int XS = 68;          // floats per row of the exchange buffer: O[64], m, l, pad

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const int* page_table;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_o;
  float* ws_lse;
  int* counters;
  long long* prof;
  int B, NP, max_pages, page_shift, window, qkv_stride, Hq, Hkv, NC;
  int xph;         // verify: phantom units per request boundary in the schedule (segment switch cost, in tiles)
  float qk_log2;   // sm_scale * qk_scale_factor * log2(e)
  float eps;
};

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
DEVI void cp_async4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

DEVI void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
DEVI void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
DEVI void mma_fp8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// four E4M3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi), exact
DEVI void e4m3x4_to_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
DEVI uint32_t pack_f16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
DEVI uint32_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi));
  return (uint32_t)r;
}
DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEVI uint64_t gmma_desc(const void* p) {  // 128B-swizzled tile, 8-row groups 1024 B apart
  uint64_t d = (uint64_t)((smem_u32(p) & 0x3FFFF) >> 4);
  d |= (uint64_t)(16 >> 4) << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
// The compiler thinks inline-asm wgmma writes its accumulators at issue; after wgmma.wait_group these empty asms
// tie every live accumulator (and register A operand) to the wait, so nothing reads stale values or reuses the
// registers early (CUTLASS's warpgroup_fence_operand).
template <int N>
DEVI void reg_fence(float* a) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i])::"memory");
}
template <int N>
DEVI void reg_fence_u(uint32_t* a) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i])::"memory");
}
DEVI uint64_t gmma_desc_sw64(const void* p) {  // 64B-swizzled K-major tile: 64-byte rows, 8-row groups 512 B apart
  uint64_t d = (uint64_t)((smem_u32(p) & 0x3FFFF) >> 4);
  d |= (uint64_t)(16 >> 4) << 16;
  d |= (uint64_t)(512 >> 4) << 32;
  d |= (uint64_t)2 << 62;
  return d;
}
// S[64x64] (+)= Q[64x32 e4m3, smem] * K[64 keys x 32 e4m3, smem]^T
DEVI void wg_qk_ss(float* d, uint64_t desc_a, uint64_t desc_b, int accum) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      " %32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(accum));
}
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEVI void bar_arrive_named(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
// S[64x64] (+)= Q[64x32 e4m3, registers] * K[64 keys x 32 e4m3, smem]^T
DEVI void wg_qk(float* d, const uint32_t* a, uint64_t desc, int accum) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accum));
}
// S[64x128] (+)= Q[64x32 e4m3, smem] * K[128 keys x 32 e4m3, smem]^T
DEVI void wg_qk128_ss(float* d, uint64_t desc_a, uint64_t desc_b, int accum) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
      " %64, %65, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(desc_a), "l"(desc_b), "r"(accum));
}
// O[64x64] += P[64x16 f16, registers] * V[16 keys x 64 f16, smem, dims contiguous]
DEVI void wg_pv(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "{%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
// O[64x72] += P[64x32 e4m3, registers] * Vt[72 dims x 32 keys e4m3, smem, keys contiguous]; dims 64..71 are rows
// of ones, so columns 64..71 of O accumulate the softmax denominator
DEVI void wg_pv8(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35},"
      "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
// four fp32 -> four E4M3 bytes (a -> byte 0 ... d -> byte 3), round to nearest, saturating
#if ATT4_PACK16
// via f16x2: the f32 -> e4m3x2 conversion shares the MUFU pipe with ex2 (att-1); f32 -> f16x2 and f16x2 -> e4m3x2 do not
DEVI uint32_t e4m3x4(float a, float b, float c, float d) {
  uint32_t r;
  asm("{.reg .b32 h0, h1;\n .reg .b16 lo, hi;\n cvt.rn.f16x2.f32 h0, %2, %1;\n cvt.rn.f16x2.f32 h1, %4, %3;\n"
      " cvt.rn.satfinite.e4m3x2.f16x2 lo, h0;\n cvt.rn.satfinite.e4m3x2.f16x2 hi, h1;\n mov.b32 %0, {lo, hi};}\n"
      : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
#else
DEVI uint32_t e4m3x4(float a, float b, float c, float d) {
  uint32_t r;
  asm("{.reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      " mov.b32 %0, {lo, hi};}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
#endif
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
DEVI void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(addr), "r"(v) : "memory"); }
DEVI void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEVI void ldsm_x4_t_u(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
DEVI long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// sin/cos of an fp32 angle, reduced mod 2*pi in double so large positions stay accurate and fast
DEVI void rope_sincos(float ang, float& sn, float& cn) {
  double a = (double)ang;
  double k = rint(a * 0.15915494309189535);
  float r = (float)fma(-k, 6.283185307179586, a);
  sincosf(r, &sn, &cn);
}
DEVI float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bf_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
DEVI long long cdiv_ll(long long a, long long b) { return (a + b - 1) / b; }
DEVI unsigned cdiv_u(unsigned a, unsigned b) { return (a + b - 1) / b; }
DEVI void unpack8(const uint4& r, float* x) {
  x[0] = bf_lo(r.x); x[1] = bf_hi(r.x); x[2] = bf_lo(r.y); x[3] = bf_hi(r.y);
  x[4] = bf_lo(r.z); x[5] = bf_hi(r.z); x[6] = bf_lo(r.w); x[7] = bf_hi(r.w);
}

#ifdef ATT4_PROF
#define PROF(k) if (threadIdx.x == 0 && p.prof) p.prof[blockIdx.x * 32 + (k)] = gtime();
#else
#define PROF(k)
#endif

template <int L, bool ROPE, bool PAGE1, int CL, int NS>
__global__ void __launch_bounds__((L == 1) ? 128 : 256, ATT4_MINB) attn_kernel(const Params p) {
  constexpr int NT = (L == 1) ? 128 : 256;   // threads
  constexpr int NW = NT / 32;
  constexpr int R = 16 * L;                  // rows (token, head) per virtual request
  constexpr int KQ = (L == 1) ? 2 : 1;       // warps sharing a row (key split inside the CTA)
  constexpr int RING = 2 * NS;               // page-table ring slots
  constexpr int RPC = R / CL;                // rows each cluster rank finalizes
  constexpr int VH = (L == 1) ? 0 : 2 * TK * 128;  // verify: f16 V tiles, [head][64 keys][64 dims]
  constexpr int QB = 64;                            // bytes per query row in smem (E4M3)
  constexpr int RPP = NT / 8;                // K/V rows loaded per pass (8 lanes per row)

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* s_stage = smem;
  uint8_t* s_vh = smem + NS * STAGE;
  int* s_pt = (int*)(s_vh + VH);
  uint8_t* s_q = (uint8_t*)(s_pt + RING * TK);
  uint8_t* s_new = s_q + R * QB;
  float* s_rope = (float*)(s_new + L * 256);
  int* s_pref = (int*)(s_rope + L * 64);
  int* s_seq = s_pref + (p.B * p.NP + 1);       // seq_lens per virtual request, read once
  // receive buffer for the cluster merge: decode has its own region, verify aliases the stages
  float* s_x = (L == 1) ? (float*)(((uintptr_t)(s_seq + p.B * p.NP) + 15) & ~(uintptr_t)15) : (float*)smem;
  __shared__ int s_wsum[NW];
  __shared__ int s_flag;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t4 = lane & 3;
  // decode: warp = (key half, kv head); verify: warp = (kv head, m-tile of 2 tokens x 8 heads)
  const int kvh = (L == 1) ? (warp & 1) : (warp >> 2);
  const int wq = (L == 1) ? (warp >> 1) : (warp & 3);
  const int crank = (CL > 1) ? (int)cg::this_cluster().block_rank() : 0;
  const int kc = blockIdx.x / CL;
  const int NC = p.NC;
  const int NVR = p.B * p.NP;
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float cs = p.qk_log2 * kscale;
  const float my_freq = (ROPE && tid < 32 * L) ? __ldg(p.inv_freq + (tid & 31)) : 0.f;  // issued early: cold DRAM read
  const int rowstride = p.Hkv * 64;
  PROF(0)

  // ---- schedule: units (64-key tiles) per virtual request, prefix sums
  {
    int carry = 0;
    for (int base = 0; base < NVR; base += NT) {
      int v = base + tid;
      int u = 0;
      if (v < NVR) {
        int s = __ldg(p.seq_lens + v / p.NP);
        s_seq[v] = s;
        int lo = p.window ? max(0, s - p.window + 1) : 0;
        u = (s + L - lo + TK - 1) / TK;
      }
      int x = u;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (lane == 31) s_wsum[warp] = x;
      __syncthreads();
      int wpre = 0, tot = 0;
#pragma unroll
      for (int w2 = 0; w2 < NW; ++w2) {
        int ws = s_wsum[w2];
        wpre += (w2 < warp) ? ws : 0;
        tot += ws;
      }
      if (v < NVR) s_pref[v + 1] = carry + wpre + x;
      carry += tot;
      __syncthreads();
    }
    if (tid == 0) s_pref[0] = 0;
    __syncthreads();
  }
  // 32-bit math: U < 2^23 and NC <= 512, so k*U fits in 32 bits (64-bit division is emulated and slow)
  const unsigned U = (unsigned)s_pref[NVR];
  const unsigned Sk = ((unsigned)kc * U) / (unsigned)NC, Sk1 = ((unsigned)(kc + 1) * U) / (unsigned)NC;
  if (Sk >= Sk1) return;  // the whole cluster is idle

  int vb;
  {
    int lo_ = 0, hi_ = NVR - 1;
    while (lo_ < hi_) {
      int mid = (lo_ + hi_ + 1) >> 1;
      if ((unsigned)s_pref[mid] <= Sk) lo_ = mid; else hi_ = mid - 1;
    }
    vb = lo_;
  }
  PROF(1)

  for (; vb < NVR && (unsigned)s_pref[vb] < Sk1; ++vb) {
    const unsigned Pb = s_pref[vb], Pb1 = s_pref[vb + 1];
    const unsigned u0 = max(Sk, Pb), u1 = min(Sk1, Pb1), nu = u1 - u0;
    const unsigned ua = u0 + ((unsigned)crank * nu) / CL, ub = u0 + ((unsigned)(crank + 1) * nu) / CL;
    const int b = vb / p.NP, hp = vb % p.NP;
    const int s = s_seq[vb];
    const int lo = p.window ? max(0, s - p.window + 1) : 0;
    const int kbeg = lo + (int)(ua - Pb) * TK;
    const int kend = min(lo + (int)(ub - Pb) * TK, s + L);
    const int ntiles = (int)(ub - ua);
    const int kold = min(kend, s);  // positions below this come from the cache
    const int* ptb = p.page_table + (size_t)b * p.max_pages;
    const size_t tok0 = (size_t)b * L;

    // gate values this thread will need if the segment is the whole request (one pass of the merge)
    unsigned nseg_pre;
    if (U >= (unsigned)NC) nseg_pre = 1 + cdiv_u(Pb1 * NC, U) - cdiv_u((Pb + 1) * NC, U);
    else nseg_pre = Pb1 - Pb;
    uint32_t gpre[4] = {0u, 0u, 0u, 0u};
    {
      constexpr int DPT0g = (64 * RPC) / NT;
      constexpr int DPTg = DPT0g < 2 ? 2 : (DPT0g > 8 ? 8 : DPT0g);
      constexpr int TPRg = 64 / DPTg;
      if (nseg_pre == 1 && RPC <= NT / TPRg && tid / TPRg < RPC) {
        const int rr = crank * RPC + tid / TPRg, d0 = (tid % TPRg) * DPTg;
        const int j = rr >> 4, head = 16 * hp + (rr & 15);
        const unsigned int* gp = (const unsigned int*)(p.qkv + (tok0 + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + head * 64 + d0);
#pragma unroll
        for (int i = 0; i < DPTg / 2; ++i) gpre[i] = __ldg(gp + i);
      }
    }
    // prefetch the gate rows this rank may finalize
    if (tid < RPC) {
      int r = crank * RPC + tid;
      const __nv_bfloat16* gp = p.qkv + (tok0 + (r >> 4)) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 +
                                (16 * hp + (r & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    }

    auto issue_pt = [&](int tile) {
      if (PAGE1 && tile < ntiles && tid < TK) {
        int pos = kbeg + tile * TK + tid;
        if (pos < kold) cp_async4(s_pt + (tile % RING) * TK + tid, ptb + pos);
      }
    };
    auto issue_kv = [&](int tile, bool with_new) {
      if (tile >= ntiles) return;
      const int c = tid & 7;
      uint8_t* sk = s_stage + (tile % NS) * STAGE;
      uint8_t* sv = sk + TK * ROWB;
#pragma unroll
      for (int k4 = 0; k4 < TK / RPP; ++k4) {
        const int r = (tid >> 3) + RPP * k4;
        const int pos = kbeg + tile * TK + r;
        const int off = r * ROWB + ((c ^ (r & 7)) << 4);
        if (pos < kold) {
          int row;
          if (PAGE1) row = s_pt[(tile % RING) * TK + r];
          else {
            int pg = __ldg(ptb + (pos >> p.page_shift));
            row = (pg << p.page_shift) + (pos & ((1 << p.page_shift) - 1));
          }
          const size_t go = (size_t)row * rowstride + hp * ROWB + c * 16;
          cp_async16(sk + off, p.k_cache + go);
          cp_async16(sv + off, p.v_cache + go);
        } else if (pos < kend) {
          if (with_new) {
            const int j = pos - s;
            *(uint4*)(sk + off) = *(const uint4*)(s_new + j * 256 + c * 16);
            *(uint4*)(sv + off) = *(const uint4*)(s_new + j * 256 + 128 + c * 16);
          }
        } else {
          *(uint4*)(sk + off) = make_uint4(0, 0, 0, 0);
          *(uint4*)(sv + off) = make_uint4(0, 0, 0, 0);
        }
      }
    };

    for (int x = 0; x < NS - 1; ++x) issue_pt(x);
    cp_commit();

    // ---- queries and the block's new keys/values: TPQ threads per row of 64, loads issued first
    const bool has_new = kend > s;
    const int jn0 = max(kbeg, s) - s, jn1 = kend - s;
    constexpr int TPQ = (L == 1) ? 4 : 2;        // threads per row
    constexpr int EPT = 64 / TPQ;                // elements per thread
    constexpr int NV = EPT / 8;                  // 16-byte loads per thread per row
    constexpr int NROWS = 4 * L;                 // new-K/V rows: (token j, key/value, head of the pair)
    // decode: q rows on threads [0, 64), new rows on [64, 80); verify: q rows on all 256, new rows on [0, 64)
    const int qr = tid / TPQ, qpart = tid % TPQ;
    const bool qrow = qr < R;
    const int nr_id = (L == 1) ? (tid - R * TPQ) / TPQ : tid / TPQ;
    const int npart = tid % TPQ;
    const bool nrow = has_new && ((L == 1) ? (tid >= R * TPQ) : true) && nr_id >= 0 && nr_id < NROWS &&
                      (nr_id >> 2) >= jn0 && (nr_id >> 2) < jn1;
    uint4 qraw[NV], nraw[NV];
    int64_t crow = 0;
    if (qrow) {
      const int j = qr >> 4, hl = qr & 15;
      const uint4* src = (const uint4*)(p.qkv + (tok0 + j) * p.qkv_stride + (16 * hp + hl) * 64 + qpart * EPT);
#pragma unroll
      for (int i = 0; i < NV; ++i) qraw[i] = __ldg(src + i);
    }
    if (nrow) {
      const int j = nr_id >> 2, isv = (nr_id >> 1) & 1, kh2 = nr_id & 1;
      const uint4* src = (const uint4*)(p.qkv + (tok0 + j) * p.qkv_stride + (p.Hq + isv * p.Hkv) * 64 +
                                        (2 * hp + kh2) * 64 + npart * EPT);
#pragma unroll
      for (int i = 0; i < NV; ++i) nraw[i] = __ldg(src + i);
      crow = __ldg(p.cache_loc + tok0 + j);
    }
    if (ROPE) {
      if (tid < 32 * L) {
        const int j = tid >> 5, i = tid & 31;
        float sn, cn;
        rope_sincos((float)(s + j) * my_freq, sn, cn);
        s_rope[j * 64 + i] = cn;
        s_rope[j * 64 + 32 + i] = sn;
      }
    }
    PROF(6)
    // page-table entries of the first tiles are in: start their K/V loads before the query math
    cp_wait<0>();
    __syncthreads();
    PROF(7)
    for (int x = 0; x < NS - 1; ++x) {
      issue_kv(x, false);
      issue_pt(x + NS - 1);
      cp_commit();
    }
    PROF(11)
    // normalize (fp32, sum of squares over the row's TPQ lanes), rotate, scale and quantize EPT elements to E4M3
    auto part_e4m3 = [&](const uint4* raw, int j, int part, bool norm, float post, uint32_t* q8) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < NV; ++i) {
        float x[8];
        unpack8(raw[i], x);
#pragma unroll
        for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      }
#pragma unroll
      for (int o2 = 1; o2 < TPQ; o2 <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      const float rs = norm ? rsqrtf(ss * (1.f / 64.f) + p.eps) * post : post;
#pragma unroll
      for (int i = 0; i < NV; ++i) {
        float x[8];
        unpack8(raw[i], x);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= rs;
        if (ROPE && norm) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int f = (part * EPT) / 2 + i * 4 + e;
            const float cn = s_rope[j * 64 + f], sn = s_rope[j * 64 + 32 + f];
            const float ev = x[2 * e], od = x[2 * e + 1];
            x[2 * e] = ev * cn - od * sn;
            x[2 * e + 1] = ev * sn + od * cn;
          }
        }
        q8[2 * i] = f32x2_to_e4m3x2(x[0], x[1]) | (f32x2_to_e4m3x2(x[2], x[3]) << 16);
        q8[2 * i + 1] = f32x2_to_e4m3x2(x[4], x[5]) | (f32x2_to_e4m3x2(x[6], x[7]) << 16);
      }
    };
    {
      // every lane runs the shuffles; rows that are not real use zeros and store nothing
      uint32_t q8[2 * NV];
      if (!qrow) {
#pragma unroll
        for (int i = 0; i < NV; ++i) qraw[i] = make_uint4(0, 0, 0, 0);
      }
      part_e4m3(qraw, qrow ? (qr >> 4) : 0, qpart, true, 1.f, q8);
      if (qrow) {
#pragma unroll
        for (int i = 0; i < NV / 2; ++i)
          *(uint4*)(s_q + qr * 64 + qpart * EPT + i * 16) = make_uint4(q8[4 * i], q8[4 * i + 1], q8[4 * i + 2], q8[4 * i + 3]);
      }
    }
    PROF(8)
    if (has_new) {
      const bool inrange = ((L == 1) ? (tid >= R * TPQ) : true) && nr_id >= 0 && nr_id < NROWS;
      const int j = inrange ? (nr_id >> 2) : 0, isv = inrange ? ((nr_id >> 1) & 1) : 0, kh2 = nr_id & 1;
      uint32_t q8[2 * NV];
      if (!nrow) {
#pragma unroll
        for (int i = 0; i < NV; ++i) nraw[i] = make_uint4(0, 0, 0, 0);
      }
      part_e4m3(nraw, j, npart, !isv, isv ? 1.f / vscale : 1.f / kscale, q8);
      if (nrow) {
        uint8_t* dst = (isv ? p.v_cache : p.k_cache) + (size_t)crow * rowstride + hp * ROWB + kh2 * 64 + npart * EPT;
#pragma unroll
        for (int i = 0; i < NV / 2; ++i) {
          const uint4 v = make_uint4(q8[4 * i], q8[4 * i + 1], q8[4 * i + 2], q8[4 * i + 3]);
          *(uint4*)(s_new + j * 256 + isv * 128 + kh2 * 64 + npart * EPT + i * 16) = v;
          *(uint4*)(dst + i * 16) = v;
        }
      }
      __syncthreads();
      // new-token rows of the tiles already in flight
      const int c = tid & 7;
      for (int x = 0; x < NS - 1 && x < ntiles; ++x) {
        uint8_t* sk = s_stage + (x % NS) * STAGE;
        uint8_t* sv = sk + TK * ROWB;
#pragma unroll
        for (int k4 = 0; k4 < TK / RPP; ++k4) {
          const int r = (tid >> 3) + RPP * k4;
          const int pos = kbeg + x * TK + r;
          if (pos >= kold && pos < kend) {
            const int jj = pos - s;
            const int off = r * ROWB + ((c ^ (r & 7)) << 4);
            *(uint4*)(sk + off) = *(const uint4*)(s_new + jj * 256 + c * 16);
            *(uint4*)(sv + off) = *(const uint4*)(s_new + jj * 256 + 128 + c * 16);
          }
        }
      }
    }
    __syncthreads();
    PROF(2)

    // queries -> A fragments (rows g and g+8 of this warp's m-tile; verify: of this warp's slice of the warpgroup)
    uint32_t qa[2][4];
    {
      int rg, rg8;
      if (L == 1) { rg = 8 * kvh + g; rg8 = -1; }
      else { rg = (2 * wq) * 16 + 8 * kvh + g; rg8 = rg + 16; }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        qa[ks][0] = *(const uint32_t*)(s_q + rg * 64 + 32 * ks + 4 * t4);
        qa[ks][2] = *(const uint32_t*)(s_q + rg * 64 + 32 * ks + 16 + 4 * t4);
        qa[ks][1] = rg8 >= 0 ? *(const uint32_t*)(s_q + rg8 * 64 + 32 * ks + 4 * t4) : 0u;
        qa[ks][3] = rg8 >= 0 ? *(const uint32_t*)(s_q + rg8 * 64 + 32 * ks + 16 + 4 * t4) : 0u;
      }
    }

    constexpr int NN = 4;                     // 8-key n-tiles of S per warp per step
    constexpr int NH = (L == 1) ? 1 : 2;      // live row halves (g, g+8)
    float o[8][4];
    float m_run[2], l_run[2];
#pragma unroll
    for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    m_run[0] = m_run[1] = -1e30f;
    l_run[0] = l_run[1] = 0.f;

    // ---- main loop
    if constexpr (L == 1) {
    for (int t = 0; t < ntiles; ++t) {
      cp_wait<NS - 2>();
      __syncthreads();
      issue_kv(t + NS - 1, true);
      issue_pt(t + 2 * NS - 2);
      cp_commit();

      const uint8_t* sk = s_stage + (t % NS) * STAGE;
      const uint8_t* sv = sk + TK * ROWB;
      const int tpos = kbeg + t * TK;
      const bool need_mask = (tpos + TK > kend) || (L > 1 && tpos + TK > s) ||
                             (L > 1 && p.window && tpos < s + L - p.window);
      constexpr int NHALF = (L == 1) ? 1 : 2;
#pragma unroll
      for (int hf = 0; hf < NHALF; ++hf) {
      const int kb = (L == 1) ? 32 * wq : 32 * hf;   // first key of this warp's share of the tile
      float sc[NN][4];
#pragma unroll
      for (int n = 0; n < NN; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
#pragma unroll
      for (int n = 0; n < NN; ++n) {
        const int krow = kb + 8 * n + (lane & 7);
        const int kch = 4 * kvh + (lane >> 3);
        uint32_t b0, b1, b2, b3;
        ldsm_x4(b0, b1, b2, b3, sk + krow * ROWB + ((kch ^ (krow & 7)) << 4));
        mma_fp8(sc[n], qa[0], b0, b1);
        mma_fp8(sc[n], qa[1], b2, b3);
      }
      if (need_mask) {
#pragma unroll
        for (int n = 0; n < NN; ++n)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int pos = tpos + kb + 8 * n + 2 * t4 + (e & 1);
            const int j = (L == 1) ? 0 : (2 * wq + (e >> 1));
            const int pj = s + j;
            const bool ok = (pos < kend) && (pos <= pj) && (p.window == 0 || pos > pj - p.window);
            if (!ok) sc[n][e] = -INFINITY;
          }
      }
      // online softmax (log2 domain); accumulators are only rescaled when some row's max grew
      {
        float mnew[2];
        bool grew = false;
#pragma unroll
        for (int hr = 0; hr < NH; ++hr) {
          float mx = -INFINITY;
#pragma unroll
          for (int n = 0; n < NN; ++n) mx = fmaxf(mx, fmaxf(sc[n][2 * hr], sc[n][2 * hr + 1]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          mnew[hr] = fmaxf(m_run[hr], mx * cs);
          grew |= mnew[hr] > m_run[hr];
        }
        if (__any_sync(0xffffffffu, grew)) {
#pragma unroll
          for (int hr = 0; hr < NH; ++hr) {
            const float alpha = ex2(m_run[hr] - mnew[hr]);
            l_run[hr] *= alpha;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              o[n][2 * hr] *= alpha;
              o[n][2 * hr + 1] *= alpha;
            }
            m_run[hr] = mnew[hr];
          }
        }
#pragma unroll
        for (int hr = 0; hr < NH; ++hr) {
          const float mneg = -m_run[hr];
          float ls = 0.f;
#pragma unroll
          for (int n = 0; n < NN; ++n) {
            const float p0 = ex2(fmaf(sc[n][2 * hr], cs, mneg));
            const float p1 = ex2(fmaf(sc[n][2 * hr + 1], cs, mneg));
            sc[n][2 * hr] = p0;
            sc[n][2 * hr + 1] = p1;
            ls += p0 + p1;
          }
          l_run[hr] += ls;
        }
      }
      // PV
      {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t bf[8][2];
          const int k0 = kb + 16 * kk;
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int chunk = 4 * kvh + 2 * c + (g >> 2);
            const int woff = (g & 3) * 4;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int r0 = k0 + 2 * t4 + 8 * hh, r1 = r0 + 1;
              uint32_t xa = *(const uint32_t*)(sv + r0 * ROWB + ((chunk ^ (r0 & 7)) << 4) + woff);
              uint32_t xb = *(const uint32_t*)(sv + r1 * ROWB + ((chunk ^ (r1 & 7)) << 4) + woff);
              uint32_t p01 = __byte_perm(xa, xb, 0x5140), p23 = __byte_perm(xa, xb, 0x7362);
              uint32_t f0, f1, f2, f3;
              e4m3x4_to_f16(p01, f0, f1);
              e4m3x4_to_f16(p23, f2, f3);
              bf[4 * c + 0][hh] = f0;
              bf[4 * c + 1][hh] = f1;
              bf[4 * c + 2][hh] = f2;
              bf[4 * c + 3][hh] = f3;
            }
          }
          const uint32_t a0 = pack_f16(sc[2 * kk][0], sc[2 * kk][1]);
          const uint32_t a2 = pack_f16(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
#pragma unroll
          for (int n = 0; n < 8; ++n) mma_f16(o[n], a0, 0u, a2, 0u, bf[n][0], bf[n][1]);
        }
      }
      }  // half
    }
    } else {
    // verify: warpgroup kvh owns the 64 rows (8 tokens x 8 heads) of its KV head
    float sacc[32];
    float oacc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) oacc[i] = 0.f;
    const int wtid = tid & 127;
    for (int t = 0; t < ntiles; ++t) {
      cp_wait<NS - 2>();
      fence_async_smem();
      __syncthreads();
      issue_kv(t + NS - 1, true);
      issue_pt(t + 2 * NS - 2);
      cp_commit();

      const uint8_t* sk = s_stage + (t % NS) * STAGE;
      const uint8_t* sv = sk + TK * ROWB;
      // QK^T on the tensor cores (async): K rows of this head are bytes [64*kvh, 64*kvh+64) of each 128-byte row
      wg_fence();
      wg_qk(sacc, qa[0], gmma_desc(sk + 64 * kvh), 0);
      wg_qk(sacc, qa[1], gmma_desc(sk + 64 * kvh + 32), 1);
      wg_commit();
      wg_wait<1>();  // the previous tile's PV is done: its P registers and V buffer are free
      reg_fence<32>(oacc);
      // meanwhile: this head's V tile E4M3 -> FP16 ([key][64 dims], 128B-swizzled)
      uint8_t* vh = s_vh + kvh * (TK * 128);
      {
        const int r = wtid >> 1, hf = wtid & 1;   // key r, 32-byte half of this head's 64 bytes
        const uint8_t* srcr = sv + r * ROWB;
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          uint4 a = *(const uint4*)(srcr + (((4 * kvh + 2 * hf + c2) ^ (r & 7)) << 4));
          uint32_t w[8];
          e4m3x4_to_f16(a.x, w[0], w[1]); e4m3x4_to_f16(a.y, w[2], w[3]);
          e4m3x4_to_f16(a.z, w[4], w[5]); e4m3x4_to_f16(a.w, w[6], w[7]);
          const int chunk = 4 * hf + 2 * c2;
          *(uint4*)(vh + r * 128 + ((chunk ^ (r & 7)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
          *(uint4*)(vh + r * 128 + (((chunk + 1) ^ (r & 7)) << 4)) = make_uint4(w[4], w[5], w[6], w[7]);
        }
      }
      fence_async_smem();
      bar_named(1 + kvh, 128);
      wg_wait<0>();
      reg_fence<32>(sacc);
      reg_fence<32>(oacc);

      const int tpos = kbeg + t * TK;
      const bool need_mask = (tpos + TK > kend) || (tpos + TK > s) || (p.window && tpos < s + L - p.window);
      if (need_mask) {
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int pos = tpos + 8 * n + 2 * t4 + (e & 1);
            const int pj = s + 2 * wq + (e >> 1);
            const bool ok = (pos < kend) && (pos <= pj) && (p.window == 0 || pos > pj - p.window);
            if (!ok) sacc[4 * n + e] = -INFINITY;
          }
      }
      uint32_t pa[4][4];
      {
        float mnew[2];
        bool grew = false;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          float mx = -INFINITY;
#pragma unroll
          for (int n = 0; n < 8; ++n) mx = fmaxf(mx, fmaxf(sacc[4 * n + 2 * hr], sacc[4 * n + 2 * hr + 1]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          mnew[hr] = fmaxf(m_run[hr], mx * cs);
          grew |= mnew[hr] > m_run[hr];
        }
        if (__any_sync(0xffffffffu, grew)) {
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const float alpha = ex2(m_run[hr] - mnew[hr]);
            l_run[hr] *= alpha;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              oacc[4 * n + 2 * hr] *= alpha;
              oacc[4 * n + 2 * hr + 1] *= alpha;
            }
            m_run[hr] = mnew[hr];
          }
        }
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const float mneg = -m_run[hr];
          float ls = 0.f;
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            const float p0 = ex2(fmaf(sacc[4 * n + 2 * hr], cs, mneg));
            const float p1 = ex2(fmaf(sacc[4 * n + 2 * hr + 1], cs, mneg));
            sacc[4 * n + 2 * hr] = p0;
            sacc[4 * n + 2 * hr + 1] = p1;
            ls += p0 + p1;
          }
          l_run[hr] += ls;
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          pa[kk][0] = pack_f16(sacc[8 * kk + 0], sacc[8 * kk + 1]);
          pa[kk][1] = pack_f16(sacc[8 * kk + 2], sacc[8 * kk + 3]);
          pa[kk][2] = pack_f16(sacc[8 * kk + 4], sacc[8 * kk + 5]);
          pa[kk][3] = pack_f16(sacc[8 * kk + 6], sacc[8 * kk + 7]);
        }
      }
      // PV on the tensor cores (async; waited for at the next tile's QK)
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wg_pv(oacc, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], gmma_desc(vh + kk * 16 * 128));
      wg_commit();
    }
    wg_wait<0>();
    reg_fence<32>(oacc);
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[n][e] = oacc[4 * n + e];
    }
    cp_wait<0>();
    __syncthreads();
    PROF(3)

    // ---- per-warp partial states -> the receive buffer of the rank that finalizes the row (remote stores).
    // The receive buffer aliases the stages, so every CTA of the cluster must be done with its loop first.
    constexpr int NE = CL * KQ;                                // partial states per row in the cluster
    if constexpr (L != 1) {
      if (CL > 1) cg::this_cluster().sync(); else __syncthreads();
    }
    PROF(9)
#pragma unroll
    for (int hr = 0; hr < NH; ++hr) {
      float l = l_run[hr];
      l += __shfl_xor_sync(0xffffffffu, l, 1);
      l += __shfl_xor_sync(0xffffffffu, l, 2);
      const int r = (L == 1) ? (8 * kvh + g) : ((2 * wq + hr) * 16 + 8 * kvh + g);
      const int owner = r / RPC, rr = r % RPC;
      const int kq = (L == 1) ? wq : 0;
      float* base = s_x;
      if (CL > 1) base = cg::this_cluster().map_shared_rank(s_x, owner);
      float* xr = base + ((crank * KQ + kq) * RPC + rr) * XS;
      if constexpr (L == 1) {
        // decode's PV n-tile 4c+i, column 2t4 (+1) holds dim 32c + 8t4 + i (+4)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          *(float4*)(xr + 32 * c + 8 * t4) = make_float4(o[4 * c][0], o[4 * c + 1][0], o[4 * c + 2][0], o[4 * c + 3][0]);
          *(float4*)(xr + 32 * c + 8 * t4 + 4) = make_float4(o[4 * c][1], o[4 * c + 1][1], o[4 * c + 2][1], o[4 * c + 3][1]);
        }
        if (t4 == 0) { xr[64] = m_run[0]; xr[65] = l; }
      } else {
#pragma unroll
        for (int n = 0; n < 8; ++n) *(float2*)(xr + 8 * n + 2 * t4) = make_float2(o[n][2 * hr], o[n][2 * hr + 1]);
        if (t4 == 0) { xr[64] = m_run[hr]; xr[65] = l; }
      }
    }
    if (CL > 1) cg::this_cluster().sync(); else __syncthreads();
    PROF(10)

    // ---- merge the cluster's partials for this rank's rows, then finalize or hand over.
    // Thread layout: TPR threads per row (consecutive lanes), DPT dims each; every load is issued before use.
    constexpr int DPT0 = (64 * RPC) / NT;
    constexpr int DPT = DPT0 < 2 ? 2 : (DPT0 > 8 ? 8 : DPT0);   // dims per thread
    constexpr int TPR = 64 / DPT;                              // threads per row
    constexpr int RPP2 = NT / TPR;                             // rows per pass
    const int rsub = tid / TPR, dsub = tid % TPR;
    const int d0 = dsub * DPT;

    // finalize DPT dims of row rr: acc unnormalized, lsum the softmax denominator.
    // Every thread of the CTA calls it (shuffles over the row's TPR lanes); only `act` threads store.
    auto finalize = [&](int rr, bool act, float* acc, float lsum, bool use_pre) {
      float inv = (lsum > 0.f) ? vscale / lsum : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < DPT; ++i) { acc[i] *= inv; ss += acc[i] * acc[i]; }
#pragma unroll
      for (int o2 = 1; o2 < TPR; o2 <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
      if (act) {
        const int j = rr >> 4, head = 16 * hp + (rr & 15);
        const __nv_bfloat16* gp = p.qkv + (tok0 + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + head * 64 + d0;
        __nv_bfloat16* op = p.out + (tok0 + j) * (p.Hq * 64) + head * 64 + d0;
#pragma unroll
        for (int i = 0; i < DPT; i += 2) {
          uint32_t gw = use_pre ? gpre[i >> 1] : __ldg((const unsigned int*)(gp + i));
          float y0 = acc[i] * rs / (1.f + __expf(-bf_lo(gw)));
          float y1 = acc[i + 1] * rs / (1.f + __expf(-bf_hi(gw)));
          __nv_bfloat162 h2 = __floats2bfloat162_rn(y0, y1);
          *(__nv_bfloat162*)(op + i) = h2;
        }
      }
    };

    const unsigned nseg = nseg_pre;
    const unsigned slot = kc + vb;

    for (int base = 0; base < RPC; base += RPP2) {
      const bool act = (base + rsub) < RPC;
      const int rr = crank * RPC + (act ? (base + rsub) : 0);
      float mv[NE], lv[NE], ov[NE][DPT];
      if (act) {
        const int rl = rr - crank * RPC;
#pragma unroll
        for (int e = 0; e < NE; ++e) {
          const float* xr = s_x + (e * RPC + rl) * XS;
          mv[e] = xr[64];
          lv[e] = xr[65];
#pragma unroll
          for (int i = 0; i < DPT; i += 2) {
            float2 v = *(const float2*)(xr + d0 + i);
            ov[e][i] = v.x;
            ov[e][i + 1] = v.y;
          }
        }
      } else {
#pragma unroll
        for (int e = 0; e < NE; ++e) {
          mv[e] = -1e30f; lv[e] = 0.f;
#pragma unroll
          for (int i = 0; i < DPT; ++i) ov[e][i] = 0.f;
        }
      }
      float Mv = -1e30f;
#pragma unroll
      for (int e = 0; e < NE; ++e) Mv = fmaxf(Mv, mv[e]);
      float Lv = 0.f, accv[DPT];
#pragma unroll
      for (int i = 0; i < DPT; ++i) accv[i] = 0.f;
#pragma unroll
      for (int e = 0; e < NE; ++e) {
        const float w = ex2(mv[e] - Mv);
        Lv += w * lv[e];
#pragma unroll
        for (int i = 0; i < DPT; ++i) accv[i] += w * ov[e][i];
      }
      if (nseg == 1) {
        finalize(rr, act, accv, Lv, RPC <= RPP2);
      } else if (act) {
        float inv = (Lv > 0.f) ? 1.f / Lv : 0.f;
        float* dst = p.ws_o + ((size_t)slot * R + rr) * 64 + d0;
#pragma unroll
        for (int i = 0; i < DPT; i += 2) *(float2*)(dst + i) = make_float2(accv[i] * inv, accv[i + 1] * inv);
        if (dsub == 0) p.ws_lse[(size_t)slot * R + rr] = (Lv > 0.f) ? Mv + __log2f(Lv) : -1e30f;
      }
    }
    PROF(4)
    if (nseg > 1) {
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        int old = atomicAdd(p.counters + vb * CL + crank, 1);
        s_flag = (old == (int)nseg - 1);
      }
      __syncthreads();
      if (s_flag) {
        __threadfence();
        const unsigned klo = cdiv_u((Pb + 1) * NC, U) - 1;
        for (int base = 0; base < RPC; base += RPP2) {
          const bool act = (base + rsub) < RPC;
          const int rr = crank * RPC + (act ? (base + rsub) : 0);
          float M2 = -1e30f, L2 = 0.f, acc2[DPT];
#pragma unroll
          for (int i = 0; i < DPT; ++i) acc2[i] = 0.f;
          constexpr int SB = (32 / DPT) < 1 ? 1 : (32 / DPT > 16 ? 16 : 32 / DPT);  // partials loaded per batch
          for (unsigned q0 = 0; q0 < nseg; q0 += SB) {
            float lse[SB], ovs[SB][DPT];
#pragma unroll
            for (int qq = 0; qq < SB; ++qq) {
              const unsigned q = q0 + qq;
              lse[qq] = -1e30f;
#pragma unroll
              for (int i = 0; i < DPT; ++i) ovs[qq][i] = 0.f;
              if (act && q < nseg) {
                const unsigned kq2 = (U >= (unsigned)NC) ? (klo + q) : (cdiv_u((Pb + q + 1) * NC, U) - 1);
                const unsigned sl = kq2 + vb;
                lse[qq] = __ldcg(p.ws_lse + (size_t)sl * R + rr);
                const float* srcp = p.ws_o + ((size_t)sl * R + rr) * 64 + d0;
#pragma unroll
                for (int i = 0; i < DPT; i += 2) {
                  float2 v = __ldcg((const float2*)(srcp + i));
                  ovs[qq][i] = v.x;
                  ovs[qq][i + 1] = v.y;
                }
              }
            }
            float mb = M2;
#pragma unroll
            for (int qq = 0; qq < SB; ++qq) mb = fmaxf(mb, lse[qq]);
            const float a = ex2(M2 - mb);
            L2 *= a;
#pragma unroll
            for (int i = 0; i < DPT; ++i) acc2[i] *= a;
#pragma unroll
            for (int qq = 0; qq < SB; ++qq) {
              const float w = ex2(lse[qq] - mb);
              L2 += w;
#pragma unroll
              for (int i = 0; i < DPT; ++i) acc2[i] += w * ovs[qq][i];
            }
            M2 = mb;
          }
          finalize(rr, act, acc2, L2, false);
        }
        if (tid == 0) p.counters[vb * CL + crank] = 0;
      }
    }
    if (L == 1 && CL > 1 && vb + 1 < NVR && (unsigned)s_pref[vb + 1] < Sk1) cg::this_cluster().sync();
    else __syncthreads();
    PROF(5)
  }
}

// ======================= verify (q_len 8): warp-specialized kernel =======================
// 384 threads: warps 0-3 = consumer warpgroup of KV head 0, warps 4-7 = KV head 1, warps 8-11 = producers that issue
// every page-table and K/V copy into an NS-stage ring (full/empty mbarriers), so the two consumer warpgroups run
// decoupled and the loads stay NS tiles ahead.
constexpr int WS_NT = 384;

DEVI void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
DEVI void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
DEVI void mbar_wait(uint64_t* b, int phase) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(b)), "r"(phase) : "memory");
}
DEVI void cp_async_mbar_arrive(uint64_t* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
DEVI void mbar_expect_tx(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(void* dst, const void* src, int bytes, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
}
DEVI uint32_t mapa_u32(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI void bulk_s2s(uint32_t dst_cluster, uint32_t src_cta, int bytes, uint32_t mbar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(mbar_cluster) : "memory");
}
DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
DEVI void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
DEVI void cluster_arrive_rel() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
DEVI void cluster_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEVI void mbar_wait_cluster(uint64_t* b, int phase) {
  asm volatile(
      "{\n .reg .pred p;\n WAITC_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra WAITC_%=;\n}\n"
      ::"r"(smem_u32(b)), "r"(phase) : "memory");
}
DEVI int ld_acquire_gpu(const int* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}
DEVI void cp_async16_zfill(void* dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(bytes));
}

template <bool ROPE, bool PAGE1, int CL, int NS, bool PIPE>
__global__ void __launch_bounds__(WS_NT, 1) attn_verify_ws(const Params p) {
  constexpr int TK = 128;                    // keys per tile (and per scheduling unit) in this kernel
  constexpr int STAGE = TK * ROWB * 2;       // K tile + V tile
  constexpr int L = 8;
  constexpr int NT = WS_NT;
  constexpr int NW = NT / 32;
  constexpr int R = 16 * L;                  // 128 rows (token, head) per virtual request
  constexpr int KQ = 1;
  constexpr int RPC = R / CL;
  constexpr int PTR = 8;                     // page-table ring slots (tiles of entries ahead of the K/V copies)
  constexpr int NPT = 64;                    // producer threads

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* s_stage = smem;
  uint8_t* s_vh = smem + NS * STAGE;                       // f16 V tile per head [2][64][64]
  int* s_pt = (int*)(s_vh + (PIPE ? 4 * 72 * 128 : 2 * TK * 128));   // [PTR][TK + 4] (16-byte aligned supersets)
  uint8_t* s_q = (uint8_t*)(((uintptr_t)(s_pt + PTR * (TK + 4)) + 1023) & ~(uintptr_t)1023);  // [2][64][64] E4M3, SW64
  float* s_rope = (float*)(s_q + R * 64);                  // [8][64]
  long long* s_cl = (long long*)(s_rope + L * 64);         // [8] cache rows of the new tokens
  uint64_t* s_bar = (uint64_t*)(s_cl + L);                 // full[NS], empty[NS], newready, ptready[PTR], ptfree[PTR]
  uint64_t* s_rxbar = s_bar + 2 * NS + 1 + 2 * PTR;        // receive-buffer barrier (bulk DSMEM copies)
  float* s_rx = (float*)(((uintptr_t)(s_rxbar + 1) + 127) & ~(uintptr_t)127);  // [CL][RPC][XS] partials, by source
  int* s_pref = (int*)(s_rx + CL * RPC * XS);
  int* s_seq = s_pref + (p.B * p.NP + 1);
  float* s_x = s_rx;          // the merge reads the received partials here
  float* s_tx = (float*)smem; // outgoing partials staged by owner (the stages are free once this CTA's loop is done)
  __shared__ int s_wsum[NW];
  __shared__ int s_flag;

  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);   // warp-uniform for the compiler (wgmma paths)
  const int g = lane >> 2, t4 = lane & 3;
  const bool is_prod = warp >= 8;
  const int kvh = (warp >> 2) & 1;           // consumer warpgroup = KV head
  const int wq = warp & 3;                   // warp within the warpgroup: tokens 2wq, 2wq+1
  const int wtid = tid & 127;
  const int crank = (CL > 1) ? (int)cg::this_cluster().block_rank() : 0;
  const int kc = blockIdx.x / CL;
  const int NC = p.NC;
  const int NVR = p.B * p.NP;
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float cs = p.qk_log2 * kscale;
  const int rowstride = p.Hkv * 64;
  const float my_freq = (ROPE && tid < 32 * L) ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  uint64_t* bar_full = s_bar;
  uint64_t* bar_empty = s_bar + NS;
  uint64_t* bar_new = s_bar + 2 * NS;
  uint64_t* bar_ptready = s_bar + 2 * NS + 1;
  uint64_t* bar_ptfree = s_bar + 2 * NS + 1 + PTR;
  PROF(0)
  // ---- schedule: units (64-key tiles) per virtual request, prefix sums
  {
    int carry = 0;
    for (int base = 0; base < NVR; base += NT) {
      int v = base + tid;
      int u = 0;
      if (v < NVR) {
        int s = __ldg(p.seq_lens + v / p.NP);
        s_seq[v] = s;
        int lo = p.window ? max(0, s - p.window + 1) : 0;
        u = (s + L - lo + TK - 1) / TK + p.xph;   // tiles + phantom units (see below)
      }
      int x = u;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (lane == 31) s_wsum[warp] = x;
      __syncthreads();
      int wpre = 0, tot = 0;
#pragma unroll
      for (int w2 = 0; w2 < NW; ++w2) {
        int ws = s_wsum[w2];
        wpre += (w2 < warp) ? ws : 0;
        tot += ws;
      }
      if (v < NVR) s_pref[v + 1] = carry + wpre + x;
      carry += tot;
      __syncthreads();
    }
    if (tid == 0) s_pref[0] = 0;
    __syncthreads();
  }
  // 32-bit math: U < 2^23 and NC <= 512, so k*U fits in 32 bits (64-bit division is emulated and slow)
  const unsigned U = (unsigned)s_pref[NVR];
  const unsigned Sk = ((unsigned)kc * U) / (unsigned)NC, Sk1 = ((unsigned)(kc + 1) * U) / (unsigned)NC;
  if (Sk >= Sk1) return;  // the whole cluster is idle

  int vb;
  {
    int lo_ = 0, hi_ = NVR - 1;
    while (lo_ < hi_) {
      int mid = (lo_ + hi_ + 1) >> 1;
      if ((unsigned)s_pref[mid] <= Sk) lo_ = mid; else hi_ = mid - 1;
    }
    vb = lo_;
  }
  PROF(1)
  // a contributor's signal (fence + counter increments) is deferred to thread 0 at the start of the CTA's next
  // segment's loop: by then its partial stores have drained, so the fence is short (a fence right after the stores
  // waits ~4 us for them; one in a producer thread waits for its in-flight cp.async copies)
  int pend_v = -1;
  auto signal_contrib = [&](int v) {
#if ATT4_SIGNAL == 0
    __threadfence();
#pragma unroll 1
    for (int r = 0; r < CL; ++r) atomicAdd(p.counters + v * CL + r, 1);
#else
#pragma unroll 1
    for (int r = 0; r < CL; ++r)
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.counters + v * CL + r) : "memory");
#endif
  };
  for (; vb < NVR && (unsigned)s_pref[vb] < Sk1; ++vb) {
    // Each request owns its tiles plus p.xph phantom units after them: a CTA's switch to another request costs about
    // that many tiles of time, so the clusters spanning a request boundary get correspondingly fewer real tiles.
    const unsigned Pb = s_pref[vb], Pb1 = s_pref[vb + 1] - (unsigned)p.xph;   // Pb1: end of the real tiles
    if (max(Sk, Pb) >= min(Sk1, Pb1)) continue;   // only phantom units of this request in this cluster's range
    const unsigned u0 = max(Sk, Pb), u1 = min(Sk1, Pb1), nu = u1 - u0;
    // ceil split: leftover tiles go to the low ranks, so the rank holding the request's last tile (new tokens,
    // causal mask) never also gets an extra tile
    const unsigned ua = u0 + ((unsigned)crank * nu + CL - 1) / CL, ub = u0 + ((unsigned)(crank + 1) * nu + CL - 1) / CL;
    const int b = vb / p.NP, hp = vb % p.NP;
    const int s = s_seq[vb];
    const int lo = p.window ? max(0, s - p.window + 1) : 0;
    const int kbeg = lo + (int)(ua - Pb) * TK;
    const int kend = min(lo + (int)(ub - Pb) * TK, s + L);
    const int ntiles = __shfl_sync(0xffffffffu, (int)(ub - ua), 0);
    const int kold = min(kend, s);
    const int* ptb = p.page_table + (size_t)b * p.max_pages;
    const size_t tok0 = (size_t)b * L;
    const bool has_new = kend > s;
    const int jn0 = max(kbeg, s) - s, jn1 = kend - s;

    unsigned nseg_pre;
    if (U >= (unsigned)NC) nseg_pre = 1 + cdiv_u(Pb1 * NC, U) - cdiv_u((Pb + 1) * NC, U);
    else nseg_pre = Pb1 - Pb;
    // merge thread layout (also used to prefetch the gate)
    constexpr int TPR0 = NT / RPC;
    constexpr int TPR = TPR0 >= 32 ? 32 : (TPR0 >= 16 ? 16 : (TPR0 >= 8 ? 8 : (TPR0 >= 4 ? 4 : 2)));
    constexpr int DPT = 64 / TPR;
    constexpr int RPP2 = NT / TPR;
    uint32_t gpre[DPT / 2];
#pragma unroll
    for (int i = 0; i < DPT / 2; ++i) gpre[i] = 0u;
    if (nseg_pre == 1 && RPC <= RPP2 && tid / TPR < RPC) {
      const int rr = crank * RPC + tid / TPR, d0 = (tid % TPR) * DPT;
      const int j = rr >> 4, head = 16 * hp + (rr & 15);
      const unsigned int* gp = (const unsigned int*)(p.qkv + (tok0 + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + head * 64 + d0);
#pragma unroll
      for (int i = 0; i < DPT / 2; ++i) gpre[i] = __ldg(gp + i);
    } else if (tid < RPC) {
      const int r = crank * RPC + tid;
      const __nv_bfloat16* gp = p.qkv + (tok0 + (r >> 4)) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + (16 * hp + (r & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    }

    if (tid == 0) {
      for (int i = 0; i < NS; ++i) { mbar_init(bar_full + i, 128); mbar_init(bar_empty + i, 256); }
      mbar_init(bar_new, 1);
      for (int i = 0; i < PTR; ++i) { mbar_init(bar_ptready + i, 1); mbar_init(bar_ptfree + i, 128); }
      if (CL > 1) {
        mbar_init(s_rxbar, 1);
        mbar_expect_tx(s_rxbar, CL * RPC * XS * 4);   // this CTA's arrival; the peers' copies bring the bytes
      }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    if (CL > 1) cluster_arrive_rel();   // receive barrier ready; peers wait for this before sending

    float m_run[2] = {-1e30f, -1e30f}, l_run[2] = {0.f, 0.f};
    constexpr int NO = PIPE ? 36 : 32;         // FP8-PV path: O[64] + 8 row-sum columns
    float oacc[NO];
#pragma unroll
    for (int i = 0; i < NO; ++i) oacc[i] = 0.f;

    if (is_prod) {
      // ================= producers (warpgroup 2). Page-table entries come by TMA bulk copy, tracked only by their
      // own mbarrier, PTR-1 tiles ahead; all 128 producer threads issue the K/V row copies (cp.async, tracked by the
      // full barriers), so nothing waits on unrelated copies.
      const int ptid = tid - 256;                // 0..127
      const int pt_mis = (int)(((uintptr_t)ptb >> 2) & 3);  // page-table row start, in entries past a 16-byte boundary
      auto issue_pt = [&](int tile) {            // one lane: entries [pos0, min(pos0 + 64, kold)) of this request
        const int pos0 = kbeg + tile * TK;
        const int pend = min(pos0 + TK, kold);
        const int slot = tile % PTR;
        if (PAGE1 && pend > pos0) {
          // cp.async.bulk needs a 16-byte aligned global address: align (row start + index), not the index
          const int a0 = ((pos0 + pt_mis) & ~3) - pt_mis, a1 = ((pend + pt_mis + 3) & ~3) - pt_mis;
          mbar_expect_tx(bar_ptready + slot, (a1 - a0) * 4);
          bulk_g2s(s_pt + slot * (TK + 4), ptb + a0, (a1 - a0) * 4, bar_ptready + slot);
        } else {
          mbar_arrive(bar_ptready + slot);
        }
      };
      if (ptid == 0) {
        for (int x = 0; x < PTR - 1 && x < ntiles; ++x) issue_pt(x);
      }
      bool new_ok = false;
      const int c = ptid & 7;
      for (int x = 0; x < ntiles; ++x) {
        const int stage = x % NS, slot = x % PTR;
        if (ptid == 0 && x + PTR - 1 < ntiles) {
          const int x2 = x + PTR - 1;
          if (x2 >= PTR) mbar_wait(bar_ptfree + (x2 % PTR), ((x2 / PTR) - 1) & 1);
          issue_pt(x2);
        }
        if (x >= NS) mbar_wait(bar_empty + stage, ((x / NS) - 1) & 1);
        mbar_wait(bar_ptready + slot, (x / PTR) & 1);
        const int tpos = kbeg + x * TK;
        const int pofs = tpos - (((tpos + pt_mis) & ~3) - pt_mis);   // entry tpos sits at index pofs of the copied superset
        if (has_new && !new_ok && tpos + TK > s) { mbar_wait(bar_new, 0); new_ok = true; }
        uint8_t* sk = s_stage + stage * STAGE;
        uint8_t* sv = sk + TK * ROWB;
#pragma unroll
        for (int k4 = 0; k4 < TK / 16; ++k4) {
          const int r = (ptid >> 3) + 16 * k4;
          const int pos = tpos + r;
          const int off = r * ROWB + ((c ^ (r & 7)) << 4);
          size_t row = 0;
          int bytes = 16;
          if (pos < kold) {
            if (PAGE1) row = (size_t)s_pt[slot * (TK + 4) + pofs + r];
            else {
              int pg = __ldg(ptb + (pos >> p.page_shift));
              row = (size_t)((pg << p.page_shift) + (pos & ((1 << p.page_shift) - 1)));
            }
          } else if (pos < kend) {
            row = (size_t)s_cl[pos - s];          // the block's own rows, written to the cache in the prologue
          } else {
            bytes = 0;                            // past the range: zero fill
          }
          const size_t go = row * rowstride + hp * ROWB + c * 16;
          cp_async16_zfill(sk + off, p.k_cache + go, bytes);
          cp_async16_zfill(sv + off, p.v_cache + go, bytes);
        }
        cp_async_mbar_arrive(bar_full + stage);
        mbar_arrive(bar_ptfree + slot);
      }
      cp_wait<0>();
    } else {
      // ================= consumers: RoPE table, queries, the block's new keys/values
      constexpr int NV = 4;                      // 2 threads per row of 64: 32 elements = 4 x 16 bytes each
      const int qr = tid >> 1, qpart = tid & 1;
      uint4 qraw[NV], nraw[NV];
      long long crow = 0;
      const int nr = tid >> 1;                   // new rows on threads 0..63: (token j, key/value, head of the pair)
      const bool nrow = has_new && tid < 64 && (nr >> 2) >= jn0 && (nr >> 2) < jn1;
      {
        const int j = qr >> 4, hl = qr & 15;
        const uint4* src = (const uint4*)(p.qkv + (tok0 + j) * p.qkv_stride + (16 * hp + hl) * 64 + qpart * 32);
#pragma unroll
        for (int i = 0; i < NV; ++i) qraw[i] = __ldg(src + i);
      }
      if (nrow) {
        const int j = nr >> 2, isv = (nr >> 1) & 1, kh2 = nr & 1;
        const uint4* src = (const uint4*)(p.qkv + (tok0 + j) * p.qkv_stride + (p.Hq + isv * p.Hkv) * 64 + (2 * hp + kh2) * 64 + qpart * 32);
#pragma unroll
        for (int i = 0; i < NV; ++i) nraw[i] = __ldg(src + i);
        crow = __ldg(p.cache_loc + tok0 + j);
      }
      if (ROPE) {
        const int j = tid >> 5, i = tid & 31;
        float sn, cn;
        rope_sincos((float)(s + j) * my_freq, sn, cn);
        s_rope[j * 64 + i] = cn;
        s_rope[j * 64 + 32 + i] = sn;
      }
      bar_named(4, 256);
      auto part_e4m3 = [&](const uint4* raw, int j, int part, bool norm, float post, uint32_t* q8) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < NV; ++i) {
          float x[8];
          unpack8(raw[i], x);
#pragma unroll
          for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        const float rs = norm ? rsqrtf(ss * (1.f / 64.f) + p.eps) * post : post;
#pragma unroll
        for (int i = 0; i < NV; ++i) {
          float x[8];
          unpack8(raw[i], x);
#pragma unroll
          for (int e = 0; e < 8; ++e) x[e] *= rs;
          if (ROPE && norm) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int f = part * 16 + i * 4 + e;
              const float cn = s_rope[j * 64 + f], sn = s_rope[j * 64 + 32 + f];
              const float ev = x[2 * e], od = x[2 * e + 1];
              x[2 * e] = ev * cn - od * sn;
              x[2 * e + 1] = ev * sn + od * cn;
            }
          }
          q8[2 * i] = f32x2_to_e4m3x2(x[0], x[1]) | (f32x2_to_e4m3x2(x[2], x[3]) << 16);
          q8[2 * i + 1] = f32x2_to_e4m3x2(x[4], x[5]) | (f32x2_to_e4m3x2(x[6], x[7]) << 16);
        }
      };
      {
        uint32_t q8[2 * NV];
        part_e4m3(qraw, qr >> 4, qpart, true, 1.f, q8);
        // row (token j, head hl of the pair) -> KV head hl>>3, warpgroup row m = 8j + (hl&7); 64B swizzle
        const int hl = qr & 15, m = 8 * (qr >> 4) + (hl & 7);
        uint8_t* qrow = s_q + (hl >> 3) * 4096 + m * 64;
#pragma unroll
        for (int i = 0; i < NV / 2; ++i) {
          const int c = 2 * qpart + i;
          *(uint4*)(qrow + ((c ^ ((m >> 1) & 3)) << 4)) = make_uint4(q8[4 * i], q8[4 * i + 1], q8[4 * i + 2], q8[4 * i + 3]);
        }
      }
      if (has_new && tid < 64) {   // warps 0-1 only: full warps, so the shuffle is uniform
        const int j = nr >> 2, isv = (nr >> 1) & 1, kh2 = nr & 1;
        uint32_t q8[2 * NV];
        if (!nrow) {
#pragma unroll
          for (int i = 0; i < NV; ++i) nraw[i] = make_uint4(0, 0, 0, 0);
        }
        part_e4m3(nraw, j, qpart, !isv, isv ? 1.f / vscale : 1.f / kscale, q8);
        if (nrow) {
          uint8_t* dst = (isv ? p.v_cache : p.k_cache) + (size_t)crow * rowstride + hp * ROWB + kh2 * 64 + qpart * 32;
#pragma unroll
          for (int i = 0; i < NV / 2; ++i)
            *(uint4*)(dst + i * 16) = make_uint4(q8[4 * i], q8[4 * i + 1], q8[4 * i + 2], q8[4 * i + 3]);
          if (qpart == 0 && isv == 0 && kh2 == 0) s_cl[j] = crow;
          __threadfence();
        }
      }
      bar_named(4, 256);
      if (has_new && tid == 0) mbar_arrive(bar_new);   // releases the new rows and their cache slots to the producers
      PROF(2)

      // queries: A operand straight from shared memory (a long-lived register A operand of an async wgmma is unsafe)
      const uint64_t qdesc0 = gmma_desc_sw64(s_q + kvh * 4096), qdesc1 = gmma_desc_sw64(s_q + kvh * 4096 + 32);
      if (tid == 0 && pend_v >= 0) { signal_contrib(pend_v); pend_v = -1; }   // the previous segment's partial
      uint8_t* vh = s_vh + kvh * (TK * 128);
      float sacc[64];
      uint32_t pa[8][4];
#pragma unroll
      for (int k = 0; k < 8; ++k) pa[k][0] = pa[k][1] = pa[k][2] = pa[k][3] = 0u;
      auto qk_issue = [&](int tile) {           // QK^T of a whole 128-key tile; its stage is already known to be full
        const uint8_t* sk = s_stage + (tile % NS) * STAGE;
        wg_fence();
        wg_qk128_ss(sacc, qdesc0, gmma_desc(sk + 64 * kvh), 0);
        wg_qk128_ss(sacc, qdesc1, gmma_desc(sk + 64 * kvh + 32), 1);
        wg_commit();
      };
      if constexpr (!PIPE) {
      // Per tile: wait S(t) (and PV(t-1), issued earlier), softmax, rescale O, pack P, V(t) -> f16, release the stage,
      // wait for the next tile, one proxy fence for both the converted V and the next tile's cp.async data, then
      // PV(t) and QK(t+1) back to back. The two warpgroups take turns issuing so their softmax and GEMMs interleave.
      if (ntiles > 0) {
        mbar_wait(bar_full + 0, 0);
        fence_async_smem();
        qk_issue(0);
      }
#if ATT4_PINGPONG
      if (kvh == 1 && ntiles > 0) bar_arrive_named(5, 256);
#endif
      for (int t = 0; t < ntiles; ++t) {
        const int stage = t % NS;
        wg_wait<0>();
        reg_fence<64>(sacc);
        reg_fence<32>(oacc);
        reg_fence_u<32>(&pa[0][0]);
        const int tpos = kbeg + t * TK;
        const bool need_mask = (tpos + TK > kend) || (tpos + TK > s) || (p.window && tpos < s + L - p.window);
        if (need_mask) {
#pragma unroll
          for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int pos = tpos + 8 * n + 2 * t4 + (e & 1);
              const int pj = s + 2 * wq + (e >> 1);
              const bool ok = (pos < kend) && (pos <= pj) && (p.window == 0 || pos > pj - p.window);
              if (!ok) sacc[4 * n + e] = -INFINITY;
            }
        }
        float alpha[2];
        bool grew = false;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          float mx = -INFINITY;
#pragma unroll
          for (int n = 0; n < 16; ++n) mx = fmaxf(mx, fmaxf(sacc[4 * n + 2 * hr], sacc[4 * n + 2 * hr + 1]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const float mnew = fmaxf(m_run[hr], mx * cs);
          grew |= mnew > m_run[hr];
          alpha[hr] = ex2(m_run[hr] - mnew);
          m_run[hr] = mnew;
        }
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const float mneg = -m_run[hr];
          float ls = 0.f;
#pragma unroll
          for (int n = 0; n < 16; ++n) {
            const float p0 = ex2(fmaf(sacc[4 * n + 2 * hr], cs, mneg));
            const float p1 = ex2(fmaf(sacc[4 * n + 2 * hr + 1], cs, mneg));
            sacc[4 * n + 2 * hr] = p0;
            sacc[4 * n + 2 * hr + 1] = p1;
            ls += p0 + p1;
          }
          l_run[hr] = l_run[hr] * alpha[hr] + ls;
        }
        if (__any_sync(0xffffffffu, grew)) {
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              oacc[4 * n + 2 * hr] *= alpha[hr];
              oacc[4 * n + 2 * hr + 1] *= alpha[hr];
            }
          }
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          pa[kk][0] = pack_f16(sacc[8 * kk + 0], sacc[8 * kk + 1]);
          pa[kk][1] = pack_f16(sacc[8 * kk + 2], sacc[8 * kk + 3]);
          pa[kk][2] = pack_f16(sacc[8 * kk + 4], sacc[8 * kk + 5]);
          pa[kk][3] = pack_f16(sacc[8 * kk + 6], sacc[8 * kk + 7]);
        }
        // V(t) -> f16: key row wtid, this head's 64 bytes
        {
          const int r = wtid;
          const uint8_t* srcr = s_stage + stage * STAGE + TK * ROWB + r * ROWB;
#pragma unroll
          for (int c2 = 0; c2 < 4; ++c2) {
            uint4 a = *(const uint4*)(srcr + (((4 * kvh + c2) ^ (r & 7)) << 4));
            uint32_t w[8];
            e4m3x4_to_f16(a.x, w[0], w[1]); e4m3x4_to_f16(a.y, w[2], w[3]);
            e4m3x4_to_f16(a.z, w[4], w[5]); e4m3x4_to_f16(a.w, w[6], w[7]);
            const int chunk = 2 * c2;
            *(uint4*)(vh + r * 128 + ((chunk ^ (r & 7)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
            *(uint4*)(vh + r * 128 + (((chunk + 1) ^ (r & 7)) << 4)) = make_uint4(w[4], w[5], w[6], w[7]);
          }
        }
        mbar_arrive(bar_empty + stage);
        const bool more = t + 1 < ntiles;
        if (more) mbar_wait(bar_full + ((t + 1) % NS), ((t + 1) / NS) & 1);
        fence_async_smem();
        bar_named(1 + kvh, 128);
#if ATT4_PINGPONG
        bar_named(5 + kvh, 256);
#endif
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) wg_pv(oacc, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], gmma_desc(vh + kk * 16 * 128));
        wg_commit();
        if (more) qk_issue(t + 1);
#if ATT4_PINGPONG
        bar_arrive_named(5 + (kvh ^ 1), 256);
#endif
      }
#if ATT4_PINGPONG
      if (kvh == 0 && ntiles > 0) bar_named(5, 256);
#endif
      wg_wait<0>();
      reg_fence<32>(oacc);
      reg_fence_u<32>(&pa[0][0]);
      } else {
      // FP8 PV (full layers). This warpgroup transposes V into Vt[72][128] (E4M3, keys contiguous, 128B swizzle;
      // rows 64..71 are ones, so O's columns 64..71 accumulate the softmax denominator), with the keys of every
      // 32-key slice permuted so the S accumulator registers pack straight into the P A-fragment (no shuffles). P is
      // E4M3 scaled by 2^8 (exp2 offset 8), as FA3's FP8 path does. Vt is double-buffered: V(t+1) is transposed while
      // QK(t+1) and PV(t) run on the tensor cores, and its barrier is passed one iteration later.
      // Iteration t: wait K/V(t+1); one proxy fence (cp.async data of t+1 and this thread's Vt(t) stores); QK(t+1);
      // O *= alpha(t); warpgroup barrier (Vt(t) complete); PV(t); transpose V(t+1); wait both; release stage t+1;
      // softmax(t+1) packed into P. Nothing stays in flight across the back edge (C7515); the last PV is peeled.
#ifdef ATT4_PROF
      long long ph[10], ph_last = 0;
#pragma unroll
      for (int k = 0; k < 10; ++k) ph[k] = 0;
      const bool phon = (tid == 0) && p.prof;
#define PH(k) if (phon) { long long now_ = clock64(); ph[k] += now_ - ph_last; ph_last = now_; }
#else
#define PH(k)
#endif
      constexpr int VTB = 72 * 128;              // one head's Vt buffer
      uint8_t* vt = s_vh + kvh * (2 * VTB);      // [2][72][128] for this head
      const uint32_t vt_u = smem_u32(vt);
      {   // rows 64..71 of both Vt buffers: E4M3 ones (0x38)
        *(uint2*)(vt + 64 * 128 + wtid * 8) = make_uint2(0x38383838u, 0x38383838u);
        *(uint2*)(vt + VTB + 64 * 128 + wtid * 8) = make_uint2(0x38383838u, 0x38383838u);
      }
      // transpose roles: warp wq handles K-slice wq (keys 32wq..32wq+31); ldmatrix.trans rows = keys 32wq + lane
      const uint32_t sel_a = (g < 4) ? 0x6420u : 0x7531u, sel_b = sel_a ^ 0x1111u;
      const int na = 2 * g + (g >= 4 ? 1 : 0), nb = na ^ 1;   // dims (in each 16-dim chunk) stored from sel_a / sel_b
      // stmatrix: lanes 8q..8q+7 give the row addresses of matrix q (row i of a matrix holds the 4-byte pieces of
      // the quad g = i): matrices 0/1 = rows na/nb of chunk 2wq, 2/3 = rows na/nb of chunk 2wq + 1
      const int smq = lane >> 3, smi = lane & 7;
      const int sm_n = (smq & 1) ? (2 * smi + (smi >= 4 ? 1 : 0)) ^ 1 : 2 * smi + (smi >= 4 ? 1 : 0);
      const uint32_t st_m = vt_u + sm_n * 128 + (((2 * wq + (smq >> 1)) ^ (sm_n & 7)) << 4);
      uint32_t ld_off[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) ld_off[c] = (32 * wq + lane) * ROWB + (((4 * kvh + c) ^ (lane & 7)) << 4);
      const uint32_t vstage_u = smem_u32(s_stage) + TK * ROWB;   // V tile of stage 0
      auto transpose_v = [&](int t) {           // V(t) (stage t % NS) -> Vt buffer t & 1
        const uint32_t src = vstage_u + (t % NS) * STAGE;
        const uint32_t db = (t & 1) * VTB;
        uint32_t r[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) ldsm_x4_t_u(r[c][0], r[c][1], r[c][2], r[c][3], src + ld_off[c]);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          stsm_x4(st_m + db + c * 2048, prmt(r[c][0], r[c][1], sel_a), prmt(r[c][0], r[c][1], sel_b),
                  prmt(r[c][2], r[c][3], sel_a), prmt(r[c][2], r[c][3], sel_b));
      };
      float alpha_t[2] = {1.f, 1.f};
      bool grew_t = false;
      uint32_t pa8[4][4];
      auto softmax_tile = [&](int t) {           // sacc: S(t) -> E4M3 2^8 P(t) in pa8; updates m_run, alpha_t
        const int tpos = kbeg + t * TK;
        const bool need_mask = (tpos + TK > kend) || (tpos + TK > s) || (p.window && tpos < s + L - p.window);
        if (need_mask) {
#pragma unroll
          for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int pos = tpos + 8 * n + 2 * t4 + (e & 1);
              const int pj = s + 2 * wq + (e >> 1);
              const bool ok = (pos < kend) && (pos <= pj) && (p.window == 0 || pos > pj - p.window);
              if (!ok) sacc[4 * n + e] = -INFINITY;
            }
        }
        grew_t = false;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          float m4[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) m4[k] = fmaxf(sacc[4 * k + 2 * hr], sacc[4 * k + 2 * hr + 1]);
#pragma unroll
          for (int n = 4; n < 16; ++n) m4[n & 3] = fmaxf(m4[n & 3], fmaxf(sacc[4 * n + 2 * hr], sacc[4 * n + 2 * hr + 1]));
          float mx = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const float mnew = fmaxf(m_run[hr], mx * cs);
          grew_t |= mnew > m_run[hr];
          alpha_t[hr] = ex2(m_run[hr] - mnew);
          m_run[hr] = mnew;
        }
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const float mneg = 8.f - m_run[hr];
#pragma unroll
          for (int n = 0; n < 16; ++n) {
            sacc[4 * n + 2 * hr] = ex2(fmaf(sacc[4 * n + 2 * hr], cs, mneg));
            sacc[4 * n + 2 * hr + 1] = ex2(fmaf(sacc[4 * n + 2 * hr + 1], cs, mneg));
          }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {            // S accumulator layout -> P A-fragments (keys permuted, see Vt)
          pa8[j][0] = e4m3x4(sacc[16 * j + 0], sacc[16 * j + 1], sacc[16 * j + 4], sacc[16 * j + 5]);
          pa8[j][1] = e4m3x4(sacc[16 * j + 2], sacc[16 * j + 3], sacc[16 * j + 6], sacc[16 * j + 7]);
          pa8[j][2] = e4m3x4(sacc[16 * j + 8], sacc[16 * j + 9], sacc[16 * j + 12], sacc[16 * j + 13]);
          pa8[j][3] = e4m3x4(sacc[16 * j + 10], sacc[16 * j + 11], sacc[16 * j + 14], sacc[16 * j + 15]);
        }
      };
      auto rescale_o = [&]() {
        if (__any_sync(0xffffffffu, grew_t)) {
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
#pragma unroll
            for (int n = 0; n < 9; ++n) {
              oacc[4 * n + 2 * hr] *= alpha_t[hr];
              oacc[4 * n + 2 * hr + 1] *= alpha_t[hr];
            }
          }
        }
      };
      auto issue_pv = [&](int t) {
        reg_fence<36>(oacc);
        reg_fence_u<16>(&pa8[0][0]);
        wg_fence();
        const uint8_t* vb_ = vt + (t & 1) * VTB;
#pragma unroll
        for (int j = 0; j < 4; ++j) wg_pv8(oacc, pa8[j], gmma_desc(vb_ + 32 * j));
        wg_commit();
      };
      {
      // prologue: S(0) and Vt(0), softmax(0)
      if (ntiles > 0) mbar_wait(bar_full + 0, 0);
      fence_async_smem();
      reg_fence<64>(sacc);
      qk_issue(0);
      transpose_v(0);
      wg_wait<0>();
      reg_fence<64>(sacc);
#if ATT4_PPMODE == 2
      if (kvh == 1 && ntiles > 0) bar_arrive_named(5, 256);
#endif
      if (ntiles > 0) {
        mbar_arrive(bar_empty + 0);
#if ATT4_PPMODE == 2
        bar_named(5 + kvh, 256);
#endif
        softmax_tile(0);
#if ATT4_PPMODE == 2
        bar_arrive_named(5 + (kvh ^ 1), 256);
#endif
      }
#if ATT4_PPMODE == 1
      if (kvh == 1 && ntiles > 0) bar_arrive_named(5, 256);
#endif
#ifdef ATT4_PROF
      if (phon) ph_last = clock64();
#endif
      for (int t = 0; t + 1 < ntiles; ++t) {
        mbar_wait(bar_full + ((t + 1) % NS), ((t + 1) / NS) & 1);
        fence_async_smem();          // the cp.async data of tile t+1 and this thread's Vt(t) stores -> async proxy
        PH(0)
#if ATT4_PPMODE == 1
        bar_named(5 + kvh, 256);
#endif
        PH(1)
        reg_fence<64>(sacc);
        wg_fence();
        {
          const uint8_t* sk = s_stage + ((t + 1) % NS) * STAGE;
          wg_qk128_ss(sacc, qdesc0, gmma_desc(sk + 64 * kvh), 0);
          wg_qk128_ss(sacc, qdesc1, gmma_desc(sk + 64 * kvh + 32), 1);
        }
        wg_commit();
        PH(2)
        rescale_o();
        bar_named(1 + kvh, 128);     // Vt(t) complete (all four warps stored and fenced it)
        PH(3)
        issue_pv(t);
        PH(4)
#if ATT4_PPMODE == 1
        bar_arrive_named(5 + (kvh ^ 1), 256);
#endif
        PH(5)
        transpose_v(t + 1);
        PH(6)
        wg_wait<0>();                // S(t+1) and PV(t) done: P registers and O are free
        reg_fence<64>(sacc);
        reg_fence<36>(oacc);
        mbar_arrive(bar_empty + ((t + 1) % NS));   // K(t+1) consumed, V(t+1) transposed
#if ATT4_PPMODE == 2
        bar_named(5 + kvh, 256);
#endif
        PH(7)
        softmax_tile(t + 1);
#if ATT4_PPMODE == 2
        bar_arrive_named(5 + (kvh ^ 1), 256);
#endif
        PH(8)
      }
      if (ntiles > 0) {
        fence_async_smem();          // this thread's Vt(last) stores
#if ATT4_PPMODE == 1
        bar_named(5 + kvh, 256);
#endif
        rescale_o();
        bar_named(1 + kvh, 128);
        issue_pv(ntiles - 1);
#if ATT4_PPMODE == 1
        bar_arrive_named(5 + (kvh ^ 1), 256);
#endif
        wg_wait<0>();
        reg_fence<36>(oacc);
        reg_fence_u<16>(&pa8[0][0]);
      }
#if ATT4_PPMODE != 0
      if (kvh == 0 && ntiles > 0) bar_named(5, 256);
#endif
      }
#ifdef ATT4_PROF
      if (phon) {
#pragma unroll
        for (int k = 0; k < 10; ++k) p.prof[blockIdx.x * 32 + 16 + k] += ph[k];
        p.prof[blockIdx.x * 32 + 26] += (ntiles > 1) ? ntiles - 1 : 0;
      }
#endif
#undef PH
      }

    }
    PROF(3)

    // ---- partial states: staged locally by owner rank, then one bulk DSMEM copy per owner into its receive buffer
    // (completes on the owner's mbarrier), so no cluster-wide barrier and no small remote stores.
    constexpr int NE = CL * KQ;
    __syncthreads();                                   // every warp of this CTA is done with the stages
    // A request spanning several clusters is finished by the cluster holding its first tiles (it processes the
    // request as its last segment, so it gets there last); the other clusters' CTAs are contributors: each writes
    // its own partial (all R rows, normalized) to global memory and signals the finisher ranks, with no cluster
    // exchange and no waiting, so a cluster moves on to its next request at once.
    const unsigned nseg = nseg_pre;
    const unsigned klo = cdiv_u((Pb + 1) * NC, U) - 1;   // the cluster holding the request's first unit
    const bool contributor = (nseg > 1) && ((unsigned)kc != klo);
    if (contributor) {
      if (!is_prod) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          float l;
          if constexpr (PIPE) {
            l = oacc[32 + 2 * hr];
          } else {
            l = l_run[hr];
            l += __shfl_xor_sync(0xffffffffu, l, 1);
            l += __shfl_xor_sync(0xffffffffu, l, 2);
          }
          const int r = (2 * wq + hr) * 16 + 8 * kvh + g;
          const size_t cs_ = ((size_t)(kc + vb) * CL + crank) * R + r;
          const float inv = (l > 0.f) ? __frcp_rn(l) : 0.f;
          float* dst = p.ws_o + cs_ * 64;
#pragma unroll
          for (int n = 0; n < 8; ++n) *(float2*)(dst + 8 * n + 2 * t4) = make_float2(oacc[4 * n + 2 * hr] * inv, oacc[4 * n + 2 * hr + 1] * inv);
          if (t4 == 0) p.ws_lse[cs_] = (l > 0.f) ? m_run[hr] + __log2f(l) : -1e30f;
        }
      }
      __syncthreads();
      if (tid == 0) {
        bool last_seg = true;
        for (int w = vb + 1; w < NVR && (unsigned)s_pref[w] < Sk1; ++w)
          if (max(Sk, (unsigned)s_pref[w]) < min(Sk1, (unsigned)s_pref[w + 1] - (unsigned)p.xph)) { last_seg = false; break; }
        if (last_seg) signal_contrib(vb); else pend_v = vb;
      }
      if (CL > 1) cluster_wait_acq();                  // pairs with this segment's cluster arrive (no exchange)
    } else {
    if (!is_prod) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        float l;
        if constexpr (PIPE) {
          l = oacc[32 + 2 * hr];                  // the ones rows of Vt: row sums of the (E4M3) P
        } else {
          l = l_run[hr];
          l += __shfl_xor_sync(0xffffffffu, l, 1);
          l += __shfl_xor_sync(0xffffffffu, l, 2);
        }
        const int r = (2 * wq + hr) * 16 + 8 * kvh + g;
        const int owner = r / RPC, rr = r % RPC;
        float* xr = (CL > 1) ? (s_tx + (owner * RPC + rr) * XS) : (s_rx + rr * XS);
#pragma unroll
        for (int n = 0; n < 8; ++n) *(float2*)(xr + 8 * n + 2 * t4) = make_float2(oacc[4 * n + 2 * hr], oacc[4 * n + 2 * hr + 1]);
        if (t4 == 0) { xr[64] = m_run[hr]; xr[65] = l; }
      }
    }
    if (CL > 1) {
      fence_async_smem();                              // staged rows -> visible to the bulk-copy engine
      cluster_wait_acq();                              // every peer's receive barrier is initialized
      __syncthreads();
      if (tid == 0) {
        const uint32_t chunk = RPC * XS * 4;
#pragma unroll 1
        for (int o = 0; o < CL; ++o) {
          const uint32_t dst = mapa_u32(smem_u32(s_rx) + crank * chunk, o);
          const uint32_t bar = mapa_u32(smem_u32(s_rxbar), o);
          bulk_s2s(dst, smem_u32(s_tx) + o * chunk, chunk, bar);
        }
        bulk_commit();
      }
      mbar_wait_cluster(s_rxbar, 0);                    // all CL partials of this rank's rows have landed
    } else {
      __syncthreads();
    }
    // ---- merge the cluster's partials for this rank's rows, then finalize or hand over.
    // Thread layout: TPR threads per row (consecutive lanes), DPT dims each; every load is issued before use.
    const int rsub = tid / TPR, dsub = tid % TPR;
    const int d0 = dsub * DPT;

    // finalize DPT dims of row rr: acc unnormalized, lsum the softmax denominator.
    // Every thread of the CTA calls it (shuffles over the row's TPR lanes); only `act` threads store.
    auto finalize = [&](int rr, bool act, float* acc, float lsum, bool use_pre) {
      float inv = (lsum > 0.f) ? vscale / lsum : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < DPT; ++i) { acc[i] *= inv; ss += acc[i] * acc[i]; }
#pragma unroll
      for (int o2 = 1; o2 < TPR; o2 <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
      if (act) {
        const int j = rr >> 4, head = 16 * hp + (rr & 15);
        const __nv_bfloat16* gp = p.qkv + (tok0 + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + head * 64 + d0;
        __nv_bfloat16* op = p.out + (tok0 + j) * (p.Hq * 64) + head * 64 + d0;
#pragma unroll
        for (int i = 0; i < DPT; i += 2) {
          uint32_t gw = use_pre ? gpre[i >> 1] : __ldg((const unsigned int*)(gp + i));
          float y0 = acc[i] * rs / (1.f + __expf(-bf_lo(gw)));
          float y1 = acc[i + 1] * rs / (1.f + __expf(-bf_hi(gw)));
          __nv_bfloat162 h2 = __floats2bfloat162_rn(y0, y1);
          *(__nv_bfloat162*)(op + i) = h2;
        }
      }
    };

    const unsigned slot = kc + vb;
    const unsigned ncontrib = (nseg > 1) ? (unsigned)CL * (nseg - 1) : 0u;
    if (nseg > 1) {                                    // finisher: every contributor CTA has written its partial
      if (tid == 0) {
        const int* cnt = p.counters + vb * CL + crank;
        while (ld_acquire_gpu(cnt) < (int)ncontrib) __nanosleep(64);
      }
      __syncthreads();
    }

    for (int base = 0; base < RPC; base += RPP2) {
      const bool act = (base + rsub) < RPC;
      const int rr = crank * RPC + (act ? (base + rsub) : 0);
      float mv[NE], lv[NE], ov[NE][DPT];
      if (act) {
        const int rl = rr - crank * RPC;
#pragma unroll
        for (int e = 0; e < NE; ++e) {
          const float* xr = s_x + (e * RPC + rl) * XS;
          mv[e] = xr[64];
          lv[e] = xr[65];
#pragma unroll
          for (int i = 0; i < DPT; i += 2) {
            float2 v = *(const float2*)(xr + d0 + i);
            ov[e][i] = v.x;
            ov[e][i + 1] = v.y;
          }
        }
      } else {
#pragma unroll
        for (int e = 0; e < NE; ++e) {
          mv[e] = -1e30f; lv[e] = 0.f;
#pragma unroll
          for (int i = 0; i < DPT; ++i) ov[e][i] = 0.f;
        }
      }
      float Mv = -1e30f;
#pragma unroll
      for (int e = 0; e < NE; ++e) Mv = fmaxf(Mv, mv[e]);
      float Lv = 0.f, accv[DPT];
#pragma unroll
      for (int i = 0; i < DPT; ++i) accv[i] = 0.f;
#pragma unroll
      for (int e = 0; e < NE; ++e) {
        const float w = ex2(mv[e] - Mv);
        Lv += w * lv[e];
#pragma unroll
        for (int i = 0; i < DPT; ++i) accv[i] += w * ov[e][i];
      }
      if (nseg == 1) {
        finalize(rr, act, accv, Lv, RPC <= RPP2);
      } else {
        // finisher: fold in the contributors' normalized partials (CTAs of clusters kq(1..nseg-1), all ranks)
        float M2 = Mv, L2 = Lv;
        constexpr int SB = (32 / DPT) < 1 ? 1 : (32 / DPT > 16 ? 16 : 32 / DPT);  // partials loaded per batch
        for (unsigned q0 = 0; q0 < ncontrib; q0 += SB) {
          float lse[SB], ovs[SB][DPT];
#pragma unroll
          for (int qq = 0; qq < SB; ++qq) {
            const unsigned q = q0 + qq;
            lse[qq] = -1e30f;
#pragma unroll
            for (int i = 0; i < DPT; ++i) ovs[qq][i] = 0.f;
            if (act && q < ncontrib) {
              const unsigned qc = q / CL + 1, cr = q % CL;
              const unsigned kq2 = (U >= (unsigned)NC) ? (klo + qc) : (cdiv_u((Pb + qc + 1) * NC, U) - 1);
              const size_t sl = ((size_t)(kq2 + vb) * CL + cr) * R + rr;
              lse[qq] = __ldcg(p.ws_lse + sl);
              const float* srcp = p.ws_o + sl * 64 + d0;
#pragma unroll
              for (int i = 0; i < DPT; i += 2) {
                float2 v = __ldcg((const float2*)(srcp + i));
                ovs[qq][i] = v.x;
                ovs[qq][i + 1] = v.y;
              }
            }
          }
          float mb = M2;
#pragma unroll
          for (int qq = 0; qq < SB; ++qq) mb = fmaxf(mb, lse[qq]);
          const float a = ex2(M2 - mb);
          L2 *= a;
#pragma unroll
          for (int i = 0; i < DPT; ++i) accv[i] *= a;
#pragma unroll
          for (int qq = 0; qq < SB; ++qq) {
            const float w = ex2(lse[qq] - mb);
            L2 += w;
#pragma unroll
            for (int i = 0; i < DPT; ++i) accv[i] += w * ovs[qq][i];
          }
          M2 = mb;
        }
        finalize(rr, act, accv, L2, false);
      }
    }
    if (nseg > 1 && tid == 0) p.counters[vb * CL + crank] = 0;   // self-resetting for the next call
    }   // end of the finisher / sole path
    PROF(4)
    if (CL > 1 && tid == 0) bulk_wait_read0();       // outgoing copies have read the staging smem
    __syncthreads();
    PROF(5)
  }
}

template <bool ROPE, bool PAGE1, int CL, bool PIPE>
static void launch_ws_t(const Params& p, cudaStream_t stream) {
  constexpr int NS = ATT4_NSW;
  auto kern = attn_verify_ws<ROPE, PAGE1, CL, NS, PIPE>;
  const int smem_bytes = 2048 + 256 + 128 * XS * 4 + NS * (128 * ROWB * 2) + (PIPE ? 4 * 72 * 128 : 2 * 128 * 128) + 8 * (128 + 4) * 4 + 128 * 64 + 8 * 64 * 4 + 8 * 8 + (2 * NS + 1 + 16) * 8 +
                         (2 * p.B * p.NP + 4) * 4 + 16;
  static int max_clusters = -1;
  if (max_clusters < 0) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t c2 = {};
    c2.gridDim = dim3(CL * 64, 1, 1);
    c2.blockDim = dim3(WS_NT, 1, 1);
    c2.dynamicSmemBytes = smem_bytes;
    cudaLaunchAttribute a2[1];
    a2[0].id = cudaLaunchAttributeClusterDimension;
    a2[0].val.clusterDim.x = CL; a2[0].val.clusterDim.y = 1; a2[0].val.clusterDim.z = 1;
    c2.attrs = a2; c2.numAttrs = 1;
    int ncl = 0;
    if (cudaOccupancyMaxActiveClusters(&ncl, kern, &c2) != cudaSuccess || ncl <= 0) ncl = 1;
    max_clusters = ncl;
  }
  Params pp = p;
  if (pp.NC > max_clusters) pp.NC = max_clusters;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(pp.NC * CL, 1, 1);
  cfg.blockDim = dim3(WS_NT, 1, 1);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, pp);
  (void)e;
}

template <int L, bool ROPE, bool PAGE1, int CL>
static void launch_t(const Params& p, int smem_bytes, cudaStream_t stream) {
  constexpr int NS = (L == 1) ? ATT4_NSD : ATT4_NSV;
  constexpr int NT = (L == 1) ? 128 : 256;
  auto kern = attn_kernel<L, ROPE, PAGE1, CL, NS>;
  static int max_clusters = -1;
  if (max_clusters < 0) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t c2 = {};
    c2.gridDim = dim3(CL * 64, 1, 1);
    c2.blockDim = dim3(NT, 1, 1);
    c2.dynamicSmemBytes = smem_bytes;
    cudaLaunchAttribute a2[1];
    a2[0].id = cudaLaunchAttributeClusterDimension;
    a2[0].val.clusterDim.x = CL; a2[0].val.clusterDim.y = 1; a2[0].val.clusterDim.z = 1;
    c2.attrs = a2; c2.numAttrs = 1;
    int ncl = 0;
    if (cudaOccupancyMaxActiveClusters(&ncl, kern, &c2) != cudaSuccess || ncl <= 0) ncl = 1;
    max_clusters = ncl;
  }
  Params pp = p;
  if (pp.NC > max_clusters) pp.NC = max_clusters;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(pp.NC * CL, 1, 1);
  cfg.blockDim = dim3(NT, 1, 1);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, pp);
}

void launch(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
            torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
            torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_lse, torch::Tensor counters,
            torch::Tensor prof, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page, int64_t window,
            int64_t rope, int64_t NC, int64_t CL, double qk_log2, double eps, int64_t ws) {
  Params p;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = (uint8_t*)k_cache.data_ptr();
  p.v_cache = (uint8_t*)v_cache.data_ptr();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.page_table = page_table.data_ptr<int>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.ws_o = ws_o.data_ptr<float>();
  p.ws_lse = ws_lse.data_ptr<float>();
  p.counters = counters.data_ptr<int>();
  p.prof = prof.numel() ? (long long*)prof.data_ptr() : nullptr;
  p.B = (int)B;
  p.NP = (int)(Hkv / 2);
  p.max_pages = (int)page_table.size(1);
  int sh = 0;
  while ((1 << sh) < page) ++sh;
  p.page_shift = sh;
  p.window = (int)window;
  p.qkv_stride = (int)qkv.stride(0);
  p.Hq = (int)Hq;
  p.Hkv = (int)Hkv;
  p.NC = (int)NC;
  p.qk_log2 = (float)qk_log2;
  p.xph = (L == 8 && page == 1) ? ATT4_XPH : 0;
  p.eps = (float)eps;
  const int NS = (L == 1) ? ATT4_NSD : ATT4_NSV;
  int R = 16 * (int)L;
  int VH = (L == 1) ? 0 : 2 * TK * 128;
  int QB = 64;
  int RX = (L == 1) ? (int)CL * 2 * (R / (int)CL) * 68 * 4 + 64 : 0;
  int smem = 1024 + NS * STAGE + VH + 2 * NS * TK * 4 + R * QB + (int)L * 256 + (int)L * 256 + (2 * p.B * p.NP + 4) * 4 + 16 + RX;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  bool p1 = page == 1;
#define DISPATCH_CL(LL, RP, P1)                                    \
  if (CL == 8) launch_t<LL, RP, P1, 8>(p, smem, stream);           \
  else if (CL == 16) launch_t<LL, RP, P1, 16>(p, smem, stream);    \
  else if (CL == 4) launch_t<LL, RP, P1, 4>(p, smem, stream);      \
  else launch_t<LL, RP, P1, 1>(p, smem, stream);
  if (L == 1) {
    if (rope) { if (p1) { DISPATCH_CL(1, true, true) } else launch_t<1, true, false, 1>(p, smem, stream); }
    else { if (p1) { DISPATCH_CL(1, false, true) } else launch_t<1, false, false, 1>(p, smem, stream); }
  } else {
    // verify (q_len 8): the warp-specialized kernel
    // sliding windows (few tiles per CTA): the plain loop; full layers: the overlapped (FA3-ordered) loop
#define DISPATCH_WS(RP, PP)                                            \
    if (!p1) launch_ws_t<RP, false, 1, PP>(p, stream);                 \
    else if (CL == 8) launch_ws_t<RP, true, 8, PP>(p, stream);         \
    else if (CL == 16) launch_ws_t<RP, true, 16, PP>(p, stream);       \
    else if (CL == 4) launch_ws_t<RP, true, 4, PP>(p, stream);         \
    else if (CL == 2) launch_ws_t<RP, true, 2, PP>(p, stream);         \
    else launch_ws_t<RP, true, 1, PP>(p, stream);
    if (rope) { DISPATCH_WS(true, false) } else { DISPATCH_WS(false, true) }
  }
}

// ======================= att-2 v2: full-layer decode kernel =======================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
#define FULLM 0xffffffffu

namespace att2v2 {

constexpr int NWARP = 8;
constexpr int NTHR = NWARP * 32;
constexpr int MAXU = 256;
constexpr int MAXB = 256;
constexpr int DEC_D = 3;             // decode: per-warp cp.async ring depth (32-token stages)
constexpr int DEC_STAGE = 8192;      // 32 K rows (128 B, swizzled) then 32 V rows
constexpr int DEC_PQ = 4;            // decode: page-index queue depth (tiles)
constexpr int VER_D = 6;             // verify: shared ring depth (64-token stages)
constexpr int VER_STAGE = 16384;     // 64 K rows then 64 V rows
constexpr int VER_PQ = 2;
constexpr float LOG2_448 = 8.807354922057604f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float NEG_INF = -__builtin_huge_valf();

struct Params {
  const __nv_bfloat16* qkv;
  const int64_t* cache_loc;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* part_o;
  float2* part_ml;
  int* counters;
  unsigned long long* dbg;
  int B, hq, hkv, max_pages, page_shift, row_elems, window, G, rs, rope;
  float sm_scale;
};

DEVI unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define TS(k) do { if (p.dbg != nullptr && threadIdx.x == 0) p.dbg[blockIdx.x * 16 + (k)] = gtimer(); } while (0)

DEVI float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
DEVI void mma_fp8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t pack4_e4m3(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      " mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
DEVI uint16_t pack2_e4m3(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(a), "f"(b));
  return r;
}
DEVI uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI void cp16(uint32_t dst, const void* src, uint32_t nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DEVI void ldsm4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI void ldsm4t(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
// 128-byte rows, 16-byte chunks XOR-swizzled by row: conflict-free ldmatrix and cp.async
DEVI uint32_t swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI int page_row(const int* pt_b, int pos, int shift) {
  const int pg = __ldg(pt_b + (pos >> shift));
  return (pg << shift) | (pos & ((1 << shift) - 1));
}
DEVI float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(FULLM, v, o);
  return v;
}
// RMSNorm of a 64-dim row held as (dim 2*lane, 2*lane+1), then interleaved RoPE at `pos` (inverse frequency invf).
DEVI float2 rms_rope(float2 x, int pos, float invf, bool rope) {
  const float ss = warp_sum(x.x * x.x + x.y * x.y);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  x.x *= r; x.y *= r;
  if (rope) {
    const float ang = (float)pos * invf;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    const float e = x.x * cs - x.y * sn, o = x.x * sn + x.y * cs;
    x.x = e; x.y = o;
  }
  return x;
}
DEVI float2 bf2f(uint32_t v) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v)); }
DEVI int find_unit(const int* U, int units, long long x) {
  int lo = 0, hi = units - 1;
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (U[mid] <= x) lo = mid; else hi = mid - 1; }
  return lo;
}

// ------------------------------- softmax helper -------------------------------
// One m16 tile's scores s[4 n-tiles][4]: rows "lo" (c0, c1) and "hi" (c2, c3). Updates running max/sum, returns
// the alphas for the old accumulators and writes probabilities (x448) back into s.
DEVI void online_softmax(float (&s)[4][4], float& m_lo, float& m_hi, float& l_lo, float& l_hi, float sc,
                         float& al_lo, float& al_hi) {
  float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
  mx0 = fmaxf(mx0, fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
  float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
  mx1 = fmaxf(mx1, fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
  mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
  const float mn0 = fmaxf(m_lo, mx0 * sc), mn1 = fmaxf(m_hi, mx1 * sc);
  al_lo = (mn0 == NEG_INF) ? 1.f : ex2f(m_lo - mn0);
  al_hi = (mn1 == NEG_INF) ? 1.f : ex2f(m_hi - mn1);
  const float b0 = (mn0 == NEG_INF) ? 0.f : mn0 - LOG2_448;
  const float b1 = (mn1 == NEG_INF) ? 0.f : mn1 - LOG2_448;
  m_lo = mn0; m_hi = mn1;
  float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = ex2f(fmaf(s[nt][0], sc, -b0)); s[nt][1] = ex2f(fmaf(s[nt][1], sc, -b0));
    s[nt][2] = ex2f(fmaf(s[nt][2], sc, -b1)); s[nt][3] = ex2f(fmaf(s[nt][3], sc, -b1));
    ls0 += s[nt][0] + s[nt][1]; ls1 += s[nt][2] + s[nt][3];
  }
  l_lo = l_lo * al_lo + ls0; l_hi = l_hi * al_hi + ls1;
}

// ------------------------------- decode (q_len 1) -------------------------------
// Warp tile: 32 tokens; rows = 8 q heads of kv head 0 (gid) and of kv head 1 (gid + 8), block-diagonal Q over the
// 128-byte K row; PV as O^T = V^T P^T per kv head (M = 64 dims, N = 8 heads).
DEVI void dec_issue(uint32_t slot, int prow_lane, int nv, const uint8_t* kc, const uint8_t* vc, long long rb, int hb,
                    int lane) {
  const int ch = lane & 7;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = (lane >> 3) + 4 * i;
    const int row = __shfl_sync(FULLM, prow_lane, r);
    const bool ok = r < nv;
    const long long off = (long long)(ok ? row : 0) * rb + hb + 16 * ch;
    cp16(slot + swz(r, ch), kc + off, ok ? 16u : 0u);
    cp16(slot + 4096 + swz(r, ch), vc + off, ok ? 16u : 0u);
  }
}

DEVI void dec_compute(float (&o)[2][4][4], float (&m)[2], float (&l)[2], const uint32_t (&q0)[4],
                      const uint32_t (&q1)[4], uint32_t slot, int nv, float sc, int lane) {
  const int tig = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const int tr = 8 * nt + (lane & 7);
    uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
    ldsm4(slot + swz(tr, lane >> 3), k0, k1, k2, k3);
    ldsm4(slot + swz(tr, 4 + (lane >> 3)), k4, k5, k6, k7);
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    mma_fp8(s[nt], q0[0], 0u, q0[1], 0u, k0, k1);
    mma_fp8(s[nt], q0[2], 0u, q0[3], 0u, k2, k3);
    mma_fp8(s[nt], 0u, q1[0], 0u, q1[1], k4, k5);
    mma_fp8(s[nt], 0u, q1[2], 0u, q1[3], k6, k7);
  }
  if (nv < 32) {
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int t0 = 8 * nt + 2 * tig;
      if (t0 >= nv) { s[nt][0] = NEG_INF; s[nt][2] = NEG_INF; }
      if (t0 + 1 >= nv) { s[nt][1] = NEG_INF; s[nt][3] = NEG_INF; }
    }
  }
  float al0, al1;
  online_softmax(s, m[0], m[1], l[0], l[1], sc, al0, al1);
  // O^T columns are heads 2*tig, 2*tig+1 of each kv head; their alphas live in lanes 8*tig and 8*tig+4.
  const float a00 = __shfl_sync(FULLM, al0, 8 * tig), a01 = __shfl_sync(FULLM, al0, 8 * tig + 4);
  const float a10 = __shfl_sync(FULLM, al1, 8 * tig), a11 = __shfl_sync(FULLM, al1, 8 * tig + 4);
#pragma unroll
  for (int mt = 0; mt < 4; mt++) {
    o[0][mt][0] *= a00; o[0][mt][1] *= a01; o[0][mt][2] *= a00; o[0][mt][3] *= a01;
    o[1][mt][0] *= a10; o[1][mt][1] *= a11; o[1][mt][2] *= a10; o[1][mt][3] *= a11;
  }
  const uint32_t pb00 = pack4_e4m3(s[0][0], s[0][1], s[1][0], s[1][1]);
  const uint32_t pb01 = pack4_e4m3(s[2][0], s[2][1], s[3][0], s[3][1]);
  const uint32_t pb10 = pack4_e4m3(s[0][2], s[0][3], s[1][2], s[1][3]);
  const uint32_t pb11 = pack4_e4m3(s[2][2], s[2][3], s[3][2], s[3][3]);
  const uint32_t vb = slot + 4096;
#pragma unroll
  for (int c = 0; c < 8; c++) {
    uint32_t r0, r1, r2, r3;
    ldsm4t(vb + swz(8 * (lane >> 3) + (lane & 7), c), r0, r1, r2, r3);
    mma_fp8(o[c >> 2][c & 3], prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420), prmt(r2, r3, 0x7531),
            (c < 4) ? pb00 : pb10, (c < 4) ? pb01 : pb11);
  }
}

// ------------------------------- verify (q_len 8) -------------------------------
// Warp (h, mp, th): kv head h, m-tiles 2mp, 2mp+1 (block tokens 4mp..4mp+3 x 8 q heads), tokens 32*th..+31 of a
// 64-token stage.
DEVI void ver_issue(uint32_t slot, int prow, int nv, const uint8_t* kc, const uint8_t* vc, long long rb, int hb,
                    int tid) {
  const int r = tid >> 2, c0 = 2 * (tid & 3);
  const bool ok = r < nv;
  const long long base = (long long)(ok ? prow : 0) * rb + hb;
#pragma unroll
  for (int e = 0; e < 2; e++) {
    const int ch = c0 + e;
    cp16(slot + swz(r, ch), kc + base + 16 * ch, ok ? 16u : 0u);
    cp16(slot + 8192 + swz(r, ch), vc + base + 16 * ch, ok ? 16u : 0u);
  }
}

DEVI void ver_compute(float (&o)[2][4][2][4], float (&m)[2][2], float (&l)[2][2], const uint32_t (&qa)[2][2][4],
                      uint32_t slot, int h, int t0, int tpos0, const int (&lo)[4], const int (&hi)[4], float sc,
                      int lane) {
  const int tig = lane & 3;
  float s[2][4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    uint32_t k0, k1, k2, k3;
    ldsm4(slot + swz(t0 + 8 * nt + (lane & 7), 4 * h + (lane >> 3)), k0, k1, k2, k3);
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      s[mt][nt][0] = s[mt][nt][1] = s[mt][nt][2] = s[mt][nt][3] = 0.f;
      mma_fp8(s[mt][nt], qa[mt][0][0], qa[mt][0][1], qa[mt][0][2], qa[mt][0][3], k0, k1);
      mma_fp8(s[mt][nt], qa[mt][1][0], qa[mt][1][1], qa[mt][1][2], qa[mt][1][3], k2, k3);
    }
  }
  if (tpos0 < lo[3] || tpos0 + 31 > hi[0]) {
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
      for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int tp = tpos0 + 8 * nt + 2 * tig + e;
          if (tp < lo[2 * mt] || tp > hi[2 * mt]) s[mt][nt][e] = NEG_INF;
          if (tp < lo[2 * mt + 1] || tp > hi[2 * mt + 1]) s[mt][nt][2 + e] = NEG_INF;
        }
  }
  uint32_t pa[2][4];
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    float al0, al1;
    online_softmax(s[mt], m[mt][0], m[mt][1], l[mt][0], l[mt][1], sc, al0, al1);
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        o[mt][c][e][0] *= al0; o[mt][c][e][1] *= al0; o[mt][c][e][2] *= al1; o[mt][c][e][3] *= al1;
      }
    pa[mt][0] = pack4_e4m3(s[mt][0][0], s[mt][0][1], s[mt][1][0], s[mt][1][1]);
    pa[mt][1] = pack4_e4m3(s[mt][0][2], s[mt][0][3], s[mt][1][2], s[mt][1][3]);
    pa[mt][2] = pack4_e4m3(s[mt][2][0], s[mt][2][1], s[mt][3][0], s[mt][3][1]);
    pa[mt][3] = pack4_e4m3(s[mt][2][2], s[mt][2][3], s[mt][3][2], s[mt][3][3]);
  }
  const uint32_t vb = slot + 8192;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    uint32_t r0, r1, r2, r3;
    ldsm4t(vb + swz(t0 + 8 * (lane >> 3) + (lane & 7), 4 * h + c), r0, r1, r2, r3);
    const uint32_t be0 = prmt(r0, r1, 0x6420), be1 = prmt(r2, r3, 0x6420);
    const uint32_t bo0 = prmt(r0, r1, 0x7531), bo1 = prmt(r2, r3, 0x7531);
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      mma_fp8(o[mt][c][0], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], be0, be1);
      mma_fp8(o[mt][c][1], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], bo0, bo1);
    }
  }
}

// ------------------------------- combine -------------------------------
// Rows [s*rs, s*rs+rs) of unit u from the partials of CTAs c_first..c_last (slot u + c), then
// RMSNorm(attention) * sigmoid(gate) -> bf16 output.
template <int R>
DEVI void combine_slice(const Params& p, int u, int b, int hp, int L, int c_first, int c_last, int s, float* s_f,
                        float vscale) {
  const int tid = threadIdx.x;
  const int rs = p.rs, PG = 16 / rs;
  const int dc = tid & 15, grp = tid >> 4, pg = grp % PG, rl = grp / PG;
  const int r = s * rs + rl;
  const int j = r >> 4, hl = r & 15;
  const long long t = (long long)b * L + j;
  const int head = 16 * hp + hl;
  uint2 graw = make_uint2(0, 0);
  if (pg == 0)
    graw = *reinterpret_cast<const uint2*>(p.qkv + t * p.row_elems + (p.hq + 2 * p.hkv) * 64 + head * 64 + 4 * dc);
  float M = NEG_INF, Ls = 0.f;
  float4 O4 = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int c = c_first + pg; c <= c_last; c += 4 * PG) {
    float2 ml[4];
    float4 ov[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int cc = c + i * PG;
      if (cc <= c_last) {
        const long long slot = u + cc;
        ml[i] = __ldcg(p.part_ml + slot * R + r);
        ov[i] = __ldcg(reinterpret_cast<const float4*>(p.part_o + (slot * R + r) * 64) + dc);
      } else {
        ml[i] = make_float2(NEG_INF, 0.f);
        ov[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float Mn = fmaxf(M, ml[i].x);
      if (Mn == NEG_INF) continue;
      const float a = ex2f(M - Mn), w = ex2f(ml[i].x - Mn);
      Ls = Ls * a + ml[i].y * w;
      O4.x = O4.x * a + ov[i].x * w; O4.y = O4.y * a + ov[i].y * w;
      O4.z = O4.z * a + ov[i].z * w; O4.w = O4.w * a + ov[i].w * w;
      M = Mn;
    }
  }
  if (PG > 1) {
    float* buf = s_f + tid * 6;
    buf[0] = M; buf[1] = Ls; buf[2] = O4.x; buf[3] = O4.y; buf[4] = O4.z; buf[5] = O4.w;
    __syncthreads();
    if (pg == 0) {
      for (int g = 1; g < PG; g++) {
        const float* ob = s_f + (tid + g * 16) * 6;
        const float Mn = fmaxf(M, ob[0]);
        if (Mn == NEG_INF) continue;
        const float a = ex2f(M - Mn), w = ex2f(ob[0] - Mn);
        Ls = Ls * a + ob[1] * w;
        O4.x = O4.x * a + ob[2] * w; O4.y = O4.y * a + ob[3] * w; O4.z = O4.z * a + ob[4] * w; O4.w = O4.w * a + ob[5] * w;
        M = Mn;
      }
    }
    __syncthreads();
  }
  const float inv = vscale / Ls;
  O4.x *= inv; O4.y *= inv; O4.z *= inv; O4.w *= inv;
  float ss = O4.x * O4.x + O4.y * O4.y + O4.z * O4.z + O4.w * O4.w;
  ss += __shfl_xor_sync(FULLM, ss, 1); ss += __shfl_xor_sync(FULLM, ss, 2);
  ss += __shfl_xor_sync(FULLM, ss, 4); ss += __shfl_xor_sync(FULLM, ss, 8);
  if (pg == 0) {
    const float rstd = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float2 g01 = bf2f(graw.x), g23 = bf2f(graw.y);
    const float o0 = O4.x * rstd / (1.f + __expf(-g01.x));
    const float o1 = O4.y * rstd / (1.f + __expf(-g01.y));
    const float o2 = O4.z * rstd / (1.f + __expf(-g23.x));
    const float o3 = O4.w * rstd / (1.f + __expf(-g23.y));
    __nv_bfloat162 w01 = __floats2bfloat162_rn(o0, o1), w23 = __floats2bfloat162_rn(o2, o3);
    uint2 wv;
    wv.x = *reinterpret_cast<uint32_t*>(&w01); wv.y = *reinterpret_cast<uint32_t*>(&w23);
    *reinterpret_cast<uint2*>(p.out + (t * p.hq + head) * 64 + 4 * dc) = wv;
  }
}

// ------------------------------- the kernel -------------------------------
template <int L, bool WIN>
__global__ void __launch_bounds__(NTHR, 1) fused_attn(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_U[MAXU + 1];
  __shared__ int s_sl[MAXB];
  constexpr int R = 16 * L;
  uint8_t* s_q8 = smem;               // R x 64 B
  uint8_t* ring = smem + R * 64;      // cp.async ring(s); reused as merge/combine scratch
  float* s_f = reinterpret_cast<float*>(ring);
  const uint32_t ring_s = smem_u32(ring);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int HP = p.hkv >> 1;
  const int units = p.B * HP;
  const long long rb = (long long)p.hkv * 64;
  TS(0);

  // Independent loads first: scales, RoPE frequency, lengths; warm L2 with the likely request's qkv rows.
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float invf = p.rope ? __ldg(p.inv_freq + lane) : 0.f;
  if (tid == 0) {
    const int bg = min(p.B - 1, (int)(((long long)blockIdx.x * p.B) / p.G));
    const char* src = reinterpret_cast<const char*>(p.qkv + (long long)bg * L * p.row_elems);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"((unsigned)(L * p.row_elems * 2)) : "memory");
  }
  for (int b = tid; b < p.B; b += NTHR) s_sl[b] = __ldg(p.seq_lens + b);
  __syncthreads();
  TS(1);
  if (warp == 0) {
    const int per = (units + 31) >> 5;
    int sum = 0;
    for (int k = 0; k < per; k++) {
      const int u = lane * per + k;
      if (u < units) {
        const int sl = s_sl[u / HP];
        const int lo = WIN ? max(0, sl - p.window + 1) : 0;
        sum += sl + L - lo;
      }
    }
    int incl = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULLM, incl, o); if (lane >= o) incl += t; }
    int run = incl - sum;
    for (int k = 0; k < per; k++) {
      const int u = lane * per + k;
      if (u < units) {
        s_U[u] = run;
        const int sl = s_sl[u / HP];
        const int lo = WIN ? max(0, sl - p.window + 1) : 0;
        run += sl + L - lo;
      }
    }
    if (lane == 31) s_U[units] = incl;
  }
  __syncthreads();
  const long long T = s_U[units];
  const int G = (int)min((long long)p.G, T);
  const int bid = blockIdx.x;
  if (bid >= G) return;
  const long long S0 = (long long)bid * T / G, S1 = (long long)(bid + 1) * T / G;
  const int u_first = find_unit(s_U, units, S0);
  const float sc = p.sm_scale * kscale * LOG2E;

  for (int u = u_first; u < units && s_U[u] < S1; u++) {
    const int b = u / HP, hp = u - b * HP;
    const int sl = s_sl[b];
    const int lo_b = WIN ? max(0, sl - p.window + 1) : 0;
    const int Uu = s_U[u], nu = s_U[u + 1] - Uu;
    const int ps = lo_b + (int)(max(S0, (long long)Uu) - Uu);
    const int pe = lo_b + (int)(min(S1, (long long)Uu + nu) - Uu);
    const int* pt_b = p.page_table + (long long)b * p.max_pages;
    const long long slot = (long long)u + bid;
    const int hb = hp * 128;

    // ---- page indices for the first tiles (in flight while the queries are prepared)
    int p0[L == 1 ? DEC_D : VER_D - 1];
    int pq[L == 1 ? DEC_PQ : VER_PQ];
    int ntiles, nmine = 0;
    if constexpr (L == 1) {
      ntiles = (pe - ps + 31) >> 5;
      nmine = ntiles > warp ? (ntiles - warp + NWARP - 1) / NWARP : 0;
#pragma unroll
      for (int d = 0; d < DEC_D + DEC_PQ; d++) {
        const int tp = ps + 32 * (warp + NWARP * d) + lane;
        const int v = (d < nmine && tp < pe) ? page_row(pt_b, tp, p.page_shift) : 0;
        if (d < DEC_D) p0[d] = v; else pq[d - DEC_D] = v;
      }
    } else {
      ntiles = (pe - ps + 63) >> 6;
#pragma unroll
      for (int d = 0; d < VER_D - 1 + VER_PQ; d++) {
        const int tp = ps + 64 * d + (tid >> 2);
        const int v = (d < ntiles && tp < pe) ? page_row(pt_b, tp, p.page_shift) : 0;
        if (d < VER_D - 1) p0[d] = v; else pq[d - (VER_D - 1)] = v;
      }
    }

    // ---- new tokens of this unit at positions this CTA owns: normalized (+RoPE) keys and values -> E4M3 cache rows
    {
      const int jb = max(ps, sl) - sl, je = min(pe, sl + L) - sl;  // block tokens [jb, je)
      const int ntask = max(0, je - jb) * 2;
      for (int task = warp; task < ntask; task += NWARP) {
        const int j = jb + (task >> 1), h = task & 1;
        const long long t = (long long)b * L + j;
        const int kvh = 2 * hp + h;
        const __nv_bfloat16* src = p.qkv + t * p.row_elems + 2 * lane;
        float2 kx = bf2f(*reinterpret_cast<const uint32_t*>(src + (p.hq + kvh) * 64));
        const float2 vx = bf2f(*reinterpret_cast<const uint32_t*>(src + (p.hq + p.hkv + kvh) * 64));
        const long long row = p.cache_loc[t];
        kx = rms_rope(kx, sl + j, invf, p.rope);
        const float kinv = 1.f / kscale, vinv = 1.f / vscale;
        *reinterpret_cast<uint16_t*>(p.k_cache + row * rb + kvh * 64 + 2 * lane) = pack2_e4m3(kx.x * kinv, kx.y * kinv);
        *reinterpret_cast<uint16_t*>(p.v_cache + row * rb + kvh * 64 + 2 * lane) = pack2_e4m3(vx.x * vinv, vx.y * vinv);
        __threadfence();   // read back via cp.async.cg (L2) by other warps after the CTA barrier
      }
    }
    // ---- queries: RMSNorm (+RoPE), E4M3 (the qk scale factor is folded into the softmax scale)
    {
      constexpr int RPW = R / NWARP;
      uint32_t raw[RPW];
#pragma unroll
      for (int i = 0; i < RPW; i++) {
        const int r = warp + NWARP * i, j = r >> 4, hl = r & 15;
        raw[i] = *reinterpret_cast<const uint32_t*>(p.qkv + ((long long)b * L + j) * p.row_elems + (16 * hp + hl) * 64 + 2 * lane);
      }
#pragma unroll
      for (int i = 0; i < RPW; i++) {
        const int r = warp + NWARP * i, j = r >> 4;
        const float2 x = rms_rope(bf2f(raw[i]), sl + j, invf, p.rope);
        *reinterpret_cast<uint16_t*>(s_q8 + r * 64 + 2 * lane) = pack2_e4m3(x.x, x.y);
      }
    }
    __syncthreads();
    TS(2);

    if constexpr (L == 1) {
      uint32_t q0[4], q1[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        q0[i] = *reinterpret_cast<const uint32_t*>(s_q8 + gid * 64 + 16 * i + 4 * tig);
        q1[i] = *reinterpret_cast<const uint32_t*>(s_q8 + (8 + gid) * 64 + 16 * i + 4 * tig);
      }
      float o[2][4][4];
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int mt = 0; mt < 4; mt++) o[h][mt][0] = o[h][mt][1] = o[h][mt][2] = o[h][mt][3] = 0.f;
      float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
      const uint32_t wring = ring_s + warp * (DEC_D * DEC_STAGE);
      auto nvalid = [&](int k) -> int { return max(0, min(32, pe - (ps + 32 * (warp + NWARP * k)))); };
#pragma unroll
      for (int d = 0; d < DEC_D; d++) {
        if (d < nmine) dec_issue(wring + d * DEC_STAGE, p0[d], nvalid(d), p.k_cache, p.v_cache, rb, hb, lane);
        cp_commit();
      }
      for (int k = 0; k < nmine; k++) {
        cp_wait<DEC_D - 1>();
        __syncwarp();
        const uint32_t st = wring + (k % DEC_D) * DEC_STAGE;
        dec_compute(o, m, l, q0, q1, st, nvalid(k), sc, lane);
        __syncwarp();
        if (k + DEC_D < nmine) dec_issue(st, pq[0], nvalid(k + DEC_D), p.k_cache, p.v_cache, rb, hb, lane);
        cp_commit();
#pragma unroll
        for (int d = 0; d < DEC_PQ - 1; d++) pq[d] = pq[d + 1];
        {
          const int kk = k + DEC_D + DEC_PQ;
          const int tp = ps + 32 * (warp + NWARP * kk) + lane;
          pq[DEC_PQ - 1] = (kk < nmine && tp < pe) ? page_row(pt_b, tp, p.page_shift) : 0;
        }
      }
      cp_wait<0>();
      TS(3);
      l[0] += __shfl_xor_sync(FULLM, l[0], 1); l[0] += __shfl_xor_sync(FULLM, l[0], 2);
      l[1] += __shfl_xor_sync(FULLM, l[1], 1); l[1] += __shfl_xor_sync(FULLM, l[1], 2);
      __syncthreads();   // all warps done with their rings: reuse as scratch
      float* s_o = s_f;                       // [NWARP][16 heads][64 dims + 4 pad]
      float* s_m = s_f + NWARP * 16 * 68;     // [NWARP][16]
      float* s_l = s_m + NWARP * 16;
      if (tig == 0) {
        s_m[warp * 16 + gid] = m[0]; s_m[warp * 16 + 8 + gid] = m[1];
        s_l[warp * 16 + gid] = l[0]; s_l[warp * 16 + 8 + gid] = l[1];
      }
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
#pragma unroll
          for (int c = 0; c < 4; c++)
            s_o[(warp * 16 + 8 * h + 2 * tig + (c & 1)) * 68 + 16 * mt + 2 * gid + (c >> 1)] = o[h][mt][c];
      __syncthreads();
      {
        const int hl = tid >> 4, dc = tid & 15;
        float M = NEG_INF;
#pragma unroll
        for (int w = 0; w < NWARP; w++) M = fmaxf(M, s_m[w * 16 + hl]);
        float Ls = 0.f;
        float4 O4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int w = 0; w < NWARP; w++) {
          const float mw = s_m[w * 16 + hl];
          const float f = (mw == NEG_INF) ? 0.f : ex2f(mw - M);
          Ls += s_l[w * 16 + hl] * f;
          const float4 ov = *reinterpret_cast<const float4*>(s_o + (w * 16 + hl) * 68 + 4 * dc);
          O4.x += ov.x * f; O4.y += ov.y * f; O4.z += ov.z * f; O4.w += ov.w * f;
        }
        *reinterpret_cast<float4*>(p.part_o + (slot * R + hl) * 64 + 4 * dc) = O4;
        if (dc == 0) p.part_ml[slot * R + hl] = make_float2(M, Ls);
      }
    } else {
      const int h = warp >> 2, mp = (warp >> 1) & 1, th = warp & 1;
      uint32_t qa[2][2][4];
      int lo[4], hi[4];
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        const int jl = 4 * mp + 2 * mt;
        const int rlo = jl * 16 + 8 * h + gid, rhi = rlo + 16;
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
          qa[mt][ks][0] = *reinterpret_cast<const uint32_t*>(s_q8 + rlo * 64 + 32 * ks + 4 * tig);
          qa[mt][ks][1] = *reinterpret_cast<const uint32_t*>(s_q8 + rhi * 64 + 32 * ks + 4 * tig);
          qa[mt][ks][2] = *reinterpret_cast<const uint32_t*>(s_q8 + rlo * 64 + 32 * ks + 16 + 4 * tig);
          qa[mt][ks][3] = *reinterpret_cast<const uint32_t*>(s_q8 + rhi * 64 + 32 * ks + 16 + 4 * tig);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int j = 4 * mp + i;
        lo[i] = WIN ? max(ps, sl + j - p.window + 1) : ps;
        hi[i] = min(pe - 1, sl + j);
      }
      float o[2][4][2][4];
#pragma unroll
      for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int c = 0; c < 4; c++)
#pragma unroll
          for (int e = 0; e < 2; e++) o[mt][c][e][0] = o[mt][c][e][1] = o[mt][c][e][2] = o[mt][c][e][3] = 0.f;
      float m[2][2] = {{NEG_INF, NEG_INF}, {NEG_INF, NEG_INF}}, l[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
      auto nvalid = [&](int k) -> int { return max(0, min(64, pe - (ps + 64 * k))); };
#pragma unroll
      for (int d = 0; d < VER_D - 1; d++) {
        if (d < ntiles) ver_issue(ring_s + d * VER_STAGE, p0[d], nvalid(d), p.k_cache, p.v_cache, rb, hb, tid);
        cp_commit();
      }
      for (int k = 0; k < ntiles; k++) {
        cp_wait<VER_D - 2>();
        __syncthreads();
        {
          const int kn = k + VER_D - 1;
          if (kn < ntiles) ver_issue(ring_s + (kn % VER_D) * VER_STAGE, pq[0], nvalid(kn), p.k_cache, p.v_cache, rb, hb, tid);
          cp_commit();
#pragma unroll
          for (int d = 0; d < VER_PQ - 1; d++) pq[d] = pq[d + 1];
          const int kk = kn + VER_PQ;
          const int tp = ps + 64 * kk + (tid >> 2);
          pq[VER_PQ - 1] = (kk < ntiles && tp < pe) ? page_row(pt_b, tp, p.page_shift) : 0;
        }
        ver_compute(o, m, l, qa, ring_s + (k % VER_D) * VER_STAGE, h, 32 * th, ps + 64 * k + 32 * th, lo, hi, sc, lane);
      }
      cp_wait<0>();
      TS(3);
#pragma unroll
      for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int x = 0; x < 2; x++) {
          l[mt][x] += __shfl_xor_sync(FULLM, l[mt][x], 1); l[mt][x] += __shfl_xor_sync(FULLM, l[mt][x], 2);
        }
      __syncthreads();   // ring free: scratch for merging the two token halves
      float* sc_w = s_f + (warp >> 1) * (32 * 64 + 64);   // per (h, mp): 32 rows x 64 dims, then m[32], l[32]
      if (th == 1) {
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
#pragma unroll
          for (int c = 0; c < 4; c++) {
            const int d0 = 16 * c + 4 * tig;
            *reinterpret_cast<float4*>(sc_w + (mt * 16 + gid) * 64 + d0) =
                make_float4(o[mt][c][0][0], o[mt][c][1][0], o[mt][c][0][1], o[mt][c][1][1]);
            *reinterpret_cast<float4*>(sc_w + (mt * 16 + 8 + gid) * 64 + d0) =
                make_float4(o[mt][c][0][2], o[mt][c][1][2], o[mt][c][0][3], o[mt][c][1][3]);
          }
          if (tig == 0) {
            sc_w[2048 + mt * 16 + gid] = m[mt][0]; sc_w[2048 + mt * 16 + 8 + gid] = m[mt][1];
            sc_w[2080 + mt * 16 + gid] = l[mt][0]; sc_w[2080 + mt * 16 + 8 + gid] = l[mt][1];
          }
        }
      }
      __syncthreads();
      if (th == 0) {
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
#pragma unroll
          for (int x = 0; x < 2; x++) {
            const int rr = mt * 16 + 8 * x + gid;
            const float mo = sc_w[2048 + rr], lo2 = sc_w[2080 + rr];
            const float M = fmaxf(m[mt][x], mo);
            const float fa = (m[mt][x] == NEG_INF) ? 0.f : ex2f(m[mt][x] - M);
            const float fb = (mo == NEG_INF) ? 0.f : ex2f(mo - M);
            const int j = 4 * mp + 2 * mt + x;
            const int prow = j * 16 + 8 * h + gid;
            if (tig == 0) p.part_ml[slot * R + prow] = make_float2(M, l[mt][x] * fa + lo2 * fb);
#pragma unroll
            for (int c = 0; c < 4; c++) {
              const int d0 = 16 * c + 4 * tig;
              const float4 ob = *reinterpret_cast<const float4*>(sc_w + rr * 64 + d0);
              float4 r4;
              r4.x = o[mt][c][0][2 * x] * fa + ob.x * fb;
              r4.y = o[mt][c][1][2 * x] * fa + ob.y * fb;
              r4.z = o[mt][c][0][2 * x + 1] * fa + ob.z * fb;
              r4.w = o[mt][c][1][2 * x + 1] * fa + ob.w * fb;
              *reinterpret_cast<float4*>(p.part_o + (slot * R + prow) * 64 + d0) = r4;
            }
          }
        }
      }
    }
    TS(4);

    // ---- arrive; the last CTAs of the unit merge its partials
    const int c_first = (int)(((long long)(Uu + 1) * G + T - 1) / T) - 1;
    const int c_last = (int)(((long long)(Uu + nu) * G + T - 1) / T) - 1;
    const int P = c_last - c_first + 1;
    const int NS = R / p.rs;
    __syncthreads();
    if (P == 1) {
      __threadfence_block();
      for (int s = 0; s < NS; s++) combine_slice<R>(p, u, b, hp, L, c_first, c_last, s, s_f, vscale);
    } else {
      if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" :: "l"(p.counters + 2 * u) : "memory");
      }
      const long long S_after = (long long)(c_last + 1) * T / G;
      const int E = (c_last - c_first) + (S_after <= (long long)Uu + nu ? 1 : 0);
      const bool elig = (bid < c_last) || (S1 <= (long long)Uu + nu);
      if (E == 0) {
        // the unit's last piece belongs to a CTA that moves on: it cannot be the only arrival (P > 1), so the
        // combine is left to... (cannot happen: CTAs before c_last always end inside the unit)
      } else if (elig) {
        const int k = bid - c_first;
        if (k < NS) {
          if (tid == 0) {
            TS(5);
            while (true) {
              int v;
              asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.counters + 2 * u) : "memory");
              if (v >= P) break;
              __nanosleep(32);
            }
            TS(6);
          }
          __syncthreads();
          for (int s = k; s < NS; s += E) combine_slice<R>(p, u, b, hp, L, c_first, c_last, s, s_f, vscale);
          TS(7);
        }
        __syncthreads();
        if (tid == 0) {
          const int seen = atomicAdd(p.counters + 2 * u + 1, 1);
          if (seen == E - 1) { p.counters[2 * u] = 0; p.counters[2 * u + 1] = 0; }
        }
      }
    }
    __syncthreads();
  }
}

}  // namespace att2v2

void launch_att2_dec(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
            torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
            torch::Tensor counters, int64_t L, int64_t window, int64_t hq, int64_t hkv, int64_t page_size, int64_t G,
            int64_t rs, double sm_scale, int64_t rope, int64_t dbg) {
  att2v2::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.part_o = part_o.data_ptr<float>();
  p.part_ml = reinterpret_cast<float2*>(part_ml.data_ptr<float>());
  p.counters = counters.data_ptr<int>();
  p.dbg = reinterpret_cast<unsigned long long*>(dbg);
  p.B = (int)seq_lens.size(0);
  p.hq = (int)hq; p.hkv = (int)hkv;
  p.max_pages = (int)page_table.size(1);
  int shift = 0; while ((1 << shift) < page_size) shift++;
  p.page_shift = shift;
  p.row_elems = (int)qkv.size(-1);
  p.window = (int)window; p.G = (int)G; p.rs = (int)rs; p.rope = (int)rope;
  p.sm_scale = (float)sm_scale;
  TORCH_CHECK(p.B * (hkv / 2) <= att2v2::MAXU && p.B <= att2v2::MAXB, "too many units");
  const int R = 16 * (int)L;
  const size_t ring = (size_t)att2v2::NWARP * att2v2::DEC_D * att2v2::DEC_STAGE;
  const size_t smem = (size_t)R * 64 + ring;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto go = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    kern<<<(int)G, att2v2::NTHR, smem, stream>>>(p);
  };
  TORCH_CHECK(L == 1 && window == 0, "launch_att2_dec: full-layer decode only");
  go(att2v2::fused_attn<1, false>);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ============================== att-1: latency-first verify kernel ==============================
#include <cuda_fp8.h>
#include <math.h>
#ifndef VL4_SB2
#define VL4_SB2 1
#endif
namespace att1vl {


#define FULLMASK 0xffffffffu  // (att1vl)

struct Params {
  const __nv_bfloat16* qkv;
  const int64_t* cache_loc;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale_p;
  const float* v_scale_p;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_o;
  float* ws_lse;
  int* counters;
    int B, Hq, Hkv, NP, W;
  int max_pages, page_shift;
  int window;
  int S, NCL;
  int use_rope;
  int off32;                 // both K/V caches < 2^32 bytes: 32-bit row offsets (att-4 fast issue path)
  float sm_scale_log2;
  float eps;
};


__device__ __forceinline__ uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t e4m3_lo(uint32_t w) {
  uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t e4m3_hi(uint32_t w) {
  uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t h2pack(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ float rcpf(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t ex2_h2(uint32_t x) { uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y; }
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t y; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y; }
__device__ __forceinline__ float h2sum(uint32_t x) {
  float a, b;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;}\n" : "=f"(a), "=f"(b) : "r"(x));
  return a + b;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float4 h4tof(uint2 h) {
  const __half2 a = *reinterpret_cast<const __half2*>(&h.x), b = *reinterpret_cast<const __half2*>(&h.y);
  const float2 fa = __half22float2(a), fb = __half22float2(b);
  return make_float4(fa.x, fa.y, fb.x, fb.y);
}
__device__ __forceinline__ float4 e4m3x4tof(uint32_t w) { return h4tof(make_uint2(e4m3_lo(w), e4m3_hi(w))); }

// cos/sin of fp32(pos * inv_freq) (the reference's rounding), range-reduced in double
__device__ __forceinline__ void rope_cs(int pos, float inv_f, float& cs, float& sn) {
  const double a = (double)__fmul_rn((float)pos, inv_f);
  const double k = rint(a * 0.15915494309189535);
  const float r = (float)fma(-k, 6.283185307179586, a);
  __sincosf(r, &sn, &cs);
}
__device__ __forceinline__ int lookup_row(const Params& p, int b, int tok) {
  const int pg = __ldg(p.page_table + (size_t)b * p.max_pages + (tok >> p.page_shift));
  return (pg << p.page_shift) | (tok & ((1 << p.page_shift) - 1));
}

// ---- cluster / mbarrier
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async_v4b(uint32_t ra, uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(ra), "r"(x), "r"(y), "r"(z), "r"(w), "r"(rmbar) : "memory");
}
__device__ __forceinline__ void st_async_f32(uint32_t ra, float x, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" :: "r"(ra), "r"(__float_as_uint(x)), "r"(rmbar) : "memory");
}
__device__ __forceinline__ void bulk_s2c(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t mbar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "r"(src), "r"(bytes), "r"(mbar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t a, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t a, int phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(phase) : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ int cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return (int)r; }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

// ---- wgmma
__device__ __forceinline__ uint64_t make_desc(uint32_t addr, uint32_t lbo, uint32_t sbo, int swz) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)((lbo >> 4) & 0x3FFF) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFF) << 32;
  d |= (uint64_t)swz << 62;
  return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void fence_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void fence_u(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// S[64x64] (+)= Q[64 x 32 e4m3] * K[64 keys x 32 e4m3]^T, both from shared memory
__device__ __forceinline__ void wgmma_qkss64(float* d, uint64_t adesc, uint64_t bdesc, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(adesc), "l"(bdesc), "r"(acc));
}
// S[64x64] f16 (+)= Q[64 x 32 e4m3] * K[64 keys x 32 e4m3]^T; d[2j] = (row g, cols 8j+2c4, +1), d[2j+1] = row g+8:
// exactly the f16 A-fragment layout of P for the PV wgmma (k16 step kk = registers 4kk .. 4kk+3)
__device__ __forceinline__ void wgmma_qkss64h(uint32_t* d, uint64_t adesc, uint64_t bdesc, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
    : "l"(adesc), "l"(bdesc), "r"(acc));
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ float h_lo(uint32_t a) { float r; asm("{.reg .f16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, l;}" : "=f"(r) : "r"(a)); return r; }
__device__ __forceinline__ float h_hi(uint32_t a) { float r; asm("{.reg .f16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, h;}" : "=f"(r) : "r"(a)); return r; }
// O[64x64] += P[64 x 16 f16, registers] * V[16 keys x 64 f16, MN-major smem]
__device__ __forceinline__ void wgmma_pv(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}

__device__ __forceinline__ void vl_ldsm_t4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void vl_stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// O[64x72] += P[64 x 32 e4m3, registers] * V^T[72 rows (64 dims + 8 ones rows) x 32 keys e4m3, K-major smem]
__device__ __forceinline__ void wgmma_pv8n72(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
    " {%36,%37,%38,%39}, %40, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}

// ===================================================================================================
// Shared memory layout
// ===================================================================================================
template <int NST, int C>
struct VL {
  static constexpr int KN = 64;
  static constexpr int ROWS = 128;
  static constexpr int RPO = (ROWS + C - 1) / C; // most rows a cluster rank finalizes (rank r: rows [128r/C, 128(r+1)/C))
  static constexpr int SLOT = KN * 256;          // K (64 x 128 B, 128B swizzle) | V raw (same)
  static constexpr int VTH = 72 * 128;           // V^T of one head: 64 dims + 8 ones rows, 128-B rows (keys 0..63 used,
                                                 // permuted to the P A-register order), 128B swizzle
  static constexpr int VTS = 2 * VTH;            // V^T buffer (both heads)
  static constexpr int NVT = 3;                  // V^T buffers: cache tile ot uses ot % 3
  static constexpr int OFF_VT = NST * SLOT;
  static constexpr int OFF_NEWT = OFF_VT + NVT * VTS;     // the block's new keys as one more tile: K (64 x 128 B)
  static constexpr int OFF_NEWVT = OFF_NEWT + KN * 128;   // and its V^T (keys 0..7 valid)
  static constexpr int OFF_QT = OFF_NEWVT + VTS;          // [2 heads][64 rows x 64 B] FP8 Q, 64B swizzle
  static constexpr int REC = 144;                       // partial row record: f16 O (permuted, 128 B) | lse | pad
  static constexpr int OFF_RECV = OFF_QT + 2 * 4096;     // [C src][rows of this rank][REC] partials pushed by the cluster
  static constexpr int OFF_GATE = OFF_RECV + C * RPO * REC; // [RPO][128 B] gate
  static constexpr int OFF_NEW = OFF_GATE + RPO * 128;   // [8 tokens][K 128 B | V 128 B] FP8
  static constexpr int OFF_ROPE = OFF_NEW + 8 * 256;     // [8 tokens][32] (cos, sin)
  static constexpr int OFF_BAR = OFF_ROPE + 8 * 32 * 8;  // full[NST], kvempty[NST], vready[NVT], vtempty[NVT], recv
  static constexpr int OFF_FLAG = OFF_BAR + (2 * NST + 2 * NVT + 1) * 8;
  static constexpr int OFF_PT = OFF_FLAG + 16;                // page entries of the producer's current batch
  static constexpr int PTB = 1024;                            // keys per batch (16 tiles)
  static constexpr int TOTAL = OFF_PT + (PTB + 16) * 4;
};

// ===================================================================================================
// The kernel. Rows: r = 16 * token + 8 * h + head-in-group (token-major); warpgroup h's wgmma row m = 8 * token + qh.
// ===================================================================================================
template <int NST, int C, bool SL>
__global__ void __launch_bounds__(384, 1) vl_kernel(const Params p) {
  using Y = VL<NST, C>;
  constexpr int L = 8, KN = 64, ROWS = 128, RPO = Y::RPO, SLOT = Y::SLOT;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sbase = smem_u32(smem);
  constexpr int NVT = Y::NVT, VTH = Y::VTH, VTS = Y::VTS;
  const uint32_t bar_full = sbase + Y::OFF_BAR, bar_kvempty = bar_full + 8 * NST, bar_vready = bar_full + 16 * NST;
  const uint32_t bar_vtempty = bar_vready + 8 * NVT, bar_recv = bar_vready + 16 * NVT;
  uint8_t* gate_s = smem + Y::OFF_GATE;
  uint8_t* newkv = smem + Y::OFF_NEW;
  float2* s_rope = reinterpret_cast<float2*>(smem + Y::OFF_ROPE);
  int* flag = reinterpret_cast<int*>(smem + Y::OFF_FLAG);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr bool FULLOK = !SL && (C == 2 || C == 4 || C == 8);   // full-layer instances (sliding: SL, plans (C, C, 1))
  const int S = FULLOK ? p.S : C;                          // sliding plans are (C, C, 1)
  const bool slide = !FULLOK || (p.window != 0);
  const int vr = blockIdx.x / S, chunk = blockIdx.x - vr * S;
  const int b = vr / p.NP, hp = vr - b * p.NP;
  const int cl = chunk / C;
  const int crank = (C > 1) ? cluster_rank() : 0;
  const int row0 = (crank * ROWS) / C, nrow = ((crank + 1) * ROWS) / C - row0;   // this rank's rows
  const size_t rowstride = (size_t)p.Hkv * 64;
  const __nv_bfloat16* qkv_b = p.qkv + (size_t)b * L * p.W;

  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NST; ++i) { mbar_init(bar_full + 8 * i, 64); mbar_init(bar_kvempty + 8 * i, 10); }
#pragma unroll
    for (int i = 0; i < NVT; ++i) { mbar_init(bar_vready + 8 * i, 2); mbar_init(bar_vtempty + 8 * i, 8); }
    mbar_init(bar_recv, 1);
    mbar_expect_tx(bar_recv, (uint32_t)(C * nrow * Y::REC));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const int seq = __ldg(p.seq_lens + b);
  __syncthreads();
  // relaxed: fence.mbarrier_init.release.cluster above already publishes the mbarrier inits (CUTLASS's pattern); the
  // .release form compiles to MEMBAR.ALL.GPU and stalls behind the in-flight seq_lens load (att-5's finding)
  if (C > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

  // ---- cached key range of this chunk: tiles of 64 keys from the window start
  // sliding: tiles from the window start (needs seq). full: tiles over every position the page table can hold (a
  // shape), so a chunk's page entries can be fetched before seq arrives; tiles past seq are skipped.
  const int kmax = p.max_pages << p.page_shift;
  const int k_lo = slide ? max(0, seq - p.window + 1) : 0;
  const int n_t = slide ? (seq - k_lo + KN - 1) / KN : (kmax + KN - 1) / KN;
  // the block's 8 new keys: small clusters (C <= 6) append them as one more tile of the last chunk (processed first);
  // larger clusters let cluster 0's owners add them to their rows during the merge (cheap with <= 16 rows each)
  constexpr bool NEWT = true;   // att-4: the new keys as one more tile beats the owners' merge path at every C
  // sliding: the new-key tile (+ its prep) weighs 2 tiles of the last chunk when that does not grow the largest regular
  // chunk (chunk sizes are q or q + 1 for T = q S + r; the regular chunks hold r - 1 of the q + 1s): C = 6 yes, 8 / 4 no
  const int T1n = n_t + 1, T2n = n_t + 2;
  const bool w2 = slide && (T2n / S + ((T2n % S) >= 2 ? 1 : 0)) <= (T1n / S + ((T1n % S) >= 2 ? 1 : 0));
  const int T = n_t + (NEWT ? (w2 ? 2 : 1) : 0);
  const int t_lo = (chunk * T) / S, t_hi = ((chunk + 1) * T) / S;
  const int r_lo = k_lo + t_lo * KN;
  const int r_hi_s = min(slide ? seq : kmax, k_lo + t_hi * KN);   // end of this chunk's cached range (full: static)
  const int r_hi = min(r_hi_s, seq);
  const bool has_new = NEWT && (t_hi == T) && (t_hi > t_lo);
  const bool new_here = !NEWT && (cl == 0);          // owners of cluster 0 merge the new keys
  const bool writes_cache = NEWT ? has_new : (chunk == 0);
  const int my_old = max(0, min(min(t_hi, n_t) - t_lo, (r_hi - r_lo + KN - 1) / KN));   // tiles gathered from the cache
  const int my_t = my_old + (has_new ? 1 : 0);
  const int nf = has_new ? 1 : 0;                 // the new-key tile is processed first (while the cache tiles load)

  if (warp < 8) {   // consumers first in the source, the producer in the else branch (SASS layout experiment)

  // ================= consumers (256 threads)
  const int h = __shfl_sync(FULLMASK, warp >> 2, 0);   // warp-uniform: wgmma descriptors stay in uniform registers
  const int w = warp & 3, wt = tid & 127;
  const int g = lane >> 2, c4 = lane & 3;
  const float kscale = __ldg(p.k_scale_p), vscale = __ldg(p.v_scale_p);
  // query half-row of this thread: qr = tid >> 1 = 16 * token + head-in-pair, dims 32 * part ..
  const int qr = tid >> 1, part = tid & 1;
  const int qj = qr >> 4, qhl = qr & 15;
  uint4 qraw[4];
  {
    const uint4* src = reinterpret_cast<const uint4*>(qkv_b + (size_t)qj * p.W + (16 * hp + qhl) * 64 + 32 * part);
#pragma unroll
    for (int i = 0; i < 4; ++i) qraw[i] = __ldg(src + i);
  }
  const float my_freq = p.use_rope ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  // new keys/values: token nj = tid >> 5, kind (0 K, 1 V), head e, 8-dim chunk q8
  const bool do_new = has_new || new_here || writes_cache;
  const int nj = tid >> 5, nkind = (tid >> 4) & 1, ne = (tid >> 3) & 1, nq8 = tid & 7;
  const uint4 nraw = __ldg(reinterpret_cast<const uint4*>(qkv_b + (size_t)nj * p.W + (p.Hq + nkind * p.Hkv + 2 * hp + ne) * 64 + 8 * nq8));
  const int64_t new_loc = __ldg(p.cache_loc + (size_t)b * L + nj);
  if (has_new) {   // rows 8..63 of the new-key K tile and the dims rows of its V^T (both heads) are zero
    for (int i = tid; i < 56 * 8; i += 256)
      sts128(sbase + Y::OFF_NEWT + (8 + (i >> 3)) * 128 + ((i & 7) << 4), make_uint4(0, 0, 0, 0));
    for (int i = tid; i < 2 * 64 * 8; i += 256)
      sts128(sbase + Y::OFF_NEWVT + (i >> 9) * VTH + ((i >> 3) & 63) * 128 + ((i & 7) << 4), make_uint4(0, 0, 0, 0));
  }
  // ones rows 64..71 of every V^T buffer (E4M3 1.0 = 0x38): the PV wgmma's columns 64..71 are the row sums of P
  for (int i = tid; i < (NVT + 1) * 2 * 8 * 8; i += 256) {
    const int buf = i >> 7, hh = (i >> 6) & 1, rr = 64 + ((i >> 3) & 7), ch = i & 7;
    const uint32_t vb = (buf < NVT) ? sbase + Y::OFF_VT + buf * VTS : sbase + Y::OFF_NEWVT;
    sts128(vb + hh * VTH + rr * 128 + (ch << 4), make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
  }
  // gate rows of the rows this CTA finalizes
  for (int i = tid; i < nrow * 8; i += 256) {
    const int rl = i >> 3, ch = i & 7, row = row0 + rl;
    const __nv_bfloat16* src = qkv_b + (size_t)(row >> 4) * p.W + (size_t)(p.Hq + 2 * p.Hkv) * 64 + (16 * hp + (row & 15)) * 64 + ch * 8;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(gate_s + rl * 128 + ch * 16)), "l"(src) : "memory");
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  if (p.use_rope) {
    float cs, sn;
    rope_cs(seq + (tid >> 5), my_freq, cs, sn);
    s_rope[tid] = make_float2(cs, sn);
  }
  bar_sync(1, 256);

  // ---- queries: RMSNorm, RoPE, FP8 -> Q tile of KV head qhl >> 3 (row m = 8 * token + qh)
  {
    float x[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t wv[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) { x[8 * i + 2 * k] = bf_lo(wv[k]); x[8 * i + 2 * k + 1] = bf_hi(wv[k]); }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(FULLMASK, ss, 1);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
    for (int i = 0; i < 32; ++i) x[i] *= rs;
    if (p.use_rope) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float2 cs = s_rope[qj * 32 + 16 * part + i];
        const float a = x[2 * i], bb = x[2 * i + 1];
        x[2 * i] = a * cs.x - bb * cs.y;
        x[2 * i + 1] = a * cs.y + bb * cs.x;
      }
    }
    uint32_t q8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q8[i] = pack_fp8x4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
    const int m = 8 * qj + (qhl & 7);
    const uint32_t qrow = sbase + Y::OFF_QT + (qhl >> 3) * 4096 + (m >> 3) * 512 + (m & 7) * 64;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int k = 2 * part + i;
      sts128(qrow + ((k ^ ((m >> 1) & 3)) << 4), make_uint4(q8[4 * i], q8[4 * i + 1], q8[4 * i + 2], q8[4 * i + 3]));
    }
  }
  // ---- the block's new keys (RMSNorm + RoPE) / values -> FP8 (smem for the owners' merge; chunk 0 stores them)
  if (do_new) {
    float x[8];
    const uint32_t wv[4] = {nraw.x, nraw.y, nraw.z, nraw.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) { x[2 * k] = bf_lo(wv[k]); x[2 * k + 1] = bf_hi(wv[k]); }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(FULLMASK, ss, 1);
    ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4);
    float sc = 1.f / vscale;
    if (nkind == 0) {
      const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= rs;
      if (p.use_rope) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 cs = s_rope[nj * 32 + 4 * nq8 + i];
          const float a = x[2 * i], bb = x[2 * i + 1];
          x[2 * i] = a * cs.x - bb * cs.y;
          x[2 * i + 1] = a * cs.y + bb * cs.x;
        }
      }
      sc = 1.f / kscale;
    }
    const uint32_t w0 = pack_fp8x4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
    const uint32_t w1 = pack_fp8x4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
    *reinterpret_cast<uint2*>(newkv + nj * 256 + nkind * 128 + ne * 64 + 8 * nq8) = make_uint2(w0, w1);
    // row nj of the new-key tile: K (FP8, 128B swizzle, both heads in one row); its V^T is built after the barrier
    if (has_new && nkind == 0) {
      const int ch = 4 * ne + (nq8 >> 1);
      asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" :: "r"(sbase + Y::OFF_NEWT + nj * 128 + ((ch ^ (nj & 7)) << 4) + 8 * (nq8 & 1)), "r"(w0), "r"(w1) : "memory");
    }
    if (writes_cache) {
      uint8_t* dst = (nkind ? p.v_cache : p.k_cache) + (size_t)new_loc * rowstride + hp * 128 + ne * 64 + 8 * nq8;
      *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
    }
  }
  fence_async_smem();
  bar_sync(1, 256);

  if (has_new) {   // V^T of the new-key tile (own head): dim row d gets keys 0..7 at bytes 0,1,4,5,8,9,12,13 of its chunk 0
    const int d = tid & 127;
    if (d < 64) {
      const uint8_t* src = newkv + 128 + h * 64 + d;
      uint32_t bv[8];
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) bv[jj] = src[jj * 256];
      sts128(sbase + Y::OFF_NEWVT + h * VTH + d * 128 + ((d & 7) << 4),
             make_uint4(bv[0] | (bv[1] << 8), bv[2] | (bv[3] << 8), bv[4] | (bv[5] << 8), bv[6] | (bv[7] << 8)));
    }
    fence_async_smem();
    bar_sync(2 + h, 128);
  }

  // ================= main loop (warpgroup h = KV head h): QK(t+1) || O rescale, PV(t) || softmax(t+1)
  float o[36];          // O (64 cols) | row sums of P (cols 64..71 from the ones rows of V^T): l_a = o[32], l_b = o[34]
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float m_a = -1e30f, m_b = -1e30f;   // rows token 2w (a), 2w+1 (b)
  const float sl2 = p.sm_scale_log2 * kscale;
  const int lo0 = slide ? (seq - p.window + 1) : -(1 << 30);
  const uint32_t qt_h = sbase + Y::OFF_QT + h * 4096;
  const uint64_t qd0 = make_desc(qt_h, 16, 512, 2), qd1 = make_desc(qt_h + 32, 16, 512, 2);
  uint32_t s[16];       // f16x2 scores (QK with an f16 accumulator): s[2j] = (row a, keys 8j + 2c4, +1), s[2j+1] = row b
  uint32_t pa[2][4], pb[2][4];   // P as E4M3 codes in the FP8 A-fragment order (32-key block kk)
  const uint32_t sl2h = h2pack(sl2, sl2);
  const uint32_t sl8h = h2pack(8.f * sl2, 8.f * sl2);
  float ala = 1.f, alb = 1.f;
  // ptxas treats a register-A operand as dead once its wgmma is issued; a real read after the retiring wait keeps
  // P live until then, so the next softmax's P is never allocated to the in-flight registers (C7513)
  uint32_t keep = 0;
  auto keep_pa = [&]() {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) keep ^= (pa[kk][0] ^ pa[kk][1]) ^ (pa[kk][2] ^ pa[kk][3]);
  };
  // wgmma descriptors of a stage are all defined before its wgmma.fence and kept live until the wait that retires
  // it (keep_desc), so ptxas never redefines a descriptor register of an in-flight wgmma (C7513)
  // descriptors: bases hoisted out of the loop, per stage only constant adds to the address field (as att-2 does);
  // computing them from scratch per wgmma made ptxas redefine the descriptor registers of in-flight wgmmas (C7513)
  const uint64_t kdesc0 = make_desc(sbase + 64 * h, 16, 1024, 1);
  const uint64_t vdesc0 = make_desc(sbase + Y::OFF_VT + h * VTH, 16, 1024, 1);
  uint64_t kd0 = 0, kd1 = 0, vd[2] = {0, 0};
  const uint64_t kdescn = make_desc(sbase + Y::OFF_NEWT + 64 * h, 16, 1024, 1);
  const uint64_t vdescn = make_desc(sbase + Y::OFF_NEWVT + h * VTH, 16, 1024, 1);
  // local tile t: t < nf is the new-key tile, otherwise cache tile ot = t - nf in ring slot ot % NST
  auto issue_qk = [&](int t) {
    const int ot = t - nf;
    kd0 = (t < nf) ? kdescn : kdesc0 + (uint64_t)((ot % NST) * (SLOT >> 4));
    kd1 = kd0 + 2;
    fence_u<16>(s);
    fence_f<36>(o);
    wg_fence();
    wgmma_qkss64h(s, qd0, kd0, 0);
    wgmma_qkss64h(s, qd1, kd1, 1);
    wg_commit();
    fence_f<36>(o);
  };
  // online softmax of tile t in packed f16: running max/sum (f32), alpha for O, P = 2^(x - m + 8) as f16x2 into pb
  // (the f16 accumulator layout is the PV A-fragment layout, so the exps land in pb with no conversion)
  auto softmax = [&](int t) {
    const bool nt = (t < nf);                         // the new-key tile: positions seq .. seq + 7, causal
    const int t0 = nt ? seq : r_lo + (t - nf) * KN;
    const int tend = nt ? seq + L : r_hi;
    if (nt || (t0 + KN > tend) || (t0 < lo0 + L - 1)) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          uint32_t km = 0;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int pos = t0 + 8 * j + 2 * c4 + hh;
            const int jq = 2 * w + e2;
            if (pos < tend && pos >= lo0 + jq && pos <= seq + jq) km |= 0xffffu << (16 * hh);
          }
          s[2 * j + e2] = (s[2 * j + e2] & km) | (0xfc00fc00u & ~km);
        }
    }
    const uint32_t xa = hmax2(hmax2(hmax2(s[0], s[2]), hmax2(s[4], s[6])), hmax2(hmax2(s[8], s[10]), hmax2(s[12], s[14])));
    const uint32_t xb = hmax2(hmax2(hmax2(s[1], s[3]), hmax2(s[5], s[7])), hmax2(hmax2(s[9], s[11]), hmax2(s[13], s[15])));
    uint32_t mm = hmax2(__byte_perm(xa, xb, 0x5410), __byte_perm(xa, xb, 0x7632));   // (row a max, row b max)
    mm = hmax2(mm, __shfl_xor_sync(FULLMASK, mm, 1));
    mm = hmax2(mm, __shfl_xor_sync(FULLMASK, mm, 2));
    // (att-4, after att-5's MUFU-free FP8 softmax) P = 2^(x sl2 - m + 8) as E4M3 codes: code = round(8 (x sl2 - m) + 120)
    // in one fma.rn.f16x2 into [1280, 1400] (unit f16 spacing there: the low byte of 1280 + code IS the code), clamped
    // at 1280 (code 0), byte-packed and widened back to f16 (cvt e4m3x2 -> f16x2): P at FP8 precision with a
    // piecewise-linear 2^x inside each octave, no MUFU. The running max is kept on a 1/8 grid so the f16 offset
    // 1400 - 8m is exact (and alpha matches the codes exactly).
    const float mna = fmaxf(m_a, ceilf(h_lo(mm) * sl2 * 8.f) * 0.125f), mnb = fmaxf(m_b, ceilf(h_hi(mm) * sl2 * 8.f) * 0.125f);
    ala = ex2f(m_a - mna); alb = ex2f(m_b - mnb);
    m_a = mna; m_b = mnb;
    const float oa = fminf(1400.f - 8.f * mna, 30000.f), ob = fminf(1400.f - 8.f * mnb, 30000.f);   // rows with no key yet
    const uint32_t oa2 = h2pack(oa, oa), ob2 = h2pack(ob, ob);
    uint32_t tc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) tc[i] = hmax2(hfma2(s[i], sl8h, (i & 1) ? ob2 : oa2), 0x65006500u);   // (code + 1280) x 2
    // FP8 A fragment of the 32-key block kk: register 0 = row a, keys (positions) 4 c4 .. +3 = S columns
    // {2c4, 2c4+1} of j = 4kk and of j = 4kk+1; register 1 = row b; registers 2/3 = the same for j = 4kk+2, 4kk+3
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      pb[kk][0] = __byte_perm(tc[8 * kk], tc[8 * kk + 2], 0x6420);
      pb[kk][1] = __byte_perm(tc[8 * kk + 1], tc[8 * kk + 3], 0x6420);
      pb[kk][2] = __byte_perm(tc[8 * kk + 4], tc[8 * kk + 6], 0x6420);
      pb[kk][3] = __byte_perm(tc[8 * kk + 5], tc[8 * kk + 7], 0x6420);
    }
  };

  auto issue_pv = [&](int t) {
    const uint64_t vd0 = (t < nf) ? vdescn : vdesc0 + (uint64_t)(((t - nf) % NVT) * (VTS >> 4));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) vd[kk] = vd0 + (uint64_t)(kk * 2);   // 32 keys = 32 B per V^T row
    fence_f<36>(o);
    fence_u<8>(&pa[0][0]);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
      wgmma_pv8n72(o, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], vd[kk]);
    wg_commit();
  };
  auto rescale_o = [&]() {
#pragma unroll
    for (int j = 0; j < 9; ++j) { o[4 * j] *= ala; o[4 * j + 1] *= ala; o[4 * j + 2] *= alb; o[4 * j + 3] *= alb; }
  };
  auto copy_p = [&]() {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int i = 0; i < 4; ++i) pa[kk][i] = pb[kk][i];
  };

  if (my_t > 0) {
    if (nf == 0) mbar_wait(bar_full, 0);
    issue_qk(0);
    wg_wait<0>();
    fence_u<16>(s);
    __syncwarp();
    if (lane == 0 && nf == 0) mbar_arrive(bar_kvempty);   // K of cache tile 0 is consumed
    softmax(0);
    copy_p();
  }
  // steady state (nothing in flight across iterations): wait barriers, QK(t+1) || O rescale, PV(t) || softmax(t+1)
  int t = 0;
  for (; t + 1 < my_t; ++t) {
    const int ot = t - nf, on = t + 1 - nf;           // cache-tile indices of tiles t and t + 1 (t + 1 is one)
    const int vb = (ot >= 0) ? ot % NVT : 0;
    mbar_wait(bar_full + 8 * (on % NST), (on / NST) & 1);
    if (ot >= 0) mbar_wait(bar_vready + 8 * vb, (ot / NVT) & 1);
    rescale_o();
    issue_qk(t + 1);
    issue_pv(t);
    wg_wait<1>();
    fence_u<16>(s);
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_kvempty + 8 * (on % NST));   // K of tile t + 1 is consumed: its ring slot is free
    softmax(t + 1);
    wg_wait<0>();
    fence_f<36>(o);
    fence_u<8>(&pa[0][0]);
    keep_pa();
    __syncwarp();
    if (lane == 0 && ot >= 0) mbar_arrive(bar_vtempty + 8 * vb);   // PV(t) retired: its V^T buffer is free
    copy_p();
  }
  if (my_t > 0) {
    if (t >= nf) mbar_wait(bar_vready + 8 * ((t - nf) % NVT), ((t - nf) / NVT) & 1);
    rescale_o();
    issue_pv(t);
    wg_wait<0>();
    fence_f<36>(o);
    fence_u<8>(&pa[0][0]);
    keep_pa();
  }
  if (keep == 0x9e3779b9u) flag[1 + (tid & 1)] = (int)keep;   // practically never; keeps the reads alive

  // ---- partial rows (normalized f16, columns permuted: lane c4's 16 values at bytes 32 c4 .., then the lse) are
  // staged per owner in the (now free) ring, then each owner's block goes over with one bulk copy (one complete_tx)
  {
    const float l_a = o[32], l_b = o[34];     // full row sums (every key of every tile), from the ones rows
    const float ia = l_a > 0.f ? rcpf(l_a) : 0.f, ib = l_b > 0.f ? rcpf(l_b) : 0.f;
    uint32_t pk[2][8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      pk[0][j] = h2pack(o[4 * j] * ia, o[4 * j + 1] * ia);
      pk[1][j] = h2pack(o[4 * j + 2] * ib, o[4 * j + 3] * ib);
    }
    // p was computed as 2^(x - m + 8): lse = m + log2(l) - 8
    const float lse_a = l_a > 0.f ? m_a + __log2f(l_a) - 8.f : -INFINITY;
    const float lse_b = l_b > 0.f ? m_b + __log2f(l_b) - 8.f : -INFINITY;
    bar_sync(1, 256);                         // both warpgroups are done with the ring
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int row = (2 * w + e) * 16 + 8 * h + g;   // owner = row / RPO; staging is owner-major = row-major
      const uint32_t dst = sbase + row * Y::REC + c4 * 32;
      sts128(dst, make_uint4(pk[e][0], pk[e][1], pk[e][2], pk[e][3]));
      sts128(dst + 16, make_uint4(pk[e][4], pk[e][5], pk[e][6], pk[e][7]));
      if (c4 == 0) asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(sbase + row * Y::REC + 128), "f"(e ? lse_b : lse_a) : "memory");
    }
    fence_async_smem();
    bar_sync(1, 256);
    if (C > 1) cluster_wait();
    if (tid < C) {
      const int owner = tid;
      const int olo = (owner * ROWS) / C, orows = ((owner + 1) * ROWS) / C - olo;   // the owner's rows
      const uint32_t src_a = sbase + olo * Y::REC;
      uint32_t dst_a = sbase + Y::OFF_RECV + crank * orows * Y::REC, mb = bar_recv;
      if (C > 1) { dst_a = mapa_u32(dst_a, owner); mb = mapa_u32(bar_recv, owner); }
      bulk_s2c(dst_a, src_a, orows * Y::REC, mb);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }

  // ================= owner: merge the cluster's partials (+ the new keys in cluster 0), finalize
  const int ITEMS = nrow * 16;                    // (row, 4-dim quad)
  constexpr bool GM = FULLOK;                     // plans with NCL > 1 (full layers) only use these sizes
  constexpr int MAXI = RPO * 16;
  constexpr int TPI = MAXI >= 256 ? 1 : 256 / MAXI;      // only C = 16 (8 rows per rank) splits an item's sources
  constexpr int IPT = MAXI >= 256 ? (MAXI + 255) / 256 : 1;   // items per thread (the last pass may be partial)
  float* comb = reinterpret_cast<float*>(smem + 32768);   // aliases the ring, past the staging area
  const uint8_t* recv = smem + Y::OFF_RECV;
  cp_wait_all();   // gate rows (each thread's own copies; the barrier below publishes them)
  bar_sync(1, 256);

  auto gate_sig = [&](int rl, int dq) -> float4 {   // sigmoid of the 4 gate values of item (rl, dq)
    const uint2 gr = *reinterpret_cast<const uint2*>(gate_s + rl * 128 + dq * 8);
    return make_float4(rcpf(1.f + __expf(-bf_lo(gr.x))), rcpf(1.f + __expf(-bf_hi(gr.x))),
                       rcpf(1.f + __expf(-bf_lo(gr.y))), rcpf(1.f + __expf(-bf_hi(gr.y))));
  };
  auto finalize_s = [&](float4 acc, int rl, int dq, bool act, float4 sg) {
    acc.x *= vscale; acc.y *= vscale; acc.z *= vscale; acc.w *= vscale;
    float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    if (act) {
      const int row = row0 + rl;
      const int jq = row >> 4;
      const int head = 16 * hp + (row & 15);
      const size_t tok = (size_t)b * L + jq;
      __nv_bfloat162 o01 = __floats2bfloat162_rn(acc.x * rs * sg.x, acc.y * rs * sg.y), o23 = __floats2bfloat162_rn(acc.z * rs * sg.z, acc.w * rs * sg.w);
      uint2 ov;
      ov.x = *reinterpret_cast<uint32_t*>(&o01);
      ov.y = *reinterpret_cast<uint32_t*>(&o23);
      *reinterpret_cast<uint2*>(p.out + tok * (size_t)p.Hq * 64 + head * 64 + 4 * dq) = ov;
    }
  };
  auto finalize = [&](float4 acc, int rl, int dq, bool act) {
    acc.x *= vscale; acc.y *= vscale; acc.z *= vscale; acc.w *= vscale;
    float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    if (act) {
      const int row = row0 + rl;
      const int jq = row >> 4;
      const int head = 16 * hp + (row & 15);
      const size_t tok = (size_t)b * L + jq;
      const uint2 gr = *reinterpret_cast<const uint2*>(gate_s + rl * 128 + dq * 8);
      const float y0 = acc.x * rs * rcpf(1.f + __expf(-bf_lo(gr.x))), y1 = acc.y * rs * rcpf(1.f + __expf(-bf_hi(gr.x)));
      const float y2 = acc.z * rs * rcpf(1.f + __expf(-bf_lo(gr.y))), y3 = acc.w * rs * rcpf(1.f + __expf(-bf_hi(gr.y)));
      __nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1), o23 = __floats2bfloat162_rn(y2, y3);
      uint2 ov;
      ov.x = *reinterpret_cast<uint32_t*>(&o01);
      ov.y = *reinterpret_cast<uint32_t*>(&o23);
      *reinterpret_cast<uint2*>(p.out + tok * (size_t)p.Hq * 64 + head * 64 + 4 * dq) = ov;
    }
  };

  if constexpr (!(SL && C >= 4 && C <= 8)) {
  // new keys' contribution (normalized partial over each row's causal new keys, cluster 0 only), for every item of
  // this thread, while the partials are in flight
  float nMs[IPT];
  float4 nAs[IPT], sgs[IPT];
#pragma unroll
  for (int it = 0; it < IPT; ++it) {
    const int t = it * 256 + tid;
    const int item = (TPI > 1) ? t % ITEMS : (t < ITEMS ? t : 0);
    const int rl = item >> 4, dq = item & 15;
    const int row = row0 + rl;
    sgs[it] = gate_sig(rl, dq);
    float nM = -INFINITY;
    float4 nA = make_float4(0.f, 0.f, 0.f, 0.f);
    if (new_here) {
      const int jq = row >> 4;
      const int hl = row & 15, e = hl >> 3;
      const uint2 qrw = *reinterpret_cast<const uint2*>(qkv_b + (size_t)jq * p.W + (16 * hp + hl) * 64 + 4 * dq);
      float q0 = bf_lo(qrw.x), q1 = bf_hi(qrw.x), q2 = bf_lo(qrw.y), q3 = bf_hi(qrw.y);
      float ss = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
      const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
      q0 *= r; q1 *= r; q2 *= r; q3 *= r;
      if (p.use_rope) {
        const float2 cs0 = s_rope[jq * 32 + 2 * dq], cs1 = s_rope[jq * 32 + 2 * dq + 1];
        const float a0 = q0 * cs0.x - q1 * cs0.y, a1 = q0 * cs0.y + q1 * cs0.x;
        const float a2 = q2 * cs1.x - q3 * cs1.y, a3 = q2 * cs1.y + q3 * cs1.x;
        q0 = a0; q1 = a1; q2 = a2; q3 = a3;
      }
      // the reference rounds the normalized query to FP8 before the product
      {
        const uint32_t q8 = pack_fp8x4(q0, q1, q2, q3);
        const float4 qf = e4m3x4tof(q8);
        q0 = qf.x; q1 = qf.y; q2 = qf.z; q3 = qf.w;
      }
      float xs[L];
#pragma unroll
      for (int j = 0; j < L; ++j) {
        const float4 kf = e4m3x4tof(*reinterpret_cast<const uint32_t*>(newkv + j * 256 + e * 64 + 4 * dq));
        float d = q0 * kf.x + q1 * kf.y + q2 * kf.z + q3 * kf.w;
        d += __shfl_xor_sync(FULLMASK, d, 1); d += __shfl_xor_sync(FULLMASK, d, 2);
        d += __shfl_xor_sync(FULLMASK, d, 4); d += __shfl_xor_sync(FULLMASK, d, 8);
        xs[j] = (j <= jq) ? d * sl2 : -INFINITY;
        nM = fmaxf(nM, xs[j]);
      }
      float nW = 0.f;
#pragma unroll
      for (int j = 0; j < L; ++j) {
        if (j <= jq) {
          const float pj = ex2f(xs[j] - nM);
          nW += pj;
          const float4 vfv = e4m3x4tof(*reinterpret_cast<const uint32_t*>(newkv + j * 256 + 128 + e * 64 + 4 * dq));
          nA.x = fmaf(pj, vfv.x, nA.x); nA.y = fmaf(pj, vfv.y, nA.y); nA.z = fmaf(pj, vfv.z, nA.z); nA.w = fmaf(pj, vfv.w, nA.w);
        }
      }
      nM = nM + __log2f(nW);
      const float inv = rcpf(nW);
      nA.x *= inv; nA.y *= inv; nA.z *= inv; nA.w *= inv;
    }
    nMs[it] = nM; nAs[it] = nA;
  }
  mbar_wait(bar_recv, 0);
#pragma unroll
  for (int it = 0; it < IPT; ++it) {
    const int t = it * 256 + tid;
    const bool act_i = (TPI > 1) || t < ITEMS;       // inactive passes compute row 0 and store nothing
    const int item = (TPI > 1) ? t % ITEMS : (act_i ? t : 0), sub = (TPI > 1) ? t / ITEMS : 0;
    const int rl = item >> 4, dq = item & 15;
    const int row = row0 + rl;
    float nM = -INFINITY;
    float4 nA = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < IPT; ++k) if (k == it) { nM = nMs[k]; nA = nAs[k]; }
    // partial s of this row: f16 dims 4dq..4dq+3 sit at lanes c4 = 2(dq&1), 2(dq&1)+1, word j = dq >> 1
    const int wofs = (2 * (dq & 1)) * 32 + (dq >> 1) * 4;
    constexpr int NSRC = C / TPI;
    float lv[NSRC];
    uint32_t w01[NSRC], w23[NSRC];
#pragma unroll
    for (int u = 0; u < NSRC; ++u) {
      const int sidx = sub + u * TPI;
      lv[u] = *reinterpret_cast<const float*>(recv + (sidx * nrow + rl) * Y::REC + 128);
      const uint8_t* rp = recv + (sidx * nrow + rl) * Y::REC + wofs;
      w01[u] = *reinterpret_cast<const uint32_t*>(rp);
      w23[u] = *reinterpret_cast<const uint32_t*>(rp + 32);
    }
    float M = (sub == 0) ? nM : -INFINITY;
#pragma unroll
    for (int u = 0; u < NSRC; ++u) M = fmaxf(M, lv[u]);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float wsum = 0.f;
    if (M != -INFINITY) {
      if (sub == 0 && nM != -INFINITY) {
        const float f = ex2f(nM - M);
        acc.x = f * nA.x; acc.y = f * nA.y; acc.z = f * nA.z; acc.w = f * nA.w;
        wsum = f;
      }
#pragma unroll
      for (int u = 0; u < NSRC; ++u) {
        const float wv = (lv[u] == -INFINITY) ? 0.f : ex2f(lv[u] - M);
        const float4 ov = h4tof(make_uint2(w01[u], w23[u]));
        acc.x = fmaf(wv, ov.x, acc.x); acc.y = fmaf(wv, ov.y, acc.y); acc.z = fmaf(wv, ov.z, acc.z); acc.w = fmaf(wv, ov.w, acc.w);
        wsum += wv;
      }
    }
    if constexpr (TPI > 1) {
      // combine the TPI partial sums of each item (comb aliases the ring)
      {
        float* cb = comb + t * 6;
        cb[0] = M; cb[1] = wsum; cb[2] = acc.x; cb[3] = acc.y; cb[4] = acc.z; cb[5] = acc.w;
      }
      bar_sync(1, 256);
      if (sub == 0) {
        float Mt = M;
#pragma unroll
        for (int u = 1; u < TPI; ++u) Mt = fmaxf(Mt, comb[(u * ITEMS + item) * 6]);
        float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f);
        float w2 = 0.f;
        if (Mt != -INFINITY) {
#pragma unroll
          for (int u = 0; u < TPI; ++u) {
            const float* cb = comb + (u * ITEMS + item) * 6;
            const float f = (cb[0] == -INFINITY) ? 0.f : ex2f(cb[0] - Mt);
            w2 = fmaf(f, cb[1], w2);
            a2.x = fmaf(f, cb[2], a2.x); a2.y = fmaf(f, cb[3], a2.y); a2.z = fmaf(f, cb[4], a2.z); a2.w = fmaf(f, cb[5], a2.w);
          }
        }
        M = Mt; wsum = w2; acc = a2;
      }
    }
    const float inv = wsum > 0.f ? rcpf(wsum) : 0.f;
    acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
    const bool own = (sub == 0) && act_i;
    if (!GM || p.NCL == 1) {
      float4 sg = sgs[0];
#pragma unroll
      for (int k = 0; k < IPT; ++k) if (k == it) sg = sgs[k];
      finalize_s(acc, rl, dq, own, sg);
    } else if (own) {
      float* wo = p.ws_o + (((size_t)vr * p.NCL + cl) * ROWS + row) * 64;
      *reinterpret_cast<float4*>(wo + 4 * dq) = acc;
      if (dq == 0) p.ws_lse[((size_t)vr * p.NCL + cl) * ROWS + row] = wsum > 0.f ? M + __log2f(wsum) : -INFINITY;
    }
  }

  } else {
    // ---- sliding owner merge on 8-dim items: (row rl, octet k), 8 consecutive lanes per row
    static_assert(NEWT, "the owners' new-key merge path is not in the octet merge");
    const int ITEMS8 = nrow * 8;
    constexpr int MAXI8 = RPO * 8;
    constexpr int IPT8 = (MAXI8 + 255) / 256;
    float4 sga[IPT8], sgb[IPT8];   // sigmoid(gate) of dims 8k..8k+3 and 8k+4..8k+7, ready before the partials land
#pragma unroll
    for (int it = 0; it < IPT8; ++it) {
      const int t = it * 256 + tid;
      const int item = t < ITEMS8 ? t : 0;
      sga[it] = gate_sig(item >> 3, 2 * (item & 7));
      sgb[it] = gate_sig(item >> 3, 2 * (item & 7) + 1);
    }
    mbar_wait(bar_recv, 0);
#pragma unroll
    for (int it = 0; it < IPT8; ++it) {
      if (it * 256 + (tid & ~31) < ITEMS8) {   // warp-uniform: passes without items are skipped
        const int t = it * 256 + tid;
        const bool act = t < ITEMS8;
        const int item = act ? t : 0;
        const int rl = item >> 3, k = item & 7;
        float lv[C];
        uint32_t wv[C][4];
#pragma unroll
        for (int u = 0; u < C; ++u) {
          const uint8_t* rp = recv + (u * nrow + rl) * Y::REC;
          lv[u] = *reinterpret_cast<const float*>(rp + 128);
#pragma unroll
          for (int c4 = 0; c4 < 4; ++c4) wv[u][c4] = *reinterpret_cast<const uint32_t*>(rp + 32 * c4 + 4 * k);
        }
        float M = -INFINITY;
#pragma unroll
        for (int u = 0; u < C; ++u) M = fmaxf(M, lv[u]);
        float4 aa = make_float4(0.f, 0.f, 0.f, 0.f), ab = aa;   // dims 8k..8k+3 (quad 2k), 8k+4..8k+7 (quad 2k+1)
        float wsum = 0.f;
        if (M != -INFINITY) {
#pragma unroll
          for (int u = 0; u < C; ++u) {
            const float wgt = (lv[u] == -INFINITY) ? 0.f : ex2f(lv[u] - M);
            const float4 oa = h4tof(make_uint2(wv[u][0], wv[u][1])), ob = h4tof(make_uint2(wv[u][2], wv[u][3]));
            aa.x = fmaf(wgt, oa.x, aa.x); aa.y = fmaf(wgt, oa.y, aa.y); aa.z = fmaf(wgt, oa.z, aa.z); aa.w = fmaf(wgt, oa.w, aa.w);
            ab.x = fmaf(wgt, ob.x, ab.x); ab.y = fmaf(wgt, ob.y, ab.y); ab.z = fmaf(wgt, ob.z, ab.z); ab.w = fmaf(wgt, ob.w, ab.w);
            wsum += wgt;
          }
        }
        const float inv = wsum > 0.f ? rcpf(wsum) : 0.f;
        aa.x *= inv; aa.y *= inv; aa.z *= inv; aa.w *= inv;
        ab.x *= inv; ab.y *= inv; ab.z *= inv; ab.w *= inv;
        aa.x *= vscale; aa.y *= vscale; aa.z *= vscale; aa.w *= vscale;
        ab.x *= vscale; ab.y *= vscale; ab.z *= vscale; ab.w *= vscale;
        const float sa = aa.x * aa.x + aa.y * aa.y + aa.z * aa.z + aa.w * aa.w;
        const float sb = ab.x * ab.x + ab.y * ab.y + ab.z * ab.z + ab.w * ab.w;
        float ss = sa + sb;
        ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2); ss += __shfl_xor_sync(FULLMASK, ss, 4);
        const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
        if (act) {
          float4 sa4 = sga[0], sb4 = sgb[0];
#pragma unroll
          for (int q = 0; q < IPT8; ++q) if (q == it) { sa4 = sga[q]; sb4 = sgb[q]; }
          const int row = row0 + rl;
          const int jq = row >> 4;
          const int head = 16 * hp + (row & 15);
          const size_t tok = (size_t)b * L + jq;
          __nv_bfloat162 o0 = __floats2bfloat162_rn(aa.x * rs * sa4.x, aa.y * rs * sa4.y), o1 = __floats2bfloat162_rn(aa.z * rs * sa4.z, aa.w * rs * sa4.w);
          __nv_bfloat162 o2 = __floats2bfloat162_rn(ab.x * rs * sb4.x, ab.y * rs * sb4.y), o3 = __floats2bfloat162_rn(ab.z * rs * sb4.z, ab.w * rs * sb4.w);
          uint4 ov;
          ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
          ov.z = *reinterpret_cast<uint32_t*>(&o2); ov.w = *reinterpret_cast<uint32_t*>(&o3);
          *reinterpret_cast<uint4*>(p.out + tok * (size_t)p.Hq * 64 + head * 64 + 8 * k) = ov;
        }
      }
    }
  }
  if (GM && p.NCL > 1) {
    bar_sync(1, 256);                           // every owner thread's partial is written ...
    if (tid == 0) {
      // release (cumulative over the barrier) and acquire in one atomic; the last arrival resets the counter
      int old;
      int* ctr = p.counters + (size_t)vr * C + crank;
      asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ctr) : "memory");
      const int last = (old == p.NCL - 1);
      if (last) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;\n" :: "l"(ctr) : "memory");
      *flag = last;
    }
    bar_sync(1, 256);
    if (*flag) {
      // every item's loads of a batch of cluster partials are issued before any use (one L2 round trip per batch)
      constexpr int IT2 = (MAXI + 255) / 256;
      constexpr int KB = (16 / IT2) > 0 ? (16 / IT2) : 1;
      float Ms[IT2], ws2[IT2];
      float4 accs[IT2];
#pragma unroll
      for (int it = 0; it < IT2; ++it) { Ms[it] = -INFINITY; ws2[it] = 0.f; accs[it] = make_float4(0.f, 0.f, 0.f, 0.f); }
      for (int k0 = 0; k0 < p.NCL; k0 += KB) {
        float lk[IT2][KB];
        float4 ok[IT2][KB];
#pragma unroll
        for (int it = 0; it < IT2; ++it) {
          const int itm = it * 256 + tid;
          const int row = row0 + ((itm < ITEMS) ? (itm >> 4) : 0), dq = itm & 15;
#pragma unroll
          for (int k = 0; k < KB; ++k) {
            lk[it][k] = -INFINITY;
            ok[it][k] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k0 + k < p.NCL) {
              lk[it][k] = __ldcg(p.ws_lse + ((size_t)vr * p.NCL + k0 + k) * ROWS + row);
              ok[it][k] = __ldcg(reinterpret_cast<const float4*>(p.ws_o + (((size_t)vr * p.NCL + k0 + k) * ROWS + row) * 64) + dq);
            }
          }
        }
#pragma unroll
        for (int it = 0; it < IT2; ++it) {
          float Mb = Ms[it];
#pragma unroll
          for (int k = 0; k < KB; ++k) Mb = fmaxf(Mb, lk[it][k]);
          if (Mb != -INFINITY) {
            const float a = (Ms[it] == -INFINITY) ? 0.f : ex2f(Ms[it] - Mb);
            float4 acc = accs[it];
            float wsum = ws2[it] * a;
            acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
#pragma unroll
            for (int k = 0; k < KB; ++k) {
              const float wk = (lk[it][k] == -INFINITY) ? 0.f : ex2f(lk[it][k] - Mb);
              acc.x = fmaf(wk, ok[it][k].x, acc.x); acc.y = fmaf(wk, ok[it][k].y, acc.y);
              acc.z = fmaf(wk, ok[it][k].z, acc.z); acc.w = fmaf(wk, ok[it][k].w, acc.w);
              wsum += wk;
            }
            accs[it] = acc; ws2[it] = wsum; Ms[it] = Mb;
          }
        }
      }
#pragma unroll
      for (int it = 0; it < IT2; ++it) {
        const int itm = it * 256 + tid;
        const bool act = itm < ITEMS;
        const float inv = ws2[it] > 0.f ? rcpf(ws2[it]) : 0.f;
        float4 acc = accs[it];
        acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
        finalize(acc, act ? (itm >> 4) : 0, itm & 15, act);
      }
    }
  }
  if (tid < C) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");   // staging read before exit
  } else {
    // ================= producer warpgroup (warps 8-11): warps 8/9 load page entries by batches of 1024 keys into
    // shared memory and the K and V rows of keys 0-31/32-63 of every tile (cp.async, full barrier); warps 10/11
    // transpose V of keys 0-31/32-63 (both heads) into a V^T buffer (vready) and then release the ring slot together
    // with the consumers' QK (kvempty). The transposers never have copies in flight, so their proxy fence is cheap.
    const int pw = warp - 8, ptid = tid - 256;
    int* s_pt = reinterpret_cast<int*>(smem + Y::OFF_PT);
    const int pmask = (1 << p.page_shift) - 1;
    const int* ptb = p.page_table + (size_t)b * p.max_pages;
    int e_lo = 0;                                // first page entry of the loaded batch
    auto issue_batch = [&](int k, int lim) {
      const int p0 = r_lo + Y::PTB * k, p1 = min(lim, p0 + Y::PTB);
      if (p1 > p0) {
        const int e0 = p0 >> p.page_shift, e1 = ((p1 - 1) >> p.page_shift) + 1;
        for (int e = e0 + ptid; e < e1; e += 64)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(s_pt + (e - e0))), "l"(ptb + e) : "memory");
        e_lo = e0;
      }
    };
    // sliding, page size 1: batch 0 in two commit groups (tile 0's 64 entries, then the rest)
    const bool two_stage = slide && p.page_shift == 0;
    auto load_batch = [&](int k) {
      if (k == 0 && two_stage) {
        const int p0 = r_lo, p1 = min(r_hi, p0 + Y::PTB);
        if (p1 > p0) {
          if (p0 + ptid < min(p1, p0 + KN))
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(s_pt + ptid)), "l"(ptb + p0 + ptid) : "memory");
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          for (int e = p0 + KN + ptid; e < p1; e += 64)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(s_pt + (e - p0))), "l"(ptb + e) : "memory");
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          e_lo = p0;
        }
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");   // tile 0's entries (this thread's)
        bar_sync(4, 64);
        return;
      }
      if (k > 0 || slide) issue_batch(k, r_hi);   // full layers issued batch 0 at the start
      cp_wait_all();
      bar_sync(4, 64);
    };
    const bool issuer = pw < 2;                  // warps 8, 9: page entries + K/V rows; 10, 11: V transposition
    if (!slide && issuer) {                       // full layers: batch 0 from shapes only (no wait for seq)
      const int nt_s = (kmax + KN - 1) / KN, T_s = nt_s + (NEWT ? 1 : 0);
      const int tlo_s = (chunk * T_s) / S, thi_s = ((chunk + 1) * T_s) / S;
      const int p0 = tlo_s * KN, p1 = min(min(kmax, thi_s * KN), p0 + Y::PTB);
      if (p1 > p0) {
        const int e0 = p0 >> p.page_shift, e1 = ((p1 - 1) >> p.page_shift) + 1;
        for (int e = e0 + ptid; e < e1; e += 64)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(s_pt + (e - e0))), "l"(ptb + e) : "memory");
        e_lo = e0;
      }
    }
    const int c = lane & 7;
    const size_t hofs = (size_t)hp * 128 + c * 16;
    const uint32_t hofs32 = (uint32_t)hofs, rs32 = (uint32_t)rowstride;
    const int kb = pw & 1;                       // key block: keys 32 kb .. 32 kb + 31 of each tile
    auto issue_kv = [&](int u) {
      if (u % (Y::PTB / KN) == 0) {
        if (u > 0) bar_sync(4, 64);              // both issuers are done reading the previous batch
        load_batch(u / (Y::PTB / KN));
      } else if (u == 1 && two_stage) {           // the rest of batch 0 (committed groups only: tile 0's K/V copies
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");   // are tracked by the full barrier, not by groups)
        bar_sync(4, 64);
      }
      const int slot = u % NST;
      const uint32_t sK = sbase + slot * SLOT, sV = sK + KN * 128;
      const int base = r_lo + u * KN;
      if (p.off32 && p.page_shift == 0 && base + KN <= r_hi) {   // fast path: a full tile at page size 1, caches < 4 GB
        int rw[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) rw[i] = s_pt[base + 32 * kb + (lane >> 3) + 4 * i - e_lo];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r = 32 * kb + (lane >> 3) + 4 * i;
          const uint32_t go = (uint32_t)rw[i] * rs32 + hofs32;
          const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sK + off), "l"(p.k_cache + go) : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sV + off), "l"(p.v_cache + go) : "memory");
        }
      } else
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = 32 * kb + (lane >> 3) + 4 * i;
        const int pos = base + r;
        const bool v = pos < r_hi;
        int row = 0;
        if (v) row = (s_pt[(pos >> p.page_shift) - e_lo] << p.page_shift) | (pos & pmask);
        const size_t go = (size_t)row * rowstride + hofs;
        const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
        cp_async16(sK + off, p.k_cache + go, v);
        cp_async16(sV + off, p.v_cache + go, v);
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar_full + 8 * slot) : "memory");
    };
    // transposition constants (att-4's WS-kernel scheme as att-1's vl43 uses it): ldmatrix.trans rows = keys
    // 32 kb + lane, prmt picks the bytes of one dim, stmatrix writes 4-key pieces; V^T position 16 half + 4 cc + e
    // holds key 16 half + 2 cc + (e & 1) + 8 (e >> 1) of the 32-key block (the P A-register order)
    const int tg = lane >> 2;
    const uint32_t tr_sa = (tg < 4) ? 0x6420u : 0x7531u, tr_sb = tr_sa ^ 0x1111u;
    const int smq = lane >> 3, smi = lane & 7;
    const int sm_n = (smq & 1) ? (2 * smi + (smi >= 4 ? 1 : 0)) ^ 1 : 2 * smi + (smi >= 4 ? 1 : 0);
    const uint32_t tr_st = sm_n * 128 + (((2 * kb + (smq >> 1)) ^ (sm_n & 7)) << 4);
    const uint32_t tr_ld = (32 * kb + lane) * 128;
    if (issuer) {
      for (int u = 0; u < my_old; ++u) {
        if (u >= NST) mbar_wait(bar_kvempty + 8 * (u % NST), ((u / NST) - 1) & 1);
        else if (VL4_SB2 && slide && u >= 2) mbar_wait(bar_full + 8 * (u - 2), 0);   // 2-tile start burst (att-4)
        issue_kv(u);
      }
      cp_wait_all();
    } else {
    for (int t = 0; t < my_old; ++t) {
      const int slot = t % NST;
      {
        mbar_wait(bar_full + 8 * slot, (t / NST) & 1);
        if (t >= NVT) mbar_wait(bar_vtempty + 8 * (t % NVT), ((t / NVT) - 1) & 1);
        const uint32_t vraw = sbase + slot * SLOT + KN * 128, vt = sbase + Y::OFF_VT + (t % NVT) * VTS;
#pragma unroll
        for (int kvh = 0; kvh < 2; ++kvh) {
          uint32_t r[4][4];
#pragma unroll
          for (int cc = 0; cc < 4; ++cc) vl_ldsm_t4(r[cc][0], r[cc][1], r[cc][2], r[cc][3], vraw + tr_ld + (((4 * kvh + cc) ^ (lane & 7)) << 4));
#pragma unroll
          for (int cc = 0; cc < 4; ++cc)
            vl_stsm4(vt + kvh * VTH + tr_st + cc * 2048, __byte_perm(r[cc][0], r[cc][1], tr_sa), __byte_perm(r[cc][0], r[cc][1], tr_sb),
                     __byte_perm(r[cc][2], r[cc][3], tr_sa), __byte_perm(r[cc][2], r[cc][3], tr_sb));
        }
        fence_async_smem();
        __syncwarp();
        if (lane == 0) { mbar_arrive(bar_vready + 8 * (t % NVT)); mbar_arrive(bar_kvempty + 8 * slot); }
      }
    }
    }
  }
}

template <int NST, int C, bool SL>
static void launch_vl(const Params& prm, int grid, cudaStream_t st) {
  constexpr int smem = VL<NST, C>::TOTAL;
  auto kern = vl_kernel<NST, C, SL>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, prm);
}
template <int NST, int C>
static int max_clusters_vl() {
  constexpr int smem = VL<NST, C>::TOTAL;
  auto kern = vl_kernel<NST, C, true>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C * 64, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = -1;
  cudaOccupancyMaxActiveClusters(&n, kern, &cfg);
  return n;
}

#ifdef VL_ONE
#define VL_LIST(X) X(4, VL_ONE_C)
#else
#define VL_LIST(X) X(4, 1) X(4, 2) X(4, 3) X(4, 4) X(4, 5) X(4, 6) X(4, 8) X(4, 16)
#endif
void launch_vl_any(int nst, int C, const Params& prm, int grid, cudaStream_t st) {
  const bool sl = prm.window != 0;
#define X(N, CC) if (nst == N && C == CC) { if constexpr (CC == 2 || CC == 4 || CC == 8) { if (sl) launch_vl<N, CC, true>(prm, grid, st); else launch_vl<N, CC, false>(prm, grid, st); } else { launch_vl<N, CC, true>(prm, grid, st); } return; }
  VL_LIST(X)
#undef X
}
int max_clusters_vl_any(int nst, int C) {
#define X(N, CC) if (nst == N && C == CC) return max_clusters_vl<N, CC>();
  VL_LIST(X)
#undef X
  return -1;
}
int smem_vl_any(int nst, int C) {
#define X(N, CC) if (nst == N && C == CC) return VL<N, CC>::TOTAL;
  VL_LIST(X)
#undef X
  return -1;
}

}  // namespace att1vl

namespace att6v1 {


#ifndef FULLMASK
#define FULLMASK 0xffffffffu
#endif

struct Params {
  const __nv_bfloat16* qkv;
  const int64_t* cache_loc;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale_p;
  const float* v_scale_p;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_o;
  float* ws_lse;
  int* counters;
  uint8_t* wsr;                  // att-6: [unit][128 rows][S chunks] partial records
  unsigned long long* ctr64;     // att-6: one counter per unit, +S per call, never reset
  int rpf;                       // att-6: output rows per finalizer chunk (1: S >= 128, 2: S >= 64)
    int B, Hq, Hkv, NP, W;
  int max_pages, page_shift;
  int window;
  int S, NCL;
  int use_rope;
  float sm_scale_log2;
  float eps;
};


__device__ __forceinline__ uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t e4m3_lo(uint32_t w) {
  uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t e4m3_hi(uint32_t w) {
  uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t h2pack(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ float rcpf(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t ex2_h2(uint32_t x) { uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y; }
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t y; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y; }
__device__ __forceinline__ float h2sum(uint32_t x) {
  float a, b;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;}\n" : "=f"(a), "=f"(b) : "r"(x));
  return a + b;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float4 h4tof(uint2 h) {
  const __half2 a = *reinterpret_cast<const __half2*>(&h.x), b = *reinterpret_cast<const __half2*>(&h.y);
  const float2 fa = __half22float2(a), fb = __half22float2(b);
  return make_float4(fa.x, fa.y, fb.x, fb.y);
}
__device__ __forceinline__ float4 e4m3x4tof(uint32_t w) { return h4tof(make_uint2(e4m3_lo(w), e4m3_hi(w))); }

// cos/sin of fp32(pos * inv_freq) (the reference's rounding), range-reduced in double
__device__ __forceinline__ void rope_cs(int pos, float inv_f, float& cs, float& sn) {
  const double a = (double)__fmul_rn((float)pos, inv_f);
  const double k = rint(a * 0.15915494309189535);
  const float r = (float)fma(-k, 6.283185307179586, a);
  __sincosf(r, &sn, &cs);
}
__device__ __forceinline__ int lookup_row(const Params& p, int b, int tok) {
  const int pg = __ldg(p.page_table + (size_t)b * p.max_pages + (tok >> p.page_shift));
  return (pg << p.page_shift) | (tok & ((1 << p.page_shift) - 1));
}

// ---- cluster / mbarrier
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async_v4b(uint32_t ra, uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(ra), "r"(x), "r"(y), "r"(z), "r"(w), "r"(rmbar) : "memory");
}
__device__ __forceinline__ void st_async_f32(uint32_t ra, float x, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" :: "r"(ra), "r"(__float_as_uint(x)), "r"(rmbar) : "memory");
}
__device__ __forceinline__ void bulk_s2c(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t mbar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "r"(src), "r"(bytes), "r"(mbar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t a, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t a, int phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(phase) : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ int cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return (int)r; }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

// ---- wgmma
__device__ __forceinline__ uint64_t make_desc(uint32_t addr, uint32_t lbo, uint32_t sbo, int swz) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)((lbo >> 4) & 0x3FFF) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFF) << 32;
  d |= (uint64_t)swz << 62;
  return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void fence_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void fence_u(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// S[64x64] (+)= Q[64 x 32 e4m3] * K[64 keys x 32 e4m3]^T, both from shared memory
__device__ __forceinline__ void wgmma_qkss64(float* d, uint64_t adesc, uint64_t bdesc, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(adesc), "l"(bdesc), "r"(acc));
}
// S[64x64] f16 (+)= Q[64 x 32 e4m3] * K[64 keys x 32 e4m3]^T; d[2j] = (row g, cols 8j+2c4, +1), d[2j+1] = row g+8:
// exactly the f16 A-fragment layout of P for the PV wgmma (k16 step kk = registers 4kk .. 4kk+3)
__device__ __forceinline__ void wgmma_qkss64h(uint32_t* d, uint64_t adesc, uint64_t bdesc, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
    : "l"(adesc), "l"(bdesc), "r"(acc));
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ float h_lo(uint32_t a) { float r; asm("{.reg .f16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, l;}" : "=f"(r) : "r"(a)); return r; }
__device__ __forceinline__ float h_hi(uint32_t a) { float r; asm("{.reg .f16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, h;}" : "=f"(r) : "r"(a)); return r; }
// O[64x64] += P[64 x 16 f16, registers] * V[16 keys x 64 f16, MN-major smem]
__device__ __forceinline__ void wgmma_pv(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}

__device__ __forceinline__ void vl_ldsm_t4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void vl_stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// O[64x72] += P[64 x 32 e4m3, registers] * V^T[72 rows (64 dims + 8 ones rows) x 32 keys e4m3, K-major smem]
__device__ __forceinline__ void wgmma_pv8n72(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
    " {%36,%37,%38,%39}, %40, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}

// ===================================================================================================
// Shared memory layout
// ===================================================================================================
template <int NST, int C>
struct VL {
  static constexpr int KN = 64;
  static constexpr int ROWS = 128;
  static constexpr int RPO = (C == 1) ? 16 : (ROWS + C - 1) / C;   // att-6: DF needs <= 2 gate rows (16 keeps the dead owner path valid) // most rows a cluster rank finalizes (rank r: rows [128r/C, 128(r+1)/C))
  static constexpr int SLOT = KN * 256;          // K (64 x 128 B, 128B swizzle) | V raw (same)
  static constexpr int VTH = 72 * 128;           // V^T of one head: 64 dims + 8 ones rows, 128-B rows (keys 0..63 used,
                                                 // permuted to the P A-register order), 128B swizzle
  static constexpr int VTS = 2 * VTH;            // V^T buffer (both heads)
  static constexpr int NVT = 3;                  // V^T buffers: cache tile ot uses ot % 3
  static constexpr int OFF_VT = NST * SLOT;
  static constexpr int OFF_NEWT = OFF_VT + NVT * VTS;     // the block's new keys as one more tile: K (64 x 128 B)
  static constexpr int OFF_NEWVT = OFF_NEWT + KN * 128;   // and its V^T (keys 0..7 valid)
  static constexpr int OFF_QT = OFF_NEWVT + VTS;          // [2 heads][64 rows x 64 B] FP8 Q, 64B swizzle
  static constexpr int REC = 144;                       // partial row record: f16 O (permuted, 128 B) | lse | pad
  static constexpr int OFF_RECV = OFF_QT + 2 * 4096;     // [C src][rows of this rank][REC] partials pushed by the cluster
  static constexpr int OFF_GATE = OFF_RECV + C * RPO * REC; // [RPO][128 B] gate
  static constexpr int OFF_NEW = OFF_GATE + RPO * 128;   // [8 tokens][K 128 B | V 128 B] FP8
  static constexpr int OFF_ROPE = OFF_NEW + 8 * 256;     // [8 tokens][32] (cos, sin)
  static constexpr int OFF_BAR = OFF_ROPE + 8 * 32 * 8;  // full[NST], kvempty[NST], vready[NVT], vtempty[NVT], recv
  static constexpr int OFF_FLAG = OFF_BAR + (2 * NST + 2 * NVT + 1) * 8;
  static constexpr int OFF_PT = OFF_FLAG + 16;                // page entries of the producer's current batch
  static constexpr int PTB = 1024;                            // keys per batch (16 tiles)
  static constexpr int TOTAL = OFF_PT + (PTB + 16) * 4;
};

// ===================================================================================================
// The kernel. Rows: r = 16 * token + 8 * h + head-in-group (token-major); warpgroup h's wgmma row m = 8 * token + qh.
// ===================================================================================================
template <int NST, int C>
__global__ void __launch_bounds__(384, 1) vl_kernel(const Params p) {
  using Y = VL<NST, C>;
  constexpr int L = 8, KN = 64, ROWS = 128, RPO = Y::RPO, SLOT = Y::SLOT;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sbase = smem_u32(smem);
  constexpr int NVT = Y::NVT, VTH = Y::VTH, VTS = Y::VTS;
  const uint32_t bar_full = sbase + Y::OFF_BAR, bar_kvempty = bar_full + 8 * NST, bar_vready = bar_full + 16 * NST;
  const uint32_t bar_vtempty = bar_vready + 8 * NVT, bar_recv = bar_vready + 16 * NVT;
  uint8_t* gate_s = smem + Y::OFF_GATE;
  uint8_t* newkv = smem + Y::OFF_NEW;
  float2* s_rope = reinterpret_cast<float2*>(smem + Y::OFF_ROPE);
  int* flag = reinterpret_cast<int*>(smem + Y::OFF_FLAG);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int vr = blockIdx.x / p.S, chunk = blockIdx.x - vr * p.S;
  const int b = vr / p.NP, hp = vr - b * p.NP;
  const int cl = chunk / C;
  const int crank = (C > 1) ? cluster_rank() : 0;
  constexpr bool DF = (C == 1);   // att-6: distributed finalize (chunk c finalizes rows c*rpf ..)
  const int row0 = DF ? chunk * p.rpf : (crank * ROWS) / C;
  const int nrow = DF ? max(0, min(p.rpf, ROWS - row0)) : ((crank + 1) * ROWS) / C - row0;   // this rank's rows
  const size_t rowstride = (size_t)p.Hkv * 64;
  // att-6: full layers - the issuer warps send the page entries of their first batch at kernel entry (shape-only
  // addresses; no wait for seq_lens, the barrier or the plan) so the first K/V tile can go out ~one round trip earlier
  int e_lo0 = 0;
  if (!p.window && warp >= 8 && warp < 10) {
    int* s_pt0 = reinterpret_cast<int*>(smem + Y::OFF_PT);
    const int* ptb0 = p.page_table + (size_t)b * p.max_pages;
    const int kmax0 = p.max_pages << p.page_shift;
    const int T_s = (kmax0 + KN - 1) / KN + 1;   // + the new-key tile (NEWT)
    const int tlo_s = (chunk * T_s) / p.S, thi_s = ((chunk + 1) * T_s) / p.S;
    const int p0 = tlo_s * KN, p1 = min(min(kmax0, thi_s * KN), p0 + Y::PTB);
    if (p1 > p0) {
      const int e0 = p0 >> p.page_shift, e1 = ((p1 - 1) >> p.page_shift) + 1;
      for (int e = e0 + tid - 256; e < e1; e += 64)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(s_pt0 + (e - e0))), "l"(ptb0 + e) : "memory");
      e_lo0 = e0;
    }
  }
  const __nv_bfloat16* qkv_b = p.qkv + (size_t)b * L * p.W;

  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NST; ++i) { mbar_init(bar_full + 8 * i, 64); mbar_init(bar_kvempty + 8 * i, 10); }
#pragma unroll
    for (int i = 0; i < NVT; ++i) { mbar_init(bar_vready + 8 * i, 2); mbar_init(bar_vtempty + 8 * i, 8); }
    mbar_init(bar_recv, 1);
    mbar_expect_tx(bar_recv, (uint32_t)(C * nrow * Y::REC));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const int seq = __ldg(p.seq_lens + b);
  __syncthreads();
  // relaxed: fence.mbarrier_init.release.cluster above already publishes the mbarrier inits (CUTLASS's pattern); the
  // .release form compiles to MEMBAR.ALL.GPU and stalls behind the in-flight seq_lens load (att-5's finding)
  if (C > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

  // ---- cached key range of this chunk: tiles of 64 keys from the window start
  // sliding: tiles from the window start (needs seq). full: tiles over every position the page table can hold (a
  // shape), so a chunk's page entries can be fetched before seq arrives; tiles past seq are skipped.
  const int kmax = p.max_pages << p.page_shift;
  const int k_lo = p.window ? max(0, seq - p.window + 1) : 0;
  const int n_t = p.window ? (seq - k_lo + KN - 1) / KN : (kmax + KN - 1) / KN;
  // the block's 8 new keys: small clusters (C <= 6) append them as one more tile of the last chunk (processed first);
  // larger clusters let cluster 0's owners add them to their rows during the merge (cheap with <= 16 rows each)
  constexpr bool NEWT = true;   // att-4: the new keys as one more tile beats the owners' merge path at every C
  const int T = n_t + (NEWT ? 1 : 0);
  const int t_lo = (chunk * T) / p.S, t_hi = ((chunk + 1) * T) / p.S;
  const int r_lo = k_lo + t_lo * KN;
  const int r_hi_s = min(p.window ? seq : kmax, k_lo + t_hi * KN);   // end of this chunk's cached range (full: static)
  const int r_hi = min(r_hi_s, seq);
  const bool has_new = NEWT && (t_hi == T) && (t_hi > t_lo);
  const bool new_here = !NEWT && (cl == 0);          // owners of cluster 0 merge the new keys
  const bool writes_cache = NEWT ? has_new : (chunk == 0);
  const int my_old = max(0, min(min(t_hi, n_t) - t_lo, (r_hi - r_lo + KN - 1) / KN));   // tiles gathered from the cache
  const int my_t = my_old + (has_new ? 1 : 0);
  const int nf = has_new ? 1 : 0;                 // the new-key tile is processed first (while the cache tiles load)

  if (warp >= 8) {
    // ================= producer warpgroup (warps 8-11): warps 8/9 load page entries by batches of 1024 keys into
    // shared memory and the K and V rows of keys 0-31/32-63 of every tile (cp.async, full barrier); warps 10/11
    // transpose V of keys 0-31/32-63 (both heads) into a V^T buffer (vready) and then release the ring slot together
    // with the consumers' QK (kvempty). The transposers never have copies in flight, so their proxy fence is cheap.
    const int pw = warp - 8, ptid = tid - 256;
    int* s_pt = reinterpret_cast<int*>(smem + Y::OFF_PT);
    const int pmask = (1 << p.page_shift) - 1;
    const int* ptb = p.page_table + (size_t)b * p.max_pages;
    int e_lo = 0;                                // first page entry of the loaded batch
    auto issue_batch = [&](int k, int lim) {
      const int p0 = r_lo + Y::PTB * k, p1 = min(lim, p0 + Y::PTB);
      if (p1 > p0) {
        const int e0 = p0 >> p.page_shift, e1 = ((p1 - 1) >> p.page_shift) + 1;
        for (int e = e0 + ptid; e < e1; e += 64)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(s_pt + (e - e0))), "l"(ptb + e) : "memory");
        e_lo = e0;
      }
    };
    auto load_batch = [&](int k) {
      if (k > 0 || p.window) issue_batch(k, r_hi);   // full layers issued batch 0 at the start
      cp_wait_all();
      bar_sync(4, 64);
    };
    const bool issuer = pw < 2;                  // warps 8, 9: page entries + K/V rows; 10, 11: V transposition
    if (!p.window && issuer) e_lo = e_lo0;   // att-6: batch 0 went out at kernel entry
    const int c = lane & 7;
    const size_t hofs = (size_t)hp * 128 + c * 16;
    const int kb = pw & 1;                       // key block: keys 32 kb .. 32 kb + 31 of each tile
    auto issue_kv = [&](int u) {
      if (u % (Y::PTB / KN) == 0) {
        if (u > 0) bar_sync(4, 64);              // both issuers are done reading the previous batch
        load_batch(u / (Y::PTB / KN));
      }
      const int slot = u % NST;
      const uint32_t sK = sbase + slot * SLOT, sV = sK + KN * 128;
      const int base = r_lo + u * KN;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = 32 * kb + (lane >> 3) + 4 * i;
        const int pos = base + r;
        const bool v = pos < r_hi;
        int row = 0;
        if (v) row = (s_pt[(pos >> p.page_shift) - e_lo] << p.page_shift) | (pos & pmask);
        const size_t go = (size_t)row * rowstride + hofs;
        const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
        cp_async16(sK + off, p.k_cache + go, v);
        cp_async16(sV + off, p.v_cache + go, v);
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar_full + 8 * slot) : "memory");
    };
    // transposition constants (att-4's WS-kernel scheme as att-1's vl43 uses it): ldmatrix.trans rows = keys
    // 32 kb + lane, prmt picks the bytes of one dim, stmatrix writes 4-key pieces; V^T position 16 half + 4 cc + e
    // holds key 16 half + 2 cc + (e & 1) + 8 (e >> 1) of the 32-key block (the P A-register order)
    const int tg = lane >> 2;
    const uint32_t tr_sa = (tg < 4) ? 0x6420u : 0x7531u, tr_sb = tr_sa ^ 0x1111u;
    const int smq = lane >> 3, smi = lane & 7;
    const int sm_n = (smq & 1) ? (2 * smi + (smi >= 4 ? 1 : 0)) ^ 1 : 2 * smi + (smi >= 4 ? 1 : 0);
    const uint32_t tr_st = sm_n * 128 + (((2 * kb + (smq >> 1)) ^ (sm_n & 7)) << 4);
    const uint32_t tr_ld = (32 * kb + lane) * 128;
    if (issuer) {
      for (int u = 0; u < my_old; ++u) {
        if (u >= NST) mbar_wait(bar_kvempty + 8 * (u % NST), ((u / NST) - 1) & 1);
        issue_kv(u);
      }
      cp_wait_all();
      return;
    }
    for (int t = 0; t < my_old; ++t) {
      const int slot = t % NST;
      {
        mbar_wait(bar_full + 8 * slot, (t / NST) & 1);
        if (t >= NVT) mbar_wait(bar_vtempty + 8 * (t % NVT), ((t / NVT) - 1) & 1);
        const uint32_t vraw = sbase + slot * SLOT + KN * 128, vt = sbase + Y::OFF_VT + (t % NVT) * VTS;
#pragma unroll
        for (int kvh = 0; kvh < 2; ++kvh) {
          uint32_t r[4][4];
#pragma unroll
          for (int cc = 0; cc < 4; ++cc) vl_ldsm_t4(r[cc][0], r[cc][1], r[cc][2], r[cc][3], vraw + tr_ld + (((4 * kvh + cc) ^ (lane & 7)) << 4));
#pragma unroll
          for (int cc = 0; cc < 4; ++cc)
            vl_stsm4(vt + kvh * VTH + tr_st + cc * 2048, __byte_perm(r[cc][0], r[cc][1], tr_sa), __byte_perm(r[cc][0], r[cc][1], tr_sb),
                     __byte_perm(r[cc][2], r[cc][3], tr_sa), __byte_perm(r[cc][2], r[cc][3], tr_sb));
        }
        fence_async_smem();
        __syncwarp();
        if (lane == 0) { mbar_arrive(bar_vready + 8 * (t % NVT)); mbar_arrive(bar_kvempty + 8 * slot); }
      }
    }
    return;
  }

  // ================= consumers (256 threads)
  const int h = __shfl_sync(FULLMASK, warp >> 2, 0);   // warp-uniform: wgmma descriptors stay in uniform registers
  const int w = warp & 3, wt = tid & 127;
  const int g = lane >> 2, c4 = lane & 3;
  const float kscale = __ldg(p.k_scale_p), vscale = __ldg(p.v_scale_p);
  // query half-row of this thread: qr = tid >> 1 = 16 * token + head-in-pair, dims 32 * part ..
  const int qr = tid >> 1, part = tid & 1;
  const int qj = qr >> 4, qhl = qr & 15;
  uint4 qraw[4];
  {
    const uint4* src = reinterpret_cast<const uint4*>(qkv_b + (size_t)qj * p.W + (16 * hp + qhl) * 64 + 32 * part);
#pragma unroll
    for (int i = 0; i < 4; ++i) qraw[i] = __ldg(src + i);
  }
  const float my_freq = p.use_rope ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  // new keys/values: token nj = tid >> 5, kind (0 K, 1 V), head e, 8-dim chunk q8
  const bool do_new = has_new || new_here || writes_cache;
  const int nj = tid >> 5, nkind = (tid >> 4) & 1, ne = (tid >> 3) & 1, nq8 = tid & 7;
  const uint4 nraw = __ldg(reinterpret_cast<const uint4*>(qkv_b + (size_t)nj * p.W + (p.Hq + nkind * p.Hkv + 2 * hp + ne) * 64 + 8 * nq8));
  const int64_t new_loc = __ldg(p.cache_loc + (size_t)b * L + nj);
  if (has_new) {   // rows 8..63 of the new-key K tile and the dims rows of its V^T (both heads) are zero
    for (int i = tid; i < 56 * 8; i += 256)
      sts128(sbase + Y::OFF_NEWT + (8 + (i >> 3)) * 128 + ((i & 7) << 4), make_uint4(0, 0, 0, 0));
    for (int i = tid; i < 2 * 64 * 8; i += 256)
      sts128(sbase + Y::OFF_NEWVT + (i >> 9) * VTH + ((i >> 3) & 63) * 128 + ((i & 7) << 4), make_uint4(0, 0, 0, 0));
  }
  // ones rows 64..71 of every V^T buffer (E4M3 1.0 = 0x38): the PV wgmma's columns 64..71 are the row sums of P
  for (int i = tid; i < (NVT + 1) * 2 * 8 * 8; i += 256) {
    const int buf = i >> 7, hh = (i >> 6) & 1, rr = 64 + ((i >> 3) & 7), ch = i & 7;
    const uint32_t vb = (buf < NVT) ? sbase + Y::OFF_VT + buf * VTS : sbase + Y::OFF_NEWVT;
    sts128(vb + hh * VTH + rr * 128 + (ch << 4), make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
  }
  // gate rows of the rows this CTA finalizes
  for (int i = tid; i < nrow * 8; i += 256) {
    const int rl = i >> 3, ch = i & 7, row = row0 + rl;
    const __nv_bfloat16* src = qkv_b + (size_t)(row >> 4) * p.W + (size_t)(p.Hq + 2 * p.Hkv) * 64 + (16 * hp + (row & 15)) * 64 + ch * 8;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(gate_s + rl * 128 + ch * 16)), "l"(src) : "memory");
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  if (p.use_rope) {
    float cs, sn;
    rope_cs(seq + (tid >> 5), my_freq, cs, sn);
    s_rope[tid] = make_float2(cs, sn);
  }
  bar_sync(1, 256);

  // ---- queries: RMSNorm, RoPE, FP8 -> Q tile of KV head qhl >> 3 (row m = 8 * token + qh)
  {
    float x[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t wv[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) { x[8 * i + 2 * k] = bf_lo(wv[k]); x[8 * i + 2 * k + 1] = bf_hi(wv[k]); }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(FULLMASK, ss, 1);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
    for (int i = 0; i < 32; ++i) x[i] *= rs;
    if (p.use_rope) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float2 cs = s_rope[qj * 32 + 16 * part + i];
        const float a = x[2 * i], bb = x[2 * i + 1];
        x[2 * i] = a * cs.x - bb * cs.y;
        x[2 * i + 1] = a * cs.y + bb * cs.x;
      }
    }
    uint32_t q8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q8[i] = pack_fp8x4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
    const int m = 8 * qj + (qhl & 7);
    const uint32_t qrow = sbase + Y::OFF_QT + (qhl >> 3) * 4096 + (m >> 3) * 512 + (m & 7) * 64;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int k = 2 * part + i;
      sts128(qrow + ((k ^ ((m >> 1) & 3)) << 4), make_uint4(q8[4 * i], q8[4 * i + 1], q8[4 * i + 2], q8[4 * i + 3]));
    }
  }
  // ---- the block's new keys (RMSNorm + RoPE) / values -> FP8 (smem for the owners' merge; chunk 0 stores them)
  if (do_new) {
    float x[8];
    const uint32_t wv[4] = {nraw.x, nraw.y, nraw.z, nraw.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) { x[2 * k] = bf_lo(wv[k]); x[2 * k + 1] = bf_hi(wv[k]); }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(FULLMASK, ss, 1);
    ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4);
    float sc = 1.f / vscale;
    if (nkind == 0) {
      const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= rs;
      if (p.use_rope) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 cs = s_rope[nj * 32 + 4 * nq8 + i];
          const float a = x[2 * i], bb = x[2 * i + 1];
          x[2 * i] = a * cs.x - bb * cs.y;
          x[2 * i + 1] = a * cs.y + bb * cs.x;
        }
      }
      sc = 1.f / kscale;
    }
    const uint32_t w0 = pack_fp8x4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
    const uint32_t w1 = pack_fp8x4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
    *reinterpret_cast<uint2*>(newkv + nj * 256 + nkind * 128 + ne * 64 + 8 * nq8) = make_uint2(w0, w1);
    // row nj of the new-key tile: K (FP8, 128B swizzle, both heads in one row) or V (f16, head ne's tile)
    if (!has_new) {
    } else if (nkind == 0) {
      const int ch = 4 * ne + (nq8 >> 1);
      asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" :: "r"(sbase + Y::OFF_NEWT + nj * 128 + ((ch ^ (nj & 7)) << 4) + 8 * (nq8 & 1)), "r"(w0), "r"(w1) : "memory");
    } else {
      const uint32_t vb = sbase + Y::OFF_NEWVT + ne * VTH + 4 * (nj >> 1) + (nj & 1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d = 8 * nq8 + i;
        const uint32_t byte = ((i < 4 ? w0 : w1) >> (8 * (i & 3))) & 0xffu;
        asm volatile("st.shared.u8 [%0], %1;\n" :: "r"(vb + d * 128 + ((d & 7) << 4)), "r"(byte) : "memory");
      }
    }
    if (writes_cache) {
      uint8_t* dst = (nkind ? p.v_cache : p.k_cache) + (size_t)new_loc * rowstride + hp * 128 + ne * 64 + 8 * nq8;
      *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
    }
  }
  fence_async_smem();
  bar_sync(1, 256);

  // ================= main loop (warpgroup h = KV head h): QK(t+1) || O rescale, PV(t) || softmax(t+1)
  float o[36];          // O (64 cols) | row sums of P (cols 64..71 from the ones rows of V^T): l_a = o[32], l_b = o[34]
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float m_a = -1e30f, m_b = -1e30f;   // rows token 2w (a), 2w+1 (b)
  const float sl2 = p.sm_scale_log2 * kscale;
  const int lo0 = p.window ? (seq - p.window + 1) : -(1 << 30);
  const uint32_t qt_h = sbase + Y::OFF_QT + h * 4096;
  const uint64_t qd0 = make_desc(qt_h, 16, 512, 2), qd1 = make_desc(qt_h + 32, 16, 512, 2);
  uint32_t s[16];       // f16x2 scores (QK with an f16 accumulator): s[2j] = (row a, keys 8j + 2c4, +1), s[2j+1] = row b
  uint32_t pa[2][4], pb[2][4];   // P as E4M3 codes in the FP8 A-fragment order (32-key block kk)
  const uint32_t sl2h = h2pack(sl2, sl2);
  const uint32_t sl8h = h2pack(8.f * sl2, 8.f * sl2);
  float ala = 1.f, alb = 1.f;
  // ptxas treats a register-A operand as dead once its wgmma is issued; a real read after the retiring wait keeps
  // P live until then, so the next softmax's P is never allocated to the in-flight registers (C7513)
  uint32_t keep = 0;
  auto keep_pa = [&]() {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) keep ^= (pa[kk][0] ^ pa[kk][1]) ^ (pa[kk][2] ^ pa[kk][3]);
  };
  // wgmma descriptors of a stage are all defined before its wgmma.fence and kept live until the wait that retires
  // it (keep_desc), so ptxas never redefines a descriptor register of an in-flight wgmma (C7513)
  // descriptors: bases hoisted out of the loop, per stage only constant adds to the address field (as att-2 does);
  // computing them from scratch per wgmma made ptxas redefine the descriptor registers of in-flight wgmmas (C7513)
  const uint64_t kdesc0 = make_desc(sbase + 64 * h, 16, 1024, 1);
  const uint64_t vdesc0 = make_desc(sbase + Y::OFF_VT + h * VTH, 16, 1024, 1);
  uint64_t kd0 = 0, kd1 = 0, vd[2] = {0, 0};
  const uint64_t kdescn = make_desc(sbase + Y::OFF_NEWT + 64 * h, 16, 1024, 1);
  const uint64_t vdescn = make_desc(sbase + Y::OFF_NEWVT + h * VTH, 16, 1024, 1);
  // local tile t: t < nf is the new-key tile, otherwise cache tile ot = t - nf in ring slot ot % NST
  auto issue_qk = [&](int t) {
    const int ot = t - nf;
    kd0 = (t < nf) ? kdescn : kdesc0 + (uint64_t)((ot % NST) * (SLOT >> 4));
    kd1 = kd0 + 2;
    fence_u<16>(s);
    fence_f<36>(o);
    wg_fence();
    wgmma_qkss64h(s, qd0, kd0, 0);
    wgmma_qkss64h(s, qd1, kd1, 1);
    wg_commit();
    fence_f<36>(o);
  };
  // online softmax of tile t in packed f16: running max/sum (f32), alpha for O, P = 2^(x - m + 8) as f16x2 into pb
  // (the f16 accumulator layout is the PV A-fragment layout, so the exps land in pb with no conversion)
  auto softmax = [&](int t) {
    const bool nt = (t < nf);                         // the new-key tile: positions seq .. seq + 7, causal
    const int t0 = nt ? seq : r_lo + (t - nf) * KN;
    const int tend = nt ? seq + L : r_hi;
    if (nt || (t0 + KN > tend) || (t0 < lo0 + L - 1)) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          uint32_t km = 0;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int pos = t0 + 8 * j + 2 * c4 + hh;
            const int jq = 2 * w + e2;
            if (pos < tend && pos >= lo0 + jq && pos <= seq + jq) km |= 0xffffu << (16 * hh);
          }
          s[2 * j + e2] = (s[2 * j + e2] & km) | (0xfc00fc00u & ~km);
        }
    }
    const uint32_t xa = hmax2(hmax2(hmax2(s[0], s[2]), hmax2(s[4], s[6])), hmax2(hmax2(s[8], s[10]), hmax2(s[12], s[14])));
    const uint32_t xb = hmax2(hmax2(hmax2(s[1], s[3]), hmax2(s[5], s[7])), hmax2(hmax2(s[9], s[11]), hmax2(s[13], s[15])));
    uint32_t mm = hmax2(__byte_perm(xa, xb, 0x5410), __byte_perm(xa, xb, 0x7632));   // (row a max, row b max)
    mm = hmax2(mm, __shfl_xor_sync(FULLMASK, mm, 1));
    mm = hmax2(mm, __shfl_xor_sync(FULLMASK, mm, 2));
    // (att-4, after att-5's MUFU-free FP8 softmax) P = 2^(x sl2 - m + 8) as E4M3 codes: code = round(8 (x sl2 - m) + 120)
    // in one fma.rn.f16x2 into [1280, 1400] (unit f16 spacing there: the low byte of 1280 + code IS the code), clamped
    // at 1280 (code 0), byte-packed and widened back to f16 (cvt e4m3x2 -> f16x2): P at FP8 precision with a
    // piecewise-linear 2^x inside each octave, no MUFU. The running max is kept on a 1/8 grid so the f16 offset
    // 1400 - 8m is exact (and alpha matches the codes exactly).
    const float mna = fmaxf(m_a, ceilf(h_lo(mm) * sl2 * 8.f) * 0.125f), mnb = fmaxf(m_b, ceilf(h_hi(mm) * sl2 * 8.f) * 0.125f);
    ala = ex2f(m_a - mna); alb = ex2f(m_b - mnb);
    m_a = mna; m_b = mnb;
    const float oa = fminf(1400.f - 8.f * mna, 30000.f), ob = fminf(1400.f - 8.f * mnb, 30000.f);   // rows with no key yet
    const uint32_t oa2 = h2pack(oa, oa), ob2 = h2pack(ob, ob);
    uint32_t tc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) tc[i] = hmax2(hfma2(s[i], sl8h, (i & 1) ? ob2 : oa2), 0x65006500u);   // (code + 1280) x 2
    // FP8 A fragment of the 32-key block kk: register 0 = row a, keys (positions) 4 c4 .. +3 = S columns
    // {2c4, 2c4+1} of j = 4kk and of j = 4kk+1; register 1 = row b; registers 2/3 = the same for j = 4kk+2, 4kk+3
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      pb[kk][0] = __byte_perm(tc[8 * kk], tc[8 * kk + 2], 0x6420);
      pb[kk][1] = __byte_perm(tc[8 * kk + 1], tc[8 * kk + 3], 0x6420);
      pb[kk][2] = __byte_perm(tc[8 * kk + 4], tc[8 * kk + 6], 0x6420);
      pb[kk][3] = __byte_perm(tc[8 * kk + 5], tc[8 * kk + 7], 0x6420);
    }
  };

  auto issue_pv = [&](int t) {
    const uint64_t vd0 = (t < nf) ? vdescn : vdesc0 + (uint64_t)(((t - nf) % NVT) * (VTS >> 4));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) vd[kk] = vd0 + (uint64_t)(kk * 2);   // 32 keys = 32 B per V^T row
    fence_f<36>(o);
    fence_u<8>(&pa[0][0]);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
      wgmma_pv8n72(o, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], vd[kk]);
    wg_commit();
  };
  auto rescale_o = [&]() {
#pragma unroll
    for (int j = 0; j < 9; ++j) { o[4 * j] *= ala; o[4 * j + 1] *= ala; o[4 * j + 2] *= alb; o[4 * j + 3] *= alb; }
  };
  auto copy_p = [&]() {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int i = 0; i < 4; ++i) pa[kk][i] = pb[kk][i];
  };

  if (my_t > 0) {
    if (nf == 0) mbar_wait(bar_full, 0);
    issue_qk(0);
    wg_wait<0>();
    fence_u<16>(s);
    __syncwarp();
    if (lane == 0 && nf == 0) mbar_arrive(bar_kvempty);   // K of cache tile 0 is consumed
    softmax(0);
    copy_p();
  }
  // steady state (nothing in flight across iterations): wait barriers, QK(t+1) || O rescale, PV(t) || softmax(t+1)
  int t = 0;
  for (; t + 1 < my_t; ++t) {
    const int ot = t - nf, on = t + 1 - nf;           // cache-tile indices of tiles t and t + 1 (t + 1 is one)
    const int vb = (ot >= 0) ? ot % NVT : 0;
    mbar_wait(bar_full + 8 * (on % NST), (on / NST) & 1);
    if (ot >= 0) mbar_wait(bar_vready + 8 * vb, (ot / NVT) & 1);
    rescale_o();
    issue_qk(t + 1);
    issue_pv(t);
    wg_wait<1>();
    fence_u<16>(s);
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_kvempty + 8 * (on % NST));   // K of tile t + 1 is consumed: its ring slot is free
    softmax(t + 1);
    wg_wait<0>();
    fence_f<36>(o);
    fence_u<8>(&pa[0][0]);
    keep_pa();
    __syncwarp();
    if (lane == 0 && ot >= 0) mbar_arrive(bar_vtempty + 8 * vb);   // PV(t) retired: its V^T buffer is free
    copy_p();
  }
  if (my_t > 0) {
    if (t >= nf) mbar_wait(bar_vready + 8 * ((t - nf) % NVT), ((t - nf) / NVT) & 1);
    rescale_o();
    issue_pv(t);
    wg_wait<0>();
    fence_f<36>(o);
    fence_u<8>(&pa[0][0]);
    keep_pa();
  }
  if (keep == 0x9e3779b9u) flag[1 + (tid & 1)] = (int)keep;   // practically never; keeps the reads alive

  // ---- partial rows (normalized f16, columns permuted: lane c4's 16 values at bytes 32 c4 .., then the lse) are
  // staged per owner in the (now free) ring, then each owner's block goes over with one bulk copy (one complete_tx)
  {
    const float l_a = o[32], l_b = o[34];     // full row sums (every key of every tile), from the ones rows
    const float ia = l_a > 0.f ? rcpf(l_a) : 0.f, ib = l_b > 0.f ? rcpf(l_b) : 0.f;
    uint32_t pk[2][8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      pk[0][j] = h2pack(o[4 * j] * ia, o[4 * j + 1] * ia);
      pk[1][j] = h2pack(o[4 * j + 2] * ib, o[4 * j + 3] * ib);
    }
    // p was computed as 2^(x - m + 8): lse = m + log2(l) - 8
    const float lse_a = l_a > 0.f ? m_a + __log2f(l_a) - 8.f : -INFINITY;
    const float lse_b = l_b > 0.f ? m_b + __log2f(l_b) - 8.f : -INFINITY;
    bar_sync(1, 256);                         // both warpgroups are done with the ring
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int row = (2 * w + e) * 16 + 8 * h + g;   // owner = row / RPO; staging is owner-major = row-major
      const uint32_t dst = sbase + row * Y::REC + c4 * 32;
      sts128(dst, make_uint4(pk[e][0], pk[e][1], pk[e][2], pk[e][3]));
      sts128(dst + 16, make_uint4(pk[e][4], pk[e][5], pk[e][6], pk[e][7]));
      if (c4 == 0) asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(sbase + row * Y::REC + 128), "f"(e ? lse_b : lse_a) : "memory");
    }
    fence_async_smem();
    bar_sync(1, 256);
    if constexpr (DF) {
      // ---- att-6: records -> global [unit][chunk][row] (one contiguous block per CTA), then publish. Every
      // loop below has a compile-time trip count: this code runs once per CTA, cold, so its size is latency.
      const int S = p.S;
      float vsc = vscale;
      asm volatile("" : "+f"(vsc));   // keep v_scale's load up here (ptxas sinks loads to their use, after the L1 flush)
      {   // [unit][chunk][row] records: this CTA's 128 staged records are one contiguous 18 KB block
        uint8_t* dst0 = p.wsr + (size_t)(vr * S + chunk) * (ROWS * Y::REC);
#pragma unroll
        for (int it = 0; it < (ROWS * 9 + 255) / 256; ++it) {
          const int i = tid + 256 * it;
          if (i < ROWS * 9) __stcg(reinterpret_cast<uint4*>(dst0 + 16 * i), lds128(sbase + 16 * i));
        }
      }
      cp_wait_all();      // this CTA's gate rows (cp.async at the prologue)
      bar_sync(1, 256);   // records stored (ordered before the fence below), gate rows visible
      const bool fin = nrow > 0;
      if (tid == 255) {   // warp 7 publishes and spins while the row warps precompute their gates
        unsigned long long* ctr = p.ctr64 + vr;
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        if (fin) {
          unsigned long long old, cur;
          asm volatile("atom.add.relaxed.gpu.global.u64 %0, [%1], 1;\n" : "=l"(old) : "l"(ctr) : "memory");
          const unsigned long long target = (old / (unsigned long long)S + 1ull) * (unsigned long long)S;
          while (true) {
            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(cur) : "l"(ctr) : "memory");
            if (cur >= target) break;
            __nanosleep(32);
          }
        } else {
          asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;\n" :: "l"(ctr) : "memory");
        }
      }
      __syncwarp();   // warp 7 reconverges after the spin before the block barrier
      if (!fin) return;
      // ---- finalizer of output rows row0 .. row0 + RPF - 1: per row TPR = 256 / RPF threads = (record group
      // kg = lt >> 3, 16-byte chunk jc = lt & 7 of the permuted f16 O/l); each warp merges its records against its own
      // max, one barrier, then the row's first warp combines the row's WPR warps (lane: dims 2 lane, 2 lane + 1)
      auto finalize = [&](auto rpf_c) {
        constexpr int RPF = decltype(rpf_c)::value;
        constexpr int TPR = 256 / RPF, NGR = TPR / 8, WPR = TPR / 32;
        constexpr int MK = 5;   // records per thread (S <= MK * NGR)
        const int rsel = tid / TPR, lt = tid % TPR;
        const int jc = lt & 7, kg = lt >> 3;
        const int frow = row0 + rsel;
        const bool rok = rsel < nrow;
        const bool fwarp = (lt >> 5) == 0;   // the row's first warp
        float sg0 = 0.f, sg1 = 0.f;
        if (rok && fwarp) {
          const uint32_t gr = *reinterpret_cast<const uint32_t*>(gate_s + rsel * 128 + lane * 4);
          sg0 = rcpf(1.f + __expf(-bf_lo(gr)));
          sg1 = rcpf(1.f + __expf(-bf_hi(gr)));
        }
        bar_sync(1, 256);   // every chunk's records are visible (tid 255's acquire + this barrier)
        // record kk of row frow at wsr + ((vr S + kk) ROWS + frow) REC: one base, compile-time offsets per k
        const uint8_t* rp0 = p.wsr + ((size_t)(vr * S + kg) * ROWS + (rok ? frow : row0)) * Y::REC + 16 * jc;
        const uint8_t* rl0 = rp0 + 128 - 16 * jc;
        constexpr int KSTRIDE = NGR * ROWS * Y::REC;
        uint4 xk[MK];
        float lk[MK];
#pragma unroll
        for (int k = 0; k < MK; ++k) {
          xk[k] = make_uint4(0u, 0u, 0u, 0u);
          lk[k] = -INFINITY;
          if (rok && kg + NGR * k < S) {   // weak loads (L1 was invalidated by the acquire; the barrier orders them after it)
            asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(xk[k].x), "=r"(xk[k].y), "=r"(xk[k].z), "=r"(xk[k].w)
                         : "l"(rp0 + k * KSTRIDE));
            asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(lk[k]) : "l"(rl0 + k * KSTRIDE));
          }
        }
        float mw = -INFINITY;
#pragma unroll
        for (int k = 0; k < MK; ++k) mw = fmaxf(mw, lk[k]);
        mw = fmaxf(mw, __shfl_xor_sync(FULLMASK, mw, 8));
        mw = fmaxf(mw, __shfl_xor_sync(FULLMASK, mw, 16));
        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float lw = 0.f;
#pragma unroll
        for (int k = 0; k < MK; ++k) {
          const float f = (lk[k] == -INFINITY) ? 0.f : ex2f(lk[k] - mw);
          lw += f;
          const float4 v01 = h4tof(make_uint2(xk[k].x, xk[k].y)), v23 = h4tof(make_uint2(xk[k].z, xk[k].w));
          a8[0] = fmaf(f, v01.x, a8[0]); a8[1] = fmaf(f, v01.y, a8[1]); a8[2] = fmaf(f, v01.z, a8[2]); a8[3] = fmaf(f, v01.w, a8[3]);
          a8[4] = fmaf(f, v23.x, a8[4]); a8[5] = fmaf(f, v23.y, a8[5]); a8[6] = fmaf(f, v23.z, a8[6]); a8[7] = fmaf(f, v23.w, a8[7]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          a8[e] += __shfl_xor_sync(FULLMASK, a8[e], 8);
          a8[e] += __shfl_xor_sync(FULLMASK, a8[e], 16);
        }
        lw += __shfl_xor_sync(FULLMASK, lw, 8);
        lw += __shfl_xor_sync(FULLMASK, lw, 16);
        float* scr = reinterpret_cast<float*>(smem + 32768);   // the ring is free: [8 warps][64 dims], maxes, sums
        if (lane < 8) {   // record word wi = 4 jc + e holds dims 8 (wi & 7) + 2 (wi >> 3) + {0, 1} (staging order)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int wi = 4 * lane + e, d0 = 8 * (wi & 7) + 2 * (wi >> 3);
            *reinterpret_cast<float2*>(scr + warp * 64 + d0) = make_float2(a8[2 * e], a8[2 * e + 1]);
          }
        }
        if (lane == 0) { scr[512 + warp] = mw; scr[520 + warp] = lw; }
        bar_sync(1, 256);
        if (rok && fwarp) {   // the row's first warp combines the row's WPR warps
          const int w0 = rsel * WPR;
          float mv[WPR];
          float M = -INFINITY;
#pragma unroll
          for (int w2 = 0; w2 < WPR; ++w2) { mv[w2] = scr[512 + w0 + w2]; M = fmaxf(M, mv[w2]); }
          float Lr = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
          for (int w2 = 0; w2 < WPR; ++w2) {
            const float f = (mv[w2] == -INFINITY) ? 0.f : ex2f(mv[w2] - M);
            Lr = fmaf(f, scr[520 + w0 + w2], Lr);
            const float2 t2 = *reinterpret_cast<const float2*>(scr + (w0 + w2) * 64 + 2 * lane);
            a0 = fmaf(f, t2.x, a0);
            a1 = fmaf(f, t2.y, a1);
          }
          const float inv = Lr > 0.f ? rcpf(Lr) * vsc : 0.f;
          a0 *= inv;
          a1 *= inv;
          float ss = a0 * a0 + a1 * a1;
#pragma unroll
          for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(FULLMASK, ss, o2);
          const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
          const int head = 16 * hp + (frow & 15);
          const size_t tok = (size_t)b * L + (frow >> 4);
          *reinterpret_cast<__nv_bfloat162*>(p.out + tok * (size_t)p.Hq * 64 + head * 64 + 2 * lane) =
              __floats2bfloat162_rn(a0 * rs * sg0, a1 * rs * sg1);
        }
      };
      if (p.rpf == 1) finalize(std::integral_constant<int, 1>{});
      else finalize(std::integral_constant<int, 2>{});
      return;
    }
    if (C > 1) cluster_wait();
    if (tid < C) {
      const int owner = tid;
      const int olo = (owner * ROWS) / C, orows = ((owner + 1) * ROWS) / C - olo;   // the owner's rows
      const uint32_t src_a = sbase + olo * Y::REC;
      uint32_t dst_a = sbase + Y::OFF_RECV + crank * orows * Y::REC, mb = bar_recv;
      if (C > 1) { dst_a = mapa_u32(dst_a, owner); mb = mapa_u32(bar_recv, owner); }
      bulk_s2c(dst_a, src_a, orows * Y::REC, mb);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }

  // ================= owner: merge the cluster's partials (+ the new keys in cluster 0), finalize
  const int ITEMS = nrow * 16;                    // (row, 4-dim quad)
  constexpr int MAXI = RPO * 16;
  constexpr int TPI = MAXI >= 256 ? 1 : 256 / MAXI;      // only C = 16 (8 rows per rank) splits an item's sources
  constexpr int IPT = MAXI >= 256 ? (MAXI + 255) / 256 : 1;   // items per thread (the last pass may be partial)
  float* comb = reinterpret_cast<float*>(smem + 32768);   // aliases the ring, past the staging area
  const uint8_t* recv = smem + Y::OFF_RECV;
  cp_wait_all();   // gate rows (each thread's own copies; the barrier below publishes them)
  bar_sync(1, 256);

  auto gate_sig = [&](int rl, int dq) -> float4 {   // sigmoid of the 4 gate values of item (rl, dq)
    const uint2 gr = *reinterpret_cast<const uint2*>(gate_s + rl * 128 + dq * 8);
    return make_float4(rcpf(1.f + __expf(-bf_lo(gr.x))), rcpf(1.f + __expf(-bf_hi(gr.x))),
                       rcpf(1.f + __expf(-bf_lo(gr.y))), rcpf(1.f + __expf(-bf_hi(gr.y))));
  };
  auto finalize_s = [&](float4 acc, int rl, int dq, bool act, float4 sg) {
    acc.x *= vscale; acc.y *= vscale; acc.z *= vscale; acc.w *= vscale;
    float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    if (act) {
      const int row = row0 + rl;
      const int jq = row >> 4;
      const int head = 16 * hp + (row & 15);
      const size_t tok = (size_t)b * L + jq;
      __nv_bfloat162 o01 = __floats2bfloat162_rn(acc.x * rs * sg.x, acc.y * rs * sg.y), o23 = __floats2bfloat162_rn(acc.z * rs * sg.z, acc.w * rs * sg.w);
      uint2 ov;
      ov.x = *reinterpret_cast<uint32_t*>(&o01);
      ov.y = *reinterpret_cast<uint32_t*>(&o23);
      *reinterpret_cast<uint2*>(p.out + tok * (size_t)p.Hq * 64 + head * 64 + 4 * dq) = ov;
    }
  };
  auto finalize = [&](float4 acc, int rl, int dq, bool act) {
    acc.x *= vscale; acc.y *= vscale; acc.z *= vscale; acc.w *= vscale;
    float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    if (act) {
      const int row = row0 + rl;
      const int jq = row >> 4;
      const int head = 16 * hp + (row & 15);
      const size_t tok = (size_t)b * L + jq;
      const uint2 gr = *reinterpret_cast<const uint2*>(gate_s + rl * 128 + dq * 8);
      const float y0 = acc.x * rs * rcpf(1.f + __expf(-bf_lo(gr.x))), y1 = acc.y * rs * rcpf(1.f + __expf(-bf_hi(gr.x)));
      const float y2 = acc.z * rs * rcpf(1.f + __expf(-bf_lo(gr.y))), y3 = acc.w * rs * rcpf(1.f + __expf(-bf_hi(gr.y)));
      __nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1), o23 = __floats2bfloat162_rn(y2, y3);
      uint2 ov;
      ov.x = *reinterpret_cast<uint32_t*>(&o01);
      ov.y = *reinterpret_cast<uint32_t*>(&o23);
      *reinterpret_cast<uint2*>(p.out + tok * (size_t)p.Hq * 64 + head * 64 + 4 * dq) = ov;
    }
  };

  // new keys' contribution (normalized partial over each row's causal new keys, cluster 0 only), for every item of
  // this thread, while the partials are in flight
  float nMs[IPT];
  float4 nAs[IPT], sgs[IPT];
#pragma unroll
  for (int it = 0; it < IPT; ++it) {
    const int t = it * 256 + tid;
    const int item = (TPI > 1) ? t % ITEMS : (t < ITEMS ? t : 0);
    const int rl = item >> 4, dq = item & 15;
    const int row = row0 + rl;
    sgs[it] = gate_sig(rl, dq);
    float nM = -INFINITY;
    float4 nA = make_float4(0.f, 0.f, 0.f, 0.f);
    if (new_here) {
      const int jq = row >> 4;
      const int hl = row & 15, e = hl >> 3;
      const uint2 qrw = *reinterpret_cast<const uint2*>(qkv_b + (size_t)jq * p.W + (16 * hp + hl) * 64 + 4 * dq);
      float q0 = bf_lo(qrw.x), q1 = bf_hi(qrw.x), q2 = bf_lo(qrw.y), q3 = bf_hi(qrw.y);
      float ss = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
      const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
      q0 *= r; q1 *= r; q2 *= r; q3 *= r;
      if (p.use_rope) {
        const float2 cs0 = s_rope[jq * 32 + 2 * dq], cs1 = s_rope[jq * 32 + 2 * dq + 1];
        const float a0 = q0 * cs0.x - q1 * cs0.y, a1 = q0 * cs0.y + q1 * cs0.x;
        const float a2 = q2 * cs1.x - q3 * cs1.y, a3 = q2 * cs1.y + q3 * cs1.x;
        q0 = a0; q1 = a1; q2 = a2; q3 = a3;
      }
      // the reference rounds the normalized query to FP8 before the product
      {
        const uint32_t q8 = pack_fp8x4(q0, q1, q2, q3);
        const float4 qf = e4m3x4tof(q8);
        q0 = qf.x; q1 = qf.y; q2 = qf.z; q3 = qf.w;
      }
      float xs[L];
#pragma unroll
      for (int j = 0; j < L; ++j) {
        const float4 kf = e4m3x4tof(*reinterpret_cast<const uint32_t*>(newkv + j * 256 + e * 64 + 4 * dq));
        float d = q0 * kf.x + q1 * kf.y + q2 * kf.z + q3 * kf.w;
        d += __shfl_xor_sync(FULLMASK, d, 1); d += __shfl_xor_sync(FULLMASK, d, 2);
        d += __shfl_xor_sync(FULLMASK, d, 4); d += __shfl_xor_sync(FULLMASK, d, 8);
        xs[j] = (j <= jq) ? d * sl2 : -INFINITY;
        nM = fmaxf(nM, xs[j]);
      }
      float nW = 0.f;
#pragma unroll
      for (int j = 0; j < L; ++j) {
        if (j <= jq) {
          const float pj = ex2f(xs[j] - nM);
          nW += pj;
          const float4 vfv = e4m3x4tof(*reinterpret_cast<const uint32_t*>(newkv + j * 256 + 128 + e * 64 + 4 * dq));
          nA.x = fmaf(pj, vfv.x, nA.x); nA.y = fmaf(pj, vfv.y, nA.y); nA.z = fmaf(pj, vfv.z, nA.z); nA.w = fmaf(pj, vfv.w, nA.w);
        }
      }
      nM = nM + __log2f(nW);
      const float inv = rcpf(nW);
      nA.x *= inv; nA.y *= inv; nA.z *= inv; nA.w *= inv;
    }
    nMs[it] = nM; nAs[it] = nA;
  }
  mbar_wait(bar_recv, 0);
#pragma unroll
  for (int it = 0; it < IPT; ++it) {
    const int t = it * 256 + tid;
    const bool act_i = (TPI > 1) || t < ITEMS;       // inactive passes compute row 0 and store nothing
    const int item = (TPI > 1) ? t % ITEMS : (act_i ? t : 0), sub = (TPI > 1) ? t / ITEMS : 0;
    const int rl = item >> 4, dq = item & 15;
    const int row = row0 + rl;
    float nM = -INFINITY;
    float4 nA = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < IPT; ++k) if (k == it) { nM = nMs[k]; nA = nAs[k]; }
    // partial s of this row: f16 dims 4dq..4dq+3 sit at lanes c4 = 2(dq&1), 2(dq&1)+1, word j = dq >> 1
    const int wofs = (2 * (dq & 1)) * 32 + (dq >> 1) * 4;
    constexpr int NSRC = C / TPI;
    float lv[NSRC];
    uint32_t w01[NSRC], w23[NSRC];
#pragma unroll
    for (int u = 0; u < NSRC; ++u) {
      const int sidx = sub + u * TPI;
      lv[u] = *reinterpret_cast<const float*>(recv + (sidx * nrow + rl) * Y::REC + 128);
      const uint8_t* rp = recv + (sidx * nrow + rl) * Y::REC + wofs;
      w01[u] = *reinterpret_cast<const uint32_t*>(rp);
      w23[u] = *reinterpret_cast<const uint32_t*>(rp + 32);
    }
    float M = (sub == 0) ? nM : -INFINITY;
#pragma unroll
    for (int u = 0; u < NSRC; ++u) M = fmaxf(M, lv[u]);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float wsum = 0.f;
    if (M != -INFINITY) {
      if (sub == 0 && nM != -INFINITY) {
        const float f = ex2f(nM - M);
        acc.x = f * nA.x; acc.y = f * nA.y; acc.z = f * nA.z; acc.w = f * nA.w;
        wsum = f;
      }
#pragma unroll
      for (int u = 0; u < NSRC; ++u) {
        const float wv = (lv[u] == -INFINITY) ? 0.f : ex2f(lv[u] - M);
        const float4 ov = h4tof(make_uint2(w01[u], w23[u]));
        acc.x = fmaf(wv, ov.x, acc.x); acc.y = fmaf(wv, ov.y, acc.y); acc.z = fmaf(wv, ov.z, acc.z); acc.w = fmaf(wv, ov.w, acc.w);
        wsum += wv;
      }
    }
    if constexpr (TPI > 1) {
      // combine the TPI partial sums of each item (comb aliases the ring)
      {
        float* cb = comb + t * 6;
        cb[0] = M; cb[1] = wsum; cb[2] = acc.x; cb[3] = acc.y; cb[4] = acc.z; cb[5] = acc.w;
      }
      bar_sync(1, 256);
      if (sub == 0) {
        float Mt = M;
#pragma unroll
        for (int u = 1; u < TPI; ++u) Mt = fmaxf(Mt, comb[(u * ITEMS + item) * 6]);
        float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f);
        float w2 = 0.f;
        if (Mt != -INFINITY) {
#pragma unroll
          for (int u = 0; u < TPI; ++u) {
            const float* cb = comb + (u * ITEMS + item) * 6;
            const float f = (cb[0] == -INFINITY) ? 0.f : ex2f(cb[0] - Mt);
            w2 = fmaf(f, cb[1], w2);
            a2.x = fmaf(f, cb[2], a2.x); a2.y = fmaf(f, cb[3], a2.y); a2.z = fmaf(f, cb[4], a2.z); a2.w = fmaf(f, cb[5], a2.w);
          }
        }
        M = Mt; wsum = w2; acc = a2;
      }
    }
    const float inv = wsum > 0.f ? rcpf(wsum) : 0.f;
    acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
    const bool own = (sub == 0) && act_i;
    if (p.NCL == 1) {
      float4 sg = sgs[0];
#pragma unroll
      for (int k = 0; k < IPT; ++k) if (k == it) sg = sgs[k];
      finalize_s(acc, rl, dq, own, sg);
    } else if (own) {
      float* wo = p.ws_o + (((size_t)vr * p.NCL + cl) * ROWS + row) * 64;
      *reinterpret_cast<float4*>(wo + 4 * dq) = acc;
      if (dq == 0) p.ws_lse[((size_t)vr * p.NCL + cl) * ROWS + row] = wsum > 0.f ? M + __log2f(wsum) : -INFINITY;
    }
  }

  if (p.NCL > 1) {
    bar_sync(1, 256);                           // every owner thread's partial is written ...
    if (tid == 0) {
      // release (cumulative over the barrier) and acquire in one atomic; the last arrival resets the counter
      int old;
      int* ctr = p.counters + (size_t)vr * C + crank;
      asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ctr) : "memory");
      const int last = (old == p.NCL - 1);
      if (last) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;\n" :: "l"(ctr) : "memory");
      *flag = last;
    }
    bar_sync(1, 256);
    if (*flag) {
      // every item's loads of a batch of cluster partials are issued before any use (one L2 round trip per batch)
      constexpr int IT2 = (MAXI + 255) / 256;
      constexpr int KB = (16 / IT2) > 0 ? (16 / IT2) : 1;
      float Ms[IT2], ws2[IT2];
      float4 accs[IT2];
#pragma unroll
      for (int it = 0; it < IT2; ++it) { Ms[it] = -INFINITY; ws2[it] = 0.f; accs[it] = make_float4(0.f, 0.f, 0.f, 0.f); }
      for (int k0 = 0; k0 < p.NCL; k0 += KB) {
        float lk[IT2][KB];
        float4 ok[IT2][KB];
#pragma unroll
        for (int it = 0; it < IT2; ++it) {
          const int itm = it * 256 + tid;
          const int row = row0 + ((itm < ITEMS) ? (itm >> 4) : 0), dq = itm & 15;
#pragma unroll
          for (int k = 0; k < KB; ++k) {
            lk[it][k] = -INFINITY;
            ok[it][k] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k0 + k < p.NCL) {
              lk[it][k] = __ldcg(p.ws_lse + ((size_t)vr * p.NCL + k0 + k) * ROWS + row);
              ok[it][k] = __ldcg(reinterpret_cast<const float4*>(p.ws_o + (((size_t)vr * p.NCL + k0 + k) * ROWS + row) * 64) + dq);
            }
          }
        }
#pragma unroll
        for (int it = 0; it < IT2; ++it) {
          float Mb = Ms[it];
#pragma unroll
          for (int k = 0; k < KB; ++k) Mb = fmaxf(Mb, lk[it][k]);
          if (Mb != -INFINITY) {
            const float a = (Ms[it] == -INFINITY) ? 0.f : ex2f(Ms[it] - Mb);
            float4 acc = accs[it];
            float wsum = ws2[it] * a;
            acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
#pragma unroll
            for (int k = 0; k < KB; ++k) {
              const float wk = (lk[it][k] == -INFINITY) ? 0.f : ex2f(lk[it][k] - Mb);
              acc.x = fmaf(wk, ok[it][k].x, acc.x); acc.y = fmaf(wk, ok[it][k].y, acc.y);
              acc.z = fmaf(wk, ok[it][k].z, acc.z); acc.w = fmaf(wk, ok[it][k].w, acc.w);
              wsum += wk;
            }
            accs[it] = acc; ws2[it] = wsum; Ms[it] = Mb;
          }
        }
      }
#pragma unroll
      for (int it = 0; it < IT2; ++it) {
        const int itm = it * 256 + tid;
        const bool act = itm < ITEMS;
        const float inv = ws2[it] > 0.f ? rcpf(ws2[it]) : 0.f;
        float4 acc = accs[it];
        acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
        finalize(acc, act ? (itm >> 4) : 0, itm & 15, act);
      }
    }
  }
  if (tid < C) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");   // staging read before exit
}

template <int NST, int C>
static void launch_vl(const Params& prm, int grid, cudaStream_t st) {
  constexpr int smem = VL<NST, C>::TOTAL;
  auto kern = vl_kernel<NST, C>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, prm);
}
template <int NST, int C>
static int max_clusters_vl() {
  constexpr int smem = VL<NST, C>::TOTAL;
  auto kern = vl_kernel<NST, C>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C * 64, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = -1;
  cudaOccupancyMaxActiveClusters(&n, kern, &cfg);
  return n;
}

#define V6_LIST(X) X(4, 1)
void launch_v6_any(int nst, int C, const Params& prm, int grid, cudaStream_t st) {
#define X(N, CC) if (nst == N && C == CC) { launch_vl<N, CC>(prm, grid, st); return; }
  V6_LIST(X)
#undef X
}
int max_clusters_v6_any(int nst, int C) {
#define X(N, CC) if (nst == N && C == CC) return max_clusters_vl<N, CC>();
  V6_LIST(X)
#undef X
  return -1;
}
int smem_v6_any(int nst, int C) {
#define X(N, CC) if (nst == N && C == CC) return VL<N, CC>::TOTAL;
  V6_LIST(X)
#undef X
  return -1;
}

}  // namespace att6v1
void run_v6(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
            torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor inv_freq, torch::Tensor out, torch::Tensor wsr, torch::Tensor ctr64,
            int64_t B, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t S, double sm_scale_log2, double eps) {
  att6v1::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>(); p.page_table = page_table.data_ptr<int>();
  p.k_cache = (uint8_t*)k_cache.data_ptr(); p.v_cache = (uint8_t*)v_cache.data_ptr();
  p.k_scale_p = k_scale.data_ptr<float>(); p.v_scale_p = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); p.ws_o = nullptr; p.ws_lse = nullptr; p.counters = nullptr;
  p.wsr = (uint8_t*)wsr.data_ptr(); p.ctr64 = reinterpret_cast<unsigned long long*>(ctr64.data_ptr<int64_t>());
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.NP = (int)(Hkv / 2); p.W = (int)qkv.size(-1);
  p.max_pages = (int)page_table.size(1); p.page_shift = (int)page_shift; p.window = 0;
  p.S = (int)S; p.NCL = (int)S; p.use_rope = 0;
  p.rpf = (S >= 128) ? 1 : 2;
  p.sm_scale_log2 = (float)sm_scale_log2; p.eps = (float)eps;
  TORCH_CHECK((S >= 128 && S <= 144) || (S >= 64 && S <= 72), "run_v6: needs 128..144 or 64..72 chunks per unit");
  att6v1::launch_v6_any(4, 1, p, (int)(S * B * (Hkv / 2)), at::cuda::getCurrentCUDAStream());
}



int64_t vl_maxcl(int64_t C) { return att1vl::max_clusters_vl_any(4, (int)C); }

void run_vl(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
            torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_lse, torch::Tensor counters,
            int64_t B, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t S, int64_t C, int64_t NCL,
            int64_t use_rope, double sm_scale_log2, double eps) {
  att1vl::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()); p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>(); p.page_table = page_table.data_ptr<int>();
  p.k_cache = (uint8_t*)k_cache.data_ptr(); p.v_cache = (uint8_t*)v_cache.data_ptr();
  p.k_scale_p = k_scale.data_ptr<float>(); p.v_scale_p = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); p.ws_o = ws_o.data_ptr<float>(); p.ws_lse = ws_lse.data_ptr<float>();
  p.counters = counters.data_ptr<int>();
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.NP = (int)(Hkv / 2); p.W = (int)qkv.size(-1);
  p.max_pages = (int)page_table.size(1); p.page_shift = (int)page_shift; p.window = (int)window;
  p.S = (int)S; p.NCL = (int)NCL; p.use_rope = (int)use_rope;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
  p.sm_scale_log2 = (float)sm_scale_log2; p.eps = (float)eps;
  att1vl::launch_vl_any(4, (int)C, p, (int)(S * B * (Hkv / 2)), at::cuda::getCurrentCUDAStream());
}

#ifndef DFA_D
#define DFA_D 3
#endif

// ============================== att-1: 128-key verify kernel for full layers (vl82p) ==============================
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>
#ifndef VL_SB2
#define VL_SB2 1
#endif
#ifndef VL_SB2FD
#define VL_SB2FD 0
#endif
namespace att1vf {


#ifndef FULLMASK
#define FULLMASK 0xffffffffu
#endif
#ifndef VL_CPAD
#define VL_CPAD 1     // ints between finalizer counters
#endif
#ifndef VL_SLEEP
#define VL_SLEEP 20
#endif

struct Params {
  const __nv_bfloat16* qkv;
  const int64_t* cache_loc;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale_p;
  const float* v_scale_p;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_o;
  float* ws_lse;
  int* counters;
  long long* dbg;
  int B, Hq, Hkv, NP, W;
  int max_pages, page_shift;
  int window;
  int S, NCL;
  int use_rope;
  float sm_scale_log2;
  float eps;
  int off32;
};


__device__ __forceinline__ uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_async16_full(uint32_t dst, const void* src) {
#ifdef VL_KV_EF   // read-once K/V rows: L2 evict_first
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#endif
}
__device__ __forceinline__ void st_el_v4(void* ptr, uint4 v) {   // partials: L2 evict_last (read back by the finalizers)
#ifndef VL_PST_NOEL
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
  __stcg(reinterpret_cast<uint4*>(ptr), v);
#endif
}
__device__ __forceinline__ void st_el_f32(float* ptr, float v) {
#ifndef VL_PST_NOEL
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;\n" :: "l"(ptr), "f"(v), "l"(pol) : "memory");
#else
  __stcg(ptr, v);
#endif
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t e4m3_lo(uint32_t w) {
  uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t e4m3_hi(uint32_t w) {
  uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t h2pack(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ float rcpf(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t ex2_h2(uint32_t x) { uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y; }
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t y; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y; }
__device__ __forceinline__ float h2sum(uint32_t x) {
  float a, b;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;}\n" : "=f"(a), "=f"(b) : "r"(x));
  return a + b;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float4 h4tof(uint2 h) {
  const __half2 a = *reinterpret_cast<const __half2*>(&h.x), b = *reinterpret_cast<const __half2*>(&h.y);
  const float2 fa = __half22float2(a), fb = __half22float2(b);
  return make_float4(fa.x, fa.y, fb.x, fb.y);
}
__device__ __forceinline__ float4 e4m3x4tof(uint32_t w) { return h4tof(make_uint2(e4m3_lo(w), e4m3_hi(w))); }

// cos/sin of fp32(pos * inv_freq) (the reference's rounding), range-reduced in double
__device__ __forceinline__ void rope_cs(int pos, float inv_f, float& cs, float& sn) {
  const double a = (double)__fmul_rn((float)pos, inv_f);
  const double k = rint(a * 0.15915494309189535);
  const float r = (float)fma(-k, 6.283185307179586, a);
  __sincosf(r, &sn, &cs);
}
__device__ __forceinline__ int lookup_row(const Params& p, int b, int tok) {
  const int pg = __ldg(p.page_table + (size_t)b * p.max_pages + (tok >> p.page_shift));
  return (pg << p.page_shift) | (tok & ((1 << p.page_shift) - 1));
}

// ---- cluster / mbarrier
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async_v4b(uint32_t ra, uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(ra), "r"(x), "r"(y), "r"(z), "r"(w), "r"(rmbar) : "memory");
}
__device__ __forceinline__ void st_async_f32(uint32_t ra, float x, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" :: "r"(ra), "r"(__float_as_uint(x)), "r"(rmbar) : "memory");
}
__device__ __forceinline__ void bulk_s2c(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t mbar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "r"(src), "r"(bytes), "r"(mbar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t a, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t a, int phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(phase) : "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ int cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return (int)r; }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

// ---- wgmma
__device__ __forceinline__ uint64_t make_desc(uint32_t addr, uint32_t lbo, uint32_t sbo, int swz) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)((lbo >> 4) & 0x3FFF) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFF) << 32;
  d |= (uint64_t)swz << 62;
  return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void fence_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void fence_u(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// S[64x64] (+)= Q[64 x 32 e4m3] * K[64 keys x 32 e4m3]^T, both from shared memory
__device__ __forceinline__ void wgmma_qkss64(float* d, uint64_t adesc, uint64_t bdesc, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(adesc), "l"(bdesc), "r"(acc));
}
// O[64x64] += P[64 x 16 f16, registers] * V[16 keys x 64 f16, MN-major smem]
__device__ __forceinline__ void wgmma_pv(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}

// ===================================================================================================
// Shared memory layout
// ===================================================================================================
// S[64x128] (+)= Q[64 x 32 e4m3] * K[128 keys x 32 e4m3]^T, both from shared memory
__device__ __forceinline__ void wgmma_qkss128(float* d, uint64_t adesc, uint64_t bdesc, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(adesc), "l"(bdesc), "r"(acc));
}
// S[64x128] f16 (+)= Q[64 x 32 e4m3] * K[128 keys x 32 e4m3]^T; d[2j] = (row g, cols 8j+2c4, +1), d[2j+1] = row g+8
__device__ __forceinline__ void wgmma_qkss128h(uint32_t* d, uint64_t adesc, uint64_t bdesc, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "l"(adesc), "l"(bdesc), "r"(acc));
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ float h_lo(uint32_t a) { float r; asm("{.reg .f16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, l;}" : "=f"(r) : "r"(a)); return r; }
__device__ __forceinline__ float h_hi(uint32_t a) { float r; asm("{.reg .f16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, h;}" : "=f"(r) : "r"(a)); return r; }
// 4 e4m3 bytes from two f16x2 (h0 -> bytes 0,1; h1 -> bytes 2,3)
__device__ __forceinline__ uint32_t e4m3x4_hh(uint32_t h0, uint32_t h1) {
  uint32_t r;
  asm("{\n .reg .b16 l, u;\n cvt.rn.satfinite.e4m3x2.f16x2 l, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 u, %2;\n"
      " mov.b32 %0, {l, u};\n}\n" : "=r"(r) : "r"(h0), "r"(h1));
  return r;
}
// mbarrier arrive as ONE predicated instruction (a lane-0 'if' around it splits the step into basic blocks)
__device__ __forceinline__ void mbar_arrive_if(uint32_t a, bool c) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(a), "r"((int)c) : "memory");
}
// S[64x8] (+)= Q[64 x 32 e4m3] * Knew[8 keys x 32 e4m3]^T
__device__ __forceinline__ void wgmma_qkss8(float* d, uint64_t adesc, uint64_t bdesc, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(adesc), "l"(bdesc), "r"(acc));
}
// O[64x64] += P[64 x 32 e4m3, registers] * V^T[64 dims x 32 keys e4m3, K-major smem]
__device__ __forceinline__ void wgmma_pv8(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
// O[64x72] += P[64 x 32 e4m3, registers] * V^T[72 rows x 32 keys e4m3, K-major smem] (8 of the rows are ones)
__device__ __forceinline__ void wgmma_pv72(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
    " {%36,%37,%38,%39}, %40, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
// 4 floats -> 4 e4m3 bytes (a in the low byte) via f16x2: both conversions stay off the MUFU pipe
__device__ __forceinline__ uint32_t e4m3x4_h(float a, float b, float c, float d) {
  __half2_raw h0, h1;
  const uint32_t u0 = h2pack(a, b), u1 = h2pack(c, d);
  h0.x = (unsigned short)(u0 & 0xffff); h0.y = (unsigned short)(u0 >> 16);
  h1.x = (unsigned short)(u1 & 0xffff); h1.y = (unsigned short)(u1 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(h0, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(h1, __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
// out[j] byte i = in[i] byte j
__device__ __forceinline__ void transpose4(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
                                           uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
  uint32_t t0 = __byte_perm(i0, i1, 0x5140), t1 = __byte_perm(i0, i1, 0x7362);
  uint32_t t2 = __byte_perm(i2, i3, 0x5140), t3 = __byte_perm(i2, i3, 0x7362);
  o0 = __byte_perm(t0, t2, 0x5410); o1 = __byte_perm(t0, t2, 0x7632);
  o2 = __byte_perm(t1, t3, 0x5410); o3 = __byte_perm(t1, t3, 0x7632);
}

// ===================================================================================================
// Shared memory layout (128-key tiles, FP8 PV)
// ===================================================================================================
template <int NST, int C>
struct VL {
  static constexpr int KN = 128;
  static constexpr int ROWS = 128;
  // most rows a CTA finalizes: cluster rank r of a sliding plan rows [128r/C, 128(r+1)/C); C = 1 (full layers, S >= 2
  // CTAs per unit, each finalizes rows [128c/S, 128(c+1)/S)) at most 64
  static constexpr int RPO = (C == 1) ? 64 : (ROWS + C - 1) / C;
  static constexpr int KVS = KN * 256;           // K/V ring slot: K (128 x 128 B, 128B swizzle) | V raw (same)
  static constexpr int VTS = 144 * 128;          // V^T buffer: per head [64 x 128 B] V^T | [8 x 128 B] ones (E4M3 1.0)
  static constexpr int NVT = 3;                  // V^T buffers (tile t uses t % 3): V(t) is transposed during step t-1
  static constexpr int OFF_VT = NST * KVS;
  static constexpr int OFF_MINI = OFF_VT + NVT * VTS;  // new keys: K [8 x 128 B] | V f16 head 0 [16 x 128 B] | head 1
  static constexpr int OFF_QT = OFF_MINI + 5120; // [2 heads][64 rows x 64 B] FP8 Q, 64B swizzle
  static constexpr int REC = 144;                       // partial row record: f16 O (permuted, 128 B) | lse | pad
  static constexpr int OFF_RECV = OFF_QT + 2 * 4096;     // [C src][rows of this rank][REC] partials pushed by the cluster
  static constexpr int OFF_GATE = OFF_RECV + (C == 1 ? 0 : C * RPO * REC); // [RPO][128 B] gate (C = 1: no receive area)
  static constexpr int OFF_ROPE = OFF_GATE + RPO * 128;  // [8 tokens][32] (cos, sin)
  static constexpr int OFF_BAR = OFF_ROPE + 8 * 32 * 8;  // full[NST], kvempty[NST], vready[2], vtempty[2], recv
  static constexpr int OFF_FLAG = OFF_BAR + (2 * NST + 2 * NVT + 1) * 8;
  static constexpr int NPT = 5;                          // page-entry ring slots (tiles u .. u+4 live at once)
  static constexpr int OFF_PT = OFF_FLAG + 16;           // page entries: ring of NPT tiles x 128 (tile u in slot u % NPT)
  static constexpr int TOTAL = OFF_PT + NPT * KN * 4;
};

// ===================================================================================================
// The kernel. Rows: r = 16 * token + 8 * h + head-in-group (token-major); warpgroup h's wgmma row m = 8 * token + qh.
// ===================================================================================================
#ifndef VL_PREG
#define VL_PREG 56
#define VL_CREG 224
#endif
template <int NST, int C, int FS = 0>
__global__ void __launch_bounds__(384, 1) vl_kernel(const Params p) {
  using Y = VL<NST, C>;
  constexpr int L = 8, KN = Y::KN, ROWS = 128, RPO = Y::RPO, KVS = Y::KVS, VTS = Y::VTS;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + Y::OFF_BAR, bar_kvempty = bar_full + 8 * NST, bar_vready = bar_full + 16 * NST;
  const uint32_t bar_vtempty = bar_vready + 8 * Y::NVT, bar_recv = bar_vready + 16 * Y::NVT;
  uint8_t* gate_s = smem + Y::OFF_GATE;
  float2* s_rope = reinterpret_cast<float2*>(smem + Y::OFF_ROPE);
  int* flag = reinterpret_cast<int*>(smem + Y::OFF_FLAG);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // C = 1: full layers (window 0), p.S CTAs per unit, each also finalizes a slice of the unit's rows (FD).
  // C >= 2: sliding plans only (S = C, one cluster per unit merged in DSMEM, window != 0).
  constexpr bool FD = (C == 1);
  const int S_ = FD ? (FS > 0 ? FS : p.S) : C;
  constexpr bool WIN_ = !FD;
  const int vr = blockIdx.x / S_, chunk = blockIdx.x - vr * S_;
  const int b = vr / (FS > 0 ? 1 : p.NP), hp = vr - b * (FS > 0 ? 1 : p.NP);
  const int crank = (C > 1) ? cluster_rank() : 0;
  const int fpart = FD ? chunk : crank, fparts = FD ? S_ : C;
  const int row0 = (fpart * ROWS) / fparts, nrow = ((fpart + 1) * ROWS) / fparts - row0;   // the rows this CTA finalizes
  const size_t rowstride = (size_t)(FS > 0 ? 2 : p.Hkv) * 64;
  const __nv_bfloat16* qkv_b = p.qkv + (size_t)b * L * (FS > 0 ? 2304 : p.W);

  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NST; ++i) { mbar_init(bar_full + 8 * i, 128); mbar_init(bar_kvempty + 8 * i, 8); }
    for (int i = 0; i < Y::NVT; ++i) { mbar_init(bar_vready + 8 * i, 4); mbar_init(bar_vtempty + 8 * i, 8); }
    if (!FD) {
      mbar_init(bar_recv, 1);
      mbar_expect_tx(bar_recv, (uint32_t)(C * nrow * Y::REC));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const int seq = __ldg(p.seq_lens + b);
  __syncthreads();
  // relaxed: fence.mbarrier_init above already orders the barrier inits (the release form waits for the seq load)
  if (C > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

  // ---- cached key range of this chunk. sliding: 128-key tiles from the window start (needs seq). full: tiles over
  // every position the page table can hold (a shape), so a chunk's page entries can be fetched before seq arrives.
  const int kmax = p.max_pages << (FS > 0 ? 0 : p.page_shift);
  const int k_lo = WIN_ ? max(0, seq - p.window + 1) : 0;
  const int n_t = WIN_ ? (seq - k_lo + KN - 1) / KN : (kmax + KN - 1) / KN;
#ifndef VL_NEWW
#define VL_NEWW 2    // measured: 2 beats 1 (cold v16s -0.3, v32s -0.3 us) and 3 (v32s +0.3)
#endif
  const int T_ = WIN_ ? n_t + VL_NEWW : n_t;   // the new keys (after the loop) weigh VL_NEWW tiles of the last chunk      // sliding: the new keys (after the loop) count as one tile of the last chunk
  const int t_lo = (chunk * T_) / S_, t_hi = min(n_t, ((chunk + 1) * T_) / S_);
  const int r_lo = k_lo + t_lo * KN;
  const int r_hi_s = min(WIN_ ? seq : kmax, k_lo + t_hi * KN);   // end of this chunk's cached range (full: static)
  const int r_hi = min(r_hi_s, seq);
  const int my_t = max(0, min(t_hi - t_lo, (r_hi - r_lo + KN - 1) / KN));   // tiles gathered from the cache
  const bool has_new = (chunk == S_ - 1);        // this CTA also attends to the block's 8 new keys (and stores them)

  if (warp < 8) {   // consumers first in the source, the producer in the else branch: ptxas lays the producer out first
  // ================= consumers (256 threads)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(VL_CREG) : "memory");
  const int h = __shfl_sync(FULLMASK, warp >> 2, 0);   // warp-uniform: wgmma descriptors stay in uniform registers
  const int w = warp & 3;
  const int g = lane >> 2, c4 = lane & 3;
  const float kscale = __ldg(p.k_scale_p), vscale = __ldg(p.v_scale_p);
  // query half-row of this thread: qr = tid >> 1 = 16 * token + head-in-pair, dims 32 * part ..
  const int qr = tid >> 1, part = tid & 1;
  const int qj = qr >> 4, qhl = qr & 15;
  uint4 qraw[4];
  {
    const uint4* src = reinterpret_cast<const uint4*>(qkv_b + (size_t)qj * (FS > 0 ? 2304 : p.W) + (16 * hp + qhl) * 64 + 32 * part);
#pragma unroll
    for (int i = 0; i < 4; ++i) qraw[i] = __ldg(src + i);
  }
  const float my_freq = (FS > 0 ? 0 : p.use_rope) ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  // new keys/values: token nj = tid >> 5, kind (0 K, 1 V), head e, 8-dim chunk q8
  const int nj = tid >> 5, nkind = (tid >> 4) & 1, ne = (tid >> 3) & 1, nq8 = tid & 7;
  const uint4 nraw = __ldg(reinterpret_cast<const uint4*>(qkv_b + (size_t)nj * (FS > 0 ? 2304 : p.W) + ((FS > 0 ? 16 : p.Hq) + nkind * (FS > 0 ? 2 : p.Hkv) + 2 * hp + ne) * 64 + 8 * nq8));
  const int64_t new_loc = __ldg(p.cache_loc + (size_t)b * L + nj);
  if (has_new && tid < 128) {   // rows 8..15 of the new-key V tiles (f16, both heads) are zero
    const int hh = tid >> 6, rr = 8 + ((tid >> 3) & 7), ch = tid & 7;
    sts128(sbase + Y::OFF_MINI + 1024 + hh * 2048 + rr * 128 + (ch << 4), make_uint4(0, 0, 0, 0));
  }
  if constexpr (FS == 8) {
    // Each lane later converts its own four gate values.
    {
      const int i = tid;
      const int rl = i >> 4, ch = i & 15, row = row0 + rl;
      const __nv_bfloat16* src = qkv_b + (size_t)(row >> 4) * 2304 + 20 * 64 + (row & 15) * 64 + ch * 4;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_u32(gate_s + rl * 128 + ch * 8)), "l"(src) : "memory");
    }
  } else {
  // gate rows of the rows this CTA finalizes
  for (int i = tid; i < nrow * 8; i += 256) {
    const int rl = i >> 3, ch = i & 7, row = row0 + rl;
    const __nv_bfloat16* src = qkv_b + (size_t)(row >> 4) * (FS > 0 ? 2304 : p.W) + (size_t)((FS > 0 ? 16 : p.Hq) + 2 * (FS > 0 ? 2 : p.Hkv)) * 64 + (16 * hp + (row & 15)) * 64 + ch * 8;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(gate_s + rl * 128 + ch * 16)), "l"(src) : "memory");
  }
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  for (int i = tid; i < Y::NVT * 128; i += 256)   // the ones rows after each head's V^T
    sts128(sbase + Y::OFF_VT + (i >> 7) * VTS + ((i >> 6) & 1) * (72 * 128) + 64 * 128 + ((i & 63) << 4),
           make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
  if ((FS > 0 ? 0 : p.use_rope)) {
    float cs, sn;
    rope_cs(seq + (tid >> 5), my_freq, cs, sn);
    s_rope[tid] = make_float2(cs, sn);
  }
  bar_sync(1, 256);

  // ---- queries: RMSNorm, RoPE, FP8 -> Q tile of KV head qhl >> 3 (row m = 8 * token + qh)
  {
    float x[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t wv[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) { x[8 * i + 2 * k] = bf_lo(wv[k]); x[8 * i + 2 * k + 1] = bf_hi(wv[k]); }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(FULLMASK, ss, 1);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
    for (int i = 0; i < 32; ++i) x[i] *= rs;
    if ((FS > 0 ? 0 : p.use_rope)) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float2 cs = s_rope[qj * 32 + 16 * part + i];
        const float a = x[2 * i], bb = x[2 * i + 1];
        x[2 * i] = a * cs.x - bb * cs.y;
        x[2 * i + 1] = a * cs.y + bb * cs.x;
      }
    }
    uint32_t q8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q8[i] = pack_fp8x4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
    const int m = 8 * qj + (qhl & 7);
    const uint32_t qrow = sbase + Y::OFF_QT + (qhl >> 3) * 4096 + (m >> 3) * 512 + (m & 7) * 64;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int k = 2 * part + i;
      sts128(qrow + ((k ^ ((m >> 1) & 3)) << 4), make_uint4(q8[4 * i], q8[4 * i + 1], q8[4 * i + 2], q8[4 * i + 3]));
    }
  }
  // ---- the block's new keys (RMSNorm + RoPE) / values -> FP8: the last chunk's CTA stores them in the cache and
  // keeps them as an 8-key mini tile (K: 8 rows x 128 B; V: f16, 16 rows per head with rows 8..15 zero)
  if (has_new) {
    float x[8];
    const uint32_t wv[4] = {nraw.x, nraw.y, nraw.z, nraw.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) { x[2 * k] = bf_lo(wv[k]); x[2 * k + 1] = bf_hi(wv[k]); }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(FULLMASK, ss, 1);
    ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4);
    float sc = 1.f / vscale;
    if (nkind == 0) {
      const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= rs;
      if ((FS > 0 ? 0 : p.use_rope)) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 cs = s_rope[nj * 32 + 4 * nq8 + i];
          const float a = x[2 * i], bb = x[2 * i + 1];
          x[2 * i] = a * cs.x - bb * cs.y;
          x[2 * i + 1] = a * cs.y + bb * cs.x;
        }
      }
      sc = 1.f / kscale;
    }
    const uint32_t w0 = pack_fp8x4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
    const uint32_t w1 = pack_fp8x4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
    if (nkind == 0) {
      const int ch = 4 * ne + (nq8 >> 1);
      asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" :: "r"(sbase + Y::OFF_MINI + nj * 128 + ((ch ^ (nj & 7)) << 4) + 8 * (nq8 & 1)), "r"(w0), "r"(w1) : "memory");
    } else {
      sts128(sbase + Y::OFF_MINI + 1024 + ne * 2048 + nj * 128 + ((nq8 ^ (nj & 7)) << 4), make_uint4(e4m3_lo(w0), e4m3_hi(w0), e4m3_lo(w1), e4m3_hi(w1)));
    }
    uint8_t* dst = (nkind ? p.v_cache : p.k_cache) + (size_t)new_loc * rowstride + hp * 128 + ne * 64 + 8 * nq8;
    *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
  }
  fence_async_smem();
  bar_sync(1, 256);

  // ================= main loop (warpgroup h = KV head h), 128-key tiles: QK(t+1) || O rescale, PV(t) || softmax(t+1)
  // O (f32) = o[0..31] with the row sums from the ones rows of V^T in o[32..35]. Running max m on a 1/8 grid (log2).
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float m_a = -1e30f, m_b = -1e30f;   // rows token 2w (a), 2w+1 (b)
  const float sl2 = p.sm_scale_log2 * kscale;
  const int lo0 = WIN_ ? (seq - p.window + 1) : -(1 << 30);
  const uint32_t qt_h = sbase + Y::OFF_QT + h * 4096;
  const uint64_t qd0 = make_desc(qt_h, 16, 512, 2), qd1 = make_desc(qt_h + 32, 16, 512, 2);
  uint32_t sA[32], sB[32];      // f16x2 scores of two tiles: QK(t+1) runs on the tensor cores during softmax(t)
  uint32_t pa[4][4] = {};
  float ala = 1.f, alb = 1.f;
  const uint32_t sl2h8 = h2pack(8.f * sl2, 8.f * sl2);
  // ptxas treats a register-A operand as dead once its wgmma is issued; a real read after the retiring wait keeps
  // P live until then, so the next P is never allocated to the in-flight registers (C7513)
  uint32_t keep = 0;
  auto keep_pa = [&]() {
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) keep ^= (pa[kk][0] ^ pa[kk][1]) ^ (pa[kk][2] ^ pa[kk][3]);
  };
  // the same reads, but data-dependent on the softmax's last result: ptxas schedules the retiring wait right before
  // the first instruction that touches an in-flight register, so independent reads would hoist it above the softmax
  auto keep_pa_after = [&](float last) {
    uint32_t k2 = __float_as_uint(last);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) k2 ^= (pa[kk][0] ^ pa[kk][1]) ^ (pa[kk][2] ^ pa[kk][3]);
    keep ^= k2;
  };
  const uint64_t kdesc0 = make_desc(sbase + 64 * h, 16, 1024, 1);
  const uint64_t vtdesc0 = make_desc(sbase + Y::OFF_VT + h * (72 * 128), 16, 1024, 1);
  auto issue_qk = [&](int t, uint32_t (&s)[32]) {
    const uint64_t kd0 = kdesc0 + (uint64_t)((t % NST) * (KVS >> 4)), kd1 = kd0 + 2;
    fence_u<32>(s);
    wg_fence();
    wgmma_qkss128h(s, qd0, kd0, 0);
    wgmma_qkss128h(s, qd1, kd1, 1);
    wg_commit();
  };
  auto issue_pv = [&](int t) {
    const uint64_t vd0 = vtdesc0 + (uint64_t)((t % Y::NVT) * (VTS >> 4));
    fence_f<36>(o);
    fence_u<16>(&pa[0][0]);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      wgmma_pv72(o, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], vd0 + (uint64_t)(kk * 2));   // 32 keys = 32 B per V^T row
    wg_commit();
  };
  // online softmax of cache tile t in packed f16 (s in place): running max/sum (f32), alpha for O, s <- 2^(x - m + 8)
  auto softmax = [&](auto mask_c, int t, uint32_t (&s)[32]) {
    constexpr bool MASK = decltype(mask_c)::value;
    const int t0 = r_lo + t * KN;
    if (MASK && ((t0 + KN > r_hi) || (t0 < lo0 + L - 1))) {
#pragma unroll
      for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          uint32_t km = 0;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int col = 8 * j + 2 * c4 + hh;
            if (t0 + col < r_hi && t0 + col >= lo0 + 2 * w + e2) km |= 0xffffu << (16 * hh);
          }
          s[2 * j + e2] = (s[2 * j + e2] & km) | (0xfc00fc00u & ~km);
        }
    }
    uint32_t ta[8], tb[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { ta[j] = hmax2(s[4 * j], s[4 * j + 2]); tb[j] = hmax2(s[4 * j + 1], s[4 * j + 3]); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { ta[j] = hmax2(ta[j], ta[j + 4]); tb[j] = hmax2(tb[j], tb[j + 4]); }
    const uint32_t xa = hmax2(hmax2(ta[0], ta[2]), hmax2(ta[1], ta[3])), xb = hmax2(hmax2(tb[0], tb[2]), hmax2(tb[1], tb[3]));
    uint32_t mm = hmax2(__byte_perm(xa, xb, 0x5410), __byte_perm(xa, xb, 0x7632));   // (row a max, row b max)
    mm = hmax2(mm, __shfl_xor_sync(FULLMASK, mm, 1));
    mm = hmax2(mm, __shfl_xor_sync(FULLMASK, mm, 2));
    // m on a 1/8 grid, so 8 m is an integer and the f16 offset 1144 - 8 m is exact (|m| <= ~64 for unit-RMS keys)
    const float mna = fmaxf(m_a, ceilf(h_lo(mm) * sl2 * 8.f) * 0.125f), mnb = fmaxf(m_b, ceilf(h_hi(mm) * sl2 * 8.f) * 0.125f);
    ala = ex2f(m_a - mna); alb = ex2f(m_b - mnb);
    m_a = mna; m_b = mnb;
    // P = E4M3 code in the low byte of t = 8 sl2 x + 1144 - 8 m (f16, ulp 1 on [1024, 2048)): c = 8 (x sl2 - m) + 120,
    // worth ~2^(x sl2 - m + 8) (E4M3 exponent/mantissa = piecewise-linear exp2); t < 1024 clamps to code 0.
    // Rows without any key yet (m = -1e30, every score -inf) get a finite offset and code 0.
    const float ca = fminf(1144.f - 8.f * mna, 2000.f), cb = fminf(1144.f - 8.f * mnb, 2000.f);
    const uint32_t ca2 = h2pack(ca, ca), cb2 = h2pack(cb, cb);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      s[2 * j] = hmax2(hfma2(s[2 * j], sl2h8, ca2), 0x64006400u);
      s[2 * j + 1] = hmax2(hfma2(s[2 * j + 1], sl2h8, cb2), 0x64006400u);
    }
  };
  // P (FP8) in the wgmma A layout of each 32-key block: keys 2c4, 2c4+1, 2c4+8, 2c4+9 (+16 for the second half)
  auto pack_p = [&](uint32_t (&s)[32]) {
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      pa[kk][0] = __byte_perm(s[8 * kk], s[8 * kk + 2], 0x6420);       // the codes = low bytes of the f16s
      pa[kk][1] = __byte_perm(s[8 * kk + 1], s[8 * kk + 3], 0x6420);
      pa[kk][2] = __byte_perm(s[8 * kk + 4], s[8 * kk + 6], 0x6420);
      pa[kk][3] = __byte_perm(s[8 * kk + 5], s[8 * kk + 7], 0x6420);
    }
  };
  auto rescale_o = [&]() {
#pragma unroll
    for (int j = 0; j < 9; ++j) { o[4 * j] *= ala; o[4 * j + 1] *= ala; o[4 * j + 2] *= alb; o[4 * j + 3] *= alb; }
  };

  // V(u) -> V^T (E4M3, keys of each 32-key block permuted to the P register order) for this warpgroup's head h, into
  // V^T buffer u % 3 (head 1 after the ones rows): warp w takes keys 32 w .. 32 w + 31 (ldmatrix.trans/prmt/stmatrix)
  const int tg = lane >> 2;
  const uint32_t tr_sa = (tg < 4) ? 0x6420u : 0x7531u, tr_sb = tr_sa ^ 0x1111u;
  const int smq = lane >> 3, smi = lane & 7;
  const int sm_n = (smq & 1) ? (2 * smi + (smi >= 4 ? 1 : 0)) ^ 1 : 2 * smi + (smi >= 4 ? 1 : 0);
  const uint32_t tr_st = sm_n * 128 + (((2 * w + (smq >> 1)) ^ (sm_n & 7)) << 4) + h * (72 * 128);
  const uint32_t tr_ld = (32 * w + lane) * 128;
  auto transpose_v = [&](int u) {
    const uint32_t vraw = sbase + (u % NST) * KVS + KN * 128 + tr_ld, vt = sbase + Y::OFF_VT + (u % Y::NVT) * VTS + tr_st;
    uint32_t r[4][4];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) ldsm_x4_t(r[cc][0], r[cc][1], r[cc][2], r[cc][3], vraw + (((4 * h + cc) ^ (lane & 7)) << 4));
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
      stsm_x4(vt + cc * 2048, __byte_perm(r[cc][0], r[cc][1], tr_sa), __byte_perm(r[cc][0], r[cc][1], tr_sb),
              __byte_perm(r[cc][2], r[cc][3], tr_sa), __byte_perm(r[cc][2], r[cc][3], tr_sb));
  };
  if constexpr (FS == 8) cp_wait_all();
  // Each gate chunk is consumed by the thread that copied it.
  if constexpr (FS == 8) {
    {
      const int i = tid;
      uint2* gp = reinterpret_cast<uint2*>(gate_s + (i >> 4) * 128 + (i & 15) * 8);
      const uint2 gv = *gp;
      *gp = make_uint2(
          h2pack(rcpf(1.f + __expf(-bf_lo(gv.x))), rcpf(1.f + __expf(-bf_hi(gv.x)))),
          h2pack(rcpf(1.f + __expf(-bf_lo(gv.y))), rcpf(1.f + __expf(-bf_hi(gv.y)))));
    }
  } else {
    cp_wait_all();
  for (int i = tid; i < nrow * 8; i += 256) {
    uint4* gp = reinterpret_cast<uint4*>(gate_s + (i >> 3) * 128 + (i & 7) * 16);
    const uint4 gv = *gp;
    const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
    uint32_t sw[4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      sw[q] = h2pack(rcpf(1.f + __expf(-bf_lo(gw[q]))), rcpf(1.f + __expf(-bf_hi(gw[q]))));
    *gp = make_uint4(sw[0], sw[1], sw[2], sw[3]);
  }
  }
  if (my_t > 0) {
    mbar_wait(bar_full, 0);
    issue_qk(0, sA);
    transpose_v(0);
    wg_wait<0>();
    fence_u<32>(sA);
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_kvempty);
    bar_sync(2 + h, 128);
  }
  // step t: S(t) in sc (QK(t) retired), PV(t-1) may still run. QK(t+1) -> sn is issued first and runs during the
  // softmax; after it both are retired (their K slot / V^T buffer go back), then O rescale, P pack, PV(t) issue.
  // The last step's QK reads a stale slot and is discarded: every step issues the same wgmmas, so ptxas keeps them
  // asynchronous (a conditional issue, or retiring only PV(t-1) with wait_group 1, serializes them: C7514/C7515).
  auto step = [&](auto mask_c, int t, uint32_t (&sc)[32], uint32_t (&sn)[32]) {
    const bool more = t + 1 < my_t;
    // one wait at the step start: K/V(t+1) landed. QK(t+1) on the tensor cores while this warp transposes V(t+1)
    // (buffer (t+1) % 3: its last reader PV(t-2) retired in step t-1) and runs the softmax of tile t. The last
    // step transposes a stale slot into a free buffer (keeps the step branch-free).
    if (more) mbar_wait(bar_full + 8 * ((t + 1) % NST), ((t + 1) / NST) & 1);
    issue_qk(t + 1, sn);
    if constexpr (FS == 4) {
      softmax(mask_c, t, sc);
      transpose_v(t + 1);
    } else {
      transpose_v(t + 1);
      softmax(mask_c, t, sc);
    }
    wg_wait<0>();
    fence_f<36>(o);
    fence_u<16>(&pa[0][0]);
    keep_pa_after(__uint_as_float(sc[0] ^ sc[31]));
    fence_u<32>(sn);
    fence_async_smem();                // V^T(t+1) (generic stores) before the async proxy reads it
    __syncwarp();
    mbar_arrive_if(bar_kvempty + 8 * ((t + 1) % NST), lane == 0 && more);   // K(t+1) and V raw(t+1) consumed
    bar_sync(2 + h, 128);              // V^T(t+1) of this head complete (all 4 warps) before PV(t+1)

    rescale_o();
    pack_p(sc);
    issue_pv(t);
  };
  // unconditional pairs (a conditional second step splits the body into blocks ptxas cannot schedule across:
  // +100 clk/tile in cons_bench), the odd tail peeled
  // only the first tile (window start) and the last tile (chunk end) can need masks: they get the masked step, the
  // steady-state pairs carry no mask branch (a never-taken mask branch inside the step cost ~350 clk/tile)
  using MT_ = std::integral_constant<bool, true>;
  using MF_ = std::integral_constant<bool, false>;
  if (my_t > 0) step(MT_{}, 0, sA, sB);
  int t = 1;
  for (; t + 2 < my_t; t += 2) {
    step(MF_{}, t, sB, sA);
    step(MF_{}, t + 1, sA, sB);
  }
  if (t + 1 < my_t) {
    step(MF_{}, t, sB, sA);
    step(MT_{}, t + 1, sA, sB);
  } else if (t < my_t) {
    step(MT_{}, t, sB, sA);
  }
  wg_wait<0>();
  fence_f<36>(o);
  fence_u<16>(&pa[0][0]);
  keep_pa();
  // ---- the 8 new keys (causal) last, merged into the cached keys' partial with an exact max rescale: QK m64n8k32,
  // PV f16 m64n64k16 (keys 8..15 zero) into a separate accumulator. Done after the loop because a wgmma accumulator
  // defined in a data-dependent branch ahead of the loop makes ptxas serialize every wgmma of the kernel
  // (C7511/C7515); the CTA holding the new keys is the unit's last chunk, usually the lightest.
  if (has_new) {
    float sn[4] = {0.f, 0.f, 0.f, 0.f};
    {
      uint64_t nk0 = make_desc(sbase + Y::OFF_MINI + 64 * h, 16, 1024, 1), nk1 = nk0 + 2;
      fence_f<4>(sn);
      wg_fence();
      wgmma_qkss8(sn, qd0, nk0, 0);
      wgmma_qkss8(sn, qd1, nk1, 1);
      wg_commit();
      wg_wait<0>();
      fence_f<4>(sn);
    }
    // sn[e]: row token 2w + (e >> 1), new key 2 c4 + (e & 1); valid iff key <= token (key 0 always is)
#pragma unroll
    for (int e = 0; e < 4; ++e) if (2 * c4 + (e & 1) > 2 * w + (e >> 1)) sn[e] = -INFINITY;
    float mxa = fmaxf(sn[0], sn[1]), mxb = fmaxf(sn[2], sn[3]);
    mxa = fmaxf(mxa, __shfl_xor_sync(FULLMASK, mxa, 1)); mxa = fmaxf(mxa, __shfl_xor_sync(FULLMASK, mxa, 2));
    mxb = fmaxf(mxb, __shfl_xor_sync(FULLMASK, mxb, 1)); mxb = fmaxf(mxb, __shfl_xor_sync(FULLMASK, mxb, 2));
    const float na = fmaxf(m_a, mxa * sl2), nb = fmaxf(m_b, mxb * sl2);     // merged running max
    const float fa = ex2f(m_a - na), fb = ex2f(m_b - nb);                    // rescale of the cached keys' partial
    const float oa = 8.f - na, ob = 8.f - nb;
#pragma unroll
    for (int e = 0; e < 4; ++e) sn[e] = ex2f(fmaf(sn[e], sl2, (e >> 1) ? ob : oa));
    float la = sn[0] + sn[1], lb = sn[2] + sn[3];
    la += __shfl_xor_sync(FULLMASK, la, 1); la += __shfl_xor_sync(FULLMASK, la, 2);
    lb += __shfl_xor_sync(FULLMASK, lb, 1); lb += __shfl_xor_sync(FULLMASK, lb, 2);
    uint32_t pn[4] = {h2pack(sn[0], sn[1]), h2pack(sn[2], sn[3]), 0u, 0u};
    uint64_t nv = make_desc(sbase + Y::OFF_MINI + 1024 + h * 2048, 16, 1024, 1);
    float on[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) on[i] = 0.f;
    fence_f<32>(on);
    fence_u<4>(pn);
    wg_fence();
    wgmma_pv(on, pn[0], pn[1], pn[2], pn[3], nv);
    wg_commit();
    wg_wait<0>();
    fence_f<32>(on);
    fence_u<4>(pn);
    keep ^= pn[0] ^ pn[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o[4 * j] = fmaf(o[4 * j], fa, on[4 * j]); o[4 * j + 1] = fmaf(o[4 * j + 1], fa, on[4 * j + 1]);
      o[4 * j + 2] = fmaf(o[4 * j + 2], fb, on[4 * j + 2]); o[4 * j + 3] = fmaf(o[4 * j + 3], fb, on[4 * j + 3]);
    }
    o[32] = fmaf(o[32], fa, la); o[33] = o[32]; o[34] = fmaf(o[34], fb, lb); o[35] = o[34];
    m_a = na; m_b = nb;
  }

  if (keep == 0x9e3779b9u) flag[1 + (tid & 1)] = (int)keep;   // practically never; keeps the reads alive
  // finalize: RMSNorm x sigmoid(gate) of one (row, 4-dim quad) item -> bf16 output; the 16 quads of a row sit on 16
  // consecutive lanes (the norm's shuffles), act is uniform over them
  auto finalize = [&](float4 acc, int rl, int dq, bool act) {
    acc.x *= vscale; acc.y *= vscale; acc.z *= vscale; acc.w *= vscale;
    float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    if (act) {
      const int row = row0 + rl;
      const int jq = row >> 4;
      const int head = 16 * hp + (row & 15);
      const size_t tok = (size_t)b * L + jq;
      const uint2 gr = *reinterpret_cast<const uint2*>(gate_s + rl * 128 + dq * 8);   // sigmoid(gate), f16
      const float y0 = acc.x * rs * h_lo(gr.x), y1 = acc.y * rs * h_hi(gr.x);
      const float y2 = acc.z * rs * h_lo(gr.y), y3 = acc.w * rs * h_hi(gr.y);
      __nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1), o23 = __floats2bfloat162_rn(y2, y3);
      uint2 ov;
      ov.x = *reinterpret_cast<uint32_t*>(&o01);
      ov.y = *reinterpret_cast<uint32_t*>(&o23);
      *reinterpret_cast<uint2*>(p.out + tok * (size_t)(FS > 0 ? 16 : p.Hq) * 64 + head * 64 + 4 * dq) = ov;
    }
  };

  if constexpr (FD) {
    // ================= full layers (dfa's merge): this CTA's normalized partial (f16, columns permuted as in the
    // sliding staging: lane c4's 16 values at bytes 32 c4) and its lse go from registers to global memory, one arrival
    // per finalizer of the unit (fence + red, no round trip), then every CTA of the unit finalizes its rows
    // [row0, row0 + nrow) once all S partials are in: no cluster exchange, no last-arrival atomic round trip. The
    // spinning finalizers are all resident: the grid (S CTAs per unit) never exceeds the SMs at 1 CTA per SM.
    {
      const float l_a = o[32], l_b = o[34];
      const float ia = l_a > 0.f ? rcpf(l_a) : 0.f, ib = l_b > 0.f ? rcpf(l_b) : 0.f;
      // p was computed as 2^(x - m + 8): lse = m + log2(l) - 8
      const float lse_a = l_a > 0.f ? m_a + __log2f(l_a) - 8.f : -INFINITY;
      const float lse_b = l_b > 0.f ? m_b + __log2f(l_b) - 8.f : -INFINITY;
      const size_t pbase = ((size_t)vr * S_ + chunk) * ROWS;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float iv = e ? ib : ia;
        uint32_t pk[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) pk[j] = h2pack(o[4 * j + 2 * e] * iv, o[4 * j + 2 * e + 1] * iv);
        const int row = (2 * w + e) * 16 + 8 * h + g;
        uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<__half*>(p.ws_o) + (pbase + row) * 64) + 2 * c4;
#ifndef VL_NOPST   // timing experiment only: no partial stores
        st_el_v4(dst, make_uint4(pk[0], pk[1], pk[2], pk[3]));
        st_el_v4(dst + 1, make_uint4(pk[4], pk[5], pk[6], pk[7]));
        if (c4 == 0) st_el_f32(p.ws_lse + pbase + row, e ? lse_b : lse_a);
#else
        if (pk[0] == 0x12345678u && pk[7] == 0x9abcdef0u) __stcg(dst, make_uint4(pk[0], pk[1], pk[2], pk[3]));
#endif
      }
    }
    bar_sync(1, 256);                         // every consumer thread's partial is stored ...
    if (tid < S_) {                           // ... before the arrivals (the fence is cumulative over the barrier)
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" :: "l"(p.counters + ((size_t)vr * S_ + tid) * VL_CPAD) : "memory");
    }
    if (tid == 0) {
      int* ctr = p.counters + ((size_t)vr * S_ + chunk) * VL_CPAD;
      int cnt;
      while (true) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(cnt) : "l"(ctr) : "memory");
        if (cnt >= S_) break;
        __nanosleep(VL_SLEEP);
      }
      *ctr = 0;                               // every arrival is in: reset for the next call
    }
    bar_sync(1, 256);                         // the acquire is ordered before every thread's loads
    if constexpr (FS > 0) {
      // Each subgroup computes a different source weight in each lane, then
      // broadcasts it across the original 16-lane output row.
      constexpr int NI = (ROWS / FS * 16) / 256;
      float lk[NI];
      uint32_t wa[NI][FS], wb[NI][FS];
#pragma unroll
      for (int it = 0; it < NI; ++it) {
        const int itm = it * 256 + tid;
        const int row = row0 + (itm >> 4), dq = itm & 15;
        const int wofs = (dq & 1) * 64 + (dq >> 1) * 4;
        const size_t lpr = ((size_t)vr * FS + (lane & (FS-1))) * ROWS + row;
        lk[it] = __ldcg(p.ws_lse + lpr);
#pragma unroll
        for (int k = 0; k < FS; ++k) {
          const size_t pr = ((size_t)vr * FS + k) * ROWS + row;
          const uint8_t* rp = reinterpret_cast<const uint8_t*>(p.ws_o) + pr * 128 + wofs;
          wa[it][k] = __ldcg(reinterpret_cast<const unsigned int*>(rp));
          wb[it][k] = __ldcg(reinterpret_cast<const unsigned int*>(rp + 32));
        }
      }
#pragma unroll
      for (int it = 0; it < NI; ++it) {
        float mx = lk[it];
#pragma unroll
        for (int d = 1; d < FS; d *= 2)
          mx = fmaxf(mx, __shfl_xor_sync(FULLMASK, mx, d));
        const float myw = lk[it] == -INFINITY ? 0.f : ex2f(lk[it] - mx);
        float4 acc = make_float4(0.f,0.f,0.f,0.f);
        float ws = 0.f;
#pragma unroll
        for (int k = 0; k < FS; ++k) {
          const float wk = __shfl_sync(FULLMASK, myw, k, FS);
          const float4 ov = h4tof(make_uint2(wa[it][k], wb[it][k]));
          acc.x = fmaf(wk,ov.x,acc.x); acc.y = fmaf(wk,ov.y,acc.y);
          acc.z = fmaf(wk,ov.z,acc.z); acc.w = fmaf(wk,ov.w,acc.w);
          ws += wk;
        }
        const float inv = ws > 0.f ? rcpf(ws) : 0.f;
        acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
        const int itm = it * 256 + tid;
        finalize(acc,itm >> 4,itm & 15,true);
      }
    } else {
    // items (row, 4-dim quad) of this CTA's rows: thread tid takes ib + 256 it + tid; the partials of KB sources for
    // both items are all loaded before any use (one L2 round trip per batch; S <= 8: one)
    const int ITEMS = nrow * 16;
    constexpr int IT = 2, KB = 8;
    for (int ib = 0; ib < ITEMS; ib += IT * 256) {
      float Ms[IT], ws2[IT];
      float4 accs[IT];
#pragma unroll
      for (int it = 0; it < IT; ++it) { Ms[it] = -INFINITY; ws2[it] = 0.f; accs[it] = make_float4(0.f, 0.f, 0.f, 0.f); }
      for (int k0 = 0; k0 < S_; k0 += KB) {
        float lk[IT][KB];
        uint32_t wa[IT][KB], wb[IT][KB];
#pragma unroll
        for (int it = 0; it < IT; ++it) {
          const int itm = ib + it * 256 + tid;
          const bool act = itm < ITEMS;
          const int row = row0 + (act ? (itm >> 4) : 0), dq = itm & 15;
          // dims 4dq, 4dq+1: lane 2 (dq & 1)'s block, word dq >> 1; dims 4dq+2, 4dq+3: the next lane's (+32 B)
          const int wofs = (dq & 1) * 64 + (dq >> 1) * 4;
#pragma unroll
          for (int k = 0; k < KB; ++k) {
            lk[it][k] = -INFINITY; wa[it][k] = 0u; wb[it][k] = 0u;
#ifndef VL_NOMLD   // timing experiment only: no merge loads
            if (act && k0 + k < S_) {
#else
            if (act && k0 + k < S_ && row < 0) {
#endif
              const size_t pr = ((size_t)vr * S_ + k0 + k) * ROWS + row;
              const uint8_t* rp = reinterpret_cast<const uint8_t*>(p.ws_o) + pr * 128 + wofs;
              lk[it][k] = __ldcg(p.ws_lse + pr);
              wa[it][k] = __ldcg(reinterpret_cast<const unsigned int*>(rp));
              wb[it][k] = __ldcg(reinterpret_cast<const unsigned int*>(rp + 32));
            }
          }
        }
#pragma unroll
        for (int it = 0; it < IT; ++it) {
          float Mb = Ms[it];
#pragma unroll
          for (int k = 0; k < KB; ++k) Mb = fmaxf(Mb, lk[it][k]);
          if (Mb != -INFINITY) {
            const float a = (Ms[it] == -INFINITY) ? 0.f : ex2f(Ms[it] - Mb);
            float4 acc = accs[it];
            float wsum = ws2[it] * a;
            acc.x *= a; acc.y *= a; acc.z *= a; acc.w *= a;
#pragma unroll
            for (int k = 0; k < KB; ++k) {
              const float wk = (lk[it][k] == -INFINITY) ? 0.f : ex2f(lk[it][k] - Mb);
              const float4 ov = h4tof(make_uint2(wa[it][k], wb[it][k]));
              acc.x = fmaf(wk, ov.x, acc.x); acc.y = fmaf(wk, ov.y, acc.y);
              acc.z = fmaf(wk, ov.z, acc.z); acc.w = fmaf(wk, ov.w, acc.w);
              wsum += wk;
            }
            accs[it] = acc; ws2[it] = wsum; Ms[it] = Mb;
          }
        }
      }
#pragma unroll
      for (int it = 0; it < IT; ++it) {
        const int itm = ib + it * 256 + tid;
        const bool act = itm < ITEMS;
        const float inv = ws2[it] > 0.f ? rcpf(ws2[it]) : 0.f;
        float4 acc = accs[it];
        acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
        finalize(acc, act ? (itm >> 4) : 0, itm & 15, act);
      }
    }
    }
  } else {
  // ---- partial rows (normalized f16, columns permuted: lane c4's 16 values at bytes 32 c4 .., then the lse) are
  // staged per owner in the (now free) ring, then each owner's block goes over with one bulk copy (one complete_tx)
  {
    const float l_a = o[32], l_b = o[34];
    float* oo = o;
    const float ia = l_a > 0.f ? rcpf(l_a) : 0.f, ib = l_b > 0.f ? rcpf(l_b) : 0.f;
    uint32_t pk[2][8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      pk[0][j] = h2pack(oo[4 * j] * ia, oo[4 * j + 1] * ia);
      pk[1][j] = h2pack(oo[4 * j + 2] * ib, oo[4 * j + 3] * ib);
    }
    // p was computed as 2^(x - m + 8): lse = m + log2(l) - 8
    const float lse_a = l_a > 0.f ? m_a + __log2f(l_a) - 8.f : -INFINITY;
    const float lse_b = l_b > 0.f ? m_b + __log2f(l_b) - 8.f : -INFINITY;
    bar_sync(1, 256);                         // both warpgroups are done with the ring
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int row = (2 * w + e) * 16 + 8 * h + g;   // owner = row / RPO; staging is owner-major = row-major
      const uint32_t dst = sbase + row * Y::REC + c4 * 32;
      sts128(dst, make_uint4(pk[e][0], pk[e][1], pk[e][2], pk[e][3]));
      sts128(dst + 16, make_uint4(pk[e][4], pk[e][5], pk[e][6], pk[e][7]));
      if (c4 == 0) asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(sbase + row * Y::REC + 128), "f"(e ? lse_b : lse_a) : "memory");
    }
    fence_async_smem();
    bar_sync(1, 256);
    if (C > 1) cluster_wait();
    if (tid < C) {
      const int owner = tid;
      const int olo = (owner * ROWS) / C, orows = ((owner + 1) * ROWS) / C - olo;   // the owner's rows
      const uint32_t src_a = sbase + olo * Y::REC;
      uint32_t dst_a = sbase + Y::OFF_RECV + crank * orows * Y::REC, mb = bar_recv;
      if (C > 1) { dst_a = mapa_u32(dst_a, owner); mb = mapa_u32(bar_recv, owner); }
      bulk_s2c(dst_a, src_a, orows * Y::REC, mb);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }

  // ================= owner: merge the cluster's partials (+ the new keys in cluster 0), finalize
  const int ITEMS = nrow * 16;                    // (row, 4-dim quad)
  constexpr int MAXI = RPO * 16;
  constexpr int TPI = MAXI >= 256 ? 1 : 256 / MAXI;      // only C = 16 (8 rows per rank) splits an item's sources
  constexpr int IPT = MAXI >= 256 ? (MAXI + 255) / 256 : 1;   // items per thread (the last pass may be partial)
  float* comb = reinterpret_cast<float*>(smem + 32768);   // aliases the ring, past the staging area
  const uint8_t* recv = smem + Y::OFF_RECV;
  cp_wait_all();   // gate rows (each thread's own copies; the barrier below publishes them)
  bar_sync(1, 256);

  if constexpr (!(C >= 3 && C <= 8)) {
  mbar_wait(bar_recv, 0);
#pragma unroll 1
  for (int it = 0; it < IPT; ++it) {
    const int t = it * 256 + tid;
    const bool act_i = (TPI > 1) || t < ITEMS;       // inactive passes compute row 0 and store nothing
    const int item = (TPI > 1) ? t % ITEMS : (act_i ? t : 0), sub = (TPI > 1) ? t / ITEMS : 0;
    const int rl = item >> 4, dq = item & 15;
    const int row = row0 + rl;
    const float nM = -INFINITY;   // the new keys are part of the last chunk's partial
    const float4 nA = make_float4(0.f, 0.f, 0.f, 0.f);
    // partial s of this row: f16 dims 4dq..4dq+3 sit at lanes c4 = 2(dq&1), 2(dq&1)+1, word j = dq >> 1
    const int wofs = (2 * (dq & 1)) * 32 + (dq >> 1) * 4;
    constexpr int NSRC = C / TPI;
    float lv[NSRC];
    uint32_t w01[NSRC], w23[NSRC];
#pragma unroll
    for (int u = 0; u < NSRC; ++u) {
      const int sidx = sub + u * TPI;
      lv[u] = *reinterpret_cast<const float*>(recv + (sidx * nrow + rl) * Y::REC + 128);
      const uint8_t* rp = recv + (sidx * nrow + rl) * Y::REC + wofs;
      w01[u] = *reinterpret_cast<const uint32_t*>(rp);
      w23[u] = *reinterpret_cast<const uint32_t*>(rp + 32);
    }
    float M = (sub == 0) ? nM : -INFINITY;
#pragma unroll
    for (int u = 0; u < NSRC; ++u) M = fmaxf(M, lv[u]);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float wsum = 0.f;
    if (M != -INFINITY) {
      if (sub == 0 && nM != -INFINITY) {
        const float f = ex2f(nM - M);
        acc.x = f * nA.x; acc.y = f * nA.y; acc.z = f * nA.z; acc.w = f * nA.w;
        wsum = f;
      }
#pragma unroll
      for (int u = 0; u < NSRC; ++u) {
        const float wv = (lv[u] == -INFINITY) ? 0.f : ex2f(lv[u] - M);
        const float4 ov = h4tof(make_uint2(w01[u], w23[u]));
        acc.x = fmaf(wv, ov.x, acc.x); acc.y = fmaf(wv, ov.y, acc.y); acc.z = fmaf(wv, ov.z, acc.z); acc.w = fmaf(wv, ov.w, acc.w);
        wsum += wv;
      }
    }
    if constexpr (TPI > 1) {
      // combine the TPI partial sums of each item (comb aliases the ring)
      {
        float* cb = comb + t * 6;
        cb[0] = M; cb[1] = wsum; cb[2] = acc.x; cb[3] = acc.y; cb[4] = acc.z; cb[5] = acc.w;
      }
      bar_sync(1, 256);
      if (sub == 0) {
        float Mt = M;
#pragma unroll
        for (int u = 1; u < TPI; ++u) Mt = fmaxf(Mt, comb[(u * ITEMS + item) * 6]);
        float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f);
        float w2 = 0.f;
        if (Mt != -INFINITY) {
#pragma unroll
          for (int u = 0; u < TPI; ++u) {
            const float* cb = comb + (u * ITEMS + item) * 6;
            const float f = (cb[0] == -INFINITY) ? 0.f : ex2f(cb[0] - Mt);
            w2 = fmaf(f, cb[1], w2);
            a2.x = fmaf(f, cb[2], a2.x); a2.y = fmaf(f, cb[3], a2.y); a2.z = fmaf(f, cb[4], a2.z); a2.w = fmaf(f, cb[5], a2.w);
          }
        }
        M = Mt; wsum = w2; acc = a2;
      }
    }
    const float inv = wsum > 0.f ? rcpf(wsum) : 0.f;
    acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
    const bool own = (sub == 0) && act_i;
    finalize(acc, rl, dq, own);
  }
  } else {
    // ---- octet items: (row rl, octet k), 8 consecutive lanes per row
    const int ITEMS8 = nrow * 8;
    constexpr int MAXI8 = RPO * 8;
    constexpr int IPT8 = (MAXI8 + 255) / 256;
    mbar_wait(bar_recv, 0);
#pragma unroll 1
    for (int it = 0; it < IPT8; ++it) {
      if (it * 256 + (tid & ~31) < ITEMS8) {   // warp-uniform: passes without items are skipped
        const int t = it * 256 + tid;
        const bool act = t < ITEMS8;
        const int item = act ? t : 0;
        const int rl = item >> 3, k = item & 7;
        float lv[C];
        uint32_t wv[C][4];
#pragma unroll
        for (int u = 0; u < C; ++u) {
          const uint8_t* rp = recv + (u * nrow + rl) * Y::REC;
          lv[u] = *reinterpret_cast<const float*>(rp + 128);
#pragma unroll
          for (int c4 = 0; c4 < 4; ++c4) wv[u][c4] = *reinterpret_cast<const uint32_t*>(rp + 32 * c4 + 4 * k);
        }
        float M = -INFINITY;
#pragma unroll
        for (int u = 0; u < C; ++u) M = fmaxf(M, lv[u]);
        float4 aa = make_float4(0.f, 0.f, 0.f, 0.f), ab = aa;   // dims 8k..8k+3 (quad 2k), 8k+4..8k+7 (quad 2k+1)
        float wsum = 0.f;
        if (M != -INFINITY) {
#pragma unroll
          for (int u = 0; u < C; ++u) {
            const float wgt = (lv[u] == -INFINITY) ? 0.f : ex2f(lv[u] - M);
            const float4 oa = h4tof(make_uint2(wv[u][0], wv[u][1])), ob = h4tof(make_uint2(wv[u][2], wv[u][3]));
            aa.x = fmaf(wgt, oa.x, aa.x); aa.y = fmaf(wgt, oa.y, aa.y); aa.z = fmaf(wgt, oa.z, aa.z); aa.w = fmaf(wgt, oa.w, aa.w);
            ab.x = fmaf(wgt, ob.x, ab.x); ab.y = fmaf(wgt, ob.y, ab.y); ab.z = fmaf(wgt, ob.z, ab.z); ab.w = fmaf(wgt, ob.w, ab.w);
            wsum += wgt;
          }
        }
        const float inv = wsum > 0.f ? rcpf(wsum) : 0.f;
        aa.x *= inv; aa.y *= inv; aa.z *= inv; aa.w *= inv;
        ab.x *= inv; ab.y *= inv; ab.z *= inv; ab.w *= inv;
        aa.x *= vscale; aa.y *= vscale; aa.z *= vscale; aa.w *= vscale;
        ab.x *= vscale; ab.y *= vscale; ab.z *= vscale; ab.w *= vscale;
        const float sa = aa.x * aa.x + aa.y * aa.y + aa.z * aa.z + aa.w * aa.w;
        const float sb = ab.x * ab.x + ab.y * ab.y + ab.z * ab.z + ab.w * ab.w;
        float ss = sa + sb;
        ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2); ss += __shfl_xor_sync(FULLMASK, ss, 4);
        const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
        if (act) {
          const int row = row0 + rl;
          const int jq = row >> 4;
          const int head = 16 * hp + (row & 15);
          const size_t tok = (size_t)b * L + jq;
          const uint4 gr = *reinterpret_cast<const uint4*>(gate_s + rl * 128 + k * 16);   // sigmoid(gate), f16
          __nv_bfloat162 o0 = __floats2bfloat162_rn(aa.x * rs * h_lo(gr.x), aa.y * rs * h_hi(gr.x));
          __nv_bfloat162 o1 = __floats2bfloat162_rn(aa.z * rs * h_lo(gr.y), aa.w * rs * h_hi(gr.y));
          __nv_bfloat162 o2 = __floats2bfloat162_rn(ab.x * rs * h_lo(gr.z), ab.y * rs * h_hi(gr.z));
          __nv_bfloat162 o3 = __floats2bfloat162_rn(ab.z * rs * h_lo(gr.w), ab.w * rs * h_hi(gr.w));
          uint4 ov;
          ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
          ov.z = *reinterpret_cast<uint32_t*>(&o2); ov.w = *reinterpret_cast<uint32_t*>(&o3);
          *reinterpret_cast<uint4*>(p.out + tok * (size_t)p.Hq * 64 + head * 64 + 8 * k) = ov;
        }
      }
    }
  }

  }
  if (tid < C) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");   // staging read before exit
  } else {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(VL_PREG) : "memory");
    // ================= producer warpgroup (warps 8-11): page entries by batches of 1024 keys into shared memory,
    // K/V rows of 32 keys per warp per tile (cp.async, full barrier), then V(t) -> V^T (FP8, keys permuted to the P
    // register order) for the same 32 keys (vready barrier). Loads run NST-1 tiles ahead of the transposition.
    const int pw = warp - 8, ptid = tid - 256;
    int* s_pt = reinterpret_cast<int*>(smem + Y::OFF_PT);
    const int* ptb = p.page_table + (size_t)b * p.max_pages;
    // page entries (page size 1): tile u's 128 in ring slot u % 5, fetched with tile u - 4's K/V (covered by its full
    // barrier, which this thread waits on before transposing tile u - 4) -- no batch drains; tiles 0..3 up front
    auto fetch_pt = [&](int u) {
      const int pos = r_lo + u * KN + ptid;
      const bool v = pos < kmax;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(smem_u32(s_pt + (u % Y::NPT) * KN + ptid)),
                   "l"(ptb + (v ? pos : 0)), "r"(v ? 4 : 0) : "memory");
    };
    for (int u = 0; u < 4; ++u) fetch_pt(u);     // full layers: from shapes only
    cp_wait_all();
    bar_sync(4, 128);
    const int c = lane & 7;
    const size_t hofs = (size_t)hp * 128 + c * 16;
    // fast issue path (att-4's finding): full tiles at page size 1 with caches < 4 GB load all 8 page entries first,
    // then 32-bit offsets and plain cp.async (no zero-fill operand, no 64-bit multiply per row)
    const uint8_t* kb_f = p.k_cache + hofs;
    const uint8_t* vb_f = p.v_cache + hofs;
    const uint32_t rs32 = (uint32_t)rowstride;
    auto issue_kv = [&](int u) {
      const int slot = u % NST;
      const int* pe = s_pt + (u % Y::NPT) * KN;
      const uint32_t sK = sbase + slot * KVS, sV = sK + KN * 128;
      const int base = r_lo + u * KN;
      if (p.off32 && base + KN <= r_hi) {   // warp-uniform: every row of the tile is a cached key
        int rw[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) rw[i] = pe[32 * pw + (lane >> 3) + 4 * i];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r = 32 * pw + (lane >> 3) + 4 * i;
          const uint32_t go = (uint32_t)rw[i] * rs32;
          const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
          cp_async16_full(sK + off, kb_f + go);
          cp_async16_full(sV + off, vb_f + go);
        }
      } else
      {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = 32 * pw + (lane >> 3) + 4 * i;
        const int pos = base + r;
        const bool v = pos < r_hi;
        const int row = v ? pe[r] : 0;
        const size_t go = (size_t)row * rowstride + hofs;
        const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
        cp_async16(sK + off, p.k_cache + go, v);
        cp_async16(sV + off, p.v_cache + go, v);
      }
      }
      fetch_pt(u + 4);
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar_full + 8 * slot) : "memory");
    };
    // the producer only loads (the consumers transpose V for their own head): a ring slot comes back once both
    // warpgroups have retired QK of its tile and transposed its V; tile u's page entries landed with tile u - 4
    static_assert(NST >= 4, "page-entry ring lookahead");
    constexpr int LA = NST - 1;
    // (att-4) a 2-tile start burst: tiles 2, 3 wait for tiles 0, 1 to land, so the grid's first tiles are not queued
    // behind every CTA's tiles 2-3 (sliding C = 3: a 12 MB start burst; v32s cold -0.5, MIX3 -0.7us; C = 6 loses)
    if ((!FD && C <= 4 && VL_SB2) || (FD && VL_SB2FD)) {
      for (int u = 0; u < my_t; ++u) {
        if (u >= NST) mbar_wait(bar_kvempty + 8 * (u % NST), ((u / NST) - 1) & 1);
        if (u >= 4) mbar_wait(bar_full + 8 * ((u - 4) % NST), ((u - 4) / NST) & 1);
        else if (u >= 2) mbar_wait(bar_full + 8 * (u - 2), 0);
        issue_kv(u);
      }
    } else {
    for (int u = 0; u < LA && u < my_t; ++u) issue_kv(u);
    for (int u = LA; u < my_t; ++u) {
      if (u >= NST) mbar_wait(bar_kvempty + 8 * (u % NST), ((u / NST) - 1) & 1);
      if (u >= 4) mbar_wait(bar_full + 8 * ((u - 4) % NST), ((u - 4) / NST) & 1);
      issue_kv(u);
    }
    }
    cp_wait_all();
  }
}

#ifndef VL_FDCL
#define VL_FDCL 2
#endif
template <int NST, int C, int FS = 0>
static void launch_vl(const Params& prm, int grid, cudaStream_t st) {
  constexpr int smem = VL<NST, C>::TOTAL;
  static_assert(smem <= 232448, "shared memory");
  auto kern = vl_kernel<NST, C, FS>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  // FD (C = 1) kernels use no cluster features; launching them in pairs only keeps vl77's CTA placement (a pair of
  // a unit's chunks per TPC)
  attr[0].val.clusterDim.x = (C == 1 && VL_FDCL > 1 && grid % VL_FDCL == 0) ? VL_FDCL : C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, prm);
}
template <int NST, int C>
static int max_clusters_vl() {
  constexpr int smem = VL<NST, C>::TOTAL;
  auto kern = vl_kernel<NST, C>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C * 64, 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = -1;
  cudaOccupancyMaxActiveClusters(&n, kern, &cfg);
  return n;
}

#define VL_LIST(X) X(4, 1) X(4, 2) X(4, 3) X(4, 4) X(4, 5) X(4, 6) X(4, 8) X(4, 16)
void launch_vl_any(int nst, int C, const Params& prm, int grid, cudaStream_t st) {
  // Compile-time metadata only; the same static key partition and merge order.
  if (nst == 4 && C == 1 && prm.Hq == 16 && prm.Hkv == 2 && prm.W == 2304 && prm.page_shift == 0 && !prm.use_rope) {
    if (prm.S == 4) { launch_vl<4, 1, 4>(prm, grid, st); return; }
    if (prm.S == 8) { launch_vl<4, 1, 8>(prm, grid, st); return; }
  }
#define X(N, CC) if (nst == N && C == CC) { launch_vl<N, CC>(prm, grid, st); return; }
  VL_LIST(X)
#undef X
}
int max_clusters_vl_any(int nst, int C) {
#define X(N, CC) if (nst == N && C == CC) return max_clusters_vl<N, CC>();
  VL_LIST(X)
#undef X
  return -1;
}
int smem_vl_any(int nst, int C) {
#define X(N, CC) if (nst == N && C == CC) return VL<N, CC>::TOTAL;
  VL_LIST(X)
#undef X
  return -1;
}

}  // namespace att1vf

void run_vf(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
            torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_lse, torch::Tensor counters,
            int64_t B, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t S, int64_t C, int64_t NCL,
            int64_t use_rope, double sm_scale_log2, double eps) {
  att1vf::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()); p.cache_loc = cache_loc.data_ptr<int64_t>(); p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = (uint8_t*)k_cache.data_ptr(); p.v_cache = (uint8_t*)v_cache.data_ptr();
  p.k_scale_p = k_scale.data_ptr<float>(); p.v_scale_p = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); p.ws_o = ws_o.data_ptr<float>(); p.ws_lse = ws_lse.data_ptr<float>();
  p.counters = counters.data_ptr<int>(); p.dbg = nullptr;
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.NP = (int)(Hkv / 2); p.W = (int)qkv.size(-1);
  p.max_pages = (int)page_table.size(1); p.page_shift = (int)page_shift; p.window = (int)window;
  p.S = (int)S; p.NCL = (int)NCL; p.use_rope = (int)use_rope;
  p.sm_scale_log2 = (float)sm_scale_log2; p.eps = (float)eps;
  p.off32 = (k_cache.numel() < (int64_t(1) << 32) && v_cache.numel() < (int64_t(1) << 32)) ? 1 : 0;
  att1vf::launch_vl_any(4, (int)C, p, (int)(S * B * (Hkv / 2)), at::cuda::getCurrentCUDAStream());
}

#ifndef DFA_D
#define DFA_D 3
#endif

// ======================= att-3: latency-first decode kernel (q_len 1, page size 1) =======================
// One CTA per SM. Grid = (virtual request = request x KV-head pair) x G CTAs; CTA c of a request takes a static key
// range (full layers: [c*chunk, (c+1)*chunk) so its page-table loads go out at kernel start; sliding layers: the
// window split evenly once the length is known). Each warp streams 32-key tiles through its own cp.async ring
// (att-2's block-diagonal FP8 QK and FP8 PV). The CTA merges its warps, writes one partial per row to global memory
// and signals; finalizer CTAs (the first F of the request) spin until all G partials are in, load them all at once,
// merge and apply RMSNorm * sigmoid(gate).
#ifndef DFA_FAST
#define DFA_FAST 1
#endif
namespace dfa {

constexpr int NW = 4;
constexpr int NT = NW * 32;
constexpr int WST = 8192;            // warp stage: 32 K rows then 32 V rows (128 B each, 16-byte chunks swizzled)
constexpr int MAXI = 17;             // finalizer: partials per thread (G <= 8 * MAXI)
constexpr float NEG_INF = -__builtin_huge_valf();
constexpr float LOG2_448 = 8.807354922057604f;
#define DFULL 0xffffffffu

struct Params {
  const __nv_bfloat16* qkv;
  const int64_t* cache_loc;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* part_o;
  float2* part_ml;
  int* counters;
  int B, NP, hq, hkv, max_pages, row_elems, window, G, F, chunk, lrf, lspr, ptcap;
  int h16;         // att-6: global merge with f16 partials normalized by l, [unit][row][part] layout (F == 16)
  int off32;       // att-3: both caches < 4 GiB -> 32-bit row offsets in the full-tile issue path
  float sc_log2;   // sm_scale * qk_scale_factor * log2(e)
  float eps;
};


DEVI uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
DEVI void mma_fp8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// four E4M3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi), exact
DEVI void e4m3x4_to_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
DEVI uint32_t pack4_e4m3(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      " mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
DEVI void cp16(uint32_t dst, const void* src, uint32_t nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
// att-6: K/V gathers marked evict_first in L2 (they are read once; keeps partials / page rows resident)
DEVI uint64_t l2_evict_first_policy() {
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
DEVI void cp16h(uint32_t dst, const void* src, uint32_t nbytes, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(nbytes), "l"(pol) : "memory");
}
DEVI void cp16fh(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
DEVI void cp16ca(uint32_t dst, const void* src, uint32_t nbytes, uint64_t pol) {
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(nbytes), "l"(pol) : "memory");
}
DEVI void cp16caf(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
DEVI void cp16f(uint32_t dst, const void* src) {   // full 16-byte copy (no src-size operand)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DEVI void st_shared_u4(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEVI void ldsm4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI void ldsm4t(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI uint32_t swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI int ld_acquire(const int* ptr) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory"); return v;
}
DEVI uint32_t f2h2(float a, float b) { __half2 hh = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&hh); }
DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
DEVI uint32_t e4m3x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
// sin/cos of an fp32 angle, reduced mod 2*pi in double (large positions stay accurate and off the slow path)
DEVI void rope_sc(float ang, float& sn, float& cn) {
  double a = (double)ang;
  double k = rint(a * 0.15915494309189535);
  float r = (float)fma(-k, 6.283185307179586, a);
  sincosf(r, &sn, &cn);
}

// One m16 tile's scores s[4 n-tiles][4]: rows "lo" (c0, c1) and "hi" (c2, c3). Running max/sum update; returns the
// alphas of the old accumulators and writes the probabilities (x448, so the row max maps to E4M3's top) into s.
DEVI void online_softmax(float (&s)[4][4], float& m_lo, float& m_hi, float& l_lo, float& l_hi, float sc,
                         float& al_lo, float& al_hi) {
  float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
  mx0 = fmaxf(mx0, fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
  float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
  mx1 = fmaxf(mx1, fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
  mx0 = fmaxf(mx0, __shfl_xor_sync(DFULL, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(DFULL, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(DFULL, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(DFULL, mx1, 2));
  const float mn0 = fmaxf(m_lo, mx0 * sc), mn1 = fmaxf(m_hi, mx1 * sc);
  al_lo = (mn0 == NEG_INF) ? 1.f : ex2f(m_lo - mn0);
  al_hi = (mn1 == NEG_INF) ? 1.f : ex2f(m_hi - mn1);
  const float b0 = (mn0 == NEG_INF) ? 0.f : mn0 - LOG2_448;
  const float b1 = (mn1 == NEG_INF) ? 0.f : mn1 - LOG2_448;
  m_lo = mn0; m_hi = mn1;
  float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = ex2f(fmaf(s[nt][0], sc, -b0)); s[nt][1] = ex2f(fmaf(s[nt][1], sc, -b0));
    s[nt][2] = ex2f(fmaf(s[nt][2], sc, -b1)); s[nt][3] = ex2f(fmaf(s[nt][3], sc, -b1));
    ls0 += s[nt][0] + s[nt][1]; ls1 += s[nt][2] + s[nt][3];
  }
  l_lo = l_lo * al_lo + ls0; l_hi = l_hi * al_hi + ls1;
}

// Warp tile of 32 keys: rows = 8 q heads of KV head 0 (gid) and 8 of KV head 1 (gid + 8), block-diagonal Q over the
// 128-byte K row; PV as O^T = V^T P^T per KV head (M = 64 dims, N = 8 heads), P in E4M3.
DEVI void tile_compute(float (&o)[2][4][4], float (&m)[2], float (&l)[2], const uint32_t (&qh)[16],
                       uint32_t slot, int nv, float sc, int lane) {
  const int tig = lane & 3;
  float s[4][4];
  // QK in f16 (E4M3 -> f16 is exact): the 16-byte chunk i of a K row pairs with q fragment i; the k order inside
  // a chunk is permuted the same way for Q and K. KV head 0's rows (gid) and head 1's (gid + 8) accumulate in two
  // independent chains, each nonzero only in its own rows (block-diagonal Q).
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const int tr = 8 * nt + (lane & 7);
    uint32_t k[8];
    ldsm4(slot + swz(tr, lane >> 3), k[0], k[1], k[2], k[3]);
    ldsm4(slot + swz(tr, 4 + (lane >> 3)), k[4], k[5], k[6], k[7]);
    float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      uint32_t lo, hi;
      e4m3x4_to_f16(k[i], lo, hi);
      mma_f16(c0, qh[2 * i], 0u, qh[2 * i + 1], 0u, lo, hi);
      e4m3x4_to_f16(k[4 + i], lo, hi);
      mma_f16(c1, 0u, qh[8 + 2 * i], 0u, qh[9 + 2 * i], lo, hi);
    }
    s[nt][0] = c0[0]; s[nt][1] = c0[1]; s[nt][2] = c1[2]; s[nt][3] = c1[3];
  }
  if (nv < 32) {
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int t0 = 8 * nt + 2 * tig;
      if (t0 >= nv) { s[nt][0] = NEG_INF; s[nt][2] = NEG_INF; }
      if (t0 + 1 >= nv) { s[nt][1] = NEG_INF; s[nt][3] = NEG_INF; }
    }
  }
  float al0, al1;
  online_softmax(s, m[0], m[1], l[0], l[1], sc, al0, al1);
  const float a00 = __shfl_sync(DFULL, al0, 8 * tig), a01 = __shfl_sync(DFULL, al0, 8 * tig + 4);
  const float a10 = __shfl_sync(DFULL, al1, 8 * tig), a11 = __shfl_sync(DFULL, al1, 8 * tig + 4);
#pragma unroll
  for (int mt = 0; mt < 4; mt++) {
    o[0][mt][0] *= a00; o[0][mt][1] *= a01; o[0][mt][2] *= a00; o[0][mt][3] *= a01;
    o[1][mt][0] *= a10; o[1][mt][1] *= a11; o[1][mt][2] *= a10; o[1][mt][3] *= a11;
  }
  const uint32_t pb00 = pack4_e4m3(s[0][0], s[0][1], s[1][0], s[1][1]);
  const uint32_t pb01 = pack4_e4m3(s[2][0], s[2][1], s[3][0], s[3][1]);
  const uint32_t pb10 = pack4_e4m3(s[0][2], s[0][3], s[1][2], s[1][3]);
  const uint32_t pb11 = pack4_e4m3(s[2][2], s[2][3], s[3][2], s[3][3]);
  const uint32_t vb = slot + 4096;
#pragma unroll
  for (int c = 0; c < 8; c++) {
    uint32_t r0, r1, r2, r3;
    ldsm4t(vb + swz(8 * (lane >> 3) + (lane & 7), c), r0, r1, r2, r3);
    mma_fp8(o[c >> 2][c & 3], prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420), prmt(r2, r3, 0x7531),
            (c < 4) ? pb00 : pb10, (c < 4) ? pb01 : pb11);
  }
}

DEVI void cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}

template <bool WIN, bool ROPE, int D, int MAXI, bool CLU, int LQ, bool STREAM_CA=false>
__global__ void __launch_bounds__(NT, 1) dec_kernel(const Params p) {
  // LQ = query tokens per request handled as separate virtual requests: 1 (decode) or 8 (verify block, each token
  // with its own window [s + j - W + 1, s + j], the block's new keys 0..j built in smem by the CTA holding them)
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ float s_mx[NT], s_ls[NT];
  __shared__ float4 s_acc[NT];
  __shared__ __align__(16) float s_h16[2 * NT + 8];
  uint8_t* ring = smem;
  uint8_t* s_q8 = smem + NW * D * WST;                       // 16 rows x 64 B (E4M3)
  uint8_t* s_new = s_q8 + 16 * 64;                           // new K rows (both heads, 128 B) then V row, per token
  float* s_rope = reinterpret_cast<float*>(s_new + LQ * 256); // per new position s + j: cos[32], sin[32]
  int* s_pt = reinterpret_cast<int*>(s_rope + LQ * 64);      // page rows of this CTA's key range
  // cluster merge: [rows owned][G senders][68] partials pushed by DSMEM stores, published by a cluster barrier
  float* s_recv = reinterpret_cast<float*>(s_pt + p.ptcap);
  uint64_t* s_bar = reinterpret_cast<uint64_t*>(s_recv + 16 * 68);
  float* s_f = reinterpret_cast<float*>(ring);               // scratch once the rings are drained
  const uint32_t ring_s = smem_u32(ring);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int G = p.G, F = p.F;
  const int v = blockIdx.x / G;
  int c = blockIdx.x - v * G;
  if (CLU) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
  }
  const int vr = v / LQ, jt = v - vr * LQ;                  // (request, KV pair) and the block token
  const int b = vr / p.NP, hp = vr - b * p.NP;
  const long long rb = (long long)p.hkv * 64;
  const int hb = hp * 128;
  const int* pt_b = p.page_table + (long long)b * p.max_pages;
  const __nv_bfloat16* xblk = p.qkv + (long long)b * LQ * p.row_elems;    // the block's first token
  const __nv_bfloat16* xrow = xblk + (long long)jt * p.row_elems;          // this token's q / gate

  // ---- independent loads first: page rows (full layers: static range), length, scales, q / new K,V rows, gates
  int kbeg = WIN ? 0 : c * p.chunk;
  if (!WIN) {
    if constexpr (STREAM_CA) {
      // The first D page tiles are ready before K/V issuance. Later page tiles travel in the preceding
      // K/V tile's copy group, so cp_wait also guarantees the next use of this page-ring slot is ready.
      for (int d = 0; d < D; d++) {
        const int pos = kbeg + 32 * (warp + NW * d) + lane;
        if (pos < p.max_pages) cp4(smem_u32(s_pt + (warp * D + d) * 32 + lane), pt_b + pos);
      }
    } else {
      const int npt = min(p.chunk, p.max_pages - kbeg);
      for (int i = tid; i < npt; i += NT) cp4(smem_u32(s_pt + i), pt_b + kbeg + i);
    }
    cp_commit();
  }
  const int s = __ldg(p.seq_lens + b);
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float invf = (ROPE && (LQ > 1 || tid < 32)) ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  // q rows (threads [0, 64): row tid>>2, 16 dims each); new K/V rows: LQ == 1 threads [64, 80), LQ == 8 threads
  // [64, 128) for tokens 0-3 (xr0/xr1) and 4-7 (xr2/xr3), only the tokens this token attends to (<= jt)
  uint4 xr0 = make_uint4(0u, 0u, 0u, 0u), xr1 = xr0, xr2 = xr0, xr3 = xr0;
  long long crow = 0;
  const int t2 = tid - 64, nrr = (t2 >> 2) & 3, jja = (LQ == 1) ? 0 : (t2 >> 4);
  {
    const __nv_bfloat16* src = nullptr;
    const int nroff = (p.hq + (nrr >> 1) * p.hkv + 2 * hp + (nrr & 1)) * 64 + (tid & 3) * 16;
    if (tid < 64) src = xrow + (16 * hp + (tid >> 2)) * 64 + (tid & 3) * 16;
    else if (LQ == 1 ? tid < 80 : jja <= jt) src = xblk + (long long)jja * p.row_elems + nroff;
    if (src != nullptr) {
      xr0 = __ldg(reinterpret_cast<const uint4*>(src));
      xr1 = __ldg(reinterpret_cast<const uint4*>(src) + 1);
    }
    if (LQ > 1 && tid >= 64 && jja + 4 <= jt) {
      const uint4* s2 = reinterpret_cast<const uint4*>(xblk + (long long)(jja + 4) * p.row_elems + nroff);
      xr2 = __ldg(s2);
      xr3 = __ldg(s2 + 1);
    }
    if (tid >= 64) crow = __ldg(p.cache_loc + (long long)b * LQ + jt);   // the cache row of this token
  }
  const __nv_bfloat16* gbase = xrow + (p.hq + 2 * p.hkv) * 64 + (16 * hp) * 64;
  const int pg = tid >> 4, dc = tid & 15, rl = pg >> p.lspr, sub = pg & ((1 << p.lspr) - 1);
  uint4 gate4 = make_uint4(0u, 0u, 0u, 0u);
  uint2 gate2 = make_uint2(0u, 0u);
  uint32_t gate1 = 0u;   // cluster owner: row (c << lrf) + warp, dims 2*lane, 2*lane+1
  if (CLU && warp < (1 << p.lrf))
    gate1 = __ldg(reinterpret_cast<const uint32_t*>(gbase + ((c << p.lrf) + warp) * 64 + 2 * lane));
  if (G == 1) gate4 = __ldg(reinterpret_cast<const uint4*>(gbase + (tid >> 3) * 64 + (tid & 7) * 8));
  else if (!CLU && !WIN && p.h16 && c < 16 && tid < 8) gate4 = __ldg(reinterpret_cast<const uint4*>(gbase + c * 64 + tid * 8));
  else if (c < F && sub == 0) gate2 = __ldg(reinterpret_cast<const uint2*>(gbase + ((c << p.lrf) + rl) * 64 + dc * 4));

  // ---- key range
  int kend;
  if (WIN) {
    const int lo = max(0, s + jt + 1 - p.window);
    const int K = s + jt + 1 - lo;
    kbeg = lo + (c * K) / G;
    kend = lo + ((c + 1) * K) / G;
    for (int i = tid; i < kend - kbeg; i += NT) cp4(smem_u32(s_pt + i), pt_b + kbeg + i);
    cp_commit();
  } else {
    kend = min(kbeg + p.chunk, s + jt + 1);
  }
  const int kold = min(kend, s);                 // positions below come from the cache, position s is the new token
  const int ntiles = (max(0, kend - kbeg) + 31) >> 5;
  const int nmine = ntiles > warp ? (ntiles - warp + NW - 1) / NW : 0;
  const bool owner = kbeg <= s + jt && s + jt < kend;   // holds this token's position: writes its cache row
  const bool has_new = kend > s;                        // holds block positions: builds their K/V rows
  if (ROPE) {   // (cos, sin) of position s + j: q's token always, the block's new tokens 0..jt where needed
    const int j0 = has_new ? 0 : jt, nent = 32 * (jt + 1 - j0);
#pragma unroll
    for (int e = tid; e < nent; e += NT) {
      const int jr = j0 + (e >> 5);
      float sn, cn;
      rope_sc((float)(s + jr) * invf, sn, cn);
      s_rope[jr * 64 + (e & 31)] = cn;
      s_rope[jr * 64 + 32 + (e & 31)] = sn;
    }
  }

  const uint32_t wring = ring_s + warp * (D * WST);
  const uint64_t pol_ef = l2_evict_first_policy();   // att-6
  auto issue = [&](int i) {   // the warp's i-th tile -> slot i % D; rows past the cached range are zero-filled
    const int pos0 = kbeg + 32 * (warp + NW * i);
    const uint32_t slot = wring + (i % D) * WST;
    const int ch = lane & 7;
    const int page_slot = STREAM_CA ? (warp * D + (i % D)) * 32 : pos0 - kbeg;
    if (DFA_FAST && (D == 2 || WIN) && p.off32 && pos0 + 32 <= kold) {   // full tile (warp-uniform): plain copies,
      // 32-bit offsets; two-CTA/SM full (decode B >= 2) and sliding instances only (decode-1 full: no cold gain)
      const uint32_t ob = (uint32_t)(hb + 16 * ch), rb32 = (uint32_t)rb;
      int rw[8];
#pragma unroll
      for (int e = 0; e < 8; e++) rw[e] = s_pt[page_slot + (lane >> 3) + 4 * e];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int r = (lane >> 3) + 4 * e;
        const uint32_t off = (uint32_t)rw[e] * rb32 + ob;
        if constexpr (STREAM_CA) {
          cp16caf(slot + swz(r, ch), p.k_cache + off, pol_ef);
          cp16caf(slot + 4096 + swz(r, ch), p.v_cache + off, pol_ef);
        } else {
          cp16fh(slot + swz(r, ch), p.k_cache + off, pol_ef);
          cp16fh(slot + 4096 + swz(r, ch), p.v_cache + off, pol_ef);
        }
      }
    if constexpr (STREAM_CA) {
      const int next = pos0 + 32 * NW * D + lane;
      if (next < p.max_pages) cp4(smem_u32(s_pt + page_slot + lane), pt_b + next);
    }
      return;
    }
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int r = (lane >> 3) + 4 * e;
      const int pos = pos0 + r;
      const bool ok = pos < kold;
      const int row = ok ? s_pt[page_slot + r] : 0;
      const long long off = (long long)row * rb + hb + 16 * ch;
      if constexpr (STREAM_CA) {
        cp16ca(slot + swz(r, ch), p.k_cache + off, ok ? 16u : 0u, pol_ef);
        cp16ca(slot + 4096 + swz(r, ch), p.v_cache + off, ok ? 16u : 0u, pol_ef);
      } else {
        cp16h(slot + swz(r, ch), p.k_cache + off, ok ? 16u : 0u, pol_ef);
        cp16h(slot + 4096 + swz(r, ch), p.v_cache + off, ok ? 16u : 0u, pol_ef);
      }
    }
    if constexpr (STREAM_CA) {
      const int next = pos0 + 32 * NW * D + lane;
      if (next < p.max_pages) cp4(smem_u32(s_pt + page_slot + lane), pt_b + next);
    }
  };
  if (!WIN) {   // page rows are in: start the K/V loads before the query math
    cp_wait<0>();
    // Streamed page rings are private to each warp; the original staged table is shared by the CTA.
    if constexpr (STREAM_CA) __syncwarp();
    else __syncthreads();
#pragma unroll 1
    for (int d = 0; d < D; d++) {
      if (d < nmine) issue(d);
      cp_commit();
    }
  }
  // No RoPE table is produced by the full STREAM_CA specialization. Query/new-KV publication below
  // still retains the CTA barrier before any cross-warp reads.
  if constexpr (!STREAM_CA) __syncthreads();   // s_rope

  // ---- queries (warps 0-1) and the new K/V rows (warps 2-3; LQ == 8: two passes, tokens 0-3 then 4-7) -> E4M3
  auto qk_row = [&](const uint4& ra, const uint4& rb2, int jj, bool isq, bool use) {
    float x[16];
    x[0] = bflo(ra.x); x[1] = bfhi(ra.x); x[2] = bflo(ra.y); x[3] = bfhi(ra.y);
    x[4] = bflo(ra.z); x[5] = bfhi(ra.z); x[6] = bflo(ra.w); x[7] = bfhi(ra.w);
    x[8] = bflo(rb2.x); x[9] = bfhi(rb2.x); x[10] = bflo(rb2.y); x[11] = bfhi(rb2.y);
    x[12] = bflo(rb2.z); x[13] = bfhi(rb2.z); x[14] = bflo(rb2.w); x[15] = bfhi(rb2.w);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; e++) ss += x[e] * x[e];
    ss += __shfl_xor_sync(DFULL, ss, 1);
    ss += __shfl_xor_sync(DFULL, ss, 2);
    const int part = tid & 3;
    const bool isv = !isq && (nrr >> 1);
    const float post = isq ? 1.f : (isv ? __frcp_rn(vscale) : __frcp_rn(kscale));
    const float rs = isv ? post : rsqrtf(ss * (1.f / 64.f) + p.eps) * post;
#pragma unroll
    for (int e = 0; e < 16; e++) x[e] *= rs;
    if (ROPE && !isv) {
      const float* rp = s_rope + (isq ? jt : jj) * 64;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int f = part * 8 + e;
        const float cn = rp[f], sn = rp[32 + f];
        const float ev = x[2 * e], od = x[2 * e + 1];
        x[2 * e] = ev * cn - od * sn;
        x[2 * e + 1] = ev * sn + od * cn;
      }
    }
    uint4 q8;
    q8.x = e4m3x2(x[0], x[1]) | (e4m3x2(x[2], x[3]) << 16);
    q8.y = e4m3x2(x[4], x[5]) | (e4m3x2(x[6], x[7]) << 16);
    q8.z = e4m3x2(x[8], x[9]) | (e4m3x2(x[10], x[11]) << 16);
    q8.w = e4m3x2(x[12], x[13]) | (e4m3x2(x[14], x[15]) << 16);
    if (isq) {
      *reinterpret_cast<uint4*>(s_q8 + (tid >> 2) * 64 + part * 16) = q8;
    } else if (use) {
      const int off = (nrr & 1) * 64 + part * 16;
      *reinterpret_cast<uint4*>(s_new + jj * 256 + (isv ? 128 : 0) + off) = q8;
      if (owner && jj == jt) *reinterpret_cast<uint4*>((isv ? p.v_cache : p.k_cache) + crow * rb + hb + off) = q8;
    }
  };
  if (LQ == 1) {
    if (warp < 3) qk_row(xr0, xr1, 0, warp < 2, owner && lane < 16);
  } else {
    if (warp < 2 || has_new) qk_row(xr0, xr1, jja, warp < 2, jja <= jt);   // warps 0-1: q rows; 2-3: tokens 0-3
    if (warp >= 2 && jt >= 4 && has_new) qk_row(xr2, xr3, jja + 4, false, jja + 4 <= jt);   // tokens 4-7
  }
  if (WIN) cp_wait<0>();   // page rows
  __syncthreads();         // s_q8, s_new, s_pt
  if (WIN) {
#pragma unroll 1
    for (int d = 0; d < D; d++) {
      if (d < nmine) issue(d);
      cp_commit();
    }
  }

  uint32_t qh[16];   // f16 A fragments: chunk i of KV head 0's rows (gid), then of head 1's rows (gid + 8)
#pragma unroll
  for (int i = 0; i < 4; i++) {
    e4m3x4_to_f16(*reinterpret_cast<const uint32_t*>(s_q8 + gid * 64 + 16 * i + 4 * tig), qh[2 * i], qh[2 * i + 1]);
    e4m3x4_to_f16(*reinterpret_cast<const uint32_t*>(s_q8 + (8 + gid) * 64 + 16 * i + 4 * tig), qh[8 + 2 * i], qh[9 + 2 * i]);
  }
  float o[2][4][4];
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int mt = 0; mt < 4; mt++) o[h][mt][0] = o[h][mt][1] = o[h][mt][2] = o[h][mt][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  const float sc = p.sc_log2 * kscale;

  // ---- main loop: each warp streams its own tiles
  for (int k = 0; k < nmine; k++) {
    cp_wait<D - 1>();
    const int t = warp + NW * k;
    const uint32_t st = wring + (k % D) * WST;
    {   // the block's new rows inside this tile (positions s.., zero-filled by the copy) come from smem
      const int pos0 = kbeg + 32 * t;
      const int n0 = max(pos0, s), n1 = min(pos0 + 32, kend);
      for (int q = lane; q < (n1 - n0) * 16; q += 32) {
        const int pos = n0 + (q >> 4), hv = (q >> 3) & 1, ch = q & 7;
        st_shared_u4(st + hv * 4096 + swz(pos - pos0, ch),
                     *reinterpret_cast<const uint4*>(s_new + (pos - s) * 256 + hv * 128 + 16 * ch));
      }
    }
    __syncwarp();
        tile_compute(o, m, l, qh, st, min(32, kend - (kbeg + 32 * t)), sc, lane);
    __syncwarp();
    if (k + D < nmine) issue(k + D);
    cp_commit();
  }
  cp_wait<0>();
  l[0] += __shfl_xor_sync(DFULL, l[0], 1); l[0] += __shfl_xor_sync(DFULL, l[0], 2);
  l[1] += __shfl_xor_sync(DFULL, l[1], 1); l[1] += __shfl_xor_sync(DFULL, l[1], 2);
  const int NPART = G;
  {
  __syncthreads();   // rings drained: scratch
  float* s_o = s_f;                       // [NW][16 rows][68]
  float* s_m = s_f + NW * 16 * 68;        // [NW][16]
  float* s_l = s_m + NW * 16;
  if (tig == 0) {
    s_m[warp * 16 + gid] = m[0]; s_m[warp * 16 + 8 + gid] = m[1];
    s_l[warp * 16 + gid] = l[0]; s_l[warp * 16 + 8 + gid] = l[1];
  }
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
      for (int cc = 0; cc < 4; cc++)
        s_o[(warp * 16 + 8 * h + 2 * tig + (cc & 1)) * 68 + 16 * mt + 2 * gid + (cc >> 1)] = o[h][mt][cc];
  __syncthreads();
  // ---- CTA merge: thread = (row tid>>3, dims 8*(tid&7)..+8)
  const int hl = tid >> 3, d8 = (tid & 7) * 8;
  float M = NEG_INF;
#pragma unroll
  for (int w = 0; w < NW; w++) M = fmaxf(M, s_m[w * 16 + hl]);
  float Ls = 0.f, acc[8];
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i] = 0.f;
#pragma unroll
  for (int w = 0; w < NW; w++) {
    const float mw = s_m[w * 16 + hl];
    const float f = (mw == NEG_INF) ? 0.f : ex2f(mw - M);
    Ls += s_l[w * 16 + hl] * f;
    const float4 a = *reinterpret_cast<const float4*>(s_o + (w * 16 + hl) * 68 + d8);
    const float4 bq = *reinterpret_cast<const float4*>(s_o + (w * 16 + hl) * 68 + d8 + 4);
    acc[0] += a.x * f; acc[1] += a.y * f; acc[2] += a.z * f; acc[3] += a.w * f;
    acc[4] += bq.x * f; acc[5] += bq.y * f; acc[6] += bq.z * f; acc[7] += bq.w * f;
  }
  if (G == 1) {
    const float inv = (Ls > 0.f) ? vscale * __frcp_rn(Ls) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { acc[i] *= inv; ss += acc[i] * acc[i]; }
    ss += __shfl_xor_sync(DFULL, ss, 1); ss += __shfl_xor_sync(DFULL, ss, 2); ss += __shfl_xor_sync(DFULL, ss, 4);
    const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const uint32_t gw[4] = {gate4.x, gate4.y, gate4.z, gate4.w};
    uint32_t ow[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float y0 = __fdividef(acc[2 * i] * rstd, 1.f + __expf(-bflo(gw[i])));
      const float y1 = __fdividef(acc[2 * i + 1] * rstd, 1.f + __expf(-bfhi(gw[i])));
      __nv_bfloat162 h2 = __floats2bfloat162_rn(y0, y1);
      ow[i] = *reinterpret_cast<uint32_t*>(&h2);
    }
    *reinterpret_cast<uint4*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + hl) * 64 + d8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    return;
  }
  if (CLU) {
    // push with plain DSMEM stores; a cluster barrier publishes them
    {
      const int owner = hl >> p.lrf;
      const uint32_t ldst = smem_u32(s_recv + (((hl & ((1 << p.lrf) - 1)) * G + c) * 68 + d8));
      uint32_t rdst;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(ldst), "r"(owner));
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(rdst), "f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]) : "memory");
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(rdst + 16), "f"(acc[4]), "f"(acc[5]), "f"(acc[6]), "f"(acc[7]) : "memory");
      if ((tid & 7) == 0)
        asm volatile("st.shared::cluster.v2.f32 [%0], {%1,%2};" :: "r"(rdst + (64 - d8) * 4), "f"(M), "f"(Ls) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  } else {
    if (!WIN && p.h16) {   // att-6: O/l in f16, [unit][row][part] so a row's partials are contiguous
      const float inv = (Ls > 0.f) ? __frcp_rn(Ls) : 0.f;
      __half2 h0 = __floats2half2_rn(acc[0] * inv, acc[1] * inv), h1 = __floats2half2_rn(acc[2] * inv, acc[3] * inv);
      __half2 h2 = __floats2half2_rn(acc[4] * inv, acc[5] * inv), h3 = __floats2half2_rn(acc[6] * inv, acc[7] * inv);
      const long long pr = ((long long)v * 16 + hl) * G + c;
      __stcg(reinterpret_cast<uint4*>(reinterpret_cast<__half*>(p.part_o) + pr * 64 + d8),
             make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                        *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3)));
      if ((tid & 7) == 0) __stcg(p.part_ml + pr, make_float2(M, Ls));
    } else {
    float* dst = p.part_o + ((long long)blockIdx.x * 16 + hl) * 64 + d8;
    *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if ((tid & 7) == 0) p.part_ml[(long long)blockIdx.x * 16 + hl] = make_float2(M, Ls);
    }
    __syncthreads();
    if (tid < F) {
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" :: "l"(p.counters + v * F + tid) : "memory");
    }
    if (c >= F) return;
  }
  }

  // ---- finalizer c: rows [c*RF, (c+1)*RF); 16 threads per (row, partial subset), 4 dims each
  const int SPR = 1 << p.lspr;
  const int row = (c << p.lrf) + rl;
  float2 ml[MAXI];
  float4 ov[MAXI];
  if (CLU) {
    if (warp >= (1 << p.lrf)) return;   // arrived already; only the owner warps wait
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    {
      const float* rp = s_recv + (warp * G) * 68;
      float mg[16], lg[16];
      float2 og[16];
#pragma unroll
      for (int g = 0; g < 16; g++) {
        const bool ok = g < G;
        mg[g] = ok ? rp[g * 68 + 64] : NEG_INF;
        lg[g] = ok ? rp[g * 68 + 65] : 0.f;
        og[g] = ok ? *reinterpret_cast<const float2*>(rp + g * 68 + 2 * lane) : make_float2(0.f, 0.f);
      }
      float Mx = NEG_INF;
#pragma unroll
      for (int g = 0; g < 16; g++) Mx = fmaxf(Mx, mg[g]);
      float Lx = 0.f, ax = 0.f, ay = 0.f;
#pragma unroll
      for (int g = 0; g < 16; g++) {
        const float f = (mg[g] == NEG_INF) ? 0.f : ex2f(mg[g] - Mx);
        Lx += f * lg[g]; ax += f * og[g].x; ay += f * og[g].y;
      }
      const float inv = (Lx > 0.f) ? vscale * __frcp_rn(Lx) : 0.f;
      ax *= inv; ay *= inv;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) ss += __shfl_xor_sync(DFULL, ss, o2);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
      const float y0 = __fdividef(ax * rstd, 1.f + __expf(-bflo(gate1)));
      const float y1 = __fdividef(ay * rstd, 1.f + __expf(-bfhi(gate1)));
      __nv_bfloat162 h2 = __floats2bfloat162_rn(y0, y1);
      *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + (c << p.lrf) + warp) * 64 + 2 * lane) = h2;
    }
    return;
    const float* rb0 = s_recv + (rl * G + sub) * 68;
#pragma unroll
    for (int i = 0; i < MAXI; i++) {
      const bool ok = sub + SPR * i < NPART;
      const float* rp = rb0 + SPR * i * 68;
      ml[i] = ok ? *reinterpret_cast<const float2*>(rp + 64) : make_float2(NEG_INF, 0.f);
      ov[i] = ok ? reinterpret_cast<const float4*>(rp)[dc] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  } else {
    if (!WIN && p.h16) {   // att-6 h16b: row c from G f16 partials (O/l) + (m, l); compile-time loops, one block barrier
      float sg[8];
      if (tid < 8) {   // gate sigmoids of dims 8 tid .. 8 tid + 7 while the counter is polled
        const uint32_t gw[4] = {gate4.x, gate4.y, gate4.z, gate4.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          sg[2 * i] = __frcp_rn(1.f + __expf(-bflo(gw[i])));
          sg[2 * i + 1] = __frcp_rn(1.f + __expf(-bfhi(gw[i])));
        }
      }
      if (tid == NT - 1) {
        int* ctr = p.counters + v * F + c;
        while (ld_acquire(ctr) < NPART) __nanosleep(20);
        *ctr = 0;   // every arrival is in: reset for the next call
      }
      __syncwarp();
      __syncthreads();   // the acquire (with its L1 invalidation) is ordered before every thread's loads
      const long long rbase = ((long long)v * 16 + c) * NPART;
      const float2* mlr = p.part_ml + rbase;
      const uint4* orow = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(p.part_o) + rbase * 64);
      const int dq = tid & 7, cq = tid >> 3;   // dims 8 dq .. 8 dq + 7 of partials cq, cq + 16, ...
      auto fin16 = [&](auto kh_c) {
        constexpr int KH = decltype(kh_c)::value;
        uint4 oq[KH];
        float2 mlk[KH];
#pragma unroll
        for (int k = 0; k < KH; k++) {
          const int pc = cq + 16 * k;
          oq[k] = make_uint4(0u, 0u, 0u, 0u);
          mlk[k] = make_float2(NEG_INF, 0.f);
          if (pc < NPART) {
            asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(oq[k].x), "=r"(oq[k].y), "=r"(oq[k].z), "=r"(oq[k].w)
                         : "l"(orow + pc * 8 + dq));
            asm volatile("ld.global.v2.f32 {%0,%1}, [%2];" : "=f"(mlk[k].x), "=f"(mlk[k].y) : "l"(mlr + pc));
          }
        }
        float mw = NEG_INF;
#pragma unroll
        for (int k = 0; k < KH; k++) mw = fmaxf(mw, mlk[k].x);
        mw = fmaxf(mw, __shfl_xor_sync(DFULL, mw, 8));
        mw = fmaxf(mw, __shfl_xor_sync(DFULL, mw, 16));
        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float lw = 0.f;
#pragma unroll
        for (int k = 0; k < KH; k++) {
          const float w = (mlk[k].x == NEG_INF) ? 0.f : ex2f(mlk[k].x - mw) * mlk[k].y;
          lw += w;
          const __half2* hq2 = reinterpret_cast<const __half2*>(&oq[k]);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const float2 f2 = __half22float2(hq2[j]);
            a8[2 * j] = fmaf(w, f2.x, a8[2 * j]);
            a8[2 * j + 1] = fmaf(w, f2.y, a8[2 * j + 1]);
          }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) { a8[j] += __shfl_xor_sync(DFULL, a8[j], 8); a8[j] += __shfl_xor_sync(DFULL, a8[j], 16); }
        lw += __shfl_xor_sync(DFULL, lw, 8);
        lw += __shfl_xor_sync(DFULL, lw, 16);
        if (lane < 8) {
          *reinterpret_cast<float4*>(s_h16 + warp * 64 + 8 * lane) = make_float4(a8[0], a8[1], a8[2], a8[3]);
          *reinterpret_cast<float4*>(s_h16 + warp * 64 + 8 * lane + 4) = make_float4(a8[4], a8[5], a8[6], a8[7]);
        }
        if (lane == 0) { s_h16[4 * 64 + warp] = mw; s_h16[4 * 64 + 4 + warp] = lw; }
      };
      if (NPART <= 144) fin16(std::integral_constant<int, 9>{});
      else fin16(std::integral_constant<int, 16>{});
      __syncthreads();
      if (tid < 8) {   // combine the 4 warps: dims 8 tid .. 8 tid + 7
        float fw[4];
        float Mx = NEG_INF, Lx = 0.f;
#pragma unroll
        for (int w = 0; w < 4; w++) Mx = fmaxf(Mx, s_h16[4 * 64 + w]);
#pragma unroll
        for (int w = 0; w < 4; w++) {
          const float mv = s_h16[4 * 64 + w];
          fw[w] = (mv == NEG_INF) ? 0.f : ex2f(mv - Mx);
          Lx = fmaf(fw[w], s_h16[4 * 64 + 4 + w], Lx);
        }
        const float inv = (Lx > 0.f) ? vscale * __frcp_rn(Lx) : 0.f;
        float a8[8];
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          a8[j] = (fw[0] * s_h16[0 * 64 + 8 * tid + j] + fw[1] * s_h16[1 * 64 + 8 * tid + j] +
                   fw[2] * s_h16[2 * 64 + 8 * tid + j] + fw[3] * s_h16[3 * 64 + 8 * tid + j]) * inv;
          ss += a8[j] * a8[j];
        }
        ss += __shfl_xor_sync(0xffu, ss, 1); ss += __shfl_xor_sync(0xffu, ss, 2); ss += __shfl_xor_sync(0xffu, ss, 4);
        const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
        uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          __nv_bfloat162 h2 = __floats2bfloat162_rn(a8[2 * i] * rstd * sg[2 * i], a8[2 * i + 1] * rstd * sg[2 * i + 1]);
          ow[i] = *reinterpret_cast<uint32_t*>(&h2);
        }
        *reinterpret_cast<uint4*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + c) * 64 + 8 * tid) =
            make_uint4(ow[0], ow[1], ow[2], ow[3]);
      }
      return;
    }
    if (tid == 0) {
      int* ctr = p.counters + v * F + c;
      while (ld_acquire(ctr) < NPART) __nanosleep(20);
      *ctr = 0;   // every arrival is in: reset for the next call
    }
    __syncthreads();
    const long long pslot0 = (long long)v * NPART + sub;
    const float2* pml = p.part_ml + pslot0 * 16 + row;
    const float4* pov = reinterpret_cast<const float4*>(p.part_o + (pslot0 * 16 + row) * 64) + dc;
#pragma unroll
    for (int i = 0; i < MAXI; i++) {
      const bool ok = sub + SPR * i < NPART;
      ml[i] = ok ? __ldcg(pml + (long long)SPR * i * 16) : make_float2(NEG_INF, 0.f);
      ov[i] = ok ? __ldcg(pov + (long long)SPR * i * 256) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
  // merge this thread's partials (own max), then the SPR subsets of the row
  float Mt = NEG_INF;
#pragma unroll
  for (int i = 0; i < MAXI; i++) Mt = fmaxf(Mt, ml[i].x);
  float Lt = 0.f;
  float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int i = 0; i < MAXI; i++) {
    const float f = (ml[i].x == NEG_INF) ? 0.f : ex2f(ml[i].x - Mt);
    Lt += f * ml[i].y;
    a4.x += f * ov[i].x; a4.y += f * ov[i].y; a4.z += f * ov[i].z; a4.w += f * ov[i].w;
  }
  // merge the row's SPR subsets: partner half-warp by shuffle, then the row's other warps through smem
  auto merge2 = [&](float Mo, float Lo, float4 ao) {
    const float Mn = fmaxf(Mt, Mo);
    const float fa = (Mt == NEG_INF) ? 0.f : ex2f(Mt - Mn), fb = (Mo == NEG_INF) ? 0.f : ex2f(Mo - Mn);
    a4.x = fa * a4.x + fb * ao.x; a4.y = fa * a4.y + fb * ao.y; a4.z = fa * a4.z + fb * ao.z; a4.w = fa * a4.w + fb * ao.w;
    Lt = fa * Lt + fb * Lo;
    Mt = Mn;
  };
  if (SPR >= 2) {
    float4 ao;
    const float Mo = __shfl_xor_sync(DFULL, Mt, 16), Lo = __shfl_xor_sync(DFULL, Lt, 16);
    ao.x = __shfl_xor_sync(DFULL, a4.x, 16); ao.y = __shfl_xor_sync(DFULL, a4.y, 16);
    ao.z = __shfl_xor_sync(DFULL, a4.z, 16); ao.w = __shfl_xor_sync(DFULL, a4.w, 16);
    merge2(Mo, Lo, ao);
  }
  bool fin = (SPR == 1) || lane < 16;     // lanes that finalize their row
  if (SPR >= 4) {
    if (lane < 16) { s_mx[warp * 16 + dc] = Mt; s_ls[warp * 16 + dc] = Lt; s_acc[warp * 16 + dc] = a4; }
    __syncthreads();
    const int wpr = SPR >> 1;               // warps per row
    fin = lane < 16 && (warp & (wpr - 1)) == 0;
    if (fin) {
      for (int w = 1; w < wpr; w++) merge2(s_mx[(warp + w) * 16 + dc], s_ls[(warp + w) * 16 + dc], s_acc[(warp + w) * 16 + dc]);
    }
  }
  const float Lr = Lt;
  const float inv = (Lr > 0.f) ? vscale * __frcp_rn(Lr) : 0.f;
  a4.x *= inv; a4.y *= inv; a4.z *= inv; a4.w *= inv;
  float ss = a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
  ss += __shfl_xor_sync(DFULL, ss, 1); ss += __shfl_xor_sync(DFULL, ss, 2);
  ss += __shfl_xor_sync(DFULL, ss, 4); ss += __shfl_xor_sync(DFULL, ss, 8);
  if (fin) {
    const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const float y0 = __fdividef(a4.x * rstd, 1.f + __expf(-bflo(gate2.x)));
    const float y1 = __fdividef(a4.y * rstd, 1.f + __expf(-bfhi(gate2.x)));
    const float y2 = __fdividef(a4.z * rstd, 1.f + __expf(-bflo(gate2.y)));
    const float y3 = __fdividef(a4.w * rstd, 1.f + __expf(-bfhi(gate2.y)));
    __nv_bfloat162 w01 = __floats2bfloat162_rn(y0, y1), w23 = __floats2bfloat162_rn(y2, y3);
    *reinterpret_cast<uint2*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + row) * 64 + 4 * dc) =
        make_uint2(*reinterpret_cast<uint32_t*>(&w01), *reinterpret_cast<uint32_t*>(&w23));
  }
}



}  // namespace dfa

void launch_dfa(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                torch::Tensor counters, int64_t hq, int64_t hkv, int64_t window, int64_t G,
                int64_t F, int64_t chunk, double sc_log2, int64_t rope, int64_t cluster, int64_t d2, int64_t lq,
                int64_t h16) {
  dfa::Params p;
  p.h16 = (int)h16;
  p.off32 = (k_cache.numel() < (1ll << 32) && v_cache.numel() < (1ll << 32)) ? 1 : 0;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.part_o = part_o.data_ptr<float>();
  p.part_ml = reinterpret_cast<float2*>(part_ml.data_ptr<float>());
  p.counters = counters.data_ptr<int>();
  p.NP = (int)(hkv / 2);
  p.hq = (int)hq;
  p.hkv = (int)hkv;
  p.max_pages = (int)page_table.size(1);
  p.row_elems = (int)qkv.stride(0);
  p.window = (int)window;
  p.G = (int)G;
  p.F = (int)F;
  p.chunk = (int)chunk;
  p.sc_log2 = (float)sc_log2;
  p.eps = 1e-5f;
  const int B = (int)seq_lens.size(0);
  const int LQ = (int)lq;   // 1: decode; 8: verify block with every token as its own virtual request
  TORCH_CHECK(LQ == 1 || (LQ == 8 && window && rope && d2 == 0), "launch_dfa: q_len 8 needs a sliding RoPE layer");
  const int grid = B * p.NP * LQ * p.G;
  int lrf = 0;
  while ((1 << lrf) * p.F < 16) ++lrf;                 // rows per finalizer = 16 / F
  p.lrf = (p.G == 1) ? 0 : lrf;
  p.lspr = (p.G == 1) ? 0 : 3 - lrf;                    // slots per row = 8 / (rows per finalizer)
  const int spr = 1 << p.lspr;
  constexpr int D = DFA_D;
  const int need = (p.G + spr - 1) / spr;   // partials per finalizer thread
  const int ptcap = window ? (int)((window + p.G - 1) / p.G + 1) : p.chunk;
  p.ptcap = (ptcap + 3) & ~3;
  bool clu = cluster != 0;
  const bool two = d2 != 0 && !window && !clu;   // full layers, two CTAs per SM: ring depth 2
  // Stream page indices only for large full-decode batches. This keeps the L1-cached K/V path within the
  // shared-memory capacity where it is beneficial; all short contexts retain the established path.
  const bool stream_ca = two && !rope && B * p.NP >= 12 && (int64_t)B * p.NP * p.max_pages >= 1000000;
  if (stream_ca) p.ptcap = dfa::NW * 2 * 32;
  int smem = dfa::NW * (two ? 2 : D) * dfa::WST + 16 * 64 + LQ * 512 + p.ptcap * 4 + (clu ? 16 * 68 * 4 + 16 : 0);
  if (stream_ca) smem = max(smem, 80 * 1024);   // retain capacity for two CTAs per SM
  // one CTA per SM inside a cluster; cluster == 2: smem not raised (the clusters then need two-CTA/SM capacity to
  // fit at once, while the grid itself still spreads over the SMs)
  if (clu && cluster != 2 && smem < 116 * 1024) smem = 116 * 1024;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto go = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (!clu) {
      kern<<<grid, dfa::NT, smem, stream>>>(p);
      return;
    }
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(dfa::NT); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = p.G; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, p);
  };
  TORCH_CHECK((p.h16 ? (p.F == 16 && p.G <= 16 * dfa::MAXI && p.G <= 2 * dfa::NT) : need <= dfa::MAXI) && smem <= 227 * 1024, "launch_dfa: bad split");
  TORCH_CHECK(!clu || (p.F == p.G && p.G <= 16), "launch_dfa: cluster merge needs F == G <= 16");
  if (clu) {   // every cluster resident at once? (else the global merge, same workspace)
    static int max_clusters[2][17][2] = {};
    int& mc = max_clusters[LQ == 8][p.G][cluster == 2];
    if (mc == 0) {
      auto kern = LQ == 8 ? dfa::dec_kernel<true, true, D, 2, true, 8>
                : window ? (rope ? dfa::dec_kernel<true, true, D, 2, true, 1> : dfa::dec_kernel<true, false, D, 2, true, 1>)
                         : (rope ? dfa::dec_kernel<false, true, D, 2, true, 1> : dfa::dec_kernel<false, false, D, 2, true, 1>);
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(grid); cfg.blockDim = dim3(dfa::NT); cfg.dynamicSmemBytes = smem;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeClusterDimension;
      at[0].val.clusterDim.x = p.G; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
      cfg.attrs = at; cfg.numAttrs = 1;
      int n = 0;
      if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) { cudaGetLastError(); n = -1; }
      mc = n;
    }
    if (mc < grid / p.G) clu = false;
  }
  if (LQ == 8) {
    if (clu) go(dfa::dec_kernel<true, true, D, 2, true, 8>);
    else if (need <= 2) go(dfa::dec_kernel<true, true, D, 2, false, 8>);
    else if (need <= 4) go(dfa::dec_kernel<true, true, D, 4, false, 8>);
    else go(dfa::dec_kernel<true, true, D, dfa::MAXI, false, 8>);
  } else if (clu) {
    if (window && rope) go(dfa::dec_kernel<true, true, D, 2, true, 1>);
    else if (window) go(dfa::dec_kernel<true, false, D, 2, true, 1>);
    else if (rope) go(dfa::dec_kernel<false, true, D, 2, true, 1>);
    else go(dfa::dec_kernel<false, false, D, 2, true, 1>);
  } else if (window && rope) {
    if (need <= 2) go(dfa::dec_kernel<true, true, D, 2, false, 1>);
    else if (need <= 4) go(dfa::dec_kernel<true, true, D, 4, false, 1>);
    else if (need <= 8) go(dfa::dec_kernel<true, true, D, 8, false, 1>);
    else go(dfa::dec_kernel<true, true, D, dfa::MAXI, false, 1>);
  } else if (two) {
    if (stream_ca && need <= 4) go(dfa::dec_kernel<false, false, 2, 4, false, 1, true>);
    else if (stream_ca) go(dfa::dec_kernel<false, false, 2, dfa::MAXI, false, 1, true>);
    else if (rope) go(dfa::dec_kernel<false, true, 2, dfa::MAXI, false, 1>);
    else if (need <= 4) go(dfa::dec_kernel<false, false, 2, 4, false, 1>);
    else go(dfa::dec_kernel<false, false, 2, dfa::MAXI, false, 1>);
  } else if (!window && !rope) {
    if (need <= 4) go(dfa::dec_kernel<false, false, D, 4, false, 1>);
    else go(dfa::dec_kernel<false, false, D, dfa::MAXI, false, 1>);
  } else if (window) go(dfa::dec_kernel<true, false, D, dfa::MAXI, false, 1>);
  else go(dfa::dec_kernel<false, true, D, dfa::MAXI, false, 1>);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// =====================================================================================================================
// dsl (att-5): sliding-window decode at small batch, latency-first. One cluster of G CTAs per (request, KV pair, block
// token); CTA c attends to 2048/G keys of the window. Warp (h, half) owns complete rows: the 8 query heads of KV head h
// over half of the CTA's keys, so there is no CTA-level merge. Partials are scaled to a fixed reference (logits of
// RMS-normed q and k are bounded, |x| < 100 in log2 units) and pushed with st.async into the owner CTA of each row,
// which sums them (no max/exp merge) and finalizes. K rows and V rows are separate cp.async groups (QK and the softmax
// overlap the V arrival); page entries go straight to registers.
// =====================================================================================================================
#ifndef DSL_NW
#define DSL_NW 8
#endif
#ifndef DSL_NOPM
#define DSL_PM
#endif
#ifndef DSL_NWV
#define DSL_NWV DSL_NW   // warps per CTA on the verify (q_len 8) cluster path
#endif
#ifndef DSL_NWC2
#define DSL_NWC2 DSL_NW  // warps per CTA on the decode cluster paths at natural shared memory (2 CTAs/SM)
#endif
#ifndef DSL_NWG67
#define DSL_NWG67 6      // warps per CTA of the 7- / 6-CTA decode plans (2 CTAs/SM; 6 beats 8 by ~0.3us at B=32)
#endif
#ifndef DSL_NOVEARLY
#define DSL_VEARLY       // V^T fragments built right after QK (V lands while QK runs), PV right after the softmax
#endif
#ifndef DSL_NOFIN2
#define DSL_FIN2         // owner: L summed from broadcast reads (no shuffles), sigmoid(gate) before the wait
#endif
#ifndef DSL_NOPTPF
#define DSL_PTPF         // page-table rows prefetched into L2 when the table is small (shape gate, see launch_dsl)
#endif
#ifndef DSL_PTPF_EARLY
#define DSL_PTPF_LATE    // the prefetch branch sits AFTER the early loads: that branch also keeps ptxas from sinking the
                         // query/scale/gate/cache_loc loads below the K/V LDGSTS block (checked in SASS; without it they
                         // issue after the gathers and queue behind them: verify-1 sliding +6-8%, B=2 +9%, d16 +5%)
#endif
#ifndef DSL_PIN_NONE
#define DSL_PIN_CALL1    // v3.5: one thread calls an opaque (__noinline__) function after the early loads; ptxas never moves
                         // instructions across a CALL, so the q/scale/gate/cache_loc loads stay in front of the K/V gathers
                         // (v3.4 got the same pin by accident from the prefetch's 64-bit division subroutine call)
#define DSL_PTPF_HOSTPER // and the prefetch slice is host-computed (32-bit device math: no division call left to rely on)
#endif
#ifndef DSL_NOVTAB
#define DSL_VTAB         // verify: one sincos per thread fills the (position, frequency) RoPE table first; the query and
                         // the new rows read it (verify-1 -1.2%, B=2 -4.5%: the new-row CTA lost its second sincos chain)
#endif
namespace dsl {

constexpr int NT = 128;
#ifdef DSL_PROF
__device__ long long g_dbg[512 * 16 + 512 * 128];
// per-warp stamps (lane 0): [512 CTAs][8 warps][8]
#define TW(k) do { if ((threadIdx.x & 31) == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) :: "memory"); g_dbg[512 * 16 + blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + (k)] = t_; } } while (0)
#define TS(k) do { if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) :: "memory"); g_dbg[blockIdx.x * 16 + (k)] = t_; \
  if ((k) == 0 || (k) == 14) { long long g_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_) :: "memory"); g_dbg[blockIdx.x * 16 + ((k) == 0 ? 7 : 15)] = g_; } } } while (0)
#define TSV(k, dep) do { if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) : "r"((int)(dep)) : "memory"); g_dbg[blockIdx.x * 16 + (k)] = t_; } } while (0)
#else
#define TS(k) do {} while (0)
#define TSV(k, dep) do {} while (0)
#define TW(k) do {} while (0)
#endif
constexpr float LOG2_448 = 8.807354922057604f;
constexpr float NEG_INF = -__builtin_huge_valf();
#define DSF 0xffffffffu

struct Params {   // fields in order of first use
  int max_pages, row_elems, NP, hq, hkv, window, ptpf;   // ptpf: prefetch the page-table rows into L2 (small tables)
  int off32;       // both caches < 2^32 bytes: 32-bit row offsets in the gather fast path
  int ptper;       // page-table prefetch: bytes per CTA slice of a request's row (host-computed, 16-B multiple)
  float sc_log2, eps;
  const int* seq_lens;
  const int* page_table;
  const __nv_bfloat16* qkv;
  const float* inv_freq;
  const float* k_scale;
  const float* v_scale;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  __nv_bfloat16* out;
  float* acc;      // global merge: [nvq][16][64] then [nvq][16], zero between calls
  int* counters;   // global merge: [nvq], zero between calls
  int nvq;         // virtual requests (request, KV pair, token)
  int kv_mb2;      // 2 MB pages spanned by each cache tensor (from its shape)
};

DEVI uint32_t su32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prm(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
DEVI void mma8(float (&c)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {   // rows 8..15 of A are zero
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
DEVI void mmaV(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void hmma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t h2f(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r; }
// two E4M3 (low / high byte of a 16-bit half) -> f16x2, exact
DEVI uint32_t e4lo(uint32_t w) { uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n" : "=r"(r) : "r"(w)); return r; }
DEVI uint32_t e4hi(uint32_t w) { uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;}\n" : "=r"(r) : "r"(w)); return r; }
DEVI uint32_t pk4(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      " mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
DEVI void cp16(uint32_t dst, const void* src, uint32_t n) {
#ifdef DSL_CA
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
#endif
}
DEVI void cp16f(uint32_t dst, const void* src) {   // full row: no zero-fill operand
#ifdef DSL_CA
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#endif
}
DEVI void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
// A call ptxas cannot see into: it does not move instructions across a CALL, while it does move ld.global.nc loads
// across bar.sync (read-only loads need no ordering) - the call keeps the early loads in front of the K/V gathers.
__device__ __noinline__ void pin_schedule() { asm volatile("" ::: "memory"); }
template <int N> DEVI void waitg() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DEVI void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI void ldsm2t(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
DEVI void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI int ldv_s32(const int* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEVI uint32_t ldv_u32(const void* p) { uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEVI float ldv_f32(const float* p) { float v; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
DEVI uint2 ldv_v2(const void* p) { uint2 v; asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DEVI uint4 ldv_v4(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
DEVI uint32_t swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI float blo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
DEVI uint32_t e4x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
DEVI void rope_sincos(float ang, float& sn, float& cn) {   // fp32 angle, reduced mod 2 pi in double
  const double a = (double)ang;
  const double k = rint(a * 0.15915494309189535);
  const float r = (float)fma(-k, 6.283185307179586, a);
  __sincosf(r, &sn, &cn);   // |r| <= pi: abs error ~1e-6 (the accurate sincosf costs ~1 us of latency here)
}
DEVI void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI uint32_t mapa(uint32_t a, int rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEVI void push2(uint32_t ra, float x, float y, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(ra), "f"(x), "f"(y), "r"(rb) : "memory");
}
DEVI void st2c(uint32_t ra, float x, float y) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(ra), "f"(x), "f"(y) : "memory");
}
DEVI void st1c(uint32_t ra, float x) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(ra), "f"(x) : "memory"); }
DEVI void push1(uint32_t ra, float x, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(x)), "r"(rb) : "memory");
}

template <int LQ, int G, bool ROPE, bool CLU, int NW>
__global__ void __launch_bounds__(NW * 32, 1) kern(const Params p) {
#ifdef DSL_VEARLY
  constexpr bool VE = true;
#else
  constexpr bool VE = false;
#endif
  constexpr int NTH = NW * 32;
  constexpr int PARTS = NW / 2;     // key parts per CTA: warp (h, part) owns KV head h's rows over one part
  constexpr int NK = ((2048 + G - 1) / G + 127) / 128 * 128;   // most keys per CTA (window 2048), padded to 128 (G = 3: 768)
  constexpr int NH = NK / PARTS;    // keys of one part (computed by its two warps, gathered by them too)
  constexpr int TK = NH < 64 ? NH : (NH % 64 == 0 ? 64 : 32);   // keys per tile (G = 6: 96-key parts in 32-key tiles)
  constexpr int NTT = NH / TK;      // tiles per part
  constexpr int NTN = TK / 8;       // n-tiles per tile
  constexpr int HK = TK / 2;        // keys of a tile gathered by one warp
  constexpr int RPO = CLU ? (16 + G - 1) / G : 16;   // rows finalized per CTA (G = 3: 6, 6, 4; global merge: all 16)
#ifdef DSL_PM
  constexpr int NS = G;             // cluster partials per row (the key parts are added inside the CTA first)
#else
  constexpr int NS = PARTS * G;     // cluster partials per row
#endif
  constexpr int REC = 68;           // floats per partial record
  // G = 6 / 7 (2 CTAs/SM plans): the part partials go into the part's own finished K/V tiles (-15 KB: 101 KB fits twice)
  constexpr bool PAL = CLU && (G == 6 || G == 7);
  static_assert(NH % TK == 0, "tiles");
  static_assert(!CLU || RPO <= NW, "cluster path: one owner warp per finalized row");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sK = smem;
  uint8_t* sV = smem + NK * 128;
  uint8_t* s_new = sV + NK * 128;                                  // [LQ][K 128 B | V 128 B]
  float* s_recv = reinterpret_cast<float*>(s_new + LQ * 256);      // CLU: [RPO][NS][REC]; global: gates [16][64] bf16
  float* s_recvL = s_recv + (CLU ? RPO * NS * REC : 512);          // CLU: [RPO][NS]
  uint64_t* s_bar = reinterpret_cast<uint64_t*>(s_recvL + (CLU ? ((RPO * NS + 3) & ~3) : 4));   // keep 16-B alignment below
  float2* s_rope = reinterpret_cast<float2*>(s_bar + 2);           // [LQ][32] (cos, sin) of positions s + j
  int* s_flag = reinterpret_cast<int*>(s_rope + LQ * 32);
  float* s_part = reinterpret_cast<float*>(s_flag + 4);              // [2 heads][PARTS - 1][32 lanes][20] part partials
  TS(0);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int h = warp & 1, half = warp >> 1;   // half = key part
  const int v = blockIdx.x / G;
  int c = blockIdx.x - v * G;
  if (CLU) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
  const int vr = v / LQ, jt = v - vr * LQ;
  const int b = vr / p.NP, hp = vr - b * p.NP;
  // rows this CTA finalizes (the last cluster rank may own fewer; G = 7: rank 6 owns none). The clamp only where it can
  // bite: the other plans' kernels stay byte-identical to v3.6's (v1s / d16s SASS)
  const int nrows = CLU ? (G == 7 ? max(0, min(RPO, 16 - c * RPO)) : min(RPO, 16 - c * RPO)) : 16;
  if (CLU) {
    if (tid == 0) {   // the receive barrier: one local arrival with the expected bytes, completed by the pushes
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(s_bar)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // relaxed arrive: fence.mbarrier_init already orders the init (a .release arrive costs a GPU-scope MEMBAR)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // waited for before the first push
  }

  // ---- loads that need nothing but the parameters (volatile: they stay in front of the gathers)
  const int s = ldv_s32(p.seq_lens + b);
#ifndef DSL_PTPF_TID
#define DSL_PTPF_TID 0
#endif
  // (att-1's idea, att-6's measurement) the request's WHOLE page-table row into L2, split over the request's CTAs: the
  // addresses come from the shape only (the same work whatever seq is); the window's entries, loaded once seq is
  // known, then hit L2 or merge with the in-flight fill. Issued after the issuing thread's own independent loads
  // (DSL_PTPF_LATE). Keep the (runtime) branch even when the prefetch is off: it is the basic-block boundary that pins
  // the early loads in front of the gathers (ptxas moves ld.global.nc past cp.async otherwise, asm volatile or not; the
  // DSL_PROF stamps hide this because their own branches pin the loads - check the plain build's SASS).
  auto ptpf_issue = [&]() {
    if (p.ptpf && tid == DSL_PTPF_TID) {
#ifdef DSL_PTPF_HOSTPER
      // 32-bit math only (the table is <= 1 MB when ptpf is set) and the slice size from the host: no 64-bit division
      // in the issuing warp's prologue
      const int ci = (hp * LQ + jt) * G + c;
      const int tb = (p.nvq / (p.NP * LQ)) * p.max_pages * 4 & ~15;
      const int r0 = (b * p.max_pages * 4) & ~15;
      const int r1 = min(tb, ((b + 1) * p.max_pages * 4 + 15) & ~15);
      const int c0 = r0 + ci * p.ptper, c1 = min(r1, c0 + p.ptper);
      if (c1 > c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(p.page_table) + c0), "r"(c1 - c0) : "memory");
#else
      const int nch = p.NP * LQ * G, ci = (hp * LQ + jt) * G + c;
      const long long tb = (long long)(p.nvq / (p.NP * LQ)) * p.max_pages * 4;      // table bytes
      const long long r0 = ((long long)b * p.max_pages * 4) & ~15ll;
      const long long r1 = min(tb & ~15ll, ((long long)(b + 1) * p.max_pages * 4 + 15) & ~15ll);
      const long long per = (((r1 - r0) / nch) + 15) & ~15ll;
      const long long c0 = r0 + ci * per, c1 = min(r1, c0 + per);
      if (c1 > c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(p.page_table) + c0), "r"((int)(c1 - c0)) : "memory");
#endif
    }
  };
#if !defined(DSL_PTPF_LATE) && !defined(DSL_PTPF_NONE)
  ptpf_issue();
#endif
#ifdef DSL_TLB
  // warm the address translation of both cache tensors (one line per 2 MB, extent from the shape) while seq_len and
  // the page entries are in flight
  for (int i = c * NTH + tid; i < p.kv_mb2; i += G * NTH) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.k_cache + ((long long)i << 21)));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.v_cache + ((long long)i << 21)));
  }
#endif
  const int* pt_b = p.page_table + (long long)b * p.max_pages;
  const __nv_bfloat16* xblk = p.qkv + (long long)b * LQ * p.row_elems;
  const __nv_bfloat16* xrow = xblk + (long long)jt * p.row_elems;
  uint2 qr[4];
  {
    const __nv_bfloat16* qs = xrow + (16 * hp + 8 * h + gid) * 64 + 4 * tig;
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = ldv_v2(qs + 16 * i);
  }
  const float invf = ROPE ? ldv_f32(p.inv_freq + lane) : 0.f;
  const float kscale = ldv_f32(p.k_scale), vscale = ldv_f32(p.v_scale);
  // new K/V rows of the block tokens (thread = token nj, row nr: K head 0/1, V head 0/1, 16-dim part np)
  const int nj = (LQ == 1) ? 0 : (tid >> 4), nr = (tid >> 2) & 3, np = tid & 3;
  const bool nact = (LQ == 1) ? (tid < 16) : (tid < 128 && nj <= jt);
  uint4 nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = nx0;
  long long crow = 0;   // the token's cache row (loaded now: after the gathers it would queue behind them)
  if (nact) asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(crow) : "l"(p.cache_loc + (long long)b * LQ + jt));
  if (nact) {
    const uint4* src = reinterpret_cast<const uint4*>(xblk + (long long)nj * p.row_elems +
                                                      (p.hq + (nr >> 1) * p.hkv + 2 * hp + (nr & 1)) * 64 + np * 16);
    nx0 = ldv_v4(src);
    nx1 = ldv_v4(src + 1);
  }
  const __nv_bfloat16* gbase = xrow + (p.hq + 2 * p.hkv) * 64 + (16 * hp) * 64;
  uint32_t gate = 0u;
  uint4 gate4 = make_uint4(0u, 0u, 0u, 0u);
  if (CLU) { if (warp < nrows) gate = ldv_u32(gbase + (c * RPO + warp) * 64 + 2 * lane); }
  else if (tid < 128) gate4 = ldv_v4(gbase + (tid >> 3) * 64 + (tid & 7) * 8);   // all 16 rows (any CTA may finalize)
#if defined(DSL_PTPF_LATE) && !defined(DSL_PTPF_NONE)
  ptpf_issue();
#endif
#if defined(DSL_PIN_CALL)
  pin_schedule();
#elif defined(DSL_PIN_CALL1)
  if (tid == 0) pin_schedule();   // the call's position pins the schedule for every thread; only one thread pays it
#elif defined(DSL_PIN_CTA)
  // explicit pin: ptxas never moves memory operations across a barrier, so the early loads above stay in front of the
  // K/V gathers below (they are issued, not waited for)
  bar_named(14, NTH);
#elif defined(DSL_PIN_WARP)
  bar_named(14 - (warp & 1), 32);   // per-warp barrier (count 32): a scheduling fence without cross-warp waiting
#endif

  // ---- this CTA's key range [kbeg, kend) of the token's window; positions >= s are the block's new rows
  TSV(1, s);
  const int pos = s + jt;
  const int lo = max(0, pos + 1 - p.window);
  const int K = pos + 1 - lo;
  const int kbeg = lo + (c * K) / G, kend = lo + ((c + 1) * K) / G;
  const int nk = kend - kbeg;
  const int kold = max(0, min(kend, s) - kbeg);
  // gathering: warp (h, part) loads keys NH part + TK t + HK h + [0, HK) of every tile t
  int pe[NTT];
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
    const int r = NH * half + TK * t + HK * h + lane;
    pe[t] = (lane < HK && r < kold) ? ldv_s32(pt_b + kbeg + r) : 0;
  }
  // decode with the page entries coming from DRAM (no page-table prefetch): the queries' RoPE + RMS-norm + FP8
  // rounding needs only the early loads and pos, so it runs while the entries are in flight instead of after the
  // gathers' issue (at 2 CTAs/SM the late prep put the slowest CTAs' first tile at q-done + 0.2us - att-6's timeline)
  float rc = 1.f, rsn = 0.f;
  uint32_t qh[8];
  auto qprep = [&]() {
    float x[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[4 * i] = blo(qr[i].x); x[4 * i + 1] = bhi(qr[i].x); x[4 * i + 2] = blo(qr[i].y); x[4 * i + 3] = bhi(qr[i].y);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(DSF, ss, 1);
    ss += __shfl_xor_sync(DSF, ss, 2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rs;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) {   // pair (4 tig + 16 i + 2 j, +1): frequency 2 tig + 8 i + j
        const float cn = __shfl_sync(DSF, rc, 2 * tig + 8 * i + j), sn = __shfl_sync(DSF, rsn, 2 * tig + 8 * i + j);
        if (ROPE) {
          const float ev = x[4 * i + 2 * j], od = x[4 * i + 2 * j + 1];
          x[4 * i + 2 * j] = ev * cn - od * sn;
          x[4 * i + 2 * j + 1] = ev * sn + od * cn;
        }
      }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t q8 = e4x2(x[4 * i], x[4 * i + 1]) | (e4x2(x[4 * i + 2], x[4 * i + 3]) << 16);
      qh[2 * i] = e4lo(q8);       // FP8-rounded query in f16 (exact): dims 16i + 4tig, +1
      qh[2 * i + 1] = e4hi(q8);   //                                   dims 16i + 4tig + 2, +3
    }
  };
#ifdef DSL_EARLYQ   // measured neutral at the full 2048-key window (B=4..30 within +-1%): off
  const bool early_q = (LQ == 1) && !p.ptpf;
#else
  const bool early_q = false;
#endif
  if (early_q) {
    if (ROPE) rope_sincos((float)pos * invf, rsn, rc);
    qprep();
  }
  TSV(2, pe[0]);
#ifdef DSL_PROF
  { int x_ = pe[0]; for (int t_ = 1; t_ < NTT; ++t_) x_ ^= pe[t_]; if ((lane & 31) == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) : "r"(x_) : "memory"); g_dbg[512 * 16 + blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + 13] = t_; } }
#endif
  if (CLU && tid == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(s_bar)), "r"(nrows * NS * 65 * 4) : "memory");
  if (!CLU && tid < 128) *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(s_recv) + tid * 16) = gate4;   // gates [16][64]

  // ---- per tile: K rows (one group), then V rows (one group); lane: rows (lane >> 3) + 4e, 16-byte chunk lane & 7
  const long long rb = (long long)p.hkv * 64;
  const int hb = hp * 128;
  const uint32_t sKs = su32(sK), sVs = su32(sV);
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
#ifdef DSL_FASTISSUE
    // (att-4's / att-1's finding) warp-uniform fast path when every row of this warp's slice is a cached key: 32-bit
    // offsets and plain cp.async without the zero-fill operand; the general form below stays for partial slices
    if (p.off32 && NH * half + TK * t + HK * h + HK <= kold) {
      uint32_t go[HK / 4];
#pragma unroll
      for (int e = 0; e < HK / 4; ++e) {
        const int rr = (lane >> 3) + 4 * e;
        go[e] = (uint32_t)__shfl_sync(DSF, pe[t], rr) * (uint32_t)rb + (uint32_t)(hb + 16 * (lane & 7));
        cp16f(sKs + swz(NH * half + TK * t + HK * h + rr, lane & 7), p.k_cache + go[e]);
      }
      commit();
#pragma unroll
      for (int e = 0; e < HK / 4; ++e)
        cp16f(sVs + swz(NH * half + TK * t + HK * h + (lane >> 3) + 4 * e, lane & 7), p.v_cache + go[e]);
      commit();
      continue;
    }
#endif
    long long goff[HK / 4];
#pragma unroll
    for (int e = 0; e < HK / 4; ++e) {
      const int rr = (lane >> 3) + 4 * e;
      const int row = __shfl_sync(DSF, pe[t], rr);
      goff[e] = (long long)row * rb + hb + 16 * (lane & 7);
      const int r = NH * half + TK * t + HK * h + rr;
      cp16(sKs + swz(r, lane & 7), p.k_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
#pragma unroll
    for (int e = 0; e < HK / 4; ++e) {
      const int r = NH * half + TK * t + HK * h + (lane >> 3) + 4 * e;
      cp16(sVs + swz(r, lane & 7), p.v_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
  }
  TS(3);
  TW(12);

  // ---- while the rows are in flight: the RoPE table (lane = frequency), the queries, the block's new rows
#ifdef DSL_VTAB
  // verify blocks: one sincos per thread fills the block's whole (position, frequency) table first; the query's (cos, sin)
  // and the new rows' come from it (the new-row CTA no longer runs a second sincos chain after the query's)
  constexpr bool VTAB = (LQ > 1) && (NTH >= 32 * LQ);
  if (VTAB && ROPE) {
    if (NTH == 32 * LQ || tid < 32 * LQ) {   // the first 32 LQ threads (at 8 warps all: folded, v3.6's code)
      float sn, cn;
      rope_sincos((float)(s + (tid >> 5)) * invf, sn, cn);   // position s + tid / 32, frequency tid & 31 = lane
      s_rope[tid] = make_float2(cn, sn);
    }
    __syncthreads();
    const float2 cs = s_rope[jt * 32 + lane];
    rc = cs.x; rsn = cs.y;
  } else if (ROPE && !early_q) {
    rope_sincos((float)pos * invf, rsn, rc);
  }
#else
  constexpr bool VTAB = false;
  if (ROPE && !early_q) rope_sincos((float)pos * invf, rsn, rc);
#endif
  if (!early_q) qprep();
  const bool newrows = kend > s;   // this CTA's range holds new rows (CTA-uniform)
  // decode: the new token sits at the query's position, so its K row takes (cos, sin) from this warp's table by shuffle
  float ncs[8], nsn[8];
  if (LQ == 1 && ROPE && newrows && warp == 0) {
#pragma unroll
    for (int e = 0; e < 8; ++e) { ncs[e] = __shfl_sync(DSF, rc, (lane & 3) * 8 + e); nsn[e] = __shfl_sync(DSF, rsn, (lane & 3) * 8 + e); }
  }
  if (LQ > 1 && ROPE && newrows && !VTAB) {
#pragma unroll
    for (int e = tid; e < 32 * LQ; e += NTH) {
      float sn, cn;
      rope_sincos((float)(s + (e >> 5)) * invf, sn, cn);   // frequency e & 31 = lane
      s_rope[e] = make_float2(cn, sn);
    }
    __syncthreads();
  }
  if (newrows && nact) {   // build them (the CTA holding pos also stores them in the cache)
    float x[16];
    const uint32_t w[8] = {nx0.x, nx0.y, nx0.z, nx0.w, nx1.x, nx1.y, nx1.z, nx1.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) { x[2 * e] = blo(w[e]); x[2 * e + 1] = bhi(w[e]); }
    const bool isv = nr >= 2;
    float ss = 0.f;   // every thread of the half-warp takes part in the shuffles (V rows ignore the result)
#pragma unroll
    for (int e = 0; e < 16; ++e) ss = fmaf(x[e], x[e], ss);
    const uint32_t hmask = 0xffffu << (16 * ((lane >> 4) & 1));
    ss += __shfl_xor_sync(hmask, ss, 1);
    ss += __shfl_xor_sync(hmask, ss, 2);
    const float scl = isv ? 1.f / vscale : rsqrtf(ss * (1.f / 64.f) + p.eps) / kscale;
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= scl;
    if (ROPE && !isv) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float2 cs = (LQ == 1) ? make_float2(ncs[e], nsn[e]) : s_rope[nj * 32 + np * 8 + e];
        const float ev = x[2 * e], od = x[2 * e + 1];
        x[2 * e] = ev * cs.x - od * cs.y;
        x[2 * e + 1] = ev * cs.y + od * cs.x;
      }
    }
    uint4 q8;
    q8.x = e4x2(x[0], x[1]) | (e4x2(x[2], x[3]) << 16);
    q8.y = e4x2(x[4], x[5]) | (e4x2(x[6], x[7]) << 16);
    q8.z = e4x2(x[8], x[9]) | (e4x2(x[10], x[11]) << 16);
    q8.w = e4x2(x[12], x[13]) | (e4x2(x[14], x[15]) << 16);
    const int off = (nr & 1) * 64 + np * 16;
    *reinterpret_cast<uint4*>(s_new + nj * 256 + (isv ? 128 : 0) + off) = q8;
    if (nj == jt && kbeg <= pos && pos < kend) {
      *reinterpret_cast<uint4*>((isv ? p.v_cache : p.k_cache) + crow * rb + hb + off) = q8;
    }
  }
  TS(4);
  __syncthreads();   // s_new, gates
  TS(5);

  // new rows of tile t inside this warp's gather range: relative keys [max(kold, g0), min(nk, g0 + HK))
  auto patch = [&](uint8_t* tile, int which, int t) {
    const int g0 = NH * half + TK * t + HK * h;
    const int pr0 = max(kold, g0), pr1 = min(nk, g0 + HK);
    for (int q = lane; q < (pr1 - pr0) * 8; q += 32) {
      const int r = pr0 + (q >> 3), ch = q & 7;
      *reinterpret_cast<uint4*>(tile + swz(r, ch)) = *reinterpret_cast<const uint4*>(s_new + (kbeg + r - s) * 256 + which * 128 + 16 * ch);
    }
  };

  // ---- tiles: QK (f16, K converted per chunk), online softmax (row gid), PV (f16 P, V^T via ldmatrix.trans)
  const float scl2 = p.sc_log2 * kscale;
  float m = NEG_INF, lsum = 0.f;
#ifdef DSL_QKT
  float mA = NEG_INF, mB = NEG_INF, lA = 0.f, lB = 0.f;   // heads 2 tig, 2 tig + 1 (S^T layout: keys on rows)
#endif
  float o[4][4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
    const int kb = NH * half + TK * t;   // first key of the tile (relative)
    if (t == 0) waitg<2 * NTT - 1>(); else if (t == 1) waitg<(2 * NTT - 3 > 0 ? 2 * NTT - 3 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 5 > 0 ? 2 * NTT - 5 : 0)>(); else if (t == 3) waitg<(2 * NTT - 7 > 0 ? 2 * NTT - 7 : 0)>();
    else waitg<0>();
    if (t == 0) TS(6);
    if (t == 0) TW(0);
    patch(sK, 0, t);
    bar_named(1 + half, 64);
    if (t == 0) TW(1);
#ifdef DSL_QKT
    // S^T = K Q^T: A = 16 keys x 16 dims (all MMA rows used), B = Q^T (the query fragments as they are) -> half the
    // HMMAs of S = Q K^T with its 8 zero rows. sT[m2]: (key 16 m2 + gid | + 8, heads 2 tig / 2 tig + 1)
    constexpr int NM = TK / 16;
    float sT[NM][4];
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      sT[m2][0] = sT[m2][1] = sT[m2][2] = sT[m2][3] = 0.f;
      uint32_t ka[4], kc[4];
      ldsm4(sKs + swz(kb + 16 * m2 + (lane & 7), 4 * h + (lane >> 3)), ka[0], ka[1], ka[2], ka[3]);
      ldsm4(sKs + swz(kb + 16 * m2 + 8 + (lane & 7), 4 * h + (lane >> 3)), kc[0], kc[1], kc[2], kc[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        hmma(sT[m2], e4lo(ka[i]), e4lo(kc[i]), e4hi(ka[i]), e4hi(kc[i]), qh[2 * i], qh[2 * i + 1]);
    }
#else
    float sc_[NTN][4];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) {
      sc_[nt][0] = sc_[nt][1] = sc_[nt][2] = sc_[nt][3] = 0.f;
      uint32_t kr[4];
      ldsm4(sKs + swz(kb + 8 * nt + (lane & 7), 4 * h + (lane >> 3)), kr[0], kr[1], kr[2], kr[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i)   // chunk i = dims 16i..: k order permuted the same way as the query fragments
        hmma(sc_[nt], qh[2 * i], 0u, qh[2 * i + 1], 0u, e4lo(kr[i]), e4hi(kr[i]));
    }
#endif
    uint32_t vf[TK / 16][4][4];   // [k16 step][mt]: the A fragments of V^T (f16), early-V path only
    if constexpr (VE) {
    static_assert(TK % 16 == 0, "k16 steps");
    if (t == 0) waitg<2 * NTT - 2>(); else if (t == 1) waitg<(2 * NTT - 4 > 0 ? 2 * NTT - 4 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 6 > 0 ? 2 * NTT - 6 : 0)>(); else waitg<0>();
    patch(sV, 1, t);
    bar_named(1 + half, 64);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      if (TK >= 32) {
#pragma unroll
        for (int kk = 0; kk < TK / 32; ++kk) {
          uint32_t r[4];
          ldsm4t(sVs + swz(kb + 32 * kk + 8 * (lane >> 3) + (lane & 7), 4 * h + mt), r[0], r[1], r[2], r[3]);
#pragma unroll
          for (int st = 0; st < 2; ++st) {
            const uint32_t x0 = prm(r[2 * st], 0u, 0x3120), x1 = prm(r[2 * st + 1], 0u, 0x3120);
            uint32_t* f = vf[(2 * kk + st) % (TK / 16)][mt];
            f[0] = e4lo(x0); f[1] = e4hi(x0); f[2] = e4lo(x1); f[3] = e4hi(x1);
          }
        }
      } else {   // one k16 step: ldmatrix.x2.trans of keys kb .. kb + 15
        uint32_t r[2];
        ldsm2t(sVs + swz(kb + (lane & 15), 4 * h + mt), r[0], r[1]);
        const uint32_t x0 = prm(r[0], 0u, 0x3120), x1 = prm(r[1], 0u, 0x3120);
        vf[0][mt][0] = e4lo(x0); vf[0][mt][1] = e4hi(x0); vf[0][mt][2] = e4lo(x1); vf[0][mt][3] = e4hi(x1);
      }
    }
    }   // VE
#ifdef DSL_QKT
    if (kb + TK > nk) {
#pragma unroll
      for (int m2 = 0; m2 < NM; ++m2) {
        const int kr = kb + 16 * m2 + gid;
        if (kr >= nk) sT[m2][0] = sT[m2][1] = NEG_INF;
        if (kr + 8 >= nk) sT[m2][2] = sT[m2][3] = NEG_INF;
      }
    }
    float xA = NEG_INF, xB = NEG_INF;
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) { xA = fmaxf(xA, fmaxf(sT[m2][0], sT[m2][2])); xB = fmaxf(xB, fmaxf(sT[m2][1], sT[m2][3])); }
#pragma unroll
    for (int o2 = 4; o2 <= 16; o2 <<= 1) { xA = fmaxf(xA, __shfl_xor_sync(DSF, xA, o2)); xB = fmaxf(xB, __shfl_xor_sync(DSF, xB, o2)); }
    const float nA = fmaxf(mA, xA * scl2), nB = fmaxf(mB, xB * scl2);   // running maxima of heads 2 tig, 2 tig + 1
    const float bA = (nA == NEG_INF) ? 0.f : nA - LOG2_448, bB = (nB == NEG_INF) ? 0.f : nB - LOG2_448;
    if (t > 0) {   // rescale: the O^T columns of this thread are exactly heads 2 tig, 2 tig + 1 (no shuffles)
      const float aA = (nA == NEG_INF) ? 1.f : ex2(mA - nA), aB = (nB == NEG_INF) ? 1.f : ex2(mB - nB);
      lA *= aA; lB *= aB;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][0] *= aA; o[mt][1] *= aB; o[mt][2] *= aA; o[mt][3] *= aB; }
    }
    mA = nA; mB = nB;
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      sT[m2][0] = ex2(fmaf(sT[m2][0], scl2, -bA)); sT[m2][1] = ex2(fmaf(sT[m2][1], scl2, -bB));
      sT[m2][2] = ex2(fmaf(sT[m2][2], scl2, -bA)); sT[m2][3] = ex2(fmaf(sT[m2][3], scl2, -bB));
    }
    uint32_t pb[NTN];   // P (f16) of keys 8 j..: (head gid; keys 2 tig, 2 tig + 1) = the B fragments of PV, via movmatrix
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      const uint32_t x0 = h2f(sT[m2][0], sT[m2][1]), x1 = h2f(sT[m2][2], sT[m2][3]);   // (key, heads 2 tig..) rows
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[2 * m2]) : "r"(x0));
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[2 * m2 + 1]) : "r"(x1));
    }
#else
    if (kb + TK > nk) {
#pragma unroll
      for (int nt = 0; nt < NTN; ++nt) {
        const int kr = kb + 8 * nt + 2 * tig;
        if (kr >= nk) sc_[nt][0] = NEG_INF;
        if (kr + 1 >= nk) sc_[nt][1] = NEG_INF;
      }
    }
    float mt_[NTN];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) mt_[nt] = fmaxf(sc_[nt][0], sc_[nt][1]);
#pragma unroll
    for (int w2 = NTN / 2; w2 >= 1; w2 >>= 1)
#pragma unroll
      for (int nt = 0; nt < w2; ++nt) mt_[nt] = fmaxf(mt_[nt], mt_[nt + w2]);
    float mx = mt_[0];
    mx = fmaxf(mx, __shfl_xor_sync(DSF, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(DSF, mx, 2));
    const float mn = fmaxf(m, mx * scl2);              // running max of row gid (log2), -inf without keys
    const float bo = (mn == NEG_INF) ? 0.f : mn - LOG2_448;
    if (t > 0) {   // rescale: alpha of rows 2tig, 2tig+1 (the O^T columns of this thread)
      const float al = (mn == NEG_INF) ? 1.f : ex2(m - mn);
      lsum *= al;
      const float a0 = __shfl_sync(DSF, al, 8 * tig), a1 = __shfl_sync(DSF, al, 8 * tig + 4);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][0] *= a0; o[mt][1] *= a1; o[mt][2] *= a0; o[mt][3] *= a1; }
    }
    m = mn;
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) {
      sc_[nt][0] = ex2(fmaf(sc_[nt][0], scl2, -bo));
      sc_[nt][1] = ex2(fmaf(sc_[nt][1], scl2, -bo));
    }
    uint32_t pb[NTN];   // P (f16) of n-tile nt: keys 2 tig, 2 tig + 1 of row gid
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) pb[nt] = h2f(sc_[nt][0], sc_[nt][1]);
#endif
    if (t == 0) TSV(8, pb[0]);
    if (t == 0) TW(2);
    if constexpr (VE) {
    if (t == 0) TS(9);
    if (t == 0) TW(3);
#pragma unroll
    for (int st = 0; st < TK / 16; ++st)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        hmma(o[mt], vf[st][mt][0], vf[st][mt][1], vf[st][mt][2], vf[st][mt][3], pb[2 * st], pb[2 * st + 1]);
    } else {
    static_assert(TK >= 32, "the late-V path needs 32-key tiles");
    if (t == 0) waitg<2 * NTT - 2>(); else if (t == 1) waitg<(2 * NTT - 4 > 0 ? 2 * NTT - 4 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 6 > 0 ? 2 * NTT - 6 : 0)>(); else waitg<0>();
    patch(sV, 1, t);
    bar_named(1 + half, 64);
    if (t == 0) TS(9);
    if (t == 0) TW(3);
    // ldmatrix.trans of the FP8 rows as b16: r_j = bytes [k(2tig) d(2gid), k(2tig) d(2gid+1), k(2tig+1) d(2gid),
    // k(2tig+1) d(2gid+1)] of keys 8j..; prmt 0x3120 -> [d(2gid): k, k+1 | d(2gid+1): k, k+1]; A rows m = gid / gid + 8
    // are dims 2gid / 2gid + 1
#pragma unroll
    for (int kk = 0; kk < TK / 32; ++kk)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        uint32_t r[4];
        ldsm4t(sVs + swz(kb + 32 * kk + 8 * (lane >> 3) + (lane & 7), 4 * h + mt), r[0], r[1], r[2], r[3]);
#pragma unroll
        for (int st = 0; st < 2; ++st) {   // k16 step: keys 16 st .. of the 32
          const uint32_t x0 = prm(r[2 * st], 0u, 0x3120), x1 = prm(r[2 * st + 1], 0u, 0x3120);
          hmma(o[mt], e4lo(x0), e4hi(x0), e4lo(x1), e4hi(x1), pb[4 * kk + 2 * st], pb[4 * kk + 2 * st + 1]);
        }
      }
    }   // !VE
#ifdef DSL_QKT
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) { lA += sT[m2][0] + sT[m2][2]; lB += sT[m2][1] + sT[m2][3]; }
#else
    float lt_[NTN];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) lt_[nt] = sc_[nt][0] + sc_[nt][1];
#pragma unroll
    for (int w2 = NTN / 2; w2 >= 1; w2 >>= 1)
#pragma unroll
      for (int nt = 0; nt < w2; ++nt) lt_[nt] += lt_[nt + w2];
    lsum += lt_[0];
#endif
  }
#ifdef DSL_QKT
#pragma unroll
  for (int o2 = 4; o2 <= 16; o2 <<= 1) { lA += __shfl_xor_sync(DSF, lA, o2); lB += __shfl_xor_sync(DSF, lB, o2); }
  (void)m; (void)lsum;
#else
  float ls = lsum;
  ls += __shfl_xor_sync(DSF, ls, 1);
  ls += __shfl_xor_sync(DSF, ls, 2);
#endif

  // ---- partial of this warp: o[mt][cc] = (head 2 tig + (cc & 1), dim 16 mt + 2 gid + (cc >> 1)), scaled to the
  // fixed reference 2^(m - log2 448) so partials just add up
  TSV(10, __float_as_uint(o[3][3]));
  TW(4);
#ifdef DSL_QKT
  const float m0 = mA, m1 = mB, l0 = lA, l1 = lB;   // heads 2 tig, 2 tig + 1: already this thread's
#else
  const float m0 = __shfl_sync(DSF, m, 8 * tig), m1 = __shfl_sync(DSF, m, 8 * tig + 4);
  const float l0 = __shfl_sync(DSF, ls, 8 * tig), l1 = __shfl_sync(DSF, ls, 8 * tig + 4);
#endif
  const float f0 = (m0 == NEG_INF) ? 0.f : ex2(fminf(fmaxf(m0 - LOG2_448, -100.f), 100.f));
  const float f1 = (m1 == NEG_INF) ? 0.f : ex2(fminf(fmaxf(m1 - LOG2_448, -100.f), 100.f));
  if (CLU) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    TS(11);
    TW(5);
#ifdef DSL_PM
    // the key parts of head h add up inside the CTA (fixed reference), part 0 pushes one record per row: values in the
    // order [gid][mt][2] (dim 16 mt + 2 gid + e at (gid * 4 + mt) * 2 + e), two 16-byte pushes per row and lane
    float pv[2][4][2], pl[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float f = j ? f1 : f0;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { pv[j][mt][0] = o[mt][j] * f; pv[j][mt][1] = o[mt][2 + j] * f; }
      pl[j] = (j ? l1 : l0) * f;
    }
    // part q of head hh: s_part, or (PAL) part q's K tile (head 0) / V tile (head 1) once both warps of the part are done
    auto part_slot = [&](int hh, int q) -> float* {
      if constexpr (PAL) return reinterpret_cast<float*>((hh ? sV : sK) + q * NH * 128) + lane * 20;
      else return s_part + ((hh * (PARTS - 1) + q - 1) * 32 + lane) * 20;
    };
    static_assert(!PAL || NH * 128 >= 32 * 20 * 4, "part partial fits its tile");
    if (half > 0) {
      if constexpr (PAL) bar_named(1 + half, 64);
      float* hs = part_slot(h, half);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        *reinterpret_cast<float4*>(hs + j * 8) = make_float4(pv[j][0][0], pv[j][0][1], pv[j][1][0], pv[j][1][1]);
        *reinterpret_cast<float4*>(hs + j * 8 + 4) = make_float4(pv[j][2][0], pv[j][2][1], pv[j][3][0], pv[j][3][1]);
      }
      hs[16] = pl[0]; hs[17] = pl[1];
    }
    bar_named(1 + PARTS + h, 32 * PARTS);
    TW(6);
    if (half > 0 && warp >= nrows) return;   // part warps that own no output row are done
    if (half == 0) {
#pragma unroll
    for (int q = 1; q < PARTS; ++q) {
      const float* hs = part_slot(h, q);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float4 u0 = *reinterpret_cast<const float4*>(hs + j * 8), u1 = *reinterpret_cast<const float4*>(hs + j * 8 + 4);
        pv[j][0][0] += u0.x; pv[j][0][1] += u0.y; pv[j][1][0] += u0.z; pv[j][1][1] += u0.w;
        pv[j][2][0] += u1.x; pv[j][2][1] += u1.y; pv[j][3][0] += u1.z; pv[j][3][1] += u1.w;
      }
      pl[0] += hs[16]; pl[1] += hs[17];
    }
    TW(8);
    const int sw = c;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row16 = 8 * h + 2 * tig + j;
      const int owner = row16 / RPO, rl = row16 - owner * RPO;
      const uint32_t rbar = mapa(su32(s_bar), owner);
      const uint32_t rrec = mapa(su32(s_recv + (rl * NS + sw) * REC), owner) + gid * 32;
      if (j == 0) TW(9);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec), "f"(pv[j][0][0]), "f"(pv[j][0][1]), "f"(pv[j][1][0]), "f"(pv[j][1][1]), "r"(rbar) : "memory");
      if (j == 0) TW(10);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec + 16), "f"(pv[j][2][0]), "f"(pv[j][2][1]), "f"(pv[j][3][0]), "f"(pv[j][3][1]), "r"(rbar) : "memory");
      if (gid == 0) push1(mapa(su32(s_recvL + rl * NS + sw), owner), pl[j], rbar);
    }
    }   // half == 0
#else
    const int sw = PARTS * c + half;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row16 = 8 * h + 2 * tig + j;
      const int owner = row16 / RPO, rl = row16 - owner * RPO;
      const float f = j ? f1 : f0;
      const uint32_t rbar = mapa(su32(s_bar), owner);
      const uint32_t rrec = mapa(su32(s_recv + (rl * NS + sw) * REC), owner);
#ifdef DSL_STB
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) st2c(rrec + (16 * mt + 2 * gid) * 4, o[mt][j] * f, o[mt][2 + j] * f);
      if (gid == 0) st1c(mapa(su32(s_recvL + rl * NS + sw), owner), (j ? l1 : l0) * f);
      (void)rbar;
#else
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) push2(rrec + (16 * mt + 2 * gid) * 4, o[mt][j] * f, o[mt][2 + j] * f, rbar);
      if (gid == 0) push1(mapa(su32(s_recvL + rl * NS + sw), owner), (j ? l1 : l0) * f, rbar);
#endif
    }
#endif
    TS(12);
    TW(7);
#ifdef DSL_STB
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp >= RPO) return;
#else
    // ---- owner: rows c * RPO + warp
    if (warp >= nrows) return;
#ifdef DSL_FIN2
    const float sg0 = __fdividef(1.f, 1.f + __expf(-blo(gate))), sg1 = __fdividef(1.f, 1.f + __expf(-bhi(gate)));
#endif

#ifdef DSL_PIN_FIN
    if (lane == 0) pin_schedule();   // keeps the FIN2 sigmoids above (ptxas sinks them below the wait loop otherwise)
#endif
    asm volatile("{\n .reg .pred q;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W_%=;\n}"
                 :: "r"(su32(s_bar)) : "memory");
#endif
    TS(13);
#ifdef DSL_PM
    const float* rp = s_recv + warp * NS * REC + ((lane & 7) * 4 + (lane >> 3)) * 2;
#else
    const float* rp = s_recv + warp * NS * REC + 2 * lane;
#endif
    float axs[4] = {0.f, 0.f, 0.f, 0.f}, ays[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int u = 0; u < NS; ++u) {
      const float2 t2 = *reinterpret_cast<const float2*>(rp + u * REC);
      axs[u & 3] += t2.x; ays[u & 3] += t2.y;
    }
    float ax = (axs[0] + axs[1]) + (axs[2] + axs[3]), ay = (ays[0] + ays[1]) + (ays[2] + ays[3]);
#if defined(DSL_FIN2)
    float L;
    {   // every lane sums all the records' L (broadcast reads, no shuffles)
      float ls4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int u = 0; u < NS; ++u) ls4[u & 3] += s_recvL[warp * NS + u];
      L = (ls4[0] + ls4[1]) + (ls4[2] + ls4[3]);
    }
#else
    float L = (lane < NS) ? s_recvL[warp * NS + lane] : 0.f;
    if (NS > 32) L += s_recvL[warp * NS + 32 + lane];
#pragma unroll
    for (int o2 = 16; o2 >= 1; o2 >>= 1) L += __shfl_xor_sync(DSF, L, o2);
#endif
#ifdef DSL_FIN2
    const float inv = (L > 0.f) ? __fdividef(vscale, L) : 0.f;
#else
    const float inv = (L > 0.f) ? vscale / L : 0.f;
#endif
    ax *= inv; ay *= inv;   // normalize first: the fixed-reference sums can be ~2^60, their squares would overflow
    float ss = ax * ax + ay * ay;
#pragma unroll
    for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(DSF, ss, o2);
    const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
#if defined(DSL_FIN2)
    const float y0 = ax * rstd * sg0, y1 = ay * rstd * sg1;
#else
    const float y0 = __fdividef(ax * rstd, 1.f + __expf(-blo(gate)));
    const float y1 = __fdividef(ay * rstd, 1.f + __expf(-bhi(gate)));
#endif
    __nv_bfloat162 o2v = __floats2bfloat162_rn(y0, y1);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + c * RPO + warp) * 64 + 2 * lane) = o2v;
    TS(14);
  } else {
    // ---- global merge: the key parts of each head add up in smem, part 0 adds the CTA's scaled partial into the
    // request's accumulator (fixed reference: plain sums) and CTA 0 of the request (a spinning finalizer; the grid is
    // within the SM count, so every CTA is resident) waits for the counter, finalizes and clears the accumulator
    float* acc = p.acc + (long long)v * 16 * 64;
    float* accL = p.acc + (long long)p.nvq * 16 * 64 + v * 16;
    float pv[2][4][2], pl[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float f = j ? f1 : f0;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { pv[j][mt][0] = o[mt][j] * f; pv[j][mt][1] = o[mt][2 + j] * f; }
      pl[j] = (j ? l1 : l0) * f;
    }
    if (PARTS > 1) {
      if (half > 0) {
        float* hs = s_part + ((h * (PARTS - 1) + half - 1) * 32 + lane) * 20;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          *reinterpret_cast<float4*>(hs + j * 8) = make_float4(pv[j][0][0], pv[j][0][1], pv[j][1][0], pv[j][1][1]);
          *reinterpret_cast<float4*>(hs + j * 8 + 4) = make_float4(pv[j][2][0], pv[j][2][1], pv[j][3][0], pv[j][3][1]);
        }
        hs[16] = pl[0]; hs[17] = pl[1];
      }
      bar_named(1 + PARTS + h, 32 * PARTS);
      if (half == 0) {
#pragma unroll
        for (int q = 1; q < PARTS; ++q) {
          const float* hs = s_part + ((h * (PARTS - 1) + q - 1) * 32 + lane) * 20;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float4 u0 = *reinterpret_cast<const float4*>(hs + j * 8), u1 = *reinterpret_cast<const float4*>(hs + j * 8 + 4);
            pv[j][0][0] += u0.x; pv[j][0][1] += u0.y; pv[j][1][0] += u0.z; pv[j][1][1] += u0.w;
            pv[j][2][0] += u1.x; pv[j][2][1] += u1.y; pv[j][3][0] += u1.z; pv[j][3][1] += u1.w;
          }
          pl[0] += hs[16]; pl[1] += hs[17];
        }
      }
    }
    if (half == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int row16 = 8 * h + 2 * tig + j;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(acc + row16 * 64 + 16 * mt + 2 * gid),
                       "f"(pv[j][mt][0]), "f"(pv[j][mt][1]) : "memory");
        if (gid == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(accL + row16), "f"(pl[j]) : "memory");
      }
    }
    TS(11);
    __syncthreads();
    if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.counters + v) : "memory");
    TS(12);
    if (c != 0) return;
    if (tid == 0) {
      int cnt;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(cnt) : "l"(p.counters + v) : "memory");
      } while (cnt < G);
      __stcg(p.counters + v, 0);   // every arrival is in: reset for the next call
    }
    __syncthreads();
    TS(13);
    const __nv_bfloat16* sg = reinterpret_cast<const __nv_bfloat16*>(s_recv);
    for (int row16 = warp; row16 < 16; row16 += NW) {   // one row per warp, all loads of the row at once
      const float2 a2 = __ldcg(reinterpret_cast<const float2*>(acc + row16 * 64 + 2 * lane));
      const float L = __ldcg(accL + row16);
      __stcg(reinterpret_cast<float2*>(acc + row16 * 64 + 2 * lane), make_float2(0.f, 0.f));
      if (lane == 0) __stcg(accL + row16, 0.f);
      const float inv = (L > 0.f) ? vscale / L : 0.f;
      const float ax = a2.x * inv, ay = a2.y * inv;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(DSF, ss, o2);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
      const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(sg + row16 * 64 + 2 * lane);
      const float y0 = __fdividef(ax * rstd, 1.f + __expf(-__low2float(g2)));
      const float y1 = __fdividef(ay * rstd, 1.f + __expf(-__high2float(g2)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + row16) * 64 + 2 * lane) =
          __floats2bfloat162_rn(y0, y1);
    }
    TS(14);
  }
}
#if !defined(DSL_QKT) && !defined(DSL_NOQKT67)
#define DSL_QKT
namespace q {   // kern with the transposed QK (7- / 6-CTA plans)
template <int LQ, int G, bool ROPE, bool CLU, int NW>
__global__ void __launch_bounds__(NW * 32, 1) kern(const Params p) {
#ifdef DSL_VEARLY
  constexpr bool VE = true;
#else
  constexpr bool VE = false;
#endif
  constexpr int NTH = NW * 32;
  constexpr int PARTS = NW / 2;     // key parts per CTA: warp (h, part) owns KV head h's rows over one part
  constexpr int NK = ((2048 + G - 1) / G + 127) / 128 * 128;   // most keys per CTA (window 2048), padded to 128 (G = 3: 768)
  constexpr int NH = NK / PARTS;    // keys of one part (computed by its two warps, gathered by them too)
  constexpr int TK = NH < 64 ? NH : (NH % 64 == 0 ? 64 : 32);   // keys per tile (G = 6: 96-key parts in 32-key tiles)
  constexpr int NTT = NH / TK;      // tiles per part
  constexpr int NTN = TK / 8;       // n-tiles per tile
  constexpr int HK = TK / 2;        // keys of a tile gathered by one warp
  constexpr int RPO = CLU ? (16 + G - 1) / G : 16;   // rows finalized per CTA (G = 3: 6, 6, 4; global merge: all 16)
#ifdef DSL_PM
  constexpr int NS = G;             // cluster partials per row (the key parts are added inside the CTA first)
#else
  constexpr int NS = PARTS * G;     // cluster partials per row
#endif
  constexpr int REC = 68;           // floats per partial record
  // G = 6 / 7 (2 CTAs/SM plans): the part partials go into the part's own finished K/V tiles (-15 KB: 101 KB fits twice)
  constexpr bool PAL = CLU && (G == 6 || G == 7);
  static_assert(NH % TK == 0, "tiles");
  static_assert(!CLU || RPO <= NW, "cluster path: one owner warp per finalized row");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sK = smem;
  uint8_t* sV = smem + NK * 128;
  uint8_t* s_new = sV + NK * 128;                                  // [LQ][K 128 B | V 128 B]
  float* s_recv = reinterpret_cast<float*>(s_new + LQ * 256);      // CLU: [RPO][NS][REC]; global: gates [16][64] bf16
  float* s_recvL = s_recv + (CLU ? RPO * NS * REC : 512);          // CLU: [RPO][NS]
  uint64_t* s_bar = reinterpret_cast<uint64_t*>(s_recvL + (CLU ? ((RPO * NS + 3) & ~3) : 4));   // keep 16-B alignment below
  float2* s_rope = reinterpret_cast<float2*>(s_bar + 2);           // [LQ][32] (cos, sin) of positions s + j
  int* s_flag = reinterpret_cast<int*>(s_rope + LQ * 32);
  float* s_part = reinterpret_cast<float*>(s_flag + 4);              // [2 heads][PARTS - 1][32 lanes][20] part partials
  TS(0);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int h = warp & 1, half = warp >> 1;   // half = key part
  const int v = blockIdx.x / G;
  int c = blockIdx.x - v * G;
  if (CLU) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
  const int vr = v / LQ, jt = v - vr * LQ;
  const int b = vr / p.NP, hp = vr - b * p.NP;
  // rows this CTA finalizes (the last cluster rank may own fewer; G = 7: rank 6 owns none). The clamp only where it can
  // bite: the other plans' kernels stay byte-identical to v3.6's (v1s / d16s SASS)
  const int nrows = CLU ? (G == 7 ? max(0, min(RPO, 16 - c * RPO)) : min(RPO, 16 - c * RPO)) : 16;
  if (CLU) {
    if (tid == 0) {   // the receive barrier: one local arrival with the expected bytes, completed by the pushes
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(s_bar)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // relaxed arrive: fence.mbarrier_init already orders the init (a .release arrive costs a GPU-scope MEMBAR)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // waited for before the first push
  }

  // ---- loads that need nothing but the parameters (volatile: they stay in front of the gathers)
  const int s = ldv_s32(p.seq_lens + b);
#ifndef DSL_PTPF_TID
#define DSL_PTPF_TID 0
#endif
  // (att-1's idea, att-6's measurement) the request's WHOLE page-table row into L2, split over the request's CTAs: the
  // addresses come from the shape only (the same work whatever seq is); the window's entries, loaded once seq is
  // known, then hit L2 or merge with the in-flight fill. Issued after the issuing thread's own independent loads
  // (DSL_PTPF_LATE). Keep the (runtime) branch even when the prefetch is off: it is the basic-block boundary that pins
  // the early loads in front of the gathers (ptxas moves ld.global.nc past cp.async otherwise, asm volatile or not; the
  // DSL_PROF stamps hide this because their own branches pin the loads - check the plain build's SASS).
  auto ptpf_issue = [&]() {
    if (p.ptpf && tid == DSL_PTPF_TID) {
#ifdef DSL_PTPF_HOSTPER
      // 32-bit math only (the table is <= 1 MB when ptpf is set) and the slice size from the host: no 64-bit division
      // in the issuing warp's prologue
      const int ci = (hp * LQ + jt) * G + c;
      const int tb = (p.nvq / (p.NP * LQ)) * p.max_pages * 4 & ~15;
      const int r0 = (b * p.max_pages * 4) & ~15;
      const int r1 = min(tb, ((b + 1) * p.max_pages * 4 + 15) & ~15);
      const int c0 = r0 + ci * p.ptper, c1 = min(r1, c0 + p.ptper);
      if (c1 > c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(p.page_table) + c0), "r"(c1 - c0) : "memory");
#else
      const int nch = p.NP * LQ * G, ci = (hp * LQ + jt) * G + c;
      const long long tb = (long long)(p.nvq / (p.NP * LQ)) * p.max_pages * 4;      // table bytes
      const long long r0 = ((long long)b * p.max_pages * 4) & ~15ll;
      const long long r1 = min(tb & ~15ll, ((long long)(b + 1) * p.max_pages * 4 + 15) & ~15ll);
      const long long per = (((r1 - r0) / nch) + 15) & ~15ll;
      const long long c0 = r0 + ci * per, c1 = min(r1, c0 + per);
      if (c1 > c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(p.page_table) + c0), "r"((int)(c1 - c0)) : "memory");
#endif
    }
  };
#if !defined(DSL_PTPF_LATE) && !defined(DSL_PTPF_NONE)
  ptpf_issue();
#endif
#ifdef DSL_TLB
  // warm the address translation of both cache tensors (one line per 2 MB, extent from the shape) while seq_len and
  // the page entries are in flight
  for (int i = c * NTH + tid; i < p.kv_mb2; i += G * NTH) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.k_cache + ((long long)i << 21)));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.v_cache + ((long long)i << 21)));
  }
#endif
  const int* pt_b = p.page_table + (long long)b * p.max_pages;
  const __nv_bfloat16* xblk = p.qkv + (long long)b * LQ * p.row_elems;
  const __nv_bfloat16* xrow = xblk + (long long)jt * p.row_elems;
  uint2 qr[4];
  {
    const __nv_bfloat16* qs = xrow + (16 * hp + 8 * h + gid) * 64 + 4 * tig;
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = ldv_v2(qs + 16 * i);
  }
  const float invf = ROPE ? ldv_f32(p.inv_freq + lane) : 0.f;
  const float kscale = ldv_f32(p.k_scale), vscale = ldv_f32(p.v_scale);
  // new K/V rows of the block tokens (thread = token nj, row nr: K head 0/1, V head 0/1, 16-dim part np)
  const int nj = (LQ == 1) ? 0 : (tid >> 4), nr = (tid >> 2) & 3, np = tid & 3;
  const bool nact = (LQ == 1) ? (tid < 16) : (tid < 128 && nj <= jt);
  uint4 nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = nx0;
  long long crow = 0;   // the token's cache row (loaded now: after the gathers it would queue behind them)
  if (nact) asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(crow) : "l"(p.cache_loc + (long long)b * LQ + jt));
  if (nact) {
    const uint4* src = reinterpret_cast<const uint4*>(xblk + (long long)nj * p.row_elems +
                                                      (p.hq + (nr >> 1) * p.hkv + 2 * hp + (nr & 1)) * 64 + np * 16);
    nx0 = ldv_v4(src);
    nx1 = ldv_v4(src + 1);
  }
  const __nv_bfloat16* gbase = xrow + (p.hq + 2 * p.hkv) * 64 + (16 * hp) * 64;
  uint32_t gate = 0u;
  uint4 gate4 = make_uint4(0u, 0u, 0u, 0u);
  if (CLU) { if (warp < nrows) gate = ldv_u32(gbase + (c * RPO + warp) * 64 + 2 * lane); }
  else if (tid < 128) gate4 = ldv_v4(gbase + (tid >> 3) * 64 + (tid & 7) * 8);   // all 16 rows (any CTA may finalize)
#if defined(DSL_PTPF_LATE) && !defined(DSL_PTPF_NONE)
  ptpf_issue();
#endif
#if defined(DSL_PIN_CALL)
  pin_schedule();
#elif defined(DSL_PIN_CALL1)
  if (tid == 0) pin_schedule();   // the call's position pins the schedule for every thread; only one thread pays it
#elif defined(DSL_PIN_CTA)
  // explicit pin: ptxas never moves memory operations across a barrier, so the early loads above stay in front of the
  // K/V gathers below (they are issued, not waited for)
  bar_named(14, NTH);
#elif defined(DSL_PIN_WARP)
  bar_named(14 - (warp & 1), 32);   // per-warp barrier (count 32): a scheduling fence without cross-warp waiting
#endif

  // ---- this CTA's key range [kbeg, kend) of the token's window; positions >= s are the block's new rows
  TSV(1, s);
  const int pos = s + jt;
  const int lo = max(0, pos + 1 - p.window);
  const int K = pos + 1 - lo;
  const int kbeg = lo + (c * K) / G, kend = lo + ((c + 1) * K) / G;
  const int nk = kend - kbeg;
  const int kold = max(0, min(kend, s) - kbeg);
  // gathering: warp (h, part) loads keys NH part + TK t + HK h + [0, HK) of every tile t
  int pe[NTT];
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
    const int r = NH * half + TK * t + HK * h + lane;
    pe[t] = (lane < HK && r < kold) ? ldv_s32(pt_b + kbeg + r) : 0;
  }
  // decode with the page entries coming from DRAM (no page-table prefetch): the queries' RoPE + RMS-norm + FP8
  // rounding needs only the early loads and pos, so it runs while the entries are in flight instead of after the
  // gathers' issue (at 2 CTAs/SM the late prep put the slowest CTAs' first tile at q-done + 0.2us - att-6's timeline)
  float rc = 1.f, rsn = 0.f;
  uint32_t qh[8];
  auto qprep = [&]() {
    float x[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[4 * i] = blo(qr[i].x); x[4 * i + 1] = bhi(qr[i].x); x[4 * i + 2] = blo(qr[i].y); x[4 * i + 3] = bhi(qr[i].y);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(DSF, ss, 1);
    ss += __shfl_xor_sync(DSF, ss, 2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rs;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) {   // pair (4 tig + 16 i + 2 j, +1): frequency 2 tig + 8 i + j
        const float cn = __shfl_sync(DSF, rc, 2 * tig + 8 * i + j), sn = __shfl_sync(DSF, rsn, 2 * tig + 8 * i + j);
        if (ROPE) {
          const float ev = x[4 * i + 2 * j], od = x[4 * i + 2 * j + 1];
          x[4 * i + 2 * j] = ev * cn - od * sn;
          x[4 * i + 2 * j + 1] = ev * sn + od * cn;
        }
      }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t q8 = e4x2(x[4 * i], x[4 * i + 1]) | (e4x2(x[4 * i + 2], x[4 * i + 3]) << 16);
      qh[2 * i] = e4lo(q8);       // FP8-rounded query in f16 (exact): dims 16i + 4tig, +1
      qh[2 * i + 1] = e4hi(q8);   //                                   dims 16i + 4tig + 2, +3
    }
  };
#ifdef DSL_EARLYQ   // measured neutral at the full 2048-key window (B=4..30 within +-1%): off
  const bool early_q = (LQ == 1) && !p.ptpf;
#else
  const bool early_q = false;
#endif
  if (early_q) {
    if (ROPE) rope_sincos((float)pos * invf, rsn, rc);
    qprep();
  }
  TSV(2, pe[0]);
#ifdef DSL_PROF
  { int x_ = pe[0]; for (int t_ = 1; t_ < NTT; ++t_) x_ ^= pe[t_]; if ((lane & 31) == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) : "r"(x_) : "memory"); g_dbg[512 * 16 + blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + 13] = t_; } }
#endif
  if (CLU && tid == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(s_bar)), "r"(nrows * NS * 65 * 4) : "memory");
  if (!CLU && tid < 128) *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(s_recv) + tid * 16) = gate4;   // gates [16][64]

  // ---- per tile: K rows (one group), then V rows (one group); lane: rows (lane >> 3) + 4e, 16-byte chunk lane & 7
  const long long rb = (long long)p.hkv * 64;
  const int hb = hp * 128;
  const uint32_t sKs = su32(sK), sVs = su32(sV);
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
#ifdef DSL_FASTISSUE
    // (att-4's / att-1's finding) warp-uniform fast path when every row of this warp's slice is a cached key: 32-bit
    // offsets and plain cp.async without the zero-fill operand; the general form below stays for partial slices
    if (p.off32 && NH * half + TK * t + HK * h + HK <= kold) {
      uint32_t go[HK / 4];
#pragma unroll
      for (int e = 0; e < HK / 4; ++e) {
        const int rr = (lane >> 3) + 4 * e;
        go[e] = (uint32_t)__shfl_sync(DSF, pe[t], rr) * (uint32_t)rb + (uint32_t)(hb + 16 * (lane & 7));
        cp16f(sKs + swz(NH * half + TK * t + HK * h + rr, lane & 7), p.k_cache + go[e]);
      }
      commit();
#pragma unroll
      for (int e = 0; e < HK / 4; ++e)
        cp16f(sVs + swz(NH * half + TK * t + HK * h + (lane >> 3) + 4 * e, lane & 7), p.v_cache + go[e]);
      commit();
      continue;
    }
#endif
    long long goff[HK / 4];
#pragma unroll
    for (int e = 0; e < HK / 4; ++e) {
      const int rr = (lane >> 3) + 4 * e;
      const int row = __shfl_sync(DSF, pe[t], rr);
      goff[e] = (long long)row * rb + hb + 16 * (lane & 7);
      const int r = NH * half + TK * t + HK * h + rr;
      cp16(sKs + swz(r, lane & 7), p.k_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
#pragma unroll
    for (int e = 0; e < HK / 4; ++e) {
      const int r = NH * half + TK * t + HK * h + (lane >> 3) + 4 * e;
      cp16(sVs + swz(r, lane & 7), p.v_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
  }
  TS(3);
  TW(12);

  // ---- while the rows are in flight: the RoPE table (lane = frequency), the queries, the block's new rows
#ifdef DSL_VTAB
  // verify blocks: one sincos per thread fills the block's whole (position, frequency) table first; the query's (cos, sin)
  // and the new rows' come from it (the new-row CTA no longer runs a second sincos chain after the query's)
  constexpr bool VTAB = (LQ > 1) && (NTH >= 32 * LQ);
  if (VTAB && ROPE) {
    if (NTH == 32 * LQ || tid < 32 * LQ) {   // the first 32 LQ threads (at 8 warps all: folded, v3.6's code)
      float sn, cn;
      rope_sincos((float)(s + (tid >> 5)) * invf, sn, cn);   // position s + tid / 32, frequency tid & 31 = lane
      s_rope[tid] = make_float2(cn, sn);
    }
    __syncthreads();
    const float2 cs = s_rope[jt * 32 + lane];
    rc = cs.x; rsn = cs.y;
  } else if (ROPE && !early_q) {
    rope_sincos((float)pos * invf, rsn, rc);
  }
#else
  constexpr bool VTAB = false;
  if (ROPE && !early_q) rope_sincos((float)pos * invf, rsn, rc);
#endif
  if (!early_q) qprep();
  const bool newrows = kend > s;   // this CTA's range holds new rows (CTA-uniform)
  // decode: the new token sits at the query's position, so its K row takes (cos, sin) from this warp's table by shuffle
  float ncs[8], nsn[8];
  if (LQ == 1 && ROPE && newrows && warp == 0) {
#pragma unroll
    for (int e = 0; e < 8; ++e) { ncs[e] = __shfl_sync(DSF, rc, (lane & 3) * 8 + e); nsn[e] = __shfl_sync(DSF, rsn, (lane & 3) * 8 + e); }
  }
  if (LQ > 1 && ROPE && newrows && !VTAB) {
#pragma unroll
    for (int e = tid; e < 32 * LQ; e += NTH) {
      float sn, cn;
      rope_sincos((float)(s + (e >> 5)) * invf, sn, cn);   // frequency e & 31 = lane
      s_rope[e] = make_float2(cn, sn);
    }
    __syncthreads();
  }
  if (newrows && nact) {   // build them (the CTA holding pos also stores them in the cache)
    float x[16];
    const uint32_t w[8] = {nx0.x, nx0.y, nx0.z, nx0.w, nx1.x, nx1.y, nx1.z, nx1.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) { x[2 * e] = blo(w[e]); x[2 * e + 1] = bhi(w[e]); }
    const bool isv = nr >= 2;
    float ss = 0.f;   // every thread of the half-warp takes part in the shuffles (V rows ignore the result)
#pragma unroll
    for (int e = 0; e < 16; ++e) ss = fmaf(x[e], x[e], ss);
    const uint32_t hmask = 0xffffu << (16 * ((lane >> 4) & 1));
    ss += __shfl_xor_sync(hmask, ss, 1);
    ss += __shfl_xor_sync(hmask, ss, 2);
    const float scl = isv ? 1.f / vscale : rsqrtf(ss * (1.f / 64.f) + p.eps) / kscale;
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= scl;
    if (ROPE && !isv) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float2 cs = (LQ == 1) ? make_float2(ncs[e], nsn[e]) : s_rope[nj * 32 + np * 8 + e];
        const float ev = x[2 * e], od = x[2 * e + 1];
        x[2 * e] = ev * cs.x - od * cs.y;
        x[2 * e + 1] = ev * cs.y + od * cs.x;
      }
    }
    uint4 q8;
    q8.x = e4x2(x[0], x[1]) | (e4x2(x[2], x[3]) << 16);
    q8.y = e4x2(x[4], x[5]) | (e4x2(x[6], x[7]) << 16);
    q8.z = e4x2(x[8], x[9]) | (e4x2(x[10], x[11]) << 16);
    q8.w = e4x2(x[12], x[13]) | (e4x2(x[14], x[15]) << 16);
    const int off = (nr & 1) * 64 + np * 16;
    *reinterpret_cast<uint4*>(s_new + nj * 256 + (isv ? 128 : 0) + off) = q8;
    if (nj == jt && kbeg <= pos && pos < kend) {
      *reinterpret_cast<uint4*>((isv ? p.v_cache : p.k_cache) + crow * rb + hb + off) = q8;
    }
  }
  TS(4);
  __syncthreads();   // s_new, gates
  TS(5);

  // new rows of tile t inside this warp's gather range: relative keys [max(kold, g0), min(nk, g0 + HK))
  auto patch = [&](uint8_t* tile, int which, int t) {
    const int g0 = NH * half + TK * t + HK * h;
    const int pr0 = max(kold, g0), pr1 = min(nk, g0 + HK);
    for (int q = lane; q < (pr1 - pr0) * 8; q += 32) {
      const int r = pr0 + (q >> 3), ch = q & 7;
      *reinterpret_cast<uint4*>(tile + swz(r, ch)) = *reinterpret_cast<const uint4*>(s_new + (kbeg + r - s) * 256 + which * 128 + 16 * ch);
    }
  };

  // ---- tiles: QK (f16, K converted per chunk), online softmax (row gid), PV (f16 P, V^T via ldmatrix.trans)
  const float scl2 = p.sc_log2 * kscale;
  float m = NEG_INF, lsum = 0.f;
#ifdef DSL_QKT
  float mA = NEG_INF, mB = NEG_INF, lA = 0.f, lB = 0.f;   // heads 2 tig, 2 tig + 1 (S^T layout: keys on rows)
#endif
  float o[4][4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
    const int kb = NH * half + TK * t;   // first key of the tile (relative)
    if (t == 0) waitg<2 * NTT - 1>(); else if (t == 1) waitg<(2 * NTT - 3 > 0 ? 2 * NTT - 3 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 5 > 0 ? 2 * NTT - 5 : 0)>(); else if (t == 3) waitg<(2 * NTT - 7 > 0 ? 2 * NTT - 7 : 0)>();
    else waitg<0>();
    if (t == 0) TS(6);
    if (t == 0) TW(0);
    patch(sK, 0, t);
    bar_named(1 + half, 64);
    if (t == 0) TW(1);
#ifdef DSL_QKT
    // S^T = K Q^T: A = 16 keys x 16 dims (all MMA rows used), B = Q^T (the query fragments as they are) -> half the
    // HMMAs of S = Q K^T with its 8 zero rows. sT[m2]: (key 16 m2 + gid | + 8, heads 2 tig / 2 tig + 1)
    constexpr int NM = TK / 16;
    float sT[NM][4];
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      sT[m2][0] = sT[m2][1] = sT[m2][2] = sT[m2][3] = 0.f;
      uint32_t ka[4], kc[4];
      ldsm4(sKs + swz(kb + 16 * m2 + (lane & 7), 4 * h + (lane >> 3)), ka[0], ka[1], ka[2], ka[3]);
      ldsm4(sKs + swz(kb + 16 * m2 + 8 + (lane & 7), 4 * h + (lane >> 3)), kc[0], kc[1], kc[2], kc[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        hmma(sT[m2], e4lo(ka[i]), e4lo(kc[i]), e4hi(ka[i]), e4hi(kc[i]), qh[2 * i], qh[2 * i + 1]);
    }
#else
    float sc_[NTN][4];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) {
      sc_[nt][0] = sc_[nt][1] = sc_[nt][2] = sc_[nt][3] = 0.f;
      uint32_t kr[4];
      ldsm4(sKs + swz(kb + 8 * nt + (lane & 7), 4 * h + (lane >> 3)), kr[0], kr[1], kr[2], kr[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i)   // chunk i = dims 16i..: k order permuted the same way as the query fragments
        hmma(sc_[nt], qh[2 * i], 0u, qh[2 * i + 1], 0u, e4lo(kr[i]), e4hi(kr[i]));
    }
#endif
    uint32_t vf[TK / 16][4][4];   // [k16 step][mt]: the A fragments of V^T (f16), early-V path only
    if constexpr (VE) {
    static_assert(TK % 16 == 0, "k16 steps");
    if (t == 0) waitg<2 * NTT - 2>(); else if (t == 1) waitg<(2 * NTT - 4 > 0 ? 2 * NTT - 4 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 6 > 0 ? 2 * NTT - 6 : 0)>(); else waitg<0>();
    patch(sV, 1, t);
    bar_named(1 + half, 64);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      if (TK >= 32) {
#pragma unroll
        for (int kk = 0; kk < TK / 32; ++kk) {
          uint32_t r[4];
          ldsm4t(sVs + swz(kb + 32 * kk + 8 * (lane >> 3) + (lane & 7), 4 * h + mt), r[0], r[1], r[2], r[3]);
#pragma unroll
          for (int st = 0; st < 2; ++st) {
            const uint32_t x0 = prm(r[2 * st], 0u, 0x3120), x1 = prm(r[2 * st + 1], 0u, 0x3120);
            uint32_t* f = vf[(2 * kk + st) % (TK / 16)][mt];
            f[0] = e4lo(x0); f[1] = e4hi(x0); f[2] = e4lo(x1); f[3] = e4hi(x1);
          }
        }
      } else {   // one k16 step: ldmatrix.x2.trans of keys kb .. kb + 15
        uint32_t r[2];
        ldsm2t(sVs + swz(kb + (lane & 15), 4 * h + mt), r[0], r[1]);
        const uint32_t x0 = prm(r[0], 0u, 0x3120), x1 = prm(r[1], 0u, 0x3120);
        vf[0][mt][0] = e4lo(x0); vf[0][mt][1] = e4hi(x0); vf[0][mt][2] = e4lo(x1); vf[0][mt][3] = e4hi(x1);
      }
    }
    }   // VE
#ifdef DSL_QKT
    if (kb + TK > nk) {
#pragma unroll
      for (int m2 = 0; m2 < NM; ++m2) {
        const int kr = kb + 16 * m2 + gid;
        if (kr >= nk) sT[m2][0] = sT[m2][1] = NEG_INF;
        if (kr + 8 >= nk) sT[m2][2] = sT[m2][3] = NEG_INF;
      }
    }
    float xA = NEG_INF, xB = NEG_INF;
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) { xA = fmaxf(xA, fmaxf(sT[m2][0], sT[m2][2])); xB = fmaxf(xB, fmaxf(sT[m2][1], sT[m2][3])); }
#pragma unroll
    for (int o2 = 4; o2 <= 16; o2 <<= 1) { xA = fmaxf(xA, __shfl_xor_sync(DSF, xA, o2)); xB = fmaxf(xB, __shfl_xor_sync(DSF, xB, o2)); }
    const float nA = fmaxf(mA, xA * scl2), nB = fmaxf(mB, xB * scl2);   // running maxima of heads 2 tig, 2 tig + 1
    const float bA = (nA == NEG_INF) ? 0.f : nA - LOG2_448, bB = (nB == NEG_INF) ? 0.f : nB - LOG2_448;
    if (t > 0) {   // rescale: the O^T columns of this thread are exactly heads 2 tig, 2 tig + 1 (no shuffles)
      const float aA = (nA == NEG_INF) ? 1.f : ex2(mA - nA), aB = (nB == NEG_INF) ? 1.f : ex2(mB - nB);
      lA *= aA; lB *= aB;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][0] *= aA; o[mt][1] *= aB; o[mt][2] *= aA; o[mt][3] *= aB; }
    }
    mA = nA; mB = nB;
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      sT[m2][0] = ex2(fmaf(sT[m2][0], scl2, -bA)); sT[m2][1] = ex2(fmaf(sT[m2][1], scl2, -bB));
      sT[m2][2] = ex2(fmaf(sT[m2][2], scl2, -bA)); sT[m2][3] = ex2(fmaf(sT[m2][3], scl2, -bB));
    }
    uint32_t pb[NTN];   // P (f16) of keys 8 j..: (head gid; keys 2 tig, 2 tig + 1) = the B fragments of PV, via movmatrix
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      const uint32_t x0 = h2f(sT[m2][0], sT[m2][1]), x1 = h2f(sT[m2][2], sT[m2][3]);   // (key, heads 2 tig..) rows
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[2 * m2]) : "r"(x0));
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[2 * m2 + 1]) : "r"(x1));
    }
#else
    if (kb + TK > nk) {
#pragma unroll
      for (int nt = 0; nt < NTN; ++nt) {
        const int kr = kb + 8 * nt + 2 * tig;
        if (kr >= nk) sc_[nt][0] = NEG_INF;
        if (kr + 1 >= nk) sc_[nt][1] = NEG_INF;
      }
    }
    float mt_[NTN];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) mt_[nt] = fmaxf(sc_[nt][0], sc_[nt][1]);
#pragma unroll
    for (int w2 = NTN / 2; w2 >= 1; w2 >>= 1)
#pragma unroll
      for (int nt = 0; nt < w2; ++nt) mt_[nt] = fmaxf(mt_[nt], mt_[nt + w2]);
    float mx = mt_[0];
    mx = fmaxf(mx, __shfl_xor_sync(DSF, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(DSF, mx, 2));
    const float mn = fmaxf(m, mx * scl2);              // running max of row gid (log2), -inf without keys
    const float bo = (mn == NEG_INF) ? 0.f : mn - LOG2_448;
    if (t > 0) {   // rescale: alpha of rows 2tig, 2tig+1 (the O^T columns of this thread)
      const float al = (mn == NEG_INF) ? 1.f : ex2(m - mn);
      lsum *= al;
      const float a0 = __shfl_sync(DSF, al, 8 * tig), a1 = __shfl_sync(DSF, al, 8 * tig + 4);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][0] *= a0; o[mt][1] *= a1; o[mt][2] *= a0; o[mt][3] *= a1; }
    }
    m = mn;
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) {
      sc_[nt][0] = ex2(fmaf(sc_[nt][0], scl2, -bo));
      sc_[nt][1] = ex2(fmaf(sc_[nt][1], scl2, -bo));
    }
    uint32_t pb[NTN];   // P (f16) of n-tile nt: keys 2 tig, 2 tig + 1 of row gid
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) pb[nt] = h2f(sc_[nt][0], sc_[nt][1]);
#endif
    if (t == 0) TSV(8, pb[0]);
    if (t == 0) TW(2);
    if constexpr (VE) {
    if (t == 0) TS(9);
    if (t == 0) TW(3);
#pragma unroll
    for (int st = 0; st < TK / 16; ++st)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        hmma(o[mt], vf[st][mt][0], vf[st][mt][1], vf[st][mt][2], vf[st][mt][3], pb[2 * st], pb[2 * st + 1]);
    } else {
    static_assert(TK >= 32, "the late-V path needs 32-key tiles");
    if (t == 0) waitg<2 * NTT - 2>(); else if (t == 1) waitg<(2 * NTT - 4 > 0 ? 2 * NTT - 4 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 6 > 0 ? 2 * NTT - 6 : 0)>(); else waitg<0>();
    patch(sV, 1, t);
    bar_named(1 + half, 64);
    if (t == 0) TS(9);
    if (t == 0) TW(3);
    // ldmatrix.trans of the FP8 rows as b16: r_j = bytes [k(2tig) d(2gid), k(2tig) d(2gid+1), k(2tig+1) d(2gid),
    // k(2tig+1) d(2gid+1)] of keys 8j..; prmt 0x3120 -> [d(2gid): k, k+1 | d(2gid+1): k, k+1]; A rows m = gid / gid + 8
    // are dims 2gid / 2gid + 1
#pragma unroll
    for (int kk = 0; kk < TK / 32; ++kk)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        uint32_t r[4];
        ldsm4t(sVs + swz(kb + 32 * kk + 8 * (lane >> 3) + (lane & 7), 4 * h + mt), r[0], r[1], r[2], r[3]);
#pragma unroll
        for (int st = 0; st < 2; ++st) {   // k16 step: keys 16 st .. of the 32
          const uint32_t x0 = prm(r[2 * st], 0u, 0x3120), x1 = prm(r[2 * st + 1], 0u, 0x3120);
          hmma(o[mt], e4lo(x0), e4hi(x0), e4lo(x1), e4hi(x1), pb[4 * kk + 2 * st], pb[4 * kk + 2 * st + 1]);
        }
      }
    }   // !VE
#ifdef DSL_QKT
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) { lA += sT[m2][0] + sT[m2][2]; lB += sT[m2][1] + sT[m2][3]; }
#else
    float lt_[NTN];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) lt_[nt] = sc_[nt][0] + sc_[nt][1];
#pragma unroll
    for (int w2 = NTN / 2; w2 >= 1; w2 >>= 1)
#pragma unroll
      for (int nt = 0; nt < w2; ++nt) lt_[nt] += lt_[nt + w2];
    lsum += lt_[0];
#endif
  }
#ifdef DSL_QKT
#pragma unroll
  for (int o2 = 4; o2 <= 16; o2 <<= 1) { lA += __shfl_xor_sync(DSF, lA, o2); lB += __shfl_xor_sync(DSF, lB, o2); }
  (void)m; (void)lsum;
#else
  float ls = lsum;
  ls += __shfl_xor_sync(DSF, ls, 1);
  ls += __shfl_xor_sync(DSF, ls, 2);
#endif

  // ---- partial of this warp: o[mt][cc] = (head 2 tig + (cc & 1), dim 16 mt + 2 gid + (cc >> 1)), scaled to the
  // fixed reference 2^(m - log2 448) so partials just add up
  TSV(10, __float_as_uint(o[3][3]));
  TW(4);
#ifdef DSL_QKT
  const float m0 = mA, m1 = mB, l0 = lA, l1 = lB;   // heads 2 tig, 2 tig + 1: already this thread's
#else
  const float m0 = __shfl_sync(DSF, m, 8 * tig), m1 = __shfl_sync(DSF, m, 8 * tig + 4);
  const float l0 = __shfl_sync(DSF, ls, 8 * tig), l1 = __shfl_sync(DSF, ls, 8 * tig + 4);
#endif
  const float f0 = (m0 == NEG_INF) ? 0.f : ex2(fminf(fmaxf(m0 - LOG2_448, -100.f), 100.f));
  const float f1 = (m1 == NEG_INF) ? 0.f : ex2(fminf(fmaxf(m1 - LOG2_448, -100.f), 100.f));
  if (CLU) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    TS(11);
    TW(5);
#ifdef DSL_PM
    // the key parts of head h add up inside the CTA (fixed reference), part 0 pushes one record per row: values in the
    // order [gid][mt][2] (dim 16 mt + 2 gid + e at (gid * 4 + mt) * 2 + e), two 16-byte pushes per row and lane
    float pv[2][4][2], pl[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float f = j ? f1 : f0;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { pv[j][mt][0] = o[mt][j] * f; pv[j][mt][1] = o[mt][2 + j] * f; }
      pl[j] = (j ? l1 : l0) * f;
    }
    // part q of head hh: s_part, or (PAL) part q's K tile (head 0) / V tile (head 1) once both warps of the part are done
    auto part_slot = [&](int hh, int q) -> float* {
      if constexpr (PAL) return reinterpret_cast<float*>((hh ? sV : sK) + q * NH * 128) + lane * 20;
      else return s_part + ((hh * (PARTS - 1) + q - 1) * 32 + lane) * 20;
    };
    static_assert(!PAL || NH * 128 >= 32 * 20 * 4, "part partial fits its tile");
    if (half > 0) {
      if constexpr (PAL) bar_named(1 + half, 64);
      float* hs = part_slot(h, half);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        *reinterpret_cast<float4*>(hs + j * 8) = make_float4(pv[j][0][0], pv[j][0][1], pv[j][1][0], pv[j][1][1]);
        *reinterpret_cast<float4*>(hs + j * 8 + 4) = make_float4(pv[j][2][0], pv[j][2][1], pv[j][3][0], pv[j][3][1]);
      }
      hs[16] = pl[0]; hs[17] = pl[1];
    }
    bar_named(1 + PARTS + h, 32 * PARTS);
    TW(6);
    if (half > 0 && warp >= nrows) return;   // part warps that own no output row are done
    if (half == 0) {
#pragma unroll
    for (int q = 1; q < PARTS; ++q) {
      const float* hs = part_slot(h, q);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float4 u0 = *reinterpret_cast<const float4*>(hs + j * 8), u1 = *reinterpret_cast<const float4*>(hs + j * 8 + 4);
        pv[j][0][0] += u0.x; pv[j][0][1] += u0.y; pv[j][1][0] += u0.z; pv[j][1][1] += u0.w;
        pv[j][2][0] += u1.x; pv[j][2][1] += u1.y; pv[j][3][0] += u1.z; pv[j][3][1] += u1.w;
      }
      pl[0] += hs[16]; pl[1] += hs[17];
    }
    TW(8);
    const int sw = c;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row16 = 8 * h + 2 * tig + j;
      const int owner = row16 / RPO, rl = row16 - owner * RPO;
      const uint32_t rbar = mapa(su32(s_bar), owner);
      const uint32_t rrec = mapa(su32(s_recv + (rl * NS + sw) * REC), owner) + gid * 32;
      if (j == 0) TW(9);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec), "f"(pv[j][0][0]), "f"(pv[j][0][1]), "f"(pv[j][1][0]), "f"(pv[j][1][1]), "r"(rbar) : "memory");
      if (j == 0) TW(10);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec + 16), "f"(pv[j][2][0]), "f"(pv[j][2][1]), "f"(pv[j][3][0]), "f"(pv[j][3][1]), "r"(rbar) : "memory");
      if (gid == 0) push1(mapa(su32(s_recvL + rl * NS + sw), owner), pl[j], rbar);
    }
    }   // half == 0
#else
    const int sw = PARTS * c + half;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row16 = 8 * h + 2 * tig + j;
      const int owner = row16 / RPO, rl = row16 - owner * RPO;
      const float f = j ? f1 : f0;
      const uint32_t rbar = mapa(su32(s_bar), owner);
      const uint32_t rrec = mapa(su32(s_recv + (rl * NS + sw) * REC), owner);
#ifdef DSL_STB
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) st2c(rrec + (16 * mt + 2 * gid) * 4, o[mt][j] * f, o[mt][2 + j] * f);
      if (gid == 0) st1c(mapa(su32(s_recvL + rl * NS + sw), owner), (j ? l1 : l0) * f);
      (void)rbar;
#else
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) push2(rrec + (16 * mt + 2 * gid) * 4, o[mt][j] * f, o[mt][2 + j] * f, rbar);
      if (gid == 0) push1(mapa(su32(s_recvL + rl * NS + sw), owner), (j ? l1 : l0) * f, rbar);
#endif
    }
#endif
    TS(12);
    TW(7);
#ifdef DSL_STB
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp >= RPO) return;
#else
    // ---- owner: rows c * RPO + warp
    if (warp >= nrows) return;
#ifdef DSL_FIN2
    const float sg0 = __fdividef(1.f, 1.f + __expf(-blo(gate))), sg1 = __fdividef(1.f, 1.f + __expf(-bhi(gate)));
#endif

#ifdef DSL_PIN_FIN
    if (lane == 0) pin_schedule();   // keeps the FIN2 sigmoids above (ptxas sinks them below the wait loop otherwise)
#endif
    asm volatile("{\n .reg .pred q;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W_%=;\n}"
                 :: "r"(su32(s_bar)) : "memory");
#endif
    TS(13);
#ifdef DSL_PM
    const float* rp = s_recv + warp * NS * REC + ((lane & 7) * 4 + (lane >> 3)) * 2;
#else
    const float* rp = s_recv + warp * NS * REC + 2 * lane;
#endif
    float axs[4] = {0.f, 0.f, 0.f, 0.f}, ays[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int u = 0; u < NS; ++u) {
      const float2 t2 = *reinterpret_cast<const float2*>(rp + u * REC);
      axs[u & 3] += t2.x; ays[u & 3] += t2.y;
    }
    float ax = (axs[0] + axs[1]) + (axs[2] + axs[3]), ay = (ays[0] + ays[1]) + (ays[2] + ays[3]);
#if defined(DSL_FIN2)
    float L;
    {   // every lane sums all the records' L (broadcast reads, no shuffles)
      float ls4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int u = 0; u < NS; ++u) ls4[u & 3] += s_recvL[warp * NS + u];
      L = (ls4[0] + ls4[1]) + (ls4[2] + ls4[3]);
    }
#else
    float L = (lane < NS) ? s_recvL[warp * NS + lane] : 0.f;
    if (NS > 32) L += s_recvL[warp * NS + 32 + lane];
#pragma unroll
    for (int o2 = 16; o2 >= 1; o2 >>= 1) L += __shfl_xor_sync(DSF, L, o2);
#endif
#ifdef DSL_FIN2
    const float inv = (L > 0.f) ? __fdividef(vscale, L) : 0.f;
#else
    const float inv = (L > 0.f) ? vscale / L : 0.f;
#endif
    ax *= inv; ay *= inv;   // normalize first: the fixed-reference sums can be ~2^60, their squares would overflow
    float ss = ax * ax + ay * ay;
#pragma unroll
    for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(DSF, ss, o2);
    const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
#if defined(DSL_FIN2)
    const float y0 = ax * rstd * sg0, y1 = ay * rstd * sg1;
#else
    const float y0 = __fdividef(ax * rstd, 1.f + __expf(-blo(gate)));
    const float y1 = __fdividef(ay * rstd, 1.f + __expf(-bhi(gate)));
#endif
    __nv_bfloat162 o2v = __floats2bfloat162_rn(y0, y1);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + c * RPO + warp) * 64 + 2 * lane) = o2v;
    TS(14);
  } else {
    // ---- global merge: the key parts of each head add up in smem, part 0 adds the CTA's scaled partial into the
    // request's accumulator (fixed reference: plain sums) and CTA 0 of the request (a spinning finalizer; the grid is
    // within the SM count, so every CTA is resident) waits for the counter, finalizes and clears the accumulator
    float* acc = p.acc + (long long)v * 16 * 64;
    float* accL = p.acc + (long long)p.nvq * 16 * 64 + v * 16;
    float pv[2][4][2], pl[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float f = j ? f1 : f0;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { pv[j][mt][0] = o[mt][j] * f; pv[j][mt][1] = o[mt][2 + j] * f; }
      pl[j] = (j ? l1 : l0) * f;
    }
    if (PARTS > 1) {
      if (half > 0) {
        float* hs = s_part + ((h * (PARTS - 1) + half - 1) * 32 + lane) * 20;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          *reinterpret_cast<float4*>(hs + j * 8) = make_float4(pv[j][0][0], pv[j][0][1], pv[j][1][0], pv[j][1][1]);
          *reinterpret_cast<float4*>(hs + j * 8 + 4) = make_float4(pv[j][2][0], pv[j][2][1], pv[j][3][0], pv[j][3][1]);
        }
        hs[16] = pl[0]; hs[17] = pl[1];
      }
      bar_named(1 + PARTS + h, 32 * PARTS);
      if (half == 0) {
#pragma unroll
        for (int q = 1; q < PARTS; ++q) {
          const float* hs = s_part + ((h * (PARTS - 1) + q - 1) * 32 + lane) * 20;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float4 u0 = *reinterpret_cast<const float4*>(hs + j * 8), u1 = *reinterpret_cast<const float4*>(hs + j * 8 + 4);
            pv[j][0][0] += u0.x; pv[j][0][1] += u0.y; pv[j][1][0] += u0.z; pv[j][1][1] += u0.w;
            pv[j][2][0] += u1.x; pv[j][2][1] += u1.y; pv[j][3][0] += u1.z; pv[j][3][1] += u1.w;
          }
          pl[0] += hs[16]; pl[1] += hs[17];
        }
      }
    }
    if (half == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int row16 = 8 * h + 2 * tig + j;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(acc + row16 * 64 + 16 * mt + 2 * gid),
                       "f"(pv[j][mt][0]), "f"(pv[j][mt][1]) : "memory");
        if (gid == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(accL + row16), "f"(pl[j]) : "memory");
      }
    }
    TS(11);
    __syncthreads();
    if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.counters + v) : "memory");
    TS(12);
    if (c != 0) return;
    if (tid == 0) {
      int cnt;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(cnt) : "l"(p.counters + v) : "memory");
      } while (cnt < G);
      __stcg(p.counters + v, 0);   // every arrival is in: reset for the next call
    }
    __syncthreads();
    TS(13);
    const __nv_bfloat16* sg = reinterpret_cast<const __nv_bfloat16*>(s_recv);
    for (int row16 = warp; row16 < 16; row16 += NW) {   // one row per warp, all loads of the row at once
      const float2 a2 = __ldcg(reinterpret_cast<const float2*>(acc + row16 * 64 + 2 * lane));
      const float L = __ldcg(accL + row16);
      __stcg(reinterpret_cast<float2*>(acc + row16 * 64 + 2 * lane), make_float2(0.f, 0.f));
      if (lane == 0) __stcg(accL + row16, 0.f);
      const float inv = (L > 0.f) ? vscale / L : 0.f;
      const float ax = a2.x * inv, ay = a2.y * inv;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(DSF, ss, o2);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
      const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(sg + row16 * 64 + 2 * lane);
      const float y0 = __fdividef(ax * rstd, 1.f + __expf(-__low2float(g2)));
      const float y1 = __fdividef(ay * rstd, 1.f + __expf(-__high2float(g2)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + row16) * 64 + 2 * lane) =
          __floats2bfloat162_rn(y0, y1);
    }
    TS(14);
  }
}
}  // namespace q
#undef DSL_QKT
#define DSL_K67 q::kern
#else
#define DSL_K67 kern
#endif



// ---------------------------------------------------------------------------------------------------------------------
// Verify blocks (q_len 8): one 16-CTA cluster per (request, KV pair, token PAIR j0 = 2 pr, j1 = j0 + 1). Rows = the pair's
// 2 tokens x 8 query heads of a KV head fill the m16 tiles (half the QK work of one cluster per token) and the window is
// gathered 4x instead of 8x. CTAs split the union [lo0, pos1 - 1] (= token j0's window); the pair's newest key pos1
// (token j1's own new row, invisible to j0) is added to token j1's rows by the last CTA's half-1 warps.
// ---------------------------------------------------------------------------------------------------------------------
template <bool ROPE, int G>
__global__ void __launch_bounds__(32 * 2 * (2048 / G / 64), 1) kern_pair(const Params p) {
  constexpr int LQ = 8;
  constexpr int NK = 2048 / G, NH = 64, TK = 64, HK = 32;
  constexpr int PARTS = NK / NH;    // 64-key parts per CTA: warp (h, half) owns KV head h over part 'half'
  constexpr int NTH = 64 * PARTS;
  constexpr int RPO = 32 / G;       // rows (of the pair's 32) finalized per CTA
  constexpr int NS = G;             // partials per row (the key parts are added inside the CTA first)
  constexpr int REC = 68;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sK = smem;
  uint8_t* sV = smem + NK * 128;
  uint8_t* s_new = sV + NK * 128;                                  // [8][K 128 B | V 128 B]
  float* s_recv = reinterpret_cast<float*>(s_new + LQ * 256);      // [RPO][NS][REC]
  float* s_recvL = s_recv + RPO * NS * REC;                        // [RPO][NS]
  uint64_t* s_bar = reinterpret_cast<uint64_t*>(s_recvL + RPO * NS);
  float2* s_rope = reinterpret_cast<float2*>(s_bar + 2);           // [8][32] (cos, sin) of positions s + j
  float* s_half = reinterpret_cast<float*>(s_rope + LQ * 32);      // [2 heads][PARTS - 1][32 lanes][36] part partials
  uint64_t* s_nbar = reinterpret_cast<uint64_t*>(s_half + 2 * (PARTS - 1) * 32 * 36);   // last CTA: the builders' new rows
  TS(0);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int h = warp & 1, half = warp >> 1;
  const int v = blockIdx.x / G;
  int c;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
  const int vr = v >> 2, pr = v & 3;
  const int j0 = 2 * pr, j1 = j0 + 1;
  const int b = vr / p.NP, hp = vr - b * p.NP;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(s_bar)) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(s_nbar)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  // ---- loads that need nothing but the parameters
  const int s = ldv_s32(p.seq_lens + b);
  const int* pt_b = p.page_table + (long long)b * p.max_pages;
  const __nv_bfloat16* xblk = p.qkv + (long long)b * LQ * p.row_elems;
  uint2 qr0[4], qr1[4];   // tokens j0 / j1: query head 8h + gid of the pair's 16, dims 4 tig + 16 i
  {
    const __nv_bfloat16* q0 = xblk + (long long)j0 * p.row_elems + (16 * hp + 8 * h + gid) * 64 + 4 * tig;
    const __nv_bfloat16* q1 = q0 + p.row_elems;
#pragma unroll
    for (int i = 0; i < 4; ++i) { qr0[i] = ldv_v2(q0 + 16 * i); qr1[i] = ldv_v2(q1 + 16 * i); }
  }
  const float invf = ROPE ? ldv_f32(p.inv_freq + lane) : 0.f;
  const float kscale = ldv_f32(p.k_scale), vscale = ldv_f32(p.v_scale);
  const int nj = tid >> 4, nr = (tid >> 2) & 3, np = tid & 3;   // new rows: token nj, row nr (K0 K1 V0 V1), 16-dim part
  const bool nact = nj <= j1;
  uint4 nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = nx0;
  long long crow = 0;
  if (nact) {
    asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(crow) : "l"(p.cache_loc + (long long)b * LQ + nj));
    const uint4* src = reinterpret_cast<const uint4*>(xblk + (long long)nj * p.row_elems +
                                                      (p.hq + (nr >> 1) * p.hkv + 2 * hp + (nr & 1)) * 64 + np * 16);
    nx0 = ldv_v4(src);
    nx1 = ldv_v4(src + 1);
  }
  uint4 bx0 = make_uint4(0u, 0u, 0u, 0u), bx1 = bx0;   // builder role: token c's raw row (warp 0, lanes 0-15)
  long long bcrow = 0;
  const int bnr = (lane >> 2) & 3, bnp = lane & 3;
  if (warp == 0 && lane < 16 && c <= j1) {
    asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(bcrow) : "l"(p.cache_loc + (long long)b * LQ + c));
    const uint4* src = reinterpret_cast<const uint4*>(xblk + (long long)c * p.row_elems +
                                                      (p.hq + (bnr >> 1) * p.hkv + 2 * hp + (bnr & 1)) * 64 + bnp * 16);
    bx0 = ldv_v4(src);
    bx1 = ldv_v4(src + 1);
  }
  uint32_t gate = 0u;   // owner rows r32 = 2c + warp: token j0 + (r32 >> 4), head r32 & 15
  if (warp < RPO) {
    const int r32 = RPO * c + warp;
    gate = ldv_u32(xblk + (long long)(j0 + (r32 >> 4)) * p.row_elems + (p.hq + 2 * p.hkv) * 64 + (16 * hp + (r32 & 15)) * 64 + 2 * lane);
  }
  // the request's page-table row into L2 (shape-gated, same work for any input) - and, as in kern, a runtime branch after
  // the early loads that keeps ptxas from sinking them below the K/V gathers
  if (p.ptpf && tid == 0) {
    const int nch = p.NP * 4 * G, ci = (hp * 4 + pr) * G + c;
    const long long tb = (long long)(p.nvq / (p.NP * LQ)) * p.max_pages * 4;
    const long long r0 = ((long long)b * p.max_pages * 4) & ~15ll;
    const long long r1 = min(tb & ~15ll, ((long long)(b + 1) * p.max_pages * 4 + 15) & ~15ll);
    const long long per = (((r1 - r0) / nch) + 15) & ~15ll;
    const long long c0 = r0 + ci * per, c1 = min(r1, c0 + per);
    if (c1 > c0)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(p.page_table) + c0), "r"((int)(c1 - c0)) : "memory");
  }

  // ---- key range: CTAs split [lo0, pos1 - 1]; positions >= s are new rows
  TSV(1, s);
  const int pos0 = s + j0, pos1 = s + j1;
  const int lo0 = max(0, pos0 + 1 - p.window), lo1 = max(0, pos1 + 1 - p.window);
  const int K = pos1 - lo0;
  const int kbeg = lo0 + (c * K) / G, kend = lo0 + ((c + 1) * K) / G;
  const int nk = kend - kbeg;
  const int kold = max(0, min(kend, s) - kbeg);
  const int rr0 = NH * half + HK * h;              // this warp gathers keys rr0 .. rr0 + 31 (relative)
  const int pe = (rr0 + lane < kold) ? ldv_s32(pt_b + kbeg + rr0 + lane) : 0;
  TSV(2, pe);
  // distributed new rows: when every new position of the pair's range lies in the last CTA's slice, CTA c <= j1 builds
  // token c and pushes it into the last CTA's s_new (cluster-uniform condition)
  const bool dist = (lo0 + ((G - 1) * K) / G) <= s;
  if (tid == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(s_bar)), "r"(RPO * NS * 65 * 4) : "memory");
    if (dist && c == G - 1)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(s_nbar)), "r"((j1 + 1) * 256) : "memory");
  }

  // ---- K rows, then V rows
  const long long rb = (long long)p.hkv * 64;
  const int hb = hp * 128;
  const uint32_t sKs = su32(sK), sVs = su32(sV);
  {
    long long goff[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rr = (lane >> 3) + 4 * e;
      const int row = __shfl_sync(DSF, pe, rr);
      goff[e] = (long long)row * rb + hb + 16 * (lane & 7);
      const int r = rr0 + rr;
      cp16(sKs + swz(r, lane & 7), p.k_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = rr0 + (lane >> 3) + 4 * e;
      cp16(sVs + swz(r, lane & 7), p.v_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
  }
  TS(3);
  // one cluster wait for every thread (after the arrive at entry): covers the builders' pushes and the merge pushes
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

  if (dist && warp == 0 && c <= j1) {   // build token c's K/V rows and push them to the last CTA
    float bc = 1.f, bs = 0.f;
    if (ROPE) rope_sincos((float)(s + c) * invf, bs, bc);
    float x[16];
    const uint32_t w[8] = {bx0.x, bx0.y, bx0.z, bx0.w, bx1.x, bx1.y, bx1.z, bx1.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) { x[2 * e] = blo(w[e]); x[2 * e + 1] = bhi(w[e]); }
    const bool isv = bnr >= 2;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(DSF, ss, 1);
    ss += __shfl_xor_sync(DSF, ss, 2);
    float cs8[8], sn8[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) { cs8[e] = __shfl_sync(DSF, bc, bnp * 8 + e); sn8[e] = __shfl_sync(DSF, bs, bnp * 8 + e); }
    if (lane < 16) {
      const float scl = isv ? 1.f / vscale : rsqrtf(ss * (1.f / 64.f) + p.eps) / kscale;
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= scl;
      if (ROPE && !isv) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float ev = x[2 * e], od = x[2 * e + 1];
          x[2 * e] = ev * cs8[e] - od * sn8[e];
          x[2 * e + 1] = ev * sn8[e] + od * cs8[e];
        }
      }
      uint4 q8;
      q8.x = e4x2(x[0], x[1]) | (e4x2(x[2], x[3]) << 16);
      q8.y = e4x2(x[4], x[5]) | (e4x2(x[6], x[7]) << 16);
      q8.z = e4x2(x[8], x[9]) | (e4x2(x[10], x[11]) << 16);
      q8.w = e4x2(x[12], x[13]) | (e4x2(x[14], x[15]) << 16);
      const int off = (bnr & 1) * 64 + bnp * 16;
      if (c == j0 || c == j1)
        *reinterpret_cast<uint4*>((isv ? p.v_cache : p.k_cache) + bcrow * rb + hb + off) = q8;
      const uint32_t dst = mapa(su32(s_new + c * 256 + (isv ? 128 : 0) + off), G - 1);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "r"(q8.x), "r"(q8.y), "r"(q8.z), "r"(q8.w), "r"(mapa(su32(s_nbar), G - 1)) : "memory");
    }
  }
  // ---- while in flight: RoPE (lane = frequency) at pos0 / pos1, the two tokens' query fragments, the new rows
  float rc0 = 1.f, rs0 = 0.f, rc1 = 1.f, rs1 = 0.f;
  if (ROPE) { rope_sincos((float)pos0 * invf, rs0, rc0); rope_sincos((float)pos1 * invf, rs1, rc1); }
  uint32_t qh0[8], qh1[8];
  auto qfrag = [&](const uint2 (&qr)[4], float rc, float rsn, uint32_t (&qh)[8]) {
    float x[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[4 * i] = blo(qr[i].x); x[4 * i + 1] = bhi(qr[i].x); x[4 * i + 2] = blo(qr[i].y); x[4 * i + 3] = bhi(qr[i].y);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(DSF, ss, 1);
    ss += __shfl_xor_sync(DSF, ss, 2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rs;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float cn = __shfl_sync(DSF, rc, 2 * tig + 8 * i + j), sn = __shfl_sync(DSF, rsn, 2 * tig + 8 * i + j);
        if (ROPE) {
          const float ev = x[4 * i + 2 * j], od = x[4 * i + 2 * j + 1];
          x[4 * i + 2 * j] = ev * cn - od * sn;
          x[4 * i + 2 * j + 1] = ev * sn + od * cn;
        }
      }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t q8 = e4x2(x[4 * i], x[4 * i + 1]) | (e4x2(x[4 * i + 2], x[4 * i + 3]) << 16);
      qh[2 * i] = e4lo(q8);
      qh[2 * i + 1] = e4hi(q8);
    }
  };
  qfrag(qr0, rc0, rs0, qh0);
  qfrag(qr1, rc1, rs1, qh1);
  const bool newrows = !dist && ((kend > s) || (c == G - 1));   // CTA-uniform; the last CTA also needs token j1's row
  if (ROPE && newrows) {
#pragma unroll
    for (int e = tid; e < 32 * LQ; e += NTH) {
      float sn, cn;
      rope_sincos((float)(s + (e >> 5)) * invf, sn, cn);
      s_rope[e] = make_float2(cn, sn);
    }
    __syncthreads();
  }
  if (newrows && nact) {
    float x[16];
    const uint32_t w[8] = {nx0.x, nx0.y, nx0.z, nx0.w, nx1.x, nx1.y, nx1.z, nx1.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) { x[2 * e] = blo(w[e]); x[2 * e + 1] = bhi(w[e]); }
    const bool isv = nr >= 2;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss = fmaf(x[e], x[e], ss);
    const uint32_t hmask = 0xffffu << (16 * ((lane >> 4) & 1));
    ss += __shfl_xor_sync(hmask, ss, 1);
    ss += __shfl_xor_sync(hmask, ss, 2);
    const float scl = isv ? 1.f / vscale : rsqrtf(ss * (1.f / 64.f) + p.eps) / kscale;
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= scl;
    if (ROPE && !isv) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float2 cs = s_rope[nj * 32 + np * 8 + e];
        const float ev = x[2 * e], od = x[2 * e + 1];
        x[2 * e] = ev * cs.x - od * cs.y;
        x[2 * e + 1] = ev * cs.y + od * cs.x;
      }
    }
    uint4 q8;
    q8.x = e4x2(x[0], x[1]) | (e4x2(x[2], x[3]) << 16);
    q8.y = e4x2(x[4], x[5]) | (e4x2(x[6], x[7]) << 16);
    q8.z = e4x2(x[8], x[9]) | (e4x2(x[10], x[11]) << 16);
    q8.w = e4x2(x[12], x[13]) | (e4x2(x[14], x[15]) << 16);
    const int off = (nr & 1) * 64 + np * 16;
    *reinterpret_cast<uint4*>(s_new + nj * 256 + (isv ? 128 : 0) + off) = q8;
    // cache rows of the pair's tokens: j0 by the CTA holding pos0, j1 by the last CTA
    if ((nj == j0 && kbeg <= pos0 && pos0 < kend) || (nj == j1 && c == G - 1))
      *reinterpret_cast<uint4*>((isv ? p.v_cache : p.k_cache) + crow * rb + hb + off) = q8;
  }
  TS(4);
  __syncthreads();   // s_new
  TS(5);

  auto patch = [&](uint8_t* tile, int which) {
    const int pr0 = max(kold, rr0), pr1 = min(nk, rr0 + HK);
    for (int q = lane; q < (pr1 - pr0) * 8; q += 32) {
      const int r = pr0 + (q >> 3), ch = q & 7;
      *reinterpret_cast<uint4*>(tile + swz(r, ch)) = *reinterpret_cast<const uint4*>(s_new + (kbeg + r - s) * 256 + which * 128 + 16 * ch);
    }
  };

  // ---- QK of KV head h over the half's 64 keys, rows gid = token j0, gid + 8 = token j1
  const float scl2 = p.sc_log2 * kscale;
  const int kb = NH * half;
  if (dist && c == G - 1)
    asm volatile("{\n .reg .pred q;\n N_%=:\n mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra N_%=;\n}"
                 :: "r"(su32(s_nbar)) : "memory");
  waitg<1>();
  TS(6);
  patch(sK, 0);
  bar_named(1 + half, 64);
  float sc_[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    sc_[nt][0] = sc_[nt][1] = sc_[nt][2] = sc_[nt][3] = 0.f;
    uint32_t kr[4];
    ldsm4(sKs + swz(kb + 8 * nt + (lane & 7), 4 * h + (lane >> 3)), kr[0], kr[1], kr[2], kr[3]);
#pragma unroll
    for (int i = 0; i < 4; ++i) hmma(sc_[nt], qh0[2 * i], qh1[2 * i], qh0[2 * i + 1], qh1[2 * i + 1], e4lo(kr[i]), e4hi(kr[i]));
  }
  if (kbeg + kb < lo1 || kb + TK > nk) {   // keys past the range; token j1 does not see lo0 (when lo1 = lo0 + 1)
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kr = kb + 8 * nt + 2 * tig + e;
        if (kr >= nk) { sc_[nt][e] = NEG_INF; sc_[nt][2 + e] = NEG_INF; }
        else if (kbeg + kr < lo1) sc_[nt][2 + e] = NEG_INF;
      }
  }
  float ma_[8], mb_[8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) { ma_[nt] = fmaxf(sc_[nt][0], sc_[nt][1]); mb_[nt] = fmaxf(sc_[nt][2], sc_[nt][3]); }
#pragma unroll
  for (int w2 = 4; w2 >= 1; w2 >>= 1)
#pragma unroll
    for (int nt = 0; nt < w2; ++nt) { ma_[nt] = fmaxf(ma_[nt], ma_[nt + w2]); mb_[nt] = fmaxf(mb_[nt], mb_[nt + w2]); }
  float mxa = ma_[0], mxb = mb_[0];
  mxa = fmaxf(mxa, __shfl_xor_sync(DSF, mxa, 1)); mxa = fmaxf(mxa, __shfl_xor_sync(DSF, mxa, 2));
  mxb = fmaxf(mxb, __shfl_xor_sync(DSF, mxb, 1)); mxb = fmaxf(mxb, __shfl_xor_sync(DSF, mxb, 2));
  float ma = mxa * scl2, mb = mxb * scl2;   // row maxima (log2), -inf without keys
  const float boa = (ma == NEG_INF) ? 0.f : ma - LOG2_448, bob = (mb == NEG_INF) ? 0.f : mb - LOG2_448;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    sc_[nt][0] = ex2(fmaf(sc_[nt][0], scl2, -boa));
    sc_[nt][1] = ex2(fmaf(sc_[nt][1], scl2, -boa));
    sc_[nt][2] = ex2(fmaf(sc_[nt][2], scl2, -bob));
    sc_[nt][3] = ex2(fmaf(sc_[nt][3], scl2, -bob));
  }
  uint32_t pba[8], pbb[8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) { pba[nt] = h2f(sc_[nt][0], sc_[nt][1]); pbb[nt] = h2f(sc_[nt][2], sc_[nt][3]); }
  TSV(8, pba[0]);

  // ---- PV: O^T[64 dims x 16 rows]: n-tile 0 = token j0, n-tile 1 = token j1 (same V^T A fragments)
  waitg<0>();
  patch(sV, 1);
  bar_named(1 + half, 64);
  TS(9);
  float o[2][4][4];
#pragma unroll
  for (int tk = 0; tk < 2; ++tk)
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) o[tk][mt][0] = o[tk][mt][1] = o[tk][mt][2] = o[tk][mt][3] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      uint32_t r[4];
      ldsm4t(sVs + swz(kb + 32 * kk + 8 * (lane >> 3) + (lane & 7), 4 * h + mt), r[0], r[1], r[2], r[3]);
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        const uint32_t x0 = prm(r[2 * st], 0u, 0x3120), x1 = prm(r[2 * st + 1], 0u, 0x3120);
        const uint32_t a0 = e4lo(x0), a1 = e4hi(x0), a2 = e4lo(x1), a3 = e4hi(x1);
        hmma(o[0][mt], a0, a1, a2, a3, pba[4 * kk + 2 * st], pba[4 * kk + 2 * st + 1]);
        hmma(o[1][mt], a0, a1, a2, a3, pbb[4 * kk + 2 * st], pbb[4 * kk + 2 * st + 1]);
      }
    }
  float la_[8], lb_[8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) { la_[nt] = sc_[nt][0] + sc_[nt][1]; lb_[nt] = sc_[nt][2] + sc_[nt][3]; }
#pragma unroll
  for (int w2 = 4; w2 >= 1; w2 >>= 1)
#pragma unroll
    for (int nt = 0; nt < w2; ++nt) { la_[nt] += la_[nt + w2]; lb_[nt] += lb_[nt + w2]; }
  float lsa = la_[0], lsb = lb_[0];
  lsa += __shfl_xor_sync(DSF, lsa, 1); lsa += __shfl_xor_sync(DSF, lsa, 2);
  lsb += __shfl_xor_sync(DSF, lsb, 1); lsb += __shfl_xor_sync(DSF, lsb, 2);

  // ---- the pair's newest key pos1 (token j1's own row, head h of s_new[j1]) for token j1's rows: last CTA, half 1
  if (c == G - 1 && half == PARTS - 1) {
    const uint8_t* kn = s_new + j1 * 256 + h * 64;
    const uint8_t* vn = s_new + j1 * 256 + 128 + h * 64;
    float dot = 0.f;   // row gid + 8 (token j1, head 8h + gid): dims 16i + 4tig + {0..3} as in qh1
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kn + 16 * i + 4 * tig);
      const float2 qa = __half22float2(*reinterpret_cast<const __half2*>(&qh1[2 * i]));
      const float2 qb = __half22float2(*reinterpret_cast<const __half2*>(&qh1[2 * i + 1]));
      const uint32_t klo = e4lo(k4), khi = e4hi(k4);
      const float2 ka = __half22float2(*reinterpret_cast<const __half2*>(&klo));
      const float2 kc = __half22float2(*reinterpret_cast<const __half2*>(&khi));
      dot = fmaf(qa.x, ka.x, dot); dot = fmaf(qa.y, ka.y, dot); dot = fmaf(qb.x, kc.x, dot); dot = fmaf(qb.y, kc.y, dot);
    }
    dot += __shfl_xor_sync(DSF, dot, 1);
    dot += __shfl_xor_sync(DSF, dot, 2);
    const float sk = dot * scl2;
    const float mn = fmaxf(mb, sk);
    const float al = (mb == NEG_INF) ? 0.f : ex2(mb - mn);
    const float pk = ex2(sk - (mn - LOG2_448));
    lsb = lsb * al + pk;
    mb = mn;
    const float a0 = __shfl_sync(DSF, al, 8 * tig), a1 = __shfl_sync(DSF, al, 8 * tig + 4);
    const float p0 = __shfl_sync(DSF, pk, 8 * tig), p1 = __shfl_sync(DSF, pk, 8 * tig + 4);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {   // o[1][mt][cc]: head 2tig + (cc & 1), dim 16 mt + 2 gid + (cc >> 1)
      const uint32_t v2 = *reinterpret_cast<const uint16_t*>(vn + 16 * mt + 2 * gid);
      const uint32_t vf = e4lo(v2);
      const float2 vv = __half22float2(*reinterpret_cast<const __half2*>(&vf));
      o[1][mt][0] = o[1][mt][0] * a0 + p0 * vv.x;
      o[1][mt][1] = o[1][mt][1] * a1 + p1 * vv.x;
      o[1][mt][2] = o[1][mt][2] * a0 + p0 * vv.y;
      o[1][mt][3] = o[1][mt][3] * a1 + p1 * vv.y;
    }
  }

  // ---- push (fixed reference 2^(m - log2 448)): rows r32 = 16 tk + 8 h + 2 tig + j
  TSV(10, __float_as_uint(o[1][3][3]));
  float fr[2][2], lr[2][2];
#pragma unroll
  for (int tk = 0; tk < 2; ++tk) {
    const float m = tk ? mb : ma, ls = tk ? lsb : lsa;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float mj = __shfl_sync(DSF, m, 8 * tig + 4 * j);
      lr[tk][j] = __shfl_sync(DSF, ls, 8 * tig + 4 * j);
      fr[tk][j] = (mj == NEG_INF) ? 0.f : ex2(fminf(fmaxf(mj - LOG2_448, -100.f), 100.f));
    }
  }
  // scaled partials: v[tk][j][mt][e] = o[tk][mt][j + 2e] * f[tk][j]; the half-1 warp of head h hands its values to the
  // half-0 warp through shared memory (fixed reference: they just add)
  float pv[2][2][4][2], pl[2][2];
#pragma unroll
  for (int tk = 0; tk < 2; ++tk)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { pv[tk][j][mt][0] = o[tk][mt][j] * fr[tk][j]; pv[tk][j][mt][1] = o[tk][mt][2 + j] * fr[tk][j]; }
      pl[tk][j] = lr[tk][j] * fr[tk][j];
    }
  if (half > 0) {
    float* hs = s_half + ((h * (PARTS - 1) + half - 1) * 32 + lane) * 36;
#pragma unroll
    for (int tk = 0; tk < 2; ++tk)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        *reinterpret_cast<float4*>(hs + (tk * 2 + j) * 8) = make_float4(pv[tk][j][0][0], pv[tk][j][0][1], pv[tk][j][1][0], pv[tk][j][1][1]);
        *reinterpret_cast<float4*>(hs + (tk * 2 + j) * 8 + 4) = make_float4(pv[tk][j][2][0], pv[tk][j][2][1], pv[tk][j][3][0], pv[tk][j][3][1]);
        hs[32 + tk * 2 + j] = pl[tk][j];
      }
  }
  bar_named(1 + PARTS + h, 32 * PARTS);
  if (half > 0 && warp >= RPO) return;   // part warps that own no output row are done
  if (half == 0) {
#pragma unroll
  for (int q = 1; q < PARTS; ++q) {
    const float* hs = s_half + ((h * (PARTS - 1) + q - 1) * 32 + lane) * 36;
#pragma unroll
  for (int tk = 0; tk < 2; ++tk)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float4 u0 = *reinterpret_cast<const float4*>(hs + (tk * 2 + j) * 8);
      const float4 u1 = *reinterpret_cast<const float4*>(hs + (tk * 2 + j) * 8 + 4);
      pv[tk][j][0][0] += u0.x; pv[tk][j][0][1] += u0.y; pv[tk][j][1][0] += u0.z; pv[tk][j][1][1] += u0.w;
      pv[tk][j][2][0] += u1.x; pv[tk][j][2][1] += u1.y; pv[tk][j][3][0] += u1.z; pv[tk][j][3][1] += u1.w;
      pl[tk][j] += hs[32 + tk * 2 + j];
    }
  }
  TS(11);
  // record of a row: 64 floats in the order [gid][mt][2] (dim 16 mt + 2 gid + e at (gid * 4 + mt) * 2 + e), so each
  // lane's 8 values of a row are contiguous (two 16-byte pushes)
  const int sw = c;
#pragma unroll
  for (int tk = 0; tk < 2; ++tk)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int r32 = 16 * tk + 8 * h + 2 * tig + j;
      const int owner = r32 / RPO, rl = r32 - owner * RPO;
      const uint32_t rbar = mapa(su32(s_bar), owner);
      const uint32_t rrec = mapa(su32(s_recv + (rl * NS + sw) * REC), owner) + gid * 32;
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec), "f"(pv[tk][j][0][0]), "f"(pv[tk][j][0][1]), "f"(pv[tk][j][1][0]), "f"(pv[tk][j][1][1]), "r"(rbar) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec + 16), "f"(pv[tk][j][2][0]), "f"(pv[tk][j][2][1]), "f"(pv[tk][j][3][0]), "f"(pv[tk][j][3][1]), "r"(rbar) : "memory");
      if (gid == 0) push1(mapa(su32(s_recvL + rl * NS + sw), owner), pl[tk][j], rbar);
    }
  }   // half == 0
  TS(12);
  if (warp >= RPO) return;
  asm volatile("{\n .reg .pred q;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W_%=;\n}"
               :: "r"(su32(s_bar)) : "memory");
  TS(13);
  const float* rp = s_recv + warp * NS * REC + ((lane & 7) * 4 + (lane >> 3)) * 2;
  float axs[4] = {0.f, 0.f, 0.f, 0.f}, ays[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int u = 0; u < NS; ++u) {
    const float2 t2 = *reinterpret_cast<const float2*>(rp + u * REC);
    axs[u & 3] += t2.x; ays[u & 3] += t2.y;
  }
  float ax = (axs[0] + axs[1]) + (axs[2] + axs[3]), ay = (ays[0] + ays[1]) + (ays[2] + ays[3]);
  float L = (lane < NS) ? s_recvL[warp * NS + lane] : 0.f;
#pragma unroll
  for (int o2 = 16; o2 >= 1; o2 >>= 1) L += __shfl_xor_sync(DSF, L, o2);
  const float inv = (L > 0.f) ? vscale / L : 0.f;
  ax *= inv; ay *= inv;
  float ss = ax * ax + ay * ay;
#pragma unroll
  for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(DSF, ss, o2);
  const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
  const float y0 = __fdividef(ax * rstd, 1.f + __expf(-blo(gate)));
  const float y1 = __fdividef(ay * rstd, 1.f + __expf(-bhi(gate)));
  const int r32 = RPO * c + warp;
  *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + j0 + (r32 >> 4)) * p.hq + 16 * hp + (r32 & 15)) * 64 + 2 * lane) =
      __floats2bfloat162_rn(y0, y1);
  TS(14);
}

}  // namespace dsl

// one-token kernels: K/V tiles, new rows, receive records + L (cluster) or gates (global), barrier, RoPE table, flag,
// part partials, slack
static int dsl_smem(int LQ, int Gc, bool cl, int nw) {
#ifdef DSL_PM
  const int nsf = 1;
#else
  const int nsf = nw / 2;
#endif
  const int rpo = (16 + Gc - 1) / Gc, nk = ((2048 + Gc - 1) / Gc + 127) / 128 * 128;
  const bool alias = cl && (Gc == 6 || Gc == 7);   // kern's PAL: part partials inside the finished K/V tiles
  return 2 * nk * 128 + LQ * 256 + (cl ? rpo * Gc * nsf * 68 * 4 + ((rpo * Gc * nsf + 3) & ~3) * 4 : 2048 + 16) + 16 + LQ * 256 + 16 +
         (alias ? 0 : 2 * (nw / 2 - 1) * 32 * 20 * 4) + 64;
}
// token-pair kernels: K/V tiles, new rows, receive records + L, barrier, RoPE table, part partials, new-row barrier
static int pair_smem(int Gc) {
  const int NK = 2048 / Gc, PARTS = NK / 64, RPO = 32 / Gc;
  return 2 * NK * 128 + 8 * 256 + RPO * Gc * 68 * 4 + RPO * Gc * 4 + 16 + 8 * 32 * 8 + 2 * (PARTS - 1) * 32 * 36 * 4 + 16 + 64;
}
int64_t dsl_maxcl(int64_t lq, int64_t G, int64_t rope, int64_t one_per_sm, int64_t pair) {
  const int LQ = (int)lq, Gc = (int)G;
  const int nw = (LQ == 8) ? DSL_NWV : (Gc == 6 || Gc == 7) ? DSL_NWG67 : (one_per_sm ? DSL_NW : DSL_NWC2), nth = nw * 32;
  int smem = dsl_smem(LQ, Gc, true, nw);
  if (smem < 116 * 1024 && one_per_sm) smem = 116 * 1024;
  int n = -1;
  auto q = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Gc * 64); cfg.blockDim = dim3((LQ == 8 && pair) ? 64 * (2048 / Gc / 64) : nth); cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = Gc; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) { cudaGetLastError(); n = -1; }
  };
  if (LQ == 8 && pair) {
    (void)nth;
    smem = pair_smem(Gc);
    if (smem < 116 * 1024 && one_per_sm) smem = 116 * 1024;
    if (Gc == 16) q(dsl::kern_pair<true, 16>); else q(dsl::kern_pair<true, 8>);
  } else if (LQ == 8 && Gc == 16) q(dsl::kern<8, 16, true, true, DSL_NWV>);
#ifdef DSL_GX
  else if (LQ == 8 && Gc == 4) q(dsl::kern<8, 4, true, true, DSL_NWV>);
#endif
  else if (LQ == 8) q(dsl::kern<8, 8, true, true, DSL_NWV>);
#ifdef DSL_GX
  else if (Gc == 4 && LQ == 1) { if (rope) q(dsl::kern<1, 4, true, true, 8>); else q(dsl::kern<1, 4, false, true, 8>); }
#endif
#ifdef DSL_GX
  else if (Gc == 3) { if (rope) q(dsl::kern<1, 3, true, true, 8>); else q(dsl::kern<1, 3, false, true, 8>); }
#endif
  else if (Gc == 6) { if (rope) q(dsl::DSL_K67<1, 6, true, true, DSL_NWG67>); else q(dsl::DSL_K67<1, 6, false, true, DSL_NWG67>); }
  else if (Gc == 7) { if (rope) q(dsl::DSL_K67<1, 7, true, true, DSL_NWG67>); else q(dsl::DSL_K67<1, 7, false, true, DSL_NWG67>); }
  else if (Gc == 16 && (one_per_sm || DSL_NWC2 == DSL_NW)) { if (rope) q(dsl::kern<1, 16, true, true, DSL_NW>); else q(dsl::kern<1, 16, false, true, DSL_NW>); }
  else if (Gc == 16) { if (rope) q(dsl::kern<1, 16, true, true, DSL_NWC2>); else q(dsl::kern<1, 16, false, true, DSL_NWC2>); }
  else if (Gc == 8 && (one_per_sm || DSL_NWC2 == DSL_NW)) { if (rope) q(dsl::kern<1, 8, true, true, DSL_NW>); else q(dsl::kern<1, 8, false, true, DSL_NW>); }
  else if (Gc == 8) { if (rope) q(dsl::kern<1, 8, true, true, DSL_NWC2>); else q(dsl::kern<1, 8, false, true, DSL_NWC2>); }
  return n;
}
torch::Tensor dsl_dbg() {
  auto t = torch::zeros({512 * 16 + 512 * 128}, torch::dtype(torch::kInt64));
#ifdef DSL_PROF
  cudaMemcpyFromSymbol(t.data_ptr(), dsl::g_dbg, sizeof(long long) * (512 * 16 + 512 * 128));
#endif
  return t;
}
void launch_dsl(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor acc, torch::Tensor counters, int64_t hq,
                int64_t hkv, int64_t window, int64_t lq, int64_t G, int64_t clu, double sc_log2, int64_t rope,
                int64_t one_per_sm) {
  dsl::Params p;
  p.max_pages = (int)page_table.size(1);
  p.row_elems = (int)qkv.stride(0);
  p.NP = (int)(hkv / 2);
  p.hq = (int)hq;
  p.hkv = (int)hkv;
  p.window = (int)window;
#ifdef DSL_PTPF
  // shape gate on B * max_pages * 4 bytes: decode up to 1 MB (B=2 gains ~2%), verify only one request's row (512 KB:
  // verify B=2's 128 CTAs of prefetch slow its gathers 2-3%)
  p.ptpf = page_table.numel() * 4 <= (lq == 8 ? (1ll << 19) : (1ll << 20)) ? 1 : 0;
#else
  p.ptpf = 0;
#endif
  p.off32 = (k_cache.numel() < (1ll << 32) && v_cache.numel() < (1ll << 32)) ? 1 : 0;
  {
    const long long rowb = (long long)page_table.size(1) * 4 + 16;   // a request's row incl. 16-B alignment slack
    const int nch = (int)(hkv / 2) * (int)lq * (int)G;
    p.ptper = (int)(((rowb + nch - 1) / nch + 15) & ~15ll);
  }
  p.sc_log2 = (float)sc_log2;
  p.eps = 1e-5f;
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.inv_freq = inv_freq.data_ptr<float>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.acc = acc.data_ptr<float>();
  p.counters = counters.data_ptr<int>();
  p.kv_mb2 = (int)((k_cache.numel() + (1ll << 21) - 1) >> 21);
  const int B = (int)seq_lens.size(0);
  const int LQ = (int)lq;
  p.nvq = B * p.NP * LQ;
  TORCH_CHECK(window > 0 && window <= 2048, "launch_dsl: window");
  const int grid = p.nvq * (int)G;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto go = [&](auto kern, int Gc, bool cl, int nw) {
    const int nth = nw * 32;
    int smem = dsl_smem(LQ, Gc, cl, nw);
    // one CTA per SM, unless the caller found the clusters would not all be co-resident that way
    if (smem < 116 * 1024 && one_per_sm) smem = 116 * 1024;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (!cl) {
      kern<<<grid, nth, smem, stream>>>(p);
      return;
    }
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(nth); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = Gc; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, p);
  };
  if (LQ == 8 && clu == 2) {   // token pairs: grid = virtual (request, KV pair, token pair) x G
    TORCH_CHECK(rope && (G == 16 || G == 8), "launch_dsl: token-pair clusters need RoPE and 16 or 8 CTAs");
    const int Gc = (int)G;
    const int smemp = pair_smem(Gc);
    const int smem = (one_per_sm && smemp < 116 * 1024) ? 116 * 1024 : smemp;
    auto kern = (Gc == 16) ? dsl::kern_pair<true, 16> : dsl::kern_pair<true, 8>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(B * p.NP * 4 * Gc); cfg.blockDim = dim3(64 * (2048 / Gc / 64)); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = Gc; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, p);
  } else if (LQ == 8 && G == 16) {   // one-token 16-CTA clusters (verify B * KV pairs == 2 at 2 CTAs/SM: uniform SM load)
    TORCH_CHECK(rope && clu, "launch_dsl: q_len 8 runs clusters with RoPE");
    go(dsl::kern<8, 16, true, true, DSL_NWV>, 16, true, DSL_NWV);
#ifdef DSL_GX
  } else if (LQ == 8 && G == 4) {   // verify B * KV pairs == 2: 4-CTA clusters at one CTA/SM (all 16 fit, no co-located CTAs)
    TORCH_CHECK(rope && clu, "launch_dsl: q_len 8 runs clusters with RoPE");
    go(dsl::kern<8, 4, true, true, DSL_NWV>, 4, true, DSL_NWV);
#endif
  } else if (LQ == 8) {
    TORCH_CHECK(rope && clu && G == 8, "launch_dsl: q_len 8 runs 8-CTA clusters with RoPE");
    go(dsl::kern<8, 8, true, true, DSL_NWV>, 8, true, DSL_NWV);
#ifdef DSL_GX
  } else if (clu && G == 4) {   // decode 17..33 pairs: 4-CTA clusters at one CTA/SM when every cluster fits
    if (rope) go(dsl::kern<1, 4, true, true, 8>, 4, true, 8); else go(dsl::kern<1, 4, false, true, 8>, 4, true, 8);
#endif
#ifdef DSL_GX   // experiment (measured, off): 3-CTA clusters for decode 31..39 pairs
  } else if (clu && G == 3) {
    if (rope) go(dsl::kern<1, 3, true, true, 8>, 3, true, 8); else go(dsl::kern<1, 3, false, true, 8>, 3, true, 8);
#endif
  } else if (clu && G == 7) {   // decode 31..39 pairs: 7- / 6-CTA clusters at 2 CTAs/SM (8 warps, 293 / 342 keys per CTA)
    if (rope) go(dsl::DSL_K67<1, 7, true, true, DSL_NWG67>, 7, true, DSL_NWG67); else go(dsl::DSL_K67<1, 7, false, true, DSL_NWG67>, 7, true, DSL_NWG67);
  } else if (clu && G == 6) {
    if (rope) go(dsl::DSL_K67<1, 6, true, true, DSL_NWG67>, 6, true, DSL_NWG67); else go(dsl::DSL_K67<1, 6, false, true, DSL_NWG67>, 6, true, DSL_NWG67);
  } else if (clu && G == 8 && !one_per_sm && DSL_NWC2 != DSL_NW) {
    if (rope) go(dsl::kern<1, 8, true, true, DSL_NWC2>, 8, true, DSL_NWC2); else go(dsl::kern<1, 8, false, true, DSL_NWC2>, 8, true, DSL_NWC2);
  } else if (clu && G == 16 && !one_per_sm && DSL_NWC2 != DSL_NW) {
    if (rope) go(dsl::kern<1, 16, true, true, DSL_NWC2>, 16, true, DSL_NWC2); else go(dsl::kern<1, 16, false, true, DSL_NWC2>, 16, true, DSL_NWC2);
  } else if (clu && G == 8) {   // decode, 17..32 pairs: 8-CTA clusters (2 CTAs/SM when they don't fit at one)
    if (rope) go(dsl::kern<1, 8, true, true, DSL_NW>, 8, true, DSL_NW); else go(dsl::kern<1, 8, false, true, DSL_NW>, 8, true, DSL_NW);
  } else if (clu) {
    TORCH_CHECK(G == 16, "launch_dsl: decode clusters are 16 or 8 CTAs");
    if (DSL_NW == 8) {
      if (rope) go(dsl::kern<1, 16, true, true, 8>, 16, true, 8); else go(dsl::kern<1, 16, false, true, 8>, 16, true, 8);
    } else {
      if (rope) go(dsl::kern<1, 16, true, true, 4>, 16, true, 4); else go(dsl::kern<1, 16, false, true, 4>, 16, true, 4);
    }
  } else if (G == 8) {
    if (rope) go(dsl::kern<1, 8, true, false, 16>, 8, false, 16); else go(dsl::kern<1, 8, false, false, 16>, 8, false, 16);
  } else if (G == 4) {
    if (rope) go(dsl::kern<1, 4, true, false, 16>, 4, false, 16); else go(dsl::kern<1, 4, false, false, 16>, 4, false, 16);
  } else {
    TORCH_CHECK(false, "launch_dsl: bad G");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}








// ======================= att-3: batch-1 verify-block kernel for full layers (q_len 8, page size 1), v9 =================
// One CTA per SM, four warpgroups: wg = 2 * pair + KV head. CTA c of a unit takes the static key range
// [c * chunk, (c + 1) * chunk) (chunk is derived from the page-table width, so the page-row loads go out at kernel
// start next to seq_lens). Its 64-key tiles alternate between the two pairs; each pair's 256 threads gather its tiles
// through its own cp.async ring. Per tile and warpgroup: FP8 wgmma QK into f16 scores (Q, K from shared memory);
// MUFU-free softmax (att-5 / att-4: P = 2^(x - m + 8) written straight as E4M3 codes by one fma.rn.f16x2, running max
// on a 1/8 grid); V^T built with ldmatrix.trans (FA3 key permutation) above 8 rows of ones, so the FP8 PV wgmma
// (m64n72k32) also returns the row sums of P; QK(t+1) and PV(t) are issued together and the softmax of t+1 overlaps
// PV(t). The block's 8 new keys are one extra causal tile of the part that holds position s. The pairs merge in
// shared memory, every part writes one f16 partial per row ([unit][row][part], coalesced) and signals; the first
// parts each finalize rows (RMSNorm * sigmoid(gate)) once all partials are in. Every CTA is resident at once.
#define DFV9_NS 4    // att-3: 4-stage ring (3-tile prologue instead of 7)
#define DFV9_PRE 2   // att-3: 2 tiles issued before the q / new-key prep
namespace dfv9 {

#ifndef DFV9_NPAIR
#define DFV9_NPAIR 1       // warpgroup pairs per CTA (1: 256 threads, room for the pipelined wgmma schedule)
#endif
constexpr int NPAIR = DFV9_NPAIR;
constexpr int NT = 256 * NPAIR;


constexpr int TK = 64;                // keys per tile
constexpr int TILE = TK * 128;        // one K (or V, Q) tile: 64 rows of 128 B, 128B-swizzled
#ifndef DFV9_NS
#define DFV9_NS 4
#endif
constexpr int NS = DFV9_NPAIR == 1 ? DFV9_NS : 4;   // ring stages per pair (a power of two)
constexpr int VTB = 72 * 128;         // V^T buffer: 64 dim rows + 8 ones rows, bytes 64 * head + permuted key
constexpr int OFF_Q = 0;
constexpr int OFF_K = OFF_Q + TILE;              // [pair][NS][TILE]
constexpr int OFF_V = OFF_K + NPAIR * NS * TILE;     // [pair][NS][TILE]
constexpr int NVT = 5;                // V^T buffers per pair: 4 rotating (V(t+1) is transposed while PV(t-1) still
                                      // reads) + one for the last tile, whose ones rows are zero past the key range
constexpr int OFF_VT = OFF_V + NPAIR * NS * TILE;    // [pair][NVT][VTB]
constexpr int OFF_NK = OFF_VT + NPAIR * NVT * VTB;         // new-key tile: K rows 0..7 (rows 8..63 unused, masked)
constexpr int OFF_NV = OFF_NK + TILE;            // new-key tile: V rows 0..7, rows 8..63 zero
constexpr int OFF_PT = OFF_NV + TILE;            // page rows of the part's range
constexpr int MS = 68;                           // merge scratch row stride (floats)
#ifndef DFV9_T
#define DFV9_T 0
#endif
#ifndef DFV9_ABL
#define DFV9_ABL 0
#endif
#ifndef DFV9_P2
#define DFV9_P2 0          // 1: every warpgroup pair writes its own partial (2 per CTA), no pair merge
#endif
#ifndef DFV9_CL2
#define DFV9_CL2 0         // 1: CTA pairs in 2-CTA clusters merge their 4 warpgroup partials through DSMEM (half rows each)
#endif
constexpr int PPC = (DFV9_P2 && NPAIR == 2) ? 2 : 1;   // partials per CTA
#ifndef DFV9_CP
#define DFV9_CP 0          // 2-CTA cluster pre-merge (NPAIR == 1): 64 partials per row instead of 128
#endif
#ifndef DFV9_CPT
#define DFV9_CPT (DFV9_CP ? 2 : 4)
#endif
constexpr int CPT = NPAIR == 1 ? DFV9_CPT : (DFV9_CL2 ? 2 : 3 * PPC);   // finalizer chunks per thread
constexpr float NEG_INF = -__builtin_huge_valf();
#define VFULL 0xffffffffu

#ifndef DFV9_FAST
#define DFV9_FAST 0        // full-tile issue path (att-4): neutral for dfv9 (L2-res / cold), off
#endif
struct Params {
  const __nv_bfloat16* qkv;
  const int64_t* cache_loc;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  __nv_bfloat16* out;
  __half* part_o;       // [units][128 rows][G parts][64]: O / l in f16
  float* part_lse;      // [units][128 rows][G parts]: log2 of the part's row sum (scale of its O / l), -inf: no keys
  unsigned* counters;   // [units][2]: arrivals (monotonic), call generation
  long long* prof;
  int B, NP, hq, hkv, max_pages, row_elems, G, chunk;
  int off32;            // both caches < 4 GiB: 32-bit row offsets in the full-tile issue path
  float sc_log2;        // sm_scale * qk_scale_factor * log2(e)
  float eps;
};

DEVI uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
DEVI uint32_t pack4_e4m3(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      " mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
DEVI void cp16(uint32_t dst, const void* src, uint32_t nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
DEVI void cp16f(uint32_t dst, const void* src) {   // full 16-byte copy (no src-size operand)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DEVI unsigned ld_acquire_u32(const unsigned* ptr) {
  unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory"); return v;
}
DEVI unsigned ld_relaxed_u32(const unsigned* ptr) {
  unsigned v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory"); return v;
}
// early loads as asm volatile so ptxas keeps them ahead of the cp.async block (att-5)
DEVI uint4 ldg_v4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEVI int ldg_s32(const int* p) { int r; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(p)); return r; }
DEVI float ldg_f32(const float* p) { float r; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(p)); return r; }
DEVI uint32_t ldg_u32(const void* p) { uint32_t r; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p)); return r; }
DEVI long long ldg_s64(const int64_t* p) { long long r; asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(r) : "l"(p)); return r; }
DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
DEVI uint32_t swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI void ldsm4t(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;" :: "r"(a), "r"(v)); }
DEVI void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
// K-major operand tile with 128-byte rows, 128B swizzle, 8-row groups 1024 B apart
DEVI uint64_t desc128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEVI void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int N> DEVI void reg_fence(float* a) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i])::"memory");
}
template <int N> DEVI void reg_fence_u(uint32_t* a) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i])::"memory");
}
// S[64 x 64] (+)= A[64 x 32, smem] * B[64 x 32, smem]^T, E4M3 in, f16 out: d[2j] = (row g, cols 8j + 2 q4, +1),
// d[2j + 1] = row g + 8
DEVI void wgmma_ss_h(uint32_t* d, uint64_t da, uint64_t db, int accum) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(da), "l"(db), "r"(accum));
}
template <int ACC> DEVI void wgmma_ss_hi(uint32_t* d, uint64_t da, uint64_t db) {   // scale-d as an immediate
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, %18, 1, 1;\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(da), "l"(db), "n"(ACC));
}
// O[64 x 72] += P[64 x 32 E4M3, registers] * V^T[72 rows (64 dims + 8 ones rows) x 32 keys, K-major smem]
DEVI void wgmma_rs72(float* d, const uint32_t* a, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
      " {%36,%37,%38,%39}, %40, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
DEVI uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
DEVI float hlo(uint32_t a) { float f; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, l;}" : "=f"(f) : "r"(a)); return f; }
DEVI float hhi(uint32_t a) { float f; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, h;}" : "=f"(f) : "r"(a)); return f; }
DEVI uint32_t h2pack(float a, float b) {   // (a -> low half, b -> high half); packed cvt (two scalar F2F are slow)
  uint32_t d; asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(d) : "f"(a), "f"(b));
  return d;
}
DEVI long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

template <int PROF>
__global__ void __launch_bounds__(NT, 1) vf9_kernel(const Params p) {
  extern __shared__ uint8_t smem_raw[];
  // aligned by offsetting the __shared__ array itself, so every derived pointer stays in the shared window (an
  // integer round trip makes them generic: LD.E / ST.E instead of LDS / STS)
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = smem_u32(smem);
  int* s_pt = reinterpret_cast<int*>(smem + OFF_PT);
  __shared__ float s_wm[NT / 32], s_wl[NT / 32];
  __shared__ float s_acc[NT / 32][64];
  __shared__ __align__(8) uint64_t s_rbar;   // cluster pre-merge: the peer's rows land (complete_tx)
  __shared__ float s_lse4[4][64];   // cluster merge: lse of the 4 sources (own pairs, the peer's pairs) per owned row
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(VFULL, tid >> 5, 0);
  const int wg = warp >> 2, pr = NPAIR == 2 ? (wg >> 1) : 0, h = wg & 1, wq = warp & 3, ptid = tid & 255;
  const int g = lane >> 2, q4 = lane & 3;
  const int G = p.G;
  const int v = blockIdx.x / G, c = blockIdx.x - v * G;
  const int b = v / p.NP, hp = v - b * p.NP;
  const long long rb = (long long)p.hkv * 64;
  const int* pt_b = p.page_table + (long long)b * p.max_pages;
  const __nv_bfloat16* xblk = p.qkv + (long long)b * 8 * p.row_elems;
  long long T[24];
#pragma unroll
  for (int k = 0; k < 24; k++) T[k] = 0;
  long long C0 = 0;
  if (PROF && tid == 0) { T[0] = gtime(); C0 = clock64(); }
#define STAMP(k) do { if (PROF && tid == 0) T[k] = clock64() - C0; } while (0)

  // ---- independent loads: page rows of [kbeg, kbeg + npt) (16-byte copies where the phases match), length, scales,
  // q rows (thread = a quarter row: row tid >> 2 = 16 * token + head), the block's new K/V rows (threads 0-127: row
  // tid >> 2 = 4 * token + 2 * kind + kv head), the finalizer's gate row
  const int kbeg = c * p.chunk;
  const int npt = max(0, min(p.chunk, p.max_pages - kbeg));
  const int* src0 = pt_b + kbeg;
  const int ph = (int)((reinterpret_cast<uintptr_t>(src0) >> 2) & 3);
  {
    const int head = min(npt, (4 - ph) & 3);
    if (tid < head) cp4(smem_u32(s_pt + ph + tid), src0 + tid);
    const int nb16 = (npt - head) >> 2;
    for (int i = tid; i < nb16; i += NT) cp16(smem_u32(s_pt + ph + head + 4 * i), src0 + head + 4 * i, 16u);
    const int t0 = head + 4 * nb16;
    if (tid < npt - t0) cp4(smem_u32(s_pt + ph + t0 + tid), src0 + t0 + tid);
    cp_commit();
  }
  const int s = ldg_s32(p.seq_lens + b);
  const float kscale = ldg_f32(p.k_scale), vscale = ldg_f32(p.v_scale);
  constexpr int NQR = 512 / NT;   // q items (row tid >> 2, quarter tid & 3) per thread
  const int qq = tid & 3;
  uint4 qraw[NQR][2];
#pragma unroll
  for (int r = 0; r < NQR; r++) {
    const int qR = (tid + NT * r) >> 2;
    const uint4* a = reinterpret_cast<const uint4*>(xblk + (long long)(qR >> 4) * p.row_elems + (16 * hp + (qR & 15)) * 64 + 16 * qq);
    qraw[r][0] = ldg_v4(a);
    qraw[r][1] = ldg_v4(a + 1);
  }
  const int nr = tid >> 2, nj = nr >> 2, nkind = (nr >> 1) & 1, nkh = nr & 1;   // threads 0-127
  uint4 nraw0 = make_uint4(0u, 0u, 0u, 0u), nraw1 = nraw0;
  long long crow = 0;
  if (tid < 128) {
    const uint4* a = reinterpret_cast<const uint4*>(xblk + (long long)nj * p.row_elems + (p.hq + nkind * p.hkv + 2 * hp + nkh) * 64 + 16 * qq);
    nraw0 = ldg_v4(a);
    nraw1 = ldg_v4(a + 1);
    crow = ldg_s64(p.cache_loc + (long long)b * 8 + nj);
  }
  const bool fin = c < 128;   // G >= 128: one row per finalizer
  uint32_t gate = 0u;     // finalizer: threads 0-31, dims 2 lane, 2 lane + 1 of row c (the only row when G >= 128)
  unsigned gen = 0u;
  if (fin && tid < 32) {
    const int R = c, tok = R >> 4, hl = R & 15;
    gate = ldg_u32(xblk + (long long)tok * p.row_elems + (p.hq + 2 * p.hkv) * 64 + (16 * hp + hl) * 64 + 2 * lane);
  }
  if (fin && tid == 0) gen = ld_relaxed_u32(p.counters + 2 * v + 1);
  // ones rows of every V^T buffer (E4M3 1.0) and the zero V rows 8..63 of the new-key tile, while the loads fly
  for (int i = tid; i < NPAIR * NVT * 64; i += NT)
    sts128(sb + OFF_VT + (i >> 6) * VTB + 8192 + (i & 63) * 16, make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
  for (int i = tid; i < 56 * 8; i += NT) sts128(sb + OFF_NV + 1024 + i * 16, make_uint4(0u, 0u, 0u, 0u));
#if DFV9_CP
  if (tid == 0) {   // one arrival (this expect_tx) + the peer's 9216 bytes complete phase 0
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&s_rbar)) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 9216;" :: "r"(smem_u32(&s_rbar)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#endif
  cp_wait<0>();
  __syncthreads();   // page rows
  STAMP(1);

  // ---- the part's keys: cache positions [kbeg, kold) in 64-key tiles (tile i -> pair i & 1), plus the 8 new keys
  // as one causal tile in the part that holds position s (given to the pair with fewer cache tiles)
  const int kold = min(min(kbeg + p.chunk, s + 8), s);
  const int nck = max(0, kold - kbeg);
  const int nct = (nck + TK - 1) / TK;
  const bool has_new = kbeg <= s && s < kbeg + p.chunk;
  const int nf = (has_new && (NPAIR == 1 || pr == (nct & 1))) ? 1 : 0;
  const int myc = NPAIR == 1 ? nct : (nct + 1 - pr) >> 1;
  const int nloc = myc + nf;
  const bool last_part = (nck & (TK - 1)) != 0 && (NPAIR == 1 || ((nct - 1) & 1) == pr);   // this pair's last cache tile is partial
  const int lim_last = (nck - 1) & (TK - 1);                              // its last valid key column
  // the last tile's V^T buffer (NVT - 1): ones-row entries of keys past the range are zero (V^T position p holds key
  // 32 (p >> 5) + 16 ((p >> 4) & 1) + 2 ((p >> 2) & 3) + (p & 1) + 8 ((p >> 1) & 1): the P A-fragment order)
  if ((nck & (TK - 1)) != 0) {
    for (int it = tid; it < NPAIR * 8 * 32; it += NT) {
      const int pp = it >> 8, r = 64 + ((it >> 5) & 7), w = it & 31;
      if (NPAIR == 2 && ((nct - 1) & 1) != pp) continue;   // the pair holding the partial tile
      const int c = (w >> 2) ^ (r & 7);                       // logical 16-byte chunk: head c >> 2
      uint32_t word = 0u;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int q = 16 * (c & 3) + 4 * (w & 3) + e;
        const int key = 32 * (q >> 5) + 16 * ((q >> 4) & 1) + 2 * ((q >> 2) & 3) + (q & 1) + 8 * ((q >> 1) & 1);
        if (key <= lim_last) word |= 0x38u << (8 * e);
      }
      sts32(sb + OFF_VT + (NVT * pp + NVT - 1) * VTB + r * 128 + 4 * w, word);
    }
  }

  const uint32_t kst = sb + OFF_K + pr * NS * TILE, vst = sb + OFF_V + pr * NS * TILE;
  const uint32_t ioff = swz(ptid >> 3, ptid & 7);   // rows (ptid >> 3) and (ptid >> 3) + 32 share the swizzle phase
  const uint8_t* i_k = p.k_cache + hp * 128 + 16 * (ptid & 7);
  const uint8_t* i_v = p.v_cache + hp * 128 + 16 * (ptid & 7);
  auto issue = [&](int j) {   // local tile j of this pair -> ring stage (j - nf) % NS; new / past-the-end: empty group
    if (j >= nf && j < nloc) {
      const int ci = j - nf, i = NPAIR * ci + pr;
      const uint32_t st = (ci & (NS - 1)) * TILE + ioff;
      const int p0 = kbeg + TK * i;
      if (DFV9_FAST && p.off32 && p0 + TK <= kold) {   // full tile (CTA-uniform): no clamp, no zero fill, 32-bit
        const int e0 = p0 - kbeg + ph + (ptid >> 3);    // offsets (att-4's fast issue path)
        const uint32_t o0 = (uint32_t)s_pt[e0] * (uint32_t)rb, o1 = (uint32_t)s_pt[e0 + 32] * (uint32_t)rb;
        cp16f(kst + st, i_k + o0);
        cp16f(vst + st, i_v + o0);
        cp16f(kst + st + 4096, i_k + o1);
        cp16f(vst + st + 4096, i_v + o1);
        cp_commit();
        return;
      }
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int r = (ptid >> 3) + 32 * e;
        const int pos = kbeg + TK * i + r;
        const bool ok = pos < kold;
        // past the cached range: K duplicates the last cached key (a finite score that cannot raise the row max; its
        // P code is zeroed by the step's byte mask), V is zero-filled
        const int row = s_pt[min(pos, kold - 1) - kbeg + ph];
        const long long off = (long long)row * rb;
        cp16(kst + st + 4096 * e, i_k + off, 16u);
        cp16(vst + st + 4096 * e, i_v + off, ok ? 16u : 0u);
      }
    }
    cp_commit();
  };
#pragma unroll
#ifndef DFV9_LSEB
#define DFV9_LSEB 1        // lse records part-major (16-B stores per warpgroup) instead of [row][part] scattered 4-B
#endif
#ifndef DFV9_ONEBAR
#define DFV9_ONEBAR 1      // one fence + barrier per step (start of step: tile j + 1 and V^T(j))
#endif
#ifndef LAZY_FORCE
#define LAZY_FORCE 0
#endif
#ifndef DFV9_TUNC
#define DFV9_TUNC 1        // unconditional transpose in the step (lets ptxas interleave it with the softmax)
#endif
#ifndef DFV9_RUNC
#define DFV9_RUNC 1        // unconditional O rescale in the step (no block boundary): L2-res -0.1us
#endif
#ifndef DFV9_LAZY
#define DFV9_LAZY 0        // lazy row max (recompute only when a code would overflow E4M3): slower here, see NOTES
#endif
#ifndef DFV9_STEPPROF
#define DFV9_STEPPROF 0    // PROF builds: per-step clock64 stamps (warp 0 of each warpgroup, steps 0..11)
#endif
#ifndef DFV9_ISS
#define DFV9_ISS 0         // where a step issues its tile's copies: 0 after the barrier, 1 before PV, 2 after PV,
#endif                     // 3 after the softmax, 4 after the transpose
#ifndef DFV9_PRE
#define DFV9_PRE 2         // tiles issued before the q / new-key prep (the rest after it)
#endif
#pragma unroll
  for (int j = 0; j < DFV9_PRE; j++) issue(j);
  STAMP(8);

  // q -> RMS-normalized E4M3 rows of s_q (row 8 * token + head, bytes 64 * kv head + dim)
#pragma unroll
  for (int r = 0; r < NQR; r++) {
    const int qR = (tid + NT * r) >> 2;
    float x[16];
    const uint32_t w8[8] = {qraw[r][0].x, qraw[r][0].y, qraw[r][0].z, qraw[r][0].w, qraw[r][1].x, qraw[r][1].y, qraw[r][1].z, qraw[r][1].w};
#pragma unroll
    for (int i = 0; i < 8; i++) { x[2 * i] = bflo(w8[i]); x[2 * i + 1] = bfhi(w8[i]); }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(VFULL, ss, 1);
    ss += __shfl_xor_sync(VFULL, ss, 2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    uint4 w;
    w.x = pack4_e4m3(x[0] * rs, x[1] * rs, x[2] * rs, x[3] * rs);
    w.y = pack4_e4m3(x[4] * rs, x[5] * rs, x[6] * rs, x[7] * rs);
    w.z = pack4_e4m3(x[8] * rs, x[9] * rs, x[10] * rs, x[11] * rs);
    w.w = pack4_e4m3(x[12] * rs, x[13] * rs, x[14] * rs, x[15] * rs);
    const int hl = qR & 15, m = 8 * (qR >> 4) + (hl & 7), kvh = hl >> 3;
    sts128(sb + OFF_Q + swz(m, 4 * kvh + qq), w);
  }
  STAMP(22);
  // new K (RMS-normalized / k_scale) and V (/ v_scale) -> E4M3 rows of the new-key tile, and into the cache
  if (has_new && tid < 128) {
    float x[16];
    const uint32_t w8[8] = {nraw0.x, nraw0.y, nraw0.z, nraw0.w, nraw1.x, nraw1.y, nraw1.z, nraw1.w};
#pragma unroll
    for (int i = 0; i < 8; i++) { x[2 * i] = bflo(w8[i]); x[2 * i + 1] = bfhi(w8[i]); }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += x[i] * x[i];
    ss += __shfl_xor_sync(VFULL, ss, 1);
    ss += __shfl_xor_sync(VFULL, ss, 2);
    const float rs = nkind ? __frcp_rn(vscale) : rsqrtf(ss * (1.f / 64.f) + p.eps) * __frcp_rn(kscale);
    uint4 w;
    w.x = pack4_e4m3(x[0] * rs, x[1] * rs, x[2] * rs, x[3] * rs);
    w.y = pack4_e4m3(x[4] * rs, x[5] * rs, x[6] * rs, x[7] * rs);
    w.z = pack4_e4m3(x[8] * rs, x[9] * rs, x[10] * rs, x[11] * rs);
    w.w = pack4_e4m3(x[12] * rs, x[13] * rs, x[14] * rs, x[15] * rs);
    sts128(sb + (nkind ? OFF_NV : OFF_NK) + swz(nj, 4 * nkh + qq), w);
    uint8_t* dg = (nkind ? p.v_cache : p.k_cache) + crow * rb + hp * 128 + nkh * 64 + 16 * qq;
    *reinterpret_cast<uint4*>(dg) = w;
  }
  STAMP(23);
#pragma unroll
  for (int j = DFV9_PRE; j < NS - 1; j++) issue(j);
  STAMP(9);
  fence_async();
  __syncthreads();   // s_q, the new-key tile, the ones rows

  // ---- main loop (warpgroup (pair, head)): QK(j+1) and PV(j) in flight together, softmax(j+1) overlaps PV(j)
  float o[36];   // O (64 columns) | row sums of P (columns 64..71 from the ones rows): l_a = o[32], l_b = o[34]
#pragma unroll
  for (int i = 0; i < 36; i++) o[i] = 0.f;
  float m_a = -1e30f, m_b = -1e30f, ala = 1.f, alb = 1.f;   // rows a = token 2 wq, b = token 2 wq + 1 (head g)
  uint32_t oa2 = 0x77537753u, ob2 = 0x77537753u;   // code offsets 1400 - 8 m (f16 30000 until the first max)
  uint32_t sA[16], sB[16];   // f16 scores, ping-pong: the tile in softmax / the next tile (QK in flight)
  uint32_t pa[2][4], pb[2][4];
#pragma unroll
  for (int kk = 0; kk < 2; kk++)
#pragma unroll
    for (int i = 0; i < 4; i++) pa[kk][i] = pb[kk][i] = 0u;
  const float sl2 = p.sc_log2 * kscale;
  const uint32_t sl8h = h2pack(8.f * sl2, 8.f * sl2);
  const uint64_t qd = desc128(sb + OFF_Q) + (uint64_t)(4 * h);
  const uint64_t kdr = desc128(kst) + (uint64_t)(4 * h), kdn = desc128(sb + OFF_NK) + (uint64_t)(4 * h);
  const uint32_t vt0 = sb + OFF_VT + NVT * pr * VTB;
  auto vtbuf = [&](int j) { return (j == nloc - 1) ? 4 : (j & 3); };   // V^T buffer of local tile j
  const uint64_t vtd = desc128(vt0) + (uint64_t)(4 * h);
  const uint32_t sel_a = (g < 4) ? 0x6420u : 0x7531u, sel_b = sel_a ^ 0x1111u;
  const int na = 2 * g + (g >= 4 ? 1 : 0), nb = na ^ 1;
  const int si = 2 * h + (wq & 1), cb = 2 * (wq >> 1);
  const uint32_t st_a0 = na * 128 + (((2 * si) ^ (na & 7)) << 4) + 4 * q4 + cb * 2048;
  const uint32_t st_b0 = nb * 128 + (((2 * si) ^ (nb & 7)) << 4) + 4 * q4 + cb * 2048;
  const uint32_t st_a1 = na * 128 + (((2 * si + 1) ^ (na & 7)) << 4) + 4 * q4 + cb * 2048;
  const uint32_t st_b1 = nb * 128 + (((2 * si + 1) ^ (nb & 7)) << 4) + 4 * q4 + cb * 2048;
  uint32_t ld_off[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) ld_off[j] = (32 * (wq & 1) + lane) * 128 + (((4 * h + cb + j) ^ (lane & 7)) << 4);

  auto wait_tile = [&]() {   // the pair's next local tile is in (every thread's copies, then the pair barrier)
    cp_wait<NS - 2>();
    fence_async();
    bar_sync(1 + pr, 256);
  };
  // descriptors of the wgmmas in flight: defined before their wgmma.fence and kept live until the wait that retires
  // them (ptxas serializes wgmmas whose input registers are (re)defined inside the pipeline stage: C7513)
  uint64_t qd0 = qd, qd1 = qd + 2;
  asm volatile("" : "+l"(qd0), "+l"(qd1));
  uint64_t kc0 = 0, kc1 = 0, vc0 = 0, vc1 = 0;
  auto set_kd = [&](int j) {
    kc0 = (j < nf) ? kdn : kdr + (uint64_t)((((j - nf) & (NS - 1)) * TILE) >> 4);
    kc1 = kc0 + 2;
    asm volatile("" : "+l"(kc0), "+l"(kc1));   // materialized here, not sunk between the wgmmas
  };
  auto set_vd = [&](int j) {
    vc0 = vtd + (uint64_t)(((vtbuf(j) * VTB)) >> 4);
    vc1 = vc0 + 2;
    asm volatile("" : "+l"(vc0), "+l"(vc1));
  };
  auto keep_live = [&]() {
    asm volatile("" :: "l"(kc0), "l"(kc1), "l"(vc0), "l"(vc1), "l"(qd0), "l"(qd1));
    asm volatile("" :: "r"(pa[0][0]), "r"(pa[0][1]), "r"(pa[0][2]), "r"(pa[0][3]),
                       "r"(pa[1][0]), "r"(pa[1][1]), "r"(pa[1][2]), "r"(pa[1][3]));
  };
  auto transpose = [&](int j) {   // V of local tile j (this head's half) -> V^T buffer j & 1
    const uint32_t vs = (j < nf) ? (sb + OFF_NV) : (vst + ((j - nf) & (NS - 1)) * TILE);
    const uint32_t vt = vt0 + vtbuf(j) * VTB;
    uint32_t r[2][4];
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) ldsm4t(vs + ld_off[jj], r[jj][0], r[jj][1], r[jj][2], r[jj][3]);
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      sts32(vt + st_a0 + jj * 2048, prmt(r[jj][0], r[jj][1], sel_a));
      sts32(vt + st_b0 + jj * 2048, prmt(r[jj][0], r[jj][1], sel_b));
      sts32(vt + st_a1 + jj * 2048, prmt(r[jj][2], r[jj][3], sel_a));
      sts32(vt + st_b1 + jj * 2048, prmt(r[jj][2], r[jj][3], sel_b));
    }
  };
  // online softmax of the scores in sc (masked: columns past lim_a / lim_b are -inf); P -> E4M3 codes in pb
  auto softmax = [&](const uint32_t (&sc)[16], bool masked, int lim_a, int lim_b) {
    uint32_t sv[16];   // masked copy: the QK accumulators are never redefined by non-wgmma code (ptxas C7513)
#pragma unroll
    for (int i = 0; i < 16; ++i) sv[i] = sc[i];
    if (masked) {
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          const int lim = e2 ? lim_b : lim_a, col = 8 * jj + 2 * q4;
          const uint32_t km = (col <= lim ? 0x0000ffffu : 0u) | (col + 1 <= lim ? 0xffff0000u : 0u);
          sv[2 * jj + e2] = (sv[2 * jj + e2] & km) | (0xfc00fc00u & ~km);
        }
    }
#if DFV9_LAZY
    // lazy row max (att-3): codes with the current offsets; only if some code would pass 126 (E4M3 448, the largest
    // finite) in this warp, i.e. a score above the running max + 6/8, the max is recomputed (shuffles, alpha, offsets)
    uint32_t tc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) tc[i] = hfma2(sv[i], sl8h, (i & 1) ? ob2 : oa2);
    const uint32_t tm = hmax2(hmax2(hmax2(hmax2(tc[0], tc[1]), hmax2(tc[2], tc[3])), hmax2(hmax2(tc[4], tc[5]), hmax2(tc[6], tc[7]))),
                              hmax2(hmax2(hmax2(tc[8], tc[9]), hmax2(tc[10], tc[11])), hmax2(hmax2(tc[12], tc[13]), hmax2(tc[14], tc[15]))));
#if LAZY_FORCE == 1
    const bool ovf = true;
#elif LAZY_FORCE == 2
    const bool ovf = false;
#else
    const bool ovf = fmaxf(hlo(tm), hhi(tm)) > 1406.f;
#endif
    ala = 1.f; alb = 1.f;
    if (__any_sync(VFULL, ovf)) {
#endif
    const uint32_t xa = hmax2(hmax2(hmax2(sv[0], sv[2]), hmax2(sv[4], sv[6])), hmax2(hmax2(sv[8], sv[10]), hmax2(sv[12], sv[14])));
    const uint32_t xb = hmax2(hmax2(hmax2(sv[1], sv[3]), hmax2(sv[5], sv[7])), hmax2(hmax2(sv[9], sv[11]), hmax2(sv[13], sv[15])));
    uint32_t mm = hmax2(__byte_perm(xa, xb, 0x5410), __byte_perm(xa, xb, 0x7632));   // (row a max, row b max)
    mm = hmax2(mm, __shfl_xor_sync(VFULL, mm, 1));
    mm = hmax2(mm, __shfl_xor_sync(VFULL, mm, 2));
    // P = 2^(x sl2 - m + 8) as E4M3 codes: code = round(8 (x sl2 - m) + 120) by one fma.rn.f16x2 into [1280, 1400]
    // (unit f16 spacing there: the low byte of 1280 + code is the code), clamped at 1280 (code 0); the running max
    // stays on a 1/8 grid so the offset 1400 - 8 m is exact and alpha matches the codes exactly (att-4, att-5)
    const float mna = fmaxf(m_a, ceilf(hlo(mm) * sl2 * 8.f) * 0.125f), mnb = fmaxf(m_b, ceilf(hhi(mm) * sl2 * 8.f) * 0.125f);
    ala = ex2f(m_a - mna); alb = ex2f(m_b - mnb);
    m_a = mna; m_b = mnb;
    const float oa = fminf(1400.f - 8.f * mna, 30000.f), ob = fminf(1400.f - 8.f * mnb, 30000.f);
#if DFV9_LAZY
    oa2 = h2pack(oa, oa); ob2 = h2pack(ob, ob);
#pragma unroll
    for (int i = 0; i < 16; ++i) tc[i] = hfma2(sv[i], sl8h, (i & 1) ? ob2 : oa2);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) tc[i] = hmax2(tc[i], 0x65006500u);
#else
    oa2 = h2pack(oa, oa); ob2 = h2pack(ob, ob);
    uint32_t tc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) tc[i] = hmax2(hfma2(sv[i], sl8h, (i & 1) ? ob2 : oa2), 0x65006500u);
#endif
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      pb[kk][0] = __byte_perm(tc[8 * kk], tc[8 * kk + 2], 0x6420);
      pb[kk][1] = __byte_perm(tc[8 * kk + 1], tc[8 * kk + 3], 0x6420);
      pb[kk][2] = __byte_perm(tc[8 * kk + 4], tc[8 * kk + 6], 0x6420);
      pb[kk][3] = __byte_perm(tc[8 * kk + 5], tc[8 * kk + 7], 0x6420);
    }
  };
  auto rescale = [&]() {
#pragma unroll
    for (int j = 0; j < 9; ++j) { o[4 * j] *= ala; o[4 * j + 1] *= ala; o[4 * j + 2] *= alb; o[4 * j + 3] *= alb; }
  };
  auto copy_p = [&]() {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int i = 0; i < 4; ++i) pa[kk][i] = pb[kk][i];
  };
  // step j (att-1's vl43 schedule): QK(j + 1) -> sn and PV(j - 1) run on the tensor cores during the transpose of
  // V(j + 1) and softmax(j) (scores sc); ONE wait retires both (retiring only one with wait_group 1 serializes the
  // wgmmas); then O rescale, P(j), PV(j). The last step's QK reads a stale stage and is discarded: every step issues
  // the same wgmmas.
  uint32_t keep = 0;
  auto issue_qk = [&](int j, uint32_t (&sn)[16]) {
    set_kd(j);
    reg_fence_u<16>(sn);
    wg_fence();
    wgmma_ss_hi<0>(sn, qd0, kc0);
    wgmma_ss_hi<1>(sn, qd1, kc1);
    wg_commit();
  };
  auto issue_pv = [&](int j) {
    set_vd(j);
    reg_fence<36>(o);
    reg_fence_u<8>(&pa[0][0]);
    wg_fence();
    wgmma_rs72(o, pa[0], vc0);
    wgmma_rs72(o, pa[1], vc1);
    wg_commit();
  };
  auto retire = [&](float dep, uint32_t (&sn)[16]) {   // keep-alive reads depend on the softmax: the wait stays after it
    wg_wait<0>();
    reg_fence<36>(o);
    reg_fence_u<16>(sn);
    uint32_t k2 = __float_as_uint(dep);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) k2 ^= (pa[kk][0] ^ pa[kk][1]) ^ (pa[kk][2] ^ pa[kk][3]);
    keep ^= k2;
    keep_live();
    reg_fence_u<8>(&pa[0][0]);
  };
  // step j: scores of tile j in sc, QK(j + 1) -> sn (ping-pong, no copies)
#if DFV9_STEPPROF
#define SSTAMP(k) do { if (PROF && (tid & 127) == 0 && j < 12) p.prof[24 * gridDim.x + blockIdx.x * 192 + (tid >> 7) * 96 + j * 8 + (k)] = clock64() - C0; } while (0)
#else
#define SSTAMP(k) do { } while (0)
#endif
  auto step = [&](int j, uint32_t (&sc)[16], uint32_t (&sn)[16], bool masked, int lim_a, int lim_b) {
    SSTAMP(0);
    wait_tile();                        // tile j + 1 (nothing past the end: empty groups)
    SSTAMP(1);
    if (DFV9_ISS == 0) issue(j + NS);   // into the stage of tile j (QK(j) retired, V(j) transposed in step j - 1)
    SSTAMP(2);
    issue_qk(j + 1, sn);
    SSTAMP(3);
#if DFV9_TUNC
    transpose(j + 1);                   // unconditional (one basic block with the softmax; past the end it writes an idle
                                        // V^T buffer from a stale stage, never read)
#else
    if (j + 1 < nloc) transpose(j + 1); // V^T buffer (j + 1) % 3: its last reader PV(j - 2) retired in step j - 1
#endif
    SSTAMP(4);
    if (DFV9_ISS == 4) issue(j + NS);
    softmax(sc, masked, lim_a, lim_b);
    SSTAMP(5);
    if (DFV9_ISS == 3) issue(j + NS);
    retire(m_a + m_b, sn);
    SSTAMP(6);
#if DFV9_RUNC
    rescale();                          // unconditional (no block boundary; the max grows in most steps anyway)
#else
    if (__any_sync(VFULL, ala != 1.f || alb != 1.f)) rescale();   // a row max grew in this warp
#endif
    copy_p();
    if (DFV9_ISS == 1) issue(j + NS);
#if !DFV9_ONEBAR
    fence_async();
    bar_sync(3 + wg, 128);              // V^T(j + 1) of this head is complete
#endif
    issue_pv(j);   // V^T(j): written in step j - 1, made visible by this step's start-of-step fence + barrier
    if (DFV9_ISS == 2) issue(j + NS);
    SSTAMP(7);
  };

  STAMP(2);
  if (nloc > 0) {
    issue(NS - 1);
    cp_wait<NS - 1>();
    fence_async();
    bar_sync(1 + pr, 256);              // tile 0
    issue_qk(0, sA);
    transpose(0);
    wg_wait<0>();
    reg_fence_u<16>(sA);
    keep_live();
#if !DFV9_ONEBAR
    fence_async();
    bar_sync(3 + wg, 128);              // V^T(0)
#endif
    STAMP(3);
  }
#if (DFV9_CL2 && DFV9_NPAIR == 2) || DFV9_CP
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // done with the new-key tile buffers
#endif
  if (nloc > 0) {
    // first tile (new keys or a partial range: masked), unmasked pairs, the tail peeled (the last tile masked)
    // only the new-key tile needs a score mask; a partial last tile is masked by data (duplicate K rows, zero V
    // rows, zero ones-row entries in its V^T buffer)
    if (nf) step(0, sA, sB, true, 2 * wq, 2 * wq + 1);   // the new-key tile: key k for tokens >= k
    else step(0, sA, sB, false, 0, 0);
    int j = 1;
    for (; j + 1 < nloc; j += 2) {
      step(j, sB, sA, false, 0, 0);
      step(j + 1, sA, sB, false, 0, 0);
    }
    if (j < nloc) step(j, sB, sA, false, 0, 0);
    wg_wait<0>();
    reg_fence<36>(o);
    keep_live();
  }
  if (keep == 0x9e3779b9u) s_wm[0] = (float)keep;   // practically never; keeps the reads alive
  STAMP(4);

#if DFV9_CL2 && DFV9_NPAIR == 2
  // ---- partial rows (R = 16 * token + 8 * kv head + head). Cluster rank r owns tokens 4 r .. 4 r + 3 (64 rows,
  // owner-local row 16 * local token + head). Every warpgroup sends its normalized f16 rows and lse to the owner of
  // its tokens (DSMEM for the peer; own pairs land in their drained K rings, the peer's in the new-key tile buffers,
  // free since tile 0), one cluster barrier, then the owner merges the 4 sources and writes f16 chunks out
  // ([unit][row][cluster part]).
  {
    uint32_t rank;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    const float la = o[32], lb = o[34];
    const float ia = la > 0.f ? __frcp_rn(la) : 0.f, ib = lb > 0.f ? __frcp_rn(lb) : 0.f;
    const float lsa = la > 0.f ? m_a + __log2f(la) - 8.f : NEG_INF, lsb = lb > 0.f ? m_b + __log2f(lb) - 8.f : NEG_INF;
    const uint32_t ro = (uint32_t)(wq >> 1);              // owner rank of this warp's rows (tokens 2 wq, 2 wq + 1)
    const int orla = 16 * (2 * (wq & 1)) + 8 * h + g, orlb = orla + 16;
    const int slot = (ro != rank ? 2 : 0) + pr;          // source slot at the owner
    const uint32_t region = slot < 2 ? sb + OFF_K + slot * NS * TILE : sb + OFF_NK + (slot - 2) * 8192;
    bar_sync(1 + pr, 256);                                // the pair is out of its ring (own-source region)
    STAMP(15);
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the peer is past its new-key tile
    uint32_t ra_, rb_, rl_;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra_) : "r"(region + orla * 128 + 4 * q4), "r"(ro));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb_) : "r"(region + orlb * 128 + 4 * q4), "r"(ro));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rl_) : "r"(smem_u32(&s_lse4[slot][orla])), "r"(ro));
#pragma unroll
    for (int n = 0; n < 8; n++) {
      asm volatile("st.shared::cluster.b32 [%0], %1;" :: "r"(ra_ + ((n ^ g) << 4)), "r"(h2pack(o[4 * n] * ia, o[4 * n + 1] * ia)));
      asm volatile("st.shared::cluster.b32 [%0], %1;" :: "r"(rb_ + ((n ^ g) << 4)), "r"(h2pack(o[4 * n + 2] * ib, o[4 * n + 3] * ib)));
    }
    if (q4 == 0) {
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rl_), "f"(lsa));
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rl_ + 64), "f"(lsb));
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    STAMP(10);
    const int GC = G >> 1, cl = c >> 1;
    const int orl = tid >> 3, ch = tid & 7;
    const int R = 16 * (4 * (int)rank + (orl >> 4)) + (orl & 15);
    float lv[4];
    uint4 xv[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t rg = k < 2 ? sb + OFF_K + k * NS * TILE : sb + OFF_NK + (k - 2) * 8192;
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(xv[k].x), "=r"(xv[k].y), "=r"(xv[k].z), "=r"(xv[k].w)
                   : "r"(rg + orl * 128 + ((ch ^ (orl & 7)) << 4)));
      lv[k] = s_lse4[k][orl];
    }
    const float M = fmaxf(fmaxf(lv[0], lv[1]), fmaxf(lv[2], lv[3]));
    float wv[4], W = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) { wv[k] = (lv[k] == NEG_INF) ? 0.f : ex2f(lv[k] - M); W += wv[k]; }
    const float iw = W > 0.f ? __frcp_rn(W) : 0.f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float f = wv[k] * iw;
      const uint32_t w4[4] = {xv[k].x, xv[k].y, xv[k].z, xv[k].w};
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&w4[e]));
        acc[2 * e] += f * fv.x; acc[2 * e + 1] += f * fv.y;
      }
    }
    const uint4 hv = make_uint4(h2pack(acc[0], acc[1]), h2pack(acc[2], acc[3]), h2pack(acc[4], acc[5]), h2pack(acc[6], acc[7]));
    const long long slotg = ((long long)v * 128 + R) * GC + cl;
    if (!(DFV9_ABL & 1)) __stcg(reinterpret_cast<uint4*>(p.part_o + slotg * 64) + ch, hv);
    if (ch == 0) __stcg(p.part_lse + slotg, W > 0.f ? M + __log2f(W) : NEG_INF);
  }
  STAMP(13);
  __syncthreads();
#elif DFV9_CP
  // ---- 2-CTA cluster pre-merge (att-3): rank r owns tokens 4 r .. 4 r + 3 = warps 2 r, 2 r + 1 of each warpgroup.
  // The other two warps push their normalized f16 rows + lse to the peer with st.async (complete_tx on its mbarrier)
  // into its new-key tile buffers (free since its prologue: split cluster barrier); the owner warps merge own + peer
  // in registers and write the cluster's partial of their rows (part = cluster, G / 2 parts per row).
  {
    uint32_t rank;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    const float la = o[32], lb = o[34];
    const float ia = la > 0.f ? __frcp_rn(la) : 0.f, ib = lb > 0.f ? __frcp_rn(lb) : 0.f;
    const float lsa = la > 0.f ? m_a + __log2f(la) - 8.f : NEG_INF, lsb = lb > 0.f ? m_b + __log2f(lb) - 8.f : NEG_INF;
    uint32_t wv[16];   // wv[2 n] = row a dims 8 n + 2 q4 (+1), wv[2 n + 1] = row b
#pragma unroll
    for (int n = 0; n < 8; n++) {
      wv[2 * n] = h2pack(o[4 * n] * ia, o[4 * n + 1] * ia);
      wv[2 * n + 1] = h2pack(o[4 * n + 2] * ib, o[4 * n + 3] * ib);
    }
    const bool own = (uint32_t)(wq >> 1) == rank;
    const uint32_t slot = sb + OFF_NK + ((h * 2 + (wq & 1)) * 18 * 32 + lane) * 4;   // [head][warp & 1][word][lane]
    const uint32_t rbar = smem_u32(&s_rbar);
    STAMP(15);
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the peer's buffers are free, its mbarrier is set
    if (!own) {
      uint32_t ra, rm;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(slot), "r"(rank ^ 1u));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rm) : "r"(rbar), "r"(rank ^ 1u));
#pragma unroll
      for (int k = 0; k < 16; k++)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                     :: "r"(ra + k * 128), "r"(wv[k]), "r"(rm) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                   :: "r"(ra + 16 * 128), "r"(__float_as_uint(lsa)), "r"(rm) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                   :: "r"(ra + 17 * 128), "r"(__float_as_uint(lsb)), "r"(rm) : "memory");
    } else {
      {
        uint32_t done = 0;
        while (!done)
          asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}\n"
                       : "=r"(done) : "r"(rbar) : "memory");
      }
      uint32_t pw[16];
#pragma unroll
      for (int k = 0; k < 16; k++) asm volatile("ld.shared.b32 %0, [%1];" : "=r"(pw[k]) : "r"(slot + k * 128));
      float pla, plb;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(pla) : "r"(slot + 16 * 128));
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(plb) : "r"(slot + 17 * 128));
      const float Ma = fmaxf(lsa, pla), Mb = fmaxf(lsb, plb);
      const float w0a = (lsa == NEG_INF) ? 0.f : ex2f(lsa - Ma), w1a = (pla == NEG_INF) ? 0.f : ex2f(pla - Ma);
      const float w0b = (lsb == NEG_INF) ? 0.f : ex2f(lsb - Mb), w1b = (plb == NEG_INF) ? 0.f : ex2f(plb - Mb);
      const float Wa = w0a + w1a, Wb = w0b + w1b;
      const float ra_ = Wa > 0.f ? __frcp_rn(Wa) : 0.f, rb_ = Wb > 0.f ? __frcp_rn(Wb) : 0.f;
      const float f0a = w0a * ra_, f1a = w1a * ra_, f0b = w0b * rb_, f1b = w1b * rb_;
      // staging: the warpgroup's 32 owned rows (owned local row ol = local row - 32 rank; ol & 7 = g)
      const uint32_t stg = sb + OFF_K + h * 4096;
      float* s_sl = reinterpret_cast<float*>(smem + OFF_V) + h * 32;
      const int ola = 16 * (wq & 1) + g, olb = ola + 8;
#pragma unroll
      for (int n = 0; n < 8; n++) {
        const uint32_t xa = wv[2 * n], pa_ = pw[2 * n], xb = wv[2 * n + 1], pb_ = pw[2 * n + 1];
        sts32(stg + ola * 128 + ((n ^ g) << 4) + 4 * q4,
              h2pack(f0a * hlo(xa) + f1a * hlo(pa_), f0a * hhi(xa) + f1a * hhi(pa_)));
        sts32(stg + olb * 128 + ((n ^ g) << 4) + 4 * q4,
              h2pack(f0b * hlo(xb) + f1b * hlo(pb_), f0b * hhi(xb) + f1b * hhi(pb_)));
      }
      if (q4 == 0) {
        s_sl[ola] = Wa > 0.f ? Ma + __log2f(Wa) : NEG_INF;
        s_sl[olb] = Wb > 0.f ? Mb + __log2f(Wb) : NEG_INF;
      }
      bar_sync(3 + wg, 64);   // the warpgroup's two owner warps
      STAMP(10);
      const int GC = G >> 1, cl = c >> 1;
      const int ot = (wq & 1) * 32 + lane;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int it = ot + 64 * k, ol = it >> 3, ch = it & 7;
        const int lr = 32 * (int)rank + ol;                  // warpgroup-local row 8 * token + head
        const int R = 16 * (lr >> 3) + 8 * h + (lr & 7);
        uint4 hv;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(hv.x), "=r"(hv.y), "=r"(hv.z), "=r"(hv.w)
                     : "r"(stg + ol * 128 + ((ch ^ (ol & 7)) << 4)));
        __stcg(reinterpret_cast<uint4*>(p.part_o + (((long long)v * 128 + R) * GC + cl) * 64) + ch, hv);
      }
      // lse part-major: [unit][cluster][kv head][64 local rows], this rank's 32 rows = one 128-B block
      if (ot < 8)
        __stcg(reinterpret_cast<float4*>(p.part_lse + ((long long)v * GC + cl) * 128 + 64 * h + 32 * rank) + ot,
               *reinterpret_cast<const float4*>(s_sl + 4 * ot));
    }
  }
  STAMP(13);
  __syncthreads();
#elif DFV9_P2 || DFV9_NPAIR == 1
  // ---- partial rows (R = 16 * token + 8 * kv head + head): each warpgroup writes its 64 rows as one partial
  // (part 2 c + pair) through a 128B-swizzled f16 staging tile (local row 8 * token + head), 16-byte chunks out
  {
    const float la = o[32], lb = o[34];
    const float ia = la > 0.f ? __frcp_rn(la) : 0.f, ib = lb > 0.f ? __frcp_rn(lb) : 0.f;
    const uint32_t stg = sb + OFF_K + pr * NS * TILE + h * 8192;   // [64 local rows][128 B] over the pair's own ring
    float* s_sl = reinterpret_cast<float*>(smem + OFF_V + pr * NS * TILE) + h * 64;
    const int wt = tid & 127;
    const int ra = 16 * wq + g, rbl = ra + 8;               // local rows of tokens 2 wq, 2 wq + 1
    bar_sync(1 + pr, 256);   // both warpgroups of the pair are out of its ring
    STAMP(15);
#pragma unroll
    for (int n = 0; n < 8; n++) {
      sts32(stg + ra * 128 + ((n ^ g) << 4) + 4 * q4, h2pack(o[4 * n] * ia, o[4 * n + 1] * ia));
      sts32(stg + rbl * 128 + ((n ^ g) << 4) + 4 * q4, h2pack(o[4 * n + 2] * ib, o[4 * n + 3] * ib));
    }
    if (q4 == 0) {   // p was 2^(x - m + 8): lse = m + log2(l) - 8
      s_sl[ra] = la > 0.f ? m_a + __log2f(la) - 8.f : NEG_INF;
      s_sl[rbl] = lb > 0.f ? m_b + __log2f(lb) - 8.f : NEG_INF;
    }
    bar_sync(3 + wg, 128);
    STAMP(10);
    const int G2 = G * PPC;
    const long long rowbase = (long long)v * 128 * G2 + PPC * c + pr;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int it = wt + 128 * k, rl = it >> 3, ch = it & 7;
      const int R = 16 * (rl >> 3) + 8 * h + (rl & 7);
      uint4 hv;
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(hv.x), "=r"(hv.y), "=r"(hv.z), "=r"(hv.w)
                   : "r"(stg + rl * 128 + ((ch ^ (rl & 7)) << 4)));
      if (!(DFV9_ABL & 1)) __stcg(reinterpret_cast<uint4*>(p.part_o + (rowbase + (long long)R * G2) * 64) + ch, hv);
#if !DFV9_LSEB
      if (ch == 0) __stcg(p.part_lse + rowbase + (long long)R * G2, s_sl[rl]);
#endif
    }
#if DFV9_LSEB
    // lse records part-major: [unit][part][kv head][64 local rows] (one 256-B block per warpgroup, 16-B stores)
    if (wt < 16)
      __stcg(reinterpret_cast<float4*>(p.part_lse + ((long long)v * G2 + PPC * c + pr) * 128 + 64 * h) + wt,
             *reinterpret_cast<const float4*>(s_sl + 4 * wt));
#endif
  }
  STAMP(13);
  __syncthreads();
#else
  // ---- partial rows (R = 16 * token + 8 * kv head + head). Pair 1 hands its O / l (f16 pairs, register layout) and
  // lse to pair 0 through shared memory (word k of warpgroup thread t at [h][k][t]: conflict-free); pair 0 merges and
  // writes f16 rows into a 128B-swizzled staging tile; then every thread sends 16-byte chunks ([unit][row][part]).
  const float la = o[32], lb = o[34];
  const float lsa = la > 0.f ? m_a + __log2f(la) - 8.f : NEG_INF, lsb = lb > 0.f ? m_b + __log2f(lb) - 8.f : NEG_INF;
  const float ia = la > 0.f ? __frcp_rn(la) : 0.f, ib = lb > 0.f ? __frcp_rn(lb) : 0.f;
  uint32_t* s_x = reinterpret_cast<uint32_t*>(smem + OFF_K);        // [2 heads][18 words][128 threads]
  float* s_xl = reinterpret_cast<float*>(s_x);
  uint8_t* s_st = smem + OFF_V;                                     // [128 rows][128 B], chunk n ^ (row & 7)
  float* s_sl = reinterpret_cast<float*>(smem + OFF_V + 128 * 128); // [128 rows]
  const int wt = tid & 127;
  const int Ra = 16 * (2 * wq) + 8 * h + g, Rb = Ra + 16;
  __syncthreads();   // every warpgroup is out of the ring
  STAMP(15);
#pragma unroll 1
  for (int rep = 0; rep < ((DFV9_ABL & 4) ? 2 : 1); rep++) {
  if (pr == 1) {
    uint32_t* dx = s_x + h * 18 * 128 + wt;
#pragma unroll
    for (int n = 0; n < 8; n++) {
      dx[(2 * n) * 128] = h2pack(o[4 * n] * ia, o[4 * n + 1] * ia);
      dx[(2 * n + 1) * 128] = h2pack(o[4 * n + 2] * ib, o[4 * n + 3] * ib);
    }
    s_xl[h * 18 * 128 + 16 * 128 + wt] = lsa;
    s_xl[h * 18 * 128 + 17 * 128 + wt] = lsb;
  }
  __syncthreads();
  if (rep == 0) STAMP(16);
  if (pr == 0) {
    const uint32_t* dx = s_x + h * 18 * 128 + wt;
    const float l1a = s_xl[h * 18 * 128 + 16 * 128 + wt], l1b = s_xl[h * 18 * 128 + 17 * 128 + wt];
    const float Ma = fmaxf(lsa, l1a), Mb = fmaxf(lsb, l1b);
    const float w0a = (lsa == NEG_INF) ? 0.f : ex2f(lsa - Ma), w1a = (l1a == NEG_INF) ? 0.f : ex2f(l1a - Ma);
    const float w0b = (lsb == NEG_INF) ? 0.f : ex2f(lsb - Mb), w1b = (l1b == NEG_INF) ? 0.f : ex2f(l1b - Mb);
    const float Wa = w0a + w1a, Wb = w0b + w1b;
    const float ra = Wa > 0.f ? __frcp_rn(Wa) : 0.f, rbb = Wb > 0.f ? __frcp_rn(Wb) : 0.f;
    const float f0a = w0a * ia * ra, f1a = w1a * ra, f0b = w0b * ib * rbb, f1b = w1b * rbb;
    uint32_t xw[16];
#pragma unroll
    for (int k = 0; k < 16; k++) xw[k] = dx[k * 128];
    const uint32_t sta = smem_u32(s_st) + Ra * 128 + 4 * q4, stb = smem_u32(s_st) + Rb * 128 + 4 * q4;
#pragma unroll
    for (int n = 0; n < 8; n++) {
      const uint32_t xa1 = xw[2 * n], xb1 = xw[2 * n + 1];
      const uint32_t ya = h2pack(f0a * o[4 * n] + f1a * hlo(xa1), f0a * o[4 * n + 1] + f1a * hhi(xa1));
      const uint32_t yb = h2pack(f0b * o[4 * n + 2] + f1b * hlo(xb1), f0b * o[4 * n + 3] + f1b * hhi(xb1));
      sts32(sta + ((n ^ (Ra & 7)) << 4), ya);
      sts32(stb + ((n ^ (Rb & 7)) << 4), yb);
    }
    if (rep == 0) STAMP(17);
    if (q4 == 0) {
      s_sl[Ra] = Wa > 0.f ? Ma + __log2f(Wa) : NEG_INF;
      s_sl[Rb] = Wb > 0.f ? Mb + __log2f(Wb) : NEG_INF;
    }
  }
  __syncthreads();
  if (rep == 0) STAMP(9);
  }
  STAMP(10);
  {
    const long long rowbase = (long long)v * 128 * G + c;   // + R * G = this part's slot of row R
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const int it = tid + NT * k, R = it >> 3, ch = it & 7;
      const uint4 hv = *reinterpret_cast<const uint4*>(s_st + R * 128 + ((ch ^ (R & 7)) << 4));
      if (!(DFV9_ABL & 1)) __stcg(reinterpret_cast<uint4*>(p.part_o + (rowbase + (long long)R * G) * 64) + ch, hv);
      if (ch == 0) __stcg(p.part_lse + rowbase + (long long)R * G, s_sl[R]);
    }
  }
  STAMP(13);
  __syncthreads();
#endif
  STAMP(11);
  if (tid == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.counters + 2 * v) : "memory");
  STAMP(5);
  long long* pp = (PROF && p.prof != nullptr) ? p.prof + 24 * blockIdx.x : nullptr;
  if (!fin) {
    if (pp && tid == 0) { T[12] = nloc; T[14] = gtime() - T[0]; T[12] |= (clock64() - C0) << 20; for (int k = 0; k < 24; k++) pp[k] = T[k]; }
    return;
  }

  // ---- finalizer c (c < 128 <= G): row c; thread = 16-byte chunk (part = chunk >> 3, dims 8 (tid & 7) ..): each warp
  // merges its parts against its own max, one block barrier, warp 0 combines the warp sums. After tid 0's acquire and
  // the barrier, plain loads (ld.global.cg would be a strong load); the gate's sigmoid is ready before the spin.
  float sg0 = 0.f, sg1 = 0.f;
  if (tid < 32) { sg0 = __frcp_rn(1.f + __expf(-bflo(gate))); sg1 = __frcp_rn(1.f + __expf(-bfhi(gate))); }
  if (tid == 0) {
    const unsigned target = (unsigned)G * (gen + 1u);
    while ((int)(ld_acquire_u32(p.counters + 2 * v) - target) < 0) {}
    if (c == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.counters + 2 * v + 1) : "memory");
  }
  __syncthreads();
  STAMP(6);
  {
    const int R = c, tok = R >> 4, hl = R & 15;
    const int G2 = ((DFV9_CL2 && NPAIR == 2) || DFV9_CP) ? (G >> 1) : G * PPC;   // partials per row
    const long long rbase = ((long long)v * 128 + R) * G2;
    const uint4* srco = reinterpret_cast<const uint4*>(p.part_o + rbase * 64);
    const float* srcl = p.part_lse + rbase;
    // part-major lse: row R sits at kv head (R >> 3) & 1, local row 8 (R >> 4) + (R & 7)
    const float* srcb = p.part_lse + (long long)v * G2 * 128 + 64 * ((R >> 3) & 1) + 8 * (R >> 4) + (R & 7);
    uint4 x[CPT];
    float lk[CPT];
#pragma unroll
    for (int k = 0; k < CPT; k++) {
      const int it = tid + NT * k;
      if (it < 8 * G2) {
        x[k] = (DFV9_ABL & 2) ? make_uint4(0u, 0u, 0u, 0u) : srco[it];
#if DFV9_LSEB
        lk[k] = srcb[(it >> 3) * 128];
#else
        lk[k] = srcl[it >> 3];
#endif
      } else {
        x[k] = make_uint4(0u, 0u, 0u, 0u);
        lk[k] = NEG_INF;
      }
    }
    float mw = lk[0];
#pragma unroll
    for (int k = 1; k < CPT; k++) mw = fmaxf(mw, lk[k]);
    if (PROF) {
#pragma unroll
      for (int k = 0; k < CPT; k++) asm volatile("" :: "r"(x[k].x), "r"(x[k].y), "r"(x[k].z), "r"(x[k].w));
      STAMP(18);
    }
    mw = fmaxf(mw, __shfl_xor_sync(VFULL, mw, 8));   // lanes with the same lane >> 3 hold the same parts
    mw = fmaxf(mw, __shfl_xor_sync(VFULL, mw, 16));
    float acc8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};   // dims 8 (tid & 7) .. + 7
    float lw = 0.f;
#pragma unroll
    for (int k = 0; k < CPT; k++) {
      const float f = (lk[k] == NEG_INF) ? 0.f : ex2f(lk[k] - mw);
      lw += f;
      const uint32_t w4[4] = {x[k].x, x[k].y, x[k].z, x[k].w};
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&w4[e]));
        acc8[2 * e] += f * fv.x; acc8[2 * e + 1] += f * fv.y;
      }
    }
#pragma unroll
    for (int e = 0; e < 8; e++) {
      acc8[e] += __shfl_xor_sync(VFULL, acc8[e], 8);
      acc8[e] += __shfl_xor_sync(VFULL, acc8[e], 16);
    }
    lw += __shfl_xor_sync(VFULL, lw, 8);
    lw += __shfl_xor_sync(VFULL, lw, 16);   // lanes with the same (lane & 7) hold the warp's weight sum
    if (lane < 8) {
#pragma unroll
      for (int e = 0; e < 8; e++) s_acc[warp][8 * lane + e] = acc8[e];
    }
    if (lane == 0) { s_wm[warp] = mw; s_wl[warp] = lw; }
    STAMP(19);
    __syncthreads();
    STAMP(20);
    if (tid < 32) {
      float M = s_wm[0];
#pragma unroll
      for (int w = 1; w < NT / 32; w++) M = fmaxf(M, s_wm[w]);
      float L = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int w = 0; w < NT / 32; w++) {
        const float mwv = s_wm[w];
        const float f = (mwv == NEG_INF) ? 0.f : ex2f(mwv - M);
        L += f * s_wl[w];
        const float2 t2 = *reinterpret_cast<const float2*>(&s_acc[w][2 * lane]);
        a0 += f * t2.x; a1 += f * t2.y;
      }
      const float inv = (L > 0.f) ? vscale * __frcp_rn(L) : 0.f;
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
#pragma unroll
      for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(VFULL, ss, o2);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
      STAMP(21);
      *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * 8 + tok) * p.hq + 16 * hp + hl) * 64 + 2 * lane) =
          __floats2bfloat162_rn(a0 * rstd * sg0, a1 * rstd * sg1);
    }
  }
  STAMP(7);
  if (pp && tid == 0) { T[12] = nloc; T[14] = gtime() - T[0]; T[12] |= (clock64() - C0) << 20; for (int k = 0; k < 24; k++) pp[k] = T[k]; }
}

}  // namespace dfv9

// part_o / part_lse: units * 128 * G slots; counters: units * 2 (zeroed once; arrivals grow by G per call, the
// generation by one)
int64_t launch_dfv9(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
                    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                    torch::Tensor out, torch::Tensor part_o, torch::Tensor part_lse, torch::Tensor counters,
                    torch::Tensor prof, int64_t hq, int64_t hkv, int64_t G, int64_t chunk, double sc_log2, int64_t dry) {
  dfv9::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.part_o = reinterpret_cast<__half*>(part_o.data_ptr());
  p.part_lse = part_lse.data_ptr<float>();
  p.counters = reinterpret_cast<unsigned*>(counters.data_ptr<int>());
  p.prof = prof.numel() > 0 ? reinterpret_cast<long long*>(prof.data_ptr<int64_t>()) : nullptr;
  p.B = (int)seq_lens.size(0);
  p.NP = (int)(hkv / 2);
  p.hq = (int)hq;
  p.hkv = (int)hkv;
  p.max_pages = (int)page_table.size(1);
  p.row_elems = (int)qkv.stride(0);
  p.G = (int)G;
  p.chunk = (int)chunk;
  p.sc_log2 = (float)sc_log2;
  p.eps = 1e-5f;
  p.off32 = (k_cache.numel() < (1ll << 32) && v_cache.numel() < (1ll << 32)) ? 1 : 0;
  const int smem = 1024 + dfv9::OFF_PT + ((p.chunk + 8) & ~3) * 4;
  auto kern = dfv9::vf9_kernel<0>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  int nb = 0, dev = 0, sms = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  const int units0 = p.B * p.NP;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(units0 * p.G); cfg.blockDim = dim3(dfv9::NT); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = ((DFV9_CL2 && dfv9::NPAIR == 2) || DFV9_CP) ? 2 : 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  if ((DFV9_CL2 && dfv9::NPAIR == 2) || DFV9_CP) {
    int ncl = 0;
    if (cudaOccupancyMaxActiveClusters(&ncl, kern, &cfg) != cudaSuccess) { cudaGetLastError(); ncl = 0; }
    nb = 2 * ncl;
  } else {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, dfv9::NT, smem);
    nb *= sms;
  }
  if (dry) return (int64_t)nb;   // CTAs that fit at once
  const int units = p.B * p.NP;
  const int grid = units * p.G;
  TORCH_CHECK(smem <= 227 * 1024 && grid <= nb && p.G * dfv9::PPC * 8 <= dfv9::CPT * dfv9::NT * (DFV9_CP ? 2 : 1) && p.G <= 512 && p.G >= 128 && p.chunk % dfv9::TK == 0,
              "launch_dfv9: bad plan");
  TORCH_CHECK(!((DFV9_CL2 && dfv9::NPAIR == 2) || DFV9_CP) || p.G % 2 == 0, "launch_dfv9: G must be even for 2-CTA clusters");
  cudaLaunchKernelEx(&cfg, kern, p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return 0;
}


// Single-request full-layer specialization: fixed indexing and 128-way merge.
// ---- att-1 d1x (decode-1 full): FASTHEAD + SGEARLY + KH8 + LL (+ LLPF), bit-identical to the previous d1fast
#define D1X_FASTHEAD
#define D1X_SGEARLY
#define D1X_KH8
#define D1X_LL
#define D1X_LLSLEEP 0
#define D1X_LLPF
#define D1X_POLL
#define D1X_OWNMERGE
#define D1XSTAMP(k)
static long long* g_d1x_dbg = nullptr;
namespace d1fast {

constexpr int NW = 4;
constexpr int NT = NW * 32;
constexpr int WST = 8192;            // warp stage: 32 K rows then 32 V rows (128 B each, 16-byte chunks swizzled)
constexpr int MAXI = 17;             // finalizer: partials per thread (G <= 8 * MAXI)
constexpr float NEG_INF = -__builtin_huge_valf();
constexpr float LOG2_448 = 8.807354922057604f;
#define DFULL 0xffffffffu

struct Params {
  const __nv_bfloat16* qkv;
  const int64_t* cache_loc;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* part_o;
  float2* part_ml;
  int* counters;
  int B, NP, hq, hkv, max_pages, row_elems, window, G, F, chunk, lrf, lspr, ptcap;
  int h16;         // att-6: global merge with f16 partials normalized by l, [unit][row][part] layout (F == 16)
  int off32;       // att-3: both caches < 4 GiB -> 32-bit row offsets in the full-tile issue path
  float sc_log2;   // sm_scale * qk_scale_factor * log2(e)
  float eps;
  long long* dbg;  // d1x: timeline stamps (D1X_DBG builds), else null
};


DEVI uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
DEVI void mma_fp8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// four E4M3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi), exact
DEVI void e4m3x4_to_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
DEVI uint32_t pack4_e4m3(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      " mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
DEVI void cp16(uint32_t dst, const void* src, uint32_t nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
// att-6: K/V gathers marked evict_first in L2 (they are read once; keeps partials / page rows resident)
DEVI uint64_t l2_evict_first_policy() {
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
DEVI void cp16h(uint32_t dst, const void* src, uint32_t nbytes, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(nbytes), "l"(pol) : "memory");
}
DEVI void cp16fh(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
DEVI void cp16f(uint32_t dst, const void* src) {   // full 16-byte copy (no src-size operand)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DEVI void st_shared_u4(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEVI void ldsm4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI void ldsm4t(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI uint32_t swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI int ld_acquire(const int* ptr) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory"); return v;
}
DEVI uint32_t f2h2(float a, float b) { __half2 hh = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&hh); }
DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
DEVI uint32_t e4m3x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
// sin/cos of an fp32 angle, reduced mod 2*pi in double (large positions stay accurate and off the slow path)
DEVI void rope_sc(float ang, float& sn, float& cn) {
  double a = (double)ang;
  double k = rint(a * 0.15915494309189535);
  float r = (float)fma(-k, 6.283185307179586, a);
  sincosf(r, &sn, &cn);
}

// One m16 tile's scores s[4 n-tiles][4]: rows "lo" (c0, c1) and "hi" (c2, c3). Running max/sum update; returns the
// alphas of the old accumulators and writes the probabilities (x448, so the row max maps to E4M3's top) into s.
DEVI void online_softmax(float (&s)[4][4], float& m_lo, float& m_hi, float& l_lo, float& l_hi, float sc,
                         float& al_lo, float& al_hi) {
  float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
  mx0 = fmaxf(mx0, fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
  float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
  mx1 = fmaxf(mx1, fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
  mx0 = fmaxf(mx0, __shfl_xor_sync(DFULL, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(DFULL, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(DFULL, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(DFULL, mx1, 2));
  const float mn0 = fmaxf(m_lo, mx0 * sc), mn1 = fmaxf(m_hi, mx1 * sc);
  al_lo = (mn0 == NEG_INF) ? 1.f : ex2f(m_lo - mn0);
  al_hi = (mn1 == NEG_INF) ? 1.f : ex2f(m_hi - mn1);
  const float b0 = (mn0 == NEG_INF) ? 0.f : mn0 - LOG2_448;
  const float b1 = (mn1 == NEG_INF) ? 0.f : mn1 - LOG2_448;
  m_lo = mn0; m_hi = mn1;
  float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = ex2f(fmaf(s[nt][0], sc, -b0)); s[nt][1] = ex2f(fmaf(s[nt][1], sc, -b0));
    s[nt][2] = ex2f(fmaf(s[nt][2], sc, -b1)); s[nt][3] = ex2f(fmaf(s[nt][3], sc, -b1));
    ls0 += s[nt][0] + s[nt][1]; ls1 += s[nt][2] + s[nt][3];
  }
  l_lo = l_lo * al_lo + ls0; l_hi = l_hi * al_hi + ls1;
}

// Warp tile of 32 keys: rows = 8 q heads of KV head 0 (gid) and 8 of KV head 1 (gid + 8), block-diagonal Q over the
// 128-byte K row; PV as O^T = V^T P^T per KV head (M = 64 dims, N = 8 heads), P in E4M3.
DEVI void tile_compute(float (&o)[2][4][4], float (&m)[2], float (&l)[2], const uint32_t (&qh)[16],
                       uint32_t slot, int nv, float sc, int lane) {
  const int tig = lane & 3;
  float s[4][4];
  // QK in f16 (E4M3 -> f16 is exact): the 16-byte chunk i of a K row pairs with q fragment i; the k order inside
  // a chunk is permuted the same way for Q and K. KV head 0's rows (gid) and head 1's (gid + 8) accumulate in two
  // independent chains, each nonzero only in its own rows (block-diagonal Q).
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const int tr = 8 * nt + (lane & 7);
    uint32_t k[8];
    ldsm4(slot + swz(tr, lane >> 3), k[0], k[1], k[2], k[3]);
    ldsm4(slot + swz(tr, 4 + (lane >> 3)), k[4], k[5], k[6], k[7]);
    float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      uint32_t lo, hi;
      e4m3x4_to_f16(k[i], lo, hi);
      mma_f16(c0, qh[2 * i], 0u, qh[2 * i + 1], 0u, lo, hi);
      e4m3x4_to_f16(k[4 + i], lo, hi);
      mma_f16(c1, 0u, qh[8 + 2 * i], 0u, qh[9 + 2 * i], lo, hi);
    }
    s[nt][0] = c0[0]; s[nt][1] = c0[1]; s[nt][2] = c1[2]; s[nt][3] = c1[3];
  }
  if (nv < 32) {
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int t0 = 8 * nt + 2 * tig;
      if (t0 >= nv) { s[nt][0] = NEG_INF; s[nt][2] = NEG_INF; }
      if (t0 + 1 >= nv) { s[nt][1] = NEG_INF; s[nt][3] = NEG_INF; }
    }
  }
  float al0, al1;
  online_softmax(s, m[0], m[1], l[0], l[1], sc, al0, al1);
  const float a00 = __shfl_sync(DFULL, al0, 8 * tig), a01 = __shfl_sync(DFULL, al0, 8 * tig + 4);
  const float a10 = __shfl_sync(DFULL, al1, 8 * tig), a11 = __shfl_sync(DFULL, al1, 8 * tig + 4);
#pragma unroll
  for (int mt = 0; mt < 4; mt++) {
    o[0][mt][0] *= a00; o[0][mt][1] *= a01; o[0][mt][2] *= a00; o[0][mt][3] *= a01;
    o[1][mt][0] *= a10; o[1][mt][1] *= a11; o[1][mt][2] *= a10; o[1][mt][3] *= a11;
  }
  const uint32_t pb00 = pack4_e4m3(s[0][0], s[0][1], s[1][0], s[1][1]);
  const uint32_t pb01 = pack4_e4m3(s[2][0], s[2][1], s[3][0], s[3][1]);
  const uint32_t pb10 = pack4_e4m3(s[0][2], s[0][3], s[1][2], s[1][3]);
  const uint32_t pb11 = pack4_e4m3(s[2][2], s[2][3], s[3][2], s[3][3]);
  const uint32_t vb = slot + 4096;
#pragma unroll
  for (int c = 0; c < 8; c++) {
    uint32_t r0, r1, r2, r3;
    ldsm4t(vb + swz(8 * (lane >> 3) + (lane & 7), c), r0, r1, r2, r3);
    mma_fp8(o[c >> 2][c & 3], prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420), prmt(r2, r3, 0x7531),
            (c < 4) ? pb00 : pb10, (c < 4) ? pb01 : pb11);
  }
}

DEVI void cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}

template <bool WIN, bool ROPE, int D, int MAXI, bool CLU, int LQ, int GG = 128>
__global__ void __launch_bounds__(NT, 1) dec_kernel(const Params p) {
  // LQ = query tokens per request handled as separate virtual requests: 1 (decode) or 8 (verify block, each token
  // with its own window [s + j - W + 1, s + j], the block's new keys 0..j built in smem by the CTA holding them)
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ float s_mx[NT], s_ls[NT];
  __shared__ float4 s_acc[NT];
  __shared__ __align__(16) float s_h16[2 * NT + 8];
  __shared__ __align__(16) float s_sg[64];   // d1x: finalizer gate sigmoids, dims 8 t .. 8 t + 7 at [8 t ..]
  uint8_t* ring = smem;
  uint8_t* s_q8 = smem + NW * D * WST;                       // 16 rows x 64 B (E4M3)
  uint8_t* s_new = s_q8 + 16 * 64;                           // new K rows (both heads, 128 B) then V row, per token
  float* s_rope = reinterpret_cast<float*>(s_new + LQ * 256); // per new position s + j: cos[32], sin[32]
  int* s_pt = reinterpret_cast<int*>(s_rope + LQ * 64);      // page rows of this CTA's key range
  // cluster merge: [rows owned][G senders][68] partials pushed by DSMEM stores, published by a cluster barrier
  float* s_recv = reinterpret_cast<float*>(s_pt + p.ptcap);
  uint64_t* s_bar = reinterpret_cast<uint64_t*>(s_recv + 16 * 68);
  float* s_f = reinterpret_cast<float*>(ring);               // scratch once the rings are drained
  const uint32_t ring_s = smem_u32(ring);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  D1XSTAMP(0);
  // GG CTAs per request: 128 (one request) or 64 (two requests, the same 128-CTA grid); v = the request
  const int G = GG, F = 16;
  const int v = (GG == 128) ? 0 : blockIdx.x / GG;   // the one-request instance keeps v a compile-time 0
  int c = blockIdx.x - v * G;
  if (CLU) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
  }
  const int vr = v / LQ, jt = v - vr * LQ;                  // (request, KV pair) and the block token
  const int b = vr / 1, hp = vr - b * 1;
  const long long rb = (long long)2 * 64;
  const int hb = hp * 128;
  const int* pt_b = p.page_table + (long long)b * p.max_pages;
  const __nv_bfloat16* xblk = p.qkv + (long long)b * LQ * 2304;    // the block's first token
  const __nv_bfloat16* xrow = xblk + (long long)jt * 2304;          // this token's q / gate
#ifdef D1X_FASTHEAD
  // full decode-1: the very first loads are the sequence length and this warp's first-tile page entries (one per
  // lane, registers), so the first K/V gathers go out one DRAM round trip after the start (the CTA's page rows and
  // the other operands follow; tile 1 waits for them as before)
  int s_early, pe0 = 0;
  static_assert(true, "");
  if (!WIN && !CLU && LQ == 1) {
    const int pos_e = c * p.chunk + 32 * warp + lane;
    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(s_early) : "l"(p.seq_lens + b));
    if (pos_e < p.max_pages)
      asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(pe0) : "l"(p.page_table + (long long)b * p.max_pages + pos_e));
  } else {
    s_early = __ldg(p.seq_lens + b);
  }
#endif

  // ---- independent loads first: page rows (full layers: static range), length, scales, q / new K,V rows, gates
  int kbeg = WIN ? 0 : c * p.chunk;
  if (!WIN) {
    const int npt = min(p.chunk, p.max_pages - kbeg);
    for (int i = tid; i < npt; i += NT) cp4(smem_u32(s_pt + i), pt_b + kbeg + i);
    cp_commit();
  }
#ifndef D1X_FASTHEAD
  D1XSTAMP(13);
#endif
#if defined(D1X_POLL) && defined(D1X_LLPF)
  // LL finalizers poll their row's partial slots: bring those lines (reset markers, cold after a flush) into L2 now,
  // so the polls hit L2 instead of returning stale markers from DRAM
  if (!WIN && !CLU && G > 1 && c < 16) {
    const long long rb0 = ((long long)v * 16 + c) * G;
    if (tid < G) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(reinterpret_cast<const __half*>(p.part_o) + (rb0 + tid) * 64));
    if (tid < (G + 15) / 16) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p.part_ml + rb0 + 16 * tid));
  }
#endif
#ifdef D1X_FASTHEAD
  const int s = s_early;
#else
  const int s = __ldg(p.seq_lens + b);
#endif
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float invf = (ROPE && (LQ > 1 || tid < 32)) ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  // q rows (threads [0, 64): row tid>>2, 16 dims each); new K/V rows: LQ == 1 threads [64, 80), LQ == 8 threads
  // [64, 128) for tokens 0-3 (xr0/xr1) and 4-7 (xr2/xr3), only the tokens this token attends to (<= jt)
  uint4 xr0 = make_uint4(0u, 0u, 0u, 0u), xr1 = xr0, xr2 = xr0, xr3 = xr0;
  long long crow = 0;
  const int t2 = tid - 64, nrr = (t2 >> 2) & 3, jja = (LQ == 1) ? 0 : (t2 >> 4);
  {
    const __nv_bfloat16* src = nullptr;
    const int nroff = (16 + (nrr >> 1) * 2 + 2 * hp + (nrr & 1)) * 64 + (tid & 3) * 16;
    if (tid < 64) src = xrow + (16 * hp + (tid >> 2)) * 64 + (tid & 3) * 16;
    else if (LQ == 1 ? tid < 80 : jja <= jt) src = xblk + (long long)jja * 2304 + nroff;
    if (src != nullptr) {
      xr0 = __ldg(reinterpret_cast<const uint4*>(src));
      xr1 = __ldg(reinterpret_cast<const uint4*>(src) + 1);
    }
    if (LQ > 1 && tid >= 64 && jja + 4 <= jt) {
      const uint4* s2 = reinterpret_cast<const uint4*>(xblk + (long long)(jja + 4) * 2304 + nroff);
      xr2 = __ldg(s2);
      xr3 = __ldg(s2 + 1);
    }
    if (tid >= 64) crow = __ldg(p.cache_loc + (long long)b * LQ + jt);   // the cache row of this token
  }
  const __nv_bfloat16* gbase = xrow + (16 + 2 * 2) * 64 + (16 * hp) * 64;
  const int pg = tid >> 4, dc = tid & 15, rl = pg >> 3, sub = pg & ((1 << 3) - 1);
  uint4 gate4 = make_uint4(0u, 0u, 0u, 0u);
  uint2 gate2 = make_uint2(0u, 0u);
  uint32_t gate1 = 0u;   // cluster owner: row (c << lrf) + warp, dims 2*lane, 2*lane+1
  if (CLU && warp < (1 << 0))
    gate1 = __ldg(reinterpret_cast<const uint32_t*>(gbase + ((c << 0) + warp) * 64 + 2 * lane));
  if (G == 1) gate4 = __ldg(reinterpret_cast<const uint4*>(gbase + (tid >> 3) * 64 + (tid & 7) * 8));
  else if (!CLU && !WIN && 1 && c < 16 && tid < 8) gate4 = __ldg(reinterpret_cast<const uint4*>(gbase + c * 64 + tid * 8));
  else if (c < F && sub == 0) gate2 = __ldg(reinterpret_cast<const uint2*>(gbase + ((c << 0) + rl) * 64 + dc * 4));

  // ---- key range
  int kend;
  if (WIN) {
    const int lo = max(0, s + jt + 1 - p.window);
    const int K = s + jt + 1 - lo;
    kbeg = lo + (c * K) / G;
    kend = lo + ((c + 1) * K) / G;
    for (int i = tid; i < kend - kbeg; i += NT) cp4(smem_u32(s_pt + i), pt_b + kbeg + i);
    cp_commit();
  } else {
    kend = min(kbeg + p.chunk, s + jt + 1);
  }
  const int kold = min(kend, s);                 // positions below come from the cache, position s is the new token
  const int ntiles = (max(0, kend - kbeg) + 31) >> 5;
  const int nmine = ntiles > warp ? (ntiles - warp + NW - 1) / NW : 0;
  const bool owner = kbeg <= s + jt && s + jt < kend;   // holds this token's position: writes its cache row
  const bool has_new = kend > s;                        // holds block positions: builds their K/V rows
  if (ROPE) {   // (cos, sin) of position s + j: q's token always, the block's new tokens 0..jt where needed
    const int j0 = has_new ? 0 : jt, nent = 32 * (jt + 1 - j0);
#pragma unroll
    for (int e = tid; e < nent; e += NT) {
      const int jr = j0 + (e >> 5);
      float sn, cn;
      rope_sc((float)(s + jr) * invf, sn, cn);
      s_rope[jr * 64 + (e & 31)] = cn;
      s_rope[jr * 64 + 32 + (e & 31)] = sn;
    }
  }

  const uint32_t wring = ring_s + warp * (D * WST);
  const uint64_t pol_ef = l2_evict_first_policy();   // att-6
  auto issue = [&](int i) {   // the warp's i-th tile -> slot i % D; rows past the cached range are zero-filled
    const int pos0 = kbeg + 32 * (warp + NW * i);
    const uint32_t slot = wring + (i % D) * WST;
    const int ch = lane & 7;
    if (0 && (D >= 1 || WIN) && p.off32 && pos0 + 32 <= kold) {   // full tile (warp-uniform): plain copies,
      // 32-bit offsets; two-CTA/SM full (decode B >= 2) and sliding instances only (decode-1 full: no cold gain)
      const uint32_t ob = (uint32_t)(hb + 16 * ch), rb32 = (uint32_t)rb;
      int rw[8];
#pragma unroll
      for (int e = 0; e < 8; e++) rw[e] = s_pt[pos0 - kbeg + (lane >> 3) + 4 * e];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int r = (lane >> 3) + 4 * e;
        const uint32_t off = (uint32_t)rw[e] * rb32 + ob;
        cp16fh(slot + swz(r, ch), p.k_cache + off, pol_ef);
        cp16fh(slot + 4096 + swz(r, ch), p.v_cache + off, pol_ef);
      }
      return;
    }
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int r = (lane >> 3) + 4 * e;
      const int pos = pos0 + r;
      const bool ok = pos < kold;
      const int row = ok ? s_pt[pos - kbeg] : 0;
      const long long off = (long long)row * rb + hb + 16 * ch;
      cp16h(slot + swz(r, ch), p.k_cache + off, ok ? 16u : 0u, pol_ef);
      cp16h(slot + 4096 + swz(r, ch), p.v_cache + off, ok ? 16u : 0u, pol_ef);
    }
  };
#ifdef D1X_FASTHEAD
  if (!WIN && !CLU && LQ == 1) {   // tile 0 from the register page entries (lane r holds row r's entry)
    if (0 < nmine) {
      const int pos0 = kbeg + 32 * warp;
      const int ch = lane & 7;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int r = (lane >> 3) + 4 * e;
        const int pos = pos0 + r;
        const bool ok = pos < kold;
        const int rowv = __shfl_sync(DFULL, pe0, r);
        const int row = ok ? rowv : 0;
        const long long off = (long long)row * rb + hb + 16 * ch;
        cp16h(wring + swz(r, ch), p.k_cache + off, ok ? 16u : 0u, pol_ef);
        cp16h(wring + 4096 + swz(r, ch), p.v_cache + off, ok ? 16u : 0u, pol_ef);
      }
    }
    cp_commit();
    D1XSTAMP(13);
    cp_wait<1>();   // the page-row group (committed first)
    D1XSTAMP(14);
    __syncthreads();
    D1XSTAMP(15);
#pragma unroll 1
    for (int d = 1; d < D; d++) {
      if (d < nmine) issue(d);
      cp_commit();
    }
  } else
#endif
  if (!WIN) {   // page rows are in: start the K/V loads before the query math
    cp_wait<0>();
    D1XSTAMP(14);
    __syncthreads();
    D1XSTAMP(15);
#pragma unroll 1
    for (int d = 0; d < D; d++) {
      if (d < nmine) issue(d);
      cp_commit();
    }
  }
  D1XSTAMP(1);
#ifdef D1X_SGEARLY
  // the finalizers' gate sigmoids (gate4 arrived with the page rows), computed while the first tiles are in flight
  if (!WIN && !CLU && G > 1 && c < 16 && tid < 8) {
    const uint32_t gw[4] = {gate4.x, gate4.y, gate4.z, gate4.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s_sg[8 * tid + 2 * i] = __frcp_rn(1.f + __expf(-bflo(gw[i])));
      s_sg[8 * tid + 2 * i + 1] = __frcp_rn(1.f + __expf(-bfhi(gw[i])));
    }
  }
#endif
  __syncthreads();   // s_rope

  // ---- queries (warps 0-1) and the new K/V rows (warps 2-3; LQ == 8: two passes, tokens 0-3 then 4-7) -> E4M3
  auto qk_row = [&](const uint4& ra, const uint4& rb2, int jj, bool isq, bool use) {
    float x[16];
    x[0] = bflo(ra.x); x[1] = bfhi(ra.x); x[2] = bflo(ra.y); x[3] = bfhi(ra.y);
    x[4] = bflo(ra.z); x[5] = bfhi(ra.z); x[6] = bflo(ra.w); x[7] = bfhi(ra.w);
    x[8] = bflo(rb2.x); x[9] = bfhi(rb2.x); x[10] = bflo(rb2.y); x[11] = bfhi(rb2.y);
    x[12] = bflo(rb2.z); x[13] = bfhi(rb2.z); x[14] = bflo(rb2.w); x[15] = bfhi(rb2.w);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; e++) ss += x[e] * x[e];
    ss += __shfl_xor_sync(DFULL, ss, 1);
    ss += __shfl_xor_sync(DFULL, ss, 2);
    const int part = tid & 3;
    const bool isv = !isq && (nrr >> 1);
    const float post = isq ? 1.f : (isv ? __frcp_rn(vscale) : __frcp_rn(kscale));
    const float rs = isv ? post : rsqrtf(ss * (1.f / 64.f) + p.eps) * post;
#pragma unroll
    for (int e = 0; e < 16; e++) x[e] *= rs;
    if (ROPE && !isv) {
      const float* rp = s_rope + (isq ? jt : jj) * 64;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int f = part * 8 + e;
        const float cn = rp[f], sn = rp[32 + f];
        const float ev = x[2 * e], od = x[2 * e + 1];
        x[2 * e] = ev * cn - od * sn;
        x[2 * e + 1] = ev * sn + od * cn;
      }
    }
    uint4 q8;
    q8.x = e4m3x2(x[0], x[1]) | (e4m3x2(x[2], x[3]) << 16);
    q8.y = e4m3x2(x[4], x[5]) | (e4m3x2(x[6], x[7]) << 16);
    q8.z = e4m3x2(x[8], x[9]) | (e4m3x2(x[10], x[11]) << 16);
    q8.w = e4m3x2(x[12], x[13]) | (e4m3x2(x[14], x[15]) << 16);
    if (isq) {
      *reinterpret_cast<uint4*>(s_q8 + (tid >> 2) * 64 + part * 16) = q8;
    } else if (use) {
      const int off = (nrr & 1) * 64 + part * 16;
      *reinterpret_cast<uint4*>(s_new + jj * 256 + (isv ? 128 : 0) + off) = q8;
      if (owner && jj == jt) *reinterpret_cast<uint4*>((isv ? p.v_cache : p.k_cache) + crow * rb + hb + off) = q8;
    }
  };
  if (LQ == 1) {
    if (warp < 3) qk_row(xr0, xr1, 0, warp < 2, owner && lane < 16);
  } else {
    if (warp < 2 || has_new) qk_row(xr0, xr1, jja, warp < 2, jja <= jt);   // warps 0-1: q rows; 2-3: tokens 0-3
    if (warp >= 2 && jt >= 4 && has_new) qk_row(xr2, xr3, jja + 4, false, jja + 4 <= jt);   // tokens 4-7
  }
  if (WIN) cp_wait<0>();   // page rows
  __syncthreads();         // s_q8, s_new, s_pt
  if (WIN) {
#pragma unroll 1
    for (int d = 0; d < D; d++) {
      if (d < nmine) issue(d);
      cp_commit();
    }
  }

  uint32_t qh[16];   // f16 A fragments: chunk i of KV head 0's rows (gid), then of head 1's rows (gid + 8)
#pragma unroll
  for (int i = 0; i < 4; i++) {
    e4m3x4_to_f16(*reinterpret_cast<const uint32_t*>(s_q8 + gid * 64 + 16 * i + 4 * tig), qh[2 * i], qh[2 * i + 1]);
    e4m3x4_to_f16(*reinterpret_cast<const uint32_t*>(s_q8 + (8 + gid) * 64 + 16 * i + 4 * tig), qh[8 + 2 * i], qh[9 + 2 * i]);
  }
  float o[2][4][4];
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int mt = 0; mt < 4; mt++) o[h][mt][0] = o[h][mt][1] = o[h][mt][2] = o[h][mt][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  const float sc = p.sc_log2 * kscale;

  // ---- main loop: each warp streams its own tiles
  for (int k = 0; k < nmine; k++) {
    cp_wait<D - 1>();
    const int t = warp + NW * k;
    const uint32_t st = wring + (k % D) * WST;
    {   // the block's new rows inside this tile (positions s.., zero-filled by the copy) come from smem
      const int pos0 = kbeg + 32 * t;
      const int n0 = max(pos0, s), n1 = min(pos0 + 32, kend);
      for (int q = lane; q < (n1 - n0) * 16; q += 32) {
        const int pos = n0 + (q >> 4), hv = (q >> 3) & 1, ch = q & 7;
        st_shared_u4(st + hv * 4096 + swz(pos - pos0, ch),
                     *reinterpret_cast<const uint4*>(s_new + (pos - s) * 256 + hv * 128 + 16 * ch));
      }
    }
    __syncwarp();
        tile_compute(o, m, l, qh, st, min(32, kend - (kbeg + 32 * t)), sc, lane);
    __syncwarp();
    if (k + D < nmine) issue(k + D);
    cp_commit();
  }
  cp_wait<0>();
  D1XSTAMP(2);
  l[0] += __shfl_xor_sync(DFULL, l[0], 1); l[0] += __shfl_xor_sync(DFULL, l[0], 2);
  l[1] += __shfl_xor_sync(DFULL, l[1], 1); l[1] += __shfl_xor_sync(DFULL, l[1], 2);
  const int NPART = G;
  {
#ifdef D1X_OWNMERGE
  // the CTA merge's scratch has its own area past the page rows (not the rings): each warp writes its rows as soon as
  // its own loop is done (pairs of adjacent columns as 64-bit stores, same values and addresses), one barrier
  D1XSTAMP(11);
  float* s_o = reinterpret_cast<float*>(s_pt + p.ptcap);   // [NW][16 rows][68]
  float* s_m = s_o + NW * 16 * 68;                          // [NW][16]
  float* s_l = s_m + NW * 16;
  if (tig == 0) {
    s_m[warp * 16 + gid] = m[0]; s_m[warp * 16 + 8 + gid] = m[1];
    s_l[warp * 16 + gid] = l[0]; s_l[warp * 16 + 8 + gid] = l[1];
  }
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
      float* r0p = s_o + (warp * 16 + 8 * h + 2 * tig) * 68 + 16 * mt + 2 * gid;
      *reinterpret_cast<float2*>(r0p) = make_float2(o[h][mt][0], o[h][mt][2]);
      *reinterpret_cast<float2*>(r0p + 68) = make_float2(o[h][mt][1], o[h][mt][3]);
    }
  __syncthreads();
#else
  __syncthreads();   // rings drained: scratch
  D1XSTAMP(11);
  float* s_o = s_f;                       // [NW][16 rows][68]
  float* s_m = s_f + NW * 16 * 68;        // [NW][16]
  float* s_l = s_m + NW * 16;
  if (tig == 0) {
    s_m[warp * 16 + gid] = m[0]; s_m[warp * 16 + 8 + gid] = m[1];
    s_l[warp * 16 + gid] = l[0]; s_l[warp * 16 + 8 + gid] = l[1];
  }
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
      for (int cc = 0; cc < 4; cc++)
        s_o[(warp * 16 + 8 * h + 2 * tig + (cc & 1)) * 68 + 16 * mt + 2 * gid + (cc >> 1)] = o[h][mt][cc];
  __syncthreads();
#endif
  // ---- CTA merge: thread = (row tid>>3, dims 8*(tid&7)..+8)
  const int hl = tid >> 3, d8 = (tid & 7) * 8;
  float M = NEG_INF;
#pragma unroll
  for (int w = 0; w < NW; w++) M = fmaxf(M, s_m[w * 16 + hl]);
  float Ls = 0.f, acc[8];
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i] = 0.f;
#pragma unroll
  for (int w = 0; w < NW; w++) {
    const float mw = s_m[w * 16 + hl];
    const float f = (mw == NEG_INF) ? 0.f : ex2f(mw - M);
    Ls += s_l[w * 16 + hl] * f;
    const float4 a = *reinterpret_cast<const float4*>(s_o + (w * 16 + hl) * 68 + d8);
    const float4 bq = *reinterpret_cast<const float4*>(s_o + (w * 16 + hl) * 68 + d8 + 4);
    acc[0] += a.x * f; acc[1] += a.y * f; acc[2] += a.z * f; acc[3] += a.w * f;
    acc[4] += bq.x * f; acc[5] += bq.y * f; acc[6] += bq.z * f; acc[7] += bq.w * f;
  }
  if (G == 1) {
    const float inv = (Ls > 0.f) ? vscale * __frcp_rn(Ls) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { acc[i] *= inv; ss += acc[i] * acc[i]; }
    ss += __shfl_xor_sync(DFULL, ss, 1); ss += __shfl_xor_sync(DFULL, ss, 2); ss += __shfl_xor_sync(DFULL, ss, 4);
    const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const uint32_t gw[4] = {gate4.x, gate4.y, gate4.z, gate4.w};
    uint32_t ow[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float y0 = __fdividef(acc[2 * i] * rstd, 1.f + __expf(-bflo(gw[i])));
      const float y1 = __fdividef(acc[2 * i + 1] * rstd, 1.f + __expf(-bfhi(gw[i])));
      __nv_bfloat162 h2 = __floats2bfloat162_rn(y0, y1);
      ow[i] = *reinterpret_cast<uint32_t*>(&h2);
    }
    *reinterpret_cast<uint4*>(p.out + (((long long)b * LQ + jt) * 16 + 16 * hp + hl) * 64 + d8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    return;
  }
  if (CLU) {
    // push with plain DSMEM stores; a cluster barrier publishes them
    {
      const int owner = hl >> 0;
      const uint32_t ldst = smem_u32(s_recv + (((hl & ((1 << 0) - 1)) * G + c) * 68 + d8));
      uint32_t rdst;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(ldst), "r"(owner));
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(rdst), "f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]) : "memory");
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(rdst + 16), "f"(acc[4]), "f"(acc[5]), "f"(acc[6]), "f"(acc[7]) : "memory");
      if ((tid & 7) == 0)
        asm volatile("st.shared::cluster.v2.f32 [%0], {%1,%2};" :: "r"(rdst + (64 - d8) * 4), "f"(M), "f"(Ls) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  } else {
    if (!WIN && 1) {   // att-6: O/l in f16, [unit][row][part] so a row's partials are contiguous
      D1XSTAMP(12);
      const float inv = (Ls > 0.f) ? __frcp_rn(Ls) : 0.f;
      __half2 h0 = __floats2half2_rn(acc[0] * inv, acc[1] * inv), h1 = __floats2half2_rn(acc[2] * inv, acc[3] * inv);
      __half2 h2 = __floats2half2_rn(acc[4] * inv, acc[5] * inv), h3 = __floats2half2_rn(acc[6] * inv, acc[7] * inv);
      const long long pr = ((long long)v * 16 + hl) * G + c;
#ifdef D1X_POLL   // each 32-bit word single-copy atomic, gpu-scope visible to the finalizer's relaxed polls
      asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(reinterpret_cast<__half*>(p.part_o) + pr * 64 + d8),
                   "r"(*reinterpret_cast<uint32_t*>(&h0)), "r"(*reinterpret_cast<uint32_t*>(&h1)),
                   "r"(*reinterpret_cast<uint32_t*>(&h2)), "r"(*reinterpret_cast<uint32_t*>(&h3)) : "memory");
#else
      __stcg(reinterpret_cast<uint4*>(reinterpret_cast<__half*>(p.part_o) + pr * 64 + d8),
             make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                        *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3)));
#endif
#ifdef D1X_POLL
      if ((tid & 7) == 0) {   // (m, l) as one 64-bit store: single-copy atomic for the finalizer's validity check
        const unsigned long long bits = ((unsigned long long)__float_as_uint(Ls) << 32) | __float_as_uint(M);
        asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p.part_ml + pr), "l"(bits) : "memory");
      }
#else
      if ((tid & 7) == 0) __stcg(p.part_ml + pr, make_float2(M, Ls));
#endif
    } else {
    float* dst = p.part_o + ((long long)blockIdx.x * 16 + hl) * 64 + d8;
    *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if ((tid & 7) == 0) p.part_ml[(long long)blockIdx.x * 16 + hl] = make_float2(M, Ls);
    }
    D1XSTAMP(3);
#ifndef D1X_LL
    __syncthreads();
    if (tid < F) {
#ifndef D1X_NOFENCE   // timing experiment only (racy)
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#endif
      asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" :: "l"(p.counters + v * F + tid) : "memory");
    }
#endif
    D1XSTAMP(4);
    if (c >= F) return;
  }
  }

  // ---- finalizer c: rows [c*RF, (c+1)*RF); 16 threads per (row, partial subset), 4 dims each
  const int SPR = 1 << 3;
  const int row = (c << 0) + rl;
  float2 ml[MAXI];
  float4 ov[MAXI];
  if (CLU) {
    if (warp >= (1 << 0)) return;   // arrived already; only the owner warps wait
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    {
      const float* rp = s_recv + (warp * G) * 68;
      float mg[16], lg[16];
      float2 og[16];
#pragma unroll
      for (int g = 0; g < 16; g++) {
        const bool ok = g < G;
        mg[g] = ok ? rp[g * 68 + 64] : NEG_INF;
        lg[g] = ok ? rp[g * 68 + 65] : 0.f;
        og[g] = ok ? *reinterpret_cast<const float2*>(rp + g * 68 + 2 * lane) : make_float2(0.f, 0.f);
      }
      float Mx = NEG_INF;
#pragma unroll
      for (int g = 0; g < 16; g++) Mx = fmaxf(Mx, mg[g]);
      float Lx = 0.f, ax = 0.f, ay = 0.f;
#pragma unroll
      for (int g = 0; g < 16; g++) {
        const float f = (mg[g] == NEG_INF) ? 0.f : ex2f(mg[g] - Mx);
        Lx += f * lg[g]; ax += f * og[g].x; ay += f * og[g].y;
      }
      const float inv = (Lx > 0.f) ? vscale * __frcp_rn(Lx) : 0.f;
      ax *= inv; ay *= inv;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) ss += __shfl_xor_sync(DFULL, ss, o2);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
      const float y0 = __fdividef(ax * rstd, 1.f + __expf(-bflo(gate1)));
      const float y1 = __fdividef(ay * rstd, 1.f + __expf(-bfhi(gate1)));
      __nv_bfloat162 h2 = __floats2bfloat162_rn(y0, y1);
      *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * 16 + 16 * hp + (c << 0) + warp) * 64 + 2 * lane) = h2;
    }
    return;
    const float* rb0 = s_recv + (rl * G + sub) * 68;
#pragma unroll
    for (int i = 0; i < MAXI; i++) {
      const bool ok = sub + SPR * i < NPART;
      const float* rp = rb0 + SPR * i * 68;
      ml[i] = ok ? *reinterpret_cast<const float2*>(rp + 64) : make_float2(NEG_INF, 0.f);
      ov[i] = ok ? reinterpret_cast<const float4*>(rp)[dc] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  } else {
    if (!WIN && 1) {   // att-6 h16b: row c from G f16 partials (O/l) + (m, l); compile-time loops, one block barrier
      float sg[8];
#ifdef D1X_SGEARLY
      if (false) {
#else
      if (tid < 8) {   // gate sigmoids of dims 8 tid .. 8 tid + 7 while the counter is polled
#endif
        const uint32_t gw[4] = {gate4.x, gate4.y, gate4.z, gate4.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          sg[2 * i] = __frcp_rn(1.f + __expf(-bflo(gw[i])));
          sg[2 * i + 1] = __frcp_rn(1.f + __expf(-bfhi(gw[i])));
        }
      }
      D1XSTAMP(7);
#ifdef D1X_LL
      if (false) {
#else
      if (tid == NT - 1) {
#endif
        int* ctr = p.counters + v * F + c;
#ifndef D1X_NOSPIN   // timing experiment only (wrong results)
        while (ld_acquire(ctr) < NPART) __nanosleep(20);
#endif
        *ctr = 0;   // every arrival is in: reset for the next call
      }
      __syncwarp();
      D1XSTAMP(8);
#ifndef D1X_LL
      __syncthreads();   // the acquire (with its L1 invalidation) is ordered before every thread's loads
#endif
      D1XSTAMP(5);
      const long long rbase = ((long long)v * 16 + c) * NPART;
      const float2* mlr = p.part_ml + rbase;
      const uint4* orow = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(p.part_o) + rbase * 64);
      const int dq = tid & 7, cq = tid >> 3;   // dims 8 dq .. 8 dq + 7 of partials cq, cq + 16, ...
      auto fin16 = [&](auto kh_c) {
        constexpr int KH = decltype(kh_c)::value;
        uint4 oq[KH];
        float2 mlk[KH];
#ifdef D1X_POLL
        // poll this thread's slots (relaxed gpu-scope loads, re-issued for the slots still holding the reset marker in
        // any 32-bit word; the marker 0xffffffff is no f16x2 / f32 value a conversion or a sum produces); bounded so a
        // broken producer can never hang the kernel
        uint32_t pend = 0;
#pragma unroll
        for (int k = 0; k < KH; k++) {
          oq[k] = make_uint4(0u, 0u, 0u, 0u);
          mlk[k] = make_float2(NEG_INF, 0.f);
          if (cq + 16 * k < NPART) pend |= 1u << k;
        }
        for (int it = 0; pend != 0u && it < (1 << 20); ++it) {
#pragma unroll
          for (int k = 0; k < KH; k++) {
            if (pend & (1u << k)) {
              const int pc = cq + 16 * k;
              unsigned long long mb;
              asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(oq[k].x), "=r"(oq[k].y), "=r"(oq[k].z), "=r"(oq[k].w)
                           : "l"(orow + pc * 8 + dq) : "memory");
              asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(mb) : "l"(mlr + pc) : "memory");
              mlk[k] = make_float2(__uint_as_float((uint32_t)mb), __uint_as_float((uint32_t)(mb >> 32)));
            }
          }
#pragma unroll
          for (int k = 0; k < KH; k++) {
            const bool ok = oq[k].x != 0xffffffffu && oq[k].y != 0xffffffffu && oq[k].z != 0xffffffffu && oq[k].w != 0xffffffffu &&
                            __float_as_uint(mlk[k].y) != 0xffffffffu;
            if (ok) pend &= ~(1u << k);
          }
#ifndef D1X_LLSLEEP
#define D1X_LLSLEEP 32
#endif
          if (D1X_LLSLEEP > 0 && pend != 0u) __nanosleep(D1X_LLSLEEP);
#ifdef D1X_DBG
          if (p.dbg && pend == 0u && D1X_LLSLEEP >= 0) {
            long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory");
            p.dbg[8192 + c * 128 + tid] = it + 1;
            p.dbg[8192 + 2048 + c * 128 + tid] = c_;
          }
#endif
        }
#else
#pragma unroll
        for (int k = 0; k < KH; k++) {
          const int pc = cq + 16 * k;
          oq[k] = make_uint4(0u, 0u, 0u, 0u);
          mlk[k] = make_float2(NEG_INF, 0.f);
          if (pc < NPART) {
            asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(oq[k].x), "=r"(oq[k].y), "=r"(oq[k].z), "=r"(oq[k].w)
                         : "l"(orow + pc * 8 + dq));
            asm volatile("ld.global.v2.f32 {%0,%1}, [%2];" : "=f"(mlk[k].x), "=f"(mlk[k].y) : "l"(mlr + pc));
          }
        }
#endif
#ifdef D1X_POLL
        __syncwarp();   // the 8 dq lanes of each cq polled its (m, l) slots
#pragma unroll
        for (int k = 0; k < KH; k++) {
          const int pc = cq + 16 * k;
          if (pc < NPART) {
            __stcg(const_cast<uint4*>(orow + pc * 8 + dq), make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu));
            if (dq == 0) __stcg(reinterpret_cast<unsigned long long*>(const_cast<float2*>(mlr + pc)), 0xffffffffffffffffull);
          }
        }
#endif
        float mw = NEG_INF;
#pragma unroll
        for (int k = 0; k < KH; k++) mw = fmaxf(mw, mlk[k].x);
        if (mw == 12345.f) oq[0].x ^= 1u;
        D1XSTAMP(9);
        mw = fmaxf(mw, __shfl_xor_sync(DFULL, mw, 8));
        mw = fmaxf(mw, __shfl_xor_sync(DFULL, mw, 16));
        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float lw = 0.f;
#pragma unroll
        for (int k = 0; k < KH; k++) {
          const float w = (mlk[k].x == NEG_INF) ? 0.f : ex2f(mlk[k].x - mw) * mlk[k].y;
          lw += w;
          const __half2* hq2 = reinterpret_cast<const __half2*>(&oq[k]);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const float2 f2 = __half22float2(hq2[j]);
            a8[2 * j] = fmaf(w, f2.x, a8[2 * j]);
            a8[2 * j + 1] = fmaf(w, f2.y, a8[2 * j + 1]);
          }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) { a8[j] += __shfl_xor_sync(DFULL, a8[j], 8); a8[j] += __shfl_xor_sync(DFULL, a8[j], 16); }
        lw += __shfl_xor_sync(DFULL, lw, 8);
        lw += __shfl_xor_sync(DFULL, lw, 16);
        if (lane < 8) {
          *reinterpret_cast<float4*>(s_h16 + warp * 64 + 8 * lane) = make_float4(a8[0], a8[1], a8[2], a8[3]);
          *reinterpret_cast<float4*>(s_h16 + warp * 64 + 8 * lane + 4) = make_float4(a8[4], a8[5], a8[6], a8[7]);
        }
        if (lane == 0) { s_h16[4 * 64 + warp] = mw; s_h16[4 * 64 + 4 + warp] = lw; }
      };
#ifdef D1X_KH8
      if (NPART <= 64) fin16(std::integral_constant<int, 4>{});
      else if (NPART <= 128) fin16(std::integral_constant<int, 8>{});
      else
#endif
      if (NPART <= 144) fin16(std::integral_constant<int, 9>{});
      else fin16(std::integral_constant<int, 16>{});
      __syncthreads();
      D1XSTAMP(10);

      if (tid < 8) {   // combine the 4 warps: dims 8 tid .. 8 tid + 7
        float fw[4];
        float Mx = NEG_INF, Lx = 0.f;
#pragma unroll
        for (int w = 0; w < 4; w++) Mx = fmaxf(Mx, s_h16[4 * 64 + w]);
#pragma unroll
        for (int w = 0; w < 4; w++) {
          const float mv = s_h16[4 * 64 + w];
          fw[w] = (mv == NEG_INF) ? 0.f : ex2f(mv - Mx);
          Lx = fmaf(fw[w], s_h16[4 * 64 + 4 + w], Lx);
        }
        const float inv = (Lx > 0.f) ? vscale * __frcp_rn(Lx) : 0.f;
        float a8[8];
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          a8[j] = (fw[0] * s_h16[0 * 64 + 8 * tid + j] + fw[1] * s_h16[1 * 64 + 8 * tid + j] +
                   fw[2] * s_h16[2 * 64 + 8 * tid + j] + fw[3] * s_h16[3 * 64 + 8 * tid + j]) * inv;
          ss += a8[j] * a8[j];
        }
        ss += __shfl_xor_sync(0xffu, ss, 1); ss += __shfl_xor_sync(0xffu, ss, 2); ss += __shfl_xor_sync(0xffu, ss, 4);
        const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
        uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
#ifdef D1X_SGEARLY
          __nv_bfloat162 h2 = __floats2bfloat162_rn(a8[2 * i] * rstd * s_sg[8 * tid + 2 * i], a8[2 * i + 1] * rstd * s_sg[8 * tid + 2 * i + 1]);
#else
          __nv_bfloat162 h2 = __floats2bfloat162_rn(a8[2 * i] * rstd * sg[2 * i], a8[2 * i + 1] * rstd * sg[2 * i + 1]);
#endif
          ow[i] = *reinterpret_cast<uint32_t*>(&h2);
        }
        *reinterpret_cast<uint4*>(p.out + (((long long)b * LQ + jt) * 16 + 16 * hp + c) * 64 + 8 * tid) =
            make_uint4(ow[0], ow[1], ow[2], ow[3]);
      }
      D1XSTAMP(6);
      return;
    }
    if (tid == 0) {
      int* ctr = p.counters + v * F + c;
      while (ld_acquire(ctr) < NPART) __nanosleep(20);
      *ctr = 0;   // every arrival is in: reset for the next call
    }
    __syncthreads();
    const long long pslot0 = (long long)v * NPART + sub;
    const float2* pml = p.part_ml + pslot0 * 16 + row;
    const float4* pov = reinterpret_cast<const float4*>(p.part_o + (pslot0 * 16 + row) * 64) + dc;
#pragma unroll
    for (int i = 0; i < MAXI; i++) {
      const bool ok = sub + SPR * i < NPART;
      ml[i] = ok ? __ldcg(pml + (long long)SPR * i * 16) : make_float2(NEG_INF, 0.f);
      ov[i] = ok ? __ldcg(pov + (long long)SPR * i * 256) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
  // merge this thread's partials (own max), then the SPR subsets of the row
  float Mt = NEG_INF;
#pragma unroll
  for (int i = 0; i < MAXI; i++) Mt = fmaxf(Mt, ml[i].x);
  float Lt = 0.f;
  float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int i = 0; i < MAXI; i++) {
    const float f = (ml[i].x == NEG_INF) ? 0.f : ex2f(ml[i].x - Mt);
    Lt += f * ml[i].y;
    a4.x += f * ov[i].x; a4.y += f * ov[i].y; a4.z += f * ov[i].z; a4.w += f * ov[i].w;
  }
  // merge the row's SPR subsets: partner half-warp by shuffle, then the row's other warps through smem
  auto merge2 = [&](float Mo, float Lo, float4 ao) {
    const float Mn = fmaxf(Mt, Mo);
    const float fa = (Mt == NEG_INF) ? 0.f : ex2f(Mt - Mn), fb = (Mo == NEG_INF) ? 0.f : ex2f(Mo - Mn);
    a4.x = fa * a4.x + fb * ao.x; a4.y = fa * a4.y + fb * ao.y; a4.z = fa * a4.z + fb * ao.z; a4.w = fa * a4.w + fb * ao.w;
    Lt = fa * Lt + fb * Lo;
    Mt = Mn;
  };
  if (SPR >= 2) {
    float4 ao;
    const float Mo = __shfl_xor_sync(DFULL, Mt, 16), Lo = __shfl_xor_sync(DFULL, Lt, 16);
    ao.x = __shfl_xor_sync(DFULL, a4.x, 16); ao.y = __shfl_xor_sync(DFULL, a4.y, 16);
    ao.z = __shfl_xor_sync(DFULL, a4.z, 16); ao.w = __shfl_xor_sync(DFULL, a4.w, 16);
    merge2(Mo, Lo, ao);
  }
  bool fin = (SPR == 1) || lane < 16;     // lanes that finalize their row
  if (SPR >= 4) {
    if (lane < 16) { s_mx[warp * 16 + dc] = Mt; s_ls[warp * 16 + dc] = Lt; s_acc[warp * 16 + dc] = a4; }
    __syncthreads();
    const int wpr = SPR >> 1;               // warps per row
    fin = lane < 16 && (warp & (wpr - 1)) == 0;
    if (fin) {
      for (int w = 1; w < wpr; w++) merge2(s_mx[(warp + w) * 16 + dc], s_ls[(warp + w) * 16 + dc], s_acc[(warp + w) * 16 + dc]);
    }
  }
  const float Lr = Lt;
  const float inv = (Lr > 0.f) ? vscale * __frcp_rn(Lr) : 0.f;
  a4.x *= inv; a4.y *= inv; a4.z *= inv; a4.w *= inv;
  float ss = a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
  ss += __shfl_xor_sync(DFULL, ss, 1); ss += __shfl_xor_sync(DFULL, ss, 2);
  ss += __shfl_xor_sync(DFULL, ss, 4); ss += __shfl_xor_sync(DFULL, ss, 8);
  if (fin) {
    const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const float y0 = __fdividef(a4.x * rstd, 1.f + __expf(-bflo(gate2.x)));
    const float y1 = __fdividef(a4.y * rstd, 1.f + __expf(-bfhi(gate2.x)));
    const float y2 = __fdividef(a4.z * rstd, 1.f + __expf(-bflo(gate2.y)));
    const float y3 = __fdividef(a4.w * rstd, 1.f + __expf(-bfhi(gate2.y)));
    __nv_bfloat162 w01 = __floats2bfloat162_rn(y0, y1), w23 = __floats2bfloat162_rn(y2, y3);
    *reinterpret_cast<uint2*>(p.out + (((long long)b * LQ + jt) * 16 + 16 * hp + row) * 64 + 4 * dc) =
        make_uint2(*reinterpret_cast<uint32_t*>(&w01), *reinterpret_cast<uint32_t*>(&w23));
  }
}



}  // namespace d1fast

void launch_d1fast(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                torch::Tensor counters, int64_t hq, int64_t hkv, int64_t window, int64_t G,
                int64_t F, int64_t chunk, double sc_log2, int64_t rope, int64_t cluster, int64_t d2, int64_t lq,
                int64_t h16) {
  TORCH_CHECK(((seq_lens.size(0)==1 && (G==128 || G==64)) || (seq_lens.size(0)==2 && G==64)) && hq==16 && hkv==2 && F==16 && qkv.stride(0)==2304,
              "one request on 128 CTAs or two on 64 each");
  d1fast::Params p;
  p.h16 = (int)h16;
  p.off32 = (k_cache.numel() < (1ll << 32) && v_cache.numel() < (1ll << 32)) ? 1 : 0;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.part_o = part_o.data_ptr<float>();
  p.part_ml = reinterpret_cast<float2*>(part_ml.data_ptr<float>());
  p.counters = counters.data_ptr<int>();
  p.NP = (int)(hkv / 2);
  p.hq = (int)hq;
  p.hkv = (int)hkv;
  p.max_pages = (int)page_table.size(1);
  p.row_elems = (int)qkv.stride(0);
  p.window = (int)window;
  p.G = (int)G;
  p.F = (int)F;
  p.chunk = (int)chunk;
  p.sc_log2 = (float)sc_log2;
  p.eps = 1e-5f;
  p.dbg = g_d1x_dbg;
  const int B = (int)seq_lens.size(0);
  const int LQ = (int)lq;   // 1: decode; 8: verify block with every token as its own virtual request
  TORCH_CHECK(LQ == 1 || (LQ == 8 && window && rope && d2 == 0), "launch_d1fast: q_len 8 needs a sliding RoPE layer");
  const int grid = B * p.NP * LQ * p.G;
  int lrf = 0;
  while ((1 << lrf) * p.F < 16) ++lrf;                 // rows per finalizer = 16 / F
  p.lrf = (p.G == 1) ? 0 : lrf;
  p.lspr = (p.G == 1) ? 0 : 3 - lrf;                    // slots per row = 8 / (rows per finalizer)
  const int spr = 1 << p.lspr;
#ifndef D1X_DEPTH
#define D1X_DEPTH 2
#endif
  constexpr int D = D1X_DEPTH;
  const int need = (p.G + spr - 1) / spr;   // partials per finalizer thread
  const int ptcap = window ? (int)((window + p.G - 1) / p.G + 1) : p.chunk;
  p.ptcap = (ptcap + 3) & ~3;
  bool clu = cluster != 0;
  const bool two = false;   // full layers, two CTAs per SM: ring depth 2
  int smem = d1fast::NW * (two ? 2 : D) * d1fast::WST + 16 * 64 + LQ * 512 + p.ptcap * 4 + (clu ? 16 * 68 * 4 + 16 : 0);
#ifdef D1X_OWNMERGE
  smem += (d1fast::NW * 16 * 68 + 2 * d1fast::NW * 16) * 4;   // the CTA merge's own scratch
#endif
  // one CTA per SM inside a cluster; cluster == 2: smem not raised (the clusters then need two-CTA/SM capacity to
  // fit at once, while the grid itself still spreads over the SMs)
  if (clu && cluster != 2 && smem < 116 * 1024) smem = 116 * 1024;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto go = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (!clu) {
      kern<<<grid, d1fast::NT, smem, stream>>>(p);
      return;
    }
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(d1fast::NT); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = p.G; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, p);
  };
  TORCH_CHECK((p.h16 ? (p.F == 16 && p.G <= 16 * d1fast::MAXI && p.G <= 2 * d1fast::NT) : need <= d1fast::MAXI) && smem <= 227 * 1024, "launch_d1fast: bad split");
  TORCH_CHECK(!clu || (p.F == p.G && p.G <= 16), "launch_d1fast: cluster merge needs F == G <= 16");
  TORCH_CHECK(!window && !rope && !clu && LQ==1, "development full decode only");
  if (G == 64) go(d1fast::dec_kernel<false, false, D, d1fast::MAXI, false, 1, 64>);
  else go(d1fast::dec_kernel<false, false, D, d1fast::MAXI, false, 1>);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#undef D1XSTAMP




namespace head10 {
#define HEAD_G 16
#define HEAD_NW 4
#define HEAD_SOLO 1
#ifndef DSL_NW
#define DSL_NW 8
#endif
#ifndef DSL_NOPM
#define DSL_PM
#endif
#ifndef DSL_NWV
#define DSL_NWV DSL_NW   // warps per CTA on the verify (q_len 8) cluster path
#endif
#ifndef DSL_NWC2
#define DSL_NWC2 DSL_NW  // warps per CTA on the decode cluster paths at natural shared memory (2 CTAs/SM)
#endif
#ifndef DSL_NOVEARLY
#define DSL_VEARLY       // V^T fragments built right after QK (V lands while QK runs), PV right after the softmax
#endif
#ifndef DSL_NOFIN2
#define DSL_FIN2         // owner: L summed from broadcast reads (no shuffles), sigmoid(gate) before the wait
#endif
#ifndef DSL_NOPTPF
#define DSL_PTPF         // page-table rows prefetched into L2 when the table is small (shape gate, see launch_dsl)
#endif
#ifndef DSL_PTPF_EARLY
#define DSL_PTPF_LATE    // the prefetch branch sits AFTER the early loads: that branch also keeps ptxas from sinking the
                         // query/scale/gate/cache_loc loads below the K/V LDGSTS block (checked in SASS; without it they
                         // issue after the gathers and queue behind them: verify-1 sliding +6-8%, B=2 +9%, d16 +5%)
#endif
#ifndef DSL_PIN_NONE
#define DSL_PIN_CALL1    // v3.5: one thread calls an opaque (__noinline__) function after the early loads; ptxas never moves
                         // instructions across a CALL, so the q/scale/gate/cache_loc loads stay in front of the K/V gathers
                         // (v3.4 got the same pin by accident from the prefetch's 64-bit division subroutine call)
#define DSL_PTPF_HOSTPER // and the prefetch slice is host-computed (32-bit device math: no division call left to rely on)
#endif
#ifndef DSL_NOVTAB
#define DSL_VTAB         // verify: one sincos per thread fills the (position, frequency) RoPE table first; the query and
                         // the new rows read it (verify-1 -1.2%, B=2 -4.5%: the new-row CTA lost its second sincos chain)
#endif
namespace dsl {

constexpr int NT = 128;
#ifdef DSL_PROF
__device__ long long g_dbg[512 * 16 + 512 * 128];
// per-warp stamps (lane 0): [512 CTAs][8 warps][8]
#define TW(k) do { if ((threadIdx.x & 31) == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) :: "memory"); g_dbg[512 * 16 + blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + (k)] = t_; } } while (0)
#define TS(k) do { if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) :: "memory"); g_dbg[blockIdx.x * 16 + (k)] = t_; \
  if ((k) == 0 || (k) == 14) { long long g_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_) :: "memory"); g_dbg[blockIdx.x * 16 + ((k) == 0 ? 7 : 15)] = g_; } } } while (0)
#define TSV(k, dep) do { if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) : "r"((int)(dep)) : "memory"); g_dbg[blockIdx.x * 16 + (k)] = t_; } } while (0)
#else
#define TS(k) do {} while (0)
#define TSV(k, dep) do {} while (0)
#define TW(k) do {} while (0)
#endif
constexpr float LOG2_448 = 8.807354922057604f;
constexpr float NEG_INF = -__builtin_huge_valf();
#define DSF 0xffffffffu

struct Params {   // fields in order of first use
  int max_pages, row_elems, NP, hq, hkv, window, ptpf;   // ptpf: prefetch the page-table rows into L2 (small tables)
  int off32;       // both caches < 2^32 bytes: 32-bit row offsets in the gather fast path
  int ptper;       // page-table prefetch: bytes per CTA slice of a request's row (host-computed, 16-B multiple)
  float sc_log2, eps;
  const int* seq_lens;
  const int* page_table;
  const __nv_bfloat16* qkv;
  const float* inv_freq;
  const float* k_scale;
  const float* v_scale;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  __nv_bfloat16* out;
  float* acc;      // global merge: [nvq][16][64] then [nvq][16], zero between calls
  int* counters;   // global merge: [nvq], zero between calls
  int nvq;         // virtual requests (request, KV pair, token)
  int kv_mb2;      // 2 MB pages spanned by each cache tensor (from its shape)
};

DEVI uint32_t su32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prm(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
DEVI void mma8(float (&c)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {   // rows 8..15 of A are zero
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
DEVI void mmaV(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void hmma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t h2f(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r; }
// two E4M3 (low / high byte of a 16-bit half) -> f16x2, exact
DEVI uint32_t e4lo(uint32_t w) { uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n" : "=r"(r) : "r"(w)); return r; }
DEVI uint32_t e4hi(uint32_t w) { uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;}\n" : "=r"(r) : "r"(w)); return r; }
DEVI uint32_t pk4(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      " mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
DEVI void cp16(uint32_t dst, const void* src, uint32_t n) {
#ifdef DSL_CA
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
#endif
}
DEVI void cp16f(uint32_t dst, const void* src) {   // full row: no zero-fill operand
#ifdef DSL_CA
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#endif
}
DEVI void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
// A call ptxas cannot see into: it does not move instructions across a CALL, while it does move ld.global.nc loads
// across bar.sync (read-only loads need no ordering) - the call keeps the early loads in front of the K/V gathers.
__device__ __noinline__ void pin_schedule() { asm volatile("" ::: "memory"); }
template <int N> DEVI void waitg() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DEVI void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI void ldsm2t(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
DEVI void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI int ldv_s32(const int* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEVI uint32_t ldv_u32(const void* p) { uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEVI float ldv_f32(const float* p) { float v; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
DEVI uint2 ldv_v2(const void* p) { uint2 v; asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DEVI uint4 ldv_v4(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
DEVI uint32_t swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI float blo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
DEVI uint32_t e4x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
DEVI void rope_sincos(float ang, float& sn, float& cn) {   // fp32 angle, reduced mod 2 pi in double
  const double a = (double)ang;
  const double k = rint(a * 0.15915494309189535);
  const float r = (float)fma(-k, 6.283185307179586, a);
  __sincosf(r, &sn, &cn);   // |r| <= pi: abs error ~1e-6 (the accurate sincosf costs ~1 us of latency here)
}
DEVI void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI uint32_t mapa(uint32_t a, int rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEVI void push2(uint32_t ra, float x, float y, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(ra), "f"(x), "f"(y), "r"(rb) : "memory");
}
DEVI void st2c(uint32_t ra, float x, float y) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(ra), "f"(x), "f"(y) : "memory");
}
DEVI void st1c(uint32_t ra, float x) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(ra), "f"(x) : "memory"); }
DEVI void push1(uint32_t ra, float x, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(x)), "r"(rb) : "memory");
}

template <int LQ, int G, bool ROPE, bool CLU, int NW>
__global__ void __launch_bounds__(NW * 32, 1) kern(const Params p) {
#ifdef DSL_VEARLY
  constexpr bool VE = true;
#else
  constexpr bool VE = false;
#endif
  constexpr int NTH = NW * 32;
  constexpr int PARTS = NW;     // key parts per CTA: warp (h, part) owns KV head h's rows over one part
  constexpr int NK = ((2048 + G - 1) / G + 127) / 128 * 128;   // most keys per CTA (window 2048), padded to 128 (G = 3: 768)
  constexpr int NH = NK / PARTS;    // keys of one part (computed by its two warps, gathered by them too)
  constexpr int TK = NH < 64 ? NH : (NH % 64 == 0 ? 64 : 32);   // keys per tile (G = 6: 96-key parts in 32-key tiles)
  constexpr int NTT = NH / TK;      // tiles per part
  constexpr int NTN = TK / 8;       // n-tiles per tile
  constexpr int HK = TK;        // keys of a tile gathered by one warp
  constexpr int RPO = CLU ? (8 + G - 1) / G : 16;   // rows finalized per CTA (G = 3: 6, 6, 4; global merge: all 16)
#ifdef DSL_PM
  constexpr int NS = G;             // cluster partials per row (the key parts are added inside the CTA first)
#else
  constexpr int NS = PARTS * G;     // cluster partials per row
#endif
  constexpr int REC = 68;           // floats per partial record
  // G = 6 / 7 (2 CTAs/SM plans): the part partials go into the part's own finished K/V tiles (-15 KB: 101 KB fits twice)
  constexpr bool PAL = CLU && (G == 6 || G == 7);
  static_assert(NH % TK == 0, "tiles");
  static_assert(!CLU || RPO <= NW, "cluster path: one owner warp per finalized row");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sK = smem;
  uint8_t* sV = smem + NK * 128;
  uint8_t* s_new = sV + NK * 128;                                  // [LQ][K 128 B | V 128 B]
  float* s_recv = reinterpret_cast<float*>(s_new + LQ * 256);      // CLU: [RPO][NS][REC]; global: gates [16][64] bf16
  float* s_recvL = s_recv + (CLU ? RPO * NS * REC : 512);          // CLU: [RPO][NS]
  uint64_t* s_bar = reinterpret_cast<uint64_t*>(s_recvL + (CLU ? ((RPO * NS + 3) & ~3) : 4));   // keep 16-B alignment below
  float2* s_rope = reinterpret_cast<float2*>(s_bar + 2);           // [LQ][32] (cos, sin) of positions s + j
  int* s_flag = reinterpret_cast<int*>(s_rope + LQ * 32);
  float* s_part = reinterpret_cast<float*>(s_flag + 4);              // [2 heads][PARTS - 1][32 lanes][20] part partials
  TS(0);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int h = 0, half = warp;   // half = key part
  const int v = blockIdx.x / G;
  int c = blockIdx.x - v * G;
  if (CLU) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
  const int vr = v / LQ, jt = v - vr * LQ;
  const int b = vr / 2, hp = vr - b * 2;
  // Verify: skip the redundant clamp when every rank's first output row is <=16.
  // Keep the established decode instruction schedule; empty-owner ranks still clamp to zero.
  const int nrows = CLU ? ((LQ > 1 && (G - 1) * RPO <= 8) ? min(RPO, 8 - c * RPO)
                                                          : max(0, min(RPO, 8 - c * RPO))) : 16;
  if (CLU) {
    if (tid == 0) {   // the receive barrier: one local arrival with the expected bytes, completed by the pushes
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(s_bar)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // relaxed arrive: fence.mbarrier_init already orders the init (a .release arrive costs a GPU-scope MEMBAR)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // waited for before the first push
  }

  // ---- loads that need nothing but the parameters (volatile: they stay in front of the gathers)
  const int s = ldv_s32(p.seq_lens + b);
#ifndef DSL_PTPF_TID
#define DSL_PTPF_TID 0
#endif
  // (att-1's idea, att-6's measurement) the request's WHOLE page-table row into L2, split over the request's CTAs: the
  // addresses come from the shape only (the same work whatever seq is); the window's entries, loaded once seq is
  // known, then hit L2 or merge with the in-flight fill. Issued after the issuing thread's own independent loads
  // (DSL_PTPF_LATE). Keep the (runtime) branch even when the prefetch is off: it is the basic-block boundary that pins
  // the early loads in front of the gathers (ptxas moves ld.global.nc past cp.async otherwise, asm volatile or not; the
  // DSL_PROF stamps hide this because their own branches pin the loads - check the plain build's SASS).
  auto ptpf_issue = [&]() {
    if (p.ptpf && tid == DSL_PTPF_TID) {
#ifdef DSL_PTPF_HOSTPER
      // 32-bit math only (the table is <= 1 MB when ptpf is set) and the slice size from the host: no 64-bit division
      // in the issuing warp's prologue
      const int ci = (hp * LQ + jt) * G + c;
      const int tb = (p.nvq / (2 * LQ)) * p.max_pages * 4 & ~15;
      const int r0 = (b * p.max_pages * 4) & ~15;
      const int r1 = min(tb, ((b + 1) * p.max_pages * 4 + 15) & ~15);
      const int c0 = r0 + ci * p.ptper, c1 = min(r1, c0 + p.ptper);
      if (c1 > c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(p.page_table) + c0), "r"(c1 - c0) : "memory");
#else
      const int nch = 2 * LQ * G, ci = (hp * LQ + jt) * G + c;
      const long long tb = (long long)(p.nvq / (2 * LQ)) * p.max_pages * 4;      // table bytes
      const long long r0 = ((long long)b * p.max_pages * 4) & ~15ll;
      const long long r1 = min(tb & ~15ll, ((long long)(b + 1) * p.max_pages * 4 + 15) & ~15ll);
      const long long per = (((r1 - r0) / nch) + 15) & ~15ll;
      const long long c0 = r0 + ci * per, c1 = min(r1, c0 + per);
      if (c1 > c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(p.page_table) + c0), "r"((int)(c1 - c0)) : "memory");
#endif
    }
  };
#if !defined(DSL_PTPF_LATE) && !defined(DSL_PTPF_NONE)
  ptpf_issue();
#endif
#ifdef DSL_TLB
  // warm the address translation of both cache tensors (one line per 2 MB, extent from the shape) while seq_len and
  // the page entries are in flight
  for (int i = c * NTH + tid; i < p.kv_mb2; i += G * NTH) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.k_cache + ((long long)i << 21)));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.v_cache + ((long long)i << 21)));
  }
#endif
  const int* pt_b = p.page_table + (long long)b * p.max_pages;
  const __nv_bfloat16* xblk = p.qkv + (long long)b * LQ * p.row_elems;
  const __nv_bfloat16* xrow = xblk + (long long)jt * p.row_elems;
  uint2 qr[4];
  {
    const __nv_bfloat16* qs = xrow + (8 * hp + 8 * h + gid) * 64 + 4 * tig;
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = ldv_v2(qs + 16 * i);
  }
  const float invf = ROPE ? ldv_f32(p.inv_freq + lane) : 0.f;
  const float kscale = ldv_f32(p.k_scale), vscale = ldv_f32(p.v_scale);
  // new K/V rows of the block tokens (thread = token nj, row nr: K head 0/1, V head 0/1, 16-dim part np)
  const int nj = (LQ == 1) ? 0 : (tid >> 4), nr = 2 * ((tid >> 2) & 1), np = tid & 3;
  const bool nact = (LQ == 1) ? (tid < 8) : (tid < 128 && nj <= jt);
  uint4 nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = nx0;
  long long crow = 0;   // the token's cache row (loaded now: after the gathers it would queue behind them)
  if (nact) asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(crow) : "l"(p.cache_loc + (long long)b * LQ + jt));
  if (nact) {
    const uint4* src = reinterpret_cast<const uint4*>(xblk + (long long)nj * p.row_elems +
                                                      (16 + (nr >> 1) * 2 + hp + (nr & 1)) * 64 + np * 16);
    nx0 = ldv_v4(src);
    nx1 = ldv_v4(src + 1);
  }
  const __nv_bfloat16* gbase = xrow + (16 + 2 * 2) * 64 + (8 * hp) * 64;
  uint32_t gate = 0u;
  uint4 gate4 = make_uint4(0u, 0u, 0u, 0u);
  if (CLU) { if (warp < nrows) gate = ldv_u32(gbase + (c * RPO + warp) * 64 + 2 * lane); }
  else if (tid < 128) gate4 = ldv_v4(gbase + (tid >> 3) * 64 + (tid & 7) * 8);   // all 16 rows (any CTA may finalize)
#if defined(DSL_PTPF_LATE) && !defined(DSL_PTPF_NONE)
  ptpf_issue();
#endif
#if defined(DSL_PIN_CALL)
  pin_schedule();
#elif defined(DSL_PIN_CALL1)
  if (tid == 0) pin_schedule();   // the call's position pins the schedule for every thread; only one thread pays it
#elif defined(DSL_PIN_CTA)
  // explicit pin: ptxas never moves memory operations across a barrier, so the early loads above stay in front of the
  // K/V gathers below (they are issued, not waited for)
  bar_named(14, NTH);
#elif defined(DSL_PIN_WARP)
  bar_named(14 - (warp & 1), 32);   // per-warp barrier (count 32): a scheduling fence without cross-warp waiting
#endif

  // ---- this CTA's key range [kbeg, kend) of the token's window; positions >= s are the block's new rows
  TSV(1, s);
  const int pos = s + jt;
  const int lo = max(0, pos + 1 - p.window);
  const int K = pos + 1 - lo;
  const int kbeg = lo + (c * K) / G, kend = lo + ((c + 1) * K) / G;
  const int nk = kend - kbeg;
  const int kold = max(0, min(kend, s) - kbeg);
  // gathering: warp (h, part) loads keys NH part + TK t + HK h + [0, HK) of every tile t
  int pe[NTT];
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
    const int r = NH * half + TK * t + HK * h + lane;
    pe[t] = (lane < HK && r < kold) ? ldv_s32(pt_b + kbeg + r) : 0;
  }
  // decode with the page entries coming from DRAM (no page-table prefetch): the queries' RoPE + RMS-norm + FP8
  // rounding needs only the early loads and pos, so it runs while the entries are in flight instead of after the
  // gathers' issue (at 2 CTAs/SM the late prep put the slowest CTAs' first tile at q-done + 0.2us - att-6's timeline)
  float rc = 1.f, rsn = 0.f;
  uint32_t qh[8];
  auto qprep = [&]() {
    float x[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[4 * i] = blo(qr[i].x); x[4 * i + 1] = bhi(qr[i].x); x[4 * i + 2] = blo(qr[i].y); x[4 * i + 3] = bhi(qr[i].y);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(DSF, ss, 1);
    ss += __shfl_xor_sync(DSF, ss, 2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rs;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) {   // pair (4 tig + 16 i + 2 j, +1): frequency 2 tig + 8 i + j
        const float cn = __shfl_sync(DSF, rc, 2 * tig + 8 * i + j), sn = __shfl_sync(DSF, rsn, 2 * tig + 8 * i + j);
        if (ROPE) {
          const float ev = x[4 * i + 2 * j], od = x[4 * i + 2 * j + 1];
          x[4 * i + 2 * j] = ev * cn - od * sn;
          x[4 * i + 2 * j + 1] = ev * sn + od * cn;
        }
      }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t q8 = e4x2(x[4 * i], x[4 * i + 1]) | (e4x2(x[4 * i + 2], x[4 * i + 3]) << 16);
      qh[2 * i] = e4lo(q8);       // FP8-rounded query in f16 (exact): dims 16i + 4tig, +1
      qh[2 * i + 1] = e4hi(q8);   //                                   dims 16i + 4tig + 2, +3
    }
  };
#ifdef DSL_EARLYQ   // measured neutral at the full 2048-key window (B=4..30 within +-1%): off
  const bool early_q = (LQ == 1) && !p.ptpf;
#else
  const bool early_q = false;
#endif
  if (early_q) {
    if (ROPE) rope_sincos((float)pos * invf, rsn, rc);
    qprep();
  }
  TSV(2, pe[0]);
#ifdef DSL_PROF
  { int x_ = pe[0]; for (int t_ = 1; t_ < NTT; ++t_) x_ ^= pe[t_]; if ((lane & 31) == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) : "r"(x_) : "memory"); g_dbg[512 * 16 + blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + 13] = t_; } }
#endif
  if (CLU && tid == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(s_bar)), "r"(nrows * NS * 65 * 4) : "memory");
  if (!CLU && tid < 128) *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(s_recv) + tid * 16) = gate4;   // gates [16][64]

  // ---- per tile: K rows (one group), then V rows (one group); lane: rows (lane >> 3) + 4e, 16-byte chunk lane & 3
  const long long rb = (long long)2 * 64;
  const int hb = hp * 64;
  const uint32_t sKs = su32(sK), sVs = su32(sV);
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
#ifdef DSL_FASTISSUE
    // (att-4's / att-1's finding) warp-uniform fast path when every row of this warp's slice is a cached key: 32-bit
    // offsets and plain cp.async without the zero-fill operand; the general form below stays for partial slices
    if (p.off32 && NH * half + TK * t + HK * h + HK <= kold) {
      uint32_t go[HK / 8];
#pragma unroll
      for (int e = 0; e < HK / 8; ++e) {
        const int rr = (lane >> 2) + 8 * e;
        go[e] = (uint32_t)__shfl_sync(DSF, pe[t], rr) * (uint32_t)rb + (uint32_t)(hb + 16 * (lane & 3));
        cp16f(sKs + swz(NH * half + TK * t + HK * h + rr, lane & 3), p.k_cache + go[e]);
      }
      commit();
#pragma unroll
      for (int e = 0; e < HK / 8; ++e)
        cp16f(sVs + swz(NH * half + TK * t + HK * h + (lane >> 2) + 8 * e, lane & 3), p.v_cache + go[e]);
      commit();
      continue;
    }
#endif
    long long goff[HK / 8];
#pragma unroll
    for (int e = 0; e < HK / 8; ++e) {
      const int rr = (lane >> 2) + 8 * e;
      const int row = __shfl_sync(DSF, pe[t], rr);
      goff[e] = (long long)row * rb + hb + 16 * (lane & 3);
      const int r = NH * half + TK * t + HK * h + rr;
      cp16(sKs + swz(r, lane & 3), p.k_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
#pragma unroll
    for (int e = 0; e < HK / 8; ++e) {
      const int r = NH * half + TK * t + HK * h + (lane >> 2) + 8 * e;
      cp16(sVs + swz(r, lane & 3), p.v_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
  }
  TS(3);
  TW(12);

  // ---- while the rows are in flight: the RoPE table (lane = frequency), the queries, the block's new rows
#ifdef DSL_VTAB
  // verify blocks: one sincos per thread fills the block's whole (position, frequency) table first; the query's (cos, sin)
  // and the new rows' come from it (the new-row CTA no longer runs a second sincos chain after the query's)
  constexpr bool VTAB = (LQ > 1) && (NTH >= 32 * LQ);
  if (VTAB && ROPE) {
    if (NTH == 32 * LQ || tid < 32 * LQ) {   // omit the thread guard when the whole CTA contributes
      float sn, cn;
      rope_sincos((float)(s + (tid >> 5)) * invf, sn, cn);   // position s + tid / 32, frequency tid & 31 = lane
      s_rope[tid] = make_float2(cn, sn);
    }
    __syncthreads();
    const float2 cs = s_rope[jt * 32 + lane];
    rc = cs.x; rsn = cs.y;
  } else if (ROPE && !early_q) {
    rope_sincos((float)pos * invf, rsn, rc);
  }
#else
  constexpr bool VTAB = false;
  if (ROPE && !early_q) rope_sincos((float)pos * invf, rsn, rc);
#endif
  if (!early_q) qprep();
  const bool newrows = kend > s;   // this CTA's range holds new rows (CTA-uniform)
  // decode: the new token sits at the query's position, so its K row takes (cos, sin) from this warp's table by shuffle
  float ncs[8], nsn[8];
  if (LQ == 1 && ROPE && newrows && warp == 0) {
#pragma unroll
    for (int e = 0; e < 8; ++e) { ncs[e] = __shfl_sync(DSF, rc, (lane & 3) * 8 + e); nsn[e] = __shfl_sync(DSF, rsn, (lane & 3) * 8 + e); }
  }
  if (LQ > 1 && ROPE && newrows && !VTAB) {
#pragma unroll
    for (int e = tid; e < 32 * LQ; e += NTH) {
      float sn, cn;
      rope_sincos((float)(s + (e >> 5)) * invf, sn, cn);   // frequency e & 31 = lane
      s_rope[e] = make_float2(cn, sn);
    }
    __syncthreads();
  }
  if (newrows && nact) {   // build them (the CTA holding pos also stores them in the cache)
    float x[16];
    const uint32_t w[8] = {nx0.x, nx0.y, nx0.z, nx0.w, nx1.x, nx1.y, nx1.z, nx1.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) { x[2 * e] = blo(w[e]); x[2 * e + 1] = bhi(w[e]); }
    const bool isv = nr >= 2;
    float ss = 0.f;   // every thread of the half-warp takes part in the shuffles (V rows ignore the result)
#pragma unroll
    for (int e = 0; e < 16; ++e) ss = fmaf(x[e], x[e], ss);
    const uint32_t hmask = 0xffu;
    ss += __shfl_xor_sync(hmask, ss, 1);
    ss += __shfl_xor_sync(hmask, ss, 2);
    const float scl = isv ? 1.f / vscale : rsqrtf(ss * (1.f / 64.f) + p.eps) / kscale;
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= scl;
    if (ROPE && !isv) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float2 cs = (LQ == 1) ? make_float2(ncs[e], nsn[e]) : s_rope[nj * 32 + np * 8 + e];
        const float ev = x[2 * e], od = x[2 * e + 1];
        x[2 * e] = ev * cs.x - od * cs.y;
        x[2 * e + 1] = ev * cs.y + od * cs.x;
      }
    }
    uint4 q8;
    q8.x = e4x2(x[0], x[1]) | (e4x2(x[2], x[3]) << 16);
    q8.y = e4x2(x[4], x[5]) | (e4x2(x[6], x[7]) << 16);
    q8.z = e4x2(x[8], x[9]) | (e4x2(x[10], x[11]) << 16);
    q8.w = e4x2(x[12], x[13]) | (e4x2(x[14], x[15]) << 16);
    const int off = (nr & 1) * 64 + np * 16;
    *reinterpret_cast<uint4*>(s_new + nj * 256 + (isv ? 128 : 0) + off) = q8;
    if (nj == jt && kbeg <= pos && pos < kend) {
      *reinterpret_cast<uint4*>((isv ? p.v_cache : p.k_cache) + crow * rb + hb + off) = q8;
    }
  }
  TS(4);
  __syncthreads();   // s_new, gates
  TS(5);

  // new rows of tile t inside this warp's gather range: relative keys [max(kold, g0), min(nk, g0 + HK))
  auto patch = [&](uint8_t* tile, int which, int t) {
    const int g0 = NH * half + TK * t + HK * h;
    const int pr0 = max(kold, g0), pr1 = min(nk, g0 + HK);
    for (int q = lane; q < (pr1 - pr0) * 4; q += 32) {
      const int r = pr0 + (q >> 2), ch = q & 3;
      *reinterpret_cast<uint4*>(tile + swz(r, ch)) = *reinterpret_cast<const uint4*>(s_new + (kbeg + r - s) * 256 + which * 128 + 16 * ch);
    }
  };

  // ---- tiles: QK (f16, K converted per chunk), online softmax (row gid), PV (f16 P, V^T via ldmatrix.trans)
  const float scl2 = p.sc_log2 * kscale;
  float m = NEG_INF, lsum = 0.f;
#ifdef DSL_QKT
  float mA = NEG_INF, mB = NEG_INF, lA = 0.f, lB = 0.f;   // heads 2 tig, 2 tig + 1 (S^T layout: keys on rows)
#endif
  float o[4][4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
    const int kb = NH * half + TK * t;   // first key of the tile (relative)
    if (t == 0) waitg<2 * NTT - 1>(); else if (t == 1) waitg<(2 * NTT - 3 > 0 ? 2 * NTT - 3 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 5 > 0 ? 2 * NTT - 5 : 0)>(); else if (t == 3) waitg<(2 * NTT - 7 > 0 ? 2 * NTT - 7 : 0)>();
    else waitg<0>();
    if (t == 0) TS(6);
    if (t == 0) TW(0);
    patch(sK, 0, t);
    bar_named(1 + half, 32);
    if (t == 0) TW(1);
#ifdef DSL_QKT
    // S^T = K Q^T: A = 16 keys x 16 dims (all MMA rows used), B = Q^T (the query fragments as they are) -> half the
    // HMMAs of S = Q K^T with its 8 zero rows. sT[m2]: (key 16 m2 + gid | + 8, heads 2 tig / 2 tig + 1)
    constexpr int NM = TK / 16;
    float sT[NM][4];
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      sT[m2][0] = sT[m2][1] = sT[m2][2] = sT[m2][3] = 0.f;
      uint32_t ka[4], kc[4];
      ldsm4(sKs + swz(kb + 16 * m2 + (lane & 7), 4 * h + (lane >> 3)), ka[0], ka[1], ka[2], ka[3]);
      ldsm4(sKs + swz(kb + 16 * m2 + 8 + (lane & 7), 4 * h + (lane >> 3)), kc[0], kc[1], kc[2], kc[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        hmma(sT[m2], e4lo(ka[i]), e4lo(kc[i]), e4hi(ka[i]), e4hi(kc[i]), qh[2 * i], qh[2 * i + 1]);
    }
#else
    float sc_[NTN][4];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) {
      sc_[nt][0] = sc_[nt][1] = sc_[nt][2] = sc_[nt][3] = 0.f;
      uint32_t kr[4];
      ldsm4(sKs + swz(kb + 8 * nt + (lane & 7), 4 * h + (lane >> 3)), kr[0], kr[1], kr[2], kr[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i)   // chunk i = dims 16i..: k order permuted the same way as the query fragments
        hmma(sc_[nt], qh[2 * i], 0u, qh[2 * i + 1], 0u, e4lo(kr[i]), e4hi(kr[i]));
    }
#endif
    uint32_t vf[TK / 16][4][4];   // [k16 step][mt]: the A fragments of V^T (f16), early-V path only
    if constexpr (VE) {
    static_assert(TK % 16 == 0, "k16 steps");
    if (t == 0) waitg<2 * NTT - 2>(); else if (t == 1) waitg<(2 * NTT - 4 > 0 ? 2 * NTT - 4 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 6 > 0 ? 2 * NTT - 6 : 0)>(); else waitg<0>();
    patch(sV, 1, t);
    bar_named(1 + half, 32);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      if (TK >= 32) {
#pragma unroll
        for (int kk = 0; kk < TK / 32; ++kk) {
          uint32_t r[4];
          ldsm4t(sVs + swz(kb + 32 * kk + 8 * (lane >> 3) + (lane & 7), 4 * h + mt), r[0], r[1], r[2], r[3]);
#pragma unroll
          for (int st = 0; st < 2; ++st) {
            const uint32_t x0 = prm(r[2 * st], 0u, 0x3120), x1 = prm(r[2 * st + 1], 0u, 0x3120);
            uint32_t* f = vf[(2 * kk + st) % (TK / 16)][mt];
            f[0] = e4lo(x0); f[1] = e4hi(x0); f[2] = e4lo(x1); f[3] = e4hi(x1);
          }
        }
      } else {   // one k16 step: ldmatrix.x2.trans of keys kb .. kb + 15
        uint32_t r[2];
        ldsm2t(sVs + swz(kb + (lane & 15), 4 * h + mt), r[0], r[1]);
        const uint32_t x0 = prm(r[0], 0u, 0x3120), x1 = prm(r[1], 0u, 0x3120);
        vf[0][mt][0] = e4lo(x0); vf[0][mt][1] = e4hi(x0); vf[0][mt][2] = e4lo(x1); vf[0][mt][3] = e4hi(x1);
      }
    }
    }   // VE
#ifdef DSL_QKT
    if (kb + TK > nk) {
#pragma unroll
      for (int m2 = 0; m2 < NM; ++m2) {
        const int kr = kb + 16 * m2 + gid;
        if (kr >= nk) sT[m2][0] = sT[m2][1] = NEG_INF;
        if (kr + 8 >= nk) sT[m2][2] = sT[m2][3] = NEG_INF;
      }
    }
    float xA = NEG_INF, xB = NEG_INF;
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) { xA = fmaxf(xA, fmaxf(sT[m2][0], sT[m2][2])); xB = fmaxf(xB, fmaxf(sT[m2][1], sT[m2][3])); }
#pragma unroll
    for (int o2 = 4; o2 <= 16; o2 <<= 1) { xA = fmaxf(xA, __shfl_xor_sync(DSF, xA, o2)); xB = fmaxf(xB, __shfl_xor_sync(DSF, xB, o2)); }
    const float nA = fmaxf(mA, xA * scl2), nB = fmaxf(mB, xB * scl2);   // running maxima of heads 2 tig, 2 tig + 1
    const float bA = (nA == NEG_INF) ? 0.f : nA - LOG2_448, bB = (nB == NEG_INF) ? 0.f : nB - LOG2_448;
    if (t > 0) {   // rescale: the O^T columns of this thread are exactly heads 2 tig, 2 tig + 1 (no shuffles)
      const float aA = (nA == NEG_INF) ? 1.f : ex2(mA - nA), aB = (nB == NEG_INF) ? 1.f : ex2(mB - nB);
      lA *= aA; lB *= aB;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][0] *= aA; o[mt][1] *= aB; o[mt][2] *= aA; o[mt][3] *= aB; }
    }
    mA = nA; mB = nB;
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      sT[m2][0] = ex2(fmaf(sT[m2][0], scl2, -bA)); sT[m2][1] = ex2(fmaf(sT[m2][1], scl2, -bB));
      sT[m2][2] = ex2(fmaf(sT[m2][2], scl2, -bA)); sT[m2][3] = ex2(fmaf(sT[m2][3], scl2, -bB));
    }
    uint32_t pb[NTN];   // P (f16) of keys 8 j..: (head gid; keys 2 tig, 2 tig + 1) = the B fragments of PV, via movmatrix
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      const uint32_t x0 = h2f(sT[m2][0], sT[m2][1]), x1 = h2f(sT[m2][2], sT[m2][3]);   // (key, heads 2 tig..) rows
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[2 * m2]) : "r"(x0));
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[2 * m2 + 1]) : "r"(x1));
    }
#else
    if (kb + TK > nk) {
#pragma unroll
      for (int nt = 0; nt < NTN; ++nt) {
        const int kr = kb + 8 * nt + 2 * tig;
        if (kr >= nk) sc_[nt][0] = NEG_INF;
        if (kr + 1 >= nk) sc_[nt][1] = NEG_INF;
      }
    }
    float mt_[NTN];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) mt_[nt] = fmaxf(sc_[nt][0], sc_[nt][1]);
#pragma unroll
    for (int w2 = NTN / 2; w2 >= 1; w2 >>= 1)
#pragma unroll
      for (int nt = 0; nt < w2; ++nt) mt_[nt] = fmaxf(mt_[nt], mt_[nt + w2]);
    float mx = mt_[0];
    mx = fmaxf(mx, __shfl_xor_sync(DSF, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(DSF, mx, 2));
    const float mn = fmaxf(m, mx * scl2);              // running max of row gid (log2), -inf without keys
    const float bo = (mn == NEG_INF) ? 0.f : mn - LOG2_448;
    if (t > 0) {   // rescale: alpha of rows 2tig, 2tig+1 (the O^T columns of this thread)
      const float al = (mn == NEG_INF) ? 1.f : ex2(m - mn);
      lsum *= al;
      const float a0 = __shfl_sync(DSF, al, 8 * tig), a1 = __shfl_sync(DSF, al, 8 * tig + 4);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][0] *= a0; o[mt][1] *= a1; o[mt][2] *= a0; o[mt][3] *= a1; }
    }
    m = mn;
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) {
      sc_[nt][0] = ex2(fmaf(sc_[nt][0], scl2, -bo));
      sc_[nt][1] = ex2(fmaf(sc_[nt][1], scl2, -bo));
    }
    uint32_t pb[NTN];   // P (f16) of n-tile nt: keys 2 tig, 2 tig + 1 of row gid
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) pb[nt] = h2f(sc_[nt][0], sc_[nt][1]);
#endif
    if (t == 0) TSV(8, pb[0]);
    if (t == 0) TW(2);
    if constexpr (VE) {
    if (t == 0) TS(9);
    if (t == 0) TW(3);
#pragma unroll
    for (int st = 0; st < TK / 16; ++st)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        hmma(o[mt], vf[st][mt][0], vf[st][mt][1], vf[st][mt][2], vf[st][mt][3], pb[2 * st], pb[2 * st + 1]);
    } else {
    static_assert(TK >= 32, "the late-V path needs 32-key tiles");
    if (t == 0) waitg<2 * NTT - 2>(); else if (t == 1) waitg<(2 * NTT - 4 > 0 ? 2 * NTT - 4 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 6 > 0 ? 2 * NTT - 6 : 0)>(); else waitg<0>();
    patch(sV, 1, t);
    bar_named(1 + half, 32);
    if (t == 0) TS(9);
    if (t == 0) TW(3);
    // ldmatrix.trans of the FP8 rows as b16: r_j = bytes [k(2tig) d(2gid), k(2tig) d(2gid+1), k(2tig+1) d(2gid),
    // k(2tig+1) d(2gid+1)] of keys 8j..; prmt 0x3120 -> [d(2gid): k, k+1 | d(2gid+1): k, k+1]; A rows m = gid / gid + 8
    // are dims 2gid / 2gid + 1
#pragma unroll
    for (int kk = 0; kk < TK / 32; ++kk)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        uint32_t r[4];
        ldsm4t(sVs + swz(kb + 32 * kk + 8 * (lane >> 3) + (lane & 7), 4 * h + mt), r[0], r[1], r[2], r[3]);
#pragma unroll
        for (int st = 0; st < 2; ++st) {   // k16 step: keys 16 st .. of the 32
          const uint32_t x0 = prm(r[2 * st], 0u, 0x3120), x1 = prm(r[2 * st + 1], 0u, 0x3120);
          hmma(o[mt], e4lo(x0), e4hi(x0), e4lo(x1), e4hi(x1), pb[4 * kk + 2 * st], pb[4 * kk + 2 * st + 1]);
        }
      }
    }   // !VE
#ifdef DSL_QKT
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) { lA += sT[m2][0] + sT[m2][2]; lB += sT[m2][1] + sT[m2][3]; }
#else
    float lt_[NTN];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) lt_[nt] = sc_[nt][0] + sc_[nt][1];
#pragma unroll
    for (int w2 = NTN / 2; w2 >= 1; w2 >>= 1)
#pragma unroll
      for (int nt = 0; nt < w2; ++nt) lt_[nt] += lt_[nt + w2];
    lsum += lt_[0];
#endif
  }
#ifdef DSL_QKT
#pragma unroll
  for (int o2 = 4; o2 <= 16; o2 <<= 1) { lA += __shfl_xor_sync(DSF, lA, o2); lB += __shfl_xor_sync(DSF, lB, o2); }
  (void)m; (void)lsum;
#else
  float ls = lsum;
  ls += __shfl_xor_sync(DSF, ls, 1);
  ls += __shfl_xor_sync(DSF, ls, 2);
#endif

  // ---- partial of this warp: o[mt][cc] = (head 2 tig + (cc & 1), dim 16 mt + 2 gid + (cc >> 1)), scaled to the
  // fixed reference 2^(m - log2 448) so partials just add up
  TSV(10, __float_as_uint(o[3][3]));
  TW(4);
#ifdef DSL_QKT
  const float m0 = mA, m1 = mB, l0 = lA, l1 = lB;   // heads 2 tig, 2 tig + 1: already this thread's
#else
  const float m0 = __shfl_sync(DSF, m, 8 * tig), m1 = __shfl_sync(DSF, m, 8 * tig + 4);
  const float l0 = __shfl_sync(DSF, ls, 8 * tig), l1 = __shfl_sync(DSF, ls, 8 * tig + 4);
#endif
  const float f0 = (m0 == NEG_INF) ? 0.f : ex2(fminf(fmaxf(m0 - LOG2_448, -100.f), 100.f));
  const float f1 = (m1 == NEG_INF) ? 0.f : ex2(fminf(fmaxf(m1 - LOG2_448, -100.f), 100.f));
  if (CLU) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    TS(11);
    TW(5);
#ifdef DSL_PM
    // the key parts of head h add up inside the CTA (fixed reference), part 0 pushes one record per row: values in the
    // order [gid][mt][2] (dim 16 mt + 2 gid + e at (gid * 4 + mt) * 2 + e), two 16-byte pushes per row and lane
    float pv[2][4][2], pl[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float f = j ? f1 : f0;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { pv[j][mt][0] = o[mt][j] * f; pv[j][mt][1] = o[mt][2 + j] * f; }
      pl[j] = (j ? l1 : l0) * f;
    }
    // part q of head hh: s_part, or (PAL) part q's K tile (head 0) / V tile (head 1) once both warps of the part are done
    auto part_slot = [&](int hh, int q) -> float* {
      if constexpr (PAL) return reinterpret_cast<float*>((hh ? sV : sK) + q * NH * 128) + lane * 20;
      else return s_part + ((hh * (PARTS - 1) + q - 1) * 32 + lane) * 20;
    };
    static_assert(!PAL || NH * 128 >= 32 * 20 * 4, "part partial fits its tile");
    if (half > 0) {
      if constexpr (PAL) bar_named(1 + half, 32);
      float* hs = part_slot(h, half);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        *reinterpret_cast<float4*>(hs + j * 8) = make_float4(pv[j][0][0], pv[j][0][1], pv[j][1][0], pv[j][1][1]);
        *reinterpret_cast<float4*>(hs + j * 8 + 4) = make_float4(pv[j][2][0], pv[j][2][1], pv[j][3][0], pv[j][3][1]);
      }
      hs[16] = pl[0]; hs[17] = pl[1];
    }
    bar_named(1 + PARTS + h, 32 * PARTS);
    TW(6);
    if (half > 0 && warp >= nrows) return;   // part warps that own no output row are done
    if (half == 0) {
#pragma unroll
    for (int q = 1; q < PARTS; ++q) {
      const float* hs = part_slot(h, q);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float4 u0 = *reinterpret_cast<const float4*>(hs + j * 8), u1 = *reinterpret_cast<const float4*>(hs + j * 8 + 4);
        pv[j][0][0] += u0.x; pv[j][0][1] += u0.y; pv[j][1][0] += u0.z; pv[j][1][1] += u0.w;
        pv[j][2][0] += u1.x; pv[j][2][1] += u1.y; pv[j][3][0] += u1.z; pv[j][3][1] += u1.w;
      }
      pl[0] += hs[16]; pl[1] += hs[17];
    }
    TW(8);
    const int sw = c;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row16 = 8 * h + 2 * tig + j;
      const int owner = row16 / RPO, rl = row16 - owner * RPO;
      const uint32_t rbar = mapa(su32(s_bar), owner);
      const uint32_t rrec = mapa(su32(s_recv + (rl * NS + sw) * REC), owner) + gid * 32;
      if (j == 0) TW(9);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec), "f"(pv[j][0][0]), "f"(pv[j][0][1]), "f"(pv[j][1][0]), "f"(pv[j][1][1]), "r"(rbar) : "memory");
      if (j == 0) TW(10);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec + 16), "f"(pv[j][2][0]), "f"(pv[j][2][1]), "f"(pv[j][3][0]), "f"(pv[j][3][1]), "r"(rbar) : "memory");
      if (gid == 0) push1(mapa(su32(s_recvL + rl * NS + sw), owner), pl[j], rbar);
    }
    }   // half == 0
#else
    const int sw = PARTS * c + half;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row16 = 8 * h + 2 * tig + j;
      const int owner = row16 / RPO, rl = row16 - owner * RPO;
      const float f = j ? f1 : f0;
      const uint32_t rbar = mapa(su32(s_bar), owner);
      const uint32_t rrec = mapa(su32(s_recv + (rl * NS + sw) * REC), owner);
#ifdef DSL_STB
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) st2c(rrec + (16 * mt + 2 * gid) * 4, o[mt][j] * f, o[mt][2 + j] * f);
      if (gid == 0) st1c(mapa(su32(s_recvL + rl * NS + sw), owner), (j ? l1 : l0) * f);
      (void)rbar;
#else
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) push2(rrec + (16 * mt + 2 * gid) * 4, o[mt][j] * f, o[mt][2 + j] * f, rbar);
      if (gid == 0) push1(mapa(su32(s_recvL + rl * NS + sw), owner), (j ? l1 : l0) * f, rbar);
#endif
    }
#endif
    TS(12);
    TW(7);
#ifdef DSL_STB
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp >= RPO) return;
#else
    // ---- owner: rows c * RPO + warp
    if (warp >= nrows) return;
#ifdef DSL_FIN2
    const float sg0 = __fdividef(1.f, 1.f + __expf(-blo(gate))), sg1 = __fdividef(1.f, 1.f + __expf(-bhi(gate)));
#endif

#ifdef DSL_PIN_FIN
    if (lane == 0) pin_schedule();   // keeps the FIN2 sigmoids above (ptxas sinks them below the wait loop otherwise)
#endif
    asm volatile("{\n .reg .pred q;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W_%=;\n}"
                 :: "r"(su32(s_bar)) : "memory");
#endif
    TS(13);
#ifdef DSL_PM
    const float* rp = s_recv + warp * NS * REC + ((lane & 7) * 4 + (lane >> 3)) * 2;
#else
    const float* rp = s_recv + warp * NS * REC + 2 * lane;
#endif
    float axs[4] = {0.f, 0.f, 0.f, 0.f}, ays[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int u = 0; u < NS; ++u) {
      const float2 t2 = *reinterpret_cast<const float2*>(rp + u * REC);
      axs[u & 3] += t2.x; ays[u & 3] += t2.y;
    }
    float ax = (axs[0] + axs[1]) + (axs[2] + axs[3]), ay = (ays[0] + ays[1]) + (ays[2] + ays[3]);
#if defined(DSL_FIN2)
    float L;
    {   // every lane sums all the records' L (broadcast reads, no shuffles)
      float ls4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int u = 0; u < NS; ++u) ls4[u & 3] += s_recvL[warp * NS + u];
      L = (ls4[0] + ls4[1]) + (ls4[2] + ls4[3]);
    }
#else
    float L = (lane < NS) ? s_recvL[warp * NS + lane] : 0.f;
    if (NS > 32) L += s_recvL[warp * NS + 32 + lane];
#pragma unroll
    for (int o2 = 16; o2 >= 1; o2 >>= 1) L += __shfl_xor_sync(DSF, L, o2);
#endif
#ifdef DSL_FIN2
    const float inv = (L > 0.f) ? __fdividef(vscale, L) : 0.f;
#else
    const float inv = (L > 0.f) ? vscale / L : 0.f;
#endif
    ax *= inv; ay *= inv;   // normalize first: the fixed-reference sums can be ~2^60, their squares would overflow
    float ss = ax * ax + ay * ay;
#pragma unroll
    for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(DSF, ss, o2);
    const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
#if defined(DSL_FIN2)
    const float y0 = ax * rstd * sg0, y1 = ay * rstd * sg1;
#else
    const float y0 = __fdividef(ax * rstd, 1.f + __expf(-blo(gate)));
    const float y1 = __fdividef(ay * rstd, 1.f + __expf(-bhi(gate)));
#endif
    __nv_bfloat162 o2v = __floats2bfloat162_rn(y0, y1);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * 16 + 8 * hp + c * RPO + warp) * 64 + 2 * lane) = o2v;
    TS(14);
  } else {
    // ---- global merge: the key parts of each head add up in smem, part 0 adds the CTA's scaled partial into the
    // request's accumulator (fixed reference: plain sums) and CTA 0 of the request (a spinning finalizer; the grid is
    // within the SM count, so every CTA is resident) waits for the counter, finalizes and clears the accumulator
    float* acc = p.acc + (long long)v * 16 * 64;
    float* accL = p.acc + (long long)p.nvq * 16 * 64 + v * 16;
    float pv[2][4][2], pl[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float f = j ? f1 : f0;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { pv[j][mt][0] = o[mt][j] * f; pv[j][mt][1] = o[mt][2 + j] * f; }
      pl[j] = (j ? l1 : l0) * f;
    }
    if (PARTS > 1) {
      if (half > 0) {
        float* hs = s_part + ((h * (PARTS - 1) + half - 1) * 32 + lane) * 20;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          *reinterpret_cast<float4*>(hs + j * 8) = make_float4(pv[j][0][0], pv[j][0][1], pv[j][1][0], pv[j][1][1]);
          *reinterpret_cast<float4*>(hs + j * 8 + 4) = make_float4(pv[j][2][0], pv[j][2][1], pv[j][3][0], pv[j][3][1]);
        }
        hs[16] = pl[0]; hs[17] = pl[1];
      }
      bar_named(1 + PARTS + h, 32 * PARTS);
      if (half == 0) {
#pragma unroll
        for (int q = 1; q < PARTS; ++q) {
          const float* hs = s_part + ((h * (PARTS - 1) + q - 1) * 32 + lane) * 20;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float4 u0 = *reinterpret_cast<const float4*>(hs + j * 8), u1 = *reinterpret_cast<const float4*>(hs + j * 8 + 4);
            pv[j][0][0] += u0.x; pv[j][0][1] += u0.y; pv[j][1][0] += u0.z; pv[j][1][1] += u0.w;
            pv[j][2][0] += u1.x; pv[j][2][1] += u1.y; pv[j][3][0] += u1.z; pv[j][3][1] += u1.w;
          }
          pl[0] += hs[16]; pl[1] += hs[17];
        }
      }
    }
    if (half == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int row16 = 8 * h + 2 * tig + j;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(acc + row16 * 64 + 16 * mt + 2 * gid),
                       "f"(pv[j][mt][0]), "f"(pv[j][mt][1]) : "memory");
        if (gid == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(accL + row16), "f"(pl[j]) : "memory");
      }
    }
    TS(11);
    __syncthreads();
    if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.counters + v) : "memory");
    TS(12);
    if (c != 0) return;
    if (tid == 0) {
      int cnt;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(cnt) : "l"(p.counters + v) : "memory");
      } while (cnt < G);
      __stcg(p.counters + v, 0);   // every arrival is in: reset for the next call
    }
    __syncthreads();
    TS(13);
    const __nv_bfloat16* sg = reinterpret_cast<const __nv_bfloat16*>(s_recv);
    for (int row16 = warp; row16 < 16; row16 += NW) {   // one row per warp, all loads of the row at once
      const float2 a2 = __ldcg(reinterpret_cast<const float2*>(acc + row16 * 64 + 2 * lane));
      const float L = __ldcg(accL + row16);
      __stcg(reinterpret_cast<float2*>(acc + row16 * 64 + 2 * lane), make_float2(0.f, 0.f));
      if (lane == 0) __stcg(accL + row16, 0.f);
      const float inv = (L > 0.f) ? vscale / L : 0.f;
      const float ax = a2.x * inv, ay = a2.y * inv;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(DSF, ss, o2);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
      const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(sg + row16 * 64 + 2 * lane);
      const float y0 = __fdividef(ax * rstd, 1.f + __expf(-__low2float(g2)));
      const float y1 = __fdividef(ay * rstd, 1.f + __expf(-__high2float(g2)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * 16 + 8 * hp + row16) * 64 + 2 * lane) =
          __floats2bfloat162_rn(y0, y1);
    }
    TS(14);
  }
}



} // namespace dsl

using KPtr=void(*)(dsl::Params);
static KPtr kern(){return dsl::kern<1,HEAD_G,true,true,HEAD_NW>;}
static cudaLaunchConfig_t config(int grid) {
  cudaLaunchConfig_t cfg={}; cfg.gridDim=dim3(grid);cfg.blockDim=dim3(HEAD_NW*32);
  cfg.dynamicSmemBytes=116*1024;cfg.stream=at::cuda::getCurrentCUDAStream();return cfg;
}
std::vector<int64_t> resources() {
  auto k=kern();cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,116*1024);
  cudaFuncSetAttribute(k,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
  cudaFuncAttributes a;cudaFuncGetAttributes(&a,k);
  auto cfg=config(HEAD_G*64);cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x=HEAD_G;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
  cfg.attrs=at;cfg.numAttrs=1;int n=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n,k,&cfg));
  return {a.numRegs,(int64_t)a.sharedSizeBytes,(int64_t)a.localSizeBytes,n};
}
void run(torch::Tensor qkv,torch::Tensor loc,torch::Tensor seq,torch::Tensor pt,
         torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,torch::Tensor inv,torch::Tensor out,
         int64_t hq,int64_t hkv,int64_t window,double scl) {
  dsl::Params p={};p.max_pages=pt.size(1);p.row_elems=qkv.stride(0);p.NP=HEAD_SOLO?hkv:hkv/2;
  p.hq=hq;p.hkv=hkv;p.window=window;p.ptpf=pt.numel()*4<=(1ll<<20);
  p.off32=kc.numel()<(1ll<<32)&&vc.numel()<(1ll<<32);
  const long long rowb=pt.size(1)*4+16;const int nch=p.NP*HEAD_G;
  p.ptper=((rowb+nch-1)/nch+15)&~15ll;p.sc_log2=scl;p.eps=1e-5;
  p.seq_lens=seq.data_ptr<int>();p.page_table=pt.data_ptr<int>();p.qkv=(const __nv_bfloat16*)qkv.data_ptr();
  p.inv_freq=inv.data_ptr<float>();p.k_scale=ks.data_ptr<float>();p.v_scale=vs.data_ptr<float>();
  p.cache_loc=loc.data_ptr<int64_t>();p.k_cache=(uint8_t*)kc.data_ptr();p.v_cache=(uint8_t*)vc.data_ptr();
  p.out=(__nv_bfloat16*)out.data_ptr();p.nvq=seq.size(0)*p.NP;p.kv_mb2=(kc.numel()+(1ll<<21)-1)>>21;
  auto r=resources();TORCH_CHECK(p.nvq<=r[3],"all clusters must fit");
  auto cfg=config(p.nvq*HEAD_G);cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x=HEAD_G;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;cfg.attrs=at;cfg.numAttrs=1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,kern(),p));C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace head10

void launch_head10(torch::Tensor qkv,torch::Tensor loc,torch::Tensor seq,torch::Tensor pt,
         torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,torch::Tensor inv,torch::Tensor out,
         int64_t hq,int64_t hkv,int64_t window,double scl) {
  head10::run(qkv,loc,seq,pt,kc,vc,ks,vs,inv,out,hq,hkv,window,scl);
}
int64_t head10_maxcl(){return head10::resources()[3];}

namespace twin17 {
#define TWINHEAD_G 9
#define TWINHEAD_L 8
#define TWINHEAD_NW 8
#define TWINHEAD_SOLO 1

#define TWINHEAD_SMEM 118784
#define TWIN2_SMEM 90112   // (att-4) the kernel's own layout (90064 B incl. slack): 2 CTAs/SM
#define TWIN17_QKT
#ifndef TWIN17_NW
#define TWIN17_NW 8
#endif
#ifndef TWIN17_NOPM
#define TWIN17_PM
#endif
#ifndef TWIN17_NWV
#define TWIN17_NWV TWIN17_NW   // warps per CTA on the verify (q_len 8) cluster path
#endif
#ifndef TWIN17_NWC2
#define TWIN17_NWC2 TWIN17_NW  // warps per CTA on the decode cluster paths at natural shared memory (2 CTAs/SM)
#endif
#ifndef TWIN17_NWG67
#define TWIN17_NWG67 6      // warps per CTA of the 7- / 6-CTA decode plans (2 CTAs/SM; 6 beats 8 by ~0.3us at B=32)
#endif
#ifndef TWIN17_NOVEARLY
#define TWIN17_VEARLY       // V^T fragments built right after QK (V lands while QK runs), PV right after the softmax
#endif
#ifndef TWIN17_NOFIN2
#define TWIN17_FIN2         // owner: L summed from broadcast reads (no shuffles), sigmoid(gate) before the wait
#endif
#ifndef TWIN17_NOPTPF
#define TWIN17_PTPF         // page-table rows prefetched into L2 when the table is small (shape gate, see launch_dsl)
#endif
#ifndef TWIN17_PTPF_EARLY
#define TWIN17_PTPF_LATE    // the prefetch branch sits AFTER the early loads: that branch also keeps ptxas from sinking the
                         // query/scale/gate/cache_loc loads below the K/V LDGSTS block (checked in SASS; without it they
                         // issue after the gathers and queue behind them: verify-1 sliding +6-8%, B=2 +9%, d16 +5%)
#endif
#ifndef TWIN17_PIN_NONE
#define TWIN17_PIN_CALL1    // v3.5: one thread calls an opaque (__noinline__) function after the early loads; ptxas never moves
                         // instructions across a CALL, so the q/scale/gate/cache_loc loads stay in front of the K/V gathers
                         // (v3.4 got the same pin by accident from the prefetch's 64-bit division subroutine call)
#define TWIN17_PTPF_HOSTPER // and the prefetch slice is host-computed (32-bit device math: no division call left to rely on)
#endif
#ifndef TWIN17_NOVTAB
#define TWIN17_VTAB         // verify: one sincos per thread fills the (position, frequency) RoPE table first; the query and
                         // the new rows read it (verify-1 -1.2%, B=2 -4.5%: the new-row CTA lost its second sincos chain)
#endif
namespace dsl {

constexpr int NT = 128;
#ifdef TWIN17_PROF
__device__ long long g_dbg[512 * 16 + 512 * 128];
// per-warp stamps (lane 0): [512 CTAs][8 warps][8]
#define TWIN17_TW(k) do { if ((threadIdx.x & 31) == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) :: "memory"); g_dbg[512 * 16 + blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + (k)] = t_; } } while (0)
#define TWIN17_TS(k) do { if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) :: "memory"); g_dbg[blockIdx.x * 16 + (k)] = t_; \
  if ((k) == 0 || (k) == 14) { long long g_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_) :: "memory"); g_dbg[blockIdx.x * 16 + ((k) == 0 ? 7 : 15)] = g_; } } } while (0)
#define TWIN17_TSV(k, dep) do { if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) : "r"((int)(dep)) : "memory"); g_dbg[blockIdx.x * 16 + (k)] = t_; } } while (0)
#else
#define TWIN17_TS(k) do {} while (0)
#define TWIN17_TSV(k, dep) do {} while (0)
#define TWIN17_TW(k) do {} while (0)
#endif
constexpr float LOG2_448 = 8.807354922057604f;
constexpr float NEG_INF = -__builtin_huge_valf();
#define TWIN17_DSF 0xffffffffu

struct Params {   // fields in order of first use
  int max_pages, row_elems, NP, hq, hkv, window, ptpf;   // ptpf: prefetch the page-table rows into L2 (small tables)
  int off32;       // both caches < 2^32 bytes: 32-bit row offsets in the gather fast path
  int ptper;       // page-table prefetch: bytes per CTA slice of a request's row (host-computed, 16-B multiple)
  float sc_log2, eps;
  const int* seq_lens;
  const int* page_table;
  const __nv_bfloat16* qkv;
  const float* inv_freq;
  const float* k_scale;
  const float* v_scale;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  __nv_bfloat16* out;
  float* acc;      // global merge: [nvq][16][64] then [nvq][16], zero between calls
  int* counters;   // global merge: [nvq], zero between calls
  int nvq;         // virtual requests (request, KV pair, token)
  int kv_mb2;      // 2 MB pages spanned by each cache tensor (from its shape)
};

DEVI uint32_t su32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prm(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
DEVI void mma8(float (&c)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {   // rows 8..15 of A are zero
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
DEVI void mmaV(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void hmma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t h2f(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r; }
// two E4M3 (low / high byte of a 16-bit half) -> f16x2, exact
DEVI uint32_t e4lo(uint32_t w) { uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n" : "=r"(r) : "r"(w)); return r; }
DEVI uint32_t e4hi(uint32_t w) { uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;}\n" : "=r"(r) : "r"(w)); return r; }
DEVI uint32_t pk4(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      " mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
DEVI void cp16(uint32_t dst, const void* src, uint32_t n) {
#ifdef TWIN17_CA
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
#endif
}
DEVI void cp16f(uint32_t dst, const void* src) {   // full row: no zero-fill operand
#ifdef TWIN17_CA
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#endif
}
DEVI void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
// A call ptxas cannot see into: it does not move instructions across a CALL, while it does move ld.global.nc loads
// across bar.sync (read-only loads need no ordering) - the call keeps the early loads in front of the K/V gathers.
__device__ __noinline__ void pin_schedule() { asm volatile("" ::: "memory"); }
template <int N> DEVI void waitg() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DEVI void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI void ldsm2t(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
DEVI void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI int ldv_s32(const int* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEVI uint32_t ldv_u32(const void* p) { uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEVI float ldv_f32(const float* p) { float v; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
DEVI uint2 ldv_v2(const void* p) { uint2 v; asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DEVI uint4 ldv_v4(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
DEVI uint32_t swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI float blo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
DEVI uint32_t e4x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
DEVI void rope_sincos(float ang, float& sn, float& cn) {   // fp32 angle, reduced mod 2 pi in double
  const double a = (double)ang;
  const double k = rint(a * 0.15915494309189535);
  const float r = (float)fma(-k, 6.283185307179586, a);
  __sincosf(r, &sn, &cn);   // |r| <= pi: abs error ~1e-6 (the accurate sincosf costs ~1 us of latency here)
}
DEVI void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI uint32_t mapa(uint32_t a, int rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEVI void push2(uint32_t ra, float x, float y, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(ra), "f"(x), "f"(y), "r"(rb) : "memory");
}
DEVI void st2c(uint32_t ra, float x, float y) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(ra), "f"(x), "f"(y) : "memory");
}
DEVI void st1c(uint32_t ra, float x) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(ra), "f"(x) : "memory"); }
DEVI void push1(uint32_t ra, float x, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(x)), "r"(rb) : "memory");
}

template <int LQ, int G, bool ROPE, bool CLU, int NW>
__global__ void __launch_bounds__(NW * 32, 1) kern(const Params p) {
#ifdef TWIN17_VEARLY
  constexpr bool VE = true;
#else
  constexpr bool VE = false;
#endif
  constexpr int NTH = NW * 32;
  constexpr int PARTS = NW / 2;     // key parts per CTA: warp (h, part) owns KV head h's rows over one part
  constexpr int NK = ((2049 + G - 1) / G + 127) / 128 * 128;   // most keys per CTA (window 2048), padded to 128 (G = 3: 768)
  constexpr int NH = NK / PARTS;    // keys of one part (computed by its two warps, gathered by them too)
  constexpr int TK = NH < 64 ? NH : (NH % 64 == 0 ? 64 : 32);   // keys per tile (G = 6: 96-key parts in 32-key tiles)
  constexpr int NTT = NH / TK;      // tiles per part
  constexpr int NTN = TK / 8;       // n-tiles per tile
  constexpr int HK = TK / 2;        // keys of a tile gathered by one warp
  constexpr int RPO = CLU ? (16 + G - 1) / G : 16;   // rows finalized per CTA (G = 3: 6, 6, 4; global merge: all 16)
#ifdef TWIN17_PM
  constexpr int NS = G;             // cluster partials per row (the key parts are added inside the CTA first)
#else
  constexpr int NS = PARTS * G;     // cluster partials per row
#endif
  constexpr int REC = 68;           // floats per partial record
  // G = 6 / 7 (2 CTAs/SM plans): the part partials go into the part's own finished K/V tiles (-15 KB: 101 KB fits twice)
  constexpr bool PAL = CLU && (G == 6 || G == 7);
  static_assert(NH % TK == 0, "tiles");
  static_assert(!CLU || RPO <= NW, "cluster path: one owner warp per finalized row");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sK = smem;
  uint8_t* sV = smem + NK * 128;
  uint8_t* s_new = sV + NK * 128;                                  // [LQ][K 128 B | V 128 B]
  float* s_recv = reinterpret_cast<float*>(s_new + LQ * 256);      // CLU: [RPO][NS][REC]; global: gates [16][64] bf16
  float* s_recvL = s_recv + (CLU ? RPO * NS * REC : 512);          // CLU: [RPO][NS]
  uint64_t* s_bar = reinterpret_cast<uint64_t*>(s_recvL + (CLU ? ((RPO * NS + 3) & ~3) : 4));   // keep 16-B alignment below
  float2* s_rope = reinterpret_cast<float2*>(s_bar + 2);           // [LQ][32] (cos, sin) of positions s + j
  int* s_flag = reinterpret_cast<int*>(s_rope + LQ * 32);
  float* s_part = reinterpret_cast<float*>(s_flag + 4);              // [2 heads][PARTS - 1][32 lanes][20] part partials
  TWIN17_TS(0);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int h = warp & 1, half = warp >> 1;   // half = key part
  const int v = blockIdx.x / G;
  int c = blockIdx.x - v * G;
  if (CLU) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
  const int vr = v / (LQ / 2), jt = 2 * (v - vr * (LQ / 2));
  const int b = vr / p.NP, hp = vr - b * p.NP;
  // rows this CTA finalizes (the last cluster rank may own fewer; G = 7: rank 6 owns none). The clamp only where it can
  // bite: the other plans' kernels stay byte-identical to v3.6's (v1s / d16s SASS)
  const int nrows = CLU ? (G == 7 ? max(0, min(RPO, 16 - c * RPO)) : min(RPO, 16 - c * RPO)) : 16;
  if (CLU) {
    if (tid == 0) {   // the receive barrier: one local arrival with the expected bytes, completed by the pushes
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(s_bar)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // relaxed arrive: fence.mbarrier_init already orders the init (a .release arrive costs a GPU-scope MEMBAR)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // waited for before the first push
  }

  // ---- loads that need nothing but the parameters (volatile: they stay in front of the gathers)
  const int s = ldv_s32(p.seq_lens + b);
#ifndef TWIN17_PTPF_TID
#define TWIN17_PTPF_TID 0
#endif
  // (att-1's idea, att-6's measurement) the request's WHOLE page-table row into L2, split over the request's CTAs: the
  // addresses come from the shape only (the same work whatever seq is); the window's entries, loaded once seq is
  // known, then hit L2 or merge with the in-flight fill. Issued after the issuing thread's own independent loads
  // (TWIN17_PTPF_LATE). Keep the (runtime) branch even when the prefetch is off: it is the basic-block boundary that pins
  // the early loads in front of the gathers (ptxas moves ld.global.nc past cp.async otherwise, asm volatile or not; the
  // TWIN17_PROF stamps hide this because their own branches pin the loads - check the plain build's SASS).
  auto ptpf_issue = [&]() {
    if (p.ptpf && tid == TWIN17_PTPF_TID) {
#ifdef TWIN17_PTPF_HOSTPER
      // 32-bit math only (the table is <= 1 MB when ptpf is set) and the slice size from the host: no 64-bit division
      // in the issuing warp's prologue
      const int ci = (hp * (LQ / 2) + jt / 2) * G + c;
      const int tb = (p.nvq / (p.NP * (LQ / 2))) * p.max_pages * 4 & ~15;
      const int r0 = (b * p.max_pages * 4) & ~15;
      const int r1 = min(tb, ((b + 1) * p.max_pages * 4 + 15) & ~15);
      const int c0 = r0 + ci * p.ptper, c1 = min(r1, c0 + p.ptper);
      if (c1 > c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(p.page_table) + c0), "r"(c1 - c0) : "memory");
#else
      const int nch = p.NP * (LQ / 2) * G, ci = (hp * (LQ / 2) + jt / 2) * G + c;
      const long long tb = (long long)(p.nvq / (p.NP * (LQ / 2))) * p.max_pages * 4;      // table bytes
      const long long r0 = ((long long)b * p.max_pages * 4) & ~15ll;
      const long long r1 = min(tb & ~15ll, ((long long)(b + 1) * p.max_pages * 4 + 15) & ~15ll);
      const long long per = (((r1 - r0) / nch) + 15) & ~15ll;
      const long long c0 = r0 + ci * per, c1 = min(r1, c0 + per);
      if (c1 > c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(p.page_table) + c0), "r"((int)(c1 - c0)) : "memory");
#endif
    }
  };
#if !defined(TWIN17_PTPF_LATE) && !defined(TWIN17_PTPF_NONE)
  ptpf_issue();
#endif
#ifdef TWIN17_TLB
  // warm the address translation of both cache tensors (one line per 2 MB, extent from the shape) while seq_len and
  // the page entries are in flight
  for (int i = c * NTH + tid; i < p.kv_mb2; i += G * NTH) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.k_cache + ((long long)i << 21)));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.v_cache + ((long long)i << 21)));
  }
#endif
  const int* pt_b = p.page_table + (long long)b * p.max_pages;
  const __nv_bfloat16* xblk = p.qkv + (long long)b * LQ * p.row_elems;
  const __nv_bfloat16* xrow = xblk + (long long)(jt + h) * p.row_elems;
  uint2 qr[4];
  {
    const __nv_bfloat16* qs = xrow + (8 * hp + gid) * 64 + 4 * tig;
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = ldv_v2(qs + 16 * i);
  }
  const float invf = ROPE ? ldv_f32(p.inv_freq + lane) : 0.f;
  const float kscale = ldv_f32(p.k_scale), vscale = ldv_f32(p.v_scale);
  // new K/V rows of the block tokens (thread = token nj, row nr: K head 0/1, V head 0/1, 16-dim part np)
  const int nj = (LQ == 1) ? 0 : (tid >> 3), nr = 2 * ((tid >> 2) & 1), np = tid & 3;
  const bool nact = (LQ == 1) ? (tid < 16) : (tid < 64 && nj <= jt + 1);
  uint4 nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = nx0;
  long long crow = 0;   // the token's cache row (loaded now: after the gathers it would queue behind them)
  if (nact) asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(crow) : "l"(p.cache_loc + (long long)b * LQ + nj));
  if (nact) {
    const uint4* src = reinterpret_cast<const uint4*>(xblk + (long long)nj * p.row_elems +
                                                      (p.hq + (nr >> 1) * p.hkv + hp + (nr & 1)) * 64 + np * 16);
    nx0 = ldv_v4(src);
    nx1 = ldv_v4(src + 1);
  }
  const __nv_bfloat16* gbase = xrow + (p.hq + 2 * p.hkv) * 64 + (16 * hp) * 64;
  uint32_t gate = 0u;
  uint4 gate4 = make_uint4(0u, 0u, 0u, 0u);
  if (CLU) { if (warp < nrows) {
    const int row = c * RPO + warp;
    const __nv_bfloat16* gp = xblk + (long long)(jt + row / 8) * p.row_elems +
                             (p.hq + 2 * p.hkv + 8 * hp + row % 8) * 64;
    gate = ldv_u32(gp + 2 * lane);
  } }
  else if (tid < 128) gate4 = ldv_v4(gbase + (tid >> 3) * 64 + (tid & 7) * 8);   // all 16 rows (any CTA may finalize)
#if defined(TWIN17_PTPF_LATE) && !defined(TWIN17_PTPF_NONE)
  ptpf_issue();
#endif
#if defined(TWIN17_PIN_CALL)
  pin_schedule();
#elif defined(TWIN17_PIN_CALL1)
  if (tid == 0) pin_schedule();   // the call's position pins the schedule for every thread; only one thread pays it
#elif defined(TWIN17_PIN_CTA)
  // explicit pin: ptxas never moves memory operations across a barrier, so the early loads above stay in front of the
  // K/V gathers below (they are issued, not waited for)
  bar_named(14, NTH);
#elif defined(TWIN17_PIN_WARP)
  bar_named(14 - (warp & 1), 32);   // per-warp barrier (count 32): a scheduling fence without cross-warp waiting
#endif

  // ---- this CTA's key range [kbeg, kend) of the token's window; positions >= s are the block's new rows
  TWIN17_TSV(1, s);
  const int pos = s + jt + h;
  const int lo = max(0, s + jt + 1 - p.window);
  const int K = s + jt + 2 - lo;
  const int kbeg = lo + (c * K) / G, kend = lo + ((c + 1) * K) / G;
  const int nk = kend - kbeg;
  const int valid_lo = max(0, pos + 1 - p.window) - kbeg;
  const int valid_hi = min(kend, pos + 1) - kbeg;
  const int kold = max(0, min(kend, s) - kbeg);
  // gathering: warp (h, part) loads keys NH part + TK t + HK h + [0, HK) of every tile t
  int pe[NTT];
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
    const int r = NH * half + TK * t + HK * h + lane;
    pe[t] = (lane < HK && r < kold) ? ldv_s32(pt_b + kbeg + r) : 0;
  }
  // decode with the page entries coming from DRAM (no page-table prefetch): the queries' RoPE + RMS-norm + FP8
  // rounding needs only the early loads and pos, so it runs while the entries are in flight instead of after the
  // gathers' issue (at 2 CTAs/SM the late prep put the slowest CTAs' first tile at q-done + 0.2us - att-6's timeline)
  float rc = 1.f, rsn = 0.f;
  uint32_t qh[8];
  auto qprep = [&]() {
    float x[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[4 * i] = blo(qr[i].x); x[4 * i + 1] = bhi(qr[i].x); x[4 * i + 2] = blo(qr[i].y); x[4 * i + 3] = bhi(qr[i].y);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(TWIN17_DSF, ss, 1);
    ss += __shfl_xor_sync(TWIN17_DSF, ss, 2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rs;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) {   // pair (4 tig + 16 i + 2 j, +1): frequency 2 tig + 8 i + j
        const float cn = __shfl_sync(TWIN17_DSF, rc, 2 * tig + 8 * i + j), sn = __shfl_sync(TWIN17_DSF, rsn, 2 * tig + 8 * i + j);
        if (ROPE) {
          const float ev = x[4 * i + 2 * j], od = x[4 * i + 2 * j + 1];
          x[4 * i + 2 * j] = ev * cn - od * sn;
          x[4 * i + 2 * j + 1] = ev * sn + od * cn;
        }
      }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t q8 = e4x2(x[4 * i], x[4 * i + 1]) | (e4x2(x[4 * i + 2], x[4 * i + 3]) << 16);
      qh[2 * i] = e4lo(q8);       // FP8-rounded query in f16 (exact): dims 16i + 4tig, +1
      qh[2 * i + 1] = e4hi(q8);   //                                   dims 16i + 4tig + 2, +3
    }
  };
#ifdef TWIN17_EARLYQ   // measured neutral at the full 2048-key window (B=4..30 within +-1%): off
  const bool early_q = (LQ == 1) && !p.ptpf;
#else
  const bool early_q = false;
#endif
  if (early_q) {
    if (ROPE) rope_sincos((float)pos * invf, rsn, rc);
    qprep();
  }
  TWIN17_TSV(2, pe[0]);
#ifdef TWIN17_PROF
  { int x_ = pe[0]; for (int t_ = 1; t_ < NTT; ++t_) x_ ^= pe[t_]; if ((lane & 31) == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) : "r"(x_) : "memory"); g_dbg[512 * 16 + blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + 13] = t_; } }
#endif
  if (CLU && tid == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(s_bar)), "r"(nrows * NS * 65 * 4) : "memory");
  if (!CLU && tid < 128) *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(s_recv) + tid * 16) = gate4;   // gates [16][64]

  // ---- per tile: K rows (one group), then V rows (one group); lane: rows (lane >> 3) + 4e, 16-byte chunk lane & 3
  const long long rb = (long long)p.hkv * 64;
  const int hb = hp * 64;
  const uint32_t sKs = su32(sK), sVs = su32(sV);
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
#ifdef TWIN17_FASTISSUE
    // (att-4's / att-1's finding) warp-uniform fast path when every row of this warp's slice is a cached key: 32-bit
    // offsets and plain cp.async without the zero-fill operand; the general form below stays for partial slices
    if (p.off32 && NH * half + TK * t + HK * h + HK <= kold) {
      uint32_t go[HK / 8];
#pragma unroll
      for (int e = 0; e < HK / 8; ++e) {
        const int rr = (lane >> 2) + 8 * e;
        go[e] = (uint32_t)__shfl_sync(TWIN17_DSF, pe[t], rr) * (uint32_t)rb + (uint32_t)(hb + 16 * (lane & 3));
        cp16f(sKs + swz(NH * half + TK * t + HK * h + rr, lane & 3), p.k_cache + go[e]);
      }
      commit();
#pragma unroll
      for (int e = 0; e < HK / 8; ++e)
        cp16f(sVs + swz(NH * half + TK * t + HK * h + (lane >> 2) + 8 * e, lane & 3), p.v_cache + go[e]);
      commit();
      continue;
    }
#endif
    long long goff[HK / 8];
#pragma unroll
    for (int e = 0; e < HK / 8; ++e) {
      const int rr = (lane >> 2) + 8 * e;
      const int row = __shfl_sync(TWIN17_DSF, pe[t], rr);
      goff[e] = (long long)row * rb + hb + 16 * (lane & 3);
      const int r = NH * half + TK * t + HK * h + rr;
      cp16(sKs + swz(r, lane & 3), p.k_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
#pragma unroll
    for (int e = 0; e < HK / 8; ++e) {
      const int r = NH * half + TK * t + HK * h + (lane >> 2) + 8 * e;
      cp16(sVs + swz(r, lane & 3), p.v_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
  }
  TWIN17_TS(3);
  TWIN17_TW(12);

  // ---- while the rows are in flight: the RoPE table (lane = frequency), the queries, the block's new rows
#ifdef TWIN17_VTAB
  // verify blocks: one sincos per thread fills the block's whole (position, frequency) table first; the query's (cos, sin)
  // and the new rows' come from it (the new-row CTA no longer runs a second sincos chain after the query's)
  constexpr bool VTAB = (LQ > 1) && (NTH >= 32 * LQ);
  if (VTAB && ROPE) {
    if (NTH == 32 * LQ || tid < 32 * LQ) {   // the first 32 LQ threads (at 8 warps all: folded, v3.6's code)
      float sn, cn;
      rope_sincos((float)(s + (tid >> 5)) * invf, sn, cn);   // position s + tid / 32, frequency tid & 31 = lane
      s_rope[tid] = make_float2(cn, sn);
    }
    __syncthreads();
    const float2 cs = s_rope[(jt + h) * 32 + lane];
    rc = cs.x; rsn = cs.y;
  } else if (ROPE && !early_q) {
    rope_sincos((float)pos * invf, rsn, rc);
  }
#else
  constexpr bool VTAB = false;
  if (ROPE && !early_q) rope_sincos((float)pos * invf, rsn, rc);
#endif
  if (!early_q) qprep();
  const bool newrows = kend > s;   // this CTA's range holds new rows (CTA-uniform)
  // decode: the new token sits at the query's position, so its K row takes (cos, sin) from this warp's table by shuffle
  float ncs[8], nsn[8];
  if (LQ == 1 && ROPE && newrows && warp == 0) {
#pragma unroll
    for (int e = 0; e < 8; ++e) { ncs[e] = __shfl_sync(TWIN17_DSF, rc, (lane & 3) * 8 + e); nsn[e] = __shfl_sync(TWIN17_DSF, rsn, (lane & 3) * 8 + e); }
  }
  if (LQ > 1 && ROPE && newrows && !VTAB) {
#pragma unroll
    for (int e = tid; e < 32 * LQ; e += NTH) {
      float sn, cn;
      rope_sincos((float)(s + (e >> 5)) * invf, sn, cn);   // frequency e & 31 = lane
      s_rope[e] = make_float2(cn, sn);
    }
    __syncthreads();
  }
  if (newrows && nact) {   // build them (the CTA holding pos also stores them in the cache)
    float x[16];
    const uint32_t w[8] = {nx0.x, nx0.y, nx0.z, nx0.w, nx1.x, nx1.y, nx1.z, nx1.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) { x[2 * e] = blo(w[e]); x[2 * e + 1] = bhi(w[e]); }
    const bool isv = nr >= 2;
    float ss = 0.f;   // every thread of the half-warp takes part in the shuffles (V rows ignore the result)
#pragma unroll
    for (int e = 0; e < 16; ++e) ss = fmaf(x[e], x[e], ss);
    const uint32_t hmask = 0xffu << (8 * (lane >> 3));
    ss += __shfl_xor_sync(hmask, ss, 1);
    ss += __shfl_xor_sync(hmask, ss, 2);
    const float scl = isv ? 1.f / vscale : rsqrtf(ss * (1.f / 64.f) + p.eps) / kscale;
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= scl;
    if (ROPE && !isv) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float2 cs = (LQ == 1) ? make_float2(ncs[e], nsn[e]) : s_rope[nj * 32 + np * 8 + e];
        const float ev = x[2 * e], od = x[2 * e + 1];
        x[2 * e] = ev * cs.x - od * cs.y;
        x[2 * e + 1] = ev * cs.y + od * cs.x;
      }
    }
    uint4 q8;
    q8.x = e4x2(x[0], x[1]) | (e4x2(x[2], x[3]) << 16);
    q8.y = e4x2(x[4], x[5]) | (e4x2(x[6], x[7]) << 16);
    q8.z = e4x2(x[8], x[9]) | (e4x2(x[10], x[11]) << 16);
    q8.w = e4x2(x[12], x[13]) | (e4x2(x[14], x[15]) << 16);
    const int off = (nr & 1) * 64 + np * 16;
    *reinterpret_cast<uint4*>(s_new + nj * 256 + (isv ? 128 : 0) + off) = q8;
    if ((nj == jt || nj == jt + 1) && kbeg <= s + nj && s + nj < kend) {
      *reinterpret_cast<uint4*>((isv ? p.v_cache : p.k_cache) + crow * rb + hb + off) = q8;
    }
  }
  TWIN17_TS(4);
  __syncthreads();   // s_new, gates
  TWIN17_TS(5);

  // new rows of tile t inside this warp's gather range: relative keys [max(kold, g0), min(nk, g0 + HK))
  auto patch = [&](uint8_t* tile, int which, int t) {
    const int g0 = NH * half + TK * t + HK * h;
    const int pr0 = max(kold, g0), pr1 = min(nk, g0 + HK);
    for (int q = lane; q < (pr1 - pr0) * 4; q += 32) {
      const int r = pr0 + (q >> 2), ch = q & 3;
      *reinterpret_cast<uint4*>(tile + swz(r, ch)) = *reinterpret_cast<const uint4*>(s_new + (kbeg + r - s) * 256 + which * 128 + 16 * ch);
    }
  };

  // ---- tiles: QK (f16, K converted per chunk), online softmax (row gid), PV (f16 P, V^T via ldmatrix.trans)
  const float scl2 = p.sc_log2 * kscale;
  float m = NEG_INF, lsum = 0.f;
#ifdef TWIN17_QKT
  float mA = NEG_INF, mB = NEG_INF, lA = 0.f, lB = 0.f;   // heads 2 tig, 2 tig + 1 (S^T layout: keys on rows)
#endif
  float o[4][4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
    const int kb = NH * half + TK * t;   // first key of the tile (relative)
    if (t == 0) waitg<2 * NTT - 1>(); else if (t == 1) waitg<(2 * NTT - 3 > 0 ? 2 * NTT - 3 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 5 > 0 ? 2 * NTT - 5 : 0)>(); else if (t == 3) waitg<(2 * NTT - 7 > 0 ? 2 * NTT - 7 : 0)>();
    else waitg<0>();
    if (t == 0) TWIN17_TS(6);
    if (t == 0) TWIN17_TW(0);
    patch(sK, 0, t);
    bar_named(1 + half, 64);
    if (t == 0) TWIN17_TW(1);
#ifdef TWIN17_QKT
    // S^T = K Q^T: A = 16 keys x 16 dims (all MMA rows used), B = Q^T (the query fragments as they are) -> half the
    // HMMAs of S = Q K^T with its 8 zero rows. sT[m2]: (key 16 m2 + gid | + 8, heads 2 tig / 2 tig + 1)
    constexpr int NM = TK / 16;
    float sT[NM][4];
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      sT[m2][0] = sT[m2][1] = sT[m2][2] = sT[m2][3] = 0.f;
      uint32_t ka[4], kc[4];
      ldsm4(sKs + swz(kb + 16 * m2 + (lane & 7), (lane >> 3)), ka[0], ka[1], ka[2], ka[3]);
      ldsm4(sKs + swz(kb + 16 * m2 + 8 + (lane & 7), (lane >> 3)), kc[0], kc[1], kc[2], kc[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        hmma(sT[m2], e4lo(ka[i]), e4lo(kc[i]), e4hi(ka[i]), e4hi(kc[i]), qh[2 * i], qh[2 * i + 1]);
    }
#else
    float sc_[NTN][4];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) {
      sc_[nt][0] = sc_[nt][1] = sc_[nt][2] = sc_[nt][3] = 0.f;
      uint32_t kr[4];
      ldsm4(sKs + swz(kb + 8 * nt + (lane & 7), (lane >> 3)), kr[0], kr[1], kr[2], kr[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i)   // chunk i = dims 16i..: k order permuted the same way as the query fragments
        hmma(sc_[nt], qh[2 * i], 0u, qh[2 * i + 1], 0u, e4lo(kr[i]), e4hi(kr[i]));
    }
#endif
    uint32_t vf[TK / 16][4][4];   // [k16 step][mt]: the A fragments of V^T (f16), early-V path only
    if constexpr (VE) {
    static_assert(TK % 16 == 0, "k16 steps");
    if (t == 0) waitg<2 * NTT - 2>(); else if (t == 1) waitg<(2 * NTT - 4 > 0 ? 2 * NTT - 4 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 6 > 0 ? 2 * NTT - 6 : 0)>(); else waitg<0>();
    patch(sV, 1, t);
    bar_named(1 + half, 64);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      if (TK >= 32) {
#pragma unroll
        for (int kk = 0; kk < TK / 32; ++kk) {
          uint32_t r[4];
          ldsm4t(sVs + swz(kb + 32 * kk + 8 * (lane >> 3) + (lane & 7), mt), r[0], r[1], r[2], r[3]);
#pragma unroll
          for (int st = 0; st < 2; ++st) {
            const uint32_t x0 = prm(r[2 * st], 0u, 0x3120), x1 = prm(r[2 * st + 1], 0u, 0x3120);
            uint32_t* f = vf[(2 * kk + st) % (TK / 16)][mt];
            f[0] = e4lo(x0); f[1] = e4hi(x0); f[2] = e4lo(x1); f[3] = e4hi(x1);
          }
        }
      } else {   // one k16 step: ldmatrix.x2.trans of keys kb .. kb + 15
        uint32_t r[2];
        ldsm2t(sVs + swz(kb + (lane & 15), mt), r[0], r[1]);
        const uint32_t x0 = prm(r[0], 0u, 0x3120), x1 = prm(r[1], 0u, 0x3120);
        vf[0][mt][0] = e4lo(x0); vf[0][mt][1] = e4hi(x0); vf[0][mt][2] = e4lo(x1); vf[0][mt][3] = e4hi(x1);
      }
    }
    }   // VE
#ifdef TWIN17_QKT
    if (kb < valid_lo || kb + TK > valid_hi) {
#pragma unroll
      for (int m2 = 0; m2 < NM; ++m2) {
        const int kr = kb + 16 * m2 + gid;
        if (kr < valid_lo || kr >= valid_hi) sT[m2][0] = sT[m2][1] = NEG_INF;
        if (kr + 8 < valid_lo || kr + 8 >= valid_hi) sT[m2][2] = sT[m2][3] = NEG_INF;
      }
    }
    float xA = NEG_INF, xB = NEG_INF;
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) { xA = fmaxf(xA, fmaxf(sT[m2][0], sT[m2][2])); xB = fmaxf(xB, fmaxf(sT[m2][1], sT[m2][3])); }
#pragma unroll
    for (int o2 = 4; o2 <= 16; o2 <<= 1) { xA = fmaxf(xA, __shfl_xor_sync(TWIN17_DSF, xA, o2)); xB = fmaxf(xB, __shfl_xor_sync(TWIN17_DSF, xB, o2)); }
    const float nA = fmaxf(mA, xA * scl2), nB = fmaxf(mB, xB * scl2);   // running maxima of heads 2 tig, 2 tig + 1
    const float bA = (nA == NEG_INF) ? 0.f : nA - LOG2_448, bB = (nB == NEG_INF) ? 0.f : nB - LOG2_448;
    if (t > 0) {   // rescale: the O^T columns of this thread are exactly heads 2 tig, 2 tig + 1 (no shuffles)
      const float aA = (nA == NEG_INF) ? 1.f : ex2(mA - nA), aB = (nB == NEG_INF) ? 1.f : ex2(mB - nB);
      lA *= aA; lB *= aB;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][0] *= aA; o[mt][1] *= aB; o[mt][2] *= aA; o[mt][3] *= aB; }
    }
    mA = nA; mB = nB;
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      sT[m2][0] = ex2(fmaf(sT[m2][0], scl2, -bA)); sT[m2][1] = ex2(fmaf(sT[m2][1], scl2, -bB));
      sT[m2][2] = ex2(fmaf(sT[m2][2], scl2, -bA)); sT[m2][3] = ex2(fmaf(sT[m2][3], scl2, -bB));
    }
    uint32_t pb[NTN];   // P (f16) of keys 8 j..: (head gid; keys 2 tig, 2 tig + 1) = the B fragments of PV, via movmatrix
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      const uint32_t x0 = h2f(sT[m2][0], sT[m2][1]), x1 = h2f(sT[m2][2], sT[m2][3]);   // (key, heads 2 tig..) rows
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[2 * m2]) : "r"(x0));
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[2 * m2 + 1]) : "r"(x1));
    }
#else
    if (kb < valid_lo || kb + TK > valid_hi) {
#pragma unroll
      for (int nt = 0; nt < NTN; ++nt) {
        const int kr = kb + 8 * nt + 2 * tig;
        if (kr < valid_lo || kr >= valid_hi) sc_[nt][0] = NEG_INF;
        if (kr + 1 < valid_lo || kr + 1 >= valid_hi) sc_[nt][1] = NEG_INF;
      }
    }
    float mt_[NTN];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) mt_[nt] = fmaxf(sc_[nt][0], sc_[nt][1]);
#pragma unroll
    for (int w2 = NTN / 2; w2 >= 1; w2 >>= 1)
#pragma unroll
      for (int nt = 0; nt < w2; ++nt) mt_[nt] = fmaxf(mt_[nt], mt_[nt + w2]);
    float mx = mt_[0];
    mx = fmaxf(mx, __shfl_xor_sync(TWIN17_DSF, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(TWIN17_DSF, mx, 2));
    const float mn = fmaxf(m, mx * scl2);              // running max of row gid (log2), -inf without keys
    const float bo = (mn == NEG_INF) ? 0.f : mn - LOG2_448;
    if (t > 0) {   // rescale: alpha of rows 2tig, 2tig+1 (the O^T columns of this thread)
      const float al = (mn == NEG_INF) ? 1.f : ex2(m - mn);
      lsum *= al;
      const float a0 = __shfl_sync(TWIN17_DSF, al, 8 * tig), a1 = __shfl_sync(TWIN17_DSF, al, 8 * tig + 4);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][0] *= a0; o[mt][1] *= a1; o[mt][2] *= a0; o[mt][3] *= a1; }
    }
    m = mn;
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) {
      sc_[nt][0] = ex2(fmaf(sc_[nt][0], scl2, -bo));
      sc_[nt][1] = ex2(fmaf(sc_[nt][1], scl2, -bo));
    }
    uint32_t pb[NTN];   // P (f16) of n-tile nt: keys 2 tig, 2 tig + 1 of row gid
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) pb[nt] = h2f(sc_[nt][0], sc_[nt][1]);
#endif
    if (t == 0) TWIN17_TSV(8, pb[0]);
    if (t == 0) TWIN17_TW(2);
    if constexpr (VE) {
    if (t == 0) TWIN17_TS(9);
    if (t == 0) TWIN17_TW(3);
#pragma unroll
    for (int st = 0; st < TK / 16; ++st)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        hmma(o[mt], vf[st][mt][0], vf[st][mt][1], vf[st][mt][2], vf[st][mt][3], pb[2 * st], pb[2 * st + 1]);
    } else {
    static_assert(TK >= 32, "the late-V path needs 32-key tiles");
    if (t == 0) waitg<2 * NTT - 2>(); else if (t == 1) waitg<(2 * NTT - 4 > 0 ? 2 * NTT - 4 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 6 > 0 ? 2 * NTT - 6 : 0)>(); else waitg<0>();
    patch(sV, 1, t);
    bar_named(1 + half, 64);
    if (t == 0) TWIN17_TS(9);
    if (t == 0) TWIN17_TW(3);
    // ldmatrix.trans of the FP8 rows as b16: r_j = bytes [k(2tig) d(2gid), k(2tig) d(2gid+1), k(2tig+1) d(2gid),
    // k(2tig+1) d(2gid+1)] of keys 8j..; prmt 0x3120 -> [d(2gid): k, k+1 | d(2gid+1): k, k+1]; A rows m = gid / gid + 8
    // are dims 2gid / 2gid + 1
#pragma unroll
    for (int kk = 0; kk < TK / 32; ++kk)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        uint32_t r[4];
        ldsm4t(sVs + swz(kb + 32 * kk + 8 * (lane >> 3) + (lane & 7), mt), r[0], r[1], r[2], r[3]);
#pragma unroll
        for (int st = 0; st < 2; ++st) {   // k16 step: keys 16 st .. of the 32
          const uint32_t x0 = prm(r[2 * st], 0u, 0x3120), x1 = prm(r[2 * st + 1], 0u, 0x3120);
          hmma(o[mt], e4lo(x0), e4hi(x0), e4lo(x1), e4hi(x1), pb[4 * kk + 2 * st], pb[4 * kk + 2 * st + 1]);
        }
      }
    }   // !VE
#ifdef TWIN17_QKT
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) { lA += sT[m2][0] + sT[m2][2]; lB += sT[m2][1] + sT[m2][3]; }
#else
    float lt_[NTN];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) lt_[nt] = sc_[nt][0] + sc_[nt][1];
#pragma unroll
    for (int w2 = NTN / 2; w2 >= 1; w2 >>= 1)
#pragma unroll
      for (int nt = 0; nt < w2; ++nt) lt_[nt] += lt_[nt + w2];
    lsum += lt_[0];
#endif
  }
#ifdef TWIN17_QKT
#pragma unroll
  for (int o2 = 4; o2 <= 16; o2 <<= 1) { lA += __shfl_xor_sync(TWIN17_DSF, lA, o2); lB += __shfl_xor_sync(TWIN17_DSF, lB, o2); }
  (void)m; (void)lsum;
#else
  float ls = lsum;
  ls += __shfl_xor_sync(TWIN17_DSF, ls, 1);
  ls += __shfl_xor_sync(TWIN17_DSF, ls, 2);
#endif

  // ---- partial of this warp: o[mt][cc] = (head 2 tig + (cc & 1), dim 16 mt + 2 gid + (cc >> 1)), scaled to the
  // fixed reference 2^(m - log2 448) so partials just add up
  TWIN17_TSV(10, __float_as_uint(o[3][3]));
  TWIN17_TW(4);
#ifdef TWIN17_QKT
  const float m0 = mA, m1 = mB, l0 = lA, l1 = lB;   // heads 2 tig, 2 tig + 1: already this thread's
#else
  const float m0 = __shfl_sync(TWIN17_DSF, m, 8 * tig), m1 = __shfl_sync(TWIN17_DSF, m, 8 * tig + 4);
  const float l0 = __shfl_sync(TWIN17_DSF, ls, 8 * tig), l1 = __shfl_sync(TWIN17_DSF, ls, 8 * tig + 4);
#endif
  const float f0 = (m0 == NEG_INF) ? 0.f : ex2(fminf(fmaxf(m0 - LOG2_448, -100.f), 100.f));
  const float f1 = (m1 == NEG_INF) ? 0.f : ex2(fminf(fmaxf(m1 - LOG2_448, -100.f), 100.f));
  if (CLU) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    TWIN17_TS(11);
    TWIN17_TW(5);
#ifdef TWIN17_PM
    // the key parts of head h add up inside the CTA (fixed reference), part 0 pushes one record per row: values in the
    // order [gid][mt][2] (dim 16 mt + 2 gid + e at (gid * 4 + mt) * 2 + e), two 16-byte pushes per row and lane
    float pv[2][4][2], pl[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float f = j ? f1 : f0;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { pv[j][mt][0] = o[mt][j] * f; pv[j][mt][1] = o[mt][2 + j] * f; }
      pl[j] = (j ? l1 : l0) * f;
    }
    // part q of head hh: s_part, or (PAL) part q's K tile (head 0) / V tile (head 1) once both warps of the part are done
    auto part_slot = [&](int hh, int q) -> float* {
      if constexpr (PAL) return reinterpret_cast<float*>((hh ? sV : sK) + q * NH * 128) + lane * 20;
      else return s_part + ((hh * (PARTS - 1) + q - 1) * 32 + lane) * 20;
    };
    static_assert(!PAL || NH * 128 >= 32 * 20 * 4, "part partial fits its tile");
    if (half > 0) {
      if constexpr (PAL) bar_named(1 + half, 64);
      float* hs = part_slot(h, half);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        *reinterpret_cast<float4*>(hs + j * 8) = make_float4(pv[j][0][0], pv[j][0][1], pv[j][1][0], pv[j][1][1]);
        *reinterpret_cast<float4*>(hs + j * 8 + 4) = make_float4(pv[j][2][0], pv[j][2][1], pv[j][3][0], pv[j][3][1]);
      }
      hs[16] = pl[0]; hs[17] = pl[1];
    }
    bar_named(1 + PARTS + h, 32 * PARTS);
    TWIN17_TW(6);
    if (half > 0 && warp >= nrows) return;   // part warps that own no output row are done
    if (half == 0) {
#pragma unroll
    for (int q = 1; q < PARTS; ++q) {
      const float* hs = part_slot(h, q);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float4 u0 = *reinterpret_cast<const float4*>(hs + j * 8), u1 = *reinterpret_cast<const float4*>(hs + j * 8 + 4);
        pv[j][0][0] += u0.x; pv[j][0][1] += u0.y; pv[j][1][0] += u0.z; pv[j][1][1] += u0.w;
        pv[j][2][0] += u1.x; pv[j][2][1] += u1.y; pv[j][3][0] += u1.z; pv[j][3][1] += u1.w;
      }
      pl[0] += hs[16]; pl[1] += hs[17];
    }
    TWIN17_TW(8);
    const int sw = c;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row16 = 8 * h + 2 * tig + j;
      const int owner = row16 / RPO, rl = row16 - owner * RPO;
      const uint32_t rbar = mapa(su32(s_bar), owner);
      const uint32_t rrec = mapa(su32(s_recv + (rl * NS + sw) * REC), owner) + gid * 32;
      if (j == 0) TWIN17_TW(9);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec), "f"(pv[j][0][0]), "f"(pv[j][0][1]), "f"(pv[j][1][0]), "f"(pv[j][1][1]), "r"(rbar) : "memory");
      if (j == 0) TWIN17_TW(10);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec + 16), "f"(pv[j][2][0]), "f"(pv[j][2][1]), "f"(pv[j][3][0]), "f"(pv[j][3][1]), "r"(rbar) : "memory");
      if (gid == 0) push1(mapa(su32(s_recvL + rl * NS + sw), owner), pl[j], rbar);
    }
    }   // half == 0
#else
    const int sw = PARTS * c + half;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row16 = 8 * h + 2 * tig + j;
      const int owner = row16 / RPO, rl = row16 - owner * RPO;
      const float f = j ? f1 : f0;
      const uint32_t rbar = mapa(su32(s_bar), owner);
      const uint32_t rrec = mapa(su32(s_recv + (rl * NS + sw) * REC), owner);
#ifdef TWIN17_STB
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) st2c(rrec + (16 * mt + 2 * gid) * 4, o[mt][j] * f, o[mt][2 + j] * f);
      if (gid == 0) st1c(mapa(su32(s_recvL + rl * NS + sw), owner), (j ? l1 : l0) * f);
      (void)rbar;
#else
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) push2(rrec + (16 * mt + 2 * gid) * 4, o[mt][j] * f, o[mt][2 + j] * f, rbar);
      if (gid == 0) push1(mapa(su32(s_recvL + rl * NS + sw), owner), (j ? l1 : l0) * f, rbar);
#endif
    }
#endif
    TWIN17_TS(12);
    TWIN17_TW(7);
#ifdef TWIN17_STB
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp >= RPO) return;
#else
    // ---- owner: rows c * RPO + warp
    if (warp >= nrows) return;
#ifdef TWIN17_FIN2
    const float sg0 = __fdividef(1.f, 1.f + __expf(-blo(gate))), sg1 = __fdividef(1.f, 1.f + __expf(-bhi(gate)));
#endif

#ifdef TWIN17_PIN_FIN
    if (lane == 0) pin_schedule();   // keeps the FIN2 sigmoids above (ptxas sinks them below the wait loop otherwise)
#endif
    asm volatile("{\n .reg .pred q;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W_%=;\n}"
                 :: "r"(su32(s_bar)) : "memory");
#endif
    TWIN17_TS(13);
#ifdef TWIN17_PM
    const float* rp = s_recv + warp * NS * REC + ((lane & 7) * 4 + (lane >> 3)) * 2;
#else
    const float* rp = s_recv + warp * NS * REC + 2 * lane;
#endif
    float axs[4] = {0.f, 0.f, 0.f, 0.f}, ays[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int u = 0; u < NS; ++u) {
      const float2 t2 = *reinterpret_cast<const float2*>(rp + u * REC);
      axs[u & 3] += t2.x; ays[u & 3] += t2.y;
    }
    float ax = (axs[0] + axs[1]) + (axs[2] + axs[3]), ay = (ays[0] + ays[1]) + (ays[2] + ays[3]);
#if defined(TWIN17_FIN2)
    float L;
    {   // every lane sums all the records' L (broadcast reads, no shuffles)
      float ls4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int u = 0; u < NS; ++u) ls4[u & 3] += s_recvL[warp * NS + u];
      L = (ls4[0] + ls4[1]) + (ls4[2] + ls4[3]);
    }
#else
    float L = (lane < NS) ? s_recvL[warp * NS + lane] : 0.f;
    if (NS > 32) L += s_recvL[warp * NS + 32 + lane];
#pragma unroll
    for (int o2 = 16; o2 >= 1; o2 >>= 1) L += __shfl_xor_sync(TWIN17_DSF, L, o2);
#endif
#ifdef TWIN17_FIN2
    const float inv = (L > 0.f) ? __fdividef(vscale, L) : 0.f;
#else
    const float inv = (L > 0.f) ? vscale / L : 0.f;
#endif
    ax *= inv; ay *= inv;   // normalize first: the fixed-reference sums can be ~2^60, their squares would overflow
    float ss = ax * ax + ay * ay;
#pragma unroll
    for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(TWIN17_DSF, ss, o2);
    const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
#if defined(TWIN17_FIN2)
    const float y0 = ax * rstd * sg0, y1 = ay * rstd * sg1;
#else
    const float y0 = __fdividef(ax * rstd, 1.f + __expf(-blo(gate)));
    const float y1 = __fdividef(ay * rstd, 1.f + __expf(-bhi(gate)));
#endif
    __nv_bfloat162 o2v = __floats2bfloat162_rn(y0, y1);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt + (c * RPO + warp) / 8) * p.hq + 8 * hp + (c * RPO + warp) % 8) * 64 + 2 * lane) = o2v;
    TWIN17_TS(14);
  } else {
    // ---- global merge: the key parts of each head add up in smem, part 0 adds the CTA's scaled partial into the
    // request's accumulator (fixed reference: plain sums) and CTA 0 of the request (a spinning finalizer; the grid is
    // within the SM count, so every CTA is resident) waits for the counter, finalizes and clears the accumulator
    float* acc = p.acc + (long long)v * 16 * 64;
    float* accL = p.acc + (long long)p.nvq * 16 * 64 + v * 16;
    float pv[2][4][2], pl[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float f = j ? f1 : f0;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { pv[j][mt][0] = o[mt][j] * f; pv[j][mt][1] = o[mt][2 + j] * f; }
      pl[j] = (j ? l1 : l0) * f;
    }
    if (PARTS > 1) {
      if (half > 0) {
        float* hs = s_part + ((h * (PARTS - 1) + half - 1) * 32 + lane) * 20;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          *reinterpret_cast<float4*>(hs + j * 8) = make_float4(pv[j][0][0], pv[j][0][1], pv[j][1][0], pv[j][1][1]);
          *reinterpret_cast<float4*>(hs + j * 8 + 4) = make_float4(pv[j][2][0], pv[j][2][1], pv[j][3][0], pv[j][3][1]);
        }
        hs[16] = pl[0]; hs[17] = pl[1];
      }
      bar_named(1 + PARTS + h, 32 * PARTS);
      if (half == 0) {
#pragma unroll
        for (int q = 1; q < PARTS; ++q) {
          const float* hs = s_part + ((h * (PARTS - 1) + q - 1) * 32 + lane) * 20;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float4 u0 = *reinterpret_cast<const float4*>(hs + j * 8), u1 = *reinterpret_cast<const float4*>(hs + j * 8 + 4);
            pv[j][0][0] += u0.x; pv[j][0][1] += u0.y; pv[j][1][0] += u0.z; pv[j][1][1] += u0.w;
            pv[j][2][0] += u1.x; pv[j][2][1] += u1.y; pv[j][3][0] += u1.z; pv[j][3][1] += u1.w;
          }
          pl[0] += hs[16]; pl[1] += hs[17];
        }
      }
    }
    if (half == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int row16 = 8 * h + 2 * tig + j;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(acc + row16 * 64 + 16 * mt + 2 * gid),
                       "f"(pv[j][mt][0]), "f"(pv[j][mt][1]) : "memory");
        if (gid == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(accL + row16), "f"(pl[j]) : "memory");
      }
    }
    TWIN17_TS(11);
    __syncthreads();
    if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.counters + v) : "memory");
    TWIN17_TS(12);
    if (c != 0) return;
    if (tid == 0) {
      int cnt;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(cnt) : "l"(p.counters + v) : "memory");
      } while (cnt < G);
      __stcg(p.counters + v, 0);   // every arrival is in: reset for the next call
    }
    __syncthreads();
    TWIN17_TS(13);
    const __nv_bfloat16* sg = reinterpret_cast<const __nv_bfloat16*>(s_recv);
    for (int row16 = warp; row16 < 16; row16 += NW) {   // one row per warp, all loads of the row at once
      const float2 a2 = __ldcg(reinterpret_cast<const float2*>(acc + row16 * 64 + 2 * lane));
      const float L = __ldcg(accL + row16);
      __stcg(reinterpret_cast<float2*>(acc + row16 * 64 + 2 * lane), make_float2(0.f, 0.f));
      if (lane == 0) __stcg(accL + row16, 0.f);
      const float inv = (L > 0.f) ? vscale / L : 0.f;
      const float ax = a2.x * inv, ay = a2.y * inv;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(TWIN17_DSF, ss, o2);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
      const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(sg + row16 * 64 + 2 * lane);
      const float y0 = __fdividef(ax * rstd, 1.f + __expf(-__low2float(g2)));
      const float y1 = __fdividef(ay * rstd, 1.f + __expf(-__high2float(g2)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + row16) * 64 + 2 * lane) =
          __floats2bfloat162_rn(y0, y1);
    }
    TWIN17_TS(14);
  }
}

} // namespace dsl
using KPtr=void(*)(dsl::Params);
static KPtr kern(){return dsl::kern<TWINHEAD_L,TWINHEAD_G,true,true,TWINHEAD_NW>;}
static int g_smem = TWINHEAD_SMEM;   // (att-4) TWIN2_SMEM when the 1-CTA/SM plan does not hold every cluster
static cudaLaunchConfig_t config(int grid) {
  cudaLaunchConfig_t cfg={}; cfg.gridDim=dim3(grid);cfg.blockDim=dim3(TWINHEAD_NW*32);
  cfg.dynamicSmemBytes=g_smem;cfg.stream=at::cuda::getCurrentCUDAStream();return cfg;
}
std::vector<int64_t> resources() {
  auto k=kern();cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,TWINHEAD_SMEM);
  cudaFuncSetAttribute(k,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
  cudaFuncAttributes a;cudaFuncGetAttributes(&a,k);
  auto cfg=config(TWINHEAD_G*64);cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x=TWINHEAD_G;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
  cfg.attrs=at;cfg.numAttrs=1;int n=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n,k,&cfg));
  return {a.numRegs,(int64_t)a.sharedSizeBytes,(int64_t)a.localSizeBytes,n};
}
void run(torch::Tensor qkv,torch::Tensor loc,torch::Tensor seq,torch::Tensor pt,
         torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,torch::Tensor inv,torch::Tensor out,
         int64_t hq,int64_t hkv,int64_t window,double scl) {
  dsl::Params p={};p.max_pages=pt.size(1);p.row_elems=qkv.stride(0);p.NP=TWINHEAD_SOLO?hkv:hkv/2;
  p.hq=hq;p.hkv=hkv;p.window=window;p.ptpf=pt.numel()*4<=(1ll<<19);
  p.off32=kc.numel()<(1ll<<32)&&vc.numel()<(1ll<<32);
  const long long rowb=pt.size(1)*4+16;const int nch=p.NP*(TWINHEAD_L/2)*TWINHEAD_G;
  p.ptper=((rowb+nch-1)/nch+15)&~15ll;p.sc_log2=scl;p.eps=1e-5;
  p.seq_lens=seq.data_ptr<int>();p.page_table=pt.data_ptr<int>();p.qkv=(const __nv_bfloat16*)qkv.data_ptr();
  p.inv_freq=inv.data_ptr<float>();p.k_scale=ks.data_ptr<float>();p.v_scale=vs.data_ptr<float>();
  p.cache_loc=loc.data_ptr<int64_t>();p.k_cache=(uint8_t*)kc.data_ptr();p.v_cache=(uint8_t*)vc.data_ptr();
  p.out=(__nv_bfloat16*)out.data_ptr();p.nvq=seq.size(0)*p.NP*(TWINHEAD_L/2);p.kv_mb2=(kc.numel()+(1ll<<21)-1)>>21;
  g_smem=TWINHEAD_SMEM; auto r=resources();
  if(p.nvq>r[3]){g_smem=TWIN2_SMEM; r=resources();}   // (att-4) natural smem: 2 CTAs/SM
  TORCH_CHECK(p.nvq<=r[3],"all clusters must fit");
  auto cfg=config(p.nvq*TWINHEAD_G);cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x=TWINHEAD_G;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;cfg.attrs=at;cfg.numAttrs=1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,kern(),p));C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace twin17

void launch_twin17(torch::Tensor qkv,torch::Tensor loc,torch::Tensor seq,torch::Tensor pt,
         torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,torch::Tensor inv,torch::Tensor out,
         int64_t hq,int64_t hkv,int64_t window,double scl) {
  twin17::run(qkv,loc,seq,pt,kc,vc,ks,vs,inv,out,hq,hkv,window,scl);
}
int64_t twin17_maxcl(){twin17::g_smem=TWINHEAD_SMEM;return twin17::resources()[3];}
int64_t twin17_maxcl2(){twin17::g_smem=TWIN2_SMEM;auto r=twin17::resources()[3];twin17::g_smem=TWINHEAD_SMEM;return r;}
#define LL_PREFETCH 1
#define LL_ORDER 1
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define DEVI __device__ __forceinline__
#define DFA_FAST 1
#define DFA_D 3
namespace dfa_ll20 {

constexpr int NW = 4;
constexpr int NT = NW * 32;
constexpr int WST = 8192;            // warp stage: 32 K rows then 32 V rows (128 B each, 16-byte chunks swizzled)
constexpr int MAXI = 17;             // finalizer: partials per thread (G <= 8 * MAXI)
constexpr float NEG_INF = -__builtin_huge_valf();
constexpr float LOG2_448 = 8.807354922057604f;
#define DFULL 0xffffffffu

struct Params {
  const __nv_bfloat16* qkv;
  const int64_t* cache_loc;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* part_o;
  float2* part_ml;
  int* counters;
  int B, NP, hq, hkv, max_pages, row_elems, window, G, F, chunk, lrf, lspr, ptcap;
  int h16;         // att-6: global merge with f16 partials normalized by l, [unit][row][part] layout (F == 16)
  int off32;       // att-3: both caches < 4 GiB -> 32-bit row offsets in the full-tile issue path
  float sc_log2;   // sm_scale * qk_scale_factor * log2(e)
  float eps;
};


DEVI uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
DEVI void mma_fp8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// four E4M3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi), exact
DEVI void e4m3x4_to_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
DEVI uint32_t pack4_e4m3(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      " mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
DEVI void cp16(uint32_t dst, const void* src, uint32_t nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
// att-6: K/V gathers marked evict_first in L2 (they are read once; keeps partials / page rows resident)
DEVI uint64_t l2_evict_first_policy() {
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
DEVI void cp16h(uint32_t dst, const void* src, uint32_t nbytes, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(nbytes), "l"(pol) : "memory");
}
DEVI void cp16fh(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
DEVI void cp16ca(uint32_t dst, const void* src, uint32_t nbytes, uint64_t pol) {
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(nbytes), "l"(pol) : "memory");
}
DEVI void cp16caf(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
DEVI void cp16f(uint32_t dst, const void* src) {   // full 16-byte copy (no src-size operand)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DEVI void st_shared_u4(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEVI void ldsm4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI void ldsm4t(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI uint32_t swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI int ld_acquire(const int* ptr) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory"); return v;
}
DEVI uint32_t f2h2(float a, float b) { __half2 hh = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&hh); }
DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
DEVI uint32_t e4m3x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
// sin/cos of an fp32 angle, reduced mod 2*pi in double (large positions stay accurate and off the slow path)
DEVI void rope_sc(float ang, float& sn, float& cn) {
  double a = (double)ang;
  double k = rint(a * 0.15915494309189535);
  float r = (float)fma(-k, 6.283185307179586, a);
  sincosf(r, &sn, &cn);
}

// One m16 tile's scores s[4 n-tiles][4]: rows "lo" (c0, c1) and "hi" (c2, c3). Running max/sum update; returns the
// alphas of the old accumulators and writes the probabilities (x448, so the row max maps to E4M3's top) into s.
DEVI void online_softmax(float (&s)[4][4], float& m_lo, float& m_hi, float& l_lo, float& l_hi, float sc,
                         float& al_lo, float& al_hi) {
  float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
  mx0 = fmaxf(mx0, fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
  float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
  mx1 = fmaxf(mx1, fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
  mx0 = fmaxf(mx0, __shfl_xor_sync(DFULL, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(DFULL, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(DFULL, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(DFULL, mx1, 2));
  const float mn0 = fmaxf(m_lo, mx0 * sc), mn1 = fmaxf(m_hi, mx1 * sc);
  al_lo = (mn0 == NEG_INF) ? 1.f : ex2f(m_lo - mn0);
  al_hi = (mn1 == NEG_INF) ? 1.f : ex2f(m_hi - mn1);
  const float b0 = (mn0 == NEG_INF) ? 0.f : mn0 - LOG2_448;
  const float b1 = (mn1 == NEG_INF) ? 0.f : mn1 - LOG2_448;
  m_lo = mn0; m_hi = mn1;
  float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = ex2f(fmaf(s[nt][0], sc, -b0)); s[nt][1] = ex2f(fmaf(s[nt][1], sc, -b0));
    s[nt][2] = ex2f(fmaf(s[nt][2], sc, -b1)); s[nt][3] = ex2f(fmaf(s[nt][3], sc, -b1));
    ls0 += s[nt][0] + s[nt][1]; ls1 += s[nt][2] + s[nt][3];
  }
  l_lo = l_lo * al_lo + ls0; l_hi = l_hi * al_hi + ls1;
}

// Warp tile of 32 keys: rows = 8 q heads of KV head 0 (gid) and 8 of KV head 1 (gid + 8), block-diagonal Q over the
// 128-byte K row; PV as O^T = V^T P^T per KV head (M = 64 dims, N = 8 heads), P in E4M3.
DEVI void tile_compute(float (&o)[2][4][4], float (&m)[2], float (&l)[2], const uint32_t (&qh)[16],
                       uint32_t slot, int nv, float sc, int lane) {
  const int tig = lane & 3;
  float s[4][4];
  // QK in f16 (E4M3 -> f16 is exact): the 16-byte chunk i of a K row pairs with q fragment i; the k order inside
  // a chunk is permuted the same way for Q and K. KV head 0's rows (gid) and head 1's (gid + 8) accumulate in two
  // independent chains, each nonzero only in its own rows (block-diagonal Q).
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const int tr = 8 * nt + (lane & 7);
    uint32_t k[8];
    ldsm4(slot + swz(tr, lane >> 3), k[0], k[1], k[2], k[3]);
    ldsm4(slot + swz(tr, 4 + (lane >> 3)), k[4], k[5], k[6], k[7]);
    float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      uint32_t lo, hi;
      e4m3x4_to_f16(k[i], lo, hi);
      mma_f16(c0, qh[2 * i], 0u, qh[2 * i + 1], 0u, lo, hi);
      e4m3x4_to_f16(k[4 + i], lo, hi);
      mma_f16(c1, 0u, qh[8 + 2 * i], 0u, qh[9 + 2 * i], lo, hi);
    }
    s[nt][0] = c0[0]; s[nt][1] = c0[1]; s[nt][2] = c1[2]; s[nt][3] = c1[3];
  }
  if (nv < 32) {
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int t0 = 8 * nt + 2 * tig;
      if (t0 >= nv) { s[nt][0] = NEG_INF; s[nt][2] = NEG_INF; }
      if (t0 + 1 >= nv) { s[nt][1] = NEG_INF; s[nt][3] = NEG_INF; }
    }
  }
  float al0, al1;
  online_softmax(s, m[0], m[1], l[0], l[1], sc, al0, al1);
  const float a00 = __shfl_sync(DFULL, al0, 8 * tig), a01 = __shfl_sync(DFULL, al0, 8 * tig + 4);
  const float a10 = __shfl_sync(DFULL, al1, 8 * tig), a11 = __shfl_sync(DFULL, al1, 8 * tig + 4);
#pragma unroll
  for (int mt = 0; mt < 4; mt++) {
    o[0][mt][0] *= a00; o[0][mt][1] *= a01; o[0][mt][2] *= a00; o[0][mt][3] *= a01;
    o[1][mt][0] *= a10; o[1][mt][1] *= a11; o[1][mt][2] *= a10; o[1][mt][3] *= a11;
  }
  const uint32_t pb00 = pack4_e4m3(s[0][0], s[0][1], s[1][0], s[1][1]);
  const uint32_t pb01 = pack4_e4m3(s[2][0], s[2][1], s[3][0], s[3][1]);
  const uint32_t pb10 = pack4_e4m3(s[0][2], s[0][3], s[1][2], s[1][3]);
  const uint32_t pb11 = pack4_e4m3(s[2][2], s[2][3], s[3][2], s[3][3]);
  const uint32_t vb = slot + 4096;
#pragma unroll
  for (int c = 0; c < 8; c++) {
    uint32_t r0, r1, r2, r3;
    ldsm4t(vb + swz(8 * (lane >> 3) + (lane & 7), c), r0, r1, r2, r3);
    mma_fp8(o[c >> 2][c & 3], prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420), prmt(r2, r3, 0x7531),
            (c < 4) ? pb00 : pb10, (c < 4) ? pb01 : pb11);
  }
}

DEVI void cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}


// Every scratch word has one consuming thread. A word is reset only after its
// value has been loaded into that thread's registers. NaN 0xffffffff is never a
// valid attention partial (empty maxima are -inf, empty sums/data are zero).
DEVI uint4 poll4(float4* p) {
  uint4 q;
  bool ready=false;
#pragma unroll 1
  for (int k=0;k<(1<<20);++k) {
    asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q.x),"=r"(q.y),"=r"(q.z),"=r"(q.w) : "l"(p) : "memory");
    ready=q.x!=0xffffffffu && q.y!=0xffffffffu && q.z!=0xffffffffu && q.w!=0xffffffffu;
    if(ready) break;
  }
  if(!ready) asm volatile("trap;");
  asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1,%1,%1,%1};" :: "l"(p),"r"(0xffffffffu) : "memory");
  return q;
}
DEVI uint2 poll2(float2* p) {
  uint2 q;
  bool ready=false;
#pragma unroll 1
  for(int k=0;k<(1<<20);++k) {
    asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];" : "=r"(q.x),"=r"(q.y) : "l"(p) : "memory");
    ready=q.x!=0xffffffffu && q.y!=0xffffffffu;
    if(ready) break;
  }
  if(!ready) asm volatile("trap;");
  asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%1};" :: "l"(p),"r"(0xffffffffu) : "memory");
  return q;
}
template <bool WIN, bool ROPE, int D, int MAXI, bool CLU, int LQ, bool STREAM_CA=false>
__global__ void __launch_bounds__(NT, 1) dec_kernel(const Params p) {
  // LQ = query tokens per request handled as separate virtual requests: 1 (decode) or 8 (verify block, each token
  // with its own window [s + j - W + 1, s + j], the block's new keys 0..j built in smem by the CTA holding them)
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ float s_mx[NT], s_ls[NT];
  __shared__ float4 s_acc[NT];
  __shared__ __align__(16) float s_h16[2 * NT + 8];
  uint8_t* ring = smem;
  uint8_t* s_q8 = smem + NW * D * WST;                       // 16 rows x 64 B (E4M3)
  uint8_t* s_new = s_q8 + 16 * 64;                           // new K rows (both heads, 128 B) then V row, per token
  float* s_rope = reinterpret_cast<float*>(s_new + LQ * 256); // per new position s + j: cos[32], sin[32]
  int* s_pt = reinterpret_cast<int*>(s_rope + LQ * 64);      // page rows of this CTA's key range
  // cluster merge: [rows owned][G senders][68] partials pushed by DSMEM stores, published by a cluster barrier
  float* s_recv = reinterpret_cast<float*>(s_pt + p.ptcap);
  uint64_t* s_bar = reinterpret_cast<uint64_t*>(s_recv + 16 * 68);
  float* s_f = reinterpret_cast<float*>(ring);               // scratch once the rings are drained
  const uint32_t ring_s = smem_u32(ring);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int G = p.G, F = p.F;
  const int v = blockIdx.x / G;
  int c = blockIdx.x - v * G;
  if (CLU) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
  }
  const int vr = v / LQ, jt = v - vr * LQ;                  // (request, KV pair) and the block token
  const int b = vr / p.NP, hp = vr - b * p.NP;
  const long long rb = (long long)p.hkv * 64;
  const int hb = hp * 128;
  const int* pt_b = p.page_table + (long long)b * p.max_pages;
  const __nv_bfloat16* xblk = p.qkv + (long long)b * LQ * p.row_elems;    // the block's first token
  const __nv_bfloat16* xrow = xblk + (long long)jt * p.row_elems;          // this token's q / gate

  // ---- independent loads first: page rows (full layers: static range), length, scales, q / new K,V rows, gates
  int kbeg = WIN ? 0 : c * p.chunk;
  if (!WIN) {
    if constexpr (STREAM_CA) {
      // The first D page tiles are ready before K/V issuance. Later page tiles travel in the preceding
      // K/V tile's copy group, so cp_wait also guarantees the next use of this page-ring slot is ready.
      for (int d = 0; d < D; d++) {
        const int pos = kbeg + 32 * (warp + NW * d) + lane;
        if (pos < p.max_pages) cp4(smem_u32(s_pt + (warp * D + d) * 32 + lane), pt_b + pos);
      }
    } else {
      const int npt = min(p.chunk, p.max_pages - kbeg);
      for (int i = tid; i < npt; i += NT) cp4(smem_u32(s_pt + i), pt_b + kbeg + i);
    }
    cp_commit();
  }
  const int s = __ldg(p.seq_lens + b);
  const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
  const float invf = (ROPE && (LQ > 1 || tid < 32)) ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  // q rows (threads [0, 64): row tid>>2, 16 dims each); new K/V rows: LQ == 1 threads [64, 80), LQ == 8 threads
  // [64, 128) for tokens 0-3 (xr0/xr1) and 4-7 (xr2/xr3), only the tokens this token attends to (<= jt)
  uint4 xr0 = make_uint4(0u, 0u, 0u, 0u), xr1 = xr0, xr2 = xr0, xr3 = xr0;
  long long crow = 0;
  const int t2 = tid - 64, nrr = (t2 >> 2) & 3, jja = (LQ == 1) ? 0 : (t2 >> 4);
  {
    const __nv_bfloat16* src = nullptr;
    const int nroff = (p.hq + (nrr >> 1) * p.hkv + 2 * hp + (nrr & 1)) * 64 + (tid & 3) * 16;
    if (tid < 64) src = xrow + (16 * hp + (tid >> 2)) * 64 + (tid & 3) * 16;
    else if (LQ == 1 ? tid < 80 : jja <= jt) src = xblk + (long long)jja * p.row_elems + nroff;
    if (src != nullptr) {
      xr0 = __ldg(reinterpret_cast<const uint4*>(src));
      xr1 = __ldg(reinterpret_cast<const uint4*>(src) + 1);
    }
    if (LQ > 1 && tid >= 64 && jja + 4 <= jt) {
      const uint4* s2 = reinterpret_cast<const uint4*>(xblk + (long long)(jja + 4) * p.row_elems + nroff);
      xr2 = __ldg(s2);
      xr3 = __ldg(s2 + 1);
    }
    if (tid >= 64) crow = __ldg(p.cache_loc + (long long)b * LQ + jt);   // the cache row of this token
  }
  const __nv_bfloat16* gbase = xrow + (p.hq + 2 * p.hkv) * 64 + (16 * hp) * 64;
  const int pg = tid >> 4, dc = tid & 15, rl = pg >> p.lspr, sub = pg & ((1 << p.lspr) - 1);
  uint4 gate4 = make_uint4(0u, 0u, 0u, 0u);
  uint2 gate2 = make_uint2(0u, 0u);
  uint32_t gate1 = 0u;   // cluster owner: row (c << lrf) + warp, dims 2*lane, 2*lane+1
  if (CLU && warp < (1 << p.lrf))
    gate1 = __ldg(reinterpret_cast<const uint32_t*>(gbase + ((c << p.lrf) + warp) * 64 + 2 * lane));
  if (G == 1) gate4 = __ldg(reinterpret_cast<const uint4*>(gbase + (tid >> 3) * 64 + (tid & 7) * 8));
  else if (!CLU && !WIN && p.h16 && c < 16 && tid < 8) gate4 = __ldg(reinterpret_cast<const uint4*>(gbase + c * 64 + tid * 8));
  else if (c < F && sub == 0) gate2 = __ldg(reinterpret_cast<const uint2*>(gbase + ((c << p.lrf) + rl) * 64 + dc * 4));


#if LL_PREFETCH
  if(c<F) {
    const int spr=1<<p.lspr;
    const int row=(c<<p.lrf)+rl;
#pragma unroll
    for(int i=0;i<MAXI;++i) {
      const int part=sub+spr*i;
      if(part<G) {
        float* pp=p.part_o+(((long long)v*G+part)*16+row)*64+dc*4;
        if((dc&7)==0) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(pp));
        if(dc==0) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p.part_ml+((long long)v*G+part)*16+row));
      }
    }
  }
#endif
  // ---- key range
  int kend;
  if (WIN) {
    const int lo = max(0, s + jt + 1 - p.window);
    const int K = s + jt + 1 - lo;
    kbeg = lo + (c * K) / G;
    kend = lo + ((c + 1) * K) / G;
    for (int i = tid; i < kend - kbeg; i += NT) cp4(smem_u32(s_pt + i), pt_b + kbeg + i);
    cp_commit();
  } else {
    kend = min(kbeg + p.chunk, s + jt + 1);
  }
  const int kold = min(kend, s);                 // positions below come from the cache, position s is the new token
  const int ntiles = (max(0, kend - kbeg) + 31) >> 5;
  const int nmine = ntiles > warp ? (ntiles - warp + NW - 1) / NW : 0;
  const bool owner = kbeg <= s + jt && s + jt < kend;   // holds this token's position: writes its cache row
  const bool has_new = kend > s;                        // holds block positions: builds their K/V rows
  if (ROPE) {   // (cos, sin) of position s + j: q's token always, the block's new tokens 0..jt where needed
    const int j0 = has_new ? 0 : jt, nent = 32 * (jt + 1 - j0);
#pragma unroll
    for (int e = tid; e < nent; e += NT) {
      const int jr = j0 + (e >> 5);
      float sn, cn;
      rope_sc((float)(s + jr) * invf, sn, cn);
      s_rope[jr * 64 + (e & 31)] = cn;
      s_rope[jr * 64 + 32 + (e & 31)] = sn;
    }
  }

  const uint32_t wring = ring_s + warp * (D * WST);
  const uint64_t pol_ef = l2_evict_first_policy();   // att-6
  auto issue = [&](int i) {   // the warp's i-th tile -> slot i % D; rows past the cached range are zero-filled
    const int pos0 = kbeg + 32 * (warp + NW * i);
    const uint32_t slot = wring + (i % D) * WST;
    const int ch = lane & 7;
    const int page_slot = STREAM_CA ? (warp * D + (i % D)) * 32 : pos0 - kbeg;
    if (DFA_FAST && (D == 2 || WIN) && p.off32 && pos0 + 32 <= kold) {   // full tile (warp-uniform): plain copies,
      // 32-bit offsets; two-CTA/SM full (decode B >= 2) and sliding instances only (decode-1 full: no cold gain)
      const uint32_t ob = (uint32_t)(hb + 16 * ch), rb32 = (uint32_t)rb;
      int rw[8];
#pragma unroll
      for (int e = 0; e < 8; e++) rw[e] = s_pt[page_slot + (lane >> 3) + 4 * e];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int r = (lane >> 3) + 4 * e;
        const uint32_t off = (uint32_t)rw[e] * rb32 + ob;
        if constexpr (STREAM_CA) {
          cp16caf(slot + swz(r, ch), p.k_cache + off, pol_ef);
          cp16caf(slot + 4096 + swz(r, ch), p.v_cache + off, pol_ef);
        } else {
          cp16fh(slot + swz(r, ch), p.k_cache + off, pol_ef);
          cp16fh(slot + 4096 + swz(r, ch), p.v_cache + off, pol_ef);
        }
      }
    if constexpr (STREAM_CA) {
      const int next = pos0 + 32 * NW * D + lane;
      if (next < p.max_pages) cp4(smem_u32(s_pt + page_slot + lane), pt_b + next);
    }
      return;
    }
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int r = (lane >> 3) + 4 * e;
      const int pos = pos0 + r;
      const bool ok = pos < kold;
      const int row = ok ? s_pt[page_slot + r] : 0;
      const long long off = (long long)row * rb + hb + 16 * ch;
      if constexpr (STREAM_CA) {
        cp16ca(slot + swz(r, ch), p.k_cache + off, ok ? 16u : 0u, pol_ef);
        cp16ca(slot + 4096 + swz(r, ch), p.v_cache + off, ok ? 16u : 0u, pol_ef);
      } else {
        cp16h(slot + swz(r, ch), p.k_cache + off, ok ? 16u : 0u, pol_ef);
        cp16h(slot + 4096 + swz(r, ch), p.v_cache + off, ok ? 16u : 0u, pol_ef);
      }
    }
    if constexpr (STREAM_CA) {
      const int next = pos0 + 32 * NW * D + lane;
      if (next < p.max_pages) cp4(smem_u32(s_pt + page_slot + lane), pt_b + next);
    }
  };
  if (!WIN) {   // page rows are in: start the K/V loads before the query math
    cp_wait<0>();
    // Streamed page rings are private to each warp; the original staged table is shared by the CTA.
    if constexpr (STREAM_CA) __syncwarp();
    else __syncthreads();
#pragma unroll 1
    for (int d = 0; d < D; d++) {
      if (d < nmine) issue(d);
      cp_commit();
    }
  }
  // No RoPE table is produced by the full STREAM_CA specialization. Query/new-KV publication below
  // still retains the CTA barrier before any cross-warp reads.
  if constexpr (!STREAM_CA) __syncthreads();   // s_rope

  // ---- queries (warps 0-1) and the new K/V rows (warps 2-3; LQ == 8: two passes, tokens 0-3 then 4-7) -> E4M3
  auto qk_row = [&](const uint4& ra, const uint4& rb2, int jj, bool isq, bool use) {
    float x[16];
    x[0] = bflo(ra.x); x[1] = bfhi(ra.x); x[2] = bflo(ra.y); x[3] = bfhi(ra.y);
    x[4] = bflo(ra.z); x[5] = bfhi(ra.z); x[6] = bflo(ra.w); x[7] = bfhi(ra.w);
    x[8] = bflo(rb2.x); x[9] = bfhi(rb2.x); x[10] = bflo(rb2.y); x[11] = bfhi(rb2.y);
    x[12] = bflo(rb2.z); x[13] = bfhi(rb2.z); x[14] = bflo(rb2.w); x[15] = bfhi(rb2.w);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; e++) ss += x[e] * x[e];
    ss += __shfl_xor_sync(DFULL, ss, 1);
    ss += __shfl_xor_sync(DFULL, ss, 2);
    const int part = tid & 3;
    const bool isv = !isq && (nrr >> 1);
    const float post = isq ? 1.f : (isv ? __frcp_rn(vscale) : __frcp_rn(kscale));
    const float rs = isv ? post : rsqrtf(ss * (1.f / 64.f) + p.eps) * post;
#pragma unroll
    for (int e = 0; e < 16; e++) x[e] *= rs;
    if (ROPE && !isv) {
      const float* rp = s_rope + (isq ? jt : jj) * 64;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int f = part * 8 + e;
        const float cn = rp[f], sn = rp[32 + f];
        const float ev = x[2 * e], od = x[2 * e + 1];
        x[2 * e] = ev * cn - od * sn;
        x[2 * e + 1] = ev * sn + od * cn;
      }
    }
    uint4 q8;
    q8.x = e4m3x2(x[0], x[1]) | (e4m3x2(x[2], x[3]) << 16);
    q8.y = e4m3x2(x[4], x[5]) | (e4m3x2(x[6], x[7]) << 16);
    q8.z = e4m3x2(x[8], x[9]) | (e4m3x2(x[10], x[11]) << 16);
    q8.w = e4m3x2(x[12], x[13]) | (e4m3x2(x[14], x[15]) << 16);
    if (isq) {
      *reinterpret_cast<uint4*>(s_q8 + (tid >> 2) * 64 + part * 16) = q8;
    } else if (use) {
      const int off = (nrr & 1) * 64 + part * 16;
      *reinterpret_cast<uint4*>(s_new + jj * 256 + (isv ? 128 : 0) + off) = q8;
      if (owner && jj == jt) *reinterpret_cast<uint4*>((isv ? p.v_cache : p.k_cache) + crow * rb + hb + off) = q8;
    }
  };
  if (LQ == 1) {
    if (warp < 3) qk_row(xr0, xr1, 0, warp < 2, owner && lane < 16);
  } else {
    if (warp < 2 || has_new) qk_row(xr0, xr1, jja, warp < 2, jja <= jt);   // warps 0-1: q rows; 2-3: tokens 0-3
    if (warp >= 2 && jt >= 4 && has_new) qk_row(xr2, xr3, jja + 4, false, jja + 4 <= jt);   // tokens 4-7
  }
  if (WIN) cp_wait<0>();   // page rows
  __syncthreads();         // s_q8, s_new, s_pt
  if (WIN) {
#pragma unroll 1
    for (int d = 0; d < D; d++) {
      if (d < nmine) issue(d);
      cp_commit();
    }
  }

  uint32_t qh[16];   // f16 A fragments: chunk i of KV head 0's rows (gid), then of head 1's rows (gid + 8)
#pragma unroll
  for (int i = 0; i < 4; i++) {
    e4m3x4_to_f16(*reinterpret_cast<const uint32_t*>(s_q8 + gid * 64 + 16 * i + 4 * tig), qh[2 * i], qh[2 * i + 1]);
    e4m3x4_to_f16(*reinterpret_cast<const uint32_t*>(s_q8 + (8 + gid) * 64 + 16 * i + 4 * tig), qh[8 + 2 * i], qh[9 + 2 * i]);
  }
  float o[2][4][4];
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int mt = 0; mt < 4; mt++) o[h][mt][0] = o[h][mt][1] = o[h][mt][2] = o[h][mt][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  const float sc = p.sc_log2 * kscale;

  // ---- main loop: each warp streams its own tiles
  for (int k = 0; k < nmine; k++) {
    cp_wait<D - 1>();
    const int t = warp + NW * k;
    const uint32_t st = wring + (k % D) * WST;
    {   // the block's new rows inside this tile (positions s.., zero-filled by the copy) come from smem
      const int pos0 = kbeg + 32 * t;
      const int n0 = max(pos0, s), n1 = min(pos0 + 32, kend);
      for (int q = lane; q < (n1 - n0) * 16; q += 32) {
        const int pos = n0 + (q >> 4), hv = (q >> 3) & 1, ch = q & 7;
        st_shared_u4(st + hv * 4096 + swz(pos - pos0, ch),
                     *reinterpret_cast<const uint4*>(s_new + (pos - s) * 256 + hv * 128 + 16 * ch));
      }
    }
    __syncwarp();
        tile_compute(o, m, l, qh, st, min(32, kend - (kbeg + 32 * t)), sc, lane);
    __syncwarp();
    if (k + D < nmine) issue(k + D);
    cp_commit();
  }
  cp_wait<0>();
  l[0] += __shfl_xor_sync(DFULL, l[0], 1); l[0] += __shfl_xor_sync(DFULL, l[0], 2);
  l[1] += __shfl_xor_sync(DFULL, l[1], 1); l[1] += __shfl_xor_sync(DFULL, l[1], 2);
  const int NPART = G;
  {
  __syncthreads();   // rings drained: scratch
  float* s_o = s_f;                       // [NW][16 rows][68]
  float* s_m = s_f + NW * 16 * 68;        // [NW][16]
  float* s_l = s_m + NW * 16;
  if (tig == 0) {
    s_m[warp * 16 + gid] = m[0]; s_m[warp * 16 + 8 + gid] = m[1];
    s_l[warp * 16 + gid] = l[0]; s_l[warp * 16 + 8 + gid] = l[1];
  }
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
      for (int cc = 0; cc < 4; cc++)
        s_o[(warp * 16 + 8 * h + 2 * tig + (cc & 1)) * 68 + 16 * mt + 2 * gid + (cc >> 1)] = o[h][mt][cc];
  __syncthreads();
  // ---- CTA merge: thread = (row tid>>3, dims 8*(tid&7)..+8)
  const int hl = tid >> 3, d8 = (tid & 7) * 8;
  float M = NEG_INF;
#pragma unroll
  for (int w = 0; w < NW; w++) M = fmaxf(M, s_m[w * 16 + hl]);
  float Ls = 0.f, acc[8];
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i] = 0.f;
#pragma unroll
  for (int w = 0; w < NW; w++) {
    const float mw = s_m[w * 16 + hl];
    const float f = (mw == NEG_INF) ? 0.f : ex2f(mw - M);
    Ls += s_l[w * 16 + hl] * f;
    const float4 a = *reinterpret_cast<const float4*>(s_o + (w * 16 + hl) * 68 + d8);
    const float4 bq = *reinterpret_cast<const float4*>(s_o + (w * 16 + hl) * 68 + d8 + 4);
    acc[0] += a.x * f; acc[1] += a.y * f; acc[2] += a.z * f; acc[3] += a.w * f;
    acc[4] += bq.x * f; acc[5] += bq.y * f; acc[6] += bq.z * f; acc[7] += bq.w * f;
  }
  if (G == 1) {
    const float inv = (Ls > 0.f) ? vscale * __frcp_rn(Ls) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { acc[i] *= inv; ss += acc[i] * acc[i]; }
    ss += __shfl_xor_sync(DFULL, ss, 1); ss += __shfl_xor_sync(DFULL, ss, 2); ss += __shfl_xor_sync(DFULL, ss, 4);
    const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const uint32_t gw[4] = {gate4.x, gate4.y, gate4.z, gate4.w};
    uint32_t ow[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float y0 = __fdividef(acc[2 * i] * rstd, 1.f + __expf(-bflo(gw[i])));
      const float y1 = __fdividef(acc[2 * i + 1] * rstd, 1.f + __expf(-bfhi(gw[i])));
      __nv_bfloat162 h2 = __floats2bfloat162_rn(y0, y1);
      ow[i] = *reinterpret_cast<uint32_t*>(&h2);
    }
    *reinterpret_cast<uint4*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + hl) * 64 + d8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    return;
  }
  if (CLU) {
    // push with plain DSMEM stores; a cluster barrier publishes them
    {
      const int owner = hl >> p.lrf;
      const uint32_t ldst = smem_u32(s_recv + (((hl & ((1 << p.lrf) - 1)) * G + c) * 68 + d8));
      uint32_t rdst;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(ldst), "r"(owner));
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(rdst), "f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]) : "memory");
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(rdst + 16), "f"(acc[4]), "f"(acc[5]), "f"(acc[6]), "f"(acc[7]) : "memory");
      if ((tid & 7) == 0)
        asm volatile("st.shared::cluster.v2.f32 [%0], {%1,%2};" :: "r"(rdst + (64 - d8) * 4), "f"(M), "f"(Ls) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  } else {
    if (!WIN && p.h16) {   // att-6: O/l in f16, [unit][row][part] so a row's partials are contiguous
      const float inv = (Ls > 0.f) ? __frcp_rn(Ls) : 0.f;
      __half2 h0 = __floats2half2_rn(acc[0] * inv, acc[1] * inv), h1 = __floats2half2_rn(acc[2] * inv, acc[3] * inv);
      __half2 h2 = __floats2half2_rn(acc[4] * inv, acc[5] * inv), h3 = __floats2half2_rn(acc[6] * inv, acc[7] * inv);
      const long long pr = ((long long)v * 16 + hl) * G + c;
      __stcg(reinterpret_cast<uint4*>(reinterpret_cast<__half*>(p.part_o) + pr * 64 + d8),
             make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                        *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3)));
      if ((tid & 7) == 0) __stcg(p.part_ml + pr, make_float2(M, Ls));
    } else {
    float* dst = p.part_o + ((long long)blockIdx.x * 16 + hl) * 64 + d8;

    // Strong accesses with GPU scope give single-copy atomicity to each word
    // read by the relaxed polling consumer. Cache operators alone do not.
    asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(acc[0]),"f"(acc[1]),"f"(acc[2]),"f"(acc[3]) : "memory");
    asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst+4), "f"(acc[4]),"f"(acc[5]),"f"(acc[6]),"f"(acc[7]) : "memory");
    if((tid&7)==0) asm volatile("st.relaxed.gpu.global.v2.f32 [%0], {%1,%2};" :: "l"(p.part_ml+(long long)blockIdx.x*16+hl),"f"(M),"f"(Ls) : "memory");
    }
    if (c >= F) return;
  }
  }

  // ---- finalizer c: rows [c*RF, (c+1)*RF); 16 threads per (row, partial subset), 4 dims each
  const int SPR = 1 << p.lspr;
  const int row = (c << p.lrf) + rl;
  float2 ml[MAXI];
  float4 ov[MAXI];
  if (CLU) {
    if (warp >= (1 << p.lrf)) return;   // arrived already; only the owner warps wait
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    {
      const float* rp = s_recv + (warp * G) * 68;
      float mg[16], lg[16];
      float2 og[16];
#pragma unroll
      for (int g = 0; g < 16; g++) {
        const bool ok = g < G;
        mg[g] = ok ? rp[g * 68 + 64] : NEG_INF;
        lg[g] = ok ? rp[g * 68 + 65] : 0.f;
        og[g] = ok ? *reinterpret_cast<const float2*>(rp + g * 68 + 2 * lane) : make_float2(0.f, 0.f);
      }
      float Mx = NEG_INF;
#pragma unroll
      for (int g = 0; g < 16; g++) Mx = fmaxf(Mx, mg[g]);
      float Lx = 0.f, ax = 0.f, ay = 0.f;
#pragma unroll
      for (int g = 0; g < 16; g++) {
        const float f = (mg[g] == NEG_INF) ? 0.f : ex2f(mg[g] - Mx);
        Lx += f * lg[g]; ax += f * og[g].x; ay += f * og[g].y;
      }
      const float inv = (Lx > 0.f) ? vscale * __frcp_rn(Lx) : 0.f;
      ax *= inv; ay *= inv;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) ss += __shfl_xor_sync(DFULL, ss, o2);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
      const float y0 = __fdividef(ax * rstd, 1.f + __expf(-bflo(gate1)));
      const float y1 = __fdividef(ay * rstd, 1.f + __expf(-bfhi(gate1)));
      __nv_bfloat162 h2 = __floats2bfloat162_rn(y0, y1);
      *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + (c << p.lrf) + warp) * 64 + 2 * lane) = h2;
    }
    return;
    const float* rb0 = s_recv + (rl * G + sub) * 68;
#pragma unroll
    for (int i = 0; i < MAXI; i++) {
      const bool ok = sub + SPR * i < NPART;
      const float* rp = rb0 + SPR * i * 68;
      ml[i] = ok ? *reinterpret_cast<const float2*>(rp + 64) : make_float2(NEG_INF, 0.f);
      ov[i] = ok ? reinterpret_cast<const float4*>(rp)[dc] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  } else {
    if (!WIN && p.h16) {   // att-6 h16b: row c from G f16 partials (O/l) + (m, l); compile-time loops, one block barrier
      float sg[8];
      if (tid < 8) {   // gate sigmoids of dims 8 tid .. 8 tid + 7 while the counter is polled
        const uint32_t gw[4] = {gate4.x, gate4.y, gate4.z, gate4.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          sg[2 * i] = __frcp_rn(1.f + __expf(-bflo(gw[i])));
          sg[2 * i + 1] = __frcp_rn(1.f + __expf(-bfhi(gw[i])));
        }
      }
      if (tid == NT - 1) {
        int* ctr = p.counters + v * F + c;
        while (ld_acquire(ctr) < NPART) __nanosleep(20);
        *ctr = 0;   // every arrival is in: reset for the next call
      }
      __syncwarp();
      __syncthreads();   // the acquire (with its L1 invalidation) is ordered before every thread's loads
      const long long rbase = ((long long)v * 16 + c) * NPART;
      const float2* mlr = p.part_ml + rbase;
      const uint4* orow = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(p.part_o) + rbase * 64);
      const int dq = tid & 7, cq = tid >> 3;   // dims 8 dq .. 8 dq + 7 of partials cq, cq + 16, ...
      auto fin16 = [&](auto kh_c) {
        constexpr int KH = decltype(kh_c)::value;
        uint4 oq[KH];
        float2 mlk[KH];
#pragma unroll
        for (int k = 0; k < KH; k++) {
          const int pc = cq + 16 * k;
          oq[k] = make_uint4(0u, 0u, 0u, 0u);
          mlk[k] = make_float2(NEG_INF, 0.f);
          if (pc < NPART) {
            asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(oq[k].x), "=r"(oq[k].y), "=r"(oq[k].z), "=r"(oq[k].w)
                         : "l"(orow + pc * 8 + dq));
            asm volatile("ld.global.v2.f32 {%0,%1}, [%2];" : "=f"(mlk[k].x), "=f"(mlk[k].y) : "l"(mlr + pc));
          }
        }
        float mw = NEG_INF;
#pragma unroll
        for (int k = 0; k < KH; k++) mw = fmaxf(mw, mlk[k].x);
        mw = fmaxf(mw, __shfl_xor_sync(DFULL, mw, 8));
        mw = fmaxf(mw, __shfl_xor_sync(DFULL, mw, 16));
        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float lw = 0.f;
#pragma unroll
        for (int k = 0; k < KH; k++) {
          const float w = (mlk[k].x == NEG_INF) ? 0.f : ex2f(mlk[k].x - mw) * mlk[k].y;
          lw += w;
          const __half2* hq2 = reinterpret_cast<const __half2*>(&oq[k]);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const float2 f2 = __half22float2(hq2[j]);
            a8[2 * j] = fmaf(w, f2.x, a8[2 * j]);
            a8[2 * j + 1] = fmaf(w, f2.y, a8[2 * j + 1]);
          }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) { a8[j] += __shfl_xor_sync(DFULL, a8[j], 8); a8[j] += __shfl_xor_sync(DFULL, a8[j], 16); }
        lw += __shfl_xor_sync(DFULL, lw, 8);
        lw += __shfl_xor_sync(DFULL, lw, 16);
        if (lane < 8) {
          *reinterpret_cast<float4*>(s_h16 + warp * 64 + 8 * lane) = make_float4(a8[0], a8[1], a8[2], a8[3]);
          *reinterpret_cast<float4*>(s_h16 + warp * 64 + 8 * lane + 4) = make_float4(a8[4], a8[5], a8[6], a8[7]);
        }
        if (lane == 0) { s_h16[4 * 64 + warp] = mw; s_h16[4 * 64 + 4 + warp] = lw; }
      };
      if (NPART <= 144) fin16(std::integral_constant<int, 9>{});
      else fin16(std::integral_constant<int, 16>{});
      __syncthreads();
      if (tid < 8) {   // combine the 4 warps: dims 8 tid .. 8 tid + 7
        float fw[4];
        float Mx = NEG_INF, Lx = 0.f;
#pragma unroll
        for (int w = 0; w < 4; w++) Mx = fmaxf(Mx, s_h16[4 * 64 + w]);
#pragma unroll
        for (int w = 0; w < 4; w++) {
          const float mv = s_h16[4 * 64 + w];
          fw[w] = (mv == NEG_INF) ? 0.f : ex2f(mv - Mx);
          Lx = fmaf(fw[w], s_h16[4 * 64 + 4 + w], Lx);
        }
        const float inv = (Lx > 0.f) ? vscale * __frcp_rn(Lx) : 0.f;
        float a8[8];
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          a8[j] = (fw[0] * s_h16[0 * 64 + 8 * tid + j] + fw[1] * s_h16[1 * 64 + 8 * tid + j] +
                   fw[2] * s_h16[2 * 64 + 8 * tid + j] + fw[3] * s_h16[3 * 64 + 8 * tid + j]) * inv;
          ss += a8[j] * a8[j];
        }
        ss += __shfl_xor_sync(0xffu, ss, 1); ss += __shfl_xor_sync(0xffu, ss, 2); ss += __shfl_xor_sync(0xffu, ss, 4);
        const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
        uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          __nv_bfloat162 h2 = __floats2bfloat162_rn(a8[2 * i] * rstd * sg[2 * i], a8[2 * i + 1] * rstd * sg[2 * i + 1]);
          ow[i] = *reinterpret_cast<uint32_t*>(&h2);
        }
        *reinterpret_cast<uint4*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + c) * 64 + 8 * tid) =
            make_uint4(ow[0], ow[1], ow[2], ow[3]);
      }
      return;
    }


    const long long pslot0 = (long long)v * NPART + sub;
    float2* pml = p.part_ml + pslot0 * 16 + row;
    float4* pov = reinterpret_cast<float4*>(p.part_o + (pslot0 * 16 + row) * 64) + dc;
    uint32_t pend=0;
#pragma unroll
    for(int i=0;i<MAXI;++i) {
      ml[i]=make_float2(NEG_INF,0.f);ov[i]=make_float4(0.f,0.f,0.f,0.f);
      if(sub+SPR*i<NPART) pend|=1u<<i;
    }
#pragma unroll 1
    for(int it=0;pend && it<(1<<20);++it) {
      // Pipeline all this thread's outstanding loads before checking readiness.
#pragma unroll
      for(int i=0;i<MAXI;++i) {
        if(pend&(1u<<i)) {
          asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(ov[i].x),"=f"(ov[i].y),"=f"(ov[i].z),"=f"(ov[i].w) : "l"(pov+(long long)SPR*i*256) : "memory");
          asm volatile("ld.relaxed.gpu.global.v2.f32 {%0,%1}, [%2];" : "=f"(ml[i].x),"=f"(ml[i].y) : "l"(pml+(long long)SPR*i*16) : "memory");
        }
      }
#pragma unroll
      for(int i=0;i<MAXI;++i) {
        const bool ready=__float_as_uint(ov[i].x)!=0xffffffffu && __float_as_uint(ov[i].y)!=0xffffffffu && __float_as_uint(ov[i].z)!=0xffffffffu && __float_as_uint(ov[i].w)!=0xffffffffu && __float_as_uint(ml[i].x)!=0xffffffffu && __float_as_uint(ml[i].y)!=0xffffffffu;
        if(ready)pend&=~(1u<<i);
      }
    }
    if(pend)asm volatile("trap;");
    // Metadata was read by every lane in a halfwarp. Complete those reads before
    // its one owner resets it. Output vectors retain one consumer each.
    __syncwarp();
#pragma unroll
    for(int i=0;i<MAXI;++i) {
      if(sub+SPR*i<NPART) {
        asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1,%1,%1,%1};" :: "l"(pov+(long long)SPR*i*256),"r"(0xffffffffu) : "memory");
        if(dc==0)asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%1};" :: "l"(pml+(long long)SPR*i*16),"r"(0xffffffffu) : "memory");
      }
    }
  }
  // merge this thread's partials (own max), then the SPR subsets of the row
  float Mt = NEG_INF;
#pragma unroll
  for (int i = 0; i < MAXI; i++) Mt = fmaxf(Mt, ml[i].x);
  float Lt = 0.f;
  float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int i = 0; i < MAXI; i++) {
    const float f = (ml[i].x == NEG_INF) ? 0.f : ex2f(ml[i].x - Mt);
    Lt += f * ml[i].y;
    a4.x += f * ov[i].x; a4.y += f * ov[i].y; a4.z += f * ov[i].z; a4.w += f * ov[i].w;
  }
  // merge the row's SPR subsets: partner half-warp by shuffle, then the row's other warps through smem
  auto merge2 = [&](float Mo, float Lo, float4 ao) {
    const float Mn = fmaxf(Mt, Mo);
    const float fa = (Mt == NEG_INF) ? 0.f : ex2f(Mt - Mn), fb = (Mo == NEG_INF) ? 0.f : ex2f(Mo - Mn);
    a4.x = fa * a4.x + fb * ao.x; a4.y = fa * a4.y + fb * ao.y; a4.z = fa * a4.z + fb * ao.z; a4.w = fa * a4.w + fb * ao.w;
    Lt = fa * Lt + fb * Lo;
    Mt = Mn;
  };
  if (SPR >= 2) {
    float4 ao;
    const float Mo = __shfl_xor_sync(DFULL, Mt, 16), Lo = __shfl_xor_sync(DFULL, Lt, 16);
    ao.x = __shfl_xor_sync(DFULL, a4.x, 16); ao.y = __shfl_xor_sync(DFULL, a4.y, 16);
    ao.z = __shfl_xor_sync(DFULL, a4.z, 16); ao.w = __shfl_xor_sync(DFULL, a4.w, 16);
    merge2(Mo, Lo, ao);
  }
  bool fin = (SPR == 1) || lane < 16;     // lanes that finalize their row
  if (SPR >= 4) {
    if (lane < 16) { s_mx[warp * 16 + dc] = Mt; s_ls[warp * 16 + dc] = Lt; s_acc[warp * 16 + dc] = a4; }
    __syncthreads();
    const int wpr = SPR >> 1;               // warps per row
    fin = lane < 16 && (warp & (wpr - 1)) == 0;
    if (fin) {
      for (int w = 1; w < wpr; w++) merge2(s_mx[(warp + w) * 16 + dc], s_ls[(warp + w) * 16 + dc], s_acc[(warp + w) * 16 + dc]);
    }
  }
  const float Lr = Lt;
  const float inv = (Lr > 0.f) ? vscale * __frcp_rn(Lr) : 0.f;
  a4.x *= inv; a4.y *= inv; a4.z *= inv; a4.w *= inv;
  float ss = a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
  ss += __shfl_xor_sync(DFULL, ss, 1); ss += __shfl_xor_sync(DFULL, ss, 2);
  ss += __shfl_xor_sync(DFULL, ss, 4); ss += __shfl_xor_sync(DFULL, ss, 8);
  if (fin) {
    const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const float y0 = __fdividef(a4.x * rstd, 1.f + __expf(-bflo(gate2.x)));
    const float y1 = __fdividef(a4.y * rstd, 1.f + __expf(-bfhi(gate2.x)));
    const float y2 = __fdividef(a4.z * rstd, 1.f + __expf(-bflo(gate2.y)));
    const float y3 = __fdividef(a4.w * rstd, 1.f + __expf(-bfhi(gate2.y)));
    __nv_bfloat162 w01 = __floats2bfloat162_rn(y0, y1), w23 = __floats2bfloat162_rn(y2, y3);
    *reinterpret_cast<uint2*>(p.out + (((long long)b * LQ + jt) * p.hq + 16 * hp + row) * 64 + 4 * dc) =
        make_uint2(*reinterpret_cast<uint32_t*>(&w01), *reinterpret_cast<uint32_t*>(&w23));
  }
}



}  // namespace dfa_ll20

void launch_ll20(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                torch::Tensor counters, int64_t hq, int64_t hkv, int64_t window, int64_t G,
                int64_t F, int64_t chunk, double sc_log2, int64_t rope, int64_t cluster, int64_t d2, int64_t lq,
                int64_t h16) {
  dfa_ll20::Params p;
  p.h16 = (int)h16;
  p.off32 = (k_cache.numel() < (1ll << 32) && v_cache.numel() < (1ll << 32)) ? 1 : 0;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.part_o = part_o.data_ptr<float>();
  p.part_ml = reinterpret_cast<float2*>(part_ml.data_ptr<float>());
  p.counters = counters.data_ptr<int>();
  p.NP = (int)(hkv / 2);
  p.hq = (int)hq;
  p.hkv = (int)hkv;
  p.max_pages = (int)page_table.size(1);
  p.row_elems = (int)qkv.stride(0);
  p.window = (int)window;
  p.G = (int)G;
  p.F = (int)F;
  p.chunk = (int)chunk;
  p.sc_log2 = (float)sc_log2;
  p.eps = 1e-5f;
  const int B = (int)seq_lens.size(0);
  const int LQ = (int)lq;   // 1: decode; 8: verify block with every token as its own virtual request
  TORCH_CHECK(LQ == 1 || (LQ == 8 && window && rope && d2 == 0), "launch_ll20: q_len 8 needs a sliding RoPE layer");
  const int grid = B * p.NP * LQ * p.G;
  int lrf = 0;
  while ((1 << lrf) * p.F < 16) ++lrf;                 // rows per finalizer = 16 / F
  p.lrf = (p.G == 1) ? 0 : lrf;
  p.lspr = (p.G == 1) ? 0 : 3 - lrf;                    // slots per row = 8 / (rows per finalizer)
  const int spr = 1 << p.lspr;
  constexpr int D = DFA_D;
  const int need = (p.G + spr - 1) / spr;   // partials per finalizer thread
  const int ptcap = window ? (int)((window + p.G - 1) / p.G + 1) : p.chunk;
  p.ptcap = (ptcap + 3) & ~3;
  bool clu = cluster != 0;
  const bool two = d2 != 0 && !window && !clu;   // full layers, two CTAs per SM: ring depth 2
  // Stream page indices only for large full-decode batches. This keeps the L1-cached K/V path within the
  // shared-memory capacity where it is beneficial; all short contexts retain the established path.
  const bool stream_ca = true;
  if (stream_ca) p.ptcap = dfa_ll20::NW * 2 * 32;
  int smem = dfa_ll20::NW * (two ? 2 : D) * dfa_ll20::WST + 16 * 64 + LQ * 512 + p.ptcap * 4 + (clu ? 16 * 68 * 4 + 16 : 0);
  if (stream_ca) smem = max(smem, 80 * 1024);   // retain capacity for two CTAs per SM
  // one CTA per SM inside a cluster; cluster == 2: smem not raised (the clusters then need two-CTA/SM capacity to
  // fit at once, while the grid itself still spreads over the SMs)
  if (clu && cluster != 2 && smem < 116 * 1024) smem = 116 * 1024;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto go = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (!clu) {
      kern<<<grid, dfa_ll20::NT, smem, stream>>>(p);
      return;
    }
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(dfa_ll20::NT); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = p.G; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, p);
  };
  TORCH_CHECK((p.h16 ? (p.F == 16 && p.G <= 16 * dfa_ll20::MAXI && p.G <= 2 * dfa_ll20::NT) : need <= dfa_ll20::MAXI) && smem <= 227 * 1024, "launch_ll20: bad split");
  TORCH_CHECK(!clu || (p.F == p.G && p.G <= 16), "launch_ll20: cluster merge needs F == G <= 16");
  TORCH_CHECK(!window && !rope && LQ == 1 && two && !clu && !p.h16 && need <= 4 && G >= 2, "development full decode only");
  auto kern = need<=2 ? dfa_ll20::dec_kernel<false,false,2,2,false,1,true> : dfa_ll20::dec_kernel<false,false,2,4,false,1,true>;
  int blocks=0; cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kern,dfa_ll20::NT,smem);
  int dev=0,sms=0;cudaGetDevice(&dev);cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev);
  TORCH_CHECK(grid<=blocks*sms,"grid exceeds capacity");
  go(kern);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}



std::vector<int64_t> ll20_resources() {
  auto k=dfa_ll20::dec_kernel<false,false,2,2,false,1,true>;
  cudaFuncAttributes a;cudaFuncGetAttributes(&a,k);
  cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,80*1024);
  int blocks=0;cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,k,dfa_ll20::NT,80*1024);
  return {a.numRegs,(int64_t)a.sharedSizeBytes,(int64_t)a.localSizeBytes,blocks};
}
#define DSL_QKT
namespace head14 {
#define HEAD_G 16
#define HEAD_NW 4
#define HEAD_SOLO 1
#ifndef DSL_NW
#define DSL_NW 8
#endif
#ifndef DSL_NOPM
#define DSL_PM
#endif
#ifndef DSL_NWV
#define DSL_NWV DSL_NW   // warps per CTA on the verify (q_len 8) cluster path
#endif
#ifndef DSL_NWC2
#define DSL_NWC2 DSL_NW  // warps per CTA on the decode cluster paths at natural shared memory (2 CTAs/SM)
#endif
#ifndef DSL_NOVEARLY
#define DSL_VEARLY       // V^T fragments built right after QK (V lands while QK runs), PV right after the softmax
#endif
#ifndef DSL_NOFIN2
#define DSL_FIN2         // owner: L summed from broadcast reads (no shuffles), sigmoid(gate) before the wait
#endif
#ifndef DSL_NOPTPF
#define DSL_PTPF         // page-table rows prefetched into L2 when the table is small (shape gate, see launch_dsl)
#endif
#ifndef DSL_PTPF_EARLY
#define DSL_PTPF_LATE    // the prefetch branch sits AFTER the early loads: that branch also keeps ptxas from sinking the
                         // query/scale/gate/cache_loc loads below the K/V LDGSTS block (checked in SASS; without it they
                         // issue after the gathers and queue behind them: verify-1 sliding +6-8%, B=2 +9%, d16 +5%)
#endif
#ifndef DSL_PIN_NONE
#define DSL_PIN_CALL1    // v3.5: one thread calls an opaque (__noinline__) function after the early loads; ptxas never moves
                         // instructions across a CALL, so the q/scale/gate/cache_loc loads stay in front of the K/V gathers
                         // (v3.4 got the same pin by accident from the prefetch's 64-bit division subroutine call)
#define DSL_PTPF_HOSTPER // and the prefetch slice is host-computed (32-bit device math: no division call left to rely on)
#endif
#ifndef DSL_NOVTAB
#define DSL_VTAB         // verify: one sincos per thread fills the (position, frequency) RoPE table first; the query and
                         // the new rows read it (verify-1 -1.2%, B=2 -4.5%: the new-row CTA lost its second sincos chain)
#endif
namespace dsl {

constexpr int NT = 128;
#ifdef DSL_PROF
__device__ long long g_dbg[512 * 16 + 512 * 128];
// per-warp stamps (lane 0): [512 CTAs][8 warps][8]
#define TW(k) do { if ((threadIdx.x & 31) == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) :: "memory"); g_dbg[512 * 16 + blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + (k)] = t_; } } while (0)
#define TS(k) do { if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) :: "memory"); g_dbg[blockIdx.x * 16 + (k)] = t_; \
  if ((k) == 0 || (k) == 14) { long long g_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_) :: "memory"); g_dbg[blockIdx.x * 16 + ((k) == 0 ? 7 : 15)] = g_; } } } while (0)
#define TSV(k, dep) do { if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) : "r"((int)(dep)) : "memory"); g_dbg[blockIdx.x * 16 + (k)] = t_; } } while (0)
#else
#define TS(k) do {} while (0)
#define TSV(k, dep) do {} while (0)
#define TW(k) do {} while (0)
#endif
constexpr float LOG2_448 = 8.807354922057604f;
constexpr float NEG_INF = -__builtin_huge_valf();
#define DSF 0xffffffffu

struct Params {   // fields in order of first use
  int max_pages, row_elems, NP, hq, hkv, window, ptpf;   // ptpf: prefetch the page-table rows into L2 (small tables)
  int off32;       // both caches < 2^32 bytes: 32-bit row offsets in the gather fast path
  int ptper;       // page-table prefetch: bytes per CTA slice of a request's row (host-computed, 16-B multiple)
  float sc_log2, eps;
  const int* seq_lens;
  const int* page_table;
  const __nv_bfloat16* qkv;
  const float* inv_freq;
  const float* k_scale;
  const float* v_scale;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  __nv_bfloat16* out;
  float* acc;      // global merge: [nvq][16][64] then [nvq][16], zero between calls
  int* counters;   // global merge: [nvq], zero between calls
  int nvq;         // virtual requests (request, KV pair, token)
  int kv_mb2;      // 2 MB pages spanned by each cache tensor (from its shape)
};

DEVI uint32_t su32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prm(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
DEVI void mma8(float (&c)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {   // rows 8..15 of A are zero
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
DEVI void mmaV(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void hmma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t h2f(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r; }
// two E4M3 (low / high byte of a 16-bit half) -> f16x2, exact
DEVI uint32_t e4lo(uint32_t w) { uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;}\n" : "=r"(r) : "r"(w)); return r; }
DEVI uint32_t e4hi(uint32_t w) { uint32_t r; asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;}\n" : "=r"(r) : "r"(w)); return r; }
DEVI uint32_t pk4(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      " mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
DEVI void cp16(uint32_t dst, const void* src, uint32_t n) {
#ifdef DSL_CA
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
#endif
}
DEVI void cp16f(uint32_t dst, const void* src) {   // full row: no zero-fill operand
#ifdef DSL_CA
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#endif
}
DEVI void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
// A call ptxas cannot see into: it does not move instructions across a CALL, while it does move ld.global.nc loads
// across bar.sync (read-only loads need no ordering) - the call keeps the early loads in front of the K/V gathers.
__device__ __noinline__ void pin_schedule() { asm volatile("" ::: "memory"); }
template <int N> DEVI void waitg() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DEVI void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI void ldsm2t(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
DEVI void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI int ldv_s32(const int* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEVI uint32_t ldv_u32(const void* p) { uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEVI float ldv_f32(const float* p) { float v; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
DEVI uint2 ldv_v2(const void* p) { uint2 v; asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DEVI uint4 ldv_v4(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
DEVI uint32_t swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI float blo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
DEVI uint32_t e4x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
DEVI void rope_sincos(float ang, float& sn, float& cn) {   // fp32 angle, reduced mod 2 pi in double
  const double a = (double)ang;
  const double k = rint(a * 0.15915494309189535);
  const float r = (float)fma(-k, 6.283185307179586, a);
  __sincosf(r, &sn, &cn);   // |r| <= pi: abs error ~1e-6 (the accurate sincosf costs ~1 us of latency here)
}
DEVI void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI uint32_t mapa(uint32_t a, int rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEVI void push2(uint32_t ra, float x, float y, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(ra), "f"(x), "f"(y), "r"(rb) : "memory");
}
DEVI void st2c(uint32_t ra, float x, float y) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(ra), "f"(x), "f"(y) : "memory");
}
DEVI void st1c(uint32_t ra, float x) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(ra), "f"(x) : "memory"); }
DEVI void push1(uint32_t ra, float x, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(x)), "r"(rb) : "memory");
}

template <int LQ, int G, bool ROPE, bool CLU, int NW>
__global__ void __launch_bounds__((NW + 1) * 32, 1) kern(const Params p) {
#ifdef DSL_VEARLY
  constexpr bool VE = true;
#else
  constexpr bool VE = false;
#endif
  constexpr int NTH = NW * 32;
  constexpr int PARTS = NW;     // key parts per CTA: warp (h, part) owns KV head h's rows over one part
  constexpr int NK = ((2048 + G - 1) / G + 127) / 128 * 128;   // most keys per CTA (window 2048), padded to 128 (G = 3: 768)
  constexpr int NH = NK / PARTS;    // keys of one part (computed by its two warps, gathered by them too)
  constexpr int TK = NH < 64 ? NH : (NH % 64 == 0 ? 64 : 32);   // keys per tile (G = 6: 96-key parts in 32-key tiles)
  constexpr int NTT = NH / TK;      // tiles per part
  constexpr int NTN = TK / 8;       // n-tiles per tile
  constexpr int HK = TK;        // keys of a tile gathered by one warp
  constexpr int RPO = CLU ? (8 + G - 1) / G : 16;   // rows finalized per CTA (G = 3: 6, 6, 4; global merge: all 16)
#ifdef DSL_PM
  constexpr int NS = G;             // cluster partials per row (the key parts are added inside the CTA first)
#else
  constexpr int NS = PARTS * G;     // cluster partials per row
#endif
  constexpr int REC = 68;           // floats per partial record
  // G = 6 / 7 (2 CTAs/SM plans): the part partials go into the part's own finished K/V tiles (-15 KB: 101 KB fits twice)
  constexpr bool PAL = CLU && (G == 6 || G == 7);
  static_assert(NH % TK == 0, "tiles");
  static_assert(!CLU || RPO <= NW, "cluster path: one owner warp per finalized row");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sK = smem;
  uint8_t* sV = smem + NK * 128;
  uint8_t* s_new = sV + NK * 128;                                  // [LQ][K 128 B | V 128 B]
  float* s_recv = reinterpret_cast<float*>(s_new + LQ * 256);      // CLU: [RPO][NS][REC]; global: gates [16][64] bf16
  float* s_recvL = s_recv + (CLU ? RPO * NS * REC : 512);          // CLU: [RPO][NS]
  uint64_t* s_bar = reinterpret_cast<uint64_t*>(s_recvL + (CLU ? ((RPO * NS + 3) & ~3) : 4));   // keep 16-B alignment below
  float2* s_rope = reinterpret_cast<float2*>(s_bar + 2);           // [LQ][32] (cos, sin) of positions s + j
  int* s_flag = reinterpret_cast<int*>(s_rope + LQ * 32);
  float* s_part = reinterpret_cast<float*>(s_flag + 4);              // [2 heads][PARTS - 1][32 lanes][20] part partials
  TS(0);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int h = 0, half = warp;   // half = key part
  const int v = blockIdx.x / G;
  int c = blockIdx.x - v * G;
  if (CLU) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
  const int vr = v / LQ, jt = v - vr * LQ;
  const int b = 0, hp = vr;
  // Verify: skip the redundant clamp when every rank's first output row is <=16.
  // Keep the established decode instruction schedule; empty-owner ranks still clamp to zero.
  const int nrows = CLU ? ((LQ > 1 && (G - 1) * RPO <= 8) ? min(RPO, 8 - c * RPO)
                                                          : max(0, min(RPO, 8 - c * RPO))) : 16;
  if (CLU) {
    if (tid == 0) {   // the receive barrier: one local arrival with the expected bytes, completed by the pushes
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(s_bar)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // relaxed arrive: fence.mbarrier_init already orders the init (a .release arrive costs a GPU-scope MEMBAR)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // waited for before the first push
  }

  // ---- loads that need nothing but the parameters (volatile: they stay in front of the gathers)
  const int s = ldv_s32(p.seq_lens + b);
#ifndef DSL_PTPF_TID
#define DSL_PTPF_TID 0
#endif
  // (att-1's idea, att-6's measurement) the request's WHOLE page-table row into L2, split over the request's CTAs: the
  // addresses come from the shape only (the same work whatever seq is); the window's entries, loaded once seq is
  // known, then hit L2 or merge with the in-flight fill. Issued after the issuing thread's own independent loads
  // (DSL_PTPF_LATE). Keep the (runtime) branch even when the prefetch is off: it is the basic-block boundary that pins
  // the early loads in front of the gathers (ptxas moves ld.global.nc past cp.async otherwise, asm volatile or not; the
  // DSL_PROF stamps hide this because their own branches pin the loads - check the plain build's SASS).
  auto ptpf_issue = [&]() {
    if (p.ptpf && tid == DSL_PTPF_TID) {
#ifdef DSL_PTPF_HOSTPER
      // 32-bit math only (the table is <= 1 MB when ptpf is set) and the slice size from the host: no 64-bit division
      // in the issuing warp's prologue
      const int ci = (hp * LQ + jt) * G + c;
      const int tb = p.max_pages * 4 & ~15;
      const int r0 = (b * p.max_pages * 4) & ~15;
      const int r1 = min(tb, ((b + 1) * p.max_pages * 4 + 15) & ~15);
      const int c0 = r0 + ci * p.ptper, c1 = min(r1, c0 + p.ptper);
      if (c1 > c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(p.page_table) + c0), "r"(c1 - c0) : "memory");
#else
      const int nch = 2 * LQ * G, ci = (hp * LQ + jt) * G + c;
      const long long tb = (long long)(p.nvq / (2 * LQ)) * p.max_pages * 4;      // table bytes
      const long long r0 = ((long long)b * p.max_pages * 4) & ~15ll;
      const long long r1 = min(tb & ~15ll, ((long long)(b + 1) * p.max_pages * 4 + 15) & ~15ll);
      const long long per = (((r1 - r0) / nch) + 15) & ~15ll;
      const long long c0 = r0 + ci * per, c1 = min(r1, c0 + per);
      if (c1 > c0)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const char*>(p.page_table) + c0), "r"((int)(c1 - c0)) : "memory");
#endif
    }
  };
#if !defined(DSL_PTPF_LATE) && !defined(DSL_PTPF_NONE)
  ptpf_issue();
#endif
#ifdef DSL_TLB
  // warm the address translation of both cache tensors (one line per 2 MB, extent from the shape) while seq_len and
  // the page entries are in flight
  for (int i = c * NTH + tid; i < p.kv_mb2; i += G * NTH) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.k_cache + ((long long)i << 21)));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.v_cache + ((long long)i << 21)));
  }
#endif
  const int* pt_b = p.page_table + (long long)b * p.max_pages;
  const __nv_bfloat16* xblk = p.qkv + (long long)b * LQ * p.row_elems;
  const __nv_bfloat16* xrow = xblk + (long long)jt * p.row_elems;
  uint2 qr[4];
  if (warp < NW) {
    const __nv_bfloat16* qs = xrow + (8 * hp + 8 * h + gid) * 64 + 4 * tig;
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = ldv_v2(qs + 16 * i);
  }
  const float invf = ROPE ? ldv_f32(p.inv_freq + lane) : 0.f;
  const float kscale = ldv_f32(p.k_scale), vscale = ldv_f32(p.v_scale);
  // new K/V rows of the block tokens (thread = token nj, row nr: K head 0/1, V head 0/1, 16-dim part np)
  const int nj = (LQ == 1) ? 0 : (tid >> 4), nr = 2 * ((tid >> 2) & 1), np = tid & 3;
  const bool nact = (LQ == 1) ? (tid >= NW * 32 && tid < NW * 32 + 8) : (tid < 128 && nj <= jt);
  uint4 nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = nx0;
  long long crow = 0;   // the token's cache row (loaded now: after the gathers it would queue behind them)
  if (nact) asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(crow) : "l"(p.cache_loc + (long long)b * LQ + jt));
  if (nact) {
    const uint4* src = reinterpret_cast<const uint4*>(xblk + (long long)nj * p.row_elems +
                                                      (16 + (nr >> 1) * 2 + hp + (nr & 1)) * 64 + np * 16);
    nx0 = ldv_v4(src);
    nx1 = ldv_v4(src + 1);
  }
  const __nv_bfloat16* gbase = xrow + (16 + 2 * 2) * 64 + (8 * hp) * 64;
  uint32_t gate = 0u;
  uint4 gate4 = make_uint4(0u, 0u, 0u, 0u);
  if (CLU) { if (warp < NW && warp < nrows) gate = ldv_u32(gbase + (c * RPO + warp) * 64 + 2 * lane); }
  else if (tid < 128) gate4 = ldv_v4(gbase + (tid >> 3) * 64 + (tid & 7) * 8);   // all 16 rows (any CTA may finalize)
#if defined(DSL_PTPF_LATE) && !defined(DSL_PTPF_NONE)
  ptpf_issue();
#endif
#if defined(DSL_PIN_CALL)
  pin_schedule();
#elif defined(DSL_PIN_CALL1)
  if (tid == 0) pin_schedule();   // the call's position pins the schedule for every thread; only one thread pays it
#elif defined(DSL_PIN_CTA)
  // explicit pin: ptxas never moves memory operations across a barrier, so the early loads above stay in front of the
  // K/V gathers below (they are issued, not waited for)
  bar_named(14, NTH);
#elif defined(DSL_PIN_WARP)
  bar_named(14 - (warp & 1), 32);   // per-warp barrier (count 32): a scheduling fence without cross-warp waiting
#endif

  // ---- this CTA's key range [kbeg, kend) of the token's window; positions >= s are the block's new rows
  TSV(1, s);
  const int pos = s + jt;
  const int lo = max(0, pos + 1 - p.window);
  const int K = pos + 1 - lo;
  const int kbeg = lo + (c * K) / G, kend = lo + ((c + 1) * K) / G;
  const int nk = kend - kbeg;
  const int kold = max(0, min(kend, s) - kbeg);
  // gathering: warp (h, part) loads keys NH part + TK t + HK h + [0, HK) of every tile t
  int pe[NTT];
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
    const int r = NH * half + TK * t + HK * h + lane;
    pe[t] = (warp < NW && lane < HK && r < kold) ? ldv_s32(pt_b + kbeg + r) : 0;
  }
  // decode with the page entries coming from DRAM (no page-table prefetch): the queries' RoPE + RMS-norm + FP8
  // rounding needs only the early loads and pos, so it runs while the entries are in flight instead of after the
  // gathers' issue (at 2 CTAs/SM the late prep put the slowest CTAs' first tile at q-done + 0.2us - att-6's timeline)
  float rc = 1.f, rsn = 0.f;
  uint32_t qh[8];
  auto qprep = [&]() {
    float x[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[4 * i] = blo(qr[i].x); x[4 * i + 1] = bhi(qr[i].x); x[4 * i + 2] = blo(qr[i].y); x[4 * i + 3] = bhi(qr[i].y);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(DSF, ss, 1);
    ss += __shfl_xor_sync(DSF, ss, 2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rs;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) {   // pair (4 tig + 16 i + 2 j, +1): frequency 2 tig + 8 i + j
        const float cn = __shfl_sync(DSF, rc, 2 * tig + 8 * i + j), sn = __shfl_sync(DSF, rsn, 2 * tig + 8 * i + j);
        if (ROPE) {
          const float ev = x[4 * i + 2 * j], od = x[4 * i + 2 * j + 1];
          x[4 * i + 2 * j] = ev * cn - od * sn;
          x[4 * i + 2 * j + 1] = ev * sn + od * cn;
        }
      }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t q8 = e4x2(x[4 * i], x[4 * i + 1]) | (e4x2(x[4 * i + 2], x[4 * i + 3]) << 16);
      qh[2 * i] = e4lo(q8);       // FP8-rounded query in f16 (exact): dims 16i + 4tig, +1
      qh[2 * i + 1] = e4hi(q8);   //                                   dims 16i + 4tig + 2, +3
    }
  };
#ifdef DSL_EARLYQ   // measured neutral at the full 2048-key window (B=4..30 within +-1%): off
  const bool early_q = (LQ == 1) && !p.ptpf;
#else
  const bool early_q = false;
#endif
  if (early_q) {
    if (ROPE) rope_sincos((float)pos * invf, rsn, rc);
    qprep();
  }
  TSV(2, pe[0]);
#ifdef DSL_PROF
  { int x_ = pe[0]; for (int t_ = 1; t_ < NTT; ++t_) x_ ^= pe[t_]; if ((lane & 31) == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) : "r"(x_) : "memory"); g_dbg[512 * 16 + blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + 13] = t_; } }
#endif
  if (CLU && tid == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(s_bar)), "r"(nrows * NS * 65 * 4) : "memory");
  if (!CLU && tid < 128) *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(s_recv) + tid * 16) = gate4;   // gates [16][64]

  // ---- per tile: K rows (one group), then V rows (one group); lane: rows (lane >> 3) + 4e, 16-byte chunk lane & 3
  const long long rb = (long long)2 * 64;
  const int hb = hp * 64;
  const uint32_t sKs = su32(sK), sVs = su32(sV);
  if (warp < NW) {
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
#ifdef DSL_FASTISSUE
    // (att-4's / att-1's finding) warp-uniform fast path when every row of this warp's slice is a cached key: 32-bit
    // offsets and plain cp.async without the zero-fill operand; the general form below stays for partial slices
    if (p.off32 && NH * half + TK * t + HK * h + HK <= kold) {
      uint32_t go[HK / 8];
#pragma unroll
      for (int e = 0; e < HK / 8; ++e) {
        const int rr = (lane >> 2) + 8 * e;
        go[e] = (uint32_t)__shfl_sync(DSF, pe[t], rr) * (uint32_t)rb + (uint32_t)(hb + 16 * (lane & 3));
        cp16f(sKs + swz(NH * half + TK * t + HK * h + rr, lane & 3), p.k_cache + go[e]);
      }
      commit();
#pragma unroll
      for (int e = 0; e < HK / 8; ++e)
        cp16f(sVs + swz(NH * half + TK * t + HK * h + (lane >> 2) + 8 * e, lane & 3), p.v_cache + go[e]);
      commit();
      continue;
    }
#endif
    long long goff[HK / 8];
#pragma unroll
    for (int e = 0; e < HK / 8; ++e) {
      const int rr = (lane >> 2) + 8 * e;
      const int row = __shfl_sync(DSF, pe[t], rr);
      goff[e] = (long long)row * rb + hb + 16 * (lane & 3);
      const int r = NH * half + TK * t + HK * h + rr;
      cp16(sKs + swz(r, lane & 3), p.k_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
#pragma unroll
    for (int e = 0; e < HK / 8; ++e) {
      const int r = NH * half + TK * t + HK * h + (lane >> 2) + 8 * e;
      cp16(sVs + swz(r, lane & 3), p.v_cache + goff[e], r < kold ? 16u : 0u);
    }
    commit();
  }
  }
  TS(3);
  TW(12);

  // ---- while the rows are in flight: the RoPE table (lane = frequency), the queries, the block's new rows
#ifdef DSL_VTAB
  // verify blocks: one sincos per thread fills the block's whole (position, frequency) table first; the query's (cos, sin)
  // and the new rows' come from it (the new-row CTA no longer runs a second sincos chain after the query's)
  constexpr bool VTAB = (LQ > 1) && (NTH >= 32 * LQ);
  if (VTAB && ROPE) {
    if (NTH == 32 * LQ || tid < 32 * LQ) {   // omit the thread guard when the whole CTA contributes
      float sn, cn;
      rope_sincos((float)(s + (tid >> 5)) * invf, sn, cn);   // position s + tid / 32, frequency tid & 31 = lane
      s_rope[tid] = make_float2(cn, sn);
    }
    __syncthreads();
    const float2 cs = s_rope[jt * 32 + lane];
    rc = cs.x; rsn = cs.y;
  } else if (ROPE && !early_q) {
    rope_sincos((float)pos * invf, rsn, rc);
  }
#else
  constexpr bool VTAB = false;
  if (ROPE && !early_q) rope_sincos((float)pos * invf, rsn, rc);
#endif
  if (!early_q && warp < NW) qprep();
  const bool newrows = kend > s;   // this CTA's range holds new rows (CTA-uniform)
  // decode: the new token sits at the query's position, so its K row takes (cos, sin) from this warp's table by shuffle
  float ncs[8], nsn[8];
  if (LQ == 1 && ROPE && newrows && warp == NW) {
#pragma unroll
    for (int e = 0; e < 8; ++e) { ncs[e] = __shfl_sync(DSF, rc, (lane & 3) * 8 + e); nsn[e] = __shfl_sync(DSF, rsn, (lane & 3) * 8 + e); }
  }
  if (LQ > 1 && ROPE && newrows && !VTAB) {
#pragma unroll
    for (int e = tid; e < 32 * LQ; e += NTH) {
      float sn, cn;
      rope_sincos((float)(s + (e >> 5)) * invf, sn, cn);   // frequency e & 31 = lane
      s_rope[e] = make_float2(cn, sn);
    }
    __syncthreads();
  }
  if (newrows && nact) {   // build them (the CTA holding pos also stores them in the cache)
    float x[16];
    const uint32_t w[8] = {nx0.x, nx0.y, nx0.z, nx0.w, nx1.x, nx1.y, nx1.z, nx1.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) { x[2 * e] = blo(w[e]); x[2 * e + 1] = bhi(w[e]); }
    const bool isv = nr >= 2;
    float ss = 0.f;   // every thread of the half-warp takes part in the shuffles (V rows ignore the result)
#pragma unroll
    for (int e = 0; e < 16; ++e) ss = fmaf(x[e], x[e], ss);
    const uint32_t hmask = 0xffu;
    ss += __shfl_xor_sync(hmask, ss, 1);
    ss += __shfl_xor_sync(hmask, ss, 2);
    const float scl = isv ? 1.f / vscale : rsqrtf(ss * (1.f / 64.f) + p.eps) / kscale;
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= scl;
    if (ROPE && !isv) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float2 cs = (LQ == 1) ? make_float2(ncs[e], nsn[e]) : s_rope[nj * 32 + np * 8 + e];
        const float ev = x[2 * e], od = x[2 * e + 1];
        x[2 * e] = ev * cs.x - od * cs.y;
        x[2 * e + 1] = ev * cs.y + od * cs.x;
      }
    }
    uint4 q8;
    q8.x = e4x2(x[0], x[1]) | (e4x2(x[2], x[3]) << 16);
    q8.y = e4x2(x[4], x[5]) | (e4x2(x[6], x[7]) << 16);
    q8.z = e4x2(x[8], x[9]) | (e4x2(x[10], x[11]) << 16);
    q8.w = e4x2(x[12], x[13]) | (e4x2(x[14], x[15]) << 16);
    const int off = (nr & 1) * 64 + np * 16;
    *reinterpret_cast<uint4*>(s_new + nj * 256 + (isv ? 128 : 0) + off) = q8;
    if (nj == jt && kbeg <= pos && pos < kend) {
      *reinterpret_cast<uint4*>((isv ? p.v_cache : p.k_cache) + crow * rb + hb + off) = q8;
    }
  }
  TS(4);
  __syncthreads();   // s_new, gates
  if (warp >= NW) return;
  TS(5);

  // new rows of tile t inside this warp's gather range: relative keys [max(kold, g0), min(nk, g0 + HK))
  auto patch = [&](uint8_t* tile, int which, int t) {
    const int g0 = NH * half + TK * t + HK * h;
    const int pr0 = max(kold, g0), pr1 = min(nk, g0 + HK);
    for (int q = lane; q < (pr1 - pr0) * 4; q += 32) {
      const int r = pr0 + (q >> 2), ch = q & 3;
      *reinterpret_cast<uint4*>(tile + swz(r, ch)) = *reinterpret_cast<const uint4*>(s_new + (kbeg + r - s) * 256 + which * 128 + 16 * ch);
    }
  };

  // ---- tiles: QK (f16, K converted per chunk), online softmax (row gid), PV (f16 P, V^T via ldmatrix.trans)
  const float scl2 = p.sc_log2 * kscale;
  float m = NEG_INF, lsum = 0.f;
#ifdef DSL_QKT
  float mA = NEG_INF, mB = NEG_INF, lA = 0.f, lB = 0.f;   // heads 2 tig, 2 tig + 1 (S^T layout: keys on rows)
#endif
  float o[4][4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
#pragma unroll
  for (int t = 0; t < NTT; ++t) {
    const int kb = NH * half + TK * t;   // first key of the tile (relative)
    if (t == 0) waitg<2 * NTT - 1>(); else if (t == 1) waitg<(2 * NTT - 3 > 0 ? 2 * NTT - 3 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 5 > 0 ? 2 * NTT - 5 : 0)>(); else if (t == 3) waitg<(2 * NTT - 7 > 0 ? 2 * NTT - 7 : 0)>();
    else waitg<0>();
    if (t == 0) TS(6);
    if (t == 0) TW(0);
    patch(sK, 0, t);
    bar_named(1 + half, 32);
    if (t == 0) TW(1);
#ifdef DSL_QKT
    // S^T = K Q^T: A = 16 keys x 16 dims (all MMA rows used), B = Q^T (the query fragments as they are) -> half the
    // HMMAs of S = Q K^T with its 8 zero rows. sT[m2]: (key 16 m2 + gid | + 8, heads 2 tig / 2 tig + 1)
    constexpr int NM = TK / 16;
    float sT[NM][4];
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      sT[m2][0] = sT[m2][1] = sT[m2][2] = sT[m2][3] = 0.f;
      uint32_t ka[4], kc[4];
      ldsm4(sKs + swz(kb + 16 * m2 + (lane & 7), 4 * h + (lane >> 3)), ka[0], ka[1], ka[2], ka[3]);
      ldsm4(sKs + swz(kb + 16 * m2 + 8 + (lane & 7), 4 * h + (lane >> 3)), kc[0], kc[1], kc[2], kc[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        hmma(sT[m2], e4lo(ka[i]), e4lo(kc[i]), e4hi(ka[i]), e4hi(kc[i]), qh[2 * i], qh[2 * i + 1]);
    }
#else
    float sc_[NTN][4];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) {
      sc_[nt][0] = sc_[nt][1] = sc_[nt][2] = sc_[nt][3] = 0.f;
      uint32_t kr[4];
      ldsm4(sKs + swz(kb + 8 * nt + (lane & 7), 4 * h + (lane >> 3)), kr[0], kr[1], kr[2], kr[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i)   // chunk i = dims 16i..: k order permuted the same way as the query fragments
        hmma(sc_[nt], qh[2 * i], 0u, qh[2 * i + 1], 0u, e4lo(kr[i]), e4hi(kr[i]));
    }
#endif
    uint32_t vf[TK / 16][4][4];   // [k16 step][mt]: the A fragments of V^T (f16), early-V path only
    if constexpr (VE) {
    static_assert(TK % 16 == 0, "k16 steps");
    if (t == 0) waitg<2 * NTT - 2>(); else if (t == 1) waitg<(2 * NTT - 4 > 0 ? 2 * NTT - 4 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 6 > 0 ? 2 * NTT - 6 : 0)>(); else waitg<0>();
    patch(sV, 1, t);
    bar_named(1 + half, 32);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      if (TK >= 32) {
#pragma unroll
        for (int kk = 0; kk < TK / 32; ++kk) {
          uint32_t r[4];
          ldsm4t(sVs + swz(kb + 32 * kk + 8 * (lane >> 3) + (lane & 7), 4 * h + mt), r[0], r[1], r[2], r[3]);
#pragma unroll
          for (int st = 0; st < 2; ++st) {
            const uint32_t x0 = prm(r[2 * st], 0u, 0x3120), x1 = prm(r[2 * st + 1], 0u, 0x3120);
            uint32_t* f = vf[(2 * kk + st) % (TK / 16)][mt];
            f[0] = e4lo(x0); f[1] = e4hi(x0); f[2] = e4lo(x1); f[3] = e4hi(x1);
          }
        }
      } else {   // one k16 step: ldmatrix.x2.trans of keys kb .. kb + 15
        uint32_t r[2];
        ldsm2t(sVs + swz(kb + (lane & 15), 4 * h + mt), r[0], r[1]);
        const uint32_t x0 = prm(r[0], 0u, 0x3120), x1 = prm(r[1], 0u, 0x3120);
        vf[0][mt][0] = e4lo(x0); vf[0][mt][1] = e4hi(x0); vf[0][mt][2] = e4lo(x1); vf[0][mt][3] = e4hi(x1);
      }
    }
    }   // VE
#ifdef DSL_QKT
    if (kb + TK > nk) {
#pragma unroll
      for (int m2 = 0; m2 < NM; ++m2) {
        const int kr = kb + 16 * m2 + gid;
        if (kr >= nk) sT[m2][0] = sT[m2][1] = NEG_INF;
        if (kr + 8 >= nk) sT[m2][2] = sT[m2][3] = NEG_INF;
      }
    }
    float xA = NEG_INF, xB = NEG_INF;
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) { xA = fmaxf(xA, fmaxf(sT[m2][0], sT[m2][2])); xB = fmaxf(xB, fmaxf(sT[m2][1], sT[m2][3])); }
#pragma unroll
    for (int o2 = 4; o2 <= 16; o2 <<= 1) { xA = fmaxf(xA, __shfl_xor_sync(DSF, xA, o2)); xB = fmaxf(xB, __shfl_xor_sync(DSF, xB, o2)); }
    const float nA = fmaxf(mA, xA * scl2), nB = fmaxf(mB, xB * scl2);   // running maxima of heads 2 tig, 2 tig + 1
    const float bA = (nA == NEG_INF) ? 0.f : nA - LOG2_448, bB = (nB == NEG_INF) ? 0.f : nB - LOG2_448;
    if (t > 0) {   // rescale: the O^T columns of this thread are exactly heads 2 tig, 2 tig + 1 (no shuffles)
      const float aA = (nA == NEG_INF) ? 1.f : ex2(mA - nA), aB = (nB == NEG_INF) ? 1.f : ex2(mB - nB);
      lA *= aA; lB *= aB;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][0] *= aA; o[mt][1] *= aB; o[mt][2] *= aA; o[mt][3] *= aB; }
    }
    mA = nA; mB = nB;
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      sT[m2][0] = ex2(fmaf(sT[m2][0], scl2, -bA)); sT[m2][1] = ex2(fmaf(sT[m2][1], scl2, -bB));
      sT[m2][2] = ex2(fmaf(sT[m2][2], scl2, -bA)); sT[m2][3] = ex2(fmaf(sT[m2][3], scl2, -bB));
    }
    uint32_t pb[NTN];   // P (f16) of keys 8 j..: (head gid; keys 2 tig, 2 tig + 1) = the B fragments of PV, via movmatrix
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) {
      const uint32_t x0 = h2f(sT[m2][0], sT[m2][1]), x1 = h2f(sT[m2][2], sT[m2][3]);   // (key, heads 2 tig..) rows
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[2 * m2]) : "r"(x0));
      asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[2 * m2 + 1]) : "r"(x1));
    }
#else
    if (kb + TK > nk) {
#pragma unroll
      for (int nt = 0; nt < NTN; ++nt) {
        const int kr = kb + 8 * nt + 2 * tig;
        if (kr >= nk) sc_[nt][0] = NEG_INF;
        if (kr + 1 >= nk) sc_[nt][1] = NEG_INF;
      }
    }
    float mt_[NTN];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) mt_[nt] = fmaxf(sc_[nt][0], sc_[nt][1]);
#pragma unroll
    for (int w2 = NTN / 2; w2 >= 1; w2 >>= 1)
#pragma unroll
      for (int nt = 0; nt < w2; ++nt) mt_[nt] = fmaxf(mt_[nt], mt_[nt + w2]);
    float mx = mt_[0];
    mx = fmaxf(mx, __shfl_xor_sync(DSF, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(DSF, mx, 2));
    const float mn = fmaxf(m, mx * scl2);              // running max of row gid (log2), -inf without keys
    const float bo = (mn == NEG_INF) ? 0.f : mn - LOG2_448;
    if (t > 0) {   // rescale: alpha of rows 2tig, 2tig+1 (the O^T columns of this thread)
      const float al = (mn == NEG_INF) ? 1.f : ex2(m - mn);
      lsum *= al;
      const float a0 = __shfl_sync(DSF, al, 8 * tig), a1 = __shfl_sync(DSF, al, 8 * tig + 4);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][0] *= a0; o[mt][1] *= a1; o[mt][2] *= a0; o[mt][3] *= a1; }
    }
    m = mn;
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) {
      sc_[nt][0] = ex2(fmaf(sc_[nt][0], scl2, -bo));
      sc_[nt][1] = ex2(fmaf(sc_[nt][1], scl2, -bo));
    }
    uint32_t pb[NTN];   // P (f16) of n-tile nt: keys 2 tig, 2 tig + 1 of row gid
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) pb[nt] = h2f(sc_[nt][0], sc_[nt][1]);
#endif
    if (t == 0) TSV(8, pb[0]);
    if (t == 0) TW(2);
    if constexpr (VE) {
    if (t == 0) TS(9);
    if (t == 0) TW(3);
#pragma unroll
    for (int st = 0; st < TK / 16; ++st)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        hmma(o[mt], vf[st][mt][0], vf[st][mt][1], vf[st][mt][2], vf[st][mt][3], pb[2 * st], pb[2 * st + 1]);
    } else {
    static_assert(TK >= 32, "the late-V path needs 32-key tiles");
    if (t == 0) waitg<2 * NTT - 2>(); else if (t == 1) waitg<(2 * NTT - 4 > 0 ? 2 * NTT - 4 : 0)>();
    else if (t == 2) waitg<(2 * NTT - 6 > 0 ? 2 * NTT - 6 : 0)>(); else waitg<0>();
    patch(sV, 1, t);
    bar_named(1 + half, 32);
    if (t == 0) TS(9);
    if (t == 0) TW(3);
    // ldmatrix.trans of the FP8 rows as b16: r_j = bytes [k(2tig) d(2gid), k(2tig) d(2gid+1), k(2tig+1) d(2gid),
    // k(2tig+1) d(2gid+1)] of keys 8j..; prmt 0x3120 -> [d(2gid): k, k+1 | d(2gid+1): k, k+1]; A rows m = gid / gid + 8
    // are dims 2gid / 2gid + 1
#pragma unroll
    for (int kk = 0; kk < TK / 32; ++kk)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        uint32_t r[4];
        ldsm4t(sVs + swz(kb + 32 * kk + 8 * (lane >> 3) + (lane & 7), 4 * h + mt), r[0], r[1], r[2], r[3]);
#pragma unroll
        for (int st = 0; st < 2; ++st) {   // k16 step: keys 16 st .. of the 32
          const uint32_t x0 = prm(r[2 * st], 0u, 0x3120), x1 = prm(r[2 * st + 1], 0u, 0x3120);
          hmma(o[mt], e4lo(x0), e4hi(x0), e4lo(x1), e4hi(x1), pb[4 * kk + 2 * st], pb[4 * kk + 2 * st + 1]);
        }
      }
    }   // !VE
#ifdef DSL_QKT
#pragma unroll
    for (int m2 = 0; m2 < NM; ++m2) { lA += sT[m2][0] + sT[m2][2]; lB += sT[m2][1] + sT[m2][3]; }
#else
    float lt_[NTN];
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt) lt_[nt] = sc_[nt][0] + sc_[nt][1];
#pragma unroll
    for (int w2 = NTN / 2; w2 >= 1; w2 >>= 1)
#pragma unroll
      for (int nt = 0; nt < w2; ++nt) lt_[nt] += lt_[nt + w2];
    lsum += lt_[0];
#endif
  }
#ifdef DSL_QKT
#pragma unroll
  for (int o2 = 4; o2 <= 16; o2 <<= 1) { lA += __shfl_xor_sync(DSF, lA, o2); lB += __shfl_xor_sync(DSF, lB, o2); }
  (void)m; (void)lsum;
#else
  float ls = lsum;
  ls += __shfl_xor_sync(DSF, ls, 1);
  ls += __shfl_xor_sync(DSF, ls, 2);
#endif

  // ---- partial of this warp: o[mt][cc] = (head 2 tig + (cc & 1), dim 16 mt + 2 gid + (cc >> 1)), scaled to the
  // fixed reference 2^(m - log2 448) so partials just add up
  TSV(10, __float_as_uint(o[3][3]));
  TW(4);
#ifdef DSL_QKT
  const float m0 = mA, m1 = mB, l0 = lA, l1 = lB;   // heads 2 tig, 2 tig + 1: already this thread's
#else
  const float m0 = __shfl_sync(DSF, m, 8 * tig), m1 = __shfl_sync(DSF, m, 8 * tig + 4);
  const float l0 = __shfl_sync(DSF, ls, 8 * tig), l1 = __shfl_sync(DSF, ls, 8 * tig + 4);
#endif
  const float f0 = (m0 == NEG_INF) ? 0.f : ex2(fminf(fmaxf(m0 - LOG2_448, -100.f), 100.f));
  const float f1 = (m1 == NEG_INF) ? 0.f : ex2(fminf(fmaxf(m1 - LOG2_448, -100.f), 100.f));
  if (CLU) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    TS(11);
    TW(5);
#ifdef DSL_PM
    // the key parts of head h add up inside the CTA (fixed reference), part 0 pushes one record per row: values in the
    // order [gid][mt][2] (dim 16 mt + 2 gid + e at (gid * 4 + mt) * 2 + e), two 16-byte pushes per row and lane
    float pv[2][4][2], pl[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float f = j ? f1 : f0;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { pv[j][mt][0] = o[mt][j] * f; pv[j][mt][1] = o[mt][2 + j] * f; }
      pl[j] = (j ? l1 : l0) * f;
    }
    // part q of head hh: s_part, or (PAL) part q's K tile (head 0) / V tile (head 1) once both warps of the part are done
    auto part_slot = [&](int hh, int q) -> float* {
      if constexpr (PAL) return reinterpret_cast<float*>((hh ? sV : sK) + q * NH * 128) + lane * 20;
      else return s_part + ((hh * (PARTS - 1) + q - 1) * 32 + lane) * 20;
    };
    static_assert(!PAL || NH * 128 >= 32 * 20 * 4, "part partial fits its tile");
    if (half > 0) {
      if constexpr (PAL) bar_named(1 + half, 32);
      float* hs = part_slot(h, half);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        *reinterpret_cast<float4*>(hs + j * 8) = make_float4(pv[j][0][0], pv[j][0][1], pv[j][1][0], pv[j][1][1]);
        *reinterpret_cast<float4*>(hs + j * 8 + 4) = make_float4(pv[j][2][0], pv[j][2][1], pv[j][3][0], pv[j][3][1]);
      }
      hs[16] = pl[0]; hs[17] = pl[1];
    }
    bar_named(1 + PARTS + h, 32 * PARTS);
    TW(6);
    if (half > 0 && warp >= nrows) return;   // part warps that own no output row are done
    if (half == 0) {
#pragma unroll
    for (int q = 1; q < PARTS; ++q) {
      const float* hs = part_slot(h, q);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float4 u0 = *reinterpret_cast<const float4*>(hs + j * 8), u1 = *reinterpret_cast<const float4*>(hs + j * 8 + 4);
        pv[j][0][0] += u0.x; pv[j][0][1] += u0.y; pv[j][1][0] += u0.z; pv[j][1][1] += u0.w;
        pv[j][2][0] += u1.x; pv[j][2][1] += u1.y; pv[j][3][0] += u1.z; pv[j][3][1] += u1.w;
      }
      pl[0] += hs[16]; pl[1] += hs[17];
    }
    TW(8);
    const int sw = c;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row16 = 8 * h + 2 * tig + j;
      const int owner = row16 / RPO, rl = row16 - owner * RPO;
      const uint32_t rbar = mapa(su32(s_bar), owner);
      const uint32_t rrec = mapa(su32(s_recv + (rl * NS + sw) * REC), owner) + gid * 32;
      if (j == 0) TW(9);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec), "f"(pv[j][0][0]), "f"(pv[j][0][1]), "f"(pv[j][1][0]), "f"(pv[j][1][1]), "r"(rbar) : "memory");
      if (j == 0) TW(10);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rrec + 16), "f"(pv[j][2][0]), "f"(pv[j][2][1]), "f"(pv[j][3][0]), "f"(pv[j][3][1]), "r"(rbar) : "memory");
      if (gid == 0) push1(mapa(su32(s_recvL + rl * NS + sw), owner), pl[j], rbar);
    }
    }   // half == 0
#else
    const int sw = PARTS * c + half;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row16 = 8 * h + 2 * tig + j;
      const int owner = row16 / RPO, rl = row16 - owner * RPO;
      const float f = j ? f1 : f0;
      const uint32_t rbar = mapa(su32(s_bar), owner);
      const uint32_t rrec = mapa(su32(s_recv + (rl * NS + sw) * REC), owner);
#ifdef DSL_STB
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) st2c(rrec + (16 * mt + 2 * gid) * 4, o[mt][j] * f, o[mt][2 + j] * f);
      if (gid == 0) st1c(mapa(su32(s_recvL + rl * NS + sw), owner), (j ? l1 : l0) * f);
      (void)rbar;
#else
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) push2(rrec + (16 * mt + 2 * gid) * 4, o[mt][j] * f, o[mt][2 + j] * f, rbar);
      if (gid == 0) push1(mapa(su32(s_recvL + rl * NS + sw), owner), (j ? l1 : l0) * f, rbar);
#endif
    }
#endif
    TS(12);
    TW(7);
#ifdef DSL_STB
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp >= RPO) return;
#else
    // ---- owner: rows c * RPO + warp
    if (warp >= nrows) return;
#ifdef DSL_FIN2
    const float sg0 = __fdividef(1.f, 1.f + __expf(-blo(gate))), sg1 = __fdividef(1.f, 1.f + __expf(-bhi(gate)));
#endif

#ifdef DSL_PIN_FIN
    if (lane == 0) pin_schedule();   // keeps the FIN2 sigmoids above (ptxas sinks them below the wait loop otherwise)
#endif
    asm volatile("{\n .reg .pred q;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W_%=;\n}"
                 :: "r"(su32(s_bar)) : "memory");
#endif
    TS(13);
#ifdef DSL_PM
    const float* rp = s_recv + warp * NS * REC + ((lane & 7) * 4 + (lane >> 3)) * 2;
#else
    const float* rp = s_recv + warp * NS * REC + 2 * lane;
#endif
    float axs[4] = {0.f, 0.f, 0.f, 0.f}, ays[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int u = 0; u < NS; ++u) {
      const float2 t2 = *reinterpret_cast<const float2*>(rp + u * REC);
      axs[u & 3] += t2.x; ays[u & 3] += t2.y;
    }
    float ax = (axs[0] + axs[1]) + (axs[2] + axs[3]), ay = (ays[0] + ays[1]) + (ays[2] + ays[3]);
#if defined(DSL_FIN2)
    float L;
    {   // every lane sums all the records' L (broadcast reads, no shuffles)
      float ls4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int u = 0; u < NS; ++u) ls4[u & 3] += s_recvL[warp * NS + u];
      L = (ls4[0] + ls4[1]) + (ls4[2] + ls4[3]);
    }
#else
    float L = (lane < NS) ? s_recvL[warp * NS + lane] : 0.f;
    if (NS > 32) L += s_recvL[warp * NS + 32 + lane];
#pragma unroll
    for (int o2 = 16; o2 >= 1; o2 >>= 1) L += __shfl_xor_sync(DSF, L, o2);
#endif
#ifdef DSL_FIN2
    const float inv = (L > 0.f) ? __fdividef(vscale, L) : 0.f;
#else
    const float inv = (L > 0.f) ? vscale / L : 0.f;
#endif
    ax *= inv; ay *= inv;   // normalize first: the fixed-reference sums can be ~2^60, their squares would overflow
    float ss = ax * ax + ay * ay;
#pragma unroll
    for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(DSF, ss, o2);
    const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
#if defined(DSL_FIN2)
    const float y0 = ax * rstd * sg0, y1 = ay * rstd * sg1;
#else
    const float y0 = __fdividef(ax * rstd, 1.f + __expf(-blo(gate)));
    const float y1 = __fdividef(ay * rstd, 1.f + __expf(-bhi(gate)));
#endif
    __nv_bfloat162 o2v = __floats2bfloat162_rn(y0, y1);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * 16 + 8 * hp + c * RPO + warp) * 64 + 2 * lane) = o2v;
    TS(14);
  } else {
    // ---- global merge: the key parts of each head add up in smem, part 0 adds the CTA's scaled partial into the
    // request's accumulator (fixed reference: plain sums) and CTA 0 of the request (a spinning finalizer; the grid is
    // within the SM count, so every CTA is resident) waits for the counter, finalizes and clears the accumulator
    float* acc = p.acc + (long long)v * 16 * 64;
    float* accL = p.acc + (long long)p.nvq * 16 * 64 + v * 16;
    float pv[2][4][2], pl[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float f = j ? f1 : f0;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { pv[j][mt][0] = o[mt][j] * f; pv[j][mt][1] = o[mt][2 + j] * f; }
      pl[j] = (j ? l1 : l0) * f;
    }
    if (PARTS > 1) {
      if (half > 0) {
        float* hs = s_part + ((h * (PARTS - 1) + half - 1) * 32 + lane) * 20;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          *reinterpret_cast<float4*>(hs + j * 8) = make_float4(pv[j][0][0], pv[j][0][1], pv[j][1][0], pv[j][1][1]);
          *reinterpret_cast<float4*>(hs + j * 8 + 4) = make_float4(pv[j][2][0], pv[j][2][1], pv[j][3][0], pv[j][3][1]);
        }
        hs[16] = pl[0]; hs[17] = pl[1];
      }
      bar_named(1 + PARTS + h, 32 * PARTS);
      if (half == 0) {
#pragma unroll
        for (int q = 1; q < PARTS; ++q) {
          const float* hs = s_part + ((h * (PARTS - 1) + q - 1) * 32 + lane) * 20;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float4 u0 = *reinterpret_cast<const float4*>(hs + j * 8), u1 = *reinterpret_cast<const float4*>(hs + j * 8 + 4);
            pv[j][0][0] += u0.x; pv[j][0][1] += u0.y; pv[j][1][0] += u0.z; pv[j][1][1] += u0.w;
            pv[j][2][0] += u1.x; pv[j][2][1] += u1.y; pv[j][3][0] += u1.z; pv[j][3][1] += u1.w;
          }
          pl[0] += hs[16]; pl[1] += hs[17];
        }
      }
    }
    if (half == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int row16 = 8 * h + 2 * tig + j;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(acc + row16 * 64 + 16 * mt + 2 * gid),
                       "f"(pv[j][mt][0]), "f"(pv[j][mt][1]) : "memory");
        if (gid == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(accL + row16), "f"(pl[j]) : "memory");
      }
    }
    TS(11);
    __syncthreads();
    if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.counters + v) : "memory");
    TS(12);
    if (c != 0) return;
    if (tid == 0) {
      int cnt;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(cnt) : "l"(p.counters + v) : "memory");
      } while (cnt < G);
      __stcg(p.counters + v, 0);   // every arrival is in: reset for the next call
    }
    __syncthreads();
    TS(13);
    const __nv_bfloat16* sg = reinterpret_cast<const __nv_bfloat16*>(s_recv);
    for (int row16 = warp; row16 < 16; row16 += NW) {   // one row per warp, all loads of the row at once
      const float2 a2 = __ldcg(reinterpret_cast<const float2*>(acc + row16 * 64 + 2 * lane));
      const float L = __ldcg(accL + row16);
      __stcg(reinterpret_cast<float2*>(acc + row16 * 64 + 2 * lane), make_float2(0.f, 0.f));
      if (lane == 0) __stcg(accL + row16, 0.f);
      const float inv = (L > 0.f) ? vscale / L : 0.f;
      const float ax = a2.x * inv, ay = a2.y * inv;
      float ss = ax * ax + ay * ay;
#pragma unroll
      for (int o2 = 16; o2 >= 1; o2 >>= 1) ss += __shfl_xor_sync(DSF, ss, o2);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
      const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(sg + row16 * 64 + 2 * lane);
      const float y0 = __fdividef(ax * rstd, 1.f + __expf(-__low2float(g2)));
      const float y1 = __fdividef(ay * rstd, 1.f + __expf(-__high2float(g2)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (((long long)b * LQ + jt) * 16 + 8 * hp + row16) * 64 + 2 * lane) =
          __floats2bfloat162_rn(y0, y1);
    }
    TS(14);
  }
}



} // namespace dsl

using KPtr=void(*)(dsl::Params);
static KPtr kern(){return dsl::kern<1,HEAD_G,true,true,HEAD_NW>;}
static cudaLaunchConfig_t config(int grid) {
  cudaLaunchConfig_t cfg={}; cfg.gridDim=dim3(grid);cfg.blockDim=dim3((HEAD_NW+1)*32);
  cfg.dynamicSmemBytes=116*1024;cfg.stream=at::cuda::getCurrentCUDAStream();return cfg;
}
std::vector<int64_t> resources() {
  auto k=kern();cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,116*1024);
  cudaFuncSetAttribute(k,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
  cudaFuncAttributes a;cudaFuncGetAttributes(&a,k);
  auto cfg=config(HEAD_G*64);cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x=HEAD_G;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
  cfg.attrs=at;cfg.numAttrs=1;int n=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n,k,&cfg));
  return {a.numRegs,(int64_t)a.sharedSizeBytes,(int64_t)a.localSizeBytes,n};
}
void run(torch::Tensor qkv,torch::Tensor loc,torch::Tensor seq,torch::Tensor pt,
         torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,torch::Tensor inv,torch::Tensor out,
         int64_t hq,int64_t hkv,int64_t window,double scl) {
  TORCH_CHECK(seq.size(0)==1,"head14 specialization requires B1");
  dsl::Params p={};p.max_pages=pt.size(1);p.row_elems=qkv.stride(0);p.NP=HEAD_SOLO?hkv:hkv/2;
  p.hq=hq;p.hkv=hkv;p.window=window;p.ptpf=pt.numel()*4<=(1ll<<20);
  p.off32=kc.numel()<(1ll<<32)&&vc.numel()<(1ll<<32);
  const long long rowb=pt.size(1)*4+16;const int nch=p.NP*HEAD_G;
  p.ptper=((rowb+nch-1)/nch+15)&~15ll;p.sc_log2=scl;p.eps=1e-5;
  p.seq_lens=seq.data_ptr<int>();p.page_table=pt.data_ptr<int>();p.qkv=(const __nv_bfloat16*)qkv.data_ptr();
  p.inv_freq=inv.data_ptr<float>();p.k_scale=ks.data_ptr<float>();p.v_scale=vs.data_ptr<float>();
  p.cache_loc=loc.data_ptr<int64_t>();p.k_cache=(uint8_t*)kc.data_ptr();p.v_cache=(uint8_t*)vc.data_ptr();
  p.out=(__nv_bfloat16*)out.data_ptr();p.nvq=seq.size(0)*p.NP;p.kv_mb2=(kc.numel()+(1ll<<21)-1)>>21;
  auto r=resources();TORCH_CHECK(p.nvq<=r[3],"all clusters must fit");
  auto cfg=config(p.nvq*HEAD_G);cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x=HEAD_G;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;cfg.attrs=at;cfg.numAttrs=1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,kern(),p));C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace head14

void launch_head14(torch::Tensor qkv,torch::Tensor loc,torch::Tensor seq,torch::Tensor pt,
         torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,torch::Tensor inv,torch::Tensor out,
         int64_t hq,int64_t hkv,int64_t window,double scl) {
  head14::run(qkv,loc,seq,pt,kc,vc,ks,vs,inv,out,hq,hkv,window,scl);
}
int64_t head14_maxcl(){return head14::resources()[3];}

"""

_CPP_DECL = r"""
void launch_ll20(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                torch::Tensor counters, int64_t hq, int64_t hkv, int64_t window, int64_t G,
                int64_t F, int64_t chunk, double sc_log2, int64_t rope, int64_t cluster, int64_t d2, int64_t lq,
                int64_t h16);
std::vector<int64_t> ll20_resources();
void launch_head14(torch::Tensor qkv,torch::Tensor loc,torch::Tensor seq,torch::Tensor pt,
         torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,torch::Tensor inv,torch::Tensor out,
         int64_t hq,int64_t hkv,int64_t window,double scl);
int64_t head14_maxcl();
void launch_twin17(torch::Tensor qkv,torch::Tensor loc,torch::Tensor seq,torch::Tensor pt,
         torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,torch::Tensor inv,torch::Tensor out,
         int64_t hq,int64_t hkv,int64_t window,double scl);
int64_t twin17_maxcl();
int64_t twin17_maxcl2();
void launch_head10(torch::Tensor qkv,torch::Tensor loc,torch::Tensor seq,torch::Tensor pt,
         torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,torch::Tensor inv,torch::Tensor out,
         int64_t hq,int64_t hkv,int64_t window,double scl);
int64_t head10_maxcl();
torch::Tensor dsl_dbg();
int64_t dsl_maxcl(int64_t lq, int64_t G, int64_t rope, int64_t one_per_sm, int64_t pair);
void launch_dsl(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor acc, torch::Tensor counters, int64_t hq,
                int64_t hkv, int64_t window, int64_t lq, int64_t G, int64_t clu, double sc_log2, int64_t rope,
                int64_t one_per_sm);
int64_t launch_dfv9(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_lse, torch::Tensor counters, torch::Tensor prof, int64_t hq, int64_t hkv, int64_t G, int64_t chunk, double sc_log2, int64_t dry);
void run_v6(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, torch::Tensor wsr, torch::Tensor ctr64, int64_t B, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t S, double sm_scale_log2, double eps);
void run_vf(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
            torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_lse, torch::Tensor counters,
            int64_t B, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t S, int64_t C, int64_t NCL,
            int64_t use_rope, double sm_scale_log2, double eps);
void launch_dfa(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                torch::Tensor counters, int64_t hq, int64_t hkv, int64_t window, int64_t G,
                int64_t F, int64_t chunk, double sc_log2, int64_t rope, int64_t cluster, int64_t d2, int64_t lq,
                int64_t h16);
int64_t vl_maxcl(int64_t C);
void run_vl(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
            torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_lse, torch::Tensor counters,
            int64_t B, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t S, int64_t C, int64_t NCL,
            int64_t use_rope, double sm_scale_log2, double eps);
void launch_att2_dec(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
            torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
            torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
            torch::Tensor counters, int64_t L, int64_t window, int64_t hq, int64_t hkv, int64_t page_size, int64_t G,
            int64_t rs, double sm_scale, int64_t rope, int64_t dbg);

void launch(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
            torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
            torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_lse, torch::Tensor counters,
            torch::Tensor prof, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page, int64_t window,
            int64_t rope, int64_t NC, int64_t CL, double qk_log2, double eps, int64_t ws);

void launch_d1fast(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor part_o, torch::Tensor part_ml,
                torch::Tensor counters, int64_t hq, int64_t hkv, int64_t window, int64_t G,
                int64_t F, int64_t chunk, double sc_log2, int64_t rope, int64_t cluster, int64_t d2, int64_t lq,
                int64_t h16);
"""

_PROF = False
_mod = None
_ws = {}
_freq = {}
_prof_buf = None


def _module():
    global _mod
    if _mod is None:
        flags = ["-O3", "-lineinfo"]
        arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"   # wgmma needs sm_90a
        try:
            _mod = _build(flags)
        finally:
            if arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    return _mod


def _build(flags):
    if True:
        return load_inline(name="att2_k84", cpp_sources=_CPP_DECL,
                           cuda_sources=_CUDA_SRC, functions=["launch", "launch_att2_dec", "run_vl", "launch_dfa", "launch_d1fast", "vl_maxcl", "run_vf", "run_v6", "launch_dfv9", "launch_dsl", "dsl_dbg", "dsl_maxcl", "launch_head10", "head10_maxcl", "launch_twin17", "twin17_maxcl", "twin17_maxcl2", "launch_head14", "head14_maxcl", "launch_ll20", "ll20_resources"], extra_cuda_cflags=flags, verbose=False)


def _inv_freq(theta, device):
    key = (theta, device)
    if key not in _freq:
        if theta:
            _freq[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))).contiguous()
        else:
            _freq[key] = torch.zeros(32, dtype=torch.float, device=device)
    return _freq[key]


PLAN = {}


def _plan(B, L, NP, window, page):
    """(clusters, cluster size) for a shape; clusters are clamped to what fits at once."""
    key = (B, L, NP, bool(window), page)
    if key in PLAN:
        return PLAN[key]
    if page != 1:
        return 64, 1
    nvr = B * NP
    if window:
        # one cluster per request: no cross-cluster merge (the clusters must all fit at once)
        if nvr <= 1:
            return 1, 16
        if nvr <= 16:
            return nvr, 8
        return min(nvr, 64), 4
    if nvr <= 1:
        return 15, 16
    return 30, 8


def _plan_ws(B, NP, window):
    """(clusters, cluster size) for the warp-specialized verify kernel (1 CTA per SM)."""
    nvr = B * NP
    if window:
        if nvr <= 1:
            return 1, 8
        if nvr <= 16:
            return nvr, 4
        return min(nvr, 66), 2
    if nvr <= 12:
        return 15, 8    # few requests: big clusters, so each request is merged from few cluster partials
    return 66, 2        # all 132 SMs; the clusters that span two requests get fewer tiles (phantom units)


_ws3 = {}


def _decode_full_att2(data, cfg, B, hq, hkv, page, device):
    """Full-layer decode steps (B > 1): att-2's kernel (per-warp cp.async rings, block-diagonal Q over both KV heads,
    token-balanced over all SMs); less compute per key than the cluster kernel, which matters once memory is faster."""
    units = B * (hkv // 2)
    key = (device, B, hkv)
    if key not in _ws3:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        grid = sms
        slots = grid + units
        _ws3[key] = (grid, torch.empty(slots * 16 * 64, dtype=torch.float32, device=device),
                     torch.empty(slots * 16 * 2, dtype=torch.float32, device=device),
                     torch.zeros(2 * units, dtype=torch.int32, device=device))
    grid, part_o, part_ml, counters = _ws3[key]
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=device)
    _module().launch_att2_dec(data["qkv"], data["cache_loc"], data["seq_lens"], data["page_table"], data["k_cache"],
                              data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], device), out,
                              part_o, part_ml, counters, 1, 0, hq, hkv, page, grid, 4,
                              cfg["sm_scale"] * cfg["qk_scale_factor"], 1 if cfg["rope_theta"] else 0, 0)
    return out



_vlws = {}


_vl_ncl = {}


def _vl_maxcl(c):
    """Clusters of c CTAs of the vl kernel that are co-resident on this GPU (GPC sizes differ between chips)."""
    if c not in _vl_ncl:
        _vl_ncl[c] = int(_module().vl_maxcl(c))
    return _vl_ncl[c]


def _vl_plan(nvr, window):
    """(chunks per (request, KV pair), cluster size, clusters per pair) for att-1's verify kernel. At 1 CTA/SM the GPC
    sizes allow 66/39/30/22/17/15/7 co-resident clusters of 2/3/4/5/6/8/16 CTAs on an H100 (queried at run time)."""
    if not window:                            # small-batch full layers: ~120 CTAs, clusters merged through global memory
        if nvr <= 1:
            return 120, 8, 15
        if nvr <= 4:
            return 4 * (30 // nvr), 4, 30 // nvr
        return 2 * (66 // nvr), 2, 66 // nvr
    for c in (16, 8, 6, 5, 4, 3, 2):   # one cluster per (request, pair): the largest size whose clusters all fit at once
        if nvr <= _vl_maxcl(c):        # on this GPU (H100s here: 7/15/17/22/30-31/39/66; other chips' GPCs may fit more)
            return c, c, 1
    return 1, 1, 1


def _verify_vl(data, cfg, B, hq, hkv, page, device):
    """Verify steps on sliding layers and batch-1 full layers: att-1's latency-first kernel (producer warpgroup with a
    page-entry batch + cp.async ring + V->f16, two wgmma warpgroups, new keys as one more tile, bulk-copy partial
    exchange inside the cluster)."""
    NP = hkv // 2
    nvr = B * NP
    window = cfg["window"]
    S, C, NCL = _vl_plan(nvr, window)
    assert (not window and C in (2, 4, 8)) or (window and S == C and NCL == 1)   # sliding instances assume plans (C, C, 1)
    key = (device, nvr, NCL, C)
    ws = _vlws.get(key)
    if ws is None:
        n = nvr * NCL * 128 if NCL > 1 else 1
        ws = (torch.empty(n * 64, dtype=torch.float32, device=device), torch.empty(n, dtype=torch.float32, device=device),
              torch.zeros(max(1, nvr * C), dtype=torch.int32, device=device))
        _vlws[key] = ws
    out = torch.empty((B, 8, hq * 64), dtype=torch.bfloat16, device=device)
    _module().run_vl(data["qkv"], data["cache_loc"], data["seq_lens"], data["page_table"], data["k_cache"],
                     data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], device), out,
                     ws[0], ws[1], ws[2], B, hq, hkv, page.bit_length() - 1, window, S, C, NCL,
                     1 if cfg["rope_theta"] else 0, cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634, 1e-5)
    return out


_vfws = {}
_vf_smc = {}


def _vf_sms(device):
    n = _vf_smc.get(device)
    if n is None:
        n = _vf_smc[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return n
_VF_MIN, _VF_MAX = 9, 66   # KV-pair units of full-layer verify steps routed to att-1's 128-key kernel (vl59)


def _vf_slide_c(nvr):
    """Cluster size for att-1's 128-key kernel on sliding layers: the largest whose nvr clusters are all co-resident on
    this GPU (both att1vf and att1vl run one CTA per SM, so _vl_maxcl's GPC capacities apply), else None."""
    for c in (16, 8, 6, 5, 4, 3, 2):
        if nvr <= _vl_maxcl(c):
            return c
    return None


def _verify_vf(data, cfg, B, hq, hkv, page, device):
    """Full-layer verify steps with 9..66 KV-pair units: att-1's 128-key kernel (vl82p). Producer warpgroup = loads only
    (cp.async K/V rows, page entries in a per-tile ring fetched 4 tiles ahead, no batch drains); each consumer warpgroup
    transposes its own head's V into V^T (ldmatrix.trans/prmt/stmatrix, 3 buffers) while QK(t+1) runs, builds P as E4M3
    codes straight from one f16 FMA (no exp: E4M3 exponent/mantissa = piecewise-linear exp2; running max on a 1/8 grid)
    and gets the row sums from 8 ones rows of V^T (m64n72k32 FP8 PV); 2-CTA clusters, 66 // units clusters per unit,
    merged through global memory."""
    nvr = B * (hkv // 2)
    window = cfg["window"]
    if window:   # one cluster of C CTAs per (request, KV pair), merged in DSMEM (C from _vf_slide_c)
        C = _vf_slide_c(nvr)
        S, NCL = C, 1
    else:        # C = 1 (FD): SMs // units CTAs per unit (2..16), every CTA finalizes 128/S rows of its unit after a spin
        S = min(16, _vf_sms(device) // nvr)
        C, NCL = 1, S
    key = (device, nvr, NCL, C)
    ws = _vfws.get(key)
    if ws is None:
        ws = (torch.empty(nvr * NCL * 128 * 64, dtype=torch.float32, device=device),
              torch.empty(nvr * NCL * 128, dtype=torch.float32, device=device),
              torch.zeros(max(1, nvr * max(C, NCL)) * 32, dtype=torch.int32, device=device))
        _vfws[key] = ws
    out = torch.empty((B, 8, hq * 64), dtype=torch.bfloat16, device=device)
    _module().run_vf(data["qkv"], data["cache_loc"], data["seq_lens"], data["page_table"], data["k_cache"],
                     data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], device), out,
                     ws[0], ws[1], ws[2], B, hq, hkv, page.bit_length() - 1, window, S, C, NCL,
                     1 if cfg["rope_theta"] else 0, cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634, 1e-5)
    return out


_wsd = {}
_H16 = True   # att-6: f16 [row][part] partials for full-layer decode merges, 32 <= G <= 256
_VSPLIT_MAX = 2   # verify (q_len 8) sliding layers: KV-head pairs per call up to which the split-token route is used


def _decode_fast_plan(nvr, window, maxp, sms, lq=1):
    """(CTAs per (request, KV pair), finalizer CTAs, keys per CTA, cluster merge, two CTAs per SM) for att-3's decode
    kernel. Sliding layers with few requests run one 16-CTA cluster per request and merge through DSMEM. Full layers
    with several KV-head pairs run two CTAs per SM (ring depth 2: two warps per scheduler hide the tile latency;
    att-2's finding). Otherwise one CTA per SM. Every CTA of a request must be resident at once (its finalizers spin
    on the others), so the grid stays within what fits on the SMs."""
    if window and nvr <= 7:
        return 16, 16, -(-maxp // 16), 1, 0
    if window and lq == 8 and nvr <= 15:   # verify tokens of one or two requests: 8-CTA clusters (15 fit at once)
        return 8, 8, -(-maxp // 8), 1, 0
    if window and lq == 1 and 8 <= nvr <= 16:
        return 8, 8, -(-maxp // 8), 2, 0   # 8 CTAs per request in 8-CTA clusters (16 fit at two-CTA/SM capacity)
    if window and lq == 1 and 17 <= nvr and 4 * nvr <= sms:   # att-3: 4-CTA clusters, DSMEM merge (launch_dfa uses
        return 4, 4, -(-maxp // 4), 1, 0                       # the global merge when not every cluster fits)
    occ = 2 if (not window and nvr >= 2) else 1
    g = min(32, sms // nvr) if window else min(8 * 17, occ * sms // nvr)
    g = max(1, g)
    f = 1
    while f * 2 <= min(g, 16):
        f *= 2
    return g, f, -(-maxp // g), 0, 1 if occ == 2 else 0


_LL20_ON = False   # (att-2 k84) B16/B32 full decode back on dfa stream-ca80: LL20 read d16f +0.97us on the H200 (25909)
_ll20_ws = {}

def _decode_ll20(data, cfg, B, hq, hkv, device, g, f, chunk):
    nvr = B * (hkv // 2)
    # This workspace is used only by the marker protocol. Every slot is reset
    # before the call returns; the original counter routes have separate storage.
    key = (device, nvr, g, f)
    ws = _ll20_ws.get(key)
    if ws is None:
        po = torch.empty(nvr * g * 16 * 64, dtype=torch.float32, device=device)
        ml = torch.empty(nvr * g * 16 * 2, dtype=torch.float32, device=device)
        po.view(torch.int32).fill_(-1)
        ml.view(torch.int32).fill_(-1)
        ws = (po, ml, torch.zeros(nvr * f, dtype=torch.int32, device=device))
        _ll20_ws[key] = ws
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=device)
    _module().launch_ll20(data['qkv'].view(B, -1), data['cache_loc'], data['seq_lens'], data['page_table'],
        data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], _inv_freq(0.0, device),
        out, ws[0], ws[1], ws[2], hq, hkv, 0, g, f, chunk,
        cfg['sm_scale'] * cfg['qk_scale_factor'] * math.log2(math.e), 0, 0, 1, 1, 0)
    return out


def _decode_fast(data, cfg, B, hq, hkv, window, device, lq=1):
    """Page-1 decode, sliding layers (any batch) and full layers with one KV-head pair: att-3's latency-first kernel
    (static key split over all SMs, page rows to smem by cp.async at kernel start, per-warp cp.async rings, CTA merge,
    one global partial per row merged by spinning finalizer CTAs; compact code since every cold code region on the
    critical path is fetched from DRAM after an L2 flush)."""
    nvr = B * (hkv // 2) * lq
    maxp = data["page_table"].shape[1]
    # Preserve the existing streamed-page full-decode shape domain and plan.
    if (not window and not cfg['rope_theta'] and lq == 1 and nvr >= 12 and nvr * maxp >= 1000000):
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        g, f, chunk, clu, d2 = _decode_fast_plan(nvr, window, maxp, sms, lq)
        if _LL20_ON and d2 and not clu and 2 <= g <= 31:
            return _decode_ll20(data, cfg, B, hq, hkv, device, g, f, chunk)
    key = (device, B, hkv, window, maxp, lq)
    ws = _wsd.get(key)
    if ws is None:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        g, f, chunk, clu, d2 = _decode_fast_plan(nvr, window, maxp, sms, lq)
        slots = nvr * g
        ws = (g, f, chunk, clu, d2, torch.empty(slots * 16 * 64, dtype=torch.float32, device=device),
              torch.empty(slots * 16 * 2, dtype=torch.float32, device=device),
              torch.zeros(nvr * f, dtype=torch.int32, device=device))
        _wsd[key] = ws
    g, f, chunk, clu, d2, part_o, part_ml, counters = ws
    out = torch.empty((B, lq, hq * 64), dtype=torch.bfloat16, device=device)
    sc_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e)
    args = [data["qkv"].view(B * lq, -1), data["cache_loc"], data["seq_lens"], data["page_table"], data["k_cache"],
            data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], device), out, part_o,
            part_ml, counters]
    h16 = 1 if (_H16 and not window and lq == 1 and not clu and 32 <= g <= 256 and f == 16) else 0
    _module().launch_dfa(*args, hq, hkv, window, g, f, chunk, sc_log2, 1 if cfg["rope_theta"] else 0, clu, d2, lq, h16)
    return out



def _decode_fast_ok(B, hkv, window, page, maxp, device):
    """Use att-3's decode kernel when its static split keeps the SMs busy: G = CTAs per (request, KV pair) is an
    integer, so NVR * G CTAs run; at low utilization the token-balanced kernels are faster."""
    if page != 1:
        return False
    nvr = B * (hkv // 2)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    g, _, chunk, clu, d2 = _decode_fast_plan(nvr, window, maxp, sms)
    used = nvr * g
    if clu:
        return True
    if d2:   # two CTAs per SM: half the page rows per CTA must fit next to the 64 KB rings
        return g >= 2 and used * 10 >= 2 * sms * 9 and chunk <= 12000
    if window:   # small batches cap G at 32 CTAs per request (latency-optimal), larger ones fill the SMs
        return g >= 2 and (g >= 32 or used * 5 >= sms * 4)
    return g >= 2 and used * 10 >= sms * 9 and chunk <= 30000   # a CTA's page rows fit in shared memory















_dslws = {}
DSL_C8 = False
DSL_PAIR = False   # token pairs on 16-CTA clusters for B * KV pairs == 1: correct, but no faster (merge fan-in)
DSL_V16B2 = False  # verify B * KV pairs == 2 on 16-CTA clusters (experiment)
DSL_PAIR8 = False  # verify, B * KV pairs == 2: token pairs on 8-CTA clusters (all fit at 1 CTA/SM, no co-located
                   # stragglers) - correct, but the two-token work per CTA costs what the stragglers did (11.1 = 11.1us)
DSL_GLOB = False   # global-merge variant: loses to dfa at 16 / 32 pairs
DSL_C2 = True   # decode sliding 8..30 pairs on clusters at 2 CTAs/SM (guarded)
DSL_G8 = True   # decode sliding 8..16 pairs: 8-CTA clusters at one CTA/SM if every cluster fits (H100: up to 15)
DSL_G8_MAX = 15  # measured on the H100 only up to 15 units; the scored 16-unit row keeps the 16-CTA 2/SM plan (att38-checked)
DSL_G6 = False  # then 6-CTA clusters at one CTA/SM (H100: up to 17 fit -> decode-16 sliding; att-6: dead)
DSL_G6C2 = True    # decode sliding DSL_G6C2_MIN..39 pairs on 7- or 6-CTA clusters at 2 CTAs/SM, 8 warps (v3.9)
DSL_G6C2_MIN = 31  # (where the 8-CTA 2/SM plan no longer fits on the H100: 30 clusters)
DSL_G6C2_GS = (7, 6)  # cluster sizes tried in order (H100 at 2/SM: 32 clusters of 7 fit, 39 of 6)
DSL_FORCE = None   # experiments: (lo, hi, G, one) forces decode sliding lo..hi pairs onto that plan if it fits
DSL_G4 = False   # decode sliding 17..33 pairs on 4-CTA clusters at one CTA/SM: measured -0.5..-1.3% cold (needs -DDSL_GX)
DSL_V4B2 = False  # verify B*NP == 2 sliding on 4-CTA clusters at one CTA/SM: measured -1% (needs -DDSL_GX)
DSL_C3G = False  # decode sliding 31..39 pairs on 3-CTA clusters at one CTA/SM (experiment)
_dsl_nsm = []


def _dsl_sms():
    if not _dsl_nsm:
        _dsl_nsm.append(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    return _dsl_nsm[0]


def _dsl_plan(B, L, hkv, window, page, rope=1):
    nvr = B * (hkv // 2)
    if DSL_FORCE is not None and L == 1 and window and window <= 2048 and page == 1 and DSL_FORCE[0] <= nvr <= DSL_FORCE[1]:
        if _module().dsl_maxcl(1, DSL_FORCE[2], 1 if rope else 0, DSL_FORCE[3], 0) >= nvr:
            return DSL_FORCE[2], 1, DSL_FORCE[3]
    if DSL_G6C2 and L == 1 and window and window <= 2048 and page == 1 and DSL_G6C2_MIN <= nvr <= 39:
        for g in DSL_G6C2_GS:   # 7-CTA (293 keys/CTA) or 6-CTA (342) clusters at 2 CTAs/SM, all co-resident
            if _dsl_smem_mode(1, g, 1 if rope else 0, nvr) == 0:
                return g, 1, 0
    if (DSL_G4 and L == 1 and window and window <= 2048 and page == 1 and 17 <= nvr <= 33
            and _dsl_smem_mode(1, 4, 1 if rope else 0, nvr) == 1):
        return 4, 1, 1   # 4-CTA clusters at one CTA/SM (512 keys/CTA) when they all fit (GPC-dependent)
    plan = _dsl_plan0(B, L, hkv, window, page)
    if plan is None:
        return None
    G, clu = plan
    if DSL_G8 and L == 1 and G == 16 and 8 <= nvr <= DSL_G8_MAX and _dsl_smem_mode(1, 8, 1 if rope else 0, nvr) == 1:
        return 8, 1, 1   # 8-CTA clusters at one CTA/SM when they all fit (GPC-dependent): beats 16-CTA at 2/SM
    if DSL_G6 and L == 1 and G == 16 and 8 <= nvr <= 16 and _dsl_smem_mode(1, 6, 1 if rope else 0, nvr) == 1:
        return 6, 1, 1   # else 6-CTA clusters at one CTA/SM (342 keys per CTA) when they all fit
    ncl = B * (hkv // 2) * (4 if clu == 2 else L)
    one = _dsl_smem_mode(L, G, 1 if rope else 0, ncl, 1 if clu == 2 else 0) if clu else 1
    if L == 8 and G == 4 and one != 1:   # the 4-CTA verify plan only pays at one CTA/SM: else today's 8-CTA plan
        G = 8
        one = _dsl_smem_mode(L, G, 1 if rope else 0, ncl, 0)
    if one is None:
        return None
    return G, clu, one


def _dsl_plan0(B, L, hkv, window, page):
    """(CTAs per (request, KV pair, token), cluster merge) for att-5's sliding-window kernel, or None: decode with
    B * KV pairs <= 7 runs one 16-CTA cluster per pair (DSMEM merge); verify blocks of one KV pair one 8-CTA cluster
    per block token."""
    if not window or page != 1 or window > 2048:
        return None
    nvr = B * (hkv // 2)
    if L == 1:
        if nvr <= 7:
            return 16, 1
        if DSL_C2 and nvr <= 16:
            return 16, 1  # 16-CTA clusters at 2 CTAs/SM (the guard picks natural shared memory)
        if DSL_C2 and nvr <= 33:
            return 8, 1   # 8-CTA clusters at 2 CTAs/SM (H100: 30 fit; a GPU whose GPCs fit 32/33 runs d32s here,
                          # 5-6% faster than dfa at 24..30 cold; the co-residency guard falls back to dfa otherwise)
        if DSL_C3G and nvr <= 39:
            return 3, 1   # 3-CTA clusters at one CTA/SM (DSMEM merge instead of dfa's global tail)
        if DSL_C8 and nvr <= 16:
            return 8, 1   # 8-CTA clusters (16 of them at 2 CTAs/SM)
        if DSL_GLOB and 8 <= nvr <= 16 and nvr * 8 <= _dsl_sms():
            return 8, 0   # global merge, 8 CTAs x 256 keys per pair
        if DSL_GLOB and 17 <= nvr <= 33 and nvr * 4 <= _dsl_sms():
            return 4, 0   # global merge, 4 CTAs x 512 keys per pair
        return None   # the global-merge variant (8 / 4 CTAs per pair) still loses to dfa at 16 / 32 pairs
    if L == 8 and nvr == 1 and DSL_PAIR:   # token pairs: 4 clusters of 16 CTAs
        return 16, 2
    if L == 8 and nvr == 2 and DSL_PAIR8:  # token pairs: 8 clusters of 8 CTAs
        return 8, 2
    if L == 8 and nvr == 2 and DSL_V16B2:  # one 16-CTA cluster per block token at 2 CTAs/SM (uniform SM load)
        return 16, 1
    if L == 8 and nvr == 2 and DSL_V4B2:   # 4-CTA clusters per block token (512 keys/CTA) at one CTA/SM if all fit
        return 4, 1
    if L == 8 and nvr <= 2:   # one 8-CTA cluster per block token (B*NP = 2: 2 CTAs/SM allowed so all 16 fit)
        return 8, 1
    return None


_dslocc = {}


def _dsl_smem_mode(L, G, rope, nclusters, pair=0):
    """1: one CTA per SM (all clusters co-resident that way), 0: natural shared memory (2 CTAs/SM allowed), None:
    the clusters would not all be resident at once (the caller falls back to another kernel)."""
    key = (L, G, rope, nclusters, pair)
    if key not in _dslocc:
        mode = None
        for one in (1, 0):
            if _module().dsl_maxcl(L, G, rope, one, pair) >= nclusters:
                mode = one
                break
        _dslocc[key] = mode
    return _dslocc[key]


def _decode_dsl(data, cfg, B, L, hq, hkv, window, device, plan):
    G, clu, one = plan
    nvq = B * (hkv // 2) * L
    key = (device, nvq)
    ws = _dslws.get(key)
    if ws is None:
        ws = (torch.zeros(nvq * 16 * 65, dtype=torch.float32, device=device),
              torch.zeros(nvq, dtype=torch.int32, device=device))
        _dslws[key] = ws
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=device)
    sc_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e)
    _module().launch_dsl(data["qkv"].view(B * L, -1), data["cache_loc"], data["seq_lens"], data["page_table"],
                         data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                         _inv_freq(cfg["rope_theta"], device), out, ws[0], ws[1], hq, hkv, window, L, G, clu,
                         sc_log2, 1 if cfg["rope_theta"] else 0, one)
    return out


_v6ws = {}
_V6 = True   # att-6: verify-1/2 full on a cluster-free vl-engine copy


def _verify_v6(data, cfg, B, hq, hkv, page, device):
    """Full-layer verify with one (request, KV pair): att6v1 = att-4's att1vl engine on S = #SMs chunks (one CTA per
    SM, no clusters) with a distributed finalize (CTA c finalizes output row c from the S partial records)."""
    nvr = B * (hkv // 2)
    S = torch.cuda.get_device_properties(device).multi_processor_count // nvr
    key = (device, nvr, S)
    ws = _v6ws.get(key)
    if ws is None:
        ws = (torch.empty(nvr * 128 * S * 144, dtype=torch.uint8, device=device),
              torch.zeros(nvr, dtype=torch.int64, device=device))
        _v6ws[key] = ws
    out = torch.empty((B, 8, hq * 64), dtype=torch.bfloat16, device=device)
    _module().run_v6(data["qkv"], data["cache_loc"], data["seq_lens"], data["page_table"], data["k_cache"],
                     data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(0.0, device), out, ws[0], ws[1],
                     B, hq, hkv, page.bit_length() - 1, S, cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634,
                     1e-5)
    return out


def _v6_ok(B, hkv, window, page, device):
    if not _V6 or window or page != 1 or B * (hkv // 2) > 2:
        return False
    return 128 <= torch.cuda.get_device_properties(device).multi_processor_count <= 144

_vf9ws = {}


def _vf9_plan(B, hkv, maxp, device):
    """(G, chunk) for att-3's batch-1 verify-full kernel, or None: one CTA per SM, chunk a multiple of the 64-key
    tile; the part's page rows must fit in shared memory."""
    nvr = B * (hkv // 2)
    if nvr != 1:
        return None
    if torch.cuda.get_device_properties(device).multi_processor_count < 128:
        return None
    G = 128   # one CTA per SM, one finalizer row each (spare SMs idle: 125 CTAs hold all keys at 80K anyway)
    chunk = 64 * -(-(-(-maxp // G)) // 64)
    if chunk > 6144:   # the part's page rows must fit in shared memory
        return None
    return G, chunk


def _verify_vf9(data, cfg, B, hq, hkv, device, plan):
    """Full-layer verify block of one request and one KV-head pair (att-3's dfv9): static key split over every SM,
    one CTA per SM (2 warpgroups = KV heads), pipelined FP8 wgmma QK / PV with a MUFU-free softmax, f16 [row][part]
    partials merged by 128 row finalizers."""
    G, chunk = plan
    nvr = B * (hkv // 2)
    key = (device, B, hkv, G, chunk)
    ws = _vf9ws.get(key)
    if ws is None:
        slots = nvr * 128 * G
        ws = (torch.empty(slots * 64, dtype=torch.float16, device=device),
              torch.empty(slots, dtype=torch.float32, device=device),
              torch.zeros(nvr * 2, dtype=torch.int32, device=device),
              torch.empty(0, dtype=torch.int64, device=device))
        _vf9ws[key] = ws
    part_o, part_lse, counters, prof = ws
    out = torch.empty((B, 8, hq * 64), dtype=torch.bfloat16, device=device)
    sc_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e)
    _module().launch_dfv9(data["qkv"].view(B * 8, -1), data["cache_loc"], data["seq_lens"], data["page_table"],
                          data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], out, part_o, part_lse,
                          counters, prof, hq, hkv, G, chunk, sc_log2, 0)
    return out



_b1ws = {}
def _decode_b1_fast(data, cfg, device):
    # All input-dependent work remains in the timed CUDA kernel; this dictionary
    # stores only launch dimensions and reusable scratch allocations.
    maxp = data["page_table"].shape[1]
    B = data["seq_lens"].shape[0]   # 1: 128 CTAs on the request; 2: 64 per request (att-1)
    G = 128 // B
    key = (device, maxp, B)
    ws = _b1ws.get(key)
    if ws is None:
        # att-1 d1x LL: partial slots start at the reset marker (all-ones words); every call puts them back
        ws = (torch.full((128 * 16 * 64,), -1, dtype=torch.int32, device=device).view(torch.float32),
              torch.full((128 * 16 * 2,), -1, dtype=torch.int32, device=device).view(torch.float32),
              torch.zeros(16 * B, dtype=torch.int32, device=device))
        _b1ws[key] = ws
    out = torch.empty((B, 1, 1024), dtype=torch.bfloat16, device=device)
    _module().launch_d1fast(data["qkv"].view(B, -1), data["cache_loc"], data["seq_lens"], data["page_table"],
        data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(0, device), out, *ws,
        16, 2, 0, G, 16, (maxp + G - 1) // G,
        cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e), 0, 0, 0, 1, 1)
    return out

_head10_caps = {}
def _head10_capacity(device):
    if device not in _head10_caps:
        _head10_caps[device] = _module().head10_maxcl()
    return _head10_caps[device]


def _decode_head10(data, cfg, B, hq, hkv, device):
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=device)
    (_module().launch_head14 if B == 1 else _module().launch_head10)(data['qkv'].view(B, -1), data['cache_loc'], data['seq_lens'], data['page_table'],
        data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], _inv_freq(cfg['rope_theta'], device),
        out, hq, hkv, cfg['window'], cfg['sm_scale'] * cfg['qk_scale_factor'] * math.log2(math.e))
    return out


_TWIN2 = True   # (att-4) verify-1 B=2 on twin17 at natural smem (2 CTAs/SM)
_twin17_caps2 = {}
def _twin17_capacity2(device):
    if device not in _twin17_caps2:
        _twin17_caps2[device] = _module().twin17_maxcl2()
    return _twin17_caps2[device]


_twin17_caps = {}
def _twin17_capacity(device):
    if device not in _twin17_caps:
        _twin17_caps[device] = _module().twin17_maxcl()
    return _twin17_caps[device]


def _verify_twin17(data, cfg, B, hq, hkv, device):
    out = torch.empty((B, 8, hq * 64), dtype=torch.bfloat16, device=device)
    _module().launch_twin17(data['qkv'].view(B * 8, -1), data['cache_loc'], data['seq_lens'], data['page_table'],
        data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], _inv_freq(cfg['rope_theta'], device),
        out, hq, hkv, cfg['window'], cfg['sm_scale'] * cfg['qk_scale_factor'] * math.log2(math.e))
    return out


def kernel_fn(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    assert d == 64 and hq == 8 * hkv and hkv % 2 == 0 and L in (1, 8)
    NP = hkv // 2
    window = cfg["window"]
    qkv = data["qkv"].view(B * L, -1)
    device = qkv.device
    # Separate resident clusters per KV head for small sliding decode batches.
    if L == 1 and hkv == 2 and hq == 16 and page == 1 and 0 < window <= 2048 and cfg['rope_theta'] and B * hkv <= _head10_capacity(device):
        return _decode_head10(data, cfg, B, hq, hkv, device)
    # Each cluster shares a KV head's window between adjacent verify tokens.
    if (L == 8 and hq == 16 and hkv == 2 and page == 1 and 0 < window <= 2048
            and cfg['rope_theta'] and (B * hkv * (L // 2) <= _twin17_capacity(device)
                                       or (_TWIN2 and B * hkv * (L // 2) <= min(16, _twin17_capacity2(device))))):
        return _verify_twin17(data, cfg, B, hq, hkv, device)
    dplan = _dsl_plan(B, L, hkv, window, page, cfg['rope_theta'])
    if dplan is not None:
        return _decode_dsl(data, cfg, B, L, hq, hkv, window, device, dplan)
    if (B in (1, 2) and L == 1 and hq == 16 and hkv == 2 and page == 1 and not window
            and not cfg["rope_theta"] and qkv.stride(0) == 2304
            and 4096 <= data["page_table"].shape[1] <= 3000000
            and torch.cuda.get_device_properties(device).multi_processor_count >= 128):
        return _decode_b1_fast(data, cfg, device)
    if L == 8 and not window and page == 1 and B * NP == 1:
        vplan = _vf9_plan(B, hkv, data["page_table"].shape[1], device)
        if vplan is not None:
            return _verify_vf9(data, cfg, B, hq, hkv, device, vplan)
    if L == 8 and _v6_ok(B, hkv, window, page, device):
        return _verify_v6(data, cfg, B, hq, hkv, page, device)
    if L == 8 and window and page == 1 and B * NP <= _VSPLIT_MAX:   # verify block as 8 decode-style requests
        return _decode_fast(data, cfg, B, hq, hkv, window, device, lq=8)
    if L == 8 and window and page == 1 and _VF_MIN <= B * NP <= _VF_MAX and _vf_slide_c(B * NP) == 3:
        # att-1's 128-key engine on sliding layers only where clusters are 3 CTAs (B * NP 31..39 on these GPUs): per
        # the MIX3 proxy (which reproduced the H200 deltas of att1vl changes) it beats att1vl + fin8 there by
        # -0.6..0.7us; at C = 6 (B * NP 16) att1vl + fin8 is 0.5us faster
        return _verify_vf(data, cfg, B, hq, hkv, page, device)
    if L == 8 and (window or B * NP <= 8):
        return _verify_vl(data, cfg, B, hq, hkv, page, device)
    if L == 8 and not window and page == 1 and _VF_MIN <= B * NP <= _VF_MAX and 2 * B * NP <= _vf_sms(device):
        return _verify_vf(data, cfg, B, hq, hkv, page, device)
    if L == 1 and _decode_fast_ok(B, hkv, window, page, data["page_table"].shape[1], device):
        return _decode_fast(data, cfg, B, hq, hkv, window, device)
    if L == 1 and not window and page == 1 and 1 < NP * B <= 256:
        return _decode_full_att2(data, cfg, B, hq, hkv, page, device)
    nc, cl = _plan(B, L, NP, window, page)
    wsk = 1 if L == 8 else 0
    if wsk:
        nc, cl = _plan_ws(B, NP, window) if page == 1 else (66, 1)
    R = 16 * L
    key = (device, B, L, NP, cl)
    ws = _ws.get(key)
    if ws is None:
        slots = max(264 + B * NP, (264 // max(cl, 1) + B * NP) * cl)   # one partial per (cluster, request, rank)
        ws = (torch.empty(slots * R * 64, dtype=torch.float32, device=device),
              torch.empty(slots * R, dtype=torch.float32, device=device),
              torch.zeros(B * NP * cl, dtype=torch.int32, device=device))
        _ws[key] = ws
    global _prof_buf
    if _PROF and _prof_buf is None:
        _prof_buf = torch.zeros(4096 * 16, dtype=torch.int64, device=device)
    prof = _prof_buf if _PROF else torch.empty(0, dtype=torch.int64, device=device)
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    qk_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e)
    _module().launch(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
                     data["v_scale"], data["page_table"], _inv_freq(cfg["rope_theta"], device), out, ws[0], ws[1],
                     ws[2], prof, B, L, hq, hkv, page, window, 1 if cfg["rope_theta"] else 0, nc, cl, qk_log2, 1e-5, wsk)
    return out















































