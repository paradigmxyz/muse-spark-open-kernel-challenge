// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 gauravjain14 (Open Kernel Challenge entry "okc-kernels")
// SPDX-FileCopyrightText: 2026 SGLang contributors
//
// Ported from https://github.com/gauravjain14/okc-kernels, muse_attention_decode,
// milestone 10 build.py: the q_len-8 sliding-window kernels `run8w`
// (attn_8_1_1_1w8 / _1w4 / _1x6) and their helpers.
// FA3 contract: page size 1; lengths include the block;
// Q/K round at fused QK-norm's BF16 boundaries; RoPE uses the model cos/sin table;
// cache bytes use torch float8_e4m3fn rounding; BF16 output uses rms_norm_gate.
// Scores/state/accumulators and exchanged rows are FP32; MUFU exp2, RNE E4M3 P,
// exact row maxima and pre-rounding row sums match FA3 FP8.
// CTA = (request, part, KV-head pair): 8 tokens x 16 query heads, last 2,048 keys; past rows are 128 B.
// New tokens attend from smem; two streams merge there. Parts merge via resident allowed 6-CTA DSMEM clusters at B <= 16;
// otherwise self-resetting global slots, 8 parts if B <= 16 and they fit, else 4.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

#include "verify_attention_norm_gate.cuh"

namespace sglang {
namespace muse_verify_sliding {

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
#define HD 64
#define NEG_INF __int_as_float(0xff800000)

/// \brief Kernel arguments. Lengths and rows are FA3's: `cache_seqlens[b]`
/// counts the block's 8 tokens, `page_table[b]` holds token slots.
struct Params {
  const u16* qkv;             // [B * 8, qkv_stride] bf16: q | k | v | gate
  const long long* positions;
  const long long* cache_loc; // [B * 8] cache rows of the new tokens
  const int* cache_seqlens;   // [B] past tokens + 8
  unsigned char* k_cache;
  unsigned char* v_cache;
  const int* page_table;
  const float* cos_sin;       // [max_pos, 64]: cos(32) then sin(32)
  u16* out;
  float* xs;                  // global path: self-resetting partial-row slots
  long long B, pt_stride, window, hkv, hq, qkv_stride;
  float sm_scale_log2, qk_norm_eps, o_norm_eps;
  bool norm_wide;             // rms_norm_gate's row split for this batch: 8 threads of 8 columns (else 16 of 4)
};

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(u32 dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
/// \brief Two floats to E4M3 (round to nearest even, saturating), `lo` in the low byte.
__device__ __forceinline__ u32 e4m3x2(float lo, float hi) {
  u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return (u32)r;
}
__device__ __forceinline__ u32 e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
/// \brief torch's bfloat16 -> float8_e4m3fn on Hopper in CUDA 13 builds (ATen Copy.cu): this cvt
/// of the widened value with a zero high lane (`__nv_cvt_bfloat16raw_to_fp8`, `__NV_SATFINITE`).
__device__ __forceinline__ u32 e4m3_torch(float x) { return e4m3x2(x, 0.f); }
__device__ __forceinline__ u32 e4m3x4_torch(float a, float b, float c, float d) {
  return e4m3_torch(a) | (e4m3_torch(b) << 8) | (e4m3_torch(c) << 16) | (e4m3_torch(d) << 24);
}
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ float bf16_round(float f) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return bf2f(r);
}
__device__ __forceinline__ u32 bf16x2(float lo, float hi) {
  u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank)); return d; }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_init(u32 a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mbar_cp_arrive(u32 a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 a, u32 par) {   // spin inside the asm: no divergent C++ control flow
  asm volatile("{\n.reg .pred P1;\nW8_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra W8_DONE;\n"
               "bra W8_WAIT;\nW8_DONE:\n}\n" :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
/// \brief wgmma shared-memory matrix descriptor (addr, leading / stride byte offsets, swizzle mode).
__device__ __forceinline__ u64 gdesc(u32 addr, u32 lbo, u32 sbo, u32 mode) {
  return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | ((u64)mode << 62);
}
__device__ __forceinline__ u64 w8_dadd(u64 d, u32 off) {
  u64 r;
  asm("{\n.reg .b32 lo, hi;\nmov.b64 {lo, hi}, %1;\nadd.u32 lo, lo, %2;\nmov.b64 %0, {lo, hi};\n}" : "=l"(r) : "l"(d), "r"(off));
  return r;
}

#define WG_ACC32 "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), \
    "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), \
    "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), \
    "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define WG_REGS16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define WG_REGS32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23," \
    "%24,%25,%26,%27,%28,%29,%30,%31}"

/// \brief D[64 x 32] (+)= A[64 x 32] E4M3 (registers) * B (smem descriptor), FP32 accumulate.
template <int ACC> __device__ __forceinline__ void wg_n32(float (&d)[16], const u32 (&a)[4], u64 desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 " WG_REGS16 ", {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "n"(ACC));
}
/// \brief D[64 x 64] (+)= A[64 x 32] E4M3 * B, FP32 accumulate.
template <int ACC> __device__ __forceinline__ void wg_n64(float (&d)[32], const u32 (&a)[4], u64 desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_REGS32 ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
               : WG_ACC32 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "n"(ACC));
}
#undef WG_ACC32
#undef WG_REGS16
#undef WG_REGS32
__device__ __forceinline__ void ldsm4t(u32 addr, u32& a, u32& b, u32& c, u32& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm4(u32 addr, u32 a, u32 b, u32 c, u32 d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ int ldg_pred_s32(const int* a, bool pr, int dflt) {
  int v = dflt;
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.s32 %0, [%1];\n}\n" : "+r"(v) : "l"(a), "r"((u32)pr) : "memory");
  return v;
}
__device__ __forceinline__ uint2 ldg_pred_u2(const void* a, bool pr) {
  uint2 v = make_uint2(0, 0);
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.v2.u32 {%0, %1}, [%3];\n}\n"
               : "+r"(v.x), "+r"(v.y) : "r"((u32)pr), "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ long long ldg_pred_s64(const long long* a, bool pr) {
  long long v = 0;
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.s64 %0, [%1];\n}\n" : "+l"(v) : "l"(a), "r"((u32)pr) : "memory");
  return v;
}
// Owner-side slot loads: relaxed GPU-scope so a poll sees the publishers' stores.
__device__ __forceinline__ float4 wh_ldr4(const float* a) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ float2 wh_ldr2(const float* a) {
  float2 v;
  asm volatile("ld.relaxed.gpu.global.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ float wh_ldr1(const float* a) {
  float v;
  asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ bool wh_ok(float x) { return __float_as_uint(x) != 0xffffffffu; }
__device__ __forceinline__ bool wh_ok4(float4 v) { return wh_ok(v.x) & wh_ok(v.y) & wh_ok(v.z) & wh_ok(v.w); }
__device__ __forceinline__ float sigmoid_bf16(u32 h) { return sigmoid_gate(bf2f(h)); }

#define WG_VTB 2048   // bytes of one V^T block: 32 tokens x 64 columns of fp8 (wgmma B operand, N = 64)
#define WH_SL 72      // floats per global slot row
#define WH_NAP 64     // owner poll back-off (ns)
#define P_LOG2 8.f    // P is stored as 2^8 * 2^(s*c - m): a power-of-two scale that keeps small weights in E4M3

template <int NB> struct WGT {
  static constexpr int TT = 32 * NB, VOFF = TT * 128, STAGE = 2 * TT * 128, VTBUF = NB * WG_VTB;
};
/// \brief One warpgroup's running softmax state: O [64 rows x 64], this thread's share of its two row sums
/// (a quad of threads holds a row's keys), row maxes (log2 units, scaled).
struct WGS { float o[32]; float l[2]; float m[2]; };
struct WGC { u64 kd; u64 vd; u32 ldsm; u32 stsm; };
template <int NB>
__device__ __forceinline__ void wg_setup(WGS& w, WGC& c, u32 rb, u32 vb, int h, int wgw, int lane) {
#pragma unroll
  for (int i = 0; i < 32; ++i) w.o[i] = 0.f;
  w.l[0] = w.l[1] = 0.f;
  w.m[0] = w.m[1] = NEG_INF;
  const int k = lane >> 3, r = lane & 7;
  c.kd = gdesc(rb + h * 64, 16, 1024, 1);
  c.vd = gdesc(vb, 128, 256, 0);
  c.ldsm = rb + WGT<NB>::VOFF + (8 * k + r) * 128 + (((h * 4 + wgw) ^ r) << 4);
  c.stsm = vb + (2 * wgw + (k & 1)) * 256 + (k >> 1) * 128 + r * 16;
}
typedef u32 QAT[2][4];

/// \brief The thread's 2 query rows (token 2 wgw + rh, head of lane group g): RMS norm, BF16 rounding, RoPE,
/// BF16 rounding, E4M3; packed as the A fragments of the QK wgmma.
template <bool ROPE>
__device__ __forceinline__ void ws8_qfrag(u32 (&qa)[2][4], const uint2 (&qx)[2][4], const float2* rtab, int wgw, int q,
                                          float eps) {
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    float f[16];
#pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
      const uint2 x = qx[rh][cg];
      f[4 * cg] = bf2f(x.x & 0xffff); f[4 * cg + 1] = bf2f(x.x >> 16);
      f[4 * cg + 2] = bf2f(x.y & 0xffff); f[4 * cg + 3] = bf2f(x.y >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += f[e] * f[e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rs = rsqrtf(ss * (1.0f / HD) + eps);
#pragma unroll
    for (int e = 0; e < 16; ++e) f[e] = bf16_round(f[e] * rs);
    if (ROPE) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float2 t = rtab[(2 * wgw + rh) * 32 + 8 * (e >> 1) + 2 * q + (e & 1)];
        const float ev = f[2 * e], od = f[2 * e + 1];
        f[2 * e] = bf16_round(ev * t.x - od * t.y);
        f[2 * e + 1] = bf16_round(ev * t.y + od * t.x);
      }
    }
    u32 w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) w[e] = e4m3x4(f[4 * e], f[4 * e + 1], f[4 * e + 2], f[4 * e + 3]);
    qa[0][rh] = w[0]; qa[0][2 + rh] = w[1];
    qa[1][rh] = w[2]; qa[1][2 + rh] = w[3];
  }
}

/// \brief 32 NB-token QK/softmax/PV tile; FP32 scores/state/accumulators.
/// FA3 row sums use MUFU exp2 weights before RNE E4M3 P rounding.
/// \param st   byte offset of the K | V stage inside the ring
/// \param vt   byte offset of this warpgroup's V^T double buffer half
/// \param lo,hi per row-half: keys [lo, hi) of the tile are attended when `need_mask`
template <int NB>
__device__ __forceinline__ void w8_tile(WGS& w, const WGC& c, const QAT& qa, u32 st, u32 vt, int q, int barid,
                                        bool need_mask, const int (&lo)[2], const int (&hi)[2], float sc) {
  static_assert(NB == 1 || NB == 2, "tokens per tile: 32 or 64");
  float s[16 * NB];
  const u64 dk = w8_dadd(c.kd, st >> 4);
  wg_fence();
  if constexpr (NB == 1) {
    wg_n32<0>(*(float(*)[16])s, qa[0], dk);
    wg_n32<1>(*(float(*)[16])s, qa[1], w8_dadd(dk, 2));
  } else {
    wg_n64<0>(*(float(*)[32])s, qa[0], dk);
    wg_n64<1>(*(float(*)[32])s, qa[1], w8_dadd(dk, 2));
  }
  wg_commit();
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {   // V rows of the stage -> V^T (fp8 pairs transposed by ldmatrix / stmatrix)
    u32 x0, x1, x2, x3;
    ldsm4t(c.ldsm + st + nb * 4096, x0, x1, x2, x3);
    stsm4(c.stsm + vt + nb * WG_VTB, prmt(x0, x1, 0x6420), prmt(x0, x1, 0x7531), prmt(x2, x3, 0x6420), prmt(x2, x3, 0x7531));
  }
  wg_wait<0>();
  reg_fence(s);
  if (need_mask) {
#pragma unroll
    for (int i = 0; i < 4 * NB; ++i)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tt = 8 * i + 2 * q + e;
          if (tt < lo[rh] || tt >= hi[rh]) s[4 * i + 2 * rh + e] = NEG_INF;
        }
  }
  float alpha[2], ms[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    float m0 = NEG_INF;
#pragma unroll
    for (int i = 0; i < 2 * NB; ++i)
      m0 = fmaxf(m0, fmaxf(fmaxf(s[8 * i + 2 * rh], s[8 * i + 2 * rh + 1]), fmaxf(s[8 * i + 4 + 2 * rh], s[8 * i + 5 + 2 * rh])));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    const float mnew = fmaxf(w.m[rh], m0 * sc);
    ms[rh] = mnew == NEG_INF ? 0.f : mnew;
    alpha[rh] = ex2(w.m[rh] - ms[rh]);
    w.m[rh] = mnew;
  }
  u32 pa[NB][4];
  float ls[2] = {0.f, 0.f};
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    float e[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) e[i] = ex2(fmaf(s[16 * nb + i], sc, P_LOG2 - ms[(i >> 1) & 1]));
#pragma unroll
    for (int i = 0; i < 16; ++i) ls[(i >> 1) & 1] += e[i];
    pa[nb][0] = e4m3x4(e[0], e[1], e[4], e[5]);
    pa[nb][1] = e4m3x4(e[2], e[3], e[6], e[7]);
    pa[nb][2] = e4m3x4(e[8], e[9], e[12], e[13]);
    pa[nb][3] = e4m3x4(e[10], e[11], e[14], e[15]);
  }
  fence_async();   // the V^T stores -> async proxy, right before the PV barrier
  bar_sync(barid, 128);
  wg_fence();
  {
    float t[32];
    wg_n64<0>(t, pa[0], w8_dadd(c.vd, vt >> 4));
    if constexpr (NB == 2) wg_n64<1>(t, pa[1], w8_dadd(c.vd, (vt + WG_VTB) >> 4));
    wg_commit();
    wg_wait<0>();
    reg_fence(t);
#pragma unroll
    for (int i = 0; i < 32; ++i) w.o[i] = fmaf(w.o[i], alpha[(i >> 1) & 1], t[i]);
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) w.l[rh] = fmaf(w.l[rh], alpha[rh], ls[rh]);
  }
}

/// \brief Dynamic shared memory of `verify_sliding<P, CL>`: slack, (T + 1) 16-KB stages, 4 x 2 V^T buffers,
/// the stream swap area, the RoPE table, mbarriers, and the cluster receive area.
SGL_DEVICE_HOST constexpr int smem_bytes(int P, int CL) {
  const int T = CL ? (32 + P - 1) / P : 32 / P;
  const int fixed = 1024 + (T + 1) * 16384 + 4 * 2 * 2 * WG_VTB + 2 * 2 * 5 * 128 * 16 + 256 * 8;
  return CL ? fixed + 8 * (T + 3) + 32 + CL * ((128 + CL - 1) / CL) * 68 * 4 : fixed + 64 + 16;
}

/// \brief One (request b = blockIdx.x / P, part = blockIdx.x % P, KV-head pair blockIdx.y) of the verify block.
/// \tparam P  parts per request: 8 or 4 on the global path (CL = 0), else the cluster size
/// \tparam CL 0: the parts merge through global slots; C: one cluster of C CTAs per (request, head pair)
template <int P, int CL>
__device__ __forceinline__ void verify_sliding(const Params& p) {
  constexpr int L = 8, T = CL ? (32 + P - 1) / P : 32 / P, STG = 16384, VTBUF = 2 * WG_VTB, RPO = 128 / P;
  constexpr int RO = (128 + P - 1) / P;   // CL: rows per owner CTA (max)
  static_assert(CL ? P == CL : (P == 4 || P == 8), "parts per request");
  constexpr bool N32 = CL == 0;           // global path: the new block's tile holds 32 tokens
  constexpr bool RS = CL == 0 && P == 4;  // role-split start: warps 0-7 issue the K/V copies, warps 8-15 prepare Q
  constexpr int R8S = CL ? 3 : 0;         // cluster path: tiles issued before the Q prep
  extern __shared__ __align__(1024) unsigned char smem8[];
  const u32 sb0 = smem_u32(smem8);
  const u32 rb = (sb0 + 1023u) & ~1023u;
  unsigned char* stg = smem8 + (rb - sb0);            // [T + 1][STG]: past tiles 0..T-1, the new block at T
  unsigned char* vtb = stg + (T + 1) * STG;           // [4 warpgroups][2][VTBUF] V^T double buffers
  float4* xch = (float4*)(vtb + 4 * 2 * VTBUF);       // [2 heads][2 streams][5][128] swap halves
  float2* rtab = (float2*)(xch + 2 * 2 * 5 * 128);    // [8 tokens][32 freqs] (cos, sin)
  const u32 mb0 = (smem_u32(rtab + 256) + 7u) & ~7u;  // [T] mbarriers: the K/V of tile k landed
  float* recv = (float*)(((size_t)(rtab + 256) + 8 * (T + 3) + 15 + 8) & ~(size_t)15);   // CL: [P][RO][68]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wgi = warp >> 2, h = wgi & 1, s = wgi >> 1, mt = warp & 3, tl = tid & 127;
  const int hp = blockIdx.y, c = blockIdx.x, b = c / P, part = c % P;
  const bool last = part == P - 1;
  const bool newb = CL ? part == 0 : last;   // this part builds and attends the new block
  const int ta = CL ? (part * 32) / P : part * T, tb = CL ? ((part + 1) * 32) / P : (part + 1) * T;   // tiles [ta, tb)
  const int B = (int)p.B, hq = (int)p.hq;
  const int rowbytes = (int)p.hkv * HD;
  const long long tokb = (long long)b * L;
  const long long ptbase = (long long)b * p.pt_stride;
  if (tid == 0) {
#pragma unroll
    for (int k = 0; k < T; ++k) mbar_init(mb0 + 8 * k, RS ? 256 : 512);
  }
  const int seq = max(0, ldg_pred_s32(p.cache_seqlens + b, true, L) - L);   // past tokens
  const int qh = hp * 16 + h * 8 + g;
  uint2 qx[2][4];   // Q rows (token 2 mt + rh, head qh), d = 16 cg + 4 tig .. +3
#pragma unroll
  for (int rh = 0; rh < 2; ++rh)
#pragma unroll
    for (int cg = 0; cg < 4; ++cg)
      qx[rh][cg] = ldg_pred_u2(p.qkv + (tokb + 2 * mt + rh) * p.qkv_stride + (long long)qh * HD + 16 * cg + 4 * tig, !RS || tid >= 256);
  constexpr int NS = (CL || RS) ? 1 : 0;   // the stream that builds the new block
  const int nt_ = tid & 255, ni = nt_ >> 5, nhh = (nt_ >> 4) & 1, nq4 = nt_ & 15;
  const bool nth = newb && (tid >> 8) == NS;
  const int kvg = hp * 2 + nhh;
  const uint2 kraw = ldg_pred_u2(p.qkv + (tokb + ni) * p.qkv_stride + (long long)(hq + kvg) * HD + nq4 * 4, nth);
  const uint2 vraw = ldg_pred_u2(p.qkv + (tokb + ni) * p.qkv_stride + (long long)(hq + p.hkv + kvg) * HD + nq4 * 4, nth);
  const long long crow = ldg_pred_s64(p.cache_loc + tokb + ni, nth);
  if (!CL && tid == 32) {   // this part's owner slots (P sources x 128 / P rows) -> L2
    const float* ob = p.xs + (long long)((hp * B + b) * P + part) * (128 * WH_SL);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ob), "r"((128 * 64 + 128 * 2) * 4) : "memory");
  }
  bar_sync(15, 512);   // mbarrier inits visible before any arrive
  const long long lo = max(0LL, (long long)seq - p.window + 1);
  const int npa = (int)((long long)seq - lo);   // past tokens inside the window
  const int u0 = min(ta * 64, npa), u1 = last ? npa : min(tb * 64, npa);
  const int npast = u1 - u0;
  const long long pos0 = lo + u0;
  const int tk = tid >> 3, ch = tid & 7;   // copy role: token tk of every tile, 16-B chunk ch of its K and V rows
  int ent[T];
#pragma unroll
  for (int k = 0; k < T; ++k)
    ent[k] = ldg_pred_s32(p.page_table + ptbase + pos0 + 64 * k + tk, 64 * k + tk < npast && (!RS || tid < 256), 0);
  int entb[RS ? T : 1];   // RS: the issuer's second token (tk + 32) of every tile
  if (RS) {
#pragma unroll
    for (int k = 0; k < T; ++k)
      entb[k] = ldg_pred_s32(p.page_table + ptbase + pos0 + 64 * k + tk + 32, tid < 256 && 64 * k + tk + 32 < npast, 0);
  }
  u32 qa[2][4];
  WGS ws;
  WGC wc;
  const u32 vt0 = smem_u32(vtb) + wgi * 2 * VTBUF;
  auto rope_table = [&](int t) {   // rtab[t] = (cos, sin) of token t >> 5 at frequency t & 31
    const long long pos = ldg_pred_s64(p.positions + tokb + (t >> 5), true);
    const float* cs = p.cos_sin + pos * HD + (t & 31);
    rtab[t] = make_float2(__ldg(cs), __ldg(cs + HD / 2));
  };
  auto qprep = [&]() {
    if (tid < 256) rope_table(tid);
    bar_sync(14, 512);   // RoPE table visible
    ws8_qfrag<true>(qa, qx, rtab, mt, tig, p.qk_norm_eps);
    wg_setup<2>(ws, wc, rb, vt0, h, mt, lane);
    fence_async();
  };
  if (RS) {
    if (tid < 256) {   // issuer warps 0-7: every tile's copies at once, then this head's Q fragments from warps 8-15
      wg_setup<2>(ws, wc, rb, vt0, h, mt, lane);
      fence_async();
      const unsigned char* kb = p.k_cache + hp * 128 + ch * 16;
      const unsigned char* vb = p.v_cache + hp * 128 + ch * 16;
      const u32 dofs = rb + tk * 128 + ((ch ^ (tk & 7)) << 4), dofs2 = rb + (tk + 32) * 128 + ((ch ^ (tk & 7)) << 4);
#pragma unroll
      for (int k = 0; k < T; ++k) {
        if (64 * k < npast) {
          {
            const int u = 64 * k + tk;
            const bool ok = u < npast;
            const long long off = ok ? (long long)ent[k] * rowbytes : 0LL;
            cp16(dofs + k * STG, kb + off, ok ? 16 : 0);
            cp16(dofs + k * STG + 8192, vb + off, ok ? 16 : 0);
          }
          {
            const int u = 64 * k + tk + 32;
            const bool ok = u < npast;
            const long long off = ok ? (long long)entb[k] * rowbytes : 0LL;
            cp16(dofs2 + k * STG, kb + off, ok ? 16 : 0);
            cp16(dofs2 + k * STG + 8192, vb + off, ok ? 16 : 0);
          }
        }
        mbar_cp_arrive(mb0 + 8 * k);
      }
      bar_sync(13, 512);
      const uint4* qsrc = (const uint4*)xch + (h * 4 + mt) * 64 + lane;
      const uint4 a0 = qsrc[0], a1 = qsrc[32];
      qa[0][0] = a0.x; qa[0][1] = a0.y; qa[0][2] = a0.z; qa[0][3] = a0.w;
      qa[1][0] = a1.x; qa[1][1] = a1.y; qa[1][2] = a1.z; qa[1][3] = a1.w;
      bar_sync(12, 256);   // the stream-0 swap area overlaps the Q exchange: every issuer reads before any writes
    } else {   // Q-prep warps 8-15: RoPE table, Q fragments of my head -> smem for the issuer warpgroup
      rope_table(tid - 256);
      bar_sync(14, 256);
      ws8_qfrag<true>(qa, qx, rtab, mt, tig, p.qk_norm_eps);
      uint4* qdst = (uint4*)xch + (h * 4 + mt) * 64 + lane;
      qdst[0] = make_uint4(qa[0][0], qa[0][1], qa[0][2], qa[0][3]);
      qdst[32] = make_uint4(qa[1][0], qa[1][1], qa[1][2], qa[1][3]);
      bar_arrive(13, 512);
      wg_setup<2>(ws, wc, rb, vt0, h, mt, lane);
      fence_async();
    }
  }
  if (!RS && !R8S) qprep();
  if (!RS) {
    const unsigned char* kb = p.k_cache + hp * 128 + ch * 16;
    const unsigned char* vb = p.v_cache + hp * 128 + ch * 16;
    const u32 dofs = rb + tk * 128 + ((ch ^ (tk & 7)) << 4);
#pragma unroll
    for (int k = 0; k < T; ++k) {
      if (R8S && k == (R8S < T ? R8S : T - 1)) qprep();   // after the first tiles are in flight
      if (64 * k < npast) {
        const int u = 64 * k + tk;
        const bool ok = u < npast;
        const long long off = ok ? (long long)ent[k] * rowbytes : 0LL;
        cp16(dofs + k * STG, kb + off, ok ? 16 : 0);
        cp16(dofs + k * STG + 8192, vb + off, ok ? 16 : 0);
      }
      mbar_cp_arrive(mb0 + 8 * k);
    }
  }
  const float sc = p.sm_scale_log2;
  u32 vpar = 0;   // V^T buffer parity (double buffer: the in-tile barrier orders reuse two tiles later)
  if (newb && s == NS) {   // the new block: norm + RoPE K, write K/V to the cache, attend it from smem
    unsigned char* nt = stg + T * STG;
    for (int i = nt_; i < 896; i += 256) {   // rows 8..63 of K and V: zero
      const int hv = i >= 448 ? 1 : 0;
      ((uint4*)(nt + hv * 8192 + 1024))[i - hv * 448] = make_uint4(0, 0, 0, 0);
    }
    float k0 = bf2f(kraw.x & 0xffff), k1 = bf2f(kraw.x >> 16), k2 = bf2f(kraw.y & 0xffff), k3 = bf2f(kraw.y >> 16);
    float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rs = rsqrtf(ss * (1.0f / HD) + p.qk_norm_eps);
    k0 = bf16_round(k0 * rs); k1 = bf16_round(k1 * rs); k2 = bf16_round(k2 * rs); k3 = bf16_round(k3 * rs);
    {
      const float2 t0 = rtab[ni * 32 + nq4 * 2], t1 = rtab[ni * 32 + nq4 * 2 + 1];
      const float e0 = k0 * t0.x - k1 * t0.y, o0 = k0 * t0.y + k1 * t0.x;
      const float e1 = k2 * t1.x - k3 * t1.y, o1 = k2 * t1.y + k3 * t1.x;
      k0 = bf16_round(e0); k1 = bf16_round(o0); k2 = bf16_round(e1); k3 = bf16_round(o1);
    }
    const u32 kq = e4m3x4_torch(k0, k1, k2, k3);
    const u32 vq = e4m3x4_torch(bf2f(vraw.x & 0xffff), bf2f(vraw.x >> 16), bf2f(vraw.y & 0xffff), bf2f(vraw.y >> 16));
    *(u32*)(p.k_cache + crow * rowbytes + kvg * HD + nq4 * 4) = kq;
    *(u32*)(p.v_cache + crow * rowbytes + kvg * HD + nq4 * 4) = vq;
    const int nc = nhh * 4 + (nq4 >> 2), wi = (nq4 & 3) * 4;
    *(u32*)(nt + ni * 128 + ((nc ^ ni) << 4) + wi) = kq;
    *(u32*)(nt + 8192 + ni * 128 + ((nc ^ ni) << 4) + wi) = vq;
    fence_async();
    bar_sync(5, 256);   // the new tile (generic stores) visible to this stream and the async proxy
    int lo2[2], hi2[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) { lo2[rh] = 0; hi2[rh] = 2 * mt + rh + 1; }   // causal inside the block
    w8_tile<N32 ? 1 : 2>(ws, wc, qa, (u32)(T * STG), 0u, tig, 1 + wgi, true, lo2, hi2, sc);
    vpar = 1;
  }
#pragma unroll 1
  for (int k = s; k < T; k += 2) {   // stream s takes every other tile
    const int tok0 = 64 * k;
    if (tok0 >= npast) break;
    mbar_wait(mb0 + 8 * k, 0u);
    int lo2[2], hi2[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      hi2[rh] = npast - tok0;
      lo2[rh] = (int)max(-1LL, (long long)seq + 2 * mt + rh - p.window + 1 - (pos0 + tok0));
    }
    const bool need_mask = (tok0 + 64 > npast) || (pos0 + tok0 < (long long)seq + (L - 1) - p.window + 1);
    w8_tile<2>(ws, wc, qa, (u32)(k * STG), vpar * VTBUF, tig, 1 + wgi, need_mask, lo2, hi2, sc);
    vpar ^= 1u;
  }
  // ---- the two streams of head h swap half their rows and merge: each thread keeps one token row ----
  const bool s1 = s != 0;
  float lq[2];   // the row sums of this stream, reduced over the quad as FA3 does at the end
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    lq[rh] = ws.l[rh] + __shfl_xor_sync(0xffffffffu, ws.l[rh], 2);
    lq[rh] += __shfl_xor_sync(0xffffffffu, lq[rh], 1);
  }
  {
    float4* xo = xch + (h * 2 + s) * 5 * 128 + tl;
#pragma unroll
    for (int k = 0; k < 4; ++k)   // outgoing half rh = 1 - s: O chunk k (d = 16 k + 4 tig .. +3)
      xo[k * 128] = s1 ? make_float4(ws.o[8 * k], ws.o[8 * k + 4], ws.o[8 * k + 1], ws.o[8 * k + 5])
                       : make_float4(ws.o[8 * k + 2], ws.o[8 * k + 6], ws.o[8 * k + 3], ws.o[8 * k + 7]);
    xo[4 * 128] = s1 ? make_float4(ws.m[0], lq[0], 0.f, 0.f) : make_float4(ws.m[1], lq[1], 0.f, 0.f);
  }
  bar_sync(6 + h, 256);
  float4 A[4];
  float M, Ls;
  {
    const float4* xi = xch + (h * 2 + (1 - s)) * 5 * 128 + tl;
    const float4 ml = xi[4 * 128];
    const float m0 = s1 ? ws.m[1] : ws.m[0], l0 = s1 ? lq[1] : lq[0];
    const float mn = fmaxf(m0, ml.x);
    const float ms = mn == NEG_INF ? 0.f : mn;
    const float a = ex2(m0 - ms), bb = ex2(ml.x - ms);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float4 x = xi[k * 128];
      const float4 y = s1 ? make_float4(ws.o[8 * k + 2], ws.o[8 * k + 6], ws.o[8 * k + 3], ws.o[8 * k + 7])
                          : make_float4(ws.o[8 * k], ws.o[8 * k + 4], ws.o[8 * k + 1], ws.o[8 * k + 5]);
      A[k] = make_float4(y.x * a + x.x * bb, y.y * a + x.y * bb, y.z * a + x.z * bb, y.w * a + x.w * bb);
    }
    Ls = l0 * a + ml.y * bb;
    M = mn;
  }
  if constexpr (CL > 0) {   // ---- cluster combine: every CTA stages its rows, owners pull their rows from all peers ----
    const int j = 2 * mt + s, R = h * 64 + j * 8 + g;
    const int o0 = (part * 128) / P, o1 = ((part + 1) * 128) / P, items = (o1 - o0) * 16, itemsR = (items + 31) & ~31;
    const bool vit = tid < items;
    const int orr = vit ? (tid >> 4) : 0, oc4 = tid & 15, orow = o0 + orr;   // my owner item: row orow, d 4 oc4 .. +3
    const int ohq = hp * 16 + (orow >> 6) * 8 + (orow & 7), oj = (orow >> 3) & 7;   // its q-head and token
    static_assert(P * RO >= 128, "the receive area holds the 128 staged rows");
    {   // stage my merged row R (normalized O, then m and l) at 272 B per row; release it to the cluster
      const float inv = muse_verify::fa3_inv_sum(Ls);   // FP32 O / l, as FA3's split partials
      float* my = (float*)((unsigned char*)recv + R * 272) + 16 * tig;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        *(float4*)(my + 4 * k) = make_float4(muse_verify::fa3_scale(A[k].x, inv), muse_verify::fa3_scale(A[k].y, inv),
                                             muse_verify::fa3_scale(A[k].z, inv), muse_verify::fa3_scale(A[k].w, inv));
      if (tig == 0) *(float2*)((unsigned char*)recv + R * 272 + 256) = make_float2(M, Ls);
      asm volatile("fence.release.sync_restrict::shared::cta.cluster;\n" ::: "memory");   // my shared::cta writes only
      asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    }
    const uint2 gq = ldg_pred_u2(p.qkv + (tokb + oj) * p.qkv_stride + (long long)(hq + 2 * p.hkv) * HD + (long long)ohq * HD + 4 * oc4, vit);
    cl_wait();   // acquire: every peer's staged rows
    if (tid < itemsR) {
      float4 xo[P];
      float2 mlv[P];
      const u32 pbase = smem_u32(recv) + (u32)(orow * 272);
#pragma unroll
      for (int q2 = 0; q2 < P; ++q2) {   // all 2 P loads in flight
        const u32 ra = mapa(pbase, (u32)q2);
        asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(xo[q2].x), "=f"(xo[q2].y), "=f"(xo[q2].z), "=f"(xo[q2].w) : "r"(ra + 4 * (16 * (oc4 & 3) + 4 * (oc4 >> 2))) : "memory");
        asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(mlv[q2].x), "=f"(mlv[q2].y) : "r"(ra + 256) : "memory");
      }
      float Mx = NEG_INF;
#pragma unroll
      for (int q2 = 0; q2 < P; ++q2) Mx = fmaxf(Mx, mlv[q2].x);
      const float ms = Mx == NEG_INF ? 0.f : Mx;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      float ls = 0.f;
#pragma unroll
      for (int q2 = 0; q2 < P; ++q2) {   // O / l rows: the weight carries l
        const float w = ex2(mlv[q2].x - ms) * mlv[q2].y;
        const float4 x = xo[q2];
        acc.x += w * x.x; acc.y += w * x.y; acc.z += w * x.z; acc.w += w * x.w;
        ls += w;
      }
      cl_arrive_relaxed();   // my DSMEM reads are done (warp-uniform: itemsR % 32 == 0)
      const float inv = muse_verify::fa3_inv_sum(ls);
      const float x0 = muse_verify::fa3_out(acc.x, inv), x1 = muse_verify::fa3_out(acc.y, inv);
      const float x2 = muse_verify::fa3_out(acc.z, inv), x3 = muse_verify::fa3_out(acc.w, inv);
      const float rs = muse_verify::rms_rstd(muse_verify::row_sum_sq_x16(x0, x1, x2, x3, p.norm_wide), p.o_norm_eps);
      if (vit) {
        const float s0 = sigmoid_bf16(gq.x & 0xffff), s1_ = sigmoid_bf16(gq.x >> 16);
        const float s2 = sigmoid_bf16(gq.y & 0xffff), s3 = sigmoid_bf16(gq.y >> 16);
        *(uint2*)(p.out + (tokb + oj) * (long long)(hq * HD) + (long long)ohq * HD + 4 * oc4) =
            make_uint2(bf16x2(muse_verify::norm_gate_out(x0, rs, s0), muse_verify::norm_gate_out(x1, rs, s1_)),
                       bf16x2(muse_verify::norm_gate_out(x2, rs, s2), muse_verify::norm_gate_out(x3, rs, s3)));
      }
    } else {
      cl_arrive_relaxed();
    }
    cl_wait();   // nobody exits while a peer may still read its staged rows
    return;
  }
  // ---- global path: each token's rows belong to one owner part; the others publish into its slots ----
  const int j = 2 * mt + s, r = j * 16 + h * 8 + g, o = (j * P) >> 3, rr = r & (RPO - 1);
  const long long rq = (long long)(hp * B + b) * P;   // (request, head pair) row of the slot grid
  if (o != part) {   // warp-uniform. Region of owner o: data [P][RPO][64 floats] | (m, l) [P][RPO][2] at +8192
    static_assert(WH_SL >= HD + 2, "a region holds 128 rows of O / l and their (m, l)");
    float* rg = p.xs + (rq + o) * (128 * WH_SL);
    float* sd = rg + (part * RPO + rr) * 64 + 16 * tig;
    const float inv = muse_verify::fa3_inv_sum(Ls);   // FP32 O / l, as FA3's split partials
#pragma unroll
    for (int k = 0; k < 4; ++k)
      *(float4*)(sd + 4 * k) = make_float4(muse_verify::fa3_scale(A[k].x, inv), muse_verify::fa3_scale(A[k].y, inv),
                                           muse_verify::fa3_scale(A[k].z, inv), muse_verify::fa3_scale(A[k].w, inv));
    if (tig == 0)   // one 8-B store per row (the warp's 8 rows = 64 contiguous B)
      asm volatile("st.global.v2.f32 [%0], {%1,%2};" :: "l"(rg + 128 * 64 + (part * RPO + rr) * 2), "f"(M), "f"(Ls) : "memory");
    return;
  }
  uint2 gr[4];   // the gate of my row, issued before the poll
  const u16* gsrc = p.qkv + (tokb + j) * p.qkv_stride + (long long)(hq + 2 * p.hkv) * HD + (long long)qh * HD + 4 * tig;
#pragma unroll
  for (int k = 0; k < 4; ++k) gr[k] = ldg_pred_u2(gsrc + 16 * k, true);
  const float* rgo = p.xs + (rq + part) * (128 * WH_SL);   // my region
  const float* sb = rgo + rr * 64 + 16 * tig;              // + src * RPO * 64
  const float SENT = __uint_as_float(0xffffffffu);
  u32 pend = ((1u << P) - 1u) & ~(1u << part);   // per thread: sources not folded yet
  const float* prb = rgo + 8192 + (rr - g + 7) * 2 + 1 + lane * (RPO * 2);   // probe word (l) of source `lane`
  // Fold a source's slot row once every word of it has landed (no sentinel left).
  auto fold = [&](const float4 (&x)[4], float2 ml) {
    const float mn = fmaxf(M, ml.x);
    const float ms = mn == NEG_INF ? 0.f : mn;
    const float a = ex2(M - ms), bb = ex2(ml.x - ms);
    const float bl = bb * ml.y;   // x = O / l: the weight carries l
#pragma unroll
    for (int k = 0; k < 4; ++k)
      A[k] = make_float4(A[k].x * a + x[k].x * bl, A[k].y * a + x[k].y * bl, A[k].z * a + x[k].z * bl, A[k].w * a + x[k].w * bl);
    Ls = Ls * a + ml.y * bb;
    M = mn;
  };
  auto load_row = [&](int q, float4 (&x)[4], float2& ml) {   // my 16 columns of source q's row, and its (m, l)
    const float* src = sb + q * (RPO * 64);
#pragma unroll
    for (int k = 0; k < 4; ++k) x[k] = wh_ldr4(src + 4 * k);
    ml = wh_ldr2(rgo + 8192 + (q * RPO + rr) * 2);
  };
  auto landed = [&](const float4 (&x)[4], float2 ml) {
    return wh_ok(ml.x) && wh_ok(ml.y) && wh_ok4(x[0]) && wh_ok4(x[1]) && wh_ok4(x[2]) && wh_ok4(x[3]);
  };
  auto reset_slot = [&](int q) {   // my source slot row of q -> sentinel, for the next call
    const uint4 S4 = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
    float* d = (float*)sb + q * (RPO * 64);
#pragma unroll
    for (int k = 0; k < 4; ++k) *(uint4*)(d + 4 * k) = S4;
    if (tig == 0) *(uint2*)((float*)rgo + 8192 + (q * RPO + rr) * 2) = make_uint2(0xffffffffu, 0xffffffffu);
  };
  float sg[16];
  if constexpr (P == 4) {   // one full-row poll batch in flight; sigmoids and slot resets off the tail
    constexpr int NSRC = P - 1;
    int qs[NSRC];
#pragma unroll
    for (int i = 0; i < NSRC; ++i) qs[i] = i < part ? i : i + 1;
    float4 xa[NSRC][4];
    float2 mla[NSRC];
    auto issue = [&](float4 (&x)[NSRC][4], float2 (&ml)[NSRC]) {
#pragma unroll
      for (int i = 0; i < NSRC; ++i) {
#pragma unroll
        for (int k = 0; k < 4; ++k) x[i][k] = make_float4(SENT, SENT, SENT, SENT);
        ml[i] = make_float2(SENT, SENT);
        if ((pend >> qs[i]) & 1u) load_row(qs[i], x[i], ml[i]);
      }
    };
    auto consume = [&](float4 (&x)[NSRC][4], float2 (&ml)[NSRC]) {
#pragma unroll
      for (int i = 0; i < NSRC; ++i) {
        if (((pend >> qs[i]) & 1u) && landed(x[i], ml[i])) {
          fold(x[i], ml[i]);
          pend &= ~(1u << qs[i]);
        }
      }
    };
    issue(xa, mla);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      sg[4 * k] = sigmoid_bf16(gr[k].x & 0xffff); sg[4 * k + 1] = sigmoid_bf16(gr[k].x >> 16);
      sg[4 * k + 2] = sigmoid_bf16(gr[k].y & 0xffff); sg[4 * k + 3] = sigmoid_bf16(gr[k].y >> 16);
    }
#pragma unroll 1
    while (true) {
      consume(xa, mla);
      if (!__any_sync(0xffffffffu, pend != 0u)) break;
      issue(xa, mla);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < NSRC; ++i) reset_slot(qs[i]);
  } else {
    bool first = true;
#pragma unroll 1
    while (__any_sync(0xffffffffu, pend != 0u)) {
      u32 todo = pend;
      if (first) {   // round 1: one probe word per source (lane q); rows only for the sources already landed
        bool pv = false;
        if ((pend >> lane) & 1u) pv = wh_ok(wh_ldr1(prb));
        todo &= __ballot_sync(0xffffffffu, pv);
      } else {
        __nanosleep(WH_NAP);   // later rounds: the full rows of every pending source, validated word by word
      }
      first = false;
#pragma unroll 1
      while (todo) {
        int qq[4];
        float4 x[4][4];
        float2 ml[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          qq[u] = todo ? __ffs(todo) - 1 : -1;
          todo &= todo - 1u;
          ml[u] = make_float2(SENT, SENT);
#pragma unroll
          for (int k = 0; k < 4; ++k) x[u][k] = make_float4(SENT, SENT, SENT, SENT);
          if (qq[u] >= 0) load_row(qq[u], x[u], ml[u]);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          if (qq[u] >= 0 && landed(x[u], ml[u])) {
            fold(x[u], ml[u]);
            pend &= ~(1u << qq[u]);
          }
        }
      }
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      sg[4 * k] = sigmoid_bf16(gr[k].x & 0xffff); sg[4 * k + 1] = sigmoid_bf16(gr[k].x >> 16);
      sg[4 * k + 2] = sigmoid_bf16(gr[k].y & 0xffff); sg[4 * k + 3] = sigmoid_bf16(gr[k].y >> 16);
    }
    u32 all = ((1u << P) - 1u) & ~(1u << part);
#pragma unroll 1
    while (all) {
      const int q = __ffs(all) - 1;
      all &= all - 1u;
      reset_slot(q);
    }
  }
  const float inv = muse_verify::fa3_inv_sum(Ls);
  float x[16];   // d = 16 k + 4 tig .. +3
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    x[4 * k] = muse_verify::fa3_out(A[k].x, inv); x[4 * k + 1] = muse_verify::fa3_out(A[k].y, inv);
    x[4 * k + 2] = muse_verify::fa3_out(A[k].z, inv); x[4 * k + 3] = muse_verify::fa3_out(A[k].w, inv);
  }
  const float rs = muse_verify::rms_rstd(muse_verify::row_sum_sq_x4(x, p.norm_wide), p.o_norm_eps);
  u16* op = p.out + (tokb + j) * (long long)(hq * HD) + (long long)qh * HD + 4 * tig;
#pragma unroll
  for (int k = 0; k < 4; ++k)
    *(uint2*)(op + 16 * k) = make_uint2(
        bf16x2(muse_verify::norm_gate_out(x[4 * k], rs, sg[4 * k]), muse_verify::norm_gate_out(x[4 * k + 1], rs, sg[4 * k + 1])),
        bf16x2(muse_verify::norm_gate_out(x[4 * k + 2], rs, sg[4 * k + 2]), muse_verify::norm_gate_out(x[4 * k + 3], rs, sg[4 * k + 3])));
}

template <int P>
__global__ void __launch_bounds__(512, 1) verify_sliding_global_kernel(const Params p) { verify_sliding<P, 0>(p); }
template <int C>
__global__ void __launch_bounds__(512, 1) verify_sliding_cluster_kernel(const Params p) { verify_sliding<C, C>(p); }

constexpr int kCluster = 6;   // cluster size per (request, head pair) for B <= 16

/// \brief Floats of the slot buffer for `max_batch` requests of `num_kv_heads` KV heads (global path).
inline int64_t slots_floats(int64_t max_batch, int64_t num_kv_heads) {
  const int64_t hp = num_kv_heads / 2;
  const int64_t regions = hp * (max_batch <= 16 ? max_batch * 8 : (max_batch * 4 > 128 ? max_batch * 4 : 128));
  return regions * 128 * WH_SL;
}

template <typename K>
void set_smem(K kernel, int smem) {
  CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
}

/// \brief Co-resident clusters of `verify_sliding_cluster_kernel<kCluster>` (a config-only query, memoized).
inline int max_active_clusters(int smem) {
  static int cached = -1;
  if (cached < 0) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(kCluster, 1, 1);
    cfg.blockDim = dim3(512, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute attr = {};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {kCluster, 1, 1};
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    int n = 0;
    const cudaError_t err = cudaOccupancyMaxActiveClusters(&n, verify_sliding_cluster_kernel<kCluster>, &cfg);
    cached = err == cudaSuccess ? n : 0;
    if (err != cudaSuccess) (void)cudaGetLastError();
  }
  return cached;
}

/// \brief Verify attention of one sliding-window layer: see the file comment.
void run(tvm::ffi::TensorView qkv,
         tvm::ffi::TensorView positions,
         tvm::ffi::TensorView cache_loc,
         tvm::ffi::TensorView cache_seqlens,
         tvm::ffi::TensorView k_cache,
         tvm::ffi::TensorView v_cache,
         tvm::ffi::TensorView page_table,
         tvm::ffi::TensorView cos_sin,
         tvm::ffi::TensorView slots,
         tvm::ffi::TensorView out,
         int64_t window,
         double sm_scale_log2,
         double qk_norm_eps,
         double o_norm_eps,
         bool allow_cluster) {
  using namespace host;
  auto B = SymbolicSize{"batch"};
  auto T = SymbolicSize{"tokens"};
  auto W = SymbolicSize{"qkv_width"};
  auto R = SymbolicSize{"cache_rows"};
  auto H = SymbolicSize{"num_kv_heads"};
  auto PW = SymbolicSize{"page_table_width"};
  auto PS = SymbolicSize{"page_table_stride"};
  auto MP = SymbolicSize{"max_position"};
  auto NS = SymbolicSize{"slot_floats"};
  auto O = SymbolicSize{"out_width"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({T, W}).with_dtype<bf16_t>().with_device(device).verify(qkv);
  TensorMatcher({T}).with_dtype<int64_t>().with_device(device).verify(positions).verify(cache_loc);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(cache_seqlens);
  TensorMatcher({R, H, 64}).with_dtype<fp8_e4m3_t>().with_device(device).verify(k_cache).verify(v_cache);
  TensorMatcher({B, PW}).with_strides({PS, 1}).with_dtype<int32_t>().with_device(device).verify(page_table);
  TensorMatcher({MP, 64}).with_dtype<fp32_t>().with_device(device).verify(cos_sin);
  TensorMatcher({NS}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(slots);   // float4 rows
  TensorMatcher({T, O}).with_dtype<bf16_t>().with_device(device).verify(out);
  const int64_t batch = B.unwrap(), hkv = H.unwrap(), hq = hkv * 8;
  CHECK_HOST(T.unwrap() == batch * 8) << "verify blocks of 8 tokens: tokens " << T.unwrap() << " batch " << batch;
  CHECK_HOST(hkv % 2 == 0 && hkv >= 2) << "KV heads come in pairs, got " << hkv;
  CHECK_HOST(W.unwrap() == hq * 64 + 2 * hkv * 64 + hq * 64) << "qkv width " << W.unwrap();
  CHECK_HOST(O.unwrap() == hq * 64) << "out width " << O.unwrap();
  CHECK_HOST(window == 2048) << "the kernel tiles a 2048-key window, got " << window;
  CHECK_HOST(batch >= 1 && batch <= 33) << "batch " << batch << " outside the kernel's 1..33";
  CHECK_HOST(NS.unwrap() >= slots_floats(batch, hkv)) << "slot buffer too small";
  const int hp = static_cast<int>(hkv / 2);
  const DLDevice dev = device.unwrap();
  const int num_sms = static_cast<int>(runtime::get_sm_count(dev.device_id));
  Params p;
  p.qkv = static_cast<const u16*>(qkv.data_ptr());
  p.positions = static_cast<const long long*>(positions.data_ptr());
  p.cache_loc = static_cast<const long long*>(cache_loc.data_ptr());
  p.cache_seqlens = static_cast<const int*>(cache_seqlens.data_ptr());
  p.k_cache = static_cast<unsigned char*>(k_cache.data_ptr());
  p.v_cache = static_cast<unsigned char*>(v_cache.data_ptr());
  p.page_table = static_cast<const int*>(page_table.data_ptr());
  p.cos_sin = static_cast<const float*>(cos_sin.data_ptr());
  p.out = static_cast<u16*>(out.data_ptr());
  p.xs = static_cast<float*>(slots.data_ptr());
  p.B = batch;
  p.pt_stride = PS.unwrap();
  p.window = window;
  p.hkv = hkv;
  p.hq = hq;
  p.qkv_stride = W.unwrap();
  p.sm_scale_log2 = static_cast<float>(sm_scale_log2);
  p.qk_norm_eps = static_cast<float>(qk_norm_eps);
  p.o_norm_eps = static_cast<float>(o_norm_eps);
  p.norm_wide = muse_verify::norm_gate_wide(batch * 8, hq, dev.device_id);
  constexpr int smem_c = smem_bytes(kCluster, kCluster), smem_8 = smem_bytes(8, 0), smem_4 = smem_bytes(4, 0);
  static bool attrs_set = false;
  if (!attrs_set) {
    set_smem(verify_sliding_cluster_kernel<kCluster>, smem_c);
    set_smem(verify_sliding_global_kernel<8>, smem_8);
    set_smem(verify_sliding_global_kernel<4>, smem_4);
    attrs_set = true;
  }
  if (allow_cluster && batch <= 16 && hp * batch * kCluster <= num_sms && max_active_clusters(smem_c) >= batch * hp) {
    LaunchKernel(dim3(static_cast<unsigned>(batch * kCluster), hp), 512, dev, smem_c)
        .enable_cluster(dim3(kCluster, 1, 1))(verify_sliding_cluster_kernel<kCluster>, p);
  } else if (batch <= 16 && hp * batch * 8 <= num_sms) {
    LaunchKernel(dim3(static_cast<unsigned>(batch * 8), hp), 512, dev, smem_8)(verify_sliding_global_kernel<8>, p);
  } else {
    CHECK_HOST(hp * batch * 4 <= num_sms) << "batch " << batch << " needs " << hp * batch * 4 << " co-resident CTAs";
    LaunchKernel(dim3(static_cast<unsigned>(batch * 4), hp), 512, dev, smem_4)(verify_sliding_global_kernel<4>, p);
  }
}

#undef HD
#undef NEG_INF
#undef WG_VTB
#undef WH_SL
#undef WH_NAP
#undef P_LOG2

}  // namespace muse_verify_sliding
}  // namespace sglang
