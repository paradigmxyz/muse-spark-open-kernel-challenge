# It reads the E4M3 queries, keys and values FA3 reads, but its arithmetic is not FA3's: see "Numerics" in the
# docstring.
"""Serving P8: Muse Spark's sliding-window attention (target verify) on the muse_attention_decode cluster kernels, on
FA3's operands and call contract.

The numerics differ from FA3's as stated below.

Numerics. Not FA3's, and not a reordering only: one step is at higher precision than stock and the rest runs in
another order. Q, K and V bytes are FA3's, widened exactly to FP16; S = Q K^T in FP32; per query row one maximum per
128-key chunk (the block's own 8 keys in the last chunk) where FA3 keeps a running maximum; P = exp2 in FP32 with
the approximate instruction, the class FA3's fast-math build uses; row sum in FP32 from the unrounded P; P rounded
to FP16 (11 significant bits) for P x V where FA3's FP8 path rounds it to E4M3 (4 significant bits); exact products,
FP32 accumulation; the 16 chunk partials merged in chunk order in FP32; O times an IEEE reciprocal of the row sum
where FA3 is built with fast math, rounded once to BF16. Measured on the older base at kernel level (serving record
p8): relative L2 against FA3 3.6e-3 median, 7.4e-3 maximum, 2.8e-2 where attention is flat, about FA3's own spread
across split counts. PQUANT = 1 is an experiment build and not a fallback: it rounds P to E4M3 on a 0 to 1 scale,
which is not known to be FA3's rounding and may be coarser than stock. The comments inside CUDA_SRC that call it
FA3's are stale; they stay so that the kernel text is byte for byte the measured one.
The verify route is limited to VERIFY_MAX_BATCH = 10 requests (SGLang's speculative graph buckets are 1 to 8, then every even number): the FP16 build
saves 3 to 6 us per layer through bucket 10, is level with FA3 at 12 (-0.4 to +0.6 us) and loses above (-0.4 at 14, -1.3 at 16, -8 at 32).
"""
import os
import threading

import torch

CUDA_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define MA_CLUSTER 1
#else
#define MA_CLUSTER 0
#endif
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define MA_STASYNC 1
#else
#define MA_STASYNC 0
#endif
#ifndef MA_PQUANT
#define MA_PQUANT 1   // 1: probabilities rounded to E4M3 before P x V (FA3's FP8 path); 0: FP16 probabilities
#endif

namespace ma {
constexpr int D = 64;
constexpr int G = 8;       // query heads per KV head
constexpr int L8 = 8;      // tokens per verify block
constexpr int R64 = G * L8;
constexpr int XC = 128;    // keys per CTA
constexpr int CS = 16;     // CTAs per cluster (16 x 128 = the 2,048-token window)
constexpr int QP = 36;     // FP16-pair stride of a query row in shared memory (conflict-free fragment loads)

struct Params {
  const uint8_t* q8;          // [T, HQ, 64] E4M3
  const uint8_t* kc;          // [slots, HKV, 64] E4M3
  const uint8_t* vc;
  const int* pt;              // [B, stride_pt] int32 slots of the layer's cache
  const int* seqk;            // [B] int32 cache length including the block
  const int* loc;             // [T] int32 slots of the block's tokens
  __nv_bfloat16* out;         // [T, HQ, 64]
  float* scratch;             // unclustered fallback only
  int* cnt;                   // unclustered fallback only
  int stride_pt, hq, hkv, window, L;
  float scale_log2;           // scaling x log2(e)
};

__device__ __forceinline__ uint32_t s2u(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t two) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xFFFFu), __NV_E4M3);
  return (uint32_t)h.x | ((uint32_t)h.y << 16);
}
__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
  __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(b & 0xFFu), __NV_E4M3);
  return __half2float(*reinterpret_cast<__half*>(&h));
}
// FA3's probability rounding: FP32 -> E4M3 (round to nearest even, saturating), back to FP32 (exact).
__device__ __forceinline__ float round_e4m3(float x) {
#if MA_PQUANT
  return e4m3_to_f32((uint32_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
#else
  return x;
#endif
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t swz(int row, int chunk) {
  return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4));
}
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void sts4(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void sts2(uint32_t a, uint32_t x, uint32_t y) {
  asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(a), "r"(x), "r"(y) : "memory");
}
__device__ __forceinline__ void cvt_store(uint32_t tile, int row, int c, uint4 raw) {
  const uint32_t w4[4] = {raw.x, raw.y, raw.z, raw.w};
  uint32_t hv[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    hv[2 * i] = e4m3x2_to_f16x2(w4[i] & 0xFFFFu);
    hv[2 * i + 1] = e4m3x2_to_f16x2(w4[i] >> 16);
  }
  sts4(tile + swz(row, 2 * c), hv[0], hv[1], hv[2], hv[3]);
  sts4(tile + swz(row, 2 * c + 1), hv[4], hv[5], hv[6], hv[7]);
}
__device__ __forceinline__ void comb2(float& mr, float& lr, float& x0, float& x1, float m, float l, float a0,
                                      float a1) {
  const float mn = fmaxf(mr, m);
  const float f1 = ex2f(mr - mn), f2 = ex2f(m - mn);
  lr = lr * f1 + l * f2;
  x0 = x0 * f1 + a0 * f2;
  x1 = x1 * f1 + a1 * f2;
  mr = mn;
}
// Lane owns dims 2 lane, 2 lane + 1 of row (token j, query head qh) of request b: O / l to BF16.
__device__ __forceinline__ void store_pair(const Params& P, float x0, float x1, float l, int b, int j, int qh) {
  const int lane = threadIdx.x & 31;
  const float inv = 1.f / l;
  *reinterpret_cast<__nv_bfloat162*>(P.out + ((size_t)(b * P.L + j) * P.hq + qh) * D + 2 * lane) =
      __floats2bfloat162_rn(x0 * inv, x1 * inv);
}

#if MA_CLUSTER
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
#if MA_STASYNC
__device__ __forceinline__ void st_async2(uint32_t a, float x, float y, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(a), "f"(x), "f"(y), "r"(mb) : "memory");
}
__device__ __forceinline__ void mbar_wait0(uint32_t mb) {
  uint32_t done = 0;
  while (!done) {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                 : "=r"(done) : "r"(mb) : "memory");
  }
}
#endif
#endif
constexpr bool PUSH = MA_CLUSTER && MA_STASYNC;   // device-pass value; the host pass sees 0 (no __CUDA_ARCH__)
__device__ int device_push_flag = PUSH ? 1 : 0;   // initialized by the device compilation: the truth for the host

// Loads of this CTA's keys: GI 16-byte chunks per thread and cache, zero past [k0, k1); NT threads.
template <int NT>
__device__ __forceinline__ void x_load(const Params& P, const int* ptab, int k0, int k1, int h, uint4* kr, uint4* vr) {
  constexpr int GI = XC * 4 / NT;
  const int tmax = max(k1 - 1, 0);
  int pv[GI];
#pragma unroll
  for (int i = 0; i < GI; ++i) pv[i] = __ldg(ptab + min(k0 + (((int)threadIdx.x + i * NT) >> 2), tmax));
#pragma unroll
  for (int i = 0; i < GI; ++i) {
    const int e = threadIdx.x + i * NT;
    const int c = e & 3;
    const long long off = ((long long)pv[i] * P.hkv + h) * D + c * 16;
    kr[i] = *reinterpret_cast<const uint4*>(P.kc + off);
    vr[i] = *reinterpret_cast<const uint4*>(P.vc + off);
  }
}
template <int NT>
__device__ __forceinline__ void x_store(uint32_t kbase, uint32_t vbase, int k0, int k1, const uint4* kr, const uint4* vr) {
  constexpr int GI = XC * 4 / NT;
#pragma unroll
  for (int i = 0; i < GI; ++i) {
    const int e = threadIdx.x + i * NT;
    const int n = e >> 2, c = e & 3;
    const bool ok = k0 + n < k1;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    cvt_store(kbase, n, c, ok ? kr[i] : z);
    cvt_store(vbase, n, c, ok ? vr[i] : z);
  }
}

// ==================================================================== verify: 8 tokens, 64 rows per KV head
struct VerSmem {
  uint8_t K[XC * 128];
  uint8_t V[XC * 128];
  uint8_t Kn[16 * 128];
  uint8_t Vn[16 * 128];
  uint32_t Qh[R64 * QP];
  float Racc[CS * 4 * D];
  float Rml[CS * 4 * 2];
  unsigned long long mbar;
  int ticket;
};

__global__ void __launch_bounds__(128) verify_kernel(const Params P) {
  extern __shared__ __align__(128) uint8_t smem[];
  VerSmem& S = *reinterpret_cast<VerSmem*>(smem);
  const uint32_t sb = s2u(smem);
  constexpr int NB = XC / 8;
  constexpr int RPR = R64 / CS;   // 4 rows merged per rank, one per warp
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int g4 = lane >> 2, t4 = lane & 3;
  const int rank = blockIdx.x % CS;
  const int grp = blockIdx.x / CS;
  const int h = grp % P.hkv;
  const int b = grp / P.hkv;
  const bool last_rank = rank == CS - 1;
  (void)S.ticket;

#if MA_CLUSTER && MA_STASYNC
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s2u(&S.mbar)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncwarp();
  cl_arrive_relaxed();
#endif

  // ------------------------------------------------------------------ loads
  const int seqk = P.seqk[b];             // length including the 8 tokens
  const int seq = seqk - L8;              // cached tokens before the block
  const int qr = tid >> 1, qd = (tid & 1) * 32;   // query row and first dim (32 dims per thread)
  const int qj = qr >> 3, qg = qr & 7;
  uint4 qraw[2];
  {
    const uint4* qp = reinterpret_cast<const uint4*>(P.q8 + ((size_t)(b * L8 + qj) * P.hq + h * G + qg) * D + qd);
    qraw[0] = qp[0];
    qraw[1] = qp[1];
  }
  const int ni = tid >> 4, nd = (tid & 15) * 4;   // new token and first dim (last rank)
  uint32_t kraw = 0u, vraw = 0u;
  if (last_rank) {
    const long long row = (long long)P.loc[b * L8 + ni];
    kraw = *reinterpret_cast<const uint32_t*>(P.kc + (row * P.hkv + h) * D + nd);
    vraw = *reinterpret_cast<const uint32_t*>(P.vc + (row * P.hkv + h) * D + nd);
  }
  const int lo = max(seq - (P.window - 1), 0);
  const int k0 = lo + rank * XC;
  const int k1 = min(k0 + XC, seq);
  const int* ptab = P.pt + (size_t)b * P.stride_pt;
  uint4 kr[4], vr[4];
  x_load<128>(P, ptab, k0, k1, h, kr, vr);
  // Queries: E4M3 pairs to FP16 pairs (exact), QP-strided rows.
  {
    const uint32_t u[8] = {qraw[0].x, qraw[0].y, qraw[0].z, qraw[0].w, qraw[1].x, qraw[1].y, qraw[1].z, qraw[1].w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      S.Qh[qr * QP + (qd >> 1) + 2 * i] = e4m3x2_to_f16x2(u[i] & 0xFFFFu);
      S.Qh[qr * QP + (qd >> 1) + 2 * i + 1] = e4m3x2_to_f16x2(u[i] >> 16);
    }
  }
  const uint32_t Knt = sb + offsetof(VerSmem, Kn), Vnt = sb + offsetof(VerSmem, Vn);
  if (last_rank) {
    const uint32_t off = swz(ni, nd >> 3) + (nd & 7) * 2, offz = swz(8 + ni, nd >> 3) + (nd & 7) * 2;
    sts2(Knt + off, e4m3x2_to_f16x2(kraw & 0xFFFFu), e4m3x2_to_f16x2(kraw >> 16));
    sts2(Vnt + off, e4m3x2_to_f16x2(vraw & 0xFFFFu), e4m3x2_to_f16x2(vraw >> 16));
    sts2(Knt + offz, 0u, 0u);
    sts2(Vnt + offz, 0u, 0u);
  }
  x_store<128>(sb + offsetof(VerSmem, K), sb + offsetof(VerSmem, V), k0, k1, kr, vr);
  __syncthreads();

  // ------------------------------------------------------------------ warp w: rows 16 w + g4 and + 8
  const float sc = P.scale_log2;
  const uint32_t Kt = sb + offsetof(VerSmem, K), Vt = sb + offsetof(VerSmem, V);
  const int r0 = 16 * w + g4, r1 = r0 + 8;
  const int j0 = 2 * w, j1 = 2 * w + 1;
  const int lo0 = max(seq + j0 - (P.window - 1), 0), lo1 = max(seq + j1 - (P.window - 1), 0);
  uint32_t qa[4][4];
#pragma unroll
  for (int kd = 0; kd < 4; ++kd) {
    qa[kd][0] = S.Qh[r0 * QP + kd * 8 + t4];
    qa[kd][1] = S.Qh[r1 * QP + kd * 8 + t4];
    qa[kd][2] = S.Qh[r0 * QP + kd * 8 + 4 + t4];
    qa[kd][3] = S.Qh[r1 * QP + kd * 8 + 4 + t4];
  }
  const int mi = lane >> 3, lr8 = lane & 7;
  float s[NB + 2][4];
#pragma unroll
  for (int jn = 0; jn < NB + 2; ++jn) {
    s[jn][0] = s[jn][1] = s[jn][2] = s[jn][3] = 0.f;
    if (jn >= NB && !last_rank) continue;
    const uint32_t kt = jn < NB ? Kt : Knt;
    const int key = (jn < NB ? jn : jn - NB) * 8 + lr8;
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b0, b1, b2, b3;
      ldsm4(kt + swz(key, kp * 4 + mi), b0, b1, b2, b3);
      mma16816(s[jn], qa[2 * kp][0], qa[2 * kp][1], qa[2 * kp][2], qa[2 * kp][3], b0, b1);
      mma16816(s[jn], qa[2 * kp + 1][0], qa[2 * kp + 1][1], qa[2 * kp + 1][2], qa[2 * kp + 1][3], b2, b3);
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int jn = 0; jn < NB + 2; ++jn) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      bool ok0, ok1;
      if (jn < NB) {
        const int t = k0 + jn * 8 + 2 * t4 + e;
        ok0 = t < k1 && t >= lo0;
        ok1 = t < k1 && t >= lo1;
      } else {
        const int i = (jn - NB) * 8 + 2 * t4 + e;
        ok0 = last_rank && i <= j0;
        ok1 = last_rank && i <= j1;
      }
      s[jn][e] = ok0 ? s[jn][e] * sc : -INFINITY;
      s[jn][2 + e] = ok1 ? s[jn][2 + e] * sc : -INFINITY;
      mx0 = fmaxf(mx0, s[jn][e]);
      mx1 = fmaxf(mx1, s[jn][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float m0 = fmaxf(mx0, -1e30f), m1 = fmaxf(mx1, -1e30f);
  float l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int jn = 0; jn < NB + 2; ++jn) {
    s[jn][0] = ex2f(s[jn][0] - m0); s[jn][1] = ex2f(s[jn][1] - m0);
    s[jn][2] = ex2f(s[jn][2] - m1); s[jn][3] = ex2f(s[jn][3] - m1);
    l0 += s[jn][0] + s[jn][1];
    l1 += s[jn][2] + s[jn][3];
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  float o[8][4];
#pragma unroll
  for (int jd = 0; jd < 8; ++jd) o[jd][0] = o[jd][1] = o[jd][2] = o[jd][3] = 0.f;
#pragma unroll
  for (int kk = 0; kk < NB / 2 + 1; ++kk) {
    if (kk == NB / 2 && !last_rank) continue;
    // FA3's P: E4M3-rounded probabilities (exact in FP16).
    const uint32_t a0 = pack_f16x2(round_e4m3(s[2 * kk][0]), round_e4m3(s[2 * kk][1]));
    const uint32_t a1 = pack_f16x2(round_e4m3(s[2 * kk][2]), round_e4m3(s[2 * kk][3]));
    const uint32_t a2 = pack_f16x2(round_e4m3(s[2 * kk + 1][0]), round_e4m3(s[2 * kk + 1][1]));
    const uint32_t a3 = pack_f16x2(round_e4m3(s[2 * kk + 1][2]), round_e4m3(s[2 * kk + 1][3]));
    const uint32_t vt = kk < NB / 2 ? Vt : Vnt;
    const int key = (kk < NB / 2 ? kk * 16 : 0) + (mi & 1) * 8 + lr8;
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      uint32_t b0, b1, b2, b3;
      ldsm4t(vt + swz(key, 2 * jp + (mi >> 1)), b0, b1, b2, b3);
      mma16816(o[2 * jp], a0, a1, a2, a3, b0, b1);
      mma16816(o[2 * jp + 1], a0, a1, a2, a3, b2, b3);
    }
  }

  // ------------------------------------------------------------------ merge
#if MA_CLUSTER && MA_STASYNC
  cl_wait();
  {
    const uint32_t q0 = (uint32_t)(r0 / RPR), q1 = (uint32_t)(r1 / RPR);
    const int s0 = r0 % RPR, s1 = r1 % RPR;
    const uint32_t mb0 = mapa(s2u(&S.mbar), q0), mb1 = mapa(s2u(&S.mbar), q1);
    const uint32_t d0a = mapa(s2u(&S.Racc[(rank * RPR + s0) * D]), q0);
    const uint32_t d1a = mapa(s2u(&S.Racc[(rank * RPR + s1) * D]), q1);
#pragma unroll
    for (int jd = 0; jd < 8; ++jd) {
      st_async2(d0a + 4u * (jd * 8 + 2 * t4), o[jd][0], o[jd][1], mb0);
      st_async2(d1a + 4u * (jd * 8 + 2 * t4), o[jd][2], o[jd][3], mb1);
    }
    if (t4 == 0) {
      st_async2(mapa(s2u(&S.Rml[(rank * RPR + s0) * 2]), q0), m0, l0, mb0);
      st_async2(mapa(s2u(&S.Rml[(rank * RPR + s1) * 2]), q1), m1, l1, mb1);
    }
  }
  if (tid == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(s2u(&S.mbar)), "r"((uint32_t)(CS * RPR * (D + 2) * 4)) : "memory");
  mbar_wait0(s2u(&S.mbar));
  {
    float mr = -1e30f, lr = 0.f, x0 = 0.f, x1 = 0.f;
#pragma unroll
    for (int s2 = 0; s2 < CS; ++s2) {
      const float2 av = *reinterpret_cast<const float2*>(&S.Racc[(s2 * RPR + w) * D + 2 * lane]);
      comb2(mr, lr, x0, x1, S.Rml[(s2 * RPR + w) * 2], S.Rml[(s2 * RPR + w) * 2 + 1], av.x, av.y);
    }
    const int R = rank * RPR + w;
    store_pair(P, x0, x1, lr, b, R >> 3, h * G + (R & 7));
  }
  cl_arrive_relaxed();
  cl_wait();
#else
  {
    float* mine = P.scratch + ((size_t)grp * CS + rank) * (R64 * (D + 2));
#pragma unroll
    for (int jd = 0; jd < 8; ++jd) {
      *reinterpret_cast<float2*>(mine + r0 * (D + 2) + 2 + jd * 8 + 2 * t4) = make_float2(o[jd][0], o[jd][1]);
      *reinterpret_cast<float2*>(mine + r1 * (D + 2) + 2 + jd * 8 + 2 * t4) = make_float2(o[jd][2], o[jd][3]);
    }
    if (t4 == 0) {
      *reinterpret_cast<float2*>(mine + r0 * (D + 2)) = make_float2(m0, l0);
      *reinterpret_cast<float2*>(mine + r1 * (D + 2)) = make_float2(m1, l1);
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) S.ticket = atomicAdd(P.cnt + grp, 1);
  __syncthreads();
  if (S.ticket != CS - 1) return;
  __threadfence();
  for (int row = w; row < R64; row += 4) {
    float mr = -1e30f, lr = 0.f, x0 = 0.f, x1 = 0.f;
    for (int s2 = 0; s2 < CS; ++s2) {
      const float* src = P.scratch + ((size_t)grp * CS + s2) * (R64 * (D + 2)) + row * (D + 2);
      comb2(mr, lr, x0, x1, __ldcg(src), __ldcg(src + 1), __ldcg(src + 2 + 2 * lane), __ldcg(src + 3 + 2 * lane));
    }
    store_pair(P, x0, x1, lr, b, row >> 3, h * G + (row & 7));
  }
  __syncthreads();
  if (tid == 0) P.cnt[grp] = 0;
#endif
}
}  // namespace ma

// Whether the kernels were compiled with the cluster merge (sm_90 device pass). Read once from the device image,
// outside any stream capture (ma_info runs first, at warm-up).
static int ma_device_push() {
  static bool ready = false;
  static int v = 0;
  if (!ready) {
    int t = 0;
    cudaError_t e = cudaMemcpyFromSymbol(&t, ma::device_push_flag, sizeof(int));
    if (e != cudaSuccess) return -(int)e;
    v = t;
    ready = true;
  }
  return v;
}

template <int KIND, typename K>
static int ma_launch_t(K kern, int smem, const ma::Params& P, int groups, int clustered, cudaStream_t stream) {
  static bool ready[2] = {false, false};   // one pair per KIND (template statics)
  if (!ready[clustered]) {
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int)e;
    if (clustered) {
      e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      if (e != cudaSuccess) return (int)e;
    }
    ready[clustered] = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(groups * ma::CS, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = ma::CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = clustered ? 1 : 0;
  return (int)cudaLaunchKernelEx(&cfg, kern, P);
}

extern "C" int ma_launch(int L, const void* q8, const void* kc, const void* vc, const void* pt, const void* seqk,
                         const void* loc, void* out, void* scratch, void* cnt, int stride_pt, int hq, int hkv,
                         int window, int batch, float scale_log2, int clustered, void* stream) {
  ma::Params P;
  P.q8 = (const uint8_t*)q8; P.kc = (const uint8_t*)kc; P.vc = (const uint8_t*)vc; P.pt = (const int*)pt;
  P.seqk = (const int*)seqk; P.loc = (const int*)loc; P.out = (__nv_bfloat16*)out;
  P.scratch = (float*)scratch; P.cnt = (int*)cnt;
  P.stride_pt = stride_pt; P.hq = hq; P.hkv = hkv; P.window = window; P.L = L; P.scale_log2 = scale_log2;
  const int groups = batch * hkv;
  cudaStream_t st = (cudaStream_t)stream;
  clustered = ma_device_push();   // the launch must match the compiled merge path, whatever the caller passed
  if (clustered < 0) return -clustered;
  if (L == 8) return ma_launch_t<1>(ma::verify_kernel, (int)sizeof(ma::VerSmem), P, groups, clustered, st);
  return 1002;
}

extern "C" int ma_info(int* v) {
  cudaFuncAttributes b = {};
  cudaError_t f = cudaFuncGetAttributes(&b, ma::verify_kernel);   // v[0..3], the decode kernel's, stay 0
  v[4] = (int)f; v[5] = b.numRegs; v[6] = (int)b.localSizeBytes; v[7] = (int)sizeof(ma::VerSmem);
  v[8] = ma_device_push();
  v[9] = MA_PQUANT;
  return (int)f;
}
"""

CPP_SRC = r"""
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <vector>
extern "C" int ma_launch(int, const void*, const void*, const void*, const void*, const void*, const void*, void*,
                         void*, void*, int, int, int, int, int, float, int, void*);
extern "C" int ma_info(int*);
int launch(int L, int64_t q8, int64_t kc, int64_t vc, int64_t pt, int64_t seqk, int64_t loc, int64_t out,
           int64_t scratch, int64_t cnt, int stride_pt, int hq, int hkv, int window, int batch, double scale_log2,
           int clustered, int64_t stream) {
  return ma_launch(L, (const void*)q8, (const void*)kc, (const void*)vc, (const void*)pt, (const void*)seqk,
                   (const void*)loc, (void*)out, (void*)scratch, (void*)cnt, stride_pt, hq, hkv, window, batch,
                   (float)scale_log2, clustered, (void*)stream);
}
std::vector<int> info() {
  std::vector<int> v(10, 0);
  ma_info(v.data());
  return v;
}
"""

LOG2E = 1.4426950408889634
_MOD = {}
_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_STATE = {}


PQUANT = 0   # FP16 probabilities in P x V. 1 is an experiment build only (E4M3 on a 0 to 1 scale: not known to be FA3's rounding, may be coarser than stock)
VERIFY_MAX_BATCH = 10


def _build(device, pquant=None):
    import hashlib
    pquant = PQUANT if pquant is None else int(pquant)
    if not hopper_supported(device):
        raise ValueError("Muse sliding attention requires CUDA capability 9.0")
    from torch.utils import cpp_extension as cext
    arch = "sm_90a"
    key = (os.getpid(), _key(device), pquant)
    with _LOCK:
        if key in _MOD:
            return _MOD[key]
        src = "#define MA_PQUANT %d" % pquant + chr(10) + CUDA_SRC
        sha = hashlib.sha256((src + CPP_SRC).encode()).hexdigest()[:12]
        name = f"muse_sliding_attn_{arch}_{sha}_d{torch.device(_key(device)).index}_p{os.getpid()}"
        gencode = ["-gencode=arch=compute_90a,code=sm_90a"]
        root = os.environ.get("MUSE_ATTN_BUILD_DIR") or os.path.join(cext.get_default_build_root(), f"pid{os.getpid()}")
        bdir = os.path.join(root, name)
        os.makedirs(bdir, exist_ok=True)
        mod = cext.load_inline(name=name, cpp_sources=[CPP_SRC], cuda_sources=[src], functions=["launch", "info"],
                               extra_cuda_cflags=["-O3", "-std=c++17", "--expt-relaxed-constexpr"] + gencode,
                               extra_cflags=["-O2", "-std=c++17"], build_directory=bdir, verbose=False,
                               no_implicit_headers=True, with_pytorch_error_handling=False)
        _MOD[key] = mod
        return mod


def _key(device):
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("Muse sliding attention requires a CUDA device")
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return f"cuda:{idx}"


def hopper_supported(device):
    """Only the measured Hopper ISA is supported; future architectures use stock."""
    try:
        return (torch.device(device).type == "cuda" and torch.version.hip is None
                and torch.cuda.is_available() and torch.cuda.get_device_capability(device) == (9, 0))
    except (RuntimeError, ValueError, AssertionError):
        return False


def _state_key(device, pquant):
    return (os.getpid(), _key(device), pquant)


def ready(device, pquant=None):
    """Query readiness only."""
    pquant = PQUANT if pquant is None else int(pquant)
    try:
        state = _STATE.get(_state_key(device, pquant), {})
    except (RuntimeError, ValueError, AssertionError):
        return False
    if state.get("fatal", False):
        raise RuntimeError("Muse sliding attention initialization failed during execution: " + state["error"])
    return state.get("ok", False)


def failure(device, pquant=None):
    """Why initialize() did not succeed on this device (the recorded error text), or None."""
    pquant = PQUANT if pquant is None else int(pquant)
    return _STATE.get(_state_key(device, pquant), {}).get("error")


def initialize(device, pquant=None):
    """Initialize on each rank/device before capture."""
    pquant = PQUANT if pquant is None else int(pquant)
    if pquant not in (0, 1) or not hopper_supported(device):
        return False
    dev = torch.device(_key(device))
    key = _state_key(dev, pquant)
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return ready(dev, pquant)
        with _STATE_LOCK:
            if key in _STATE:
                return ready(dev, pquant)
            try:
                mod = _build(dev, pquant)
            except Exception as exc:
                recoverable = isinstance(exc, FileNotFoundError) or (
                    isinstance(exc, RuntimeError) and str(exc).startswith("Error building extension ")
                )
                _STATE[key] = {"ok": False, "fatal": not recoverable, "error": repr(exc)[-1000:]}
                if recoverable:
                    return False
                raise
            try:
                info = list(mod.info())
                if len(info) != 10:
                    _STATE[key] = {"ok": False, "error": "unsupported initialization metadata"}
                    return False
                if info[0] != 0 or info[4] != 0:
                    raise RuntimeError("Muse sliding attention CUDA resource query failed: " + repr(info))
                if info[8] < 0:
                    raise RuntimeError("Muse sliding attention CUDA symbol query failed: " + repr(info))
                if info[8] != 1 or info[9] != pquant:
                    _STATE[key] = {"ok": False, "error": "unsupported initialization metadata"}
                    return False
                st = {"ok": False, "info": info, "mod": mod, "clustered": True}
                _warm_up(dev, pquant, st)
                torch.cuda.synchronize(dev)
                st["ok"] = True
                _STATE[key] = st
            except Exception as exc:
                _STATE[key] = {"ok": False, "fatal": True, "error": repr(exc)[-1000:]}
                raise
    return ready(dev, pquant)


def _warm_up(device, pquant, st):
    dev = torch.device(_key(device))
    cache = torch.zeros((2, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
    page_table = torch.zeros((1, 16), dtype=torch.int32, device=dev)
    for q_len in (8,):
        q8 = torch.zeros((q_len, 16, 64), dtype=torch.float8_e4m3fn, device=dev)
        seqk = torch.full((1,), q_len + 1, dtype=torch.int32, device=dev)
        loc = torch.ones((q_len,), dtype=torch.int32, device=dev)
        _attention(st, q8, cache, cache, page_table, seqk, loc, q_len, 2048, 0.125)


_COUNTERS = {}


def _counters(n, device):
    key = str(device)
    buf = _COUNTERS.get(key)
    if buf is None or buf.numel() < n:
        buf = _COUNTERS[key] = torch.zeros(max(n, 4096), dtype=torch.int32, device=device)
    return buf


def sliding_attention(q8, k_cache, v_cache, page_table, cache_seqlens, loc, q_len, window, scaling, out=None,
                      pquant=None):
    """Sliding-window attention of one 8-token verify block per request (q_len 8)."""
    pquant = PQUANT if pquant is None else int(pquant)
    if not ready(q8.device, pquant):
        raise RuntimeError("Muse sliding attention was not initialized outside capture")
    if q8.dim() != 3 or k_cache.dim() != 3:
        raise ValueError("Muse sliding attention requires rank-three query and key tensors")
    if not _layout_supported(q_len, q8.shape[1], k_cache.shape[1], 64,
                             page_table, cache_seqlens, loc, q8, k_cache, v_cache) or window != 2048:
        raise ValueError("Muse sliding attention layout or window is unsupported")
    if out is not None and (out.shape != q8.shape or out.dtype != torch.bfloat16
                            or out.device != q8.device or not out.is_contiguous()):
        raise ValueError("Muse sliding attention output must be contiguous BF16 on the input device")
    return _attention(_STATE[_state_key(q8.device, pquant)], q8, k_cache, v_cache,
                      page_table, cache_seqlens, loc, q_len, window, scaling, out)


def _attention(st, q8, k_cache, v_cache, page_table, cache_seqlens, loc, q_len, window, scaling, out=None):
    device = q8.device
    tokens, hq, d = q8.shape
    batch = cache_seqlens.shape[0]
    hkv = k_cache.shape[1]
    if tokens != batch * q_len or page_table.shape[0] != batch or loc.shape[0] != tokens:
        raise ValueError("muse sliding attention: tokens, page table rows and loc must match the batch")
    clustered = 1 if st["clustered"] else 0
    if out is None:
        out = torch.empty((tokens, hq, d), dtype=torch.bfloat16, device=device)
    groups = batch * hkv
    if clustered:
        scratch = cnt = out
    else:
        rows = 8 * q_len
        scratch = torch.empty((groups * 16 * rows * (d + 2),), dtype=torch.float32, device=device)
        cnt = _counters(groups, device)
    loc32 = loc if loc.dtype == torch.int32 else loc.to(torch.int32)
    with torch.cuda.device(device):
        rc = st["mod"].launch(
            q_len, q8.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), page_table.data_ptr(),
            cache_seqlens.data_ptr(), loc32.data_ptr(), out.data_ptr(), scratch.data_ptr(), cnt.data_ptr(),
            page_table.stride(0), hq, hkv, window, batch, scaling * LOG2E, clustered,
            torch.cuda.current_stream(device).cuda_stream)
    if rc != 0:
        raise RuntimeError(f"muse sliding attention launch failed: {rc}")
    return out


def supported(q_len, hq, hkv, head_dim, page_table, cache_seqlens, loc, q8, k_cache, v_cache):
    """The static conditions of the route (shapes and dtypes only; no tensor values are read)."""
    return (_layout_supported(q_len, hq, hkv, head_dim, page_table, cache_seqlens, loc, q8, k_cache, v_cache)
            and cache_seqlens.shape[0] <= VERIFY_MAX_BATCH)


def _layout_supported(q_len, hq, hkv, head_dim, page_table, cache_seqlens, loc, q8, k_cache, v_cache):
    if not (q_len == 8 and head_dim == 64 and hkv > 0 and hq == 8 * hkv
            and q8.dim() == 3 and k_cache.dim() == 3 and v_cache.dim() == 3
            and page_table.dim() == 2 and cache_seqlens.dim() == 1 and loc.dim() == 1):
        return False
    dev = q8.device
    batch = cache_seqlens.shape[0]
    return (dev.type == "cuda" and batch > 0 and q8.shape == (batch * q_len, hq, head_dim)
            and all(t.device == dev for t in (k_cache, v_cache, page_table, cache_seqlens, loc))
            and all(t.dtype == torch.float8_e4m3fn and t.is_contiguous() for t in (q8, k_cache, v_cache))
            and 0 < k_cache.shape[0] <= 2147483647 and k_cache.shape[1:] == (hkv, head_dim)
            and v_cache.shape == k_cache.shape
            and page_table.dtype == torch.int32 and page_table.shape[0] == batch
            and page_table.shape[1] > 0 and page_table.stride(1) == 1
            and page_table.stride(0) >= page_table.shape[1]
            and cache_seqlens.dtype == torch.int32 and cache_seqlens.stride(0) == 1
            and loc.shape[0] == q8.shape[0] and loc.stride(0) == 1
            and loc.dtype in (torch.int32, torch.int64))
