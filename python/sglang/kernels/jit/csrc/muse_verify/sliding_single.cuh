// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 SGLang Team. All Rights Reserved.
// Credits and sources: see the notes in muse_verify/common.cuh.
// Sliding-window layers, one request: 64 CTAs in 16-CTA clusters, two token halves per KV head.

#pragma once

#include "common.cuh"

namespace sglang {
namespace muse_verify {

// Per source CTA, to each owner: 2 rows x 64 FP32 dims at rib * 256, then references at 512 + rib * 4
constexpr int kPushBlock = 544;
constexpr int kPushBytes = 528;
constexpr float kNoReference = -1.0e30f;

__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float2 e4m3x2_dec(uint32_t two) {
  __half2_raw const h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xFFFFu), __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
__device__ __forceinline__ unsigned long long single_desc(uint32_t saddr) {
  return (unsigned long long)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) | (1ull << 62);
}

// S = Q K^T over a 128-key tile, q in registers, FP32 accumulate.
template <bool kAccumulate>
__device__ __forceinline__ void wgmma_qk128(float (&d)[64], const uint32_t (&a)[4], unsigned long long db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3\n"
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
      " {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(kAccumulate ? 1 : 0));
}
// O += V^T P^T, V^T in registers, P in shared memory.
__device__ __forceinline__ void wgmma_vp(float (&d)[32], const uint32_t (&a)[4], unsigned long long db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3\n"
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}

struct VP2Smem {
  uint8_t kt[128 * 128];
  uint8_t vt[128 * 128];
  uint8_t pt[64 * 128];

  uint8_t mrb[16 * kPushBlock];
  float2 tab[256];
  float kdec[8 * 65];
  float qdec[4 * 65];
  float vdec[8 * 64];
  float pp[4 * 8];
  uint8_t qs[64 * 160];
  alignas(16) uint32_t nks[128 * 8];
  alignas(8) unsigned long long mbm;
};

__global__ void __launch_bounds__(256, 1) single_kernel(const __grid_constant__ Params par) {
  // Request b = blockIdx.y: grid (64, batch), clusters run along x, so every per-request
  const int b = blockIdx.y;
  const __nv_bfloat16* __restrict__ const qkv = par.qkv + (long long)b * kBlockLen * kQkvWidth;
  const int* __restrict__ const page_table = par.page_table + (long long)b * par.page_stride;
  const int64_t* __restrict__ const cache_loc = par.cache_loc + (long long)b * kBlockLen;
  uint8_t* __restrict__ const k_cache = par.k_cache;
  uint8_t* __restrict__ const v_cache = par.v_cache;
  __nv_bfloat16* __restrict__ const out = par.out + (long long)b * kBlockLen * (kQHeads * kHeadDim);
  float const c2 = par.scale_log2;
  int const seq = par.cache_seqlens[b] - kBlockLen;
  extern __shared__ uint8_t smem_raw[];
  VP2Smem& sm = *reinterpret_cast<VP2Smem*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  int const tid = threadIdx.x, lane = tid & 31;
  int const wg = tid >> 7;
  int const w = (tid >> 5) & 3;
  int const g = lane >> 2, t = lane & 3;
  unsigned const r = blockIdx.x & 15;
  int const hk = (int)blockIdx.x >> 5;
  int const th0 = 4 * (((int)blockIdx.x >> 4) & 1);  // this cluster's first token
  int const otok = th0 + ((int)r >> 2);
  int const oh0 = 8 * hk + 2 * ((int)r & 3);
  bool const wreal = w < 2;  // this wg0 warp owns a row
  __nv_bfloat162 gpre = __float2bfloat162_rn(0.f);
  pdl_wait_trig(par.early_trig);
  if (wg == 1) {

    uint32_t const d_ = smem_u32(&sm.nks[(tid & 127) * 8]);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int const j = w + 4 * i;
      {
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d_ + 4 * i),
                   "l"(qkv + (long long)j * kQkvWidth + (kQHeads + hk) * kHeadDim + 2 * lane) : "memory");
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d_ + 8 + 4 * i),
                   "l"(qkv + (long long)j * kQkvWidth + (kQHeads + 2 + hk) * kHeadDim + 2 * lane) : "memory");
      }
    }
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d_ + 16),
                 "l"(qkv + (long long)otok * kQkvWidth + (oh0 + (w & 1)) * kHeadDim + 2 * lane) : "memory");
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(d_ + 24), "l"(cache_loc + otok) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  if (wg == 0) {  // at entry: independent of seq
      int const qrow = tid >> 1, qh = tid & 1;
      const uint8_t* const qsrc = reinterpret_cast<const uint8_t*>(qkv)
          + 2 * ((long long)(th0 + (qrow >> 3)) * kQkvWidth + (8 * hk + (qrow & 7)) * kHeadDim) + 64 * qh;
      if ((qrow >> 3) < 4) {
#pragma unroll
        for (int c = 0; c < 4; c++) cp_async16(smem_u32(sm.qs + qrow * 160 + 64 * qh + 16 * c), qsrc + 16 * c);
      } else {
#pragma unroll
        for (int c = 0; c < 4; c++) *reinterpret_cast<uint4*>(sm.qs + qrow * 160 + 64 * qh + 16 * c) = make_uint4(0u, 0u, 0u, 0u);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      gpre = *reinterpret_cast<const __nv_bfloat162*>(qkv + (long long)otok * kQkvWidth + (kQHeads + 2 * 2) * kHeadDim
                                                       + (oh0 + (w & 1)) * kHeadDim + 2 * lane);
    }
  if (tid == 0) {
    uint32_t const mb = smem_u32(&sm.mbm);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(16 * kPushBytes) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  int const lo = max(0, seq - kWindow + 1);
  int const n = seq - lo;
  int const chunk = (((n + 15) / 16) + 127) / 128 * 128;
  int const p0 = min(seq, lo + (int)r * chunk), p1 = min(seq, p0 + chunk);
  int const ntiles = (p1 - p0 + 127) >> 7;

  __nv_bfloat162 nk_kraw[2], nk_vraw[2], nk_qraw = __float2bfloat162_rn(0.f);
  long long nk_crow = 0;

  // K before V: wg 0 copies the K tile (its QK starts when K lands), wg 1 the V tile (waited for before its ldmatrix).
  int const gch = tid & 7, grs = (tid & 127) >> 3;
  {
    uint8_t* const tile = wg ? sm.vt : sm.kt;
    const uint8_t* const cache = wg ? v_cache : k_cache;
    int rws[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
      int const pos = p0 + grs + 16 * k;
      rws[k] = (ntiles > 0 && pos < p1) ? page_table[pos] : -1;
    }
#pragma unroll
    for (int k = 0; k < 8; k++) {
      int const gi = grs + 16 * k;
      int const off = gi * 128 + ((gch ^ (gi & 7)) << 4);
      if (rws[k] >= 0) {
        cp_async16(smem_u32(tile + off), cache + (long long)rws[k] * 128 + gch * 16);
      } else {
        *reinterpret_cast<uint4*>(tile + off) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  {
    float const* const cs = par.cos_sin + (long long)(seq + (tid >> 5)) * 64;  // stock's cache row
    sm.tab[tid] = make_float2(__ldg(cs + lane), __ldg(cs + 32 + lane));
  }
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncthreads();
  uint32_t qf[2][4];
  if (wg == 0) {
    float x[2][16];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      int const tok = 2 * w + e;
      float ss = 0.f;
#pragma unroll
      for (int c4 = 0; c4 < 4; c4++) {
        uint2 const raw = *reinterpret_cast<const uint2*>(sm.qs + (8 * tok + g) * 160 + 32 * c4 + 8 * t);
        __nv_bfloat162 const u0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        __nv_bfloat162 const u1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        x[e][4 * c4 + 0] = __bfloat162float(u0.x); x[e][4 * c4 + 1] = __bfloat162float(u0.y);
        x[e][4 * c4 + 2] = __bfloat162float(u1.x); x[e][4 * c4 + 3] = __bfloat162float(u1.y);
#pragma unroll
        for (int i = 0; i < 4; i++) ss += x[e][4 * c4 + i] * x[e][4 * c4 + i];
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      float const rn = rsqrtf(ss * (1.0f / kHeadDim) + kNormEps);
#pragma unroll
      for (int c4 = 0; c4 < 4; c4++)
#pragma unroll
        for (int i2 = 0; i2 < 2; i2++) {
          float2 const t2_ = sm.tab[(th0 + tok) * 32 + 8 * c4 + 2 * t + i2];
          float const cs = t2_.x, sn = t2_.y;
          float const ev = bf16r(x[e][4 * c4 + 2 * i2] * rn), od = bf16r(x[e][4 * c4 + 2 * i2 + 1] * rn);
          x[e][4 * c4 + 2 * i2] = bf16r(ev * cs - od * sn);
          x[e][4 * c4 + 2 * i2 + 1] = bf16r(ev * sn + od * cs);
        }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ks++)
#pragma unroll
      for (int e = 0; e < 2; e++)
#pragma unroll
        for (int hi = 0; hi < 2; hi++) {
          int const c4 = 2 * ks + hi;
          qf[ks][e + 2 * hi] = e4m3x2(x[e][4 * c4], x[e][4 * c4 + 1]) | (e4m3x2(x[e][4 * c4 + 2], x[e][4 * c4 + 3]) << 16);
        }
  } else {
    {
      uint32_t const* s_ = &sm.nks[(tid & 127) * 8];
      nk_kraw[0] = *reinterpret_cast<const __nv_bfloat162*>(s_); nk_kraw[1] = *reinterpret_cast<const __nv_bfloat162*>(s_ + 1);
      nk_vraw[0] = *reinterpret_cast<const __nv_bfloat162*>(s_ + 2); nk_vraw[1] = *reinterpret_cast<const __nv_bfloat162*>(s_ + 3);
      nk_qraw = *reinterpret_cast<const __nv_bfloat162*>(s_ + 4);
      nk_crow = *reinterpret_cast<const long long*>(s_ + 6);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int const j = w + 4 * i;
      float2 kv = __bfloat1622float2(nk_kraw[i]);
      float2 const vv = __bfloat1622float2(nk_vraw[i]);
      float ks = kv.x * kv.x + kv.y * kv.y;
#pragma unroll
      for (int o2 = 16; o2 > 0; o2 >>= 1) ks += __shfl_xor_sync(0xffffffffu, ks, o2);
      float const krn = rsqrtf(ks * (1.0f / kHeadDim) + kNormEps);
      float2 const tk_ = sm.tab[j * 32 + lane];
      float const ck = tk_.x, sk = tk_.y;
      kv.x = bf16r(kv.x * krn); kv.y = bf16r(kv.y * krn);
      uint32_t const k8 = e4m3x2(bf16r(kv.x * ck - kv.y * sk), bf16r(kv.x * sk + kv.y * ck));
      uint32_t const v8 = e4m3x2(vv.x, vv.y);
      if (j == otok && (r & (3)) == 0) {
        *reinterpret_cast<uint16_t*>(k_cache + nk_crow * 128 + hk * 64 + 2 * lane) = (uint16_t)k8;
        *reinterpret_cast<uint16_t*>(v_cache + nk_crow * 128 + hk * 64 + 2 * lane) = (uint16_t)v8;
      }
      float2 const kd = e4m3x2_dec(k8), vd = e4m3x2_dec(v8);
      sm.kdec[j * 65 + 2 * lane] = kd.x; sm.kdec[j * 65 + 2 * lane + 1] = kd.y;
      *reinterpret_cast<float2*>(sm.vdec + j * 64 + 2 * lane) = vd;
    }
    {
      float2 qv = __bfloat1622float2(nk_qraw);
      float qs = qv.x * qv.x + qv.y * qv.y;
#pragma unroll
      for (int o2 = 16; o2 > 0; o2 >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o2);
      float const qrn = rsqrtf(qs * (1.0f / kHeadDim) + kNormEps);
      float2 const tq_ = sm.tab[otok * 32 + lane];
      float const cq = tq_.x, sq = tq_.y;
      qv.x = bf16r(qv.x * qrn); qv.y = bf16r(qv.y * qrn);
      uint32_t const q8 = e4m3x2(bf16r(qv.x * cq - qv.y * sq), bf16r(qv.x * sq + qv.y * cq));
      float2 const qd = e4m3x2_dec(q8);
      sm.qdec[w * 65 + 2 * lane] = qd.x; sm.qdec[w * 65 + 2 * lane + 1] = qd.y;
    }
  }
  if (wg == 0) asm volatile("cp.async.wait_group 0;" ::: "memory");  // K; wg 1 waits for V below
  fence_proxy_async();
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  uint8_t* const mrb = sm.mrb;
  uint32_t const mbpush = smem_u32(&sm.mbm);
  if (wg == 0) {

    float mref[2] = {kNoReference, kNoReference};
    float lA = 0.f, lB = 0.f;
    int const tokA = th0 + 2 * w, tokB = tokA + 1;
    int const lowA = seq + tokA - kWindow + 1, lowB = seq + tokB - kWindow + 1;
    if (ntiles > 0) {
      float sc[64];
      uint32_t const kb = smem_u32(sm.kt) + 64 * hk;
      wgmma_fence();
      wgmma_qk128<false>(sc, qf[0], single_desc(kb));
      wgmma_qk128<true>(sc, qf[1], single_desc(kb + 32));
      wgmma_commit();
      wgmma_wait<0>();
      if (w < 2) {  // warps 2, 3 hold padding rows
        int const tbase = p0, tlim = p1;
#pragma unroll
        for (int j8 = 0; j8 < 16; j8++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            int const pos = tbase + 8 * j8 + 2 * t + e;
            if (pos < lowA || pos >= tlim) sc[4 * j8 + e] = -INFINITY;
            if (pos < lowB || pos >= tlim) sc[4 * j8 + 2 + e] = -INFINITY;
          }
        float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
        for (int j8 = 0; j8 < 16; j8++) {
          mxA = fmaxf(mxA, fmaxf(sc[4 * j8], sc[4 * j8 + 1]));
          mxB = fmaxf(mxB, fmaxf(sc[4 * j8 + 2], sc[4 * j8 + 3]));
        }
        mxA = quad_max(mxA) * c2; mxB = quad_max(mxB) * c2;
        // One tile: the reference sits 8 below the row maximum (on a 1/8 grid), so P <= 2^8.125 stays
        if (mxA > mref[0] + 8.5f) mref[0] = ceilf(mxA * 8.f) * 0.125f - 8.f;
        if (mxB > mref[1] + 8.5f) mref[1] = ceilf(mxB * 8.f) * 0.125f - 8.f;
        int const rA = 16 * w + g, rB = rA + 8;
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
          float pA[4], pB[4];
#pragma unroll
          for (int q = 0; q < 4; q++) {
            int const j8 = 2 * jj + (q >> 1), e = q & 1;
            pA[q] = ex2(fmaf(sc[4 * j8 + e], c2, -mref[0]));
            pB[q] = ex2(fmaf(sc[4 * j8 + 2 + e], c2, -mref[1]));
            lA += pA[q];
            lB += pB[q];
          }
          uint32_t const wA = e4m3x4(pA[0], pA[1], pA[2], pA[3]), wB = e4m3x4(pB[0], pB[1], pB[2], pB[3]);
          *reinterpret_cast<uint32_t*>(sm.pt + rA * 128 + ((jj ^ (rA & 7)) << 4) + 4 * t) = wA;
          *reinterpret_cast<uint32_t*>(sm.pt + rB * 128 + ((jj ^ (rB & 7)) << 4) + 4 * t) = wB;
        }
      } else {  // padding rows: P = 0
        int const rA = 16 * w + g, rB = rA + 8;
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
          *reinterpret_cast<uint32_t*>(sm.pt + rA * 128 + ((jj ^ (rA & 7)) << 4) + 4 * t) = 0u;
          *reinterpret_cast<uint32_t*>(sm.pt + rB * 128 + ((jj ^ (rB & 7)) << 4) + 4 * t) = 0u;
        }
      }
    }
    fence_proxy_async();
    __threadfence_block();
    asm volatile("bar.arrive 1, 256;" ::: "memory");
    lA += __shfl_xor_sync(0xffffffffu, lA, 1); lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1); lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    if (t == 0 && w < 2) {
      uint32_t d0, d1, b0, b1;
      int const owA = 8 * w + (g >> 1), owB = owA + (4), rib = g & 1;
      uint32_t const mbsrc = mbpush;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d0) : "r"(smem_u32(mrb + r * kPushBlock + 512 + rib * 4)), "r"(owA));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b0) : "r"(mbsrc), "r"(owA));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d1) : "r"(smem_u32(mrb + r * kPushBlock + 512 + rib * 4)), "r"(owB));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b1) : "r"(mbsrc), "r"(owB));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(d0), "f"(mref[0]), "r"(b0) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(d1), "f"(mref[1]), "r"(b1) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(d0 + 16), "f"(lA), "r"(b0) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(d1 + 16), "f"(lB), "r"(b1) : "memory");
    }

    float nk_m = kNoReference, nk_l = 0.f, nk_o0 = 0.f, nk_o1 = 0.f;
    if (w < 2) {
      int const j = lane & 7, dq = 16 * (lane >> 3);
      float d = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) d += sm.qdec[w * 65 + dq + i] * sm.kdec[j * 65 + dq + i];
      d += __shfl_xor_sync(0xffffffffu, d, 8);
      d += __shfl_xor_sync(0xffffffffu, d, 16);
      float const sj = j <= otok ? c2 * d : kNoReference;
      float mx = sj;
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      float const pj = j <= otok ? ex2(sj - mx) : 0.f;
      float sl = pj;
      sl += __shfl_xor_sync(0xffffffffu, sl, 1);
      sl += __shfl_xor_sync(0xffffffffu, sl, 2);
      sl += __shfl_xor_sync(0xffffffffu, sl, 4);
      nk_m = mx; nk_l = sl;
      if (lane < 8) sm.pp[w * 8 + lane] = pj;
      __syncwarp();
#pragma unroll
      for (int jj = 0; jj < kBlockLen; jj++) {
        float const p = sm.pp[w * 8 + jj];
        float2 const v = *reinterpret_cast<const float2*>(sm.vdec + jj * 64 + 2 * lane);
        nk_o0 += p * v.x; nk_o1 += p * v.y;
      }
    }
    if (wreal) {
    float const s0 = sigmoid(__bfloat162float(gpre.x));
    float const s1 = sigmoid(__bfloat162float(gpre.y));
    asm volatile("{\n.reg .pred p;\nPHW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra PHW_%=;\n}\n"
                 :: "r"(smem_u32(&sm.mbm)) : "memory");
    {
      int const sl = lane & 15;
      float const ms = *reinterpret_cast<const float*>(mrb + sl * kPushBlock + 512 + w * 4);
      float const ls = *reinterpret_cast<const float*>(mrb + sl * kPushBlock + 528 + w * 4);
      float M = fmaxf(ms, nk_m);
#pragma unroll
      for (int o2 = 1; o2 < 16; o2 <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
      float const ws = ex2(ms - M);
      float L2 = ls * ws;
#pragma unroll
      for (int o2 = 1; o2 < 16; o2 <<= 1) L2 += __shfl_xor_sync(0xffffffffu, L2, o2);
      float const wn = ex2(nk_m - M);
      L2 += nk_l * wn;
      float b0 = nk_o0 * wn, b1 = nk_o1 * wn;
#pragma unroll
      for (int src = 0; src < 16; src++) {
        float const wt = __shfl_sync(0xffffffffu, ws, src);
        float2 const ov = *reinterpret_cast<const float2*>(mrb + src * kPushBlock + w * 256 + 8 * lane);
        b0 += ov.x * wt; b1 += ov.y * wt;
      }
      float const inv = 1.f / L2;
      b0 = bf16r(b0 * inv); b1 = bf16r(b1 * inv);
      float ss = b0 * b0 + b1 * b1;
#pragma unroll
      for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      float const rn = rsqrtf(ss * (1.0f / kHeadDim) + kNormEps);
      *reinterpret_cast<__nv_bfloat162*>(out + (long long)otok * (kQHeads * kHeadDim) + (oh0 + w) * kHeadDim + 2 * lane) =
          __floats2bfloat162_rn(b0 * rn * s0, b1 * rn * s1);
    }
    }
  } else {

    float o[32];
#pragma unroll
    for (int i = 0; i < 32; i++) o[i] = 0.f;
    uint32_t va[4][4];
    asm volatile("cp.async.wait_group 0;\nbar.sync 2, 128;" ::: "memory");  // wg 1's V rows landed
    if (ntiles > 0) {
      uint32_t const vaddr = smem_u32(sm.vt);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        int const key = 32 * ks + 8 * (lane >> 3) + (lane & 7);
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(vaddr + key * 128 + ((((4 * hk + w) ^ (key & 7))) << 4), r0, r1, r2, r3);
        va[ks][0] = prmt(r0, r1, 0x6420); va[ks][1] = prmt(r0, r1, 0x7531);
        va[ks][2] = prmt(r2, r3, 0x6420); va[ks][3] = prmt(r2, r3, 0x7531);
      }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (ntiles > 0) {
      uint32_t const pb = smem_u32(sm.pt);
      wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < 4; ks++) wgmma_vp(o, va[ks], single_desc(pb + 32 * ks));
      wgmma_commit();
      wgmma_wait<0>();
    }
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
      if (jj >= 4) continue;  // 4 tokens per cluster
      int const ow = 4 * jj + t;
      uint32_t mbr;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mbr) : "r"(mbpush), "r"(ow));
      {
        bool const odd = (g & 1) != 0;
        float const a0 = o[4 * jj], a1 = o[4 * jj + 2], b0 = o[4 * jj + 1], b1 = o[4 * jj + 3];   // e = 0 / e = 1 pairs
        float const s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        float const q0 = __shfl_xor_sync(0xffffffffu, s0, 4), q1 = __shfl_xor_sync(0xffffffffu, s1, 4);
        int const rib = (odd ? 1 : 0);
        int const pos = 16 * w + 2 * (g & ~1);
        float const x0 = odd ? q0 : a0, x1 = odd ? q1 : a1, x2 = odd ? b0 : q0, x3 = odd ? b1 : q1;
        uint32_t dst;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(mrb + r * kPushBlock + rib * 256 + pos * 4)), "r"(ow));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(x0), "f"(x1), "f"(x2), "f"(x3), "r"(mbr) : "memory");
      }
    }
  }
}

}  // namespace muse_verify
}  // namespace sglang
