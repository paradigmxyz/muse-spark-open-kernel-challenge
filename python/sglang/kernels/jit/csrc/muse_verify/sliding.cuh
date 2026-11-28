// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 SGLang Team. All Rights Reserved.
// Credits and sources: see the notes in muse_verify/common.cuh.
// Sliding-window layers, batched: per (request, KV head) a cluster of 2 or 3 CTAs of 640 threads.

#pragma once

#include "common.cuh"

namespace sglang {
namespace muse_verify {

constexpr int K9_WGB = 5 * 4096;
__device__ __forceinline__ uint32_t k9_ko(int l) { return (l & 3) * K9_WGB + (l >> 2) * 4096; }
template <int NTS, int NPEER>
struct K9S {
  uint8_t kt[4 * K9_WGB];
  uint8_t vt[NTS * 4096];         // per-tile V, same layout
  uint8_t q8[4096];               // q tile, same layout
  alignas(16) uint8_t gate[64 * 128];   // gate rows
  uint8_t vtb[8][4608];           // V^T + ones rows, two per warpgroup
  int pg[NTS][64];                // page ids of the local tiles
  float2 tab[256];                // RoPE table (token, pair)
  float rcv[NPEER][64 * 68];
  alignas(8) uint64_t mb[NTS];
  alignas(8) uint64_t mbm;
};
template <int CS>
__device__ __forceinline__ int k9_owner(int row) {
  return CS == 2 ? row >> 5 : (row >= 48 ? 2 : (row >= 24 ? 1 : 0));
}

template <int CS>
__global__ void __launch_bounds__(640, 1) k9_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  constexpr int NTS = CS == 2 ? 17 : 11;
  K9S<NTS, CS - 1>& S = *reinterpret_cast<K9S<NTS, CS - 1>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int r = blockIdx.x, b = blockIdx.y, hk = blockIdx.z, tid = threadIdx.x;
  const int seq = p.cache_seqlens[b] - kBlockLen;
  const uint32_t mbs = smem_u32(&S.mbm);
  if (tid == 0) {
#pragma unroll 1
    for (int l = 0; l < NTS; ++l) mbar_init(&S.mb[l], 128);
    mbar_init(&S.mbm, 1);
    mbar_fence_init();
    const int rows = CS == 2 ? 32 : (r == 2 ? 16 : 24);
    mbar_expect_tx(&S.mbm, (CS - 1) * rows * 260);
  }
  asm volatile("bar.sync 1, 640;" ::: "memory");
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  pdl_wait_trig(p.early_trig);
  const int lo = max(0, seq - (kWindow - 1));
  const int ntiles = (seq - lo + 8 + 63) >> 6;
  const int nl = (ntiles + CS - 1 - r) / CS;
    if (tid >= 512) {
    // ---- producer: page ids once, then every local tile's half rows ----
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n");
    const int q = tid - 512, ch = q & 3, r0 = q >> 2;
    const int* ptr = p.page_table + (long long)b * p.page_stride;
    if (q < 64) {
      for (int l = 0; l < nl; ++l) {
        const int pos = lo + (l * CS + r) * 64 + q;
        if (pos < seq) cp_async4(smem_u32(&S.pg[l][q]), ptr + pos);
      }
    }
    cp_commit();
    cp_wait<0>();
    fence_proxy_async();
    asm volatile("bar.sync 2, 128;" ::: "memory");
    asm volatile("bar.sync 12, 384;" ::: "memory");
    const uint32_t kb = smem_u32(S.kt), vb = smem_u32(S.vt);
    const uint32_t so = r0 * 64 + ((ch ^ ((r0 >> 1) & 3)) << 4);
    for (int l = 0; l < nl; ++l) {
      const int t0 = lo + (l * CS + r) * 64;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int key = r0 + 32 * k, pos = t0 + key;
        const uint32_t ds = so + k * (32 * 64), d = l * 4096 + ds;
        if (pos < seq) {
          const long long of = ((long long)S.pg[l][key] << 7) + hk * 64 + ch * 16;
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(kb + k9_ko(l) + ds), "l"(p.k_cache + of));
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(vb + d), "l"(p.v_cache + of));
        } else if (pos >= seq + 8) {
          cp_async16_zero(kb + k9_ko(l) + ds, p.k_cache);
          cp_async16_zero(vb + d, p.v_cache);
        }
      }
      cp_async_mbar_arrive(&S.mb[l]);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
    const int wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    // ---- prologue: gate rows, RoPE table, q tile, the block's new rows ----
    {
      const int grow = tid >> 3, gtok = grow >> 3;
      cp_async16_pred(smem_u32(S.gate + grow * 128 + (tid & 7) * 16),
                      p.qkv + (long long)(b * 8 + gtok) * kQkvWidth + kGateOffset + (8 * hk + (grow & 7)) * 64 + (tid & 7) * 8, k9_owner<CS>(grow) == r);
      cp_commit();
    }
    auto k9_tab = [&]() {
      // Stock's cos/sin cache row for this position, bit for bit.
      const float* const cs = p.cos_sin + (long long)(seq + (tid >> 5)) * 64;
      S.tab[tid] = make_float2(__ldg(cs + lane), __ldg(cs + 32 + lane));
      asm volatile("bar.sync 3, 256;" ::: "memory");
    };
    if (wg == 0) {
      const int row = tid >> 1, hf = tid & 1, tok = row >> 3, head = row & 7;
      const uint4* const src = reinterpret_cast<const uint4*>(p.qkv + (long long)(b * 8 + tok) * kQkvWidth + (8 * hk + head) * 64 + hf * 32);
      float x[32], ss = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint4 u = __ldg(src + c);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(h[e]);
          x[8 * c + 2 * e] = f.x; x[8 * c + 2 * e + 1] = f.y;
          ss += f.x * f.x + f.y * f.y;
        }
      }
      asm volatile("" : "+f"(ss));
      asm volatile("bar.arrive 12, 384;" ::: "memory");
      k9_tab();
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      const float rn = rsqrtf(ss * (1.f / 64.f) + kNormEps);
      const uint32_t kp = (uint32_t)((row >> 1) & 3);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t wd[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          float y[4];
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const float2 t = S.tab[tok * 32 + hf * 16 + 8 * c + 2 * w + i];
            const float ev = bf16r(x[16 * c + 4 * w + 2 * i] * rn), od = bf16r(x[16 * c + 4 * w + 2 * i + 1] * rn);
            y[2 * i] = bf16r(ev * t.x - od * t.y);
            y[2 * i + 1] = bf16r(ev * t.y + od * t.x);
          }
          wd[w] = e4m3x4(y[0], y[1], y[2], y[3]);
        }
        *reinterpret_cast<uint4*>(S.q8 + row * 64 + (((2 * hf + c) ^ kp) << 4)) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
      }
    } else if (wg == 1) {
            float2 kr[2], vr[2];
      long long crows[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const __nv_bfloat16* const rw = p.qkv + (long long)(b * 8 + warp + 4 * i) * kQkvWidth + kKOffset + hk * 64 + 2 * lane;
        kr[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rw));
        vr[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rw + 2 * 64));
        crows[i] = __ldg(p.cache_loc + (long long)b * 8 + warp + 4 * i);
        asm volatile("" : "+f"(kr[i].x), "+f"(vr[i].x), "+l"(crows[i]));
      }
      asm volatile("bar.arrive 12, 384;" ::: "memory");
      k9_tab();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int j = warp + 4 * i;
        float2 kv = kr[i];
        const float2 vv = vr[i];
        float kn = kv.x * kv.x + kv.y * kv.y;
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) kn += __shfl_xor_sync(0xffffffffu, kn, o2);
        const float krn = rsqrtf(kn * (1.f / 64.f) + kNormEps);
        const float2 t = S.tab[j * 32 + lane];
        kv.x = bf16r(kv.x * krn); kv.y = bf16r(kv.y * krn);
        const float k0 = bf16r(kv.x * t.x - kv.y * t.y), k1 = bf16r(kv.x * t.y + kv.y * t.x);
        const uint32_t kw = e4m3x4(k0, k1, vv.x, vv.y);
        const int slot = seq - lo + j, tn = slot >> 6;
        if (tn % CS == r) {
          const int l = tn / CS, key = slot & 63, c = lane >> 3;
          const uint32_t ofs = key * 64 + ((c ^ ((key >> 1) & 3)) << 4) + 2 * (lane & 7);
          *reinterpret_cast<uint16_t*>(S.kt + k9_ko(l) + ofs) = (uint16_t)kw;
          *reinterpret_cast<uint16_t*>(S.vt + l * 4096 + ofs) = (uint16_t)(kw >> 16);
          const long long crow = crows[i];
          *reinterpret_cast<uint16_t*>(p.k_cache + crow * 128 + hk * 64 + 2 * lane) = (uint16_t)kw;
          *reinterpret_cast<uint16_t*>(p.v_cache + crow * 128 + hk * 64 + 2 * lane) = (uint16_t)(kw >> 16);
        }
      }
    }
    fence_proxy_async();
    asm volatile("bar.sync 4, 512;" ::: "memory");
    // ---- consumer loop ----
    const float ssc = p.scale_log2;
    float cr[2] = {0.f, 0.f};
    float o[32], lrow[2] = {0.f, 0.f};
    uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    bool first = true;
#pragma unroll
    for (int e = 0; e < 32; ++e) { o[e] = 0.f; reg_fence(o[e]); }
    const int vwq = warp, vw = lane >> 2;
    const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
    const int vkey = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
    const uint32_t vld = vkey * 64 + (((lane >> 4) ^ ((vkey >> 1) & 3)) << 4);
    const int stj = lane & 7, stm = lane >> 3;
    const uint32_t vst = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
    const uint64_t qd = desc_sw64(smem_u32(S.q8)), qd2 = qd + 2;
    const uint32_t kb0 = smem_u32(S.kt), vb0 = smem_u32(S.vt);
    int par = 0;
    for (int l = wg; l < nl; l += 4, par ^= 1) {
      mbar_wait(&S.mb[l], 0);
      float sf[32];
      wgmma_fence();
      const uint64_t kd = desc_sw64(kb0 + k9_ko(l));
      wgmma_qk_f32(sf, qd, kd, 0);
      wgmma_qk_f32(sf, qd2, kd + 2, 1);
      wgmma_commit();
      uint8_t* const vtb = S.vtb[2 * wg + par];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(vb0 + l * 4096 + (u ? (vld ^ 32u) : vld), r0, r1, r2, r3);
        stmatrix_x4(smem_u32(vtb) + vst + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0), prmt(r2, r3, vsel1));
      }
      wgmma_wait<0>();
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(sf[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) reg_fence(pa[e >> 2][e & 3]);
      const int t0 = lo + (l * CS + r) * 64;
      if (t0 < seq - (kWindow - kBlockLen) || t0 + 63 > seq) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int pj = seq + 2 * warp + hf;
          const int vlo = pj - (kWindow - 1), vhi = pj;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int pos = t0 + 8 * nt + 2 * tig + e;
              if (pos < vlo || pos > vhi) sf[4 * nt + 2 * hf + e] = -INFINITY;
            }
        }
      }
      // The reference moves when a row would give P > 256 (exact in e4m3, as FA3's P <= 1).
      float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) mx[hf] = fmaxf(mx[hf], fmaxf(sf[4 * nt + 2 * hf], sf[4 * nt + 2 * hf + 1]));
      mx[0] = quad_max(mx[0]) * ssc;
      mx[1] = quad_max(mx[1]) * ssc;
      if (__any_sync(0xffffffffu, first || mx[0] > cr[0] + 8.f || mx[1] > cr[1] + 8.f)) {
        if (first) {
          cr[0] = (mx[0] == -INFINITY) ? 0.f : mx[0];
          cr[1] = (mx[1] == -INFINITY) ? 0.f : mx[1];
          first = false;
        } else {
          const float nlo = fmaxf(mx[0], cr[0]), nhi = fmaxf(mx[1], cr[1]);
          const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
          for (int t = 0; t < 8; ++t) { o[4 * t] *= alo; o[4 * t + 1] *= alo; o[4 * t + 2] *= ahi; o[4 * t + 3] *= ahi; }
          lrow[0] *= alo; lrow[1] *= ahi;
          cr[0] = nlo; cr[1] = nhi;
        }
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int n0 = 4 * kk + 2 * j;
            float x[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              x[q] = ex2(fmaf(sf[4 * (n0 + (q >> 1)) + 2 * hf + (q & 1)], ssc, -cr[hf]));
              lrow[hf] += x[q];
            }
            pa[kk][2 * j + hf] = e4m3x4(x[0], x[1], x[2], x[3]);
          }
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(o[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) reg_fence(pa[e >> 2][e & 3]);
      fence_proxy_async();
      asm volatile("bar.sync %0, 128;" ::"r"(6 + wg) : "memory");
      wgmma_fence();
      const uint64_t vd = desc_sw64(smem_u32(vtb));
      wgmma_pv64(o, pa[0], vd);
      wgmma_pv64(o, pa[1], vd + 2);
      wgmma_commit();
      wgmma_wait<0>();
#pragma unroll
      for (int e = 0; e < 8; ++e) reg_fence(pa[e >> 2][e & 3]);
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(o[e]);
    }
    // ---- merge: partials at reference 2^0, summed over the warpgroups, reduce-scattered over the cluster ----
    float* const pb = reinterpret_cast<float*>(S.kt);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int row = 8 * (2 * warp + hf) + g;
      const float f = first ? 0.f : ex2(fminf(cr[hf], 126.f));
      const float lsum = quad_sum(lrow[hf]);
      float* const pr = pb + wg * (K9_WGB / 4) + row * 68;
#pragma unroll
      for (int t = 0; t < 8; ++t)
        *reinterpret_cast<float2*>(pr + 8 * t + 2 * tig) = make_float2(o[4 * t + 2 * hf] * f, o[4 * t + 2 * hf + 1] * f);
      if (tig == 0) pr[64] = lsum * f;
    }
    cp_wait<0>();
    fence_proxy_async();
    asm volatile("bar.sync 11, 512;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const int row = tid >> 3, part = tid & 7, tok = row >> 3, head = row & 7, ow = k9_owner<CS>(row);
    const int hh = 8 * hk + head;
    float4 ya = make_float4(0.f, 0.f, 0.f, 0.f), yb = ya;
    float lsum = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float* const pr = pb + w * (K9_WGB / 4) + row * 68;
      const float4 xa = *reinterpret_cast<const float4*>(pr + 8 * part), xb = *reinterpret_cast<const float4*>(pr + 8 * part + 4);
      ya.x += xa.x; ya.y += xa.y; ya.z += xa.z; ya.w += xa.w;
      yb.x += xb.x; yb.y += xb.y; yb.z += xb.z; yb.w += xb.w;
      lsum += pr[64];
    }
    if (ow != r) {
      const int s = (r - ow - 1 + CS) % CS;
      uint32_t d, mbr;
      float* const rs = &S.rcv[s][row * 68 + 8 * part];
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(smem_u32(rs)), "r"(ow));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mbr) : "r"(mbs), "r"(ow));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(d), "f"(ya.x), "f"(ya.y), "f"(ya.z), "f"(ya.w), "r"(mbr) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(d + 16), "f"(yb.x), "f"(yb.y), "f"(yb.z), "f"(yb.w), "r"(mbr) : "memory");
      if (part == 0) {
        uint32_t dl;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dl) : "r"(smem_u32(&S.rcv[s][row * 68 + 64])), "r"(ow));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(dl), "f"(lsum), "r"(mbr) : "memory");
      }
    } else {
      mbar_wait(&S.mbm, 0);
      float y[8] = {ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w};
#pragma unroll
      for (int s = 0; s < CS - 1; ++s) {
        const float* const pr = &S.rcv[s][row * 68];
#pragma unroll
        for (int e = 0; e < 8; ++e) y[e] += pr[8 * part + e];
        lsum += pr[64];
      }
      const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = bf16r(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / 64.f) + kNormEps);
      const uint4 graw = *reinterpret_cast<const uint4*>(S.gate + row * 128 + part * 16);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow2 = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * sigmoid(gt.x), y[2 * e + 1] * rn * sigmoid(gt.y));
        ow2[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      *reinterpret_cast<uint4*>(p.out + (long long)(b * 8 + tok) * (16 * 64) + hh * 64 + part * 8) = ov;
    }
  }
}

}  // namespace muse_verify
}  // namespace sglang
