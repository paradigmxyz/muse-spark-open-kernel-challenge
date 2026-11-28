// Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
//
// Target-verify attention for Muse Spark's full-attention layers on Hopper (SM90) over the FP8 E4M3 paged KV cache:
// 8 query tokens per request, 16 query heads and 2 KV heads per GPU, head dim 64, page size 1, causal. It replaces
// FA3's prepare, main and combine kernels for that one case; flashattention_backend.py falls back to FA3 for any other.
//
// Provenance. The wgmma wrappers, the matrix descriptor, the 128B-swizzled K/V stage, the V^T transpose (ldmatrix.trans,
// byte permutes, stmatrix) and the packing of P into the PV wgmma's A fragment are adapted from
// github.com/gauravjain14/muse-okc-submissions (commit 30a2bcf), muse_attention_decode/
// 05_batched_sliding_clusters_and_fp16_softmax/build.py (run8, wg_tile), Copyright 2026 Gaurav Jain, licensed under the
// Apache License, Version 2.0. The layout follows the same work: whole 128-byte rows with both KV heads per CTA, one
// 64-row wgmma tile per KV head, a flat split of all requests' keys with a start charge per request, 4-byte cp.async page-table
// entries ahead of the row copies, L2::evict_first on K/V, a fresh PV accumulator per tile.
// Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): attention only (no fused QK-norm, KV store or
// gate); FA3's softmax steps in FP32; FP32 split partials and a separate combine kernel. Patch D3yb (Nov 16): both kernels launch
// as programmatic dependents (griddepcontrol.wait before the first read; a launch the driver refuses is repeated without it).
//
// Numerics, step by step against FA3 (sgl-attn f89bc230: hopper/softmax.h, mainloop_fwd_sm90_tma_gmma_ws.hpp):
//   S = Q K^T on E4M3 wgmma with FP32 sums (wgmma .f32.e4m3.e4m3), as FA3;
//   the row max of the raw scores in FP32; c = softmax_scale * log2(e);
//   P = ex2.approx.ftz(S c - (max c - 8)) in FP32, so P lies in (0, 256], as FA3 (Max_offset 8);
//   the row sums of P in FP32 before rounding, as FA3;
//   P to E4M3 by cvt.rn.satfinite (round to nearest), as FA3's convert_type_out;
//   O: P V on E4M3 wgmma into a fresh FP32 accumulator per 64-key tile, folded as O = O 2^(c (m_old - m_new)) + PV in
//      FP32 registers (FA3 chains O inside the tensor-core accumulator, whose sums keep fewer bits);
//   split partials (O, max, row sum) in FP32; the combine weighs them in FP32 and divides once; BF16 out, as FA3.
// No FP16 or BF16 arithmetic anywhere, and no approximation beyond FA3's own ex2.approx.
#include <stdlib.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace va {
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
constexpr int HD = 64, QH = 16, KVH = 2, LQ = 8;
constexpr int TT = 64;
constexpr int DST = 5;
constexpr int PTS = 8;
constexpr int ROWB = KVH * HD;
constexpr int VOFF = TT * ROWB;
constexpr int STG = 2 * TT * ROWB;
constexpr int VTB = 2048;
// per warpgroup: V^T (E4M3, two 32-key blocks)
constexpr int VWG = 2 * VTB;
constexpr int NT = 256;
constexpr int MAXB = 64;
constexpr int SMEM = 1024 + DST * STG + KVH * VWG + PTS * TT * 4 + MAXB * 16 + 16;
constexpr int CMAXP = 512;
#define NEG_INF __int_as_float(0xff800000)
struct Params {
  const unsigned char* q;   // [8B][16][64] E4M3
  const unsigned char* k;
  const unsigned char* v;
  const int* pt;
  const int* lens;
  float* wo;
  float2* wml;
  __nv_bfloat16* out;
  long long pt_stride;
  int B, G, charge, max_len;
  int rows;
  int window;
  float scl;
};
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(u32 dst, const void* src, int bytes) {
  // L2::evict_first on the K/V row copies; the policy is made next to each copy (one kept live across the loop made ptxas 13.0.88 emit a faulting copy).
  u64 pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src), "r"(bytes),
               "l"(pol) : "memory");
}
__device__ __forceinline__ void cp4(u32 dst, const void* src, int bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ u32 e4m3x2(float lo, float hi) {
  u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return (u32)r;
}
__device__ __forceinline__ u32 e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ u64 gdesc(u32 addr, u32 lbo, u32 sbo, u32 mode) {
  return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | ((u64)mode << 62);
}
#define VA_D8(C, i) C(d[i]), C(d[i + 1]), C(d[i + 2]), C(d[i + 3]), C(d[i + 4]), C(d[i + 5]), C(d[i + 6]), C(d[i + 7])
// D[64x64] (+)= A[64x32 k] (registers, E4M3) * B[64 n x 32 k] (shared memory, K-major, E4M3), FP32 sums. ACC 0: D = A B.
template <int ACC> __device__ __forceinline__ void wg_n64(float (&d)[32], const u32 (&a)[4], u64 desc) {
  if (ACC)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
                 : VA_D8("+f", 0), VA_D8("+f", 8), VA_D8("+f", 16), VA_D8("+f", 24)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  else
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
                 : VA_D8("=f", 0), VA_D8("=f", 8), VA_D8("=f", 16), VA_D8("=f", 24)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void ldsm4t(u32 addr, u32& a, u32& b, u32& c, u32& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm4(u32 addr, u32 a, u32 b, u32 c, u32 d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ int4 lds4(u32 addr) {
  int4 e;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(e.x), "=r"(e.y), "=r"(e.z), "=r"(e.w) : "r"(addr) : "memory");
  return e;
}
__device__ __forceinline__ int clamp_len(const Params& p, int b) { return min(max(__ldg(p.lens + b), 0), p.max_len); }
__device__ __forceinline__ int eff_len(const Params& p, int n) { return p.window >= 0 ? min(n, p.window + LQ) : n; }
struct Seg { int b, k0, len, n; };
__global__ void __launch_bounds__(NT, 2) va_main(const Params p) {
  extern __shared__ unsigned char smraw[];
  const u32 raw_s = smem_u32(smraw);
  const u32 base = (raw_s + 1023u) & ~1023u;
  unsigned char* sm = smraw + (base - raw_s);
  const u32 ring_s = base;
  const u32 vt_s = base + DST * STG;
  const u32 ptr_s = vt_s + KVH * VWG;
  Seg* seg = (Seg*)(sm + DST * STG + KVH * VWG + PTS * TT * 4);
  int* misc = (int*)(seg + MAXB);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = warp >> 2, wgw = warp & 3, g = lane >> 2, tig = lane & 3;
  const int c = blockIdx.x;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (warp == 0) {
    const int B = p.B, C = p.charge;
    const int n0 = lane < B ? clamp_len(p, lane) : 0, n1 = lane + 32 < B ? clamp_len(p, lane + 32) : 0;
    const int e0 = eff_len(p, n0), e1 = eff_len(p, n1);
    const int u0 = lane < B ? e0 + C : 0, u1 = lane + 32 < B ? e1 + C : 0;
    int x0 = u0, x1 = u1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y0 = __shfl_up_sync(0xffffffffu, x0, o), y1 = __shfl_up_sync(0xffffffffu, x1, o);
      if (lane >= o) { x0 += y0; x1 += y1; }
    }
    x1 += __shfl_sync(0xffffffffu, x0, 31);
    const u32 NU = (u32)__shfl_sync(0xffffffffu, x1, 31);
    const u32 c0 = (u32)c * NU / (u32)p.G, c1 = (u32)(c + 1) * NU / (u32)p.G;
    const int lo0 = max((int)c0, x0 - e0), hi0 = min((int)c1, x0);
    const int lo1 = max((int)c0, x1 - e1), hi1 = min((int)c1, x1);
    const bool f0 = lane < B && hi0 > lo0, f1 = lane + 32 < B && hi1 > lo1;
    const u32 bal0 = __ballot_sync(0xffffffffu, f0), bal1 = __ballot_sync(0xffffffffu, f1);
    const u32 below = (1u << lane) - 1u;
    if (f0) seg[__popc(bal0 & below)] = Seg{lane, n0 - x0 + lo0, hi0 - lo0, n0};
    if (f1) seg[__popc(bal0) + __popc(bal1 & below)] = Seg{lane + 32, n1 - x1 + lo1, hi1 - lo1, n1};
    int nt = (f0 ? (hi0 - lo0 + TT - 1) / TT : 0) + (f1 ? (hi1 - lo1 + TT - 1) / TT : 0);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) nt += __shfl_xor_sync(0xffffffffu, nt, o);
    if (lane == 0) { misc[0] = __popc(bal0) + __popc(bal1); misc[1] = nt; }
  }
  __syncthreads();
  const int nseg = misc[0], NTL = misc[1];
  if (NTL == 0) return;
  const int ctq = lane >> 4, cisv = (lane >> 3) & 1, cch = lane & 7;
  const int ctok = warp * 8 + ctq * 4;
  const u64 cbase = (u64)(cisv ? p.v : p.k) + (u64)(cch * 16);
  u32 cdj[4];
  const u32 cd0 = (u32)(cisv * VOFF + ctok * ROWB + ((cch ^ (4 * ctq)) << 4));
#pragma unroll
  for (int j = 0; j < 4; ++j) cdj[j] = (u32)(cisv * VOFF + (ctok + j) * ROWB + ((cch ^ (4 * ctq + j)) << 4)) - cd0;
  int kvs = 0, kvo = 0, kvn = seg[0].len;
  int pes = 0, peo = 0, pen = kvn;
  const int* per = p.pt + (long long)seg[0].b * p.pt_stride + seg[0].k0;
  auto pe_next = [&]() {
    peo += TT;
    if (peo >= pen && pes < nseg) {
      peo = 0;
      if (++pes < nseg) { const Seg sg = seg[pes]; pen = sg.len; per = p.pt + (long long)sg.b * p.pt_stride + sg.k0; }
      else pen = 0;
    }
  };
  auto kv_next = [&]() {
    kvo += TT;
    if (kvo >= kvn && kvs < nseg) {
      kvo = 0;
      kvn = ++kvs < nseg ? seg[kvs].len : 0;
    }
  };
  auto issue_pt = [&](int sl) {
    if (tid < TT) {
      const bool ok = peo + tid < pen;
      cp4(ptr_s + (u32)((sl * TT + tid) * 4), ok ? (const void*)(per + peo + tid) : (const void*)p.pt, ok ? 4 : 0);
    }
  };
  u32 kvd = ring_s + cd0;
  const u32 kvd_end = ring_s + (u32)(DST * STG) + cd0;
  auto issue_kv = [&](int pl) {
    const int lim = kvn - kvo - ctok;
    const int4 e = lds4(ptr_s + (u32)((pl * TT + ctok) * 4));
    const int ev[4] = {e.x, e.y, e.z, e.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      cp16(kvd + cdj[j], (const void*)(cbase + (u64)(u32)ev[j] * 128ull), j < lim ? 16 : 0);
    }
    kvd += STG;
    if (kvd == kvd_end) kvd = ring_s + cd0;
  };
#pragma unroll 1
  for (int i = 0; i < DST - 1; ++i) {
    issue_pt(i & (PTS - 1));
    pe_next();
  }
  cp_commit();
  u32 qa[2][4];
  auto load_q = [&](int b) {
    const unsigned char* qb = p.q + ((long long)(b * LQ + 2 * wgw) * QH + 8 * h + g) * HD + 4 * tig;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int r = 0; r < 4; ++r)
        qa[ks][r] = __ldg((const u32*)(qb + (r & 1) * (QH * HD) + 32 * ks + 16 * (r >> 1)));
  };
  load_q(seg[0].b);
  cp_wait<0>();
  __syncthreads();
  const u32 ring_end = ring_s + (u32)(DST * STG);
#pragma unroll 1
  for (int i = 0; i < DST - 1; ++i) {
    issue_kv(i & (PTS - 1));
    issue_pt((i + DST - 1) & (PTS - 1));
    cp_commit();
    kv_next();
    pe_next();
  }
  float o[32], m[2], l[2];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  m[0] = m[1] = NEG_INF;
  l[0] = l[1] = 0.f;
  const float scl = p.scl;
  const u32 vt_wg = vt_s + (u32)(h * VWG);
  const u64 kd = gdesc((u32)(h * 64), 16, 1024, 1);
  const u64 vd = gdesc(vt_wg, 128, 256, 0);
  const int lk = lane >> 3, lr = lane & 7;
  const u32 ldsm_off = (u32)(VOFF + (8 * lk + lr) * ROWB + (((h * 4 + wgw) ^ lr) << 4));
  const u32 stsm_a = vt_wg + (u32)((2 * wgw + (lk & 1)) * 256 + (lk >> 1) * 128 + lr * 16);
  int cs = 0, ct = 0;
  Seg cur = seg[0];
  u32 st = ring_s;
#pragma unroll 1
  for (int it = 0; it < NTL; ++it) {
    cp_wait<DST - 2>();
    fence_async();
    __syncthreads();
    issue_kv((it + DST - 1) & (PTS - 1));
    issue_pt((it + 2 * DST - 2) & (PTS - 1));
    cp_commit();
    kv_next();
    pe_next();
    float s[32];
    wg_fence();
    {
      const u64 dk = kd + (st >> 4);
      wg_n64<0>(s, qa[0], dk);
      wg_n64<1>(s, qa[1], dk + 2);
    }
    wg_commit();
    {
      u32 x[2][4];
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) ldsm4t(st + ldsm_off + (u32)(nb * 32 * ROWB), x[nb][0], x[nb][1], x[nb][2], x[nb][3]);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb)
        stsm4(stsm_a + (u32)(nb * VTB), prmt(x[nb][0], x[nb][1], 0x6420), prmt(x[nb][0], x[nb][1], 0x7531),
              prmt(x[nb][2], x[nb][3], 0x6420), prmt(x[nb][2], x[nb][3], 0x7531));
    }
    fence_async();
    wg_wait<0>();
    reg_fence(s);
    {
      const int t0 = ct * TT, ka = cur.k0 + t0;
      const int W = p.window;
      const bool right = t0 + TT > cur.len || ka + TT > cur.n - 7;
      const bool left = W >= 0 && ka < cur.n - 1 - W;
      if (right || left) {
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int j = 2 * wgw + rh;
          const int hi = min(cur.len - t0, cur.n - 7 + j - ka);
          const int lo = W >= 0 ? cur.n - 8 + j - W - ka : -TT;
#pragma unroll
          for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int tt = 8 * i + 2 * tig + e;
              if (tt >= hi || tt < lo) s[4 * i + 2 * rh + e] = NEG_INF;
            }
        }
      }
    }
    // softmax, FA3's steps in FP32
    float alpha[2], negm[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      float mx[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) mx[i] = fmaxf(s[4 * i + 2 * rh], s[4 * i + 2 * rh + 1]);
#pragma unroll
      for (int st2 = 1; st2 < 8; st2 *= 2)
#pragma unroll
        for (int i = 0; i < 8; i += 2 * st2) mx[i] = fmaxf(mx[i], mx[i + st2]);
      float m0 = mx[0];
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
      const float mn = fmaxf(m[rh], m0);
      const float mc = mn == NEG_INF ? 0.f : mn;                 // FA3's Check_inf
      alpha[rh] = ex2((m[rh] - mc) * scl);
      negm[rh] = mn == NEG_INF ? 0.f : -fmaf(mn, scl, -8.f);
      m[rh] = mn;
    }
    float pv[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) pv[i] = ex2(fmaf(s[i], scl, negm[(i >> 1) & 1]));
    {
      float ls[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
      for (int i = 0; i < 32; ++i) ls[(i >> 1) & 1][(i >> 2) & 1] += pv[i];
      l[0] = fmaf(l[0], alpha[0], ls[0][0] + ls[0][1]);
      l[1] = fmaf(l[1], alpha[1], ls[1][0] + ls[1][1]);
    }
    u32 pa[2][4];
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const float* q = pv + 16 * nb;
      pa[nb][0] = e4m3x4(q[0], q[1], q[4], q[5]);
      pa[nb][1] = e4m3x4(q[2], q[3], q[6], q[7]);
      pa[nb][2] = e4m3x4(q[8], q[9], q[12], q[13]);
      pa[nb][3] = e4m3x4(q[10], q[11], q[14], q[15]);
    }
    bar_sync(1 + h, 128);
    float t[32];
    wg_fence();
    wg_n64<0>(t, pa[0], vd);
    wg_n64<1>(t, pa[1], vd + (VTB >> 4));
    wg_commit();
    wg_wait<0>();
    reg_fence(t);
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = fmaf(o[i], alpha[(i >> 1) & 1], t[i]);
    if (++ct * TT >= cur.len) {
      float lq[2];
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        float x = l[rh];
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        lq[rh] = x;
      }
      const long long slot = (long long)(c + cur.b) * KVH + h;
      float* wo = p.wo + slot * (64 * HD);
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int r = 16 * wgw + 8 * rh + g;
#pragma unroll
        for (int I = 0; I < 4; ++I)
          *(float4*)(wo + r * HD + 16 * I + 4 * tig) =
              make_float4(o[8 * I + 2 * rh], o[8 * I + 4 + 2 * rh], o[8 * I + 2 * rh + 1], o[8 * I + 5 + 2 * rh]);
        if (tig == 0) p.wml[slot * 64 + r] = make_float2(m[rh] == NEG_INF ? NEG_INF : fmaf(m[rh], scl, -8.f), lq[rh]);
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) o[i] = 0.f;
      m[0] = m[1] = NEG_INF;
      l[0] = l[1] = 0.f;
      ct = 0;
      if (++cs < nseg) {
        cur = seg[cs];
        load_q(cur.b);
      }
    }
    st = st + STG == ring_end ? ring_s : st + STG;
  }
  cp_wait<0>();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// ---- combine kernel: one CTA per (request, KV head, R rows), 128 threads ----
// R = 8, 4, 2 or 1 rows per CTA; S = 8 / R part lanes per row. Weights 2^(m - M) in FP32; O is summed over parts, then the lanes in a fixed order.
template <int R>
__global__ void __launch_bounds__(128) va_combine(const Params p) {
  constexpr int S = 8 / R;
  __shared__ float2 sml[CMAXP * R];
  __shared__ float sM[R], sL[R];
  __shared__ float4 sacc[R * S * 16];
  const int b = blockIdx.x, h = blockIdx.y, r0 = blockIdx.z * R;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int B = p.B, C = p.charge;
  asm volatile("griddepcontrol.wait;" ::: "memory");  // va_main's partials
  const int n0 = lane < B ? eff_len(p, clamp_len(p, lane)) : 0, n1 = lane + 32 < B ? eff_len(p, clamp_len(p, lane + 32)) : 0;
  int x0 = lane < B ? n0 + C : 0, x1 = lane + 32 < B ? n1 + C : 0;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y0 = __shfl_up_sync(0xffffffffu, x0, o), y1 = __shfl_up_sync(0xffffffffu, x1, o);
    if (lane >= o) { x0 += y0; x1 += y1; }
  }
  x1 += __shfl_sync(0xffffffffu, x0, 31);
  const u32 NU = (u32)__shfl_sync(0xffffffffu, x1, 31);
  const int xe = __shfl_sync(0xffffffffu, b < 32 ? x0 : x1, b & 31);
  const int nb = __shfl_sync(0xffffffffu, b < 32 ? n0 : n1, b & 31);
  const u32 G = (u32)p.G;
  const int cf = nb > 0 ? (int)(((u64)(xe - nb + 1) * G - 1) / NU) : 0;
  const int np = nb > 0 ? (int)(((u64)xe * G - 1) / NU) - cf + 1 : 0;
  for (int i = tid; i < np * R; i += 128) {
    const int jj = i / R, rr = i - jj * R, c = cf + jj;
    float2 v = make_float2(NEG_INF, 0.f);
    if ((u32)(c + 1) * NU / G > (u32)c * NU / G) v = p.wml[((long long)(c + b) * KVH + h) * 64 + r0 + rr];
    sml[i] = v;
  }
  __syncthreads();
  for (int rr = warp; rr < R; rr += 4) {
    float M = NEG_INF;
    for (int jj = lane; jj < np; jj += 32) M = fmaxf(M, sml[jj * R + rr].x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    float L = 0.f;
    for (int jj = lane; jj < np; jj += 32) {
      float2& v = sml[jj * R + rr];
      const float w = M == NEG_INF ? 0.f : ex2(v.x - M);
      v.x = w;
      L = fmaf(v.y, w, L);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) L += __shfl_xor_sync(0xffffffffu, L, o);
    if (lane == 0) { sM[rr] = M; sL[rr] = L; }
  }
  __syncthreads();
  const int ck = tid & 15, q = tid >> 4, rr = q / S, ps = q - rr * S, r = r0 + rr;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
  for (int jj = ps; jj < np; jj += S) {
    const float w = sml[jj * R + rr].x;
    if (w != 0.f) {
      const long long slot = (long long)(cf + jj + b) * KVH + h;
      const float4 v = *(const float4*)(p.wo + slot * (64 * HD) + r * HD + 4 * ck);
      acc.x = fmaf(v.x, w, acc.x); acc.y = fmaf(v.y, w, acc.y); acc.z = fmaf(v.z, w, acc.z); acc.w = fmaf(v.w, w, acc.w);
    }
  }
  if (S > 1) {
    sacc[(rr * S + ps) * 16 + ck] = acc;
    __syncthreads();
    if (ps == 0) {
#pragma unroll
      for (int k = 1; k < S; ++k) {
        const float4 v = sacc[(rr * S + k) * 16 + ck];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
    }
  }
  if (ps != 0) return;
  float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
  const float L = sL[rr];
  if (sM[rr] != NEG_INF && L > 0.f) {
    y.x = __fdiv_rn(acc.x, L); y.y = __fdiv_rn(acc.y, L); y.z = __fdiv_rn(acc.z, L); y.w = __fdiv_rn(acc.w, L);
  }
  __nv_bfloat162 lo = __floats2bfloat162_rn(y.x, y.y), hi = __floats2bfloat162_rn(y.z, y.w);
  uint2 ov;
  ov.x = *(u32*)&lo;
  ov.y = *(u32*)&hi;
  *(uint2*)(p.out + ((long long)(b * LQ + (r >> 3)) * QH + 8 * h + (r & 7)) * HD + 4 * ck) = ov;
}
}  // namespace va
static int g_grid = 0;
int va_init() {
  if (cudaFuncSetAttribute(va::va_main, cudaFuncAttributeMaxDynamicSharedMemorySize, va::SMEM) != cudaSuccess) return -1;
  int dev = 0, sms = 0, occ = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return -2;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return -3;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, va::va_main, va::NT, va::SMEM) != cudaSuccess) return -4;
  g_grid = sms * occ;
  return g_grid;
}
int64_t va_ws_bytes(int G, int maxb) { return (int64_t)(G + maxb) * va::KVH * 64 * (va::HD + 2) * 4; }
int va_run(int64_t q, int64_t k, int64_t v, int64_t pt, int64_t lens, int64_t ws, int64_t out, int64_t pt_stride,
           int B, int G, int charge, int max_len, int maxb, int rows, int window, double scl, int64_t stream_) {
  if (B < 1 || B > va::MAXB || B > maxb || G < 1 || G > va::CMAXP) return -1;
  va::Params p;
  p.q = (const unsigned char*)q;
  p.k = (const unsigned char*)k;
  p.v = (const unsigned char*)v;
  p.pt = (const int*)pt;
  p.lens = (const int*)lens;
  p.wo = (float*)ws;
  p.wml = (float2*)((float*)ws + (int64_t)(G + maxb) * va::KVH * 64 * va::HD);
  p.out = (__nv_bfloat16*)out;
  p.pt_stride = pt_stride;
  p.B = B;
  p.G = G;
  p.charge = charge;
  p.max_len = max_len;
  p.rows = rows;
  p.window = window;
  p.scl = (float)scl;
  cudaStream_t stream = (cudaStream_t)stream_;
  static int pdl = 1;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  auto launch = [&](auto kern, dim3 grid, int threads, int smem) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    if (pdl) {
      cfg.attrs = attr;
      cfg.numAttrs = 1;
    }
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, p);
    if (err != cudaSuccess && pdl) {
      (void)cudaGetLastError();
      pdl = 0;
      cfg.attrs = nullptr;
      cfg.numAttrs = 0;
      err = cudaLaunchKernelEx(&cfg, kern, p);
    }
    return err;
  };
  launch(va::va_main, dim3(G), va::NT, va::SMEM);
  if (B >= 16) launch(va::va_combine<8>, dim3(B, va::KVH, 8), 128, 0);
  else if (B >= 8) launch(va::va_combine<4>, dim3(B, va::KVH, 16), 128, 0);
  else if (B >= 4) launch(va::va_combine<2>, dim3(B, va::KVH, 32), 128, 0);
  else launch(va::va_combine<1>, dim3(B, va::KVH, 64), 128, 0);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
