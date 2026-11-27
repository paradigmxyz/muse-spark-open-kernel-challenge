// Target-verify attention for Muse Spark on SM90 (16 q / 2 KV heads of dim 64, 8 tokens per request, FP8 KV cache,
// page size 1). nv::nvs: one CTA per (request, KV head, split); warpgroup 0 gathers K/V, 1-2 run FA3's FP8 online
// softmax; the last split also stores the new K/V rows. CL=0 writes partials for a merge kernel, CL=1 merges a 2-CTA
// cluster. vtk::verify (batch 1, window 2048): one 16-CTA cluster per (token, KV head).
// Port of the nvs and vtk kernels of github.com/tech-cosmos/okc-muse-kernels (muse_attention_decode/submission.py):
//
// MIT License
//
// Copyright (c) 2026 Shivam Raj
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
__device__ __forceinline__ float al_bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float2 al_rope_stock(float a, float b, float c, float s, float rs) {
  const float an = al_bf16r(__fmul_rn(a, rs)), bn = al_bf16r(__fmul_rn(b, rs));
  return make_float2(al_bf16r(__fmaf_rn(an, c, -__fmul_rn(bn, s))), al_bf16r(__fmaf_rn(an, s, __fmul_rn(bn, c))));
}
// Stock QK-norm without RoPE (FusedQKNorm on full-attention layers): BF16(x * rs).
__device__ __forceinline__ float2 al_norm_rope(bool rope, float a, float b, float c, float s, float rs) {
  return rope ? al_rope_stock(a, b, c, s, rs) : make_float2(al_bf16r(__fmul_rn(a, rs)), al_bf16r(__fmul_rn(b, rs)));
}
#include <stdint.h>
namespace nv {
constexpr int BN = 64, HD = 64, MR = 64, PFD = 4;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t mdesc(uint32_t addr, uint32_t sbo, uint32_t mode) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(sbo >> 4) << 32) | ((uint64_t)mode << 62);
}
__device__ __forceinline__ uint32_t swz64(uint32_t o) { return o ^ (((o >> 7) & 3) << 4); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
template <int N> __device__ __forceinline__ void fence_regs(uint32_t (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");
}
#define D32(a) "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]), \
    "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11]), "+f"(a[12]), "+f"(a[13]), "+f"(a[14]), "+f"(a[15]), \
    "+f"(a[16]), "+f"(a[17]), "+f"(a[18]), "+f"(a[19]), "+f"(a[20]), "+f"(a[21]), "+f"(a[22]), "+f"(a[23]), \
    "+f"(a[24]), "+f"(a[25]), "+f"(a[26]), "+f"(a[27]), "+f"(a[28]), "+f"(a[29]), "+f"(a[30]), "+f"(a[31])
#define R32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
__device__ __forceinline__ void qk_k32(float (&s)[32], uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " R32 ", %32, %33, p, 1, 1;\n}\n"
               : D32(s) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void pv8_k32(float (&o)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " R32 ", {%32,%33,%34,%35}, %36, 1, 1, 1;\n"
               : D32(o) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
__device__ __forceinline__ uint32_t pack_e4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ void mb_init(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t par) {
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n"
               ::"r"(smem_u32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
template <int NS> struct Smem {
  alignas(1024) uint8_t k[NS][BN * 128];
  alignas(1024) uint8_t vs[NS][BN * 128];
  alignas(1024) uint8_t vt[NS][2][HD * BN];
  alignas(1024) uint8_t q[2][MR * HD];
  int ptr[8][2 * BN];
  uint64_t ready[NS], empty[NS];
  int lim2[8][2];
  float xo[128 * 36];
  alignas(128) float xo2[128 * 36];
  uint64_t clbar;
  alignas(1024) uint8_t knew[BN * 128];
  alignas(1024) uint8_t vtnew[2][HD * BN];
};
__device__ __forceinline__ uint32_t vsw(int r) { return r & 7; }
struct Range { int b, lo, hi, n, seq; };
__device__ __forceinline__ Range rng(const int* __restrict__ seq, int b, int split, int ch, int win) {
  Range r;
  r.b = b;
  r.seq = seq[b] - 8;
  const int base = win > 0 ? max(r.seq - (win - 1), 0) : 0;
  r.lo = base + split * ch;
  r.hi = min(r.lo + ch, r.seq);
  r.n = r.hi > r.lo ? (r.hi - r.lo + BN - 1) / BN : 0;
  return r;
}
__device__ __forceinline__ void cp4ca(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
template <int NS, int LAG>
__device__ __forceinline__ void producer(Smem<NS>& sm, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                         const int* __restrict__ pt, Range r0, Range r1, int H, int maxp) {
  const int tid = threadIdx.x;
  const int total = r0.n;
  const int* ptr = pt + (long long)r0.b * maxp;
  auto stage = [&](int j) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const Range& rg = c ? r1 : r0;
      const int kb = rg.lo + j * BN;
      if (kb + tid < rg.hi) cp4ca(smem_u32(&sm.ptr[j & 7][c * BN + tid]), ptr + kb + tid);
      if (kb + tid + 32 < rg.hi) cp4ca(smem_u32(&sm.ptr[j & 7][c * BN + tid + 32]), ptr + kb + tid + 32);
      if (tid == 0) sm.lim2[j & 7][c] = rg.hi - 1 - kb;
    }
  };
  if (tid < 32)
      for (int j = 0; j < min(PFD, total); ++j) stage(j);
  cp_commit();
  cp_wait<0>();
  asm volatile("bar.sync 1, 128;" ::: "memory");
  const int grow = tid >> 3;
  const uint32_t kdst = smem_u32(&sm.k[0][0]) + grow * 128, vdst = smem_u32(&sm.vs[0][0]) + grow * 128;
  const int lane = tid & 31;
  const int ch = tid & 7, cc = ch >> 2;
  const int nmine = cc ? r1.n : r0.n;
  const uint8_t* kcb = kc + H * HD + (ch & 3) * 16;
  const uint8_t* vcb = vc + H * HD + (ch & 3) * 16;
  for (int i = 0; i < total + LAG; ++i) {
    if (i < total) {
      const int s = i % NS;
      int cr[4];
      if (i < nmine) {
        const int lim = sm.lim2[i & 7][cc];
#pragma unroll
        for (int j = 0; j < 4; ++j) cr[j] = sm.ptr[i & 7][cc * BN + min(grow + 16 * j, lim)];
      }
      if (tid < 32 && i + PFD < total) stage(i + PFD);
      mb_wait(&sm.empty[s], ((i / NS) & 1) ^ 1);
      if (i < nmine) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = grow + 16 * j;
          const long long off = (long long)cr[j] * 128;
          cp16(kdst + s * (BN * 128) + 16 * j * 128 + ((ch ^ (r & 7)) << 4), kcb + off);
          cp16(vdst + s * (BN * 128) + 16 * j * 128 + ((ch ^ vsw(r)) << 4), vcb + off);
        }
      }
    }
    cp_commit();
    if (i >= LAG) {
      const int s = (i - LAG) % NS;
      cp_wait<LAG>();
      asm volatile("bar.sync 1, 128;" ::: "memory");
      {
        const uint32_t vsb = smem_u32(&sm.vs[s][0]), vtb = smem_u32(&sm.vt[s][0][0]);
        const int wq = tid >> 5, mi = lane >> 3, ri = lane & 7;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int u = wq * 4 + q, gg = u & 3, hc = u >> 2;
          const int r = 16 * gg + (mi & 1) * 8 + ri, cc = 2 * hc + (mi >> 1);
          uint32_t R0, R1, R2, R3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3) : "r"(vsb + r * 128 + ((cc ^ (r & 7)) << 4)));
          const uint32_t S0 = prmt(R0, R1, 0x6420), S1 = prmt(R0, R1, 0x7531);
          const uint32_t S2 = prmt(R2, R3, 0x6420), S3 = prmt(R2, R3, 0x7531);
          const int d = 32 * (hc & 1) + 16 * (mi >> 1) + 2 * ri + (mi & 1);
          const uint32_t o = (uint32_t)(hc >> 1) * (HD * BN) + swz64(d * 64 + 16 * gg);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                       :: "r"(vtb + o), "r"(S0), "r"(S1), "r"(S2), "r"(S3) : "memory");
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if ((tid & 31) == 0) mb_arrive(&sm.ready[s]);
    }
  }
}
__device__ __forceinline__ void softmax(float (&s)[32], float (&m)[2], float (&l)[2], uint32_t (&p)[8],
                                        float (&alpha)[2], float scale) {
  float mx0 = s[0], mx1 = s[2];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
  float mn0 = fmaxf(m[0], mx0 * scale), mn1 = fmaxf(m[1], mx1 * scale);
  alpha[0] = ex2(m[0] - mn0); alpha[1] = ex2(m[1] - mn1);
  m[0] = mn0; m[1] = mn1;
  const float off = 8.f;
  const float o0 = mn0 - off, o1 = mn1 - off;
  float e[32], l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    e[j * 4 + 0] = ex2(fmaf(s[j * 4 + 0], scale, -o0)); e[j * 4 + 1] = ex2(fmaf(s[j * 4 + 1], scale, -o0));
    e[j * 4 + 2] = ex2(fmaf(s[j * 4 + 2], scale, -o1)); e[j * 4 + 3] = ex2(fmaf(s[j * 4 + 3], scale, -o1));
    l0 += e[j * 4 + 0] + e[j * 4 + 1]; l1 += e[j * 4 + 2] + e[j * 4 + 3];
  }
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int b0 = 16 * kk;
    p[kk * 4 + 0] = pack_e4(e[b0 + 0], e[b0 + 1], e[b0 + 4], e[b0 + 5]);
    p[kk * 4 + 1] = pack_e4(e[b0 + 2], e[b0 + 3], e[b0 + 6], e[b0 + 7]);
    p[kk * 4 + 2] = pack_e4(e[b0 + 8], e[b0 + 9], e[b0 + 12], e[b0 + 13]);
    p[kk * 4 + 3] = pack_e4(e[b0 + 10], e[b0 + 11], e[b0 + 14], e[b0 + 15]);
  }
  l[0] = l[0] * alpha[0] + l0; l[1] = l[1] * alpha[1] + l1;
}
__device__ __forceinline__ void rescale(float (&o)[32], const float (&alpha)[2]) {
#pragma unroll
  for (int j = 0; j < 8; ++j) { o[j * 4 + 0] *= alpha[0]; o[j * 4 + 1] *= alpha[0]; o[j * 4 + 2] *= alpha[1]; o[j * 4 + 3] *= alpha[1]; }
}
__device__ __forceinline__ void issue_qk(float (&s)[32], uint32_t qa, uint32_t ka) {
  wg_fence();
  qk_k32(s, mdesc(qa, 512, 2), mdesc(ka, 1024, 1), 0);
  qk_k32(s, mdesc(qa + 32, 512, 2), mdesc(ka + 32, 1024, 1), 1);
  wg_commit();
}
__device__ __forceinline__ void issue_pv(float (&o)[32], const uint32_t (&p)[8], uint32_t va) {
  wg_fence();
  pv8_k32(o, p[0], p[1], p[2], p[3], mdesc(va, 512, 2));
  pv8_k32(o, p[4], p[5], p[6], p[7], mdesc(va + 32, 512, 2));
  wg_commit();
}
__device__ __forceinline__ void mask(float (&s)[32], int lane, int nvalid, int thr0) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = j * 8 + (lane & 3) * 2;
    if (col >= nvalid || col < thr0) s[j * 4 + 0] = -INFINITY;
    if (col + 1 >= nvalid || col + 1 < thr0) s[j * 4 + 1] = -INFINITY;
    if (col >= nvalid || col < thr0 + 1) s[j * 4 + 2] = -INFINITY;
    if (col + 1 >= nvalid || col + 1 < thr0 + 1) s[j * 4 + 3] = -INFINITY;
  }
}
template <int NS, int CL>
__device__ __forceinline__ void consumer(Smem<NS>& sm, int h, const __nv_bfloat16* __restrict__ qkv,
                                         const float* __restrict__ cs, Range rg, int split, int S, int qkv_w,
                                         float scale, int win, float* __restrict__ pacc, float* __restrict__ pml,
                                         uint8_t* __restrict__ kc,
                                         uint8_t* __restrict__ vc, const long long* __restrict__ loc, float ksv,
                                         float vsv, int H, int total, int npp, __nv_bfloat16* __restrict__ out,
                                         const long long* __restrict__ qpos, long long skip) {
  const int tid = threadIdx.x & 127, lane = tid & 31, w = tid >> 5;
  // Ping-pong: the two consumers' softmaxes of their first npp tiles alternate (consumer 0 first), so one's MUFU
  // work runs under the other's QK^T wait and rescale; the schedule changes, no arithmetic. Barriers 6 / 7.
  auto turn = [&](int k) { if (k < npp) asm volatile("bar.sync %0, 256;" ::"r"(6 + h) : "memory"); };
  auto pass = [&](int k) { if (k < npp - h) asm volatile("bar.arrive %0, 256;" ::"r"(7 - h) : "memory"); };
  const int HH = H;
  const bool isnew = split == S - 1 && h == 1;
  const uint32_t qa = smem_u32(&sm.q[h][0]);
  const int n = rg.n, lo = rg.lo, hi = rg.hi, b = rg.b;
  {
    const int r = tid >> 1, half = tid & 1;
    const long long pos = qpos[b * 8 + (r >> 3)];
    const __nv_bfloat16* src = qkv + (long long)(b * 8 + (r >> 3)) * qkv_w + (HH * 8 + (r & 7)) * HD + half * 32;
    uint4 raw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) raw[j] = reinterpret_cast<const uint4*>(src)[j];
    float4 cv[4] = {}, sv[4] = {};
    if (cs) {
      const float4* cp = reinterpret_cast<const float4*>(cs + (long long)pos * HD + half * 16);
#pragma unroll
      for (int j = 0; j < 4; ++j) { cv[j] = cp[j]; sv[j] = cp[j + 8]; }
    }
    float x[32], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&raw[j]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(hp[k]);
        x[j * 8 + 2 * k] = f.x; x[j * 8 + 2 * k + 1] = f.y;
        ss += f.x * f.x + f.y * f.y;
      }
    }
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    const float rs = rsqrtf(ss / HD + 1e-5f);
    const float* cf = reinterpret_cast<const float*>(cv);
    const float* sf = reinterpret_cast<const float*>(sv);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float a = x[2 * i], bb = x[2 * i + 1];
      { const float2 r_ = al_norm_rope(cs != nullptr, a, bb, cf[i], sf[i], rs); x[2 * i] = r_.x; x[2 * i + 1] = r_.y; }
    }
    uint32_t pk[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) pk[j] = pack_e4(x[4 * j], x[4 * j + 1], x[4 * j + 2], x[4 * j + 3]);
    if (isnew) {
      const int t = tid >> 4, d0 = (tid & 15) * 4, tok = b * 8 + t;
      const long long npos = qpos[tok];
      const __nv_bfloat16* kp = qkv + (long long)tok * qkv_w + (16 + HH) * HD + d0;
      const uint2 kr = *reinterpret_cast<const uint2*>(kp), vr = *reinterpret_cast<const uint2*>(kp + 2 * HD);
      float2 c2 = {}, s2 = {};
      if (cs) {
        c2 = *reinterpret_cast<const float2*>(cs + (long long)npos * HD + d0 / 2);
        s2 = *reinterpret_cast<const float2*>(cs + (long long)npos * HD + 32 + d0 / 2);
      }
      const long long slot = loc[tok];
      const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
      const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
      const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
      const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
      float kss = k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) kss += __shfl_xor_sync(0xffffffff, kss, o);
      const float krs = rsqrtf(kss / HD + 1e-5f);
      const float2 kr0_ = al_norm_rope(cs != nullptr, k01.x, k01.y, c2.x, s2.x, krs), kr1_ = al_norm_rope(cs != nullptr, k23.x, k23.y, c2.y, s2.y, krs);
      const uint32_t kq = ksv == 1.f ? pack_e4(kr0_.x, kr0_.y, kr1_.x, kr1_.y)
          : pack_e4(al_bf16r(kr0_.x / ksv), al_bf16r(kr0_.y / ksv), al_bf16r(kr1_.x / ksv), al_bf16r(kr1_.y / ksv));
      const uint32_t vq = pack_e4(al_bf16r(v01.x / vsv), al_bf16r(v01.y / vsv), al_bf16r(v23.x / vsv), al_bf16r(v23.y / vsv));
      if (slot != skip) {
        *reinterpret_cast<uint32_t*>(kc + slot * 128 + HH * HD + d0) = kq;
        *reinterpret_cast<uint32_t*>(vc + slot * 128 + HH * HD + d0) = vq;
      }
      {
        const uint4 z = make_uint4(0, 0, 0, 0);
        uint4* vz = reinterpret_cast<uint4*>(&sm.vtnew[h][0]);
        vz[tid] = z; vz[tid + 128] = z;
        {
          uint4* kz = reinterpret_cast<uint4*>(&sm.knew[8 * 128]);
          for (int e = tid; e < 448; e += 128) kz[e] = z;
        }
        asm volatile("bar.sync %0, 128;" ::"r"(2 + h) : "memory");
        const int c = h * 4 + (d0 >> 4);
        *reinterpret_cast<uint32_t*>(&sm.knew[t * 128 + ((c ^ (t & 7)) << 4) + (d0 & 15)]) = kq;
#pragma unroll
        for (int e = 0; e < 4; ++e)
            sm.vtnew[h][swz64((d0 + e) * 64) + 4 * (t >> 1) + (t & 1)] = (uint8_t)(vq >> (8 * e));
      }
    }
    uint8_t* qd = &sm.q[h][0];
    *reinterpret_cast<uint4*>(qd + swz64(r * 64 + half * 32)) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    *reinterpret_cast<uint4*>(qd + swz64(r * 64 + half * 32 + 16)) = make_uint4(pk[4], pk[5], pk[6], pk[7]);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" ::"r"(2 + h) : "memory");
  }
  float o[32], s[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, alpha[2];
  uint32_t pa[8], pb[8];
  const int thr = win > 0 ? rg.seq - (win - 1) + 2 * w - lo : -(1 << 30);
  bool newdone = false;
  if (h == 1 && npp > 0) asm volatile("bar.arrive 6, 256;" ::: "memory");
  if (isnew) {
    issue_qk(s, qa, smem_u32(&sm.knew[0]) + h * 64);
    wg_wait<0>();
    fence_regs(s);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + (lane & 3) * 2;
      if (col > 2 * w) s[j * 4 + 0] = -INFINITY;
      if (col + 1 > 2 * w) s[j * 4 + 1] = -INFINITY;
      if (col > 2 * w + 1) s[j * 4 + 2] = -INFINITY;
      if (col + 1 > 2 * w + 1) s[j * 4 + 3] = -INFINITY;
    }
    softmax(s, m, l, pa, alpha, scale);
    fence_regs(pa);
    issue_pv(o, pa, smem_u32(&sm.vtnew[h][0]));
    wg_wait<0>();
    fence_regs(o);
    newdone = true;
  }
  if (n > 0) {
    mb_wait(&sm.ready[0], 0);
    issue_qk(s, qa, smem_u32(&sm.k[0][0]) + h * 64);
    wg_wait<0>();
    fence_regs(s);
    if (hi - lo < BN || thr + 1 > 0) mask(s, lane, hi - lo, thr);
    turn(0);
    fence_regs(s);
    softmax(s, m, l, pa, alpha, scale);
    fence_regs(pa);
    pass(0);
    if (newdone) { rescale(o, alpha); fence_regs(o); }
    auto step = [&](uint32_t (&pin)[8], uint32_t (&pout)[8], int i) {
      const int sp = (i - 1) % NS, sc = i % NS;
      mb_wait(&sm.ready[sc], (i / NS) & 1);
      issue_qk(s, qa, smem_u32(&sm.k[sc][0]) + h * 64);
      fence_regs(pin);
      issue_pv(o, pin, smem_u32(&sm.vt[sp][h][0]));
      wg_wait<1>();
      fence_regs(s);
      const int nv = hi - lo - i * BN;
      if (nv < BN || thr + 1 - i * BN > 0) mask(s, lane, nv, thr - i * BN);
      turn(i);
      fence_regs(s);
      softmax(s, m, l, pout, alpha, scale);
      fence_regs(pout);
      pass(i);
      wg_wait<0>();
      fence_regs(o);
      if (lane == 0) mb_arrive(&sm.empty[sp]);
      rescale(o, alpha);
      fence_regs(o);
    };
    auto last = [&](uint32_t (&pin)[8]) {
      const int sp = (n - 1) % NS;
      fence_regs(pin);
      issue_pv(o, pin, smem_u32(&sm.vt[sp][h][0]));
      wg_wait<0>();
      fence_regs(o);
      if (lane == 0) mb_arrive(&sm.empty[sp]);
    };
    int i = 1;
    for (; i + 1 < n; i += 2) { step(pa, pb, i); step(pb, pa, i + 1); }
    if (i < n) { step(pa, pb, i); last(pb); } else last(pa);
  }
  l[0] += __shfl_xor_sync(0xffffffff, l[0], 1); l[0] += __shfl_xor_sync(0xffffffff, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffff, l[1], 1); l[1] += __shfl_xor_sync(0xffffffff, l[1], 2);
  for (int i = n; i < total; ++i) {
    mb_wait(&sm.ready[i % NS], (i / NS) & 1);
    if (lane == 0) mb_arrive(&sm.empty[i % NS]);
  }
  if (h == 1) {
    float4* xo = reinterpret_cast<float4*>(&sm.xo[tid * 36]);
#pragma unroll
    for (int j = 0; j < 8; ++j) xo[j] = make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
    xo[8] = make_float4(m[0], m[1], l[0], l[1]);
    asm volatile("bar.sync 4, 256;" ::: "memory");
    return;
  }
  uint32_t rank = 0;
  __nv_bfloat162 gr[2][8];
  float2 gt[2][8];
  if (CL) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    if ((w >> 1) == (int)rank) {
      const int ra = w * 16 + (lane >> 2);
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const __nv_bfloat16* g = qkv + (long long)(b * 8 + (ra >> 3) + t) * qkv_w + 20 * HD +
                                 (H * 8 + (ra & 7)) * HD + (lane & 3) * 2;
#pragma unroll
        for (int j = 0; j < 8; ++j) gr[t][j] = *reinterpret_cast<const __nv_bfloat162*>(g + j * 8);
      }
    }
  }
  asm volatile("bar.sync 4, 256;" ::: "memory");
  {
    const float4* xo = reinterpret_cast<const float4*>(&sm.xo[tid * 36]);
    const float4 x = xo[8];
    const float mn0 = fmaxf(m[0], x.x), mn1 = fmaxf(m[1], x.y);
    const float a0 = ex2(m[0] - mn0), b0 = ex2(x.x - mn0), a1 = ex2(m[1] - mn1), b1 = ex2(x.y - mn1);
    m[0] = mn0; m[1] = mn1;
    l[0] = l[0] * a0 + x.z * b0; l[1] = l[1] * a1 + x.w * b1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float4 y = xo[j];
      o[4 * j + 0] = o[4 * j + 0] * a0 + y.x * b0; o[4 * j + 1] = o[4 * j + 1] * a0 + y.y * b0;
      o[4 * j + 2] = o[4 * j + 2] * a1 + y.z * b1; o[4 * j + 3] = o[4 * j + 3] * a1 + y.w * b1;
    }
  }
  if (CL) {
    if ((w >> 1) != (int)rank) {
      float4* xl = reinterpret_cast<float4*>(&sm.xo2[tid * 36]);
#pragma unroll
      for (int j = 0; j < 8; ++j) xl[j] = make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
      xl[8] = make_float4(m[0], m[1], l[0], l[1]);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      asm volatile("bar.sync 5, 64;" ::: "memory");
      if ((tid & 63) == 0) {
        const uint32_t src = smem_u32(&sm.xo2[tid * 36]);
        uint32_t dst = src, bar = smem_u32(&sm.clbar);
        asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(dst) : "r"(rank ^ 1));
        asm volatile("mapa.shared::cluster.u32 %0, %0, %1;" : "+r"(bar) : "r"(rank ^ 1));
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     ::"r"(dst), "r"(src), "n"(64 * 36 * 4), "r"(bar) : "memory");
        asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;" ::: "memory");
      }
      return;
    }
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 g = __bfloat1622float2(gr[t][j]);
        gt[t][j] = make_float2(__fdividef(1.f, 1.f + __expf(-g.x)), __fdividef(1.f, 1.f + __expf(-g.y)));
      }
    fence_regs(*reinterpret_cast<float(*)[32]>(&gt[0][0]));
    asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n@!p bra W;\n}\n"
                 ::"r"(smem_u32(&sm.clbar)) : "memory");
    const float4* xo = reinterpret_cast<const float4*>(&sm.xo2[tid * 36]);
    const float4 x = xo[8];
    const float mn0 = fmaxf(m[0], x.x), mn1 = fmaxf(m[1], x.y);
    const float a0 = ex2(m[0] - mn0), b0 = ex2(x.x - mn0), a1 = ex2(m[1] - mn1), b1 = ex2(x.y - mn1);
    const float l0 = l[0] * a0 + x.z * b0, l1 = l[1] * a1 + x.w * b1;
    const float f0 = __fdividef(vsv, l0), f1 = __fdividef(vsv, l1);
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float4 y = xo[j];
      o[4 * j + 0] = al_bf16r((o[4 * j + 0] * a0 + y.x * b0) * f0); o[4 * j + 1] = al_bf16r((o[4 * j + 1] * a0 + y.y * b0) * f0);
      o[4 * j + 2] = al_bf16r((o[4 * j + 2] * a1 + y.z * b1) * f1); o[4 * j + 3] = al_bf16r((o[4 * j + 3] * a1 + y.w * b1) * f1);
      s0 += o[4 * j] * o[4 * j] + o[4 * j + 1] * o[4 * j + 1];
      s1 += o[4 * j + 2] * o[4 * j + 2] + o[4 * j + 3] * o[4 * j + 3];
    }
    s0 += __shfl_xor_sync(0xffffffff, s0, 1); s0 += __shfl_xor_sync(0xffffffff, s0, 2);
    s1 += __shfl_xor_sync(0xffffffff, s1, 1); s1 += __shfl_xor_sync(0xffffffff, s1, 2);
    const float r0 = rsqrtf(s0 / HD + 1e-5f), r1 = rsqrtf(s1 / HD + 1e-5f);
    const int ra = w * 16 + (lane >> 2);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      __nv_bfloat16* dsto = out + (long long)(b * 8 + (ra >> 3) + t) * (16 * HD) + (H * 8 + (ra & 7)) * HD +
                            (lane & 3) * 2;
      const float rr = t ? r1 : r0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 g = gt[t][j];
        const __nv_bfloat162 v = __floats2bfloat162_rn(o[4 * j + 2 * t] * rr * g.x, o[4 * j + 2 * t + 1] * rr * g.y);
        *reinterpret_cast<__nv_bfloat162*>(dsto + j * 8) = v;
      }
    }
    return;
  }
  const long long part = (((long long)b * 2 + H) * S + split) * MR;
  const int ra = w * 16 + (lane >> 2);
  float* pa0 = pacc + (part + ra) * HD;
  float* pa1 = pa0 + 8 * HD;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = j * 8 + (lane & 3) * 2;
    *reinterpret_cast<float2*>(pa0 + col) = make_float2(o[j * 4 + 0], o[j * 4 + 1]);
    *reinterpret_cast<float2*>(pa1 + col) = make_float2(o[j * 4 + 2], o[j * 4 + 3]);
  }
  if ((lane & 3) == 0) {
    const float off = 8.f;
    *reinterpret_cast<float2*>(pml + (part + ra) * 2) = make_float2(m[0] - off, l[0]);
    *reinterpret_cast<float2*>(pml + (part + ra + 8) * 2) = make_float2(m[1] - off, l[1]);
  }
}
template <int NS, int LAG, int CL>
__global__ void __launch_bounds__(384, 1) nvs(const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ cs,
                                              uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
                                              float ksv, float vsv,
                                              const long long* __restrict__ loc, const int* __restrict__ pt,
                                              const int* __restrict__ seq, float* __restrict__ pacc,
                                              float* __restrict__ pml, float qk_scale, int S, int ch, int maxp,
                                              int qkv_w, int win, __nv_bfloat16* __restrict__ out,
                                              const long long* __restrict__ qpos, long long skip) {
  // Page-table entries are staged PFD tiles ahead and must have landed LAG tiles later.
  static_assert(LAG < PFD && LAG < NS, "pipeline depth");
  extern __shared__ __align__(1024) uint8_t smraw[];
  Smem<NS>& sm = *reinterpret_cast<Smem<NS>*>((reinterpret_cast<uintptr_t>(smraw) + 1023) & ~uintptr_t(1023));
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, wg = tid >> 7;
  if (tid == 0) {
    for (int i = 0; i < NS; ++i) { mb_init(&sm.ready[i], 4); mb_init(&sm.empty[i], 8); }
    if (CL) {
      mb_init(&sm.clbar, 1);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(&sm.clbar)), "n"(64 * 36 * 4) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (CL) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  } else {
    __syncthreads();
  }
  const int split = blockIdx.x % S;
  const int H = (blockIdx.x / S) & 1, bb = blockIdx.x / (2 * S);
  // ch 0 (full layers): this request's cached keys in S chunks of whole 128-key tile pairs.
  if (ch == 0) ch = (seq[bb] - 8 + 128 * S - 1) / (128 * S) * 128;
  const Range r0 = rng(seq, bb, 2 * split, ch / 2, win), r1 = rng(seq, bb, 2 * split + 1, ch / 2, win);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(40));
    producer<NS, LAG>(sm, kc, vc, pt, r0, r1, H, maxp);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(160));
    consumer<NS, CL>(sm, wg - 1, qkv, cs, wg == 1 ? r0 : r1, split, S, qkv_w, qk_scale * ksv, win, pacc, pml, kc, vc,
                 loc, ksv, vsv, H, r0.n, r1.n, out, qpos, skip);
  }
}
}
// win 0: full-attention layers (every key; ch 0 sizes chunks in-kernel; empty cs: no RoPE), with a deeper ring.
constexpr int NS = 5, LAG = 2, NS_FULL = 6, LAG_FULL = 3;
void nvs(torch::Tensor qkv, torch::Tensor cs, torch::Tensor pos, torch::Tensor kc, torch::Tensor vc, torch::Tensor loc,
         torch::Tensor pt, torch::Tensor seq, torch::Tensor pacc, torch::Tensor pml, torch::Tensor out, double qk_scale,
         int64_t S, int64_t ch, int64_t win, int64_t cl, int64_t skip) {
  TORCH_CHECK(qkv.stride(-1) == 1 && pt.stride(-1) == 1 && kc.stride(0) == 128 && vc.stride(0) == 128 &&
              (cs.numel() == 0 || cs.size(-1) == 64));
  TORCH_CHECK(pos.scalar_type() == at::kLong && loc.scalar_type() == at::kLong && pt.scalar_type() == at::kInt &&
              seq.scalar_type() == at::kInt && (!cl || S == 2));
  auto f = win > 0 ? (cl ? &nv::nvs<NS, LAG, 1> : &nv::nvs<NS, LAG, 0>)
                   : (cl ? &nv::nvs<NS_FULL, LAG_FULL, 1> : &nv::nvs<NS_FULL, LAG_FULL, 0>);
  const int smem = (int)(win > 0 ? sizeof(nv::Smem<NS>) : sizeof(nv::Smem<NS_FULL>)) + 1024;
  C10_CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(S * seq.size(0) * 2));
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = cl ? 1 : 0;
  const float* csp = cs.numel() ? (const float*)cs.data_ptr() : nullptr;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, f,
      (const __nv_bfloat16*)qkv.data_ptr(), csp, (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(),
      1.f, 1.f, (const long long*)loc.data_ptr(), (const int*)pt.data_ptr(), (const int*)seq.data_ptr(),
      (float*)pacc.data_ptr(), (float*)pml.data_ptr(), (float)qk_scale, (int)S, (int)ch, (int)pt.stride(0),
      (int)qkv.stride(0), (int)win, (__nv_bfloat16*)out.data_ptr(), (const long long*)pos.data_ptr(), (long long)skip));
}
namespace vtk {
constexpr int L = 8, HQ = 16, HKV = 2, D = 64, W = 2048, QKV_W = (2 * HQ + 2 * HKV) * D;
__device__ __forceinline__ unsigned pk8(float hi, float lo) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void mma8(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                     unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned mapa(unsigned addr, unsigned cta) {
  unsigned r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(cta));
  return r;
}
__device__ __forceinline__ void sa4(unsigned addr, unsigned mbar, float a, float b, float c, float d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
               ::"r"(addr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(mbar) : "memory");
}
__device__ __forceinline__ void sa2(unsigned addr, unsigned mbar, float a, float b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];"
               ::"r"(addr), "f"(a), "f"(b), "r"(mbar) : "memory");
}
__device__ __forceinline__ float bf(unsigned short x) { return __uint_as_float((unsigned)x << 16); }
__global__ void __launch_bounds__(128) verify(const unsigned short* __restrict__ qkv, const float* __restrict__ cs,
                                              unsigned char* kc, unsigned char* vc, const int* __restrict__ pt,
                                              const int* __restrict__ seqs, const long* __restrict__ loc,
                                              float kscale, float vscale,
                                              __nv_bfloat16* __restrict__ out, int MP, float qk_scale, long skip) {
  __shared__ __align__(16) float racc[16][D];
  __shared__ __align__(16) float rml[16][2];
  __shared__ __align__(16) float lpart[2][4][8][D];
  __shared__ __align__(16) float lml[2][4][8][2];
  __shared__ __align__(8) unsigned long long mbar;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int h = (blockIdx.x >> 4) & 1, wk = warp;
  const int tok = blockIdx.x >> 5, b = tok / L, jt = tok % L;
  unsigned rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const unsigned mb = (unsigned)__cvta_generic_to_shared(&mbar);
  if (threadIdx.x == 0 && rank < 8) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.mbarrier_init.release.cluster;" ::"r"(mb) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mb), "r"(16 * (16 * 16 + 8)) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const unsigned short* qp = qkv + (long)tok * QKV_W + (h * 8 + g) * D + 16 * c;
  const uint4 qa = *(const uint4*)qp, qb = *(const uint4*)(qp + 8);
  const bool newer = rank == 15 && wk == 3;
  const unsigned gw = *(const unsigned*)(qkv + (long)tok * QKV_W + (HQ + 2 * HKV) * D + (h * 8 + (rank & 7)) * D + 2 * lane);
  const long nloc = loc[tok];
  const float rks = 1.f / kscale, rvs = 1.f / vscale;
  int seq = seqs[b] - L;
  unsigned nkw[L], nvw[L];
  float nco[L], nsi[L];
#pragma unroll
  for (int n = 0; n < L; ++n) {
    const int nn = min(n, jt);
    const unsigned short* kp = qkv + (long)(b * L + nn) * QKV_W + (HQ + h) * D + 2 * lane;
    nkw[n] = newer ? *(const unsigned*)kp : 0u; nvw[n] = newer ? *(const unsigned*)(kp + HKV * D) : 0u;
    nco[n] = newer ? cs[(long)(seq + nn) * D + lane] : 0.f; nsi[n] = newer ? cs[(long)(seq + nn) * D + 32 + lane] : 0.f;
  }
  int pos;
  const float* csr;
  float4 c0, c1, s0, s1;
  int base, w0, tmax;
  const int* ptr = pt + (long)b * MP;
  long kslot[4], vslot[8];
  uint4 kr[4];
  uint2 vr[8];
  pos = seq + jt;
  csr = cs + (long)pos * D + 8 * c;
  c0 = *(const float4*)csr; c1 = *(const float4*)(csr + 4);
  s0 = *(const float4*)(csr + 32); s1 = *(const float4*)(csr + 36);
  base = pos - (W - 1);
  w0 = rank * 128 + wk * 32;
  tmax = max(seq - 1, 0);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int t = min(max(base + w0 + 8 * j + g, 0), tmax);
    kslot[j] = (long)max(ptr[t], 0);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int k = 8 * (i >> 1) + 2 * c + (i & 1);
    int t = min(max(base + w0 + k, 0), tmax);
    vslot[i] = (long)max(ptr[t], 0);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) kr[j] = *(const uint4*)(kc + kslot[j] * (HKV * D) + h * D + 16 * c);
#pragma unroll
  for (int i = 0; i < 8; ++i) vr[i] = *(const uint2*)(vc + vslot[i] * (HKV * D) + h * D + 8 * g);
  const float g0 = bf(gw & 0xffff), g1 = bf(gw >> 16);
  float x[16];
  {
    unsigned u[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { x[2 * i] = bf(u[i] & 0xffff); x[2 * i + 1] = bf(u[i] >> 16); }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  const float inv = rsqrtf(ss / D + 1e-5f);
  unsigned q8[4];
  {
    float cc[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    float sn[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    float y[16];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      { const float2 r_ = al_rope_stock(x[2 * p], x[2 * p + 1], cc[p], sn[p], inv); y[2 * p] = r_.x; y[2 * p + 1] = r_.y; }
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) q8[w] = pk8(y[4 * w + 1], y[4 * w]) | (pk8(y[4 * w + 3], y[4 * w + 2]) << 16);
  }
  if (newer) {
    __shared__ __align__(16) unsigned char newkv[L][2][D];
unsigned short kj = 0, vj = 0;
#pragma unroll
    for (int n = 0; n < L; ++n) {
      {
        const float co = nco[n], si = nsi[n];
        float k0 = bf(nkw[n] & 0xffff), k1 = bf(nkw[n] >> 16);
        float s = k0 * k0 + k1 * k1;
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        float ki = rsqrtf(s / D + 1e-5f) * rks;
        float r0, r1; { const float rs_ = rsqrtf(s / D + 1e-5f); const float sc_ = ki / rs_; const float2 r_ = al_rope_stock(k0, k1, co, si, rs_); r0 = r_.x; r1 = r_.y; if (sc_ != 1.f) { r0 = al_bf16r(r0 * sc_); r1 = al_bf16r(r1 * sc_); } }
        unsigned short k8 = pk8(r1, r0);
        unsigned short v8 = pk8(bf(nvw[n] >> 16) * rvs, bf(nvw[n] & 0xffff) * rvs);
        *(unsigned short*)&newkv[n][0][2 * lane] = k8;
        *(unsigned short*)&newkv[n][1][2 * lane] = v8;
        kj = n == jt ? k8 : kj; vj = n == jt ? v8 : vj;
      }
    }
    if (nloc != skip) {
      long slot = nloc * (HKV * D) + h * D + 2 * lane;
      *(unsigned short*)(kc + slot) = kj;
      *(unsigned short*)(vc + slot) = vj;
    }
    __syncwarp();
    const int nk = g + jt - 7;
    if (nk >= 0) kr[3] = *(const uint4*)&newkv[nk][0][16 * c];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int nv = 2 * c + e + jt - 7;
      if (nv >= 0) vr[6 + e] = *(const uint2*)&newkv[nv][1][8 * g];
    }
  }
  float sc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
    mma8(sc[j], q8[0], 0u, q8[1], 0u, kr[j].x, kr[j].y);
    mma8(sc[j], q8[2], 0u, q8[3], 0u, kr[j].z, kr[j].w);
  }
  const float scale = qk_scale * kscale;
  float m = -1e30f;
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      bool ok = base + w0 + 8 * j + 2 * c + e >= 0;
      sc[j][e] = ok ? sc[j][e] * scale : -INFINITY;
      m = fmaxf(m, sc[j][e]);
    }
  m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
  const float mo = m - 8.f;
  float l = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 2; ++e) { sc[j][e] = exp2f(sc[j][e] - mo); l += sc[j][e]; }
  l += __shfl_xor_sync(0xffffffff, l, 1);
  l += __shfl_xor_sync(0xffffffff, l, 2);
  const unsigned pb0 = pk8(sc[0][1], sc[0][0]) | (pk8(sc[1][1], sc[1][0]) << 16);
  const unsigned pb1 = pk8(sc[2][1], sc[2][0]) | (pk8(sc[3][1], sc[3][0]) << 16);
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int bsel = (i & 1) ? 0x7362 : 0x5140;
    unsigned w[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) w[k] = (i < 2) ? vr[k].x : vr[k].y;
    unsigned t01 = __byte_perm(w[0], w[1], bsel), t23 = __byte_perm(w[2], w[3], bsel);
    unsigned t45 = __byte_perm(w[4], w[5], bsel), t67 = __byte_perm(w[6], w[7], bsel);
    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    mma8(acc[i], __byte_perm(t01, t23, 0x5410), __byte_perm(t01, t23, 0x7632), __byte_perm(t45, t67, 0x5410),
         __byte_perm(t45, t67, 0x7632), pb0, pb1);
  }
  {
    float* lp = &lpart[h][wk][0][0];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float* r = lp + (2 * c + e) * D + 8 * g;
      *(float4*)r = make_float4(acc[0][e], acc[0][e + 2], acc[1][e], acc[1][e + 2]);
      *(float4*)(r + 4) = make_float4(acc[2][e], acc[2][e + 2], acc[3][e], acc[3][e + 2]);
    }
    if (c == 0) *(float2*)&lml[h][wk][g][0] = make_float2(mo, l);
  }
  __syncthreads();
  {
    const int h2 = h, row = (tid >> 4) & 7, dc = tid & 15;
    float mk[4], lk[4], M = -1e30f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 v = *(const float2*)&lml[h2][k][row][0];
      mk[k] = v.x; lk[k] = v.y; M = fmaxf(M, v.x);
    }
    float L = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float w = exp2f(mk[k] - M);
      L += w * lk[k];
      float4 a = *(const float4*)&lpart[h2][k][row][4 * dc];
      o[0] += w * a.x; o[1] += w * a.y; o[2] += w * a.z; o[3] += w * a.w;
    }
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    const unsigned owner = row;
    const unsigned rmb = mapa(mb, owner);
    sa4(mapa((unsigned)__cvta_generic_to_shared(&racc[rank][4 * dc]), owner), rmb, o[0], o[1], o[2], o[3]);
    if (dc == 0) sa2(mapa((unsigned)__cvta_generic_to_shared(&rml[rank][0]), owner), rmb, M, L);
  }
  if (warp == 0 && rank < 8) {
    asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n\t@!p bra W;\n\t}"
                 ::"r"(mb) : "memory");
    float M = -1e30f;
#pragma unroll
    for (int s = 0; s < 16; ++s) M = fmaxf(M, rml[s][0]);
    float den = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      float w = exp2f(rml[s][0] - M);
      den += w * rml[s][1];
      float2 a = *(const float2*)&racc[s][2 * lane];
      o0 += w * a.x; o1 += w * a.y;
    }
    float r = __fdividef(vscale, den);
    o0 *= r; o1 *= r; o0 = al_bf16r(o0); o1 = al_bf16r(o1);
    float s2 = o0 * o0 + o1 * o1;
#pragma unroll
    for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xffffffff, s2, o);
    float ni = rsqrtf(s2 / D + 1e-5f);
    o0 *= __fdividef(ni, 1.f + __expf(-g0));
    o1 *= __fdividef(ni, 1.f + __expf(-g1));
    *(__nv_bfloat162*)(out + (long)tok * HQ * D + (h * 8 + rank) * D + 2 * lane) = __floats2bfloat162_rn(o0, o1);
  }
}
}
void vtk_verify(torch::Tensor qkv, torch::Tensor cs, torch::Tensor kc, torch::Tensor vc, torch::Tensor loc, torch::Tensor pt,
                torch::Tensor seq, torch::Tensor out, double qk_scale, int64_t skip) {
  TORCH_CHECK(qkv.stride(0) == vtk::QKV_W && qkv.stride(-1) == 1 && pt.stride(-1) == 1 && kc.stride(0) == 128 &&
              vc.stride(0) == 128 && cs.size(-1) == 64);
  TORCH_CHECK(loc.scalar_type() == at::kLong && pt.scalar_type() == at::kInt && seq.scalar_type() == at::kInt);
  C10_CUDA_CHECK(cudaFuncSetAttribute(vtk::verify, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(32 * seq.size(0) * vtk::L));
  cfg.blockDim = dim3(128);
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, vtk::verify, (const unsigned short*)qkv.data_ptr(), (const float*)cs.data_ptr(),
      (unsigned char*)kc.data_ptr(), (unsigned char*)vc.data_ptr(), (const int*)pt.data_ptr(), (const int*)seq.data_ptr(),
      (const long*)loc.data_ptr(), 1.f, 1.f, (__nv_bfloat16*)out.data_ptr(), (int)pt.stride(0), (float)qk_scale, (long)skip));
}
