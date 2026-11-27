// Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
// Submitted by alygg77 under the Apache License 2.0 with this notice retained.
// From the NOTICE file of https://github.com/alygg77/okc-muse-spark-kernels:
// Muse Spark Open Kernel Challenge (OKC) kernels - team alygg77
// Copyright 2026 alygg77
// This repository is licensed under the Apache License, Version 2.0 (see LICENSE).
// This product includes work from the following projects. Their notices are kept in the
// headers of the kernel files that use them.
// 1. vjeux/okc-2026 - https://github.com/vjeux/okc-2026 (commit f35a41e)
// Copyright vjeux. Licensed under the Apache License, Version 2.0.
// From the NOTICE of alygg77/okc-muse-spark-kernels (6cae49a): "Muse Spark Open Kernel Challenge (OKC) kernels - team
// alygg77 / Copyright 2026 alygg77 / ... vjeux/okc-2026 (commit f35a41e) / Copyright vjeux. Licensed under the Apache
// License, Version 2.0."
// Modified by team maxgrev (Nov 2026): attn_fwd variant 43 and its K/V staging, cut for SGLang prefill on full layers:
// ragged batches, any page size, BF16 out, no key splits. QK^T and P.V sum in FP32 (.f32.e4m3.e4m3); the row sum of FP32 P
// before rounding, softmax in FP32 with ex2.approx.ftz.f32, P rounded to E4M3, O / l to BF16 once (all as FA3).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__
namespace muse_pa {
constexpr int NK = 128, TK = NK * 64, STAGE = 2 * TK, NST = 4, NWG = 3, QBT = 24, HAND = 24;
constexpr int SMEM = 2048 + 4096 * NWG + NST * STAGE;
struct Args {
  const uint8_t *q, *kt, *vt;
  const int *cu_q, *kv_lens;
  __nv_bfloat16* out;
  int ntk, zero;
  float c;
};
DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mb_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
DEVI void mb_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred P;\nW_%=:\nmbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W_%=;\n}\n" ::"r"(b), "r"(ph)
               : "memory");
}
DEVI void mb_arrive(uint32_t b) { uint64_t x; asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(x) : "r"(b) : "memory"); }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
DEVI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint64_t desc(uint32_t a, uint32_t sbo, uint32_t swz) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(sbo >> 4) << 32) | ((uint64_t)swz << 62);
}
template <int N> DEVI void fence_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
template <int N> DEVI void fence_u(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");
}
DEVI uint32_t pack4(float p0, float p1, float p2, float p3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(p1), "f"(p0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(p3), "f"(p2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
#define F4(o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3])
#define F16(o) F4(o), F4(o + 4), F4(o + 8), F4(o + 12)
#define R8(a) "%" #a "0, %" #a "1, %" #a "2, %" #a "3, %" #a "4, %" #a "5, %" #a "6, %" #a "7, %" #a "8, %" #a "9, "
DEVI void mma_qk(float* d, uint64_t da, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, "
               "%3, %4, %5, %6, %7, %8, %9, " R8(1) R8(2) R8(3) R8(4) R8(5) "%60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
               : F16(0), F16(16), F16(32), F16(48) : "l"(da), "l"(db), "r"(sd));
}
DEVI void mma_pv(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, "
               "%3, %4, %5, %6, %7, %8, %9, " R8(1) R8(2) "%30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
               : F16(0), F16(16) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
#undef R8
#undef F16
#undef F4
__global__ void __launch_bounds__(256) prep_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                   const int* __restrict__ pt, long pts, int page, const int* __restrict__ kvl,
                                                   int ntk, uint8_t* __restrict__ kt, uint8_t* __restrict__ vt) {
  const int tile = blockIdx.x, b = blockIdx.z, nk = kvl[b];
  if (tile * NK >= nk) return;
  constexpr int VP = 68;
  __shared__ __align__(16) uint8_t vs[2][NK * VP];
  for (int i = threadIdx.x; i < NK * 8; i += 256) {
    const int r = i >> 3, c8 = i & 7, h = c8 >> 2, c = c8 & 3, j = tile * NK + r;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
    if (j < nk) {
      const long row = (long)pt[b * pts + j / page] * page + j % page;
      kv = *reinterpret_cast<const uint4*>(kc + row * 128 + c8 * 16);
      vv = *reinterpret_cast<const uint4*>(vc + row * 128 + c8 * 16);
    }
    *reinterpret_cast<uint4*>(kt + ((size_t)(b * 2 + h) * ntk + tile) * TK + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = kv;
    uint32_t* vw = reinterpret_cast<uint32_t*>(vs[h] + r * VP + c * 16);
    vw[0] = vv.x; vw[1] = vv.y; vw[2] = vv.z; vw[3] = vv.w;
  }
  __syncthreads();
  const int h = threadIdx.x >> 7, d0 = 4 * ((threadIdx.x >> 3) & 15), cc = threadIdx.x & 7, kb = (cc >> 1) * 32 + (cc & 1) * 16;
  uint32_t w[4][4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t* r0 = reinterpret_cast<const uint32_t*>(vs[h] + (kb + 2 * q) * VP + d0);
    const uint32_t a0 = r0[0], a1 = r0[VP / 4], a2 = r0[8 * VP / 4], a3 = r0[9 * VP / 4];
    const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a2, a3, 0x5140);
    const uint32_t t2 = __byte_perm(a0, a1, 0x7362), t3 = __byte_perm(a2, a3, 0x7362);
    w[0][q] = __byte_perm(t0, t1, 0x5410); w[1][q] = __byte_perm(t0, t1, 0x7632);
    w[2][q] = __byte_perm(t2, t3, 0x5410); w[3][q] = __byte_perm(t2, t3, 0x7632);
  }
  uint8_t* vo = vt + ((size_t)(b * 2 + h) * ntk + tile) * TK;
#pragma unroll
  for (int dd = 0; dd < 4; ++dd)
    *reinterpret_cast<uint4*>(vo + (d0 + dd) * 128 + ((cc ^ ((d0 + dd) & 7)) << 4)) = make_uint4(w[dd][0], w[dd][1], w[dd][2], w[dd][3]);
}
struct St { float o[32], mA, mB, lA, lB; };
struct Ctx {
  const Args& p;
  uint8_t *qs, *ring;
  uint32_t bars;
  int wg, lane, t4, kmaxA, kmaxB, kdiag, te;
};
DEVI void issue_qk(const Ctx& cx, float* s, int stage) {
  const uint64_t dq = desc(su32(cx.qs + cx.wg * 4096), 512, 2), dk = desc(su32(cx.ring + stage * STAGE), 512, 2);
  fence_f<64>(s);
  wg_fence();
  mma_qk(s, dq, dk, cx.p.zero);
  mma_qk(s, dq + 2, dk + 2, 1);
  wg_commit();
  fence_f<64>(s);
}
template <bool MASK>
DEVI void softmax(const Ctx& cx, St& st, float* s, int k0, uint32_t (&pa)[4][4], float& scA, float& scB) {
  if constexpr (MASK) {
#pragma unroll
    for (int i = 0; i < 64; ++i)
      if (k0 + 8 * (i >> 2) + 2 * cx.t4 + (i & 1) > ((i & 2) ? cx.kmaxB : cx.kmaxA)) s[i] = -INFINITY;
  }
  const float c = cx.p.c;
#define MX4(o) fmaxf(fmaxf(s[(o)], s[(o) + 1]), fmaxf(s[(o) + 4], s[(o) + 5]))
  float tmA = fmaxf(fmaxf(fmaxf(MX4(0), MX4(8)), fmaxf(MX4(16), MX4(24))), fmaxf(fmaxf(MX4(32), MX4(40)), fmaxf(MX4(48), MX4(56))));
  float tmB = fmaxf(fmaxf(fmaxf(MX4(2), MX4(10)), fmaxf(MX4(18), MX4(26))), fmaxf(fmaxf(MX4(34), MX4(42)), fmaxf(MX4(50), MX4(58))));
#undef MX4
  float nmA = st.mA, nmB = st.mB;
  scA = 1.f; scB = 1.f;
  if (__any_sync(~0u, tmA > st.mA || tmB > st.mB)) {
    tmA = fmaxf(tmA, __shfl_xor_sync(~0u, tmA, 1)); tmA = fmaxf(tmA, __shfl_xor_sync(~0u, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(~0u, tmB, 1)); tmB = fmaxf(tmB, __shfl_xor_sync(~0u, tmB, 2));
    nmA = fmaxf(st.mA, tmA); nmB = fmaxf(st.mB, tmB);
    scA = ex2((st.mA - nmA) * c); scB = ex2((st.mB - nmB) * c);
    st.mA = nmA; st.mB = nmB;
  }
  const float offA = 8.f - nmA * c, offB = 8.f - nmB * c;
  bar_sync(4 + cx.wg, 256);
  fence_f<64>(s);
#pragma unroll
  for (int i = 0; i < HAND; ++i) s[i] = ex2(fmaf(s[i], c, (i & 2) ? offB : offA));
  fence_f<HAND>(s);
  bar_arrive(4 + (cx.wg + 1) % NWG, 256);
#pragma unroll
  for (int i = HAND; i < 64; ++i) s[i] = ex2(fmaf(s[i], c, (i & 2) ? offB : offA));
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const float* x = s + 16 * cc;
    pa[cc][0] = pack4(x[0], x[1], x[4], x[5]); pa[cc][1] = pack4(x[2], x[3], x[6], x[7]);
    pa[cc][2] = pack4(x[8], x[9], x[12], x[13]); pa[cc][3] = pack4(x[10], x[11], x[14], x[15]);
  }
  float r[16];  // row sums of FP32 P, after the packing: a tree
#pragma unroll
  for (int k = 0; k < 16; ++k) r[k] = (s[k] + s[k + 16]) + (s[k + 32] + s[k + 48]);
#pragma unroll
  for (int k = 0; k < 8; ++k) r[k] += r[k + 8];
#pragma unroll
  for (int k = 0; k < 4; ++k) r[k] += r[k + 4];
  st.lA = fmaf(st.lA, scA, r[0] + r[1]);
  st.lB = fmaf(st.lB, scB, r[2] + r[3]);
}
DEVI void softmax_tile(const Ctx& cx, St& st, float* s, int t, uint32_t (&pa)[4][4], float& scA, float& scB) {
  if (t * NK + NK - 1 > cx.kdiag) softmax<true>(cx, st, s, t * NK, pa, scA, scB);
  else softmax<false>(cx, st, s, t * NK, pa, scA, scB);
}
DEVI void issue_pv(const Ctx& cx, float* o, uint32_t (&pa)[4][4], int t) {
  const uint64_t dv = desc(su32(cx.ring + t % NST * STAGE + TK), 1024, 1);
  fence_u<16>(&pa[0][0]);
  fence_f<32>(o);
  wg_fence();
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) mma_pv(o, pa[cc], dv + 2 * cc);
  wg_commit();
  fence_f<32>(o);
}
DEVI void pv_done(const Ctx& cx, St& st, uint32_t (&pin)[4][4], int t) {
  wg_wait<0>();
  fence_u<16>(&pin[0][0]);
  fence_f<32>(st.o);
  __syncwarp();
  if (cx.lane == 0) mb_arrive(cx.bars + 8 * NST + 8 * (t % NST));
}
DEVI void pipe_step(const Ctx& cx, St& st, float* s, int t, uint32_t (&pin)[4][4], uint32_t (&pout)[4][4]) {
  mb_wait(cx.bars + 8 * (t % NST), (t / NST) & 1);
  issue_qk(cx, s, t % NST);
  issue_pv(cx, st.o, pin, t - 1);
  wg_wait<1>();
  float scA, scB;
  softmax_tile(cx, st, s, t, pout, scA, scB);
  pv_done(cx, st, pin, t - 1);
  if (!__all_sync(~0u, scA == 1.f && scB == 1.f)) {
#pragma unroll
    for (int j = 0; j < 8; ++j) { st.o[4 * j] *= scA; st.o[4 * j + 1] *= scA; st.o[4 * j + 2] *= scB; st.o[4 * j + 3] *= scB; }
  }
}
__global__ void __launch_bounds__(128 * (NWG + 1), 1) attn_kernel(Args p) {
  const int b = blockIdx.z, q0 = p.cu_q[b], L = p.cu_q[b + 1] - q0, q_first = (gridDim.x - 1 - blockIdx.x) * QBT;
  if (q_first >= L) return;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* base = smem_raw + (((su32(smem_raw) + 1023) & ~1023u) - su32(smem_raw));
  const uint32_t bars = su32(base);
  uint8_t *qs = base + 1024, *ring = qs + 4096 * NWG;
  const int h = blockIdx.y, nk = p.kv_lens[b], te = (nk - L + min(q_first + QBT - 1, L - 1)) / NK;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * NST + 8 * s, 4 * NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (threadIdx.x == 0) {
      const uint8_t *k = p.kt + (size_t)(b * 2 + h) * p.ntk * TK, *v = p.vt + (size_t)(b * 2 + h) * p.ntk * TK;
      for (int t = 0; t <= te; ++t) {
        const uint32_t s = t % NST, full = bars + 8 * s, dst = su32(ring + s * STAGE);
        mb_wait(bars + 8 * NST + 8 * s, ((t / NST) & 1) ^ 1);
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n"
                     "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%2], [%3], %4, [%0];\n"
                     "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%5], [%6], %4, [%0];"
                     ::"r"(full), "r"(STAGE), "r"(dst), "l"(k + (size_t)t * TK), "r"(TK), "r"(dst + TK), "l"(v + (size_t)t * TK)
                     : "memory");
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  const int ctid = threadIdx.x - 128, wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, g = lane >> 2, t4 = lane & 3;
  for (int i = ctid; i < 64 * NWG * 4; i += 128 * NWG) {
    const int r = i >> 2, c = i & 3, tok = q_first + (r >> 3);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < L) v = *reinterpret_cast<const uint4*>(p.q + ((size_t)(q0 + tok) * 16 + 8 * h + (r & 7)) * 64 + c * 16);
    *reinterpret_cast<uint4*>(qs + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_sync(1, 128 * NWG);
  const int tokA = q_first + 8 * wg + 2 * w;
  St st;
#pragma unroll
  for (int i = 0; i < 32; ++i) st.o[i] = 0.f;
  st.mA = st.mB = -1e30f; st.lA = st.lB = 0.f;
  const Ctx cx{p, qs, ring, bars, wg, lane, t4, nk - L + tokA, nk - L + tokA + 1, nk - L + q_first, te};
  if (wg == NWG - 1) bar_arrive(4, 256);
  float s[64], scA, scB;
  uint32_t p0[4][4], p1[4][4];
  mb_wait(bars, 0);
  issue_qk(cx, s, 0);
  wg_wait<0>();
  softmax_tile(cx, st, s, 0, p0, scA, scB);
  int t = 1;
  for (; t + 1 <= te; t += 2) {
    pipe_step(cx, st, s, t, p0, p1);
    pipe_step(cx, st, s, t + 1, p1, p0);
  }
  if (t <= te) {
    pipe_step(cx, st, s, t, p0, p1);
    issue_pv(cx, st.o, p1, te);
    pv_done(cx, st, p1, te);
  } else {
    issue_pv(cx, st.o, p0, te);
    pv_done(cx, st, p0, te);
  }
  float l[2] = {st.lA, st.lB};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    l[k] += __shfl_xor_sync(~0u, l[k], 1);
    l[k] += __shfl_xor_sync(~0u, l[k], 2);
    if (tokA + k >= L) continue;
    __nv_bfloat16* op = p.out + ((size_t)(q0 + tokA + k) * 16 + 8 * h + g) * 64 + 2 * t4;
#pragma unroll
    for (int j = 0; j < 8; ++j) *reinterpret_cast<__nv_bfloat162*>(op + 8 * j) = __floats2bfloat162_rn(st.o[4 * j + 2 * k] / l[k], st.o[4 * j + 2 * k + 1] / l[k]);
  }
}
}
int pa_init() { return (int)cudaFuncSetAttribute(muse_pa::attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, muse_pa::SMEM); }
int pa_run(int64_t q, int64_t kc, int64_t vc, int64_t pt, int64_t pts, int page, int64_t cu_q, int64_t kvl, int64_t kt,
           int64_t vt, int64_t out, int B, int max_q, int ntk, double c, int64_t stream) {
  using namespace muse_pa;
  cudaStream_t st = (cudaStream_t)stream;
  cudaGetLastError();
  prep_kernel<<<dim3(ntk, 1, B), 256, 0, st>>>((const uint8_t*)kc, (const uint8_t*)vc, (const int*)pt, (long)pts, page,
                                               (const int*)kvl, ntk, (uint8_t*)kt, (uint8_t*)vt);
  Args a{(const uint8_t*)q, (const uint8_t*)kt, (const uint8_t*)vt, (const int*)cu_q, (const int*)kvl, (__nv_bfloat16*)out, ntk, 0, (float)c};
  attn_kernel<<<dim3((max_q + QBT - 1) / QBT, 2, B), 128 * (NWG + 1), SMEM, st>>>(a);
  return (int)cudaGetLastError();
}
