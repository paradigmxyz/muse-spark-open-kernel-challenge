// Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
// Modified by team maxgrev, Nov 16 2026 (patch REPRT): -DOKC_REP=1 builds a variant with 2 more slots for copies of hot experts
// held from other ranks, whose rows the holders split per call (moe_assign); OKC_REP=0 compiles to the code before the patch.
// Modified by team maxgrev, Nov 16 2026 (patch LT753): k_light_wgs, a whole-K WGMMA kernel that runs the light groups.
// Modified by team maxgrev, Nov 17 2026 (part SG): k_scatter returns early for a token with no slot on this GPU.
// Modified by team maxgrev, Nov 17 2026 (patch XS2): the scratch rows come from the caller; a call with more routes on this GPU
// than rows writes nothing and sets *ovf, and the caller reruns it in token slabs (muse_spark_grouped_moe.py, _run).
// Rounding follows stock SGLang's Marlin path: each GEMM output is rounded to BF16, then scaled by the BF16 global scale in
// BF16 (cvt.rn.bf16x2, mul.rn.bf16x2); SiLU times up rounds once; the post-expert norm and the weighted sum run in FP32
// in slot order, as stock's Triton finalize. Only the order of the FP32 sums inside each GEMM and of the sums of squares may differ.
// Grouped NVFP4 expert kernels for Muse Spark on Hopper (BF16 activations, NVFP4 weights decoded in registers).
// Built by muse_spark_grouped_moe.py.
// BX: -DOKC_W16=1 builds them for BF16 weights (layers 0, 61): stock's tensors by TMA, ldmatrix in place of the decode,
// no light kernel (its groups go to the heavy one).
#ifndef OKC_W16
#define OKC_W16 0
#endif
#ifndef OKC_REP
#define OKC_REP 0
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define RD __device__ __forceinline__
RD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void mb_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
RD void mb_expect_tx(uint32_t b, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory"); }
RD void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }
RD bool mb_try(uint32_t b, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  return ok != 0;
}
RD void mb_wait(uint32_t b, uint32_t parity) {
  uint32_t spins = 0;
  while (!mb_try(b, parity)) {
    if (++spins > 100000000u) __trap();
  }
}
RD void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
#if OKC_W16
RD void tma5d(uint32_t dst, const CUtensorMap* map, int c0, int c3, int c4, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %3, %4, %5}], [%6];"
               ::"r"(dst), "l"(map), "r"(c0), "r"(0), "r"(c3), "r"(c4), "r"(bar) : "memory");
}
#endif
RD void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
RD void tma2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
RD void mb_arrive_remote(uint32_t b, uint32_t cta) {
  asm volatile("{\n .reg .b32 ra;\n mapa.shared::cluster.u32 ra, %0, %1;\n mbarrier.arrive.shared::cluster.b64 _, [ra];\n}" ::"r"(b), "r"(cta) : "memory");
}
RD void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
RD void fence_barrier_init() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
RD uint64_t bdesc(uint32_t a) { return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62); }
RD void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
RD void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> RD void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
RD void keep4(uint32_t (&a)[4]) { asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])::"memory"); }
RD void keepf(float& a) { asm volatile("" : "+f"(a)::"memory"); }
RD void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory"); }
RD void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory"); }
RD void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
RD uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
RD void stsm4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
RD void stsm2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.x2.trans.m8n8.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r0), "r"(r1) : "memory");
}
RD uint16_t bf16_bits(float x) { __nv_bfloat16 h = __float2bfloat16_rn(x); return *reinterpret_cast<uint16_t*>(&h); }
RD float fast_rsqrt(float x) { return rsqrtf(x); }
RD uint32_t pack_cvt(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
RD float stock_silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }
RD uint32_t byte_perm(uint32_t a, uint32_t b, uint32_t s) { return __byte_perm(a, b, s); }
RD float shfl_xor_f(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
RD void syncwarp() { __syncwarp(); }
RD int warp_uniform(int v) { return __shfl_sync(0xffffffffu, v, 0); }
RD int shfl_i(int v, int lane) { return __shfl_sync(0xffffffffu, v, lane); }
RD float atomic_add_f(float* p, float v) { return atomicAdd(p, v); }
RD int atomic_add_i(int* p, int v) { return atomicAdd(p, v); }
#define DYN_SMEM_DECL(name) extern __shared__ __align__(1024) uint8_t name[]
#define RS_D8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
RD void mma_rs_128(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
               "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, "
               "%42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, "
               "0;\n}\n"
               : RS_D8(0), RS_D8(8), RS_D8(16), RS_D8(24), RS_D8(32), RS_D8(40), RS_D8(48), RS_D8(56)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(sd));
}
template <int N> RD void mma_rs(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int sd) {
  mma_rs_128(d, a0, a1, a2, a3, desc, sd);
}
constexpr int D = 4096;
constexpr int NEXP = OKC_REP ? 34 : 32;
constexpr int STW = OKC_W16 ? 32768 : 9216;
template <int VMASK>
struct Cfg {
  static constexpr bool BIG = (VMASK & 32) != 0;
  static constexpr int BMAXV = BIG ? 32768 : 16384;
  static constexpr int XREG = BMAXV;
  static constexpr int STWV = BIG ? (OKC_W16 ? 16384 : 5120) : STW;
  static constexpr int STAGEV = XREG + STWV;
  static constexpr int NSTV = BIG ? (OKC_W16 ? 4 : 5) : (OKC_W16 ? 4 : 7);
  static constexpr int STGV = BIG ? 32768 : 2 * BMAXV;
  static constexpr int TAILV = BIG ? 2048 : 1024;
  static constexpr int SMEMV = NSTV * STAGEV + STGV + TAILV + 1024;
  static constexpr int OFF_SQS = 256;
  static constexpr int OFF_TD = OFF_SQS + (BIG ? 1024 : 512);
};
constexpr int CTL_CNT = 0, CTL_NG = 40, CTL_NGH = 41, CTL_NGB = 42, CTL_Q = 48, CTL_SIZE = 64;
struct Maps {
  CUtensorMap m[4];
#if OKC_W16
  CUtensorMap w[2];
#endif
};
struct Args {
  const uint8_t* wpack;
  const float* gsk;
  const float* gain;
  const int* plan;
  int* ctl;
  __nv_bfloat16* outp;
  float* sumsq;
  int nkst;
  int abl;
#if OKC_REP
  const unsigned long long* wrep;
#endif
};
struct TaskDesc {
  int idx, e, row0, ntask, slab, var, pad0, pad1;
};
struct Ctx {
  uint8_t* sm;
  uint32_t sb;
  const Args* a;
  float* sqs;
  int cw;
  int gbase;
};
#if OKC_REP
RD const uint8_t* rep_wslot(const Args& a, int e, int nslab) {
  return e < 32 ? a.wpack + (size_t)e * nslab * a.nkst * STW : (const uint8_t*)a.wrep[e - 32];
}
#endif
RD uint4 w16_addrs(uint32_t base, int u, int lane) {
  const uint32_t r = base + (uint32_t)(u * 16 + (lane & 15)) * 128;
  const uint32_t c = lane >> 4, x = lane & 7;
  return make_uint4(r + ((c ^ x) << 4), r + (((2 + c) ^ x) << 4), r + (((4 + c) ^ x) << 4), r + (((6 + c) ^ x) << 4));
}
#if OKC_W16
RD void decode_frag(uint32_t W, uint32_t, uint32_t, uint32_t (&A)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(A[0]), "=r"(A[1]), "=r"(A[2]), "=r"(A[3]) : "r"(W));
}
#else
RD void decode_frag(uint32_t W, uint32_t sg, uint32_t s8, uint32_t (&A)[4]) {
  const uint32_t r0 = W & 0x81C081C0u;
  const uint32_t r1 = (W << 3) & 0x81C081C0u;
  const uint32_t r2 = ((W >> 3) & 0x01C001C0u) | ((W << 2) & 0x80008000u);
  const uint32_t r3 = ((W << 6) & 0x01C001C0u) | ((W << 1) & 0x80008000u);
  A[0] = hmul2(r0, sg);
  A[1] = hmul2(r1, s8);
  A[2] = hmul2(r2, sg);
  A[3] = hmul2(r3, s8);
}
#endif
RD void compute_off(const int* ctl, int* soff) {
  if (threadIdx.x == 0) {
    int s = 0;
    for (int e = 0; e < NEXP; ++e) {
      soff[e] = s;
      s += ctl[CTL_CNT + e];
    }
    soff[NEXP] = s;
  }
}
__global__ void k_route(const int* __restrict__ ids, const int* __restrict__ local_start, int* __restrict__ loc,
                        int* __restrict__ rank, int* __restrict__ ctl, int total) {
  __shared__ int scnt[NEXP];
  __shared__ int sbase[NEXP];
  const int tid = threadIdx.x;
  if (tid < NEXP) scnt[tid] = 0;
  __syncthreads();
  const int p = blockIdx.x * blockDim.x + tid;
  int e = -1, r = 0;
  if (p < total) {
    const int v = (ids[p] - *local_start) & 255;
    if (v < NEXP) {
      e = v;
      r = atomicAdd(&scnt[e], 1);
    }
  }
  __syncthreads();
  if (tid < NEXP) sbase[tid] = scnt[tid] ? atomicAdd(&ctl[CTL_CNT + tid], scnt[tid]) : 0;
  __syncthreads();
  if (p < total) {
    loc[p] = e;
    rank[p] = e >= 0 ? sbase[e] + r : 0;
  }
}
__global__ void __launch_bounds__(128) k_scatter(const __nv_bfloat16* __restrict__ xin, const float* __restrict__ normw,
                                                 __nv_bfloat16* __restrict__ xs, const int* __restrict__ loc,
                                                 const int* __restrict__ rank, int* __restrict__ ctl, int* __restrict__ plan,
                                                 int use_big, int cap, bool* __restrict__ ovf) {
  __shared__ int soff[NEXP + 1];
  __shared__ float red[4];
  const int tid = threadIdx.x, t = blockIdx.x;
  if (t) {
    int any = 0;
    for (int s = 0; s < 8; ++s) any |= loc[t * 8 + s] >= 0;
    if (!any) return;
  }
  compute_off(ctl, soff);
  const __nv_bfloat16* xr = xin + (size_t)t * D;
  uint4 o[4];
#if OKC_W16
#pragma unroll
  for (int r = 0; r < 4; ++r) o[r] = *(const uint4*)(xr + tid * 8 + r * 1024);
  __syncthreads();
#else
  float x[32];
  float ss = 0.f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const uint4 v = *(const uint4*)(xr + tid * 8 + r * 1024);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[r * 8 + 2 * i] = __uint_as_float(w[i] << 16);
      x[r * 8 + 2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
      ss += x[r * 8 + 2 * i] * x[r * 8 + 2 * i] + x[r * 8 + 2 * i + 1] * x[r * 8 + 2 * i + 1];
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) ss += shfl_xor_f(ss, m);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  const float tot = red[0] + red[1] + red[2] + red[3];
  const float inv = fast_rsqrt(tot * (1.0f / D) + 1e-5f);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float4 nw0 = *(const float4*)(normw + tid * 8 + r * 1024);
    float4 nw1 = *(const float4*)(normw + tid * 8 + r * 1024 + 4);
    const float nwv[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t lo = bf16_bits(x[r * 8 + 2 * i] * inv * nwv[2 * i]);
      const uint32_t hi = bf16_bits(x[r * 8 + 2 * i + 1] * inv * nwv[2 * i + 1]);
      w[i] = lo | (hi << 16);
    }
    o[r] = make_uint4(w[0], w[1], w[2], w[3]);
  }
#endif
  if (soff[NEXP] > cap) {
    if (t == 0 && tid == 0 && ovf) *ovf = true;
    return;
  }
  for (int s = 0; s < 8; ++s) {
    const int e = loc[t * 8 + s];
    if (e < 0) continue;
    __nv_bfloat16* dst = xs + (size_t)(soff[e] + rank[t * 8 + s]) * D;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int k0 = tid * 8 + r * 1024, piece = k0 & ~63, kc = (k0 & 63) >> 3;
      const uint32_t w4[4] = {o[r].x, o[r].y, o[r].z, o[r].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) dst32[OKC_W16 ? (k0 >> 1) + i : (piece + 8 * (4 * (kc & 1) + i) + 2 * (kc >> 1)) >> 1] = w4[i];
    }
  }
#if OKC_REP
  if (blockIdx.x == 0) {
    __shared__ int pv[8][NEXP];
    const int e = tid, act = e < NEXP;
    const int c = act ? ctl[CTL_CNT + e] : 0, pad = (use_big > 1 && (c & 255) > 192) ? 1 : 0;
    const int nb = use_big ? ((c >> 8) + pad) : 0, r = use_big ? (pad ? 0 : (c & 255)) : c, full = r >> 7, rem = r & 127;
    const int hn = full + (rem > (OKC_W16 ? 0 : 64) ? 1 : 0), ln = (!OKC_W16 && rem > 0 && rem <= 64) ? 1 : 0;
    if (act) pv[0][e] = nb, pv[1][e] = r, pv[2][e] = rem, pv[3][e] = hn, pv[4][e] = ln;
    __syncthreads();
    int posB = 0, posH = 0, posL = 0;
    for (int j = 0; act && j < NEXP; ++j) {
      posB += (pv[0][j] > nb) || (pv[0][j] == nb && j < e);
      posH += (pv[1][j] > r) || (pv[1][j] == r && j < e);
      posL += (pv[2][j] > rem) || (pv[2][j] == rem && j < e);
    }
    if (act) pv[5][e] = posB, pv[6][e] = posH, pv[7][e] = posL;
    __syncthreads();
    if (act) {
      int beforeB = 0, beforeH = 0, beforeL = 0, ngb = 0, ngh = 0, ngl = 0;
      for (int j = 0; j < NEXP; ++j) {
        beforeB += (pv[5][j] < posB) ? pv[0][j] : 0;
        beforeH += (pv[6][j] < posH) ? pv[3][j] : 0;
        beforeL += (pv[7][j] < posL) ? pv[4][j] : 0;
        ngb += pv[0][j], ngh += pv[3][j], ngl += pv[4][j];
      }
      for (int ch = 0; ch < nb; ++ch) {
        int* pe = plan + 4 * (beforeB + ch);
        pe[0] = e, pe[1] = soff[e] + ch * 256, pe[2] = min(256, c - ch * 256), pe[3] = 4;
      }
      for (int ch = 0; ch < hn; ++ch) {
        int* pe = plan + 4 * (ngb + beforeH + ch);
        pe[0] = e, pe[1] = soff[e] + (c - r) + ch * 128, pe[2] = min(128, r - ch * 128), pe[3] = 3;
      }
      if (ln) {
        int* pe = plan + 4 * (ngb + ngh + beforeL);
        pe[0] = e, pe[1] = soff[e] + (c - r) + full * 128, pe[2] = rem, pe[3] = rem <= 16 ? 0 : rem <= 32 ? 1 : 2;
      }
      if (tid == 0) ctl[CTL_NG] = ngb + ngh + ngl, ctl[CTL_NGH] = ngh, ctl[CTL_NGB] = ngb;
    }
  }
#else
  if (blockIdx.x == 0 && tid < 32) {
    const int e = tid;
    const int c = ctl[CTL_CNT + e];
    const int pad = (use_big > 1 && (c & 255) > 192) ? 1 : 0;
    const int nb = use_big ? ((c >> 8) + pad) : 0, r = use_big ? (pad ? 0 : (c & 255)) : c;
    const int full = r >> 7, rem = r & 127;
    const int hn = full + (rem > (OKC_W16 ? 0 : 64) ? 1 : 0);
    const int ln = (!OKC_W16 && rem > 0 && rem <= 64) ? 1 : 0;
    int posB = 0, posH = 0, posL = 0;
    for (int j = 0; j < 32; ++j) {
      const int cj = shfl_i(c, j), padj = (use_big > 1 && (cj & 255) > 192) ? 1 : 0;
      const int nbj = use_big ? ((cj >> 8) + padj) : 0, rj = use_big ? (padj ? 0 : (cj & 255)) : cj, remj = rj & 127;
      posB += (nbj > nb) || (nbj == nb && j < e);
      posH += (rj > r) || (rj == r && j < e);
      posL += (remj > rem) || (remj == rem && j < e);
    }
    int beforeB = 0, beforeH = 0, beforeL = 0, ngb = 0, ngh = 0, ngl = 0;
    for (int j = 0; j < 32; ++j) {
      const int pBj = shfl_i(posB, j), pHj = shfl_i(posH, j), pLj = shfl_i(posL, j);
      const int bj = shfl_i(nb, j), hj = shfl_i(hn, j), lj = shfl_i(ln, j);
      beforeB += (pBj < posB) ? bj : 0;
      beforeH += (pHj < posH) ? hj : 0;
      beforeL += (pLj < posL) ? lj : 0;
      ngb += bj;
      ngh += hj;
      ngl += lj;
    }
    for (int ch = 0; ch < nb; ++ch) {
      int* pe = plan + 4 * (beforeB + ch);
      pe[0] = e;
      pe[1] = soff[e] + ch * 256;
      pe[2] = min(256, c - ch * 256);
      pe[3] = 4;
    }
    for (int ch = 0; ch < hn; ++ch) {
      int* pe = plan + 4 * (ngb + beforeH + ch);
      pe[0] = e;
      pe[1] = soff[e] + (c - r) + ch * 128;
      pe[2] = min(128, r - ch * 128);
      pe[3] = 3;
    }
    if (ln) {
      int* pe = plan + 4 * (ngb + ngh + beforeL);
      pe[0] = e;
      pe[1] = soff[e] + (c - r) + full * 128;
      pe[2] = rem;
      pe[3] = rem <= 16 ? 0 : rem <= 32 ? 1 : 2;
    }
    if (tid == 0) {
      ctl[CTL_NG] = ngb + ngh + ngl;
      ctl[CTL_NGH] = ngh;
      ctl[CTL_NGB] = ngb;
    }
  }
#endif
}
template <int N, int MODE, int VMASK, int OPT>
RD void run_task(const Ctx& cx, int dslot, int& s, int& ph) {
  constexpr int NA = N / 2;
  constexpr int NSLAB = MODE == 1 ? 32 : 16;
  uint8_t* sm = cx.sm;
  const uint32_t sb = cx.sb;
  const Args& a = *cx.a;
  const int cw = cx.cw;
  const int tid = threadIdx.x;
  const int q = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int u0 = (cw * 2) * 4 + q, u1 = u0 + 4;
  const uint32_t full0 = sb + Cfg<VMASK>::NSTV * Cfg<VMASK>::STAGEV + Cfg<VMASK>::STGV, empty0 = full0 + Cfg<VMASK>::NSTV * 8;
  auto release = [&](int slot) {
    syncwarp();
    if (lane == 0) mb_arrive(empty0 + slot * 8);
  };
  constexpr int PD = 4;
  float acc0[NA], acc1[NA];
  uint32_t A[PD][2][4];
  const int nkst = a.nkst;
  int cs = s, cph = ph, ps = 0;
  mb_wait(full0 + cs * 8, cph);
  uint4 c0, c1;
  uint2 s0 = make_uint2(0, 0), s1 = make_uint2(0, 0);
#define LOAD_STAGE(st) \
  { \
    const uint8_t* w_ = sm + (st) * Cfg<VMASK>::STAGEV + Cfg<VMASK>::XREG; \
    if constexpr (OKC_W16) { c0 = w16_addrs(smem_u32(w_), u0, lane); c1 = w16_addrs(smem_u32(w_), u1, lane); } else { \
    c0 = *(const uint4*)(w_ + u0 * 512 + lane * 16); \
    c1 = *(const uint4*)(w_ + u1 * 512 + lane * 16); \
    s0 = *(const uint2*)(w_ + 8192 + u0 * 64 + g * 8); \
    s1 = *(const uint2*)(w_ + 8192 + u1 * 64 + g * 8); \
    } \
  }
#define SCALES_ASSIGN(KK_) \
  const uint32_t kb_ = MODE == 1 ? (uint32_t)t : (uint32_t)(KK_); /* gate/up: the lane quad's block */ \
  const uint32_t sel_ = 0x4040u | kb_ | (kb_ << 8); \
  sg0 = byte_perm(s0.x, 0, sel_) * 16u + 0x77007700u; \
  s80 = byte_perm(s0.y, 0, sel_) * 16u + 0x77007700u; \
  sg1 = byte_perm(s1.x, 0, sel_) * 16u + 0x77007700u; \
  s81 = byte_perm(s1.y, 0, sel_) * 16u + 0x77007700u;
  LOAD_STAGE(cs)
#pragma unroll 1
  for (int kst = 0; kst < nkst; ++kst) {
    const uint32_t bB = sb + cs * Cfg<VMASK>::STAGEV;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int cur = kk % PD;
      uint32_t sg0, s80, sg1, s81;
      SCALES_ASSIGN(kk)
      const uint32_t w0 = kk == 0 ? c0.x : kk == 1 ? c0.y : kk == 2 ? c0.z : c0.w;
      const uint32_t w1 = kk == 0 ? c1.x : kk == 1 ? c1.y : kk == 2 ? c1.z : c1.w;
      if (a.abl & 4) {
        A[cur][0][0] = w0; A[cur][0][1] = w0 ^ sg0; A[cur][0][2] = w0 ^ s80; A[cur][0][3] = w0 ^ 4u;
        A[cur][1][0] = w1; A[cur][1][1] = w1 ^ sg1; A[cur][1][2] = w1 ^ s81; A[cur][1][3] = w1 ^ 4u;
      } else {
        decode_frag(w0, sg0, s80, A[cur][0]);
        decode_frag(w1, sg1, s81, A[cur][1]);
      }
#pragma unroll
      for (int i = 0; i < NA; ++i) { keepf(acc0[i]); keepf(acc1[i]); }
      wg_fence();
      const uint64_t d = bdesc(bB + kk * 32);
      const int sd = (kst | kk) != 0;
      mma_rs<N>(acc0, A[cur][0][0], A[cur][0][1], A[cur][0][2], A[cur][0][3], d, sd);
      mma_rs<N>(acc1, A[cur][1][0], A[cur][1][1], A[cur][1][2], A[cur][1][3], d, sd);
      wg_commit();
      wg_wait<PD - 1>();
      keep4(A[(kk + 1) % PD][0]);
      keep4(A[(kk + 1) % PD][1]);
      if (kk == 0 && kst > 0) release(ps);
    }
    ps = cs;
    if (++cs == Cfg<VMASK>::NSTV) { cs = 0; cph ^= 1; }
    if (kst + 1 < nkst) {
      mb_wait(full0 + cs * 8, cph);
      LOAD_STAGE(cs)
    }
  }
#undef LOAD_STAGE
#undef SCALES_ASSIGN
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NA; ++i) { keepf(acc0[i]); keepf(acc1[i]); }
#pragma unroll
  for (int i = 0; i < PD; ++i) { keep4(A[i][0]); keep4(A[i][1]); }
  release(ps);
  s = cs;
  ph = cph;
  if (a.abl & 1) return;
  const int grp = cx.gbase + dslot / NSLAB;
  const int* pe = a.plan + 4 * grp;
  const int e_ = pe[0], row0 = pe[1], ntask = pe[2], slab = dslot % NSLAB;
  const float ks = a.gsk[e_];
  // Marlin's output step: res = bf16(acc), then res * global_scale in BF16; acc * 256 is the plain dot product, gs2 the BF16 scale times 256.
  const uint32_t gs2 = pack_cvt(ks * 256.f, ks * 256.f);
  __nv_bfloat16* outp = a.outp;
  const int tw = tid & 127;
  float* sqs = cx.sqs;
  uint8_t* stg = sm + Cfg<VMASK>::NSTV * Cfg<VMASK>::STAGEV + cw * Cfg<VMASK>::BMAXV;
  const int bar = 1 + cw;
  if constexpr (MODE == 1) {
    auto epi = [&](float (&ac)[NA], int b) {
      uint32_t pk[N / 8];
#pragma unroll
      for (int j = 0; j < N / 8; ++j) {
        // as stock: gate, up rounded to BF16; SiLU(gate) * up in FP32, rounded once
        const uint32_t gp = hmul2(pack_cvt(ac[4 * j], ac[4 * j + 1]), gs2), up = hmul2(pack_cvt(ac[4 * j + 2], ac[4 * j + 3]), gs2);
        const float g0 = __uint_as_float(gp << 16), g1 = __uint_as_float(gp & 0xFFFF0000u);
        const float u0v = __uint_as_float(up << 16), u1v = __uint_as_float(up & 0xFFFF0000u);
        const float o0 = stock_silu(g0) * u0v;
        const float o1 = stock_silu(g1) * u1v;
        pk[j] = pack_cvt(o0, o1);
      }
      const int lr = lane & 7, li = lane >> 3;
      const uint32_t stg_u = smem_u32(stg);
      const int chunk = b * 4 + q;
#pragma unroll
      for (int j0 = 0; j0 < N / 8; j0 += 4) {
        const int token = (j0 + li) * 8 + lr;
        const uint32_t addr = stg_u + token * 128 + ((chunk ^ lr) << 4);
        stsm4_t(addr, pk[j0], pk[j0 + 1], pk[j0 + 2], pk[j0 + 3]);
      }
    };
    epi(acc0, 0);
    epi(acc1, 1);
    named_bar(bar, 128);
#pragma unroll
    for (int kq = 0; kq < N / 16; ++kq) {
      const int i = tw + kq * 128;
      const int r = i >> 3, cc = i & 7;
      if (r < ntask) {
        const uint4 v = *(const uint4*)(stg + r * 128 + ((cc ^ (r & 7)) << 4));
        *(uint4*)(outp + (size_t)(row0 + r) * D + slab * 128 + cw * 64 + cc * 8) = v;
      }
    }
    named_bar(bar, 128);
  } else {
    // down projection: y = bf16(acc * scale) as Marlin; row sums of (y * gain)^2 in FP32 as stock
    auto epi2 = [&](float (&ac)[NA], int b) {
      uint32_t pa[N / 8], pb[N / 8];
#pragma unroll
      for (int j = 0; j < N / 8; ++j) {
        pa[j] = hmul2(pack_cvt(ac[4 * j], ac[4 * j + 1]), gs2);
        pb[j] = hmul2(pack_cvt(ac[4 * j + 2], ac[4 * j + 3]), gs2);
      }
      const int lr = lane & 7, li = lane >> 3;
      const uint32_t stg_u = smem_u32(stg);
#pragma unroll
      for (int j0 = 0; j0 < N / 8; j0 += 2) {
        const int token = (j0 + (li >> 1)) * 8 + lr;
        const int chunk = q * 2 + (li & 1);
        const uint32_t addr = stg_u + token * 128 + ((chunk ^ lr) << 4);
        stsm4_t(addr, pa[j0], pb[j0], pa[j0 + 1], pb[j0 + 1]);
      }
      named_bar(bar, 128);
      const int cc0 = tw & 7;
      const float4 gq0 = *(const float4*)(a.gain + slab * 256 + cw * 128 + b * 64 + cc0 * 8);
      const float4 gq1 = *(const float4*)(a.gain + slab * 256 + cw * 128 + b * 64 + cc0 * 8 + 4);
      const float gp[8] = {gq0.x, gq0.y, gq0.z, gq0.w, gq1.x, gq1.y, gq1.z, gq1.w};
#pragma unroll
      for (int kq = 0; kq < N / 16; ++kq) {
        const int i = tw + kq * 128;
        const int r = i >> 3, cc = i & 7;
        const uint4 v = *(const uint4*)(stg + r * 128 + ((cc ^ (r & 7)) << 4));
        float ss = 0.f;
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float lo = __uint_as_float(w[k] << 16) * gp[2 * k], hi = __uint_as_float(w[k] & 0xFFFF0000u) * gp[2 * k + 1];
          ss += lo * lo + hi * hi;
        }
        ss += shfl_xor_f(ss, 1);
        ss += shfl_xor_f(ss, 2);
        ss += shfl_xor_f(ss, 4);
        if (r < ntask) {
          *(uint4*)(outp + (size_t)(row0 + r) * D + slab * 256 + cw * 128 + b * 64 + cc * 8) = v;
          if (cc == 0) atomic_add_f(&sqs[r], ss);
        }
      }
      named_bar(bar, 128);
    };
    epi2(acc0, 0);
    epi2(acc1, 1);
    named_bar(3, 256);
    for (int r = tw + cw * 128; r < ntask; r += 256) atomic_add_f(&a.sumsq[row0 + r], sqs[r]);
    for (int r = tw + cw * 128; r < N; r += 256) sqs[r] = 0.f;
    named_bar(3, 256);
  }
}
template <int MODE, int VMASK, int OPT>
RD void run_task_big(const Ctx& cx, int idx, int& s, int& ph) {
  constexpr int NA = 64;
  constexpr int NSLAB = MODE == 1 ? 32 : 16;
  constexpr int NHS = 2 * NSLAB;
  uint8_t* sm = cx.sm;
  const uint32_t sb = cx.sb;
  const Args& a = *cx.a;
  const int cw = cx.cw;
  const int tid = threadIdx.x;
  const int tc = tid - 128;
  const int q = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const uint32_t full0 = sb + Cfg<VMASK>::NSTV * Cfg<VMASK>::STAGEV + Cfg<VMASK>::STGV, empty0 = full0 + Cfg<VMASK>::NSTV * 8;
  auto release = [&](int slot) {
    syncwarp();
    if (lane == 0) {
      mb_arrive(empty0 + slot * 8);
      if constexpr (OPT & 64) mb_arrive_remote(empty0 + slot * 8, (uint32_t)(blockIdx.x & 1) ^ 1u);
    }
  };
  constexpr int PD = 4;
  float acc0[NA], acc1[NA];
  uint32_t A[PD][4];
  const int nkst = a.nkst;
  int cs = s, cph = ph, ps = 0;
  const int* pe = a.plan + 4 * (idx / NHS);
  const int e_ = pe[0], row0 = pe[1], ntask = pe[2], hs = idx % NHS;
  const float ks = a.gsk[e_];
  float4 gq0 = make_float4(0.f, 0.f, 0.f, 0.f), gq1 = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (MODE == 2) {
    gq0 = *(const float4*)(a.gain + hs * 128 + (tc & 15) * 8);
    gq1 = *(const float4*)(a.gain + hs * 128 + (tc & 15) * 8 + 4);
  }
  mb_wait(full0 + cs * 8, cph);
  uint4 c0;
  uint2 s0;
#define BIG_LOAD(st) \
  { \
    const uint8_t* w_ = sm + (st) * Cfg<VMASK>::STAGEV + Cfg<VMASK>::XREG; \
    if constexpr (OKC_W16) { c0 = w16_addrs(smem_u32(w_), cw * 4 + q, lane); s0 = make_uint2(0, 0); } else { \
    c0 = *(const uint4*)(w_ + (cw * 4 + q) * 512 + lane * 16); \
    s0 = *(const uint2*)(w_ + 4096 + (cw * 4 + q) * 64 + g * 8); \
    } \
  }
  BIG_LOAD(cs)
#pragma unroll 1
  for (int kst = 0; kst < nkst; ++kst) {
    const uint32_t bB = sb + cs * Cfg<VMASK>::STAGEV;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int cur = kk % PD;
      const uint32_t kb_ = MODE == 1 ? (uint32_t)t : (uint32_t)kk;  // gate/up: the lane quad's block
      const uint32_t sel_ = 0x4040u | kb_ | (kb_ << 8);
      const uint32_t sg0 = byte_perm(s0.x, 0, sel_) * 16u + 0x77007700u;
      const uint32_t s80 = byte_perm(s0.y, 0, sel_) * 16u + 0x77007700u;
      const uint32_t w0 = kk == 0 ? c0.x : kk == 1 ? c0.y : kk == 2 ? c0.z : c0.w;
      decode_frag(w0, sg0, s80, A[cur]);
#pragma unroll
      for (int i = 0; i < NA; ++i) { keepf(acc0[i]); keepf(acc1[i]); }
      wg_fence();
      const uint64_t d0 = bdesc(bB + kk * 32);
      const uint64_t d1 = bdesc(bB + 16384 + kk * 32);
      const int sd = (kst | kk) != 0;
      mma_rs<128>(acc0, A[cur][0], A[cur][1], A[cur][2], A[cur][3], d0, sd);
      mma_rs<128>(acc1, A[cur][0], A[cur][1], A[cur][2], A[cur][3], d1, sd);
      wg_commit();
      wg_wait<PD - 1>();
      keep4(A[(kk + 1) % PD]);
      if (kk == 0 && kst > 0) release(ps);
    }
    ps = cs;
    if (++cs == Cfg<VMASK>::NSTV) { cs = 0; cph ^= 1; }
    if (kst + 1 < nkst) {
      mb_wait(full0 + cs * 8, cph);
      BIG_LOAD(cs)
    }
  }
#undef BIG_LOAD
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NA; ++i) { keepf(acc0[i]); keepf(acc1[i]); }
#pragma unroll
  for (int i = 0; i < PD; ++i) keep4(A[i]);
  release(ps);
  s = cs;
  ph = cph;
  if (a.abl & 1) return;
  const uint32_t gs2 = pack_cvt(ks * 256.f, ks * 256.f);
  __nv_bfloat16* outp = a.outp;
  float* sqs = cx.sqs;
  uint8_t* stg = sm + Cfg<VMASK>::NSTV * Cfg<VMASK>::STAGEV;
  const int lr = lane & 7, li = lane >> 3;
  const uint32_t stg_u = smem_u32(stg);
  if constexpr (MODE == 1) {
    const int chunk = cw * 4 + q;
    auto epi = [&](float (&ac)[NA], int th) {
      uint32_t pk[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        // as stock: gate, up rounded to BF16; SiLU(gate) * up in FP32, rounded once
        const uint32_t gp = hmul2(pack_cvt(ac[4 * j], ac[4 * j + 1]), gs2), up = hmul2(pack_cvt(ac[4 * j + 2], ac[4 * j + 3]), gs2);
        const float g0 = __uint_as_float(gp << 16), g1 = __uint_as_float(gp & 0xFFFF0000u);
        const float u0v = __uint_as_float(up << 16), u1v = __uint_as_float(up & 0xFFFF0000u);
        const float o0 = stock_silu(g0) * u0v;
        const float o1 = stock_silu(g1) * u1v;
        pk[j] = pack_cvt(o0, o1);
      }
#pragma unroll
      for (int j0 = 0; j0 < 16; j0 += 4) {
        const int token = th * 128 + (j0 + li) * 8 + lr;
        const uint32_t addr = stg_u + token * 128 + ((chunk ^ lr) << 4);
        stsm4_t(addr, pk[j0], pk[j0 + 1], pk[j0 + 2], pk[j0 + 3]);
      }
    };
    epi(acc0, 0);
    epi(acc1, 1);
    named_bar(3, 256);
#pragma unroll
    for (int kq = 0; kq < 8; ++kq) {
      const int i = tc + kq * 256;
      const int r = i >> 3, cc = i & 7;
      if (r < ntask) {
        const uint4 v = *(const uint4*)(stg + r * 128 + ((cc ^ (r & 7)) << 4));
        *(uint4*)(outp + (size_t)(row0 + r) * D + hs * 64 + cc * 8) = v;
      }
    }
    named_bar(3, 256);
  } else {
    // down projection: y = bf16(acc * scale), as Marlin writes it
    const int chunk = cw * 8 + q * 2 + (li & 1);
    auto epi2 = [&](float (&ac)[NA], int th) {
      uint32_t pa[16], pb[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        pa[j] = hmul2(pack_cvt(ac[4 * j], ac[4 * j + 1]), gs2);
        pb[j] = hmul2(pack_cvt(ac[4 * j + 2], ac[4 * j + 3]), gs2);
      }
#pragma unroll
      for (int j0 = 0; j0 < 16; j0 += 2) {
        const int token = (j0 + (li >> 1)) * 8 + lr;
        const uint32_t addr = stg_u + token * 256 + ((chunk ^ lr) << 4);
        stsm4_t(addr, pa[j0], pb[j0], pa[j0 + 1], pb[j0 + 1]);
      }
      named_bar(3, 256);
      const float gp[8] = {gq0.x, gq0.y, gq0.z, gq0.w, gq1.x, gq1.y, gq1.z, gq1.w};
#pragma unroll
      for (int kq = 0; kq < 8; ++kq) {
        const int i = tc + kq * 256;
        const int r = i >> 4, cc = i & 15;
        const uint4 v = *(const uint4*)(stg + r * 256 + ((cc ^ (r & 7)) << 4));
        float ss = 0.f;
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float lo = __uint_as_float(w[k] << 16) * gp[2 * k], hi = __uint_as_float(w[k] & 0xFFFF0000u) * gp[2 * k + 1];
          ss += lo * lo + hi * hi;
        }
        ss += shfl_xor_f(ss, 1);
        ss += shfl_xor_f(ss, 2);
        ss += shfl_xor_f(ss, 4);
        ss += shfl_xor_f(ss, 8);
        if (th * 128 + r < ntask) {
          *(uint4*)(outp + (size_t)(row0 + th * 128 + r) * D + hs * 128 + cc * 8) = v;
          if (cc == 0) atomic_add_f(&sqs[th * 128 + r], ss);
        }
      }
      named_bar(3, 256);
    };
    epi2(acc0, 0);
    epi2(acc1, 1);
    for (int r = tc; r < 256; r += 256) {
      if (r < ntask) atomic_add_f(&a.sumsq[row0 + r], sqs[r]);
      sqs[r] = 0.f;
    }
    named_bar(3, 256);
  }
}
template <int MODE, int VMASK, int CLS, int OPT>
__global__ void __launch_bounds__(384, 1) k_gemm(const __grid_constant__ Maps maps, const __grid_constant__ Args args) {
  DYN_SMEM_DECL(smem_raw);
  constexpr int NT = 384;
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = (1024u - (raw & 1023u)) & 1023u;
  uint8_t* sm = smem_raw + pad;
  const uint32_t sb = raw + pad;
  const uint32_t bars = sb + Cfg<VMASK>::NSTV * Cfg<VMASK>::STAGEV + Cfg<VMASK>::STGV;
  const uint32_t full0 = bars, empty0 = bars + Cfg<VMASK>::NSTV * 8;
  float* sqs = (float*)(sm + Cfg<VMASK>::NSTV * Cfg<VMASK>::STAGEV + Cfg<VMASK>::STGV + Cfg<VMASK>::OFF_SQS);
  TaskDesc* td = (TaskDesc*)(sm + Cfg<VMASK>::NSTV * Cfg<VMASK>::STAGEV + Cfg<VMASK>::STGV + Cfg<VMASK>::OFF_TD);
  const int tid = threadIdx.x;
  constexpr int NSLAB = MODE == 1 ? 32 : 16;
  constexpr bool BIG = Cfg<VMASK>::BIG;
  constexpr int NHS = 2 * NSLAB;
  const int ngb = args.ctl[CTL_NGB], ngh = args.ctl[CTL_NGH];
  const int gbase = CLS == 3 ? 0 : ngb;
  const int total = CLS == 3 ? ngb * NHS : ngh * NSLAB;
  constexpr bool CL = (OPT & 64) != 0;
  if (tid == 0) {
    for (int s = 0; s < Cfg<VMASK>::NSTV; ++s) {
      mb_init(full0 + s * 8, 1);
      mb_init(empty0 + s * 8, CL ? 16 : 8);
    }
    fence_barrier_init();
  }
  for (int i = tid; i < (BIG ? 256 : 128); i += NT) sqs[i] = 0.f;
  __syncthreads();
  if constexpr (CL) cluster_sync();
  const int wgi = warp_uniform(tid >> 7);
  if (wgi == 0) {
    setmaxnreg_dec();
    if (tid == 0) {
      if constexpr (BIG) {
        const uint32_t rank = blockIdx.x & 1;
        const int Gc = gridDim.x >> 1, cid = blockIdx.x >> 1;
        const int totalp = total >> 1;
        int s = 0, ph = 0, lap = 0, rr = 0, issued = 0;
        for (;;) {
          const int pidx = (rr & 1) ? (Gc - 1 - cid) + rr * Gc : cid + rr * Gc;
          ++rr;
          if (pidx >= totalp) break;
          const int q8 = pidx / (NHS / 2);
          const int hs = 2 * (pidx % (NHS / 2)) + (int)rank;
          const int* pe = args.plan + 4 * q8;
#if OKC_REP
          const uint8_t* wbase = rep_wslot(args, pe[0], NSLAB) + ((size_t)(hs >> 1) * args.nkst) * STW;
#else
          const uint8_t* wbase = args.wpack + ((size_t)(pe[0] * NSLAB + (hs >> 1)) * args.nkst) * STW;
#endif
          for (int kst = 0; kst < args.nkst; ++kst) {
            if (lap) mb_wait(empty0 + s * 8, ph ^ 1);
            const uint32_t dst = sb + s * Cfg<VMASK>::STAGEV;
            mb_expect_tx(full0 + s * 8, (OKC_W16 ? 16384u : 4608u) + 32768u);
#if OKC_W16
            tma5d(dst + Cfg<VMASK>::XREG, &maps.w[1], kst * 64, 8 * hs, pe[0], full0 + s * 8);
#else
            bulk_g2s(dst + Cfg<VMASK>::XREG, wbase + (size_t)kst * STW + (hs & 1) * 4096, 4096, full0 + s * 8);
            bulk_g2s(dst + Cfg<VMASK>::XREG + 4096, wbase + (size_t)kst * STW + 8192 + (hs & 1) * 512, 512, full0 + s * 8);
#endif
            tma2d_mc(dst + rank * 16384, &maps.m[3], kst * 64, pe[1] + (int)rank * 128, full0 + s * 8, 3);
            ++issued;
            if (++s == Cfg<VMASK>::NSTV) { s = 0; ph ^= 1; lap = 1; }
          }
        }
        for (int j = 0; j < Cfg<VMASK>::NSTV; ++j)
          if (issued > j) mb_wait(empty0 + j * 8, ((issued - 1 - j) / Cfg<VMASK>::NSTV) & 1);
      } else {
        int s = 0, ph = 0, lap = 0, tc = 0, rr = 0;
        const int G = gridDim.x;
        for (;;) {
          const int idx = (rr & 1) ? (G - 1 - (int)blockIdx.x) + rr * G : (int)blockIdx.x + rr * G;
          ++rr;
          if (lap) mb_wait(empty0 + s * 8, ph ^ 1);
          if (idx >= total) break;
          const int q8 = idx / NSLAB;
          const int* pe = args.plan + 4 * (gbase + q8);
          TaskDesc* dd = td + (tc & 7);
          dd->idx = idx; dd->e = pe[0]; dd->row0 = pe[1]; dd->ntask = pe[2]; dd->slab = idx - q8 * NSLAB; dd->var = pe[3];
          ++tc;
#if OKC_REP
          const uint8_t* wsrc = rep_wslot(args, pe[0], NSLAB) + ((size_t)(idx - q8 * NSLAB) * args.nkst) * STW;
#else
          const uint8_t* wsrc = args.wpack + ((size_t)(pe[0] * NSLAB + idx - q8 * NSLAB) * args.nkst) * STW;
#endif
          for (int kst = 0; kst < args.nkst; ++kst) {
            if (kst > 0 && lap) mb_wait(empty0 + s * 8, ph ^ 1);
            if (args.abl & 2) {
              mb_arrive(full0 + s * 8);
            } else {
              const uint32_t xb = (16u << pe[3]) * 128u;
              mb_expect_tx(full0 + s * 8, (uint32_t)STW + xb);
#if OKC_W16
              tma5d(sb + s * Cfg<VMASK>::STAGEV + Cfg<VMASK>::XREG, &maps.w[0], kst * 64, 16 * (idx - q8 * NSLAB), pe[0], full0 + s * 8);
#else
              bulk_g2s(sb + s * Cfg<VMASK>::STAGEV + Cfg<VMASK>::XREG, wsrc + (size_t)kst * STW, STW, full0 + s * 8);
#endif
              tma2d(sb + s * Cfg<VMASK>::STAGEV, &maps.m[pe[3]], kst * 64, pe[1], full0 + s * 8);
            }
            if (++s == Cfg<VMASK>::NSTV) { s = 0; ph ^= 1; lap = 1; }
          }
        }
      }
    }
    return;
  }
  setmaxnreg_inc();
  const int cw = wgi - 1;
  Ctx cx;
  cx.sm = sm;
  cx.sb = sb;
  cx.a = &args;
  cx.sqs = sqs;
  cx.cw = cw;
  int s = 0, ph = 0;
  cx.gbase = gbase;
  if constexpr (BIG) {
    const int Gc = gridDim.x >> 1, cid = blockIdx.x >> 1;
    for (int r = 0;; ++r) {
      const int pidx = (r & 1) ? (Gc - 1 - cid) + r * Gc : cid + r * Gc;
      const int idx = (pidx / (NHS / 2)) * NHS + 2 * (pidx % (NHS / 2)) + (int)(blockIdx.x & 1);
      if (idx >= total) break;
      run_task_big<MODE, VMASK, OPT>(cx, idx, s, ph);
    }
  } else {
    const int Gc = gridDim.x, cid = blockIdx.x;
    for (int r = 0;; ++r) {
      const int idx = (r & 1) ? (Gc - 1 - cid) + r * Gc : cid + r * Gc;
      if (idx >= total) break;
      const int var = args.plan[4 * (gbase + idx / NSLAB) + 3];
      switch (var) {
        case 0: if constexpr (VMASK & 1) run_task<16, MODE, VMASK, OPT>(cx, idx, s, ph); break;
        case 1: if constexpr (VMASK & 2) run_task<32, MODE, VMASK, OPT>(cx, idx, s, ph); break;
        case 2: if constexpr (VMASK & 4) run_task<64, MODE, VMASK, OPT>(cx, idx, s, ph); break;
        default: if constexpr (VMASK & 8) run_task<128, MODE, VMASK, OPT>(cx, idx, s, ph); break;
      }
    }
  }
}
// ---- combine, as SGLang's post-expert finalize: FP32, in slot order, rounded once ----
__global__ void __launch_bounds__(128) k_combine(const __nv_bfloat16* __restrict__ y2, const float* __restrict__ sumsq,
                                                 const float* __restrict__ gain,
                                                 const float* __restrict__ tw, const int* __restrict__ loc,
                                                 const int* __restrict__ rank, const int* __restrict__ ctl,
                                                 __nv_bfloat16* __restrict__ out, int cap) {
  __shared__ int soff[NEXP + 1];
  const int tid = threadIdx.x, t = blockIdx.x;
  compute_off(ctl, soff);
  __syncthreads();
  if (soff[NEXP] > cap) return;
  float acc[32], gw[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float4 g0 = *(const float4*)(gain + tid * 8 + r * 1024), g1 = *(const float4*)(gain + tid * 8 + r * 1024 + 4);
    gw[r * 8 + 0] = g0.x; gw[r * 8 + 1] = g0.y; gw[r * 8 + 2] = g0.z; gw[r * 8 + 3] = g0.w;
    gw[r * 8 + 4] = g1.x; gw[r * 8 + 5] = g1.y; gw[r * 8 + 6] = g1.z; gw[r * 8 + 7] = g1.w;
  }
  for (int s = 0; s < 8; ++s) {
    const int e = loc[t * 8 + s];
    if (e < 0) continue;
    const int row = soff[e] + rank[t * 8 + s];
    const float rs = fast_rsqrt(sumsq[row] * (1.0f / D) + 1e-8f);
    const float sw = tw[t * 8 + s];
    const __nv_bfloat16* yr = y2 + (size_t)row * D;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const uint4 v = *(const uint4*)(yr + tid * 8 + r * 1024);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[r * 8 + 2 * i] += ((__uint_as_float(w[i] << 16) * gw[r * 8 + 2 * i]) * rs) * sw;
        acc[r * 8 + 2 * i + 1] += ((__uint_as_float(w[i] & 0xFFFF0000u) * gw[r * 8 + 2 * i + 1]) * rs) * sw;
      }
    }
  }
  __nv_bfloat16* orow = out + (size_t)t * D;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = (uint32_t)bf16_bits(acc[r * 8 + 2 * i]) | ((uint32_t)bf16_bits(acc[r * 8 + 2 * i + 1]) << 16);
    *(uint4*)(orow + tid * 8 + r * 1024) = make_uint4(w[0], w[1], w[2], w[3]);
  }
}
#if OKC_REP
// ---- REPRT: which GPU computes each (token, slot) pair of a copied expert; every GPU computes the same split alone ----
// REP-SPLIT-BEGIN
#ifndef REP_HD
#define REP_HD __device__ __forceinline__
#endif
constexpr int REP_MAXE = 16;
constexpr int REP_MAXH = 4;
constexpr int REP_W = 2 + 2 * REP_MAXH;
REP_HD void rep_split(const int* hist, const int* tab, int* share) {
  int load[8];
  for (int r = 0; r < 8; ++r) load[r] = 0;
  for (int e = 0; e < 256; ++e) load[e >> 5] += hist[e];
  const int n = tab[0], q = tab[1] > 0 ? tab[1] : 1;
  for (int i = 0; i < n; ++i) {
    share[i * REP_MAXH] = hist[tab[4 + i * REP_W]];
    for (int j = 1; j < REP_MAXH; ++j) share[i * REP_MAXH + j] = 0;
  }
  for (int pass = 0; pass < 2; ++pass) {
    for (int i = 0; i < n; ++i) {
      const int* t = tab + 4 + i * REP_W;
      const int cnt = hist[t[0]], nh = t[1];
      const int* h = t + 2;
      int lv[REP_MAXH], sv[REP_MAXH];
      for (int j = 0; j < nh; ++j) {
        load[h[j]] -= share[i * REP_MAXH + j];
        lv[j] = load[h[j]];
        sv[j] = lv[j];
      }
      for (int a = 1; a < nh; ++a)  // sort the holders' loads, ascending
        for (int b = a; b > 0 && sv[b - 1] > sv[b]; --b) {
          const int x = sv[b];
          sv[b] = sv[b - 1];
          sv[b - 1] = x;
        }
      int sum = 0, level = 0;
      for (int m = 1; m <= nh; ++m) {
        sum += sv[m - 1];
        level = (cnt + sum) / m;
        if (m == nh || level <= sv[m]) break;
      }
      int given = 0;
      for (int j = 1; j < nh; ++j) {
        int a = level - lv[j];
        a = a > 0 ? (a / q) * q : 0;
        if (given + a > cnt) a = ((cnt - given) / q) * q;
        share[i * REP_MAXH + j] = a;
        given += a;
      }
      share[i * REP_MAXH] = cnt - given;
      for (int j = 0; j < nh; ++j) load[h[j]] += share[i * REP_MAXH + j];
    }
  }
}
REP_HD int rep_holder(const int* share, int i, int nh, int o) {
  int cum = 0;
  for (int j = 1; j < nh; ++j) {
    cum += share[i * REP_MAXH + j];
    if (o < cum) return j;
  }
  return 0;
}
// REP-SPLIT-END
__global__ void __launch_bounds__(256) k_rep_count(const int* __restrict__ ids, const int* __restrict__ tab, int* __restrict__ hist,
                                                   int* __restrict__ blk, int T) {
  __shared__ int sh[256];
  __shared__ int sc[REP_MAXE];
  __shared__ int ridx[256];
  const int tid = threadIdx.x;
  sh[tid] = 0;
  ridx[tid] = -1;
  if (tid < REP_MAXE) sc[tid] = 0;
  __syncthreads();
  if (tid < tab[0]) ridx[tab[4 + tid * REP_W]] = tid;
  __syncthreads();
  const int t = blockIdx.x * 256 + tid;
  if (t < T) {
    for (int s = 0; s < 8; ++s) {
      const int id = ids[t * 8 + s];
      if (id < 0 || id > 255) continue;
      atomicAdd(&sh[id], 1);
      const int i = ridx[id];
      if (i >= 0) atomicAdd(&sc[i], 1);
    }
  }
  __syncthreads();
  if (sh[tid]) atomicAdd(&hist[tid], sh[tid]);
  if (tid < REP_MAXE) blk[blockIdx.x * REP_MAXE + tid] = sc[tid];
}
__global__ void __launch_bounds__(256) k_rep_assign(const int* __restrict__ ids, const int* __restrict__ tab,
                                                    const int* __restrict__ hist, const int* __restrict__ blk,
                                                    int* __restrict__ eff, int T) {
  __shared__ int share[REP_MAXE * REP_MAXH];
  __shared__ int pre[REP_MAXE];
  __shared__ int wsum[REP_MAXE][8];
  __shared__ int ridx[256];
  __shared__ int sh[256];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n = tab[0], me = tab[2];
  sh[tid] = hist[tid];
  ridx[tid] = -1;
  __syncthreads();
  if (tid == 0) rep_split(sh, tab, share);
  if (tid < n) {
    ridx[tab[4 + tid * REP_W]] = tid;
    int p = 0;
    for (int b = 0; b < (int)blockIdx.x; ++b) p += blk[b * REP_MAXE + tid];
    pre[tid] = p;
  }
  __syncthreads();
  const int t = blockIdx.x * 256 + tid;
  int id[8], ri[8], ord[8];
  unsigned mask = 0;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    id[s] = t < T ? ids[t * 8 + s] : -1;
    ri[s] = (id[s] >= 0 && id[s] <= 255) ? ridx[id[s]] : -1;
    ord[s] = 0;
    if (ri[s] >= 0) mask |= 1u << ri[s];
  }
  const unsigned below = (1u << lane) - 1u;
  for (int i = 0; i < n; ++i) {
    const unsigned bal = __ballot_sync(0xffffffffu, (mask >> i) & 1u);
    if (lane == 0) wsum[i][warp] = __popc(bal);
    const int lp = __popc(bal & below);
#pragma unroll
    for (int s = 0; s < 8; ++s)
      if (ri[s] == i) ord[s] = lp;
  }
  __syncthreads();
  if (t < T) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      int v = 255;
      if (ri[s] >= 0) {
        const int i = ri[s];
        int o = pre[i] + ord[s];
        for (int w = 0; w < warp; ++w) o += wsum[i][w];
        const int* te = tab + 4 + i * REP_W;
        const int j = rep_holder(share, i, te[1], o);
        const int slot = te[2 + REP_MAXH + j];
        v = slot >= 0 ? slot : 255;
      } else if (id[s] >= 0 && id[s] <= 255 && (id[s] >> 5) == me) {
        v = id[s] & 31;
      }
      eff[t * 8 + s] = v;
    }
  }
}
#endif
// LW: whole-K WGMMA light tiles, four compute warpgroups and one producer warp.
// This body derives from the adjacent muse_spark_decode_moe.cu; its notices apply:
//   Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
//   That source is a copy, with changes, of kernels/muse_decode_layer.py from
//   https://github.com/alygg77/okc-muse-spark-kernels (commit 6cae49a), Apache License 2.0.
//   Submitted by alygg77 under the Apache License 2.0 with this notice retained.
//   Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e),
//   licensed under the Apache License 2.0.
//   Changed by team maxgrev (moe-wgs): WGS expert kernel: natural phase A order,
//   designated finisher in both phases that keeps its partial in registers, joined
//   stage barrier and one-read final pass. The last two follow
//   rohanarun/Auto-research-agent@51e240a (MIT License, Copyright (c) 2026 Rohan Arun).
//   Warp-parallel stage ranges, BF16 y and weight-ring pacing after
//   keell0renz/muse-open-kernel-challenge (Apache License 2.0). The column-split final
//   pass with fixed-order sums of squares (DM_B4) is bet4_claude's.
// LW adds no split-K fixups, grid barrier or global scratch; nkst must be a multiple of LW_KS (the host passes 64).
#if !OKC_W16
constexpr int LW_NS = 3, LW_KS = 4, LW_X = 32768, LW_STAGE = LW_X + LW_KS * STW;
constexpr int LW_STG = LW_NS * LW_STAGE;
constexpr int LW_BARS = LW_STG + 16384;
constexpr int LW_TD = LW_BARS + 128;
constexpr int LW_SQ = LW_BARS + 512;
constexpr int LW_SMEM = LW_SQ + 4 * 64 * 4 + 1024;
#define LW_R4(K, i) K(d[i]), K(d[i + 1]), K(d[i + 2]), K(d[i + 3])
#define LW_R8(K) LW_R4(K, 0), LW_R4(K, 4)
#define LW_R16(K) LW_R8(K), LW_R4(K, 8), LW_R4(K, 12)
#define LW_R32(K) LW_R16(K), LW_R4(K, 16), LW_R4(K, 20), LW_R4(K, 24), LW_R4(K, 28)
#define LW_WO(x) "=f"(x)
#define LW_RW(x) "+f"(x)
#define LW_S8 "%0, %1, %2, %3, %4, %5, %6, %7"
#define LW_S16 LW_S8 ", %8, %9, %10, %11, %12, %13, %14, %15"
#define LW_S32 LW_S16 ", %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define LW_MMA(NN, ACC, AB, LIST) \
  template <> struct LWMMA<NN> { \
    RD static void mma0(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) { \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #NN "k16.f32.bf16.bf16 {" ACC "}, {" AB ", 0, 1, 1, 0;\n" \
                   : LIST(LW_WO) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b)); \
    } \
    RD static void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) { \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #NN "k16.f32.bf16.bf16 {" ACC "}, {" AB ", 1, 1, 1, 0;\n" \
                   : LIST(LW_RW) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b)); \
    } \
  }
template <int N> struct LWMMA;
LW_MMA(16, LW_S8, "%8, %9, %10, %11}, %12", LW_R8);
LW_MMA(32, LW_S16, "%16, %17, %18, %19}, %20", LW_R16);
LW_MMA(64, LW_S32, "%32, %33, %34, %35}, %36", LW_R32);
template <bool V> struct LWFirst { static constexpr bool value = V; };
template <int N, int MODE>
RD void lw_epilogue(uint8_t* sm, const Args& a, int idx, int gbase, float* acc) {
  constexpr int NSLAB = MODE == 1 ? 32 : 16;
  constexpr int ET = N < 32 ? N : 32;
  const int tc = threadIdx.x, wg = tc >> 7, tw = tc & 127;
  const int lane = tc & 31, q = (tc >> 5) & 3, lr = lane & 7, li = lane >> 3;
  const int* pe = a.plan + 4 * (gbase + idx / NSLAB);
  const int row0 = pe[1], ntask = pe[2], slab = idx % NSLAB;
  const float scale = a.gsk[pe[0]] * 256.f;
  const uint32_t gs = pack_cvt(scale, scale);
  uint8_t* stg = sm + LW_STG + wg * 4096;
  const uint32_t stg_u = smem_u32(stg);
  float* sq = reinterpret_cast<float*>(sm + LW_SQ);
  const int bar = 1 + wg;
  float gains[8];
  if constexpr (MODE == 2) {
    const int col = slab * 256 + wg * 64 + (tw & 7) * 8;
    const float4 g0 = *reinterpret_cast<const float4*>(a.gain + col);
    const float4 g1 = *reinterpret_cast<const float4*>(a.gain + col + 4);
    gains[0] = g0.x; gains[1] = g0.y; gains[2] = g0.z; gains[3] = g0.w;
    gains[4] = g1.x; gains[5] = g1.y; gains[6] = g1.z; gains[7] = g1.w;
  }
#pragma unroll
  for (int pass = 0; pass < N / ET; ++pass) {
    if constexpr (MODE == 1) {
      uint32_t packed[ET / 8];
#pragma unroll
      for (int j = 0; j < ET / 8; ++j) {
        const int base = 4 * (pass * (ET / 8) + j);
        const uint32_t g = hmul2(pack_cvt(acc[base], acc[base + 1]), gs);
        const uint32_t u = hmul2(pack_cvt(acc[base + 2], acc[base + 3]), gs);
        packed[j] = pack_cvt(stock_silu(__uint_as_float(g << 16)) * __uint_as_float(u << 16),
                             stock_silu(__uint_as_float(g & 0xFFFF0000u)) * __uint_as_float(u & 0xFFFF0000u));
      }
#pragma unroll
      for (int j0 = 0; j0 < ET / 8; j0 += 4) {
        const int token = (j0 + li) * 8 + lr;
        const uint32_t address = stg_u + token * 128 + ((q ^ lr) << 4);
        if constexpr (ET == 16) stsm2_t(address, packed[0], packed[1]);
        else stsm4_t(address, packed[j0], packed[j0 + 1], packed[j0 + 2], packed[j0 + 3]);
      }
      named_bar(bar, 128);
      const int r = tw >> 2, cc = tw & 3;
      if (r < ET && pass * ET + r < ntask) {
        const uint4 value = *reinterpret_cast<const uint4*>(stg + r * 128 + ((cc ^ (r & 7)) << 4));
        *reinterpret_cast<uint4*>(a.outp + (size_t)(row0 + pass * ET + r) * D + slab * 128 + wg * 32 + cc * 8) = value;
      }
      named_bar(bar, 128);
    } else {
      uint32_t pa[ET / 8], pb[ET / 8];
#pragma unroll
      for (int j = 0; j < ET / 8; ++j) {
        const int base = 4 * (pass * (ET / 8) + j);
        pa[j] = hmul2(pack_cvt(acc[base], acc[base + 1]), gs);
        pb[j] = hmul2(pack_cvt(acc[base + 2], acc[base + 3]), gs);
      }
#pragma unroll
      for (int j0 = 0; j0 < ET / 8; j0 += 2) {
        const int token = (j0 + (li >> 1)) * 8 + lr;
        const int chunk = q * 2 + (li & 1);
        const uint32_t address = stg_u + token * 128 + ((chunk ^ lr) << 4);
        stsm4_t(address, pa[j0], pb[j0], pa[j0 + 1], pb[j0 + 1]);
      }
      named_bar(bar, 128);
#pragma unroll
      for (int kq = 0; kq < ET / 16; ++kq) {
        const int i = tw + kq * 128, r = i >> 3, cc = i & 7;
        const uint4 value = *reinterpret_cast<const uint4*>(stg + r * 128 + ((cc ^ (r & 7)) << 4));
        const uint32_t words[4] = {value.x, value.y, value.z, value.w};
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float lo = __uint_as_float(words[k] << 16) * gains[2 * k];
          const float hi = __uint_as_float(words[k] & 0xFFFF0000u) * gains[2 * k + 1];
          ss += lo * lo + hi * hi;
        }
        ss += shfl_xor_f(ss, 1);
        ss += shfl_xor_f(ss, 2);
        ss += shfl_xor_f(ss, 4);
        if (pass * ET + r < ntask) {
          *reinterpret_cast<uint4*>(a.outp + (size_t)(row0 + pass * ET + r) * D + slab * 256 + wg * 64 + cc * 8) = value;
          if (cc == 0) sq[wg * 64 + pass * ET + r] = ss;
        }
      }
      named_bar(bar, 128);
    }
  }
  if constexpr (MODE == 2) {
    named_bar(5, 512);
    if (tc < ntask) {
      const float ss = ((sq[tc] + sq[64 + tc]) + sq[128 + tc]) + sq[192 + tc];
      atomic_add_f(a.sumsq + row0 + tc, ss);
    }
    named_bar(5, 512);
  }
}
template <int N, int MODE>
RD void lw_task(uint8_t* sm, const Args& a, int idx, int gbase, int& slot, int& parity) {
  const int tc = threadIdx.x, wg = tc >> 7, lane = tc & 31, q = (tc >> 5) & 3;
  const uint32_t sb = smem_u32(sm), full = sb + LW_BARS, empty = full + LW_NS * 8;
  const int unit = wg * 4 + q, scale_group = lane >> 2, quad = lane & 3;
  float acc[N / 2];
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    mb_wait(full + slot * 8, parity);
    const uint8_t* weights = sm + slot * LW_STAGE + LW_X;
    uint4 codes_next = *reinterpret_cast<const uint4*>(weights + unit * 512 + lane * 16);
    uint2 scales = *reinterpret_cast<const uint2*>(weights + 8192 + unit * 64 + scale_group * 8);
#pragma unroll
    for (int piece = 0; piece < LW_KS; ++piece) {
      const uint4 codes = codes_next;
      if (piece + 1 < LW_KS)
        codes_next = *reinterpret_cast<const uint4*>(weights + (piece + 1) * STW + unit * 512 + lane * 16);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t af[4];
        const uint32_t pick = MODE == 1 ? (uint32_t)quad : (uint32_t)kk;
        const uint32_t sel = 0x4040u | pick | (pick << 8);
        const uint32_t sg = byte_perm(scales.x, 0, sel) * 16u + 0x77007700u;
        const uint32_t s8 = byte_perm(scales.y, 0, sel) * 16u + 0x77007700u;
        const uint32_t code = kk == 0 ? codes.x : kk == 1 ? codes.y : kk == 2 ? codes.z : codes.w;
        decode_frag(code, sg, s8, af);
        if (kk == 3 && piece + 1 < LW_KS)
          scales = *reinterpret_cast<const uint2*>(weights + (piece + 1) * STW + 8192 + unit * 64 + scale_group * 8);
        wg_fence();
        const uint64_t descriptor = bdesc(sb + slot * LW_STAGE + piece * N * 128 + kk * 32);
        if (FIRST && piece == 0 && kk == 0)
          LWMMA<N>::mma0(acc, af[0], af[1], af[2], af[3], descriptor);
        else
          LWMMA<N>::mma(acc, af[0], af[1], af[2], af[3], descriptor);
        wg_commit();
        wg_wait<0>();
      }
    }
    syncwarp();
    if (lane == 0) mb_arrive(empty + slot * 8);
    if (++slot == LW_NS) { slot = 0; parity ^= 1; }
  };
  stage(LWFirst<true>{});
#pragma unroll 1
  for (int k0 = LW_KS; k0 < a.nkst; k0 += LW_KS) stage(LWFirst<false>{});
  lw_epilogue<N, MODE>(sm, a, idx, gbase, acc);
}
template <int MODE>
__global__ void __launch_bounds__(544, 1) k_light_wgs(const __grid_constant__ Maps maps, const __grid_constant__ Args args) {
  DYN_SMEM_DECL(lw_smem);
  const uint32_t raw = smem_u32(lw_smem), pad = (1024u - (raw & 1023u)) & 1023u;
  uint8_t* sm = lw_smem + pad;
  const uint32_t sb = raw + pad, full = sb + LW_BARS, empty = full + LW_NS * 8;
  int* tasks = reinterpret_cast<int*>(sm + LW_TD);
  constexpr int NSLAB = MODE == 1 ? 32 : 16;
  const int gbase = args.ctl[CTL_NGB] + args.ctl[CTL_NGH];
  const int total = (args.ctl[CTL_NG] - gbase) * NSLAB;
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int s = 0; s < LW_NS; ++s) { mb_init(full + s * 8, 1); mb_init(empty + s * 8, 16); }
    fence_barrier_init();
  }
  __syncthreads();
  if (warp_uniform(tid >> 5) == 16) {
    if (tid == 512) {
      int slot = 0, parity = 0, lap = 0, sequence = 0;
      int* queue = args.ctl + CTL_Q + (MODE - 1) * 3 + 1;
      for (;;) {
        const int idx = atomic_add_i(queue, 1);
        if (lap) mb_wait(empty + slot * 8, parity ^ 1);
        tasks[sequence++ & 7] = idx < total ? idx : -1;
        if (idx >= total) { mb_arrive(full + slot * 8); break; }
        const int* pe = args.plan + 4 * (gbase + idx / NSLAB);
        const int slab = idx % NSLAB;
#if OKC_REP
        const uint8_t* weight = rep_wslot(args, pe[0], NSLAB) + ((size_t)slab * args.nkst) * STW;
#else
        const uint8_t* weight = args.wpack + ((size_t)(pe[0] * NSLAB + slab) * args.nkst) * STW;
#endif
        const uint32_t xb = (16u << pe[3]) * 128u;
        for (int k0 = 0; k0 < args.nkst; k0 += LW_KS) {
          if (k0 && lap) mb_wait(empty + slot * 8, parity ^ 1);
          const uint32_t dest = sb + slot * LW_STAGE;
          mb_expect_tx(full + slot * 8, LW_KS * STW + LW_KS * xb);
          bulk_g2s(dest + LW_X, weight + (size_t)k0 * STW, LW_KS * STW, full + slot * 8);
#pragma unroll
          for (int h = 0; h < LW_KS; ++h)
            tma2d(dest + h * xb, &maps.m[pe[3]], (k0 + h) * 64, pe[1], full + slot * 8);
          if (++slot == LW_NS) { slot = 0; parity ^= 1; lap = 1; }
        }
      }
    }
    return;
  }
  int slot = 0, parity = 0, sequence = 0;
  for (;;) {
    mb_wait(full + slot * 8, parity);
    const int idx = tasks[sequence++ & 7];
    if (idx < 0) break;
    const int var = args.plan[4 * (gbase + idx / NSLAB) + 3];
    switch (var) {
      case 0: lw_task<16, MODE>(sm, args, idx, gbase, slot, parity); break;
      case 1: lw_task<32, MODE>(sm, args, idx, gbase, slot, parity); break;
      case 2: lw_task<64, MODE>(sm, args, idx, gbase, slot, parity); break;
      default: __trap();
    }
  }
}
template <int MODE>
static cudaError_t launch_light_wgs(cudaStream_t st, int prio, const Maps& m, const Args& a, int sms) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(sms); cfg.blockDim = dim3(544); cfg.dynamicSmemBytes = LW_SMEM; cfg.stream = st;
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributePriority; attr.val.priority = prio; cfg.attrs = &attr; cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, k_light_wgs<MODE>, m, a);
}
#endif
typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int make_map(CUtensorMap* tm, const void* base, int64_t rows, int box_rows) {
  static EncodeFn enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc)
      return -100;
  }
  cuuint64_t dims[2] = {(cuuint64_t)D, (cuuint64_t)rows}, stride[1] = {(cuuint64_t)D * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows}, es[2] = {1, 1};
  return (int)enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)base, dims, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
#if OKC_W16
static int make_wmap(CUtensorMap* tm, const void* base, int mode, int ng) {
  static EncodeFn enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc)
      return -100;
  }
  constexpr cuuint64_t R = 2 * D;
  const cuuint64_t dims[5] = {D, 8, 2, mode == 1 ? D / 8u : D / 16u, NEXP};
  const cuuint64_t stride[4] = {R, mode == 1 ? D * R : 8 * R, mode == 1 ? 8 * R : 16 * R, (mode == 1 ? 2 * D : D) * R};
  const cuuint32_t box[5] = {64, 8, 2, (cuuint32_t)ng, 1}, es[5] = {1, 1, 1, 1, 1};
  return (int)enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 5, (void*)base, dims, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
#endif
static int g_sms = 0;
static cudaStream_t g_side[2] = {}, g_side2[2] = {};
static cudaEvent_t g_ev[2][6];
static int g_prio_hi = 0, g_prio_lo = 0, g_prio_mid = 0;
constexpr int HEAVY_VMASK = 8, BIG_VMASK = 40;
constexpr int HEAVY_OPT = 24 | (1 << 20), BIG_OPT = HEAVY_OPT | 64;
template <int VMASK, int CLS, int OPT>
static cudaError_t set_smem_attrs() {
  cudaError_t e = cudaFuncSetAttribute(k_gemm<1, VMASK, CLS, OPT>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<VMASK>::SMEMV);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_gemm<2, VMASK, CLS, OPT>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<VMASK>::SMEMV);
  return e;
}
int moe_init() {
  cudaError_t e = set_smem_attrs<HEAVY_VMASK, 0, HEAVY_OPT>();
  if (e == cudaSuccess) e = set_smem_attrs<BIG_VMASK, 3, BIG_OPT>();
#if !OKC_W16
  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_light_wgs<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, LW_SMEM);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_light_wgs<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, LW_SMEM);
#endif
  if (e != cudaSuccess) return -(int)e;
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, dev);
  if (!g_side[0]) {
    cudaDeviceGetStreamPriorityRange(&g_prio_lo, &g_prio_hi);
    g_prio_mid = (g_prio_lo + g_prio_hi) / 2;
    for (int z = 0; z < 2; ++z) {
      if (cudaStreamCreateWithPriority(&g_side[z], cudaStreamNonBlocking, g_prio_lo) != cudaSuccess) return -200;
      if (cudaStreamCreateWithPriority(&g_side2[z], cudaStreamNonBlocking, g_prio_mid) != cudaSuccess) return -200;
      for (int i = 0; i < 6; ++i)
        if (cudaEventCreateWithFlags(&g_ev[z][i], cudaEventDisableTiming) != cudaSuccess) return -201;
    }
  }
  return g_sms;
}
template <class K>
static cudaError_t launch_gemm(K kern, int grid, cudaStream_t st, int prio, const Maps& m, const Args& a, int smem, int cluster = 1) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributePriority;
  attr[0].val.priority = prio;
  cfg.numAttrs = 1;
  if (cluster > 1) {
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = cluster;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.numAttrs = 2;
  }
  cfg.attrs = attr;
  return cudaLaunchKernelEx(&cfg, kern, m, a);
}
template <int MODE>
static void gemm_pair(cudaStream_t st, const Maps& m, const Args& a, int ev0, int ev1, int ev2, int z) {
  cudaEvent_t* ev = g_ev[z];
  cudaEventRecord(ev[ev0], st);
  cudaStreamWaitEvent(g_side[z], ev[ev0], 0);
  cudaStreamWaitEvent(g_side2[z], ev[ev0], 0);
  launch_gemm(k_gemm<MODE, BIG_VMASK, 3, BIG_OPT>, (g_sms / 2) * 2, st, g_prio_hi, m, a, Cfg<BIG_VMASK>::SMEMV, 2);
  launch_gemm(k_gemm<MODE, HEAVY_VMASK, 0, HEAVY_OPT>, g_sms, g_side2[z], g_prio_mid, m, a, Cfg<HEAVY_VMASK>::SMEMV);
#if !OKC_W16
  launch_light_wgs<MODE>(g_side[z], g_prio_lo, m, a, g_sms);
#endif
  cudaEventRecord(ev[ev1], g_side[z]);
  cudaStreamWaitEvent(st, ev[ev1], 0);
  cudaEventRecord(ev[ev2], g_side2[z]);
  cudaStreamWaitEvent(st, ev[ev2], 0);
}
int moe_forward(int T, int64_t xin, int64_t normw, int64_t ids, int64_t tw, int64_t local_start, int64_t w1, int64_t w2,
                int64_t gsk1, int64_t gsk2, int64_t gain, int64_t ctl, int64_t loc, int64_t rank, int64_t plan, int64_t xs,
                int64_t inter, int64_t sumsq, int64_t out, int rows, int64_t ovf, int z, int nkst, int64_t stream_
#if OKC_REP
                , int64_t w1r, int64_t w2r
#endif
) {
  cudaStream_t st = (cudaStream_t)stream_;
  if (rows < 256 || z < 0 || z > 1) return -300;
  if (g_sms == 0) {
    int r = moe_init();
    if (r < 0) return r;
  }
  cudaMemsetAsync((void*)ctl, 0, CTL_SIZE * 4, st);
  cudaMemsetAsync((void*)sumsq, 0, (size_t)rows * 4, st);
  if (ovf) cudaMemsetAsync((void*)ovf, 0, 1, st);
  k_route<<<(T * 8 + 255) / 256, 256, 0, st>>>((const int*)ids, (const int*)local_start, (int*)loc, (int*)rank, (int*)ctl, T * 8);
  k_scatter<<<T, 128, 0, st>>>((const __nv_bfloat16*)xin, (const float*)normw, (__nv_bfloat16*)xs, (const int*)loc,
                                (const int*)rank, (int*)ctl, (int*)plan, 2, rows - 256, (bool*)ovf);
  Maps m1, m2;
  for (int v = 0; v < 4; ++v) {
    int e = make_map(&m1.m[v], (const void*)xs, rows, 16 << v);
    if (e) return e;
    e = make_map(&m2.m[v], (const void*)inter, rows, 16 << v);
    if (e) return e;
  }
#if OKC_W16
  for (int v = 0; v < 2; ++v) {
    int e = make_wmap(&m1.w[v], (const void*)w1, 1, 16 >> v);
    if (!e) e = make_wmap(&m2.w[v], (const void*)w2, 2, 16 >> v);
    if (e) return e;
  }
#endif
  Args a1{(const uint8_t*)w1, (const float*)gsk1, (const float*)gain, (const int*)plan, (int*)ctl, (__nv_bfloat16*)inter, (float*)sumsq, nkst, 0};
  Args a2{(const uint8_t*)w2, (const float*)gsk2, (const float*)gain, (const int*)plan, (int*)ctl, (__nv_bfloat16*)xs, (float*)sumsq, nkst, 0};
#if OKC_REP
  a1.wrep = (const unsigned long long*)w1r;
  a2.wrep = (const unsigned long long*)w2r;
#endif
  gemm_pair<1>(st, m1, a1, 0, 1, 4, z);
  gemm_pair<2>(st, m2, a2, 2, 3, 5, z);
  k_combine<<<T, 128, 0, st>>>((const __nv_bfloat16*)xs, (const float*)sumsq, (const float*)gain, (const float*)tw, (const int*)loc,
                                (const int*)rank, (const int*)ctl, (__nv_bfloat16*)out, rows - 256);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
#if OKC_REP
int moe_assign(int T, int64_t ids, int64_t tab, int64_t hist, int64_t blk, int64_t eff, int64_t stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  const int nb = (T + 255) / 256;
  cudaMemsetAsync((void*)hist, 0, 256 * 4, st);
  k_rep_count<<<nb, 256, 0, st>>>((const int*)ids, (const int*)tab, (int*)hist, (int*)blk, T);
  k_rep_assign<<<nb, 256, 0, st>>>((const int*)ids, (const int*)tab, (const int*)hist, (const int*)blk, (int*)eff, T);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
#endif
