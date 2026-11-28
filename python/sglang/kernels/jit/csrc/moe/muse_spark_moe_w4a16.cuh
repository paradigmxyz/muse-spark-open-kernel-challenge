#pragma once

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int KD = 4096;

// The bit decode's value * 2^-126 times a scale at 2^119 is scaled by 2^7, an exact power of two.
constexpr float GSCL = 128.f;
__device__ __forceinline__ uint32_t spair(uint32_t w, int hi) {
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * 16u + 0x77807780u;
}
__device__ __forceinline__ uint32_t spair_k(uint32_t w, int hi, uint32_t k16) {
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * k16 + 0x77807780u;
}

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
// A heavy unit's weight words with an L2 evict_last hint (fewer cycles a call on sm_90); the same values.
__device__ __forceinline__ uint4 ldg_keep(const uint4* p) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ uint64_t pol_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk_row_ef(void* s, const void* g, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::
          "r"((uint32_t)__cvta_generic_to_shared(s)),
      "l"(g),
      "r"(bytes),
      "r"(bar),
      "l"(pol_first())
      : "memory");
}
__device__ __forceinline__ void bulk_row(void* s, const void* g, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                   (uint32_t)__cvta_generic_to_shared(s)),
               "l"(g),
               "r"(bytes),
               "r"(bar)
               : "memory");
}

__device__ __forceinline__ void dqx(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t ax = __funnelshift_l(q, q, 3), bx = q ^ ax;
  r0 = q & M;
  r1 = ax & M;
  r2 = (bx * 32u) & M;
  r3 = __funnelshift_l(bx, bx, 11) & M;
}

// A warp's weights, a K step of 256 as codes [b 4][lane 32][16 B] then block scales [lane 32][8 B].
constexpr int GSTEP = 2304;
constexpr int GUNIT = 16 * GSTEP;
constexpr int GXS = 64 * 512;
constexpr int GSC = 8 * 256;
constexpr int GFL = 3 * GXS + 4 * GSC;
constexpr int GSMEM = GFL + 128 * 4 + 64 + 32 + 1024;
constexpr int GEP = GFL + 128 * 4;
constexpr int GMB = GEP + 64;
constexpr int CSTEP = 8 * GSTEP;
template <int N>
__host__ __device__ constexpr int gring() {
  return N <= 16 ? 4 : N <= 32 ? 3 : 0;
}
constexpr int GNRB1 = 64, GNRB2 = 32;

struct GParams {
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const int* cnt;
  const int* run;
  const int* lists;
  const __nv_bfloat16* xg;
  __nv_bfloat16* inter;
  float* y;
  int* sync;
  const int4* itab;
  int P, maxt;
  uint32_t k16;
};
struct GPush {
  const int* dst;
  uint8_t* peer[8];
};

__device__ __forceinline__ int ld_acquire(const int* a) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16s(uint32_t s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(g));
}
__device__ __forceinline__ void cp_async16z(uint32_t s, const void* g, uint32_t sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(sz));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
      "[%5];\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(smem_u32(bar))
      : "memory");
}
struct ActMaps {
  CUtensorMap x[12];
  CUtensorMap i[12];
};
struct ScMaps {
  CUtensorMap w[2];
};
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
      "[%4];\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)),
      "r"(c0),
      "r"(c1),
      "r"(smem_u32(bar))
      : "memory");
}
__device__ __forceinline__ uint64_t gdesc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int K>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory");
}
__device__ __forceinline__ void ring_fill(uint8_t* rg, uint64_t* mb, const uint8_t* wblk, int t, int rd) {
  const int s = t % rd;
  mbar_expect_tx(mb + s, CSTEP);
  bulk_row(rg + s * CSTEP, wblk + (size_t)t * CSTEP, CSTEP, smem_u32(mb + s));
}

__device__ __forceinline__ void ring_fill_ef(uint8_t* rg, uint64_t* mb, const uint8_t* wblk, int t, int rd) {
  const int s = t % rd;
  mbar_expect_tx(mb + s, CSTEP);
  bulk_row_ef(rg + s * CSTEP, wblk + (size_t)t * CSTEP, CSTEP, smem_u32(mb + s));
}
__device__ __forceinline__ void ring_fill_at(uint8_t* rg, uint64_t* mb, const uint8_t* wblk, int t, int s) {
  mbar_expect_tx(mb + s, CSTEP);
  bulk_row_ef(rg + s * CSTEP, wblk + (size_t)t * CSTEP, CSTEP, smem_u32(mb + s));
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}

// Both GEMMs sum K in one FP32 accumulator in tile order; stock's Marlin reduces FP32 slices.
#define WG_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define WG_D8(i) WG_D4(i), WG_D4(i + 4)
#define WG_D16(i) WG_D8(i), WG_D8(i + 8)
#define WG_D32(i) WG_D16(i), WG_D16(i + 16)
#define WG_D64(i) WG_D32(i), WG_D32(i + 32)
// The accumulator registers of an N-column wgmma, N / 2 of them, each list the one before it and more.
#define WG_R4 "%0, %1, %2, %3"
#define WG_R8 WG_R4 ", %4, %5, %6, %7"
#define WG_R12 WG_R8 ", %8, %9, %10, %11"
#define WG_R16 WG_R12 ", %12, %13, %14, %15"
#define WG_R20 WG_R16 ", %16, %17, %18, %19"
#define WG_R24 WG_R20 ", %20, %21, %22, %23"
#define WG_R32 WG_R24 ", %24, %25, %26, %27, %28, %29, %30, %31"
#define WG_R48 WG_R32 ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define WG_R64 WG_R48 ", %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define WG_R128                                                                                                  \
  WG_R64                                                                                                         \
  ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, "  \
  "%85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, "    \
  "%105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, " \
  "%123, %124, %125, %126, %127"

template <int N>
struct Wg;

// Wg<N>::run is one wgmma m64nNk16 into d; REGS and D name its N / 2 accumulators.
#define WG(N, REGS, A0, A1, A2, A3, DB, P, ...)                                                                      \
  template <>                                                                                                        \
  struct Wg<N> {                                                                                                     \
    __device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db) {                      \
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #P                                                           \
                   ", 0;\n"                                                                                          \
                   "wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" REGS "}, {%" #A0 ", %" #A1 ", %" #A2 \
                   ", %" #A3 "}, %" #DB ", p, 1, 1, 0;\n}\n"                                                         \
                   : __VA_ARGS__                                                                                     \
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));                                   \
    }                                                                                                                \
  }
WG(8, WG_R4, 4, 5, 6, 7, 8, 9, WG_D4(0));
WG(16, WG_R8, 8, 9, 10, 11, 12, 13, WG_D8(0));
WG(24, WG_R12, 12, 13, 14, 15, 16, 17, WG_D8(0), WG_D4(8));
WG(32, WG_R16, 16, 17, 18, 19, 20, 21, WG_D16(0));
WG(40, WG_R20, 20, 21, 22, 23, 24, 25, WG_D16(0), WG_D4(16));
WG(48, WG_R24, 24, 25, 26, 27, 28, 29, WG_D16(0), WG_D8(16));
WG(64, WG_R32, 32, 33, 34, 35, 36, 37, WG_D32(0));
WG(96, WG_R48, 48, 49, 50, 51, 52, 53, WG_D32(0), WG_D16(32));
WG(128, WG_R64, 64, 65, 66, 67, 68, 69, WG_D64(0));
WG(256, WG_R128, 128, 129, 130, 131, 132, 133, WG_D64(0), WG_D64(64));

__device__ __forceinline__ void dqs(uint32_t q, uint32_t sp, uint32_t (&a)[4]) {
  uint32_t r0, r1, r2, r3;
  dqx(q, r0, r1, r2, r3);
  const __nv_bfloat162 s = *reinterpret_cast<__nv_bfloat162*>(&sp);
  const __nv_bfloat162 lo = __low2bfloat162(s), hi = __high2bfloat162(s);
  __nv_bfloat162 v;
  v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r0), lo);
  a[0] = *reinterpret_cast<uint32_t*>(&v);
  v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r1), hi);
  a[1] = *reinterpret_cast<uint32_t*>(&v);
  v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r2), lo);
  a[2] = *reinterpret_cast<uint32_t*>(&v);
  v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r3), hi);
  a[3] = *reinterpret_cast<uint32_t*>(&v);
}

// SiLU(gate) * up rounded to BF16, in the instructions stock's silu_and_mul compiles to.
__device__ __forceinline__ __nv_bfloat16 silu_mul(float ga, float up) {
  return __float2bfloat16(__fdividef(ga, 1.f + __expf(-ga)) * up);
}

// GEMM1's epilogue store, which permutes inter's columns within each block of 64.
template <int N>
__device__ __forceinline__ void store_inter(
    __nv_bfloat16* inter, const float (&acc)[N / 2], float scl, int r0, int rb, int cnt, int warp, int g, int t) {
  const int r = 8 * warp + g, tt = r >> 4, ss = (r >> 2) & 3, jj = r & 3;
  const int col = rb * 64 + 16 * ss + 2 * tt + (jj & 1) + 8 * (jj >> 1);
#pragma unroll
  for (int j = 0; j < N / 8; ++j)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int n = 8 * j + 2 * t + c;
      if (n < cnt) {
        const float ga = acc[4 * j + c] * scl, up = acc[4 * j + 2 + c] * scl;
        inter[(size_t)(r0 + n) * KD + col] = silu_mul(ga, up);
      }
    }
}

template <int N>
__device__ __forceinline__ void store_y(
    __nv_bfloat16* y, const float (&acc)[N / 2], float scl, const int* fl, int rb, int cnt, int warp, int g, int t) {
  const int row = rb * 128 + warp * 16 + g;
#pragma unroll
  for (int j = 0; j < N / 8; ++j)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int n = 8 * j + 2 * t + c;
      if (n < cnt) {
        __nv_bfloat16* yr = y + (size_t)fl[n] * KD + row;
        yr[0] = __float2bfloat16(acc[4 * j + c] * scl);
        yr[8] = __float2bfloat16(acc[4 * j + 2 + c] * scl);
      }
    }
}

template <int N>
__device__ __forceinline__ void gepi(const GParams& p, const GPush& gp, uint8_t* sm, float (&acc)[N / 2], int cnt) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, g = lane >> 2;
  const int* fl = reinterpret_cast<const int*>(sm + GFL);
  const int* ep = reinterpret_cast<const int*>(sm + GEP);
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    asm volatile("" : "+f"(acc[i])::"memory");
  const bool glu = ep[0];
  const int rb = ep[1], r0 = ep[3];
  const float scl = GSCL * (glu ? p.gs1 : p.gs2)[ep[2]];
  if (glu) {
    store_inter<N>(p.inter, acc, scl, r0, rb, cnt, warp, g, t);
  } else {
    __syncthreads();
    if (gp.dst == nullptr) {
      store_y<N>(reinterpret_cast<__nv_bfloat16*>(p.y), acc, scl, fl, rb, cnt, warp, g, t);
      return;
    }
    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(sm);
    const int col = warp * 16 + g;
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t + c;
        stg[n * 128 + col] = __float2bfloat16(acc[4 * j + c] * scl);
        stg[n * 128 + col + 8] = __float2bfloat16(acc[4 * j + 2 + c] * scl);
      }
    __syncthreads();
#pragma unroll 1
    for (int n = tid >> 4; n < cnt; n += 16) {
      const int d = gp.dst[fl[n]], k = tid & 15;
      __nv_bfloat16* row = reinterpret_cast<__nv_bfloat16*>(gp.peer[d >> 24]) + (size_t)(d & 0xffffff) * KD;
      *reinterpret_cast<uint4*>(row + rb * 128 + k * 8) = *reinterpret_cast<const uint4*>(stg + n * 128 + k * 8);
    }
  }
}

template <int N>
__device__ __forceinline__ void gtile(
    const GParams& p,
    const GPush& gp,
    uint8_t* sm,
    bool glu,
    int e,
    int cnt,
    int r0,
    int j0,
    int rb,
    int tile,
    const CUtensorMap* tms,
    uint64_t* fb) {
  constexpr int XS = N * 512;
  const CUtensorMap* tm = tms + ((cnt - 1) >> 3);
  const uint32_t xbytes = ((cnt + 7) >> 3) * 4096;
  const int bp = ((cnt + 7) >> 3) * 64;
  constexpr int RD = gring<N>();
  constexpr int NSL = (N == 64 || (RD > 0 && N >= 32)) ? 3 : 4;
  static_assert(NSL * XS + (RD > 0 ? RD * CSTEP : NSL * GSC) <= GFL, "the rings overlap the route list");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int* fl = reinterpret_cast<int*>(sm + GFL);
  int* ep = reinterpret_cast<int*>(sm + GEP);
  if (tid == 0) {
    ep[0] = glu;
    ep[1] = rb;
    ep[2] = e;
    ep[3] = r0;
  }
  const uint8_t* wbase = glu ? p.w1 : p.w2;
  const int ub = (e * (glu ? GNRB1 : GNRB2) + rb) * 8;
  const uint8_t* wblk = wbase + (size_t)ub * GUNIT;
  const uint8_t* wp = wblk + warp * GSTEP + lane * 16;
  uint64_t* mb = reinterpret_cast<uint64_t*>(sm + GMB);
  uint4 q[2][4];
  if constexpr (RD == 0) {
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
      for (int b = 0; b < 4; ++b)
        q[s][b] = ldg_stream(reinterpret_cast<const uint4*>(wp + s * CSTEP + b * 512));
  } else if (tid == 0) {
#pragma unroll
    for (int s = 0; s < RD; ++s)
      ring_fill(sm + NSL * XS, mb, wblk, s, RD);
  }
  const uint8_t* ssrc = wblk + (tid >> 4) * GSTEP + 2048 + (tid & 15) * 16;
  const uint32_t ss0 = smem_u32(sm + NSL * XS) + tid * 16;
  if (!glu) {
    while (ld_acquire(p.sync + 1 + tile) < GNRB1)
      __nanosleep(256);
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
    if (tid < N) fl[tid] = tid < cnt ? p.lists[e * p.P + j0 + tid] : -1;
  }
  const uint32_t xs0 = smem_u32(sm);
  auto xload = [&](int ks) {
    if constexpr (RD == 0) {
      if (tid < 128) cp_async16s(ss0 + (ks % NSL) * GSC, ssrc + ks * CSTEP);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    if (tid == 0) {
      mbar_expect_tx(fb + ks % NSL, xbytes);
      tma_3d(xs0 + (ks % NSL) * XS, tm, 0, r0, 4 * ks, fb + ks % NSL);
    }
  };
  xload(0);
  xload(1);
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    acc[i] = 0.f;
  uint32_t a[2][4][4];
  const uint64_t d0 = gdesc(xs0);
#pragma unroll 1
  for (int k0 = 0; k0 < 16; k0 += 2) {
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int ks = k0 + hb;
      const bool more = ks + 2 < 16;
      if (NSL == 3) wg_wait<0>();
      if constexpr (RD == 0) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      mbar_wait(fb + ks % NSL, (ks / NSL) & 1);
      __syncthreads();
      if (more)
        xload(ks + 2);
      else if constexpr (RD == 0)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
      const uint64_t d = d0 + (uint64_t)((ks % NSL) * (XS >> 4));
      uint4 qr[4];
      uint2 scw;
      if constexpr (RD == 0) {
        scw = *reinterpret_cast<const uint2*>(sm + NSL * XS + (ks % NSL) * GSC + warp * 256 + lane * 8);
#pragma unroll
        for (int b = 0; b < 4; ++b)
          qr[b] = q[hb][b];
      } else {
        if (tid == 0 && ks >= 1 && ks - 1 + RD < 16) ring_fill(sm + NSL * XS, mb, wblk, ks - 1 + RD, RD);
        mbar_wait(mb + ks % RD, (ks / RD) & 1);
        const uint8_t* wr = sm + NSL * XS + (ks % RD) * CSTEP + warp * GSTEP;
#pragma unroll
        for (int b = 0; b < 4; ++b)
          qr[b] = *reinterpret_cast<const uint4*>(wr + b * 512 + lane * 16);
        scw = *reinterpret_cast<const uint2*>(wr + 2048 + lane * 8);
      }
      uint32_t prs[4];
#pragma unroll
      for (int b = 0; b < 4; ++b)
        prs[b] = spair(b < 2 ? scw.x : scw.y, b & 1);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const uint32_t pr = prs[b];
        const uint32_t w4[4] = {qr[b].x, qr[b].y, qr[b].z, qr[b].w};
        if (NSL == 4 || b >= 2) wg_wait<1>();
#pragma unroll
        for (int s = 0; s < 4; ++s)
          dqs(w4[s], pr, a[b & 1][s]);
        if constexpr (RD == 0)
          if (more) q[hb][b] = ldg_stream(reinterpret_cast<const uint4*>(wp + (ks + 2) * CSTEP + b * 512));
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; ++s)
          Wg<N>::run(acc, a[b & 1][s], d + (uint64_t)(b * bp + s * 2));
        wg_commit();
      }
    }
  }
  gepi<N>(p, gp, sm, acc, cnt);
}

template <int N>
struct Half {
  static constexpr int HX = N * 256;
  static constexpr int NH = 3 * GXS / HX;
  const uint32_t xs0, ss0;
  const CUtensorMap* tm;
  uint64_t* fb;
  const uint8_t* ssrc;
  int cnt, r0;
  __device__ __forceinline__
  Half(const GParams& p, uint8_t* sm, bool glu, int ub, int cnt_, int r0_, const CUtensorMap* tms, uint64_t* fb_)
      : xs0(smem_u32(sm)),
        ss0(smem_u32(sm + 3 * GXS) + threadIdx.x * 16),
        tm(tms + 4 + ((cnt_ - 1) >> 4)),
        fb(fb_),
        ssrc((glu ? p.w1 : p.w2) + (size_t)ub * GUNIT + (threadIdx.x >> 4) * GSTEP + 2048 + (threadIdx.x & 15) * 16),
        cnt(cnt_),
        r0(r0_) {}
  __device__ __forceinline__ void load(int h) const {
    const int tid = threadIdx.x;
    if (h < 32) {
      if (!(h & 1) && tid < 128) cp_async16s(ss0 + ((h >> 1) % 3) * GSC, ssrc + (h >> 1) * CSTEP);
      if (tid == 0) {
        mbar_expect_tx(fb + h % NH, ((cnt + 15) >> 4) * 4096);
        tma_3d(xs0 + (h % NH) * HX, tm, 0, r0, 2 * h, fb + h % NH);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  __device__ __forceinline__ uint64_t desc(int h, int bb) const {
    return gdesc(xs0) + (uint64_t)(((h % NH) * HX + bb * (((cnt + 15) >> 4) * 2048)) >> 4);
  }
  __device__ __forceinline__ void wait(int h) const {
    mbar_wait(fb + h % NH, (h / NH) & 1);
  }
  __device__ __forceinline__ const uint8_t* scales(const uint8_t* sm, int ks) const {
    return sm + 3 * GXS + (ks % 3) * GSC + (threadIdx.x >> 5) * 256 + (threadIdx.x & 31) * 8;
  }
};

__device__ __forceinline__ void
unit_start(const GParams& p, uint8_t* sm, bool glu, int e, int cnt, int j0, int rb, int tile, int n) {
  const int tid = threadIdx.x;
  int* ep = reinterpret_cast<int*>(sm + GEP);
  if (tid == 0) {
    ep[0] = glu;
    ep[1] = rb;
    ep[2] = e;
  }
  if (!glu) {
    while (ld_acquire(p.sync + 1 + tile) < GNRB1)
      __nanosleep(256);
    if (tid < n) reinterpret_cast<int*>(sm + GFL)[tid] = tid < cnt ? p.lists[e * p.P + j0 + tid] : -1;
  }
}

// A tile of 65 to 96 routes (N 96) or 97 to 128 (N 128) in half K steps.
template <int N>
__device__ __forceinline__ void wtile(
    const GParams& p,
    const GPush& gp,
    uint8_t* sm,
    bool glu,
    int e,
    int cnt,
    int r0,
    int j0,
    int rb,
    int tile,
    const CUtensorMap* tms,
    uint64_t* fb) {
  constexpr int NQ = N == 96 ? 2 : 4;
  static_assert(N == 128 || Half<N>::NH == 4, "a 96-route tile holds four half-step slots");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) reinterpret_cast<int*>(sm + GEP)[3] = r0;
  const int ub = (e * (glu ? GNRB1 : GNRB2) + rb) * 8;
  const uint8_t* wp = (glu ? p.w1 : p.w2) + (size_t)ub * GUNIT + warp * GSTEP + lane * 16;
  uint4 q[NQ];
#pragma unroll
  for (int b = 0; b < NQ; ++b)
    q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + b * 512));
  unit_start(p, sm, glu, e, cnt, j0, rb, tile, N);
  const Half<N> hr(p, sm, glu, ub, cnt, r0, tms, fb);
  hr.load(0);
  hr.load(1);
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    acc[i] = 0.f;
  uint32_t a[2][4][4];
#pragma unroll 1
  for (int ks = 0; ks < 16; ++ks) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int h = 2 * ks + j;
      if constexpr (N == 128) wg_wait<0>();
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      hr.wait(h);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncthreads();
      hr.load(h + 2);
      const uint32_t sw = *reinterpret_cast<const uint32_t*>(hr.scales(sm, ks) + 4 * j);
#pragma unroll
      for (int bb = 0; bb < 2; ++bb) {
        const int b = N == 128 ? 2 * j + bb : bb, ab = N == 128 ? 0 : bb;
        const uint32_t w4[4] = {q[b].x, q[b].y, q[b].z, q[b].w};
        const uint32_t pr = spair(sw, bb);
        if constexpr (N == 96)
          wg_wait<1>();
        else if (bb)
          wg_wait<0>();
#pragma unroll
        for (int s = 0; s < 4; ++s)
          dqs(w4[s], pr, a[ab][s]);
        if constexpr (N == 128) {
          if (ks + 1 < 16) q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + (ks + 1) * CSTEP + b * 512));
        } else if (h + 1 < 32) {
          q[b] =
              ldg_stream(reinterpret_cast<const uint4*>(wp + ((h + 1) >> 1) * CSTEP + (2 * ((h + 1) & 1) + b) * 512));
        }
        const uint64_t d = hr.desc(h, bb);
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; ++s)
          Wg<N>::run(acc, a[ab][s], d + (uint64_t)(s * 2));
        wg_commit();
      }
    }
  }
  gepi<N>(p, gp, sm, acc, cnt);
}

constexpr int LXS = 32 * 512;
constexpr int LFL = 4 * LXS + 4 * GSC;
constexpr int LEP = LFL + 64 * 4;
constexpr int LSMEM = LFL + 64 * 4 + 32 + 56 + 1024;
constexpr int LMB = LEP + 32;
template <int N>
__host__ __device__ constexpr int lring() {
  return N <= 8 ? 3 : N <= 16 ? 2 : 0;
}

template <int N>
__device__ __forceinline__ void ltile(
    const GParams& p,
    uint8_t* sm,
    bool glu,
    int e,
    int cnt,
    int r0,
    int j0,
    int rb,
    int tile,
    const CUtensorMap* tms,
    const ScMaps& scm) {
  constexpr int XS = N * 512;
  constexpr int NSL = N <= 32 ? 4 : 2;
  constexpr int LA = NSL == 2 ? 1 : 2;
  constexpr int RD = lring<N>();
  constexpr bool TX = N > 16;
  static_assert(NSL * XS + (RD > 0 ? RD * CSTEP : NSL * GSC) <= LFL, "the rings overlap the route list");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, g = lane >> 2;
  int* fl = reinterpret_cast<int*>(sm + LFL);
  int* ep = reinterpret_cast<int*>(sm + LEP);
  if (tid == 0) {
    ep[0] = glu;
    ep[1] = rb;
    ep[2] = e;
    ep[3] = r0;
  }
  const int lv = !TX && !glu && tid < N && tid < cnt ? p.lists[e * p.P + j0 + tid] : -1;
  const uint8_t* wbase = glu ? p.w1 : p.w2;
  const int ub = (e * (glu ? GNRB1 : GNRB2) + rb) * 8;
  const uint8_t* wblk = wbase + (size_t)ub * GUNIT;
  const uint8_t* wp = wblk + warp * GSTEP + lane * 16;
  uint64_t* mb = reinterpret_cast<uint64_t*>(sm + LMB);
  uint64_t* xb = mb + 3;
  uint4 q[4];
  if constexpr (RD == 0) {
#pragma unroll
    for (int b = 0; b < 4; ++b)
      q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + b * 512));
  } else if (tid == 0) {
#pragma unroll
    for (int s = 0; s < RD; ++s)
      ring_fill_ef(sm + NSL * XS, mb, wblk, s, RD);
  }
  const uint8_t* ssrc = wblk + (tid >> 4) * GSTEP + 2048 + (tid & 15) * 16;
  const uint32_t ss0 = smem_u32(sm + NSL * XS) + tid * 16;
  if (!glu) {
    while (ld_acquire(p.sync + 1 + tile) < GNRB1)
      __nanosleep(256);
    if constexpr (TX) asm volatile("fence.proxy.async.global;\n" ::: "memory");
    if constexpr (TX)
      if (tid < N) fl[tid] = tid < cnt ? p.lists[e * p.P + j0 + tid] : -1;
  }
  const uint32_t xs0 = smem_u32(sm);
  const CUtensorMap* tm = tms + ((cnt - 1) >> 3);
  const uint32_t xbytes = ((cnt + 7) >> 3) * 4096;
  const int bp = TX ? ((cnt + 7) >> 3) * 64 : N * 8;
  const __nv_bfloat16* xsrc = (glu ? p.xg : p.inter) + (size_t)(r0 + (tid >> 5)) * KD + (tid & 31) * 8;
  constexpr int TR = 256 / N;
  const int xn = tid / TR, xc = tid % TR;
  const uint32_t xd = xs0 + (xc >> 3) * (N * 128) + xn * 128 + (((xc & 7) ^ (xn & 7)) << 4);
  const char* xq = reinterpret_cast<const char*>((glu ? p.xg : p.inter) + (size_t)(r0 + xn) * KD + xc * 8);
  const uint32_t xz = xn < cnt ? 16u : 0u;
  auto xload = [&](int ks, bool cm = true) {
    const uint32_t xs = xs0 + (ks % NSL) * XS;
    if constexpr (RD == 0 && !TX)
      if (tid < 128) cp_async16s(ss0 + (ks % NSL) * GSC, ssrc + ks * CSTEP);
    if constexpr (TX) {
      if (tid == 0) {
        mbar_expect_tx(xb + ks % NSL, xbytes + GSC);
        tma_3d(xs, tm, 0, r0, 4 * ks, xb + ks % NSL);
        tma_2d(xs0 + NSL * XS + (ks % NSL) * GSC, scm.w + (glu ? 0 : 1), 2048, ub * 16 + ks * 8, xb + ks % NSL);
      }
    } else {
      if constexpr (RD > 0) {
#pragma unroll
        for (int j = 0; j < N / 8; ++j)
          cp_async16z(
              xd + (ks % NSL) * XS + j * (TR / 8) * (N * 128), xq + (size_t)(uint32_t)(ks * 512) + j * TR * 16, xz);
      } else {
#pragma unroll
        for (int i = 0; i < N / 8; ++i) {
          const int n = (tid >> 5) + 8 * i, kc = tid & 31;
          if (n < cnt)
            cp_async16s(
                xs + (kc >> 3) * (N * 128) + n * 128 + (((kc & 7) ^ (n & 7)) << 4),
                xsrc + (size_t)(8 * i) * KD + ks * 256);
        }
      }
    }
    if constexpr (!TX)
      if (cm) asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  xload(0);
  if (LA == 2) xload(1);
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    acc[i] = 0.f;
  uint32_t a[4][4];
  const uint64_t d0 = gdesc(xs0);
  [[maybe_unused]] const uint32_t wb0 = smem_u32(sm + NSL * XS);
  [[maybe_unused]] const uint32_t wlq = warp * GSTEP + lane * 16, wls = warp * GSTEP + 2048 + lane * 8;
  [[maybe_unused]] int wsl = 0;
  [[maybe_unused]] uint32_t wph = 0;
  if constexpr (!TX)
    if (!glu && tid < N) fl[tid] = lv;
#pragma unroll(RD > 0 ? 4 : 1)
  for (int ks = 0; ks < 16; ++ks) {
    if constexpr (RD > 0) {
      if ((ks & 1) == 0) {
        wg_wait<0>();
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (ks + 2 < 16) {
          xload(ks + 2, false);
          xload(ks + 3);
        }
      } else {
        __syncthreads();
      }
    } else {
      if (NSL < 4) wg_wait<0>();
      if constexpr (!TX) {
        if (LA == 2)
          asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else
          asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      if constexpr (TX)
        mbar_wait(xb + ks % NSL, (ks / NSL) & 1);
      else
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncthreads();
      if (ks + LA < 16)
        xload(ks + LA);
      else if (LA == 2 && !TX)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    const uint64_t d = RD > 0 ? (gdesc(0) >> 32 << 32 | (uint32_t)((uint32_t)d0 + (ks % NSL) * (XS >> 4)))
                              : d0 + (uint64_t)((ks % NSL) * (XS >> 4));
    uint4 qr[4];
    uint2 scw;
    if constexpr (RD == 0) {
      scw = *reinterpret_cast<const uint2*>(sm + NSL * XS + (ks % NSL) * GSC + warp * 256 + lane * 8);
#pragma unroll
      for (int b = 0; b < 4; ++b)
        qr[b] = q[b];
    } else {
      if (tid == 0 && ks >= 1 && ks - 1 + RD < 16)
        ring_fill_at(sm + NSL * XS, mb, wblk, ks - 1 + RD, 4 % RD == 0 ? (ks - 1) % RD : wsl ? wsl - 1 : RD - 1);
      const int WSL = 4 % RD == 0 ? ks % RD : wsl;
      mbar_wait(mb + WSL, (4 % RD == 0 ? (ks / RD) & 1 : wph));
      const uint32_t wr = wb0 + WSL * CSTEP;
#pragma unroll
      for (int b = 0; b < 4; ++b)
        qr[b] = lds128(wr + wlq + b * 512);
      scw = lds64(wr + wls);
      wsl = wsl + 1 == RD ? 0 : wsl + 1;
      wph ^= wsl == 0;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t w4[4] = {qr[b].x, qr[b].y, qr[b].z, qr[b].w};
      const uint32_t pr = spair_k(b < 2 ? scw.x : scw.y, b & 1, p.k16);
      if (RD == 0 || (ks & 1) || b) wg_wait<0>();
#pragma unroll
      for (int s = 0; s < 4; ++s)
        dqs(w4[s], pr, a[s]);
      if constexpr (RD == 0)
        if (ks + 1 < 16) q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + (ks + 1) * CSTEP + b * 512));
      wg_fence();
#pragma unroll
      for (int s = 0; s < 4; ++s)
        Wg<N>::run(acc, a[s], d + (uint64_t)(b * bp + s * 2));
      wg_commit();
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    asm volatile("" : "+f"(acc[i])::"memory");
  {
    const bool glu = ep[0];
    const int rb = ep[1], r0 = ep[3];
    const float scl = GSCL * (glu ? p.gs1 : p.gs2)[ep[2]];
    if (glu) {
      store_inter<N>(p.inter, acc, scl, r0, rb, cnt, warp, g, t);
    } else {
      __syncthreads();
      store_y<N>(reinterpret_cast<__nv_bfloat16*>(p.y), acc, scl, fl, rb, cnt, warp, g, t);
    }
  }
}

template <int CAP>
__global__ void __launch_bounds__(256, 3)
    lean_kernel(GParams p, const __grid_constant__ ActMaps am, const __grid_constant__ ScMaps scm) {
  extern __shared__ __align__(1024) uint8_t gsm_raw[];
  uint8_t* sm = gsm_raw + ((1024 - (smem_u32(gsm_raw) & 1023)) & 1023);
  const int tid = threadIdx.x;
  int* claim = reinterpret_cast<int*>(sm + LEP + 16);
  int tk = 0;
  if (tid == 0) {
    tk = (int)atomicInc(reinterpret_cast<unsigned*>(p.sync), gridDim.x - 1);
#pragma unroll
    for (int i = 0; i < 7; ++i)
      mbar_init(reinterpret_cast<uint64_t*>(sm + LMB) + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (tid == 0) *claim = tk;
  __syncthreads();
  const int4 it = p.itab[*claim];
  if (it.x < 0) return;
  const bool glu = it.x >> 16;
  const int e = it.x & 0xffff, tile = it.y, cnt = it.z & 0xff, rb = it.z >> 8, r0 = it.w & 0xffff, j0 = it.w >> 16;
  const CUtensorMap* tms = glu ? am.x : am.i;
  static_assert(CAP > 40, "the tiles below CAP step 40, 32, 24, 16, 8");
  if (cnt > 40)
    ltile<CAP>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);
  else if (cnt > 32)
    ltile<40>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);
  else if (cnt > 24)
    ltile<32>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);
  else if (cnt > 16)
    ltile<24>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);
  else if (cnt > 8)
    ltile<16>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);
  else
    ltile<8>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);
  if (glu) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      atomicAdd(p.sync + 1 + tile, 1);
    }
  }
}

__global__ void __launch_bounds__(256, 2)
    grouped_kernel(GParams p, const __grid_constant__ ActMaps am, const __grid_constant__ GPush gp) {
  extern __shared__ __align__(1024) uint8_t gsm_raw[];
  uint8_t* sm = gsm_raw + ((1024 - (smem_u32(gsm_raw) & 1023)) & 1023);
  const int tid = threadIdx.x, lane = tid & 31;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  int* claim = reinterpret_cast<int*>(sm + GEP + 16);
  uint64_t* fb = reinterpret_cast<uint64_t*>(sm + GEP + 32);
  const int c = p.cnt[lane], nt = (p.run[lane] + GTC - 1) / GTC;
  const int items = (GNRB1 + GNRB2) * (int)__reduce_add_sync(0xffffffffu, (unsigned)nt);
  if ((int)blockIdx.x >= items) return;
  if (tid == 0) {
    *claim = (int)atomicInc(reinterpret_cast<unsigned*>(p.sync), items - 1);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      mbar_init(fb + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  int incl = nt, cincl = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, incl, d), b = __shfl_up_sync(0xffffffffu, cincl, d);
    if (lane >= d) {
      incl += a;
      cincl += b;
    }
  }
  const int b1 = __shfl_sync(0xffffffffu, incl, 31) * GNRB1;
  __syncthreads();
  const int item = *claim;
  const bool glu = item < b1;
  const int w = glu ? item : item - b1;
  const int tile = glu ? w >> 6 : w >> 5, rb = glu ? w & 63 : w & 31;
  const int e = __popc(__ballot_sync(0xffffffffu, incl <= tile));
  const int ts = __shfl_sync(0xffffffffu, incl - nt, e), ce = __shfl_sync(0xffffffffu, c, e);
  const int cx = __shfl_sync(0xffffffffu, cincl - c, e);
  const int j0 = (tile - ts) * GTC, cnt = min(ce - j0, GTC), r0 = cx + j0;
  if (cnt > 64 && cnt <= 96)
    wtile<96>(p, gp, sm, glu, e, cnt, r0, j0, rb, tile, glu ? am.x : am.i, fb);
  else if (GTC > 64 && cnt > 64)
    wtile<128>(p, gp, sm, glu, e, cnt, r0, j0, rb, tile, glu ? am.x : am.i, fb);
  else if (cnt > 32)
    gtile<64>(p, gp, sm, glu, e, cnt, r0, j0, rb, tile, glu ? am.x : am.i, fb);
  else if (cnt > 16)
    gtile<32>(p, gp, sm, glu, e, cnt, r0, j0, rb, tile, glu ? am.x : am.i, fb);
  else if (cnt > 8)
    gtile<16>(p, gp, sm, glu, e, cnt, r0, j0, rb, tile, glu ? am.x : am.i, fb);
  else
    gtile<8>(p, gp, sm, glu, e, cnt, r0, j0, rb, tile, glu ? am.x : am.i, fb);
  if (glu) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      atomicAdd(p.sync + 1 + tile, 1);
    }
  }
}

// The heavy path's K order, FP32 chain and epilogue arithmetic are grouped_kernel's.
constexpr int HTC = 256;
constexpr int HX = HTC * 256;
constexpr int HBAR = 3 * HX;
constexpr int HSD = HBAR + 32;  // the push's owner rows of a tile's routes, 8 bytes a route
constexpr int HSMEM = HBAR + 32 + 1024;
struct HMaps {
  CUtensorMap x;
  CUtensorMap i;
  // owner push: route r's output row goes to peer[dst[r] >> 24] at row dst[r] & 0xffffff
  const int* dst;
  uint8_t* peer[8];
};

struct HUnit {
  int item, glu, e, cnt, r0, rb, tile;
};

__device__ __forceinline__ void hbox(uint8_t* sm, const CUtensorMap* tm, int r0, int hc, int h) {
  uint64_t* fb = reinterpret_cast<uint64_t*>(sm + HBAR);
  const int s = (hc + h) % 3;
  mbar_expect_tx(fb + s, HX);
  tma_3d(smem_u32(sm) + s * HX, tm, 0, r0, 2 * h, fb + s);
}

__device__ __forceinline__ const uint8_t* hweights(const GParams& p, const HUnit& u) {
  const int tid = threadIdx.x;
  const int ub = (u.e * (u.glu ? GNRB1 : GNRB2) + u.rb) * 8;
  return (u.glu ? p.w1 : p.w2) + (size_t)ub * GUNIT + (tid >> 5) * GSTEP + (tid & 31) * 16;
}

template <bool kPush, typename D>
__device__ __forceinline__ void htile(
    const GParams& p,
    uint8_t* sm,
    const HMaps& hm,
    const HUnit& u,
    int hc,
    uint4 (&q)[4],
    uint2& sc,
    HUnit& nx,
    int& boxed,
    int total,
    D&& decode) {
  constexpr int N = HTC;
  const bool glu = u.glu;
  const int e = u.e, cnt = u.cnt, r0 = u.r0, rb = u.rb;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, g = lane >> 2;
  const uint8_t* wp = hweights(p, u);
  const uint8_t* sp = wp + 2048 - lane * 8;
  const uint8_t* nwp = wp;
  uint64_t* fb = reinterpret_cast<uint64_t*>(sm + HBAR);
  const uint32_t xs0 = smem_u32(sm);
  int* claim = reinterpret_cast<int*>(sm + HBAR + 24);
  const CUtensorMap* tm = glu ? &hm.x : &hm.i;
  nx.item = total;
  boxed = 0;
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    acc[i] = 0.f;
  uint32_t a[2][4][4];
  // K step ks of 16: the last two (END 1, 2) also claim the next unit and start its weights, scales and first boxes.
  auto kstep = [&](int ks, int END) {
    const uint2 sw = sc;
    if (END < 2)
      sc = __ldg(reinterpret_cast<const uint2*>(sp + (ks + 1) * CSTEP));
    else if (nx.item < total)
      sc = __ldg(reinterpret_cast<const uint2*>(nwp + 2048 - lane * 8));
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int h = 2 * ks + j, s = (hc + h) % 3;
#pragma unroll
      for (int bb = 0; bb < 2; ++bb) {
        const int b = 2 * j + bb;
        const uint32_t w4[4] = {q[b].x, q[b].y, q[b].z, q[b].w};
        const uint32_t pr = spair(j ? sw.y : sw.x, bb);
        wg_wait<1>();
#pragma unroll
        for (int i = 0; i < 4; ++i)
          dqs(w4[i], pr, a[bb][i]);
        if (END < 2)
          q[b] = ldg_keep(reinterpret_cast<const uint4*>(wp + (ks + 1) * CSTEP + b * 512));
        else if (nx.item < total)
          q[b] = ldg_keep(reinterpret_cast<const uint4*>(nwp + b * 512));
        if (bb == 0) {
          mbar_wait(fb + s, ((hc + h) / 3) & 1);
        } else if (END < 2) {
          if (END == 1 && j == 1 && tid == 0) *claim = atomicAdd(p.sync, 1);
          __syncthreads();
          if (tid == 0) hbox(sm, tm, r0, hc, h + 2);
          if (END == 1 && j == 1) {
            nx = decode(*claim);
            if (nx.item < total) nwp = hweights(p, nx);
          }
        } else {
          __syncthreads();
          if (tid == 0) {
            if (j == 0) boxed = nx.item < total && (nx.glu || ld_acquire(p.sync + 1 + nx.tile) >= GNRB1);
            if (boxed) {
              if (!nx.glu) asm volatile("fence.proxy.async.global;\n" ::: "memory");
              hbox(sm, nx.glu ? &hm.x : &hm.i, nx.r0, hc + 32, j);
            }
          }
        }
        const uint64_t d = gdesc(xs0 + s * HX + bb * (N * 128));
        wg_fence();
#pragma unroll
        for (int i = 0; i < 4; ++i)
          Wg<N>::run(acc, a[bb][i], d + (uint64_t)(i * 2));
        wg_commit();
      }
    }
  };
#pragma unroll 1
  for (int ks = 0; ks < 14; ++ks)
    kstep(ks, 0);
  kstep(14, 1);
  kstep(15, 2);
  __nv_bfloat16** sd = reinterpret_cast<__nv_bfloat16**>(sm + HSD);
  __nv_bfloat16* d0 = nullptr;
  if constexpr (kPush) {
    if (!glu && tid < cnt) {
      const int d = hm.dst[r0 + tid];
      d0 = reinterpret_cast<__nv_bfloat16*>(hm.peer[d >> 24]) + (size_t)(d & 0xffffff) * KD;
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    asm volatile("" : "+f"(acc[i])::"memory");
  const float scl = GSCL * (glu ? p.gs1 : p.gs2)[e];
  __syncthreads();
  __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(sm + ((hc + 1) % 3) * HX);
  const int W = glu ? 64 : 128;
  // Staging row n holds its column L at L ^ (2 m) for gate-up and at L ^ (8 m) otherwise.
  if (glu) {
    const int r = 8 * warp + g, tt = r >> 4, ss = (r >> 2) & 3, jj = r & 3;
    const int col = (16 * ss + 2 * tt + (jj & 1) + 8 * (jj >> 1)) ^ (2 * t);
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t + c;
        const float ga = acc[4 * j + c] * scl, up = acc[4 * j + 2 + c] * scl;
        stg[n * 64 + col] = __float2bfloat16(__fdividef(ga, 1.f + __expf(-ga)) * up);
      }
  } else {
    const int col = (warp * 16 + g) ^ (8 * t), col8 = (warp * 16 + g + 8) ^ (8 * t);
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t + c;
        stg[n * 128 + col] = __float2bfloat16(acc[4 * j + c] * scl);
        stg[n * 128 + col8] = __float2bfloat16(acc[4 * j + 2 + c] * scl);
      }
  }
  if constexpr (kPush) sd[tid] = d0;
  __syncthreads();
  __nv_bfloat16* out = glu ? p.inter : reinterpret_cast<__nv_bfloat16*>(p.y);
  const int cs = glu ? 3 : 4, C = 1 << cs, k = lane & (C - 1);
#pragma unroll 1
  for (int i = 0; i < C; ++i) {
    const int n = ((i * 8 + warp) * 32 + lane) >> cs;
    if (n < cnt) {
      __nv_bfloat16* row = out + (size_t)(r0 + n) * KD;
      if constexpr (kPush) {
        if (!glu) row = sd[n];
      }
      const int m = (n >> 1) & 3;
      uint4 v = *reinterpret_cast<const uint4*>(stg + n * W + (glu ? k : k ^ m) * 8);
      if (glu) {
        if (m & 1) v = make_uint4(v.y, v.x, v.w, v.z);
        if (m & 2) v = make_uint4(v.z, v.w, v.x, v.y);
      }
      *reinterpret_cast<uint4*>(row + rb * W + k * 8) = v;
    }
  }
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

template <bool kPush>
__global__ void __launch_bounds__(256, 1) heavy_kernel(GParams p, const __grid_constant__ HMaps hm) {
  extern __shared__ __align__(1024) uint8_t hsm_raw[];
  uint8_t* sm = hsm_raw + ((1024 - (smem_u32(hsm_raw) & 1023)) & 1023);
  const int tid = threadIdx.x, lane = tid & 31;
  int* claim = reinterpret_cast<int*>(sm + HBAR + 24);
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 3; ++i)
      mbar_init(reinterpret_cast<uint64_t*>(sm + HBAR) + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int c = p.cnt[lane], nt = (p.run[lane] + HTC - 1 - HTAIL) / HTC;
  int incl = nt, cincl = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, incl, d), b = __shfl_up_sync(0xffffffffu, cincl, d);
    if (lane >= d) {
      incl += a;
      cincl += b;
    }
  }
  const int b1 = __shfl_sync(0xffffffffu, incl, 31) * GNRB1;
  const int total = b1 / GNRB1 * (GNRB1 + GNRB2);
  auto decode = [&](int item) {
    HUnit u;
    u.item = item;
    u.glu = item < b1;
    const int w = u.glu ? item : item - b1;
    u.tile = u.glu ? w >> 6 : w >> 5;
    u.rb = u.glu ? w & 63 : w & 31;
    u.e = __popc(__ballot_sync(0xffffffffu, incl <= u.tile));
    const int ts = __shfl_sync(0xffffffffu, incl - nt, u.e), ce = __shfl_sync(0xffffffffu, c, u.e);
    const int cx = __shfl_sync(0xffffffffu, cincl - c, u.e);
    const int j0 = (u.tile - ts) * HTC;
    u.cnt = min(ce - j0, HTC);
    u.r0 = cx + j0;
    return u;
  };
  if (tid == 0) *claim = atomicAdd(p.sync, 1);
  __syncthreads();
  HUnit u = decode(*claim);
  if (u.item >= total) return;
  uint4 q[4];
  const uint8_t* wp = hweights(p, u);
#pragma unroll
  for (int b = 0; b < 4; ++b)
    q[b] = ldg_keep(reinterpret_cast<const uint4*>(wp + b * 512));
  uint2 sc = __ldg(reinterpret_cast<const uint2*>(wp + 2048 - lane * 8));
  int boxed = 0;
  for (int hc = 0;; hc += 32) {
    if (!u.glu) {
      while (ld_acquire(p.sync + 1 + u.tile) < GNRB1)
        __nanosleep(256);
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    if (tid == 0 && !boxed) {
      hbox(sm, u.glu ? &hm.x : &hm.i, u.r0, hc, 0);
      hbox(sm, u.glu ? &hm.x : &hm.i, u.r0, hc, 1);
    }
    HUnit nx;
    htile<kPush>(p, sm, hm, u, hc, q, sc, nx, boxed, total, decode);
    if (u.glu) {
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        atomicAdd(p.sync + 1 + u.tile, 1);
      }
    }
    if (nx.item >= total) return;
    u = nx;
  }
}

PFN_cuTensorMapEncodeTiled_v12000 tma_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult status;
    cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", reinterpret_cast<void**>(&encode), 12000, cudaEnableDefault, &status);
    sglang::host::RuntimeCheck(
        encode && status == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled is unavailable");
  }
  return encode;
}

void act_map(CUtensorMap* tm, const tvm::ffi::TensorView& t, cuuint32_t n, cuuint32_t blocks) {
  cuuint64_t dims[3] = {64, (cuuint64_t)t.size(0), KD / 64};
  cuuint64_t strides[2] = {(cuuint64_t)KD * 2, 128};
  cuuint32_t box[3] = {64, n, blocks};
  cuuint32_t elem[3] = {1, 1, 1};
  const CUresult res = tma_encode()(
      tm,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3,
      t.data_ptr(),
      dims,
      strides,
      box,
      elem,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  sglang::host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)res);
}

ActMaps act_maps(const tvm::ffi::TensorView& xg, const tvm::ffi::TensorView& inter) {
  ActMaps am;
  for (int w = 0; w < 12; ++w) {
    act_map(&am.x[w], xg, w < 8 ? 8 * (w + 1) : 16 * (w - 3), w < 8 ? 4 : 2);
    act_map(&am.i[w], inter, w < 8 ? 8 * (w + 1) : 16 * (w - 3), w < 8 ? 4 : 2);
  }
  return am;
}

ScMaps sc_maps(const tvm::ffi::TensorView& w13, const tvm::ffi::TensorView& w2) {
  ScMaps scm;
  for (int b = 0; b < 2; ++b) {
    const tvm::ffi::TensorView& t = b ? w2 : w13;
    cuuint64_t dims[2] = {GSTEP, (cuuint64_t)(t.numel() / GSTEP)};
    cuuint64_t strides[1] = {GSTEP};
    cuuint32_t box[2] = {256, 8};
    cuuint32_t elem[2] = {1, 1};
    const CUresult res = tma_encode()(
        &scm.w[b],
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2,
        t.data_ptr(),
        dims,
        strides,
        box,
        elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    sglang::host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)res);
  }
  return scm;
}

HMaps heavy_maps(const tvm::ffi::TensorView& xy, const tvm::ffi::TensorView& inter) {
  HMaps hm = {};
  act_map(&hm.x, xy, HTC, 2);
  act_map(&hm.i, inter, HTC, 2);
  return hm;
}

template <typename... K, typename... A>
void launch_pdl(
    void (*kernel)(K...),
    int grid,
    int block,
    int smem,
    cudaStream_t st,
    bool pdl,
    const char* name,
    const A&... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args...);
  sglang::host::RuntimeCheck(e == cudaSuccess, "launch of the ", name, " grid ", grid, ": ", cudaGetErrorString(e));
}

template <bool kPush>
void launch_heavy(const GParams& p, const HMaps& hm, int grid, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(heavy_kernel<kPush>, cudaFuncAttributeMaxDynamicSharedMemorySize, HSMEM + kPush * 2048);
    init = true;
  }
  launch_pdl(heavy_kernel<kPush>, grid, 256, HSMEM + kPush * 2048, st, true, "heavy", p, hm);
}

void launch_grouped(const GParams& p, const ActMaps& am, const GPush& gp, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(grouped_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, GSMEM);
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, grouped_kernel, 256, GSMEM);
    sglang::host::RuntimeCheck(nb == 2, "the grouped grid needs 2 CTAs per SM, got ", nb);
    init = true;
  }
  launch_pdl(grouped_kernel, (GNRB1 + GNRB2) * p.maxt, 256, GSMEM, st, true, "grouped", p, am, gp);
}

template <int CAP>
void launch_lean(const GParams& p, const ActMaps& am, const ScMaps& scm, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(lean_kernel<CAP>, cudaFuncAttributeMaxDynamicSharedMemorySize, LSMEM);
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, lean_kernel<CAP>, 256, LSMEM);
    sglang::host::RuntimeCheck(nb == 3, "the lean grouped grid of cap ", CAP, " needs 3 CTAs per SM, got ", nb);
    init = true;
  }
  launch_pdl(lean_kernel<CAP>, (GNRB1 + GNRB2) * p.maxt, 256, LSMEM, st, true, "lean grouped", p, am, scm);
}

// Skinny GEMM2 writes a route's unrounded FP32 output to row t * 8 + s, the rows the lean path's combine reads.
constexpr int GRB = 16 * CSTEP;  // a 128-row block of the grouped pack
constexpr int NW = 24;
constexpr int NT = NW * 32;
constexpr int XP = KD + 8;                // token row pitch in BF16: +16 B puts neighbouring rows on other banks
constexpr int MAXJ = 72;                  // jobs of a 40-token call at most: 28 + 40
constexpr int NCH = 16;                   // 256-K chunks of a unit
constexpr int KS = 8;                     // warps a group
constexpr int JT = 8, NBUF = 2, CHB = 4;  // routes a job, chunk buffers a warp, 64-K blocks a chunk

struct SkParams {
  const uint8_t* w;
  const float* gs;
  const int* topk;
  const __nv_bfloat16* src;
  __nv_bfloat16* inter;
  float* ybuf;
  int M, lo;
  const __nv_bfloat16* pw;
  float peps;  // pw null: the rows are normed already
};

struct SkShared {
  int wc[NW][32];
  int jexp[MAXJ], jstart[MAXJ], jcnt[MAXJ];
  float jsc[MAXJ];
  int njob;
  unsigned long long mbar;
  short rid[NT];  // route t * 8 + s of each sorted position
};

constexpr int RED_FLOATS = 2 * NW * 128;  // [group][parity][warp in group][lane][4]
constexpr size_t SH_BYTES = (sizeof(SkShared) + 15) / 16 * 16;
constexpr size_t SMEM = SH_BYTES + RED_FLOATS * 4 + (size_t)2 * JT * XP * 2;

__device__ __forceinline__ uint2 ldg_stream2(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}

__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t p) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&p)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t p) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&p)));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void
mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int RP>
__device__ void route(const SkParams& p, SkShared& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float gsl = tid < 32 ? GSCL * __ldg(p.gs + tid) : 0.f;
  int e = -1;
  if (tid < p.M * 8) {
    const int v = __ldg(p.topk + tid) - p.lo;
    e = (v >= 0 && v < 32) ? v : -1;
  }
  if (RP == 0) __syncwarp();
  const unsigned peers = __match_any_sync(0xffffffffu, e);
  const int rank = __popc(peers & ((1u << lane) - 1));
  S.wc[warp][lane] = 0;
  __syncthreads();
  if (e >= 0 && rank == 0) S.wc[warp][e] = __popc(peers);
  __syncthreads();
  if (warp == 0) {
    if (RP == 0) __syncwarp();
    int c[NW], tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      c[w] = S.wc[w][lane];
      tot += c[w];
    }
    int incl = tot;
    const int nj = (tot + JT - 1) / JT;
    int jincl = nj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, incl, d), b = __shfl_up_sync(0xffffffffu, jincl, d);
      if (lane >= d) {
        incl += a;
        jincl += b;
      }
    }
    const int off = incl - tot, j0 = jincl - nj;
    int o = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      S.wc[w][lane] = o;
      o += c[w];
    }
#pragma unroll 1
    for (int q = 0; q < nj; ++q) {
      const int a = q * tot / nj, b = (q + 1) * tot / nj;
      S.jexp[j0 + q] = lane;
      S.jstart[j0 + q] = off + a;
      S.jcnt[j0 + q] = b - a;
      S.jsc[j0 + q] = gsl;
    }
    if (lane == 31) S.njob = jincl;
  }
  __syncthreads();
  if (e >= 0) S.rid[S.wc[warp][e] + rank] = (short)tid;
  __syncthreads();
}

// The pre-expert RMSNorm of the staged rows, in place, in the FP32 order of torch's layer norm kernel.
__device__ __noinline__ void
sk_prenorm(__nv_bfloat16* xs, int T0, int T1, const __nv_bfloat16* pw, float eps, float* red) {
  const int tid = threadIdx.x, t = tid & 127;
#pragma unroll 1
  for (int ps = 0; ps < 2 * JT / 4; ++ps) {
    const int slot = ps * 4 + (tid >> 7);
    const bool on = tid < 512 && (slot < JT ? slot < T0 : slot - JT < T1);
    __nv_bfloat162* row = reinterpret_cast<__nv_bfloat162*>(xs + slot * XP);
    float ss = 0.f;
    if (on) {
#pragma unroll
      for (int k = 0; k < KD / 512; ++k) {
        const float2 a = __bfloat1622float2(row[(k * 128 + t) * 2]), b = __bfloat1622float2(row[(k * 128 + t) * 2 + 1]);
        ss = ss + a.x * a.x;
        ss = ss + a.y * a.y;
        ss = ss + b.x * b.x;
        ss = ss + b.y * b.y;
      }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
      ss += __shfl_down_sync(0xffffffffu, ss, d);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float* r4 = red + (tid >> 7) * 4;
    const float rstd = rsqrtf((r4[0] + r4[2] + (r4[1] + r4[3])) / (float)KD + eps);
    if (on) {
#pragma unroll
      for (int k = 0; k < KD / 512; ++k) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = (k * 128 + t) * 2 + h;
          const float2 x = __bfloat1622float2(row[i]);
          const float2 g = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(pw) + i));
          row[i] = __floats2bfloat162_rn(g.x * (rstd * x.x), g.y * (rstd * x.y));
        }
      }
    }
    __syncthreads();
  }
}

// A CTA takes an equal share [v0, v1) of all jobs' 16-row units.
template <int P>
__global__ void __launch_bounds__(NT, 1) phase_kernel(SkParams p) {
  constexpr int UPJ = P == 0 ? 512 : 256;
  constexpr int NG = NW / KS, CPW = NCH / KS;
  extern __shared__ __align__(16) unsigned char smraw[];
  SkShared& S = *reinterpret_cast<SkShared*>(smraw);
  float* red = reinterpret_cast<float*>(smraw + SH_BYTES);
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(red + RED_FLOATS);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int gi = warp / KS, wk = warp % KS;
  const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&S.mbar);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (P == 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  route<P>(p, S);
  const int U = S.njob * UPJ, G = gridDim.x;
  const int v0 = P == 0 ? (int)(blockIdx.x * (unsigned)U / (unsigned)G) : (int)((long long)blockIdx.x * U / G);
  const int v1 =
      P == 0 ? (int)((blockIdx.x + 1u) * (unsigned)U / (unsigned)G) : (int)((long long)(blockIdx.x + 1) * U / G);
  const int len = v1 - v0;
  const int nu = len > gi ? (len - gi + NG - 1) / NG : 0;
  const int nq = nu * CPW;
  uint4 buf[NBUF][CHB + 1];
  auto load = [&](uint4(&b)[CHB + 1], int q, uint32_t dep) {
    const int v = v0 + gi + NG * (q / CPW), c = wk * CPW + q % CPW;
    const int vv = S.jexp[v / UPJ] * UPJ + v % UPJ;
    const uint8_t* base = p.w + (size_t)(vv >> 3) * GRB + (vv & 7) * GSTEP + (size_t)c * CSTEP;
    asm volatile("" : "+l"(base) : "r"(dep));
#pragma unroll
    for (int k = 0; k < CHB; ++k)
      b[k] = ldg_stream(reinterpret_cast<const uint4*>(base + k * 512) + lane);
    const uint2 s0 = ldg_stream2(reinterpret_cast<const uint2*>(base + 2048) + lane);
    b[CHB].x = s0.x;
    b[CHB].y = s0.y;
  };
  const int jA = v1 > v0 ? v0 / UPJ : 0, jB = v1 > v0 ? (v1 - 1) / UPJ : -1;
  auto stage = [&]() {
    const int T0 = jB >= jA ? S.jcnt[jA] : 0, T1 = jB > jA ? S.jcnt[jB] : 0;
    if (tid == 0)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"((T0 + T1) * KD * 2)
                   : "memory");
    if (tid < T0 + T1) {
      const int jj = tid < T0 ? jA : jB, n = tid < T0 ? tid : tid - T0;
      const int js = S.jstart[jj];
      const int row = P == 0 ? S.rid[js + n] >> 3 : js + n;
      bulk_row(xs + (jj - jA) * JT * XP + n * XP, p.src + (size_t)row * KD, KD * 2, bar);
    }
  };
  if (P == 0) stage();
#pragma unroll
  for (int i = 0; i < NBUF - 1; ++i)
    if (i < nq) load(buf[i], i, 0u);
  if (P == 1) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    stage();
  }
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra W;\n}\n" ::"r"(bar)
               : "memory");
  __syncthreads();
  if (P == 0 && p.pw != nullptr) {
    sk_prenorm(xs, jB >= jA ? S.jcnt[jA] : 0, jB > jA ? S.jcnt[jB] : 0, p.pw, p.peps, red);
  }

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float* gred = red + gi * (2 * KS * 128);
  for (int q0 = 0; q0 < nq; q0 += NBUF) {
#pragma unroll
    for (int i = 0; i < NBUF; ++i) {
      const int q = q0 + i;
      if (q < nq) {
        const int iu = q / CPW;
        const int v = v0 + gi + NG * iu, c = wk * CPW + q % CPW;
        const int j = v / UPJ, u = v % UPJ, T = S.jcnt[j], ncj = (T + 7) >> 3;
        const __nv_bfloat16* xl = xs + (j - jA) * JT * XP + g * XP + c * (64 * CHB) + t * 16;
        const uint4(&b)[CHB + 1] = buf[i];
        const uint32_t* scw = &b[CHB].x;
#pragma unroll
        for (int k = 0; k < CHB; ++k) {
          const uint32_t pr = spair(scw[k >> 1], k & 1);
          const uint4* xp = reinterpret_cast<const uint4*>(xl + k * 64);
          const uint4 xa[2] = {xp[0], xp[1]};
          const uint32_t* qw = &b[k].x;
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            uint32_t r0, r1, r2, r3;
            dqx(qw[s], r0, r1, r2, r3);
            if (k == 0 && s == 0 && q + NBUF - 1 < nq) load(buf[(i + NBUF - 1) % NBUF], q + NBUF - 1, r0);
            r0 = bmul_lo(r0, pr);
            r1 = bmul_hi(r1, pr);
            r2 = bmul_lo(r2, pr);
            r3 = bmul_hi(r3, pr);
            const uint32_t* xw = &xa[s >> 1].x;
            mma(acc, r0, r1, r2, r3, xw[(s & 1) * 2], xw[(s & 1) * 2 + 1]);
          }
        }
        if (q % CPW == CPW - 1) {
          float* rb = gred + (iu & 1) * (KS * 128);
          *reinterpret_cast<float4*>(&rb[(wk * 32 + lane) * 4]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
          acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
          asm volatile("bar.sync %0, %1;\n" ::"r"(1 + gi), "r"(KS * 32) : "memory");
          const int js = S.jstart[j];
          const float sc = S.jsc[j];
          const int gt = wk * 32 + lane;
          if (P == 0) {
            for (int o = gt; o < ncj * 64; o += KS * 32) {
              const int nc = o >> 6, n = (o >> 3) & 7, gg = o & 7, tok = nc * 8 + n;
              if (tok < T) {
                const int L = 4 * gg + (n >> 1), cc = n & 1;
                float ga = 0.f, up = 0.f;
#pragma unroll
                for (int w = 0; w < KS; ++w) {
                  ga += rb[((w + nc) * 32 + L) * 4 + cc];
                  up += rb[((w + nc) * 32 + L) * 4 + 2 + cc];
                }
                ga *= sc;
                up *= sc;
                p.inter[(size_t)(js + tok) * KD + u * 8 + gg] = silu_mul(ga, up);
              }
            }
          } else {
            for (int o = gt; o < ncj * 128; o += KS * 32) {
              const int nc = o >> 7, n = (o >> 4) & 7, r = o & 15, tok = nc * 8 + n;
              const int L = 4 * (r & 7) + (n >> 1), cc = (r >> 3) * 2 + (n & 1);
              float y = 0.f;
#pragma unroll
              for (int w = 0; w < KS; ++w)
                y += rb[((w + nc) * 32 + L) * 4 + cc];
              if (tok < T) p.ybuf[(size_t)S.rid[js + tok] * KD + u * 16 + r] = y * sc;
            }
          }
        }
      }
    }
  }
}

// One block an SM, the largest power of two within an sm_90 part's 132 SMs.
constexpr int SK_GRID = 128;

template <int P>
void sk_phase(cudaStream_t st, bool pdl, const SkParams& p) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(phase_kernel<P>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
    init = true;
  }
  launch_pdl(phase_kernel<P>, SK_GRID, NT, SMEM, st, pdl, "skinny", p);
}

}  // namespace

void moe_w4a16_grouped(
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView gs13,
    tvm::ffi::TensorView gs2,
    tvm::ffi::TensorView cnt,
    tvm::ffi::TensorView run,
    tvm::ffi::TensorView lists,
    tvm::ffi::TensorView xg,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView sync,
    tvm::ffi::TensorView itab,
    int64_t P,
    int64_t maxt,
    bool lean,
    tvm::ffi::TensorView dst,
    tvm::ffi::TensorView peers) {
  sglang::host::RuntimeCheck(
      w13.size(1) == GNRB1 * 8 && w2.size(1) == GNRB2 * 8, "the grouped path needs I = H = 4096");
  GParams p;
  GPush gp = {};
  if (dst.numel() != 0) {
    sglang::host::RuntimeCheck(!lean && peers.numel() == 8, "the grouped push takes 8 peer addresses");
    gp.dst = (const int*)dst.data_ptr();
    for (int r = 0; r < 8; ++r)
      gp.peer[r] = reinterpret_cast<uint8_t*>(static_cast<const int64_t*>(peers.data_ptr())[r]);
  }
  p.w1 = (const uint8_t*)w13.data_ptr();
  p.w2 = (const uint8_t*)w2.data_ptr();
  p.gs1 = (const float*)gs13.data_ptr();
  p.gs2 = (const float*)gs2.data_ptr();
  p.cnt = (const int*)cnt.data_ptr();
  p.run = (const int*)run.data_ptr();
  p.lists = (const int*)lists.data_ptr();
  p.xg = (const __nv_bfloat16*)xg.data_ptr();
  p.inter = (__nv_bfloat16*)inter.data_ptr();
  p.y = (float*)y.data_ptr();
  p.sync = (int*)sync.data_ptr();
  p.itab = (const int4*)itab.data_ptr();
  p.P = (int)P;
  p.maxt = (int)maxt;
  p.k16 = 16u;
  const cudaStream_t st = sglang::host::LaunchKernel::resolve_device(xg.device());
  if (lean)
    launch_lean<LCAP>(p, act_maps(xg, inter), sc_maps(w13, w2), st);
  else
    launch_grouped(p, act_maps(xg, inter), gp, st);
}

void moe_w4a16_heavy(
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView gs13,
    tvm::ffi::TensorView gs2,
    tvm::ffi::TensorView cnt,
    tvm::ffi::TensorView run,
    tvm::ffi::TensorView xy,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView sync,
    int64_t grid,
    tvm::ffi::TensorView dst,
    tvm::ffi::TensorView peers) {
  GParams p = {};
  p.w1 = (const uint8_t*)w13.data_ptr();
  p.w2 = (const uint8_t*)w2.data_ptr();
  p.gs1 = (const float*)gs13.data_ptr();
  p.gs2 = (const float*)gs2.data_ptr();
  p.cnt = (const int*)cnt.data_ptr();
  p.run = (const int*)run.data_ptr();
  p.xg = (const __nv_bfloat16*)xy.data_ptr();
  p.inter = (__nv_bfloat16*)inter.data_ptr();
  p.y = (float*)xy.data_ptr();
  p.sync = (int*)sync.data_ptr();
  HMaps hm = heavy_maps(xy, inter);
  const auto st = sglang::host::LaunchKernel::resolve_device(xy.device());
  if (dst.numel() == 0) {
    launch_heavy<false>(p, hm, (int)grid, st);
    return;
  }
  sglang::host::RuntimeCheck(peers.numel() == 8, "the owner push takes 8 peer addresses, got ", peers.numel());
  hm.dst = (const int*)dst.data_ptr();
  for (int r = 0; r < 8; ++r)
    hm.peer[r] = reinterpret_cast<uint8_t*>(static_cast<const int64_t*>(peers.data_ptr())[r]);
  launch_heavy<true>(p, hm, (int)grid, st);
}

void moe_w4a16_skinny(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView gs13,
    tvm::ffi::TensorView gs2,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView ybuf,
    int64_t lo,
    tvm::ffi::TensorView pw,
    double pre_eps,
    bool norm) {
  const int m = (int)x.size(0);
  sglang::host::RuntimeCheck(m >= 1 && m <= 40, "the skinny path serves 1 to 40 tokens, got ", m);
  const cudaStream_t st = sglang::host::LaunchKernel::resolve_device(x.device());
  SkParams p;
  p.topk = (const int*)topk.data_ptr();
  p.inter = (__nv_bfloat16*)inter.data_ptr();
  p.ybuf = (float*)ybuf.data_ptr();
  p.M = m;
  p.lo = (int)lo;
  p.pw = norm ? (const __nv_bfloat16*)pw.data_ptr() : nullptr;
  p.peps = (float)pre_eps;
  p.w = (const uint8_t*)w13.data_ptr();
  p.gs = (const float*)gs13.data_ptr();
  p.src = (const __nv_bfloat16*)x.data_ptr();
  sk_phase<0>(st, false, p);
  p.w = (const uint8_t*)w2.data_ptr();
  p.gs = (const float*)gs2.data_ptr();
  p.src = (const __nv_bfloat16*)inter.data_ptr();
  sk_phase<1>(st, true, p);
}
