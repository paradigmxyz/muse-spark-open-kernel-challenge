// Based on muse_prefill_layer.py (v116s) by team vjeux, https://github.com/vjeux/okc-2026 (Apache License 2.0),
// modified by team LDD19 (Open Kernel Challenge 2026). Used by
// python/sglang/kernels/ops/moe/muse_spark_hopper_moe.py and python/sglang/srt/layers/muse_spark/muse_spark_hopper_prefill.py.
#pragma once

#include <sgl_kernel/tensor.h>

#define DEVI __device__ __forceinline__

DEVI void pdl_enter() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

namespace muse_hopper_kernels {
constexpr int KS = 64;
constexpr int WBLK = 4608;

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void stmatrix_x1_trans(uint32_t addr, uint32_t r) {
  asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};" ::"r"(addr), "r"(r) : "memory");
}
DEVI void stmatrix_x4_trans(uint32_t addr, const uint32_t (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
      "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}

DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEVI float4 g1p4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
constexpr int MOE_L2PF = 1;
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

DEVI float silu_stock(float x) { return x / (1.0f + expf(-x)); }
DEVI __nv_bfloat162 marlin_out2(float a, float b, __nv_bfloat162 cs2) { return __hmul2(__floats2bfloat162_rn(a, b), cs2); }

DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
#define MOE_ACC8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), \
                    "+f"(d[i + 6]), "+f"(d[i + 7])
#define MOE_ACC_4 "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
#define MOE_ACC_16 MOE_ACC8(0), MOE_ACC8(8)
#define MOE_ACC_32 MOE_ACC_16, MOE_ACC8(16), MOE_ACC8(24)
#define MOE_ACC_48 MOE_ACC_32, MOE_ACC8(32), MOE_ACC8(40)
#define MOE_ACC_64 MOE_ACC_48, MOE_ACC8(48), MOE_ACC8(56)
#define MOE_ACC_80 MOE_ACC_64, MOE_ACC8(64), MOE_ACC8(72)
#define MOE_ACC_96 MOE_ACC_80, MOE_ACC8(80), MOE_ACC8(88)
#define MOE_ACC_112 MOE_ACC_96, MOE_ACC8(96), MOE_ACC8(104)
#define MOE_ACC_128 MOE_ACC_112, MOE_ACC8(112), MOE_ACC8(120)
#define MOE_REGS_16 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
#define MOE_REGS_32 MOE_REGS_16 ", %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define MOE_REGS_48 MOE_REGS_32 ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define MOE_REGS_64 MOE_REGS_48 ", %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define MOE_REGS_80 MOE_REGS_64 ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define MOE_REGS_96 MOE_REGS_80 ", %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define MOE_REGS_112 MOE_REGS_96 ", %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111"
#define MOE_REGS_128 MOE_REGS_112 ", %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
#define MOE_DEFINE_WGMMA_RS(N, ACC, REGS, AB, SCALE) \
  template <> \
  DEVI void wgmma_rs<N>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) { \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " SCALE ", 0;\n" \
                 "wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" REGS "}, " AB ", p, 1, 1, 0;\n}\n" \
                 : ACC \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d)); \
  }
MOE_DEFINE_WGMMA_RS(8, MOE_ACC_4, "%0, %1, %2, %3", "{%4, %5, %6, %7}, %8", "%9")
MOE_DEFINE_WGMMA_RS(32, MOE_ACC_16, MOE_REGS_16, "{%16, %17, %18, %19}, %20", "%21")
MOE_DEFINE_WGMMA_RS(64, MOE_ACC_32, MOE_REGS_32, "{%32, %33, %34, %35}, %36", "%37")
MOE_DEFINE_WGMMA_RS(96, MOE_ACC_48, MOE_REGS_48, "{%48, %49, %50, %51}, %52", "%53")
MOE_DEFINE_WGMMA_RS(128, MOE_ACC_64, MOE_REGS_64, "{%64, %65, %66, %67}, %68", "%69")
MOE_DEFINE_WGMMA_RS(160, MOE_ACC_80, MOE_REGS_80, "{%80, %81, %82, %83}, %84", "%85")
MOE_DEFINE_WGMMA_RS(192, MOE_ACC_96, MOE_REGS_96, "{%96, %97, %98, %99}, %100", "%101")
MOE_DEFINE_WGMMA_RS(256, MOE_ACC_128, MOE_REGS_128, "{%128, %129, %130, %131}, %132", "%133")
constexpr int MOE_FINE_MASK = 6;
DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
DEVI __nv_bfloat162 u32_bf162(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
DEVI uint32_t silu_mul2(uint32_t gate, uint32_t up) {
  const float2 gt = __bfloat1622float2(u32_bf162(gate)), u = __bfloat1622float2(u32_bf162(up));
  return bf162_u32(__floats2bfloat162_rn(silu_stock(gt.x) * u.x, silu_stock(gt.y) * u.y));
}

#ifndef MOE_FAST_SCALE
#define MOE_FAST_SCALE 1
#endif
DEVI uint32_t scale_pair(uint32_t s2) {
#if MOE_FAST_SCALE
  return __byte_perm(s2, 0u, 0x4140) * 16u + 0x77807780u;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t h2;
  asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));
  return ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
#endif
}

DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
#if MOE_FAST_SCALE
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
#else
  return scale_pair((w >> (16 * hi)) & 0xFFFF);
#endif
}

// dq3 decode layout adapted from ZhimaoL/sglang okc_patch pg (Apache-2.0). Bit positions in q (m0, m1, m2, sign):
//   a0: code A (6, 7, 8, 15),   code B (22, 23, 24, 31)   q & M
//   a1: code A (25, 26, 27, 2), code B (9, 10, 11, 18)    rotl(q, 13) & M
//   a2: code A (28, 29, 30, 5), code B (12, 13, 14, 21)   rotl(q, 10) & M
//   a3: code A (4, 0, 1, 3),    code B (20, 16, 17, 19)   ((q & 0x001B001B) * 0x1084) & M   (copies << 2, 7, 12)
// 5 LOP3 + 2 SHF + 1 IMAD per 8 weights at every tile width.
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4]) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r1 = __funnelshift_l(q, q, 13) & M;
  const uint32_t r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}
DEVI void convert_j(const uint4& wq, const uint2& sc, int j, uint32_t m16, uint32_t (&a)[4]) {
  const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
  const uint32_t sw = j < 2 ? sc.x : sc.y;
  convert8(q, scale_pair_sel(sw, j & 1, m16), a);
}
DEVI uint32_t opaque_zero() {
  uint32_t z;
  asm volatile("mov.u32 %0, 0;" : "=r"(z));
  return z;
}

struct Args {
  const uint8_t* wrep;
  const uint8_t* xt;
  const int4* tiles;
  const int* ntiles;
  const float* gscale;
  uint8_t* out;
  int NT;
  int* counter;
  uint32_t mul64;
  uint32_t mul16;
};

constexpr int SLOT = 37888;
constexpr int NSLOT = 4;

constexpr int MOE_KPS32 = 4, MOE_KPS64 = 2, MOE_KPS96 = 2, MOE_KPS128 = 1;
constexpr int MOE_GROUP4_MAX = 128;
DEVI constexpr int kps_for(int n) {
  return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : (n <= 96 ? MOE_KPS96 : MOE_KPS128)));
}

DEVI uint32_t stg_full_bar(uint32_t bars) { return bars + 16 * NSLOT + 32; }
DEVI uint32_t stg_empty_bar(uint32_t bars) { return bars + 16 * NSLOT + 40; }
DEVI void post_job(volatile long long* job, void* dst, int* done, int kind, int amount) {
  job[0] = (long long)dst;
  job[1] = (long long)done;
  reinterpret_cast<volatile int*>(job)[4] = kind;
  reinterpret_cast<volatile int*>(job)[5] = amount;
}

#define MOE_FUSED_THREADS 384
template <int N, int CB = 128>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
    int e, int row0, int ntile, bool GATED, int* done, volatile long long* jobq, int& njob) {
  constexpr int MOE_IMAD_MAXN = 64;
  const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
  const uint32_t m16 = N <= MOE_IMAD_MAXN ? p.mul16 : 16u + zz_;
  constexpr int KPS = kps_for(N);
  constexpr int XB = N * 128;
  const int ctid = threadIdx.x - CB;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  constexpr bool GROUP4 = N <= MOE_GROUP4_MAX && N != 96;
  constexpr int MOE_NACC4_MAXN = 32;
  constexpr int NACC = GROUP4 ? (N <= MOE_NACC4_MAXN ? 4 : 2) : 1;
  float acc[128];
  float acc2[128];
  float acc3[128], acc4[128];
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;
  uint32_t afrag[GROUP4 ? 8 : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
  auto stage = [&]<int PAR>(int it) {
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
        nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);
      }
      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      if constexpr (GROUP4) {
        for (int j = 0; j < 4; ++j)
          convert_j(wq, sc, j, m16, afrag[((kk + PAR) & 1) * 4 + j]);
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_rs<N>(NACC > 2 ? (((kk + PAR) & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                  : ((NACC > 1 && ((kk + PAR) & 1)) ? acc2 : acc),
              afrag[((kk + PAR) & 1) * 4 + j], desc + 2 * j, 1);
        wg_commit();
        wg_wait<1>();
        if (kk == 0 && prev >= 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
      } else {
        for (int j = 0; j < 4; ++j) {
          convert_j(wq, sc, j, m16, afrag[j & 1]);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
        }
      }
    }
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  };
  if constexpr (KPS % 2 == 0) {
    for (int it = 0; it < KS / KPS; ++it) stage.template operator()<0>(it);
  } else {
    for (int it = 0; it < KS / KPS; it += 2) {
      stage.template operator()<0>(it);
      stage.template operator()<1>(it + 1);
    }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * NSLOT + 8 * prev);
  if constexpr (NACC > 3) {
    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 1) {
    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
  }
  const float cs = p.gscale[e] * 128.f;
  const __nv_bfloat162 cs2 = __float2bfloat162_rn(cs);
  mbar_wait(stg_empty_bar(bars), (njob & 1) ^ 1);
  if (GATED) {
    const int q = wg * 4 + w;
    uint8_t* const upl = stg + N * 128;
    if constexpr (N == 8) {
      const uint32_t rg = bf162_u32(marlin_out2(acc[0], acc[1], cs2));
      const uint32_t ru = bf162_u32(marlin_out2(acc[2], acc[3], cs2));
      const int rr = lane & 7;
      const int off = rr * 128 + ((q ^ rr) << 4);
      stmatrix_x1_trans(smem_u32(stg + off), rg);
      stmatrix_x1_trans(smem_u32(upl + off), ru);
    }
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t rg[4], ru[4];
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        rg[u] = bf162_u32(marlin_out2(acc[4 * jj], acc[4 * jj + 1], cs2));
        ru[u] = bf162_u32(marlin_out2(acc[4 * jj + 2], acc[4 * jj + 3], cs2));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const int off = tokr * 128 + ((q ^ rr) << 4);
      stmatrix_x4_trans(smem_u32(stg + off), rg);
      stmatrix_x4_trans(smem_u32(upl + off), ru);
    }
    if (ctid == 0) post_job(jobq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
  } else {
    const int c0 = (wg * 4 + w) * 16 + g;
    auto gemm2_part = [&]<int part, int NJ>() {
      if constexpr (NJ >= 2) {
#pragma unroll
        for (int j2 = 0; j2 < NJ / 2; ++j2) {
          uint32_t r[4];
          for (int u = 0; u < 2; ++u) {
            const int ai = 4 * (2 * j2 + u + part * 16);
            r[2 * u] = bf162_u32(marlin_out2(acc[ai], acc[ai + 1], cs2));
            r[2 * u + 1] = bf162_u32(marlin_out2(acc[ai + 2], acc[ai + 3], cs2));
          }
          const int m = lane >> 3, rr = lane & 7;
          const int tl = part * 128 + 8 * (2 * j2 + (m >> 1)) + rr;
          const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
          stmatrix_x4_trans(addr, r);
        }
      } else {
        for (int jj = 0; jj < NJ; ++jj) {
          for (int b = 0; b < 2; ++b) {
            const int tl = part * 128 + 8 * jj + 2 * t + b;
            const int ai = 4 * (jj + part * 16) + b;
            __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
            const __nv_bfloat162 o = marlin_out2(acc[ai], acc[ai + 2], cs2);
            r[c0] = __low2bfloat16(o);
            r[c0 + 8] = __high2bfloat16(o);
          }
        }
      }
    };
    gemm2_part.template operator()<0, (N > 128 ? 16 : N / 8)>();
    if constexpr (N > 128) gemm2_part.template operator()<1, (N - 128) / 8>();
    if (ctid == 0) post_job(jobq, p.out + ((size_t)row0 * 4096 + ntile * 128) * 2, nullptr, 1, N);
  }
  mbar_arrive(stg_full_bar(bars));
  ++njob;
}

#define MOE_CB 128
#define REL_LANES 32
DEVI void slot_proxy_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
struct FusedArgs {
  Args g1, g2;
  int* done;
  int flags;
  const long long* rdst;
};

template <int FINE, bool RB = false>
__global__ void __launch_bounds__(MOE_FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {
  pdl_enter();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * NSLOT;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t* ring = base + 1024;
  uint8_t* stg = ring + NSLOT * SLOT;
  volatile long long* jobq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    mbar_init(stg_full_bar(bars), 256);
    mbar_init(stg_empty_bar(bars), 96);
    for (int s = 0; s < NSLOT; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      int k = 0;
      uint32_t iph = 0;
      while (true) {
        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
        const int item = atomicAdd(fa.g1.counter, 1);
        iring[k] = item;
        mbar_arrive(ibar + 8 * k);
        if (item >= nitems) break;
        const bool second = item >= n1;
        const Args& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
        const int4 ti = p.tiles[tile];
        const int e = ti.x, row0 = ti.y, n = ti.z;
        if (second) {
          const int need = fa.g1.NT;
          int v;
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
            if (v >= need) break;
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_for(n);
        const uint32_t xb = n * 128;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
        for (int it = 0; it < KS / kps; ++it) {
          if (it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
          slot_proxy_fence();
          const uint32_t full = bars + 8 * slot;
          const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;
          mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? kps * WBLK : 0) + (!lx && !lw ? 16 : 0));
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          if (lx) bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          if (lw) bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
          if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);
          if (++slot == NSLOT) { slot = 0; ph ^= 1; }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= 32) {
      constexpr int NCP = 96;
      const int ptid = threadIdx.x - 32;
      for (int seen = 0;; ++seen) {
        mbar_wait(stg_full_bar(bars), seen & 1);
        uint8_t* dst = reinterpret_cast<uint8_t*>(jobq[0]);
        int* d = reinterpret_cast<int*>(jobq[1]);
        const int kind = reinterpret_cast<volatile int*>(jobq)[4], amount = reinterpret_cast<volatile int*>(jobq)[5];
        if (kind == 2) break;
        if (kind == 0) {
          const uint4* gp = reinterpret_cast<const uint4*>(stg);
          const uint4* up = reinterpret_cast<const uint4*>(stg + amount);
          uint4* out = reinterpret_cast<uint4*>(dst);
          for (int i = ptid; i < amount / 16; i += NCP) {
            const uint4 gq = gp[i], uq = up[i];
            out[i] = make_uint4(silu_mul2(gq.x, uq.x), silu_mul2(gq.y, uq.y), silu_mul2(gq.z, uq.z), silu_mul2(gq.w, uq.w));
          }
        } else if constexpr (RB) {
          const size_t off = dst - fa.g2.out;
          const long long* rd = fa.rdst + (off >> 13);
          for (int i = ptid; i < amount * 16; i += NCP) {
            const int tl = i >> 4, c = i & 15;
            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(rd[tl]) + (off & 8191) + c * 16) =
                *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
          }
        } else {
          for (int i = ptid; i < amount * 16; i += NCP) {
            const int tl = i >> 4, c = i & 15;
            *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
          }
        }
        mbar_arrive(stg_empty_bar(bars));
        if (d) {
          named_bar_sync(2, NCP);
          if (ptid == 0) {
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            atomicAdd(d, 1);
          }
        }
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0;
    int njob = 0;
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      mbar_arrive(ibar + 16 + 8 * k);
      if (item >= nitems) {
        mbar_wait(stg_empty_bar(bars), (njob & 1) ^ 1);
        if (threadIdx.x == MOE_CB) post_job(jobq, nullptr, nullptr, 2, 0);
        mbar_arrive(stg_full_bar(bars));
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      const bool first = item < n1;
      const Args& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      int* dn = first ? fa.done + tile : nullptr;
#define MOE_RUN_ITEM(N) consumer_item<N, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, jobq, njob)
      if constexpr (FINE == 2) {
        switch (ti.z) {
          case 8: MOE_RUN_ITEM(8); break;
          case 32: MOE_RUN_ITEM(32); break;
          case 96: MOE_RUN_ITEM(96); break;
          case 128: MOE_RUN_ITEM(128); break;
          case 192: MOE_RUN_ITEM(192); break;
          default: MOE_RUN_ITEM(256); break;
        }
      } else {
        switch (ti.z) {
          case 32: MOE_RUN_ITEM(32); break;
          case 64: MOE_RUN_ITEM(64); break;
          case 128: MOE_RUN_ITEM(128); break;
          case 160: if constexpr (FINE != 0) MOE_RUN_ITEM(160); break;
          case 192: if constexpr (FINE != 0) MOE_RUN_ITEM(192); break;
          default: MOE_RUN_ITEM(256); break;
        }
      }
    }
  }
}

DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (fine == 2 && r <= 8) return 8;
  if (r <= 32) return 32;
  if (fine != 2 && r <= 64) return 64;
  if (!fine) return r <= 128 ? 128 : 256;
  const int fm = fine == 2 ? 5 : MOE_FINE_MASK;
  if ((fm & 1) && r <= 96) return 96;
  if (r <= 128) return 128;
  if ((fm & 2) && r <= 160) return 160;
  if ((fm & 4) && r <= 192) return 192;
  if ((fm & 8) && r <= 224) return 224;
  return 256;
}
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
  if (!fine && r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128, 0);
  } else {
    na = rem_tile(r, fine);
    nb = 0;
  }
}
DEVI void expert_tiles(int c, int fine, int& full, int& r, int& nr, int& nb) {
  full = c >> 8;
  r = c & 255;
  rem_tiles(r, fine, nr, nb);
  if (fine && full >= 1 && r >= 33 && r <= (fine == 2 ? 64 : 96)) {
    full -= 1;
    r += 256;
    nr = 192;
    nb = r <= 320 ? 128 : 160;
  }
}
template <int NW, bool EXACT>
DEVI float block_total(float ss, float* red, int tid) {
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  if constexpr (EXACT) {
    const auto quad = [red](int i) {
      return __fadd_rn(__fadd_rn(red[i], red[i + 8]), __fadd_rn(red[i + 4], red[i + 12]));
    };
    return __fadd_rn(__fadd_rn(quad(0), quad(2)), __fadd_rn(quad(1), quad(3)));
  } else {
    float tot = 0.f;
    for (int i = 0; i < NW; ++i) tot += red[i];
    return tot;
  }
}
DEVI int warp_incl_sum(int v, int lane) {
  for (int o = 1; o < 32; o <<= 1) {
    const int a2 = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += a2;
  }
  return v;
}
DEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
    int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {
  const int fine = order >> 8;
  order &= 255;
  int full, r, nr, nb;
  expert_tiles(counts[e], fine, full, r, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
  int cnt[10];
  cnt[0] = rows;
  for (int k = 0; k < 8; ++k) cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k || (k == 7 && (nr == 16 || nr == 8))) + (nb == 256 - 32 * k);
  cnt[9] = nt;
  const bool grp = (order == 3) && nt >= 2;
  int m1x = grp ? nt : 0;
  m1x = warp_incl_sum(m1x, e);
  const int M1 = __shfl_sync(0xffffffffu, m1x, 31);
  const int m0 = m1x - (grp ? nt : 0);
  if (grp) {
    for (int k = 0; k < 8; ++k) cnt[1 + k] = 0;
  }
  int incl[10];
  for (int k = 0; k < 10; ++k)
    incl[k] = warp_incl_sum(cnt[k], e);
  int tot[10];
  for (int k = 0; k < 10; ++k) tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
  const int r0 = incl[0] - rows;
  offsets[e] = r0;
  rows_per_expert[e] = rows;
  if (e == 31) *ntiles = tot[9];
  if (grp) {
    int q = m0;
    for (int i = 0; i < full; ++i) tiles[q++] = make_int4(e, r0 + 256 * i, 256, 256);
    if (nr) tiles[q++] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
    if (nb) tiles[q++] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
    return;
  }
  if (order == 0) {
    const int t0 = incl[9] - nt;
    for (int i = 0; i < full; ++i) tiles[t0 + i] = make_int4(e, r0 + 256 * i, 256, 256);
    if (nr) tiles[t0 + full] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
    if (nb) tiles[t0 + full + 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
    return;
  }
  int cbase[8];
  {
    int acc = 0;
    for (int k = 0; k < 8; ++k) { cbase[k] = (k == 6) ? 0 : acc; acc = (k == 5) ? 0 : acc + tot[1 + k]; }
  }
  const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6], S = tot[7] + tot[8];
  auto pos_big = [&](int k) -> int {
    if (order == 1 || B == 0) return M1 + k;
    return M1 + k + min(S, (4 * k * S) / (5 * B));
  };
  auto pos_small = [&](int j) -> int {
    if (order == 1) return M1 + B + j;
    if (B == 0) return M1 + j;
    const int lim = (4 * S) / 5;
    const int bb = j < lim ? (5 * B * (j + 1) + 4 * S - 1) / (4 * S) : B;
    return M1 + j + bb;
  };
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i) tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k) tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32 || nr == 16 || nr == 8) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, nr, r);
  if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 128) tiles[pos_big(cbase[4] + incl[5] - 1)] = make_int4(e, r0 + 256 * full + nr, 128, r - nr);
  if (nb == 160) tiles[pos_big(cbase[3] + incl[4] - 1)] = make_int4(e, r0 + 256 * full + nr, 160, r - nr);
  if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}

#define MOE_GATHER_MINB 1
#define MOE_GATHER_MINB6_MIN_TOKENS 1024
#define MOE_GATHER_MINB8_MIN_TOKENS 8192
#define MOE_PADFILL_PARTS 8
template <int MINB>
__global__ void __launch_bounds__(256, MINB) moe_gather_kernel(const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid,
    const int* __restrict__ pos, const int* __restrict__ counts, uint8_t* __restrict__ xt,
    int* __restrict__ rrow, int T, int* __restrict__ offsets_out,
    int4* __restrict__ tiles, int* __restrict__ ntiles, int* __restrict__ rows_out, int order,
    long long* __restrict__ rdst = nullptr, const long long* __restrict__ ib = nullptr, const int* __restrict__ tmap = nullptr,
    int m = 1) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int fine = order >> 8;
  __shared__ float red[8];
  __shared__ int off_s[32];
  if (tid < 32) {
    int full, r, nr, nb;
    expert_tiles(counts[tid], fine, full, r, nr, nb);
    const int rows = full * 256 + nr + nb;
    off_s[tid] = warp_incl_sum(rows, tid) - rows;
    if (blockIdx.x == 0) plan_warp(counts, offsets_out, tiles, ntiles, rows_out, order, tid);
  }
  const int* offsets = off_s;
  if (tok >= T) {
    __syncthreads();
    const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
    int full, r, nr, nb;
    expert_tiles(counts[e], fine, full, r, nr, nb);
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += MOE_PADFILL_PARTS) {
        if (rdst && tid == 0) rdst[r0 + lr] = ib[8];
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  bool any = false;
  for (int k = 0; k < 8; ++k) any |= lid[tok * 8 + k] >= 0;
  if (!any) {
    if (tid < 8) rrow[tok * 8 + tid] = -1;
    return;
  }
  const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 16);
  uint4 v0 = src[0], v1 = src[1];
  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  __syncwarp();
  if (tid < 8) {
    const int k = tid;
    const int l = lid[tok * 8 + k];
    if (l < 0) {
      rrow[tok * 8 + k] = -1;
      mn[k] = 0;
    } else {
      const int ps = pos[tok * 8 + k];
      int full, r, nr, nb;
      expert_tiles(counts[l], fine, full, r, nr, nb);
      const int tl = ps >> 8;
      int row0 = offsets[l] + 256 * min(tl, full), lr = ps - 256 * min(tl, full), n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      rrow[tok * 8 + k] = row0 + lr;
      if (rdst) {
        const int g = tmap ? tmap[tok] : tok, o = g / m;
        rdst[row0 + lr] = ib[o] + ((long long)(g - o * m) * 8 + k) * 8192;
      }
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
  }
  float f[16];
  const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
  for (int i = 0; i < 4; ++i) {
    float2 a = __bfloat1622float2(h0[i]), b = __bfloat1622float2(h1[i]);
    f[2 * i] = a.x; f[2 * i + 1] = a.y; f[8 + 2 * i] = b.x; f[8 + 2 * i + 1] = b.y;
  }
  float ss = 0.f;
  for (int i = 0; i < 16; ++i) ss += f[i] * f[i];
  const float tot = block_total<8, false>(ss, red, tid);
  const float rr = rsqrtf(tot / 4096.f + 1e-5f);
  uint32_t outw[8];
  for (int i = 0; i < 4; ++i) {
    const float4 gg = g1p4(gw + tid * 16 + 4 * i);
    __nv_bfloat162 a = __floats2bfloat162_rn(f[4 * i] * rr * gg.x, f[4 * i + 1] * rr * gg.y);
    __nv_bfloat162 b = __floats2bfloat162_rn(f[4 * i + 2] * rr * gg.z, f[4 * i + 3] * rr * gg.w);
    outw[2 * i] = bf162_u32(a);
    outw[2 * i + 1] = bf162_u32(b);
  }
  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

DEVI float route_ex2(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEVI float route_div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
DEVI void route_publish(int* s_cnt, int* s_base, int* cnt) {
  __syncthreads();
  if (threadIdx.x < 32) {
    const int c = s_cnt[threadIdx.x];
    s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
  }
  __syncthreads();
}
#define ROUTE_WARPS 16
template <int J>
__global__ void __launch_bounds__(ROUTE_WARPS * 32) moe_route_kernel(const float* __restrict__ logits,
    const float* __restrict__ bias, const int* __restrict__ lstart, int* __restrict__ ids, float* __restrict__ wout,
    int* __restrict__ lid, int* __restrict__ pos, int* __restrict__ cnt, int T, const int* __restrict__ ntok) {
  pdl_enter();
  __shared__ int s_cnt[32], s_base[32];
  const int t = blockIdx.x * ROUTE_WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
  __syncthreads();
  int e_mine = 0, loc = 0, lpos = 0;
  bool local = false;
  float w_mine = 0.f;
  if (t < *ntok) {
    const float* lg = logits + (size_t)t * (64 * J);
    float sv[J], bv[J];
    for (int j = 0; j < J; ++j) {
      const int e = lane + 32 * j;
      const float x = (lg[e] + lg[32 * J + e]) * 0.1767766952966369f;
      sv[j] = route_div_full(1.0f, route_ex2((0.0f - x) * 1.4426950408889634f) + 1.0f);
      bv[j] = sv[j] + bias[e];
    }
    int sel_e[8];
    float sel_s[8];
    for (int k = 0; k < 8; ++k) {
      float bvv = bv[0];
      int be = lane;
      for (int j = 1; j < J; ++j) {
        if (bv[j] > bvv) { bvv = bv[j]; be = lane + 32 * j; }
      }
      {
        const uint32_t u = __float_as_uint(bvv);
        const uint32_t key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        const uint32_t mk = __reduce_max_sync(0xffffffffu, key);
        be = (int)__reduce_min_sync(0xffffffffu, key == mk ? (uint32_t)be : 0xffffffffu);
      }
      float mys = 0.f;
#pragma unroll
      for (int j = 0; j < J; ++j) {
        if (j == (be >> 5)) mys = sv[j];
      }
      sel_s[k] = __shfl_sync(0xffffffffu, mys, be & 31);
      sel_e[k] = be;
      for (int j = 0; j < J; ++j) {
        if (lane + 32 * j == be) bv[j] = -INFINITY;
      }
    }
    float sum = 0.f;
    for (int k = 0; k < 8; ++k) sum += sel_s[k];
    e_mine = sel_e[0];
    float sk = sel_s[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) {
      if (lane == k) { e_mine = sel_e[k]; sk = sel_s[k]; }
    }
    w_mine = sk * route_div_full(1.0f, sum + 1e-15f);
    loc = (e_mine - *lstart + 32 * J) % (32 * J);
    local = lane < 8 && loc < 32;
    if (local) lpos = atomicAdd(&s_cnt[loc], 1);
  }
  route_publish(s_cnt, s_base, cnt);
  if (t < T && lane < 8) {
    ids[t * 8 + lane] = e_mine;
    wout[t * 8 + lane] = w_mine;
    lid[t * 8 + lane] = local ? loc : -1;
    pos[t * 8 + lane] = local ? s_base[loc] + lpos : 0;
  }
}

__global__ void __launch_bounds__(ROUTE_WARPS * 32) moe_ids_route_kernel(const int* __restrict__ ids,
    const int* __restrict__ lstart, int* __restrict__ lid,
    int* __restrict__ pos, int* __restrict__ cnt, int T, const int* __restrict__ ntok, int E) {
  pdl_enter();
  __shared__ int s_cnt[32], s_base[32];
  const int t = blockIdx.x * ROUTE_WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
  __syncthreads();
  int loc = 0, lpos = 0;
  bool local = false;
  if (t < *ntok && t < T && lane < 8) {
    const int e = ids[t * 8 + lane];
    loc = (e - *lstart + E) % E;
    local = e >= 0 && loc < 32;
    if (local) lpos = atomicAdd(&s_cnt[loc], 1);
  }
  route_publish(s_cnt, s_base, cnt);
  if (t < T && lane < 8) {
    lid[t * 8 + lane] = local ? loc : -1;
    pos[t * 8 + lane] = local ? s_base[loc] + lpos : 0;
  }
}

DEVI uint32_t qk_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float qk_bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEVI uint2 qk_pack8(const float (&x)[8]) {
  float r[8];
  for (int i = 0; i < 8; ++i) r[i] = qk_bf16r(x[i]);
  return make_uint2(qk_e4m3x2(r[0], r[1]) | (qk_e4m3x2(r[2], r[3]) << 16), qk_e4m3x2(r[4], r[5]) | (qk_e4m3x2(r[6], r[7]) << 16));
}
DEVI void qk_load8(const __nv_bfloat16* p, float (&x)[8]) {
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
  for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(h[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
}
template <bool ROPE>
DEVI void qk_norm_rope8(float (&x)[8], const float* cs, const float* sn, int d0) {
  float p[4];
  for (int i = 0; i < 4; ++i) p[i] = __fmaf_rn(x[2 * i], x[2 * i], __fmul_rn(x[2 * i + 1], x[2 * i + 1]));
  float ss = __fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3]));
  ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 4));
  ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
  ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
  const float r = rsqrtf(__fadd_rn(ss / 64.f, 1e-5f));
  for (int i = 0; i < 8; ++i) x[i] = __fmul_rn(x[i], r);
  if constexpr (ROPE) {
    for (int i = 0; i < 8; ++i) x[i] = qk_bf16r(x[i]);
    for (int j = 0; j < 4; ++j) {
      const float c = cs[d0 / 2 + j], s = sn[d0 / 2 + j];
      const float e = x[2 * j], o = x[2 * j + 1];
      x[2 * j] = __fmaf_rn(e, c, -__fmul_rn(o, s));
      x[2 * j + 1] = __fmaf_rn(o, c, __fmul_rn(e, s));
    }
  }
}
template <bool ROPE>
__global__ void __launch_bounds__(128) qk_prep_kernel(const __nv_bfloat16* __restrict__ qkv, const long long* __restrict__ pos,
    const long long* __restrict__ loc, const float* __restrict__ invf,
    uint8_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc) {
  __shared__ float s_cos[32], s_sin[32];
  const int t = blockIdx.x, tid = threadIdx.x;
  long long pi = 0;
  if (ROPE && tid < 32) pi = pos[t];
  const long long lrow = tid < 32 ? (long long)loc[t] : 0;
  pdl_enter();
  if constexpr (ROPE) {
    if (tid < 32) {
      s_cos[tid] = invf[pi * 64 + tid];
      s_sin[tid] = invf[pi * 64 + 32 + tid];
    }
    __syncthreads();
  }
  const __nv_bfloat16* row = qkv + (size_t)t * 2304;
  const int d0 = (tid & 7) * 8;
  {
    float x[8];
    qk_load8(row + (tid >> 3) * 64 + d0, x);
    qk_norm_rope8<ROPE>(x, s_cos, s_sin, d0);
    *reinterpret_cast<uint2*>(q8 + (size_t)t * 1024 + (tid >> 3) * 64 + d0) = qk_pack8(x);
  }
  if (tid < 16) {
    float x[8];
    qk_load8(row + 1024 + (tid >> 3) * 64 + d0, x);
    qk_norm_rope8<ROPE>(x, s_cos, s_sin, d0);
    *reinterpret_cast<uint2*>(kc + lrow * 128 + (tid >> 3) * 64 + d0) = qk_pack8(x);
  } else if (tid < 32) {
    float x[8];
    const int dv = (tid - 16) * 8;
    qk_load8(row + 1152 + dv, x);
    *reinterpret_cast<uint2*>(vc + lrow * 128 + dv) = qk_pack8(x);
  }
}


#define BND_RC_MINB 2
#define BND_TPB 512
DEVI void f4x2(float* v, const float4& x, const float4& y) {
  v[0] = x.x; v[1] = x.y; v[2] = x.z; v[3] = x.w; v[4] = y.x; v[5] = y.y; v[6] = y.z; v[7] = y.w;
}
DEVI void ldg8(const float* p, float (&v)[8]) {
  f4x2(v, __ldg(reinterpret_cast<const float4*>(p)), __ldg(reinterpret_cast<const float4*>(p + 4)));
}
#define BND_MINB 3
template <bool GPOST, int MODE>
__global__ void __launch_bounds__(BND_TPB, MODE == 2 ? BND_RC_MINB : BND_MINB) boundary_kernel(const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream,
    const __nv_bfloat16* __restrict__ gpost, const float* __restrict__ alpha,
    const float* __restrict__ beta, const __nv_bfloat16* __restrict__ gpre,
    float* __restrict__ sout, __nv_bfloat16* __restrict__ nout, int* __restrict__ zp, int zn,
    const __nv_bfloat16* __restrict__ br1, float* __restrict__ rio,
    const float* __restrict__ alpha1, const float* __restrict__ beta1) {
  pdl_enter();
  if (zn > 0 && blockIdx.x == 0)
    for (int i = threadIdx.x; i < zn; i += BND_TPB) zp[i] = 0;
  constexpr int H = 8192, C = H / (BND_TPB * 8), NW = BND_TPB / 32;
  const size_t row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[2][NW];
  float b[C * 8], s[C * 8];
  const __nv_bfloat16* br = branch + row * H;
  const float* sr = stream + row * H;
  for (int c = 0; c < C; ++c) {
    const int off = c * BND_TPB * 8 + tid * 8;
    const uint4 v = *reinterpret_cast<const uint4*>(br + off);
    const float4 s0 = *reinterpret_cast<const float4*>(sr + off), s1 = *reinterpret_cast<const float4*>(sr + off + 4);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); b[c * 8 + 2 * i] = f.x; b[c * 8 + 2 * i + 1] = f.y; }
    f4x2(s + c * 8, s0, s1);
    if constexpr (MODE == 2) {
      const uint4 u = *reinterpret_cast<const uint4*>(br1 + row * H + off);
      const __nv_bfloat162* hu = reinterpret_cast<const __nv_bfloat162*>(&u);
      const float r1p = rio[row];
      float av[8], bv[8];
      ldg8(alpha1 + off, av);
      ldg8(beta1 + off, bv);
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(hu[i]);
        s[c * 8 + 2 * i] = __fmaf_rn(av[2 * i], s[c * 8 + 2 * i], bv[2 * i] * qk_bf16r(f.x * r1p));
        s[c * 8 + 2 * i + 1] = __fmaf_rn(av[2 * i + 1], s[c * 8 + 2 * i + 1], bv[2 * i + 1] * qk_bf16r(f.y * r1p));
      }
    }
  }
  float ss = 0.f;
  for (int c = 0; c < C; ++c) {
    const int off = c * BND_TPB * 8 + tid * 8;
    if constexpr (GPOST) {
      const float4 g0 = g1p4(gpost + off), g1 = g1p4(gpost + off + 4);
      b[c * 8 + 0] *= g0.x; b[c * 8 + 1] *= g0.y; b[c * 8 + 2] *= g0.z; b[c * 8 + 3] *= g0.w;
      b[c * 8 + 4] *= g1.x; b[c * 8 + 5] *= g1.y; b[c * 8 + 6] *= g1.z; b[c * 8 + 7] *= g1.w;
      for (int i = 0; i < 8; ++i) b[c * 8 + i] = qk_bf16r(b[c * 8 + i]);
    }
    for (int i = 0; i < 8; ++i) ss += b[c * 8 + i] * b[c * 8 + i];
  }
  const float tot = block_total<NW, !GPOST>(ss, red[0], tid);
  const float r1 = rsqrtf(tot / H + 1e-8f);
  if constexpr (MODE == 1) {
    if (tid == 0) rio[row] = r1;
  }
  float ss2 = 0.f;
  float* so = sout + row * H;
  for (int c = 0; c < C; ++c) {
    const int off = c * BND_TPB * 8 + tid * 8;
    float av[8], bv[8];
    ldg8(alpha + off, av);
    ldg8(beta + off, bv);
    for (int i = 0; i < 8; ++i) {
      if constexpr (MODE == 0) s[c * 8 + i] = av[i] * s[c * 8 + i] + bv[i] * qk_bf16r(b[c * 8 + i] * r1);
      else s[c * 8 + i] = __fmaf_rn(av[i], s[c * 8 + i], bv[i] * qk_bf16r(b[c * 8 + i] * r1));
      ss2 += s[c * 8 + i] * s[c * 8 + i];
    }
    if constexpr (MODE != 1) {
      float4 o0 = make_float4(s[c * 8 + 0], s[c * 8 + 1], s[c * 8 + 2], s[c * 8 + 3]), o1 = make_float4(s[c * 8 + 4], s[c * 8 + 5], s[c * 8 + 6], s[c * 8 + 7]);
      *reinterpret_cast<float4*>(so + off) = o0; *reinterpret_cast<float4*>(so + off + 4) = o1;
    }
  }
  const float tot2 = block_total<NW, !GPOST>(ss2, red[1], tid);
  const float r2 = rsqrtf(tot2 / H + 1e-5f);
  __nv_bfloat16* no = nout + row * H;
  for (int c = 0; c < C; ++c) {
    const int off = c * BND_TPB * 8 + tid * 8;
    const float4 g0 = g1p4(gpre + off), g1 = g1p4(gpre + off + 4);
    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    uint4 o;
    __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&o);
    for (int i = 0; i < 4; ++i) ho[i] = __floats2bfloat162_rn(s[c * 8 + 2 * i] * r2 * gv[2 * i], s[c * 8 + 2 * i + 1] * r2 * gv[2 * i + 1]);
    *reinterpret_cast<uint4*>(no + off) = o;
  }
}
}

namespace sglang {
using tvm::ffi::TensorView;
namespace muse_hopper_moe {
using namespace muse_hopper_kernels;

inline cudaStream_t stream_of(const TensorView& t) { return host::LaunchKernel::resolve_device(t.device()); }

template <typename... KArgs, typename... Args_>
inline void launch_pdl(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args_... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g;
  cfg.blockDim = b;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  CHECK_CUDA(cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...)) << "muse_hopper_moe launch";
}

template <typename T>
inline T* ptr(const TensorView& t) {
  return static_cast<T*>(t.data_ptr());
}

}

inline void hopper_moe_route(TensorView logits, TensorView bias, TensorView lstart, TensorView ids, TensorView w,
    TensorView lid, TensorView pos, TensorView cnt, TensorView ntok) {
  using namespace muse_hopper_moe;
  const int T = static_cast<int>(logits.size(0));
  const int64_t E = logits.size(1) / 2;
  CHECK_HOST(ids.size(0) == T && cnt.numel() >= 32) << "hopper_moe_route shapes";
  CHECK_HOST(E == 32 || E == 64 || E == 128 || E == 256) << "hopper_moe_route: " << E << " experts";
  if (T == 0) return;
  auto* k = E == 256 ? moe_route_kernel<8>
      : (E == 128 ? moe_route_kernel<4> : (E == 64 ? moe_route_kernel<2> : moe_route_kernel<1>));
  launch_pdl(k, dim3((T + ROUTE_WARPS - 1) / ROUTE_WARPS), dim3(ROUTE_WARPS * 32), 0,
      stream_of(logits), ptr<const float>(logits), ptr<const float>(bias), ptr<const int>(lstart), ptr<int>(ids),
      ptr<float>(w), ptr<int>(lid), ptr<int>(pos), ptr<int>(cnt), T, ptr<const int>(ntok));
}

inline void hopper_moe_ids_to_routes(TensorView ids, TensorView lstart, TensorView lid,
    TensorView pos, TensorView cnt, TensorView ntok, int64_t num_experts) {
  using namespace muse_hopper_moe;
  const int T = static_cast<int>(ids.size(0));
  CHECK_HOST(ids.size(1) == 8 && lid.size(0) == T && cnt.numel() >= 32) << "hopper_moe_ids_to_routes shapes";
  if (T == 0) return;
  launch_pdl(moe_ids_route_kernel, dim3((T + ROUTE_WARPS - 1) / ROUTE_WARPS), dim3(ROUTE_WARPS * 32), 0,
      stream_of(ids), ptr<const int>(ids), ptr<const int>(lstart), ptr<int>(lid), ptr<int>(pos), ptr<int>(cnt), T,
      ptr<const int>(ntok), static_cast<int>(num_experts));
}

inline void moe_gather_impl(TensorView p, TensorView gw, TensorView lid, TensorView pos, TensorView counts,
    TensorView xt, TensorView rrow, TensorView offsets, TensorView tiles, TensorView ntiles, TensorView rows,
    int64_t order, long long* rd, const long long* ib, const int* tm, int m) {
  using namespace muse_hopper_moe;
  const int T = static_cast<int>(p.size(0));
  CHECK_HOST(p.size(1) == 4096 && p.stride(0) == 4096) << "hopper_moe_gather_plan: p must be [T, 4096] contiguous";
  auto* gk = T >= MOE_GATHER_MINB8_MIN_TOKENS ? moe_gather_kernel<8>
      : (T >= MOE_GATHER_MINB6_MIN_TOKENS ? moe_gather_kernel<6> : moe_gather_kernel<MOE_GATHER_MINB>);
  launch_pdl(gk, dim3(T + 32 * MOE_PADFILL_PARTS), dim3(256), 0, stream_of(p), ptr<const __nv_bfloat16>(p),
      ptr<const __nv_bfloat16>(gw), ptr<const int>(lid), ptr<const int>(pos), ptr<const int>(counts),
      ptr<uint8_t>(xt), ptr<int>(rrow), T, ptr<int>(offsets), ptr<int4>(tiles), ptr<int>(ntiles), ptr<int>(rows),
      static_cast<int>(order), rd, ib, tm, m);
}
inline void hopper_moe_gather_plan(TensorView p, TensorView gw, TensorView lid, TensorView pos, TensorView counts,
    TensorView xt, TensorView rrow, TensorView offsets, TensorView tiles, TensorView ntiles, TensorView rows,
    int64_t order) {
  moe_gather_impl(p, gw, lid, pos, counts, xt, rrow, offsets, tiles, ntiles, rows, order, nullptr, nullptr, nullptr, 1);
}
inline void hopper_moe_gather_plan_rb(TensorView p, TensorView gw, TensorView lid, TensorView pos, TensorView counts,
    TensorView xt, TensorView rrow, TensorView offsets, TensorView tiles, TensorView ntiles, TensorView rows,
    int64_t order, TensorView rdst, TensorView ib, TensorView tmap, int64_t m) {
  using muse_hopper_moe::ptr;
  CHECK_HOST(ib.numel() == 9 && m > 0) << "gather_rb";
  moe_gather_impl(p, gw, lid, pos, counts, xt, rrow, offsets, tiles, ntiles, rows, order, ptr<long long>(rdst),
      ptr<const long long>(ib), tmap.numel() ? ptr<const int>(tmap) : nullptr, static_cast<int>(m));
}

inline void hopper_qk_prep(TensorView qkv, TensorView pos, TensorView loc,
    TensorView invf, TensorView q8, TensorView kc, TensorView vc, bool rope) {
  using namespace muse_hopper_moe;
  const int T = static_cast<int>(qkv.size(0));
  CHECK_HOST(qkv.size(1) == 2304 && qkv.stride(0) == 2304 && loc.size(0) >= T) << "hopper_qk_prep shapes";
  if (T == 0) return;
  auto* k = rope ? qk_prep_kernel<true> : qk_prep_kernel<false>;
  launch_pdl(k, dim3(T), dim3(128), 0, stream_of(qkv), ptr<const __nv_bfloat16>(qkv), ptr<const long long>(pos),
      ptr<const long long>(loc), ptr<const float>(invf), ptr<uint8_t>(q8), ptr<uint8_t>(kc), ptr<uint8_t>(vc));
}

inline void hopper_boundary(TensorView branch, TensorView stream, TensorView gpost, TensorView alpha, TensorView beta,
    TensorView gpre, TensorView sout, TensorView nout, bool has_gpost, TensorView zero) {
  using namespace muse_hopper_moe;
  const int T = static_cast<int>(stream.size(0));
  CHECK_HOST(stream.size(1) == 8192 && branch.size(0) == T) << "hopper_boundary shapes";
  if (T == 0) return;
  auto* k = has_gpost ? boundary_kernel<true, 0> : boundary_kernel<false, 0>;
  launch_pdl(k, dim3(T), dim3(BND_TPB), 0, stream_of(stream), ptr<const __nv_bfloat16>(branch),
      ptr<const float>(stream), ptr<const __nv_bfloat16>(gpost), ptr<const float>(alpha), ptr<const float>(beta),
      ptr<const __nv_bfloat16>(gpre), ptr<float>(sout), ptr<__nv_bfloat16>(nout),
      zero.numel() ? ptr<int>(zero) : static_cast<int*>(nullptr), static_cast<int>(zero.numel()),
      static_cast<const __nv_bfloat16*>(nullptr), static_cast<float*>(nullptr), static_cast<const float*>(nullptr),
      static_cast<const float*>(nullptr));
}

inline void hopper_boundary_rc(TensorView branch, TensorView stream, TensorView alpha, TensorView beta, TensorView gpre,
    TensorView sout, TensorView nout, int64_t mode, TensorView zero_or_gpost, TensorView br1, TensorView rio,
    TensorView alpha1, TensorView beta1) {
  using namespace muse_hopper_moe;
  const int T = static_cast<int>(rio.size(0));
  CHECK_HOST(mode == 1 || mode == 2) << "hopper_boundary_rc mode";
  if (T == 0) return;
  const bool m1 = mode == 1;
  auto* k = m1 ? boundary_kernel<false, 1> : boundary_kernel<true, 2>;
  k<<<T, BND_TPB, 0, stream_of(rio)>>>(
      ptr<const __nv_bfloat16>(branch), ptr<const float>(stream),
      m1 ? static_cast<const __nv_bfloat16*>(nullptr) : ptr<const __nv_bfloat16>(zero_or_gpost), ptr<const float>(alpha),
      ptr<const float>(beta), ptr<const __nv_bfloat16>(gpre), ptr<float>(sout), ptr<__nv_bfloat16>(nout),
      m1 ? ptr<int>(zero_or_gpost) : static_cast<int*>(nullptr), m1 ? static_cast<int>(zero_or_gpost.numel()) : 0,
      ptr<const __nv_bfloat16>(br1), ptr<float>(rio), ptr<const float>(alpha1), ptr<const float>(beta1));
  CHECK_CUDA(cudaGetLastError()) << "hopper_boundary_rc launch";
}

#define MOE_SET_SMEM(...) \
  CHECK_CUDA(cudaFuncSetAttribute(muse_hopper_kernels::moe_fused_persistent<__VA_ARGS__>, \
      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem))
inline void hopper_moe_init(int64_t smem) {
  MOE_SET_SMEM(0);
  MOE_SET_SMEM(1);
  MOE_SET_SMEM(2);
  MOE_SET_SMEM(1, true);
  MOE_SET_SMEM(2, true);
}

inline void moe_fused_impl(TensorView w13, TensorView w2, TensorView xt, TensorView inter, TensorView y,
    TensorView tiles, TensorView ntiles, TensorView gs13, TensorView gs2, int64_t nctas, int64_t smem,
    TensorView counter, TensorView done, int64_t fine, const long long* rd) {
  using namespace muse_hopper_moe;
  CHECK_HOST(fine >= 0 && fine <= 2 && nctas > 0 && (fine || !rd)) << "hopper_moe_fused args";
  FusedArgs fa{};
  fa.flags = static_cast<int>(fine) << 8;
  fa.g1 = Args{ptr<const uint8_t>(w13), ptr<const uint8_t>(xt), ptr<const int4>(tiles), ptr<const int>(ntiles),
      ptr<const float>(gs13), ptr<uint8_t>(inter), 64, ptr<int>(counter), 64u, 16u};
  fa.g2 = Args{ptr<const uint8_t>(w2), ptr<const uint8_t>(inter), ptr<const int4>(tiles), ptr<const int>(ntiles),
      ptr<const float>(gs2), ptr<uint8_t>(y), 32, ptr<int>(counter), 64u, 16u};
  fa.done = ptr<int>(done);
  fa.rdst = rd;
  auto* k = rd ? (fine == 2 ? moe_fused_persistent<2, true> : moe_fused_persistent<1, true>)
      : (fine == 2 ? moe_fused_persistent<2> : (fine ? moe_fused_persistent<1> : moe_fused_persistent<0>));
  launch_pdl(k, dim3(static_cast<unsigned>(nctas)), dim3(MOE_FUSED_THREADS), static_cast<size_t>(smem), stream_of(xt), fa);
}
inline void hopper_moe_fused(TensorView w13, TensorView w2, TensorView xt, TensorView inter, TensorView y,
    TensorView tiles, TensorView ntiles, TensorView gs13, TensorView gs2, int64_t nctas, int64_t smem,
    TensorView counter, TensorView done, int64_t fine) {
  moe_fused_impl(w13, w2, xt, inter, y, tiles, ntiles, gs13, gs2, nctas, smem, counter, done, fine, nullptr);
}
inline void hopper_moe_fused_rb(TensorView w13, TensorView w2, TensorView xt, TensorView inter, TensorView y,
    TensorView tiles, TensorView ntiles, TensorView gs13, TensorView gs2, int64_t nctas, int64_t smem,
    TensorView counter, TensorView done, int64_t fine, TensorView rdst) {
  moe_fused_impl(w13, w2, xt, inter, y, tiles, ntiles, gs13, gs2, nctas, smem, counter, done, fine,
      muse_hopper_moe::ptr<const long long>(rdst));
}

}
