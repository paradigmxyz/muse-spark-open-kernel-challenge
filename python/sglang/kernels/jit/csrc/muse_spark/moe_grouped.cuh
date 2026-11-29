// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 vjeux
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Derived from vjeux/okc-2026 commit f35a41ee1c13 (muse_prefill_layer.py). Changed for SGLang (2026): moved from the
// Python source into a JIT kernel file and adapted to SGLang's MoE layer and its resident expert bank.
// The 6-bit block-scale encoding (load_scales) follows gauravjain14/muse-okc-submissions commit 30a2bcf (muse_moe_w4a16
// build.py, MOE_S6O), Apache-2.0.

// Grouped NVFP4 x BF16 expert GEMMs for Muse Spark MoE prefill (sm_90)
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

namespace sglang::msp_moe {

// PDL: release the successor, wait for the predecessor's writes
__device__ __forceinline__ void pdl_enter() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

#ifndef MSP_SCALE_BITS
#define MSP_SCALE_BITS 8
#endif
constexpr bool S6 = MSP_SCALE_BITS == 6;
static_assert(MSP_SCALE_BITS == 6 || MSP_SCALE_BITS == 8, "block scales are stored in 6 or 8 bits");
// Local expert lanes: 32, or 32 + in-chunk replica slots (the bank then holds MSP_NL expert blocks).
#ifndef MSP_NL
#define MSP_NL 32
#endif
#if MSP_NL < 32 || MSP_NL > 64
#error "MSP_NL: 32 .. 64 lanes (one or two warps)"
#endif
constexpr int KS = 64;
constexpr int SC_BYTES = 128 * MSP_SCALE_BITS;
constexpr int PIECE = 8192 + SC_BYTES;  // 64 rows: codes, then scales
constexpr int UNIT_BYTES = 4 * PIECE;
constexpr int KB_CODES = 2048;

DEVI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
// 4 gains 1 + w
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
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// Tuning knobs: none of them changes which MMAs feed an accumulator or their order, so outputs are the same bits.
#ifndef MSP_L2PF
#define MSP_L2PF 1  // bank stages prefetched to L2 ahead of the ring
#endif
#ifndef MSP_NSLOT
#define MSP_NSLOT 4  // ring stages; 5 = tighter slots, 128-token tiles one k-block per stage
#endif
constexpr int L2PF = MSP_L2PF;
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}
DEVI void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
DEVI void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

DEVI void named_bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

// SiLU as in stock's activation kernel (--use_fast_math)
DEVI float silu(float x) {
  return __fdividef(x, 1.f + __expf(-x));
}

// K-major, 128B-swizzled B tile
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;  // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;
  return d;
}

#define WG8(i)                                                                                                \
  "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), \
      "+f"(d[i + 7])
#define WG16(i) WG8(i), WG8(i + 8)
#define WG32(i) WG16(i), WG16(i + 16)
#define WG64(i) WG32(i), WG32(i + 32)
#define WG128(i) WG64(i), WG64(i + 64)
#define WGR16 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
#define WGR32 WGR16 ",%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define WGR64                                                                                                      \
  WGR32                                                                                                            \
  ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%" \
  "59,%60,%61,%62,%63"
#define WGR128                                                                                                     \
  WGR64                                                                                                            \
  ",%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%" \
  "91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114," \
  "%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"
#define WGMMA_RS(N, K, OPS, A, P)                                                                            \
  template <>                                                                                                \
  DEVI void wgmma_rs<N>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {               \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " P                                                       \
                 ", 0;\n"                                                                                    \
                 "wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" K "}, " A ", p, 1, 1, 0;\n}\n" \
                 : OPS                                                                                       \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));                     \
  }
template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
WGMMA_RS(32, WGR16, WG16(0), "{%16,%17,%18,%19},%20", "%21")
WGMMA_RS(64, WGR32, WG32(0), "{%32,%33,%34,%35},%36", "%37")
WGMMA_RS(128, WGR64, WG64(0), "{%64,%65,%66,%67},%68", "%69")
WGMMA_RS(256, WGR128, WG128(0), "{%128,%129,%130,%131},%132", "%133")

DEVI uint32_t bf162_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}
DEVI __nv_bfloat162 u32_bf162(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}

// E4M3 bytes 2 hi, 2 hi + 1 -> bf16x2 scale * 2^119, exactly (b << 4) + 0x7780
DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;  // m16 opaque: IMAD on the FMA pipe
}
DEVI uint2 load_scales(const uint8_t* s, const uint8_t* h, uint32_t m16) {
  if constexpr (S6) {
    const uint32_t w = *reinterpret_cast<const uint32_t*>(s);
    return make_uint2(w, __byte_perm(w * m16, *reinterpret_cast<const uint16_t*>(h), 0x5240u));
  } else {
    return *reinterpret_cast<const uint2*>(s);
  }
}
// 6 bits: (f << 4) + 0x7B80 == (b << 4) + 0x7780
DEVI uint32_t scale_pair(uint2 sc, int kb, uint32_t m16) {
  const uint32_t sw = kb < 2 ? sc.x : sc.y;
  if constexpr (S6) {
    return ((sw >> (6 * (kb & 1))) & 0x03F003F0u) + 0x7B807B80u;
  } else {
    return scale_pair_sel(sw, kb & 1, m16);
  }
}

// 8 E2M1 codes -> 4 scaled bf16x2 A-fragment registers
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = (q ^ (q * 256u)) & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = __funnelshift_l(q, q, 14) & M;
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}

struct Args {
  const uint8_t* wrep;  // [E][NT / 2 units][16 stages][4][PIECE]; n-tile = half a unit
  const uint8_t* xt;    // tile layout, row r at r * 8192
  const int4* tiles;
  const int* ntiles;
  const float* gscale;
  uint8_t* out;  // gated: tile layout, else bf16 [rows, 4096]
  int NT;
  int* counter;
  uint32_t mul16;  // 16, opaque: the multiply stays an IMAD
};

constexpr int NSLOT = MSP_NSLOT;
constexpr int SLOT = NSLOT > 4 ? 38912 : 43008;  // 1024-aligned for the 128B swizzle
static_assert(NSLOT >= 4 && 2047 + NSLOT * SLOT + 128 * 272 <= 227 * 1024, "ring and staging exceed shared memory");

#define MOE_KPS32 4
#define MOE_KPS64 2
#define MOE_KPS128 (MSP_NSLOT > 4 ? 1 : 2)
DEVI int kps_for(int n) {
  return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128));
}
// ring stage: kps X k-blocks, then both warpgroups' codes and scales
constexpr int wbytes(int kps) {
  return 2 * kps * KB_CODES + 2 * SC_BYTES;
}
static_assert(
    MOE_KPS32 * 32 * 128 + wbytes(MOE_KPS32) <= SLOT && 4 % MOE_KPS32 == 0,
    "MOE_KPS32: stage does not fit a ring slot");
static_assert(
    MOE_KPS64 * 64 * 128 + wbytes(MOE_KPS64) <= SLOT && 4 % MOE_KPS64 == 0,
    "MOE_KPS64: stage does not fit a ring slot");
static_assert(
    MOE_KPS128 * 128 * 128 + wbytes(MOE_KPS128) <= SLOT && 4 % MOE_KPS128 == 0,
    "MOE_KPS128: stage does not fit a ring slot");
static_assert(256 * 128 + wbytes(1) <= SLOT, "N=256 stage does not fit a ring slot");

// base + 256: queue of 8 {dst, done, kind, amount}; ints at + 240 published (< 0: exit), + 244 queued, + 248 read
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}
DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// threads 0..127: producer warpgroup (thread 0: bulk copies, warp 1: publisher); 128..383: consumers
#define MOE_CB 128
#define MOE_FUSED_THREADS 384
template <int N, int CB = 128>
DEVI void consumer_item(
    const Args& p,
    uint8_t* ring,
    uint8_t* stg,
    uint32_t bars,
    int& slot,
    uint32_t& ph,
    int e,
    int row0,
    int ntile,
    bool GATED,
    int* done,
    volatile long long* pubq) {
  const uint32_t m16 = N <= 64 ? p.mul16 : 16u;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
  constexpr int XB = N * 128;
  const int ctid = threadIdx.x - CB;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  // N <= 128: double-buffered A fragments, NACC accumulator sets
  constexpr bool GROUP4 = N <= 128;
  // one k-block per stage: two stages per pass, so the k-block parity (fragment and accumulator set) stays static
  constexpr int PU = (GROUP4 && KPS == 1) ? 2 : 1;
  constexpr int NACC = GROUP4 ? (N <= 32 ? 4 : 2) : 1;
  float acc[128];
  float acc2[128];
  float acc3[128], acc4[128];
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i)
    acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i)
    acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i)
    acc4[i] = 0.f;
  uint32_t afrag[GROUP4 ? 8 : 2][4];
  int prev = -1;
  const int si = (w * 8 + g) * 4 + t;
  const int woff = wg * KPS * KB_CODES + (w * 32 + lane) * 16,
            soff = 2 * KPS * KB_CODES + wg * SC_BYTES + si * (S6 ? 4 : 8),
            hoff = 2 * KPS * KB_CODES + wg * SC_BYTES + 512 + si * 2;
  // codes one k-block ahead, across stages too
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = load_scales(ring + slot * SLOT + KPS * XB + soff, ring + slot * SLOT + KPS * XB + hoff, m16);
  for (int it0 = 0; it0 < KS / KPS; it0 += PU) {
#pragma unroll
    for (int pu = 0; pu < PU; ++pu) {
      const int it = it0 + pu;
      uint8_t* st = ring + slot * SLOT;
      const uint8_t* wbase = st + KPS * XB + woff;
      const uint8_t* sbase = st + KPS * XB + soff;
      const uint64_t dbase = desc_sw128(smem_u32(st));
      if (it > 0) {
        mbar_wait(bars + 8 * slot, ph);
        nwq = *reinterpret_cast<const uint4*>(wbase);
        nsc = load_scales(sbase, st + KPS * XB + hoff, m16);
      }
#pragma unroll
      for (int kk = 0; kk < KPS; ++kk) {
        const uint4 wq = nwq;
        const uint2 sc = nsc;
        if (kk + 1 < KPS) {
          nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * KB_CODES);
        }
        const int grp = (it * KPS + kk) & 3;
        const uint32_t sb = scale_pair(sc, grp, m16);
        const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
        if constexpr (GROUP4) {
          const int par = PU > 1 ? pu : (kk & 1);  // k-block parity
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
            convert8(q, sb, afrag[par * 4 + j], m16);
          }
          wg_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j)
            wgmma_rs<N>(
                NACC > 2 ? (par ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc)) : ((NACC > 1 && par) ? acc2 : acc),
                afrag[par * 4 + j],
                desc + 2 * j,
                1);
          wg_commit();
          wg_wait<1>();
          // the previous stage's MMAs are done: free its slot
          if (kk == 0 && prev >= 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
            convert8(q, sb, afrag[j & 1], m16);
            wg_fence();
            wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
            wg_commit();
            wg_wait<1>();
            if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
          }
        }
      }
      prev = slot;
      if (++slot == NSLOT) {
        slot = 0;
        ph ^= 1;
      }
    }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * NSLOT + 8 * prev);
  if constexpr (NACC > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] += acc2[i];
  }
  const float cs = p.gscale[e] * 128.f;
  if (ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);  // previous item's copy-out is done with stg
  if (GATED) {
    const int q = wg * 4 + w;
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        const float h0 = silu(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);
        const float h1 = silu(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
                   "r"(r[0]),
                   "r"(r[1]),
                   "r"(r[2]),
                   "r"(r[3])
                   : "memory");
    }
    // the publisher bulk-copies stg, then publishes `done`
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(1, 256);
    if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
  } else {
    const int c0 = (wg * 4 + w) * 16 + g;
    // up to two halves of 128 tokens through stg
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, 256);  // consumers' half-0 copy-out is done
      if constexpr (NJ >= 2) {
#pragma unroll
        for (int j2 = 0; j2 < NJ / 2; ++j2) {
          uint32_t r[4];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int ai = 4 * (2 * j2 + u + half * 16);
            r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));
            r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));
          }
          const int m = lane >> 3, rr = lane & 7;
          const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
          const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
                       "r"(r[0]),
                       "r"(r[1]),
                       "r"(r[2]),
                       "r"(r[3])
                       : "memory");
        }
      } else {
#pragma unroll
        for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            const int tl = 8 * jj + 2 * t + b;
            const int ai = 4 * (jj + half * 16) + b;
            __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
            r[c0] = __float2bfloat16_rn(acc[ai] * cs);
            r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);
          }
        }
      }
      constexpr int ntok = 8 * NJ;
      // last half: the publisher; a first half: copied here
      if (half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, 256);
        if (ctid == 0) enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1, ntok);
      } else {
        named_bar_sync(1, 256);
        for (int i = ctid; i < ntok * 16; i += 256) {
          const int tl = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
              *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
        }
      }
    };
    gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
    if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();
  }
}

// a GEMM2 item waits for all 64 GEMM1 n-tiles of its token tile
struct FusedArgs {
  Args g1, g2;
  int* done;  // GEMM1 n-tiles written per token tile
};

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
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    for (int s = 0; s < NSLOT; ++s) {
      // full: producer's expect_tx; empty: every consumer lane (each orders its own reads)
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * 32);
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
        // S6: 32-bit offset (a 64-bit multiply spills the producer)
        const uint8_t* wsrc = p.wrep +
                              (S6 ? (size_t)((e * (p.NT >> 1) + (ntile >> 1)) * 16 * UNIT_BYTES)
                                  : ((size_t)e * (p.NT >> 1) + (ntile >> 1)) * 16 * UNIT_BYTES) +
                              (ntile & 1) * 2 * PIECE;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        for (int j = 0; j < L2PF; ++j)
          prefetch_l2(wsrc + (size_t)j * UNIT_BYTES, 2 * PIECE);
        for (int it = 0; it < KS / kps; ++it) {
          const int kb = it * kps, ws = kb >> 2;
          if ((kb & 3) == 0 && ws + L2PF < 16) prefetch_l2(wsrc + (size_t)(ws + L2PF) * UNIT_BYTES, 2 * PIECE);
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
          const uint32_t full = bars + 8 * slot;
          mbar_expect_tx(full, kps * xb + wbytes(kps));
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          const uint8_t* wst = wsrc + (size_t)ws * UNIT_BYTES;
          bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          bulk_g2s(dst + kps * xb, wst + (kb & 3) * KB_CODES, kps * KB_CODES, full);
          bulk_g2s(dst + kps * xb + kps * KB_CODES, wst + PIECE + (kb & 3) * KB_CODES, kps * KB_CODES, full);
          bulk_g2s(dst + kps * xb + 2 * kps * KB_CODES, wst + 8192, SC_BYTES, full);
          bulk_g2s(dst + kps * xb + 2 * kps * KB_CODES + SC_BYTES, wst + PIECE + 8192, SC_BYTES, full);
          if (++slot == NSLOT) {
            slot = 0;
            ph ^= 1;
          }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      // publisher warp: copies stg out; for GEMM1 waits for the writes, then releases `done` (GPU scope)
      const int lane = threadIdx.x - 32;
      const uint32_t stg_s = smem_u32(stg);
      int seen = 0;
      while (true) {
        int r = 0;
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          volatile long long* e = pubq + 4 * (seen & 7);
          uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
          int* d = reinterpret_cast<int*>(e[1]);
          const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
          if (kind == 0) {
            if (lane == 0) {
              bulk_s2g(dst, stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {  // token rows, 272-B pitch
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) =
                  *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          }
          __syncwarp();  // lane 0's bulk copy has finished reading stg
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          if (lane == 0 && d) {
            if (kind == 0) {  // bulk copy: wait for its writes first
              asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
              asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            atomicAdd(d, 1);
          }
          ++seen;
        }
        if (r < 0) break;
        __nanosleep(64);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0;
    volatile long long* pq = pubq;
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      mbar_arrive(ibar + 16 + 8 * k);  // every reader orders its own read
      if (item >= nitems) {
        if (threadIdx.x == MOE_CB) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
        }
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
      switch (ti.z) {
        case 32:
          consumer_item<32, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 64:
          consumer_item<64, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        case 128:
          consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
        default:
          consumer_item<256, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq);
          break;
      }
    }
  }
}

DEVI int rem_tile(int r) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  return r <= 128 ? 128 : 256;
}
// remainder as one or two tiles: 129..192 rows -> 128 + 32 / 64
DEVI void rem_tiles(int r, int& na, int& nb) {
  if (r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128);
  } else {
    na = rem_tile(r);
    nb = 0;
  }
}
DEVI void plan_warp(
    const int* __restrict__ counts,
    int* __restrict__ offsets,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    int* __restrict__ rows_per_expert,
    int e) {
  // widest tiles first (the persistent kernel takes them in order)
  const int c = counts[e];  // lane e = expert e
  const int full = c >> 8, r = c & 255;
  int nr, nb;
  rem_tiles(r, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
  // cnt: [0] rows, [1 + k] tiles of width 256 - 32 k, [9] tiles
  int cnt[10];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
  cnt[9] = nt;
  int incl[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
  }
  int tot[10];
#pragma unroll
  for (int k = 0; k < 10; ++k)
    tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
  const int r0 = incl[0] - rows;
  offsets[e] = r0;
  rows_per_expert[e] = rows;
  if (e == 31) *ntiles = tot[9];
  int cbase[8];
  {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      cbase[k] = acc;
      acc += tot[1 + k];
    }
  }
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i)
    tiles[p256 + i] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[p256 + full] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k) tiles[cbase[k] + incl[1 + k] - 1] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nr == 64) tiles[cbase[6] + incl[7] - 1] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32) tiles[cbase[7] + incl[8] - 1] = make_int4(e, r0 + 256 * full, 32, r);
  if (nb == 64) tiles[cbase[6] + incl[7] - 1] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 32) tiles[cbase[7] + incl[8] - 1] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}
#if MSP_NL > 32
// plan_warp for MSP_NL lanes on two warps (every thread of block 0): each warp scans its lanes, the second adds
// the first's totals. Same tile order: widest first, lanes ascending.
DEVI void plan_block(
    const int* __restrict__ counts,
    int* __restrict__ offsets,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    int* __restrict__ rows_per_expert,
    int e,
    int* tot_s) {
  int full = 0, r = 0, nr = 0, nb = 0, rows = 0;
  int cnt[10], incl[10];
  if (e < 64) {
    const int c = e < MSP_NL ? counts[e] : 0;
    full = c >> 8, r = c & 255;
    rem_tiles(r, nr, nb);
    rows = full * 256 + nr + nb;
    cnt[0] = rows;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
    cnt[9] = full + (nr > 0) + (nb > 0);
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      int v = cnt[k];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int a2 = __shfl_up_sync(0xffffffffu, v, o);
        if ((e & 31) >= o) v += a2;
      }
      incl[k] = v;
      if ((e & 31) == 31) tot_s[(e >> 5) * 10 + k] = v;
    }
  }
  __syncthreads();
  if (e >= MSP_NL) return;
  int tot[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    tot[k] = tot_s[k] + tot_s[10 + k];
    incl[k] += (e >> 5) * tot_s[k];
  }
  const int r0 = incl[0] - rows;
  offsets[e] = r0;
  rows_per_expert[e] = rows;
  if (e == 0) *ntiles = tot[9];
  int cbase[8];
  {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      cbase[k] = acc;
      acc += tot[1 + k];
    }
  }
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i)
    tiles[p256 + i] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[p256 + full] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k) tiles[cbase[k] + incl[1 + k] - 1] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nr == 64) tiles[cbase[6] + incl[7] - 1] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32) tiles[cbase[7] + incl[8] - 1] = make_int4(e, r0 + 256 * full, 32, r);
  if (nb == 64) tiles[cbase[6] + incl[7] - 1] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 32) tiles[cbase[7] + incl[8] - 1] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}
#endif

// pre-expert RMSNorm, scatter to the routes' xt rows, pad rows zeroed; block 0 writes the plan
#define MOE_PADFILL_PARTS 8  // pad-fill blocks per expert
__global__ void __launch_bounds__(256, 1) moe_gather_kernel(
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ gw,
    const int* __restrict__ lid,
    const int* __restrict__ pos,
    const int* __restrict__ counts,
    uint8_t* __restrict__ xt,
    int* __restrict__ rrow,
    int T,
    int* __restrict__ offsets_out,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    int* __restrict__ rows_out) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[8];
#if MSP_NL > 32
  __shared__ int off_s[MSP_NL], tot_s[21];
  const int* offsets = off_s;
  {
    int rows = 0, v = 0;
    if (tid < 64) {
      const int c = tid < MSP_NL ? counts[tid] : 0;
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, nr, nb);
      rows = full * 256 + nr + nb;
      v = rows;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int a2 = __shfl_up_sync(0xffffffffu, v, o);
        if ((tid & 31) >= o) v += a2;
      }
      if (tid == 31) tot_s[20] = v;
    }
    __syncthreads();
    if (tid < MSP_NL) off_s[tid] = v - rows + (tid >> 5) * tot_s[20];
    if (blockIdx.x == 0) plan_block(counts, offsets_out, tiles, ntiles, rows_out, tid, tot_s);
    __syncthreads();  // the second warp's offsets, before the first reads them for its routes
  }
#else
  __shared__ int off_s[32];
  const int* offsets = off_s;
  if (tid < 32) {
    const int c = counts[tid];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, nr, nb);
    const int rows = full * 256 + nr + nb;
    int v = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (tid >= o) v += a2;
    }
    off_s[tid] = v - rows;
    if (blockIdx.x == 0) plan_warp(counts, offsets_out, tiles, ntiles, rows_out, tid);
  }
#endif
  if (tok >= T) {
    __syncthreads();
    const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, nr, nb);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += MOE_PADFILL_PARTS) {
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  // thread tid: columns 16 tid .. +15 in the bank's K order (_wks_perm)
  const __nv_bfloat16* src = p + (size_t)tok * 4096 + (tid >> 2) * 64 + (tid & 3) * 4;
  uint2 v[4];
#pragma unroll
  for (int t4 = 0; t4 < 4; ++t4)
    v[t4] = *reinterpret_cast<const uint2*>(src + 16 * t4);
  // routes while the row load is in flight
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
      const int c = counts[l];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, nr, nb);
      const int tl = ps >> 8;
      int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      rrow[tok * 8 + k] = row0 + lr;
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
  }
  float f[16];
#pragma unroll
  for (int t4 = 0; t4 < 4; ++t4) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[t4]);
    const float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]);
    f[4 * t4] = a.x;
    f[4 * t4 + 1] = a.y;
    f[4 * t4 + 2] = b.x;
    f[4 * t4 + 3] = b.y;
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    ss += f[i] * f[i];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    tot += red[i];
  const float rr = rsqrtf(tot / 4096.f + 1e-5f);
  uint32_t outw[8];
#pragma unroll
  for (int t4 = 0; t4 < 4; ++t4) {
    const float4 gg = g1p4(gw + (tid >> 2) * 64 + 16 * t4 + (tid & 3) * 4);
    outw[t4] = bf162_u32(__floats2bfloat162_rn(f[4 * t4] * rr * gg.x, f[4 * t4 + 1] * rr * gg.y));
    outw[4 + t4] = bf162_u32(__floats2bfloat162_rn(f[4 * t4 + 2] * rr * gg.z, f[4 * t4 + 3] * rr * gg.w));
  }
  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];  // written before the reduction's __syncthreads
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

// shared counters, then one global atomic per expert and block
#define ROUTE_WARPS 16  // a warp per token
__global__ void __launch_bounds__(ROUTE_WARPS * 32) moe_assign_routes_kernel(
    const int* __restrict__ ids,
    int* __restrict__ lid,
    int* __restrict__ pos,
    int* __restrict__ cnt,
    int T,
#if MSP_NL > 32
    const int* __restrict__ tab) {  // per expert: lane | first class << 8 | end class << 16 (0: another rank's)
#else
    int local_start) {
#endif
  __shared__ int s_cnt[MSP_NL], s_base[MSP_NL];
  const int t = blockIdx.x * ROUTE_WARPS + (threadIdx.x >> 5);
  pdl_enter();  // ids come from the predecessor kernel
  const int lane = threadIdx.x & 31;
  if (threadIdx.x < MSP_NL) s_cnt[threadIdx.x] = 0;
  __syncthreads();
  int loc = -1, lpos = 0;
  if (t < T && lane < 8) {
#if MSP_NL > 32
    // this rank runs the route when the token's class (64, by hash) is in the expert's range here
    const int w = tab[ids[t * 8 + lane] & 255], c = (int)(((uint32_t)t * 2654435761u) >> 26);
    loc = c >= ((w >> 8) & 255) && c < (w >> 16) ? (w & 255) : -1;
#else
    loc = ids[t * 8 + lane] - local_start;
    if (loc < 0 || loc >= 32) loc = -1;
#endif
    if (loc >= 0) lpos = atomicAdd(s_cnt + loc, 1);
  }
  __syncthreads();
  if (threadIdx.x < MSP_NL) {
    const int c = s_cnt[threadIdx.x];
    s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
  }
  __syncthreads();
  if (t < T && lane < 8) {
    lid[t * 8 + lane] = loc;
    pos[t * 8 + lane] = loc >= 0 ? s_base[loc] + lpos : 0;
  }
}

// out[t] = sum over t's local routes of rmsnorm(y[row] * pw, eps 1e-8) * w
__global__ void __launch_bounds__(256) moe_combine_kernel(
    const __nv_bfloat16* __restrict__ y,
    const int* __restrict__ rrow,
    const int* __restrict__ lid,
    const float* __restrict__ topw,
    const __nv_bfloat16* __restrict__ pw,
    __nv_bfloat16* __restrict__ out) {
  pdl_enter();
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[4][8];
  int rows[8];
  float wts[8];
  int nl = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int l = lid[tok * 8 + k];
    if (l >= 0) {
      rows[nl] = rrow[tok * 8 + k];
      wts[nl] = topw[tok * 8 + k];
      ++nl;
    }
  }
  float g[16];
  {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 q = g1p4(pw + tid * 16 + 4 * i);
      g[4 * i] = q.x;
      g[4 * i + 1] = q.y;
      g[4 * i + 2] = q.z;
      g[4 * i + 3] = q.w;
    }
  }
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    acc[i] = 0.f;
#define COMB_GROUP 2
  for (int k0 = 0; k0 < nl; k0 += COMB_GROUP) {
    float x[COMB_GROUP][16];
    float ss[COMB_GROUP];
#pragma unroll
    for (int u = 0; u < COMB_GROUP; ++u) {
      ss[u] = 0.f;
      if (k0 + u < nl) {
        const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rows[k0 + u] * 4096 + tid * 16);
        const uint4 v0 = src[0], v1 = src[1];
        const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(h0[i]), q = __bfloat1622float2(h1[i]);
          x[u][2 * i] = f.x * g[2 * i];
          x[u][2 * i + 1] = f.y * g[2 * i + 1];
          x[u][8 + 2 * i] = q.x * g[8 + 2 * i];
          x[u][8 + 2 * i + 1] = q.y * g[8 + 2 * i + 1];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i)
          ss[u] += x[u][i] * x[u][i];
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i)
          x[u][i] = 0.f;
      }
    }
#pragma unroll
    for (int u = 0; u < COMB_GROUP; ++u) {
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        ss[u] += __shfl_xor_sync(0xffffffffu, ss[u], o);
    }
    if (k0) __syncthreads();  // the previous group's red[] has been read
    if (lane == 0) {
#pragma unroll
      for (int u = 0; u < COMB_GROUP; ++u)
        red[u][warp] = ss[u];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < COMB_GROUP; ++u) {
      if (k0 + u < nl) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w)
          tot += red[u][w];
        const float sc = rsqrtf(tot / 4096.f + 1e-8f) * wts[k0 + u];
#pragma unroll
        for (int i = 0; i < 16; ++i)
          acc[i] += x[u][i] * sc;
      }
    }
  }
  uint4 o0, o1;
  __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
  __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    b0[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    b1[i] = __floats2bfloat162_rn(acc[8 + 2 * i], acc[8 + 2 * i + 1]);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + tid * 16);
  dst[0] = o0;
  dst[1] = o1;
}

static Args make_args(
    const void* wrep,
    const void* xt,
    const int* tiles,
    const int* ntiles,
    const float* gscale,
    void* out,
    int NT,
    int* counter) {
  Args a;
  a.wrep = (const uint8_t*)wrep;
  a.xt = (const uint8_t*)xt;
  a.tiles = (const int4*)tiles;
  a.ntiles = ntiles;
  a.gscale = gscale;
  a.out = (uint8_t*)out;
  a.NT = NT;
  a.counter = counter;
  a.mul16 = 16u;
  return a;
}

void init(int64_t smem) {
  const cudaError_t e =
      cudaFuncSetAttribute(moe_fused_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (e != cudaSuccess) (void)cudaGetLastError();  // clear it: the layer keeps stock Marlin
  CHECK_HOST(e == cudaSuccess) << "dynamic shared memory (" << smem << " B): " << cudaGetErrorString(e);
}
using tvm::ffi::TensorView;
#if MSP_NL > 32
void assign_routes(TensorView ids, TensorView lid, TensorView pos, TensorView cnt, TensorView tab) {
#else
void assign_routes(TensorView ids, TensorView lid, TensorView pos, TensorView cnt, int64_t lo) {
#endif
  using namespace host;
  auto T = SymbolicSize{"tokens"};
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({T, 8}).with_dtype<int32_t>().with_device(dev).verify(ids).verify(lid).verify(pos);
  TensorMatcher({MSP_NL}).with_dtype<int32_t>().with_device(dev).verify(cnt);
#if MSP_NL > 32
  TensorMatcher({256}).with_dtype<int32_t>().with_device(dev).verify(tab);
#endif
  const int t = (int)T.unwrap();
  LaunchKernel(div_ceil(t, ROUTE_WARPS), ROUTE_WARPS * 32, dev.unwrap())
      .enable_pdl()(
          moe_assign_routes_kernel,
          (const int*)ids.data_ptr(),
          (int*)lid.data_ptr(),
          (int*)pos.data_ptr(),
          (int*)cnt.data_ptr(),
          t,
#if MSP_NL > 32
          (const int*)tab.data_ptr());
#else
          (int)lo);
#endif
}
void gather_plan(
    TensorView p,
    TensorView gw,
    TensorView lid,
    TensorView pos,
    TensorView counts,
    TensorView xt,
    TensorView rrow,
    TensorView offsets,
    TensorView tiles,
    TensorView ntiles,
    TensorView rows) {
  using namespace host;
  auto T = SymbolicSize{"tokens"}, R = SymbolicSize{"rows"}, N = SymbolicSize{"tiles"};
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({T, 4096}).with_dtype<bf16_t>().with_device(dev).verify(p);
  TensorMatcher({4096}).with_dtype<bf16_t>().with_device(dev).verify(gw);
  TensorMatcher({T, 8}).with_dtype<int32_t>().with_device(dev).verify(lid).verify(pos).verify(rrow);
  TensorMatcher({MSP_NL}).with_dtype<int32_t>().with_device(dev).verify(counts).verify(offsets).verify(rows);
  TensorMatcher({R, 4096}).with_dtype<bf16_t>().with_device(dev).verify(xt);
  TensorMatcher({N, 4}).with_dtype<int32_t>().with_device(dev).verify(tiles);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(dev).verify(ntiles);
  const int t = (int)T.unwrap();
  LaunchKernel(t + MSP_NL * MOE_PADFILL_PARTS, 256, dev.unwrap())
      .enable_pdl()(
          moe_gather_kernel,
          (const __nv_bfloat16*)p.data_ptr(),
          (const __nv_bfloat16*)gw.data_ptr(),
          (const int*)lid.data_ptr(),
          (const int*)pos.data_ptr(),
          (const int*)counts.data_ptr(),
          (uint8_t*)xt.data_ptr(),
          (int*)rrow.data_ptr(),
          t,
          (int*)offsets.data_ptr(),
          (int4*)tiles.data_ptr(),
          (int*)ntiles.data_ptr(),
          (int*)rows.data_ptr());
}
void fused(
    TensorView w13,
    TensorView w2,
    TensorView xt,
    TensorView inter,
    TensorView y,
    TensorView tiles,
    TensorView ntiles,
    TensorView gs13,
    TensorView gs2,
    TensorView counter,
    TensorView done,
    int64_t smem) {
  using namespace host;
  auto R = SymbolicSize{"rows"}, N = SymbolicSize{"tiles"}, D = SymbolicSize{"done"};
  auto NA = SymbolicSize{"bank_a"}, NB = SymbolicSize{"bank_b"};
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({NA}).with_dtype<uint8_t>().with_device(dev).verify(w13);
  TensorMatcher({NB}).with_dtype<uint8_t>().with_device(dev).verify(w2);
  TensorMatcher({R, 4096}).with_dtype<bf16_t>().with_device(dev).verify(xt).verify(inter).verify(y);
  TensorMatcher({N, 4}).with_dtype<int32_t>().with_device(dev).verify(tiles);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(dev).verify(ntiles).verify(counter);
  TensorMatcher({MSP_NL}).with_dtype<fp32_t>().with_device(dev).verify(gs13).verify(gs2);
  TensorMatcher({D}).with_dtype<int32_t>().with_device(dev).verify(done);
  CHECK_HOST(NA.unwrap() == MSP_NL * 512 * UNIT_BYTES && NB.unwrap() == MSP_NL * 256 * UNIT_BYTES)
      << "bank not in this module's layout (" << MSP_SCALE_BITS << "-bit block scales)";
  const int* tl = (const int*)tiles.data_ptr();
  const int* nt = (const int*)ntiles.data_ptr();
  int* ctr = (int*)counter.data_ptr();
  FusedArgs fa;
  fa.g1 = make_args(w13.data_ptr(), xt.data_ptr(), tl, nt, (const float*)gs13.data_ptr(), inter.data_ptr(), 64, ctr);
  fa.g2 = make_args(w2.data_ptr(), inter.data_ptr(), tl, nt, (const float*)gs2.data_ptr(), y.data_ptr(), 32, ctr);
  fa.done = (int*)done.data_ptr();
  const auto device = dev.unwrap();
  LaunchKernel(runtime::get_sm_count(device.device_id), MOE_FUSED_THREADS, device, (size_t)smem)
      .enable_pdl()(moe_fused_persistent, fa);
}
void combine(TensorView y, TensorView rrow, TensorView lid, TensorView topw, TensorView pw, TensorView out) {
  using namespace host;
  auto T = SymbolicSize{"tokens"}, R = SymbolicSize{"rows"};
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({R, 4096}).with_dtype<bf16_t>().with_device(dev).verify(y);
  TensorMatcher({T, 8}).with_dtype<int32_t>().with_device(dev).verify(rrow).verify(lid);
  TensorMatcher({T, 8}).with_dtype<fp32_t>().with_device(dev).verify(topw);
  TensorMatcher({4096}).with_dtype<bf16_t>().with_device(dev).verify(pw);
  TensorMatcher({T, 4096}).with_dtype<bf16_t>().with_device(dev).verify(out);
  LaunchKernel((int)T.unwrap(), 256, dev.unwrap())
      .enable_pdl()(
          moe_combine_kernel,
          (const __nv_bfloat16*)y.data_ptr(),
          (const int*)rrow.data_ptr(),
          (const int*)lid.data_ptr(),
          (const float*)topw.data_ptr(),
          (const __nv_bfloat16*)pw.data_ptr(),
          (__nv_bfloat16*)out.data_ptr());
}

}  // namespace sglang::msp_moe
