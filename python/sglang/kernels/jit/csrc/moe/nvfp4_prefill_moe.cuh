// NVFP4 x BF16 routed experts for large prefill batches on Hopper: the grouped expert GEMMs of the Muse Spark prefill
// layer (32 local experts per rank, H = I = 4096, top-8 routing), four launches on one stream (each may use PDL):
//   route_count  topk ids -> local expert id and row position of every route, routes per local expert
//   gather_plan  each token's row into its routes' token tiles (optional pre-expert RMSNorm); block 0 writes the plan
//   fused        one persistent CTA per SM: gate/up GEMM with SiLU into inter, then down GEMM into y; a producer
//                thread fills a shared-memory ring, two consumer warpgroups decode the NVFP4 weights in registers
//   combine      per token: the local routes' y rows through the post-expert RMSNorm, times routing weights, summed
// Weights: uint8 [32][N / 128][64][4608], per (128-row n-tile, 64-element k-stage) 4096 code bytes (B8b layout) and
// 512 E4M3 block-scale bytes; w13 interleaves gate and up rows in groups of 8.
//
// Derived from vjeux/okc-2026 (commit f35a41e, Apache-2.0), with changes by the Open Kernel Challenge team pegasus1134.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// MOE_FAST_SCALE 1 (default): E4M3 block scales decode with one byte permute, exact only for positive normal scale
// bytes (0x08..0x7E); other weights need -DMOE_FAST_SCALE=0 (cvt-based decode).
#ifndef MOE_FAST_SCALE
#define MOE_FAST_SCALE 1
#endif
#define PFX_DEVI __device__ __forceinline__

namespace muse_pfx {

constexpr int KS = 64;                                // k-stages of 64 elements (K = 4096)
constexpr int WBLK = 4608;                            // bytes per (n-tile, k-stage) weight block
constexpr int SLOT = 43008;                           // ring slot: kps k-stages of tokens and weights, any width
constexpr int NSLOT = 4;                              // ring slots
constexpr int STG_BYTES = 45056;                      // epilogue staging buffer
constexpr int FUSED_THREADS = 384;                    // producer warpgroup + two consumer warpgroups
constexpr int FUSED_SMEM = 227 * 1024;                // dynamic shared memory of the fused kernel
constexpr int PADFILL_PARTS = 8;                      // pad-row zero-fill blocks per expert in the gather grid
constexpr unsigned long long HANG_NS = 500000000ull;  // a down-GEMM item waiting this long for its tile traps
static_assert(1023 + 1024 + NSLOT * SLOT + STG_BYTES <= FUSED_SMEM, "fused kernel shared memory");

// PDL: let the successor launch, then wait for the predecessor before touching global memory (no-ops without PDL)
PFX_DEVI void pdl_enter() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
PFX_DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
PFX_DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
// 4 consecutive BF16 norm weights (8-byte aligned) -> 1 + w in fp32
PFX_DEVI float4 g1p4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
}
// the same 4 weights as given (an effective norm weight)
PFX_DEVI float4 g0p4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
PFX_DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
PFX_DEVI void mbar_arrive(uint32_t bar) {
  [[maybe_unused]] uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}
PFX_DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// L2 prefetch of a weight block one stage ahead of its bulk load
PFX_DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
PFX_DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
// shared -> global bulk copy (async proxy), tracked per thread with bulk groups
PFX_DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}
PFX_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
PFX_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
PFX_DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
PFX_DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
// SwiGLU's x * sigmoid(x) as 0.5 x (1 + tanh(x / 2)): one MUFU op instead of exp + reciprocal
PFX_DEVI float silu_fast(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * x * (1.f + t);
}
// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B)
PFX_DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;            // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;  // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;            // SWIZZLE_128B
  return d;
}

// wgmma m64nNk16 (bf16 x bf16 -> fp32), A from registers; operands: d[0 .. N/2), 4 A registers, B descriptor, scale_d
template <int N>
PFX_DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
#define PFX_P(i) ", %" #i
#define PFX_P10(t) PFX_P(t##0) PFX_P(t##1) PFX_P(t##2) PFX_P(t##3) PFX_P(t##4) PFX_P(t##5) PFX_P(t##6) \
  PFX_P(t##7) PFX_P(t##8) PFX_P(t##9)
#define PFX_D10 "%0" PFX_P(1) PFX_P(2) PFX_P(3) PFX_P(4) PFX_P(5) PFX_P(6) PFX_P(7) PFX_P(8) PFX_P(9)
#define PFX_D16 PFX_D10 PFX_P(10) PFX_P(11) PFX_P(12) PFX_P(13) PFX_P(14) PFX_P(15)
#define PFX_D60 PFX_D10 PFX_P10(1) PFX_P10(2) PFX_P10(3) PFX_P10(4) PFX_P10(5)
#define PFX_D90 PFX_D60 PFX_P10(6) PFX_P10(7) PFX_P10(8)
#define PFX_F(i) "+f"(d[i])
#define PFX_F8(i) PFX_F(i), PFX_F(i + 1), PFX_F(i + 2), PFX_F(i + 3), PFX_F(i + 4), PFX_F(i + 5), PFX_F(i + 6), \
  PFX_F(i + 7)
#define PFX_F16(i) PFX_F8(i), PFX_F8(i + 8)
#define PFX_C16 PFX_F16(0)
#define PFX_C32 PFX_C16, PFX_F16(16)
#define PFX_C64 PFX_C32, PFX_F16(32), PFX_F16(48)
#define PFX_C80 PFX_C64, PFX_F16(64)
#define PFX_C96 PFX_C80, PFX_F16(80)
#define PFX_C128 PFX_C96, PFX_F16(96), PFX_F16(112)
#define PFX_WGMMA(N, DL, CL, A, DS, SC)                                                                       \
  template <>                                                                                                 \
  PFX_DEVI void wgmma_rs<N>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {           \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #SC ", 0;\nwgmma.mma_async.sync.aligned.m64n" #N        \
                 "k16.f32.bf16.bf16 {" DL "}, {" A "}, %" #DS ", p, 1, 1, 0;\n}\n"                             \
                 : CL                                                                                         \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));                      \
  }
PFX_WGMMA(32, PFX_D16, PFX_C16, "%16, %17, %18, %19", 20, 21)
PFX_WGMMA(64, PFX_D10 PFX_P10(1) PFX_P10(2) PFX_P(30) PFX_P(31), PFX_C32, "%32, %33, %34, %35", 36, 37)
PFX_WGMMA(128, PFX_D60 PFX_P(60) PFX_P(61) PFX_P(62) PFX_P(63), PFX_C64, "%64, %65, %66, %67", 68, 69)
PFX_WGMMA(160, PFX_D60 PFX_P10(6) PFX_P10(7), PFX_C80, "%80, %81, %82, %83", 84, 85)
PFX_WGMMA(192, PFX_D90 PFX_P(90) PFX_P(91) PFX_P(92) PFX_P(93) PFX_P(94) PFX_P(95), PFX_C96, "%96, %97, %98, %99",
          100, 101)
PFX_WGMMA(256, PFX_D90 PFX_P10(9) PFX_P10(10) PFX_P10(11) PFX_P(120) PFX_P(121) PFX_P(122) PFX_P(123) PFX_P(124)
                   PFX_P(125) PFX_P(126) PFX_P(127),
          PFX_C128, "%128, %129, %130, %131", 132, 133)
#undef PFX_WGMMA
#undef PFX_C128
#undef PFX_C96
#undef PFX_C80
#undef PFX_C64
#undef PFX_C32
#undef PFX_C16
#undef PFX_F16
#undef PFX_F8
#undef PFX_F
#undef PFX_D90
#undef PFX_D60
#undef PFX_D16
#undef PFX_D10
#undef PFX_P10
#undef PFX_P

PFX_DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
PFX_DEVI __nv_bfloat162 u32_bf162(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
#if !MOE_FAST_SCALE
// two E4M3 block scales (low byte: row g, high byte: row g + 8) -> bf16x2 of scale * 2^119: exact for every e4m3
// value via f16, then the exponent rebiased by 112 + 119
PFX_DEVI uint32_t scale_pair(uint32_t s2) {
  uint32_t h2;
  asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));
  return ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
}
#endif
// The scale pair of one k16 step from the word holding two steps' pairs (hi: bytes 2,3). MOE_FAST_SCALE: a normal E4M3
// byte b gives the bf16 bits of value * 2^119 as (b << 4) + 0x7780 (one byte permute, one IMAD; m16 opaque).
PFX_DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
#if MOE_FAST_SCALE
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
#else
  return scale_pair((w >> (16 * hi)) & 0xFFFF);
#endif
}
PFX_DEVI uint32_t opaque_zero() {
  uint32_t z;
  asm volatile("mov.u32 %0, 0;" : "=r"(z));
  return z;
}
// 8 E2M1 codes (one word of the B8b layout) -> the 4 bf16x2 A-fragment registers of one k16 step, times the scales.
// With u = rotl(q, 10) and M = 0x81C081C0: r0 = (q ^ q * 256) & M, r1 = (q * 16) & M, r2 = u & M, r3 = (u * 16) & M;
// a half holds sign << 15 | magnitude << 6, the bf16 bits of e2m1 * 2^-126, times scale * 2^119 (the epilogue's
// gscale * 128 restores 2^7). m16, m256 = m16 * m16: opaque multipliers (IMAD); m64 unused.
PFX_DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t m256 = m16 * m16;
  const uint32_t u = __funnelshift_l(q, q, 10);
  const uint32_t r0 = (q ^ (q * m256)) & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = u & M;
  const uint32_t r3 = (u * m16) & M;
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}

struct Args {
  const uint8_t* wrep;  // [32][NT][KS][WBLK]
  const uint8_t* xt;    // GEMM input in tile layout (bytes; a tile starting at row r0 is at r0 * 8192)
  const int4* tiles;    // (expert, row0, width, real rows)
  const int* ntiles;    // device scalar
  const float* gscale;  // [32]
  uint8_t* out;         // GEMM1: inter, tile layout; GEMM2: y, row-major bf16 [rows, 4096]
  int NT;               // weight n-tiles of 128 rows: 64 (w13), 32 (w2)
  int smem_bytes;
  int* counter;           // work counter (zeroed before the launch)
  int flags;              // bit 8: fine remainder tiles; bits 0 and 1 are experiments and must be 0
  uint32_t mul16, mul64;  // 16 and 64 from the host (opaque: multiplies stay IMAD)
};

// k-blocks per ring stage by token-tile width (a stage must fit a ring slot and kps must divide 64)
PFX_DEVI int kps_for(int n) { return n >= 160 ? 1 : (n <= 32 ? 4 : 2); }
static_assert(4 * (32 * 128 + WBLK) <= SLOT && 2 * (128 * 128 + WBLK) <= SLOT && 256 * 128 + WBLK <= SLOT, "ring slot");

// Copy-out queue in shared memory: pubq = base + 256, 8 entries of 32 bytes {dst, done, kind, bytes or tokens};
// base + 240 = jobs published (st.release by consumer thread 0; -(count + 1) at exit), base + 244 = consumer
// thread 0's own count, base + 248 = jobs whose staging the publisher has read.
PFX_DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount, int row0 = 0,
                          int nreal = 0) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;  // base + 244
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  reinterpret_cast<volatile int*>(e)[6] = row0;
  reinterpret_cast<volatile int*>(e)[7] = nreal;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}
// consumer thread 0: wait until the publisher has read every queued staging buffer
PFX_DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// One work item (token tile x weight n-tile) on the consumer warpgroups (threads 128..383): the k loop over the ring
// slots, then the epilogue. GEMM1 (GATED): rows g / g + 8 of each 16-row slice are gate / up, silu(gate) * up stored
// transposed in tile layout; GEMM2: acc * cs -> rows of y. The publisher warp copies out and publishes `done`.
template <int N>
PFX_DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                            int e, int row0, int ntile, bool GATED, int* done = nullptr,
                            unsigned long long* t_mid = nullptr, volatile long long* pubq = nullptr, int nreal = 256) {
  // small tiles: opaque (host) multipliers keep the shifts as IMAD
  const uint32_t zz_ = N <= 64 ? opaque_zero() : 0u;
  const uint32_t m16 = N <= 64 ? p.mul16 : 16u + zz_;
  const uint32_t m64 = N <= 64 ? p.mul64 : 64u + zz_;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? 4 : 2);
  constexpr int XB = N * 128;  // X bytes per k-stage
  const int ctid = threadIdx.x - 128;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2;
  // tiles up to 128 tokens: one commit group per k-stage (4 x k16), overlapped with the next stage's conversions;
  // groups alternate between 2 accumulator sets (4 for 32-token tiles), summed before the epilogue
  constexpr bool GROUP4 = N <= 128;
  constexpr int NACC = GROUP4 ? (N <= 32 ? 4 : 2) : 1;
  float acc[128];
  float acc2[128];             // only the first N/2 are live (and only when NACC > 1)
  float acc3[128], acc4[128];  // NACC == 4 only
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;
  uint32_t afrag[GROUP4 ? 8 : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  // packed weights/scales are loaded one k-block ahead, across stage boundaries too
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
        nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);
      }
      // the k-block's X tile sits kk * XB bytes into the slot: its descriptor is the slot's plus kk * XB / 16
      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_rs<N>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                               : ((kk & 1) ? acc2 : acc),
                      afrag[(kk & 1) * 4 + j], desc + 2 * j, 1);
        wg_commit();
        wg_wait<1>();
        // the previous stage's MMAs are complete after the first wait of this stage: hand its slot back early
        if (kk == 0 && prev >= 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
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
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * NSLOT + 8 * prev);  // every lane arrives (count 32 per warp): its own reads are ordered first
  if (t_mid) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *t_mid = t;
  }
  if constexpr (NACC > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
  }
  // ---- epilogue through the dedicated staging buffer ----
  const float cs = p.gscale[e] * 128.f;
  if (pubq && ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);  // previous item's copy-out is done with the staging buffer
  if (GATED) {
    const int q = wg * 4 + w;
    // stmatrix.trans: an 8-token group's accumulator fragment is an 8x8 matrix [row g][token]; stored transposed, each
    // token's 8 rows (16 bytes) land in its tile-layout chunk
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);
        const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                   "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    if (pubq) {  // the publisher warp copies the tile out, then publishes `done`
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar_sync(1, 256);
      if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
    } else {
      named_bar_sync(1, 256);
      uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
      const uint4* src = reinterpret_cast<const uint4*>(stg);
      for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
      if (done) {
        __threadfence();
        named_bar_sync(1, 256);
        if (ctid == 0) atomicAdd(done, 1);
      }
    }
  } else {
    // halves of up to 128 tokens through the 128-row staging buffer: half 1 (tiles over 128 rows) holds N - 128 rows
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, 256);  // (half 0 was copied out by the consumers themselves)
      // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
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
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                     "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
      }
      constexpr int ntok = 8 * NJ;
      // the last half goes to the publisher warp (overlapping the next item); a first half is copied by the consumers
      // (the second half needs the staging buffer)
      if (pubq && half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, 256);
        if (ctid == 0)
          enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1, ntok, row0, nreal);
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

// ---- both expert GEMMs in one persistent launch (GEMM2 items wait for their token tile's 64 GEMM1 n-tiles) ----
struct FusedArgs {
  Args g1, g2;              // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)
  int* done;                // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before the launch)
  unsigned long long* dbg;  // optional per-item timeline [item][start ns, end ns, smid | mid << 16, cta]
  int flags;                // bit 8: fine remainder tiles (FINE instantiation); bits 0, 1: experiments (0)
  int* cit;                 // (unused; keeps the layout)
  int* qctl;
  int* tok_left;
  int* cq;
  const int* row_tok;
  const int* rrow;
  const int* lid;
  const float* topw;
  const __nv_bfloat16* pw;
  __nv_bfloat16* out;
  int T;
  int sx_mode;  // 0: wait for the predecessor (PDL) at the start (1: unused here)
};

// FINE (= flags bit 8 = the plan's fine flag): remainder tiles of 160 and 192 rows exist (else 32, 64, 128, 256)
template <int FINE>
__global__ void __launch_bounds__(FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {
  if (fa.sx_mode) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  else pdl_enter();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);  // full[NSLOT], empty[NSLOT], item full[2], item empty[2]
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
    if (threadIdx.x == 0) {  // producer: items from the global counter, their stages into the ring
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
        if (second) {  // the tile's 64 GEMM1 n-tiles first (bounded: trap after HANG_NS without them)
          const int need = fa.g1.NT;
          int v;
          unsigned long long t0 = 0;
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
            if (v >= need) break;
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (t0 == 0) t0 = now;
            else if (now - t0 > HANG_NS) asm volatile("trap;");
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_for(n);
        const uint32_t xb = n * 128;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        // L2 prefetch one stage ahead (the item's first stage: a head start while the previous item finishes)
        for (int j = 0; j < 1 && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
        for (int it = 0; it < KS / kps; ++it) {
          if (it + 1 < KS / kps) prefetch_l2(wsrc + (size_t)(it + 1) * kps * WBLK, kps * WBLK);
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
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
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      // publisher warp: copies each staged epilogue tile out and frees the staging buffer once read; for GEMM1 tiles it
      // waits for the writes, then a GPU-scope release of the tile's done counter (acquired by other CTAs' producers)
      const int lane = threadIdx.x - 32;
      const uint32_t stg_s = smem_u32(stg);
      int seen = 0;
      while (true) {
        int r = 0;
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);  // one value for the warp (a later lane may see a newer count)
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          volatile long long* e = pubq + 4 * (seen & 7);
          uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
          int* d = reinterpret_cast<int*>(e[1]);
          const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy
            if (lane == 0) {
              bulk_s2g(dst, stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {  // 256-byte token rows (272-byte staging pitch), 16 bytes per lane
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) =
                  *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          }
          __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          if (lane == 0) {
            if (d) {
              if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              atomicAdd(d, 1);
            }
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
      mbar_arrive(ibar + 16 + 8 * k);  // every reader arrives: each orders its own read
      if (item >= nitems) {
        if (threadIdx.x == 128) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
        }
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      unsigned long long t_start = 0;
      if (fa.dbg && threadIdx.x == 128) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));
      const bool first = item < n1;
      const Args& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      int* dn = first ? fa.done + tile : nullptr;
      unsigned long long t_mid = 0;
      unsigned long long* tm = (fa.dbg && threadIdx.x == 128) ? &t_mid : nullptr;
      switch (ti.z) {
        case 32: consumer_item<32>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 64: consumer_item<64>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 128: consumer_item<128>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 160:
          if constexpr (FINE != 0)
            consumer_item<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          break;
        case 192:
          if constexpr (FINE != 0)
            consumer_item<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          break;
        default: consumer_item<256>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
      }
      if (fa.dbg && threadIdx.x == 128) {
        unsigned long long t_end;
        unsigned int smid;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        fa.dbg[(size_t)item * 4 + 0] = t_start;
        fa.dbg[(size_t)item * 4 + 1] = t_end;
        fa.dbg[(size_t)item * 4 + 2] = smid | ((unsigned long long)(t_mid - t_start) << 16);
        fa.dbg[(size_t)item * 4 + 3] = blockIdx.x;
      }
    }
    // (sx_mode 1: finish only after the predecessor; the consumer warps wait, converged, after their last item)
    if (fa.sx_mode) asm volatile("griddepcontrol.wait;" ::: "memory");
  }
}

// ---- tile plan: per-expert tiles of 256 rows plus remainder tile(s) ----
// plan order word: bits 0..7 tile order (0 expert order, 1 biggest first, 2 big first with the small tiles spread
// between), bit 8 fine remainder tiles.
PFX_DEVI int fine_of(int o) { return (o >> 8) & 1; }
// an expert's remainder tile: 32 or 64 rows when they fit, else 128 / 256 (fine: rounded up to 32 within 128..256)
PFX_DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (!fine) return r <= 128 ? 128 : 256;
  if (r <= 128) return 128;
  if (r <= 160) return 160;
  if (r <= 192) return 192;
  return 256;
}
// an expert's remainder rows as one or two tiles: without fine widths, 129..192 rows become 128 + 32/64
PFX_DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
  if (!fine && r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128, 0);
  } else {
    na = rem_tile(r, fine);
    nb = 0;
  }
}
// one warp, lane e = local expert e: row offsets, rows per expert, tile count and tile list (expert, row0, width, real
// rows); each expert's rows stay contiguous in tile-row order
PFX_DEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
                        int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {
  const int fine = fine_of(order);
  order &= 255;
  const int c = counts[e];
  const int full = c >> 8, r = c & 255;
  int nr, nb;  // remainder tile widths (nb: second remainder tile or 0)
  rem_tiles(r, fine, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
  // size classes, widest first: 256, 224, 192, 160, 128, 96 ("big"), 64, 32 ("small")
  // cnt: [0] rows, [1 + k] tiles of class k (k = 0..7), [9] tiles
  int cnt[10];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 8; ++k) cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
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
  for (int k = 0; k < 10; ++k) tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
  const int r0 = incl[0] - rows;
  offsets[e] = r0;
  rows_per_expert[e] = rows;
  if (e == 31) *ntiles = tot[9];
  if (order == 0) {
    const int t0 = incl[9] - nt;
    for (int i = 0; i < full; ++i) tiles[t0 + i] = make_int4(e, r0 + 256 * i, 256, 256);
    if (nr) tiles[t0 + full] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
    if (nb) tiles[t0 + full + 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
    return;
  }
  // class bases in widest-first order; big ranks k (classes 0..5), small ranks j (classes 6, 7)
  int cbase[8];
  {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { cbase[k] = (k == 6) ? 0 : acc; acc = (k == 5) ? 0 : acc + tot[1 + k]; }
  }
  const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6], S = tot[7] + tot[8];
  auto pos_big = [&](int k) -> int {
    if (order == 1 || B == 0) return k;
    return k + min(S, (4 * k * S) / (5 * B));
  };
  auto pos_small = [&](int j) -> int {
    if (order == 1) return B + j;
    if (B == 0) return j;
    const int lim = (4 * S) / 5;
    const int bb = j < lim ? (5 * B * (j + 1) + 4 * S - 1) / (4 * S) : B;
    return j + bb;
  };
  // class 0 (256): this expert's full tiles and a 256-row remainder, at in-class ranks incl - cnt ..
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i) tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k) tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, 32, r);
  // a split remainder's second tile (32 or 64 rows; the first one, 128 rows, was placed above)
  if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}

// ---- gather: each token's row into its local routes' tile slots (one 256-thread block per token) ----
// xt tile layout: 64 stage blocks of width * 128 B per tile, 128B-swizzled 16-byte chunks; pad rows are zero-filled
// (blocks T .. T + 255), rrow[t * 8 + k] = row or -1. NORM: pre-expert RMSNorm (eps 1e-5, weight 1 + gw). PLAN:
// block 0 also writes the plan.
template <bool PLAN, bool NORM = true>
__global__ void __launch_bounds__(256, 1) moe_gather_kernel(
    const __nv_bfloat16* __restrict__ p, const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid,
    const int* __restrict__ pos, const int* __restrict__ offsets_in, const int* __restrict__ counts,
    uint8_t* __restrict__ xt, int* __restrict__ rrow, int T, int* __restrict__ offsets_out, int4* __restrict__ tiles,
    int* __restrict__ ntiles, int* __restrict__ rows_out, int order) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int fine = fine_of(order);
  __shared__ float red[8];
  __shared__ int off_s[32];
  const int* offsets = offsets_in;
  if constexpr (PLAN) {
    if (tid < 32) {
      const int c = counts[tid];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, fine, nr, nb);
      const int rows = full * 256 + nr + nb;
      int v = rows;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int a2 = __shfl_up_sync(0xffffffffu, v, o);
        if (tid >= o) v += a2;
      }
      off_s[tid] = v - rows;
      if (blockIdx.x == 0) plan_warp(counts, offsets_out, tiles, ntiles, rows_out, order, tid);
    }
    offsets = off_s;
  }
  if (tok >= T) {
    if constexpr (PLAN) __syncthreads();
    // pad-row zero fill: block (T + e * PARTS + part) zeroes part of expert e's pad rows
    const int idx = tok - T, e = idx / PADFILL_PARTS, part = idx % PADFILL_PARTS;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    // remainder tile(s): pad rows [used, width) of each
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += PADFILL_PARTS) {
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  // thread handles elements [16 tid, 16 tid + 16): stage tid / 4, chunks 2 (tid % 4), 2 (tid % 4) + 1
  const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 16);
  uint4 v0 = src[0], v1 = src[1];
  // the token's routes (row base, tile rows, row in tile), worked out by 8 threads during the row load
  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  if constexpr (PLAN) __syncwarp();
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
      rem_tiles(r, fine, nr, nb);
      const int tl = ps >> 8;
      int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {  // a split remainder's second tile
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
  uint32_t outw[8];
  if constexpr (NORM) {
    float f[16];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 a = __bfloat1622float2(h0[i]), b = __bfloat1622float2(h1[i]);
      f[2 * i] = a.x; f[2 * i + 1] = a.y; f[8 + 2 * i] = b.x; f[8 + 2 * i + 1] = b.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss += f[i] * f[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float rr = rsqrtf(tot / 4096.f + 1e-5f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 gg = g1p4(gw + tid * 16 + 4 * i);
      __nv_bfloat162 a = __floats2bfloat162_rn(f[4 * i] * rr * gg.x, f[4 * i + 1] * rr * gg.y);
      __nv_bfloat162 b = __floats2bfloat162_rn(f[4 * i + 2] * rr * gg.z, f[4 * i + 3] * rr * gg.w);
      outw[2 * i] = bf162_u32(a);
      outw[2 * i + 1] = bf162_u32(b);
    }
  } else {            // rows already normalized by SGLang: the BF16 row as given
    __syncthreads();  // the route slots (threads 0..7 above) are visible to every thread
    outw[0] = v0.x; outw[1] = v0.y; outw[2] = v0.z; outw[3] = v0.w;
    outw[4] = v1.x; outw[5] = v1.y; outw[6] = v1.z; outw[7] = v1.w;
  }
  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];  // (written before the __syncthreads above)
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

// ---- combine: out[t] = sum over t's local routes of rmsnorm(y[row] * pw) * w, one 256-thread block per token ----
// PW1: weight 1 + pw (else pw), eps 1e-8; two routes' rows in flight at once, summed in route order.
// Tokens without local routes get zero rows.
template <bool PW1 = true>
__global__ void __launch_bounds__(256) moe_combine_kernel(const __nv_bfloat16* __restrict__ y,
                                                          const int* __restrict__ rrow, const int* __restrict__ lid,
                                                          const float* __restrict__ topw,
                                                          const __nv_bfloat16* __restrict__ pw,
                                                          __nv_bfloat16* __restrict__ out) {
  constexpr int GROUP = 2;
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
      const float4 q = PW1 ? g1p4(pw + tid * 16 + 4 * i) : g0p4(pw + tid * 16 + 4 * i);
      g[4 * i] = q.x; g[4 * i + 1] = q.y; g[4 * i + 2] = q.z; g[4 * i + 3] = q.w;
    }
  }
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  for (int k0 = 0; k0 < nl; k0 += GROUP) {
    float x[GROUP][16];
    float ss[GROUP];
#pragma unroll
    for (int u = 0; u < GROUP; ++u) {
      ss[u] = 0.f;
      if (k0 + u < nl) {
        const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rows[k0 + u] * 4096 + tid * 16);
        const uint4 v0 = src[0], v1 = src[1];
        const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(h0[i]), q = __bfloat1622float2(h1[i]);
          x[u][2 * i] = f.x * g[2 * i]; x[u][2 * i + 1] = f.y * g[2 * i + 1];
          x[u][8 + 2 * i] = q.x * g[8 + 2 * i]; x[u][8 + 2 * i + 1] = q.y * g[8 + 2 * i + 1];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) ss[u] += x[u][i] * x[u][i];
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) x[u][i] = 0.f;
      }
    }
#pragma unroll
    for (int u = 0; u < GROUP; ++u) {
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss[u] += __shfl_xor_sync(0xffffffffu, ss[u], o);
    }
    if (k0) __syncthreads();  // the previous group's red[] has been read
    if (lane == 0) {
#pragma unroll
      for (int u = 0; u < GROUP; ++u) red[u][warp] = ss[u];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < GROUP; ++u) {
      if (k0 + u < nl) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[u][w];
        const float sc = rsqrtf(tot / 4096.f + 1e-8f) * wts[k0 + u];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] += x[u][i] * sc;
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

// ---- route_count: local expert id and row position of every route ----
// One thread per route i = t * 8 + k: a local route (l = id - local_start in 0..31, else lid -1, pos 0) takes a rank
// from a block-local counter; thread l reserves the block's range with one atomicAdd on cnt[l] (positions
// 0 .. cnt[l] - 1, atomic order).
__global__ void __launch_bounds__(256) moe_route_count_kernel(const int* __restrict__ ids, int local_start, int n,
                                                              int* __restrict__ lid, int* __restrict__ pos,
                                                              int* __restrict__ cnt) {
  pdl_enter();
  __shared__ int s_cnt[32], s_base[32];
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
  __syncthreads();
  int loc = -1, rank = 0;
  if (i < n) {
    const unsigned l = (unsigned)ids[i] - (unsigned)local_start;  // (unsigned: wraps for ids below local_start)
    if (l < 32u) {
      loc = (int)l;
      rank = atomicAdd(&s_cnt[l], 1);
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int c = s_cnt[threadIdx.x];
    s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
  }
  __syncthreads();
  if (i < n) {
    lid[i] = loc;
    pos[i] = loc >= 0 ? s_base[loc] + rank : 0;
  }
}

}  // namespace muse_pfx
#undef PFX_DEVI

// ---- host side ----
// Buffers for T tokens (int32 unless noted): xt, inter and y take routed_rows(T, num_routes) rows (num_routes = sum of
// cnt after route_count). The caller zeroes cnt [32] and counter [1 + max_tiles(T)] before route_count.
namespace sglang {

namespace muse_pfx_host {

using tvm::ffi::TensorView;

constexpr int64_t kHidden = 4096;
constexpr int64_t kMaxTokens = int64_t{1} << 26;  // keeps every row, tile and item index of the kernels in int range

inline int64_t max_tiles(int64_t T) { return T * 8 / 32 + 64; }  // tile-list capacity
// Rows of xt, inter and y for `routes` local routes (the sum of cnt): each expert pads its last tiles by < 256 rows.
inline int64_t routed_rows(int64_t T, int64_t routes) {
  host::RuntimeCheck(routes >= 0 && routes <= T * 8, "num_routes ", routes, " out of range for ", T, " tokens");
  return routes + 32 * 256;
}

// device, contiguity, size (at least numel elements) and alignment
inline void check_buf(const TensorView& t, const char* name, int64_t numel, int align, DLDevice dev) {
  host::RuntimeCheck(t.device().device_type == kDLCUDA && t.device().device_id == dev.device_id, name,
                     " must be on the same CUDA device as the other tensors");
  host::RuntimeCheck(t.IsContiguous(), name, " must be contiguous");
  host::RuntimeCheck(t.numel() >= numel, name, " needs at least ", numel, " elements, has ", t.numel());
  host::RuntimeCheck(reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0, name, " must be ", align, "-byte aligned");
}
template <typename T>
inline void check(const TensorView& t, const char* name, int64_t numel, int align, DLDevice dev) {
  host::RuntimeCheck(host::is_type<T>(t.dtype()), name, ": unexpected dtype ", t.dtype());
  check_buf(t, name, numel, align, dev);
}
// repacked expert weights: any 1-byte dtype, exactly `bytes` elements
inline void check_weights(const TensorView& t, const char* name, int64_t bytes, DLDevice dev) {
  host::RuntimeCheck(t.dtype().bits == 8 && t.dtype().lanes == 1, name, " must have a 1-byte dtype");
  host::RuntimeCheck(t.numel() == bytes, name, " must hold ", bytes, " bytes (the kernel's weight layout)");
  check_buf(t, name, bytes, 16, dev);
}
// [rows, cols] exactly
template <typename T>
inline void check2(const TensorView& t, const char* name, int64_t rows, int64_t cols, int align, DLDevice dev) {
  host::RuntimeCheck(t.ndim() == 2 && t.size(0) == rows && t.size(1) == cols, name, " must be [", rows, ", ", cols,
                     "]");
  check<T>(t, name, rows * cols, align, dev);
}
// the token count: t->size(0) of a 2-D tensor, or T itself when t is null
inline int64_t tokens(const TensorView* t, const char* name, int64_t T = 0) {
  if (t != nullptr) {
    host::RuntimeCheck(t->ndim() == 2, name, " must be 2-D");
    T = t->size(0);
  }
  host::RuntimeCheck(T >= 0 && T <= kMaxTokens, "token count ", T, " out of range");
  return T;
}

}  // namespace muse_pfx_host

// topk_ids [T, 8] int32 (distinct global ids), local experts local_start .. + 31 -> lid [T, 8] (local id or -1), pos
// [T, 8] (row within the expert, 0 if not local), cnt [32] += routes per expert (zeroed by the caller).
void nvfp4_prefill_moe_route_count(tvm::ffi::TensorView topk_ids, tvm::ffi::TensorView lid, tvm::ffi::TensorView pos,
                                   tvm::ffi::TensorView cnt, int64_t local_start, bool pdl) {
  using namespace muse_pfx_host;
  const DLDevice dev = topk_ids.device();
  const int64_t T = tokens(&topk_ids, "topk_ids");
  check2<int32_t>(topk_ids, "topk_ids", T, 8, 4, dev);
  check2<int32_t>(lid, "lid", T, 8, 4, dev);
  check2<int32_t>(pos, "pos", T, 8, 4, dev);
  check<int32_t>(cnt, "cnt", 32, 4, dev);
  host::RuntimeCheck(local_start >= 0 && local_start <= INT32_MAX - 32, "local_start out of range");
  if (T == 0) return;
  const int n = (int)(T * 8);
  host::LaunchKernel(dim3((unsigned)((n + 255) / 256)), dim3(256), dev)
      .enable_pdl(pdl)(muse_pfx::moe_route_count_kernel, static_cast<const int*>(topk_ids.data_ptr()),
                       (int)local_start, n, static_cast<int*>(lid.data_ptr()), static_cast<int*>(pos.data_ptr()),
                       static_cast<int*>(cnt.data_ptr()));
}

// x [T, 4096] bf16 -> xt (tile layout), rrow [T, 8] (route rows in xt / y, -1 if not local) and the plan:
// offsets [32], rows [32], tiles [>= max_tiles(T), 4], ntiles [1]. normalize: pre-expert RMSNorm, 1 + norm_w, eps 1e-5.
// tile_order: 0 expert order, 1 biggest first, 2 big first with small ones between. fine must match the fused launch's.
void nvfp4_prefill_moe_gather_plan(tvm::ffi::TensorView x, tvm::ffi::TensorView norm_w, tvm::ffi::TensorView lid,
                                   tvm::ffi::TensorView pos, tvm::ffi::TensorView cnt, tvm::ffi::TensorView xt,
                                   tvm::ffi::TensorView rrow, tvm::ffi::TensorView offsets, tvm::ffi::TensorView rows,
                                   tvm::ffi::TensorView tiles, tvm::ffi::TensorView ntiles, int64_t num_routes,
                                   int64_t tile_order, bool fine, bool normalize, bool pdl) {
  using namespace muse_pfx_host;
  const DLDevice dev = x.device();
  const int64_t T = tokens(&x, "x");
  check2<bf16_t>(x, "x", T, kHidden, 16, dev);
  if (normalize) check<bf16_t>(norm_w, "norm_w", kHidden, 8, dev);
  check2<int32_t>(lid, "lid", T, 8, 4, dev);
  check2<int32_t>(pos, "pos", T, 8, 4, dev);
  check<int32_t>(cnt, "cnt", 32, 4, dev);
  check<bf16_t>(xt, "xt", routed_rows(T, num_routes) * kHidden, 16, dev);
  check2<int32_t>(rrow, "rrow", T, 8, 4, dev);
  check<int32_t>(offsets, "offsets", 32, 4, dev);
  check<int32_t>(rows, "rows", 32, 4, dev);
  check<int32_t>(tiles, "tiles", max_tiles(T) * 4, 16, dev);
  check<int32_t>(ntiles, "ntiles", 1, 4, dev);
  host::RuntimeCheck(tile_order >= 0 && tile_order <= 2, "tile_order must be 0, 1 or 2");
  if (T == 0) return;
  const int order = (int)tile_order | (fine ? 1 << 8 : 0);
  auto* kernel = normalize ? muse_pfx::moe_gather_kernel<true, true> : muse_pfx::moe_gather_kernel<true, false>;
  host::LaunchKernel(dim3((unsigned)(T + 32 * muse_pfx::PADFILL_PARTS)), dim3(256), dev)
      .enable_pdl(pdl)(kernel, static_cast<const __nv_bfloat16*>(x.data_ptr()),
                       static_cast<const __nv_bfloat16*>(normalize ? norm_w.data_ptr() : nullptr),
                       static_cast<const int*>(lid.data_ptr()), static_cast<const int*>(pos.data_ptr()),
                       static_cast<const int*>(nullptr), static_cast<const int*>(cnt.data_ptr()),
                       static_cast<uint8_t*>(xt.data_ptr()), static_cast<int*>(rrow.data_ptr()), (int)T,
                       static_cast<int*>(offsets.data_ptr()), static_cast<int4*>(tiles.data_ptr()),
                       static_cast<int*>(ntiles.data_ptr()), static_cast<int*>(rows.data_ptr()), order);
}

// Both expert GEMMs over the plan: w13 / w2 ([32][64][64][4608] / [32][32][64][4608] bytes), gs13 / gs2 [32] f32,
// xt -> inter (scratch) -> y (row-major, rows from rrow). counter [1 + max_tiles(T)] int32, zero at launch: work
// counter + per-tile GEMM1 counts. num_ctas: grid size (0 = one per SM); fine: as given to gather_plan.
void nvfp4_prefill_moe_fused(tvm::ffi::TensorView w13, tvm::ffi::TensorView w2, tvm::ffi::TensorView gs13,
                             tvm::ffi::TensorView gs2, tvm::ffi::TensorView xt, tvm::ffi::TensorView inter,
                             tvm::ffi::TensorView y, tvm::ffi::TensorView tiles, tvm::ffi::TensorView ntiles,
                             tvm::ffi::TensorView counter, int64_t num_tokens, int64_t num_routes, bool fine,
                             int64_t num_ctas, bool pdl) {
  using namespace muse_pfx_host;
  const DLDevice dev = xt.device();
  const int64_t T = tokens(nullptr, "num_tokens", num_tokens);
  check_weights(w13, "w13", 32LL * 64 * muse_pfx::KS * muse_pfx::WBLK, dev);
  check_weights(w2, "w2", 32LL * 32 * muse_pfx::KS * muse_pfx::WBLK, dev);
  check<float>(gs13, "gs13", 32, 4, dev);
  check<float>(gs2, "gs2", 32, 4, dev);
  const int64_t R = routed_rows(T, num_routes);
  check<bf16_t>(xt, "xt", R * kHidden, 16, dev);
  check<bf16_t>(inter, "inter", R * kHidden, 16, dev);
  check<bf16_t>(y, "y", R * kHidden, 16, dev);
  check<int32_t>(tiles, "tiles", max_tiles(T) * 4, 16, dev);
  check<int32_t>(ntiles, "ntiles", 1, 4, dev);
  check<int32_t>(counter, "counter", 1 + max_tiles(T), 4, dev);
  host::RuntimeCheck(num_ctas >= 0 && num_ctas <= 65535, "num_ctas out of range");
  if (T == 0) return;
  int cur = -1;
  host::RuntimeDeviceCheck(cudaGetDevice(&cur));
  host::RuntimeCheck(cur == dev.device_id, "the current CUDA device must be the tensors' device");
  static int nsm[64] = {};
  host::RuntimeCheck(cur >= 0 && cur < 64, "device id out of range");
  if (nsm[cur] == 0) {  // once per device: dynamic shared memory limit and SM count
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(muse_pfx::moe_fused_persistent<0>,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize, muse_pfx::FUSED_SMEM));
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(muse_pfx::moe_fused_persistent<1>,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize, muse_pfx::FUSED_SMEM));
    int sms = 0;
    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, cur));
    nsm[cur] = sms;
  }
  auto args = [&](const TensorView& w, const TensorView& in, const TensorView& gs, const TensorView& out, int NT) {
    muse_pfx::Args a;
    a.wrep = static_cast<const uint8_t*>(w.data_ptr());
    a.xt = static_cast<const uint8_t*>(in.data_ptr());
    a.tiles = static_cast<const int4*>(tiles.data_ptr());
    a.ntiles = static_cast<const int*>(ntiles.data_ptr());
    a.gscale = static_cast<const float*>(gs.data_ptr());
    a.out = static_cast<uint8_t*>(out.data_ptr());
    a.NT = NT;
    a.smem_bytes = muse_pfx::FUSED_SMEM;
    a.counter = static_cast<int*>(counter.data_ptr());
    a.flags = fine ? 1 << 8 : 0;
    a.mul16 = 16u;
    a.mul64 = 64u;
    return a;
  };
  muse_pfx::FusedArgs fa = {};
  fa.g1 = args(w13, xt, gs13, inter, 64);
  fa.g2 = args(w2, inter, gs2, y, 32);
  fa.done = static_cast<int*>(counter.data_ptr()) + 1;
  fa.flags = fine ? 1 << 8 : 0;
  fa.T = (int)T;
  fa.sx_mode = 0;
  const unsigned grid = (unsigned)(num_ctas > 0 ? num_ctas : nsm[cur]);
  host::LaunchKernel(dim3(grid), dim3(muse_pfx::FUSED_THREADS), dev, muse_pfx::FUSED_SMEM)
      .enable_pdl(pdl)(fine ? muse_pfx::moe_fused_persistent<1> : muse_pfx::moe_fused_persistent<0>, fa);
}

// out [T, 4096] bf16 = sum over each token's local routes of rmsnorm(y[rrow] * weight, eps 1e-8) * topw (this rank's
// partial output; zero rows for tokens without local routes). norm_w [4096] bf16, as 1 + w (plus_one) or as given.
void nvfp4_prefill_moe_combine(tvm::ffi::TensorView y, tvm::ffi::TensorView rrow, tvm::ffi::TensorView lid,
                               tvm::ffi::TensorView topw, tvm::ffi::TensorView norm_w, tvm::ffi::TensorView out,
                               int64_t num_routes, bool plus_one, bool pdl) {
  using namespace muse_pfx_host;
  const DLDevice dev = out.device();
  const int64_t T = tokens(&out, "out");
  check2<bf16_t>(out, "out", T, kHidden, 16, dev);
  check<bf16_t>(y, "y", routed_rows(T, num_routes) * kHidden, 16, dev);
  check2<int32_t>(rrow, "rrow", T, 8, 4, dev);
  check2<int32_t>(lid, "lid", T, 8, 4, dev);
  check2<float>(topw, "topw", T, 8, 4, dev);
  check<bf16_t>(norm_w, "norm_w", kHidden, 8, dev);
  if (T == 0) return;
  host::LaunchKernel(dim3((unsigned)T), dim3(256), dev)
      .enable_pdl(pdl)(plus_one ? muse_pfx::moe_combine_kernel<true> : muse_pfx::moe_combine_kernel<false>,
                       static_cast<const __nv_bfloat16*>(y.data_ptr()), static_cast<const int*>(rrow.data_ptr()),
                       static_cast<const int*>(lid.data_ptr()), static_cast<const float*>(topw.data_ptr()),
                       static_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
                       static_cast<__nv_bfloat16*>(out.data_ptr()));
}

}  // namespace sglang
