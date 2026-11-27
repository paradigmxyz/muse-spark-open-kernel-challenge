// SPDX-License-Identifier: Apache-2.0
// 2026 Tyler Corbett

// Fused NVFP4 expert GEMMs for prefill sizes, on the stage-block layout of
// okc_moe_repack.py (the layout the decode kernel reads).
//
// Two launches per call, one per projection:
//   phase 1: z[pos] = bf16(silu(g) * u), [g | u] = bf16(bf16(W13 . x[token(pos)]) * gs1)
//   phase 2: out[route(pos)] = bf16(bf16(W2 . z[pos]) * gs2)
// pos is a route's index in expert-major sorted order (order[pos] = route,
// offs[e] = end of expert e). Rounding points are those of the decode kernel
// and the stock Marlin path: FP32 accumulation over all of K, round to BF16,
// BF16 multiply by the expert's global scale.
//
// Work: a tile is one 512-channel block of one expert for kTok consecutive
// routes of that expert (all 32 stages of 128 k, no split K). Tiles are
// numbered expert-major, then block, then token tile, and CTAs take them in a
// fixed stride, so the CTAs running at one time share an expert's weights and
// activation rows in L2. A weight producer warp copies each stage's
// 36,864-byte block with one bulk async copy; an activation producer warp
// gathers the tile's rows (128 k per stage) with cp.async into the 8x8 core
// matrix order wgmma reads. Sixteen consumer warps decode their 32 channels
// to BF16 registers and run wgmma m64nNk16 with the weights as register A.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {

namespace okc_moe_prefill_rp {

constexpr int kExperts = 32;
constexpr int kHidden = 4096;
constexpr int kInter = 4096;
constexpr int kConsumerWarps = 16;
#ifndef OKC_PF_SW
#define OKC_PF_SW 1  // wide tiles: 128B-swizzled activation boxes (0: 16-byte boxes)
#endif
#ifndef OKC_PF_KB
#define OKC_PF_KB 8  // k tiles per decode / wgmma batch in the wide loop (0: double-buffered wait-1 loop)
#endif
#ifndef OKC_PF_PIN
#define OKC_PF_PIN 0  // accumulator pins in the wide loop (experiment)
#endif
#ifndef OKC_PF_DBG
#define OKC_PF_DBG 0
#endif
#ifndef OKC_PF_TN
#define OKC_PF_TN 1  // wide tiles may issue wgmma at N = the tile's used routes rounded up to 16 (Params::fit)
#endif
#ifndef OKC_PF_EPV
#define OKC_PF_EPV 1  // wide epilogue: stage each warp's 8-token tile in shared memory, store 16 B per lane
#endif
#ifndef OKC_PF_PAD
#define OKC_PF_PAD 0  // diagnostic: extra warps that exit at once
#endif
#ifndef OKC_PF_SYM
#define OKC_PF_SYM 0  // wide phase-1 epilogue: both warpgroups finish half the token groups (needs EPV)
#endif
#ifndef OKC_PF_EVF
#define OKC_PF_EVF 0  // weight stage copies carry an L2 evict_first policy
#endif
#if OKC_PF_SYM && !OKC_PF_EPV
#error "OKC_PF_SYM needs OKC_PF_EPV"
#endif
constexpr int kThreads = (kConsumerWarps + 2 + OKC_PF_PAD) * 32;  // 576: consumers, weight producer, activation producer
constexpr int kKts = 8;
constexpr int kStageK = kKts * 16;  // 128
constexpr int kStages = 4;
constexpr int kUnitStages = 32;     // K = 4096 for both projections
constexpr int kStageWeightBytes = 36864;
constexpr int kCodeBytes = 32768;
constexpr int kFullArrivals = 2;  // weight and activation expect_tx arrivals

template <int NT>
struct Cfg {
  static constexpr int kTok = NT * 8;
  static constexpr int kNg = NT;                              // 8-token groups
  static constexpr int kActBytes = (kStageK / 8) * kNg * 128;  // core matrix (kc, ng) at (kc * kNg + ng) * 128
  static constexpr int kStageBytes = kStageWeightBytes + kActBytes;
  static constexpr int kXchgT = NT >= 2 ? NT / 2 : 1;          // token groups exchanged per round
  static constexpr int kXchgBytes = (kConsumerWarps / 2) * kXchgT * 4 * 32 * 4;
};

struct Params {
  CUtensorMap src_map;      // src rows, box 8 k x kTok rows, no swizzle
  const uint32_t* w;        // [E][blocks * 32][9216] stage blocks
  const uint16_t* gs;       // [E] bf16 bits
  const __nv_bfloat16* src; // [rows][4096] in sorted order: phase 1 gathered x, phase 2 z
  const int32_t* order;     // [rows] route of sorted position
  const int32_t* offs;      // [E] end of expert e in sorted order
  __nv_bfloat16* dst;       // phase 1: z [rows][4096]; phase 2: out [M * 8][4096]
  int32_t* ctl;             // error word
  int mode;                 // 0 full; 1 copies only; 3 compute only (no copies);
                            // 6 weight copies only; 7 activation copies only
  int fit;                  // wide tiles: 1 fits wgmma N to each tile's used routes, 0 always uses 128
};

template <int NT>
struct Shared {
  alignas(128) uint8_t stage[kStages][Cfg<NT>::kStageBytes];
  alignas(16) uint8_t xchg[Cfg<NT>::kXchgBytes];
  alignas(8) uint64_t full[kStages];
  alignas(8) uint64_t empty[kStages];
  int base[kExperts + 1];  // first tile of expert e
  int start[kExperts];     // first sorted position of expert e
  int ntt[kExperts];       // token tiles of expert e
};

// ---------------------------------------------------------------- PTX helpers
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void fail(int32_t* ctl, int code) {
  atomicExch(ctl, code);
  __threadfence_system();
  __trap();
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity, int32_t* ctl) {
  const uint32_t addr = smem_u32(bar);
  const long long start = clock64();
  while (true) {
    uint32_t done;
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(addr), "r"(parity)
        : "memory");
    if (done) return;
    if (clock64() - start > 8000000000LL) fail(ctl, 1);
  }
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
// Weight stage copy. Stage blocks are read once per tile, so with OKC_PF_EVF they go to L2 as evict_first
// and leave room for the activation rows the other tiles reuse. A cache hint only: same bytes land.
__device__ __forceinline__ void bulk_w(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
#if OKC_PF_EVF
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
      : "memory");
#else
  bulk_g2s(dst, src, bytes, bar);
#endif
}
// 2D tensor copy of box (8 k, kTok rows) at (k, row); rows past the end read as zero.
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int k, int row, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          smem_u32(dst)),
      "l"(map), "r"(k), "r"(row), "r"(smem_u32(bar))
      : "memory");
}

__device__ __forceinline__ void consumer_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kConsumerWarps * 32) : "memory");
}

// SiLU(x) * y, same instruction sequence as the decode kernel.
__device__ __forceinline__ float silu_mul(float x, float y) {
  float t, e, d, q, r;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(x), "f"(d));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(y), "f"(q));
  return r;
}

// Code word to four bf16x2 A registers of E2M1 * 2^-126 times the bf16 scales.
__device__ __forceinline__ void rp_decode(uint32_t w, uint32_t s, uint32_t* a) {
  constexpr uint32_t kT = 0x81C081C0u;
  const uint32_t r0 = (w << 2) & kT;
  const uint32_t r1 = (w << 6) & kT;
  const uint32_t r2 = __funnelshift_l(w, w, 12) & kT;
  const uint32_t r3 = __umulhi(w & 0x40004000u, 1u << 24) + (w & 0x81808180u);
  const nv_bfloat162 sv = *reinterpret_cast<const nv_bfloat162*>(&s);
  const nv_bfloat162 s0 = __low2bfloat162(sv);
  const nv_bfloat162 s1 = __high2bfloat162(sv);
  nv_bfloat162 f[4];
  f[0] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&r0), s0);
  f[1] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&r1), s1);
  f[2] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&r2), s0);
  f[3] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&r3), s1);
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = *reinterpret_cast<uint32_t*>(&f[i]);
}

// Scale bytes (row g, row g + 8) of k tile 2v + hb to bf16x2 E4M3 * 2^7.
__device__ __forceinline__ uint32_t rp_scale(uint32_t x, int hb) {
  constexpr uint32_t kBias = (112u << 7) | (112u << 23);
  return hb == 0 ? (x & 0x00FF00FFu) * 16u + kBias : __umulhi(x & 0xFF00FF00u, 1u << 28) + kBias;
}

// Shared-memory matrix descriptor, no swizzle.
__device__ __forceinline__ uint64_t wg_desc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (static_cast<uint64_t>(lbo >> 4) << 16) |
         (static_cast<uint64_t>(sbo >> 4) << 32);
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

template <int NT>
__device__ __forceinline__ void pin_acc(float (&acc)[2][NT][4]) {
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int c = 0; c < 4; ++c) asm volatile("" : "+f"(acc[j][t][c])::"memory");
}

template <int NT>
__device__ __forceinline__ void wg_mma(float (&d)[NT][4], const uint32_t* a, uint64_t desc);

template <>
__device__ __forceinline__ void wg_mma<4>(float (&d)[4][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
        "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <>
__device__ __forceinline__ void wg_mma<8>(float (&d)[8][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
        "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
        "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
        "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// d[0 .. NT) += A * B on the first 8 NT routes at desc. The wgmma accumulator of n = 8 NT is the first
// NT column groups of the n = 128 one, so the groups past it keep their zeros.
template <int NT>
__device__ __forceinline__ void mma_w(float (&d)[16][4], const uint32_t* a, uint64_t desc);

template <>
__device__ __forceinline__ void mma_w<2>(float (&d)[16][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, "
      "{%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
        "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <>
__device__ __forceinline__ void mma_w<4>(float (&d)[16][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
        "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <>
__device__ __forceinline__ void mma_w<6>(float (&d)[16][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23}, "
      "{%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
        "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
        "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <>
__device__ __forceinline__ void mma_w<8>(float (&d)[16][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
        "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
        "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
        "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <>
__device__ __forceinline__ void mma_w<10>(float (&d)[16][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39}, "
      "{%40,%41,%42,%43}, %44, 1, 1, 1, 0;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
        "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
        "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
        "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
        "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]),
        "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <>
__device__ __forceinline__ void mma_w<12>(float (&d)[16][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, "
      "{%48,%49,%50,%51}, %52, 1, 1, 1, 0;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
        "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
        "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
        "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
        "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]),
        "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
        "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]),
        "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <>
__device__ __forceinline__ void mma_w<14>(float (&d)[16][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55}, "
      "{%56,%57,%58,%59}, %60, 1, 1, 1, 0;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
        "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
        "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
        "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
        "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]),
        "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
        "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]),
        "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
        "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]),
        "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// ---------------------------------------------------------------- tiles
template <int PHASE>
constexpr int blocks() {
  return PHASE == 1 ? 16 : 8;
}

struct Tile {
  int e, nb, pos0;  // expert, channel block, first sorted position of the token tile
};

// Tile i: expert-major, then channel block, then token tile.
template <int NT, int PHASE>
__device__ __forceinline__ Tile tile_of(const Shared<NT>& sh, int i) {
  int e = 0;
  while (sh.base[e + 1] <= i) ++e;
  const int local = i - sh.base[e];
  const int ntt = sh.ntt[e];
  Tile t;
  t.e = e;
  t.nb = local / ntt;
  t.pos0 = sh.start[e] + (local % ntt) * Cfg<NT>::kTok;
  return t;
}

// ---------------------------------------------------------------- producers
template <int NT, int PHASE>
__device__ void weight_producer(const Params& p, Shared<NT>& sh, int total) {
  const int lane = threadIdx.x & 31;
  uint32_t it = 0;
  for (int i = blockIdx.x; i < total; i += gridDim.x) {
    const Tile t = tile_of<NT, PHASE>(sh, i);
    const uint32_t* blk = p.w + (static_cast<size_t>(t.e) * blocks<PHASE>() + t.nb) * kUnitStages * (kStageWeightBytes / 4);
    for (int st = 0; st < kUnitStages; ++st, ++it) {
      const int slot = it % kStages;
      if (lane == 0) {
        mbar_wait(&sh.empty[slot], ((it / kStages) & 1) ^ 1, p.ctl);
        if (p.mode == 3 || p.mode == 7) {
          mbar_arrive(&sh.full[slot]);
        } else {
          mbar_arrive_tx(&sh.full[slot], kStageWeightBytes);
          bulk_w(sh.stage[slot], blk + static_cast<size_t>(st) * (kStageWeightBytes / 4), kStageWeightBytes,
                   &sh.full[slot]);
        }
      }
      __syncwarp();
    }
  }
}

// Activation producer: one thread copies each stage's kTok rows x 128 k as
// 16 tensor copies of 8 k each, which land in the core matrix order wgmma reads.
template <int NT, int PHASE>
__device__ void act_producer(const Params& p, Shared<NT>& sh, int total) {
  constexpr int kNg = Cfg<NT>::kNg;
  if ((threadIdx.x & 31) != 0) return;
  uint32_t it = 0;
  for (int i = blockIdx.x; i < total; i += gridDim.x) {
    const Tile t = tile_of<NT, PHASE>(sh, i);
    for (int st = 0; st < kUnitStages; ++st, ++it) {
      const int slot = it % kStages;
      mbar_wait(&sh.empty[slot], ((it / kStages) & 1) ^ 1, p.ctl);
      if (p.mode == 3 || p.mode == 6) {
        mbar_arrive(&sh.full[slot]);
        continue;
      }
      mbar_arrive_tx(&sh.full[slot], Cfg<NT>::kActBytes);
      uint8_t* act = sh.stage[slot] + kStageWeightBytes;
#pragma unroll
      for (int part = 0; part < kStageK / 8; ++part)
        tma_2d(act + part * kNg * 128, &p.src_map, st * kStageK + part * 8, t.pos0, &sh.full[slot]);
    }
  }
}

// ---------------------------------------------------------------- consumers
template <int NT, int PHASE>
__device__ void consumers(const Params& p, Shared<NT>& sh, int total) {
  constexpr int kNg = Cfg<NT>::kNg;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, tq = lane & 3;
  const int strip = warp >> 1, jh = warp & 1;
  uint32_t it = 0;
  for (int i = blockIdx.x; i < total; i += gridDim.x) {
    const Tile t = tile_of<NT, PHASE>(sh, i);
    float acc[2][NT][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int u = 0; u < NT; ++u)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][u][c] = 0.f;

    uint32_t aw[2][2][4];
    int prev_slot = -1;
    for (int st = 0; st < kUnitStages; ++st, ++it) {
      const int slot = it % kStages;
      mbar_wait(&sh.full[slot], (it / kStages) & 1, p.ctl);
      if (p.mode != 1 && p.mode != 6 && p.mode != 7) {
        const uint8_t* stg = sh.stage[slot];
        const uint32_t act = smem_u32(stg + kStageWeightBytes);
        const uint2* cw2 = reinterpret_cast<const uint2*>(reinterpret_cast<const int4*>(stg) + warp * 128 + lane);
        const uint2* sw2 = reinterpret_cast<const uint2*>(stg + kCodeBytes) + (warp * 8 + g) * 4;
#pragma unroll
        for (int kt = 0; kt < kKts; ++kt) {
          const int v4 = kt >> 1, hb = kt & 1, buf = kt & 1;
          const uint2 wv = cw2[v4 * 64 + hb];
          const uint2 sv = sw2[v4];
#if OKC_PF_DBG & 1  // diagnostic: raw words as A, no decode
#pragma unroll
          for (int r = 0; r < 4; ++r) { aw[buf][0][r] = wv.x ^ r; aw[buf][1][r] = wv.y ^ r; }
#else
          rp_decode(wv.x, rp_scale(sv.x, hb), aw[buf][0]);
          rp_decode(wv.y, rp_scale(sv.y, hb), aw[buf][1]);
#endif
          const uint64_t desc = wg_desc(act + kt * 2 * kNg * 128, kNg * 128, 128);
#pragma unroll
          for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) asm volatile("" : "+r"(aw[buf][j][r])::"memory");
          pin_acc<NT>(acc);
          wg_fence();
          wg_mma<NT>(acc[0], aw[buf][0], desc);
          wg_mma<NT>(acc[1], aw[buf][1], desc);
          wg_commit();
          pin_acc<NT>(acc);
          wg_wait<1>();
          if (kt == 0 && prev_slot >= 0) {
            __syncwarp();
            if (lane == 0) mbar_arrive(&sh.empty[prev_slot]);
            prev_slot = -1;
          }
        }
        prev_slot = slot;
      } else {
        __syncwarp();
        if (lane == 0) mbar_arrive(&sh.empty[slot]);
      }
    }
    wg_wait<0>();
    if (prev_slot >= 0) {
      __syncwarp();
      if (lane == 0) mbar_arrive(&sh.empty[prev_slot]);
    }
    if (p.mode != 0) continue;

    // ------------------------------------------------ epilogue
    const int cnt = min(p.offs[t.e] - t.pos0, Cfg<NT>::kTok);
    const uint16_t gbits = p.gs[t.e];
    const nv_bfloat162 gsv = __bfloat162bfloat162(*reinterpret_cast<const __nv_bfloat16*>(&gbits));
    if (PHASE == 1) {
      constexpr int kHalf = kConsumerWarps / 2;  // warps [kHalf, 16) hold the up rows of warps [0, kHalf)
      constexpr int kX = Cfg<NT>::kXchgT;
      nv_bfloat162* xchg = reinterpret_cast<nv_bfloat162*>(sh.xchg);
#pragma unroll
      for (int r0 = 0; r0 < NT; r0 += kX) {
        consumer_sync();  // previous round's reads done
        if (warp >= kHalf) {
#pragma unroll
          for (int u = 0; u < kX; ++u)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const nv_bfloat162 lo = __hmul2(__floats2bfloat162_rn(acc[j][r0 + u][0], acc[j][r0 + u][1]), gsv);
              const nv_bfloat162 hi = __hmul2(__floats2bfloat162_rn(acc[j][r0 + u][2], acc[j][r0 + u][3]), gsv);
              xchg[(((warp - kHalf) * (kX * 4) + (u * 2 + j) * 2 + 0) * 32) + lane] = lo;
              xchg[(((warp - kHalf) * (kX * 4) + (u * 2 + j) * 2 + 1) * 32) + lane] = hi;
            }
        }
        consumer_sync();
        if (warp < kHalf) {
#pragma unroll
          for (int u = 0; u < kX; ++u)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const nv_bfloat162 gv =
                    __hmul2(__floats2bfloat162_rn(acc[j][r0 + u][2 * h], acc[j][r0 + u][2 * h + 1]), gsv);
                const nv_bfloat162 uv = xchg[((warp * (kX * 4) + (u * 2 + j) * 2 + h) * 32) + lane];
                const int ch = t.nb * 256 + strip * 64 + 16 * (2 * jh + j) + 8 * h + g;
                const int tok = (r0 + u) * 8 + 2 * tq;
                __nv_bfloat16* zrow = p.dst + static_cast<size_t>(t.pos0 + tok) * kInter + ch;
                if (tok < cnt) zrow[0] = __float2bfloat16_rn(silu_mul(__bfloat162float(gv.x), __bfloat162float(uv.x)));
                if (tok + 1 < cnt)
                  zrow[kInter] = __float2bfloat16_rn(silu_mul(__bfloat162float(gv.y), __bfloat162float(uv.y)));
              }
        }
      }
    } else {
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        const int tok = u * 8 + 2 * tq;
        const int r_a = tok < cnt ? p.order[t.pos0 + tok] : 0;
        const int r_b = tok + 1 < cnt ? p.order[t.pos0 + tok + 1] : 0;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const nv_bfloat162 v = __hmul2(__floats2bfloat162_rn(acc[j][u][2 * h], acc[j][u][2 * h + 1]), gsv);
            const int ch = t.nb * 512 + strip * 64 + 16 * (2 * jh + j) + 8 * h + g;
            if (tok < cnt) p.dst[static_cast<size_t>(r_a) * kHidden + ch] = v.x;
            if (tok + 1 < cnt) p.dst[static_cast<size_t>(r_b) * kHidden + ch] = v.y;
          }
      }
    }
  }
}

// xs[pos] = x[order[pos] / 8] for pos below the local route count; one warp per row.
__global__ void __launch_bounds__(256) okc_gather_rows_kernel(const __nv_bfloat16* x, const int32_t* order,
                                                               const int32_t* offs, __nv_bfloat16* xs) {
  const int pos = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (pos >= offs[kExperts - 1]) return;
  const int4* src = reinterpret_cast<const int4*>(x + static_cast<size_t>(order[pos] >> 3) * kHidden);
  int4* dst = reinterpret_cast<int4*>(xs + static_cast<size_t>(pos) * kHidden);
  const int lane = threadIdx.x & 31;
  int4 v[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = __ldg(src + j * 32 + lane);
#pragma unroll
  for (int j = 0; j < 16; ++j) dst[j * 32 + lane] = v[j];
}

// ---------------------------------------------------------------- route plan
// Device version of keys = where(ids < 0, 32, ids); order = stable argsort(keys); offs[e] = end of expert e.
// Bucket b is local expert b (0..31) or 32 for every other route. Two launches over chunks of kPlanChunk
// routes: per-chunk bucket counts, then a scatter that places each route at
//   (routes in lower buckets) + (same bucket in earlier chunks, warps, pieces and lanes),
// which is the stable sort's position. Integer counts only, so order and offs are a pure function of ids and
// equal torch.sort(stable=True) + searchsorted for every route of a local expert. (If ids held values above
// 31, torch would order those tail routes by value; here they keep index order. No kernel reads the tail.)
constexpr int kPlanBuckets = kExperts + 1;
constexpr int kPlanThreads = 256;
constexpr int kPlanWarps = kPlanThreads / 32;
constexpr int kPlanPerWarp = 256;  // contiguous routes per warp, in pieces of 32
constexpr int kPlanChunk = kPlanWarps * kPlanPerWarp;

__device__ __forceinline__ int plan_bucket(const int32_t* ids, int64_t rows, int64_t idx) {
  if (idx >= rows) return -1;
  const int v = ids[idx];
  return (v < 0 || v >= kExperts) ? kExperts : v;
}

__device__ __forceinline__ uint32_t lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}

// wc[b] (this warp's shared row) = routes of bucket b in the warp's 256-route range.
__device__ __forceinline__ void plan_warp_count(const int32_t* ids, int64_t rows, int64_t first, int* wc, int lane) {
  for (int b = lane; b < kPlanBuckets; b += 32) wc[b] = 0;
  __syncwarp();
  for (int piece = 0; piece < kPlanPerWarp / 32; ++piece) {
    const int key = plan_bucket(ids, rows, first + piece * 32 + lane);
    const uint32_t same = __match_any_sync(0xffffffffu, key);
    if (key >= 0 && (same & lanemask_lt()) == 0) wc[key] += __popc(same);  // lowest lane of each key
    __syncwarp();
  }
}

__global__ void __launch_bounds__(kPlanThreads) okc_plan_count_kernel(const int32_t* ids, int64_t rows,
                                                                      int32_t* counts) {
  __shared__ int wc[kPlanWarps][kPlanBuckets];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int64_t first = static_cast<int64_t>(blockIdx.x) * kPlanChunk + warp * kPlanPerWarp;
  plan_warp_count(ids, rows, first, wc[warp], lane);
  __syncthreads();
  if (threadIdx.x < kPlanBuckets) {
    int s = 0;
    for (int w = 0; w < kPlanWarps; ++w) s += wc[w][threadIdx.x];
    counts[static_cast<int64_t>(blockIdx.x) * kPlanBuckets + threadIdx.x] = s;
  }
}

__global__ void __launch_bounds__(kPlanThreads) okc_plan_scatter_kernel(const int32_t* ids, int64_t rows,
                                                                        const int32_t* counts, int chunks,
                                                                        int32_t* order, int32_t* offs) {
  __shared__ int wc[kPlanWarps][kPlanBuckets];
  __shared__ int slot[kPlanWarps][kPlanBuckets];
  __shared__ int tot[kPlanBuckets], before[kPlanBuckets], start[kPlanBuckets];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int64_t first = static_cast<int64_t>(blockIdx.x) * kPlanChunk + warp * kPlanPerWarp;
  if (threadIdx.x < kPlanBuckets) {
    int all = 0, prev = 0;
    for (int c = 0; c < chunks; ++c) {
      const int n = counts[static_cast<int64_t>(c) * kPlanBuckets + threadIdx.x];
      all += n;
      if (c < static_cast<int>(blockIdx.x)) prev += n;
    }
    tot[threadIdx.x] = all;
    before[threadIdx.x] = prev;
  }
  plan_warp_count(ids, rows, first, wc[warp], lane);
  __syncthreads();
  if (threadIdx.x == 0) {
    int s = 0;
    for (int b = 0; b < kPlanBuckets; ++b) {
      start[b] = s + before[b];
      s += tot[b];
      if (blockIdx.x == 0 && b < kExperts) offs[b] = s;  // searchsorted(sorted_keys, b + 1)
    }
  }
  __syncthreads();
  // this warp's next slot per bucket: chunk start plus the lower warps of this chunk
  for (int b = lane; b < kPlanBuckets; b += 32) {
    int s = start[b];
    for (int w = 0; w < warp; ++w) s += wc[w][b];
    slot[warp][b] = s;
  }
  __syncwarp();
  for (int piece = 0; piece < kPlanPerWarp / 32; ++piece) {
    const int64_t idx = first + piece * 32 + lane;
    const int key = plan_bucket(ids, rows, idx);
    const uint32_t same = __match_any_sync(0xffffffffu, key);
    const uint32_t lower = same & lanemask_lt();
    if (key >= 0) order[slot[warp][key] + __popc(lower)] = static_cast<int32_t>(idx);
    __syncwarp();
    if (key >= 0 && lower == 0) slot[warp][key] += __popc(same);
    __syncwarp();
  }
}

template <int NT, int PHASE>
__global__ void __launch_bounds__(kThreads, 1) okc_moe_prefill_rp_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Shared<NT>& sh = *reinterpret_cast<Shared<NT>*>(smem_raw);
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(&sh.full[s], kFullArrivals);
      mbar_init(&sh.empty[s], kConsumerWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    int b = 0, prev = 0;
    for (int e = 0; e < kExperts; ++e) {
      const int end = p.offs[e];
      const int ntt = (end - prev + Cfg<NT>::kTok - 1) / Cfg<NT>::kTok;
      sh.base[e] = b;
      sh.start[e] = prev;
      sh.ntt[e] = ntt;
      b += ntt * blocks<PHASE>();
      prev = end;
    }
    sh.base[kExperts] = b;
  }
  __syncthreads();
  const int total = sh.base[kExperts];
  if (threadIdx.x >= (kConsumerWarps + 2) * 32) return;
  if (threadIdx.x >= (kConsumerWarps + 1) * 32) {
    act_producer<NT, PHASE>(p, sh, total);
  } else if (threadIdx.x >= kConsumerWarps * 32) {
    weight_producer<NT, PHASE>(p, sh, total);
  } else {
    consumers<NT, PHASE>(p, sh, total);
  }
}

// ================================================================ wide tiles
// 256 channels (half of a stage block) x 128 routes per tile, two consumer
// warpgroups whose warps each hold 32 channels of the half, so every decoded
// A fragment feeds a 128-wide wgmma (half the decode work per FMA of the
// 512 x 64 tiles above). Phase-1 halves pair gate warps 4h..4h+3 with up warps
// 8+4h..8+4h+3 of the block (warpgroup 0 gate, 1 up); phase-2 halves are
// warps 8h..8h+7. One producer warpgroup (weight warp, activation warp, two
// that exit) gives registers to the consumers with setmaxnreg.
namespace wide {

constexpr int kTok = 128;
constexpr int kNg = kTok / 8;
constexpr int kConsWarps = 8;
constexpr int kThreads = 384;
constexpr int kWBytes = 18432;                       // 8 warps x 2 KB codes, then 8 x 256 B scales
constexpr int kWScaleOff = 16384;
constexpr int kActBytes = (kStageK / 8) * kNg * 128;  // 32 KB
constexpr int kStageBytes = kWBytes + kActBytes;     // 51,200
constexpr int kXchgBytes = 4 * 32 * 32 * 4;          // half of warpgroup 1's up values
constexpr int kProdRegs = 40;
constexpr int kConsRegs = 232;

// B descriptor of k tile kt. Swizzled: K-major 128B swizzle, rows of 128 B,
// 8-row groups 1024 B apart, k tile kt at byte 32 (kt % 4) of box kt / 4.
// Unswizzled: 8x8 core matrices, k chunk stride kNg * 128, route-group stride 128.
__device__ __forceinline__ uint64_t act_desc(uint32_t act, int kt) {
#if OKC_PF_SW
  const uint32_t addr = act + (kt >> 2) * (kActBytes / 2) + (kt & 3) * 32;
  return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
         (1ull << 62);
#else
  return wg_desc(act + kt * 2 * kNg * 128, kNg * 128, 128);
#endif
}

struct Shared {
  alignas(1024) uint8_t stage[kStages][kStageBytes];
  alignas(16) uint8_t xchg[kXchgBytes];
#if OKC_PF_EPV
  alignas(16) uint8_t ostage[kConsWarps][512];  // per consumer warp: 8 tokens x 32 channels of BF16
#endif
  alignas(8) uint64_t full[kStages];
  alignas(8) uint64_t empty[kStages];
  int base[kExperts + 1];
  int start[kExperts];
  int ntt[kExperts];
};
static_assert(sizeof(Shared) + 1024 <= 232448, "wide kernel shared memory over the H200 limit");

__device__ __forceinline__ void cons_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kConsWarps * 32) : "memory");
}

#if OKC_PF_EPV
// Writes this warp's 8-token x 32-channel BF16 tile into its staging area, token-major. v[m] holds chunk m
// (channels 8m..8m+7): lane (g, tq) has channel 8m + g at tokens 2tq and 2tq + 1, the m8n8 fragment, so
// stmatrix .trans lays each token's 8 channels out as one 16 B row. Chunk m of token t sits at chunk
// m ^ (t >> 1) of the token's 64 B, which keeps both the stmatrix and the 16 B reads free of bank conflicts.
__device__ __forceinline__ void stage_tile(uint8_t* st, const uint32_t (&v)[4], int lane) {
  const int t = lane & 7, m = lane >> 3;
  const uint32_t a = smem_u32(st + t * 64 + 16 * (m ^ (t >> 1)));
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(v[0]),
               "r"(v[1]), "r"(v[2]), "r"(v[3])
               : "memory");
  __syncwarp();
}

// Lane L's 16 B piece of the staged tile: token L / 4, chunk L % 4 (channels 8 (L % 4) .. + 7).
__device__ __forceinline__ uint4 staged_piece(const uint8_t* st, int lane) {
  const int t = lane >> 2, k = lane & 3;
  return *reinterpret_cast<const uint4*>(st + t * 64 + 16 * (k ^ (t >> 1)));
}

__device__ __forceinline__ uint32_t bf2_bits(nv_bfloat162 x) {
  return *reinterpret_cast<const uint32_t*>(&x);
}
#endif

#if OKC_PF_SYM
// Phase-1 epilogue split over both warpgroups. Warp wi of warpgroup 0 (gate) and warp wi of warpgroup 1
// (up) hold the same channels for the same 128 routes. Each round q exchanges 4 token groups each way
// through one 8 KB half of xchg: warpgroup 1 hands over up for groups 4q.., warpgroup 0 hands over gate
// for groups 8 + 4q..; then each warpgroup finishes its 4 groups. Values and rounding are those of the
// one-sided epilogue (gs multiply in BF16, silu_mul(gate, up), BF16 round), only the finishing warp moves.
constexpr int kSymHalf = 4 * 16 * 32;  // nv_bfloat162 entries per half: 4 warps x 4 groups x 2 j x 2 h x 32 lanes

template <int U0>
__device__ __forceinline__ void sym_put(nv_bfloat162* xh, const float (&acc)[2][16][4], nv_bfloat162 gsv, int wi,
                                        int lane) {
#pragma unroll
  for (int uu = 0; uu < 4; ++uu)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        xh[((wi * 16 + (uu * 2 + j) * 2 + h) * 32) + lane] =
            __hmul2(__floats2bfloat162_rn(acc[j][U0 + uu][2 * h], acc[j][U0 + uu][2 * h + 1]), gsv);
}

template <int U0, bool OWN_GATE>
__device__ __forceinline__ void sym_finish(const Params& p, const nv_bfloat162* xh, const float (&acc)[2][16][4],
                                           nv_bfloat162 gsv, uint8_t* st, int chb, int wi, int lane, int pos0,
                                           int cnt) {
#pragma unroll
  for (int uu = 0; uu < 4; ++uu) {
    uint32_t v[4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const nv_bfloat162 mine =
            __hmul2(__floats2bfloat162_rn(acc[j][U0 + uu][2 * h], acc[j][U0 + uu][2 * h + 1]), gsv);
        const nv_bfloat162 other = xh[((wi * 16 + (uu * 2 + j) * 2 + h) * 32) + lane];
        const nv_bfloat162 gv = OWN_GATE ? mine : other;
        const nv_bfloat162 uv = OWN_GATE ? other : mine;
        v[2 * j + h] = bf2_bits(__floats2bfloat162_rn(silu_mul(__bfloat162float(gv.x), __bfloat162float(uv.x)),
                                                      silu_mul(__bfloat162float(gv.y), __bfloat162float(uv.y))));
      }
    stage_tile(st, v, lane);
    const int tok = (U0 + uu) * 8 + (lane >> 2);
    if (tok < cnt) *reinterpret_cast<uint4*>(p.dst + static_cast<size_t>(pos0 + tok) * kInter + chb) = staged_piece(st, lane);
    __syncwarp();
  }
}

template <int Q>
__device__ __forceinline__ void sym_round(const Params& p, nv_bfloat162* xchg, const float (&acc)[2][16][4],
                                          nv_bfloat162 gsv, uint8_t* st, int chb, int wg, int wi, int lane,
                                          int pos0, int cnt) {
  nv_bfloat162* xa = xchg;              // up of groups 4Q.., from warpgroup 1
  nv_bfloat162* xb = xchg + kSymHalf;   // gate of groups 8 + 4Q.., from warpgroup 0
  cons_sync();                          // the previous round (or tile) is done reading xchg
  if (wg == 0) {
    sym_put<8 + 4 * Q>(xb, acc, gsv, wi, lane);
  } else {
    sym_put<4 * Q>(xa, acc, gsv, wi, lane);
  }
  cons_sync();
  if (wg == 0) {
    sym_finish<4 * Q, true>(p, xa, acc, gsv, st, chb, wi, lane, pos0, cnt);
  } else {
    sym_finish<8 + 4 * Q, false>(p, xb, acc, gsv, st, chb, wi, lane, pos0, cnt);
  }
}
#endif

// d[t][c] += A (this warp's 16 rows) * B (16 k x 128 routes at desc).
__device__ __forceinline__ void mma128(float (&d)[16][4], const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
        "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
        "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
        "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
        "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
        "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]),
        "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
        "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]),
        "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
        "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]),
        "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]),
        "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]),
        "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// d += A * B on the first 16 NQ routes at desc.
template <int NQ>
__device__ __forceinline__ void mma_nq(float (&d)[16][4], const uint32_t* a, uint64_t desc) {
  if constexpr (NQ == 8) {
    mma128(d, a, desc);
  } else {
    mma_w<2 * NQ>(d, a, desc);
  }
}

struct Tile {
  int e, nb, half, pos0;
};

// Tile i: expert-major, then (block, half), then route tile.
__device__ __forceinline__ Tile tile_of(const Shared& sh, int i) {
  int e = 0;
  while (sh.base[e + 1] <= i) ++e;
  const int local = i - sh.base[e];
  const int ntt = sh.ntt[e];
  const int unit = local / ntt;
  Tile t;
  t.e = e;
  t.nb = unit >> 1;
  t.half = unit & 1;
  t.pos0 = sh.start[e] + (local % ntt) * kTok;
  return t;
}

// One thread: the half's code and scale rows of each stage, four (phase 1)
// or two (phase 2) bulk copies into the consumer warps' order.
template <int PHASE>
__device__ void weight_producer(const Params& p, Shared& sh, int total) {
  uint32_t it = 0;
  for (int i = blockIdx.x; i < total; i += gridDim.x) {
    const Tile t = tile_of(sh, i);
    const uint8_t* blk = reinterpret_cast<const uint8_t*>(p.w) +
                         (static_cast<size_t>(t.e) * blocks<PHASE>() + t.nb) * kUnitStages * kStageWeightBytes;
    for (int st = 0; st < kUnitStages; ++st, ++it) {
      const int slot = it % kStages;
      mbar_wait(&sh.empty[slot], ((it / kStages) & 1) ^ 1, p.ctl);
      if (p.mode == 3 || p.mode == 7) {
        mbar_arrive(&sh.full[slot]);
        continue;
      }
      const uint8_t* src = blk + static_cast<size_t>(st) * kStageWeightBytes;
      uint8_t* dst = sh.stage[slot];
      mbar_arrive_tx(&sh.full[slot], kWBytes);
      if (PHASE == 1) {
        const int ga = 4 * t.half, ua = 8 + 4 * t.half;  // first gate and up warp of the half
        bulk_w(dst, src + ga * 2048, 8192, &sh.full[slot]);
        bulk_w(dst + 8192, src + ua * 2048, 8192, &sh.full[slot]);
        bulk_w(dst + kWScaleOff, src + kCodeBytes + ga * 256, 1024, &sh.full[slot]);
        bulk_w(dst + kWScaleOff + 1024, src + kCodeBytes + ua * 256, 1024, &sh.full[slot]);
      } else {
        const int wa = 8 * t.half;
        bulk_w(dst, src + wa * 2048, 16384, &sh.full[slot]);
        bulk_w(dst + kWScaleOff, src + kCodeBytes + wa * 256, 2048, &sh.full[slot]);
      }
    }
  }
}

template <int PHASE>
__device__ void act_producer(const Params& p, Shared& sh, int total) {
  uint32_t it = 0;
  for (int i = blockIdx.x; i < total; i += gridDim.x) {
    const Tile t = tile_of(sh, i);
    for (int st = 0; st < kUnitStages; ++st, ++it) {
      const int slot = it % kStages;
      mbar_wait(&sh.empty[slot], ((it / kStages) & 1) ^ 1, p.ctl);
      if (p.mode == 3 || p.mode == 6) {
        mbar_arrive(&sh.full[slot]);
        continue;
      }
      mbar_arrive_tx(&sh.full[slot], kActBytes);
      uint8_t* act = sh.stage[slot] + kWBytes;
#if OKC_PF_SW
      // two 128B-swizzled boxes of 64 k x 128 routes
      tma_2d(act, &p.src_map, st * kStageK, t.pos0, &sh.full[slot]);
      tma_2d(act + kActBytes / 2, &p.src_map, st * kStageK + 64, t.pos0, &sh.full[slot]);
#else
#pragma unroll
      for (int part = 0; part < kStageK / 8; ++part)
        tma_2d(act + part * kNg * 128, &p.src_map, st * kStageK + part * 8, t.pos0, &sh.full[slot]);
#endif
    }
  }
}

#if OKC_PF_KB
// One tile's 32 stages, kKb k tiles per batch: decode all of a batch's A fragments, then its
// 2 kKb wgmmas back to back, commit, wait for all. ptxas keeps wgmmas pipelined only when their
// A registers are written before the batch starts; the two warpgroups overlap one's decode with
// the other's MMAs. NQ: wgmma N = 16 NQ routes.
template <int NQ>
__device__ __forceinline__ void main_kb(const Params& p, Shared& sh, float (&acc)[2][16][4], uint32_t& it) {
  const int cw = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2;
  constexpr int kKb = OKC_PF_KB;
  for (int st = 0; st < kUnitStages; ++st, ++it) {
    const int slot = it % kStages;
    mbar_wait(&sh.full[slot], (it / kStages) & 1, p.ctl);
    if (p.mode != 1 && p.mode != 6 && p.mode != 7) {
      const uint8_t* stg = sh.stage[slot];
      const uint32_t act = smem_u32(stg + kWBytes);
      const int4* cw4 = reinterpret_cast<const int4*>(stg) + cw * 128 + lane;           // + v4 * 32
      const uint2* sw2 = reinterpret_cast<const uint2*>(stg + kWScaleOff) + (cw * 8 + g) * 4;  // + v4
#pragma unroll
      for (int k0 = 0; k0 < kKts; k0 += kKb) {
        uint32_t aw[kKb][2][4];
#pragma unroll
        for (int v = 0; v < kKb / 2; ++v) {
          const int v4 = k0 / 2 + v;
          const int4 wq = cw4[v4 * 32];
          const uint2 sv = sw2[v4];
#if OKC_PF_DBG & 1
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            aw[2 * v][0][r] = wq.x ^ r; aw[2 * v][1][r] = wq.y ^ r;
            aw[2 * v + 1][0][r] = wq.z ^ r; aw[2 * v + 1][1][r] = wq.w ^ r;
          }
#else
          const uint32_t s0 = rp_scale(sv.x, 0), s1 = rp_scale(sv.y, 0);
          const uint32_t s2 = rp_scale(sv.x, 1), s3 = rp_scale(sv.y, 1);
          rp_decode(static_cast<uint32_t>(wq.x), s0, aw[2 * v][0]);
          rp_decode(static_cast<uint32_t>(wq.y), s1, aw[2 * v][1]);
          rp_decode(static_cast<uint32_t>(wq.z), s2, aw[2 * v + 1][0]);
          rp_decode(static_cast<uint32_t>(wq.w), s3, aw[2 * v + 1][1]);
#endif
        }
        pin_acc<16>(acc);
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < kKb; ++kb) {
          const uint64_t desc = act_desc(act, k0 + kb);
#if OKC_PF_DBG & 2
          acc[0][0][0] += __int_as_float((aw[kb][0][0] ^ aw[kb][1][3] ^ static_cast<uint32_t>(desc)) & 0x3f00ffff);
#else
          mma_nq<NQ>(acc[0], aw[kb][0], desc);
          mma_nq<NQ>(acc[1], aw[kb][1], desc);
#endif
        }
        wg_commit();
        wg_wait<0>();
        pin_acc<16>(acc);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&sh.empty[slot]);
  }
}
#endif

template <int PHASE>
__device__ void consumers(const Params& p, Shared& sh, int total) {
  const int cw = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wg = cw >> 2, wi = cw & 3;
  const int g = lane >> 2, tq = lane & 3;
  uint32_t it = 0;
  for (int i = blockIdx.x; i < total; i += gridDim.x) {
    const Tile t = tile_of(sh, i);
    float acc[2][16][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int u = 0; u < 16; ++u)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][u][c] = 0.f;

#if OKC_PF_KB
#if OKC_PF_TN
    // the tile's used routes in groups of 16; full tiles take the n = 128 loop
    switch (p.fit ? (min(p.offs[t.e] - t.pos0, kTok) + 15) >> 4 : 8) {
      case 1: main_kb<1>(p, sh, acc, it); break;
      case 2: main_kb<2>(p, sh, acc, it); break;
      case 3: main_kb<3>(p, sh, acc, it); break;
      case 4: main_kb<4>(p, sh, acc, it); break;
      case 5: main_kb<5>(p, sh, acc, it); break;
      case 6: main_kb<6>(p, sh, acc, it); break;
      case 7: main_kb<7>(p, sh, acc, it); break;
      default: main_kb<8>(p, sh, acc, it); break;
    }
#else
    main_kb<8>(p, sh, acc, it);
#endif
#else
    uint32_t aw[2][2][4];
    int prev_slot = -1;
    for (int st = 0; st < kUnitStages; ++st, ++it) {
      const int slot = it % kStages;
      mbar_wait(&sh.full[slot], (it / kStages) & 1, p.ctl);
      if (p.mode != 1 && p.mode != 6 && p.mode != 7) {
        const uint8_t* stg = sh.stage[slot];
        const uint32_t act = smem_u32(stg + kWBytes);
        const uint2* cw2 = reinterpret_cast<const uint2*>(reinterpret_cast<const int4*>(stg) + cw * 128 + lane);
        const uint2* sw2 = reinterpret_cast<const uint2*>(stg + kWScaleOff) + (cw * 8 + g) * 4;
#pragma unroll
        for (int kt = 0; kt < kKts; ++kt) {
          const int v4 = kt >> 1, hb = kt & 1, buf = kt & 1;
          const uint2 wv = cw2[v4 * 64 + hb];
          const uint2 sv = sw2[v4];
#if OKC_PF_DBG & 1  // diagnostic: raw words as A, no decode
#pragma unroll
          for (int r = 0; r < 4; ++r) { aw[buf][0][r] = wv.x ^ r; aw[buf][1][r] = wv.y ^ r; }
#else
          rp_decode(wv.x, rp_scale(sv.x, hb), aw[buf][0]);
          rp_decode(wv.y, rp_scale(sv.y, hb), aw[buf][1]);
#endif
          const uint64_t desc = wg_desc(act + kt * 2 * kNg * 128, kNg * 128, 128);
#pragma unroll
          for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) asm volatile("" : "+r"(aw[buf][j][r])::"memory");
#if OKC_PF_PIN != 2
          pin_acc<16>(acc);
#endif
          wg_fence();
#if OKC_PF_DBG & 2  // diagnostic: no wgmma
          acc[0][0][0] += __int_as_float((aw[buf][0][0] ^ aw[buf][1][3] ^ static_cast<uint32_t>(desc)) & 0x3f00ffff);
#else
          mma128(acc[0], aw[buf][0], desc);
          mma128(acc[1], aw[buf][1], desc);
#endif
          wg_commit();
#if OKC_PF_PIN == 0
          pin_acc<16>(acc);
#endif
          wg_wait<1>();
#if OKC_PF_PIN == 1
          pin_acc<16>(acc);
#endif
          if (kt == 0 && prev_slot >= 0) {
            __syncwarp();
            if (lane == 0) mbar_arrive(&sh.empty[prev_slot]);
            prev_slot = -1;
          }
        }
        prev_slot = slot;
      } else {
        __syncwarp();
        if (lane == 0) mbar_arrive(&sh.empty[slot]);
      }
    }
    wg_wait<0>();
    if (prev_slot >= 0) {
      __syncwarp();
      if (lane == 0) mbar_arrive(&sh.empty[prev_slot]);
    }
#endif
    if (p.mode != 0) continue;

    // ------------------------------------------------ epilogue
    const int cnt = min(p.offs[t.e] - t.pos0, kTok);
    const uint16_t gbits = p.gs[t.e];
    const nv_bfloat162 gsv = __bfloat162bfloat162(*reinterpret_cast<const __nv_bfloat16*>(&gbits));
    if (PHASE == 1) {
      const int rw = 4 * t.half + wi;  // block warp holding this warp's gate rows
      const int strip = rw >> 1, jh = rw & 1;
      nv_bfloat162* xchg = reinterpret_cast<nv_bfloat162*>(sh.xchg);
#if OKC_PF_SYM
      static_assert(2 * kSymHalf * 4 == kXchgBytes, "SYM halves must fill xchg");
      {
        const int chb = t.nb * 256 + strip * 64 + 32 * jh + 8 * (lane & 3);
        sym_round<0>(p, xchg, acc, gsv, sh.ostage[cw], chb, wg, wi, lane, t.pos0, cnt);
        sym_round<1>(p, xchg, acc, gsv, sh.ostage[cw], chb, wg, wi, lane, t.pos0, cnt);
      }
#else
#pragma unroll
      for (int r0 = 0; r0 < 16; r0 += 8) {
        cons_sync();
        if (wg == 1) {
#pragma unroll
          for (int u = 0; u < 8; ++u)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const nv_bfloat162 lo = __hmul2(__floats2bfloat162_rn(acc[j][r0 + u][0], acc[j][r0 + u][1]), gsv);
              const nv_bfloat162 hi = __hmul2(__floats2bfloat162_rn(acc[j][r0 + u][2], acc[j][r0 + u][3]), gsv);
              xchg[((wi * 32 + (u * 2 + j) * 2 + 0) * 32) + lane] = lo;
              xchg[((wi * 32 + (u * 2 + j) * 2 + 1) * 32) + lane] = hi;
            }
        }
        cons_sync();
#if OKC_PF_EPV
        if (wg == 0) {
          uint8_t* st = sh.ostage[wi];
          const int chb = t.nb * 256 + strip * 64 + 32 * jh + 8 * (lane & 3);
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            uint32_t v[4];
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const nv_bfloat162 gv =
                    __hmul2(__floats2bfloat162_rn(acc[j][r0 + u][2 * h], acc[j][r0 + u][2 * h + 1]), gsv);
                const nv_bfloat162 uv = xchg[((wi * 32 + (u * 2 + j) * 2 + h) * 32) + lane];
                v[2 * j + h] = bf2_bits(__floats2bfloat162_rn(silu_mul(__bfloat162float(gv.x), __bfloat162float(uv.x)),
                                                              silu_mul(__bfloat162float(gv.y), __bfloat162float(uv.y))));
              }
            stage_tile(st, v, lane);
            const int tok = (r0 + u) * 8 + (lane >> 2);
            if (tok < cnt)
              *reinterpret_cast<uint4*>(p.dst + static_cast<size_t>(t.pos0 + tok) * kInter + chb) = staged_piece(st, lane);
            __syncwarp();
          }
        }
#else
        if (wg == 0) {
#pragma unroll
          for (int u = 0; u < 8; ++u)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const nv_bfloat162 gv =
                    __hmul2(__floats2bfloat162_rn(acc[j][r0 + u][2 * h], acc[j][r0 + u][2 * h + 1]), gsv);
                const nv_bfloat162 uv = xchg[((wi * 32 + (u * 2 + j) * 2 + h) * 32) + lane];
                const int ch = t.nb * 256 + strip * 64 + 16 * (2 * jh + j) + 8 * h + g;
                const int tok = (r0 + u) * 8 + 2 * tq;
                __nv_bfloat16* zrow = p.dst + static_cast<size_t>(t.pos0 + tok) * kInter + ch;
                if (tok < cnt) zrow[0] = __float2bfloat16_rn(silu_mul(__bfloat162float(gv.x), __bfloat162float(uv.x)));
                if (tok + 1 < cnt)
                  zrow[kInter] = __float2bfloat16_rn(silu_mul(__bfloat162float(gv.y), __bfloat162float(uv.y)));
              }
        }
#endif
      }
#endif  // OKC_PF_SYM
    } else {
      const int rw = 8 * t.half + cw;
      const int strip = rw >> 1, jh = rw & 1;
#if OKC_PF_EPV
      uint8_t* st = sh.ostage[cw];
      const int chb = t.nb * 512 + strip * 64 + 32 * jh + 8 * (lane & 3);
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const int tok = u * 8 + (lane >> 2);
        const int r = tok < cnt ? p.order[t.pos0 + tok] : 0;
        uint32_t v[4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h)
            v[2 * j + h] = bf2_bits(__hmul2(__floats2bfloat162_rn(acc[j][u][2 * h], acc[j][u][2 * h + 1]), gsv));
        stage_tile(st, v, lane);
        if (tok < cnt) *reinterpret_cast<uint4*>(p.dst + static_cast<size_t>(r) * kHidden + chb) = staged_piece(st, lane);
        __syncwarp();
      }
#else
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const int tok = u * 8 + 2 * tq;
        const int r_a = tok < cnt ? p.order[t.pos0 + tok] : 0;
        const int r_b = tok + 1 < cnt ? p.order[t.pos0 + tok + 1] : 0;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const nv_bfloat162 v = __hmul2(__floats2bfloat162_rn(acc[j][u][2 * h], acc[j][u][2 * h + 1]), gsv);
            const int ch = t.nb * 512 + strip * 64 + 16 * (2 * jh + j) + 8 * h + g;
            if (tok < cnt) p.dst[static_cast<size_t>(r_a) * kHidden + ch] = v.x;
            if (tok + 1 < cnt) p.dst[static_cast<size_t>(r_b) * kHidden + ch] = v.y;
          }
      }
#endif
    }
  }
}

template <int PHASE>
__global__ void __launch_bounds__(kThreads, 1) kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // the swizzled boxes need 1024-byte aligned stages; the launch adds 1024 bytes of slack
  Shared& sh = *reinterpret_cast<Shared*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(&sh.full[s], 2);
      mbar_init(&sh.empty[s], kConsWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    int b = 0, prev = 0;
    for (int e = 0; e < kExperts; ++e) {
      const int end = p.offs[e];
      const int ntt = (end - prev + kTok - 1) / kTok;
      sh.base[e] = b;
      sh.start[e] = prev;
      sh.ntt[e] = ntt;
      b += ntt * blocks<PHASE>() * 2;
      prev = end;
    }
    sh.base[kExperts] = b;
  }
  __syncthreads();
  const int total = sh.base[kExperts];
  if (threadIdx.x >= kConsWarps * 32) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProdRegs));
    const int pw = (threadIdx.x >> 5) - kConsWarps;
    if ((threadIdx.x & 31) != 0) return;
    if (pw == 0) weight_producer<PHASE>(p, sh, total);
    else if (pw == 1) act_producer<PHASE>(p, sh, total);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kConsRegs));
    consumers<PHASE>(p, sh, total);
  }
}

}  // namespace wide

}  // namespace okc_moe_prefill_rp

struct OkcMoePrefillRp {
  using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

  static EncodeFn encoder() {
    static EncodeFn fn = nullptr;
    if (fn == nullptr) {
      void* ptr = nullptr;
      cudaDriverEntryPointQueryResult q;
      host::RuntimeDeviceCheck(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000,
                                                                cudaEnableDefault, &q));
      host::RuntimeCheck(q == cudaDriverEntryPointSuccess && ptr != nullptr, "cuTensorMapEncodeTiled not found");
      fn = reinterpret_cast<EncodeFn>(ptr);
    }
    return fn;
  }

  // Rows of a [rows][4096] bf16 tensor, box of 8 columns by tok rows, no swizzle.
  static CUtensorMap row_map(const void* base, int64_t rows, int tok, bool swizzle) {
    CUtensorMap map;
    const cuuint64_t dims[2] = {4096, static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[1] = {4096 * 2};
    const cuuint32_t box[2] = {swizzle ? 64u : 8u, static_cast<cuuint32_t>(tok)};
    const cuuint32_t elem[2] = {1, 1};
    const CUresult r = encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides,
                                 box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                 swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    host::RuntimeCheck(r == CUDA_SUCCESS, "tensor map encode failed");
    return map;
  }

  static void gather(const tvm::ffi::TensorView x, const tvm::ffi::TensorView order, const tvm::ffi::TensorView offs,
                     const tvm::ffi::TensorView xs) {
    using namespace host;
    namespace k = okc_moe_prefill_rp;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, 4096}).with_dtype<bf16_t>().with_device(device).verify(x);
    auto R = SymbolicSize{"R"};
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(order);
    TensorMatcher({k::kExperts}).with_dtype<int32_t>().with_device(device).verify(offs);
    TensorMatcher({R, 4096}).with_dtype<bf16_t>().with_device(device).verify(xs);
    const int64_t rows = R.unwrap();
    if (rows == 0) return;
    LaunchKernel(dim3(static_cast<unsigned>((rows + 7) / 8)), 256, device.unwrap(), 0)(
        k::okc_gather_rows_kernel, static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const int32_t*>(order.data_ptr()), static_cast<const int32_t*>(offs.data_ptr()),
        static_cast<__nv_bfloat16*>(xs.data_ptr()));
  }

  // Route plan on the device: order (stable by local expert, other routes last) and offs, as the torch path.
  static void plan(const tvm::ffi::TensorView ids, const tvm::ffi::TensorView counts, const tvm::ffi::TensorView order,
                   const tvm::ffi::TensorView offs) {
    using namespace host;
    namespace k = okc_moe_prefill_rp;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto R = SymbolicSize{"R"};
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(order);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(counts);
    TensorMatcher({k::kExperts}).with_dtype<int32_t>().with_device(device).verify(offs);
    const int64_t rows = R.unwrap();
    const int64_t chunks = (rows + k::kPlanChunk - 1) / k::kPlanChunk;
    RuntimeCheck(rows > 0 && rows < (int64_t{1} << 31), "plan needs 1 .. 2^31 - 1 routes");
    RuntimeCheck(counts.size(0) >= chunks * k::kPlanBuckets, "counts workspace too small");
    const DLDevice dev = device.unwrap();
    const auto* ip = static_cast<const int32_t*>(ids.data_ptr());
    auto* cp = static_cast<int32_t*>(counts.data_ptr());
    LaunchKernel(dim3(static_cast<unsigned>(chunks)), k::kPlanThreads, dev, 0)(k::okc_plan_count_kernel, ip, rows, cp);
    LaunchKernel(dim3(static_cast<unsigned>(chunks)), k::kPlanThreads, dev, 0)(
        k::okc_plan_scatter_kernel, ip, rows, static_cast<const int32_t*>(cp), static_cast<int>(chunks),
        static_cast<int32_t*>(order.data_ptr()), static_cast<int32_t*>(offs.data_ptr()));
  }

  template <int NT, int PHASE>
  static void launch(const okc_moe_prefill_rp::Params& params, int grid, DLDevice device) {
    namespace k = okc_moe_prefill_rp;
    const size_t smem = sizeof(k::Shared<NT>);
    static bool attr_set = false;
    if (!attr_set) {
      host::RuntimeDeviceCheck(cudaFuncSetAttribute(
          k::okc_moe_prefill_rp_kernel<NT, PHASE>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
      attr_set = true;
    }
    host::LaunchKernel(dim3(static_cast<unsigned>(grid)), k::kThreads, device, smem)(
        k::okc_moe_prefill_rp_kernel<NT, PHASE>, params);
  }

  template <int PHASE>
  static void launch_wide(const okc_moe_prefill_rp::Params& params, int grid, DLDevice device) {
    namespace k = okc_moe_prefill_rp::wide;
    const size_t smem = sizeof(k::Shared) + 1024;
    static bool attr_set = false;
    if (!attr_set) {
      host::RuntimeDeviceCheck(cudaFuncSetAttribute(k::kernel<PHASE>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(smem)));
      attr_set = true;
    }
    host::LaunchKernel(dim3(static_cast<unsigned>(grid)), k::kThreads, device, smem)(k::kernel<PHASE>, params);
  }

  static void
  run(const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView gs,
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView order,
      const tvm::ffi::TensorView offs,
      const tvm::ffi::TensorView dst,
      const tvm::ffi::TensorView ctl,
      int64_t phase,
      int64_t nt,
      int64_t grid,
      int64_t mode) {
    using namespace host;
    namespace k = okc_moe_prefill_rp;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    RuntimeCheck(phase == 1 || phase == 2, "phase must be 1 or 2");
    TensorMatcher({k::kExperts, (phase == 1 ? 16 : 8) * k::kUnitStages, k::kStageWeightBytes / 4})
        .with_dtype<int32_t>().with_device(device).verify(w);
    TensorMatcher({k::kExperts}).with_device(device).verify(gs);
    TensorMatcher({-1, 4096}).with_dtype<bf16_t>().with_device(device).verify(src);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(order);
    TensorMatcher({k::kExperts}).with_dtype<int32_t>().with_device(device).verify(offs);
    TensorMatcher({-1, 4096}).with_dtype<bf16_t>().with_device(device).verify(dst);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(ctl);
    RuntimeCheck(grid >= 1, "grid must be positive");
    RuntimeCheck(src.size(0) >= 1, "src must have rows");
    const auto params = k::Params{
        .src_map = row_map(src.data_ptr(), src.size(0), static_cast<int>(nt) * 8, nt == 16 && OKC_PF_SW),
        .w = static_cast<const uint32_t*>(w.data_ptr()),
        .gs = static_cast<const uint16_t*>(gs.data_ptr()),
        .src = static_cast<const __nv_bfloat16*>(src.data_ptr()),
        .order = static_cast<const int32_t*>(order.data_ptr()),
        .offs = static_cast<const int32_t*>(offs.data_ptr()),
        .dst = static_cast<__nv_bfloat16*>(dst.data_ptr()),
        .ctl = static_cast<int32_t*>(ctl.data_ptr()),
        .mode = static_cast<int>(mode & 255),
        .fit = static_cast<int>((mode >> 8) & 1),
    };
    const int g = static_cast<int>(grid);
    const DLDevice dev = device.unwrap();
    if (nt == 16) {
      phase == 1 ? launch_wide<1>(params, g, dev) : launch_wide<2>(params, g, dev);
    } else if (nt == 8) {
      phase == 1 ? launch<8, 1>(params, g, dev) : launch<8, 2>(params, g, dev);
    } else if (nt == 4) {
      phase == 1 ? launch<4, 1>(params, g, dev) : launch<4, 2>(params, g, dev);
    } else {
      RuntimeCheck(false, "nt must be 4, 8 or 16");
    }
  }
};

}  // namespace sglang
