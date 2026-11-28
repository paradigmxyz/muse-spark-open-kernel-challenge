// Grouped NVFP4 x BF16 expert GEMMs of one EP rank's local Muse Spark experts on SM90 (row path).
//
// Rounding: the weight operand is Marlin's own (code * 2^-126 times the block scale * 2^7, exact in
// BF16 for positive-normal block scales), products accumulate in FP32, and every output is rounded
// as Marlin's epilogue rounds it: BF16 of the FP32 sum, then a BF16 multiply by the processed global
// scale. The SiLU-and-mul runs the instructions of stock's activation kernel. Each 4096-term dot
// product sums in stock Marlin's order for one block's slice: an even and an odd chain of k16 steps,
// each ascending in k, joined by one FP32 add. It does not depend on the launch: every output is one
// route's dot product inside one CTA (Marlin also splits a slice across blocks when its grid asks).
// Built with NVFP4_EXPERTS_ONE_CHAIN=1 (the op's form for large calls), each dot product instead sums
// in one chain of k16 steps ascending in k (mma.sync: four chains joined (0 + 1) + (2 + 3)): the same
// products in another order, with 256-route tiles.
//
// The weight bank holds, per expert and 128-row chunk, kKSteps runs of kChunkBytes: kChunkCodes
// packed E2M1 codes, then 512 bytes of E4M3 block scales (the packing is in muse_spark_nvfp4_moe.py).
// w13 rows are gate and up interleaved per 8 rows, so one thread holds a feature's gate and up.

#pragma once

#include <sgl_kernel/utils.cuh>

#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/arch/mma_sm90_gmma_ext.hpp>

#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <utility>

namespace sglang::nvfp4_experts {

inline constexpr int kHidden = 4096;                       // K of both GEMMs and the width of every row
inline constexpr int kKSteps = kHidden / 64;               // 64-wide k steps
inline constexpr int kChunkCodes = 128 * 32;               // packed E2M1 bytes of a 128-row chunk per k step
inline constexpr int kChunkBytes = kChunkCodes + 128 * 4;  // + its E4M3 block scales
inline constexpr int kTopK = 8;

#if NVFP4_EXPERTS_ONE_CHAIN
// Tile classes: routes per n-tile (wgmma N), widest first; at most 128 FP32 accumulator registers
// bound the widths.
inline constexpr int kNumClasses = 13;
__host__ __device__ constexpr int cls_bn(int k) {
  constexpr int widths[kNumClasses] = {256, 224, 192, 160, 128, 112, 96, 80, 64, 48, 32, 16, 8};
  return widths[k];
}
__host__ __device__ constexpr int cls_mt(int k) {
  return cls_bn(k) >= 32 && cls_bn(k) <= 128 ? 2 : 1;
}
// 64-wide k steps per ring stage: narrow classes carry 2 or 4 per stage so per-group costs fall.
__host__ __device__ constexpr int cls_sps(int k) {
  return cls_bn(k) <= 16 ? 4 : cls_bn(k) <= 64 ? 2 : 1;
}
inline constexpr int kClassFull = 0;  // the 256-route class
#else
// Tile classes: routes per n-tile (wgmma N), widest first; two accumulator sets (the even and
// odd chains) of at most 64 FP32 registers each bound the widths.
inline constexpr int kNumClasses = 9;
__host__ __device__ constexpr int cls_bn(int k) {
  constexpr int widths[kNumClasses] = {128, 112, 96, 80, 64, 48, 32, 16, 8};
  return widths[k];
}
__host__ __device__ constexpr int cls_mt(int k) {
  return cls_bn(k) >= 32 && cls_bn(k) <= 64 ? 2 : 1;
}
// 64-wide k steps per ring stage: mma.sync classes carry 4 per stage so per-group costs fall; wgmma
// classes carry 1, since two accumulator sets leave no registers for two k steps of weight fragments.
__host__ __device__ constexpr int cls_sps(int k) {
  return cls_bn(k) <= 16 ? 4 : 1;
}
inline constexpr int kClassFull = 0;  // the widest (128-route) class
#endif
inline constexpr int kClassBn8 = kNumClasses - 1;
// Classes up to this width multiply with mma.sync: a wgmma's fixed cost does not shrink with N.
inline constexpr int kSyncMaxBn = 16;

// plan[k]: n-tiles of class k; plan[kPlanFirst + k]: its first tile; plan[kPlanWork], plan[kPlanWork + 1]:
// the w13 and w2 GEMMs' unit counters, zeroed with the plan by the route kernel.
inline constexpr int kPlanFirst = 16;
inline constexpr int kPlanWords = 2 * kPlanFirst;
inline constexpr int kPlanWork = kPlanFirst - 2;
#if NVFP4_EXPERTS_ONE_CHAIN
static_assert(kNumClasses <= kPlanWork && cls_bn(kClassFull) == 256, "tile classes");

inline constexpr int kStageBytes = 37 * 1024;  // >= SPS * (BN * 128 + MT * kChunkBytes) of every class
#else
static_assert(kNumClasses <= kPlanWork && cls_bn(kClassFull) == 128, "tile classes");

inline constexpr int kStageBytes = 26 * 1024;  // >= SPS * (BN * 128 + MT * kChunkBytes) of every class
#endif
inline constexpr int kQueueSlots = 4;
inline constexpr int kQueueReaders = 10;  // 8 consumer warps + 2 drain warps
inline constexpr int kGemmThreads = 384;
inline constexpr int kStagesW13 = 5;
inline constexpr int kStagesW2 = 4;

// BN8 half claims (bn8_plan_halves): half h is consumer warpgroup h's 64 weight rows over all
// k steps. Its stage holds kHalfSteps k steps' activation tiles, then its codes (16 of a k
// step's 36 bank rows, from row 16 h) and its scales (2 rows, from row 32 + 2 h).
inline constexpr int kHalfSteps = 8;
inline constexpr int kHalfCodeRows = kChunkCodes / 2 / 128;                   // 16
inline constexpr int kHalfScaleRows = (kChunkBytes - kChunkCodes) / 2 / 128;  // 2
inline constexpr int kHalfCodeBytes = kHalfCodeRows * 128;
inline constexpr int kHalfScaleBytes = kHalfScaleRows * 128;
inline constexpr int kHalfStageTx = kHalfSteps * (8 * 128 + kHalfCodeBytes + kHalfScaleBytes);
static_assert(
    kHalfStageTx <= kStageBytes && kKSteps % kHalfSteps == 0 && (kKSteps / kHalfSteps) % 2 == 0, "half-claim stage");

inline constexpr int kRouteThreads = 1024;
inline constexpr int kRoutePerThread = 8;                              // route_plan_kernel (one CTA)
inline constexpr int kRoutePlanMax = kRouteThreads * kRoutePerThread;  // routes route_plan_kernel takes alone
inline constexpr int kRouteMultiPerThread = 2;                         // route_count / route_scatter
inline constexpr int kRouteChunk = kRouteThreads * kRouteMultiPerThread;
inline constexpr int kGatherThreads = 256;
inline constexpr int kGlobalExperts = 256;  // Muse's routed experts
inline constexpr int kHomeExperts = 32;     // home slots of each EP 8 rank's replica bank
inline constexpr int kRanks = kGlobalExperts / kHomeExperts;

#if NVFP4_EXPERTS_ONE_CHAIN
// One activation tensor map per class (box BN rows x 64 columns); w[SPS - 1]: the bank's map
// for the MT = 2 classes with SPS k steps per stage; h[0], h[1]: a half claim's codes, scales.
struct ActMaps {
  CUtensorMap m[kNumClasses];
  CUtensorMap w[2];
  CUtensorMap h[2];
};
#else
// One activation tensor map per class (box BN rows x 64 columns); w: the bank's map for the
// MT = 2 classes (1 k step per stage); h[0], h[1]: a half claim's codes and scales.
struct ActMaps {
  CUtensorMap m[kNumClasses];
  CUtensorMap w;
  CUtensorMap h[2];
};
#endif

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(count) : "memory");
}

SGL_DEVICE void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}

SGL_DEVICE void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}

SGL_DEVICE void mbar_wait(uint64_t* b, uint32_t parity) {
  const uint32_t addr = smem_u32(b);
  uint32_t ok = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok)
                 : "r"(addr), "r"(parity)
                 : "memory");
  } while (!ok);
}

SGL_DEVICE void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n" ::"r"(
          dst),
      "l"(reinterpret_cast<uint64_t>(map)),
      "r"(smem_u32(bar)),
      "r"(c0),
      "r"(c1)
      : "memory");
}

SGL_DEVICE void
tma_load_3d(uint32_t dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1, int c2, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5}], [%2], %6;\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)),
      "r"(smem_u32(bar)),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "l"(policy)
      : "memory");
}

SGL_DEVICE void
tma_load_4d(uint32_t dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1, int c2, int c3, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5, %6}], [%2], %7;\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)),
      "r"(smem_u32(bar)),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(c3),
      "l"(policy)
      : "memory");
}

// An expert's single tile is read once: evict it first; tiles of longer experts stay normal.
SGL_DEVICE uint64_t weight_cache_policy(bool single_tile) {
  uint64_t first, normal;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(first));
  asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(normal));
  return single_tile ? first : normal;
}

SGL_DEVICE void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4;\n" ::"r"(dst),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar)),
      "l"(policy)
      : "memory");
}

// Four (two, one) 8x8 BF16 matrices from mma fragments, stored transposed.
SGL_DEVICE void stsm_x4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(addr),
               "r"(r0),
               "r"(r1),
               "r"(r2),
               "r"(r3)
               : "memory");
}

SGL_DEVICE void stsm_x2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" ::"r"(addr), "r"(r0), "r"(r1)
               : "memory");
}

SGL_DEVICE void stsm_x1_t(uint32_t addr, uint32_t r0) {
  asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};\n" ::"r"(addr), "r"(r0) : "memory");
}

SGL_DEVICE uint32_t as_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Named barrier over one consumer warpgroup. Only that warpgroup's 128 threads execute it, so it is the
// non-aligned barrier.sync (bar.sync is barrier.sync.aligned, which every thread of the CTA must execute).
SGL_DEVICE void bar_wg(int id) {
  asm volatile("barrier.sync %0, 128;\n" ::"r"(id) : "memory");
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wgmma_wait0() {
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}
SGL_DEVICE void wgmma_wait1() {
  asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
}

template <int N>
SGL_DEVICE void fence_f(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i)
    asm volatile("" : "+f"(a[i])::"memory");
}

// K-major operand tile of 128-byte rows with the 128B swizzle, 8-row groups 1024 bytes apart; the tile
// base is 1024-byte aligned.
SGL_DEVICE uint64_t smem_desc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

// a * s with s's high (HIGH) or low BF16 broadcast, written as PTX halves so ptxas uses HMUL2.H1_H1 / H0_H0.
template <bool HIGH>
SGL_DEVICE uint32_t bmul_scale(uint32_t a, uint32_t s) {
  uint32_t d;
  if constexpr (HIGH) {
    asm("{.reg .b16 lo, hi; .reg .b32 dup; mov.b32 {lo, hi}, %2; mov.b32 dup, {hi, hi};"
        "mul.rn.bf16x2 %0, %1, dup;}"
        : "=r"(d)
        : "r"(a), "r"(s));
  } else {
    asm("{.reg .b16 lo, hi; .reg .b32 dup; mov.b32 {lo, hi}, %2; mov.b32 dup, {lo, lo};"
        "mul.rn.bf16x2 %0, %1, dup;}"
        : "=r"(d)
        : "r"(a), "r"(s));
  }
  return d;
}

// wgmma.m64n{BN}k16, A (decoded weights) from registers, B (activations) K-major from shared memory.
template <int BN>
struct Gmma;
#define NVFP4_EXPERTS_GMMA(N)                                                                                     \
  template <>                                                                                                     \
  struct Gmma<N> {                                                                                                \
    using Op =                                                                                                    \
        cute::SM90::GMMA::MMA_64x##N##x16_F32BF16BF16_RS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>; \
  };
#if NVFP4_EXPERTS_ONE_CHAIN
NVFP4_EXPERTS_GMMA(256)
NVFP4_EXPERTS_GMMA(224)
NVFP4_EXPERTS_GMMA(192)
NVFP4_EXPERTS_GMMA(160)
#endif
NVFP4_EXPERTS_GMMA(128)
NVFP4_EXPERTS_GMMA(112)
NVFP4_EXPERTS_GMMA(96)
NVFP4_EXPERTS_GMMA(80)
NVFP4_EXPERTS_GMMA(64)
NVFP4_EXPERTS_GMMA(48)
NVFP4_EXPERTS_GMMA(32)
#undef NVFP4_EXPERTS_GMMA

template <class Op, int N, std::size_t... I>
SGL_DEVICE void gmma_fma(float (&d)[N], const uint32_t (&a)[4], uint64_t desc, std::index_sequence<I...>) {
  Op::fma(a[0], a[1], a[2], a[3], desc, d[I]...);
}

template <int BN>
SGL_DEVICE void wgmma_bn(float (&d)[BN / 2], const uint32_t (&a)[4], uint64_t desc) {
  gmma_fma<typename Gmma<BN>::Op>(d, a, desc, std::make_index_sequence<BN / 2>{});
}

// d (one m16 x n8 accumulator fragment) += a (m16 x k16) x b (k16 x n8), BF16 in, FP32 out.
SGL_DEVICE void mma_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Four 8x8 BF16 matrices (lane l addresses row l % 8 of matrix l / 8).
SGL_DEVICE void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

SGL_DEVICE uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}

SGL_DEVICE uint2 lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr));
  return v;
}

// Selects code bits from two words so all 16 code operands use one masked view; no code bit is dropped.
SGL_DEVICE uint32_t hot_select(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, 0x80C180C1, 0xE4;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// Each E2M1 code lands in a BF16
// as code * 2^-126 (sign, the two exponent bits and the mantissa bit in place), each positive-normal E4M3
// block scale as scale * 2^7 (its exponent field + 127 - 7 + 7), and their product, exact in BF16, is the
// operand Marlin builds (dequant.h, FE2M1f with skip_flop, and dequant_fp8_scales after
// nvfp4_marlin_process_scales): code * scale * 2^-119. Scale words hold [j0lo, j1lo, j0hi, j1hi], each
// byte rotated left four bits.
SGL_DEVICE void decode_tile(uint4 cw, uint2 sc, uint32_t (&a)[4][4]) {
  const uint32_t words[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t sw = (j < 2) ? sc.x : sc.y;
    const uint32_t v = (j & 1) ? __funnelshift_r(sw, sw, 8) : sw;
    const uint32_t s = (v & 0x07F007F0u) + 0x3F803F80u;
    const uint32_t lo = words[2 * (j >> 1)], hi = words[2 * (j >> 1) + 1];
    const uint32_t selected = hot_select(lo, hi);
    const uint32_t ra = ((j & 1) ? selected << 6 : selected) & 0x81C081C0u;
    const uint32_t rb = ((j & 1) ? hi << 2 : lo << 4) & 0x81C081C0u;
    const uint32_t rc = ((j & 1) ? __funnelshift_r(hi, hi, 8) : __funnelshift_r(lo, lo, 6)) & 0x81C081C0u;
    const uint32_t rd = ((j & 1) ? __funnelshift_r(hi, hi, 4) : __funnelshift_r(lo, lo, 2)) & 0x81C081C0u;
    a[j][0] = bmul_scale<false>(ra, s);
    a[j][1] = bmul_scale<true>(rb, s);
    a[j][2] = bmul_scale<false>(rc, s);
    a[j][3] = bmul_scale<true>(rd, s);
  }
}

// Stock's SiLU-and-mul of one element: x / (1 + expf(-x)) * up (activation.cuh, kSiLU) as the
// instructions its --use_fast_math build emits, so the result has stock's bits.
SGL_DEVICE float silu_mul(float gate, float up) {
  float r;
  asm("{\n.reg .f32 e;\n"
      "mul.ftz.f32 e, %1, 0fBFB8AA3B;\n"
      "ex2.approx.ftz.f32 e, e;\n"
      "add.ftz.f32 e, e, 0f3F800000;\n"
      "div.approx.ftz.f32 e, %1, e;\n"
      "mul.ftz.f32 %0, %2, e;\n}\n"
      : "=f"(r)
      : "f"(gate), "f"(up));
  return r;
}

// The stage's SPS k steps for the MT m64 tiles of a consumer warpgroup.
template <int SPS, int MT>
SGL_DEVICE void load_decode(
    uint32_t a, const uint32_t (&code_off)[MT], const uint32_t (&scale_off)[MT], uint32_t (&af)[SPS][MT][4][4]) {
#pragma unroll
  for (int j = 0; j < SPS; ++j)
#pragma unroll
    for (int i = 0; i < MT; ++i)
      decode_tile(lds128(a + code_off[i] + j * kChunkBytes), lds64(a + scale_off[i] + j * kChunkBytes), af[j][i]);
}

// One wgmma group over the stage's SPS k steps; k step j's activation tile is the stage's j-th BN x 64 tile.
#if NVFP4_EXPERTS_ONE_CHAIN
// Every k16 step accumulates into one chain, ascending in k.
template <int BN, int MT, int SPS>
SGL_DEVICE void issue_step(float (&acc)[MT][BN / 2], const uint32_t (&af)[SPS][MT][4][4], uint32_t stage) {
#else
// k16 step jj of each 64-wide k step accumulates into chain jj % 2 (Marlin's warp pairs: even and odd k16).
template <int BN, int MT, int SPS>
SGL_DEVICE void issue_step(float (&acc)[2][MT][BN / 2], const uint32_t (&af)[SPS][MT][4][4], uint32_t stage) {
#endif
  wgmma_fence();
#pragma unroll
  for (int j = 0; j < SPS; ++j) {
    const uint64_t desc = smem_desc(stage + j * BN * 128);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int i = 0; i < MT; ++i)
#if NVFP4_EXPERTS_ONE_CHAIN
        wgmma_bn<BN>(acc[i], af[j][i][jj], desc + 2 * jj);
#else
        wgmma_bn<BN>(acc[jj & 1][i], af[j][i][jj], desc + 2 * jj);
#endif
    }
  }
  wgmma_commit();
}

// Keeps a fragment buffer's registers live (and unmoved) until the wgmma group reading it is done.
template <int SPS, int MT>
SGL_DEVICE void hold(uint32_t (&af)[SPS][MT][4][4]) {
#pragma unroll
  for (int t = 0; t < SPS; ++t)
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r)
          asm volatile("" : "+r"(af[t][i][j][r])::"memory");
}

// Releases a ring stage this thread has read with generic loads (lds, ldmatrix). The stage's next fill is an
// async-proxy write (cp.async.bulk, TMA), and the arrive's release orders generic accesses only, so the
// proxy fence must come first.
SGL_DEVICE void release_stage(uint64_t* bar) {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  mbar_arrive(bar);
}

// (of 128 MT weight rows). Units are numbered class by class in plan order, n-tile major, m-tile minor.
struct Unit {
  int row0, valid, e, mt;
};

SGL_DEVICE Unit class_unit(const int* plan, const int4* tiles, int k, int u, int mtiles) {
  const int i = u / mtiles;
  const int4 t = tiles[plan[kPlanFirst + k] + i];
  return {t.x, t.y, t.z, u - i * mtiles};
}

// Staged epilogue row of one consumer warpgroup, padded by 16 bytes so stmatrix rows spread over all banks.
template <int MT, bool GLU>
constexpr int out_row_bytes() {
  return (GLU ? 64 : 128) * MT + 16;
}

// One consumer warpgroup's staging buffer: the largest class's BN staged rows.
template <bool GLU>
constexpr int out_bytes() {
  int m = 0;
  for (int k = 0; k < kNumClasses; ++k) {
    const int b = cls_bn(k) * ((GLU ? 64 : 128) * cls_mt(k) + 16);
    m = b > m ? b : m;
  }
  return m;
}

// The stage ring, two staging buffers, the ring's full/empty barriers, each consumer warpgroup's
// staged/drained barrier pair and the unit queue (its full/empty barriers and slots).
template <int STAGES, bool GLU>
constexpr int gemm_smem_bytes() {
  return 1024 + STAGES * kStageBytes + 2 * out_bytes<GLU>() + 2 * STAGES * 8 + 4 * 8 + 2 * kQueueSlots * 8 +
         kQueueSlots * 4;
}
static_assert(gemm_smem_bytes<kStagesW13, true>() <= 227 * 1024, "w13 GEMM shared memory exceeds the SM90 limit");
static_assert(gemm_smem_bytes<kStagesW2, false>() <= 227 * 1024, "w2 GEMM shared memory exceeds the SM90 limit");

// One consumer warpgroup's share of one unit of class (BN, MT): mainloop over the 64 k steps of the stage
// ring (s, ph advance), then the epilogue into the warpgroup's staging buffer so, which its drain warp
// copies out (staged/drained barriers, phase bit eph). Consumer cw owns weight rows 64 MT cw .. 64 MT
// (cw + 1) - 1 of the unit's 128 MT rows as MT m64 tiles (warp q: m16 tile q of each). HALF: a BN8 half
// claim of consumer cw, its stage laid out as the producer's half-claim loop writes it.
template <int BN, int MT, int SPS, int STAGES, bool GLU, bool HALF = false>
SGL_DEVICE void consume_unit(
    const Unit& u,
    uint32_t sS,
    uint64_t* full,
    uint64_t* empty,
    int& s,
    uint32_t& ph,
    uint32_t so,
    uint64_t* staged,
    uint64_t* drained,
    uint32_t& eph,
    const bf16_t* __restrict__ gs,
    int cw,
    int warp,
    int lane) {
  constexpr int A_OFF = SPS * BN * 128;  // weight chunks follow the stage's activation tiles
  constexpr int KTS = kKSteps / SPS;     // stages per unit
  constexpr int C_STEP = HALF ? kHalfCodeBytes : kChunkBytes;
  constexpr int S_STEP = HALF ? kHalfScaleBytes : kChunkBytes;
  static_assert(
      KTS % 2 == 0 && SPS * (BN * 128 + MT * (HALF ? kHalfCodeBytes + kHalfScaleBytes : kChunkBytes)) <= kStageBytes,
      "stage layout");
  static_assert(!HALF || (BN == 8 && MT == 1 && SPS == kHalfSteps && BN <= kSyncMaxBn), "half claims: BN8 mma.sync");
  constexpr int ROWB = out_row_bytes<MT, GLU>();
  const int q = warp & 3, g = lane >> 2;
  uint32_t code_off[MT], scale_off[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    if constexpr (HALF) {
      code_off[i] = A_OFF + (q * 32 + lane) * 16;
      scale_off[i] = A_OFF + SPS * kHalfCodeBytes + q * 64 + g * 8;
    } else {
      const int gi = MT * cw + i;  // m64 tile gi of the unit: chunk gi / 2, m16 tile 4 (gi % 2) + q inside it
      const int i16 = 4 * (gi & 1) + q;
      code_off[i] = A_OFF + (gi >> 1) * SPS * kChunkBytes + (i16 * 32 + lane) * 16;
      scale_off[i] = A_OFF + (gi >> 1) * SPS * kChunkBytes + kChunkCodes + i16 * 64 + g * 8;
    }
  }
#if NVFP4_EXPERTS_ONE_CHAIN
  float acc[MT][BN / 2];  // one chain of k16 steps, ascending in k
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int r = 0; r < BN / 2; ++r)
      acc[i][r] = 0.0f;
#else
  float acc[MT][BN / 2];  // RN(even chain + odd chain), Marlin's join of its two warp pairs' sums
#endif

  if constexpr (BN <= kSyncMaxBn) {
    // mma.sync: per stage, the codes, scales and B fragments (ldmatrix from the 128B-swizzled activation
    // tiles: row n's 16-byte chunk x sits at chunk x ^ (n % 8)) go to registers and the stage is released
    // at once; the decode and the mmas follow. k16 step q4 of each k step accumulates into chain q4 % 2
    // (one chain: into set q4, the four sets merged (0 + 1) + (2 + 3)).
    static_assert(MT == 1, "mma.sync path: one m16 tile per warp");
    constexpr int NB = BN / 8;
#if NVFP4_EXPERTS_ONE_CHAIN
    float accs[4][NB][4];
#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
      for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int r = 0; r < 4; ++r)
          accs[q4][nb][r] = 0.0f;
#else
    float accs[2][NB][4];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int r = 0; r < 4; ++r)
          accs[c][nb][r] = 0.0f;
#endif
    const int lr = lane & 7, lm = lane >> 3;
    for (int kt = 0; kt < KTS; ++kt) {
      mbar_wait(&full[s], ph);
      const uint32_t st = sS + s * kStageBytes;
      uint4 cwd[SPS];
      uint2 scd[SPS];
      uint32_t bf[SPS][NB][2][4];
#pragma unroll
      for (int j = 0; j < SPS; ++j) {
        cwd[j] = lds128(st + code_off[0] + j * C_STEP);
        scd[j] = lds64(st + scale_off[0] + j * S_STEP);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const int n = 8 * nb + lr;
#pragma unroll
          for (int h = 0; h < 2; ++h)
            ldsm_x4(st + j * BN * 128 + n * 128 + (((4 * h + lm) ^ (n & 7)) << 4), bf[j][nb][h]);
        }
      }
      release_stage(&empty[s]);
      if (++s == STAGES) {
        s = 0;
        ph ^= 1;
      }
#pragma unroll
      for (int j = 0; j < SPS; ++j) {
        uint32_t a[4][4];
        decode_tile(cwd[j], scd[j], a);
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
          for (int nb = 0; nb < NB; ++nb)
#if NVFP4_EXPERTS_ONE_CHAIN
            mma_16816(accs[q4][nb], a[q4], bf[j][nb][q4 >> 1][2 * (q4 & 1)], bf[j][nb][q4 >> 1][2 * (q4 & 1) + 1]);
#else
            mma_16816(accs[q4 & 1][nb], a[q4], bf[j][nb][q4 >> 1][2 * (q4 & 1)], bf[j][nb][q4 >> 1][2 * (q4 & 1) + 1]);
#endif
      }
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int r = 0; r < 4; ++r)
#if NVFP4_EXPERTS_ONE_CHAIN
        acc[0][4 * nb + r] = (accs[0][nb][r] + accs[1][nb][r]) + (accs[2][nb][r] + accs[3][nb][r]);
#else
        acc[0][4 * nb + r] = accs[0][nb][r] + accs[1][nb][r];
#endif
  } else {
    // Software pipeline: stage t + 1 is decoded while the wgmma group of stage t runs; a stage is
    // released once the group that read it has retired.
    uint32_t fa[SPS][MT][4][4], fb[SPS][MT][4][4];
#if NVFP4_EXPERTS_ONE_CHAIN
    float (&chains)[MT][BN / 2] = acc;
#else
    float chains[2][MT][BN / 2];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int r = 0; r < BN / 2; ++r)
          chains[c][i][r] = 0.0f;
#endif
    int sp = s;
    mbar_wait(&full[s], ph);
    load_decode<SPS, MT>(sS + s * kStageBytes, code_off, scale_off, fa);
    for (int kt = 0; kt < KTS; kt += 2) {
      issue_step<BN, MT, SPS>(chains, fa, sS + s * kStageBytes);
      wgmma_wait1();
      if (kt > 0) {
        hold<SPS, MT>(fb);
        release_stage(&empty[sp]);
      }
      sp = s;
      if (++s == STAGES) {
        s = 0;
        ph ^= 1;
      }
      mbar_wait(&full[s], ph);
      load_decode<SPS, MT>(sS + s * kStageBytes, code_off, scale_off, fb);

      issue_step<BN, MT, SPS>(chains, fb, sS + s * kStageBytes);
      wgmma_wait1();
      hold<SPS, MT>(fa);
      release_stage(&empty[sp]);
      sp = s;
      if (++s == STAGES) {
        s = 0;
        ph ^= 1;
      }
      if (kt + 2 < KTS) {
        mbar_wait(&full[s], ph);
        load_decode<SPS, MT>(sS + s * kStageBytes, code_off, scale_off, fa);
      }
    }
    wgmma_wait0();
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#if NVFP4_EXPERTS_ONE_CHAIN
      fence_f(chains[i]);
#else
      fence_f(chains[0][i]);
      fence_f(chains[1][i]);
#endif
    }
    hold<SPS, MT>(fb);
    release_stage(&empty[sp]);
#if !NVFP4_EXPERTS_ONE_CHAIN
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int r = 0; r < BN / 2; ++r)
        acc[i][r] = chains[0][i][r] + chains[1][i][r];
#endif
  }

  // Epilogue, as Marlin's: the FP32 sums round to BF16, then a BF16 multiply by the expert's processed
  // global scale (w13: the gate column for both halves). Rows are staged per route through shared memory
  // (stmatrix, transposed); the warpgroup's drain warp writes them out while the next unit's mainloop runs.
  const __nv_bfloat162 gs2 = __bfloat162bfloat162(gs[u.e]);
  const auto scaled = [&](float lo, float hi) { return __hmul2(__floats2bfloat162_rn(lo, hi), gs2); };
  const int mm = lane >> 3, rr = lane & 7;
  mbar_wait(&drained[cw], eph ^ 1);  // the drain warp has copied the previous unit's rows out
  constexpr int NB = BN / 8;         // n8 blocks of the tile
  if constexpr (GLU) {
    // Thread holds gate (row g) and up (row g + 8) of feature 32 i + 8 q + g.
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const auto glu = [&](int j) {
        const __nv_bfloat162 gate = scaled(acc[i][4 * j], acc[i][4 * j + 1]);
        const __nv_bfloat162 up = scaled(acc[i][4 * j + 2], acc[i][4 * j + 3]);
        return as_u32(__floats2bfloat162_rn(
            silu_mul(__low2float(gate), __low2float(up)), silu_mul(__high2float(gate), __high2float(up))));
      };
      const uint32_t col = (32 * i + 8 * q) * 2;
#pragma unroll
      for (int j0 = 0; j0 + 4 <= NB; j0 += 4)
        stsm_x4_t(so + (8 * (j0 + mm) + rr) * ROWB + col, glu(j0), glu(j0 + 1), glu(j0 + 2), glu(j0 + 3));
      if constexpr (NB % 4 >= 2) {
        constexpr int j0 = NB - NB % 4;
        stsm_x2_t(so + (8 * (j0 + (mm & 1)) + rr) * ROWB + col, glu(j0), glu(j0 + 1));
      }
      if constexpr (NB % 2) stsm_x1_t(so + (8 * (NB - 1) + rr) * ROWB + col, glu(NB - 1));
    }
  } else {
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const auto rows = [&](int j, uint32_t& up, uint32_t& lo) {
        up = as_u32(scaled(acc[i][4 * j], acc[i][4 * j + 1]));
        lo = as_u32(scaled(acc[i][4 * j + 2], acc[i][4 * j + 3]));
      };
#pragma unroll
      for (int j0 = 0; j0 + 2 <= NB; j0 += 2) {
        uint32_t r[4];
        rows(j0, r[0], r[1]);
        rows(j0 + 1, r[2], r[3]);
        // matrix mm: n8 block j0 + mm / 2, rows (mm & 1) * 8 .. + 7 of the warp's m16 tile
        stsm_x4_t(
            so + (8 * (j0 + (mm >> 1)) + rr) * ROWB + (64 * i + 16 * q + 8 * (mm & 1)) * 2, r[0], r[1], r[2], r[3]);
      }
      if constexpr (NB % 2) {
        uint32_t up, lo;
        rows(NB - 1, up, lo);
        stsm_x2_t(so + (8 * (NB - 1) + rr) * ROWB + (64 * i + 16 * q + 8 * (mm & 1)) * 2, up, lo);
      }
    }
  }
  bar_wg(1 + cw);  // every staged row (and pad) of the warpgroup is written
  if (threadIdx.x == 128 * (cw + 1)) mbar_arrive(&staged[cw]);
  eph ^= 1;
}

// Dynamic unit queue. The producer claims units from the kernel's global counter (zeroed by the route
// kernel) in order, heaviest class first, so the narrow units fill the end. Each claim goes to the CTA's
// other roles through a ring of kQueueSlots shared-memory slots: ufull[d] (the producer wrote slot d) and
// uempty[d] (the 8 consumer and 2 drain warps read it). A claim at or past the last unit ends every role.
struct UnitQueue {
  int* slot;
  uint64_t* ufull;
  uint64_t* uempty;
  int d;
  uint32_t ph;
};

// Producer: claim the next unit and publish it.
SGL_DEVICE int claim_unit(UnitQueue& q, int* __restrict__ work) {
  const int w = atomicAdd(work, 1);
  mbar_wait(&q.uempty[q.d], q.ph ^ 1);
  q.slot[q.d] = w;
  mbar_arrive(&q.ufull[q.d]);  // release: the slot write is visible to the readers' wait
  if (++q.d == kQueueSlots) {
    q.d = 0;
    q.ph ^= 1;
  }
  return w;
}

// Consumer and drain warps: the next published unit. Every reader thread releases the slot after its own
// read, so no read is still pending when the producer overwrites the slot.
SGL_DEVICE int next_unit(UnitQueue& q) {
  mbar_wait(&q.ufull[q.d], q.ph);
  const int w = *reinterpret_cast<volatile int*>(&q.slot[q.d]);
  mbar_arrive(&q.uempty[q.d]);
  if (++q.d == kQueueSlots) {
    q.d = 0;
    q.ph ^= 1;
  }
  return w;
}

// The BN8 class, the last one: with h_units half claims, its first units - halves units are claimed whole
// and its last halves units as two half claims each, claims x = 0, 1 being halves 0, 1 of a unit.
static_assert(
    cls_bn(kClassBn8) == 8 && cls_mt(kClassBn8) == 1 && cls_sps(kClassBn8) == 4 && cls_bn(kClassBn8) <= kSyncMaxBn,
    "the last class is the one-tile BN8 mma.sync class");

template <int K>
SGL_DEVICE int bn8_halves(int units, int h_units) {
  return K == kClassBn8 ? min(units, h_units) : 0;
}

// The BN8 units claimed as halves (base: the class's first unit). h_units >= 0: bn8_halves. h_units < 0,
// chosen from the plan: a half claim streams half a unit's weights on one consumer warpgroup, so it shortens a
// GEMM only where whole units would leave CTAs idle.
template <int K>
SGL_DEVICE int bn8_plan_halves(int base, int units, int h_units) {
  if (K != kClassBn8 || h_units >= 0 || base > 0) return bn8_halves<K>(units, h_units >= 0 ? h_units : -h_units);
  const int grid = static_cast<int>(gridDim.x), r = units % grid;
  return 2 * r <= grid ? r : 0;
}

// One unit (or half claim: cw's own) of a drain warp: once the staging is full, copy the valid routes'
// staged rows out as 16-byte vectors, then free the staging. w13 (GLU) rows go to the intermediate in
// sorted order; w2 rows go to their token slot, out_row[sorted row].
template <int MT, bool GLU>
SGL_DEVICE void drain_unit(
    const Unit& u,
    uint32_t so,
    uint64_t* staged,
    uint64_t* drained,
    uint32_t& eph,
    bf16_t* __restrict__ out,
    const int* __restrict__ out_row,
    int cw,
    int lane) {
  constexpr int BM = 128 * MT;
  constexpr int ROWB = out_row_bytes<MT, GLU>();
  constexpr int ROW_OUT = (GLU ? 64 : 128) * MT;
  constexpr int CH = ROW_OUT / 16;  // 16-byte chunks per staged row
  const int col = GLU ? u.mt * (BM / 2) + 32 * MT * cw : u.mt * BM + 64 * MT * cw;
  mbar_wait(&staged[cw], eph);
  for (int idx = lane; idx < u.valid * CH; idx += 32) {
    const int n = idx / CH, ch = idx % CH;
    const int row = GLU ? u.row0 + n : out_row[u.row0 + n];
    *reinterpret_cast<uint4*>(out + (size_t)row * kHidden + col + ch * 8) = lds128(so + n * ROWB + ch * 16);
  }
  mbar_arrive(&drained[cw]);  // every thread releases its own reads of the staged rows
  eph ^= 1;
}

// The drain warp of consumer warpgroup cw over class K and the following classes (w: its current unit,
// base: K's first unit).
template <int K, bool GLU>
SGL_DEVICE void drain_class(
    const int* __restrict__ plan,
    const int4* __restrict__ tiles,
    int chunks,
    int h_units,
    int& w,
    int& base,
    UnitQueue& q,
    uint32_t so,
    uint64_t* staged,
    uint64_t* drained,
    uint32_t& eph,
    bf16_t* __restrict__ out,
    const int* __restrict__ out_row,
    int cw,
    int lane) {
  constexpr int MT = cls_mt(K);
  const int mtiles = chunks / MT;
  const int units = plan[K] * mtiles;
  const int halves = bn8_plan_halves<K>(base, units, h_units);
  const int end = base + units - halves;
  for (; w < end; w = next_unit(q))
    drain_unit<MT, GLU>(class_unit(plan, tiles, K, w - base, mtiles), so, staged, drained, eph, out, out_row, cw, lane);
  base = end;
  if constexpr (K == kClassBn8) {
    for (; w < end + 2 * halves; w = next_unit(q))
      if (((w - end) & 1) == cw)
        drain_unit<MT, GLU>(
            class_unit(plan, tiles, K, units - halves + ((w - end) >> 1), mtiles),
            so,
            staged,
            drained,
            eph,
            out,
            out_row,
            cw,
            lane);
    base = end + 2 * halves;
  } else {
    drain_class<K + 1, GLU>(plan, tiles, chunks, h_units, w, base, q, so, staged, drained, eph, out, out_row, cw, lane);
  }
}

// The producer's loads for this CTA's units of class K, then those of the following classes: per stage,
// SPS k steps' activation tiles (one TMA copy each) and the MT packed weight chunks' SPS k steps (one bulk
// copy per chunk, or one 3D TMA copy of both for MT = 2). A BN8 half claim's stage: kHalfSteps k steps'
// activation tiles, then one 4D TMA copy of the half's codes and one of its scales.
template <int K, int STAGES>
SGL_DEVICE void produce_class(
    const int* __restrict__ plan,
    const int4* __restrict__ tiles,
    int chunks,
    int h_units,
    int& w,
    int& base,
    UnitQueue& q,
    int* __restrict__ work,
    const ActMaps& maps,
    const uint8_t* __restrict__ bank,
    uint32_t sS,
    uint64_t* full,
    uint64_t* empty,
    int& s,
    uint32_t& ph) {
  constexpr int BN = cls_bn(K), MT = cls_mt(K), SPS = cls_sps(K);
#if NVFP4_EXPERTS_ONE_CHAIN
  static_assert(MT == 1 || SPS == 1 || SPS == 2, "the MT2 weight maps cover SPS 1 and 2");
#else
  static_assert(MT == 1 || SPS == 1, "the MT2 weight map covers 1 k step");
#endif
  const int mtiles = chunks / MT;
  const int units = plan[K] * mtiles;
  const int halves = bn8_plan_halves<K>(base, units, h_units);
  const int end = base + units - halves;
  for (; w < end; w = claim_unit(q, work)) {
    const int4 tile = tiles[plan[kPlanFirst + K] + (w - base) / mtiles];
    const Unit u{tile.x, tile.y, tile.z, (w - base) % mtiles};
    const uint64_t policy = weight_cache_policy(tile.w != 0);
    const uint8_t* src = bank + (size_t)(u.e * chunks + u.mt * MT) * kKSteps * kChunkBytes;
    for (int kt = 0; kt < kKSteps; kt += SPS) {
      mbar_wait(&empty[s], ph ^ 1);
      mbar_expect_tx(&full[s], SPS * (BN * 128 + MT * kChunkBytes));
      const uint32_t st = sS + s * kStageBytes;
#pragma unroll
      for (int j = 0; j < SPS; ++j)
        tma_load_2d(st + j * BN * 128, &maps.m[K], &full[s], (kt + j) * 64, u.row0);
      if constexpr (MT == 2) {
#if NVFP4_EXPERTS_ONE_CHAIN
        tma_load_3d(
            st + SPS * BN * 128,
            &maps.w[SPS - 1],
            &full[s],
            0,
            kt * (kChunkBytes / 128),
            u.e * chunks + u.mt * MT,
            policy);
#else
        tma_load_3d(
            st + SPS * BN * 128, &maps.w, &full[s], 0, kt * (kChunkBytes / 128), u.e * chunks + u.mt * MT, policy);
#endif
      } else {
        bulk_load(st + SPS * BN * 128, src + (size_t)kt * kChunkBytes, SPS * kChunkBytes, &full[s], policy);
      }
      if (++s == STAGES) {
        s = 0;
        ph ^= 1;
      }
    }
  }
  base = end;
  if constexpr (K == kClassBn8) {
    for (; w < end + 2 * halves; w = claim_unit(q, work)) {
      const int ui = units - halves + ((w - end) >> 1), hh = (w - end) & 1;
      const int4 tile = tiles[plan[kPlanFirst + K] + ui / mtiles];
      const uint64_t policy = weight_cache_policy(tile.w != 0);
      const int chunk = tile.z * chunks + ui % mtiles;
      for (int kt = 0; kt < kKSteps; kt += kHalfSteps) {
        mbar_wait(&empty[s], ph ^ 1);
        mbar_expect_tx(&full[s], kHalfStageTx);
        const uint32_t st = sS + s * kStageBytes;
#pragma unroll
        for (int j = 0; j < kHalfSteps; ++j)
          tma_load_2d(st + j * BN * 128, &maps.m[K], &full[s], (kt + j) * 64, tile.x);
        tma_load_4d(st + kHalfSteps * BN * 128, &maps.h[0], &full[s], 0, kHalfCodeRows * hh, kt, chunk, policy);
        tma_load_4d(
            st + kHalfSteps * (BN * 128 + kHalfCodeBytes),
            &maps.h[1],
            &full[s],
            0,
            kChunkCodes / 128 + kHalfScaleRows * hh,
            kt,
            chunk,
            policy);
        if (++s == STAGES) {
          s = 0;
          ph ^= 1;
        }
      }
    }
    base = end + 2 * halves;
  } else {
    produce_class<K + 1, STAGES>(plan, tiles, chunks, h_units, w, base, q, work, maps, bank, sS, full, empty, s, ph);
  }
}

// The other consumer warpgroup's BN8 half claim: this warp passes its stages, each once its copies have
// landed (so its ring position never runs ahead of the producer's fills), and releases them unread.
template <int STAGES>
SGL_DEVICE void pass_half(uint64_t* full, uint64_t* empty, int& s, uint32_t& ph) {
  for (int kt = 0; kt < kKSteps / kHalfSteps; ++kt) {
    mbar_wait(&full[s], ph);
    mbar_arrive(&empty[s]);
    if (++s == STAGES) {
      s = 0;
      ph ^= 1;
    }
  }
}

template <int K, int STAGES, bool GLU>
SGL_DEVICE void consume_class(
    const int* __restrict__ plan,
    const int4* __restrict__ tiles,
    int chunks,
    int h_units,
    int& w,
    int& base,
    UnitQueue& q,
    uint32_t sS,
    uint64_t* full,
    uint64_t* empty,
    int& s,
    uint32_t& ph,
    uint32_t so,
    uint64_t* staged,
    uint64_t* drained,
    uint32_t& eph,
    const bf16_t* __restrict__ gs,
    int cw,
    int warp,
    int lane) {
  constexpr int MT = cls_mt(K);
  const int mtiles = chunks / MT;
  const int units = plan[K] * mtiles;
  const int halves = bn8_plan_halves<K>(base, units, h_units);
  const int end = base + units - halves;
  for (; w < end; w = next_unit(q))
    consume_unit<cls_bn(K), MT, cls_sps(K), STAGES, GLU>(
        class_unit(plan, tiles, K, w - base, mtiles),
        sS,
        full,
        empty,
        s,
        ph,
        so,
        staged,
        drained,
        eph,
        gs,
        cw,
        warp,
        lane);
  base = end;
  if constexpr (K == kClassBn8) {
    for (; w < end + 2 * halves; w = next_unit(q)) {
      if (((w - end) & 1) == cw)
        consume_unit<cls_bn(K), MT, kHalfSteps, STAGES, GLU, true>(
            class_unit(plan, tiles, K, units - halves + ((w - end) >> 1), mtiles),
            sS,
            full,
            empty,
            s,
            ph,
            so,
            staged,
            drained,
            eph,
            gs,
            cw,
            warp,
            lane);
      else
        pass_half<STAGES>(full, empty, s, ph);
    }
    base = end + 2 * halves;
  } else {
    consume_class<K + 1, STAGES, GLU>(
        plan, tiles, chunks, h_units, w, base, q, sS, full, empty, s, ph, so, staged, drained, eph, gs, cw, warp, lane);
  }
}

// Persistent grouped GEMM over the plan's units (tile class, n-tile of sorted routes, m-tile of weight
// rows), claimed one at a time from *work. Warpgroup 0: the producer (thread 0) and the two consumers'
// drain warps (warps 1, 2). Warpgroups 1-2: consumers. chunks: 128-row chunks per expert (64 for w13,
// 32 for w2). h_units: the BN8 units claimed as two half claims each, or < 0 to choose them from the plan
// (bn8_plan_halves).
template <int STAGES, bool GLU>
__global__ void __launch_bounds__(kGemmThreads, 1) expert_gemm(
    const __grid_constant__ ActMaps maps,
    const uint8_t* __restrict__ bank,
    const bf16_t* __restrict__ global_scale,
    const int* __restrict__ plan,
    const int4* __restrict__ tiles,
    bf16_t* __restrict__ out,
    const int* __restrict__ out_row,
    int chunks,
    int* __restrict__ work,
    int h_units) {
  constexpr int OUT_BYTES = out_bytes<GLU>();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sS = (raw + 1023u) & ~1023u;  // TMA 128B-swizzled tiles need 1024-byte alignment
  const uint32_t sO = sS + STAGES * kStageBytes;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem_raw + (sO + 2 * OUT_BYTES - raw));
  uint64_t* empty = full + STAGES;
  uint64_t* staged = empty + STAGES;  // per consumer warpgroup: its staging holds a finished unit
  uint64_t* drained = staged + 2;     // per consumer warpgroup: its drain warp has copied it out
  UnitQueue q{reinterpret_cast<int*>(drained + 2 + 2 * kQueueSlots), drained + 2, drained + 2 + kQueueSlots, 0, 0};
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1);
      // Every consumer thread releases each stage itself (release_stage), so its own reads of the stage are
      // ordered before the producer's refill by its own proxy fence and arrive.
      mbar_init(&empty[s], 8 * 32);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(&staged[k], 1);
      mbar_init(&drained[k], 32);
    }
    for (int d = 0; d < kQueueSlots; ++d) {
      mbar_init(&q.ufull[d], 1);
      mbar_init(&q.uempty[d], kQueueReaders * 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  int s = 0, base = 0;
  uint32_t ph = 0, eph = 0;

  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (threadIdx.x == 0) {
#pragma unroll
      for (int k = 0; k < kNumClasses; ++k)
        asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&maps.m[k])) : "memory");
#if NVFP4_EXPERTS_ONE_CHAIN
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&maps.w[k])) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&maps.h[k])) : "memory");
      }
#else
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&maps.w)) : "memory");
#pragma unroll
      for (int k = 0; k < 2; ++k)
        asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&maps.h[k])) : "memory");
#endif
    }
    if (threadIdx.x == 0) {
      int w = claim_unit(q, work);
      produce_class<0, STAGES>(plan, tiles, chunks, h_units, w, base, q, work, maps, bank, sS, full, empty, s, ph);
    } else if (warp == 1 || warp == 2) {
      const int cw = warp - 1;
      const uint32_t so = sO + cw * OUT_BYTES;
      int w = next_unit(q);
      drain_class<0, GLU>(plan, tiles, chunks, h_units, w, base, q, so, staged, drained, eph, out, out_row, cw, lane);
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = (warp >> 2) - 1;
  const uint32_t so = sO + cw * OUT_BYTES;
  int w = next_unit(q);
  consume_class<0, STAGES, GLU>(
      plan,
      tiles,
      chunks,
      h_units,
      w,
      base,
      q,
      sS,
      full,
      empty,
      s,
      ph,
      so,
      staged,
      drained,
      eph,
      global_scale,
      cw,
      warp,
      lane);
}

// Local expert of a route among E, or E for another rank's expert or an unused (negative) id.
template <int E>
SGL_DEVICE int local_expert(int id, int local_start) {
  const unsigned e = static_cast<unsigned>(id - local_start);
  return e < E ? static_cast<int>(e) : E;
}

// Routes per local expert into counts[0..E) (zeroed before).
template <int E>
__global__ void __launch_bounds__(kRouteThreads)
    route_count_kernel(const int* __restrict__ ids, int n_routes, int local_start, int* __restrict__ counts) {
  __shared__ int s_cnt[E];
  const int tid = threadIdx.x;
  if (tid < E) s_cnt[tid] = 0;
  __syncthreads();
  const int base = blockIdx.x * kRouteChunk;
#pragma unroll
  for (int i = 0; i < kRouteMultiPerThread; ++i) {
    const int r = base + i * kRouteThreads + tid;
    if (r < n_routes) {
      const int e = local_expert<E>(ids[r], local_start);
      if (e < E) atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();
  if (tid < E && s_cnt[tid] > 0) atomicAdd(&counts[tid], s_cnt[tid]);
}

// Tile class of an expert's remainder n-tile (rem = routes mod kFull > 0): the narrowest class that holds it.
SGL_DEVICE int remainder_class(int rem) {
  int k = kClassFull;
#pragma unroll
  for (int i = 1; i < kNumClasses; ++i)
    if (cls_bn(i) >= rem) k = i;  // widths descend: the last class that holds it is the narrowest
  return k;
}

// Lane e of a warp: the exclusive prefix sum of the warp's 32 experts' route counts.
SGL_DEVICE int exclusive_offset(int e, int cnt) {
  int incl = cnt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (e >= o) incl += v;
  }
  return incl - cnt;
}

// An expert's tiles for cnt routes, as write_plan forms them (peel, ntab and code start at 0), with kFull the
// widest class (128 routes; 256 with one chain): up to kFull routes take the narrowest class that holds them;
// longer experts take `peel` kFull-route tiles down to a kFull + 1 .. 4 kFull - 1-route tail, whose `ntab`
// classes (4 bits each in `code`, widest first) come from split_table.
SGL_DEVICE void expert_tiles(int cnt, const uint32_t* __restrict__ split_table, int& peel, int& ntab, uint32_t& code) {
  constexpr int kFull = cls_bn(kClassFull);
  if (cnt > kFull) {
    peel = cnt >= 4 * kFull ? cnt / kFull - 3 : 0;
    const int tail = cnt - kFull * peel;
    code = __ldg(split_table + tail);
    ntab = (tail + kFull - 1) / kFull;
  } else if (cnt > 0) {
    code = cnt == kFull ? kClassFull : remainder_class(cnt);
    ntab = 1;
  }
}

// Warp 0, lane e (at most 32 experts; lanes past them carry cnt 0): expert e's route count and sorted
// offset -> the GEMMs' tile plan: per class its n-tile count and first tile, and per n-tile {first sorted
// row, valid routes, expert, single tile}, each expert's tiles as expert_tiles gives them.
// Rows fill the expert's tiles widest first, so only its narrowest tile can be partial and none is empty.
// Lane 0 also zeroes the GEMMs' unit counters.
SGL_DEVICE void write_plan(
    int e,
    int cnt,
    int off,
    const uint32_t* __restrict__ split_table,
    int* __restrict__ plan,
    int4* __restrict__ tiles) {
  constexpr int kFull = cls_bn(kClassFull);
  int peel = 0, ntab = 0;
  uint32_t code = 0;
  if (cnt > kFull) {
    peel = cnt >= 4 * kFull ? cnt / kFull - 3 : 0;
    const int tail = cnt - kFull * peel;
    code = __ldg(split_table + tail);
    ntab = (tail + kFull - 1) / kFull;
  } else if (cnt > 0) {
    code = cnt == kFull ? kClassFull : remainder_class(cnt);
    ntab = 1;
  }
  int first = 0, row = 0;
#pragma unroll
  for (int k = 0; k < kNumClasses; ++k) {
    int n = k == kClassFull ? peel : 0;
    for (int j = 0; j < ntab; ++j)
      n += static_cast<int>((code >> (4 * j)) & 15) == k;
    int ti = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, ti, o);
      if (e >= o) ti += v;
    }
    const int at = first + ti - n;
    for (int i = 0; i < n; ++i) {
      const int v = min(cls_bn(k), cnt - row);
      tiles[at + i] = make_int4(off + row, v, e, cnt <= kFull);
      row += v;
    }
    const int tot = __shfl_sync(0xffffffffu, ti, 31);
    if (e == 0) {
      plan[k] = tot;
      plan[kPlanFirst + k] = first;
    }
    first += tot;
  }
  if (e == 0) {
    plan[kPlanWork] = 0;
    plan[kPlanWork + 1] = 0;
  }
}

// Named barrier kId over the block's first kThreads threads, whole warps on a warp-uniform path.
template <int kId, int kThreads>
SGL_DEVICE void named_sync() {
  asm volatile("bar.sync %0, %1;\n" ::"n"(kId), "n"(kThreads) : "memory");
}

// The plan's barrier: the plan's (E + 31) / 32 warps on named barrier 1.
template <int E>
SGL_DEVICE void plan_sync() {
  named_sync<1, 32 * ((E + 31) / 32)>();
}

// More than 32 experts, called by every thread of the plan's warps, thread e < E holding expert e (threads
// past E carry cnt 0): the expert's sorted offset.
template <int E>
SGL_DEVICE int wide_offset(int e, int cnt, int* s_wtot) {
  constexpr int kWarps = (E + 31) / 32;
  const int lane = e & 31, w = e >> 5;
  const int ex = exclusive_offset(lane, cnt);
  if (lane == 31 && w < kWarps) s_wtot[w] = ex + cnt;
  plan_sync<E>();
  int base = 0;
#pragma unroll
  for (int i = 0; i < kWarps; ++i)
    base += i < w ? s_wtot[i] : 0;
  return base + ex;
}

// write_plan for more than 32 experts, called as wide_offset is: the same plan, each class's tiles in
// expert order across the warps.
template <int E>
SGL_DEVICE void write_plan_wide(
    int e,
    int cnt,
    int off,
    const uint32_t* __restrict__ split_table,
    int* __restrict__ plan,
    int4* __restrict__ tiles,
    int (*s_ktot)[kNumClasses]) {
  constexpr int kWarps = (E + 31) / 32;
  constexpr int kFull = cls_bn(kClassFull);
  const int lane = e & 31, w = e >> 5;
  int peel = 0, ntab = 0;
  uint32_t code = 0;
  expert_tiles(cnt, split_table, peel, ntab, code);
  int n[kNumClasses], ti[kNumClasses];
#pragma unroll
  for (int k = 0; k < kNumClasses; ++k) {
    n[k] = k == kClassFull ? peel : 0;
    for (int j = 0; j < ntab; ++j)
      n[k] += static_cast<int>((code >> (4 * j)) & 15) == k;
    ti[k] = n[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, ti[k], o);
      if (lane >= o) ti[k] += v;
    }
    if (lane == 31 && w < kWarps) s_ktot[w][k] = ti[k];
  }
  plan_sync<E>();
  int first = 0, row = 0;
#pragma unroll
  for (int k = 0; k < kNumClasses; ++k) {
    int before = 0, tot = 0;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) {
      before += i < w ? s_ktot[i][k] : 0;
      tot += s_ktot[i][k];
    }
    const int at = first + before + ti[k] - n[k];
    for (int i = 0; i < n[k]; ++i) {
      const int v = min(cls_bn(k), cnt - row);
      tiles[at + i] = make_int4(off + row, v, e, cnt <= kFull);
      row += v;
    }
    if (e == 0) {
      plan[k] = tot;
      plan[kPlanFirst + k] = first;
    }
    first += tot;
  }
  if (e == 0) {
    plan[kPlanWork] = 0;
    plan[kPlanWork + 1] = 0;
  }
}

// Each route's position in expert-sorted order (-1 for other ranks' experts): the expert's offset, plus
// this CTA's chunk of it (reserved through the cursors counts[E..2E), zeroed before), plus the route's
// rank inside the CTA. CTA 0 also writes the GEMMs' tile plan.
template <int E>
__global__ void __launch_bounds__(kRouteThreads) route_scatter_kernel(
    const int* __restrict__ ids,
    int n_routes,
    int local_start,
    const uint32_t* __restrict__ split_table,
    int* __restrict__ counts,
    int* __restrict__ plan,
    int4* __restrict__ tiles,
    int* __restrict__ route_pos) {
  __shared__ int s_base[32], s_loc[32], s_chunk[32];
  const int tid = threadIdx.x;
  if (tid < 32) {
    const int cnt = (E == 32 || tid < E) ? counts[tid] : 0;
    const int off = exclusive_offset(tid, cnt);
    s_base[tid] = off;
    s_loc[tid] = 0;
    if (blockIdx.x == 0) write_plan(tid, cnt, off, split_table, plan, tiles);
  }
  __syncthreads();
  const int base = blockIdx.x * kRouteChunk;
  int ex[kRouteMultiPerThread], rank[kRouteMultiPerThread];
#pragma unroll
  for (int i = 0; i < kRouteMultiPerThread; ++i) {
    const int r = base + i * kRouteThreads + tid;
    ex[i] = E;
    rank[i] = 0;
    if (r < n_routes) {
      ex[i] = local_expert<E>(ids[r], local_start);
      if (ex[i] < E) rank[i] = atomicAdd(&s_loc[ex[i]], 1);
    }
  }
  __syncthreads();
  if (tid < E) s_chunk[tid] = s_loc[tid] > 0 ? atomicAdd(&counts[E + tid], s_loc[tid]) : 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kRouteMultiPerThread; ++i) {
    const int r = base + i * kRouteThreads + tid;
    if (r < n_routes) route_pos[r] = ex[i] < E ? s_base[ex[i]] + s_chunk[ex[i]] + rank[i] : -1;
  }
}

// All routes in one CTA (n_routes <= kRoutePlanMax): route_count_kernel and route_scatter_kernel in one
// launch, counting in shared memory, so there are no global counters to zero first.
template <int E>
__global__ void __launch_bounds__(kRouteThreads) route_plan_kernel(
    const int* __restrict__ ids,
    int n_routes,
    int local_start,
    const uint32_t* __restrict__ split_table,
    int* __restrict__ plan,
    int4* __restrict__ tiles,
    int* __restrict__ route_pos) {
  __shared__ int s_cnt[32], s_base[32];
  const int tid = threadIdx.x;
  if (tid < 32) s_cnt[tid] = 0;
  __syncthreads();
  int ex[kRoutePerThread], rank[kRoutePerThread];
#pragma unroll
  for (int i = 0; i < kRoutePerThread; ++i) {
    const int r = i * kRouteThreads + tid;
    ex[i] = E;
    rank[i] = 0;
    if (r < n_routes) {
      ex[i] = local_expert<E>(ids[r], local_start);
      if (ex[i] < E) rank[i] = atomicAdd(&s_cnt[ex[i]], 1);
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int cnt = s_cnt[tid];
    const int off = exclusive_offset(tid, cnt);
    s_base[tid] = off;
    write_plan(tid, cnt, off, split_table, plan, tiles);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kRoutePerThread; ++i) {
    const int r = i * kRouteThreads + tid;
    if (r < n_routes) route_pos[r] = ex[i] < E ? s_base[ex[i]] + rank[i] : -1;
  }
}

// route_plan_kernel for rank `rank` of a replica bank: kHomeExperts home slots (the experts whose home is
// `rank`, ascending id), then E - kHomeExperts replica slots, under rep_table [kGlobalExperts][3] of (home
// rank, replica rank or -1, replica slot). A replicated expert's routes go whole to one holder, hottest
// first by this call's counts (ties to the lower id): its home or replica rank, whichever has the lower load
// so far (ties home), load being touched experts, started from the unreplicated
// experts. Every rank picks the same holders from the same ids. A table fills each rank's replica slots with
// distinct experts, so it replicates at most kCand, and warp 0 picks with one lane per replicated expert;
// thread e < kGlobalExperts reads expert e's table row, and warps 0 and 1 plan. expert_counts, unless null,
// gets each touched expert's routes in this call added (int32 [kGlobalExperts]; the same on every rank).
template <int E>
__global__ void __launch_bounds__(kRouteThreads) route_plan_replica_kernel(
    const int* __restrict__ ids,
    int n_routes,
    int rank,
    const int* __restrict__ rep_table,
    const uint32_t* __restrict__ split_table,
    int* __restrict__ plan,
    int4* __restrict__ tiles,
    int* __restrict__ route_pos,
    int* __restrict__ expert_counts) {
  constexpr int kCand = kRanks * (E - kHomeExperts);
  static_assert(E > kHomeExperts && kCand <= 32 && kCand % 4 == 0, "one replicated expert per lane of warp 0");
  constexpr int kPlanWarps = (E + 31) / 32;
  constexpr int kExpertWarps = kGlobalExperts / 32;
  constexpr unsigned kAll = 0xffffffffu;
  __shared__ int s_all[kGlobalExperts], s_slot[kGlobalExperts];
  // The replicated experts in id order, e | home rank << 8 | replica rank << 12 | replica slot << 16 | home slot
  // << 24, and their routes; then the touched ones hottest first.
  __shared__ int s_rep[32], s_repcnt[32], s_ordc[32];
  __shared__ __align__(16) int s_key[32];
  __shared__ __align__(16) int s_ord[32];
  __shared__ int s_part[kExpertWarps][kRanks], s_homes[kExpertWarps], s_nrep[kExpertWarps];
  __shared__ int s_cnt[2 * kHomeExperts], s_base[2 * kHomeExperts];
  __shared__ int s_wtot[kPlanWarps], s_ktot[kPlanWarps][kNumClasses];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const unsigned below = (1u << lane) - 1;
  // Before barrier 1, the table alone. info: home rank | (replica rank + 1) << 4 | (replica slot + 1) << 8.
  int info = 0;
  if (tid < kGlobalExperts) {
    const int* row = rep_table + 3 * tid;
    info = row[0] | (row[1] + 1) << 4 | (row[2] + 1) << 8;
    s_all[tid] = 0;
  }
  if (tid < 2 * kHomeExperts) s_cnt[tid] = 0;
  if (tid < 32) s_repcnt[tid] = 0;
  int id[kRoutePerThread];
#pragma unroll
  for (int i = 0; i < kRoutePerThread; ++i) {
    const int r = i * kRouteThreads + tid;
    id[i] = r < n_routes ? ids[r] : -1;
  }
  const int home = info & 15, copy = ((info >> 4) & 15) - 1;
  unsigned mine_m = 0, rep_m = 0;
  if (warp < kExpertWarps) {
    mine_m = __ballot_sync(kAll, home == rank);
    rep_m = __ballot_sync(kAll, copy >= 0);
    if (lane == 0) {
      s_homes[warp] = __popc(mine_m);
      s_nrep[warp] = __popc(rep_m);
    }
  }
  __syncthreads();
  // A route's place among its expert's routes is its place in the expert's one slot.
  int pos[kRoutePerThread];
#pragma unroll
  for (int i = 0; i < kRoutePerThread; ++i)
    pos[i] = static_cast<unsigned>(id[i]) < kGlobalExperts ? atomicAdd(&s_all[id[i]], 1) : 0;
  // Home slots and the replicated experts, each in id order: the earlier warps' totals plus this warp's.
  int home_slot = E, ridx = 0;
  if (warp < kExpertWarps) {
    int hs = 0, rs = 0;
#pragma unroll
    for (int w = 0; w < kExpertWarps; ++w) {
      hs += w < warp ? s_homes[w] : 0;
      rs += w < warp ? s_nrep[w] : 0;
    }
    home_slot = home == rank ? hs + __popc(mine_m & below) : E;
    ridx = rs + __popc(rep_m & below);
    s_slot[tid] = home_slot;
    if (copy >= 0) s_rep[ridx] = tid | home << 8 | copy << 12 | ((info >> 8) - 1) << 16 | home_slot << 24;
  }
  __syncthreads();
  if (warp < kExpertWarps) {
    // Home slots' routes, the replicated experts' routes, each rank's load from its unreplicated experts.
    const int cnt = s_all[tid];
    if (home == rank) s_cnt[home_slot] = cnt;
    if (copy >= 0) s_repcnt[ridx] = cnt;
    const int w = copy < 0 && cnt > 0;
#pragma unroll
    for (int r = 0; r < kRanks; ++r) {
      const int v = __reduce_add_sync(kAll, home == r ? w : 0);
      if (lane == 0) s_part[warp][r] = v;
    }
    if (expert_counts != nullptr && cnt > 0) atomicAdd(expert_counts + tid, cnt);
    named_sync<2, 32 * kExpertWarps>();
    if (warp == 0) {
      // Rank r's load in field r % kPerWord of lo (r < kPerWord) or hi, kBits wide: a rank
      // holds at most kHomeExperts home experts and its replica slots' copies.
      constexpr int kBits = 8, kPerWord = 64 / kBits;
      static_assert(kHomeExperts + kCand / kRanks < 256, "loads fit their fields");
      int part = 0;
      if (lane < kRanks) {
#pragma unroll
        for (int w = 0; w < kExpertWarps; ++w)
          part += s_part[w][lane];
      }
      unsigned long long lo = 0, hi = 0;
#pragma unroll
      for (int r = 0; r < kRanks; ++r) {
        const auto v = static_cast<unsigned long long>(__shfl_sync(kAll, part, r)) << (kBits * (r % kPerWord));
        if (r < kPerWord)
          lo |= v;
        else
          hi |= v;
      }
      // The touched replicated experts hottest first, ties to the lower id (the keys are distinct): each
      // lane's place is the number of larger keys.
      const int rec = s_rep[lane], ccnt = s_repcnt[lane];
      const int n_hot = __popc(__ballot_sync(kAll, ccnt > 0));
      const int key = ccnt > 0 ? ccnt * kGlobalExperts + (kGlobalExperts - 1 - (rec & 255)) : -1;
      s_key[lane] = key;
      __syncwarp();
      int before = 0;
#pragma unroll
      for (int u = 0; u < kCand; u += 4) {
        const int4 k4 = *reinterpret_cast<const int4*>(&s_key[u]);
        before += (k4.x > key) + (k4.y > key) + (k4.z > key) + (k4.w > key);
      }
      if (ccnt > 0) {
        s_ord[before] = rec;
        s_ordc[before] = ccnt;
      }
      __syncwarp();
      int ord[kCand];
#pragma unroll
      for (int u = 0; u < kCand; u += 4) {
        const int4 o4 = *reinterpret_cast<const int4*>(&s_ord[u]);
        ord[u] = o4.x;
        ord[u + 1] = o4.y;
        ord[u + 2] = o4.z;
        ord[u + 3] = o4.w;
      }
      // Holders in that order, in every lane at once; lane s keeps the s-th expert's holder.
      bool my_home = false;
#pragma unroll
      for (int s = 0; s < kCand; ++s) {
        if (s >= n_hot) break;
        const int hm = (ord[s] >> 8) & 15, cp = (ord[s] >> 12) & 15;
        const bool h_lo = kPerWord == kRanks || hm < kPerWord, c_lo = kPerWord == kRanks || cp < kPerWord;
        const int h_at = kBits * (hm & (kPerWord - 1)), c_at = kBits * (cp & (kPerWord - 1));
        constexpr unsigned long long w = 1;
        const int lh = static_cast<int>((h_lo ? lo : hi) >> h_at) & ((1 << kBits) - 1);
        const int lc = static_cast<int>((c_lo ? lo : hi) >> c_at) & ((1 << kBits) - 1);
        const bool at_home = lh <= lc;
        const auto add = w << (at_home ? h_at : c_at);
        if (at_home ? h_lo : c_lo)
          lo += add;
        else
          hi += add;
        if (lane == s) my_home = at_home;
      }
      // A held expert leaves its home slot empty, or takes its replica slot with its routes.
      if (lane < n_hot) {
        const int orec = s_ord[lane], e = orec & 255, ohome = (orec >> 8) & 15;
        const int holder = my_home ? ohome : (orec >> 12) & 15;
        if (holder != rank && ohome == rank) {
          s_slot[e] = E;
          s_cnt[orec >> 24] = 0;
        }
        if (holder == rank && ohome != rank) {
          const int slot = (orec >> 16) & 255;
          s_slot[e] = slot;
          s_cnt[slot] = s_ordc[lane];
        }
      }
    }
    if (warp < kPlanWarps) {
      plan_sync<E>();
      const int cnt = tid < E ? s_cnt[tid] : 0;
      const int off = wide_offset<E>(tid, cnt, s_wtot);
      if (tid < E) s_base[tid] = off;
      write_plan_wide<E>(tid, cnt, off, split_table, plan, tiles, s_ktot);
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kRoutePerThread; ++i) {
    const int r = i * kRouteThreads + tid;
    const int slot = static_cast<unsigned>(id[i]) < kGlobalExperts ? s_slot[id[i]] : E;
    if (r < n_routes) route_pos[r] = slot < E ? s_base[slot] + pos[i] : -1;
  }
}

}  // namespace sglang::nvfp4_experts
