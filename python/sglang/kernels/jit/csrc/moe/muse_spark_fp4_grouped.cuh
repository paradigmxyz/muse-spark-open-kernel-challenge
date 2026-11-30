// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache
// License 2.0. Submitted by alygg77 under the Apache License 2.0 with this notice retained.
//
// Grouped NVFP4 x BF16 routed expert GEMMs (32 local experts, K = 4096), both in one persistent sm_90 kernel.
// convert8 decodes the layout of repack_fp4_weight_for_grouped_moe (srt/layers/muse_spark/muse_spark_fp4_grouped_moe.py).

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#error "muse_spark_fp4_grouped.cuh needs sm_90 (wgmma, TMA and cvt.rn.f16x2.e4m3x2)"
#endif

namespace sglang {
namespace muse_spark_fp4 {

inline constexpr int kLocalExperts = 32;
inline constexpr int kTopK = 8;
inline constexpr int kHidden = 4096;
inline constexpr int KS = 64;       // k-stages of 64 elements (K = 4096)
inline constexpr int WBLK = 4608;   // bytes per (ntile, kstage) weight block: 4096 code bytes + 512 scale bytes
inline constexpr int SLOT = 43008;  // bytes per ring slot (1024-aligned): fits kps k-stages of any tile size
inline constexpr int NSLOT = 4;
inline constexpr int kSmemBytes = 227 * 1024;
inline constexpr int kFirstConsumer = 128;

SGL_DEVICE void pdl_enter() {
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();
}

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}

SGL_DEVICE void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar) : "memory");
}

SGL_DEVICE void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}

SGL_DEVICE void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}

SGL_DEVICE void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}

SGL_DEVICE void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}

SGL_DEVICE void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

SGL_DEVICE void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int N>
SGL_DEVICE void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

SGL_DEVICE void named_bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

SGL_DEVICE float silu(float x) {
  return x / (1.0f + expf(-x));
}

SGL_DEVICE uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= static_cast<uint64_t>((saddr & 0x3FFFF) >> 4);
  d |= static_cast<uint64_t>(1) << 16;
  d |= static_cast<uint64_t>(1024 >> 4) << 32;  // SBO: 8 rows x 128 B
  d |= static_cast<uint64_t>(1) << 62;          // SWIZZLE_128B
  return d;
}

#define MUSE_FP4_D4(b) "+f"(d[(b)]), "+f"(d[(b) + 1]), "+f"(d[(b) + 2]), "+f"(d[(b) + 3])
#define MUSE_FP4_D16(b) MUSE_FP4_D4(b), MUSE_FP4_D4((b) + 4), MUSE_FP4_D4((b) + 8), MUSE_FP4_D4((b) + 12)
#define MUSE_FP4_R0 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
#define MUSE_FP4_R1 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define MUSE_FP4_R2 "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define MUSE_FP4_R3 "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define MUSE_FP4_R4 "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define MUSE_FP4_R5 "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define MUSE_FP4_R6 "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111"
#define MUSE_FP4_R7 "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
#define MUSE_FP4_R2_ALL MUSE_FP4_R0 ", " MUSE_FP4_R1
#define MUSE_FP4_R4_ALL MUSE_FP4_R2_ALL ", " MUSE_FP4_R2 ", " MUSE_FP4_R3
#define MUSE_FP4_INPUTS "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d)

template <int N>
SGL_DEVICE void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);

template <>
SGL_DEVICE void wgmma_rs<8>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : MUSE_FP4_D4(0)
      : MUSE_FP4_INPUTS);
}

template <>
SGL_DEVICE void wgmma_rs<16>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, "
      "p, 1, 1, 0;\n}\n"
      : MUSE_FP4_D4(0), MUSE_FP4_D4(4)
      : MUSE_FP4_INPUTS);
}

template <>
SGL_DEVICE void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {" MUSE_FP4_R0
      "}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : MUSE_FP4_D16(0)
      : MUSE_FP4_INPUTS);
}

template <>
SGL_DEVICE void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" MUSE_FP4_R2_ALL
      "}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : MUSE_FP4_D16(0), MUSE_FP4_D16(16)
      : MUSE_FP4_INPUTS);
}

template <>
SGL_DEVICE void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {" MUSE_FP4_R4_ALL
      "}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : MUSE_FP4_D16(0), MUSE_FP4_D16(16), MUSE_FP4_D16(32), MUSE_FP4_D16(48)
      : MUSE_FP4_INPUTS);
}

template <>
SGL_DEVICE void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {" MUSE_FP4_R4_ALL ", " MUSE_FP4_R4
      "}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
      : MUSE_FP4_D16(0), MUSE_FP4_D16(16), MUSE_FP4_D16(32), MUSE_FP4_D16(48), MUSE_FP4_D16(64)
      : MUSE_FP4_INPUTS);
}

template <>
SGL_DEVICE void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {" MUSE_FP4_R4_ALL ", " MUSE_FP4_R4 ", " MUSE_FP4_R5
      "}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : MUSE_FP4_D16(0), MUSE_FP4_D16(16), MUSE_FP4_D16(32), MUSE_FP4_D16(48), MUSE_FP4_D16(64), MUSE_FP4_D16(80)
      : MUSE_FP4_INPUTS);
}

template <>
SGL_DEVICE void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {" MUSE_FP4_R4_ALL ", " MUSE_FP4_R4 ", " MUSE_FP4_R5
      ", " MUSE_FP4_R6 ", " MUSE_FP4_R7 "}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : MUSE_FP4_D16(0),
        MUSE_FP4_D16(16),
        MUSE_FP4_D16(32),
        MUSE_FP4_D16(48),
        MUSE_FP4_D16(64),
        MUSE_FP4_D16(80),
        MUSE_FP4_D16(96),
        MUSE_FP4_D16(112)
      : MUSE_FP4_INPUTS);
}

#undef MUSE_FP4_D4
#undef MUSE_FP4_D16
#undef MUSE_FP4_R0
#undef MUSE_FP4_R1
#undef MUSE_FP4_R2
#undef MUSE_FP4_R3
#undef MUSE_FP4_R4
#undef MUSE_FP4_R5
#undef MUSE_FP4_R6
#undef MUSE_FP4_R7
#undef MUSE_FP4_R2_ALL
#undef MUSE_FP4_R4_ALL
#undef MUSE_FP4_INPUTS

SGL_DEVICE uint32_t bf162_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}

SGL_DEVICE __nv_bfloat162 u32_bf162(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}

// Two E4M3 block scales (low byte: row g, high byte: row g+8) to bf16x2 of scale * 2^119, any E4M3 value but NaN.
// The repack zeroes the codes of a zero-scale block, so the bf16 of byte 0 (2^104, not 0) only ever multiplies 0.
SGL_DEVICE uint32_t scale_pair_exact(uint32_t s2) {
  uint32_t h2;
  asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));
  // f16 (exact for every e4m3 value) to bf16 with the exponent rebiased by 112 + 119.
  return ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
}

// The scale pair of one k16 step from the 32-bit word holding two steps' pairs. For a normal E4M3 byte b the bf16 bits
// of value * 2^119 are exactly (b << 4) + 0x7780; m16 is opaque so the multiply stays IMAD on the FMA pipe.
template <bool kFastScale>
SGL_DEVICE uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16) {
  if constexpr (kFastScale) {
    return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
  } else {
    return scale_pair_exact((w >> (16 * hi)) & 0xFFFF);
  }
}

// 8 E2M1 codes to 4 bf16x2 A-fragment registers (scaled). A register half holds (sign << 15 | magnitude << 6), which as
// bf16 bits is exactly e2m1 * 2^-126 (subnormal for magnitude 1), times scale * 2^119. Bit positions in q (m0, m1, m2,
// sign), written by the repack:
//   a0: code A (6, 7, 8, 15),   code B (22, 23, 24, 31)
//   a1: code A (2, 3, 4, 11),   code B (18, 19, 20, 27)
//   a2: code A (28, 29, 30, 5), code B (12, 13, 14, 21)
//   a3: code A (0, 1, 26, 9),   code B (16, 17, 10, 25)
SGL_DEVICE void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16, uint32_t m64) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}

struct Args {
  const uint8_t* wrep;  // [E][NT][KS][WBLK]
  const uint8_t* xt;    // activations in tile layout (byte base; a tile starting at row r0 is at r0 * 8192)
  const int4* tiles;    // (expert, row0, n, 0)
  const int* ntiles;    // device scalar
  const float* gscale;  // [E]
  uint8_t* out;         // gated: tile layout (bytes); else row-major bf16 [rows, 4096]
  const long long* rdst;  // GEMM2 of the FINE kernel, or null: per out row its pair-row address (0: a pad row)
  int NT;
  int* counter;           // persistent kernel work queue (zeroed before launch)
  uint32_t mul16, mul64;  // 16 and 64 from the host: ptxas cannot fold them, so the multiplies stay IMAD
};

struct FusedArgs {
  Args g1, g2;  // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)
  int* done;    // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)
  int flags;    // 4: the row split's two-warpgroup grid; bits 1 and 2 are never set but are tested at runtime (see the producer loop)
};

inline constexpr int kKps32 = 4;
inline constexpr int kKps64 = 2;
inline constexpr int kKps128 = 2;
SGL_DEVICE int kps_for(int n) {
  return n >= 160 ? 1 : (n <= 32 ? kKps32 : (n <= 64 ? kKps64 : kKps128));
}

static_assert(kKps32 * (32 * 128 + WBLK) <= SLOT && 64 % kKps32 == 0, "kKps32: stage does not fit a ring slot");
inline constexpr int kNarrowSlots = 6;
inline constexpr int kNarrowSlotBytes = kKps32 * (32 * 128 + WBLK);
inline constexpr int kRowSplitSlots = 3;
inline constexpr int kRowSplitSlotBytes = kKps32 * (32 * 128 + 2 * WBLK);
static_assert(kKps64 * (64 * 128 + WBLK) <= SLOT && 64 % kKps64 == 0, "kKps64: stage does not fit a ring slot");
static_assert(kKps128 * (128 * 128 + WBLK) <= SLOT && 64 % kKps128 == 0, "kKps128: stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");

SGL_DEVICE void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;  // base + 244
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = reinterpret_cast<long long>(dst);
  e[1] = reinterpret_cast<long long>(done);
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}

SGL_DEVICE void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

template <int N, bool kFastScale, int kSlots = NSLOT, int kSlotBytes = SLOT, int kWG = 2, bool kRows = false>
SGL_DEVICE void consumer_item(
    const Args& p,
    uint8_t* ring,
    uint8_t* stg,
    uint32_t bars,
    int& slot,
    uint32_t& ph,
    int e,
    int row0,
    int ntile,
    bool gated,
    int* done,
    volatile long long* pubq) {
  const uint32_t m16 = N <= 64 ? p.mul16 : 16u;
  const uint32_t m64 = N <= 64 ? p.mul64 : 64u;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? kKps32 : (N <= 64 ? kKps64 : kKps128));
  constexpr int XB = N * 128;  // X bytes per k-stage
  const int ctid = threadIdx.x - kFirstConsumer;
  constexpr int kCT = kWG * 128;  // consumer threads
  const int nto = kWG == 4 ? ctid >> 8 : 0, wg = kWG == 4 ? (ctid >> 7) & 1 : ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  constexpr bool GROUP4 = N <= 128 && (kWG == 2 || N == 32);
  constexpr int NACC = GROUP4 && kWG == 2 ? (N <= 32 ? 4 : 2) : 1;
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
  const int woff = nto * KPS * WBLK + ((wg * 4 + w) * 32 + lane) * 16;
  const int soff = nto * KPS * WBLK + 4096 + ((wg * 4 + w) * 8 + g) * 8;
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * kSlotBytes + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * kSlotBytes + KPS * XB + soff);
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * kSlotBytes;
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
      const uint64_t desc = dbase + static_cast<uint64_t>((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel<kFastScale>(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_rs<N>(
              NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc)) : NACC > 1 && (kk & 1) ? acc2 : acc,
              afrag[(kk & 1) * 4 + j],
              desc + 2 * j,
              1);
        wg_commit();
        wg_wait<1>();
        if (kk == 0 && prev >= 0) mbar_arrive(bars + 8 * kSlots + 8 * prev);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel<kFastScale>(sw, j & 1, m16), afrag[j & 1], m16, m64);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(bars + 8 * kSlots + 8 * prev);
        }
      }
    }
    prev = slot;
    if (++slot == kSlots) {
      slot = 0;
      ph ^= 1;
    }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * kSlots + 8 * prev);
  if constexpr (NACC > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
      acc[i] += acc2[i];
  }
  const float cs = p.gscale[e] * 128.f;  // weights were scaled by 2^-7
  if (pubq && ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, kCT);  // previous item's copy-out is done with the staging buffer
  if (gated) {
    const int q = wg * 4 + w;
    if constexpr (N < 32) {  // one or two 8-token groups
#pragma unroll
      for (int jj = 0; jj < N / 8; ++jj) {
        const float h0 = silu(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);
        const float h1 = silu(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);
        const int rr = lane & 7;
        asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};"
                     ::"r"(smem_u32(stg + nto * N * 128 + (8 * jj + rr) * 128 + ((q ^ rr) << 4))),
                     "r"(bf162_u32(__floats2bfloat162_rn(h0, h1)))
                     : "memory");
      }
    }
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
      const uint32_t addr = smem_u32(stg + nto * N * 128 + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
                   "r"(r[0]),
                   "r"(r[1]),
                   "r"(r[2]),
                   "r"(r[3])
                   : "memory");
    }
    if (pubq) {  // the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar_sync(1, kCT);
      if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 64 * kWG);
    } else {
      named_bar_sync(1, kCT);
      uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
      const uint4* src = reinterpret_cast<const uint4*>(stg);
      for (int i = ctid; i < N * 8; i += 256)
        dst[i] = src[i];
      if (done) {
        __threadfence();
        named_bar_sync(1, kCT);
        if (ctid == 0) atomicAdd(done, 1);
      }
    }
  } else {
    const int c0 = (wg * 4 + w) * 16 + g;
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, kCT);  // (half 0 was copied out by the consumers themselves)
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
          constexpr int kPitch = kWG * 136;  // a token row of the kWG / 2 ntiles' outputs + 16 B
          const uint32_t addr = smem_u32(stg + tl * kPitch + (nto * 128 + (wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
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
            __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * kWG * 136) + nto * 128;
            r[c0] = __float2bfloat16_rn(acc[ai] * cs);
            r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);
          }
        }
      }
      constexpr int ntok = 8 * NJ;
      if (pubq && half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, kCT);
        if (ctid == 0) enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, kWG / 2, ntok);
      } else {
        named_bar_sync(1, kCT);
        for (int i = ctid; i < ntok * 16; i += 256) {
          const int tl = i >> 4, c = i & 15;
          if constexpr (kRows) {
            const size_t r = row0 + half * 128 + tl;
            uint8_t* d = p.rdst ? reinterpret_cast<uint8_t*>(p.rdst[r]) : p.out + r * 8192;
            if (d) *reinterpret_cast<uint4*>(d + ntile * 256 + c * 16) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
          } else {
            *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
                *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
          }
        }
      }
    };
    gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
    if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();
  }
}

template <int FINE, bool kFastScale, int kSlots = NSLOT, int kSlotBytes = SLOT, int kWG = 2>
__global__ void __launch_bounds__(128 * (kWG + 1), 1) moe_fused_persistent(FusedArgs fa) {
  static_assert(kSlotBytes % 1024 == 0 && kKps32 * (32 * 128 + kWG / 2 * WBLK) <= kSlotBytes, "ring slot size");
  static_assert(16 * kSlots + 32 <= 240, "ring barriers overlap the copy-out queue");
  constexpr int kStg = kWG == 4 ? 64 * 544 : kSlots == NSLOT ? 128 * 272 : 32 * 272;
  static_assert(2048 + kSlots * kSlotBytes + kStg <= kSmemBytes, "ring depth");
  constexpr bool kNarrow = kSlots != NSLOT;
  pdl_enter();
  if (kWG == 4 ? fa.g1.ntiles[1] > 64 : (fa.flags & 4) && fa.g1.ntiles[1] <= 64) return;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * kSlots;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t* ring = base + 1024;
  uint8_t* stg = ring + kSlots * kSlotBytes;
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    for (int s = 0; s < kSlots; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * kSlots + 8 * s, 128 * kWG);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, 128 * kWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int nt = *fa.g1.ntiles, n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < kFirstConsumer) {
    if constexpr (kWG == 4) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n");  // 128 * 64 + 512 * 104 = 640 * 96 at launch
    } else {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    }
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
        const int kps = kWG == 4 ? (n <= 32 ? kKps32 : kKps64) : kNarrow ? kKps32 : kps_for(n);
        const uint32_t xb = n * 128;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * (kWG / 2) * KS) * WBLK;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        prefetch_l2(wsrc, kps * WBLK);  // a head start while the previous item's last stages are consumed
        if (kWG == 4) prefetch_l2(wsrc + KS * WBLK, kps * WBLK);  // the second ntile's weights
        for (int it = 0; it < KS / kps; ++it) {
          if (it + 1 < KS / kps) prefetch_l2(wsrc + (size_t)(it + 1) * kps * WBLK, kps * WBLK);
          if (kWG == 4 && it + 1 < KS / kps) prefetch_l2(wsrc + (size_t)(KS + (it + 1) * kps) * WBLK, kps * WBLK);
          mbar_wait(bars + 8 * kSlots + 8 * slot, ph ^ 1);
          const uint32_t full = bars + 8 * slot;
          const bool lx = !(fa.flags & 1) || it < kSlots, lw = !(fa.flags & 2) || it < kSlots;
          mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? kWG / 2 * kps * WBLK : 0) + (!lx && !lw ? 16 : 0));
          const uint32_t dst = smem_u32(ring + slot * kSlotBytes);
          if (lx) bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          if (lw) bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
          if (kWG == 4 && lw) bulk_g2s(dst + kps * (xb + WBLK), wsrc + (size_t)(KS + it * kps) * WBLK, kps * WBLK, full);
          if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);
          if (++slot == kSlots) {
            slot = 0;
            ph ^= 1;
          }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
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
          } else if (FINE != 0 && fa.g2.rdst) {  // GEMM2 rows of 256 bytes to their pair rows, pad rows skipped
            const size_t off = dst - fa.g2.out;
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              const long long a = fa.g2.rdst[(off >> 13) + tl];
              if (a) *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(a) + (off & 8191) + c * 16) =
                  *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          } else if (kWG == 2 || kind == 1) {
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) =
                  *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          } else {  // kind 2: rows of 512 bytes (544-byte pitch)
            for (int i = lane; i < amount * 32; i += 32) {
              *reinterpret_cast<uint4*>(dst + (size_t)(i >> 5) * 8192 + (i & 31) * 16) =
                  *reinterpret_cast<const uint4*>(stg + (i >> 5) * 544 + (i & 31) * 16);
            }
          }
          __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          if (lane == 0 && d != nullptr) {
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
            asm volatile("fence.proxy.async.global;" ::: "memory");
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
    if constexpr (kWG == 4) {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n");
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    }
    int k = 0;
    uint32_t iph = 0;
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 128 * kWG);
      mbar_arrive(ibar + 16 + 8 * k);
      if (item >= nitems) {
        if (threadIdx.x == kFirstConsumer) {  // the publisher drains the queue and exits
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
      if constexpr (kWG == 4) {
        switch (ti.z) {
          case 8:
            consumer_item<8, kFastScale, kSlots, kSlotBytes, 4>(p, ring, stg, bars, slot, ph, ti.x, ti.y, 2 * ntile, first, dn, pubq);
            break;
          case 16:
            consumer_item<16, kFastScale, kSlots, kSlotBytes, 4>(p, ring, stg, bars, slot, ph, ti.x, ti.y, 2 * ntile, first, dn, pubq);
            break;
          case 32:
            consumer_item<32, kFastScale, kSlots, kSlotBytes, 4>(p, ring, stg, bars, slot, ph, ti.x, ti.y, 2 * ntile, first, dn, pubq);
            break;
          default:
            consumer_item<64, kFastScale, kSlots, kSlotBytes, 4>(p, ring, stg, bars, slot, ph, ti.x, ti.y, 2 * ntile, first, dn, pubq);
            break;
        }
      } else if constexpr (kNarrow) {  // every tile has 32 rows
        consumer_item<32, kFastScale, kSlots, kSlotBytes>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq);
      } else {
        switch (ti.z) {
          case 32:
            consumer_item<32, kFastScale>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq);
            break;
          case 64:
            consumer_item<64, kFastScale>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq);
            break;
          case 128:
            consumer_item<128, kFastScale>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq);
            break;
          case 160:
            if constexpr (FINE != 0) {
              consumer_item<160, kFastScale, NSLOT, SLOT, 2, true>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq);
            }
            break;
          case 192:
            if constexpr (FINE != 0) {
              consumer_item<192, kFastScale, NSLOT, SLOT, 2, true>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq);
            }
            break;
          default:
            consumer_item<256, kFastScale, NSLOT, SLOT, 2, FINE != 0>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq);
            break;
        }
      }
    }
  }
}

SGL_DEVICE int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (fine == 2 && r <= 16) return r <= 8 ? 8 : 16;  // row split, no expert over 64 rows
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (r <= 128) return 128;
  if (fine && r <= 160) return 160;
  if (fine && r <= 192) return 192;
  return 256;
}

SGL_DEVICE void rem_tiles(int r, int fine, int& na, int& nb) {
  if (!fine && r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128, 0);
  } else {
    na = rem_tile(r, fine);
    nb = 0;
  }
}

SGL_DEVICE void
plan_warp(const int* __restrict__ counts, int4* __restrict__ tiles, int* __restrict__ ntiles, int fine, int e) {
  const int c = counts[e];
  const int full = c >> 8, r = c & 255;
  int nr, nb;  // remainder tile widths (nb: second remainder tile or 0)
  rem_tiles(r, fine, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
  int cnt[10];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k || (k == 7 && nr && nr < 32)) + (nb == 256 - 32 * k);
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
  const int most = __reduce_max_sync(0xffffffffu, c);
  if (e == 31) {
    ntiles[0] = tot[9];
    ntiles[1] = most;  // routes of the busiest expert
  }
  int cbase[8];
  {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      cbase[k] = (k == 6) ? 0 : acc;
      acc = (k == 5) ? 0 : acc + tot[1 + k];
    }
  }
  const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6];
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i)
    tiles[p256 + i] = make_int4(e, r0 + 256 * i, 256, 0);
  if (nr == 256) tiles[p256 + full] = make_int4(e, r0 + 256 * full, 256, 0);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k) tiles[cbase[k] + incl[1 + k] - 1] = make_int4(e, r0 + 256 * full, nr, 0);
  if (nr == 64) tiles[B + cbase[6] + incl[7] - 1] = make_int4(e, r0 + 256 * full, 64, 0);
  if (nr && nr <= 32) tiles[B + cbase[7] + incl[8] - 1] = make_int4(e, r0 + 256 * full, nr, 0);
  if (nb == 64) tiles[B + cbase[6] + incl[7] - 1] = make_int4(e, r0 + 256 * full + nr, 64, 0);
  if (nb == 32) tiles[B + cbase[7] + incl[8] - 1] = make_int4(e, r0 + 256 * full + nr, 32, 0);
}

inline constexpr int kPadFillParts = 8;  // pad-fill blocks per expert (fewer blocks: the grid fits one wave at small T)

__global__ void __launch_bounds__(256, 1) moe_gather_kernel(
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ gw,
    const int* __restrict__ lid,
    const int* __restrict__ pos,
    const int* __restrict__ counts,
    uint8_t* __restrict__ xt,
    int* __restrict__ rrow,
    int T,
    float eps,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    int fine,
    long long* __restrict__ rdst,
    const long long* __restrict__ owner_bases,
    int rows_per_owner) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[8];
  __shared__ int off_s[32], fine_s;
  if (tid < 32) {
    const int c = counts[tid];
    const bool few = fine == 2 && T <= 32 && __popc(__ballot_sync(0xffffffffu, c > 0)) < 7;
    if (fine == 2 && (few || __reduce_max_sync(0xffffffffu, c) > 64)) fine = 0;
    if (tid == 0) fine_s = fine;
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
    if (blockIdx.x == 0) plan_warp(counts, tiles, ntiles, fine, tid);
    if (blockIdx.x == 0 && few && tid == 31) ntiles[1] = 256;  // and the two-warpgroup grid runs it
  }
  const int* offsets = off_s;
  if (tok >= T) {
    __syncthreads();
    fine = fine_s;
    const int idx = tok - T, e = idx / kPadFillParts, part = idx % kPadFillParts;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += kPadFillParts) {
        if (rdst && tid == 0) rdst[r0 + lr] = 0;
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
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
      // Pair row (token, k) of the token's owner: [rows_per_owner][8][4096] bf16 from its base.
      if (rdst) rdst[row0 + lr] = owner_bases[tok / rows_per_owner] + ((long long)(tok % rows_per_owner) * kTopK + k) * 8192;
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
  }
  float f[16];
  const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 a = __bfloat1622float2(h0[i]), b = __bfloat1622float2(h1[i]);
    f[2 * i] = a.x;
    f[2 * i + 1] = a.y;
    f[8 + 2 * i] = b.x;
    f[8 + 2 * i + 1] = b.y;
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
  const float rr = rsqrtf(tot / 4096.f + eps);
  uint32_t outw[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gw + tid * 16 + 4 * i));
    const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
    const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
    __nv_bfloat162 a = __floats2bfloat162_rn(f[4 * i] * rr * g0.x, f[4 * i + 1] * rr * g0.y);
    __nv_bfloat162 b = __floats2bfloat162_rn(f[4 * i + 2] * rr * g1.x, f[4 * i + 3] * rr * g1.y);
    outw[2 * i] = bf162_u32(a);
    outw[2 * i + 1] = bf162_u32(b);
  }
  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];  // (written before the reduction's __syncthreads)
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

inline constexpr int kRouteWarps = 16;  // arbitrary split of tokens into warps; 16 measured no worse than 32

__global__ void __launch_bounds__(kRouteWarps * 32) moe_route_pairs_kernel(
    const int* __restrict__ ids,
    int offset,
    int* __restrict__ lid,
    int* __restrict__ pos,
    int* __restrict__ cnt,
    int T) {
  pdl_enter();
  __shared__ int s_cnt[32], s_base[32];
  const int t = blockIdx.x * kRouteWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
  __syncthreads();
  int loc = 0, lpos = 0;
  bool local = false;
  if (t < T && lane < 8) {
    const int e = ids[t * 8 + lane];
    loc = e - offset;
    local = e >= 0 && loc >= 0 && loc < kLocalExperts;
    if (local) lpos = atomicAdd(&s_cnt[loc], 1);
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int c = s_cnt[threadIdx.x];
    s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
  }
  __syncthreads();
  if (t < T && lane < 8) {
    lid[t * 8 + lane] = local ? loc : -1;
    pos[t * 8 + lane] = local ? s_base[loc] + lpos : 0;
  }
}

inline void route_pairs(
    tvm::ffi::TensorView ids,
    int64_t offset,
    tvm::ffi::TensorView lid,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView cnt) {
  using namespace host;
  SymbolicSize T = {"num_tokens"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, int64_t{kTopK}})  //
      .with_dtype<int32_t>()
      .with_device<kDLCUDA>(device_)
      .verify(ids)
      .verify(lid)
      .verify(pos);
  TensorMatcher({int64_t{kLocalExperts}}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(cnt);
  const auto num_tokens = static_cast<int32_t>(T.unwrap());
  LaunchKernel(static_cast<uint32_t>(div_ceil(num_tokens, kRouteWarps)), kRouteWarps * 32, device_.unwrap())
      .enable_pdl(true)(
          moe_route_pairs_kernel,
          static_cast<const int*>(ids.data_ptr()),
          static_cast<int>(offset),
          static_cast<int*>(lid.data_ptr()),
          static_cast<int*>(pos.data_ptr()),
          static_cast<int*>(cnt.data_ptr()),
          num_tokens);
}

__global__ void __launch_bounds__(kRouteWarps * 32) moe_route_pairs_one_block_kernel(
    const int* __restrict__ ids,
    int offset,
    int* __restrict__ lid,
    int* __restrict__ pos,
    int* __restrict__ cnt,
    int* __restrict__ zero,
    int num_zero,
    int T) {
  pdl_enter();
  __shared__ int s_cnt[kLocalExperts];
  if (threadIdx.x < kLocalExperts) s_cnt[threadIdx.x] = 0;
  for (int i = threadIdx.x; i < num_zero; i += blockDim.x)
    zero[i] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < T * kTopK; i += blockDim.x) {
    const int e = ids[i], loc = e - offset;
    const bool local = e >= 0 && loc >= 0 && loc < kLocalExperts;
    lid[i] = local ? loc : -1;
    pos[i] = local ? atomicAdd(&s_cnt[loc], 1) : 0;
  }
  __syncthreads();
  if (threadIdx.x < kLocalExperts) cnt[threadIdx.x] = s_cnt[threadIdx.x];
}

inline void route_pairs_one_block(
    tvm::ffi::TensorView ids,
    int64_t offset,
    tvm::ffi::TensorView lid,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView cnt,
    tvm::ffi::TensorView zero) {
  using namespace host;
  SymbolicSize T = {"num_tokens"}, Z = {"num_zero"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, int64_t{kTopK}})  //
      .with_dtype<int32_t>()
      .with_device<kDLCUDA>(device_)
      .verify(ids)
      .verify(lid)
      .verify(pos);
  TensorMatcher({int64_t{kLocalExperts}}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(cnt);
  TensorMatcher({Z}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(zero);
  LaunchKernel(1, kRouteWarps * 32, device_.unwrap())
      .enable_pdl(true)(
          moe_route_pairs_one_block_kernel,
          static_cast<const int*>(ids.data_ptr()),
          static_cast<int>(offset),
          static_cast<int*>(lid.data_ptr()),
          static_cast<int*>(pos.data_ptr()),
          static_cast<int*>(cnt.data_ptr()),
          static_cast<int*>(zero.data_ptr()),
          static_cast<int>(Z.unwrap()),
          static_cast<int>(T.unwrap()));
}

inline constexpr int kCombineThreads = 512;  // 8 columns per thread

// Sums the token's normed, score-weighted routes in slot order, as the Triton combine does. One block per token and
// per SM (102 registers): the caller keeps it to a single wave.
template <bool kWeightFirst>
__global__ void __launch_bounds__(kCombineThreads) moe_combine_kernel(
    const __nv_bfloat16* __restrict__ y,
    const int* __restrict__ rrow,
    const int* __restrict__ lid,
    const float* __restrict__ w,
    const __nv_bfloat16* __restrict__ nw,
    __nv_bfloat16* __restrict__ out,
    float eps) {
  pdl_enter();
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float red[kTopK][kCombineThreads / 32];
  float g[8];
  {
    const uint4 gv = *reinterpret_cast<const uint4*>(nw + tid * 8);
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(gh[i]);
      g[2 * i] = f.x;
      g[2 * i + 1] = f.y;
    }
  }
  bool live[kTopK];
  float x[kTopK][8];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    live[k] = lid[t * kTopK + k] >= 0;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (live[k]) v = *reinterpret_cast<const uint4*>(y + (size_t)rrow[t * kTopK + k] * kHidden + tid * 8);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      x[k][2 * i] = kWeightFirst ? f.x * g[2 * i] : f.x;
      x[k][2 * i + 1] = kWeightFirst ? f.y * g[2 * i + 1] : f.y;
    }
  }
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      ss += x[k][i] * x[k][i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[k][warp] = ss;
  }
  __syncthreads();
  float acc[8] = {};
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    if (!live[k]) continue;
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < kCombineThreads / 32; ++i)
      tot += red[k][i];
    const float r = rsqrtf(tot / kHidden + eps), wk = w[t * kTopK + k];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc[i] += (kWeightFirst ? x[k][i] * r : x[k][i] * r * g[i]) * wk;
  }
  uint4 o;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    ow[i] = bf162_u32(__floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]));
  *reinterpret_cast<uint4*>(out + (size_t)t * kHidden + tid * 8) = o;
}

/**
 * \brief Post-expert norm and weighted sum of each token's local routes (decode-sized batches).
 *
 * \param y            [rows, 4096] bf16 expert outputs, row-major
 * \param rrow,lid     int32 [T, 8] from gather_plan and route_pairs
 * \param w            fp32 [T, 8] router scores
 * \param norm_weight  [4096] bf16 post-expert norm weight
 * \param out          [T, 4096] bf16 output; a token with no local route gets zeros
 * \param eps          RMSNorm eps
 * \param weight_first multiply by the norm weight before the RMS (Muse's post-expert norm) instead of after
 */
inline void combine(
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView rrow,
    tvm::ffi::TensorView lid,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView norm_weight,
    tvm::ffi::TensorView out,
    double eps,
    bool weight_first) {
  using namespace host;
  SymbolicSize T = {"num_tokens"}, rows = {"rows"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({rows, int64_t{kHidden}}).with_dtype<bf16_t>().with_device<kDLCUDA>(device_).verify(y);
  TensorMatcher({T, int64_t{kTopK}})  //
      .with_dtype<int32_t>()
      .with_device<kDLCUDA>(device_)
      .verify(rrow)
      .verify(lid);
  TensorMatcher({T, int64_t{kTopK}}).with_dtype<fp32_t>().with_device<kDLCUDA>(device_).verify(w);
  TensorMatcher({int64_t{kHidden}}).with_dtype<bf16_t>().with_device<kDLCUDA>(device_).verify(norm_weight);
  TensorMatcher({T, int64_t{kHidden}}).with_dtype<bf16_t>().with_device<kDLCUDA>(device_).verify(out);
  const auto launch = [&](auto kernel) {
    LaunchKernel(static_cast<uint32_t>(T.unwrap()), kCombineThreads, device_.unwrap())
        .enable_pdl(true)(
            kernel,
            static_cast<const bf16_t*>(y.data_ptr()),
            static_cast<const int*>(rrow.data_ptr()),
            static_cast<const int*>(lid.data_ptr()),
            static_cast<const fp32_t*>(w.data_ptr()),
            static_cast<const bf16_t*>(norm_weight.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            static_cast<float>(eps));
  };
  if (weight_first) {
    launch(moe_combine_kernel<true>);
  } else {
    launch(moe_combine_kernel<false>);
  }
}

/**
 * \brief Normalize the expert input, write it into the tile layout and build the tile plan.
 *
 * \param p                [T, 4096] bf16 expert input
 * \param pre_norm_weight  [4096] bf16 effective pre-expert-norm weight
 * \param lid,pos          int32 [T, 8] from route_pairs
 * \param counts           int32 [32] per-expert route counts
 * \param xt               [rows, 4096] bf16 output in tile layout
 * \param rrow             int32 [T, 8] output, row of each local route or -1
 * \param tiles            int32 [max_tiles, 4] output tile list
 * \param ntiles           int32 [1] output tile count
 * \param eps              RMSNorm eps of the pre-expert norm
 * \param fine             remainder tiles round to 32 rows; must match the launch of fused; 2: row split's 8 / 16 too
 * \param row_dst          int64 [rows] output when rows_per_owner > 0: each row's pair-row address, 0 for pad rows
 * \param owner_bases      int64 per owner: base address of its [rows_per_owner][8][4096] bf16 pair rows
 */
inline void gather_plan(
    tvm::ffi::TensorView p,
    tvm::ffi::TensorView pre_norm_weight,
    tvm::ffi::TensorView lid,
    tvm::ffi::TensorView pos,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView xt,
    tvm::ffi::TensorView rrow,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView ntiles,
    double eps,
    int64_t fine,
    tvm::ffi::TensorView row_dst,
    tvm::ffi::TensorView owner_bases,
    int64_t rows_per_owner) {
  using namespace host;
  SymbolicSize T = {"num_tokens"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, int64_t{kHidden}}).with_dtype<bf16_t>().with_device<kDLCUDA>(device_).verify(p);
  TensorMatcher({int64_t{kHidden}}).with_dtype<bf16_t>().with_device<kDLCUDA>(device_).verify(pre_norm_weight);
  TensorMatcher({T, int64_t{kTopK}})  //
      .with_dtype<int32_t>()
      .with_device<kDLCUDA>(device_)
      .verify(lid)
      .verify(pos)
      .verify(rrow);
  TensorMatcher({int64_t{kLocalExperts}}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(counts);
  SymbolicSize rows = {"rows"}, max_tiles = {"max_tiles"};
  TensorMatcher({rows, int64_t{kHidden}}).with_dtype<bf16_t>().with_device<kDLCUDA>(device_).verify(xt);
  TensorMatcher({max_tiles, int64_t{4}}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(tiles);
  TensorMatcher({int64_t{2}}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(ntiles);
  const bool pairs = rows_per_owner > 0;
  if (pairs) {
    SymbolicSize owners = {"owners"};
    TensorMatcher({rows}).with_dtype<int64_t>().with_device<kDLCUDA>(device_).verify(row_dst);
    TensorMatcher({owners}).with_dtype<int64_t>().with_device<kDLCUDA>(device_).verify(owner_bases);
  }
  const auto num_tokens = static_cast<int32_t>(T.unwrap());
  LaunchKernel(static_cast<uint32_t>(num_tokens + kLocalExperts * kPadFillParts), 256, device_.unwrap())
      .enable_pdl(true)(
          moe_gather_kernel,
          static_cast<const bf16_t*>(p.data_ptr()),
          static_cast<const bf16_t*>(pre_norm_weight.data_ptr()),
          static_cast<const int*>(lid.data_ptr()),
          static_cast<const int*>(pos.data_ptr()),
          static_cast<const int*>(counts.data_ptr()),
          static_cast<uint8_t*>(xt.data_ptr()),
          static_cast<int*>(rrow.data_ptr()),
          num_tokens,
          static_cast<float>(eps),
          static_cast<int4*>(tiles.data_ptr()),
          static_cast<int*>(ntiles.data_ptr()),
          static_cast<int>(fine),
          pairs ? static_cast<long long*>(row_dst.data_ptr()) : nullptr,
          pairs ? static_cast<const long long*>(owner_bases.data_ptr()) : nullptr,
          static_cast<int>(pairs ? rows_per_owner : 1));
}

template <bool kFastScale, int kFine, int kSlots = NSLOT, int kSlotBytes = SLOT, int kWG = 2>
void launch_fused(const FusedArgs& fa, uint32_t num_blocks, DLDevice device) {
  static const bool smem_ready = [] {
    CHECK_CUDA(cudaFuncSetAttribute(
        moe_fused_persistent<kFine, kFastScale, kSlots, kSlotBytes, kWG>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSmemBytes));
    return true;
  }();
  (void)smem_ready;
  host::LaunchKernel(num_blocks, 128 * (kWG + 1), device, kSmemBytes)
      .enable_pdl(true)(moe_fused_persistent<kFine, kFastScale, kSlots, kSlotBytes, kWG>, fa);
}

/**
 * \brief Both routed-expert GEMMs in one persistent launch.
 *
 * \tparam kFastScale exact only for E4M3 scale bytes in 0x08..0x7E (and 0x00 with zeroed codes)
 * \param w13,w2      uint8 [32, 64 or 32, 64, 4608] repacked weights
 * \param xt          [rows, 4096] bf16 activations in tile layout, from gather_plan
 * \param inter       [rows, 4096] bf16 scratch, GEMM1 output in tile layout
 * \param y           [rows, 4096] bf16 output, row-major
 * \param tiles       int32 [max_tiles, 4] tile plan
 * \param ntiles      int32 [2] from gather_plan
 * \param gs13,gs2    fp32 [32] per-expert global scales
 * \param counter     int32 [2], zeroed by the caller
 * \param done        int32 [max_tiles], zeroed by the caller
 * \param fine        must match the gather_plan launch
 * \param row_split   four consumer warpgroups on items of two ntiles when no expert has over 64 routes (ntiles[1]);
 *                    2: otherwise the kernel below runs the plan (on counter[1])
 * \param narrow      every tile has 32 rows (at most 32 tokens): run the deeper narrow ring
 * \param row_dst     int64 [rows] from gather_plan, read when row_stores: GEMM2 stores each row there, not to y
 */
template <bool kFastScale>
void fused(
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView xt,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView ntiles,
    tvm::ffi::TensorView gs13,
    tvm::ffi::TensorView gs2,
    tvm::ffi::TensorView counter,
    tvm::ffi::TensorView done,
    bool fine,
    int64_t row_split,
    bool narrow,
    tvm::ffi::TensorView row_dst,
    bool row_stores) {
  using namespace host;
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  const int64_t kE = kLocalExperts, kKS = KS, kW = WBLK;
  TensorMatcher({kE, int64_t{64}, kKS, kW}).with_dtype<uint8_t>().with_device<kDLCUDA>(device_).verify(w13);
  TensorMatcher({kE, int64_t{32}, kKS, kW}).with_dtype<uint8_t>().with_device<kDLCUDA>(device_).verify(w2);
  SymbolicSize rows = {"rows"}, max_tiles = {"max_tiles"};
  TensorMatcher({rows, int64_t{kHidden}})  //
      .with_dtype<bf16_t>()
      .with_device<kDLCUDA>(device_)
      .verify(xt)
      .verify(inter)
      .verify(y);
  TensorMatcher({max_tiles, int64_t{4}}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(tiles);
  TensorMatcher({int64_t{2}})  //
      .with_dtype<int32_t>()
      .with_device<kDLCUDA>(device_)
      .verify(ntiles)
      .verify(counter);
  TensorMatcher({kE}).with_dtype<fp32_t>().with_device<kDLCUDA>(device_).verify(gs13).verify(gs2);
  TensorMatcher({max_tiles}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(done);
  if (row_stores) {
    RuntimeCheck(fine && !row_split, "pair-row stores run on the fine-tile kernel only");
    TensorMatcher({rows}).with_dtype<int64_t>().with_device<kDLCUDA>(device_).verify(row_dst);
  }
  const DLDevice device = device_.unwrap();

  const auto make_args = [&](const void* wrep, const void* x, void* out, const fp32_t* gscale, int nt) {
    Args a;
    a.wrep = static_cast<const uint8_t*>(wrep);
    a.xt = static_cast<const uint8_t*>(x);
    a.tiles = static_cast<const int4*>(tiles.data_ptr());
    a.ntiles = static_cast<const int*>(ntiles.data_ptr());
    a.gscale = gscale;
    a.out = static_cast<uint8_t*>(out);
    a.rdst = nullptr;
    a.NT = nt;
    a.counter = static_cast<int*>(counter.data_ptr());
    a.mul16 = 16u;
    a.mul64 = 64u;
    return a;
  };
  FusedArgs fa;
  fa.g1 = make_args(w13.data_ptr(), xt.data_ptr(), inter.data_ptr(), static_cast<const fp32_t*>(gs13.data_ptr()), 64);
  fa.g2 = make_args(w2.data_ptr(), inter.data_ptr(), y.data_ptr(), static_cast<const fp32_t*>(gs2.data_ptr()), 32);
  if (row_stores) fa.g2.rdst = static_cast<const long long*>(row_dst.data_ptr());
  fa.done = static_cast<int*>(done.data_ptr());
  fa.flags = 0;
  const auto num_blocks = static_cast<uint32_t>(runtime::get_sm_count(device.device_id));
  if (row_split) {
    fa.g1.NT /= 2;
    fa.g2.NT /= 2;
    launch_fused<kFastScale, 0, kRowSplitSlots, kRowSplitSlotBytes, 4>(fa, num_blocks, device);
    if (row_split == 1) return;
    fa.g1.NT *= 2;
    fa.g2.NT *= 2;
    fa.g1.counter = fa.g2.counter = fa.g1.counter + 1;
    fa.flags = 4;
  }
  if (fine) {
    launch_fused<kFastScale, 1>(fa, num_blocks, device);
  } else if (narrow) {
    launch_fused<kFastScale, 0, kNarrowSlots, kNarrowSlotBytes>(fa, num_blocks, device);
  } else {
    launch_fused<kFastScale, 0>(fa, num_blocks, device);
  }
}

}  // namespace muse_spark_fp4
}  // namespace sglang
