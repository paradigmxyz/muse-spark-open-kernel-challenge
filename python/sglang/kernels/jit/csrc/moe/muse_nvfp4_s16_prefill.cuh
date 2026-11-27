// Muse Spark routed experts on Hopper (SM90), prefill / extend sizes, over NVFP4 weights in the S16 layout
// (python/sglang/kernels/ops/moe/muse_nvfp4_s16.py documents the layout; the decode op reads the same tensors).
//
// A grouped expert GEMM: tokens are gathered per local expert into tiles of up to 256 rows, then one persistent
// launch runs every (tile, 128-row weight n-tile) item of the gate/up GEMM + SwiGLU and of the down GEMM, with the
// weights streamed from S16 by TMA and dequantized in registers into RS-wgmma A fragments. A combine kernel applies the
// post-expert RMSNorm and the weighted sum. Any token count.
//
// Derived from Open Kernel Challenge entries released under the Apache License 2.0
// (alygg77/okc-muse-spark-kernels, keell0renz/muse-open-kernel-challenge, vjeux/okc-2026).
#pragma once
#include "../muse_spark/sm90_common.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda.h>
namespace {

#define DEVI __device__ __forceinline__

// ---- programmatic dependent launch: every kernel lets its successor launch as soon as all of its blocks
// are running, and waits for its predecessor's results before touching global memory (a no-op when the kernel was not
// launched with the PDL attribute) ----
__device__ __forceinline__ void pdl_enter() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

namespace okc_moe {

constexpr int LOCAL_E = 32;
constexpr int KS = 64;
constexpr int WBLK = 4608;

DEVI int wst_bytes(int kps) { return kps * 4096 + 2048; }
#define W_KK 512
// tensor-map indices (per matrix: codes for kps = 1, 2, 4, then the scales box)
DEVI int tm_code_idx(int kps) { return kps == 1 ? 0 : (kps == 2 ? 1 : 2); }

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
// SGLang's BF16 activation boundaries: a value SGLang materialises as a BF16 tensor is rounded to BF16 (RNE) here
// before any later FP32 arithmetic reads it.
DEVI float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// Norm weights stay BF16 exactly as given (applied as 1 + w). SGLang's norms use the precomputed effective weight
// bf16(1 + w) (precompute_effective_weight / _get_effective_weight().to(bf16)), so the gain is rounded to BF16 here.
// g1p4: 4 consecutive weights (8-byte aligned) -> bf16(1 + w).
DEVI float4 g1p4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  const float2 ea = __bfloat1622float2(__floats2bfloat162_rn(1.f + a.x, 1.f + a.y));
  const float2 eb = __bfloat1622float2(__floats2bfloat162_rn(1.f + b.x, 1.f + b.y));
  return make_float4(ea.x, ea.y, eb.x, eb.y);
}
// eff = 1: g already holds SGLang's effective gain bf16(1 + w) (applied as is); eff = 0: g is the raw w (g1p4)
DEVI float4 g4w(const __nv_bfloat16* g, int eff) {
  if (!eff) return g1p4(g);
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(a.x, a.y, b.x, b.y);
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
// A ring slot whose weight codes and scales the consumers read with generic loads (LDS) is about to be overwritten by
// the async proxy (bulk copy): after the empty-barrier acquire, a proxy fence orders those generic reads before the
// async writes (PTX memory model; compute-sanitizer racecheck flags the slot reuse without it).
DEVI void slot_proxy_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
// S16: 3-D tensor-map box {u64 in the 2304 B piece, stage, strip} -> shared memory (complete_tx on bar), and its L2
// prefetch. Codes of K64 block grp start at u64 64 grp, the stage scales at u64 256.
DEVI void tma_load3(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               ::"r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
DEVI void tma_prefetch3(const CUtensorMap* m, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];"
               ::"l"(m), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
// shared -> global bulk copy (async proxy), tracked per thread with bulk groups
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// silu(g) * u as SGLang's activation kernel computes it on the Marlin MoE path. Its source is
// `g / (1.0f + expf(-g)) * u` built with --use_fast_math (ops/activation/activation.py), and nvcc lowers that to
// exactly these five instructions: approximate ex2 and divide, flush-to-zero. Written out here because this file is
// built without fast-math, where the same C expression would compile to different arithmetic.
static __device__ __forceinline__ float silu_mul(float g, float u) {
  float e, s;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(e) : "f"(g));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(e));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(e) : "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(s) : "f"(g), "f"(e));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(s) : "f"(s), "f"(u));
  return s;
}

// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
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
template <> DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : OKC_F8(d, 0), OKC_F8(d, 8)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : OKC_F8(d, 0), OKC_F8(d, 8), OKC_F8(d, 16), OKC_F8(d, 24)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
    "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, "
    "%55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : OKC_F8(d, 0), OKC_F8(d, 8), OKC_F8(d, 16), OKC_F8(d, 24), OKC_F8(d, 32), OKC_F8(d, 40), OKC_F8(d, 48), OKC_F8(d, 56)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
    "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, "
    "%55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, "
    "%87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, "
    "%116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
    : OKC_F8(d, 0), OKC_F8(d, 8), OKC_F8(d, 16), OKC_F8(d, 24), OKC_F8(d, 32), OKC_F8(d, 40), OKC_F8(d, 48), OKC_F8(d, 56), OKC_F8(d, 64), OKC_F8(d, 72), OKC_F8(d, 80), OKC_F8(d, 88), OKC_F8(d, 96), OKC_F8(d, 104), OKC_F8(d, 112), OKC_F8(d, 120)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
    "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, "
    "%55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, "
    "0;\n}\n"
    : OKC_F8(d, 0), OKC_F8(d, 8), OKC_F8(d, 16), OKC_F8(d, 24), OKC_F8(d, 32), OKC_F8(d, 40), OKC_F8(d, 48), OKC_F8(d, 56), OKC_F8(d, 64), OKC_F8(d, 72)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
    "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, "
    "%55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, "
    "%87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
    : OKC_F8(d, 0), OKC_F8(d, 8), OKC_F8(d, 16), OKC_F8(d, 24), OKC_F8(d, 32), OKC_F8(d, 40), OKC_F8(d, 48), OKC_F8(d, 56), OKC_F8(d, 64), OKC_F8(d, 72), OKC_F8(d, 80), OKC_F8(d, 88)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

#define MOE_FINE_MASK 6

DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
DEVI __nv_bfloat162 u32_bf162(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }

// Two E4M3 block scales (low byte: row g, high byte: row g+8) -> bf16x2 of scale * 2^119.
// MOE_FAST_SCALE (prepare checks that no block scale is zero or subnormal): for a normal E4M3 byte b the bf16 bits of
// value * 2^119 are exactly (b << 4) + 0x7780 (exponent rebias 120 + 119, mantissa bits moved up 4): one byte permute
// and one IMAD for the pair.
#ifndef MOE_FAST_SCALE
#define MOE_FAST_SCALE 1
#endif
DEVI uint32_t scale_pair(uint32_t s2) {
#if MOE_FAST_SCALE
  return __byte_perm(s2, 0u, 0x4140) * 16u + 0x77807780u;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t h2;
  asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));
  const uint32_t mag = ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
  const uint32_t nz = ((h2 & 0x00007FFFu) ? 0x0000FFFFu : 0u) | ((h2 & 0x7FFF0000u) ? 0xFFFF0000u : 0u);
  return (mag & nz & 0x7FFF7FFFu) | (h2 & 0x80008000u);
#endif
}

// The scale pair of one k16 step straight from the 32-bit word holding two steps' pairs: the byte permute selects
// bytes 0,1 (hi = 0) or 2,3 (hi = 1) itself, so no shift or mask (hi is a compile-time constant in the unrolled loops).
DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
#if MOE_FAST_SCALE
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
#else
  return scale_pair((w >> (16 * hi)) & 0xFFFF);
#endif
}

// 8 E2M1 codes -> 4 bf16x2 A-fragment registers (scaled): a register half holds (sign << 15 | magnitude << 6), which
// as bf16 bits is exactly e2m1 * 2^-126 (subnormal for magnitude 1), times scale * 2^119.
// 7 integer-pipe ops + 2 IMAD shifts per 8 weights (rows g: a0, a2; rows g+8: a1, a3). Two of the shifts
// become multiplies by 16 / 64 held in registers (m16 = 16 + opaque 0, m64 = 64 + opaque 0), which run on the FMA pipe
// as IMAD instead of on the half-rate integer pipe. Bit positions in q (m0, m1, m2, sign):
//   a0: code A (6, 7, 8, 15),   code B (22, 23, 24, 31)   q & M
//   a1: code A (2, 3, 4, 11),   code B (18, 19, 20, 27)   (q * 16) & M
//   a2: code A (28, 29, 30, 5), code B (12, 13, 14, 21)   rotl(q, 10) & M
//   a3: code A (0, 1, 26, 9),   code B (16, 17, 10, 25)   (q * 64) & 0x80C080C0 | rotl(q, 14) & 0x01000100
DEVI uint32_t opaque_zero() {
  uint32_t z;
  asm volatile("mov.u32 %0, 0;" : "=r"(z));
  return z;
}
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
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
  const uint8_t* wrep;
  const uint8_t* xt;
  const int4* tiles;
  const int* ntiles;
  const float* gscale;
  uint8_t* out;
  int NT;
  int smem_bytes;
  int* counter;
  int flags;
  uint32_t mul16, mul64;
};

// ---- persistent variant: grid = #SMs, items (tile, ntile) round-robin, fixed slot ring + separate staging ----
constexpr int SLOT = 43008;
constexpr int NSLOT = 4;

// k-blocks per ring stage by token-tile size (a stage must fit SLOT: N=32 allows 1/2/4, N=64 and 128 1/2, N=256 1)
#ifndef MOE_KPS32
#define MOE_KPS32 4
#endif
#define MOE_KPS64 2
#define MOE_KPS128 2
#define MOE_GROUP4_MAX 128
// tile widths: 32, 64 (small: weight-conversion-bound), 96, 128 (two k-blocks a stage), 160..256 in steps of 32 (one
// k-block a stage; an expert's last tile is its remaining rows rounded up to 32, not to 128/256)
DEVI int kps_for(int n) { return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128)); }
static_assert(MOE_KPS32 * (32 * 128 + 4096) + 2048 <= SLOT && 4 % MOE_KPS32 == 0, "MOE_KPS32: stage does not fit a ring slot");
static_assert(MOE_KPS64 * (64 * 128 + 4096) + 2048 <= SLOT && 4 % MOE_KPS64 == 0, "MOE_KPS64: stage does not fit a ring slot");
static_assert(MOE_KPS128 * (128 * 128 + 4096) + 2048 <= SLOT && 4 % MOE_KPS128 == 0, "MOE_KPS128: stage does not fit a ring slot");
static_assert(2 * (96 * 128 + 4096) + 2048 <= SLOT, "N=96 stage does not fit a ring slot");
static_assert(256 * 128 + 4096 + 2048 <= SLOT, "N=256 stage does not fit a ring slot");

// Copy-out queue in shared memory (fused sm_90 kernel): pubq = base + 256, 8 entries of 32 bytes {dst, done, kind,
// bytes or tokens}; base + 240 = jobs published (st.release by consumer thread 0; negative = -(count + 1) at exit),
// base + 244 = consumer thread 0's own count, base + 248 = jobs whose staging reads the publisher has finished.
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;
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
DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

#define MOE_CB 128
#define MOE_PB 0
#define MOE_FUSED_THREADS 384
template <int N, int CB = 128>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                        int e, int row0, int ntile, bool GATED, int* done = nullptr, unsigned long long* t_mid = nullptr,
                        volatile long long* pubq = nullptr, int nreal = 256) {
#ifndef MOE_IMAD_MAXN
#define MOE_IMAD_MAXN 64
#endif
  const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
  // small tiles: multipliers ptxas cannot see (host values), so the shifts run as IMAD on the FMA-heavy pipe
  const uint32_t m16 = N <= MOE_IMAD_MAXN ? p.mul16 : 16u + zz_;
  const uint32_t m64 = N <= MOE_IMAD_MAXN ? p.mul64 : 64u + zz_;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
  constexpr int XB = N * 128;
  const int ctid = threadIdx.x - CB;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  constexpr bool GROUP4 = N <= MOE_GROUP4_MAX && N != 96;
#ifndef MOE_NACC4_MAXN
#define MOE_NACC4_MAXN 32
#endif
  constexpr int NACC = GROUP4 ? (N <= MOE_NACC4_MAXN ? 4 : 2) : 1;
  float acc[128];
  float acc2[128];
  float acc3[128], acc4[128];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;
#ifndef MOE_SMALL_WAIT
#define MOE_SMALL_WAIT 1
#endif
  constexpr bool DEEP = GROUP4 && N == 32 && KPS == 4 && MOE_SMALL_WAIT > 1;
  constexpr int AFB = DEEP ? 4 : 2;
  uint32_t afrag[GROUP4 ? 4 * AFB : 2][4];
  int prev = -1;
  const int woff = (wg * 4 + w) * (KPS * 512) + lane * 16, soff = KPS * 4096 + (wg * 4 + w) * 256 + g * 32 + t * 8;
  // packed weights/scales are loaded one k-block ahead, across stage boundaries too
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
  {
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
#define SCALE_J(j) scale_pair_sel((j) < 2 ? sc.x : sc.y, (j) & 1, m16)
      if (kk + 1 < KPS) nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * W_KK);

      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          convert8(q, SCALE_J(j), afrag[(DEEP ? kk : (kk & 1)) * 4 + j], m16, m64);
        }
        {
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_rs<N>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                               : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
                      afrag[(DEEP ? kk : (kk & 1)) * 4 + j], desc + 2 * j, 1);
        wg_commit();
        {
          wg_wait<1>();
          if (kk == 0 && prev >= 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
        }
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          convert8(q, SCALE_J(j), afrag[j & 1], m16, m64);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
        }
      }
    }
#undef SCALE_J
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * NSLOT + 8 * prev);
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
  named_bar_sync(1, 256);
  if (GATED) {
    const int q = wg * 4 + w;
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        const float h0 = silu_mul(bf16r(acc[4 * jj] * cs), bf16r(acc[4 * jj + 2] * cs));
        const float h1 = silu_mul(bf16r(acc[4 * jj + 1] * cs), bf16r(acc[4 * jj + 3] * cs));
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                   "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    if (pubq) {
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
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, 256);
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
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                       "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
        }
      }
      constexpr int ntok = 8 * NJ;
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

// ---- both expert GEMMs in one persistent launch: the queue holds every GEMM1 item, then every GEMM2 item; a GEMM2
// item's loads wait until all 64 GEMM1 n-tiles of its token tile have been written (per-tile counters) ----
struct FusedArgs {
  CUtensorMap tm[8];
  Args g1, g2;
  int* done;
  unsigned long long* dbg;
  int flags;
  int* cit;
  int* qctl;
  int* tok_left;
  int* cq;
  const int* row_tok;
  const int* rrow; const int* lid; const float* topw; const __nv_bfloat16* pw;
  __nv_bfloat16* out;
  int T;
};

template <int FINE>
__global__ void __launch_bounds__(MOE_FUSED_THREADS, 1) moe_fused_persistent(const __grid_constant__ FusedArgs fa) {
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
  // publisher queue (sm_90): count at base + 240, 32 done-pointers at base + 256
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    for (int s = 0; s < NSLOT; ++s) {
      mbar_init(bars + 8 * s, 1);
      // every lane of the 8 consumer warps arrives on a slot's empty barrier: each lane's own reads of the slot are
      // ordered before its own arrive, with no warp barrier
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
    if (threadIdx.x == MOE_PB) {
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
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        const CUtensorMap* tmc = &fa.tm[(second ? 4 : 0) + tm_code_idx(kps)];
        const CUtensorMap* tms = &fa.tm[(second ? 4 : 0) + 3];
        const int strip0 = (e * p.NT + ntile) * 8;
        auto s16_pf = [&](int it2) {
          const int kb = it2 * kps;
          tma_prefetch3(tmc, 64 * (kb & 3), kb >> 2, strip0);
        };
        for (int it = 0; it < KS / kps; ++it) {
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
          slot_proxy_fence();
          const uint32_t full = bars + 8 * slot;
          const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;
          mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? wst_bytes(kps) : 0) + (!lx && !lw ? 16 : 0));
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          if (lx) bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          if (lw) {
            const int kb = it * kps;
            tma_load3(dst + kps * xb, tmc, 64 * (kb & 3), kb >> 2, strip0, full);
            tma_load3(dst + kps * xb + kps * 4096, tms, 256, kb >> 2, strip0, full);
          }
          if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);
          if (++slot == NSLOT) { slot = 0; ph ^= 1; }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= MOE_PB + 32 && threadIdx.x < MOE_PB + 64) {
      const int lane = threadIdx.x - (MOE_PB + 32);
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
          } else {
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          }
          __syncwarp();
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          int old = -1;
          if (lane == 0) {
            if (d) {
              if (kind == 0) {
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              old = atomicAdd(d, 1);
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
      mbar_arrive(ibar + 16 + 8 * k);
      if (item >= nitems) {
        if (threadIdx.x == MOE_CB) {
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
      unsigned long long* tm = nullptr;
      switch (ti.z) {
        case 32: consumer_item<32, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 64: consumer_item<64, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 128: consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 160:
          if constexpr (FINE != 0) {
            consumer_item<160, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
        case 192:
          if constexpr (FINE != 0) {
            consumer_item<192, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
        default: consumer_item<256, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
      }
    }
  }
}

DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (!fine) return r <= 128 ? 128 : 256;
  if (r <= 128) return 128;
  if ((MOE_FINE_MASK & 2) && r <= 160) return 160;
  if ((MOE_FINE_MASK & 4) && r <= 192) return 192;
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
DEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
                    int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {
  const int fine = order >> 8;
  order &= 255;
  const int c = counts[e];
  const int full = c >> 8, r = c & 255;
  int nr, nb;
  rem_tiles(r, fine, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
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
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i) tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k) tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, 32, r);
  if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}

#define MOE_PADFILL_PARTS 8
#define COUNT_ROUTES 2048
template <bool PLAN>
__global__ void __launch_bounds__(256, 1) moe_gather_kernel(const __nv_bfloat16* __restrict__ p,
                                                         const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid,
                                                         const int* __restrict__ pos, const int* __restrict__ offsets_in,
                                                         const int* __restrict__ counts, uint8_t* __restrict__ xt,
                                                         int* __restrict__ rrow, int T, int* __restrict__ offsets_out = nullptr,
                                                         int4* __restrict__ tiles = nullptr, int* __restrict__ ntiles = nullptr,
                                                         int* __restrict__ rows_out = nullptr, int order = 0,
                                                         int* __restrict__ row_tok = nullptr, int* __restrict__ cq = nullptr,
                                                         int* __restrict__ qtail = nullptr, int geff = 0,
                                                         const int* __restrict__ boff = nullptr) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int fine = order >> 8;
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
    const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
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
  const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 16);
  uint4 v0 = src[0], v1 = src[1];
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
      // a route's place among its expert's rows: its rank in its count block plus that block's offset (route order)
      const int ps = pos[tok * 8 + k] + (boff ? boff[(tok * 8 + k) / COUNT_ROUTES * LOCAL_E + l] : 0);
      const int c = counts[l];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, fine, nr, nb);
      const int tl = ps >> 8;
      int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      rrow[tok * 8 + k] = row0 + lr;
      if (row_tok != nullptr) row_tok[row0 + lr] = tok;
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
    if (cq != nullptr) {
      const unsigned lm = __ballot_sync(0xffu, l >= 0);
      if (k == 0 && lm == 0) {
        const int i = atomicAdd(qtail, 1);
        asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(cq + i), "r"(tok + 1) : "memory");
      }
    }
  }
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
  const float rr = gw ? rsqrtf(tot / 4096.f + 1e-5f) : 1.f;
  uint32_t outw[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 gg = gw ? g4w(gw + tid * 16 + 4 * i, geff) : make_float4(1.f, 1.f, 1.f, 1.f);
    __nv_bfloat162 a = __floats2bfloat162_rn(f[4 * i] * rr * gg.x, f[4 * i + 1] * rr * gg.y);
    __nv_bfloat162 b = __floats2bfloat162_rn(f[4 * i + 2] * rr * gg.z, f[4 * i + 3] * rr * gg.w);
    outw[2 * i] = bf162_u32(a);
    outw[2 * i + 1] = bf162_u32(b);
  }
  {
    __shared__ __align__(16) uint32_t xw[2048];
    *reinterpret_cast<uint4*>(xw + 8 * tid) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(xw + 8 * tid + 4) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
    __syncthreads();
    const int kb = 128 * (tid >> 4) + 8 * (tid & 3) + 2 * ((tid >> 2) & 3);
#pragma unroll
    for (int i = 0; i < 8; ++i) outw[i] = xw[kb + 32 * (i & 3) + (i >> 2)];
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

__global__ void __launch_bounds__(256) moe_combine_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ rrow,
                                                          const int* __restrict__ lid, const float* __restrict__ topw,
                                                          const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* __restrict__ out,
                                                          int peff = 0) {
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
      const float4 q = g4w(pw + tid * 16 + 4 * i, peff);
      g[4 * i] = q.x; g[4 * i + 1] = q.y; g[4 * i + 2] = q.z; g[4 * i + 3] = q.w;
    }
  }
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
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
    for (int u = 0; u < COMB_GROUP; ++u) {
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss[u] += __shfl_xor_sync(0xffffffffu, ss[u], o);
    }
    if (k0) __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (int u = 0; u < COMB_GROUP; ++u) red[u][warp] = ss[u];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < COMB_GROUP; ++u) {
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

// Each local route's position among its expert's rows, in route order: the same positions on every run, so the same rows
// share a tile and every row's K reduction has the same structure (the tile's row count picks it). In a block: per
// (iteration, warp) counts by match_any, an exclusive prefix over them in route order, plus the rank inside the warp.
// Across blocks: the last block to finish turns the per-block counts into per-block offsets (block order), which the
// gather adds. Only the per-expert totals use atomics (integer sums: any order).
__global__ void __launch_bounds__(256) moe_count_kernel(const int* __restrict__ ids, int lstart, int nroutes,
                                                        int* __restrict__ lid, int* __restrict__ pos, int* __restrict__ cnt,
                                                        int* __restrict__ bcnt, int* __restrict__ boff, int* __restrict__ ticket) {
  pdl_enter();
  __shared__ int g_s[8][8][LOCAL_E];
  __shared__ int last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < 8 * 8 * LOCAL_E; i += 256) (&g_s[0][0][0])[i] = 0;
  __syncthreads();
  const int r0 = blockIdx.x * COUNT_ROUTES;
  int l[8], rk[8];
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int r = r0 + u * 256 + tid;
    int v = -1;
    if (r < nroutes) {
      v = ids[r] - lstart;
      if (v < 0 || v >= LOCAL_E) v = -1;
    }
    const unsigned peers = __match_any_sync(0xffffffffu, v);
    l[u] = v;
    rk[u] = __popc(peers & ((1u << lane) - 1u));
    if (v >= 0 && rk[u] == 0) g_s[u][warp][v] = __popc(peers);
  }
  __syncthreads();
  if (tid < LOCAL_E) {
    int run = 0;
    for (int gi = 0; gi < 64; ++gi) {
      const int c = g_s[gi >> 3][gi & 7][tid];
      g_s[gi >> 3][gi & 7][tid] = run;
      run += c;
    }
    bcnt[blockIdx.x * LOCAL_E + tid] = run;
    if (run) atomicAdd(cnt + tid, run);
  }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int r = r0 + u * 256 + tid;
    if (r < nroutes) {
      lid[r] = l[u];
      pos[r] = l[u] >= 0 ? g_s[u][warp][l[u]] + rk[u] : 0;
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(ticket, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (last && tid < LOCAL_E) {
    __threadfence();
    int run = 0;
    for (int b = 0; b < (int)gridDim.x; ++b) {
      boff[b * LOCAL_E + tid] = run;
      run += __ldcg(bcnt + b * LOCAL_E + tid);
    }
  }
}
}
}

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <array>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace sglang {
namespace {

namespace muse_s16_prefill_host {

using tvm::ffi::TensorView;

constexpr int kTopK = 8;
constexpr int kLocalExperts = okc_moe::LOCAL_E;
constexpr int kMinTileRows = 32, kTileSlack = 64, kMaxPadRows = 256;
constexpr int kFineMinTokens = 512;
constexpr int kOrder = 1;
constexpr int kSmem = 227 * 1024;

inline int max_tiles(int m) { return m * kTopK / kMinTileRows + kTileSlack; }
inline size_t max_rows(int m) { return (size_t)m * kTopK + (size_t)kLocalExperts * kMaxPadRows; }

inline CUtensorMap encode_map(const TensorView& w, unsigned box0) {
  const auto bytes = static_cast<cuuint64_t>(w.numel());
  CHECK_HOST(bytes % 36864 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0) << "S16 shape / alignment";
  const cuuint64_t dims[3] = {288, 16, bytes / 36864};
  const cuuint64_t strides[2] = {2304, 36864};
  const cuuint32_t box[3] = {box0, 1, 8};
  return encode_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, w.data_ptr(), dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE);
}

inline const std::array<CUtensorMap, 4>& maps_of(const TensorView& w) {
  static std::mutex mutex;
  static std::unordered_map<const void*, std::array<CUtensorMap, 4>> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = cache.find(w.data_ptr());
  if (it == cache.end()) {
    std::array<CUtensorMap, 4> m{encode_map(w, 64), encode_map(w, 128), encode_map(w, 256), encode_map(w, 32)};
    it = cache.emplace(w.data_ptr(), m).first;
  }
  return it->second;
}

inline okc_moe::Args make_args(const void* w, const void* xt, const int* tiles, const int* ntiles, const float* gs,
                               void* out, int nt, int* counter) {
  okc_moe::Args a{};
  a.wrep = static_cast<const uint8_t*>(w);
  a.xt = static_cast<const uint8_t*>(xt);
  a.tiles = reinterpret_cast<const int4*>(tiles);
  a.ntiles = ntiles;
  a.gscale = gs;
  a.out = static_cast<uint8_t*>(out);
  a.NT = nt;
  a.smem_bytes = kSmem;
  a.counter = counter;
  a.flags = 0;
  a.mul16 = 16u;
  a.mul64 = 64u;
  return a;
}

}

struct MuseNvfp4S16PrefillMoe {
  using TensorView = tvm::ffi::TensorView;

  static void run(TensorView w13, TensorView w2, TensorView gs13, TensorView gs2, TensorView normw, TensorView x,
                  TensorView local_ids, TensorView topk_w, TensorView out, TensorView ws_i32, TensorView ws_bf16,
                  bool use_pdl) {
    using namespace host;
    namespace H = muse_s16_prefill_host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, 4096}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({M, H::kTopK}).with_dtype<int32_t>().with_device(device).verify(local_ids);
    TensorMatcher({M, H::kTopK}).with_dtype<float>().with_device(device).verify(topk_w);
    TensorMatcher({M, 4096}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int m = static_cast<int>(M.unwrap());
    CHECK_HOST(m >= 1) << "empty MoE call";
    CHECK_HOST(gs13.numel() <= H::kLocalExperts && w13.numel() == gs13.numel() * 512 * 36864 &&
               w2.numel() == gs13.numel() * 256 * 36864)
        << "S16 stacks must be [E <= 32, 512 | 256, 16, 2304]";

    const int mt = H::max_tiles(m);
    const size_t rows = H::max_rows(m);
    const int nblk = (m * H::kTopK + COUNT_ROUTES - 1) / COUNT_ROUTES;
    const size_t zints = H::kLocalExperts + 2 + (size_t)mt;
    const size_t nints = zints + 3 * (size_t)m * H::kTopK + 2 * H::kLocalExperts + 4 * (size_t)mt + 1 +
                         2 * (size_t)nblk * H::kLocalExperts;
    CHECK_HOST((size_t)ws_i32.numel() >= nints) << "int32 workspace too small: " << ws_i32.numel() << " < " << nints;
    CHECK_HOST((size_t)ws_bf16.numel() >= 3 * rows * 4096) << "bf16 workspace too small";
    CHECK_HOST(reinterpret_cast<uintptr_t>(ws_i32.data_ptr()) % 16 == 0) << "int32 workspace must be 16 B aligned";
    int* tiles = static_cast<int*>(ws_i32.data_ptr());
    int* zb = tiles + 4 * (size_t)mt;
    int* lid = zb + zints;
    int* pos = lid + (size_t)m * H::kTopK;
    int* rrow = pos + (size_t)m * H::kTopK;
    int* offsets = rrow + (size_t)m * H::kTopK;
    int* nrows = offsets + H::kLocalExperts;
    int* ntiles = nrows + H::kLocalExperts;
    int* bcnt = ntiles + 1;
    int* boff = bcnt + (size_t)nblk * H::kLocalExperts;
    int* ticket = zb + zints - 1;
    auto* xt = static_cast<__nv_bfloat16*>(ws_bf16.data_ptr());
    __nv_bfloat16* inter = xt + rows * 4096;
    __nv_bfloat16* y = inter + rows * 4096;

    const DLDevice dev = device.unwrap();
    const cudaStream_t stream = LaunchKernel::resolve_device(dev);
    int num_sms = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev.device_id));
    static std::once_flag attr_once;
    std::call_once(attr_once, [] {
      RuntimeDeviceCheck(cudaFuncSetAttribute(okc_moe::moe_fused_persistent<0>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, H::kSmem));
      RuntimeDeviceCheck(cudaFuncSetAttribute(okc_moe::moe_fused_persistent<1>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, H::kSmem));
    });

    RuntimeDeviceCheck(cudaMemsetAsync(zb, 0, zints * sizeof(int), stream));
    const int nroutes = m * H::kTopK;
    LaunchKernel((nroutes + COUNT_ROUTES - 1) / COUNT_ROUTES, 256, stream).enable_pdl(use_pdl)(
        okc_moe::moe_count_kernel, static_cast<const int*>(local_ids.data_ptr()), 0, nroutes, lid, pos, zb, bcnt, boff,
        ticket);
    const int fine = m >= H::kFineMinTokens ? 1 : 0;
    const int order = H::kOrder | (fine << 8);
    LaunchKernel(m + 32 * MOE_PADFILL_PARTS, 256, stream).enable_pdl(use_pdl)(
        okc_moe::moe_gather_kernel<true>, static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(nullptr), static_cast<const int*>(lid), static_cast<const int*>(pos),
        static_cast<const int*>(nullptr), static_cast<const int*>(zb), reinterpret_cast<uint8_t*>(xt), rrow, m, offsets,
        reinterpret_cast<int4*>(tiles), ntiles, nrows, order, static_cast<int*>(nullptr), static_cast<int*>(nullptr),
        static_cast<int*>(nullptr), 0, static_cast<const int*>(boff));

    okc_moe::FusedArgs fa;
    std::memset(&fa, 0, sizeof(fa));
    const auto& m13 = H::maps_of(w13);
    const auto& m2 = H::maps_of(w2);
    for (int i = 0; i < 4; ++i) {
      fa.tm[i] = m13[i];
      fa.tm[4 + i] = m2[i];
    }
    int* counter = zb + H::kLocalExperts;
    fa.g1 = H::make_args(w13.data_ptr(), xt, tiles, ntiles, static_cast<const float*>(gs13.data_ptr()), inter, 64, counter);
    fa.g2 = H::make_args(w2.data_ptr(), inter, tiles, ntiles, static_cast<const float*>(gs2.data_ptr()), y, 32, counter);
    fa.done = counter + 1;
    fa.flags = fine << 8;
    fa.g1.flags = fa.g2.flags = fa.flags;
    fa.rrow = rrow;
    fa.lid = lid;
    fa.T = m;
    if (fine)
      LaunchKernel(num_sms, MOE_FUSED_THREADS, stream, H::kSmem).enable_pdl(use_pdl)(okc_moe::moe_fused_persistent<1>, fa);
    else
      LaunchKernel(num_sms, MOE_FUSED_THREADS, stream, H::kSmem).enable_pdl(use_pdl)(okc_moe::moe_fused_persistent<0>, fa);

    LaunchKernel(m, 256, stream).enable_pdl(use_pdl)(
        okc_moe::moe_combine_kernel, static_cast<const __nv_bfloat16*>(y), static_cast<const int*>(rrow),
        static_cast<const int*>(lid), static_cast<const float*>(topk_w.data_ptr()),
        static_cast<const __nv_bfloat16*>(normw.data_ptr()), static_cast<__nv_bfloat16*>(out.data_ptr()), 1);
  }
};

}
}
