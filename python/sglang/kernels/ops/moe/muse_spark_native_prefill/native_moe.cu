// SPDX-License-Identifier: Apache-2.0
// From gauravjain14/muse-okc-submissions, muse_prefill_layer milestone 10.
// Modified for standalone MoE and Marlin-compatible BF16 rounding.
// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: vjeux <https://github.com/vjeux/okc-2026>
// SPDX-License-Identifier: Apache-2.0
// Adapted from vjeux/okc-2026@f35a41e, muse_prefill_layer.py, _CUDA_SRC.
// Modified tile widths, rider scheduling, FP4 conversion and epilogue staging.
// See the Apache-2.0 license and upstream NOTICE.
// Grouped NVFP4 × BF16 expert GEMM on SM90.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

// PDL lets the successor launch early and waits before reading predecessor data.
__device__ __forceinline__ void pdl_enter() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
// Each lane releases its own reads before arriving on the empty barrier.
#define MOE_ALLLANE_RELEASE 1
#define REL_LANES (MOE_ALLLANE_RELEASE ? 32 : 1)

namespace okc_moe {

constexpr int KS = 64;        // k-stages of 64 elements (K = 4096)
constexpr int WBLK = 4608;    // bytes per (ntile, kstage) weight block: 4096 code bytes + 512 scale bytes

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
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
// Prefetch future TMA weight loads into L2 without touching shared memory.
#define MOE_L2PF 1
#define MOE_L2PF_ALL 1  // 0: small token tiles only (2+ k-blocks per stage); 1: every item
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
// The proxy fence orders ordinary reads before TMA overwrites a reused ring slot.
DEVI void slot_proxy_fence() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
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

// Preserve the native tanh-based SwiGLU approximation and operation order.
DEVI float silu_fast(float x) {
  return x / (1.0f + expf(-x));
}

// Native decode scales weights by 2^-7. Restore that exact power of two,
// round the FP32 sum to BF16, then apply BF16 global scale with BF16
// rounding, as Marlin write() does. WGMMA accumulation order differs.
DEVI float marlin_scale(float acc, float global_scale) {
#if defined(MOE_MARLIN_OPERANDS) && MOE_MARLIN_OPERANDS
  // Same operand exponent domain as stock: no power-of-two rescaling.
  const __nv_bfloat16 unscaled = __float2bfloat16_rn(acc);
#else
  // Canonical-format comparison only; not exact near Marlin underflow.
  const __nv_bfloat16 unscaled = __float2bfloat16_rn(acc * 128.0f);
#endif
  const __nv_bfloat16 gs = __float2bfloat16_rn(global_scale);
  return __bfloat162float(__hmul(unscaled, gs));
}

// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;           // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32; // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;           // SWIZZLE_128B
  return d;
}

template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
template <> DEVI void wgmma_rs<8>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %9, 0; "
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"r"(scale_d));
  }
template <> DEVI void wgmma_rs<16>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %13, 0; "
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"r"(scale_d));
}
template <> DEVI void wgmma_rs<208>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %109, 0; "
      "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, "
      "%51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103}, {%104, %105, %106, %107}, "
      "%108, p, 1, 1, 0; }"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]),
        "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]),
        "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
        "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <> DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]),
      "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, "
    "%51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]),
      "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]),
      "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, "
    "%51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, "
    "%109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]),
      "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]),
      "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
      "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
      "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<96>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]),
      "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, "
    "%51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]),
      "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]),
      "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
      "+f"(d[79])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, "
    "%51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]),
      "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]),
      "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
      "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<224>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, "
    "%51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, "
    "%109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]),
      "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]),
      "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]),
      "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
      "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

#define MOE_XPF256 0
#define MX_CONC 0
#define MX_WBIAS 2
#define MX_RMAX 16
#define MX_HMIN 256
#define MX_STASH 2
#define MX_RFIRST 1
#define MX_RW 16
#define MX_LDS1 0
#define MX_ORD 0
#define MX_PIPE 0
#define MX_GK 1
#define MX_ORDER 0
#define MOE_XPFSMALL 0
#define MOE_FINE_MASK 15  // extra widths: 1 = 96, 2 = 160, 4 = 192, 8 = 224 (3+ of them: ptxas C7512, wgmma serialized)

DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
// mma.sync m16n8k16 (bf16 x bf16 -> fp32): the A fragment layout equals one warp's share of the wgmma RS m64 A operand
DEVI void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI __nv_bfloat162 u32_bf162(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }

// Expand two E4M3 block scales into BF16 scale * 2^119.
#ifndef MOE_FAST_SCALE
#define MOE_FAST_SCALE 1
#endif
DEVI uint32_t scale_pair(uint32_t s2) {
#if defined(MOE_MARLIN_OPERANDS) && MOE_MARLIN_OPERANDS
  // Mirror stock gemm/marlin/dequant.h: stored processed SF byte -> BF16 bits.
  // Do not interpret these bytes as canonical E4M3 or add an exponent bias.
  const uint32_t lo = ((s2 & 0x80u) << 7) | ((s2 & 0x7fu) << 4);
  const uint32_t hi = (((s2 >> 8) & 0x80u) << 7) | (((s2 >> 8) & 0x7fu) << 4);
  return lo | (hi << 16);
#elif MOE_FAST_SCALE
  return __byte_perm(s2, 0u, 0x4140) * 16u + 0x77807780u;  // [b0, 0, b1, 0] -> (b << 4) + 0x7780 per half
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t h2;
  asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));
  // f16 (exact for every e4m3 value) -> bf16 with the exponent rebiased by 112 + 119
  uint32_t result = ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
  // Preserve exact signed zero; the rebias constant must not make SF=0 nonzero.
  if ((s2 & 0x7fu) == 0u) result = (result & 0xffff0000u) | ((s2 & 0x80u) << 8);
  if ((s2 & 0x7f00u) == 0u) result = (result & 0x0000ffffu) | ((s2 & 0x8000u) << 16);
  return result;
#endif
}

// Select either k16 scale pair directly from the packed word.
DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
#if defined(MOE_MARLIN_OPERANDS) && MOE_MARLIN_OPERANDS
  // Replicate each selected scale byte's sign in the next byte.
  const uint32_t selector = hi ? 0xb3a2u : 0x9180u;
  uint32_t spread;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(spread) : "r"(w), "r"(selector));
  return (spread << 4) & 0x47f047f0u;
#elif MOE_FAST_SCALE
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;  // m16 opaque: IMAD on the FMA pipe
#else
  return scale_pair((w >> (16 * hi)) & 0xFFFF);
#endif
}

// Convert eight repacked E2M1 values to four scaled BF16x2 operands.
// Keep these bit permutations in sync with the weight repacker.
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
DEVI void convert8_reuse(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t rotated = __funnelshift_l(q, q, 10);
  const uint32_t r2 = rotated & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | ((rotated * m16) & 0x01000100u);
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}


struct Args {
  const uint8_t* wrep;   // [E][NT][KS][WBLK]
  const uint8_t* xt;     // activations in tile layout (byte base; a tile starting at row r0 is at r0 * 8192)
  const int4* tiles;     // (expert, row0, n, 0)
  const int* ntiles;     // device scalar
  const float* gscale;   // [E]
  uint8_t* out;          // GATED: tile layout (bytes); else row-major bf16 [rows, 4096]
  int NT;
  int smem_bytes;
  int* counter;          // persistent kernel work queue (zeroed before launch)
  int flags;  // Reserved flags.
  uint32_t mul16, mul64;  // 16 and 64, from the host: multiplies by them stay IMAD (FMA-heavy pipe), since ptxas sees
                          // through an inline-asm zero and turns `x * (16 + 0)` back into an integer-pipe shift
};
#define MOE_OPAQUE_MUL 1
#define MOE_UNIFORM_WG 0  // measured: no change in the MoE spans


// ---- persistent variant: grid = #SMs, items (tile, ntile) round-robin, fixed slot ring + separate staging ----
constexpr int SLOT = 46080;  // Ring slot size for host and rider stages.
constexpr int NSLOT = 4;

// k-blocks per ring stage by token-tile size (a stage must fit SLOT: N=32 allows 1/2/4, N=64 and 128 1/2, N=256 1)
#define MOE_KPS32 4
#define MOE_KPS64 2
#define MOE_KPS128 2
#define MOE_GROUP4_MAX 128  // token tiles up to this size commit one wgmma group per stage (see GROUP4)
// Round remainder tiles to an enabled width and choose k-blocks to fit the ring.
DEVI int kps_for(int n) { return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128)); }
// Each stage fits its ring slot and divides the 64 k-blocks.
static_assert(MOE_KPS32 * (32 * 128 + WBLK) <= SLOT && 64 % MOE_KPS32 == 0, "MOE_KPS32: stage does not fit a ring slot");
static_assert(MOE_KPS64 * (64 * 128 + WBLK) <= SLOT && 64 % MOE_KPS64 == 0, "MOE_KPS64: stage does not fit a ring slot");
static_assert(MOE_KPS128 * (128 * 128 + WBLK) <= SLOT && 64 % MOE_KPS128 == 0, "MOE_KPS128: stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");

// Fused SM90 copy-out queue and counters share the staging allocation.
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;  // base + 244
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  reinterpret_cast<volatile int*>(e)[6] = row0;   // CIT (GEMM2): the tile's first row and real row count
  reinterpret_cast<volatile int*>(e)[7] = nreal;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}
// consumer thread 0: wait until the publisher has read every queued staging buffer
DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// Consumers publish copy jobs so GEMM1 copying overlaps the next item.
#define MOE_CONS_FIRST 0  // fused kernel: consumers at threads 0..255, producer + publisher warps at 256..319 (320
                          // threads: 200 registers for every thread at launch, no setmaxnreg)
#define MOE_CB (MOE_CONS_FIRST ? 0 : 128)  // first consumer thread
#define MOE_PB (MOE_CONS_FIRST ? 256 : 0)  // first producer thread
#define MOE_FUSED_THREADS (MOE_CONS_FIRST ? 320 : 384)
// The rider uses a separate staging region after the host's barrier.
template <int N, int CB, bool EP_REMAT, bool MAT_SMALL, bool RIDER = false>
DEVI void item_epilogue(const Args& p, float (&acc)[128], uint8_t* stg0, int soff, int e, int row0, int ntile,
                        bool GATED, int* done, volatile long long* pubq, int nreal, unsigned long long* t_mid,
                        int nrt = N) {  // nrt: the tile's real width (a rider computed as an N-wide wgmma)
  uint8_t* stg = stg0 + soff;  // soff: staging offset (bytes, multiple of 1024), passed to the publisher in kind
  const int ctid = threadIdx.x - CB;
  const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;
  const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  (void)t_mid; (void)g; (void)t;
  // ---- epilogue through the dedicated staging buffer ----
  const float global_scale = p.gscale[e];
  if constexpr (!RIDER) {  // (a rider's region was freed by its host's wait)
  if (pubq && ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);  // previous item's copy-out is done with the staging buffer
  }
  if (GATED) {
    const int q = wg * 4 + w;
// stmatrix transposes each 8×8 fragment into token-major chunks.
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        const float h0 = silu_fast(marlin_scale(acc[4 * jj], global_scale)) * (marlin_scale(acc[4 * jj + 2], global_scale));
        const float h1 = silu_fast(marlin_scale(acc[4 * jj + 1], global_scale)) * (marlin_scale(acc[4 * jj + 3], global_scale));
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                   "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    if constexpr (N > 16 && N % 32 != 0) {
      static_assert(N % 32 == 16);
      uint32_t r[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        constexpr int first = (N / 32) * 4;
        const int jj = first + u;
        const float h0 = silu_fast(marlin_scale(acc[4 * jj], global_scale)) * (marlin_scale(acc[4 * jj + 2], global_scale));
        const float h1 = silu_fast(marlin_scale(acc[4 * jj + 1], global_scale)) * (marlin_scale(acc[4 * jj + 3], global_scale));
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = (N / 32) * 32 + (lane & 15);
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(addr), "r"(r[0]), "r"(r[1]) : "memory");
    }
    if constexpr (N <= 16 && EP_REMAT && MAT_SMALL) {
      uint32_t r[N / 8];
#pragma unroll
      for (int jj = 0; jj < N / 8; ++jj) {
        const float h0 = silu_fast(marlin_scale(acc[4 * jj], global_scale)) * (marlin_scale(acc[4 * jj + 2], global_scale));
        const float h1 = silu_fast(marlin_scale(acc[4 * jj + 1], global_scale)) * (marlin_scale(acc[4 * jj + 3], global_scale));
        r[jj] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int tok = lane & (N - 1);
      const uint32_t addr = smem_u32(stg + tok * 128 + ((q ^ (tok & 7)) << 4));
      if constexpr (N == 8)
        asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};"
                     :: "r"(addr), "r"(r[0]) : "memory");
      else
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                     :: "r"(addr), "r"(r[0]), "r"(r[1]) : "memory");
    }
    if constexpr (N <= 16 && (!EP_REMAT || !MAT_SMALL)) {
#pragma unroll
      for(int jj=(N/32)*4;jj<N/8;++jj) {
        const float h0=silu_fast(marlin_scale(acc[4*jj], global_scale))*(marlin_scale(acc[4*jj+2], global_scale));
        const float h1=silu_fast(marlin_scale(acc[4*jj+1], global_scale))*(marlin_scale(acc[4*jj+3], global_scale));
        const int tok0=8*jj+2*t,tok1=tok0+1;
        *reinterpret_cast<__nv_bfloat16*>(stg+tok0*128+((q^(tok0&7))<<4)+g*2)=__float2bfloat16_rn(h0);
        *reinterpret_cast<__nv_bfloat16*>(stg+tok1*128+((q^(tok1&7))<<4)+g*2)=__float2bfloat16_rn(h1);
      }
    }
    if (pubq) {  // fused sm_90: the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar_sync(1, 256);
      if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * nrt * 128, done, 0 | ((soff >> 10) << 8), nrt * 128);
    } else {
      named_bar_sync(1, 256);
      uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
      const uint4* src = reinterpret_cast<const uint4*>(stg);
      for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
      if (done) {  // fused kernel: publish this n-tile of the tile's intermediate rows
        __threadfence();
        named_bar_sync(1, 256);
        if (ctid == 0) atomicAdd(done, 1);
      }
    }
  } else {
    if constexpr (EP_REMAT) {
    // Re-read only the down-epilogue coordinate after the async drain and
    // staging barrier. Keep its derived addresses out of the mainloop live set.
    uint32_t ep_tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid) :: "memory");
    const int ep_ctid = (int)ep_tid - CB;
    const int ep_q = ep_ctid >> 5;
    const int ep_lane = ep_ctid & 31;
    const int c0 = ep_q * 16 + (ep_lane >> 2);
    // halves of up to 128 tokens through the 128-row staging buffer: half 1 (tiles over 128 rows) holds N - 128 rows
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, 256);  // (half 0 was copied out by the consumers themselves)
      // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
      if constexpr (NJ >= 2) {
#pragma unroll
        for (int j2 = 0; j2 < NJ / 2; ++j2) {
          uint32_t r[4];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int ai = 4 * (2 * j2 + u + half * 16);
            r[2 * u] = bf162_u32(__floats2bfloat162_rn(marlin_scale(acc[ai], global_scale), marlin_scale(acc[ai + 1], global_scale)));
            r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(marlin_scale(acc[ai + 2], global_scale), marlin_scale(acc[ai + 3], global_scale)));
          }
          const int m = ep_lane >> 3, rr = ep_lane & 7;
          const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
          const uint32_t addr = smem_u32(stg + tl * 272 + (ep_q * 16 + 8 * (m & 1)) * 2);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                       "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
        }
      } else if constexpr (MAT_SMALL) {
        static_assert(NJ == 1);
        const int ai = 4 * half * 16;
        const uint32_t r0 = bf162_u32(__floats2bfloat162_rn(marlin_scale(acc[ai], global_scale), marlin_scale(acc[ai + 1], global_scale)));
        const uint32_t r1 = bf162_u32(__floats2bfloat162_rn(marlin_scale(acc[ai + 2], global_scale), marlin_scale(acc[ai + 3], global_scale)));
        const int rr = ep_lane & 7, m = (ep_lane >> 3) & 1;
        const uint32_t addr = smem_u32(stg + rr * 272 + (ep_q * 16 + 8 * m) * 2);
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                     :: "r"(addr), "r"(r0), "r"(r1) : "memory");
      } else {
#pragma unroll
        for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            const int tl = 8 * jj + 2 * (ep_lane & 3) + b;
            const int ai = 4 * (jj + half * 16) + b;
            __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
            r[c0] = __float2bfloat16_rn(marlin_scale(acc[ai], global_scale));
            r[c0 + 8] = __float2bfloat16_rn(marlin_scale(acc[ai + 2], global_scale));
          }
        }
      }
      constexpr int ntok = 8 * NJ;
// The publisher copies the final half after consumers release staging.
      if (pubq && half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, 256);
        if (ctid == 0)
          enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1 | ((soff >> 10) << 8), min(ntok, nrt), row0, nreal);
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
    } else {
    const int c0 = (wg * 4 + w) * 16 + g;
    // halves of up to 128 tokens through the 128-row staging buffer: half 1 (tiles over 128 rows) holds N - 128 rows
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, 256);  // (half 0 was copied out by the consumers themselves)
      // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
      if constexpr (NJ >= 2) {
#pragma unroll
        for (int j2 = 0; j2 < NJ / 2; ++j2) {
          uint32_t r[4];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int ai = 4 * (2 * j2 + u + half * 16);
            r[2 * u] = bf162_u32(__floats2bfloat162_rn(marlin_scale(acc[ai], global_scale), marlin_scale(acc[ai + 1], global_scale)));
            r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(marlin_scale(acc[ai + 2], global_scale), marlin_scale(acc[ai + 3], global_scale)));
          }
          const int m = lane >> 3, rr = lane & 7;
          const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
          const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                       "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
        }
      } else {
#pragma unroll
        for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            const int tl = 8 * jj + 2 * t + b;
            const int ai = 4 * (jj + half * 16) + b;
            __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
            r[c0] = __float2bfloat16_rn(marlin_scale(acc[ai], global_scale));
            r[c0 + 8] = __float2bfloat16_rn(marlin_scale(acc[ai + 2], global_scale));
          }
        }
      }
      constexpr int ntok = 8 * NJ;
// The publisher copies the final half after consumers release staging.
      if (pubq && half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, 256);
        if (ctid == 0)
          enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1 | ((soff >> 10) << 8), min(ntok, nrt), row0, nreal);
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
}

template <int N, int CB = 128, bool EP_REMAT = false, bool MAT_SMALL = false>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                        int e, int row0, int ntile, bool GATED, int* done = nullptr, unsigned long long* t_mid = nullptr,
                        volatile long long* pubq = nullptr, int nreal = 256) {
#define MOE_IMAD_MAXN 64  // IMAD shifts only for small token tiles (N=128 measured 2-3% slower with them)
  const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
  // small tiles: multipliers ptxas cannot see (host values), so the shifts run as IMAD on the FMA-heavy pipe
  const uint32_t m16 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;
  const uint32_t m64 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
  constexpr int XB = N * 128;  // X bytes per k-stage
  const int ctid = threadIdx.x - CB;
  // warp-uniform by construction (shuffled from lane 0), so ptxas keeps the smem descriptor math on the uniform datapath
  const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;
  const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
// A small tile overlaps next-stage conversion with one MMA group in flight.
#define MOE_G4_96 0  // 96-row tiles in the grouped path compile to wgmma serialization for the whole kernel (C7512)
  constexpr bool GROUP4 = N <= MOE_GROUP4_MAX && (N != 96 || MOE_G4_96);
// Accumulator groups break the small-tile dependency chain.
#define MOE_NACC2 1
// A single accumulator keeps the sum order independent of the small tile width.
#define MOE_NACC4 1
#define MOE_NACC4_MAXN 32
// N32 rotates through three A buffers and accumulator sets.
#define MOE_TRI 0  // 13:50: C7511 (wgmma serialized, register pressure in the fused kernel) -> 15.5 vs 12.2 us per N=32 item
#define MOE_TRI_ARCH 1
  constexpr bool TRI = MOE_TRI && MOE_TRI_ARCH && MOE_NACC2 && GROUP4 && N == 32 && KPS == 4;
  constexpr int NACC = TRI ? 3 : ((GROUP4 && MOE_NACC2) ? ((MOE_NACC4 && N <= MOE_NACC4_MAXN) ? 4 : 2) : 1);
  float acc[128];
  float acc2[128];  // only the first N/2 are live (and only when NACC > 1)
  float acc3[128], acc4[128];  // NACC == 4 only
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;
// N32 allows more in-flight groups and four A buffers.
#define MOE_SMALL_WAIT 1
  constexpr bool DEEP = GROUP4 && N == 32 && KPS == 4 && MOE_SMALL_WAIT > 1;
#define MOE_MMA32 0  // N=32 tiles: mma.sync m16n8k16 per warp instead of wgmma, skipping the 8-token groups past the
                     // tile's real rows (tiles[].w): the tensor work follows the tokens, not the 32-row tile
  constexpr bool MMA32 = MOE_MMA32 && GROUP4 && !DEEP && N == 32;
  const int nblk = MMA32 ? min(4, max(1, (nreal + 7) >> 3)) : 4;
  constexpr int AFB = DEEP ? 4 : 2;
  uint32_t afrag[GROUP4 ? 4 : 2][4];
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  // packed weights/scales are loaded one k-block ahead, across stage boundaries too
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
  constexpr bool XPF = N >= 160 ? MOE_XPF256 : MOE_XPFSMALL;
  if constexpr (MAT_SMALL && N <= 8) {
    static_assert(NACC == 4);
    // Same four accumulation streams as the original grouped WGMMA path.
    // MMA B fragments: token=lane/4, k=2*(lane%4)+{0,1,8,9}.
    for (int it = 0; it < KS / KPS; ++it) {
      uint8_t* st = ring + slot * SLOT;
      if (it > 0) {
        mbar_wait(bars + 8 * slot, ph);
        nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + woff);
        nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + soff);
      }
#pragma unroll
      for (int kk = 0; kk < KPS; ++kk) {
        const uint4 wq = nwq;
        const uint2 sc = nsc;
        if (kk + 1 < KPS) {
          nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);
          nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * WBLK + soff);
        }
        const uint8_t* xs = st + kk * XB;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          uint32_t a[4];
          if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), a, m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), a, m16, m64);
          float* d = (kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc);
#pragma unroll
          for (int nj = 0; nj < N / 8; ++nj) {
            const int tok = 8 * nj + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xs + tok * 128 + ((2 * j ^ (tok & 7)) << 4) + t * 4);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xs + tok * 128 + (((2 * j + 1) ^ (tok & 7)) << 4) + t * 4);
            mma16816(d + 4 * nj, a, b0, b1);
          }
        }
      }
      if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * slot);
      if (++slot == NSLOT) { slot = 0; ph ^= 1; }
    }
  } else if constexpr (TRI) {
    uint32_t af3[3][4][4];
// This stage rotates buffers using a compile-time starting phase.
    auto stage = [&]<int P>(int it) {
      uint8_t* st = ring + slot * SLOT;
      if (it > 0) {
        mbar_wait(bars + 8 * slot, ph);
        nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + woff);
        nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + soff);
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int b = (P + kk) % 3;
        const uint4 wq = nwq;
        const uint2 sc = nsc;
        if (kk + 1 < 4) {
          nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);
          nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * WBLK + soff);
        }
        const uint64_t desc = desc_sw128(smem_u32(st + kk * XB));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), af3[b][j], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), af3[b][j], m16, m64);  // buffer b's last group (3 k-blocks ago) is complete
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j) wgmma_rs<N>(b == 0 ? acc : (b == 1 ? acc2 : acc3), af3[b][j], desc + 2 * j, 1);
        wg_commit();
        wg_wait<2>();
        // after the wait at kk = 1 only this stage's k-blocks 0 and 1 may still run: the previous slot is free
        if (kk == 1 && prev >= 0) { if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
      }
      prev = slot;
      if (++slot == NSLOT) { slot = 0; ph ^= 1; }
    };
    for (int it = 0; it < KS / KPS; ++it) {
      const int ph3 = (it * 4) % 3;
      if (ph3 == 0) stage.template operator()<0>(it);
      else if (ph3 == 1) stage.template operator()<1>(it);
      else stage.template operator()<2>(it);
    }
    wg_wait<0>();
    if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
  } else {
#define MOE_HOIST 1  // per-stage descriptor base and weight/scale base pointers (constant per-k-block offsets)
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (!XPF && it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        if (MOE_HOIST) {
          nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
          nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);
        } else {
          nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * WBLK + woff);
          nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * WBLK + soff);
        }
      } else if (XPF && it + 1 < KS / KPS) {
        const int ns = slot + 1 == NSLOT ? 0 : slot + 1;
        mbar_wait(bars + 8 * ns, slot + 1 == NSLOT ? ph ^ 1 : ph);
        nwq = *reinterpret_cast<const uint4*>(ring + ns * SLOT + KPS * XB + woff);
        nsc = *reinterpret_cast<const uint2*>(ring + ns * SLOT + KPS * XB + soff);
      }

      uint8_t* xs = st + kk * XB;
      // the k-block's X tile sits kk * XB bytes into the slot: its descriptor is the slot's plus kk * XB / 16
      const uint64_t desc = MOE_HOIST ? dbase + (uint64_t)((kk * XB) >> 4) : desc_sw128(smem_u32(xs));
      if constexpr (GROUP4) {
        static_assert((NACC == 2 || NACC == 4) && !DEEP && !TRI && !MMA32, "Group2 pair pipeline assumptions");
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int j = 2 * pair + u;
            const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
            const uint32_t sw = j < 2 ? sc.x : sc.y;
            if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), afrag[j], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j], m16, m64);
          }
          wg_fence();
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int j = 2 * pair + u;
            wgmma_rs<N>(NACC == 4 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc)) : ((kk & 1) ? acc2 : acc), afrag[j], desc + 2 * j, 1);
          }
          wg_commit();
          wg_wait<1>();
          // At pair0 the prior stage's final pair has retired. Both previous
          // A-register pairs and previous shared slot are now safe to reuse.
          if (kk == 0 && pair == 0 && prev >= 0) {
            if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) { if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
        }
      }
    }
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  }
  wg_wait<0>();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
  }  // !TRI
  if (t_mid) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *t_mid = t;
  }
  if constexpr (NACC > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 2) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc2[i]) + acc3[i];
  } else if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
  }
  item_epilogue<N, CB, EP_REMAT, MAT_SMALL>(p, acc, stg, 0, e, row0, ntile, GATED, done, pubq, nreal, t_mid);
}
// SPDX-SnippetEnd

#ifndef MX_RIDE
#define MX_RIDE 1
#endif
// Riders of 8 or 16 rows use a 32-row MMA and mask the extra columns.
template <int N, int CB, bool EP_REMAT, bool MAT_SMALL>
DEVI void consumer_combo(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                         int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,
                         volatile long long* pubq, int nreal, int re, int rrow0, int rntile, int* rdone, int rnreal,
                         int rn) {
  static_assert(N >= MX_HMIN, "combo shape");
  constexpr int RN = MX_RW;
// Stash epilogue coordinates per warp in shared memory.
  {
    const int wq_ = (threadIdx.x - CB) >> 5;
    volatile int* sx = reinterpret_cast<volatile int*>(ring - 1024 + 640 + 48 * wq_);
    if ((threadIdx.x & 31) == 0) {
      if (MX_STASH >= 1) {
        sx[6] = re; sx[7] = rrow0; sx[8] = rntile; sx[9] = rnreal | (rn << 16);
        sx[10] = (int)(reinterpret_cast<uintptr_t>(rdone) & 0xffffffffu); sx[11] = (int)(reinterpret_cast<uintptr_t>(rdone) >> 32);
      }
      if (MX_STASH >= 2) {
        sx[0] = e; sx[1] = row0; sx[2] = ntile; sx[3] = nreal;
        sx[4] = (int)(reinterpret_cast<uintptr_t>(done) & 0xffffffffu); sx[5] = (int)(reinterpret_cast<uintptr_t>(done) >> 32);
      }
    }
    __syncwarp();
  }
  const uint32_t zz_ = 0u;
  const uint32_t m16 = 16u + zz_, m64 = 64u + zz_;
  const uint32_t rm16 = 16u, rm64 = 64u;  // rw: constants (the rider decode hides under the host anyway)
  constexpr int XB = N * 128, RXB = RN * 128, WO = XB + RXB;
  static_assert(WO + 2 * WBLK <= SLOT, "combo stage does not fit a ring slot");
  const int ctid = threadIdx.x - CB;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, g = lane >> 2;
  float acc[128];
  float racc[128];  // first RN / 2 live
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < RN / 2; ++i) racc[i] = 0.f;
  uint32_t afrag[2][4], rfrag[MX_ORD == 2 ? 4 : 2][4];
  int prev = -1;
  int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  const int zx_ = (int)(p.mul16 ^ 16u);  // rw: a runtime zero (pins woff / soff in registers)
  mbar_wait(bars + 8 * slot, ph);
  if (t_mid) t_mid[1] = clock64();
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + WO + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + WO + soff);
  for (int it = 0; it < KS; ++it) {
    asm volatile("" : "+r"(woff), "+r"(soff));  // rw: pinned in registers
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + WO + woff;
    const uint8_t* sbase = st + WO + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    const uint64_t rdbase = dbase + (uint64_t)(XB >> 4);
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      if (MX_LDS1 < 2) {
        nwq = *reinterpret_cast<const uint4*>(wbase);
        nsc = *reinterpret_cast<const uint2*>(sbase);
      }
    }
    const uint4 wq = nwq;
    const uint2 sc = nsc;
    const uint4 rwq = *reinterpret_cast<const uint4*>(wbase + WBLK);
    const uint2 rsc = *reinterpret_cast<const uint2*>(sbase + WBLK);
    auto rdec = [&](int j, uint32_t (&ra)[4]) {
      const uint32_t rq = j == 0 ? rwq.x : j == 1 ? rwq.y : j == 2 ? rwq.z : rwq.w;
      const uint32_t rsw = j < 2 ? rsc.x : rsc.y;
      convert8_reuse(rq, scale_pair_sel(rsw, j & 1, rm16), ra, rm16, rm64);
    };
    if constexpr (MX_ORD == 2) rdec(0, rfrag[0]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
      const uint32_t sw = j < 2 ? sc.x : sc.y;
      if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
      if constexpr (MX_ORD == 0) {  // both decodes, then both wgmmas
        rdec(j, rfrag[j & 1]);
        wg_fence();
        wgmma_rs<N>(acc, afrag[j & 1], dbase + 2 * j, 1);
        wgmma_rs<RN>(racc, rfrag[j & 1], rdbase + 2 * j, 1);
      } else if constexpr (MX_ORD == 1) {  // the host's wgmma issues before the rider's decode
        wg_fence();
        wgmma_rs<N>(acc, afrag[j & 1], dbase + 2 * j, 1);
        rdec(j, rfrag[j & 1]);
        wg_fence();
        wgmma_rs<RN>(racc, rfrag[j & 1], rdbase + 2 * j, 1);
      } else {  // the rider's A fragments were decoded one k16 ahead (4 buffers)
        wg_fence();
        wgmma_rs<N>(acc, afrag[j & 1], dbase + 2 * j, 1);
        wgmma_rs<RN>(racc, rfrag[j], rdbase + 2 * j, 1);
      }
      wg_commit();
      if constexpr (MX_ORD == 2) { if (j < 3) rdec(j + 1, rfrag[j + 1]); }
      wg_wait<1>();
      if (j == 0 && prev >= 0) { if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
    }
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  }
  wg_wait<0>();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
  if (t_mid) t_mid[0] = clock64();
  {
    const int wq_ = (threadIdx.x - CB) >> 5;
    const volatile int* sx = reinterpret_cast<const volatile int*>(ring - 1024 + 640 + 48 * wq_);
    if (MX_STASH >= 1) {
      re = sx[6]; rrow0 = sx[7]; rntile = sx[8]; rnreal = sx[9] & 0xffff; rn = sx[9] >> 16;
      rdone = reinterpret_cast<int*>((uintptr_t)(uint32_t)sx[10] | ((uintptr_t)(uint32_t)sx[11] << 32));
    }
    if (MX_STASH >= 2) {
      e = sx[0]; row0 = sx[1]; ntile = sx[2]; nreal = sx[3];
      done = reinterpret_cast<int*>((uintptr_t)(uint32_t)sx[4] | ((uintptr_t)(uint32_t)sx[5] << 32));
    }
  }
// Finish the rider epilogue first to free its accumulators before the host epilogue.
  item_epilogue<RN, CB, EP_REMAT, MAT_SMALL, false>(p, racc, stg, GATED ? 32768 : 34816, re, rrow0, rntile, GATED,
                                                    rdone, pubq, rnreal, nullptr, rn);
  item_epilogue<N, CB, EP_REMAT, MAT_SMALL, true>(p, acc, stg, 0, e, row0, ntile, GATED, done, pubq, nreal, t_mid);
}


// Queue GEMM1 items before GEMM2. GEMM2 waits for its own tile's counter.
#define WW_SCALE0 1
#ifndef WW_BIGSTG
#define WW_BIGSTG 0
#endif

// Wide tiles share a runtime-width epilogue and preserve accumulation order.
#ifndef WW_XPF_MAX
#define WW_XPF_MAX 0     // widths <= this load the next stage's weight codes one k-block ahead (cross-stage)
#endif
#ifndef WW_SLOT
#define WW_SLOT SLOT     // kernel W's ring slot (wide stages only: 256 x 128 + 4608 <= 37888)
#endif
template <int NN, bool CONV_REUSE>
DEVI void ww_wide_loop(float (&acc)[128], uint8_t* ring, uint32_t bars, int& slot, uint32_t& ph, int woff, int soff, int lane,
                       unsigned long long* t_mid, int zx = 0) {
  constexpr int XB = NN * 128;
  constexpr int RS_ = WW_SLOT;
  constexpr bool XPF_ = NN <= WW_XPF_MAX;
  static_assert(XB + WBLK <= WW_SLOT, "wide stage does not fit kernel W's slot");
  const uint32_t m16 = 16u, m64 = 64u;
  uint32_t afrag[2][4];
  int prev = -1;
  mbar_wait(bars + 8 * slot, ph);
  if (t_mid) t_mid[1] = clock64();
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * RS_ + XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * RS_ + XB + soff);
  for (int it = 0; it < KS; ++it) {
    asm volatile("" : "+r"(woff), "+r"(soff));  // rw: pinned in registers
    uint8_t* st = ring + slot * RS_;
    const uint8_t* wbase = st + XB + woff;
    const uint8_t* sbase = st + XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (!XPF_ && it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
    const uint4 wq = nwq;
    const uint2 sc = nsc;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
      const uint32_t sw = j < 2 ? sc.x : sc.y;
      if constexpr (CONV_REUSE) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
      wg_fence();
// The first MMA overwrites the accumulators when WW_SCALE0 is enabled.
      wgmma_rs<NN>(acc, afrag[j & 1], dbase + 2 * j, WW_SCALE0 ? (j > 0 || it > 0) : 1);
      wg_commit();
      if (XPF_ && j == 2 && it + 1 < KS) {  // ww xpf: the next stage's codes while k16 steps 1, 2 run (X and codes share
        const int ns = slot + 1 == NSLOT ? 0 : slot + 1;  // one full barrier)
        mbar_wait(bars + 8 * ns, slot + 1 == NSLOT ? ph ^ 1 : ph);
        nwq = *reinterpret_cast<const uint4*>(ring + ns * RS_ + XB + woff);
        nsc = *reinterpret_cast<const uint2*>(ring + ns * RS_ + XB + soff);
      }
      wg_wait<1>();
      if (j == 0 && prev >= 0) { if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
    }
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  }
  wg_wait<0>();
  if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
}

// Kernel W processes a wide tile with an optional rider.
template <int CB, bool EP_REMAT, bool MAT_SMALL, int FINE>
DEVI void rw_consumer_w(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                        int e, int row0, int ntile, bool GATED, int N, int* done, unsigned long long* t_mid,
                        volatile long long* pubq, int nreal, bool RIDE_, int re, int rrow0, int rntile, int* rdone,
                        int rnreal, int rn) {
  constexpr int RN = MX_RW;
  constexpr bool CR = MAT_SMALL || EP_REMAT;
  const int ctid = threadIdx.x - CB;
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, g = lane >> 2;
  float acc[128];
  if (RIDE_) {
// Stash epilogue coordinates per warp in shared memory.
    {
      const int wq_ = (threadIdx.x - CB) >> 5;
      volatile int* sx = reinterpret_cast<volatile int*>(ring - 1024 + 640 + 48 * wq_);
      if ((threadIdx.x & 31) == 0) {
        if (MX_STASH >= 1) {
          sx[6] = re; sx[7] = rrow0; sx[8] = rntile; sx[9] = rnreal | (rn << 16);
          sx[10] = (int)(reinterpret_cast<uintptr_t>(rdone) & 0xffffffffu); sx[11] = (int)(reinterpret_cast<uintptr_t>(rdone) >> 32);
        }
        if (MX_STASH >= 2) {
          sx[0] = e; sx[1] = row0; sx[2] = ntile; sx[3] = nreal;
          sx[4] = (int)(reinterpret_cast<uintptr_t>(done) & 0xffffffffu); sx[5] = (int)(reinterpret_cast<uintptr_t>(done) >> 32);
        }
      }
      __syncwarp();
    }
    const uint32_t zz_ = 0u;
    const uint32_t m16 = 16u + zz_, m64 = 64u + zz_;
    const uint32_t rm16 = 16u, rm64 = 64u;
    constexpr int XB = 256 * 128, RXB = RN * 128, WO = XB + RXB;
    static_assert(WO + 2 * WBLK <= SLOT, "combo stage does not fit a ring slot");
    float racc[128];  // first RN / 2 live
    uint32_t afrag[2][4], rfrag[2][4];
    int prev = -1;
    int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
    const int zx_ = (int)(p.mul16 ^ 16u);  // rw: a runtime zero (pins woff / soff in registers)
    mbar_wait(bars + 8 * slot, ph);
    if (t_mid) t_mid[1] = clock64();
    uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + WO + woff);
    uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + WO + soff);
    for (int it = 0; it < KS; ++it) {
      asm volatile("" : "+r"(woff), "+r"(soff));  // rw: pinned in registers
      uint8_t* st = ring + slot * SLOT;
      const uint8_t* wbase = st + WO + woff;
      const uint8_t* sbase = st + WO + soff;
      const uint64_t dbase = desc_sw128(smem_u32(st));
      const uint64_t rdbase = dbase + (uint64_t)(XB >> 4);
      if (it > 0) {
        mbar_wait(bars + 8 * slot, ph);
        if (MX_LDS1 < 2) {
          nwq = *reinterpret_cast<const uint4*>(wbase);
          nsc = *reinterpret_cast<const uint2*>(sbase);
        }
      }
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      const uint4 rwq = *reinterpret_cast<const uint4*>(wbase + WBLK);
      const uint2 rsc = *reinterpret_cast<const uint2*>(sbase + WBLK);
      auto rdec = [&](int j, uint32_t (&ra)[4]) {
        const uint32_t rq = j == 0 ? rwq.x : j == 1 ? rwq.y : j == 2 ? rwq.z : rwq.w;
        const uint32_t rsw = j < 2 ? rsc.x : rsc.y;
        convert8_reuse(rq, scale_pair_sel(rsw, j & 1, rm16), ra, rm16, rm64);
      };
      if constexpr (MX_ORD == 2) rdec(0, rfrag[0]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
        const uint32_t sw = j < 2 ? sc.x : sc.y;
        if constexpr (MAT_SMALL || EP_REMAT) convert8_reuse(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64); else convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
        if constexpr (MX_ORD == 0) {  // both decodes, then both wgmmas
          rdec(j, rfrag[j & 1]);
          wg_fence();
          wgmma_rs<256>(acc, afrag[j & 1], dbase + 2 * j, (j > 0 || it > 0));
          wgmma_rs<RN>(racc, rfrag[j & 1], rdbase + 2 * j, (j > 0 || it > 0));
        } else if constexpr (MX_ORD == 1) {  // the host's wgmma issues before the rider's decode
          wg_fence();
          wgmma_rs<256>(acc, afrag[j & 1], dbase + 2 * j, (j > 0 || it > 0));
          rdec(j, rfrag[j & 1]);
          wg_fence();
          wgmma_rs<RN>(racc, rfrag[j & 1], rdbase + 2 * j, (j > 0 || it > 0));
        } else {  // the rider's A fragments were decoded one k16 ahead (4 buffers)
          wg_fence();
          wgmma_rs<256>(acc, afrag[j & 1], dbase + 2 * j, (j > 0 || it > 0));
          wgmma_rs<RN>(racc, rfrag[j], rdbase + 2 * j, (j > 0 || it > 0));
        }
        wg_commit();
        if constexpr (MX_ORD == 2) { if (j < 3) rdec(j + 1, rfrag[j + 1]); }
        wg_wait<1>();
        if (j == 0 && prev >= 0) { if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
      }
      prev = slot;
      if (++slot == NSLOT) { slot = 0; ph ^= 1; }
    }
    wg_wait<0>();
    if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
    {
      const int wq_ = (threadIdx.x - CB) >> 5;
      const volatile int* sx = reinterpret_cast<const volatile int*>(ring - 1024 + 640 + 48 * wq_);
      if (MX_STASH >= 1) {
        re = sx[6]; rrow0 = sx[7]; rntile = sx[8]; rnreal = sx[9] & 0xffff; rn = sx[9] >> 16;
        rdone = reinterpret_cast<int*>((uintptr_t)(uint32_t)sx[10] | ((uintptr_t)(uint32_t)sx[11] << 32));
      }
      if (MX_STASH >= 2) {
        e = sx[0]; row0 = sx[1]; ntile = sx[2]; nreal = sx[3];
        done = reinterpret_cast<int*>((uintptr_t)(uint32_t)sx[4] | ((uintptr_t)(uint32_t)sx[5] << 32));
      }
    }
    item_epilogue<RN, CB, EP_REMAT, MAT_SMALL, false>(p, racc, stg, GATED ? 32768 : 34816, re, rrow0, rntile, GATED,
                                                      rdone, pubq, rnreal, nullptr, rn);
    N = 256;
  } else {
    const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
    const int zw_ = (int)(p.mul16 ^ 16u);
    if (FINE == 0 || N == 256) ww_wide_loop<256, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid, zw_);
    else if (N == 224) ww_wide_loop<224, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid, zw_);
    else if (N == 208) ww_wide_loop<208, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid, zw_);
    else if (N == 192) ww_wide_loop<192, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid, zw_);
    else ww_wide_loop<160, CR>(acc, ring, bars, slot, ph, woff, soff, lane, t_mid, zw_);
    (void)zw_;
  }
  if (t_mid) t_mid[0] = clock64();
  // ---- epilogue through the dedicated staging buffer (runtime width: one copy of the code for every wide class) ----
  const float global_scale = p.gscale[e];
  if (!RIDE_) {  // (a combo's rider epilogue already waited for the staging buffer)
    if (ctid == 0) wait_staging_free(pubq);
    named_bar_sync(1, 256);  // previous item's copy-out is done with the staging buffer
  }
  if (t_mid) t_mid[2] = clock64();
  if (GATED) {
    const int q = wg * 4 + w;
    const int n32 = N >> 5;
#pragma unroll
    for (int j4 = 0; j4 < 8; ++j4) {
      if (j4 < n32) {
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int jj = 4 * j4 + u;
          const float h0 = silu_fast(marlin_scale(acc[4 * jj], global_scale)) * (marlin_scale(acc[4 * jj + 2], global_scale));
          const float h1 = silu_fast(marlin_scale(acc[4 * jj + 1], global_scale)) * (marlin_scale(acc[4 * jj + 3], global_scale));
          r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
        }
        const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
        const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                     "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
      }
    }
    if (FINE != 0 && N == 208) {  // 208 = 6 x 32 + 16: the last 16 tokens (accumulator groups 24, 25)
      uint32_t r[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int jj = 24 + u;
        const float h0 = silu_fast(marlin_scale(acc[4 * jj], global_scale)) * (marlin_scale(acc[4 * jj + 2], global_scale));
        const float h1 = silu_fast(marlin_scale(acc[4 * jj + 1], global_scale)) * (marlin_scale(acc[4 * jj + 3], global_scale));
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 192 + (lane & 15);
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(addr), "r"(r[0]), "r"(r[1]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(1, 256);
    if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
  } else {
    // down: half 0 (tokens 0..127) staged and copied out by the consumers, half 1 (N - 128 tokens) to the publisher
    uint32_t ep_tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid) :: "memory");
    const int ep_ctid = (int)ep_tid - CB;
    const int ep_q = ep_ctid >> 5;
    const int ep_lane = ep_ctid & 31;
#pragma unroll
    for (int j2 = 0; j2 < 8; ++j2) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int ai = 4 * (2 * j2 + u);
        r[2 * u] = bf162_u32(__floats2bfloat162_rn(marlin_scale(acc[ai], global_scale), marlin_scale(acc[ai + 1], global_scale)));
        r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(marlin_scale(acc[ai + 2], global_scale), marlin_scale(acc[ai + 3], global_scale)));
      }
      const int m = ep_lane >> 3, rr = ep_lane & 7;
      const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
      const uint32_t addr = smem_u32(stg + tl * 272 + (ep_q * 16 + 8 * (m & 1)) * 2);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                   "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
#if !WW_BIGSTG
    named_bar_sync(1, 256);
    for (int i = ctid; i < 128 * 16; i += 256) {
      const int tl = i >> 4, c = i & 15;
      *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
          *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
    }
    named_bar_sync(1, 256);
    constexpr int H1 = 0;  // half 1 reuses staging rows 0..
#else
    constexpr int H1 = 128;  // ww bigstg: half 1 in staging rows 128.. (the staging holds all 256 rows)
#endif
    const int nj2 = (N - 128) >> 4;  // half 1: 2, 4, 5, 6 or 8 groups of 16 tokens
#pragma unroll
    for (int j2 = 0; j2 < 8; ++j2) {
      if (j2 < nj2) {
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ai = 4 * (2 * j2 + u + 16);
          r[2 * u] = bf162_u32(__floats2bfloat162_rn(marlin_scale(acc[ai], global_scale), marlin_scale(acc[ai + 1], global_scale)));
          r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(marlin_scale(acc[ai + 2], global_scale), marlin_scale(acc[ai + 3], global_scale)));
        }
        const int m = ep_lane >> 3, rr = ep_lane & 7;
        const int tl = H1 + 8 * (2 * j2 + (m >> 1)) + rr;
        const uint32_t addr = smem_u32(stg + tl * 272 + (ep_q * 16 + 8 * (m & 1)) * 2);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                     "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
      }
    }
    named_bar_sync(1, 256);
    if (ctid == 0) {
      if (H1) enqueue_out(pubq, p.out + ((size_t)row0 * 4096 + ntile * 128) * 2, done, 1, N, row0, nreal);
      else enqueue_out(pubq, p.out + ((size_t)(row0 + 128) * 4096 + ntile * 128) * 2, done, 1, N - 128, row0, nreal);
    }
  }
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: vjeux <https://github.com/vjeux/okc-2026>
// SPDX-License-Identifier: Apache-2.0
// Adapted from vjeux/okc-2026@f35a41e, muse_prefill_layer.py, FusedArgs.
// Modified by removing the unused tail combine while retaining the ABI.
struct FusedArgs {
  Args g1, g2;     // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)
  int* done;       // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)
  unsigned long long* dbg;  // optional per-item timeline: [item][start ns, end ns, smid, cta] (nullptr: off)
  int flags;  // Bit 8 enables fine remainder tiles.
// Retained tail-combine fields preserve the launcher ABI.
  int* cit;        // [max tiles] GEMM2 n-tiles finished per tile
  int* qctl;       // [0] queue head (pops), [1] queue tail (pushes), [2] error flag (a spin limit hit)
  int* tok_left;   // [T] local routes of each token not yet finished
  int* cq;         // [T] combine queue: token + 1 (0: not yet written)
  const int* row_tok;  // [rows] token of each routed row
  const int* rrow; const int* lid; const float* topw; const __nv_bfloat16* pw;  // the combine's inputs
  __nv_bfloat16* out;  // [T, 4096] combined expert output
  int T;
  const int* pg_slots; const int* pg_offsets; int pg_kmax; const uint8_t* pg_tail;
};

#define MOE_FINE_NOINLINE 0
template <int N>
__noinline__ __device__ void consumer_item_ni(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                                              int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,
                                              volatile long long* pubq, int nreal = 256) {
  consumer_item<N>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED, done, t_mid, pubq, nreal);
}

// Tail-combine stays disabled; the caller uses SGLang's finalizer.
#define MOE_CIT 0  // Tail combine stays disabled.
// a completed GEMM2 tile counts down the routes of its rows' tokens; a token whose last route this was is queued
// SPDX-SnippetEnd


// ---- mx riders: work units (MAT_SMALL instantiation) ----
struct RideInfo { int nW, rb, nRide, nH; };
// tiles are sorted by width (plan order 1): wide tiles first, the eligible rider tiles last. Warp-collective.
DEVI RideInfo ride_info(const int4* tiles, int nt, bool pre = false, int z0 = 0) {
  int nW = 0, nE = 0, nH = 0;
  const int lane = threadIdx.x & 31;
  for (int b = 0; b < nt; b += 32) {
    const int i = b + lane;
    const int z = i < nt ? ((pre && b == 0) ? z0 : tiles[i].z) : 0;
    nW += __popc(__ballot_sync(0xffffffffu, z >= 160));
    nH += __popc(__ballot_sync(0xffffffffu, z >= MX_HMIN));
    nE += __popc(__ballot_sync(0xffffffffu, z > 0 && z <= MX_RMAX));
  }
  RideInfo r;
  r.nW = nW;
  r.nH = nH;
  r.nRide = min(nH, nE);
  r.rb = nt - nE;
  return r;
}
// Map each work unit to its GEMM and host/rider tile.
DEVI void unit_of(int u, int nt, const RideInfo& ri, bool& second, int& tile, int& ntile, int& rtile, int& rntile) {
  const int nt2 = nt - ri.nRide;
  int t2;
  if (u < nt2 * 64) {
    second = false;
    if (u < nt2 * 32) { t2 = (u / 8) % nt2; ntile = (u / (nt2 * 8)) * 8 + u % 8; }
    else { const int r = u - nt2 * 32; t2 = r / 32; ntile = 32 + r % 32; }
  } else {
    second = true;
    const int v = u - nt2 * 64;
    t2 = v / 32; ntile = v % 32;
  }
  tile = t2 < ri.rb ? t2 : t2 + ri.nRide;
  rtile = tile < ri.nRide ? ri.rb + tile : -1;
  rntile = ntile;
}

// ---- mx W / N split: work units per kernel part (PART 1 = W, 2 = N, 0 = the single-kernel ride order) ----
#ifndef MOE_N_THREADS
#define MOE_N_THREADS MOE_FUSED_THREADS  // kernel N's block size (mn: a 3-4 consumer-WG kernel N plugs in here)
#endif
DEVI int part_tiles(int PART_, int nt, const RideInfo& ri) {
  return PART_ == 1 ? ri.nW : (PART_ == 2 ? nt - ri.nW - ri.nRide : nt - ri.nRide);
}
// W and N split wide/rider work from narrow tiles and can overlap.
#ifndef MX_COMBO_US
#define MX_COMBO_US 11.f  // a rider's cost to its host (us), measured in W
#endif
DEVI float item_us(int z) {  // per-item SM time (us, gate / down average) at T~753, from s_b's item traces
  if (z >= 160) return 0.155f * z + 1.5f;
  return z <= 8 ? 10.2f : z <= 16 ? 10.9f : z <= 32 ? 12.0f : z <= 64 ? 16.6f : z <= 96 ? 19.7f : 22.5f;
}
// warp-collective: kernel W's CTA count out of G
DEVI int w_grid(const int4* tiles, int nt, const RideInfo& ri, int G) {
  const int lane = threadIdx.x & 31;
  float cw = 0.f, cn = 0.f;
  for (int i = lane; i < nt; i += 32) {
    const int z = tiles[i].z;
    if (i < ri.nW) cw += item_us(z) + (i < ri.nRide ? MX_COMBO_US : 0.f);
    else if (i < ri.rb || i >= ri.rb + ri.nRide) cn += item_us(z);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    cw += __shfl_xor_sync(0xffffffffu, cw, o);
    cn += __shfl_xor_sync(0xffffffffu, cn, o);
  }
  if (cn <= 0.f) return G;
  const int g = (int)ceilf((float)G * cw / (cw + cn)) + MX_WBIAS;
  return g < 1 ? 1 : (g > G ? G : g);
}
template <int PART_>
DEVI void part_unit(int u, int nt, const RideInfo& ri, bool& second, int& tile, int& ntile, int& rtile, int& rntile) {
  if constexpr (PART_ == 0) {
    unit_of(u, nt, ri, second, tile, ntile, rtile, rntile);
  } else {
    const int m = part_tiles(PART_, nt, ri);
    int t2;
    if (u < m * 64) {
      second = false;
      if (PART_ != 0) { t2 = u >> 6; ntile = u & 63; }  // rw/ww: W (and N) tile-major (GEMM1 NT = 64)
      else if (u < m * 32) { t2 = (u / 8) % m; ntile = (u / (m * 8)) * 8 + u % 8; }
      else { const int r = u - m * 32; t2 = r / 32; ntile = 32 + r % 32; }
    } else {
      second = true;
      const int v = u - m * 64;
      t2 = v / 32; ntile = v % 32;
    }
    if constexpr (PART_ == 1) {
      tile = t2;
      rtile = tile < ri.nRide ? ri.rb + tile : -1;
    } else {
      tile = t2 < ri.rb - ri.nW ? ri.nW + t2 : ri.nW + t2 + ri.nRide;
      rtile = -1;
    }
    rntile = ntile;
  }
}
#define RW_WAITMODE 0

// Every producer lane follows uniform control flow. Transfer issue slots are lane-pinned.
DEVI bool rw_elect() {
  uint32_t r;
  asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\nselp.u32 %0, 1, 0, P;\n}\n" : "=r"(r));
  return r != 0;
}
DEVI void rw_wait_l0(uint32_t bar, uint32_t parity) {  // lane 0 waits (try_wait suspends), the warp re-converges
  if ((threadIdx.x & 31) == 0) mbar_wait(bar, parity);
  __syncwarp();
}
DEVI void rw_wait_all(uint32_t bar, uint32_t parity) {  // warp-uniform exit: the warp stays provably converged
  if (RW_WAITMODE == 2) {
    if ((threadIdx.x & 31) == 0) mbar_wait(bar, parity);
    __syncwarp();
    return;
  }
  while (true) {
    uint32_t ok;
    asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    if (__all_sync(0xffffffffu, ok != 0)) break;
    if (RW_WAITMODE == 1) __nanosleep(32);
  }
}
// Keep producer address arithmetic on the uniform datapath.
DEVI uint32_t rw_uni(uint32_t v) { return __reduce_max_sync(0xffffffffu, v); }
DEVI const uint8_t* rw_unip(const uint8_t* p) {
  const uint64_t x = reinterpret_cast<uint64_t>(p);
  const uint32_t lo = rw_uni((uint32_t)x), hi = rw_uni((uint32_t)(x >> 32));
  return reinterpret_cast<const uint8_t*>(((uint64_t)hi << 32) | lo);
}
DEVI int4 rw_bcast4(int4 v) {
  v.x = __shfl_sync(0xffffffffu, v.x, 0); v.y = __shfl_sync(0xffffffffu, v.y, 0);
  v.z = __shfl_sync(0xffffffffu, v.z, 0); v.w = __shfl_sync(0xffffffffu, v.w, 0);
  return v;
}
// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: vjeux <https://github.com/vjeux/okc-2026>
// SPDX-License-Identifier: Apache-2.0
// Adapted from vjeux/okc-2026@f35a41e, muse_prefill_layer.py, fused kernel and planner.
// Modified tile widths, scheduling and pre-gathered slots.
// The native planner reads exactly eight route slots per physical token.
constexpr int kNativeRouteSlots = 8;
template <int FINE, bool DIRECT_PG = false, bool MAT_SMALL = false, int PART = 0, int MAX_ROUTED_ROWS = 0>
#define MOE_EARLY_INIT 0  // 1: shared-memory barrier setup before the PDL wait (overlaps the gather's tail)
__global__ void __launch_bounds__(PART == 2 ? MOE_N_THREADS : MOE_FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {
  // At most MAX_ROUTED_ROWS *total* local routes, even with repeated IDs.
  // The ordinary planner can emit only N8/N16/N32/N64 and no rider host.
  static_assert(MAX_ROUTED_ROWS == 0 ||
      (MAX_ROUTED_ROWS == 64 && FINE && !DIRECT_PG && MAT_SMALL && PART == 0));
  constexpr bool narrow_tiles_only = MAX_ROUTED_ROWS != 0;
  constexpr bool supports_riders = MAT_SMALL && MX_RIDE && !narrow_tiles_only;
  if constexpr (PART == 1) {  // mx W: the gather's results first, then let kernel N launch
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  } else if constexpr (PART == 2) {  // mx N: runs next to W (no wait here; see the end)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  } else if constexpr (!MOE_EARLY_INIT) pdl_enter();
  // rw: tile count / first widths / ride info / W's share / the producer's first item before the barrier setup
  const int nt_pre_ = PART != 0 ? *fa.g1.ntiles : 0;
  const int z_pre_ = PART != 0 ? fa.g1.tiles[threadIdx.x & 31].z : 0;
  RideInfo ri_pre_;
  ri_pre_.nW = 0; ri_pre_.rb = 0; ri_pre_.nRide = 0; ri_pre_.nH = 0;
  if constexpr (PART != 0) ri_pre_ = ride_info(fa.g1.tiles, nt_pre_, true, z_pre_);
  if constexpr (PART == 1 && MX_CONC) {
    if ((int)blockIdx.x >= w_grid(fa.g1.tiles, nt_pre_, ri_pre_, (int)gridDim.x)) {  return; }
  }
  int item0_ = -1;
  if (PART == 2 && threadIdx.x == MOE_PB) item0_ = atomicAdd(fa.done + nt_pre_, 1);
  if (PART == 1 && 1 && threadIdx.x == MOE_PB) item0_ = atomicAdd(fa.g1.counter, 1);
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
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (MOE_EARLY_INIT) pdl_enter();
  const int nt = PART != 0 ? nt_pre_ : *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT;
  RideInfo ri;
  ri.nW = 0; ri.rb = nt; ri.nRide = 0;
  if constexpr (supports_riders) ri = PART != 0 ? ri_pre_ : ride_info(fa.g1.tiles, nt);  // mx: every warp, converged
  const int nitems = (supports_riders) ? part_tiles(PART, nt, ri) * (fa.g1.NT + fa.g2.NT) : n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (MOE_CONS_FIRST ? threadIdx.x >= 256 : threadIdx.x < 128) {
    if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (PART == 1 ? threadIdx.x < MOE_PB + 32 : threadIdx.x == MOE_PB) {  // rw: W: producer warp; N: one thread
      if constexpr (PART == 1) {
      const int plane = threadIdx.x - MOE_PB;
      int k = 0;
      uint32_t iph = 0;
      while (true) {
        rw_wait_l0(ibar + 16 + 8 * k, iph ^ 1);
        int item_ = 0;
        if (plane == 0) { item_ = item0_ >= 0 ? item0_ : atomicAdd(PART == 2 ? fa.done + nt : fa.g1.counter, 1); item0_ = -1; }
        const int item = __shfl_sync(0xffffffffu, item_, 0);
        if (rw_elect()) { iring[k] = item; mbar_arrive(ibar + 8 * k); }
        __syncwarp();
        if (item >= nitems) break;
        bool sec_u = item >= n1;
        int tile, ntile, rtile = -1, rntile = 0;
        if constexpr (supports_riders) part_unit<PART>(item, nt, ri, sec_u, tile, ntile, rtile, rntile);
        const bool second = sec_u;
        const Args& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        if constexpr (supports_riders) {
        } else if constexpr (MAT_SMALL) {
          if (item < n1 && it2 < nt * 32) {
            tile = (it2 / 8) % nt; ntile = (it2 / (nt * 8)) * 8 + it2 % 8;
          } else if (item < n1) {
            const int rest = it2 - nt * 32; tile = rest / 32; ntile = 32 + rest % 32;
          } else { tile = it2 / 32; ntile = it2 % 32; }
        } else { tile = it2 / p.NT; ntile = it2 - tile * p.NT; }
        const int4 ti = rw_bcast4(p.tiles[tile]);
        const int e = ti.x, row0 = ti.y, n = ti.z;
        if (second) {
          const int need = fa.g1.NT;
          int v;
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
            if (__all_sync(0xffffffffu, v >= need)) break;
            __nanosleep(64);
          }
          if (supports_riders && rtile >= 0) {  // mx: the rider's tile too
            while (true) {
              asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + rtile) : "memory");
              if (__all_sync(0xffffffffu, v >= need)) break;
              __nanosleep(64);
            }
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_for(n);
        if (supports_riders && rtile >= 0) {  // mx: host + rider stages (kps = 1 for every host)
          const int4 rti = rw_bcast4(p.tiles[rtile]);
          const uint32_t rxb = rw_uni(rti.z * 128);
          const uint8_t* rwsrc = rw_unip(p.wrep + ((size_t)(rti.x * p.NT + rntile) * KS) * WBLK);
          const uint8_t* rxsrc = rw_unip(p.xt + (size_t)rti.y * 8192);
          const uint32_t xb = rw_uni(n * 128);
          const uint8_t* wsrc = rw_unip(p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK);
          const uint8_t* xsrc = rw_unip(p.xt + (size_t)row0 * 8192);
          // rw lean producer: incremental sources, ring base outside the loop
          const uint32_t ring_s_ = smem_u32(ring);
          const uint32_t stx_ = xb + rxb + 2 * WBLK;
          const uint8_t* xs_ = xsrc;
          const uint8_t* rxs_ = rxsrc;
          const uint8_t* ws_ = wsrc;
          const uint8_t* rws_ = rwsrc;
          if (1 && MOE_L2PF > 0 && rw_elect()) { prefetch_l2(wsrc, WBLK); prefetch_l2(rwsrc, WBLK); }
          for (int it = 0; it < KS; ++it) {
            rw_wait_all(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
            slot_proxy_fence();
            const uint32_t full = bars + 8 * slot;
            const uint32_t dst = ring_s_ + slot * SLOT;
            if (rw_elect()) {
              mbar_expect_tx(full, stx_);
              bulk_g2s(dst, xs_, xb, full);
              bulk_g2s(dst + xb + MX_RW * 128, ws_, WBLK, full);
              bulk_g2s(dst + xb, rxs_, rxb, full);
              bulk_g2s(dst + xb + MX_RW * 128 + WBLK, rws_, WBLK, full);
              if (1 && MOE_L2PF > 0 && it + 1 < KS) { prefetch_l2(ws_ + WBLK, WBLK); prefetch_l2(rws_ + WBLK, WBLK); }
            }
            xs_ += xb; rxs_ += rxb; ws_ += WBLK; rws_ += WBLK;
            __syncwarp();
            if (++slot == NSLOT) { slot = 0; ph ^= 1; }
          }
          k ^= 1;
          if (k == 0) iph ^= 1;
          continue;
        }
        if (plane == 0) {  // rw: plain item stages by one thread (s_b's code)
        const uint32_t xb = n * 128;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
        const bool direct_pg = DIRECT_PG && !second;
        const int pg_pos = direct_pg ? row0 - fa.pg_offsets[e] : 0;
        const int pg_slot_id = direct_pg && n==256 ? fa.pg_slots[e * fa.pg_kmax + (pg_pos >> 8)] : 0;
        const uint8_t* xsrc = direct_pg ? (n==256 ? p.xt + (size_t)pg_slot_id * 2097152
                                               : fa.pg_tail + (size_t)e*2097152 + (size_t)(pg_pos&255)*8192)
                                      : p.xt + (size_t)row0 * 8192;
        const bool pf = MOE_L2PF > 0 && (MOE_L2PF_ALL || kps >= 2);
        if (pf) {  // the item's first stages: a head start while the previous item's last stages are consumed
          for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
        }
        for (int it = 0; it < KS / kps; ++it) {
          if (pf && it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
          slot_proxy_fence();
          const uint32_t full = bars + 8 * slot;
          const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;
          mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? kps * WBLK : 0) + (!lx && !lw ? 16 : 0));
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          if (lx) bulk_g2s(dst,xsrc+(size_t)it*kps*xb,kps*xb,full);
          if (lw) bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
          if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);
          if (++slot == NSLOT) { slot = 0; ph ^= 1; }
        }
        }
        __syncwarp();
        slot = __shfl_sync(0xffffffffu, slot, 0);
        ph = __shfl_sync(0xffffffffu, ph, 0);
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
          } else {
      int k = 0;
      uint32_t iph = 0;
      while (true) {
        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
        const int item = item0_ >= 0 ? item0_ : atomicAdd(PART == 2 ? fa.done + nt : fa.g1.counter, 1);
        item0_ = -1;
        iring[k] = item;
        mbar_arrive(ibar + 8 * k);
        if (item >= nitems) break;
        bool sec_u = item >= n1;
        int tile, ntile, rtile = -1, rntile = 0;
        if constexpr (supports_riders) part_unit<PART>(item, nt, ri, sec_u, tile, ntile, rtile, rntile);
        const bool second = sec_u;
        const Args& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        if constexpr (supports_riders) {
        } else if constexpr (MAT_SMALL) {
          if (item < n1 && it2 < nt * 32) {
            tile = (it2 / 8) % nt; ntile = (it2 / (nt * 8)) * 8 + it2 % 8;
          } else if (item < n1) {
            const int rest = it2 - nt * 32; tile = rest / 32; ntile = 32 + rest % 32;
          } else { tile = it2 / 32; ntile = it2 % 32; }
        } else { tile = it2 / p.NT; ntile = it2 - tile * p.NT; }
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
          if (supports_riders && rtile >= 0) {  // mx: the rider's tile too
            while (true) {
              asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + rtile) : "memory");
              if (v >= need) break;
              __nanosleep(64);
            }
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_for(n);
        if (supports_riders && rtile >= 0) {  // mx: host + rider stages (kps = 1 for every host)
          const int4 rti = p.tiles[rtile];
          const uint32_t rxb = rti.z * 128;
          const uint8_t* rwsrc = p.wrep + ((size_t)(rti.x * p.NT + rntile) * KS) * WBLK;
          const uint8_t* rxsrc = p.xt + (size_t)rti.y * 8192;
          const uint32_t xb = n * 128;
          const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
          const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
          if (MOE_L2PF > 0) { prefetch_l2(wsrc, WBLK); prefetch_l2(rwsrc, WBLK); }
          for (int it = 0; it < KS; ++it) {
            if (MOE_L2PF > 0 && it + MOE_L2PF < KS) {
              prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * WBLK, WBLK);
              prefetch_l2(rwsrc + (size_t)(it + MOE_L2PF) * WBLK, WBLK);
            }
            mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
            slot_proxy_fence();
            const uint32_t full = bars + 8 * slot;
            mbar_expect_tx(full, xb + rxb + 2 * WBLK);
            const uint32_t dst = smem_u32(ring + slot * SLOT);
            bulk_g2s(dst, xsrc + (size_t)it * xb, xb, full);
            bulk_g2s(dst + xb + MX_RW * 128, wsrc + (size_t)it * WBLK, WBLK, full);
            bulk_g2s(dst + xb, rxsrc + (size_t)it * rxb, rxb, full);
            bulk_g2s(dst + xb + MX_RW * 128 + WBLK, rwsrc + (size_t)it * WBLK, WBLK, full);
            if (++slot == NSLOT) { slot = 0; ph ^= 1; }
          }
          k ^= 1;
          if (k == 0) iph ^= 1;
          continue;
        }
        const uint32_t xb = n * 128;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
        const bool direct_pg = DIRECT_PG && !second;
        const int pg_pos = direct_pg ? row0 - fa.pg_offsets[e] : 0;
        const int pg_slot_id = direct_pg && n==256 ? fa.pg_slots[e * fa.pg_kmax + (pg_pos >> 8)] : 0;
        const uint8_t* xsrc = direct_pg ? (n==256 ? p.xt + (size_t)pg_slot_id * 2097152
                                               : fa.pg_tail + (size_t)e*2097152 + (size_t)(pg_pos&255)*8192)
                                      : p.xt + (size_t)row0 * 8192;
        const bool pf = MOE_L2PF > 0 && (MOE_L2PF_ALL || kps >= 2);
        if (pf) {  // the item's first stages: a head start while the previous item's last stages are consumed
          for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
        }
        for (int it = 0; it < KS / kps; ++it) {
          if (pf && it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
          slot_proxy_fence();
          const uint32_t full = bars + 8 * slot;
          const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;
          mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? kps * WBLK : 0) + (!lx && !lw ? 16 : 0));
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          if (lx) bulk_g2s(dst,xsrc+(size_t)it*kps*xb,kps*xb,full);
          if (lw) bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
          if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);
          if (++slot == NSLOT) { slot = 0; ph ^= 1; }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
          }
    } else if (threadIdx.x >= MOE_PB + 32 && threadIdx.x < MOE_PB + 64) {
// The publisher waits for async writes before releasing staging and publishing completion.
      const int lane = threadIdx.x - (MOE_PB + 32);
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
          const int kraw_ = reinterpret_cast<volatile int*>(e)[4], kind = kraw_ & 255, amount = reinterpret_cast<volatile int*>(e)[5];
          const uint32_t soff_ = (uint32_t)(kraw_ >> 8) * 1024u;  // mx: the job's staging region
          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy
            if (lane == 0) {
              bulk_s2g(dst, stg_s + soff_, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {  // token rows of 256 bytes (272-byte staging pitch): the warp copies them, 16 bytes per lane
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) = *reinterpret_cast<const uint4*>(stg + soff_ + tl * 272 + c * 16);
            }
          }
          __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          int old = -1;
          if (lane == 0) {
            if (d) {
              if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first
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
    if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0;
    volatile long long* pq = pubq;
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      if (MOE_ALLLANE_RELEASE || threadIdx.x == MOE_CB) mbar_arrive(ibar + 16 + 8 * k);  // all: each reader orders its own read
      if (item >= nitems) {
        if (threadIdx.x == MOE_CB) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
        }
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      unsigned long long t_start = 0;
      if (false /* item tracing disabled */) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));
      bool sec_u = item >= n1;
      int tile, ntile, rtile = -1, rntile = 0;
      if constexpr (supports_riders) part_unit<PART>(item, nt, ri, sec_u, tile, ntile, rtile, rntile);
      const bool first = !sec_u;
      const Args& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      int mx_rw = 0;
        if constexpr (supports_riders) {
        } else if constexpr (MAT_SMALL) {
          if (item < n1 && it2 < nt * 32) {
            tile = (it2 / 8) % nt; ntile = (it2 / (nt * 8)) * 8 + it2 % 8;
          } else if (item < n1) {
            const int rest = it2 - nt * 32; tile = rest / 32; ntile = 32 + rest % 32;
          } else { tile = it2 / 32; ntile = it2 % 32; }
        } else { tile = it2 / p.NT; ntile = it2 - tile * p.NT; }
      const int4 ti = p.tiles[tile];
      int* dn = first ? fa.done + tile : ((MOE_CIT && fa.cit != nullptr) ? fa.cit + tile : nullptr);
      unsigned long long t_mid = 0;
      unsigned long long* tm = (false /* item tracing disabled */) ? &t_mid : nullptr;
      if constexpr (PART == 1) {  // rw: kernel W = one consumer call (combos and plain wide items)
        int4 rti = make_int4(0, 0, 0, 0);
        int* rdn = nullptr;
        if (rtile >= 0) { rti = p.tiles[rtile]; rdn = first ? fa.done + rtile : nullptr; }
        rw_consumer_w<MOE_CB, !DIRECT_PG, MAT_SMALL, FINE>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, ti.z, dn, tm, pq, ti.w,
                                                       rtile >= 0, rti.x, rti.y, rntile, rdn, rti.w, rti.z);
      } else
      if (supports_riders && rtile >= 0) {  // mx: host + rider
        const int4 rti = p.tiles[rtile];
        int* rdn = first ? fa.done + rtile : nullptr;
        mx_rw = rti.z;
#define MX_C(HN_) consumer_combo<HN_, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w, rti.x, rti.y, rntile, rdn, rti.w, rti.z)
        if constexpr (supports_riders && PART != 2) {
          if (MX_HMIN <= 224 && ti.z == 224) { if constexpr (FINE != 0 && MX_HMIN <= 224) MX_C(224); }
          else MX_C(256);
        }
#undef MX_C
      } else
      if constexpr (DIRECT_PG) {
      switch (ti.z) {
        case 32: consumer_item<32, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 64: consumer_item<64, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 16: consumer_item<16, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 8: consumer_item<8, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 128: consumer_item<128, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 160:
          if constexpr (FINE != 0) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<160, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
        case 192:
          if constexpr (FINE != 0) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<192, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
        case 96: if constexpr(FINE != 0) consumer_item<96, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 224: if constexpr(FINE != 0) consumer_item<224, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        default: consumer_item<256, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
      }
      } else if constexpr (narrow_tiles_only) {
        switch (ti.z) {
          case 8:
            consumer_item<8, MOE_CB, true, true>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            break;
          case 16:
            consumer_item<16, MOE_CB, true, true>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            break;
          case 32:
            consumer_item<32, MOE_CB, true, true>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            break;
        case 64: if constexpr (PART != 1) consumer_item<64, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
          default:
            asm volatile("trap;");
        }
      } else {
      switch (ti.z) {
        case 208: if constexpr(FINE != 0 && PART != 2) consumer_item<208, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 32: if constexpr (PART != 1) consumer_item<32, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 64: if constexpr (PART != 1) consumer_item<64, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 16: if constexpr (PART != 1) consumer_item<16, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 8: if constexpr (PART != 1) consumer_item<8, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 128: if constexpr (PART != 1) consumer_item<128, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 160:
          if constexpr (FINE != 0 && PART != 2) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<160, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
        case 192:
          if constexpr (FINE != 0 && PART != 2) {
            if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
            else consumer_item<192, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          }
          break;
        case 96: if constexpr(FINE != 0 && PART != 1) consumer_item<96, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 224: if constexpr(FINE != 0 && PART != 2) consumer_item<224, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        default: if constexpr (PART != 2) consumer_item<256, MOE_CB, !DIRECT_PG, MAT_SMALL>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
      }
      }
      if (false /* item tracing disabled */) {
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
  }
  if constexpr (PART == 2) {  // mx N: the combine (plain launch after N) must see W's output too
    if (threadIdx.x == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
  }
}

// ---- routing plan: per-expert tiles of 256 rows plus one remainder tile of 32/64/128/256 ----
// an expert's last (remainder) tile: 32 or 64 rows when it fits, else the rows rounded up to 32
DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 8) return 8;
  if (r <= 16) return 16;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (!fine) return r <= 128 ? 128 : 256;
  if ((MOE_FINE_MASK & 1) && r <= 96) return 96;
  if (r <= 128) return 128;
  if ((MOE_FINE_MASK & 2) && r <= 160) return 160;
  if ((MOE_FINE_MASK & 4) && r <= 192) return 192;
  if (fine && r <= 208) return 208;
  if ((MOE_FINE_MASK & 8) && r <= 224) return 224;
  return 256;
}
#define MOE_SPLIT_REM 1
// The non-fine path may split a remainder to avoid overpadding.
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
  if (MOE_SPLIT_REM && !fine && r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128, 0);
  } else {
    na = rem_tile(r, fine);
    nb = 0;
  }
}
DEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
                    int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {
  const int fine=order>>8;order&=255;
  const int c=counts[e],full=c>>8,r=c&255;
  int nr,nb;rem_tiles(r,fine,nr,nb);
  const int rows=full*256+nr+nb,nt=full+(nr>0)+(nb>0);
  constexpr int widths[11]={256,224,208,192,160,128,96,64,32,16,8};
  int cnt[13],incl[13],tot[13];cnt[0]=rows;cnt[12]=nt;
#pragma unroll
  for(int k=0;k<11;++k)cnt[k+1]=(k==0?full:0)+(nr==widths[k])+(nb==widths[k]);
#pragma unroll
  for(int k=0;k<13;++k) {
    int v=cnt[k];
#pragma unroll
    for(int o=1;o<32;o<<=1){int a=__shfl_up_sync(0xffffffffu,v,o);if(e>=o)v+=a;}
    incl[k]=v;tot[k]=__shfl_sync(0xffffffffu,v,31);
  }
  const int r0=incl[0]-rows;offsets[e]=r0;rows_per_expert[e]=rows;
  if(e==31)*ntiles=tot[12];
  if(order==0) {
    const int t0=incl[12]-nt;
    for(int i=0;i<full;++i)tiles[t0+i]=make_int4(e,r0+256*i,256,256);
    if(nr)tiles[t0+full]=make_int4(e,r0+256*full,nr,nb?nr:r);
    if(nb)tiles[t0+full+1]=make_int4(e,r0+256*full+nr,nb,r-nr);
    return;
  }
  int base=0;
#pragma unroll
  for(int k=0;k<11;++k) {
    int idx=base+incl[k+1]-cnt[k+1];
    if(k==0)for(int i=0;i<full;++i)tiles[idx++]=make_int4(e,r0+256*i,256,256);
    if(nr==widths[k])tiles[idx++]=make_int4(e,r0+256*full,nr,nb?nr:r);
    if(nb==widths[k])tiles[idx++]=make_int4(e,r0+256*full+nr,nb,r-nr);
    base+=tot[k+1];
  }
}


// Same plan and route rows as gather; no live activation loads or copies.
// an expert's remainder rows as one or two tiles: without fine widths, 129..192 rows become 128 + 32/64 (cheaper than
// one 256-row tile: ~22 + 11..16 vs ~41 us per weight n-tile item)
// SPDX-SnippetEnd

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: vjeux <https://github.com/vjeux/okc-2026>
// SPDX-License-Identifier: Apache-2.0
// Adapted from vjeux/okc-2026@f35a41e, muse_prefill_layer.py, routing helpers.
// Modified gather for rank-local experts and pre-normalized BF16 rows.
// ---- normalize the pooler output and scatter each token's row into its local routes' tile slots ----
// p: [T, 4096] bf16; lid/pos: [T, 8]; writes xt (tile layout); zero-fills pad rows; rrow[t*8+k] = row (or -1)
#define MOE_GATHER_MINB 1
#define MOE_PADFILL 1
#define MOE_PADFILL_PARTS 8  // pad-fill blocks per expert (fewer blocks: the gather grid fits one wave at small T)
// Build the offsets and tile plan in the gather kernel.
template <bool PLAN, bool JOINED_ROWS = false>
__global__ void __launch_bounds__(256, MOE_GATHER_MINB) moe_gather_kernel(const __nv_bfloat16* __restrict__ p,
                                                         const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid,
                                                         const int* __restrict__ pos, const int* __restrict__ offsets_in,
                                                         const int* __restrict__ counts, uint8_t* __restrict__ xt,
                                                         int* __restrict__ rrow, int T, int* __restrict__ offsets_out = nullptr,
                                                         int4* __restrict__ tiles = nullptr, int* __restrict__ ntiles = nullptr,
                                                         int* __restrict__ rows_out = nullptr, int order = 0,
                                                         int* __restrict__ row_tok = nullptr, int* __restrict__ cq = nullptr,
                                                         int* __restrict__ qtail = nullptr) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int fine = order >> 8;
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
    // pad-row zero fill: block (T + e*PARTS + part) zeroes part of expert e's pad rows
    const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    // remainder tile(s): pad rows [used, width) of each; tile layout: 64 stage blocks of width * 128 B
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
  // Each vector instruction covers all8 adjacent chunks per stage; second vector is32 stages later.
  constexpr int activation_stride = JOINED_ROWS ? 4096 + 32 : 4096;
  const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * activation_stride + tid * 8);
  uint4 v0 = src[0], v1 = src[256];
  // the token's routes (row base, tile rows, row in tile), worked out by 8 threads while the row load is in flight
  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  if constexpr (PLAN) __syncwarp();
  if (tid < 8) {
    const int k = tid;
    const int l = lid[tok * 8 + k];
    if (l < 0 || l >= 32) {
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
      if (row_tok != nullptr) row_tok[row0 + lr] = tok;  // CIT: which token a GEMM2 row belongs to
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
    if (cq != nullptr) {  // CIT: a token without local routes is ready now (its combine writes zeros)
      const unsigned lm = __ballot_sync(0xffu, l >= 0 && l < 32);
      if (k == 0 && lm == 0) {
        const int i = atomicAdd(qtail, 1);
        asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(cq + i), "r"(tok + 1) : "memory");
      }
    }
  }
  // Input already passed the fused pre-expert RMSNorm. Preserve BF16 bits.
  // This barrier still publishes route metadata from threads0..7 to the CTA.
  __syncthreads();
  const uint32_t outw[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
  const int stg = tid >> 3, ch0 = tid & 7;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];  // (written before the reduction's __syncthreads)
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (size_t)32 * n * 128 + ((ch0 ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

}  // namespace okc_moe
// SPDX-SnippetEnd


#include <cuda_runtime.h>
using namespace okc_moe;

#include <stdexcept>
#include <string>

// Report immediate launch errors without synchronizing.
static inline void native_cuda_check(
    cudaError_t error, const char* expression, const char* file, int line) {
  if (error != cudaSuccess) {
    throw std::runtime_error(
        std::string("native prefill CUDA API: ") + expression + " at " + file
        + ":" + std::to_string(line) + ": " + cudaGetErrorString(error));
  }
}
#define NATIVE_CUDA_CHECK(call) native_cuda_check((call), #call, __FILE__, __LINE__)

template <typename... KArgs, typename... Args>
static inline void okc_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  NATIVE_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...));
}
void k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
                       int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st,
                       int* row_tok, int* cq, int* qtail, bool joined_rows) {
  const auto kernel = joined_rows ? moe_gather_kernel<true, true> : moe_gather_kernel<true>;
  okc_launch(kernel, dim3(T + (MOE_PADFILL ? 32 * MOE_PADFILL_PARTS : 0)), dim3(256), 0, st, (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, (const int*)nullptr, counts, (uint8_t*)xt, rrow, T,
             offsets, (int4*)tiles, ntiles, rows, order, row_tok, cq, qtail);
}
static Args make_args(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out,
                      int NT, int smem, int* counter) {
  Args a;
  a.wrep = (const uint8_t*)wrep; a.xt = (const uint8_t*)xt; a.tiles = (const int4*)tiles; a.ntiles = ntiles;
  a.gscale = gscale; a.out = (uint8_t*)out; a.NT = NT; a.smem_bytes = smem; a.counter = counter; a.flags = 0; a.mul16 = 16u; a.mul64 = 64u;
  return a;
}
void k_moe_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
                 const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg, int flags,
                 cudaStream_t st, int* cit, int* qctl, int* tok_left, int* cq, const int* row_tok, const int* rrow,
                 const int* lid, const float* topw, const void* pw, void* out, int T) {
  FusedArgs fa;
  fa.cit = cit; fa.qctl = qctl; fa.tok_left = tok_left; fa.cq = cq; fa.row_tok = row_tok; fa.rrow = rrow; fa.lid = lid;
  fa.topw = topw; fa.pw = (const __nv_bfloat16*)pw; fa.out = (__nv_bfloat16*)out; fa.T = T;
  fa.dbg = (unsigned long long*)dbg;
  fa.flags = flags;
  fa.g1 = make_args(w13, xt, tiles, ntiles, gs13, inter, 64, smem, counter);
  fa.g2 = make_args(w2, inter, tiles, ntiles, gs2, y, 32, smem, counter);
  fa.g1.flags = flags;
  fa.g2.flags = flags;
  fa.done = done;
  fa.pg_slots=nullptr; fa.pg_offsets=nullptr; fa.pg_kmax=0; fa.pg_tail=nullptr;
  if (T >= 1 && T <= 32 && ((fa.flags >> 8) & 1)) {
    if (T <= 64 / kNativeRouteSlots) {
      okc_launch(moe_fused_persistent<1,false,true,0,64>, dim3((unsigned)nctas),
                 dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
      return;
    }
    okc_launch(moe_fused_persistent<1,false,true,0>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
    return;
  }
  if (T >= 512 && T < 2048) {
    // mx: kernel W (wide items + riders), then kernel N (the other items), PDL-chained
    if ((fa.flags >> 8) & 1) {
      okc_launch(moe_fused_persistent<1,false,true,1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
      okc_launch(moe_fused_persistent<1,false,true,2>, dim3((unsigned)nctas), dim3(MOE_N_THREADS), (size_t)smem, st, fa);
    } else {
      okc_launch(moe_fused_persistent<0,false,true,1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
      okc_launch(moe_fused_persistent<0,false,true,2>, dim3((unsigned)nctas), dim3(MOE_N_THREADS), (size_t)smem, st, fa);
    }
    return;
  }
  if ((fa.flags >> 8) & 1)  // bit 8: fine remainder tiles (the plan used the same flag)
    okc_launch(moe_fused_persistent<1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
  else
    okc_launch(moe_fused_persistent<0>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
}
void k_moe_init(int smem) {
  NATIVE_CUDA_CHECK(cudaFuncSetAttribute(moe_fused_persistent<1,false,true,0,64>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  NATIVE_CUDA_CHECK(cudaFuncSetAttribute(moe_fused_persistent<1,false,true,0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  NATIVE_CUDA_CHECK(cudaFuncSetAttribute(moe_fused_persistent<0,false,true,1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  NATIVE_CUDA_CHECK(cudaFuncSetAttribute(moe_fused_persistent<0,false,true,2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  NATIVE_CUDA_CHECK(cudaFuncSetAttribute(moe_fused_persistent<1,false,true,1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  NATIVE_CUDA_CHECK(cudaFuncSetAttribute(moe_fused_persistent<1,false,true,2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  NATIVE_CUDA_CHECK(cudaFuncSetAttribute(moe_fused_persistent<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  NATIVE_CUDA_CHECK(cudaFuncSetAttribute(moe_fused_persistent<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
}
