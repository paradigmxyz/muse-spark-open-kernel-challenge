// Shared device helpers of the okc MoE kernels (Muse Spark NVFP4 routed experts, sm_90a).
//
// The canonical expert weight layout (one bank per GPU; srt/okc/moe.py:pack_bank) is the prefill layer's
// pack_wgmoe record: uint8 [E, N / 128, 64, 4608], per (expert, 128-row block, 64-wide K chunk) 4096 B of E2M1
// codes then 512 B of block scales. Codes: 16-row tile j at j * 512, lane l = 4 g + t at 16 B, k16 step s in
// word s holding rows g / g + 8 at k = 16 s + {2t, 2t + 1, 2t + 8, 2t + 9} (the mma.sync / wgmma A fragment),
// bit-placed for the 9-integer-op dequant below. Scales: [tile j][g][step s][row half h], one stock-Marlin-rebiased
// scale byte each, preserving its exponent/subnormal behavior. Gate/up banks interleave 8 gate and 8 up rows.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>

#define OKC_DEV __device__ __forceinline__

namespace okc_moe {

constexpr int KDIM = 4096;   // K of both GEMMs (hidden for gate/up, intermediate for down)
constexpr int NCHUNK = 64;   // 64-wide K chunks
constexpr int REC = 4608;    // bytes per (expert, 128-row block, chunk) record
constexpr int LOCAL = 32;    // local experts per GPU (EP8)
constexpr int TOPK = 8;

OKC_DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// Programmatic dependent launch. Every load of data a predecessor writes must stay after pdl_wait():
// use the asm volatile loads below (a const __restrict__ load may be hoisted above the wait).
OKC_DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
OKC_DEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

OKC_DEV int ld_tab(const int* p) {
  int r;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
  return r;
}
OKC_DEV uint4 ldg_keep(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// Strong (relaxed, gpu scope) weight load: ptxas keeps these near their program position.
OKC_DEV uint4 ldg_relaxed(const void* p) {
  uint4 r;
  asm volatile("ld.relaxed.gpu.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
OKC_DEV uint2 ldg_relaxed2(const void* p) {
  uint2 r;
  asm volatile("ld.relaxed.gpu.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
OKC_DEV uint32_t ldg32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
OKC_DEV float4 ld_f4(const void* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}

// Stock Marlin's dequant_fp8_scales bit mapping, applied to scale bytes of
// steps s, s + 1 and rows g / g + 8. Do not replace this with a floating-point
// power-of-two adjustment: small FP16-rebiased scales cross an exponent boundary.
// Normal-scale weights therefore enter MMA in Marlin's actual 2^-119 domain.
OKC_DEV void scales4(uint32_t sw, uint32_t& sa, uint32_t& sb) {
  sa = ((sw & 0x007F007Fu) << 4) | ((sw & 0x00800080u) << 7);
  const uint32_t hi = sw >> 8;
  sb = ((hi & 0x007F007Fu) << 4) | ((hi & 0x00800080u) << 7);
}

// Preserve both observable stock epilogue rounds. The float scale is merely a
// widened BF16 value; __hmul also preserves BF16 subnormal behavior under fast math.
OKC_DEV __nv_bfloat16 marlin_output(float acc, float scale) {
  return __hmul(__float2bfloat16_rn(acc), __float2bfloat16_rn(scale));
}
// a * (half H of s, both halves).
template <int H> OKC_DEV uint32_t hmul2_h(uint32_t a, uint32_t s) {
  uint32_t d;
  if constexpr (H == 0)
    asm("{\n.reg .b16 l, h;\n.reg .b32 p;\nmov.b32 {l, h}, %2;\nmov.b32 p, {l, l};\nmul.rn.bf16x2 %0, %1, p;\n}"
        : "=r"(d) : "r"(a), "r"(s));
  else
    asm("{\n.reg .b16 l, h;\n.reg .b32 p;\nmov.b32 {l, h}, %2;\nmov.b32 p, {h, h};\nmul.rn.bf16x2 %0, %1, p;\n}"
        : "=r"(d) : "r"(a), "r"(s));
  return d;
}
// One k16 step's four A-fragment registers (rows g / g + 8, k 2t..2t+1 / 2t+8..2t+9) from its code word,
// scaled by half H of sa (rows g) and sb (rows g + 8). 5 LOP3, 2 funnel rotates and 2 shifts per word.
template <int H> OKC_DEV void dequant(uint32_t w, uint32_t sa, uint32_t sb, uint32_t* a) {
  const uint32_t M = 0x81C081C0u;
  a[0] = hmul2_h<H>(w & M, sa);
  a[1] = hmul2_h<H>((w << 6) & M, sb);
  a[2] = hmul2_h<H>(__funnelshift_r(w, w, 4) & M, sa);
  a[3] = hmul2_h<H>(((w << 2) & 0x80C080C0u) | (__funnelshift_r(w, w, 6) & 0x01000100u), sb);
}

OKC_DEV void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ---- wgmma / TMA / mbarrier ----
OKC_DEV void mbar_init(uint32_t a, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory");
}
OKC_DEV void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
OKC_DEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
OKC_DEV void mbar_wait(uint32_t a, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile(
        "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  } while (!ok);
}
OKC_DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
struct alignas(64) Tmap { uint64_t w[16]; };
OKC_DEV void tma_2d(uint32_t dst, const Tmap* map, uint32_t bar, int x, int y) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
      ::"r"(dst), "l"(map), "r"(bar), "r"(x), "r"(y) : "memory");
}
OKC_DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
OKC_DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> OKC_DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K) : "memory"); }
OKC_DEV void keep_f(float& x) { asm volatile("" : "+f"(x)::"memory"); }
OKC_DEV void keep_u(uint32_t& x) { asm volatile("" : "+r"(x)::"memory"); }
// K-major, 128B-swizzled B tile: rows of 128 B, 8-row atoms 1024 B apart.
OKC_DEV uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}

// wgmma m64nNk16 f32 (+)= bf16(A regs) * bf16(B smem, K-major); scale_d = 0: D = A * B.
// The asm lists the N / 2 accumulator registers %0 .. %(N / 2 - 1), then the four A registers, the descriptor and
// scale_d; the register names and operands below are generated in groups of 16 accumulators.
#define OKC_D4(i) "+f"(d[(i)]), "+f"(d[(i) + 1]), "+f"(d[(i) + 2]), "+f"(d[(i) + 3])
#define OKC_D16(i) OKC_D4(i), OKC_D4((i) + 4), OKC_D4((i) + 8), OKC_D4((i) + 12)
#define OKC_IN "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d)
#define OKC_R0 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
#define OKC_R1 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define OKC_R2 "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define OKC_R3 "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define OKC_R4 "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define OKC_R5 "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define OKC_R6 "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111"
#define OKC_R7 "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
template <int N> OKC_DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t desc, int scale_d);
template <> OKC_DEV void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : OKC_D4(0)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, "
      "{%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : OKC_D4(0), OKC_D4(4)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {" OKC_R0 "}, "
      "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : OKC_D16(0)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<40>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {" OKC_R0 ", %16, %17, %18, %19}, "
      "{%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
      : OKC_D16(0), OKC_D4(16)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<48>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {" OKC_R0 ", %16, %17, %18, %19, %20, %21, %22, %23}, "
      "{%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : OKC_D16(0), OKC_D4(16), OKC_D4(20)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<56>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {" OKC_R0
      ", %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, "
      "{%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
      : OKC_D16(0), OKC_D4(16), OKC_D4(20), OKC_D4(24)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" OKC_R0 ", " OKC_R1 "}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : OKC_D16(0), OKC_D16(16)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<96>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {" OKC_R0 ", " OKC_R1 ", " OKC_R2 "}, "
      "{%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : OKC_D16(0), OKC_D16(16), OKC_D16(32)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {" OKC_R0 ", " OKC_R1 ", " OKC_R2 ", " OKC_R3 "}, "
      "{%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : OKC_D16(0), OKC_D16(16), OKC_D16(32), OKC_D16(48)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<160>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {" OKC_R0 ", " OKC_R1 ", " OKC_R2 ", " OKC_R3 ", " OKC_R4
      "}, "
      "{%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
      : OKC_D16(0), OKC_D16(16), OKC_D16(32), OKC_D16(48), OKC_D16(64)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<192>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {" OKC_R0 ", " OKC_R1 ", " OKC_R2 ", " OKC_R3 ", " OKC_R4
      ", " OKC_R5 "}, "
      "{%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : OKC_D16(0), OKC_D16(16), OKC_D16(32), OKC_D16(48), OKC_D16(64), OKC_D16(80)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<224>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {" OKC_R0 ", " OKC_R1 ", " OKC_R2 ", " OKC_R3 ", " OKC_R4
      ", " OKC_R5 ", " OKC_R6 "}, "
      "{%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
      : OKC_D16(0), OKC_D16(16), OKC_D16(32), OKC_D16(48), OKC_D16(64), OKC_D16(80), OKC_D16(96)
      : OKC_IN);
}
template <> OKC_DEV void wgmma_rs<256>(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {" OKC_R0 ", " OKC_R1 ", " OKC_R2 ", " OKC_R3 ", " OKC_R4
      ", " OKC_R5 ", " OKC_R6 ", " OKC_R7 "}, "
      "{%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : OKC_D16(0), OKC_D16(16), OKC_D16(32), OKC_D16(48), OKC_D16(64), OKC_D16(80), OKC_D16(96), OKC_D16(112)
      : OKC_IN);
}
#undef OKC_D4
#undef OKC_D16
#undef OKC_IN
#undef OKC_R0
#undef OKC_R1
#undef OKC_R2
#undef OKC_R3
#undef OKC_R4
#undef OKC_R5
#undef OKC_R6
#undef OKC_R7

}  // namespace okc_moe
