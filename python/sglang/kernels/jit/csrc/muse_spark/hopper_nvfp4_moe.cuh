// SPDX-License-Identifier: Apache-2.0
/**
 * \brief Hopper (SM90a) WGMMA grouped NVFP4 x BF16 expert MoE kernel for Muse Spark.
 *
 * Adapted for SGLang JIT from Apache-2.0 Hopper grouped NVFP4 WGMMA routines
 * (Portions Copyright vjeux, alygg77, ZhimaoL, keell0renz, and team janiverse).
 *
 * Supports:
 * - GPU weight repack from ModelOpt NVFP4 [E, rows, 2048] + E4M3 [E, rows, 256]
 * - Per-expert [E, 2] gate/up global scales (gate_up_proj_weight_scale_2)
 * - Adaptive 8/16/32/64/128/160/192/256 token tiles across decode, DFlash verify, and prefill
 * - Optional fused pre-expert RMSNorm in gather and post-expert RMSNorm + weighted combine
 * - Zero host synchronization on the forward path (CUDA-graph safe)
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>

namespace sglang {
namespace hopper_nvfp4_moe {

#define SGL_MOE_DEVI __device__ __forceinline__

inline constexpr int kKS = 64;       // 64 k-stages of 64 elements (K = 4096)
inline constexpr int kWBlk = 4608;   // 4096 code bytes + 512 scale bytes per (ntile, kstage)
inline constexpr int kSlot = 43008;  // bytes per SMEM ring slot (1024B aligned)
inline constexpr int kNSlot = 4;
inline constexpr int kRelLanes = 32;
inline constexpr int kFusedThreads = 384;
inline constexpr int kCB = 128;
inline constexpr int kPB = 0;
inline constexpr int kPadFillParts = 8;

SGL_MOE_DEVI void pdl_enter() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

SGL_MOE_DEVI uint32_t smem_u32(const volatile void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(const_cast<const void*>(p)));
}

SGL_MOE_DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SGL_MOE_DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}

SGL_MOE_DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

SGL_MOE_DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}

SGL_MOE_DEVI void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}

SGL_MOE_DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}

SGL_MOE_DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile(
      "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
      ::"l"(dst), "r"(src), "r"(bytes)
      : "memory");
}

SGL_MOE_DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
SGL_MOE_DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }

template <int N>
SGL_MOE_DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

SGL_MOE_DEVI void named_bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

SGL_MOE_DEVI float4 load_bf16x4(const __nv_bfloat16* g) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

SGL_MOE_DEVI float silu_fast(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * x * (1.f + t);
}

SGL_MOE_DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= static_cast<uint64_t>((saddr & 0x3FFFF) >> 4);
  d |= static_cast<uint64_t>(1) << 16;
  d |= static_cast<uint64_t>(1024 >> 4) << 32;
  d |= static_cast<uint64_t>(1) << 62;
  return d;
}

SGL_MOE_DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
SGL_MOE_DEVI __nv_bfloat162 u32_bf162(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }

SGL_MOE_DEVI uint32_t opaque_zero() {
  uint32_t z;
  asm volatile("mov.u32 %0, 0;" : "=r"(z));
  return z;
}

template <bool kFastScale>
SGL_MOE_DEVI uint32_t scale_pair(uint32_t s2) {
  if constexpr (kFastScale) {
    return __byte_perm(s2, 0u, 0x4140) * 16u + 0x77807780u;
  } else {
    uint32_t h2;
    asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));
    return ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
  }
}

template <bool kFastScale>
SGL_MOE_DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
  if constexpr (kFastScale) {
    return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
  } else {
    return scale_pair<false>((w >> (16 * hi)) & 0xFFFFu);
  }
}

SGL_MOE_DEVI void convert8(
    uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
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

template <int N>
SGL_MOE_DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);

template <>
SGL_MOE_DEVI void wgmma_rs<8>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_MOE_DEVI void wgmma_rs<16>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_MOE_DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_MOE_DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_MOE_DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
      "{%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
        "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_MOE_DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
      "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, "
      "{%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
        "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
        "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]),
        "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
        "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]),
        "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_MOE_DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
      "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, "
      "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, "
      "{%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
        "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
        "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]),
        "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
        "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]),
        "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
        "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
        "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
        "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]),
        "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <>
SGL_MOE_DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
      "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, "
      "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, "
      "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, "
      "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, "
      "{%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
        "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
        "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]),
        "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
        "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]),
        "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
        "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
        "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
        "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]),
        "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
        "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
        "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
        "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]),
        "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
        "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]),
        "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
        "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]),
        "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

// ---- GPU weight repack: [E, rows, 2048] uint8 + [E, rows, 256] e4m3 -> [E, NT, 64, 4608] uint8 ----
SGL_MOE_DEVI uint32_t pack_dequant_word(
    uint32_t b00, uint32_t b01, uint32_t b10, uint32_t b11) {
  const uint32_t c0 = b00 & 15u, c1 = b00 >> 4;
  const uint32_t c2 = b01 & 15u, c3 = b01 >> 4;
  const uint32_t c4 = b10 & 15u, c5 = b10 >> 4;
  const uint32_t c6 = b11 & 15u, c7 = b11 >> 4;
  return ((c0 & 7u) << 6) | ((c0 & 8u) << 12) |
         ((c1 & 7u) << 22) | ((c1 & 8u) << 28) |
         ((c2 & 7u) << 28) | ((c2 & 8u) << 2) |
         ((c3 & 7u) << 12) | ((c3 & 8u) << 18) |
         ((c4 & 7u) << 2) | ((c4 & 8u) << 8) |
         ((c5 & 7u) << 18) | ((c5 & 8u) << 24) |
         (c6 & 3u) | ((c6 & 4u) << 24) | ((c6 & 8u) << 6) |
         ((c7 & 3u) << 16) | ((c7 & 4u) << 8) | ((c7 & 8u) << 22);
}

template <bool kGated>
__global__ void __launch_bounds__(256) repack_nvfp4_kernel(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sf,
    uint8_t* __restrict__ out,
    int* __restrict__ subnormal_flag) {
  constexpr int kRows = kGated ? 8192 : 4096;
  constexpr int kNT = kRows / 128;
  const int nt = blockIdx.x;
  const int ks = blockIdx.y;
  const int e = blockIdx.z;
  const int tid = threadIdx.x;
  const int q = tid >> 5;
  const int g = (tid >> 2) & 7;
  const int t = tid & 3;

  const int row_h0 = kGated ? (64 * nt + 8 * q + g) : (128 * nt + 16 * q + g);
  const int row_h1 = kGated ? (4096 + 64 * nt + 8 * q + g) : (128 * nt + 16 * q + 8 + g);

  const uint8_t* w_h0 = w + (static_cast<size_t>(e) * kRows + row_h0) * 2048 + ks * 32;
  const uint8_t* w_h1 = w + (static_cast<size_t>(e) * kRows + row_h1) * 2048 + ks * 32;
  const uint8_t* s_h0 = sf + (static_cast<size_t>(e) * kRows + row_h0) * 256 + ks * 4;
  const uint8_t* s_h1 = sf + (static_cast<size_t>(e) * kRows + row_h1) * 256 + ks * 4;

  uint32_t words[4];
  uint8_t sb[8];
  bool subnormal = false;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint8_t s0 = s_h0[j] & 0x7Fu;
    uint8_t s1 = s_h1[j] & 0x7Fu;
    const uint32_t b00 = (s0 == 0u) ? 0u : w_h0[j * 8 + t];
    const uint32_t b01 = (s0 == 0u) ? 0u : w_h0[j * 8 + 4 + t];
    const uint32_t b10 = (s1 == 0u) ? 0u : w_h1[j * 8 + t];
    const uint32_t b11 = (s1 == 0u) ? 0u : w_h1[j * 8 + 4 + t];
    if (s0 == 0u) {
      s0 = 0x08u;
    } else if (s0 < 0x08u || s0 == 0x7Fu) {
      subnormal = true;
    }
    if (s1 == 0u) {
      s1 = 0x08u;
    } else if (s1 < 0x08u || s1 == 0x7Fu) {
      subnormal = true;
    }
    words[j] = pack_dequant_word(b00, b01, b10, b11);
    sb[2 * j + 0] = s0;
    sb[2 * j + 1] = s1;
  }

  uint8_t* dst_blk = out + ((static_cast<size_t>(e) * kNT + nt) * kKS + ks) * kWBlk;
  *reinterpret_cast<uint4*>(dst_blk + tid * 16) =
      make_uint4(words[0], words[1], words[2], words[3]);
  if (t == 0) {
    *reinterpret_cast<uint2*>(dst_blk + 4096 + (q * 8 + g) * 8) =
        *reinterpret_cast<const uint2*>(sb);
    if (subnormal) atomicOr(subnormal_flag, 1);
  }
}

// ---- Per-call counter clear + SGLang topk_ids -> (lid, pos, counts) ----
__global__ void __launch_bounds__(256) moe_zero_kernel(int* __restrict__ zbuf, int zlen) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  for (int i = blockIdx.x * 256 + threadIdx.x; i < zlen; i += gridDim.x * 256) {
    zbuf[i] = 0;
  }
}

__global__ void __launch_bounds__(256) moe_local_pos_kernel(
    const int* __restrict__ topk_ids,
    int local_expert_offset,
    int T,
    int* __restrict__ lid,
    int* __restrict__ pos,
    int* __restrict__ counts) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ int s_cnt[32], s_base[32];
  const int tid = threadIdx.x;
  if (tid < 32) s_cnt[tid] = 0;
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const int tok = blockIdx.x * 32 + (tid >> 3);
  const int k = tid & 7;
  int loc = -1, lpos = 0;
  if (tok < T) {
    const int gid = topk_ids[tok * 8 + k];
    const uint32_t d = static_cast<uint32_t>(gid) - static_cast<uint32_t>(local_expert_offset);
    if (d < 32u) {
      loc = static_cast<int>(d);
      lpos = atomicAdd(&s_cnt[loc], 1);
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int c = s_cnt[tid];
    s_base[tid] = c ? atomicAdd(counts + tid, c) : 0;
  }
  __syncthreads();
  if (tok < T) {
    lid[tok * 8 + k] = loc;
    pos[tok * 8 + k] = loc >= 0 ? (s_base[loc] + lpos) : 0;
  }
}

__global__ void __launch_bounds__(256) moe_zero_local_pos_1cta_kernel(
    const int* __restrict__ topk_ids,
    int local_expert_offset,
    int T,
    int* __restrict__ zbuf,
    int zlen,
    int* __restrict__ lid,
    int* __restrict__ pos) {
  __shared__ int s_cnt[32];
  const int tid = threadIdx.x;
  if (tid < 32) s_cnt[tid] = 0;
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");

  for (int i = 32 + tid; i < zlen; i += 256) {
    zbuf[i] = 0;
  }

  const int total = T * 8;
  for (int idx = tid; idx < total; idx += 256) {
    const int gid = topk_ids[idx];
    const uint32_t d =
        static_cast<uint32_t>(gid) - static_cast<uint32_t>(local_expert_offset);
    int loc = -1, lpos = 0;
    if (d < 32u) {
      loc = static_cast<int>(d);
      lpos = atomicAdd(&s_cnt[loc], 1);
    }
    lid[idx] = loc;
    pos[idx] = lpos;
  }
  __syncthreads();
  if (tid < 32) {
    zbuf[tid] = s_cnt[tid];
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ---- Tile planning + fused pre-expert RMSNorm + gather ----
SGL_MOE_DEVI int rem_tile(int r, int fine, int small_tiles) {
  if (r == 0) return 0;
  if (small_tiles) {
    if (r <= 8) return 8;
    if (r <= 16) return 16;
  }
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (!fine) return r <= 128 ? 128 : 256;
  if (r <= 128) return 128;
  if (r <= 160) return 160;
  if (r <= 192) return 192;
  return 256;
}

SGL_MOE_DEVI void rem_tiles(int r, int fine, int small_tiles, int& na, int& nb) {
  if (!fine && r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128, 0, small_tiles);
  } else {
    na = rem_tile(r, fine, small_tiles);
    nb = 0;
  }
}

SGL_MOE_DEVI void plan_warp(
    const int* __restrict__ counts,
    int* __restrict__ offsets,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    int* __restrict__ rows_per_expert,
    int order,
    int e) {
  const int fine = (order >> 8) & 1;
  const int small_tiles = (order >> 9) & 1;
  order &= 255;

  const int c = counts[e];
  const int full = c >> 8, r = c & 255;
  int nr, nb;
  rem_tiles(r, fine, small_tiles, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);

  int cnt[10];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
  }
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
  const int S = tot[7] + tot[8];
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
  for (int k = 1; k < 6; ++k) {
    if (nr == 256 - 32 * k) {
      tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
    }
  }
  if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, 32, r);
  if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}

__global__ void __launch_bounds__(256, 1) moe_gather_plan_kernel(
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ gw,
    float pre_eps,
    const int* __restrict__ lid,
    const int* __restrict__ pos,
    const int* __restrict__ counts,
    uint8_t* __restrict__ xt,
    int* __restrict__ rrow,
    int T,
    int* __restrict__ offsets_out,
    int4* __restrict__ tiles,
    int* __restrict__ ntiles,
    int* __restrict__ rows_out,
    int order) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int kPadBlocks = 32 * kPadFillParts;
  const int bidx = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int fine = (order >> 8) & 1;
  const int small_tiles = (order >> 9) & 1;

  __shared__ float red[8];
  __shared__ int off_s[32];

  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (tid < 32) {
    const int c = counts[tid];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, small_tiles, nr, nb);
    const int rows = full * 256 + nr + nb;
    int v = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (tid >= o) v += a2;
    }
    off_s[tid] = v - rows;
  } else if (bidx == 0 && tid < 64) {
    plan_warp(counts, offsets_out, tiles, ntiles, rows_out, order, lane);
  }

  if (bidx < kPadBlocks) {
    __syncthreads();
    const int e = bidx / kPadFillParts, part = bidx % kPadFillParts;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, small_tiles, nr, nb);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = off_s[e] + 256 * full + (q ? nr : 0);
      const int used = q ? (r - nr) : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += kPadFillParts) {
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(
              xt + static_cast<size_t>(r0) * 8192 + static_cast<size_t>(stg) * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }

  const int tok = bidx - kPadBlocks;
  const int l_lane = lane < 8 ? lid[tok * 8 + lane] : -1;
  const uint32_t lm = __ballot_sync(0xffffffffu, l_lane >= 0);
  if (lm == 0) {
    if (tid < 8) rrow[tok * 8 + tid] = -1;
    return;
  }

  const uint4* src = reinterpret_cast<const uint4*>(p + static_cast<size_t>(tok) * 4096 + tid * 16);
  const uint4 v0 = src[0], v1 = src[1];

  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  __syncwarp();
  if (tid < 8) {
    const int k = tid;
    const int l = l_lane;
    if (l < 0) {
      rrow[tok * 8 + k] = -1;
      mn[k] = 0;
    } else {
      const int ps = pos[tok * 8 + k];
      const int c = counts[l];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, fine, small_tiles, nr, nb);
      const int tl = ps >> 8;
      int row0 = off_s[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      rrow[tok * 8 + k] = row0 + lr;
      mrow[k] = static_cast<long long>(row0) * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
  }

  uint32_t outw[8];
  if (gw != nullptr) {
    float f[16];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 a = __bfloat1622float2(h0[i]), b = __bfloat1622float2(h1[i]);
      f[2 * i] = a.x;
      f[2 * i + 1] = a.y;
      f[8 + 2 * i] = b.x;
      f[8 + 2 * i + 1] = b.y;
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
    const float rr = rsqrtf(tot / 4096.f + pre_eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 gg = load_bf16x4(gw + tid * 16 + 4 * i);
      const __nv_bfloat162 a = __floats2bfloat162_rn(f[4 * i] * rr * gg.x, f[4 * i + 1] * rr * gg.y);
      const __nv_bfloat162 b = __floats2bfloat162_rn(f[4 * i + 2] * rr * gg.z, f[4 * i + 3] * rr * gg.w);
      outw[2 * i] = bf162_u32(a);
      outw[2 * i + 1] = bf162_u32(b);
    }
  } else {
    __syncthreads();
    outw[0] = v0.x;
    outw[1] = v0.y;
    outw[2] = v0.z;
    outw[3] = v0.w;
    outw[4] = v1.x;
    outw[5] = v1.y;
    outw[6] = v1.z;
    outw[7] = v1.w;
  }

  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
  for (uint32_t m = lm; m; m &= m - 1) {
    const int k = __ffs(m) - 1;
    const int n = mn[k];
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + static_cast<size_t>(stg) * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) =
        make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) =
        make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

// ---- Fused persistent GEMM1 (gated SwiGLU) + GEMM2 (down_proj) ----
struct GemmArgs {
  const uint8_t* wrep;
  const uint8_t* xt;
  const int4* tiles;
  const int* ntiles;
  const float* gscale;
  uint8_t* out;
  int NT;
  int* counter;
  uint32_t mul16;
  uint32_t mul64;
};

struct FusedArgs {
  GemmArgs g1;
  GemmArgs g2;
  int* done;
};

SGL_MOE_DEVI int kps_for(int n) {
  return n >= 160 ? 1 : (n <= 32 ? 4 : 2);
}

SGL_MOE_DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = reinterpret_cast<long long>(dst);
  e[1] = reinterpret_cast<long long>(done);
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  *cnt = n + 1;
  asm volatile(
      "st.release.cta.shared.b32 [%0], %1;"
      ::"r"(smem_u32(pubq - 2)), "r"(n + 1)
      : "memory");
}

SGL_MOE_DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32(reinterpret_cast<volatile int*>(pubq) - 2);
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

template <int N, bool kFastScale>
SGL_MOE_DEVI void consumer_item(
    const GemmArgs& p,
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
    volatile long long* pubq,
    int nreal) {
  const uint32_t m16 = (N <= 64) ? p.mul16 : 16u;
  const uint32_t m64 = (N <= 64) ? p.mul64 : 64u;
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? 4 : 2);
  constexpr int XB = N * 128;
  const int ctid = threadIdx.x - kCB;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;

  constexpr bool GROUP4 = N <= 128;
  constexpr int NACC = GROUP4 ? (N <= 32 ? 4 : 2) : 1;
  float acc[128], acc2[128], acc3[128], acc4[128];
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
  const int woff = ((wg * 4 + w) * 32 + lane) * 16;
  const int soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;

  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * kSlot + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * kSlot + KPS * XB + soff);

  for (int it = 0; it < kKS / KPS; ++it) {
    uint8_t* st = ring + slot * kSlot;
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
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * kWBlk);
        nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * kWBlk);
      }
      const uint64_t desc = dbase + static_cast<uint64_t>((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;
          convert8(q, scale_pair_sel<kFastScale>(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          wgmma_rs<N>(
              NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                       : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
              afrag[(kk & 1) * 4 + j],
              desc + 2 * j,
              1);
        }
        wg_commit();
        wg_wait<1>();
        if (kk == 0 && prev >= 0) mbar_arrive(bars + 8 * kNSlot + 8 * prev);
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
          if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(bars + 8 * kNSlot + 8 * prev);
        }
      }
    }
    prev = slot;
    if (++slot == kNSlot) {
      slot = 0;
      ph ^= 1;
    }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * kNSlot + 8 * prev);

  if constexpr (NACC > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
  }

  if (ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);

  if (gated) {
    const float cs_gate = p.gscale[2 * e] * 128.f;
    const float cs_up = p.gscale[2 * e + 1] * 128.f;
    const int q = wg * 4 + w;
    if constexpr (N >= 32) {
#pragma unroll
      for (int j4 = 0; j4 < N / 32; ++j4) {
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int jj = 4 * j4 + u;
          const float h0 = silu_fast(acc[4 * jj] * cs_gate) * (acc[4 * jj + 2] * cs_up);
          const float h1 = silu_fast(acc[4 * jj + 1] * cs_gate) * (acc[4 * jj + 3] * cs_up);
          r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
        }
        const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
        const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
        asm volatile(
            "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
            ::"r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3])
            : "memory");
      }
    } else {
#pragma unroll
      for (int jj = 0; jj < N / 8; ++jj) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const float h = silu_fast(acc[4 * jj + b] * cs_gate) * (acc[4 * jj + 2 + b] * cs_up);
          const int tok = 8 * jj + 2 * t + b;
          *reinterpret_cast<__nv_bfloat16*>(stg + tok * 128 + ((q ^ (tok & 7)) << 4) + g * 2) =
              __float2bfloat16_rn(h);
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar_sync(1, 256);
    if (ctid == 0) {
      enqueue_out(
          pubq,
          p.out + static_cast<size_t>(row0) * 8192 + static_cast<size_t>(ntile) * N * 128,
          done,
          0,
          N * 128);
    }
  } else {
    const float cs = p.gscale[e] * 128.f;
    const int c0 = (wg * 4 + w) * 16 + g;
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
          asm volatile(
              "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
              ::"r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3])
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
      const int ncopy = min(ntok, max(0, nreal - half * 128));
      if (half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, 256);
        if (ctid == 0) {
          enqueue_out(
              pubq,
              p.out + (static_cast<size_t>(row0 + half * 128) * 4096 + ntile * 128) * 2,
              nullptr,
              1,
              ncopy);
        }
      } else {
        named_bar_sync(1, 256);
        for (int i = ctid; i < ncopy * 16; i += 256) {
          const int tl = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(
              p.out + (static_cast<size_t>(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
              *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
        }
      }
    };
    gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
    if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();
  }
}

template <int kFine, bool kFastScale>
__global__ void __launch_bounds__(kFusedThreads, 1) moe_fused_persistent(FusedArgs fa) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023u) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * kNSlot;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t* ring = base + 1024;
  uint8_t* stg = ring + kNSlot * kSlot;
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);

  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    for (int s = 0; s < kNSlot; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * kNSlot + 8 * s, 8 * kRelLanes);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;

  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == kPB) {
      int k = 0;
      uint32_t iph = 0;
      while (true) {
        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
        const int item = atomicAdd(fa.g1.counter, 1);
        iring[k] = item;
        mbar_arrive(ibar + 8 * k);
        if (item >= nitems) break;
        const bool second = item >= n1;
        const GemmArgs& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        const int tile = second ? (it2 >> 5) : (it2 >> 6);
        const int ntile = second ? (it2 & 31) : (it2 & 63);
        const int4 ti = p.tiles[tile];
        const int e = ti.x, row0 = ti.y, n = ti.z;
        const int kps = kps_for(n);
        const uint32_t xb = n * 128;
        const uint8_t* wsrc =
            p.wrep + ((static_cast<size_t>((e << (second ? 5 : 6)) + ntile) * kKS) * kWBlk);
        const uint8_t* xsrc = p.xt + static_cast<size_t>(row0) * 8192;
        prefetch_l2(wsrc, kps * kWBlk);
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
        for (int it = 0; it < kKS / kps; ++it) {
          if (it + 1 < kKS / kps) prefetch_l2(wsrc + static_cast<size_t>(it + 1) * kps * kWBlk, kps * kWBlk);
          mbar_wait(bars + 8 * kNSlot + 8 * slot, ph ^ 1);
          const uint32_t full = bars + 8 * slot;
          mbar_expect_tx(full, kps * xb + kps * kWBlk);
          const uint32_t dst = smem_u32(ring + slot * kSlot);
          bulk_g2s(dst, xsrc + static_cast<size_t>(it) * kps * xb, kps * xb, full);
          bulk_g2s(dst + kps * xb, wsrc + static_cast<size_t>(it) * kps * kWBlk, kps * kWBlk, full);
          if (++slot == kNSlot) {
            slot = 0;
            ph ^= 1;
          }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= kPB + 32 && threadIdx.x < kPB + 64) {
      const int lane = threadIdx.x - (kPB + 32);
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
          const int kind = reinterpret_cast<volatile int*>(e)[4];
          const int amount = reinterpret_cast<volatile int*>(e)[5];
          if (kind == 0) {
            if (lane == 0) {
              bulk_s2g(dst, stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {
            const int c = lane & 15;
            uint8_t* dp = dst + c * 16;
            const uint8_t* sp = stg + c * 16;
#pragma unroll 4
            for (int tl = lane >> 4; tl < amount; tl += 2) {
              *reinterpret_cast<uint4*>(dp + static_cast<size_t>(tl) * 8192) =
                  *reinterpret_cast<const uint4*>(sp + tl * 272);
            }
          }
          __syncwarp();
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          if (lane == 0 && d != nullptr) {
            if (kind == 0) {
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
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      mbar_arrive(ibar + 16 + 8 * k);
      if (item >= nitems) {
        if (threadIdx.x == kCB) {
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile(
              "st.release.cta.shared.b32 [%0], %1;"
              ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1))
              : "memory");
        }
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      const bool first = item < n1;
      const GemmArgs& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      int* dn = first ? (fa.done + tile) : nullptr;
      switch (ti.z) {
        case 8:
          if constexpr (kFine == 0) {
            consumer_item<8, kFastScale>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq, ti.w);
          }
          break;
        case 16:
          if constexpr (kFine == 0) {
            consumer_item<16, kFastScale>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq, ti.w);
          }
          break;
        case 32:
          consumer_item<32, kFastScale>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq, ti.w);
          break;
        case 64:
          consumer_item<64, kFastScale>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq, ti.w);
          break;
        case 128:
          consumer_item<128, kFastScale>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq, ti.w);
          break;
        case 160:
          if constexpr (kFine != 0) {
            consumer_item<160, kFastScale>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq, ti.w);
          }
          break;
        case 192:
          if constexpr (kFine != 0) {
            consumer_item<192, kFastScale>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq, ti.w);
          }
          break;
        default:
          consumer_item<256, kFastScale>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pubq, ti.w);
          break;
      }
    }
  }
}

// ---- Combine: per-route post_expert_norm + top-k weighted sum ----
template <bool kWeightFirst>
__global__ void __launch_bounds__(256) moe_combine_kernel(
    const __nv_bfloat16* __restrict__ y,
    const int* __restrict__ rrow,
    const int* __restrict__ lid,
    const float* __restrict__ topw,
    const __nv_bfloat16* __restrict__ pw,
    float post_eps,
    __nv_bfloat16* __restrict__ out) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[2][8];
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
  if (nl > 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 q = load_bf16x4(pw + tid * 16 + 4 * i);
      g[4 * i + 0] = q.x;
      g[4 * i + 1] = q.y;
      g[4 * i + 2] = q.z;
      g[4 * i + 3] = q.w;
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (nl == 0) {
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * 4096 + tid * 16);
    dst[0] = make_uint4(0u, 0u, 0u, 0u);
    dst[1] = make_uint4(0u, 0u, 0u, 0u);
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    return;
  }

  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;

  for (int k0 = 0; k0 < nl; k0 += 2) {
    float x[2][16];
    float ss[2] = {0.f, 0.f};
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (k0 + u < nl) {
        const uint4* src =
            reinterpret_cast<const uint4*>(y + static_cast<size_t>(rows[k0 + u]) * 4096 + tid * 16);
        const uint4 v0 = src[0], v1 = src[1];
        const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(h0[i]), q = __bfloat1622float2(h1[i]);
          if constexpr (kWeightFirst) {
            x[u][2 * i + 0] = f.x * g[2 * i + 0];
            x[u][2 * i + 1] = f.y * g[2 * i + 1];
            x[u][8 + 2 * i + 0] = q.x * g[8 + 2 * i + 0];
            x[u][8 + 2 * i + 1] = q.y * g[8 + 2 * i + 1];
          } else {
            x[u][2 * i + 0] = f.x;
            x[u][2 * i + 1] = f.y;
            x[u][8 + 2 * i + 0] = q.x;
            x[u][8 + 2 * i + 1] = q.y;
          }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) ss[u] += x[u][i] * x[u][i];
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) x[u][i] = 0.f;
      }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss[u] += __shfl_xor_sync(0xffffffffu, ss[u], o);
    }
    if (k0) __syncthreads();
    if (lane == 0) {
      red[0][warp] = ss[0];
      red[1][warp] = ss[1];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (k0 + u < nl) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[u][w];
        const float sc = rsqrtf(tot / 4096.f + post_eps) * wts[k0 + u];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          if constexpr (kWeightFirst) {
            acc[i] += x[u][i] * sc;
          } else {
            acc[i] += (x[u][i] * g[i]) * sc;
          }
        }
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
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * 4096 + tid * 16);
  dst[0] = o0;
  dst[1] = o1;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

SGL_MOE_DEVI void st_multicast_relaxed_16B(void* mc_addr, const uint4& val) {
  asm volatile(
      "multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};"
      :
      : "l"(mc_addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
      : "memory");
}

SGL_MOE_DEVI void st_peer_relaxed_16B(void* addr, const uint4& val) {
  asm volatile(
      "st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};"
      :
      : "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(addr)
      : "memory");
}

SGL_MOE_DEVI uint4 ld_peer_relaxed_16B(const void* addr) {
  uint4 val;
  asm volatile(
      "ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
      : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
      : "l"(addr)
      : "memory");
  return val;
}

SGL_MOE_DEVI void st_zero_16B(void* addr) {
  const uint32_t z = 0u;
  asm volatile(
      "st.global.v4.b32 [%0], {%1, %1, %1, %1};"
      :
      : "l"(addr), "r"(z)
      : "memory");
}

template <uint32_t kWorld>
struct CombineArParams {
  std::array<uint8_t*, kWorld> ws_peers;
  uint8_t* ws_local;
  uint8_t* ws_mc;
  device::distributed::Counter* counter;
  uint32_t num_counters;
  uint32_t slot_bytes;
  uint32_t half_bytes;
  uint32_t rank;
};

template <bool kWeightFirst, uint32_t kWorld, bool kMulticast>
__global__ void __launch_bounds__(512) moe_combine_ar_kernel(
    const __nv_bfloat16* __restrict__ y,
    const int* __restrict__ rrow,
    const int* __restrict__ lid,
    const float* __restrict__ topw,
    const __nv_bfloat16* __restrict__ pw,
    float post_eps,
    __nv_bfloat16* __restrict__ out,
    int T,
    CombineArParams<kWorld> ar) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int bx = blockIdx.x;
  const int stride = gridDim.x;
  __shared__ float red[2][16];

  float g[8];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float4 q = load_bf16x4(pw + tid * 8 + 4 * i);
    g[4 * i + 0] = q.x;
    g[4 * i + 1] = q.y;
    g[4 * i + 2] = q.z;
    g[4 * i + 3] = q.w;
  }

  int first_rows[8];
  float first_wts[8];
  int first_nl = 0;
  if (bx < T) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int l = lid[bx * 8 + k];
      if (l >= 0) {
        first_rows[first_nl] = rrow[bx * 8 + k];
        first_wts[first_nl] = topw[bx * 8 + k];
        ++first_nl;
      }
    }
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint32_t raw_epoch = ar.counter[bx].get();
  const uint32_t phase = raw_epoch & 1u;
  const size_t half_off = static_cast<size_t>(phase) * ar.half_bytes;
  const size_t my_slot_off = half_off + static_cast<size_t>(ar.rank) * ar.slot_bytes;

  // Phase 1: Combine + unit-stride 16B Lamport push to peers (512 threads * 16B = 8192B/tok)
  for (int tok = bx; tok < T; tok += stride) {
    int rows[8];
    float wts[8];
    int nl = 0;
    if (tok == bx) {
      nl = first_nl;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        rows[k] = first_rows[k];
        wts[k] = first_wts[k];
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int l = lid[tok * 8 + k];
        if (l >= 0) {
          rows[nl] = rrow[tok * 8 + k];
          wts[nl] = topw[tok * 8 + k];
          ++nl;
        }
      }
    }

    uint4 o0;
    if (nl == 0) {
      o0 = make_uint4(0x00008000u, 0x00008000u, 0x00008000u, 0x00008000u);
    } else {
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;

      for (int k0 = 0; k0 < nl; k0 += 2) {
        float x[2][8];
        float ss[2] = {0.f, 0.f};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          if (k0 + u < nl) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(
                y + static_cast<size_t>(rows[k0 + u]) * 4096 + tid * 8);
            const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 f = __bfloat1622float2(h0[i]);
              if constexpr (kWeightFirst) {
                x[u][2 * i + 0] = f.x * g[2 * i + 0];
                x[u][2 * i + 1] = f.y * g[2 * i + 1];
              } else {
                x[u][2 * i + 0] = f.x;
                x[u][2 * i + 1] = f.y;
              }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) ss[u] += x[u][i] * x[u][i];
          } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) x[u][i] = 0.f;
          }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ss[u] += __shfl_xor_sync(0xffffffffu, ss[u], o);
        }
        if (k0 > 0 || tok > bx) __syncthreads();
        if (lane == 0) {
          red[0][warp] = ss[0];
          red[1][warp] = ss[1];
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          if (k0 + u < nl) {
            float tot = 0.f;
#pragma unroll
            for (int w = 0; w < 16; ++w) tot += red[u][w];
            const float sc = rsqrtf(tot / 4096.f + post_eps) * wts[k0 + u];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if constexpr (kWeightFirst) {
                acc[i] += x[u][i] * sc;
              } else {
                acc[i] += (x[u][i] * g[i]) * sc;
              }
            }
          }
        }
      }

      __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        b0[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      }
      if (o0.x == 0u) o0.x = 0x00008000u;
      if (o0.y == 0u) o0.y = 0x00008000u;
      if (o0.z == 0u) o0.z = 0x00008000u;
      if (o0.w == 0u) o0.w = 0x00008000u;
    }

    const size_t tok_byte_off = static_cast<size_t>(tok) * 8192 + tid * 16;
    if constexpr (kMulticast) {
      st_multicast_relaxed_16B(ar.ws_mc + my_slot_off + tok_byte_off, o0);
    } else {
#pragma unroll
      for (uint32_t dst = 0; dst < kWorld; ++dst) {
        st_peer_relaxed_16B(ar.ws_peers[dst] + my_slot_off + tok_byte_off, o0);
      }
    }
  }

  // Phase 2: Single-pass coalesced 16B Lamport poll + FP32 rank-ordered reduce + slot clear
  for (int tok = bx; tok < T; tok += stride) {
    const size_t byte_in_slot = static_cast<size_t>(tok) * 8192 + tid * 16;
    uint8_t* poll_base = ar.ws_local + half_off + byte_in_slot;

    uint4 rvec[kWorld];
    while (true) {
#pragma unroll
      for (uint32_t src = 0; src < kWorld; ++src) {
        rvec[src] = ld_peer_relaxed_16B(poll_base + static_cast<size_t>(src) * ar.slot_bytes);
      }
      bool ready = true;
#pragma unroll
      for (uint32_t src = 0; src < kWorld; ++src) {
        ready &= (rvec[src].x != 0u) & (rvec[src].y != 0u) &
                 (rvec[src].z != 0u) & (rvec[src].w != 0u);
      }
      if (ready) break;
    }

    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (uint32_t src = 0; src < kWorld; ++src) {
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&rvec[src]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fv = __bfloat1622float2(hb[i]);
        sum[2 * i + 0] += fv.x;
        sum[2 * i + 1] += fv.y;
      }
    }

    uint4 out_u4;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ob[i] = __floats2bfloat162_rn(sum[2 * i + 0], sum[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * 4096 + tid * 8) = out_u4;

#pragma unroll
    for (uint32_t src = 0; src < kWorld; ++src) {
      st_zero_16B(poll_base + static_cast<size_t>(src) * ar.slot_bytes);
    }
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __syncthreads();
  const uint32_t next_epoch = raw_epoch ^ 1u;
  if (tid == 0) {
    ar.counter[bx].set(next_epoch);
  }
  const uint32_t gtid = static_cast<uint32_t>(bx) * 512u + static_cast<uint32_t>(tid);
  const uint32_t gstride = static_cast<uint32_t>(stride) * 512u;
  for (uint32_t c = static_cast<uint32_t>(stride) + gtid; c < ar.num_counters; c += gstride) {
    ar.counter[c].set(next_epoch);
  }
}

template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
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
  host::RuntimeDeviceCheck(cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...));
}

inline void ensure_smem_configured(int dev_id, int smem) {
  static int configured_smem[16] = {};
  if (dev_id >= 0 && dev_id < 16 && configured_smem[dev_id] < smem) {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(
        moe_fused_persistent<1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(
        moe_fused_persistent<1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured_smem[dev_id] = smem;
  }
}

template <uint32_t kWorld, bool kWeightFirst>
inline void launch_combine_ar_world(
    const host::distributed::PushPlaneObj& push,
    bool ar_multicast,
    int T,
    cudaStream_t st,
    const __nv_bfloat16* y,
    const int* rrow,
    const int* lid,
    const float* topw,
    const __nv_bfloat16* pw,
    float post_eps,
    __nv_bfloat16* out) {
  CombineArParams<kWorld> ar{};
  for (uint32_t i = 0; i < kWorld; ++i) {
    ar.ws_peers[i] = push.workspaces[i];
  }
  ar.ws_local = push.workspaces[push.rank];
  ar.ws_mc = push.mc_workspace;
  ar.counter = push.counter;
  ar.num_counters = push.num_blocks;
  ar.slot_bytes = static_cast<uint32_t>(push.slot_bytes);
  ar.half_bytes = static_cast<uint32_t>(push.slot_bytes * kWorld);
  ar.rank = push.rank;

  const uint32_t nworkers = std::min(static_cast<uint32_t>(T), push.num_blocks);
  if (ar_multicast && push.mc_workspace != nullptr) {
    launch_pdl(
        moe_combine_ar_kernel<kWeightFirst, kWorld, true>,
        dim3(nworkers),
        dim3(512),
        0,
        st,
        y,
        rrow,
        lid,
        topw,
        pw,
        post_eps,
        out,
        T,
        ar);
  } else {
    launch_pdl(
        moe_combine_ar_kernel<kWeightFirst, kWorld, false>,
        dim3(nworkers),
        dim3(512),
        0,
        st,
        y,
        rrow,
        lid,
        topw,
        pw,
        post_eps,
        out,
        T,
        ar);
  }
}

}  // namespace hopper_nvfp4_moe

struct MuseSparkHopperNvFp4Moe {
  static int64_t init_device(int64_t dev_id) {
    using namespace host;
    using namespace hopper_nvfp4_moe;

    const int dev = static_cast<int>(dev_id);
    RuntimeDeviceCheck(cudaSetDevice(dev));
    int optin_smem = 0;
    int nctas = 0;
    RuntimeDeviceCheck(
        cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&nctas, cudaDevAttrMultiProcessorCount, dev));
    if (optin_smem < 212 * 1024 || nctas <= 0) {
      return 0;
    }
    const int smem = optin_smem < 227 * 1024 ? optin_smem : 227 * 1024;
    ensure_smem_configured(dev, smem);
    return (static_cast<int64_t>(nctas) << 32) | static_cast<int64_t>(smem);
  }

  static void repack(
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView sf,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView subnormal_flag,
      bool gated) {
    using namespace host;
    using namespace hopper_nvfp4_moe;

    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    const int rows = gated ? 8192 : 4096;
    const int nt = rows / 128;
    TensorMatcher({32, rows, 2048}).with_dtype<uint8_t>().with_device(device_).verify(w);
    TensorMatcher({32, rows, 256}).with_dtype<uint8_t>().with_device(device_).verify(sf);
    TensorMatcher({32, nt, kKS, kWBlk}).with_dtype<uint8_t>().with_device(device_).verify(out);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(subnormal_flag);

    cudaStream_t st = LaunchKernel::resolve_device(device_.unwrap());
    const dim3 grid(static_cast<unsigned>(nt), static_cast<unsigned>(kKS), 32u);
    if (gated) {
      repack_nvfp4_kernel<true><<<grid, 256, 0, st>>>(
          static_cast<const uint8_t*>(w.data_ptr()),
          static_cast<const uint8_t*>(sf.data_ptr()),
          static_cast<uint8_t*>(out.data_ptr()),
          static_cast<int*>(subnormal_flag.data_ptr()));
    } else {
      repack_nvfp4_kernel<false><<<grid, 256, 0, st>>>(
          static_cast<const uint8_t*>(w.data_ptr()),
          static_cast<const uint8_t*>(sf.data_ptr()),
          static_cast<uint8_t*>(out.data_ptr()),
          static_cast<int*>(subnormal_flag.data_ptr()));
    }
    RuntimeDeviceCheck(cudaGetLastError());
  }

  template <bool kFastScale>
  static void forward(
      const tvm::ffi::TensorView x,
      const tvm::ffi::Optional<tvm::ffi::TensorView> pre_weight,
      double pre_eps,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_scores,
      int64_t local_expert_offset,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView gs13,
      const tvm::ffi::TensorView gs2,
      const tvm::ffi::TensorView post_weight,
      double post_eps,
      bool weight_first,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView zbuf,
      const tvm::ffi::TensorView lid,
      const tvm::ffi::TensorView pos,
      const tvm::ffi::TensorView rrow,
      const tvm::ffi::TensorView offsets,
      const tvm::ffi::TensorView rows,
      const tvm::ffi::TensorView tiles,
      const tvm::ffi::TensorView ntiles,
      const tvm::ffi::TensorView xt,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView y,
      int64_t nctas,
      int64_t smem_bytes,
      const tvm::ffi::Optional<host::distributed::CommunicatorRef> comm_ref,
      bool ar_multicast) {
    using namespace host;
    using namespace hopper_nvfp4_moe;

    auto T_sym = SymbolicSize{"num_tokens"};
    auto H_sym = SymbolicSize{"hidden"};
    H_sym.set_value(4096);
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({T_sym, H_sym}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({T_sym, H_sym}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({T_sym, 8}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
    TensorMatcher({T_sym, 8}).with_dtype<fp32_t>().with_device(device_).verify(topk_scores);
    if (pre_weight.has_value()) {
      TensorMatcher({H_sym}).with_dtype<bf16_t>().with_device(device_).verify(pre_weight.value());
    }
    TensorMatcher({H_sym}).with_dtype<bf16_t>().with_device(device_).verify(post_weight);

    const int T = static_cast<int>(T_sym.unwrap());
    if (T == 0) return;

    const auto dev = device_.unwrap();
    cudaStream_t st = LaunchKernel::resolve_device(dev);
    const int smem = static_cast<int>(smem_bytes);
    ensure_smem_configured(dev.device_id, smem);

    const int max_tiles = (T >> 5) + 64;
    const int zlen = 33 + max_tiles;
    int* zb_ptr = static_cast<int*>(zbuf.data_ptr());
    int* counts_ptr = zb_ptr;
    int* counter_ptr = zb_ptr + 32;
    int* done_ptr = zb_ptr + 33;

    if (T <= 256) {
      launch_pdl(
          moe_zero_local_pos_1cta_kernel,
          dim3(1u),
          dim3(256),
          0,
          st,
          static_cast<const int*>(topk_ids.data_ptr()),
          static_cast<int>(local_expert_offset),
          T,
          zb_ptr,
          zlen,
          static_cast<int*>(lid.data_ptr()),
          static_cast<int*>(pos.data_ptr()));
    } else {
      const int zero_blocks = min(16, (zlen + 255) / 256);
      launch_pdl(
          moe_zero_kernel, dim3(static_cast<unsigned>(zero_blocks)), dim3(256), 0, st, zb_ptr, zlen);

      launch_pdl(
          moe_local_pos_kernel,
          dim3(static_cast<unsigned>((T + 31) / 32)),
          dim3(256),
          0,
          st,
          static_cast<const int*>(topk_ids.data_ptr()),
          static_cast<int>(local_expert_offset),
          T,
          static_cast<int*>(lid.data_ptr()),
          static_cast<int*>(pos.data_ptr()),
          counts_ptr);
    }

    const int small_tiles = 0;
    const int fine = 1;
    const int order_base = (T >= 32 && T <= 384) ? 2 : 1;
    const int order = order_base | (fine << 8) | (small_tiles << 9);

    const __nv_bfloat16* gw_ptr =
        pre_weight.has_value() ? static_cast<const __nv_bfloat16*>(pre_weight.value().data_ptr()) : nullptr;

    launch_pdl(
        moe_gather_plan_kernel,
        dim3(static_cast<unsigned>(T + 32 * kPadFillParts)),
        dim3(256),
        0,
        st,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        gw_ptr,
        static_cast<float>(pre_eps),
        static_cast<const int*>(lid.data_ptr()),
        static_cast<const int*>(pos.data_ptr()),
        counts_ptr,
        static_cast<uint8_t*>(xt.data_ptr()),
        static_cast<int*>(rrow.data_ptr()),
        T,
        static_cast<int*>(offsets.data_ptr()),
        static_cast<int4*>(tiles.data_ptr()),
        static_cast<int*>(ntiles.data_ptr()),
        static_cast<int*>(rows.data_ptr()),
        order);

    FusedArgs fa{};
    fa.g1 = GemmArgs{
        .wrep = static_cast<const uint8_t*>(w13.data_ptr()),
        .xt = static_cast<const uint8_t*>(xt.data_ptr()),
        .tiles = static_cast<const int4*>(tiles.data_ptr()),
        .ntiles = static_cast<const int*>(ntiles.data_ptr()),
        .gscale = static_cast<const float*>(gs13.data_ptr()),
        .out = static_cast<uint8_t*>(inter.data_ptr()),
        .NT = 64,
        .counter = counter_ptr,
        .mul16 = 16u,
        .mul64 = 64u,
    };
    fa.g2 = GemmArgs{
        .wrep = static_cast<const uint8_t*>(w2.data_ptr()),
        .xt = static_cast<const uint8_t*>(inter.data_ptr()),
        .tiles = static_cast<const int4*>(tiles.data_ptr()),
        .ntiles = static_cast<const int*>(ntiles.data_ptr()),
        .gscale = static_cast<const float*>(gs2.data_ptr()),
        .out = static_cast<uint8_t*>(y.data_ptr()),
        .NT = 32,
        .counter = counter_ptr,
        .mul16 = 16u,
        .mul64 = 64u,
    };
    fa.done = done_ptr;

    launch_pdl(
        moe_fused_persistent<1, kFastScale>,
        dim3(static_cast<unsigned>(nctas)),
        dim3(kFusedThreads),
        static_cast<size_t>(smem),
        st,
        fa);

    const auto* y_ptr = static_cast<const __nv_bfloat16*>(y.data_ptr());
    const auto* rrow_ptr = static_cast<const int*>(rrow.data_ptr());
    const auto* lid_ptr = static_cast<const int*>(lid.data_ptr());
    const auto* topw_ptr = static_cast<const float*>(topk_scores.data_ptr());
    const auto* pw_ptr = static_cast<const __nv_bfloat16*>(post_weight.data_ptr());
    const float peps = static_cast<float>(post_eps);
    auto* out_ptr = static_cast<__nv_bfloat16*>(out.data_ptr());

    if (comm_ref.has_value()) {
      const auto& push = comm_ref.value().get()->get_push_obj();
      CHECK_HOST(int64_t(T) * 8192 <= push.slot_bytes)
          << "Hopper MoE finalize AR exceeds push slot capacity " << push.slot_bytes;
      CHECK_HOST(push.num_blocks >= 1) << "Hopper MoE finalize AR requires push counters";
      if (push.world_size == 8) {
        if (weight_first) {
          launch_combine_ar_world<8, true>(
              push, ar_multicast, T, st, y_ptr, rrow_ptr, lid_ptr, topw_ptr, pw_ptr, peps, out_ptr);
        } else {
          launch_combine_ar_world<8, false>(
              push, ar_multicast, T, st, y_ptr, rrow_ptr, lid_ptr, topw_ptr, pw_ptr, peps, out_ptr);
        }
      } else if (push.world_size == 4) {
        if (weight_first) {
          launch_combine_ar_world<4, true>(
              push, ar_multicast, T, st, y_ptr, rrow_ptr, lid_ptr, topw_ptr, pw_ptr, peps, out_ptr);
        } else {
          launch_combine_ar_world<4, false>(
              push, ar_multicast, T, st, y_ptr, rrow_ptr, lid_ptr, topw_ptr, pw_ptr, peps, out_ptr);
        }
      } else {
        CHECK_HOST(false) << "Unsupported Hopper MoE finalize AR world_size=" << push.world_size;
      }
      return;
    }

    if (weight_first) {
      launch_pdl(
          moe_combine_kernel<true>,
          dim3(static_cast<unsigned>(T)),
          dim3(256),
          0,
          st,
          y_ptr,
          rrow_ptr,
          lid_ptr,
          topw_ptr,
          pw_ptr,
          peps,
          out_ptr);
    } else {
      launch_pdl(
          moe_combine_kernel<false>,
          dim3(static_cast<unsigned>(T)),
          dim3(256),
          0,
          st,
          y_ptr,
          rrow_ptr,
          lid_ptr,
          topw_ptr,
          pw_ptr,
          peps,
          out_ptr);
    }
  }
};

#undef SGL_MOE_DEVI

}  // namespace sglang
