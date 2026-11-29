// Copyright vjeux (https://github.com/vjeux/okc-2026, f35a41e).
// Modified by lxe, November 2026.
// Licensed under the Apache License, Version 2.0.
// You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0.
// Unless required by applicable law or agreed to in writing, software is
// distributed on an AS IS BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
// See the License for the specific language governing permissions and limitations.

// Device helpers shared by the two NVFP4 (W4A16) expert kernels: the decode of the packed bank into wgmma A fragments
// and the rounding points that keep their outputs equal to the Marlin path's up to FP32 summation order.
#pragma once

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::sm90_nvfp4_moe_common {

// Register-A BF16 wgmma shared by the slot and grouped kernels. ScaleD=0 starts a new sum;
// ScaleD=1 accumulates. The accessors preserve each kernel's accumulator array layout.
template <int I>
__device__ __forceinline__ float& wgmma_acc(float (&d)[128]) { return d[I]; }
template <int I>
__device__ __forceinline__ float& wgmma_acc(float (&d)[8][4]) { return d[I / 4][I % 4]; }

#define MOE_MMA_OUT(x) "=f"(x)
#define MOE_MMA_INOUT(x) "+f"(x)
#define MOE_MMA_D4(C, i) C(wgmma_acc<i>(d)), C(wgmma_acc<i + 1>(d)), C(wgmma_acc<i + 2>(d)), C(wgmma_acc<i + 3>(d))
#define MOE_MMA_PH_4 "%0, %1, %2, %3"
#define MOE_MMA_D_4(C) MOE_MMA_D4(C, 0)
#define MOE_MMA_PH_8 MOE_MMA_PH_4 ", %4, %5, %6, %7"
#define MOE_MMA_D_8(C) MOE_MMA_D_4(C), MOE_MMA_D4(C, 4)
#define MOE_MMA_PH_12 MOE_MMA_PH_8 ", %8, %9, %10, %11"
#define MOE_MMA_D_12(C) MOE_MMA_D_8(C), MOE_MMA_D4(C, 8)
#define MOE_MMA_PH_16 MOE_MMA_PH_12 ", %12, %13, %14, %15"
#define MOE_MMA_D_16(C) MOE_MMA_D_12(C), MOE_MMA_D4(C, 12)
#define MOE_MMA_PH_20 MOE_MMA_PH_16 ", %16, %17, %18, %19"
#define MOE_MMA_D_20(C) MOE_MMA_D_16(C), MOE_MMA_D4(C, 16)
#define MOE_MMA_PH_24 MOE_MMA_PH_20 ", %20, %21, %22, %23"
#define MOE_MMA_D_24(C) MOE_MMA_D_20(C), MOE_MMA_D4(C, 20)
#define MOE_MMA_PH_28 MOE_MMA_PH_24 ", %24, %25, %26, %27"
#define MOE_MMA_D_28(C) MOE_MMA_D_24(C), MOE_MMA_D4(C, 24)
#define MOE_MMA_PH_32 MOE_MMA_PH_28 ", %28, %29, %30, %31"
#define MOE_MMA_D_32(C) MOE_MMA_D_28(C), MOE_MMA_D4(C, 28)
#define MOE_MMA_PH_64 MOE_MMA_PH_32 ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define MOE_MMA_D_64(C) MOE_MMA_D_32(C), MOE_MMA_D4(C, 32), MOE_MMA_D4(C, 36), MOE_MMA_D4(C, 40), MOE_MMA_D4(C, 44), MOE_MMA_D4(C, 48), MOE_MMA_D4(C, 52), MOE_MMA_D4(C, 56), MOE_MMA_D4(C, 60)
#define MOE_MMA_PH_80 MOE_MMA_PH_64 ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define MOE_MMA_D_80(C) MOE_MMA_D_64(C), MOE_MMA_D4(C, 64), MOE_MMA_D4(C, 68), MOE_MMA_D4(C, 72), MOE_MMA_D4(C, 76)
#define MOE_MMA_PH_96 MOE_MMA_PH_80 ", %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define MOE_MMA_D_96(C) MOE_MMA_D_80(C), MOE_MMA_D4(C, 80), MOE_MMA_D4(C, 84), MOE_MMA_D4(C, 88), MOE_MMA_D4(C, 92)
#define MOE_MMA_PH_128 MOE_MMA_PH_96 ", %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
#define MOE_MMA_D_128(C) MOE_MMA_D_96(C), MOE_MMA_D4(C, 96), MOE_MMA_D4(C, 100), MOE_MMA_D4(C, 104), MOE_MMA_D4(C, 108), MOE_MMA_D4(C, 112), MOE_MMA_D4(C, 116), MOE_MMA_D4(C, 120), MOE_MMA_D4(C, 124)

template <int N> struct WgmmaRS;
#define MOE_MMA_ASM(N, ACC, A0, A1, A2, A3, DESC, SCALE, C) \
  asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" MOE_MMA_PH_##ACC \
               "}, {%" #A0 ", %" #A1 ", %" #A2 ", %" #A3 "}, %" #DESC ", " #SCALE ", 1, 1, 0;\n" \
               : MOE_MMA_D_##ACC(C) \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc))
#define MOE_MMA_DEF(N, ACC, A0, A1, A2, A3, DESC) \
  template <> struct WgmmaRS<N> { \
    template <int ScaleD, class D> \
    static __device__ __forceinline__ void run(D& d, const uint32_t (&a)[4], uint64_t desc) { \
      static_assert(ScaleD == 0 || ScaleD == 1); \
      if constexpr (ScaleD == 0) { MOE_MMA_ASM(N, ACC, A0, A1, A2, A3, DESC, 0, MOE_MMA_OUT); } \
      else { MOE_MMA_ASM(N, ACC, A0, A1, A2, A3, DESC, 1, MOE_MMA_INOUT); } \
    } \
  };
MOE_MMA_DEF(8, 4, 4, 5, 6, 7, 8)
MOE_MMA_DEF(16, 8, 8, 9, 10, 11, 12)
MOE_MMA_DEF(24, 12, 12, 13, 14, 15, 16)
MOE_MMA_DEF(32, 16, 16, 17, 18, 19, 20)
MOE_MMA_DEF(40, 20, 20, 21, 22, 23, 24)
MOE_MMA_DEF(48, 24, 24, 25, 26, 27, 28)
MOE_MMA_DEF(56, 28, 28, 29, 30, 31, 32)
MOE_MMA_DEF(64, 32, 32, 33, 34, 35, 36)
MOE_MMA_DEF(128, 64, 64, 65, 66, 67, 68)
MOE_MMA_DEF(160, 80, 80, 81, 82, 83, 84)
MOE_MMA_DEF(192, 96, 96, 97, 98, 99, 100)
MOE_MMA_DEF(256, 128, 128, 129, 130, 131, 132)
template <int N, int ScaleD = 1, class D>
__device__ __forceinline__ void wgmma_rs(D& d, const uint32_t (&a)[4], uint64_t desc) {
  WgmmaRS<N>::template run<ScaleD>(d, a, desc);
}
#undef MOE_MMA_DEF
#undef MOE_MMA_ASM
#undef MOE_MMA_D_128
#undef MOE_MMA_PH_128
#undef MOE_MMA_D_96
#undef MOE_MMA_PH_96
#undef MOE_MMA_D_80
#undef MOE_MMA_PH_80
#undef MOE_MMA_D_64
#undef MOE_MMA_PH_64
#undef MOE_MMA_D_32
#undef MOE_MMA_PH_32
#undef MOE_MMA_D_28
#undef MOE_MMA_PH_28
#undef MOE_MMA_D_24
#undef MOE_MMA_PH_24
#undef MOE_MMA_D_20
#undef MOE_MMA_PH_20
#undef MOE_MMA_D_16
#undef MOE_MMA_PH_16
#undef MOE_MMA_D_12
#undef MOE_MMA_PH_12
#undef MOE_MMA_D_8
#undef MOE_MMA_PH_8
#undef MOE_MMA_D_4
#undef MOE_MMA_PH_4
#undef MOE_MMA_D4
#undef MOE_MMA_INOUT
#undef MOE_MMA_OUT

// q holds 8 codes (4 columns x 2 rows) at the bit positions of _CODE_BITS (sm90_nvfp4_moe.py): the mask and two
// rotations leave 3 columns as BF16 pairs of code x 2^-126, one multiply spreads the 4th. sw holds 4 E4M3 block
// scales; word j of a 16-byte code load takes the byte pair (j & 1). The pair becomes BF16 scale x 2^64 by
// (byte << 4) + 0x5C00, exact because the scales are normal and positive (checked at load), so a fragment is in units
// of 2^-62. m16 is 16 read at run time, so the multiply stays on the FMA pipe.
__device__ __forceinline__ void decode_scaled_word(uint32_t q, uint32_t sw, int j, uint32_t m16, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M, r1 = __funnelshift_r(q, q, 3) & M, r2 = __funnelshift_r(q, q, 6) & M;
  const uint32_t r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
  const uint32_t sb = (uint32_t)(j & 1) * 2u;
  const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * m16 + 0x5C005C00u;
  const __nv_bfloat162 s = *reinterpret_cast<const __nv_bfloat162*>(&sgp);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  const auto mul = [](uint32_t r, __nv_bfloat162 x) {
    const __nv_bfloat162 v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r), x);
    return *reinterpret_cast<const uint32_t*>(&v);
  };
  a[0] = mul(r0, slo);
  a[1] = mul(r1, shi);
  a[2] = mul(r2, slo);
  a[3] = mul(r3, shi);
}

// Marlin's two BF16 roundings after a GEMM: the FP32 accumulator (units of 2^-62) is rounded to BF16 in Marlin's
// 2^-119 domain, multiplied by the per-expert scale (BF16 from the stock helper, exact in FP32) and rounded again.
__device__ __forceinline__ float marlin_round(float partial, float scale) {
  const __nv_bfloat16 rounded = __float2bfloat16_rn(partial * 0x1p-57f);
  return __bfloat162float(__float2bfloat16_rn(__bfloat162float(rounded) * scale));
}

// silu(gate) * up bit for bit as stock's silu_and_mul built with --use_fast_math (these six flush-to-zero
// instructions); IEEE expf / division and __expf / __fdividef differ where an intermediate is subnormal.
__device__ __forceinline__ float silu_mul_as_stock(float gate, float up) {
  float h;
  asm("{ .reg .f32 t, r; mul.ftz.f32 t, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.ftz.f32 t, t, 0f3F800000; "
      "rcp.approx.ftz.f32 r, t; mul.ftz.f32 r, %1, r; mul.ftz.f32 %0, r, %2; }"
      : "=f"(h)
      : "f"(gate), "f"(up));
  return h;
}

}  // namespace sglang::sm90_nvfp4_moe_common
