#pragma once

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang::device::wgmma {
SGL_DEVICE void fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

SGL_DEVICE void commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int kPending>
SGL_DEVICE void wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kPending) : "memory");
}

#define SGL_WGMMA_F4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define SGL_WGMMA_F8(i) SGL_WGMMA_F4(i), SGL_WGMMA_F4(i + 4)
#define SGL_WGMMA_F16(i) SGL_WGMMA_F8(i), SGL_WGMMA_F8(i + 8)
#define SGL_WGMMA_F32(i) SGL_WGMMA_F16(i), SGL_WGMMA_F16(i + 16)
#define SGL_WGMMA_R8 "%0, %1, %2, %3, %4, %5, %6, %7"
#define SGL_WGMMA_R16 SGL_WGMMA_R8 ", %8, %9, %10, %11, %12, %13, %14, %15"
#define SGL_WGMMA_R24 SGL_WGMMA_R16 ", %16, %17, %18, %19, %20, %21, %22, %23"
#define SGL_WGMMA_R32 SGL_WGMMA_R24 ", %24, %25, %26, %27, %28, %29, %30, %31"
#define SGL_WGMMA_R40 SGL_WGMMA_R32 ", %32, %33, %34, %35, %36, %37, %38, %39"
#define SGL_WGMMA_R48 SGL_WGMMA_R40 ", %40, %41, %42, %43, %44, %45, %46, %47"
#define SGL_WGMMA_R56 SGL_WGMMA_R48 ", %48, %49, %50, %51, %52, %53, %54, %55"
#define SGL_WGMMA_R64 SGL_WGMMA_R56 ", %56, %57, %58, %59, %60, %61, %62, %63"
#define SGL_WGMMA_R88                                            \
  SGL_WGMMA_R64                                                  \
  ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75" \
  ", %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87"
#define SGL_WGMMA_F88 SGL_WGMMA_F32(0), SGL_WGMMA_F32(32), SGL_WGMMA_F16(64), SGL_WGMMA_F8(80)
#define SGL_WGMMA_IN "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d)
#define SGL_WGMMA_MMA(n, regs, a0, a1, a2, a3, dsc, scale, ...)                                                  \
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #scale                                                       \
               ", 0;\n"                                                                                          \
               "wgmma.mma_async.sync.aligned.m64n" #n "k16.f32.bf16.bf16 {" regs "}, {%" #a0 ", %" #a1 ", %" #a2 \
               ", %" #a3 "}, %" #dsc ", p, 1, 1, 0;\n}\n"                                                        \
               : __VA_ARGS__                                                                                     \
               : SGL_WGMMA_IN)

template <int kN, int kRegs>
SGL_DEVICE void mma_bf16_rs(float (&d)[kRegs], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  static_assert(kRegs >= kN / 2, "accumulators of an N-wide wgmma");
  if constexpr (kN == 8) {
    SGL_WGMMA_MMA(8, "%0, %1, %2, %3", 4, 5, 6, 7, 8, 9, SGL_WGMMA_F4(0));
  } else if constexpr (kN == 16) {
    SGL_WGMMA_MMA(16, SGL_WGMMA_R8, 8, 9, 10, 11, 12, 13, SGL_WGMMA_F8(0));
  } else if constexpr (kN == 24) {
    SGL_WGMMA_MMA(24, SGL_WGMMA_R8 ", %8, %9, %10, %11", 12, 13, 14, 15, 16, 17, SGL_WGMMA_F8(0), SGL_WGMMA_F4(8));
  } else if constexpr (kN == 32) {
    SGL_WGMMA_MMA(32, SGL_WGMMA_R16, 16, 17, 18, 19, 20, 21, SGL_WGMMA_F16(0));
  } else if constexpr (kN == 48) {
    SGL_WGMMA_MMA(48, SGL_WGMMA_R24, 24, 25, 26, 27, 28, 29, SGL_WGMMA_F16(0), SGL_WGMMA_F8(16));
  } else if constexpr (kN == 64) {
    SGL_WGMMA_MMA(64, SGL_WGMMA_R32, 32, 33, 34, 35, 36, 37, SGL_WGMMA_F32(0));
  } else if constexpr (kN == 80) {
    SGL_WGMMA_MMA(80, SGL_WGMMA_R40, 40, 41, 42, 43, 44, 45, SGL_WGMMA_F32(0), SGL_WGMMA_F8(32));
  } else if constexpr (kN == 96) {
    SGL_WGMMA_MMA(96, SGL_WGMMA_R48, 48, 49, 50, 51, 52, 53, SGL_WGMMA_F32(0), SGL_WGMMA_F16(32));
  } else if constexpr (kN == 112) {
    SGL_WGMMA_MMA(112, SGL_WGMMA_R56, 56, 57, 58, 59, 60, 61, SGL_WGMMA_F32(0), SGL_WGMMA_F16(32), SGL_WGMMA_F8(48));
  } else if constexpr (kN == 176) {
    SGL_WGMMA_MMA(176, SGL_WGMMA_R88, 88, 89, 90, 91, 92, 93, SGL_WGMMA_F88);
  } else {
    static_assert(kN == 128, "unsupported wgmma N");
    SGL_WGMMA_MMA(128, SGL_WGMMA_R64, 64, 65, 66, 67, 68, 69, SGL_WGMMA_F32(0), SGL_WGMMA_F32(32));
  }
}

#undef SGL_WGMMA_MMA
#undef SGL_WGMMA_IN
#undef SGL_WGMMA_F88
#undef SGL_WGMMA_R88
#undef SGL_WGMMA_R64
#undef SGL_WGMMA_R56
#undef SGL_WGMMA_R48
#undef SGL_WGMMA_R40
#undef SGL_WGMMA_R32
#undef SGL_WGMMA_R24
#undef SGL_WGMMA_R16
#undef SGL_WGMMA_R8
#undef SGL_WGMMA_F32
#undef SGL_WGMMA_F16
#undef SGL_WGMMA_F8
#undef SGL_WGMMA_F4

}  // namespace sglang::device::wgmma
