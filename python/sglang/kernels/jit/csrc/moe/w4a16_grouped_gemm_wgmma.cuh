// m64nNk16 BF16 wgmma, A from registers, B from a K-major shared-memory descriptor, N = 16 / 32 / 64 / 128 / 192 /
// 256 tokens, FP32 accumulators in d[0, N / 2).
#pragma once

#define W4A16_F8(i) \
  "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
#define W4A16_F32(i) W4A16_F8(i), W4A16_F8(i + 8), W4A16_F8(i + 16), W4A16_F8(i + 24)
#define W4A16_F64(i) W4A16_F32(i), W4A16_F32(i + 32)
#define W4A16_R8 "%0, %1, %2, %3, %4, %5, %6, %7"
#define W4A16_R16 W4A16_R8 ", %8, %9, %10, %11, %12, %13, %14, %15"
#define W4A16_R32 W4A16_R16 ", %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define W4A16_R64 \
  W4A16_R32 ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, " \
  "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define W4A16_R96 \
  W4A16_R64 ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, " \
  "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define W4A16_R128 \
  W4A16_R96 ", %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, " \
  "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"

template <uint32_t kN>
SGL_DEVICE void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t desc, int32_t scale_d);

// N, accumulator placeholders, A and descriptor placeholders, scale_d placeholder, accumulator constraints.
#define W4A16_WGMMA_RS(N, R, A, S, ...) \
  template <> \
  SGL_DEVICE void wgmma_rs<N>(float* d, const uint32_t (&a)[4], uint64_t desc, int32_t scale_d) { \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " S ", 0;\n" \
                 "wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" R "}, " A ", p, 1, 1, 0;\n}\n" \
                 : __VA_ARGS__ \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d)); \
  }
W4A16_WGMMA_RS(16, W4A16_R8, "{%8, %9, %10, %11}, %12", "%13", W4A16_F8(0))
W4A16_WGMMA_RS(32, W4A16_R16, "{%16, %17, %18, %19}, %20", "%21", W4A16_F8(0), W4A16_F8(8))
W4A16_WGMMA_RS(64, W4A16_R32, "{%32, %33, %34, %35}, %36", "%37", W4A16_F32(0))
W4A16_WGMMA_RS(128, W4A16_R64, "{%64, %65, %66, %67}, %68", "%69", W4A16_F64(0))
W4A16_WGMMA_RS(192, W4A16_R96, "{%96, %97, %98, %99}, %100", "%101", W4A16_F64(0), W4A16_F32(64))
W4A16_WGMMA_RS(256, W4A16_R128, "{%128, %129, %130, %131}, %132", "%133", W4A16_F64(0), W4A16_F64(64))
