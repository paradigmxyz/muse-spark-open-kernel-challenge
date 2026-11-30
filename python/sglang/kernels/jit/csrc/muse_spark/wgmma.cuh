// Tensor-core multiplies and asynchronous copies of the Muse Spark NVFP4 expert kernels (Hopper).

#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace sglang {

namespace muse_spark {

template <int N>
__device__ __forceinline__ void wgmma_rs(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
#define SGL_WGMMA_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define SGL_WGMMA_D8(i) SGL_WGMMA_D4(i), SGL_WGMMA_D4(i + 4)
#define SGL_WGMMA_D16(i) SGL_WGMMA_D8(i), SGL_WGMMA_D8(i + 8)
#define SGL_WGMMA_D32(i) SGL_WGMMA_D16(i), SGL_WGMMA_D16(i + 16)
#define SGL_WGMMA_D64(i) SGL_WGMMA_D32(i), SGL_WGMMA_D32(i + 32)
#define SGL_WGMMA_R8 "%0, %1, %2, %3, %4, %5, %6, %7"
#define SGL_WGMMA_R16 SGL_WGMMA_R8 ", %8, %9, %10, %11, %12, %13, %14, %15"
#define SGL_WGMMA_R24 SGL_WGMMA_R16 ", %16, %17, %18, %19, %20, %21, %22, %23"
#define SGL_WGMMA_R32 SGL_WGMMA_R24 ", %24, %25, %26, %27, %28, %29, %30, %31"
#define SGL_WGMMA_R40 SGL_WGMMA_R32 ", %32, %33, %34, %35, %36, %37, %38, %39"
#define SGL_WGMMA_R48 SGL_WGMMA_R40 ", %40, %41, %42, %43, %44, %45, %46, %47"
#define SGL_WGMMA_R56 SGL_WGMMA_R48 ", %48, %49, %50, %51, %52, %53, %54, %55"
#define SGL_WGMMA_R64 SGL_WGMMA_R56 ", %56, %57, %58, %59, %60, %61, %62, %63"
#define SGL_WGMMA_R72 SGL_WGMMA_R64 ", %64, %65, %66, %67, %68, %69, %70, %71"
#define SGL_WGMMA_R80 SGL_WGMMA_R72 ", %72, %73, %74, %75, %76, %77, %78, %79"
#define SGL_WGMMA_R88 SGL_WGMMA_R80 ", %80, %81, %82, %83, %84, %85, %86, %87"
#define SGL_WGMMA_R96 SGL_WGMMA_R88 ", %88, %89, %90, %91, %92, %93, %94, %95"
#define SGL_WGMMA_R104 SGL_WGMMA_R96 ", %96, %97, %98, %99, %100, %101, %102, %103"
#define SGL_WGMMA_R112 SGL_WGMMA_R104 ", %104, %105, %106, %107, %108, %109, %110, %111"
#define SGL_WGMMA_R120 SGL_WGMMA_R112 ", %112, %113, %114, %115, %116, %117, %118, %119"
#define SGL_WGMMA_R128 SGL_WGMMA_R120 ", %120, %121, %122, %123, %124, %125, %126, %127"
#define SGL_WGMMA_RS(N, REGS, A0, A1, A2, A3, DESC, ONE, ...) \
  template <> \
  __device__ __forceinline__ void \
  wgmma_rs<N>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #ONE ", 0;\n" \
                 "wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" REGS "}," \
                 "{%" #A0 ", %" #A1 ", %" #A2 ", %" #A3 "}, %" #DESC ", p, 1, 1, 0;\n}\n" \
                 : __VA_ARGS__ : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1)); \
  }
SGL_WGMMA_RS(16, SGL_WGMMA_R8, 8, 9, 10, 11, 12, 13, SGL_WGMMA_D8(0))
SGL_WGMMA_RS(32, SGL_WGMMA_R16, 16, 17, 18, 19, 20, 21, SGL_WGMMA_D16(0))
SGL_WGMMA_RS(48, SGL_WGMMA_R24, 24, 25, 26, 27, 28, 29, SGL_WGMMA_D16(0), SGL_WGMMA_D8(16))
SGL_WGMMA_RS(64, SGL_WGMMA_R32, 32, 33, 34, 35, 36, 37, SGL_WGMMA_D32(0))
SGL_WGMMA_RS(96, SGL_WGMMA_R48, 48, 49, 50, 51, 52, 53, SGL_WGMMA_D32(0), SGL_WGMMA_D16(32))
SGL_WGMMA_RS(128, SGL_WGMMA_R64, 64, 65, 66, 67, 68, 69, SGL_WGMMA_D64(0))
SGL_WGMMA_RS(160, SGL_WGMMA_R80, 80, 81, 82, 83, 84, 85, SGL_WGMMA_D64(0), SGL_WGMMA_D16(64))
SGL_WGMMA_RS(192, SGL_WGMMA_R96, 96, 97, 98, 99, 100, 101, SGL_WGMMA_D64(0), SGL_WGMMA_D32(64))
SGL_WGMMA_RS(224, SGL_WGMMA_R112, 112, 113, 114, 115, 116, 117, SGL_WGMMA_D64(0), SGL_WGMMA_D32(64), SGL_WGMMA_D16(96))
SGL_WGMMA_RS(256, SGL_WGMMA_R128, 128, 129, 130, 131, 132, 133, SGL_WGMMA_D64(0), SGL_WGMMA_D64(64))

__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(kPending) : "memory");
}

// Empty, but to the compiler it reads and rewrites reg.
// It keeps the registers of an asynchronous multiply live until the wait for it.
__device__ __forceinline__ void fence_reg(float& reg) {
  asm volatile("" : "+f"(reg) :: "memory");
}

__device__ __forceinline__ void fence_reg(uint32_t& reg) {
  asm volatile("" : "+r"(reg) :: "memory");
}

// 16 bytes global -> shared under a per-thread predicate, without a branch.
// The "memory" clobbers are required: a stage's loads must stay between its wait and refill.
__device__ __forceinline__ void cp_async16_if(const uint32_t smem_addr, const void* glob_ptr, const bool pred) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %0, 0;\n@p cp.async.cg.shared.global [%1], [%2], 16;\n}\n"
      :
      : "r"((int)pred), "r"(smem_addr), "l"(glob_ptr)
      : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

__device__ __forceinline__ void mma_m16n8k16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t scaled(const uint32_t codes, const nv_bfloat16 s) {
  const nv_bfloat162 r = __hmul2(*(const nv_bfloat162*)(&codes), __bfloat162bfloat162(s));
  return *(const uint32_t*)(&r);
}

}  // namespace muse_spark

}  // namespace sglang
