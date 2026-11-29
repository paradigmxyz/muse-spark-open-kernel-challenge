#pragma once

// Helpers shared by the Hopper FP8 attention kernels (hopper_fp8_verify_attention.cuh,
// hopper_fp8_prefill_attention.cuh).

#include <sgl_kernel/utils.cuh>

#include <cstdint>

// wgmma and the mbarrier forms below are sm_90a instructions; elsewhere the helpers are empty.
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define SGL_FP8_ATTENTION_SM90 1
#else
#define SGL_FP8_ATTENTION_SM90 0
#endif

// The accumulator operands d[b] .. d[b + N - 1] of a wgmma, in register order.
#define SGL_FP8_ATTENTION_ACC8(d, b) \
  "+f"(d[b]), "+f"(d[b + 1]), "+f"(d[b + 2]), "+f"(d[b + 3]), "+f"(d[b + 4]), "+f"(d[b + 5]), "+f"(d[b + 6]), "+f"(d[b + 7])
#define SGL_FP8_ATTENTION_ACC32(d, b)                                                    \
  SGL_FP8_ATTENTION_ACC8(d, b), SGL_FP8_ATTENTION_ACC8(d, b + 8), SGL_FP8_ATTENTION_ACC8(d, b + 16), \
      SGL_FP8_ATTENTION_ACC8(d, b + 24)

namespace sglang::device::hopper_fp8_attention {

/// 2^x by one MUFU.EX2 (exp2f under fast math, as FA3 is built).
SGL_DEVICE float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

/// Four floats to four E4M3 bytes, a in the lowest byte (round to nearest even, saturating).
SGL_DEVICE uint32_t e4m3x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

SGL_DEVICE uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

SGL_DEVICE void wgmma_fence() {
#if SGL_FP8_ATTENTION_SM90
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
SGL_DEVICE void wgmma_commit() {
#if SGL_FP8_ATTENTION_SM90
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
template <int N>
SGL_DEVICE void wgmma_wait() {
#if SGL_FP8_ATTENTION_SM90
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
#endif
}

/// Keeps the compiler from touching wgmma operands or results between the issue and the wait.
template <int N>
SGL_DEVICE void reg_fence(float (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(x[i])::"memory");
}
template <int N>
SGL_DEVICE void reg_fence(uint32_t (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(x[i])::"memory");
}

}  // namespace sglang::device::hopper_fp8_attention
