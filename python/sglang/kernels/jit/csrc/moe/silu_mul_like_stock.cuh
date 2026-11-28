// Bitwise stock silu_and_mul's fast-math PTX; 0fBFB8AA3B = -log2(e).
#pragma once

#include <sgl_kernel/utils.cuh>

namespace sglang {

// The PTX nvcc emits for apply_activation_f32<kSiLU> (elementwise/activation.cuh) under the --use_fast_math of
// get_activation_cuda_cflags (jit/utils/arch.py). Keep in sync.
SGL_DEVICE float silu_mul_like_stock(float gate, float up) {
  float t, e, d, silu, out;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(gate));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));  // 1.0
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(silu) : "f"(gate), "f"(d));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(out) : "f"(up), "f"(silu));
  return out;
}

SGL_DEVICE uint32_t prmt(uint32_t a, uint32_t selector) {
  uint32_t r;
  asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(a), "r"(selector));
  return r;
}

SGL_DEVICE void ldmatrix_x4(uint32_t* v, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
}

}
