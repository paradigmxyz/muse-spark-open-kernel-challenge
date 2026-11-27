/**
 * \brief The first GEMM's epilogue and the gated activation as one kernel over expert-ordered rows, so a route's
 * values are read and written once instead of twice: a2 = SiLU(gate) x up, gate and up each bf16(float(h) x g[e]).
 * Build with the activation kernel's flags (get_activation_cuda_cflags), so the arithmetic is silu_and_mul's.
 */
#pragma once

#include <sgl_kernel/runtime.cuh>

#include "../elementwise/activation.cuh"

namespace sglang {

namespace marlin_bank {

// Round-to-nearest with denormals kept. --use_fast_math would flush denormal products here, and the scale pass after
// the second GEMM (a Triton kernel) keeps them, so both epilogues round alike.
SGL_DEVICE float mul_rn(float a, float b) {
  float d;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

// hg, hu [n, I] GEMM1's output for the gate rows and the up rows of w13, a2 [n, I]. Rows from offs[E - 1] on are not
// routes: neither read nor written. es [n] is each row's expert, g [E] the epilogue's bf16(gs) x 2^7.
__global__ void __launch_bounds__(256) scale_silu_kernel(
    const uint4* __restrict__ hg,
    const uint4* __restrict__ hu,
    uint4* __restrict__ a2,
    const int32_t* __restrict__ es,
    const float* __restrict__ g,
    const int32_t* __restrict__ offs,
    int32_t E,
    int32_t vec_shift) {
  const uint32_t vecs = 1u << vec_shift;
  const uint32_t total = static_cast<uint32_t>(offs[E - 1]) << vec_shift;  // live rows x 16-byte vectors per output row
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
    const size_t row = i >> vec_shift;
    const uint32_t v = i & (vecs - 1);
    const float s = g[es[row]];
    const uint4 gw = hg[row * vecs + v];
    const uint4 uw = hu[row * vecs + v];
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gw);
    const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uw);
    uint4 ow;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ow);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float gate = __bfloat162float(__float2bfloat16_rn(mul_rn(__bfloat162float(gb[k]), s)));
      const float up = __bfloat162float(__float2bfloat16_rn(mul_rn(__bfloat162float(ub[k]), s)));
      ob[k] = __float2bfloat16_rn(apply_activation_f32<ActivationKind::kSiLU>(gate) * up);
    }
    a2[row * vecs + v] = ow;
  }
}

}  // namespace marlin_bank

/// \brief a2 = SiLU-and-mul of bf16(hg x g[es]) and bf16(hu x g[es]) on the rows before offs[E - 1]; the other rows
/// untouched.
/// \param hg [n, I] bfloat16: GEMM1's output for w13's gate rows, in expert order.
/// \param hu [n, I] bfloat16: the same for w13's up rows.
/// \param a2 [n, I] bfloat16; I / 8 a power of two.
/// \param es [n] int32: each row's expert (-1 past the routes).
/// \param g [E] float32: bf16(gs) x 2^7 per expert.
/// \param offs [E] int32: the experts' cumulative row ends.
struct MarlinBankScaleSilu {
  static void
  run(tvm::ffi::TensorView hg,
      tvm::ffi::TensorView hu,
      tvm::ffi::TensorView a2,
      tvm::ffi::TensorView es,
      tvm::ffi::TensorView g,
      tvm::ffi::TensorView offs) {
    using namespace host;

    auto N = SymbolicSize{"rows"};
    auto I = SymbolicSize{"intermediate"};
    auto E = SymbolicSize{"experts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, I}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(a2);
    TensorMatcher({N, I}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(hg);
    TensorMatcher({N, I}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(hu);
    TensorMatcher({N}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(es);
    TensorMatcher({E}).with_dtype<float>().with_device<kDLCUDA>(device).verify(g);
    TensorMatcher({E}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(offs);
    const int64_t n = N.unwrap(), i = I.unwrap(), e = E.unwrap(), vecs = i / 8;
    CHECK_HOST(i % 8 == 0 && host::is_pow2<uint64_t>(vecs)) << "I / 8 a power of 2, got I " << i;
    CHECK_HOST(e > 0 && n * vecs < (int64_t{1} << 31)) << "E " << e << ", n x I / 8 " << n * vecs;
    const DLDevice dev = device.unwrap();
    // Arbitrary: 8 CTAs per SM, so every SM's thread slots stay full whatever the live row count, which capture cannot
    // see.
    LaunchKernel(dim3(8 * runtime::get_sm_count(dev.device_id)), dim3(256), dev)(
        marlin_bank::scale_silu_kernel,
        static_cast<const uint4*>(hg.data_ptr()),
        static_cast<const uint4*>(hu.data_ptr()),
        static_cast<uint4*>(a2.data_ptr()),
        static_cast<const int32_t*>(es.data_ptr()),
        static_cast<const float*>(g.data_ptr()),
        static_cast<const int32_t*>(offs.data_ptr()),
        static_cast<int32_t>(e),
        static_cast<int32_t>(host::log2_floor<uint64_t>(vecs)));
  }
};

}  // namespace sglang
