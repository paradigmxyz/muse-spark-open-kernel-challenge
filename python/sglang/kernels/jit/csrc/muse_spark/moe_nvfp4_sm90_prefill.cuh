/**
 * \brief Team paldee: the prefill expert GEMMs of moe_nvfp4_sm90_gemm.cuh instantiated on the public WGS weight copy
 * (template flag WGS), plus the KPERM3 column permutation of x that the gate/up GEMM then needs. With flag moe_public this
 * replaces the per-call WGS -> layout B conversion (moe_pub_conv.cuh, ~0.55 ms per layer) for large prefills. Layout and index
 * algebra: moe_nvfp4_sm90_layout.cuh (portions derived from the public alygg77 / vjeux file, Apache License 2.0; notices there).
 */

#pragma once

#include "moe_nvfp4_sm90_layout.cuh"
#include "moe_nvfp4_sm90_gemm.cuh"

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang::moe_sm90_pf {

// x [T, 4096] -> xp [T, 4096] with KPERM3 applied to every 256-column stage: xp[256 s + p] = x[256 s + kperm_src(p)].
// One warp per (row, stage) unit: 16 B natural loads, bf16 pairs placed in shared memory, 16 B stores. Plain loads (x is
// written by the preceding kernel; no PDL).
__global__ void __launch_bounds__(256) xperm_kernel(const bf16* x, bf16* xp, int units) {
  __shared__ __align__(16) uint32_t buf[8][128];
  const int wi = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int u = blockIdx.x * 8 + wi;
  if (u >= units) return;  // warp-uniform
  const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)u * 256 + lane * 8);
  const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) buf[wi][moe_sm90_wgs::kperm_inv(lane * 8 + 2 * k) >> 1] = w4[k];
  __syncwarp();
  const uint4 o = *reinterpret_cast<const uint4*>(&buf[wi][lane * 4]);
  *reinterpret_cast<uint4*>(xp + (size_t)u * 256 + lane * 8) = o;
}

}  // namespace sglang::moe_sm90_pf

namespace sglang {

using MuseSparkMoePrefillWgs = MuseSparkMoePrefillT<true>;

/**
 * \brief KPERM3 column permutation of the gate/up GEMM's activations (one launch, capture-safe).
 */
struct MuseSparkMoePrefillX {
  /**
   * \param x   BF16 [T, 4096], contiguous, 16 B aligned.
   * \param xp  BF16 [>= T, 4096], contiguous, 16 B aligned, not aliasing x; rows 0..T-1 are written.
   */
  static void xperm(const tvm::ffi::TensorView x, const tvm::ffi::TensorView xp) {
    using namespace host;
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    auto T = SymbolicSize{"rows"};
    auto R = SymbolicSize{"out_rows"};
    TensorMatcher({T, moe_sm90_pf::HD}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({R, moe_sm90_pf::HD}).with_dtype<bf16_t>().with_device(device_).verify(xp);
    RuntimeCheck(R.unwrap() >= T.unwrap(), "xp has too few rows");
    RuntimeCheck(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)xp.data_ptr() & 15) == 0, "16 B alignment");
    RuntimeCheck(x.data_ptr() != xp.data_ptr(), "xp must not alias x");
    const int64_t units = T.unwrap() * (moe_sm90_pf::HD / 256);
    if (units == 0) return;
    RuntimeCheck(units < (int64_t)1 << 30, "too many rows");
    LaunchKernel(dim3((unsigned)((units + 7) / 8)), dim3(256u), device_.unwrap())(
        moe_sm90_pf::xperm_kernel, static_cast<const __nv_bfloat16*>(x.data_ptr()), static_cast<__nv_bfloat16*>(xp.data_ptr()),
        (int)units);
  }
};

}  // namespace sglang
