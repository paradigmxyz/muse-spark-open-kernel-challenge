// RMSNorm over [M, 4096] bf16 with a bf16 weight, bitwise-identical to torch's
// `F.rms_norm(x, (4096,), weight, eps)` (vectorized_layer_norm_kernel<BFloat16, float, true>).
// Reduction tree read from torch's SASS: one CTA per row, 128 threads, 4 bf16 per load, thread t sums
// vectors t, t + 128, ... in order with fp32 FMA, shfl_down 16/8/4/2/1, then (w0 + w2) + (w1 + w3),
// sigma2 = sum / N, rstd = rsqrtf(sigma2 + eps), y = bf16(g * (rstd * x)).
// Launched as a PDL secondary: the weight load runs before griddepcontrol.wait.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {

namespace muse_spark {

constexpr int kRmsExactHidden = 4096;
constexpr int kRmsExactThreads = 128;
constexpr int kRmsExactVecs = kRmsExactHidden / 4 / kRmsExactThreads;

template <bool kUsePDL>
__launch_bounds__(kRmsExactThreads) __global__ void rms_norm_exact_kernel(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ Y, float eps) {
  using namespace device;

  __shared__ float warp_sum[4];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row = blockIdx.x;

  uint2 g[kRmsExactVecs], x[kRmsExactVecs];
  const uint2* wv = reinterpret_cast<const uint2*>(W);
#pragma unroll
  for (int k = 0; k < kRmsExactVecs; ++k)
    g[k] = __ldg(wv + tid + k * kRmsExactThreads);

  // The weight is a frozen parameter; only X comes from the upstream kernel.
  PDLWaitPrimary<kUsePDL>();

  const uint2* xr = reinterpret_cast<const uint2*>(X + static_cast<int64_t>(row) * kRmsExactHidden);
#pragma unroll
  for (int k = 0; k < kRmsExactVecs; ++k)
    x[k] = xr[tid + k * kRmsExactThreads];

  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < kRmsExactVecs; ++k) {
    const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&x[k]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v = __bfloat162float(e[i]);
      acc = fmaf(v, v, acc);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
  if (lane == 0) warp_sum[warp] = acc;
  __syncthreads();
  const float total = __fadd_rn(__fadd_rn(warp_sum[0], warp_sum[2]), __fadd_rn(warp_sum[1], warp_sum[3]));
  const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(kRmsExactHidden)), eps));

  uint2* yr = reinterpret_cast<uint2*>(Y + static_cast<int64_t>(row) * kRmsExactHidden);
#pragma unroll
  for (int k = 0; k < kRmsExactVecs; ++k) {
    const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&x[k]);
    const __nv_bfloat16* gm = reinterpret_cast<const __nv_bfloat16*>(&g[k]);
    uint2 o;
    __nv_bfloat16* oo = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      oo[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(gm[i]), __fmul_rn(rstd, __bfloat162float(e[i]))));
    yr[tid + k * kRmsExactThreads] = o;
  }
}

}  // namespace muse_spark

template <int kHidden, bool kUsePDL>
void muse_spark_rms_norm_exact(
    tvm::ffi::TensorView input,   // [M, kHidden] bf16, row-contiguous, 16-byte aligned
    tvm::ffi::TensorView weight,  // [kHidden] bf16, contiguous, 16-byte aligned
    tvm::ffi::TensorView out,     // [M, kHidden] bf16, row-contiguous, 16-byte aligned
    double eps) {
  using namespace host;
  static_assert(kHidden == muse_spark::kRmsExactHidden, "the reduction tree is only verified for hidden_size 4096");

  SymbolicSize M{"num_tokens"};
  SymbolicSize H{"hidden_size"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();

  TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(input);
  TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(out);
  TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(weight);

  const int num_rows = static_cast<int>(M.unwrap());
  const DLDevice device = device_.unwrap();
  RuntimeCheck(H.unwrap() == kHidden, "hidden_size ", H.unwrap(), " != compiled ", kHidden);
  RuntimeCheck(input.stride(0) == kHidden && input.stride(1) == 1, "input must be contiguous");
  RuntimeCheck(out.stride(0) == kHidden && out.stride(1) == 1, "out must be contiguous");
  RuntimeCheck(weight.stride(0) == 1, "weight must be contiguous");
  RuntimeCheck(
      (reinterpret_cast<uintptr_t>(input.data_ptr()) | reinterpret_cast<uintptr_t>(out.data_ptr()) |
       reinterpret_cast<uintptr_t>(weight.data_ptr())) %
              16 ==
          0,
      "input, out and weight must be 16-byte aligned");
  if (num_rows == 0) return;

  LaunchKernel(static_cast<unsigned>(num_rows), muse_spark::kRmsExactThreads, device)
      .enable_pdl(kUsePDL)(
          muse_spark::rms_norm_exact_kernel<kUsePDL>,
          static_cast<const __nv_bfloat16*>(input.data_ptr()),
          static_cast<const __nv_bfloat16*>(weight.data_ptr()),
          static_cast<__nv_bfloat16*>(out.data_ptr()),
          static_cast<float>(eps));
}

}  // namespace sglang
