// RMSNorm of decode-sized BF16 rows with PDL, bitwise equal to torch F.rms_norm (CUDA
// vectorized_layer_norm_kernel<BFloat16, float, rms_norm>): 128 threads per row, 4-element vectors,
// thread t sums x * x (fma) over vectors t, t + 128, ...; shuffle-down warp tree; warps (0 + 2) + (1 + 3);
// rstd = rsqrtf(sum / N + eps); y = bf16(float(w) * (rstd * float(x))). x is read once, after
// griddepcontrol.wait, with coherent loads; only the weight is read before it.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

namespace sglang {

template <int kN, bool kUsePDL>
__global__ void __launch_bounds__(128) muse_rms_norm_rows_kernel(const bf16_t* x, const bf16_t* w, bf16_t* y, float eps) {
  constexpr int kPer = kN / 512;  // 4-element vectors per thread
  __shared__ float part[4];
  const int t = threadIdx.x;
  uint2 wv[kPer], xv[kPer];
#pragma unroll
  for (int k = 0; k < kPer; ++k) wv[k] = *reinterpret_cast<const uint2*>(w + (t + 128 * k) * 4);
  device::PDLWaitPrimary<kUsePDL>();
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kN;
#pragma unroll
  for (int k = 0; k < kPer; ++k) xv[k] = __ldca(reinterpret_cast<const uint2*>(x + row + (t + 128 * k) * 4));
  float s = 0.0f;
#pragma unroll
  for (int k = 0; k < kPer; ++k)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&xv[k])[i]);
      s = fmaf(v, v, s);
    }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
  if ((t & 31) == 0) part[t >> 5] = s;
  __syncthreads();
  const float rstd = rsqrtf(((part[0] + part[2]) + (part[1] + part[3])) / static_cast<float>(kN) + eps);
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&xv[k]);
    const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(&wv[k]);
    __nv_bfloat16 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = __float2bfloat16_rn(__bfloat162float(g[i]) * (rstd * __bfloat162float(e[i])));
    *reinterpret_cast<uint2*>(y + row + (t + 128 * k) * 4) = *reinterpret_cast<const uint2*>(o);
  }
}

template <int kN, bool kUsePDL>
struct MuseRmsNormRows {
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView y, double eps) {
    using namespace host;
    auto M = SymbolicSize{"rows"};
    auto N = SymbolicSize{"n"};
    N.set_value(kN);
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device_).verify(x).verify(y);
    TensorMatcher({N}).with_dtype<bf16_t>().with_device(device_).verify(w);
    if (M.unwrap() == 0) return;
    LaunchKernel(dim3(static_cast<unsigned>(M.unwrap())), 128, device_.unwrap())
        .enable_pdl(kUsePDL)(
            muse_rms_norm_rows_kernel<kN, kUsePDL>,
            static_cast<const bf16_t*>(x.data_ptr()),
            static_cast<const bf16_t*>(w.data_ptr()),
            static_cast<bf16_t*>(y.data_ptr()),
            static_cast<float>(eps));
  }
};

}  // namespace sglang
