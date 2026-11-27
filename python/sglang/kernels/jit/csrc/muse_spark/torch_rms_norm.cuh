// BF16 RMSNorm with the FP32 operation order of PyTorch's vectorized_layer_norm_kernel (128 threads a row,
// 4-element vectors), so the bits are F.rms_norm's. The weight is loaded before the PDL wait and the row once.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

namespace sglang {

struct TorchRmsNormParams {
  const void* x;
  const void* w;
  void* y;
  int n;  // 4-element vectors a row
  float eps;
};

// kIters: vectors a thread holds, for rows of up to 512 * kIters elements.
template <int kIters, bool kUsePDL>
__global__ void __launch_bounds__(128) torch_rms_norm_kernel(const __grid_constant__ TorchRmsNormParams p) {
  using vec_t = device::AlignedVector<bf16_t, 4>;
  const int t = threadIdx.x;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * p.n;
  vec_t w[kIters], x[kIters];
#pragma unroll
  for (int k = 0; k < kIters; ++k)
    if (p.w && t + k * 128 < p.n) w[k].load(p.w, t + k * 128);
  device::PDLWaitPrimary<kUsePDL>();
#pragma unroll
  for (int k = 0; k < kIters; ++k)
    if (t + k * 128 < p.n) x[k].load(p.x, row + t + k * 128);

  // Thread t adds the squares of vectors t, t + 128, ... from zero; a warp sums down by shuffles.
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < kIters; ++k) {
    if (t + k * 128 < p.n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float v = __bfloat162float(x[k][i]);
        sum = __fmaf_rn(v, v, sum);
      }
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));

  __shared__ float s[5];
  if (t % 32 == 0) s[t / 32] = sum;
  __syncthreads();
  if (t == 0) {  // the warps add as (0 + 2) + (1 + 3)
    const float total = __fadd_rn(__fadd_rn(s[0], s[2]), __fadd_rn(s[1], s[3]));
    s[4] = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(4 * p.n)), p.eps));
  }
  __syncthreads();
  const float rstd = s[4];

#pragma unroll
  for (int k = 0; k < kIters; ++k) {
    if (t + k * 128 < p.n) {
      vec_t y;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float v = __fmul_rn(rstd, __bfloat162float(x[k][i]));
        if (p.w) v = __fmul_rn(__bfloat162float(w[k][i]), v);
        y[i] = __float2bfloat16_rn(v);
      }
      y.store(p.y, row + t + k * 128);
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

template <int kIters, bool kUsePDL>
struct TorchRmsNorm {
  using TensorView = tvm::ffi::TensorView;

  static void run(TensorView x, TensorView y, tvm::ffi::Optional<TensorView> w, double eps) {
    using namespace host;
    auto M = SymbolicSize{"num_rows"};
    auto H = SymbolicSize{"hidden_size"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).verify(x).verify(y);
    if (w.has_value()) TensorMatcher({H}).with_dtype<bf16_t>().with_device(device).verify(w.value());
    const int n = static_cast<int>(H.unwrap() / 4);
    RuntimeCheck(H.unwrap() == 4 * n && n <= 128 * kIters, "unsupported row length");
    if (M.unwrap() == 0) return;
    const auto weight = w.has_value() ? w.value().data_ptr() : nullptr;
    const TorchRmsNormParams p{x.data_ptr(), weight, y.data_ptr(), n, static_cast<float>(eps)};
    LaunchKernel(static_cast<uint32_t>(M.unwrap()), 128, device.unwrap())
        .enable_pdl(kUsePDL)(torch_rms_norm_kernel<kIters, kUsePDL>, p);
  }
};

}  // namespace sglang
