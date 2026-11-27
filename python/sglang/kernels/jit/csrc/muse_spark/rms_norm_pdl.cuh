/**
 * \brief bf16 RMSNorm with a bf16 weight, bitwise F.rms_norm on CUDA, launched with PDL.
 *
 * Reproduces torch's vectorized_layer_norm_kernel<bf16, float, rms_norm=true> arithmetic:
 * a (32, 4) block per row, 4-wide vectors strided by 128 threads, sum += x*x as FFMA,
 * a shuffle-down warp tree, then the (4 -> 2 -> 1) shared-memory warp tree,
 * sigma2 / N (div.rn), rsqrtf(sigma2 + eps), y = bf16(w * (rstd * x)).
 * One pass: the row stays in registers between the reduction and the output.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace muse_rms_norm_pdl {

constexpr int kThreads = 128;  // torch: dim3(C10_WARP_SIZE, num_threads() / C10_WARP_SIZE) = (32, 4)
constexpr int kVec = 4;        // torch layer_norm_kernel.cu vec_size

template <int64_t kN, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void rms_norm_kernel(
    const bf16_t* __restrict__ x, const bf16_t* __restrict__ w, bf16_t* __restrict__ y, float eps) {
  using namespace device;
  constexpr int kIters = kN / (kVec * kThreads);
  static_assert(kN % (kVec * kThreads) == 0, "whole 4-wide vectors per thread");
  __shared__ float partial[2];
  __shared__ float sigma2_sh;
  const int t = threadIdx.x;
  const int lane = t % 32;
  const int warp = t / 32;
  const int64_t row = blockIdx.x;

  uint2 wv[kIters];
#pragma unroll
  for (int i = 0; i < kIters; ++i)
    wv[i] = reinterpret_cast<const uint2*>(w)[t + i * kThreads];
  // x is the previous kernel's output: no read of it above the wait.
  PDLWaitPrimary<kUsePDL>();
  uint2 xv[kIters];
#pragma unroll
  for (int i = 0; i < kIters; ++i)
    xv[i] = reinterpret_cast<const uint2*>(x + row * kN)[t + i * kThreads];

  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < kIters; ++i) {
    const bf16_t* v = reinterpret_cast<const bf16_t*>(&xv[i]);
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      const float f = static_cast<float>(v[j]);
      s = __fmaf_rn(f, f, s);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, off));
  // torch's inter-warp tree: warps 2, 3 fold into 0, 1, then warp 1 into warp 0.
  if (lane == 0 && warp >= 2) partial[warp - 2] = s;
  __syncthreads();
  if (lane == 0 && warp < 2) s = __fadd_rn(s, partial[warp]);
  __syncthreads();
  if (lane == 0 && warp == 1) partial[0] = s;
  __syncthreads();
  if (t == 0) sigma2_sh = __fdiv_rn(__fadd_rn(s, partial[0]), static_cast<float>(kN));
  __syncthreads();
  const float rstd = rsqrtf(__fadd_rn(sigma2_sh, eps));

#pragma unroll
  for (int i = 0; i < kIters; ++i) {
    const bf16_t* v = reinterpret_cast<const bf16_t*>(&xv[i]);
    const bf16_t* g = reinterpret_cast<const bf16_t*>(&wv[i]);
    bf16_t o[kVec];
#pragma unroll
    for (int j = 0; j < kVec; ++j)
      o[j] = static_cast<bf16_t>(__fmul_rn(static_cast<float>(g[j]), __fmul_rn(rstd, static_cast<float>(v[j]))));
    reinterpret_cast<uint2*>(y + row * kN)[t + i * kThreads] = *reinterpret_cast<const uint2*>(o);
  }
  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace muse_rms_norm_pdl

template <int64_t kN, bool kUsePDL>
struct MuseRmsNormPdl {
  static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView y, double eps) {
    using namespace host;
    SymbolicSize M{"num_tokens"};
    SymbolicDevice device_;
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, kN}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({M, kN}).with_dtype<bf16_t>().with_device(device_).verify(y);
    TensorMatcher({kN}).with_dtype<bf16_t>().with_device(device_).verify(w);
    RuntimeCheck(x.stride(0) == kN && y.stride(0) == kN && x.stride(1) == 1 && y.stride(1) == 1 && w.stride(0) == 1,
                 "rms_norm_pdl needs contiguous rows");
    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    if (num_tokens == 0) return;
    LaunchKernel(num_tokens, muse_rms_norm_pdl::kThreads, device_.unwrap())
        .enable_pdl(kUsePDL)(
            muse_rms_norm_pdl::rms_norm_kernel<kN, kUsePDL>,
            static_cast<const bf16_t*>(x.data_ptr()),
            static_cast<const bf16_t*>(w.data_ptr()),
            static_cast<bf16_t*>(y.data_ptr()),
            static_cast<float>(eps));
  }
};

}  // namespace sglang
