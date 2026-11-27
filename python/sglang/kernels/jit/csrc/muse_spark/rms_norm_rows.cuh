/**
 * \brief Row-wise BF16 RMSNorm for Muse Spark decode rows on Hopper: y = w * (rsqrt(mean(x^2) + eps) * x).
 *
 * x, y: [M, kHidden] bf16, contiguous.  w: [kHidden] bf16.
 *
 * The arithmetic and its order are torch's vectorized rms_norm forward for bf16 at a 4 x 32 block:
 * thread t of 128 owns the 4-element vectors t, t + 128, ...; it sums v * v in fp32 over them in order,
 * then a warp shuffle-down tree, then the 4 warps as (0 + 2, 1 + 3), then 0 + 1; sigma2 / N, rsqrtf of
 * sigma2 + eps, and w * (rstd * x) rounded to bf16. What differs: x stays in registers for the second
 * pass, and the weight is loaded before the PDL wait.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct MuseRmsNormRowsParams {
  const bf16_t* __restrict__ x;
  const bf16_t* __restrict__ w;
  bf16_t* __restrict__ y;
  float eps;
};

template <int kHidden, bool kUsePDL>
__global__ void __launch_bounds__(128) muse_rms_norm_rows_kernel(const __grid_constant__ MuseRmsNormRowsParams p) {
  using namespace device;
  constexpr int kThreads = 128;
  constexpr int kVec = 4;
  constexpr int kPer = kHidden / (kThreads * kVec);
  static_assert(kHidden % (kThreads * kVec) == 0);
  struct alignas(8) Vec4 {
    bf16_t v[kVec];
  };

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int64_t row = blockIdx.x;
  __shared__ float buf[2];
  __shared__ float stat;

  const Vec4* w_vec = reinterpret_cast<const Vec4*>(p.w);
  Vec4 wv[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    wv[j] = w_vec[tid + j * kThreads];

  PDLWaitPrimary<kUsePDL>();

  const Vec4* x_vec = reinterpret_cast<const Vec4*>(p.x + row * kHidden);
  Vec4 xv[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    xv[j] = x_vec[tid + j * kThreads];

  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float v = __bfloat162float(xv[j].v[i]);
      s = __fmaf_rn(v, v, s);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, off));

  if (lane == 0 && warp >= 2) buf[warp - 2] = s;
  __syncthreads();
  if (lane == 0 && warp < 2) s = __fadd_rn(s, buf[warp]);
  __syncthreads();
  if (lane == 0 && warp == 1) buf[0] = s;
  __syncthreads();
  if (lane == 0 && warp == 0) stat = __fdiv_rn(__fadd_rn(s, buf[0]), static_cast<float>(kHidden));
  __syncthreads();
  const float rstd = rsqrtf(__fadd_rn(stat, p.eps));

  Vec4* y_vec = reinterpret_cast<Vec4*>(p.y + row * kHidden);
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    Vec4 o;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float xf = __bfloat162float(xv[j].v[i]);
      o.v[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(wv[j].v[i]), __fmul_rn(rstd, xf)));
    }
    y_vec[tid + j * kThreads] = o;
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int kHidden, bool kUsePDL>
struct MuseRmsNormRows {
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView y, double eps) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    H.set_value(kHidden);
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(w);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(y);

    const auto rows = static_cast<unsigned>(M.unwrap());
    RuntimeCheck(rows >= 1, "num_tokens must be at least 1");
    const auto params = MuseRmsNormRowsParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .w = static_cast<const bf16_t*>(w.data_ptr()),
        .y = static_cast<bf16_t*>(y.data_ptr()),
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(dim3(rows), 128, device_.unwrap())
        .enable_pdl(kUsePDL)(muse_rms_norm_rows_kernel<kHidden, kUsePDL>, params);
  }
};

}  // namespace sglang
