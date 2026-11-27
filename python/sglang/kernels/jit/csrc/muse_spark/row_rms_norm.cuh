/**
 * \brief Row RMSNorm for the MuseSpark pre-expert norm: y = bf16(w * (rstd * x)), one CTA per row.
 *
 * x / y: [M, H] bf16, w: [H] bf16. Arithmetic is ATen's vectorized_layer_norm_kernel<BFloat16, float,
 * rms_norm=true> (torch 2.14.1 aten/src/ATen/native/cuda/layer_norm_kernel.cu), op for op:
 *   - 128 threads (ATen block (32, 4): thrx = threadIdx.x + 32 * threadIdx.y), 4-element vectors;
 *     thread t sums vectors t, t + 128, ... in order, elements 0..3 of each, sigma2 += v * v;
 *   - warp tree: sigma2 += shfl_down(sigma2, 16, 8, 4, 2, 1);
 *   - CTA tree: (w0 + w2) + (w1 + w3); var = sigma2 / H; rstd = rsqrtf(var + eps);
 *   - out = w * (rstd * x) in fp32, rounded to bf16 (RN).
 * kFma selects sigma2 = fma(v, v, sigma2) (nvcc's default contraction of ATen's `sigma2 + val * val`) or a
 * separate mul + add; the caller picks the one that is bitwise to the ATen kernel of the installed torch.
 * It is faster because H is a compile-time constant (every load is issued up front), the row stays in registers
 * (ATen reads it twice), the weight loads ahead of the PDL wait, and there is one CTA barrier instead of three.
 */
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
namespace sglang {
namespace device::row_rms_norm {
inline constexpr int kThreads = 128;
inline constexpr int kVec = 4;
struct alignas(8) Bf16x4 {
bf16_t v[kVec];
};
}
template <int64_t kHidden, bool kFma, bool kUsePDL>
__global__ void __launch_bounds__(device::row_rms_norm::kThreads)
muse_spark_row_rms_norm_kernel(const bf16_t* __restrict__ x, const bf16_t* __restrict__ w,
bf16_t* __restrict__ y, const float eps) {
using namespace device::row_rms_norm;
constexpr int kPer = static_cast<int>(kHidden / (kThreads * kVec));
static_assert(kHidden % (kThreads * kVec) == 0);
static_assert(kThreads == 128, "the CTA tree below is ATen's for blockDim.y == 4");
const int t = threadIdx.x;
const int lane = t & 31;
const int warp = t >> 5;
const auto xr = reinterpret_cast<const Bf16x4*>(x + static_cast<int64_t>(blockIdx.x) * kHidden);
const auto wr = reinterpret_cast<const Bf16x4*>(w);
const auto yr = reinterpret_cast<Bf16x4*>(y + static_cast<int64_t>(blockIdx.x) * kHidden);
Bf16x4 wv[kPer];
#pragma unroll
for (int p = 0; p < kPer; ++p) wv[p] = wr[t + p * kThreads];
device::PDLWaitPrimary<kUsePDL>();
Bf16x4 xv[kPer];
#pragma unroll
for (int p = 0; p < kPer; ++p) xv[p] = xr[t + p * kThreads];
float s = 0.0f;
#pragma unroll
for (int p = 0; p < kPer; ++p) {
#pragma unroll
for (int i = 0; i < kVec; ++i) {
const float v = __bfloat162float(xv[p].v[i]);
if constexpr (kFma) {
s = __fmaf_rn(v, v, s);
} else {
s = __fadd_rn(s, __fmul_rn(v, v));
}
}
}
#pragma unroll
for (int off = 16; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, off));
__shared__ float part[4];
if (lane == 0) part[warp] = s;
__syncthreads();
const float sigma2 = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(sigma2, static_cast<float>(kHidden)), eps));
#pragma unroll
for (int p = 0; p < kPer; ++p) {
Bf16x4 o;
#pragma unroll
for (int i = 0; i < kVec; ++i) {
const float xf = __bfloat162float(xv[p].v[i]);
const float wf = __bfloat162float(wv[p].v[i]);
o.v[i] = __float2bfloat16_rn(__fmul_rn(wf, __fmul_rn(rstd, xf)));
}
yr[t + p * kThreads] = o;
}
device::PDLTriggerSecondary<kUsePDL>();
}
template <int64_t kHidden, bool kFma, bool kUsePDL>
struct MuseSparkRowRmsNorm {
static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView weight, const tvm::ffi::TensorView out,
double eps) {
using namespace host;
auto M = SymbolicSize{"num_tokens"};
auto H = SymbolicSize{"hidden_size"};
auto device_ = SymbolicDevice{};
H.set_value(kHidden);
device_.set_options<kDLCUDA>();
TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(x);
TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(out);
TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(weight);
const auto num_rows = static_cast<int>(M.unwrap());
if (num_rows == 0) return;
LaunchKernel(num_rows, device::row_rms_norm::kThreads, device_.unwrap())
.config({.use_pdl = kUsePDL})(
muse_spark_row_rms_norm_kernel<kHidden, kFma, kUsePDL>,
static_cast<const bf16_t*>(x.data_ptr()),
static_cast<const bf16_t*>(weight.data_ptr()),
static_cast<bf16_t*>(out.data_ptr()),
static_cast<float>(eps));
}
};
}
