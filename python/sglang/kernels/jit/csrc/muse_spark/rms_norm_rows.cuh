/**
 * \brief RMS norm of a few wide rows, each split over the CTAs of a cluster.
 *
 * input:  [M, H] bf16.
 * weight: [H] bf16, the effective norm weight.
 * output: [M, H] bf16, input * rsqrt(mean(input^2) + eps) * weight.
 *
 * The arithmetic of the one-CTA-per-row RMS norm (FP32 sum of squares, one
 * rsqrt, one rounding to bf16); only the order of the row's sum differs. Meant
 * for decode-sized launches, where one CTA per row leaves most SMs idle and the
 * kernel sits between two weight-streaming GEMMs: the weight is requested before
 * the PDL wait and the dependent is released at once.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

#include "norm_residual.cuh"

namespace sglang {

struct RmsNormRowsParams {
  const void* input;
  void* output;
  const void* __restrict__ weight;
  float eps;
};

template <int64_t kHidden, int kNumThreads, int kRowCtas, int kVec, bool kUsePDL>
__global__ void __launch_bounds__(kNumThreads)
    muse_spark_rms_norm_rows_kernel(const __grid_constant__ RmsNormRowsParams params) {
  using namespace device;
  using namespace device::norm_residual;

  constexpr int kPairs = kVec / 2;
  static_assert(kVec == 4 || kVec == 8);
  constexpr int kRowThreads = kNumThreads * kRowCtas;
  constexpr int kPacks = kHidden / (kRowThreads * kVec);
  static_assert(kHidden % (kRowThreads * kVec) == 0);

  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;

  const int rank = int(blockIdx.x) % kRowCtas;
  const int first = rank * kNumThreads + int(threadIdx.x);
  const int64_t base = int64_t(blockIdx.x / kRowCtas) * kHidden;
  const auto input = (const bf16_t*)(params.input) + base;
  const auto output = (bf16_t*)(params.output) + base;
  const auto weight = (const bf16_t*)(params.weight);

  __shared__ RowSum<kNumThreads, kRowCtas> sums[1];
  arm_row_sums(sums);

  // The dependent may launch now: its own PDL wait covers this kernel's writes.
  PDLTriggerSecondary<kUsePDL>();
  BF16Vec weight_v[kPacks];
#pragma unroll
  for (int p = 0; p < kPacks; ++p)
    weight_v[p].load(weight, first + p * kRowThreads);
  PDLWaitPrimary<kUsePDL>();

  fp32x2_t vals[kPacks][kPairs];
  float sum_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    BF16Vec input_v;
    input_v.load(input, first + p * kRowThreads);
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      const auto v = cast<fp32x2_t>(input_v[q]);
      vals[p][q] = v;
      sum_sq = fmaf(v.x, v.x, sum_sq);
      sum_sq = fmaf(v.y, v.y, sum_sq);
    }
  }

  // Every CTA of the cluster has armed its barrier (arm_row_sums) before a peer's sum arrives.
  if constexpr (kRowCtas > 1) ptx::cluster_wait();
  sum_sq = sums[0].reduce(sum_sq, rank);
  const float rstd = math::rsqrt(sum_sq / kHidden + params.eps);

#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    BF16Vec output_v;
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      const auto v = vals[p][q];
      const auto w = cast<fp32x2_t>(weight_v[p][q]);
      output_v[q] = cast<bf16x2_t>(fp32x2_t{v.x * rstd * w.x, v.y * rstd * w.y});
    }
    output_v.store(output, first + p * kRowThreads);
  }
}

template <int64_t kHidden, int kNumThreads, int kRowCtas, int kVec, bool kUsePDL>
struct MuseSparkRmsNormRows {
  static_assert(kRowCtas == 2 || kRowCtas == 4 || kRowCtas == 8, "portable cluster sizes");

  static void run(
      const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView output,
      double eps) {
    using namespace host;

    auto M = SymbolicSize{"num_rows"};
    auto H = SymbolicSize{"hidden_size"};
    auto device_ = SymbolicDevice{};
    H.set_value(kHidden);
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(input);
    TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(weight);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(output);

    const auto num_rows = int(M.unwrap());
    if (num_rows == 0) return;

    const auto params = RmsNormRowsParams{
        .input = input.data_ptr(),
        .output = output.data_ptr(),
        .weight = weight.data_ptr(),
        .eps = float(eps),
    };
    LaunchKernel(num_rows * kRowCtas, kNumThreads, device_.unwrap())
        .config({
            .use_pdl = kUsePDL,
            .cluster_dim = dim3(kRowCtas, 1, 1),
        })(muse_spark_rms_norm_rows_kernel<kHidden, kNumThreads, kRowCtas, kVec, kUsePDL>, params);
  }
};

}  // namespace sglang
