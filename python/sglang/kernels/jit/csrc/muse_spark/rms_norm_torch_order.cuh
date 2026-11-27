/**
 * \brief bf16 RMSNorm bit-identical to torch's fused CUDA `F.rms_norm`.
 *
 * Repeats `vectorized_layer_norm_kernel<BFloat16, float, rms_norm=true>` (aten/src/ATen/native/cuda/
 * layer_norm_kernel.cu, torch 2.14.1, 5c48869; F.rms_norm takes it for bf16 input with a bf16 or no weight, all
 * pointers 8-byte aligned, H % 4 == 0) operation for operation; only the loads differ: the row is read once, into
 * registers. input / output: [M, H] bf16, row-contiguous, 8-byte aligned; weight: [H] bf16 or absent.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

struct RMSNormTorchOrderParams {
  const bf16_t* __restrict__ input;   ///< [M, H]
  const bf16_t* __restrict__ weight;  ///< [H], null when the norm has no weight
  bf16_t* __restrict__ output;        ///< [M, H]
  float eps;                          ///< torch casts the double eps to float the same way
};

namespace device::rms_norm_torch_order {

inline constexpr uint32_t kNumThreads = 128;
inline constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;
inline constexpr uint32_t kChunk = 4;
using chunk_t = AlignedVector<bf16_t, kChunk>;
static_assert(kNumWarps == 4, "the cross-warp tree below is torch's tree for blockDim.y == 4");

}  // namespace device::rms_norm_torch_order

template <int64_t kHidden, bool kHasWeight, bool kUsePDL>
__global__ __launch_bounds__(device::rms_norm_torch_order::kNumThreads) void muse_spark_rms_norm_torch_order_kernel(
    const __grid_constant__ RMSNormTorchOrderParams params) {
  using namespace device;
  using namespace device::rms_norm_torch_order;
  static_assert(kHidden % (kNumThreads * kChunk) == 0, "H must be a multiple of 512");
  constexpr uint32_t kChunks = kHidden / (kNumThreads * kChunk);

  const uint32_t tid = threadIdx.x;
  const int64_t row_offset = static_cast<int64_t>(blockIdx.x) * kHidden;

  chunk_t gamma[kHasWeight ? kChunks : 1];
  if constexpr (kHasWeight) {
#pragma unroll
    for (uint32_t k = 0; k < kChunks; ++k) {
      gamma[k].load(params.weight, tid + k * kNumThreads);
    }
  }
  PDLWaitPrimary<kUsePDL>();

  chunk_t x[kChunks];
#pragma unroll
  for (uint32_t k = 0; k < kChunks; ++k) {
    x[k].load(params.input + row_offset, tid + k * kNumThreads);
  }

  float sum = 0.0f;
#pragma unroll
  for (uint32_t k = 0; k < kChunks; ++k) {
#pragma unroll
    for (uint32_t i = 0; i < kChunk; ++i) {
      const float v = cast<fp32_t>(x[k][i]);
      sum = __fmaf_rn(v, v, sum);
    }
  }
#pragma unroll
  for (uint32_t offset = kWarpThreads / 2; offset > 0; offset >>= 1) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
  }

  __shared__ float warp_sums[kNumWarps];
  __shared__ float rstd_shared;
  if (tid % kWarpThreads == 0) {
    warp_sums[tid / kWarpThreads] = sum;
  }
  __syncthreads();
  if (tid == 0) {
    const float total = __fadd_rn(__fadd_rn(warp_sums[0], warp_sums[2]), __fadd_rn(warp_sums[1], warp_sums[3]));
    const float mean_square = __fdiv_rn(total, static_cast<float>(kHidden));
    rstd_shared = math::rsqrt(__fadd_rn(mean_square, params.eps));
  }
  __syncthreads();
  const float rstd = rstd_shared;

#pragma unroll
  for (uint32_t k = 0; k < kChunks; ++k) {
    chunk_t y;
#pragma unroll
    for (uint32_t i = 0; i < kChunk; ++i) {
      float value = __fmul_rn(rstd, cast<fp32_t>(x[k][i]));
      if constexpr (kHasWeight) {
        value = __fmul_rn(cast<fp32_t>(gamma[k][i]), value);
      }
      y[i] = cast<bf16_t>(value);
    }
    y.store(params.output + row_offset, tid + k * kNumThreads);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHidden, bool kHasWeight, bool kUsePDL>
struct MuseSparkRMSNormTorchOrder {
  static void
  run(const tvm::ffi::TensorView input,
      const tvm::ffi::Optional<tvm::ffi::TensorView> weight,
      const tvm::ffi::TensorView output,
      double eps) {
    using namespace host;
    constexpr int64_t kAlign = device::rms_norm_torch_order::kChunk * sizeof(bf16_t);

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto device_ = SymbolicDevice{};
    H.set_value(kHidden);
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(kAlign).verify(input);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(kAlign).verify(output);
    RuntimeCheck(weight.has_value() == kHasWeight, "weight presence must match the kHasWeight instantiation");
    if constexpr (kHasWeight) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(kAlign).verify(weight.value());
    }

    const auto num_rows = M.unwrap();
    if (num_rows == 0) return;
    CHECK_HOST(num_rows <= INT32_MAX) << "one CTA per row: " << num_rows << " rows exceed the grid";

    const auto params = RMSNormTorchOrderParams{
        .input = static_cast<const bf16_t*>(input.data_ptr()),
        .weight = kHasWeight ? static_cast<const bf16_t*>(weight.value().data_ptr()) : nullptr,
        .output = static_cast<bf16_t*>(output.data_ptr()),
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(static_cast<uint32_t>(num_rows), device::rms_norm_torch_order::kNumThreads, device_.unwrap())
        .enable_pdl(kUsePDL)(muse_spark_rms_norm_torch_order_kernel<kHidden, kHasWeight, kUsePDL>, params);
  }
};

}  // namespace sglang
