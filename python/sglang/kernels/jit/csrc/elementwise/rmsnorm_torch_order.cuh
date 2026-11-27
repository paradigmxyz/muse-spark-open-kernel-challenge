#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

// Matches torch's vectorized_layer_norm_kernel geometry; reduction order depends on it.
inline constexpr uint32_t kTorchNormVec = 4;
inline constexpr uint32_t kTorchNormWarps = 4;
inline constexpr uint32_t kTorchNormThreads = kTorchNormWarps * device::kWarpThreads;

struct RMSNormTorchOrderParams {
  const void* __restrict__ input;
  const void* __restrict__ weight;
  void* __restrict__ output;
  int64_t input_stride;
  int64_t output_stride;
  float eps;
};

/**
 * \brief RMS norm matching torch.nn.functional.rms_norm's vectorized CUDA path bit-exactly.
 *        Weight is loaded before PDL wait since it is not producer-dependent.
 *
 * \tparam T          Element type
 * \tparam kDim       Row length; multiple of 4
 * \tparam kHasWeight Whether weight is applied
 * \tparam kUsePDL    Whether to use programmatic dependent launch
 */
template <typename T, int64_t kDim, bool kHasWeight, bool kUsePDL>
__global__ __launch_bounds__(kTorchNormThreads) void rmsnorm_torch_order_kernel(
    const RMSNormTorchOrderParams __grid_constant__ params) {
  using namespace device;
  using vec_t = AlignedVector<T, kTorchNormVec>;
  static_assert(kDim % kTorchNormVec == 0);
  constexpr uint32_t kNumVecs = kDim / kTorchNormVec;
  constexpr uint32_t kVecsPerThread = (kNumVecs + kTorchNormThreads - 1) / kTorchNormThreads;

  __shared__ float warp_sums[kTorchNormWarps];
  __shared__ float row_rstd;

  const uint32_t tid = threadIdx.x;
  const auto input = pointer::offset<T>(params.input, blockIdx.x * params.input_stride);
  const auto output = pointer::offset<T>(params.output, blockIdx.x * params.output_stride);

  vec_t weight[kHasWeight ? kVecsPerThread : 1];
  if constexpr (kHasWeight) {
#pragma unroll
    for (uint32_t j = 0; j < kVecsPerThread; ++j) {
      const uint32_t idx = tid + j * kTorchNormThreads;
      if (idx < kNumVecs) weight[j].load(params.weight, idx);
    }
  }

  PDLWaitPrimary<kUsePDL>();

  vec_t x[kVecsPerThread];
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    const uint32_t idx = tid + j * kTorchNormThreads;
    if (idx < kNumVecs) x[j].load(input, idx);
  }

  float sum_sq = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    if (tid + j * kTorchNormThreads < kNumVecs) {
#pragma unroll
      for (uint32_t i = 0; i < kTorchNormVec; ++i) {
        const float v = cast<fp32_t>(x[j][i]);
        sum_sq = __fmaf_rn(v, v, sum_sq);
      }
    }
  }
  // torch's shfl_down tree; xor butterfly gives a different rounding order.
#pragma unroll
  for (uint32_t offset = kWarpThreads / 2; offset > 0; offset /= 2) {
    sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffffu, sum_sq, offset));
  }
  const uint32_t warp_id = tid / kWarpThreads;
  if (tid % kWarpThreads == 0) warp_sums[warp_id] = sum_sq;
  __syncthreads();
  if (tid == 0) {
    static_assert(kTorchNormWarps == 4);
    const float total = __fadd_rn(__fadd_rn(warp_sums[0], warp_sums[2]), __fadd_rn(warp_sums[1], warp_sums[3]));
    row_rstd = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(kDim)), params.eps));
  }
  __syncthreads();
  const float rstd = row_rstd;

#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    const uint32_t idx = tid + j * kTorchNormThreads;
    if (idx < kNumVecs) {
      vec_t out;
#pragma unroll
      for (uint32_t i = 0; i < kTorchNormVec; ++i) {
        float y = __fmul_rn(rstd, cast<fp32_t>(x[j][i]));
        if constexpr (kHasWeight) y = __fmul_rn(cast<fp32_t>(weight[j][i]), y);
        out[i] = cast<T>(y);
      }
      out.store(output, idx);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <typename T, int64_t kDim, bool kHasWeight, bool kUsePDL>
struct RMSNormTorchOrderKernel {
  static constexpr auto kernel = rmsnorm_torch_order_kernel<T, kDim, kHasWeight, kUsePDL>;

  static void
  run(const tvm::ffi::TensorView input,
      const tvm::ffi::Optional<tvm::ffi::TensorView> weight,
      const tvm::ffi::TensorView output,
      float eps) {
    using namespace host;
    constexpr int64_t kAlign = kTorchNormVec * sizeof(T);
    auto N = SymbolicSize{"num_rows"};
    auto SI = SymbolicSize{"input_stride"};
    auto SO = SymbolicSize{"output_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({N, kDim})  //
        .with_strides({SI, 1})
        .with_dtype<T>()
        .with_device(device)
        .ensure_alignment(kAlign)
        .verify(input);
    TensorMatcher({N, kDim})  //
        .with_strides({SO, 1})
        .with_dtype<T>()
        .with_device(device)
        .ensure_alignment(kAlign)
        .verify(output);
    const void* weight_ptr = nullptr;
    if constexpr (kHasWeight) {
      CHECK_HOST(weight.has_value()) << "rmsnorm_torch_order: weight is required";
      TensorMatcher({kDim}).with_dtype<T>().with_device(device).ensure_alignment(kAlign).verify(weight.value());
      weight_ptr = weight.value().data_ptr();
    } else {
      CHECK_HOST(!weight.has_value()) << "rmsnorm_torch_order: built without a weight";
    }

    const auto num_rows = static_cast<uint32_t>(N.unwrap());
    if (num_rows == 0) return;
    const auto params = RMSNormTorchOrderParams{
        .input = input.data_ptr(),
        .weight = weight_ptr,
        .output = output.data_ptr(),
        .input_stride = SI.unwrap(),
        .output_stride = SO.unwrap(),
        .eps = eps,
    };
    LaunchKernel(num_rows, kTorchNormThreads, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
