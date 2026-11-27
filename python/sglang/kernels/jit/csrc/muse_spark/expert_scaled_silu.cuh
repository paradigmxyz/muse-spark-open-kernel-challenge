#include "../elementwise/activation.cuh"
#include <algorithm>

namespace sglang {
namespace muse_expert_scaled_silu {

using namespace device;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kVecSize = kMaxVecBytes / sizeof(bf16_t);
using Vec = AlignedVector<bf16_t, kVecSize>;

struct Params {
  const bf16_t* gate_up;
  bf16_t* output;
  const int32_t* row_keys;
  const int32_t* offsets;
  const bf16_t* scales;
  uint32_t slots;
  uint32_t slot_span;
  uint32_t row_vecs;
};

SGL_DEVICE float scale_and_round(bf16_t x, float scale) {
  const float value = cast<float>(x);
  // The separate BF16 scale multiply preserves subnormals. The existing SiLU
  // fast-math options below must not change this preceding rounding boundary.
#if defined(__CUDA_ARCH__)
  float product;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(product) : "f"(value), "f"(scale));
#else
  const float product = value * scale;
#endif
  return cast<float>(cast<bf16_t>(product));
}

__global__ __launch_bounds__(kThreads) void run_kernel(const __grid_constant__ Params params) {
  for (uint32_t row = params.offsets[0] + blockIdx.x; row < params.slots; row += gridDim.x) {
    const uint32_t expert = params.row_keys[row] / params.slot_span - 1;
    const float scale = cast<float>(params.scales[expert]);
    const uint32_t input_base = row * 2 * params.row_vecs;
    const uint32_t output_base = row * params.row_vecs;
    for (uint32_t i = threadIdx.x; i < params.row_vecs; i += blockDim.x) {
      const auto gate = load_as<Vec>(params.gate_up, input_base + i);
      const auto up = load_as<Vec>(params.gate_up, input_base + params.row_vecs + i);
      Vec output;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const float gate_f32 = scale_and_round(gate[j], scale);
        const float up_f32 = scale_and_round(up[j], scale);
        output[j] = cast<bf16_t>(apply_activation_f32<ActivationKind::kSiLU>(gate_f32) * up_f32);
      }
      store_as<Vec>(params.output, output, output_base + i);
    }
  }
}

}  // namespace muse_expert_scaled_silu

struct MuseExpertScaledSilu {
  static void run(
      tvm::ffi::TensorView gate_up,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView row_keys,
      tvm::ffi::TensorView offsets,
      tvm::ffi::TensorView scales,
      int64_t slot_span) {
    using namespace host;
    using namespace muse_expert_scaled_silu;
    auto rows = SymbolicSize{"routes"};
    auto width = SymbolicSize{"width"};
    auto double_width = SymbolicSize{"double_width"};
    auto experts = SymbolicSize{"experts"};
    auto offsets_size = SymbolicSize{"offsets_size"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({rows, double_width}).with_dtype<bf16_t>().with_device(dev).verify(gate_up);
    TensorMatcher({rows, width}).with_dtype<bf16_t>().with_device(dev).verify(output);
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(dev).verify(row_keys);
    TensorMatcher({offsets_size}).with_dtype<int32_t>().with_device(dev).verify(offsets);
    TensorMatcher({experts}).with_dtype<bf16_t>().with_device(dev).verify(scales);
    RuntimeCheck(2 * width.unwrap() == double_width.unwrap(), "invalid gate/up width");
    RuntimeCheck(width.unwrap() % kVecSize == 0, "activation width must be vector aligned");
    RuntimeCheck(offsets_size.unwrap() == experts.unwrap() + 1, "invalid grouped offsets shape");
    RuntimeCheck(0 < rows.unwrap() && rows.unwrap() <= slot_span, "invalid route count");
    RuntimeCheck(slot_span <= 2048 && (slot_span & (slot_span - 1)) == 0, "invalid slot key span");
    const auto num_rows = static_cast<uint32_t>(rows.unwrap());
    const Params params{
        .gate_up = static_cast<const bf16_t*>(gate_up.data_ptr()),
        .output = static_cast<bf16_t*>(output.data_ptr()),
        .row_keys = static_cast<const int32_t*>(row_keys.data_ptr()),
        .offsets = static_cast<const int32_t*>(offsets.data_ptr()),
        .scales = static_cast<const bf16_t*>(scales.data_ptr()),
        .slots = num_rows,
        .slot_span = static_cast<uint32_t>(slot_span),
        .row_vecs = static_cast<uint32_t>(width.unwrap() / kVecSize),
    };
    LaunchKernel(std::min(num_rows, 128u), kThreads, dev.unwrap())(run_kernel, params);
  }
};

}  // namespace sglang
