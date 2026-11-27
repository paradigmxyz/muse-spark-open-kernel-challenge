#include "../elementwise/activation.cuh"

namespace sglang {

struct MarlinFilteredSwiGLUParams {
  const void* __restrict__ input;
  void* __restrict__ output;
  const int32_t* __restrict__ sorted_ids;
  const int32_t* __restrict__ counts;
  const int32_t* __restrict__ block_size;
  uint32_t routes;
  uint32_t sorted_capacity;
  uint32_t vectors_per_row;
};

constexpr uint32_t kMarlinSwiGLUThreads = 256;

__global__ void marlin_filtered_swiglu_kernel(const __grid_constant__ MarlinFilteredSwiGLUParams params) {
  using namespace device;
  using T = nv_bfloat16;
  constexpr uint32_t kVectorWidth = kMaxVecBytes / sizeof(T);
  using vec_t = AlignedVector<T, kVectorWidth>;

  const auto counts = __ldg(reinterpret_cast<const int2*>(params.counts));
  const int32_t block_size = __ldg(params.block_size);
  if ((block_size != 32 && block_size != 48 && block_size != 64) || counts.x < 0 ||
      static_cast<uint32_t>(counts.x) > params.sorted_capacity || counts.y < 0 ||
      counts.y > counts.x / block_size) {
    return;
  }
  const uint32_t first_active = counts.y * block_size;
  const uint32_t vectors = params.vectors_per_row;
  for (uint32_t pos = first_active + blockIdx.x; pos < static_cast<uint32_t>(counts.x); pos += gridDim.x) {
    // The aligned table contains each live route once. The padding sentinel
    // is outside the original slot range. Cache1 and cache2 use that range.
    const uint32_t row = __ldg(params.sorted_ids + pos);
    if (row >= params.routes) continue;
    for (uint32_t col = threadIdx.x; col < vectors; col += kMarlinSwiGLUThreads) {
      const uint64_t output_offset = static_cast<uint64_t>(row) * vectors + col;
      const uint64_t input_offset = output_offset + static_cast<uint64_t>(row) * vectors;
      const auto gate = load_as<vec_t>(params.input, input_offset);
      const auto up = load_as<vec_t>(params.input, input_offset + vectors);
      vec_t output;
#pragma unroll
      for (uint32_t lane = 0; lane < kVectorWidth; ++lane) {
        const float gate_f32 = cast<fp32_t>(gate[lane]);
        const float up_f32 = cast<fp32_t>(up[lane]);
        output[lane] = cast<T>(apply_activation_f32<ActivationKind::kSiLU>(gate_f32) * up_f32);
      }
      store_as<vec_t>(params.output, output, output_offset);
    }
  }
}

struct MarlinFilteredSwiGLU {
  static void run(
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView sorted_ids,
      tvm::ffi::TensorView counts,
      tvm::ffi::TensorView block_size,
      int32_t grid_blocks) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto routes = SymbolicSize{"routes"};
    auto gate_up = SymbolicSize{"gate_up"};
    auto hidden = SymbolicSize{"hidden"};
    auto sorted_capacity = SymbolicSize{"sorted_capacity"};
    TensorMatcher({routes, gate_up}).with_dtype<nv_bfloat16>().with_device(device).ensure_alignment(16).verify(input);
    TensorMatcher({routes, hidden}).with_dtype<nv_bfloat16>().with_device(device).ensure_alignment(16).verify(output);
    TensorMatcher({sorted_capacity}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).ensure_alignment(8).verify(counts);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(block_size);

    constexpr int64_t kVectorWidth = sglang::device::kMaxVecBytes / sizeof(nv_bfloat16);
    RuntimeCheck(routes.unwrap() > 0 && routes.unwrap() <= INT32_MAX &&
                     sorted_capacity.unwrap() >= routes.unwrap() && sorted_capacity.unwrap() <= INT32_MAX,
                 "Invalid Marlin route table capacity");
    RuntimeCheck(hidden.unwrap() > 0 && hidden.unwrap() <= INT32_MAX / 2 &&
                     hidden.unwrap() % kVectorWidth == 0 && gate_up.unwrap() == hidden.unwrap() * 2,
                 "Invalid Marlin SwiGLU dimensions");
    const auto input_ptr = reinterpret_cast<uintptr_t>(input.data_ptr());
    const auto output_ptr = reinterpret_cast<uintptr_t>(output.data_ptr());
    RuntimeCheck(input_ptr + input.numel() * sizeof(nv_bfloat16) <= output_ptr ||
                     output_ptr + output.numel() * sizeof(nv_bfloat16) <= input_ptr,
                 "Marlin SwiGLU expects disjoint input and output");
    RuntimeCheck(grid_blocks > 0, "Marlin SwiGLU requires a positive grid");

    const auto params = MarlinFilteredSwiGLUParams{
        .input = input.data_ptr(),
        .output = output.data_ptr(),
        .sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr()),
        .counts = static_cast<const int32_t*>(counts.data_ptr()),
        .block_size = static_cast<const int32_t*>(block_size.data_ptr()),
        .routes = static_cast<uint32_t>(routes.unwrap()),
        .sorted_capacity = static_cast<uint32_t>(sorted_capacity.unwrap()),
        .vectors_per_row = static_cast<uint32_t>(hidden.unwrap() / kVectorWidth),
    };
    LaunchKernel(dim3(grid_blocks), dim3(kMarlinSwiGLUThreads), device.unwrap())(marlin_filtered_swiglu_kernel, params);
  }
};

}  // namespace sglang
