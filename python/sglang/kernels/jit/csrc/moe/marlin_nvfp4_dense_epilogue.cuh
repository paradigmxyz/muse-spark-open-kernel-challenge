// Epilogues of the dense NVFP4 expert GEMMs (see marlin_nvfp4_dequant.cuh).
//
// A dense GEMM leaves bf16(x @ W.T) without the expert's global scale. Marlin
// multiplies that BF16 result by the BF16 global scale with __hmul2 in its
// epilogue; these kernels apply the same multiply while doing the next step:
//   * scaled_silu_and_mul: Marlin's GEMM1 epilogue, then SiLU-and-mul exactly
//     as the activation kernel computes it (its SiLU, its build flags), and
//   * scaled_scatter: Marlin's GEMM2 epilogue, written to the route slot.
// Rows are grouped by expert; row_experts gives each row's expert.

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>  // For LaunchKernel

#include <tvm/ffi/container/tensor.h>

#include "../elementwise/activation.cuh"  // For apply_activation_f32

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {

struct DenseEpilogueParams {
  const int4* __restrict__ input;            // [rows, in_vecs] (8 BF16 per int4)
  int4* __restrict__ out;                    // [*, out_vecs]
  const __nv_bfloat16* __restrict__ scales;  // [E] processed global scales
  const int32_t* __restrict__ row_experts;   // [rows]
  const int64_t* __restrict__ out_rows;      // [rows] destination rows (scatter)
  uint32_t rows;
  uint32_t out_vecs;  // int4 per output row
};

__device__ __forceinline__ int4 scale_vec(int4 v, __nv_bfloat162 s) {
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __hmul2(h[i], s);
  }
  return v;
}

__global__ void dense_scaled_silu_and_mul_kernel(const DenseEpilogueParams __grid_constant__ p) {
  const uint64_t total = uint64_t(p.rows) * p.out_vecs;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t r = i / p.out_vecs;
    const uint64_t c = i % p.out_vecs;
    const __nv_bfloat162 s = __bfloat162bfloat162(p.scales[p.row_experts[r]]);
    int4 gate = scale_vec(p.input[r * 2 * p.out_vecs + c], s);
    int4 up = scale_vec(p.input[r * 2 * p.out_vecs + p.out_vecs + c], s);
    const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(&gate);
    const __nv_bfloat16* u = reinterpret_cast<const __nv_bfloat16*>(&up);
    int4 res;
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o[j] = __float2bfloat16_rn(
          apply_activation_f32<ActivationKind::kSiLU>(__bfloat162float(g[j])) * __bfloat162float(u[j]));
    }
    p.out[i] = res;
  }
}

__global__ void dense_scaled_scatter_kernel(const DenseEpilogueParams __grid_constant__ p) {
  const uint64_t total = uint64_t(p.rows) * p.out_vecs;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t r = i / p.out_vecs;
    const uint64_t c = i % p.out_vecs;
    const __nv_bfloat162 s = __bfloat162bfloat162(p.scales[p.row_experts[r]]);
    p.out[uint64_t(p.out_rows[r]) * p.out_vecs + c] = scale_vec(p.input[i], s);
  }
}

struct DenseEpilogueKernel {
  static uint32_t grid_for(uint64_t total) {
    const uint64_t blocks = (total + 255) / 256;
    return static_cast<uint32_t>(blocks < 16384 ? blocks : 16384);
  }

  // out[r] = silu(bf16(gate_r * s_e)) * bf16(up_r * s_e), input rows [gate | up].
  static void scaled_silu_and_mul(
      const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView scales,
      const tvm::ffi::TensorView row_experts) {
    using namespace host;
    auto R_ = SymbolicSize{"rows"};
    auto I_ = SymbolicSize{"intermediate"};
    auto E_ = SymbolicSize{"num_experts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({R_, I_}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({R_, 2 * I_.unwrap()}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(scales);
    TensorMatcher({R_}).with_dtype<int32_t>().with_device(device).verify(row_experts);
    RuntimeCheck(I_.unwrap() % 8 == 0, "dense_scaled_silu_and_mul: width % 8 != 0");
    const auto params = DenseEpilogueParams{
        .input = static_cast<const int4*>(input.data_ptr()),
        .out = static_cast<int4*>(out.data_ptr()),
        .scales = static_cast<const __nv_bfloat16*>(scales.data_ptr()),
        .row_experts = static_cast<const int32_t*>(row_experts.data_ptr()),
        .out_rows = nullptr,
        .rows = static_cast<uint32_t>(R_.unwrap()),
        .out_vecs = static_cast<uint32_t>(I_.unwrap() / 8),
    };
    const uint64_t total = uint64_t(params.rows) * params.out_vecs;
    if (total == 0) return;
    LaunchKernel(dim3(grid_for(total)), dim3(256), device.unwrap())(dense_scaled_silu_and_mul_kernel, params);
  }

  // out[out_rows[r]] = bf16(input_r * s_e).
  static void scaled_scatter(
      const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView scales,
      const tvm::ffi::TensorView row_experts,
      const tvm::ffi::TensorView out_rows) {
    using namespace host;
    auto R_ = SymbolicSize{"rows"};
    auto N_ = SymbolicSize{"out_rows_total"};
    auto H_ = SymbolicSize{"hidden"};
    auto E_ = SymbolicSize{"num_experts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({R_, H_}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({N_, H_}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(scales);
    TensorMatcher({R_}).with_dtype<int32_t>().with_device(device).verify(row_experts);
    TensorMatcher({R_}).with_dtype<int64_t>().with_device(device).verify(out_rows);
    RuntimeCheck(H_.unwrap() % 8 == 0, "dense_scaled_scatter: width % 8 != 0");
    const auto params = DenseEpilogueParams{
        .input = static_cast<const int4*>(input.data_ptr()),
        .out = static_cast<int4*>(out.data_ptr()),
        .scales = static_cast<const __nv_bfloat16*>(scales.data_ptr()),
        .row_experts = static_cast<const int32_t*>(row_experts.data_ptr()),
        .out_rows = static_cast<const int64_t*>(out_rows.data_ptr()),
        .rows = static_cast<uint32_t>(R_.unwrap()),
        .out_vecs = static_cast<uint32_t>(H_.unwrap() / 8),
    };
    const uint64_t total = uint64_t(params.rows) * params.out_vecs;
    if (total == 0) return;
    LaunchKernel(dim3(grid_for(total)), dim3(256), device.unwrap())(dense_scaled_scatter_kernel, params);
  }
};

}  // namespace sglang
