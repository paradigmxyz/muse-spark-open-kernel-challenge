#pragma once
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
namespace sglang {
__global__ void __launch_bounds__(256) fa3_gather_kv_kernel(const uint4* __restrict__ k, const uint4* __restrict__ v, uint4* __restrict__ ko,
  uint4* __restrict__ vo, const int32_t* __restrict__ locs, int64_t stride16, int rows) {
	const int c = threadIdx.x & 7, r0 = blockIdx.x * 128 + (threadIdx.x >> 3);
	uint4 a[4], b[4];
#pragma unroll
	for (int i = 0; i < 4; ++i)
		if (r0 + 32 * i < rows) {
			const int64_t s = locs[r0 + 32 * i] * stride16 + c;
			a[i] = __ldg(k + s);
			b[i] = __ldg(v + s);
		}
#pragma unroll
	for (int i = 0; i < 4; ++i)
		if (r0 + 32 * i < rows) {
			ko[int64_t{r0 + 32 * i} * 8 + c] = a[i];
			vo[int64_t{r0 + 32 * i} * 8 + c] = b[i];
		}
}
void fa3_gather_kv_rows(
  tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView locs, tvm::ffi::TensorView ko, tvm::ffi::TensorView vo, int64_t stride16) {
	const int rows = static_cast<int>(locs.size(0));
	if (rows > 0)
		host::LaunchKernel(dim3((rows + 127) / 128), dim3(256), k.device())(fa3_gather_kv_kernel, static_cast<const uint4*>(k.data_ptr()),
		  static_cast<const uint4*>(v.data_ptr()), static_cast<uint4*>(ko.data_ptr()), static_cast<uint4*>(vo.data_ptr()),
		  static_cast<const int32_t*>(locs.data_ptr()), stride16, rows);
}
}  // namespace sglang
