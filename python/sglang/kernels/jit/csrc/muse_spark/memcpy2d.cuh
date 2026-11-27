#pragma once

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

namespace sglang {

// Copy-engine 2D copy on the current stream (no SMs, so it runs beside a persistent kernel): `height` rows of `width`
// bytes from src (row pitch spitch) to dst + dst_offset (row pitch dpitch). src may be a peer's symmetric buffer.
inline void muse_memcpy2d_run(tvm::ffi::TensorView dst, int64_t dst_offset, int64_t dpitch, int64_t src,
                              int64_t spitch, int64_t width, int64_t height, int64_t device_id) {
  auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(kDLCUDA, static_cast<int32_t>(device_id)));
  char* d = static_cast<char*>(dst.data_ptr()) + dst_offset;
  RuntimeDeviceCheck(cudaMemcpy2DAsync(d, dpitch, reinterpret_cast<const void*>(src), spitch, width, height,
                                       cudaMemcpyDeviceToDevice, stream));
}

}  // namespace sglang
