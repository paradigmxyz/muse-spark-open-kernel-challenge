// One-word flags ordering copy-engine work against kernels across streams and GPUs (sp_chunked_gather.py): a
// one-thread kernel before a memcpy spins until a flag is clear, and one behind it sets the flag.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

namespace sglang {
namespace muse_spark {
// Single-thread kernel: store `value` to the flag.
__global__ void stream_flag_set_kernel(volatile int32_t* flag, int32_t value) { *flag = value; }
// Spin until the flag reads `value`.
__global__ void stream_flag_wait_kernel(const volatile int32_t* flag, int32_t value) {
  while (*flag != value) {
  }
}
// flag: [1] int32, possibly a view of a peer GPU's IPC-mapped flags.
template <typename Kernel> void stream_flag_launch(Kernel kernel, tvm::ffi::TensorView flag, int64_t value) {
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  host::TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(flag);
  host::LaunchKernel(1, 1, device.unwrap())(kernel, static_cast<int32_t*>(flag.data_ptr()), static_cast<int32_t>(value));
}
}
inline void muse_spark_stream_flag_set(tvm::ffi::TensorView flag, int64_t value) {
  muse_spark::stream_flag_launch(muse_spark::stream_flag_set_kernel, flag, value);
}
inline void muse_spark_stream_flag_wait(tvm::ffi::TensorView flag, int64_t value) {
  muse_spark::stream_flag_launch(muse_spark::stream_flag_wait_kernel, flag, value);
}
}
