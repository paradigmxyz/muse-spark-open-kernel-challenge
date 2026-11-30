#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sglang {

// Copies staging page p to the host rows starting at dst_indices[p * page_size], one
// cudaMemcpyAsync per run of pages whose host rows are consecutive. Runs go out in page order,
// so a host row named twice still ends with the later page, as with one copy per page.
inline cudaError_t copy_staged_pages_to_host_coalesced(
    char* dst_base,
    const char* src_base,
    const int64_t* dst_indices,
    int64_t num_pages,
    int64_t page_size,
    size_t row_bytes,
    cudaStream_t stream) {
  const size_t page_bytes = static_cast<size_t>(page_size) * row_bytes;
  int64_t page = 0;
  while (page < num_pages) {
    const int64_t first_row = dst_indices[page * page_size];
    int64_t run = 1;
    while (page + run < num_pages && dst_indices[(page + run) * page_size] == first_row + run * page_size) {
      ++run;
    }
    const cudaError_t err = cudaMemcpyAsync(
        dst_base + static_cast<size_t>(first_row) * row_bytes,
        src_base + static_cast<size_t>(page) * page_bytes,
        static_cast<size_t>(run) * page_bytes,
        cudaMemcpyDeviceToHost,
        stream);
    if (err != cudaSuccess) {
      return err;
    }
    page += run;
  }
  return cudaSuccess;
}

}  // namespace sglang
