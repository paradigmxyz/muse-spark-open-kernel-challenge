// All-gather by multicast: this rank's shard is stored once to the multicast address of a
// symmetric buffer at the shard's offset, and the NVSwitch writes it into every rank's copy.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/distributed/ptx.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <algorithm>
#include <bit>
#include <cstdint>

namespace sglang {

__global__ __launch_bounds__(512) void multicast_all_gather_kernel(
    const uint4* __restrict__ src, void* mc_dst, const int64_t num_vecs) {
  for (int64_t v = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; v < num_vecs;
       v += static_cast<int64_t>(gridDim.x) * blockDim.x)
    device::ptx::st_multimem_16B(src[v], mc_dst, v);
  // Stores visible system-wide before the barrier that releases the readers.
  __threadfence_system();
}

/// \brief Store ``nbytes`` of ``src`` to the multicast address ``mc_dst``.
/// \param num_blocks grid size; 0 picks one block per 512 vectors, up to 1024.
inline void multicast_all_gather_store(tvm::ffi::TensorView src, int64_t nbytes, int64_t mc_dst, int64_t num_blocks) {
  using namespace host;
  RuntimeCheck(src.IsContiguous(), "src must be contiguous");
  RuntimeCheck(nbytes > 0 && nbytes % 16 == 0, "nbytes must be a positive multiple of 16");
  RuntimeCheck(std::bit_cast<intptr_t>(src.data_ptr()) % 16 == 0 && mc_dst % 16 == 0, "16B alignment");
  const int64_t num_vecs = nbytes / 16;
  const auto blocks = num_blocks > 0 ? num_blocks : std::min<int64_t>(1024, div_ceil(num_vecs, int64_t{512}));
  LaunchKernel(static_cast<uint32_t>(blocks), 512, LaunchKernel::resolve_device(src.device()))(
      multicast_all_gather_kernel,
      reinterpret_cast<const uint4*>(src.data_ptr()),
      reinterpret_cast<void*>(mc_dst),
      num_vecs);
}

}  // namespace sglang
