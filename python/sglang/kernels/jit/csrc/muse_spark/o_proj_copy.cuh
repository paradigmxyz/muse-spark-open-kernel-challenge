#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/extra/stl.h>

#include <cstdint>
#include <vector>

namespace sglang {

struct MuseSparkOProjCopy {
  static void run(std::vector<int64_t> peers, tvm::ffi::TensorView out, int64_t rank) {
    using namespace host;
    const int64_t world = peers.size();
    RuntimeCheck(world > 1 && rank >= 0 && rank < world, "Invalid peer group");
    auto H = SymbolicSize{"hidden"};
    auto N = SymbolicSize{"full_width"};
    auto device = SymbolicDevice{};
    TensorMatcher({H, N}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(out);
    RuntimeCheck(H.unwrap() > 0 && N.unwrap() > 0 && N.unwrap() % world == 0, "Invalid full weight shape");
    const size_t width = N.unwrap() / world * sizeof(bf16_t);
    const size_t pitch = N.unwrap() * sizeof(bf16_t);
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    // Different destinations begin at different sources, avoiding an all-to-one
    // read hotspot. Each source still writes its original output columns.
    for (int64_t step = 0; step < world; ++step) {
      const int64_t source = (rank + step) % world;
      RuntimeCheck(peers[source] != 0, "Missing peer weight");
      RuntimeDeviceCheck(cudaMemcpy2DAsync(
          static_cast<char*>(out.data_ptr()) + source * width,
          pitch,
          reinterpret_cast<const void*>(peers[source]),
          width,
          width,
          H.unwrap(),
          cudaMemcpyDeviceToDevice,
          stream));
    }
  }
};

}  // namespace sglang
