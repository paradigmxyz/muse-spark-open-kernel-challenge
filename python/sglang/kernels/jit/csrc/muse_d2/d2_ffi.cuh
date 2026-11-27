#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include "d2.cuh"
namespace sglang {
struct MuseD2 {
  static void run(const tvm::ffi::TensorView w, const tvm::ffi::TensorView x, const tvm::ffi::TensorView out, const tvm::ffi::TensorView err,
                  int64_t m, int64_t n, int64_t k, int64_t ldx, int64_t N, int64_t KC, int64_t NS, int64_t NA, int64_t flags, int64_t pdl) {
    using namespace host;
    RuntimeCheck(x.device().device_type == kDLCUDA, "d2: x must be a CUDA tensor");
    const cudaStream_t stream = LaunchKernel::resolve_device(x.device());
    const int rc = md2::run(w.data_ptr(), x.data_ptr(), out.data_ptr(), err.data_ptr(), (int)m, (int)n, (int)k, (int)ldx, (int)N, (int)KC,
                            (int)NS, (int)NA, (int)flags, pdl != 0, stream);
    RuntimeCheck(rc == 0, "d2: launch failed with code ", rc);
  }
};
}
