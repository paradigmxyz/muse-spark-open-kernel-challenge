#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include "k1x.cu"
#include "k2x.cu"
#include "fx.cu"
#include "finx.cu"
namespace sglang {
struct MuseC4Moe {
  static void setup() {
    const long long rc = okx_setup();
    host::RuntimeCheck(rc == 0, "muse_c4_moe: kernel setup failed, cuda error ", rc);
  }
  static int64_t smem_bytes() { return okx_smem_bytes(); }
  static int64_t attr(int64_t kernel, int64_t which) { return okx_attr(kernel, which); }
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView tw,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView gs13,
      const tvm::ffi::TensorView gs2,
      const tvm::ffi::TensorView normw,
      const tvm::ffi::TensorView xg,
      const tvm::ffi::TensorView ig,
      const tvm::ffi::TensorView z,
      const tvm::ffi::TensorView ss,
      const tvm::ffi::TensorView err,
      const tvm::ffi::TensorView sync,
      int64_t M,
      int64_t local_start,
      int64_t local_count,
      int64_t c0,
      int64_t c1,
      int64_t c2,
      int64_t c3,
      int64_t gmin,
      int64_t ffin,
      int64_t coop,
      int64_t pf,
      int64_t opts,
      int64_t grid,
      int64_t pdl,
      int64_t w13_estride,
      int64_t w2_estride) {
    using namespace host;
    RuntimeCheck(x.device().device_type == kDLCUDA, "x must be a CUDA tensor");
    const cudaStream_t stream = LaunchKernel::resolve_device(x.device());
    auto ptr = [](const tvm::ffi::TensorView& t) { return reinterpret_cast<long long>(t.data_ptr()); };
    const long long w13_base = ptr(w13) - local_start * w13_estride, w2_base = ptr(w2) - local_start * w2_estride;
    const long long gs13_base = ptr(gs13) - local_start * 4, gs2_base = ptr(gs2) - local_start * 4;
    const long long rc = okx_forward(
        ptr(x), ptr(ids), ptr(tw), ptr(out), w13_base, w2_base, 0, 0, gs13_base, gs2_base, ptr(normw), ptr(xg), ptr(ig),
        ptr(z), ptr(ss), ptr(err), ptr(sync), 0, M, local_start, local_count, c0, c1, c2, c3, gmin, ffin, coop, pf, opts,
        grid, pdl, reinterpret_cast<long long>(stream));
    RuntimeCheck(rc == 0, "muse_c4_moe: okx_forward failed with code ", rc);
  }
};
}
