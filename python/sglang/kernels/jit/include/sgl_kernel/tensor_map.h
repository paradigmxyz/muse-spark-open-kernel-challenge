#pragma once
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <cuda.h>
#include <cudaTypedefs.h>
namespace sglang::host {
inline auto tensor_map_encode_tiled() -> PFN_cuTensorMapEncodeTiled_v12000 {
 static const auto fn = [] {
  void* sym = nullptr;
  cudaDriverEntryPointQueryResult status;
  RuntimeDeviceCheck(
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
  RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
  return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
 }();
 return fn;
}
}
