// Shared by the Muse Spark SM90 kernels (S16 MoE decode and prefill, verify attention, skinny BF16 GEMM).
#pragma once

#include <sgl_kernel/utils.cuh>

#include <cuda.h>
#include <cudaTypedefs.h>

// Inline-asm operand runs: OKC_F8(a, i) is "+f"(a[i]), ..., "+f"(a[i + 7]).
#define OKC_F4(a, i) "+f"(a[i]), "+f"(a[(i) + 1]), "+f"(a[(i) + 2]), "+f"(a[(i) + 3])
#define OKC_F8(a, i) OKC_F4(a, i), OKC_F4(a, (i) + 4)

namespace {

// Host: a tiled TMA descriptor (no interleave, no L2 promotion, no OOB fill, unit element strides) through the
// runtime's driver entry point; a failure raises.
inline CUtensorMap encode_tensor_map(CUtensorMapDataType dtype, cuuint32_t rank, void* base, const cuuint64_t* dims,
                                     const cuuint64_t* strides, const cuuint32_t* box, CUtensorMapSwizzle swizzle) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = [] {
    cudaDriverEntryPointQueryResult status;
    void* fn = nullptr;
    sglang::host::RuntimeDeviceCheck(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &status));
    CHECK_HOST(fn != nullptr) << "cuTensorMapEncodeTiled not found";
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  const cuuint32_t elem_strides[5] = {1, 1, 1, 1, 1};
  CUtensorMap map;
  const CUresult r = encode(&map, dtype, rank, base, dims, strides, box, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  CHECK_HOST(r == CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed: " << static_cast<int>(r);
  return map;
}

}  // namespace
