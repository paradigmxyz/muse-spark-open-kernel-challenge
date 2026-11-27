// Host-only TMA descriptor builder adapted from SGLang PR50801,
// integration head2d4eeef6a4b9692dd2c24ccc379bce31ac56cc86, Apache-2.0.
// The pinned base lacks ptx/async.cuh; none of its device wrappers is used here.
#pragma once

#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <initializer_list>

namespace sglang::host::s029_tma {

/// The driver's `cuTensorMapEncodeTiled`, resolved once through the runtime.
inline PFN_cuTensorMapEncodeTiled_v12000 encode_tiled_fn() {
  static const auto fn = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    CHECK_CUDA(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    CHECK_HOST(status == cudaDriverEntryPointSuccess && sym != nullptr) << "cuTensorMapEncodeTiled unavailable";
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  return fn;
}

struct TensorMapParams {
  CUtensorMapInterleave interleave = CU_TENSOR_MAP_INTERLEAVE_NONE;
  CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
  // NOTE: it's more common to use promote 256B, so we set that as default rather than NONE.
  CUtensorMapL2promotion l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  CUtensorMapFloatOOBfill oob_fill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;
  // Traversal strides per dimension, innermost first; empty (the usual case) means 1 in every dimension.
  std::initializer_list<cuuint32_t> elem_strides = {};
};

/// A tiled tensor map of `base`. `dims` and `box` list the dimensions innermost first; `strides` holds the byte
/// strides of dimensions 1 .. rank - 1. The rest comes from `params`, e.g. `{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B}`.
inline CUtensorMap make_map(
    const void* base,
    CUtensorMapDataType dtype,
    std::initializer_list<cuuint64_t> dims,
    std::initializer_list<cuuint64_t> strides,
    std::initializer_list<cuuint32_t> box,
    const TensorMapParams& params = {}) {
  const auto rank = static_cast<uint32_t>(dims.size());
  const auto num_elem_strides = params.elem_strides.size();
  CHECK_HOST(rank >= 1 && rank <= 5) << rank << " not in [1, 5]";
  CHECK_HOST(strides.size() == rank - 1 && box.size() == rank)
      << "tensor map rank " << rank << " with " << strides.size() << " strides and " << box.size() << " box dims";
  CHECK_HOST(num_elem_strides == 0 || num_elem_strides == rank)
      << "tensor map rank " << rank << " with " << num_elem_strides << " element strides";
  static constexpr cuuint32_t kUnitStrides[5] = {1, 1, 1, 1, 1};
  CUtensorMap map{};
  const CUresult res = encode_tiled_fn()(
      &map,
      dtype,
      rank,
      const_cast<void*>(base),
      dims.begin(),
      strides.begin(),
      box.begin(),
      num_elem_strides == 0 ? kUnitStrides : params.elem_strides.begin(),
      params.interleave,
      params.swizzle,
      params.l2_promotion,
      params.oob_fill);
  CHECK_HOST(res == CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed: " << static_cast<int>(res);
  return map;
}

}  // namespace sglang::host::s029_tma
