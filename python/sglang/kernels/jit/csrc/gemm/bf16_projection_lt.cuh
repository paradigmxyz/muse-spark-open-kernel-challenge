#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <array>
#include <cublasLt.h>
#include <initializer_list>

namespace sglang::host {

inline void check_projection_lt(cublasStatus_t status) {
  RuntimeCheck(status == CUBLAS_STATUS_SUCCESS, "BF16 projection cuBLASLt: ", cublasLtGetStatusName(status));
}

template <typename T, auto Create, auto Destroy>
struct ProjectionLtResource {
  T value{};
  explicit ProjectionLtResource(auto... args) {
    check_projection_lt(Create(&value, args...));
  }
  ProjectionLtResource(const ProjectionLtResource&) = delete;
  ProjectionLtResource& operator=(const ProjectionLtResource&) = delete;
  ~ProjectionLtResource() {
    Destroy(value);
  }
  operator T() const {
    return value;
  }
};

using ProjectionLtHandle = ProjectionLtResource<cublasLtHandle_t, cublasLtCreate, cublasLtDestroy>;
using ProjectionLtDesc =
    ProjectionLtResource<cublasLtMatmulDesc_t, cublasLtMatmulDescCreate, cublasLtMatmulDescDestroy>;
using ProjectionLtPreference =
    ProjectionLtResource<cublasLtMatmulPreference_t, cublasLtMatmulPreferenceCreate, cublasLtMatmulPreferenceDestroy>;

struct ProjectionLtLayout
    : ProjectionLtResource<cublasLtMatrixLayout_t, cublasLtMatrixLayoutCreate, cublasLtMatrixLayoutDestroy> {
  ProjectionLtLayout(int64_t rows, int64_t cols, int batches = 1, bool broadcast = false)
      : ProjectionLtResource(CUDA_R_16BF, rows, cols, rows) {
    if (batches > 1) {
      const int64_t stride = broadcast ? 0 : rows * cols;
      check_projection_lt(
          cublasLtMatrixLayoutSetAttribute(value, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batches, sizeof(batches)));
      check_projection_lt(cublasLtMatrixLayoutSetAttribute(
          value, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
    }
  }
};

struct BF16ProjectionLtPlan : public tvm::ffi::Object {
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("sgl.BF16ProjectionLtPlan", BF16ProjectionLtPlan, tvm::ffi::Object);

  ProjectionLtHandle handle;
  ProjectionLtDesc op{CUBLAS_COMPUTE_32F, CUDA_R_32F};
  ProjectionLtLayout weight, input, output;
  cublasLtMatmulAlgo_t algo{};
  int64_t m, n, k, workspace_bytes{};
  int batches, device;
  bool broadcast;

  BF16ProjectionLtPlan(
      int reference_m, int reference_n, int m, int n, int k, int batches, bool broadcast, int device, uint64_t limit)
      : weight(k, n, batches),
        input(k, m, batches, broadcast),
        output(n, m, batches),
        m(m),
        n(n),
        k(k),
        batches(batches),
        device(device),
        broadcast(broadcast) {
    const cublasOperation_t transpose = CUBLAS_OP_T;
    check_projection_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
    const ProjectionLtLayout a(k, reference_n), b(k, reference_m), c(reference_n, reference_m);
    const ProjectionLtPreference preference;
    check_projection_lt(cublasLtMatmulPreferenceSetAttribute(
        preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit)));
    std::array<cublasLtMatmulHeuristicResult_t, 16> choices{};
    int count = 0;
    check_projection_lt(
        cublasLtMatmulAlgoGetHeuristic(handle, op, a, b, c, c, preference, choices.size(), choices.data(), &count));
    for (int i = 0; i < count; ++i) {
      const auto& chosen = choices[i];
      if (chosen.state == CUBLAS_STATUS_SUCCESS && chosen.workspaceSize <= limit) {
        cublasLtMatmulHeuristicResult_t checked{};
        check_projection_lt(cublasLtMatmulAlgoCheck(handle, op, weight, input, output, output, &chosen.algo, &checked));
        check_projection_lt(checked.state);
        RuntimeCheck(checked.workspaceSize <= limit, "Projected GEMM exceeds its scratch limit");
        algo = chosen.algo;
        workspace_bytes = checked.workspaceSize;
        return;
      }
    }
    RuntimeCheck(false, "No cuBLASLt tactic for the reference BF16 projection");
  }
};

SGLANG_REGISTER_FFI_REFERENCE_CLASS(BF16ProjectionLtRef, BF16ProjectionLtPlan);

inline tvm::ffi::ObjectRef make_bf16_projection_lt(
    int reference_m, int reference_n, int m, int n, int k, int batches, bool broadcast, int64_t limit) {
  RuntimeCheck(
      reference_m > 0 && reference_n > 0 && m > 0 && n > 0 && k > 0 && batches > 0 && limit >= 0,
      "Invalid BF16 projection geometry or scratch limit");
  int device = -1;
  RuntimeDeviceCheck(cudaGetDevice(&device));
  return tvm::ffi::ObjectRef(
      tvm::ffi::make_object<BF16ProjectionLtPlan>(
          reference_m, reference_n, m, n, k, batches, broadcast, device, limit));
}

inline int64_t bf16_projection_lt_workspace(BF16ProjectionLtRef plan) {
  return plan->workspace_bytes;
}

struct ProjectionLtBuffer {
  uintptr_t address;
  uint64_t bytes;

  ProjectionLtBuffer(tvm::ffi::TensorView tensor, uint64_t bytes)
      : address(reinterpret_cast<uintptr_t>(tensor.data_ptr()) + tensor.byte_offset()), bytes(bytes) {}

  void* data() const {
    return reinterpret_cast<void*>(address);
  }

  bool overlaps(ProjectionLtBuffer other) const {
    if (bytes == 0 || other.bytes == 0) return false;
    return address <= other.address ? other.address - address < bytes : address - other.address < other.bytes;
  }
};

inline void run_bf16_projection_lt(
    BF16ProjectionLtRef ref,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView scratch) {
  const auto& plan = *ref.get();
  int active_device = -1;
  RuntimeDeviceCheck(cudaGetDevice(&active_device));
  RuntimeCheck(active_device == plan.device, "The BF16 projection plan belongs to a different CUDA device");
  const auto check_tensor = [&](tvm::ffi::TensorView tensor, DLDataType dtype, std::initializer_list<int64_t> shape) {
    const auto device = tensor.device();
    RuntimeCheck(
        device.device_type == kDLCUDA && device.device_id == plan.device && tensor.dtype() == dtype &&
            tensor.IsContiguous() && tensor.ndim() == shape.size(),
        "BF16 projection tensor layout mismatch");
    int dim = 0;
    for (const auto size : shape) {
      RuntimeCheck(tensor.size(dim++) == size, "BF16 projection shape mismatch");
    }
  };
  constexpr DLDataType bf16{kDLBfloat, 16, 1}, u8{kDLUInt, 8, 1};
  using Shape = std::initializer_list<int64_t>;
  if (plan.batches == 1) {
    check_tensor(weight, bf16, {plan.n, plan.k});
    check_tensor(output, bf16, {plan.m, plan.n});
  } else {
    check_tensor(weight, bf16, {plan.batches, plan.n, plan.k});
    check_tensor(output, bf16, {plan.batches, plan.m, plan.n});
  }
  check_tensor(
      x, bf16, plan.batches == 1 || plan.broadcast ? Shape{plan.m, plan.k} : Shape{plan.batches, plan.m, plan.k});
  check_tensor(scratch, u8, {scratch.numel()});
  RuntimeCheck(scratch.numel() >= plan.workspace_bytes, "Insufficient BF16 projection scratch");
  const ProjectionLtBuffer input_bytes(x, sizeof(bf16_t) * x.numel());
  const ProjectionLtBuffer weight_bytes(weight, sizeof(bf16_t) * weight.numel());
  const ProjectionLtBuffer output_bytes(output, sizeof(bf16_t) * output.numel());
  const ProjectionLtBuffer scratch_bytes(scratch, plan.workspace_bytes);
  RuntimeCheck(
      !output_bytes.overlaps(input_bytes) && !output_bytes.overlaps(weight_bytes) &&
          !scratch_bytes.overlaps(input_bytes) && !scratch_bytes.overlaps(weight_bytes) &&
          !scratch_bytes.overlaps(output_bytes),
      "BF16 projection output or live scratch overlaps an operand");
  const float alpha = 1.0f, beta = 0.0f;
  check_projection_lt(cublasLtMatmul(
      plan.handle,
      plan.op,
      &alpha,
      weight_bytes.data(),
      plan.weight,
      input_bytes.data(),
      plan.input,
      &beta,
      output_bytes.data(),
      plan.output,
      output_bytes.data(),
      plan.output,
      &plan.algo,
      plan.workspace_bytes ? scratch_bytes.data() : nullptr,
      plan.workspace_bytes,
      LaunchKernel::resolve_device(x.device())));
}

}  // namespace sglang::host
