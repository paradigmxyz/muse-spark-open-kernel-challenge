// One TP rank's block of a replicated bf16 linear (a column slice, or a row block of the tokens) run with the
// cuBLASLt plan of the FULL problem, so every output element runs the same tile code over the same K partition as
// in the full GEMM. cuBLASLt does not document that equivalence; callers verify it against the full product.
#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cublasLt.h>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace sglang {

namespace column_slice_linear {

/// \brief A cuBLASLt plan: the full-shape algorithm and the layouts of the sliced problem.
struct Plan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t weight = nullptr;
  cublasLtMatrixLayout_t x = nullptr;
  cublasLtMatrixLayout_t out = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t workspace_bytes = 0;

  Plan() = default;
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;
  ~Plan() {
    if (out) cublasLtMatrixLayoutDestroy(out);
    if (x) cublasLtMatrixLayoutDestroy(x);
    if (weight) cublasLtMatrixLayoutDestroy(weight);
    if (desc) cublasLtMatmulDescDestroy(desc);
  }
};

/// \brief Operand forms: ``x @ weight.T`` with a bf16 ``[n, K]`` weight and bf16 out, or ``x @ weight`` with a
/// bf16 ``[K, n]`` weight and FP32 out (torch's ``mm(x, weight, out_dtype=torch.float32)``).
enum class Form : int32_t { kLinearBf16 = 0, kMatmulF32 = 1 };

// (device, form, m, full_m, full_n, slice_n, k, lda, ldb, ldd, max_workspace_bytes)
using PlanKey = std::
    tuple<int32_t, int32_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;

inline cublasLtHandle_t get_handle(int32_t device_id) {
  static std::mutex mu;
  static std::map<int32_t, cublasLtHandle_t> handles;
  std::lock_guard<std::mutex> lock(mu);
  auto it = handles.find(device_id);
  if (it != handles.end()) return it->second;
  cublasLtHandle_t handle = nullptr;
  const cublasStatus_t status = cublasLtCreate(&handle);
  CHECK_HOST(status == CUBLAS_STATUS_SUCCESS) << "cublasLtCreate failed with status " << static_cast<int>(status);
  handles.emplace(device_id, handle);
  return handle;
}

// Column-major view of row-major PyTorch tensors: out[m, n]^T = weight (op T on [n, K], or op N on [K, n])
// x x[m, K]^T (op N). Returns nullptr when cuBLASLt has no algorithm for the full problem or rejects it for
// the slice.
inline std::unique_ptr<Plan> try_make_plan(cublasLtHandle_t handle, const PlanKey& key) {
  const auto [device_id, form, m, full_m, full_n, slice_n, k, lda, ldb, ldd, max_workspace] = key;
  (void)device_id;
  const bool matmul_f32 = form == static_cast<int32_t>(Form::kMatmulF32);
  const cudaDataType_t out_type = matmul_f32 ? CUDA_R_32F : CUDA_R_16BF;
  auto plan = std::make_unique<Plan>();
  auto ok = [](cublasStatus_t status) { return status == CUBLAS_STATUS_SUCCESS; };
  // The weight as cuBLASLt's A: a row-major [n, K] is a column-major K x n used transposed; a row-major
  // [K, n] is a column-major n x K used as is.
  auto weight_layout = [&](cublasLtMatrixLayout_t* layout, int64_t n) {
    return matmul_f32 ? cublasLtMatrixLayoutCreate(layout, CUDA_R_16BF, n, k, lda)
                      : cublasLtMatrixLayoutCreate(layout, CUDA_R_16BF, k, n, lda);
  };
  if (!ok(cublasLtMatmulDescCreate(&plan->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F))) return nullptr;
  const cublasOperation_t trans_a = matmul_f32 ? CUBLAS_OP_N : CUBLAS_OP_T;
  const cublasOperation_t trans_b = CUBLAS_OP_N;
  if (!ok(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a))) ||
      !ok(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b))) ||
      !ok(cublasLtMatrixLayoutCreate(&plan->x, CUDA_R_16BF, k, m, ldb)) || !ok(weight_layout(&plan->weight, slice_n)) ||
      !ok(cublasLtMatrixLayoutCreate(&plan->out, out_type, slice_n, m, ldd))) {
    return nullptr;
  }

  // The algorithm is chosen for the full problem, with the full operands' leading dimensions.
  cublasLtMatrixLayout_t full_weight = nullptr, full_x = nullptr, full_out = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  const uint64_t max_ws = static_cast<uint64_t>(max_workspace);
  cublasLtMatmulHeuristicResult_t result{};
  int found = 0;
  bool planned = ok(weight_layout(&full_weight, full_n)) &&
                 ok(cublasLtMatrixLayoutCreate(&full_x, CUDA_R_16BF, k, full_m, ldb)) &&
                 ok(cublasLtMatrixLayoutCreate(&full_out, out_type, full_n, full_m, full_n)) &&
                 ok(cublasLtMatmulPreferenceCreate(&pref)) &&
                 ok(cublasLtMatmulPreferenceSetAttribute(
                     pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws))) &&
                 ok(cublasLtMatmulAlgoGetHeuristic(
                     handle, plan->desc, full_weight, full_x, full_out, full_out, pref, 1, &result, &found)) &&
                 found == 1 && ok(result.state);
  if (pref) cublasLtMatmulPreferenceDestroy(pref);
  if (full_out) cublasLtMatrixLayoutDestroy(full_out);
  if (full_x) cublasLtMatrixLayoutDestroy(full_x);
  if (full_weight) cublasLtMatrixLayoutDestroy(full_weight);
  if (!planned) return nullptr;

  // The same algorithm on the block; cuBLASLt validates it for the smaller problem.
  cublasLtMatmulHeuristicResult_t check{};
  if (!ok(cublasLtMatmulAlgoCheck(
          handle, plan->desc, plan->weight, plan->x, plan->out, plan->out, &result.algo, &check))) {
    return nullptr;
  }
  plan->algo = result.algo;
  plan->workspace_bytes = std::max(result.workspaceSize, check.workspaceSize);
  return plan;
}

/// \brief The cached plan for ``key`` (built on first use), or nullptr if cuBLASLt has none.
inline const Plan* get_plan(cublasLtHandle_t handle, const PlanKey& key) {
  static std::mutex mu;
  static std::map<PlanKey, std::unique_ptr<Plan>> plans;
  std::lock_guard<std::mutex> lock(mu);
  auto it = plans.find(key);
  if (it == plans.end()) it = plans.emplace(key, try_make_plan(handle, key)).first;
  return it->second.get();
}

}  // namespace column_slice_linear

struct ColumnSliceLinear {
  using TensorView = tvm::ffi::TensorView;

  /**
   * \brief Build (or look up) the plan for contiguous ``[m, k]`` x ``[n, k]`` -> ``[m, n]``, its algorithm planned for
   * ``[full_m, full_n, k]`` within ``max_workspace_bytes``; never throws. Returns whether cuBLASLt has one.
   */
  static bool prepare(
      int64_t device_id, int64_t m, int64_t full_m, int64_t full_n, int64_t n, int64_t k, int64_t max_workspace_bytes) {
    if (m < 1 || full_m < m || full_n < n) return false;
    const auto device = static_cast<int32_t>(device_id);
    const column_slice_linear::PlanKey key{
        device,
        static_cast<int32_t>(column_slice_linear::Form::kLinearBf16),
        m,
        full_m,
        full_n,
        n,
        k,
        k,
        k,
        n,
        max_workspace_bytes};
    return column_slice_linear::get_plan(column_slice_linear::get_handle(device), key) != nullptr;
  }

  /**
   * \brief ``out = x @ weight_slice.T`` with the plan of the full ``[full_m, full_n, K]`` product: ``x`` [M, K] a row
   * block of the full x, ``weight_slice`` [n, K] a row block of the full weight, ``out`` [M, n]; bf16, unit stride in
   * the last dimension, 16 B aligned.
   */
  static void run(
      TensorView x,
      TensorView weight_slice,
      TensorView out,
      int64_t full_m,
      int64_t full_n,
      int64_t max_workspace_bytes) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"in_features"};
    auto N = SymbolicSize{"slice_out_features"};
    auto x_stride = SymbolicSize{"x_stride"};
    auto w_stride = SymbolicSize{"weight_stride"};
    auto o_stride = SymbolicSize{"out_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    // cuBLASLt rejects bf16 operands that are not 16 B aligned.
    TensorMatcher({M, K})
        .with_strides({x_stride, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({N, K})
        .with_strides({w_stride, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(weight_slice);
    TensorMatcher({M, N})
        .with_strides({o_stride, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);
    const int64_t m = M.unwrap();
    const int64_t n = N.unwrap();
    CHECK_HOST(m >= 1);
    CHECK_HOST(full_m >= m) << "full_m " << full_m << " < block rows " << m;
    CHECK_HOST(full_n >= n) << "full_n " << full_n << " < slice width " << n;
    const DLDevice dev = device.unwrap();

    const auto handle = column_slice_linear::get_handle(dev.device_id);
    const column_slice_linear::PlanKey key{
        dev.device_id,
        static_cast<int32_t>(column_slice_linear::Form::kLinearBf16),
        m,
        full_m,
        full_n,
        n,
        K.unwrap(),
        w_stride.unwrap(),
        x_stride.unwrap(),
        o_stride.unwrap(),
        max_workspace_bytes};
    const auto* plan = column_slice_linear::get_plan(handle, key);
    CHECK_HOST(plan != nullptr) << "no cuBLASLt plan for m=" << full_m << " n=" << full_n << "; call prepare() first";
    auto workspace = ffi::alloc_workspace_tensor(plan->workspace_bytes, dev);
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t status = cublasLtMatmul(
        handle,
        plan->desc,
        &alpha,
        weight_slice.data_ptr(),
        plan->weight,
        x.data_ptr(),
        plan->x,
        &beta,
        out.data_ptr(),
        plan->out,
        out.data_ptr(),
        plan->out,
        &plan->algo,
        plan->workspace_bytes ? workspace.data_ptr() : nullptr,
        plan->workspace_bytes,
        LaunchKernel::resolve_device(dev));
    CHECK_HOST(status == CUBLAS_STATUS_SUCCESS) << "cublasLtMatmul failed with status " << static_cast<int>(status);
  }
};

struct RowBlockMatmulF32 {
  using TensorView = tvm::ffi::TensorView;

  /**
   * \brief Build (or look up) the plan for a contiguous ``[m, k]`` row block times a ``[k, n]`` weight, its algorithm
   * planned for ``[full_m, k] x [k, n]``; never throws. Returns whether cuBLASLt has one.
   */
  static bool prepare(int64_t device_id, int64_t m, int64_t full_m, int64_t n, int64_t k, int64_t max_workspace_bytes) {
    if (m < 1 || full_m < m) return false;
    const auto device = static_cast<int32_t>(device_id);
    const column_slice_linear::PlanKey key{
        device,
        static_cast<int32_t>(column_slice_linear::Form::kMatmulF32),
        m,
        full_m,
        n,
        n,
        k,
        n,
        k,
        n,
        max_workspace_bytes};
    return column_slice_linear::get_plan(column_slice_linear::get_handle(device), key) != nullptr;
  }

  /**
   * \brief ``out = x @ weight`` or, with ``accumulate``, ``out += x @ weight`` (beta = 1), in FP32 with the full
   * product's plan: ``x`` [M, K] bf16 a row block of the full x, ``weight`` [K, n] bf16, ``out`` [M, n] FP32; all
   * contiguous and 16 B aligned.
   */
  static void run(
      TensorView x, TensorView weight, TensorView out, int64_t full_m, bool accumulate, int64_t max_workspace_bytes) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"in_features"};
    auto N = SymbolicSize{"out_features"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({K, N}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(weight);
    TensorMatcher({M, N}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(out);
    const int64_t m = M.unwrap();
    const int64_t n = N.unwrap();
    const int64_t k = K.unwrap();
    CHECK_HOST(m >= 1);
    CHECK_HOST(full_m >= m) << "full_m " << full_m << " < block rows " << m;
    const DLDevice dev = device.unwrap();

    const auto handle = column_slice_linear::get_handle(dev.device_id);
    const column_slice_linear::PlanKey key{
        dev.device_id,
        static_cast<int32_t>(column_slice_linear::Form::kMatmulF32),
        m,
        full_m,
        n,
        n,
        k,
        n,
        k,
        n,
        max_workspace_bytes};
    const auto* plan = column_slice_linear::get_plan(handle, key);
    CHECK_HOST(plan != nullptr) << "no cuBLASLt plan for m=" << full_m << " n=" << n << "; call prepare() first";
    auto workspace = ffi::alloc_workspace_tensor(plan->workspace_bytes, dev);
    const float alpha = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t status = cublasLtMatmul(
        handle,
        plan->desc,
        &alpha,
        weight.data_ptr(),
        plan->weight,
        x.data_ptr(),
        plan->x,
        &beta,
        out.data_ptr(),
        plan->out,
        out.data_ptr(),
        plan->out,
        &plan->algo,
        plan->workspace_bytes ? workspace.data_ptr() : nullptr,
        plan->workspace_bytes,
        LaunchKernel::resolve_device(dev));
    CHECK_HOST(status == CUBLAS_STATUS_SUCCESS) << "cublasLtMatmul failed with status " << static_cast<int>(status);
  }
};

}  // namespace sglang
