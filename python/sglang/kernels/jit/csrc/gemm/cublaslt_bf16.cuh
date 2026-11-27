/// \file cublaslt_bf16.cuh
/// \brief `out[m, n] = x[m, k] @ w[n, k]^T` through cuBLASLt with a pinned algorithm configuration.
///
/// BF16 inputs and output, FP32 compute and scale (CUBLAS_COMPUTE_32F). The configuration comes from a per-device
/// plan table (sglang/kernels/ops/gemm/cublaslt_bf16.py); split-K configurations must reduce in the compute type
/// (CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE), so no partial sum is ever rounded below FP32. Each configuration is
/// built once per (device, n, k, m, config) with cublasLtMatmulAlgoInit and validated with cublasLtMatmulAlgoCheck;
/// `check()` reports whether it is usable, and the caller falls back to cuBLAS when it is not.
///
/// cuBLASLt is column-major: out^T [n x m] = W [n x k] (stored as k x n column-major, transposed) . x^T [k x m].

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace sglang {
namespace cublaslt_bf16 {

using Config = std::array<int64_t, 9>;  // algo id, tile, stages, split-K, reduction, swizzle, custom, inner, cluster

struct Plan {
  bool ok = false;
  size_t workspace = 0;
  cublasLtHandle_t handle = nullptr;
  cublasLtMatmulAlgo_t algo{};
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
};

struct State {
  std::mutex mu;
  std::map<int, cublasLtHandle_t> handles;  // per device; never destroyed (no cuBLAS calls at process exit)
  std::map<std::tuple<int, int64_t, int64_t, int64_t, Config>, std::unique_ptr<Plan>> plans;
};

inline State& state() {
  static auto* s = new State();
  return *s;
}

inline cublasLtHandle_t handle_for(int device) {
  auto& s = state();
  auto it = s.handles.find(device);
  if (it != s.handles.end()) return it->second;
  cublasLtHandle_t h = nullptr;
  host::RuntimeCheck(cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
  s.handles.emplace(device, h);
  return h;
}

template <typename T>
inline bool set_config(cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t attr, int64_t value) {
  const T v = static_cast<T>(value);
  return cublasLtMatmulAlgoConfigSetAttribute(algo, attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
}

// Builds (once) and returns the plan for one problem; plan->ok is false when cuBLASLt rejects the configuration.
inline Plan* get_plan(int device, int64_t m, int64_t n, int64_t k, const Config& cfg) {
  auto& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto key = std::make_tuple(device, m, n, k, cfg);
  auto it = s.plans.find(key);
  if (it != s.plans.end()) return it->second.get();
  auto plan = std::make_unique<Plan>();
  Plan* p = plan.get();
  s.plans.emplace(key, std::move(plan));
  // Only FP32 (compute-type) split-K reductions are accepted: none of the partial sums is rounded below FP32.
  if (cfg[3] > 1 && cfg[4] != static_cast<int64_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) return p;
  if (cfg[3] <= 1 && cfg[4] != static_cast<int64_t>(CUBLASLT_REDUCTION_SCHEME_NONE)) return p;
  cublasLtHandle_t h = handle_for(device);
  p->handle = h;
  if (cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return p;
  const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if (cublasLtMatrixLayoutCreate(&p->a, CUDA_R_16BF, k, n, k) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&p->b, CUDA_R_16BF, k, m, k) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&p->c, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS) {
    return p;
  }
  if (cublasLtMatmulAlgoInit(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             static_cast<int>(cfg[0]), &p->algo) != CUBLAS_STATUS_SUCCESS) {
    return p;
  }
  bool ok = set_config<uint32_t>(&p->algo, CUBLASLT_ALGO_CONFIG_TILE_ID, cfg[1]) &&
            set_config<uint32_t>(&p->algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, cfg[2]) &&
            set_config<int32_t>(&p->algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, cfg[3]) &&
            set_config<uint32_t>(&p->algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, cfg[4]) &&
            set_config<uint32_t>(&p->algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, cfg[5]) &&
            set_config<uint32_t>(&p->algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, cfg[6]);
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 12000
  ok = ok && set_config<uint16_t>(&p->algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, cfg[7]) &&
       set_config<uint16_t>(&p->algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, cfg[8]);
#endif
  if (!ok) return p;
  cublasLtMatmulHeuristicResult_t result{};
  if (cublasLtMatmulAlgoCheck(h, p->op, p->a, p->b, p->c, p->c, &p->algo, &result) != CUBLAS_STATUS_SUCCESS) {
    return p;
  }
  p->workspace = result.workspaceSize;
  p->ok = true;
  return p;
}

inline Config to_config(const tvm::ffi::TensorView cfg) {
  using namespace host;
  RuntimeCheck(cfg.device().device_type == kDLCPU, "config must be a CPU tensor");
  TensorMatcher({9}).with_dtype<int64_t>().verify(cfg);
  const auto* v = static_cast<const int64_t*>(cfg.data_ptr());
  Config c{};
  for (int i = 0; i < 9; ++i) c[i] = v[i];
  return c;
}

/// Workspace bytes the configuration needs for this problem, or -1 if cuBLASLt rejects it on this device.
inline int64_t check(int64_t device, int64_t m, int64_t n, int64_t k, const tvm::ffi::TensorView cfg) {
  int prev = 0;
  cudaGetDevice(&prev);
  cudaSetDevice(static_cast<int>(device));
  const Plan* p = get_plan(static_cast<int>(device), m, n, k, to_config(cfg));
  cudaSetDevice(prev);
  return p->ok ? static_cast<int64_t>(p->workspace) : int64_t{-1};
}

inline int64_t version() { return static_cast<int64_t>(cublasLtGetVersion()); }

/// out = x @ w^T with the configuration; x [m, k], w [n, k] and out [m, n] contiguous BF16 on one device.
inline void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out,
                const tvm::ffi::TensorView workspace, const tvm::ffi::TensorView cfg) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto M = SymbolicSize{"m"};
  auto N = SymbolicSize{"n"};
  auto K = SymbolicSize{"k"};
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).verify(w);
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
  const DLDevice dev = device.unwrap();
  const Plan* p = get_plan(dev.device_id, M.unwrap(), N.unwrap(), K.unwrap(), to_config(cfg));
  RuntimeCheck(p->ok, "cublaslt_bf16: configuration rejected; call check() first");
  const auto ws_bytes = static_cast<size_t>(workspace.numel()) * dtype_bytes(workspace.dtype());
  RuntimeCheck(ws_bytes >= p->workspace, "cublaslt_bf16: workspace too small: ", ws_bytes, " < ", p->workspace);
  const float alpha = 1.0f, beta = 0.0f;
  const auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
  const cublasStatus_t status =
      cublasLtMatmul(p->handle, p->op, &alpha, w.data_ptr(), p->a, x.data_ptr(), p->b, &beta,
                     out.data_ptr(), p->c, out.data_ptr(), p->c, &p->algo, workspace.data_ptr(), ws_bytes, stream);
  RuntimeCheck(status == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed with status ", static_cast<int>(status));
}

}  // namespace cublaslt_bf16
}  // namespace sglang
