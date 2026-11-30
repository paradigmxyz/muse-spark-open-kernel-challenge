#pragma once

#include <sgl_kernel/tensor.h>

#include <cublasLt.h>

#include <cstring>

namespace sglang {
using tvm::ffi::TensorView;
namespace dflash_head_gemm_detail {
constexpr uint64_t kHeuristicWorkspaceBytes = 32ull << 20;
constexpr int kRequestedAlgos = 16;

inline int32_t algo_config_int(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr) {
  int32_t value = 0;
  size_t written = 0;
  if (cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &value, sizeof(value), &written) != CUBLAS_STATUS_SUCCESS) {
    return -1;
  }
  return value;
}

struct Problem {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t lw = nullptr, lx = nullptr, ly = nullptr;
  bool ok = false;

  Problem(int64_t m, int64_t n, int64_t k, int64_t ldw, int64_t ldx, int64_t ldy) {
    const cublasOperation_t trans_w = CUBLAS_OP_T, trans_x = CUBLAS_OP_N;
    ok = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_w, sizeof(trans_w)) ==
             CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_x, sizeof(trans_x)) ==
             CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&lw, CUDA_R_16BF, k, n, ldw) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&lx, CUDA_R_16BF, k, m, ldx) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&ly, CUDA_R_16BF, n, m, ldy) == CUBLAS_STATUS_SUCCESS;
  }
  Problem(const Problem&) = delete;
  Problem& operator=(const Problem&) = delete;
  ~Problem() {
    if (ly) cublasLtMatrixLayoutDestroy(ly);
    if (lx) cublasLtMatrixLayoutDestroy(lx);
    if (lw) cublasLtMatrixLayoutDestroy(lw);
    if (op) cublasLtMatmulDescDestroy(op);
  }
};

inline cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t handle = [] {
    cublasLtHandle_t h = nullptr;
    host::RuntimeCheck(cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS, "dflash_head_gemm: cublasLtCreate failed");
    return h;
  }();
  return handle;
}

inline int heuristic(const Problem& problem, uint64_t max_workspace, int count,
    cublasLtMatmulHeuristicResult_t* results) {
  cublasLtMatmulPreference_t pref = nullptr;
  int returned = 0;
  if (!problem.ok || cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return 0;
  if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace,
                                           sizeof(max_workspace)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulAlgoGetHeuristic(lt_handle(), problem.op, problem.lw, problem.lx, problem.ly, problem.ly, pref,
                                     count, results, &returned) != CUBLAS_STATUS_SUCCESS) {
    returned = 0;
  }
  cublasLtMatmulPreferenceDestroy(pref);
  return returned;
}

constexpr int kAlgoWords = sizeof(cublasLtMatmulAlgo_t) / sizeof(int64_t);
constexpr int kRowWords = kAlgoWords + 1;

}

inline int64_t dflash_head_gemm_algos(TensorView x, TensorView w, TensorView y,
    int64_t query_m, int64_t max_workspace, TensorView algos) {
  using namespace dflash_head_gemm_detail;
  const int64_t m = x.size(0), n = w.size(0), k = x.size(1);
  Problem query(query_m, n, k, w.stride(0), x.stride(0), y.stride(0));
  Problem actual(m, n, k, w.stride(0), x.stride(0), y.stride(0));
  cublasLtMatmulHeuristicResult_t results[kRequestedAlgos] = {};
  const int returned = actual.ok ? heuristic(query, kHeuristicWorkspaceBytes, kRequestedAlgos, results) : 0;
  int64_t offered = 0;
  for (int i = 0; i < returned; ++i) {
    cublasLtMatmulHeuristicResult_t check = {};
    const bool usable =
        results[i].state == CUBLAS_STATUS_SUCCESS &&
        (algo_config_int(results[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM) == 1 ||
         algo_config_int(results[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME) ==
             CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) &&
        cublasLtMatmulAlgoCheck(lt_handle(), actual.op, actual.lw, actual.lx, actual.ly, actual.ly, &results[i].algo,
                                &check) == CUBLAS_STATUS_SUCCESS &&
        check.workspaceSize <= static_cast<uint64_t>(max_workspace);
    if (!usable) {
      if (i == 0) return 0;
      continue;
    }
    int64_t* row = static_cast<int64_t*>(algos.data_ptr()) + offered * kRowWords;
    std::memcpy(row, &results[i].algo, sizeof(cublasLtMatmulAlgo_t));
    row[kAlgoWords] = static_cast<int64_t>(check.workspaceSize);
    ++offered;
  }
  return offered;
}

inline int64_t dflash_cublas_split_k(int64_t m, int64_t n, int64_t k, int64_t max_workspace) {
  using namespace dflash_head_gemm_detail;
  cublasLtMatmulHeuristicResult_t result = {};
  if (heuristic(Problem(m, n, k, k, k, n), static_cast<uint64_t>(max_workspace), 1, &result) == 0) return -1;
  return algo_config_int(result.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
}

inline void dflash_head_gemm(TensorView x, TensorView w, TensorView y, TensorView algo, TensorView workspace) {
  using namespace host;
  using namespace dflash_head_gemm_detail;
  const int64_t m = x.size(0), n = w.size(0), k = x.size(1);
  cublasLtMatmulAlgo_t chosen;
  std::memcpy(&chosen, algo.data_ptr(), sizeof(chosen));
  const auto workspace_bytes = static_cast<size_t>(static_cast<const int64_t*>(algo.data_ptr())[kAlgoWords]);
  Problem problem(m, n, k, w.stride(0), x.stride(0), y.stride(0));
  RuntimeCheck(problem.ok, "dflash_head_gemm: descriptors");
  const float alpha = 1.0f, beta = 0.0f;
  const auto stream = LaunchKernel::resolve_device(x.device());
  const cublasStatus_t status =
      cublasLtMatmul(lt_handle(), problem.op, &alpha, w.data_ptr(), problem.lw, x.data_ptr(), problem.lx, &beta,
                     y.data_ptr(), problem.ly, y.data_ptr(), problem.ly, &chosen,
                     workspace_bytes ? workspace.data_ptr() : nullptr, workspace_bytes, stream);
  RuntimeCheck(status == CUBLAS_STATUS_SUCCESS, "dflash_head_gemm: cublasLtMatmul failed");
}

}
