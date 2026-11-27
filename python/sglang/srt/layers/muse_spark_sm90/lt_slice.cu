// Column-slice BF16 GEMM that is bitwise the matching columns of the replicated GEMM.
// cublasLt is asked for its heuristic algorithm for the FULL shape (m, N, k) -- the algorithm stock's F.linear runs --
// and that algorithm is replayed on this rank's N/world row block of the weight. The per-element K reduction order is
// a property of the algorithm (tile, split-K, stages), not of N, so the slice is bitwise identical to stock's columns.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <mutex>
#include <tuple>

namespace {
cublasLtHandle_t g_handle = nullptr;
std::mutex g_mu;
struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; bool ok; };
std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int>, Plan> g_plans;

cublasLtMatmulDesc_t make_op() {
  cublasLtMatmulDesc_t op;
  TORCH_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
  cublasOperation_t tA = CUBLAS_OP_T, tB = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB));
  return op;
}
}  // namespace

// out[m, n_l] = x[m, k] @ w_slice[n_l, k]^T with the algorithm cublasLt picks for (m, n_full, k). Returns false if no
// such algorithm runs on the slice (the caller then uses the plain GEMM).
bool lt_slice_mm(torch::Tensor x, torch::Tensor w_slice, torch::Tensor out, int64_t n_full, torch::Tensor workspace) {
  const int64_t m = x.size(0), k = x.size(1), nl = w_slice.size(0);
  const int dev = x.get_device();
  const auto key = std::make_tuple(m, nl, k, n_full, (int64_t)workspace.numel(), dev);
  Plan* p;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_handle) TORCH_CHECK(cublasLtCreate(&g_handle) == CUBLAS_STATUS_SUCCESS);
    auto it = g_plans.find(key);
    if (it == g_plans.end()) {
      Plan q{};
      q.op = make_op();
      cublasLtMatrixLayout_t fa, fb, fc;
      cublasLtMatrixLayoutCreate(&fa, CUDA_R_16BF, k, n_full, k);
      cublasLtMatrixLayoutCreate(&fb, CUDA_R_16BF, k, m, k);
      cublasLtMatrixLayoutCreate(&fc, CUDA_R_16BF, n_full, m, n_full);
      cublasLtMatmulPreference_t pref;
      cublasLtMatmulPreferenceCreate(&pref);
      size_t ws = (size_t)workspace.numel();
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
      cublasLtMatmulHeuristicResult_t res{};
      int nres = 0;
      cublasLtMatmulAlgoGetHeuristic(g_handle, q.op, fa, fb, fc, fc, pref, 1, &res, &nres);
      cublasLtMatrixLayoutCreate(&q.a, CUDA_R_16BF, k, nl, k);
      cublasLtMatrixLayoutCreate(&q.b, CUDA_R_16BF, k, m, k);
      cublasLtMatrixLayoutCreate(&q.c, CUDA_R_16BF, nl, m, nl);
      q.ok = nres > 0;
      if (q.ok) {
        q.algo = res.algo;
        cublasLtMatmulHeuristicResult_t chk{};
        q.ok = cublasLtMatmulAlgoCheck(g_handle, q.op, q.a, q.b, q.c, q.c, &q.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
               chk.workspaceSize <= ws;
      }
      cublasLtMatmulPreferenceDestroy(pref);
      cublasLtMatrixLayoutDestroy(fa); cublasLtMatrixLayoutDestroy(fb); cublasLtMatrixLayoutDestroy(fc);
      it = g_plans.emplace(key, q).first;
    }
    p = &it->second;
  }
  if (!p->ok) return false;
  const float alpha = 1.f, beta = 0.f;
  auto st = at::cuda::getCurrentCUDAStream();
  return cublasLtMatmul(g_handle, p->op, &alpha, w_slice.data_ptr(), p->a, x.data_ptr(), p->b, &beta, out.data_ptr(), p->c,
                        out.data_ptr(), p->c, &p->algo, workspace.data_ptr(), (size_t)workspace.numel(), st) == CUBLAS_STATUS_SUCCESS;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lt_slice_mm", torch::wrap_pybind_function(lt_slice_mm), "lt_slice_mm");
}
