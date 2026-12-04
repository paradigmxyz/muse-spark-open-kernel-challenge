// SPDX-License-Identifier: Apache-2.0
// Host-only cuBLASLt binding used to pin an explicit GEMM algorithm for Muse Spark's prefill dense
// projections (qkv_gate, o, pooler, unpooler). No device kernel is launched from this file; nvcc
// compiles it for its host-side cuBLASLt calls, which run on the same CUDA stream as the rest of the
// forward pass. Ported from the Open Kernel Challenge muse_prefill_layer board's cuBLASLt race
// (kernels/prefill_lt.py's ml_pf_lt_* family, itself copied from kernels/proj4.py's ml_lt_* family),
// renamed okc_v3_lt_* to avoid colliding with any other OKC extension module. Apache-2.0, Krish-Parmar22.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

namespace okc_v3_lt {

static cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (h == nullptr && cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) h = nullptr;
  return h;
}

// out[M, N] (row-major) = x[M, K] @ W[N, K]^T, i.e. column-major D[N x M] = op_T(A = W as K x N) * (B = x as K x M).
struct Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  bool ok = false;
};

static Plan& plan(int M, int N, int K, bool f32) {
  static std::map<std::tuple<int, int, int, bool>, Plan> plans;
  auto key = std::make_tuple(M, N, K, f32);
  auto it = plans.find(key);
  if (it != plans.end()) return it->second;
  Plan& p = plans[key];
  bool ok = cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  ok = ok && cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS;
  ok = ok && cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS;
  ok = ok && cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS;
  ok = ok && cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS;
  ok = ok && cublasLtMatrixLayoutCreate(&p.c, f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N) == CUBLAS_STATUS_SUCCESS;
  p.ok = ok && lt_handle() != nullptr;
  return p;
}

template <typename T>
static T cfg_get(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr) {
  T v{};
  size_t w = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &v, sizeof(v), &w);
  return v;
}

// One row per algo: 8 words of the opaque algo, then id, tile, stages, splitk, reduction, swizzle, custom, cluster,
// inner shape, workspace bytes, waves x 1000.
constexpr int ROW = 19;
static void put_row(std::vector<int64_t>& rows, const cublasLtMatmulAlgo_t& algo, size_t ws, float waves) {
  for (int i = 0; i < 8; ++i) rows.push_back(static_cast<int64_t>(algo.data[i]));
  rows.push_back(cfg_get<int32_t>(algo, CUBLASLT_ALGO_CONFIG_ID));
  rows.push_back(cfg_get<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_TILE_ID));
  rows.push_back(cfg_get<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID));
  rows.push_back(cfg_get<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM));
  rows.push_back(cfg_get<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME));
  rows.push_back(cfg_get<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING));
  rows.push_back(cfg_get<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION));
  rows.push_back(cfg_get<uint16_t>(algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID));
  rows.push_back(cfg_get<uint16_t>(algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID));
  rows.push_back(static_cast<int64_t>(ws));
  rows.push_back(static_cast<int64_t>(waves * 1000.f));
}

static torch::Tensor rows_tensor(const std::vector<int64_t>& rows) {
  auto t = torch::empty({static_cast<int64_t>(rows.size() / ROW), ROW}, torch::kInt64);
  if (!rows.empty()) memcpy(t.data_ptr<int64_t>(), rows.data(), rows.size() * sizeof(int64_t));
  return t;
}

static bool check(Plan& p, const cublasLtMatmulAlgo_t& algo, int64_t ws_limit, size_t& ws, float& waves) {
  cublasLtMatmulHeuristicResult_t r;
  memset(&r, 0, sizeof(r));
  if (cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.a, p.b, p.c, p.c, &algo, &r) != CUBLAS_STATUS_SUCCESS) return false;
  ws = r.workspaceSize;
  waves = r.wavesCount;
  return static_cast<int64_t>(ws) <= ws_limit;
}

// cublasLtMatmulAlgoGetHeuristic's own candidate list for this shape.
torch::Tensor lt_search(int64_t M, int64_t N, int64_t K, bool f32, int64_t ws_limit, int64_t max_heur) {
  std::vector<int64_t> rows;
  Plan& p = plan((int)M, (int)N, (int)K, f32);
  if (!p.ok) return rows_tensor(rows);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t wsl = static_cast<uint64_t>(ws_limit);
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsl, sizeof(wsl));
  std::vector<cublasLtMatmulHeuristicResult_t> res(static_cast<size_t>(max_heur));
  int nret = 0;
  cublasLtMatmulAlgoGetHeuristic(lt_handle(), p.op, p.a, p.b, p.c, p.c, pref, (int)max_heur, res.data(), &nret);
  cublasLtMatmulPreferenceDestroy(pref);
  for (int i = 0; i < nret; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
    put_row(rows, res[i].algo, res[i].workspaceSize, res[i].wavesCount);
  }
  return rows_tensor(rows);
}

// One matmul with an explicit algo (a CPU int64 row from lt_search). out and x are contiguous, w is [N, K]
// contiguous. 0 on success, else the cublasStatus_t.
int64_t lt_run(torch::Tensor algo_row, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
  const bool f32 = out.scalar_type() == torch::kFloat32;
  Plan& p = plan(M, N, K, f32);
  if (!p.ok) return -1;
  cublasLtMatmulAlgo_t a;
  memcpy(a.data, algo_row.data_ptr<int64_t>(), sizeof(a.data));
  const float alpha = 1.f, beta = 0.f;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  return static_cast<int64_t>(cublasLtMatmul(lt_handle(), p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta,
                                             out.data_ptr(), p.c, out.data_ptr(), p.c, &a,
                                             ws.numel() ? ws.data_ptr() : nullptr, (size_t)ws.numel(), stream));
}

}  // namespace okc_v3_lt

torch::Tensor okc_v3_lt_search(int64_t M, int64_t N, int64_t K, bool f32, int64_t ws_limit, int64_t max_heur) {
  return okc_v3_lt::lt_search(M, N, K, f32, ws_limit, max_heur);
}
int64_t okc_v3_lt_run(torch::Tensor algo_row, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  return okc_v3_lt::lt_run(algo_row, x, w, out, ws);
}
