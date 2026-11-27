// cuBLASLt plan search and launch for Muse Spark Open's dense BF16 projections and FP32 router on Hopper
// (python/sglang/srt/layers/muse_spark/muse_spark_hopper_proj.py): candidate algorithms for the in-place weight layouts, FP32 compute, a plan
// rebuilt from its nine configuration fields (every rank builds the same plan).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <vector>
#include <algorithm>

#define CUBLASLT_CHECK(x) do { const cublasStatus_t s_ = (x); TORCH_CHECK(s_ == CUBLAS_STATUS_SUCCESS, #x " failed ", (int)s_); } while (0)

namespace {
struct LxPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
  std::vector<cublasLtMatmulAlgo_t> algos;
  std::vector<size_t> wsz;
  int64_t m = 0, n = 0, k = 0, f32 = 0, lay = 0;
};
std::vector<LxPlan> lx_plans;
cublasLtHandle_t lx_handle = nullptr;

bool lx_short(cublasLtMatmulAlgoConfigAttributes_t attr) {
  return attr == CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID || attr == CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID;
}
int32_t lx_get(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoConfigAttributes_t attr) {
  size_t got = 0;
  if (lx_short(attr)) {
    uint16_t v = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&a, attr, &v, sizeof(v), &got) != CUBLAS_STATUS_SUCCESS) return -1;
    return (int32_t)v;
  }
  int32_t v = 0;
  if (cublasLtMatmulAlgoConfigGetAttribute(&a, attr, &v, sizeof(v), &got) != CUBLAS_STATUS_SUCCESS) return -1;
  return v;
}
bool lx_set(cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoConfigAttributes_t attr, int32_t v) {
  if (lx_short(attr)) {
    const uint16_t u = (uint16_t)v;
    return cublasLtMatmulAlgoConfigSetAttribute(&a, attr, &u, sizeof(u)) == CUBLAS_STATUS_SUCCESS;
  }
  return cublasLtMatmulAlgoConfigSetAttribute(&a, attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
}
int32_t lx_cap(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  int32_t v = 0;
  size_t got = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &got) != CUBLAS_STATUS_SUCCESS) return 0;
  return v;
}
std::vector<uint32_t> lx_cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  size_t got = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &got) != CUBLAS_STATUS_SUCCESS || got == 0) return {};
  std::vector<uint32_t> v(got / sizeof(uint32_t));
  if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, v.data(), got, &got) != CUBLAS_STATUS_SUCCESS) return {};
  return v;
}
bool lx_same(const cublasLtMatmulAlgo_t& x, const cublasLtMatmulAlgo_t& y) {
  for (int f = 0; f <= 8; ++f)
    if (lx_get(x, (cublasLtMatmulAlgoConfigAttributes_t)f) != lx_get(y, (cublasLtMatmulAlgoConfigAttributes_t)f)) return false;
  return true;
}
bool lx_add(LxPlan& p, const cublasLtMatmulAlgo_t& a, size_t ws, size_t cap) {
  if (p.algos.size() >= cap) return false;
  cublasLtMatmulHeuristicResult_t r{};
  if (cublasLtMatmulAlgoCheck(lx_handle, p.op, p.a, p.b, p.d, p.d, &a, &r) != CUBLAS_STATUS_SUCCESS) return false;
  if (r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > ws) return false;
  for (const auto& b : p.algos)
    if (lx_same(a, b)) return false;
  p.algos.push_back(a);
  p.wsz.push_back(r.workspaceSize);
  return true;
}
void lx_layouts(LxPlan& p) {
  const int64_t m = p.m, n = p.n, k = p.k;
  const bool row = p.lay & 1, wt = (p.lay >> 1) & 1;
  const cudaDataType_t dt = p.f32 ? CUDA_R_32F : CUDA_R_16BF;
  cublasOperation_t ta, tb;
  if (!row) {
    ta = wt ? CUBLAS_OP_N : CUBLAS_OP_T;
    tb = CUBLAS_OP_N;
    if (wt) CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, (uint64_t)n, (uint64_t)k, n));
    else CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, (uint64_t)k, (uint64_t)n, k));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, (uint64_t)k, (uint64_t)m, k));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&p.d, dt, (uint64_t)n, (uint64_t)m, n));
  } else {
    ta = CUBLAS_OP_N;
    tb = wt ? CUBLAS_OP_N : CUBLAS_OP_T;
    const cublasLtOrder_t ord = CUBLASLT_ORDER_ROW;
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, (uint64_t)m, (uint64_t)k, k));
    if (wt) CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, (uint64_t)k, (uint64_t)n, n));
    else CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, (uint64_t)n, (uint64_t)k, k));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&p.d, dt, (uint64_t)m, (uint64_t)n, n));
    for (cublasLtMatrixLayout_t l : {p.a, p.b, p.d})
      CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &ord, sizeof(ord)));
  }
  CUBLASLT_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
}
}

int64_t lx_plan(int64_t m, int64_t n, int64_t k, int64_t f32out, int64_t layout, int64_t ws_bytes, int64_t max_heur,
                int64_t sweep, int64_t cap) {
  if (!lx_handle) CUBLASLT_CHECK(cublasLtCreate(&lx_handle));
  LxPlan p;
  p.m = m; p.n = n; p.k = k; p.f32 = f32out; p.lay = layout;
  lx_layouts(p);
  cublasLtMatmulPreference_t pref = nullptr;
  CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  const uint64_t ws = (uint64_t)ws_bytes;
  CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  std::vector<cublasLtMatmulHeuristicResult_t> res((size_t)std::max<int64_t>(1, max_heur));
  int got = 0;
  const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lx_handle, p.op, p.a, p.b, p.d, p.d, pref, (int)res.size(),
                                                           res.data(), &got);
  cublasLtMatmulPreferenceDestroy(pref);
  std::vector<cublasLtMatmulAlgo_t> heur;
  if (st == CUBLAS_STATUS_SUCCESS) {
    for (int i = 0; i < got; ++i) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
      lx_add(p, res[i].algo, (size_t)ws, (size_t)cap);
      heur.push_back(res[i].algo);
    }
  }
  if (sweep) {
    for (const auto& h : heur) {
      if (!lx_cap(h, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) ||
          !(lx_cap(h, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) continue;
      for (int32_t split : {2, 3, 4, 6, 8}) {
        cublasLtMatmulAlgo_t a = h;
        if (lx_set(a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, split) &&
            lx_set(a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, (int32_t)CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE))
          lx_add(p, a, (size_t)ws, (size_t)cap);
      }
    }
  }
  if (sweep) {
    for (const auto& h : heur) {
      const std::vector<uint32_t> tiles = lx_cap_list(h, CUBLASLT_ALGO_CAP_TILE_IDS);
      for (uint32_t t : tiles) {
        cublasLtMatmulAlgo_t a = h;
        if (lx_set(a, CUBLASLT_ALGO_CONFIG_TILE_ID, (int32_t)t)) lx_add(p, a, (size_t)ws, (size_t)cap);
      }
    }
  }
  lx_plans.push_back(p);
  return (int64_t)lx_plans.size() - 1;
}

int64_t lx_refine(int64_t plan, int64_t i, int64_t ws_bytes, int64_t cap) {
  LxPlan& p = lx_plans.at((size_t)plan);
  const cublasLtMatmulAlgo_t a0 = p.algos.at((size_t)i);
  const size_t before = p.algos.size(), lim = before + (size_t)cap;
  if (lx_cap(a0, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) &&
      (lx_cap(a0, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {
    for (int32_t split : {2, 3, 4, 6, 8}) {
      cublasLtMatmulAlgo_t a = a0;
      if (lx_set(a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, split) &&
          lx_set(a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, (int32_t)CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE))
        lx_add(p, a, (size_t)ws_bytes, lim);
    }
  }
  for (int32_t c : {0, 2, 3, 5, 4, 8, 6}) {
    cublasLtMatmulAlgo_t a = a0;
    if (lx_set(a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, c)) lx_add(p, a, (size_t)ws_bytes, lim);
  }
  if (lx_cap(a0, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT)) {
    cublasLtMatmulAlgo_t a = a0;
    if (lx_set(a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, lx_get(a0, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING) == 1 ? 0 : 1))
      lx_add(p, a, (size_t)ws_bytes, lim);
  }
  for (uint32_t sg : lx_cap_list(a0, CUBLASLT_ALGO_CAP_STAGES_IDS)) {
    cublasLtMatmulAlgo_t a = a0;
    if (lx_set(a, CUBLASLT_ALGO_CONFIG_STAGES_ID, (int32_t)sg)) lx_add(p, a, (size_t)ws_bytes, lim);
  }
  const int32_t cmax = std::min<int32_t>(lx_cap(a0, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX), 7);
  for (int32_t c = 0; c <= cmax; ++c) {
    cublasLtMatmulAlgo_t a = a0;
    if (lx_set(a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, c)) lx_add(p, a, (size_t)ws_bytes, lim);
  }
  return (int64_t)(p.algos.size() - before);
}

int64_t lx_count(int64_t plan) { return (int64_t)lx_plans.at((size_t)plan).algos.size(); }

std::vector<int64_t> lx_info(int64_t plan, int64_t i) {
  const LxPlan& p = lx_plans.at((size_t)plan);
  const cublasLtMatmulAlgo_t& a = p.algos.at((size_t)i);
  std::vector<int64_t> v;
  for (int f = 0; f <= 8; ++f) v.push_back((int64_t)lx_get(a, (cublasLtMatmulAlgoConfigAttributes_t)f));
  v.push_back((int64_t)p.wsz.at((size_t)i));
  v.push_back(p.lay);
  return v;
}

void lx_run(int64_t plan, int64_t i, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  const LxPlan& p = lx_plans.at((size_t)plan);
  const size_t need = p.wsz.at((size_t)i);
  const bool wt = (p.lay >> 1) & 1;
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous() && x.size(0) == p.m && x.size(1) == p.k
              && w.size(0) == (wt ? p.k : p.n) && w.size(1) == (wt ? p.n : p.k) && out.size(0) == p.m
              && out.size(1) == p.n && x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16
              && out.scalar_type() == (p.f32 ? at::kFloat : at::kBFloat16) && (size_t)ws.numel() >= need, "lx_run: operands");
  const float alpha = 1.f, beta = 0.f;
  const bool row = p.lay & 1;
  const void* A = row ? x.data_ptr() : w.data_ptr();
  const void* B = row ? w.data_ptr() : x.data_ptr();
  CUBLASLT_CHECK(cublasLtMatmul(lx_handle, p.op, &alpha, A, p.a, B, p.b, &beta, out.data_ptr(), p.d, out.data_ptr(), p.d,
                              &p.algos.at((size_t)i), need ? ws.data_ptr() : nullptr, need,
                              at::cuda::getCurrentCUDAStream()));
}

int64_t lx_port(int64_t plan, int64_t i, int64_t m, int64_t ws_bytes) {
  cublasLtMatmulAlgo_t a;
  LxPlan p;
  {
    const LxPlan& s = lx_plans.at((size_t)plan);
    a = s.algos.at((size_t)i);
    p.n = s.n; p.k = s.k; p.f32 = s.f32; p.lay = s.lay;
  }
  p.m = m;
  lx_layouts(p);
  if (!lx_add(p, a, (size_t)ws_bytes, 1)) {
    cublasLtMatrixLayoutDestroy(p.a);
    cublasLtMatrixLayoutDestroy(p.b);
    cublasLtMatrixLayoutDestroy(p.d);
    cublasLtMatmulDescDestroy(p.op);
    return -1;
  }
  lx_plans.push_back(p);
  return (int64_t)lx_plans.size() - 1;
}

std::vector<int64_t> lx_dims(int64_t plan) {
  const LxPlan& p = lx_plans.at((size_t)plan);
  return {p.m, p.n, p.k, p.f32, p.lay};
}

int64_t lx_from_cfg(int64_t m, int64_t n, int64_t k, int64_t f32out, int64_t layout, std::vector<int64_t> cfg,
                    int64_t ws_bytes) {
  if (!lx_handle) CUBLASLT_CHECK(cublasLtCreate(&lx_handle));
  TORCH_CHECK(cfg.size() == 9, "lx_from_cfg: nine configuration fields");
  LxPlan p;
  p.m = m; p.n = n; p.k = k; p.f32 = f32out; p.lay = layout;
  lx_layouts(p);
  const cudaDataType_t dt = f32out ? CUDA_R_32F : CUDA_R_16BF;
  cublasLtMatmulAlgo_t a;
  bool ok = cublasLtMatmulAlgoInit(lx_handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, dt, dt,
                                   (int)cfg[0], &a) == CUBLAS_STATUS_SUCCESS;
  for (int f = 1; ok && f <= 8; ++f)
    if (cfg[(size_t)f] >= 0) ok = lx_set(a, (cublasLtMatmulAlgoConfigAttributes_t)f, (int32_t)cfg[(size_t)f]);
  if (!ok || !lx_add(p, a, (size_t)ws_bytes, 1)) {
    cublasLtMatrixLayoutDestroy(p.a);
    cublasLtMatrixLayoutDestroy(p.b);
    cublasLtMatrixLayoutDestroy(p.d);
    cublasLtMatmulDescDestroy(p.op);
    return -1;
  }
  lx_plans.push_back(p);
  return (int64_t)lx_plans.size() - 1;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lx_plan", torch::wrap_pybind_function(lx_plan), "lx_plan");
  m.def("lx_refine", torch::wrap_pybind_function(lx_refine), "lx_refine");
  m.def("lx_count", torch::wrap_pybind_function(lx_count), "lx_count");
  m.def("lx_info", torch::wrap_pybind_function(lx_info), "lx_info");
  m.def("lx_run", torch::wrap_pybind_function(lx_run), "lx_run");
  m.def("lx_port", torch::wrap_pybind_function(lx_port), "lx_port");
  m.def("lx_dims", torch::wrap_pybind_function(lx_dims), "lx_dims");
  m.def("lx_from_cfg", torch::wrap_pybind_function(lx_from_cfg), "lx_from_cfg");
}
