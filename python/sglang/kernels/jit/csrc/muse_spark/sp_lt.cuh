#include <cublasLt.h>
namespace MS8_SPLT_NS {
struct Descs {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t l[7] = {};
  cublasLtMatmulPreference_t pref = nullptr;
  ~Descs() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    for (auto x : l)
      if (x) cublasLtMatrixLayoutDestroy(x);
    if (op) cublasLtMatmulDescDestroy(op);
  }
};
#define MS8_LT(x) if ((x) != CUBLAS_STATUS_SUCCESS) return -1
constexpr uint32_t kAnyIfUnsplit = 1u << 8, kAccumulate = 1u << 9, kPlanOnly = 1u << 10;
// d = x w^T (w [N, K] if w_is_nk else [K, N]), fp32 accum; returns 0 on success. c (kAccumulate) is added in
// fp32 before rounding (c = d rounds the product). splits > 1: d [splits, T, N] fp32 K-slice products.
inline int64_t gemm(TensorView x, TensorView w, TensorView c, TensorView d, TensorView ws, int64_t w_is_nk,
                    int64_t plan_rows, int64_t red_mask, int64_t sm_target, int64_t splits) {
  static const cublasLtHandle_t h = [] {
    cublasLtHandle_t r = nullptr;
    return cublasLtCreate(&r) == CUBLAS_STATUS_SUCCESS ? r : nullptr;
  }();
  if (c.data_ptr() != d.data_ptr() && (c.dtype() != d.dtype() || c.ndim() != 2 || c.size(0) != d.size(0) ||
                                       c.size(1) != d.size(1) || !c.is_contiguous() || !(red_mask & kAccumulate)))
    return -3;
  const bool out_f32 = d.dtype().code == kDLFloat && d.dtype().bits == 32;
  const int64_t T = x.size(0), K = x.size(1) / splits, N = w_is_nk ? w.size(0) : w.size(1), ld = x.size(1);
  const int dn = int(d.ndim()) - 2;
  if (h == nullptr || x.dtype().code != kDLBfloat || w.dtype().code != kDLBfloat ||
      (!out_f32 && d.dtype().code != kDLBfloat) || x.ndim() != 2 || w.ndim() != 2 || dn != (splits > 1) ||
      (w_is_nk ? w.size(1) : w.size(0)) != ld || K * splits != ld || (splits > 1 && (!w_is_nk || !out_f32 ||
      d.size(0) != splits)) || d.size(dn) != T || d.size(dn + 1) != N || !x.is_contiguous() ||
      !w.is_contiguous() || !d.is_contiguous() || plan_rows < 1 || T < 1)
    return -2;
  Descs s;
  cublasLtMatmulHeuristicResult_t res{}, chk{};
  int found = 0;
  const uint32_t mask = uint32_t(red_mask);
  const float alpha = 1.f, beta = (mask & kAccumulate) ? 1.f : 0.f;
  const int32_t sms = int32_t(sm_target);
  const cublasOperation_t ta = w_is_nk ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
  const uint64_t wsz = uint64_t(ws.numel());
  // x, d: column-major layouts l[i], l[i + 1]
  const int32_t nb = int32_t(splits);
  const int64_t sx = K;
  auto batched = [&](cublasLtMatrixLayout_t l, int64_t stride) {
    return nb > 1 && (cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &nb, sizeof(nb)) !=
                          CUBLAS_STATUS_SUCCESS ||
                      cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                                                       sizeof(stride)) != CUBLAS_STATUS_SUCCESS);
  };
  auto xd_layouts = [&](int i, int64_t rows) {
    const int64_t sd = rows * N;
    return cublasLtMatrixLayoutCreate(&s.l[i], CUDA_R_16BF, K, rows, ld) != CUBLAS_STATUS_SUCCESS ||
           cublasLtMatrixLayoutCreate(&s.l[i + 1], out_f32 ? CUDA_R_32F : CUDA_R_16BF, N, rows, N) !=
               CUBLAS_STATUS_SUCCESS || batched(s.l[i], sx) || batched(s.l[i + 1], sd);
  };
  auto pick = [&](int i, uint32_t schemes) -> int64_t {
    MS8_LT(cublasLtMatmulPreferenceSetAttribute(s.pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &schemes,
                                                sizeof(schemes)));
    MS8_LT(cublasLtMatmulAlgoGetHeuristic(h, s.op, s.l[0], s.l[i], s.l[i + 1], s.l[i + 1], s.pref, 1, &res, &found));
    return found < 1 ? -6 : 0;
  };
  MS8_LT(cublasLtMatmulDescCreate(&s.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  MS8_LT(cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  MS8_LT(cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (sms > 0) MS8_LT(cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &sms, sizeof(sms)));
  MS8_LT(cublasLtMatrixLayoutCreate(&s.l[0], CUDA_R_16BF, w_is_nk ? K : N, w_is_nk ? N : K, w_is_nk ? ld : N));
  if (batched(s.l[0], sx)) return -1;
  if (xd_layouts(1, T) || xd_layouts(3, plan_rows)) return -1;
  MS8_LT(cublasLtMatmulPreferenceCreate(&s.pref));
  MS8_LT(cublasLtMatmulPreferenceSetAttribute(s.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
  if (const int64_t rc = pick(3, mask & 0xffu)) return rc;
  if (mask & kAnyIfUnsplit) {
    int32_t sk = 0;
    size_t n = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &n);
    if (sk <= 1) {
      int64_t rows = 1024;
      while (rows < T) rows *= 2;
      if (xd_layouts(5, rows)) return -1;
      if (const int64_t rc = pick(5, CUBLASLT_REDUCTION_SCHEME_NONE)) return rc;
    }
  }
  MS8_LT(cublasLtMatmulAlgoCheck(h, s.op, s.l[0], s.l[1], s.l[2], s.l[2], &res.algo, &chk));
  if (chk.workspaceSize > wsz) return -8;
  if (mask & kPlanOnly) return 0;
  MS8_LT(cublasLtMatmul(h, s.op, &alpha, w.data_ptr(), s.l[0], x.data_ptr(), s.l[1], &beta, c.data_ptr(), s.l[2],
                        d.data_ptr(), s.l[2], &res.algo, ws.data_ptr(), wsz,
                        sglang::host::LaunchKernel::resolve_device(x.device())));
  return 0;
}
}
