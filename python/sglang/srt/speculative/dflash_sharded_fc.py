"""DFlash's context projection `fc` [hidden, K * hidden] as a column shard under tensor parallelism.

Stock keeps `fc` replicated (nn.Linear), so at TP8 every rank reads the whole 671 MB weight (40960 -> 8192) once per
step for the same product. Here each rank keeps only its N / tp output rows of the weight and computes those columns,
and an all-gather rebuilds the row before `hidden_norm` (RMSNorm and the per-layer kv projections need the full row).

Bitwise vs the replicated fc: cuBLAS picks another split-K for the N / tp shape than for the full one, which changes
the K summation order of ~1% of the outputs by 1 ulp. An output element's K order depends only on the split-K count and
the reduction (every algo here steps K in 64-wide tiles), not on the N tile, so the slice runs one of cuBLASLt's own
algos for its shape with the split-K count and reduction scheme of the full shape's algo (heuristic result 0, which
F.linear runs) forced: every gathered column equals stock's bit for bit, at nearly the speed of the slice's own pick
(pinning the full shape's whole algo leaves the narrow slice a few CTAs: 2-5x slower). No usable plan (build failure,
AlgoCheck rejects it): F.linear on the slice (same values up to 1 ulp), logged once.

SGLANG_DFLASH_SHARD_FC=0 keeps the stock replicated fc.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

_LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <cstdlib>
#include <map>
#include <tuple>

namespace dflash_fc_v2 {
struct Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulAlgo_t algo;
  bool ok = false;
};
static std::map<std::tuple<int, long, long, long, long>, Plan> plans;  // (device, m, n_full, n, k)

static bool layouts(Plan& p, long m, long n, long k) {
  cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
  if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t));
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn));
  // out^T [n, m] = W [n, k] . x^T, column-major: W is k x n (ld k), x is k x m (ld k), out is n x m (ld n).
  return cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, k, n, k) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, n, m, n) == CUBLAS_STATUS_SUCCESS;
}

static uint32_t attr(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoConfigAttributes_t which) {
  uint32_t v = 0;
  size_t w = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&a, which, &v, sizeof(v), &w);
  return v;
}

// The full shape's split-K count and reduction scheme (from its heuristic algo 0, which F.linear runs) on an algo for
// the slice: of the slice's own heuristic algos, the one whose split-K is closest to the full's, with the full's
// split-K and reduction forced; the full algo itself on the slice if none passes AlgoCheck.
static Plan& plan(cublasLtHandle_t h, int dev, long m, long n_full, long n, long k, size_t ws) {
  auto key = std::make_tuple(dev, m, n_full, n, k);
  auto it = plans.find(key);
  if (it != plans.end()) return it->second;
  Plan p, full;
  if (layouts(full, m, n_full, k) && layouts(p, m, n, k)) {
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t res[8], chk;
    int got = 0;
    if (cublasLtMatmulAlgoGetHeuristic(h, full.op, full.a, full.b, full.c, full.c, pref, 1, res, &got) ==
            CUBLAS_STATUS_SUCCESS && got > 0) {
      const cublasLtMatmulAlgo_t full_algo = res[0].algo;
      const uint32_t sk = attr(full_algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
      const uint32_t red = attr(full_algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME);
      long best = -1;
      if (cublasLtMatmulAlgoGetHeuristic(h, p.op, p.a, p.b, p.c, p.c, pref, 8, res, &got) != CUBLAS_STATUS_SUCCESS)
        got = 0;
      for (int i = 0; i < got; i++) {
        const long dist = std::labs((long)attr(res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM) - (long)sk);
        cublasLtMatmulAlgo_t a = res[i].algo;
        cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
        cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
        if ((best < 0 || dist < best) &&
            cublasLtMatmulAlgoCheck(h, p.op, p.a, p.b, p.c, p.c, &a, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.workspaceSize <= ws) {
          p.algo = a;
          p.ok = true;
          best = dist;
        }
      }
      if (!p.ok && cublasLtMatmulAlgoCheck(h, p.op, p.a, p.b, p.c, p.c, &full_algo, &chk) == CUBLAS_STATUS_SUCCESS &&
          chk.workspaceSize <= ws) {
        p.algo = full_algo;
        p.ok = true;
      }
    }
    cublasLtMatmulPreferenceDestroy(pref);
  }
  if (full.op) cublasLtMatmulDescDestroy(full.op);
  for (auto l : {full.a, full.b, full.c}) if (l) cublasLtMatrixLayoutDestroy(l);
  return plans.emplace(key, p).first->second;
}

// out [m, n] = x [m, k] @ w[n, k]^T, summed in the order cuBLASLt's [m, n_full, k] product sums. False: no plan (caller
// falls back).
bool gemm(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t n_full) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 &&
              out.scalar_type() == at::kBFloat16 && x.is_contiguous() && w.is_contiguous() && out.is_contiguous());
  const long m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(w.size(1) == k && out.size(0) == m && out.size(1) == n);
  const c10::cuda::CUDAGuard guard(x.device());
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  Plan& p = plan(h, x.get_device(), m, n_full, n, k, (size_t)ws.numel());
  if (!p.ok) return false;
  float one = 1.f, zero = 0.f;
  return cublasLtMatmul(h, p.op, &one, w.data_ptr(), p.a, x.data_ptr(), p.b, &zero, out.data_ptr(), p.c,
                        out.data_ptr(), p.c, &p.algo, ws.data_ptr(), (size_t)ws.numel(),
                        at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS;
}
}  // namespace dflash_fc_v2
"""
_LT_CPP = (
    "namespace dflash_fc_v2 { bool gemm(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t); }\n"
    'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &dflash_fc_v2::gemm); }\n'
)
_WORKSPACE_BYTES = 32 << 20  # torch's cuBLAS workspace on sm90, so the heuristic sees what F.linear's does

_ext = None
_build_error: Optional[str] = None
_build_lock = threading.Lock()
_build_thread: Optional[threading.Thread] = None
_workspaces = {}
_warned = set()


def _build() -> None:
    global _ext, _build_error
    with _build_lock:
        if _ext is not None or _build_error is not None:
            return
        try:
            from torch.utils.cpp_extension import load_inline

            _ext = load_inline(
                "sglang_dflash_sharded_fc_v2",
                cpp_sources=[_LT_SRC, _LT_CPP],
                extra_ldflags=["-lcublasLt"],
                with_cuda=True,
            )
        except Exception as e:  # any build failure: F.linear on the slice
            _build_error = f"{type(e).__name__}: {str(e).strip()[:500]}"
            logger.warning("DFlash sharded fc: cuBLASLt pin failed to build (%s); using F.linear.", _build_error)


def start_build() -> None:
    """Build the cuBLASLt helper in the background (at model construction; the weights load meanwhile)."""
    global _build_thread
    if _build_thread is None and _ext is None:
        _build_thread = threading.Thread(target=_build, name="dflash_sharded_fc_build", daemon=True)
        _build_thread.start()


def _warn_once(key: str, msg: str, *args) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(msg, *args)


def _gather(out: torch.Tensor) -> torch.Tensor:
    from sglang.srt.distributed.communication_op import tensor_model_parallel_all_gather

    return tensor_model_parallel_all_gather(out, dim=-1)


def pinned_linear(x: torch.Tensor, w: torch.Tensor, n_full: int) -> torch.Tensor:
    """x [m, K] @ w [n, K]^T (BF16), summed in the order of the [m, n_full, K] product (columns bitwise == it)."""
    if _ext is None and _build_error is None:
        _build()
    out = torch.empty(x.shape[0], w.shape[0], dtype=x.dtype, device=x.device)
    if _ext is not None and x.dtype == torch.bfloat16 and x.shape[0] > 0:
        ws = _workspaces.get(x.device)
        if ws is None:
            ws = _workspaces[x.device] = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=x.device)
        if _ext.gemm(x.contiguous(), w, out, ws, int(n_full)):
            return out
        _warn_once(f"plan{x.shape[0]}", "DFlash sharded fc: no pinned cuBLASLt plan at m=%d; using F.linear.",
                   int(x.shape[0]))
    return F.linear(x, w)


class ShardedColumnLinear(nn.Module):
    """y = x @ W^T for a bias-free W [out_features, in_features], each TP rank holding W's rows
    [rank * out / tp, (rank + 1) * out / tp); forward gathers the full row on every rank."""

    def __init__(self, in_features: int, out_features: int, tp_rank: int, tp_size: int) -> None:
        super().__init__()
        assert out_features % tp_size == 0, (out_features, tp_size)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.input_size, self.output_size = self.in_features, self.out_features  # ReplicatedLinear's names
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.out_per_rank = self.out_features // self.tp_size
        self.weight = nn.Parameter(torch.empty(self.out_per_rank, self.in_features), requires_grad=False)
        self.weight.weight_loader = self.weight_loader
        self.full_weight_shape = (self.out_features, self.in_features)
        start_build()

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        assert tuple(loaded_weight.shape) == self.full_weight_shape, (tuple(loaded_weight.shape), self.full_weight_shape)
        param.data.copy_(loaded_weight.narrow(0, self.tp_rank * self.out_per_rank, self.out_per_rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from sglang.srt.runtime_context import get_parallel

        tp_size = int(get_parallel().tp_size)
        if tp_size != self.tp_size:
            raise RuntimeError(f"DFlash sharded fc was built for tp_size={self.tp_size} but runs under {tp_size}.")
        lead = x.shape[:-1]
        y = _gather(pinned_linear(x.reshape(-1, self.in_features), self.weight, self.out_features))
        return y.reshape(*lead, self.out_features)
