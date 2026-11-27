# okc: problem=muse_prefill_layer
# Portions derived from vjeux/okc-2026 (https://github.com/vjeux/okc-2026), Copyright vjeux,
# licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified.
"""Candidate (team miketung): SGLang's decoder layer with the routed experts replaced by a hand-written
Hopper wgmma NVFP4 x BF16 grouped GEMM (dequant in registers, exact). Based on SGLang's decoder layer for Muse Spark Open, as one H200 runs it under TP8/EP8, at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f (MuseSpark1xDecoderLayer.forward), with the same modules:

  qkv_gate projection              bf16_gemm_dispatch (cuBLAS on H200)
  FusedQKNorm (Triton)             per-head RMSNorm of q and k, read from the fused projection,
                                   with the interleaved RoPE fused in on sliding layers
  cache store, q to FP8            as FlashAttentionBackend and set_kv_buffer do for an FP8 cache
                                   (cast, then the store_cache JIT kernel at the step's rows)
  flash_attn_with_kvcache (FA3)    paged, causal, window (2047, 0) on sliding layers
  FusedRMSNormGate (JIT)           per-head output norm x sigmoid(gate)
  o projection                     bf16_gemm_dispatch; then the all-reduce (identity here)
  FusedPostNormResidualPreNorm     post-attention norm + residual gate + pre-FFN norm (JIT);
                                   it also writes the FP32 router input up to 8 tokens
  router                           FP32 F.linear up to 8 tokens, above that two BF16 GEMMs
                                   on a hi/lo split of the weight (MuseSpark1xRouter); on a
                                   side stream, overlapping the pooler
  FusedMuseSparkRouting (JIT)      sigmoid, biased top-8, renormalize (on the side stream)
  pooler                           bf16_gemm_dispatch, replicated on every GPU
  pre-expert norm                  MuseSpark1xRMSNorm (F.rms_norm)
  experts                          moe_align_block_size, two moe_wna16_marlin_gemm (W4A16),
                                   silu_and_mul, Triton post-expert norm weighted sum
                                   (MuseSpark1xFp4Experts._forward_marlin); then the
                                   all-reduce (identity here)
  unpooler                         up to 8 tokens, this GPU's 1/8 slice of the weight, then
                                   the all-gather (identity here: zeros in the other columns);
                                   above that, the whole weight (bf16_gemm_dispatch)
  FusedPostNormResidualPreNorm     post-FFN norm + residual gate + the next layer's pre-attention
                                   norm (JIT)

Differs from SGLang:
  * The step's positions, cache rows, FA3 lengths and FA3 scheduler metadata come in with the
    inputs; SGLang builds them once per step for all layers.
  * All-reduces are the identity; the all-gather is a zero pad of the unpooler's output."""

from typing import TypedDict

import types

import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache, get_scheduler_metadata
from sgl_kernel.scalar_type import scalar_types
from torch import nn

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
# nvP switches (A side-stream post-router chain, B FA3 metadata under qkv, C split kv gather)
NVP_A = True
NVP_MAX_T = 1024
SP_BND = True
SP_BND_NST = 3
SP_BND_MAX_T = 1073741824
SP_S = True
NVP_E = True
NVP_FNG = True
# dn lane (work/dn/mk_dn_sp.py): pa4 knobs s1o8r1h40v0j1q0; DN_BIG = pa4 on sliding T > 1024; DN_FULL = pa4 on full layers T >= DN_FULL_MIN_T
DN_BIG = True   # pD2 p8: sliding T >= DN_BIG_MIN_T (c5) on the 4-WG f16 kernel
DN_BIG_MIN_T = 2048   # pD2 p11: sliding T > 1024 on the e-path (pA s2b plumbing)
PA16_SL_BIG_T = 8192   # sliding T >= this on the 4-WG f16 kernel, 1024 < T < this on the 3-WG f16 kernel
DN_FULL = True
DN_ROUTE = True
DN_FULL_MIN_T = 0
NVP_A_MAX_T = 16384   # tP: router post-chain (routing, hist, scatter) on the side stream under the pooler at 16K too
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
AV_QKN = True   # aV QKN: fused qk store + newv on the e-path
AV_PDL = True   # aV PDL: attention PDL-launched behind QKN
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
ROUTER_FP32_MAX_TOKENS = 8
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
# MuseSpark1xFp4Experts' candidates, smallest first.
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


_SP_LT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <vector>
static cublasLtHandle_t okc_lt = nullptr;
static std::vector<cublasLtMatmulAlgo_t> okc_algos;
struct OkcDesc { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; };
static std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, OkcDesc> okc_descs;
static std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, int> okc_ok;   // (idx, M, N, K) -> algo slot or -1
static std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>> okc_spec;     // idx -> (tile, cus, stages, SM count target)

static OkcDesc& okc_desc(int64_t M, int64_t N, int64_t K, int64_t smt = 0) {
  auto key = std::make_tuple(M, N, K, smt);
  auto it = okc_descs.find(key);
  if (it != okc_descs.end()) return it->second;
  OkcDesc d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t T = CUBLAS_OP_T, Nn = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &Nn, sizeof(Nn));
  if (smt > 0) { int32_t s32 = (int32_t)smt; cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &s32, sizeof(s32)); }
  cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, N, M, N);
  return okc_descs.emplace(key, d).first->second;
}

// heuristic at (M, N, K), workspace 0: index of the stored algo whose (tile, custom option, stages) match, or -1
static int64_t okc_find(int64_t M, int64_t N, int64_t K, int64_t tile, int64_t cus, int64_t stages, int64_t smt = 0) {
  if (!okc_lt) cublasLtCreate(&okc_lt);
  OkcDesc& d = okc_desc(M, N, K, smt);
  cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
  uint64_t w = 0; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &w, sizeof(w));
  std::vector<cublasLtMatmulHeuristicResult_t> res(64); int n = 0;
  cublasLtMatmulAlgoGetHeuristic(okc_lt, d.op, d.a, d.b, d.c, d.c, pref, 64, res.data(), &n);
  cublasLtMatmulPreferenceDestroy(pref);
  for (int i = 0; i < n; ++i) {
    int t = 0, c = 0, s = 0, sk = 0; size_t sz;
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &c, sizeof(c), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &s, sizeof(s), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);
    if (t == tile && c == cus && s == stages && sk <= 1 && res[i].workspaceSize == 0) {
      okc_algos.push_back(res[i].algo);
      return (int64_t)okc_algos.size() - 1;
    }
  }
  return -1;
}

int64_t okc_lt_pick2(int64_t M, int64_t N, int64_t K, int64_t tile, int64_t cus, int64_t stages, int64_t smt) {
  if (okc_find(M, N, K, tile, cus, stages, smt) < 0) return -1;
  okc_spec.emplace_back(tile, cus, stages, smt);
  return (int64_t)okc_spec.size() - 1;
}

int64_t okc_lt_pick(int64_t M, int64_t N, int64_t K, int64_t tile, int64_t cus, int64_t stages) {
  if (okc_find(M, N, K, tile, cus, stages) < 0) return -1;
  okc_spec.emplace_back(tile, cus, stages, 0);
  return (int64_t)okc_spec.size() - 1;
}

// true if the algo config of pick idx is in the heuristic's list at (M, N, K) (workspace 0): picked again per M, once
bool okc_lt_ok(int64_t idx, int64_t M, int64_t N, int64_t K) {
  if (idx < 0 || idx >= (int64_t)okc_spec.size()) return false;
  auto key = std::make_tuple(idx, M, N, K);
  auto it = okc_ok.find(key);
  if (it != okc_ok.end()) return it->second >= 0;
  auto sp = okc_spec[idx];
  int64_t slot = okc_find(M, N, K, std::get<0>(sp), std::get<1>(sp), std::get<2>(sp), std::get<3>(sp));
  okc_ok[key] = (int)slot;
  return slot >= 0;
}

void okc_lt_mm(int64_t idx, torch::Tensor X, torch::Tensor W, torch::Tensor D) {
  const int64_t M = X.size(0), K = X.size(1), N = W.size(0);
  TORCH_CHECK(okc_lt_ok(idx, M, N, K), "okc_lt_mm: no algo");
  const int slot = okc_ok[std::make_tuple(idx, M, N, K)];
  OkcDesc& d = okc_desc(M, N, K, std::get<3>(okc_spec[idx]));
  float alpha = 1.f, beta = 0.f;
  TORCH_CHECK(cublasLtMatmul(okc_lt, d.op, &alpha, W.data_ptr(), d.a, X.data_ptr(), d.b, &beta, D.data_ptr(), d.c, D.data_ptr(), d.c,
                             &okc_algos[slot], nullptr, 0, at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS, "okc_lt_mm failed");
}
"""
_SP_LT_EXT = None
# bucket -> (reference M of the census, {(N, K): (tile id, custom option, stages id)}); census: work/muse_prefill_layer/sP/lt_dense.py
_SP_LT_PICKS = {16: (16384, {(8192, 1024): (201, 2, 35), (4096, 8192): (29, 1, 35), (8192, 4096): (197, 2, 35)}), 3: (3012, {(4096, 8192): (24, 7, 35), (8192, 4096): (423, 5, 35)})}
# tP (10-31): extra picks from the lt_dense census (qkv at 3012/16K: workspace-0 algos, no stream-K memset node; bucket 0 = 512 <= T < 2048)
# pJ C1 (11-02): the 16K qkv cuBLASLt pin (bucket 16, (2304, 8192)) removed: gap-timed LOO on S2 shows it HARMFUL at c5
# (removal c5 +0.14 / +0.11%, first-turn load +0.08 / +0.05%); every other rider of S2 and QFGF measured KEEP (pJ/NOTES.md).
_SP_LT_PICKS.setdefault(3, (3012, {}))[1][(2304, 8192)] = (496, 7, 35)
_SP_LT_PICKS.setdefault(0, (753, {}))[1][(8192, 4096)] = (20, 3, 35)
_SP_LT_PICKS.setdefault(0, (753, {}))[1][(8192, 1024)] = (20, 3, 35)
_SP_LT_IDX = {}
# pF FLT (11-01): SM-count-targeted qkv picks (gbench g1b 1101-172349-wz63, gb2 1101-173149-4hkh): mode -> {bucket: (ref M,
# {(N, K): (tile, cus, stages, smt)})}. full: window == 0, the side-stream old-KV gather gets 132 - smt SMs under the qkv GEMM
# (c1 qkv||gather 48.9 -> 43.1 us, c3 184.1 -> 167.9). sl (FLT2): sliding 2048 <= T <= 4096 gather moved under the qkv.
FLT = True
FLT_MAX_T = 4096
FLT_MIN_KEYS = 32768
_SP_LT_X = {"full": {0: (753, {(2304, 8192): (20, 3, 35, 112)}), 3: (3012, {(2304, 8192): (24, 7, 35, 116)})},
            "sl": {3: (3012, {(2304, 8192): (413, 5, 35, 128)})}}
_SP_LT_XIDX = {}


def _sp_lt_ext():
    global _SP_LT_EXT
    if _SP_LT_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _SP_LT_EXT = load_inline("okc_sp_lt3_m962f", cpp_sources=_SP_LT_CPP, functions=["okc_lt_pick", "okc_lt_pick2", "okc_lt_ok", "okc_lt_mm"],
                                 with_cuda=True, extra_ldflags=["-lcublasLt"], extra_cflags=["-O3"], verbose=False)
    return _SP_LT_EXT


def _sp_lt_prepare():
    ext = _sp_lt_ext()
    for b, (mref, pk) in _SP_LT_PICKS.items():
        for (n, k), (t, c, st) in pk.items():
            i = ext.okc_lt_pick(mref, n, k, t, c, st)
            if i >= 0:
                _SP_LT_IDX[(b, n, k)] = i
    for md, bk in _SP_LT_X.items():
        if (md == "full" and not FLT) or (md == "sl"):
            continue
        for b, (mref, pk) in bk.items():
            for (n, k), (t, c, st, smt) in pk.items():
                i = ext.okc_lt_pick2(mref, n, k, t, c, st, smt)
                if i >= 0:
                    _SP_LT_XIDX[(md, b, n, k)] = i


def _gemm(x, w, mode=None):
    if mode is not None and _SP_LT_XIDX and x.dim() == 2 and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous():
        t = x.shape[0]
        b = 16 if t >= 8192 else 3 if t >= 2048 else (0 if t >= 512 else None)
        i = _SP_LT_XIDX.get((mode, b, w.shape[0], w.shape[1]))
        if i is not None and x.shape[1] == w.shape[1] and _SP_LT_EXT.okc_lt_ok(i, t, w.shape[0], w.shape[1]):
            out = torch.empty((t, w.shape[0]), dtype=torch.bfloat16, device=x.device)
            _SP_LT_EXT.okc_lt_mm(i, x, w, out)
            return out
    if _SP_LT_IDX and x.dim() == 2 and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous():
        t = x.shape[0]
        b = 16 if t >= 8192 else 3 if t >= 2048 else (0 if (0 in _SP_LT_PICKS and t >= 512) else None)
        i = _SP_LT_IDX.get((b, w.shape[0], w.shape[1]))
        if i is not None and x.shape[1] == w.shape[1] and _SP_LT_EXT.okc_lt_ok(i, t, w.shape[0], w.shape[1]):
            out = torch.empty((t, w.shape[0]), dtype=torch.bfloat16, device=x.device)
            _SP_LT_EXT.okc_lt_mm(i, x, w, out)
            return out
    return _bf16_gemm_dispatch_impl(x, w, None)


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


def _marlin_bank(weights):
    """The local experts in Marlin's layout, via SGLang's own loader step."""
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


# ---------------------------------------------------------------------------------------------
# NVFP4 W4A16 grouped expert GEMMs, v2: warp-specialized (1 producer warp + 2 consumer warpgroups),
# mbarrier cp.async pipeline, persistent CTAs over (token tile, 256-row tile) units, variable token
# tile width (16..128), weights dequantized in registers straight into wgmma A fragments (exact).


def _mma_src(n):
    na = n // 2
    outs = ", ".join(f"%{i}" for i in range(na))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(na))
    return (
        f"__device__ __forceinline__ void mma_n{n}(float* d, const uint32_t* a, uint64_t desc, uint32_t sd) {{\n"
        f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 5}, 0;\\n'
        f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{%{na},%{na + 1},%{na + 2},%{na + 3}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n"\n'
        f'  : {cons}\n  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));\n}}\n')


_NS = (128,)

_CU_SRC2 = r"""#define EF 1
#define EFI 1
#define FENCE_ALL 1
#define NSTAGE 7
#define EF
#define EFI
#define FENCE_ALL

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#define KDIM 4096
#define NCHUNK 64
#define BMAX 128
#define STG_OFF (NSTAGE * STAGE_BYTES + 256)  // per-warp 2-KB epilogue staging (8 warps)
#define B_BYTES (BMAX * 128)
#define W_BYTES (16 * 512)
#define S_BYTES (16 * 256)
#define STAGE_BYTES (B_BYTES + W_BYTES + S_BYTES)
#define NTHREADS 384
#define TILE_ELEMS (NCHUNK * BMAX * 64)  // one token tile in the tiled layout: [64 chunks][128 rows][64], 128-B swizzled

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(a), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t par) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(a), "r"(par) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
// scale byte t of w (a normal or zero E4M3, sign 0) -> bf16x2 broadcast of scale * 2^118
// scales pre-expanded in prepare to 16-bit bf16 (scale * 2^118), 4 per row (one per k16 block t)
__device__ __forceinline__ uint32_t sc32(uint4 w, int t) { return t == 0 ? w.x : t == 1 ? w.y : t == 2 ? w.z : w.w; }
__device__ __forceinline__ uint32_t sc16(uint2 w, int t) {
  return prmt(t < 2 ? w.x : w.y, 0u, (t & 1) ? 0x3232u : 0x1010u);
}
__device__ __forceinline__ uint32_t sc_bcast(uint32_t w, int t) {
  uint32_t x = prmt(w, 0u, (uint32_t)(t | 0x40 | (t << 8) | 0x4000));
  return (x << 4) + 0x77007700u;
}
// q: 8 e2m1 codes placed so that fragment j's bf16x2 (value * 2^-126, sign at 15/31, e1 e0 m at 8:6 and
// 24:22) is a rotate + mask: j = 0, 1, 2 rotate right by 0, 4, 10; j = 3 merges rotates by 6 and 14.
__device__ __forceinline__ uint32_t rotr(uint32_t q, int s) { return __funnelshift_r(q, q, s); }
__device__ __forceinline__ void dq4(uint32_t q, uint32_t sr, uint32_t sr8, uint32_t* a) {
  const uint32_t P = 0x81C081C0u;
  a[0] = bmul2(q & P, sr);
  a[1] = bmul2(rotr(q, 4) & P, sr8);
  a[2] = bmul2(rotr(q, 10) & P, sr);
  a[3] = bmul2((rotr(q, 6) & 0x81808180u) | (rotr(q, 14) & 0x00400040u), sr8);
}

%MMA%

__device__ __forceinline__ void stsm4t(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t pk2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v);
}
#define STG_I(p, v) stg_ef(p, v)
__device__ __forceinline__ void stg_ef(void* p, uint4 v) {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v;
}
struct TileInfo { int e, start, n, pad; };


#ifndef SMALL_N
#define SMALL_N 32
#define NF_MIN 0
#endif
__device__ __forceinline__ void consume_unit(float (&acc)[2][64], uint8_t* smem, uint32_t sbase, uint32_t bar_full,
                                             uint32_t bar_empty, int& stage, uint32_t& phase, int cw, int warp, int lane) {
  uint32_t a[2][2][4][4];
  int prev = -1;
  const int slab0 = cw * 8 + warp;
#pragma unroll 1
  for (int c = 0; c < NCHUNK; c += 2) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      mbar_wait(bar_full + stage * 8, phase);
      const uint8_t* st = smem + stage * STAGE_BYTES;
      uint4 q[2];
      uint4 s_r[2], s_r8[2];
#pragma unroll
      for (int u = 0; u < 2; u++) {
        int slab = slab0 + u * 4;
        const uint32_t sa = sbase + stage * STAGE_BYTES;
        q[u] = lds128(sa + B_BYTES + slab * 512 + lane * 16);
        s_r[u] = lds128(sa + B_BYTES + W_BYTES + slab * 256 + (lane >> 2) * 16);
        s_r8[u] = lds128(sa + B_BYTES + W_BYTES + slab * 256 + ((lane >> 2) + 8) * 16);
      }
      const uint32_t bd = sbase + stage * STAGE_BYTES;
      // the whole stage's dequant first (8 independent chains), while the previous stage's MMAs run
#pragma unroll
      for (int t = 0; t < 4; t++)
#pragma unroll
        for (int u = 0; u < 2; u++) {
          uint32_t qt = t == 0 ? q[u].x : t == 1 ? q[u].y : t == 2 ? q[u].z : q[u].w;
          dq4(qt, sc32(s_r[u], t), sc32(s_r8[u], t), a[h][u][t]);
        }
      wg_fence();
#pragma unroll
      for (int t = 0; t < 4; t++) {
        const uint64_t desc = make_desc(bd + t * 32);
#pragma unroll
        for (int u = 0; u < 2; u++) mma_n128(acc[u], a[h][u][t], desc, (c + h + t) ? 1u : 0u);
      }
      wg_commit();
      wg_wait<1>();
      if (prev >= 0) { __syncwarp(); if (lane == 0) mbar_arrive(bar_empty + prev * 8); }
      prev = stage;
      if (++stage == NSTAGE) { stage = 0; phase ^= 1; }
    }
  }
  wg_wait<0>();
  __syncwarp();
  if (lane == 0) mbar_arrive(bar_empty + prev * 8);
}

// Token tiles of <= 32 rows: the same dequantized fragments into mma.sync m16n8k16 (no 128-wide wgmma),
// B fragments by ldmatrix from the swizzled tile; results land in acc[u][nb * 4 + i] (the wgmma layout).
__device__ __forceinline__ void consume_small(float (&acc)[2][64], uint8_t* smem, uint32_t sbase, uint32_t bar_full,
                                              uint32_t bar_empty, int& stage, uint32_t& phase, int cw, int warp, int lane, int n) {
#pragma unroll
  for (int u = 0; u < 2; u++)
#pragma unroll
    for (int i = 0; i < SMALL_N / 2; i++) acc[u][i] = 0.f;
  const int slab0 = cw * 8 + warp;
  const bool two = n > 16;
  const int mrow = (lane & 7) + ((lane >> 4) << 3), mpiece = (lane >> 3) & 1;
  // two chunks per step: all smem reads first, then the (independent) dequant + mma work, for ILP
#pragma unroll 1
  for (int c = 0; c < NCHUNK; c += 2) {
    const int stg0 = stage;
    uint4 q[2][2];
    uint2 s_r[2][2], s_r8[2][2];
    uint32_t b[2][4][2][4];
    mbar_wait(bar_full + stage * 8, phase);
    const uint32_t bd0 = sbase + stage * STAGE_BYTES;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t bd = bd0 + (h ? 4096 : 0), wd = bd0 + (h ? 8192 : B_BYTES), sd = bd0 + B_BYTES + W_BYTES + (h ? 2048 : 0);
#pragma unroll
      for (int u = 0; u < 2; u++) {
        int slab = slab0 + u * 4;
        q[h][u] = lds128(wd + slab * 512 + lane * 16);
        s_r[h][u] = lds64(sd + slab * 128 + (lane >> 2) * 8);
        s_r8[h][u] = lds64(sd + slab * 128 + ((lane >> 2) + 8) * 8);
      }
#pragma unroll
      for (int t = 0; t < 4; t++)
#pragma unroll
        for (int pr = 0; pr < 2; pr++) {
          if (pr == 0 || two) {
            int nn = pr * 16 + mrow, piece = t * 2 + mpiece;
            uint32_t addr = bd + nn * 128 + ((piece ^ (nn & 7)) << 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b[h][t][pr][0]), "=r"(b[h][t][pr][1]), "=r"(b[h][t][pr][2]), "=r"(b[h][t][pr][3]) : "r"(addr));
          } else {
            b[h][t][pr][0] = b[h][t][pr][1] = b[h][t][pr][2] = b[h][t][pr][3] = 0u;
          }
        }
    }
    if (++stage == NSTAGE) { stage = 0; phase ^= 1; }
    // the stage (both chunks) has been read into registers: hand it back
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_empty + stg0 * 8);
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int t = 0; t < 4; t++)
#pragma unroll
        for (int u = 0; u < 2; u++) {
          uint32_t qt = t == 0 ? q[h][u].x : t == 1 ? q[h][u].y : t == 2 ? q[h][u].z : q[h][u].w;
          uint32_t a[4];
          dq4(qt, sc16(s_r[h][u], t), sc16(s_r8[h][u], t), a);
#pragma unroll
          for (int nb = 0; nb < 4; nb++) {
            if (nb >= 2 && !two) continue;
            float* d = &acc[u][nb * 4];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[h][t][nb >> 1][(nb & 1) * 2]), "r"(b[h][t][nb >> 1][(nb & 1) * 2 + 1]));
          }
        }
  }
}

__device__ __forceinline__ void unit_decode(int u, int nw, int sA, int sB, int sC, bool& g1, int& ti, int& rt) {
  const int nA = sC - sB, tot = sC + nA / 2;
  if (tot > NF_MIN) {
    if (u < nA) { g1 = true; ti = nw + (u >> 5); rt = u & 31; return; }
    u -= nA;
    if (u < sA) { g1 = true; ti = u >> 5; rt = u & 31; }
    else if (u < sB) { g1 = false; ti = (u - sA) >> 4; rt = (u - sA) & 15; }
    else { g1 = false; ti = nw + ((u - sB) >> 4); rt = (u - sB) & 15; }
    return;
  }
  if (u < sA) { g1 = true; ti = u >> 5; rt = u & 31; }
  else if (u < sB) { g1 = false; ti = (u - sA) >> 4; rt = (u - sA) & 15; }
  else if (u < sC) { g1 = true; ti = nw + ((u - sB) >> 5); rt = (u - sB) & 31; }
  else { g1 = false; ti = nw + ((u - sC) >> 4); rt = (u - sC) & 15; }
}

struct MoeArgs {
  const __nv_bfloat16* x;      // gathered expert input, tiled layout (TILE_ELEMS per token tile)
  __nv_bfloat16* inter;        // gate/up output, same tiled layout
  __nv_bfloat16* y;            // [T * 8, 4096] by route
  const uint4* w1; const uint8_t* s1; const float* gs1;
  const uint4* w2; const uint8_t* s2; const float* gs2;
  const int* sorted_route; const TileInfo* tiles; const int* num_tiles; int* done1;
  size_t s_half1, s_half2;     // byte offset of the 16-bit scale copy (narrow tiles) in s1 / s2
};

// One persistent launch for both expert GEMMs: units [0, 32 * tiles) are gate/up (256-row tiles of the
// 8192 rows, SiLU fused), then [.., + 16 * tiles) down; a down unit waits until its token tile's 32 gate/up
// units have stored their rows (done1 counter).
__global__ void __launch_bounds__(NTHREADS, 1) moe_ws_kernel(const MoeArgs args) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = smem_u32(smem);
  const uint32_t bar_full = sbase + NSTAGE * STAGE_BYTES;
  const uint32_t bar_empty = bar_full + NSTAGE * 8;
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; s++) { mbar_init(bar_full + s * 8, 1); mbar_init(bar_empty + s * 8, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int ntiles = *args.num_tiles;
  // unit order: gate/up then down for the wgmma-width tiles (the first nw tiles), then the same for the
  // narrow (<= SMALL_N) tiles, so every CTA gets about the same mix of long and short units
  const int nw = args.num_tiles[1];
  const int sA = nw * 32, sB = sA + nw * 16, sC = sB + (ntiles - nw) * 32;
  const int total = sC + (ntiles - nw) * 16;
  int stage = 0;
  uint32_t phase = 0;
  if (tid >= 256) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    const int p = tid - 256;
    if (p != 0) return;
    for (int u = blockIdx.x; u < total; u += gridDim.x) {
      bool g1; int ti, rt;
      unit_decode(u, nw, sA, sB, sC, g1, ti, rt);
      const int nslab = g1 ? 512 : 256;
      const TileInfo tf = args.tiles[ti];
      if (!g1) {
        // wait for the gate/up units of this token tile; their generic stores -> our async-proxy reads
        while (*(volatile int*)(args.done1 + ti) < 64) __nanosleep(64);
        __threadfence();
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      const uint8_t* tsrc = (const uint8_t*)((g1 ? args.x : args.inter) + (size_t)ti * TILE_ELEMS);
      const uint32_t tbytes = (uint32_t)((min(tf.n, BMAX) + 7) & ~7) * 128;
      const size_t ublk = (size_t)tf.e * (nslab / 16) + rt;
      const uint8_t* wsrc = (const uint8_t*)(g1 ? args.w1 : args.w2) + ublk * NCHUNK * W_BYTES;
      const bool narrow = tf.n <= SMALL_N;
      const uint8_t* ssrc = narrow ? (g1 ? args.s1 + args.s_half1 : args.s2 + args.s_half2) + ublk * NCHUNK * (S_BYTES / 2)
                                   : (g1 ? args.s1 : args.s2) + ublk * NCHUNK * S_BYTES;
      const uint32_t sbytes = narrow ? S_BYTES / 2 : S_BYTES;
      const int c0 = (rt * 2 + ti * 17) & (NCHUNK - 1) & ~(int)narrow;
      const int cstep = narrow ? 2 : 1;
#pragma unroll 1
      for (int cl = 0; cl < NCHUNK; cl += cstep) {
        const int c = (cl + c0) & (NCHUNK - 1);
        mbar_wait(bar_empty + stage * 8, phase ^ 1);
        const uint32_t base = sbase + stage * STAGE_BYTES, fb = bar_full + stage * 8;
        if (narrow) {
          // two chunks per stage: tokens at 0 / 4 KB, weights at 16 KB / 8 KB, scales at 24 KB / 26 KB
          expect_tx(fb, 2 * (tbytes + W_BYTES + sbytes));
          bulk_g2s(base, tsrc + (size_t)c * (BMAX * 128), tbytes, fb);
          bulk_g2s(base + 4096, tsrc + (size_t)(c + 1) * (BMAX * 128), tbytes, fb);
          bulk_g2s(base + B_BYTES, wsrc + (size_t)c * W_BYTES, W_BYTES, fb);
          bulk_g2s(base + 8192, wsrc + (size_t)(c + 1) * W_BYTES, W_BYTES, fb);
          bulk_g2s(base + B_BYTES + W_BYTES, ssrc + (size_t)c * sbytes, sbytes, fb);
          bulk_g2s(base + B_BYTES + W_BYTES + 2048, ssrc + (size_t)(c + 1) * sbytes, sbytes, fb);
        } else {
          expect_tx(fb, tbytes + W_BYTES + sbytes);
          bulk_g2s(base, tsrc + (size_t)c * (BMAX * 128), tbytes, fb);
          bulk_g2s(base + B_BYTES, wsrc + (size_t)c * W_BYTES, W_BYTES, fb);
          bulk_g2s(base + B_BYTES + W_BYTES, ssrc + (size_t)c * sbytes, sbytes, fb);
        }
        if (++stage == NSTAGE) { stage = 0; phase ^= 1; }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int u = blockIdx.x; u < total; u += gridDim.x) {
    bool g1; int ti, rt;
    unit_decode(u, nw, sA, sB, sC, g1, ti, rt);
    const TileInfo tf = args.tiles[ti];
    float acc[2][64];
    if (tf.n <= SMALL_N) consume_small(acc, smem, sbase, bar_full, bar_empty, stage, phase, cw, warp, lane, tf.n);
    else
    consume_unit(acc, smem, sbase, bar_full, bar_empty, stage, phase, cw, warp, lane);
    const float g = (g1 ? args.gs1 : args.gs2)[tf.e] * 256.0f;
    // epilogue: fragments -> per-warp smem staging via stmatrix.trans (one 16-B row per token), then 16-B stores
    const uint32_t stg = sbase + STG_OFF + (cw * 4 + warp) * 2048;
    if (g1) {
#pragma unroll
      for (int q = 0; q < 2; q++) {
        const int f0 = (rt * 16 + cw * 8 + q * 4 + warp) * 8;  // this warp's 8 output features
        __syncwarp();
#pragma unroll
        for (int s4 = 0; s4 < 4; s4++) {
          uint32_t r[4];
#pragma unroll
          for (int m = 0; m < 4; m++) {
            const int jj = s4 * 4 + m;
            float a0 = acc[q][jj * 4] * g, a1 = acc[q][jj * 4 + 1] * g, b0 = acc[q][jj * 4 + 2] * g, b1 = acc[q][jj * 4 + 3] * g;
            r[m] = pk2(a0 / (1.f + __expf(-a0)) * b0, a1 / (1.f + __expf(-a1)) * b1);
          }
          stsm4t(stg + ((s4 * 4 + (lane >> 3)) * 8 + (lane & 7)) * 16, r[0], r[1], r[2], r[3]);
        }
        __syncwarp();
        __nv_bfloat16* ib = args.inter + (size_t)ti * TILE_ELEMS + (size_t)(f0 >> 6) * BMAX * 64;
        const int fj = (f0 >> 3) & 7;
#pragma unroll
        for (int t = 0; t < 4; t++) {
          const int col = lane + 32 * t;
          if (col < tf.n) STG_I(ib + col * 64 + ((fj ^ (col & 7)) << 3), lds128(stg + col * 16));
        }
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
      __threadfence();
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + cw) : "memory");
      // one thread publishes the warpgroup's rows: the barrier orders them before its (cumulative) gpu fence
      if ((tid & 127) == 0) { __threadfence(); atomicAdd(args.done1 + ti, 1); }
    } else {
#pragma unroll
      for (int q = 0; q < 2; q++) {
        const int r0 = (rt * 16 + cw * 8 + q * 4 + warp) * 16;  // this warp's 16 output rows
#pragma unroll
        for (int ch = 0; ch < 2; ch++) {
          if (ch * 64 >= tf.n) break;
          __syncwarp();
#pragma unroll
          for (int s4 = 0; s4 < 4; s4++) {
            uint32_t rr[4];
#pragma unroll
            for (int m = 0; m < 4; m++) {
              const int jj = ch * 8 + s4 * 2 + (m >> 1), hi = (m & 1) * 2;
              rr[m] = pk2(acc[q][jj * 4 + hi] * g, acc[q][jj * 4 + hi + 1] * g);
            }
            const int m = lane >> 3;
            stsm4t(stg + ((s4 * 2 + (m >> 1)) * 8 + (lane & 7)) * 32 + (m & 1) * 16, rr[0], rr[1], rr[2], rr[3]);
          }
          __syncwarp();
#pragma unroll
          for (int t = 0; t < 4; t++) {
            const int p = lane + 32 * t, cl = p >> 1, col = ch * 64 + cl;
            if (col < tf.n) {
              const int route = args.sorted_route[tf.start + col];
              stg_ef(args.y + (size_t)route * 4096 + r0 + (p & 1) * 8, lds128(stg + p * 16));
            }
          }
        }
      }
    }
  }
}

// Routing prep, two launches of G blocks (PREP_CHUNK routes each): block histograms, then each block
// takes its offsets, block 0 writes the token-tile list (full 128 tiles first, then the remainders,
// largest first), and every block scatters its route ids to their expert-sorted positions.
#define PREP_CHUNK 4096
__device__ __forceinline__ int warp_slot(int e, int* ctr) {
  // warp-aggregated atomicAdd(&ctr[e], 1) for lanes with a local e (others pass e < 0 / >= 32)
  const unsigned lane = threadIdx.x & 31;
  unsigned m = __match_any_sync(0xffffffffu, e);
  int leader = __ffs(m) - 1;
  int base = 0;
  if ((unsigned)e < 32u && lane == (unsigned)leader) base = atomicAdd(&ctr[e], __popc(m));
  base = __shfl_sync(0xffffffffu, base, leader);
  return base + __popc(m & ((1u << lane) - 1));
}

__global__ void __launch_bounds__(1024) moe_hist_kernel(const int* __restrict__ topk, const int* __restrict__ lsp,
                                                        int* __restrict__ ids, int nroutes, int* __restrict__ bh) {
  __shared__ int cnt[32];
  const int ls = *lsp;
  if (threadIdx.x < 32) cnt[threadIdx.x] = 0;
  __syncthreads();
  const int lo = blockIdx.x * PREP_CHUNK, hi = min(nroutes, lo + PREP_CHUNK);
  for (int i0 = lo; i0 < hi; i0 += blockDim.x) {
    int i = i0 + threadIdx.x;
    int e = -1;
    if (i < hi) {
      e = (topk[i] - ls) & 255;  // (topk - local_start) mod 256, then the expert map (local iff < 32)
      if (e >= 32) e = -1;
      ids[i] = e;
    }
    warp_slot(e, cnt);
  }
  __syncthreads();
  if (threadIdx.x < 32) bh[blockIdx.x * 32 + threadIdx.x] = cnt[threadIdx.x];
}

__global__ void __launch_bounds__(1024) moe_scatter_kernel(const int* __restrict__ ids, int nroutes, const int* __restrict__ bh,
                                                           int* __restrict__ sorted_route, TileInfo* __restrict__ tiles,
                                                           int* __restrict__ num_tiles, int* __restrict__ done1, int max_tiles) {
  __shared__ int cnt[32], off[32], cur[32], fullbase[32], part_order[32];
  const int tid = threadIdx.x, G = gridDim.x;
  if (tid < 32) {
    int tot = 0, before = 0;
    for (int b = 0; b < G; b++) { int v = bh[b * 32 + tid]; tot += v; if (b < blockIdx.x) before += v; }
    cnt[tid] = tot;
    // exclusive scan over experts
    int x = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, d); if (tid >= d) x += y; }
    off[tid] = x - tot;
    cur[tid] = x - tot + before;
    int nf = tot / BMAX, fx = nf;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffffu, fx, d); if (tid >= d) fx += y; }
    fullbase[tid] = fx - nf;
  }
  __syncthreads();
  if (blockIdx.x == 0) {
    for (int i = tid; i < max_tiles; i += blockDim.x) done1[i] = 0;
    if (tid < 32) {
      int e = tid, nf = cnt[e] / BMAX;
      for (int k = 0; k < nf; k++) {
        TileInfo t; t.e = e; t.start = off[e] + k * BMAX; t.n = BMAX; t.pad = 0;
        tiles[fullbase[e] + k] = t;
      }
    }
    if (tid < 32) {
      // partial tiles, largest remainder first (ties by expert), ranked in parallel
      const int f = fullbase[31] + cnt[31] / BMAX;
      const int e = tid, r = cnt[e] % BMAX;
      int rank = 0;
#pragma unroll 4
      for (int e2 = 0; e2 < 32; e2++) {
        const int r2 = __shfl_sync(0xffffffffu, r, e2);
        rank += (r2 > r) || (r2 == r && e2 < e);
      }
      const unsigned has = __ballot_sync(0xffffffffu, r != 0), wide = __ballot_sync(0xffffffffu, r > SMALL_N);
      if (r) {
        TileInfo t; t.e = e; t.start = off[e] + (cnt[e] / BMAX) * BMAX; t.n = r; t.pad = 0;
        tiles[f + rank] = t;
      }
      if (tid == 0) { num_tiles[0] = f + __popc(has); num_tiles[1] = f + __popc(wide); }
    }
  }
  const int lo = blockIdx.x * PREP_CHUNK, hi = min(nroutes, lo + PREP_CHUNK);
  for (int i0 = lo; i0 < hi; i0 += blockDim.x) {
    int i = i0 + tid;
    int e = i < hi ? ids[i] : -1;
    if ((unsigned)e >= 32u) e = -1;
    int pos = warp_slot(e, cur);
    if (e >= 0) sorted_route[pos] = i;
  }
}

// x rows -> tiled layout: block = 8 rows (a warp each) of one token tile
__global__ void __launch_bounds__(256) moe_gather_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ sorted_route,
                                                         const TileInfo* __restrict__ tiles, const int* __restrict__ num_tiles,
                                                         __nv_bfloat16* __restrict__ xs, const __nv_bfloat16* __restrict__ nw,
                                                         float eps) {
  const int nunits = *num_tiles * 16;
  for (int u = blockIdx.x; u < nunits; u += gridDim.x) {
  const int ti = u >> 4;
  const TileInfo tf = tiles[ti];
  const int r = (u & 15) * 8 + (threadIdx.x >> 5);
  if (r >= tf.n) continue;
  const int lane = threadIdx.x & 31;
  const uint4* src = (const uint4*)(x + (size_t)(sorted_route[tf.start + r] >> 3) * KDIM);
  uint4* dst = (uint4*)(xs + (size_t)ti * TILE_ELEMS);
  if (nw == nullptr) {
#pragma unroll 4
    for (int k = lane; k < KDIM / 8; k += 32) {
      const int c = k >> 3, j = k & 7;
      dst[((size_t)c * BMAX + r) * 8 + (j ^ (r & 7))] = src[k];
    }
    continue;
  }
  // fused pre-expert RMSNorm (as F.rms_norm: fp32 x * rsqrt(mean(x^2) + eps) * w, then bf16)
  uint4 v[16];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    v[i] = src[lane + 32 * i];
    const __nv_bfloat162* p = (const __nv_bfloat162*)&v[i];
#pragma unroll
    for (int e = 0; e < 4; e++) { float2 f = __bfloat1622float2(p[e]); ss += f.x * f.x + f.y * f.y; }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rs = rsqrtf(ss / KDIM + eps);
  const uint4* wv = (const uint4*)nw;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const int k = lane + 32 * i, c = k >> 3, j = k & 7;
    uint4 w4 = wv[k], o4;
    const __nv_bfloat162* p = (const __nv_bfloat162*)&v[i];
    const __nv_bfloat162* q = (const __nv_bfloat162*)&w4;
    __nv_bfloat162* d = (__nv_bfloat162*)&o4;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float2 f = __bfloat1622float2(p[e]), g = __bfloat1622float2(q[e]);
      d[e] = __floats2bfloat162_rn(f.x * rs * g.x, f.y * rs * g.y);
    }
    dst[((size_t)c * BMAX + r) * 8 + (j ^ (r & 7))] = o4;
  }
  }
}
void moe_gather(torch::Tensor x, torch::Tensor sorted_route, torch::Tensor tiles, torch::Tensor num_tiles, torch::Tensor xs,
                c10::optional<torch::Tensor> nw, double eps) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  int max_tiles = (int)tiles.size(0);
  int gsm = 0; cudaDeviceGetAttribute(&gsm, cudaDevAttrMultiProcessorCount, x.get_device());
  moe_gather_kernel<<<std::min(max_tiles * 16, gsm * 4), 256, 0, stream>>>((const __nv_bfloat16*)x.data_ptr(), sorted_route.data_ptr<int>(),
                                                        (const TileInfo*)tiles.data_ptr<int>(), num_tiles.data_ptr<int>(),
                                                        (__nv_bfloat16*)xs.data_ptr(),
                                                        nw.has_value() ? (const __nv_bfloat16*)nw->data_ptr() : nullptr, (float)eps);
}


void moe_prep(torch::Tensor topk, torch::Tensor ls, torch::Tensor ids, torch::Tensor sorted_route, torch::Tensor tiles, torch::Tensor num_tiles, torch::Tensor done1,
              torch::Tensor bh) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  int n = (int)ids.numel();
  int G = (n + PREP_CHUNK - 1) / PREP_CHUNK;
  moe_hist_kernel<<<G, 1024, 0, stream>>>(topk.data_ptr<int>(), ls.data_ptr<int>(), ids.data_ptr<int>(), n, bh.data_ptr<int>());
  moe_scatter_kernel<<<G, 1024, 0, stream>>>(ids.data_ptr<int>(), n, bh.data_ptr<int>(), sorted_route.data_ptr<int>(),
                                             (TileInfo*)tiles.data_ptr<int>(), num_tiles.data_ptr<int>(),
                                             done1.data_ptr<int>(), (int)done1.numel());
}

void moe_ws(torch::Tensor x, torch::Tensor inter, torch::Tensor y, torch::Tensor w1, torch::Tensor s1, torch::Tensor gs1,
            torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor sorted_route, torch::Tensor tiles,
            torch::Tensor num_tiles, torch::Tensor done1, int64_t grid) {
  int smem = STG_OFF + 8 * 2048 + 1024;
  auto stream = c10::cuda::getCurrentCUDAStream();
  MoeArgs a;
  a.x = (const __nv_bfloat16*)x.data_ptr(); a.inter = (__nv_bfloat16*)inter.data_ptr(); a.y = (__nv_bfloat16*)y.data_ptr();
  a.w1 = (const uint4*)w1.data_ptr(); a.s1 = (const uint8_t*)s1.data_ptr(); a.gs1 = gs1.data_ptr<float>();
  a.w2 = (const uint4*)w2.data_ptr(); a.s2 = (const uint8_t*)s2.data_ptr(); a.gs2 = gs2.data_ptr<float>();
  a.sorted_route = sorted_route.data_ptr<int>(); a.tiles = (const TileInfo*)tiles.data_ptr<int>();
  a.num_tiles = num_tiles.data_ptr<int>(); a.done1 = done1.data_ptr<int>();
  a.s_half1 = (size_t)s1.numel() * s1.element_size() / 3 * 2; a.s_half2 = (size_t)s2.numel() * s2.element_size() / 3 * 2;
  cudaFuncSetAttribute(moe_ws_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  moe_ws_kernel<<<grid, NTHREADS, smem, stream>>>(a);
}
"""

_CU_SRC2 = (_CU_SRC2.replace("%MMA%", "".join(_mma_src(n) for n in _NS))
)

_EXT2 = None


_EXT2_CPP = ("void moe_gather(torch::Tensor x, torch::Tensor sorted_route, torch::Tensor tiles, torch::Tensor num_tiles, torch::Tensor xs, c10::optional<torch::Tensor> nw, double eps);\n"
                         "void moe_prep(torch::Tensor topk, torch::Tensor ls, torch::Tensor ids, torch::Tensor sorted_route, torch::Tensor tiles, torch::Tensor num_tiles, torch::Tensor done1, torch::Tensor bh);\n"
                         "void moe_ws(torch::Tensor x, torch::Tensor inter, torch::Tensor y, torch::Tensor w1, torch::Tensor s1, torch::Tensor gs1, "
                         "torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor sorted_route, torch::Tensor tiles, "
                         "torch::Tensor num_tiles, torch::Tensor done1, int64_t grid);")


def _ext2():
    global _EXT2
    if _EXT2 is None:
        from torch.utils.cpp_extension import load_inline
        _EXT2 = load_inline(
            name="okc_fp4moe_ws_nar45",
            cpp_sources=_EXT2_CPP,
            cuda_sources=_CU_SRC2, functions=["moe_prep", "moe_ws", "moe_gather"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xptxas=-v"],
            extra_cflags=["-O3"], verbose=False)
    return _EXT2


_EXT2B = None


def _ext2b():
    """The same kernels built with SMALL_N 16 (narrow mma.sync path only for <= 16-token tiles): used above 1024 tokens."""
    global _EXT2B
    if _EXT2B is None:
        from torch.utils.cpp_extension import load_inline
        _EXT2B = load_inline(
            name="okc_fp4moe_ws_nar45n16",
            cpp_sources=_EXT2_CPP,
            cuda_sources=_CU_SRC2.replace("#define SMALL_N 32", "#define SMALL_N 16"), functions=["moe_prep", "moe_ws", "moe_gather"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xptxas=-v"],
            extra_cflags=["-O3"], verbose=False)
    return _EXT2B


def _codes(packed):
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def _reorder_rows_silu(t):
    """[E, 2F, ...] gate rows then up rows -> per 16-row slab: 8 gate rows, then the same 8 features' up rows."""
    E, R = t.shape[:2]
    F_ = R // 2
    g = t[:, :F_].reshape(E, F_ // 8, 8, *t.shape[2:])
    u = t[:, F_:].reshape(E, F_ // 8, 8, *t.shape[2:])
    return torch.stack((g, u), dim=2).reshape(t.shape)


def _src_pos():
    pos = {}
    m1 = (7, 8, 15, 23, 24, 31)
    for f in range(4):
        for hl in range(2):
            for bit in range(4):
                p = (6, 7, 8, 15)[bit] + 16 * hl
                sh = (0, 4, 10)[f] if f < 3 else (6 if p in m1 else 14)
                pos[(f, hl, bit)] = (p + sh) % 32
    assert len(set(pos.values())) == 32
    return pos


_SRC_POS = _src_pos()


def _shuffle(packed, sf, silu):
    """Lossless repack: packed uint8 [E, R, K/2] + e4m3 sf [E, R, K/16] -> per-lane wgmma A-fragment order
    (W int32 [E, K/64, R/16, 32, 4], 8 E2M1 codes per word; fragment j's pair at nibbles 3-j and 7-j)
    and scales uint8 [E, K/64, R/16, 16, 4]."""
    if silu:
        packed, sf = _reorder_rows_silu(packed), _reorder_rows_silu(sf)
    E, R, K2 = packed.shape
    K = K2 * 2
    KC = K // 64
    ns = R // 16
    out_w = torch.empty((E, KC, ns, 32, 4), dtype=torch.int32, device=packed.device)
    out_s = torch.empty((E, KC, ns, 16, 4), dtype=torch.uint8, device=packed.device)
    for e in range(E):  # one expert at a time keeps prepare's memory small
        c = _codes(packed[e:e + 1])
        c = c.view(1, ns, 2, 8, KC, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 8, 6, 2).contiguous()
        c = c.view(1, KC, ns, 32, 4, 4, 2)
        bb = (c[..., 0] | (c[..., 1] << 4)).to(torch.uint8).contiguous()
        v = bb.view(torch.int32).view(KC, ns, 32, 4).to(torch.int64) & 0xFFFFFFFF
        # fragment f's (lo, hi) codes sit at nibbles (f, 4 + f); move each code bit to its decode position
        nv = torch.zeros_like(v)
        for f in range(4):
            for hl in range(2):
                code = (v >> (4 * (4 * hl + f))) & 0xF
                for bit in range(4):
                    nv |= ((code >> bit) & 1) << _SRC_POS[(f, hl, bit)]
        nv = torch.where(nv >= (1 << 31), nv - (1 << 32), nv)
        out_w[e] = nv.to(torch.int32)
        out_s[e] = sf[e:e + 1].contiguous().view(torch.uint8).view(ns, 16, KC, 4).permute(2, 0, 1, 3)
    # row-tile major ([E][R/256][K/64][16 slabs]...): each 256-row tile's chunks are contiguous
    nrt = ns // 16
    out_w = out_w.view(E, KC, nrt, 16, 32, 4).permute(0, 2, 1, 3, 4, 5).contiguous()
    out_s = out_s.view(E, KC, nrt, 16, 16, 4).permute(0, 2, 1, 3, 4, 5).contiguous()
    h16 = (out_s.to(torch.int32) << 4) + 0x7700  # bf16 bits of scale * 2^118, broadcast to both halves
    s32 = (h16 | (h16 << 16)).to(torch.int64)
    s32 = torch.where(s32 >= (1 << 31), s32 - (1 << 32), s32).to(torch.int32)
    # one buffer: the 32-bit broadcast copy, then the 16-bit copy (narrow tiles) at 2/3 of its bytes
    out_s = torch.cat((s32.view(-1).view(torch.uint8), h16.to(torch.int16).view(-1).view(torch.uint8)))
    return out_w, out_s


def _scales_fast_ok(sf, packed):
    """The fast scale path reads E4M3 bits as a normal number: needs sign 0, no NaN, no subnormal, and a
    zero scale only on all-zero blocks."""
    b = sf.view(torch.uint8)
    if bool(((b & 0x80) != 0).any()) or bool((b == 0x7F).any()):
        return False
    sub = ((b & 0x78) == 0) & (b != 0)
    if bool(sub.any()):
        return False
    zero = b == 0
    if bool(zero.any()):
        codes = _codes(packed.view(torch.uint8)) & 0x7
        blocks = codes.view(*b.shape, 16)
        if bool((blocks[zero] != 0).any()):
            return False
    return True


def _fp4_bank(weights):
    device = weights["w13"].device
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    fast = _scales_fast_ok(weights["w13_sf"], weights["w13"]) and _scales_fast_ok(weights["w2_sf"], weights["w2"])
    if not fast:
        return {"marlin": _marlin_bank(weights), "expert_map": expert_map}
    w13, s13 = _shuffle(weights["w13"], weights["w13_sf"], True)
    w2, s2 = _shuffle(weights["w2"], weights["w2_sf"], False)
    props = torch.cuda.get_device_properties(device)
    return {"w13": w13, "s13": s13, "gs13": weights["w13_gs"].float().contiguous(),
            "w2": w2, "s2": s2, "gs2": weights["w2_gs"].float().contiguous(), "expert_map": expert_map,
            "sms": props.multi_processor_count,
            "w13v": _vpf_pack(weights["w13"], weights["w13_sf"], True) if VPF else None,
            "w2v": _vpf_pack(weights["w2"], weights["w2_sf"], False) if VPF else None}


# ---- vP-F: fused prefill MoE, wired to sp_m962's routing prep (moe_hist/moe_scatter) and SGLang combine ----
VPF = 1
# Design: 128-weight-row x N-token items
# (N = 32/64/128/256, + 160/192 when T >= 2048), raw-E4M3-scale 4608-B weight blocks, dynamic atomic item queue
# (biggest tiles first), 4 x 43-KB ring with k-blocks per stage by width, register-A wgmma for every width,
# publisher-warp epilogue (GEMM1: one bulk copy + done counter; GEMM2: route-scattered rows).

_VPF_NS = (32, 64, 128, 160, 192, 256)


def _vpf_mma(n):
    na = n // 2
    outs = ", ".join(f"%{i}" for i in range(na))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(na))
    return (f"template <> __device__ __forceinline__ void wg_mma<{n}>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.eq.u32 p, 1, 1;\\nwgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, '
            f'{{%{na},%{na + 1},%{na + 2},%{na + 3}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f'  : {cons}\n  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}}\n')


_VPF_CU = r"""#define VPF_CB (FINE == 0)
#define VPF_DEEP 0
#define VPF_GMINB 2
#define VPF_GMUL 2
#define VPF_MS8 1
#define VPF_PFD 0
#define VPF_SCALE_AHEAD 1
#define VPF_SCALE_MAX_T 4096

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

// consumer half-0 copy (> 128-row GEMM2 tiles): route ids batched first in the T < 2048 kernel (FINE 0: shorter epilogue),
// per store in the FINE kernel (batching cost ~1 us on every n256 mainloop there: codegen; stamps 1027-180417-yndc)
// gather reads of x (a plain-launched, completed predecessor's output) and the norm weight: read-only path
#ifndef VPF_LDX
#define VPF_LDX(p) __ldg(p)
#endif
namespace vpf {
#define VD __device__ __forceinline__
constexpr int KS = 64;          // k-blocks of 64 (K = 4096)
constexpr int WBLK = 4608;      // (n-tile, k-block) weight block: 4096 code bytes + 512 raw E4M3 scale bytes
constexpr int NSLOT = 4;
constexpr int SLOT = 43008;     // ring slot bytes (a stage = KPS k-blocks of X and W)
constexpr int STGB = 45056;     // epilogue staging
constexpr int HDR = 1024;       // barriers, publisher queue, item ring
constexpr int SMEM = HDR + NSLOT * SLOT + STGB + 1024;
constexpr int NT1 = 64, NT2 = 32;  // 128-row n-tiles of GEMM1 (8192 rows) and GEMM2 (4096 rows)
// header (bytes from base): full[4] @0, empty[4] @32, ifull[2] @64, iempty[2] @80; @240 jobs published (negative =
// -(n + 1) at exit), @244 consumer thread 0's job count, @248 jobs whose staging the publisher has read;
// queue 8 x 32 B @256 {dst/rowbase (8 B), done ptr (8 B), kind, amount, ntile, nvalid}; item ring int[2] @512

struct Args {
  const uint8_t* w1; const uint8_t* w2;    // [E][NT][KS][WBLK]
  const uint8_t* xt; uint8_t* inter;       // tile layout: a tile of n rows at row0 * 8192, k-block kb at + kb * n * 128
  __nv_bfloat16* y;                        // [routes, 4096] by route
  const int4* tiles; const int* ntiles;    // (expert, row0, n, real rows)
  const float* gs1; const float* gs2;
  const int* rowroute;                     // padded row -> route
  int* ctr; int* done;                     // item counter, per-tile GEMM1 completion (zeroed by the gather)
  uint32_t m16, m64;                       // 16 and 64 from the host (IMAD shifts ptxas cannot fold)
};

VD uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
VD void mbar_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
VD void mbar_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n.reg .pred P;\nW_%=:\nmbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W_%=;\n}\n" :: "r"(b), "r"(par) : "memory");
}
VD void scale_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n.reg .pred P;\nSW_%=:\nmbarrier.try_wait.parity.shared.b64 P, [%0], %1, 0x100000;\n@!P bra SW_%=;\n}\n" :: "r"(b), "r"(par) : "memory");
}
VD void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(b) : "memory"); }
VD void expect_tx(uint32_t b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
VD void g2s(uint32_t d, const void* s, uint32_t n, uint32_t b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(d), "l"(s), "r"(n), "r"(b) : "memory");
}
VD void s2g(void* d, uint32_t s, uint32_t n) { asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(d), "r"(s), "r"(n) : "memory"); }
VD void pf_l2(const void* s, uint32_t n) { asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(s), "r"(n) : "memory"); }
VD void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
VD void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> VD void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
VD void nbar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
VD uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
VD uint2 lds64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
// dW MS8: B fragment of m16n8k16 (.col) from a token-major (n rows x 16 k) smem tile, and the f32 mma.sync itself
VD void ldm2(uint32_t a, uint32_t& b0, uint32_t& b1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(a) : "memory");
}
VD void hmma8(float& c0, float& c1, float& c2, float& c3, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// yPm WS16: this WG posts job n (= *hc); true for the second WG to post it (it then publishes). Pair counters at 896 + 4 (n & 7).
VD bool ws_second(uint32_t bars, int n, volatile int* hc) {
  uint32_t old;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;" : "=r"(old) : "r"(bars + 896 + 4 * (n & 7)) : "memory");
  *hc = n + 1;
  if (old == 1) { asm volatile("st.relaxed.cta.shared::cta.u32 [%0], 0;" :: "r"(bars + 896 + 4 * (n & 7)) : "memory"); return true; }
  return false;
}
template <bool WSD> VD void wbar(int wg) { if constexpr (WSD) { if (wg) nbar(3, 128); else nbar(2, 128); } else nbar(1, 256); }
VD int ld_acq_cta(uint32_t a) { int v; asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
VD void st_rel_cta(uint32_t a, int v) { asm volatile("st.release.cta.shared.b32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
VD uint32_t opaque0() { uint32_t z; asm volatile("mov.u32 %0, 0;" : "=r"(z)); return z; }
VD uint32_t pk(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }
VD void stsm4t(uint32_t a, const uint32_t (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
// x * sigmoid(x) = 0.5 x (1 + tanh(x / 2)): one MUFU op
VD float silu_t(float x) { float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return 0.5f * x * (1.f + t); }
// K-major 128B-swizzled B operand (128-B rows, 8-row atoms of 1024 B)
VD uint64_t sdesc(uint32_t a) { return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62); }

template <int N> VD void wg_mma(float (&d)[128], const uint32_t (&a)[4], uint64_t desc);
%MMA%

// two raw E4M3 scales (byte 2h: row g, byte 2h+1: row g+8 of k16 step 2i+h) -> bf16x2 of scale * 2^119 (normal scales:
// exponent rebias by 0x7780 after moving the 7 low bits up by 4; prepare checks no scale is subnormal / negative)
VD uint32_t scl(uint32_t w, int h, uint32_t m16) { return __byte_perm(w, 0u, h ? 0x4342 : 0x4140) * m16 + 0x77807780u; }
// 8 E2M1 codes -> the 4 bf16x2 A registers (rows g, g+8 x k pairs), value e2m1 * 2^-126 * scale * 2^119 (exact)
// code bit positions (m0, m1, m2, sign) in q: a0 lo (6,7,8,15) hi (22,23,24,31); a1 lo (2,3,4,11) hi (18,19,20,27);
// a2 lo (28,29,30,5) hi (12,13,14,21); a3 lo (0,1,26,9) hi (16,17,10,25)  (written by _vpf_pack)
VD void dq8(uint32_t q, uint32_t s, uint32_t (&a)[4], uint32_t m16, uint32_t m64) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M, r1 = (q * m16) & M, r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  const __nv_bfloat162 sb = *reinterpret_cast<const __nv_bfloat162*>(&s);
  const __nv_bfloat162 lo = __low2bfloat162(sb), hi = __high2bfloat162(sb);
  __nv_bfloat162 v;
  v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r0), lo); a[0] = *reinterpret_cast<uint32_t*>(&v);
  v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r1), hi); a[1] = *reinterpret_cast<uint32_t*>(&v);
  v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r2), lo); a[2] = *reinterpret_cast<uint32_t*>(&v);
  v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r3), hi); a[3] = *reinterpret_cast<uint32_t*>(&v);
}

VD int kps_of(int n) { return n >= 160 ? 1 : (n <= 32 ? 4 : 2); }

// one item (128 weight rows x N tokens) for the 256 consumer threads
template <int N, bool CB, bool SCALE_AHEAD = false, bool MS = false, bool WSD = false>
VD void item(const Args& A, uint8_t* base, int& slot, uint32_t& ph, bool g1, int e, int row0, int ntile, int nreal, int tile,
          unsigned long long* tmid) {
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? 4 : 2);
  constexpr int XB = N * 128;
  static_assert(!SCALE_AHEAD || N <= 64);
  static_assert(!MS || N == 32, "MS8: n32 tiles only");
  static_assert(KS % (2 * NSLOT * KPS) == 0, "each item must restore all ring parities");
  constexpr int SCALE_OFF = 34816;  // unused tail of every narrow input slot
  uint4 ns_exp{};  // four bf16x2 scales, shared by four lanes with the same row group
  constexpr bool G4 = N <= 128;                       // one commit group per k-block
  constexpr int NACC = G4 ? (N <= 32 ? 4 : 2) : 1;    // independent accumulator sets
  // N = 32 (VPF_DEEP): two MMA groups in flight (wait<2>), one A buffer per k-block of the 4-k-block stage
  constexpr bool DEEP = VPF_DEEP && N == 32 && KPS == 4;
  // small tiles: shifts as IMAD by host-provided 16 / 64 (FMA pipe; the dequant there is ALU-bound), else literal shifts
  const uint32_t m16 = N <= 64 ? A.m16 : 16u, m64 = N <= 64 ? A.m64 : 64u;
  const uint32_t bars = su32(base);
  const uint32_t ring = bars + HDR;
  uint8_t* stg = base + HDR + NSLOT * SLOT;
  const int ctid = threadIdx.x - 128, wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, g = lane >> 2, t = lane & 3;
  float acc[128], acc2[128], acc3[128], acc4[128];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) { acc3[i] = 0.f; acc4[i] = 0.f; }
  uint32_t af[DEEP ? 16 : (G4 ? 8 : 2)][4];
  int prev = -1;
  const uint32_t woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  if constexpr (SCALE_AHEAD) {
    scale_wait(bars + 96 + 8 * slot, ph);
    ns_exp = lds128(ring + slot * SLOT + SCALE_OFF + (soff - 4096) * 2);
  } else mbar_wait(bars + 8 * slot, ph);
  uint4 nq = lds128(ring + slot * SLOT + KPS * XB + woff);
  uint2 ns{};
  if constexpr (!SCALE_AHEAD) ns = lds64(ring + slot * SLOT + KPS * XB + soff);
#pragma unroll 1
  for (int it = 0; it < KS / KPS; ++it) {
    const uint32_t st = ring + slot * SLOT, wb = st + KPS * XB;
    const uint64_t d0 = sdesc(st);
    if (it > 0) {
      if constexpr (SCALE_AHEAD) {
        scale_wait(bars + 96 + 8 * slot, ph);
        ns_exp = lds128(st + SCALE_OFF + (soff - 4096) * 2);
      } else mbar_wait(bars + 8 * slot, ph);
      nq = lds128(wb + woff);
      if constexpr (!SCALE_AHEAD) ns = lds64(wb + soff);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 q = nq;
      const uint2 s = ns;
      const uint4 se = ns_exp;
      if (kk + 1 < KPS) {
        nq = lds128(wb + (kk + 1) * WBLK + woff);
        if constexpr (SCALE_AHEAD) ns_exp = lds128(st + SCALE_OFF + (kk + 1) * 1024 + (soff - 4096) * 2);
        else ns = lds64(wb + (kk + 1) * WBLK + soff);
      }
      const uint64_t desc = d0 + (uint64_t)((kk * XB) >> 4);
      if constexpr (G4) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          dq8(j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w, SCALE_AHEAD ? (j == 0 ? se.x : j == 1 ? se.y : j == 2 ? se.z : se.w) : scl(j < 2 ? s.x : s.y, j & 1, m16), af[(DEEP ? kk : (kk & 1)) * 4 + j], m16, m64);
        if constexpr (MS) {
          // rows (tokens) 0..7 of this k-block's X (N rows x 128 B, 128B swizzle: 16-B chunk c of row r at c ^ r);
          // lanes 0-7 address matrix 0 (k 16j..+7 = chunk 2j), lanes 8-15 matrix 1 (chunk 2j + 1)
          const uint32_t xr = st + kk * XB + (uint32_t)((lane & 7) * 128);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t b0, b1;
            ldm2(xr + (uint32_t)((((2 * j + ((lane >> 3) & 1)) ^ (lane & 7)) & 7) << 4), b0, b1);
            float* cc = (kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc);
            hmma8(cc[0], cc[1], cc[2], cc[3], af[(kk & 1) * 4 + j], b0, b1);
          }
          if (kk == 0 && prev >= 0) mbar_arrive(bars + 32 + 8 * prev);
        } else {
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wg_mma<N>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc)) : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
                    af[(DEEP ? kk : (kk & 1)) * 4 + j], desc + 2 * j);
        wg_commit();
        if constexpr (DEEP) {
          wg_wait<2>();
          // groups up to kk - 2 have retired: at kk = 1 that includes the previous stage's last group
          if (kk == 1 && prev >= 0) mbar_arrive(bars + 32 + 8 * prev);
        } else {
          wg_wait<1>();
          // the previous stage's MMAs retired at this stage's first wait: hand its slot back (every lane, own reads)
          if (kk == 0 && prev >= 0) mbar_arrive(bars + 32 + 8 * prev);
        }
        }  // MS8 else
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dq8(j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w, SCALE_AHEAD ? (j == 0 ? se.x : j == 1 ? se.y : j == 2 ? se.z : se.w) : scl(j < 2 ? s.x : s.y, j & 1, m16), af[j & 1], m16, m64);
          wg_fence();
          wg_mma<N>(acc, af[j & 1], desc + 2 * j);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(bars + 32 + 8 * prev);
        }
      }
    }
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  }
  wg_wait<0>();
  mbar_arrive(bars + 32 + 8 * prev);
  if constexpr (NACC > 3) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
  } else if constexpr (NACC > 1) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
  }
  // ---- epilogue through the staging buffer (the publisher warp copies it out) ----
  const float cs = (g1 ? A.gs1 : A.gs2)[e] * 128.f;  // weights carry 2^-7
  volatile int* hcnt = reinterpret_cast<volatile int*>(base + ((WSD && wg) ? 252 : 244));  // yPm WS16
  if ((WSD ? (ctid & 127) : ctid) == 0) { const int n = *hcnt; while (ld_acq_cta(bars + 248) < n) {} }
  wbar<WSD>(wg);
  if (g1) {
    const int q = wg * 4 + w;  // this warp's 16 rows = 8 inter features (rows g gate, g + 8 up)
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        r[u] = pk(silu_t(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs), silu_t(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs));
      }
      const int rr = lane & 7, tok = 8 * (4 * j4 + (lane >> 3)) + rr;
      stsm4t(su32(stg + tok * 128 + ((q ^ rr) << 4)), r);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    wbar<WSD>(wg);
    if constexpr (WSD) {
    if ((ctid & 127) == 0 && ws_second(bars, *hcnt, hcnt)) {
      const int n = *hcnt - 1;
      volatile long long* qe = reinterpret_cast<volatile long long*>(base + 256) + 4 * (n & 7);
      qe[0] = (long long)(A.inter + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
      qe[1] = (long long)(A.done + tile);
      reinterpret_cast<volatile int*>(qe)[4] = 0;
      reinterpret_cast<volatile int*>(qe)[5] = N * 128;
      st_rel_cta(bars + 240, n + 1);
    }
    } else {
    if (ctid == 0) {
      const int n = *hcnt;
      volatile long long* qe = reinterpret_cast<volatile long long*>(base + 256) + 4 * (n & 7);
      qe[0] = (long long)(A.inter + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
      qe[1] = (long long)(A.done + tile);
      reinterpret_cast<volatile int*>(qe)[4] = 0;
      reinterpret_cast<volatile int*>(qe)[5] = N * 128;
      *hcnt = n + 1;
      st_rel_cta(bars + 240, n + 1);
    }
    }
  } else {
    // output columns (within the 128-wide n-tile): rows g -> 16 q + g, g + 8 -> 16 q + 8 + g; staging pitch 272 B
    auto half = [&](auto H_, auto NJ_) {
      constexpr int H = decltype(H_)::value, NJ = decltype(NJ_)::value;
      if (H) wbar<WSD>(wg);
      constexpr bool PRE = !CB && N > 128 && H == 0;  // FINE kernel only (the T < 2048 kernel keeps CB)
      int prts[PRE ? 8 : 1];
      if constexpr (PRE) {
#pragma unroll
        for (int u = 0; u < 8; ++u) { const int tl = (WSD ? ((ctid & 127) >> 3) : (ctid >> 4)) + 16 * u; prts[u] = tl < nreal ? A.rowroute[row0 + tl] : -1; }
      }
#pragma unroll
      for (int j2 = 0; j2 < NJ / 2; ++j2) {
        uint32_t r[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int ai = 4 * (2 * j2 + u + H * 16);
          r[2 * u] = pk(acc[ai] * cs, acc[ai + 1] * cs);
          r[2 * u + 1] = pk(acc[ai + 2] * cs, acc[ai + 3] * cs);
        }
        const int m = lane >> 3, tl = 8 * (2 * j2 + (m >> 1)) + (lane & 7);
        stsm4t(su32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2), r);
      }
      constexpr int ntok = 8 * NJ;
      wbar<WSD>(wg);
      if (H == (N > 128 ? 1 : 0)) {  // the last half: the publisher copies it while we start the next item
        if constexpr (WSD) {
        if ((ctid & 127) == 0 && ws_second(bars, *hcnt, hcnt)) {
          const int n = *hcnt - 1;
          volatile long long* qe = reinterpret_cast<volatile long long*>(base + 256) + 4 * (n & 7);
          qe[0] = (long long)(row0 + H * 128);
          qe[1] = 0;
          reinterpret_cast<volatile int*>(qe)[4] = 1;
          reinterpret_cast<volatile int*>(qe)[5] = ntok;
          reinterpret_cast<volatile int*>(qe)[6] = ntile;
          reinterpret_cast<volatile int*>(qe)[7] = nreal - H * 128;
          st_rel_cta(bars + 240, n + 1);
        }
        } else {
        if (ctid == 0) {
          const int n = *hcnt;
          volatile long long* qe = reinterpret_cast<volatile long long*>(base + 256) + 4 * (n & 7);
          qe[0] = (long long)(row0 + H * 128);
          qe[1] = 0;
          reinterpret_cast<volatile int*>(qe)[4] = 1;
          reinterpret_cast<volatile int*>(qe)[5] = ntok;
          reinterpret_cast<volatile int*>(qe)[6] = ntile;
          reinterpret_cast<volatile int*>(qe)[7] = nreal - H * 128;
          *hcnt = n + 1;
          st_rel_cta(bars + 240, n + 1);
        }
        }
      } else if constexpr (PRE) {  // vP2 RE: route ids already in registers
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int tl = (WSD ? ((ctid & 127) >> 3) : (ctid >> 4)) + 16 * u, c = WSD ? wg * 8 + (ctid & 7) : (ctid & 15);
          if (prts[u] >= 0)
            *reinterpret_cast<uint4*>(A.y + (size_t)prts[u] * 4096 + ntile * 128 + c * 8) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
        }
      } else {  // a first half of a > 128-row tile: copied by the consumers (half 1 needs the staging buffer)
if constexpr (CB) {
        // all route ids first (independent loads in flight together), then the row copies
        int rts[ntok / 16];
#pragma unroll
        for (int u = 0; u < ntok / 16; ++u) {
          const int tl = (WSD ? ((ctid & 127) >> 3) : (ctid >> 4)) + 16 * u;
          rts[u] = H * 128 + tl < nreal ? A.rowroute[row0 + H * 128 + tl] : -1;
        }
#pragma unroll
        for (int u = 0; u < ntok / 16; ++u) {
          const int tl = (WSD ? ((ctid & 127) >> 3) : (ctid >> 4)) + 16 * u, c = WSD ? wg * 8 + (ctid & 7) : (ctid & 15);
          if (rts[u] >= 0)
            *reinterpret_cast<uint4*>(A.y + (size_t)rts[u] * 4096 + ntile * 128 + c * 8) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
        }
        } else {
        for (int i = WSD ? (ctid & 127) : ctid; i < ntok * (WSD ? 8 : 16); i += (WSD ? 128 : 256)) {
          const int tl = WSD ? i >> 3 : i >> 4, c = WSD ? wg * 8 + (i & 7) : i & 15;
          if (H * 128 + tl < nreal) {
            const int route = A.rowroute[row0 + H * 128 + tl];
            *reinterpret_cast<uint4*>(A.y + (size_t)route * 4096 + ntile * 128 + c * 8) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
          }
        }
}
      }
    };
    half(std::integral_constant<int, 0>{}, std::integral_constant<int, (N > 128 ? 16 : N / 8)>{});
    if constexpr (N > 128) half(std::integral_constant<int, 1>{}, std::integral_constant<int, (N - 128) / 8>{});
  }
}

template <int FINE>
__global__ void __launch_bounds__(384, 1) fused_kernel(const Args A) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // shared-space pointer arithmetic (no integer cast): ptxas keeps base-derived accesses as LDS/STS (vP2 SB)
  const uint32_t raw_ = su32(smem_raw);
  uint8_t* base = smem_raw + (((raw_ + 1023u) & ~1023u) - raw_);
  const uint32_t bars = su32(base);
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    *reinterpret_cast<volatile int*>(base + 252) = 0;  // yPm WS16
    *reinterpret_cast<volatile int*>(base + 1020) = 0;
    for (int q = 0; q < 8; ++q) *reinterpret_cast<volatile int*>(base + 896 + 4 * q) = 0;
    for (int s = 0; s < NSLOT; ++s) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 32 + 8 * s, 256); }
    for (int k = 0; k < 2; ++k) { mbar_init(bars + 64 + 8 * k, 1); mbar_init(bars + 80 + 8 * k, 256); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // pC FPDL
  const int nt = *A.ntiles;
  const int n1 = nt * NT1, nitems = n1 + nt * NT2;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      // producer: claims items (biggest tiles first: the plan's order), streams X + W of each k-stage into the ring
      int k = 0, slot = 0;
      uint32_t iph = 0, ph = 0;
      while (true) {
        mbar_wait(bars + 80 + 8 * k, iph ^ 1);
        const int item = atomicAdd(A.ctr, 1);
        iring[k] = item;
        mbar_arrive(bars + 64 + 8 * k);
        if (item >= nitems) break;
        const bool g2 = item >= n1;
        const int i2 = g2 ? item - n1 : item;
        const int tile = g2 ? i2 / NT2 : i2 / NT1, ntile = g2 ? i2 % NT2 : i2 % NT1;
        const int4 ti = A.tiles[tile];
        if (g2) {
          int v;
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(A.done + tile) : "memory");
            if (v >= NT1) break;
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_of(ti.z);
        const uint32_t xb = ti.z * 128;
        const uint8_t* ws = (g2 ? A.w2 : A.w1) + ((size_t)(ti.x * (g2 ? NT2 : NT1) + ntile) * KS) * WBLK;
        const uint8_t* xs = (g2 ? (const uint8_t*)A.inter : A.xt) + (size_t)ti.y * 8192;
        // L2 prefetch of the weight stream VPF_PFD stages ahead of its bulk load
        for (int j = 0; j < VPF_PFD && j < KS / kps; ++j) pf_l2(ws + (size_t)j * kps * WBLK, kps * WBLK);
#pragma unroll 1
        for (int it = 0; it < KS / kps; ++it) {
          if (it + VPF_PFD < KS / kps) pf_l2(ws + (size_t)(it + VPF_PFD) * kps * WBLK, kps * WBLK);
          mbar_wait(bars + 32 + 8 * slot, ph ^ 1);
          const uint32_t fb = bars + 8 * slot, dst = bars + HDR + slot * SLOT;
          expect_tx(fb, kps * (xb + WBLK));
          g2s(dst, xs + (size_t)it * kps * xb, kps * xb, fb);
          g2s(dst + kps * xb, ws + (size_t)it * kps * WBLK, kps * WBLK, fb);
          if (++slot == NSLOT) { slot = 0; ph ^= 1; }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      // publisher: copies staged epilogues out; GEMM1: one bulk copy, wait, release fence, done[tile] += 1
      const int lane = threadIdx.x - 32;
      const uint8_t* stg = base + HDR + NSLOT * SLOT;
      const uint32_t stg_s = su32(stg);
      int seen = 0;
      while (true) {
        int r = ld_acq_cta(bars + 240);
        r = __shfl_sync(0xffffffffu, r, 0);
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          volatile long long* qe = reinterpret_cast<volatile long long*>(base + 256) + 4 * (seen & 7);
          const long long a0 = qe[0];
          int* d = reinterpret_cast<int*>(qe[1]);
          const int kind = reinterpret_cast<volatile int*>(qe)[4], amount = reinterpret_cast<volatile int*>(qe)[5];
          if (kind == 0) {
            if (lane == 0) {
              s2g(reinterpret_cast<void*>(a0), stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {
            const int r0 = (int)a0, ntile = reinterpret_cast<volatile int*>(qe)[6], nval = reinterpret_cast<volatile int*>(qe)[7];
            // two rows per pass (16 lanes x 16 B each); 8 passes' route ids loaded together, then their copies
            const int iters = amount >> 1, c = lane & 15;
#pragma unroll 1
            for (int i0 = 0; i0 < iters; i0 += 8) {
              int rts[8];
#pragma unroll
              for (int u = 0; u < 8; ++u) {
                const int tl = 2 * (i0 + u) + (lane >> 4);
                rts[u] = (i0 + u < iters && tl < nval) ? A.rowroute[r0 + tl] : -1;
              }
#pragma unroll
              for (int u = 0; u < 8; ++u) {
                const int tl = 2 * (i0 + u) + (lane >> 4);
                if (rts[u] >= 0)
                  *reinterpret_cast<uint4*>(A.y + (size_t)rts[u] * 4096 + ntile * 128 + c * 8) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
              }
            }
          }
          __syncwarp();
          st_rel_cta(bars + 248, seen + 1);  // every lane, after its own staging reads
          if (lane == 0 && d) {
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
            asm volatile("fence.proxy.async.global;" ::: "memory");
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            atomicAdd(d, 1);
          }
          ++seen;
        }
        if (r < 0) break;
        __nanosleep(64);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0, slot = 0;
    uint32_t iph = 0, ph = 0;
    while (true) {
      mbar_wait(bars + 64 + 8 * k, iph);
      const int itm = iring[k];
      mbar_arrive(bars + 80 + 8 * k);
      if (itm >= nitems) {
        if ((threadIdx.x & 127) == 0) {  // yPm WS16: the second WG to exit posts the marker
          uint32_t old;
          asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;" : "=r"(old) : "r"(bars + 1020) : "memory");
          if (old == 1) st_rel_cta(bars + 240, -(*reinterpret_cast<volatile int*>(base + 244) + 1));
        }
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      const bool g1 = itm < n1;
      const int i2 = g1 ? itm : itm - n1;
      const int tile = g1 ? i2 / NT1 : i2 / NT2, ntile = g1 ? i2 % NT1 : i2 % NT2;
      const int4 ti = A.tiles[tile];
      unsigned long long t0 = 0, tm = 0;
      switch (ti.z) {
        case 32: item<32, VPF_CB, false, false, true>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm); break;
        case 64: item<64, VPF_CB, false, false, true>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm); break;
        case 128: item<128, VPF_CB, false, false, true>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm); break;
        case 160: if constexpr (FINE != 0) item<160, VPF_CB, false, false, true>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm); break;
        case 192: if constexpr (FINE != 0) item<192, VPF_CB, false, false, true>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm); break;
        default: item<256, VPF_CB, false, false, true>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm); break;
      }
      (void)t0; (void)tm;
    }
  }
}

// Two spare producer warps expand only the 512 raw scale bytes per K64 block.
// Each thread owns one 8-byte (four step x two row) group, reused by four consumer lanes.
// Generic LDS -> arithmetic -> STS -> release arrive keeps these writes before consumer reads.
VD void scale_ahead(const Args& A, uint8_t* base, int n1, int nitems) {
  const int tid = threadIdx.x - 64;
  const uint32_t bars = su32(base), ring = bars + HDR;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  int k = 0, slot = 0;
  uint32_t iph = 0, ph = 0;
  while (true) {
    scale_wait(bars + 64 + 8 * k, iph);
    const int itm = iring[k];
    // Consume the loaded item in a real store before releasing its ring entry (an empty asm
    // operand fence disappears in ptxas). Header bytes 640..895 are private helper receipts.
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(bars + 640 + tid * 4), "r"(itm) : "memory");
    mbar_arrive(bars + 80 + 8 * k);
    if (itm >= nitems) break;
    k ^= 1;
    if (k == 0) iph ^= 1;
    const bool g1 = itm < n1;
    const int i2 = g1 ? itm : itm - n1;
    const int tile = g1 ? i2 / NT1 : i2 / NT2;
    const int n = A.tiles[tile].z;
    const int kps = kps_of(n), stages = KS / kps;
    if (n > 64) {
      // Every item has 16, 32, or 64 stages: an even number of turns around four slots.
      // Skipped wide items therefore leave both slot and phase unchanged.
      static_assert(NSLOT == 4 && KS == 64, "revisit skipped-stage parity if the ring changes");
      // A parity wait alone could mistake a still-in-flight wide generation for the next narrow one.
      // The consumer's acknowledgement proves the skipped item's final MMA and slot release retired.
      while (ld_acq_cta(bars + 128) < itm + 1) __nanosleep(64);
      continue;
    }
    for (int it = 0; it < stages; ++it) {
      scale_wait(bars + 8 * slot, ph);
      const uint32_t st = ring + slot * SLOT;
      for (int kk = 0; kk < kps; ++kk) {
        const uint2 raw = lds64(st + kps * n * 128 + kk * WBLK + 4096 + tid * 8);
        uint4 expanded;
        expanded.x = scl(raw.x, 0, 16u); expanded.y = scl(raw.x, 1, 16u);
        expanded.z = scl(raw.y, 0, 16u); expanded.w = scl(raw.y, 1, 16u);
        const uint32_t dst = st + 34816 + kk * 1024 + tid * 16;
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(dst),
                     "r"(expanded.x), "r"(expanded.y), "r"(expanded.z), "r"(expanded.w) : "memory");
      }
      // All 64 helpers publish their own stores. Consumers cannot release the underlying slot
      // until this barrier completed and the consuming WGMMA groups have retired.
      mbar_arrive(bars + 96 + 8 * slot);
      if (++slot == NSLOT) { slot = 0; ph ^= 1; }
    }
  }
}

template <int FINE>
__global__ void __launch_bounds__(384, 1) fused_scale_kernel(const Args A) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // shared-space pointer arithmetic (no integer cast): ptxas keeps base-derived accesses as LDS/STS (vP2 SB)
  const uint32_t raw_ = su32(smem_raw);
  uint8_t* base = smem_raw + (((raw_ + 1023u) & ~1023u) - raw_);
  const uint32_t bars = su32(base);
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    *reinterpret_cast<volatile int*>(base + 128) = 0;  // latest completed wide item + 1
    for (int s = 0; s < NSLOT; ++s) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 32 + 8 * s, 256); mbar_init(bars + 96 + 8 * s, 64); }
    for (int k = 0; k < 2; ++k) { mbar_init(bars + 64 + 8 * k, 1); mbar_init(bars + 80 + 8 * k, 320); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // pC FPDL
  const int nt = *A.ntiles;
  const int n1 = nt * NT1, nitems = n1 + nt * NT2;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      // producer: claims items (biggest tiles first: the plan's order), streams X + W of each k-stage into the ring
      int k = 0, slot = 0;
      uint32_t iph = 0, ph = 0;
      while (true) {
        mbar_wait(bars + 80 + 8 * k, iph ^ 1);
        const int item = atomicAdd(A.ctr, 1);
        iring[k] = item;
        mbar_arrive(bars + 64 + 8 * k);
        if (item >= nitems) break;
        const bool g2 = item >= n1;
        const int i2 = g2 ? item - n1 : item;
        const int tile = g2 ? i2 / NT2 : i2 / NT1, ntile = g2 ? i2 % NT2 : i2 % NT1;
        const int4 ti = A.tiles[tile];
        if (g2) {
          int v;
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(A.done + tile) : "memory");
            if (v >= NT1) break;
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_of(ti.z);
        const uint32_t xb = ti.z * 128;
        const uint8_t* ws = (g2 ? A.w2 : A.w1) + ((size_t)(ti.x * (g2 ? NT2 : NT1) + ntile) * KS) * WBLK;
        const uint8_t* xs = (g2 ? (const uint8_t*)A.inter : A.xt) + (size_t)ti.y * 8192;
        // L2 prefetch of the weight stream VPF_PFD stages ahead of its bulk load
        for (int j = 0; j < VPF_PFD && j < KS / kps; ++j) pf_l2(ws + (size_t)j * kps * WBLK, kps * WBLK);
#pragma unroll 1
        for (int it = 0; it < KS / kps; ++it) {
          if (it + VPF_PFD < KS / kps) pf_l2(ws + (size_t)(it + VPF_PFD) * kps * WBLK, kps * WBLK);
          mbar_wait(bars + 32 + 8 * slot, ph ^ 1);
          const uint32_t fb = bars + 8 * slot, dst = bars + HDR + slot * SLOT;
          expect_tx(fb, kps * (xb + WBLK));
          g2s(dst, xs + (size_t)it * kps * xb, kps * xb, fb);
          g2s(dst + kps * xb, ws + (size_t)it * kps * WBLK, kps * WBLK, fb);
          if (++slot == NSLOT) { slot = 0; ph ^= 1; }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      // publisher: copies staged epilogues out; GEMM1: one bulk copy, wait, release fence, done[tile] += 1
      const int lane = threadIdx.x - 32;
      const uint8_t* stg = base + HDR + NSLOT * SLOT;
      const uint32_t stg_s = su32(stg);
      int seen = 0;
      while (true) {
        int r = ld_acq_cta(bars + 240);
        r = __shfl_sync(0xffffffffu, r, 0);
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          volatile long long* qe = reinterpret_cast<volatile long long*>(base + 256) + 4 * (seen & 7);
          const long long a0 = qe[0];
          int* d = reinterpret_cast<int*>(qe[1]);
          const int kind = reinterpret_cast<volatile int*>(qe)[4], amount = reinterpret_cast<volatile int*>(qe)[5];
          if (kind == 0) {
            if (lane == 0) {
              s2g(reinterpret_cast<void*>(a0), stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {
            const int r0 = (int)a0, ntile = reinterpret_cast<volatile int*>(qe)[6], nval = reinterpret_cast<volatile int*>(qe)[7];
            // two rows per pass (16 lanes x 16 B each); 8 passes' route ids loaded together, then their copies
            const int iters = amount >> 1, c = lane & 15;
#pragma unroll 1
            for (int i0 = 0; i0 < iters; i0 += 8) {
              int rts[8];
#pragma unroll
              for (int u = 0; u < 8; ++u) {
                const int tl = 2 * (i0 + u) + (lane >> 4);
                rts[u] = (i0 + u < iters && tl < nval) ? A.rowroute[r0 + tl] : -1;
              }
#pragma unroll
              for (int u = 0; u < 8; ++u) {
                const int tl = 2 * (i0 + u) + (lane >> 4);
                if (rts[u] >= 0)
                  *reinterpret_cast<uint4*>(A.y + (size_t)rts[u] * 4096 + ntile * 128 + c * 8) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
              }
            }
          }
          __syncwarp();
          st_rel_cta(bars + 248, seen + 1);  // every lane, after its own staging reads
          if (lane == 0 && d) {
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
            asm volatile("fence.proxy.async.global;" ::: "memory");
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            atomicAdd(d, 1);
          }
          ++seen;
        }
        if (r < 0) break;
        __nanosleep(64);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    } else if (threadIdx.x >= 64) {
      scale_ahead(A, base, n1, nitems);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0, slot = 0;
    uint32_t iph = 0, ph = 0;
    while (true) {
      mbar_wait(bars + 64 + 8 * k, iph);
      const int itm = iring[k];
      nbar(1, 256);
      mbar_arrive(bars + 80 + 8 * k);
      if (itm >= nitems) {
        if (threadIdx.x == 128) st_rel_cta(bars + 240, -(*reinterpret_cast<volatile int*>(base + 244) + 1));
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      const bool g1 = itm < n1;
      const int i2 = g1 ? itm : itm - n1;
      const int tile = g1 ? i2 / NT1 : i2 / NT2, ntile = g1 ? i2 % NT1 : i2 % NT2;
      const int4 ti = A.tiles[tile];
      unsigned long long t0 = 0, tm = 0;
      switch (ti.z) {
        case 32:
          if (VPF_MS8 && ti.w <= 8) item<32, VPF_CB, true, true>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm);
          else item<32, VPF_CB, true>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm);
          break;
        case 64: item<64, VPF_CB, true>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm); break;
        case 128: item<128, VPF_CB>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm); break;
        case 160: if constexpr (FINE != 0) item<160, VPF_CB>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm); break;
        case 192: if constexpr (FINE != 0) item<192, VPF_CB>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm); break;
        default: item<256, VPF_CB>(A, base, slot, ph, g1, ti.x, ti.y, ntile, ti.w, tile, &tm); break;
      }
      // item() has drained WGMMA and rendezvoused all consumers before its epilogue publication.
      if (ti.z > 64 && threadIdx.x == 128) st_rel_cta(bars + 128, itm + 1);
      (void)t0; (void)tm;
    }
  }
}

// ---- plan: per-expert tiles of 256 rows + a remainder of 32 / 64 / 128 (/ 160 / 192 with fine) / 256 rows ----
VD int rem_w(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (r <= 128) return 128;
  if ((fine & 1) && r <= 160) return 160;
  if ((fine & 1) && r <= 192) return 192;
  return 256;
}
// remainder as one or two tiles: without fine widths, 129..192 rows become 128 + 32 / 64
VD void rem_split(int r, int fine, int& na, int& nb) {
  if (!(fine & 1) && r > 128 && r <= 192) { na = 128; nb = rem_w(r - 128, fine); }
  else { na = rem_w(r, fine); nb = 0; }
}
VD int wscan(int v, int lane) {  // inclusive warp scan
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int x = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += x; }
  return v;
}
// lane e = expert e: counts -> padded row offsets; (write) the tile list, widest class first (256, 192, 160, 128, 64, 32),
// experts in order inside a class (a fixed, deterministic order)
// pS BAL (fine bit 2): c > 256 -> k = ceil(c / 256) tiles: k - 1 of width W = rem_w(ceil(c / k)) + one of the rest
VD void bal_shape(int c, int fine, int& W, int& full, int& r, int& na, int& nb) {
  if ((fine & 2) && c > 256) {
    const int k = (c + 255) >> 8;
    W = rem_w((c + k - 1) / k, fine | 1);
    if (W == 160) W = 192;  // BAL=2: n192 is cheaper per token than n160 (stamps 1028-021228-56m7)
    full = k - 1; r = c - full * W; na = rem_w(r, fine | 1); nb = 0;
  } else {
    W = 256; full = c >> 8; r = c & 255; rem_split(r, fine, na, nb);
  }
}
VD void plan_lane(int e, int c, int fine, int* poff, int4* tiles, int* ntiles, bool write) {
  int Wf, full, r, na, nb;
  bal_shape(c, fine, Wf, full, r, na, nb);
  const int rows = full * Wf + na + nb;
  const int r0 = wscan(rows, e) - rows;
  poff[e] = r0;
  if (!write) return;
  const int W[6] = {256, 192, 160, 128, 64, 32};
  int base = 0;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int cnt = (W[k] == Wf ? full : 0) + (na == W[k]) + (nb == W[k]);
    const int inc = wscan(cnt, e);
    const int tot = __shfl_sync(0xffffffffu, inc, 31);
    int p = base + inc - cnt;
    if (W[k] == Wf) for (int i = 0; i < full; ++i) tiles[p++] = make_int4(e, r0 + Wf * i, Wf, Wf);
    if (na == W[k]) tiles[p++] = make_int4(e, r0 + Wf * full, na, nb ? na : r);
    if (nb == W[k]) tiles[p++] = make_int4(e, r0 + Wf * full + na, nb, r - na);
    base += tot;
  }
  if (e == 0) *ntiles = base;
}

// one warp per expert-sorted local route: plan (every block, block 0 also writes it), then the (normalized) row into
// its tile slot; rowroute[row] = route. Block 0 also zeroes the fused kernel's item counter and done counters.
__global__ void __launch_bounds__(256, VPF_GMINB) gather_kernel(const __nv_bfloat16* x, const int* sorted_route, const int* bh, int G,
                                                     uint8_t* xt, int* rowroute, int4* tiles, int* ntiles, int* ctr, int* done,
                                                     int maxtiles, const __nv_bfloat16* nw, float eps, int fine) {
  __shared__ int cnt_s[32], soff_s[33], poff_s[32];
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 32) {
    int c = 0;  // block histograms -> counts (loads issued 8 at a time)
#pragma unroll 8
    for (int b = 0; b < G; ++b) c += bh[b * 32 + tid];
    cnt_s[tid] = c;
    const int inc = wscan(c, tid);
    soff_s[tid] = inc - c;
    if (tid == 31) soff_s[32] = inc;
    plan_lane(tid, c, fine, poff_s, tiles, ntiles, blockIdx.x == 0);
  }
  if (blockIdx.x == 0) {
    for (int i = tid; i < maxtiles; i += 256) done[i] = 0;
    if (tid == 0) *ctr = 0;
  }
  __syncthreads();
  const int nloc = soff_s[32];
  __shared__ float ss_s[2][4][2];
  const int warp = tid >> 5, h = warp & 1, pr = warp >> 1;
  int it = 0;
  for (int j = blockIdx.x * 4 + pr; j < nloc; j += gridDim.x * 4, it ^= 1) {
    const int e = __popc(__ballot_sync(0xffffffffu, soff_s[lane + 1] <= j));
    const int ps = j - soff_s[e], c = cnt_s[e];
    int W, full, r_, na, nb;
    bal_shape(c, fine, W, full, r_, na, nb);
    const int tl = min(ps / W, full);
    int row0 = poff_s[e] + W * tl, lr = ps - W * tl, n = tl < full ? W : na;
    if (tl >= full && nb && lr >= na) { row0 += na; lr -= na; n = nb; }
    const int route = sorted_route[j];
    if (lane == 0 && h == 0) rowroute[row0 + lr] = route;
    const uint4* src = (const uint4*)(x + (size_t)(route >> 3) * 4096);
    uint8_t* dst = xt + (size_t)row0 * 8192 + (size_t)lr * 128;
    const int sw = lr & 7;
    if (nw == nullptr) {
#pragma unroll 4
      for (int k = lane + 256 * h; k < 256 * h + 256; k += 32)
        *reinterpret_cast<uint4*>(dst + (size_t)(k >> 3) * n * 128 + (((k & 7) ^ sw) << 4)) = VPF_LDX(src + k);
      continue;
    }
    uint4 v[8];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      v[i] = VPF_LDX(src + lane + 32 * (i + 8 * h));
      const __nv_bfloat162* p = (const __nv_bfloat162*)&v[i];
#pragma unroll
      for (int q = 0; q < 4; q++) { float2 f = __bfloat1622float2(p[q]); ss += f.x * f.x + f.y * f.y; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ss_s[it][pr][h] = ss;
    asm volatile("bar.sync %0, 64;" :: "r"(1 + pr) : "memory");
    ss = ss_s[it][pr][0] + ss_s[it][pr][1];
    const float rs = rsqrtf(ss / 4096 + eps);
    const uint4* wv = (const uint4*)nw;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int k = lane + 32 * (i + 8 * h);
      uint4 w4 = VPF_LDX(wv + k), o4;
      const __nv_bfloat162* p = (const __nv_bfloat162*)&v[i];
      const __nv_bfloat162* q = (const __nv_bfloat162*)&w4;
      __nv_bfloat162* d = (__nv_bfloat162*)&o4;
#pragma unroll
      for (int u = 0; u < 4; u++) {
        float2 f = __bfloat1622float2(p[u]), gg = __bfloat1622float2(q[u]);
        d[u] = __floats2bfloat162_rn(f.x * rs * gg.x, f.y * rs * gg.y);
      }
      *reinterpret_cast<uint4*>(dst + (size_t)(k >> 3) * n * 128 + (((k & 7) ^ sw) << 4)) = o4;
    }
  }
}
__global__ void __launch_bounds__(256, VPF_GMINB) gather_gso_kernel(const __nv_bfloat16* x, const int* sorted_route, const int* bh, int G,
                                                     uint8_t* xt, int* rowroute, int4* tiles, int* ntiles, int* ctr, int* done,
                                                     int maxtiles, const __nv_bfloat16* nw, float eps, int fine) {
  __shared__ int cnt_s[32], soff_s[33], poff_s[32];
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 32) {
    int c = 0;  // block histograms -> counts (loads issued 8 at a time)
#pragma unroll 8
    for (int b = 0; b < G; ++b) c += bh[b * 32 + tid];
    cnt_s[tid] = c;
    const int inc = wscan(c, tid);
    soff_s[tid] = inc - c;
    if (tid == 31) soff_s[32] = inc;
    plan_lane(tid, c, fine, poff_s, tiles, ntiles, blockIdx.x == 0);
  }
  if (blockIdx.x == 0) {
    for (int i = tid; i < maxtiles; i += 256) done[i] = 0;
    if (tid == 0) *ctr = 0;
  }
  __syncthreads();
  const int nloc = soff_s[32];
  __shared__ float ss_s[2][4][2];
  // pC2 GSO: warp-pair shares per local expert (sum <= P); every round each expert advances by its share, so the routes
  // of one token to different experts are gathered at about the same time (duplicate x-row reads hit L2)
  __shared__ int pe_s[32], pof_s[33], nr_s;
  if (tid < 32) {
    const int P = gridDim.x * 4, c = cnt_s[tid];
    const int pe = nloc > 0 ? (int)(((long long)max(P - 32, 0) * c) / nloc) + (c > 0) : 0;
    const int inc = wscan(pe, tid);
    pof_s[tid] = inc - pe; pe_s[tid] = pe;
    if (tid == 31) pof_s[32] = inc;
    int r = pe ? (c + pe - 1) / pe : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) r = max(r, __shfl_xor_sync(0xffffffffu, r, o));
    if (tid == 0) nr_s = r;
  }
  __syncthreads();
  const int warp = tid >> 5, h = warp & 1, pr = warp >> 1;
  const int u = blockIdx.x * 4 + pr;
  const int eu = u < pof_s[32] ? __popc(__ballot_sync(0xffffffffu, pof_s[lane + 1] <= u)) : -1;
  int it = 0;
  for (int sr = 0; sr < nr_s; ++sr, it ^= 1) {
    if (eu < 0) continue;
    const int e = eu, ps = sr * pe_s[eu] + (u - pof_s[eu]), c = cnt_s[e];
    if (ps >= c) continue;
    const int j = soff_s[e] + ps;
    int W, full, r_, na, nb;
    bal_shape(c, fine, W, full, r_, na, nb);
    const int tl = min(ps / W, full);
    int row0 = poff_s[e] + W * tl, lr = ps - W * tl, n = tl < full ? W : na;
    if (tl >= full && nb && lr >= na) { row0 += na; lr -= na; n = nb; }
    const int route = sorted_route[j];
    if (lane == 0 && h == 0) rowroute[row0 + lr] = route;
    const uint4* src = (const uint4*)(x + (size_t)(route >> 3) * 4096);
    uint8_t* dst = xt + (size_t)row0 * 8192 + (size_t)lr * 128;
    const int sw = lr & 7;
    if (nw == nullptr) {
#pragma unroll 4
      for (int k = lane + 256 * h; k < 256 * h + 256; k += 32)
        *reinterpret_cast<uint4*>(dst + (size_t)(k >> 3) * n * 128 + (((k & 7) ^ sw) << 4)) = VPF_LDX(src + k);
      continue;
    }
    uint4 v[8];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      v[i] = VPF_LDX(src + lane + 32 * (i + 8 * h));
      const __nv_bfloat162* p = (const __nv_bfloat162*)&v[i];
#pragma unroll
      for (int q = 0; q < 4; q++) { float2 f = __bfloat1622float2(p[q]); ss += f.x * f.x + f.y * f.y; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ss_s[it][pr][h] = ss;
    asm volatile("bar.sync %0, 64;" :: "r"(1 + pr) : "memory");
    ss = ss_s[it][pr][0] + ss_s[it][pr][1];
    const float rs = rsqrtf(ss / 4096 + eps);
    const uint4* wv = (const uint4*)nw;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int k = lane + 32 * (i + 8 * h);
      uint4 w4 = VPF_LDX(wv + k), o4;
      const __nv_bfloat162* p = (const __nv_bfloat162*)&v[i];
      const __nv_bfloat162* q = (const __nv_bfloat162*)&w4;
      __nv_bfloat162* d = (__nv_bfloat162*)&o4;
#pragma unroll
      for (int u = 0; u < 4; u++) {
        float2 f = __bfloat1622float2(p[u]), gg = __bfloat1622float2(q[u]);
        d[u] = __floats2bfloat162_rn(f.x * rs * gg.x, f.y * rs * gg.y);
      }
      *reinterpret_cast<uint4*>(dst + (size_t)(k >> 3) * n * 128 + (((k & 7) ^ sw) << 4)) = o4;
    }
  }
}
__global__ void __launch_bounds__(256) post2_kernel(const __nv_bfloat16* y, const float* __restrict__ tw, const int* __restrict__ ids,
                                                     const __nv_bfloat16* __restrict__ nw2, __nv_bfloat16* __restrict__ out, float eps) {
  constexpr int TPB = 256, NCH = 2, NW = TPB / 32;
  __shared__ float red[NW][8];
  __shared__ float co_s[8];
  const int t = blockIdx.x, c = threadIdx.x, wp = c >> 5, ln = c & 31;
  int lv = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) lv |= (ids[t * 8 + k] >= 0) << k;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float p[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    p[k] = 0.f;
    if (lv >> k & 1) {
      const uint4* row = reinterpret_cast<const uint4*>(y + (size_t)(t * 8 + k) * 4096);
#pragma unroll
      for (int h = 0; h < NCH; ++h) {
        const uint4 v = row[c + TPB * h], w4 = __ldg(reinterpret_cast<const uint4*>(nw2) + c + TPB * h);
        const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&v);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&w4);
#pragma unroll
        for (int q = 0; q < 4; ++q) { const float2 x = __bfloat1622float2(a[q]), w = __bfloat1622float2(b[q]); const float u = x.x * w.x, z = x.y * w.y; p[k] = fmaf(u, u, p[k]); p[k] = fmaf(z, z, p[k]); }
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (lv >> k & 1) {
#pragma unroll
      for (int o = 16; o; o >>= 1) p[k] += __shfl_xor_sync(0xffffffffu, p[k], o);
      if (ln == 0) red[wp][k] = p[k];
    }
  }
  __syncthreads();
  if (c < 8) {
    float q = 0.f;
    if (lv >> c & 1) {
#pragma unroll
      for (int i = 0; i < NW; ++i) q += red[i][c];
    }
    co_s[c] = (lv >> c & 1) ? tw[t * 8 + c] * rsqrtf(q * (1.f / 4096.f) + eps) : 0.f;
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < NCH; ++h) {
    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(nw2) + c + TPB * h);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (lv >> k & 1) {
        const float ck = co_s[k];
        const uint4 v = reinterpret_cast<const uint4*>(y + (size_t)(t * 8 + k) * 4096)[c + TPB * h];
        const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int q = 0; q < 4; ++q) { const float2 x = __bfloat1622float2(a[q]), w = __bfloat1622float2(b[q]); acc[2 * q] = fmaf(x.x * w.x, ck, acc[2 * q]); acc[2 * q + 1] = fmaf(x.y * w.y, ck, acc[2 * q + 1]); }
      }
    }
    uint4 o; __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int q = 0; q < 4; ++q) ob[q] = __floats2bfloat162_rn(acc[2 * q], acc[2 * q + 1]);
    reinterpret_cast<uint4*>(out + (size_t)t * 4096)[c + TPB * h] = o;
  }
}
}  // namespace vpf
void vpf_post2(torch::Tensor y, torch::Tensor tw, torch::Tensor ids, torch::Tensor nw2, torch::Tensor out, double eps) {
  const int T = (int)out.size(0);
  if (T <= 0) return;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0; cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 0;
  cudaLaunchKernelEx(&cfg, vpf::post2_kernel, (const __nv_bfloat16*)y.data_ptr(), (const float*)tw.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
      (const __nv_bfloat16*)nw2.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (float)eps);
}

template <typename K> static void vpf_pdl_launch(K k, int sms, cudaStream_t st, const vpf::Args& a) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(sms); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = vpf::SMEM; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, k, a);
}
void vpf_run(torch::Tensor x, c10::optional<torch::Tensor> nw, double eps, torch::Tensor sorted_route, torch::Tensor bh,
             torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor xt, torch::Tensor inter,
             torch::Tensor y, torch::Tensor rowroute, torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor cd,
             int64_t fine, int64_t sms) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int maxtiles = (int)tiles.size(0), G = (int)(bh.numel() / 32);
  const int nv = (int)sorted_route.numel();
  int gb = (nv + 3) / 4; if (gb > (int)sms * VPF_GMUL) gb = (int)sms * VPF_GMUL; if (gb < 1) gb = 1;
  (x.size(0) > VPF_SCALE_MAX_T ? vpf::gather_gso_kernel : vpf::gather_kernel)<<<gb, 256, 0, stream>>>((const __nv_bfloat16*)x.data_ptr(), sorted_route.data_ptr<int>(), bh.data_ptr<int>(), G,
      (uint8_t*)xt.data_ptr(), rowroute.data_ptr<int>(), (int4*)tiles.data_ptr<int>(), ntiles.data_ptr<int>(),
      cd.data_ptr<int>(), cd.data_ptr<int>() + 1, maxtiles,
      nw.has_value() ? (const __nv_bfloat16*)nw->data_ptr() : nullptr, (float)eps, (int)fine);
  vpf::Args a;
  a.w1 = (const uint8_t*)w1.data_ptr(); a.w2 = (const uint8_t*)w2.data_ptr();
  a.xt = (const uint8_t*)xt.data_ptr(); a.inter = (uint8_t*)inter.data_ptr(); a.y = (__nv_bfloat16*)y.data_ptr();
  a.tiles = (const int4*)tiles.data_ptr<int>(); a.ntiles = ntiles.data_ptr<int>();
  a.gs1 = gs1.data_ptr<float>(); a.gs2 = gs2.data_ptr<float>(); a.rowroute = rowroute.data_ptr<int>();
  a.ctr = cd.data_ptr<int>(); a.done = cd.data_ptr<int>() + 1; a.m16 = 16u; a.m64 = 64u;
  static bool once = false;
  if (!once) {
    cudaFuncSetAttribute(vpf::fused_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, vpf::SMEM);
    cudaFuncSetAttribute(vpf::fused_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, vpf::SMEM);
    once = true;
  }
  if (VPF_SCALE_AHEAD && x.size(0) <= VPF_SCALE_MAX_T) {
    static bool scale_once = false;
    if (!scale_once) {
      cudaFuncSetAttribute(vpf::fused_scale_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, vpf::SMEM);
      cudaFuncSetAttribute(vpf::fused_scale_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, vpf::SMEM);
      scale_once = true;
    }
    if (fine & 1) vpf::fused_scale_kernel<1><<<(int)sms, 384, vpf::SMEM, stream>>>(a);
    else vpf::fused_scale_kernel<0><<<(int)sms, 384, vpf::SMEM, stream>>>(a);
    return;
  }
  if (fine & 1) vpf::fused_kernel<1><<<(int)sms, 384, vpf::SMEM, stream>>>(a);
  else vpf::fused_kernel<0><<<(int)sms, 384, vpf::SMEM, stream>>>(a);
}
"""

_VPF_CPP = ("void vpf_run(torch::Tensor x, c10::optional<torch::Tensor> nw, double eps, torch::Tensor sorted_route, torch::Tensor bh, "
            "torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor xt, torch::Tensor inter, "
            "torch::Tensor y, torch::Tensor rowroute, torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor cd, int64_t fine, int64_t sms);"
            "void vpf_post2(torch::Tensor y, torch::Tensor tw, torch::Tensor ids, torch::Tensor nw2, torch::Tensor out, double eps);")

_VPF_CU = _VPF_CU.replace("%MMA%", "".join(_vpf_mma(n) for n in _VPF_NS))
_VPF_EXT = None




def _vpf_ext():
    global _VPF_EXT
    if _VPF_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _VPF_EXT = load_inline(name="okc_vpf_ws16_pfd0", cpp_sources=_VPF_CPP, cuda_sources=_VPF_CU, functions=["vpf_run", "vpf_post2"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xptxas=-v"],
                               extra_cflags=["-O3"], verbose=False)
    return _VPF_EXT


# code bit positions (m0, m1, m2, sign) per (h: row g / g + 8, hk: k + 0 / + 8, dk: k + 0 / + 1) -> the A register
# (a0 = (g, k), a1 = (g + 8, k), a2 = (g, k + 8), a3 = (g + 8, k + 8)) and half (lo = dk 0) that dq8 decodes
_VPF_POS = {(0, 0, 0): (6, 7, 8, 15), (0, 0, 1): (22, 23, 24, 31), (1, 0, 0): (2, 3, 4, 11), (1, 0, 1): (18, 19, 20, 27),
            (0, 1, 0): (28, 29, 30, 5), (0, 1, 1): (12, 13, 14, 21), (1, 1, 0): (0, 1, 26, 9), (1, 1, 1): (16, 17, 10, 25)}


def _vpf_pack(packed, sf, gated):
    """packed uint8 [E, R, 2048] (element 2i = low nibble) + e4m3 sf [E, R, 256] -> uint8 [E, R/128, 64, 4608]:
    per (128-row n-tile, k-block) 4096 code bytes (word (slab q, lane g*4+t, step j) holds the 8 codes of rows g, g+8 x
    k 16j+2t+{0,1,8,9}) + 512 scale bytes ((q, g) x (step j, row half h))."""
    E, R, _ = packed.shape
    NT = R // 128
    dev = packed.device
    nt = torch.arange(NT, device=dev).view(NT, 1, 1, 1)
    q = torch.arange(8, device=dev).view(1, 8, 1, 1)
    h = torch.arange(2, device=dev).view(1, 1, 2, 1)
    g = torch.arange(8, device=dev).view(1, 1, 1, 8)
    if gated:  # n-tile nt = inter features 64 nt .. +63; slab q = 8 features; row g gate, g + 8 up
        perm = (h * (R // 2) + 64 * nt + 8 * q + g).reshape(-1)
    else:
        perm = (128 * nt + 16 * q + 8 * h + g).reshape(-1)
    out = torch.empty((E, NT, 64, 4608), dtype=torch.uint8, device=dev)
    for e in range(E):
        c = _codes(packed[e][perm])  # [R, 4096] uint8
        # rows (nt, q, h, g); k = 64 ks + 16 j + 8 hk + 2 t + dk
        c = c.view(NT, 8, 2, 8, 64, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 2, 6, 8).to(torch.int64)  # nt ks q g t j h hk dk
        word = torch.zeros(c.shape[:6], dtype=torch.int64, device=dev)
        for (hh, hk, dk), pos in _VPF_POS.items():
            cc = c[..., hh, hk, dk]
            for b in range(4):
                word |= ((cc >> b) & 1) << pos[b]
        wb = torch.stack([(word >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8)
        out[e, :, :, :4096] = wb.reshape(NT, 64, 4096)
        s = sf[e][perm].view(torch.uint8).view(NT, 8, 2, 8, 64, 4).permute(0, 4, 1, 3, 5, 2)  # nt ks q g j h
        out[e, :, :, 4096:] = s.reshape(NT, 64, 512)
        del c, word, wb
    return out.view(-1)


def _experts_marlin(x, topk_weights, local_ids, state):
    """SGLang's Marlin path (MuseSpark1xFp4Experts._marlin_expert_outputs): the fallback for scales the
    fast kernel does not cover."""
    bank = state["bank"]["marlin"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    return moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common)


def _moe_alloc(num_tokens, dev):
    nv = num_tokens * TOP_K
    max_tiles = (nv + 127) // 128 + LOCAL_EXPERTS
    return (torch.empty((nv,), device=dev, dtype=torch.int32), torch.empty((max_tiles, 4), device=dev, dtype=torch.int32),
            torch.empty((2,), device=dev, dtype=torch.int32), torch.empty((max_tiles,), device=dev, dtype=torch.int32),
            torch.empty(((nv + 4095) // 4096 * 32,), device=dev, dtype=torch.int32),
            torch.empty((num_tokens, TOP_K), device=dev, dtype=torch.int32))


def _moe_prep(pre, raw_ids, local_start, num_tokens):
    sorted_route, tiles, num_tiles, done1, bh, local_ids = pre
    ext = _ext2b() if num_tokens > 1024 else _ext2()
    ext.moe_prep(raw_ids.to(torch.int32).contiguous(), local_start, local_ids, sorted_route, tiles, num_tiles, done1, bh)


def _experts(x, topk_weights, topk_ids, state, prenorm=None, raw_ids=None, local_start=None, pre=None):
    """Grouped NVFP4 expert GEMMs (gate/up with SiLU fused, then down), then SGLang's post-expert norm
    weighted sum."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    topk_weights = topk_weights.to(torch.float32).contiguous()
    nv = num_tokens * TOP_K
    if "marlin" in bank:
        if topk_ids is None:
            topk_ids = (raw_ids - local_start) % N_EXPERTS
        local_ids = bank["expert_map"][topk_ids].contiguous()
        if prenorm is not None:
            x = prenorm(x)
        y = _experts_marlin(x, topk_weights, local_ids, state)
    else:
        ext = _ext2b() if num_tokens > 1024 else _ext2()
        dev = x.device
        x = x.contiguous()
        max_tiles = (nv + 127) // 128 + LOCAL_EXPERTS
        if pre is None:
            pre = _moe_alloc(num_tokens, dev)
            _moe_prep(pre, raw_ids, local_start, num_tokens)
        sorted_route, tiles, num_tiles, done1, bh, local_ids = pre
        # tiled layouts ([tile][64 chunks][128 rows][64], 128-B swizzled): a stage's tokens are one bulk copy
        xs = None if VPF else torch.empty((max_tiles * 64 * 128 * 64,), device=dev, dtype=torch.bfloat16)
        # the pre-expert RMSNorm (if given) is fused into the gather
        nw = None if prenorm is None else prenorm._get_effective_weight().to(torch.bfloat16).contiguous()
        if VPF:
            # vP-F: padded per-expert tiles (256 + remainder), one fused persistent launch, y written by route
            maxt = nv // 32 + 64
            maxrows = nv + LOCAL_EXPERTS * 256
            xt = torch.empty((maxrows * 4096,), device=dev, dtype=torch.bfloat16)
            inter = torch.empty((maxrows * 4096,), device=dev, dtype=torch.bfloat16)
            rowroute = torch.empty((maxrows,), device=dev, dtype=torch.int32)
            vt = torch.empty((maxt, 4), device=dev, dtype=torch.int32)
            vnt = torch.empty((1,), device=dev, dtype=torch.int32)
            cd = torch.empty((1 + maxt,), device=dev, dtype=torch.int32)
            y = torch.empty((nv, size_k), device=dev, dtype=torch.bfloat16)
            _vpf_ext().vpf_run(x, nw, float(prenorm.eps) if prenorm is not None else 0.0, sorted_route, bh,
                               bank["w13v"], bank["w2v"], bank["gs13"], bank["gs2"], xt, inter, y, rowroute, vt, vnt, cd,
                               (1 if num_tokens >= 0 else 0) | (2 if num_tokens >= 0 and num_tokens < 2048 else 0), bank["sms"])
            if num_tokens >= 32:
                out = torch.empty((num_tokens, size_k), device=dev, dtype=torch.bfloat16)
                _vpf_ext().vpf_post2(y, topk_weights, local_ids, state["post_expert_w"], out, POST_NORM_EPS)
                return out
        else:
            ext.moe_gather(x, sorted_route, tiles, num_tiles, xs, nw, float(prenorm.eps) if prenorm is not None else 0.0)
            inter = torch.empty((max_tiles * 64 * 128 * 64,), device=dev, dtype=torch.bfloat16)
            y = torch.empty((nv, size_k), device=dev, dtype=torch.bfloat16)
            ext.moe_ws(xs, inter, y, bank["w13"], bank["s13"], bank["gs13"], bank["w2"], bank["s2"], bank["gs2"],
                       sorted_route, tiles, num_tiles, done1, bank["sms"])
    return fused_post_expert_norm_weighted_sum(
        y.view(num_tokens, TOP_K, size_k), topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS,
        weight_first=True, slot_expert_ids=local_ids)


import triton
import triton.language as tl


# ---- sP B: persistent layer-boundary kernel (post-norm + gated residual + pre-norm), work/muse_prefill_layer/sP/bnd_cu.py
_SP_BND_CU = r"""#define BND_PDL 1

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace okcbnd2 {

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(b)), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(sa(dst)), "l"(src), "r"(bytes), "r"(sa(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t par) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.b32 %0, 1, 0, p;\n\t}"
                 : "=r"(ok) : "r"(sa(b)), "r"(par) : "memory");
  }
}
__device__ __forceinline__ void st4(float* p, float4 v) {
  asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void st2u(void* p, uint32_t a, uint32_t b) {
  asm volatile("st.global.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float2 bf2f(uint32_t u) {
  __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&u); return __bfloat1622float2(h);
}
__device__ __forceinline__ uint32_t f2bf(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h);
}

template <int NW>
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) s += red[w];
  return s;
}

constexpr int H = 8192, NT = 512, NJ = H / (NT * 4), NW = NT / 32;
constexpr uint32_t SB = H * 4, AB = H * 2, STB = SB + AB;

template <int NST, bool INSCALE, bool POSTW, bool SKIPS = false>
__global__ void __launch_bounds__(NT, 1) bnd2_kernel(const __nv_bfloat16* branch, const float* stream, __nv_bfloat16* out,
    float* new_stream, const __nv_bfloat16* __restrict__ post_w, const __nv_bfloat16* __restrict__ pre_w,
    const float* __restrict__ alpha, const float* __restrict__ beta, float post_eps, float pre_eps, int M, float* rstd_out = nullptr) {
  extern __shared__ __align__(128) uint8_t ring[];
  __shared__ __align__(8) uint64_t full[NST];
  __shared__ float red[2][NW];
  const int t = threadIdx.x;
  float al[NJ][4], be[NJ][4];
  uint2 pw[NJ], qw[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int c = (j * NT + t) * 4;
    float4 a = __ldg(reinterpret_cast<const float4*>(alpha + c)), b = __ldg(reinterpret_cast<const float4*>(beta + c));
    al[j][0] = a.x; al[j][1] = a.y; al[j][2] = a.z; al[j][3] = a.w;
    be[j][0] = b.x; be[j][1] = b.y; be[j][2] = b.z; be[j][3] = b.w;
    pw[j] = __ldg(reinterpret_cast<const uint2*>(pre_w + c));
    qw[j] = POSTW ? __ldg(reinterpret_cast<const uint2*>(post_w + c)) : make_uint2(0, 0);
  }
  if (t == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) mbar_init(&full[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int G = gridDim.x;
  const int nrows = M > (int)blockIdx.x ? (M - 1 - (int)blockIdx.x) / G + 1 : 0;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (t == 0) {
    for (int k = 0; k < NST && k < nrows; ++k) {
      const size_t row = (size_t)blockIdx.x + (size_t)k * G;
      uint8_t* st = ring + k * STB;
      mbar_expect(&full[k], STB);
      bulk_g2s(st, stream + row * H, SB, &full[k]);
      bulk_g2s(st + SB, branch + row * H, AB, &full[k]);
    }
  }
  for (int k = 0; k < nrows; ++k) {
    const int s = k % NST;
    const size_t row = (size_t)blockIdx.x + (size_t)k * G;
    mbar_wait(&full[s], (k / NST) & 1);
    const float* ss_ = reinterpret_cast<const float*>(ring + s * STB);
    const __nv_bfloat16* sa_ = reinterpret_cast<const __nv_bfloat16*>(ring + s * STB + SB);
    float v[NJ][4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int c = (j * NT + t) * 4;
      uint2 au = *reinterpret_cast<const uint2*>(sa_ + c);
      float2 f0 = bf2f(au.x), f1 = bf2f(au.y);
      v[j][0] = f0.x; v[j][1] = f0.y; v[j][2] = f1.x; v[j][3] = f1.y;
      if (INSCALE && POSTW) {
        float2 w0 = bf2f(qw[j].x), w1 = bf2f(qw[j].y);
        v[j][0] = rbf(v[j][0] * w0.x); v[j][1] = rbf(v[j][1] * w0.y); v[j][2] = rbf(v[j][2] * w1.x); v[j][3] = rbf(v[j][3] * w1.y);
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) ss = fmaf(v[j][q], v[j][q], ss);
    }
    ss = block_sum<NW>(ss, red[0]);
    const float r1 = rsqrtf(ss / H + post_eps);
    if (SKIPS && t == 0) rstd_out[row] = r1;
    float ss2 = 0.f;
    float* nsp = new_stream + row * H;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int c = (j * NT + t) * 4;
      float4 sv = *reinterpret_cast<const float4*>(ss_ + c);
      float sx[4] = {sv.x, sv.y, sv.z, sv.w};
      float n[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) n[q] = v[j][q] * r1;
      if (!INSCALE && POSTW) {
        float2 w0 = bf2f(qw[j].x), w1 = bf2f(qw[j].y);
        n[0] *= w0.x; n[1] *= w0.y; n[2] *= w1.x; n[3] *= w1.y;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        n[q] = rbf(n[q]);
        v[j][q] = al[j][q] * sx[q] + be[j][q] * n[q];
        ss2 = fmaf(v[j][q], v[j][q], ss2);
      }
      if (!SKIPS) st4(nsp + c, make_float4(v[j][0], v[j][1], v[j][2], v[j][3]));
    }
    ss2 = block_sum<NW>(ss2, red[1]);
    // every thread has consumed stage s (both block reductions passed): refill it with this CTA's row k + NST
    if (t == 0 && k + NST < nrows) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      const size_t nr = (size_t)blockIdx.x + (size_t)(k + NST) * G;
      uint8_t* st = ring + s * STB;
      mbar_expect(&full[s], STB);
      bulk_g2s(st, stream + nr * H, SB, &full[s]);
      bulk_g2s(st + SB, branch + nr * H, AB, &full[s]);
    }
    const float r2 = rsqrtf(ss2 / H + pre_eps);
    __nv_bfloat16* op = out + row * H;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int c = (j * NT + t) * 4;
      float2 w0 = bf2f(pw[j].x), w1 = bf2f(pw[j].y);
      st2u(op + c, f2bf(v[j][0] * r2 * w0.x, v[j][1] * r2 * w0.y), f2bf(v[j][2] * r2 * w1.x, v[j][3] * r2 * w1.y));
    }
  }
}


// sP S: post-FFN boundary that recomputes the mid stream s1 = a1 * s + b1 * bf16(a_attn * rstd_a) from the layer's input
// stream and the attention branch (the post-attention boundary then stores no s1), then s2 = a2 * s1 + b2 * post_ffn(f),
// out = pre_norm(s2). Per stage: s (32 KB fp32), a_attn (16 KB), f (16 KB).
constexpr uint32_t STB3 = SB + 2 * AB;
template <int NST>
__global__ void __launch_bounds__(NT, 1) bnd3_kernel(const __nv_bfloat16* fb, const float* stream, const __nv_bfloat16* ab,
    const float* rstd_a, __nv_bfloat16* out, float* new_stream, const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ pre_w, const float* __restrict__ alpha1, const float* __restrict__ beta1,
    const float* __restrict__ alpha2, const float* __restrict__ beta2, float post_eps, float pre_eps, int M) {
  extern __shared__ __align__(128) uint8_t ring[];
  __shared__ __align__(8) uint64_t full[NST];
  __shared__ float red[2][NW];
  const int t = threadIdx.x;
  float a1[NJ][4], b1[NJ][4], a2[NJ][4], b2[NJ][4];
  uint2 pw[NJ], qw[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int c = (j * NT + t) * 4;
    float4 x = __ldg(reinterpret_cast<const float4*>(alpha1 + c)), y = __ldg(reinterpret_cast<const float4*>(beta1 + c));
    float4 z = __ldg(reinterpret_cast<const float4*>(alpha2 + c)), w = __ldg(reinterpret_cast<const float4*>(beta2 + c));
    a1[j][0] = x.x; a1[j][1] = x.y; a1[j][2] = x.z; a1[j][3] = x.w; b1[j][0] = y.x; b1[j][1] = y.y; b1[j][2] = y.z; b1[j][3] = y.w;
    a2[j][0] = z.x; a2[j][1] = z.y; a2[j][2] = z.z; a2[j][3] = z.w; b2[j][0] = w.x; b2[j][1] = w.y; b2[j][2] = w.z; b2[j][3] = w.w;
    pw[j] = __ldg(reinterpret_cast<const uint2*>(pre_w + c));
    qw[j] = __ldg(reinterpret_cast<const uint2*>(post_w + c));
  }
  if (t == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) mbar_init(&full[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int G = gridDim.x;
  const int nrows = M > (int)blockIdx.x ? (M - 1 - (int)blockIdx.x) / G + 1 : 0;
  if (t == 0) {
    for (int k = 0; k < NST && k < nrows; ++k) {
      const size_t row = (size_t)blockIdx.x + (size_t)k * G;
      uint8_t* st = ring + k * STB3;
      mbar_expect(&full[k], STB3);
      bulk_g2s(st, stream + row * H, SB, &full[k]);
      bulk_g2s(st + SB, ab + row * H, AB, &full[k]);
      bulk_g2s(st + SB + AB, fb + row * H, AB, &full[k]);
    }
  }
  for (int k = 0; k < nrows; ++k) {
    const int s = k % NST;
    const size_t row = (size_t)blockIdx.x + (size_t)k * G;
    const float ra = __ldcg(rstd_a + row);
    mbar_wait(&full[s], (k / NST) & 1);
    const float* ss_ = reinterpret_cast<const float*>(ring + s * STB3);
    const __nv_bfloat16* sa_ = reinterpret_cast<const __nv_bfloat16*>(ring + s * STB3 + SB);
    const __nv_bfloat16* sf_ = reinterpret_cast<const __nv_bfloat16*>(ring + s * STB3 + SB + AB);
    float v[NJ][4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int c = (j * NT + t) * 4;
      uint2 fu = *reinterpret_cast<const uint2*>(sf_ + c);
      float2 f0 = bf2f(fu.x), f1 = bf2f(fu.y), w0 = bf2f(qw[j].x), w1 = bf2f(qw[j].y);
      v[j][0] = rbf(f0.x * w0.x); v[j][1] = rbf(f0.y * w0.y); v[j][2] = rbf(f1.x * w1.x); v[j][3] = rbf(f1.y * w1.y);
#pragma unroll
      for (int q = 0; q < 4; ++q) ss = fmaf(v[j][q], v[j][q], ss);
    }
    ss = block_sum<NW>(ss, red[0]);
    const float r1 = rsqrtf(ss / H + post_eps);
    float ss2 = 0.f;
    float* nsp = new_stream + row * H;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int c = (j * NT + t) * 4;
      float4 sv = *reinterpret_cast<const float4*>(ss_ + c);
      uint2 au = *reinterpret_cast<const uint2*>(sa_ + c);
      float2 x0 = bf2f(au.x), x1 = bf2f(au.y);
      float sx[4] = {sv.x, sv.y, sv.z, sv.w}, ax[4] = {x0.x, x0.y, x1.x, x1.y};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float s1 = a1[j][q] * sx[q] + b1[j][q] * rbf(ax[q] * ra);   // = the post-attention boundary's new stream
        v[j][q] = a2[j][q] * s1 + b2[j][q] * rbf(v[j][q] * r1);
        ss2 = fmaf(v[j][q], v[j][q], ss2);
      }
      st4(nsp + c, make_float4(v[j][0], v[j][1], v[j][2], v[j][3]));
    }
    ss2 = block_sum<NW>(ss2, red[1]);
    if (t == 0 && k + NST < nrows) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      const size_t nr = (size_t)blockIdx.x + (size_t)(k + NST) * G;
      uint8_t* st = ring + s * STB3;
      mbar_expect(&full[s], STB3);
      bulk_g2s(st, stream + nr * H, SB, &full[s]);
      bulk_g2s(st + SB, ab + nr * H, AB, &full[s]);
      bulk_g2s(st + SB + AB, fb + nr * H, AB, &full[s]);
    }
    const float r2 = rsqrtf(ss2 / H + pre_eps);
    __nv_bfloat16* op = out + row * H;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int c = (j * NT + t) * 4;
      float2 w0 = bf2f(pw[j].x), w1 = bf2f(pw[j].y);
      st2u(op + c, f2bf(v[j][0] * r2 * w0.x, v[j][1] * r2 * w0.y), f2bf(v[j][2] * r2 * w1.x, v[j][3] * r2 * w1.y));
    }
  }
}

}  // namespace okcbnd2


static cudaLaunchConfig_t mkcfg(int M, int64_t grid, size_t smem, cudaLaunchAttribute* attr, int dev) {
  static int nsm = 0;
  if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  int g = grid > 0 ? (int)grid : nsm;
  if (g > M) g = M;
  if (grid <= 0) { int per = (M + g - 1) / g; g = (M + per - 1) / per; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(g); cfg.blockDim = dim3(okcbnd2::NT); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; attr[0].val.programmaticStreamSerializationAllowed = BND_PDL;
  cfg.attrs = attr; cfg.numAttrs = 1;
  return cfg;
}

// post-attention boundary without the mid-stream store (mode 0 only): writes out + per-row post rstd
void okc_bnd_a(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor rstd, torch::Tensor pre_w,
               torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t grid) {
  const int M = branch.size(0);
  if (M == 0) return;
  cudaLaunchAttribute attr[1];
  auto cfg = mkcfg(M, grid, 3 * okcbnd2::STB, attr, branch.get_device());
  auto k = okcbnd2::bnd2_kernel<3, false, false, true>;
  static bool once = false;
  if (!once) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * okcbnd2::STB); once = true; }
  cudaLaunchKernelEx(&cfg, k, (const __nv_bfloat16*)branch.data_ptr(), stream.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(),
                     (float*)nullptr, (const __nv_bfloat16*)nullptr, (const __nv_bfloat16*)pre_w.data_ptr(), alpha.data_ptr<float>(),
                     beta.data_ptr<float>(), (float)post_eps, (float)pre_eps, M, rstd.data_ptr<float>());
}

// post-FFN boundary recomputing s1 (post weight input-scale, mode 3)
void okc_bnd_f(torch::Tensor fb, torch::Tensor stream, torch::Tensor ab, torch::Tensor rstd, torch::Tensor out, torch::Tensor new_stream,
               torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor alpha2,
               torch::Tensor beta2, double post_eps, double pre_eps, int64_t grid) {
  const int M = fb.size(0);
  if (M == 0) return;
  cudaLaunchAttribute attr[1];
  auto cfg = mkcfg(M, grid, 3 * okcbnd2::STB3, attr, fb.get_device());
  auto k = okcbnd2::bnd3_kernel<3>;
  static bool once = false;
  if (!once) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * okcbnd2::STB3); once = true; }
  cudaLaunchKernelEx(&cfg, k, (const __nv_bfloat16*)fb.data_ptr(), stream.data_ptr<float>(), (const __nv_bfloat16*)ab.data_ptr(),
                     (const float*)rstd.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), new_stream.data_ptr<float>(),
                     (const __nv_bfloat16*)post_w.data_ptr(), (const __nv_bfloat16*)pre_w.data_ptr(), alpha1.data_ptr<float>(),
                     beta1.data_ptr<float>(), alpha2.data_ptr<float>(), beta2.data_ptr<float>(), (float)post_eps, (float)pre_eps, M);
}

// mode: bit0 INSCALE, bit1 POSTW; nst 2 | 3 | 4; grid 0 = balanced one-CTA-per-SM grid
void okc_bnd(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor post_w,
             torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t mode,
             int64_t nst, int64_t grid) {
  const int M = branch.size(0);
  if (M == 0) return;
  static int nsm = 0;
  if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, branch.get_device());
  int g = grid > 0 ? (int)grid : nsm;
  if (g > M) g = M;
  if (grid <= 0) { int per = (M + g - 1) / g; g = (M + per - 1) / per; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(g); cfg.blockDim = dim3(okcbnd2::NT); cfg.dynamicSmemBytes = (size_t)nst * okcbnd2::STB;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; attr[0].val.programmaticStreamSerializationAllowed = BND_PDL;
  cfg.attrs = attr; cfg.numAttrs = 1;
  auto bp = (const __nv_bfloat16*)branch.data_ptr(); auto sp = stream.data_ptr<float>();
  auto opp = (__nv_bfloat16*)out.data_ptr(); auto np = new_stream.data_ptr<float>();
  auto qp = post_w.numel() ? (const __nv_bfloat16*)post_w.data_ptr() : nullptr; auto pp = (const __nv_bfloat16*)pre_w.data_ptr();
  auto ap = alpha.data_ptr<float>(), bep = beta.data_ptr<float>();
  float e1 = (float)post_eps, e2 = (float)pre_eps;
#define L(NS, IS, PW) do { auto k = okcbnd2::bnd2_kernel<NS, IS, PW, false>; static bool once = false; \
    if (!once) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, NS * okcbnd2::STB); once = true; } \
    cudaLaunchKernelEx(&cfg, k, bp, sp, opp, np, qp, pp, ap, bep, e1, e2, M, (float*)nullptr); } while (0)
#define LM(NS) do { if (mode == 0) L(NS, false, false); else if (mode == 3) L(NS, true, true); else L(NS, false, true); } while (0)
  if (nst == 2) LM(2); else if (nst == 4) LM(4); else LM(3);
#undef LM
#undef L
}
"""
_SP_BND_CPP = r"""void okc_bnd_a(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor rstd, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t grid);
void okc_bnd_f(torch::Tensor fb, torch::Tensor stream, torch::Tensor ab, torch::Tensor rstd, torch::Tensor out, torch::Tensor new_stream, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor alpha2, torch::Tensor beta2, double post_eps, double pre_eps, int64_t grid);
void okc_bnd(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t mode, int64_t nst, int64_t grid);"""
_SP_BND_EXT = None


def _sp_bnd_ext():
    global _SP_BND_EXT
    if _SP_BND_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _SP_BND_EXT = load_inline("okc_sp_bnd2_m962_p1c0w0", cpp_sources=_SP_BND_CPP, cuda_sources=_SP_BND_CU, functions=["okc_bnd", "okc_bnd_a", "okc_bnd_f"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                                  verbose=False)
    return _SP_BND_EXT


def _sp_bnd_args(op):
    # the SGLang op's own cached effective weights / gates (bf16 norm weights, fp32 alpha/beta), eps and kernel mode
    op._ensure_cached_weights(torch.bfloat16)
    ok = (op._hidden_size == 8192 and op._cc_alpha.numel() == 8192 and op._cc_beta.numel() == 8192
          and op._cc_pre_weight.numel() == 8192 and op._use_residual_gate)
    mode = (1 if op._post_norm_is_input_scale else 0) | (2 if op._post_norm.has_weight else 0)
    if mode == 1:
        ok = False
    return (ok, op._cc_post_weight, op._cc_pre_weight, op._cc_alpha, op._cc_beta, float(op._post_norm.eps), float(op._pre_norm.eps), mode)


def _sp_ok(state, key, stream, branch):
    a = state["sp_bnd"][key]
    return (SP_BND and a[0] and 8 < branch.shape[0] <= SP_BND_MAX_T and branch.dtype == torch.bfloat16 and stream.dtype == torch.float32
            and branch.is_contiguous() and stream.is_contiguous() and branch.shape == stream.shape and branch.shape[1] == 8192)


def _sp_boundary(state, key, stream, branch):
    """FusedPostNormResidualPreNorm(stream, branch, bf16) without router output: (output bf16, new stream fp32)"""
    a = state["sp_bnd"][key]
    if not (SP_BND and a[0] and 8 < branch.shape[0] <= SP_BND_MAX_T and branch.dtype == torch.bfloat16 and stream.dtype == torch.float32
            and branch.is_contiguous() and stream.is_contiguous() and branch.shape == stream.shape and branch.shape[1] == 8192):
        o, s, _ = state[key](stream, branch, branch_dtype=torch.bfloat16)
        return o, s
    o = torch.empty(branch.shape, dtype=torch.bfloat16, device=branch.device)
    s = torch.empty(branch.shape, dtype=torch.float32, device=branch.device)
    _sp_bnd_ext().okc_bnd(branch, stream, o, s, *a[1:], SP_BND_NST, 0)
    return o, s


# ---- nvP E: FP8 wgmma prefill attention (pa lane's pa4 kernel, work/muse_prefill_layer/pa2/pa4_kernel.py md5 57a23364)
_PA_CU = r"""#define NCONS 3
#define NSTAGE 4
#define POFF 8.0f
#define POLY_DEG 2
#define RR_HAND 40
#define SUM_MODE 1
#define ONESROW 1

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
#include <ATen/cuda/CUDAContext.h>
#include <cstdio>

#define DEV __device__ __forceinline__
namespace pa {

constexpr int BM = 64 * NCONS, BN = 128, HD = 64;
constexpr int TOK_PER_TILE = BM / 8;         // packed GQA: 8 q heads per kv head -> 8 rows per token
constexpr int TILE_BYTES = BN * HD;          // 8 KB for K, 8 KB for Vt
constexpr int ONES_BYTES = SUM_MODE ? 1024 : 0;  // Vt rows 64..71: row 64 = 1.0, the row-sum column of the PV GEMM
constexpr int STAGE_BYTES = 2 * TILE_BYTES + ONES_BYTES;
constexpr int NO = SUM_MODE ? 36 : 32;       // O accumulator regs: m64n72 / m64n64
constexpr int Q_BYTES = BM * HD;
constexpr int NTHREADS = 128 * (NCONS + 1);
constexpr int SMEM_BYTES = 1024 + Q_BYTES + NSTAGE * STAGE_BYTES + 256;

// ------------------------------------------------------------------ PTX helpers
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t* b, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt)); }
DEV void mbar_expect_tx(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory"); }
DEV void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
DEV bool mbar_try(uint64_t* b, int parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return ok != 0;
}
DEV bool mbar_test(uint64_t* b, int parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return ok != 0;
}
DEV void mbar_wait(uint64_t* b, int parity) {
  while (!mbar_try(b, parity)) {}
}
DEV void bulk_g2s(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory"); }
DEV void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
#define TR(k) do {} while (0)
#define MARK(v) do {} while (0)
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void fence_regs(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> DEV void fence_regs_u(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int R> DEV void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(R)); }
template <int R> DEV void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(R)); }

// smem matrix descriptor: K-major, swizzle 64B (type 2) or 128B (type 1)
DEV uint64_t make_desc(uint32_t saddr, int sbo_bytes, int swz_type) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                       // LBO (unused for swizzled K-major)
  d |= (uint64_t)((sbo_bytes >> 4) & 0x3FFF) << 32;
  d |= (uint64_t)swz_type << 62;
  return d;
}

// S[64x128] (+)= A[64x32] * B[128x32]^T, e4m3, f32 accum, both from smem
DEV void wgmma_ss_64x128(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
    " %64, %65, p, 1, 1;\n}"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "r"(scale_d));
}
// O[64xN] += P[64x32](regs) * Vt[Nx32]^T   (N = 64, or 72 with the row-sum column)
DEV void wgmma_rs_64x64(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, p, 1, 1;\n}"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEV void wgmma_rs_64x72(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
    " {%36,%37,%38,%39}, %40, p, 1, 1;\n}"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db) {
  wgmma_rs_64x72(d, a, db);
}

DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// FA4-style polynomial exp2 on the FMA pipe, x <= 0 expected. POLY_DEG 2 (default) or 3.
DEV float ex2_poly(float x) {
  const float R = 12582912.f;  // 1.5 * 2^23
  x = fmaxf(x, -127.f);
  float xr; asm("add.rm.ftz.f32 %0, %1, %2;" : "=f"(xr) : "f"(x), "f"(R));
  float xi = xr - R;
  float f = x - xi;
  float p = fmaf(f, 0.330107033252716064453125f, 0.6657850742340087890625f);
  p = fmaf(f, p, 1.0f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(xr) << 23));
}
// two exps via f16x2 MUFU, result packed as 2 e4m3 (low byte = x0); optionally also the fp32 pair sum
DEV uint16_t ex2_f16_pack2_sum(float x0, float x1, float& sum) {
  uint32_t h; uint16_t e;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(x1), "f"(x0));
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(h) : "r"(h));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e) : "r"(h));
  float f0, f1;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"((uint16_t)(h & 0xffff)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"((uint16_t)(h >> 16)));
  sum += f0 + f1;
  return e;
}
// two exps via f16x2 MUFU, result packed as 2 e4m3 (low byte = x0)
DEV uint16_t ex2_f16_pack2(float x0, float x1) {
  uint32_t h; uint16_t e;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(x1), "f"(x0));
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(h) : "r"(h));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e) : "r"(h));
  return e;
}
// ---- f16x2 helpers (lo = first element)
DEV uint32_t f16x2_of(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEV uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV uint32_t hex2(uint32_t a) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DEV uint16_t e4m3x2_of_f16x2(uint32_t a) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(a)); return r; }
DEV float f32_of_f16lo(uint32_t a) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"((uint16_t)(a & 0xffffu))); return r; }
DEV float f32_of_f16hi(uint32_t a) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"((uint16_t)(a >> 16))); return r; }
DEV uint32_t f16x2_splat(float v) { uint16_t h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v)); return (uint32_t)h | ((uint32_t)h << 16); }
DEV uint32_t pack4_e4m3(float a0, float a1, float a2, float a3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(a1), "f"(a0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(a3), "f"(a2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

struct Params {
  const uint8_t* q;        // [T, 16, 64] e4m3
  const uint8_t* kg;       // [B, 2, NT, 128, 64]
  const uint8_t* vt;       // [B, 2, NT, 64, 128]
  const int* cache_seqlens;// [B]
  const int* cu_q;         // [B+1]
  __nv_bfloat16* out;      // [T, 16, 64]
  float* opart;            // [nsplit, T*16, 64]  (nsplit > 1)
  float* lse;              // [nsplit, T*16]
  int B, L, NT, MT, nsplit; // MT = m tiles per batch
  int win;                 // 0 = full; else key j is valid for token at position p iff j >= p - win (win = window - 1)
  float scale_log2;
  int* dbg;
};

// ------------------------------------------------------------------ attention kernel
__global__ void __launch_bounds__(NTHREADS, 1) attn_kernel(const Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sQ = smem;
  uint8_t* sKV = smem + Q_BYTES;                            // stage s: K at s*STAGE_BYTES, Vt at +TILE_BYTES
  uint64_t* full = (uint64_t*)(smem + Q_BYTES + NSTAGE * STAGE_BYTES);
  uint64_t* empty = full + NSTAGE;

  const int tid = threadIdx.x;
  const int wg = tid / 128;         // 0 producer, 1..NCONS consumers
  int item = blockIdx.x;
  const int sp = item % p.nsplit; item /= p.nsplit;
  int mt = item % p.MT; item /= p.MT;
  const int h = item % 2; const int b = item / 2;
  mt = p.MT - 1 - mt;   // long rows first (causal: later tokens see more keys)
  const int seqlen = p.cache_seqlens[b];
  const int L = p.L;
  const int t0 = mt * TOK_PER_TILE;
  const int qbase = p.cu_q[b];
  int kv_end = seqlen - L + t0 + TOK_PER_TILE; if (kv_end > seqlen) kv_end = seqlen;
  const int ntiles = (kv_end + BN - 1) / BN;
  int tile_lo = 0;
  if (p.win > 0) { int klo = seqlen - L + t0 - p.win; if (klo > 0) tile_lo = klo / BN; }
  const int nt_span = ntiles - tile_lo;
  const int n_begin = tile_lo + (int)(((long long)nt_span * sp) / p.nsplit);
  const int n_end = tile_lo + (int)(((long long)nt_span * (sp + 1)) / p.nsplit);

  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCONS); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<(NCONS == 3 ? 24 : 40)>();
    if (tid == 0) {
      const uint8_t* kgb = p.kg + ((size_t)(b * 2 + h) * p.NT) * TILE_BYTES;
      const uint8_t* vtb = p.vt + ((size_t)(b * 2 + h) * p.NT) * TILE_BYTES;
      int s = 0, phase = 0;
      for (int n = n_begin; n < n_end; ++n) {
        mbar_wait(&empty[s], phase ^ 1);
        mbar_expect_tx(&full[s], 2 * TILE_BYTES);
        bulk_g2s(sKV + s * STAGE_BYTES, kgb + (size_t)n * TILE_BYTES, TILE_BYTES, &full[s]);
        bulk_g2s(sKV + s * STAGE_BYTES + TILE_BYTES, vtb + (size_t)n * TILE_BYTES, TILE_BYTES, &full[s]);
        if (++s == NSTAGE) { s = 0; phase ^= 1; }
      }
    }
    return;
  }
  setmaxnreg_inc<(NCONS == 3 ? 160 : 232)>();
  const int cw = wg - 1;            // consumer index -> rows cw*64 ..
  const int ct = tid - 128 * (cw + 1);  // 0..127 within WG
  const int warp = ct / 32, lane = ct % 32;
  const int r0 = cw * 64 + warp * 16 + lane / 4;  // row of d[.. +0,+1]; r0 + 8 for d[.. +2,+3]
  const int q4 = lane % 4;

  // ---- Q tile -> smem (SW64), rows cw*64 .. +63: 64 rows x 4 chunks = 256 chunks, 2 per thread
  {
    for (int i = 0; i < 2; ++i) {
      int chunk = ct + i * 128;
      int r = cw * 64 + chunk / 4, c = chunk % 4;
      int tok = t0 + r / 8, hh = r % 8;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (tok < L) v = *(const uint4*)(p.q + ((size_t)(qbase + tok) * 16 + h * 8 + hh) * 64 + c * 16);
      *(uint4*)(sQ + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;
    }
    for (int i = ct; i < NSTAGE * 64; i += 128) {
      int st = i / 64, c = i % 64;
      uint32_t v = 0x38383838u;
      *(uint4*)(sKV + st * STAGE_BYTES + 2 * TILE_BYTES + c * 16) = make_uint4(v, v, v, v);
    }
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
  }
  float o[NO];
#pragma unroll
  for (int i = 0; i < NO; ++i) o[i] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const int tok0 = t0 + (r0 / 8), tok1 = tok0 + 1;   // rows r0 and r0+8 are consecutive tokens
  const int lim0 = seqlen - L + tok0, lim1 = seqlen - L + tok1;  // inclusive key limits
  const int lim_wg = seqlen - L + t0 + cw * 8;        // smallest limit in this WG
  const int lo0 = (p.win > 0) ? lim0 - p.win : -1, lo1 = (p.win > 0) ? lim1 - p.win : -1;   // inclusive lower key limits
  const int lo_wg = (p.win > 0) ? lim_wg + 7 - p.win : -1;                                // largest lower limit in this WG
  const uint64_t descQ = make_desc(smem_u32(sQ + cw * 64 * 64), 512, 2);
  const float sl2 = p.scale_log2;

  // softmax of one S tile -> P fragments (fp8); updates m (and l for SUM_MODE 0); returns alpha per row
  bool rescaled = true;
  auto softmax_tile = [&](float* sacc, uint32_t* pf, int n, float& al0, float& al1) {
    const int kbase = n * BN;
    const bool masked = (kbase + BN - 1 > lim_wg) || (kbase < lo_wg);
    if (kbase < lo_wg) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = kbase + j * 8 + q4 * 2;
        if (col < lo0) sacc[j * 4 + 0] = -INFINITY;
        if (col + 1 < lo0) sacc[j * 4 + 1] = -INFINITY;
        if (col < lo1) sacc[j * 4 + 2] = -INFINITY;
        if (col + 1 < lo1) sacc[j * 4 + 3] = -INFINITY;
      }
    }
    if (kbase + BN - 1 > lim_wg) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = kbase + j * 8 + q4 * 2;
        if (col > lim0) sacc[j * 4 + 0] = -INFINITY;
        if (col + 1 > lim0) sacc[j * 4 + 1] = -INFINITY;
        if (col > lim1) sacc[j * 4 + 2] = -INFINITY;
        if (col + 1 > lim1) sacc[j * 4 + 3] = -INFINITY;
      }
    }
    // row max as a balanced tree (ILP 16 instead of a 16-deep chain); scalar temporaries only
    float a0_0 = fmaxf(sacc[0], sacc[1]);
    float a0_1 = fmaxf(sacc[4], sacc[5]);
    float a0_2 = fmaxf(sacc[8], sacc[9]);
    float a0_3 = fmaxf(sacc[12], sacc[13]);
    float a0_4 = fmaxf(sacc[16], sacc[17]);
    float a0_5 = fmaxf(sacc[20], sacc[21]);
    float a0_6 = fmaxf(sacc[24], sacc[25]);
    float a0_7 = fmaxf(sacc[28], sacc[29]);
    float a0_8 = fmaxf(sacc[32], sacc[33]);
    float a0_9 = fmaxf(sacc[36], sacc[37]);
    float a0_10 = fmaxf(sacc[40], sacc[41]);
    float a0_11 = fmaxf(sacc[44], sacc[45]);
    float a0_12 = fmaxf(sacc[48], sacc[49]);
    float a0_13 = fmaxf(sacc[52], sacc[53]);
    float a0_14 = fmaxf(sacc[56], sacc[57]);
    float a0_15 = fmaxf(sacc[60], sacc[61]);
    float b0_0 = fmaxf(a0_0, a0_1);
    float b0_1 = fmaxf(a0_2, a0_3);
    float b0_2 = fmaxf(a0_4, a0_5);
    float b0_3 = fmaxf(a0_6, a0_7);
    float b0_4 = fmaxf(a0_8, a0_9);
    float b0_5 = fmaxf(a0_10, a0_11);
    float b0_6 = fmaxf(a0_12, a0_13);
    float b0_7 = fmaxf(a0_14, a0_15);
    float b0_8 = fmaxf(b0_0, b0_1);
    float b0_9 = fmaxf(b0_2, b0_3);
    float b0_10 = fmaxf(b0_4, b0_5);
    float b0_11 = fmaxf(b0_6, b0_7);
    float b0_12 = fmaxf(b0_8, b0_9);
    float b0_13 = fmaxf(b0_10, b0_11);
    float b0_14 = fmaxf(b0_12, b0_13);
    float mx0 = b0_14;
    float a1_0 = fmaxf(sacc[2], sacc[3]);
    float a1_1 = fmaxf(sacc[6], sacc[7]);
    float a1_2 = fmaxf(sacc[10], sacc[11]);
    float a1_3 = fmaxf(sacc[14], sacc[15]);
    float a1_4 = fmaxf(sacc[18], sacc[19]);
    float a1_5 = fmaxf(sacc[22], sacc[23]);
    float a1_6 = fmaxf(sacc[26], sacc[27]);
    float a1_7 = fmaxf(sacc[30], sacc[31]);
    float a1_8 = fmaxf(sacc[34], sacc[35]);
    float a1_9 = fmaxf(sacc[38], sacc[39]);
    float a1_10 = fmaxf(sacc[42], sacc[43]);
    float a1_11 = fmaxf(sacc[46], sacc[47]);
    float a1_12 = fmaxf(sacc[50], sacc[51]);
    float a1_13 = fmaxf(sacc[54], sacc[55]);
    float a1_14 = fmaxf(sacc[58], sacc[59]);
    float a1_15 = fmaxf(sacc[62], sacc[63]);
    float b1_0 = fmaxf(a1_0, a1_1);
    float b1_1 = fmaxf(a1_2, a1_3);
    float b1_2 = fmaxf(a1_4, a1_5);
    float b1_3 = fmaxf(a1_6, a1_7);
    float b1_4 = fmaxf(a1_8, a1_9);
    float b1_5 = fmaxf(a1_10, a1_11);
    float b1_6 = fmaxf(a1_12, a1_13);
    float b1_7 = fmaxf(a1_14, a1_15);
    float b1_8 = fmaxf(b1_0, b1_1);
    float b1_9 = fmaxf(b1_2, b1_3);
    float b1_10 = fmaxf(b1_4, b1_5);
    float b1_11 = fmaxf(b1_6, b1_7);
    float b1_12 = fmaxf(b1_8, b1_9);
    float b1_13 = fmaxf(b1_10, b1_11);
    float b1_14 = fmaxf(b1_12, b1_13);
    float mx1 = b1_14;
    if (!ONESROW && __any_sync(0xffffffffu, (mx0 * sl2 > m0) || (mx1 * sl2 > m1)))
    {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    }
    {
      static_assert(SUM_MODE == 1, "ONESROW needs the ones-row denominator");
      float t0 = mx0 * sl2, t1 = mx1 * sl2;                     // this lane's tile maxima, scaled domain
      al0 = 1.f; al1 = 1.f; rescaled = false;
      if (__any_sync(0xffffffffu, (t0 > m0) || (t1 > m1))) {
        t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));
        const float n0 = fmaxf(m0, t0), n1 = fmaxf(m1, t1);
        al0 = ex2(m0 - n0); al1 = ex2(m1 - n1);
        m0 = n0; m1 = n1; rescaled = true;
      }
      const float c0 = POFF - m0, c1 = POFF - m1;
      named_bar_sync(4 + cw, 256);
#pragma unroll
      for (int i = 0; i < 64; ++i) {
        sacc[i] = ex2(fmaf(sacc[i], sl2, (i & 2) ? c1 : c0));
        if (i == RR_HAND - 1) {
          fence_regs<RR_HAND>(sacc);
          if (!(cw == NCONS - 1 && n == n_end - 1)) named_bar_arrive(4 + (cw + 1 == NCONS ? 0 : cw + 1), 256);
        }
      }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int j0 = 4 * ks + 2 * half;
          pf[ks * 4 + 2 * half + 0] = pack4_e4m3(sacc[j0 * 4 + 0], sacc[j0 * 4 + 1], sacc[j0 * 4 + 4], sacc[j0 * 4 + 5]);
          pf[ks * 4 + 2 * half + 1] = pack4_e4m3(sacc[j0 * 4 + 2], sacc[j0 * 4 + 3], sacc[j0 * 4 + 6], sacc[j0 * 4 + 7]);
        }
      }
    }
  };
  auto rescale_o = [&](float al0, float al1) {
    if (!rescaled) return;
#pragma unroll
    for (int j = 0; j < NO / 4; ++j) { o[j * 4 + 0] *= al0; o[j * 4 + 1] *= al0; o[j * 4 + 2] *= al1; o[j * 4 + 3] *= al1; }
  };
  auto issue_pv = [&](const uint32_t* pf, const uint8_t* sV) {
    const uint64_t descV = make_desc(smem_u32(sV), 1024, 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_rs(o, &pf[ks * 4], descV + 2 * ks);
  };
  auto issue_qk = [&](float* sacc, const uint8_t* sK) {
    const uint64_t descK = make_desc(smem_u32(sK), 512, 2);
    wgmma_ss_64x128(sacc, descQ, descK, 0);
    wgmma_ss_64x128(sacc, descQ + 2, descK + 2, 1);
  };
#define PP_SYNC() do {} while (0)
#define PP_ARRIVE() do {} while (0)
  if (cw == NCONS - 1 && n_begin < n_end) named_bar_arrive(4, 256);   // consumer 0 takes the first exp turn
  int s = 0, phase = 0;
  float sacc[64];
  uint32_t pA[16], pB[16];
  int n = n_begin;
  const long long tbase = clock64();
  if (n < n_end) {
    mbar_wait(&full[s], phase);
    PP_SYNC();
    wg_fence();
    issue_qk(sacc, sKV + s * STAGE_BYTES);
    wg_commit();
    PP_ARRIVE();
    wg_wait<0>();
    fence_regs<64>(sacc);
    float al0, al1;
    softmax_tile(sacc, pA, n, al0, al1);
    ++n;
  }
  // steady state: QK(n) and PV(n-1) in flight while softmax(n) runs; P double-buffered in registers (compile-time select)
  auto step = [&](auto BUF) {
    constexpr int buf = decltype(BUF)::value;
    uint32_t* pPrev = buf ? pB : pA; uint32_t* pNext = buf ? pA : pB;
    int s2 = (s + 1 == NSTAGE) ? 0 : s + 1; int ph2 = (s + 1 == NSTAGE) ? (phase ^ 1) : phase;
    TR(0);
    mbar_wait(&full[s2], ph2);
    TR(1);
    PP_SYNC();
    fence_regs<NO>(o); fence_regs_u<16>(pPrev);
    wg_fence();
    issue_qk(sacc, sKV + s2 * STAGE_BYTES);
    wg_commit();
    issue_pv(pPrev, sKV + s * STAGE_BYTES + TILE_BYTES);
    wg_commit();
    TR(2);
    PP_ARRIVE();
    wg_wait<1>();
    TR(3);
    fence_regs<64>(sacc);
    float al0, al1;
    softmax_tile(sacc, pNext, n, al0, al1);
    TR(4);
    wg_wait<0>();
    TR(5);
    fence_regs<NO>(o);
    if (ct == 0) mbar_arrive(&empty[s]);
    rescale_o(al0, al1);
    TR(6);
    s = s2; phase = ph2; ++n;
  };
  using B0 = std::integral_constant<int, 0>; using B1 = std::integral_constant<int, 1>;
  while (n_end - n >= 2) { step(B0{}); step(B1{}); }
  if (n < n_end) {
    step(B0{});
    fence_regs<NO>(o); fence_regs_u<16>(pB);
    wg_fence(); issue_pv(pB, sKV + s * STAGE_BYTES + TILE_BYTES); wg_commit(); wg_wait<0>();
    fence_regs<NO>(o);
    if (ct == 0) mbar_arrive(&empty[s]);
  } else if (n_begin < n_end) {
    fence_regs<NO>(o); fence_regs_u<16>(pA);
    wg_fence(); issue_pv(pA, sKV + s * STAGE_BYTES + TILE_BYTES); wg_commit(); wg_wait<0>();
    fence_regs<NO>(o);
    if (ct == 0) mbar_arrive(&empty[s]);
  }
  // ---- epilogue
  l0 = o[32];
  l1 = o[34];
  const int hh0 = r0 % 8;      // r0 and r0+8 share the head slot (8 rows per token)
  const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
  if (p.nsplit == 1) {
    if (tok0 < L) {
      __nv_bfloat16* dst = p.out + ((size_t)(qbase + tok0) * 16 + h * 8 + hh0) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) *(__nv_bfloat162*)(dst + j * 8 + q4 * 2) = __floats2bfloat162_rn(o[j * 4 + 0] * i0, o[j * 4 + 1] * i0);
    }
    if (tok1 < L) {
      __nv_bfloat16* dst = p.out + ((size_t)(qbase + tok1) * 16 + h * 8 + hh0) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) *(__nv_bfloat162*)(dst + j * 8 + q4 * 2) = __floats2bfloat162_rn(o[j * 4 + 2] * i1, o[j * 4 + 3] * i1);
    }
  } else {
    const size_t rows = (size_t)p.cu_q[p.B] * 16;
    if (tok0 < L) {
      size_t row = (size_t)(qbase + tok0) * 16 + h * 8 + hh0;
      float* dst = p.opart + (sp * rows + row) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) *(float2*)(dst + j * 8 + q4 * 2) = make_float2(o[j * 4 + 0] * i0, o[j * 4 + 1] * i0);
      if (q4 == 0) p.lse[sp * rows + row] = (l0 > 0.f) ? m0 - POFF + __log2f(l0) : -INFINITY;
    }
    if (tok1 < L) {
      size_t row = (size_t)(qbase + tok1) * 16 + h * 8 + hh0;
      float* dst = p.opart + (sp * rows + row) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) *(float2*)(dst + j * 8 + q4 * 2) = make_float2(o[j * 4 + 2] * i1, o[j * 4 + 3] * i1);
      if (q4 == 0) p.lse[sp * rows + row] = (l1 > 0.f) ? m1 - POFF + __log2f(l1) : -INFINITY;
    }
  }
}

// ------------------------------------------------------------------ combine: one warp per row
__global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ opart, const float* __restrict__ lse,
                                                      __nv_bfloat16* out, int rows, int nsplit) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  float mx = -INFINITY;
  for (int s = 0; s < nsplit; ++s) mx = fmaxf(mx, lse[(size_t)s * rows + row]);
  float2 acc = make_float2(0.f, 0.f); float den = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    float l = lse[(size_t)s * rows + row];
    if (l == -INFINITY) continue;
    float w = ex2(l - mx);
    float2 v = *(const float2*)(opart + ((size_t)s * rows + row) * 64 + lane * 2);
    acc.x += w * v.x; acc.y += w * v.y; den += w;
  }
  float inv = den > 0.f ? 1.f / den : 0.f;
  *(__nv_bfloat162*)(out + (size_t)row * 64 + lane * 2) = __floats2bfloat162_rn(acc.x * inv, acc.y * inv);
}

// ------------------------------------------------------------------ gather: one block per (tile, batch)
// k_cache/v_cache: [pages*P][2][64] bytes (page size P), page_table [B][NP]
__global__ void __launch_bounds__(256) gather_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                     const int* __restrict__ pt, const int* __restrict__ seqlens,
                                                     uint8_t* kg, uint8_t* vt, int NP, int P, int NT, int t_first, int win) {
  __shared__ __align__(16) uint8_t sraw[2][128][80];   // V rows (padded stride 80 B: conflict-free column reads)
  __shared__ __align__(16) uint8_t sv[2][64][128];     // V^T, slot-permuted
  __shared__ int srow[128];                            // cache row index per key (-1 = none)
  const int b = blockIdx.y, tid = threadIdx.x;
  const int S = seqlens[b];
  const int t = blockIdx.x + (win > 0 ? max(0, S - win) / 128 : win < 0 ? max(0, S + win) / 128 : t_first);
  if (t >= NT) return;
  if (tid < 128) {
    int j = t * 128 + tid;
    int pg = (j < S) ? pt[b * NP + j / P] : -1;
    srow[tid] = (pg >= 0) ? (int)(pg * P + (j % P)) : -1;
  }
  __syncthreads();
  const size_t tile_off = ((size_t)(b * 2) * NT + t) * TILE_BYTES;  // head 0; head 1 at + NT*TILE_BYTES
  if (win == 0)
  // pA2 coalesced: 16-B chunk q = tid + 256 i -> (key r = q >> 3, head hh = (q >> 2) & 1, chunk c = q & 3): a warp
  // load covers 4 whole 128-B cache rows (both heads), full sectors; 8 loads in flight per thread
  {
    uint4 k[4], v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = tid + 256 * i, r = q >> 3, hc = q & 7;
      const int row = srow[r];
      if (row >= 0) {
        k[i] = __ldg((const uint4*)(kc + (size_t)row * 128 + hc * 16));
        v[i] = __ldg((const uint4*)(vc + (size_t)row * 128 + hc * 16));
      } else {
        k[i] = make_uint4(0, 0, 0, 0); v[i] = make_uint4(0, 0, 0, 0);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = tid + 256 * i, r = q >> 3, hh = (q >> 2) & 1, c = q & 3;
      *(uint4*)(kg + tile_off + (size_t)hh * NT * TILE_BYTES + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = k[i];
      *(uint4*)(&sraw[hh][r][c * 16]) = v[i];
    }
  }
  else
  // thread -> key r = tid/2, head hh = tid%2: 64 B of K and 64 B of V
  {
    int r = tid >> 1, hh = tid & 1;
    int row = srow[r];
    uint4 k[4], v[4];
    if (row >= 0) {
      const uint8_t* ks = kc + (size_t)row * 128 + hh * 64;
      const uint8_t* vs = vc + (size_t)row * 128 + hh * 64;
#pragma unroll
      for (int c = 0; c < 4; ++c) k[c] = __ldg((const uint4*)(ks + c * 16));
#pragma unroll
      for (int c = 0; c < 4; ++c) v[c] = __ldg((const uint4*)(vs + c * 16));
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) { k[c] = make_uint4(0, 0, 0, 0); v[c] = make_uint4(0, 0, 0, 0); }
    }
    uint8_t* dst = kg + tile_off + (size_t)hh * NT * TILE_BYTES + r * 64;
#pragma unroll
    for (int c = 0; c < 4; ++c) *(uint4*)(dst + ((c ^ ((r >> 1) & 3)) << 4)) = k[c];
#pragma unroll
    for (int c = 0; c < 4; ++c) *(uint4*)(&sraw[hh][r][c * 16]) = v[c];
  }
  __syncthreads();
  // transpose: thread -> (head hh, d-group dg of 16, slot group sg of 4 slots): 2 * 4 * 32 = 256
  {
    int hh = tid >> 7, dg = (tid >> 5) & 3, sg = tid & 31;
    int g = sg >> 2, q = sg & 3;                 // slots 4q..4q+3 <- keys 2q, 2q+1, 2q+8, 2q+9 of 16-group g
    const int keys[4] = {g * 16 + 2 * q, g * 16 + 2 * q + 1, g * 16 + 2 * q + 8, g * 16 + 2 * q + 9};
    uint4 v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = *(const uint4*)(&sraw[hh][keys[i]][dg * 16]);
    const uint32_t* w0 = (const uint32_t*)&v[0]; const uint32_t* w1 = (const uint32_t*)&v[1];
    const uint32_t* w2 = (const uint32_t*)&v[2]; const uint32_t* w3 = (const uint32_t*)&v[3];
#pragma unroll
    for (int c = 0; c < 4; ++c) {        // 4 d values per 32-bit word c
      uint32_t lo01 = __byte_perm(w0[c], w1[c], 0x5140);
      uint32_t hi01 = __byte_perm(w0[c], w1[c], 0x7362);
      uint32_t lo23 = __byte_perm(w2[c], w3[c], 0x5140);
      uint32_t hi23 = __byte_perm(w2[c], w3[c], 0x7362);
      uint32_t d0 = __byte_perm(lo01, lo23, 0x5410), d1 = __byte_perm(lo01, lo23, 0x7632);
      uint32_t d2 = __byte_perm(hi01, hi23, 0x5410), d3 = __byte_perm(hi01, hi23, 0x7632);
      int d = dg * 16 + c * 4;
      *(uint32_t*)&sv[hh][d + 0][sg * 4] = d0; *(uint32_t*)&sv[hh][d + 1][sg * 4] = d1;
      *(uint32_t*)&sv[hh][d + 2][sg * 4] = d2; *(uint32_t*)&sv[hh][d + 3][sg * 4] = d3;
    }
  }
  __syncthreads();
  // write Vt: 2 heads x 64 rows x 8 chunks = 1024 chunks, 4 per thread
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int idx = tid + i * 256;
    int hh = idx >> 9, d = (idx >> 3) & 63, c = idx & 7;
    uint4 v = *(const uint4*)&sv[hh][d][c * 16];
    *(uint4*)(vt + tile_off + (size_t)hh * NT * TILE_BYTES + d * 128 + ((c ^ (d & 7)) << 4)) = v;
  }
}

// nvP: split combine fused with SGLang's FusedRMSNormGate (bf16 attention output -> fp32 RMS over 64 -> x sigmoid(gate))
__global__ void __launch_bounds__(256) combine_ng_kernel(const float* __restrict__ opart, const float* __restrict__ lse,
                                                         const __nv_bfloat16* gate, int gstride, __nv_bfloat16* out, int rows, int nsplit, float eps) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  float mx = -INFINITY;
  for (int s = 0; s < nsplit; ++s) mx = fmaxf(mx, lse[(size_t)s * rows + row]);
  float2 acc = make_float2(0.f, 0.f); float den = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    float l = lse[(size_t)s * rows + row];
    if (l == -INFINITY) continue;
    float w = ex2(l - mx);
    float2 v = *(const float2*)(opart + ((size_t)s * rows + row) * 64 + lane * 2);
    acc.x += w * v.x; acc.y += w * v.y; den += w;
  }
  float inv = den > 0.f ? 1.f / den : 0.f;
  float2 x = __bfloat1622float2(__floats2bfloat162_rn(acc.x * inv, acc.y * inv));
  float ss = x.x * x.x + x.y * x.y;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rstd = 1.f / sqrtf(ss / 64.f + eps);
  const int tok = row / 16, hd = row % 16;
  float2 g = __bfloat1622float2(*(const __nv_bfloat162*)(gate + (size_t)tok * gstride + hd * 64 + lane * 2));
  float y0 = x.x * rstd * (1.f / (1.f + __expf(-g.x))), y1 = x.y * rstd * (1.f / (1.f + __expf(-g.y)));
  *(__nv_bfloat162*)(out + (size_t)row * 64 + lane * 2) = __floats2bfloat162_rn(y0, y1);
}

// pS CB: combine_ng v2: 16 lanes x float4 per row, 2 rows per warp
__global__ void __launch_bounds__(256) combine_ng2_kernel(const float* __restrict__ opart, const float* __restrict__ lse,
                                                          const __nv_bfloat16* gate, int gstride, __nv_bfloat16* out, int rows, int nsplit, float eps) {
  const int lane = threadIdx.x % 32, l16 = lane & 15;
  const int row = blockIdx.x * 16 + (threadIdx.x / 32) * 2 + (lane >> 4);
  const bool ok = row < rows;
  const int rr = ok ? row : 0;
  float ls[4]; float4 v[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (s < nsplit) {
      ls[s] = lse[(size_t)s * rows + rr];
      v[s] = *(const float4*)(opart + ((size_t)s * rows + rr) * 64 + l16 * 4);
    } else { ls[s] = -INFINITY; v[s] = make_float4(0.f, 0.f, 0.f, 0.f); }
  }
  const int tok = rr / 16, hd = rr % 16;
  const uint2 graw = *(const uint2*)(gate + (size_t)tok * gstride + hd * 64 + l16 * 4);
  float mx = -INFINITY;
#pragma unroll
  for (int s = 0; s < 4; ++s) if (s < nsplit) mx = fmaxf(mx, ls[s]);
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f); float den = 0.f;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (s < nsplit && ls[s] != -INFINITY) {
      const float w = ex2(ls[s] - mx);
      acc.x += w * v[s].x; acc.y += w * v[s].y; acc.z += w * v[s].z; acc.w += w * v[s].w; den += w;
    }
  }
  const float inv = den > 0.f ? 1.f / den : 0.f;
  const float2 xa = __bfloat1622float2(__floats2bfloat162_rn(acc.x * inv, acc.y * inv));
  const float2 xb = __bfloat1622float2(__floats2bfloat162_rn(acc.z * inv, acc.w * inv));
  float ss = xa.x * xa.x + xa.y * xa.y + xb.x * xb.x + xb.y * xb.y;
#pragma unroll
  for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rstd = 1.f / sqrtf(ss / 64.f + eps);
  const float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
  const float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
  const __nv_bfloat162 ya = __floats2bfloat162_rn(xa.x * rstd * (1.f / (1.f + __expf(-ga.x))), xa.y * rstd * (1.f / (1.f + __expf(-ga.y))));
  const __nv_bfloat162 yb = __floats2bfloat162_rn(xb.x * rstd * (1.f / (1.f + __expf(-gb.x))), xb.y * rstd * (1.f / (1.f + __expf(-gb.y))));
  if (ok) {
    uint2 o2; o2.x = *reinterpret_cast<const uint32_t*>(&ya); o2.y = *reinterpret_cast<const uint32_t*>(&yb);
    *(uint2*)(out + (size_t)row * 64 + l16 * 4) = o2;
  }
}

} // namespace pa

void pa_combine_ng(torch::Tensor opart, torch::Tensor lse, torch::Tensor gate, torch::Tensor out, int64_t nsplit, double eps) {
  int rows = out.size(0) * 16;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (nsplit <= 4 && gate.stride(0) % 4 == 0 && ((uintptr_t)gate.data_ptr() & 7) == 0) {  // pS CB
    pa::combine_ng2_kernel<<<(rows + 15) / 16, 256, 0, stream>>>(opart.data_ptr<float>(), lse.data_ptr<float>(),
        (const __nv_bfloat16*)gate.data_ptr(), (int)gate.stride(0), (__nv_bfloat16*)out.data_ptr(), rows, (int)nsplit, (float)eps);
    return;
  }
  pa::combine_ng_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(opart.data_ptr<float>(), lse.data_ptr<float>(),
      (const __nv_bfloat16*)gate.data_ptr(), (int)gate.stride(0), (__nv_bfloat16*)out.data_ptr(), rows, (int)nsplit, (float)eps);
}


// ------------------------------------------------------------------ host
void pa_gather(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor cache_seqlens,
               torch::Tensor kg, torch::Tensor vt, int64_t page, int64_t t_first, int64_t win, int64_t ntile) {
  int B = page_table.size(0), NP = page_table.size(1);
  int NT = kg.size(2);
  dim3 grid(win != 0 ? (int)ntile : NT - (int)t_first, B);
  auto stream = at::cuda::getCurrentCUDAStream();
  pa::gather_kernel<<<grid, 256, 0, stream>>>((const uint8_t*)k_cache.data_ptr(), (const uint8_t*)v_cache.data_ptr(),
      page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(), (uint8_t*)kg.data_ptr(), (uint8_t*)vt.data_ptr(), NP, (int)page, NT, (int)t_first, (int)win);
}

void pa_attn(torch::Tensor q, torch::Tensor kg, torch::Tensor vt, torch::Tensor cache_seqlens, torch::Tensor cu_q,
             torch::Tensor out, torch::Tensor opart, torch::Tensor lse, int64_t L, int64_t nsplit, double scale_log2, int64_t dbg_ptr, int64_t win) {
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(pa::attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, pa::SMEM_BYTES);
    attr_set = true;
  }
  pa::Params p;
  p.q = (const uint8_t*)q.data_ptr(); p.kg = (const uint8_t*)kg.data_ptr(); p.vt = (const uint8_t*)vt.data_ptr();
  p.cache_seqlens = cache_seqlens.data_ptr<int>(); p.cu_q = cu_q.data_ptr<int>();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.opart = nsplit > 1 ? opart.data_ptr<float>() : nullptr;
  p.lse = nsplit > 1 ? lse.data_ptr<float>() : nullptr;
  p.B = kg.size(0); p.L = (int)L; p.NT = kg.size(2); p.MT = ((int)L + pa::TOK_PER_TILE - 1) / pa::TOK_PER_TILE; p.nsplit = (int)nsplit;
  p.scale_log2 = (float)scale_log2;
  p.win = (int)win;
  p.dbg = dbg_ptr == -1 ? nullptr : (int*)dbg_ptr;
  int grid = p.B * 2 * p.MT * p.nsplit;
  auto stream = at::cuda::getCurrentCUDAStream();
  pa::attn_kernel<<<grid, pa::NTHREADS, pa::SMEM_BYTES, stream>>>(p);
  if (nsplit > 1 && dbg_ptr != -1) {
    int rows = q.size(0) * 16;
    pa::combine_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(opart.data_ptr<float>(), lse.data_ptr<float>(),
                                                          (__nv_bfloat16*)out.data_ptr(), rows, (int)nsplit);
  }
}
"""
_PA_CPP = r"""
void pa_gather(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor cache_seqlens,
               torch::Tensor kg, torch::Tensor vt, int64_t page, int64_t t_first, int64_t win, int64_t ntile);
void pa_attn(torch::Tensor q, torch::Tensor kg, torch::Tensor vt, torch::Tensor cache_seqlens, torch::Tensor cu_q,
             torch::Tensor out, torch::Tensor opart, torch::Tensor lse, int64_t L, int64_t nsplit, double scale_log2, int64_t dbg_ptr, int64_t win);
void pa_combine_ng(torch::Tensor opart, torch::Tensor lse, torch::Tensor gate, torch::Tensor out, int64_t nsplit, double eps);
"""
_PA_EXT = None
_DN_ROUTE_EXT = None
_DN_ROUTE_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
// dn_route: MuseSpark routing on the router GEMM's [T, 2E] fp32 output (hi | lo halves of the BF16 hi+lo router).
// One warp per token, lane l owns experts 8l..8l+7: logit = hi + lo (fp32 add, as torch.add), score = sigmoid(logit x
// mult), biased = score + bias; 8 rounds of warp argmax (ties -> lower expert id, as tl.argmax); weights =
// score / (sum of the 8 scores in pick order + eps) x scale (SGLang fused_muse_spark_routing topk8 semantics).
__global__ void __launch_bounds__(256) dn_route_kernel(const float* r2, int ld, int lo_off, const float* bias, float* w, int* ids,
                                                       int T, float mult, float eps, float scale) {
  const int t = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (t >= T) return;
  const float* row = r2 + (size_t)t * ld + lane * 8;
  const float4 a0 = __ldcg((const float4*)row), a1 = __ldcg((const float4*)(row + 4));
  const float4 b0 = __ldcg((const float4*)(row + lo_off)), b1 = __ldcg((const float4*)(row + lo_off + 4));
  const float4 c0 = *(const float4*)(bias + lane * 8), c1 = *(const float4*)(bias + lane * 8 + 4);
  const float hi[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const float lo[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  const float bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
  float sc[8], bs[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float x = (hi[k] + lo[k]) * mult;
    sc[k] = 1.f / (1.f + expf(-x));
    bs[k] = sc[k] + bb[k];
  }
  // order-preserving u32 keys of the biased scores; each lane caches its local best (strict >: lowest k on ties)
  unsigned key[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) { const unsigned u = __float_as_uint(bs[k]); key[k] = (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
  auto local_best = [&](unsigned& bk_key, int& bk) {
    bk_key = key[0]; bk = 0;
#pragma unroll
    for (int k = 1; k < 8; ++k) if (key[k] > bk_key) { bk_key = key[k]; bk = k; }
  };
  unsigned lk; int lb; local_best(lk, lb);
  float sum = 0.f, mys = 0.f; int myid = 0;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const unsigned m = __reduce_max_sync(0xffffffffu, lk);                 // exact warp max of the biased scores
    const int wl = __ffs(__ballot_sync(0xffffffffu, lk == m)) - 1;           // lowest lane = lowest expert id on ties
    float mine = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) if (k == lb) mine = sc[k];
    const float sel = __shfl_sync(0xffffffffu, mine, wl);
    const int id = wl * 8 + __shfl_sync(0xffffffffu, lb, wl);
    if (lane == wl) {
#pragma unroll
      for (int k = 0; k < 8; ++k) if (k == lb) key[k] = 0u;                 // below every real key (-NaN never occurs)
      local_best(lk, lb);
    }
    sum += sel;
    if (lane == r) { mys = sel; myid = id; }
  }
  const float inv = scale / (sum + eps);
  if (lane < 8) { w[(size_t)t * 8 + lane] = mys * inv; ids[(size_t)t * 8 + lane] = myid; }
}
// pC2 dn_route_s: same semantics as dn_route (one warp per token, lane l owns experts 8l..8l+7, ties -> lower expert id,
// weights = score / (sum of the 8 scores in pick order + eps) x scale), but each lane SORTS its 8 (key, expert) pairs once
// (19-comparator network on packed u64 = key << 32 | (7 - k)), so each of the 8 warp-argmax rounds only shifts the
// winner lane's sorted list (predicated, no divergent rescan). Scores are read back from shared memory by expert id.
__global__ void __launch_bounds__(256) dn_route_s_kernel(const float* r2, int ld, int lo_off, const float* bias, float* w, int* ids,
                                                         int T, float mult, float eps, float scale) {
  __shared__ float s_sc[8][256];
  const int wq = threadIdx.x / 32, t = blockIdx.x * 8 + wq, lane = threadIdx.x % 32;
  if (t >= T) return;
  const float* row = r2 + (size_t)t * ld + lane * 8;
  const float4 a0 = __ldcg((const float4*)row), a1 = __ldcg((const float4*)(row + 4));
  float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
  if (lo_off >= 0) { b0 = __ldcg((const float4*)(row + lo_off)); b1 = __ldcg((const float4*)(row + lo_off + 4)); }
  const float4 c0 = *(const float4*)(bias + lane * 8), c1 = *(const float4*)(bias + lane * 8 + 4);
  const float hi[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const float lo[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  const float bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
  unsigned long long p[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float x = (hi[k] + lo[k]) * mult;
    const float sc = 1.f / (1.f + expf(-x));
    s_sc[wq][lane * 8 + k] = sc;
    const unsigned u = __float_as_uint(sc + bb[k]);
    const unsigned key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    p[k] = ((unsigned long long)key << 32) | (unsigned)(7 - k);
  }
#define CS(i, j) { const unsigned long long x_ = p[i], y_ = p[j]; const bool s_ = y_ > x_; p[i] = s_ ? y_ : x_; p[j] = s_ ? x_ : y_; }
  CS(0, 1) CS(2, 3) CS(4, 5) CS(6, 7) CS(0, 2) CS(1, 3) CS(4, 6) CS(5, 7) CS(1, 2) CS(5, 6)
  CS(0, 4) CS(3, 7) CS(1, 5) CS(2, 6) CS(1, 4) CS(3, 6) CS(2, 4) CS(3, 5) CS(3, 4)
#undef CS
  __syncwarp();
  float sum = 0.f, mys = 0.f; int myid = 0;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const unsigned hk = (unsigned)(p[0] >> 32);
    const unsigned m = __reduce_max_sync(0xffffffffu, hk);
    const int wl = __ffs(__ballot_sync(0xffffffffu, hk == m)) - 1;
    const int kk = 7 - (int)(__shfl_sync(0xffffffffu, (unsigned)p[0], wl) & 7u);
    const int id = wl * 8 + kk;
    const float sel = s_sc[wq][id];
    const bool me = lane == wl;
#pragma unroll
    for (int i = 0; i < 7; ++i) p[i] = me ? p[i + 1] : p[i];
    p[7] = me ? 0ull : p[7];
    sum += sel;
    if (lane == r) { mys = sel; myid = id; }
  }
  const float inv = scale / (sum + eps);
  if (lane < 8) { w[(size_t)t * 8 + lane] = mys * inv; ids[(size_t)t * 8 + lane] = myid; }
}
void dn_route(torch::Tensor r2, int64_t lo_off, torch::Tensor bias, torch::Tensor w, torch::Tensor ids, double mult, double eps, double scale) {
  const int T = r2.size(0);
  (dn_route_kernel)<<<(T + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(r2.data_ptr<float>(), (int)r2.stride(0), (int)lo_off,
      bias.data_ptr<float>(), w.data_ptr<float>(), ids.data_ptr<int>(), T, (float)mult, (float)eps, (float)scale);
}
"""


def _dn_route_ext():
    global _DN_ROUTE_EXT
    if _DN_ROUTE_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _DN_ROUTE_EXT = load_inline("okc_dn_route_b5a_awc3", cpp_sources="void dn_route(torch::Tensor r2, int64_t lo_off, torch::Tensor bias, torch::Tensor w, torch::Tensor ids, double mult, double eps, double scale);",
                                    cuda_sources=_DN_ROUTE_CU, functions=["dn_route"],
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _DN_ROUTE_EXT


def _dn_routing(r2, state):
    # dn ROUTE: hi + lo add and routing in one kernel (replaces torch.add + FusedMuseSparkRouting)
    t = r2.shape[0]
    w = torch.empty((t, TOP_K), dtype=torch.float32, device=r2.device)
    ids = torch.empty((t, TOP_K), dtype=torch.int32, device=r2.device)
    _dn_route_ext().dn_route(r2, N_EXPERTS, state["dn_rbias"], w, ids, 0.1767766952966369, 1e-15, 1.0)
    return w, ids


# ---- pG RT (lane pG, 10-30): router GEMM as a strided-batched K-split cuBLASLt GEMM WITHOUT a split-K reduce (PG_RT_S partials
# [S, T, 2E] fp32, the routing kernel sums them on the side stream under the pooler). The champion's split-K pick pays a separate
# splitKreduce kernel + launch on the critical path (c0: 12.7 + 3.5 us); census pG rtb (gpuq 1030-210558-q2nn, T=753, cold L2):
# torch.mm 17.7 us, batched S4 tile 33 11.4 us. Pinned by heuristic signature (tile, custom option, stages, no split-K, no workspace).
PG_RT = True
PG_RT_S = 4
PG_RT_PIN = (33, 3, 35)
PG_RT_TSET = (753,)
_PG_RT = {}
_PG_RT_EXT = None
_PG_RT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <vector>
struct PgPlan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; int64_t M, N, K; };
static cublasLtHandle_t pg_lt = nullptr;
static std::vector<PgPlan> pg_plans;
// C_s [N, M] col-major (= row-major [M, N]) = W[:, s*Kb:(s+1)*Kb] h[:, s*Kb:(s+1)*Kb]^T, s < S: batch over K splits, no reduction
int64_t pg_rt_plan(int64_t M, int64_t N, int64_t K, int64_t S, int64_t tile, int64_t cus, int64_t stages) {
  if (!pg_lt) cublasLtCreate(&pg_lt);
  PgPlan p; p.M = M; p.N = N; p.K = K; int64_t Kb = K / S;
  cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t T = CUBLAS_OP_T, Nn = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T));
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &Nn, sizeof(Nn));
  cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, Kb, N, K);
  cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, Kb, M, K);
  cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, N, M, N);
  int32_t bc = (int32_t)S; int64_t sa = Kb, sb = Kb, sc = N * M;
  for (auto l : {p.a, p.b, p.c}) cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
  cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
  cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
  cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
  cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
  uint64_t w = 0; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &w, sizeof(w));
  std::vector<cublasLtMatmulHeuristicResult_t> res(64); int n = 0;
  cublasLtMatmulAlgoGetHeuristic(pg_lt, p.op, p.a, p.b, p.c, p.c, pref, 64, res.data(), &n);
  cublasLtMatmulPreferenceDestroy(pref);
  for (int i = 0; i < n; ++i) {
    int t = 0, c = 0, s = 0, sk = 0; size_t sz;
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &c, sizeof(c), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &s, sizeof(s), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);
    if (t == tile && c == cus && s == stages && sk <= 1 && res[i].workspaceSize == 0) {
      p.algo = res[i].algo; pg_plans.push_back(p); return (int64_t)pg_plans.size() - 1;
    }
  }
  return -1;
}
void pg_rt_run(int64_t pid, torch::Tensor h, torch::Tensor w, torch::Tensor out) {
  PgPlan& p = pg_plans[pid]; float one = 1.f, zero = 0.f;
  TORCH_CHECK(h.size(0) == p.M && h.size(1) == p.K && w.size(0) == p.N && w.size(1) == p.K && h.is_contiguous() && w.is_contiguous() && out.is_contiguous());
  float* C = out.data_ptr<float>();
  cublasStatus_t st = cublasLtMatmul(pg_lt, p.op, &one, w.data_ptr(), p.a, h.data_ptr(), p.b, &zero, C, p.c, C, p.c, &p.algo, nullptr, 0,
                                     at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "pg_rt_run cublasLtMatmul failed");
}
void dn_route_p(torch::Tensor r2p, int64_t lo_off, torch::Tensor bias, torch::Tensor w, torch::Tensor ids, double mult, double eps, double scale);
"""
_PG_RT_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
// dn_route (champion semantics: one warp per token, lane l owns experts 8l..8l+7, ties -> lower id, weights = score / (sum of
// the 8 picked scores + eps) x scale) on NP K-split partials [NP, T, ld] of the [hi | lo] router GEMM: logit = sum_p hi_p + sum_p lo_p.
template <int NP, bool LO = true>
__global__ void __launch_bounds__(256) dn_route_p_kernel(const float* r2, int ld, size_t pstride, int lo_off, const float* bias, float* w,
                                                         int* ids, int T, float mult, float eps, float scale) {
  const int t = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (t >= T) return;
  const float* row = r2 + (size_t)t * ld + lane * 8;
  float hi[8], lo[8];
  {
    const float4 a0 = __ldcg((const float4*)row), a1 = __ldcg((const float4*)(row + 4));
    const float4 z_ = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 b0 = LO ? __ldcg((const float4*)(row + lo_off)) : z_, b1 = LO ? __ldcg((const float4*)(row + lo_off + 4)) : z_;
    hi[0] = a0.x; hi[1] = a0.y; hi[2] = a0.z; hi[3] = a0.w; hi[4] = a1.x; hi[5] = a1.y; hi[6] = a1.z; hi[7] = a1.w;
    lo[0] = b0.x; lo[1] = b0.y; lo[2] = b0.z; lo[3] = b0.w; lo[4] = b1.x; lo[5] = b1.y; lo[6] = b1.z; lo[7] = b1.w;
  }
#pragma unroll
  for (int q = 1; q < NP; ++q) {
    const float* rq = row + q * pstride;
    const float4 a0 = __ldcg((const float4*)rq), a1 = __ldcg((const float4*)(rq + 4));
    const float4 zq_ = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 b0 = LO ? __ldcg((const float4*)(rq + lo_off)) : zq_, b1 = LO ? __ldcg((const float4*)(rq + lo_off + 4)) : zq_;
    hi[0] += a0.x; hi[1] += a0.y; hi[2] += a0.z; hi[3] += a0.w; hi[4] += a1.x; hi[5] += a1.y; hi[6] += a1.z; hi[7] += a1.w;
    lo[0] += b0.x; lo[1] += b0.y; lo[2] += b0.z; lo[3] += b0.w; lo[4] += b1.x; lo[5] += b1.y; lo[6] += b1.z; lo[7] += b1.w;
  }
  const float4 c0 = *(const float4*)(bias + lane * 8), c1 = *(const float4*)(bias + lane * 8 + 4);
  const float bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
  float sc[8], bs[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float x = (hi[k] + lo[k]) * mult;
    sc[k] = 1.f / (1.f + expf(-x));
    bs[k] = sc[k] + bb[k];
  }
  unsigned key[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) { const unsigned u = __float_as_uint(bs[k]); key[k] = (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
  auto local_best = [&](unsigned& bk_key, int& bk) {
    bk_key = key[0]; bk = 0;
#pragma unroll
    for (int k = 1; k < 8; ++k) if (key[k] > bk_key) { bk_key = key[k]; bk = k; }
  };
  unsigned lk; int lb; local_best(lk, lb);
  float sum = 0.f, mys = 0.f; int myid = 0;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const unsigned m = __reduce_max_sync(0xffffffffu, lk);
    const int wl = __ffs(__ballot_sync(0xffffffffu, lk == m)) - 1;
    float mine = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) if (k == lb) mine = sc[k];
    const float sel = __shfl_sync(0xffffffffu, mine, wl);
    const int id = wl * 8 + __shfl_sync(0xffffffffu, lb, wl);
    if (lane == wl) {
#pragma unroll
      for (int k = 0; k < 8; ++k) if (k == lb) key[k] = 0u;
      local_best(lk, lb);
    }
    sum += sel;
    if (lane == r) { mys = sel; myid = id; }
  }
  const float inv = scale / (sum + eps);
  if (lane < 8) { w[(size_t)t * 8 + lane] = mys * inv; ids[(size_t)t * 8 + lane] = myid; }
}
void dn_route_p(torch::Tensor r2p, int64_t lo_off, torch::Tensor bias, torch::Tensor w, torch::Tensor ids, double mult, double eps, double scale) {
  const int NPp = r2p.size(0), T = r2p.size(1), ld = r2p.size(2);
  TORCH_CHECK(r2p.is_contiguous() && NPp == 4);
  dn_route_p_kernel<4><<<(T + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(r2p.data_ptr<float>(), ld, (size_t)T * ld, (int)lo_off,
      bias.data_ptr<float>(), w.data_ptr<float>(), ids.data_ptr<int>(), T, (float)mult, (float)eps, (float)scale);
}
"""


def _pg_rt_ext():
    global _PG_RT_EXT
    if _PG_RT_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _PG_RT_EXT = load_inline("okc_pg_rt1_s4t33c3_hl", cpp_sources=_PG_RT_CPP, cuda_sources=_PG_RT_CU, functions=["pg_rt_plan", "pg_rt_run", "dn_route_p"],
                                 with_cuda=True, extra_ldflags=["-lcublasLt"], extra_cflags=["-O3"],
                                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _PG_RT_EXT


def _pg_rt_prepare():
    if not PG_RT:
        return
    ext = _pg_rt_ext()
    for t in PG_RT_TSET:
        pid = ext.pg_rt_plan(t, 2 * N_EXPERTS, HIDDEN, PG_RT_S, *PG_RT_PIN)
        if pid >= 0:
            _PG_RT[t] = pid


def _dn_routing_p(r2p, state):
    t = r2p.shape[1]
    w = torch.empty((t, TOP_K), dtype=torch.float32, device=r2p.device)
    ids = torch.empty((t, TOP_K), dtype=torch.int32, device=r2p.device)
    _pg_rt_ext().dn_route_p(r2p, N_EXPERTS, state["dn_rbias"], w, ids, 0.1767766952966369, 1e-15, 1.0)
    return w, ids


# ---- pG CO (lane pG, 10-30): o_proj as a CUTLASS SM90 pingpong GEMM (128x192x64 tile, 1x1 cluster, persistent). K = 1024 is short, so
# cuBLAS's cooperative kernels expose each tile's epilogue; pingpong overlaps one consumer WG's epilogue with the other's mainloop.
# Census pG/cuto.py (cold L2, graph): cuBLAS 19.7 / 70.2 / 368 us vs 19.1 / 64.6 / 341 us at T = 753 / 3012 / 16384.
# CUTLASS headers: the judge image's flashinfer copy (CUTLASS 4.5, BSD-3-Clause).
PG_CO = True
PG_CO_MIN_T = 1024   # tP: T=753 o_proj on the cuBLASLt tile20 pick (bucket 0)
PG_CO_MAX_T = 4096   # 16K: ties cuBLAS under the sustained power cap (pG/cusus.py), in-layer -0.1..-0.24 pct
_PG_CO_EXT = None
_PG_CO_FAIL = False
_PG_CO_CUT = "/opt/sglang/lib/python3.12/site-packages/flashinfer/data/cutlass"
_PG_CO_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/util/packed_stride.hpp"
using namespace cute;
namespace pgco {
using EA = cutlass::bfloat16_t; using EB = cutlass::bfloat16_t; using ED = cutlass::bfloat16_t;
using LA = cutlass::layout::RowMajor; using LB = cutlass::layout::ColumnMajor; using LD = cutlass::layout::RowMajor;
using Tile = Shape<_128, _192, _64>; using Clu = Shape<_1, _1, _1>;
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, Tile, Clu,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, LD, 8, ED, LD, 8, cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using Main = typename cutlass::gemm::collective::CollectiveBuilder<cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, 8, EB, LB, 8, float,
    Tile, Clu, cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
using K = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, cutlass::gemm::PersistentScheduler>;
using G = cutlass::gemm::device::GemmUniversalAdapter<K>;
static int sm_count = 0;
typename G::Arguments mk(const void* A, const void* B, void* D, int M, int N, int Kd) {
  if (!sm_count) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev); }
  auto sA = cutlass::make_cute_packed_stride(typename K::StrideA{}, make_shape(M, Kd, 1));
  auto sB = cutlass::make_cute_packed_stride(typename K::StrideB{}, make_shape(N, Kd, 1));
  auto sD = cutlass::make_cute_packed_stride(typename K::StrideD{}, make_shape(M, N, 1));
  cutlass::KernelHardwareInfo hw; cudaGetDevice(&hw.device_id); hw.sm_count = sm_count;
  typename G::Arguments a{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, Kd, 1}, {(const EA*)A, sA, (const EB*)B, sB},
                          {{1.f, 0.f}, nullptr, sD, (ED*)D, sD}, hw};
  return a;
}
}  // namespace pgco
// 0 = launched; < 0 = not supported here (the caller falls back)
int64_t pg_co_mm(torch::Tensor A, torch::Tensor W, torch::Tensor D) {
  const int M = A.size(0), N = W.size(0), Kd = A.size(1);
  auto a = pgco::mk(A.data_ptr(), W.data_ptr(), D.data_ptr(), M, N, Kd);
  pgco::G gemm;
  if (pgco::G::get_workspace_size(a) != 0) return -4;
  if (gemm.can_implement(a) != cutlass::Status::kSuccess) return -1;
  auto st = gemm.initialize(a, nullptr, at::cuda::getCurrentCUDAStream());
  if (st != cutlass::Status::kSuccess) return -2;
  st = gemm.run(at::cuda::getCurrentCUDAStream());
  return st == cutlass::Status::kSuccess ? 0 : -3;
}
// shape-only check (no launch), for prepare
int64_t pg_co_ok(int64_t M, int64_t N, int64_t Kd) {
  auto a = pgco::mk(nullptr, nullptr, nullptr, (int)M, (int)N, (int)Kd);
  return pgco::G::get_workspace_size(a) == 0 ? 1 : 0;
}
"""


def _pg_co_ext():
    global _PG_CO_EXT, _PG_CO_FAIL
    if _PG_CO_EXT is None and not _PG_CO_FAIL:
        try:
            from torch.utils.cpp_extension import load_inline
            _PG_CO_EXT = load_inline("okc_pg_co1_pp128x192", cpp_sources="int64_t pg_co_mm(torch::Tensor A, torch::Tensor W, torch::Tensor D);\nint64_t pg_co_ok(int64_t M, int64_t N, int64_t Kd);",
                                     cuda_sources=_PG_CO_CU, functions=["pg_co_mm", "pg_co_ok"],
                                     extra_include_paths=[_PG_CO_CUT + "/include", _PG_CO_CUT + "/tools/util/include"],
                                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr", "-DNDEBUG"], verbose=False)
        except Exception as e:  # noqa: BLE001
            _PG_CO_FAIL = True
            print("pG CO: CUTLASS o_proj build failed, using cuBLAS: %r" % (e,), flush=True)
    return _PG_CO_EXT


def _pg_co_gemm(x, w):
    """o_proj: CUTLASS pingpong for T >= PG_CO_MIN_T (bf16, contiguous, K % 8 == 0), else the champion's _gemm."""
    if (PG_CO and _PG_CO_EXT is not None and x.dim() == 2 and PG_CO_MIN_T <= x.shape[0] <= PG_CO_MAX_T and x.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous() and x.shape[1] == w.shape[1]
            and x.shape[1] % 8 == 0 and w.shape[0] % 8 == 0 and x.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0):
        out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
        if _PG_CO_EXT.pg_co_mm(x, w, out) == 0:
            return out
    return _gemm(x, w)


def _pa_ext():
    global _PA_EXT
    if _PA_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _PA_EXT = load_inline("okc_dn_pa4e_s1o8r1h40v0j1q0_v1_cb2_gco2", cpp_sources=_PA_CPP, cuda_sources=_PA_CU, functions=["pa_gather", "pa_attn", "pa_combine_ng"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"], verbose=False)
    return _PA_EXT


# ---- pA lane: full-layer prefill attention = cb1's pa4 + f16-accumulator QK wgmma (S in 32 f16x2 regs) + f16x2 softmax,
# and at T >= 4096 4 consumer WGs without a producer WG (128 regs each). Big: QK16=1,PL=1,NCONS=4,EXP16=1,RR_HAND=64; small: QK16=1,EXP16=2.
_PA16_CU = r"""#define CSTAGE 1
#define EXP16 2
#define FUSE 1
#define NSTAGE 4
#define POFF 8.0f
#define POLY_DEG 2
#define QK16 1
#define RR 0
#define RTAU 0.625f
#define SCHR 2
#define SUM_MODE 1
#define ONESROW 1

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
#include <ATen/cuda/CUDAContext.h>
#include <cstdio>

#ifndef RR_HAND
#define RR_HAND 64
#endif
#ifndef NCONS
#define NCONS 3         // consumer warpgroups (64 rows each)
#endif
#ifndef QRS
#define QRS 0
#endif
// ---- pA lane flags (default 0 = the cb1 kernel unchanged)
// RTAU (pE, optional define): rescale only when a tile max exceeds the running max by > RTAU (log2 units). SCHR=2 + POFF 8: P <= 2^(8+RTAU), e4m3 max 448 = 2^8.8 -> RTAU <= 0.625
#ifndef PL
#define PL 0            // 1: no producer WG (NCONS*128 threads, 128 regs at NCONS 4); the last consumer to release a slot refills it (pa8a)
#endif
#define RRB (1 + NCONS)  // RR named barriers RRB..RRB+NCONS-1 (the Q-tile barriers are 1..NCONS)

#define DEV __device__ __forceinline__
namespace pa {

constexpr int BM = 64 * NCONS, BN = 128, HD = 64;
constexpr int TOK_PER_TILE = BM / 8;         // packed GQA: 8 q heads per kv head -> 8 rows per token
constexpr int TILE_BYTES = BN * HD;          // 8 KB for K, 8 KB for Vt
constexpr int ONES_BYTES = SUM_MODE ? 1024 : 0;  // Vt rows 64..71: row 64 = 1.0, the row-sum column of the PV GEMM
constexpr int STAGE_BYTES = 2 * TILE_BYTES + ONES_BYTES;
constexpr int NO = SUM_MODE ? 36 : 32;       // O accumulator regs: m64n72 / m64n64
constexpr int Q_BYTES = BM * HD;
constexpr int NTHREADS = 128 * (NCONS + 1 - PL);
constexpr int SMEM_BYTES = 1024 + Q_BYTES + NSTAGE * STAGE_BYTES + 512;

// ------------------------------------------------------------------ PTX helpers
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t* b, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt)); }
DEV void mbar_expect_tx(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory"); }
DEV void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
DEV bool mbar_try(uint64_t* b, int parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return ok != 0;
}
DEV bool mbar_test(uint64_t* b, int parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return ok != 0;
}
DEV void mbar_wait(uint64_t* b, int parity) {
  while (!mbar_try(b, parity)) {}
}
DEV void bulk_g2s(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory"); }
DEV uint32_t atom_add_shared(void* a, uint32_t v) { uint32_t r; asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(r) : "r"(smem_u32(a)), "r"(v) : "memory"); return r; }
DEV void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
#define TR(k) do {} while (0)
#define MARK(v) do {} while (0)
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void fence_regs(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> DEV void fence_regs_u(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int R> DEV void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(R)); }
template <int R> DEV void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(R)); }

// smem matrix descriptor: K-major, swizzle 64B (type 2) or 128B (type 1)
DEV uint64_t make_desc(uint32_t saddr, int sbo_bytes, int swz_type) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                       // LBO (unused for swizzled K-major)
  d |= (uint64_t)((sbo_bytes >> 4) & 0x3FFF) << 32;
  d |= (uint64_t)swz_type << 62;
  return d;
}

// S[64x128] (+)= A[64x32] * B[128x32]^T, e4m3, f32 accum, both from smem
DEV void wgmma_ss_64x128(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
    " %64, %65, p, 1, 1;\n}"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "r"(scale_d));
}
// O[64xN] += P[64x32](regs) * Vt[Nx32]^T   (N = 64, or 72 with the row-sum column)
DEV void wgmma_rs_64x64(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, p, 1, 1;\n}"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEV void wgmma_rs_64x72(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
    " {%36,%37,%38,%39}, %40, p, 1, 1;\n}"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// pA lane (QK16): S[64x128] (+)= Q K^T with an f16 accumulator (32 x f16x2 regs instead of 64 fp32).
// Accumulator layout: d[2j] = row r0 cols 8j+2q4..+1 (lo = first), d[2j+1] = row r0+8, same cols.
DEV void wgmma_ss_64x128_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " %32, %33, p, 1, 1;\n}"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
}
DEV void wgmma_rs_64x128_h(uint32_t* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, p, 1, 1;\n}"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db) {
  wgmma_rs_64x72(d, a, db);
}

DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// FA4-style polynomial exp2 on the FMA pipe, x <= 0 expected. POLY_DEG 2 (default) or 3.
DEV float ex2_poly(float x) {
  const float R = 12582912.f;  // 1.5 * 2^23
  x = fmaxf(x, -127.f);
  float xr; asm("add.rm.ftz.f32 %0, %1, %2;" : "=f"(xr) : "f"(x), "f"(R));
  float xi = xr - R;
  float f = x - xi;
  float p = fmaf(f, 0.330107033252716064453125f, 0.6657850742340087890625f);
  p = fmaf(f, p, 1.0f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(xr) << 23));
}
// two exps via f16x2 MUFU, result packed as 2 e4m3 (low byte = x0); optionally also the fp32 pair sum
DEV uint16_t ex2_f16_pack2_sum(float x0, float x1, float& sum) {
  uint32_t h; uint16_t e;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(x1), "f"(x0));
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(h) : "r"(h));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e) : "r"(h));
  float f0, f1;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"((uint16_t)(h & 0xffff)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"((uint16_t)(h >> 16)));
  sum += f0 + f1;
  return e;
}
// two exps via f16x2 MUFU, result packed as 2 e4m3 (low byte = x0)
DEV uint16_t ex2_f16_pack2(float x0, float x1) {
  uint32_t h; uint16_t e;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(x1), "f"(x0));
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(h) : "r"(h));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e) : "r"(h));
  return e;
}
// ---- f16x2 helpers (lo = first element)
DEV uint32_t f16x2_of(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEV uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV uint32_t hex2(uint32_t a) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
#ifndef POLYW
#define POLYW 0u        // pD: EXP16 2 only: bit w set -> P word w (4 exps) via the f16x2 FMA-pipe polynomial (pA qk16.cu hex2_poly)
#endif
// pA: exp2 of two f16 lanes on the FMA/ALU pipes (FA4's polynomial-exp idea, in f16x2). x clamped to >= -14; round to
// nearest integer via the 1536 magic; 2^f on [-0.5, 0.5] by a deg-2 fit (max rel err 1.7e-3, below the e4m3 P rounding).
DEV uint32_t hex2_poly(uint32_t x) {
  const uint32_t lo = 0xCB00CB00u;            // -14.0 x2
  const uint32_t M = 0x660F660Fu;             // 1551.0 x2 = 1536 + 15 (exponent bias)
  x = hmax2(x, lo);
  uint32_t xr; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(xr) : "r"(x), "r"(M));
  uint32_t xi; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(xi) : "r"(xr), "r"(M));
  uint32_t f; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(f) : "r"(x), "r"(xi));
  const uint32_t c2 = 0x33A133A1u, c1 = 0x39A139A1u, c0 = 0x3C003C00u;   // 0.2384, 0.7034, 1.0004 (f16)
  // pD: deg-1 (X2 class, max rel err ~4%; Mike 10-30 approved +-3.6%-class exps): 2^f ~ 1.0293 + 0.6851 f (relative minimax, max rel 3.0%)
  (void)c2; (void)c1; (void)c0;
  uint32_t pp = hfma2(f, 0x397B397Bu, 0x3C1E3C1Eu);
  const uint32_t sc = (xr << 10) & 0x7C007C00u;   // low 5 bits of (i + 527) = i + 15 -> exponent field: 2^i
  uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(pp), "r"(sc));
  return r;
}
DEV uint16_t e4m3x2_of_f16x2(uint32_t a) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(a)); return r; }
DEV float f32_of_f16lo(uint32_t a) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"((uint16_t)(a & 0xffffu))); return r; }
DEV float f32_of_f16hi(uint32_t a) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"((uint16_t)(a >> 16))); return r; }
DEV uint32_t f16x2_splat(float v) { uint16_t h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v)); return (uint32_t)h | ((uint32_t)h << 16); }
DEV uint32_t pack4_e4m3(float a0, float a1, float a2, float a3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(a1), "f"(a0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(a3), "f"(a2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

struct Params {
  const uint8_t* q;        // [T, 16, 64] e4m3
  const uint8_t* kg;       // [B, 2, NT, 128, 64]
  const uint8_t* vt;       // [B, 2, NT, 64, 128]
  const int* cache_seqlens;// [B]
  const int* cu_q;         // [B+1]
  __nv_bfloat16* out;      // [T, 16, 64]
  float* opart;            // [nsplit, T*16, 64]  (nsplit > 1)
  float* lse;              // [nsplit, T*16]
  int B, L, NT, MT, nsplit; // MT = m tiles per batch
  int win;                 // 0 = full; else key j is valid for token at position p iff j >= p - win (win = window - 1)
  float scale_log2;
  int* dbg;
  const __nv_bfloat16* gate; int gstride; float eps; unsigned int* cnt;   // gate != nullptr: fused norm-gate, out = [T, 1024] bf16
};

// ------------------------------------------------------------------ attention kernel
__global__ void __launch_bounds__(NTHREADS, 1) attn_kernel(const Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sQ = smem;
  uint8_t* sKV = smem + Q_BYTES;                            // stage s: K at s*STAGE_BYTES, Vt at +TILE_BYTES
  uint64_t* full = (uint64_t*)(smem + Q_BYTES + NSTAGE * STAGE_BYTES);
  uint64_t* empty = full + NSTAGE;

  const int tid = threadIdx.x;
  const int wg = tid / 128;         // 0 producer, 1..NCONS consumers
  int item = blockIdx.x;
  const int sp = item % p.nsplit; item /= p.nsplit;
  int mt = item % p.MT; item /= p.MT;
  const int h = item % 2; const int b = item / 2;
  mt = p.MT - 1 - mt;   // long rows first (causal: later tokens see more keys)
  const int seqlen = p.cache_seqlens[b];
  const int L = p.L;
  const int t0 = mt * TOK_PER_TILE;
  const int qbase = p.cu_q[b];
  int kv_end = seqlen - L + t0 + TOK_PER_TILE; if (kv_end > seqlen) kv_end = seqlen;
  const int ntiles = (kv_end + BN - 1) / BN;
  int tile_lo = 0;
  if (p.win > 0) { int klo = seqlen - L + t0 - p.win; if (klo > 0) tile_lo = klo / BN; }
  const int nt_span = ntiles - tile_lo;
  const int n_begin = tile_lo + (int)(((long long)nt_span * sp) / p.nsplit);
  const int n_end = tile_lo + (int)(((long long)nt_span * (sp + 1)) / p.nsplit);

#if PL
  // pA (pa8a layout): no producer WG. Thread 0 fills the ring; the last of the NCONS WGs to release a slot refills it.
  uint32_t* relcnt = (uint32_t*)(empty + NSTAGE);
  const uint8_t* kgb_ = p.kg + ((size_t)(b * 2 + h) * p.NT) * TILE_BYTES;
  const uint8_t* vtb_ = p.vt + ((size_t)(b * 2 + h) * p.NT) * TILE_BYTES;
  auto load_tile = [&](int slot, int nn) {
    mbar_expect_tx(&full[slot], 2 * TILE_BYTES);
    bulk_g2s(sKV + slot * STAGE_BYTES, kgb_ + (size_t)nn * TILE_BYTES, TILE_BYTES, &full[slot]);
    bulk_g2s(sKV + slot * STAGE_BYTES + TILE_BYTES, vtb_ + (size_t)nn * TILE_BYTES, TILE_BYTES, &full[slot]);
  };
  // slot `slot` held tile nn and every wgmma of this WG on it has completed
  auto release = [&](int slot, int nn) {
    const uint32_t old = atom_add_shared(relcnt + slot, 1u);
    if ((old % NCONS) == NCONS - 1 && nn + NSTAGE < n_end) load_tile(slot, nn + NSTAGE);
  };
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(&full[s], 1); relcnt[s] = 0u; }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");   // aV PDL: predecessor (qkn) outputs below this line
    for (int s = 0; s < NSTAGE && n_begin + s < n_end; ++s) load_tile(s, n_begin + s);
  }
  __syncthreads();
#define RELEASE(slot, nn) release(slot, nn)
#else
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCONS); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
#define RELEASE(slot, nn) mbar_arrive(&empty[slot])

  if (wg == 0) {
    setmaxnreg_dec<(NCONS == 3 ? 24 : 40)>();
    if (tid == 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");   // aV PDL: predecessor (qkn) outputs below this line
      const uint8_t* kgb = p.kg + ((size_t)(b * 2 + h) * p.NT) * TILE_BYTES;
      const uint8_t* vtb = p.vt + ((size_t)(b * 2 + h) * p.NT) * TILE_BYTES;
      int s = 0, phase = 0;
      for (int n = n_begin; n < n_end; ++n) {
        mbar_wait(&empty[s], phase ^ 1);
        mbar_expect_tx(&full[s], 2 * TILE_BYTES);
        bulk_g2s(sKV + s * STAGE_BYTES, kgb + (size_t)n * TILE_BYTES, TILE_BYTES, &full[s]);
        bulk_g2s(sKV + s * STAGE_BYTES + TILE_BYTES, vtb + (size_t)n * TILE_BYTES, TILE_BYTES, &full[s]);
        if (++s == NSTAGE) { s = 0; phase ^= 1; }
      }
    }
    return;
  }
  setmaxnreg_inc<(NCONS == 3 ? 160 : 232)>();
#endif
  const int cw = wg - 1 + PL;       // consumer index -> rows cw*64 ..
  const int ct = tid - 128 * (cw + 1 - PL);  // 0..127 within WG
  const int warp = ct / 32, lane = ct % 32;
  const int r0 = cw * 64 + warp * 16 + lane / 4;  // row of d[.. +0,+1]; r0 + 8 for d[.. +2,+3]
  const int q4 = lane % 4;

  asm volatile("griddepcontrol.wait;" ::: "memory");   // aV PDL: predecessor (qkn) outputs below this line
  // ---- Q tile -> smem (SW64), rows cw*64 .. +63: 64 rows x 4 chunks = 256 chunks, 2 per thread
  {
    for (int i = 0; i < 2; ++i) {
      int chunk = ct + i * 128;
      int r = cw * 64 + chunk / 4, c = chunk % 4;
      int tok = t0 + r / 8, hh = r % 8;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (tok < L) v = __ldcg((const uint4*)(p.q + ((size_t)(qbase + tok) * 16 + h * 8 + hh) * 64 + c * 16));
      *(uint4*)(sQ + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;
    }
    for (int i = ct; i < NSTAGE * 64; i += 128) {
      int st = i / 64, c = i % 64;
      uint32_t v = 0x38383838u;
      *(uint4*)(sKV + st * STAGE_BYTES + 2 * TILE_BYTES + c * 16) = make_uint4(v, v, v, v);
    }
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
  }
  float o[NO];
#pragma unroll
  for (int i = 0; i < NO; ++i) o[i] = 0.f;
#if QRS
  // RS A fragments of this WG's Q rows: a(kk*4+i) = Q[row g + 8 (i&1)][32 kk + 16 (i>>1) + 4 q4 .. +3] (sQ is SW64-swizzled)
  uint32_t qfr[8];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = cw * 64 + warp * 16 + lane / 4 + 8 * (i & 1), col = 32 * kk + 16 * (i >> 1) + 4 * q4;
      qfr[kk * 4 + i] = *(const uint32_t*)(sQ + row * 64 + (((col >> 4) ^ ((row >> 1) & 3)) << 4) + (col & 15));
    }
#endif
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const int tok0 = t0 + (r0 / 8), tok1 = tok0 + 1;   // rows r0 and r0+8 are consecutive tokens
  const int lim0 = seqlen - L + tok0, lim1 = seqlen - L + tok1;  // inclusive key limits
  const int lim_wg = seqlen - L + t0 + cw * 8;        // smallest limit in this WG
  const int lo0 = (p.win > 0) ? lim0 - p.win : -1, lo1 = (p.win > 0) ? lim1 - p.win : -1;   // inclusive lower key limits
  const int lo_wg = (p.win > 0) ? lim_wg + 7 - p.win : -1;                                // largest lower limit in this WG
  const uint64_t descQ = make_desc(smem_u32(sQ + cw * 64 * 64), 512, 2);
  const float sl2 = p.scale_log2;

  // softmax of one S tile -> P fragments (fp8); updates m (and l for SUM_MODE 0); returns alpha per row
  bool rescaled = true;
  auto softmax_tile = [&](float* sacc, uint32_t* pf, int n, float& al0, float& al1) {
    const int kbase = n * BN;
    const bool masked = (kbase + BN - 1 > lim_wg) || (kbase < lo_wg);
    if (kbase < lo_wg) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = kbase + j * 8 + q4 * 2;
        if (col < lo0) sacc[j * 4 + 0] = -INFINITY;
        if (col + 1 < lo0) sacc[j * 4 + 1] = -INFINITY;
        if (col < lo1) sacc[j * 4 + 2] = -INFINITY;
        if (col + 1 < lo1) sacc[j * 4 + 3] = -INFINITY;
      }
    }
    if (kbase + BN - 1 > lim_wg) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = kbase + j * 8 + q4 * 2;
        if (col > lim0) sacc[j * 4 + 0] = -INFINITY;
        if (col + 1 > lim0) sacc[j * 4 + 1] = -INFINITY;
        if (col > lim1) sacc[j * 4 + 2] = -INFINITY;
        if (col + 1 > lim1) sacc[j * 4 + 3] = -INFINITY;
      }
    }
    // row max as a balanced tree (ILP 16 instead of a 16-deep chain); scalar temporaries only
    float a0_0 = fmaxf(sacc[0], sacc[1]);
    float a0_1 = fmaxf(sacc[4], sacc[5]);
    float a0_2 = fmaxf(sacc[8], sacc[9]);
    float a0_3 = fmaxf(sacc[12], sacc[13]);
    float a0_4 = fmaxf(sacc[16], sacc[17]);
    float a0_5 = fmaxf(sacc[20], sacc[21]);
    float a0_6 = fmaxf(sacc[24], sacc[25]);
    float a0_7 = fmaxf(sacc[28], sacc[29]);
    float a0_8 = fmaxf(sacc[32], sacc[33]);
    float a0_9 = fmaxf(sacc[36], sacc[37]);
    float a0_10 = fmaxf(sacc[40], sacc[41]);
    float a0_11 = fmaxf(sacc[44], sacc[45]);
    float a0_12 = fmaxf(sacc[48], sacc[49]);
    float a0_13 = fmaxf(sacc[52], sacc[53]);
    float a0_14 = fmaxf(sacc[56], sacc[57]);
    float a0_15 = fmaxf(sacc[60], sacc[61]);
    float b0_0 = fmaxf(a0_0, a0_1);
    float b0_1 = fmaxf(a0_2, a0_3);
    float b0_2 = fmaxf(a0_4, a0_5);
    float b0_3 = fmaxf(a0_6, a0_7);
    float b0_4 = fmaxf(a0_8, a0_9);
    float b0_5 = fmaxf(a0_10, a0_11);
    float b0_6 = fmaxf(a0_12, a0_13);
    float b0_7 = fmaxf(a0_14, a0_15);
    float b0_8 = fmaxf(b0_0, b0_1);
    float b0_9 = fmaxf(b0_2, b0_3);
    float b0_10 = fmaxf(b0_4, b0_5);
    float b0_11 = fmaxf(b0_6, b0_7);
    float b0_12 = fmaxf(b0_8, b0_9);
    float b0_13 = fmaxf(b0_10, b0_11);
    float b0_14 = fmaxf(b0_12, b0_13);
    float mx0 = b0_14;
    float a1_0 = fmaxf(sacc[2], sacc[3]);
    float a1_1 = fmaxf(sacc[6], sacc[7]);
    float a1_2 = fmaxf(sacc[10], sacc[11]);
    float a1_3 = fmaxf(sacc[14], sacc[15]);
    float a1_4 = fmaxf(sacc[18], sacc[19]);
    float a1_5 = fmaxf(sacc[22], sacc[23]);
    float a1_6 = fmaxf(sacc[26], sacc[27]);
    float a1_7 = fmaxf(sacc[30], sacc[31]);
    float a1_8 = fmaxf(sacc[34], sacc[35]);
    float a1_9 = fmaxf(sacc[38], sacc[39]);
    float a1_10 = fmaxf(sacc[42], sacc[43]);
    float a1_11 = fmaxf(sacc[46], sacc[47]);
    float a1_12 = fmaxf(sacc[50], sacc[51]);
    float a1_13 = fmaxf(sacc[54], sacc[55]);
    float a1_14 = fmaxf(sacc[58], sacc[59]);
    float a1_15 = fmaxf(sacc[62], sacc[63]);
    float b1_0 = fmaxf(a1_0, a1_1);
    float b1_1 = fmaxf(a1_2, a1_3);
    float b1_2 = fmaxf(a1_4, a1_5);
    float b1_3 = fmaxf(a1_6, a1_7);
    float b1_4 = fmaxf(a1_8, a1_9);
    float b1_5 = fmaxf(a1_10, a1_11);
    float b1_6 = fmaxf(a1_12, a1_13);
    float b1_7 = fmaxf(a1_14, a1_15);
    float b1_8 = fmaxf(b1_0, b1_1);
    float b1_9 = fmaxf(b1_2, b1_3);
    float b1_10 = fmaxf(b1_4, b1_5);
    float b1_11 = fmaxf(b1_6, b1_7);
    float b1_12 = fmaxf(b1_8, b1_9);
    float b1_13 = fmaxf(b1_10, b1_11);
    float b1_14 = fmaxf(b1_12, b1_13);
    float mx1 = b1_14;
    if (!ONESROW && __any_sync(0xffffffffu, (mx0 * sl2 > m0) || (mx1 * sl2 > m1)))
    {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    }
    {
      static_assert(SUM_MODE == 1, "ONESROW needs the ones-row denominator");
      float t0 = mx0 * sl2, t1 = mx1 * sl2;                     // this lane's tile maxima, scaled domain
      al0 = 1.f; al1 = 1.f; rescaled = false;
      if (__any_sync(0xffffffffu, (t0 > m0) || (t1 > m1))) {
        t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));
        const float n0 = fmaxf(m0, t0), n1 = fmaxf(m1, t1);
        al0 = ex2(m0 - n0); al1 = ex2(m1 - n1);
        m0 = n0; m1 = n1; rescaled = true;
      }
      const float c0 = POFF - m0, c1 = POFF - m1;
#pragma unroll
      for (int i = 0; i < 64; ++i) {
        sacc[i] = ex2(fmaf(sacc[i], sl2, (i & 2) ? c1 : c0));
      }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int j0 = 4 * ks + 2 * half;
          pf[ks * 4 + 2 * half + 0] = pack4_e4m3(sacc[j0 * 4 + 0], sacc[j0 * 4 + 1], sacc[j0 * 4 + 4], sacc[j0 * 4 + 5]);
          pf[ks * 4 + 2 * half + 1] = pack4_e4m3(sacc[j0 * 4 + 2], sacc[j0 * 4 + 3], sacc[j0 * 4 + 6], sacc[j0 * 4 + 7]);
        }
      }
    }
  };
  // pA QK16 softmax (ONESROW design): S as f16x2 pairs, HMNMX2 max tree, P e4m3 straight from the f16 domain
  auto softmax_tile_h = [&](uint32_t* sh, uint32_t* pf, int n, float& al0, float& al1) {
    static_assert(ONESROW && SUM_MODE == 1, "QK16 is written for the ONESROW / ones-row design");
    const int kbase = n * BN;
    // mask: a half set to -inf (0xFC00)
    auto mlo = [](uint32_t v) { return (v & 0xFFFF0000u) | 0x0000FC00u; };
    auto mhi = [](uint32_t v) { return (v & 0x0000FFFFu) | 0xFC000000u; };
    if (kbase < lo_wg) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int col = kbase + j * 8 + q4 * 2;
        if (col < lo0) sh[2 * j] = mlo(sh[2 * j]);
        if (col + 1 < lo0) sh[2 * j] = mhi(sh[2 * j]);
        if (col < lo1) sh[2 * j + 1] = mlo(sh[2 * j + 1]);
        if (col + 1 < lo1) sh[2 * j + 1] = mhi(sh[2 * j + 1]);
      }
    }
    if (kbase + BN - 1 > lim_wg) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int col = kbase + j * 8 + q4 * 2;
        if (col > lim0) sh[2 * j] = mlo(sh[2 * j]);
        if (col + 1 > lim0) sh[2 * j] = mhi(sh[2 * j]);
        if (col > lim1) sh[2 * j + 1] = mlo(sh[2 * j + 1]);
        if (col + 1 > lim1) sh[2 * j + 1] = mhi(sh[2 * j + 1]);
      }
    }
    // balanced HMNMX2 trees (row r0 over even regs, row r0+8 over odd regs)
    uint32_t a0[8], a1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { a0[j] = hmax2(sh[4 * j], sh[4 * j + 2]); a1[j] = hmax2(sh[4 * j + 1], sh[4 * j + 3]); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { a0[j] = hmax2(a0[2 * j], a0[2 * j + 1]); a1[j] = hmax2(a1[2 * j], a1[2 * j + 1]); }
    a0[0] = hmax2(a0[0], a0[1]); a0[2] = hmax2(a0[2], a0[3]); a1[0] = hmax2(a1[0], a1[1]); a1[2] = hmax2(a1[2], a1[3]);
    a0[0] = hmax2(a0[0], a0[2]); a1[0] = hmax2(a1[0], a1[2]);
    const uint32_t hm = hmax2(__byte_perm(a0[0], a1[0], 0x5410), __byte_perm(a0[0], a1[0], 0x7632));   // lo: row r0, hi: row r0+8
    float t0 = f32_of_f16lo(hm) * sl2, t1 = f32_of_f16hi(hm) * sl2;   // this lane's tile maxima, scaled domain
    al0 = 1.f; al1 = 1.f; rescaled = false;
    if (__any_sync(0xffffffffu, (t0 > m0 + RTAU) || (t1 > m1 + RTAU))) {
      t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
      t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));
      const float n0 = fmaxf(m0, ceilf(t0 * 8.f) * 0.125f), n1 = fmaxf(m1, ceilf(t1 * 8.f) * 0.125f);
      al0 = ex2(m0 - n0); al1 = ex2(m1 - n1);
      m0 = n0; m1 = n1; rescaled = true;
    }
    TR(7);
    // pD2 SCHR: v = s * (8 sl2) + (8 (POFF - m) + 1080) rounds to an integer in [1024, 1150]; its f16 low byte u = round(8 x + 56) is the
    // e4m3 bit pattern of 2^x with a linear mantissa (Schraudolph; shape error 1 .. 1.0618, a constant that cancels in O / l up to
    // +-2.96%), then e4m3 grid. max(v, 1024) zeroes u < 0 (x < -7, masked -inf). PRMT picks the 4 low bytes.
    {
      const uint32_t A = f16x2_splat(8.f * sl2);
      // SCHR 2 (centered): v1 = relu(8 x + 56 - 0.375) in f16 (-0.375 u = 2^-0.047: centers the linear-mantissa
      // shape to [0.968, 1.0275] raw, [0.965, 1.030] with the f16 fma rounding; exact f16 offset since m is a multiple of 1/8), then + 1024 rounds to the e4m3 grid; relu replaces the clamp.
      const uint32_t B0 = f16x2_splat(fminf(8.f * (POFF - m0) + 55.625f, 30000.f)), B1 = f16x2_splat(fminf(8.f * (POFF - m1) + 55.625f, 30000.f));
      const uint32_t LO = 0x64006400u;   // 1024.0 x2
      auto hfr = [](uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; };
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int j0 = 4 * ks + 2 * half;
          const uint32_t va = hadd2(hfr(sh[2 * j0], A, B0), LO), vb = hadd2(hfr(sh[2 * j0 + 2], A, B0), LO);
          const uint32_t vc = hadd2(hfr(sh[2 * j0 + 1], A, B1), LO), vd = hadd2(hfr(sh[2 * j0 + 3], A, B1), LO);
          const int w0 = ks * 4 + 2 * half, w1 = w0 + 1;
          pf[w0] = __byte_perm(va, vb, 0x6420);
          pf[w1] = __byte_perm(vc, vd, 0x6420);
        }
      }
    }
  };
#define SOFTMAX softmax_tile_h
  auto rescale_o = [&](float al0, float al1) {
    if (!rescaled) return;
#pragma unroll
    for (int j = 0; j < NO / 4; ++j) { o[j * 4 + 0] *= al0; o[j * 4 + 1] *= al0; o[j * 4 + 2] *= al1; o[j * 4 + 3] *= al1; }
  };
  auto issue_pv = [&](const uint32_t* pf, const uint8_t* sV) {
    const uint64_t descV = make_desc(smem_u32(sV), 1024, 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_rs(o, &pf[ks * 4], descV + 2 * ks);
  };
  auto issue_qk = [&](uint32_t* sacc, const uint8_t* sK) {
    const uint64_t descK = make_desc(smem_u32(sK), 512, 2);
#if QRS
    wgmma_rs_64x128_h(sacc, &qfr[0], descK, 0);
    wgmma_rs_64x128_h(sacc, &qfr[4], descK + 2, 1);
#else
    wgmma_ss_64x128_h(sacc, descQ, descK, 0);
    wgmma_ss_64x128_h(sacc, descQ + 2, descK + 2, 1);
#endif
  };
#define PP_SYNC() do {} while (0)
#define PP_ARRIVE() do {} while (0)
  int s = 0, phase = 0;
  uint32_t sacc[32];
#define FENCE_S() fence_regs_u<32>(sacc)
  uint32_t pA[16], pB[16];
  int n = n_begin;
  const long long tbase = clock64();
  if (n < n_end) {
    mbar_wait(&full[s], phase);
    PP_SYNC();
    wg_fence();
    issue_qk(sacc, sKV + s * STAGE_BYTES);
    wg_commit();
    PP_ARRIVE();
    wg_wait<0>();
    FENCE_S();
    float al0, al1;
    SOFTMAX(sacc, pA, n, al0, al1);
    ++n;
  }
  // steady state: QK(n) and PV(n-1) in flight while softmax(n) runs; P double-buffered in registers (compile-time select)
  auto step = [&](auto BUF) {
    constexpr int buf = decltype(BUF)::value;
    uint32_t* pPrev = buf ? pB : pA; uint32_t* pNext = buf ? pA : pB;
    int s2 = (s + 1 == NSTAGE) ? 0 : s + 1; int ph2 = (s + 1 == NSTAGE) ? (phase ^ 1) : phase;
    TR(0);
    mbar_wait(&full[s2], ph2);
    TR(1);
    PP_SYNC();
    fence_regs<NO>(o); fence_regs_u<16>(pPrev);
    wg_fence();
    issue_qk(sacc, sKV + s2 * STAGE_BYTES);
    wg_commit();
    issue_pv(pPrev, sKV + s * STAGE_BYTES + TILE_BYTES);
    wg_commit();
    TR(2);
    PP_ARRIVE();
    wg_wait<1>();
    TR(3);
    FENCE_S();
    float al0, al1;
    SOFTMAX(sacc, pNext, n, al0, al1);
    TR(4);
    wg_wait<0>();
    TR(5);
    fence_regs<NO>(o);
    if (ct == 0) RELEASE(s, n - 1);
    rescale_o(al0, al1);
    TR(6);
    s = s2; phase = ph2; ++n;
  };
  using B0 = std::integral_constant<int, 0>; using B1 = std::integral_constant<int, 1>;
  // pA: unrolled by NSTAGE (= 4, a multiple of the 2 P buffers) so the ring slot of every step is a compile-time constant:
  // smem addresses, descriptors and mbarrier addresses fold to immediates.
  static_assert(NSTAGE == 4, "CSTAGE needs NSTAGE 4");
#ifndef ZRF
  while (n_end - n >= 4) { s = 0; step(B0{}); step(B1{}); step(B0{}); step(B1{}); }
  {
    const int r = n_end - n;
    s = 0;
    auto tail = [&](uint32_t* pl, auto SL) {
      constexpr int sl = decltype(SL)::value;
      fence_regs<NO>(o); fence_regs_u<16>(pl);
      wg_fence(); issue_pv(pl, sKV + sl * STAGE_BYTES + TILE_BYTES); wg_commit(); wg_wait<0>();
      fence_regs<NO>(o);
      if (ct == 0) RELEASE(sl, n_end - 1);
    };
    using S0 = std::integral_constant<int, 0>; using S1 = std::integral_constant<int, 1>;
    using S2 = std::integral_constant<int, 2>; using S3 = std::integral_constant<int, 3>;
    if (r == 3) { step(B0{}); step(B1{}); step(B0{}); tail(pB, S3{}); }
    else if (r == 2) { step(B0{}); step(B1{}); tail(pA, S2{}); }
    else if (r == 1) { step(B0{}); tail(pB, S1{}); }
    else if (n_begin < n_end) { tail(pA, S0{}); }
  }
#else
  // zPC RF: the last partial block runs the main block's own (warm) steps with an exit after each step, instead of separate
  // unrolled remainder copies (cold code: an 8-tile split ran its 3 remainder tiles ~1.5 us slower each). Tail k = the slot
  // and P buffer of the step it follows (first tile: slot 0, pA).
  {
    auto tail = [&](uint32_t* pl, auto SL) {
      constexpr int sl = decltype(SL)::value;
      fence_regs<NO>(o); fence_regs_u<16>(pl);
      wg_fence(); issue_pv(pl, sKV + sl * STAGE_BYTES + TILE_BYTES); wg_commit(); wg_wait<0>();
      fence_regs<NO>(o);
      if (ct == 0) RELEASE(sl, n_end - 1);
    };
    using S0 = std::integral_constant<int, 0>; using S1 = std::integral_constant<int, 1>;
    using S2 = std::integral_constant<int, 2>; using S3 = std::integral_constant<int, 3>;
    if (n_begin < n_end) {
      for (;;) {
        if (n >= n_end) { tail(pA, S0{}); break; }
        s = 0; step(B0{});
        if (n >= n_end) { tail(pB, S1{}); break; }
        step(B1{});
        if (n >= n_end) { tail(pA, S2{}); break; }
        step(B0{});
        if (n >= n_end) { tail(pB, S3{}); break; }
        step(B1{});
      }
    }
  }
#endif
  // ---- epilogue
  l0 = o[32];
  l1 = o[34];
  const int hh0 = r0 % 8;      // r0 and r0+8 share the head slot (8 rows per token)
  const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
  if (p.gate != nullptr) {
    // pE FUSE: o = rmsnorm_64(bf16(attention row)) * sigmoid(gate), the math of combine_ng2 (rows are warp-uniform tokens)
    auto ng_store = [&](const float* x, int tok, float lsum_dummy) {
      (void)lsum_dummy;
      float xb[16]; float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 r = __bfloat1622float2(__floats2bfloat162_rn(x[2 * j], x[2 * j + 1]));
        xb[2 * j] = r.x; xb[2 * j + 1] = r.y; ss += r.x * r.x + r.y * r.y;
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rstd = 1.f / sqrtf(ss / 64.f + p.eps);
      if (tok < L) {
        const __nv_bfloat16* gp = p.gate + (size_t)(qbase + tok) * p.gstride + (h * 8 + hh0) * 64 + q4 * 2;
        __nv_bfloat16* dst = p.out + ((size_t)(qbase + tok) * 16 + h * 8 + hh0) * 64 + q4 * 2;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 g = __bfloat1622float2(*(const __nv_bfloat162*)(gp + j * 8));
          *(__nv_bfloat162*)(dst + j * 8) = __floats2bfloat162_rn(xb[2 * j] * rstd * (1.f / (1.f + __expf(-g.x))),
                                                                  xb[2 * j + 1] * rstd * (1.f / (1.f + __expf(-g.y))));
        }
      }
    };
    float x0[16], x1[16];
    if (p.nsplit == 1) {
      uint32_t gq0[8], gq1[8];
      {
        const __nv_bfloat16* g0 = p.gate + (size_t)(qbase + tok0) * p.gstride + (h * 8 + hh0) * 64 + q4 * 2;
        const __nv_bfloat16* g1 = p.gate + (size_t)(qbase + tok1) * p.gstride + (h * 8 + hh0) * 64 + q4 * 2;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          gq0[j] = (tok0 < L) ? *(const uint32_t*)(g0 + j * 8) : 0u;
          gq1[j] = (tok1 < L) ? *(const uint32_t*)(g1 + j * 8) : 0u;
        }
      }
      auto ng_store_g = [&](const float* x, int tok, const uint32_t* gq) {
        float xb[16]; float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 r = __bfloat1622float2(__floats2bfloat162_rn(x[2 * j], x[2 * j + 1]));
          xb[2 * j] = r.x; xb[2 * j + 1] = r.y; ss += r.x * r.x + r.y * r.y;
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rstd = 1.f / sqrtf(ss / 64.f + p.eps);
        if (tok < L) {
          __nv_bfloat16* dst = p.out + ((size_t)(qbase + tok) * 16 + h * 8 + hh0) * 64 + q4 * 2;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gq[j]));
            *(__nv_bfloat162*)(dst + j * 8) = __floats2bfloat162_rn(xb[2 * j] * rstd * (1.f / (1.f + __expf(-g.x))),
                                                                    xb[2 * j + 1] * rstd * (1.f / (1.f + __expf(-g.y))));
          }
        }
      };
#pragma unroll
      for (int j = 0; j < 8; ++j) { x0[2 * j] = o[j * 4 + 0] * i0; x0[2 * j + 1] = o[j * 4 + 1] * i0; x1[2 * j] = o[j * 4 + 2] * i1; x1[2 * j + 1] = o[j * 4 + 3] * i1; }
      ng_store_g(x0, tok0, gq0); ng_store_g(x1, tok1, gq1);
      return;
    }
    // nsplit > 1: publish this split's partial, the last split CTA of the item combines (no spin: earlier CTAs just exit)
    const size_t rows = (size_t)p.cu_q[p.B] * 16;
    const float ls0 = (l0 > 0.f) ? m0 - POFF + __log2f(l0) : -INFINITY, ls1 = (l1 > 0.f) ? m1 - POFF + __log2f(l1) : -INFINITY;
    const size_t row0 = (size_t)(qbase + tok0) * 16 + h * 8 + hh0, row1 = (size_t)(qbase + tok1) * 16 + h * 8 + hh0;
#pragma unroll
    for (int j = 0; j < 8; ++j) { x0[2 * j] = o[j * 4 + 0] * i0; x0[2 * j + 1] = o[j * 4 + 1] * i0; x1[2 * j] = o[j * 4 + 2] * i1; x1[2 * j + 1] = o[j * 4 + 3] * i1; }
    if (tok0 < L) {
      float* dst = p.opart + (sp * rows + row0) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) *(float2*)(dst + j * 8 + q4 * 2) = make_float2(x0[2 * j], x0[2 * j + 1]);
      if (q4 == 0) p.lse[sp * rows + row0] = ls0;
    }
    if (tok1 < L) {
      float* dst = p.opart + (sp * rows + row1) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) *(float2*)(dst + j * 8 + q4 * 2) = make_float2(x1[2 * j], x1[2 * j + 1]);
      if (q4 == 0) p.lse[sp * rows + row1] = ls1;
    }
    __threadfence();
    named_bar_sync(14, NCONS * 128);
    volatile uint32_t* flag = (volatile uint32_t*)(smem + Q_BYTES + NSTAGE * STAGE_BYTES + 256);
    const int item_id = blockIdx.x / p.nsplit;
    if (cw == 0 && ct == 0) {
      const uint32_t old = atomicAdd(p.cnt + item_id, 1u);
      *flag = (old == (uint32_t)p.nsplit - 1) ? 1u : 0u;
    }
    named_bar_sync(14, NCONS * 128);
    if (*flag == 0u) return;
    __threadfence();
    if (cw == 0 && ct == 0) p.cnt[item_id] = 0u;   // every split has arrived: ready for the next replay
    auto combine = [&](float* x, float ls_own, size_t row, int tok) {
      if (tok >= L) return;
      float lsv[4], mx = -INFINITY;
#pragma unroll
      for (int s2 = 0; s2 < 4; ++s2) {
        lsv[s2] = -INFINITY;
        if (s2 < p.nsplit) lsv[s2] = (s2 == sp) ? ls_own : __ldcg(p.lse + s2 * rows + row);
        mx = fmaxf(mx, lsv[s2]);
      }
      float acc[16], den = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
      for (int s2 = 0; s2 < 4; ++s2) {
        if (s2 < p.nsplit && lsv[s2] != -INFINITY) {
          const float w = ex2(lsv[s2] - mx);
          if (s2 == sp) {
#pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] += w * x[i];
          } else {
            const float* src = p.opart + (s2 * rows + row) * 64 + q4 * 2;
#pragma unroll
            for (int j = 0; j < 8; ++j) { const float2 v = __ldcg((const float2*)(src + j * 8)); acc[2 * j] += w * v.x; acc[2 * j + 1] += w * v.y; }
          }
          den += w;
        }
      }
      const float inv = den > 0.f ? 1.f / den : 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = acc[i] * inv;
    };
    combine(x0, ls0, row0, tok0); combine(x1, ls1, row1, tok1);
    ng_store(x0, tok0, 0.f); ng_store(x1, tok1, 0.f);
    return;
  }
  if (p.nsplit == 1) {
    if (tok0 < L) {
      __nv_bfloat16* dst = p.out + ((size_t)(qbase + tok0) * 16 + h * 8 + hh0) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) *(__nv_bfloat162*)(dst + j * 8 + q4 * 2) = __floats2bfloat162_rn(o[j * 4 + 0] * i0, o[j * 4 + 1] * i0);
    }
    if (tok1 < L) {
      __nv_bfloat16* dst = p.out + ((size_t)(qbase + tok1) * 16 + h * 8 + hh0) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) *(__nv_bfloat162*)(dst + j * 8 + q4 * 2) = __floats2bfloat162_rn(o[j * 4 + 2] * i1, o[j * 4 + 3] * i1);
    }
  } else {
    const size_t rows = (size_t)p.cu_q[p.B] * 16;
    if (tok0 < L) {
      size_t row = (size_t)(qbase + tok0) * 16 + h * 8 + hh0;
      float* dst = p.opart + (sp * rows + row) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) *(float2*)(dst + j * 8 + q4 * 2) = make_float2(o[j * 4 + 0] * i0, o[j * 4 + 1] * i0);
      if (q4 == 0) p.lse[sp * rows + row] = (l0 > 0.f) ? m0 - POFF + __log2f(l0) : -INFINITY;
    }
    if (tok1 < L) {
      size_t row = (size_t)(qbase + tok1) * 16 + h * 8 + hh0;
      float* dst = p.opart + (sp * rows + row) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) *(float2*)(dst + j * 8 + q4 * 2) = make_float2(o[j * 4 + 2] * i1, o[j * 4 + 3] * i1);
      if (q4 == 0) p.lse[sp * rows + row] = (l1 > 0.f) ? m1 - POFF + __log2f(l1) : -INFINITY;
    }
  }
}

// ------------------------------------------------------------------ combine: one warp per row
__global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ opart, const float* __restrict__ lse,
                                                      __nv_bfloat16* out, int rows, int nsplit) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  float mx = -INFINITY;
  for (int s = 0; s < nsplit; ++s) mx = fmaxf(mx, lse[(size_t)s * rows + row]);
  float2 acc = make_float2(0.f, 0.f); float den = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    float l = lse[(size_t)s * rows + row];
    if (l == -INFINITY) continue;
    float w = ex2(l - mx);
    float2 v = *(const float2*)(opart + ((size_t)s * rows + row) * 64 + lane * 2);
    acc.x += w * v.x; acc.y += w * v.y; den += w;
  }
  float inv = den > 0.f ? 1.f / den : 0.f;
  *(__nv_bfloat162*)(out + (size_t)row * 64 + lane * 2) = __floats2bfloat162_rn(acc.x * inv, acc.y * inv);
}

// ------------------------------------------------------------------ gather: one block per (tile, batch)
// k_cache/v_cache: [pages*P][2][64] bytes (page size P), page_table [B][NP]
__global__ void __launch_bounds__(256) gather_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                     const int* __restrict__ pt, const int* __restrict__ seqlens,
                                                     uint8_t* kg, uint8_t* vt, int NP, int P, int NT, int t_first, int win) {
  __shared__ __align__(16) uint8_t sraw[2][128][80];   // V rows (padded stride 80 B: conflict-free column reads)
  __shared__ __align__(16) uint8_t sv[2][64][128];     // V^T, slot-permuted
  __shared__ int srow[128];                            // cache row index per key (-1 = none)
  const int b = blockIdx.y, tid = threadIdx.x;
  const int S = seqlens[b];
  const int t = blockIdx.x + (win > 0 ? max(0, S - win) / 128 : win < 0 ? max(0, S + win) / 128 : t_first);
  if (t >= NT) return;
  if (tid < 128) {
    int j = t * 128 + tid;
    int pg = (j < S) ? pt[b * NP + j / P] : -1;
    srow[tid] = (pg >= 0) ? (int)(pg * P + (j % P)) : -1;
  }
  __syncthreads();
  const size_t tile_off = ((size_t)(b * 2) * NT + t) * TILE_BYTES;  // head 0; head 1 at + NT*TILE_BYTES
  if (win == 0)
  // pA2 coalesced: 16-B chunk q = tid + 256 i -> (key r = q >> 3, head hh = (q >> 2) & 1, chunk c = q & 3): a warp
  // load covers 4 whole 128-B cache rows (both heads), full sectors; 8 loads in flight per thread
  {
    uint4 k[4], v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = tid + 256 * i, r = q >> 3, hc = q & 7;
      const int row = srow[r];
      if (row >= 0) {
        k[i] = __ldg((const uint4*)(kc + (size_t)row * 128 + hc * 16));
        v[i] = __ldg((const uint4*)(vc + (size_t)row * 128 + hc * 16));
      } else {
        k[i] = make_uint4(0, 0, 0, 0); v[i] = make_uint4(0, 0, 0, 0);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = tid + 256 * i, r = q >> 3, hh = (q >> 2) & 1, c = q & 3;
      *(uint4*)(kg + tile_off + (size_t)hh * NT * TILE_BYTES + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = k[i];
      *(uint4*)(&sraw[hh][r][c * 16]) = v[i];
    }
  }
  else
  // thread -> key r = tid/2, head hh = tid%2: 64 B of K and 64 B of V
  {
    int r = tid >> 1, hh = tid & 1;
    int row = srow[r];
    uint4 k[4], v[4];
    if (row >= 0) {
      const uint8_t* ks = kc + (size_t)row * 128 + hh * 64;
      const uint8_t* vs = vc + (size_t)row * 128 + hh * 64;
#pragma unroll
      for (int c = 0; c < 4; ++c) k[c] = __ldg((const uint4*)(ks + c * 16));
#pragma unroll
      for (int c = 0; c < 4; ++c) v[c] = __ldg((const uint4*)(vs + c * 16));
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) { k[c] = make_uint4(0, 0, 0, 0); v[c] = make_uint4(0, 0, 0, 0); }
    }
    uint8_t* dst = kg + tile_off + (size_t)hh * NT * TILE_BYTES + r * 64;
#pragma unroll
    for (int c = 0; c < 4; ++c) *(uint4*)(dst + ((c ^ ((r >> 1) & 3)) << 4)) = k[c];
#pragma unroll
    for (int c = 0; c < 4; ++c) *(uint4*)(&sraw[hh][r][c * 16]) = v[c];
  }
  __syncthreads();
  // transpose: thread -> (head hh, d-group dg of 16, slot group sg of 4 slots): 2 * 4 * 32 = 256
  {
    int hh = tid >> 7, dg = (tid >> 5) & 3, sg = tid & 31;
    int g = sg >> 2, q = sg & 3;                 // slots 4q..4q+3 <- keys 2q, 2q+1, 2q+8, 2q+9 of 16-group g
    const int keys[4] = {g * 16 + 2 * q, g * 16 + 2 * q + 1, g * 16 + 2 * q + 8, g * 16 + 2 * q + 9};
    uint4 v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = *(const uint4*)(&sraw[hh][keys[i]][dg * 16]);
    const uint32_t* w0 = (const uint32_t*)&v[0]; const uint32_t* w1 = (const uint32_t*)&v[1];
    const uint32_t* w2 = (const uint32_t*)&v[2]; const uint32_t* w3 = (const uint32_t*)&v[3];
#pragma unroll
    for (int c = 0; c < 4; ++c) {        // 4 d values per 32-bit word c
      uint32_t lo01 = __byte_perm(w0[c], w1[c], 0x5140);
      uint32_t hi01 = __byte_perm(w0[c], w1[c], 0x7362);
      uint32_t lo23 = __byte_perm(w2[c], w3[c], 0x5140);
      uint32_t hi23 = __byte_perm(w2[c], w3[c], 0x7362);
      uint32_t d0 = __byte_perm(lo01, lo23, 0x5410), d1 = __byte_perm(lo01, lo23, 0x7632);
      uint32_t d2 = __byte_perm(hi01, hi23, 0x5410), d3 = __byte_perm(hi01, hi23, 0x7632);
      int d = dg * 16 + c * 4;
      *(uint32_t*)&sv[hh][d + 0][sg * 4] = d0; *(uint32_t*)&sv[hh][d + 1][sg * 4] = d1;
      *(uint32_t*)&sv[hh][d + 2][sg * 4] = d2; *(uint32_t*)&sv[hh][d + 3][sg * 4] = d3;
    }
  }
  __syncthreads();
  // write Vt: 2 heads x 64 rows x 8 chunks = 1024 chunks, 4 per thread
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int idx = tid + i * 256;
    int hh = idx >> 9, d = (idx >> 3) & 63, c = idx & 7;
    uint4 v = *(const uint4*)&sv[hh][d][c * 16];
    *(uint4*)(vt + tile_off + (size_t)hh * NT * TILE_BYTES + d * 128 + ((c ^ (d & 7)) << 4)) = v;
  }
}

// nvP: split combine fused with SGLang's FusedRMSNormGate (bf16 attention output -> fp32 RMS over 64 -> x sigmoid(gate))
__global__ void __launch_bounds__(256) combine_ng_kernel(const float* __restrict__ opart, const float* __restrict__ lse,
                                                         const __nv_bfloat16* gate, int gstride, __nv_bfloat16* out, int rows, int nsplit, float eps) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  float mx = -INFINITY;
  for (int s = 0; s < nsplit; ++s) mx = fmaxf(mx, lse[(size_t)s * rows + row]);
  float2 acc = make_float2(0.f, 0.f); float den = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    float l = lse[(size_t)s * rows + row];
    if (l == -INFINITY) continue;
    float w = ex2(l - mx);
    float2 v = *(const float2*)(opart + ((size_t)s * rows + row) * 64 + lane * 2);
    acc.x += w * v.x; acc.y += w * v.y; den += w;
  }
  float inv = den > 0.f ? 1.f / den : 0.f;
  float2 x = __bfloat1622float2(__floats2bfloat162_rn(acc.x * inv, acc.y * inv));
  float ss = x.x * x.x + x.y * x.y;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rstd = 1.f / sqrtf(ss / 64.f + eps);
  const int tok = row / 16, hd = row % 16;
  float2 g = __bfloat1622float2(*(const __nv_bfloat162*)(gate + (size_t)tok * gstride + hd * 64 + lane * 2));
  float y0 = x.x * rstd * (1.f / (1.f + __expf(-g.x))), y1 = x.y * rstd * (1.f / (1.f + __expf(-g.y)));
  *(__nv_bfloat162*)(out + (size_t)row * 64 + lane * 2) = __floats2bfloat162_rn(y0, y1);
}

// pS CB: combine_ng v2: 16 lanes x float4 per row, 2 rows per warp
__global__ void __launch_bounds__(256) combine_ng2_kernel(const float* __restrict__ opart, const float* __restrict__ lse,
                                                          const __nv_bfloat16* gate, int gstride, __nv_bfloat16* out, int rows, int nsplit, float eps) {
  const int lane = threadIdx.x % 32, l16 = lane & 15;
  const int row = blockIdx.x * 16 + (threadIdx.x / 32) * 2 + (lane >> 4);
  const bool ok = row < rows;
  const int rr = ok ? row : 0;
  float ls[4]; float4 v[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (s < nsplit) {
      ls[s] = lse[(size_t)s * rows + rr];
      v[s] = *(const float4*)(opart + ((size_t)s * rows + rr) * 64 + l16 * 4);
    } else { ls[s] = -INFINITY; v[s] = make_float4(0.f, 0.f, 0.f, 0.f); }
  }
  const int tok = rr / 16, hd = rr % 16;
  const uint2 graw = *(const uint2*)(gate + (size_t)tok * gstride + hd * 64 + l16 * 4);
  float mx = -INFINITY;
#pragma unroll
  for (int s = 0; s < 4; ++s) if (s < nsplit) mx = fmaxf(mx, ls[s]);
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f); float den = 0.f;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (s < nsplit && ls[s] != -INFINITY) {
      const float w = ex2(ls[s] - mx);
      acc.x += w * v[s].x; acc.y += w * v[s].y; acc.z += w * v[s].z; acc.w += w * v[s].w; den += w;
    }
  }
  const float inv = den > 0.f ? 1.f / den : 0.f;
  const float2 xa = __bfloat1622float2(__floats2bfloat162_rn(acc.x * inv, acc.y * inv));
  const float2 xb = __bfloat1622float2(__floats2bfloat162_rn(acc.z * inv, acc.w * inv));
  float ss = xa.x * xa.x + xa.y * xa.y + xb.x * xb.x + xb.y * xb.y;
#pragma unroll
  for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rstd = 1.f / sqrtf(ss / 64.f + eps);
  const float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
  const float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
  const __nv_bfloat162 ya = __floats2bfloat162_rn(xa.x * rstd * (1.f / (1.f + __expf(-ga.x))), xa.y * rstd * (1.f / (1.f + __expf(-ga.y))));
  const __nv_bfloat162 yb = __floats2bfloat162_rn(xb.x * rstd * (1.f / (1.f + __expf(-gb.x))), xb.y * rstd * (1.f / (1.f + __expf(-gb.y))));
  if (ok) {
    uint2 o2; o2.x = *reinterpret_cast<const uint32_t*>(&ya); o2.y = *reinterpret_cast<const uint32_t*>(&yb);
    *(uint2*)(out + (size_t)row * 64 + l16 * 4) = o2;
  }
}

} // namespace pa

void pa_combine_ng(torch::Tensor opart, torch::Tensor lse, torch::Tensor gate, torch::Tensor out, int64_t nsplit, double eps) {
  int rows = out.size(0) * 16;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (nsplit <= 4 && gate.stride(0) % 4 == 0 && ((uintptr_t)gate.data_ptr() & 7) == 0) {  // pS CB
    pa::combine_ng2_kernel<<<(rows + 15) / 16, 256, 0, stream>>>(opart.data_ptr<float>(), lse.data_ptr<float>(),
        (const __nv_bfloat16*)gate.data_ptr(), (int)gate.stride(0), (__nv_bfloat16*)out.data_ptr(), rows, (int)nsplit, (float)eps);
    return;
  }
  pa::combine_ng_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(opart.data_ptr<float>(), lse.data_ptr<float>(),
      (const __nv_bfloat16*)gate.data_ptr(), (int)gate.stride(0), (__nv_bfloat16*)out.data_ptr(), rows, (int)nsplit, (float)eps);
}


// ------------------------------------------------------------------ host
static int g_pa_pdl = 0;   // aV PDL: armed by kernel_fn right after the QKN launch
void pa_pdl(int64_t on) { g_pa_pdl = (int)on; }
static void pa_launch_attn(const pa::Params& p, int grid, cudaStream_t stream) {
  if (!g_pa_pdl) { pa::attn_kernel<<<grid, pa::NTHREADS, pa::SMEM_BYTES, stream>>>(p); return; }
  cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(grid); lc.blockDim = dim3(pa::NTHREADS); lc.dynamicSmemBytes = pa::SMEM_BYTES; lc.stream = stream;
  cudaLaunchAttribute la[1]; la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; la[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = la; lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, pa::attn_kernel, p);
}
void pa_gather(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor cache_seqlens,
               torch::Tensor kg, torch::Tensor vt, int64_t page, int64_t t_first, int64_t win, int64_t ntile) {
  int B = page_table.size(0), NP = page_table.size(1);
  int NT = kg.size(2);
  dim3 grid(win != 0 ? (int)ntile : NT - (int)t_first, B);
  auto stream = at::cuda::getCurrentCUDAStream();
  pa::gather_kernel<<<grid, 256, 0, stream>>>((const uint8_t*)k_cache.data_ptr(), (const uint8_t*)v_cache.data_ptr(),
      page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(), (uint8_t*)kg.data_ptr(), (uint8_t*)vt.data_ptr(), NP, (int)page, NT, (int)t_first, (int)win);
}

// pE: attention + fused norm-gate (nsplit 1) / last-CTA split combine + norm-gate (nsplit > 1); out = [T, 1024] bf16
void pa_attn2(torch::Tensor q, torch::Tensor kg, torch::Tensor vt, torch::Tensor cache_seqlens, torch::Tensor cu_q,
              torch::Tensor out, torch::Tensor opart, torch::Tensor lse, int64_t L, int64_t nsplit, double scale_log2, int64_t win,
              torch::Tensor gate, torch::Tensor cnt, double eps) {
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(pa::attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, pa::SMEM_BYTES);
    attr_set = true;
  }
  TORCH_CHECK(nsplit <= 4 && gate.stride(1) == 1 && gate.stride(0) % 2 == 0, "pa_attn2: nsplit <= 4, gate rows contiguous");
  pa::Params p;
  p.q = (const uint8_t*)q.data_ptr(); p.kg = (const uint8_t*)kg.data_ptr(); p.vt = (const uint8_t*)vt.data_ptr();
  p.cache_seqlens = cache_seqlens.data_ptr<int>(); p.cu_q = cu_q.data_ptr<int>();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.opart = nsplit > 1 ? opart.data_ptr<float>() : nullptr;
  p.lse = nsplit > 1 ? lse.data_ptr<float>() : nullptr;
  p.B = kg.size(0); p.L = (int)L; p.NT = kg.size(2); p.MT = ((int)L + pa::TOK_PER_TILE - 1) / pa::TOK_PER_TILE; p.nsplit = (int)nsplit;
  p.scale_log2 = (float)scale_log2;
  p.win = (int)win;
  p.dbg = nullptr;
  p.gate = (const __nv_bfloat16*)gate.data_ptr(); p.gstride = (int)gate.stride(0); p.eps = (float)eps;
  p.cnt = (unsigned int*)cnt.data_ptr();
  int grid = p.B * 2 * p.MT * p.nsplit;
  TORCH_CHECK(nsplit == 1 || grid / nsplit <= cnt.numel(), "pa_attn2: counter buffer too small");
  auto stream = at::cuda::getCurrentCUDAStream();
  pa_launch_attn(p, grid, stream);
}
void pa_attn(torch::Tensor q, torch::Tensor kg, torch::Tensor vt, torch::Tensor cache_seqlens, torch::Tensor cu_q,
             torch::Tensor out, torch::Tensor opart, torch::Tensor lse, int64_t L, int64_t nsplit, double scale_log2, int64_t dbg_ptr, int64_t win) {
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(pa::attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, pa::SMEM_BYTES);
    attr_set = true;
  }
  pa::Params p;
  p.q = (const uint8_t*)q.data_ptr(); p.kg = (const uint8_t*)kg.data_ptr(); p.vt = (const uint8_t*)vt.data_ptr();
  p.cache_seqlens = cache_seqlens.data_ptr<int>(); p.cu_q = cu_q.data_ptr<int>();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.opart = nsplit > 1 ? opart.data_ptr<float>() : nullptr;
  p.lse = nsplit > 1 ? lse.data_ptr<float>() : nullptr;
  p.B = kg.size(0); p.L = (int)L; p.NT = kg.size(2); p.MT = ((int)L + pa::TOK_PER_TILE - 1) / pa::TOK_PER_TILE; p.nsplit = (int)nsplit;
  p.scale_log2 = (float)scale_log2;
  p.win = (int)win;
  p.dbg = dbg_ptr == -1 ? nullptr : (int*)dbg_ptr;
  p.gate = nullptr; p.cnt = nullptr; p.gstride = 0; p.eps = 0.f;
  int grid = p.B * 2 * p.MT * p.nsplit;
  auto stream = at::cuda::getCurrentCUDAStream();
  pa_launch_attn(p, grid, stream);
  if (nsplit > 1 && dbg_ptr != -1) {
    int rows = q.size(0) * 16;
    pa::combine_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(opart.data_ptr<float>(), lse.data_ptr<float>(),
                                                          (__nv_bfloat16*)out.data_ptr(), rows, (int)nsplit);
  }
}
"""
PA16_T_BIG = 4096
PE_FUSE = True   # pE: fused norm-gate / split combine in the pa16 attention kernels
PE_FUSE_MAX_T = 1 << 20   # aV QFGF: FUSE at every T now that the FUSE epilogue preloads its gate (GPRE; GP1F e3 16K +0.07..0.18%); was 4096 (pN: FUSE only at T <= 4096 (locked 1500 re-referee: c1 +0.37, c3 +0.32, 16K -0.05..-0.10)
PE_FUSE_MAXSPLIT = 1   # pE: last-CTA combine (nsplit > 1) lost at c0; fuse the norm-gate only when nsplit == 1


_PE_CPP = r"""
void pa_attn2(torch::Tensor q, torch::Tensor kg, torch::Tensor vt, torch::Tensor cache_seqlens, torch::Tensor cu_q, torch::Tensor out, torch::Tensor opart, torch::Tensor lse, int64_t L, int64_t nsplit, double scale_log2, int64_t win, torch::Tensor gate, torch::Tensor cnt, double eps);
"""
_PA16_EXT_big = None


def _pa16_big():
    global _PA16_EXT_big
    if _PA16_EXT_big is None:
        from torch.utils.cpp_extension import load_inline
        _PA16_EXT_big = load_inline("aV_pE_big_qfg_c1c2_zrf", cpp_sources=_PA_CPP + _PE_CPP + "void pa_pdl(int64_t on);", cuda_sources=_PA16_CU, functions=["pa_gather", "pa_attn", "pa_combine_ng", "pa_attn2", "pa_pdl"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-DNCONS=4", "-DPL=1", "-DRR_HAND=64", "-DPOLYW=0x3F03u"], verbose=False)
    return _PA16_EXT_big


_PA16_EXT_small = None


def _pa16_small():
    global _PA16_EXT_small
    if _PA16_EXT_small is None:
        from torch.utils.cpp_extension import load_inline
        _PA16_EXT_small = load_inline("aV_pE_small_qfg_c1c2_zrf", cpp_sources=_PA_CPP + _PE_CPP + "void pa_pdl(int64_t on);", cuda_sources=_PA16_CU, functions=["pa_gather", "pa_attn", "pa_combine_ng", "pa_attn2", "pa_pdl"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-DRR_HAND=40", "-DNCONS=3", "-DPOLYW=0x1333u", "-DZRF=1"], verbose=False)
    return _PA16_EXT_small


_PA16_EXT_small_f = None


def _pa16_small_f():   # aV: FULL-layer-only small build, pA QRS on
    global _PA16_EXT_small_f
    if _PA16_EXT_small_f is None:
        from torch.utils.cpp_extension import load_inline
        _PA16_EXT_small_f = load_inline("aV_pE_smallF_qfg_c1c2_zrf", cpp_sources=_PA_CPP + _PE_CPP + "void pa_pdl(int64_t on);", cuda_sources=_PA16_CU, functions=["pa_gather", "pa_attn", "pa_combine_ng", "pa_attn2", "pa_pdl"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-DRR_HAND=40", "-DNCONS=3", "-DPOLYW=0x1333u", "-DQRS=1"], verbose=False)
    return _PA16_EXT_small_f


def _pa16_pick(window, tokens):
    if window != 0:
        # pD2 p8: sliding T >= DN_BIG_MIN_T (c5) -> 4-WG f16 kernel; small sliding (c0) -> 3-WG f16 kernel
        if DN_BIG and tokens >= PA16_SL_BIG_T:
            return _pa16_big(), 32
        if tokens <= NVP_MAX_T or (DN_BIG and tokens >= DN_BIG_MIN_T):
            return _pa16_small(), 24
        return _pa_ext(), 24
    return (_pa16_big(), 32) if tokens >= PA16_T_BIG else (_pa16_small_f(), 24)


@triton.jit
def _okc_qk_store_kernel(QKV, Q_OUT, K_OUT, POS, COS_SIN, K_CACHE, V_CACHE, CACHE_LOC, eps, stride_qkv, n_rows,
                         NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
                         HAS_ROPE: tl.constexpr, FP8_MAX: tl.constexpr = 448.0,
                         KG=None, VG=None, POS2=None, L_PER=1, S_G=1, HAS_G: tl.constexpr = False,
                         PK=None, PV=None, NT_P=1, HAS_P: tl.constexpr = False, NEWV: tl.constexpr = 0):
    # FusedQKNorm's Triton kernel in its fused KV-store mode (per-head RMS norm of q/k, interleaved rope, FP8 q out,
    # FP8 k/v cache rows at cache_loc), except that slot 0 is a live row here (no padding-slot mask).
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, D)
    mask = row_mask[:, None] & (cols < D)[None, :]
    HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    token = rows // HEADS
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS
    src = token * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    x = raw.to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]
    if HAS_ROPE:
        x = x.to(QKV.dtype.element_ty).to(tl.float32)
        partner_cols = cols ^ 1
        xp = tl.load(QKV + src[:, None] + partner_cols[None, :], mask=mask, other=0.0).to(tl.float32)
        xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cos = tl.load(COS_SIN + pos[:, None] * D + freq[None, :], mask=mask, other=1.0)
        sin = tl.load(COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=mask, other=0.0)
        is_even = (cols % 2 == 0)[None, :]
        x = tl.where(is_even, x * cos - xp * sin, xp * sin + x * cos)
    x = x.to(QKV.dtype.element_ty).to(tl.float32)
    x = tl.where(is_v[:, None], raw.to(tl.float32), x)
    x = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)
    loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
    kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
    kv_dst = loc * (NUM_KV_HEADS * D) + kv_head * D
    tl.store(K_CACHE + kv_dst[:, None] + cols[None, :], x, mask=mask & is_k[:, None])
    tl.store(V_CACHE + kv_dst[:, None] + cols[None, :], x, mask=mask & is_v[:, None])
    if HAS_G:
        # nvP C: the new rows of the contiguous [B, S, kv, D] buffer the full-layer FA3 call reads
        gpos = tl.load(POS2 + token, mask=row_mask, other=0).to(tl.int64)
        g_dst = ((token // L_PER).to(tl.int64) * S_G + gpos) * (NUM_KV_HEADS * D) + kv_head * D
        tl.store(KG + g_dst[:, None] + cols[None, :], x, mask=mask & is_k[:, None])
        tl.store(VG + g_dst[:, None] + cols[None, :], x, mask=mask & is_v[:, None])
    if HAS_P:
        # nvP E: [b][kv head][tile][128 keys][64] tiles of the pa4 kernel (pa4_kernel.py layout comment)
        ppos = tl.load(POS2 + token, mask=row_mask, other=0).to(tl.int64)
        pt_ = ppos // 128
        pr = ppos % 128
        tbase_ = (((token // L_PER).to(tl.int64) * NUM_KV_HEADS + kv_head) * NT_P + pt_) * 8192
        kc_ = cols // 16
        k_off = tbase_[:, None] + (pr * 64)[:, None] + ((kc_[None, :] ^ ((pr[:, None] >> 1) & 3)) << 4) + (cols % 16)[None, :]
        tl.store(PK + k_off, x, mask=mask & is_k[:, None])
        kk = pr % 16
        slot = 4 * ((kk % 8) // 2) + (kk % 2) + 2 * (kk // 8)
        gg = pr // 16
        v_off = tbase_[:, None] + cols[None, :] * 128 + ((gg[:, None] ^ (cols[None, :] % 8)) << 4) + slot[:, None]
        tl.store(PV + v_off, x, mask=mask & is_v[:, None] & (NEWV == 0))
    q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], x, mask=mask & is_q[:, None])


@triton.jit
def _okc_newv_kernel(QKV, stride_qkv, VC, PT, NPg, P: tl.constexpr, SL, CSL, VT, NT_P, L_PER, VOFF: tl.constexpr,
                     NUM_KV_HEADS: tl.constexpr, D: tl.constexpr):
    # nvP E: V^T tiles [b][kv][tile][64 d][128 B] (SW128, keys slot-permuted in 16-groups) from the block's first new key
    # to its end: new keys straight from the qkv projection (FP8 cast as the qk store does), old keys of the boundary tile
    # from the cache, zero beyond the block
    tr = tl.program_id(0); b = tl.program_id(1); h = tl.program_id(2)
    s_old = tl.load(SL + b); c_len = tl.load(CSL + b)
    t = s_old // 128 + tr
    if t * 128 < c_len:
        key = t * 128 + tl.arange(0, 128)
        dd = tl.arange(0, D)
        is_new = (key >= s_old) & (key < c_len)
        is_old = key < s_old
        tok = (b * L_PER + (key - s_old)).to(tl.int64)
        vn = tl.load(QKV + tok[:, None] * stride_qkv + VOFF + h * D + dd[None, :], mask=is_new[:, None], other=0.0).to(tl.float32)
        vn = tl.minimum(tl.maximum(vn, -448.0), 448.0).to(VT.dtype.element_ty)
        pg = tl.load(PT + b * NPg + key // P, mask=is_old, other=0).to(tl.int64)
        row = pg * P + key % P
        vo = tl.load(VC + row[:, None] * (NUM_KV_HEADS * D) + h * D + dd[None, :], mask=is_old[:, None], other=0.0)
        v = tl.where(is_new[:, None], vn, vo)
        # transpose in registers/smem so the stores run along the keys (128 B rows of V^T)
        vt_ = tl.trans(v)
        kk = key % 128 % 16
        slot = 4 * ((kk % 8) // 2) + (kk % 2) + 2 * (kk // 8)
        gg = (key % 128) // 16
        tb = ((b.to(tl.int64) * NUM_KV_HEADS + h) * NT_P + t) * 8192
        off = tb + dd[:, None] * 128 + ((gg[None, :] ^ (dd[:, None] % 8)) << 4) + slot[None, :]
        tl.store(VT + off, vt_)




_QKN_EXT = None
_QKN_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>
__device__ __forceinline__ float qbfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint32_t qe4x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// blocks [0, nvt): V^T tiles (tr, b, h) of the new keys; blocks [nvt, ..): 8 tokens each (one warp per token, gl_qk layout)
template <bool ROPE>
__global__ void __launch_bounds__(256) qkn_kernel(const __nv_bfloat16* qkv, int sq, const int64_t* pos, const float* cs,
    const int64_t* loc, uint8_t* q8, uint8_t* kc, uint8_t* vc, uint8_t* pk, uint8_t* pvt, int L_PER, int NT_P, int T, float eps,
    const int* pt, int NPg, int P, const int* sl, const int* csl, int ntr, int B, int VOFF) {
  asm volatile("griddepcontrol.launch_dependents;");   // aV PDL: the attention may launch now
  const int nvt = ntr * B * 2;
  if ((int)blockIdx.x < nvt) {
    __shared__ __align__(16) uint8_t tile[128 * 64];
    const int tr = blockIdx.x % ntr, rest = blockIdx.x / ntr, b = rest % B, h = rest / B;
    const int s_old = sl[b], c_len = csl[b];
    const int t = s_old / 128 + tr;
    if (t * 128 >= c_len) return;
    const int key_l = threadIdx.x >> 1, half = threadIdx.x & 1, key = t * 128 + key_l;
    uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = w0;
    if (key >= s_old && key < c_len) {   // a new key: its V row of the projection, FP8 as the qk store casts it
      const __nv_bfloat16* src = qkv + (size_t)(b * L_PER + (key - s_old)) * sq + VOFF + h * 64 + half * 32;
      uint32_t ww[8];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint4 r = *(const uint4*)(src + c * 8);
        const uint32_t rw[4] = {r.x, r.y, r.z, r.w};
        float x[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 f = __bfloat1622float2(*(const __nv_bfloat162*)&rw[j]); x[2 * j] = f.x; x[2 * j + 1] = f.y; }
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fminf(fmaxf(x[j], -448.f), 448.f);
        ww[2 * c] = qe4x4(x[0], x[1], x[2], x[3]); ww[2 * c + 1] = qe4x4(x[4], x[5], x[6], x[7]);
      }
      w0 = make_uint4(ww[0], ww[1], ww[2], ww[3]); w1 = make_uint4(ww[4], ww[5], ww[6], ww[7]);
    } else if (key < s_old) {   // an old key of the boundary tile: from the cache
      const long long row = (long long)pt[(size_t)b * NPg + key / P] * P + key % P;
      const uint8_t* src = vc + (size_t)row * 128 + h * 64 + half * 32;
      w0 = *(const uint4*)src; w1 = *(const uint4*)(src + 16);
    }
    *(uint4*)(tile + key_l * 64 + half * 32) = w0;
    *(uint4*)(tile + key_l * 64 + half * 32 + 16) = w1;
    __syncthreads();
    // V^T: 64 dims x 128 B; 16-B chunk (d, gg) holds keys gg*16 + kk at byte slot(kk) = 4*((kk%8)/2) + kk%2 + 2*(kk/8)
    const size_t tb = (((size_t)b * 2 + h) * NT_P + t) * 8192;
    constexpr int inv[16] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = threadIdx.x + 256 * i, d = c >> 3, gg = c & 7;
      uint32_t wd[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t v = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) v |= (uint32_t)tile[(gg * 16 + inv[4 * q + j]) * 64 + d] << (8 * j);
        wd[q] = v;
      }
      *(uint4*)(pvt + tb + d * 128 + ((gg ^ (d & 7)) << 4)) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
    }
    return;
  }
  const int tok = ((int)blockIdx.x - nvt) * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (tok >= T) return;
  const int sub = lane & 7;
  const int64_t p = pos[tok];
  float cv[4] = {1.f, 1.f, 1.f, 1.f}, sv[4] = {0.f, 0.f, 0.f, 0.f};
  if (ROPE) {
    const float4 c0 = *(const float4*)(cs + p * 64 + sub * 4), s0 = *(const float4*)(cs + p * 64 + 32 + sub * 4);
    cv[0] = c0.x; cv[1] = c0.y; cv[2] = c0.z; cv[3] = c0.w; sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w;
  }
  const int64_t lc = loc[tok];
  const __nv_bfloat16* row = qkv + (size_t)tok * sq;
  uint4 rq[5];   // zPC QL: all five chunks in flight before the first store
#pragma unroll
  for (int i = 0; i < 5; ++i) rq[i] = *(const uint4*)(row + (4 * i + (lane >> 3)) * 64 + sub * 8);
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int head = 4 * i + (lane >> 3);
    const uint4 r = rq[i];
    const uint32_t rw[4] = {r.x, r.y, r.z, r.w};
    float x[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) { const float2 f = __bfloat1622float2(*(const __nv_bfloat162*)&rw[j]); x[2 * j] = f.x; x[2 * j + 1] = f.y; }
    {
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) ss = fmaf(x[j], x[j], ss);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2); ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      if (head < 18) {
        const float rs = rsqrtf(ss / 64.f + eps);
        if (ROPE) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float xe = qbfr(x[2 * j] * rs), xo = qbfr(x[2 * j + 1] * rs);
            x[2 * j] = qbfr(xe * cv[j] - xo * sv[j]);
            x[2 * j + 1] = qbfr(xe * sv[j] + xo * cv[j]);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) x[j] = qbfr(x[j] * rs);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = fminf(fmaxf(x[j], -448.f), 448.f);
    const uint2 e = make_uint2(qe4x4(x[0], x[1], x[2], x[3]), qe4x4(x[4], x[5], x[6], x[7]));
    if (head < 16) {
      *(uint2*)(q8 + ((size_t)tok * 16 + head) * 64 + sub * 8) = e;
    } else {
      const int kvh = (head < 18) ? head - 16 : head - 18;
      uint8_t* dst = ((head < 18) ? kc : vc) + (size_t)lc * 128 + kvh * 64 + sub * 8;
      *(uint2*)dst = e;
      if (head < 18) {
        const int64_t ptl = p / 128, pr = p % 128;
        const size_t tb = (((size_t)(tok / L_PER) * 2 + kvh) * NT_P + ptl) * 8192;
        const int kcn = sub >> 1;
        *(uint2*)(pk + tb + pr * 64 + ((kcn ^ ((pr >> 1) & 3)) << 4) + (sub & 1) * 8) = e;
      }
    }
  }
}
void qkn(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cs, torch::Tensor loc, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc,
         torch::Tensor pk, torch::Tensor pvt, int64_t L_PER, int64_t NT_P, int64_t rope, double eps, torch::Tensor pt, int64_t P,
         torch::Tensor sl, torch::Tensor csl, int64_t ntr, int64_t VOFF) {
  const int T = qkv.size(0), B = pt.size(0), NPg = pt.size(1);
  const int nvt = (int)ntr * B * 2;
  auto st = at::cuda::getCurrentCUDAStream();
  dim3 g(nvt + (T + 7) / 8);
#define QKN_LAUNCH(RP) qkn_kernel<RP><<<g, 256, 0, st>>>((const __nv_bfloat16*)qkv.data_ptr(), (int)qkv.stride(0), pos.data_ptr<int64_t>(), \
      cs.data_ptr<float>(), loc.data_ptr<int64_t>(), (uint8_t*)q8.data_ptr(), (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(), \
      (uint8_t*)pk.data_ptr(), (uint8_t*)pvt.data_ptr(), (int)L_PER, (int)NT_P, T, (float)eps, pt.data_ptr<int>(), NPg, (int)P, \
      sl.data_ptr<int>(), csl.data_ptr<int>(), (int)ntr, B, (int)VOFF)
  if (rope) QKN_LAUNCH(true); else QKN_LAUNCH(false);
}
"""


def _qkn_ext():
    global _QKN_EXT
    if _QKN_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _QKN_EXT = load_inline("aV_qkn_pFs2_zql", cpp_sources="void qkn(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cs, torch::Tensor loc, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pk, torch::Tensor pvt, int64_t L_PER, int64_t NT_P, int64_t rope, double eps, torch::Tensor pt, int64_t P, torch::Tensor sl, torch::Tensor csl, int64_t ntr, int64_t VOFF);",
                               cuda_sources=_QKN_CU, functions=["qkn"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _QKN_EXT


def _qk_store(qkv, positions, cos_sin, k_cache, v_cache, cache_loc, hq, hkv, d, eps, g=None, pg=None):
    pos_ = positions if positions is not None else (pg[2] if pg is not None else cache_loc)
    tokens = qkv.shape[0]
    q8 = torch.empty((tokens, hq * d), dtype=FP8, device=qkv.device)
    n_rows = tokens * (hq + 2 * hkv)
    block_m = 4 if n_rows < 1024 else 8 if n_rows < 8192 else 16 if n_rows < 65536 else 32
    rope = positions is not None
    _okc_qk_store_kernel[(triton.cdiv(n_rows, block_m),)](
        qkv, q8, q8, positions if rope else qkv, cos_sin if rope else qkv, k_cache, v_cache, cache_loc, eps,
        qkv.stride(0), n_rows, hq, hkv, d, block_m, HAS_ROPE=rope, num_warps=4,
        **({} if g is None else dict(KG=g[0], VG=g[1], POS2=g[2], L_PER=g[3], S_G=g[4], HAS_G=True)),
        **({} if pg is None else dict(PK=pg[0], PV=pg[1], POS2=pg[2], L_PER=pg[3], NT_P=pg[4], HAS_P=True, NEWV=pg[5])))
    return q8


def prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it.
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "router_hl": torch.cat((hi, lo)).contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "dn_rbias": weights["router_bias"].float().contiguous(),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "bank": _fp4_bank(weights),
        "side_stream": torch.cuda.Stream(device),
        "sp_bnd": {},
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    del freqs
    if SP_BND:
        state["sp_bnd"] = {k: _sp_bnd_args(state[k]) for k in ("attn_boundary", "ffn_boundary")}
    if "marlin" not in state["bank"]:
        import threading
        th = [threading.Thread(target=f) for f in ((_ext2, _ext2b, _pa_ext, _pa16_big, _pa16_small, _pa16_small_f) if NVP_E else (_ext2, _ext2b)) + ((_sp_bnd_ext,) if SP_BND else ()) + ((_vpf_ext,) if VPF else ()) + ((_dn_route_ext,) if DN_ROUTE else ()) + ((_pg_co_ext,) if PG_CO else ())]
        for t in th: t.start()
        for t in th: t.join()
        _ext2(); _ext2b()
        if VPF: _vpf_ext()
        if NVP_E: _pa_ext(); _pa16_big(); _pa16_small(); _pa16_small_f()
        if DN_ROUTE: _dn_route_ext()
        if SP_BND: _sp_bnd_ext()
    state["pe_cnt"] = torch.zeros(524288, dtype=torch.int32, device="cuda")   # pE FUSE split counters (self-resetting)
    _sp_lt_prepare()
    if PG_CO: _pg_co_ext()
    _pg_rt_prepare()
    torch.cuda.synchronize()
    return state


@triton.jit
def _okc_kv_gather_kernel(kc, vc, pt, ko, vo, NP, P: tl.constexpr, S, BR: tl.constexpr, SL=None, CSL=None, OLD: tl.constexpr = False):
    b = tl.program_id(1)
    j = tl.program_id(0) * BR + tl.arange(0, BR)
    jm = j < S
    if OLD:
        # old rows from the cache; rows past the block (page tail) stored as zeros as before; the block's new rows
        # [seq_len, cache_seqlens) are left to the qk store
        jm = jm & ((j < tl.load(SL + b)) | (j >= tl.load(CSL + b)))
    pg = tl.load(pt + b * NP + j // P, mask=jm, other=-1)
    ok = jm & (pg >= 0)
    row = pg.to(tl.int64) * P + (j % P)
    c = tl.arange(0, 16)
    src = row[:, None] * 16 + c[None, :]
    dst = (b * S + j).to(tl.int64)[:, None] * 16 + c[None, :]
    m = ok[:, None]
    tl.store(ko + dst, tl.load(kc + src, mask=m, other=0), mask=jm[:, None])
    tl.store(vo + dst, tl.load(vc + src, mask=m, other=0), mask=jm[:, None])


def _kv_gather(k_cache, v_cache, page_table, page, out=None, seq_lens=None, cache_seqlens=None):
    B, NP = page_table.shape
    S = NP * page
    if out is None:
        ko = torch.empty((B, S, k_cache.shape[-2], k_cache.shape[-1]), device=k_cache.device, dtype=k_cache.dtype)
        vo = torch.empty_like(ko)
    else:
        ko, vo = out
    BR = 64
    _okc_kv_gather_kernel[(triton.cdiv(S, BR), B)](k_cache.view(torch.int64), v_cache.view(torch.int64), page_table,
                                                   ko.view(torch.int64), vo.view(torch.int64), NP, page, S, BR,
                                                   SL=seq_lens, CSL=cache_seqlens, OLD=seq_lens is not None, num_warps=4)
    return ko, vo


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    window = cfg["window"]
    small = tokens <= NVP_MAX_T
    kv_ok = (data["attn_input"].shape[1] == HIDDEN and cfg["kv_scale"] == 1.0 and d == 64 and k_cache.dtype == FP8
             and k_cache.is_contiguous() and v_cache.is_contiguous())
    kvg = (window == 0 and k_cache.dtype == FP8 and k_cache.is_contiguous() and v_cache.is_contiguous()
           and k_cache.shape[-1] * k_cache.shape[-2] == 128)
    dn_full = window == 0 and DN_FULL and tokens >= DN_FULL_MIN_T
    use_e = (NVP_E and ((window > 0 and (small or (DN_BIG and tokens >= DN_BIG_MIN_T))) or dn_full) and kv_ok and hq == 16 and hkv == 2
             and "marlin" not in state["bank"])
    pab = None
    if use_e:
        # a root node before the fork, so the side branch is not a second graph root (roots ran serially)
        torch.cuda._sleep(1)
    if use_e:
        page = cfg["page_size"]
        Bp, NPp = data["page_table"].shape
        NTp = (NPp * page + 127) // 128
        pab = (torch.empty((Bp, 2, NTp, 128, 64), device=k_cache.device, dtype=torch.uint8),
               torch.empty((Bp, 2, NTp, 64, 128), device=k_cache.device, dtype=torch.uint8))
        # tiles [max(0, seq_len - (window - 1)) / 128, +ceil((window - 1) / 128) + 1): every old key a query of the block reads
        e_ev = torch.cuda.Event()
        e_ev.record(main_stream)
    # Attention: MuseSpark1xAttention.forward.
    gfirst = use_e and window > 0 and tokens > NVP_MAX_T and not (2048 <= tokens <= FLT_MAX_T)   # zNR GF: C1 PA_GFIRST + FLT2 exclusion
    qmode = None
    if FLT and use_e and window == 0 and 512 <= tokens <= FLT_MAX_T and data["page_table"].shape[0] * data["page_table"].shape[1] * cfg["page_size"] >= FLT_MIN_KEYS:
        qmode = "full"
    def _pa_old_gather():
        # old keys only (j < seq_lens[b]); the tile range runs to the block's last key, so every slot the
        # attention reads beyond the old keys is zero here and the new keys' slots are rewritten by the qk store
        _pa_ext().pa_gather(k_cache.view(torch.uint8), v_cache.view(torch.uint8), data["page_table"], data["seq_lens"],
                            pab[0], pab[1], page, 0, (window - 1) if window else 0,
                            (window - 1 + 127) // 128 + 1 + (length + 127) // 128 + 1)
    if gfirst:
        # pA s2b: sliding T > 1024: the side-stream gather lands after the persistent qkv GEMM; run it on the main stream first
        _pa_old_gather()
    qkv = _gemm(data["attn_input"], dense["qkv_gate"], qmode)
    if use_e and not gfirst:
        side_stream.wait_event(e_ev)
        with torch.cuda.stream(side_stream):
            _pa_old_gather()
    fastqk = (cfg["kv_scale"] == 1.0 and d == 64 and qkv.stride(1) == 1 and k_cache.dtype == FP8 and k_cache.is_contiguous()
              and v_cache.is_contiguous())
    if use_e:
        if not gfirst:
            main_stream.wait_stream(side_stream)   # old-window tiles written before the qk store fills the new-key slots
        nv_ev = torch.cuda.Event(); nv_ev.record(main_stream)
    if not fastqk and use_e:
        raise RuntimeError("the fused attention path needs the fast qk store")
    qkn_done = False
    if (fastqk and AV_QKN and use_e and hq == 16 and hkv == 2 and d == 64 and qkv.dtype == torch.bfloat16
            and qkv.stride(1) == 1 and qkv.stride(0) % 8 == 0 and qkv.data_ptr() % 16 == 0 and data["positions"].dtype == torch.int64
            and data["cache_loc"].dtype == torch.int64 and state["cos_sin"].dtype == torch.float32 and state["cos_sin"].is_contiguous()
            and state["cos_sin"].shape[1] == 64):
        # aV QKN: the qk store + the newv V^T tiles in one launch (no side-stream fork / join for newv)
        q8 = torch.empty((qkv.shape[0], hq * d), dtype=FP8, device=qkv.device)
        _qkn_ext().qkn(qkv, data["positions"], state["cos_sin"], data["cache_loc"], q8, k_cache.view(-1, hkv * d), v_cache.view(-1, hkv * d),
                       pab[0], pab[1], length, pab[0].shape[2], int(bool(cfg["rope_theta"])), RMS_EPS, data["page_table"], cfg["page_size"],
                       data["seq_lens"], data["cache_seqlens"], (length + 127) // 128 + 1, hq * d + hkv * d)
        gate = qkv[:, hq * d + 2 * hkv * d:]
        scaled = False
        qkn_done = True
        if AV_PDL: pext_pdl = _pa16_pick(window, tokens)[0]; pext_pdl.pa_pdl(1)
    elif fastqk:
        q8 = _qk_store(qkv, data["positions"] if cfg["rope_theta"] else None, state["cos_sin"], k_cache.view(-1, hkv * d),
                       v_cache.view(-1, hkv * d), data["cache_loc"], hq, hkv, d, RMS_EPS,
                       pg=(pab[0].view(FP8), pab[1].view(FP8), data["positions"], length, pab[0].shape[2], 1) if use_e else None)
        gate = qkv[:, hq * d + 2 * hkv * d:]
        scaled = False
    elif cfg["rope_theta"]:
        q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
    else:
        q, k = state["qk_norm"](qkv)
    if not fastqk:
      v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
      gate = qkv[:, hq * d + 2 * hkv * d:]
      scaled = cfg["kv_scale"] != 1.0
      k = k.reshape(tokens, hkv * d)
      if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
      # The pool keeps FP8 rows as bytes; slot 0 is a live row here (SGLang reserves it for padding).
      store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    if kvg and not use_e:
        kq, vq = _kv_gather(k_cache, v_cache, data["page_table"], cfg["page_size"])
    if use_e and not qkn_done:
        # V^T tiles of the new keys straight from the projection, concurrent with the qk store (it writes only K tiles)
        side_stream.wait_event(nv_ev)
        with torch.cuda.stream(side_stream):
            _okc_newv_kernel[((length + 127) // 128 + 1, batch, hkv)](
                qkv, qkv.stride(0), v_cache.view(-1, hkv * d), data["page_table"], data["page_table"].shape[1], cfg["page_size"],
                data["seq_lens"], data["cache_seqlens"], pab[1].view(FP8), pab[1].shape[2], length, hq * d + hkv * d, hkv, d,
                num_warps=4)
        main_stream.wait_stream(side_stream)
    o_ng = None
    if use_e:
        _pdl_armed = qkn_done and AV_PDL
        pext, tpt = _pa16_pick(window, tokens)
        nitems = batch * 2 * ((length + tpt - 1) // tpt)
        nsplit = 2 if 2 * nitems <= 132 else 1
        if window == 0:   # dn: pa auto_split (pa2 PA.auto_split): split long full rows below 3 waves
            if nitems >= 2 * 132:
                nsplit = 1
            else:
                nmax = max(1, min(16, data["page_table"].shape[1] * cfg["page_size"] // 1024))
                nsplit = min(range(1, nmax + 1), key=lambda ns: (-(-nitems * ns // 132) / ns + (0.02 if ns > 1 else 0.0), ns))
        out = torch.empty((tokens, hq, d), dtype=torch.bfloat16, device=q8.device)
        if nsplit > 1:
            opart = torch.empty((nsplit, tokens * hq, d), dtype=torch.float32, device=q8.device)
            lse = torch.empty((nsplit, tokens * hq), dtype=torch.float32, device=q8.device)
        else:
            opart = lse = out
        fng = NVP_FNG and nsplit > 1
        if PE_FUSE and nsplit <= PE_FUSE_MAXSPLIT and tokens <= PE_FUSE_MAX_T and hasattr(pext, "pa_attn2"):
            # pE FUSE: norm-gate in the attention epilogue (nsplit 1) / last split CTA combines + norm-gates (nsplit > 1)
            o_ng = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=q8.device)
            pext.pa_attn2(q8.view(torch.uint8).view(tokens, hq, d), pab[0], pab[1], data["cache_seqlens"], data["cu_seqlens_q"],
                          o_ng, opart, lse, length, nsplit, cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634,
                          window - 1, gate, state["pe_cnt"], RMS_EPS)
            fng = False
        else:
          pext.pa_attn(q8.view(torch.uint8).view(tokens, hq, d), pab[0], pab[1], data["cache_seqlens"], data["cu_seqlens_q"],
                          out, opart, lse, length, nsplit, cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634,
                          -1 if fng else 0, window - 1)
        if _pdl_armed: pext.pa_pdl(0)
        if fng:
            # split combine + per-head RMSNorm + sigmoid gate in one launch (replaces pa4's combine and SGLang's norm-gate)
            o_ng = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=q8.device)
            _pa_ext().pa_combine_ng(opart, lse, gate, o_ng, nsplit, RMS_EPS)
    else:
      out = flash_attn_with_kvcache(
          q=q8.view(tokens, hq, d) if fastqk else q.view(tokens, hq, d).to(FP8),
          k_cache=kq if kvg else k_cache,
          v_cache=vq if kvg else v_cache,
          page_table=None if kvg else data["page_table"],
          cache_seqlens=data["cache_seqlens"],
          cu_seqlens_q=data["cu_seqlens_q"],
          max_seqlen_q=length,
          softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
          causal=True,
          window_size=(window - 1, 0) if window else (-1, -1),
          scheduler_metadata=None if kvg else data["scheduler_metadata"],
          **descale,
      )
    if isinstance(out, tuple):
        out = out[0]
    o = o_ng if o_ng is not None else state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = _pg_co_gemm(o, dense["o"])  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    sp_rstd = None
    if (split_router and SP_S and _sp_ok(state, "attn_boundary", data["stream"], attn_output)
            and state["sp_bnd"]["attn_boundary"][7] == 0 and state["sp_bnd"]["ffn_boundary"][7] == 3
            and state["sp_bnd"]["ffn_boundary"][0]):
        # sP S: no mid-stream store here; the post-FFN boundary recomputes it (input stream + attention branch + rstd)
        _A = state["sp_bnd"]["attn_boundary"]
        ffn_input = torch.empty(attn_output.shape, dtype=torch.bfloat16, device=attn_output.device)
        sp_rstd = torch.empty((attn_output.shape[0],), dtype=torch.float32, device=attn_output.device)
        _sp_bnd_ext().okc_bnd_a(attn_output, data["stream"], ffn_input, sp_rstd, _A[2], _A[3], _A[4], _A[5], _A[6], 0)
        stream = None
        router_input = None
    elif split_router:
        ffn_input, stream = _sp_boundary(state, "attn_boundary", data["stream"], attn_output)
        router_input = None
    else:
        ffn_input, stream, router_input = state["attn_boundary"](
            data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=torch.float32)
    # The router and routing run on a side stream, overlapping the pooler on the main one.
    use_a = (NVP_A and split_router and tokens <= globals().get("NVP_A_MAX_T", NVP_MAX_T)
             and "marlin" not in state["bank"])
    pre = None
    if use_a:
        # nvP A: the router GEMM stays on the main stream (c03); the post-router latency chain (hi/lo add, routing,
        # moe_hist, moe_scatter) runs on the side stream under the pooler GEMM (128 of 132 SMs at T<=1024)
        pg_pid = _PG_RT.get(tokens) if (PG_RT and DN_ROUTE and N_EXPERTS == 256 and TOP_K == 8 and ffn_input.is_contiguous()) else None
        if pg_pid is not None:
            r2p = torch.empty((PG_RT_S, tokens, 2 * N_EXPERTS), dtype=torch.float32, device=ffn_input.device)
            _pg_rt_ext().pg_rt_run(pg_pid, ffn_input, state["router_hl"], r2p)
        else:
            r2 = torch.mm(ffn_input, state["router_hl"].t(), out_dtype=torch.float32)
        pre = _moe_alloc(tokens, ffn_input.device)
        side_stream.wait_stream(main_stream)
        expert_input = _gemm(ffn_input, dense["pooler"])
        with torch.cuda.stream(side_stream):
            if pg_pid is not None:
                topk_weights, topk_ids = _dn_routing_p(r2p, state)
            elif DN_ROUTE and N_EXPERTS == 256 and TOP_K == 8 and r2.stride(1) == 1 and r2.stride(0) % 4 == 0:
                topk_weights, topk_ids = _dn_routing(r2, state)
            else:
                logits = torch.add(r2[:, :N_EXPERTS], r2[:, N_EXPERTS:])
                topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
            _moe_prep(pre, topk_ids, data["local_start"], tokens)
        main_stream.wait_stream(side_stream)
    else:
        if split_router:
            r2 = torch.mm(ffn_input, state["router_hl"].t(), out_dtype=torch.float32)
        if split_router and DN_ROUTE and N_EXPERTS == 256 and TOP_K == 8 and r2.stride(1) == 1 and r2.stride(0) % 4 == 0:
            topk_weights, topk_ids = _dn_routing(r2, state)
        else:
            if split_router:
                logits = torch.add(r2[:, :N_EXPERTS], r2[:, N_EXPERTS:])
            else:
                logits = F.linear(router_input, state["router"])
            topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
        expert_input = _gemm(ffn_input, dense["pooler"])
    # This GPU's experts start at local_start: as SGLang's expert_map on that EP rank.
    # all-reduce: identity
    expert_output = _experts(expert_input, topk_weights, None, state, prenorm=state["pre_expert_norm"], raw_ids=topk_ids,
                             local_start=data["local_start"], pre=pre)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _gemm(expert_output, dense["unpooler"])

    # Post-FFN boundary, with the next layer's pre-attention norm.
    if sp_rstd is not None and ffn_output.is_contiguous() and ffn_output.shape == attn_output.shape:
        _A, _F = state["sp_bnd"]["attn_boundary"], state["sp_bnd"]["ffn_boundary"]
        next_attn_input = torch.empty(ffn_output.shape, dtype=torch.bfloat16, device=ffn_output.device)
        stream = torch.empty(ffn_output.shape, dtype=torch.float32, device=ffn_output.device)
        _sp_bnd_ext().okc_bnd_f(ffn_output, data["stream"], attn_output, sp_rstd, next_attn_input, stream, _F[1], _F[2],
                                _A[3], _A[4], _F[3], _F[4], _F[5], _F[6], 0)
    else:
        if stream is None:
            raise RuntimeError("sP S: post-FFN branch shape mismatch")
        next_attn_input, stream = _sp_boundary(state, "ffn_boundary", stream, ffn_output)
    return next_attn_input, stream, topk_ids
