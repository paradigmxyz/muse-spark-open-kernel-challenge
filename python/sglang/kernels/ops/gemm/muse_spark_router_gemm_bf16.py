"""Split-K bf16 hi+lo router GEMM for MuseSpark v1.2 decode above router_gemm.MAX_TOKENS.

``out[M, N] fp32 = x[M, K] bf16 @ W[N, K]^T`` with the fp32 router weight carried as the bf16 pair hi + lo
(``lo = W - hi``) and fp32 accumulation: the arithmetic of ``MuseSpark1xRouter.forward_split2`` in one launch that
reads the weight once (csrc/muse_spark/router_gemm_bf16.cuh). The kernel is compiled with
``torch.utils.cpp_extension.load_inline`` the first time a router is packed for it and self-tested against a
float64 reference; any failure leaves the router on the cuBLAS path. Partials and the self-resetting ticket
counters live in one workspace per device, so a launch is CUDA-graph replayable.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MAX_TOKENS = 128
_N_BLOCK = 32  # columns per CTA (4 warps x 8)
_CHUNK = 32  # k elements per packed chunk
_MAX_SPLIT_K = 32

# (MF, U, HALF) per variant id, in the order of ``launch`` in the header; rows per m-block = 8 if HALF else 16 * MF.
_VARIANTS: Tuple[Tuple[int, int, bool], ...] = ((1, 8, True), (1, 4, False), (2, 4, False), (4, 2, False))
# Token cap -> (variant id, split-K). Rows above a variant's m-block run as further m-blocks (gridDim.z). Measured at
# K=8192, N=256 on an H200 (8.6-9.0 us for M <= 32, 14.9 us at M=128, against 10.1-25.9 us for the two-GEMM split
# path) and on an RTX 5090 with the L2 flushed (M=9: 10.3 vs 28.8 us, M=36: 12.4 vs 26.7, M=128: 22.7 vs 26.8); above
# 128 tokens one cuBLAS GEMM over the concatenated hi|lo weight is as fast, so the router keeps that path there.
_CONFIGS: Tuple[Tuple[int, int, int], ...] = ((8, 0, 32), (16, 1, 16), (64, 2, 16), (128, 3, 16))

_module = None
_module_failed = False
_workspaces: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}

_CPP_DECL = "void run(torch::Tensor x, torch::Tensor wp, torch::Tensor part, torch::Tensor out, torch::Tensor counters, int64_t variant, int64_t ksplit, int64_t zb, int64_t chunks);"

_CUDA_WRAPPER = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void run(torch::Tensor x, torch::Tensor wp, torch::Tensor part, torch::Tensor out, torch::Tensor counters,
         int64_t variant, int64_t ksplit, int64_t zb, int64_t chunks) {
  using namespace sglang::muse_spark_router_bf16;
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  const dim3 grid(N / 32, ksplit, zb);
  const bool ok = launch(variant, grid, at::cuda::getCurrentCUDAStream(), reinterpret_cast<const u16*>(x.data_ptr()),
                         M, K, reinterpret_cast<const uint4*>(wp.data_ptr()), part.data_ptr<float>(),
                         out.data_ptr<float>(), counters.data_ptr<int>(), N, chunks);
  TORCH_CHECK(ok, "router_gemm_bf16: unknown variant ", variant);
}
"""


def _rows_per_block(variant: int) -> int:
    mf, _, half = _VARIANTS[variant]
    return 8 if half else 16 * mf


def _config(num_tokens: int) -> Optional[Tuple[int, int]]:
    for cap, variant, ksplit in _CONFIGS:
        if num_tokens <= cap:
            return variant, ksplit
    return None


def _load_module():
    global _module, _module_failed
    if _module is not None or _module_failed:
        return _module
    try:
        from torch.utils.cpp_extension import load_inline

        here = os.path.dirname(os.path.abspath(__file__))
        header = os.path.join(here, os.pardir, os.pardir, "jit", "csrc", "muse_spark", "router_gemm_bf16.cuh")
        with open(header) as f:
            source = f.read()
        major, minor = torch.cuda.get_device_capability()
        _module = load_inline(
            name=f"sglang_muse_spark_router_gemm_bf16_sm{major}{minor}",
            cpp_sources=[_CPP_DECL],
            cuda_sources=[source + _CUDA_WRAPPER],
            functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++17"],
            verbose=False,
        )
    except Exception as ex:  # build tools missing, unsupported arch, ...: the router stays on cuBLAS
        _module_failed = True
        logger.warning("router_gemm_bf16: build failed, keeping the cuBLAS split path: %s", str(ex)[:400])
    return _module


def _workspace(num_experts: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (num_experts, device.index if device.index is not None else -1)
    ws = _workspaces.get(key)
    if ws is None:
        part = torch.empty(_MAX_SPLIT_K * MAX_TOKENS * num_experts, dtype=torch.float32, device=device)
        counters = torch.zeros((num_experts // _N_BLOCK) * (MAX_TOKENS // 8), dtype=torch.int32, device=device)
        ws = (part, counters)
        _workspaces[key] = ws
    return ws


def pack_supported(w: torch.Tensor) -> bool:
    """fp32 router weight ``[N, K]`` (HF linear layout) the kernel can be packed for."""
    if not (w.is_cuda and w.dtype == torch.float32 and w.dim() == 2):
        return False
    n, k = w.shape
    kc = k // _CHUNK
    if n % _N_BLOCK != 0 or k % _CHUNK != 0:
        return False
    for _cap, variant, ksplit in _CONFIGS:
        u = _VARIANTS[variant][1]
        if kc % ksplit != 0 or (kc // ksplit) % u != 0:
            return False
    return torch.cuda.get_device_capability(w.device)[0] >= 8


@torch.no_grad()
def pack(w: torch.Tensor) -> torch.Tensor:
    """fp32 ``[N, K]`` -> bf16 hi + lo pair packed as ``[N/8][2][K/32][8 (g)][4 (tq)][8]`` (one flat tensor).

    A lossless re-layout of the same two bf16 tensors the split path keeps; the k-permutation inside each
    32-wide chunk matches the kernel's A-fragment reads.
    """
    n, k = w.shape
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    pair = torch.stack([hi.view(n // 8, 8, k // _CHUNK, 4, 8), lo.view(n // 8, 8, k // _CHUNK, 4, 8)], dim=1)
    return pair.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1)


def router_gemm_bf16(x: torch.Tensor, packed: torch.Tensor, num_experts: int, out: Optional[torch.Tensor] = None):
    """``x[M, K] bf16 @ W^T`` as fp32 ``[M, N]`` from the packed pair; ``None`` if this M is not covered."""
    module = _load_module()
    cfg = _config(x.shape[0])
    if module is None or cfg is None:
        return None
    variant, ksplit = cfg
    x = x.contiguous()
    num_tokens, k = x.shape
    chunks = (k // _CHUNK) // ksplit
    zb = (num_tokens + _rows_per_block(variant) - 1) // _rows_per_block(variant)
    part, counters = _workspace(num_experts, x.device)
    if out is None:
        out = torch.empty(num_tokens, num_experts, dtype=torch.float32, device=x.device)
    module.run(x, packed, part, out, counters, variant, ksplit, zb, chunks)
    return out


@torch.no_grad()
def pack_and_check(w: torch.Tensor) -> Optional[torch.Tensor]:
    """Pack ``w`` for the kernel and verify every configuration against float64; ``None`` on any failure.

    Runs once per router at weight loading (never inside CUDA-graph capture).
    """
    if not pack_supported(w) or _load_module() is None:
        return None
    try:
        packed = pack(w)
        n, k = w.shape
        gen = torch.Generator(device=w.device).manual_seed(0)
        for m in (1, 8, 9, 16, 17, 36, 64, 65, 128):
            x = torch.randn(m, k, device=w.device, generator=gen).to(torch.bfloat16)
            y = router_gemm_bf16(x, packed, n)
            if y is None:
                return None
            ref = x.double() @ w.double().t()
            err = ((y.double() - ref).norm() / ref.norm()).item()
            if not err < 5e-5:
                raise RuntimeError(f"self-test M={m}: relative error {err:.3e}")
        torch.cuda.synchronize(w.device)
        return packed
    except Exception as ex:
        logger.warning("router_gemm_bf16: disabled for this router: %s", str(ex)[:400])
        return None
