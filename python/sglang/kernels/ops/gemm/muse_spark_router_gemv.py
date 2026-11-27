"""Decode-sized fp32 router GEMV for MuseSpark on SM90: ``x[T, K] @ w[N, K].T``.

Up to ``MAX_TOKENS`` rows the router's product is bound by reading its fp32 weight
once, and the general fp32 GEMM spends several times that. The kernel
(``csrc/muse_spark/router_gemv.cuh``) reads the weight in the linear layout the
checkpoint is stored in, so nothing is repacked or stored twice.

The result is a correctly ordered fp32 sum of fp32 FMAs: it differs from the
general GEMM only in summation order (about 3e-7 relative on the logits), and it
is deterministic, so every rank computes the same logits from the same input.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, Optional, Tuple, Union

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

MAX_TOKENS = 8
# K chunks, weight rows per CTA, 16-byte columns per thread. For K = 8192, N = 256:
# 64 threads per CTA and 8 x 64 CTAs. Measured on an SM90 GPU at T = 8 under CUDA graph
# replay with cold caches: 9 us against 22 us for the general GEMM; the neighbouring
# layouts (rows 8 or 16, columns 1 to 4, 4 or 16 chunks) are within 1 us of it.
_SPLIT_K = 8
_ROWS = 4
_COLS = 4
# A mismatch against the general GEMM beyond this (relative to the largest logit)
# disables the kernel; summation order alone moves the logits by about 1e-6 of it.
_SELF_CHECK_TOL = 1e-4

# Per router weight: the partials and counters of its launches, or False when unusable.
_workspaces: Dict[Tuple[int, int], Union[torch.Tensor, bool]] = {}
_disabled = False


@cache_once
def _jit_module(
    max_tokens: int, hidden_size: int, split_k: int, rows: int, cols: int
) -> Module:
    args = make_cpp_args(
        max_tokens, hidden_size, split_k, rows, cols, is_arch_support_pdl()
    )
    return load_jit(
        "muse_spark_router_gemv",
        *args,
        cuda_files=["muse_spark/router_gemv.cuh"],
        cuda_wrappers=[("run", f"MuseSparkRouterGemv<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def router_gemv_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    """fp32 ``x: [T <= MAX_TOKENS, K]``, ``w: [N, K]``, 16-byte aligned, SM90."""
    if not (x.is_cuda and w.is_cuda and x.device == w.device):
        return False
    if x.dtype != torch.float32 or w.dtype != torch.float32:
        return False
    if x.dim() != 2 or w.dim() != 2 or x.shape[1] != w.shape[1]:
        return False
    hidden = w.shape[1]
    threads = hidden // (_SPLIT_K * _COLS * 4)
    return (
        1 <= x.shape[0] <= MAX_TOKENS
        and hidden % (_SPLIT_K * _COLS * 128) == 0
        and MAX_TOKENS * _ROWS <= threads <= 1024
        and w.shape[0] % _ROWS == 0
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def router_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    workspace: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``x @ w.T`` for fp32 ``x: [T, K]`` (T <= MAX_TOKENS) and ``w: [N, K]``.

    ``workspace`` is :func:`router_gemv_workspace` of ``w``; launches that share one
    must not overlap.
    """
    if out is None:
        out = torch.empty(
            (x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device
        )
    _jit_module(MAX_TOKENS, w.shape[1], _SPLIT_K, _ROWS, _COLS).run(
        x, w, out, workspace
    )
    return out


def router_gemv_workspace(w: torch.Tensor) -> torch.Tensor:
    """Zeroed partials and counters for one router; launches leave the counters zero."""
    num_experts = w.shape[0]
    return torch.zeros(
        _SPLIT_K * MAX_TOKENS * num_experts + num_experts // _ROWS,
        dtype=torch.float32,
        device=w.device,
    )


def _prepare(w: torch.Tensor) -> Union[torch.Tensor, bool]:
    """Compile, then check the kernel against the general GEMM on this weight."""
    global _disabled
    try:
        workspace = router_gemv_workspace(w)
        # A fixed pattern, not a random draw: the device generator is the server's.
        x = torch.arange(MAX_TOKENS * w.shape[1], dtype=torch.float32, device=w.device)
        x = x.mul_(0.7).sin_().view(MAX_TOKENS, w.shape[1])
        for tokens in (1, MAX_TOKENS):
            got = router_gemv(x[:tokens], w, workspace)
            want = torch.nn.functional.linear(x[:tokens], w)
            bound = _SELF_CHECK_TOL * float(want.abs().max())
            if not bool(torch.isfinite(want).all()):
                return False  # nothing to compare against; leave this weight alone
            if not float((got - want).abs().max()) <= bound:
                raise RuntimeError("result differs from the general GEMM")
        return workspace
    except (
        Exception
    ) as e:  # JIT or runtime failure: every router keeps the general GEMM
        _disabled = True
        logger.warning("MuseSpark router GEMV disabled (%s); using the general GEMM", e)
        return False


def router_gemv_or_none(x: torch.Tensor, w: torch.Tensor) -> Optional[torch.Tensor]:
    """``x @ w.T`` through the GEMV where it applies, else None (the caller's GEMM).

    The first eligible call for a weight compiles and self-checks the kernel; that
    is never done while a CUDA graph is being captured, where the answer is None
    until an eager call (the capture warmups) has prepared the weight.
    """
    if _disabled or not router_gemv_supported(x, w):
        return None
    key = (w.data_ptr(), w._version)
    workspace = _workspaces.get(key)
    if workspace is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        workspace = _workspaces[key] = _prepare(w)
    if workspace is False:
        return None
    return router_gemv(x, w, workspace)
