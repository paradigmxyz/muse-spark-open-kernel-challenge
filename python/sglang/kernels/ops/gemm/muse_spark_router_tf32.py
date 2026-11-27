"""Decode-sized fp32 router logits on Hopper, with cuBLAS's TF32 numerics (CUDA JIT)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MIN_TOKENS, MAX_TOKENS = 2, 8
# CTAs per cluster along K, warps per CTA; swept on H200 at K = 8192, N = 256.
_SPLIT = 8
_WARPS = 16


@cache_once
def _jit_module(hidden_size: int) -> Module:
    args = make_cpp_args(hidden_size, _SPLIT, _WARPS, is_arch_support_pdl())
    return load_jit(
        "muse_spark_router_tf32",
        *args,
        cuda_files=["muse_spark/router_tf32.cuh"],
        cuda_wrappers=[("run", f"MuseSparkRouterTf32<{args}>::run")],
    )


@functools.lru_cache(maxsize=None)
def _is_sm90(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (9, 0)


def router_tf32_eligible(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Inputs F.linear runs as a cuBLAS TF32 GEMM: fp32, 2..8 rows, TF32 allowed, SM90.

    A single row stays on cuBLAS, which runs it as an fp32 GEMV.
    """
    return (
        x.is_cuda
        and torch.backends.cuda.matmul.allow_tf32
        and x.dtype == torch.float32
        and w.dtype == torch.float32
        and x.dim() == 2
        and MIN_TOKENS <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == w.shape[1]
        and x.shape[1] % (_SPLIT * _WARPS * 32) == 0
        and w.shape[0] % 16 == 0
        and x.stride(1) == 1
        and x.stride(0) % 4 == 0
        and x.data_ptr() % 16 == 0
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
        and x.device == w.device
        and _is_sm90(x.device.index)
    )


def router_tf32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x @ w.T`` for fp32 ``x: [T, K]`` (2 <= T <= 8) and ``w: [N, K]``."""
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    _jit_module(x.shape[1]).run(x, w, out)
    return out
