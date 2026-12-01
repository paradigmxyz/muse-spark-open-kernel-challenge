"""SM90 skinny GEMM ``x[m, K] @ w[n, K]^T``, 2 <= m <= 64, bf16: a TMA weight stream, FP32 accumulation."""

from __future__ import annotations

import functools
from typing import Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    cuda_stubs_dir,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)


@functools.lru_cache(maxsize=None)
def _config(m_tile: int, n: int, k: int, sms: int) -> Optional[tuple]:
    """(16-row groups, cluster split-K, ring stages): most CTAs in one wave with >= 6 weight stages
    in flight each, then least split (fitted to H20 sweeps)."""
    best = None
    for rows in (8, 4, 2, 1):
        for split in (1, 2):
            ctas, lines = n // (16 * rows) * split, 8 // rows
            if n % (16 * rows) or k % (64 * lines) or m_tile * lines > 128 or ctas > sms:
                continue
            stages = min(k // (64 * lines) // split, 200 * 1024 // (16400 + 1024 * m_tile // rows))
            if best is None or (ctas * min(stages, 6), -split) > best[0]:
                best = ((ctas * min(stages, 6), -split), (rows, split, max(2, stages)))
    return None if best is None else best[1]


@cache_once
def _jit_module(m_tile, rows, split, stages):
    args = make_cpp_args(m_tile, rows, split, stages, is_arch_support_pdl())
    return load_jit(
        "hopper_skinny_gemm",
        *args,
        cuda_files=["gemm/hopper_skinny_gemm.cuh"],
        cuda_wrappers=[("run", f"sglang::HopperSkinnyGemm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


@functools.lru_cache(maxsize=None)
def _sms(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _plan(x: torch.Tensor, w: torch.Tensor) -> Optional[tuple]:
    m_tile = max(8, 1 << (x.shape[0] - 1).bit_length())
    return (m_tile, *(_config(m_tile, *w.shape, _sms(x.device.index)) or ()))


def skinny_gemm_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dim() == w.dim() == 2
        and 2 <= x.shape[0] <= 64
        and x.dtype == w.dtype == torch.bfloat16
        and w.shape[1] == x.shape[1]
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
        and len(_plan(x, w)) == 4
    )


def skinny_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x @ w.T`` (bf16) where ``skinny_gemm_supported(x, w)``."""
    out = x.new_empty((x.shape[0], w.shape[0]))
    _jit_module(*_plan(x, w)).run(x, w, out)
    return out
