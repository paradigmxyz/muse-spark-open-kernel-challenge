"""Skinny fp32 router GEMM for MuseSpark v1.2 decode; torch.mm above MAX_TOKENS."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 8
# Token buckets and their column tiles. The 32-token bucket takes 32-column tiles so its
_BUCKETS = ((8, 64), (32, 32))
KERNEL_MAX_TOKENS = _BUCKETS[-1][0]
# Swept 16/32/64 on B300 at T=8, K=8192, N=256: 11.3 / 6.8 / 10.0 us.
_SPLIT_K = 32
_THREADS = 256

_workspaces: Dict[tuple, torch.Tensor] = {}


@cache_once
def _jit_module(max_tokens: int, n_tile: int, hidden_size: int) -> Module:
    args = make_cpp_args(
        max_tokens, hidden_size, _SPLIT_K, n_tile, _THREADS, is_arch_support_pdl()
    )
    return load_jit(
        "muse_spark_router_gemm",
        *args,
        cuda_files=["muse_spark/router_gemm.cuh"],
        cuda_wrappers=[("run", f"MuseSparkRouterGemm<{args}>::run")],
    )


def _max_tokens_bucket(num_tokens: int) -> tuple:
    for cap, n_tile in _BUCKETS:
        if num_tokens <= cap:
            return cap, n_tile
    raise ValueError(num_tokens)


def _workspace(
    max_tokens: int, n_tile: int, num_experts: int, device: torch.device
) -> torch.Tensor:
    key = (max_tokens, num_experts, device)
    ws = _workspaces.get(key)
    if ws is None:
        n_tiles = num_experts // n_tile
        ws = torch.zeros(
            _SPLIT_K * max_tokens * num_experts + n_tiles,
            dtype=torch.float32,
            device=device,
        )
        _workspaces[key] = ws
    return ws


def router_gemm_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16)
        and w.dtype == torch.float32
        and x.dim() == 2
        and 1 <= x.shape[0] <= KERNEL_MAX_TOKENS
        and all(
            w.shape[0] % (_SPLIT_K * _THREADS // (n_tile // 4)) == 0
            and w.shape[1] % n_tile == 0
            for _, n_tile in _BUCKETS
        )
        and w.is_contiguous()
        # 16-byte vector loads of x (a contiguous copy keeps the row stride a multiple of 16)
        and x.data_ptr() % 16 == 0
    )


TF32_NONE, TF32_TRUNCATE, TF32_NEAREST, TF32_NEAREST_EVEN = 0, 1, 2, 3
# x to BF16 and w to a BF16 hi + lo pair: the operands of the BF16 split router.
BF16_SPLIT2 = 4


def router_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    tf32_mode: int = TF32_NONE,
) -> torch.Tensor:
    """``x @ w`` for fp32 or bf16 ``x: [T, K]`` (T <= KERNEL_MAX_TOKENS) and fp32 ``w: [K, N]``."""
    assert router_gemm_supported(x, w)
    x = x.contiguous()
    num_tokens, _ = x.shape
    num_experts = w.shape[1]
    if out is None:
        out = torch.empty(num_tokens, num_experts, dtype=torch.float32, device=x.device)
    assert out.is_contiguous() and out.data_ptr() % 16 == 0  # float4 stores
    max_tokens, n_tile = _max_tokens_bucket(num_tokens)
    _jit_module(max_tokens, n_tile, w.shape[0]).run(
        x, w, out, _workspace(max_tokens, n_tile, num_experts, x.device), tf32_mode, 0
    )
    return out
