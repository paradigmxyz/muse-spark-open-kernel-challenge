"""Muse Spark fp32 router logits for decode / verify batches (T <= 32) on Hopper: reads the checkpoint's
``[experts, hidden]`` fp32 weight and computes every product and sum in fp32 in a fixed order."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 32
_SPLIT_K = 16
_WARPS = 16
_ROWS_PER_WARP = 2
_EXPERTS_PER_BLOCK = _WARPS * _ROWS_PER_WARP
_TOKEN_GROUP = 16

_workspaces: Dict[tuple, torch.Tensor] = {}


@cache_once
def _jit_module(hidden_size: int, num_experts: int) -> Module:
    args = make_cpp_args(
        MAX_TOKENS,
        hidden_size,
        num_experts,
        _SPLIT_K,
        _WARPS,
        _ROWS_PER_WARP,
        _TOKEN_GROUP,
        is_arch_support_pdl(),
    )
    return load_jit(
        "muse_spark_router_fp32",
        *args,
        cuda_files=["muse_spark/router_fp32.cuh"],
        cuda_wrappers=[("run", f"MuseSparkRouterFp32<{args}>::run")],
    )


def _workspace(num_experts: int, device: torch.device) -> torch.Tensor:
    key = (num_experts, device)
    ws = _workspaces.get(key)
    if ws is None:
        ws = torch.zeros(
            _SPLIT_K * MAX_TOKENS * num_experts + num_experts // _EXPERTS_PER_BLOCK,
            dtype=torch.float32,
            device=device,
        )
        _workspaces[key] = ws
    return ws


def router_fp32_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and torch.cuda.get_device_capability(x.device)[0] == 9
        and x.dtype == torch.float32
        and w.dtype == torch.float32
        and x.dim() == 2
        and w.dim() == 2
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == w.shape[1]
        and w.shape[1] % (_SPLIT_K * 128) == 0
        and w.shape[0] % _EXPERTS_PER_BLOCK == 0
        and x.is_contiguous()
        and w.is_contiguous()
    )


def prepare(hidden_size: int, num_experts: int, device: torch.device) -> None:
    """Build the kernel and its workspace at load, outside CUDA-graph capture."""
    _jit_module(hidden_size, num_experts)
    _workspace(num_experts, device)


def router_fp32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x @ w.T`` for fp32 ``x: [T, K]`` (T <= MAX_TOKENS) and ``w: [E, K]``."""
    assert router_fp32_supported(x, w)
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    _jit_module(w.shape[1], w.shape[0]).run(x, w, out, _workspace(w.shape[0], x.device))
    return out
