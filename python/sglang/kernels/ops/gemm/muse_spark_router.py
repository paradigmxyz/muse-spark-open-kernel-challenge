"""Muse Spark router logits on Hopper: one pass over the FP32 weight split into BF16 high and low halves.

``x @ (hi + lo).T`` for bf16 ``x: [T, K]`` and fp32 ``w: [N, K]`` (the router weight as stored), where
``hi = w.to(bf16)`` and ``lo = (w - hi.float()).to(bf16)`` are formed in registers; FP32 accumulation,
partial sums added in a fixed order (``gemm/muse_spark_router.cuh``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# (largest batch, token tile, warps along the experts). Each bucket launches 128 CTAs, one wave of
# 8-CTA clusters on an H200's 132 SMs; not tuned on hardware yet.
TILE_BUCKETS = ((16, 16, 1), (32, 32, 1), (64, 64, 1), (128, 64, 2), (256, 64, 4))
MAX_TOKENS = TILE_BUCKETS[-1][0]


@cache_once
def _jit_module(
    token_tile: int, warps_n: int, hidden_size: int, num_experts: int
) -> Module:
    args = make_cpp_args(token_tile, warps_n, hidden_size, num_experts)
    return load_jit(
        "muse_spark_router_split_bf16",
        *args,
        cuda_files=["gemm/muse_spark_router.cuh"],
        cuda_wrappers=[("run", f"MuseSparkRouterSplitBf16Gemm<{args}>::run")],
    )


def _tile(num_tokens: int) -> tuple[int, int, int]:
    return next(tile for tile in TILE_BUCKETS if num_tokens <= tile[0])


def tile_bucket(num_tokens: int) -> int:
    """The largest batch of the kernel build that runs ``num_tokens`` (1 <= num_tokens <= MAX_TOKENS)."""
    return _tile(num_tokens)[0]


def muse_spark_router_split_bf16_gemm(
    x: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``x @ (hi + lo).T``: ``x`` bf16 [T, K] contiguous, 1 <= T <= MAX_TOKENS; ``w`` fp32 [N, K] contiguous.

    Returns fp32 [T, N]. Needs compute capability 9.0 (8-CTA clusters); K must be a multiple of 512.
    """
    if out is None:
        out = torch.empty(
            (x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device
        )
    _, token_tile, warps_n = _tile(x.shape[0])
    _jit_module(token_tile, warps_n, w.shape[1], w.shape[0]).run(x, w, out)
    return out
