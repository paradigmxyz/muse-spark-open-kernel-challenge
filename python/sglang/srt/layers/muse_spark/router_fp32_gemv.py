"""Opt-in FP32 router GEMV for Muse Spark at <= 8 tokens (decode / speculative verify).

Stock runs the small-batch router as ``F.linear`` on FP32 inputs, which cuBLAS
executes as a TF32 GEMM when TF32 matmuls are allowed (the Muse Spark default).
This kernel keeps true FP32 products and sums: precision is at least that of
stock. Every output is reduced by one program in a fixed order with no atomics,
so the result is deterministic and identical on every rank.
"""

from __future__ import annotations

from functools import cache

import torch

MAX_TOKENS = 8
BLOCK_N = 2
BLOCK_K = 256

# Python-side launches (CUDA-graph capture and eager); read by the opt-in
# /server_info status in moe_probe.internal_state.
STATS = {"calls": 0}


@cache
def _kernel():
    # Lazy import: flag-off serving never imports Triton through this module.
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["M"])
    def router_fp32_gemv(
        X,
        W,
        OUT,
        M,
        stride_xm,
        stride_wn,
        stride_om,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        m = tl.arange(0, BLOCK_M)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(
                X + m[:, None] * stride_xm + k[None, :],
                mask=(m[:, None] < M) & (k[None, :] < K),
                other=0.0,
            )
            w = tl.load(
                W + n[:, None] * stride_wn + k[None, :],
                mask=(n[:, None] < N) & (k[None, :] < K),
                other=0.0,
            )
            # Elementwise FP32 products and a fixed-shape reduction: no TF32 dot.
            acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
        tl.store(
            OUT + m[:, None] * stride_om + n[None, :],
            acc,
            mask=(m[:, None] < M) & (n[None, :] < N),
        )

    return router_fp32_gemv


def eligible(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.float32
        and weight.dtype == torch.float32
        and x.dim() == 2
        and weight.dim() == 2
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == weight.shape[1]
        and x.stride(-1) == 1
        and weight.stride(-1) == 1
        and weight.device == x.device
    )


def router_fp32_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` in FP32 for ``x`` [m <= 8, K] and ``weight`` [N, K]."""
    STATS["calls"] += 1
    m, k = x.shape
    n = weight.shape[0]
    out = torch.empty((m, n), device=x.device, dtype=torch.float32)
    _kernel()[(triton_cdiv(n, BLOCK_N),)](
        x,
        weight,
        out,
        m,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        N=n,
        K=k,
        BLOCK_M=MAX_TOKENS,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return out


def triton_cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b
