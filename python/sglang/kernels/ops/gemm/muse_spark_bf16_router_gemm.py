"""Exact FP32 MuseSpark router logits for decode-sized batches on Hopper, from BF16
activations read directly; numerics in csrc/muse_spark/bf16_router_gemm.cuh."""

from __future__ import annotations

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

# H200, K = 8192, E = 256: beats cuBLAS (TF32, or the BF16 hi+lo split above 8 tokens)
# up to here; at 48+ tokens the FP32 FMA loop is slower than the split's tensor cores.
MAX_TOKENS = 32
# One CTA owns 16 experts x 1024 k; a cluster of up to 8 CTAs (the portable limit) spans K.
_EXPERTS_PER_CTA = 16
_K_PER_CTA = 1024
_MAX_SPLIT_K = 8


def _experts_per_cta(num_experts: int) -> int:
    # A short weight (one TP rank's rows of the router) stays spread over the SMs.
    return 4 if num_experts <= 64 else _EXPERTS_PER_CTA


@cache_once
def _jit_module(hidden_size: int, experts_per_cta: int) -> Module:
    args = make_cpp_args(
        hidden_size, MAX_TOKENS, experts_per_cta, is_arch_support_pdl()
    )
    return load_jit(
        "muse_spark_bf16_router_gemm",
        *args,
        cuda_files=["muse_spark/bf16_router_gemm.cuh"],
        cuda_wrappers=[("run", f"MuseSparkRouterGemm<{args}>::run")],
    )


def router_gemm_rows_supported(num_experts: int) -> bool:
    return num_experts % _experts_per_cta(num_experts) == 0


def router_gemm_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    k = w.shape[-1]
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and w.dtype == torch.float32
        and x.dim() == 2
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == k
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and k % _K_PER_CTA == 0
        and k <= _K_PER_CTA * _MAX_SPLIT_K
        and router_gemm_rows_supported(w.shape[0])
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
    )


def router_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x.float() @ w.T`` for bf16 ``x: [T, K]`` and fp32 ``w: [E, K]``; SM90+ only."""
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    _jit_module(w.shape[1], _experts_per_cta(w.shape[0])).run(x, w, out)
    return out
