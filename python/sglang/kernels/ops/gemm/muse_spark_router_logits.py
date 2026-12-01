"""Single-launch FP32 Muse Spark router logits ``x[T, K] @ w[E, K]^T`` for decode/verify, one CTA
per two experts over all of K. ``rounding`` matches the replaced GEMMs' weight precision: ``"tf32"``
(round half away from zero, as cuBLAS; FP32 ``x`` alike), ``"split2"`` (``bf16(w) + bf16(w -
bf16(w))``, BF16 ``x``) or ``"fp32"``; products are exact, only summation order differs.
"""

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

# H20, 62 cold 8 MB weights: 7.4 us vs 13.5 (cuBLAS TF32 GEMM + reduce) at 8 tokens, 12.9 vs 14.4
# (hi/lo BF16 GEMMs + add) at 16; no faster from 24 tokens.
MAX_TOKENS = 16
ROUNDINGS = {"fp32": 0, "tf32": 1, "split2": 2}
_EXPERTS_PER_CTA = 2
_THREADS = 256
_TOKEN_CHUNK = 8


@cache_once
def _jit_module(
    bf16_input: bool, hidden: int, experts: int, threads: int, chunk: int, rounding: int
) -> Module:
    args = make_cpp_args(
        bf16_input, hidden, experts, threads, chunk, rounding, is_arch_support_pdl()
    )
    return load_jit(
        "muse_spark_router_logits",
        *args,
        cuda_files=["muse_spark/router_logits.cuh"],
        cuda_wrappers=[("run", f"muse_spark_router_logits<{args}>")],
    )


def router_logits_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.dim() == 2
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.stride(1) == 1
        and x.stride(0) % 4 == 0
        and x.data_ptr() % (4 * x.element_size()) == 0
        and w.dtype == torch.float32
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
        and w.shape[1] == x.shape[1]
        and w.shape[1] % (_THREADS * 4) == 0
        and w.shape[0] % _EXPERTS_PER_CTA == 0
    )


def router_logits(
    x: torch.Tensor,
    w: torch.Tensor,
    rounding: str,
    *,
    experts_per_cta: int = _EXPERTS_PER_CTA,
    threads: int = _THREADS,
) -> torch.Tensor:
    """FP32 ``x @ w.T`` with the operands rounded as ``rounding`` (see the module docstring)."""
    assert router_logits_supported(x, w)
    assert (rounding == "split2") == (x.dtype == torch.bfloat16)
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    module = _jit_module(
        x.dtype == torch.bfloat16,
        w.shape[1],
        experts_per_cta,
        threads,
        _TOKEN_CHUNK,
        ROUNDINGS[rounding],
    )
    module.run(x, w, out)
    return out
