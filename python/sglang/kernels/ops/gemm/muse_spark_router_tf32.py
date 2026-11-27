"""MuseSpark decode router logits in one launch, bitwise equal to cuBLAS's split-K TF32 GEMM on SM90."""
from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.jit.utils.arch import is_sm90
from sglang.kernels.ops.gemm.muse_spark_router_gemm import MAX_TOKENS
from sglang.kernels.ops.gemm.muse_spark_small_gemm import vector_aligned
if TYPE_CHECKING:
    from tvm_ffi.module import Module
_CUBLAS_SLICES = {(8192, 256): ((3, 32), (8, 64))}
_CLUSTER = 8
@cache_once
def _jit_module(hidden: int, slices: int) -> Module:
    args = make_cpp_args(hidden, slices, _CLUSTER, is_arch_support_pdl())
    return load_jit(
        "muse_spark_router_tf32",
        *args,
        cuda_files=["muse_spark/router_tf32.cuh"],
        cuda_wrappers=[("run", f"MuseSparkRouterTf32<{args}>::run")],
    )
def router_tf32_eligible(x: torch.Tensor, w: torch.Tensor) -> bool:
    """True when ``F.linear(x, w)`` would run as the cuBLAS split-K TF32 GEMM this kernel reproduces."""
    return (
        x.is_cuda
        and x.dtype == torch.float32
        and w.dtype == torch.float32
        and x.dim() == 2
        and 2 <= x.shape[0] <= MAX_TOKENS
        and torch.get_float32_matmul_precision() != "highest"
        and (w.shape[1], w.shape[0]) in _CUBLAS_SLICES
        and x.shape[1] == w.shape[1]
        and x.device == w.device
        and x.is_contiguous()
        and w.is_contiguous()
        and vector_aligned(x, w)
        and is_sm90()
    )
def router_tf32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``F.linear(x, w)`` for fp32 ``x: [T, K]`` (T <= 8) and ``w: [E, K]``, as a contiguous ``[T, E]``."""
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    slices = next(
        s for t, s in _CUBLAS_SLICES[(w.shape[1], w.shape[0])] if x.shape[0] <= t
    )
    _jit_module(w.shape[1], slices).run(x, w, out)
    return out
