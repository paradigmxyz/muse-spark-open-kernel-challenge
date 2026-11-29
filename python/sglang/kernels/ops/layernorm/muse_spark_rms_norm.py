"""bf16 RMSNorm bit-identical to torch's fused CUDA ``F.rms_norm``, with faster loads.

Torch's ``vectorized_layer_norm_kernel`` is latency bound at decode sizes (one dependent
load per chunk, then a second read of the row); this op repeats its arithmetic with all
loads up front, wherever ``can_use_rms_norm_torch_order`` holds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# torch's kernel: 128 threads x 4-element chunks per row (layer_norm_kernel.cu).
_ROW_GRANULE = 512
# Register budget: x and the weight for 16 chunks per thread at H 8192.
_MAX_HIDDEN = 8192
# torch's vectorized path needs vec_size * sizeof(bf16) alignment on every pointer.
_ALIGN_BYTES = 8
# Measured on H100 after a GEMM: faster up to here at H 4096 and 8192, not always above.
_MAX_ROWS = 1536
_CUDA_FILE = "muse_spark/rms_norm_torch_order.cuh"


def can_use_rms_norm_torch_order(
    x: torch.Tensor, weight: Optional[torch.Tensor]
) -> bool:
    """Whether ``F.rms_norm(x, (H,), weight, eps)`` runs the kernel this op reproduces,
    at a row count where this op is faster."""
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape[0] <= _MAX_ROWS
        and x.shape[1] % _ROW_GRANULE == 0
        and x.shape[1] <= _MAX_HIDDEN
        and x.is_contiguous()
        and x.data_ptr() % _ALIGN_BYTES == 0
    ):
        return False
    if weight is not None and not (
        weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.data_ptr() % _ALIGN_BYTES == 0
    ):
        return False
    # No autograd: the op has no backward.
    return not torch.is_grad_enabled() or not (
        x.requires_grad or (weight is not None and weight.requires_grad)
    )


@cache_once
def _jit_module(hidden_size: int, has_weight: bool) -> Module:
    if hidden_size % _ROW_GRANULE or not 0 < hidden_size <= _MAX_HIDDEN:
        raise RuntimeError(
            f"rms_norm_torch_order: hidden_size={hidden_size} must be a multiple of "
            f"{_ROW_GRANULE} and at most {_MAX_HIDDEN}"
        )
    args = make_cpp_args(hidden_size, has_weight, is_arch_support_pdl())
    return load_jit(
        "muse_spark_rms_norm_torch_order",
        *args,
        cuda_files=[_CUDA_FILE],
        cuda_wrappers=[
            ("rms_norm_torch_order", f"MuseSparkRMSNormTorchOrder<{args}>::run")
        ],
    )


def rms_norm_torch_order(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``F.rms_norm(x, (H,), weight, eps)`` bit for bit where `can_use_rms_norm_torch_order`
    holds; the C++ launcher rejects other shapes, dtypes and misaligned pointers."""
    if out is None:
        out = torch.empty_like(x)
    module = _jit_module(x.shape[-1], weight is not None)
    module.rms_norm_torch_order(x, weight, out, eps)
    return out
