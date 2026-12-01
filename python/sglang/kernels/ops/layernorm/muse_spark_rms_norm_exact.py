"""RMSNorm over [..., 4096] bf16, bitwise-identical to ``F.rms_norm(x, (4096,), weight, eps)``.

The CUDA kernel reproduces the reduction tree of torch's ``vectorized_layer_norm_kernel`` and
launches as a PDL secondary, so its weight load overlaps the producer's tail. Calls outside the
verified configuration are left to the caller, which falls back to ``F.rms_norm``.
"""

from __future__ import annotations

from functools import cache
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

HIDDEN_SIZE = 4096
_ALIGN = 16


@cache_once
def _jit_module() -> Module:
    args = make_cpp_args(HIDDEN_SIZE, is_arch_support_pdl())
    return load_jit(
        "muse_spark_rms_norm_exact",
        *args,
        cuda_files=["muse_spark/rms_norm_exact.cuh"],
        cuda_wrappers=[
            ("muse_spark_rms_norm_exact", f"muse_spark_rms_norm_exact<{args}>")
        ],
    )


@cache
def _is_sm90(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (9, 0)


def rms_norm_exact_supported(
    x: torch.Tensor, weight: Optional[torch.Tensor], hidden_size: int
) -> bool:
    """True when the kernel reproduces torch's vectorized path for this call."""
    return (
        hidden_size == HIDDEN_SIZE
        and weight is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.dim() >= 2
        and x.shape[-1] == HIDDEN_SIZE
        and x.numel() > 0
        and x.is_contiguous()
        and weight.is_cuda
        and weight.dim() == 1
        and weight.shape[0] == HIDDEN_SIZE
        and weight.is_contiguous()
        and x.data_ptr() % _ALIGN == 0
        and weight.data_ptr() % _ALIGN == 0
        and _is_sm90(x.device.index)
    )


def rms_norm_exact(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    out = torch.empty_like(x)
    _jit_module().muse_spark_rms_norm_exact(
        x.view(-1, HIDDEN_SIZE), weight, out.view(-1, HIDDEN_SIZE), float(eps)
    )
    return out
