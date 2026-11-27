"""RMS norm bit-identical to ``F.rms_norm`` on CUDA (torch's vectorized kernel's arithmetic and
order), with the row kept in registers instead of read twice."""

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

_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
# torch's vectorized path reads 4-element vectors and requires their alignment.
_VEC = 4
# Row in registers, 1/128 per thread: arbitrary cap of 64 32-bit registers (bf16).
_MAX_ROW_BYTES = 32768


@cache_once
def _jit_rmsnorm_torch_order_module(
    dtype: torch.dtype, hidden_size: int, has_weight: bool
) -> Module:
    args = make_cpp_args(dtype, hidden_size, has_weight, is_arch_support_pdl())
    return load_jit(
        "rmsnorm_torch_order",
        *args,
        cuda_files=["elementwise/rmsnorm_torch_order.cuh"],
        cuda_wrappers=[("run", f"RMSNormTorchOrderKernel<{args}>::run")],
    )


def _aligned(t: torch.Tensor) -> bool:
    return t.data_ptr() % (_VEC * t.element_size()) == 0


def rmsnorm_torch_order_eligible(
    x: torch.Tensor, weight: Optional[torch.Tensor]
) -> bool:
    """Whether torch would run its vectorized kernel, which this one reproduces."""
    hidden_size = x.shape[-1] if x.dim() else 0
    return (
        x.is_cuda
        and not torch.compiler.is_compiling()
        and x.dtype in _DTYPES
        and x.is_contiguous()
        and 0 < hidden_size * x.element_size() <= _MAX_ROW_BYTES
        and hidden_size % _VEC == 0
        and _aligned(x)
        and (
            weight is None
            or (
                weight.dtype == x.dtype
                and weight.shape == (hidden_size,)
                and weight.is_contiguous()
                and weight.device == x.device
                and _aligned(weight)
            )
        )
    )


def rmsnorm_torch_order(
    x: torch.Tensor, weight: Optional[torch.Tensor], eps: float
) -> torch.Tensor:
    """``F.rms_norm(x, (x.shape[-1],), weight, eps)`` bit for bit; check
    ``rmsnorm_torch_order_eligible`` first."""
    hidden_size = x.shape[-1]
    out = torch.empty_like(x)
    module = _jit_rmsnorm_torch_order_module(x.dtype, hidden_size, weight is not None)
    module.run(x.view(-1, hidden_size), weight, out.view(-1, hidden_size), eps)
    return out
