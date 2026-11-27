"""Row-wise BF16 RMSNorm for MuseSpark decode rows on Hopper, in torch's own order (see the .cuh).

``F.rms_norm``'s CUDA kernel for these shapes runs one 128-thread block per row and reads x twice.
This kernel keeps torch's per-thread vectors, its reduction tree and its rounding points, so it is bit
for bit the same norm, and keeps x in registers.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_THREADS = 128
_VEC = 4
_MAX_HIDDEN = 8192


@cache_once
def _jit_module(hidden_size: int) -> Module:
    args = make_cpp_args(hidden_size, is_arch_support_pdl())
    return load_jit(
        "muse_rms_norm_rows",
        *args,
        cuda_files=["muse_spark/rms_norm_rows.cuh"],
        cuda_wrappers=[("run", f"MuseRmsNormRows<{args}>::run")],
    )


@cache
def _is_hopper(device_index: int) -> bool:
    return torch.version.hip is None and torch.cuda.get_device_capability(device_index)[0] == 9


def rms_norm_rows_eligible(x: torch.Tensor, weight: torch.Tensor | None, hidden_size: int) -> bool:
    """Shapes where torch takes its vectorized rms_norm kernel and this kernel matches its layout."""
    return (
        not torch.compiler.is_compiling()
        and weight is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape[0] >= 1
        and x.shape[1] == hidden_size
        and weight.shape == (hidden_size,)
        and hidden_size % (_THREADS * _VEC) == 0
        and hidden_size <= _MAX_HIDDEN
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 8 == 0
        and weight.data_ptr() % 8 == 0
        and x.device == weight.device
        and _is_hopper(x.device.index)
    )


def rms_norm_rows(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    y = torch.empty_like(x)
    _jit_module(x.shape[1]).run(x, weight, y, float(eps))
    return y
