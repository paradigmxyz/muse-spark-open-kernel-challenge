"""Dense bf16 view of a Marlin-packed NVFP4 weight."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_nvfp4_marlin_dequant_module() -> Module:
    return load_jit(
        "nvfp4_marlin_dequant",
        cuda_files=["gemm/nvfp4_marlin_dequant.cuh"],
        cuda_wrappers=[("run", "NvFp4MarlinDequantKernel::run")],
    )


@debug_kernel_api
def nvfp4_marlin_dequant(
    qweight: torch.Tensor, scales: torch.Tensor, out: torch.Tensor
) -> None:
    """Expand one Marlin-packed NVFP4 weight matrix into ``out``.

    ``qweight`` is int32 ``[size_k / 16, 2 * size_n]`` and ``scales`` the processed
    block scales ``[size_k / 16, size_n]`` (any 1-byte dtype), both as
    ``prepare_moe_nvfp4_layer_for_marlin`` leaves one expert. ``out`` is bf16
    ``[size_n, size_k]`` and receives ``e2m1 * block_scale``: the operand
    ``moe_wna16_marlin_gemm`` multiplies with, without that kernel's 2^-119
    exponent bias, so the matching global scale is ``global_scale * 2^-119``.
    """
    _jit_nvfp4_marlin_dequant_module().run(qweight, scales.view(torch.uint8), out)
