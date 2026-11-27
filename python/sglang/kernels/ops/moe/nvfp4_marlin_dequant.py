from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_nvfp4_marlin_dequant_module() -> Module:
    return load_jit(
        "nvfp4_marlin_dequant_bf16",
        cuda_files=["gemm/marlin_moe/nvfp4_dequant_bf16.cuh"],
        cuda_wrappers=[("run", "Nvfp4MarlinDequantBf16::run")],
    )


def nvfp4_marlin_dequant_bf16(
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    out: torch.Tensor,
    expert_id: int,
) -> torch.Tensor:
    """Expand one expert of a Marlin-packed NVFP4 MoE weight into ``out`` as bf16.

    ``b_q_weight`` ([experts, K / 16, 2 * N] int32) and ``b_scales`` ([experts,
    K / 16, N], one byte per block scale) are the tensors
    ``prepare_moe_nvfp4_layer_for_marlin`` produces and ``moe_wna16_marlin_gemm``
    consumes. ``out`` ([N, K] bf16) receives, for expert ``expert_id``, the operand
    the Marlin kernel multiplies by: each e2m1 weight times its fp8 block scale,
    dequantized by Marlin's own routines and therefore bit-identical to it. The
    values carry Marlin's 2^-119 factor, which the processed global scale
    (``w*_weight_scale_2``) removes when it is applied to the bf16 GEMM result::

        y = torch.nn.functional.linear(x, out).mul_(global_scale[expert_id])

    This turns a Marlin expert into a plain dense operand for batches large enough
    that one expansion plus a cuBLAS GEMM beats repeated Marlin passes.
    """
    _jit_nvfp4_marlin_dequant_module().run(b_q_weight, b_scales, out, expert_id)
    return out
