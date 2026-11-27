from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_nvfp4_marlin_dequant_module() -> Module:
    return load_jit(
        "nvfp4_marlin_dequant",
        cuda_files=["gemm/marlin/nvfp4_marlin_dequant.cuh"],
        cuda_wrappers=[("nvfp4_marlin_dequant", "nvfp4_marlin_dequant")],
    )


def nvfp4_marlin_dequant(
    qweight: torch.Tensor, scales: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Expand Marlin-packed NVFP4 expert weights to BF16 ``[E, N, K]``.

    ``qweight`` is ``[E, K / 16, 2 * N]`` int32 from ``gptq_marlin_repack`` and
    ``scales`` is ``[E, K / 16, N]`` from ``nvfp4_marlin_process_scales``. Each
    value equals the operand Marlin's BF16 kernel multiplies, times 2^119, so
    ``out * nvfp4_marlin_restore_global_scale(global_scale)`` is Marlin's weight.
    """
    if out is None:
        num_experts, k_tiles, packed_n = qweight.shape
        out = torch.empty(
            (num_experts, packed_n // 2, k_tiles * 16),
            dtype=torch.bfloat16,
            device=qweight.device,
        )
    _jit_nvfp4_marlin_dequant_module().nvfp4_marlin_dequant(out, qweight, scales)
    return out
