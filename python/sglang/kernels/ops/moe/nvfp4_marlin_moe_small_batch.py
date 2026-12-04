"""Small-batch NVFP4 MoE over Marlin-packed experts, for decode and verify steps.

Reads the weights ``prepare_moe_nvfp4_layer_for_marlin`` prepares and rounds as the
Marlin MoE path does, so it can stand in for Marlin's GEMM1 + SiLU-and-mul + GEMM2
when few tokens reach each expert. The CUDA source is built on first use with
``torch.utils.cpp_extension`` (cached under ``TORCH_EXTENSIONS_DIR``).
"""

from __future__ import annotations

import functools
import os

import torch

# Measured on H200 against Marlin; re-tune when either kernel changes.
MAX_TOKENS = 256
_BLOCK_TOKENS_16_FROM = 65


@functools.cache
def _load_ext():
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    src = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../jit/csrc/moe/nvfp4_marlin_moe_small_batch.cu",
    )
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    return load_extension_with_recovery(
        name=f"nvfp4_marlin_moe_small_batch_sm{arch}",
        sources=[src],
        extra_cuda_cflags=["-O3", "-gencode", f"arch=compute_{arch},code=sm_{arch}"],
        extra_cflags=["-O3"],
    )


def is_supported(
    hidden_size: int, intermediate_size: int, dtype: torch.dtype, group_size: int
) -> bool:
    """Whether the kernel covers this expert shape on the current device."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    return (
        dtype == torch.bfloat16
        and group_size == 16
        and hidden_size % 1024 == 0
        and intermediate_size % 1024 == 0
    )


def prepare() -> None:
    """Build the kernel and size its grids ahead of the first forward and of CUDA graph capture."""
    _load_ext().warmup()


def nvfp4_marlin_moe_small_batch(
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    intermediate_size: int,
) -> torch.Tensor:
    """Per-slot expert outputs ``[tokens, top_k, hidden]``, like ``moe_wna16_marlin_gemm``.

    ``local_topk_ids`` holds local expert ids, ``-1`` for experts on other ranks;
    those slots are left unwritten, as Marlin leaves them.
    """
    num_tokens, hidden_size = hidden_states.shape
    out = hidden_states.new_empty((num_tokens, local_topk_ids.shape[1], hidden_size))
    _load_ext().nvfp4_marlin_moe_small_batch(
        hidden_states,
        local_topk_ids,
        w13,
        w13_scale,
        w13_global_scale,
        w2,
        w2_scale,
        w2_global_scale,
        out,
        w13.shape[0],
        intermediate_size,
        16 if num_tokens >= _BLOCK_TOKENS_16_FROM else 8,
    )
    return out


def dequant_bf16(
    w: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    size_k: int,
    size_n: int,
    n_start: int,
) -> None:
    """Rows ``[n_start, n_start + out.shape[1])`` of Marlin-packed NVFP4 experts (``size_n`` x
    ``size_k`` each) as row-major BF16 ``out[e, n - n_start, k]``: the values Marlin's MMAs
    consume, times 2^64 (exact) so that a BF16 GEMM over them stays clear of FP32 subnormals.
    """
    _load_ext().dequant_bf16(w, w_scale, out, size_k, size_n, n_start)
