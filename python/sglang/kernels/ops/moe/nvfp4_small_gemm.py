"""NVFP4 expert GEMM for 8-row routing blocks (see csrc/gemm/nvfp4_small_gemm.cuh)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_jit_cuda_arch,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Rows of a block: the columns of the kernel's one MMA shape.
BLOCK_ROWS = 8
# Warps of a CTA (each takes a part of K) and steps between a load and its use.
_WARPS = 4
_LOADS_AHEAD = 8


@cache_once
def _jit_module(n: int, k: int, warps: int, loads_ahead: int) -> Module:
    args = make_cpp_args(n, k, warps, loads_ahead)
    return load_jit(
        "nvfp4_small_gemm",
        *args,
        cuda_files=["gemm/nvfp4_small_gemm.cuh"],
        cuda_wrappers=[("run", f"nvfp4_small::Nvfp4SmallGemm<{args}>::run")],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


@cache_once
def _is_sm90() -> bool:
    return (
        torch.cuda.is_available()
        and not is_hip_runtime()
        and get_jit_cuda_arch().major == 9
    )


def nvfp4_small_gemm_supported(*sizes: int) -> bool:
    """Whether GEMMs between these sizes (K and N of every weight) can run here."""
    return _is_sm90() and all(
        size % (16 * _WARPS * _LOADS_AHEAD) == 0 for size in sizes
    )


def nvfp4_small_gemm(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    rung: bool = False,
) -> torch.Tensor:
    """``c[row] = a[row // top_k] @ w[expert of the row's block].T`` for the blocks of
    ``BLOCK_ROWS`` rows of a ``moe_align_block_size`` alignment, bf16 with FP32
    accumulation; weights (with placed code bits: ``place_fp4_marlin_words``), scales
    and the ``[padded rows, inactive blocks]`` pair as ``moe_wna16_marlin_gemm(...,
    fp4_placed=True)`` takes them for NVFP4. Rows of other blocks and of inactive
    routes are left as they are.
    """
    _jit_module(c.shape[1], a.shape[1], _WARPS, _LOADS_AHEAD).run(
        a,
        c,
        b_q_weight,
        b_scales,
        global_scale,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        expert_ids.numel(),
        rung,
    )
    return c
