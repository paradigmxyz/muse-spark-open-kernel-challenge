"""NVFP4 expert GEMM on Hopper warpgroup MMAs (see csrc/gemm/hopper_nvfp4_wide_staged_gemm.cuh)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_activation_cuda_cflags,
    get_jit_cuda_arch,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Rows of a block: the columns of one warpgroup MMA. A block with fewer rows runs a narrower MMA,
# down to NARROWEST_ROWS.
BLOCK_ROWS = 128
NARROWEST_ROWS = 16
# Rows of a block of the 256-row variant, for batches whose experts fill such blocks.
LARGE_BLOCK_ROWS = 256
# Warpgroups of a CTA (each computes 64 output columns; they share the rows' tile), the
# pipeline's stages, and the tiles between a thread's release of a stage and its refill
# (H200: a lag of 3 is 2-5% slower, a lag of 1 or two stages about 35%).
_WARP_GROUPS = 2
_STAGES = 4
_LAG = 2


@cache_once
def _jit_module(
    stages: int,
    lag: int,
    silu_and_mul: bool,
    n: int,
    k: int,
    block_rows: int,
    rows_in_block_order: bool,
    out_in_block_order: bool,
    pulled: bool,
) -> Module:
    args = make_cpp_args(
        stages,
        lag,
        silu_and_mul,
        n,
        k,
        block_rows,
        rows_in_block_order,
        out_in_block_order,
        pulled,
    )
    return load_jit(
        "hopper_nvfp4_wide_staged_gemm",
        *args,
        cuda_files=["gemm/hopper_nvfp4_wide_staged_gemm.cuh"],
        cuda_wrappers=[
            ("run", f"nvfp4_wide_staged::HopperNvfp4WideStagedGemm<{args}>::run")
        ],
        extra_cuda_cflags=[
            "-O3",
            "-DNDEBUG",
            "-DCUTE_USE_PACKED_TUPLE=1",
            "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            *(get_activation_cuda_cflags() if silu_and_mul else []),
        ],
        extra_dependencies=["cutlass"],
    )


@cache_once
def _is_sm90() -> bool:
    return (
        torch.cuda.is_available()
        and not is_hip_runtime()
        and get_jit_cuda_arch().major == 9
    )


def hopper_nvfp4_wide_gemm_supported(*sizes: int) -> bool:
    """Whether GEMMs between these sizes (K and N of every weight) can run here."""
    return _is_sm90() and all(size % (64 * _WARP_GROUPS) == 0 for size in sizes)


def hopper_nvfp4_wide_gemm(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    silu_and_mul: bool = False,
    block_rows: int = BLOCK_ROWS,
    rows_in_block_order: bool = False,
    out_in_block_order: bool = False,
    pulled: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    max_blocks: Optional[int] = None,
) -> torch.Tensor:
    """``c[row] = a[row // top_k] @ w[expert of the row's block].T`` for the blocks of
    ``block_rows`` (``BLOCK_ROWS`` or ``LARGE_BLOCK_ROWS``) rows of a
    ``moe_align_block_size`` alignment, the same result either way, bf16 with FP32
    accumulation; weights (with placed code bits: ``place_fp4_marlin_words``),
    scales and the ``[padded rows, inactive blocks]`` pair as
    ``moe_wna16_marlin_gemm(..., fp4_placed=True)`` takes them for NVFP4."""
    n = c.shape[1] * (2 if silu_and_mul else 1)
    k = a.shape[1]
    _jit_module(
        _STAGES,
        _LAG,
        silu_and_mul,
        n,
        k,
        block_rows,
        rows_in_block_order,
        out_in_block_order,
        pulled is not None,
    ).run(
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
        min(max_blocks or expert_ids.numel(), expert_ids.numel()),
        *(pulled or (b_q_weight, b_scales, global_scale)),
        b_q_weight.shape[0],
    )
    return c
