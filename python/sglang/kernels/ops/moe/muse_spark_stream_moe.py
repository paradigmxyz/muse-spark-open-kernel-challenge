"""Streaming NVFP4 MoE GEMM for 8-row route blocks, on Marlin's repacked weights.

Drop-in for ``moe_wna16_marlin_gemm`` with float4_e2m1f weights, group size 16,
``mul_topk_weights=False`` and expert-parallel routes (non-local blocks carry
expert id -1): ``c[r] = a[r // a_row_div] @ w[e].T * global_scale[e]`` for the
routes of local blocks; inactive rows stay unwritten. Outputs differ from
Marlin only in FP32 summation order (within one BF16 ulp on H200).

Faster than Marlin at moe_block_size 8 (Muse decode below 128 tokens: gemm1 +
SiLU + gemm2 1.06x at 8 tokens, 1.09x at 32, 1.13x at 120 on H200), because it
never splits K across CTAs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# (token tiles, 64-column tiles per warp, warps over K, k-steps per load batch)
_TT, _NW, _KW, _U = 1, 2, 8, 2
_GRID_Y = 48
BLOCK_SIZE_M = 8 * _TT


@cache_once
def _jit_module(size_n: int, size_k: int) -> Module:
    args = make_cpp_args(_TT, _NW, _KW, _U, size_n, size_k)
    return load_jit(
        "muse_spark_stream_moe",
        *args,
        cuda_files=["muse_spark/stream_moe.cuh"],
        cuda_wrappers=[("muse_spark_stream_moe", f"muse_spark_stream_moe<{args}>")],
    )


def supports(block_size_m: int, size_n: int, size_k: int) -> bool:
    return (
        block_size_m == BLOCK_SIZE_M
        and size_n % (_NW * 64) == 0
        and size_k % (16 * _KW * _U) == 0
    )


def stream_moe_gemm(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q: torch.Tensor,
    b_scale: torch.Tensor,
    global_scale: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    a_row_div: int,
) -> torch.Tensor:
    size_k = a.shape[1]
    size_n = c.shape[1]
    num_experts = global_scale.numel()
    assert a.dtype == c.dtype == torch.bfloat16 and global_scale.dtype == torch.bfloat16
    assert supports(BLOCK_SIZE_M, size_n, size_k), (size_n, size_k)
    assert b_q.is_contiguous() and b_scale.is_contiguous()
    assert b_q.numel() * b_q.element_size() == num_experts * size_k * size_n // 2
    assert b_scale.numel() * b_scale.element_size() == num_experts * size_k // 16 * size_n
    assert sorted_ids.dtype == expert_ids.dtype == num_tokens_post_padded.dtype == torch.int32
    _jit_module(size_n, size_k).muse_spark_stream_moe(
        a,
        c,
        b_q,
        b_scale.view(torch.uint8),
        global_scale,
        sorted_ids,
        expert_ids,
        num_tokens_post_padded,
        a_row_div,
        _GRID_Y,
    )
    return c
