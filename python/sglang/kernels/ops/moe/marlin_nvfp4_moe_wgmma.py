"""SM90 wgmma grouped NVFP4 MoE GEMM on r1 Marlin codes (large-M Marlin counterpart)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Routed rows per tile; the alignment tables must use this block size.
MARLIN_NVFP4_MOE_WGMMA_BLOCK_M = 256
# N per 2-CTA cluster, K per pipeline stage (see the .cuh).
_BLOCK_N = 256
_BLOCK_K = 64
# Most stages beside the two staging tiles in 227 KB (16 KB per BF16 stage, 4.5 KB NVFP4).
_NUM_STAGES = 4
_BF16_NUM_STAGES = 3


@cache_once
def _jit_module() -> Module:
    args = make_cpp_args(_NUM_STAGES)
    bf16_args = make_cpp_args(_BF16_NUM_STAGES)
    return load_jit(
        "marlin_nvfp4_moe_wgmma",
        *args,
        cuda_files=["moe/marlin_nvfp4_moe_wgmma.cuh"],
        cuda_wrappers=[
            ("gemm", f"marlin_nvfp4_moe_wgmma_gemm<{args}>"),
            ("bf16_gemm", f"marlin_nvfp4_moe_wgmma_gemm<{bf16_args}, true>"),
            ("gather_rows", "marlin_nvfp4_moe_wgmma_gather_rows"),
        ],
        # cuTensorMapEncodeTiled is a driver-API call.
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def marlin_nvfp4_moe_wgmma_supported(
    *, size_n: int, size_k: int, bf16: bool = False
) -> bool:
    """Whether an [N, K] expert GEMM (N = 2 * intermediate for gate_up) tiles evenly."""
    num_stages = _BF16_NUM_STAGES if bf16 else _NUM_STAGES
    # The tile-claim hand-off needs K to span every stage (host check in the .cuh).
    return (
        size_n % _BLOCK_N == 0
        and size_k % _BLOCK_K == 0
        and size_k >= num_stages * _BLOCK_K
    )


def warmup_marlin_nvfp4_moe_wgmma() -> None:
    """Compile the kernel ahead of the first large batch."""
    _jit_module()


def marlin_nvfp4_moe_wgmma_gather_rows(
    *,
    a: torch.Tensor,
    a_sorted: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    num_valid_tokens: int,
) -> torch.Tensor:
    """``a_sorted[i] = a[sorted_token_ids[i] // top_k]`` for each valid sorted ``i``."""
    _jit_module().gather_rows(
        a, a_sorted, sorted_token_ids, num_tokens_post_padded, top_k, num_valid_tokens,
        4 * _num_sms(a.device.index),
    )  # fmt: skip
    return a_sorted


def _gemm(
    name: str,
    weights: tuple,
    *,
    a_sorted: torch.Tensor,
    c: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_valid_tokens: int,
    c_rows_sorted: bool,
    silu_and_mul: bool = False,
) -> torch.Tensor:
    getattr(_jit_module(), name)(
        a_sorted, c, *weights, sorted_token_ids, expert_ids, num_tokens_post_padded,
        # Tiles are claimed from this per-launch counter.
        torch.zeros(1, dtype=torch.int32, device=sorted_token_ids.device),
        num_valid_tokens, c_rows_sorted, silu_and_mul, _num_sms(a_sorted.device.index),
    )  # fmt: skip
    return c


def marlin_nvfp4_moe_wgmma_gemm(
    *,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    """``c[row(i)] = a_sorted[i] @ W[expert(i)]`` (Marlin numerics) per valid sorted ``i``;
    ``row(i)`` = ``i`` if ``c_rows_sorted`` else ``sorted_token_ids[i]``; ``silu_and_mul``
    as stock, bitwise. W: [E, K/16, 2N] int32 codes, [E, K/16, N] e4m3 scales, [E] BF16."""
    weights = (b_q_weight.view(torch.uint8), b_scales.view(torch.uint8), global_scale)
    return _gemm("gemm", weights, **kwargs)


def moe_wgmma_bf16_gemm(*, weight: torch.Tensor, **kwargs) -> torch.Tensor:
    """``marlin_nvfp4_moe_wgmma_gemm`` on plain BF16 expert weights ``[E, N, K]``."""
    return _gemm("bf16_gemm", (weight,) * 3, **kwargs)
