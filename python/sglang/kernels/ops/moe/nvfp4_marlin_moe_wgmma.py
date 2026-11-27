"""Grouped NVFP4 MoE GEMMs on SM90 wgmma over Marlin's weights, for prefill batches.

``nvfp4_marlin_moe_gemm`` computes what ``moe_wna16_marlin_gemm`` computes on NVFP4
Marlin weights (group 16, no act order / zero point / bias, ``mul_topk_weights=False``,
``is_k_full``) from the same codes, scales and global scale, at Marlin's rounding points
(same bf16 weights, fp32 accumulation, ``bf16(bf16(acc) * global_scale)``); only the
fp32 summation order over K differs. The gate|up GEMM also applies ``silu_and_mul`` (its
fast-math chain, bit for bit). It streams every routed expert's weights once per block
of its routes and sizes the tensor work to the block's routes, so it beats Marlin's
mma.sync from a few routes per expert up to prefill sizes. Activations are indexed by
position in a route table: ``route_table_gather`` builds it and the GEMM1 input in one
launch, GEMM1 writes the GEMM2 input. ``job_major=True`` reads the tensors after the
in-place job-major re-pack (bit-identical results).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.common import get_device_capability, is_cuda

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Route-block sizes (wgmma N) the kernel is built for.
BLOCK_SIZES = (32, 64, 128)
# Output columns per work item and K per pipeline stage (see the kernel).
_BLOCK_N = 256
_BLOCK_K = 256
# Expected routes per expert (tokens * top_k / experts: shapes only, known when a CUDA
# graph is captured) from which the kernel replaces Marlin (on Marlin's own layout / on
# job-major weights) and from which it uses 64- and 128-route blocks. An expert costs
# one pass over its weights per block of its routes, and a block's wgmma N is the
# smallest item size that holds its routes, so larger blocks pay off once the busiest
# experts of a batch overflow the smaller ones (measured on H200 with uniform, skewed
# and correlated routing).
_MIN_ROUTES_PER_EXPERT = 16.0
_JOB_MAJOR_MIN_ROUTES_PER_EXPERT = 3.0
_BLOCK_64_ROUTES_PER_EXPERT = 12.0
_BLOCK_128_ROUTES_PER_EXPERT = 40.0


@cache_once
def _jit_module(block_m: int, job_major: bool = False) -> Module:
    layout = "true" if job_major else "false"
    kernel = "nvfp4_moe_wgmma::Nvfp4MarlinMoeWgmma"
    return load_jit(
        "nvfp4_marlin_moe_wgmma",
        str(block_m),
        *(["job_major"] if job_major else []),
        cuda_files=["moe/nvfp4_marlin_moe_wgmma.cuh"],
        cuda_wrappers=[
            ("run_by_position", f"{kernel}<{block_m}, false, {layout}>::run"),
            ("run_by_route", f"{kernel}<{block_m}, true, {layout}>::run"),
            ("route_table_gather", "nvfp4_moe_wgmma::RouteTableGather::run"),
        ],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def device_supported() -> bool:
    """Hopper only: the kernel uses wgmma and needs sm_90a."""
    return is_cuda() and get_device_capability() == (9, 0)


def shape_supported(size_n: int, size_k: int) -> bool:
    """Both expert GEMMs' shapes (gate|up passes N = 2 * intermediate: whole gate and up
    items)."""
    return size_n % _BLOCK_N == 0 and size_k % _BLOCK_K == 0


def block_size_for(routes_per_expert: float, job_major: bool = False) -> Optional[int]:
    """Route-block size for this many expected routes per expert, or None for Marlin."""
    if routes_per_expert < (
        _JOB_MAJOR_MIN_ROUTES_PER_EXPERT if job_major else _MIN_ROUTES_PER_EXPERT
    ):
        return None
    if routes_per_expert >= _BLOCK_128_ROUTES_PER_EXPERT:
        return 128
    return 64 if routes_per_expert >= _BLOCK_64_ROUTES_PER_EXPERT else 32


def max_positions(num_routes: int, num_local_experts: int, block_size_m: int) -> int:
    """Upper bound on a route table's positions (every route, plus padding per local
    expert and for other ranks' routes)."""
    padded = num_routes + (num_local_experts + 1) * (block_size_m - 1)
    return (padded + block_size_m - 1) // block_size_m * block_size_m


def route_table_gather(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    a: torch.Tensor,
    *,
    num_experts: int,
    block_size_m: int,
    job_major: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The route table of ``nvfp4_marlin_moe_gemm`` and its GEMM1 input, in one launch.

    ``topk_ids`` [tokens, top_k] int32 holds local expert ids (-1: another rank's
    expert). Returns (sorted_token_ids, expert_ids, num_tokens_post_padded) as
    ``moe_align_block_size`` lays out the local experts' blocks (an expert's routes in
    route order, padded with id tokens * top_k), without blocks for other ranks' routes:
    num_tokens_post_padded = [padded routes, 0]. Writes a[p] = x[sorted_token_ids[p] //
    top_k] for every route position p; ``a`` has ``max_positions`` rows. (``job_major``
    only picks which build of the module to use.)
    """
    positions = a.shape[0]
    blocks = positions // block_size_m
    table = torch.empty(positions + blocks + 2, dtype=torch.int32, device=x.device)
    _jit_module(block_size_m, job_major).route_table_gather(
        topk_ids, x, a, table, num_experts, block_size_m
    )
    return table[:positions], table[positions : positions + blocks], table[-2:]


def nvfp4_marlin_moe_gemm(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    num_routes: int,
    block_size_m: int,
    out_by_route: bool,
    job_major: bool = False,
) -> torch.Tensor:
    """g[p] = bf16(bf16(a[p] @ W[expert(p)]^T) * global_scale[expert(p)]) per position.

    ``a`` is [positions, K] bf16 in table order. ``out_by_route`` (the down GEMM):
    ``c[sorted_token_ids[p]] = g[p]``, ``c`` is [num_routes, N]. Otherwise (the gate|up
    GEMM): ``c[p] = silu_and_mul(g[p])``, ``c`` is [positions, N / 2]. Padding positions
    and other ranks' routes are left untouched. The table is ``route_table_gather``'s or
    ``moe_align_block_size(local ids, block_size_m, experts,
    return_inactive_prefix_count=True)``; weights and scales are the Marlin-prepared
    NVFP4 tensors (after the in-place job-major re-pack when ``job_major``).
    """
    if block_size_m not in BLOCK_SIZES:
        raise ValueError(
            f"block_size_m must be one of {BLOCK_SIZES}, got {block_size_m}"
        )
    module = _jit_module(block_size_m, job_major)
    run = module.run_by_route if out_by_route else module.run_by_position
    run(
        a,
        c,
        b_q_weight,
        b_scales.view(torch.uint8),
        global_scale,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_routes,
    )
    return c
