"""Grouped NVFP4 expert GEMM on Hopper wgmma, see marlin_moe/moe_wna16_wgmma.cuh."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Rows per tile come in multiples of this; the align kernel pads every expert to it.
BLOCK_ROWS = 32
# Bit i allows tiles of (i + 1) * BLOCK_ROWS rows: the kernel's 32..160 and 256.
TILE_WIDTH_MASK = 0b10011111
# (expert, first row, rows, unused) per tile, an int4 in the kernel.
_TILES_COLUMNS = 4


@cache_once
def _jit_moe_wgmma_rows_module() -> Module:
    return load_jit(
        "moe_wna16_wgmma_rows",
        cuda_files=["gemm/marlin_moe/moe_wna16_wgmma.cuh"],
        cuda_wrappers=[
            ("moe_wgmma_plan", "moe_wgmma_plan"),
            ("moe_wgmma_rows", "moe_wgmma_rows"),
        ],
    )


@cache_once
def _jit_moe_wgmma_module(encoded_words: bool) -> Module:
    args = make_cpp_args(encoded_words)
    return load_jit(
        "moe_wna16_wgmma",
        *args,
        cuda_files=["gemm/marlin_moe/moe_wna16_wgmma.cuh"],
        cuda_wrappers=[("moe_wgmma_gemm", f"moe_wgmma_gemm<{args}>")],
    )


@debug_kernel_api
def moe_wgmma_plan(
    expert_ids: torch.Tensor,
    num_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tile list from the align kernel's block expert ids.

    Returns ``(tiles, num_tiles, counters)``: ``tiles`` is int32 [blocks, 4], and
    the two ``counters`` are the work queues of the two GEMMs, zeroed in the kernel
    so a captured graph resets them on every replay.
    """
    device = expert_ids.device
    tiles = torch.empty(
        (expert_ids.shape[0], _TILES_COLUMNS), dtype=torch.int32, device=device
    )
    num_tiles = torch.empty((1,), dtype=torch.int32, device=device)
    counters = torch.empty((2,), dtype=torch.int32, device=device)
    _jit_moe_wgmma_rows_module().moe_wgmma_plan(
        expert_ids, num_rows, tiles, num_tiles, counters, BLOCK_ROWS, TILE_WIDTH_MASK
    )
    return tiles, num_tiles, counters


@debug_kernel_api
def moe_wgmma_rows(
    src: torch.Tensor,
    dst: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_rows: torch.Tensor,
    *,
    num_routes: int,
    top_k: int,
    to_tiles: bool,
    route_to_row: torch.Tensor | None = None,  # gather only: int32 [num_routes]
) -> None:
    """Copy rows between tile order and token or route order, skipping pad rows."""
    _jit_moe_wgmma_rows_module().moe_wgmma_rows(
        src, dst, sorted_ids, num_rows, num_routes, top_k, to_tiles, route_to_row
    )


@debug_kernel_api
def moe_wgmma_gemm(
    x: torch.Tensor,
    out: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    tiles: torch.Tensor,
    num_tiles: torch.Tensor,
    counter: torch.Tensor,
    *,
    gated: bool,
    encoded_words: bool,
) -> None:
    _jit_moe_wgmma_module(encoded_words).moe_wgmma_gemm(
        x, out, weight, scales, global_scale, tiles, num_tiles, counter, gated
    )
