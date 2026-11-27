"""Prefill-size NVFP4 W4A16 grouped expert GEMMs for Muse Spark (CUDA JIT, SM90).

Read the weights Marlin's MoE preparation produced
(``prepare_moe_nvfp4_layer_for_marlin``) in place and decode them to BF16 in
registers; the results equal the ``nvfp4_marlin_dequant`` + ``torch._grouped_mm``
path's up to the fp32 summation order. See ``prefill_moe.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_activation_cuda_cflags,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

PREFILL_MOE_TILE_ROWS = 256  # prefill_moe.cuh kMaxRows


@cache_once
def _jit_module(hidden: int, inter: int, decode_order: bool) -> Module:
    return load_jit(
        "muse_spark_prefill_moe",
        *make_cpp_args(hidden, inter, decode_order),
        cuda_files=["muse_spark/prefill_moe.cuh"],
        cuda_wrappers=[
            (
                "gemm1",
                f"muse_spark_prefill_moe_gemm<{make_cpp_args(hidden, 2 * inter, True, decode_order)}>",
            ),
            (
                "gemm2",
                f"muse_spark_prefill_moe_gemm<{make_cpp_args(inter, hidden, False, decode_order)}>",
            ),
            ("rows", "muse_spark_prefill_moe_rows"),
        ],
        # The fused SiLU must round like the activation kernel it replaces.
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


@cache_once
def muse_spark_prefill_moe_supported(
    hidden_size: int, intermediate_size: int, device_index: int
) -> bool:
    # K streams in 64-wide stages, an even number of them and at least 5; each
    # CTA covers 128 output columns, and CTA pairs share a tile.
    return (
        torch.cuda.get_device_capability(device_index)[0] == 9
        and hidden_size % 256 == 0
        and all(
            size % 128 == 0 and size >= 5 * 64
            for size in (hidden_size, intermediate_size)
        )
    )


def prefill_moe_tiles(
    segments: list[tuple[int, int, int]], first_row: int
) -> list[int]:
    """Flat (row - first_row, expert << 16 | rows) pairs covering each
    (expert, start row, stop row) segment in tiles of at most 256 rows."""
    tiles = []
    for expert, start, stop in segments:
        for row in range(start, stop, PREFILL_MOE_TILE_ROWS):
            rows = min(PREFILL_MOE_TILE_ROWS, stop - row)
            tiles += (row - first_row, expert << 16 | rows)
    return tiles


def prefill_moe_rows(
    sorted_slots: torch.Tensor,  # [num_slots] int64 route slots sorted by expert
    segs: torch.Tensor,  # [num_segs, 3] int32: source, first sorted position, first row
    slot_rows: torch.Tensor,  # [num_slots] int32, -1; gets each planned slot's row
    *,
    num_rows: int,
    topk: int,
    hidden: int,
    inter: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rows 0..num_rows through `segs` (each a run of sorted positions): each
    row's slot (int64), source (int32) and activation row slot // topk (int32)."""
    device = sorted_slots.device
    row_slots = torch.empty(num_rows, dtype=torch.int64, device=device)
    row_sources = torch.empty(num_rows, dtype=torch.int32, device=device)
    act_index = torch.empty(num_rows, dtype=torch.int32, device=device)
    _jit_module(hidden, inter, False).rows(
        sorted_slots, segs, topk, row_slots, row_sources, act_index, slot_rows
    )
    return row_slots, row_sources, act_index


def muse_spark_prefill_moe_gemm1(
    act: torch.Tensor,  # [rows, H] bf16, contiguous: each GEMM row's input
    w13: torch.Tensor,  # Marlin [E, H / 16, 2 * 2I] int32
    w13_scale: torch.Tensor,  # Marlin-processed E4M3 [E, H / 16, 2I]
    global_scale: torch.Tensor,  # [E] bf16, nvfp4_marlin_restore_global_scale'd
    tiles: torch.Tensor,  # [num_tiles, 2] int32 (prefill_moe_tiles)
    out: torch.Tensor,  # [rows, I] bf16: SiLU(gate * gs) * (up * gs)
    decode_order: bool = False,  # w13 went through muse_spark_decode_moe.to_decode_order
) -> torch.Tensor:
    hidden, inter = act.shape[1], w13_scale.shape[2] // 2
    _jit_module(hidden, inter, decode_order).gemm1(
        act, w13, w13_scale, global_scale, tiles, out
    )
    return out


def muse_spark_prefill_moe_gemm2(
    act: torch.Tensor,  # [rows, I] bf16
    w2: torch.Tensor,  # Marlin [E, I / 16, 2 * H] int32
    w2_scale: torch.Tensor,  # Marlin-processed E4M3 [E, I / 16, H]
    tiles: torch.Tensor,  # [num_tiles, 2] int32 (prefill_moe_tiles)
    out: torch.Tensor,  # [rows, H] bf16, before the global scale
    decode_order: bool = False,  # w2 went through muse_spark_decode_moe.to_decode_order
) -> torch.Tensor:
    inter, hidden = act.shape[1], w2_scale.shape[2]
    # gemm2 has no epilogue scale; any [E] bf16 tensor fills the slot.
    unused_scale = w2_scale.new_empty(w2.shape[0], dtype=torch.bfloat16)
    _jit_module(hidden, inter, decode_order).gemm2(
        act, w2, w2_scale, unused_scale, tiles, out
    )
    return out
