"""Grouped BF16 GEMM reading the existing Marlin NVFP4 weight layout."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.utils.custom_op import register_custom_op


@cache_once
def _module(route_tile: int):
    assert route_tile in (64, 128)
    args = make_cpp_args(route_tile)
    return load_jit(
        "marlin_nvfp4_wgmma",
        *args,
        cuda_files=["gemm/marlin_moe/nvfp4_wgmma.cuh"],
        cuda_wrappers=[("run", f"MarlinNvfp4Wgmma<{args}>::run")],
    )


@cache_once
def _sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@register_custom_op(mutates_args=["output"])
def marlin_nvfp4_wgmma(
    input: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    gain: torch.Tensor,
    routes: torch.Tensor,
    experts: torch.Tensor,
    counts: torch.Tensor,
    output: torch.Tensor,
    topk: int,
    route_tile: int,
) -> None:
    """Write local routes; inactive slots retain their previous contents.

    The sorted tables must use route_tile rows per expert block and counts
    must contain [padded_rows, inactive_prefix_blocks]. No host read of counts
    occurs, so changing routing tables can replay in a CUDA graph.
    """
    _module(route_tile).run(
        input,
        weight,
        scales.view(torch.uint8),
        gain.view(-1),
        routes,
        experts,
        counts,
        output,
        topk,
        _sms(input.device.index),
    )
