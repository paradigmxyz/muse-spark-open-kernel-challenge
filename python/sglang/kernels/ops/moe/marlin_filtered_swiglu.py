"""Apply Marlin's SwiGLU over the active suffix of a sorted route table."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, get_activation_cuda_cflags, load_jit
from sglang.srt.utils.custom_op import register_custom_op


@cache_once
def _module():
    return load_jit(
        "marlin_filtered_swiglu",
        cuda_files=["moe/marlin_filtered_swiglu.cuh"],
        cuda_wrappers=[("run", "MarlinFilteredSwiGLU::run")],
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


@register_custom_op(mutates_args=["output"])
def marlin_filtered_swiglu(
    gate_up: torch.Tensor,
    output: torch.Tensor,
    sorted_ids: torch.Tensor,
    counts: torch.Tensor,
    block_size: torch.Tensor,
) -> None:
    """Write the native BF16 activation for each active route in its original slot.

    The two Marlin GEMMs and this op share the adaptive aligner's sorted IDs,
    `[padded_routes, inactive_blocks]` pair, and selected block size. Each active
    route appears once in the table. Padding and inactive slots stay unwritten.
    """
    grid = min(
        sorted_ids.numel(),
        2 * torch.cuda.get_device_properties(gate_up.device).multi_processor_count,
    )
    _module().run(gate_up, output, sorted_ids, counts, block_size, grid)
