"""Row-split replicated projections.

The TP group splits batch rows. Each rank multiplies its contiguous
slice by the full replicated weight, then the group all-gathers the
slices back into the original row order. No reduction happens here:
the input on every rank is the same replicated tensor.

The local product uses the same BF16 dispatcher as the replicated
fallback. A shorter row count can select another algorithm, so the
result is not bit-identical by construction.
Both the pooler and unpooler can use this path. Prefill graph capture/replay needs
engine-level validation.
"""

from __future__ import annotations

from typing import Any, Tuple

import torch


def row_split_active(num_tokens: int, tp_size: int, fused_max_tokens: int) -> bool:
    """Split evenly only beyond the fused projection capacity.

    The caller has already checked dtype, plain EXTEND,
    and the parallel mode. The floor is the upstream fused kernel capacity, not a workload setting.
    It does not establish a performance crossover or numerical equivalence.
    """
    # Keep smaller projections replicated even if another fused guard rejects them.
    return tp_size > 1 and num_tokens > fused_max_tokens and num_tokens % tp_size == 0


def row_split_cost_admits(x: torch.Tensor, weight: torch.Tensor, world: int) -> bool:
    """Admit this shape only with the consensuated transport sample.

    Placeholder rates are not a measurement. Without a published sample
    every rank keeps the replicated product.
    """
    from sglang.srt.layers.dflash_rowsplit import MEASURED_CALIBRATION, shape_cost

    calibration = MEASURED_CALIBRATION
    if calibration is None or not calibration.valid():
        return False
    estimate = shape_cost(
        x.shape[0],
        weight.shape[1],
        weight.shape[0],
        world,
        x.element_size(),
        calibration,
    )
    return estimate["saved_s"] > estimate["overhead_s"]


def row_split_bounds(num_tokens: int, tp_size: int, rank: int) -> Tuple[int, int, int]:
    """Equal contiguous slices. ``num_tokens`` is a multiple of ``tp_size``."""
    rows = num_tokens // tp_size
    start = rank * rows
    return start, start + rows, rows


def row_split_projection(
    x: torch.Tensor, weight: torch.Tensor, group: Any
) -> torch.Tensor:
    """Gather independent output rows in their original order."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    num_tokens = x.shape[0]
    world = group.world_size
    if world <= 1:
        raise ValueError("row splitting requires more than one rank")
    if num_tokens % world != 0:
        raise ValueError("row count must be divisible by the group size")
    start, end, rows = row_split_bounds(num_tokens, world, group.rank_in_group)
    local_output = bf16_gemm_dispatch(x[start:end], weight, None)
    output = x.new_empty((rows * world, weight.shape[0]))
    group.all_gather_into_tensor(output, local_output)
    return output[:num_tokens]
