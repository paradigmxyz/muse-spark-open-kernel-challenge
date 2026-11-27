"""Row-split bf16 GEMM + all-gather for a TP-replicated projection at prefill M.

Without sequence parallelism every TP rank holds the same ``[M, K]`` activations,
so a replicated ``nn.Linear`` repeats the whole GEMM on each rank. Here each rank
multiplies only its contiguous ``ceil(M / world)`` row block and one all-gather
rebuilds ``[M, N]``; an all-reduce pending on the input becomes a reduce-scatter
onto the same row blocks. The decode-M column split of the same weights lives in
``sglang.srt.layers.communication.muse_spark_gemm_ag``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from sglang.srt.utils.common import ceil_div

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

# Estimate from H200 TP8 shapes, not measured; saving and extra bytes both scale with
# (world - 1) / world. Must stay above the column split's M bound.
ROW_SPLIT_MIN_TOKENS = 2048


def row_split_supported(*, num_tokens: int, world_size: int) -> bool:
    return world_size > 1 and num_tokens >= ROW_SPLIT_MIN_TOKENS


def gemm_all_gather(
    tp_group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` for ``x`` replicated on every rank of ``tp_group``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    rows = ceil_div(x.shape[0], tp_group.world_size)
    start = tp_group.rank_in_group * rows
    local = bf16_gemm_dispatch(x[start : start + rows], weight, None)
    return _all_gather_rows(tp_group, local, rows=rows, num_tokens=x.shape[0])


def reduce_scatter_gemm_all_gather(
    tp_group: GroupCoordinator, partial: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``all_reduce(partial) @ weight.T``; ``partial`` is this rank's addend."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    num_tokens = partial.shape[0]
    rows = ceil_div(num_tokens, tp_group.world_size)
    padded_tokens = rows * tp_group.world_size
    if padded_tokens != num_tokens:
        partial = F.pad(partial, (0, 0, 0, padded_tokens - num_tokens))
    reduced = partial.new_empty((rows, partial.shape[1]))
    tp_group.reduce_scatter_tensor(reduced, partial.contiguous())
    local = bf16_gemm_dispatch(reduced, weight, None)
    return _all_gather_rows(tp_group, local, rows=rows, num_tokens=num_tokens)


def _all_gather_rows(
    tp_group: GroupCoordinator, local: torch.Tensor, *, rows: int, num_tokens: int
) -> torch.Tensor:
    # The tail blocks run short when world does not divide M; every rank sends
    # the same row count, so the all-gather shape agrees across ranks.
    if local.shape[0] != rows:
        local = F.pad(local, (0, 0, 0, rows - local.shape[0]))
    out = local.new_empty((rows * tp_group.world_size, local.shape[1]))
    tp_group.all_gather_into_tensor(out, local)
    return out[:num_tokens]
