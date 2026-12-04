"""Row-parallel GEMM + all-gather for a projection replicated across TP ranks.

``out = x @ weight.T`` where ``x`` and ``weight`` are identical on every TP rank
and every rank needs the full result. Each rank projects its own block of token
rows and the rows are all-gathered, so a large prefill batch stops repeating the
same GEMM on every GPU. ``N`` and ``K`` stay as registered, so a row goes through
the same GEMM as in a smaller batch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

# Estimated from the BF16 GEMM rate and all-gather latency on H200; not swept.
ROW_PARALLEL_GEMM_MIN_TOKENS = 4096


def row_parallel_gemm(
    tp_group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` for an ``x`` of shape [M, K] replicated across ``tp_group``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    num_tokens = x.shape[0]
    rows_per_rank = (num_tokens + tp_group.world_size - 1) // tp_group.world_size
    start = tp_group.rank_in_group * rows_per_rank
    local = bf16_gemm_dispatch(x[start : start + rows_per_rank], weight, None)
    # The all-gather needs equal blocks; the padded rows are cut off after it.
    if local.shape[0] < rows_per_rank:
        local = F.pad(local, (0, 0, 0, rows_per_rank - local.shape[0]))
    return tp_group.all_gather(local, dim=0)[:num_tokens]
