"""Token-row-sharded residual stream for Muse Spark prefill forwards.

Between the two TP reductions every op is per row (norm boundaries, router), so
each rank keeps only its ``M / world`` rows of the FP32 residual stream, both
all-reduces become reduce-scatters, and rows are all-gathered only where every
row is needed (next attention input, router logits, pooler output, draft taps,
final norm). Gathered values equal the all-rows path's, except that the two
reductions are reduce-scatters. The mode starts where the row-parallel pooler and
unpooler both start.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.communication.muse_spark_gemm_ag import (
    row_block,
    row_gather_min_tokens,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator


class RowShard:
    """This rank's contiguous token rows of one forward, and the collectives over them."""

    def __init__(self, *, group: GroupCoordinator, num_tokens: int) -> None:
        self._group = group
        self.num_tokens = num_tokens
        self.start, self.stop, self.local_tokens = row_block(
            num_tokens, group.world_size, group.rank_in_group
        )

    def local(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of a ``[num_tokens, ...]`` tensor that is replicated."""
        return x[self.start : self.stop]

    def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the TP sum of ``x`` (``[num_tokens, H]`` partials)."""
        out = x.new_empty((self.local_tokens, x.shape[1]))
        self._group.reduce_scatter_tensor(out, x)
        return out

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        """``[num_tokens, H]`` from every rank's ``[local_tokens, H]`` row block."""
        out = x.new_empty((self.num_tokens, x.shape[1]))
        self._group.all_gather_into_tensor(out, x.contiguous())
        return out


def row_shard_min_tokens(
    *, pooler_width: int, unpooler_width: int, device: torch.device, world_size: int
) -> int:
    """Smallest row-sharded forward: where the pooler and unpooler both run token-parallel.

    0 disables the mode.
    """
    bounds = [
        row_gather_min_tokens(n=n, device=device, world_size=world_size)
        for n in (pooler_width, unpooler_width)
    ]
    return 0 if min(bounds) <= 0 else max(bounds)


def plan_row_shard(
    group: Optional[GroupCoordinator], *, num_tokens: int, min_tokens: int
) -> Optional[RowShard]:
    """The row split for a forward of ``num_tokens``, or None to keep every row.

    A pure function of the shape and the group's state, so every rank decides alike.
    """
    if group is None or min_tokens <= 0:
        return None
    # Only under the graph runner's capture context, where the collectives run
    # on the enabled NCCL communicator; eager forwards keep every row.
    if group.pynccl_comm is None or group.pynccl_comm.disabled:
        return None
    if num_tokens < min_tokens or num_tokens % group.world_size:
        return None
    return RowShard(group=group, num_tokens=num_tokens)
