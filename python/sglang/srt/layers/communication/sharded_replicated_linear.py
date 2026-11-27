"""A replicated linear computed as TP column slices and gathered back.

Every rank holds the full ``[N, K]`` weight and the same ``x``; each computes
its ``N / world`` output columns and the group gathers them, so a rank reads
``1 / world`` of the weight bytes and does ``1 / world`` of the FLOPs. Pays off
when the weight dominates the gathered output (``K * N`` large next to ``M * N``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F

from sglang.kernels.ops.communication.muse_spark_all_gather import gemm_ag_supported
from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_ag

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator


def sharded_replicated_linear(
    x: torch.Tensor, weight: torch.Tensor, group: GroupCoordinator
) -> Optional[torch.Tensor]:
    """``x @ weight.T`` on every rank, or None when the group cannot shard it."""
    world_size = group.world_size
    if (
        world_size == 1
        or x.dim() != 2
        or x.shape[0] == 0
        or weight.shape[0] % world_size
    ):
        return None
    if gemm_ag_supported(group.ca_comm, x, weight):
        return gemm_ag(group.ca_comm, x, weight)
    n_local = weight.shape[0] // world_size
    start = group.rank_in_group * n_local
    local = F.linear(x, weight[start : start + n_local])
    return group.all_gather(local, dim=-1)
