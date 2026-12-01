"""Row layout for sharding a replicated ``[rows, hidden]`` activation over a TP group.

Pure Python on purpose: the split is the part of row-sharded projections that
must be exactly right on every rank, so it is testable without torch or a GPU.
"""

from __future__ import annotations

from typing import Tuple

# Row-sharded projections add an all-gather per projection and turn the MoE
# block's one all-reduce into a reduce-scatter plus an all-gather. Up to this
# many rows the GEMM time they save does not cover those extra collectives.
MAX_REPLICATED_ROWS = 1024


def row_shard_bounds(num_rows: int, world_size: int, rank: int) -> Tuple[int, int, int]:
    """Return ``(start, stop, rows_per_rank)`` for ``rank``.

    Rank ``r`` owns rows ``[r * rows_per_rank, (r + 1) * rows_per_rank)`` of the
    real ``num_rows``. ``rows_per_rank`` is the ceiling division, so every rank
    contributes the same row count to a collective. Ranks at the tail own fewer
    real rows (possibly none) and callers zero-pad them up to ``rows_per_rank``;
    the padding then sits at global rows ``>= num_rows`` of the gathered tensor.
    """
    rows_per_rank = -(-num_rows // world_size)
    start = min(rank * rows_per_rank, num_rows)
    stop = min(start + rows_per_rank, num_rows)
    return start, stop, rows_per_rank
