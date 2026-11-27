# Modified by EdDiboi, 2026-11-13: new file. Row split of TP-replicated projections.
# Modified by EdDiboi, 2026-11-13: one token floor for the row splits and LayerNorm SP.
"""Row split of TP-replicated projections.

``row_split_linear`` takes an input that is the same on every TP rank. Each rank
applies the projection to its ``ceil(M / TP)`` rows with the full weight, and one
all-gather along rows returns the ``[M, N]`` result to every rank. Every output row
is the same full-K product as in the replicated GEMM, at the same precision; only
the GEMM's tiling for the smaller row count can differ.

``reduce_scatter_row_split_linear`` takes each rank's addend of a sum over TP. A
reduce-scatter in place of the all-reduce gives each rank the sum of its own rows,
so the order of the BF16 sum can also differ from the all-reduce's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Set

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

# Above this many tokens both TP all-reduces of a Muse Spark layer have left the
# default 16 MiB custom all-reduce for NCCL; chosen for H200 TP 8, not tuned.
PREFILL_SPLIT_MIN_TOKENS = 2048

# For startup_note(): each caller's on/off decision, and every row count split so far.
_decisions: Dict[str, bool] = {}
_rows_split: Set[int] = set()


def record_decision(user: str, *, enabled: bool) -> None:
    _decisions[user] = enabled


def row_split_linear(
    x: torch.Tensor,
    *,
    linear: Callable[[torch.Tensor], torch.Tensor],
    tp_group: GroupCoordinator,
) -> torch.Tensor:
    """``linear(x)`` for a row-wise ``linear`` and ``x`` ([M, K]) replicated over TP.

    Every rank must call it with the same M, in the same collective order.
    """
    num_rows = x.shape[0]
    rows_per_rank = -(-num_rows // tp_group.world_size)
    start = tp_group.rank_in_group * rows_per_rank
    local = linear(x[start : start + rows_per_rank])
    return _gather_rows(local, num_rows=num_rows, tp_group=tp_group)


def reduce_scatter_row_split_linear(
    partial: torch.Tensor,
    *,
    linear: Callable[[torch.Tensor], torch.Tensor],
    tp_group: GroupCoordinator,
) -> torch.Tensor:
    """``linear(x)`` where ``x`` is the sum over TP ranks of ``partial`` ([M, K]).

    A reduce-scatter leaves each rank the sum of its own rows, which it projects; this
    replaces the all-reduce before ``row_split_linear``. Same calling contract.
    """
    num_rows = partial.shape[0]
    rows_per_rank = -(-num_rows // tp_group.world_size)
    padded_rows = rows_per_rank * tp_group.world_size
    if padded_rows != num_rows:
        partial = F.pad(partial, (0, 0, 0, padded_rows - num_rows))
    reduced = partial.new_empty((rows_per_rank, partial.shape[1]))
    tp_group.reduce_scatter_tensor(reduced, partial.contiguous())
    return _gather_rows(linear(reduced), num_rows=num_rows, tp_group=tp_group)


def _gather_rows(
    local: torch.Tensor, *, num_rows: int, tp_group: GroupCoordinator
) -> torch.Tensor:
    rows_per_rank = -(-num_rows // tp_group.world_size)
    if local.shape[0] < rows_per_rank:
        # The last ranks get fewer rows when M is not a multiple of the TP size.
        local = F.pad(local, (0, 0, 0, rows_per_rank - local.shape[0]))
    output = local.new_empty((rows_per_rank * tp_group.world_size, local.shape[1]))
    tp_group.all_gather_into_tensor(output, local)
    _rows_split.add(num_rows)
    return output[:num_rows]


def startup_note() -> str:
    """Decisions and the row counts split so far (CUDA graph capture runs before it)."""
    if not _decisions:
        return ""
    users = ", ".join(
        "%s %s" % (user, "on" if on else "off")
        for user, on in sorted(_decisions.items())
    )
    sizes = sorted(_rows_split)
    return "Row split of replicated projections: %s; split at %d sizes so far: %s" % (
        users,
        len(sizes),
        " ".join(str(size) for size in sizes) or "none",
    )
