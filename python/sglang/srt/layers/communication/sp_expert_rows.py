"""Sequence-parallel experts: the expert input goes only to the ranks that run an expert on a row.

``gather_expert_rows`` returns what an all-gather of the normalized expert input returns, ``[rows, width]``,
with only the rows filled that one of this rank's experts reads: every rank stores each row of its shard into
the symmetric buffers of the ranks that hold one of the row's experts (``masked_rows.cuh``), then the group
passes a barrier. ``gather_expert_routing`` first sends every row's scores and ids to every rank the same way,
so that what depends on the ids alone can be built while the rows travel.

Rows a rank does not need keep older contents; nothing reads them. The next call rewrites the buffers, when no
rank still reads them (the reduction behind the experts ends on a rank only after every rank has entered it).
The results are views of the buffer: a reader that outlives the expert stage has to copy.

``reduce_expert_partials`` is that reduction where the experts wrote their partial sums over the rows they had
read: every rank adds, for its shard's rows, the partials of the ranks that hold an expert of the row, in the
order of NCCL's reduce-scatter. The other ranks' partials of the row are zero: the same sum.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_workspaces: Dict[Tuple, Optional["ExpertRowsWorkspace"]] = {}
# Blocks and threads of the push (two blocks per SM of an H200). The links bound it (340 GB/s into a rank), not the launch.
_PUSH_LAUNCH = (264, 256)
_ROUTE_LAUNCH = (16, 256)


class ExpertRowsWorkspace:
    """One rank's symmetric buffer (gathered rows, then their scores, then their ids) and the row mask of its
    shard."""

    def __init__(
        self, group: dist.ProcessGroup, rows: int, width: int, topk: int, device: torch.device
    ) -> None:
        import torch.distributed._symmetric_memory as symm_mem

        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.rows = rows
        self.topk = topk
        row_bytes, route_bytes = width * 2, topk * 4
        raw = symm_mem.empty(rows * (row_bytes + 2 * route_bytes), dtype=torch.uint8, device=device)
        # Rows that a rank never needs are never written: start them as numbers.
        raw.zero_()
        self.handle = symm_mem.rendezvous(raw, group)
        scores_at = rows * row_bytes
        ids_at = scores_at + rows * route_bytes
        self.gathered = raw[:scores_at].view(torch.bfloat16).view(rows, width)
        self.scores = raw[scores_at:ids_at].view(torch.float32).view(rows, topk)
        self.ids = raw[ids_at:].view(torch.int32).view(rows, topk)
        # The ranks' buffers as this process sees them: the kernel takes plain addresses.
        self.buffers = torch.tensor(list(self.handle.buffer_ptrs), dtype=torch.int64)
        self.need = torch.empty(rows // self.world, dtype=torch.uint8, device=device)
        self.identity = torch.empty((0, 1), dtype=torch.int64, device=device)
        self.handle.barrier(channel=0)

    def agree(self, usable: bool) -> bool:
        """Whether every rank of the group reports ``usable``: each writes a flag into its buffer."""
        self.ids[0, 0] = int(usable)
        self.handle.barrier(channel=0)
        at = (self.ids.data_ptr() - self.gathered.data_ptr()) // 4
        return all(
            int(self.handle.get_buffer(r, (1,), torch.int32, storage_offset=at)[0]) == 1
            for r in range(self.world)
        )


def expert_rows_workspace(
    group: dist.ProcessGroup, rows: int, width: int, topk: int, device: torch.device
) -> Optional[ExpertRowsWorkspace]:
    """Create the workspace for ``rows`` rows (all shards) of ``width`` bfloat16 values and ``topk`` routed
    experts; None if unavailable.

    Called when the model is set up, on every rank alike and outside CUDA-graph capture. The caller makes sure
    that rank r of the group holds the expert slots [r * experts per rank, (r + 1) * experts per rank).
    """
    world = dist.get_world_size(group)
    if (
        not envs.SGLANG_SP_EXPERT_ROWS.get()
        or device.type != "cuda"
        or not 1 < world <= 8
        or rows % world
        or width % 8
        or topk % 4
    ):
        return None
    key = (group, width, device)
    ws = _workspaces.get(key)
    if key in _workspaces and (ws is None or rows <= ws.rows):
        return ws
    usable = True
    try:
        from sglang.kernels.ops.communication import masked_rows

        masked_rows.warm_up()
    except Exception as e:  # noqa: BLE001
        logger.warning("SP expert rows: the kernels did not build: %s", e)
        usable = False
    if ws is not None:
        # Peer mappings must stay alive until all ranks stop using them.
        ws.handle.barrier(channel=0)
        torch.cuda.current_stream().synchronize()
    ws = ExpertRowsWorkspace(group, rows, width, topk, device)
    # One answer for the group, over the buffer (a torch.distributed collective would set up an NCCL
    # communicator for this alone): a rank that cannot take part turns the path off for all.
    if not ws.agree(usable):
        _workspaces[key] = None
        return None
    _workspaces[key] = ws
    if ws.rank == 0:
        logger.info(
            "SP expert rows workspace: %d rows of %d and top-%d routing, %.1f MB symmetric per rank",
            rows,
            width,
            topk,
            rows * (width * 2 + topk * 8) / 2**20,
        )
    return ws


def _workspace(group, expert_input: torch.Tensor) -> Optional[ExpertRowsWorkspace]:
    """The workspace for this rank's shard, if it holds the shards of all ranks."""
    ws = _workspaces.get((group, expert_input.shape[1], expert_input.device))
    if (
        ws is None
        or expert_input.shape[0] * ws.world > ws.rows
        or expert_input.dtype != torch.bfloat16
    ):
        return None
    return ws


def gather_expert_routing(
    group: dist.ProcessGroup,
    expert_input: torch.Tensor,  # [shard rows, width] this rank's normalized expert input (not read here)
    topk_scores: torch.Tensor,  # [shard rows, topk] float32 scores of this rank's rows
    topk_ids: torch.Tensor,  # [shard rows, topk] routed expert ids of this rank's rows
    num_tokens: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The scores and ids of the rows of all shards, ``[num_tokens, topk]`` each.

    None if the path does not apply (the caller then all-gathers them), which depends only on the shapes and
    dtypes every rank calls this with, at the same point.
    """
    rows = expert_input.shape[0]
    ws = _workspace(group, expert_input)
    if (
        ws is None
        or topk_ids.dtype != torch.int32
        or topk_scores.dtype != torch.float32
        or topk_ids.shape != (rows, ws.topk)
        or topk_scores.shape != topk_ids.shape
    ):
        return None
    from sglang.kernels.ops.communication import masked_rows
    from sglang.srt.layers.communication.sp_shipped_matmul import join_shipped_prefetch

    # As the all-gather this replaces: after the weight fetch that a shipped o_proj left running.
    join_shipped_prefetch()
    masked_rows.push_routing(
        topk_scores.contiguous(),
        topk_ids.contiguous(),
        ws.buffers,
        ws.rank,
        ws.rows,
        ws.gathered.shape[1] * 2,
        *_ROUTE_LAUNCH,
    )
    ws.handle.barrier(channel=0)
    return ws.scores[:num_tokens], ws.ids[:num_tokens]


def gather_expert_rows(
    group: dist.ProcessGroup,
    expert_input: torch.Tensor,  # [shard rows, width] this rank's normalized expert input
    topk_ids: torch.Tensor,  # [shard rows, topk] routed expert ids of this rank's rows
    placement: Optional[torch.Tensor],  # [experts, replicas] physical slot of an id, or None: the id is the slot
    per_rank: int,  # experts of a rank; rank r holds the slots [r * per_rank, (r + 1) * per_rank)
    num_tokens: int,
) -> Optional[torch.Tensor]:
    """``[num_tokens, width]`` rows of all shards, valid where this rank holds an expert of the row.

    None if the path does not apply (the caller then all-gathers), under the rule of ``gather_expert_routing``.
    """
    rows = expert_input.shape[0]
    ws = _workspace(group, expert_input)
    if (
        ws is None
        or topk_ids.dtype != torch.int32
        or topk_ids.shape[0] != rows
        or (placement is not None and (placement.dtype != torch.int64 or placement.ndim != 2))
    ):
        return None
    from sglang.kernels.ops.communication import masked_rows
    from sglang.srt.layers.communication.sp_shipped_matmul import join_shipped_prefetch

    join_shipped_prefetch()
    need = ws.need[:rows]
    # The placement is read where it lives (its contents change when experts move), first column of a row.
    masked_rows.need_rows(
        topk_ids.contiguous(),
        ws.identity if placement is None else placement,
        1 if placement is None else placement.stride(0),
        need,
        per_rank,
        ws.world,
        ws.rank,
    )
    masked_rows.push_rows(expert_input.contiguous(), need, ws.buffers, ws.rank, *_PUSH_LAUNCH)
    ws.handle.barrier(channel=0)
    return ws.gathered[:num_tokens]


def reduce_expert_partials(
    group: dist.ProcessGroup,
    expert_input: torch.Tensor,  # [shard rows, width] this rank's normalized expert input (its shape is used)
    gathered: torch.Tensor,  # what the experts read their rows from
    partial: torch.Tensor,  # [num_tokens, width] this rank's partial sums over its experts
    num_tokens: int,
) -> Optional[torch.Tensor]:
    """``[shard rows, width]``: what ``reduce_scatter(partial padded to all shards)`` returns on this rank.

    None unless ``gathered`` is what ``gather_expert_rows`` returned; the caller then reduce-scatters. The
    partials are read from the workspace, where the experts wrote them over the rows they had read (a tensor
    of a runner's own is copied there). Same calling rule as ``gather_expert_routing``.
    """
    rows = expert_input.shape[0]
    ws = _workspace(group, expert_input)
    if (
        ws is None
        or gathered.data_ptr() != ws.gathered.data_ptr()
        or partial.shape != (num_tokens, ws.gathered.shape[1])
        or partial.dtype != torch.bfloat16
    ):
        return None
    from sglang.kernels.ops.communication import masked_rows

    if partial.data_ptr() != ws.gathered.data_ptr():
        ws.gathered[:num_tokens].copy_(partial)
    # Every rank's partials are complete before any is read.
    ws.handle.barrier(channel=0)
    output = partial.new_empty((rows, partial.shape[1]))
    masked_rows.pull_rows(
        output, ws.need[:rows], ws.buffers, ws.rank, num_tokens - ws.rank * rows, *_PUSH_LAUNCH
    )
    return output
