"""Row-parallel matmul + reduce-scatter under sequence parallelism by shipping the operands.

A rank keeps only the partials of its own rows; partial ``j`` needs rank ``j``'s weight slice and input for
those rows, both far smaller than the partials when ``N`` is much larger than ``K_local``. So every rank
publishes its input and weight slice in symmetric memory, fetches the peers' operands for its own rows and
computes all ``world`` partials itself. A named next weight's slices are fetched behind them on the side
stream; ``join_shipped_prefetch`` orders a stream after that fetch and must run before the next call and
before a CUDA graph capture ends.

Same arithmetic as ``torch.ops.symm_mem.fused_matmul_reduce_scatter``: the same ``world`` GEMMs, operands and
shapes, each rounded to the output dtype, summed by the same ``reduce_partials`` in rank order; only the rank
that runs each GEMM changes: bit-identical.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_workspaces: Dict[Tuple, "SPShippedMatmulWorkspace"] = {}


def _symm_mem():
    import torch.distributed._symmetric_memory as symm_mem

    return symm_mem


class SPShippedMatmulWorkspace:
    """Symmetric slots of one rank (input, weight slice, next weight slice) and its local staging."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        rows: int,
        in_features: int,
        out_features: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        symm_mem = _symm_mem()
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        # Whole shards, made for the model's largest prefill batch: it does not grow.
        self.capacity = max(1, -(-rows // self.world)) * self.world
        shard_rows = self.capacity // self.world
        weight_shape = (out_features, in_features)
        weight_elements = out_features * in_features
        input_elements = self.capacity * in_features
        # One symmetric allocation: [input rows | weight slice | weight slice of the next call].
        self.storage = symm_mem.empty(
            (input_elements + 2 * weight_elements,), dtype=dtype, device=device
        )
        self.handle = symm_mem.rendezvous(self.storage, group)
        self.input = self.storage[:input_elements].view(self.capacity, in_features)
        self.weights = tuple(
            self.storage[
                input_elements + i * weight_elements :
                input_elements + (i + 1) * weight_elements
            ].view(weight_shape)
            for i in range(2)
        )
        self.peer_inputs = tuple(
            self.handle.get_buffer(r, (self.capacity, in_features), dtype)
            for r in range(self.world)
        )
        self.peer_weights = tuple(
            tuple(
                self.handle.get_buffer(
                    r,
                    weight_shape,
                    dtype,
                    storage_offset=input_elements + i * weight_elements,
                )
                for r in range(self.world)
            )
            for i in range(2)
        )
        # Fetched: the peers' inputs for this rank's rows and two sets of weight slices (in use, next).
        self.staged_inputs = torch.empty(
            (self.world, shard_rows, in_features), dtype=dtype, device=device
        )
        self.staged_weights = tuple(
            torch.empty((self.world, *weight_shape), dtype=dtype, device=device)
            for _ in range(2)
        )
        # The weight behind staged_weights[staged_set], and whether its fetch may still run.
        self.staged_for: Optional[torch.Tensor] = None
        self.staged_set = 0
        self.prefetch_pending = False
        self.side_stream = torch.cuda.Stream(device=device)
        self.handle.barrier(channel=0)

    def barrier(self, channel: int) -> None:
        self.handle.barrier(channel=channel)


def shipping_pays(rows: int, world: int, in_features: int, out_features: int) -> bool:
    """Whether fetching the operands moves fewer bytes than reduce-scattering the partials."""
    shard_rows = rows // world
    return (out_features + shard_rows) * in_features < shard_rows * out_features


def join_shipped_prefetch() -> None:
    """Order the current stream after the weight slices still being fetched for the next shipped call."""
    for ws in _workspaces.values():
        if ws.prefetch_pending:
            torch.cuda.current_stream().wait_stream(ws.side_stream)
            ws.prefetch_pending = False


def sp_shipped_matmul_workspace(
    group: dist.ProcessGroup, rows: int, weight: torch.Tensor
) -> Optional[SPShippedMatmulWorkspace]:
    """The workspace for ``rows`` input rows of ``x @ weight.T`` on ``group``; None if unavailable.

    Created and grown outside CUDA-graph capture only. Depends on shapes and on whether the stream is
    capturing, so every rank decides alike.
    """
    out_features, in_features = weight.shape
    key = (group, in_features, out_features, weight.dtype, weight.device)
    ws = _workspaces.get(key)
    if ws is None or rows > ws.capacity:
        if torch.cuda.is_current_stream_capturing():
            return None
        if ws is not None:
            # Peer mappings must stay alive until all ranks stop reading them.
            ws.barrier(0)
            torch.cuda.current_stream().synchronize()
        ws = SPShippedMatmulWorkspace(
            group, rows, in_features, out_features, weight.dtype, weight.device
        )
        _workspaces[key] = ws
        if ws.rank == 0:
            logger.info(
                "SP shipped matmul workspace: %d rows, [%d, %d] weight slices, %.1f MB symmetric per rank",
                ws.capacity,
                out_features,
                in_features,
                ws.storage.numel() * ws.storage.element_size() / 2**20,
            )
    return ws


def shipped_matmul_reduce_scatter(
    x: torch.Tensor,
    weight: torch.Tensor,
    ws: SPShippedMatmulWorkspace,
    next_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``reduce_scatter(x @ weight.T, sum, dim 0)`` for this rank's ``[M, K_local]`` input of a row-parallel linear.

    ``M`` must be a multiple of the group size; returns this rank's ``[M / world, N]`` shard. Every rank
    must call this at the same point with the same shapes. ``next_weight`` is the weight of the next call
    on this workspace (same shape), if known: its peer slices are fetched during this call.
    """
    symm_mem = _symm_mem()
    world, rank = ws.world, ws.rank
    num_rows = x.shape[0]
    rows = num_rows // world
    main_stream = torch.cuda.current_stream()
    side_stream = ws.side_stream
    if ws.prefetch_pending:
        main_stream.wait_stream(side_stream)
        ws.prefetch_pending = False
    # Were `weight`'s peer slices fetched by the previous call? Python state: every rank takes the same
    # path, and a CUDA graph captures its capture pass's path, in which the previous call ran too.
    have_weights = ws.staged_for is weight
    current, upcoming = ws.staged_set, 1 - ws.staged_set
    staged_weights = ws.staged_weights[current]

    # Publish this rank's operands. After the first barrier no rank is inside its previous call, so no
    # slot is read while rewritten; after the second every rank's operands are in place.
    ws.barrier(0)
    ws.input[:num_rows].copy_(x)
    if not have_weights:
        ws.weights[current].copy_(weight)
    if next_weight is not None:
        ws.weights[upcoming].copy_(next_weight)
    ws.barrier(1)
    side_stream.wait_stream(main_stream)

    partials = x.new_empty((world, rows, weight.shape[0]))
    own_rows = slice(rank * rows, (rank + 1) * rows)
    sources = [(rank + step) % world for step in range(1, world)]
    arrived = []
    with torch.cuda.stream(side_stream):
        # P2P copies do not occupy the SMs: this call's operands first, one source after the other, then
        # the next call's weight slices while the GEMMs below run.
        for source in sources:
            if not have_weights:
                staged_weights[source].copy_(ws.peer_weights[current][source])
            ws.staged_inputs[source, :rows].copy_(ws.peer_inputs[source][own_rows])
            event = torch.cuda.Event()
            event.record(side_stream)
            arrived.append(event)
        if next_weight is not None:
            for source in sources:
                ws.staged_weights[upcoming][source].copy_(
                    ws.peer_weights[upcoming][source]
                )
    # The partial of this rank's own slice needs no transfer; the others follow their operands.
    torch.mm(x[own_rows], weight.t(), out=partials[rank])
    for source, event in zip(sources, arrived):
        main_stream.wait_event(event)
        torch.mm(
            ws.staged_inputs[source, :rows],
            staged_weights[source].t(),
            out=partials[source],
        )
    # This call's operands have arrived (the events above); the next call's weight slices may still be
    # on their way and are joined later.
    ws.prefetch_pending = next_weight is not None
    ws.staged_for = next_weight
    ws.staged_set = upcoming

    reduce_partials = getattr(symm_mem, "reduce_partials", None)
    if reduce_partials is None:
        return torch.sum(partials, dim=0)
    return reduce_partials(
        partials, dim=0, reduce_op="sum", output_dtype=x.dtype, group_size=world
    )


class SPGatheredMatmulWorkspace:
    """Symmetric input slot of one rank and local staging of the peers' shards."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        rows: int,
        in_features: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        symm_mem = _symm_mem()
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        # Rows of one rank's shard, as the model asks for its largest prefill batch.
        self.capacity = max(rows, 1)
        self.storage = symm_mem.empty(
            (self.capacity, in_features), dtype=dtype, device=device
        )
        self.handle = symm_mem.rendezvous(self.storage, group)
        self.peer_inputs = tuple(
            self.handle.get_buffer(r, (self.capacity, in_features), dtype)
            for r in range(self.world)
        )
        self.gathered = torch.empty(
            (self.world, self.capacity, in_features), dtype=dtype, device=device
        )
        self.side_stream = torch.cuda.Stream(device=device)
        self.handle.barrier(channel=0)

    def barrier(self, channel: int) -> None:
        self.handle.barrier(channel=channel)


_gather_workspaces: Dict[Tuple, SPGatheredMatmulWorkspace] = {}


def sp_gathered_matmul_workspace(
    group: dist.ProcessGroup, rows: int, like: torch.Tensor
) -> Optional[SPGatheredMatmulWorkspace]:
    """The workspace for shards of ``rows`` rows shaped like ``like`` on ``group``; None if unavailable.

    Created and grown outside CUDA-graph capture only, like ``sp_shipped_matmul_workspace``.
    """
    key = (group, like.shape[1], like.dtype, like.device)
    ws = _gather_workspaces.get(key)
    if ws is None or rows > ws.capacity:
        if torch.cuda.is_current_stream_capturing():
            return None
        if ws is not None:
            ws.barrier(0)
            torch.cuda.current_stream().synchronize()
        ws = SPGatheredMatmulWorkspace(group, rows, like.shape[1], like.dtype, like.device)
        _gather_workspaces[key] = ws
    return ws


def gathered_matmul(
    x: torch.Tensor, weight: torch.Tensor, ws: SPGatheredMatmulWorkspace
) -> torch.Tensor:
    """``all_gather(x, dim 0) @ weight.T`` for this rank's ``[M / world, K]`` shard of a column-parallel linear.

    The GEMMs of ``torch.ops.symm_mem.fused_all_gather_matmul`` (one per rank's shard, same operands and
    shapes); each follows its shard's fetch on a side stream, with two barriers per call, not one per step.
    Every rank must call this at the same point with the same shapes.
    """
    world, rank = ws.world, ws.rank
    rows = x.shape[0]
    main_stream = torch.cuda.current_stream()
    side_stream = ws.side_stream
    # Two barriers, as in shipped_matmul_reduce_scatter: the slot is free, then every shard is in place.
    ws.barrier(0)
    ws.storage[:rows].copy_(x)
    ws.barrier(1)
    side_stream.wait_stream(main_stream)

    out = x.new_empty((world * rows, weight.shape[0]))
    sources = [(rank + step) % world for step in range(1, world)]
    arrived = []
    with torch.cuda.stream(side_stream):
        for source in sources:
            ws.gathered[source, :rows].copy_(ws.peer_inputs[source][:rows])
            event = torch.cuda.Event()
            event.record(side_stream)
            arrived.append(event)
    torch.mm(x, weight.t(), out=out[rank * rows : (rank + 1) * rows])
    for source, event in zip(sources, arrived):
        main_stream.wait_event(event)
        torch.mm(
            ws.gathered[source, :rows],
            weight.t(),
            out=out[source * rows : (source + 1) * rows],
        )
    return out
