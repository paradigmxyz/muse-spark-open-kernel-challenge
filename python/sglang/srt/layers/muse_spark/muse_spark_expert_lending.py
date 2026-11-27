"""Per-pass expert lending for sequence-parallel prefill with rank-local experts.

Per layer, the busiest ranks lend packed experts to the idlest, which copy the weights
from the owners' tables and take some of the routes by row index. Each route is still
computed once, by the same kernel and weights.
"""

from __future__ import annotations

import functools
from typing import Optional

import msgspec
import numpy as np
import torch

from sglang.kernels.ops.communication.all_reduce import IPCManager
from sglang.kernels.ops.moe import muse_spark_expert_lending as lending_ops
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as experts_kernel
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer, tensor_from_pointer

_SPLIT_UNITS = lending_ops.SPLIT_UNITS
# Arbitrary; twice what one donor may lend.
_MAX_LOANS = 8
_MAX_LENT_PER_RANK = lending_ops.MAX_LENT_EXPERTS
_MAX_BORROWED_PER_RANK = lending_ops.MAX_BORROWED_EXPERTS
# Four 128-route passes; from a time model on recorded routing.
_MIN_MOVED_ROUTES = 512
# The borrowed call's fixed cost in routes of expert work (measured), once per borrower.
_BORROWED_CALL_ROUTES = 512


class Loan(msgspec.Struct, frozen=True):
    expert: int  # physical expert id
    donor: int
    borrower: int
    # Rows with index % _SPLIT_UNITS below this go to the borrower.
    split: int
    routes: int


def plan_loans(counts: np.ndarray, *, num_ranks: int) -> list[Loan]:
    """Loans for one layer from its routes per physical expert and row unit
    (``[num_experts, _SPLIT_UNITS]``); greedy, in integers: the same plan on every rank."""
    # taken[rank][local][split - 1]: the routes a split moves to the borrower.
    taken = counts.reshape(num_ranks, -1, _SPLIT_UNITS).cumsum(axis=2).tolist()
    experts_per_rank = len(taken[0])
    load = [sum(expert[-1] for expert in rank) for rank in taken]
    lends = [0] * num_ranks
    hosts = [0] * num_ranks
    lent: set[int] = set()
    loans: list[Loan] = []
    for _ in range(_MAX_LOANS):
        donors = [rank for rank in range(num_ranks) if lends[rank] < _MAX_LENT_PER_RANK]
        if not donors:
            break
        donor = max(donors, key=lambda rank: (load[rank], -rank))
        borrowers = [
            rank
            for rank in range(num_ranks)
            if hosts[rank] < _MAX_BORROWED_PER_RANK and rank != donor
        ]
        if not borrowers:
            break
        borrower = min(borrowers, key=lambda rank: (load[rank], rank))
        # Twice the routes to move, once the borrower has paid for its extra call.
        charge = 0 if hosts[borrower] else _BORROWED_CALL_ROUTES
        gap = load[donor] - load[borrower] - charge
        best: Optional[tuple[int, int, int, int]] = None
        for local, by_split in enumerate(taken[donor]):
            expert = donor * experts_per_rank + local
            count = by_split[-1]
            if count == 0 or expert in lent:
                continue
            # The split that fits evenly spread routes; its exact routes decide.
            split = min(_SPLIT_UNITS, (_SPLIT_UNITS * gap + count) // (2 * count))
            if split <= 0:
                continue
            moved = by_split[split - 1]
            # Unevenly spread routes can exceed the gap: no uphill loans.
            if moved > gap:
                continue
            error = abs(gap - 2 * moved)
            if best is None or error < best[0]:
                best = (error, expert, split, moved)
        if best is None or best[3] < _MIN_MOVED_ROUTES:
            break
        _, expert, split, moved = best
        loans.append(
            Loan(
                expert=expert,
                donor=donor,
                borrower=borrower,
                split=split,
                routes=moved,
            )
        )
        lent.add(expert)
        lends[donor] += 1
        hosts[borrower] += 1
        load[donor] -= moved
        load[borrower] += moved + charge
    return loans


class _Scratch(msgspec.Struct):
    # Packed-layout rows, one per borrowed expert, and every slot's scales.
    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    readback: torch.cuda.Stream
    pull: torch.cuda.Stream


@functools.cache
def _scratch(device_index: int, w13_shape: tuple[int, ...], w2_shape: tuple[int, ...]):
    device = torch.device("cuda", device_index)
    rows = _MAX_BORROWED_PER_RANK
    slots = w13_shape[0]
    return _Scratch(
        w13=torch.empty((rows, *w13_shape[1:]), dtype=torch.uint8, device=device),
        w2=torch.empty((rows, *w2_shape[1:]), dtype=torch.uint8, device=device),
        w13_scale=torch.ones(slots, dtype=torch.float32, device=device),
        w2_scale=torch.ones(slots, dtype=torch.float32, device=device),
        readback=torch.cuda.Stream(device=device),
        pull=torch.cuda.Stream(device=device),
    )


def scratch_for(experts) -> _Scratch:
    return _scratch(
        device_index=experts.experts_w13.device.index,
        w13_shape=tuple(experts.experts_w13.shape),
        w2_shape=tuple(experts.experts_w2.shape),
    )


class PendingCounts(msgspec.Struct):
    counts: torch.Tensor
    ready: torch.cuda.Event


def count_routes(topk_ids: torch.Tensor, num_experts: int) -> PendingCounts:
    """Start counting a layer's routes (``topk_ids`` int32 ``[rows, 8]``) per physical
    expert and row unit; `read_counts` does not wait for later stream work."""
    counts = lending_ops.route_histogram(topk_ids, num_experts=num_experts)
    return PendingCounts(
        counts=counts, ready=torch.cuda.current_stream().record_event()
    )


def read_counts(pending: PendingCounts, readback: torch.cuda.Stream) -> np.ndarray:
    readback.wait_event(pending.ready)
    with torch.cuda.stream(readback):
        return pending.counts.cpu().numpy()


@functools.cache
def _ipc_manager() -> IPCManager:
    # Destroying it unmaps every peer's tables: it lives as long as the process.
    return IPCManager()


@torch.no_grad()
def prepare(experts) -> None:
    """Give this rank every rank's expert scales and packed tables (peers' via CUDA IPC).
    Collective; run while the weights load: its scratch must predate KV pool sizing."""
    tp_group = get_parallel().tp_group
    tables = [experts.experts_w13.data, experts.experts_w2.data]
    pointers = [table.data_ptr() for table in tables]
    if any(is_vmm_pointer(pointer) for pointer in pointers):
        raise RuntimeError(
            "--layernorm-sp-lend-experts reads the peers' expert weights through "
            "CUDA IPC, which expandable_segments allocations do not support"
        )
    manager = _ipc_manager()
    local = (
        [
            (list(handle), int(offset))
            for handle, offset in manager.batch_get_handles(pointers)
        ],
        experts.experts_w13_scale.tolist(),
        experts.experts_w2_scale.tolist(),
    )
    gathered = [None] * tp_group.world_size
    torch.distributed.all_gather_object(gathered, local, group=tp_group.cpu_group)
    peers = []
    for rank, (handles, _, _) in enumerate(gathered):
        if rank == tp_group.rank_in_group:
            peers.append(tables)
            continue
        peers.append(
            [
                tensor_from_pointer(
                    pointer=pointer,
                    nbytes=table.numel() * table.element_size(),
                    shape=tuple(table.shape),
                    dtype=table.dtype,
                    device_id=table.device.index,
                )
                for pointer, table in zip(manager.batch_open_handles(handles), tables)
            ]
        )
    experts.experts_w13_peers = [w13 for w13, _ in peers]
    experts.experts_w2_peers = [w2 for _, w2 in peers]
    scale = experts.experts_w13_scale
    experts.experts_w13_scale_all = scale.new_tensor(
        [value for _, w13_scale, _ in gathered for value in w13_scale]
    )
    experts.experts_w2_scale_all = scale.new_tensor(
        [value for _, _, w2_scale in gathered for value in w2_scale]
    )
    scratch = scratch_for(experts)
    # Touch every peer table: peer access to a mapping is set up at its first use,
    # else at the first loan from that rank.
    for rank, (w13, w2) in enumerate(peers):
        if rank != tp_group.rank_in_group:
            scratch.w13[0, 0, 0].copy_(w13[0, 0, 0])
            scratch.w2[0, 0, 0].copy_(w2[0, 0, 0])
    lending_ops.load_kernels()


def _pull(borrowed: list[Loan], *, experts, scratch: _Scratch) -> torch.cuda.Event:
    """Start copying loan ``j``'s packed weights into scratch slot ``j`` on the pull
    stream; returns the copies' event."""
    experts_per_rank = experts.experts_w13.shape[0]
    # Behind all issued work: the last borrowed call is then done with the tables.
    scratch.pull.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(scratch.pull):
        for slot, loan in enumerate(borrowed):
            local = loan.expert - loan.donor * experts_per_rank
            scratch.w13[slot].copy_(experts.experts_w13_peers[loan.donor][local])
            scratch.w2[slot].copy_(experts.experts_w2_peers[loan.donor][local])
        arrived = scratch.pull.record_event()
    for slot, loan in enumerate(borrowed):
        scratch.w13_scale[slot] = experts.experts_w13_scale_all[loan.expert]
        scratch.w2_scale[slot] = experts.experts_w2_scale_all[loan.expert]
    return arrived


def _borrowed_outputs(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    borrowed: list[Loan],
    num_slots: int,
    scratch: _Scratch,
    post_norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row indices and borrowed-expert outputs of the rows this rank took over, in
    ``num_slots`` slots (a host-known bound), zeros after."""
    rows, ids, weights = lending_ops.pack_borrowed_rows(
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        borrowed=[(loan.expert, loan.split) for loan in borrowed],
        num_slots=num_slots,
    )
    outputs = experts_kernel.muse_spark_nvfp4_experts(
        hidden_states=hidden_states.index_select(0, rows),
        topk_ids=ids,
        topk_weights=weights,
        w13=scratch.w13,
        w2=scratch.w2,
        w13_scale=scratch.w13_scale,
        w2_scale=scratch.w2_scale,
        post_norm_weight=post_norm_weight,
        local_start=0,
    )
    return rows, outputs


def run_experts(
    *,
    experts,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    post_norm_weight: torch.Tensor,
    loans: list[Loan],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """This rank's partial sums over ``hidden_states`` ``[rows, hidden]``, into ``out`` if
    given: its experts minus the routes it lent, plus those it took over."""
    rank = get_parallel().tp_group.rank_in_group
    scratch = scratch_for(experts)
    borrowed = [loan for loan in loans if loan.borrower == rank]
    arrived = _pull(borrowed, experts=experts, scratch=scratch) if borrowed else None
    hidden_states = hidden_states.contiguous()
    topk_weights = topk_scores.to(torch.float32).contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    lent = [(loan.expert, loan.split) for loan in loans if loan.donor == rank]
    own_ids = lending_ops.mask_lent_routes(topk_ids=ids, lent=lent) if lent else ids
    partial = experts_kernel.muse_spark_nvfp4_experts(
        hidden_states=hidden_states,
        topk_ids=own_ids,
        topk_weights=topk_weights,
        w13=experts.experts_w13,
        w2=experts.experts_w2,
        w13_scale=experts.experts_w13_scale,
        w2_scale=experts.experts_w2_scale,
        post_norm_weight=post_norm_weight,
        local_start=experts.local_expert_offset,
        out=out,
    )
    if not borrowed:
        return partial
    main = torch.cuda.current_stream()
    main.wait_event(arrived)
    rows, outputs = _borrowed_outputs(
        hidden_states=hidden_states,
        topk_ids=ids,
        topk_weights=topk_weights,
        borrowed=borrowed,
        # Exact with one loan; rows holding both borrowed experts take one slot.
        num_slots=sum(loan.routes for loan in borrowed),
        scratch=scratch,
        post_norm_weight=post_norm_weight,
    )
    return partial.index_add_(0, rows, outputs)
