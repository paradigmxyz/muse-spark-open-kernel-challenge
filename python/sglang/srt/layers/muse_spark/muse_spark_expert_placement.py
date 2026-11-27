# Modified by EdDiboi, 2026-11-13: new file. Runtime re-placement of the Muse Spark
# NVFP4 experts over the EP ranks, from routes counted in prefill forwards.
"""Runtime re-placement of Muse Spark's NVFP4 routed experts over the EP ranks.

Without an A2A backend every EP rank runs its experts on all tokens, so the rank with
the most routes sets each MoE layer's time. Prefill forwards count the routes; at
growing token counts all ranks re-pack the experts with the stock balanced packing (no
replicas), send the weights of each expert that changes rank over NCCL point-to-point,
and update the global-to-local map in place, so captured CUDA graphs stay valid.
Weights, kernels and the math of each route are unchanged, and the BF16 expert layers
keep their placement. Only the rank that computes a route changes, which regroups the
BF16 partial sums before the cross-rank reduce, as with stock EPLB. A decision is
checked and agreed by all ranks before the
first byte moves: a failure there keeps the placement and stops re-placement, and a
move that fails on any rank raises on every rank.

Stock EPLB (--enable-eplb) is not used for Muse Spark. It forces the expert
distribution recorder into stat mode and sets the dynamic dispatch algorithm, and its
rebalance calls model hooks that Muse Spark does not have.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.eplb.eplb_algorithms.deepseek import balanced_packing
from sglang.srt.runtime_context import get_exec, get_flags, get_parallel
from sglang.srt.utils.common import get_available_gpu_memory

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

logger = logging.getLogger(__name__)

# Prefill forwards of at least this many tokens are counted: re-placement serves large
# prefills, whose MoE layers wait on the rank with the most routes. Arbitrary.
MIN_COUNTED_TOKENS = 1024
# Counted prefill tokens before the first decision: enough to show the routing skew,
# few enough to act on it early. Arbitrary.
FIRST_DECISION_TOKENS = 65536
# Each later decision waits for this many times the counted tokens of the one before,
# so decisions and moves stay rare in a long run. Arbitrary.
DECISION_GROWTH = 4
# Weights move only if the re-pack cuts the busiest-rank routes summed over the layers
# by MIN_GAIN, and only in layers whose own busiest rank drops by LAYER_MIN_GAIN;
# arbitrary margins over count noise and the cost of a move.
MIN_GAIN = 0.05
LAYER_MIN_GAIN = 0.02
# Once experts have moved, a re-pack must clear this many times both margins: when
# popularity varies by conversation, re-packing the whole history again shows in-sample
# gains that new conversations do not see. Arbitrary; checked on a CPU model of routing
# whose expert popularity varies by conversation.
LATER_MARGIN_FACTOR = 2
# Experts a rank receives per point-to-point batch; this sizes its receive buffer
# (about 28 MB per Muse Spark NVFP4 expert). Arbitrary.
MAX_EXPERTS_IN_FLIGHT = 8
# Smaller batches at startup, so that the self-test crosses batch boundaries.
SELF_TEST_IN_FLIGHT = 3
# Arbitrary; the self-test takes well under a second, so this only turns a hang into an
# error.
SELF_TEST_TIMEOUT_S = 120.0
# The tensors that move with an expert: the six that Marlin and both SM90 NVFP4 engines
# read, and the checkpoint's input scales (unused by Marlin, kept with their expert).
EXPERT_TENSORS = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_scale_2",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_scale_2",
    "gate_up_proj_input_scale",
    "down_proj_input_scale",
)
DISABLE_HINT = "set SGLANG_ENABLE_MUSE_SPARK_EXPERT_REPLACEMENT=0 to skip it"

# (is_send, tensor, peer rank in the group) for one point-to-point batch.
P2pOps = List[Tuple[bool, torch.Tensor, int]]

# For startup_note(): the off reason or the self-test line, and the live rebalancer.
_note = ""
_live: Optional[ExpertRebalancer] = None


class ExpertPlacementDeviceError(RuntimeError):
    """A move of expert weights failed or hung on some rank; the weights may be half
    moved, so serving cannot go on."""


class ExpertMove(msgspec.Struct, frozen=True):
    """One expert's weights moving from a rank's slot to a slot on another rank."""

    expert: int
    src_rank: int
    src_slot: int
    dst_rank: int
    dst_slot: int


class LayerMoves(msgspec.Struct, frozen=True):
    layer: int
    # The expert in each (rank, slot), rank-major, after the moves.
    placement: Tuple[int, ...]
    # Point-to-point batches in issue order.
    batches: Tuple[Tuple[ExpertMove, ...], ...]
    busiest_before: int
    busiest_after: int


class RebalancePlan(msgspec.Struct, frozen=True):
    layers: Tuple[LayerMoves, ...]
    # Busiest-rank routes summed over all layers, before and after the moves.
    busiest_before: int
    busiest_after: int
    total_routes: int


def startup_note() -> str:
    """The self-test line, and what has been counted and moved so far."""
    rebalancer = _live
    if rebalancer is None:
        return _note
    return "%s; %d prefill tokens counted, %d decisions, %d expert moves so far" % (
        _note,
        rebalancer.counted_tokens,
        rebalancer.decisions,
        rebalancer.moved_experts,
    )


def is_counted_mode(forward_mode: ForwardMode) -> bool:
    """The forward modes whose tokens and routes are counted: EXTEND, MIXED and
    SPLIT_PREFILL, not decode, target verify or draft extends."""
    return forward_mode.is_extend_or_draft_extend_or_mixed()


# ---- placement planning (host only, the same result on every rank) ----------------


def local_expert_map(
    *, placement: Sequence[int], rank: int, slots_per_rank: int
) -> List[int]:
    """Global expert id -> this rank's slot, -1 for the experts of other ranks."""
    table = [-1] * len(placement)
    for slot in range(slots_per_rank):
        table[placement[rank * slots_per_rank + slot]] = slot
    return table


def rank_loads(
    *, placement: Sequence[int], load: Sequence[int], num_ranks: int
) -> List[int]:
    slots = len(placement) // num_ranks
    return [
        sum(load[expert] for expert in placement[rank * slots : (rank + 1) * slots])
        for rank in range(num_ranks)
    ]


def match_packs_to_ranks(overlap: Sequence[Sequence[int]]) -> List[int]:
    """The rank of each pack that maximizes the summed overlap (exact, over subsets).

    ``overlap[pack][rank]`` counts the pack's experts that the rank holds now. Ties go
    to the assignment found first, scanning packs and ranks in ascending order.
    """
    num = len(overlap)
    best = [-1] * (1 << num)
    choice = [-1] * (1 << num)
    best[0] = 0
    for mask in range(1 << num):
        pack = bin(mask).count("1")
        if best[mask] < 0 or pack == num:
            continue
        for rank in range(num):
            if mask >> rank & 1:
                continue
            value = best[mask] + overlap[pack][rank]
            if value > best[mask | 1 << rank]:
                best[mask | 1 << rank] = value
                choice[mask | 1 << rank] = rank
    ranks = [0] * num
    mask = (1 << num) - 1
    for pack in reversed(range(num)):
        ranks[pack] = choice[mask]
        mask ^= 1 << choice[mask]
    return ranks


def owners_from_packs(
    *, packs: Sequence[int], placement: Sequence[int], num_ranks: int
) -> List[int]:
    """The rank of each expert: its pack's rank under the overlap matching."""
    slots = len(placement) // num_ranks
    overlap = [[0] * num_ranks for _ in range(num_ranks)]
    for index, expert in enumerate(placement):
        overlap[packs[expert]][index // slots] += 1
    pack_rank = match_packs_to_ranks(overlap)
    return [pack_rank[pack] for pack in packs]


def _move_cycles(
    outgoing: Sequence[Sequence[Tuple[int, int, int, int]]],
) -> List[List[Tuple[int, int, int, int]]]:
    """Splits the moves (expert, src rank, src slot, dst rank) into cycles over ranks.

    Every rank sends as many experts as it receives, so a walk from rank to rank
    always closes; each cycle visits a rank at most once.
    """
    queues = [collections.deque(sorted(moves)) for moves in outgoing]
    cycles = []
    for start in range(len(queues)):
        while queues[start]:
            ranks, path, position = [start], [], {start: 0}
            rank = start
            while True:
                move = queues[rank].popleft()
                path.append(move)
                rank = move[3]
                if rank not in position:
                    position[rank] = len(ranks)
                    ranks.append(rank)
                    continue
                first = position[rank]
                cycles.append(path[first:])
                for dropped in ranks[first + 1 :]:
                    del position[dropped]
                del ranks[first + 1 :]
                del path[first:]
                if not path:
                    break
    return cycles


def schedule_moves(
    *,
    placement: Sequence[int],
    owners: Sequence[int],
    num_ranks: int,
    max_in_flight: int,
) -> Tuple[List[int], List[List[ExpertMove]]]:
    """Slots and point-to-point batches that give every expert its owner rank.

    Experts that keep their rank keep their slot. Each cycle of moves goes into one
    batch: every rank on it sends one expert and receives one into the slot it just
    emptied, and a rank receives at most ``max_in_flight`` experts per batch.
    """
    slots = len(placement) // num_ranks
    held = [0] * num_ranks
    for owner in owners:
        held[owner] += 1
    if held != [slots] * num_ranks:
        raise ValueError("every rank must own %d experts, got %s" % (slots, held))
    outgoing = [[] for _ in range(num_ranks)]
    for index, expert in enumerate(placement):
        rank, slot = divmod(index, slots)
        if owners[expert] != rank:
            outgoing[rank].append((expert, rank, slot, owners[expert]))
    new_placement = list(placement)
    batches: List[List[ExpertMove]] = []
    received: List[List[int]] = []
    for cycle in _move_cycles(outgoing):
        moves = [
            ExpertMove(
                expert=expert,
                src_rank=src_rank,
                src_slot=src_slot,
                dst_rank=dst_rank,
                dst_slot=cycle[(index + 1) % len(cycle)][2],
            )
            for index, (expert, src_rank, src_slot, dst_rank) in enumerate(cycle)
        ]
        for batch, counts in zip(batches, received):
            if all(counts[move.dst_rank] < max_in_flight for move in moves):
                break
        else:
            batch, counts = [], [0] * num_ranks
            batches.append(batch)
            received.append(counts)
        batch.extend(moves)
        for move in moves:
            counts[move.dst_rank] += 1
            new_placement[move.dst_rank * slots + move.dst_slot] = move.expert
    return new_placement, batches


def invert_batches(
    batches: Sequence[Sequence[ExpertMove]],
) -> List[List[ExpertMove]]:
    """The batches that move every expert back to its old slot."""
    return [
        [
            ExpertMove(
                expert=move.expert,
                src_rank=move.dst_rank,
                src_slot=move.dst_slot,
                dst_rank=move.src_rank,
                dst_slot=move.src_slot,
            )
            for move in batch
        ]
        for batch in batches
    ]


def check_moves(
    *,
    before: Sequence[int],
    after: Sequence[int],
    batches: Sequence[Sequence[ExpertMove]],
    num_ranks: int,
    max_in_flight: int,
) -> None:
    """Replays ``batches`` as move_expert_slices runs them; raises if one is unsafe.

    Sends read their slots at the start of a batch and receives are copied to their
    slots after it, so a slot may be written only once its old expert has been sent.
    """
    slots = len(before) // num_ranks
    state = list(before)
    # Slots whose expert has yet to be sent.
    unsent = {m.src_rank * slots + m.src_slot for batch in batches for m in batch}
    moved = set()
    for batch in batches:
        received = [0] * num_ranks
        writes = {}
        for move in batch:
            src = move.src_rank * slots + move.src_slot
            dst = move.dst_rank * slots + move.dst_slot
            if move.src_rank == move.dst_rank or move.expert in moved:
                raise ValueError("expert %d moves twice or in place" % move.expert)
            if state[src] != move.expert or dst in writes:
                raise ValueError("expert %d: stale source or two writes" % move.expert)
            moved.add(move.expert)
            writes[dst] = move.expert
            received[move.dst_rank] += 1
        unsent -= {move.src_rank * slots + move.src_slot for move in batch}
        if max(received) > max_in_flight or any(dst in unsent for dst in writes):
            raise ValueError("a batch overfills a buffer or overwrites an unsent slot")
        for dst, expert in writes.items():
            state[dst] = expert
    if state != list(after):
        raise ValueError("the batches do not produce the new placement")


def plan_rebalance(
    *,
    loads: Sequence[Sequence[int]],
    placements: Sequence[Sequence[int]],
    num_ranks: int,
    max_in_flight: int,
    min_gain: float = MIN_GAIN,
    layer_min_gain: float = LAYER_MIN_GAIN,
) -> RebalancePlan:
    """A full re-pack of every layer from its per-expert route counts.

    Each layer is packed with the stock balanced packing and its packs are matched to
    the ranks by overlap; a layer moves only if its busiest rank drops by
    ``layer_min_gain``, and nothing moves unless the summed busiest-rank routes drop by
    ``min_gain``.
    """
    pack_index, _ = balanced_packing(
        torch.tensor(loads, dtype=torch.int64), num_packs=num_ranks
    )
    layers = []
    before_total = after_total = total_routes = 0
    for layer, (load, placement, packs) in enumerate(
        zip(loads, placements, pack_index.tolist())
    ):
        before = max(rank_loads(placement=placement, load=load, num_ranks=num_ranks))
        owners = owners_from_packs(
            packs=packs, placement=placement, num_ranks=num_ranks
        )
        after_loads = [0] * num_ranks
        for expert, owner in enumerate(owners):
            after_loads[owner] += load[expert]
        after = max(after_loads)
        total_routes += sum(load)
        before_total += before
        if after >= before * (1 - layer_min_gain):
            after_total += before
            continue
        new_placement, batches = schedule_moves(
            placement=placement,
            owners=owners,
            num_ranks=num_ranks,
            max_in_flight=max_in_flight,
        )
        layers.append(
            LayerMoves(
                layer=layer,
                placement=tuple(new_placement),
                batches=tuple(tuple(batch) for batch in batches),
                busiest_before=before,
                busiest_after=after,
            )
        )
        after_total += after
    if after_total >= before_total * (1 - min_gain):
        layers, after_total = [], before_total
    return RebalancePlan(
        layers=tuple(layers),
        busiest_before=before_total,
        busiest_after=after_total,
        total_routes=total_routes,
    )


def plan_digest(plan: RebalancePlan) -> int:
    """A 56-bit digest of the plan, to check that every rank made the same one."""
    data = hashlib.blake2b(msgspec.msgpack.encode(plan), digest_size=7).digest()
    return int.from_bytes(data, "little")


def rotation_moves(
    *, num_ranks: int, slots_per_rank: int, max_in_flight: int
) -> Tuple[List[int], List[List[ExpertMove]]]:
    """The self-test's moves: slot j-1 of every rank goes to rank + j, for each j."""
    placement = list(range(num_ranks * slots_per_rank))
    owners = [index // slots_per_rank for index in placement]
    for offset in range(1, min(num_ranks - 1, slots_per_rank) + 1):
        for rank in range(num_ranks):
            owners[rank * slots_per_rank + offset - 1] = (rank + offset) % num_ranks
    return schedule_moves(
        placement=placement,
        owners=owners,
        num_ranks=num_ranks,
        max_in_flight=max_in_flight,
    )


def recv_slot_lists(
    batches: Sequence[Sequence[ExpertMove]], *, rank: int
) -> List[List[int]]:
    """Per batch, the slots this rank receives into, in receive order."""
    return [
        [move.dst_slot for move in batch if move.dst_rank == rank] for batch in batches
    ]


# ---- weights on the device ---------------------------------------------------------


def expert_tensor_views(experts: Any, *, slots_per_rank: int) -> List[torch.Tensor]:
    """EXPERT_TENSORS of ``experts``, in order, as [slots, bytes] uint8 views."""
    params = dict(experts.named_parameters(recurse=False))
    views = []
    for name in EXPERT_TENSORS:
        param = params.get(name)
        if param is None or param.dim() == 0 or param.shape[0] != slots_per_rank:
            raise ValueError("per-expert tensor %s is missing or not per expert" % name)
        if not param.is_contiguous():
            raise ValueError("per-expert tensor %s is not contiguous" % name)
        views.append(param.data.view(slots_per_rank, -1).view(torch.uint8))
    return views


def unlisted_expert_tensors(experts: Any, *, slots_per_rank: int) -> List[str]:
    """Direct parameters of ``experts`` outside EXPERT_TENSORS with a row per local
    expert: they would not move with their experts."""
    return sorted(
        name
        for name, param in experts.named_parameters(recurse=False)
        if name not in EXPERT_TENSORS
        and param.dim() > 0
        and param.shape[0] == slots_per_rank
    )


def move_expert_slices(
    *,
    views: Sequence[torch.Tensor],
    staging: Sequence[torch.Tensor],
    batches: Sequence[Sequence[ExpertMove]],
    recv_slots: Sequence[torch.Tensor],
    rank: int,
    exchange: Callable[[P2pOps], None],
) -> None:
    """Runs this rank's part of ``batches`` on one layer, in stream order.

    Sends read the slots in place; receives land in ``staging`` and are copied to their
    slots (``recv_slots``, per batch) after the batch. A batch holds whole cycles, so a
    slot is written only after its old expert has been sent.
    """
    for batch, slots in zip(batches, recv_slots):
        ops: P2pOps = []
        received = 0
        for move in batch:
            if move.src_rank == rank:
                for view in views:
                    tensor = view[move.src_slot : move.src_slot + 1]
                    ops.append((True, tensor, move.dst_rank))
            if move.dst_rank == rank:
                for buffer in staging:
                    ops.append((False, buffer[received : received + 1], move.src_rank))
                received += 1
        if ops:
            exchange(ops)
        if received:
            for view, buffer in zip(views, staging):
                view.index_copy_(0, slots, buffer[:received])


def expert_digests(views: Sequence[torch.Tensor]) -> torch.Tensor:
    """[slots, tensors, 2] int64 on the CPU: each slice's byte sum and weighted sum."""
    slots = views[0].shape[0]
    out = torch.empty((slots, len(views), 2), dtype=torch.int64, device=views[0].device)
    for index, view in enumerate(views):
        weights = (
            torch.arange(view.shape[1], dtype=torch.int32, device=view.device) % 65521
            + 1
        )
        for slot in range(slots):
            data = view[slot].to(torch.int32)
            out[slot, index, 0] = data.sum(dtype=torch.int64)
            out[slot, index, 1] = (data * weights).sum(dtype=torch.int64)
    return out.cpu()


def wait_for_device(device: torch.device, what: str) -> None:
    """Polls the queued work instead of synchronizing, so a hang ends with an error."""
    if device.type != "cuda":
        return
    try:
        done = torch.cuda.Event()
        done.record(torch.cuda.current_stream(device))
        deadline = time.monotonic() + SELF_TEST_TIMEOUT_S
        while not done.query():
            if time.monotonic() > deadline:
                raise ExpertPlacementDeviceError(
                    "Muse Spark expert re-placement: %s did not finish in %.0f s "
                    "(device hang); %s" % (what, SELF_TEST_TIMEOUT_S, DISABLE_HINT)
                )
            time.sleep(0.001)
    except ExpertPlacementDeviceError:
        raise
    except Exception as exc:  # a CUDA error here is sticky
        raise ExpertPlacementDeviceError(
            "Muse Spark expert re-placement faulted the CUDA context (%s); %s"
            % (what, DISABLE_HINT)
        ) from exc


def _free_gpu_memory_gb() -> Optional[float]:
    """This rank's free GPU memory in GB, read as for the KV cache sizing; None
    without CUDA or if it cannot be read."""
    try:
        if torch.cuda.is_available():
            return get_available_gpu_memory(
                device="cuda", gpu_id=torch.cuda.current_device()
            )
    except Exception:  # noqa: BLE001 -- only a note field; raising could hang the peers
        pass
    return None


def _timed_ms(device: torch.device, what: str, fn: Callable[[], None]) -> float:
    if device.type != "cuda":
        started = time.perf_counter()
        fn()
        return 1e3 * (time.perf_counter() - started)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    wait_for_device(device, what)
    return start.elapsed_time(end)


class ExpertLoadCounter:
    """This rank's route counts per NVFP4 MoE layer since the last decision (int32).

    ``slot_counts`` counts the routes to this rank's slots; ``expert_counts`` counts
    the global expert ids of this rank's own rows (sequence-parallel forwards).
    """

    def __init__(
        self,
        *,
        num_layers: int,
        num_experts: int,
        slots_per_rank: int,
        device: torch.device,
    ) -> None:
        self.slot_counts = torch.zeros(
            (num_layers, slots_per_rank), dtype=torch.int32, device=device
        )
        self.expert_counts = torch.zeros(
            (num_layers, num_experts), dtype=torch.int32, device=device
        )
        self.bins = torch.arange(num_experts, dtype=torch.int32, device=device)

    def reset(self) -> None:
        self.slot_counts.zero_()
        self.expert_counts.zero_()

    def read(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Both counts as int64 CPU tensors, after the forwards queued so far."""
        return (
            self.slot_counts.to(device="cpu", dtype=torch.int64),
            self.expert_counts.to(device="cpu", dtype=torch.int64),
        )

    def add_hits(self, counts: torch.Tensor, ids: torch.Tensor) -> None:
        """counts[i] += the entries of ids equal to i; -1 is not counted. Fixed shapes
        and no host sync, so CUDA graphs can capture it."""
        hits = ids.reshape(-1, 1) == self.bins[: counts.shape[0]].view(1, -1)
        counts += hits.sum(dim=0, dtype=counts.dtype)


class LayerLoadRecorder:
    """One NVFP4 MoE layer's view of the counter, called with the router's ids in the
    forwards whose mode is_counted_mode accepts."""

    def __init__(self, *, counter: ExpertLoadCounter, layer: int, experts: Any):
        self.counter = counter
        self.layer = layer
        self.experts = experts

    def record(
        self,
        *,
        topk_ids: torch.Tensor,
        ids_are_local: bool,
        sharded: bool,
        num_tokens: int,
    ) -> None:
        """Counts the routes of a forward of ``num_tokens`` tokens on all ranks.

        The branches depend on shapes and flags only, so CUDA graph capture and replay
        agree.
        """
        # Under a prefill CUDA graph num_tokens is the padded size seen at capture; the
        # padding rows are counted on purpose, since the MoE runs them like real rows.
        if num_tokens < MIN_COUNTED_TOKENS:
            return
        if sharded:
            # Global ids of this rank's rows; the decision sums the ranks.
            self.counter.add_hits(self.counter.expert_counts[self.layer], topk_ids)
            return
        if not ids_are_local:
            # Every rank routes every row: count this rank's experts only.
            from sglang.srt.layers.moe.token_dispatcher.standard import (
                _map_topk_ids_to_local_experts,
            )

            topk_ids = _map_topk_ids_to_local_experts(
                topk_ids.to(torch.int32), self.experts._expert_map
            )
        self.counter.add_hits(self.counter.slot_counts[self.layer], topk_ids)


class GroupComm:
    """The rebalancer's collectives on a TP group: control data on the CPU group,
    expert weights point-to-point on the device group."""

    def __init__(self, group: GroupCoordinator) -> None:
        self.group = group
        self.rank = group.rank_in_group
        self.world_size = group.world_size

    def all_reduce(self, tensor: torch.Tensor, *, op: Any) -> None:
        torch.distributed.all_reduce(tensor, op=op, group=self.group.cpu_group)

    def exchange(self, ops: P2pOps) -> None:
        """One batch of sends and receives; the current stream then waits for it."""
        p2p = [
            torch.distributed.P2POp(
                op=torch.distributed.isend if is_send else torch.distributed.irecv,
                tensor=tensor,
                peer=self.group.ranks[peer],
                group=self.group.device_group,
            )
            for is_send, tensor, peer in ops
        ]
        for work in torch.distributed.batch_isend_irecv(p2p):
            work.wait()


def _device_slot_lists(
    batches: Sequence[Sequence[ExpertMove]], *, rank: int, device: torch.device
) -> List[torch.Tensor]:
    """recv_slot_lists as int64 device tensors, uploaded in one copy."""
    lists = recv_slot_lists(batches, rank=rank)
    flat = torch.tensor([s for slots in lists for s in slots], dtype=torch.int64)
    flat = flat.to(device)
    out, start = [], 0
    for slots in lists:
        out.append(flat[start : start + len(slots)])
        start += len(slots)
    return out


class _RoundTrip:
    """The startup self-test on one rank: a layer's experts rotated over every rank
    pair, then back, on the live weights, with copies to compare and to restore."""

    def __init__(
        self, *, experts: Any, rank: int, num_ranks: int, slots_per_rank: int
    ) -> None:
        self.experts = experts
        self.rank = rank
        self.slots_per_rank = slots_per_rank
        self.placement, self.batches = rotation_moves(
            num_ranks=num_ranks,
            slots_per_rank=slots_per_rank,
            max_in_flight=SELF_TEST_IN_FLIGHT,
        )
        self.back = invert_batches(self.batches)
        self.views = expert_tensor_views(experts, slots_per_rank=slots_per_rank)
        unlisted = unlisted_expert_tensors(experts, slots_per_rank=slots_per_rank)
        if unlisted:
            raise ValueError("per-expert tensors %s would not move" % unlisted)
        self.device = self.views[0].device
        start_map = local_expert_map(
            placement=range(num_ranks * slots_per_rank),
            rank=rank,
            slots_per_rank=slots_per_rank,
        )
        if experts._expert_map.tolist() != start_map:
            raise ValueError("the expert map is not the contiguous EP placement")
        moved_map = local_expert_map(
            placement=self.placement, rank=rank, slots_per_rank=slots_per_rank
        )
        self.maps = torch.tensor(
            [moved_map, start_map], dtype=torch.int32, device=self.device
        )
        vacated = sorted(
            move.src_slot
            for batch in self.batches
            for move in batch
            if move.src_rank == rank
        )
        self.vacated = torch.tensor(vacated, dtype=torch.int64, device=self.device)
        self.saved = [view.index_select(0, self.vacated) for view in self.views]
        self.staging = [
            torch.empty(
                (SELF_TEST_IN_FLIGHT, view.shape[1]),
                dtype=torch.uint8,
                device=self.device,
            )
            for view in self.views
        ]
        self.slots = {
            back: _device_slot_lists(moves, rank=rank, device=self.device)
            for back, moves in ((False, self.batches), (True, self.back))
        }

    def move(self, *, back: bool, exchange: Callable[[P2pOps], None]) -> float:
        """The forward or back move of every rank, with its map update; device ms."""

        def run() -> None:
            move_expert_slices(
                views=self.views,
                staging=self.staging,
                batches=self.back if back else self.batches,
                recv_slots=self.slots[back],
                rank=self.rank,
                exchange=exchange,
            )
            self.experts._expert_map.copy_(self.maps[1 if back else 0])

        return _timed_ms(self.device, "the self-test's moves", run)

    def digests(self) -> torch.Tensor:
        """expert_digests, or -1 everywhere if they cannot be computed here."""
        try:
            return expert_digests(self.views)
        except Exception:  # noqa: BLE001 -- -1 fails the comparison on every rank
            return torch.full((self.slots_per_rank, len(self.views), 2), -1)

    def check_forward(self, *, before: torch.Tensor, after: torch.Tensor) -> str:
        """'' if every expert's digests (gathered over the ranks) followed it to its
        new slot and this rank's map is the new one, else the failure."""
        try:
            for index, expert in enumerate(self.placement):
                rank, slot = divmod(index, self.slots_per_rank)
                old_rank, old_slot = divmod(expert, self.slots_per_rank)
                if not torch.equal(after[rank, slot], before[old_rank, old_slot]):
                    return "expert %d changed in the move" % expert
            if not torch.equal(self.experts._expert_map, self.maps[0]):
                return "the expert map was not updated"
            return ""
        except Exception as exc:  # noqa: BLE001 -- fails the self-test on every rank
            return "forward check failed: %r" % exc

    def check_round_trip(self) -> str:
        """'' if the moved slots and the map are back bitwise; restores them else."""
        same = all(
            torch.equal(view.index_select(0, self.vacated), saved)
            for view, saved in zip(self.views, self.saved)
        ) and torch.equal(self.experts._expert_map, self.maps[1])
        if same:
            return ""
        self.restore()
        return "the round trip changed the weights (restored)"

    def restore(self) -> None:
        for view, saved in zip(self.views, self.saved):
            view.index_copy_(0, self.vacated, saved)
        self.experts._expert_map.copy_(self.maps[1])


class _PreparedMoves(msgspec.Struct):
    """Device-side inputs of a plan, built before any weight moves."""

    views: Any  # per moved layer, its expert_tensor_views
    staging: Any  # per tensor, a [rows, bytes] uint8 receive buffer
    recv_slots: Any  # per moved layer, per batch, int64 slot indices
    maps: Any  # [moved layers, experts] int32, this rank's new global-to-local maps


class ExpertRebalancer:
    """Counts the routes of the NVFP4 MoE layers and re-places their experts over EP."""

    def __init__(self, *, moe_layers: Sequence[Any], comm: Any, num_experts: int):
        self.moe_layers = list(moe_layers)
        self.comm = comm
        self.rank = comm.rank
        self.num_ranks = comm.world_size
        self.num_experts = num_experts
        self.slots_per_rank = num_experts // self.num_ranks
        # The expert in each (rank, slot), rank-major, per layer; equal on every rank.
        self.placements = [list(range(num_experts)) for _ in self.moe_layers]
        self.history = [[0] * num_experts for _ in self.moe_layers]
        self.counter: Optional[ExpertLoadCounter] = None
        self.started = False
        self.active = False
        self.window_open = False
        self.counted_tokens = 0
        self.next_decision_tokens = FIRST_DECISION_TOKENS
        self.decisions = 0
        self.moved_experts = 0

    # ---- startup -------------------------------------------------------------------

    def on_experts_ready(self, experts: Any) -> None:
        """After an NVFP4 layer's Marlin repack; the first call runs the self-test.

        Every TP rank repacks the layers in the same order, so they all run the
        self-test's collectives together, before CUDA graph capture.
        """
        global _live, _note
        if self.started:
            return
        self.started = True
        free_before = _free_gpu_memory_gb()
        passed, summary = self._self_test(experts)
        free_after = _free_gpu_memory_gb()
        if free_before is not None and free_after is not None:
            # NCCL state set up for the moves stays allocated and the KV cache is sized
            # later from the free memory; this rank's figure, with no collective.
            summary += (
                "; the self-test left %.2f GB more GPU memory in use on rank %d"
                % (free_before - free_after, self.rank)
            )
        if not passed:
            _live = None
            _note = "EP expert re-placement off: self-test failed (%s)" % summary
            if self.rank == 0:
                logger.warning("%s", _note)
            return
        for index, moe in enumerate(self.moe_layers):
            moe.expert_load = LayerLoadRecorder(
                counter=self.counter, layer=index, experts=moe.experts
            )
            moe.experts.dynamic_expert_placement = True
        self.active = True
        _live = self
        _note = (
            "EP expert re-placement on for %d NVFP4 MoE layers (%d ranks x %d experts)"
            ": %s; counts prefill forwards of >= %d tokens, first decision at %d"
            % (
                len(self.moe_layers),
                self.num_ranks,
                self.slots_per_rank,
                summary,
                MIN_COUNTED_TOKENS,
                FIRST_DECISION_TOKENS,
            )
        )
        if self.rank == 0:
            logger.info("%s", _note)

    def _agree(self, ok: bool) -> bool:
        flag = torch.tensor([1 if ok else 0], dtype=torch.int64)
        self.comm.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
        return flag.item() == 1

    def _gather(self, local: torch.Tensor) -> torch.Tensor:
        """[ranks, *local.shape]: every rank's CPU tensor (a sum of disjoint rows)."""
        out = torch.zeros((self.num_ranks, *local.shape), dtype=local.dtype)
        out[self.rank] = local
        self.comm.all_reduce(out, op=torch.distributed.ReduceOp.SUM)
        return out

    def _all_ranks_ran(self, run: Callable[[], Any], *, what: str) -> Any:
        """``run()`` (moves), then one agreement: raises on every rank if it failed on
        any, since a half-done point-to-point move cannot be recovered."""
        result, fault = None, None
        try:
            result = run()
        except Exception as exc:  # noqa: BLE001 -- raised below, on every rank
            fault = exc
        if not self._agree(fault is None):
            raise ExpertPlacementDeviceError(
                "Muse Spark expert re-placement: %s failed on %s; %s"
                % (
                    what,
                    "this rank" if fault is not None else "another rank",
                    DISABLE_HINT,
                )
            ) from fault
        return result

    @torch.no_grad()
    def _self_test(self, experts: Any) -> Tuple[bool, str]:
        """Moves experts of ``experts`` over every rank pair and back, and allocates
        the counter. Every rank reaches every collective whatever fails locally.
        Returns (passed on every rank, summary)."""
        trip, error = None, ""
        try:
            trip = _RoundTrip(
                experts=experts,
                rank=self.rank,
                num_ranks=self.num_ranks,
                slots_per_rank=self.slots_per_rank,
            )
        except Exception as exc:  # noqa: BLE001 -- the self-test fails closed
            error = "setup failed: %r" % exc
        if not self._agree(not error):
            return False, error or "setup failed on another rank"
        before = self._gather(trip.digests())
        forward_ms = self._all_ranks_ran(
            functools.partial(trip.move, back=False, exchange=self.comm.exchange),
            what="a self-test move",
        )
        error = trip.check_forward(before=before, after=self._gather(trip.digests()))
        back_ms = self._all_ranks_ran(
            functools.partial(trip.move, back=True, exchange=self.comm.exchange),
            what="a self-test move",
        )
        try:
            # Always runs: it restores the copies after a bad round trip.
            round_trip_error = trip.check_round_trip()
            error = error or round_trip_error
            if not error:
                self.counter = ExpertLoadCounter(
                    num_layers=len(self.moe_layers),
                    num_experts=self.num_experts,
                    slots_per_rank=self.slots_per_rank,
                    device=trip.device,
                )
        except Exception as exc:  # noqa: BLE001 -- fails the self-test on every rank
            error = error or "round-trip check failed: %r" % exc
        summary = (
            "self-test moved %d experts per rank in %d batches and back "
            "(%.1f + %.1f ms; %d tensors, %.1f MB per expert), bitwise OK"
            % (
                len(trip.saved[0]),
                len(trip.batches),
                forward_ms,
                back_ms,
                len(trip.views),
                sum(view.shape[1] for view in trip.views) / 1e6,
            )
        )
        device, trip = trip.device, None
        if device.type == "cuda":
            # Give the copies back before the later layers' repacks.
            torch.cuda.empty_cache()
        if not self._agree(not error):
            self.counter = None
            return False, error or "failed on another rank"
        return True, summary

    # ---- runtime -------------------------------------------------------------------

    def before_forward(self, forward_batch: ForwardBatch) -> None:
        """Counts a prefill forward's tokens; decides once enough are counted.

        Every TP rank calls it before the same forward and outside graph capture, so
        all ranks reach each decision at the same pass.
        """
        if not self.active or get_flags().dp.capturing_prefill_graph:
            return
        input_ids = forward_batch.input_ids
        if (
            not is_counted_mode(forward_batch.forward_mode)
            or input_ids is None
            or input_ids.shape[0] < MIN_COUNTED_TOKENS
        ):
            return
        if not self.window_open:
            # CUDA graph warmups counted dummy routes.
            self.counter.reset()
            self.window_open = True
        elif self.counted_tokens >= self.next_decision_tokens:
            self._decide()
            self.next_decision_tokens *= DECISION_GROWTH
        self.counted_tokens += input_ids.shape[0]

    @torch.no_grad()
    def _decide(self) -> None:
        started = time.perf_counter()
        self.decisions += 1
        window, error = self._gather_window()
        for history, counts in zip(self.history, window):
            for expert, count in enumerate(counts):
                history[expert] += count
        plan, prepared, digest = None, None, 0
        if not error:
            try:
                plan, prepared = self._plan()
                digest = plan_digest(plan)
            except Exception as exc:  # noqa: BLE001 -- the decision fails closed
                error = "planning failed: %r" % exc
        if not self._agree_on_plan(ok=not error, digest=digest):
            self.active = False
            if self.rank == 0:
                logger.warning(
                    "Muse Spark EP expert re-placement stopped, placement kept: %s",
                    error or "failed on another rank, or the ranks' plans differ",
                )
            return
        if plan.layers:
            self._all_ranks_ran(
                functools.partial(self._execute, plan=plan, prepared=prepared),
                what="the move of %d layer(s)" % len(plan.layers),
            )
            for moves in plan.layers:
                self.placements[moves.layer] = list(moves.placement)
                self.moved_experts += sum(len(batch) for batch in moves.batches)
        if self.rank == 0:
            self._log_decision(plan=plan, seconds=time.perf_counter() - started)

    def _plan(self) -> Tuple[RebalancePlan, Optional[_PreparedMoves]]:
        """The re-pack of the history, checked by replaying its moves, and its buffers;
        raises if any of them fails."""
        factor = LATER_MARGIN_FACTOR if self.moved_experts else 1
        plan = plan_rebalance(
            loads=self.history,
            placements=self.placements,
            num_ranks=self.num_ranks,
            max_in_flight=MAX_EXPERTS_IN_FLIGHT,
            min_gain=factor * MIN_GAIN,
            layer_min_gain=factor * LAYER_MIN_GAIN,
        )
        for moves in plan.layers:
            check_moves(
                before=self.placements[moves.layer],
                after=moves.placement,
                batches=moves.batches,
                num_ranks=self.num_ranks,
                max_in_flight=MAX_EXPERTS_IN_FLIGHT,
            )
        prepared = self._prepare(plan) if plan.layers else None
        return plan, prepared

    def _gather_window(self) -> Tuple[List[List[int]], str]:
        """Every rank's counts since the last decision, as routes per layer and global
        expert; resets the counter. Reaches its collective whatever fails here."""
        num_layers, slots = len(self.moe_layers), self.slots_per_rank
        local_size = num_layers * slots
        payload = torch.zeros(
            self.num_ranks * local_size + num_layers * self.num_experts,
            dtype=torch.int64,
        )
        error = ""
        try:
            slot_counts, expert_counts = self.counter.read()
            start = self.rank * local_size
            payload[start : start + local_size] = slot_counts.flatten()
            payload[self.num_ranks * local_size :] = expert_counts.flatten()
            self.counter.reset()
        except Exception as exc:  # noqa: BLE001 -- fails the agreement instead
            error = "reading the counts failed: %r" % exc
        self.comm.all_reduce(payload, op=torch.distributed.ReduceOp.SUM)
        per_rank = payload[: self.num_ranks * local_size].view(
            self.num_ranks, num_layers, slots
        )
        window = payload[self.num_ranks * local_size :].view(num_layers, -1).tolist()
        per_rank = per_rank.tolist()
        for layer, counts in enumerate(window):
            placement = self.placements[layer]
            for rank in range(self.num_ranks):
                for slot, count in enumerate(per_rank[rank][layer]):
                    counts[placement[rank * slots + slot]] += count
        return window, error

    def _agree_on_plan(self, *, ok: bool, digest: int) -> bool:
        flags = torch.tensor([1 if ok else 0, digest, -digest], dtype=torch.int64)
        self.comm.all_reduce(flags, op=torch.distributed.ReduceOp.MIN)
        all_ok, low, negative_high = flags.tolist()
        return all_ok == 1 and low == -negative_high

    def _prepare(self, plan: RebalancePlan) -> _PreparedMoves:
        layers = [self.moe_layers[moves.layer].experts for moves in plan.layers]
        views = [
            expert_tensor_views(experts, slots_per_rank=self.slots_per_rank)
            for experts in layers
        ]
        shapes = [(view.shape, view.dtype) for view in views[0]]
        for experts, others in zip(layers, views):
            if [(view.shape, view.dtype) for view in others] != shapes:
                raise ValueError("the NVFP4 MoE layers hold different expert tensors")
            if unlisted_expert_tensors(experts, slots_per_rank=self.slots_per_rank):
                raise ValueError("an NVFP4 MoE layer holds unlisted per-expert tensors")
        device = views[0][0].device
        recv_slots = [
            _device_slot_lists(moves.batches, rank=self.rank, device=device)
            for moves in plan.layers
        ]
        rows = max((len(slots) for lists in recv_slots for slots in lists), default=0)
        maps = [
            local_expert_map(
                placement=moves.placement,
                rank=self.rank,
                slots_per_rank=self.slots_per_rank,
            )
            for moves in plan.layers
        ]
        return _PreparedMoves(
            views=views,
            staging=[
                torch.empty(
                    (max(rows, 1), view.shape[1]), dtype=torch.uint8, device=device
                )
                for view in views[0]
            ],
            recv_slots=recv_slots,
            maps=torch.tensor(maps, dtype=torch.int32).to(device),
        )

    def _execute(self, *, plan: RebalancePlan, prepared: _PreparedMoves) -> None:
        """Enqueues every layer's moves and its map update on the current stream; the
        next forward runs after them."""
        for index, moves in enumerate(plan.layers):
            move_expert_slices(
                views=prepared.views[index],
                staging=prepared.staging,
                batches=moves.batches,
                recv_slots=prepared.recv_slots[index],
                rank=self.rank,
                exchange=self.comm.exchange,
            )
            experts = self.moe_layers[moves.layer].experts
            # In place: the router and the captured graphs read this tensor.
            experts._expert_map.copy_(prepared.maps[index])

    def _log_decision(self, *, plan: RebalancePlan, seconds: float) -> None:
        mean = max(plan.total_routes, 1) / self.num_ranks
        if plan.layers:
            outcome = "moved %d experts in %d layers" % (
                sum(len(batch) for moves in plan.layers for batch in moves.batches),
                len(plan.layers),
            )
        else:
            outcome = "kept the placement"
        logger.info(
            "Muse Spark EP expert re-placement after %d prefill tokens: %s; busiest "
            "rank %.3fx -> %.3fx the mean, summed over layers (%.2f s on the host)",
            self.counted_tokens,
            outcome,
            plan.busiest_before / mean,
            plan.busiest_after / mean,
            seconds,
        )


def _unsupported_reason(moe_layers: Sequence[Any]) -> Optional[str]:
    if not envs.SGLANG_ENABLE_MUSE_SPARK_EXPERT_REPLACEMENT.get():
        return "SGLANG_ENABLE_MUSE_SPARK_EXPERT_REPLACEMENT=0"
    if not torch.cuda.is_available():
        return "needs CUDA"
    if not moe_layers:
        return "no NVFP4 MoE layers"
    parallel = get_parallel()
    ep_size = parallel.moe_ep_size
    if ep_size <= 1 or ep_size != parallel.tp_size or parallel.moe_tp_size != 1:
        return "needs EP equal to TP, without expert TP"
    if parallel.pp_size != 1 or parallel.attn_tp_size != parallel.tp_size:
        return "needs one pipeline stage and no DP attention"
    if parallel.moe_ep_rank != parallel.tp_group.rank_in_group:
        return "EP ranks differ from TP ranks"
    moe = get_exec().moe
    if (
        moe.enable_eplb
        or moe.init_expert_location != "trivial"
        or moe.elastic_ep_backend is not None
    ):
        return "stock EPLB or elastic EP places the experts"
    first = moe_layers[0].experts
    for layer in moe_layers:
        experts = layer.experts
        if not experts.use_marlin or experts._expert_map is None:
            return "needs the Marlin MoE runner under EP"
        if (
            experts.global_num_experts != first.global_num_experts
            or experts.num_local_experts * ep_size != experts.global_num_experts
        ):
            return "unequal expert counts"
    return None


def maybe_create_expert_rebalancer(
    *, moe_layers: Sequence[Any]
) -> Optional[ExpertRebalancer]:
    """The rebalancer of these NVFP4 MoE layers, or None with the reason in the note.

    It starts inactive: the layers count routes only after the startup self-test.
    """
    global _note
    reason = _unsupported_reason(moe_layers)
    if reason is not None:
        _note = "EP expert re-placement off: %s" % reason
        return None
    rebalancer = ExpertRebalancer(
        moe_layers=moe_layers,
        comm=GroupComm(get_parallel().tp_group),
        num_experts=moe_layers[0].experts.global_num_experts,
    )
    for moe in moe_layers:
        moe.experts.ep_rebalancer = rebalancer
    _note = "EP expert re-placement off: the startup self-test did not run"
    return rebalancer
