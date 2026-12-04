"""Which expert-parallel rank owns which routed expert of one MoE layer.

Under expert parallelism every rank sees every route and computes only the routes to
its own experts, and a step waits for the rank with the most routes. Index-contiguous
ownership is blind to how often each expert is chosen. This module turns measured
per-expert route counts into an ownership that moves as few experts as it takes to
bring the busiest rank close to the fair share.

Every rank must reach the SAME ownership without exchanging it, so everything here is
integer arithmetic on the counts with fixed tie-breaks: no floating point, no GPU, no
random numbers, no dependence on thread order. The ranks then confirm they agree with
one all-reduce per layer (``agreement_vector`` / ``agreement_holds``) before any of
them changes a weight.

What it costs and when: an attempt runs synchronously at the end of the prefill
forward that completes an entry of ``CALIBRATION_SCHEDULE``, so that forward's
requests wait for it, and each attempt logs its duration. There are at most
``len(CALIBRATION_SCHEDULE)`` attempts per process. An attempt changes which rank
holds which expert and nothing else: the experts that move are re-read from the
checkpoint and packed by the code that packed them at load, so no weight value
changes. The only thing measured is how many routes each expert received; no
request content and no output is kept. Setting ``MAX_MOVED_PER_RANK`` to 0 keeps
every layer as loaded.
"""

from __future__ import annotations

import glob
import hashlib
import logging
import os
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

# A forward with at least this many tokens gives enough routes per layer (tokens *
# top_k) to rank a layer's experts. Smaller forwards are never counted: a counted
# forward takes the router without the local-id mapping, and decode keeps that mapping.
CALIBRATION_MIN_TOKENS = 8192
# Ordinals of the qualifying forwards after which the placement is derived again from
# the routes counted since the previous attempt. The first entry calibrates; the later
# ones follow a popularity that drifted. A single entry calibrates once and stops.
# The spacing is geometric so the attempts, each of which holds up one forward, stay
# few however long the process serves; the last entry ends the calibration.
CALIBRATION_SCHEDULE = (1, 4, 16, 64, 256)
# A later attempt leaves a layer alone unless its busiest rank exceeds the fair share
# by more than 1/8 under the new counts, so a stable popularity moves nothing.
DRIFT_DENOMINATOR = 8
# Per-forward route counts kept for an attempt. A step waits for the busiest rank of
# THAT forward, so the placement minimizes the sum over the kept forwards of each
# forward's busiest load; summed counts cannot tell experts that are hot together
# from experts that are hot in turn. 0 keeps none and balances the summed counts.
HISTORY_FORWARDS = 16
# Keep forwards since the first attempt (the recent half in full, the older ones
# sampled evenly) rather than only those since the previous attempt (sampled evenly).
HISTORY_SINCE_FIRST = False
# Experts of the busiest rank the search offers to swap away in one round.
SEARCH_CANDIDATES = 8
# With kept forwards, a later attempt fits its swaps on half of them and moves a layer
# only if that lowers the other half's summed busiest load by more than 1/16.
IMPROVE_DENOMINATOR = 16
# Experts a rank may receive in one attempt. Each one is re-read from the checkpoint
# and re-packed, so this bounds what a rank reads per attempt. 0 moves nothing.
MAX_MOVED_PER_RANK = 4
# Stop moving once the busiest rank is within 1/32 of the fair share.
SLACK_DENOMINATOR = 32
# A vote is ``[ok, 127 digest bits]``, every entry 0 or 1, so sums over the ranks are
# small integers: exact in any float type and in any order of addition.
_VOTE_LENGTH = 128
# Base-16 digits a route count is sent in when the ranks sum their counts.
_COUNT_DIGITS = 8


class ExpertPartition:
    """Owner rank of each of a layer's experts; every rank owns the same number."""

    def __init__(self, owner: Sequence[int], num_ranks: int):
        num_experts = len(owner)
        if num_ranks <= 0 or num_experts % num_ranks:
            raise ValueError("experts must divide evenly over the ranks")
        held = [0] * num_ranks
        for rank in owner:
            held[rank] += 1
        if any(count != num_experts // num_ranks for count in held):
            raise ValueError("every rank must own the same number of experts")
        self.owner = list(owner)
        self.num_ranks = num_ranks
        self.num_experts = num_experts

    @classmethod
    def contiguous(cls, num_experts: int, num_ranks: int) -> "ExpertPartition":
        local = num_experts // num_ranks
        return cls([expert // local for expert in range(num_experts)], num_ranks)

    def loads(self, counts: Sequence[int]) -> List[int]:
        load = [0] * self.num_ranks
        for expert, rank in enumerate(self.owner):
            load[rank] += int(counts[expert])
        return load

    def busiest_share(self, counts: Sequence[int]) -> float:
        """Busiest rank's routes over the fair share (reporting only)."""
        load = self.loads(counts)
        return max(load) * self.num_ranks / max(1, sum(load))

    def moved(self) -> int:
        """Experts owned by a rank other than their contiguous one."""
        local = self.num_experts // self.num_ranks
        return sum(1 for e, rank in enumerate(self.owner) if rank != e // local)

    def digest(self) -> bytes:
        return hashlib.sha256(bytes(self.owner)).digest()


def rebalance_from_counts(
    counts: Sequence[int],
    num_ranks: int,
    max_moved_per_rank: int = MAX_MOVED_PER_RANK,
    slack_denominator: int = SLACK_DENOMINATOR,
    start: Optional[Sequence[int]] = None,
    drift_denominator: int = 0,
) -> ExpertPartition:
    """The starting ownership with as few swaps as bring the busiest rank near fair.

    ``start`` is the current owner of each expert (default: contiguous). With
    ``drift_denominator`` the start is returned unchanged unless its busiest rank
    exceeds the fair share by more than ``1 / drift_denominator``.

    Repeatedly swaps one expert of the busiest rank with one of the lightest rank
    that can still take it, choosing the pair whose count difference is closest to
    half the gap between the two ranks (ties: lower expert ids). Each swap strictly
    lowers the larger of the two loads, so the busiest load never rises. Stops when
    the busiest rank is within ``1 / slack_denominator`` of the fair share, when no
    swap helps, or when the ranks involved already hold ``max_moved_per_rank``
    experts they did not hold at the start. With all counts equal nothing moves.
    """
    counts = [int(c) for c in counts]
    num_experts = len(counts)
    if start is None:
        local = num_experts // num_ranks
        start = [expert // local for expert in range(num_experts)]
    home = [int(rank) for rank in start]
    owner = list(home)
    load = [0] * num_ranks
    for expert, rank in enumerate(owner):
        load[rank] += counts[expert]
    total = sum(counts)
    if drift_denominator and max(load) * num_ranks * drift_denominator <= total * (
        drift_denominator + 1
    ):
        return ExpertPartition(owner, num_ranks)
    foreign = [0] * num_ranks
    for _ in range(num_ranks * max_moved_per_rank):
        busiest = min(range(num_ranks), key=lambda r: (-load[r], r))
        if load[busiest] * num_ranks * slack_denominator <= total * (
            slack_denominator + 1
        ):
            break
        mine = [e for e in range(num_experts) if owner[e] == busiest]
        best = None
        for light in sorted(range(num_ranks), key=lambda r: (load[r], r)):
            gap = load[busiest] - load[light]
            if gap <= 0:
                break
            theirs = [e for e in range(num_experts) if owner[e] == light]
            for i in mine:
                for j in theirs:
                    diff = counts[i] - counts[j]
                    if diff <= 0 or diff >= gap:
                        continue
                    new_busiest = (
                        foreign[busiest] - (home[i] != busiest) + (home[j] != busiest)
                    )
                    new_light = foreign[light] - (home[j] != light) + (home[i] != light)
                    if max(new_busiest, new_light) > max_moved_per_rank:
                        continue
                    key = (abs(2 * diff - gap), i, j)
                    if best is None or key < best[0]:
                        best = (key, i, j, light, new_busiest, new_light)
            if best is not None:
                break
        if best is None:
            break
        _, i, j, light, foreign[busiest], foreign[light] = best
        owner[i], owner[j] = light, busiest
        load[busiest] -= counts[i] - counts[j]
        load[light] += counts[i] - counts[j]
    return ExpertPartition(owner, num_ranks)


def _busiest(table: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per row, the largest load and its rank; ties to the lower rank, by construction."""
    num_ranks = table.shape[1]
    key = (table * num_ranks + (num_ranks - 1 - np.arange(num_ranks))).max(axis=1)
    return key // num_ranks, num_ranks - 1 - key % num_ranks


def _rank_loads(counts: np.ndarray, owner: np.ndarray, num_ranks: int) -> np.ndarray:
    """``[forwards, ranks]`` routes per rank under ``owner``."""
    return counts @ (owner[:, None] == np.arange(num_ranks)).astype(np.int64)


def _summed_busiest(counts: np.ndarray, owner: np.ndarray, num_ranks: int) -> int:
    """Sum over forwards of the busiest rank's routes under ``owner``."""
    return int(_rank_loads(counts, owner, num_ranks).max(axis=1).sum())


def _search_history(
    counts: np.ndarray,
    num_ranks: int,
    max_moved_per_rank: int,
    slack_denominator: int,
    home: np.ndarray,
) -> np.ndarray:
    """Owners after greedy swaps that lower the summed per-forward busiest load.

    Each round takes the rank that is busiest in the most route-weighted forwards
    and applies its best swap with any other rank: lowest summed busiest load, then
    lowest summed squared loads (which sends load to the rank with the most room),
    then lower expert ids. When that rank has no swap that lowers the objective, the
    next such rank is tried.
    """
    forwards, num_experts = counts.shape
    owner = home.copy()
    loads = _rank_loads(counts, owner, num_ranks)
    total = int(counts.sum())
    ranks = np.arange(num_ranks)
    rows = np.arange(forwards)
    current = int(_busiest(loads)[0].sum())
    foreign = np.zeros(num_ranks, dtype=np.int64)
    for _ in range(num_ranks * max_moved_per_rank):
        if current * num_ranks * slack_denominator <= total * (slack_denominator + 1):
            break
        top_load, top_rank = _busiest(loads)
        blame = [int(top_load[top_rank == rank].sum()) for rank in range(num_ranks)]
        best = None
        for rank in sorted(range(num_ranks), key=lambda r: (-blame[r], r)):
            if blame[rank] == 0:
                break
            mine = np.flatnonzero(owner == rank)
            if SEARCH_CANDIDATES < mine.size:
                # Only this rank's experts with the most routes in the forwards
                # where it is the busiest can relieve it (ties: lower ids).
                weight = counts[top_rank == rank].sum(axis=0)[mine]
                key = weight * num_experts + (num_experts - 1 - mine)
                mine = np.sort(mine[np.argsort(-key)[:SEARCH_CANDIDATES]])
            theirs = np.flatnonzero(owner != rank)
            their_rank = owner[theirs]
            # Busiest load among the ranks a swap does not touch, per partner rank.
            others = loads.copy()
            others[:, rank] = -1
            high, high_rank = _busiest(others)
            others[rows, high_rank] = -1
            second = _busiest(others)[0]
            untouched = np.where(
                ranks[None, :] == high_rank[:, None], second[:, None], high[:, None]
            )
            diff = counts[:, mine][:, :, None] - counts[:, theirs][:, None, :]
            room = loads[:, their_rank][:, None, :]
            left = loads[:, rank][:, None, None] - diff
            right = room + diff
            worst = np.maximum(left, right)
            worst = np.maximum(worst, untouched[:, their_rank][:, None, :])
            objective = worst.sum(axis=0)
            here = (
                foreign[rank]
                - (home[mine] != rank).astype(np.int64)[:, None]
                + (home[theirs] != rank).astype(np.int64)[None, :]
            )
            there = (
                foreign[their_rank][None, :]
                - (home[theirs] != their_rank).astype(np.int64)[None, :]
                + (home[mine][:, None] != their_rank[None, :]).astype(np.int64)
            )
            allowed = np.maximum(here, there) <= max_moved_per_rank
            allowed &= objective < current
            if not allowed.any():
                continue
            lowest = int(objective[allowed].min())
            allowed &= objective == lowest
            # Change in the summed squared loads: lowest when load goes from a heavy
            # rank to the rank with the most room, in the amount that evens them.
            spread = (left * left + right * right - room * room).sum(axis=0)
            allowed &= spread == spread[allowed].min()
            ids = mine[:, None] * num_experts + theirs[None, :]
            best = (lowest, int(ids[allowed].min()))
            break
        if best is None:
            break
        current, (i, j) = best[0], divmod(best[1], num_experts)
        a, b = int(owner[i]), int(owner[j])
        foreign[a] += int(home[j] != a) - int(home[i] != a)
        foreign[b] += int(home[i] != b) - int(home[j] != b)
        diff = counts[:, i] - counts[:, j]
        loads[:, a] -= diff
        loads[:, b] += diff
        owner[i], owner[j] = b, a
    return owner


def rebalance_from_history(
    history: torch.Tensor,
    num_ranks: int,
    max_moved_per_rank: int = MAX_MOVED_PER_RANK,
    slack_denominator: int = SLACK_DENOMINATOR,
    start: Optional[Sequence[int]] = None,
    drift_denominator: int = 0,
    improve_denominator: int = IMPROVE_DENOMINATOR,
) -> ExpertPartition:
    """The starting ownership with swaps that lower the summed per-forward busiest load.

    ``history`` is ``[forwards, experts]`` route counts; one forward is
    ``rebalance_from_counts``. With ``drift_denominator`` (a later attempt) the start
    is kept if it is within ``1 / drift_denominator`` of fair over the forwards.
    Otherwise the swaps are fitted on half of the forwards and kept only if they
    lower the summed busiest load of the OTHER half by more than
    ``1 / improve_denominator``: popularity that does not repeat from one forward to
    the next then moves nothing. The halves are the positions with even and odd bit
    counts, which no short period of popularity modes lines up with. 64-bit integer
    array arithmetic on the host throughout.
    """
    counts = history.detach().to("cpu", torch.int64).numpy()
    forwards, num_experts = counts.shape
    if start is None:
        local = num_experts // num_ranks
        start = [expert // local for expert in range(num_experts)]
    home = np.array([int(rank) for rank in start], dtype=np.int64)

    def fitted(rows: np.ndarray) -> np.ndarray:
        if rows.shape[0] == 1:
            one = rebalance_from_counts(
                rows[0].tolist(),
                num_ranks,
                max_moved_per_rank,
                slack_denominator,
                start,
            )
            return np.array(one.owner, dtype=np.int64)
        return _search_history(
            rows, num_ranks, max_moved_per_rank, slack_denominator, home
        )

    if forwards == 1:
        return rebalance_from_counts(
            counts[0].tolist(),
            num_ranks,
            max_moved_per_rank,
            slack_denominator,
            start,
            drift_denominator,
        )
    if not drift_denominator:
        return ExpertPartition(fitted(counts).tolist(), num_ranks)
    if _summed_busiest(counts, home, num_ranks) * num_ranks * drift_denominator <= int(
        counts.sum()
    ) * (drift_denominator + 1):
        return ExpertPartition(home.tolist(), num_ranks)
    odd = np.array([bin(position).count("1") % 2 == 1 for position in range(forwards)])
    owner = fitted(counts[~odd])
    before = _summed_busiest(counts[odd], home, num_ranks)
    after = _summed_busiest(counts[odd], owner, num_ranks)
    if (before - after) * improve_denominator <= before:
        return ExpertPartition(home.tolist(), num_ranks)
    return ExpertPartition(owner.tolist(), num_ranks)


def plan_slots(
    partition: ExpertPartition, rank: int, slots: Sequence[int]
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Where a rank keeps its experts after a repartition.

    ``slots[s]`` is the global id currently stored in local slot ``s``. Experts the
    rank keeps stay where they are; arriving experts fill the vacated slots, both in
    ascending order. Returns the new slot list and the ``(slot, expert)`` pairs whose
    weights must be replaced.
    """
    keep = {e for e in slots if partition.owner[e] == rank}
    arriving = sorted(
        e for e, owner in enumerate(partition.owner) if owner == rank and e not in keep
    )
    vacated = sorted(s for s, e in enumerate(slots) if e not in keep)
    if len(arriving) != len(vacated):
        raise ValueError("a rank's slot count cannot change")
    moves = list(zip(vacated, arriving))
    new_slots = list(slots)
    for slot, expert in moves:
        new_slots[slot] = expert
    return new_slots, moves


def expert_map_from_slots(slots: Sequence[int], num_experts: int) -> torch.Tensor:
    """int32 [num_experts]: the local slot of each global id, -1 for other ranks'."""
    table = torch.full((num_experts,), -1, dtype=torch.int32)
    table[torch.tensor(list(slots), dtype=torch.long)] = torch.arange(
        len(slots), dtype=torch.int32
    )
    return table


def agreement_vector(ok: bool, digest: bytes) -> torch.Tensor:
    """What one rank contributes to the all-reduce that decides a layer.

    ``[1, digest bits]`` if the rank prepared the repartition with that digest, zeros
    if it failed.
    """
    vector = torch.zeros(_VOTE_LENGTH, dtype=torch.float32)
    if ok:
        value = int.from_bytes(digest[:16], "little")
        vector[0] = 1.0
        for i in range(1, _VOTE_LENGTH):
            vector[i] = (value >> i) & 1
    return vector


def agreement_holds(reduced: torch.Tensor, num_ranks: int) -> bool:
    """True iff every rank succeeded and sent the same digest.

    Decided from the reduced vector alone, which every rank holds identically, so
    every rank reaches the same verdict: the first entry counts the ranks that
    succeeded, and a digest bit all ranks share sums to 0 or to ``num_ranks``.
    """
    values = [float(v) for v in reduced.detach().float().cpu().reshape(-1)]
    if len(values) != _VOTE_LENGTH or values[0] != num_ranks:
        return False
    return all(value in (0.0, float(num_ranks)) for value in values[1:])


def is_file_mapped(tensor: torch.Tensor) -> bool:
    """True only if the tensor's whole byte range is a mapping of a file on disk.

    Keeping a reference to such a tensor keeps nothing resident: its pages live in the
    page cache and are read when touched. A tensor the loader materialized would stay
    in memory at full size, so anything not positively file-backed is never kept.
    """
    if tensor.device.type != "cpu" or tensor.numel() == 0:
        return False
    if getattr(tensor.untyped_storage(), "filename", None):
        return True
    first = tensor.data_ptr()
    last = first + tensor.numel() * tensor.element_size() - 1
    if not tensor.is_contiguous():
        return False
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                fields = line.split()
                low, high = (int(value, 16) for value in fields[0].split("-"))
                if low <= first < high:
                    path = fields[5] if len(fields) >= 6 else ""
                    on_disk = path.startswith("/") and not path.startswith("/dev/")
                    return on_disk and last < high
    except (OSError, ValueError, IndexError):
        pass
    return False


class CheckpointDirectory:
    """Reads single experts of a checkpoint's all-expert tensors, found by tensor name.

    The source of arriving experts when the loader's tensors could not be kept. The
    shard holding a tensor is found from the safetensors headers of the directory
    (read once, on first use). A read opens that shard, copies only the rows asked
    for and closes it again, so neither a whole stack nor the shard's mapping stays
    resident. Anything missing raises where a swap is prepared, which is a vote
    against moving.
    """

    def __init__(self, directory: Optional[str]):
        self.directory = directory
        self._shard_of: Optional[Dict[str, str]] = None

    def usable(self) -> bool:
        return bool(self.directory) and os.path.isdir(self.directory)

    def shard(self, name: str):
        """The opened shard that holds tensor ``name`` (a context manager)."""
        from safetensors import safe_open

        if self._shard_of is None:
            # One scan per process, whatever it finds: set before the first open.
            self._shard_of = {}
            pattern = os.path.join(self.directory or "", "*.safetensors")
            for path in sorted(glob.glob(pattern)) if self.usable() else ():
                try:
                    with safe_open(path, framework="pt", device="cpu") as shard:
                        for key in shard.keys():
                            self._shard_of.setdefault(key, path)
                except Exception:  # an unreadable file hides only its own tensors
                    continue
        return safe_open(self._shard_of[name], framework="pt", device="cpu")

    def stacks(self, names: Dict[str, str]) -> "CheckpointStacks":
        return CheckpointStacks(self, names)


class _RowsOnDemand:
    """Stands in for an all-expert tensor where a swap selects its experts."""

    device = torch.device("cpu")

    def __init__(self, source: CheckpointDirectory, name: str):
        self._source, self._name = source, name

    @property
    def shape(self) -> torch.Size:
        with self._source.shard(self._name) as shard:
            return torch.Size(shard.get_slice(self._name).get_shape())

    def index_select(self, dim: int, index: torch.Tensor) -> torch.Tensor:
        if dim != 0:
            raise ValueError("experts are the leading dimension")
        with self._source.shard(self._name) as shard:
            rows = shard.get_slice(self._name)
            return torch.cat([rows[int(i) : int(i) + 1] for i in index.tolist()])


class CheckpointStacks:
    """A layer's all-expert tensors by serialized name, each read on demand."""

    def __init__(self, source: CheckpointDirectory, names: Dict[str, str]):
        self._source, self._names = source, dict(names)

    def __getitem__(self, leaf: str) -> _RowsOnDemand:
        return _RowsOnDemand(self._source, self._names[leaf])

    def __len__(self) -> int:
        return len(self._names) if self._source.usable() else 0


class LayerPlacement:
    """One MoE layer's experts on one rank: prepare a repartition, then commit or drop it.

    ``experts`` provides ``expert_slots``, ``prepare_expert_swap`` and
    ``commit_expert_swap``; ``route_counts`` returns the layer's int64 count buffer.
    ``checkpoint_stacks`` holds the checkpoint's all-expert
    tensors (lazy file mappings), or is empty when the loader did not hand them over;
    a rank that then needs an expert it cannot read reports failure, which keeps the
    layer contiguous on every rank.
    """

    def __init__(
        self,
        experts,
        route_counts: Callable[[], torch.Tensor],
        checkpoint_stacks: Dict[str, torch.Tensor],
        rank: int,
        num_ranks: int,
    ):
        self.experts = experts
        # Looked up on each use: moving a module to a device replaces its buffers.
        self._route_counts = route_counts
        self.checkpoint_stacks = checkpoint_stacks
        self.rank, self.num_ranks = rank, num_ranks
        # The ownership every rank last committed; None while contiguous as loaded.
        self.partition: Optional[ExpertPartition] = None
        self._pending = None

    @property
    def route_counts(self) -> torch.Tensor:
        return self._route_counts()

    def prepare(self, counts, drift_denominator: int = 0) -> torch.Tensor:
        """Everything that can fail, with no effect on the layer; returns this rank's vote.

        The repartition starts from the committed ownership. A layer with nothing to
        move reads and packs nothing, and still votes: whether it moves follows from
        the counts, which the ranks have not compared. ``counts`` is one count per
        expert, or a ``[forwards, experts]`` tensor of kept forwards.
        """
        self._pending = None
        try:
            by_forward = isinstance(counts, torch.Tensor) and counts.dim() == 2
            rebalance = rebalance_from_history if by_forward else rebalance_from_counts
            partition = rebalance(
                counts,
                self.num_ranks,
                start=None if self.partition is None else self.partition.owner,
                drift_denominator=drift_denominator,
            )
            slots, moves = plan_slots(partition, self.rank, self.experts.expert_slots())
            prepared = {}
            if moves:
                prepared = self.experts.prepare_expert_swap(
                    [expert for _, expert in moves], self.checkpoint_stacks
                )
            self._pending = (partition, slots, moves, prepared)
            return agreement_vector(True, partition.digest())
        except Exception as error:  # a vote against: every rank keeps the layer
            logger.warning("Expert repartition not prepared on this rank: %r", error)
            return agreement_vector(False, b"")

    def commit(self, reduced: torch.Tensor) -> Optional[ExpertPartition]:
        """Apply the prepared repartition iff every rank voted yes for the same one."""
        pending, self._pending = self._pending, None
        if not agreement_holds(reduced, self.num_ranks):
            return None
        if pending is None:
            raise RuntimeError("ranks agreed on a repartition not prepared here")
        partition, slots, moves, prepared = pending
        if moves:
            self.experts.commit_expert_swap(slots, moves, prepared)
        self.partition = partition
        return partition


class ExpertCalibration:
    """Places a model's experts from the routes of its large forwards, on a fixed schedule.

    ``begin`` and ``finish`` bracket each forward on every rank. A forward qualifies
    if it has at least ``min_tokens`` tokens and its counted routes equal
    ``tokens * top_k`` in every layer (so no padded rows were counted). After the
    qualifying forwards numbered in ``schedule`` the ownership is derived again from
    the routes counted since the previous attempt: per layer, each rank prepares its
    swaps, the ranks all-reduce their votes, and the layer is rewritten in place on
    all ranks or on none. Whether an attempt happens depends only on the number of
    qualifying forwards, which every rank counts alike, so the ranks issue the same
    collectives; what moves depends on the counts and is what they vote on.
    """

    def __init__(
        self,
        layers: List[LayerPlacement],
        top_k: int,
        all_reduce: Callable[[torch.Tensor], torch.Tensor],
        on_done: Optional[Callable[[], None]] = None,
        min_tokens: int = CALIBRATION_MIN_TOKENS,
        vote_width: int = 0,
        vote_dtype: torch.dtype = torch.float32,
        schedule: Sequence[int] = CALIBRATION_SCHEDULE,
        history: int = HISTORY_FORWARDS,
        since_first: bool = HISTORY_SINCE_FIRST,
    ):
        self.layers = layers
        self.top_k = top_k
        self.all_reduce = all_reduce
        self.on_done = on_done
        self.min_tokens = min_tokens
        # With a width, votes travel in a ``[rows, width]`` tensor of ``vote_dtype``
        # with as few rows as hold a vote: the shape of the layer output a short
        # eager forward all-reduces, so the collective is the small eager one.
        self.vote_width = vote_width
        self.vote_dtype = vote_dtype
        self.schedule = tuple(sorted(set(int(n) for n in schedule)))
        if not self.schedule or self.schedule[0] < 1:
            raise ValueError("the schedule numbers forwards from 1")
        self.forwards = 0
        self.attempts = 0
        # Routes per layer and expert since the previous attempt.
        self._counts: Optional[torch.Tensor] = None
        # Per-forward counts, ``[layers, experts]`` each: up to ``history`` are used.
        if history and history < 4:
            raise ValueError("keep at least four forwards, or none")
        self.history, self.since_first = history, since_first
        self._history: List[torch.Tensor] = []
        self._tokens = 0
        self._reported = False
        self.done = not layers

    def begin(self, num_tokens: int) -> bool:
        """Zero the route counts if this forward may qualify; True if it may."""
        if not self._reported:
            self._reported = True
            self._report()
        if self.done or num_tokens < self.min_tokens:
            return False
        for layer in self.layers:
            layer.route_counts.zero_()
        return True

    def _report(self) -> None:
        """One line at the first prefill forward: what the calibration can act on.

        Graph capture warm-ups of large buckets run the counting path, so a zero
        count here means no captured graph counts routes. Reads existing state only
        and never raises.
        """
        try:
            stacks = [layer.checkpoint_stacks for layer in self.layers]
            by_path = sum(1 for s in stacks if isinstance(s, CheckpointStacks) and s)
            held = sum(1 for s in stacks if not isinstance(s, CheckpointStacks) and s)
            counts = self.layers[0].route_counts
            logger.info(
                "Expert placement calibration armed (rank %d of %d): %d MoE layers; "
                "moved experts are read from tensors held since load in %d layers, "
                "from the checkpoint by tensor name in %d, from nowhere in %d; %d "
                "routes counted in the first layer during startup (%s); attempts "
                "after large forwards %s",
                self.layers[0].rank,
                self.layers[0].num_ranks,
                len(self.layers),
                held,
                by_path,
                len(stacks) - held - by_path,
                int(counts.sum()),
                counts.device,
                ", ".join(str(n) for n in self.schedule),
            )
        except Exception as error:  # a report must never fail a forward
            logger.warning("Expert placement calibration report failed: %r", error)

    def finish(self, num_tokens: int) -> bool:
        """After a forward for which ``begin`` returned True. True once the schedule ended."""
        if self.done:
            return True
        device = self.layers[0].route_counts.device
        if device.type == "cuda":
            # The forward may still be running, and on another stream; a partial
            # read here would differ between ranks.
            torch.cuda.synchronize(device)
        counts = torch.stack([layer.route_counts for layer in self.layers]).cpu()
        if not bool((counts.sum(dim=1) == num_tokens * self.top_k).all()):
            return False  # padded or uncounted rows: this forward does not qualify
        self.forwards += 1
        self._counts = counts if self._counts is None else self._counts + counts
        self._tokens += num_tokens
        if self.history:
            self._history.append(counts)
        if self.forwards not in self.schedule:
            return False
        last = self.forwards >= self.schedule[-1]
        self.done = last
        moved = self._attempt(self._counts.tolist(), self._tokens, device)
        self._counts, self._tokens = None, 0
        if last or not self.since_first:
            self._history = []
        if last:
            for layer in self.layers:
                layer.checkpoint_stacks = {}
            if self.on_done is not None:
                self.on_done()
        if moved and device.type == "cuda":
            torch.cuda.empty_cache()  # the scratch the swaps were packed in
        return last

    def _kept_forwards(self) -> Optional[torch.Tensor]:
        """``[forwards, layers, experts]``: the kept per-forward counts, at most ``history``."""
        if not self._history:
            return None
        kept, cap = self._history, self.history
        if len(kept) > cap:
            if self.since_first:
                older, sampled = len(kept) - cap // 2, cap - cap // 2
                picks = [(k * (older - 1)) // (sampled - 1) for k in range(sampled)]
                picks += list(range(older, len(kept)))
            else:
                picks = [(k * (len(kept) - 1)) // (cap - 1) for k in range(cap)]
            kept = [kept[index] for index in picks]
        return torch.stack(kept)

    def _shared_counts(self, counts, device) -> torch.Tensor:
        """The ranks' counts summed through the collective: every rank plans from these.

        Ranks whose hidden states differ in a last bit route a few near-ties
        differently and would derive different ownerships from their own counts.
        Each count travels as eight base-16 digits (counts below 2^32), so every
        reduced entry is an integer of at most 15 per rank: exact in any float type
        for up to 17 ranks and in any order of addition. The sums are rebuilt as
        ``digit sum * 16^k``, which needs no carries. The placement only compares
        loads, so planning from the sum over ranks equals planning from one rank's
        counts when the ranks agree. One collective, of a shape that depends only
        on how many forwards are kept, whatever the counts.
        """
        counts = torch.as_tensor(counts, dtype=torch.int64).cpu()
        digits = torch.stack(
            [(counts >> (4 * k)) & 15 for k in range(_COUNT_DIGITS)], dim=-1
        )
        width = self.vote_width or digits.numel()
        shape = (-(-digits.numel() // width), width)
        payload = torch.zeros(shape, dtype=self.vote_dtype, device=device)
        payload.view(-1)[: digits.numel()] = digits.reshape(-1).to(
            device, payload.dtype
        )
        reduced = self.all_reduce(payload).reshape(-1)[: digits.numel()]
        summed = reduced.float().round().to("cpu", torch.int64).reshape(digits.shape)
        return sum(summed[..., k] << (4 * k) for k in range(_COUNT_DIGITS))

    def _attempt(self, counts: List[List[int]], tokens: int, device) -> int:
        """Derive, vote on and commit every layer's ownership; experts this rank re-read."""
        start = time.perf_counter()
        kept_forwards = self._kept_forwards()
        drift = DRIFT_DENOMINATOR if self.attempts else 0
        self.attempts += 1
        before, after, moved_here, moved_all, kept = [], [], 0, 0, 0
        digest = hashlib.sha256()
        for index, (layer, layer_counts) in enumerate(zip(self.layers, counts)):
            current = layer.partition or ExpertPartition.contiguous(
                len(layer_counts), layer.num_ranks
            )
            fit = layer_counts if kept_forwards is None else kept_forwards[:, index]
            fit = self._shared_counts(fit, device)
            vote = layer.prepare(fit, drift)
            moves = len(layer._pending[2]) if layer._pending is not None else 0
            shape = vote.shape
            if self.vote_width:
                shape = (-(-vote.numel() // self.vote_width), self.vote_width)
            payload = torch.zeros(shape, dtype=self.vote_dtype, device=device)
            payload.view(-1)[: vote.numel()] = vote.to(device, self.vote_dtype)
            reduced = self.all_reduce(payload).reshape(-1)[: vote.numel()]
            partition = layer.commit(reduced)
            del payload, reduced
            before.append(current.busiest_share(layer_counts))
            if partition is None:
                kept += 1
                after.append(before[-1])
                continue
            after.append(partition.busiest_share(layer_counts))
            moved_here += moves
            moved_all += sum(
                1 for a, b in zip(current.owner, partition.owner) if a != b
            )
            digest.update(partition.digest())
        logger.info(
            "Expert placement attempt %d of %d after %d large forwards (%d tokens "
            "counted, rank %d of %d): busiest-rank routes over the fair share, "
            "min/median/max over %d layers, %.3f/%.3f/%.3f -> %.3f/%.3f/%.3f; %d "
            "experts changed rank, %d re-read on this rank, %d layers not agreed, "
            "%.1f s, digest %s",
            self.attempts,
            len(self.schedule),
            self.forwards,
            tokens,
            self.layers[0].rank,
            self.layers[0].num_ranks,
            len(self.layers),
            *_min_median_max(before),
            *_min_median_max(after),
            moved_all,
            moved_here,
            kept,
            time.perf_counter() - start,
            digest.hexdigest()[:12],
        )
        return moved_here


def _min_median_max(values: Sequence[float]) -> Tuple[float, float, float]:
    ordered = sorted(values)
    return ordered[0], ordered[len(ordered) // 2], ordered[-1]
