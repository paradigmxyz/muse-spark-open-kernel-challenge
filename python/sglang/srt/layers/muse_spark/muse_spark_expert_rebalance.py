"""Runtime expert rebalance for the Muse Spark routed experts."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import threading
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.distributed as dist
except ImportError:
    torch = None
    dist = None

logger = logging.getLogger(__name__)

SAMPLES = 64
CHECKSUM_BYTES = 1 << 28
PROBE_SECONDS = 0.01


def parse_thresholds(raw: str) -> Tuple[int, ...]:
    """Ascending positive token counts from ``"65536,262144"``; ValueError otherwise."""
    values: List[int] = []
    for part in (raw or "").split(","):
        if not part.strip():
            continue
        value = int(part)
        if value <= 0 or (values and value <= values[-1]):
            raise ValueError(f"rebalance thresholds must be ascending positive token counts, got {raw!r}")
        values.append(value)
    return tuple(values)


def parse_guards(raw: str, count: int) -> Tuple[Tuple[str, float], ...]:
    """One guard a threshold: ``ratio>=x`` (adopt if the placement in use has a busiest
    over mean of x or more), ``gain>=x`` (if the fit lowers it by that share) or ``always``."""
    guards = []
    for part in (p.strip() for p in (raw or "").split(",") if p.strip()):
        kind, _, bar = part.partition(">=")
        if part == "always":
            guards.append(("always", 0.0))
        elif kind.strip() in ("ratio", "gain") and bar:
            guards.append((kind.strip(), float(bar)))
        else:
            raise ValueError(f"unknown rebalance guard {part!r}")
    if len(guards) != count:
        raise ValueError(f"{len(guards)} rebalance guards for {count} thresholds")
    return tuple(guards)


def guard_text(guard) -> str:
    return guard[0] if guard[0] == "always" else f"{guard[0]}>={guard[1]:g}"


class Schedule:
    """Which round is due; it depends on the counted tokens only."""

    def __init__(self, thresholds: Sequence[int]):
        self.thresholds = tuple(thresholds)
        self.next = 0
        self.rounds = 0

    @property
    def done(self) -> bool:
        return self.next >= len(self.thresholds)

    def due(self, tokens: int) -> bool:
        return not self.done and tokens >= self.thresholds[self.next]

    def advance(self, tokens: int) -> int:
        """Pass every threshold ``tokens`` reached; returns the last one's index."""
        while self.due(tokens):
            self.next += 1
        self.rounds += 1
        return self.next - 1


class SampleWindow:
    """Host bookkeeping of the sample ring: which slot a full sample goes to."""

    def __init__(self, capacity: int, min_tokens: int):
        self.capacity, self.min_tokens = capacity, min_tokens
        self.pending = 0
        self.filled = 0
        self.next = 0
        self.tokens = [0] * capacity

    def add(self, tokens: int) -> Optional[int]:
        """Count a forward; the ring slot the merged sample goes to once it is full."""
        self.pending += tokens
        if self.pending < self.min_tokens:
            return None
        slot = self.next
        self.tokens[slot], self.pending = self.pending, 0
        self.next = (slot + 1) % self.capacity
        self.filled = min(self.filled + 1, self.capacity)
        return slot

    def order(self) -> List[int]:
        """Ring slots of the kept samples, oldest first."""
        start = (self.next - self.filled) % self.capacity
        return [(start + i) % self.capacity for i in range(self.filled)]


def counted_rows(local_rows: int, tokens: int, rank: int, world: int, sp: bool) -> List[bool]:
    """The local rows this rank counts, as ``begin_body`` computes them on device: its SP
    shard's real rows (``layernorm_sp.sp_entry_scatter``), or every ``world``-th replicated row."""
    if sp:
        return [rank * local_rows + i < tokens for i in range(local_rows)]
    return [i % world == rank and i < tokens for i in range(local_rows)]


class LayerPlan:
    """The moves from placement ``old`` to ``new``; experts that keep their slot stay."""

    def __init__(self, old, new, ep_size: int, old_reps=(), new_reps=()):
        num_experts = len(old)
        local = num_experts // ep_size
        per = len(new_reps) // ep_size
        slots = local + per
        slot_of = [0] * num_experts
        for p, e in enumerate(old):
            slot_of[e] = p
        self.router_src = [slot_of[e] for e in new]

        def at(p):
            return p // local * slots + p % local

        before, after = [-1] * (ep_size * slots), [-1] * (ep_size * slots)
        for p in range(num_experts):
            before[at(p)], after[at(p)] = old[p], new[p]
        for k in range(len(new_reps)):
            g = k // per * slots + local + k % per
            before[g], after[g] = old_reps[k], new_reps[k]
        moves = [(at(slot_of[e]), g) for g, e in enumerate(after) if e >= 0 and e != before[g]]
        self.moved = len(moves)
        self.send: List[List[int]] = [[] for _ in range(ep_size)]
        self.recv: List[List[int]] = [[] for _ in range(ep_size)]
        self.send_counts = [[0] * ep_size for _ in range(ep_size)]
        self.recv_counts = [[0] * ep_size for _ in range(ep_size)]
        for src, dst in sorted(moves, key=lambda m: (m[0] // slots, m[1])):
            self.send[src // slots].append(src % slots)
            self.send_counts[src // slots][dst // slots] += 1
        for src, dst in sorted(moves, key=lambda m: (m[1] // slots, m[0] // slots, m[1])):
            self.recv[dst // slots].append(dst % slots)
            self.recv_counts[dst // slots][src // slots] += 1
        self.max_moves = max(len(x) for x in self.send + self.recv)


def is_placement(row: Sequence[int], num_experts: int) -> bool:
    return len(row) == num_experts and sorted(row) == list(range(num_experts))


def chunk_ranges(slot_bytes: int, max_moves: int, capacity: int) -> List[Tuple[int, int]]:
    """Byte ranges of a slot small enough for ``max_moves`` slots to fit ``capacity``."""
    width = capacity // max(1, max_moves)
    if width >= slot_bytes:
        return [(0, slot_bytes)]
    if width >= 512:
        width -= width % 512
    if width <= 0:
        raise ValueError(f"a staging buffer of {capacity} bytes cannot carry {max_moves} slots")
    return [(a, min(slot_bytes, a + width)) for a in range(0, slot_bytes, width)]


def placement_digest(rows) -> str:
    """SHA256 of ``{layer: phys_to_logical}``."""
    doc = {str(k): [int(x) for x in v] for k, v in sorted(rows.items())}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def to_logical(counts: np.ndarray, phys_to_logical: Sequence[int]) -> np.ndarray:
    """Counts by physical slot ``[..., E]`` to counts by logical expert."""
    out = np.empty_like(counts)
    out[..., np.asarray(phys_to_logical, dtype=np.int64)] = counts
    return out


def decide(fit, per_layer, current, ep_size: int, guard):
    """``(rows, ratio, gain, adopted)``: a warm ``fit.fit_all`` from the rows in use, with its
    default options, kept if ``guard`` says so (gain None: a failed ratio guard needs no fit)."""
    kind, bar = guard
    ratio = fit.busiest_over_mean(per_layer, current, ep_size)
    if kind == "ratio" and ratio < bar:
        return current, ratio, None, False
    rows = fit.fit_all(per_layer, ep_size, current)
    gain = 1.0 - fit.busiest_over_mean(per_layer, rows, ep_size) / ratio
    adopted = kind != "gain" or gain >= bar
    return (rows if adopted else current), ratio, gain, adopted


def fit_replicas(samples, rows, ep_size: int, per_rank: int, pool: int = 24) -> np.ndarray:
    """``[layers, ep_size * per_rank]``: the logical expert of each replica slot (-1 idle)."""
    samples, rows = np.asarray(samples, dtype=np.int64), np.asarray(rows, dtype=np.int64)
    n, _, num_experts = samples.shape
    local = num_experts // ep_size
    rank_of = np.empty((n, num_experts), dtype=np.int64)
    np.put_along_axis(rank_of, rows, np.arange(num_experts)[None] // local, axis=1)
    loads = np.take_along_axis(samples, rows[:, None, :], 2).reshape(n, -1, ep_size, local).sum(3)
    hot = np.argsort(-samples.sum(1), axis=1, kind="stable")[:, :pool]
    cand_e = np.repeat(hot, ep_size, axis=1)
    cand_q = np.tile(np.arange(ep_size), hot.shape[1])[None].repeat(n, 0)
    prim = np.take_along_axis(rank_of, cand_e, 1)
    live = prim != cand_q
    routes = np.take_along_axis(samples, cand_e[:, None, :], 2)
    free = np.full((n, ep_size), per_rank)
    out = np.full((n, ep_size * per_rank), -1, dtype=np.int64)
    best = loads.max(2).sum(1)
    for _ in range(ep_size * per_rank):
        lp = np.take_along_axis(loads, prim[:, None, :], 2) - routes
        lq = np.take_along_axis(loads, cand_q[:, None, :], 2)
        x = np.clip(lq - lp + routes, 0, 2 * routes) // 2
        top = np.argsort(-loads, axis=2, kind="stable")[..., :3]
        vals = np.take_along_axis(loads, top, 2)
        others = np.zeros_like(lp)
        for t in range(top.shape[2] - 1, -1, -1):
            keep = (top[..., t:t + 1] != prim[:, None, :]) & (top[..., t:t + 1] != cand_q[:, None, :])
            others = np.where(keep, vals[..., t:t + 1], others)
        total = np.maximum(np.maximum(lp + x, lq + routes - x), others).sum(1)
        total = np.where(live, total, np.iinfo(np.int64).max)
        pick = total.argmin(1)
        val = total[np.arange(n), pick]
        if not (val < best).any():
            break
        for layer in np.flatnonzero(val < best):
            c = pick[layer]
            e, q, pr = cand_e[layer, c], cand_q[layer, c], prim[layer, c]
            loads[layer, :, pr] = lp[layer, :, c] + x[layer, :, c]
            loads[layer, :, q] = lq[layer, :, c] + routes[layer, :, c] - x[layer, :, c]
            out[layer, q * per_rank + per_rank - free[layer, q]] = e
            free[layer, q] -= 1
            live[layer] &= cand_e[layer] != e
            if not free[layer, q]:
                live[layer] &= cand_q[layer] != q
            best[layer] = val[layer]
    return out


def valid_replicas(reps, row, ep_size: int) -> bool:
    """Each replica slot idle or a distinct expert whose primary is on another rank."""
    local, per = len(row) // ep_size, len(reps) // ep_size
    rank_of = {e: p // local for p, e in enumerate(row)}
    held = [e for e in reps if e >= 0]
    return len(set(held)) == len(held) and all(
        e < 0 or (e in rank_of and rank_of[e] != k // per) for k, e in enumerate(reps)
    )


def idle_replicas(num_experts: int, ep_size: int, rank: int, per_rank: int):
    """The split's edges with every replica idle (no route matches -2), and this
    rank's map of physical ids to local slots, primaries then replicas (-1 elsewhere)."""
    edges = range(ep_size * per_rank)
    local = num_experts // ep_size
    replica_map = [-1] * (num_experts + len(edges))
    replica_map[rank * local:(rank + 1) * local] = range(local)
    replica_map[num_experts + rank * per_rank:num_experts + (rank + 1) * per_rank] = range(local, local + per_rank)
    return {
        "primary_phys": [-2 for _ in edges],
        "primary_rank": [k // per_rank for k in edges],
        "replica_rank": [k // per_rank for k in edges],
        "replica_phys": [num_experts + k for k in edges],
    }, replica_map


def expert_leaves(moe):
    """``([(name, tensor)], reason)``: the live per-expert parameters (dim 0 the local slot), or
    None and why: one not contiguous, two sharing memory, or a slot-shaped non-parameter."""
    experts = moe.experts
    local = getattr(experts, "num_slots", moe.num_local_experts)
    others = list(experts.named_buffers(recurse=False)) + [
        (k, v) for k, v in vars(experts).items() if torch.is_tensor(v) and not isinstance(v, torch.nn.Parameter)
    ]
    for name, t in others:
        if t is not None and t.dim() >= 1 and t.shape[0] == local:
            return None, f"experts.{name} has {local} rows and is not a parameter"
    leaves, spans = [], []
    for name, param in sorted(experts.named_parameters(recurse=False)):
        t = param.data
        if t.dim() < 1 or t.shape[0] != local or t.numel() == 0:
            continue
        if not t.is_contiguous():
            return None, f"experts.{name} is not contiguous"
        spans.append((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()))
        leaves.append((name, t))
    spans.sort()
    if not leaves:
        return None, "no per-expert parameters"
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        return None, "two per-expert parameters share memory"
    return leaves, ""


def slot_checksums(flat):
    """``[slots, 2]`` int64 of a ``[slots, B]`` uint8 view: the wrapping sum of its 512-byte
    blocks (each the sum of its 64-bit words) and their position-weighted sum, so a byte range in
    the wrong place shows; bytes stand for blocks where B is not a multiple of 512."""
    slots, size = flat.shape
    words = size % 512 == 0
    budget = CHECKSUM_BYTES if words else max(1, CHECKSUM_BYTES >> 8)
    rows, cols = (max(1, budget // max(1, size)), size) if size <= budget else (1, budget)
    out = torch.zeros((slots, 2), dtype=torch.int64, device=flat.device)
    for r in range(0, slots, rows):
        for a in range(0, size, cols):
            part = flat[r:r + rows, a:a + cols]
            if words:
                blocks, first = part.view(torch.int64).view(part.shape[0], -1, 64).sum(-1), a // 512
            else:
                blocks, first = part.to(torch.int64), a
            weight = torch.arange(first + 1, first + 1 + blocks.shape[1], dtype=torch.int64, device=flat.device)
            out[r:r + rows, 0] += blocks.sum(1)
            out[r:r + rows, 1] += (blocks * weight).sum(1)
    return out


def _bytes(t):
    return t.view(t.shape[0], -1).view(torch.uint8)


def move_slots(leaves, plan: LayerPlan, rank: int, group, send, recv, agree=None):
    """Exchange the moved slots of every leaf in place, through uint8 ``send`` and ``recv``."""
    device = send.device
    send_idx = torch.tensor(plan.send[rank], dtype=torch.long, device=device)
    recv_idx = torch.tensor(plan.recv[rank], dtype=torch.long, device=device)
    n_out, n_in, k = len(plan.send[rank]), len(plan.recv[rank]), len(leaves)
    sums = torch.empty((n_out, k, 2), dtype=torch.int64, device=device)
    got = torch.empty((n_in, k, 2), dtype=torch.int64, device=device)
    last = []

    def step(pack):
        ok = True
        try:
            if last:
                part, into, width = last.pop()
                part.index_copy_(0, recv_idx, into.view(n_in, width))
            pack()
        except Exception as error:
            logger.error("Muse expert rebalance: rank %d failed a step of the exchange: %r", rank, error)
            ok = False
        if agree is not None:
            agree(ok)
        elif not ok:
            raise RuntimeError("a step of the expert exchange failed")

    def exchange(out, into, unit):
        dist.all_to_all_single(
            into,
            out,
            output_split_sizes=[c * unit for c in plan.recv_counts[rank]],
            input_split_sizes=[c * unit for c in plan.send_counts[rank]],
            group=group,
        )

    def pack_sums():
        for j, (_, t) in enumerate(leaves):
            sums[:, j] = slot_checksums(_bytes(t)).index_select(0, send_idx)

    step(pack_sums)
    exchange(sums.view(-1), got.view(-1), 2 * k)
    capacity = min(send.numel(), recv.numel())
    received = 0
    for _, t in leaves:
        flat = _bytes(t)
        for a, b in chunk_ranges(flat.shape[1], plan.max_moves, capacity):
            width = b - a
            part = flat[:, a:b]
            out = send[: n_out * width].view(n_out, width)
            into = recv[: n_in * width]
            step(lambda: torch.index_select(part, 0, send_idx, out=out))
            exchange(out.view(-1), into, width)
            last.append((part, into, width))
            received += n_in * width
    step(lambda: None)
    return received, got


def verify_slots(leaves, plan: LayerPlan, rank: int, expected) -> int:
    """Moved slots of this rank whose bytes differ from the sender's checksums."""
    if not plan.recv[rank]:
        return 0
    idx = torch.tensor(plan.recv[rank], dtype=torch.long, device=expected.device)
    mine = torch.stack([slot_checksums(_bytes(t)).index_select(0, idx) for _, t in leaves], dim=1)
    return int((mine != expected).any(-1).any(-1).sum())


def permute_router(moe, router_src: Sequence[int]) -> None:
    """Router row and bias ``p`` take old row ``router_src[p]``, in place."""
    index = torch.tensor(router_src, dtype=torch.long, device=moe.gate.weight.device)
    for t in (moe.gate.weight.data, moe.gate.e_score_correction_bias.data):
        t.copy_(t.index_select(0, index))
    refresh = getattr(moe.gate, "refresh_derived_weights", None)
    if refresh is not None:
        refresh()


@functools.lru_cache(maxsize=1)
def _runtime():
    from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.runner_utils import capture_mode
    from sglang.srt.model_executor.runner_utils.prefill_graph import get_prefill_raw_num_tokens

    modes = (ForwardMode.EXTEND, ForwardMode.MIXED)
    return modes, capture_mode, get_in_autotune_dummy_run, get_prefill_raw_num_tokens


class _Abandon(Exception):
    """A rank's step failed before any bytes moved: every rank keeps its placement."""


class ExpertRebalancer:
    """Counts prefill routes and runs the rounds of one model over ``group``, the TP group
    coordinator (EP equals TP): its device group carries data, its CPU group agreements."""

    def __init__(self, moes, group, *, thresholds, guards, sample_tokens, staging_bytes, start,
                 exchange="the TP group", nccl_mib=0):
        self.moes = list(moes)
        self.group = group
        self.rank = group.rank_in_group
        self.world = group.world_size
        self.num_experts = self.moes[0].num_experts
        self.top_k = self.moes[0].top_k
        self.schedule = Schedule(thresholds)
        self.guards = tuple(guards)
        self.window = SampleWindow(SAMPLES, int(sample_tokens))
        self.staging_bytes = int(staging_bytes)
        self.start, self.exchange, self.nccl_mib = start, exchange, nccl_mib
        self.device = self.moes[0].gate.weight.device
        shape = (len(self.moes), self.num_experts)
        zeros = functools.partial(torch.zeros, dtype=torch.int32, device=self.device)
        self.ring = zeros((SAMPLES,) + shape)
        self.acc = zeros(shape)
        self.cur = zeros(shape)
        self.valid = zeros(1)
        self.weight = None
        self.tokens = 0
        self.pending = 0
        self.counting = False
        self.logged = False
        for i, moe in enumerate(self.moes):
            moe.route_counter, moe.route_counter_row = self, i
        self.reps = {}
        for i, moe in enumerate(self.moes):
            split = getattr(moe, "replica_split", None)
            if split is not None:
                row = moe.expert_placement or range(self.num_experts)
                self.reps[i] = [int(row[p]) if p >= 0 else -1 for p in split.primary_phys.tolist()]
        self.edges = len(next(iter(self.reps.values()), ()))
        mine = (sorted(self.reps), self.edges)
        self.frozen = set()
        if self.world > 1 and any(seen != mine for seen in group.all_gather_object(mine)):
            logger.warning("Muse expert rebalance: ranks hold different replica layers; every replica stays idle")
            self.frozen = {i for i, held in self.reps.items() if any(e >= 0 for e in held)}
            self.reps, self.edges = {}, 0

    def _log_armed(self) -> None:
        if self.logged:
            return
        self.logged = True
        logger.info(
            "Muse expert rebalance armed: rank=%d, %d MoE layers (%d BF16), start=%s, thresholds=%s tokens, "
            "guards=%s, samples=%d of %d+ tokens, replica layers=%d, staging=%d MiB, exchange=%s, "
            "nccl_comm_mib=%d",
            self.rank,
            len(self.moes),
            sum(1 for m in self.moes if not getattr(m, "nvfp4_checkpoint", True)),
            self.start,
            ",".join(map(str, self.schedule.thresholds)),
            ",".join(map(guard_text, self.guards)),
            SAMPLES,
            self.window.min_tokens,
            len(self.reps),
            self.staging_bytes >> 20,
            self.exchange,
            self.nccl_mib,
        )

    def begin_forward(self, forward_mode, rows: int) -> None:
        """Run a due round, then arm this forward's count of ``rows`` (or the replay's real) tokens."""
        self.pending = 0
        if self.schedule.done:
            return
        modes, capture, autotune, raw_tokens = _runtime()
        if capture.is_capture_mode or (torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()):
            self._log_armed()
            return
        if autotune():
            return
        self._log_armed()
        if self.schedule.due(self.tokens):
            self.run_round()
            if self.schedule.done:
                return self._finish()
        tokens = raw_tokens() or rows
        if forward_mode in modes and tokens > 0:
            self.cur.zero_()
            self.valid.fill_(tokens)
            self.pending = tokens

    def end_forward(self) -> None:
        """Merge this forward's counts into the sample, and keep the sample once full."""
        if not self.pending:
            return
        self.acc += self.cur
        self.tokens += self.pending
        slot = self.window.add(self.pending)
        self.pending = 0
        if slot is not None:
            self.ring[slot].copy_(self.acc)
            self.acc.zero_()

    def begin_body(self, forward_mode, rows: int, sp_active: bool) -> None:
        """This body's per-route weights: 1 for the real rows this rank counts, else 0."""
        self.counting = not self.schedule.done and forward_mode in _runtime()[0]
        if not self.counting:
            return
        local = -(-rows // self.world) if sp_active else rows
        i = torch.arange(local, dtype=torch.int32, device=self.device)
        if sp_active:
            keep = (i + self.rank * local) < self.valid
        else:
            keep = ((i % self.world) == self.rank) & (i < self.valid)
        self.weight = keep.to(torch.int32)[:, None].expand(local, self.top_k).reshape(-1)

    def count(self, layer_row: int, topk_ids) -> None:
        """Add this rank's share of one layer's routes (one ``index_add_``)."""
        ids = topk_ids.reshape(-1)
        if ids.numel() != self.weight.numel():
            logger.warning("Muse expert rebalance: %d routes for %d weights", ids.numel(), self.weight.numel())
            return
        self.cur[layer_row].index_add_(0, ids, self.weight)

    def _all_true(self, flag: bool) -> bool:
        if self.world == 1:
            return flag
        value = torch.tensor([int(flag)], dtype=torch.int64)
        dist.all_reduce(value, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        return bool(value.item())

    def _agree(self, ok: bool, what: str) -> None:
        if not self._all_true(ok):
            raise _Abandon(what)

    def _try(self, what: str, fn, *args):
        result, ok = None, True
        try:
            result = fn(*args)
        except Exception as error:
            logger.error("Muse expert rebalance: rank %d failed to %s: %r", self.rank, what, error)
            ok = False
        self._agree(ok, what)
        return result

    def _fit(self, samples: np.ndarray, current: list, guard):
        began = time.perf_counter()
        reps = np.full((len(current), self.edges), -1, dtype=np.int64)
        for i, held in self.reps.items():
            reps[i] = held
        try:
            from sglang.srt.layers.muse_spark import muse_spark_expert_fit as fit

            per_layer = [to_logical(samples[i], current[i]) for i in range(len(current))]
            rows, ratio, gain, adopted = decide(fit, per_layer, current, self.world, guard)
            rows = np.asarray(rows, dtype=np.int64)
            if rows.shape != (len(current), self.num_experts):
                raise ValueError(f"the fit returned rows of shape {rows.shape}")
            layers = [i for i in sorted(self.reps) if getattr(self.moes[i], "runtime_replicas", False)]
            if adopted and layers:
                picked = fit_replicas(np.stack([per_layer[i] for i in layers]), rows[layers], self.world,
                                      self.edges // self.world)
                reps[layers] = picked
        except Exception as error:
            logger.error("Muse expert rebalance fit failed, placement kept: %r", error)
            rows, ratio, gain, adopted = np.asarray(current, dtype=np.int64), 0.0, None, False
            for i, held in self.reps.items():
                reps[i] = held
        tail = [(time.perf_counter() - began) * 1e6, ratio * 1e6, -1e6 if gain is None else gain * 1e6, adopted]
        tail = np.asarray(tail, dtype=np.float64).astype(np.int64)
        return np.concatenate([rows.reshape(-1), reps.reshape(-1), tail])

    def _staging(self, need: int):
        size = min(need, self.staging_bytes // 2)
        floor = min(size, 1 << 20)
        while size >= max(1, floor):
            try:
                buffers = tuple(torch.empty(size, dtype=torch.uint8, device=self.device) for _ in range(2))
            except Exception:
                buffers = None
            if self._all_true(buffers is not None):
                return buffers
            buffers = None
            size //= 4
        return None

    def run_round(self) -> None:
        """Reduce, fit, check, move, verify and log; every rank of the group together."""
        number = self.schedule.rounds + 1
        guard = self.guards[self.schedule.advance(self.tokens)]
        probe = _MemoryProbe(self.device)
        with torch.no_grad():
            try:
                self._round(number, guard, probe)
            except _Abandon as reason:
                logger.error("Muse expert rebalance round %d abandoned on every rank, placement kept: "
                             "a rank failed to %s", number, reason)
            finally:
                probe.stop()

    def _round(self, number: int, guard, probe) -> None:
        layers, num_experts = len(self.moes), self.num_experts
        group = self.group.device_group
        order = self.window.order()
        current = [[int(x) for x in (m.expert_placement or range(num_experts))] for m in self.moes]
        stats = {"ratio": 0.0, "gain": -1.0, "adopted": False, "fit_ms": 0.0}
        plans, refused, began = {}, "no full sample yet", time.perf_counter()
        if order:
            index = torch.tensor(order, dtype=torch.long, device=self.device)
            samples = self._try("gather the samples", lambda: self.ring.index_select(0, index).cpu())
            if self.world > 1:
                dist.all_reduce(samples, group=self.group.cpu_group)
            samples = samples.numpy().astype(np.int64)
            tokens = np.asarray([self.window.tokens[s] for s in order], dtype=np.int64)
            match = (samples.sum(2) == tokens[:, None] * self.top_k).all()
            refused = "" if match else "routes differ from tokens x top-k"
        if not refused:
            payload = torch.zeros(layers * (num_experts + self.edges) + 4, dtype=torch.int64)

            def fit():
                payload.copy_(torch.from_numpy(self._fit(samples.transpose(1, 0, 2), current, guard)))

            self._try("fit", fit if self.rank == 0 else lambda: None)
            if self.world > 1:
                dist.broadcast(payload, src=self.group.ranks[0], group=self.group.cpu_group)
            flat = payload.numpy()
            fit_us, ratio, gain, adopted = (int(x) for x in flat[-4:])
            stats = {"ratio": ratio / 1e6, "gain": gain / 1e6, "adopted": bool(adopted), "fit_ms": fit_us / 1e3}
            fitted = flat[: layers * num_experts].reshape(layers, num_experts)
            picked = flat[layers * num_experts:-4].reshape(layers, self.edges)
            for i, moe in enumerate(self.moes):
                row, held = [int(x) for x in fitted[i]], self.reps.get(i, [])
                new = [int(x) for x in picked[i]] if i in self.reps else []
                if not is_placement(row, num_experts) or i in self.frozen:
                    continue
                if not valid_replicas(new, row, self.world):
                    new = [-1] * len(new)
                if row == current[i] and new == held:
                    continue
                leaves, why = expert_leaves(moe)
                if leaves is None:
                    plans, refused = {}, f"layer {moe.layer_idx}: {why}"
                    break
                plans[i] = (LayerPlan(current[i], row, self.world, held, new), row, leaves, new)
            if self.world > 1:
                held = placement_digest({i: current[i] + self.reps.get(i, []) for i in range(layers)})
                mine = (placement_digest({i: p[1] + p[3] for i, p in plans.items()}), sorted(plans), refused, held)
                if any(seen != mine for seen in self.group.all_gather_object(mine)):
                    plans, refused = {}, "ranks disagree on the plan"
        slot = {i: sum((t.numel() // t.shape[0]) * t.element_size() for _, t in p[2]) for i, p in plans.items()}
        if plans:
            staging = self._staging(max(max(p[0].max_moves * slot[i] for i, p in plans.items()), 1))
            if staging is None:
                plans, refused = {}, "no staging memory"
            else:
                done = self._exchange(plans, staging, group)
                staging = None
                self._commit(plans, done)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        memory = probe.stop()
        logger.info(
            "Muse expert rebalance round %d: rank=%d, tokens=%d, samples=%d, guard=%s, ratio=%.4f, gain=%.4f, "
            "adopted=%s, layers_moved=%d/%d, experts_moved=%d, bytes=%d (this rank received %d), "
            "slots_verified=%d, slots_mismatched=0, replicas=%d, fit_ms=%.1f, move_ms=%.1f, %s, "
            "placement_sha256=%s%s",
            number, self.rank, self.tokens, len(order), guard_text(guard), stats["ratio"], stats["gain"],
            stats["adopted"], len(plans), layers, sum(p[0].moved for p in plans.values()),
            sum(p[0].moved * slot[i] for i, p in plans.items()),
            sum(len(p[0].recv[self.rank]) * slot[i] for i, p in plans.items()),
            sum(len(p[0].recv[self.rank]) for p in plans.values()),
            sum(e >= 0 for held in self.reps.values() for e in held), stats["fit_ms"],
            (time.perf_counter() - began) * 1e3,
            memory,
            placement_digest({m.layer_idx: list(m.expert_placement or range(num_experts)) + self.reps.get(i, [])
                              for i, m in enumerate(self.moes)})[:16],
            f", kept: {refused}" if refused else "",
        )

    def _exchange(self, plans, staging, group) -> list:
        mismatched, done, steps = 0, [], [0]

        def agree(ok):
            steps[0] += 1
            self._agree(ok, "exchange")

        try:
            for i in sorted(plans):
                plan, _, leaves, _ = plans[i]
                if not plan.moved:
                    done.append(i)
                    continue
                _, sums = move_slots(leaves, plan, self.rank, group, *staging, agree=agree)
                done.append(i)
                try:
                    mismatched += verify_slots(leaves, plan, self.rank, sums)
                except Exception as error:
                    logger.error("Muse expert rebalance: rank %d could not verify: %r", self.rank, error)
                    mismatched += max(1, len(plan.recv[self.rank]))
        except Exception as error:
            if steps[0] > 2 or not isinstance(error, _Abandon):
                raise RuntimeError(f"Muse expert rebalance: the expert exchange failed after {len(done)} "
                                   "layers on every rank; the placement is inconsistent") from error
            raise
        total = torch.tensor([mismatched], dtype=torch.int64)
        if self.world > 1:
            dist.all_reduce(total, group=self.group.cpu_group)
        if total.item():
            logger.error("Muse expert rebalance: rank %d holds %d moved slots that differ from their "
                         "senders' checksums (%d on all ranks)", self.rank, mismatched, total.item())
            raise RuntimeError(f"Muse expert rebalance: {total.item()} moved expert slots failed their checksum")
        return done

    def _commit(self, plans, done) -> None:
        ok = True
        try:
            for i in done:
                plan, row, _, reps = plans[i]
                moe = self.moes[i]
                if plan.router_src != list(range(self.num_experts)):
                    permute_router(moe, plan.router_src)
                    moe.placement_phys_to_logical.copy_(torch.tensor(row, dtype=torch.int32, device=self.device))
                    moe.expert_placement = row
                    src = torch.tensor(plan.router_src, dtype=torch.long, device=self.device)
                    self.ring[:, i].copy_(self.ring[:, i].index_select(1, src))
                    self.acc[i].copy_(self.acc[i].index_select(0, src))
                if i in self.reps:
                    split, local, per = moe.replica_split, self.num_experts // self.world, len(reps) // self.world
                    slot_of = {e: q for q, e in enumerate(row)}
                    phys = [slot_of[e] if e >= 0 else -2 for e in reps]
                    split.primary_phys.copy_(torch.tensor(phys, dtype=torch.int32))
                    split.primary_rank.copy_(torch.tensor(
                        [q // local if q >= 0 else k // per for k, q in enumerate(phys)], dtype=torch.int32))
                    self.reps[i] = reps
                    moe.replica_rows = reps[self.rank * per:(self.rank + 1) * per]
                    moe.replica_active = sum(e >= 0 for e in reps)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        except Exception as error:
            logger.error("Muse expert rebalance: rank %d failed to update the routers: %r", self.rank, error)
            ok = False
        if not self._all_true(ok):
            raise RuntimeError("Muse expert rebalance: a rank failed to update its routers after the exchange")

    def _finish(self) -> None:
        self.counting = False
        self.ring = self.acc = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def _warm_up(group, device) -> None:
    data = torch.zeros(group.world_size * 16, dtype=torch.uint8, device=device)
    dist.all_to_all_single(torch.empty_like(data), data, group=group.device_group)
    torch.cuda.synchronize(device)


def _device_used_reader(device):
    try:
        torch.cuda.device_memory_used(device)
        return (lambda: torch.cuda.device_memory_used(device)), "nvml"
    except Exception:

        def read():
            free, total = torch.cuda.mem_get_info(device)
            return total - free

        return read, "cudaMemGetInfo"


class _MemoryProbe:
    """A round's memory: the caching allocator's peaks since the round began (its peak
    counters are reset at the start) and the device's used memory, read every PROBE_SECONDS
    on a helper thread; before, peak and after, in MiB."""

    def __init__(self, device):
        self.device, self.text, self.thread = device, "memory not read off CUDA", None
        if device.type != "cuda":
            return
        try:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            self.read, self.source = _device_used_reader(device)
            self.allocated, self.reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
            self.before = self.peak = self.read()
        except Exception as error:
            self.text = f"memory not read: {error!r}"
            return
        self.samples, self.done = 1, threading.Event()
        self.thread = threading.Thread(target=self._sample, name="muse-rebalance-memory", daemon=True)
        self.thread.start()

    def _sample(self) -> None:
        while not self.done.wait(PROBE_SECONDS):
            try:
                used = self.read()
            except Exception:
                return
            self.samples += 1
            self.peak = max(self.peak, used)

    def stop(self) -> str:
        """The round line's memory fields; the first call ends the sampling."""
        if self.thread is None:
            return self.text
        self.done.set()
        self.thread.join()
        self.thread = None
        try:
            torch.cuda.synchronize(self.device)
            after = self.read()
            mib = lambda x: x >> 20  # noqa: E731
            self.text = (
                f"allocated_mib={mib(self.allocated)}->{mib(torch.cuda.memory_allocated(self.device))} "
                f"(round peak {mib(torch.cuda.max_memory_allocated(self.device))}), "
                f"reserved_mib={mib(self.reserved)}->{mib(torch.cuda.memory_reserved(self.device))} "
                f"(round peak {mib(torch.cuda.max_memory_reserved(self.device))}), "
                f"device_used_mib={mib(self.before)}->{mib(after)} (round peak {mib(max(self.peak, after))}, "
                f"{self.samples + 1} {self.source} reads every {PROBE_SECONDS * 1e3:.0f} ms)"
            )
        except Exception as error:
            self.text = f"memory not read: {error!r}"
        return self.text


class _ExchangeGroup:
    """The TP group coordinator, with the device collectives of a round on their own communicator."""

    def __init__(self, tp, options):
        self.device_group = dist.new_group(tp.ranks, backend="nccl", pg_options=options)
        self.cpu_group, self.ranks, self.all_gather_object = tp.cpu_group, tp.ranks, tp.all_gather_object
        self.rank_in_group, self.world_size = tp.rank_in_group, tp.world_size


def _exchange_group(tp, ctas: int):
    if dist.get_world_size() != tp.world_size:
        return None, "a communicator of its own needs every process of the job in the TP group"
    try:
        options = dist.ProcessGroupNCCL.Options()
        options.config.max_ctas = ctas
    except Exception as error:
        return None, f"this torch sets no NCCL CTA limit ({error!r})"
    group, ok = None, True
    try:
        group = _ExchangeGroup(tp, options)
    except Exception as error:
        logger.error("Muse expert rebalance: rank %d could not create its communicator: %r", tp.rank_in_group, error)
        ok = False
    flag = torch.tensor([int(ok)], dtype=torch.int64)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    if not flag.item():
        return None, "a rank could not create the exchange's communicator"
    return group, ""


def _launch_reason(parallel) -> Optional[str]:
    if torch is None or not torch.cuda.is_available():
        return "it needs CUDA"
    if not 1 < parallel.tp_size == parallel.moe_ep_size or parallel.moe_tp_size != 1:
        return "it needs expert parallelism equal to TP, above 1"
    if getattr(parallel, "attn_dp_size", 1) != 1 or getattr(parallel, "pp_size", 1) != 1:
        return "it needs one attention DP group and one pipeline stage"
    return None


def _schedule(envs):
    thresholds = parse_thresholds(envs.SGLANG_MUSE_EXPERT_REBALANCE_TOKENS.get())
    guards = parse_guards(envs.SGLANG_MUSE_EXPERT_REBALANCE_GUARDS.get(), len(thresholds))
    if not thresholds:
        raise ValueError("SGLANG_MUSE_EXPERT_REBALANCE_TOKENS lists no threshold")
    return thresholds, guards


def replicas_wanted() -> bool:
    """Whether layers that can hold replicas get run-time replica slots; decided before
    the experts are built, from the launch only, so every rank decides alike."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel

    if not (envs.SGLANG_MUSE_EXPERT_REBALANCE.get() and envs.SGLANG_MUSE_EXPERT_REBALANCE_REPLICAS.get()):
        return False
    try:
        _schedule(envs)
    except ValueError:
        return False
    return _launch_reason(get_parallel()) is None


def arm(moes, table=None) -> Optional[ExpertRebalancer]:
    """The rebalancer of a loaded model, or None (one info line why): off by the switch, without
    CUDA, with EP size 1 or other than TP, DP attention, pipeline stages, no placeable layer or
    an unusable schedule, all the same on every rank."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_MUSE_EXPERT_REBALANCE.get():
        return None
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    moes = [m for m in moes if getattr(m, "placement_unsupported", "unknown") is None]
    reason = _launch_reason(parallel)
    if reason is None and (not moes or moes[0].gate.weight.device.type != "cuda"):
        reason = "no MoE layer on CUDA whose experts can be placed"
    elif reason is None and any(m.ep_rank != parallel.tp_group.rank_in_group for m in moes):
        reason = "EP ranks differ from TP ranks"
    elif reason is None:
        try:
            thresholds, guards = _schedule(envs)
        except ValueError as error:
            reason = f"unusable schedule: {error}"
    if reason:
        logger.info("Muse expert rebalance off: %s", reason)
        return None
    for moe in moes:
        if moe.placement_phys_to_logical is None:
            moe.placement_phys_to_logical = torch.arange(
                moe.num_experts, dtype=torch.int32, device=moe.gate.weight.device
            )
    device = moes[0].gate.weight.device
    group, ctas, exchange = parallel.tp_group, envs.SGLANG_MUSE_EXPERT_REBALANCE_NCCL_CTAS.get(), "the TP group"
    torch.cuda.synchronize(device)
    free = torch.cuda.mem_get_info(device)[0]
    if ctas > 0:
        group, why = _exchange_group(group, ctas)
        if why:
            logger.info("Muse expert rebalance off: %s", why)
            return None
        exchange = f"own NCCL communicator (max_ctas={ctas})"
    _warm_up(group, device)
    return ExpertRebalancer(
        moes,
        group,
        thresholds=thresholds,
        guards=guards,
        sample_tokens=envs.SGLANG_MUSE_EXPERT_REBALANCE_SAMPLE_TOKENS.get(),
        staging_bytes=envs.SGLANG_MUSE_EXPERT_REBALANCE_STAGING_MIB.get() << 20,
        start=f"table {table['sha256'][:16]}" if table else "identity",
        exchange=exchange,
        nccl_mib=max(0, free - torch.cuda.mem_get_info(device)[0]) >> 20,
    )

