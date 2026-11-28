"""Online expert placement for Muse Spark's fused NVFP4 expert banks under expert parallelism (EP = TP).

Moves bytes only (weights and scales copied unchanged); at TP > 1 a placement changes the order of the per-rank partial
sums in the cross-rank reduction, at the same precision. Replicas (moves to N + rank): copies the kernel splits rows with.
"""

import hashlib
import json
import logging
import mmap
import os
import tempfile
import threading
import time
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

from sglang.kernels.ops.moe.muse_spark_moe_x1 import replica_forwards
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_flags, get_parallel

logger = logging.getLogger(__name__)

# The fused MoE kernel's 512-row launch (moe_x1 MAX_TOKENS): routes are counted on larger forwards, which use replicas.
ROUTE_STATS_MIN_TOKENS = 512
MAX_SWAPS_PER_LAYER = 8
MIN_GAIN = 0.02
STAGING_SLOTS = 16
SMALL_COPY_BYTES = 1 << 16
COMMIT_EVERY_FORWARDS = 64
COMMIT_COLD_FORWARDS = 2
MAX_FAILURES = 3
# First plan after one default prefill chunk of routes (memory_hook's chunked_prefill_size), then doubling.
REBALANCE_FIRST_TOKENS = 16384
REBALANCE_INTERVAL_TOKENS = 1048576
REBALANCE_SWAPS = 128
REBALANCE_TIMEOUT_S = 10
HISTORY_FORWARDS = 64
HISTORY_TOKENS = 4096
MIN_HISTORY_FORWARDS = 32


def plan_swaps(loads: np.ndarray, max_swaps: int = MAX_SWAPS_PER_LAYER, min_gain: float = MIN_GAIN) -> tuple:
    loads = np.array(loads, dtype=np.int64)
    loads = loads[None] if loads.ndim == 3 else loads
    layers, ranks, slots = loads.shape[1:]
    before = loads.sum(3).max(2).sum(0)
    plans = [[] for _ in range(layers)]
    for layer in range(layers if ranks > 1 else 0):
        x = loads[:, layer]
        for _ in range(max_swaps if before[layer] else 0):
            rank_load = x.sum(2)
            peak = rank_load.max(1)
            a = int(np.bincount(rank_load.argmax(1), peak * ranks - rank_load.sum(1), ranks).argmax())
            load_a = rank_load[:, a]
            d = x[:, a][:, None, :, None] - x[:, :, None, :]
            pair = np.maximum(load_a[:, None, None, None] - d, rank_load[:, :, None, None] + d)
            rest = np.stack([np.delete(rank_load, [a, b], 1).max(1, initial=0) for b in range(ranks)], 1)
            cost, pair = np.maximum(pair, rest[:, :, None, None]).sum(0), pair.sum(0)
            scale = int(pair.max()) + 1
            key = cost * scale + pair
            key[a] = np.iinfo(np.int64).max
            best = int(key.argmin())
            if key.flat[best] >= int(peak.sum()) * scale + int(load_a.sum()):
                break
            b, i, j = (int(v) for v in np.unravel_index(best, key.shape))
            x[:, [a, b], [i, j]] = x[:, [b, a], [j, i]]
            plans[layer].append((a, i, b, j))
    after = loads.sum(3).max(2).sum(0)
    for layer in range(layers):
        if plans[layer] and after[layer] > before[layer] * (1.0 - min_gain):
            plans[layer] = []
            after[layer] = before[layer]
    return plans, before, after


def plan_replicas(counts, owner, current, world, gain=MIN_GAIN, cand=12):
    """One layer's replica per rank (greedy)."""
    subs = (np.arange(1, 1 << world)[:, None] >> np.arange(world)) & 1
    c = counts.astype(np.float32)
    F = np.stack([np.bincount(owner, x, world) for x in c]).astype(np.float32) @ subs.T
    pool = np.union1d(np.argsort(-c.max(0), kind="stable")[:cand], current[current >= 0])
    cut = (subs[:, owner[pool]].T[:, None] * (1 - subs.T)[None]).astype(np.float32)
    out = np.full(world, -1)
    for _ in range(world):
        val = ((F[:, None, None] - c[:, pool, None, None] * cut) / subs.sum(1)).max(-1).mean(0)
        val[(owner[pool][:, None] == np.arange(world)) | (out >= 0) | np.isin(pool, out)[:, None]] = np.inf
        val[pool[:, None] == current] *= 1 - gain
        p, h = np.unravel_index(val.argmin(), val.shape)
        if not np.isfinite(val[p, h]):
            break
        out[h] = pool[p]
        F -= c[:, pool[p], None] * cut[p, h]
    return out


def gain_order(plans: list, before: np.ndarray, after: np.ndarray) -> list:
    return sorted((layer for layer, plan in enumerate(plans) if plan), key=lambda layer: (-(int(before[layer]) - int(after[layer])), layer))


def cap_swaps(plans: list, order: list, limit: int) -> Tuple[list, list]:
    """The swaps of ``order``'s first layers (about ``limit``) and the layers left."""
    swaps, i = [], 0
    while i < len(order) and (not swaps or len(swaps) + len(plans[order[i]]) <= limit):
        swaps += [(order[i], *s) for s in plans[order[i]]]
        i += 1
    return swaps, order[i:]


def apply_swaps(p2l: np.ndarray, swaps: Sequence, slots: int) -> np.ndarray:
    """Apply ``swaps`` to ``p2l`` in place; return the logical -> physical table."""
    for layer, ra, sa, rb, sb in swaps:
        pa, pb = ra * slots + sa, rb * slots + sb
        p2l[layer, pa], p2l[layer, pb] = p2l[layer, pb], p2l[layer, pa]
    l2p = np.empty_like(p2l)
    np.put_along_axis(l2p, p2l, np.broadcast_to(np.arange(p2l.shape[1]), p2l.shape), 1)
    return l2p


def plan_batches(p2l: np.ndarray, swaps: Sequence, slots: int, capacity: int = STAGING_SLOTS) -> list:
    batches, rooms = [], []
    for layer in dict.fromkeys(s[0] for s in swaps):
        new = p2l[layer : layer + 1].copy()
        apply_swaps(new, [(0, *s[1:]) for s in swaps if s[0] == layer], slots)
        where = np.argsort(p2l[layer])
        moves = [(layer, int(where[new[0, p]]), int(p)) for p in np.nonzero(new[0] != p2l[layer])[0]]
        need = {}
        for _, _, dst in moves:
            need[dst // slots] = need.get(dst // slots, 0) + 1
        if not moves or max(need.values()) > capacity:
            continue
        for batch, room in zip(batches, rooms):
            if all(room.get(r, 0) + n <= capacity for r, n in need.items()):
                break
        else:
            batch, room = [], {}
            batches.append(batch)
            rooms.append(room)
        batch += moves
        for r, n in need.items():
            room[r] = room.get(r, 0) + n
    return batches


class _Vote:

    def __init__(self, path, rank, world):
        self.path, self.rank, self.world = path, rank, world

    def decision(self) -> Optional[str]:
        try:
            return os.readlink(self.path + ".d")
        except OSError:
            return None

    def decide(self, value: str) -> Optional[str]:
        try:
            os.symlink(value, self.path + ".d")
        except OSError:
            pass
        return self.decision()

    def _acks(self):
        try:
            return [os.readlink(f"{self.path}.a{r}") for r in range(self.world)]
        except OSError:
            return None

    def at_commit(self, history: int, staged: bool) -> bool:
        try:
            os.symlink(str(history), f"{self.path}.a{self.rank}")
        except OSError:
            staged = False
        deadline = time.monotonic() + REBALANCE_TIMEOUT_S
        while (acks := self._acks()) is None and self.decision() is None and time.monotonic() < deadline:
            time.sleep(0.0005)
        ok = staged and acks is not None and len(set(acks)) == 1
        return self.decide("commit" if ok else "abort") == "commit"


class _Batch:
    def __init__(self, vote: _Vote, mine: list, p2l: np.ndarray, held: np.ndarray):
        self.vote, self.mine, self.p2l, self.held = vote, mine, p2l, held
        self.done = threading.Event()
        self.committed = False
        self.at = None
        self.ms = [0.0] * 3


class ExpertPlacement:
    def __init__(self, moes: Sequence, group, base: str, key: str) -> None:
        self.moes = list(moes)
        self.world, self.rank = group.world_size, group.rank_in_group
        bank = self.moes[0].experts.fused_moe_bank
        self.num_experts = self.moes[0].num_experts
        self.slots = self.num_experts // self.world
        self.index = {moe.layer_idx: i for i, moe in enumerate(self.moes)}
        self.device = device = bank.w1.device
        layers = len(self.moes)
        self.p2l = np.tile(np.arange(self.num_experts, dtype=np.int64), (layers, 1))
        self.l2p = torch.arange(self.num_experts, dtype=torch.int32, device=device).repeat(layers, 1)
        self.p2l_device, self.l2p_next, self.p2l_next = (self.l2p.clone() for _ in range(3))
        self.replicas = bank.w1.shape[0] > self.slots
        self.held = np.full((layers, self.world), -1)
        self.rep = torch.full((layers, 8), -1, dtype=torch.int32, device=device)
        self.rep_next = self.rep.clone()
        self.counts = torch.zeros((layers, self.num_experts + 1), dtype=torch.int64, device=device)
        self.snapshot = self.counts.clone()
        self.ring = self.counts.new_zeros((HISTORY_FORWARDS, *self.counts.shape))
        self.kept = self.mark = 0
        self._one = torch.ones(1, dtype=torch.int64, device=device)
        self.staging = [t.new_empty((STAGING_SLOTS, *t.shape[1:])) for t in self._bank_tensors(0)]
        self.slot_bytes = sum(t[0].numel() * t.element_size() for t in self.staging)
        self.pinned = torch.zeros(STAGING_SLOTS * self.slot_bytes, dtype=torch.uint8).pin_memory()
        self.dir = f"{base}/sglang-ep-{key}"
        self.tokens = self.step = self.history = 0
        self.next_at = REBALANCE_FIRST_TOKENS
        self.at = None
        self.started_rounds = self.ended_rounds = 0
        self.batches = self.grown = self.failures = 0
        self.round_error = False
        self.tag = None
        self.rest = []
        self.started = False
        self.pending = None
        self.want = None
        self.wake = threading.Event()
        for i, moe in enumerate(self.moes):
            moe.set_expert_placement(self, self.l2p[i])
            if self.replicas:
                moe.experts.fused_moe_bank.rep = self.rep[i]

    def _bank_tensors(self, i: int) -> Tuple[torch.Tensor, ...]:
        bank = self.moes[i].experts.fused_moe_bank
        return bank.w1, bank.w2, bank.g1, bank.g2

    def record(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        if self.rank or topk_ids.shape[0] <= ROUTE_STATS_MIN_TOKENS:  # only rank 0 reads its counts
            return
        row = self.counts[self.index[layer_id]]
        row.index_add_(0, topk_ids.reshape(-1) + 1, self._one.expand(topk_ids.numel()))

    def to_logical(self, layer_id: int, topk_ids: torch.Tensor) -> torch.Tensor:
        table = self.p2l_device[self.index[layer_id]]
        logical = table[topk_ids.clamp(min=0).long()].to(topk_ids.dtype)
        return torch.where(topk_ids >= 0, logical, topk_ids)

    def before_forward(self, forward_batch) -> None:
        if get_flags().dp.capturing_prefill_graph or torch.cuda.is_current_stream_capturing():
            return
        if not self.started:
            self.counts.zero_()
            self.started = True
            logger.info("Muse Spark expert placement: first forward, %d layers eligible (EP%d), exchange through %s", len(self.moes), self.world, self.dir)
            threading.Thread(target=self._work, name="expert-placement", daemon=True).start()
        ids = forward_batch.input_ids
        num_tokens = (ids if ids is not None else forward_batch.positions).shape[0]
        self.step += 1
        self.history = (self.history * 1000003 + num_tokens) % (1 << 61)
        if self.step == self.at:
            self._commit()
        if num_tokens > ROUTE_STATS_MIN_TOKENS:
            if self.rank == 0 and self.kept < HISTORY_FORWARDS and self.tokens >= self.mark:
                self.ring[self.kept].copy_(self.counts)
                self.kept += 1
                self.mark = self.tokens + HISTORY_TOKENS
            limit = envs.SGLANG_MUSE_SPARK_PLACEMENT_MAX_REBALANCES.get()
            if self.at is None and self.failures < MAX_FAILURES and self.tokens >= self.next_at and (limit < 0 or self.started_rounds < limit):
                self.spacing = COMMIT_EVERY_FORWARDS if self.grown else COMMIT_COLD_FORWARDS
                self.at, self.batches, self.round_error = self.step + self.spacing * (2 if self.grown else 1), 0, False
                self.started_rounds += 1
                if self.rank == 0:
                    self.snapshot.copy_(self.counts)
                    event = torch.cuda.Event()
                    event.record()
                    self.want = (self.tokens, event, time.perf_counter(), self.kept)
                    self.wake.set()
            self.tokens += num_tokens

    @torch.no_grad()
    def _commit(self):
        start, deadline = time.perf_counter(), time.monotonic() + REBALANCE_TIMEOUT_S
        while self.pending is None and self.started_rounds > self.ended_rounds and time.monotonic() < deadline:
            time.sleep(0.0005)
        batch = self.pending
        if batch is None:
            late = self.started_rounds > self.ended_rounds
            if late:
                if self.tag is not None:
                    _Vote(f"{self.dir}/{self.tag}", self.rank, self.world).decide("abort")
                logger.warning("Muse Spark expert placement: off (a batch was not staged in %d s)", REBALANCE_TIMEOUT_S)
            self._end_round()
            if late:
                self.failures = MAX_FAILURES
            return
        verdict = batch.vote.at_commit(self.history, True)
        waited, batch.at = time.perf_counter(), self.step
        batch.ms[0] = (waited - start) * 1e3
        if verdict:
            torch.cuda.synchronize()
            drained = time.perf_counter()
            for j, (i, _, dst) in enumerate(batch.mine):
                for t, s in zip(self._bank_tensors(i), self.staging):
                    t[self._at(dst)[1]].copy_(s[j])
            self.l2p.copy_(self.l2p_next)
            self.p2l_device.copy_(self.p2l_next)
            self.rep.copy_(self.rep_next)
            self.held = batch.held
            self.counts.zero_()
            self.kept = self.mark = 0
            torch.cuda.synchronize()
            self.p2l = batch.p2l
            batch.ms[1:] = (drained - waited) * 1e3, (time.perf_counter() - drained) * 1e3
        batch.committed = verdict
        self.round_error |= not verdict
        self.batches += 1
        self.pending = None
        self.at = self.step + self.spacing
        batch.done.set()

    def _end_round(self):
        self.failures = self.failures + 1 if self.round_error else 0
        self.grown += not self.round_error
        wait = REBALANCE_FIRST_TOKENS if self.round_error else min(REBALANCE_FIRST_TOKENS << min(self.grown, 32), REBALANCE_INTERVAL_TOKENS)
        self.next_at = self.tokens + wait
        if not self.batches:
            self.kept = self.mark = 0
        self.at = self.want = None
        if self.failures == MAX_FAILURES:
            logger.warning("Muse Spark expert placement: off after %d aborted rebalances in a row", self.failures)

    def _work(self):
        try:
            with torch.inference_mode(), torch.cuda.device(self.device):
                self.side = torch.cuda.Stream()
                self._serve()
        except BaseException as e:  # noqa: BLE001
            logger.warning("Muse Spark expert placement: off on this rank (%s: %s)", type(e).__name__, str(e)[:300])

    def _publish(self, name, data):
        tmp = f"{self.dir}/{name}.tmp"
        with open(tmp, "w") as f:
            f.write(data)
        os.rename(tmp, f"{self.dir}/{name}")

    def _wait(self, name, timeout):
        path, deadline = f"{self.dir}/{name}", time.monotonic() + (timeout or 0)
        while not os.path.lexists(path):
            if timeout is not None and time.monotonic() > deadline:
                raise TimeoutError(f"no {name} after {timeout} s")
            time.sleep(0.02 if timeout is None else 0.001)
        return path

    def _drain(self, event=None):
        if event is None:
            event = torch.cuda.Event()
            event.record(self.side)
        while not event.query():
            time.sleep(0.0005)

    def _serve(self):
        os.makedirs(self.dir, exist_ok=True)
        self._publish(f"e{self.rank}", json.dumps(sorted(self.index)))
        self._check()
        n = 0
        while True:
            started = time.perf_counter()
            if self.rank == 0:
                if not self.rest:
                    self.wake.wait()
                    self.wake.clear()
                    started = self.want[2]
                    self._plan()
                plan = self._round()
                self._publish(f"{n}.plan", json.dumps(plan))
            else:
                with open(self._wait(f"{n}.plan", None)) as f:
                    plan = json.load(f)
                started = time.perf_counter()
            done, stall, error, at = 0, [0.0] * 4, None, []
            for k, moves in enumerate(plan["batches"]):
                if error is None:
                    error, ms = self._batch(f"{n}.{k}", moves)
                    at.append(self.last_at)
                    done += error is None
                    stall = [max(a, b) for a, b in zip(stall, ms)]
            logger.info(
                "Muse Spark expert placement: rebalance %d %s: %d of %d batches committed%s in %.2f s; exchange at most "
                "%.2f s per batch; scheduler stall per commit at most %.1f ms for acknowledgements + %.1f ms drain + "
                "%.1f ms copies; before forwards %s%s",
                *(n, plan["text"], done, len(plan["batches"]), f", then aborted ({error})" if error else ""),
                *(time.perf_counter() - started, stall[3], *stall[:3], at),
                "; replica split in %d captured graphs, %d without pull" % tuple(replica_forwards) if self.replicas else "",
            )
            if error or not plan["more"]:
                self.rest = []
                self.ended_rounds += 1
            n += 1

    def _plan(self):
        self._drain(self.want[1])
        with torch.cuda.stream(self.side):
            counts = self.snapshot.cpu().numpy()[None]
            kept = self.ring[: self.want[3]].cpu().numpy()
        if len(kept) >= MIN_HISTORY_FORWARDS:
            counts = np.diff(np.concatenate([kept, counts]), axis=0)
        common = set(self.index)
        for r in range(1, self.world):
            with open(self._wait(f"e{r}", REBALANCE_TIMEOUT_S)) as f:
                common &= set(json.load(f))
        loads = counts[:, :, 1:].reshape(len(counts), len(self.moes), self.world, self.slots).copy()
        for moe in self.moes:
            if moe.layer_idx not in common:
                loads[:, self.index[moe.layer_idx]] = 0
        self.logical = np.zeros_like(loads.reshape(len(loads), len(self.moes), -1))
        np.put_along_axis(self.logical, np.broadcast_to(self.p2l, self.logical.shape), loads.reshape(self.logical.shape), 2)
        plans, before, after = plan_swaps(loads)
        mean = np.maximum(loads.sum((0, 2, 3)), 1) / self.world
        self.plans, self.rest, self.now, self.after = plans, gain_order(plans, before, after), before / mean, after / mean
        if self.replicas and self.grown:
            l2p, self.picks = apply_swaps(self.p2l.copy(), [(i, *s) for i, p in enumerate(plans) for s in p], self.slots), []
            for i in range(len(self.moes)):
                want = plan_replicas(self.logical[::8, i], l2p[i] // self.slots, self.held[i], self.world)
                self.picks.append([(i, int(l2p[i, e]), self.num_experts + r) for r, e in enumerate(want) if e >= 0 and e != self.held[i, r]])
        self.text = f"after {self.want[0]} prefill tokens: %d swaps in %d of {len(common)} layers%s, %d experts (%.0f MiB) moved"
        obs = self.now
        self.used, worst = max(1, int((obs > 0).sum())), int(np.argmax(obs))
        self.text += f"; busiest/mean rank routes over {len(loads)} forwards {obs.sum() / self.used:.3f} -> %.3f planned (worst layer {self.moes[worst].layer_idx}: {obs[worst]:.3f})"

    def _round(self):
        swaps, self.rest = cap_swaps(self.plans, self.rest, REBALANCE_SWAPS)
        kept = [*{s[0] for s in swaps}]
        self.now[kept] = self.after[kept]
        batches = plan_batches(self.p2l, swaps, self.slots, STAGING_SLOTS)
        copies = []
        if self.replicas and not self.rest and self.grown:
            copies = self.picks
            batches += [b for k in range(0, len(copies), STAGING_SLOTS) if (b := sum(copies[k : k + STAGING_SLOTS], []))]
            copies = sum(copies, [])
        moved = sum(len(b) for b in batches)
        more = f" ({len(self.rest)} more layers follow)" if self.rest else ""
        text = self.text % (len(swaps), len(kept), more, moved, moved * self.slot_bytes / 2**20, self.now.sum() / self.used)
        text += f" ({len(copies)} replica copies)" * self.replicas
        batches = [[(self.moes[i].layer_idx, s, d) for i, s, d in b] for b in batches]
        return {"batches": batches, "more": bool(self.rest), "text": text}

    def _check(self):
        slots, started, k = self.slots, time.perf_counter(), min(self.slots, STAGING_SLOTS)
        moves = [(self.moes[0].layer_idx, r * slots + j, (r + 1) % self.world * slots + j) for r in range(self.world) for j in range(k)]
        try:
            self._stage("check", moves, _Vote(f"{self.dir}/check", self.rank, self.world))
        finally:
            self._drop("check")
        logger.info("Muse Spark expert placement: exchange check, %d experts (%.0f MiB) from rank %d and all %d ranks staged in %.2f s", *(k, k * self.slot_bytes / 2**20), *((self.rank - 1) % self.world, self.world, time.perf_counter() - started))

    def _at(self, p):
        return divmod(p, self.slots) if p < self.num_experts else (p - self.num_experts, self.slots)

    def _drop(self, tag):
        for end in ("", ".tmp"):
            if os.path.exists(name := f"{self.dir}/{tag}.x{self.rank}{end}"):
                os.unlink(name)

    def _batch(self, tag, moves):
        vote = _Vote(f"{self.dir}/{tag}", self.rank, self.world)
        started, self.tag, self.last_at = time.perf_counter(), tag, None
        try:
            batch = self._stage(tag, moves, vote)
        except Exception as e:  # noqa: BLE001
            vote.decide("abort")
            self._drop(tag)
            return f"{type(e).__name__}: {str(e)[:200]}", [0.0, 0.0, 0.0, time.perf_counter() - started]
        staged = time.perf_counter() - started
        self.pending = batch
        self._drop(tag)
        batch.done.wait()
        self.last_at = batch.at
        return (None if batch.committed else "a rank did not stage or agree"), [*batch.ms, staged]

    def _stage(self, tag, moves, vote):
        slots, rank, size = self.slots, self.rank, self.slot_bytes
        sent = {}
        for layer, src, dst in moves:
            if src // slots != self._at(dst)[0]:
                sent.setdefault(src // slots, []).append((layer, src))
        mine = [(self.index[layer], src, dst) for layer, src, dst in moves if self._at(dst)[0] == rank]
        if len(mine) > STAGING_SLOTS:
            raise ValueError("batch larger than the staging")
        if vote.decision() is not None:
            raise FileExistsError("decided before staged")
        p2l, held = self.p2l.copy(), self.held.copy()
        for layer, src, dst in moves:
            i = self.index[layer]
            if dst < self.num_experts:
                p2l[i, dst] = self.p2l[i, src]
            else:
                held[i, dst - self.num_experts] = self.p2l[i, src]
        with torch.cuda.stream(self.side):
            out = sent.get(rank, [])
            if out:
                tmp = f"{self.dir}/{tag}.x{rank}.tmp"
                fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                try:
                    os.posix_fallocate(fd, 0, len(out) * size)
                    host = torch.frombuffer(mmap.mmap(fd, len(out) * size), dtype=torch.uint8)
                finally:
                    os.close(fd)
                for k in range(0, len(out), STAGING_SLOTS):
                    at = 0
                    for layer, src in out[k : k + STAGING_SLOTS]:
                        for t in self._bank_tensors(self.index[layer]):
                            view = t[src % slots].reshape(-1).view(torch.uint8)
                            self.pinned[at : at + view.numel()].copy_(view, non_blocking=True)
                            at += view.numel()
                    self._drain()
                    host[k * size : k * size + at].copy_(self.pinned[:at])
                del host
                os.rename(tmp, f"{self.dir}/{tag}.x{rank}")
            files, late = {}, []
            for j, (i, src, _) in enumerate(mine):
                owner = src // slots
                if owner == rank:
                    late += [(s[j], t[src % slots]) for t, s in zip(self._bank_tensors(i), self.staging)]
                    continue
                if owner not in files:
                    with open(self._wait(f"{tag}.x{owner}", REBALANCE_TIMEOUT_S), "rb") as f:
                        files[owner] = torch.frombuffer(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY), dtype=torch.uint8)
                    if files[owner].numel() != len(sent[owner]) * size:
                        raise ValueError(f"rank {owner}'s file has the wrong size")
                at, staged = sent[owner].index((self.moes[i].layer_idx, src)) * size, 0
                for s in self.staging:
                    view = s[j].reshape(-1).view(torch.uint8)
                    if view.numel() > SMALL_COPY_BYTES:
                        pin = self.pinned[j * size + staged : j * size + staged + view.numel()]
                        late.append((view, pin.copy_(files[owner][at : at + view.numel()])))
                        staged += view.numel()
                    else:
                        late.append((view, files[owner][at : at + view.numel()].pin_memory()))
                    at += view.numel()
            l2p = np.argsort(p2l, axis=1)
            rep = np.where(held >= 0, np.take_along_axis(l2p, np.maximum(held, 0), 1), -1)
            rep[rep // slots == np.arange(self.world)] = -1
            tables = [(self.l2p_next, l2p), (self.p2l_next, p2l), (self.rep_next[:, : self.world], rep)]
            late += [(t, torch.from_numpy(a.astype(np.int32)).pin_memory()) for t, a in tables]
            for dst, src in late:
                dst.copy_(src, non_blocking=True)
            self._drain()
        del files, late, dst, src
        os.symlink("1", f"{self.dir}/{tag}.s{rank}")
        for r in range(self.world):
            self._wait(f"{tag}.s{r}", REBALANCE_TIMEOUT_S)
        return _Batch(vote, mine, p2l, held)


def build_expert_placement(moes: Sequence) -> Optional[ExpertPlacement]:
    """The placement for a model's fused-bank MoE layers (EP = TP > 1), or None."""
    moes = list(moes)
    if not moes:
        return None
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    parallel = get_parallel()
    group = parallel.tp_group
    world = group.world_size
    banks = [(moe, bank) for moe in moes if (bank := getattr(moe.experts, "fused_moe_bank", None)) is not None]
    eligible = [moe for moe, bank in banks if (n := moe.num_experts // world) * world == moe.num_experts and bank.w1.shape[0] - n in (0, 1) and bank.lo == n * group.rank_in_group]
    comm = getattr(group, "pynccl_comm", None)
    reason = None
    if not envs.SGLANG_ENABLE_MUSE_SPARK_EXPERT_PLACEMENT.get():
        reason = "disabled"
    elif parallel.moe_ep_size != parallel.tp_size or parallel.moe_tp_size != 1:
        reason = "EP differs from TP"
    elif parallel.moe_ep_size == 1:
        reason = "EP1"
    elif parallel.pp_size != 1:
        reason = "pipeline parallel"
    elif is_dp_attention_enabled():
        reason = "DP attention"
    elif not eligible:
        reason = "no fused banks"
    elif getattr(comm, "unique_id", None) is None:
        reason = "no id shared by the ranks"
    if reason is not None:
        logger.info("Muse Spark expert placement: off (%s)", reason)
        return None
    key = hashlib.sha1(bytes(comm.unique_id.internal)).hexdigest()[:16]
    base = "/dev/shm"
    if not os.path.isdir(base) or (v := os.statvfs(base)).f_blocks * v.f_frsize < world * STAGING_SLOTS * (64 << 20):
        base = tempfile.gettempdir()
    placement = ExpertPlacement(eligible, group, base, key)
    logger.info(
        "Muse Spark expert placement: ready, %d of %d MoE layers eligible (EP%d), staging %.0f MiB (%d expert slots), "
        "exchange through %s; first rebalance after %d prefill tokens, then at intervals doubling up to %d; replicas %s",
        *(len(eligible), len(moes), world, STAGING_SLOTS * placement.slot_bytes / 2**20, STAGING_SLOTS),
        *(placement.dir, REBALANCE_FIRST_TOKENS, REBALANCE_INTERVAL_TOKENS, "on" if placement.replicas else "off"),
    )
    return placement
