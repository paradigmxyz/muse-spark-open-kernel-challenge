"""Expert re-placement for Muse Spark's EP MoE from routing counts: swaps between ranks and copies of hot experts.
Every rank runs the same integer plan, so each route is computed once."""

from __future__ import annotations

import functools
import logging
import time
from typing import List

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# Cumulative prefill token counts at which to re-place.
_THRESHOLDS = [16384, 262144]
_MAX_SWAPS = 3
_MIN_GAIN = 0.01
_START_SWAPS = 8
_START_MIN = 1024
_SPLIT_SWEEPS = 8
_COPY_SLOTS = 4
# Token counts at which only copies are re-picked, if the busiest rank was over 1 + _COPY_SKIP of the mean.
_COPY_AT = [65536, 1048576, 4194304]
_COPY_SKIP = 0.02


def swap_placement(load, p2l, ep: int, max_swaps: int, min_gain: float):
    """Return ``p2l`` after greedy swaps off the busiest rank while the gain is worth it."""
    p2l = p2l.clone()
    w = load[p2l].view(ep, -1).clone()
    m = w.shape[1]
    floor = min_gain * float(w.sum()) / ep
    for _ in range(max_swaps):
        rank = w.sum(1)
        hi = int(rank.argmax())
        d = w[hi].view(m, 1, 1) - w.view(1, ep, m)
        cost = torch.maximum(rank[hi] - d, rank.view(1, ep, 1) + d)
        cost[:, hi] = float("inf")
        best = int(cost.argmin())
        if float(rank[hi] - cost.view(-1)[best]) < floor:
            break
        a, r, b = best // (ep * m), (best // m) % ep, best % m
        sa, sb = hi * m + a, r * m + b
        p2l[sa], p2l[sb] = p2l[sb].clone(), p2l[sa].clone()
        w[hi, a], w[r, b] = w[r, b].clone(), w[hi, a].clone()
    return p2l


def eplb_enabled() -> bool:
    """Return whether experts may be re-placed: every TP rank must be one EP rank."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    return (
        envs.SGLANG_MUSE_EPLB.get()
        and parallel.moe_ep_size == parallel.tp_size > 1
        and not is_dp_attention_enabled()
    )


def copy_slots(num_local: int, hidden_size: int, intermediate_size: int) -> int:
    """Copy slots to allocate behind a rank's home expert slots, or 0."""
    from sglang.kernels.ops.moe import muse_spark_nvfp4_moe_sm90 as sm90

    if (
        not eplb_enabled()
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
        or num_local > 32
        or (hidden_size, intermediate_size) != (sm90.HIDDEN_SIZE, sm90.HIDDEN_SIZE)
    ):
        return 0
    return min(_COPY_SLOTS, sm90.X1_SLOTS - num_local)


def with_copy_slots(t: torch.Tensor, extra: int) -> torch.Tensor:
    """Return ``t`` with ``extra`` more leading slots, in place when its storage has room."""
    if extra <= 0:
        return t
    storage, shape = t.untyped_storage(), (t.shape[0] + extra, *t.shape[1:])
    start = t.data_ptr() - storage.data_ptr()
    if (
        t.is_contiguous()
        and t.dtype == torch.uint8
        and storage.nbytes() - start >= t[0].nbytes * shape[0]
    ):
        return torch.empty((0,), dtype=t.dtype, device=t.device).set_(
            storage, start, shape
        )
    return torch.cat((t, t.new_zeros((extra, *t.shape[1:]))))


def pick_copies(load, p2l, ep: int, x: int, held=()):
    """Return (expert, copy rank) pairs: hottest experts on the least busy ranks."""
    m = p2l.numel() // ep
    home = (torch.argsort(p2l) // m).tolist()
    w = load.tolist()
    rank = [0.0] * ep
    for e, v in enumerate(w):
        rank[home[e]] += v
    hot = [
        e
        for e in torch.argsort(load, descending=True, stable=True).tolist()
        if w[e] > 0
    ]
    free, out, at = [x] * ep, [], {e: r for e, r in held}

    def place(e, r):
        out.append((e, r))
        free[r] -= 1
        rank[r] += w[e] / 2
        rank[home[e]] -= w[e] / 2

    for e in hot[: ep * x]:
        if at.get(e, home[e]) != home[e] and free[at[e]]:
            place(e, at[e])
    kept = {e for e, _ in out}
    for e in hot:
        if len(out) == ep * x:
            break
        best = min(
            (r for r in range(ep) if r != home[e] and free[r]),
            key=lambda r: rank[r],
            default=None,
        )
        if e not in kept and best is not None:
            place(e, best)
    return out


class MuseExpertPlacer:
    """Owns the slot tables, the in-graph route counts and the re-placement."""

    def __init__(self, moes: List[torch.nn.Module], group):
        first = moes[0]
        self.moes, self.group = moes, group
        self.ep, self.rank = first.ep_size, first.ep_rank
        self.num_experts = e = first.num_experts
        n, dev = len(moes), first.gate.weight.device
        # l2p is updated in place: captured graphs follow.
        self.l2p = torch.arange(e, dtype=torch.int32, device=dev).repeat(n, 1)
        self.p2l = torch.arange(e).repeat(n, 1)
        self.p2l_dev = self.p2l.to(device=dev, dtype=torch.int32)
        # Slot counts since the last re-placement. Padded bucket rows add 0.
        self.counts = torch.zeros((n, e), dtype=torch.int64, device=dev)
        self.top_k = int(first.top_k)
        self._gather_bufs = {}
        self.load = torch.zeros((n, e), dtype=torch.float64)
        self.tokens, self.step = 0, 0
        self.started, self.row_ok = False, None
        # x: copy slots per rank per layer, behind the home slots.
        self.m = e // self.ep
        self.x = x = max(
            (moe.experts.sm90_w13.shape[0] - self.m for moe in moes), default=0
        )
        # All per-expert tensors the experts kernel reads, slot-major.
        self.tensors = [
            [
                p.data
                for _, p in sorted(moe.experts.named_parameters(recurse=False))
                if p.dim() and p.shape[0] in (self.m, self.m + x)
            ]
            for moe in moes
        ]
        # Slots move as byte views of the parameters' own storage.
        assert all(t.is_contiguous() for ts in self.tensors for t in ts)
        # The ones with copy slots; cp is the logical expert in each copy slot, rank-major, and
        # cp_slot its current home slot, read by the split kernel (updated in place).
        self.ctensors = [
            [t for t in ts if x and t.shape[0] == self.m + x] for ts in self.tensors
        ]
        self.cp = [[-1] * (self.ep * x) for _ in moes]
        self.cp_slot = torch.full(
            (n, max(1, self.ep * x)), -1, dtype=torch.int32, device=dev
        )
        # Per layer, summed by the split kernel over its passes: busiest rank's routes at home, after the split,
        # all routes, passes. The same on every rank.
        self.stats = torch.zeros((n, 4), dtype=torch.int64, device=dev)
        # (tokens, with swaps) of each coming re-placement.
        self.plan = sorted(
            (t, t in _THRESHOLDS) for t in set(_THRESHOLDS + (_COPY_AT if x else []))
        )
        self.next_log = 1 << 19
        for i, moe in enumerate(moes):
            moe.placer, moe.placer_row, moe.placer_map = self, i, self.l2p[i]
            moe._routing_op().set_local_expert_mapping(self.l2p[i])
            if x and moe.experts.sm90_w13.shape[0] == self.m + x:
                moe.experts.hot_split = functools.partial(self.split, i)

    def begin(self, forward_batch, num_tokens: int) -> None:
        """Arm recording for plain prefill passes."""
        mode = forward_batch.forward_mode
        self.row_ok = None
        if mode.is_extend() and not mode.is_target_verify():
            valid = getattr(forward_batch, "num_token_non_padded", None)
            rows = torch.arange(num_tokens, device=self.counts.device)
            ok = rows < valid.view(-1)[:1] if valid is not None else rows >= 0
            # What a route adds to its slot: 1 on a real row, 0 on a padded one.
            self.row_ok = (
                ok.to(torch.int64).view(-1, 1).expand(-1, self.top_k).reshape(-1)
            )

    def record(self, row: int, ids: torch.Tensor) -> None:
        if self.row_ok is None or self.row_ok.numel() != ids.numel():
            return
        self.counts[row].index_add_(0, ids.reshape(-1), self.row_ok)

    def split(self, row: int, ids: torch.Tensor) -> torch.Tensor:
        """Return this rank's local slot ids, sharing copied experts' rows with their copies."""
        from sglang.kernels.ops.moe.muse_spark_nvfp4_moe_sm90 import split_routes

        return split_routes(
            ids,
            self.cp_slot[row],
            self.stats[row],
            self.x,
            self.m,
            self.rank,
            _SPLIT_SWEEPS,
        )

    def realized(self):
        """Per layer busiest/mean since the last call: at home, with copies; passes."""
        st = self.stats.cpu().double()
        self.stats.zero_()
        tot = st[:, 2].clamp(min=1) / self.ep
        return st[:, 0] / tot, st[:, 1] / tot, st[:, 3]

    def to_logical(self, row: int, ids: torch.Tensor) -> torch.Tensor:
        return self.p2l_dev[row][ids.long()].to(ids.dtype)

    def on_pass_start(self, forward_batch) -> None:
        """Every rank calls this at the same passes, before the forward runs."""
        mode = forward_batch.forward_mode
        if not mode.is_extend() or mode.is_target_verify():
            # The first decode or verify pass.
            if not self.started and self.tokens >= _START_MIN:
                self.started = True
                self.rebalance(_START_SWAPS, 0.0, "startup")
                self.tokens = 0
                self.load.zero_()
            return
        if self.tokens == 0:
            # Drop what capture warmups counted.
            self.counts.zero_()
            self.stats.zero_()
        elif self.step < len(self.plan) and self.tokens >= self.plan[self.step][0]:
            swaps = self.plan[self.step][1]
            self.step += 1
            self.started = True
            self.rebalance(
                _MAX_SWAPS if swaps else 0, _MIN_GAIN, "serving" if swaps else "copies"
            )
        elif self.x and self.tokens >= self.next_log:
            home, split, passes = self.realized()
            on = passes > 0
            if bool(on.any()):
                logger.info(
                    "Muse EPLB: %d tokens: busiest/mean %.3f home, %.3f with copies (worst %.3f, %d passes)",
                    self.tokens,
                    float(home[on].mean()),
                    float(split[on].mean()),
                    float(split[on].max()),
                    int(passes.max()),
                )
        while self.tokens >= self.next_log:
            self.next_log *= 2
        self.tokens += int(forward_batch.extend_num_tokens or 0)

    @torch.no_grad()
    def rebalance(self, swaps: int, min_gain: float, label: str) -> None:
        start = time.perf_counter()
        # Summed so every rank decides alike.
        dist.all_reduce(self.counts, group=self.group)
        counts = self.counts.cpu().double()
        self.counts.zero_()
        self.load.scatter_add_(1, self.p2l, counts)
        home, split, passes = self.realized()
        on = passes > 0
        seen = (
            (float(home[on].mean()), float(split[on].mean()), float(split[on].max()))
            if bool(on.any())
            else (0.0, 0.0, 0.0)
        )
        # A copies-only re-placement skips the layers whose passes were level.
        level = (
            (on & (split <= 1 + _COPY_SKIP)).tolist()
            if label == "copies"
            else [False] * len(self.moes)
        )
        moved = 0
        for i in range(len(self.moes) if swaps else 0):
            new = swap_placement(self.load[i], self.p2l[i], self.ep, swaps, min_gain)
            if torch.equal(new, self.p2l[i]):
                continue
            moved += self._move(self.tensors[i], self.p2l[i], new)
            self.p2l[i] = new
            self.l2p[i].copy_(torch.argsort(new).to(torch.int32))
            self.p2l_dev[i].copy_(new)
        copied = (
            sum(self._place_copies(i) for i in range(len(self.moes)) if not level[i])
            if self.x
            else 0
        )
        self._gather_bufs.clear()
        if self.counts.is_cuda:
            torch.cuda.current_stream().synchronize()
            # Return the gather buffers: device memory stays flat.
            torch.cuda.empty_cache()
        logger.info(
            "Muse EPLB: %s re-placed %d experts after %d tokens in %.3f s (%d copies, %d slots; busiest/mean %.3f home, "
            "%.3f with copies, worst %.3f, %d layers kept)",
            label,
            moved,
            self.tokens,
            time.perf_counter() - start,
            copied,
            self.x,
            *seen,
            sum(level),
        )

    def _place_copies(self, i: int) -> int:
        """Re-pick layer i's copies and fetch the new ones from their home ranks."""
        x, m, old = self.x, self.m, self.cp[i]
        l2p = torch.argsort(self.p2l[i]).tolist()
        new, late = [-1] * len(old), []
        held = [(e, j // x) for j, e in enumerate(old) if e >= 0]
        for e, r in pick_copies(self.load[i], self.p2l[i], self.ep, x, held):
            kept = [j for j in range(r * x, r * x + x) if old[j] == e]
            if kept:
                new[kept[0]] = e
            else:
                late.append((e, r))
        for e, r in late:
            new[next(j for j in range(r * x, r * x + x) if new[j] < 0)] = e
        # Sources are home slots, destinations copy slots: no round reads what another wrote.
        want = [[] for _ in range(self.ep)]
        for j, e in enumerate(new):
            if e >= 0 and e != old[j]:
                want[l2p[e] // m].append((l2p[e] % m, j // x, m + j % x))
        for k in range(max(len(w) for w in want)):
            mine = want[self.rank][k][0] if k < len(want[self.rank]) else 0
            arrive = [
                (w[k][2], r)
                for r, w in enumerate(want)
                if k < len(w) and w[k][1] == self.rank
            ]
            for t in self.ctensors[i]:
                buf = self._gather(t, mine)
                for slot, r in arrive:
                    self._bytes(t, slot).copy_(buf[r : r + 1])
        fetched = sum(len(w) for w in want)
        self.cp[i] = new
        slots = [l2p[e] if e >= 0 else -1 for e in new]
        self.cp_slot[i, : len(slots)].copy_(torch.tensor(slots, dtype=torch.int32))
        return fetched

    def _move(self, tensors, old, new) -> int:
        """Move the experts that change slot, in rounds every rank runs alike; returns the number moved."""
        m, me = self.m, self.rank
        old_l, new_l = old.tolist(), new.tolist()
        where = {x: s for s, x in enumerate(old_l)}
        # (destination slot, source slot) pairs.
        moves = [(s, where[x]) for s, x in enumerate(new_l) if old_l[s] != x]
        # Moves inside this rank: read now, written after the rounds.
        held = [
            (s % m, [self._bytes(t, src % m).clone() for t in tensors])
            for s, src in moves
            if s // m == me and src // m == me
        ]
        leaving = [[] for _ in range(self.ep)]
        for s, src in moves:
            if s // m != src // m:
                leaving[src // m].append((src % m, s))
        unsent = {src for src, _ in leaving[me]}
        # All-gather: point-to-point sends would open NCCL channels to every peer, about 2 GB per GPU.
        for j in range(max(len(x) for x in leaving)):
            mine = leaving[me][j][0] if j < len(leaving[me]) else 0
            unsent.discard(mine)
            arrive = [
                (x[j][1] % m, r)
                for r, x in enumerate(leaving)
                if j < len(x) and x[j][1] // m == me
            ]
            # A slot whose own expert has not left yet takes its arrival later.
            late = [(slot, []) for slot, _ in arrive if slot in unsent]
            for t in tensors:
                buf = self._gather(t, mine)
                keep = iter(late)
                for slot, r in arrive:
                    if slot in unsent:
                        next(keep)[1].append(buf[r : r + 1].clone())
                    else:
                        self._bytes(t, slot).copy_(buf[r : r + 1])
            held += late
        for slot, bufs in held:
            for t, b in zip(tensors, bufs):
                self._bytes(t, slot).copy_(b)
        return len(moves)

    def _gather(self, t: torch.Tensor, slot: int) -> torch.Tensor:
        """All-gather every rank's ``slot`` of ``t`` into a reused [ep, bytes] buffer."""
        sent = self._bytes(t, slot)
        buf = self._gather_bufs.get(sent.shape[1])
        if buf is None:
            buf = self._gather_bufs[sent.shape[1]] = sent.new_empty(
                (self.ep, sent.shape[1])
            )
        dist.all_gather_into_tensor(buf, sent, group=self.group)
        return buf

    @staticmethod
    def _bytes(t: torch.Tensor, slot: int) -> torch.Tensor:
        """One slot of a slot-major tensor as a [1, bytes] view of its storage."""
        return t[slot : slot + 1].reshape(1, -1).view(torch.uint8)
