"""NVFP4 placement table: rank start, expert -> placement [256], slot loads [kinds, 32]."""

import logging

import numpy as np
import torch

from sglang.srt.layers.muse_sm90.common import stock_path
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

EXPERTS = 256
SLOTS = 32
LOAD = 1 + EXPERTS

INTERVAL = 65536
FIRST = INTERVAL // 4  # first plan after one chunk
MIN_LOAD = 4 * FIRST
MINIMUM = (MIN_LOAD, 1 << 15)  # per kind: rows, weight reads
UNIT = 1 << 30
STEPS = 1024  # small-batch forwards before their first plan
START, STOP = 105, 102
MAX_SWAPS = 32
SENDS = 2
ROUNDS = 16

def table(start, device):
    enabled = not (stock_path("ep_balance") or stock_path("experts")) and get_parallel().moe_ep_size == 8
    row = [start, *range(EXPERTS), *[0] * SLOTS * (1 if stock_path("epbalv") else 2)] if enabled else [start]
    return torch.tensor(row, dtype=torch.int32, device=device)

def kinds(table):
    """Loads the table counts per slot: 0 (no table), 1 (large-batch rows), 2 (and small-batch weight reads)."""
    return max(0, table.numel() - LOAD) // SLOTS

def plan_layer(loads):
    """CPU disjoint swaps on [kind,rank,slot] int64 counts (numpy); lowest-index ties.
    Ignore undersampled kinds; lower the busiest share without taking any kind beyond its stop band."""
    totals = loads.sum((1, 2))
    loads = loads[totals >= MINIMUM[: len(totals)]]
    if len(loads) > 1:
        loads = loads * UNIT // loads.sum((1, 2), keepdims=True)
    count, ranks, slots = loads.shape
    total = int(loads.sum()) // max(count, 1)
    floor = total * STOP // (ranks * 100)
    sums, used, swaps = loads.sum(2), np.zeros((ranks, slots), dtype=np.int64), []
    while count and len(swaps) < MAX_SWAPS:
        peak = sums.max(0)
        hi = int(peak.argmax())
        top = int(peak[hi])
        if top * ranks * 100 <= total * (STOP if swaps else START):
            break
        # after[kind, rank, a, b]: the larger load of `hi` and `rank` once `hi` slot a and `rank` slot b swap.
        # An excluded swap (a used slot: +2^60 rows; a kind over its cap) scores `top` or more, so it never wins.
        give, back = loads[:, hi].copy(), sums[:, :, None] - loads
        give[0] += used[hi]
        back[0] += used
        after = np.maximum((sums[:, hi, None] - loads[:, hi])[:, None, :, None] + loads[:, :, None, :],
                           give[:, None, :, None] + back[:, :, None, :])
        cap = np.maximum(sums.max(1), floor)
        for k in np.flatnonzero(cap < top):  # over a cap >= top is already >= top
            np.putmask(after[k], after[k] > cap[k], top)
        worst = after.max(0).reshape(-1)
        i = int(worst.argmin())
        if worst[i] >= top:
            break
        rank, a, b = i // slots**2, i // slots % slots, i % slots
        moved = loads[:, rank, b] - loads[:, hi, a]
        loads[:, hi, a] += moved
        loads[:, rank, b] -= moved
        sums[:, hi] += moved
        sums[:, rank] -= moved
        used[hi, a] = used[rank, b] = 1 << 60
        swaps.append((hi, a, rank, b))
    return swaps

def plan_rounds(swaps, ranks):
    """First-fit rounds with at most SENDS records per rank."""
    rounds, sent = [], []
    for swap in swaps:
        a, b = swap[1], swap[3]
        i = next((i for i, n in enumerate(sent) if max(n[a], n[b]) < SENDS), len(sent))
        if i == len(sent):
            rounds.append([])
            sent.append([0] * ranks)
        rounds[i].append(swap)
        sent[i][a] += 1
        sent[i][b] += 1
    return rounds

def _rows(bank):
    """Slot-indexed weights, cached scales and counts. Descriptors alias weights."""
    scales = bank.get("_pf", {})
    return [bank["cu_w13"], bank["cu_w2"], bank["cu_gs13"], bank["cu_gs2"],
            *(scales[k] for k in ("gs13", "gs2") if k in scales), *bank["local_start"][LOAD:].view(-1, SLOTS)]

def _move(bank, slot, row, pack):
    """Preserve graph-captured storage."""
    start = 0
    for t in _rows(bank):
        piece = t[slot : slot + 1].reshape(-1).view(torch.uint8)
        other = row[start : start + piece.numel()]
        (other if pack else piece).copy_(piece if pack else other)
        start += piece.numel()

class EPBalancer:

    def __init__(self, experts):
        self.group = get_parallel().tp_group
        banks = [e.muse_banks["decode"] for e in experts if "decode" in getattr(e, "muse_banks", {})]
        even = self.group.world_size * SLOTS == EXPERTS
        self.banks = [bank for bank in banks if even and bank["local_start"].numel() > LOAD]
        self.interval = FIRST
        self.tokens = 0
        self.steps, self.wait = 0, STEPS
        self.rounds = []
        self.gathered = self.ready = None
        self.serving = False

    def step(self, forward_batch):
        if not self.banks:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("EP balance called inside graph capture")
        if self.gathered is not None:
            self._plan()
        if forward_batch.rids is None:
            self.serving = False
            return
        if not self.serving:
            for bank in self.banks:
                bank["local_start"][LOAD:].zero_()
            self.serving, self.tokens, self.steps = True, 0, 0
        if self.rounds:
            self._exchange()
        elif forward_batch.forward_mode.is_extend_without_speculative():
            if self.tokens >= self.interval:
                self.tokens, self.interval = 0, min(max(2 * self.interval, 2 * INTERVAL), 16 * INTERVAL)
                self._gather()
            self.tokens += forward_batch.extend_num_tokens
        elif kinds(self.banks[0]["local_start"]) > 1:  # decode and verify forwards: their own clock
            self.steps += 1
            if self.steps >= self.wait:
                self.steps, self.wait = 0, min(2 * self.wait, 16 * STEPS)
                self._gather(1)

    def _gather(self, kind=0):
        """Snapshot all ranks' tables at a tick of the clock of `kind` (0: large-batch tokens, 1: small-batch
        forwards); its counts age. The copy to the host runs ahead of this forward; the next step plans from it."""
        group = self.group
        mine = torch.stack([bank["local_start"] for bank in self.banks])
        every = mine.new_empty((group.world_size, *mine.shape))
        group.all_gather_into_tensor(every.view(-1), mine.view(-1))
        for bank in self.banks:
            bank["local_start"][LOAD:].view(-1, SLOTS)[kind] >>= 1
        self.gathered = every.to("cpu", non_blocking=True)
        self.ready = torch.cuda.Event() if every.is_cuda else None
        if self.ready is not None:
            self.ready.record()

    def _plan(self):
        """Swaps of every layer in exchange rounds, on the host from the snapshot (same plan as at the tick)."""
        if self.ready is not None:
            self.ready.synchronize()
        every, self.gathered, group = self.gathered, None, self.group
        mine = every[group.rank_in_group]
        starts = torch.arange(0, EXPERTS, SLOTS)[:, None]
        if (every[:, :, 0] != starts).any() or (every[:, :, 1:LOAD] != mine[:, 1:LOAD]).any():
            raise RuntimeError("EP balance: the ranks disagree on the expert placement")
        if (mine[:, 1:LOAD].sort(1).values != torch.arange(EXPERTS)).any():
            raise RuntimeError("EP balance: invalid permutation")
        loads = every[:, :, LOAD:].unflatten(2, (-1, SLOTS)).permute(1, 2, 0, 3).long().numpy()
        expert = mine[:, 1:LOAD].argsort(1).tolist()
        layers = [[(i, ra, sa, rb, sb, expert[i][SLOTS * ra + sa], expert[i][SLOTS * rb + sb])
                   for ra, sa, rb, sb in plan_layer(layer)] for i, layer in enumerate(loads)]

        swaps = [layer[k] for k in range(MAX_SWAPS) for layer in layers if k < len(layer)]
        self.rounds = plan_rounds(swaps, group.world_size)
        if swaps:
            logger.info("EP balance: %d swaps in %d rounds", len(swaps), len(self.rounds))

    def _exchange(self):
        """Pack, gather, unpack, then publish placement, in serving-stream order."""
        group, banks = self.group, self.banks
        me, world = group.rank_in_group, group.world_size
        size = max(sum(t[0].numel() * t.element_size() for t in _rows(bank)) for bank in banks)
        if (world + 1) * SENDS * size > 600_000_000:
            raise RuntimeError("EP balance scratch exceeds 600 MB")
        mine = torch.empty((SENDS, size), dtype=torch.uint8, device=banks[0]["cu_w13"].device)
        every = mine.new_empty((world, SENDS, size))
        for swaps in self.rounds[:ROUNDS]:
            sent, gets = [0] * world, []
            for i, ra, sa, rb, sb, _, _ in swaps:
                for rank, slot, peer in ((ra, sa, rb), (rb, sb, ra)):
                    if rank == me:
                        _move(banks[i], slot, mine[sent[me]], pack=True)
                        gets.append((banks[i], slot, peer, sent[peer]))
                sent[ra] += 1
                sent[rb] += 1
            group.all_gather_into_tensor(every.view(-1), mine.view(-1))
            for bank, slot, peer, at in gets:
                _move(bank, slot, every[peer, at], pack=False)
            for i, ra, sa, rb, sb, ea, eb in swaps:
                banks[i]["local_start"][1 + ea] = SLOTS * rb + sb
                banks[i]["local_start"][1 + eb] = SLOTS * ra + sa
        del self.rounds[:ROUNDS]
