"""Expert replicas for the native-layout NVFP4 MoE under TP attention + EP: pooled copies of other ranks' experts,
placed alike on all ranks from all-reduced routing counts; each pair is computed once, with its expert's weights.
"""

from __future__ import annotations

import contextlib
import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

# muse_spark_moe_native.cu's limits and table: slots [0, NLOCAL) own, [NLOCAL, MAXS) replicas; KMAX items, CMAX copies.
NLOCAL, MAXS, NBIN, KMAX, CMAX = 32, 64, 256, 64, 8
RT_ITEM = 8
RT_EXP = RT_ITEM + NBIN
RT_NC = RT_EXP + KMAX
RT_RANK = RT_NC + KMAX
RT_SLOT = RT_RANK + KMAX * CMAX
RT_POOL = RT_SLOT + KMAX * CMAX
RT_INTS = RT_POOL + MAXS - NLOCAL
# Pairs costing one expert's weight stream (H200: ~13 us per active expert, ~0.13 us per pair).
SLOT_COST_PAIRS = 96
# A layer whose busiest rank is within this fraction of its mean takes no more replicas.
_BALANCED = 0.02
# Least busiest-rank pair cut for a re-fit to move copies (16K-token chunk sim: 60% fewer moves, skew within 1%).
_KEEP_GAIN = 0.1
# Copies per NCCL P2P batch.
_MOVE_BATCH = 64

Items = List[Tuple[int, List[Tuple[int, int]]]]  # (expert, [(rank, slot)], home first)
# Decode-kernel cost of an active expert in pairs (H200: ~4.5 us vs ~0.18 us per pair); REF_PAIRS forward, SWAPS cap.
ACTIVE_PAIRS, REF_PAIRS, SWAPS = 25, 1024, 16
# A 28.3 MB pull: ~63 us of NVLink on the receiver, shared with the copy-engine gather (modelled, not measured).
PULL_COST, PULL_MARGIN, PULL_MIN_TOKENS = 512, 256, 8192
_TRIAL_TOKENS, _TRIAL_SIGMA = 16384, 1.25  # setup_pull: sim_stream's log-normal document popularity


def place_homes(counts: Sequence[int], vmap: Sequence[int], *, nhome: int, ref: int = REF_PAIRS,
                swaps: int = SWAPS) -> List[int]:
    """A layer's new ``vmap``: swaps that most lower the (max, sum of squares) integer rank cost; stayers keep slots."""
    total, nr = sum(counts), len(vmap) // nhome
    if not total:
        return list(vmap)
    mu = [ref * n / total for n in counts]
    cost = torch.tensor([round(1024 * (ACTIVE_PAIRS * -math.expm1(-m) + m)) for m in mu])
    rank = torch.tensor([v // nhome for v in vmap])
    for _ in range(swaps):
        load = torch.zeros(nr, dtype=torch.long).index_add_(0, rank, cost)
        top = int(load.argmax())
        if 100 * nr * load[top] <= 101 * load.sum():
            break
        a, b = (rank == top).nonzero()[:, 0], (rank != top).nonzero()[:, 0]
        q, d = rank[b], cost[a, None] - cost[None, b]
        hi, lo = load[top] - d, load[q] + d
        other = load.clone()
        other[top] = -1
        v2, i2 = other.topk(2)
        peak = torch.maximum(torch.maximum(hi, lo), torch.where(q == i2[0], v2[1], v2[0]))
        sq = hi * hi + lo * lo - load[top] ** 2 - load[q] ** 2
        best = peak.min()
        j = int(sq.masked_fill(peak != best, int(sq.max()) + 1).argmin())
        if best > load[top] or (best == load[top] and sq.view(-1)[j] >= 0):
            break
        ea, eb = int(a[j // len(b)]), int(b[j % len(b)])
        rank[ea], rank[eb] = int(rank[eb]), int(rank[ea])
    rank, new = rank.tolist(), list(vmap)
    for r in range(nr):
        freed = sorted(v for e, v in enumerate(vmap) if v // nhome == r != rank[e])
        for e, v in zip((e for e, v in enumerate(vmap) if rank[e] == r != v // nhome), freed):
            new[e] = v
    return new


def split_reference(counts: Sequence[int], items: Items, nhome: int, alpha: int):
    """Host copy of the kernel's split (``balance``): rank loads and each item's pairs per copy."""
    replicated = {e for e, _ in items}
    load = [0] * (len(counts) // nhome)
    for e, n in enumerate(counts):
        if n and e not in replicated:
            load[e // nhome] += n + alpha
    split: List[List[int]] = [[] for _ in items]
    for j in sorted(range(len(items)), key=lambda j: (-counts[items[j][0]], j)):
        n, ranks = counts[items[j][0]], [r for r, _ in items[j][1]]
        order = sorted(range(len(ranks)), key=lambda i: (load[ranks[i]], i))
        low = [load[ranks[i]] for i in order]
        m, total = 1, low[0]
        while n and m < len(ranks) and (total + low[m] + n + (m + 1) * alpha) // (m + 1) - alpha - low[m] >= 1:
            total, m = total + low[m], m + 1
        split[j] = [0] * len(ranks)
        if n:
            level, rem = divmod(total + n + m * alpha, m)
            for i in range(m):
                split[j][order[i]] = level - alpha - low[i] + (i < rem)
                load[ranks[order[i]]] = level + (i < rem)
    return load, split


def busiest_pairs(counts: Sequence[Sequence[int]], reps: List[Dict[int, List[int]]], nhome: int) -> int:
    """Busiest-rank pairs summed over layers when ``reps`` serve ``counts``."""
    return sum(max(split_reference(c, layer_items(r, nhome), nhome, 0)[0]) for c, r in zip(counts, reps))


def layer_items(reps: Dict[int, List[int]], nhome: int) -> Items:
    """Table items of ``{expert: [replica ranks]}``; slot NLOCAL + index on that rank."""
    on_rank: Dict[int, List[int]] = {}
    for e in sorted(reps):
        for r in reps[e]:
            on_rank.setdefault(r, []).append(e)
    return [(e, [(e // nhome, e % nhome)] + [(r, NLOCAL + on_rank[r].index(e)) for r in reps[e]]) for e in sorted(reps)]


def place_replicas(counts: Sequence[Sequence[int]], *, nhome: int, slots: int) -> List[Dict[int, List[int]]]:
    """Per layer ``{expert: [replica ranks]}`` for ``slots`` copies per rank, placed greedily."""
    nranks = len(counts[0]) // nhome
    reps: List[Dict[int, List[int]]] = [{} for _ in counts]
    free, used = [slots] * nranks, [[0] * nranks for _ in counts]

    def evaluate(l: int):
        load, split = split_reference(counts[l], layer_items(reps[l], nhome), nhome, 0)
        return load, split, (max(load), sum(x * x for x in load))

    state = [evaluate(l) for l in range(len(counts))]
    live = {l for l in range(len(counts)) if sum(state[l][0])}
    while live and any(free):
        l = max(live, key=lambda l: (max(state[l][0]) * nranks - sum(state[l][0]), -l))
        load, split, score = state[l]
        if max(load) * nranks <= (1 + _BALANCED) * sum(load):
            live.discard(l)
            continue
        busy = max(range(nranks), key=lambda r: (load[r], -r))
        share = {e: counts[l][e] for e in range(busy * nhome, (busy + 1) * nhome) if e not in reps[l]}
        for (e, copies), cut in zip(layer_items(reps[l], nhome), split):
            share.update({e: c for (r, _), c in zip(copies, cut) if r == busy})
        placed = False
        for e in sorted(share, key=lambda e: (-share[e], e))[:4]:
            have = [e // nhome] + reps[l].get(e, [])
            if not share[e] or len(have) >= CMAX or (e not in reps[l] and len(reps[l]) >= KMAX):
                continue
            targets = [r for r in sorted(range(nranks), key=lambda r: (load[r], r))
                       if r not in have and free[r] and used[l][r] < MAXS - NLOCAL]
            if not targets:
                continue
            reps[l].setdefault(e, []).append(targets[0])
            trial = evaluate(l)
            if trial[2] < score:
                state[l], placed = trial, True
                free[targets[0]] -= 1
                used[l][targets[0]] += 1
                break
            reps[l][e].pop()
            if not reps[l][e]:
                del reps[l][e]
        if not placed:
            live.discard(l)
    return reps


def _matrices(layer) -> tuple:
    return (layer.w13_native, layer.w13_native_global_scale), (layer.w2_native, layer.w2_native_global_scale)


def assign_pool(reps: List[Dict[int, List[int]]], held: Optional[List[list]], nranks: int, slots: int) -> List[list]:
    """Per rank, the (layer, expert) of each pool index; staying copies keep theirs (no bytes move)."""
    out = []
    for r in range(nranks):
        want = sorted((l, e) for l, layer in enumerate(reps) for e, ranks in layer.items() if r in ranks)
        old = held[r] if held else [None] * slots
        keep = [x if x in want else None for x in old]
        new = iter(x for x in want if x not in old)
        out.append([x if x is not None else next(new, None) for x in keep])
    return out


def build_table(items: Items, pool: Dict[int, int], *, nhome: int, me: int, nranks: int, nglobal: int,
                alpha: int) -> List[int]:
    """One layer's int32 kernel table on rank ``me``; ``pool``: replica slot -> pool index."""
    rt = [0] * RT_INTS
    rt[:6] = [len(items), nhome, me, nranks, alpha, nglobal]
    rt[RT_ITEM:RT_EXP] = [-1] * NBIN
    for j, (e, copies) in enumerate(items):
        rt[RT_ITEM + e], rt[RT_EXP + j], rt[RT_NC + j] = j, e, len(copies)
        for i, (r, s) in enumerate(copies):
            rt[RT_RANK + j * CMAX + i], rt[RT_SLOT + j * CMAX + i] = r, s
    for s, p in pool.items():
        rt[RT_POOL + s - NLOCAL] = p
    return rt


def _wc_bytes(layer, *, gated: bool) -> int:
    """muse_spark_moe_native.expert_bytes of one expert matrix with 8-bit scales."""
    rows = 2 * layer.intermediate_size_per_partition if gated else layer.hidden_size
    return 16 * (rows // 256) * (32768 + 4096)


class ExpertReplicas:
    """Ranks call ``on_forward_pass_end`` after the same forwards: it runs collectives."""

    def __init__(self, layers: list, *, slots: int, warmup: int, group, replace: bool = False, adapt_tokens: int = 0,
                 pull: int = 0, device: Optional[torch.device] = None) -> None:
        first = layers[0]
        self.layers, self.slots, self.warmup, self.group = layers, slots, warmup, group
        self.replace, self.adapt_tokens, self.pull, self.pulling = replace, adapt_tokens, pull, False
        self.ipc = self.pull_state = self.pull_configs = None
        self.notes: List[str] = []  # boot self-test lines, logged at the first placement (kept startup-log tail)
        self.tokens = 0  # of the forward in flight; the model sets it before every forward
        self.nhome, self.nglobal = first.num_local_experts, first.global_num_experts
        self.nranks, self.me = self.nglobal // self.nhome, first.local_expert_offset // self.nhome
        if self.nhome != NLOCAL or self.nglobal > NBIN or self.nranks > 32 or len(group.ranks) != self.nranks:
            raise ValueError("expert replicas need 32 local experts per EP rank, <= 256 experts and EP == the group")
        if not 0 <= pull <= 4 or (pull and self.nranks > 8):
            raise ValueError("--moe-expert-replica-pull needs <= 4 slots and <= 8 EP ranks")
        dev = device or torch.device("cuda", torch.cuda.current_device())
        # Built before the repack, so sized for 8-bit scales (the larger); rows [slots, slots + pull) take the pulls.
        self.pool13 = torch.empty((slots + pull, _wc_bytes(first, gated=True)), dtype=torch.uint8, device=dev)
        self.pool2 = torch.empty((slots + pull, _wc_bytes(first, gated=False)), dtype=torch.uint8, device=dev)
        self.stats = torch.zeros((len(layers), self.nglobal), dtype=torch.int64, device=dev)
        self.reps: List[Dict[int, List[int]]] = [{} for _ in layers]
        self.held: Optional[List[list]] = None
        self.scales: Optional[torch.Tensor] = None
        self.forwards = 0
        # The last big forward's counts, read one big forward later (the host never waits on the GPU).
        self.snap = (torch.empty(self.stats.shape, dtype=torch.int64, device="cpu", pin_memory=dev.type == "cuda") if adapt_tokens
                     else None)
        self.snap_ready: Optional[torch.cuda.Event] = None
        self.snap_pending = False
        # Every layer's kernel table in one tensor: a placement lands with one stream-ordered copy, no host sync.
        self.tables = torch.tensor([self._table([], {})] * len(layers), dtype=torch.int32, device=dev)
        for i, layer in enumerate(layers):
            layer.replicas = (self.tables[i], self.stats[i], self.pool13, self.pool2)
            if replace:  # fixed address: graphs replay it
                layer.vmap = torch.arange(self.nglobal, dtype=torch.int32, device=dev)
        logger.info("Expert replicas: %d slots per GPU (%.2f GB), placed after %d forwards.", slots,
                    (self.pool13.numel() + self.pool2.numel()) / 2**30, warmup)

    def _table(self, items: Items, pool: Dict[int, int]) -> List[int]:
        return build_table(items, pool, nhome=self.nhome, me=self.me, nranks=self.nranks, nglobal=self.nglobal,
                           alpha=SLOT_COST_PAIRS)

    def on_forward_pass_end(self) -> None:
        self.forwards += 1
        if self.forwards == 1:  # counts from here on: drop the warm-up and graph-capture forwards
            self.stats.zero_()
        done = self.forwards - 1 - self.warmup
        if done == 0:
            self.rebalance()
        elif done > 0 and self.adapt_tokens and self.tokens >= self.adapt_tokens:
            self._adapt()

    @torch.no_grad()
    def _adapt(self) -> None:
        """Re-place from the previous big forward's counts: big forward k + 1 runs on k - 1's placement."""
        if self.snap_pending:
            if self.snap_ready is not None:
                self.snap_ready.synchronize()
            counts = self.snap.tolist()
            reps = place_replicas(counts, nhome=self.nhome, slots=self.slots)
            gain = 1 - busiest_pairs(counts, reps, self.nhome) / max(busiest_pairs(counts, self.reps, self.nhome), 1)
            if gain >= _KEEP_GAIN:
                self._place(counts, reps, log=False)
        counts = self.stats.clone()
        self.stats.zero_()
        torch.distributed.all_reduce(counts, group=self.group.device_group)
        self.snap.copy_(counts, non_blocking=self.snap.is_pinned())
        self.snap_ready = torch.cuda.Event() if counts.is_cuda else None
        if self.snap_ready is not None:
            self.snap_ready.record()
        self.snap_pending = True

    def _replace(self, counts: List[List[int]]) -> List[List[int]]:
        """Re-place and move home experts; returns counts by the new ids (held copies re-keyed)."""
        out, remap, moved = [], [], 0
        for l, layer in enumerate(self.layers):
            old = layer.vmap.tolist()
            by_expert = [counts[l][v] for v in old]
            new = place_homes(by_expert, old, nhome=self.nhome)
            if new != old:
                moved += self._move_homes(layer, old, new)
                layer.vmap.copy_(torch.tensor(new, dtype=torch.int32))
            row = [0] * len(new)
            for e, v in enumerate(new):
                row[v] = by_expert[e]
            out.append(row)
            remap.append(dict(zip(old, new)))
        if self.held is not None:
            self.held = [[x and (x[0], remap[x[0]][x[1]]) for x in h] for h in self.held]
        self.scales = None
        logger.info("Expert re-placement at forward %d: %d home experts moved.", self.forwards, moved)
        return out

    def _move_homes(self, layer, old: List[int], new: List[int]) -> int:
        """Move the experts whose rank changes, then set every slot's scales."""
        nh, me, ranks, grp = self.nhome, self.me, self.group.ranks, self.group.device_group
        ops, stage = [], []
        moves = [e for e in range(len(new)) if new[e] // nh != old[e] // nh]
        for e in moves:
            src, dst = old[e] // nh, new[e] // nh
            for w in (layer.w13_native, layer.w2_native):
                if src == me:
                    ops.append(torch.distributed.P2POp(torch.distributed.isend, w[old[e] % nh], ranks[dst], grp))
                if dst == me:
                    stage.append((w, new[e] % nh, torch.empty_like(w[0])))
                    ops.append(torch.distributed.P2POp(torch.distributed.irecv, stage[-1][2], ranks[src], grp))
        for req in torch.distributed.batch_isend_irecv(ops) if ops else ():
            req.wait()
        for w, s, t in stage:
            w[s].copy_(t)
        scales = (layer.w13_native_global_scale, layer.w2_native_global_scale, layer.w13_native_decode_scale,
                  layer.w2_native_decode_scale)
        mine = torch.stack([t[:nh].float() for t in scales])
        every = mine.new_empty((self.nranks * len(scales), nh))
        torch.distributed.all_gather_into_tensor(every, mine, group=grp)
        inv = {v: e for e, v in enumerate(new)}
        src = torch.tensor([old[inv[me * nh + s]] for s in range(nh)], device=every.device)
        got = every.view(self.nranks, len(scales), nh)[src // nh, :, src % nh]
        for k, t in enumerate(scales):
            t[:nh].copy_(got[:, k])
        return len(moves)

    @torch.no_grad()
    def rebalance(self) -> None:
        counts = self.stats.clone()
        torch.distributed.all_reduce(counts, group=self.group.device_group)
        counts = counts.tolist()
        if self.adapt_tokens:
            self.stats.zero_()
        if self.replace:
            counts = self._replace(counts)
        self._place(counts, place_replicas(counts, nhome=self.nhome, slots=self.slots), log=True)
        for note in self.notes:
            logger.info(note)
        self.notes = []

    def _place(self, counts: List[List[int]], reps: List[Dict[int, List[int]]], *, log: bool) -> None:
        held = assign_pool(reps, self.held, self.nranks, self.slots)
        moves = sorted((x[0], x[1], r, p) for r in range(self.nranks) for p, x in enumerate(held[r])
                       if x is not None and (self.held is None or self.held[r][p] != x))
        for i in range(0, len(moves), _MOVE_BATCH):  # NCCL batches in the same order on every rank
            ops = []
            for l, e, r, p in moves[i:i + _MOVE_BATCH]:
                home, layer = e // self.nhome, self.layers[l]
                if home == self.me:
                    for src in (layer.w13_native[e % self.nhome], layer.w2_native[e % self.nhome]):
                        ops.append(torch.distributed.P2POp(torch.distributed.isend, src, self.group.ranks[r],
                                                           self.group.device_group))
                if r == self.me:  # the layer's format: a prefix of the slot
                    n13, n2 = layer.w13_native[0].numel(), layer.w2_native[0].numel()
                    for dst in (self.pool13[p, :n13], self.pool2[p, :n2]):
                        ops.append(torch.distributed.P2POp(torch.distributed.irecv, dst, self.group.ranks[home],
                                                           self.group.device_group))
            for req in torch.distributed.batch_isend_irecv(ops) if ops else ():
                req.wait()
        if self.scales is None:  # [rank, layer, w13 | w2, home slot] on the host
            mine = torch.stack([torch.stack((x.w13_native_global_scale[: self.nhome],
                                             x.w2_native_global_scale[: self.nhome])) for x in self.layers])
            gathered = mine.new_empty((self.nranks * mine.shape[0],) + mine.shape[1:])
            torch.distributed.all_gather_into_tensor(gathered, mine, group=self.group.device_group)
            self.scales = gathered.view((self.nranks,) + mine.shape).cpu()
        pool_index = {x: p for p, x in enumerate(held[self.me]) if x is not None}
        tables, scales = [], self.scales.new_zeros((len(self.layers), 2, MAXS - NLOCAL))
        for l in range(len(self.layers)):
            items = layer_items(reps[l], self.nhome)
            pool = {s: pool_index[(l, e)] for e, copies in items for r, s in copies[1:] if r == self.me}
            for e, copies in items:
                for r, s in copies[1:]:
                    if r == self.me:
                        scales[l, :, s - NLOCAL] = self.scales[e // self.nhome, l, :, e % self.nhome]
            tables.append(self._table(items, pool))
        staged = [torch.tensor(tables, dtype=torch.int32, device="cpu"), scales]
        if self.tables.is_cuda:  # pinned sources: the copies stay stream-ordered and the host does not wait
            staged = [t.pin_memory() for t in staged]
        self.tables.copy_(staged[0], non_blocking=True)
        for layer, (s13, s2) in zip(self.layers, staged[1]):
            layer.w13_native_global_scale[NLOCAL:MAXS].copy_(s13, non_blocking=True)
            layer.w2_native_global_scale[NLOCAL:MAXS].copy_(s2, non_blocking=True)
        self.reps, self.held = reps, held
        if log:
            logger.info("Expert replicas placed at forward %d: %d copies (%d moved).", self.forwards,
                        sum(len(r) for layer in reps for r in layer.values()), len(moves))

    @torch.no_grad()
    def setup_pull(self) -> None:
        """Peer-map the experts and time the pull; on if it pays and every rank's checks pass (same collectives)."""
        layer, mine, trial, err, cpu = self.layers[len(self.layers) // 2], None, None, None, self.group.cpu_group
        ptrs = [t.data_ptr() for x in self.layers for m in _matrices(x) for t in m]
        try:
            from sglang.kernels.ops.communication.all_reduce import IPCManager
            from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer

            if any(map(is_vmm_pointer, ptrs)):  # cudaIpc maps cudaMalloc memory only
                raise ValueError("VMM-backed experts")
            self.ipc = IPCManager()
            mine = ([(list(h), int(o)) for h, o in self.ipc.batch_get_handles(ptrs)],  # and per matrix: sums, scales
                    [w.view(torch.int32).flatten(1).sum(1).tolist() + g[:NLOCAL].tolist() for w, g in _matrices(layer)])
        except Exception as exc:
            err = self._caught(exc)
        every = [None] * self.nranks
        torch.distributed.all_gather_object(every, mine, group=cpu)
        try:
            trial = self._pull_trial(layer, ptrs=ptrs, every=every) if None not in every else None
        except Exception as exc:
            err = self._caught(exc)
        proj = trial[0] if trial else torch.zeros((8 * _TRIAL_TOKENS, 6))
        torch.distributed.all_reduce(proj, group=cpu)
        got = [None] * self.nranks  # per rank: error, ms (off, on) over (no copies, fitted), pulls
        torch.distributed.all_gather_object(got, (err, *(trial[1:] if trial else ([0.0] * 4, 0))), group=cpu)
        fails, ms = [g[0] for g in got if g[0]], [max(g[1][a] for g in got) for a in range(4)]
        # Each pair once both ways with its expert's weights: only FP32 summation orders (tile shapes) differ, flipping
        # a few BF16 roundings; a wrong table, split or pair is off by O(1) (weights and scales are checked exactly).
        cover = bool((proj[:, 2] == 1).all() and (proj[:, 5] == 1).all())
        dev = float((proj[:, 3:5] - proj[:, :2]).abs().max() / proj[:, :2].square().mean().sqrt())
        self.pulling = not fails and cover and dev <= 2**-5 and ms[1] <= 0.95 * ms[0] and ms[3] <= 1.03 * ms[2]
        for i, x in enumerate(self.layers):
            x.replica_pull = (PULL_MIN_TOKENS, self.pull_state + (self.pull_configs[i],)) if self.pulling else None
        self.notes.append("[mko] expert pull %s: %d rank(s) failed %s, cover %s, err %.1e; busiest rank's MoE ms %.3f, "
                          "%.3f pulling; over fitted copies %.3f, %.3f pulling; %d pulls" % (
                              "ON" if self.pulling else "off", len(fails), fails[:1], cover, dev, *ms,
                              sum(g[2] for g in got)))

    def _caught(self, exc: Exception) -> str:
        with contextlib.suppress(Exception):  # a failed cudaIpc call leaves the last CUDA error; a launch clears it
            torch.ones(1, device=self.tables.device)
        return repr(exc)[:200]

    def _pull_trial(self, layer, *, ptrs: List[int], every: list) -> tuple:
        """Synthetic routing: output projections, coverage and ms without / with the pull, this rank's pulls."""
        dev, mid, rows = self.tables.device, len(self.layers) // 2, self.slots
        peer = [ptrs if r == self.me else list(self.ipc.batch_open_handles(every[r][0])) for r in range(self.nranks)]
        self.pull_configs = [[self.me, self.nranks, self.pull, PULL_COST, PULL_MARGIN, rows, x.w13_native[0].numel(),
                              x.w2_native[0].numel()] + [peer[r][4 * i + k] if r < self.nranks else 0 for k in range(4)
                                                         for r in range(8)] for i, x in enumerate(self.layers)]
        self.pull_state = (torch.zeros(RT_INTS, dtype=torch.int32, device=dev),
                           torch.zeros((2, MAXS), dtype=torch.bfloat16, device=dev))
        g = torch.Generator().manual_seed(0)  # routing and inputs alike on every rank
        popularity = torch.empty(self.nglobal).log_normal_(0, _TRIAL_SIGMA, generator=g)
        ids = torch.multinomial(popularity.repeat(_TRIAL_TOKENS, 1), 8, generator=g)
        counts = torch.bincount(ids.flatten(), minlength=self.nglobal).tolist()
        x, w = torch.randn((_TRIAL_TOKENS + 2, layer.hidden_size), generator=g).to(dev).split(_TRIAL_TOKENS)
        ids, x, w = ids.to(dev, torch.int32), x.bfloat16(), w.T.contiguous()
        fit = layer_items(place_replicas([counts] * len(self.layers), nhome=self.nhome, slots=rows)[mid], self.nhome)
        fitted = self._table(fit, {s: s - NLOCAL for _, copies in fit for r, s in copies[1:] if r == self.me})
        on, saved = (PULL_MIN_TOKENS, self.pull_state + (self.pull_configs[mid],)), layer.replicas
        modes = [(b, m) for b in (saved[0], torch.tensor(fitted, dtype=torch.int32, device=dev)) for m in (None, on)]
        proj, times, pulls = [], [[] for _ in modes], 0
        for pool in (self.pool13, self.pool2):  # the fitted copies' rows: timing only
            pool.zero_()

        def run(base, pull):
            layer.replicas, layer.replica_pull = (base,) + saved[1:], pull
            return layer._native_expert_outputs(x, ids)

        try:
            for a, mode in enumerate(modes):
                out, local_ids = run(*mode)
                if a < 2:
                    keep = local_ids.view(-1, 1) >= 0
                    rows_out = torch.cat([c.float() @ w for c in out.view(-1, w.shape[0]).split(8192)])
                    proj += [torch.where(keep, rows_out, 0), keep]
                if mode[1]:
                    pulls += self._pull_check(layer, every) * (a == 1)
            for _ in range(5):
                for a, mode in enumerate(modes):
                    times[a].append([torch.cuda.Event(enable_timing=True) for _ in range(2)])
                    times[a][-1][0].record()
                    run(*mode)
                    times[a][-1][1].record()
            torch.cuda.synchronize()
        finally:
            layer.replicas, layer.replica_pull = saved, None
        return torch.cat(proj, 1).float().cpu(), [sorted(a.elapsed_time(b) for a, b in t)[2] for t in times], pulls

    def _pull_check(self, layer, every: list) -> int:
        """This rank's pull count; raises unless its pulled rows (int32 sums) and every slot scale match the sources."""
        rt, scales = (t.tolist() for t in self.pull_state)
        want, n = [gs[:MAXS].tolist() for _, gs in _matrices(layer)], 0
        for j in range(rt[0]):
            h, l = divmod(rt[RT_EXP + j], NLOCAL)
            for i in range(1, rt[RT_NC + j]):
                s = rt[RT_SLOT + j * CMAX + i]
                row = rt[RT_POOL + s - NLOCAL]
                if rt[RT_RANK + j * CMAX + i] != self.me or row < self.slots:
                    continue
                n += 1
                for v, (pool, (home, _)) in enumerate(zip((self.pool13, self.pool2), _matrices(layer))):
                    want[v][s] = every[h][1][v][NLOCAL + l]
                    if int(pool[row, : home[0].numel()].view(torch.int32).sum()) != every[h][1][v][l]:
                        raise ValueError(f"pulled expert {h * NLOCAL + l} differs")
        if scales != want:
            raise ValueError("pulled slot scales differ")
        return n
