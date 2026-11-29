"""Online expert relocation: swap routed experts between EP ranks while serving
so the busiest rank carries less.

Each supporting MoE layer holds an ``ExpertPlacement``: a logical-to-physical
table its router applies to the top-k ids (kernels then see physical slots, laid
out as before: slot ``s`` lives on rank ``s // experts_per_rank``) and per-slot
route counts of prefill-sized batches. Every ``--expert-relocation-interval``
such batches, TP rank 0 plans pairwise swaps from the counts and broadcasts them,
and the experts' tensors are exchanged before the next forward pass. Tokens visit
the same experts with the same weights; the computing rank changes, and with it
which routes a rank sums in FP32 before rounding its partial to BF16 and the
order of the cross-rank sum. Tables are updated in place (CUDA graphs follow);
scratch is one expert per rank. No redundant experts.
"""

import logging
import time
from typing import List, Optional

import torch
from torch.distributed import ReduceOp

logger = logging.getLogger(__name__)

# Routing calls and forward batches of at least this many tokens are counted.
MIN_TOKENS = 1024
# A layer is rebalanced once its busiest rank carries more than UNBALANCED x the
# mean load, by swaps until it is within BALANCED (on the recorded routes).
UNBALANCED = 1.10
BALANCED = 1.05
MAX_SWAPS_PER_LAYER = 32
# Swaps per rebalance (about 0.85 ms each on H200 NVLink, so a pass stalls the
# forward stream for ~150 ms); the most unbalanced layers go first and the rest
# follow at the next counted batch.
MAX_SWAPS_PER_REBALANCE = 160
MIN_ROUTES_PER_EXPERT = 256
# Weight of the older routes at each rebalance.
DECAY = 0.5
# When the last moves lowered the busiest rank / mean of the routes counted since
# by less than this (averaged over layers), the next ones wait twice as long, up
# to MAX_BACKOFF x the interval: routing that does not persist is not chased.
MIN_GAIN = 0.03
MAX_BACKOFF = 8


class ExpertPlacement:
    """Placement table and route counts of one MoE layer."""

    def __init__(self, num_experts: int, device: torch.device):
        # Logical expert -> physical slot, read by the router's kernel.
        self.slots = torch.arange(num_experts, dtype=torch.int32, device=device)
        self.counts = torch.zeros(num_experts, dtype=torch.int32, device=device)
        self._one = torch.ones((), dtype=torch.int32, device=device)

    def record(self, topk_ids: torch.Tensor) -> None:
        """Count the routes of a batch: one kernel, safe under CUDA-graph capture.
        (The prefill MoE kernel instead adds the routes of each rank's slots.)"""
        ids = topk_ids.reshape(-1)
        self.counts.index_add_(0, ids, self._one.expand(ids.numel()))


def plan_swaps(load, phy2log, num_ranks: int, movable, limit: int):
    """Pairwise swaps that level each layer's busiest rank, as (layer, slot, slot).
    """
    swaps = []
    num_layers, num_experts = phy2log.shape
    per_rank = num_experts // num_ranks
    total = load.gather(1, phy2log).view(num_layers, num_ranks, per_rank).sum(-1)
    order = (total.max(1).values / total.mean(1).clamp(min=1e-9)).argsort(descending=True)
    for layer in order.tolist():
        if not movable[layer] or load[layer].sum() < MIN_ROUTES_PER_EXPERT * num_experts:
            continue
        w = load[layer][phy2log[layer]].view(num_ranks, per_rank)
        total = w.sum(1)
        if total.max() <= UNBALANCED * total.mean():
            continue
        for _ in range(MAX_SWAPS_PER_LAYER):
            busiest = int(total.argmax())
            if total[busiest] <= BALANCED * total.mean() or len(swaps) == limit:
                break
            for other in total.argsort().tolist():
                # Swapping (a, b) moves w[busiest, a] - w[other, b] of load to
                # the lighter rank; half their gap levels the two.
                gap = total[busiest] - total[other]
                moved = w[busiest][:, None] - w[other][None, :]
                moved[(moved <= 0) | (moved >= gap)] = float("inf")
                a, b = divmod(int((moved - gap / 2).abs().argmin()), per_rank)
                if moved[a, b] != float("inf"):
                    break
            else:
                break
            w[busiest, a], w[other, b] = w[other, b].clone(), w[busiest, a].clone()
            total[busiest] -= moved[a, b]
            total[other] += moved[a, b]
            swaps.append((layer, busiest * per_rank + a, other * per_rank + b))
    return swaps


def busiest_over_mean(load: torch.Tensor, phy2log: torch.Tensor, num_ranks: int):
    """Busiest rank's load over the mean, averaged over layers."""
    total = load.gather(1, phy2log).view(load.shape[0], num_ranks, -1).sum(-1)
    return float((total.max(1).values / total.mean(1).clamp(min=1e-9)).mean())


class ExpertRelocator:
    """``layers``: modules with an ``expert_placement`` and
    ``relocatable_expert_tensors()``, every tensor indexed by local expert first."""

    def __init__(self, layers, interval: int, group):
        self.layers = layers
        self.interval = interval
        self.comm = group.pynccl_comm
        self.num_ranks = group.world_size
        self.rank = group.rank_in_group
        self.device = layers[0].expert_placement.slots.device
        num_experts = layers[0].expert_placement.slots.numel()
        self.tensors = [layer.relocatable_expert_tensors() for layer in layers]
        self.phy2log = torch.arange(num_experts).repeat(len(layers), 1)
        self.history = torch.zeros(len(layers), num_experts, dtype=torch.float64)
        self.batches = 0
        self.next_batch = interval
        self.backoff = 1
        self.before_moves = None
        expert_bytes = [
            sum(t[0].numel() * t.element_size() for t in ts)
            if all(t.is_contiguous() for t in ts)
            else -1
            for ts in self.tensors
        ]
        self.movable = self._same_on_every_rank(expert_bytes)
        self.buffer_bytes = max(expert_bytes)
        for layer in layers:
            # Forget what CUDA-graph capture and warmup routed.
            layer.expert_placement.counts.zero_()

    @classmethod
    def create(cls, model, interval: int, group) -> Optional["ExpertRelocator"]:
        get_layers = getattr(model, "get_expert_relocation_layers", None)
        layers = get_layers() if get_layers is not None else []
        if not layers or group.world_size == 1 or group.pynccl_comm is None:
            logger.warning(
                "--expert-relocation-interval is ignored: no MoE layer of this "
                "model and parallel setup supports expert relocation"
            )
            return None
        return cls(layers, interval, group)

    def _same_on_every_rank(self, expert_bytes: List[int]) -> List[bool]:
        """A layer moves only if every rank holds its experts in the same layout."""
        low = torch.tensor(
            [[len(ts), n] for ts, n in zip(self.tensors, expert_bytes)],
            dtype=torch.int64,
            device=self.device,
        )
        high = low.clone()
        with self.comm.change_state(enable=True):
            self.comm.all_reduce(low, op=ReduceOp.MIN)
            self.comm.all_reduce(high, op=ReduceOp.MAX)
        same = ((low == high).all(1) & (low[:, 1] > 0)).tolist()
        if not all(same):
            logger.warning(
                "Expert relocation leaves %d MoE layers in place: their expert "
                "tensors differ between ranks",
                len(same) - sum(same),
            )
        return same

    def on_forward(self, forward_batch) -> None:
        """Called before every forward pass of the model, on every rank alike."""
        if (
            forward_batch.forward_mode.is_extend_without_speculative()
            and forward_batch.input_ids is not None
            and forward_batch.input_ids.shape[0] >= MIN_TOKENS
        ):
            self.batches += 1
            if self.batches >= self.next_batch:
                self.rebalance()

    @torch.no_grad()
    def rebalance(self) -> int:
        """Every rank calls this between the same two forward passes. Returns the
        number of swaps."""
        start = time.perf_counter()
        plan = torch.zeros(
            2 + 3 * MAX_SWAPS_PER_LAYER * len(self.layers),
            dtype=torch.int32,
            device=self.device,
        )
        # Every slot's count from the rank holding it (some kernels count only their own slots).
        own = torch.stack([l.expert_placement.counts for l in self.layers]).view(len(self.layers), self.num_ranks, -1)
        every = own.new_empty((self.num_ranks, own.shape[0], own.shape[2]))
        with self.comm.change_state(enable=True):
            self.comm.all_gather(every, own[:, self.rank].contiguous())
        if self.rank == 0:
            counts = every.transpose(0, 1).reshape(len(self.layers), -1)
            # Slot counts -> logical experts, under the placement they were made in.
            window = torch.zeros_like(self.history)
            window.scatter_add_(1, self.phy2log, counts.cpu().double())
            self.history = self.history * DECAY + window
            gain = 1.0
            if self.before_moves is not None:
                gain = busiest_over_mean(window, self.before_moves, self.num_ranks)
                gain -= busiest_over_mean(window, self.phy2log, self.num_ranks)
            swaps = []
            if gain >= MIN_GAIN:
                swaps = plan_swaps(
                    self.history,
                    self.phy2log,
                    self.num_ranks,
                    self.movable,
                    MAX_SWAPS_PER_REBALANCE,
                )
            plan[0] = len(swaps)
            # 0: capped, go on at the next counted batch.
            plan[1] = 1 if gain >= MIN_GAIN else min(2 * self.backoff, MAX_BACKOFF)
            if len(swaps) == MAX_SWAPS_PER_REBALANCE:
                plan[1] = 0
            if swaps:
                plan[2 : 2 + 3 * len(swaps)] = torch.tensor(swaps).view(-1)
                self.before_moves = self.phy2log.clone()
            before = busiest_over_mean(self.history, self.phy2log, self.num_ranks)
        with self.comm.change_state(enable=True):
            self.comm.broadcast(plan, src=0)
        for layer in self.layers:
            layer.expert_placement.counts.zero_()
        plan = plan.cpu()
        self.backoff = max(int(plan[1]), 1)
        self.next_batch = self.batches + (self.interval * int(plan[1]) or 1)
        swaps = plan[2 : 2 + 3 * int(plan[0])].view(-1, 3).tolist()
        if swaps:
            self._apply(swaps)
        if self.rank == 0:
            logger.info(
                "Expert relocation: %d swaps in %d layers; busiest rank / mean on "
                "the recorded routes %.3f -> %.3f; last moves' gain %.3f; "
                "interval x%d; %.1f ms",
                len(swaps),
                len({s[0] for s in swaps}),
                before,
                busiest_over_mean(self.history, self.phy2log, self.num_ranks),
                gain,
                self.backoff,
                (time.perf_counter() - start) * 1e3,
            )
        return len(swaps)

    def _apply(self, swaps) -> None:
        """Exchange the experts of each swap between its two ranks.
        """
        per_rank = self.phy2log.shape[1] // self.num_ranks
        buffer = torch.empty(self.buffer_bytes, dtype=torch.uint8, device=self.device)
        with self.comm.change_state(enable=True):
            for layer, a, b in swaps:
                self.phy2log[layer, [a, b]] = self.phy2log[layer, [b, a]]
                ra, rb = a // per_rank, b // per_rank
                views = {
                    s: [t[s % per_rank].view(-1).view(torch.uint8) for t in self.tensors[layer]]
                    for s in (a, b)
                    if self.rank == s // per_rank
                }
                parts, offset = [], 0
                for t in self.tensors[layer]:
                    n = t[0].numel() * t.element_size()
                    parts.append(buffer[offset : offset + n])
                    offset += n
                if ra == rb:  # both slots on one rank
                    if self.rank == ra:
                        for va, vb, part in zip(views[a], views[b], parts):
                            part.copy_(va)
                            va.copy_(vb)
                            vb.copy_(part)
                    continue
                for src, slot in ((ra, a), (rb, b)):
                    self.comm.group_start()
                    for i, part in enumerate(parts):
                        self.comm.broadcast(views[slot][i] if self.rank == src else part, src)
                    self.comm.group_end()
                if self.rank in (ra, rb):
                    for view, part in zip(views[a if self.rank == ra else b], parts):
                        view.copy_(part)
        slots = torch.arange(self.phy2log.shape[1], dtype=torch.int32)
        for layer in sorted({s[0] for s in swaps}):
            table = torch.empty_like(slots)
            table[self.phy2log[layer]] = slots
            self.layers[layer].expert_placement.slots.copy_(table)
