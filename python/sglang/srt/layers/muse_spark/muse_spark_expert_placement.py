"""Adaptive expert placement for Muse Spark's Marlin experts under expert parallelism.

Without an all-to-all every EP rank runs the MoE over the same tokens for its own experts
and the ranks' partial outputs are summed, so each layer waits for its busiest rank. Expert
load is skewed and, for a given kind of traffic, stable: a few exchanges of one busy expert
for one quiet expert between the most and least loaded ranks remove most of the wait.

Prefill-sized expert calls add their routes into a persistent per-layer counter (a fixed-shape
``scatter_add_``, captured in prefill graphs). Between forwards, every so many counted tokens,
``ExpertPlacement.before_forward`` reads the counters once, chooses up to a few exchanges per
layer with an integer rule, checks that every EP rank chose the same, and swaps the experts'
weights in place (captured graphs keep reading the same memory) and rewrites each rank's
expert map. Routing is identical on every rank, so the counters and the choices are too.
Each route is still computed by the same kernel with the same weights; which rank adds it
to the all-reduce changes.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Optional, Sequence

import torch

from sglang.srt.distributed.parallel_state import GroupCoordinator, get_moe_ep_group
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_flags, get_parallel

logger = logging.getLogger(__name__)

# Calls of at least this many tokens are counted: prefill chunks, not decode or verify.
MIN_COUNTED_TOKENS = 1024
# Counted prefill tokens before the first rebalance, and between later ones.
FIRST_REBALANCE_TOKENS = 16384
REBALANCE_INTERVAL_TOKENS = 65536
# Exchanges per layer per rebalance; a layer is left alone once its counted
# busiest rank is within this many percent of the mean.
MAX_EXCHANGES = 2
BALANCED_PCT = 110
# An exchange must lower the pair's larger load by at least this many percent of
# the mean load, so a settled placement stops moving.
MIN_GAIN_PCT = 4

# Every per-expert tensor the Marlin path keeps (the input scales are unused by
# Marlin but move too, so the layer's state stays consistent). Ordered by element
# size so each one starts aligned inside the packed byte row.
_PER_EXPERT = (
    "w13_weight",
    "w2_weight",
    "gate_up_proj_input_scale",
    "down_proj_input_scale",
    "w13_weight_scale_2",
    "w2_weight_scale_2",
    "w13_weight_scale",
    "w2_weight_scale",
)


def count_routes(
    counts: torch.Tensor, counted_rows: torch.Tensor, topk_ids: torch.Tensor
) -> None:
    """Add the first ``counted_rows`` tokens' routes to ``counts`` (fixed shape).

    ``counts`` is int64 [num_experts + 1], the last bin a sink for dropped (-1) routes.
    """
    ids = topk_ids.long()
    ids = torch.where(ids >= 0, ids, counts.numel() - 1)
    live = torch.arange(ids.shape[0], device=ids.device) < counted_rows
    counts.scatter_add_(0, ids.view(-1), live[:, None].expand_as(ids).reshape(-1).long())


def plan_layer_exchanges(
    counts: torch.Tensor,
    placement: torch.Tensor,
    max_exchanges: int = MAX_EXCHANGES,
    balanced_pct: int = BALANCED_PCT,
    min_gain_pct: int = MIN_GAIN_PCT,
) -> list[tuple[int, int, int, int]]:
    """Exchanges ``(rank_a, slot_a, rank_b, slot_b)`` for one layer; updates ``placement``.

    ``counts`` is int64 [num_experts] on CPU, ``placement`` int64 [world, local]
    (global expert per slot). Integers only; ties go to the lowest rank and slot.
    Each step pairs the most and least loaded ranks and picks the expert pair whose
    count difference d is closest to half their gap, among pairs that lower the
    pair's larger load by min(d, gap - d) >= min_gain_pct of the mean load.
    """
    world = placement.shape[0]
    loads = counts[placement].sum(dim=1)
    exchanges = []
    for _ in range(max_exchanges):
        hi, lo = int(loads.argmax()), int(loads.argmin())
        if world * int(loads[hi]) * 100 <= balanced_pct * int(loads.sum()):
            break
        gap = int(loads[hi] - loads[lo])
        diff = counts[placement[hi]][:, None] - counts[placement[lo]][None, :]
        gain = torch.minimum(diff, gap - diff)
        useful = gain * world * 100 >= min_gain_pct * int(loads.sum())
        score = torch.where((gain > 0) & useful, (2 * diff - gap).abs(), 2 * gap + 1)
        best = int(score.argmin())
        if int(score.view(-1)[best]) > 2 * gap:
            break
        a, b = divmod(best, placement.shape[1])
        moved = int(diff[a, b])
        placement[hi, a], placement[lo, b] = placement[lo, b].clone(), placement[hi, a].clone()
        loads[hi] -= moved
        loads[lo] += moved
        exchanges.append((hi, a, lo, b))
    return exchanges


class ExpertPlacement:
    """Model-scoped state: route counters, the global placement and the exchanges."""

    def __init__(self, moe_layers: Sequence[torch.nn.Module], group: GroupCoordinator):
        experts = [moe.experts for moe in moe_layers]
        first = experts[0]
        self.experts = experts
        self.group = group
        self.num_experts = first.global_num_experts
        self.num_local = first.num_local_experts
        device = first.w13_weight.device
        # Last column is a sink for dropped (-1) routes.
        self.counts = torch.zeros(
            len(experts), self.num_experts + 1, dtype=torch.long, device=device
        )
        # Leading rows of the next call to count: the real tokens of a counted
        # prefill batch, 0 otherwise (decode, graph capture, padding rows).
        self.counted_rows = torch.zeros((), dtype=torch.long, device=device)
        self._counted_rows_host = 0
        self.placement = [
            torch.arange(self.num_experts).view(group.world_size, self.num_local)
            for _ in experts
        ]
        self.counted_tokens = 0
        self.next_rebalance = FIRST_REBALANCE_TOKENS
        self.disabled = False
        for index, moe in enumerate(moe_layers):
            moe.route_counts = (self.counts[index], self.counted_rows)

    @classmethod
    def create(cls, moe_layers: Sequence[torch.nn.Module]) -> Optional["ExpertPlacement"]:
        """The placement manager, or None where it does not apply."""
        # Only the Marlin layers take part; a checkpoint may keep some layers unquantized.
        moe_layers = [
            moe
            for moe in moe_layers
            if getattr(moe.experts, "use_marlin", False)
            and getattr(moe.experts, "_expert_map", None) is not None
        ]
        experts = [moe.experts for moe in moe_layers]
        if (
            not experts
            or envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
            # DP attention runs experts on a gathered buffer the host count misses.
            or get_parallel().attn_dp_size != 1
        ):
            return None
        group = get_moe_ep_group()
        first = experts[0]
        if (
            group.world_size < 2
            or group.pynccl_comm is None
            or first.num_local_experts * group.world_size != first.global_num_experts
        ):
            return None
        return cls(moe_layers, group)

    def before_forward(self, forward_batch) -> None:
        """Runs outside graphs before every forward, on every rank in the same order."""
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        if self.disabled:
            return
        capturing = get_is_capture_mode() or get_flags().dp.capturing_prefill_graph
        tokens = forward_batch.extend_num_tokens or 0
        counting = (
            not capturing
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
            and tokens >= MIN_COUNTED_TOKENS
        )
        rows = tokens if counting else 0
        if rows != self._counted_rows_host:
            self.counted_rows.fill_(rows)
            self._counted_rows_host = rows
        if capturing:
            return
        # Counters hold every forward before this one; this one's tokens count next time.
        if self.counted_tokens >= self.next_rebalance:
            self.rebalance()
            self.next_rebalance = self.counted_tokens + REBALANCE_INTERVAL_TOKENS
        self.counted_tokens += rows

    @torch.no_grad()
    def rebalance(self) -> None:
        counts = self.counts[:, : self.num_experts].cpu()
        before = [placement.clone() for placement in self.placement]
        plans = [
            plan_layer_exchanges(counts[i], placement)
            for i, placement in enumerate(self.placement)
        ]
        # Ranks see identical routing, so they must agree; if not, all stop together.
        digest = int.from_bytes(
            hashlib.sha256(repr(plans).encode()).digest()[:7], "little"
        )
        mine = torch.tensor([digest], dtype=torch.long, device=self.counts.device)
        if not bool((self.group.all_gather(mine, dim=0) == digest).all()):
            logger.error("EP ranks chose different expert exchanges; placement frozen")
            self.disabled = True
            self.counted_rows.zero_()
            return
        for index, exchanges in enumerate(plans):
            if exchanges:
                self._move(self.experts[index], before[index], self.placement[index])
                if self.group.rank_in_group == 0:
                    for a, sa, b, sb in exchanges:
                        logger.info(
                            "Expert placement, MoE layer %d: rank %d slot %d <-> rank %d slot %d",
                            index, a, sa, b, sb,
                        )
        # Halve, so the counters follow the traffic without forgetting it at once.
        self.counts.div_(2, rounding_mode="floor")

    def _move(self, layer, old: torch.Tensor, placement: torch.Tensor) -> None:
        """Move this rank's weights from placement ``old`` to ``placement``.

        All ranks call this with the same arguments, so they issue the same gather.
        """
        rank, world = self.group.rank_in_group, self.group.world_size
        changed = (old != placement).nonzero().tolist()
        if not changed:
            return
        # Every slot whose old expert lands somewhere new is sent by its old owner.
        where = {int(old[r, s]): (r, s) for r, s in changed}
        sources = [sorted(s for r, s in changed if r == src) for src in range(world)]
        width = max(len(s) for s in sources)
        tensors = [getattr(layer, name) for name in _PER_EXPERT if hasattr(layer, name)]
        sizes = [t[0].numel() * t.element_size() for t in tensors]
        rows = torch.zeros(width, sum(sizes), dtype=torch.uint8, device=self.counts.device)
        for row, slot in enumerate(sources[rank]):
            rows[row] = torch.cat([t[slot].reshape(-1).view(torch.uint8) for t in tensors])
        gathered = self.group.all_gather(rows, dim=0)
        for r, s in changed:
            if r != rank:
                continue
            src_rank, src_slot = where[int(placement[r, s])]
            data = gathered[src_rank * width + sources[src_rank].index(src_slot)]
            for t, chunk in zip(tensors, data.split(sizes)):
                t[s].copy_(chunk.view(t.dtype).reshape(t[s].shape))
        expert_map = layer._expert_map
        expert_map.fill_(-1)
        expert_map[placement[rank].to(expert_map.device)] = torch.arange(
            self.num_local, dtype=expert_map.dtype, device=expert_map.device
        )
        # Online weight updates and export address experts by checkpoint position.
        layer._derived_weight_cache_error = (
            "Online weight updates require the original expert placement"
        )
        layer._weight_export_error = "Weight export requires the original expert placement"
