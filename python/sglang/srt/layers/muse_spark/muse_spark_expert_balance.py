"""Even out routed-expert work across the TP ranks of Muse Spark's Marlin layers.

Every layer's all-reduce waits for its busiest rank, routing is skewed, and stock gives rank r
experts 32r .. 32r + 31. Prefill's time follows a rank's routes, verify's the experts it touches;
a placement that evens their sum can leave each of them uneven, so the two are evened separately.
This counts routes during long prefill forwards and swaps experts between ranks: the math, the
weights and the routing stay the same, only where an expert runs changes.
"""

from __future__ import annotations

import logging
import math
import statistics
import time
from typing import Callable, List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Shorter forwards are not counted: they cost more relative to their work and tell less.
MIN_SAMPLE_TOKENS = 4096
# Most routes go to a few experts, and atomics on one address serialize: count every 64th token.
_SAMPLE_STRIDE = 64
# Routes of a typical verify step (requests x draft tokens x top-k); sets how much a rarely routed expert
# weighs.
_TOUCH_ROUTES = 1024
_MAX_SWAPS_PER_LAYER = 16
# A smaller move does not pay for itself; arbitrary, as a share of the mean rank's load.
_MIN_MOVE = 0.01
# A layer waits for its busiest rank, so swaps lower sum(rank load ** power), which follows the
# busiest rank, not the spread. Arbitrary; _raised hardcodes it.
_LOAD_POWER = 8
# Counted tokens before each rebalance: the first soon, later ones on more conversations.
_REBALANCE_AT_TOKENS = (32768, 131072, 524288, 2097152)
# Per-expert tensors of a Marlin bank, first dimension the local slot.
_BANK = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_scale_2",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_scale_2",
)


def _bank_tensors(experts) -> Sequence[torch.Tensor]:
    if experts.okc_bank is not None:
        return experts.okc_bank["movable"]
    return [getattr(experts, name).data for name in _BANK]


def _bank_kind(experts) -> int:
    """0 Marlin, 1 the OKC kernels' exact scale decode, 2 their fast decode, which misreads abnormal scales."""
    if experts.okc_bank is None:
        return 0
    return 2 if experts.okc_bank["fast"] else 1


@triton.jit
def _count_routes_kernel(ids_ptr, counts_ptr, STRIDE: tl.constexpr, TOPK: tl.constexpr):
    token = tl.program_id(0) * STRIDE
    ids = tl.load(ids_ptr + token * TOPK + tl.arange(0, TOPK))
    tl.atomic_add(counts_ptr + ids, tl.full((TOPK,), 1, tl.int32))


def count_routes(topk_ids: torch.Tensor, counts: torch.Tensor) -> None:
    """Adds a sample of [T, 8] int32 expert ids to [num_experts] int32 counts; graph capturable."""
    tokens, topk = topk_ids.shape
    _count_routes_kernel[(tokens // _SAMPLE_STRIDE,)](
        topk_ids, counts, STRIDE=_SAMPLE_STRIDE, TOPK=topk, num_warps=1
    )


def placement_loads(counts: torch.Tensor) -> torch.Tensor:
    """[2, num_experts] float64, each row summing to one: an expert's share of the routes
    (prefill's work) and of the experts a verify step touches (verify's work)."""
    share = counts.double() / counts.sum().clamp_min(1.0)
    touched = 1.0 - torch.exp(-share * _TOUCH_ROUTES)
    return torch.stack((share, touched / touched.sum().clamp_min(1e-9)))


def _rank_loads(
    loads: torch.Tensor, rank_of: torch.Tensor, num_ranks: int
) -> torch.Tensor:
    """[kinds, num_ranks]: each rank's load of each kind."""
    empty = torch.zeros((loads.shape[0], num_ranks), dtype=loads.dtype)
    return empty.index_add_(1, rank_of, loads)


def _raised(load: torch.Tensor) -> torch.Tensor:
    # load ** _LOAD_POWER; torch.pow measured about 15x slower than three squarings.
    return load.square().square().square()


def plan_swaps(
    loads: torch.Tensor,
    rank_of: torch.Tensor,
    num_ranks: int,
    max_swaps: int = _MAX_SWAPS_PER_LAYER,
) -> Tuple[List[Tuple[int, int]], torch.Tensor]:
    """Expert pairs to swap and the new placement, for [kinds, num_experts] loads.

    Each swap is the one that most lowers the sum over kinds and ranks of
    (rank load / mean) ** _LOAD_POWER, so every kind is evened on its own.
    """
    rank_of = rank_of.clone()
    weight = loads.double() * num_ranks  # the mean rank's load is one
    swaps: List[Tuple[int, int]] = []
    for _ in range(max_swaps):
        mine = _rank_loads(weight, rank_of, num_ranks)[:, rank_of]
        # [kinds, x, y]: what x's rank sheds and y's rank takes on when the two trade places.
        move = weight[:, :, None] - weight[:, None, :]
        delta = (
            _raised(mine[:, :, None] - move)
            + _raised(mine[:, None, :] + move)
            - _raised(mine)[:, :, None]
            - _raised(mine)[:, None, :]
        ).sum(0)
        delta.masked_fill_(rank_of[:, None] == rank_of[None, :], math.inf)
        x, y = divmod(int(delta.argmin()), rank_of.numel())
        # d(load ** power) is power * d(load) at the mean load.
        if not delta[x, y] <= -_LOAD_POWER * _MIN_MOVE:
            break
        rank_of[x], rank_of[y] = rank_of[y].clone(), rank_of[x].clone()
        swaps.append((x, y))
    return swaps, rank_of


def _busiest_over_mean(
    loads: torch.Tensor, rank_of: torch.Tensor, num_ranks: int
) -> List[float]:
    """Per kind, the busiest rank's load over the mean rank's."""
    load = _rank_loads(loads, rank_of, num_ranks)
    return (load.amax(1) / load.mean(1).clamp_min(1e-9)).tolist()


class ExpertBalancer:
    """One per model. Every rank runs the same plan in the same order: the collectives must pair up."""

    def __init__(
        self,
        moes: Sequence,
        *,
        rank: int,
        num_ranks: int,
        broadcast: Callable[[torch.Tensor, int], None],
    ):
        self._moes = list(moes)
        self._rank = rank
        self._num_ranks = num_ranks
        self._broadcast = broadcast
        self._tokens = 0
        self._next = 0
        self._scratch: dict = {}
        self._can_move: Optional[List[bool]] = None
        first = self._moes[0]
        self._num_experts = first.num_experts
        self._per_rank = first.num_local_experts
        ids = torch.arange(self._num_experts)
        self._rank_of = [ids // self._per_rank for _ in self._moes]
        self._slot_of = [ids % self._per_rank for _ in self._moes]
        for moe in self._moes:
            moe.route_counts = torch.zeros(
                self._num_experts,
                dtype=torch.int32,
                device=moe.experts._expert_map.device,
            )

    def on_prefill(self, tokens: int) -> None:
        """Runs before each prefill forward, with nothing of this rank's own in flight after a sync."""
        if tokens < MIN_SAMPLE_TOKENS or self._next >= len(_REBALANCE_AT_TOKENS):
            return
        if self._tokens == 0:
            # Warmup and graph capture ran the counting kernel on dummy inputs.
            torch.cuda.synchronize()
            for moe in self._moes:
                moe.route_counts.zero_()
        elif self._tokens >= _REBALANCE_AT_TOKENS[self._next]:
            self._rebalance()
            self._next += 1
        self._tokens += tokens

    def _rebalance(self) -> None:
        started = time.monotonic()
        torch.cuda.synchronize()
        if self._can_move is None:
            self._can_move = self._layers_alike_on_all_ranks()
        # [layers, swaps, 2] expert pairs, -1 past a layer's last swap. Rank 0's plan decides for
        # all: near-tied routes can differ between ranks in the low bits.
        plan = torch.full(
            (len(self._moes), _MAX_SWAPS_PER_LAYER, 2), -1, dtype=torch.int32
        )
        before, after = self._plan(plan) if self._rank == 0 else ([], [])
        plan = plan.to(self._moes[0].route_counts.device)
        self._broadcast(plan, 0)
        moved = 0
        for layer, pairs in enumerate(plan.tolist()):
            for x, y in pairs:
                if x < 0:
                    break
                self._swap(layer, self._moes[layer], x, y)
                moved += 1
        torch.cuda.synchronize()
        if self._rank == 0:
            routes_before, touched_before = zip(*before)
            routes_after, touched_after = zip(*after)
            logger.info(
                "Muse expert balance at %d tokens: %d swaps in %.0f ms, %d of %d layers "
                "cannot move; busiest rank over the mean, routes: median layer "
                "%.2f -> %.2f, worst layer %.2f -> %.2f; touched experts: median layer "
                "%.2f -> %.2f, worst layer %.2f -> %.2f",
                self._tokens,
                moved,
                (time.monotonic() - started) * 1e3,
                self._can_move.count(False),
                len(self._can_move),
                statistics.median(routes_before),
                statistics.median(routes_after),
                max(routes_before),
                max(routes_after),
                statistics.median(touched_before),
                statistics.median(touched_after),
                max(touched_before),
                max(touched_after),
            )

    def _plan(self, plan: torch.Tensor) -> Tuple[List[List[float]], List[List[float]]]:
        """Fills ``plan`` from this rank's counts; returns each layer's busiest-over-mean
        loads (routes, touched experts) before and after."""
        counts = torch.stack([moe.route_counts for moe in self._moes]).cpu()
        before, after = [], []
        for layer, old in enumerate(self._rank_of):
            loads = placement_loads(counts[layer])
            swaps, new = (
                plan_swaps(loads, old, self._num_ranks)
                if self._can_move[layer]
                else ([], old)
            )
            if swaps:
                plan[layer, : len(swaps)] = torch.tensor(swaps, dtype=torch.int32)
            before.append(_busiest_over_mean(loads, old, self._num_ranks))
            after.append(_busiest_over_mean(loads, new, self._num_ranks))
        return before, after

    def _layers_alike_on_all_ranks(self) -> List[bool]:
        """A layer moves experts only if its banks share a layout and a scale decode on every rank."""
        kinds = torch.empty(
            (self._num_ranks, len(self._moes)),
            dtype=torch.uint8,
            device=self._moes[0].route_counts.device,
        )
        kinds[self._rank] = torch.tensor(
            [_bank_kind(moe.experts) for moe in self._moes],
            dtype=torch.uint8,
            device=kinds.device,
        )
        for rank in range(self._num_ranks):
            self._broadcast(kinds[rank], rank)
        return (kinds.amin(0) == kinds.amax(0)).tolist()

    def _swap(self, layer: int, moe, x: int, y: int) -> None:
        """Expert x on rank a, slot i trades places with expert y on rank b, slot j."""
        rank_of, slot_of = self._rank_of[layer], self._slot_of[layer]
        a, b = int(rank_of[x]), int(rank_of[y])
        i, j = int(slot_of[x]), int(slot_of[y])
        for bank in _bank_tensors(moe.experts):
            mine_a = bank[i : i + 1].view(torch.uint8)
            mine_b = bank[j : j + 1].view(torch.uint8)
            scratch = self._scratch_for(mine_a)
            # Rank b keeps its copy of y until y is on its way, so x lands in scratch first.
            self._broadcast(mine_a if self._rank == a else scratch, a)
            self._broadcast(
                mine_b if self._rank == b else mine_a if self._rank == a else scratch, b
            )
            if self._rank == b:
                mine_b.copy_(scratch)
        expert_map = moe.experts._expert_map
        expert_map[x] = j if self._rank == b else -1
        expert_map[y] = i if self._rank == a else -1
        rank_of[x], rank_of[y] = b, a
        slot_of[x], slot_of[y] = j, i

    def _scratch_for(self, like: torch.Tensor) -> torch.Tensor:
        key = tuple(like.shape)
        scratch = self._scratch.get(key)
        if scratch is None:
            scratch = self._scratch[key] = torch.empty_like(like)
        return scratch


def build_expert_balancer(moes: Sequence) -> Optional[ExpertBalancer]:
    """A balancer for the NVFP4 Marlin layers, or None where experts cannot move this way."""
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils.common import is_cuda

    parallel = get_parallel()
    if (
        not is_cuda()
        or parallel.tp_size <= 1
        or parallel.moe_ep_size != parallel.tp_size
        or is_dp_attention_enabled()
    ):
        return None
    marlin = [moe for moe in moes if moe.nvfp4_checkpoint and moe.experts.use_marlin]
    if not marlin:
        return None
    group = get_tp_group()
    return ExpertBalancer(
        marlin,
        rank=group.rank_in_group,
        num_ranks=parallel.tp_size,
        broadcast=lambda tensor, src: group.broadcast(tensor, src=src),
    )
