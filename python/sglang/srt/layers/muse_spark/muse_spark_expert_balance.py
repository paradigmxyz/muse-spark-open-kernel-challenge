"""Expert placement balancing for Muse Spark's NVFP4 W4A16 experts under EP.

Without an all-to-all backend every EP rank runs its local experts over all tokens, so each MoE
layer waits for the rank whose experts drew the most routes. Placement only moves weights (by
all-gathers over the TP group's NCCL communicator); every expert computes what it did before, only
the order in which ranks' partial sums are added changes.
"""

from __future__ import annotations

import bisect
import ctypes
import logging
import time
from typing import List, Sequence

import torch
import torch.distributed as dist

from sglang.kernels.ops.moe.expert_split import plan_expert_split, pull_expert
from sglang.srt.model_executor.forward_batch_info import ForwardMode

logger = logging.getLogger(__name__)

# Rebalance after this many prefill tokens, then every time the count quadruples.
# Arbitrary, not swept: 128K tokens give ~4K routes per expert (top-8 of 256), stable counts;
# x4 keeps the pauses (~0.6 s each on H200) logarithmic in the tokens served.
_FIRST_REBALANCE_TOKENS = 128 * 1024
_REBALANCE_GROWTH = 4
# Move a layer's experts only if its slowest rank's share of routes drops by this much.
_MIN_GAIN = 0.03
# Arbitrary: bounds the experts moved (and the pause) per layer and rebalance.
_MAX_SWAPS_PER_LAYER = 8
# Per-call splitting (MuseSparkExpertSplit). Arbitrary: more ranks receiving gain nothing.
_MAX_SPLITS = 6
# A received expert's second grouped call costs about this many routes.
_SPLIT_OVERHEAD_ROUTES = 384
_SPLIT_MIN_ROUTES = 256
# The weight copy runs beside the GEMM on a few SMs.
_PULL_CTAS = 16
# Measured on H200: below this, splitting costs more than the wait it saves.
_SPLIT_MIN_TOKENS = 8192


def swap_placement(
    loads: Sequence[float], placement: List[List[int]], max_swaps: int
) -> List[List[int]]:
    """Improve ``placement`` (per rank, experts in slot order) by swapping experts between the most
    loaded rank and another, at most ``max_swaps`` times; swapped experts take each other's slots."""
    placement = [list(experts) for experts in placement]
    rank_load = [sum(loads[e] for e in experts) for experts in placement]
    for _ in range(max_swaps):
        hot = max(range(len(placement)), key=lambda r: (rank_load[r], -r))
        best = None  # (new pair max, other rank, hot slot, other slot)
        for other in range(len(placement)):
            if other == hot:
                continue
            # Moving d = loads[a] - loads[b] from hot to other: ideal d is half the gap.
            gap = rank_load[hot] - rank_load[other]
            by_load = sorted(
                range(len(placement[other])), key=lambda s: loads[placement[other][s]]
            )
            other_loads = [loads[placement[other][s]] for s in by_load]
            for hot_slot, a in enumerate(placement[hot]):
                k = bisect.bisect_left(other_loads, loads[a] - gap / 2)
                for idx in (k - 1, k):
                    if not 0 <= idx < len(by_load):
                        continue
                    d = loads[a] - other_loads[idx]
                    if d <= 0:
                        continue
                    pair_max = max(rank_load[hot] - d, rank_load[other] + d)
                    if pair_max < rank_load[hot] and (
                        best is None or pair_max < best[0]
                    ):
                        best = (pair_max, other, hot_slot, by_load[idx])
        if best is None:
            break
        _, other, hot_slot, other_slot = best
        a, b = placement[hot][hot_slot], placement[other][other_slot]
        placement[hot][hot_slot], placement[other][other_slot] = b, a
        rank_load[hot] += loads[b] - loads[a]
        rank_load[other] += loads[a] - loads[b]
    return placement


def max_rank_load(loads: Sequence[float], placement: List[List[int]]) -> float:
    return max(sum(loads[e] for e in experts) for experts in placement)


class MuseSparkExpertSplit:
    """Splits hot experts per grouped call (``sglang.kernels.ops.moe.expert_split``).

    A received expert is copied in place from its owner's weights (opened once through CUDA IPC; one
    staging row per weight tensor is shared by all layers) and runs through the owner's kernel, so
    every route's expert output is unchanged.
    """

    def __init__(self, rank: int, world_size: int, cpu_group) -> None:
        self.rank, self.world_size, self.cpu_group = rank, world_size, cpu_group
        self.min_tokens = _SPLIT_MIN_TOKENS
        self._stage = None
        self._stream = None
        self._opened = {}  # (rank, allocation base) -> peer-mapped address

    def add_layer(self, module) -> None:
        """Collective: maps the peers' expert weights of ``module`` (once its weights are final)."""
        from cuda.bindings import driver

        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
        )

        lib = CudaRTLibrary()
        tensors = [t.data for t in module.balanced_expert_tensors()]
        if self._stage is None:
            # One staging row per tensor, shared by all layers (they run one at a time).
            n = module.num_local_experts
            self._stage = [
                t.new_empty((t.numel() // n,)).view(-1, *t.shape[1:]) for t in tensors
            ]
            w13, w2, w13_scale, w2_scale = self._stage
            self.staged = (
                w13,
                w13_scale,
                w2,
                w2_scale,
            )  # in the kernel's argument order
        mine = []
        for t in tensors:
            # IPC handles name whole cudaMalloc allocations; the tensor sits at an offset.
            _, base, _ = driver.cuMemGetAddressRange(t.data_ptr())
            base = int(base)
            mine.append(
                (
                    lib.cudaIpcGetMemHandle(ctypes.c_void_p(base)),
                    base,
                    t.data_ptr() - base,
                )
            )
        handles = [None] * self.world_size
        dist.all_gather_object(handles, mine, group=self.cpu_group)
        addrs = []
        for j, t in enumerate(tensors):
            row = [t.data_ptr()] * self.world_size
            for r in range(self.world_size):
                if r != self.rank:
                    handle, base, offset = handles[r][j]
                    if (r, base) not in self._opened:
                        self._opened[r, base] = lib.cudaIpcOpenMemHandle(handle).value
                    row[r] = self._opened[r, base] + offset
            addrs.append(row)
        module.expert_split_src = torch.tensor(
            addrs, dtype=torch.int64, device=t.device
        )
        module.expert_split = self

    def max_routes(self, num_tokens: int) -> int:
        return num_tokens // 2

    def plan(self, module, topk_ids: torch.Tensor):
        return plan_expert_split(
            topk_ids,
            module.expert_home,
            module._expert_map,
            self.rank,
            self.world_size,
            max_splits=_MAX_SPLITS,
            overhead_routes=_SPLIT_OVERHEAD_ROUTES,
            min_routes=_SPLIT_MIN_ROUTES,
            max_routes=self.max_routes(topk_ids.shape[0]),
            route_counts=module.expert_route_counts,
        )

    def pull(self, module, receivers: torch.Tensor) -> torch.cuda.Stream:
        """Starts the copy on a side stream; join it before reading ``staged``."""
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            for src, dst in zip(module.expert_split_src, self._stage):
                pull_expert(
                    src,
                    dst,
                    receivers,
                    module.expert_home,
                    self.rank,
                    module.num_local_experts,
                    _PULL_CTAS,
                )
        return self._stream


class MuseSparkExpertBalancer:
    """Owns the placement of every balanced MoE layer; all TP ranks run it in lockstep."""

    def __init__(self, experts: List[torch.nn.Module], group, cpu_group) -> None:
        self.experts = experts
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.num_experts = experts[0].global_num_experts
        self.num_local = experts[0].num_local_experts
        # placement[layer][rank] = global expert ids in slot order (initially contiguous).
        self.placement = [
            [
                list(range(r * self.num_local, (r + 1) * self.num_local))
                for r in range(self.world_size)
            ]
            for _ in experts
        ]
        self.history = [[0.0] * self.num_experts for _ in experts]
        self.tokens = 0
        self.next_rebalance = _FIRST_REBALANCE_TOKENS
        self.movable = [False] * len(experts)  # set per layer by weights_ready
        self.split = MuseSparkExpertSplit(self.rank, self.world_size, cpu_group)
        for m in experts:
            # expert_home[e] = owner rank * num_local + slot, the same on every rank.
            m.expert_home = torch.arange(
                self.num_experts, dtype=torch.int32, device=m.expert_route_counts.device
            )
            m.expert_balancer = self

    def weights_ready(self, module) -> None:
        """Collective, called by every rank once per layer after its weight repack."""
        # The exact-scale kernel variant is chosen per rank at load (and captured in
        # CUDA graphs), so only layers where every rank uses the same variant move.
        exact = torch.tensor(
            [int(module.sm90_exact_scales)], device=module.expert_home.device
        )
        dist.all_reduce(exact, op=dist.ReduceOp.MAX, group=self.group)
        movable = not bool(exact.item())
        self.movable[self.experts.index(module)] = movable
        if movable:
            self.split.add_layer(module)

    def on_forward_pass_end(self, forward_batch) -> None:
        if forward_batch.forward_mode != ForwardMode.EXTEND:
            return
        if self.tokens == 0:
            # Drop the routes counted while capturing CUDA graphs on dummy inputs.
            for m in self.experts:
                m.expert_route_counts.zero_()
        self.tokens += int(forward_batch.extend_num_tokens or 0)
        if self.tokens >= self.next_rebalance:
            self.next_rebalance = self.tokens * _REBALANCE_GROWTH
            self.rebalance()

    @torch.no_grad()
    def rebalance(self) -> None:
        start = time.perf_counter()
        local = torch.stack(
            [m.expert_route_counts for m in self.experts]
        )  # [L, E_local]
        gathered = torch.empty(
            (self.world_size, *local.shape), dtype=local.dtype, device=local.device
        )
        dist.all_gather_into_tensor(gathered, local, group=self.group)
        for m in self.experts:
            m.expert_route_counts.zero_()
        counts = gathered.cpu().tolist()  # [R][L][E_local]
        moved = 0
        before = after = 0.0
        for layer, module in enumerate(self.experts):
            hist = self.history[layer]
            for r in range(self.world_size):
                for slot, e in enumerate(self.placement[layer][r]):
                    hist[e] += counts[r][layer][slot]
            if not self.movable[layer] or sum(hist) == 0:
                continue
            current = self.placement[layer]
            proposal = swap_placement(hist, current, _MAX_SWAPS_PER_LAYER)
            cur_max = max_rank_load(hist, current)
            new_max = max_rank_load(hist, proposal)
            before += cur_max
            if new_max > cur_max * (1.0 - _MIN_GAIN):
                after += cur_max
                continue
            after += new_max
            self._move(module, current, proposal)
            self.placement[layer] = proposal
            moved += 1
        if moved:
            # Return the transient move buffers, so the server's footprint stays as before.
            torch.cuda.empty_cache()
        mean = sum(sum(h) for h in self.history) / self.world_size
        if mean > 0:
            logger.info(
                "Muse expert balance after %d prefill tokens: moved %d layers in %.0f ms; "
                "sum of slowest-rank route shares %.3f -> %.3f of the mean",
                self.tokens,
                moved,
                (time.perf_counter() - start) * 1e3,
                before / mean,
                after / mean,
            )

    def _move(
        self, module, current: List[List[int]], proposal: List[List[int]]
    ) -> None:
        """Hand each moved expert to its new rank and slot, one all-gather per round (round j: every
        rank contributes its j-th outgoing expert), so no point-to-point NCCL connections are created.
        """
        new_slot = {}
        for r, experts in enumerate(proposal):
            for slot, e in enumerate(experts):
                new_slot[e] = (r, slot)
        # Per rank, its outgoing experts as (source slot, expert), in a fixed order.
        outgoing = [
            [(slot, e) for slot, e in enumerate(current[r]) if proposal[r][slot] != e]
            for r in range(self.world_size)
        ]
        rounds = max(len(o) for o in outgoing)
        me = self.rank
        # (round, source rank) -> my slot, for the experts that land on this rank.
        landing = {
            (j, r): new_slot[e][1]
            for r in range(self.world_size)
            for j, (_, e) in enumerate(outgoing[r])
            if new_slot[e][0] == me
        }
        for param in module.balanced_expert_tensors():
            flat = param.data.view(self.num_local, -1)
            gathered = flat.new_empty((self.world_size, flat.shape[1]))
            staged = flat.new_empty((len(landing), flat.shape[1]))
            staged_slots = []
            for j in range(rounds):
                send = flat[outgoing[me][j][0] if j < len(outgoing[me]) else 0]
                dist.all_gather_into_tensor(
                    gathered, send.contiguous(), group=self.group
                )
                for r in range(self.world_size):
                    if (j, r) in landing:
                        staged[len(staged_slots)].copy_(gathered[r])
                        staged_slots.append(landing[(j, r)])
            # Write after all rounds: a slot can be sent in a later round than it is filled.
            if staged_slots:
                flat.index_copy_(
                    0,
                    torch.tensor(staged_slots, dtype=torch.long, device=flat.device),
                    staged,
                )
            del gathered, staged
        expert_map = [-1] * self.num_experts
        home = [0] * self.num_experts
        for r, experts in enumerate(proposal):
            for slot, e in enumerate(experts):
                home[e] = r * self.num_local + slot
        for slot, e in enumerate(proposal[me]):
            expert_map[e] = slot
        module._expert_map.copy_(
            torch.tensor(expert_map, dtype=module._expert_map.dtype)
        )
        module.expert_home.copy_(torch.tensor(home, dtype=torch.int32))
