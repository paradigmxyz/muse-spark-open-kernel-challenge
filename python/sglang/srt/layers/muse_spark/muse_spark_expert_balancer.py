"""Online expert placement for Muse Spark under single-node TP = EP: experts swap ranks in place."""

import ctypes
import logging
import time
from typing import Dict, List, Optional, Protocol, Tuple, runtime_checkable

import torch
import torch.distributed as dist
from torch import nn

from sglang.kernels.ops.moe.nvfp4_moe_decode import DecodeReplicas
from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from sglang.srt.layers.muse_spark.muse_spark_expert_replicas import (
    plan_replicas,
    replica_copies,
)

logger = logging.getLogger(__name__)

RECORD_MIN_TOKENS = 512
_SMOOTHING = 4
_REFIT_RATIO = 1.10
_TARGET_RATIO = 1.05
_MIN_GAIN = 0.05
_MAX_SWAPS_PER_LAYER = 4
_MAX_MOVES_PER_REBALANCE = 256
_MAX_FIRST_REFIT_ROUNDS = 8
_MAX_REFIT_GAP = 8
_FIRST_LOOK_PASSES = 8
_RATED_MIN_LAUNCHES = 480
_STAGING_EXPERTS = _MAX_SWAPS_PER_LAYER

Move = Tuple[int, int, int]


class BalancedLayer:
    def __init__(self, balancer: "MuseSparkExpertBalancer", index: int):
        self.physical_expert_ids = balancer.physical_expert_ids[index]
        self._token_counts = balancer.token_counts[index]
        self._one = balancer.one
        self.replicas: Optional[DecodeReplicas] = (
            DecodeReplicas(
                replica_pairs=balancer.replica_pairs[index],
                experts_per_rank=balancer.num_local,
                spares_per_rank=balancer.spares_per_rank,
                ep_rank=balancer.ep_rank,
                rank_times=balancer.rank_times if balancer._ep_size == 8 else None,
            )
            if balancer.spares_per_rank
            else None
        )

    def record(
        self, topk_ids: torch.Tensor, *, num_real: Optional[torch.Tensor]
    ) -> None:
        """``topk_ids``: physical ids ``[rows, top_k]``; graph-safe. Rows from ``num_real`` on are graph padding."""
        num_rows, top_k = topk_ids.shape
        if num_rows < RECORD_MIN_TOKENS:
            return
        if num_real is None:
            # Graph-replayed prefill buckets carry no real-token count: their padding rows count, alike on every rank.
            # TODO(perf): give the prefill graph registry a global real-token slot.
            self._token_counts.index_add_(
                0, topk_ids.reshape(-1), self._one.expand(topk_ids.numel())
            )
            return
        real = torch.arange(num_rows, device=topk_ids.device) < num_real
        self._token_counts.index_add_(
            0,
            topk_ids.reshape(-1),
            real.to(self._token_counts.dtype).repeat_interleave(top_k),
        )


class MuseSparkExpertBalancer:
    def __init__(
        self,
        experts: List[nn.Module],
        *,
        num_experts: int,
        ep_rank: int,
        ep_size: int,
        cpu_group: dist.ProcessGroup,
        interval: int,
        spares_per_rank: int = 0,
    ):
        self._experts = experts
        self.ep_rank = ep_rank
        self._ep_size = ep_size
        self._num_experts = num_experts
        self.num_local = num_experts // ep_size
        self.spares_per_rank = spares_per_rank
        self._cpu_group = cpu_group
        self._interval = interval
        self._num_passes = 0
        self._num_refits = 0
        self._gap, self._idle = 1, 0
        # nvfp4_moe_decode.cuh plans with one lane per replica and rejects more than 32.
        num_layers, num_spares = len(experts), ep_size * spares_per_rank
        identity = torch.arange(num_experts, dtype=torch.int32, device="cuda")
        self.physical_expert_ids = identity.repeat(num_layers, 1)
        self.token_counts = torch.zeros_like(self.physical_expert_ids)
        self.rank_times = identity.new_full((ep_size + 2,), 100)
        self.rank_times[ep_size:] = 0
        self.one = torch.ones(1, dtype=torch.int32, device="cuda")
        self.replica_pairs = identity.new_full((num_layers, num_spares, 2), -1)
        self._replica_plan = torch.full((num_layers, num_experts), -1, device="cpu")
        # Identical on every rank: logical expert per physical slot, smoothed counts.
        self._placement = torch.arange(num_experts, device="cpu").repeat(
            len(experts), 1
        )
        self._smoothed = torch.zeros_like(self._placement)
        self._cudart = CudaRTLibrary()
        from sglang.srt.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        # Checkpoint-shaped until the weights load; the repacked experts take no more bytes per slot.
        staging_bytes = _STAGING_EXPERTS * max(
            _expert_bytes(layer.expert_tensors()) for layer in experts
        )
        # Allocated with the model, before KV sizing: the first rebalance cannot OOM one rank and hang the others.
        self._staging = CustomAllreduce.create_shared_buffer(
            staging_bytes, group=cpu_group
        )

    def layer(self, index: int) -> BalancedLayer:
        return BalancedLayer(self, index)

    def on_forward_pass_end(self) -> None:
        # Called after every target forward pass, in lockstep on all ranks.
        self._num_passes += 1
        interval = max(self._interval, _FIRST_LOOK_PASSES)
        early = not self._num_refits and self._num_passes < interval
        if self._num_passes == 1:
            # Drop what CUDA graph warmup recorded; it runs before any served pass.
            self.token_counts.zero_()
            self.rank_times[self._ep_size :] = 0
        elif self._num_passes % (_FIRST_LOOK_PASSES if early else interval) == 0:
            self._rebalance()

    def _rebalance(self) -> None:
        start = time.perf_counter()
        torch.cuda.synchronize()
        window = self._take_window()
        if window.sum() == 0:
            return
        self._smoothed += window // _SMOOTHING - self._smoothed // _SMOOTHING
        loads = self._smoothed.gather(1, self._placement)
        loads = loads.view(len(loads), self._ep_size, -1).sum(-1)
        busiest, total = loads.amax(1).sum().item(), loads.sum().item()
        settled = busiest * self._ep_size <= _REFIT_RATIO * total
        self._idle += 1
        if settled and self._idle < self._gap:
            return
        self._gap = min(2 * self._gap, _MAX_REFIT_GAP) if settled else 1
        self._idle = 0
        first_refit = self._num_refits == 0
        num_moved, moved_layers = 0, set()
        for _ in range(_MAX_FIRST_REFIT_ROUNDS if first_refit else 1):
            placement = plan_placement(
                self._smoothed,
                self._placement,
                self._ep_size,
                max_moves=None if first_refit else _MAX_MOVES_PER_REBALANCE,
            )
            changed = placement != self._placement
            layers = changed.any(dim=1).nonzero().flatten().tolist()
            if not layers:
                break
            self._move_experts(placement, layers)
            self._placement = placement
            num_moved += int(changed.sum())
            moved_layers.update(layers)
        if moved_layers:
            self._num_refits += 1
        num_copied = self._refresh_replicas() if self.spares_per_rank else 0
        torch.cuda.synchronize()
        logger.info(
            f"[Muse expert balancer] pass {self._num_passes}: moved {num_moved} experts "
            f"in {len(moved_layers)} layers; copied {num_copied} replicas; "
            f"{time.perf_counter() - start:.3f}s"
        )

    def _take_window(self) -> torch.Tensor:
        counts = self.token_counts.cpu().long()
        self.token_counts.zero_()
        torch.cuda.synchronize()
        dist.all_reduce(counts, group=self._cpu_group)
        plan = counts.new_zeros(2, self._ep_size)
        plan[:, self.ep_rank] = self.rank_times[self._ep_size :].cpu()
        dist.all_reduce(plan, group=self._cpu_group)
        ticks, launches = plan
        if self._ep_size == 8 and launches.min() >= _RATED_MIN_LAUNCHES:
            table = self.rank_times[:8].cpu().long()
            self.rank_times[8:] = 0
            times = torch.full_like(table, 100)
            if (
                launches.min() == launches.max()
                and (ticks >= launches).all()
                and 4 * ticks.max() <= 5 * ticks.median()
            ):
                times = rated_times(ticks, table)
            self.rank_times[:8].copy_(times)
        return counts.gather(1, _inverse(self._placement))

    def _move_experts(self, placement: torch.Tensor, layers: List[int]) -> None:
        for moves in plan_rounds(self._placement, placement, layers, self.num_local):
            self._transfer(moves)
        for layer in layers:
            self.physical_expert_ids[layer].copy_(_inverse(placement[layer]))

    def _refresh_replicas(self) -> int:
        home_slot = _inverse(self._placement)
        replica_of, replica_order = plan_replicas(
            self._smoothed,
            home_slot // self.num_local,
            self._replica_plan,
            num_ranks=self._ep_size,
            spares_per_rank=self.spares_per_rank,
        )
        copies = replica_copies(self._replica_plan, replica_of, home_slot)
        for moves in _replica_rounds(copies, self.num_local):
            self._transfer(moves)
        # The copies have landed on every rank before the router may pick them.
        self._replica_plan = replica_of
        valid = replica_order >= 0
        experts = replica_order.clamp(min=0)
        pairs = torch.stack(
            [home_slot.gather(1, experts), replica_of.gather(1, experts)], dim=-1
        )
        self.replica_pairs.copy_(torch.where(valid.unsqueeze(-1), pairs, -1))
        return len(copies)

    def _transfer(self, moves: List[Move]) -> None:
        # Stage before any pull: every overwritten slot was staged first.
        staged = _staging_indices(moves, self.num_local)
        for layer, src, _ in moves:
            if src // self.num_local == self.ep_rank:
                tensors = self._experts[layer].expert_tensors()
                self._copy(
                    tensors, src % self.num_local, staged[layer, src], to_staging=True
                )
        self._barrier()
        for layer, src, dst in moves:
            experts, spare = self._experts[layer], dst >= self._num_experts
            if spare:
                rank, slot = divmod(dst - self._num_experts, self.spares_per_rank)
            else:
                rank, slot = divmod(dst, self.num_local)
            if rank == self.ep_rank:
                tensors = experts.spare_tensors() if spare else experts.expert_tensors()
                slot += spare * self.num_local
                self._copy(tensors, slot, staged[layer, src], to_staging=False)
        self._barrier()

    def _copy(
        self,
        tensors: List[torch.Tensor],
        local_slot: int,
        staged: Tuple[int, int],
        *,
        to_staging: bool,
    ) -> None:
        rank, index = staged
        staging = self._staging[rank] + index * _expert_bytes(tensors)
        for tensor in tensors:
            assert tensor.is_contiguous()
            weight = ctypes.c_void_p(tensor[local_slot].data_ptr())
            staged_ptr = ctypes.c_void_p(staging)
            dst, src = (staged_ptr, weight) if to_staging else (weight, staged_ptr)
            self._cudart.cudaMemcpy(dst, src, _slot_bytes(tensor))
            staging += _slot_bytes(tensor)

    def _barrier(self) -> None:
        # A device-to-device cudaMemcpy may return before it completes.
        torch.cuda.synchronize()
        dist.barrier(group=self._cpu_group)


class ExpertBalancers:
    """A model's balancers (one per kind of expert storage), stepped as one."""

    def __init__(self, balancers: List[MuseSparkExpertBalancer]):
        self.balancers = balancers

    def on_forward_pass_end(self) -> None:
        for balancer in self.balancers:
            balancer.on_forward_pass_end()


@runtime_checkable
class ExpertBalancedModel(Protocol):
    """A model that relocates its own experts; expert_balancer is None when disabled."""

    expert_balancer: Optional[ExpertBalancers]


def rated_times(ticks: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    over = 10000 * ticks // ticks.sort().values[len(ticks) // 2] - 10000
    times = (100 + (2 * over + 100 * (table - 100)) // 300).clamp(100, 108)
    times[times < 102 - (table > 100).long()] = 100
    return torch.where(table > 100, times.clamp(max=table + 1), times)


def plan_placement(
    token_counts: torch.Tensor,
    placement: torch.Tensor,
    num_ranks: int,
    *,
    max_moves: Optional[int],
) -> torch.Tensor:
    """token_counts, placement: [layers, experts]; pure, so every rank computes the same result."""
    candidates = []
    for layer, (weight, slots) in enumerate(zip(token_counts, placement)):
        mean = weight.sum().item() / num_ranks
        slots = slots.view(num_ranks, -1)
        peak = _peak_load(weight, slots)
        if mean == 0 or peak <= _REFIT_RATIO * mean:
            continue
        swapped = _swap_towards_balance(weight, slots, target=_TARGET_RATIO * mean)
        gain = (peak - _peak_load(weight, swapped)) / mean
        if gain >= _MIN_GAIN:
            candidates.append((-gain, layer, swapped.flatten()))
    new_placement, num_moved = placement.clone(), 0
    for _, layer, swapped in sorted(candidates, key=lambda c: c[:2]):
        num_moves = int((swapped != placement[layer]).sum())
        if max_moves is None or num_moved + num_moves <= max_moves:
            new_placement[layer] = swapped
            num_moved += num_moves
    return new_placement


def plan_rounds(
    placement: torch.Tensor,
    new_placement: torch.Tensor,
    layers: List[int],
    num_local: int,
) -> List[List[Move]]:
    """Group whole layers' moves into rounds where no rank sends more than the staging buffer holds."""
    rounds: List[List[Move]] = [[]]
    num_ranks = placement.shape[1] // num_local
    sent = [0] * num_ranks
    for layer in layers:
        old, source_slot = (
            placement[layer].tolist(),
            _inverse(placement[layer]).tolist(),
        )
        moves = sorted(
            (layer, source_slot[expert], dst)
            for dst, expert in enumerate(new_placement[layer].tolist())
            if expert != old[dst]
        )
        layer_sent = [0] * num_ranks
        for _, src, _ in moves:
            layer_sent[src // num_local] += 1
        assert max(layer_sent) <= _STAGING_EXPERTS
        if any(a + b > _STAGING_EXPERTS for a, b in zip(sent, layer_sent)):
            rounds.append([])
            sent = [0] * num_ranks
        rounds[-1] += moves
        sent = [a + b for a, b in zip(sent, layer_sent)]
    return [moves for moves in rounds if moves]


def _staging_indices(
    moves: List[Move], num_local: int
) -> Dict[Tuple[int, int], Tuple[int, int]]:
    indices: Dict[Tuple[int, int], Tuple[int, int]] = {}
    used: Dict[int, int] = {}
    for layer, src, _ in moves:
        rank = src // num_local
        indices[layer, src] = (rank, used.get(rank, 0))
        used[rank] = indices[layer, src][1] + 1
    return indices


def _replica_rounds(copies: List[Move], num_local: int) -> List[List[Move]]:
    rounds: List[List[Move]] = []
    staged: List[Dict[int, int]] = []
    for layer, src, spare in copies:
        rank = src // num_local
        index = next(
            (
                i
                for i, counts in enumerate(staged)
                if counts.get(rank, 0) < _STAGING_EXPERTS
            ),
            None,
        )
        if index is None:
            rounds.append([])
            staged.append({})
            index = len(rounds) - 1
        rounds[index].append((layer, src, spare))
        staged[index][rank] = staged[index].get(rank, 0) + 1
    return rounds


def _swap_towards_balance(
    weight: torch.Tensor, slots: torch.Tensor, *, target: float
) -> torch.Tensor:
    current, slots = slots, slots.clone()
    num_ranks, num_local = slots.shape
    loads = weight[slots].sum(dim=-1)
    no_swap = torch.iinfo(torch.int64).max
    for _ in range(_MAX_SWAPS_PER_LAYER):
        hot = int(loads.argmax())
        if loads[hot] <= target:
            break
        delta = weight[slots[hot]].view(1, -1, 1) - weight[slots].view(num_ranks, 1, -1)
        gap = (loads[hot] - loads).view(-1, 1, 1)
        pair_peak = torch.maximum(loads[hot] - delta, loads.view(-1, 1, 1) + delta)
        pair_peak = torch.where((delta > 0) & (delta < gap), pair_peak, no_swap)
        best = int(pair_peak.argmin())
        if pair_peak.view(-1)[best] == no_swap:
            break
        rank, pair = divmod(best, num_local * num_local)
        i, j = divmod(pair, num_local)
        hot_expert, cold_expert = slots[hot, i].item(), slots[rank, j].item()
        slots[hot, i], slots[rank, j] = cold_expert, hot_expert
        moved_load = weight[hot_expert] - weight[cold_expert]
        loads[hot] -= moved_load
        loads[rank] += moved_load
    return _keep_slots(current, slots)


def _keep_slots(current: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    placement = []
    for current_slots, new_slots in zip(current.tolist(), new.tolist()):
        incoming = iter(sorted(set(new_slots) - set(current_slots)))
        placement.append(
            [e if e in new_slots else next(incoming) for e in current_slots]
        )
    return torch.tensor(placement, dtype=current.dtype, device=current.device)


def _peak_load(weight: torch.Tensor, slots: torch.Tensor) -> int:
    return weight[slots].sum(dim=-1).max().item()


def _inverse(placement: torch.Tensor) -> torch.Tensor:
    slots = torch.arange(placement.shape[-1], device=placement.device)
    slots = slots.expand_as(placement)
    return torch.empty_like(placement).scatter_(-1, placement, slots)


def _slot_bytes(tensor: torch.Tensor) -> int:
    return tensor[0].numel() * tensor.element_size()


def _expert_bytes(tensors: List[torch.Tensor]) -> int:
    return sum(_slot_bytes(t) for t in tensors)
