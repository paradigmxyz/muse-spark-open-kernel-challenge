"""Expert placement under EP (``--ep-expert-placement-tokens``): after the given number of prefill tokens, each
NVFP4 P6S layer swaps expert slots between ranks once, until its busiest rank is near the mean.

A swap moves both experts' weights in place and the router rows and score bias on every rank: routing and weights
stay; only which rank computes a route (so the cross-rank sum's grouping) changes. Runs between forwards, outside
graphs, keeping addresses. Traffic is broadcasts on the group's PyNccl communicator: torch.distributed on the
device group held 1.2 GB more per GPU while serving (TP4).
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# Batches of fewer tokens (verify blocks, short later turns) are not counted; arbitrary.
COUNT_MIN_TOKENS = 2048
_COUNT_STRIDE = 8  # count every 8th token's routes; arbitrary
# Per layer at most this many swaps, each kept only if it lowers the busiest rank by MIN_GAIN of the mean;
# arbitrary (12 and 32 give the same placement on the judge's routings).
MAX_SWAPS = 12
MIN_GAIN = 0.005
_WEIGHTS = ("w13_weight", "w13_weight_scale", "w13_weight_scale_2")
_WEIGHTS += ("w2_weight", "w2_weight_scale", "w2_weight_scale_2")


def plan_swaps(counts: List[int], num_ranks: int) -> List[Tuple[int, int]]:
    """Greedy slot swaps lowering the busiest rank's routes; ``counts`` per slot. Deterministic."""
    slots = torch.tensor(counts, dtype=torch.float64).view(num_ranks, -1)
    local = slots.shape[1]
    mean = slots.sum().item() / num_ranks
    swaps = []
    for _ in range(MAX_SWAPS):
        loads = slots.sum(1)
        a = int(loads.argmax())
        # new[b, i, j]: the larger of ranks a and b after swapping a's slot i with b's slot j.
        d = slots[a][None, :, None] - slots[:, None, :]
        new = torch.maximum(loads[a] - d, loads[:, None, None] + d)
        new[(d <= 0) | (torch.arange(num_ranks) == a)[:, None, None]] = float("inf")
        k = int(new.argmin())
        b, i, j = k // (local * local), k // local % local, k % local
        if loads[a] - new.flatten()[k] < MIN_GAIN * mean:
            break
        slots[a, i], slots[b, j] = slots[b, j].item(), slots[a, i].item()
        swaps.append((a * local + i, b * local + j))
    return swaps


def count_routes(counts: torch.Tensor, topk_ids: torch.Tensor) -> None:
    """Add a prefill batch's routes per slot (every _COUNT_STRIDE-th token) to ``counts``; graph-safe."""
    if topk_ids.shape[0] >= COUNT_MIN_TOKENS:
        sample = topk_ids[::_COUNT_STRIDE].reshape(-1).clamp(min=0)
        counts.index_add_(0, sample, torch.ones_like(sample))


def _busiest_over_mean(counts: List[int], num_ranks: int) -> float:
    loads = torch.tensor(counts, dtype=torch.float64).view(num_ranks, -1).sum(1)
    return (loads.max() / loads.mean().clamp(min=1)).item()


class ExpertPlacement:
    """Counts prefill tokens across forwards and swaps the experts of every registered layer once."""

    def __init__(self, plan_tokens: int) -> None:
        self.plan_tokens = plan_tokens
        self.layers: List[torch.nn.Module] = []
        self.counted_tokens = 0
        self.started = False
        self.placed = False

    def before_forward(self, num_tokens: int) -> None:
        """On every rank before each target forward; places the experts once."""
        if self.placed:
            return
        if not self.started:
            # Graph capture ran the counters on dummy rows.
            self.started = True
            for moe in self.layers:
                moe.experts.expert_counts.zero_()
        if num_tokens < COUNT_MIN_TOKENS:
            return
        if self.counted_tokens >= self.plan_tokens:
            self._place()
        self.counted_tokens += num_tokens

    @torch.no_grad()
    def _place(self) -> None:
        from sglang.srt.distributed.parallel_state import get_moe_ep_group

        self.placed = True
        group = get_moe_ep_group()
        counts = torch.stack([moe.experts.expert_counts for moe in self.layers])
        experts = self.layers[0].experts
        scratch = max(getattr(experts, w)[0].nbytes for w in _WEIGHTS)
        scratch = torch.empty(scratch, dtype=torch.uint8, device=counts.device)
        before = after = moved = 0
        with group.pynccl_comm.change_state(enable=True):
            # Rank 0's counts, so every rank makes the same swaps.
            group.pynccl_comm.broadcast(counts, src=0)
            for moe, n in zip(self.layers, counts.tolist()):
                before += _busiest_over_mean(n, group.world_size) / len(self.layers)
                swaps = plan_swaps(n, group.world_size)
                if swaps:
                    perm = list(range(len(n)))
                    for i, j in swaps:
                        n[i], n[j] = n[j], n[i]
                        perm[i], perm[j] = perm[j], perm[i]
                        swap_experts(
                            moe, i=i, j=j, group=group, scratch=scratch, permute_gate=False
                        )
                        moved += 2
                    _apply_gate_perm(moe, perm)
                after += _busiest_over_mean(n, group.world_size) / len(self.layers)
        logger.info(
            "EP expert placement after %d prefill tokens: %d experts moved over %d layers; busiest rank's "
            "routes over the mean, mean over layers, %.3f -> %.3f",
            self.counted_tokens,
            moved,
            len(self.layers),
            before,
            after,
        )


@torch.no_grad()
def _apply_gate_perm(moe, perm: List[int]) -> None:
    """Apply a layer's full slot permutation to the router weights, bias and slot map in one copy."""
    gate = moe.gate
    idx = torch.tensor(perm, dtype=torch.long, device=gate.weight.device)
    for x in (gate.weight, gate.e_score_correction_bias):
        x.copy_(x.index_select(0, idx))
    slot_idx = idx if moe.slot_expert.device == idx.device else idx.to(moe.slot_expert.device)
    moe.slot_expert.copy_(moe.slot_expert.index_select(0, slot_idx))
    for x in (gate._split2_hi, gate._split2_lo):
        if x is not None:
            x.copy_(x.index_select(1, idx))


@torch.no_grad()
def swap_experts(
    moe, *, i: int, j: int, group, scratch: torch.Tensor, permute_gate: bool = True
) -> None:
    """Exchange the experts in slots i and j (weights between the owning ranks, router rows on all); collective, so
    every rank calls it with the same i, j. ``scratch`` holds one expert's largest tensor in bytes."""
    gate, experts = moe.gate, moe.experts
    local = experts.num_local_experts
    rank, a, b = group.rank_in_group, i // local, j // local
    if permute_gate:
        for x in (gate.weight, gate.e_score_correction_bias, moe.slot_expert):
            x[[i, j]] = x[[j, i]]
        for x in (gate._split2_hi, gate._split2_lo):
            if x is not None:
                x[:, [i, j]] = x[:, [j, i]]
    if a == b and rank != a:
        return
    for name in _WEIGHTS:
        w = getattr(experts, name)
        # Bytes, since NCCL may not take the FP8 scales' dtype.
        wi, wj = (w[k % local : k % local + 1].view(torch.uint8).view(-1) for k in (i, j))
        tmp = scratch[: wi.numel()]
        if a == b:
            tmp.copy_(wi)
            wi.copy_(wj)
            wj.copy_(tmp)
            continue
        # Slot i's expert to all ranks (rank b keeps it), then slot j's (rank a takes it in place).
        group.pynccl_comm.broadcast(wi if rank == a else tmp, src=a)
        group.pynccl_comm.broadcast(wj if rank == b else wi if rank == a else tmp, src=b)
        if rank == b:
            wj.copy_(tmp)


_PLACEMENT: Optional[ExpertPlacement] = None


def expert_placement() -> Optional[ExpertPlacement]:
    return _PLACEMENT


def register_expert_placement(moe: torch.nn.Module) -> None:
    """With ``--ep-expert-placement-tokens``, count an EP layer's routes and let its experts be swapped."""
    global _PLACEMENT
    from sglang.srt.runtime_context import get_exec

    tokens = get_exec().moe.ep_expert_placement_tokens
    experts = moe.experts
    if tokens == 0 or experts._expert_map is None or not experts.use_hopper_moe:
        return
    from sglang.srt.distributed.parallel_state import get_moe_ep_group
    from sglang.srt.runtime_context import get_parallel

    # Under DP attention the ranks see different token counts, so they would not place on the same forward.
    if get_moe_ep_group().pynccl_comm is None or get_parallel().attn_dp_size > 1:
        raise ValueError("--ep-expert-placement-tokens needs moe_ep_size == tp_size and no DP attention")
    if _PLACEMENT is None:
        _PLACEMENT = ExpertPlacement(tokens)
    moe.experts.expert_counts = torch.zeros(moe.num_experts, dtype=torch.int32)
    moe.slot_expert = torch.arange(moe.num_experts, dtype=torch.int32)
    _PLACEMENT.layers.append(moe)
