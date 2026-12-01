# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Online expert placement for Muse Spark's grouped NVFP4 MoE (Hopper, EP > 1).

Under expert parallelism every rank sees all tokens and runs only its own experts, so the busiest rank sets the MoE
time and the others wait at the reduce-scatter / all-reduce that follows. Some experts stay busier than others, layer
by layer, and the contiguous split (expert e on rank e // num_local) leaves the per-rank sums to chance.

This counts the prefill tokens routed to each expert. Once, after ``SGLANG_MUSE_EXPERT_REBALANCE_TOKENS`` prefill
tokens, it swaps up to ``SGLANG_MUSE_EXPERT_REBALANCE_SWAPS`` expert pairs per layer between ranks. Each swap is the
greedy best pair: an expert on the busiest rank traded with one on another rank, chosen to minimise the larger of the
two ranks' new loads; a layer stops when no swap lowers its busiest rank.

A swap exchanges the two experts' weight slots between their ranks and the matching router rows (weight, score
correction bias, cached split copies) on every rank, so the router emits the new physical ids directly: there is no id
remap on the hot path, and each token still gets the same experts with the same weights and routing scores. Only the
grouping of the per-rank partial sums changes. All changes are in place, so captured CUDA graphs keep working.
"""

from __future__ import annotations

import logging
import time
from typing import List, Sequence, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# Per-slot expert tensors of the grouped layout, all indexed by local expert along dim 0.
_SLOT_TENSORS = (
    "grouped_w13r",
    "grouped_w2r",
    "grouped_gs13",
    "grouped_gs2",
    "gate_up_proj_input_scale",
    "down_proj_input_scale",
)


def plan_swaps(
    load: torch.Tensor,
    num_ranks: int,
    max_swaps: int,
    rank_fast: Sequence[bool] = (),
    expert_fast_ok: Sequence[bool] = (),
) -> List[Tuple[int, int]]:
    """Greedy best-pair swaps for one layer.

    ``load`` is the per-expert token count (physical ids, expert ``p`` on rank ``p // (E / num_ranks)``). Returns
    ``(a, b)`` pairs of physical ids to exchange, in order. Deterministic for a given input. An expert that fails the
    fast block-scale test (``expert_fast_ok[p]`` False) never moves onto a rank whose kernels use it
    (``rank_fast[r]`` True).
    """
    num_experts = load.numel()
    per_rank = num_experts // num_ranks
    load = load.to(torch.float64).cpu()
    owner = torch.arange(num_experts) // per_rank  # slots stay on their rank; swaps exchange their contents
    fast_ok = (
        torch.tensor(list(expert_fast_ok), dtype=torch.bool)
        if len(expert_fast_ok)
        else torch.ones(num_experts, dtype=torch.bool)
    )
    rank_fast_t = (
        torch.tensor(list(rank_fast), dtype=torch.bool)
        if len(rank_fast)
        else torch.zeros(num_ranks, dtype=torch.bool)
    )
    swaps: List[Tuple[int, int]] = []
    slot_load = load.clone()  # load of the expert currently in each slot
    slot_fast = fast_ok.clone()
    for _ in range(max_swaps):
        rank_load = torch.zeros(num_ranks, dtype=torch.float64).index_add_(0, owner, slot_load)
        hi = int(torch.argmax(rank_load))
        hi_slots = torch.nonzero(owner == hi).flatten()
        other_slots = torch.nonzero(owner != hi).flatten()
        other_rank = owner[other_slots]
        # moved[i, j]: load leaving the busiest rank when hi_slots[i] and other_slots[j] trade places
        moved = slot_load[hi_slots][:, None] - slot_load[other_slots][None, :]
        cost = torch.maximum(rank_load[hi] - moved, rank_load[other_rank][None, :] + moved)
        allowed = (~rank_fast_t[other_rank][None, :] | slot_fast[hi_slots][:, None]) & (
            ~rank_fast_t[hi] | slot_fast[other_slots][None, :]
        )
        cost = torch.where(allowed, cost, torch.full_like(cost, float("inf")))
        best = int(torch.argmin(cost))
        i, j = divmod(best, other_slots.numel())
        if not bool(cost.flatten()[best] < rank_load[hi] - 1e-9):
            break
        a, b = int(hi_slots[i]), int(other_slots[j])
        swaps.append((a, b))
        for t in (slot_load, slot_fast):
            t[a], t[b] = t[b].clone(), t[a].clone()
    return swaps


def rank_load_ratio(load: torch.Tensor, num_ranks: int, swaps: Sequence[Tuple[int, int]] = ()) -> float:
    """Busiest-rank load over the mean after applying ``swaps`` (for logging)."""
    load = load.to(torch.float64).cpu().clone()
    for a, b in swaps:
        load[a], load[b] = load[b].clone(), load[a].clone()
    per_rank = load.view(num_ranks, -1).sum(1)
    mean = float(per_rank.mean())
    return float(per_rank.max()) / mean if mean > 0 else 1.0


class MuseExpertRebalancer:
    """Owns the one-shot placement change for the MoE layers that carry an ``expert_load`` counter."""

    def __init__(self, moe_layers: list, trigger_tokens: int, max_swaps: int) -> None:
        from sglang.srt.distributed.parallel_state import get_moe_ep_group

        self.layers = moe_layers
        self.trigger_tokens = trigger_tokens
        self.max_swaps = max_swaps
        self.tokens = 0
        self.done = False
        self.group = get_moe_ep_group()
        self.ep_size = self.group.world_size
        self.ep_rank = self.group.rank_in_group
        self.num_experts = moe_layers[0].num_experts
        self.num_local = self.num_experts // self.ep_size

    def on_forward_pass_end(self, forward_batch) -> None:
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        if self.done or forward_batch.forward_mode != ForwardMode.EXTEND:
            return
        n = forward_batch.extend_num_tokens
        self.tokens += int(n if n is not None else forward_batch.input_ids.shape[0])
        if self.tokens >= self.trigger_tokens:
            self.done = True
            self.rebalance()

    def _slot_tensors(self, experts) -> List[torch.Tensor]:
        out = []
        for name in _SLOT_TENSORS:
            t = getattr(experts, name, None)
            if isinstance(t, torch.Tensor) and t.dim() >= 1 and t.shape[0] == self.num_local:
                out.append(t)
        return out

    def _swap(self, experts, a: int, b: int) -> None:
        """Exchange the experts in physical slots ``a`` and ``b`` (on different ranks). Collective: every rank calls it.

        Two broadcasts per slot tensor on the group's existing communicator (point-to-point sends would make NCCL set
        up new peer connections and buffers, ~GBs per rank); the two owners then copy in each other's data."""
        ra, rb = a // self.num_local, b // self.num_local
        sa, sb = a % self.num_local, b % self.num_local
        for t in self._slot_tensors(experts):
            buf_a = t[sa : sa + 1] if self.ep_rank == ra else torch.empty_like(t[:1])
            dist.broadcast(buf_a, src=self.group.ranks[ra], group=self.group.device_group)
            buf_b = t[sb : sb + 1] if self.ep_rank == rb else torch.empty_like(t[:1])
            dist.broadcast(buf_b, src=self.group.ranks[rb], group=self.group.device_group)
            if self.ep_rank == ra:
                t[sa : sa + 1].copy_(buf_b)
            elif self.ep_rank == rb:
                t[sb : sb + 1].copy_(buf_a)

    @staticmethod
    def _permute_router(gate, perm: torch.Tensor) -> None:
        """Router rows follow the experts: new row p = old row perm[p], in place (graphs hold these tensors)."""
        w = gate.weight.data
        rebuild_key = getattr(gate, "_split2_key", None) is not None and gate._split2_hi is not None
        w.copy_(w.index_select(0, perm))
        bias = gate.e_score_correction_bias
        bias.copy_(bias.index_select(0, perm))
        if rebuild_key:
            # The bf16 split copies are [hidden, experts]; keep the captured buffers and their key current.
            for t in (gate._split2_hi, gate._split2_lo):
                t.copy_(t.index_select(1, perm))
            fresh = gate.weight.data  # the same view _build_split2 keys on
            gate._split2_key = (fresh.data_ptr(), fresh.shape, fresh._version)

    @torch.no_grad()
    def rebalance(self) -> None:
        start = time.perf_counter()
        counts = torch.stack([m.expert_load for m in self.layers])
        counts_device = counts.device
        # Every rank routes the same tokens, so the counts already agree; broadcasting makes the plan identical by
        # construction.
        dist.broadcast(counts, src=self.group.ranks[0], group=self.group.device_group)
        counts = counts.cpu()
        local = [
            (bool(getattr(m.experts, "grouped_fast_scales", False)), list(getattr(m.experts, "grouped_expert_fast_ok", [])))
            for m in self.layers
        ]
        gathered = [None] * self.ep_size
        dist.all_gather_object(gathered, local, group=self.group.cpu_group)

        moved, before, after = 0, [], []
        for li, moe in enumerate(self.layers):
            rank_fast = [gathered[r][li][0] for r in range(self.ep_size)]
            fast_ok = [ok for r in range(self.ep_size) for ok in (gathered[r][li][1] or [True] * self.num_local)]
            swaps = plan_swaps(counts[li], self.ep_size, self.max_swaps, rank_fast, fast_ok)
            before.append(rank_load_ratio(counts[li], self.ep_size))
            after.append(rank_load_ratio(counts[li], self.ep_size, swaps))
            if not swaps:
                continue
            perm = torch.arange(self.num_experts)
            local_ok = getattr(moe.experts, "grouped_expert_fast_ok", None)
            for a, b in swaps:
                ra, rb = a // self.num_local, b // self.num_local
                self._swap(moe.experts, a, b)
                if local_ok and self.ep_rank in (ra, rb):
                    mine = a if self.ep_rank == ra else b
                    theirs = b if mine == a else a
                    local_ok[mine % self.num_local] = fast_ok[theirs]
                fast_ok[a], fast_ok[b] = fast_ok[b], fast_ok[a]
                perm[a], perm[b] = perm[b].clone(), perm[a].clone()
            self._permute_router(moe.gate, perm.to(moe.gate.weight.device))
            moved += 2 * len(swaps)
        for m in self.layers:
            m.expert_load.zero_()
        if counts_device.type == "cuda":
            torch.cuda.current_stream().synchronize()
            # Hand the swap buffers back to the driver: the rebalance must not raise the steady-state footprint.
            torch.cuda.empty_cache()
        if self.ep_rank == 0:
            logger.info(
                "Muse expert rebalance after %d prefill tokens: moved %d experts over %d layers in %.2f s; "
                "busiest-rank load / mean on the counted tokens %.3f -> %.3f (mean over layers).",
                self.tokens,
                moved,
                len(self.layers),
                time.perf_counter() - start,
                sum(before) / len(before),
                sum(after) / len(after),
            )
