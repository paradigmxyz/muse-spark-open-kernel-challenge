"""Static placement of EP-sharded W4A16 experts by how often decode routes to them.

The MoE all-reduce waits for the rank that streams the most routed experts' weights. Routing writes placed ids
through ``expert_map`` (logical -> physical id), so kernels and captured CUDA graphs are unchanged.
"""

import logging
from typing import List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def balanced_placement(
    activity: torch.Tensor, placed: torch.Tensor, num_ranks: int
) -> torch.Tensor:
    """Refine ``placed`` (``[E]`` physical id per expert; rank ``r`` holds ids ``[r * E / R, ...)``): swap the
    pair of experts that brings the busiest and the idlest rank closest, until the ranks' summed ``activity``
    (int64 ``[E]``) is within 2% of the mean or no swap helps. Experts that need not move stay in place."""
    placed = placed.long().clone()
    per_rank = placed.numel() // num_ranks
    tolerance = max(int(activity.sum()) // (50 * num_ranks), 1)
    for _ in range(placed.numel()):
        rank = placed // per_rank
        load = torch.zeros(num_ranks, dtype=torch.int64).index_add_(0, rank, activity)
        high, low = int(load.argmax()), int(load.argmin())
        gap = int(load[high] - load[low])
        if gap <= tolerance:
            break
        a, b = (rank == high).nonzero().flatten(), (rank == low).nonzero().flatten()
        shift = activity[a][:, None] - activity[b][None, :]
        left = torch.where((shift > 0) & (shift < gap), (gap - 2 * shift).abs(), gap)
        best = int(left.argmin())
        if int(left.flatten()[best]) >= gap:
            break
        a, b = a[best // len(b)], b[best % len(b)]
        placed[a], placed[b] = placed[b].clone(), placed[a].clone()
    return placed.to(torch.int32)


class ExpertPlacement:
    """Counts how often each expert is routed to over ``steps`` decode chunks, then places and moves them.

    ``layers``: ``(moe, experts)`` per movable layer, the same list on every rank of ``group``. Activity is counted
    per chunk of ``chunk_tokens`` tokens whatever the batch size, so the placement does not depend on the load.
    Collective: every rank calls ``step`` after every forward, in the same order.
    """

    def __init__(
        self,
        layers: Sequence[Tuple[object, object]],
        group,
        steps: int,
        chunk_tokens: int,
    ):
        self.layers, self.group, self.steps_left = list(layers), group, steps
        self.chunk_tokens = chunk_tokens
        first = self.layers[0][0]
        self.max_tokens = first.routed_ids.shape[0]
        self.counts = torch.zeros(
            (len(self.layers), first.expert_map.numel()),
            dtype=torch.int64,
            device=first.expert_map.device,
        )
        self.targets: Optional[List[torch.Tensor]] = None
        self.incoming: Optional[torch.Tensor] = None
        self.moved = 0

    def step(self, forward_batch) -> None:
        """Count, decide or move some layers; only after a decode / verify forward, never around a prefill."""
        mode = forward_batch.forward_mode
        if self.moved >= len(self.layers) or not (
            mode.is_decode() or mode.is_target_verify()
        ):
            return
        if self.steps_left > 0:
            ids = forward_batch.input_ids
            num_tokens = 0 if ids is None else ids.numel()
            if 0 < num_tokens <= self.max_tokens:
                ids = torch.stack(
                    [moe.routed_ids[:num_tokens] for moe, _ in self.layers]
                )
                # +1 for an expert in every chunk of tokens that routes to it.
                chunks = max(num_tokens // self.chunk_tokens, 1)
                if num_tokens > self.chunk_tokens:
                    ids = ids[:, : chunks * self.chunk_tokens]
                ids = ids.reshape(len(ids), chunks, -1).long()
                active = self.counts.new_zeros((len(ids), chunks, self.counts.shape[1]))
                self.counts += active.scatter_(2, ids, 1).sum(1)
                self.steps_left -= chunks
            if self.steps_left <= 0:
                self._decide()
            return
        torch.cuda.synchronize()  # nothing of the forward runs while ranks exchange experts
        # As many layers as keep every rank's staging within one layer's experts.
        end, staged = self.moved, 0
        limit = self.counts.shape[1] // self.group.world_size
        while end < len(self.layers):
            staged = staged + self.incoming[end]
            if end > self.moved and int(staged.max()) > limit:
                break
            end += 1
        group = [(*self.layers[i], self.targets[i]) for i in range(self.moved, end)]
        done = self._move(group)
        self.moved = end if done else len(self.layers)
        if self.moved >= len(self.layers):
            self.targets = None

    def _decide(self) -> None:
        """One exchange: the counts summed over the ranks, so every rank derives the same placement."""
        ranks, num = self.group.world_size, self.counts.shape[1]
        # The last row carries whether this rank's routers still map through expert_map.
        mapped = all(
            m._routing_op().local_expert_mapping is m.expert_map for m, _ in self.layers
        )
        counts = torch.cat([self.counts.cpu(), torch.full((1, num), int(mapped))])
        dist.all_reduce(counts, group=self.group.cpu_group)
        mapped, counts = int(counts[-1, 0]) == ranks, counts[:-1]
        if not mapped:
            logger.warning(
                "Expert placement off: a router does not hold its expert_map"
            )
            self.moved = len(self.layers)
            return
        placed = torch.stack([moe.expert_map.cpu() for moe, _ in self.layers])
        self.targets = [balanced_placement(c, p, ranks) for c, p in zip(counts, placed)]
        target = torch.stack(self.targets)
        rank_of = target.long() // (num // ranks)
        # Experts every rank receives, per layer (the staging each move needs).
        self.incoming = torch.zeros((len(counts), ranks), dtype=torch.int64)
        self.incoming.scatter_add_(1, rank_of, (target != placed).long())
        logger.info(
            "Expert placement: %d experts move over %d layers",
            int(self.incoming.sum()),
            len(counts),
        )

    def _move(self, group) -> bool:
        """Two-phase move of some layers: every rank stages and verifies its new experts, then all commit."""
        cpu_group = self.group.cpu_group
        plans, sums, staged_all = [], [], True
        for moe, experts, target in group:
            current, target = moe.expert_map.cpu().long(), target.long()
            num, per_rank = current.numel(), current.numel() // self.group.world_size
            mine = slice(experts.rank * per_rank, (experts.rank + 1) * per_rank)
            logical_now = torch.empty_like(current)
            logical_now[current] = torch.arange(num)
            logical_new = torch.empty_like(current)
            logical_new[target] = torch.arange(num)
            leaving, coming = logical_now[mine], logical_new[mine]
            slots = (leaving != coming).nonzero().flatten().tolist()
            # Checksums by logical expert: of those leaving here; everybody's after the exchange.
            sums.append(torch.zeros(num, dtype=torch.int64))
            staged = None
            if slots and staged_all:
                try:
                    sums[-1][leaving[slots]] = experts.checksums(slots).cpu()
                    staged = experts.take(current[coming[slots]].tolist())
                except RuntimeError as e:
                    # No room for the staged copies, or a failed copy: every rank stops at the exchange below.
                    logger.warning("Expert placement: staging failed: %s", e)
                    staged_all, staged = False, None
            plans.append((moe, experts, target, slots, coming[slots], staged))
        sums = torch.stack(sums)
        # Returns once every rank has staged: nobody reads a peer's experts after this.
        dist.all_reduce(sums, group=cpu_group)
        ok = staged_all and all(
            not slots or torch.equal(experts.checksums(slots, staged).cpu(), s[coming])
            for (_, experts, _, slots, coming, staged), s in zip(plans, sums)
        )
        ok = torch.tensor([int(ok)])
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=cpu_group)
        if not ok.item():
            logger.warning(
                "Expert placement stopped: a rank could not stage its experts or a staged expert failed its checksum"
            )
            return False
        placed = True
        for (moe, experts, target, slots, coming, staged), s in zip(plans, sums):
            if slots:
                experts.place(slots, staged)
            moe.expert_map.copy_(target)
            if slots and not torch.equal(experts.checksums(slots).cpu(), s[coming]):
                placed = False
        # Returns once every rank has placed: nobody serves before. The weights of a
        # failed commit are gone: every rank raises.
        placed = torch.tensor([int(placed)])
        dist.all_reduce(placed, op=dist.ReduceOp.MIN, group=cpu_group)
        if not placed.item():
            raise RuntimeError(
                "Expert placement: experts differ from their staged copies"
            )
        return True
