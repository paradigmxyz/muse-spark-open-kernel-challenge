"""Decode expert replicas for Muse Spark under single-node TP = EP on Hopper: copies of other ranks' hot experts."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch


def plan_replicas(
    token_counts: torch.Tensor,
    home_rank: torch.Tensor,
    previous: torch.Tensor,
    *,
    num_ranks: int,
    spares_per_rank: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(replica_of, replica_order)`` for the next window, -1 pads. Pure: the same on every rank."""
    num_layers, num_experts = token_counts.shape
    capacity = num_ranks * spares_per_rank
    home_rank, kept = home_rank.numpy(), previous.numpy()
    replica_of = np.full_like(kept, -1)
    replica_order = previous.new_full((num_layers, capacity), -1)

    def spare_slot(home: int, j: int) -> int:
        # A rank's j-th copy stands in spare slot j of the rank j + 1 ahead: every rank gives to as many
        # ranks as it has copies and holds one copy of as many. Never its own rank.
        rank = (home + 1 + j % (num_ranks - 1)) % num_ranks
        return num_experts + rank * spares_per_rank + j

    for layer in range(num_layers if num_ranks > 1 else 0):
        counts = token_counts[layer].double().numpy()
        # Every rank's most routed home experts, the layer's most routed first; ties to the lower expert id,
        # the same on every rank.
        hot, homes = [], [0] * num_ranks
        for e in sorted(range(num_experts), key=lambda e: (-counts[e].item(), e)):
            home = int(home_rank[layer, e])
            if homes[home] < spares_per_rank:
                homes[home] += 1
                hot.append(e)
        taken = [set() for _ in range(num_ranks)]
        for e in hot:
            spare, home = int(kept[layer, e]), int(home_rank[layer, e])
            j = (spare - num_experts) % spares_per_rank
            if spare >= 0 and spare == spare_slot(home, j):
                taken[home].add(j)
                replica_of[layer, e] = spare
        for e in hot:
            if replica_of[layer, e] >= 0:
                continue
            home = int(home_rank[layer, e])
            j = min(set(range(spares_per_rank)) - taken[home])
            taken[home].add(j)
            replica_of[layer, e] = spare_slot(home, j)
        replica_order[layer, : len(hot)] = previous.new_tensor(hot)
    return torch.from_numpy(replica_of), replica_order


def replica_copies(
    previous: torch.Tensor, current: torch.Tensor, home_slot: torch.Tensor
) -> List[Tuple[int, int, int]]:
    # (layer, home physical slot, spare physical slot) of every replica that is new or moved.
    changed = (current >= 0) & (current != previous)
    return [
        (layer, int(home_slot[layer, e]), int(current[layer, e]))
        for layer, e in changed.nonzero().tolist()
    ]
