"""Fit and move plan for Muse Spark's online expert placement (pure CPU torch, no sglang imports)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

# Rows the decode hit term averages over: 8 verify rows per request x the power-of-two graph-capture batch sizes.
_DECODE_ROWS = (8, 16, 32, 64, 128, 256)

Round = List[Tuple[int, int, int]]


def blend_weight(counts: torch.Tensor, top_k: int, alpha: float) -> torch.Tensor:
    """float64 [E]: ``alpha`` x pair-load share + (1 - alpha) x score-weighted decode hit share."""
    counts = counts.to(torch.float64)
    pairs = counts.sum()
    if float(pairs) <= 0.0:
        return torch.full_like(counts, 1.0 / counts.numel())
    load = counts / pairs
    if alpha >= 1.0:
        return load
    pi = (counts * top_k / pairs).clamp(0.0, 1.0)
    hit = torch.zeros_like(counts)
    for rows in _DECODE_ROWS:
        h = 1.0 - (1.0 - pi) ** rows
        hit += h / float(h.sum())
    return alpha * load + (1.0 - alpha) * hit / hit.sum()


def sticky_lpt_owner(
    weight: torch.Tensor, cur_rank: torch.Tensor, ep_size: int, stay_slack: float
) -> torch.Tensor:
    """int64 [E]: LPT, heaviest expert first onto the lightest rank with room (ties to the lowest rank),
    except that an expert stays on its rank while that rank has room and is within ``stay_slack`` x mean load
    of the lightest."""
    num_experts = weight.numel()
    per_rank = num_experts // ep_size
    order = torch.sort(-weight, stable=True).indices.tolist()
    w = weight.tolist()
    cur = cur_rank.tolist()
    slack = stay_slack * float(weight.sum()) / ep_size
    total = [0.0] * ep_size
    count = [0] * ep_size
    owner = [0] * num_experts
    for e in order:
        best = -1
        for r in range(ep_size):
            if count[r] < per_rank and (best < 0 or total[r] < total[best]):
                best = r
        c = cur[e]
        if count[c] < per_rank and total[c] - total[best] <= slack:
            best = c
        owner[e] = best
        total[best] += w[e]
        count[best] += 1
    return torch.tensor(owner, dtype=torch.int64)


def rank_excess(weight: torch.Tensor, rank_of_expert: torch.Tensor, ep_size: int) -> float:
    per = torch.zeros(ep_size, dtype=torch.float64).index_add_(0, rank_of_expert, weight.to(torch.float64))
    mean = float(per.mean())
    return (float(per.max()) - mean) / mean if mean > 0 else 0.0


def fit_layer(
    counts: torch.Tensor,
    p2l: torch.Tensor,
    *,
    ep_size: int,
    top_k: int,
    alpha: float,
    min_gain: float,
    stay_slack: float = 0.0,
) -> Optional[torch.Tensor]:
    """New rank of each logical expert, or None to keep the layer; ``counts`` are per logical id."""
    weight = blend_weight(counts, top_k, alpha)
    per_rank = p2l.numel() // ep_size
    cur_rank = torch.empty_like(p2l)
    cur_rank[p2l] = torch.arange(p2l.numel(), dtype=p2l.dtype) // per_rank
    new_rank = sticky_lpt_owner(weight, cur_rank, ep_size, stay_slack)
    gain = rank_excess(weight, cur_rank, ep_size) - rank_excess(weight, new_rank, ep_size)
    if gain < min_gain or torch.equal(new_rank, cur_rank):
        return None
    return new_rank


def _find_cycle(edges: List[List[int]], start: int, used: Sequence[bool]) -> Optional[List[int]]:
    """A simple directed cycle through ``start`` over ranks not yet used this round (DFS, lowest rank first)."""
    n = len(edges)
    path = [start]
    on_path = [False] * n
    on_path[start] = True
    nxt = [0] * n
    while path:
        u = path[-1]
        advanced = False
        while nxt[u] < n:
            v = nxt[u]
            nxt[u] += 1
            if edges[u][v] == 0:
                continue
            if v == start:
                return path
            if not used[v] and not on_path[v]:
                path.append(v)
                on_path[v] = True
                nxt[v] = 0
                advanced = True
                break
        if not advanced:
            on_path[u] = False
            path.pop()
    return None


def plan_moves(
    p2l: torch.Tensor, new_rank: torch.Tensor, ep_size: int
) -> Tuple[List[Round], torch.Tensor]:
    """Rounds that realise ``new_rank`` from ``p2l``, and the resulting physical -> logical table."""
    num_experts = p2l.numel()
    per_rank = num_experts // ep_size
    layout = p2l.tolist()
    target = new_rank.tolist()
    # Outgoing slots per (rank, destination), in ascending slot order.
    out: List[List[List[int]]] = [[[] for _ in range(ep_size)] for _ in range(ep_size)]
    edges = [[0] * ep_size for _ in range(ep_size)]
    for slot, expert in enumerate(layout):
        src, dst = slot // per_rank, target[expert]
        if src != dst:
            out[src][dst].append(slot)
            edges[src][dst] += 1
    rounds: List[Round] = []
    while any(any(row) for row in edges):
        used = [False] * ep_size
        sends: Dict[int, Tuple[int, int]] = {}  # rank -> (slot, destination rank)
        for start in range(ep_size):
            if used[start] or not any(edges[start]):
                continue
            cycle = _find_cycle(edges, start, used)
            if cycle is None:
                continue
            for i, u in enumerate(cycle):
                v = cycle[(i + 1) % len(cycle)]
                used[u] = True
                edges[u][v] -= 1
                sends[u] = (out[u][v].pop(0), v)
        assert sends, "plan_moves: no cycle in a balanced move graph"
        recv_from = {dst: src for src, (_, dst) in sends.items()}
        moved = {rank: layout[slot] for rank, (slot, _) in sends.items()}
        step: Round = []
        for rank in sorted(sends):
            slot = sends[rank][0]
            layout[slot] = moved[recv_from[rank]]
            step.append((rank, slot, recv_from[rank]))
        rounds.append(step)
    return rounds, torch.tensor(layout, dtype=torch.int64)


def invert(p2l: torch.Tensor) -> torch.Tensor:
    l2p = torch.empty_like(p2l)
    l2p[p2l] = torch.arange(p2l.numel(), dtype=p2l.dtype, device=p2l.device)
    return l2p


__all__ = [
    "Round",
    "blend_weight",
    "fit_layer",
    "invert",
    "plan_moves",
    "rank_excess",
    "sticky_lpt_owner",
]
