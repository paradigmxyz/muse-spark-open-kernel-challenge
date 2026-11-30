import math
from typing import List, Optional, Sequence

import torch

TILE_ROWS = 128

_counts: Optional[torch.Tensor] = None
_ranks = 1


def enable(*, num_layers: int, num_experts: int, ep_size: int, device) -> None:
    global _counts, _ranks
    if _counts is None:
        _counts = torch.zeros((num_layers, num_experts), dtype=torch.int64, device=device)
        _ranks = ep_size


def record(*, layer_idx: int, topk_ids: torch.Tensor) -> None:
    if _counts is None:
        return
    ids = topk_ids.reshape(-1)
    _counts[layer_idx].index_add_(0, ids.clamp(min=0).long(), (ids >= 0).long())


def snapshot() -> Optional[torch.Tensor]:
    return None if _counts is None else _counts.to("cpu", copy=True)


def _slowest(tiles: Sequence[int], placement: Sequence[int], ranks: int) -> int:
    loads = [0] * ranks
    for expert, rank in enumerate(placement):
        loads[rank] += tiles[expert]
    return max(loads)


def balanced_placement(load: Sequence[float], ranks: int) -> List[int]:
    slots = len(load) // ranks
    placement, totals, used = [0] * len(load), [0.0] * ranks, [0] * ranks
    for expert in sorted(range(len(load)), key=lambda e: -load[e]):
        rank = min((r for r in range(ranks) if used[r] < slots), key=lambda r: totals[r])
        placement[expert] = rank
        totals[rank] += load[expert]
        used[rank] += 1
    return placement


def replicated_slowest(*, rows: Sequence[int], fit: Sequence[float], ranks: int, copies: int) -> int:
    hot = set(sorted(range(len(rows)), key=lambda e: -fit[e])[: ranks * copies])
    split = [2 if e in hot else 1 for e in range(len(rows))]
    slots = len(rows) // ranks + copies
    pieces = sorted((e for e in range(len(rows)) for _ in range(split[e])), key=lambda e: -fit[e] / split[e])
    totals, loads, held = [0.0] * ranks, [0] * ranks, [set() for _ in range(ranks)]
    for expert in pieces:
        free = [r for r in range(ranks) if len(held[r]) < slots]
        rank = min([r for r in free if expert not in held[r]] or free, key=lambda r: totals[r])
        totals[rank] += fit[expert] / split[expert]
        loads[rank] += math.ceil(rows[expert] / split[expert] / TILE_ROWS)
        held[rank].add(expert)
    return max(loads)


def report(*, before: torch.Tensor, after: torch.Tensor, ranks: int = 0) -> str:
    ranks = ranks or _ranks
    chunk, fit = (after - before).tolist(), before.tolist()
    slots = len(chunk[0]) // ranks
    contiguous = [e // slots for e in range(len(chunk[0]))]
    now = fitted = oracle = copy_fitted = copy_oracle = 0
    mean_sum, worst, layers, fit_routes = 0.0, (0.0, -1), 0, 0
    for layer, rows in enumerate(chunk):
        if not any(rows):
            continue
        layers += 1
        fit_routes = max(fit_routes, sum(fit[layer]))
        tiles = [math.ceil(r / TILE_ROWS) for r in rows]
        mean = sum(tiles) / ranks
        mean_sum += mean
        slowest = _slowest(tiles, contiguous, ranks)
        worst = max(worst, (slowest / mean, layer))
        now += slowest
        fitted += _slowest(tiles, balanced_placement(fit[layer], ranks), ranks)
        oracle += _slowest(tiles, balanced_placement(tiles, ranks), ranks)
        copy_fitted += replicated_slowest(rows=rows, fit=fit[layer], ranks=ranks, copies=1)
        copy_oracle += replicated_slowest(rows=rows, fit=tiles, ranks=ranks, copies=1)
    if not layers:
        return "DFLASH expert load: no routed prefill tokens recorded"
    return (
        f"DFLASH expert load ({layers} MoE layers, EP{ranks}, tiles of {TILE_ROWS} rows; "
        f"placement fitted on {fit_routes} earlier routes per layer): slowest/mean rank "
        f"now {now / mean_sum:.3f}, fitted {fitted / mean_sum:.3f}, oracle {oracle / mean_sum:.3f}; "
        f"worst layer {worst[0]:.2f} (layer {worst[1]}); slowest-rank tiles "
        f"{100 * (fitted / now - 1):+.1f}% fitted, {100 * (oracle / now - 1):+.1f}% oracle; one extra "
        f"copy per rank: {copy_fitted / mean_sum:.3f} fitted, {copy_oracle / mean_sum:.3f} oracle"
    )
