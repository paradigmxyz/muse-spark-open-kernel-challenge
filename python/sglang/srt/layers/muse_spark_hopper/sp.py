"""Collective helpers: the experts under stock's LayerNorm SP, whose dispatcher needs Blackwell (here all ranks' rows
are gathered, run on this rank's experts and reduce-scattered: stock's TP sums in another order), and row_split_linear.
"""

from __future__ import annotations

from typing import Any, Callable

import torch


def experts(
    run: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    scores: torch.Tensor,
    ids: torch.Tensor,
    group: Any,
) -> torch.Tensor:
    """This rank's R rows of x, scores and ids (T padded to n R) -> its rows of the experts' output summed over the
    ranks; run() gives this rank's experts' share for every rank's rows."""
    n = group.world_size
    x = x.contiguous()
    # the routing as one int32 buffer [R, 2k] (ids, then the FP32 scores' bits), so it takes one gather
    meta = torch.cat(
        (ids.to(torch.int32), scores.float().contiguous().view(torch.int32)), dim=1
    )
    all_x = torch.empty((x.shape[0] * n, x.shape[1]), dtype=x.dtype, device=x.device)
    all_meta = torch.empty(
        (meta.shape[0] * n, meta.shape[1]), dtype=torch.int32, device=x.device
    )
    group.all_gather_into_tensor(all_x, x)
    group.all_gather_into_tensor(all_meta, meta)
    k = ids.shape[1]
    all_ids = all_meta[:, :k].contiguous().to(ids.dtype)
    all_scores = all_meta[:, k:].contiguous().view(torch.float32).to(scores.dtype)
    out = run(all_x, all_scores, all_ids)
    mine = torch.empty((x.shape[0], out.shape[1]), dtype=out.dtype, device=out.device)
    group.reduce_scatter_tensor(mine, out.contiguous())
    return mine


def row_split_linear(x: torch.Tensor, weight: torch.Tensor, group: Any) -> torch.Tensor:
    """x [T, K] (the same on every rank) @ weight.T [N, K] -> [T, N] on every rank: each rank computes its
    ceil(T / n) rows, then an all-gather."""
    n, r = group.world_size, group.rank_in_group
    tokens = x.shape[0]
    rows = -(-tokens // n)
    lo, hi = min(tokens, r * rows), min(tokens, (r + 1) * rows)
    local = torch.empty((rows, weight.shape[0]), dtype=x.dtype, device=x.device)
    if hi > lo:
        torch.mm(x[lo:hi], weight.t(), out=local[: hi - lo])
    if hi - lo < rows:
        local[hi - lo :].zero_()
    full = torch.empty((rows * n, weight.shape[0]), dtype=x.dtype, device=x.device)
    group.all_gather_into_tensor(full, local)
    return full[:tokens]
