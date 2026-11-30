"""Row-sliced replicated projections for large Muse Spark prefill batches.

The pre-expert (pooler) and post-expert (unpooler) projections are replicated
``nn.Linear`` layers whose input is identical on every TP rank, so under plain
TP every rank repeats the same ``[M, N]`` GEMM. For a large ``M`` each rank can
instead compute only its own ``M / world`` token rows and all-gather the rows:

- pooler: ``out = all_gather(x[rank rows] @ W.T)``
- unpooler: the expert-output all-reduce becomes a reduce-scatter (each rank
  receives its rows of the sum), the GEMM runs on those rows, and the result is
  all-gathered. An all-reduce is a reduce-scatter plus an all-gather, so only
  the wider gather is added.

The collectives are passed in (``GroupCoordinator.all_gather_into_tensor`` /
``reduce_scatter_tensor``): both split along dim 0 in rank order, which is the
token dim here, and both are CUDA-graph capturable through NCCL.
"""
from __future__ import annotations
from typing import Callable
import torch
Gemm = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
Collective = Callable[[torch.Tensor, torch.Tensor], object]
def row_sliced_supported(num_tokens: int, world_size: int, min_tokens: int) -> bool:
    """Static, rank-independent predicate: every TP rank must agree on it."""
    return (
        min_tokens > 0
        and world_size > 1
        and num_tokens >= min_tokens
        and num_tokens % world_size == 0
    )
def gemm_rows_all_gather(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    gemm: Gemm,
    all_gather_into_tensor: Collective,
) -> torch.Tensor:
    """``x @ weight.T`` for a replicated ``x``: this rank computes its rows."""
    rows = x.shape[0] // world_size
    local = gemm(x.narrow(0, rank * rows, rows).contiguous(), weight)
    out = local.new_empty((x.shape[0], weight.shape[0]))
    all_gather_into_tensor(out, local.contiguous())
    return out
def reduce_scatter_gemm_rows_all_gather(
    partial: torch.Tensor,
    weight: torch.Tensor,
    *,
    world_size: int,
    gemm: Gemm,
    reduce_scatter_tensor: Collective,
    all_gather_into_tensor: Collective,
) -> torch.Tensor:
    """``sum_over_ranks(partial) @ weight.T`` without a replicated GEMM."""
    partial = partial.contiguous()
    rows = partial.shape[0] // world_size
    reduced = partial.new_empty((rows, partial.shape[1]))
    reduce_scatter_tensor(reduced, partial)
    local = gemm(reduced, weight)
    out = local.new_empty((partial.shape[0], weight.shape[0]))
    all_gather_into_tensor(out, local.contiguous())
    return out
