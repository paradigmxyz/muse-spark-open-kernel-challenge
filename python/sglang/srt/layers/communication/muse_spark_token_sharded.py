"""Token-sharded residual stream for large Muse Spark prefill batches (plain TP).

Rank ``r`` keeps rows ``[r * T / world, (r + 1) * T / world)`` of the residual
stream, so the norm boundaries, router, pooler and unpooler run on ``T / world``
rows instead of repeating the same ``T`` rows on every rank. Attention and the
experts need every token: their input is all-gathered and their per-rank
partial output is reduce-scattered, which together move the bytes of the
all-reduce they replace.

The collectives are passed in (``GroupCoordinator.all_gather_into_tensor`` /
``reduce_scatter_tensor``): both split dim 0 in rank order and are CUDA-graph
capturable through NCCL.
"""
from __future__ import annotations
from typing import Callable
import torch
Collective = Callable[[torch.Tensor, torch.Tensor], object]
def own_rows(x: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    """This rank's token rows of a tensor that is identical on every rank."""
    rows = x.shape[0] // world_size
    return x.narrow(0, rank * rows, rows)
def gather_rows(
    local: torch.Tensor, world_size: int, all_gather_into_tensor: Collective
) -> torch.Tensor:
    """All ranks' row shards, concatenated in rank order."""
    local = local.contiguous()
    out = local.new_empty((local.shape[0] * world_size, *local.shape[1:]))
    all_gather_into_tensor(out, local)
    return out
def reduce_scatter_rows(
    partial: torch.Tensor, world_size: int, reduce_scatter_tensor: Collective
) -> torch.Tensor:
    """This rank's rows of the sum of every rank's ``partial``."""
    partial = partial.contiguous()
    out = partial.new_empty((partial.shape[0] // world_size, *partial.shape[1:]))
    reduce_scatter_tensor(out, partial)
    return out
def sharded_moe(
    x: torch.Tensor,
    *,
    world_size: int,
    pool: Callable[[torch.Tensor], torch.Tensor],
    router_logits: Callable[[torch.Tensor], torch.Tensor],
    experts: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    unpool: Callable[[torch.Tensor], torch.Tensor],
    all_gather_into_tensor: Collective,
    reduce_scatter_tensor: Collective,
) -> torch.Tensor:
    """MoE block on this rank's rows: only the experts see every token."""
    pooled = pool(x)
    logits = router_logits(x)
    expert_input = gather_rows(pooled, world_size, all_gather_into_tensor)
    logits = gather_rows(logits, world_size, all_gather_into_tensor)
    partial = experts(expert_input, logits)
    return unpool(reduce_scatter_rows(partial, world_size, reduce_scatter_tensor))
