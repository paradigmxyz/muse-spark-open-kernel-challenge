"""Row-sharded evaluation of row-wise work every rank of a TP group would repeat."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Callable, Optional

import torch
import torch.nn.functional as F

from sglang.srt.utils.common import ceil_div, get_device_capability, is_cuda

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

TOKEN_SHARDED_ROWS_MIN_TOKENS = 2048


@functools.lru_cache(maxsize=1)
def _token_sharded_rows_arch_supported() -> bool:
    return is_cuda() and get_device_capability()[0] == 9


def use_token_sharded_rows(
    num_tokens: int, world_size: int, min_tokens: int = TOKEN_SHARDED_ROWS_MIN_TOKENS
) -> bool:
    return (
        world_size > 1
        and num_tokens >= min_tokens
        and _token_sharded_rows_arch_supported()
    )


def token_sharded_rows(
    x: torch.Tensor,
    fn: Callable[[torch.Tensor], torch.Tensor],
    tp_group: GroupCoordinator,
) -> torch.Tensor:
    return gather_rows(fn(shard_rows(x, tp_group)), x.shape[0], tp_group)


def shard_row_bounds(num_tokens: int, tp_group: GroupCoordinator) -> tuple[int, int]:
    """(first row, row count) of this rank's block of a ``num_tokens``-row tensor."""
    rows = ceil_div(num_tokens, tp_group.world_size)
    return min(tp_group.rank_in_group * rows, num_tokens), rows


def shard_rows(x: torch.Tensor, tp_group: GroupCoordinator) -> torch.Tensor:
    start, rows = shard_row_bounds(x.shape[0], tp_group)
    local = x[start : start + rows]
    if local.shape[0] < rows:
        local = F.pad(local, (0, 0, 0, rows - local.shape[0]))
    return local


def gather_rows(
    local: torch.Tensor, num_tokens: Optional[int], tp_group: GroupCoordinator
) -> torch.Tensor:
    full = tp_group.all_gather(local.contiguous(), dim=0)
    return full if num_tokens is None else full[:num_tokens]


def join_column_blocks(slots: torch.Tensor) -> torch.Tensor:
    """[n, rows, c] -> [rows, n * c], slot j's columns at j * c (the gathered weight's input order)."""
    return slots.transpose(0, 1).reshape(slots.shape[1], -1)


def reduce_scatter_rows(x: torch.Tensor, tp_group: GroupCoordinator) -> torch.Tensor:
    ca = tp_group.ca_comm
    if ca is not None and not ca.disabled and ca.should_custom_ar(x):
        return shard_rows(tp_group.all_reduce(x), tp_group)
    world_size = tp_group.world_size
    rows = ceil_div(x.shape[0], world_size)
    if rows * world_size != x.shape[0]:
        x = F.pad(x, (0, 0, 0, rows * world_size - x.shape[0]))
    out = x.new_empty((rows, *x.shape[1:]))
    tp_group.reduce_scatter_tensor(out, x.contiguous())
    return out
