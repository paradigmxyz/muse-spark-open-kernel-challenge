"""Reduce-scatter over symmetric memory: a push into the owners' staging slots,
then an FP32 sum of the slots in rank order with one BF16 rounding.
The symmetric staging and its barriers are the caller's
(``srt/layers/communication/push_reduce_scatter.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def jit_module(world_size: int) -> Module:
    args = make_cpp_args(world_size)
    return load_jit(
        "push_reduce_scatter",
        *args,
        cuda_files=["distributed/push_reduce_scatter.cuh"],
        cuda_wrappers=[
            ("fold", f"push_reduce_scatter_fold<{args}>"),
            ("push", f"push_reduce_scatter_push<{args}>"),
        ],
    )


def push_reduce_scatter_push(
    x: torch.Tensor,
    stage_ptrs_dev: int,
    per_rank: int,
    rank: int,
    world_size: int,
    num_blocks: int = 0,
) -> None:
    """Store owner d's range ``[d * per_rank, (d + 1) * per_rank)`` of ``x`` (clipped)
    into slot ``rank`` of d's staging (``world_size`` slots of ``per_rank``);
    ``stage_ptrs_dev``: the ranks' staging bases (``buffer_ptrs_dev``)."""
    jit_module(world_size).push(x, stage_ptrs_dev, per_rank, rank, num_blocks)


def push_reduce_scatter_fold(
    out: torch.Tensor,
    stage: torch.Tensor,
    per_rank: int,
    world_size: int,
    num_blocks: int = 0,
    flags: int = 0,
    width: int = 0,
) -> torch.Tensor:
    """The first ``out.numel()`` elements of this rank's owner range, summed over
    the staging slots in rank order in FP32; every rank's push of this message
    must have landed in ``stage``. ``flags`` (device address, 0 for none): one byte
    per (source, row of ``width`` elements), 0 where that source stored no row; it
    must hold a byte for every valid row of every source in this call."""
    jit_module(world_size).fold(out, stage, per_rank, num_blocks, flags, width // 8)
    return out
