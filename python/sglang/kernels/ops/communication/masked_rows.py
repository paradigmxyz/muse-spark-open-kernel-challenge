"""Rows of a sequence-parallel shard, sent only to the ranks that need them (see the kernel file)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_masked_rows_module() -> Module:
    return load_jit(
        "masked_rows",
        cuda_files=["distributed/masked_rows.cuh"],
        cuda_wrappers=[
            ("need", "masked_rows_need"),
            ("push", "masked_rows_push"),
            ("pull", "masked_rows_pull"),
            ("route", "masked_rows_route"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def warm_up() -> None:
    """Compile (or load) the kernel module, e.g. before a CUDA graph capture."""
    _jit_masked_rows_module()


def need_rows(
    ids: torch.Tensor,  # [rows, topk] int32 routed expert ids
    placement: torch.Tensor,  # [experts, replicas] int64 physical slot of an id, or empty: the id is the slot
    placement_stride: int,  # elements from one placement row to the next
    need: torch.Tensor,  # [rows] uint8, out
    per_rank: int,
    world: int,
    rank: int,
) -> None:
    """need[row] bit k: the rank at ring position k (rank + 1 + k) holds an expert of the row."""
    _jit_masked_rows_module()["need"](ids, placement, placement_stride, need, per_rank, world, rank)


def push_rows(
    local: torch.Tensor,  # [rows, width] bfloat16, this rank's shard
    need: torch.Tensor,  # [rows] uint8
    buffers: torch.Tensor,  # [world] int64 on the host: the ranks' symmetric buffers in this process
    rank: int,
    blocks: int,
    threads: int,
) -> None:
    """Store every row into rows [rank * rows, ...) of the buffers of the ranks that need it."""
    _jit_masked_rows_module()["push"](local, need, buffers, rank, blocks, threads)


def pull_rows(
    out: torch.Tensor,  # [rows, width] bfloat16, out: this rank's shard of the reduced partials
    need: torch.Tensor,  # [rows] uint8
    buffers: torch.Tensor,  # [world] int64 on the host: the ranks' symmetric buffers in this process
    rank: int,
    valid: int,  # rows of the shard that are rows of the sequence; the rest come out zero
    blocks: int,
    threads: int,
) -> None:
    """Add, as NCCL's reduce-scatter does, the partials of the ranks that hold an expert of each row."""
    _jit_masked_rows_module()["pull"](out, need, buffers, rank, valid, blocks, threads)


def push_routing(
    scores: torch.Tensor,  # [rows, topk] float32
    ids: torch.Tensor,  # [rows, topk] int32
    buffers: torch.Tensor,  # [world] int64 on the host: the ranks' symmetric buffers in this process
    rank: int,
    capacity: int,  # rows a buffer holds
    row_bytes: int,  # bytes of one of its gathered rows
    blocks: int,
    threads: int,
) -> None:
    """Store the scores and ids of every row into rows [rank * rows, ...) of every rank's routing."""
    _jit_masked_rows_module()["route"](scores, ids, buffers, rank, capacity, row_bytes, blocks, threads)
