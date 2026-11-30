"""Lazy Muse peer buffers and gather stream for this process's TP group.

Callers own collective ordering and stream joins; allocating a view adds no sync.
The mutable _PEERS list retains the symmetric allocation and is never rebound.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.communication.nvlink_comm import all_gather_pull
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    _allocate_symmetric_memory,
)
from sglang.srt.runtime_context import get_parallel


def _row_share(x: torch.Tensor) -> torch.Tensor:
    """This TP rank's contiguous 1/world share of the rows of ``x``, as a view."""
    tp_group = get_parallel().tp_group
    rows = x.shape[0] // tp_group.world_size
    start = tp_group.rank_in_group * rows
    return x[start : start + rows]


@functools.lru_cache(maxsize=1)
def _gather_stream() -> torch.cuda.Stream:
    return torch.cuda.Stream()


@functools.lru_cache(maxsize=1)
def _o_weight_buf(size: int, device: torch.device) -> torch.Tensor:
    return torch.empty((size, size), dtype=torch.bfloat16, device=device)


@triton.jit
def _k_major_kernel(X, Y, R, SB, C: tl.constexpr, B: tl.constexpr):
    b = tl.program_id(0)
    t = tl.program_id(1) * B + tl.arange(0, B)
    k = tl.program_id(2) * B + tl.arange(0, B)
    x = tl.load(X + b * SB + t[:, None] * C + k[None, :], mask=t[:, None] < R)
    tl.store(Y + (b * C + k[:, None]) * R + t[None, :], tl.trans(x), mask=t[None, :] < R)


def _store_k_major(x: torch.Tensor, y: torch.Tensor) -> None:
    """``y[b, k, t] = x[b, t, k]``: a share's rows, one K column after another."""
    n, rows, c = x.shape
    grid = (n, triton.cdiv(rows, 64), triton.cdiv(c, 64))
    _k_major_kernel[grid](x, y, rows, x.stride(0), c, 64, num_warps=8)


# Three 32 MiB BF16 data regions plus barrier and normalization scratch.
# Oversized views fall back in the caller; capacity does not select a topology.
# Layout: unpool[E], barrier[8*world], O-input tail[E], attention[E], rstd[8192].
# _PEERS = (rank views, barrier multicast address, allocation owner), as a list.
_PEER_ELEMS = 2048 * 8192
_PEERS: list = []


def _peer_rows(shape) -> Optional[list]:
    """The ranks' copies of the block as ``shape`` rows, or None."""
    comm = getattr(get_parallel().tp_group, "ca_comm", None)
    if not _PEERS:
        # Collective: made in the ranks' first eager forward.
        if (
            not getattr(comm, "has_multicast", False)
            or not comm.pull_enabled
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        n = 3 * _PEER_ELEMS + 8 * comm.world_size + 8192
        block, mem = _allocate_symmetric_memory(2 * n, comm.device, comm.group)
        bufs = [mem.get_buffer(i, [n], torch.bfloat16) for i in range(comm.world_size)]
        _PEERS.extend([bufs, mem.multicast_ptr + 2 * _PEER_ELEMS, block])
    n = shape[0] * shape[1]
    return [b[:n].view(shape) for b in _PEERS[0]] if n <= _PEER_ELEMS else None


def _peer_barrier() -> None:
    """Publish each rank's rows before peers read them; caller orders the stream."""
    tp = get_parallel().tp_group
    r = tp.rank_in_group
    tail = _PEERS[0][r][_PEER_ELEMS:][: 8 * tp.world_size].view(-1, 8)
    all_gather_pull(tp.ca_comm.obj, tail[r : r + 1], tail, out_mc_ptr=_PEERS[1])
