from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_WORLD = 8
MAX_TOP_K = 32


@cache_once
def _module() -> Module:
    return load_jit(
        "ipc_row_exchange", cuda_files=["distributed/ipc_row_exchange.cuh"],
        cuda_wrappers=[
            ("gather", "sglang::host::ipc_row_exchange::gather"), ("reduce", "sglang::host::ipc_row_exchange::reduce"),
            ("all_to_all", "sglang::host::ipc_row_exchange::all_to_all"),
            ("barrier", "sglang::host::ipc_row_exchange::barrier")])


def ipc_dispatch_rows(
    x: torch.Tensor, *, peer_out: torch.Tensor, peer_flags: torch.Tensor, counters: torch.Tensor, rank: int,
    rows_max: int, num_blocks: int, ids: Optional[torch.Tensor], dest: Optional[torch.Tensor],
    ranks_out: Optional[torch.Tensor], opened: Optional[torch.Tensor]) -> None:
    _module().gather(
        x.view(torch.uint8), ids, dest, peer_out, peer_flags, counters, ranks_out, opened, rank, rows_max, num_blocks)


def ipc_combine_rows(
    partial: torch.Tensor, *, peer_slots: torch.Tensor, peer_flags: torch.Tensor, counters: torch.Tensor,
    out: torch.Tensor, rank: int, rows_max: int, num_blocks: int, ids: Optional[torch.Tensor],
    dest: Optional[torch.Tensor], ranks: Optional[torch.Tensor], push: bool) -> None:
    _module().reduce(partial, ids, dest, peer_slots, peer_flags, counters, ranks, out, rank, rows_max, num_blocks, push)


def ipc_barrier(*, peer_flags: torch.Tensor, counters: torch.Tensor, rank: int) -> None:
    _module().barrier(peer_flags, counters, rank)


def ipc_all_to_all_rows(
    x: torch.Tensor, *, peer_out: torch.Tensor, peer_flags: torch.Tensor, counters: torch.Tensor, rank: int,
    rows_max: int, num_blocks: int, rows: int) -> None:
    _module().all_to_all(x.view(torch.uint8), peer_out, peer_flags, counters, rank, rows_max, num_blocks, rows)
