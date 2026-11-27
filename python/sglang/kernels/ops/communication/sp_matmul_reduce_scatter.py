"""A GEMM whose row-parallel reduction travels while the GEMM is still running.

``all_reduce(x @ weight.T)`` kept for one rank's rows (sequence-parallel
prefill) is, with a known fold order, a reduce-scatter: every rank sends each
peer its version of that peer's rows and adds the versions of its own
(:mod:`sglang.kernels.ops.communication.sp_exact_reduce_scatter`). The rows a
peer needs are a contiguous block of the product, so the GEMM is computed one
destination at a time, the peers' blocks first, and each block is on the wire
while the next is computed; in every step each rank receives from exactly one
peer. The sums are the all-reduce's bit for bit provided the GEMM returns the
same bits for a block of rows as for all rows, which the caller answers for
(:func:`supports_matmul_exact_reduce_scatter` is the static part).

The landing buffer and its copy stream are the exact reduce-scatter's
(``sglang.srt.layers.communication.sp_reduce_scatter_workspace``); pass its
getter as ``workspace``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.sp_exact_reduce_scatter import fold_rows
from sglang.kernels.ops.communication.sp_reduce_order import ReduceOrder

if TYPE_CHECKING:
    from sglang.srt.layers.communication.sp_reduce_scatter_workspace import (
        SPReduceScatterWorkspace,
    )


def supports_matmul_exact_reduce_scatter(weight: torch.Tensor) -> bool:
    """What :func:`matmul_exact_reduce_scatter` can serve: one bf16 GEMM."""
    return (
        weight.is_cuda
        and weight.ndim == 2
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
    )


def _check(status, what: str) -> None:
    import cuda.bindings.driver as cuda

    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"SP GEMM reduce-scatter: {what} failed: {status}")


def matmul_exact_reduce_scatter(
    x: torch.Tensor,
    weight: torch.Tensor,
    group,
    order: ReduceOrder,
    *,
    workspace: Callable[..., SPReduceScatterWorkspace],
) -> torch.Tensor:
    """``all_reduce(x @ weight.T)[rank * rows : (rank + 1) * rows]`` for ``x``
    ``[world * rows, K]`` and ``weight`` ``[N, K]`` bf16, given the all-reduce's
    ``order`` for ``[world * rows, N]``."""
    import cuda.bindings.driver as cuda

    world, rank = dist.get_world_size(group), dist.get_rank(group)
    rows, n = x.shape[0] // world, weight.shape[0]
    if (
        x.ndim != 2
        or x.dtype != weight.dtype
        or x.shape[0] % world
        or x.shape[0] * n != order.num_elements
        or not supports_matmul_exact_reduce_scatter(weight)
    ):
        raise ValueError("matmul_exact_reduce_scatter: x / weight / order mismatch")
    ws = workspace(group, rows, n, x.dtype, x.device)
    main = torch.cuda.current_stream()
    weight_t = weight.t()
    product = x.new_empty((world * rows, n))
    size = rows * n * x.element_size()
    ws.handle.barrier(channel=0)
    stream = cuda.CUstream(ws.copy_stream.cuda_stream)
    for step in range(1, world):
        peer = (rank + step) % world
        block = slice(peer * rows, (peer + 1) * rows)
        torch.mm(x[block], weight_t, out=product[block])
        ws.copy_stream.wait_stream(main)
        (status,) = cuda.cuMemcpyDtoDAsync(
            ws.handle.buffer_ptrs[peer] + rank * ws.plane_bytes,
            product.data_ptr() + peer * size,
            size,
            stream,
        )
        _check(status, "peer copy")
    torch.mm(
        x[rank * rows : (rank + 1) * rows], weight_t, out=ws.planes[rank, :rows]
    )
    main.wait_stream(ws.copy_stream)
    ws.handle.barrier(channel=0)
    return fold_rows(order, ws.planes, rank * rows, rows, x.new_empty((rows, n)))
