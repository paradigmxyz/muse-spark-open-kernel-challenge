"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

Above the push workspace's ``MAX_TOKENS``, ``gemm_rows_ag`` and
``reduce_scatter_gemm_rows_ag`` split the same projection by token rows instead:
each rank multiplies ``ceil(M / world)`` rows by the full weight and one group
all-gather joins the blocks, so the GEMM work is split ``world`` ways.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator


def reserve_projection_workspace(comm: Optional[CustomAllReduceV2], n: int) -> None:
    """Reserve shared push storage during model construction, before capture.

    Keep the all-reduce thresholds and counter/launch geometry unchanged.
    The gather strides over its output using the existing counter capacity.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size in (4, 8)
        and n in (4096, 8192)
    ):
        comm.reserve_push_capacity(MAX_TOKENS * n * 2)


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    return bf16_gemm_dispatch(x.contiguous(), w_slice, None)


def gemm_ag(
    comm: CustomAllReduceV2,
    x: torch.Tensor,
    weight: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``x @ weight.T (+ b) (+ c)``; ``weight`` is the FULL replicated [N, K]."""
    local = gemm_local(comm, x, weight)
    if out is None:
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    return all_gather(comm, local, out, b, c)


def gemm_rows_ag(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` for an ``x`` identical on every rank; ``weight`` is the
    full replicated [N, K]. This rank multiplies one block of rows."""
    rows = -(-x.shape[0] // group.world_size)
    local = _gemm_row_block(x, weight, group.rank_in_group * rows, rows)
    return _all_gather_rows(group, local, x.shape[0])


def reduce_scatter_gemm_rows_ag(
    group: GroupCoordinator, partial: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``all_reduce(partial) @ weight.T``: a reduce-scatter of row blocks stands
    in for the all-reduce, and this rank multiplies its reduced block."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    m, k = partial.shape
    rows = -(-m // group.world_size)
    if rows * group.world_size != m:
        padded = partial.new_zeros((rows * group.world_size, k))
        padded[:m].copy_(partial)
        partial = padded
    reduced = partial.new_empty((rows, k))
    group.reduce_scatter_tensor(reduced, partial.contiguous())
    return _all_gather_rows(group, bf16_gemm_dispatch(reduced, weight, None), m)


def _gemm_row_block(
    x: torch.Tensor, weight: torch.Tensor, start: int, rows: int
) -> torch.Tensor:
    """Rows ``[start, start + rows)`` of ``x @ weight.T``; rows past M are zero."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    start = min(start, x.shape[0])
    end = min(start + rows, x.shape[0])
    if end - start == rows:
        return bf16_gemm_dispatch(x[start:end].contiguous(), weight, None)
    local = x.new_zeros((rows, weight.shape[0]))
    if end > start:
        local[: end - start].copy_(
            bf16_gemm_dispatch(x[start:end].contiguous(), weight, None)
        )
    return local


def _all_gather_rows(
    group: GroupCoordinator, local: torch.Tensor, num_rows: int
) -> torch.Tensor:
    out = local.new_empty((local.shape[0] * group.world_size, local.shape[1]))
    group.all_gather_into_tensor(out, local)
    return out[:num_rows]
