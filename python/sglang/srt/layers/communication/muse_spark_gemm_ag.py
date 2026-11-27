"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

At prefill-sized M, ``gemm_rows_ag`` splits the rows of ``x`` instead and
gathers with NCCL (the output is too large for the push workspace).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    all_gather,
    projection_reserve_tokens,
    rows_split_min_tokens,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator


def reserve_projection_workspace(
    comm: Optional[CustomAllReduceV2], *widths: int
) -> None:
    """Reserve shared push storage during model construction, before capture.

    Sized for the largest ``[M, N]`` gather any of the projection widths ``N``
    takes (``projection_reserve_tokens``), in one reservation. Keep the all-reduce
    thresholds and counter/launch geometry unchanged. The gather strides over
    its output using the existing counter capacity.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size in (4, 8)
    ):
        nbytes = max(
            (
                projection_reserve_tokens(comm.world_size, n, comm.device) * n * 2
                for n in widths
                if n in (4096, 8192)
            ),
            default=0,
        )
        if nbytes:
            comm.reserve_push_capacity(nbytes)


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


def gemm_rows_ag_supported(
    world_size: int, x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Whether ``gemm_rows_ag`` takes this projection (prefill-sized M)."""
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.shape[1] != x.shape[1]
    ):
        return False
    min_tokens = rows_split_min_tokens(world_size, weight.shape[0], x.device)
    return min_tokens is not None and x.shape[0] >= min_tokens


def gemm_rows_ag(
    tp_group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` for an ``x`` identical on every TP rank, at large M.

    Each rank multiplies its contiguous ``ceil(M / world)`` block of rows by the
    full replicated weight (1/world of the FLOPs) and one NCCL all-gather writes
    the blocks in rank order, which is row order, straight into the output.
    Every element is still one full-K dot product accumulated in FP32 and
    rounded to BF16 once; the gather only moves values.

    The block is computed in its slot of the output and gathered in place, so
    the only allocation is the ``[M, N]`` output a replicated GEMM makes: a
    separate block buffer, allocated first, fragments the prefill graph pool.
    """
    world, rank = tp_group.world_size, tp_group.rank_in_group
    m, n = x.shape[0], weight.shape[0]
    rows = -(-m // world)
    start, end = min(rank * rows, m), min((rank + 1) * rows, m)
    out = torch.empty(rows * world, n, dtype=x.dtype, device=x.device)
    local = out[rank * rows : (rank + 1) * rows]
    if end > start:
        # torch.mm is the call F.linear makes (the SM90 bf16 dispatch at these
        # M), with the output placed in the slot.
        torch.mm(x[start:end], weight.t(), out=local[: end - start])
    if end - start < rows:
        # World does not divide M: the last blocks are short; zero, then drop.
        local[end - start :].zero_()
    tp_group.all_gather_into_tensor(out, local)
    return out[:m]
