"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    SMALL_PROJECTION_MAX_TOKENS,
    all_gather,
    gemm_ag_supported,
    projection_max_tokens,
)
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator


# Minimum row count to amortize the gather on Hopper TP8.
ROW_SPLIT_MIN_TOKENS = 1024


def row_split_enabled(world_size: int, device: Optional[torch.device] = None) -> bool:
    """Check whether row-sharded projections are enabled for this TP group."""
    return (
        world_size == 8
        and torch.cuda.get_device_capability(device) == (9, 0)
        and envs.SGLANG_ENABLE_MUSE_SPARK_SM90_ROW_SPLIT.get()
    )


def projection_gather_enabled(
    world_size: int, n: int, device: Optional[torch.device] = None
) -> bool:
    """Check whether this projection can gather above the default row limit."""
    return projection_max_tokens(world_size, n, device) > SMALL_PROJECTION_MAX_TOKENS


def reserve_projection_workspace(
    comm: Optional[CustomAllReduceV2], *widths: int
) -> None:
    """Reserve shared push storage during model construction, before capture.

    Keep the all-reduce thresholds and counter/launch geometry unchanged.
    The gather strides over its output using the existing counter capacity.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
    ):
        return
    # Reserve the largest slot once because each growth reallocates storage.
    nbytes = max(
        (
            projection_max_tokens(comm.world_size, n, comm.device) * n * 2
            for n in widths
            if projection_gather_enabled(comm.world_size, n, comm.device)
        ),
        default=0,
    )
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


def split_gemm_all_gather(
    tp_group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Project replicated inputs and weights by gathering TP output columns."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    comm = tp_group.ca_comm
    # This projection can use the full push slot beyond the usual row limit.
    if gemm_ag_supported(comm, x, weight, max_tokens=MAX_TOKENS):
        return gemm_ag(comm, x, weight)
    world, rank = tp_group.world_size, tp_group.rank_in_group
    n_local = weight.shape[0] // world
    w_slice = weight[rank * n_local : (rank + 1) * n_local]
    local = bf16_gemm_dispatch(x.contiguous(), w_slice, None)
    return tp_group.all_gather(local, dim=-1)


def row_split_gemm_all_gather(
    tp_group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Project replicated inputs and weights by gathering TP token rows."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    m = x.shape[0]
    rows = -(-m // tp_group.world_size)
    start = min(tp_group.rank_in_group * rows, m)
    stop = min(start + rows, m)
    local = bf16_gemm_dispatch(x[start:stop].contiguous(), weight, None)
    if stop - start < rows:
        local = F.pad(local, (0, 0, 0, rows - (stop - start)))
    return tp_group.all_gather(local, dim=0)[:m]
