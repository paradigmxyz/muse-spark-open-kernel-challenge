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

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )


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


# From this many rows a replicated projection is row-sharded and all-gathered
# instead of run in full on every rank. It is the size at which the TP
# all-reduce of an [M, 8192] bf16 tensor already leaves the custom kernels.
ROW_SPLIT_MIN_TOKENS = 1025


def row_shard(x: torch.Tensor, rank: int, world_size: int) -> tuple[torch.Tensor, int]:
    """Rank ``rank``'s contiguous block of rows of ``x``, and the common block length."""
    rows = -(-x.shape[0] // world_size)
    lo = min(rank * rows, x.shape[0])
    return x[lo : lo + rows], rows


def gemm_rows_ag_supported(group, x: torch.Tensor) -> bool:
    return (
        group is not None
        and group.world_size > 1
        and x.is_cuda
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.shape[0] >= ROW_SPLIT_MIN_TOKENS
    )


def gemm_rows_ag(group, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` at prefill M, for an ``x`` that is identical on every TP rank.

    Each rank projects its ``M / world`` block of rows at full width and the
    blocks are all-gathered in rank order, which is row order, so nothing is
    transposed. The last blocks are zero-padded to the common length when M is
    not a multiple of the world size, and the padding is dropped.
    """
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    m = x.shape[0]
    shard, rows = row_shard(x, group.rank_in_group, group.world_size)
    local = bf16_gemm_dispatch(shard.contiguous(), weight, None)
    if local.shape[0] != rows:
        local = torch.nn.functional.pad(local, (0, 0, 0, rows - local.shape[0]))
    out = group.all_gather(local, dim=0)
    return out if out.shape[0] == m else out[:m]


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
