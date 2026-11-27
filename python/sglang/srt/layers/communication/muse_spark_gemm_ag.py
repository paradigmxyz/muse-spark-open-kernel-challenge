"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

At prefill M (above ``MAX_TOKENS``), ``gemm_token_split`` splits the rows of
``x`` across the ranks instead and all-gathers the output rows.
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


def gemm_token_split_supported(
    group: Optional[GroupCoordinator], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Whether ``gemm_token_split`` should replace a replicated projection.

    Above ``MAX_TOKENS`` (prefill) the replicated GEMM is compute bound, so
    every rank repeating it wastes ``world - 1`` of the math; past the push
    workspace the column-parallel gather above no longer applies either.
    """
    return (
        group is not None
        and group.world_size > 1
        and torch.version.hip is None
        and x.is_cuda
        and x.dim() == 2
        and x.shape[0] > MAX_TOKENS
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and weight.shape[1] == x.shape[1]
    )


def gemm_token_split(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` for an ``x`` that is identical on every rank of ``group``.

    Each rank multiplies its contiguous block of ``ceil(M / world)`` rows by the
    FULL replicated weight, then one all-gather assembles the rows everywhere.
    """
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    world = group.world_size
    m = x.shape[0]
    rows = -(-m // world)
    start = min(group.rank_in_group * rows, m)
    end = min(start + rows, m)
    local = bf16_gemm_dispatch(x[start:end].contiguous(), weight, None)
    if end - start < rows:
        # Only the last ranks of an uneven split; the padding rows are dropped.
        local = torch.nn.functional.pad(local, (0, 0, 0, rows - (end - start)))
    out = torch.empty(rows * world, weight.shape[0], dtype=x.dtype, device=x.device)
    group.all_gather_into_tensor(out, local)
    return out[:m]
