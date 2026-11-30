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
    all_gather,
    projection_max_tokens,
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
        comm.reserve_push_capacity(
            projection_max_tokens(comm.world_size, n, comm.device) * n * 2
        )


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    return bf16_gemm_dispatch(x.contiguous(), w_slice, None)


# Prefill-sized M from which a replicated projection is row-split across TP
# ranks; above any decode or verify batch. Picked without a sweep.
ROW_SPLIT_MIN_TOKENS = 512


def row_split_supported(world_size: int, x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        world_size > 1
        and x.dim() == 2
        and x.shape[0] >= ROW_SPLIT_MIN_TOKENS
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.shape[1] == x.shape[1]
    )


def gemm_row_split(group, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` for an ``x`` held by every TP rank in ``group``.

    Each rank multiplies its block of ``ceil(M / world)`` rows by the full
    weight, then one all-gather along M rebuilds the result on every rank:
    1 / world of the FLOPs of the replicated GEMM, for a gather of the output.
    """
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    world_size = group.world_size
    m, n = x.shape[0], weight.shape[0]
    rows = -(-m // world_size)
    start = min(group.rank_in_group * rows, m)
    end = min(start + rows, m)
    local = bf16_gemm_dispatch(x[start:end], weight, None)
    if end - start < rows:
        # Only the last ranks run short; the gather needs equal blocks.
        padded = local.new_empty(rows, n)
        padded[: end - start].copy_(local)
        local = padded
    out = torch.empty(rows * world_size, n, dtype=x.dtype, device=x.device)
    group.all_gather_into_tensor(out, local.contiguous())
    return out[:m]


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
