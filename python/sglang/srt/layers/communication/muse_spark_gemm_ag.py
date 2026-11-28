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
    SMALL_PROJECTION_MAX_TOKENS,
    all_gather,
    projection_max_tokens,
)
from sglang.kernels.ops.gemm.muse_spark_wide_gemm import (
    wide_gemm,
    wide_gemm_ag,
    wide_gemm_ag_splits,
    wide_gemm_supported,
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
        rows = projection_max_tokens(comm.world_size, n, comm.device)
        # Only a bound past the small one needs bigger push slots: 1/world each.
        if rows > SMALL_PROJECTION_MAX_TOKENS:
            comm.reserve_push_capacity(rows * n * 2 // comm.world_size)


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor, push=False, prefetch=None, gather=False
) -> Optional[torch.Tensor]:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    x = x.contiguous()
    # push: the GEMM's epilogue multicast-stores its rows (and returns them all if ``gather``).
    if push and (splits := wide_gemm_ag_splits(x, w_slice)):
        return wide_gemm_ag(comm, x, w_slice, weight.shape[0], splits, gather, prefetch)
    if wide_gemm_supported(x, w_slice):
        return wide_gemm(x, w_slice)
    return bf16_gemm_dispatch(x, w_slice, None)


def gemm_ag(
    comm: CustomAllReduceV2,
    x: torch.Tensor,
    weight: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    prefetch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``x @ weight.T (+ b) (+ c)``; ``weight`` is the FULL replicated [N, K]."""
    fused = out is None and b is None and c is None
    local = gemm_local(comm, x, weight, fused, prefetch, gather=True)
    if fused and local.shape[1] == weight.shape[0]:  # gathered: no separate push
        return local
    if out is None:
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    return all_gather(comm, local, out, b, c)
