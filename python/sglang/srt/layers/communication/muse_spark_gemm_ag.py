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

import logging

from sglang.kernels.ops.communication import muse_spark_all_gather as _ag
from sglang.kernels.ops.gemm.muse_skinny_bf16_gemm import (
    prepare_skinny_gemm,
    skinny_gemm,
    skinny_gemm_supported,
)
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    all_gather,
    projection_max_tokens,
)

logger = logging.getLogger(__name__)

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
            projection_max_tokens(comm.world_size, n, comm.device, deferred_gather=True)
            * n
            * 2
        )


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    x = x.contiguous()
    if (
        x.shape[0] <= _ag.SKINNY_SLICE_MAX_TOKENS
        and (n_local, weight.shape[1]) in _ag._SKINNY_SLICES
        and skinny_gemm_supported(x, w_slice)
    ):
        return skinny_gemm(x, w_slice)
    return bf16_gemm_dispatch(x, w_slice, None)


def prepare_skinny_slice(
    comm: Optional[CustomAllReduceV2], weight: torch.Tensor
) -> Optional[tuple[int, int]]:
    """JIT-build the skinny kernel for this rank's slice GEMM of ``weight``; returns the"""

    if comm is None:
        return None
    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    if not skinny_gemm_supported(w_slice[:1], w_slice):
        return None
    prepare_skinny_gemm(w_slice)
    return (n_local, weight.shape[1])


def gemm_ag(
    comm: CustomAllReduceV2,
    x: torch.Tensor,
    weight: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    norm: Optional[tuple] = None,
) -> torch.Tensor:
    """``x @ weight.T (+ b) (+ c)``; ``weight`` is the FULL replicated [N, K]. With ``norm``"""
    local = gemm_local(comm, x, weight)
    if out is None:
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    if norm is not None:
        return _ag.all_gather_norm(comm, local, out, norm[0], norm[1])
    return all_gather(comm, local, out, b, c)
