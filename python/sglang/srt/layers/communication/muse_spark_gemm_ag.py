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
    _VEC,
    MAX_TOKENS,
    all_gather,
)
from sglang.srt.layers.quantization.cublaslt_column_slice import column_slice_linear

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


def multicast_all_gather_supported(
    comm: Optional[CustomAllReduceV2], num_tokens: int, n: int
) -> bool:
    """Whether ``all_gather`` can assemble a ``[num_tokens, n]`` output."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    return (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size >= 2
        and 1 <= num_tokens <= MAX_TOKENS
        and n % (comm.world_size * _VEC) == 0
        and num_tokens * n * 2 <= comm.max_push_size
        and comm.config.num_push_blocks >= 2
    )


def sliced_projection_gather(
    tp_group: GroupCoordinator, num_tokens: int, n: int
) -> Optional[str]:
    """``sliced_projection``'s gather: multicast if it fits, NCCL for large M, else None."""
    if multicast_all_gather_supported(tp_group.ca_comm, num_tokens, n):
        return "multicast"
    # Above the multicast gather's capacity; NCCL from 1024 tokens on.
    if num_tokens >= 1024 and n % tp_group.world_size == 0:
        return "nccl"
    return None


def sliced_projection(
    tp_group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor, gather: str
) -> torch.Tensor:
    """``F.linear(x, weight)`` bit for bit from ``N / world`` columns per rank; ``x`` alike
    on every rank, at a token count all verified (``verified_column_slice_tokens``)."""
    world, rank = tp_group.world_size, tp_group.rank_in_group
    n_local = weight.shape[0] // world
    local = column_slice_linear(x, weight, rank * n_local, n_local)
    if gather == "multicast":
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
        return all_gather(tp_group.ca_comm, local, out)
    return tp_group.all_gather(local, dim=-1)


def gathered_projection(
    tp_group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """``x @ weight.T`` as gathered skinny-GEMM row blocks, or None (by shape: alike on all ranks)."""
    from sglang.kernels.ops.gemm.hopper_skinny_gemm import skinny_gemm
    from sglang.srt.layers.quantization.unquant import skinny_gemm_supported

    world, n = tp_group.world_size, weight.shape[0]
    w = weight[tp_group.rank_in_group * (n // world) :][: n // world]
    if not (
        world > 1
        and n % world == 0
        and skinny_gemm_supported(x, w)
        and multicast_all_gather_supported(tp_group.ca_comm, x.shape[0], n)
    ):
        return None
    out = torch.empty(x.shape[0], n, dtype=x.dtype, device=x.device)
    return all_gather(tp_group.ca_comm, skinny_gemm(x, w), out)
