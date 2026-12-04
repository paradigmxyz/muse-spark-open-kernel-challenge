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
    gather_widths,
    gemm_ag_supported,
    has_multicast_plane,
)
from sglang.srt.utils import is_sm90_supported

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator

_VEC = 8


def reserve_projection_workspace(comm: Optional[CustomAllReduceV2], n: int) -> None:
    """Reserve shared push storage during model construction, before capture.

    Keep the all-reduce thresholds and counter/launch geometry unchanged.
    The gather strides over its output using the existing counter capacity.
    """
    if has_multicast_plane(comm) and comm.world_size in (4, 8) and n in gather_widths():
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


def _output_shard_supported(
    comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    return (
        is_sm90_supported()
        and has_multicast_plane(comm)
        and x.dim() == 2
        and x.shape[0] >= 1
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.shape[0] % (comm.world_size * _VEC) == 0
    )


def replicated_linear_output_shard(
    x: torch.Tensor,
    weight: torch.Tensor,
    group: GroupCoordinator,
    *,
    return_rank_major_above_512: bool = False,
) -> tuple[torch.Tensor, bool]:
    """``x @ weight.T`` for a replicated ``x``, each rank computing ``N / world`` columns.

    Returns ``(output, is_rank_major)``. ``output`` is ``[T, N]``, or ``[world, T,
    N / world]`` when ``is_rank_major``, which only ``return_rank_major_above_512``
    with more than ``MAX_TOKENS`` rows produces. All ranks must call with the same
    ``T``. Off Hopper, without a multicast plane, or at up to ``MAX_TOKENS`` rows the
    push plane cannot hold, this is the unsharded GEMM.
    """
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    comm = group.ca_comm
    if not _output_shard_supported(comm, x, weight):
        return bf16_gemm_dispatch(x, weight, None), False
    if gemm_ag_supported(comm, x, weight):
        return gemm_ag(comm, x, weight), False
    num_tokens = x.shape[0]
    if num_tokens <= MAX_TOKENS:
        # The push plane was not reserved for this width; an NCCL gather costs more here.
        return bf16_gemm_dispatch(x, weight, None), False
    local = gemm_local(comm, x, weight)
    if not return_rank_major_above_512:
        return group.all_gather(local, dim=-1), False
    gathered = local.new_empty(comm.world_size * num_tokens, local.shape[1])
    group.all_gather_into_tensor(gathered, local)
    return gathered.view(comm.world_size, num_tokens, local.shape[1]), True
