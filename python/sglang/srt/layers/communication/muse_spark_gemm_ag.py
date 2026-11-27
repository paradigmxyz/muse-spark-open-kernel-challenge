"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

A dedicated push-only plane (``projection_gather_comm``) gathers any M, so the
TP plane's slot size stays unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
    gather_supported,
    max_rows_per_launch,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

# One phase half of the dedicated plane (it holds two): the largest single
# gather launch. Larger M is gathered in chunks of this size.
PROJECTION_GATHER_CHUNK_BYTES = 16 * 1024 * 1024

# Slicing saves GEMM FLOPs in proportion to K and costs the M x N output gather.
# On 4 x H200, N=8192 projections lost at every M with K=2048 (0.6-0.85x) and
# won at every M with K=4096 (1.1-2.1x) and K=8192 (1.5-2.4x).
MIN_SLICED_K = 4096

_projection_comms: dict = {}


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


def projection_gather_comm(
    tp_comm: Optional[CustomAllReduceV2],
) -> Optional[CustomAllReduceV2]:
    """The dedicated push-only plane for sliced projections, one per TP plane.

    Collective: every TP rank calls it in the same order before CUDA graph
    capture. ``None`` without a multicast-capable TP4/TP8 CustomAllReduceV2.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(tp_comm, CustomAllReduceV2)
        or tp_comm.disabled
        or not tp_comm.has_multicast
        or tp_comm.world_size not in (4, 8)
    ):
        return None
    key = id(tp_comm)
    if key not in _projection_comms:
        from sglang.srt.distributed.comm_cleanup import register_comm_cleanup

        comm = CustomAllReduceV2(
            tp_comm.group,
            tp_comm.device,
            max_pull_size=0,
            max_pull_blocks=0,
            max_push_size=PROJECTION_GATHER_CHUNK_BYTES // tp_comm.world_size,
        )
        if comm.disabled or not comm.has_multicast:
            comm = None
        else:
            register_comm_cleanup(comm)
        _projection_comms[key] = (tp_comm, comm)
    return _projection_comms[key][1]


def sliced_projection_supported(
    comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Whether ``gemm_ag`` on ``comm``, a ``projection_gather_comm`` plane or
    ``None``, beats the replicated GEMM (any M)."""
    if comm is None or x.dim() != 2 or x.shape[0] < 1:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    n, k = weight.shape
    return (
        x.shape[1] == k
        and k >= MIN_SLICED_K
        and weight.is_contiguous()
        and gather_supported(comm, n)
    )


def sliced_replicated_linear(
    x: torch.Tensor, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """``x @ weight.T`` for an ``x`` identical on every TP rank, sliced across the
    TP group's projection gather plane; ``None`` to run the replicated GEMM.

    Collective: every TP rank calls it in the same order with identical ``x``.
    """
    from sglang.srt.runtime_context import get_parallel

    tp_group = get_parallel().tp_group
    entry = _projection_comms.get(id(getattr(tp_group, "ca_comm", None)))
    if (
        entry is None
        or not x.is_contiguous()
        or not sliced_projection_supported(entry[1], x, weight)
    ):
        return None
    return gemm_ag(entry[1], x, weight)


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
    local: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``x @ weight.T (+ b) (+ c)``; ``weight`` is the FULL replicated [N, K].
    ``local`` is the slice of this rank when the caller already has it."""
    if local is None:
        local = gemm_local(comm, x, weight)
    if out is None:
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    if x.shape[0] > max_rows_per_launch(comm, weight.shape[0]):
        return _nccl_gather(comm, local, out, b, c)
    return all_gather(comm, local, out, b, c)


def _nccl_gather(comm, local, out, b, c):
    """The same gather through the TP group's NCCL all-gather (same bytes).

    Used for row counts that need several push launches: in one server run a
    16K-row DFLASH fc gather delivered one rank's column block stale to all of
    its peers, which an isolated 8-rank stress test does not reproduce.
    """
    from sglang.srt.runtime_context import get_parallel

    m, n_local = local.shape
    world = comm.world_size
    stacked = local.new_empty(world * m, n_local)
    get_parallel().tp_group.all_gather_into_tensor(stacked, local.contiguous())
    out.view(m, world, n_local).copy_(stacked.view(world, m, n_local).transpose(0, 1))
    for addend in (b, c):
        if addend is not None:
            out.add_(addend)
    return out
