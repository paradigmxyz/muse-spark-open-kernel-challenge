"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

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


_PREFILL_GATHER_BYTES = 64 * 1024 * 1024


def prefill_gemm_ag_supported(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Large replicated-input BF16 projections with an initialized CUDA group."""
    if (
        group is None
        or group.world_size not in (4, 8)
        or group.pynccl_comm is None
        or not group.pynccl_comm.available
        or x.ndim != 2
        or weight.ndim != 2
        or not x.is_cuda
        or x.device != weight.device
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.requires_grad
        or weight.requires_grad
    ):
        return False
    m, k = x.shape
    n = weight.shape[0]
    return (
        m > MAX_TOKENS
        and weight.shape[1] == k
        and 0 < n * x.element_size() <= _PREFILL_GATHER_BYTES
        and n % (group.world_size * 8) == 0
        and torch.cuda.get_device_capability(x.device) in ((9, 0), (10, 3))
    )


def _prefill_token_shard_rows(
    group: GroupCoordinator,
    x: torch.Tensor,
    weight: torch.Tensor,
    max_gather_bytes: int,
    *,
    row_norm: bool = False,
    reduce_scatter_input: bool = False,
) -> int:
    rows_per_rank, remainder = divmod(x.shape[0], group.world_size)
    # A row norm can overlap the local GEMM output with its normalized output.
    # Reduce-scatter also holds an owning input shard during the GEMM.
    output_width = weight.shape[0] * (2 if row_norm else 1)
    input_width = x.shape[1] if reduce_scatter_input else 0
    scratch_bytes = rows_per_rank * (output_width + input_width) * x.element_size()
    if remainder == 0 and rows_per_rank >= 256 and scratch_bytes <= max_gather_bytes:
        return rows_per_rank
    return 0


def prefill_reduce_scatter_gemm_ag_supported(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Replace the NCCL-family reduction only when the projection owns token rows."""
    return (
        prefill_gemm_ag_supported(group, x, weight)
        and bool(
            _prefill_token_shard_rows(
                group, x, weight, _PREFILL_GATHER_BYTES, reduce_scatter_input=True
            )
        )
        and not group.is_symmetric_memory_enabled()
        and not group._can_use_flashinfer_allreduce(x)
        and group._resolve_outplace_all_reduce_method(x) in (None, "pynccl")
    )


def prefill_gemm_ag(
    group: GroupCoordinator,
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    max_gather_bytes: int = _PREFILL_GATHER_BYTES,
    row_norm: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    reduce_scatter_input: bool = False,
) -> torch.Tensor:
    """Project replicated inputs with token or output-column sharding.

    Aligned large batches gather contiguous token shards directly into the
    final layout. Other batches use bounded column gathers. A row-local norm
    can run on the token shard before gathering, or on the full column gather.
    An unreduced input can be reduced directly into the local token shard
    when every rank takes the token-row path.
    """
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    m, n = x.shape[0], weight.shape[0]
    world = group.world_size
    rank = group.rank_in_group
    # Keep GEMMs large enough to reuse the full weight on each rank, and bound
    # the local result even when the caller increases the prefill token budget.
    rows_per_rank = _prefill_token_shard_rows(
        group,
        x,
        weight,
        max_gather_bytes,
        row_norm=row_norm is not None,
        reduce_scatter_input=reduce_scatter_input,
    )
    if rows_per_rank:
        local_input = (
            group.reduce_scatter_along_dim(x, dim=0)
            if reduce_scatter_input
            else x.narrow(0, rank * rows_per_rank, rows_per_rank)
        )
        local = bf16_gemm_dispatch(local_input, weight, None)
        if row_norm is not None:
            local = row_norm(local)
        return group.all_gather(local, dim=0)

    if reduce_scatter_input:
        raise ValueError("Reducing the input requires a token-row projection")

    n_local = n // world
    weight_local = weight[rank * n_local : (rank + 1) * n_local]
    rows_per_chunk = max_gather_bytes // (n * x.element_size())
    if rows_per_chunk < 1:
        raise ValueError("Prefill projection gather budget must fit one output row")
    out = x.new_empty((m, n))
    for start in range(0, m, rows_per_chunk):
        stop = min(start + rows_per_chunk, m)
        rows = stop - start
        local = bf16_gemm_dispatch(x[start:stop], weight_local, None)
        # dim=0 retains the contiguous rank-major concatenation and the group's
        # allocation/capture policy. dim=-1 would materialize a reordered copy.
        gathered = group.all_gather(local, dim=0)
        source = gathered.view(world, rows, n_local).movedim(0, 1)
        out[start:stop].view(rows, world, n_local).copy_(source)
        del local, gathered, source
    return out if row_norm is None else row_norm(out)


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
