"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

For large M on Hopper, ``gemm_rows_ag`` splits the rows of ``x`` instead: each
rank runs the full-weight GEMM on its block of rows and the group all-gathers
the blocks. ``reduce_scatter_gemm_rows_ag`` does the same for an ``x`` that is
still a cross-rank sum: a reduce-scatter delivers each rank its rows of it.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Callable, Iterator, Optional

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

# Each rank's row block must fill at least one 128-row GEMM tile; smaller
# blocks are bound by reading the full weight, so they save too little GEMM
# time to pay for gathering the output.
ROW_SPLIT_MIN_ROWS_PER_RANK = 128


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


def is_hopper(device: Optional[torch.device] = None) -> bool:
    """Whether ``device`` is an NVIDIA Hopper GPU, where the row split was measured."""
    return (
        torch.version.hip is None
        and torch.cuda.get_device_capability(device)[0] == 9
    )


def hopper_sliced_projections(device: Optional[torch.device] = None) -> bool:
    """Whether the Hopper row split of replicated projections is on."""
    from sglang.srt.environ import envs

    return is_hopper(device) and envs.SGLANG_ENABLE_MUSE_SPARK_SLICED_PROJECTIONS.get()


def row_split_fabric_ok(group: GroupCoordinator) -> bool:
    """Whether the group's interconnect suits the row split's all-gather.

    A multicast-capable custom all-reduce is stock's evidence of an
    NVSwitch-class fabric; without it the all-gather costs more than the GEMM
    time it saves. Only read here; no workspace is reserved.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    comm = getattr(group, "ca_comm", None)
    return (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
    )


@contextlib.contextmanager
def fp32_split_k_reduction(enabled: bool = True) -> Iterator[None]:
    """Disallow BF16 reduced-precision reduction in cuBLAS for the enclosed GEMMs.

    A sliced GEMM must not be less precise than the replicated GEMM it
    replaces. cuBLAS picks its kernel per shape and, with torch's default
    ``allow_bf16_reduced_precision_reduction``, may give the smaller GEMM a
    split-K whose partial sums are reduced in BF16. The flag is read when the
    GEMM is launched (or captured into a CUDA graph). The caller's setting,
    including its split-K sub-flag where torch has one, is restored on exit.
    """
    if not enabled:
        yield
        return
    matmul = torch.backends.cuda.matmul
    split_k = getattr(matmul, "allow_bf16_reduced_precision_reduction_split_k", None)
    allow = matmul.allow_bf16_reduced_precision_reduction
    previous = allow if split_k is None else (allow, split_k)
    matmul.allow_bf16_reduced_precision_reduction = (
        False if split_k is None else (False, split_k)
    )
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = previous


def row_split_supported(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Whether ``gemm_rows_ag`` can serve ``x @ weight.T`` here (shapes, dtypes,
    Hopper, fabric); rank-independent inputs only. Callers add their switch."""
    return (
        group.world_size > 1
        and x.is_cuda
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and weight.shape[1] == x.shape[1]
        and x.shape[0] >= ROW_SPLIT_MIN_ROWS_PER_RANK * group.world_size
        and is_hopper(x.device)
        and row_split_fabric_ok(group)
    )


def gemm_rows_ag_supported(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Whether ``gemm_rows_ag`` serves this projection; rank-independent inputs only."""
    return row_split_supported(group, x, weight) and hopper_sliced_projections(
        x.device
    )


def _gemm_block(
    block: torch.Tensor,
    weight: torch.Tensor,
    epilogue: Optional[Callable[[torch.Tensor], torch.Tensor]],
) -> torch.Tensor:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    with fp32_split_k_reduction():
        out = bf16_gemm_dispatch(block, weight, None)
    return out if epilogue is None else epilogue(out)


def gemm_rows_ag(
    group: GroupCoordinator,
    x: torch.Tensor,
    weight: torch.Tensor,
    epilogue: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """``x @ weight.T`` for an ``x`` identical on every rank of ``group``.

    Rank r runs the bf16 GEMM dispatcher on rows ``[r * B, (r + 1) * B)`` of
    ``x`` (B = ceil(M / world)) with the full weight, then the group
    all-gathers the row blocks. Every output row is the same dot products over
    the same operands as the replicated GEMM; only the GEMM's M changes, and
    it runs under ``fp32_split_k_reduction``. A row-local ``epilogue`` (e.g.
    an RMSNorm) runs on the row block before the gather.
    """
    world, rank = group.world_size, group.rank_in_group
    m, n = x.shape[0], weight.shape[0]
    rows = -(-m // world)
    start = min(rank * rows, m)
    end = min(start + rows, m)
    if end - start == rows:
        local = _gemm_block(x[start:end], weight, epilogue)
    else:
        # The last blocks are short (or empty) when world does not divide M;
        # their padding rows land past M and are dropped below.
        local = x.new_zeros(rows, n)
        if end > start:
            local[: end - start] = _gemm_block(x[start:end], weight, epilogue)
    out = torch.empty(world * rows, n, dtype=x.dtype, device=x.device)
    group.all_gather_into_tensor(out, local)
    return out[:m]


def reduce_scatter_gemm_rows_ag(
    group: GroupCoordinator, partial: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``gemm_rows_ag(group, all_reduce(partial), weight)`` without the all-reduce.

    ``partial`` holds this rank's addend of a cross-rank sum, and ``world``
    must divide its rows. ``gemm_rows_ag`` reads only rows
    ``[r * B, (r + 1) * B)`` of the sum on rank r, so a reduce-scatter that
    delivers just those rows replaces the all-reduce; the row GEMM and the
    gather are unchanged. Only the order in which the collective adds the
    ranks' terms can differ.
    """
    world = group.world_size
    assert partial.shape[0] % world == 0, (partial.shape, world)
    block = partial.new_empty(partial.shape[0] // world, partial.shape[1])
    group.reduce_scatter_tensor(block, partial)
    local = _gemm_block(block, weight, None)
    out = torch.empty(
        partial.shape[0], weight.shape[0], dtype=local.dtype, device=local.device
    )
    group.all_gather_into_tensor(out, local)
    return out
