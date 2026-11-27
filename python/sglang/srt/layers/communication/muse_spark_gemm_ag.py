"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

At prefill M the gathered output outgrows the multicast workspace, so the
projection splits rows instead: each rank runs the same GEMM on its
``ceil(M / world)`` rows with the full weight and an NCCL all-gather along dim 0
rebuilds ``[M, N]``. When ``x`` still needs its cross-rank sum, a
reduce-scatter delivers each rank's summed rows in place of an all-reduce.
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
    from sglang.srt.distributed.parallel_state import GroupCoordinator

# Smallest M per output width N that runs the row split instead of a replicated
# GEMM. Estimated, not measured: the split wins once K exceeds the H200 FLOP/byte
# balance (~700 TFLOP/s cuBLAS over ~370 GB/s NCCL bus bandwidth, about 1900),
# and these M amortize the NCCL launch and the smaller per-rank GEMM.
_ROW_SPLIT_MIN_TOKENS = {4096: 1024, 8192: 2048}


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


def row_split_supported(*, tp_size: int, n: int, num_tokens: int) -> bool:
    """Whether ``[num_tokens, K] @ [n, K].T`` should run as row split + all-gather."""
    min_tokens = _ROW_SPLIT_MIN_TOKENS.get(n)
    return tp_size in (4, 8) and min_tokens is not None and num_tokens >= min_tokens


def gemm_row_split_ag(
    tp_group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` from per-rank row blocks; ``x`` must match on every rank."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    num_tokens = x.shape[0]
    rows_per_rank = -(-num_tokens // tp_group.world_size)
    start = tp_group.rank_in_group * rows_per_rank
    # The last rank owns fewer rows when M % world != 0; its zero padding is
    # gathered and sliced off. row_split_supported keeps every rank non-empty.
    local = bf16_gemm_dispatch(x[start : start + rows_per_rank], weight, None)
    pad_rows = rows_per_rank - local.shape[0]
    if pad_rows > 0:
        local = torch.nn.functional.pad(local, (0, 0, 0, pad_rows))
    out = local.new_empty((rows_per_rank * tp_group.world_size, weight.shape[0]))
    tp_group.all_gather_into_tensor(out, local.contiguous())
    return out[:num_tokens]


def gemm_rs_row_split_ag(
    tp_group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``sum_over_ranks(x) @ weight.T``, reduce-scattering the sum onto row blocks."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    num_tokens = x.shape[0]
    rows_per_rank = -(-num_tokens // tp_group.world_size)
    # Zero rows pad M to world * rows_per_rank so rank r receives the reduced rows
    # [r * rows_per_rank, (r + 1) * rows_per_rank), as in gemm_row_split_ag.
    pad_rows = rows_per_rank * tp_group.world_size - num_tokens
    if pad_rows > 0:
        x = torch.nn.functional.pad(x, (0, 0, 0, pad_rows))
    reduced = x.new_empty((rows_per_rank, x.shape[1]))
    tp_group.reduce_scatter_tensor(reduced, x.contiguous())
    local = bf16_gemm_dispatch(reduced, weight, None)
    out = local.new_empty((rows_per_rank * tp_group.world_size, weight.shape[0]))
    tp_group.all_gather_into_tensor(out, local.contiguous())
    return out[:num_tokens]
