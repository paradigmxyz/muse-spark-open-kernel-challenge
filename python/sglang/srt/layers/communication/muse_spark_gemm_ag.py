"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

At prefill M the same projection can instead run token-parallel: each rank
multiplies its contiguous block of rows by the full weight and one NCCL
all-gather along the token dim reassembles ``[M, N]`` (``gemm_rows_ag``), from
the per-device row bound of ``row_gather_min_tokens``.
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

# Hopper TP8 runs the pooler (N = 4096) / unpooler (N = 8192) token-parallel from these
# many tokens: crossovers of a token-count sweep against the replicated GEMM on Hopper
# TP8; re-tune when NCCL or cuBLAS changes.
HOPPER_TP8_POOLER_ROW_GATHER_MIN_TOKENS = 2048
HOPPER_TP8_UNPOOLER_ROW_GATHER_MIN_TOKENS = 4096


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
    from sglang.srt.layers.quantization.unquant import (
        bf16_gemm_dispatch,
        hopper_warp_splitk_gemm_or_none,
    )

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    x = x.contiguous()
    out = hopper_warp_splitk_gemm_or_none(x, w_slice)
    return out if out is not None else bf16_gemm_dispatch(x, w_slice, None)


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


def row_gather_min_tokens(*, n: int, device: torch.device, world_size: int) -> int:
    """Row bound for a projection of output width ``n``; 0 disables the path."""
    if world_size != 8 or torch.cuda.get_device_capability(device) != (9, 0):
        return 0
    if n == 4096:
        return HOPPER_TP8_POOLER_ROW_GATHER_MIN_TOKENS
    if n == 8192:
        return HOPPER_TP8_UNPOOLER_ROW_GATHER_MIN_TOKENS
    return 0


def row_block(num_tokens: int, world_size: int, rank: int) -> tuple:
    """``(start, stop, rows_per_rank)``: this rank's contiguous token rows."""
    rows = -(-num_tokens // world_size)
    start = min(rank * rows, num_tokens)
    return start, min(start + rows, num_tokens), rows


def gemm_rows_ag_supported(
    tp_group: Optional[GroupCoordinator],
    x: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    """Whether ``gemm_rows_ag`` may replace the replicated ``x @ weight.T``.

    Every input is uniform across the TP group (batch size, device, config),
    so all ranks take the same branch and the collective always pairs up.
    """
    if tp_group is None or tp_group.world_size < 2 or not x.is_cuda:
        return False
    if tp_group.pynccl_comm is None:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    m, k = x.shape
    world_size = tp_group.world_size
    min_tokens = row_gather_min_tokens(
        n=weight.shape[0], device=x.device, world_size=world_size
    )
    rows = -(-m // world_size)
    return (
        min_tokens > 0
        and m >= min_tokens
        # every rank owns at least one row
        and (world_size - 1) * rows < m
        and weight.shape[1] == k
        and x.is_contiguous()
        and weight.is_contiguous()
    )


def gemm_rows_ag(
    tp_group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` for an ``x`` replicated on every rank; ``weight`` is [N, K].

    Each output row is computed once, on the rank owning it, by the same GEMM
    dispatcher on the same weight; the all-gather only copies the rows.
    """
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    num_tokens = x.shape[0]
    world_size = tp_group.world_size
    start, stop, rows = row_block(
        num_tokens=num_tokens, world_size=world_size, rank=tp_group.rank_in_group
    )
    local = bf16_gemm_dispatch(x[start:stop], weight, None)
    if stop - start < rows:
        # Ragged tail: pad to the common block; the pad rows are dropped below.
        padded = local.new_empty((rows, local.shape[1]))
        padded[: stop - start].copy_(local)
        local = padded
    out = torch.empty(
        (rows * world_size, weight.shape[0]), dtype=x.dtype, device=x.device
    )
    tp_group.all_gather_into_tensor(out, local)
    return out[:num_tokens]
