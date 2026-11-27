"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

``gemm_row_split`` is the prefill-M counterpart for a projection whose GEMM is
compute bound there (the DFLASH fc): each rank takes a block of rows and NCCL
gathers them; no multicast is needed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
    gemm_ag_supported,
    projection_max_tokens,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator

# Rows per rank from which a row split is used. Measured on Hopper: below ~320 rows
# (K up to 40960) cuBLAS picks split-K kernels, which sum K in another order than
# the replicated GEMM; 512 keeps every slot, the shorter last one too, clear of that.
ROW_SPLIT_MIN_ROWS = 512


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
        # Adapted from #45015.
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


def wide_k_gemm_ag_supported(
    comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Whether ``gemm_ag`` should compute ``x @ weight.T`` for a K >= 4 N weight.

    The row bounds of ``projection_max_tokens`` were tuned for the pooler and
    unpooler (K <= 2 N). A wider K puts more weight behind every gathered element
    and was measured separately: on H200 TP8 at K = 40960, N = 8192 the split took
    a sixth to a fifth of the replicated GEMM's time from 8 through 256 rows and
    the saving grew with the rows, so only ``MAX_TOKENS`` and the push workspace
    bound them. Limited to Hopper and to the TP sizes and widths the gather is
    tuned for. The slice GEMM sums K in another order than the replicated one, so
    the last bits can differ.
    """
    n, k = weight.shape
    return (
        k >= 4 * n
        and n in (4096, 8192)
        and x.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(x.device)[0] == 9
        and gemm_ag_supported(comm, x, weight, max_tokens=MAX_TOKENS)
        and comm.world_size in (4, 8)
    )


def row_split_supported(world_size: int, x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``gemm_row_split`` should compute ``x @ weight.T`` for this ``x``.

    Limited to bf16 cuBLAS GEMMs on Hopper, where each rank's rows were checked
    to match the replicated GEMM's bit for bit for an [8192, 40960] weight; for
    other shapes cuBLAS can pick a kernel that sums K in another order. Slices
    stay 16-byte aligned.
    """
    return (
        world_size > 1
        and x.dim() == 2
        and x.dtype == weight.dtype == torch.bfloat16
        and x.shape[0] >= world_size * ROW_SPLIT_MIN_ROWS
        and x.shape[1] % 8 == 0
        and weight.shape[0] % 8 == 0
        and x.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


# The TP row split of a replicated projection follows #48439 (the DFLASH fc on ROCm).
def gemm_row_split(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` for an ``x`` that is identical on every rank of ``group``.

    Each rank multiplies its block of ``ceil(M / world)`` rows by the full weight,
    straight into its slot of the output, and an in-place all-gather fills in the
    other slots. The last slot's rows past ``M`` are padding and are sliced off.
    """
    m = x.shape[0]
    rows = -(-m // group.world_size)
    out = x.new_empty((rows * group.world_size, weight.shape[0]))
    start = group.rank_in_group * rows
    local = out[start : start + rows]
    x_local = x[start : start + rows]
    # The same cuBLAS call F.linear makes on Hopper, written straight into the slot.
    torch.mm(x_local, weight.t(), out=local[: x_local.shape[0]])
    group.all_gather_into_tensor(out, local)
    return out[:m]
