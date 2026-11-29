"""Split bf16 GEMM + all-gather for a replicated projection: column slices and the
multicast gather at decode sizes, row blocks and NCCL (``gemm_row_split``) above.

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
ROW_SPLIT_MIN_TOKENS = 2048
ROW_SPLIT_MIN_WORLD = 4
ROW_SPLIT_MAX_WIDTH = 4096
def gemm_row_split_supported(tp_group, x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (tp_group is not None and tp_group.world_size >= ROW_SPLIT_MIN_WORLD and tp_group.pynccl_comm is not None
        and tp_group.pynccl_comm.available and x.dim() == 2 and x.shape[0] >= ROW_SPLIT_MIN_TOKENS and weight.shape[0]
        <= ROW_SPLIT_MAX_WIDTH and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16)
def gemm_row_split(tp_group, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    world, rank = tp_group.world_size, tp_group.rank_in_group
    base, extra = divmod(x.shape[0], world)
    sizes = [base + (r < extra) for r in range(world)]
    start = sum(sizes[:rank])
    block = bf16_gemm_dispatch(x[start : start + sizes[rank]].contiguous(), weight, None)
    out = x.new_empty((x.shape[0], weight.shape[0]))
    tp_group.all_gatherv(block, sizes=sizes, output=out)
    return out
