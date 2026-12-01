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
    from sglang.kernels.ops.communication import muse_spark_all_gather as ag
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if torch.cuda.get_device_capability() == (9, 0) and ag.SM90_OK is None:  # once: all TP ranks gather, or none
        tp = get_parallel().tp_group
        f = torch.tensor([int(isinstance(comm, CustomAllReduceV2) and not comm.disabled and comm.has_multicast)])
        torch.distributed.all_reduce(f, op=torch.distributed.ReduceOp.MIN, group=tp.cpu_group)
        ag.SM90_OK = bool(f.item())
        print(f"FIRED gagh_sm90 rank{tp.rank_in_group} {int(ag.SM90_OK)}", flush=True)
    if (
        isinstance(comm, CustomAllReduceV2)
        and (torch.cuda.get_device_capability() != (9, 0) or ag.SM90_OK)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size in (4, 8)
        and n in (4096, 8192)
    ):
        comm.reserve_push_capacity(MAX_TOKENS * n * 2)
        if ag.SM90_OK:  # the re-alloc recomputes has_multicast per rank: vote again (sv36 note 1)
            f = torch.tensor([int(comm.has_multicast)])
            torch.distributed.all_reduce(f, op=torch.distributed.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
            ag.SM90_OK = bool(f.item())
            if not ag.SM90_OK:
                print(f"FIRED gagh_sm90 rank{get_parallel().tp_group.rank_in_group} 0 (after reserve)", flush=True)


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
