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
    gather_max_tokens,
    gemm_ag_supported,
)
from sglang.srt.environ import envs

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


# fmt: off
def reserve_gather_workspace(comm: Optional[CustomAllReduceV2], *, max_tokens: int, out_features: int) -> None:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2  # isort: skip
    if isinstance(comm, CustomAllReduceV2) and not comm.disabled: comm.reserve_push_capacity(max_tokens * out_features * 2)
def column_parallel_linear(comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    if not gemm_ag_supported(comm, x, weight, max_tokens=gather_max_tokens(weight.shape[1])): return None
    nl = weight.shape[0] // comm.world_size
    ws, local = weight[comm.rank * nl : (comm.rank + 1) * nl], None
    if (x.is_cuda and x.dtype == ws.dtype == torch.bfloat16 and envs.SGLANG_ENABLE_BF16_SPLITK_GEMM.get()
            and envs.SGLANG_ENABLE_MUSE_SPARK_HOPPER_BF16_SPLITK.get() and torch.cuda.get_device_capability(x.device) == (9, 0)):
        from sglang.kernels.ops.gemm.hopper_bf16_splitk import (
            hopper_bf16_splitk_gemm,
            use_hopper_bf16_splitk,
        )
        if use_hopper_bf16_splitk(x.shape[0], nl, x.shape[1]): local = hopper_bf16_splitk_gemm(x.contiguous(), ws.contiguous())
    return all_gather(comm, torch.nn.functional.linear(x, ws) if local is None else local, torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device))
# fmt: on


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
