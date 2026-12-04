"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.
``prefill_gemm_ag`` splits larger M the same way over the TP group's all-gather.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
    projection_max_tokens,
)

# The split through the TP group's all-gather above MAX_TOKENS is measured on H200 only.
_PREFILL_SPLIT_CAPABILITY = (9, 0)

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


def prefill_gemm_ag_supported(group, x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Large replicated Muse projections, gathered through the TP communicator.

    The caller must exclude sequence-parallel inputs. Unlike the multicast path,
    this uses the regular collective workspace, so no context-sized reservation
    in CustomAllReduceV2 is needed.
    """
    return (
        group is not None
        and group.world_size in (4, 8)
        and x.is_cuda
        and x.dim() == 2
        and weight.dim() == 2
        and x.dtype == weight.dtype == torch.bfloat16
        and x.device == weight.device
        and x.shape[0] > MAX_TOKENS
        and (weight.shape[0], weight.shape[1]) in ((4096, 8192), (8192, 4096))
        and x.shape[1] == weight.shape[1]
        and weight.is_contiguous()
        and torch.cuda.get_device_capability(x.device) == _PREFILL_SPLIT_CAPABILITY
    )


def prefill_gemm_ag(group, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute one output-column shard, then gather full rows on every TP rank.

    BF16 inputs and outputs with an explicit FP32 accumulator, so the narrower GEMM
    cannot pick a reduced-precision BF16 reduction.
    """
    n_local = weight.shape[0] // group.world_size
    w_slice = weight[group.rank_in_group * n_local : (group.rank_in_group + 1) * n_local]
    local = torch.mm(x.contiguous(), w_slice.t(), out_dtype=torch.float32).to(x.dtype)
    return group.all_gather(local.contiguous(), dim=-1)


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
