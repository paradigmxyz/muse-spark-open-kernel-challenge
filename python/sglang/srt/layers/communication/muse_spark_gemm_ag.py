"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch
logger = logging.getLogger(__name__)
_prefill_shard_logged = False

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
_PREFILL_GEMM_AG_MIN_M = 1280
def prefill_gemm_ag_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    from sglang.srt.distributed import get_parallel
    tp = get_parallel().tp_size
    m, k = x.shape
    return (
        tp in (4, 8)
        and m >= _PREFILL_GEMM_AG_MIN_M
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.shape[1] == k
        and weight.is_contiguous()
    )
def prefill_gemm_ag(
    x: torch.Tensor, weight: torch.Tensor, site: int
) -> torch.Tensor:
    from sglang.srt.distributed import get_parallel
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    global _prefill_shard_logged
    parallel = get_parallel()
    world = parallel.tp_size
    rank = parallel.tp_rank
    n = weight.shape[0]
    m, k = x.shape
    m_chunk = -(-m // world)
    m_pad = m_chunk * world
    if m_pad != m:
        x_pad = x.new_zeros((m_pad, k))
        x_pad[:m] = x
        x_rows = x_pad[rank * m_chunk : (rank + 1) * m_chunk]
    else:
        x_rows = x[rank * m_chunk : (rank + 1) * m_chunk]
    local = bf16_gemm_dispatch(x_rows.contiguous(), weight, None)
    from sglang.kernels.ops.communication.muse_spark_prefill_push import (
        prefill_push_gather,
    )
    out = prefill_push_gather(local, n, site=site)
    if out is None:
        out = torch.empty((m_pad, n), dtype=x.dtype, device=x.device)
        parallel.tp_group.all_gather_into_tensor(out, local)
    if not _prefill_shard_logged:
        _prefill_shard_logged = True
        logger.info(
            "prefill out-shard engaged: M=%d N=%d K=%d world=%d", m, n, k, world
        )
    return out[:m]
