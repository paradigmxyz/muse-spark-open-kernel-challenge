"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    SM90_TP8_MAX_TOKENS,
    all_gather,
    gemm_ag_supported,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

logger = logging.getLogger(__name__)

# The largest Hopper TP8 gather, per push slot: 4 MB.
_SM90_TP8_PUSH_BYTES = 2 * max(m * n for (n, _), m in SM90_TP8_MAX_TOKENS.items())
# From this many rows a replicated projection is split over NCCL instead: each
# rank computes N / world columns, then all-gathers. Measured on H200, the
# N / 8 slice of the pooler and unpooler is bit-identical to the full GEMM at
# every size from 2048 to 16384 rows; below 2048 the rounding can differ. Other
# archs and TP sizes keep the 4x margin of 8192 rows until measured.
NCCL_SPLIT_MIN_TOKENS = 8192
_SM90_NCCL_SPLIT_MIN_TOKENS = 2048


def nccl_split_min_tokens(device: torch.device, world_size: int) -> int:
    if world_size == 8 and torch.cuda.get_device_capability(device) == (9, 0):
        return _SM90_NCCL_SPLIT_MIN_TOKENS
    return NCCL_SPLIT_MIN_TOKENS


def reserve_projection_workspace(comm: Optional[CustomAllReduceV2], n: int) -> None:
    """Reserve shared push storage during model construction, before capture.

    Keep the all-reduce thresholds and counter/launch geometry unchanged.
    The gather strides over its output using the existing counter capacity.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if not (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.world_size in (4, 8)
        and n in (4096, 8192)
    ):
        return
    hopper = torch.cuda.get_device_capability(comm.device)[0] == 9
    if hopper and comm.world_size == 8 and comm.rank == 0:
        _log_hopper_split(comm.has_multicast)
    if not comm.has_multicast:
        return
    if not hopper:
        comm.reserve_push_capacity(MAX_TOKENS * n * 2)
    elif comm.world_size == 8:
        # 4 MB per slot, 64 MB of symmetric memory per rank, not B300's 128.
        comm.reserve_push_capacity(_SM90_TP8_PUSH_BYTES)


@functools.cache
def _log_hopper_split(multicast: bool) -> None:
    if multicast:
        logger.info(
            "Hopper TP8 projection split: multicast gather for the pooler up to %d "
            "rows, the unpooler up to %d and the DFlash2 context projection up to "
            "%d; NCCL split from %d rows.",
            SM90_TP8_MAX_TOKENS[(4096, 8192)],
            SM90_TP8_MAX_TOKENS[(8192, 4096)],
            SM90_TP8_MAX_TOKENS[(8192, 40960)],
            _SM90_NCCL_SPLIT_MIN_TOKENS,
        )
    else:
        logger.info(
            "Hopper TP8 projection split: no NVLink multicast, so decode-size "
            "projections stay replicated; NCCL split from %d rows.",
            _SM90_NCCL_SPLIT_MIN_TOKENS,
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


def gemm_nccl_ag(tp_group, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T``: this rank's N / world columns, all-gathered over NCCL."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // tp_group.world_size
    start = tp_group.rank_in_group * n_local
    local = bf16_gemm_dispatch(x, weight[start : start + n_local], None)
    return tp_group.all_gather(local, dim=-1)


def split_replicated_projection(
    x: torch.Tensor, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """``x @ weight.T`` split over the TP ranks, or None to run it replicated.

    For a bf16 weight held in full on every TP rank and an ``x`` that is equal
    on every rank, such as hidden states after a TP all-reduce outside sequence
    parallelism. Only Hopper TP8 and the weight shapes in SM90_TP8_MAX_TOKENS,
    the measured or estimated cases: decode sizes use the multicast gather where
    ``gemm_ag`` supports them, and 2048 rows or more use NCCL.
    """
    from sglang.srt.runtime_context import get_parallel, get_server_args

    if (
        x.dim() != 2
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or (weight.shape[0], x.shape[1]) not in SM90_TP8_MAX_TOKENS
        or torch.cuda.get_device_capability(x.device) != (9, 0)
    ):
        return None
    parallel = get_parallel()
    tp_group = parallel.tp_group
    if tp_group.world_size != 8:
        return None
    # Check the target configuration, not only the draft's narrowed TP group.
    cfg = get_server_args()
    if (
        parallel.attn_dp_enabled
        or cfg.attn_dp_size != 1
        or cfg.attn_cp_size != 1
        or cfg.enable_prefill_cp
    ):
        return None
    if gemm_ag_supported(tp_group.ca_comm, x, weight):
        return gemm_ag(tp_group.ca_comm, x, weight)
    if x.shape[0] >= _SM90_NCCL_SPLIT_MIN_TOKENS:
        return gemm_nccl_ag(tp_group, x, weight)
    return None
