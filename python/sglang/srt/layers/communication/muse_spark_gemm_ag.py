"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

On SM90 the token thresholds come from ``SGLANG_MUSE_SPARK_{POOLER,UNPOOLER}_AG_MAX_TOKENS`` and, for the
pooler at prefill (any TP size), ``SGLANG_MUSE_SPARK_POOLER_AG_MIN_TOKENS``. Rows the
push workspace cannot hold (and every size above the multicast kernel's limit) are gathered by the TP
group's NCCL all-gather instead: ``gemm_ag_nccl``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    SMALL_PROJECTION_MAX_TOKENS,
    all_gather,
    gemm_ag_supported,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator

MULTICAST = "multicast"
NCCL = "nccl"
# The verify graphs hold at most 32 requests x 8 tokens; the push workspace is sized for that.
SM90_MAX_MULTICAST_TOKENS = 256


def reserved_tokens(capability: tuple, pooler_max: int, unpooler_max: int) -> int:
    """Rows the push workspace must hold for the sliced projections (0: keep its default size)."""
    if capability == (10, 3):
        return MAX_TOKENS
    if capability[0] == 9:
        tokens = min(max(pooler_max, unpooler_max), SM90_MAX_MULTICAST_TOKENS)
        return (
            tokens if tokens > SMALL_PROJECTION_MAX_TOKENS else 0
        )  # 8 rows fit the default
    return 0


def reserve_projection_workspace(
    comm: Optional[CustomAllReduceV2], n: int, max_tokens: int = MAX_TOKENS
) -> None:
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
        comm.reserve_push_capacity(max_tokens * n * 2)


def _slice_gemm(
    x: torch.Tensor, weight: torch.Tensor, rank: int, world: int
) -> torch.Tensor:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // world
    w_slice = weight[rank * n_local : (rank + 1) * n_local]
    return bf16_gemm_dispatch(x.contiguous(), w_slice, None)


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    return _slice_gemm(x, weight, comm.rank, comm.world_size)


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


def _nccl_supported(
    group: Optional[GroupCoordinator], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    if group is None or group.world_size < 2 or x.dim() != 2 or weight.dim() != 2:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.shape[0] < 1:
        return False
    if (
        x.shape[1] != weight.shape[1]
        or weight.shape[0] % group.world_size
        or not weight.is_contiguous()
    ):
        return False
    # Graph capture runs the gather through pynccl (graph_capture enables it); torch.distributed cannot be captured.
    return group.pynccl_comm is not None


def projection_transport(
    comm: Optional[CustomAllReduceV2],
    group: Optional[GroupCoordinator],
    x: torch.Tensor,
    weight: torch.Tensor,
    sm90_max_tokens: int,
    only_capability: Optional[tuple] = None,
    sm90_min_tokens: int = 0,
) -> Optional[str]:
    """How to run ``x @ weight.T`` as 1/world slices: ``MULTICAST``, ``NCCL``, or None (full GEMM).

    Every rank must get the same answer: it depends only on shapes, capability and the thresholds.
    ``only_capability``: GPUs other than SM90 and this one keep the full GEMM (the pooler's stock gate).
    ``sm90_min_tokens``: on SM90, NCCL from this many tokens up (prefill chunks); 0 = off.
    """
    capability = torch.cuda.get_device_capability(x.device)
    if (
        only_capability is not None
        and capability[0] != 9
        and capability != only_capability
    ):
        return None
    if gemm_ag_supported(comm, x, weight, sm90_max_tokens):
        return MULTICAST
    # Up to 8 tokens SM90 keeps the stock rule: multicast or the full GEMM.
    m = x.shape[0]
    if (
        capability[0] == 9
        and (
            SMALL_PROJECTION_MAX_TOKENS < m <= sm90_max_tokens
            or 0 < sm90_min_tokens <= m
        )
        and _nccl_supported(group, x, weight)
    ):
        return NCCL
    return None


def gemm_ag_nccl(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` from the ranks' row slices of ``weight``, gathered with the group's all-gather.

    The gather is rank-major, ``[world, M, N / world]``: it lands in a temporary of the output's size and one
    permuting copy builds the row-major ``[M, N]`` result.
    """
    world = group.world_size
    local = _slice_gemm(x, weight, group.rank_in_group, world)
    m, n_local = local.shape
    gathered = local.new_empty(world * m, n_local)
    group.all_gather_into_tensor(gathered, local)
    del local
    out = gathered.new_empty(m, world * n_local)
    out.view(m, world, n_local).copy_(gathered.view(world, m, n_local).transpose(0, 1))
    return out
