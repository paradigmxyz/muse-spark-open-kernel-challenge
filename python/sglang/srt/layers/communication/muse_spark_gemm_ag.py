# Modified 2026 by Tyler Corbett (Open Kernel Challenge changes; Apache-2.0).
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


# Prefill-sized variant for Hopper: the same column-parallel GEMM, gathered by the
# TP group's ordinary all-gather instead of the push-workspace multicast, which is
# sized for decode (MAX_TOKENS rows). A replicated projection costs every rank the
# full GEMM; from a few thousand rows that is more than 1 / world of it plus one
# collective.
# Rows from which each projection takes this path (0 = never). H200, 16384 rows:
# the pooler's full GEMM is 1.42 ms against 0.20 ms for the row block plus 0.18 ms
# for the transpose, which leaves room for a 128 MiB gather; at 4096 rows the
# margin is 0.24 ms and a collective can eat it. The unpooler's gather and
# transpose carry twice the bytes for the same GEMM saving, so it stays off until
# its all-gather rate is measured.
GROUP_AG_POOLER_MIN_TOKENS = 8192
GROUP_AG_UNPOOLER_MIN_TOKENS = 0


def gemm_group_ag_supported(
    group, x: torch.Tensor, weight: torch.Tensor, min_tokens: int
) -> bool:
    """Whether ``gemm_group_ag`` may replace the replicated bf16 GEMM here."""
    if min_tokens <= 0 or group is None or x.dim() != 2 or x.shape[0] < min_tokens:
        return False
    if not x.is_cuda or torch.cuda.get_device_capability(x.device)[0] != 9:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    world = group.world_size
    if world < 2 or weight.shape[1] != x.shape[1] or weight.shape[0] % world:
        return False
    if not weight.is_contiguous() or group.pymscclpp_comm is not None:
        return False
    pynccl_comm = group.pynccl_comm
    if pynccl_comm is None:
        return False
    # A captured graph can hold PyNccl's all-gather only (graph_capture enables
    # it); the torch.distributed fallback is eager-only, so a capture without
    # PyNccl keeps the full GEMM.
    return not (torch.cuda.is_current_stream_capturing() and pynccl_comm.disabled)


def gemm_group_ag(group, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` for a replicated ``weight`` [N, K]; ``x`` equal on all ranks.

    Each rank runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row
    block, then the group all-gathers the ``[M, N / world]`` slices (PyNccl inside
    a captured graph, torch.distributed eagerly, like the all-reduce).
    """
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    world = group.world_size
    n_local = weight.shape[0] // world
    rank = group.rank_in_group
    w_slice = weight[rank * n_local : (rank + 1) * n_local]
    local = bf16_gemm_dispatch(x.contiguous(), w_slice, None).contiguous()
    with group.use_symmetric_memory(
        group, disabled=not group.is_allocation_symmetric()
    ):
        gathered = torch.empty(
            (world, x.shape[0], n_local), dtype=local.dtype, device=local.device
        )
    group.all_gather_into_tensor(gathered, local)
    # [world, M, N / world] in rank order -> [M, N]
    return gathered.movedim(0, 1).reshape(x.shape[0], weight.shape[0])
