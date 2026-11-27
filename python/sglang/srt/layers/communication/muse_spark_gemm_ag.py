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
    gemm_ag_supported,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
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


# Largest batch whose column slices still go through the multicast gather, MAX_TOKENS
# rows per launch (the push slot reserved at model construction): a short prefill batch
# is latency bound, and one multicast store per slice beats an NCCL ring pass.
MULTICAST_GATHER_MAX_TOKENS = 2048


def _gemm_ag_in_row_blocks(
    comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """``gemm_ag`` for MAX_TOKENS < M <= MULTICAST_GATHER_MAX_TOKENS rows: one sliced
    GEMM, then the gather over MAX_TOKENS rows at a time. None where it does not apply."""
    num_rows = x.shape[0]
    if not (
        envs.SGLANG_MUSE_SHARD_PREFILL_PROJECTIONS.get()
        and x.dim() == 2
        and MAX_TOKENS < num_rows <= MULTICAST_GATHER_MAX_TOKENS
        and gemm_ag_supported(comm, x[:MAX_TOKENS], weight)
    ):
        return None
    local = gemm_local(comm, x, weight)
    out = torch.empty(num_rows, weight.shape[0], dtype=x.dtype, device=x.device)
    for start in range(0, num_rows, MAX_TOKENS):
        end = min(num_rows, start + MAX_TOKENS)
        all_gather(comm, local[start:end], out[start:end])
    return out


def gemm_sharded_gather(
    tp_group, x: torch.Tensor, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """``x @ weight.T`` for a replicated ``weight`` [N, K] at prefill sizes.

    Above MAX_TOKENS rows the multicast gather does not apply and every rank
    would otherwise run the whole projection: here each rank multiplies its
    block of M / world rows by the whole weight and the row blocks are
    all-gathered over the TP group. The gathered buffer is the result itself;
    a split by columns would need a layout copy of the whole result after the
    collective. Returns None where it does not apply (then run the full GEMM).
    """
    # Short batches: column slices over the multicast gather, as at decode sizes.
    gathered = _gemm_ag_in_row_blocks(getattr(tp_group, "ca_comm", None), x, weight)
    if gathered is not None:
        return gathered
    world = getattr(tp_group, "world_size", 1)
    if (
        world not in (4, 8)
        or not envs.SGLANG_MUSE_SHARD_PREFILL_PROJECTIONS.get()
        or x.dim() != 2
        or x.shape[0] <= MAX_TOKENS
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.shape[1] != x.shape[1]
    ):
        return None
    # Prefill graphs are breakable graphs captured under graph_capture(), where
    # the all-gather is capturable like the attention all-reduce; skip any
    # other capture.
    if torch.cuda.is_current_stream_capturing() and not is_in_breakable_cuda_graph():
        return None
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    m = x.shape[0]
    m_local = -(-m // world)
    rank = tp_group.rank_in_group
    block = x[rank * m_local : (rank + 1) * m_local]
    if block.shape[0] != m_local:
        # The collective takes equal blocks: the last ranks pad theirs with zero
        # rows when world does not divide M.
        padded = x.new_zeros(m_local, x.shape[1])
        padded[: block.shape[0]] = block
        block = padded
    local = bf16_gemm_dispatch(block.contiguous(), weight, None)
    out = tp_group.all_gather(local, dim=0)
    return out if out.shape[0] == m else out[:m]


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
