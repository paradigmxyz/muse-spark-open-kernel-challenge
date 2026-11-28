"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

Above ``MAX_TOKENS`` rows (prefill) the two gathers that are fused with a norm
run in row blocks: a phase half of the push workspace holds ``world_size``
slots, so one call stages that many bytes, and the slice GEMM of a block sits
between two gathers. A replicated [M, K] x [N, K] GEMM costs every rank the
whole product; this way it costs ``1 / world`` of it plus one gather of the
[M, N] result, which NVLink moves in a fraction of the GEMM time.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
    gemm_ag_supported,
)
from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import all_gather_norm_residual
from sglang.kernels.ops.communication.muse_spark_all_gather_rmsnorm import (
    all_gather_rmsnorm,
    all_gather_rmsnorm_supported,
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
def gemm_ag_block_rows(comm: CustomAllReduceV2, n: int) -> int:
    """Rows of an [M, n] bf16 gather that one phase half of the push workspace holds."""
    return comm.max_push_size * comm.world_size // (n * 2)


def gemm_ag_blocks_supported(comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether a prefill-sized ``x`` takes the row-block form of ``gemm_ag``.

    Measured on Hopper only, where the fused gathers are one row per CTA.
    """
    return (x.dim() == 2 and x.shape[0] > MAX_TOKENS and x.is_cuda
        and torch.cuda.get_device_capability(x.device) == (9, 0) and gemm_ag_supported(comm, x[:MAX_TOKENS], weight))


def gemm_ag_rmsnorm_supported(comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor, *, tp_group=None
) -> bool:
    if torch.compiler.is_compiling() or x.dim() != 2 or weight.dim() != 2:
        return False
    if x.shape[0] > MAX_TOKENS:
        if not gemm_ag_blocks_supported(comm, x, weight):
            return False
        x = x[:MAX_TOKENS]
    if not all_gather_rmsnorm_supported(comm, x.shape[0], weight.shape[0], device=x.device):
        return False
    if tp_group is not None and hasattr(tp_group, "_can_use_flashinfer_allreduce") and tp_group._can_use_flashinfer_allreduce(x):
        return False
    return gemm_ag_supported(comm, x, weight)
def gemm_ag_rmsnorm(comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor, norm_weight: Optional[torch.Tensor],
    eps: float) -> torch.Tensor:
    num_tokens = x.shape[0]
    out = torch.empty(num_tokens, weight.shape[0], dtype=x.dtype, device=x.device)
    if num_tokens <= MAX_TOKENS:
        local = gemm_local(comm, x, weight)
        return all_gather_rmsnorm(comm, local, norm_weight, eps, out=out)
    step = gemm_ag_block_rows(comm, weight.shape[0])
    for start in range(0, num_tokens, step):
        rows = slice(start, min(start + step, num_tokens))
        local = gemm_local(comm, x[rows], weight)
        all_gather_rmsnorm(comm, local, norm_weight, eps, out=out[rows])
    return out


@functools.cache
def _side_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device, priority=-1)  # never queued behind the gather it runs beside


GATHER = (96, 512)  # RowShards push gather (CTA budget, threads), tuned on SM90 at TP8 for 4096..16384 rows


class RowShards:
    """Sequence-parallel residual rows (arXiv:2205.05198).

    In each ``gemm_ag_block_rows`` block, rank r owns the r-th ``1 / world`` of
    its rows. Reduce-scatter produces this layout; gather restores token order.
    Boundary norms and the residual stream stay sharded across layers.
    """

    def __init__(self, comm: CustomAllReduceV2, num_tokens: int, hidden_size: int):
        self.comm = comm
        self.num_tokens = num_tokens
        world, rank = comm.world_size, comm.rank
        assert num_tokens % world == 0, "row shards need a whole number of rows per rank"
        step = gemm_ag_block_rows(comm, hidden_size)
        step -= step % world  # every block splits evenly over the ranks
        # Per block: its rows, this rank's rows of it, and where those rows sit in the rank's shard.
        self.blocks = []
        for start in range(0, num_tokens, step):
            rows = min(step, num_tokens - start) // world
            offset = start // world
            self.blocks.append((slice(start, start + rows * world), slice(start + rank * rows, start + rank * rows + rows),
                slice(offset, offset + rows)))

    def take(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of a replicated ``x``."""
        return torch.cat([x[own] for _, own, _ in self.blocks])

    def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of ``x`` (an ``nvls_all_reduce.buffer`` view) summed over the TP group."""
        from sglang.srt.layers.communication import nvls_all_reduce

        out = x.new_empty(self.num_tokens // self.comm.world_size, x.shape[1])
        for rows, _, part in self.blocks:
            nvls_all_reduce.reduce_scatter(x[rows], out[part])
        return out

    def gather(self, shard: torch.Tensor, out: Optional[torch.Tensor] = None, i: Optional[int] = None) -> torch.Tensor:
        """Every rank's rows in token order (only block ``i``'s if given). bf16 rows go straight into a symmetric
        ``out`` when given, else through the push workspace; other dtypes through the TP group's all-gather."""
        from sglang.kernels.ops.communication import sp_collective
        from sglang.srt.layers.communication import nvls_all_reduce
        from sglang.srt.runtime_context import get_parallel

        if out is None:
            out = shard.new_empty(self.num_tokens, *shard.shape[1:])
        direct = (shard.dtype == torch.bfloat16 and self.comm.config.num_pull_blocks >= 2
            and nvls_all_reduce.owns(out) and hasattr(nvls_all_reduce, "all_gather"))
        for rows, _, part in self.blocks if i is None else self.blocks[i : i + 1]:
            if direct:
                nvls_all_reduce.all_gather(shard[part], out[rows])
            elif shard.dtype == torch.bfloat16:
                tuning = sp_collective.Tuning(min(GATHER[0], self.comm.config.num_push_blocks - 1), GATHER[1])
                sp_collective.all_gather(self.comm.world_size, shard[part], out[rows], tuning=tuning)
            else:
                get_parallel().tp_group.all_gather_into_tensor(out[rows], shard[part])
        return out


def gemm_ag_norm_residual(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor, stream: torch.Tensor, *,
    shards: Optional[RowShards] = None, unreduced: bool = False, **boundary_kwargs
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Row-block unpool GEMM + FFN boundary norm + gather for prefill-sized M.

    ``shards``: ``stream`` holds this rank's rows; ``unreduced``: ``x`` is this rank's partial sum in an
    ``nvls_all_reduce.buffer`` (else already reduced). Each block reduces or copies this rank's rows on a side
    stream while the previous block gathers the next attention input into symmetric memory.
    """
    from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import fused_norm_residual
    from sglang.srt.layers.communication import nvls_all_reduce
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    num_tokens, hidden_size = x.shape[0], stream.shape[1]
    output = nvls_all_reduce.buffer(num_tokens, hidden_size) if shards is not None and x.shape[1] != hidden_size else None
    if output is None:
        output = torch.empty(num_tokens, hidden_size, dtype=torch.bfloat16, device=stream.device)
    new_stream = torch.empty_like(stream)
    if shards is None:
        step = gemm_ag_block_rows(comm, hidden_size)
        for start in range(0, num_tokens, step):
            rows = slice(start, min(start + step, num_tokens))
            local = gemm_local(comm, x[rows], weight)
            all_gather_norm_residual(comm, local, stream[rows], out=(output[rows], new_stream[rows]), **boundary_kwargs)
        return output, new_stream
    blocks = shards.blocks
    reduced_rows = [x.new_empty(part.stop - part.start, x.shape[1]) for _, _, part in blocks]
    main, side = torch.cuda.current_stream(), _side_stream(x.device)
    reduced = [torch.cuda.Event() for _ in blocks]

    # Next block's egress reduce-scatter runs beside this block's ingress gather on disjoint pull semaphores.
    def reduce_block(i: int, beside_other_work: bool) -> None:
        side.wait_stream(main)
        with torch.cuda.stream(side):
            if unreduced:
                nvls_all_reduce.reduce_scatter(x[blocks[i][0]], reduced_rows[i], beside_other_work=beside_other_work)
            else:
                reduced_rows[i].copy_(x[blocks[i][1]])
            reduced[i].record()

    reduce_block(0, beside_other_work=False)
    local = torch.empty(stream.shape, dtype=torch.bfloat16, device=stream.device)
    for i, (_, _, part) in enumerate(blocks):
        main.wait_event(reduced[i])
        branch = bf16_gemm_dispatch(reduced_rows[i], weight, None)
        if i + 1 < len(blocks):
            reduce_block(i + 1, beside_other_work=True)  # after this GEMM, which needs every SM
        fused_norm_residual(branch, stream[part], **boundary_kwargs, output=local[part], new_stream_out=new_stream[part])
        shards.gather(local, output, i)
    return output, new_stream
