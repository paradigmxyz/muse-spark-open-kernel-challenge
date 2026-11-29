"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

Prefill-sized batches instead split the rows: each rank multiplies its block of
tokens by the full weight and the row blocks are all-gathered
(``gemm_token_parallel``).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
    projection_gather_max_bytes,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

# Prefill-sized batches: here the replicated GEMM is compute bound, so 7 / world of
# it outweighs gathering the output rows. Each output row has the replicated GEMM's
# operands, but cuBLAS may pick another kernel for fewer rows, so bits can differ
# (a one-off H200 check at 1024-16384 rows, both projections, found them equal).
TOKEN_PARALLEL_MIN_TOKENS = 2048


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
        max_bytes = projection_gather_max_bytes(torch.cuda.current_device())
        comm.reserve_push_capacity(min(MAX_TOKENS * n * 2, max_bytes))


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    return bf16_gemm_dispatch(x.contiguous(), w_slice, None)


def gemm_token_parallel_supported(
    world_size: int, x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Row-parallel replicated projection for prefill-sized batches.
    """
    return (
        world_size > 1
        and x.is_cuda
        and x.dim() == 2
        and x.shape[0] >= TOKEN_PARALLEL_MIN_TOKENS
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.shape[1] == x.shape[1]
    )


def gemm_token_parallel(
    tp_group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` where ``x`` is identical on every TP rank.

    Each rank runs the bf16 GEMM dispatcher on its contiguous block of
    ``ceil(M / world)`` rows with the full weight, then the row blocks are
    all-gathered. Every output row is the same dot products over the same
    weight as the replicated GEMM; only the M each rank's GEMM sees changes.
    """
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    world = tp_group.world_size
    m = x.shape[0]
    n = weight.shape[0]
    rows = -(-m // world)
    start = min(tp_group.rank_in_group * rows, m)
    end = min(start + rows, m)
    local = bf16_gemm_dispatch(x[start:end].contiguous(), weight, None)
    if end - start != rows:
        padded = local.new_zeros(rows, n)
        padded[: end - start].copy_(local)
        local = padded
    out = torch.empty(rows * world, n, dtype=x.dtype, device=x.device)
    tp_group.all_gather_into_tensor(out, local)
    return out[:m]


def all_reduce_runs_on_nccl(tp_group: GroupCoordinator, x: torch.Tensor) -> bool:
    """Whether ``tp_group.all_reduce(x)`` would take an NCCL path (the dispatch
    order of ``GroupCoordinator.all_reduce``). Only NCCL vs not: NCCL picks the
    algorithm of each collective itself (see ``reduce_scatter_rows``)."""
    if tp_group._can_use_flashinfer_allreduce(x):
        return False
    return tp_group._resolve_outplace_all_reduce_method(x) in (None, "pynccl")


def reduce_scatter_gemm_token_parallel(
    tp_group: GroupCoordinator, partial: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``all_reduce(partial) @ weight.T`` for M divisible by the TP world size.
    """
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    reduced = reduce_scatter_rows(tp_group, partial)
    return gather_rows(tp_group, bf16_gemm_dispatch(reduced, weight, None))


# Row-sharded prefill stream: each rank keeps its block of ``M / world`` rows of
# the residual stream between the collectives. Below ROW_STREAM_MIN_TOKENS rows
# the extra small gathers (router logits per layer, draft taps) are expected to
# cost what the row blocks save. From ROW_STREAM_MIN_BLOCK_ROWS rows per block
# the fused norm/residual kernel has a single launch configuration, so a block's
# rows come out exactly as they do in the replicated batch.
ROW_STREAM_MIN_TOKENS = 2048
ROW_STREAM_MIN_BLOCK_ROWS = 256


def row_stream_supported(
    tp_group: GroupCoordinator, x: torch.Tensor, expert_width: int
) -> bool:
    """Whether a replicated ``[M, N]`` prefill batch can keep its residual
    stream as one row block per rank.

    The rows split evenly into prefill-sized blocks, and the two all-reduces the
    blocks replace (``[M, N]`` after attention, ``[M, expert_width]`` after the
    experts) would run on NCCL; the rows are reduced by ``reduce_scatter_rows``.
    Depends only on the batch shape and the group, hence identical on every
    rank.
    """
    world = tp_group.world_size
    m = x.shape[0]
    return (
        world > 1
        and x.is_cuda
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and m % world == 0
        and m >= ROW_STREAM_MIN_TOKENS
        and m // world >= ROW_STREAM_MIN_BLOCK_ROWS
        and 0 < expert_width <= x.shape[1]
        and all_reduce_runs_on_nccl(tp_group, x)
        and all_reduce_runs_on_nccl(
            tp_group, x.view(-1)[: m * expert_width].view(m, expert_width)
        )
    )


def row_block(tp_group: GroupCoordinator, x: torch.Tensor) -> torch.Tensor:
    """This rank's block of ``M / world`` rows of a replicated ``[M, ...]`` tensor."""
    rows = x.shape[0] // tp_group.world_size
    return x.narrow(0, tp_group.rank_in_group * rows, rows)


def gather_rows(tp_group: GroupCoordinator, local: torch.Tensor) -> torch.Tensor:
    """All-gather the ranks' row blocks ``[M / world, ...]`` into ``[M, ...]``,
    in rank order (the inverse of ``row_block``)."""
    local = local.contiguous()
    out = local.new_empty((local.shape[0] * tp_group.world_size, *local.shape[1:]))
    tp_group.all_gather_into_tensor(out, local)
    return out


def reduce_scatter_rows(
    tp_group: GroupCoordinator, partial: torch.Tensor
) -> torch.Tensor:
    """This rank's row block of the sum of the ranks' ``[M, ...]`` partials:
    reduce-scattered in the state the probe measured (pynccl on, as under graph
    capture) if ``rows_reduce_scatter_allowed``, else cut from the all-reduce it
    replaces."""
    nccl = tp_group.pynccl_comm
    if nccl is not None and not nccl.disabled:
        out, _ = rows_reduce_buffer(tp_group, partial)
        if out is not partial:
            tp_group.reduce_scatter_tensor(out, partial.contiguous())
            return out
    return row_block(tp_group, tp_group.all_reduce(partial))


def rows_reduce_buffer(tp_group: GroupCoordinator, partial: torch.Tensor):
    """``(out, rows)`` for a row reduction of ``partial`` run with pynccl on (the
    two-batch lane): a new row block for a reduce-scatter if
    ``rows_reduce_scatter_allowed``, else ``partial`` (all-reduced in place) and
    its ``row_block``."""
    if rows_reduce_scatter_allowed(tp_group):
        out = partial.new_empty(
            (partial.shape[0] // tp_group.world_size, *partial.shape[1:])
        )
        return out, out
    return partial, row_block(tp_group, partial)


_ROWS_REDUCE_SCATTER = {}
# Rank 0's probe summary; the fused verify attention logs it again once the
# prefill graphs are captured (a long startup log buries the first copy).
ROWS_PROBE_NOTE = ""


def rows_reduce_scatter_allowed(tp_group: GroupCoordinator) -> bool:
    """Whether ``_reduce_scatter_probe`` allowed reduce-scatters for row
    reductions. Cached per group; the first call is collective and comes before
    graph capture (``post_load_weights``); a first call under capture says no."""
    key = tp_group.unique_name
    if key not in _ROWS_REDUCE_SCATTER:
        _ROWS_REDUCE_SCATTER[key] = (
            tp_group.world_size > 1
            and tp_group.pynccl_comm is not None
            and not torch.cuda.is_current_stream_capturing()
            and _reduce_scatter_probe(tp_group)
        )
    return _ROWS_REDUCE_SCATTER[key]


# [rows, width] of the probe: the row path's widths, from its smallest batches to
# a two-batch half and a whole 32768-token chunk (NCCL picks algorithms by size).
_PROBE_SHAPES = (
    (2048, 4096), (2048, 8192), (8192, 4096), (8192, 8192), (16384, 8192), (32768, 8192)
)
_PROBE_CHUNK = 1 << 20  # elements generated / compared per step


def _probe_values(rank: int, rows: int, width: int, start: int, stop: int, device):
    """Rows ``[start, stop)`` of rank ``rank``'s ``[rows, width]`` probe partial:
    integers ``m * 2**e``, ``|m| <= 255``, ``0 <= e <= 8``, hashed from the
    element's index (the same on every rank and device)."""
    h = torch.arange(start * width, stop * width, device=device)
    h = (h + rank * rows * width) & 0xFFFFFFFF
    for _ in range(2):
        h = ((h >> 16) ^ h) * 0x45D9F3B & 0xFFFFFFFF
    h = (h >> 16) ^ h
    return ((h % 511 - 255) * 2 ** (h // 511 % 9)).view(stop - start, width)


def _probe_shape(tp_group: GroupCoordinator, rows: int, width: int) -> torch.Tensor:
    """``[probed, inexact AR, inexact RS, error AR, error RS]`` on this rank's
    rows; not probed where the all-reduce would not run on NCCL (no row path)."""
    world, rank, dev = tp_group.world_size, tp_group.rank_in_group, tp_group.device
    stats = torch.zeros(5, dtype=torch.float64)
    partial = torch.empty(rows, width, dtype=torch.bfloat16, device=dev)
    if not all_reduce_runs_on_nccl(tp_group, partial):
        return stats
    step = max(1, _PROBE_CHUNK // width)
    for s in range(0, rows, step):
        e = min(s + step, rows)
        partial[s:e].copy_(_probe_values(rank, rows, width, s, e, dev))
    block = rows // world
    rs = torch.full((block, width), float("nan"), dtype=torch.bfloat16, device=dev)
    tp_group.reduce_scatter_tensor(rs, partial)
    ar = row_block(tp_group, tp_group.all_reduce(partial))
    acc = torch.zeros(4, dtype=torch.float64, device=dev)
    for s in range(0, block, step):
        e = min(s + step, block)
        lo, hi = rank * block + s, rank * block + e
        ref = sum(_probe_values(r, rows, width, lo, hi, dev) for r in range(world))
        ref = ref.float().bfloat16().double()  # round to nearest even, once
        for j, out in enumerate((ar, rs)):
            err = (out[s:e].double() - ref).abs()
            acc[j] += (err != 0).sum()
            acc[2 + j] += err.sum()
    stats[0] = 1
    stats[1:] = acc.cpu()
    return stats


def _reduce_scatter_probe(tp_group: GroupCoordinator) -> bool:
    """Collective: whether reduce-scatter is at least as precise as the all-reduce
    the row path would otherwise run on this node.

    At each probe shape every rank reduces the same partials both ways, with
    pynccl on as under graph capture and in the two-batch lane: the all-reduce in
    place as ``reduce_scatter_rows`` runs it, and ``reduce_scatter_tensor``. Each
    rank compares its rows with the exactly rounded sums (inexact elements,
    summed absolute error); the CPU group adds these up over ranks. Reduce-scatter
    is allowed only if at every probed shape its summed error is at most 0.5%
    above the all-reduce's (two equally precise orders, e.g. rings whose chains
    start at different ranks, differ by sampling noise far below that), so an
    exact all-reduce requires an exact reduce-scatter. An exception on any rank,
    or no probed shape, keeps the all-reduce.

    The inputs are exact in BF16, and a sum of up to 256 of them is an integer of
    magnitude <= 256 * 255 * 2**8 < 2**24, exact in FP32 in any order (TP <= 256);
    most two-term sums need more than BF16's 8 significant bits.
    """
    world = tp_group.world_size
    stats = torch.zeros(1 + 5 * len(_PROBE_SHAPES), dtype=torch.float64)
    try:
        assert world <= 256
        with tp_group.pynccl_comm.change_state(enable=True):
            for i, (rows, width) in enumerate(_PROBE_SHAPES):
                stats[1 + 5 * i : 6 + 5 * i] = _probe_shape(
                    tp_group, rows - rows % world, width
                )
    except Exception as e:  # noqa: BLE001 -- any failure keeps the all-reduce
        logger.warning("Reduce-scatter probe failed: %s", e)
        stats[0] = 1
    torch.cuda.empty_cache()  # the KV pool is sized from free memory later
    torch.distributed.all_reduce(stats, group=tp_group.cpu_group)
    shapes = stats[1:].view(-1, 5)
    probed = shapes[:, 0] > 0
    allowed = bool(
        stats[0] == 0
        and probed.any()
        and (shapes[probed, 4] <= shapes[probed, 3] * 1.005).all()
    )
    if tp_group.rank_in_group == 0:
        found = []
        for (r, w), (p, n_ar, n_rs, e_ar, e_rs) in zip(_PROBE_SHAPES, shapes.tolist()):
            ratio = e_rs / e_ar if e_ar else (float("inf") if e_rs else 1.0)
            found.append(f"{r}x{w} " + (f"{n_ar:.0f}/{n_rs:.0f} ({ratio:.4f})" if p else "-"))
        global ROWS_PROBE_NOTE
        ROWS_PROBE_NOTE = (
            "Prefill row reductions: %s. Probe, inexact sums all-reduce/reduce-scatter "
            "(error ratio) per shape, - = not on NCCL: %s; %d of %d ranks failed"
            % ("reduce-scatter" if allowed else "all-reduce", ", ".join(found), int(stats[0]), world)
        )
        logger.info(ROWS_PROBE_NOTE)
    return allowed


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
