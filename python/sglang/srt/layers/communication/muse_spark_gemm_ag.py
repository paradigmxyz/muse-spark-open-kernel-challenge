"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

Above ``MAX_TOKENS`` rows ``gemm_rows_ag`` splits by rows. Either way each output
is the replicated GEMM's dot product; only cuBLAS's summation order may differ.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Optional

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
    gemm_ag_unsupported_reason,
    split_projection_arch_supported,
)
from sglang.srt.layers.muse_spark.muse_spark_kernel_paths import note_path
from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)


def reserve_projection_workspace(comm: Optional[CustomAllReduceV2], n: int) -> int:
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
        return min(MAX_TOKENS * n * 2, comm.max_push_size)
    return 0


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


def rows_split_unsupported_reason(
    group: Optional[GroupCoordinator], device: torch.device
) -> Optional[str]:
    if not split_projection_arch_supported(device) or torch.cuda.get_device_capability(device.index) != (9, 0):
        return "row split not enabled on this GPU"
    if group is None or group.world_size < 2:
        return "TP world size 1"
    return None


def gemm_rows_ag_unsupported_reason(
    group: Optional[GroupCoordinator], x: torch.Tensor, weight: torch.Tensor
) -> Optional[str]:
    reason = rows_split_unsupported_reason(group, x.device)
    if reason is not None:
        return reason
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2:
        return "not a 2-D bf16 input"
    if weight.dim() != 2 or weight.shape[1] != x.shape[1]:
        return "weight shape"
    if x.shape[0] < group.world_size:
        return "fewer tokens than TP ranks"
    return None


def _row_block(group: GroupCoordinator, num_rows: int) -> tuple[int, int, int]:
    rows = -(-num_rows // group.world_size)
    start = min(group.rank_in_group * rows, num_rows)
    return rows, start, min(start + rows, num_rows)


def _padded(t: torch.Tensor, rows: int) -> torch.Tensor:
    if t.shape[0] == rows:
        return t
    padded = t.new_zeros((rows, *t.shape[1:]))
    padded[: t.shape[0]].copy_(t)
    return padded


def _gather_rows(
    group: GroupCoordinator, block: torch.Tensor, rows: int, num_rows: int
) -> torch.Tensor:
    block = _padded(block, rows)
    out = block.new_empty((rows * group.world_size, block.shape[1]))
    group.all_gather_into_tensor(out, block)
    return out[:num_rows]


def gemm_rows_ag(
    group: GroupCoordinator,
    x: torch.Tensor,
    weight: torch.Tensor,
    gemm: Optional[Callable[..., torch.Tensor]] = None,
) -> torch.Tensor:
    """``x @ weight.T`` for an ``x`` replicated over ``group``, split by rows."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    rows, start, end = _row_block(group, x.shape[0])
    if end > start:
        block = (gemm or bf16_gemm_dispatch)(x[start:end], weight, None)
    else:
        block = x.new_empty((0, weight.shape[0]))
    return _gather_rows(group, block, rows, x.shape[0])


class DFlashContextProjection:
    """A DFLASH draft's ``fc`` split over its TP group; None keeps it replicated."""

    def __init__(
        self,
        group: GroupCoordinator,
        reserved_comm: Optional[CustomAllReduceV2],
        reserved_bytes: int,
    ) -> None:
        self.group = group
        self.reserved_comm = reserved_comm
        self.reserved_bytes = reserved_bytes
        self.weight_ok = False  # set by the draft worker when its fc goes through this projection

    def reads_rows_of(self, weight: torch.Tensor) -> None:
        self.weight_ok = gemm_rows_ag_unsupported_reason(self.group, weight[: self.group.world_size], weight) is None

    def rows_read(self, m: int) -> Optional[tuple]:
        """[start, end) of an m-row input that this rank's row split reads; None: any row may be read."""
        return _row_block(self.group, m)[1:] if self.weight_ok and m > MAX_TOKENS else None

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
        num_tokens = x.shape[0]
        if num_tokens > MAX_TOKENS:
            reason = gemm_rows_ag_unsupported_reason(self.group, x, weight)
            path = "row split, TP all-gather"
        else:
            reason = self._columns_unsupported_reason(x, weight)
            path = "column split, gather"
        if reason is not None:
            note_path("DFlash fc", f"replicated ({reason})", num_tokens)
            return None
        note_path("DFlash fc", path, num_tokens)
        if num_tokens > MAX_TOKENS:
            return gemm_rows_ag(self.group, x, weight, F.linear)
        return gemm_ag(self.group.ca_comm, x, weight)

    def _columns_unsupported_reason(
        self, x: torch.Tensor, weight: torch.Tensor
    ) -> Optional[str]:
        comm = self.group.ca_comm
        reason = gemm_ag_unsupported_reason(comm, x, weight)
        if reason is not None:
            return reason
        if not split_projection_arch_supported(x.device):
            return "GPU not enabled"
        if self.reserved_comm is None or comm is not self.reserved_comm:
            return "no push workspace reserved for this group"
        if x.shape[0] * weight.shape[0] * x.element_size() > self.reserved_bytes:
            return "over the reserved push workspace"
        return None


def row_shard(group: GroupCoordinator, x: torch.Tensor) -> torch.Tensor:
    rows, start, end = _row_block(group, x.shape[0])
    return _padded(x[start:end], rows)


def all_gather_rows(
    group: GroupCoordinator, shard: torch.Tensor, num_rows: int
) -> torch.Tensor:
    return _gather_rows(group, shard.contiguous(), shard.shape[0], num_rows)


def reduce_scatter_rows(
    group: GroupCoordinator, partial: torch.Tensor, rows: int
) -> torch.Tensor:
    """This rank's ``rows``-row block of ``sum_ranks(partial)`` (one reduce-scatter)."""
    partial = _padded(partial, rows * group.world_size)
    ca = group.ca_comm
    if ca is not None and ca.should_custom_ar(partial):
        # Stock's all-reduce of this size (custom all-reduce: FP32 sums, one rounding), this rank's rows of it.
        # Above the cap: NCCL's reduce-scatter, bf16 sums like stock's NCCL all-reduce.
        start = rows * group.rank_in_group
        return group.all_reduce(partial.contiguous())[start : start + rows]
    reduced = partial.new_empty((rows, partial.shape[1]))
    group.reduce_scatter_tensor(reduced, partial.contiguous())
    return reduced


_exchanges = [0, 0]


def peer_table(group: GroupCoordinator, block: torch.Tensor, ok: bool = True) -> Optional[torch.Tensor]:
    """While a graph is captured: every rank's address of its ``block`` (a pointer-table row); else None."""
    table = getattr(group.ca_comm, "graph_peer_table", lambda _: None)(block) if ok else None
    _exchanges[table is not None] += 1
    if str(sum(_exchanges)).strip("0") == "1":
        note = "Muse Spark peer exchanges: %d on NCCL, %d pulled in captured graphs"
        logger.info(note, *_exchanges)
    return table


def _launch(fn, *args) -> None:
    fn(*(a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args), torch.cuda.current_stream().cuda_stream)


@cache_once
def _row_kv_module(world_size: int):
    args = make_cpp_args(world_size)
    return load_jit("muse_spark_row_kv", *args, cuda_files=["muse_spark/row_kv.cuh"], cuda_wrappers=[(f, f"MuseSparkRowKv<{args}>::{f}") for f in ("run", "rows", "embed")])


def pull_row_kv(group, packed, tile, halo: int, rows: int, nkv: int, own: int, low: int, lo: int, ok: bool):
    """In a captured graph: the row layers' K|V exchange as reads of the peers' blocks (row_kv.cuh); else None."""
    comm, world, rank = group.ca_comm, group.world_size, group.rank_in_group
    table = peer_table(group, packed, ok and getattr(comm, "pull_enabled", False))
    if table is None:
        return None
    outs = [packed.new_empty(s) for s in [((rank + 1 - low) * rows, nkv)] * 2 + [(world * rows, own)] * 2 + [(world, halo)]]
    _launch(_row_kv_module(world).run, comm.obj, table, *outs[:4], tile, outs[4], rows, nkv, own, low, lo, tile.numel(), halo)
    return outs


def tap_table(group: GroupCoordinator, taps) -> Optional[torch.Tensor]:
    """While a graph is captured, with a pull plane: the (adjacent) pointer-table rows of the ranks' ``taps``, else None."""
    if not getattr(group.ca_comm, "pull_enabled", False) or not torch.cuda.is_current_stream_capturing():
        return None
    rows = [peer_table(group, t) for t in taps]
    return None if any(r is None for r in rows) or taps[0][0].nbytes % 16 else rows[0]


def pull_rows(group: GroupCoordinator, table: torch.Tensor, out: torch.Tensor, rows: int, w0: int, w1: int) -> None:
    """Rows [w0, w1) of ``out`` [taps, n, width] from the ranks whose ``rows``-row tap blocks hold them (row_kv.cuh)."""
    _launch(
        _row_kv_module(group.world_size).rows, group.ca_comm.obj, table, out, out.shape[0], rows, out[0, 0].nbytes // 16,
        out.shape[1], w0, max(w0, w1),
    )


def vocab_table(group: GroupCoordinator, embed, like: torch.Tensor):
    """While a graph is captured: every rank's vocab shard of ``embed`` for pull_embed; False: not the embedding's."""
    si, w = embed.shard_indices, embed.weight
    shard = si.padded_org_vocab_end_index - si.padded_org_vocab_start_index
    ok = (
        embed.tp_size == group.world_size
        and not embed.use_attn_tp_group
        and si.num_added_elements_padded == 0
        and si.padded_org_vocab_start_index == group.rank_in_group * shard
        and type(embed.quant_method).__name__ == "UnquantizedEmbeddingMethod"
        and embed.output_dtype is None
        and w.dtype == like.dtype
        and w.shape == (shard, like.shape[1])
        and w[0].nbytes % 16 == 0
        and is_vmm_pointer(w.data_ptr()) == is_vmm_pointer(like.data_ptr())
    )
    table = peer_table(group, w) if ok else None
    return False if table is None else table


def pull_embed(group: GroupCoordinator, table: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, n: int, embed) -> None:
    """``out`` [rows, width]: the embeddings of ``ids[:n]`` read from the ranks whose shards hold them, then +0.0 rows."""
    _launch(
        _row_kv_module(group.world_size).embed, table, ids, ids.element_size() // 8, out, out.shape[0], n, out[0].nbytes // 16,
        embed.org_vocab_size, embed.weight.shape[0],
    )


@cache_once
def _peer_sum_module(world_size: int):
    args = make_cpp_args(world_size)
    return load_jit(
        "muse_spark_peer_sum",
        *args,
        cuda_files=["muse_spark/peer_sum.cuh"],
        cuda_wrappers=[("sum", f"MuseSparkPeerSum<{args}>::run")],
    )


def sum_rows(
    group: GroupCoordinator,
    partial: torch.Tensor,
    ids: torch.Tensor,
    rows: int,
    num_local: int,
    ranks: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """This rank's rows of ``sum_ranks(partial)`` in a captured graph, else None; arithmetic and order: peer_sum.cuh."""
    comm = group.ca_comm
    if (
        partial.dtype != torch.bfloat16
        or partial.shape[1] != 4096
        or not getattr(comm, "pull_enabled", False)
    ):
        return None
    table = comm.graph_peer_table(partial)
    if table is None:
        return None
    out = partial.new_empty((rows, 4096))
    _launch(
        _peer_sum_module(group.world_size).sum, comm.obj, table, ids, 0 if ranks is None else ranks, out, rows,
        partial.shape[0], num_local,
    )
    return out
