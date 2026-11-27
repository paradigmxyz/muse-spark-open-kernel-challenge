"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

Above the custom all-reduce workspace the ``*rows*`` helpers split rows instead:
the full-weight GEMM on ``M / world`` rows plus NCCL reduce-scatter / all-gather.
Rank ``r`` always owns rows ``[r * M / world, (r + 1) * M / world)``, the order
NCCL reduce-scatters and concatenates in, so the helpers compose: a caller that
keeps activations split by rows across ops (``row_residual_supported``) pays one
all-gather where a replicated activation is really needed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.ops.communication import muse_spark_all_gather
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
)
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator


_AG_WIDE = envs.SGLANG_OPT_MUSE_SPARK_SM90_AG_WIDE.get()
_AG_CHUNK = envs.SGLANG_OPT_MUSE_SPARK_SM90_AG_CHUNK.get()
_ROW_PROJ = envs.SGLANG_OPT_MUSE_SPARK_SM90_ROW_PROJ.get()
_ROW_RESIDUAL = envs.SGLANG_OPT_MUSE_SPARK_SM90_ROW_RESIDUAL.get()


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


def gemm_ag_supported(
    comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    # The switch allows the path above SMALL_PROJECTION_MAX_TOKENS on sm_90 too.
    return muse_spark_all_gather.gemm_ag_supported(comm, x, weight, wide=_AG_WIDE)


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


def gemm_ag_chunked_supported(
    comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    # wide=True: the AG_CHUNK reservation alone covers this path, independent of AG_WIDE.
    return (
        _AG_CHUNK
        and x.dim() == 2
        and x.shape[0] > MAX_TOKENS
        and muse_spark_all_gather.gemm_ag_supported(
            comm, x[:MAX_TOKENS], weight, wide=True
        )
        and muse_spark_all_gather.max_gather_rows(comm, weight.shape[0]) >= MAX_TOKENS
    )


def gemm_ag_chunked(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """One full-M slice GEMM, then the gather in the largest row steps the push plane holds."""
    m = x.shape[0]
    local = gemm_local(comm, x, weight)
    out = torch.empty(m, weight.shape[0], dtype=x.dtype, device=x.device)
    step = muse_spark_all_gather.max_gather_rows(comm, weight.shape[0])
    for s in range(0, m, step):
        all_gather(comm, local[s : s + step], out[s : s + step])
    return out


def row_proj_supported(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor, comm_bytes: int
) -> bool:
    """Whether to split a replicated projection by rows over NCCL instead.

    ``comm_bytes`` is the collective this replaces; at most the custom all-reduce
    workspace it stays on the multicast paths, above that stock already uses NCCL.
    The gate reads only shapes, dtypes and group config: all ranks branch alike.
    """
    return (
        x.dim() == 2
        and x.is_contiguous()
        and weight.shape[1] == x.shape[1]
        and _row_split_supported(
            group,
            device=x.device,
            dtype=x.dtype,
            num_tokens=x.shape[0],
            weight=weight,
            comm_bytes=comm_bytes,
        )
    )


def _row_split_supported(
    group: GroupCoordinator,
    *,
    device: torch.device,
    dtype: torch.dtype,
    num_tokens: int,
    weight: torch.Tensor,
    comm_bytes: int,
) -> bool:
    ca_comm = group.ca_comm
    custom_max = 0 if ca_comm is None or ca_comm.disabled else ca_comm.max_size
    pynccl = group.pynccl_comm
    return (
        _ROW_PROJ
        and group.world_size > 1
        and pynccl is not None
        and pynccl.available
        and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        and device.type == "cuda"
        # Hopper only; ROCm gfx90a also reports (9, 0). sm_100 keeps its own paths.
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device) == (9, 0)
        and dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and num_tokens > MAX_TOKENS
        and num_tokens % group.world_size == 0
        and comm_bytes > custom_max
    )


def _gemm_rows_ag(
    group: GroupCoordinator, rows: torch.Tensor, weight: torch.Tensor, m: int
) -> torch.Tensor:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    local = bf16_gemm_dispatch(rows, weight, None)
    out = torch.empty(m, weight.shape[0], dtype=rows.dtype, device=rows.device)
    pynccl = group.pynccl_comm
    # NCCL concatenates in communicator rank order, the order rows were split in.
    with pynccl.change_state(enable=True):
        pynccl.all_gather(out, local)
    return out


def gemm_rows_ag(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``x @ weight.T`` for a replicated ``x``: the full-weight GEMM on this rank's
    ``M / world`` rows, then one NCCL all-gather of the rows."""
    pynccl = group.pynccl_comm
    rows = x.shape[0] // pynccl.world_size
    mine = x[pynccl.rank * rows : (pynccl.rank + 1) * rows]
    return _gemm_rows_ag(group, mine, weight, x.shape[0])


def rs_gemm_rows_ag(
    group: GroupCoordinator, partial: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``all_reduce(partial) @ weight.T``: NCCL reduce-scatter of the rows, the
    full-weight GEMM on this rank's reduced rows, then one NCCL all-gather."""
    reduced = reduce_scatter_rows(group, partial)
    return _gemm_rows_ag(group, reduced, weight, partial.shape[0])


def row_residual_supported(
    group: GroupCoordinator,
    *,
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    device: torch.device,
    pooler_weight: torch.Tensor,
) -> bool:
    """Whether a Muse Spark prefill can keep its residual stream split by rows.

    Describes the ``[num_tokens, hidden_size]`` layer input by shape, so the
    forward can decide before the embedding runs; ``pooler_weight`` is the
    ``[E, H]`` pre-expert projection. Requires that the pooler and unpooler
    already take the row paths at this M, which then hand rows on directly.
    """
    return (
        _ROW_RESIDUAL
        and pooler_weight.shape[1] == hidden_size
        and _row_split_supported(
            group,
            device=device,
            dtype=dtype,
            num_tokens=num_tokens,
            weight=pooler_weight,
            comm_bytes=num_tokens
            * min(hidden_size, pooler_weight.shape[0])
            * dtype.itemsize,
        )
    )


def local_rows(group: GroupCoordinator, x: torch.Tensor) -> torch.Tensor:
    """This rank's ``M / world`` row block of a replicated ``x`` (a view)."""
    pynccl = group.pynccl_comm
    rows = x.shape[0] // pynccl.world_size
    return x[pynccl.rank * rows : (pynccl.rank + 1) * rows]


def reduce_scatter_rows(group: GroupCoordinator, partial: torch.Tensor) -> torch.Tensor:
    """This rank's ``M / world`` rows of ``all_reduce(partial)``."""
    pynccl = group.pynccl_comm
    rows = partial.shape[0] // pynccl.world_size
    reduced = torch.empty(
        (rows, *partial.shape[1:]), dtype=partial.dtype, device=partial.device
    )
    with pynccl.change_state(enable=True):
        pynccl.reduce_scatter(reduced, partial.contiguous())
    return reduced


def all_gather_rows(group: GroupCoordinator, rows: torch.Tensor) -> torch.Tensor:
    """Concatenate every rank's row block, in rank order."""
    pynccl = group.pynccl_comm
    out = torch.empty(
        (rows.shape[0] * pynccl.world_size, *rows.shape[1:]),
        dtype=rows.dtype,
        device=rows.device,
    )
    with pynccl.change_state(enable=True):
        pynccl.all_gather(out, rows.contiguous())
    return out


def all_gather_rows_packed(
    group: GroupCoordinator, tensors: Tuple[Optional[torch.Tensor], ...]
) -> Tuple[Optional[torch.Tensor], ...]:
    """``all_gather_rows`` of several small row-aligned tensors in one NCCL call.

    The rows are packed side by side as bytes, so any mix of dtypes is moved
    unchanged; ``None`` entries pass through.
    """
    present = [t for t in tensors if t is not None]
    rows = present[0].shape[0]
    parts = [t.contiguous().view(rows, -1).view(torch.uint8) for t in present]
    gathered = all_gather_rows(group, torch.cat(parts, dim=1))
    out, start = [], 0
    for t in tensors:
        if t is None:
            out.append(None)
            continue
        nbytes = t.numel() // rows * t.element_size()
        chunk = gathered[:, start : start + nbytes].contiguous()
        out.append(chunk.view(t.dtype).view(gathered.shape[0], *t.shape[1:]))
        start += nbytes
    return tuple(out)


def rows_gemm_ag(
    group: GroupCoordinator, rows: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``gemm_rows_ag`` for a caller that already holds only this rank's rows."""
    m = rows.shape[0] * group.pynccl_comm.world_size
    return _gemm_rows_ag(group, rows, weight, m)


def rs_gemm_rows(
    group: GroupCoordinator, partial: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``M / world`` rows of ``all_reduce(partial) @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    return bf16_gemm_dispatch(reduce_scatter_rows(group, partial), weight, None)
