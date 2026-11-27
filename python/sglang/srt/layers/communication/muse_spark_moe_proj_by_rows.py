"""The Muse MoE's pooler and unpooler by rows, for long plain-TP prefill forwards.

Each TP rank multiplies its own rows of the replicated input and the results are
all-gathered in rank order, so every rank holds the same rows. Like the layernorm
SP entry scatter, the rows are padded to a multiple of the TP size and the
gathered output is narrowed back.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.srt.runtime_context import get_flags, get_forward, get_parallel
from sglang.srt.utils.common import ceil_align

# cuBLAS picks its kernel by row count, and each rank runs ceil(M / tp) rows, not M:
# the floor is the smallest size measured equal in bits and faster on H200.
_MIN_ROWS_PER_RANK = 1024


def _should_proj_by_rows(*, moe_tp_size: int, x: torch.Tensor, proj) -> bool:
    # First: a traced row count would be guarded on below.
    if torch.compiler.is_compiling():
        return False
    tp_size = get_parallel().tp_group.world_size
    return (
        tp_size > 1
        and x.shape[0] >= _MIN_ROWS_PER_RANK * tp_size
        and proj is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and moe_tp_size == 1
        and not get_forward().sp_active
        # Plain TP only; the DP attention paths are not measured.
        and not get_flags().dp.enabled
    )


def custom_ar_takes(group, x: torch.Tensor) -> bool:
    """Whether the group's all-reduce of x goes to the custom all-reduce, as
    GroupCoordinator.all_reduce decides. That sums in FP32 and rounds once, where a
    reduce-scatter in place of it rounds to BF16 at each hop, so by-rows sums refuse it."""
    ca_comm = group.ca_comm
    return ca_comm is not None and not ca_comm.disabled and ca_comm.should_custom_ar(x)


def moe_proj_by_rows(
    *, moe_tp_size: int, x: torch.Tensor, proj
) -> Optional[torch.Tensor]:
    """proj(x) by rows; None leaves the caller's full-row call in place."""
    if not _should_proj_by_rows(moe_tp_size=moe_tp_size, x=x, proj=proj):
        return None
    tp_group = get_parallel().tp_group
    num_tokens = x.shape[0]
    rows = ceil_align(num_tokens, tp_group.world_size) // tp_group.world_size
    r0 = tp_group.rank_in_group * rows
    x_rows = x[r0 : r0 + rows]
    if x_rows.shape[0] < rows:
        # Zero rows past num_tokens; a GEMM row depends only on its own input row.
        x_rows = torch.nn.functional.pad(x_rows, (0, 0, 0, rows - x_rows.shape[0]))
    shard = bf16_gemm_dispatch(x_rows, proj.weight, None)
    # With the stream by rows the FFN boundary reads this rank's rows (the unpooler's).
    if get_forward().moe_stream_by_rows:
        return shard
    output = tp_group.all_gather(shard, dim=0)
    return output[:num_tokens]


def moe_reduce_scatter_proj_by_rows(
    *, moe_tp_size: int, x: torch.Tensor, proj
) -> Optional[torch.Tensor]:
    """proj(all_reduce(x)) by rows, where x is this rank's partial sum; None leaves
    the caller's all-reduce in place.

    By rows, each rank keeps only its own rows of the sum, so a reduce-scatter into
    those rows replaces the all-reduce and moves half the bytes. The rows are those
    moe_proj_by_rows takes: x is zero-padded to a multiple of the TP size first, and a
    zero row sums to zero. The reduce-scatter adds the ranks' partials in another
    order than the all-reduce, at the same precision.
    """
    if not _should_proj_by_rows(moe_tp_size=moe_tp_size, x=x, proj=proj):
        return None
    tp_group = get_parallel().tp_group
    if custom_ar_takes(tp_group, x):
        return None
    num_tokens = x.shape[0]
    padded = ceil_align(num_tokens, tp_group.world_size)
    if padded > num_tokens:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - num_tokens))
    x_rows = torch.empty(
        (padded // tp_group.world_size, x.shape[1]), dtype=x.dtype, device=x.device
    )
    tp_group.reduce_scatter_tensor(x_rows, x.contiguous())
    shard = bf16_gemm_dispatch(x_rows, proj.weight, None)
    # With the stream by rows the FFN boundary reads this rank's rows (the unpooler's).
    if get_forward().moe_stream_by_rows:
        return shard
    output = tp_group.all_gather(shard, dim=0)
    return output[:num_tokens]
