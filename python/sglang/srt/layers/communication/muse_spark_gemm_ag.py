# Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): token-split pooler and unpooler at prefill sizes.
"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.

At prefill sizes the projections are compute-bound and their outputs too large
for the push workspace, so the two functions at the end split the tokens
instead. Each rank multiplies its contiguous ``M / world`` rows by the whole
weight (the whole K sum, by the same dispatcher), and one all-gather of the TP
group puts the rows in place. ``reduce_scatter_gemm_rows_ag`` also replaces the
all-reduce before the unpooler by a reduce-scatter, so each rank sums only the
rows it multiplies. Each output element is computed once, on one rank; the
gather copies bits. Every rank sees the same shapes, so all take the same path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator

ROW_SPLIT_MIN_TOKENS = 2048
# Least tokens for the reduce-scatter unpooler: stock's own sum goes to NCCL above 2,048 tokens; 2,304 is the first graph bucket above.
UNPOOL_SCATTER_MIN_TOKENS = 2304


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
    from sglang.srt.layers.muse_spark import muse_spark_small_gemm
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    x = x.contiguous()
    out = muse_spark_small_gemm.forward(x, w_slice)
    return out if out is not None else bf16_gemm_dispatch(x, w_slice, None)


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


# Most rows slice_ag_supported takes. Idea: ZhimaoL/sglang commit b0a2c3433b
# (Apache-2.0), the DFlash drafter's fc and kernel_projection as column slices (their cap: 128 rows).
SLICE_AG_MAX_TOKENS = 256


def slice_ag_supported(
    comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or comm.world_size != 8
    ):
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2 or weight.dim() != 2:
        return False
    m, k = x.shape
    n = weight.shape[0]
    return (
        x.is_cuda
        and 1 <= m <= SLICE_AG_MAX_TOKENS
        and weight.shape[1] == k
        and weight.is_contiguous()
        and n % (comm.world_size * 8) == 0
        and m * n * 2 <= comm.max_push_size
        and comm.config.num_push_blocks >= 2
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    )


def _token_split_shapes_ok(
    group: Optional[GroupCoordinator],
    x: torch.Tensor,
    weight: torch.Tensor,
    min_tokens: int,
) -> bool:
    if group is None or group.world_size not in (4, 8):
        return False
    return (
        x.dim() == 2
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.shape[0] >= min_tokens
        and x.shape[0] % group.world_size == 0
        and x.shape[1] == weight.shape[1]
        and x.is_contiguous()
        and weight.is_contiguous()
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def gemm_rows_ag_supported(
    group: Optional[GroupCoordinator], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    return _token_split_shapes_ok(group, x, weight, ROW_SPLIT_MIN_TOKENS)


def gemm_rows_ag(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    m_local = x.shape[0] // group.world_size
    start = group.rank_in_group * m_local
    local = bf16_gemm_dispatch(x[start : start + m_local], weight, None)
    out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    group.all_gather_into_tensor(out, local)
    return out


ROWS_LINEAR_MIN_TOKENS = 4096


def rows_linear_ag_supported(
    group: Optional[GroupCoordinator], x: torch.Tensor, weight: Optional[torch.Tensor]
) -> bool:
    if group is None or group.world_size not in (4, 8) or weight is None:
        return False
    if not x.is_cuda or torch.cuda.is_current_stream_capturing():
        return False
    return (
        x.dim() == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and x.shape[1] == weight.shape[1]
        and x.shape[0] >= ROWS_LINEAR_MIN_TOKENS
        and x.is_contiguous()
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def rows_linear_ag(
    group: GroupCoordinator,
    x: torch.Tensor,
    linear: Callable[[torch.Tensor], torch.Tensor],
    out_features: int,
) -> torch.Tensor:
    world = group.world_size
    m = x.shape[0]
    rows = -(-m // world)
    start = min(group.rank_in_group * rows, m)
    stop = min(start + rows, m)
    local = linear(x[start:stop])
    if stop - start < rows:
        padded = torch.empty(rows, out_features, dtype=local.dtype, device=x.device)
        padded[: stop - start].copy_(local)
        local = padded
    out = torch.empty(rows * world, out_features, dtype=local.dtype, device=x.device)
    group.all_gather_into_tensor(out, local.contiguous())
    return out[:m]


def _stock_sum_is_nccl(group: GroupCoordinator, x: torch.Tensor) -> bool:
    if group.pynccl_comm is None or group.is_symmetric_memory_enabled():
        return False
    if group._can_use_flashinfer_allreduce(x):
        return False
    ca = group.ca_comm
    if ca is not None and not ca.disabled and ca.should_custom_ar(x):
        return False
    return group._resolve_outplace_all_reduce_method(x) in (None, "pynccl")


def reduce_scatter_gemm_rows_ag_supported(
    group: Optional[GroupCoordinator], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    return _token_split_shapes_ok(
        group, x, weight, UNPOOL_SCATTER_MIN_TOKENS
    ) and _stock_sum_is_nccl(group, x)


def reduce_scatter_gemm_rows_ag(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    m_local = x.shape[0] // group.world_size
    summed = torch.empty(m_local, x.shape[1], dtype=x.dtype, device=x.device)
    group.reduce_scatter_tensor(summed, x)
    local = bf16_gemm_dispatch(summed, weight, None)
    out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    group.all_gather_into_tensor(out, local)
    return out
