"""Column-parallel bf16 GEMM + all-gather for a replicated projection.

Above 512 rows, bounded multicast gathers on a side stream overlap the next
local GEMM chunk, so workspace use stays at the decode reservation.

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
    large_gemm_ag_enabled,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

LARGE_GEMM_MAX_TOKENS = 2048
_LARGE_GATHER_STREAMS = {}


def _large_gather_stream(device: torch.device) -> torch.cuda.Stream:
    key = (device.type, device.index)
    if key not in _LARGE_GATHER_STREAMS:
        _LARGE_GATHER_STREAMS[key] = torch.cuda.Stream(device=device)
    return _LARGE_GATHER_STREAMS[key]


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
        if large_gemm_ag_enabled():
            _large_gather_stream(comm.device)


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    x = x.contiguous()
    from sglang.kernels.ops.gemm.muse_spark_slice_gemm import (
        slice_gemm,
        slice_gemm_supported,
    )

    # Measured per shape: the slice GEMM wins on the pooler [512, 8192] from
    # m>=24 and on the unpooler [1024, 4096] at m<=16; every other shape keeps
    # the TG2 / dispatch chain.
    if slice_gemm_supported(x, w_slice) and (
        (w_slice.shape[0] == 512 and x.shape[0] >= 24)
        or (w_slice.shape[0] == 1024 and x.shape[0] <= 16)
    ):
        return slice_gemm(x, w_slice)
    if x.shape[0] in (8, 16, 24, 32):
        from sglang.kernels.ops.gemm.muse_spark_local_tg2 import tg2_local

        local = tg2_local(x, w_slice)
        if local is not None:
            return local
    return bf16_gemm_dispatch(x, w_slice, None)


def _gemm_ag_large(
    comm: CustomAllReduceV2,
    x: torch.Tensor,
    weight: torch.Tensor,
    b: Optional[torch.Tensor],
    c: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    """Pipeline bounded multicast gathers with the following local GEMM chunk."""
    x = x.contiguous()
    m = x.shape[0]
    n = weight.shape[0]
    if out is None:
        out = torch.empty(m, n, dtype=x.dtype, device=x.device)
    main_stream = torch.cuda.current_stream(x.device)
    gather_stream = _large_gather_stream(x.device)
    gather_rows = min(LARGE_GEMM_MAX_TOKENS, comm.max_push_size // (n * 2))
    assert gather_rows >= 1
    local_outputs = []
    num_blocks = (m + LARGE_GEMM_MAX_TOKENS - 1) // LARGE_GEMM_MAX_TOKENS
    block_tokens = (m + num_blocks - 1) // num_blocks
    for m0 in range(0, m, block_tokens):
        m1 = min(m, m0 + block_tokens)
        local = gemm_local(comm, x[m0:m1], weight)
        local_outputs.append(local)
        gather_stream.wait_stream(main_stream)
        with torch.cuda.stream(gather_stream):
            for g0 in range(m0, m1, gather_rows):
                g1 = min(m1, g0 + gather_rows)
                all_gather(
                    comm,
                    local[g0 - m0 : g1 - m0],
                    out[g0:g1],
                    b[g0:g1] if b is not None else None,
                    c[g0:g1] if c is not None else None,
                )
    main_stream.wait_stream(gather_stream)
    return out


def gemm_ag(
    comm: CustomAllReduceV2,
    x: torch.Tensor,
    weight: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``x @ weight.T (+ b) (+ c)``; ``weight`` is the FULL replicated [N, K]."""
    if x.shape[0] > MAX_TOKENS:
        return _gemm_ag_large(comm, x, weight, b, c, out)
    local = gemm_local(comm, x, weight)
    if out is None:
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    return all_gather(comm, local, out, b, c)
