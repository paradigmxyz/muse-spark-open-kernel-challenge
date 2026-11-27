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
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    SMALL_PROJECTION_MAX_TOKENS,
    all_gather,
    projection_max_tokens,
    projection_slot_tokens,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )


def reserve_projection_workspace(
    comm: Optional[CustomAllReduceV2], n: int, *, allow_sm90: bool = False
) -> None:
    """Reserve shared push storage during model construction, before capture.

    Keep the all-reduce thresholds and counter/launch geometry unchanged.
    The gather strides over its output using the existing counter capacity.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
    ):
        return
    max_tokens = projection_max_tokens(
        world_size=comm.world_size, n=n, device=comm.device, allow_sm90=allow_sm90
    )
    if max_tokens > SMALL_PROJECTION_MAX_TOKENS:
        rows = projection_slot_tokens(world_size=comm.world_size, max_tokens=max_tokens)
        comm.reserve_push_capacity(rows * n * 2)


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    return bf16_gemm_dispatch(x.contiguous(), w_slice, None)


@triton.jit
def _sum_partials_kernel(
    p_ptr,
    out_ptr,
    stride_p,
    stride_m,
    N: tl.constexpr,
    P: tl.constexpr,
    HALVES: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    ptr = p_ptr + row * stride_m + cols
    out = tl.load(ptr, mask=mask)
    for i in tl.static_range(1, P):
        out += tl.load(ptr + i * stride_p, mask=mask)
    if HALVES:  # hi + lo, each summed over the partials first
        lo = tl.load(ptr + N, mask=mask)
        for i in tl.static_range(1, P):
            lo += tl.load(ptr + N + i * stride_p, mask=mask)
        out += lo
    tl.store(out_ptr + row * N + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


def sum_partials(partials: torch.Tensor, halves: bool = False) -> torch.Tensor:
    """In-order sum of ``[P, M, N]`` FP32 split-K partials: BF16 rounded once, or with
    ``halves`` the FP32 ``hi + lo`` of the column halves."""
    p, m, n = partials.shape
    assert partials.stride(2) == 1 and partials.dtype == torch.float32
    n //= 1 + halves
    out = partials.new_empty((m, n), dtype=torch.float32 if halves else torch.bfloat16)
    _sum_partials_kernel[(m,)](
        partials,
        out,
        partials.stride(0),
        partials.stride(1),
        N=n,
        P=p,
        HALVES=halves,
        BLOCK=triton.next_power_of_2(n),
        USE_PDL=is_arch_support_pdl(),
        launch_pdl=is_arch_support_pdl(),
    )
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
    local = gemm_local(comm, x, weight)
    if out is None:
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    return all_gather(comm, local, out, b, c)
