"""Multicast all-gather of bf16 column slices through the CustomAllReduceV2 push workspace.

``out[:, rank slice] = local`` (+ b) (+ c) for every rank's ``[M, N / world]``
slice: one kernel multicast-stores the slice into every peer's push workspace
and Lamport-spins the full rows together. Any TP world size; needs the plane's
multicast mapping. The column-parallel projection that produces the slices
lives in ``sglang.srt.layers.communication.muse_spark_gemm_ag``.

Unlike ``communication.gemm_ag`` (Kimi-K3), whose producer fuses the GEMV for
one fixed TP8 shape, this gathers slices an external GEMM already computed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

SMALL_PROJECTION_MAX_TOKENS = 8
MAX_TOKENS = 512
_VEC = 8


@cache_once
def _jit_module(n: int, world_size: int) -> Module:
    # sm_90 polls several vectors per thread and widens big launches (all_gather.cuh kIlpPoll); other GPUs keep
    # the one-vector loop.
    ilp_poll = torch.cuda.get_device_capability() == (9, 0)
    args = make_cpp_args(n, world_size, is_arch_support_pdl(), ilp_poll)
    return load_jit(
        "muse_spark_all_gather",
        *args,
        cuda_files=["muse_spark/all_gather.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGather<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def _row_slice_arch(device, hopper: bool) -> bool:
    capability = torch.cuda.get_device_capability(device)
    return capability == (10, 3) or (hopper and capability == (9, 0))


def gemm_ag_supported(
    comm: Optional[CustomAllReduceV2],
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    hopper: bool = False,
) -> bool:
    """Whether ``gemm_ag`` can run. Past ``SMALL_PROJECTION_MAX_TOKENS`` rows only the 4096 / 8192-wide TP4 / TP8
    projections qualify, on B300, and on Hopper (sm_90) when the caller passes ``hopper=True``. B300 stops at
    ``MAX_TOKENS`` rows that fit one push slot; Hopper has no row limit."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or comm.world_size < 2
    ):
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    m, k = x.shape
    n = weight.shape[0]
    row_slice = (
        comm.world_size in (4, 8)
        and n in (4096, 8192)
        and _row_slice_arch(x.device, hopper)
    )
    # sm_90 gathers a batch of any size, as several launches (``all_gather``): prefill takes the decode route.
    # Only with the workspace ``reserve_projection_workspace`` asks for, where one launch covers MAX_TOKENS rows or
    # more; on smaller slots a large batch would split into hundreds of launches, so it keeps the replicated GEMM.
    in_pieces = (
        row_slice
        and hopper
        and torch.cuda.get_device_capability(x.device) == (9, 0)
        and rows_per_launch(comm, n) >= MAX_TOKENS
    )
    return (
        1 <= m
        and (
            m <= SMALL_PROJECTION_MAX_TOKENS
            or (m <= MAX_TOKENS and row_slice)
            or in_pieces
        )
        and weight.shape[1] == k
        and n % (comm.world_size * _VEC) == 0
        and (m * n * 2 <= comm.max_push_size or in_pieces)
        and comm.config.num_push_blocks >= 2
        and weight.is_contiguous()
    )


def rows_per_launch(comm: CustomAllReduceV2, n: int) -> int:
    """Rows of an ``[M, n]`` gather that fit one phase half of the push workspace (the kernel's host check)."""
    return comm.max_push_size * comm.world_size // (n * 2)


def all_gather(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    out: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out[:, rank slice] = local`` gathered from every rank, (+ b) (+ c).

    A batch larger than one phase half of the push workspace (its ``world`` slots: 4096 rows of N = 8192 at TP8 with
    the 8 MiB slots reserved for ``MAX_TOKENS``) runs as several launches over row ranges, so no workspace is added.
    """
    run = _jit_module(out.shape[1], comm.world_size).run
    local = local.contiguous()
    # ``gemm_ag_supported`` admits a batch that fits one slot, or (sm_90) pieces of MAX_TOKENS rows or more; anything
    # else reaches the kernel's own capacity check.
    num_rows, rows = out.shape[0], max(1, rows_per_launch(comm, out.shape[1]))
    if num_rows <= rows:
        run(comm.obj, local, b, c, out)
        return out
    # Row pieces are contiguous views, and every rank cuts the same ones.
    for start in range(0, num_rows, rows):
        rows_here = slice(start, start + rows)
        run(
            comm.obj,
            local[rows_here],
            None if b is None else b[rows_here],
            None if c is None else c[rows_here],
            out[rows_here],
        )
    return out
