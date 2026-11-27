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

# Largest row count at which splitting a replicated projection across the TP
# ranks and gathering the slices beats the replicated GEMM, per architecture
# and output width. An inline gather grows with the output width, so a wide
# output stops paying earlier than a narrow one. Anything not listed keeps
# the small-projection bound. The SM90 rows follow the H200 crossover reported
# in sgl-project/sglang#45015 and should be retuned from a serving profile.
_SPLIT_PROJECTION_ROWS = {
    (10, 3): {4096: MAX_TOKENS, 8192: MAX_TOKENS},
    (9, 0): {4096: MAX_TOKENS, 8192: 64},
}


def split_projection_arch(device: Optional[torch.device] = None) -> bool:
    """Whether this GPU has row bounds for split replicated projections."""
    return tuple(torch.cuda.get_device_capability(device)) in _SPLIT_PROJECTION_ROWS


def projection_max_tokens(
    device: Optional[torch.device], world_size: int, n: int
) -> int:
    """Rows up to which an n-wide replicated projection is split on device."""
    if world_size not in (4, 8):
        return SMALL_PROJECTION_MAX_TOKENS
    rows = _SPLIT_PROJECTION_ROWS.get(
        tuple(torch.cuda.get_device_capability(device)), {}
    )
    return max(SMALL_PROJECTION_MAX_TOKENS, rows.get(n, 0))


@cache_once
def _jit_module(n: int, world_size: int) -> Module:
    args = make_cpp_args(n, world_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_all_gather",
        *args,
        cuda_files=["muse_spark/all_gather.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGather<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def gemm_ag_supported(
    comm: Optional[CustomAllReduceV2],
    x: torch.Tensor,
    weight: torch.Tensor,
    max_tokens: Optional[int] = None,
) -> bool:
    """Whether ``x @ weight.T`` can be split across the TP ranks and gathered.

    ``max_tokens`` replaces the per-width row bound for a caller whose input is
    much wider than the Muse Spark projections the bounds were measured on.
    """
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
    if max_tokens is None:
        max_tokens = projection_max_tokens(x.device, comm.world_size, n)
    return (
        1 <= m <= max_tokens
        and weight.shape[1] == k
        and n % (comm.world_size * _VEC) == 0
        and m * n * 2 <= comm.max_push_size
        and comm.config.num_push_blocks >= 2
        and weight.is_contiguous()
    )


def all_gather(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    out: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out[:, rank slice] = local`` gathered from every rank, (+ b) (+ c)."""
    _jit_module(out.shape[1], comm.world_size).run(
        comm.obj, local.contiguous(), b, c, out
    )
    return out
