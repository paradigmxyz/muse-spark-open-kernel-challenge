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
# Max tokens above SMALL_PROJECTION_MAX_TOKENS for sliced pooler / unpooler, by capability and output width.
# (9, 0): measured on 8 H200s (TP8): N=4096 wins through 512; N=8192 wins through 128
# (10.2 vs 19.0 us at 32, 17.6 vs 20.6 us at 128) and loses at 256 (27.4 vs 26.3 us).
_SLICED_PROJECTION_MAX_TOKENS = {
    (10, 3): {4096: MAX_TOKENS, 8192: MAX_TOKENS},
    (9, 0): {4096: MAX_TOKENS, 8192: 128},
}


def sliced_projection_widths(device: Optional[torch.device] = None) -> tuple:
    return tuple(
        _SLICED_PROJECTION_MAX_TOKENS.get(
            torch.cuda.get_device_capability(device), {}
        ).keys()
    )


def sliced_projection_max_tokens(
    width: int, device: Optional[torch.device] = None
) -> int:
    return _SLICED_PROJECTION_MAX_TOKENS.get(
        torch.cuda.get_device_capability(device), {}
    ).get(width, 0)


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
    any_width: bool = False,
) -> bool:
    """``any_width``: slice above SMALL_PROJECTION_MAX_TOKENS at every width, for a
    projection whose weight read outweighs its gather at every M up to MAX_TOKENS."""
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
    return (
        1 <= m <= MAX_TOKENS
        and (
            m <= SMALL_PROJECTION_MAX_TOKENS
            or (
                comm.world_size in (4, 8)
                and (any_width or m <= sliced_projection_max_tokens(n, x.device))
            )
        )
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
