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
DENSE_PUSH_SLOTS = False
_SLOT_ALIGN = 1024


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


def _capability_gathers(device: torch.device, m: int, sm90_max_tokens: int) -> bool:
    """(10, 3) at any m; (9, 0) only up to `sm90_max_tokens` rows (0: never, as in stock)."""
    capability = torch.cuda.get_device_capability(device)
    return capability == (10, 3) or (capability == (9, 0) and m <= sm90_max_tokens)
def push_capacity(comm: CustomAllReduceV2) -> int:
    """Bytes of gathered rows the push plane takes: one slot, or with DENSE_PUSH_SLOTS the whole phase half."""
    return comm.max_push_size * comm.world_size if DENSE_PUSH_SLOTS else comm.max_push_size
def push_reserve_bytes(comm: CustomAllReduceV2, n: int, max_tokens: int) -> int:
    """Per-slot push bytes to reserve for `max_tokens` gathered rows of width `n`."""
    nbytes = max_tokens * n * 2
    if DENSE_PUSH_SLOTS:
        nbytes = -(-(-(-nbytes // comm.world_size)) // _SLOT_ALIGN) * _SLOT_ALIGN
    return nbytes
def _max_rows(device: torch.device, sm90_max_tokens: int) -> int:
    """Rows the gather takes: `MAX_TOKENS`, and on (9, 0) up to `sm90_max_tokens` when that is larger (the push workspace is reserved for it)."""
    if torch.cuda.get_device_capability(device) == (9, 0):
        return max(MAX_TOKENS, sm90_max_tokens)
    return MAX_TOKENS
def gemm_ag_supported(
    comm: Optional[CustomAllReduceV2],
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    sm90_max_tokens: int = 0,
) -> bool:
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
        1 <= m <= _max_rows(x.device, sm90_max_tokens)
        and (
            m <= SMALL_PROJECTION_MAX_TOKENS
            or (
                comm.world_size in (4, 8)
                and n in (4096, 8192)
                and _capability_gathers(x.device, m, sm90_max_tokens)
            )
        )
        and weight.shape[1] == k
        and n % (comm.world_size * _VEC) == 0
        and m * n * 2 <= push_capacity(comm)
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
