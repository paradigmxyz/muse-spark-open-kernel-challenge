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
# Devices that column-slice the replicated 4096/8192-wide projections, with the
# row count up to which they do (B300: MAX_TOKENS; H200: also the later-turn
# extend sizes below the row-split prefill path); elsewhere only up to
# SMALL_PROJECTION_MAX_TOKENS.
_WIDE_PROJECTION_MAX_TOKENS = {(9, 0): 2048, (10, 3): MAX_TOKENS}


def wide_projection_supported(device=None) -> bool:
    return torch.cuda.get_device_capability(device) in _WIDE_PROJECTION_MAX_TOKENS


def wide_projection_max_tokens(device=None) -> int:
    """Rows up to which this device column-slices the wide projections (0: none)."""
    return _WIDE_PROJECTION_MAX_TOKENS.get(torch.cuda.get_device_capability(device), 0)


# Threads per block of the gather kernel. Its grid is bound to the plane's
# counters (one per push block), so above ``_BLOCK_THREADS[0] * (blocks - 1)``
# vectors every thread strides over several; wider blocks keep that loop short.
_BLOCK_THREADS = (128, 256, 512, 1024)


def _block_threads(num_vecs: int, num_push_blocks: int) -> int:
    for threads in _BLOCK_THREADS:
        if -(-num_vecs // threads) <= num_push_blocks - 1:
            return threads
    return _BLOCK_THREADS[-1]


@cache_once
def _jit_module(n: int, world_size: int, block_threads: int) -> Module:
    args = make_cpp_args(n, world_size, block_threads, is_arch_support_pdl())
    return load_jit(
        "muse_spark_all_gather",
        *args,
        cuda_files=["muse_spark/all_gather.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGather<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def gemm_ag_supported(
    comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor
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
        1 <= m
        and (
            m <= SMALL_PROJECTION_MAX_TOKENS
            or (
                comm.world_size in (4, 8)
                and n in (4096, 8192)
                and m <= wide_projection_max_tokens(x.device)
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
    block_threads = _block_threads(
        out.shape[0] * out.shape[1] // _VEC, comm.config.num_push_blocks
    )
    _jit_module(out.shape[1], comm.world_size, block_threads).run(
        comm.obj, local.contiguous(), b, c, out
    )
    return out
