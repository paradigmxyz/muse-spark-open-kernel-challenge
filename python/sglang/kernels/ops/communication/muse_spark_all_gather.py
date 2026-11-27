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
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

SMALL_PROJECTION_MAX_TOKENS = 8
MAX_TOKENS = 512
_VEC = 8
_POOLER_N = 4096
_UNPOOLER_N = 8192
# SM90 has no cluster boundary to defer the unpooler gather into, so the [M, N]
# gather is paid inline: on H200 TP8 the 4096-wide pooler still wins up to 512
# rows and the 8192-wide unpooler only up to 64 (sgl-project/sglang#45015).
_SM90_SPLIT_ENABLED = envs.SGLANG_MUSE_SPARK_SM90_PROJECTION_SPLIT.get()
_SM90_MAX_TOKENS = {
    _POOLER_N: min(
        max(envs.SGLANG_MUSE_SPARK_SM90_POOLER_MAX_TOKENS.get(), 0), MAX_TOKENS
    ),
    _UNPOOLER_N: min(
        max(envs.SGLANG_MUSE_SPARK_SM90_UNPOOLER_MAX_TOKENS.get(), 0), MAX_TOKENS
    ),
}


def projection_split_supported(device=None) -> bool:
    """Whether this GPU may run the pooler split beyond the small-M path."""
    capability = torch.cuda.get_device_capability(device)
    return capability == (10, 3) or (_SM90_SPLIT_ENABLED and capability == (9, 0))


def projection_max_tokens(world_size: int, n: int, device=None) -> int:
    """Largest M that runs as a slice GEMM plus all-gather, not a replicated GEMM."""
    if world_size in (4, 8) and n in (_POOLER_N, _UNPOOLER_N):
        capability = torch.cuda.get_device_capability(device)
        if capability == (10, 3):
            return MAX_TOKENS
        if _SM90_SPLIT_ENABLED and capability == (9, 0):
            return _SM90_MAX_TOKENS[n]
    return SMALL_PROJECTION_MAX_TOKENS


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
        max_tokens = projection_max_tokens(comm.world_size, n, x.device)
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
