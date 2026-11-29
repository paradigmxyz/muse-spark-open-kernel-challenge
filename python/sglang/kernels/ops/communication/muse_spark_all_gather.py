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

import logging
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

logger = logging.getLogger(__name__)
SMALL_PROJECTION_MAX_TOKENS = 8
MAX_TOKENS = 512
_VEC = 8
_WIDE_BLOCK_THREADS = 512


def _sm90_collectives() -> bool:
    return envs.SGLANG_ENABLE_MUSE_SPARK_SM90_COLLECTIVES.get()


@cache_once
def _jit_module(n: int, world_size: int) -> Module:
    threads = _WIDE_BLOCK_THREADS if _sm90_collectives() else 128
    args = make_cpp_args(n, world_size, is_arch_support_pdl(), threads)
    return load_jit(
        "muse_spark_all_gather",
        *args,
        cuda_files=["muse_spark/all_gather.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGather<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def large_m_gemm_ag_arch_supported(device: torch.device | int) -> bool:
    capability = torch.cuda.get_device_capability(device)
    return capability == (10, 3) or (capability == (9, 0) and _sm90_collectives())


def agree_multicast(comm: Optional[CustomAllReduceV2], cpu_group) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.layers.muse_spark.muse_spark_rank_agree import all_ranks

    is_v2 = isinstance(comm, CustomAllReduceV2)
    local = is_v2 and not comm.disabled and comm.has_multicast
    agreed = all_ranks(local, cpu_group)
    if is_v2:
        comm.multicast_agreed = agreed
    if local and not agreed:
        logger.warning("Multicast is not up on every TP rank: gemm_ag paths off")
    return agreed


def multicast_ok(comm: CustomAllReduceV2) -> bool:
    if comm.multicast_agreed is None:
        return comm.has_multicast
    return comm.multicast_agreed


def gemm_ag_supported(
    comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not multicast_ok(comm)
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
                and n in ((2048, 4096, 8192) if _sm90_collectives() else (4096, 8192))
                and large_m_gemm_ag_arch_supported(x.device)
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
