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
# Rows by output width where the slice GEMM + gather beats the replicated projection on SM90; upstream's
# measurements on TP8 (sgl-project/sglang#45015), not re-tuned for TP4.
_SM90_MAX_TOKENS = {4096: MAX_TOKENS, 8192: 64}
# The split saves K x N weight bytes against an M x N gather, so on SM90 a weight at least this many times deeper
# than wide keeps it to MAX_TOKENS whatever its width. Both upstream crossovers fit (pooler K = 2N: 512 rows,
# unpooler K = N / 2: 64); the DFlash fc (K = 5N) measured 147 / 208 us saved per call at 128 / 256 rows on TP8.
_SM90_DEEP_WEIGHT_RATIO = 2
_VEC = 8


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


def projection_max_tokens(
    world_size: int, n: int, device: torch.device, *, k: Optional[int] = None
) -> int:
    if world_size in (4, 8) and n in (4096, 8192):
        capability = torch.cuda.get_device_capability(device)
        if capability == (10, 3):
            return MAX_TOKENS
        if capability == (9, 0):
            if k is not None and k >= _SM90_DEEP_WEIGHT_RATIO * n:
                return MAX_TOKENS
            return _SM90_MAX_TOKENS[n]
    return SMALL_PROJECTION_MAX_TOKENS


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
        1 <= m <= MAX_TOKENS
        and (
            m <= SMALL_PROJECTION_MAX_TOKENS
            or m <= projection_max_tokens(comm.world_size, n, x.device, k=k)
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
