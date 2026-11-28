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
# Archs that take the sliced GEMM + gather up to MAX_TOKENS, not SMALL_PROJECTION_MAX_TOKENS.
_LARGE_PROJECTION_CAPABILITIES = ((9, 0), (10, 3))


def large_projection_supported(device: Optional[torch.device] = None) -> bool:
    return torch.cuda.get_device_capability(device) in _LARGE_PROJECTION_CAPABILITIES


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


def _rms_norm_threads(n: int) -> int:
    return min(512, n // _VEC)


@cache_once
def _rms_norm_module(n: int, world_size: int) -> Module:
    args = make_cpp_args(n, world_size, _rms_norm_threads(n), is_arch_support_pdl())
    return load_jit(
        "muse_spark_all_gather_rms_norm",
        *args,
        cuda_files=["muse_spark/all_gather_rms_norm.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGatherRmsNorm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def gemm_ag_rms_norm_supported(
    comm: Optional[CustomAllReduceV2],
    x: torch.Tensor,
    weight: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
) -> bool:
    """Whether ``gemm_ag_rms_norm`` applies: ``gemm_ag``'s conditions plus a bf16 ``[N]`` norm weight."""
    n = weight.shape[0]
    threads = _rms_norm_threads(n)
    return (
        norm_weight is not None
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.shape == (n,)
        and norm_weight.is_contiguous()
        and threads % 32 == 0
        and n % (threads * _VEC) == 0
        and gemm_ag_supported(comm, x, weight)
    )


def gemm_ag_supported(
    comm: Optional[CustomAllReduceV2],
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    draft: bool = False,
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.runtime_context import get_platform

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
                # 2,048: a DFlash draft's projections alone (a target keeps stock's bits);
                # measured for its conv kernels, on Hopper only.
                and (
                    n in (4096, 8192) or draft and n == 2048 and get_platform().is_sm90
                )
                and large_projection_supported(x.device)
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


def all_gather_rms_norm(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``F.rms_norm`` of every rank's gathered ``local`` column slice, up to the fp32 sum-of-squares order."""
    _rms_norm_module(out.shape[1], comm.world_size).run(
        comm.obj, local.contiguous(), norm_weight, out, eps
    )
    return out
