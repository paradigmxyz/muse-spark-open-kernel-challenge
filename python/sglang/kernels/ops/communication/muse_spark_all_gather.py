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
LARGE_M_CAPABILITIES = ((9, 0), (10, 3))
_large_m_disabled = False
def disable_large_m_projection() -> None:
    global _large_m_disabled
    _large_m_disabled = True
_pooler_extension_disabled = False
def disable_pooler_extension() -> None:
    global _pooler_extension_disabled
    _pooler_extension_disabled = True
def large_m_projection_supported(device: Optional[torch.device] = None) -> bool:
    from sglang.srt.environ import envs
    if _large_m_disabled:
        return False
    capability = torch.cuda.get_device_capability(device)
    if (
        capability == (9, 0)
        and not envs.SGLANG_ENABLE_MUSE_SPARK_GEMM_AG_HOPPER.get()
    ):
        return False
    return capability in LARGE_M_CAPABILITIES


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


STOCK_LARGE_M_CAPABILITY = (10, 3)
def large_m_projection_allowed(device: Optional[torch.device], num_requests: Optional[int]) -> bool:
    if torch.cuda.get_device_capability(device) == STOCK_LARGE_M_CAPABILITY:
        return large_m_projection_supported(device)
    return large_m_projection_supported(device) and num_requests is not None and num_requests >= 1
EXTENSION_MAX_TOKENS = {4096: 1024, 8192: 64}
def projection_max_tokens(n: int, device: Optional[torch.device] = None) -> int:
    if torch.cuda.get_device_capability(device) == STOCK_LARGE_M_CAPABILITY:
        return MAX_TOKENS
    cap = EXTENSION_MAX_TOKENS.get(n, 0)
    return min(cap, MAX_TOKENS) if _pooler_extension_disabled else cap
def gemm_ag_supported(
    comm: Optional[CustomAllReduceV2],
    x: torch.Tensor,
    weight: torch.Tensor,
    num_requests: Optional[int] = None,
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
        m >= 1
        and (
            m <= SMALL_PROJECTION_MAX_TOKENS
            or (
                comm.world_size in (4, 8)
                and n in (4096, 8192)
                and m <= projection_max_tokens(n, x.device)
                and large_m_projection_allowed(x.device, num_requests)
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
