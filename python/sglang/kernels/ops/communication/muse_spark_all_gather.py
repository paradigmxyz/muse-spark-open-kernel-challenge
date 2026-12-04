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
# Hopper has no fused gather-norm boundary, so the gather is a separate kernel:
# the 1 / world weight read wins over the replicated projection up to this M,
# and only while the weight read (proportional to K) outweighs the gathered
# activation traffic (proportional to M); on H200 TP8 the K=4096 projection
# stops winning between M=128 and M=256, the K=8192 one still wins at M=256.
SM90_PROJECTION_MAX_TOKENS = 256
SM90_MIN_K_PER_TOKEN = 32
_VEC = 8


def projection_gather_arch(device: Optional[torch.device] = None) -> bool:
    """Architectures where large-M Muse projections run column-parallel + gather."""
    capability = torch.cuda.get_device_capability(device)
    return capability == (10, 3) or capability[0] == 9


def projection_gather_max_tokens(
    device: Optional[torch.device] = None, k: Optional[int] = None
) -> int:
    """Largest M the large-M projection gather is used for on this device.

    Without ``k`` this is the bound across all projections (buffer sizing).
    """
    if torch.cuda.get_device_capability(device)[0] == 9:
        if k is None:
            return SM90_PROJECTION_MAX_TOKENS
        return min(SM90_PROJECTION_MAX_TOKENS, k // SM90_MIN_K_PER_TOKEN)
    return MAX_TOKENS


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
            or (
                comm.world_size in (4, 8)
                and n in (4096, 8192)
                and projection_gather_arch(x.device)
                and m <= projection_gather_max_tokens(x.device, k)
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
