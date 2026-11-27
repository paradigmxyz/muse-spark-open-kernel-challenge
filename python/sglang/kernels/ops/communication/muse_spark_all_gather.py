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

import functools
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
# Prefill-sized M on SM90 runs as a TP row split + NCCL all-gather
# (muse_spark_gemm_ag.gemm_rows_ag): the GEMM is compute bound there, so the
# split divides its FLOPs by the TP size, and each GPU receives the other
# ranks' rows over NVLink. Below these M the gather's latency and the per-rank
# full weight read eat the saving; the 8192-wide output costs twice the gather
# (measured crossover on H200).
_SM90_ROWS_SPLIT_MIN_TOKENS = {4096: 1024, 8192: 4096}
_VEC = 8


def _push_slot_tokens(n: int) -> int:
    """Rows of ``[M, n]`` BF16 within the custom all-reduce's per-direction size
    cap (16 MiB unless configured), so the push slot reserved for a split's
    gather (``projection_reserve_tokens``) stays within that cap."""
    return envs.SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB.get() * 1024 // (n * 2)


# SM90, gather inline after the slice GEMM (one push kernel). The 4096-wide
# pooler split beats the replicated GEMM at every M, up to the push slot (2048
# rows at the default cap) or the row split's measured crossover (~2500 rows on
# H200). The inline gather of the 8192-wide unpooler slices costs more than the
# replicated GEMM past 64 rows (measured crossover on H200).
_SM90_MAX_TOKENS = {4096: min(_push_slot_tokens(4096), 2500), 8192: 64}
# 8192-wide split whose gather the FFN boundary does inside its norm kernel
# (all_gather_norm_residual): it pays once the replicated GEMM is compute bound
# (past 512 rows; below, that GEMM is mostly a weight read), for every M that
# fits the push slot (1024 rows at the default cap), below the row split.
_SM90_FUSED_MIN_TOKENS = 513
_SM90_FUSED_MAX_TOKENS = min(
    _push_slot_tokens(8192), _SM90_ROWS_SPLIT_MIN_TOKENS[8192] - 1
)


@functools.lru_cache(maxsize=None)
def _projection_split_capability(capability: tuple[int, int]) -> bool:
    if capability == (10, 3):
        return True
    return (
        capability == (9, 0)
        and envs.SGLANG_ENABLE_MUSE_SPARK_SM90_PROJECTION_SPLIT.get()
    )


def projection_split_arch(device: torch.device | int) -> bool:
    """Whether this GPU splits the projections past the small-M range."""
    return _projection_split_capability(torch.cuda.get_device_capability(device))


def projection_max_tokens(world_size: int, n: int, device: torch.device | int) -> int:
    """Largest M whose ``[M, n]`` projection runs as slice GEMM + all-gather."""
    if world_size in (4, 8) and n in (4096, 8192) and projection_split_arch(device):
        if torch.cuda.get_device_capability(device) == (10, 3):
            return MAX_TOKENS
        return _SM90_MAX_TOKENS[n]
    return SMALL_PROJECTION_MAX_TOKENS


def fused_gather_tokens(world_size: int, n: int, device: torch.device | int) -> range:
    """M whose ``[M, n]`` split pays only if the consumer gathers the slice itself."""
    if (
        world_size in (4, 8)
        and n == 8192
        and torch.cuda.get_device_capability(device) == (9, 0)
        and projection_split_arch(device)
    ):
        return range(_SM90_FUSED_MIN_TOKENS, _SM90_FUSED_MAX_TOKENS + 1)
    return range(0)


def projection_reserve_tokens(world_size: int, n: int, device) -> int:
    """Largest M of either split: the rows the push slot must hold."""
    return max(
        projection_max_tokens(world_size, n, device),
        max(fused_gather_tokens(world_size, n, device), default=0),
    )


def rows_split_min_tokens(
    world_size: int, n: int, device: torch.device | int
) -> Optional[int]:
    """Smallest M whose ``[M, n]`` projection runs as a TP row split, else None."""
    if (
        world_size in (4, 8)
        and n in (4096, 8192)
        and torch.cuda.get_device_capability(device) == (9, 0)
        and projection_split_arch(device)
    ):
        return _SM90_ROWS_SPLIT_MIN_TOKENS[n]
    return None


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


def all_gather_supported(
    comm: Optional[CustomAllReduceV2], num_rows: int, n: int, dtype: torch.dtype
) -> bool:
    """Whether ``all_gather`` can assemble ``[num_rows, n]`` in one push.

    Capacity and layout only; callers add their own size policy.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    return (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size >= 2
        and dtype == torch.bfloat16
        and num_rows >= 1
        and n % (comm.world_size * _VEC) == 0
        and num_rows * n * 2 <= comm.max_push_size
        and comm.config.num_push_blocks >= 2
    )


def gemm_ag_supported(
    comm: Optional[CustomAllReduceV2],
    x: torch.Tensor,
    weight: torch.Tensor,
    fused_gather: bool = False,
) -> bool:
    """``fused_gather``: the consumer gathers the slice in its own kernel."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    m, k = x.shape
    n = weight.shape[0]
    return (
        all_gather_supported(comm, m, n, x.dtype)
        and (
            m <= projection_max_tokens(comm.world_size, n, x.device)
            or (fused_gather and m in fused_gather_tokens(comm.world_size, n, x.device))
        )
        and weight.shape[1] == k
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
