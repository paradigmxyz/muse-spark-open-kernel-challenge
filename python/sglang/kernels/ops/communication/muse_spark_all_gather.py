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
# Rows the push workspace is always reserved for (the decode-shaped batches).
MAX_TOKENS = 512
# Per-rank budget for the reserved push workspace when it also covers a prefill chunk. The plane
# holds 2 * world slots of ``tokens * n`` bf16, and the gather addresses a rank's slots with 32-bit
# byte offsets, so the budget also keeps 2 * world * slot_bytes below 4 GiB.
PROJECTION_WORKSPACE_MAX_BYTES = 1 << 30
# Architectures where the column-parallel projection is enabled past SMALL_PROJECTION_MAX_TOKENS.
# Each rank reads 1 / world of the replicated weight, which pays wherever the full GEMM is bound by
# reading its weights: SM103 (B300) and SM90 (H100/H200).
_PROJECTION_ARCHS = ((10, 3), (9, 0))
# On SM90 the 8192-wide gather runs as its own kernel, and past this many rows it costs more than
# the sliced GEMM saves. The 4096-wide projection keeps the full bound.
_SM90_WIDE_MAX_TOKENS = 64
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


def projection_arch_enabled(device: Optional[torch.device] = None) -> bool:
    """Whether the large-token column-parallel projection is enabled on this GPU."""
    return torch.cuda.get_device_capability(device) in _PROJECTION_ARCHS


def projection_workspace_tokens(world_size: int, n: int, chunk_tokens: int = 0) -> int:
    """Rows to reserve push storage for: the decode bound, or a prefill chunk where it fits the budget."""
    fits = PROJECTION_WORKSPACE_MAX_BYTES // (2 * world_size * n * 2)
    return max(MAX_TOKENS, min(chunk_tokens, fits))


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
        m >= 1
        and (
            m <= SMALL_PROJECTION_MAX_TOKENS
            or (
                comm.world_size in (4, 8)
                and n in (4096, 8192)
                and projection_arch_enabled(x.device)
                and not (
                    n > 4096
                    and m > _SM90_WIDE_MAX_TOKENS
                    and torch.cuda.get_device_capability(x.device)[0] == 9
                )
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
