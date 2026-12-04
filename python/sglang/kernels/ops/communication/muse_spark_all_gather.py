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

from typing import TYPE_CHECKING, Optional, Sequence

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
# (device capability, TP world size) -> row bound per output width, for the
# setups where slice GEMM + all-gather was measured against the replicated GEMM.
_SPLIT_MAX_TOKENS = {
    ((10, 3), 4): {4096: MAX_TOKENS, 8192: MAX_TOKENS},
    ((10, 3), 8): {4096: MAX_TOKENS, 8192: MAX_TOKENS},
    # SM90 pays the [M, N] gather inline (the deferred gather needs SM10x);
    # on H200 the 8192-wide gather outgrows the GEMM saving past 64 rows.
    ((9, 0), 8): {4096: MAX_TOKENS, 8192: 64},
}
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


def _split_bounds(world_size: int, device: Optional[torch.device]) -> dict[int, int]:
    key = (torch.cuda.get_device_capability(device), world_size)
    return _SPLIT_MAX_TOKENS.get(key, {})


def splits_projections(world_size: int, device: Optional[torch.device] = None) -> bool:
    """Whether this arch and TP size split projections past the small-M range."""
    return bool(_split_bounds(world_size, device))


def projection_max_tokens(
    world_size: int, n: int, device: Optional[torch.device] = None
) -> int:
    """Largest M that runs as slice GEMM + all-gather instead of a replicated GEMM."""
    return _split_bounds(world_size, device).get(n, SMALL_PROJECTION_MAX_TOKENS)


def projection_push_bytes(
    world_size: int, widths: Sequence[int], device: Optional[torch.device] = None
) -> int:
    """Push slot bytes the split projections of these output widths gather; 0 if none."""
    bounds = _split_bounds(world_size, device)
    return max((bounds[n] * n * 2 for n in widths if n in bounds), default=0)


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
        1 <= m <= projection_max_tokens(comm.world_size, n, x.device)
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
