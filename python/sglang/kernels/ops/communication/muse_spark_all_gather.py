"""Multicast all-gather of bf16 column slices through the CustomAllReduceV2 push workspace.

``out[:, rank slice] = local`` (+ b) (+ c) for every rank's ``[M, N / world]``
slice: one kernel multicast-stores the slice into every peer's push workspace
and Lamport-spins the full rows together. Any TP world size; needs the plane's
multicast mapping. The column-parallel projection that produces the slices
lives in ``sglang.srt.layers.communication.muse_spark_gemm_ag``.

One launch gathers at most one phase half of the plane; ``all_gather`` splits
larger row counts. Large gathers unicast to the peers instead of multicasting.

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
                and torch.cuda.get_device_capability(x.device) == (10, 3)
            )
        )
        and weight.shape[1] == k
        and n % (comm.world_size * _VEC) == 0
        and m * n * 2 <= comm.max_push_size
        and comm.config.num_push_blocks >= 2
        and weight.is_contiguous()
    )


def gather_supported(comm: CustomAllReduceV2, n: int) -> bool:
    """Whether ``all_gather`` can assemble ``[M, n]`` bf16 rows of any M on
    ``comm``, an enabled multicast plane of at least two ranks."""
    return (
        n % (comm.world_size * _VEC) == 0
        and comm.config.num_push_blocks >= 2
        and max_rows_per_launch(comm, n) >= 1
    )


def max_rows_per_launch(comm: CustomAllReduceV2, n: int) -> int:
    """Rows of width ``n`` one gather launch can stage (one phase half)."""
    return comm.max_push_size * comm.world_size // (n * 2)


def all_gather(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    out: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out[:, rank slice] = local`` gathered from every rank, (+ b) (+ c)."""
    module = _jit_module(out.shape[1], comm.world_size)
    local = local.contiguous()
    num_rows = out.shape[0]
    step = max_rows_per_launch(comm, out.shape[1])
    if num_rows <= step:
        module.run(comm.obj, local, b, c, out)
        return out
    for start in range(0, num_rows, step):
        end = min(start + step, num_rows)
        module.run(
            comm.obj,
            local[start:end],
            None if b is None else b[start:end],
            None if c is None else c[start:end],
            out[start:end],
        )
    return out
