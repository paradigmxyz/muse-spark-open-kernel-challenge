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
HOPPER_PROJECTION_MAX_TOKENS = 64
HOPPER_WIDE_PROJECTION_MAX_TOKENS = 256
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
    if torch.version.cuda is None or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    m, k = x.shape
    n = weight.shape[0]
    hopper_tp8 = comm.world_size == 8 and n in (4096, 8192) and torch.cuda.get_device_capability(x.device) == (9, 0)
    max_rows = 2048
    wide = hopper_tp8 and HOPPER_PROJECTION_MAX_TOKENS < m <= max_rows
    ok = (
        1 <= m <= (max_rows if wide else MAX_TOKENS)
        and (
            m <= SMALL_PROJECTION_MAX_TOKENS
            or (
                comm.world_size in (4, 8)
                and n in (4096, 8192)
                and torch.cuda.get_device_capability(x.device) == (10, 3)
            )
            or (hopper_tp8 and (wide or m <= HOPPER_PROJECTION_MAX_TOKENS))
        )
        and weight.shape[1] == k
        and n % (comm.world_size * _VEC) == 0
        and min(m, HOPPER_WIDE_PROJECTION_MAX_TOKENS if wide else m) * n * 2
        <= comm.max_push_size * (comm.world_size if wide else 1)
        and comm.config.num_push_blocks >= 2
        and weight.is_contiguous()
    )
    return ok


def all_gather(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    out: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out[:, rank slice] = local`` gathered from every rank, (+ b) (+ c)."""
    run = _jit_module(out.shape[1], comm.world_size).run
    local = local.contiguous()
    rows = comm.max_push_size * comm.world_size // (out.shape[1] * 2)
    for i in range(0, out.shape[0], rows):
        r = slice(i, i + rows)
        run(comm.obj, local[r], b if b is None else b[r], c if c is None else c[r], out[r])
    return out
