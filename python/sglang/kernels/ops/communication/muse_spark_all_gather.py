"""Multicast all-gather of bf16 column slices through the CustomAllReduceV2 push workspace.

``out[:, rank slice] = local`` (+ b) (+ c) for every rank's ``[M, N / world]``
slice: one kernel multicast-stores the slice into every peer's push workspace
and Lamport-spins the full rows together. Any TP world size; needs the plane's
multicast mapping. The column-parallel projection that produces the slices
lives in ``sglang.srt.layers.communication.muse_spark_gemm_ag``.

Unlike ``communication.gemm_ag`` (Kimi-K3), whose producer fuses the GEMV for
one fixed TP8 shape, this gathers slices an external GEMM already computed.
``all_gather_rms_norm`` gathers the same way and RMS-normalizes each full row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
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
_VEC = 8


@cache_once
def _jit_module(n: int, world_size: int) -> Module:
    args = make_cpp_args(n, world_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_all_gather",
        *args,
        cuda_files=["muse_spark/all_gather.cuh"],
        cuda_wrappers=[
            ("run", f"MuseSparkAllGather<{args}>::run"),
            ("run_rms_norm", f"MuseSparkAllGather<{args}>::run_rms_norm"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def projection_split_max_bytes(device: Optional[torch.device] = None) -> int:
    """Largest gathered ``[M, N]`` bf16 output split above the small bound.

    B300 splits every ``M <= MAX_TOKENS``. Hopper gathers through the same push
    workspace up to ``SGLANG_MUSE_SPARK_SM90_PROJECTION_SPLIT_MAX_KB``, which
    the model reserves; a byte bound gives the 4096-wide pooler twice the
    tokens of the 8192-wide unpooler for the same gather. 0 elsewhere, ROCm
    included (MI200 also reports capability (9, 0)).
    """
    if is_hip_runtime():
        return 0
    capability = torch.cuda.get_device_capability(device)
    if capability == (10, 3):
        return MAX_TOKENS * 8192 * 2
    if capability == (9, 0):
        return envs.SGLANG_MUSE_SPARK_SM90_PROJECTION_SPLIT_MAX_KB.get() * 1024
    return 0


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
                and m * n * 2 <= projection_split_max_bytes(x.device)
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


def all_gather_rms_norm_supported(n: int, weight: torch.Tensor) -> bool:
    """Row widths the norm kernel covers with one 16-byte vector per thread."""
    return (
        n % (32 * _VEC) == 0
        and n // _VEC <= 1024
        and weight.dtype == torch.bfloat16
        and weight.shape == (n,)
        and weight.is_contiguous()
    )


def all_gather_rms_norm(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    out: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``out = F.rms_norm(gathered rows, (N,), weight, eps)``, PyTorch's arithmetic.

    rstd = rsqrt(mean(x * x) + eps) and out = weight * (rstd * x), in FP32 per row;
    only the order of the row sum differs. Callers guard with
    ``all_gather_rms_norm_supported``.
    """
    _jit_module(out.shape[1], comm.world_size).run_rms_norm(
        comm.obj, local.contiguous(), weight, out, eps
    )
    return out
