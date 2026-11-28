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
# Token limits for slicing a replicated projection, by output width. The
# Hopper limits follow the H200 TP8 cold-graph crossovers measured in upstream
# SGLang PR #45015 (pooler 4096 wins through M512; the unpooler 8192 loses from
# M128), as ported in AutoclickerI/muse-spark-open-kernels@85aed1f
# (Apache-2.0, ``projection_max_tokens``); here without its separate
# all_gather admission helper.
_SM90_MAX_TOKENS = {4096: MAX_TOKENS, 8192: 64}
FUSED_MAX_TOKENS = 256


def projection_max_tokens(world_size: int, n: int, device: torch.device) -> int:
    """Largest M for which ``x @ weight.T`` runs as a slice + gather."""
    if world_size in (4, 8) and n in (4096, 8192):
        capability = torch.cuda.get_device_capability(device)
        if capability == (10, 3):
            return MAX_TOKENS
        if capability == (9, 0):
            return _SM90_MAX_TOKENS[n]
    return SMALL_PROJECTION_MAX_TOKENS


def gather_gemm_arch_supported(device: torch.device) -> bool:
    """Whether replicated projections run sliced + gathered above M8."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability(
        device
    ) in ((9, 0), (10, 3))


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
    comm: Optional[CustomAllReduceV2],
    x: torch.Tensor,
    weight: torch.Tensor,
    fused: bool = False,
) -> bool:
    """``fused``: the gather is absorbed by the consumer, which raises the token limit to FUSED_MAX_TOKENS."""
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
    limit = projection_max_tokens(comm.world_size, n, x.device)
    if fused:
        limit = max(limit, FUSED_MAX_TOKENS)
    return (
        1 <= m <= limit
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


@cache_once
def _jit_module_rms_norm(n: int, world_size: int) -> Module:
    args = make_cpp_args(n, world_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_all_gather_rms_norm",
        *args,
        cuda_files=["muse_spark/all_gather.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGatherRMSNorm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def prepare_gather_gemm(widths: tuple, world_size: int, rms_norm_widths: tuple = ()) -> None:
    """Build the gather kernels at load, so no nvcc build lands in CUDA-graph capture."""
    for n in widths:
        _jit_module(n, world_size)
    for n in rms_norm_widths:
        _jit_module_rms_norm(n, world_size)


def all_gather_rms_norm(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    out: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``out = rms_norm(gather(local)) * norm_weight``; rounds as ``F.rms_norm`` does."""
    _jit_module_rms_norm(out.shape[1], comm.world_size).run(
        comm.obj, local.contiguous(), norm_weight, eps, out
    )
    return out
