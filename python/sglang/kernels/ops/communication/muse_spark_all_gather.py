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
MAX_TOKENS = 1024
_VEC = 8
SPLIT_PROJECTION_CAPABILITIES = ((9, 0), (10, 3))


def split_projection_arch_supported(device: torch.device) -> bool:
    """Whether projections of more than 8 tokens split over TP ranks on ``device``."""
    if device.type == "cuda" and device.index is not None:
        return _split_projection_supported_on(device.index)
    if device.type in ("cuda", "meta") and torch.cuda.is_available():
        return _split_projection_supported_on(torch.cuda.current_device())
    return False


@cache_once
def _split_projection_supported_on(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) in SPLIT_PROJECTION_CAPABILITIES


@cache_once
def _max_tokens(device_index: int) -> int:
    """Hopper gathers up to MAX_TOKENS rows; other GPUs keep upstream's 512."""
    return MAX_TOKENS if tuple(torch.cuda.get_device_capability(device_index)) == (9, 0) else 512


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


def gemm_ag_unsupported_reason(
    comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor
) -> Optional[str]:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or comm.world_size < 2
    ):
        return "no multicast custom all-reduce"
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2:
        return "not a 2-D bf16 input"
    m, k = x.shape
    n = weight.shape[0]
    cap = _max_tokens(x.device.index)
    if not 1 <= m <= cap:
        return f"token count outside 1..{cap}"
    if m > SMALL_PROJECTION_MAX_TOKENS and not (
        comm.world_size in (4, 8)
        and n in (4096, 8192)
        and split_projection_arch_supported(x.device)
    ):
        return f"over {SMALL_PROJECTION_MAX_TOKENS} tokens on this GPU or shape"
    if weight.shape[1] != k or n % (comm.world_size * _VEC) != 0:
        return "weight shape"
    if not weight.is_contiguous():
        return "non-contiguous weight"
    if m * n * 2 > comm.max_push_size:
        return "push workspace too small"
    if comm.config.num_push_blocks < 2:
        return "too few push blocks"
    return None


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
