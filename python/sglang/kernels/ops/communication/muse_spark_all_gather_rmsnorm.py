"""Multicast all-gather fused with weighted RMSNorm (pre_expert_norm)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.communication.muse_spark_all_gather import MAX_TOKENS

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

_VEC = 8


@cache_once
def _jit_module(hidden_size: int, world_size: int) -> Module:
    args = make_cpp_args(hidden_size, world_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_all_gather_rmsnorm",
        *args,
        cuda_files=["muse_spark/all_gather_rmsnorm.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGatherRmsNorm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def precompile_all_gather_rmsnorm(hidden_size: int = 4096, world_size: int = 8) -> None:
    if (
        world_size in (4, 8)
        and hidden_size > 0
        and hidden_size % 2048 == 0
        and hidden_size % (world_size * _VEC) == 0
    ):
        _jit_module(hidden_size, world_size)


def all_gather_rmsnorm_supported(
    comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or comm.world_size not in (4, 8)
        or not (1 <= num_tokens <= MAX_TOKENS)
        or hidden_size <= 0
        or hidden_size % 2048 != 0
        or hidden_size % (comm.world_size * _VEC) != 0
        or num_tokens * hidden_size * 2 > comm.max_push_size
        or comm.config.num_push_blocks < 2
    ):
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability(comm.device)[0] >= 9


def all_gather_rmsnorm(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather ``local [M, H / world]`` across TP ranks and apply weighted RMSNorm."""
    num_tokens = local.shape[0]
    hidden_size = weight.shape[0]
    if out is None:
        out = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device=local.device)
    w_bf16 = (
        weight
        if weight.dtype == torch.bfloat16 and weight.is_contiguous()
        else weight.to(torch.bfloat16).contiguous()
    )
    _jit_module(hidden_size, comm.world_size).run(
        comm.obj, local.contiguous(), w_bf16, out, float(eps)
    )
    return out
