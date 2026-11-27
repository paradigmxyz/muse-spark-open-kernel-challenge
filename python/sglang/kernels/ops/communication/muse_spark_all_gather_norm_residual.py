"""Bit-exact all-gather fused with the FFN norm-residual boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    gather_slot_bytes,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
    norm_residual_launch_config,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

_VEC = 8


@cache_once
def _device_capability() -> tuple[int, int]:
    return torch.cuda.get_device_capability()


def _supports_clusters() -> bool:
    return _device_capability()[0] >= 10


@cache_once
def _jit_module(
    hidden_size: int,
    world_size: int,
    config: tuple[int, int, bool],
    post_norm_is_input_scale: bool,
    has_post_weight: bool,
    has_gate: bool,
) -> Module:
    cluster_size, num_threads, prefetch_weights = config
    args = make_cpp_args(
        hidden_size,
        world_size,
        num_threads,
        cluster_size,
        is_arch_support_pdl(),
        post_norm_is_input_scale,
        prefetch_weights,
        has_post_weight,
        has_gate,
    )
    return load_jit(
        "muse_spark_all_gather_norm_residual",
        *args,
        cuda_files=["muse_spark/all_gather_norm_residual.cuh"],
        cuda_wrappers=[
            ("run", f"MuseSparkAllGatherNormResidual<{args}>::run"),
            ("preflight", f"MuseSparkAllGatherNormResidual<{args}>::preflight"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def all_gather_norm_residual_feasible(
    comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int
) -> bool:
    """Workspace, alignment and launch-geometry checks, independent of arch.

    Each rank's BF16 slice and readiness flags must fit one push slot.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or comm.world_size < 2
        or num_tokens <= 0
        or hidden_size % (comm.world_size * _VEC)
        or gather_slot_bytes(num_tokens, hidden_size, comm.world_size)
        > comm.max_push_size
    ):
        return False
    try:
        cluster_size, _, _ = norm_residual_launch_config(
            hidden_size=hidden_size, num_tokens=num_tokens
        )
    except RuntimeError:
        return False
    return comm.config.num_push_blocks >= 2 and (
        cluster_size == 1 or num_tokens * cluster_size <= comm.config.num_push_blocks
    )


def all_gather_norm_residual_supported(
    comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int
) -> bool:
    """Blackwell always; Hopper only for shapes the startup bitwise gate froze."""
    capability = _device_capability()
    if capability == (9, 0):
        from sglang.srt.environ import envs

        if not envs.SGLANG_ENABLE_MUSE_SPARK_HOPPER_UNPOOL_GATHER.get() or (
            (hidden_size, num_tokens)
            not in getattr(comm, "_muse_unpool_gather_shapes", ())
        ):
            return False
    elif not _supports_clusters():
        return False
    return all_gather_norm_residual_feasible(comm, num_tokens, hidden_size)


def all_gather_norm_residual_preflight(
    comm: CustomAllReduceV2,
    num_tokens: int,
    hidden_size: int,
    *,
    post_norm_is_input_scale: bool = False,
    post_weight: Optional[torch.Tensor] = None,
    pre_weight: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    **_,
) -> None:
    """Build/load the exact instantiation and validate its launch, without communicating."""
    for weight in (post_weight, pre_weight):
        if weight is not None and (
            weight.shape != (hidden_size,)
            or weight.dtype != torch.bfloat16
            or weight.device != torch.device(comm.device)
            or not weight.is_contiguous()
        ):
            raise ValueError(
                "Gather norm weights must be contiguous device BF16 vectors"
            )
    if (alpha is None) != (beta is None):
        raise ValueError("Gather alpha and beta must both be present or absent")
    if (
        alpha is not None
        and beta is not None
        and (
            alpha.shape != beta.shape
            or alpha.ndim != 1
            or alpha.numel() not in (1, hidden_size)
            or any(
                value.dtype != torch.float32
                or value.device != torch.device(comm.device)
                or not value.is_contiguous()
                for value in (alpha, beta)
            )
        )
    ):
        raise ValueError(
            "Gather alpha/beta must be matching contiguous device FP32 vectors"
        )
    config = norm_residual_launch_config(hidden_size=hidden_size, num_tokens=num_tokens)
    _jit_module(
        hidden_size,
        comm.world_size,
        config,
        post_norm_is_input_scale,
        post_weight is not None,
        alpha is not None,
    ).preflight()


def all_gather_norm_residual(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    stream: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    post_norm_is_input_scale: bool = False,
    post_weight: Optional[torch.Tensor] = None,
    pre_weight: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    new_stream: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return normalized BF16 output and FP32 residual.

    Preparation may supply outputs allocated before its cross-rank readiness
    vote. Serving keeps the original allocation and graph-capture behavior.
    """
    num_tokens, hidden_size = stream.shape
    config = norm_residual_launch_config(hidden_size=hidden_size, num_tokens=num_tokens)
    if output is None:
        output = torch.empty(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=stream.device
        )
    if new_stream is None:
        new_stream = torch.empty_like(stream)

    module = _jit_module(
        hidden_size,
        comm.world_size,
        config,
        post_norm_is_input_scale,
        post_weight is not None,
        alpha is not None,
    )
    module.run(
        comm.obj,
        local.contiguous(),
        stream,
        output,
        new_stream,
        post_weight,
        pre_weight,
        alpha,
        beta,
        post_eps,
        pre_eps,
    )
    return output, new_stream
