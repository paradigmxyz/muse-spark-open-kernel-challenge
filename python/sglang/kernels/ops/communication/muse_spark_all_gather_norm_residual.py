"""Multicast all-gather fused with the FFN norm-residual boundary."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
    _launch_config,
    norm_residual_launch_config,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

logger = logging.getLogger(__name__)

_VEC = 8
_fusion_logged = False


@cache_once
def _device_major() -> int:
    return torch.cuda.get_device_capability()[0]


def _fused_launch_config(hidden_size: int, num_tokens: int) -> tuple[int, int, bool]:
    if _device_major() >= 10:
        return norm_residual_launch_config(
            hidden_size=hidden_size, num_tokens=num_tokens
        )
    # The row kernel repeats that kernel's arithmetic, so the same threads per block
    # keep every sum in the same order and fusing the gather leaves the result
    # unchanged.
    threads, prefetch = _launch_config(hidden_size, num_tokens)
    return 1, threads, prefetch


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
        cuda_wrappers=[("run", f"MuseSparkAllGatherNormResidual<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def all_gather_norm_residual_supported(
    comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int
) -> bool:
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
        or num_tokens * hidden_size * 2 > comm.max_push_size
    ):
        return False
    if _device_major() < 9:
        return False
    try:
        cluster_size, _, _ = _fused_launch_config(hidden_size, num_tokens)
    except RuntimeError:
        return False
    if _device_major() < 10 and num_tokens > comm.config.num_push_blocks:
        return False
    return comm.config.num_push_blocks >= 2 and (
        cluster_size == 1 or num_tokens * cluster_size <= comm.config.num_push_blocks
    )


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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 normalized output and FP32 residual for the gathered branch."""
    num_tokens, hidden_size = stream.shape
    config = _fused_launch_config(hidden_size, num_tokens)
    output = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=stream.device
    )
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
    global _fusion_logged
    if not _fusion_logged:
        _fusion_logged = True
        major, minor = torch.cuda.get_device_capability()
        logger.info(
            "Using fused all-gather + norm-residual FFN boundary on sm_%d%d: "
            "rank=%d, tokens=%d, hidden_size=%d, cluster_size=%d, threads=%d",
            major,
            minor,
            comm.rank,
            num_tokens,
            hidden_size,
            config[0],
            config[1],
        )
    return output, new_stream
