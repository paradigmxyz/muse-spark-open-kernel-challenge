"""Multicast all-gather fused with the FFN norm-residual boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.communication.muse_spark_all_gather import push_capacity
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
    _cluster_launch_config,
    norm_residual_launch_config,
    sm90_cluster_size,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

_VEC = 8


@cache_once
def _supports_clusters() -> bool:
    return torch.cuda.get_device_capability()[0] >= 10
_sm90_allowed = False
_sm90_clusters = False
def allow_sm90_boundary(allowed: bool, *, clusters: bool = False) -> None:
    """Let sm_90 run the kernel: the one-CTA-per-row variant, and with `clusters` the cluster size muse_spark_norm_residual_jit.SM90_CLUSTER_RULES picks (1 without a rule)."""
    global _sm90_allowed, _sm90_clusters
    _sm90_allowed, _sm90_clusters = allowed, clusters
def _boundary_config(
    hidden_size: int, num_tokens: int, num_push_blocks: int
) -> Optional[tuple[int, int, bool]]:
    """(cluster size, threads, prefetch weights) for the kernel, or None when this part cannot run it."""
    if _supports_clusters():
        return norm_residual_launch_config(
            hidden_size=hidden_size, num_tokens=num_tokens
        )
    if _sm90_allowed and torch.cuda.get_device_capability()[0] == 9:
        cluster_size = (
            sm90_cluster_size(hidden_size, num_tokens) if _sm90_clusters else 1
        )
        while cluster_size > 1 and cluster_size * num_tokens > num_push_blocks:
            cluster_size //= 2
        return (cluster_size, *_cluster_launch_config(hidden_size, num_tokens, cluster_size))
    return None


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
        or num_tokens * hidden_size * 2 > push_capacity(comm)
    ):
        return False
    try:
        config = _boundary_config(hidden_size, num_tokens, comm.config.num_push_blocks)
    except RuntimeError:
        return False
    if config is None:
        return False
    cluster_size = config[0]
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
    config = _boundary_config(hidden_size, num_tokens, comm.config.num_push_blocks)
    assert config is not None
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
    return output, new_stream
