"""Multicast all-gather (or one-shot all-reduce) fused with a norm-residual boundary.

The gather form takes each rank's ``[M, H / world]`` column slice (the deferred
unpooler gather); the reduce form takes each rank's ``[M, H]`` partial sums (a
row-parallel projection's all-reduce, e.g. ``o_proj``) and sums them in rank order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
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
def _supports_clusters() -> bool:
    # Thread-block clusters and DSMEM need SM90+; non-portable size 16 is opted into at launch.
    return torch.cuda.get_device_capability()[0] >= 9


@cache_once
def _jit_module(
    hidden_size: int,
    world_size: int,
    config: tuple[int, int, bool],
    post_norm_is_input_scale: bool,
    has_post_weight: bool,
    has_gate: bool,
    reduce: bool,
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
        reduce,
    )
    return load_jit(
        "muse_spark_all_gather_norm_residual",
        *args,
        cuda_files=["muse_spark/all_gather_norm_residual.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGatherNormResidual<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def all_gather_norm_residual_supported(
    comm: Optional[CustomAllReduceV2],
    num_tokens: int,
    hidden_size: int,
    *,
    reduce: bool = False,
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
        # A phase half holds world slots; both forms lay [world][M][H / world or H]
        # bf16 into it, so the gather is bounded by one slot and the reduce fills each.
        or num_tokens * hidden_size * 2 > comm.max_push_size
    ):
        return False
    if not _supports_clusters():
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
    reduce: bool = False,
    router_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 normalized output and FP32 residual for the gathered branch.

    ``router_out`` (fp32 ``[M, H]``), when given, also receives the output in fp32.
    """
    num_tokens, hidden_size = stream.shape
    config = norm_residual_launch_config(hidden_size=hidden_size, num_tokens=num_tokens)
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
        reduce,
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
        router_out,
        post_eps,
        pre_eps,
    )
    return output, new_stream
