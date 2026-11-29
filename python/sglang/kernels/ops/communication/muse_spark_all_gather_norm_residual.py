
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
    cluster_exact_pre_norm,
    norm_residual_launch_config,
    supports_clusters,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

_VEC = 8


@cache_once
def _jit_module(
    hidden_size: int,
    world_size: int,
    config: tuple[int, int, bool],
    exact_pre_norm: bool,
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
        exact_pre_norm and cluster_size > 1,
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
        or comm.world_size < 2
        or num_tokens <= 0
        or hidden_size % (comm.world_size * _VEC)
        or num_tokens * hidden_size * 2 > comm.max_push_size
    ):
        return False
    if not supports_clusters(comm.device):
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 normalized output and FP32 residual for the gathered branch."""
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
        cluster_exact_pre_norm(stream.device),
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
def _rms_norm_num_threads(hidden_size: int) -> Optional[int]:
    return next((t for t in (256, 128) if hidden_size % (t * _VEC) == 0), None)
@cache_once
def _rms_norm_jit_module(hidden_size: int, world_size: int, has_weight: bool) -> Module:
    num_threads = _rms_norm_num_threads(hidden_size)
    args = make_cpp_args(hidden_size, world_size, num_threads, is_arch_support_pdl(), has_weight)
    return load_jit("muse_spark_all_gather_rms_norm", *args, cuda_files=["muse_spark/all_gather_norm_residual.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGatherRmsNorm<{args}>::run")], extra_cuda_cflags=["-O3"])
def all_gather_rms_norm_supported(comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (CustomAllReduceV2,)
    return (isinstance(comm, CustomAllReduceV2) and not comm.disabled and comm.world_size >= 2 and num_tokens > 0
        and hidden_size % (comm.world_size * _VEC) == 0 and _rms_norm_num_threads(hidden_size) is not None
        and num_tokens * hidden_size * 2 <= comm.max_push_size and comm.config.num_push_blocks >= 1
        and torch.cuda.get_device_capability(comm.device)[0] == 9)
def all_gather_rms_norm(comm: CustomAllReduceV2, local: torch.Tensor, weight: Optional[torch.Tensor],
        eps: float) -> torch.Tensor:
    num_tokens = local.shape[0]
    hidden_size = local.shape[1] * comm.world_size
    output = local.new_empty(num_tokens, hidden_size)
    module = _rms_norm_jit_module(hidden_size, comm.world_size, weight is not None)
    module.run(comm.obj, local.contiguous(), output, weight, float(eps))
    return output
