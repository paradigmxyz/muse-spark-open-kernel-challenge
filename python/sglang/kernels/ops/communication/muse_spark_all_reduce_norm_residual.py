"""TP all-reduce of bf16 partials (FP32 sum, rounded once) fused with the attention norm-residual."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import _launch_config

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
    config: tuple[int, bool],
    post_norm_is_input_scale: bool,
    has_post_weight: bool,
    has_gate: bool,
    multicast: bool,
) -> Module:
    num_threads, prefetch_weights = config
    args = make_cpp_args(
        hidden_size,
        world_size,
        num_threads,
        is_arch_support_pdl(),
        prefetch_weights,
        post_norm_is_input_scale,
        has_post_weight,
        has_gate,
        multicast,
    )
    return load_jit(
        "muse_spark_all_reduce_norm_residual",
        *args,
        cuda_files=["muse_spark/all_reduce_norm_residual.cuh"],
        cuda_wrappers=[
            ("run", f"MuseSparkAllReduceNormResidual<{args}, false>::run"),
            ("run_router", f"MuseSparkAllReduceNormResidual<{args}, true>::run"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def all_reduce_norm_residual_supported(
    comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int
) -> bool:
    """Whether the fused path takes this shape; shape and config only, so all ranks agree."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not 2 <= comm.world_size <= 8
        or num_tokens <= 0
        or hidden_size % (comm.world_size * _VEC)
        or num_tokens * hidden_size * 4 > comm.max_push_size * comm.world_size
        or comm.config.num_push_blocks < 1
        or torch.cuda.get_device_capability(comm.device)[0] < 9
    ):
        return False
    try:
        _launch_config(hidden_size, num_tokens)
    except RuntimeError:
        return False
    return True


def all_reduce_norm_residual(
    comm: CustomAllReduceV2,
    partial: torch.Tensor,
    stream: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    post_norm_is_input_scale: bool = False,
    post_weight: Optional[torch.Tensor] = None,
    pre_weight: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    want_router: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    num_tokens, hidden_size = stream.shape
    output = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=stream.device
    )
    new_stream = torch.empty_like(stream)
    router_out = torch.empty_like(stream) if want_router else None
    module = _jit_module(
        hidden_size,
        comm.world_size,
        _launch_config(hidden_size, num_tokens),
        post_norm_is_input_scale,
        post_weight is not None,
        alpha is not None,
        comm.has_multicast,
    )
    (module.run_router if want_router else module.run)(
        comm.obj,
        partial.contiguous(),
        stream,
        output,
        new_stream,
        router_out,
        post_weight,
        pre_weight,
        alpha,
        beta,
        float(post_eps),
        float(pre_eps),
    )
    return output, new_stream, router_out
