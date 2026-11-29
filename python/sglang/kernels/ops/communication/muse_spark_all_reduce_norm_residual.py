"""Multicast 1-shot push all-reduce fused with post-attention norm-residual."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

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

_max_ar_norm_tokens: int = 0
_ar_norm_off_reason: Optional[str] = None


def set_ar_norm_max_tokens(max_tokens: int) -> None:
    global _max_ar_norm_tokens
    _max_ar_norm_tokens = int(max_tokens)


def disable_ar_norm_fusion(reason: str) -> None:
    global _max_ar_norm_tokens, _ar_norm_off_reason
    _max_ar_norm_tokens = 0
    _ar_norm_off_reason = reason


def ar_norm_off_reason() -> Optional[str]:
    return _ar_norm_off_reason


@cache_once
def _jit_module(
    hidden_size: int,
    world_size: int,
    num_threads: int,
    prefetch_weights: bool,
    post_norm_is_input_scale: bool,
    has_post_weight: bool,
    has_gate: bool,
) -> Module:
    args = make_cpp_args(
        hidden_size,
        world_size,
        num_threads,
        is_arch_support_pdl(),
        post_norm_is_input_scale,
        prefetch_weights,
        has_post_weight,
        has_gate,
    )
    return load_jit(
        "muse_spark_all_reduce_norm_residual",
        *args,
        cuda_files=["muse_spark/all_reduce_norm_residual.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllReduceNormResidual<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def all_reduce_norm_residual_supported(
    *, comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    return (
        _ar_norm_off_reason is None
        and 0 < num_tokens <= _max_ar_norm_tokens
        and hidden_size % (256 * 8) == 0
        and isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size in (4, 8)
        and num_tokens * hidden_size * 2 <= comm.max_push_size
        and comm.config.num_push_blocks >= 1
    )


def all_reduce_norm_residual(
    comm: Optional[CustomAllReduceV2],
    partial: torch.Tensor,
    stream: torch.Tensor,
    *,
    post_weight: Optional[torch.Tensor],
    pre_weight: Optional[torch.Tensor],
    alpha: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    post_eps: float,
    pre_eps: float,
    post_norm_is_input_scale: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_tokens, hidden_size = partial.shape
    world_size = 1 if comm is None else comm.world_size
    num_threads = 512 if (hidden_size % (512 * 8) == 0 and num_tokens >= 32) else 256
    prefetch_weights = num_tokens <= 32
    output = torch.empty(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=partial.device
    )
    new_stream = torch.empty_like(stream)
    _jit_module(
        hidden_size,
        world_size,
        num_threads,
        prefetch_weights,
        post_norm_is_input_scale,
        post_weight is not None,
        alpha is not None,
    ).run(
        None if comm is None else comm.obj,
        partial.contiguous(),
        stream.contiguous(),
        output,
        new_stream,
        post_weight,
        pre_weight,
        alpha,
        beta,
        float(post_eps),
        float(pre_eps),
    )
    return output, new_stream
