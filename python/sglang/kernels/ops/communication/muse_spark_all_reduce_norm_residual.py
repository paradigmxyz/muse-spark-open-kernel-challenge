"""Fused PushPlane AllReduce + post-norm + gated residual + pre-norm (+ router_out)."""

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

MAX_TOKENS = 512


@cache_once
def _jit_module(
    hidden_size: int,
    world_size: int,
    post_norm_is_input_scale: bool,
    has_post_weight: bool,
    has_gate: bool,
) -> Module:
    args = make_cpp_args(
        hidden_size,
        world_size,
        is_arch_support_pdl(),
        post_norm_is_input_scale,
        has_post_weight,
        has_gate,
    )
    return load_jit(
        "muse_spark_all_reduce_norm_residual",
        *args,
        cuda_files=["muse_spark/all_reduce_norm_residual.cuh"],
        cuda_wrappers=[
            ("run", f"MuseSparkAllReduceNormResidual<{args}>::run"),
            ("run_router", f"MuseSparkAllReduceNormResidual<{args}>::run_router"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def precompile_all_reduce_norm_residual(
    hidden_size: int = 8192, world_size: int = 8
) -> None:
    if hidden_size == 8192 and world_size in (4, 8):
        _jit_module(hidden_size, world_size, False, False, True)


def all_reduce_norm_residual_supported(
    group, num_tokens: int, hidden_size: int
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if torch.compiler.is_compiling() or not (1 <= num_tokens <= MAX_TOKENS):
        return False
    if hidden_size != 8192:
        return False
    comm = getattr(group, "ca_comm", None)
    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or comm.override_algo is not None
        or comm.world_size not in (4, 8)
        or comm.config.num_push_blocks < 2
    ):
        return False
    if getattr(group, "_fi_workspace_hint", None) is not None:
        return False
    mscclpp = getattr(group, "pymscclpp_comm", None)
    if mscclpp is not None and not getattr(mscclpp, "disabled", True):
        return False
    req_bytes = (
        num_tokens * hidden_size * 2
        if num_tokens <= 32
        else 2 * num_tokens * (hidden_size // comm.world_size) * 2
    )
    if req_bytes > comm.max_push_size:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability(comm.device)[0] >= 9


def all_reduce_norm_residual(
    comm: CustomAllReduceV2,
    local_partial: torch.Tensor,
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
    """Return ``(output_bf16, new_stream_fp32, router_out_fp32)`` from unreduced ``local_partial``."""
    num_tokens, hidden_size = stream.shape
    output = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device=stream.device)
    new_stream = torch.empty_like(stream)
    router_out = (
        torch.empty((num_tokens, hidden_size), dtype=torch.float32, device=stream.device)
        if want_router
        else None
    )
    if alpha is not None and alpha.ndim == 0:
        alpha = alpha.reshape(1)
    if beta is not None and beta.ndim == 0:
        beta = beta.reshape(1)

    module = _jit_module(
        hidden_size,
        comm.world_size,
        post_norm_is_input_scale,
        post_weight is not None,
        alpha is not None,
    )
    fn = module.run_router if want_router else module.run
    fn(
        comm.obj,
        local_partial.contiguous(),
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
