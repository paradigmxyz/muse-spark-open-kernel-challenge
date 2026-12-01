"""Muse Spark's NVFP4 experts on Hopper as one fused kernel.

Replaces pre-expert norm, align, GEMM1, SiLU, GEMM2, post-expert norm and the
weighted sum for 8 to 384 tokens on one rank's 32 experts. It reads the weights
Marlin holds, with gate and up rows interleaved by 8 before the repack, so
Marlin serves every other token count and no second copy of the weights exists.
Which layers and calls qualify is decided by the experts layer, see
``srt/layers/muse_spark/muse_spark_fp4_moe.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MIN_TOKENS = 8
MAX_TOKENS = 384
HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
# Marlin stores global scales times 2**119; the kernel wants 2**62.
GLOBAL_SCALE_FACTOR = 2.0**-57


@cache_once
def _jit_info_module() -> Module:
    # Instantiates no kernel, so it builds in seconds.
    return load_jit(
        "muse_spark_fp4_moe_info",
        cuda_files=["muse_spark/fp4_moe.cuh"],
        cuda_wrappers=[
            ("workspace_bytes", "Fp4MoeKernel::workspace_bytes"),
            ("fits_device", "Fp4MoeKernel::fits_device"),
        ],
    )


@cache_once
def _jit_module(encoded_words: bool) -> Module:
    args = make_cpp_args(encoded_words)
    return load_jit(
        "muse_spark_fp4_moe",
        *args,
        cuda_files=["muse_spark/fp4_moe.cuh"],
        cuda_wrappers=[("run", f"Fp4MoeKernel::run<{args}>")],
    )


def workspace_bytes() -> int:
    """Scratch of one device, zeroed once before the first call.

    The kernel leaves its counters zeroed for the next call, so all layers on a
    device can share one workspace as long as their calls run in stream order.
    """
    return _jit_info_module().workspace_bytes()


def supports_device(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
        and _jit_info_module().fits_device(device.index)
    )


def fused_global_scale(marlin_global_scale: torch.Tensor) -> torch.Tensor:
    """The kernel's BF16 global scales from Marlin's, exact for normal values."""
    return (marlin_global_scale.float() * GLOBAL_SCALE_FACTOR).to(torch.bfloat16)


@debug_kernel_api
def muse_spark_fp4_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    pre_norm_weight: torch.Tensor,
    post_norm_weight: torch.Tensor,
    workspace: torch.Tensor,
    *,
    local_expert_offset: int,
    pre_norm_eps: float,
    post_norm_eps: float,
    encoded_words: bool,
) -> torch.Tensor:
    """Routed experts of one rank, from the token rows to their weighted sum."""
    out = torch.empty_like(hidden_states)
    _jit_module(encoded_words).run(
        hidden_states,
        topk_ids,
        topk_weights,
        w13,
        w13_scale,
        w2,
        w2_scale,
        w13_global_scale,
        w2_global_scale,
        pre_norm_weight,
        post_norm_weight,
        workspace,
        out,
        local_expert_offset,
        pre_norm_eps,
        post_norm_eps,
    )
    return out


__all__ = [
    "fused_global_scale",
    "muse_spark_fp4_moe",
    "supports_device",
    "workspace_bytes",
]
