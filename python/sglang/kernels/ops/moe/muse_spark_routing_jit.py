"""Fused MuseSpark MoE routing (CUDA JIT).

Drop-in replacement for the Triton ``fused_muse_spark_routing`` topk8 path in
``sglang.kernels.ops.moe.muse_spark_routing``: sigmoid/softmax normalization,
bias-scored iterative top-k, and renormalization by the selected unbiased score
sum, fused into one kernel with one warp per token.

Bit-exact with the Triton kernel (same emitted expert ids, same fp32 weights)
for the sigmoid path; see ``routing.cuh``.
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

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_NORMALIZATION_MODES = {"sigmoid": 0, "softmax": 1}
# Measured on B300 over warps/CTA in {1, 2, 4, 8, 16}: a single warp per CTA
# wins up to ~2k tokens (finer-grained scheduling), 4 wins above it.
_LARGE_BATCH_TOKENS = 2048


def _warps_per_block(num_tokens: int) -> int:
    return 1 if num_tokens <= _LARGE_BATCH_TOKENS else 4


@cache_once
def _jit_module(
    topk: int, experts_per_lane: int, norm_mode: int, warps_per_block: int
) -> Module:
    args = make_cpp_args(
        topk, experts_per_lane, norm_mode, warps_per_block, is_arch_support_pdl()
    )
    return load_jit(
        "muse_spark_routing",
        *args,
        cuda_files=["muse_spark/routing.cuh"],
        cuda_wrappers=[
            ("fused_muse_spark_routing", f"fused_muse_spark_routing<{args}>"),
            ("muse_router_project", "muse_spark::muse_router_project<>"),
            ("muse_router_route", "muse_spark::muse_router_project<1>"),
        ],
    )


def _experts_per_lane(num_experts: int) -> int:
    per_lane = max(4, -(-num_experts // 32))
    return -(-per_lane // 4) * 4


def fused_muse_spark_routing_jit(
    gating_output: torch.Tensor,  # [num_tokens, num_experts] fp32
    bias: torch.Tensor,  # [num_experts] fp32
    topk: int,
    route_scale: float,
    router_output_multiplier: Optional[float] = None,
    router_score_normalization: str = "sigmoid",
    router_score_division_eps: Optional[float] = None,
    topk_weights: Optional[torch.Tensor] = None,  # [num_tokens, topk] fp32
    topk_ids: Optional[torch.Tensor] = None,  # [num_tokens, topk] int32
    local_expert_mapping: Optional[torch.Tensor] = None,  # [num_experts] int32
    num_valid_tokens: Optional[torch.Tensor] = None,  # [1] int32, device scalar
    packed_topk_ids: Optional[torch.Tensor] = None,  # [num_tokens, topk] int32
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    assert gating_output.dim() == 2 and gating_output.is_contiguous()
    assert gating_output.dtype == torch.float32
    num_tokens, num_experts = gating_output.shape
    assert bias.shape[0] == num_experts and bias.is_contiguous()

    norm_mode = _NORMALIZATION_MODES[router_score_normalization]
    bias_f32 = bias if bias.dtype == torch.float32 else bias.float()

    if topk_weights is None:
        topk_weights = torch.empty(
            (num_tokens, topk), dtype=torch.float32, device=gating_output.device
        )
    if topk_ids is None:
        topk_ids = torch.empty(
            (num_tokens, topk), dtype=torch.int32, device=gating_output.device
        )
    topk_weights_view = topk_weights[:num_tokens, :topk]
    topk_ids_view = topk_ids[:num_tokens, :topk]
    packed_view = (
        packed_topk_ids[:num_tokens, :topk] if packed_topk_ids is not None else None
    )

    module = _jit_module(
        topk,
        _experts_per_lane(num_experts),
        norm_mode,
        _warps_per_block(num_tokens),
    )
    module.fused_muse_spark_routing(
        gating_output,
        bias_f32,
        topk_weights_view,
        topk_ids_view,
        packed_view,
        local_expert_mapping,
        num_valid_tokens,
        float(
            router_output_multiplier if router_output_multiplier is not None else 1.0
        ),
        float(route_scale),
        float(
            router_score_division_eps if router_score_division_eps is not None else 0.0
        ),
    )
    return topk_weights_view, topk_ids_view, packed_view


def router_eligible(x, w):
    return (
        x.is_cuda
        and x.ndim == w.ndim == 2
        and 0 < x.shape[1] == w.shape[1]
        and x.shape[1] % 8 == 0
        and 8 <= w.shape[0] <= 8 * 32
        and w.shape[0] % 4 == 0
        and max(x.numel(), 2 * w.numel()) <= torch.iinfo(torch.int32).max
        and w.dtype == torch.float32
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.device == w.device
        and x.is_contiguous()
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
        and (x.dtype == torch.bfloat16 or x.data_ptr() % 16 == 0)
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def cache_router_weight(w):
    """Keep the FP32 router weight as BF16 hi + lo halves: two exact BF16 GEMMs."""
    if router_eligible(w[:0], w):
        hi = w.bfloat16()
        w._router_hilo = torch.cat((hi, (w - hi.float()).bfloat16()))


def _router_mm(x, w):
    if getattr(w, "_router_hilo", None) is None:
        cache_router_weight(w)
    return torch.mm(x.bfloat16(), w._router_hilo.t(), out_dtype=torch.float32)


def fused_muse_spark_router_topk(
    x, w, bias, route_scale=1.0, multiplier=1.0, eps=0.0, id_map=None
):
    """``id_map`` renames the selected experts after top-k; selection is unchanged."""
    assert router_eligible(x, w)
    m, mod = x.shape[0], _jit_module(8, 8, 0, 4)
    out = torch.empty((3, m, 8), dtype=torch.int32, device=x.device)
    outputs = out[0].view(torch.float32), out[1], out[2]
    mode = _NORMALIZATION_MODES["sigmoid"]
    scalars = (float(multiplier), float(route_scale), float(eps), mode, id_map)
    if m <= 8 and x.dtype == torch.float32:
        mod.muse_router_route(torch.nn.functional.linear(x, w), bias, *outputs, *scalars)
    else:
        mod.muse_router_project(_router_mm(x, w), bias, *outputs, *scalars)
    return outputs
