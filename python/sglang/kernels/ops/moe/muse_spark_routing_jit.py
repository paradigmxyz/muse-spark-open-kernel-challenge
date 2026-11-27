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
            ("fused_muse_spark_routing", f"fused_muse_spark_routing<{args}>")
        ],
    )


@cache_once
def _jit_align_module(topk: int, experts_per_lane: int, norm_mode: int) -> Module:
    args = make_cpp_args(topk, experts_per_lane, norm_mode, is_arch_support_pdl())
    fn = "fused_muse_spark_routing_align"
    return load_jit(
        "muse_spark_routing_align",
        *args,
        cuda_files=["muse_spark/routing.cuh"],
        cuda_wrappers=[(fn, f"{fn}<{args}>")],
    )


# Limits of routing_align_kernel (routing.cuh): tokens * topk and align experts + 1.
ROUTING_ALIGN_MAX_ROUTES = 2048
ROUTING_ALIGN_MAX_BUCKETS = 512
# Below 33 routes the fused kernel only ties routing + the small-batch aligner (H100).
ROUTING_ALIGN_MIN_ROUTES = 33
_ROUTING_ALIGN_MAX_CTAS = 8  # one portable thread block cluster
_ROUTING_ALIGN_CLUSTER_ROUTES = 256  # above: no cluster, the last CTA to finish routing aligns


def _routing_align_tokens_per_cta(num_tokens: int, topk: int = 8) -> int:
    """One CTA up to 16 tokens (no cluster launch), else >= 4 tokens per cluster CTA; 4 without a cluster."""
    if num_tokens <= 16:
        return num_tokens
    if num_tokens * topk > _ROUTING_ALIGN_CLUSTER_ROUTES:
        return 4
    return max(4, -(-num_tokens // _ROUTING_ALIGN_MAX_CTAS))


def routing_align_supported(num_tokens: int, topk: int, align_num_experts: int) -> bool:
    return (
        is_arch_support_pdl()  # SM90+, which the thread block clusters need
        and ROUTING_ALIGN_MIN_ROUTES <= num_tokens * topk <= ROUTING_ALIGN_MAX_ROUTES
        and align_num_experts + 1 <= ROUTING_ALIGN_MAX_BUCKETS
        and (
            num_tokens * topk > _ROUTING_ALIGN_CLUSTER_ROUTES
            or num_tokens <= 16 * _ROUTING_ALIGN_MAX_CTAS
        )
    )


def marlin_align_buffers(
    num_routes: int,
    align_num_experts: int,
    block_size: int,
    write_inactive_prefix_count: bool,
    device: torch.device,
):
    """Buffers with moe_align_block_size's exact sizes (Marlin sizes scratch by it)."""
    if num_routes < align_num_experts + 1:
        max_num_tokens_padded = num_routes * block_size
    else:
        max_num_tokens_padded = num_routes + (align_num_experts + 1) * (block_size - 1)
    max_num_tokens_padded = (max_num_tokens_padded + 3) // 4 * 4
    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device=device)
    expert_ids = torch.empty(
        (-(-max_num_tokens_padded // block_size),), dtype=torch.int32, device=device
    )
    num_tokens_post_pad = torch.empty(
        (2 if write_inactive_prefix_count else 1,), dtype=torch.int32, device=device
    )
    return sorted_ids, expert_ids, num_tokens_post_pad


def fused_muse_spark_routing_align_jit(
    gating_output: torch.Tensor,  # [num_tokens, num_experts] fp32
    bias: torch.Tensor,  # [num_experts] fp32
    topk: int,
    route_scale: float,
    router_output_multiplier: Optional[float] = None,
    router_score_normalization: str = "sigmoid",
    router_score_division_eps: Optional[float] = None,
    *,
    block_size: int,
    align_num_experts: int,
    write_inactive_prefix_count: bool = False,
    topk_weights: Optional[torch.Tensor] = None,
    topk_ids: Optional[torch.Tensor] = None,
    local_expert_mapping: Optional[torch.Tensor] = None,
    num_valid_tokens: Optional[torch.Tensor] = None,
    packed_topk_ids: Optional[torch.Tensor] = None,
    expert_load: Optional[torch.Tensor] = None,
    ticket: torch.Tensor,  # [1] int32, zero between launches (the last CTA re-arms it)
):
    """``fused_muse_spark_routing_jit`` (bit-identical routes) plus the Marlin tables of
    moe_align_block_size in one launch: (weights, ids, packed, (sorted, experts, pad)).
    """
    assert gating_output.dim() == 2 and gating_output.is_contiguous()
    assert gating_output.dtype == torch.float32
    num_tokens, num_experts = gating_output.shape
    assert bias.shape[0] == num_experts and bias.is_contiguous()
    assert routing_align_supported(num_tokens, topk, align_num_experts)

    norm_mode = _NORMALIZATION_MODES[router_score_normalization]
    bias_f32 = bias if bias.dtype == torch.float32 else bias.float()
    device = gating_output.device
    if topk_weights is None:
        topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device=device)
    if topk_ids is None:
        topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    topk_weights_view = topk_weights[:num_tokens, :topk]
    topk_ids_view = topk_ids[:num_tokens, :topk]
    packed_view = (
        packed_topk_ids[:num_tokens, :topk] if packed_topk_ids is not None else None
    )
    tables = marlin_align_buffers(
        num_tokens * topk, align_num_experts, block_size, write_inactive_prefix_count, device
    )
    module = _jit_align_module(topk, _experts_per_lane(num_experts), norm_mode)
    module.fused_muse_spark_routing_align(
        gating_output,
        bias_f32,
        topk_weights_view,
        topk_ids_view,
        packed_view,
        local_expert_mapping,
        num_valid_tokens,
        expert_load,
        float(
            router_output_multiplier if router_output_multiplier is not None else 1.0
        ),
        float(route_scale),
        float(
            router_score_division_eps if router_score_division_eps is not None else 0.0
        ),
        *tables,
        align_num_experts,
        block_size,
        write_inactive_prefix_count,
        _routing_align_tokens_per_cta(num_tokens, topk),
        ticket,
    )
    return topk_weights_view, topk_ids_view, packed_view, tables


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
    expert_load: Optional[torch.Tensor] = None,  # [num_slots] int32, += 1 per id >= 0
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
    # Build both warps-per-block variants on the first (warm-up / capture) call,
    # so a > 2k-token prefill does not compile one mid-serving.
    for warps_per_block in (1, 4):
        _jit_module(topk, _experts_per_lane(num_experts), norm_mode, warps_per_block)
    module.fused_muse_spark_routing(
        gating_output,
        bias_f32,
        topk_weights_view,
        topk_ids_view,
        packed_view,
        local_expert_mapping,
        num_valid_tokens,
        expert_load,
        float(
            router_output_multiplier if router_output_multiplier is not None else 1.0
        ),
        float(route_scale),
        float(
            router_score_division_eps if router_score_division_eps is not None else 0.0
        ),
    )
    return topk_weights_view, topk_ids_view, packed_view
