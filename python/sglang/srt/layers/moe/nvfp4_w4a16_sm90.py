"""SM90 replacement for Marlin's (W4A16) gate/up and down GEMMs of gated NVFP4 MoE layers, same output shape.
Gate and up share the gate's global scale, as in Marlin (the post-expert RMSNorm cancels it).
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton

from sglang.kernels.ops.moe.nvfp4_w4a16_helpers import (
    ALIGN_MAX_ROUTES,
    ALIGN_MAX_ROUTES_LARGE,
    align_routes,
    align_routes_large,
    gather_sorted_rows,
)
from sglang.srt.runtime_context import get_exec, get_spec
from sglang.srt.utils.common import get_device_capability, is_cuda

# Grouped WGMMA threshold and (token bound, align tile) choices; default tile 128.
GROUPED_GEMM_MIN_TOKENS = 40
GROUPED_GEMM_TILES = ((64, 16), (640, 32))
ALIGN_ON_SIDE_MAX_TOKENS = 32


@functools.cache
def _is_sm90() -> bool:
    return is_cuda() and get_device_capability() == (9, 0)


@functools.cache
def _pdl_max_tokens() -> int:
    spec = get_spec()
    draft = spec.speculative_num_draft_tokens if spec.speculative_algorithm else 1
    return (get_exec().graph.cuda_graph_config.decode.max_bs or 0) * (draft or 1)


def small_batch_pdl(num_tokens: int) -> bool:
    """Whether a batch's small kernels join the PDL chain (SM90); only launch timing changes."""
    return num_tokens <= _pdl_max_tokens() and _is_sm90()


def supported(layer) -> bool:
    """Whether the SM90 path covers this layer's experts (else Marlin runs them)."""
    if not _is_sm90():
        return False
    from sglang.kernels.ops.moe.nvfp4_w4a16_cute import CUTE_AVAILABLE, K_DIM, N_DIM

    return (
        CUTE_AVAILABLE
        and layer.moe_runner_config.is_gated
        and layer.quant_config.group_size == 16
        and layer.params_dtype == torch.bfloat16
        and layer.hidden_size == K_DIM
        and layer.intermediate_size_per_partition == N_DIM
        and tuple(layer.gate_up_proj.shape[1:]) == (2 * N_DIM, K_DIM // 2)
        and tuple(layer.down_proj.shape[1:]) == (K_DIM, N_DIM // 2)
    )


@torch.no_grad()
def prepare(layer) -> None:
    """Repack the expert tensors in place (as ``w13_sm90_*`` / ``w2_sm90_*``); compile before graph capture."""
    from sglang.kernels.ops.moe.nvfp4_w4a16_cute import repack

    gs13 = layer.gate_up_proj_weight_scale_2.data
    gs13 = gs13[:, 0] if gs13.dim() == 2 else gs13
    params = {}
    for prefix, name, gs in (
        ("w13", "gate_up_proj", gs13),
        ("w2", "down_proj", layer.down_proj_weight_scale_2.data),
    ):
        weight, scale = getattr(layer, name), getattr(layer, name + "_weight_scale")
        codes, scales = repack(weight.data, scale.data)
        params[prefix + "_sm90_codes"] = codes
        params[prefix + "_sm90_scales"] = scales
        params[prefix + "_sm90_global_scale"] = gs.to(torch.float32).contiguous()
    if layer._relief_slots:
        from sglang.srt.layers.moe import ep_prefill_relief

        ep_prefill_relief.reserve(layer, params)
    for suffix in ("", "_weight_scale", "_weight_scale_2"):
        # the repacked views keep the code / scale storage alive
        delattr(layer, "gate_up_proj" + suffix)
        delattr(layer, "down_proj" + suffix)
    for name, value in params.items():
        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    layer.sm90_repacked = True
    _warmup(layer)


def _w13(layer):
    return layer.w13_sm90_codes, layer.w13_sm90_scales


def _w2(layer):
    return layer.w2_sm90_codes, layer.w2_sm90_scales


def _warmup(layer) -> None:
    from sglang.kernels.ops.moe import nvfp4_w4a16_wgmma
    from sglang.kernels.ops.moe.nvfp4_w4a16_cute import N_DIM, no_routes
    from sglang.kernels.ops.moe.nvfp4_w4a16_w2 import ring_gemm
    from sglang.srt.layers.moe import sp_push_combine

    dev = layer.w13_sm90_codes.device
    block_size = _block_size(1)
    weights = (_w13(layer), _w2(layer))
    scales = (layer.w13_sm90_global_scale, layer.w2_sm90_global_scale)
    for weight, scale in zip(weights, scales):
        out = torch.empty((block_size, N_DIM), dtype=torch.bfloat16, device=dev)
        ring_gemm(weight, *no_routes(block_size, dev), out, scale, block_size, numel=1)
    nvfp4_w4a16_wgmma.warmup(
        weights,
        scales,
        push=sp_push_combine.push_combine() is not None,
        pull_top_k=layer.top_k,
    )
    torch.cuda.synchronize(dev)


def _block_size(num_tokens: int) -> int:
    if num_tokens < GROUPED_GEMM_MIN_TOKENS:
        return 8
    for bound, tile in GROUPED_GEMM_TILES:
        if num_tokens < bound:
            return tile
    return 128


def pushes_rows(num_tokens: int) -> bool:
    return num_tokens >= GROUPED_GEMM_MIN_TOKENS


def post_norm_is_dependent(num_tokens: int) -> bool:
    return num_tokens < GROUPED_GEMM_MIN_TOKENS


def route_and_align(layer, router_logits: torch.Tensor, routing_op) -> Optional[tuple]:
    """Routing plus align on the side stream: (topk_weights, topk_ids, routes or None, caller_norms), or None if
    not covered. ``caller_norms``: the caller runs the pre-expert norm itself."""
    num_tokens = router_logits.shape[0]
    num_experts = layer.num_local_experts
    on_side = num_tokens <= ALIGN_ON_SIDE_MAX_TOKENS or (
        ALIGN_MAX_ROUTES < num_tokens * layer.top_k <= ALIGN_MAX_ROUTES_LARGE
    )
    if not on_side or num_experts & (num_experts - 1):
        return None
    block_size = _block_size(num_tokens)
    topk_weights, topk_ids, _ = routing_op(
        None, router_logits, layer.top_k, True, want_packed=True
    )
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        return topk_weights, topk_ids, None, False
    routes = align_routes(
        topk_ids,
        layer._expert_map,
        num_experts,
        block_size,
        pdl=small_batch_pdl(num_tokens),
    )
    caller_norms = num_tokens > ALIGN_ON_SIDE_MAX_TOKENS
    return topk_weights, topk_ids, (*routes, block_size), caller_norms


def align(layer, topk_ids: torch.Tensor) -> tuple:
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        _map_topk_ids_to_local_experts,
    )

    block_size = _block_size(topk_ids.shape[0])
    num_experts = layer.num_local_experts
    if topk_ids.shape[0] >= GROUPED_GEMM_MIN_TOKENS and topk_ids.dtype == torch.int32:
        return (
            *align_routes_large(topk_ids, layer._expert_map, num_experts, block_size),
            block_size,
        )
    local_ids = topk_ids.to(torch.int32)
    if layer._expert_map is not None:
        local_ids = _map_topk_ids_to_local_experts(local_ids, layer._expert_map)
    local_ids = local_ids.contiguous()
    return (
        local_ids,
        *moe_align_block_size(
            local_ids, block_size, num_experts, ignore_invalid_expert=True
        ),
        block_size,
    )


def expert_outputs(
    layer,
    hidden_states: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    pre_expert_norm: Optional[torch.nn.Module] = None,
    routes: Optional[tuple] = None,
    x_sorted: Optional[torch.Tensor] = None,
    push: Optional[tuple[torch.Tensor, int]] = None,
) -> tuple[Optional[torch.Tensor], torch.Tensor]:
    """(outputs, int32 local ids): local routes' expert outputs on ``pre_expert_norm(hidden_states)``, -1 unwritten.
    ``x_sorted``: caller-built sorted rows (grouped); ``push`` (if ``pushes_rows``): to owner ranks, outputs None."""
    from sglang.kernels.ops.moe.nvfp4_w4a16_cute import N_DIM
    from sglang.kernels.ops.moe.nvfp4_w4a16_w2 import ring_gemm
    from sglang.kernels.ops.moe.nvfp4_w4a16_wgmma import (
        FUSED_TILE_TOKENS,
        fused_expert_gemms,
        grouped_gemm,
    )

    num_tokens, top_k = topk_ids.shape
    numel = num_tokens * top_k
    num_experts = layer.num_local_experts
    expert_map = layer._expert_map
    grouped = num_tokens >= GROUPED_GEMM_MIN_TOKENS
    pdl = small_batch_pdl(num_tokens)
    small = routes is not None or (
        numel <= ALIGN_MAX_ROUTES
        and num_experts & (num_experts - 1) == 0
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
    )
    norm_weight = None
    if pre_expert_norm is not None:
        norm_weight = pre_expert_norm._get_effective_weight() if small else None
        if norm_weight is None:
            hidden_states = pre_expert_norm(hidden_states)
    if routes is None:
        block_size = _block_size(num_tokens)
        if small:
            routes = (
                *align_routes(topk_ids, expert_map, num_experts, block_size, pdl=pdl),
                block_size,
            )
        else:
            routes = align(layer, topk_ids)
    local_ids, sorted_ids, block_expert_ids, num_padded, block_size = routes[:5]
    pull = routes[5] if len(routes) > 5 else None
    ring = routes[6] if len(routes) > 6 else None
    routing = (sorted_ids, block_expert_ids, num_padded)
    rows = triton.cdiv(sorted_ids.numel(), block_size) * block_size
    eps = pre_expert_norm.eps if norm_weight is not None else 0.0
    if x_sorted is None:
        x_sorted = gather_sorted_rows(
            hidden_states,
            sorted_ids,
            num_padded,
            top_k,
            rows,
            norm_weight,
            eps,
            k_order=grouped,
            launch_dependents=not grouped,
            pdl=pdl,
        )
    else:
        assert x_sorted.shape[0] == rows and grouped
    hidden, dev = x_sorted.shape[1], x_sorted.device
    h_sorted = torch.empty((rows, N_DIM), dtype=x_sorted.dtype, device=dev)
    assert push is None or grouped
    # A pushing W2 writes no local rows; ``out`` is a placeholder.
    out = torch.empty(
        (1 if push is not None else numel, hidden), dtype=x_sorted.dtype, device=dev
    )
    gs13, gs2 = layer.w13_sm90_global_scale, layer.w2_sm90_global_scale
    w13_args = (_w13(layer), x_sorted, *routing, h_sorted, gs13, block_size, numel)
    w2_args = (_w2(layer), h_sorted, *routing, out, gs2, block_size, numel)
    if not grouped:
        ring_gemm(*w13_args)
        ring_gemm(*w2_args)
    elif block_size in FUSED_TILE_TOKENS:
        w = (_w13(layer), _w2(layer))
        fused = (x_sorted, *routing, h_sorted, out, gs13, gs2, block_size, numel)
        fused_expert_gemms(*w, *fused, push)
    else:
        grouped_gemm(*w13_args, pull=pull, ring=ring)
        grouped_gemm(*w2_args, push=push)
    if push is not None:
        return None, local_ids
    return out.view(num_tokens, top_k, hidden), local_ids


__all__ = [
    "align",
    "expert_outputs",
    "post_norm_is_dependent",
    "prepare",
    "pushes_rows",
    "route_and_align",
    "small_batch_pdl",
    "supported",
]
