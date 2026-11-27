# SPDX-License-Identifier: Apache-2.0
"""Muse Spark's NVFP4 routed experts on the pf2 fused expert kernel instead of Marlin.

Applies to ``MuseSpark1xFp4Experts`` on the Marlin runner when ``pf2_supported`` holds
(sm_90, 32 local experts of Muse Spark's geometry); every other configuration keeps
stock's Marlin path. A supported layer is repacked in place at load, expert by expert,
and never gets a Marlin layout, so all of its batches run here. The numerics follow the
Marlin path: see ``kernels/jit/csrc/muse_pf2/moe_pf2.cuh``.

Derived from the Muse Spark kernel-challenge prefill layer (upstream notices in the
header of kernels/jit/csrc/muse_pf2/moe_pf2.cuh); pf2 MoE kernel by Juho Marttila.
"""

from __future__ import annotations

import functools
import logging
from typing import Optional

import msgspec
import torch
from torch import nn

from sglang.kernels.ops.moe.muse_pf2 import (
    HIDDEN,
    LOCAL_EXPERTS,
    TOP_K,
    load_muse_pf2_modules,
    muse_pf2_moe,
    probe_muse_pf2_experts,
    repack_expert_,
)
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Set once the kernels have failed to build or launch in this process, so later layers
# go to Marlin without another attempt.
_build_failed = False

_ONLINE_UPDATE_ERROR = (
    "Online weight updates are not supported with the Muse Spark pf2 MoE: the NVFP4 "
    "expert weights are repacked in place at load, and captured CUDA graphs hold the "
    "global scales derived from them. Restart the server to load new weights."
)


class MusePf2Experts(msgspec.Struct, frozen=True):
    """What the forward needs besides the layer's repacked weight tensors."""

    w13_global_scale: torch.Tensor  # [E] fp32: Marlin's bf16 gate scale times 2^119
    w2_global_scale: torch.Tensor  # [E] fp32
    num_ctas: int


def pf2_supported(layer: nn.Module) -> bool:
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    if not envs.SGLANG_ENABLE_MUSE_PF2_MOE.get() or not torch.cuda.is_available():
        return False
    device = layer.gate_up_proj.device
    if (
        device.type != "cuda"
        or torch.version.hip is not None  # ROCm reports gfx90a as 9.0 too
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        return False
    e = layer.num_local_experts
    expected = {
        "gate_up_proj": ((e, 2 * HIDDEN, HIDDEN // 2), torch.uint8),
        "down_proj": ((e, HIDDEN, HIDDEN // 2), torch.uint8),
        "gate_up_proj_weight_scale": (
            (e, 2 * HIDDEN, HIDDEN // 16),
            torch.float8_e4m3fn,
        ),
        "down_proj_weight_scale": ((e, HIDDEN, HIDDEN // 16), torch.float8_e4m3fn),
    }
    return (
        layer.use_marlin
        and not layer.use_megamoe
        # 32 local experts, one per warp lane: Muse Spark's 256 at EP8; others use Marlin.
        and e == LOCAL_EXPERTS
        and layer.hidden_size == HIDDEN
        and layer.intermediate_size_per_partition == HIDDEN
        and layer.top_k == TOP_K
        and layer.moe_runner_config.is_gated
        and layer.params_dtype == torch.bfloat16
        and layer.quant_config.group_size == 16
        and all(
            tuple(getattr(layer, name).shape) == shape
            and getattr(layer, name).dtype == dtype
            for name, (shape, dtype) in expected.items()
        )
        and layer.gate_up_proj_weight_scale_2.shape[0] == e
        and layer.down_proj_weight_scale_2.shape == (e,)
        and isinstance(layer.post_expert_norm, MuseSpark1xRMSNormWithInputScale)
    )


def _marlin_global_scale(scale_2: torch.Tensor) -> torch.Tensor:
    # Stock Marlin keeps one bf16 global scale per expert, w13's gate column for both
    # halves (the post-expert norm cancels the up half's gain), with 2^119 folded in;
    # the kernel applies it exactly as Marlin's epilogue does.
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        nvfp4_marlin_process_global_scale,
    )

    if scale_2.dim() == 2:
        scale_2 = scale_2[:, 0]
    return (
        nvfp4_marlin_process_global_scale(scale_2.to(torch.bfloat16))
        .float()
        .contiguous()
    )


def _has_nan_scale(*scales: torch.Tensor) -> bool:
    # e4m3 NaN (0x7F / 0xFF): stock's Marlin re-encode turns it into an arbitrary finite
    # scale that is not mirrored.
    return any(bool(((t.view(torch.uint8) & 0x7F) == 0x7F).any()) for t in scales)


@functools.cache
def _log_enabled(num_ctas: int) -> None:
    logger.info(
        "Muse pf2 MoE: the NVFP4 routed experts run on the fused pf2 kernel "
        "(%d CTAs); their weights are repacked in place at load",
        num_ctas,
    )


@torch.no_grad()
def prepare_layer(layer: nn.Module) -> bool:
    """Repack the layer's experts in place (one expert of scratch) and attach the
    forward's state.

    Returns False, with the weights untouched, when the kernels cannot be built or
    launched on this GPU or a block scale is NaN; the caller then runs stock's Marlin
    preparation.
    """
    global _build_failed
    # Set from pf2_supported alone, so that every rank refuses updates alike, whichever
    # path this rank ends up on (stock's Marlin path removes these weights instead).
    layer._derived_weight_cache_error = _ONLINE_UPDATE_ERROR
    if _build_failed:
        return False
    if _has_nan_scale(layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale):
        logger.warning(
            "Muse pf2 MoE: NaN block scale in this layer, using Marlin for it"
        )
        return False
    device = layer.gate_up_proj.device
    num_ctas = torch.cuda.get_device_properties(device).multi_processor_count
    try:
        load_muse_pf2_modules()
        probe_muse_pf2_experts(device, num_ctas)
    except Exception:
        _build_failed = True
        logger.warning(
            "Muse pf2 MoE: the kernels cannot be built or launched, using Marlin for "
            "every layer",
            exc_info=True,
        )
        return False
    # Everything above runs before the first in-place write.
    state = MusePf2Experts(
        w13_global_scale=_marlin_global_scale(layer.gate_up_proj_weight_scale_2.data),
        w2_global_scale=_marlin_global_scale(layer.down_proj_weight_scale_2.data),
        num_ctas=num_ctas,
    )
    # The scratch goes back to the caching allocator, where the next layer reuses it;
    # the memory probes before KV pool sizing empty that cache.
    for codes, scales, gated in (
        (layer.gate_up_proj, layer.gate_up_proj_weight_scale, True),
        (layer.down_proj, layer.down_proj_weight_scale, False),
    ):
        n_rows = codes.shape[1]
        scratch = torch.empty(
            (n_rows, HIDDEN // 2 + HIDDEN // 16),
            dtype=torch.uint8,
            device=codes.device,
        )
        for e in range(codes.shape[0]):
            repack_expert_(codes.data[e], scales.data[e], gated=gated, scratch=scratch)
        del scratch
    layer.pf2_moe = state
    _log_enabled(num_ctas)
    return True


def forward(
    layer: nn.Module,
    *,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    post_expert_norm: nn.Module,
    pre_expert_norm: Optional[nn.Module],
) -> torch.Tensor:
    """``MuseSpark1xFp4Experts._forward_marlin`` for a layer prepared by
    ``prepare_layer``."""
    if pre_expert_norm is None:
        raise ValueError("the pf2 MoE fuses Muse's pre-expert norm and needs it")
    if hidden_states.shape[0] == 0:
        return hidden_states.new_empty((0, layer.hidden_size))
    if layer._post_expert_norm is not post_expert_norm:
        layer.set_post_expert_norm(post_expert_norm)
    pre_weight = layer._pre_norm_weight(pre_expert_norm)
    if pre_weight is None:
        pre_weight = torch.ones(
            HIDDEN, dtype=torch.bfloat16, device=hidden_states.device
        )
    state: MusePf2Experts = layer.pf2_moe
    return muse_pf2_moe(
        hidden_states.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_scores.to(torch.float32).contiguous(),
        w13=(
            layer.gate_up_proj,
            layer.gate_up_proj_weight_scale.view(torch.uint8),
            state.w13_global_scale,
        ),
        w2=(
            layer.down_proj,
            layer.down_proj_weight_scale.view(torch.uint8),
            state.w2_global_scale,
        ),
        pre_norm=(pre_weight, pre_expert_norm.eps),
        post_norm=(layer._post_expert_norm_weight, layer._post_expert_norm_eps),
        expert_offset=layer.local_expert_offset,
        num_ctas=state.num_ctas,
    )
