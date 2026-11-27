"""Hopper NVFP4 routed experts for Muse Spark: eligibility, load-time repack, and the shared scratch workspace.

The kernel (``sglang.kernels.ops.moe.muse_spark_hopper_nvfp4_moe``) reads the checkpoint's NVFP4 experts in a layout
of its own, so ``process_weights_after_loading`` repacks the raw ModelOpt tensors into it *instead of* into Marlin's
layout; only one copy of the expert weights ever stays resident.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch

from sglang.kernels.ops.moe import muse_spark_hopper_nvfp4_moe as hopper_moe
from sglang.kernels.ops.quantization.muse_spark_hopper_nvfp4_repack import (
    repack_nvfp4_experts,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_buffer

logger = logging.getLogger(__name__)

_WORKSPACE_NAME = "muse_spark_hopper_nvfp4_moe_workspace"
# The kernel dequantizes with a 2^-8 exponent bias folded into the scale; see hopper_nvfp4_moe.cuh.
_GLOBAL_SCALE_FACTOR = 256.0


def hopper_nvfp4_moe_supported(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_local_experts: int,
    group_size: Optional[int],
    params_dtype: torch.dtype,
) -> bool:
    """Whether the fused Hopper kernel can run these experts on the current device."""
    if not envs.SGLANG_ENABLE_MUSE_SPARK_HOPPER_NVFP4_MOE.get():
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    return (
        hidden_size == hopper_moe.HIDDEN_SIZE
        and intermediate_size == hopper_moe.INTERMEDIATE_SIZE
        and top_k == hopper_moe.TOP_K
        and 1 <= num_local_experts <= hopper_moe.MAX_LOCAL_EXPERTS
        and group_size == 16
        and params_dtype == torch.bfloat16
    )


def get_workspace(device: torch.device) -> Dict[str, torch.Tensor]:
    """The scratch tensors shared by every layer (layers run one at a time on one stream)."""

    def create() -> Dict[str, torch.Tensor]:
        layout = hopper_moe.workspace_layout(hopper_moe.BIG_MAX_TOKENS)
        return {
            name: torch.zeros(shape, dtype=dtype, device=device)
            for name, (shape, dtype) in layout.items()
        }

    return get_buffer(_WORKSPACE_NAME, create)


def repack_experts_for_hopper(layer: torch.nn.Module) -> None:
    """Replace the raw ModelOpt expert tensors of ``layer`` with the kernel's layout.

    Raises ValueError, leaving ``layer`` untouched, if the checkpoint cannot be represented.
    """
    # The repack's large temporaries must not leave cached segments that later layers' repacked
    # weights get carved from: such segments can never be released, and the KV pool is sized from
    # what is left, so release them around every repack.
    torch.cuda.empty_cache()
    w13 = repack_nvfp4_experts(
        layer.gate_up_proj.data,
        layer.gate_up_proj_weight_scale.data,
        interleave_gate_up=True,
    )
    torch.cuda.empty_cache()
    w2 = repack_nvfp4_experts(
        layer.down_proj.data,
        layer.down_proj_weight_scale.data,
        interleave_gate_up=False,
    )
    torch.cuda.empty_cache()
    # Stock Marlin collapses w13 to the gate's global scale and relies on the post-expert norm to cancel the
    # constant gain of the up projection; the kernel does the same.
    w13_global_scale = layer.gate_up_proj_weight_scale_2.data
    if w13_global_scale.dim() == 2:
        w13_global_scale = w13_global_scale[:, 0]
    gs13 = (w13_global_scale.float() * _GLOBAL_SCALE_FACTOR).contiguous()
    gs2 = (layer.down_proj_weight_scale_2.data.float() * _GLOBAL_SCALE_FACTOR).contiguous()

    for name in (
        "gate_up_proj",
        "down_proj",
        "gate_up_proj_weight_scale",
        "down_proj_weight_scale",
        "gate_up_proj_weight_scale_2",
        "down_proj_weight_scale_2",
    ):
        del layer._parameters[name]
    for name, value in (
        ("hopper_w13", w13),
        ("hopper_w2", w2),
        ("hopper_gs13", gs13),
        ("hopper_gs2", gs2),
    ):
        layer.register_parameter(
            name, torch.nn.Parameter(value, requires_grad=False)
        )
    torch.cuda.empty_cache()
    hopper_moe.load_module()
    get_workspace(w13.device)
    _log_allocator_state(w13.device)


_repacked_layers = 0


def _log_allocator_state(device: torch.device) -> None:
    global _repacked_layers
    _repacked_layers += 1
    if _repacked_layers % 16 == 1:
        free, _ = torch.cuda.mem_get_info(device)
        logger.info(
            "Hopper NVFP4 repack: %d layers, allocated %.2f GB, reserved %.2f GB, free %.2f GB",
            _repacked_layers,
            torch.cuda.memory_allocated(device) / 2**30,
            torch.cuda.memory_reserved(device) / 2**30,
            free / 2**30,
        )


def hopper_experts_forward(
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gs13: torch.Tensor,
    gs2: torch.Tensor,
    norm_weight: torch.Tensor,
    local_expert_offset: int,
    eps: float,
) -> torch.Tensor:
    """Post-expert-normed, top-k-weighted sum of the local experts (no all-reduce); ``topk_ids`` are global."""
    return hopper_moe.fused_experts(
        hidden_states.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_scores.to(torch.float32).contiguous(),
        w13,
        w2,
        gs13,
        gs2,
        norm_weight,
        get_workspace(hidden_states.device),
        local_expert_offset=local_expert_offset,
        eps=eps,
    )
