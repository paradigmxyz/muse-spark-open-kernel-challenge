"""Muse Spark NVFP4 expert layers on the SM90 W4A16 kernels (sglang.kernels.ops.gemm.sm90_nvfp4_moe).

`prepare` repacks an eligible layer's Marlin-format bank once at load and frees the original; a layer that does not
match the kernels' shapes, scale domain or device keeps the stock Marlin path. `expert_outputs` picks the kernel by
expected local routes. See the kernel module for why the outputs are lossless.
"""

from __future__ import annotations

import logging

import torch

from sglang.kernels.ops.gemm import sm90_nvfp4_moe as kernel
from sglang.srt.layers.muse_spark import muse_spark_expert_helpers as expert_helpers
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    nvfp4_marlin_process_global_scale,
)

logger = logging.getLogger(__name__)


def _eligible(layer) -> bool:
    if (
        layer.params_dtype != torch.bfloat16
        or layer.quant_config.group_size != 16
        or layer.num_local_experts != kernel.LOCAL_EXPERTS
        or layer.hidden_size != kernel.HIDDEN
        or layer.intermediate_size_per_partition != kernel.HIDDEN
        or layer.top_k != kernel.TOP_K
        # The kernels take routes through the EP id map; without one (no EP) Marlin runs.
        or layer._expert_map is None
        or not layer.gate_up_proj.is_cuda
        or torch.cuda.get_device_capability(layer.gate_up_proj.device) != (9, 0)
    ):
        return False
    expected = {
        "gate_up_proj": (32, 8192, 2048),
        "down_proj": (32, 4096, 2048),
        "gate_up_proj_weight_scale": (32, 8192, 256),
        "down_proj_weight_scale": (32, 4096, 256),
    }
    for name, shape in expected.items():
        value = getattr(layer, name)
        if tuple(value.shape) != shape or not value.is_contiguous():
            return False
        if value.device != layer.gate_up_proj.device:
            return False
    if layer.gate_up_proj.dtype != torch.uint8 or layer.down_proj.dtype != torch.uint8:
        return False
    for name in ("gate_up_proj_weight_scale", "down_proj_weight_scale"):
        value = getattr(layer, name)
        if value.dtype != torch.float8_e4m3fn:
            return False
        # The conservative domain avoids subnormal/sign/NaN decoder differences.
        raw = value.view(torch.uint8)
        if bool(((raw < 64) | (raw > 126)).any()):
            return False
    return True


@torch.no_grad()
def prepare(layer) -> bool:
    if not _eligible(layer):
        return False
    for name in ("gate_up_proj_weight_scale_2", "down_proj_weight_scale_2"):
        value = getattr(layer, name)
        if value.device != layer.gate_up_proj.device or value.dtype != torch.float32:
            return False
    gate_scale = layer.gate_up_proj_weight_scale_2
    if gate_scale.ndim == 2:
        gate_scale = gate_scale[:, 0]
    if gate_scale.shape != (32,) or layer.down_proj_weight_scale_2.shape != (32,):
        return False
    processed = [
        nvfp4_marlin_process_global_scale(value.to(torch.bfloat16)).float().contiguous()
        for value in (gate_scale, layer.down_proj_weight_scale_2)
    ]
    if any(not bool(torch.isfinite(value).all()) for value in processed):
        return False
    device = layer.gate_up_proj.device
    try:
        kernel.build()
    except Exception as error:  # noqa: BLE001 - any build failure means Marlin
        logger.warning("NVFP4 SM90 expert kernel unavailable, using Marlin: %s", error)
        return False
    workspace = kernel.workspace(device)
    for native, scale_name, target, is_gate in (
        ("gate_up_proj", "gate_up_proj_weight_scale", "_w4a16_gate", True),
        ("down_proj", "down_proj_weight_scale", "_w4a16_down", False),
    ):
        packed = kernel.pack_projection(
            getattr(layer, native), getattr(layer, scale_name), gate_up=is_gate
        )
        layer.register_buffer(target, packed, persistent=False)
        delattr(layer, native)
        delattr(layer, scale_name)
        # Return the freed bank to the driver, or 224 MiB per layer stays reserved.
        torch.cuda.empty_cache()
    layer.register_buffer("_w4a16_gate_scale", processed[0], persistent=False)
    layer.register_buffer("_w4a16_down_scale", processed[1], persistent=False)
    for name in (
        "gate_up_proj_weight_scale_2",
        "down_proj_weight_scale_2",
        "w13_blockscale_swizzled",
        "w2_blockscale_swizzled",
    ):
        if hasattr(layer, name):
            delattr(layer, name)
    # Entry 0 is the -1 dropped-route sentinel, entry g + 1 the local id of global expert g.
    local_map = torch.nn.functional.pad(
        layer._expert_map.to(torch.int32), (1, 0), value=-1
    )
    layer.register_buffer("_w4a16_local_map", local_map, persistent=False)
    object.__setattr__(layer, "_w4a16_workspace", workspace)
    layer._w4a16_ready = True
    return True


def expert_weights_by_slot(layer) -> list[torch.Tensor]:
    """The packed bank as per-expert rows; pack_projection lays experts end to end."""
    experts = layer.num_local_experts
    return [
        layer._w4a16_gate.view(experts, -1),
        layer._w4a16_down.view(experts, -1),
        layer._w4a16_gate_scale,
        layer._w4a16_down_scale,
    ]


def expert_outputs(layer, hidden_states: torch.Tensor, topk_ids: torch.Tensor):
    x = hidden_states.contiguous()
    bank = (
        layer._w4a16_gate,
        layer._w4a16_down,
        layer._w4a16_gate_scale,
        layer._w4a16_down_scale,
    )
    expected_routes = (
        x.shape[0] * kernel.TOP_K * layer.num_local_experts // layer.global_num_experts
    )
    if (
        expected_routes <= kernel.GROUPED_MIN_ROUTES
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
    ):
        slots, local_ids = kernel.expert_slots_mapped(
            x, topk_ids, layer._w4a16_local_map, *bank, layer._w4a16_workspace
        )
        return slots, local_ids, None
    if expert_helpers.enabled(layer, x.shape[0]) and topk_ids.dtype == torch.int32:
        return expert_helpers.expert_outputs(layer, x, topk_ids, bank)
    from sglang.kernels.ops.gemm.sm90_nvfp4_moe_route import mapped_local_expert_positions

    local_ids, counts, positions = mapped_local_expert_positions(
        topk_ids, layer._w4a16_local_map, kernel.LOCAL_EXPERTS
    )
    rows, slot_rows = kernel.expert_rows(x, local_ids, *bank, route_data=(counts, positions))
    return rows, local_ids, slot_rows
