"""Experimental adapter for the persistent W4A16 routed-expert kernel."""

import logging

import torch

logger = logging.getLogger(__name__)


def prepare(layer):
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    norm = getattr(layer, "post_expert_norm", None)
    weights = layer.gate_up_proj
    scales = layer.gate_up_proj_weight_scale_2
    gate_scales = layer.gate_up_proj_weight_scale
    down_scales = layer.down_proj_weight_scale
    down_global_scales = layer.down_proj_weight_scale_2
    if (
        weights.device.type != "cuda"
        or torch.cuda.get_device_capability(weights.device) != (9, 0)
        or layer.hidden_size != 4096
        or layer.intermediate_size_per_partition != 4096
        or layer.top_k != 8
        or layer.num_local_experts != 32
        or weights.dtype != torch.uint8
        or weights.shape != (32, 8192, 2048)
        or layer.down_proj.dtype != torch.uint8
        or layer.down_proj.shape != (32, 4096, 2048)
        or gate_scales.dtype != torch.float8_e4m3fn
        or gate_scales.shape != (32, 8192, 256)
        or down_scales.dtype != torch.float8_e4m3fn
        or down_scales.shape != (32, 4096, 256)
        or scales.dtype != torch.float32
        or scales.shape != (32, 2)
        or down_global_scales.dtype != torch.float32
        or down_global_scales.shape != (32,)
        or not torch.isfinite(scales).all().item()
        or not torch.isfinite(down_global_scales).all().item()
        or not isinstance(norm, MuseSpark1xRMSNormWithInputScale)
        or norm.weight is None
        or norm.weight.dtype != torch.bfloat16
        or norm.weight.shape != (4096,)
        or norm.weight.device != weights.device
        or not norm.zero_centered_gamma
        or norm.gain_center != 1
        or float(norm.eps) != 1e-8
    ):
        return None

    from sglang.srt.layers.muse_spark import muse_w4a16_candidate

    # The lookup-table policy needs two weight layouts. Keep the original
    # Marlin preparation for those layers to bound serving memory.
    if not muse_w4a16_candidate._scales_prmt_exact(gate_scales, down_scales):
        logger.info("W4A16 uses Marlin for a layer with unsupported block scales")
        return None

    candidate_weights = {
        "w13": weights.detach(),
        "w13_sf": gate_scales.detach(),
        "w13_gs": scales[:, 0].contiguous(),
        "w13_up_gs": scales[:, 1].contiguous(),
        "w2": layer.down_proj.detach(),
        "w2_sf": down_scales.detach(),
        "w2_gs": down_global_scales.detach().contiguous(),
        "post_norm_w": norm.weight.detach().contiguous(),
    }
    with torch.no_grad():
        state = muse_w4a16_candidate.prepare(
            candidate_weights,
            local_start=layer.local_expert_offset,
            local_count=layer.num_local_experts,
            compact=True,
        )
    if not state["wgs_only"]:
        raise RuntimeError("W4A16 serving preparation needs the single-copy WGS layout")
    state["norm"] = norm
    state["norm_weight"] = norm.weight
    weight_bytes = sum(t.numel() * t.element_size() for t in state["w"])
    scratch_bytes = sum(t.numel() * t.element_size() for t in state["scratch"])
    logger.info(
        "W4A16 layer=%s first_expert=%d weight_bytes=%d shared_scratch_bytes=%d",
        getattr(layer, "layer_id", None),
        layer.local_expert_offset,
        weight_bytes,
        scratch_bytes,
    )
    return state


def run(layer, hidden_states, topk_scores, topk_ids, post_expert_norm, pre_expert_norm):
    state = layer._muse_w4a16_state
    if (
        post_expert_norm is not state["norm"]
        or post_expert_norm.weight is not state["norm_weight"]
        or hidden_states.ndim != 2
        or hidden_states.shape[1] != 4096
        or hidden_states.dtype != torch.bfloat16
        or topk_ids.shape != (hidden_states.shape[0], 8)
        or topk_scores.shape != topk_ids.shape
        or hidden_states.device != state["norm_weight"].device
        or topk_ids.device != hidden_states.device
        or topk_scores.device != hidden_states.device
    ):
        raise RuntimeError("Input is incompatible with the prepared W4A16 layer")

    if hidden_states.shape[0] == 0:
        return hidden_states.new_zeros((0, 4096))

    if pre_expert_norm is not None:
        hidden_states = pre_expert_norm(hidden_states)
    from sglang.srt.layers.muse_spark import muse_w4a16_candidate

    return muse_w4a16_candidate.kernel_fn(
        {
            "hidden_states": hidden_states,
            "topk_ids": topk_ids,
            "topk_weights": topk_scores,
            "config": {
                "local_start": layer.local_expert_offset,
                "local_count": layer.num_local_experts,
            },
        },
        state,
    )
