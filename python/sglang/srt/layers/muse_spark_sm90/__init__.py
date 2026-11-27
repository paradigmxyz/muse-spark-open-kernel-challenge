"""Muse Spark's SM90 path: the Hopper counterpart of the Blackwell paths selected in muse_spark_expert_tp."""

from __future__ import annotations

import logging

from sglang.srt.runtime_context import get_parallel, get_platform

logger = logging.getLogger(__name__)

_active = False


def sm90_supported() -> bool:
    """Whether this server can run the SM90 path: Hopper, TP8 / EP8, and NVFP4
    experts resolved to the Marlin runner (the shapes its kernels are built for)."""
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
        _resolve_moe_runner_backend,
    )

    parallel = get_parallel()
    return (
        get_platform().device_sm == 90
        and parallel.tp_size == 8
        and parallel.moe_ep_size == 8
        and _resolve_moe_runner_backend().is_marlin()
    )


def sm90_active() -> bool:
    """Whether a Muse Spark model bound the SM90 path in this process."""
    return _active


def set_sm90_active() -> None:
    global _active
    _active = True


def bind_sm90_path(model) -> None:
    """Bind the SM90 blocks at load."""
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark_sm90 import attention, placement
    from sglang.srt.layers.muse_spark_sm90.moe import (
        DECODE_MAX,
        Sm90MoEBlock,
        build_extensions,
    )

    layers = model.model.language_model.layers
    moe = [
        i
        for i, layer in enumerate(layers)
        if layer.is_moe_layer
        and isinstance(layer.mlp.experts, MuseSpark1xFp4Experts)
        and layer.mlp.experts.use_marlin
    ]
    build_extensions()
    if moe:
        for i in moe:
            if i + 1 >= len(layers):
                raise ValueError(
                    "SM90 MoE block: the last layer has no next input norm"
                )
            block = layers[i]._sm90_moe = Sm90MoEBlock(
                layers[i], layers[i + 1], layers[i].mlp.ep_rank
            )
            block.dec_last = i + 1 not in moe
            block.lm = model.model.language_model
            layers[i]._sm90_capable = True
        bf16 = (
            [
                i
                for i, layer in enumerate(layers)
                if layer.is_moe_layer
                and i not in moe
                and isinstance(layer.mlp.experts, MuseSpark1xBf16Experts)
            ]
            if get_tp_group().world_size > 1
            else []
        )
        run = set(moe) | set(bf16)
        sp = layernorm_sp.layernorm_sp_enabled()
        for i in bf16:
            layers[i]._sm90_moe = Sm90MoEBlock(
                layers[i],
                layers[i + 1] if i + 1 < len(layers) else None,
                layers[i].mlp.ep_rank,
                bf16=True,
            )
            layers[i]._sm90_moe.lm = model.model.language_model
            layers[i]._sm90_capable = True
        if sp:
            for i in run:
                layers[i].mlp._sm90_sp_experts = layers[i]._sm90_moe.sp_experts
            for layer in layers:
                layer.self_attn.qkv_proj._sp_sm90 = layer.self_attn.o_proj._sp_sm90 = (
                    True
                )
        if get_tp_group().world_size > 1:
            placement.ACTIVE = placement.Sm90Placement(
                [layers[i]._sm90_moe for i in moe], DECODE_MAX + 1
            )
    attention.build_extensions()
    for layer in layers:
        layer.self_attn._sm90_attention = attention.Sm90Attention(layer.self_attn)
    set_sm90_active()
    from sglang.srt.utils import log_info_on_rank0

    log_info_on_rank0(
        logger,
        f"Muse Spark runs the SM90 path: MoE block on {len(moe)} layers, verify attention on all",
    )


def try_sm90_layer_forward(layer, positions, stream, attn_input, forward_batch):
    """Run the layer on the SM90 path; None for stock (sequence-parallel prefill, BF16 expert layers)."""
    block = layer._sm90_moe
    mode = forward_batch.forward_mode
    if block is None or block.bf16:
        return None
    if mode.is_extend() and not mode.is_target_verify():
        from sglang.srt.layers import layernorm_sp

        if layernorm_sp.runs_sp(mode):
            return None
    tokens = positions.shape[-1]
    partial = block.fused_reduce(tokens)
    a = layer.self_attn(positions, attn_input, forward_batch, reduce=not partial)
    return block(stream, a, forward_batch, partial)
