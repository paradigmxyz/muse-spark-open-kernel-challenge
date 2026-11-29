"""Muse Spark NVFP4 routed experts on SM90: replaces the Marlin MoE path with fused W4A16 kernels (moe_layer and
moe_kernels for decode / verify batches, moe_prefill + moe_prefill.cu for prefill chunks), all reading one repacked
copy of the experts.

Numerics follow SGLang's Marlin path: one global scale per expert for gate and up (the gate column, rounded to
BF16 as Marlin does), FP32 accumulation, BF16 output.

Enabled by default on SM90 for the Muse NVFP4 experts (H = I = 4096, top-8); SGLANG_MUSE_SPARK_SM90_MOE=0 keeps Marlin.
"""

from __future__ import annotations

import logging
import threading

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

H = 4096
I = 4096
TOP_K = 8
_PREBUILT = []


def enabled() -> bool:
    return envs.SGLANG_MUSE_SPARK_SM90_MOE.get()


def supported(layer) -> bool:
    if not enabled() or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    return (
        layer.hidden_size == H
        and layer.intermediate_size_per_partition == I
        and layer.top_k == TOP_K
        and layer.moe_runner_config.is_gated
        and 1 <= layer.num_local_experts <= 32  # the kernels bucket at most 32 local experts; other geometries keep Marlin
    )


def _prebuild_others():
    # Compile the attention and projection extensions in the background while the experts load
    # (each builder takes its own lock; torch's build-dir baton serialises ranks per extension).
    if _PREBUILT:
        return
    _PREBUILT.append(True)
    from sglang.srt.layers.muse_spark_sm90 import bf16_linear, dense_enabled, router, shard_proj

    fns = [bf16_linear._build]
    if dense_enabled():
        fns += [router._ext, shard_proj._ext]
    from sglang.srt.layers.muse_spark_sm90 import verify_attention

    if verify_attention.enabled():
        fns.append(verify_attention._mod)
    for fn in fns:
        threading.Thread(target=fn, daemon=True).start()


def new_moe(w13, w13_sf, gs13, w2, w2_sf, gs2, local_start):
    """The layer object for these native params."""
    from sglang.srt.layers.muse_spark_sm90 import moe_layer

    return moe_layer.W4A16Experts(w13, w13_sf, gs13, w2, w2_sf, gs2, local_start)


def prepare_layer(layer) -> None:
    """Replace the Marlin repack: build the kernels' bank from the native NVFP4 params (gate_up_proj [E, 2I, H/2]
    gate rows first, down_proj [E, H, I/2], E4M3 block scales) and free the natives, so the layer holds one copy
    of its experts."""
    from sglang.srt.layers.muse_spark_sm90 import moe_prefill

    gs13 = layer.gate_up_proj_weight_scale_2
    gs13 = gs13[:, 0] if gs13.dim() == 2 else gs13
    m = new_moe(layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data, gs13.data, layer.down_proj.data,
                layer.down_proj_weight_scale.data, layer.down_proj_weight_scale_2.data, layer.local_expert_offset)
    layer.w4a16_moe = m
    _prebuild_others()
    m.ws_ok = bool(moe_prefill.threshold()) and m.nl == moe_prefill.NL
    if m.ws_ok:
        moe_prefill.prepare(m.w13.device)
    elif moe_prefill.threshold():
        logger.warning("moe_layer: layer at expert offset %d (%d experts) not covered by the prefill kernel", m.ls, m.nl)
    for name in ("gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale",
                 "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2"):
        if name in layer._parameters:
            del layer._parameters[name]


__all__ = ["enabled", "new_moe", "prepare_layer", "supported"]
