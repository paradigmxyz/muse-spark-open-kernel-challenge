import logging
from typing import Optional
import torch
logger = logging.getLogger(__name__)
NUM_LOCAL_EXPERTS, WIDTH, TOP_K, EPS = 32, 4096, 8, 1e-8
SCALE_BYTES = (0x08, 0x7E)
_NATIVE_BIG = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
)
_MARLIN = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale",
    "w2_weight_scale",
    "w13_weight_scale_2",
    "w2_weight_scale_2",
    "w13_bias",
    "w2_bias",
)
class BlockMajorWeights:
    def __init__(self, *, w13, w2, gs13, gs2, w1p) -> None:
        self.w13, self.w2, self.gs13, self.gs2, self.w1p = w13, w2, gs13, gs2, w1p
        self.normw = (w1p - 1.0).to(torch.bfloat16).contiguous()
def weights_of(layer) -> Optional[BlockMajorWeights]:
    return layer.__dict__.get("muse_opt_weights")
def set_weights(layer, weights: Optional[BlockMajorWeights]) -> None:
    object.__setattr__(layer, "muse_opt_weights", weights)
def free_native(layer) -> None:
    for name in _NATIVE_BIG:
        layer._parameters.pop(name, None)
def free_marlin(layer) -> None:
    for name in _MARLIN:
        layer._parameters.pop(name, None)
    layer.__dict__.pop("workspace", None)
def _why_not(layer, post_expert_norm) -> Optional[str]:
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
    shape = (
        layer.num_local_experts,
        layer.hidden_size,
        layer.intermediate_size_per_partition,
        layer.top_k,
    )
    if shape != (NUM_LOCAL_EXPERTS, WIDTH, WIDTH, TOP_K):
        return f"experts/hidden/intermediate/top_k {shape}"
    if not isinstance(post_expert_norm, MuseSpark1xRMSNormWithInputScale):
        return "post-expert norm is not the weight-first form"
    if abs(post_expert_norm.eps - EPS) > 1e-12:
        return f"post-expert norm eps {post_expert_norm.eps}"
    return None
def convert_weights(layer) -> Optional[BlockMajorWeights]:
    try:
        return _convert_weights(layer)
    except Exception as exc:
        logger.warning(
            "muse_spark_opt experts: layer stays on Marlin (%s: %s)", type(exc).__name__, exc
        )
        return None
def _convert_weights(layer) -> Optional[BlockMajorWeights]:
    from sglang.srt.layers.muse_spark_opt import prefill_moe
    post_expert_norm = layer.post_expert_norm
    reason = _why_not(layer, post_expert_norm)
    if reason is None:
        w13, bad13, scale13 = prefill_moe.repack_block_major(
            layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data, "w13"
        )
        w2, bad2, scale2 = prefill_moe.repack_block_major(
            layer.down_proj.data, layer.down_proj_weight_scale.data, "w2"
        )
        low, high = min(scale13[0], scale2[0]), max(scale13[1], scale2[1])
        if bad13 + bad2:
            reason = f"{bad13 + bad2} repack round-trip mismatches"
        elif low < SCALE_BYTES[0] or high > SCALE_BYTES[1]:
            reason = f"scale bytes {low:#x}..{high:#x}"
    if reason is not None:
        logger.warning("muse_spark_opt experts: layer stays on Marlin (%s)", reason)
        return None
    return BlockMajorWeights(
        w13=w13,
        w2=w2,
        gs13=layer.gate_up_proj_weight_scale_2.data[:, 0].float().contiguous(),
        gs2=layer.down_proj_weight_scale_2.data.float().contiguous(),
        w1p=post_expert_norm._get_effective_weight().float().contiguous(),
    )
