"""BF16 expert layers of Muse Spark Open on Hopper: stock's _forward_triton kernels with a per-shape tile table (one
config for both GEMMs, no split-K: each output sums its K products in the same order), other ranks' routes dropped at
the align instead of written as zero rows (a zero row adds nothing: same bits), and a [256] global -> local id table.
"""

import torch

from sglang.srt.layers.muse_spark.muse_spark_hopper import (
    hopper_enabled,
    hopper_unsupported,
)

HOPPER_BF16_MOE_CONFIGS = {
    1: (16, 64, 128, 8, 4, 5),
    64: (16, 64, 128, 8, 4, 5),
    128: (32, 128, 128, 8, 4, 3),
    256: (32, 128, 128, 8, 4, 3),
    512: (64, 64, 64, 8, 4, 3),
    1024: (64, 64, 64, 8, 4, 3),
    2048: (128, 256, 64, 1, 8, 4),
    4096: (128, 256, 64, 16, 8, 4),
    8192: (128, 256, 64, 16, 8, 4),
    16384: (128, 256, 64, 16, 8, 4),
}
_KEYS = (
    "BLOCK_SIZE_M",
    "BLOCK_SIZE_N",
    "BLOCK_SIZE_K",
    "GROUP_SIZE_M",
    "num_warps",
    "num_stages",
)


def hopper_bf16_moe_config(num_tokens):
    key = min(HOPPER_BF16_MOE_CONFIGS, key=lambda k: abs(k - num_tokens))
    return dict(zip(_KEYS, HOPPER_BF16_MOE_CONFIGS[key]))


def hopper_bf16_moe_setup(ex):
    w1, w2 = ex.gate_up_proj, ex.down_proj
    why = hopper_unsupported()
    if not why and (
        tuple(w1.shape) != (32, 8192, 4096) or tuple(w2.shape) != (32, 4096, 4096)
    ):
        why = f"expert GEMMs {tuple(w1.shape)} / {tuple(w2.shape)}, not 32 x [8192, 4096] / [4096, 4096]"
    if not hopper_enabled("BF", why):
        return
    g = torch.arange(ex.num_experts, device=w1.device)
    off = ex.local_expert_offset
    ids = torch.where((g >= off) & (g < off + ex.num_local_experts), g - off, -1).to(
        torch.int32
    )
    object.__setattr__(ex, "_hopper_bf16_expert_ids", ids)


def hopper_bf16_moe_forward(ex, hidden_states, topk_scores, topk_ids, post_expert_norm):
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        _MIN_TOKENS_FOR_FUSED,
        fused_post_expert_norm_weighted_sum,
    )
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        _fused_moe_kernel_sequence,
    )
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    ids = getattr(ex, "_hopper_bf16_expert_ids", None)
    if ids is None:
        raise RuntimeError(
            "Muse Spark Hopper BF16 MoE: hopper_bf16_moe_setup did not run at weight prep"
        )
    w1, w2 = ex.gate_up_proj, ex.down_proj
    x = hidden_states.contiguous()
    local = ids[topk_ids]
    cfg = hopper_bf16_moe_config(x.shape[0])
    sorted_ids, expert_ids, n_post_pad = moe_align_block_size(
        local, cfg["BLOCK_SIZE_M"], w1.shape[0], ignore_invalid_expert=True
    )
    out = _fused_moe_kernel_sequence(
        x,
        w1,
        w2,
        topk_scores.to(torch.float32).contiguous(),
        local,
        sorted_ids,
        expert_ids,
        n_post_pad,
        cfg,
        None,
        False,
        False,
        b1=None,
        b2=None,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        w1_scale=None,
        w2_scale=None,
        w1_zp=None,
        w2_zp=None,
        a1_scale=None,
        a2_scale=None,
        block_shape=None,
        activation="silu",
        is_gated=True,
        no_combine=True,
        inplace=False,
        apply_router_weight_on_input=False,
        routed_scaling_factor=None,
        gemm1_alpha=None,
        gemm1_limit=None,
        filter_expert=True,
        gate_up_interleaved=False,
    )
    weight, eps, weight_first = ex._finalize_norm_params(post_expert_norm)
    slot_ids = local
    if x.shape[0] < _MIN_TOKENS_FOR_FUSED:
        # Stock's BF16 finalize takes its torch path here, over zero-filled inactive slots.
        out = out.masked_fill((local < 0).unsqueeze(-1), 0)
        slot_ids = None
    return fused_post_expert_norm_weighted_sum(
        out,
        topk_scores,
        norm_weight=weight,
        eps=eps,
        weight_first=weight_first,
        apply_norm=post_expert_norm is not None,
        slot_expert_ids=slot_ids,
    ).to(hidden_states.dtype)
