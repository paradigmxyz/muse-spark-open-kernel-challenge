"""Pass-through kernels that call the stock path through every hook site.

Enabling them (SGLANG_MUSE_SPARK_SM90_KERNELS=linear=passthrough,...) must give
the same tokens as stock at temperature 0; that checks the hook plumbing, CUDA
graph capture and the decline paths before a real kernel is plugged in.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sglang.srt.layers.muse_spark_sm90 import register

NAME = "passthrough"


def _linear(site, x, weight):
    if x.dim() != 2:
        return None
    return F.linear(x, weight)


def _router(x, gate, stock_split2):
    return gate.forward_split2(x) if stock_split2 else None


def _moe_experts(experts, x, topk_scores, topk_ids):
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
        fused_post_expert_norm_weighted_sum,
    )

    if experts._post_expert_norm_weight is None:
        return None
    expert_outputs, local_topk_ids = experts._marlin_expert_outputs(
        x, topk_scores, topk_ids
    )
    return fused_post_expert_norm_weighted_sum(
        expert_outputs,
        topk_scores,
        norm_weight=experts._post_expert_norm_weight,
        eps=experts._post_expert_norm_eps,
        weight_first=experts._post_expert_norm_weight_first,
        slot_expert_ids=local_topk_ids,
    )


def _attention(attn_module, q, k, v, forward_batch):
    return attn_module.attn(q, k, v, forward_batch, save_kv_cache=True)


def _decoder_layer(layer, positions, stream, attn_input, forward_batch):
    return None


def _weights_loaded(model):
    torch.cuda.synchronize()


register("linear", NAME, _linear)
register("router", NAME, _router)
register("moe_experts", NAME, _moe_experts)
register("attention", NAME, _attention)
register("decoder_layer", NAME, _decoder_layer)
register("weights_loaded", NAME, _weights_loaded)
