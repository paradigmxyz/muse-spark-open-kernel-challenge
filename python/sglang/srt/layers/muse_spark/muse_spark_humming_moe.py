"""Muse Spark NVFP4 routed experts on Humming's W4A16 GEMMs.

Humming keeps NVFP4 as the checkpoint stores it (E2M1 weights, an E4M3 scale
per 16, one FP32 scale per expert) and its INDEXED GEMM reads the same block
alignment as Marlin, so only the two expert GEMMs differ from the Marlin path;
routing, the activation and the post-expert-norm finalize are shared.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import torch
from torch import nn

from sglang.srt.layers.muse_spark.muse_spark_humming_tuning import (
    block_m_for,
    ep_tuning_tables,
    ep_valid_shape_m,
)

if TYPE_CHECKING:
    from humming.schema import HummingWeightSchema

# FP32 accumulation: Humming's F16 accumulation is lower precision than Marlin's.
_COMPUTE_CONFIG = json.dumps({"use_f16_accum": False, "gemm_type": "indexed"})
# Humming's MoE padding, as in SGLang's prepare_humming_moe_layer.
_PAD_N, _PAD_K = 256, 128


@torch.no_grad()
def prepare_humming_experts(layer: nn.Module) -> None:
    """Move the checkpoint's NVFP4 experts into Humming's layout, one copy kept."""
    from humming.config import GemmType, MmaType
    from humming.layer import HummingMethod
    from humming.schema import HummingInputSchema

    inter, hidden = layer.intermediate_size_per_partition, layer.hidden_size
    for sublayer, native, (size_n, size_k), n_stacks in (
        ("w13", "gate_up_proj", (2 * inter, hidden), [inter, inter]),
        ("w2", "down_proj", (hidden, inter), [hidden]),
    ):
        schema = _adopt_checkpoint_tensors(
            layer, sublayer=sublayer, native=native, n_stacks=n_stacks, size_k=size_k
        )
        meta = HummingMethod.prepare_layer_meta(
            layer=layer,
            shape_n=size_n,
            shape_k=size_k,
            weight_schema=schema,
            input_schema=HummingInputSchema(),
            num_experts=layer.num_local_experts,
            pad_n_to_multiple=_PAD_N,
            pad_k_to_multiple=_PAD_K,
            torch_dtype=layer.params_dtype,
            sublayer_name=sublayer,
        )
        # With nothing to pad, Humming's pad step only clones every tensor, a
        # transient full copy of the sublayer.
        HummingMethod.transform_humming_layer(
            layer,
            sublayer_name=sublayer,
            already_padded=meta.pad_shape_n == 0 and meta.pad_shape_k == 0,
        )

    tables = ep_tuning_tables(
        *(
            HummingMethod.get_default_tuning_configs(
                layer=layer, gemm_type=GemmType.INDEXED, sublayer_name=sublayer
            )
            for sublayer in ("w13", "w2")
        ),
        use_wgmma=layer.humming_metas["w13"].mma_type == MmaType.WGMMA,
    )
    layer.humming_tables = dict(zip(("w13", "w2"), tables))
    layer.humming_tuning_configs = {
        sublayer: json.dumps(table) for sublayer, table in layer.humming_tables.items()
    }


def _adopt_checkpoint_tensors(
    layer: nn.Module, *, sublayer: str, native: str, n_stacks: list[int], size_k: int
) -> HummingWeightSchema:
    """Rebind one projection's checkpoint tensors under Humming's schema names.

    The schema only reinterprets them, so the new parameters alias the
    checkpoint storage and nothing is copied here.
    """
    from humming import dtypes
    from humming.config.enum import WeightScale2Type
    from humming.schema.modelopt import ModeloptNvfp4WeightSchema

    scale_2 = getattr(layer, f"{native}_weight_scale_2")
    if sublayer == "w13":
        # One FP32 scale per expert, the gate's, as on the Marlin path: a
        # gate/up pair makes the schema fold it into BF16 group scales.
        scale_2 = scale_2[:, 0]
    schema, tensors = ModeloptNvfp4WeightSchema().convert_humming(
        tensors={
            "weight": getattr(layer, native),
            "weight_scale": getattr(layer, f"{native}_weight_scale"),
            "weight_scale_2": scale_2.contiguous(),
        },
        shape_n_stacks=n_stacks,
        shape_k_stacks=[size_k],
        param_dtype=layer.params_dtype,
        num_experts=layer.num_local_experts,
    )
    if (
        schema.weight_scale_2_type != WeightScale2Type.TENSOR
        or schema.bs_dtype != dtypes.float8e4m3
    ):
        raise ValueError(
            f"Humming would requantize the {sublayer} NVFP4 scales ({schema}); "
            "expected E4M3 group scales and one FP32 scale per expert."
        )
    for suffix in ("", "_weight_scale", "_weight_scale_2"):
        delattr(layer, native + suffix)
    for name, tensor in tensors.items():
        setattr(layer, f"{sublayer}_{name}", nn.Parameter(tensor, requires_grad=False))
    return schema


def humming_expert_outputs(
    layer: nn.Module, *, hidden_states: torch.Tensor, topk_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-route outputs [tokens, top_k, hidden] and local expert ids [tokens, top_k].

    Rows of routes to other ranks are left undefined; the finalize skips them
    by their local id of -1.
    """
    from humming.layer import HummingMethod

    from sglang.kernels.ops.activation.activation import silu_and_mul

    hidden_states = hidden_states.contiguous()
    num_tokens, hidden = hidden_states.shape
    top_k = topk_ids.shape[1]
    inter = layer.intermediate_size_per_partition
    valid_shape_m = ep_valid_shape_m(
        num_tokens=num_tokens,
        top_k=top_k,
        num_local_experts=layer.num_local_experts,
        num_global_experts=layer.global_num_experts,
    )
    local_ids, sorted_ids, block_experts, num_tokens_padded = _align_routes(
        layer,
        topk_ids=topk_ids,
        block_m=block_m_for(layer.humming_tables["w13"], valid_shape_m),
    )
    routes = num_tokens * top_k
    # GEMM 2 writes over GEMM 1's output, dead once activated, as Marlin's
    # cache13 does.
    gate_up_down = hidden_states.new_empty((routes * max(2 * inter, hidden),))
    gate_up = gate_up_down[: routes * 2 * inter].view(routes, 2 * inter)
    down = gate_up_down[: routes * hidden].view(routes, hidden)
    activated = hidden_states.new_empty((routes, inter))
    moe_kwargs = dict(
        sorted_ids=sorted_ids,
        expert_ids=block_experts,
        num_tokens_padded=num_tokens_padded,
        valid_shape_m=valid_shape_m,
        compute_config=_COMPUTE_CONFIG,
    )
    HummingMethod.forward_layer(
        layer=layer,
        inputs=hidden_states,
        outputs=gate_up,
        top_k=top_k,
        sublayer_name="w13",
        tuning_config=layer.humming_tuning_configs["w13"],
        **moe_kwargs,
    )
    # Local routes only; SGLang's Humming runner activates every route.
    silu_and_mul(gate_up, activated, expert_ids=local_ids.view(-1), expert_step=1)
    HummingMethod.forward_layer(
        layer=layer,
        inputs=activated,
        outputs=down,
        top_k=1,
        sublayer_name="w2",
        tuning_config=layer.humming_tuning_configs["w2"],
        **moe_kwargs,
    )
    return down.view(num_tokens, top_k, hidden), local_ids


def _align_routes(
    layer: nn.Module, *, topk_ids: torch.Tensor, block_m: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.moe.moe_align_ep_local import (
        MAX_ROUTES as EP_LOCAL_ALIGN_MAX_ROUTES,
    )
    from sglang.kernels.ops.moe.moe_align_ep_local import moe_align_ep_local
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        _map_topk_ids_to_local_experts,
    )

    expert_map = layer._expert_map
    if expert_map is not None and 0 < topk_ids.numel() <= EP_LOCAL_ALIGN_MAX_ROUTES:
        return moe_align_ep_local(
            topk_ids=topk_ids,
            expert_map=expert_map,
            num_local_experts=layer.num_local_experts,
            block_size=block_m,
        )
    local_ids = topk_ids.to(torch.int32)
    if expert_map is not None:
        local_ids = _map_topk_ids_to_local_experts(local_ids, expert_map)
    local_ids = local_ids.contiguous()
    sorted_ids, block_experts, num_tokens_padded = moe_align_block_size(
        local_ids, block_m, layer.num_local_experts, ignore_invalid_expert=True
    )
    return local_ids, sorted_ids, block_experts, num_tokens_padded


__all__ = ["humming_expert_outputs", "prepare_humming_experts"]
