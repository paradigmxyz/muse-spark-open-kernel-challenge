"""BF16-activation NVFP4 Muse experts through Humming's indexed GEMMs.

Preserve Marlin's exponent normalization and BF16 global-scale boundary.
Activations remain BF16 and stream-K's BF16 partial reduction is disabled.
"""

from __future__ import annotations

import functools
import json

import torch

from sglang.srt.utils.custom_op import register_custom_op


_ROUTE_TILE = 16
_MARLIN_BF16_SCALE_SHIFT = 119


@torch.no_grad()
def prepare_humming_experts(layer):
    from humming.layer import HummingMethod
    from humming.schema import HummingInputSchema, HummingWeightSchema

    if layer.params_dtype != torch.bfloat16:
        raise ValueError("Muse Humming W4A16 requires BF16 activations")
    if layer.hidden_size % 256 or layer.intermediate_size_per_partition % 256:
        raise ValueError("Muse Humming expert dimensions must be divisible by 256")
    if layer.quant_config.group_size != 16:
        raise ValueError("Muse Humming NVFP4 requires group-16 FP8 scales")
    # Only one packed layout survives processing. The temporary alias names
    # are removed after each projection's tensors have been transformed.
    names = (
        ("w13", "gate_up_proj", 2 * layer.intermediate_size_per_partition, layer.hidden_size),
        ("w2", "down_proj", layer.hidden_size, layer.intermediate_size_per_partition),
    )
    for prefix, source, n, k in names:
        weight = getattr(layer, source)
        scale = getattr(layer, source + "_weight_scale")
        global_scale = getattr(layer, source + "_weight_scale_2")
        if prefix == "w13" and global_scale.ndim == 2:
            # Match the stock Marlin branch's shared gate/up scale. Keeping
            # the up scale here would change the served checkpoint's math.
            global_scale = global_scale[:, 0]
        output_scale = (global_scale.to(torch.bfloat16) * (2.0 ** _MARLIN_BF16_SCALE_SHIFT)).contiguous()
        layer.register_buffer("_humming_" + prefix + "_output_scale", output_scale, persistent=False)
        setattr(layer, prefix + "_weight", torch.nn.Parameter(weight.view(torch.int32), requires_grad=False))
        setattr(layer, prefix + "_weight_scale", scale)
        setattr(layer, prefix + "_weight_scale_2", torch.nn.Parameter(
            torch.full((layer.num_local_experts,), 2.0 ** -_MARLIN_BF16_SCALE_SHIFT,
                       device=weight.device, dtype=torch.float32), requires_grad=False))
        HummingMethod.prepare_layer_meta(layer, shape_n=n, shape_k=k,
            num_experts=layer.num_local_experts, torch_dtype=torch.bfloat16,
            weight_schema=HummingWeightSchema(b_dtype="float4e2m1", bs_dtype="float8e4m3",
                weight_scale_group_size=16, weight_scale_2_type="tensor"),
            input_schema=HummingInputSchema(a_dtype="bfloat16"), sublayer_name=prefix)
        HummingMethod.transform_humming_layer(layer, sublayer_name=prefix)
        for suffix in ("", "_weight_scale", "_weight_scale_2"):
            delattr(layer, source + suffix)
    # No stream-K reduction executes, so graph replays do not mutate these
    # locks. Keep the standard Humming ABI without borrowing Marlin scratch.
    layer.register_buffer("locks", torch.zeros(1024, device=layer.w13_weight.device,
                                              dtype=torch.int32), persistent=False)


@functools.lru_cache(maxsize=256)
def _device_tactic(meta, routed_rows, context, device, route_tile=_ROUTE_TILE):
    from humming.config import GemmType
    from humming.tune import get_heuristics_class

    policy = get_heuristics_class(device=device)

    class CurrentDevicePolicy(policy):
        @classmethod
        def get_num_sms(cls):
            return torch.cuda.get_device_properties(device).multi_processor_count

    # Bypass the package's device-agnostic heuristic LRU. Configurations and
    # compiled IDs belong to this device/context, just like its kernel registry.
    config = dict(CurrentDevicePolicy.get_config(meta, shape_m=routed_rows,
                                                use_f16_accum=False, gemm_type=GemmType.INDEXED))
    config.update(use_stream_k=False, use_f16_accum=False, num_write_splits=1)
    if route_tile:
        # A zero tile requests the unmodified heuristic for the common-tile
        # decision. Both GEMMs subsequently use the selected producer tile.
        old_block, old_warp = config["block_shape"], config["warp_shape"]
        m_warps = 1 if route_tile == _ROUTE_TILE else old_block[0] // old_warp[0]
        config["block_shape"] = (route_tile, old_block[1], old_block[2])
        config["warp_shape"] = (route_tile // m_warps, old_warp[1], old_warp[2])
    return config


def _tactic(meta, routed_rows):
    return _device_tactic(meta, routed_rows, _accurate_kernel_type().current_context(),
                          torch.cuda.current_device())


@functools.lru_cache(maxsize=1)
def _accurate_kernel_type():
    from humming.kernel.humming import HummingKernel

    class AccurateMuseHummingKernel(HummingKernel):
        # Stock Marlin emits BF16 subnormals before its global multiply.
        # Humming's default --use_fast_math flushes these in the FP32
        # epilogue. Compile this independent kernel without fast math.
        disable_fast_math = True

    return AccurateMuseHummingKernel


@functools.lru_cache(maxsize=256)
def _context_kernel(meta, routed_rows, context, device, route_tile):
    assert _accurate_kernel_type().current_context() == context
    assert torch.cuda.current_device() == device
    layer_config = json.loads(meta.to_str())
    layer_config.pop("sublayer_name", None)
    config = layer_config | {"gemm_type": "indexed", "use_f16_accum": False} | _device_tactic(meta, routed_rows, context, device, route_tile)
    num_sms = config.pop("num_sms", 0)
    kernel = _accurate_kernel_type()(**config)
    # Pinned Humming's public launcher accepts this standard four-word
    # registry entry. No package class, compiler flag or cache is mutated.
    return torch.tensor([0, 1 << 30, kernel.kernel_id, num_sms], dtype=torch.int64, device="cpu")


def _compiled_tactic(meta, routed_rows, route_tile=_ROUTE_TILE):
    return _context_kernel(meta, routed_rows, _accurate_kernel_type().current_context(),
                            torch.cuda.current_device(), route_tile)


@register_custom_op(mutates_args=["out"])
def _run_muse_humming_bf16(
    configs: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
    global_scale: torch.Tensor, sorted_ids: torch.Tensor, expert_ids: torch.Tensor,
    count: torch.Tensor, locks: torch.Tensor, topk: int, hint: int, out: torch.Tensor,
) -> None:
    from humming.ops import launch_kernel

    launch_kernel(configs=configs, inputs=x, weight=weight, weight_scale=weight_scale,
        weight_scale_2=global_scale, outputs=out, sorted_ids=sorted_ids,
        expert_ids=expert_ids, num_tokens_padded=count, locks=locks,
        top_k=topk, valid_shape_m=hint)


def _project(layer, x, ids, tables, topk, prefix, out, *, route_tile=_ROUTE_TILE):
    meta = layer.humming_metas[prefix]
    # Only the tuning hint is EP-adjusted; the actual input shape and GPU
    # route counts continue to bound execution and output indexing.
    expected_local_rows = max(1, (ids.numel() * layer.num_local_experts + layer.global_num_experts - 1)
                              // layer.global_num_experts)
    _run_muse_humming_bf16(_compiled_tactic(meta, expected_local_rows, route_tile), x,
        getattr(layer, prefix + "_weight"), getattr(layer, prefix + "_weight_scale"),
        getattr(layer, prefix + "_weight_scale_2"), *tables, layer.locks,
        topk, expected_local_rows, out)
    return out


def _common_route_tile(layer, ids):
    expected_rows = max(1, (ids.numel() * layer.num_local_experts + layer.global_num_experts - 1)
                       // layer.global_num_experts)
    context, device = _accurate_kernel_type().current_context(), torch.cuda.current_device()
    proposed = min(_device_tactic(layer.humming_metas[prefix], expected_rows, context, device, 0)
                   ["block_shape"][0] for prefix in ("w13", "w2"))
    # Keep the validated decode tile; use common power-of-two producer tiles
    # for denser batches, without changing packed weights or GEMM arithmetic.
    tile = _ROUTE_TILE
    while tile * 2 <= min(proposed, 128):
        tile *= 2
    return tile


def humming_experts_forward(layer, hidden_states, topk_scores, topk_ids, post_expert_norm,
                            pre_expert_norm=None, *, topk_ids_are_local=False):
    from sglang.kernels.ops.activation.activation import scaled_silu_and_mul
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts

    if post_expert_norm is None:
        raise ValueError("Muse Humming W4A16 requires the checkpoint's post-expert norm")
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError("Muse Humming W4A16 requires BF16 input")
    if hidden_states.shape[0] == 0:
        return hidden_states.new_empty((0, layer.hidden_size))
    if pre_expert_norm is not None:
        hidden_states = pre_expert_norm(hidden_states)
    hidden_states = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32)
    if layer._expert_map is not None and not topk_ids_are_local:
        ids = _map_topk_ids_to_local_experts(ids, layer._expert_map)
    ids = ids.contiguous()
    # Humming's scheduler requires every emitted expert ID to be nonnegative.
    # Its existing producer contract drops inactive routes on the GPU.
    route_tile = _common_route_tile(layer, ids)
    tables = moe_align_block_size(ids, route_tile, layer.num_local_experts,
                                 ignore_invalid_expert=True)
    topk = ids.shape[1]
    # Match Marlin's live allocation pattern: GEMM2 overwrites the no-longer
    # needed gate/up output, while the activation remains in a separate buffer.
    routes = ids.numel()
    gate_width = 2 * layer.intermediate_size_per_partition
    shared = torch.empty(routes * max(gate_width, layer.hidden_size),
                         device=hidden_states.device, dtype=hidden_states.dtype)
    gate_up = shared[:routes * gate_width].view(routes, gate_width)
    _project(layer, hidden_states, ids, tables, topk, "w13", gate_up, route_tile=route_tile)
    activation = torch.empty((ids.numel(), layer.intermediate_size_per_partition),
                             device=hidden_states.device, dtype=hidden_states.dtype)
    scaled_silu_and_mul(gate_up, activation, ids.flatten(), layer._humming_w13_output_scale)
    expert_out = shared[:routes * layer.hidden_size].view(routes, layer.hidden_size)
    _project(layer, activation, ids, tables, 1, "w2", expert_out, route_tile=route_tile)
    if layer._post_expert_norm is not post_expert_norm:
        layer.set_post_expert_norm(post_expert_norm)
    return fused_post_expert_norm_weighted_sum(
        expert_out.view(hidden_states.shape[0], topk, layer.hidden_size), topk_scores,
        norm_weight=layer._post_expert_norm_weight, eps=layer._post_expert_norm_eps,
        weight_first=layer._post_expert_norm_weight_first, slot_expert_ids=ids,
        expert_global_scales=layer._humming_w2_output_scale)
