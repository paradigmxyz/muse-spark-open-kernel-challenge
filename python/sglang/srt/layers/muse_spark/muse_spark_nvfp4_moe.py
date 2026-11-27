"""Muse-specific gated alignment for FlashInfer's TRT-LLM FP4 MoE kernel."""

from __future__ import annotations

import json
from typing import cast

import torch
from torch import nn

from sglang.srt.layers.muse_spark import humming_fp4_decode
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptNvFp4FusedMoEMethod,
    _compute_gemm1_alphas,
)
from sglang.srt.layers.utils import copy_or_rebind_param


def _align_fp4_moe_weights_for_flashinfer_trtllm(layer) -> None:
    """Align Muse's ``[w1, w3]`` checkpoint layout in-place.

    The kernel permutation interleaves gated rows but does not exchange the
    checkpoint's logical gate/up halves. Muse therefore performs the explicit
    ``[w1, w3] -> [w3, w1]`` reorder before the standard shuffle. The aligned
    tensors replace the canonical parameters so the model keeps only one copy.
    """
    from sglang.srt.layers.quantization.utils import (
        prepare_static_weights_for_trtllm_fp4_moe,
        reorder_w1w3_to_w3w1,
    )
    from sglang.srt.layers.utils import copy_or_rebind_param

    w13_weight = cast(torch.Tensor, layer.gate_up_proj)
    w2_weight = cast(torch.Tensor, layer.down_proj)
    w13_weight_scale = cast(torch.Tensor, layer.gate_up_proj_weight_scale)
    w2_weight_scale = cast(torch.Tensor, layer.down_proj_weight_scale)

    if layer.moe_runner_config.is_gated:
        w13_weight, w13_weight_scale = reorder_w1w3_to_w3w1(
            w13_weight, w13_weight_scale
        )

    (
        gemm1_weights_fp4_shuffled,
        gemm1_scales_fp4_shuffled,
        gemm2_weights_fp4_shuffled,
        gemm2_scales_fp4_shuffled,
    ) = prepare_static_weights_for_trtllm_fp4_moe(
        w13_weight,
        w2_weight,
        w13_weight_scale,
        w2_weight_scale,
        w2_weight.size(-2),
        w13_weight.size(-2) // 2,
        w13_weight.size(0),
        is_gated=layer.moe_runner_config.is_gated,
    )

    copy_or_rebind_param(layer, "gate_up_proj", gemm1_weights_fp4_shuffled.contiguous())
    copy_or_rebind_param(layer, "down_proj", gemm2_weights_fp4_shuffled.contiguous())
    copy_or_rebind_param(
        layer, "gate_up_proj_weight_scale", gemm1_scales_fp4_shuffled.contiguous()
    )
    copy_or_rebind_param(
        layer, "down_proj_weight_scale", gemm2_scales_fp4_shuffled.contiguous()
    )

    # The up-projection (w3), not the gate (w1), supplies TRT-LLM's extra
    # GEMM1-output dequantization factor before GEMM2 requantization.
    w2_input_scale_quant = cast(torch.Tensor, layer.w2_input_scale_quant)
    w13_weight_scale_2 = cast(torch.Tensor, layer.gate_up_proj_weight_scale_2)
    if (
        layer.moe_runner_config.is_gated
        and w13_weight_scale_2.dim() == 2
        and w13_weight_scale_2.shape[1] >= 2
    ):
        w13_input_scale = (1.0 / layer.w13_input_scale_quant).to(torch.float32)
        g1_scale_c = (
            w13_input_scale * w13_weight_scale_2[:, 1] * w2_input_scale_quant
        ).to(torch.float32)
    else:
        g1_alphas = cast(torch.Tensor, layer.g1_alphas)
        g1_scale_c = (w2_input_scale_quant * g1_alphas).to(torch.float32)
    copy_or_rebind_param(layer, "g1_scale_c", g1_scale_c.contiguous())


def _repack_fp4_moe_weights_for_humming(layer) -> None:
    """Repack the NVFP4 experts for humming's NVFP4 x BF16 MoE GEMMs.

    The repack is lossless: E2M1 codes and FP8 block scales keep their values,
    and each expert keeps one FP32 global scale per projection.
    """
    from humming.config import GemmType
    from humming.kernel.humming import HummingKernel
    from humming.layer import HummingMethod
    from humming.schema import HummingInputSchema
    from humming.schema.modelopt import ModeloptNvfp4WeightSchema

    num_experts = layer.num_local_experts
    hidden_size = layer.hidden_size
    intermediate_size = layer.intermediate_size_per_partition
    # Like Marlin, collapse w1/w3 to the gate's global scale: the post-expert
    # RMSNorm cancels the resulting per-expert gain. Two scales per expert would
    # make humming fold them into the block scales at BF16, which is lossy.
    gate_up_scale_2 = layer.gate_up_proj_weight_scale_2
    if gate_up_scale_2.dim() == 2:
        gate_up_scale_2 = gate_up_scale_2[:, 0]
    sublayers = {
        "w13": (
            layer.gate_up_proj,
            layer.gate_up_proj_weight_scale,
            gate_up_scale_2,
            [intermediate_size, intermediate_size],
            hidden_size,
        ),
        "w2": (
            layer.down_proj,
            layer.down_proj_weight_scale,
            layer.down_proj_weight_scale_2,
            [hidden_size],
            intermediate_size,
        ),
    }
    # The checkpoint layout is freed once the repack below returns.
    for native in (
        "gate_up_proj",
        "gate_up_proj_weight_scale",
        "gate_up_proj_weight_scale_2",
        "down_proj",
        "down_proj_weight_scale",
        "down_proj_weight_scale_2",
    ):
        delattr(layer, native)

    # Activations stay BF16; F16 accumulation would lower precision.
    layer.humming_compute_configs = {
        gemm_type: json.dumps({"use_f16_accum": False, "gemm_type": gemm_type.value})
        for gemm_type in (GemmType.INDEXED, GemmType.GROUPED_CONTIGUOUS)
    }
    layer.humming_tuning_configs = {}
    layer.humming_grouped_tuning_configs = {}
    reencode_weights = humming_fp4_decode.is_supported()
    if reencode_weights:
        humming_fp4_decode.install_shadow_decode()
    for name, (weight, scale, scale_2, shape_n_stacks, shape_k) in sublayers.items():
        # Marlin applies the global scale in the activation dtype; round it the
        # same way so both W4A16 backends dequantize to the same weights.
        scale_2 = scale_2.to(layer.params_dtype).float()
        weight_schema, tensors = ModeloptNvfp4WeightSchema().convert_humming(
            tensors={"weight": weight, "weight_scale": scale, "weight_scale_2": scale_2},
            shape_n_stacks=shape_n_stacks,
            shape_k_stacks=[shape_k],
            param_dtype=layer.params_dtype,
            num_experts=num_experts,
        )
        for key, tensor in tensors.items():
            layer.register_parameter(
                f"{name}_{key}", nn.Parameter(tensor, requires_grad=False)
            )
        meta = HummingMethod.prepare_layer_meta(
            layer=layer,
            shape_n=sum(shape_n_stacks),
            shape_k=shape_k,
            weight_schema=weight_schema,
            input_schema=HummingInputSchema(),
            num_experts=num_experts,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            torch_dtype=layer.params_dtype,
            sublayer_name=name,
        )
        HummingMethod.transform_humming_layer(layer, sublayer_name=name)
        if reencode_weights:
            humming_fp4_decode.reencode_weight_(getattr(layer, f"{name}_weight"))
        tuning_configs = _without_stream_k(
            _tune_humming_indexed_configs(
                HummingMethod.get_default_tuning_configs(
                    layer=layer, gemm_type=GemmType.INDEXED, sublayer_name=name
                )
            )
        )
        layer.humming_tuning_configs[name] = json.dumps(tuning_configs)
        grouped_tuning_configs = _without_stream_k(
            _keep_routes_from(
                HummingMethod.get_default_tuning_configs(
                    layer=layer,
                    gemm_type=GemmType.GROUPED_CONTIGUOUS,
                    sublayer_name=name,
                ),
                HUMMING_GROUPED_MIN_ROUTES,
            )
        )
        layer.humming_grouped_tuning_configs[name] = json.dumps(grouped_tuning_configs)
        # Compile every kernel of the M-bucketed lists now, not during graph capture.
        for gemm_type, tuning in (
            (GemmType.INDEXED, layer.humming_tuning_configs[name]),
            (GemmType.GROUPED_CONTIGUOUS, layer.humming_grouped_tuning_configs[name]),
        ):
            HummingKernel.prepare_kernels(
                meta.to_str(), layer.humming_compute_configs[gemm_type], tuning
            )
        if name == "w13":
            layer.humming_block_sizes_m = tuple(
                (min_m, max_m, config["block_shape"][0])
                for min_m, max_m, config in tuning_configs
            )
        else:
            _check_humming_block_sizes_match(
                layer.humming_block_sizes_m, tuning_configs
            )
    layer.register_buffer(
        "locks",
        torch.zeros(1024, dtype=torch.int32, device=layer.w13_weight.device),
        persistent=False,
    )
    layer.warm_up_humming_grouped_path()


# Measured on H200 with Muse's experts (32 local of 256, width 4096): streaming
# the weights with TMA and warp specialization cut the indexed GEMMs by 7-11%
# up to M tiles of 96 rows; above that, six pipeline stages beat four by ~5%.
_SM90_INDEXED_TMA_WEIGHTS = {
    "use_warp_spec": True,
    "use_mbarrier": True,
    "use_tma": True,
    "use_tma_a": False,
    "use_tma_c": False,
}
_SM90_INDEXED_TMA_MAX_BLOCK_M = 96


def _tune_humming_indexed_configs(tuning_configs: list) -> list:
    if torch.cuda.get_device_capability()[0] != 9:
        return tuning_configs
    tuned = []
    for min_m, max_m, config in tuning_configs:
        if config["block_shape"][0] <= _SM90_INDEXED_TMA_MAX_BLOCK_M:
            config = {**config, **_SM90_INDEXED_TMA_WEIGHTS}
        else:
            config = {**config, "num_stages": 6}
        tuned.append([min_m, max_m, config])
    return tuned


def _without_stream_k(tuning_configs: list) -> list:
    # humming's stream-K adds the K-slice partials of a shared output tile in bf16
    # (humming/epilogue/gmem_writer.cuh), coarser than Marlin's fp32 reduce; without
    # it each output tile is reduced over all of K in one CTA's fp32 accumulators.
    return [
        [min_m, max_m, {**config, "use_stream_k": False}]
        for min_m, max_m, config in tuning_configs
    ]


# From this many routes per rank, grouping rows by expert lets humming load the
# activations with TMA too. Measured on H200 without stream-K (Muse, 32 local
# experts): 1.55 vs 1.83 ms per layer at 4k routes, 1.09 vs 1.00 ms at 2k.
HUMMING_GROUPED_MIN_ROUTES = 4096


def _keep_routes_from(tuning_configs: list, min_routes: int) -> list:
    # Only M buckets that can reach min_routes are ever launched; skip compiling the rest.
    kept = [entry for entry in tuning_configs if entry[1] >= min_routes]
    kept[0] = [0, kept[0][1], kept[0][2]]
    return kept


def _check_humming_block_sizes_match(w13_block_sizes_m, w2_tuning_configs) -> None:
    # One alignment of the routes feeds both GEMMs, so their M tiles must agree.
    w2_block_sizes_m = tuple(
        (min_m, max_m, config["block_shape"][0])
        for min_m, max_m, config in w2_tuning_configs
    )
    if w2_block_sizes_m != w13_block_sizes_m:
        raise ValueError(
            "humming picked different M tiles for the Muse expert GEMMs: "
            f"w13 {w13_block_sizes_m}, w2 {w2_block_sizes_m}"
        )


class MuseSparkNvFp4FusedMoEMethod(ModelOptNvFp4FusedMoEMethod):
    """Prepare Muse FP4 experts without process-global mutation or duplication."""

    supports_humming_w4a16 = True

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        """Allocate the serialized HF expert tensors without renaming them."""
        n, h, i = num_experts, hidden_size, intermediate_size_per_partition
        group = self.quant_config.group_size
        for name, shape, dtype in (
            ("gate_up_proj", (n, 2 * i, h // 2), torch.uint8),
            ("down_proj", (n, h, i // 2), torch.uint8),
            ("gate_up_proj_weight_scale", (n, 2 * i, h // group), torch.float8_e4m3fn),
            ("down_proj_weight_scale", (n, h, i // group), torch.float8_e4m3fn),
            ("gate_up_proj_weight_scale_2", (n, 2), torch.float32),
            ("down_proj_weight_scale_2", (n,), torch.float32),
            ("gate_up_proj_input_scale", (n, 2), torch.float32),
            ("down_proj_input_scale", (n,), torch.float32),
        ):
            layer.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.empty(shape, dtype=dtype), requires_grad=False
                ),
            )

    # The base method's Marlin branch, and prepare_moe_nvfp4_layer_for_marlin
    # underneath it, address the experts by their pre-rename names.
    _MARLIN_PARAM_ALIASES = (
        ("w13_weight", "gate_up_proj"),
        ("w2_weight", "down_proj"),
        ("w13_weight_scale", "gate_up_proj_weight_scale"),
        ("w2_weight_scale", "down_proj_weight_scale"),
        ("w13_weight_scale_2", "gate_up_proj_weight_scale_2"),
        ("w2_weight_scale_2", "down_proj_weight_scale_2"),
    )

    def _process_weights_for_marlin(self, layer):
        for alias, native in self._MARLIN_PARAM_ALIASES:
            setattr(layer, alias, getattr(layer, native))
        result = super().process_weights_after_loading(layer)
        # Marlin repacks into freshly allocated parameters. Drop the native
        # names so the unpacked originals are freed instead of being kept
        # alive at full size alongside the repacked copies.
        for _, native in self._MARLIN_PARAM_ALIASES:
            if native in layer._parameters:
                del layer._parameters[native]
            elif hasattr(layer, native):
                delattr(layer, native)
        return result

    def process_weights_after_loading(self, layer):
        """Prepare the TRT-LLM layout from native HF parameters in place."""
        backend = getattr(self, "_moe_runner_backend", None)
        if backend is not None and backend.is_marlin():
            return self._process_weights_for_marlin(layer)
        if backend is not None and backend.is_humming():
            return _repack_fp4_moe_weights_for_humming(layer)
        input_scale = layer.gate_up_proj_input_scale.max().float()
        output_scale = layer.down_proj_input_scale.max().float()
        if self.quant_config.use_per_token_activation:
            input_scale = torch.ones_like(input_scale)
            output_scale = torch.ones_like(output_scale)
        gate_alpha, up_alpha = _compute_gemm1_alphas(
            layer.gate_up_proj_weight_scale_2, input_scale, True
        )
        copy_or_rebind_param(layer, "g1_alphas", gate_alpha)
        copy_or_rebind_param(layer, "g1_alphas_up", up_alpha)
        copy_or_rebind_param(
            layer, "g2_alphas", output_scale * layer.down_proj_weight_scale_2
        )
        copy_or_rebind_param(layer, "w13_input_scale_quant", input_scale.reciprocal())
        copy_or_rebind_param(layer, "w2_input_scale_quant", output_scale.reciprocal())
        for weight, scale in (
            (layer.gate_up_proj, layer.gate_up_proj_weight_scale),
            (layer.down_proj, layer.down_proj_weight_scale),
        ):
            if (
                scale.dtype != torch.float8_e4m3fn
                or scale.shape[-1] != weight.shape[-1] * 2 // 16
            ):
                raise ValueError(
                    "Muse NVFP4 requires one FP8 scale per 16 weight elements"
                )
        self._align_fp4_moe_weights_for_flashinfer_trtllm(layer)

    def _align_fp4_moe_weights_for_flashinfer_trtllm(self, layer) -> None:
        if getattr(layer, "use_megamoe", False):
            from sglang.srt.layers.muse_spark.muse_spark_megamoe import (
                build_nvfp4_megamoe_weights,
            )

            # Capture scale metadata while gate/up order is still canonical.
            build_nvfp4_megamoe_weights(layer)
        _align_fp4_moe_weights_for_flashinfer_trtllm(layer)
        if getattr(layer, "use_megamoe", False):
            from sglang.srt.layers.muse_spark.muse_spark_megamoe import (
                bind_megamoe_shared_weights,
            )

            bind_megamoe_shared_weights(layer, "nvfp4xnvfp4")


__all__ = [
    "MuseSparkNvFp4FusedMoEMethod",
    "_align_fp4_moe_weights_for_flashinfer_trtllm",
]
