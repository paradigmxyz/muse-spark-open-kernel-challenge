"""Muse-specific gated alignment for FlashInfer's TRT-LLM FP4 MoE kernel."""

from __future__ import annotations

import logging
from typing import cast

import torch

from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptNvFp4FusedMoEMethod,
    _compute_gemm1_alphas,
)
from sglang.srt.layers.utils import copy_or_rebind_param

logger = logging.getLogger(__name__)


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


class MuseSparkNvFp4FusedMoEMethod(ModelOptNvFp4FusedMoEMethod):
    """Prepare Muse FP4 experts without process-global mutation or duplication."""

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

    def _process_weights_for_wgs(self, layer):
        """Build the WGS kernel's layout instead of Marlin's; if that fails, say so and
        build the W4A16 kernels' layout (or, failing that too, Marlin's) instead."""
        torch.cuda.empty_cache()  # the previous layer's natives (see _process_weights_for_w4a16)
        try:
            from sglang.kernels.ops.moe import muse_spark_wgs_moe

            layer.bind_w4a16_norm(getattr(layer, "post_expert_norm", None))
            norm = layer.post_expert_norm
            if float(norm.eps) != 1e-8:
                raise ValueError(
                    f"the WGS kernel's post-expert norm eps is 1e-8, got {norm.eps}"
                )
            state = muse_spark_wgs_moe.build_state(
                layer.gate_up_proj,
                layer.gate_up_proj_weight_scale,
                layer.gate_up_proj_weight_scale_2[:, 0],
                layer.down_proj,
                layer.down_proj_weight_scale,
                layer.down_proj_weight_scale_2,
                norm.weight,
                norm.gain_center,
            )
        except Exception as exc:
            logger.error(
                "Muse WGS MoE unavailable for this layer, falling back to the W4A16 "
                "kernels: %s: %s",
                type(exc).__name__,
                exc,
            )
            return self._process_weights_for_w4a16(layer)
        layer.wgs_state = state
        try:
            from sglang.kernels.ops.moe import muse_spark_prenorm

            # the pre-expert norm replica, built at load (before any capture)
            layer._use_prenorm_replica = muse_spark_prenorm._ext() is not None
        except Exception as exc:
            logger.warning(
                "Muse pre-expert norm replica off: %s: %s", type(exc).__name__, exc
            )
        try:
            # Global-id routing when the EP map is one contiguous block (checked
            # here, once); otherwise the forward keeps the map lookup.
            base = muse_spark_wgs_moe.expert_base_of(layer._expert_map)
            if base is not None:
                muse_spark_wgs_moe.bind_expert_base(base)
                layer._wgs_expert_base = base
                layer._wgs_expert_map_ref = layer._expert_map
        except Exception as exc:
            logger.warning(
                "Muse WGS MoE: expert-map lookup kept for this layer: %s: %s",
                type(exc).__name__,
                exc,
            )
        for _, native in self._MARLIN_PARAM_ALIASES:
            if native in layer._parameters:
                del layer._parameters[native]
            elif hasattr(layer, native):
                delattr(layer, native)
        from sglang.srt.environ import envs

        layer._use_prefill_moe = False
        if envs.SGLANG_MUSE_SPARK_PREFILL_MOE.get():
            try:
                from sglang.kernels.ops.moe import muse_spark_prefill_moe

                muse_spark_prefill_moe.ext()  # built here, at load, before any capture
                layer._use_prefill_moe = True
            except Exception as exc:
                logger.error(
                    "Muse prefill MoE unavailable, prefill keeps the WGS kernels: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        muse_spark_wgs_moe.note_layer_built()

    def _process_weights_for_w4a16(self, layer):
        """Build the Hopper W4A16 kernels' one resident layout instead of Marlin's.
        If that fails for any reason, say so and prepare Marlin's layout instead:
        the layer then runs stock's path."""
        # The loader's post-load staging holds the native tensors until each
        # hook returns, so the previous layer's are freed only now: return
        # them to the device before this layer's images are allocated, or the
        # images split the cached native blocks (~13 GiB per rank over 60
        # layers, invisible to the KV pool).
        torch.cuda.empty_cache()
        try:
            from sglang.kernels.ops.moe import muse_spark_w4a16_moe

            # Checks the post-expert norm form before anything is freed.
            layer.bind_w4a16_norm(getattr(layer, "post_expert_norm", None))
            state = muse_spark_w4a16_moe.build_state(
                layer.gate_up_proj,
                layer.gate_up_proj_weight_scale,
                # Gate column only, as Marlin: the post-expert norm cancels the up gain.
                layer.gate_up_proj_weight_scale_2[:, 0],
                layer.down_proj,
                layer.down_proj_weight_scale,
                layer.down_proj_weight_scale_2,
            )
        except Exception as exc:
            logger.error(
                "Muse W4A16 MoE unavailable for this layer, falling back to Marlin: "
                "%s: %s",
                type(exc).__name__,
                exc,
            )
            layer.w4a16_state = None
            torch.cuda.empty_cache()
            return self._process_weights_for_marlin(layer)
        layer.w4a16_state = state
        for _, native in self._MARLIN_PARAM_ALIASES:
            if native in layer._parameters:
                del layer._parameters[native]
            elif hasattr(layer, native):
                delattr(layer, native)
        muse_spark_w4a16_moe.note_layer_built()

    def process_weights_after_loading(self, layer):
        """Prepare the TRT-LLM layout from native HF parameters in place."""
        backend = getattr(self, "_moe_runner_backend", None)
        if backend is not None and backend.is_marlin():
            if getattr(layer, "use_wgs_kernel", False):
                return self._process_weights_for_wgs(layer)
            if getattr(layer, "use_w4a16_kernels", False):
                return self._process_weights_for_w4a16(layer)
            return self._process_weights_for_marlin(layer)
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
