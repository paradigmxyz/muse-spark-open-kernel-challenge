"""Muse-specific gated alignment for FlashInfer's TRT-LLM FP4 MoE kernel."""

from __future__ import annotations

import logging
from typing import cast

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptNvFp4FusedMoEMethod,
    _compute_gemm1_alphas,
)
from sglang.srt.layers.utils import copy_or_rebind_param

logger = logging.getLogger(__name__)

# Grouped vs Marlin expert outputs, relative L2. Each path is within 1.5% of an
# FP32 reference (they round and reduce in different orders), so twice that.
_GROUPED_VS_MARLIN_REL_TOL = 3e-2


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

    # Set by the first layer's self-check; every rank decides for its own experts.
    _grouped_experts_verified = None
    _grouped_large_batch_dense = None  # dense tiling for prefill chunks, if one won

    def _prepare_nvfp4_marlin_layer(self, layer):
        """On SM90, serve the experts from the grouped NVFP4 layout instead of Marlin's.

        The grouped layout is the size of the experts, so it replaces the Marlin
        copy rather than joining it. The first layer builds both once and keeps
        the grouped kernels only if they compile, run and agree with Marlin.
        """
        cls = type(self)
        state = None
        if cls._grouped_experts_verified is not False:
            state = self._build_grouped_expert_state(layer)
        if state is None:
            return super()._prepare_nvfp4_marlin_layer(layer)
        if cls._grouped_experts_verified is None:
            super()._prepare_nvfp4_marlin_layer(layer)
            cls._grouped_experts_verified = self._grouped_experts_match_marlin(
                layer, state
            )
            if not cls._grouped_experts_verified:
                return
            cls._grouped_large_batch_dense = self._pick_grouped_prefill_path(
                layer, state
            )
        from sglang.kernels.ops.moe.muse_spark_nvfp4_grouped import (
            set_large_batch_dense,
        )

        set_large_batch_dense(state, cls._grouped_large_batch_dense)
        layer.grouped_expert_state = state
        for alias, _ in self._MARLIN_PARAM_ALIASES:
            if alias in layer._parameters:
                del layer._parameters[alias]
            elif hasattr(layer, alias):
                delattr(layer, alias)

    def _build_grouped_expert_state(self, layer):
        """The grouped kernels' NVFP4 layout for this layer, or None to use Marlin."""
        if not envs.SGLANG_MUSE_SPARK_GROUPED_NVFP4_MOE.get():
            return None
        device = layer.w13_weight.device
        if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 9:
            return None
        try:
            from sglang.kernels.ops.moe.muse_spark_nvfp4_grouped import (
                build_grouped_state,
                grouped_shapes_supported,
            )

            if not grouped_shapes_supported(
                layer.top_k, layer.hidden_size, layer.intermediate_size_per_partition
            ):
                return None
            # Marlin applies each expert's global scale at the activation dtype
            # (prepare_moe_nvfp4_layer_for_marlin); use the same rounded value so
            # both expert paths scale by the same number.
            scale_dtype = layer.params_dtype
            return build_grouped_state(
                layer.w13_weight.data,
                layer.w13_weight_scale.data,
                layer.w13_weight_scale_2.data.to(scale_dtype),
                layer.w2_weight.data,
                layer.w2_weight_scale.data,
                layer.w2_weight_scale_2.data.to(scale_dtype),
            )
        except Exception:
            logger.exception("Grouped NVFP4 expert layout unavailable; using Marlin.")
            return None

    @torch.no_grad()
    def _grouped_experts_match_marlin(self, layer, state) -> bool:
        """Run both expert paths on the same inputs at every dispatch branch's row count."""
        try:
            worst = layer.grouped_marlin_max_rel_error(state)
        except Exception:
            logger.exception("Grouped NVFP4 expert self-check failed; using Marlin.")
            return False
        ok = worst <= _GROUPED_VS_MARLIN_REL_TOL
        logger.info(
            "Grouped NVFP4 experts vs Marlin: max relative L2 error %.3e (%s)",
            worst,
            "using the grouped kernels" if ok else "over tolerance, using Marlin",
        )
        return ok

    @torch.no_grad()
    def _pick_grouped_prefill_path(self, layer, state):
        """The dense tiling prefill chunks take, or None for the verify-path kernels:
        every candidate is timed on one chunk and the fastest is kept."""
        from sglang.kernels.ops.moe.muse_spark_nvfp4_grouped import dense_tiling_name

        try:
            seconds = layer.time_grouped_prefill_paths(state, _GROUPED_VS_MARLIN_REL_TOL)
        except Exception:
            logger.exception(
                "Grouped NVFP4 prefill timing failed; keeping the verify path for prefill."
            )
            return None
        dense = {path: s for path, s in seconds.items() if isinstance(path, tuple)}
        best = min(dense, key=dense.get, default=None)
        stages = ""
        if best is not None:
            route, gemms = seconds["dense_route"], seconds["dense_gemms"]
            stages = " (routing %.3f, GEMMs %.3f, norm and sum %.3f)" % (
                1e3 * route,
                1e3 * (gemms - route),
                1e3 * (dense[best] - gemms),
            )
            if dense[best] >= seconds["verify"]:
                best = None
        note = (
            "Grouped NVFP4 prefill chunk, ms per path: Marlin %.3f, verify path %.3f, "
            "dense tiles (weight rows x item rows / warps) %s; using %s"
            % (
                1e3 * seconds["marlin"],
                1e3 * seconds["verify"],
                ", ".join(
                    "%s %.3f" % (dense_tiling_name(path), 1e3 * s)
                    for path, s in dense.items()
                )
                or "none",
                "the verify path"
                if best is None
                else dense_tiling_name(best) + stages,
            )
        )
        logger.info(note)
        type(layer).grouped_prefill_note = note
        return best

    def process_weights_after_loading(self, layer):
        """Prepare the TRT-LLM layout from native HF parameters in place."""
        backend = getattr(self, "_moe_runner_backend", None)
        if backend is not None and backend.is_marlin():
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
