"""Muse-specific gated alignment for FlashInfer's TRT-LLM FP4 MoE kernel."""

from __future__ import annotations

from typing import cast

import torch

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

    _WGS_NATIVE_PARAMS = (
        "gate_up_proj",
        "down_proj",
        "gate_up_proj_weight_scale",
        "down_proj_weight_scale",
        "gate_up_proj_weight_scale_2",
        "down_proj_weight_scale_2",
    )

    def _process_weights_for_wgs(self, layer) -> bool:
        """Repack the experts into moe_nvfp4_wgs's layout in place of Marlin's.

        Negative, zero and subnormal E4M3 block scales are first rewritten to
        what Marlin computes with them; False (the layer stays on Marlin) on NaN.
        """
        from sglang.kernels.ops.moe.moe_nvfp4_wgs import (
            WGS_LAYER_STATS,
            build_nvfp4_wgs_modules,
            normalize_nvfp4_block_scales,
            prepare_nvfp4_wgs_weights,
            scales_support_nvfp4_wgs,
        )

        try:
            fixed = normalize_nvfp4_block_scales(
                (layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data),
                (layer.down_proj.data, layer.down_proj_weight_scale.data),
            )
        except Exception:  # noqa: BLE001 (the layer stays on Marlin; the rewrites are exact for it too)
            fixed = None
        for i, n in enumerate(fixed or ()):
            WGS_LAYER_STATS["blocks"][i] += n
        if fixed is None or not scales_support_nvfp4_wgs(
            layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
        ):
            WGS_LAYER_STATS["stock"] += 1
            return False
        if any(fixed):
            WGS_LAYER_STATS["rewritten"] += 1
        # One global scale per expert for gate and up, collapsed to the gate
        # column as on the Marlin path; the post-expert RMSNorm cancels the gain.
        w13_global_scale = layer.gate_up_proj_weight_scale_2.data
        if w13_global_scale.dim() == 2:
            w13_global_scale = w13_global_scale[:, 0]
        w13_global_scale = w13_global_scale.float().contiguous()
        w2_global_scale = layer.down_proj_weight_scale_2.data.float().contiguous()
        # The repacked experts are larger than the checkpoint tensors they
        # replace (scales interleaved), so a freed block of the previous layer
        # would be split to hold them and its tail stranded (~13 GB over the
        # model). Release the free blocks first: the repack gets fresh segments.
        torch.cuda.empty_cache()
        w13, w2 = prepare_nvfp4_wgs_weights(
            layer.gate_up_proj.data,
            layer.gate_up_proj_weight_scale.data,
            layer.down_proj.data,
            layer.down_proj_weight_scale.data,
        )
        for name in self._WGS_NATIVE_PARAMS:
            if name in layer._parameters:
                del layer._parameters[name]
            elif hasattr(layer, name):
                delattr(layer, name)
        torch.cuda.empty_cache()  # the checkpoint tensors' segments, before anything else allocates
        layer.register_buffer("wgs_w13", w13, persistent=False)
        layer.register_buffer("wgs_w2", w2, persistent=False)
        layer.register_buffer("wgs_w13_global_scale", w13_global_scale, persistent=False)
        layer.register_buffer("wgs_w2_global_scale", w2_global_scale, persistent=False)
        build_nvfp4_wgs_modules()
        self._prepare_prefill_moe(layer)
        WGS_LAYER_STATS["wgs"] += 1
        return True

    @staticmethod
    def _prepare_prefill_moe(layer) -> None:
        """Turn on moe_nvfp4_prefill for long prefill batches: once per device, checked on this layer's experts."""
        from sglang.kernels.ops.moe import moe_nvfp4_prefill as prefill
        from sglang.kernels.ops.moe.moe_nvfp4_wgs import moe_nvfp4_wgs
        from sglang.srt.environ import envs

        w13, w2 = layer.wgs_w13, layer.wgs_w2
        if (
            not envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_MOE.get()
            or w13.shape[0] != prefill.LOCAL_EXPERTS
        ):
            return
        gs13, gs2 = layer.wgs_w13_global_scale, layer.wgs_w2_global_scale
        start = layer.local_expert_offset
        if prefill.prepare_nvfp4_prefill(
            w13,
            w2,
            gs13,
            gs2,
            start,
            lambda x, ids, tw, norm_w: moe_nvfp4_wgs(
                x, ids, tw, w13, w2, gs13, gs2, norm_w, start, prefill.LOCAL_EXPERTS
            ),
        ):
            prefill.register_nvfp4_prefill_layer(w13, w2)

    def process_weights_after_loading(self, layer):
        """Prepare the TRT-LLM layout from native HF parameters in place."""
        backend = getattr(self, "_moe_runner_backend", None)
        if backend is not None and backend.is_marlin():
            if getattr(layer, "use_wgs_moe", False):
                if self._process_weights_for_wgs(layer):
                    return None
                layer.use_wgs_moe = False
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
