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
        group_size = self.quant_config.group_size
        # The online-update policy: the switch and the model configuration only, the same on every rank
        # (no device, build or admission fact); decided before any optional preparation, never changed.
        eligible = _fast_moe_eligible(layer, group_size=group_size)
        # Large calls of an eligible layer run as one graph node on every rank, fast or not.
        layer._fast_moe_eligible = eligible
        if eligible:
            layer._derived_weight_cache_error = _FAST_MOE_UPDATE_ERROR
        if _fast_moe_may_run():
            # Must run before the Marlin repack: it reads the checkpoint layout.
            fast_moe = _prepare_fast_moe(layer, group_size=group_size)
            if fast_moe is not None:
                if not eligible:  # admission's preconditions imply eligibility; never serve it unmarked
                    raise RuntimeError(
                        "[fast-moe] admission took a layer the update policy calls ineligible"
                    )
                layer.fast_moe = fast_moe
                # The layer owns the packed banks now; free the checkpoint layout.
                for _, native in self._MARLIN_PARAM_ALIASES:
                    del layer._parameters[native]
                # Return the freed checkpoint blocks and this layer's temporaries to the device, so that no
                # later allocation is carved out of them (SGLang counts cached memory as weight memory).
                torch.cuda.empty_cache()
                return None
            # The same for a layer that keeps stock Marlin: its banks and temporaries are cached now, and
            # the stock repack below would otherwise take part of a larger block.
            torch.cuda.empty_cache()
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

    def restore_weights_before_loading(self, layer):
        # Also guards update sessions: begin_weight_update restores without asking the update guard.
        reason = getattr(layer, "_derived_weight_cache_error", None)
        if reason is not None:
            raise RuntimeError(reason)
        super().restore_weights_before_loading(layer)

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


_FAST_MOE_UPDATE_ERROR = (
    "Online weight updates are not supported while SGLANG_ENABLE_MUSE_SPARK_FAST_MOE is on for these "
    "Muse Spark NVFP4 Marlin experts (the fast MoE may take them on SM90): fast-MoE banks are derived "
    "at load and not refreshed, and every rank refuses alike, on any GPU and also where a layer runs "
    "Marlin. Restart with SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0 to allow online updates."
)
# The kernel's build contract (runner.LOCAL_EXPERTS, HIDDEN, packing._INTER, runner.TOP_K; NVFP4 group 16).
_FAST_MOE_GEOMETRY = {
    "num_local_experts": 32,
    "hidden_size": 4096,
    "intermediate_size_per_partition": 4096,
    "top_k": 8,
}
_FAST_MOE_GROUP_SIZE = 16


def _fast_moe_may_run() -> bool:
    """Whether this process may try the fast MoE: the switch, a CUDA build (ROCm reports gfx90a as
    compute capability 9.0 too) and an SM90 device. It gates admission only; the update policy
    (_fast_moe_eligible) reads none of these device facts."""
    return (
        envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get()
        and torch.version.hip is None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
    )


def _fast_moe_eligible(layer, *, group_size: int) -> bool:
    """The online-update policy: whether the fast MoE could take this layer. Only what every rank shares by
    construction: the switch and the layer's model configuration (quantization group, gating, dtype, geometry,
    EP size). No device, build, tensor, runtime-context or admission fact, so it is the same on every rank of
    one server; admission checks the device and more, and its local result never changes the policy."""
    config = getattr(layer, "moe_runner_config", None)
    n_global = getattr(layer, "global_num_experts", None)
    n_local = _FAST_MOE_GEOMETRY["num_local_experts"]
    return (
        envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get()
        and group_size == _FAST_MOE_GROUP_SIZE
        and bool(getattr(config, "is_gated", False))
        and getattr(layer, "params_dtype", None) == torch.bfloat16
        and all(getattr(layer, k, None) == v for k, v in _FAST_MOE_GEOMETRY.items())
        # EP over two or more ranks: the self-test needs experts outside the rank
        and isinstance(n_global, int)
        and n_global >= 2 * n_local
        and n_global % n_local == 0
    )


def _prepare_fast_moe(layer, *, group_size: int):
    """The fast MoE state for this layer, or None to keep stock Marlin; only detected damage is raised."""
    try:
        from sglang.srt.layers.moe.muse_spark_wgs import admission
    except Exception:  # noqa: BLE001 - a broken optional backend must not stop stock serving
        logger.warning("[fast-moe] import failed; stock Marlin", exc_info=True)
        return None
    try:
        return admission.prepare_layer(layer, group_size=group_size)
    except admission.FastMoeIntegrityError:
        raise
    except Exception:  # noqa: BLE001 - same: any other preparation failure keeps stock
        logger.warning("[fast-moe] preparation failed; stock Marlin", exc_info=True)
        return None
