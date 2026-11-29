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


def _all_tp_ranks_ok(ok: bool) -> bool:
    """True only if ``ok`` holds on every TP rank (MIN over the CPU group)."""
    from sglang.srt.distributed.parallel_state import get_tp_group

    tp_group = get_tp_group()
    if tp_group.world_size == 1:
        return ok
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
    )
    return bool(flag.item())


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

    # Whether this process's W4A16 kernels passed their self-test (None: not run yet).
    _w4a16_ok = None
    # MoE layers this process prepared for W4A16 and for Marlin.
    w4a16_layers = 0
    marlin_layers = 0

    def _prepare_w4a16(self, layer) -> bool:
        """On SM90, repack the experts for the weight-streaming W4A16 kernels.

        Returns False (and leaves the layer for Marlin) when the kernels do not
        cover this layer or fail their one-time self-test on this GPU.
        """
        if (
            not envs.SGLANG_ENABLE_MUSE_SPARK_W4A16_MOE.get()
            or MuseSparkNvFp4FusedMoEMethod._w4a16_ok is False
            or not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (9, 0)
        ):
            return False
        from sglang.kernels.ops.moe import muse_spark_w4a16 as w4a16

        if not w4a16.shapes_supported(
            layer.hidden_size,
            layer.intermediate_size_per_partition,
            layer.num_local_experts,
            layer.top_k,
        ):
            return False
        tensors = (
            layer.gate_up_proj.data,
            layer.gate_up_proj_weight_scale.data,
            layer.gate_up_proj_weight_scale_2.data,
            layer.down_proj.data,
            layer.down_proj_weight_scale.data,
            layer.down_proj_weight_scale_2.data,
        )
        # Every check below can differ between ranks (the scales and the
        # repack depend on this rank's own experts; the self-test and compile
        # run per GPU). A layer on W4A16 on some ranks and Marlin on others
        # would mismatch the per-break TP barriers during prefill graph
        # capture and hang, so each layer's verdict is agreed across the TP
        # group (MIN) before it is used.
        ok = True
        reason = None
        experts = None
        if not (
            w4a16.scales_supported(tensors[1]) and w4a16.scales_supported(tensors[4])
        ):
            reason = (
                "FP8 block scales the W4A16 kernels cannot use: gate_up "
                f"{w4a16.bad_scale_counts(tensors[1])}, down "
                f"{w4a16.bad_scale_counts(tensors[4])}"
            )
            ok = False
        if ok:
            try:
                experts = w4a16.W4A16Experts(*tensors)
            except Exception:
                logger.exception("W4A16 MoE: repacking failed on this rank.")
                reason = "repacking raised"
                ok = False
        first = MuseSparkNvFp4FusedMoEMethod._w4a16_ok is None
        if ok and first:
            # Compile and test once, before CUDA graph capture, for both norm
            # forms (MuseSpark1xFp4Experts picks one when the norm is attached).
            eps = float(getattr(getattr(layer, "post_expert_norm", None), "eps", 1e-8))
            try:
                for weight_first in (True, False):
                    w4a16.W4A16Experts.precompile(eps, weight_first)
            except Exception:
                logger.exception("W4A16 MoE: kernel compile failed on this rank.")
                reason = "kernel compile raised"
                ok = False
            for weight_first in (True, False):
                ok = ok and w4a16.self_test(
                    experts,
                    *tensors,
                    local_start=layer.local_expert_offset,
                    eps=eps,
                    weight_first=weight_first,
                )
            if not ok and reason is None:
                reason = "self-test failed"
        if first:
            # The prefill path's compile and self-test ran per rank above; a rank
            # without it would run large batches on the decode kernel while the
            # others wait, so every rank keeps it only if all of them do.
            from sglang.kernels.ops.moe import muse_spark_w4a16_prefill as prefill

            if not _all_tp_ranks_ok(prefill.enabled()) and prefill.enabled():
                prefill.disable("another TP rank disabled it")
        local_ok = ok
        ok = _all_tp_ranks_ok(ok)
        if not ok:
            # Marlin for this layer and every later one, on every rank.
            MuseSparkNvFp4FusedMoEMethod._w4a16_ok = False
            del experts
            logger.error(
                "W4A16 MoE disabled at MoE layer %s: Marlin for it and every later "
                "MoE layer on all ranks. Reason on this rank: %s",
                getattr(layer, "layer_idx", "?"),
                reason if not local_ok else "another TP rank failed its checks",
            )
            return False
        if first:
            MuseSparkNvFp4FusedMoEMethod._w4a16_ok = True
            logger.info("W4A16 MoE: using the weight-streaming kernels on SM90.")
        layer.w4a16_experts = experts
        for name in (
            "gate_up_proj",
            "gate_up_proj_weight_scale",
            "down_proj",
            "down_proj_weight_scale",
        ):
            del layer._parameters[name]
        return True

    def _process_weights_for_marlin(self, layer):
        if self._prepare_w4a16(layer):
            MuseSparkNvFp4FusedMoEMethod.w4a16_layers += 1
            return
        MuseSparkNvFp4FusedMoEMethod.marlin_layers += 1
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
