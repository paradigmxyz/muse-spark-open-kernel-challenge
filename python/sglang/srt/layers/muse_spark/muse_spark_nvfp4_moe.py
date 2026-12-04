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


class _Nvfp4Sm90LoadReport:
    """One warning per process for the layers that were given the Hopper NVFP4
    W4A16 MoE op's layout but had to go back to Marlin, instead of one per
    layer."""

    def __init__(self) -> None:
        self.pending = 0
        self.failed = 0
        self.first_reason = ""

    def allocated(self) -> None:
        self.pending += 1

    def processed(self, failure: str = "") -> None:
        self.pending -= 1
        if failure:
            self.failed += 1
            self.first_reason = self.first_reason or failure
        if self.pending == 0 and self.failed:
            logger.warning(
                "%d NVFP4 MoE layer(s) run on Marlin instead of the Hopper NVFP4 "
                "W4A16 MoE kernel. First reason: %s",
                self.failed,
                self.first_reason,
            )
            self.failed, self.first_reason = 0, ""


_nvfp4_sm90_load_report = _Nvfp4Sm90LoadReport()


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
        sm90_views = self._create_nvfp4_sm90_experts(layer, n, h, i, params_dtype)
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
            data = sm90_views.get(name)
            if data is None:
                data = torch.empty(shape, dtype=dtype)
            layer.register_parameter(
                name, torch.nn.Parameter(data, requires_grad=False)
            )

    # The checkpoint tensors whose bytes the Hopper NVFP4 W4A16 MoE op's layout
    # holds (permuted): each projection's codes, then its block scales.
    _NVFP4_SM90_CHECKPOINT_PARAMS = (
        "gate_up_proj",
        "gate_up_proj_weight_scale",
        "down_proj",
        "down_proj_weight_scale",
    )

    def _create_nvfp4_sm90_experts(self, layer, n, h, i, params_dtype) -> dict:
        """Allocate the layout of the Hopper NVFP4 W4A16 MoE op when it will
        run this layer, and return the checkpoint weights and block scales as
        views of it.

        The op's layout has exactly the checkpoint's bytes, so the loader
        writes into the buffers the kernel later reads and the layer never
        holds a second copy. The choice is made here, once, because Marlin
        cannot read this layout: every call of the layer then goes to the op.
        """
        layer.nvfp4_sm90_experts = None
        layer.nvfp4_sm90_layout = None
        backend = getattr(self, "_moe_runner_backend", None)
        if backend is None or not backend.is_marlin():
            return {}
        from sglang.kernels.ops.moe.nvfp4_w4a16_sm90_check import (
            nvfp4_w4a16_sm90_usable,
        )

        # The op takes BF16 activations, one block scale per 16 weights and up
        # to 1024 local experts.
        if (
            self.quant_config.group_size != 16
            or params_dtype != torch.bfloat16
            or n > 1024
            or not nvfp4_w4a16_sm90_usable(h, i)
        ):
            return {}
        from sglang.kernels.ops.quantization.nvfp4_sm90_repack import (
            Nvfp4Sm90Experts,
        )

        experts = Nvfp4Sm90Experts(
            w13=torch.empty((n, 2 * i // 256, h // 64, 16, 576), dtype=torch.uint8),
            w2=torch.empty((n, h // 256, i // 64, 16, 576), dtype=torch.uint8),
            gs13=torch.empty(n, dtype=torch.float32),
            gs2=torch.empty(n, dtype=torch.float32),
            hidden=h,
            intermediate=i,
        )
        layer.nvfp4_sm90_layout = experts
        _nvfp4_sm90_load_report.allocated()
        views = []
        for packed, rows, cols in ((experts.w13, 2 * i, h), (experts.w2, h, i)):
            flat = packed.view(-1)
            codes = n * rows * cols // 2
            views.append(flat[:codes].view(n, rows, cols // 2))
            views.append(
                flat[codes:].view(torch.float8_e4m3fn).view(n, rows, cols // 16)
            )
        return dict(zip(self._NVFP4_SM90_CHECKPOINT_PARAMS, views))

    def _process_weights_for_nvfp4_sm90(self, layer) -> bool:
        """Repack the loaded checkpoint tensors into the op's layout in place.

        Returns False, with the checkpoint tensors intact, when the layer
        cannot take the op; the caller then prepares it for Marlin.
        """
        from sglang.kernels.ops.quantization.nvfp4_sm90_repack import (
            repack_modelopt_nvfp4_moe_for_sm90,
        )

        layout = layer.nvfp4_sm90_layout
        layer.nvfp4_sm90_layout = None
        params = [getattr(layer, name) for name in self._NVFP4_SM90_CHECKPOINT_PARAMS]
        # A loader that moved or rebound the parameters (CPU offload, a meta
        # device) left the layout without the checkpoint, and possibly on
        # another device than the one the forward runs on.
        for param, packed in zip(
            params, (layout.w13, layout.w13, layout.w2, layout.w2)
        ):
            if not (
                packed.is_cuda
                and param.device == packed.device
                and param.untyped_storage().data_ptr()
                == packed.untyped_storage().data_ptr()
            ):
                _nvfp4_sm90_load_report.processed(
                    "the expert weights were moved after allocation"
                )
                return False
        # The same global scales as on Marlin: each one rounded to BF16
        # (nvfp4_marlin_process_global_scale takes them in the activation
        # dtype), and the gate's for both halves of gate_up_proj. The gain that
        # leaves on an expert's output is removed by the post-expert norm, see
        # _forward_marlin.
        gate_scale = layer.gate_up_proj_weight_scale_2.data[:, 0]
        down_scale = layer.down_proj_weight_scale_2.data
        sources = []
        try:
            # The loader wrote into views of the repacked buffers, so repack
            # from a copy of this one layer.
            sources = [param.data.clone() for param in params]
            repack_modelopt_nvfp4_moe_for_sm90(
                sources[0],
                sources[1],
                gate_scale.to(torch.bfloat16).float().contiguous(),
                sources[2],
                sources[3],
                down_scale.to(torch.bfloat16).float(),
                out=layout,
            )
        except Exception as e:
            _nvfp4_sm90_load_report.processed(f"the repack failed: {e}")
            # Without all four copies the repack never started.
            if len(sources) == len(params):
                for param, source in zip(params, sources):
                    param.data.copy_(source)
            return False
        # Only now may the forward read the layout: before the repack it holds
        # the checkpoint's own byte order.
        layer.nvfp4_sm90_experts = layout
        _nvfp4_sm90_load_report.processed()
        for _, native in self._MARLIN_PARAM_ALIASES:
            del layer._parameters[native]
        return True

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
        if layer.nvfp4_sm90_layout is not None:
            if self._process_weights_for_nvfp4_sm90(layer):
                return None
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
