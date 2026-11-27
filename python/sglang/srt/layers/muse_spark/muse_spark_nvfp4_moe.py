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
from sglang.srt.runtime_context import get_buffer, get_parallel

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


# Stored bits each bit of a Marlin FP4 word feeds, see gemm/marlin/fp4_words.h.
_FP4_WORD_COLUMNS = (
    0x00000001, 0x08000002, 0x90000004, 0x00000200,
    0x20000008, 0x00000410, 0x00000100, 0x00008000,
    0x00000121, 0x2800004A, 0x90000494, 0x00004200,
    0x08000000, 0x90000000, 0x20000000, 0x00000400,
    0x00010000, 0x00020800, 0x00049000, 0x02000000,
    0x00082000, 0x04100000, 0x01000000, 0x80000000,
    0x01210000, 0x004A2800, 0x04949000, 0x42000000,
    0x00000800, 0x00009000, 0x00002000, 0x04000000,
)  # fmt: skip


def _encode_fp4_words(words: torch.Tensor) -> torch.Tensor:
    """Re-encode Marlin's int32 FP4 words for the fast decode in ``fp4_words.h``."""
    encoded = torch.zeros_like(words)
    for bit, column in enumerate(_FP4_WORD_COLUMNS):
        signed = column - (1 << 32) if column >= 1 << 31 else column
        encoded ^= ((words >> bit) & 1) * signed
    return encoded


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

    @staticmethod
    def _fused_scale_mismatches(weight: torch.Tensor, scale: torch.Tensor) -> int:
        """Blocks the fused Hopper kernel would not decode as Marlin does.

        Marlin's BF16 decode of an E4M3 block scale is exact from 2**-6 up, and
        the kernel's is exactly 2**57 times it. Below that, 0 included, Marlin's
        products with every code are zero and the kernel's are not, so a block
        there with a nonzero code would differ. ``scale`` holds the raw E4M3
        scales ``[..., K / 16]`` and ``weight`` the packed codes ``[..., K / 2]``.
        """
        small = (scale.view(torch.uint8) & 0x78) == 0  # exponent field zero
        if not small.any():
            return 0
        codes = weight.view(*scale.shape, -1)[small]  # 8 bytes per block
        return int(((codes & 0x77) != 0).any(dim=-1).sum())

    @staticmethod
    def _sum_over_tp_ranks(count: int) -> int:
        """``count`` summed over the TP group, which holds all experts of a layer."""
        if not torch.distributed.is_initialized():
            return count
        group = get_parallel().tp_group
        if group.world_size <= 1:
            return count
        total = torch.tensor([count], dtype=torch.int64)
        torch.distributed.all_reduce(total, group=group.cpu_group)
        return int(total.item())

    @classmethod
    def _interleave_gate_up(cls, layer) -> None:
        """Store each gate next to its up, in place, for the fused Hopper kernel.

        Each 32-bit Marlin word holds rows ``n`` and ``n + 8``, so 8 gate rows, then
        their 8 up rows, put a gate and its up in one lane: SiLU stays in the thread.
        A layer whose weights the kernel would decode differently keeps the stock
        order on every rank, so the update guard of _prepare_fused_moe stays
        rank-uniform.
        """
        from sglang.kernels.ops.moe import muse_spark_fp4_moe as fused

        weight, scale = layer.gate_up_proj, layer.gate_up_proj_weight_scale
        shape = (fused.LOCAL_EXPERTS, 2 * fused.INTERMEDIATE, fused.HIDDEN // 2)
        if (
            weight.shape != shape
            or layer.top_k != fused.TOP_K
            or layer.params_dtype != torch.bfloat16
            or not fused.supports_device(weight.device)
        ):
            return
        mismatches = cls._sum_over_tp_ranks(
            cls._fused_scale_mismatches(weight, scale)
            + cls._fused_scale_mismatches(
                layer.down_proj, layer.down_proj_weight_scale
            )
        )
        if mismatches:
            logger.info(
                "Muse Spark NVFP4 experts stay off the fused Hopper kernel: %d "
                "blocks with E4M3 scales below 2**-6 hold nonzero codes, which "
                "Marlin decodes to zero.",
                mismatches,
            )
            return
        rows = torch.arange(weight.shape[1], device=weight.device)
        rows = rows.view(2, -1, 8).permute(1, 0, 2).reshape(-1)
        weight.data = weight.data.index_select(1, rows)
        scale.data = scale.data.index_select(1, rows)
        layer._w13_gate_up_interleaved = True

    @staticmethod
    def _prepare_fused_moe(layer) -> None:
        """What the fused kernel reads besides the Marlin weights, kept by the layer."""
        from sglang.kernels.ops.moe.muse_spark_fp4_moe import (
            fused_global_scale,
            workspace_bytes,
        )

        device = layer.w13_weight.device
        layer._fused_global_scales = (
            fused_global_scale(layer.w13_weight_scale_2),
            fused_global_scale(layer.w2_weight_scale_2),
        )
        # One per device, zeroed here, before graph capture, which must not
        # record the fill: the kernel keeps its counters there across calls.
        layer._fused_moe_workspace = get_buffer(
            f"muse_spark_fused_moe_workspace:{device}",
            lambda: torch.zeros(workspace_bytes(), dtype=torch.uint8, device=device),
        )
        layer._derived_weight_cache_error = (
            "Online weight updates are not supported for Muse Spark NVFP4 experts "
            "on the fused Hopper kernel: their gate and up rows are interleaved "
            "at load and their global scales copied, which an update would not "
            "redo."
        )

    def _process_weights_for_marlin(self, layer):
        self._interleave_gate_up(layer)
        for alias, native in self._MARLIN_PARAM_ALIASES:
            setattr(layer, alias, getattr(layer, native))
        result = super().process_weights_after_loading(layer)
        if layer._sm_major == 9 and layer.params_dtype == torch.bfloat16:
            layer.w13_weight.data = _encode_fp4_words(layer.w13_weight.data)
            layer.w2_weight.data = _encode_fp4_words(layer.w2_weight.data)
            layer._fp4_words_encoded = True
            layer._derived_weight_cache_error = (
                "Online weight updates are not supported for Muse Spark NVFP4 "
                "experts on Hopper: their FP4 words are re-encoded at load, "
                "which an update would not redo."
            )
        # Marlin repacks into freshly allocated parameters. Drop the native
        # names so the unpacked originals are freed instead of being kept
        # alive at full size alongside the repacked copies.
        for _, native in self._MARLIN_PARAM_ALIASES:
            if native in layer._parameters:
                del layer._parameters[native]
            elif hasattr(layer, native):
                delattr(layer, native)
        if layer._w13_gate_up_interleaved:
            self._prepare_fused_moe(layer)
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
