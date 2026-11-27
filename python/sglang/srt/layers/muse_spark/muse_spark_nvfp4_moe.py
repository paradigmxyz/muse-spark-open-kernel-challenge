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
from sglang.srt.utils.common import get_device_capability, is_cuda

logger = logging.getLogger(__name__)

# Whether this process serves Marlin NVFP4 experts from the grouped kernel:
# None until the first eligible layer has been checked against Marlin.
_grouped_moe_enabled = None
# Whether the grouped kernel also takes the global expert ids and the
# pre-expert RMSNorm (nvfp4_grouped_moe_routed); decided with the check above.
_grouped_moe_fused_input = None
# Largest relative L2 difference from Marlin the load-time check accepts. The
# two paths differ only in FP32 summation order; on H200 that measured
# 2e-4 to 5e-4 for one MoE layer at 8 to 753 tokens.
_GROUPED_MOE_CHECK_TOLERANCE = 2e-3


class GroupedMoeCheckError(RuntimeError):
    """The grouped NVFP4 MoE disagrees with Marlin on this GPU."""


def _recoverable_load_errors() -> tuple:
    """Errors after which the layer can simply stay on Marlin: a Triton/Gluon
    API this Triton lacks or names differently (ImportError, AttributeError,
    TypeError), a kernel that does not compile or fit (TritonError; MLIR pass
    failures surface as RuntimeError), invalid scales (ValueError) and the
    check's own mismatch. Accelerator faults are excluded by
    _is_accelerator_fault: the device state is broken after them."""
    from triton.errors import TritonError

    return (
        ImportError,
        AttributeError,
        TypeError,
        ValueError,
        NotImplementedError,
        TritonError,
        RuntimeError,
    )


def _is_accelerator_fault(error: BaseException) -> bool:
    """Sticky device errors (illegal address, misaligned access, device-side
    assert, launch failure): torch raises AcceleratorError, older paths a
    RuntimeError whose message starts with "CUDA error"."""
    accelerator_error = getattr(torch, "AcceleratorError", None)
    if accelerator_error is not None and isinstance(error, accelerator_error):
        return True
    return isinstance(error, RuntimeError) and "CUDA error" in str(error)


def _grouped_moe_eligible(layer) -> bool:
    """Hopper, BF16 activations, gated NVFP4 experts with 16-weight blocks and
    one global scale per expert, at dimensions the grouped kernel handles."""
    if _grouped_moe_enabled is False or not (
        envs.SGLANG_ENABLE_MUSE_SPARK_GROUPED_NVFP4_MOE.get()
        and is_cuda()
        and get_device_capability()[0] == 9
    ):
        return False
    from sglang.kernels.ops.moe.nvfp4_grouped_layout import K_STEP

    experts = layer.num_local_experts
    return (
        layer.params_dtype == torch.bfloat16
        and layer.moe_runner_config.is_gated
        and layer.hidden_size % K_STEP == 0
        and layer.intermediate_size_per_partition % K_STEP == 0
        and layer.gate_up_proj_weight_scale.shape[-1] * 16
        == layer.gate_up_proj.shape[-1] * 2
        and tuple(layer.w13_weight_scale_2.shape) == (experts,)
        and tuple(layer.w2_weight_scale_2.shape) == (experts,)
    )


def _switch_to_grouped_experts(layer, checkpoint) -> None:
    """Repack ``layer``'s checkpoint experts for the grouped kernel and drop
    its Marlin copy. The first layer of the process is first compared with
    Marlin; a recoverable failure there keeps every layer on Marlin, an
    accelerator fault propagates."""
    global _grouped_moe_enabled, _grouped_moe_fused_input
    recoverable = _recoverable_load_errors()
    try:
        from sglang.kernels.ops.moe.nvfp4_grouped_layout import (
            check_scales,
            repack_nvfp4_experts,
        )
        from sglang.kernels.ops.moe.nvfp4_grouped_moe import NvFp4GroupedExperts

        check_scales(checkpoint[1])
        check_scales(checkpoint[3])
        scatter = envs.SGLANG_ENABLE_MUSE_SPARK_GROUPED_MOE_SCATTER_OUTPUT.get()
        experts = NvFp4GroupedExperts(
            *repack_nvfp4_experts(*checkpoint),
            layer.w13_weight_scale_2,
            layer.w2_weight_scale_2,
            scatter_output=scatter,
            use_pdl=envs.SGLANG_ENABLE_MUSE_SPARK_GROUPED_MOE_PDL.get(),
        )
        if _grouped_moe_enabled is None:
            worst = _check_against_marlin(layer, experts)
    except recoverable as error:  # load time only: Marlin stays in place
        if _is_accelerator_fault(error):
            raise
        if _grouped_moe_enabled is None:
            _grouped_moe_enabled = False
            logger.warning(
                "Grouped NVFP4 MoE disabled, all layers keep Marlin: %s: %s",
                type(error).__name__,
                error,
            )
        else:
            logger.warning(
                "Grouped NVFP4 MoE: one layer keeps Marlin: %s: %s",
                type(error).__name__,
                error,
            )
        return
    if _grouped_moe_enabled is None:
        _grouped_moe_enabled = True
        logger.info(
            "Grouped NVFP4 MoE matches Marlin (relative L2 <= %.1e); "
            "using it for the NVFP4 experts",
            worst,
        )
        logger.info(
            "Grouped NVFP4 MoE launches: GEMM2 writes route rows in place "
            "(no gather kernel): %s; PDL route -> GEMM1 -> GEMM2: %s",
            experts.scatter_output,
            experts.use_pdl,
        )
        # The fused-input call (ids remapped and pre-expert norm applied in the
        # routing kernel) is checked against the separate steps; a recoverable
        # failure keeps the separate steps, the grouped kernel stays on.
        _grouped_moe_fused_input = False
        if envs.SGLANG_ENABLE_MUSE_SPARK_GROUPED_MOE_FUSED_INPUT.get():
            try:
                fused_worst = _check_fused_input(layer, experts)
            except recoverable as error:  # load time only
                if _is_accelerator_fault(error):
                    raise
                logger.warning(
                    "Grouped NVFP4 MoE keeps the separate id remap and "
                    "pre-expert norm: %s: %s",
                    type(error).__name__,
                    error,
                )
            else:
                _grouped_moe_fused_input = True
                logger.info(
                    "Grouped NVFP4 MoE maps expert ids and applies the "
                    "pre-expert norm in its routing kernel (relative L2 <= %.1e)",
                    fused_worst,
                )
    layer.use_grouped_experts(experts)


def grouped_moe_fused_input_enabled() -> bool:
    """True once the first grouped layer's fused-input check has passed."""
    return bool(_grouped_moe_fused_input)


@torch.no_grad()
def _check_fused_input(layer, experts) -> float:
    """The fused-input call must give the separate steps' local ids exactly
    and their expert outputs up to FP32 summation order in the norm."""
    import torch.nn.functional as F

    from sglang.kernels.ops.moe.nvfp4_grouped_moe import (
        nvfp4_grouped_moe_routed,
        warmup_token_counts,
    )

    worst = 0.0
    device = layer.w13_weight.device
    generator = torch.Generator(device=device).manual_seed(1)
    top_k, num_global, hidden = layer.top_k, layer.global_num_experts, layer.hidden_size
    first = layer.local_expert_offset
    eps = 1e-6
    weight = (
        1.0 + 0.1 * torch.randn((hidden,), generator=generator, device=device)
    ).to(torch.bfloat16)
    for num_tokens in warmup_token_counts(top_k, num_global):
        if not layer.fused_input_handles(num_tokens):
            continue
        x = 4 * torch.randn(
            (num_tokens, hidden), generator=generator, device=device
        ).to(torch.bfloat16)
        logits = torch.rand(
            (num_tokens, num_global), generator=generator, device=device
        )
        logits[:, first : first + layer.num_local_experts] += 0.1
        ids = logits.topk(top_k, dim=-1).indices.to(torch.int32)
        ids[0, 0] = -1  # a dropped route maps to -1, as in the stock remap
        scores = torch.rand((num_tokens, top_k), generator=generator, device=device)
        normed = F.rms_norm(x, (hidden,), weight, eps)
        layer._grouped_experts = experts
        try:
            reference, ref_ids = layer._marlin_expert_outputs(normed, scores, ids)
        finally:
            layer._grouped_experts = None
        result, local_ids = nvfp4_grouped_moe_routed(
            x, ids, experts, num_global, layer._expert_map, weight, eps
        )
        result = result.view_as(reference)
        if not torch.equal(local_ids, ref_ids):
            raise GroupedMoeCheckError(
                f"fused-input local ids differ at {num_tokens} tokens"
            )
        live = (ref_ids >= 0).unsqueeze(-1)
        result = torch.where(live, result.float(), 0.0)
        reference = torch.where(live, reference.float(), 0.0)
        rel = float((result - reference).norm() / reference.norm().clamp_min(1e-30))
        if not (torch.isfinite(result).all() and rel <= _GROUPED_MOE_CHECK_TOLERANCE):
            raise GroupedMoeCheckError(
                f"fused input differs at {num_tokens} tokens (relative L2 {rel:.2e})"
            )
        worst = max(worst, rel)
    return worst


@torch.no_grad()
def _check_against_marlin(layer, experts) -> float:
    """Compare the grouped path with the layer's Marlin path on random inputs,
    one batch per tile config (this also compiles every kernel variant), and
    the grouped dequant with the Marlin-layout dequant. Raises on mismatch;
    returns the largest relative L2 difference seen."""
    from sglang.kernels.ops.moe.nvfp4_grouped_moe import warmup_token_counts

    worst = 0.0
    device = layer.w13_weight.device
    generator = torch.Generator(device=device).manual_seed(0)
    top_k, num_global = layer.top_k, layer.global_num_experts
    first = layer.local_expert_offset
    for num_tokens in warmup_token_counts(top_k, num_global):
        x = torch.randn(
            (num_tokens, layer.hidden_size),
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        # About half of every token's routes go to this rank's experts.
        logits = torch.rand(
            (num_tokens, num_global), generator=generator, device=device
        )
        logits[:, first : first + layer.num_local_experts] += 0.1
        ids = logits.topk(top_k, dim=-1).indices.to(torch.int32)
        scores = torch.rand((num_tokens, top_k), generator=generator, device=device)
        reference, local_ids = layer._marlin_expert_outputs(x, scores, ids)
        layer._grouped_experts = experts
        try:
            result, _ = layer._marlin_expert_outputs(x, scores, ids)
        finally:
            layer._grouped_experts = None
        live = (local_ids >= 0).unsqueeze(-1)
        result = torch.where(live, result.float(), 0.0)
        reference = torch.where(live, reference.float(), 0.0)
        rel = float((result - reference).norm() / reference.norm().clamp_min(1e-30))
        if not (torch.isfinite(result).all() and rel <= _GROUPED_MOE_CHECK_TOLERANCE):
            raise GroupedMoeCheckError(
                f"differs from Marlin at {num_tokens} tokens (relative L2 {rel:.2e})"
            )
        worst = max(worst, rel)
    if layer._dequant_moe_min_tokens is not None:
        _check_dequant_against_marlin(layer, experts)
    return worst


def _check_dequant_against_marlin(layer, experts) -> None:
    """The prefill path's dequant must give the same weight values from both
    layouts (zeros may differ in sign), on the first and last local expert."""
    from sglang.kernels.ops.moe.nvfp4_grouped_layout import dequant_nvfp4_grouped
    from sglang.kernels.ops.moe.nvfp4_marlin_dequant_moe import dequant_nvfp4_marlin

    inter, hidden = layer.intermediate_size_per_partition, layer.hidden_size
    pairs = (
        ((layer.w13_weight, layer.w13_weight_scale), (experts.w13, experts.w13_scale)),
        ((layer.w2_weight, layer.w2_weight_scale), (experts.w2, experts.w2_scale)),
    )
    for gate_up, ((q, s), (gq, gs)) in zip((True, False), pairs):
        shape = (1, 2 * inter, hidden) if gate_up else (1, hidden, inter)
        for e in (0, layer.num_local_experts - 1):
            marlin = torch.empty(shape, dtype=torch.bfloat16, device=q.device)
            grouped = torch.empty_like(marlin)
            dequant_nvfp4_marlin(q[e : e + 1], s[e : e + 1], marlin)
            dequant_nvfp4_grouped(gq[e : e + 1], gs[e : e + 1], grouped, gate_up)
            if not torch.equal(marlin, grouped):
                raise GroupedMoeCheckError(
                    "grouped dequant differs from the Marlin layout's"
                )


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
        checkpoint = tuple(
            getattr(layer, native)
            for native in ("gate_up_proj", "gate_up_proj_weight_scale")
            + ("down_proj", "down_proj_weight_scale")
        )
        for alias, native in self._MARLIN_PARAM_ALIASES:
            setattr(layer, alias, getattr(layer, native))
        result = super().process_weights_after_loading(layer)
        if _grouped_moe_eligible(layer):
            _switch_to_grouped_experts(layer, checkpoint)
        del checkpoint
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
