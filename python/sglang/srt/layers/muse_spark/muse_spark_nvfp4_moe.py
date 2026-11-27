"""Muse-specific gated alignment for FlashInfer's TRT-LLM FP4 MoE kernel."""

from __future__ import annotations

from typing import cast

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptNvFp4FusedMoEMethod,
    _compute_gemm1_alphas,
)
from sglang.srt.layers.utils import copy_or_rebind_param


def _release_storage(tensors) -> None:
    """Free the memory of tensors that own their whole storage now, even while
    other references to the tensor objects are still alive."""
    for t in tensors:
        storage = t.untyped_storage()
        if t.storage_offset() == 0 and storage.nbytes() == t.numel() * t.element_size():
            try:
                storage.resize_(0)
            except RuntimeError:  # not resizable (e.g. borrowed memory): left to refcounting
                pass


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

    @staticmethod
    def _use_wgs_layout(layer) -> bool:
        """The wgs-layout kernel serves 32 local experts of width 4096 (8-way expert
        parallelism, no expert TP) on SM90 with BF16 activations, and decodes the FP8
        group scales exactly only when all of them are positive normal values."""
        if not envs.SGLANG_MUSE_WGS_MOE.get():
            return False
        if getattr(layer, "params_dtype", None) != torch.bfloat16:
            return False
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
            return False
        w13, w2 = layer.gate_up_proj, layer.down_proj
        if not (
            w13.dim() == 3
            and w13.shape[0] == 32
            and tuple(w13.shape[1:]) == (8192, 2048)
            and tuple(w2.shape) == (32, 4096, 2048)
            and layer.gate_up_proj_weight_scale.dtype == torch.float8_e4m3fn
            and tuple(layer.gate_up_proj_weight_scale.shape) == (32, 8192, 256)
            and tuple(layer.down_proj_weight_scale.shape) == (32, 4096, 256)
        ):
            return False
        from sglang.kernels.ops.moe.muse_nvfp4_wgs_moe import scales_allow_wgs

        return scales_allow_wgs(
            layer.gate_up_proj_weight_scale.data, layer.down_proj_weight_scale.data
        )

    def _process_weights_for_wgs_layout(self, layer):
        """Repack the checkpoint experts into the wgs layout (bit and byte permutations
        only) instead of Marlin's; see kernels/ops/moe/muse_nvfp4_wgs_moe.py."""
        from sglang.kernels.ops.moe.muse_nvfp4_wgs_moe import (
            pack_wgs_experts,
            reserve_scratch,
            scale_lut,
            warm_up,
        )

        size_n, size_k = layer.gate_up_proj.shape[1] // 2, layer.gate_up_proj.shape[2] * 2
        s13 = layer.gate_up_proj_weight_scale.data
        s2 = layer.down_proj_weight_scale.data
        wgs_w13 = pack_wgs_experts(
            layer.gate_up_proj.data, s13, interleave_gate_up=True
        )
        wgs_w2 = pack_wgs_experts(layer.down_proj.data, s2, interleave_gate_up=False)
        # One global scale per w13 as on Marlin: the gate's. The up projection then
        # carries a constant gain per expert, which the post-expert RMSNorm cancels.
        gs13 = layer.gate_up_proj_weight_scale_2.data[:, 0].float().contiguous()
        gs2 = layer.down_proj_weight_scale_2.data.float().reshape(-1).contiguous()
        checkpoint = []
        for name in (
            "gate_up_proj",
            "down_proj",
            "gate_up_proj_weight_scale",
            "down_proj_weight_scale",
        ):
            if name in layer._parameters:
                checkpoint.append(layer._parameters.pop(name))
            elif hasattr(layer, name):
                checkpoint.append(getattr(layer, name))
                delattr(layer, name)
        # Return the checkpoint copies' blocks to the driver before the next layer
        # allocates its wgs tensors (codes and scales together, so larger than any
        # one of the freed blocks): left in the caching allocator, the freed blocks
        # get split by later allocations and the remainders stay stranded for the
        # server's lifetime (~13 GB on one EP8 rank), all taken from the KV pool.
        # Dropping the parameters does not free them when the loader stages the
        # module for this hook (stage_module_for_post_load holds every registered
        # tensor until the hook returns), so release their storage explicitly.
        del s13, s2
        _release_storage(checkpoint)
        del checkpoint
        torch.cuda.empty_cache()
        layer.wgs_w13 = wgs_w13
        layer.wgs_w2 = wgs_w2
        layer.wgs_gs13 = gs13
        layer.wgs_gs2 = gs2
        layer.wgs_gs13_bf16 = gs13.to(torch.bfloat16)
        layer.wgs_gs2_bf16 = gs2.to(torch.bfloat16)
        layer.muse_wgs_layout = True
        # Build the kernels and the per-device tables now, outside any graph capture.
        scale_lut(wgs_w13.device)
        reserve_scratch(wgs_w13.device)
        warm_up()
        if envs.SGLANG_MUSE_DENSE_PREFILL_MOE.get():
            from sglang.kernels.ops.moe.marlin_nvfp4_dequant import (
                _jit_dense_epilogue_module,
                dense_prefill_workspace,
            )

            _jit_dense_epilogue_module()
            # Reserved now, so the KV pool is sized around it.
            dense_prefill_workspace(wgs_w13.device, size_k, size_n)

    def _process_weights_for_marlin(self, layer):
        if self._use_wgs_layout(layer):
            return self._process_weights_for_wgs_layout(layer)
        native13 = getattr(layer, "gate_up_proj", None)  # [E, 2N, K / 2] packed E2M1
        dense_sizes = (
            (native13.shape[2] * 2, native13.shape[1] // 2)
            if native13 is not None and native13.dim() == 3
            else None
        )
        del native13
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
        # The expert GEMMs are bound by instruction issue at decode sizes on
        # H100/H200: rearranging the FP4 words once here lets the kernel build
        # each bf16x2 from a rotation and a mask (9 ALU ops per 8 weights
        # instead of 15), with bit-identical weights and outputs.
        if (
            envs.SGLANG_MARLIN_FP4_ROT_LAYOUT.get()
            and getattr(layer, "params_dtype", None) == torch.bfloat16
        ):
            from sglang.srt.layers.quantization.marlin_utils_fp4 import (
                marlin_fp4_to_rot_layout,
                marlin_nvfp4_scales_can_use_fast_layout,
                marlin_nvfp4_scales_to_fast_layout,
            )

            marlin_fp4_to_rot_layout(layer.w13_weight.data)
            marlin_fp4_to_rot_layout(layer.w2_weight.data)
            layer.marlin_fp4_rot_layout = True
            # Likewise the FP8 group scales (3 ops per 4 scales instead of 8),
            # when all of them are of normal size; else the standard decode.
            scales = (layer.w13_weight_scale.data, layer.w2_weight_scale.data)
            if all(marlin_nvfp4_scales_can_use_fast_layout(t) for t in scales):
                for t in scales:
                    marlin_nvfp4_scales_to_fast_layout(t)
                layer.marlin_nvfp4_fast_scales = True
        if (
            envs.SGLANG_MUSE_DENSE_PREFILL_MOE.get()
            and getattr(layer, "params_dtype", None) == torch.bfloat16
        ):
            from sglang.kernels.ops.moe.marlin_nvfp4_dequant import (
                dense_prefill_workspace,
                warm_up_dense_expert_kernels,
            )

            # Build the large-prefill kernels while the model loads rather than
            # in the middle of the first long prompt, and reserve their workspace
            # now, so the KV pool is sized around it.
            warm_up_dense_expert_kernels(
                rot_layout=getattr(layer, "marlin_fp4_rot_layout", False),
                fast_scales=getattr(layer, "marlin_nvfp4_fast_scales", False),
            )
            if dense_sizes is not None:
                dense_prefill_workspace(layer.w13_weight.device, *dense_sizes)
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
