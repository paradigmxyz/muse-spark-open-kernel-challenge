"""Muse-specific gated alignment for FlashInfer's TRT-LLM FP4 MoE kernel."""

from __future__ import annotations

import logging
from typing import cast

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import sm90_fast_paths as fast_paths
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptNvFp4FusedMoEMethod,
    _compute_gemm1_alphas,
)
from sglang.srt.layers.utils import copy_or_rebind_param

logger = logging.getLogger(__name__)
S16_VALUE_CHECK: list = []  # the load-time value check's max BF16 ulps from Marlin (its runs were bit-identical)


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

    _NATIVE_EXPERT_PARAMS = tuple(native for _, native in _MARLIN_PARAM_ALIASES)
    _s16_logged = False
    # The value check's cases: each decode build and the prefill kernel; routes over all experts, the local ones, or 8.
    _S16_CHECK_TOKENS = (8, 16, 32, 128, 1024)
    _S16_CHECK_ROUTINGS = ("all", "local", "concentrated")

    def _check_s16_against_marlin(self, layer, packed: dict, prmt_scales: bool) -> None:
        """A safety net against gross error in the S16 kernels (indexing, scheduling, scale decode), not the lossless
        argument: on the first packed layer, before any checkpoint tensor is freed, stock's Marlin path is built and
        both run the same inputs at every serving build, and S16 runs twice. A mismatch raises, and the caller keeps
        Marlin on every layer and rank. Both paths round to BF16 at the same points (GEMM1, SwiGLU, GEMM2, the norm's
        weighted sum) and differ only in FP32 summation order, which shifts a rounding by one ulp now and then: at most
        about 2 ulps of max(|value|, row RMS) at the output. The bound is 16 such ulps (wide until a run logs the real
        margin); a wrong expert, row or scale moves values by the order of the RMS (2^7 ulps)."""
        before = set(vars(layer)) | set(layer._parameters) | set(layer._buffers)
        worst = 0.0
        try:
            for alias, native in self._MARLIN_PARAM_ALIASES:
                setattr(layer, alias, getattr(layer, native))
            super().process_weights_after_loading(layer)  # stock's Marlin preparation, from the same tensors
            for name, value in packed.items():
                setattr(layer, name, value)
            layer.s16_prmt_scales = prmt_scales
            norm = layer.post_expert_norm
            device = packed["w13_s16"].device
            gen = torch.Generator().manual_seed(16)
            n_global, offset = layer.global_num_experts, layer.local_expert_offset
            local = packed["w13_s16"].shape[0]
            for m in self._S16_CHECK_TOKENS:
                x = torch.randn(m, packed["w2_s16"].shape[1] * 16, generator=gen).to(device, torch.bfloat16)
                scores = torch.randn(m, 8, generator=gen).softmax(-1).to(device)
                for routing in self._S16_CHECK_ROUTINGS:
                    if routing == "all":
                        ids = torch.rand(m, n_global, generator=gen).argsort(1)[:, :8]
                    elif routing == "local":
                        ids = torch.rand(m, local, generator=gen).argsort(1)[:, :8] + offset
                    else:
                        ids = (torch.randperm(local, generator=gen)[:8] + offset).repeat(m, 1)
                    ids = ids.to(device, torch.int32)
                    layer.use_s16 = False
                    ref = layer._forward_marlin(x, scores, ids, norm).float()
                    layer.use_s16 = True
                    got = layer._forward_s16(x, scores, ids, norm)
                    again = layer._forward_s16(x, scores, ids, norm)
                    if not torch.equal(got.view(torch.int16), again.view(torch.int16)):
                        raise RuntimeError(f"S16 value check: two runs differ at {m} tokens ({routing})")
                    scale = torch.maximum(ref.abs(), ref.square().mean(1, keepdim=True).sqrt())
                    ulp = torch.ldexp(torch.ones_like(scale), torch.frexp(scale).exponent - 8)  # BF16 ulp of scale
                    diff = ((got.float() - ref).abs() / ulp).max().item()
                    worst = max(worst, diff)
                    if not diff <= 16.0:
                        raise RuntimeError(f"S16 value check: {diff:.1f} ulp from Marlin at {m} tokens ({routing})")
            S16_VALUE_CHECK.append(worst)  # logged with the allocator line at the first verify forward
        finally:
            layer.use_s16 = False
            for name in (set(vars(layer)) | set(layer._parameters) | set(layer._buffers)) - before:
                if name in layer._parameters:
                    del layer._parameters[name]
                elif name in layer._buffers:
                    del layer._buffers[name]
                else:
                    delattr(layer, name)
            torch.cuda.empty_cache()

    @staticmethod
    def _pack_and_test_s16(layer) -> tuple[dict, bool]:
        """The S16 tensors of ``layer`` and their scale mode, with the kernel builds compiled and run once on
        them. The checkpoint tensors are left as they are."""
        from sglang.srt.runtime_context import max_prefill_buffer_tokens
        from sglang.kernels.ops.moe.muse_nvfp4_s16 import (
            empty_experts_s16,
            kernel_ids_agree,
            marlin_scale_bytes,
            pack_experts_s16,
            prepare_s16_moe,
            scales_prmt_exact,
            self_test_s16_moe,
        )

        # The kernel fuses the weight-first post-expert RMSNorm with eps 1e-8 only: settle it before the natives go.
        layer.set_post_expert_norm(layer.post_expert_norm)
        if not (
            layer._post_expert_norm_weight is not None
            and layer._post_expert_norm_weight_first
            and layer._post_expert_norm_eps == 1e-8
        ):
            raise ValueError("the S16 MoE kernel needs Muse's weight-first post-expert norm")
        s13, s2 = (marlin_scale_bytes(s.data) for s in (layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale))
        prmt_scales = scales_prmt_exact(s13, s2)
        # Allocator order matters here. Packing makes GiB-sized temporaries; S16 tensors carved out of cached blocks of
        # them would pin the rest of each block (160 MiB a layer, 9.4 GiB over 60 layers, measured as weight memory).
        # So hand every cached block back first, and give both S16 tensors (and, on the first layer, the kernel
        # workspace) their own segments before any packing temporary exists.
        torch.cuda.empty_cache()
        w13_out, w2_out = empty_experts_s16(layer.gate_up_proj.data), empty_experts_s16(layer.down_proj.data)
        prepare_s16_moe(w13_out.device, prmt_scales=prmt_scales)
        packed = {
            "w13_s16": pack_experts_s16(layer.gate_up_proj.data, s13, gated=True, out=w13_out),
            "w2_s16": pack_experts_s16(layer.down_proj.data, s2, gated=False, out=w2_out),
            # One global scale per gate/up stack, the gate's, rounded to the params dtype, as on the Marlin path:
            # the post-expert RMSNorm cancels the constant gain left on the up half.
            "w13_s16_global_scale": layer.gate_up_proj_weight_scale_2.data[:, 0]
            .to(layer.params_dtype)
            .float()
            .contiguous(),
            "w2_s16_global_scale": layer.down_proj_weight_scale_2.data.to(layer.params_dtype).float().contiguous(),
        }
        self_test_s16_moe(
            packed["w13_s16"],
            packed["w2_s16"],
            packed["w13_s16_global_scale"],
            packed["w2_s16_global_scale"],
            prmt_scales=prmt_scales,
            prefill_tokens=max_prefill_buffer_tokens(),
        )
        if fast_paths.enabled(fast_paths.S16_KERNEL_IDS):
            try:
                if not kernel_ids_agree(*packed.values(), prmt_scales):
                    raise RuntimeError("the expert offset self-check failed")
            except Exception as error:
                fast_paths.fail_open(fast_paths.S16_KERNEL_IDS, error)
        return packed, prmt_scales

    def _process_weights_for_s16(self, layer) -> bool:
        """Pack the native experts into S16, the one copy the SM90 MoE kernel reads. False, with the layer
        untouched, when the kernel cannot be built or run here or on another TP rank: Marlin then takes it."""
        from sglang.kernels.ops.moe.muse_nvfp4_s16 import release_s16_moe

        packed = None
        try:
            packed, prmt_scales = self._pack_and_test_s16(layer)
            if not self._s16_logged and envs.SGLANG_MUSE_SPARK_S16_VALUE_CHECK.get():
                self._check_s16_against_marlin(layer, packed, prmt_scales)
            layer.s16_prmt_scales = prmt_scales
        except Exception as error:
            fast_paths.fail_open(fast_paths.S16_MOE, error)
        # Every rank reaches this once per layer; the natives are freed only after all of them succeeded.
        fast_paths.sync()
        if not fast_paths.enabled(fast_paths.S16_MOE):
            del packed
            if self._s16_logged:
                logger.warning("Muse Spark: the MoE layers packed before this one stay on the S16 kernel")
            else:
                release_s16_moe(layer.gate_up_proj.device)
            torch.cuda.empty_cache()
            return False
        for native in self._NATIVE_EXPERT_PARAMS:
            del layer._parameters[native]
        for name, value in packed.items():
            layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
        # Release the natives and this layer's packing temporaries now: whatever is allocated after the last layer
        # (workspaces at the end of load) must not split a cached block of them either.
        torch.cuda.empty_cache()
        layer.use_s16 = True
        if not self._s16_logged:
            MuseSparkNvFp4FusedMoEMethod._s16_logged = True
            logger.info(
                "Muse Spark: NVFP4 experts packed to S16 for the SM90 MoE kernel (%s scale decode, ids in kernel: %s)",
                "PRMT" if layer.s16_prmt_scales else "LUT",
                fast_paths.enabled(fast_paths.S16_KERNEL_IDS),
            )
        return True

    def _process_weights_for_marlin(self, layer):
        if (
            layer.s16_supported
            and fast_paths.enabled(fast_paths.S16_MOE)
            and self._process_weights_for_s16(layer)
        ):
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
