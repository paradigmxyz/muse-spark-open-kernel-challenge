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


import functools
import logging

from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    nvfp4_marlin_process_scales,
)

logger = logging.getLogger(__name__)

# Bit j of a split-layout word is bit _FP4_SPLIT_SOURCE_BITS[j] of Marlin's word (fp4_split.cuh).
_FP4_SPLIT_SOURCE_BITS = (
    0, 1, 2, 7, 8, 9, 10, 15, 14, 3, 20, 21, 22, 11, 28, 29,
    16, 17, 18, 23, 24, 25, 26, 31, 30, 19, 4, 5, 6, 27, 12, 13,
)  # fmt: skip


def _to_int32_words(words):
    return ((words ^ 0x80000000) - 0x80000000).to(torch.int32)


def _marlin_fp4_to_split_layout(weight):
    """Permute the bits of each word of Marlin-packed NVFP4 weights into the
    split layout, in place (one expert at a time to bound the temporaries)."""
    masks: dict[int, int] = {}
    for dst, src in enumerate(_FP4_SPLIT_SOURCE_BITS):
        masks[dst - src] = masks.get(dst - src, 0) | (1 << dst)
    words = weight.data.view(torch.int32).view(weight.shape[0], -1)
    for e in range(words.shape[0]):
        w = words[e].to(torch.int64) & 0xFFFFFFFF
        out = torch.zeros_like(w)
        for shift, mask in masks.items():
            out |= ((w << shift) if shift >= 0 else (w >> -shift)) & mask
        words[e].copy_(_to_int32_words(out))


def _marlin_fp4_scales_are_normal(scale):
    """Whether every Marlin NVFP4 block scale is an E4M3 normal (>= 2^-6):
    nvfp4_marlin_process_scales sets the top bit of exactly those."""
    return bool((scale.data.view(torch.uint8) >= 0x80).all())


def _marlin_fp4_scales_to_compact(scale):
    """Move Marlin's NVFP4 block scales to the compact layout, in place: the
    7 low bits of byte i of each word go to bits 10:4, 17:11, 26:20 and
    1:0,31:27 for i = 0..3 (fp4_split.cuh). Every byte must have its top bit
    set (_marlin_fp4_scales_are_normal), so nothing is lost."""
    words = scale.data.view(torch.int32).view(scale.shape[0], -1)
    for e in range(words.shape[0]):
        w = words[e].to(torch.int64) & 0xFFFFFFFF
        c = [(w >> (8 * i)) & 0x7F for i in range(4)]
        out = (c[0] << 4) | (c[1] << 11) | (c[2] << 20)
        out |= ((c[3] << 27) & 0xFFFFFFFF) | (c[3] >> 5)
        words[e].copy_(_to_int32_words(out))


@functools.lru_cache(maxsize=1)
def _hopper_expert_kernels_build():
    """Build the Hopper NVFP4 expert kernels (stream, one-pass and
    prefill-sized), once per process, and say whether they all did."""
    from sglang.kernels.jit.utils import parallel_compile
    from sglang.kernels.ops.moe import muse_spark_nvfp4_onepass_moe as onepass
    from sglang.kernels.ops.moe import muse_spark_nvfp4_prefill_gemm as prefill
    from sglang.kernels.ops.moe import muse_spark_nvfp4_stream_moe as stream

    try:
        parallel_compile(
            [
                stream.prepare_stream_module,
                prefill.prepare_prefill_module,
                onepass.prepare_onepass_module,
            ]
        )
    except Exception:
        logger.warning(
            "The Hopper NVFP4 expert kernels do not build on this system; the "
            "experts keep Marlin's weight layout and kernel.",
            exc_info=True,
        )
        return False
    return True


def _fp4_split_layout_applies(layer):
    """Repack only supported Hopper EP layers with BF16 activations and normal
    E4M3 block scales. Build every split kernel before changing the layout:
    Marlin cannot read it. Zero/subnormal scales retain the Marlin path;
    checking the permuted checkpoint scales gives the exact decision.
    """
    from sglang.kernels.ops.moe.muse_spark_nvfp4_onepass_moe import (
        onepass_layer_supported,
    )
    from sglang.kernels.ops.moe.muse_spark_nvfp4_prefill_gemm import (
        nvfp4_prefill_supported,
    )

    weight = layer.w13_weight  # [experts, 2 * intermediate, hidden / 2] bytes
    shape = (weight.device, 2 * weight.shape[2], weight.shape[1] // 2, weight.shape[0])
    return (
        layer.params_dtype == torch.bfloat16
        and getattr(layer, "_expert_map", None) is not None
        and layer.moe_runner_config.is_gated
        and onepass_layer_supported(*shape)
        and nvfp4_prefill_supported(*shape)
        and _hopper_expert_kernels_build()
        and all(
            _marlin_fp4_scales_are_normal(
                nvfp4_marlin_process_scales(scale[e].to(layer.params_dtype))
            )
            for scale in (layer.w13_weight_scale.data, layer.w2_weight_scale.data)
            for e in range(scale.shape[0])
        )
    )


def _interleave_gate_up_rows(tensor):
    """Reorder ``[experts, gate rows + up rows, ...]`` in place to gate rows
    8b..8b+7 followed by up rows 8b..8b+7 for each b: the output-column order
    in which an MMA fragment holds both operands of ``silu(gate) * up`` in one
    thread, so the first expert projection can apply the activation as it
    writes."""
    half = tensor.shape[1] // 2
    assert tensor.shape[1] == 2 * half and half % 8 == 0
    rows = torch.arange(half, device=tensor.device).view(-1, 8)
    order = torch.cat([rows, rows + half], dim=1).reshape(-1)
    raw = tensor.view(torch.uint8)  # one expert at a time to bound the temporaries
    for e in range(raw.shape[0]):
        raw[e].copy_(raw[e].index_select(0, order))


def _use_fp4_split_layout(layer, applies):
    """Repack Marlin's NVFP4 experts, whose gate and up rows were interleaved
    ahead of Marlin's packing, into the split weight and compact scale layouts
    when ``_fp4_split_layout_applies`` said so."""
    layer.fp4_split_layout = applies
    if not applies:
        return
    if not (
        _marlin_fp4_scales_are_normal(layer.w13_weight_scale)
        and _marlin_fp4_scales_are_normal(layer.w2_weight_scale)
    ):
        raise RuntimeError(
            "NVFP4 Marlin experts: gate and up rows were interleaved for the "
            "split layout, but the repacked block scales do not qualify for it."
        )
    _marlin_fp4_to_split_layout(layer.w13_weight)
    _marlin_fp4_to_split_layout(layer.w2_weight)
    _marlin_fp4_scales_to_compact(layer.w13_weight_scale)
    _marlin_fp4_scales_to_compact(layer.w2_weight_scale)
    _share_fp4_weights(layer)


def _share_fp4_weights(layer):
    """Collective: the experts' tensors move to symmetric memory (``steal_peers``: every
    rank's mapped copy)."""
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2
    from sglang.srt.runtime_context import get_parallel

    comm = getattr(get_parallel().tp_group, "ca_comm", None)
    if not getattr(comm, "pull_enabled", 0) or comm.world_size != 8:
        return
    names = ("w13_weight", "w13_weight_scale", "w13_weight_scale_2")
    params = [getattr(layer, k) for k in names + tuple(k.replace("13", "2") for k in names)]
    # A global scale is repeated into a row of 8: the fetch kernel copies 16-byte chunks.
    sizes = [p.nbytes * (8 if p.dim() == 1 else 1) for p in params]
    mem = custom_all_reduce_v2._allocate_symmetric_memory(sum(sizes), comm.device, comm.group)
    _SHARED.append(mem)
    layer.steal_peers = []
    off = 0
    for p, size in zip(params, sizes):
        bufs = [mem[1].get_buffer(i, [size], torch.uint8, off) for i in range(8)]
        own = bufs[comm.rank].view(p.dtype)
        if p.dim() == 1:
            own.view(-1, 8).copy_(p.data[:, None])
        else:
            p.data = own.view(p.shape).copy_(p.data)
        layer.steal_peers.append((torch.tensor([b.data_ptr() for b in bufs]), p))
        off += size
    # Return the replaced tensors to the driver now: cached until the load ends, they would be
    # a second copy of every shared layer's experts.
    torch.cuda.empty_cache()


_SHARED = []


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
        # Decided on the checkpoint layout, before the repack: the split layout's first projection
        # also applies SwiGLU, for which gate and up rows are interleaved ahead of Marlin's
        # packing. Under megamoe the base hook builds that backend's weights instead of Marlin's.
        fp4_split = (
            not get_moe_a2a_backend().is_megamoe() and _fp4_split_layout_applies(layer)
        )
        if fp4_split:
            _interleave_gate_up_rows(layer.w13_weight.data)
            _interleave_gate_up_rows(layer.w13_weight_scale.data)
        result = super().process_weights_after_loading(layer)
        _use_fp4_split_layout(layer, fp4_split)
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
