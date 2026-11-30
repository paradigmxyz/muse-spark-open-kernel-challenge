"""Bounded, rank-local Hopper prefill with one permanent Marlin weight bank.

The workspace is forward-local. Its returned slot view keeps cache13 alive only
until the caller completes its existing finalizer. Never retain one workspace
per layer or share a workspace between concurrent graph replay lanes.
"""

from functools import lru_cache

import torch
import triton
from sgl_kernel.scalar_type import scalar_types

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe import muse_spark_hopper_prefill as kernels
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace


class HopperPrefillWorkspace:
    """Forward-local hot/cold evaluation with a shared activation bank.

    Keep this workspace forward-local or lease it per replay lane, allowing
    later layers to reuse storage after both phases finish.
    """

    def __init__(self, layer, tokens, topk, device, threshold, wave_size=4):
        import deep_gemm

        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
            _MARLIN_BLOCK_SIZE_M_CANDIDATES,
        )

        if wave_size not in (1, 2, 4, 8) or layer.num_local_experts % wave_size:
            raise ValueError(
                "Wave size must be 1, 2, 4 or 8 and divide the expert bank"
            )
        if threshold <= 0:
            raise ValueError("The hot-expert threshold must be positive")
        if layer.num_local_experts != 32:
            raise ValueError("Hopper prefill requires a 32-expert local bank")
        if not callable(getattr(deep_gemm, "m_grouped_bf16_gemm_nt_contiguous", None)):
            raise RuntimeError("Installed DeepGEMM lacks grouped BF16 contiguous GEMM")
        alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
        if isinstance(alignment, tuple):
            alignment = alignment[0]
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("Unsupported DeepGEMM M alignment")
        self.deep_gemm, self.layer = deep_gemm, layer
        self.tokens, self.topk = tokens, topk
        self.threshold, self.wave_size, self.alignment = threshold, wave_size, alignment
        self.hidden = 4096
        self.intermediate = layer.intermediate_size_per_partition
        if self.intermediate != self.hidden or topk != 8:
            raise ValueError("Shared scratch is sized for Muse's H=I=4096 and top-k 8")
        self.rows = wave_size * triton.cdiv(tokens, alignment) * alignment
        self.decode_blocks = (
            torch.cuda.get_device_properties(device).multi_processor_count * 4
        )
        self.pointwise_blocks = self.decode_blocks
        for block in _MARLIN_BLOCK_SIZE_M_CANDIDATES:
            self.block_m = block
            if tokens * topk / layer.num_local_experts / block < 0.9:
                break
        route_count = tokens * topk
        self.counts = torch.empty(
            layer.num_local_experts, dtype=torch.int32, device=device
        )
        self.hot_counts = torch.empty_like(self.counts)
        self.hot_experts = torch.empty_like(self.counts)
        self.local_ids = torch.empty((tokens, topk), dtype=torch.int32, device=device)
        self.cold_ids = torch.empty_like(self.local_ids)
        self.routes = torch.empty(
            (layer.num_local_experts, tokens), dtype=torch.int32, device=device
        )
        self.num_waves = layer.num_local_experts // wave_size
        self.all_ends = torch.empty(
            (self.num_waves, wave_size), dtype=torch.int32, device=device
        )
        self.all_wave_routes = torch.empty(
            (self.num_waves, self.rows), dtype=torch.int32, device=device
        )
        self.ends = self.all_ends[0]
        self.wave_routes = self.all_wave_routes[0]
        self.bank_storage = torch.empty(
            wave_size * 2 * self.intermediate * self.hidden,
            dtype=torch.bfloat16,
            device=device,
        )
        self.cache2 = torch.empty(
            (max(route_count, self.rows), self.intermediate),
            dtype=torch.bfloat16,
            device=device,
        )
        self.slot_elements = route_count * self.hidden


        hot_elements = self.slot_elements + self.rows * 2 * self.intermediate
        cold_elements = route_count * 2 * self.intermediate
        self.cache13 = torch.empty(
            max(hot_elements, cold_elements), dtype=torch.bfloat16, device=device
        )
        self.slots = self.cache13[: self.slot_elements].view(tokens, topk, self.hidden)
        self.workspace = marlin_make_workspace(device, max_blocks_per_sm=4)

    def scratch_bytes(self):
        tensors = (
            self.counts,
            self.hot_counts,
            self.hot_experts,
            self.local_ids,
            self.cold_ids,
            self.routes,
            self.all_ends,
            self.all_wave_routes,
            self.bank_storage,
            self.cache2,
            self.cache13,
            self.workspace,
        )
        return sum(t.numel() * t.element_size() for t in tensors)

    def _wave(self, first):
        index = first // self.wave_size
        self.ends = self.all_ends[index]
        self.wave_routes = self.all_wave_routes[index]

    def _gemm(self, activation, weights, output):
        self.deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            activation,
            weights,
            output,
            self.ends,
            compiled_dims="nk",
            use_psum_layout=True,
            expected_m_for_psum_layout=max(
                self.alignment,
                triton.cdiv(self.tokens * self.topk, self.layer.global_num_experts),
            ),
        )

    def _marlin(
        self, x, output, prefix, sorted_ids, expert_ids, num_post, scores, topk
    ):
        n = 2 * self.intermediate if prefix == "w13" else self.hidden
        k = self.hidden if prefix == "w13" else self.intermediate
        return moe_wna16_marlin_gemm(
            x,
            output,
            getattr(self.layer, prefix + "_weight"),
            None,
            getattr(self.layer, prefix + "_weight_scale"),
            getattr(self.layer, prefix + "_weight_scale_2"),
            None,
            None,
            None,
            self.workspace,
            sorted_ids,
            expert_ids,
            num_post,
            scores,
            moe_block_size=self.block_m,
            top_k=topk,
            mul_topk_weights=False,
            is_ep=False,
            b_q_type=scalar_types.float4_e2m1f,
            size_m=x.shape[0],
            size_n=n,
            size_k=k,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
            expert_ids_are_sorted=True,
            zero_inactive_output=False,
            has_inactive_prefix_count=True,
        )

    def __call__(self, x, scores, ids):
        if x.shape != (self.tokens, self.hidden) or x.dtype != torch.bfloat16:
            raise ValueError("Expected the allocated BF16 input shape")
        if ids.shape != self.local_ids.shape or scores.shape != ids.shape:
            raise ValueError("Expected fixed token/top-k shapes")
        if ids.dtype not in (torch.int32, torch.int64) or scores.dtype != torch.float32:
            raise ValueError("Expected integer IDs and FP32 scores")
        if not all(t.is_contiguous() for t in (x, scores, ids)):
            raise ValueError("Hopper prefill requires contiguous tensors")
        self.counts.zero_()
        kernels._count_routes[(triton.cdiv(ids.numel(), 256),)](
            ids,
            self.local_ids,
            self.routes,
            self.counts,
            self.tokens,
            self.topk,
            self.layer.local_expert_offset,
            self.layer.num_local_experts,
            256,
        )
        kernels._partition_counts[(1,)](
            self.counts,
            self.hot_counts,
            self.hot_experts,
            self.threshold,
            self.tokens,
            self.layer.num_local_experts,
            num_warps=1,
        )
        kernels._cold_ids[(triton.cdiv(ids.numel(), 256),)](
            self.local_ids, self.hot_counts, self.cold_ids, ids.numel(), 256
        )
        kernels._all_wave_routes[(self.num_waves, triton.cdiv(self.rows, 256))](
            self.routes,
            self.hot_counts,
            self.hot_experts,
            self.all_wave_routes,
            self.all_ends,
            self.tokens,
            self.rows,
            self.alignment,
            self.wave_size,
            256,
        )
        sorted_ids, expert_ids, num_post = moe_align_block_size(
            self.cold_ids,
            self.block_m,
            self.layer.num_local_experts,
            return_inactive_prefix_count=True,
        )


        self.cold_num_post = num_post

        route_count = self.tokens * self.topk
        cold_fc1 = self.cache13[: route_count * 2 * self.intermediate].view(
            route_count, 2 * self.intermediate
        )
        cold_activation = self.cache2[:route_count]
        self._marlin(
            x, cold_fc1, "w13", sorted_ids, expert_ids, num_post, scores, self.topk
        )
        silu_and_mul(
            cold_fc1, cold_activation, expert_ids=self.cold_ids.view(-1), expert_step=1
        )
        self._marlin(
            cold_activation,
            self.slots.view(-1, self.hidden),
            "w2",
            sorted_ids,
            expert_ids,
            num_post,
            scores,
            1,
        )



        suffix = self.cache13[self.slot_elements :]
        packed_input = self.cache2[: self.rows]
        fc1_output = suffix[: self.rows * 2 * self.intermediate].view(
            self.rows, 2 * self.intermediate
        )
        fc2_output = suffix[: self.rows * self.hidden].view(self.rows, self.hidden)
        first_bank = self.bank_storage.view(
            self.wave_size, 2 * self.intermediate, self.hidden
        )
        second_bank = self.bank_storage[
            : self.wave_size * self.hidden * self.intermediate
        ].view(self.wave_size, self.hidden, self.intermediate)
        for first in range(0, self.layer.num_local_experts, self.wave_size):
            self._wave(first)
            kernels._decode_wave_tiled[(self.decode_blocks,)](
                self.layer.w13_weight,
                self.layer.w13_weight_scale.view(torch.uint8),
                self.hot_experts,
                first_bank,
                first,
                self.wave_size,
                2 * self.intermediate,
                self.hidden,
                8192,
                enable_fp_fusion=False,
            )
            kernels._gather_wave[(self.pointwise_blocks,)](
                x,
                self.wave_routes,
                packed_input,
                self.ends,
                self.wave_size,
                self.alignment,
                self.hidden,
                self.topk,
                1024,
            )
            self._gemm(packed_input, first_bank, fc1_output)


            kernels._scale_silu_wave[(self.pointwise_blocks,)](
                fc1_output,
                self.wave_routes,
                self.local_ids,
                self.layer.w13_weight_scale_2,
                packed_input,
                self.ends,
                self.wave_size,
                self.alignment,
                self.intermediate,
                1024,
                enable_fp_fusion=False,
            )
            kernels._decode_wave_tiled[(self.decode_blocks,)](
                self.layer.w2_weight,
                self.layer.w2_weight_scale.view(torch.uint8),
                self.hot_experts,
                second_bank,
                first,
                self.wave_size,
                self.hidden,
                self.intermediate,
                8192,
                enable_fp_fusion=False,
            )
            self._gemm(packed_input, second_bank, fc2_output)
            kernels._scatter_fc2[(self.pointwise_blocks,)](
                fc2_output,
                self.wave_routes,
                self.local_ids,
                self.layer.w2_weight_scale_2,
                self.slots,
                self.ends,
                self.wave_size,
                self.alignment,
                self.hidden,
                1024,
                enable_fp_fusion=False,
            )
        return self.slots, self.local_ids


@lru_cache(maxsize=1)
def _deep_gemm_available():
    try:
        import deep_gemm
    except (ImportError, OSError, RuntimeError):
        return False
    return all(
        callable(getattr(deep_gemm, name, None))
        for name in (
            "m_grouped_bf16_gemm_nt_contiguous",
            "get_mk_alignment_for_contiguous_layout",
        )
    )


def hopper_prefill_expert_outputs(
    layer, hidden_states, topk_scores, topk_ids, *, threshold=256, minimum_tokens=8192
):
    """Return ``(expert_slots, local_ids)`` for eligible rank-local prefill.

    ``None`` requests the caller's existing fallback. Experts with more routes
    than tokens use Marlin, including repeated IDs within a token. The caller
    retains its existing norm, epsilon and exactly-once TP reduction.
    """
    if (
        not hidden_states.is_cuda
        or torch.version.cuda is None
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 2
        or hidden_states.shape[0] == 0
        or hidden_states.shape[0] < minimum_tokens

        or hidden_states.shape[0] * 8 * 2 * 4096 >= 2**31
        or hidden_states.shape[1] != 4096
        or topk_ids.shape != (hidden_states.shape[0], 8)
        or topk_scores.shape != topk_ids.shape
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or not topk_scores.is_floating_point()
        or topk_ids.device != hidden_states.device
        or topk_scores.device != hidden_states.device
        or getattr(layer, "num_local_experts", None) != 32
        or getattr(layer, "intermediate_size_per_partition", None) != 4096
        or getattr(getattr(layer, "quant_config", None), "group_size", None) != 16
        or torch.cuda.get_device_capability(hidden_states.device) != (9, 0)
        or threshold <= 0
        or not _deep_gemm_available()
    ):
        return None
    expected = {
        "w13_weight": (torch.int32, (32, 256, 16384)),
        "w2_weight": (torch.int32, (32, 256, 8192)),
        "w13_weight_scale": (torch.float8_e4m3fn, (32, 256, 8192)),
        "w2_weight_scale": (torch.float8_e4m3fn, (32, 256, 4096)),
    }
    for name, (dtype, shape) in expected.items():
        tensor = getattr(layer, name, None)
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != dtype
            or tensor.shape != shape
            or tensor.device != hidden_states.device
            or not tensor.is_contiguous()
        ):
            return None
    for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
        tensor = getattr(layer, name, None)
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.bfloat16
            or tensor.numel() != 32
            or tensor.device != hidden_states.device
            or not tensor.is_contiguous()
        ):
            return None
    offset = getattr(layer, "local_expert_offset", -1)
    if offset < 0 or offset + 32 > getattr(layer, "global_num_experts", 0):
        return None
    workspace = HopperPrefillWorkspace(
        layer, hidden_states.shape[0], 8, hidden_states.device, threshold
    )
    return workspace(
        hidden_states.contiguous(),
        topk_scores.float().contiguous(),
        topk_ids.contiguous(),
    )
