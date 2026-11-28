"""Routed NVFP4 W4A16 experts on the routed-experts repack of the weights."""

from __future__ import annotations

import msgspec
import torch

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.spec import CapabilityRequirement, KernelBackend


class RepackedNvFp4ExpertWeights(msgspec.Struct, frozen=True):
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w13_global_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    w2_global_scale: torch.Tensor


def _gemm1_rows(weights: RepackedNvFp4ExpertWeights) -> int:
    return 16 * weights.w13.shape[1]


_MAX_ROWS_PER_EXPERT_ROUTED_KERNEL = 32
_MIN_ROWS_PER_EXPERT_FIXED_WIDTH = 96
_MIN_ROWS_PER_EXPERT_WIDE_TILE = 512


class NvFp4W4A16MoeExperts(BaseFusedOp):
    op = "moe.nvfp4_w4a16_experts"
    priority = (KernelBackend.JIT,)
    capabilities = {
        KernelBackend.JIT: {CapabilityRequirement.cuda(min_sm=(9, 0), max_sm=(9, 0))}
    }

    def __init__(self, *, num_local_experts: int, global_num_experts: int) -> None:
        super().__init__()
        self._num_local_experts = num_local_experts
        self._global_num_experts = global_num_experts
        if self.auto_selected_backend() is KernelBackend.JIT:
            from sglang.kernels.ops.moe.nvfp4_w4a16_moe_jit import (
                prebuild_nvfp4_moe_modules,
            )

            prebuild_nvfp4_moe_modules()

    def eligible(
        self,
        hidden_states: torch.Tensor,
        local_topk_ids: torch.Tensor,
        weights: RepackedNvFp4ExpertWeights,
    ) -> bool:
        return self.backend_eligible(
            KernelBackend.JIT, hidden_states, local_topk_ids, weights
        )

    def backend_eligible(
        self,
        backend: KernelBackend,
        hidden_states: torch.Tensor,
        local_topk_ids: torch.Tensor,
        weights: RepackedNvFp4ExpertWeights,
    ) -> bool:
        if not super().backend_eligible(
            backend, hidden_states, local_topk_ids, weights
        ):
            return False
        if backend is not KernelBackend.JIT:
            return True
        from sglang.kernels.ops.moe.nvfp4_w4a16_moe_jit import SLAB_ROWS, STAGE_K

        rows_per_expert = (
            hidden_states.shape[0] * local_topk_ids.shape[1] / self._global_num_experts
        )
        hidden_size = hidden_states.shape[1]
        gemm1_n = _gemm1_rows(weights)
        k_step = 2 * STAGE_K
        return (
            rows_per_expert > _MAX_ROWS_PER_EXPERT_ROUTED_KERNEL
            and hidden_states.dtype == torch.bfloat16
            and hidden_size % SLAB_ROWS == 0
            and hidden_size % k_step == 0
            and gemm1_n % SLAB_ROWS == 0
            and (gemm1_n // 2) % k_step == 0
            and weights.w13_global_scale.dtype == torch.float32
        )

    def forward_jit(
        self,
        hidden_states: torch.Tensor,
        local_topk_ids: torch.Tensor,
        weights: RepackedNvFp4ExpertWeights,
    ) -> torch.Tensor:
        from sglang.kernels.ops.moe.nvfp4_w4a16_moe_jit import (
            BLOCK_TOKENS,
            WIDE_BLOCK_TOKENS,
            nvfp4_moe_gather,
            nvfp4_moe_gemm,
            split_k_workspace,
        )
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

        if hidden_states.stride(-1) != 1 or hidden_states.stride(0) % 8:
            hidden_states = hidden_states.contiguous()
        num_tokens, hidden_size = hidden_states.shape
        top_k = local_topk_ids.shape[1]
        num_routes = num_tokens * top_k
        intermediate = _gemm1_rows(weights) // 2
        rows_per_expert = num_routes / self._global_num_experts
        variable_width = rows_per_expert < _MIN_ROWS_PER_EXPERT_FIXED_WIDTH
        tile = (
            WIDE_BLOCK_TOKENS
            if rows_per_expert >= _MIN_ROWS_PER_EXPERT_WIDE_TILE
            else BLOCK_TOKENS
        )
        sorted_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            local_topk_ids, tile, self._num_local_experts, ignore_invalid_expert=True
        )
        padded = sorted_ids.shape[0]
        rows = hidden_states.new_empty(padded * hidden_size)
        x_sorted = rows.view(padded, hidden_size)
        route_out = rows[: num_routes * hidden_size].view(num_routes, hidden_size)
        activated = hidden_states.new_empty(padded, intermediate)
        partials, counters = split_k_workspace(hidden_states.device)
        nvfp4_moe_gather(
            hidden_states, sorted_ids, num_tokens_post_padded, x_sorted, top_k
        )
        nvfp4_moe_gemm(
            x_sorted,
            weights.w13,
            weights.w13_scale,
            weights.w13_global_scale,
            sorted_ids,
            expert_ids,
            num_tokens_post_padded,
            activated,
            partials,
            counters,
            route_layout=False,
            swiglu=True,
            variable_width=variable_width,
            num_routes=num_routes,
            tile=tile,
        )
        nvfp4_moe_gemm(
            activated,
            weights.w2,
            weights.w2_scale,
            weights.w2_global_scale,
            sorted_ids,
            expert_ids,
            num_tokens_post_padded,
            route_out,
            partials,
            counters,
            route_layout=True,
            swiglu=False,
            variable_width=variable_width,
            num_routes=num_routes,
            tile=tile,
        )
        return route_out.view(num_tokens, top_k, hidden_size)

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        local_topk_ids: torch.Tensor,
        weights: RepackedNvFp4ExpertWeights,
    ) -> torch.Tensor:
        raise NotImplementedError("NVFP4 W4A16 experts have no native path")
