from __future__ import annotations

import weakref
from typing import Optional

import msgspec
import torch
from torch import nn

from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.moe.moe_wna16_wgmma import (
    SUPPORTED_BLOCK_SIZES,
    can_use_moe_wna16_wgmma,
    moe_wna16_wgmma_block_size,
    moe_wna16_wgmma_build,
    moe_wna16_wgmma_fuses_silu,
    moe_wna16_wgmma_gemm,
    moe_wna16_wgmma_prepare_weights,
    moe_wna16_wgmma_silu_build,
    routed_rows_per_expert,
)
from sglang.srt.configs.load_config import LoadFormat
from sglang.srt.runtime_context import get_exec, get_model, get_platform
from sglang.srt.utils import print_info_once

_PLACED_AT_LOAD_FORMATS = frozenset(
    {
        LoadFormat.AUTO,
        LoadFormat.SAFETENSORS,
        LoadFormat.PT,
        LoadFormat.FASTSAFETENSORS,
        LoadFormat.NPCACHE,
        LoadFormat.DUMMY,
    }
)

_MARLIN_BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)


def places_weights_at_load(load_format: LoadFormat) -> bool:
    return load_format in _PLACED_AT_LOAD_FORMATS


def marlin_moe_block_size(num_tokens: int, top_k: int, num_experts: int) -> int:
    rows = routed_rows_per_expert(num_tokens, top_k, num_experts)
    for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES:
        if rows / block_size_m < 0.9:
            return block_size_m
    return _MARLIN_BLOCK_SIZE_M_CANDIDATES[-1]


class MoeWgmmaShape(msgspec.Struct, frozen=True):
    num_local_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    local_share: float


class WgmmaPlacement(msgspec.Struct, frozen=True):
    weights: tuple[weakref.ref, ...]

    def holds(self, weight: torch.Tensor) -> bool:
        return any(ref() is weight for ref in self.weights)


class MuseSparkMoeWgmmaKernel:
    def __init__(self, shape: MoeWgmmaShape) -> None:
        self.shape = shape

    @classmethod
    def select(cls, module: nn.Module) -> Optional[MuseSparkMoeWgmmaKernel]:
        if not cls.eligible(module):
            return None
        print_info_once("Using moe_wna16_wgmma for MuseSpark1xFp4Experts")
        return cls(
            MoeWgmmaShape(
                module.num_local_experts,
                module.top_k,
                module.hidden_size,
                module.intermediate_size_per_partition,
                module.num_local_experts / module.global_num_experts,
            )
        )

    @classmethod
    def eligible(cls, module: nn.Module) -> bool:
        return (
            get_platform().is_sm90
            and not get_exec().deterministic.enable_deterministic_inference
            and places_weights_at_load(get_model().load_format)
            and module._expert_map is not None
            and module.use_marlin
            and module.params_dtype == torch.bfloat16
            and _marlin_calls_served(module)
        )

    def block_size(self, num_tokens: int) -> int:
        return moe_wna16_wgmma_block_size(
            num_tokens,
            self.shape.top_k,
            self.shape.num_local_experts,
            self.shape.local_share,
            marlin_moe_block_size(
                num_tokens, self.shape.top_k, self.shape.num_local_experts
            ),
        )

    def _fuses_silu(self, block: int) -> bool:
        return moe_wna16_wgmma_fuses_silu(block, 2 * self.shape.intermediate_size)

    def forward(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        local_topk_ids: torch.Tensor,
        routing: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        block: int,
        spare: Optional[torch.cuda.Stream] = None,
    ) -> torch.Tensor:
        from sglang.kernels.ops.activation.activation import silu_and_mul

        num_tokens, size_k = hidden_states.shape
        top_k = local_topk_ids.shape[1]
        slots, size_n = num_tokens * top_k, self.shape.intermediate_size
        like = dict(device=hidden_states.device, dtype=hidden_states.dtype)
        cache2 = torch.empty((slots, size_n), **like)
        cache13 = torch.empty((slots * max(2 * size_n, size_k),), **like)
        sorted_token_ids, expert_ids, num_tokens_post_padded = routing
        common = dict(
            sorted_token_ids=sorted_token_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            moe_block_size=block,
        )
        share = dict(
            local_share=self.shape.local_share,
            num_experts=self.shape.num_local_experts,
        )
        fused = self._fuses_silu(block)
        cache1 = None if fused else cache13[: slots * 2 * size_n].view(-1, 2 * size_n)
        gemm1 = dict(
            a=hidden_states,
            c_or_none=cache2 if fused else cache1,
            b_q_weight=layer.w13_weight,
            b_scales=layer.w13_weight_scale,
            global_scale=layer.w13_weight_scale_2,
            top_k=top_k,
            size_m=num_tokens,
            size_n=2 * size_n,
            silu=fused,
            **common,
            **share,
        )

        def g1(ids):
            moe_wna16_wgmma_gemm(**gemm1, expert_ids=ids)

        if spare is None:
            g1(expert_ids)
        else:
            slot, main = self.shape.num_local_experts, torch.cuda.current_stream()
            spare.wait_stream(main)
            with torch.cuda.stream(spare):
                g1(expert_ids.masked_fill(expert_ids != slot, -1))
            g1(expert_ids.masked_fill(expert_ids == slot, -1))
            main.wait_stream(spare)
        if not fused:
            silu_and_mul(
                cache1, cache2, expert_ids=local_topk_ids.view(-1), expert_step=1
            )
        return moe_wna16_wgmma_gemm(
            a=cache2,
            c_or_none=cache13[: slots * size_k].view(-1, size_k),
            b_q_weight=layer.w2_weight,
            b_scales=layer.w2_weight_scale,
            global_scale=layer.w2_weight_scale_2,
            top_k=1,
            size_m=slots,
            size_n=size_k,
            expert_ids=expert_ids,
            **common,
            **share,
        )

    @staticmethod
    def place_weights(layer: nn.Module) -> None:
        weights = (layer.w13_weight, layer.w2_weight)
        placed = layer.wgmma_placement
        if placed is not None and any(map(placed.holds, weights)):
            raise RuntimeError("moe_wna16_wgmma: the expert words are placed already")
        for w in weights:
            moe_wna16_wgmma_prepare_weights(w.data)
        layer.wgmma_placement = WgmmaPlacement(tuple(map(weakref.ref, weights)))

    def build(self) -> None:
        _build_once(self.shape)

    def _compile_all(self) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        shapes = (
            (2 * self.shape.intermediate_size, self.shape.hidden_size),
            (self.shape.hidden_size, self.shape.intermediate_size),
        )
        for block in SUPPORTED_BLOCK_SIZES:
            for size_n, size_k in shapes:
                moe_wna16_wgmma_build(
                    block,
                    self.shape.top_k,
                    self.shape.num_local_experts,
                    size_n,
                    size_k,
                    device,
                    self.shape.local_share,
                )
            if self._fuses_silu(block):
                moe_wna16_wgmma_silu_build(block)


@cache_once
def _build_once(shape: MoeWgmmaShape) -> None:
    MuseSparkMoeWgmmaKernel(shape)._compile_all()


def _marlin_calls_served(module: nn.Module) -> bool:
    inter, hidden = module.intermediate_size_per_partition, module.hidden_size
    return all(
        can_use_moe_wna16_wgmma(module.params_dtype, size_n, size_k, block)
        for size_n, size_k in ((2 * inter, hidden), (hidden, inter))
        for block in SUPPORTED_BLOCK_SIZES
    )
