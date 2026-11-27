"""Fused local-expert mapping and Marlin MoE block-size alignment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

SMALL_MAP_ALIGN_MAX_NUMEL = 4096
SMALL_MAP_ALIGN_MAX_EXPERTS = 128


@cache_once
def _jit_map_align_module(dtype: torch.dtype, has_expert_map: bool) -> Module:
    args = make_cpp_args(dtype, has_expert_map, is_arch_support_pdl())
    map_args = make_cpp_args(dtype, is_arch_support_pdl())
    return load_jit(
        "moe_map_align",
        *args,
        cuda_files=["moe/map_align_block_size.cuh"],
        cuda_wrappers=[
            (
                "map_align_single_token",
                f"FusedMapAlignSingleTokenKernel<{args}>::run",
            ),
            (
                "map_align_small",
                f"FusedMapAlignSmallKernel<{args}>::run",
            ),
            (
                "map_topk_ids",
                f"MapTopkIdsKernel<{map_args}>::run",
            ),
        ],
        extra_cuda_cflags=["-O3"],
    )


_DUMMY_EXPERT_MAP_CACHE: dict[torch.device, torch.Tensor] = {}


def _dummy_expert_map(device: torch.device) -> torch.Tensor:
    cached = _DUMMY_EXPERT_MAP_CACHE.get(device)
    if cached is None:
        cached = torch.empty((0,), dtype=torch.int32, device=device)
        _DUMMY_EXPERT_MAP_CACHE[device] = cached
    return cached


def fused_map_and_align_block_size(
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    block_size: int,
    num_local_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map global ``topk_ids`` to local expert IDs and align into Marlin blocks.

    Returns ``(local_topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded)``,
    where ``num_tokens_post_padded`` is an int32 ``[padded_tokens, inactive_blocks]`` pair.
    """
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    num_tokens, topk = topk_ids.shape
    numel = num_tokens * topk
    device = topk_ids.device

    has_expert_map = expert_map is not None
    map_tensor = expert_map if expert_map is not None else _dummy_expert_map(device)
    if topk_ids.dtype not in (torch.int32, torch.int64):
        topk_ids = topk_ids.to(torch.int32)

    local_topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)

    if num_tokens == 1 and topk <= 32:
        sorted_ids = torch.empty((topk * block_size,), dtype=torch.int32, device=device)
        expert_ids = torch.empty((topk,), dtype=torch.int32, device=device)
        num_post = torch.empty((2,), dtype=torch.int32, device=device)
        _jit_map_align_module(topk_ids.dtype, has_expert_map).map_align_single_token(
            topk_ids, map_tensor, local_topk_ids, sorted_ids, expert_ids, num_post, block_size
        )
        return local_topk_ids, sorted_ids, expert_ids, num_post

    if (
        0 < numel <= SMALL_MAP_ALIGN_MAX_NUMEL
        and 1 <= num_local_experts <= SMALL_MAP_ALIGN_MAX_EXPERTS
    ):
        if numel < num_local_experts + 1:
            max_num_tokens_padded = numel * block_size
        else:
            max_num_tokens_padded = numel + (num_local_experts + 1) * (block_size - 1)
        max_num_tokens_padded = (max_num_tokens_padded + 3) // 4 * 4
        max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size

        sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device=device)
        expert_ids = torch.empty((max_num_m_blocks,), dtype=torch.int32, device=device)
        num_post = torch.empty((2,), dtype=torch.int32, device=device)
        _jit_map_align_module(topk_ids.dtype, has_expert_map).map_align_small(
            topk_ids,
            map_tensor,
            local_topk_ids,
            sorted_ids,
            expert_ids,
            num_post,
            num_local_experts,
            block_size,
            max_num_tokens_padded,
        )
        return local_topk_ids, sorted_ids, expert_ids, num_post

    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    if has_expert_map:
        _jit_map_align_module(topk_ids.dtype, True).map_topk_ids(
            topk_ids, expert_map, local_topk_ids
        )
    else:
        local_topk_ids.copy_(topk_ids)

    sorted_ids, expert_ids, num_post = moe_align_block_size(
        local_topk_ids,
        block_size,
        num_local_experts,
        return_inactive_prefix_count=True,
    )
    return local_topk_ids, sorted_ids, expert_ids, num_post
