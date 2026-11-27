"""CUDA JIT tiered moe_align_block_size: block sizes follow each expert's load."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

AlignedRoutes = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]

# Match AlignTieredKernel::kSharedInts and kMaxTiers in align_tiered.cuh.
_SHARED_INTS = 48 * 1024 // 4 - 16
_MAX_TIERS = 3


def moe_align_tiered_max_tokens(num_experts: int) -> int:
    """Largest batch whose per-expert token masks fit the kernel's shared memory."""
    return (_SHARED_INTS // num_experts - 5) // 2 * 32


@cache_once
def _jit_align_tiered_module() -> Module:
    return load_jit(
        "moe_align_tiered",
        cuda_files=["moe/align_tiered.cuh"],
        cuda_wrappers=[("run", "AlignTieredKernel::run")],
    )


def moe_align_tiered(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_sizes: Tuple[int, ...],
    expert_offset: int = 0,
    with_lower_ids: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """Align routes into one tier per block size (up to three powers of two,
    ascending).
    """
    device = topk_ids.device
    max_blocks = [topk_ids.numel() // size + num_experts for size in block_sizes]
    rows = [blocks * size for blocks, size in zip(max_blocks, block_sizes)]
    sorted_ids = torch.empty(sum(rows), dtype=torch.int32, device=device)
    expert_ids = torch.empty(sum(max_blocks), dtype=torch.int32, device=device)
    num_post = torch.empty((len(block_sizes), 2), dtype=torch.int32, device=device)
    local_ids = torch.empty_like(topk_ids)
    lower_ids = (
        torch.empty_like(topk_ids) if with_lower_ids else topk_ids.new_empty((0, 0))
    )
    assert 1 <= len(block_sizes) <= _MAX_TIERS
    _jit_align_tiered_module().run(
        topk_ids,
        num_experts,
        expert_offset,
        *block_sizes,
        *(0,) * (_MAX_TIERS - len(block_sizes)),
        local_ids,
        lower_ids,
        sorted_ids,
        expert_ids,
        num_post,
    )
    tiers = tuple(
        zip(sorted_ids.split(rows), expert_ids.split(max_blocks), num_post.unbind(0))
    )
    return (local_ids, tiers, lower_ids) if with_lower_ids else (local_ids, tiers)
