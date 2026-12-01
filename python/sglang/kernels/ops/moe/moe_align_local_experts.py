"""CUDA JIT moe_align_block_size for one expert-parallel rank's local experts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_align_local_experts_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "moe_align_local_experts",
        *args,
        cuda_files=["moe/align_local_experts.cuh"],
        cuda_wrappers=[("run", f"AlignLocalExpertsKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def moe_align_local_experts(
    topk_ids: torch.Tensor,
    block_size: int,
    *,
    expert_offset: int,
    num_local_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """moe_align_block_size of the local routes (others -> -1 in ``local_topk_ids``): returns
    ``(local_topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded)``, the last int32
    ``[padded_tokens, 0]``; pad ``topk_ids.numel()``, routes ascending per expert."""
    topk_ids = topk_ids.contiguous()
    device = topk_ids.device
    capacity = topk_ids.numel() + num_local_experts * (block_size - 1)
    local_topk_ids = torch.empty_like(topk_ids)
    sorted_ids = torch.empty((capacity,), dtype=torch.int32, device=device)
    expert_ids = torch.empty(
        (capacity // block_size,), dtype=torch.int32, device=device
    )
    num_post = torch.empty((2,), dtype=torch.int32, device=device)
    _jit_align_local_experts_module().run(
        topk_ids,
        local_topk_ids,
        sorted_ids,
        expert_ids,
        num_post,
        expert_offset,
        num_local_experts,
        block_size,
    )
    return local_topk_ids, sorted_ids, expert_ids, num_post
