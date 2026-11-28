from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_moe_align_module(
    dtype: torch.dtype,
    write_inactive_prefix_count: bool = False,
    map_invalid_experts_to_sentinel: bool = False,
    pad_expert_ids: bool = False,
    rank_inactive_routes: bool = True,
) -> Module:
    if map_invalid_experts_to_sentinel and dtype not in (torch.int32, torch.int64):
        raise ValueError("Checked alignment requires int32 or int64 expert IDs")
    if map_invalid_experts_to_sentinel and not rank_inactive_routes:
        raise ValueError("Checked alignment ranks every route")
    args = make_cpp_args(
        dtype,
        write_inactive_prefix_count,
        map_invalid_experts_to_sentinel,
        pad_expert_ids,
        rank_inactive_routes,
    )
    return load_jit(
        "moe_align_block_size",
        *args,
        cuda_files=["moe/moe_align_kernel.cu"],
        cuda_wrappers=[
            ("moe_align_block_size", f"MoeAlignBlockSizeKernel<{args}>::run"),
        ],
    )


def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    cumsum_buffer: torch.Tensor,
    pad_sorted_token_ids: bool = False,
    *,
    write_inactive_prefix_count: bool = False,
    map_invalid_experts_to_sentinel: bool = False,
    pad_expert_ids: bool = False,
    rank_inactive_routes: bool = True,
) -> None:
    """Align +1-offset buckets, optionally publishing a padded-token/block pair.

    ``write_inactive_prefix_count`` requires an aligned int32[2] count output.
    ``pad_expert_ids`` fills unused expert-map capacity with -1.
    ``rank_inactive_routes=False`` leaves the slots of the inactive (-1)
    bucket as they are (padding with ``pad_sorted_token_ids``) on the
    two-kernel path: for consumers that skip that bucket's blocks.
    IDs must be in ``[-1, num_experts - 2]`` unless
    ``map_invalid_experts_to_sentinel`` maps other signed IDs into bucket zero.
    """
    module = _jit_moe_align_module(
        topk_ids.dtype,
        write_inactive_prefix_count,
        map_invalid_experts_to_sentinel,
        pad_expert_ids,
        rank_inactive_routes,
    )
    module.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        pad_sorted_token_ids,
    )
