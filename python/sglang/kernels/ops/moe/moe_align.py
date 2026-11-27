from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SORT_BLOCK_SLOTS, _MAX_SORT_BLOCKS, _MAX_STABLE_BUCKETS = 2048, 128, 1024


class StableSortRange(NamedTuple):
    min_dropped_slots: int


STABLE_SORT_RANGES = {(9, 0): StableSortRange(min_dropped_slots=12288)}


@cache_once
def _arch(device: torch.device) -> Optional[tuple[int, int]]:
    if device.type != "cuda" or torch.version.hip:
        return None
    return torch.cuda.get_device_capability(device)


def stable_sort_blocks(numel, num_buckets, checked, ep_size, arch) -> int:
    edge = STABLE_SORT_RANGES.get(arch)
    if edge is None or checked or num_buckets > _MAX_STABLE_BUCKETS:
        return 0
    if numel * (ep_size - 1) < edge.min_dropped_slots * ep_size:
        return 0
    return min(_MAX_SORT_BLOCKS, -(-numel // _SORT_BLOCK_SLOTS))


@cache_once
def _jit_moe_align_module(
    dtype: torch.dtype,
    write_inactive_prefix_count: bool = False,
    map_invalid_experts_to_sentinel: bool = False,
    pad_expert_ids: bool = False,
) -> Module:
    if map_invalid_experts_to_sentinel and dtype not in (torch.int32, torch.int64):
        raise ValueError("Checked alignment requires int32 or int64 expert IDs")
    args = make_cpp_args(
        dtype,
        write_inactive_prefix_count,
        map_invalid_experts_to_sentinel,
        pad_expert_ids,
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
    ep_size: int = 1,
    foreign_last: bool = False,
) -> None:
    """Align +1-offset buckets, optionally publishing a padded-token/block pair.

    ``write_inactive_prefix_count`` requires an aligned int32[2] count output.
    ``pad_expert_ids`` fills unused expert-map capacity with -1.
    IDs must be in ``[-1, num_experts - 2]`` unless
    ``map_invalid_experts_to_sentinel`` maps other signed IDs into bucket zero.
    """
    module = _jit_moe_align_module(
        topk_ids.dtype,
        write_inactive_prefix_count,
        map_invalid_experts_to_sentinel,
        pad_expert_ids,
    )
    sort_blocks = stable_sort_blocks(
        topk_ids.numel(),
        num_experts,
        map_invalid_experts_to_sentinel,
        ep_size,
        _arch(topk_ids.device),
    )
    if sort_blocks:
        block_counts = torch.empty(
            (sort_blocks, num_experts), dtype=torch.int32, device=topk_ids.device
        )
    else:
        block_counts = cumsum_buffer[:0].view(0, num_experts)
    module.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        pad_sorted_token_ids,
        block_counts,
        foreign_last,
    )
