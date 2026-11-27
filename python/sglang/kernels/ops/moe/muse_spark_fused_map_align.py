"""Fuse EP mapping and alignment for at most 128 routed slots.

The fast path requires 32 local experts and map values in [-1, 31]. Nonnegative input
indices must be valid indices into expert_map. Negative IDs remain dropped. The output keeps the invalid-expert bucket, ordered before expert 0.
Within each bucket, token-slot indices appear in ascending order. The stock
atomic alignment path permits a different order within the same bucket.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_map_align_kernel(
    global_ids_ptr,
    expert_map_ptr,
    local_ids_ptr,
    sorted_ids_ptr,
    block_experts_ptr,
    padded_count_ptr,
    MAP_SIZE: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_CAPACITY: tl.constexpr,
    NP: tl.constexpr,
    N_FILL: tl.constexpr,
    N_BLOCK_FILL: tl.constexpr,
    BLOCKS_PER_BUCKET: tl.constexpr,
):
    slot = tl.arange(0, NP)
    valid_slot = slot < SLOTS
    global_id = tl.load(global_ids_ptr + slot, valid_slot, other=0).to(tl.int32)
    map_index = tl.maximum(global_id, 0)
    local_id = tl.load(expert_map_ptr + map_index, valid_slot, other=-2).to(tl.int32)
    local_id = tl.where(global_id < 0, -1, local_id)
    tl.store(local_ids_ptr + slot, local_id, valid_slot)

    # Bucket 0 retains nonlocal slots. Buckets 1..32 represent local experts.
    bucket = tl.arange(0, 64)
    member = (
        (bucket[:, None] == local_id[None, :] + 1)
        & (bucket[:, None] < 33)
        & valid_slot[None, :]
    )
    counts = tl.sum(member.to(tl.int32), axis=1)
    padded = tl.cdiv(counts, BLOCK_SIZE) * BLOCK_SIZE
    ends = tl.cumsum(padded, axis=0)
    starts = ends - padded
    total = tl.sum(padded, axis=0)
    tl.store(padded_count_ptr, total)

    # Initialize all padding. A barrier orders fills before cross-warp scatter.
    fill = tl.arange(0, N_FILL)
    tl.store(sorted_ids_ptr + fill, SLOTS, fill < CAPACITY)
    block_fill = tl.arange(0, N_BLOCK_FILL)
    tl.store(block_experts_ptr + block_fill, -1, block_fill < BLOCK_CAPACITY)
    tl.debug_barrier()

    ranks = tl.cumsum(member.to(tl.int32), axis=1) - 1
    destinations = starts[:, None] + ranks
    tl.store(sorted_ids_ptr + destinations, slot[None, :], member)

    bucket_block = tl.arange(0, BLOCKS_PER_BUCKET)
    block_destination = starts[:, None] // BLOCK_SIZE + bucket_block[None, :]
    tl.store(
        block_experts_ptr + block_destination,
        bucket[:, None] - 1,
        bucket_block[None, :] < padded[:, None] // BLOCK_SIZE,
    )


def supports_fused_map_align(
    global_topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    block_size: int,
    num_experts: int,
    num_local_experts: int = 32,
    ignore_invalid_expert: bool = False,
) -> bool:
    """Check metadata only. The caller guarantees valid map indices and values."""
    return (
        not ignore_invalid_expert
        and expert_map is not None
        and global_topk_ids.is_cuda
        and expert_map.device == global_topk_ids.device
        and global_topk_ids.ndim == 2
        and 1 <= global_topk_ids.shape[0] <= 16
        and global_topk_ids.shape[1] == 8
        and global_topk_ids.dtype in (torch.int32, torch.int64)
        and global_topk_ids.is_contiguous()
        and expert_map.ndim == 1
        and expert_map.dtype == torch.int32
        and expert_map.is_contiguous()
        and expert_map.numel() >= num_local_experts
        and num_local_experts == 32
        and num_experts >= num_local_experts
        and block_size in (8, 16, 32, 48, 64)
    )


def stock_map_align(
    global_topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    block_size: int,
    num_experts: int,
    ignore_invalid_expert: bool = False,
):
    """Use the original SGLang mapping and alignment outside the fast path."""
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    from sglang.srt.layers.moe.token_dispatcher.standard import (
        _map_topk_ids_to_local_experts,
    )

    local_ids = global_topk_ids.to(torch.int32)
    if expert_map is not None:
        local_ids = _map_topk_ids_to_local_experts(local_ids, expert_map)
    local_ids = local_ids.contiguous()
    return (local_ids,) + moe_align_block_size(
        local_ids, block_size, num_experts, ignore_invalid_expert
    )


def fused_map_align(
    global_topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    block_size: int,
    num_experts: int = 256,
    num_local_experts: int = 32,
    ignore_invalid_expert: bool = False,
):
    """Return local_ids, sorted_ids, block_experts, and padded_count."""
    if not supports_fused_map_align(
        global_topk_ids, expert_map, block_size, num_experts,
        num_local_experts, ignore_invalid_expert,
    ):
        return stock_map_align(
            global_topk_ids, expert_map, block_size,
            num_experts, ignore_invalid_expert,
        )
    slots = global_topk_ids.numel()
    if slots < num_experts + 1:
        capacity = slots * block_size
    else:
        capacity = slots + (num_experts + 1) * (block_size - 1)
    capacity = triton.cdiv(capacity, 4) * 4
    block_capacity = triton.cdiv(capacity, block_size)
    local_ids = torch.empty_like(global_topk_ids, dtype=torch.int32)
    sorted_ids = torch.empty(capacity, dtype=torch.int32, device=global_topk_ids.device)
    block_experts = torch.empty(
        block_capacity, dtype=torch.int32, device=global_topk_ids.device
    )
    padded_count = torch.empty(1, dtype=torch.int32, device=global_topk_ids.device)
    _fused_map_align_kernel[(1,)](
        global_topk_ids, expert_map, local_ids, sorted_ids, block_experts, padded_count,
        MAP_SIZE=expert_map.numel(), SLOTS=slots, BLOCK_SIZE=block_size,
        CAPACITY=capacity, BLOCK_CAPACITY=block_capacity,
        NP=triton.next_power_of_2(slots),
        N_FILL=triton.next_power_of_2(capacity),
        N_BLOCK_FILL=triton.next_power_of_2(block_capacity),
        BLOCKS_PER_BUCKET=triton.next_power_of_2(triton.cdiv(slots, block_size)),
        num_warps=8 if slots > 64 else 4,
    )
    return local_ids, sorted_ids, block_experts, padded_count
