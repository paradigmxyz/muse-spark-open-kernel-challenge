"""One-launch MoE block alignment for expert-parallel Marlin and Humming."""

from typing import Tuple

import torch
import triton
import triton.language as tl

# The [experts, routes] tile lives in registers;
# on sm90 it spills past 1024 routes at 32 local experts.
MAX_ROUTES = 1024


@triton.jit(do_not_specialize=["num_routes"])
def _moe_align_ep_local_kernel(
    topk_ids_ptr,
    expert_map_ptr,
    local_ids_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_post_pad_ptr,
    num_routes,
    num_global_experts,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    R_PAD: tl.constexpr,
    B: tl.constexpr,
    B_PAD: tl.constexpr,
    NB_PAD: tl.constexpr,
):
    r = tl.arange(0, R_PAD)
    valid = r < num_routes
    g = tl.load(topk_ids_ptr + r, mask=valid, other=-1)
    in_range = valid & (g >= 0) & (g < num_global_experts)
    local = tl.load(expert_map_ptr + g, mask=in_range, other=-1).to(tl.int32)
    local = tl.where((local >= 0) & (local < E), local, -1)
    tl.store(local_ids_ptr + r, local, mask=valid)

    ex = tl.arange(0, E_PAD)
    hit = (local[None, :] == ex[:, None]).to(tl.int32)
    count = tl.sum(hit, axis=1)
    padded = (count + (B - 1)) // B * B
    end = tl.cumsum(padded, axis=0)
    start = end - padded
    rank = tl.cumsum(hit, axis=1) - hit + start[:, None]
    # A route hits at most one expert row, so its column sum is its slot in sorted_ids.
    tl.store(sorted_ids_ptr + tl.sum(hit * rank, axis=0), r, mask=local >= 0)

    lane = tl.arange(0, B_PAD)
    pad = (start + count)[:, None] + lane[None, :]
    pad_mask = (lane[None, :] < B) & (pad < end[:, None])
    tl.store(
        sorted_ids_ptr + pad,
        tl.zeros([E_PAD, B_PAD], dtype=tl.int32) + num_routes,
        mask=pad_mask,
    )

    total = tl.sum(padded, axis=0)
    b = tl.arange(0, NB_PAD)
    # Block b belongs to the first expert whose blocks end after b;
    # empty experts end where the previous one does.
    block_expert = tl.sum(((end // B)[None, :] <= b[:, None]).to(tl.int32), axis=1)
    tl.store(expert_ids_ptr + b, block_expert, mask=b * B < total)
    tl.store(num_post_pad_ptr, total)


def moe_align_ep_local(
    *,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    num_local_experts: int,
    block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align this rank's top-k routes into Marlin blocks in one launch.

    topk_ids is [num_tokens, top_k] int32 or int64 global expert ids, and
    expert_map is [num_global_experts] int32, global id to local id or -1.
    Returns int32 tensors (local_ids, sorted_token_ids, expert_ids,
    num_tokens_post_padded): local_ids has topk_ids' shape and holds each
    route's local expert or -1; sorted_token_ids groups route indices by local
    expert, each expert padded to a multiple of block_size with the sentinel
    topk_ids.numel(); expert_ids holds one local expert per block; and
    num_tokens_post_padded is the [1] padded total.

    Two deviations from moe_align_block_size: routes whose global id is outside
    [0, num_global_experts) or whose local id is outside [0, num_local_experts)
    are dropped instead of sorted into blocks of expert -1, and sorted_token_ids
    and expert_ids are left unwritten past the padded total, which neither
    Marlin nor Humming's indexed GEMM reads.
    """
    numel = topk_ids.numel()
    num_global_experts = expert_map.numel()
    if numel > MAX_ROUTES:
        raise ValueError(
            f"moe_align_ep_local handles at most {MAX_ROUTES} routes, got {numel}"
        )
    # Same buffer sizes as moe_align_block_size over the global experts;
    # Marlin sizes its workspace check and fp32 reduce buffer from sorted_ids.size(0).
    if numel < num_global_experts + 1:
        max_padded = numel * block_size
    else:
        max_padded = numel + (num_global_experts + 1) * (block_size - 1)
    max_padded = (max_padded + 3) // 4 * 4
    # Every block holds a route, and each expert adds at most one partial block.
    num_blocks_bound = min(numel, triton.cdiv(numel, block_size) + num_local_experts)
    device = topk_ids.device
    local_ids = torch.empty(topk_ids.shape, dtype=torch.int32, device=device)
    sorted_ids = torch.empty((max_padded,), dtype=torch.int32, device=device)
    expert_ids = torch.empty(
        (triton.cdiv(max_padded, block_size),), dtype=torch.int32, device=device
    )
    num_post_pad = torch.empty((1,), dtype=torch.int32, device=device)
    r_pad = max(triton.next_power_of_2(numel), 16)
    _moe_align_ep_local_kernel[(1,)](
        topk_ids.contiguous(),
        expert_map,
        local_ids,
        sorted_ids,
        expert_ids,
        num_post_pad,
        numel,
        num_global_experts,
        E=num_local_experts,
        E_PAD=triton.next_power_of_2(num_local_experts),
        R_PAD=r_pad,
        B=block_size,
        B_PAD=triton.next_power_of_2(block_size),
        NB_PAD=triton.next_power_of_2(max(num_blocks_bound, 2)),
        # Arbitrary threshold; 8 warps keep the 1024-route tile spill-free on sm90.
        num_warps=8 if r_pad >= 512 else 4,
    )
    return local_ids, sorted_ids, expert_ids, num_post_pad


__all__ = ["MAX_ROUTES", "moe_align_ep_local"]
