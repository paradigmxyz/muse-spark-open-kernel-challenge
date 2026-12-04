"""One-launch expert-parallel routing for the Muse Spark NVFP4 Marlin MoE.

Under EP the Marlin path used to run an expert-map gather, a where, ``moe_align_block_size`` over
all global experts (non-local blocks marked -1, scanned by every Marlin CTA) and a workspace
memset before the GEMMs. ``muse_spark_marlin_ep_route`` produces, in one launch, the tables of
Marlin's *sorted, non-EP* specialization over the local experts only:

* ``slot_expert_ids`` [tokens, top_k] int32: local expert id, or -1 for routes owned by other ranks
  (consumed by ``silu_and_mul`` and the post-expert finalize, as before);
* one or two launch groups ``(block_size_m, sorted_token_ids, expert_ids, num_tokens_post_padded)``:
  route ids grouped by ascending local expert, each expert padded to the group's block size with
  ``tokens * top_k`` (Marlin's padding sentinel), the local expert per block (no inactive blocks)
  and ``[padded routes, 0 inactive-prefix blocks]``.

With ``large_block_size_m``, experts with more than ``block_size_m`` routes go to a second group
tiled at ``large_block_size_m``: Marlin's small-M tiles are bound by per-block work rather than by
weight traffic, so one 32-row block of an expert costs much less than two 16-row blocks. Every
route belongs to exactly one group, so the groups' GEMMs write disjoint rows.

Routes of other ranks never reach the GEMMs; their output rows stay undefined and are skipped
through ``slot_expert_ids == -1``.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

# The histogram is held as [num_local_experts, next_pow2(routes)] in registers.
MAX_ROUTES = 4096


@triton.jit
def _muse_spark_marlin_ep_route_kernel(
    ids_ptr,
    slot_ptr,
    sorted_ptr,
    block_expert_ptr,
    num_padded_ptr,
    large_sorted_ptr,
    large_block_expert_ptr,
    large_num_padded_ptr,
    n_routes,
    local_start,
    N_LOCAL: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    LARGE_BLOCK_SIZE_M: tl.constexpr,
    SPLIT: tl.constexpr,
    LARGE_THRESHOLD: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
):
    # Program e (one per local expert): the histogram of all local experts gives e's group and
    # its padded offset in that group; then e writes its route ids, padding and block expert
    # ids. Program 0 also writes the slot ids and the padded totals.
    e = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    valid = offs < n_routes
    loc = tl.load(ids_ptr + offs, mask=valid, other=-1).to(tl.int32) - local_start
    loc = tl.where(valid & (loc >= 0) & (loc < N_LOCAL), loc, -1)
    experts = tl.arange(0, N_LOCAL)
    counts = tl.sum((loc[None, :] == experts[:, None]).to(tl.int32), axis=1)
    # LARGE_THRESHOLD is block_size_m when splitting, MAX_ROUTES (never exceeded) otherwise.
    large = counts > LARGE_THRESHOLD
    large_padded = tl.where(
        large, (counts + LARGE_BLOCK_SIZE_M - 1) // LARGE_BLOCK_SIZE_M * LARGE_BLOCK_SIZE_M, 0
    )
    padded = tl.where(large, 0, (counts + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M * BLOCK_SIZE_M)
    count = tl.sum(tl.where(experts == e, counts, 0), axis=0)
    if e == 0:
        tl.store(slot_ptr + offs, loc, mask=valid)
        tl.store(num_padded_ptr, tl.sum(padded, axis=0))
        tl.store(num_padded_ptr + 1, 0)
    if SPLIT:
        if e == 0:
            tl.store(large_num_padded_ptr, tl.sum(large_padded, axis=0))
            tl.store(large_num_padded_ptr + 1, 0)
    if count > 0:
        hit = (loc == e).to(tl.int32)
        rank = tl.cumsum(hit, axis=0) - 1
        blocks = tl.arange(0, MAX_BLOCKS)
        if count > LARGE_THRESHOLD:
            base = tl.sum(tl.where(experts < e, large_padded, 0), axis=0)
            tl.store(large_sorted_ptr + base + rank, offs, mask=hit > 0)
            n_blocks = (count + LARGE_BLOCK_SIZE_M - 1) // LARGE_BLOCK_SIZE_M
            large_pad = tl.arange(0, LARGE_BLOCK_SIZE_M)
            tl.store(
                large_sorted_ptr + base + count + large_pad,
                n_routes + large_pad * 0,
                mask=(count + large_pad) < n_blocks * LARGE_BLOCK_SIZE_M,
            )
            tl.store(
                large_block_expert_ptr + base // LARGE_BLOCK_SIZE_M + blocks,
                e + blocks * 0,
                mask=blocks < n_blocks,
            )
        else:
            base = tl.sum(tl.where(experts < e, padded, 0), axis=0)
            tl.store(sorted_ptr + base + rank, offs, mask=hit > 0)
            n_blocks = (count + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M
            pad = tl.arange(0, BLOCK_SIZE_M)
            tl.store(
                sorted_ptr + base + count + pad,
                n_routes + pad * 0,
                mask=(count + pad) < n_blocks * BLOCK_SIZE_M,
            )
            tl.store(
                block_expert_ptr + base // BLOCK_SIZE_M + blocks,
                e + blocks * 0,
                mask=blocks < n_blocks,
            )


def _is_pow2(x: int) -> bool:
    return x > 0 and x & (x - 1) == 0


def muse_spark_marlin_ep_route_supported(
    num_routes: int,
    num_local_experts: int,
    block_size_m: int,
    large_block_size_m: Optional[int] = None,
) -> bool:
    return (
        0 < num_routes <= MAX_ROUTES
        and _is_pow2(num_local_experts)
        and _is_pow2(block_size_m)
        and (
            large_block_size_m is None
            or (_is_pow2(large_block_size_m) and large_block_size_m > block_size_m)
        )
    )


def _route_tables(n_routes, num_local_experts, block_size_m, device):
    capacity = triton.cdiv(n_routes + num_local_experts * (block_size_m - 1), block_size_m)
    sorted_token_ids = torch.empty(
        (capacity * block_size_m,), dtype=torch.int32, device=device
    )
    expert_ids = torch.empty((capacity,), dtype=torch.int32, device=device)
    num_tokens_post_padded = torch.empty((2,), dtype=torch.int32, device=device)
    return sorted_token_ids, expert_ids, num_tokens_post_padded


def muse_spark_marlin_ep_route(
    topk_ids: torch.Tensor,
    local_expert_offset: int,
    num_local_experts: int,
    block_size_m: int,
    large_block_size_m: Optional[int] = None,
) -> tuple[torch.Tensor, list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Return ``(slot_expert_ids, groups)``; each group is
    ``(block_size_m, sorted_token_ids, expert_ids, num_tokens_post_padded)``."""
    topk_ids = topk_ids.contiguous()
    num_tokens, top_k = topk_ids.shape
    n_routes = num_tokens * top_k
    assert muse_spark_marlin_ep_route_supported(
        n_routes, num_local_experts, block_size_m, large_block_size_m
    )
    device = topk_ids.device
    block = triton.next_power_of_2(n_routes)
    split = large_block_size_m is not None
    slot_expert_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    groups = [
        (block_size_m, *_route_tables(n_routes, num_local_experts, block_size_m, device))
    ]
    if split:
        groups.append(
            (
                large_block_size_m,
                *_route_tables(n_routes, num_local_experts, large_block_size_m, device),
            )
        )
    large = groups[-1]
    _muse_spark_marlin_ep_route_kernel[(num_local_experts,)](
        topk_ids,
        slot_expert_ids,
        *groups[0][1:],
        *large[1:],
        n_routes,
        local_expert_offset,
        N_LOCAL=num_local_experts,
        BLOCK_SIZE_M=block_size_m,
        LARGE_BLOCK_SIZE_M=large[0],
        SPLIT=split,
        LARGE_THRESHOLD=block_size_m if split else MAX_ROUTES,
        BLOCK=block,
        MAX_BLOCKS=triton.next_power_of_2(triton.cdiv(block, block_size_m)),
        num_warps=4 if block <= 256 else 8,
    )
    return slot_expert_ids, groups


__all__ = [
    "muse_spark_marlin_ep_route",
    "muse_spark_marlin_ep_route_supported",
]
