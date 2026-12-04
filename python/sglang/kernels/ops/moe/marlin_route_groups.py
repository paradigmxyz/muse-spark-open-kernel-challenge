"""GPU-counted expert tiles for sparse EP batches, including graph replay.

Each real route belongs to exactly one of the 16/32/64-row groups. The grouped
GEMMs use the stock Marlin payload and arithmetic; only routing/padding changes.
No device counts are copied to the host.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["SLOTS"])
def _histogram(IDs, Counts, SLOTS, EXPERTS: tl.constexpr, BINS: tl.constexpr,
               BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(IDs + offsets, offsets < SLOTS, other=-1)
    valid = (ids >= 0) & (ids < EXPERTS)
    hist = tl.histogram(tl.where(valid, ids, EXPERTS), BINS)
    e = tl.arange(0, BINS)
    tl.atomic_add(Counts + e, hist, e < EXPERTS, sem="relaxed")


@triton.jit
def _offsets(Counts, Cursors, Offsets, Metadata, EXPERTS: tl.constexpr,
             BLOCK_E: tl.constexpr, FIXED_TILE: tl.constexpr):
    group = tl.program_id(0)
    expert = tl.arange(0, BLOCK_E)
    count = tl.load(Counts + expert, expert < EXPERTS, other=0)
    which = tl.where(count <= 16, 0, tl.where(count <= 32, 1, 2))
    tile = tl.where(group == 0, 16, tl.where(group == 1, 32, 64))
    if FIXED_TILE:
        which = tl.full((BLOCK_E,), 0, tl.int32)
        tile = FIXED_TILE
    size = tl.where(which == group, tl.cdiv(count, tile) * tile, 0)
    end = tl.cumsum(size)
    tl.store(Offsets + expert, end - size, (expert < EXPERTS) & (which == group))
    tl.store(Cursors + expert, 0, (expert < EXPERTS) & (which == group))
    tl.store(Metadata + group * 2, tl.sum(size, 0))
    tl.store(Metadata + group * 2 + 1, 0)


@triton.jit(do_not_specialize=["SLOTS"])
def _scatter(IDs, Counts, Cursors, Offsets, Routes, Experts, SLOTS,
             EXPERTS: tl.constexpr, CAPACITY: tl.constexpr,
             BLOCK_CAPACITY: tl.constexpr, BLOCK: tl.constexpr,
             FIXED_TILE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(IDs + offsets, offsets < SLOTS, other=-1)
    valid = (offsets < SLOTS) & (ids >= 0) & (ids < EXPERTS)
    safe = tl.maximum(ids, 0)
    count = tl.load(Counts + safe, valid, other=0)
    group = tl.where(count <= 16, 0, tl.where(count <= 32, 1, 2))
    tile = tl.where(group == 0, 16, tl.where(group == 1, 32, 64))
    if FIXED_TILE:
        group = tl.full((BLOCK,), 0, tl.int32)
        tile = FIXED_TILE
    begin = tl.load(Offsets + safe, valid, other=0)
    rank = tl.atomic_add(Cursors + safe, 1, valid, sem="relaxed")
    tl.store(Routes + group * CAPACITY + begin + rank, offsets, valid)
    tl.store(Experts + group * BLOCK_CAPACITY + (begin + rank) // tile,
             ids, valid & (rank % tile == 0))


def marlin_route_groups(local_ids, num_experts, fixed_tile=0):
    """Return three compact sorted tables, each with a GPU-resident row count."""
    if local_ids.dtype != torch.int32 or not local_ids.is_contiguous():
        raise ValueError("Marlin route groups require contiguous int32 local IDs")
    slots = local_ids.numel()
    if slots == 0 or num_experts < 1:
        raise ValueError("Route grouping requires nonempty input and experts")
    if fixed_tile not in (0, 64, 128):
        raise ValueError("Unsupported fixed route tile")
    tiles = (fixed_tile,) if fixed_tile else (16, 32, 64)
    largest = max(tiles)
    capacity = triton.cdiv(slots + num_experts * (largest - 1), largest) * largest
    block_capacity = capacity // min(tiles)
    counts = local_ids.new_zeros(num_experts)
    cursors = torch.empty_like(counts)
    offsets = torch.empty_like(counts)
    routes = local_ids.new_full((len(tiles), capacity), slots)
    experts = local_ids.new_empty((len(tiles), block_capacity))
    metadata = local_ids.new_empty((len(tiles), 2))
    _histogram[(triton.cdiv(slots, 1024),)](
        local_ids, counts, slots, num_experts,
        triton.next_power_of_2(num_experts + 1), 1024)
    _offsets[(len(tiles),)](counts, cursors, offsets, metadata,
                   num_experts, triton.next_power_of_2(num_experts), fixed_tile)
    _scatter[(triton.cdiv(slots, 256),)](
        local_ids, counts, cursors, offsets, routes, experts, slots,
        num_experts, capacity, block_capacity, 256, fixed_tile)
    return tuple((tile, routes[i], experts[i], metadata[i])
                 for i, tile in enumerate(tiles))


def grouped_marlin_expert_outputs(owner, hidden_states, topk_scores, local_ids,
                                  hopper_tile=0):
    """Stock W13/activation/W2, independently sized for each expert density."""
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    m, hidden = hidden_states.shape
    topk = local_ids.shape[1]
    inner = owner.intermediate_size_per_partition
    tables = marlin_route_groups(local_ids, owner.num_local_experts, hopper_tile)
    workspace = marlin_make_workspace(hidden_states.device, max_blocks_per_sm=4)
    scratch = hidden_states.new_empty(m * topk * max(2 * inner, hidden))
    gate_up = scratch[:m * topk * 2 * inner].view(-1, 2 * inner)
    down = scratch[:m * topk * hidden].view(-1, hidden)
    activated = hidden_states.new_empty((m * topk, inner))
    scores = topk_scores.float().contiguous()

    def gemms(x, out, weight, scale, gain, k, n, tk):
        for tile, routes, experts, count in tables:
            if hopper_tile:
                from sglang.kernels.ops.moe.marlin_nvfp4_wgmma import (
                    marlin_nvfp4_wgmma,
                )
                marlin_nvfp4_wgmma(x, weight, scale, gain, routes, experts,
                                   count, out, tk, tile)
                continue
            moe_wna16_marlin_gemm(
                x, out, weight, None, scale, gain, None, None, None, workspace,
                routes, experts, count, scores, moe_block_size=tile,
                top_k=tk, mul_topk_weights=False, is_ep=True,
                b_q_type=scalar_types.float4_e2m1f,
                size_m=x.shape[0], size_n=n, size_k=k,
                is_k_full=True, use_atomic_add=False, use_fp32_reduce=True,
                is_zp_float=False, expert_ids_are_sorted=True,
                has_inactive_prefix_count=True)

    # gate_up and down alias: all W13 groups must finish before any W2 writes.
    gemms(hidden_states, gate_up, owner.w13_weight, owner.w13_weight_scale,
          owner.w13_weight_scale_2, hidden, 2 * inner, topk)
    silu_and_mul(gate_up, activated, expert_ids=local_ids.view(-1), expert_step=1)
    gemms(activated, down, owner.w2_weight, owner.w2_weight_scale,
          owner.w2_weight_scale_2, inner, hidden, 1)
    return down.view(m, topk, hidden), local_ids
