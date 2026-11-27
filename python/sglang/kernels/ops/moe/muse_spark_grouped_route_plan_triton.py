"""Route plan and row permute for the expert-contiguous (grouped) MoE layout.

``grouped_route_plan`` replaces sort + ``moe_permute_prepare`` + the offset shifts: it places the
routes of a rank in a buffer of ``N = tokens * topk`` rows, inactive routes first, then each local
expert's routes in ascending expert order and, within an expert, in route order (a stable sort).
"""

from typing import Optional

import torch
import triton
import triton.language as tl

_BLOCK_ROUTES = 1024


@triton.jit
def _load_bins(
    topk_ids_ptr,
    expert_map_ptr,
    offs,
    mask,
    HAS_MAP: tl.constexpr,
    TRASH_BIN: tl.constexpr,
):
    # Bin 0 holds inactive routes, bin e + 1 local expert e, TRASH_BIN the lanes past the end.
    ids = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int32)
    if HAS_MAP:
        ids = tl.load(expert_map_ptr + ids, mask=mask & (ids >= 0), other=-1).to(
            tl.int32
        )
    return tl.where(mask, ids + 1, TRASH_BIN)


@triton.jit(do_not_specialize=["num_routes"])
def _route_hist_kernel(
    topk_ids_ptr,
    expert_map_ptr,
    block_counts_ptr,
    num_routes,
    HAS_MAP: tl.constexpr,
    NUM_BINS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    bins = _load_bins(
        topk_ids_ptr, expert_map_ptr, offs, offs < num_routes, HAS_MAP, NUM_BINS - 1
    )
    hist = tl.histogram(bins, NUM_BINS)
    tl.store(block_counts_ptr + pid * NUM_BINS + tl.arange(0, NUM_BINS), hist)


@triton.jit(do_not_specialize=["num_routes", "num_blocks"])
def _route_scatter_kernel(
    topk_ids_ptr,
    expert_map_ptr,
    block_counts_ptr,
    block_base_ptr,
    expert_offsets_ptr,
    src2dst_ptr,
    num_routes,
    num_blocks,
    NUM_EXPERTS: tl.constexpr,
    HAS_MAP: tl.constexpr,
    NUM_BINS: tl.constexpr,
    BLOCKS_PER_STEP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    bin_ids = tl.arange(0, NUM_BINS)
    totals = tl.zeros([NUM_BINS], dtype=tl.int32)
    earlier = tl.zeros([NUM_BINS], dtype=tl.int32)
    for start in range(0, num_blocks, BLOCKS_PER_STEP):
        blocks = start + tl.arange(0, BLOCKS_PER_STEP)
        counts = tl.load(
            block_counts_ptr + blocks[:, None] * NUM_BINS + bin_ids[None, :],
            mask=blocks[:, None] < num_blocks,
            other=0,
        )
        totals += tl.sum(counts, axis=0)
        earlier += tl.sum(tl.where(blocks[:, None] < pid, counts, 0), axis=0)
    bin_end = tl.cumsum(totals, axis=0)
    base = bin_end - totals + earlier

    if pid == 0:
        # Expert e starts where bin e (inactive routes, then experts 0..e-1) ends;
        # bin NUM_EXPERTS ends at num_routes, since the trash bin comes after it.
        tl.store(expert_offsets_ptr + bin_ids, bin_end, mask=bin_ids <= NUM_EXPERTS)

    # This block's first row per bin, read back below as scalars; the barrier makes the
    # stores visible to every thread of the program.
    tl.store(block_base_ptr + pid * NUM_BINS + bin_ids, base)
    tl.debug_barrier()
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_routes
    bins = _load_bins(topk_ids_ptr, expert_map_ptr, offs, mask, HAS_MAP, NUM_BINS - 1)
    dst = tl.full([BLOCK], -1, tl.int32)
    for b in tl.static_range(1, NUM_EXPERTS + 1):
        hit = bins == b
        rank = tl.cumsum(hit.to(tl.int32), axis=0) - 1
        bin_base = tl.load(block_base_ptr + pid * NUM_BINS + b)
        dst = tl.where(hit, bin_base + rank, dst)
    tl.store(src2dst_ptr + offs, dst, mask=mask)


def grouped_route_plan(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    expert_map: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(expert_offsets, src2dst)`` for the grouped layout of ``topk_ids`` ([tokens, topk]).

    ``expert_offsets`` ([num_local_experts + 1] int32) holds absolute row starts with
    ``expert_offsets[-1] == tokens * topk``; ``expert_offsets[0]`` is the number of inactive routes.
    ``src2dst`` ([tokens, topk] int32) is a route's row, or -1 when the route is not local.
    ``expert_map`` (int32, global id to local id or -1) is applied first when given.
    """
    num_routes = topk_ids.numel()
    device = topk_ids.device
    # One kernel specialization whatever the router's id dtype.
    topk_ids = topk_ids.to(torch.int32)
    num_bins = triton.next_power_of_2(num_local_experts + 2)
    num_blocks = max(1, triton.cdiv(num_routes, _BLOCK_ROUTES))
    flat_ids = topk_ids.reshape(-1)
    map_arg = expert_map if expert_map is not None else flat_ids
    block_counts = torch.empty(
        (2, num_blocks, num_bins), dtype=torch.int32, device=device
    )
    expert_offsets = torch.empty(
        (num_local_experts + 1,), dtype=torch.int32, device=device
    )
    src2dst = torch.empty(topk_ids.shape, dtype=torch.int32, device=device)
    _route_hist_kernel[(num_blocks,)](
        flat_ids,
        map_arg,
        block_counts[0],
        num_routes,
        HAS_MAP=expert_map is not None,
        NUM_BINS=num_bins,
        BLOCK=_BLOCK_ROUTES,
        num_warps=4,
    )
    _route_scatter_kernel[(num_blocks,)](
        flat_ids,
        map_arg,
        block_counts[0],
        block_counts[1],
        expert_offsets,
        src2dst,
        num_routes,
        num_blocks,
        NUM_EXPERTS=num_local_experts,
        HAS_MAP=expert_map is not None,
        NUM_BINS=num_bins,
        BLOCKS_PER_STEP=64,
        BLOCK=_BLOCK_ROUTES,
        num_warps=4,
    )
    return expert_offsets, src2dst


@triton.jit
def _permute_rows_kernel(
    x_ptr,
    out_ptr,
    src2dst_ptr,
    TOPK: tl.constexpr,
    TOPK_P2: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tok = tl.program_id(0)
    slots = tl.arange(0, TOPK_P2)
    dsts = tl.load(src2dst_ptr + tok * TOPK + slots, mask=slots < TOPK, other=-1)
    # Most tokens have no route on a given EP rank; skip reading their rows.
    if tl.max(dsts, axis=0) >= 0:
        src = x_ptr + tok.to(tl.int64) * HIDDEN
        for start in tl.static_range(0, HIDDEN, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < HIDDEN
            row = tl.load(src + cols, mask=mask)
            for k in tl.static_range(TOPK):
                dst = tl.load(src2dst_ptr + tok * TOPK + k).to(tl.int64)
                if dst >= 0:
                    tl.store(out_ptr + dst * HIDDEN + cols, row, mask=mask)


def permute_rows(x: torch.Tensor, out: torch.Tensor, src2dst: torch.Tensor) -> None:
    """Copy token row ``t`` of ``x`` to every row ``src2dst[t, k] >= 0`` of ``out``."""
    num_tokens, hidden = x.shape
    topk = src2dst.shape[1]
    if num_tokens == 0:
        return
    _permute_rows_kernel[(num_tokens,)](
        x,
        out,
        src2dst,
        TOPK=topk,
        TOPK_P2=triton.next_power_of_2(topk),
        HIDDEN=hidden,
        BLOCK=min(1024, triton.next_power_of_2(hidden)),
        num_warps=4,
    )


__all__ = ["grouped_route_plan", "permute_rows"]
