"""Partition tokens by their cumulative number of rank-local expert routes.

All routes of a token belong to one window. At most top_k - 1 extra routes can
cross its final boundary. Per-expert block padding adds at most E * (BM - 1)
slots. The same fixed scratch therefore handles arbitrary live device routes.
"""

from dataclasses import dataclass
import torch
import triton
import triton.language as tl


@triton.jit
def _count(ids, block_counts, T: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.arange(0, K)
    v = tl.load(ids + t[:, None] * K + k[None, :], t[:, None] < T, -1)
    tl.store(
        block_counts + tl.program_id(0), tl.sum(tl.sum((v >= 0).to(tl.int32), 1), 0)
    )


@triton.jit
def _assign(
    ids,
    partial,
    mapped,
    windows,
    T: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    CAP: tl.constexpr,
    B: tl.constexpr,
):
    b = tl.program_id(0)
    t = b * B + tl.arange(0, B)
    k = tl.arange(0, K)
    value = tl.load(ids + t[:, None] * K + k[None, :], t[:, None] < T, -1)
    n = tl.sum((value >= 0).to(tl.int32), 1)
    base = tl.load(partial + b - 1, b > 0, 0)
    window = (base + tl.cumsum(n) - n) // CAP
    tl.store(windows + t, window, t < T)
    tl.store(
        mapped + t[:, None] * K + k[None, :],
        tl.where(value >= 0, value + window[:, None] * E, -1),
        t[:, None] < T,
    )


@triton.jit
def _bounds(
    experts,
    counts,
    tokens,
    b_edges,
    t_edges,
    T: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
):
    w = tl.program_id(0)
    a = tl.load(counts + 1)
    b = tl.load(counts) // BM
    while a < b:
        mid = (a + b) // 2
        less = tl.load(experts + mid) < w * E
        a = tl.where(less, mid + 1, a)
        b = tl.where(less, b, mid)
    tl.store(b_edges + w, a)
    a = 0
    b = T
    while a < b:
        mid = (a + b) // 2
        less = tl.load(tokens + mid) < w
        a = tl.where(less, mid + 1, a)
        b = tl.where(less, b, mid)
    tl.store(t_edges + w, a)


@triton.jit
def _invert(
    sorted_ids,
    block_ids,
    counts,
    edges,
    rows,
    N: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
    B: tl.constexpr,
):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    valid = idx < tl.load(counts)
    route = tl.load(sorted_ids + idx, valid, N)
    exp = tl.load(block_ids + idx // BM, valid, -1)
    w = tl.maximum(exp, 0) // E
    first = tl.load(edges + w)
    tl.store(
        rows + route,
        tl.where(exp < 0, -1, idx - first * BM),
        valid & (route >= 0) & (route < N),
    )


@dataclass
class RouteWindows:
    row_ids: torch.Tensor
    blocks: torch.Tensor
    route_rows: torch.Tensor
    block_edges: torch.Tensor
    token_edges: torch.Tensor
    windows: int
    rows: int


def make_route_windows(ids, experts, block_size):
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    t, k = ids.shape
    capacity = t * 2
    windows = triton.cdiv(t * k, capacity)
    b = 128
    tile_counts = torch.empty(
        (triton.cdiv(t, b),), device=ids.device, dtype=torch.int32
    )
    _count[(tile_counts.numel(),)](ids, tile_counts, t, k, b)
    cumulative = torch.cumsum(tile_counts, dim=0, dtype=torch.int32)
    group = torch.empty(t, dtype=torch.int32, device=ids.device)
    mapped = torch.empty_like(ids)
    _assign[(tile_counts.numel(),)](
        ids, cumulative, mapped, group, t, k, experts, capacity, b
    )
    sorted_ids, block_ids, counts = moe_align_block_size(
        mapped, block_size, experts * windows, return_inactive_prefix_count=True
    )
    block_edges = torch.empty(windows + 1, dtype=torch.int32, device=ids.device)
    token_edges = torch.empty_like(block_edges)
    _bounds[(windows + 1,)](
        block_ids, counts, group, block_edges, token_edges, t, experts, block_size
    )
    rows = torch.empty_like(ids)
    _invert[(triton.cdiv(sorted_ids.numel(), 256),)](
        sorted_ids,
        block_ids,
        counts,
        block_edges,
        rows,
        t * k,
        experts,
        block_size,
        256,
    )
    # At most K-1 final routes cross the nominal cut. Each expert adds at
    # most block_size-1 padded slots. Round up for whole GEMM tiles.
    slots = (
        triton.cdiv(capacity + k - 1 + experts * (block_size - 1), block_size)
        * block_size
    )
    return RouteWindows(
        sorted_ids, block_ids, rows, block_edges, token_edges, windows, slots
    )


def grouped_windows(
    hidden_states,
    topk_scores,
    local_ids,
    experts,
    block_size,
    project,
    *,
    norm_weight,
    eps,
    weight_first,
    apply_norm=True,
):
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        finalize_expert_window,
    )

    plan = make_route_windows(local_ids, experts, block_size)
    counts = torch.stack(
        (plan.block_edges[1:] * block_size, plan.block_edges[:-1]), dim=1
    )
    local_experts = torch.remainder(plan.blocks, experts)
    if norm_weight is not None:
        norm_weight = norm_weight.contiguous()
    result = torch.empty_like(hidden_states)
    for index in range(plan.windows):
        # The first window always owns tokens. Later windows may be empty.
        bounds = plan.block_edges[index : index + 2] if index else None
        alignment = (
            plan.row_ids,
            local_experts,
            counts[index],
            plan.route_rows,
            plan.rows,
            bounds,
        )
        projected, route_rows = project(alignment)
        finalize_expert_window(
            projected,
            topk_scores,
            local_ids,
            route_rows,
            result,
            plan.token_edges,
            index,
            norm_weight=norm_weight,
            eps=eps,
            weight_first=weight_first,
            apply_norm=apply_norm,
        )
        del projected
    return result
