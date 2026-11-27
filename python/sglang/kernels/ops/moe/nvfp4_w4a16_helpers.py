"""Triton routing helpers for the SM90 NVFP4 W4A16 expert GEMMs; counts stay on the device (graph capturable).
``pdl=True``: each kernel waits for its predecessors before its first memory access.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_sorted_rows_kernel(
    x_ptr,
    sorted_ptr,
    num_padded_ptr,
    out_ptr,
    norm_w_ptr,
    eps,
    numel,
    TOP_K: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NORM: tl.constexpr,
    K_ORDER: tl.constexpr,
    LAUNCH_DEPENDENTS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        # Waiting before the trigger keeps the dependent's pre-wait weight prefetch behind the routing.
        tl.extra.cuda.gdc_wait()
    if LAUNCH_DEPENDENTS:
        # The expert GEMM may stream its weights now; it waits for this kernel before reading the rows.
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    n_pad = tl.load(num_padded_ptr)
    if pid * ROWS < n_pad:
        rows = pid * ROWS + tl.arange(0, ROWS)
        route = tl.load(sorted_ptr + rows, mask=rows < n_pad, other=numel)
        valid = route < numel
        tok = tl.where(valid, route // TOP_K, 0).to(tl.int64)
        # NORM reads the whole row at once (BLOCK_K == K): the RMSNorm needs its sum of squares.
        for k0 in tl.static_range(0, K, BLOCK_K):
            pos = k0 + tl.arange(0, BLOCK_K)
            if K_ORDER:
                src = (
                    (pos & ~63)
                    + 16 * ((pos >> 1) & 3)
                    + 4 * ((pos >> 4) & 3)
                    + 2 * ((pos >> 3) & 1)
                    + (pos & 1)
                )
            else:
                src = pos
            v = tl.load(
                x_ptr + tok[:, None] * K + src[None, :], mask=valid[:, None], other=0.0
            )
            if NORM:
                v = v.to(tl.float32)
                rstd = tl.rsqrt(tl.sum(v * v, axis=1) / K + eps)
                w = tl.load(norm_w_ptr + src).to(tl.float32)
                v = (v * rstd[:, None] * w[None, :]).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + rows.to(tl.int64)[:, None] * K + pos[None, :], v)


def gather_sorted_rows(
    x: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_padded: torch.Tensor,
    top_k: int,
    rows: int,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 0.0,
    k_order: bool = False,
    launch_dependents: bool = False,
    pdl: bool = False,
) -> torch.Tensor:
    """out[r] = x[sorted_ids[r] // top_k] for r < num_padded (padding rows zero, later rows unwritten), optionally
    RMSNorm-ed / ``k_order``-ed. ``launch_dependents``: the next kernel is a PDL launch; ``pdl``: this one is."""
    K = x.shape[1]
    out = torch.empty((rows, K), dtype=x.dtype, device=x.device)
    norm = norm_weight is not None
    ROWS = 1 if norm else 4
    _gather_sorted_rows_kernel[(triton.cdiv(sorted_ids.numel(), ROWS),)](
        x,
        sorted_ids,
        num_padded,
        out,
        norm_weight if norm else x,
        eps,
        top_k * x.shape[0],
        TOP_K=top_k,
        K=K,
        ROWS=ROWS,
        BLOCK_K=K if norm else 1024,
        NORM=norm,
        K_ORDER=k_order,
        LAUNCH_DEPENDENTS=launch_dependents,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return out


# Single-program moe_align_block_size, each expert's routes in route order; ``CURSORS``: per-expert atomic
# cursors (after ``num_padded``) instead, any order within an expert.
@triton.jit
def _align_routes_kernel(
    topk_ptr,
    expert_map_ptr,
    local_ptr,
    sorted_ptr,
    block_e_ptr,
    num_padded_ptr,
    numel,
    num_sorted,
    num_blocks,
    E: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_MAP: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_B: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    CURSORS: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    r = tl.arange(0, BLOCK_R)
    g = tl.load(topk_ptr + r, mask=r < numel, other=-1)
    if HAS_MAP:
        loc = tl.load(expert_map_ptr + g, mask=(r < numel) & (g >= 0), other=-1)
    else:
        loc = g
    tl.store(local_ptr + r, loc, mask=r < numel)
    mine = (r < numel) & (loc >= 0) & (loc < E)
    if CURSORS:
        # Bins >= E (other ranks' routes, padding lanes) stay empty.
        e = tl.arange(0, 2 * E)
        counts = tl.where(e < E, tl.histogram(tl.where(mine, loc, E), 2 * E), 0)
    else:
        e = tl.arange(0, E)
        counts = tl.sum(
            ((loc[None, :] == e[:, None]) & mine[None, :]).to(tl.int32), axis=1
        )
    padded = (counts + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    ends = tl.cumsum(padded, axis=0)
    tl.store(num_padded_ptr, tl.sum(padded, axis=0))
    # Padding sentinel everywhere first; the routes overwrite their positions after the barrier.
    p = tl.arange(0, BLOCK_P)
    tl.store(sorted_ptr + p, numel, mask=p < num_sorted)
    b = tl.arange(0, BLOCK_B)
    block_e = tl.sum((ends[None, :] <= (b * BLOCK_SIZE)[:, None]).to(tl.int32), axis=1)
    tl.store(block_e_ptr + b, tl.minimum(block_e, E - 1), mask=b < num_blocks)
    if CURSORS:
        tl.store(num_padded_ptr + 1 + e, ends - padded)
        tl.debug_barrier()
        pos = tl.atomic_add(
            num_padded_ptr + 1 + tl.where(mine, loc, E),
            1,
            mask=mine,
            sem="relaxed",
            scope="cta",
        )
        tl.debug_barrier()
        tl.store(sorted_ptr + pos, r, mask=mine)
    else:
        key = tl.sort(tl.where(mine, loc, E) * BLOCK_R + r)
        key_e = key // BLOCK_R
        shift = (ends - padded) - (tl.cumsum(counts, axis=0) - counts)
        pos = r + tl.sum(
            tl.where(key_e[:, None] == e[None, :], shift[None, :], 0), axis=1
        )
        tl.debug_barrier()
        tl.store(sorted_ptr + pos, key % BLOCK_R, mask=key_e < E)


ALIGN_MAX_ROUTES = 512
ALIGN_MAX_ROUTES_LARGE = 2048


def _align_buffers(
    numel: int, num_experts: int, block_size: int, dev: torch.device, cursors=False
):
    if numel < num_experts + 1:
        num_sorted = numel * block_size
    else:
        num_sorted = numel + (num_experts + 1) * (block_size - 1)
    num_sorted = (num_sorted + 3) // 4 * 4
    num_blocks = triton.cdiv(num_sorted, block_size)
    return (
        torch.empty((num_sorted,), dtype=torch.int32, device=dev),
        torch.empty((num_blocks,), dtype=torch.int32, device=dev),
        torch.empty(
            (1 + 2 * num_experts if cursors else 1,), dtype=torch.int32, device=dev
        )[:1],
    )


def align_routes(
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    num_experts: int,
    block_size: int,
    pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(local_ids, ``moe_align_block_size(local_ids, ..., ignore_invalid_expert=True)``) from global ``topk_ids``.
    Up to ``ALIGN_MAX_ROUTES`` routes an expert's routes keep their order."""
    numel = topk_ids.numel()
    assert (
        numel <= ALIGN_MAX_ROUTES_LARGE
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and num_experts & (num_experts - 1) == 0
    )
    local = torch.empty_like(topk_ids)
    cursors = numel > ALIGN_MAX_ROUTES
    sorted_ids, block_expert_ids, num_padded = _align_buffers(
        numel, num_experts, block_size, topk_ids.device, cursors
    )
    _align_routes_kernel[(1,)](
        topk_ids,
        expert_map if expert_map is not None else topk_ids,
        local,
        sorted_ids,
        block_expert_ids,
        num_padded,
        numel,
        sorted_ids.numel(),
        block_expert_ids.numel(),
        E=num_experts,
        BLOCK_SIZE=block_size,
        HAS_MAP=expert_map is not None,
        BLOCK_R=triton.next_power_of_2(numel),
        BLOCK_P=triton.next_power_of_2(sorted_ids.numel()),
        BLOCK_B=triton.next_power_of_2(block_expert_ids.numel()),
        USE_PDL=pdl,
        CURSORS=cursors,
        num_warps=8 if cursors else 4,
        launch_pdl=pdl,
    )
    return local, sorted_ids, block_expert_ids, num_padded


_LARGE_ALIGN_ROUTES = 1024


@triton.jit
def _large_align_count_kernel(
    topk_ptr,
    stride_t,
    stride_k,
    expert_map_ptr,
    local_ptr,
    counts_ptr,
    sorted_ptr,
    numel,
    num_sorted,
    E: tl.constexpr,
    COLS: tl.constexpr,
    BINS: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_MAP: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_FILL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    pass2_args,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    live = r < numel
    g = tl.load(
        topk_ptr + (r // TOP_K) * stride_t + (r % TOP_K) * stride_k, mask=live, other=-1
    )
    if HAS_MAP:
        loc = tl.load(expert_map_ptr + tl.maximum(g, 0), mask=live & (g >= 0), other=-1)
    else:
        loc = g
    tl.store(local_ptr + r, loc, mask=live)
    b = tl.arange(0, BINS)
    hist = tl.histogram(tl.where(live & (loc >= 0) & (loc < E), loc, E), BINS)
    tl.store(counts_ptr + pid * COLS + b, hist, mask=b < COLS)
    p = pid * BLOCK_FILL + tl.arange(0, BLOCK_FILL)
    tl.store(sorted_ptr + p, numel, mask=p < num_sorted)
    if BLOCK_SIZE > 0:
        tl.debug_barrier()  # pass 1's stores are visible to pass 2
        offsets_ptr, block_e_ptr, num_padded_ptr, num_blocks = pass2_args
        _large_align_scatter_kernel(
            local_ptr, counts_ptr, offsets_ptr, sorted_ptr, block_e_ptr, num_padded_ptr,
            numel, 1, num_blocks, local_ptr, local_ptr, E, COLS, BLOCK_SIZE, BLOCK_R, BLOCK_B,
        )  # fmt: skip


RELIEF_EXPORTS = tl.constexpr(4)


@triton.jit
def _plan_replicas(
    relief_ptr,
    ring_ptr,
    total,
    pid,
    E: tl.constexpr,
    W: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COLS: tl.constexpr,
):
    """All ranks plan identical (expert, offset, routes) replicas from global counts.
    Move at most half the busiest/free-holder gap; the first export must save a tile.
    Program 0 stores the plan and held expert."""
    e = tl.arange(0, COLS)
    w = tl.arange(0, W)
    home = tl.load(relief_ptr + 3 * W + 1 + e, mask=e < E, other=W)
    left = tl.cdiv(total, BLOCK_SIZE)
    load = tl.sum(tl.where(home[None, :] == w[:, None], left[None, :], 0), 1)
    exports = tl.zeros((W,), dtype=tl.int32)
    rep = tl.full((W,), -1, dtype=tl.int32)
    offset = tl.zeros((W,), dtype=tl.int32)
    moved = tl.zeros((W,), dtype=tl.int32)
    go = tl.full((), True, tl.int1)
    for _ in range(W):
        # An exhausted owner must not prevent other owners from exporting.
        eligible = exports < RELIEF_EXPORTS
        top = tl.max(tl.where(eligible, load, -1))
        b = tl.min(tl.where(eligible & (load == top), w, W))
        n_b = tl.sum(tl.where(w == b, exports, 0))
        first = (n_b == 0).to(tl.int32)
        tiles = tl.max(tl.where(home == b, left, 0))
        x = tl.min(tl.where((home == b) & (left == tiles), e, COLS))
        free = (w != b) & (rep < 0)
        low = tl.min(tl.where(free, load, 1 << 30))
        h = tl.min(tl.where(free & (load == low), w, W))
        j = tl.minimum((top - low - first) // 2, tiles)
        go = go & (n_b < RELIEF_EXPORTS) & (h < W) & (j > first)
        size = tl.sum(tl.where(e == x, total, 0))
        start = tl.minimum(size, (tiles - j) * BLOCK_SIZE)
        at_b, at_h = go & (w == b), go & (w == h)
        rep = tl.where(at_h, x, rep)
        offset = tl.where(at_h, start, offset)
        moved = tl.where(at_h, tl.minimum(size, tiles * BLOCK_SIZE) - start, moved)
        load += tl.where(at_b, first - j, 0) + tl.where(at_h, j, 0)
        exports += at_b.to(tl.int32)
        left = tl.where(go & (e == x), left - j, left)
    if pid == 0:
        tl.store(relief_ptr + w, rep)
        tl.store(relief_ptr + W + w, offset)
        tl.store(relief_ptr + 2 * W + w, moved)
        held = tl.sum(tl.where(w == tl.load(relief_ptr + 3 * W), rep, 0))
        tl.store(ring_ptr, held.to(tl.int64))
        if held >= 0:
            for s in tl.static_range(4, 6):
                f32 = tl.pointer_type(tl.float32)
                src = tl.load(ring_ptr + 13 + 6 * held + s).to(f32)
                tl.store(tl.load(ring_ptr + 1 + s).to(f32), tl.load(src))
    return rep, offset, moved


@triton.jit
def _large_align_scatter_kernel(
    local_ptr,
    counts_ptr,
    offsets_ptr,
    sorted_ptr,
    block_e_ptr,
    num_padded_ptr,
    numel,
    num_programs,
    num_blocks,
    relief_ptr,
    ring_ptr,
    E: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_B: tl.constexpr,
    W: tl.constexpr = 0,
    BLOCK_C: tl.constexpr = 32,
):
    """Store routes in expert/route order after earlier programs' padded segments.
    W>0 enables EP-skew relief from relief_ptr."""
    pid = tl.program_id(0)
    e = tl.arange(0, COLS)
    total = tl.zeros((COLS,), dtype=tl.int32)
    before = tl.zeros((COLS,), dtype=tl.int32)
    for c0 in range(0, num_programs, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)[:, None]
        n = tl.load(
            counts_ptr + c * COLS + e[None, :],
            mask=(c < num_programs) & (e[None, :] < E),
            other=0,
        )
        total += tl.sum(n, axis=0)
        before += tl.sum(tl.where(c < pid, n, 0), axis=0)
    mine = tl.load(counts_ptr + pid * COLS + e, mask=e < E, other=0)
    own = e < E
    lo = 0
    num = total
    if W > 0:
        me = tl.load(relief_ptr + 3 * W)
        own = tl.load(relief_ptr + 3 * W + 1 + e) == me
        rep, offset, moved = _plan_replicas(
            relief_ptr, ring_ptr, total, pid, E, W, BLOCK_SIZE, COLS
        )
        held = tl.arange(0, W) == me
        x, n_x = tl.sum(tl.where(held, rep, 0)), tl.sum(tl.where(held, moved, 0))
        gone = tl.sum(tl.where(rep[:, None] == e[None, :], moved[:, None], 0), 0)
        lo = tl.where(own | (e != x), 0, tl.sum(tl.where(held, offset, 0)))
        num = tl.where(own, total - gone, tl.where(e == x, n_x, 0))
    padded = (num + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    ends = tl.cumsum(tl.where(own, padded, 0), axis=0)
    start = tl.where(own, ends - padded, tl.sum(tl.where(own, padded, 0)))
    tl.store(
        offsets_ptr + pid * COLS + e,
        start + before - (tl.cumsum(mine, axis=0) - mine) - lo,
    )
    if W > 0:
        tl.store(offsets_ptr + (num_programs + pid) * COLS + e, start)
        tl.store(offsets_ptr + (2 * num_programs + pid) * COLS + e, start + num)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    loc = tl.load(local_ptr + r, mask=r < numel, other=-1)
    key = tl.sort(
        tl.where((loc >= 0) & (loc < E), loc, E) * BLOCK_R + tl.arange(0, BLOCK_R)
    )
    key_e = key // BLOCK_R
    tl.debug_barrier()  # the offsets are visible to the whole program
    pos = tl.load(
        offsets_ptr + pid * COLS + key_e, mask=key_e < E, other=0
    ) + tl.arange(0, BLOCK_R)
    live = key_e < E
    if W > 0:
        row = offsets_ptr + pid * COLS + key_e
        live &= (pos >= tl.load(row + num_programs * COLS, mask=live, other=0)) & (
            pos < tl.load(row + 2 * num_programs * COLS, mask=live, other=0)
        )
    tl.store(sorted_ptr + pos, pid * BLOCK_R + key % BLOCK_R, mask=live)
    b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    block_e = tl.sum(
        ((ends[None, :] <= (b * BLOCK_SIZE)[:, None]) & own[None, :]).to(tl.int32),
        axis=1,
    )
    tl.store(block_e_ptr + b, tl.minimum(block_e, E - 1), mask=b < num_blocks)
    if pid == 0:
        tl.store(num_padded_ptr, tl.sum(padded, axis=0))


def align_routes_large(
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    num_experts: int,
    block_size: int,
    relief: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
):
    """Deterministic expert/route-order align for strided int32 IDs. Relief requires
    no expert_map and global num_experts; replicas occupy local slot num_experts//EP."""
    T, top_k = topk_ids.shape
    numel, dev = T * top_k, topk_ids.device
    local = torch.empty((T, top_k), dtype=torch.int32, device=dev)
    state, ring = relief or (topk_ids, topk_ids)
    W = (state.numel() - 1 - num_experts) // 3 if relief else 0
    sorted_ids, block_expert_ids, num_padded = _align_buffers(
        numel, num_experts // W + 1 if W else num_experts, block_size, dev
    )
    programs = triton.cdiv(numel, _LARGE_ALIGN_ROUTES)
    cols = triton.next_power_of_2(num_experts)
    counts = torch.empty((programs, cols), dtype=torch.int32, device=dev)
    offsets = torch.empty(
        (3 if W else 1, programs, cols), dtype=torch.int32, device=dev
    )
    meta = dict(E=num_experts, COLS=cols, BLOCK_R=_LARGE_ALIGN_ROUTES, num_warps=4)
    one_launch = programs == 1 and not W
    nb = block_expert_ids.numel()
    _large_align_count_kernel[(programs,)](
        topk_ids,
        *topk_ids.stride(),
        topk_ids if expert_map is None else expert_map,
        local,
        counts,
        sorted_ids,
        numel,
        sorted_ids.numel(),
        BINS=triton.next_power_of_2(num_experts + 1),
        TOP_K=top_k,
        HAS_MAP=expert_map is not None,
        BLOCK_FILL=triton.next_power_of_2(triton.cdiv(sorted_ids.numel(), programs)),
        BLOCK_SIZE=block_size if one_launch else 0,
        pass2_args=(offsets, block_expert_ids, num_padded, nb),
        BLOCK_B=triton.next_power_of_2(nb) if one_launch else 0,
        **meta,
    )
    if one_launch:
        return local, sorted_ids, block_expert_ids, num_padded
    _large_align_scatter_kernel[(programs,)](
        local,
        counts,
        offsets,
        sorted_ids,
        block_expert_ids,
        num_padded,
        numel,
        programs,
        block_expert_ids.numel(),
        state,
        ring,
        BLOCK_SIZE=block_size,
        BLOCK_B=triton.next_power_of_2(triton.cdiv(block_expert_ids.numel(), programs)),
        W=W,
        **meta,
    )
    return local, sorted_ids, block_expert_ids, num_padded


__all__ = [
    "ALIGN_MAX_ROUTES",
    "ALIGN_MAX_ROUTES_LARGE",
    "align_routes",
    "align_routes_large",
    "gather_sorted_rows",
]
