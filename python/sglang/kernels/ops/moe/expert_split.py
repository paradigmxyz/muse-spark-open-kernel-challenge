"""Per-call splitting of hot experts across EP ranks that each run their experts on all tokens.

From the routing alone (identical on every rank, so no communication), the most loaded ranks hand
the routes of their hottest expert's last tokens to the least loaded ranks, which copy its weights
from the owner. No host sync, so it works under CUDA graphs.
"""

import torch
import triton
import triton.language as tl

TOKEN_BLOCKS = 64


@triton.jit
def _hist_kernel(
    ids_ptr, hist_ptr, num_ids, ids_per_block, E: tl.constexpr, BLOCK: tl.constexpr
):
    b = tl.program_id(0)
    end = tl.minimum(num_ids, (b + 1) * ids_per_block)
    acc = tl.zeros((E,), tl.int32)
    for start in range(b * ids_per_block, end, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        e = tl.load(ids_ptr + offs, mask=offs < end, other=-1)
        acc += tl.histogram(e, E, mask=(offs < end) & (e >= 0))
    tl.store(hist_ptr + b * E + tl.arange(0, E), acc)


@triton.jit
def _plan_kernel(
    hist_ptr,
    home_ptr,
    map_ptr,
    counts_ptr,
    thr_ptr,
    recv_ptr,
    tokens_per_block,
    num_tokens,
    overhead,
    min_routes,
    max_routes,
    E: tl.constexpr,
    R: tl.constexpr,
    NB: tl.constexpr,
    LOCAL: tl.constexpr,
    SPLITS: tl.constexpr,
):
    ex = tl.arange(0, E)
    rk = tl.arange(0, R)
    bk = tl.arange(0, NB)
    hist = tl.load(hist_ptr + bk[:, None] * E + ex[None, :])
    cnt = tl.sum(hist, 0)
    if (
        counts_ptr is not None
    ):  # this rank's routes per local slot, for the placement balancer
        slot = tl.load(map_ptr + ex)
        tl.atomic_add(counts_ptr + slot, cnt.to(tl.int64), mask=slot >= 0)
    own = tl.load(home_ptr + ex) // LOCAL
    load = tl.sum(tl.where(own[None, :] == rk[:, None], cnt[None, :], 0), 1)
    thr = tl.full((E,), 0, tl.int32) + num_tokens
    recv = tl.full((R,), -1, tl.int32)
    taken = cnt < 0
    for _ in tl.static_range(SPLITS):
        hot = tl.argmax(load, 0)
        cand = tl.where((own == hot) & ~taken, cnt, -1)
        e = tl.argmax(cand, 0)
        free = tl.where((recv < 0) & (rk != hot), load, 1 << 30)
        cold = tl.argmin(free, 0)
        want = tl.minimum(
            (tl.max(load, 0) - tl.min(free, 0) - overhead) // 2, max_routes
        )
        # Hand over the routes of the latest token blocks that fit in `want`.
        col = tl.sum(tl.where(ex[None, :] == e, hist, 0), 1)
        suffix = tl.sum(col, 0) - tl.cumsum(col, 0) + col
        first = NB - tl.sum((suffix <= want).to(tl.int32), 0)
        moved = tl.sum(tl.where(bk >= first, col, 0), 0)
        go = moved >= min_routes
        thr = tl.where(go & (ex == e), first * tokens_per_block, thr)
        recv = tl.where(go & (rk == cold), e, recv)
        load = tl.where(go & (rk == hot), load - moved, load)
        load = tl.where(go & (rk == cold), load + moved + overhead, load)
        taken = taken | (ex == e)
    tl.store(thr_ptr + ex, thr)
    tl.store(recv_ptr + rk, recv)


@triton.jit
def _split_map_kernel(
    ids_ptr,
    hist_ptr,
    map_ptr,
    thr_ptr,
    recv_ptr,
    rank,
    main_ptr,
    live_ptr,
    sorted_ptr,
    ws_ptr,
    ids_per_block,
    numel,
    TOPK: tl.constexpr,
    E: tl.constexpr,
    NB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    mine = tl.load(recv_ptr + rank)
    bk = tl.arange(0, NB)
    first = tl.load(thr_ptr + mine, mask=mine >= 0, other=0) // (ids_per_block // TOPK)
    col = tl.load(hist_ptr + bk * E + mine, mask=mine >= 0, other=0)
    col = tl.where(bk >= first, col, 0)
    pos = tl.sum(tl.where(bk < b, col, 0), 0)
    if b == 0:
        i = tl.arange(0, 4)
        tl.store(ws_ptr + i, tl.where(i == 1, tl.sum(col, 0), 0))
    end = tl.minimum(numel, (b + 1) * ids_per_block)
    for start in range(b * ids_per_block, end, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < end
        e = tl.load(ids_ptr + offs, mask=m, other=-1)
        ok = m & (e >= 0)
        local = tl.load(map_ptr + e, mask=ok, other=-1)
        moved = ok & (offs // TOPK >= tl.load(thr_ptr + e, mask=ok, other=0))
        rep = moved & (e == mine)
        local = tl.where(moved, -1, local)
        tl.store(main_ptr + offs, local, mask=m)
        tl.store(live_ptr + offs, tl.where(rep, 0, local), mask=m)
        r = rep.to(tl.int32)
        tl.store(sorted_ptr + pos + tl.cumsum(r, 0) - 1, offs, mask=rep)
        pos += tl.sum(r, 0)


@triton.jit
def _pull_kernel(
    src_ptrs,
    dst_ptr,
    recv_ptr,
    home_ptr,
    rank,
    row_words,
    LOCAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.load(recv_ptr + rank)
    if e >= 0:
        home = tl.load(home_ptr + e)
        src = (
            tl.load(src_ptrs + home // LOCAL).to(tl.pointer_type(tl.int32))
            + (home % LOCAL) * row_words
        )
        for start in range(
            tl.program_id(0) * BLOCK, row_words, tl.num_programs(0) * BLOCK
        ):
            offs = start + tl.arange(0, BLOCK)
            tl.store(
                dst_ptr + offs,
                tl.load(src + offs, mask=offs < row_words),
                mask=offs < row_words,
            )


def plan_expert_split(
    topk_ids,
    expert_home,
    expert_map,
    rank,
    world_size,
    *,
    max_splits,
    overhead_routes,
    min_routes,
    max_routes,
    route_counts=None
):
    """(main_ids, received, live_ids, receivers) for global ``topk_ids`` [T, top_k].

    ``expert_home[e]`` = owner * num_local + slot. A route of e from token t >= thr[e] moves to the
    rank r with ``receivers[r] == e``: dropped from ``main_ids`` (local slots), listed in
    ``received`` there; ``live_ids`` >= 0 marks every route this rank computes.
    """
    num_tokens, top_k = topk_ids.shape
    num_experts = expert_home.numel()
    ids = topk_ids.contiguous()
    dev = ids.device
    tokens_per_block = triton.cdiv(num_tokens, TOKEN_BLOCKS)
    hist = torch.empty((TOKEN_BLOCKS, num_experts), dtype=torch.int32, device=dev)
    _hist_kernel[(TOKEN_BLOCKS,)](
        ids, hist, ids.numel(), tokens_per_block * top_k, E=num_experts, BLOCK=1024
    )
    thr = torch.empty(num_experts, dtype=torch.int32, device=dev)
    receivers = torch.empty(world_size, dtype=torch.int32, device=dev)
    _plan_kernel[(1,)](
        hist,
        expert_home,
        expert_map,
        route_counts,
        thr,
        receivers,
        tokens_per_block,
        num_tokens,
        overhead_routes,
        min_routes,
        max_routes,
        E=num_experts,
        R=world_size,
        NB=TOKEN_BLOCKS,
        LOCAL=num_experts // world_size,
        SPLITS=max_splits,
        num_warps=8,
    )
    main_ids, live_ids = (torch.empty_like(ids, dtype=torch.int32) for _ in range(2))
    received = (
        torch.empty(4, dtype=torch.int32, device=dev),
        torch.empty(max_routes, dtype=torch.int32, device=dev),
    )
    _split_map_kernel[(TOKEN_BLOCKS,)](
        ids,
        hist,
        expert_map,
        thr,
        receivers,
        rank,
        main_ids,
        live_ids,
        received[1],
        received[0],
        tokens_per_block * top_k,
        ids.numel(),
        TOPK=top_k,
        E=num_experts,
        NB=TOKEN_BLOCKS,
        BLOCK=1024,
    )
    return main_ids, received, live_ids, receivers


def pull_expert(src_ptrs, dst, receivers, expert_home, rank, num_local, max_ctas):
    """Copy the expert this rank receives (if any) from its owner: ``src_ptrs[r]`` is the address of
    rank r's [num_local, ...] tensor (peer-mapped), ``dst`` holds one expert's row."""
    words = dst.view(torch.int32).view(-1)
    grid = (min(max_ctas, triton.cdiv(words.numel(), 4096)),)
    _pull_kernel[grid](
        src_ptrs,
        words,
        receivers,
        expert_home,
        rank,
        words.numel(),
        LOCAL=num_local,
        BLOCK=4096,
    )
