"""Expert replicas in decode and verify (Muse Spark): a batch's routes of a replicated expert go to one
copy.

Here every rank chooses, from the batch's routes and by the same integer arithmetic, which copy of each
replicated expert computes all of that expert's routes in this batch, so each (token, expert) pair is still
computed exactly once, on one rank.

``small`` is the single-launch small align's: the routes of other ranks form a leading bucket of ``-1``
blocks and every bucket is in route order, so with idle edges the result is the small align's, bit for bit.
Otherwise the routes of other ranks are left out (``ignore_invalid_expert``) and, as in the stock multi-block
align, the order of an expert's routes follows atomics.
"""

from __future__ import annotations

from typing import Sequence

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

ROUNDS = 2
SMALL_ROUTES = 64
MAX_ROUTES = 2048


if triton is not None:

    @triton.jit(do_not_specialize=["numel", "rank"])
    def _decode_routes_kernel(
        ids_ptr,
        local_ptr,
        sorted_ptr,
        expert_ids_ptr,
        total_ptr,
        cursor_ptr,
        edge_phys_ptr,
        edge_rank_ptr,
        replica_rank_ptr,
        replica_phys_ptr,
        numel,
        rank,
        BLOCK: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        SLOTS: tl.constexpr,
        PER: tl.constexpr,
        NP: tl.constexpr,
        NE: tl.constexpr,
        NR: tl.constexpr,
        NBINS: tl.constexpr,
        NLB: tl.constexpr,
        BCH: tl.constexpr,
        NFILL: tl.constexpr,
        ROUNDS: tl.constexpr,
        SMALL: tl.constexpr,
        USE_GDC: tl.constexpr = False,
    ):
        if USE_GDC:
            # Consumer side of the router top-k that produced the ids.
            tl.extra.cuda.gdc_wait()
        offs = tl.arange(0, NP)
        live = offs < numel
        ids = tl.load(ids_ptr + offs, mask=live, other=-1)
        # The Marlin blocks of each expert and of each rank's primaries.
        hist = tl.histogram(tl.where((ids >= 0) & (ids < NUM_EXPERTS), ids, NUM_EXPERTS), NBINS)
        bins = tl.arange(0, NBINS)
        blocks = tl.where(bins < NUM_EXPERTS, (hist + BLOCK - 1) // BLOCK, 0)
        ranks = tl.arange(0, NR)
        if NBINS % SLOTS == 0 and SLOTS & (SLOTS - 1) == 0:
            load = tl.gather(tl.sum(tl.reshape(blocks, (NBINS // SLOTS, SLOTS)), axis=1), ranks, 0)
        else:
            load = tl.sum(tl.where((bins // SLOTS)[:, None] == ranks[None, :], blocks[:, None], 0), axis=0)
        # The choice, the same arithmetic on every rank.
        edges = tl.arange(0, NE)
        phys = tl.load(edge_phys_ptr + edges)
        prank = tl.load(edge_rank_ptr + edges)
        qrank = tl.load(replica_rank_ptr + edges)
        rphys = tl.load(replica_phys_ptr + edges)
        cost = tl.where(phys >= 0, tl.gather(blocks, tl.maximum(phys, 0), 0), 0)
        on = edges < 0
        for _ in tl.static_range(ROUNDS):
            lp = tl.gather(load, prank, 0)
            ok = (~on) & (cost > 0) & (tl.gather(load, qrank, 0) + cost < lp)
            before = (edges[None, :] < edges[:, None]) & (qrank[None, :] == qrank[:, None]) & ok[None, :]
            ok = ok & (tl.sum(before.to(tl.int32), axis=1) == 0)
            move = tl.where(ok, cost, 0)
            gain = tl.where(qrank[:, None] == ranks[None, :], move[:, None], 0)
            shed = tl.where(prank[:, None] == ranks[None, :], move[:, None], 0)
            load += tl.sum(gain - shed, axis=0)
            on = on | ok
        # Each route's copy, and its slot on this rank: the primaries' as the stock expert map has
        # them, then replica j of rank r at physical id NUM_EXPERTS + PER * r + j (-1 elsewhere).
        if NP <= NBINS:
            hit = (ids[:, None] == phys[None, :]) & on[None, :]
            g = ids + tl.sum(tl.where(hit, (rphys - phys)[None, :], 0), axis=1)
        else:
            dest = tl.sum(tl.where((bins[:, None] == phys[None, :]) & on[None, :], (rphys - phys)[None, :], 0), axis=1)
            g = ids + tl.where(ids >= 0, tl.gather(dest, tl.maximum(ids, 0), 0), 0)
        mine = (g >= 0) & (g < NUM_EXPERTS) & (g // SLOTS == rank)
        held = (g >= NUM_EXPERTS) & ((g - NUM_EXPERTS) // PER == rank)
        loc = tl.where(mine, g - rank * SLOTS, tl.where(held, SLOTS + g - NUM_EXPERTS - rank * PER, -1))
        tl.store(local_ptr + offs, loc, mask=live)
        # The alignment: bucket = local id + 1, the last bucket is the padding lanes'.
        bucket = tl.where(live, loc + 1, NLB - 1)
        lb = tl.arange(0, NLB)
        count = tl.where(lb == NLB - 1, 0, tl.histogram(bucket, NLB))
        if not SMALL:
            count = tl.where(lb == 0, 0, count)
        padded = (count + BLOCK - 1) // BLOCK * BLOCK
        first = tl.cumsum(padded, axis=0) - padded
        total = tl.sum(padded, axis=0)
        tl.store(total_ptr, total)
        rows = tl.arange(0, BCH)
        for b0 in range(0, total, BCH * BLOCK):
            at = b0 + rows * BLOCK
            inside = (at[:, None] >= first[None, :]) & (at[:, None] < (first + padded)[None, :])
            tl.store(expert_ids_ptr + at // BLOCK, tl.sum(tl.where(inside, lb[None, :] - 1, 0), axis=1), mask=at < total)
        # The padding first, then the routes over it. The barrier keeps a later warp's fill from
        # overtaking a store of a route to the same address.
        fill = tl.arange(0, NFILL)
        for f in range(0, total, NFILL):
            tl.store(sorted_ptr + f + fill, tl.zeros([NFILL], dtype=tl.int32) + numel, mask=f + fill < total)
        if SMALL:
            same = (bucket[None, :] == bucket[:, None]) & (offs[None, :] < offs[:, None])
            pos = tl.sum(same.to(tl.int32), axis=1)
            pos += tl.gather(first, bucket, 0)
            tl.debug_barrier()
            tl.store(sorted_ptr + pos, offs, mask=live)
        else:
            tl.store(cursor_ptr + lb, first)
            tl.debug_barrier()
            keep = live & (bucket > 0)
            pos = tl.atomic_add(cursor_ptr + bucket, 1, mask=keep)
            tl.store(sorted_ptr + pos, offs, mask=keep)
        if USE_GDC:
            tl.extra.cuda.gdc_launch_dependents()


def _use_pdl() -> bool:
    try:
        from sglang.kernels.jit.utils import is_arch_support_pdl
    except ImportError:
        return False
    return is_arch_support_pdl()


def replica_slot_map(num_experts: int, num_ranks: int, per_rank: int, rank: int) -> list:
    """The local slot of every physical id as the kernel computes it (lever d12's ``prefill_expert_map``)."""
    slots = num_experts // num_ranks
    out = [-1] * (num_experts + num_ranks * per_rank)
    out[rank * slots:(rank + 1) * slots] = range(slots)
    out[num_experts + rank * per_rank:num_experts + (rank + 1) * per_rank] = range(slots, slots + per_rank)
    return out


def replica_decode_routes(topk_ids: torch.Tensor, split, rank: int, block_size: int, num_experts: int, small: bool):
    """``(local_ids, sorted_token_ids, expert_ids, num_tokens_post_padded)`` of the global ids
    ``topk_ids``."""
    if triton is None:
        raise RuntimeError("the replica decode routes need Triton")
    ids = topk_ids.to(torch.int32).contiguous()
    numel = ids.numel()
    if not 0 < numel <= MAX_ROUTES or (small and numel > SMALL_ROUTES):
        raise ValueError(f"replica decode routes take 1 to {MAX_ROUTES} routes, the small contract to {SMALL_ROUTES}")
    if numel < num_experts + 1:
        padded = numel * block_size
    else:
        padded = numel + (num_experts + 1) * (block_size - 1)
    padded = (padded + 3) // 4 * 4
    device = ids.device
    sorted_ids = torch.empty((padded,), dtype=torch.int32, device=device)
    expert_ids = torch.empty((triton.cdiv(padded, block_size),), dtype=torch.int32, device=device)
    total = torch.empty((1,), dtype=torch.int32, device=device)
    per_rank = split.num_edges // split.num_ranks
    lbuckets = triton.next_power_of_2(split.slots_per_rank + per_rank + 2)
    cursor = torch.empty((lbuckets,), dtype=torch.int32, device=device)
    local = torch.empty_like(ids)
    width = triton.next_power_of_2(max(numel, 2))
    pdl = {"USE_GDC": True, "launch_pdl": True} if _use_pdl() else {}
    _decode_routes_kernel[(1,)](
        ids,
        local,
        sorted_ids,
        expert_ids,
        total,
        cursor,
        split.primary_phys,
        split.primary_rank,
        split.replica_rank,
        split.replica_phys,
        numel,
        rank,
        BLOCK=block_size,
        NUM_EXPERTS=num_experts,
        SLOTS=split.slots_per_rank,
        PER=per_rank,
        NP=width,
        NE=split.num_edges,
        NR=split.num_ranks,
        NBINS=triton.next_power_of_2(num_experts + 1),
        NLB=lbuckets,
        BCH=64,
        NFILL=min(triton.next_power_of_2(padded), 8192),
        ROUNDS=ROUNDS,
        SMALL=bool(small),
        num_warps=1 if small else 8 if width <= 1024 else 16,
        **pdl,
    )
    return local, sorted_ids, expert_ids, total


def decode_choice(
    counts: Sequence[int],
    primary_phys: Sequence[int],
    primary_rank: Sequence[int],
    replica_rank: Sequence[int],
    slots_per_rank: int,
    num_ranks: int,
    block_size: int,
    rounds: int = ROUNDS,
) -> list:
    """Which edges give their expert's routes to the replica (1) or keep them (0): the kernel's arithmetic."""
    blocks = [(int(n) + block_size - 1) // block_size for n in counts]
    load = [0] * num_ranks
    for e, b in enumerate(blocks):
        load[e // slots_per_rank] += b
    cost = [blocks[p] if 0 <= p < len(blocks) else 0 for p in primary_phys]
    on = [0] * len(cost)
    for _ in range(rounds):
        ok, taken = [], set()
        for k, c in enumerate(cost):
            p, q = int(primary_rank[k]), int(replica_rank[k])
            if not on[k] and c > 0 and load[q] + c < load[p] and q not in taken:
                ok.append(k)
                taken.add(q)
        for k in ok:
            load[int(primary_rank[k])] -= cost[k]
            load[int(replica_rank[k])] += cost[k]
            on[k] = 1
    return on


__all__ = [
    "MAX_ROUTES",
    "ROUNDS",
    "SMALL_ROUTES",
    "decode_choice",
    "replica_decode_routes",
    "replica_slot_map",
]
