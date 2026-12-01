"""Per-forward split of replicated experts between their two copies (Muse Spark)."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

BLOCK = 1024
CHUNK = 64
PASSES = 4


if triton is not None:

    @triton.jit(do_not_specialize=["n_routes"])
    def _count_kernel(
        ids_ptr,
        n_routes,
        edge_phys_ptr,
        block_edge_ptr,
        block_rank_ptr,
        BLOCK: tl.constexpr,
        NE: tl.constexpr,
        NR: tl.constexpr,
        SLOTS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        live = offs < n_routes
        ids = tl.load(ids_ptr + offs, mask=live, other=-1)
        edges = tl.arange(0, NE)
        phys = tl.load(edge_phys_ptr + edges)
        hit = (ids[:, None] == phys[None, :]).to(tl.int32)
        tl.store(block_edge_ptr + pid * NE + edges, tl.sum(hit, axis=0))
        ranks = tl.arange(0, NR)
        owner = tl.where(ids >= 0, ids // SLOTS, -1)
        own = (owner[:, None] == ranks[None, :]).to(tl.int32)
        tl.store(block_rank_ptr + pid * NR + ranks, tl.sum(own, axis=0))

    @triton.jit(do_not_specialize=["n_blocks"])
    def _balance_kernel(
        block_edge_ptr,
        block_rank_ptr,
        n_blocks,
        edge_rank_ptr,
        replica_rank_ptr,
        prefix_ptr,
        share_ptr,
        NE: tl.constexpr,
        NR: tl.constexpr,
        CHUNK: tl.constexpr,
        PASSES: tl.constexpr,
    ):
        edges = tl.arange(0, NE)
        ranks = tl.arange(0, NR)
        rows = tl.arange(0, CHUNK)
        carry = tl.zeros([NE], dtype=tl.int32)
        load = tl.zeros([NR], dtype=tl.int32)
        for start in range(0, n_blocks, CHUNK):
            b = start + rows
            live = b < n_blocks
            e = tl.load(
                block_edge_ptr + b[:, None] * NE + edges[None, :],
                mask=live[:, None],
                other=0,
            )
            before = tl.cumsum(e, axis=0) - e + carry[None, :]
            tl.store(
                prefix_ptr + b[:, None] * NE + edges[None, :], before, mask=live[:, None]
            )
            carry += tl.sum(e, axis=0)
            r = tl.load(
                block_rank_ptr + b[:, None] * NR + ranks[None, :],
                mask=live[:, None],
                other=0,
            )
            load += tl.sum(r, axis=0)
        n = carry
        p = tl.load(edge_rank_ptr + edges)
        q = tl.load(replica_rank_ptr + edges)
        # The even split first: each replica takes floor(n / 2) of its expert.
        half = n // 2
        load -= tl.sum(tl.where(p[:, None] == ranks[None, :], half[:, None], 0), axis=0)
        load += tl.sum(tl.where(q[:, None] == ranks[None, :], half[:, None], 0), axis=0)
        x = n - half
        for it in tl.static_range(PASSES * NE):
            sel = edges == (it % NE)
            nk = tl.sum(tl.where(sel, n, 0), axis=0)
            xk = tl.sum(tl.where(sel, x, 0), axis=0)
            pk = tl.sum(tl.where(sel, p, 0), axis=0)
            qk = tl.sum(tl.where(sel, q, 0), axis=0)
            lp = tl.sum(tl.where(ranks == pk, load, 0), axis=0) - xk
            lq = tl.sum(tl.where(ranks == qk, load, 0), axis=0) - (nk - xk)
            d = tl.minimum(tl.maximum(lq - lp + nk, 0), 2 * nk)
            xn = d // 2
            load = tl.where(ranks == pk, lp + xn, load)
            load = tl.where(ranks == qk, lq + nk - xn, load)
            x = tl.where(sel, xn, x)
        tl.store(share_ptr + edges, x)

    @triton.jit(do_not_specialize=["n_routes"])
    def _remap_kernel(
        ids_ptr,
        out_ptr,
        n_routes,
        edge_phys_ptr,
        replica_phys_ptr,
        prefix_ptr,
        share_ptr,
        BLOCK: tl.constexpr,
        NE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        live = offs < n_routes
        ids = tl.load(ids_ptr + offs, mask=live, other=-1)
        edges = tl.arange(0, NE)
        phys = tl.load(edge_phys_ptr + edges)
        hit = (ids[:, None] == phys[None, :]).to(tl.int32)
        before = (
            tl.cumsum(hit, axis=0)
            - hit
            + tl.load(prefix_ptr + pid * NE + edges)[None, :]
        )
        share = tl.load(share_ptr + edges)
        rep = tl.load(replica_phys_ptr + edges)
        moved = (hit > 0) & (before >= share[None, :])
        delta = tl.sum(tl.where(moved, rep[None, :] - ids[:, None], 0), axis=1)
        tl.store(out_ptr + offs, ids + delta, mask=live)


class ReplicaSplit:
    """The split of one layer: its edges as device tensors, and the three launches."""

    def __init__(
        self,
        *,
        primary_phys: Sequence[int],
        primary_rank: Sequence[int],
        replica_rank: Sequence[int],
        replica_phys: Sequence[int],
        num_ranks: int,
        slots_per_rank: int,
        device,
    ) -> None:
        num_edges = len(primary_phys)
        if num_edges & (num_edges - 1) or num_ranks & (num_ranks - 1):
            raise ValueError("replica edges and ranks must be powers of two")
        if not (len(primary_rank) == len(replica_rank) == len(replica_phys) == num_edges):
            raise ValueError("replica edge lists differ in length")

        def tensor(values):
            return torch.tensor(list(values), dtype=torch.int32, device=device)

        self.primary_phys = tensor(primary_phys)
        self.primary_rank = tensor(primary_rank)
        self.replica_rank = tensor(replica_rank)
        self.replica_phys = tensor(replica_phys)
        self.num_edges = num_edges
        self.num_ranks = num_ranks
        self.slots_per_rank = slots_per_rank

    def __call__(
        self, topk_ids: torch.Tensor, return_shares: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if triton is None:
            raise RuntimeError("the replica split needs Triton")
        ids = topk_ids.to(torch.int32).contiguous()
        n_routes = ids.numel()
        n_blocks = max(1, triton.cdiv(n_routes, BLOCK))
        device = ids.device
        block_edge = torch.empty((n_blocks, self.num_edges), dtype=torch.int32, device=device)
        block_rank = torch.empty((n_blocks, self.num_ranks), dtype=torch.int32, device=device)
        prefix = torch.empty((n_blocks, self.num_edges), dtype=torch.int32, device=device)
        share = torch.empty((self.num_edges,), dtype=torch.int32, device=device)
        out = torch.empty_like(ids)
        _count_kernel[(n_blocks,)](
            ids,
            n_routes,
            self.primary_phys,
            block_edge,
            block_rank,
            BLOCK=BLOCK,
            NE=self.num_edges,
            NR=self.num_ranks,
            SLOTS=self.slots_per_rank,
        )
        _balance_kernel[(1,)](
            block_edge,
            block_rank,
            n_blocks,
            self.primary_rank,
            self.replica_rank,
            prefix,
            share,
            NE=self.num_edges,
            NR=self.num_ranks,
            CHUNK=CHUNK,
            PASSES=PASSES,
        )
        _remap_kernel[(n_blocks,)](
            ids,
            out,
            n_routes,
            self.primary_phys,
            self.replica_phys,
            prefix,
            share,
            BLOCK=BLOCK,
            NE=self.num_edges,
        )
        return (out, share) if return_shares else out


def balance_shares(
    edge_counts: Sequence[int],
    rank_loads: Sequence[int],
    primary_rank: Sequence[int],
    replica_rank: Sequence[int],
    passes: int = PASSES,
) -> list:
    """The routes each primary keeps, from the counts: the balance kernel's arithmetic in Python ints."""
    n = [int(v) for v in edge_counts]
    load = [int(v) for v in rank_loads]
    p = [int(v) for v in primary_rank]
    q = [int(v) for v in replica_rank]
    for k in range(len(n)):
        load[p[k]] -= n[k] // 2
        load[q[k]] += n[k] // 2
    x = [n[k] - n[k] // 2 for k in range(len(n))]
    for it in range(passes * len(n)):
        k = it % len(n)
        lp = load[p[k]] - x[k]
        lq = load[q[k]] - (n[k] - x[k])
        d = min(max(lq - lp + n[k], 0), 2 * n[k])
        xn = d // 2
        load[p[k]] = lp + xn
        load[q[k]] = lq + n[k] - xn
        x[k] = xn
    return x


def split_reference(
    topk_ids: torch.Tensor,
    *,
    primary_phys: Sequence[int],
    primary_rank: Sequence[int],
    replica_rank: Sequence[int],
    replica_phys: Sequence[int],
    num_ranks: int,
    slots_per_rank: int,
    passes: int = PASSES,
) -> Tuple[torch.Tensor, list]:
    """``ReplicaSplit`` in torch: the new ids and the primaries' shares."""
    flat = topk_ids.reshape(-1).to(torch.int64)
    phys = torch.tensor(list(primary_phys), dtype=torch.int64, device=flat.device)
    hit = flat[:, None] == phys[None, :]
    counts = hit.sum(0).tolist()
    owner = torch.where(flat >= 0, flat // slots_per_rank, torch.full_like(flat, -1))
    loads = [int((owner == r).sum()) for r in range(num_ranks)]
    share = balance_shares(counts, loads, primary_rank, replica_rank, passes)
    before = hit.to(torch.int64).cumsum(0) - hit.to(torch.int64)
    moved = hit & (before >= torch.tensor(share, device=flat.device)[None, :])
    rep = torch.tensor(list(replica_phys), dtype=torch.int64, device=flat.device)
    new = flat + torch.where(moved, rep[None, :] - flat[:, None], torch.zeros_like(hit, dtype=torch.int64)).sum(1)
    return new.view(topk_ids.shape).to(torch.int32), share


def rank_routes(
    ids: torch.Tensor, num_experts: int, num_ranks: int, replicas_per_rank: int = 1
) -> torch.Tensor:
    """Routes each rank computes for physical ids, primaries and replicas: [num_ranks] int64."""
    flat = ids.reshape(-1).to(torch.int64)
    per_rank = num_experts // num_ranks
    owner = torch.where(
        flat < num_experts, flat // per_rank, (flat - num_experts) // replicas_per_rank
    )
    return torch.bincount(owner, minlength=num_ranks)


__all__ = [
    "BLOCK",
    "CHUNK",
    "PASSES",
    "ReplicaSplit",
    "balance_shares",
    "rank_routes",
    "split_reference",
]
