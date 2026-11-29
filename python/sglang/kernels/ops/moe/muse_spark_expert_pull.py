"""Per-forward expert replicas for expert-parallel NVFP4 MoE layers at prefill sizes.

Every rank routes every token, so all compute the same plan without
communication: up to R of the costliest experts, each with a host (the
least-loaded other rank with a free slot) and the share q / Q of its routes
(by token hash) the host computes from BF16 slots expanded from the home's
NVFP4 weights over NVLink. Only the rank whose partial sum a route joins changes.

Per-step redundant experts: DeepSeek-V3 report (arXiv:2412.19437, 3.4); split
between replicas: Lina (USENIX ATC 2023). Related open upstream pull request
sgl-project/sglang#49728 (resident replicas for small batches; no code taken).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.marlin_nvfp4_dense import (
    DEQUANT_K_TILES,
    _marlin_fp4_row_pairs,
)

# Fraction steps of a replica's rows; a power of two (hash bits).
PULL_SPLIT_STEPS = 16
# Golden-ratio (Weyl) multiplier of the token hash.
_TOKEN_HASH_MUL = 0x9E3779B1
# Least gain of a replica in cost units (0.0175 us each): about the HBM time of
# writing one expanded expert (96 MiB at 3 TB/s); balanced routing pulls nothing.
PULL_MIN_GAIN = 2048
# Charged to the host per expansion: its GEMMs ran about 100 us slower beside
# one 4096 x 4096 expert read over NVLink on Hopper.
PULL_HOST_COST = 6144
_HISTOGRAM_BLOCK = 8192
_ASSIGN_BLOCK = 1024


@triton.jit
def _dense_cost(n):
    pad = ((n + 127) // 128) * 128
    return tl.where(n > 0, 10 * n + 7 * (pad - n), 0)


@triton.jit
def _route_histogram_kernel(ids_ptr, counts_ptr, n_routes, NUM_EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    # Block histogram, then one integer atomic per expert (order-free).
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + offs, mask=offs < n_routes, other=-1)
    ok = (ids >= 0) & (ids < NUM_EXPERTS)
    hist = tl.histogram(tl.where(ok, ids, 0), NUM_EXPERTS)
    bins = tl.arange(0, NUM_EXPERTS)
    hist = hist - tl.where(bins == 0, tl.sum((~ok).to(tl.int32), axis=0), 0)
    tl.atomic_add(counts_ptr + bins, hist, mask=hist > 0, sem="relaxed")


@triton.jit
def _pull_plan_kernel(
    counts_ptr,  # [E] int32 routes per expert
    enabled_ptr,  # [1] int32, 0: no replicas
    rank,
    rep_of_ptr,  # out [E] int32: replica index of each expert, or -1
    rep_ptr,  # out [RP, 4] int32: expert, host, slot, q
    pull_src_ptr,  # out [XP] int32: expert expanded into this rank's slot j, or -1
    gs13_all_ptr,  # [E] global scales (W13, then W2)
    gs2_all_ptr,
    gs13_ext_ptr,  # [LOCAL + X]: slots LOCAL.. written here
    gs2_ext_ptr,
    gs13_ptr,  # [LOCAL] the layer's scales now, copied to 0..LOCAL
    gs2_ptr,
    E: tl.constexpr, EP: tl.constexpr, LOCAL: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, CP: tl.constexpr,
    X: tl.constexpr, XP: tl.constexpr, Q: tl.constexpr, QP: tl.constexpr, MIN_GAIN: tl.constexpr,
    HOST_COST: tl.constexpr,
):
    e_idx = tl.arange(0, E)
    r_idx = tl.arange(0, EP)
    i_idx = tl.arange(0, RP)
    q_idx = tl.arange(0, QP)
    big = 1 << 60
    counts = tl.load(counts_ptr + e_idx).to(tl.int64)
    load = tl.sum(tl.reshape(_dense_cost(counts), (EP, LOCAL)), axis=1)  # [EP]
    load2 = 2 * load  # selection: half of an expert moves
    free = tl.full((EP,), X, tl.int32)
    enabled = tl.load(enabled_ptr) != 0
    rep_e = tl.full((RP,), -1, tl.int32)
    rep_host = tl.full((RP,), -1, tl.int32)
    rep_slot = tl.full((RP,), -1, tl.int32)
    rep_q = tl.zeros((RP,), tl.int32)
    n_reps = tl.sum(tl.zeros((RP,), tl.int32), axis=0)
    # Candidates: the CP experts with the most routes, lowest id on ties.
    key = tl.where(enabled & (counts > 0), counts * E + (E - 1 - e_idx), -1)
    top = tl.reshape(tl.sort(key, descending=True), (E // CP, CP))
    row = tl.arange(0, E // CP)[:, None]
    cands = tl.max(tl.where(row == 0, top, -1), axis=0)  # [CP]
    c_idx = tl.arange(0, CP)
    for c in range(CP):
        k = tl.sum(tl.where(c_idx == c, cands, 0), axis=0)
        kc = tl.where(k >= 0, k, 0)
        e = (E - 1 - kc % E).to(tl.int32)
        n = kc // E
        h = _dense_cost(n)
        home = e // LOCAL
        cand = (free > 0) & (r_idx != home)
        host = tl.argmin(tl.where(cand, load2, big), axis=0, tie_break_left=True).to(tl.int32)
        take = (n_reps < R) & (k >= 0) & (tl.sum(cand.to(tl.int32), axis=0) > 0)
        load2 = tl.where(take & (r_idx == home), load2 - h, load2)
        load2 = tl.where(take & (r_idx == host), load2 + h, load2)
        slot = X - tl.sum(tl.where(r_idx == host, free, 0), axis=0)
        free = tl.where(take & (r_idx == host), free - 1, free)
        # Split: the q / Q minimising max(home, host + pull cost).
        l1 = tl.sum(tl.where(r_idx == home, load, 0), axis=0) - h
        l2 = tl.sum(tl.where(r_idx == host, load, 0), axis=0)
        m = (n * q_idx + Q // 2) // Q
        v = tl.maximum(l1 + _dense_cost(n - m), l2 + _dense_cost(m) + tl.where(m > 0, HOST_COST, 0))
        v = tl.where(q_idx <= Q, v, big)
        q = tl.argmin(v, axis=0, tie_break_left=True).to(tl.int32)
        q = tl.where(take & (l1 + h - tl.min(v, axis=0) >= MIN_GAIN), q, 0)
        mq = (n * q + Q // 2) // Q
        load = tl.where(take & (r_idx == home), l1 + _dense_cost(n - mq), load)
        load = tl.where(
            take & (r_idx == host), l2 + _dense_cost(mq) + tl.where(mq > 0, HOST_COST, 0), load
        )
        at = take & (i_idx == n_reps)
        rep_e = tl.where(at, e, rep_e)
        rep_host = tl.where(at, host, rep_host)
        rep_slot = tl.where(at, slot, rep_slot)
        rep_q = tl.where(at, q, rep_q)
        n_reps = n_reps + take.to(tl.int32)
    tl.store(rep_ptr + i_idx * 4 + 0, rep_e)
    tl.store(rep_ptr + i_idx * 4 + 1, rep_host)
    tl.store(rep_ptr + i_idx * 4 + 2, rep_slot)
    tl.store(rep_ptr + i_idx * 4 + 3, rep_q)
    tl.store(rep_of_ptr + e_idx, tl.full((E,), -1, tl.int32))
    tl.debug_barrier()  # scatter after the reset
    tl.store(rep_of_ptr + tl.where(rep_e >= 0, rep_e, 0), i_idx, mask=rep_e >= 0)
    # This rank's slots: expert to expand, global scales.
    j_idx = tl.arange(0, XP)
    mine = (rep_host == rank) & (rep_q > 0)
    sel = mine[None, :] & (rep_slot[None, :] == j_idx[:, None])
    src = tl.max(tl.where(sel, rep_e[None, :], -1), axis=1)  # [XP]
    tl.store(pull_src_ptr + j_idx, src, mask=j_idx < X)
    srcc = tl.where(src >= 0, src, 0)
    g13 = tl.load(gs13_all_ptr + srcc, mask=j_idx < X)
    g2 = tl.load(gs2_all_ptr + srcc, mask=j_idx < X)
    tl.store(gs13_ext_ptr + LOCAL + j_idx, g13, mask=(j_idx < X) & (src >= 0))
    tl.store(gs2_ext_ptr + LOCAL + j_idx, g2, mask=(j_idx < X) & (src >= 0))
    l_idx = tl.arange(0, LOCAL)
    tl.store(gs13_ext_ptr + l_idx, tl.load(gs13_ptr + l_idx))
    tl.store(gs2_ext_ptr + l_idx, tl.load(gs2_ptr + l_idx))


@triton.jit
def _pull_assign_kernel(
    ids_ptr,  # [T * TOPK] int32 global expert ids
    out_ptr,  # [T * TOPK] int32 this rank's local ids (-1: not this rank's)
    rep_of_ptr, rep_ptr, n_routes, rank,
    TOPK: tl.constexpr, LOCAL: tl.constexpr, Q: tl.constexpr, HASH_MUL: tl.constexpr, BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inb = offs < n_routes
    e = tl.load(ids_ptr + offs, mask=inb, other=-1)
    valid = inb & (e >= 0)
    ec = tl.where(valid, e, 0)
    local = tl.where(valid & (ec // LOCAL == rank), ec % LOCAL, -1)
    ri = tl.load(rep_of_ptr + ec, mask=valid, other=-1)
    has = valid & (ri >= 0)
    ric = tl.where(has, ri, 0)
    host = tl.load(rep_ptr + ric * 4 + 1, mask=has, other=-1)
    slot = tl.load(rep_ptr + ric * 4 + 2, mask=has, other=0)
    q = tl.load(rep_ptr + ric * 4 + 3, mask=has, other=0)
    tok = (offs // TOPK).to(tl.uint32)
    hsh = ((tok * HASH_MUL) >> 16) & (Q - 1)
    moved = has & (hsh.to(tl.int32) < q)
    local = tl.where(moved, tl.where(host == rank, LOCAL + slot, -1), local)
    tl.store(out_ptr + offs, local, mask=inb)


@triton.jit
def _pull_dequant_kernel(
    src_table_ptr,  # [EP, 4] int64 addresses: W13 codes, scales, W2 codes, scales
    pull_src_ptr,  # [X] int32 global expert per slot, or -1
    out_ptr,  # slot 0 of the replica slots ([X, N, K] BF16)
    size_n, size_k,
    MATRIX: tl.constexpr,  # 0: W13, 1: W2
    LOCAL: tl.constexpr, K_TILES: tl.constexpr,
):
    # marlin_nvfp4_dense's decode; the source address comes from the table.
    slot = tl.program_id(2)
    e = tl.load(pull_src_ptr + slot)
    if e < 0:
        return
    home = e // LOCAL
    local = (e % LOCAL).to(tl.int64)
    q_addr = tl.load(src_table_ptr + home * 4 + 2 * MATRIX)
    s_addr = tl.load(src_table_ptr + home * 4 + 2 * MATRIX + 1)
    q_ptr = q_addr.to(tl.pointer_type(tl.int32))
    s_ptr = s_addr.to(tl.pointer_type(tl.uint8))
    n_tile = tl.program_id(0)
    kt = tl.program_id(1) * K_TILES + tl.arange(0, K_TILES)[:, None, None, None]
    nh = tl.arange(0, 8)[None, :, None, None]
    t = tl.arange(0, 4)[None, None, :, None]
    j = tl.arange(0, 4)[None, None, None, :]
    q_base = q_ptr + local * (size_k // 16) * (size_n * 2)
    word = (kt * (size_n // 64) + n_tile) * 128 + nh * 16 + t * 4 + j
    q = tl.load(q_base + word).to(tl.uint32, bitcast=True)
    s_base = s_ptr + local * (size_k // 16) * size_n
    n0 = n_tile * 64 + j * 16 + nh
    pairs = tl.join(
        _marlin_fp4_row_pairs(q, s_base, kt, n0, size_n, 0),
        _marlin_fp4_row_pairs(q, s_base, kt, n0, size_n, 1),
    )
    pairs = tl.reshape(tl.permute(pairs, (3, 5, 1, 0, 4, 2)), (64, K_TILES * 8))
    rows = n_tile * 64 + tl.arange(0, 64)[:, None]
    cols = tl.program_id(1) * (K_TILES * 8) + tl.arange(0, K_TILES * 8)[None, :]
    out = out_ptr + slot.to(tl.int64) * size_n * size_k
    out = out.to(tl.pointer_type(tl.uint32))
    tl.store(out + rows.to(tl.int64) * (size_k // 2) + cols, pairs)


@triton.jit
def _peer_checksum_kernel(addr_ptr, out_ptr, n_words, BLOCK: tl.constexpr):
    p = tl.load(addr_ptr).to(tl.pointer_type(tl.int32))
    acc = tl.zeros((BLOCK,), tl.int64)
    for i in range(0, n_words, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        acc += tl.load(p + offs, mask=offs < n_words, other=0).to(tl.int64)
    tl.store(out_ptr, tl.sum(acc, axis=0))


def _pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


def _candidates(replicas: int) -> int:
    """Candidates: twice the replicas (some are skipped for lack of a host)."""
    return 2 * _pow2(replicas)


class ExpertPullPlan:
    """Per-layer buffers and launches of the plan, assignment and pull (allocated
    once: safe under CUDA graph capture)."""

    def __init__(
        self, *, num_experts: int, ep_size: int, rank: int, replicas: int, slots_per_rank: int,
        src_table: torch.Tensor, gs13_all: torch.Tensor, gs2_all: torch.Tensor, enabled: torch.Tensor,
    ) -> None:
        local = num_experts // ep_size
        assert local * ep_size == num_experts and ep_size & (ep_size - 1) == 0
        assert num_experts & (num_experts - 1) == 0 and local & (local - 1) == 0
        assert 0 < replicas <= ep_size * slots_per_rank and _candidates(replicas) <= num_experts
        device = src_table.device
        self.num_experts, self.ep_size, self.rank, self.local = num_experts, ep_size, rank, local
        self.replicas, self.slots = replicas, slots_per_rank
        self.src_table = src_table  # [EP, 4] int64
        self.gs13_all, self.gs2_all = gs13_all.contiguous(), gs2_all.contiguous()
        self.gs13_ext, self.gs2_ext = gs13_all.new_ones((2, local + slots_per_rank)).unbind()
        self.enabled = enabled
        i32 = torch.int32
        self.counts = torch.zeros(num_experts, dtype=i32, device=device)
        self.rep_of = torch.full((num_experts,), -1, dtype=i32, device=device)
        self.rep = torch.full((_pow2(replicas), 4), -1, dtype=i32, device=device)
        self.pull_src = torch.full((slots_per_rank,), -1, dtype=i32, device=device)

    def rebind(self, src_table: torch.Tensor, gs13_all: torch.Tensor, gs2_all: torch.Tensor) -> None:
        """New weights (a reload): update the tables in place, so captured graphs
        that hold this plan's buffers read the new ones."""
        self.src_table.copy_(src_table)
        self.gs13_all.copy_(gs13_all)
        self.gs2_all.copy_(gs2_all)

    def assign(self, topk_ids: torch.Tensor, gs13: torch.Tensor, gs2: torch.Tensor) -> torch.Tensor:
        """Histogram, plan and this rank's local ids for global ``topk_ids`` [T, K];
        ``gs*_ext`` (the GEMMs' scales) take the layer's own ``gs13`` / ``gs2``."""
        ids = topk_ids.reshape(-1)
        n = ids.numel()
        self.counts.zero_()
        _route_histogram_kernel[(triton.cdiv(n, _HISTOGRAM_BLOCK),)](
            ids, self.counts, n, NUM_EXPERTS=self.num_experts, BLOCK=_HISTOGRAM_BLOCK
        )
        _pull_plan_kernel[(1,)](
            self.counts, self.enabled, self.rank, self.rep_of, self.rep, self.pull_src,
            self.gs13_all, self.gs2_all, self.gs13_ext, self.gs2_ext, gs13, gs2,
            E=self.num_experts, EP=self.ep_size, LOCAL=self.local, R=self.replicas,
            RP=_pow2(self.replicas), CP=_candidates(self.replicas), X=self.slots,
            XP=_pow2(self.slots),
            Q=PULL_SPLIT_STEPS, QP=_pow2(PULL_SPLIT_STEPS + 1), MIN_GAIN=PULL_MIN_GAIN,
            HOST_COST=PULL_HOST_COST,
            num_warps=1,
        )
        out = torch.empty_like(topk_ids, dtype=torch.int32)
        _pull_assign_kernel[(triton.cdiv(n, _ASSIGN_BLOCK),)](
            ids, out, self.rep_of, self.rep, n, self.rank,
            TOPK=topk_ids.shape[-1], LOCAL=self.local, Q=PULL_SPLIT_STEPS,
            HASH_MUL=_TOKEN_HASH_MUL, BLOCK=_ASSIGN_BLOCK,
        )
        return out

    def pull(self, w13_slots: torch.Tensor, w2_slots: torch.Tensor) -> None:
        """Expand this rank's replicas into ``w13_slots`` / ``w2_slots`` ([X, N, K] BF16)."""
        for matrix, out in ((0, w13_slots), (1, w2_slots)):
            size_n, size_k = out.shape[1], out.shape[2]
            _pull_dequant_kernel[(size_n // 64, size_k // (16 * DEQUANT_K_TILES), self.slots)](
                self.src_table, self.pull_src, out, size_n, size_k,
                MATRIX=matrix, LOCAL=self.local, K_TILES=DEQUANT_K_TILES, num_warps=4,
            )


def peer_checksum(address: int, n_words: int, device: torch.device) -> int:
    """Sum of ``n_words`` int32 words at ``address`` (peer or local)."""
    addr = torch.tensor([address], dtype=torch.int64, device=device)
    out = torch.zeros(1, dtype=torch.int64, device=device)
    _peer_checksum_kernel[(1,)](addr, out, n_words, BLOCK=1024)
    return int(out.item())


__all__ = [
    "ExpertPullPlan",
    "PULL_MIN_GAIN",
    "PULL_SPLIT_STEPS",
    "peer_checksum",
]
