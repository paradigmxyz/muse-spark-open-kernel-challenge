import torch
import triton
import triton.language as tl

from sglang.kernels.ops.communication.muse_spark_ep_live_pull import (
    DESC_WIDTH,
    MAX_TENSORS,
)

COUNT_BLOCK = 4096
_NO_RANK = tl.constexpr(3.0e38)
_SCAN = tl.constexpr(64)
_KEY = tl.constexpr(1 << 24)
_FAR = tl.constexpr(1 << 62)
SPLIT_SWEEPS = tl.constexpr(8)
_DESC = tl.constexpr(DESC_WIDTH)


def _check_pow2(**sizes) -> None:
    bad = {k: n for k, n in sizes.items() if n < 1 or n & (n - 1)}
    if bad:
        raise ValueError(f"live EP replicas need powers of two: {bad}")


@triton.jit
def _count_kernel(ids_ptr, num_ids, counts_ptr, E: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + i, mask=i < num_ids, other=-1)
    n = tl.histogram(tl.where((ids >= 0) & (ids < E), ids, E), 2 * E)
    b = tl.arange(0, 2 * E)
    tl.atomic_add(counts_ptr + b, n, mask=(b < E) & (n > 0), sem="relaxed")


@triton.jit
def _greedy(cnt, E: tl.constexpr, R: tl.constexpr, L: tl.constexpr, GIVE: tl.constexpr):
    e = tl.arange(0, E)
    r = tl.arange(0, R)
    home = e // L
    share = cnt.to(tl.float32)
    loads = tl.sum(tl.where(home[None, :] == r[:, None], share[None, :], 0.0), 1)
    rep = e < 0
    rep_rank = tl.full([E], -1, tl.int32)
    free = tl.full([R], 1, tl.int32)
    gave = tl.zeros([R], tl.int32)
    for _ in tl.static_range(R):
        h = tl.argmax(tl.where(gave < GIVE, loads, -1.0), 0)
        cand = tl.where((home == h) & ~rep & (cnt > 0), share, -1.0)
        pick = tl.argmax(cand, 0)
        light = tl.where((free > 0) & (r != h), loads, _NO_RANK)
        lo = tl.argmin(light, 0)
        load_h = tl.sum(tl.where(r == h, loads, 0.0), 0)
        load_lo = tl.min(light, 0)
        ok = (tl.max(cand, 0) > 0) & (load_lo < load_h)
        ok = ok & (tl.sum(tl.where(r == h, gave, 0), 0) < GIVE)
        moved = tl.where(ok, tl.minimum(tl.max(cand, 0), (load_h - load_lo) * 0.5), 0.0)
        share = tl.where(e == pick, share - moved, share)
        loads += tl.where(r == lo, moved, 0.0) - tl.where(r == h, moved, 0.0)
        rep = rep | ((e == pick) & ok)
        rep_rank = tl.where((e == pick) & ok, lo, rep_rank)
        free -= ((r == lo) & ok).to(tl.int32)
        gave += ((r == h) & ok).to(tl.int32)
    return rep, rep_rank


@triton.jit
def _fill(rows, loads, hold, R: tl.constexpr):
    r = tl.arange(0, R)
    tie = (rows[None, :] == rows[:, None]) & (r[None, :] < r[:, None])
    order = tl.sum(((rows[None, :] > rows[:, None]) | tie).to(tl.int32), 1)
    amt = tl.zeros([R, R], tl.int32)
    for _ in range(SPLIT_SWEEPS):
        for p in tl.static_range(R):
            sel = (order == p)[:, None]
            loads -= tl.sum(tl.where(sel, amt, 0), 0)
            n = tl.sum(tl.where(order == p, rows, 0), 0)
            live = tl.sum(tl.where(sel, hold, 0), 0) > 0
            key = loads * R + r
            ahead = live[None, :] & (key[None, :] < key[:, None])
            pos = tl.sum(ahead.to(tl.int32), 1)
            f = loads * pos - tl.sum(tl.where(ahead, loads[None, :], 0), 1)
            k = tl.maximum(tl.sum((live & (f <= n)).to(tl.int32), 0), 1)
            first = live & (pos < k)
            n += tl.sum(tl.where(first, loads, 0), 0)
            new = tl.where(first, n // k - loads + (pos < n % k).to(tl.int32), 0)
            loads += new
            amt = tl.where(sel, new[None, :], amt)
    return amt


@triton.jit(do_not_specialize=["me"])
def _choose_kernel(
    counts_ptr, table_ptr, desc_ptr, words_ptr, resident_ptr, me, num_tensors,
    E: tl.constexpr, R: tl.constexpr, L: tl.constexpr, GIVE: tl.constexpr,
    T: tl.constexpr,
):  # fmt: skip
    e = tl.arange(0, E)
    r = tl.arange(0, R)
    cnt = tl.load(counts_ptr + e)
    tl.store(counts_ptr + e, tl.zeros([E], tl.int32))
    home = e // L
    rep, rep_rank = _greedy(cnt, E, R, L, GIVE)
    idx = tl.cumsum(rep.to(tl.int32), 0) - 1
    mine = tl.where(home == me, e - me * L, -1)
    col0 = tl.where(rep, idx, R + home)
    col1 = tl.where(rep, -1, mine)
    col2 = tl.where(rep, tl.where(rep_rank == me, L, mine), -1)
    rows = tl.where(
        r[None, :] == 0, col0[:, None], tl.where(r[None, :] == 1, col1[:, None], 0)
    )
    rows = tl.where(r[None, :] == 2, col2[:, None], rows)
    tl.store(table_ptr + r, tl.where(r == 0, 2 * R, tl.where(r < 3, -1, 0)))
    tl.store(table_ptr + (1 + e[:, None]) * R + r[None, :], rows)
    held = rep[:, None] & (
        (home[:, None] == r[None, :]) | (rep_rank[:, None] == r[None, :])
    )
    mark = held.to(tl.int32) * (1 + (r[None, :] == me).to(tl.int32))
    hold = tl.sum(
        tl.where(idx[:, None, None] == r[None, :, None], mark[:, None, :], 0), 0
    )
    size = tl.sum(tl.where(rep[:, None] & (idx[:, None] == r), cnt[:, None], 0), 0)
    base = tl.sum(tl.where(~rep[:, None] & (home[:, None] == r), cnt[:, None], 0), 0)
    amt = _fill(size, base, hold, R)
    cum = tl.cumsum(amt, 1)
    lo = tl.sum(tl.where(hold == 2, cum - amt, 0), 1)[:, None]
    hi = tl.sum(tl.where(hold == 2, cum, 0), 1)[:, None]
    span = tl.where(r == 0, lo, tl.where(r == 1, hi, 0))
    tl.store(table_ptr + (1 + E + r[:, None]) * R + r[None, :], span)
    recv = (rep & (rep_rank == me)).to(tl.int32)
    _write_pull(
        desc_ptr, words_ptr, resident_ptr, tl.argmax(recv, 0), tl.max(recv, 0) > 0,
        num_tensors, L, T,
    )  # fmt: skip


@triton.jit
def _write_pull(
    desc_ptr, words_ptr, resident_ptr, want, got, num_tensors, L: tl.constexpr,
    T: tl.constexpr,
):  # fmt: skip
    resident = tl.load(resident_ptr)
    go = got & (want != resident)
    t = tl.arange(0, T)
    live = t < num_tensors
    words = tl.load(words_ptr + t, mask=live, other=0)
    holder = want // L
    row = desc_ptr + t * _DESC
    tl.store(row, t.to(tl.int64), mask=live)
    tl.store(row + 1, tl.full([T], 0, tl.int64) + holder, mask=live)
    tl.store(row + 2, (want - holder * L).to(tl.int64) * words, mask=live)
    tl.store(row + 3, L * words, mask=live)
    tl.store(row + 4, tl.where(go, words, 0), mask=live)
    tl.store(resident_ptr, tl.where(go, want, resident))


def ep_live_choose(
    topk_ids, counts, table, desc, words, resident, rank: int, local: int, give: int
) -> torch.Tensor:
    n, (E, R) = topk_ids.numel(), (counts.numel(), table.shape[1])
    _check_pow2(E=E, R=R)
    if R < 4 or local * R != E or tuple(table.shape) != (E + 1 + R, R):
        raise ValueError(f"need EP >= 4, E = local x EP, table [E + 1 + EP, EP]: {R}")
    if desc.shape[0] > MAX_TENSORS:
        raise ValueError(f"the pull handles up to {MAX_TENSORS} tensors")
    grid = (triton.cdiv(n, COUNT_BLOCK),)
    _count_kernel[grid](topk_ids, n, counts, E, COUNT_BLOCK, num_warps=8)
    _choose_kernel[(1,)](
        counts, table, desc, words, resident, rank, desc.shape[0], E, R, local, give,
        MAX_TENSORS, num_warps=4,
    )  # fmt: skip
    return table


@triton.jit(do_not_specialize=["me"])
def _tick_kernel(
    step_ptr, hist_ptr, replica_ptr, next_ptr, desc_ptr, words_ptr, resident_ptr,
    me, num_tensors, EVERY: tl.constexpr, E: tl.constexpr, R: tl.constexpr,
    L: tl.constexpr, GIVE: tl.constexpr, T: tl.constexpr,
):  # fmt: skip
    lyr = tl.program_id(0)
    step = tl.load(step_ptr + lyr)
    tl.store(step_ptr + lyr, step + 1)
    r = tl.arange(0, R)
    e = tl.arange(0, E)
    replica = tl.load(replica_ptr + lyr * R + r)
    if step % EVERY == 1:
        tl.store(replica_ptr + lyr * R + r, tl.load(next_ptr + lyr * R + r))
    desc_ptr += lyr * num_tensors * _DESC
    if (step % EVERY == 0) & (step > 0):
        cnt = tl.load(hist_ptr + lyr * E + e)
        tl.store(hist_ptr + lyr * E + e, tl.zeros([E], tl.int32))
        rep, rep_rank = _greedy(cnt, E, R, L, GIVE)
        nxt = tl.max(tl.where(rep_rank[None, :] == r[:, None], e[None, :], -1), 1)
        tl.store(next_ptr + lyr * R + r, nxt)
        tl.store(replica_ptr + lyr * R + r, tl.where(nxt == replica, replica, -1))
        want = tl.sum(tl.where(r == me, nxt, 0), 0)
        _write_pull(
            desc_ptr, words_ptr, resident_ptr + lyr, want, want >= 0, num_tensors,
            L, T,
        )  # fmt: skip
    else:
        t = tl.arange(0, T)
        tl.store(
            desc_ptr + t * _DESC + 4, tl.zeros([T], tl.int64), mask=t < num_tensors
        )


def ep_live_tick(
    step, hist, replica, nxt, desc, words, resident, rank, local, give, every
) -> None:
    (n, E), R = hist.shape, replica.shape[1]
    _tick_kernel[(n,)](
        step, hist, replica, nxt, desc, words, resident, rank, desc.shape[1], every,
        E, R, local, give, MAX_TENSORS, num_warps=4,
    )  # fmt: skip


SPLIT_BLOCK = 64


@triton.jit
def _replica_count_kernel(
    ids_ptr, table_ptr, counts_ptr, num_ids, R: tl.constexpr, N: tl.constexpr
):
    i = tl.program_id(0) * N + tl.arange(0, N)
    ids = tl.load(ids_ptr + i, mask=i < num_ids, other=-1)
    c = tl.arange(0, 4 * R)
    n = tl.histogram(tl.load(table_ptr + (ids + 1) * R), 4 * R)
    tl.store(counts_ptr + tl.program_id(0) * (2 * R + 1) + c, n, mask=c <= 2 * R)


@triton.jit(do_not_specialize=["num_tokens", "num_blocks"])
def _replica_split_kernel(
    ids_ptr, table_ptr, span_ptr, counts_ptr, out_ptr, num_tokens, num_blocks,
    R: tl.constexpr, K: tl.constexpr, STEP: tl.constexpr,
):  # fmt: skip
    ncat, r = 2 * R + 1, tl.arange(0, R)
    x = tl.load(span_ptr + r[:, None] * R + tl.arange(0, 2)[None, :]).to(tl.int64)
    best = tl.full([R, 2], _FAR, tl.int64)
    carry = tl.zeros([R], tl.int64)
    for b in range(0, num_blocks + 1, _SCAN):
        step = b + tl.arange(0, _SCAN)
        c = tl.load(
            counts_ptr + step[:, None] * ncat + r[None, :],
            mask=(step < num_blocks)[:, None],
            other=0,
        ).to(tl.int64)
        cb = carry[None, :] + tl.cumsum(c, 0) - c
        d = tl.abs(cb[:, :, None] - x[None]) * _KEY + step[:, None, None]
        far = step[:, None, None] > num_blocks
        best = tl.minimum(best, tl.min(tl.where(far, _FAR, d), 0))
        carry += tl.sum(c, 0)
    lo, hi = tl.split(tl.minimum(best % _KEY * STEP, num_tokens).to(tl.int32))
    t = tl.program_id(0) * STEP + tl.arange(0, STEP)
    i = t[:, None] * K + tl.arange(0, K)[None, :]
    row = (tl.load(ids_ptr + i, mask=t[:, None] < num_tokens, other=-1) + 1) * R
    cat = tl.load(table_ptr + row)
    inside = tl.zeros([STEP, K], tl.int32)
    for e in tl.static_range(R):
        e_lo = tl.sum(tl.where(r == e, lo, 0), 0)
        e_hi = tl.sum(tl.where(r == e, hi, 0), 0)
        inside += ((cat == e) & (t[:, None] >= e_lo) & (t[:, None] < e_hi)).to(tl.int32)
    slot = tl.load(table_ptr + row + 1 + inside)
    tl.store(out_ptr + i, slot, mask=t[:, None] < num_tokens)


def replica_local_ids(topk_ids: torch.Tensor, slot_table: torch.Tensor) -> torch.Tensor:
    (num_tokens, top_k), width = topk_ids.shape, slot_table.shape[1]
    _check_pow2(top_k=top_k, R=width)
    blocks = triton.cdiv(num_tokens, SPLIT_BLOCK)
    counts = topk_ids.new_empty(blocks, 2 * width + 1)
    _replica_count_kernel[(blocks,)](
        topk_ids, slot_table, counts, topk_ids.numel(), width, SPLIT_BLOCK * top_k
    )
    out = torch.empty_like(topk_ids)
    _replica_split_kernel[(blocks,)](
        topk_ids, slot_table, slot_table[-width:], counts, out, num_tokens, blocks,
        width, top_k, SPLIT_BLOCK, num_warps=1,
    )  # fmt: skip
    return out
