# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Patrick Steele <p@psteele.net>, <patrick@hyperprior.net>
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

"""History-lookup drafts and a two-leaf draft tree for DFlash speculative decoding (greedy requests only).

Each request's own tokens are indexed in 4-gram and 3-gram tables. Before a verify, the tail of the draft block may be
replaced by the tokens that followed an earlier match in the same request, and the verify rows may form a tree with at
most two leaves. Token ids only: every emitted token is still the target's greedy token. State is per request slot
(at most 256 MiB of tables per GPU) and is cleared by /flush_cache."""

import logging
from array import array
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_pin_memory_available

TRUST_PRIOR = (-2, -1, 1, 2)
_LOG = logging.getLogger(__name__)
_POINTERS = "slots_ptr prefix_lens_ptr counts_ptr anchors_ptr out_ptr draft_ptr ids_ptr scores_ptr parents positions".split()


@triton.jit
def _mix(key, token):
    return (key ^ token.to(tl.int64)) * 0x100000001B3


@triton.jit
def _bucket(key, TABLE_SIZE: tl.constexpr):
    return (key ^ (key >> 32)) & (TABLE_SIZE - 1)


@triton.jit
def _probe(table, h4, h3, c, TABLE_SIZE: tl.constexpr):
    b4 = (_bucket(h4, TABLE_SIZE) & -8) + c
    b3 = TABLE_SIZE + (_bucket(h3, TABLE_SIZE // 4) & -4) + c - 8
    return tl.load(table + tl.where(c < 8, b4, b3), c < 12, 0).to(tl.int64)


@triton.jit
def _at(vec, idx, want):
    return tl.sum(tl.where(idx == want, vec, 0), 0)


@triton.jit
def _ancestors(node, parent):
    paths = 1 << node
    for _ in tl.static_range(3):
        paths |= tl.gather(paths, parent, 0)
        parent = tl.gather(parent, parent, 0)
    return paths


@triton.jit
def _token_at(history, length, draft, pos, BLOCK: tl.constexpr):
    old = tl.load(history + pos, (pos >= 0) & (pos < length), -1)
    off = pos - length
    return tl.where(off < 0, old.to(tl.int64), tl.load(draft + off, (off >= 0) & (off < BLOCK), -2))


@triton.jit(do_not_specialize=["anchor_stride", "out_stride"], do_not_specialize_on_alignment=_POINTERS)
def _append_kernel(
    slots_ptr, prefix_lens_ptr, counts_ptr, anchors_ptr, anchor_stride, out_ptr, out_stride,
    history_ptr, table_ptr, lens_ptr, CAPACITY: tl.constexpr, TABLE_SIZE: tl.constexpr, LANES: tl.constexpr,
):
    row = tl.program_id(0)
    slot, start = tl.load(slots_ptr + row).to(tl.int64), tl.load(prefix_lens_ptr + row).to(tl.int64)
    lane = tl.program_id(1) * LANES + tl.arange(0, LANES)
    live = (slot >= 0) & (lane < tl.load(counts_ptr + row)) & (start + lane < CAPACITY)
    history = history_ptr + slot * CAPACITY
    key = tl.zeros((LANES,), tl.int64)
    key3, token = key, key
    for back in tl.static_range(3, -1, -1):
        k = lane - back
        old = tl.load(history + start + k, live & (k < 0) & (start + k >= 0), -1).to(tl.int64)
        new = tl.where(k == 0, tl.load(anchors_ptr + row * anchor_stride), tl.load(out_ptr + row * out_stride + k - 1, live & (k > 0), 0))
        token = tl.where(k < 0, old, new)
        key = _mix(key, token)
        if back < 3:
            key3 = _mix(key3, token)
    pos = start + lane
    tl.store(history + pos, token.to(tl.int32), mask=live)
    base = table_ptr + slot * (TABLE_SIZE * 5 // 4)
    tl.atomic_max(base + ((_bucket(key, TABLE_SIZE) & -8) | (pos & 7)), (pos + 1).to(tl.int32), mask=live & (pos >= 3))
    tl.atomic_max(base + TABLE_SIZE + ((_bucket(key3, TABLE_SIZE // 4) & -4) | (pos & 3)), (pos + 1).to(tl.int32), mask=live & (pos >= 2))
    if (tl.program_id(1) == 0) & (slot >= 0):
        length = tl.load(lens_ptr + slot)
        end = tl.minimum(start + tl.load(counts_ptr + row), CAPACITY)
        if (start <= length) & (length <= end):
            tl.store(lens_ptr + slot, end)


@triton.jit(do_not_specialize=["draft_stride"], do_not_specialize_on_alignment=_POINTERS)
def _splice_kernel(
    slots_ptr, prefix_lens_ptr, draft_ptr, draft_stride, history_ptr, table_ptr, lens_ptr,
    trust_ptr, records_ptr, cursors_ptr, copy_ids,
    CAPACITY: tl.constexpr, TABLE_SIZE: tl.constexpr, BLOCK: tl.constexpr, LANES: tl.constexpr,
    ids_ptr=None, scores_ptr=None, parents=None, positions=None,
):
    row = tl.program_id(0)
    slot, length = tl.load(slots_ptr + row).to(tl.int64), tl.load(prefix_lens_ptr + row).to(tl.int64)
    if parents is not None:
        n8 = tl.arange(0, 8)
        tl.store(parents + row * 8 + n8, n8)
    if (slot < 0) | (tl.load(lens_ptr + slot, slot >= 0, -1) != length):
        return
    history, draft, trust = history_ptr + slot * CAPACITY, draft_ptr + row * draft_stride, trust_ptr + slot * 24
    records = records_ptr + slot * ((BLOCK - 1) * 4)
    for index in range(BLOCK - 1):
        rec = records + index * 4
        kind = tl.load(rec + 3)
        if (kind >= 0) & (tl.load(rec) <= length):
            truth = _token_at(history, length, draft, tl.load(rec), BLOCK)
            step = (truth == tl.load(rec + 1)).to(tl.int32) - (truth == tl.load(rec + 2)).to(tl.int32)
            tl.store(trust + kind, tl.minimum(tl.maximum(tl.load(trust + kind) + step, -4), 4))
        tl.store(rec + 3, -1)
    lanes, cands, slots = tl.arange(0, 32), tl.arange(0, 16), tl.arange(0, LANES)
    draft_vec = tl.load(draft + slots) if LANES == BLOCK else tl.load(draft + slots, slots < BLOCK, -3)
    base, lag = table_ptr + slot * (TABLE_SIZE * 5 // 4), tl.load(cursors_ptr + slot)
    c_lt = cands[None, :] < cands[:, None]
    z = length * 0
    source, match_len, evidence = z, z, z
    scanning = slot >= 0
    for anchor in range(BLOCK - 1):
        end, drafted, tpos = length + anchor, tl.load(draft + anchor + 1), slots - anchor - 1
        if scanning & (match_len < 3):
            key, key3 = z, z
            for back in tl.static_range(3, -1, -1):
                tok = _token_at(history, length, draft, end - back, BLOCK)
                key = _mix(key, tok)
                if back < 3:
                    key3 = _mix(key3, tok)
            found = tl.where((cands == 12) & (lag > 0), end + 1 - lag, _probe(base, key, key3, cands, TABLE_SIZE))
            dup = tl.max(((found[:, None] == found[None, :]) & c_lt).to(tl.int64), 1)
            usable = (found > 0) & (found <= length) & (dup == 0)
            earlier = found[:, None] - 1 - lanes[None, :]
            same = tl.load(history + earlier, usable[:, None] & (earlier >= 0), -3) == _token_at(history, length, draft, end - lanes, BLOCK)[None, :]
            run = tl.min(tl.where(same, 32, lanes[None, :]), 1).to(tl.int64)
            matched = tl.where(run > 0, tl.maximum(run, tl.sum(same.to(tl.int64), 1) - 8), 0)
            usable &= matched >= 3
            props = _token_at(history, length, draft, found, BLOCK)
            rj_tok = _token_at(history, length, draft, found[:, None] + tpos[None, :], BLOCK)
            cand_rj = tl.sum((usable[:, None] & (tpos[None, :] > 0) & (rj_tok == draft_vec[None, :])).to(tl.int64), 1)
            rank = ((props == drafted).to(tl.int64) << 46) + (cand_rj << 40) + (matched << 32)
            best = tl.max(tl.where(usable, rank + found, 0), 0)
            source, match_len, best_rj = best & 0xFFFFFFFF, (best >> 32) & 0xFF, (best >> 40) & 0x3F
            chosen = _token_at(history, length, draft, source, BLOCK)
            rival = usable & (props != chosen) & (matched * 2 >= match_len) & (cand_rj >= best_rj)
            occ = tl.sum((usable & (cands < 12)).to(tl.int64), 0)
            evidence = (1 - tl.max(rival.to(tl.int64), 0)) * (1 + (occ >= 2).to(tl.int64))
        else:
            evidence = length * 0 + 1
        if scanning & (source > 0):
            lag = end + 1 - source
            prop = _token_at(history, length, draft, source, BLOCK)
            if prop == drafted:
                source += 1
                match_len += 1
            else:
                kind = (match_len >= 8).to(tl.int64) + (match_len >= 16).to(tl.int64) + (match_len >= 32).to(tl.int64) + 4 * evidence
                rj_hits = tl.sum(((tpos > 0) & (_token_at(history, length, draft, source + tpos, BLOCK) == draft_vec)).to(tl.int64))
                if rj_hits > 0:
                    kind += 12
                rec = records + anchor * 4
                tl.store(rec, end + 1)
                tl.store(rec + 1, prop)
                tl.store(rec + 2, drafted)
                tl.store(rec + 3, kind)
                if tl.load(trust + kind) > 0:
                    stop = BLOCK
                    if copy_ids is not None:
                        ids = tl.load(copy_ids + (row * (BLOCK - 1) + anchor) * 16 + cands)
                        stop = tl.where(tl.max(((ids == prop) | (ids == -2)).to(tl.int32), 0) != 0, BLOCK, anchor + 1)
                    for k in range(anchor + 1, stop):
                        tl.store(draft + k, _token_at(history, length, draft, source + k - anchor - 1, BLOCK))
                    scanning = slot < 0
                source, match_len = z, z
    tl.store(cursors_ptr + slot, lag)
    if parents is not None:
        weak = tl.load(copy_ids + (row * 7 + n8) * 16, n8 < 7, 0) == -2
        if (tl.sum(weak.to(tl.int32), 0) == 0) & (length + 8 <= CAPACITY):
            _bounded_tree(row, length, draft, history, base, ids_ptr, scores_ptr, parents, positions, TABLE_SIZE)


@triton.jit
def _bounded_tree(row, root, draft, history, table, ids_ptr, scores_ptr, parents, positions, TABLE_SIZE: tl.constexpr):
    n8, c16, back = tl.arange(0, 8), tl.arange(0, 16), tl.arange(0, 32)
    p16, z8, z16 = c16 // 2, n8 * 0, c16 * 0
    reach = tl.full((16,), -1.0, tl.float64)
    offered, states = z16, z16
    levels, links, paths, used = z8, z8, z8, z8
    tokens = z8 + tl.load(draft).to(tl.int32)
    finite, forked = root >= 0, root < 0
    z0 = tl.zeros((), tl.int32)
    state, depth, path = z0, z0, z0
    mass = tl.full((), 1.0, tl.float64)
    for cur in range(7):
        which = (path >> (3 * tl.minimum(back, 7))) & 7
        past = root + depth - back
        old = tl.load(history + past, (past >= 0) & (past < root), -1)
        suffix = tl.where(back <= depth, tl.gather(tokens, which, 0), old)
        h4, h3 = root * 0, root * 0
        for j in tl.static_range(3, -1, -1):
            tok = _at(suffix, back, j)
            h4 = _mix(h4, tok)
            if j < 3:
                h3 = _mix(h3, tok)
        end = _probe(table, h4, h3, c16, TABLE_SIZE) - 1
        past = end[:, None] - back[None, :]
        earlier = tl.load(history + past, (past >= 0) & (past < root), -3)
        match = tl.min(tl.where(earlier == suffix[None, :], 32, back[None, :]), 1)
        valid = (end >= 2) & (end < root) & (match >= 3)
        nxt = _token_at(history, root, draft, end + 1, 1).to(tl.int32)
        key = (match.to(tl.int64) << 32) + end + 1
        best = tl.max(tl.where(valid, key, 0), 0)
        n, pos = (best >> 32).to(tl.int32), best & 0xFFFFFFFF
        best_id = tl.max(tl.where(valid & (key == best), nxt, -1), 0)
        unique = (best != 0) & (tl.max((valid & (nxt != best_id) & (2 * match >= n)).to(tl.int32), 0) == 0)
        off = (row * 7 + depth) * 16
        ids = tl.load(ids_ptr + off + c16).to(tl.int32)
        z = tl.load(scores_ptr + (off + tl.maximum(state, 0)) * 16 + c16)
        matched = tl.max(tl.where(valid[:, None] & (nxt[:, None] == ids[None, :]), match[:, None], 0), 0)
        boost = tl.where(unique & (ids == best_id), 1.5 + 0.5 * (root + 1 - pos > 2047), 0.25)
        z += boost * tl.log2(tl.maximum(matched, 1).to(tl.float32))
        ok = tl.abs(z) < float("inf")
        finite &= tl.min(ok.to(tl.int32), 0) != 0
        z = tl.where(ok, z, 0.0)
        w = tl.exp((z - tl.max(z, 0)) / 1.25)
        w *= 0.967 / tl.sum(w, 0)
        hi = (w[:, None] > w[None, :]) | ((w[:, None] == w[None, :]) & (c16[:, None] < c16[None, :]))
        w = tl.where(tl.sum(hi.to(tl.int32), 0) < 3, w, -1.0)
        prob = tl.where(state >= 0, w.to(tl.float64), tl.where(c16 == 0, 0.25, -1.0).to(tl.float64))
        novel = unique & ((state < 0) | ((n >= 6) & (tl.max((ids == best_id).to(tl.int32), 0) == 0)))
        prob = tl.where((state < 0) & novel & (ids == best_id), -1.0, prob)
        extra = tl.where(novel, tl.where(state < 0, 0.9, 0.7 * (1.0 - 2.0 / tl.maximum(n, 1).to(tl.float64))), -1.0)
        for k in tl.static_range(2):
            top = tl.max(prob, 0)
            tok = tl.min(tl.where(prob == top, ids, 0x7FFFFFFF), 0)
            i = tl.min(tl.where((prob == top) & (ids == tok), c16, 16), 0)
            take = (extra > top) | ((extra == top) & (best_id <= tok))
            sk = c16 == 2 * cur + k
            reach = tl.where(sk, tl.maximum(top, extra) * mass, reach)
            offered = tl.where(sk, tl.where(take, best_id, tok), offered)
            states = tl.where(sk, tl.where(take, -1, i), states)
            extra = tl.where(take, -1.0, extra)
            prob = tl.where((c16 == i) & ~take, -1.0, prob)
        mass = tl.max(reach, 0)
        ties = reach == mass
        d = tl.gather(levels, p16, 0)
        depth = tl.min(tl.where(ties, d, 8), 0)
        owner = tl.min(tl.where(ties & (d == depth), p16, 8), 0)
        win = tl.min(tl.where(ties & (p16 == owner), c16, 16), 0)
        state, tok = _at(states, c16, win), _at(offered, c16, win)
        depth += 1
        path = (_at(paths, n8, owner) << 3) | (cur + 1)
        forked |= _at(used, n8, owner) > 0
        used += (n8 == owner).to(tl.int32)
        reach = tl.where((c16 == win) | (forked & (tl.gather(used, p16, 0) != 0)), -1.0, reach)
        is_new = n8 == cur + 1
        paths, tokens = tl.where(is_new, path, paths), tl.where(is_new, tok, tokens)
        levels, links = tl.where(is_new, depth, levels), tl.where(is_new, owner, links)
    if not finite:
        return
    first = (_at(_ancestors(n8, links), n8, tl.argmax(levels, 0)) >> n8) & 1
    pref = tl.cumsum(first, 0)
    order = tl.where(first != 0, pref - 1, tl.sum(first, 0) + n8 - pref)
    tl.store(draft + order, tokens)
    tl.store(positions + row * 8 + order, root + levels)
    tl.store(parents + row * 8 + order, tl.where(n8 == 0, 0, tl.gather(order, links, 0) + 1))


@triton.jit(do_not_specialize=["stride"])
def _tree_accept_kernel(
    cands, preds, parents, prefixes, reqs, table, stride, ordered, acc, comm, bonus, out, lens, wmask,
):
    row, col = tl.program_id(0), tl.arange(0, 8)
    off = row * 8 + col
    ids, pred = tl.load(cands + off), tl.load(preds + off)
    p = tl.maximum(tl.load(parents + off) - 1, 0)
    bad = tl.sum(tl.where((col != 0) & (ids != tl.gather(pred, p, 0)), 1 << col, 0), 0)
    paths = _ancestors(col, p)
    mask = tl.max(tl.where((paths & bad) == 0, paths, 0), 0)
    keep = (mask >> col) & 1
    cnt, ord_ = tl.sum(keep, 0), tl.cumsum(keep, 0)
    rank = tl.where(keep != 0, ord_ - 1, cnt + col - ord_)
    pfx = tl.load(prefixes + row)
    slots = table + tl.load(reqs + row).to(tl.int64) * stride + pfx
    locs = tl.load(slots + col)
    tl.debug_barrier()
    tl.store(slots + rank, locs)
    tl.store(ordered + row * 8 + rank, locs)
    tl.store(parents + off, col)
    tail = tl.gather(ids, (rank + 1) % 8, 0)
    tl.store(out + row * 8 + rank, tl.where(keep != 0, pred, tl.where(rank < 7, tail, 0)))
    tl.store(acc + row, cnt - 1)
    tl.store(comm + row, cnt)
    tl.store(bonus + row, tl.sum(tl.where((keep != 0) & (rank == cnt - 1), pred, 0), 0))
    tl.store(lens + row, pfx + cnt)
    tl.store(wmask + row, ~mask)


class DFlashHistoryLookup:
    def __init__(self, *, device, block_size: int, capacity: int, num_slots: int, copy_ids=None):
        device = torch.device(device)
        self._block_size, self._copy_ids = block_size, copy_ids
        self._lanes = triton.next_power_of_2(block_size)
        self._capacity, self._table_size = capacity, 4 * triton.next_power_of_2(capacity)
        fit = min(num_slots, (256 << 20) // (4 * capacity + 5 * self._table_size))
        if fit < num_slots:
            _LOG.warning("DFLASH history lookup: %d of %d slots fit 256 MiB", fit, num_slots)
        if not fit:
            self.splice = self.commit = self.commit_extend = self.clear = lambda *a: None
            return
        self._num_slots = num_slots = fit
        self._pin = device.type == "cuda" and is_pin_memory_available(device)
        z = lambda *s, dtype=torch.int64: torch.zeros(s, dtype=dtype, device=device)
        self._history, self._table = z(num_slots, capacity, dtype=torch.int32), z(num_slots, self._table_size * 5 // 4, dtype=torch.int32)
        self._lens, self._cursors = z(num_slots), z(num_slots)
        lo = [b + s for s in (-2, 0, 2) for b in TRUST_PRIOR]
        hi = [max(1, b + s) if s >= 0 else b + s for s in (-2, 0, 2) for b in TRUST_PRIOR]
        self._prior = torch.tensor(lo + hi, dtype=torch.int32, device=device)
        self._trust, self._records = z(num_slots, len(self._prior), dtype=torch.int32), z(num_slots, block_size - 1, 4)
        self._sids = torch.arange(num_slots, dtype=torch.int64, device=device)
        self.clear()
        self._warm_up()

    def _reset(self, s):
        for t in (self._lens, self._table, self._history, self._cursors):
            t[s].zero_()
        self._trust[s].copy_(self._prior)
        self._records[s].fill_(-1)

    def clear(self):
        self._reset(slice(None))
        self._slot_of, self._free_slots, self._owners = {}, list(range(self._num_slots)), [None] * self._num_slots
        self._rids, self._ext, self._slots = (), set(), self._lens[:0]

    def _warm_up(self):
        req = SimpleNamespace(rid=object(), origin_input_ids=array("q", [0] * 4), output_ids=[])
        lens, draft = self._lens[:1] + 4, self._lens.new_zeros((1, self._block_size))
        self.splice([req], lens, draft)
        if self._copy_ids is not None and self._block_size == 8:
            ids, p = draft.new_zeros((1, 7, 16)), draft.int()
            self.stage_tree([req], lens, draft, ids, ids.new_zeros((1, 7, 16, 16), dtype=torch.float32), p, draft.clone())
            _tree_accept_kernel.warmup(draft, draft, p, lens, lens, self._history, 8, draft, p, p, lens, draft, lens, p, grid=(1,), num_warps=1)
        self.commit([req], lens, draft[:, 0], draft, torch.ones_like(lens, dtype=torch.int32))
        self.clear()

    def _upload(self, values: array) -> torch.Tensor:
        host = torch.frombuffer(values, dtype=torch.int64)
        return (host.pin_memory() if self._pin else host).to(self._lens.device, non_blocking=self._pin)

    def _append(self, slots, prefix_lens, counts, anchors, out_tokens, max_count, lanes):
        _append_kernel[(slots.shape[0], triton.cdiv(max_count, lanes))](
            slots, prefix_lens, counts, anchors, anchors.stride(0), out_tokens, out_tokens.stride(0),
            self._history, self._table, self._lens, self._capacity, self._table_size, lanes,
        )

    def _seed(self, slot, start, tokens):
        n = tokens.numel()
        self._append(self._sids[slot : slot + 1], start, torch.full_like(start, n), tokens[:1], tokens[1:].view(1, -1), n, 256)

    def _admit(self, req, batched, upto=None) -> int:
        if self._free_slots:
            slot = self._free_slots.pop()
        else:
            idle = [k for k in self._slot_of if k not in batched]
            if not idle:
                return -1
            slot = self._slot_of.pop(idle[0])
        self._owners[slot] = req
        self._reset(slot)
        lim = self._capacity if upto is None else min(upto, self._capacity)
        if lim <= 0:
            return slot
        head = req.origin_input_ids[:lim]
        new = head if isinstance(head, array) and head.typecode == "q" else array("q", head)
        tail = req.output_ids if upto is not None else req.output_ids[:-1]
        if tail and len(new) < lim:
            new.extend(tail[: lim - len(new)])
        if new:
            tok = self._upload(new)
            self._seed(slot, tok.new_zeros(1), tok)
        return slot

    def commit_extend(self, reqs, seq_lens, input_ids, extend_lens):
        active = {id(r) for r in reqs} | {id(r) for r in self._rids} | self._ext
        self._ext, off = set(), 0
        for row, (req, cnt) in enumerate(zip(reqs, extend_lens, strict=True)):
            if not cnt:
                continue
            slot = self._slot_of.pop(id(req), None)
            if slot is None:
                slot = self._admit(req, active, upto=req.prefix_len)
            if slot >= 0:
                self._slot_of[id(req)] = slot
                self._ext.add(id(req))
                self._seed(slot, seq_lens[row : row + 1] - cnt, input_ids[off : off + cnt])
            off += cnt

    def _slots_for(self, reqs) -> torch.Tensor:
        if len(reqs) == len(self._rids) and all(a is b for a, b in zip(reqs, self._rids)):
            return self._slots
        keys = [id(r) for r in reqs]
        self._ext.difference_update(keys)
        batched, slots = set(keys) | self._ext, array("q")
        for req, key in zip(reqs, keys):
            slot = self._slot_of.pop(key, None)
            if slot is None:
                slot = self._admit(req, batched)
            if slot >= 0:
                self._slot_of[key] = slot
            slots.append(slot)
        self._rids = tuple(reqs)
        s0 = slots[0] if len(slots) == 1 else -1
        self._slots = self._sids[s0 : s0 + 1] if s0 >= 0 else self._upload(slots)
        return self._slots

    def bind_tree(self, w):
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
        mr = w.model_runner
        g, b, mc = mr.decode_cuda_graph_runner, mr.attn_backend, mr.model_config
        ls = getattr(b, "tree_verify_layers", {})
        if (g and hasattr(self, "_history") and getattr(w._draft_sampler, "tree_scores", None) is not None
            and w._use_fused_kv_materialize and w._fused_kv_helper and w._resolve_direct_context_cache()
            and not (w.lilicorr or get_global_experts_capturer() or g.enable_pdmux or g.enable_two_batch_overlap
                     or g.attention_graph_variants or mr.lora_manager or mc.model_is_mrope
                     or w._need_mamba_verify_commit or get_parallel().attn_dp_enabled)
            and all(len(ls.get(n, ())) == mc.num_attention_layers for n in g.capture_bs)):
            self._req_table = mr.req_to_token_pool.req_to_token
            if w._target_tp_rank == 0:
                _LOG.info("DFLASH bounded two-leaf verification enabled")
            return b._tree_parents
    def stage_step(self, w, batch, vfb, draft_out, prefix_lens, draft_tokens, positions_2d):
        s, si = w._draft_sampler, batch.sampling_info
        # Only captured graphs carry tree metadata, so mixed extends verify linearly at the same width.
        if (w._tree_parents is not None and draft_out.can_run_graph and batch.riders is None
                and w._fused_kv_helper and w.model_runner.decode_cuda_graph_runner.can_run_graph(vfb)
                and w._can_skip_verify_logits(batch, si)):
            parents = w._tree_parents[: prefix_lens.shape[0]]
            self.stage_tree(batch.reqs, prefix_lens, draft_tokens, s.candidate_out, s.tree_scores, parents, positions_2d)
            return parents
        if not batch.has_grammar and (si is None or si.is_all_greedy):
            self.splice(batch.reqs, prefix_lens, draft_tokens)

    def stage_tree(self, reqs, prefix_lens, draft, ids, scores, parents, positions):
        self.splice(reqs, prefix_lens, draft, (ids, scores, parents, positions))

    def splice(self, reqs, prefix_lens, draft_tokens, tree=()):
        _splice_kernel[(len(reqs),)](
            self._slots_for(reqs), prefix_lens, draft_tokens, draft_tokens.stride(0),
            self._history, self._table, self._lens, self._trust, self._records, self._cursors,
            self._copy_ids, self._capacity, self._table_size, self._block_size, self._lanes, *tree,
        )

    def accept_tree(self, cands, preds, parents, prefixes, reqs, loc, acc, comm, bonus, out, lens):
        wmask, ordered, table = torch.empty_like(comm), torch.empty_like(loc), self._req_table
        _tree_accept_kernel[(cands.shape[0],)](cands, preds, parents, prefixes, reqs, table, table.stride(0), ordered, acc, comm, bonus, out, lens, wmask, num_warps=1)
        return wmask, ordered

    def commit(self, reqs, prefix_lens, anchors, out_tokens, commit_lens):
        self._append(self._slots_for(reqs), prefix_lens, commit_lens, anchors, out_tokens, out_tokens.shape[1], self._lanes)
