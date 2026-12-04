"""Request-local GPU prompt lookup for greedy DFlash, with owned history slots.

History comes only from the current request (prompt + verified output); every proposal still goes through the target
verifier. Kernels run on the worker's current stream in program order, with no host reads of GPU token values.
"""
from __future__ import annotations

import os
import torch
import triton as tr
import triton.language as tl

NGRAM_ENABLED = os.environ.get("SGLANG_OKC_NGRAM", "0") == "1"
MIN_MATCH = 8
TAIL = 16


@tr.jit
def _anchor_tail(H, Valid, Slots, Prefix, Anchor, Query, QLen,
                 CAP: tl.constexpr, Q: tl.constexpr):
    b = tl.program_id(0)
    slot = tl.load(Slots + b).to(tl.int64)
    p = tl.load(Prefix + b).to(tl.int64)
    known = tl.load(Valid + slot)
    a = tl.load(Anchor + b)
    # Never read an uninitialized gap. Retraction can safely shorten history.
    live = (p >= 0) & (p < CAP) & (p <= known)
    length = tl.where(live, tl.minimum(Q, p + 1), 0)
    j = tl.arange(0, Q)
    pos = p + 1 - length + j
    old = tl.load(H + slot * CAP + pos, mask=live & (j < length) & (pos < p), other=0)
    tail = tl.where(pos == p, a, old)
    tl.store(Query + b * Q + j, tail)
    tl.store(QLen + b, length)
    tl.store(H + slot * CAP + p, a, mask=live)
    tl.store(Valid + slot, tl.where(live, p + 1, 0))


@tr.jit
def _scan_slots(H, Valid, Slots, Query, QLen, Score,
                CAP: tl.constexpr, Q: tl.constexpr, PARTS: tl.constexpr,
                D: tl.constexpr, MIN: tl.constexpr, BLOCK: tl.constexpr):
    b, part = tl.program_id(0), tl.program_id(1)
    slot = tl.load(Slots + b).to(tl.int64)
    known = tl.load(Valid + slot)
    qlen = tl.load(QLen + b)
    end = part * BLOCK + tl.arange(0, BLOCK)
    back = tl.arange(0, Q)
    hp = end[:, None] - back[None, :]
    hv = tl.load(H + slot * CAP + hp, mask=(hp >= 0) & (hp < known) & (hp < CAP), other=-1)
    qp = qlen - 1 - back
    qv = tl.load(Query + b * Q + qp, mask=qp >= 0, other=-2)
    eq = (hv == qv[None, :]) & (hp >= 0) & (back < qlen)[None, :]
    match = tl.sum((tl.cumsum((~eq).to(tl.int32), axis=1) == 0).to(tl.int32), axis=1)
    # Require the whole continuation to be known; partial matches cannot win.
    live = (end + D < known) & (end < CAP) & (match >= MIN)
    rank = match * (CAP + 1) + end
    tl.store(Score + b * PARTS + part, tl.max(tl.where(live, rank, -1), axis=0))


@tr.jit
def _pick_overlay(H, Slots, Score, Drafts, Chosen,
                  CAP: tl.constexpr, PARTS: tl.constexpr, N: tl.constexpr,
                  P: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    slot = tl.load(Slots + b).to(tl.int64)
    pp = tl.arange(0, P)
    ranks = tl.load(Score + b * PARTS + pp, mask=pp < PARTS, other=-1)
    rank = tl.max(ranks, axis=0)
    found = rank >= 0
    end = rank % (CAP + 1)
    j = tl.arange(0, BN)
    # Anchor is untouched, including when the final known token overlaps a match.
    value = tl.load(H + slot * CAP + end + j, mask=found & (j > 0) & (j < N), other=0)
    tl.store(Drafts + b * N + j, value, mask=found & (j > 0) & (j < N))
    tl.store(Chosen + b, found)


@tr.jit
def _append_verified(H, Valid, Slots, Prefix, Out, Commit,
                     CAP: tl.constexpr, N: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    slot = tl.load(Slots + b).to(tl.int64)
    p = tl.load(Prefix + b).to(tl.int64)
    count = tl.load(Commit + b)
    known = tl.load(Valid + slot)
    valid = (known == p + 1) & (p >= 0) & (count >= 1) & (count <= N) & (p + count < CAP)
    j = tl.arange(0, BN)
    value = tl.load(Out + b * N + j, mask=j < N, other=0)
    tl.store(H + slot * CAP + p + 1 + j, value, mask=valid & (j < count))
    tl.store(Valid + slot, tl.where(valid, p + 1 + count, 0))


class SuffixDrafter:
    def __init__(self, num_slots: int, max_len: int, block_size: int, device):
        self.block = int(block_size)
        assert 2 <= self.block <= 32
        self.width = int(max_len) + 2 * self.block + TAIL
        assert 0 < self.width <= 2**20
        self.device = torch.device(device)
        self.hist = torch.empty((int(num_slots), self.width), dtype=torch.int32, device=self.device)
        self.valid = torch.zeros(int(num_slots), dtype=torch.int32, device=self.device)
        # Strong identity, not just rid or an integer id vulnerable to reuse.
        self._owners = [None] * int(num_slots)
        self._attempts = [None] * int(num_slots)
        self._host_sources = [None] * int(num_slots)
        self._batch = None

    def init_requests(self, reqs):
        """Initialize each new request/attempt's slot from CPU-owned request text.

        Retain pinned sources until the slot is reused, so asynchronous copies
        cannot outlive their source. Slot reuse always resets its valid length.
        """
        for req in reqs:
            slot = getattr(req, 'req_pool_idx', None)
            if slot is None or not 0 <= slot < len(self._owners):
                raise ValueError('lookup requires an allocated request slot')
            handle = getattr(req, 'cache_request_handle', None)
            attempt = getattr(handle, 'attempt_id', None)
            if self._owners[slot] is req and self._attempts[slot] == attempt:
                continue
            ids = list(req.origin_input_ids) + list(getattr(req, 'output_ids', []) or [])
            if len(ids) >= self.width:
                raise ValueError('request exceeds prompt-lookup history capacity')
            host = torch.tensor(ids, dtype=torch.int32, pin_memory=True)
            self.valid[slot].zero_()
            if ids:
                self.hist[slot, :len(ids)].copy_(host, non_blocking=True)
            self.valid[slot].fill_(len(ids))
            self._owners[slot] = req
            self._attempts[slot] = attempt
            self._host_sources[slot] = host

    def width_hint(self, reqs):
        # Bounds the scan work, not validity. Missing a late match only changes
        # proposals. The GPU valid lengths always bound reads and continuations.
        longest = max((len(r.origin_input_ids) + len(getattr(r, 'output_ids', []) or [])
                       for r in reqs), default=0)
        return min(self.width, max(TAIL, longest + 4 * self.block + TAIL))

    def forget_requests(self, reqs):
        """Reseed requests after a step that did not maintain their GPU history."""
        for req in reqs:
            slot = getattr(req, 'req_pool_idx', None)
            if slot is not None and 0 <= slot < len(self._owners):
                if self._owners[slot] is req:
                    self._owners[slot] = None
                    self._attempts[slot] = None

    def write_anchor(self, slots, prefix_lens, anchor):
        assert slots.ndim == 1 and slots.is_contiguous()
        b = slots.numel()
        assert prefix_lens.shape == anchor.shape == (b,)
        # DFlash's anchor is a strided column view; make it contiguous explicitly.
        query = torch.empty((b, TAIL), dtype=torch.int32, device=self.device)
        qlen = torch.empty((b,), dtype=torch.int32, device=self.device)
        _anchor_tail[(b,)](self.hist, self.valid, slots, prefix_lens.contiguous(),
                          anchor.contiguous(), query, qlen, self.width, TAIL, num_warps=4)
        self._batch = (slots, query, qlen)

    def propose(self, slots, prefix_lens, draft_tokens, width=None):
        b, n = draft_tokens.shape
        assert n == self.block and draft_tokens.is_contiguous()
        assert self._batch is not None and self._batch[0] is slots
        _, query, qlen = self._batch
        scan_width = self.width if width is None else min(self.width, max(1, int(width)))
        parts = tr.cdiv(scan_width, 256)
        score = torch.empty((b, parts), dtype=torch.int32, device=self.device)
        chosen = torch.empty((b,), dtype=torch.bool, device=self.device)
        _scan_slots[(b, parts)](self.hist, self.valid, slots, query, qlen, score,
                              self.width, TAIL, parts, n-1, MIN_MATCH, 256, num_warps=4)
        _pick_overlay[(b,)](self.hist, slots, score, draft_tokens, chosen,
                            self.width, parts, n, tr.next_power_of_2(parts),
                            tr.next_power_of_2(n), num_warps=4)
        return chosen

    def append_committed(self, slots, prefix_lens, out_tokens, commit_lens):
        """Append accepted predictions plus bonus; never append rejected padding.

        commit_lens counts the anchor and accepted candidates. The returned
        out_tokens contains accepted candidates followed by the new bonus, so
        the same count is the number of new known history tokens after anchor.
        """
        assert out_tokens.shape == (slots.numel(), self.block)
        assert out_tokens.is_contiguous() and commit_lens.is_contiguous()
        _append_verified[(slots.numel(),)](
            self.hist, self.valid, slots, prefix_lens.contiguous(), out_tokens, commit_lens,
            self.width, self.block, tr.next_power_of_2(self.block), num_warps=4)
