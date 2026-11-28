"""Prompt-lookup (n-gram) drafts for DFlash, from each request's own tokens.

When a request's last tokens (committed + pending bonus) also occur earlier in it, the tokens that followed the
earlier occurrence replace DFlash's 7 drafts if the match is long enough.
Lossless: the target verifies the same 8-token chain with the same exact-match accept (sampled verify gets a one-hot
proposal on the n-gram tokens), so the verify shape, its CUDA graphs and DFlash itself are unchanged.

GPU-side and sync-free:
  * `hist[req_pool_idx, pos]` (int32): prompt tokens written at prefill, bonus + committed block every verify step.
  * `_ngram_match_kernel`: for each earlier position e, the common-suffix length m(e) of hist[..e] and hist[..L-1]
    (capped at 64) and the number a(e) of DFlash drafts its continuation repeats; block-wise max of
    (tier(m) = m>=6,16,64; a; m; e).
  * `_ngram_apply_kernel`: if m >= MIN_MATCH (or m, a >= 2), writes hist[e+1 ...] over the drafts (periodic with
    period L-1-e at the end). After an all-accepted step the bar is MIN_MATCH_ON_TRACK, after a step that kept at
    most MISS_ACCEPT drafts MIN_MATCH_AFTER_MISS.
"""

import logging
import zlib
from typing import List, Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_POS_BITS = tl.constexpr(24)  # positions < 16M; key = (tier << 10 | a << 7 | m) << 24 | position
MIN_MATCH = 6  # shortest suffix match whose continuation replaces the DFlash drafts
MIN_MATCH_ON_TRACK = 12  # ... when the previous step accepted every draft (also a request's first step)
MIN_MATCH_AFTER_MISS = 4  # ... when the previous step accepted at most MISS_ACCEPT drafts
MISS_ACCEPT = 3
MAX_MATCH = 64  # matches are measured up to this length (the longest, most recent one wins)


@triton.jit(do_not_specialize=["own_blocks"])
def _ngram_match_kernel(hist_ptr, hist_stride, req_pool_indices_ptr, prefix_lens_ptr, draft_ptr, draft_stride, partial_ptr,
                        partial_stride, max_match, ring_ptr, rtag_ptr, ctag_ptr, own_blocks, RING: tl.constexpr, BLOCK: tl.constexpr,
                        NUM_DRAFT: tl.constexpr):
    # draft: [bs, block] int64; column 0 is the bonus token
    b = tl.program_id(0)
    blk = tl.program_id(1)
    last = tl.load(prefix_lens_ptr + b).to(tl.int32)  # the bonus token's position (not yet in hist)
    key = tl.full([], -1, tl.int64)
    # Blocks >= own_blocks scan the ring (this conversation's entries); own positions are keyed + RING (win ties).
    # Blocks past this request's own length only record "no match".
    own = blk < own_blocks
    lim = tl.where(own, last, RING)
    if (blk * BLOCK < last) | (blk >= own_blocks):
        row = tl.load(req_pool_indices_ptr + b).to(tl.int64)
        qbase = hist_ptr + row * hist_stride
        base = qbase
        if blk >= own_blocks:
            base = ring_ptr
        e = tl.where(own, blk, blk - own_blocks) * BLOCK + tl.arange(0, BLOCK)
        # k = 0: the bonus token (column 0 of the drafts) against hist[e]
        bonus = tl.load(draft_ptr + b * draft_stride).to(tl.int32)
        h = tl.load(base + e, mask=e < lim, other=-2)
        alive = (e < lim) & (h == bonus)  # candidate end positions of an earlier occurrence
        if blk >= own_blocks:
            # tags are conversation id << 32 | prompt length: same conversation, strictly shorter (earlier) prompt
            c = tl.load(ctag_ptr + row)
            r = tl.load(rtag_ptr + e, mask=alive, other=0)
            alive &= ((r >> 32) == (c >> 32)) & (r < c)
        m = alive.to(tl.int32)
        # Extend every live candidate backwards one token per iteration; stop once none is left in the block.
        k = 1
        n_alive = tl.sum(m, axis=0)
        while (k < max_match) & (n_alive > 0):
            q = tl.load(qbase + (last - k), mask=last - k >= 0, other=-1)
            ok = alive & (e - k >= 0)
            h = tl.load(base + (e - k), mask=ok, other=-2)
            alive = ok & (h == q)
            step = alive.to(tl.int32)
            m += step
            n_alive = tl.sum(step, axis=0)
            k += 1
        # a(e): how many leading DFlash drafts the continuation (as the apply kernel writes it) repeats
        period = tl.where(own, tl.maximum(last - e, 1), RING)
        run = m >= 2
        a = tl.zeros_like(m)
        for t in tl.static_range(NUM_DRAFT):
            src = e + 1 + t % period
            h = tl.where(own & (src == last), bonus, tl.load(base + src, mask=run & (src < lim), other=-2))
            run = run & (h == tl.load(draft_ptr + b * draft_stride + 1 + t).to(tl.int32))
            a += run.to(tl.int32)
        tier = (m >= 6).to(tl.int32) + (m >= 16).to(tl.int32) + (m >= 64).to(tl.int32)
        rank = (tier << 10) | (a << 7) | m
        e += tl.where(own, RING, 0)
        key = tl.max(tl.where(m > 0, (rank.to(tl.int64) << _POS_BITS) | e.to(tl.int64), -1), axis=0)
    tl.store(partial_ptr + b * partial_stride + blk, key)


@triton.jit(do_not_specialize=["num_blocks"])
def _ngram_apply_kernel(hist_ptr, hist_stride, hist_width, req_pool_indices_ptr, prefix_lens_ptr, partial_ptr, partial_stride,
                        num_blocks, draft_ptr, draft_stride, used_ptr, prev_ptr, min_match, min_match_on_track,
                        min_match_after_miss, miss_accept, ring_ptr, RING: tl.constexpr, NB_POW2: tl.constexpr,
                        NUM_DRAFT: tl.constexpr, DRAFT_POW2: tl.constexpr):
    # draft: [bs, block] int64, column 0 the bonus, columns 1.. overwritten on a long enough match; used: [bs] int32, 1
    # where the n-gram continuation replaced the drafts; prev: [slots] int32, each request's previous bonus position
    b = tl.program_id(0)
    row = tl.load(req_pool_indices_ptr + b).to(tl.int64)
    last = tl.load(prefix_lens_ptr + b).to(tl.int64)
    bonus = tl.load(draft_ptr + b * draft_stride).to(tl.int32)
    base = hist_ptr + row * hist_stride
    offs = tl.arange(0, NB_POW2)
    keys = tl.load(partial_ptr + b * partial_stride + offs, mask=offs < num_blocks, other=-1)
    key = tl.max(keys, axis=0)
    m = tl.where(key >= 0, (key >> _POS_BITS) & 127, 0)
    a = (key >> (_POS_BITS + 7)) & 7
    e = key & ((1 << _POS_BITS) - 1)
    own = e >= RING
    e -= tl.where(own, RING, 0)
    # Drafts the previous step accepted: this bonus sits right behind them. Anything outside 0..NUM_DRAFT-1 is
    # a full accept or no previous step (a new request in the slot); both count as on track.
    accepted = last - tl.load(prev_ptr + row) - 1
    tl.store(prev_ptr + row, last.to(tl.int32))
    missed = (accepted >= 0) & (accepted < NUM_DRAFT)
    need = tl.where(missed, tl.where(accepted <= miss_accept, min_match_after_miss, min_match), min_match_on_track)
    use = (key >= 0) & ((m >= need) | (missed & (m >= 2) & (a >= 2)))
    period = tl.where(own, tl.maximum(last - e, 1), RING)
    t = tl.arange(0, DRAFT_POW2)
    src = e + 1 + (t % period)
    tmask = (t < NUM_DRAFT) & use
    cont = tl.load(base + src, mask=tmask & own & (src < last), other=0)
    cont = tl.where(own & (src == last), bonus, cont)
    # From a ring entry's end (-1) on, drafts are token 0 (deterministic: the sampled one-hot q stays exact)
    rc = tl.load(ring_ptr + src, mask=tmask & (own == 0) & (src < RING), other=-1)
    cont = tl.where(own, cont, tl.where(tl.cumsum((rc < 0).to(tl.int32), axis=0) == 0, rc, 0))
    tl.store(draft_ptr + b * draft_stride + 1 + t, cont.to(tl.int64), mask=tmask)
    tl.store(used_ptr + b, use.to(tl.int32))
    # The bonus becomes part of the history (all reads of this row in this step are above).
    if last < hist_width:
        tl.store(base + last, bonus)


@triton.jit
def _ngram_commit_kernel(hist_ptr, hist_stride, hist_width, req_pool_indices_ptr, prefix_lens_ptr, out_tokens_ptr, out_stride,
                         BLOCK_SIZE: tl.constexpr, BLOCK_POW2: tl.constexpr):
    # out_tokens: [bs, block], the committed tokens at positions prefix+1.. (junk past the commit length, written past
    # the valid history and overwritten later)
    b = tl.program_id(0)
    row = tl.load(req_pool_indices_ptr + b).to(tl.int64)
    start = tl.load(prefix_lens_ptr + b).to(tl.int64) + 1
    t = tl.arange(0, BLOCK_POW2)
    tok = tl.load(out_tokens_ptr + b * out_stride + t, mask=t < BLOCK_SIZE, other=0)
    pos = start + t
    tl.store(hist_ptr + row * hist_stride + pos, tok.to(tl.int32), mask=(t < BLOCK_SIZE) & (pos < hist_width))


@triton.jit(do_not_specialize=["row", "start", "n", "tag", "head"])  # no recompiles per value
def _ngram_retire_kernel(hist_ptr, hist_stride, row, start, n, ring_ptr, rtag_ptr, tag, head, RING: tl.constexpr,
                         BLOCK: tl.constexpr):
    # ring[head + t] = hist[row, start + t] for t < n, then a -1 separator; rtag = the entry's tag
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tok = tl.load(hist_ptr + row * hist_stride + start + t, mask=t < n, other=-1)
    tl.store(ring_ptr + (head + t) % RING, tok, mask=t <= n)
    tl.store(rtag_ptr + (head + t) % RING, tag, mask=t <= n)


class DFlashNgramDrafter:
    """Per-request token history on the GPU + n-gram lookup that overrides DFlash drafts. Also searched
    (SuffixDecoding-style): a ring of the last <= RING/16 output tokens of finished earlier turns of the same
    conversation (their prompt, minus an <= 8-token template tail, prefixes this one). RING: power of two <= half
    the width (scan <= half a full own scan). Host state only, the same on all TP ranks."""

    BLOCK = 1024

    def __init__(self, *, num_req_slots: int, max_len: int, block_size: int, device):
        self.block_size = int(block_size)
        self.width = int(max_len)
        self.device = device
        self.hist = torch.zeros((num_req_slots, self.width), dtype=torch.int32, device=device)
        self.RING = max(self.BLOCK, 1 << (self.width // 2).bit_length() - 1)
        self.num_blocks = triton.cdiv(self.width, self.BLOCK) + self.RING // self.BLOCK
        self._partial = torch.empty((0, self.num_blocks), dtype=torch.int64, device=device)
        self._used = torch.zeros((0,), dtype=torch.int32, device=device)
        self._prev = torch.full((num_req_slots,), -self.block_size, dtype=torch.int32, device=device)
        self.ring = torch.full((self.RING,), -1, dtype=torch.int32, device=device)
        self._rtag = torch.zeros((self.RING,), dtype=torch.int64, device=device)  # conversation id << 32 | prompt length
        self._ctag = torch.zeros((num_req_slots,), dtype=torch.int64, device=device)
        self.reset()
        logger.info(
            "DFLASH n-gram drafts: min_match=%d/%d/%d max_match=%d hist=%s (%.1f MB)",
            MIN_MATCH_AFTER_MISS, MIN_MATCH, MIN_MATCH_ON_TRACK, MAX_MATCH, tuple(self.hist.shape),
            self.hist.numel() * 4 / 1e6,
        )

    def reset(self) -> None:  # cache flush
        self.ring.fill_(-1)
        self._head = self._cids = 0  # tokens written to the ring; conversation ids
        self._occ = {}  # row -> (req, prompt length, tag, key)
        self._keys = {}  # (n, crc32 of an entry's first n prompt tokens) -> (conversation id, head after it)

    # ---- history writes
    def on_prefill(self, reqs: List, prefix_lens: List[int], extend_lens: List[int]) -> None:
        """Write the prompt tokens of an extend batch (cached prefix included, once per request slot)."""
        for row in [r for r, o in self._occ.items() if o[0].finished()]:
            self._retire(row)
        for req, pre, ext in zip(reqs, prefix_lens, extend_lens):
            row = int(req.kv.req_pool_idx)
            # full_untruncated_fill_ids == origin_input_ids + output_ids (array('q')). In a mixed
            # (prefill + decode) batch a decode request's extend can run past what the host has.
            ids = req.full_untruncated_fill_ids
            end = min(int(pre) + int(ext), self.width, len(ids))
            occ = self._occ.get(row)
            if occ is None or occ[0] is not req:
                self._occ[row] = (req, *self._conv(req, ids))
                self._ctag[row].fill_(self._occ[row][2])  # not `=`: a Python-int setitem syncs
            start = req._ngram_written if getattr(req, "_ngram_row", None) == row else 0
            if end > start:
                seg = torch.frombuffer(ids[start:end], dtype=torch.int64)
                seg = seg.to(torch.int32).pin_memory()
                self.hist[row, start:end].copy_(seg, non_blocking=True)
            req._ngram_row, req._ngram_written = row, max(end, start)

    def _conv(self, req, ids):
        # the id of the ring entry with the longest key prefixing this prompt, else a new one
        plen = len(req.origin_input_ids)
        n = plen - min(8, plen // 4)
        crc = pos = 0
        cid = None
        for k in sorted({k for k, _ in self._keys if k <= n} | {n}):
            crc, pos = zlib.crc32(memoryview(ids)[pos:k], crc), k
            cid = self._keys.get((k, crc), (cid,))[0]
        cid = getattr(req, "_ngram_cid", None) or cid  # a retracted request keeps its id
        if cid is None:
            self._cids = cid = self._cids + 1
        req._ngram_cid = cid
        return plen, cid << 32 | n, (n, crc)

    def _retire(self, row: int) -> None:
        req, plen, tag, key = self._occ.pop(row)
        end = min(plen + len(req.output_ids), self.width)
        n = min(end - plen, self.RING // 16)
        if n <= 1 or getattr(req, "_ngram_row", None) != row:  # or moved to another slot
            return
        start = end - n
        _ngram_retire_kernel[(triton.cdiv(n + 1, 1024),)](self.hist, self.hist.stride(0), row, start, n, self.ring,
                                                          self._rtag, tag, self._head % self.RING, RING=self.RING,
                                                          BLOCK=1024)
        self._head += n + 1
        self._keys.pop(key, None)
        self._keys[key] = (tag >> 32, self._head)
        while next(iter(self._keys.values()))[1] + self.RING <= self._head:  # overwritten
            self._keys.pop(next(iter(self._keys)))

    def on_commit(self, req_pool_indices: torch.Tensor, prefix_lens: torch.Tensor, out_tokens: torch.Tensor):
        bs = out_tokens.shape[0]
        if bs == 0:
            return
        _ngram_commit_kernel[(bs,)](
            self.hist, self.hist.stride(0), self.width, req_pool_indices, prefix_lens,
            out_tokens, out_tokens.stride(0), BLOCK_SIZE=out_tokens.shape[1],
            BLOCK_POW2=triton.next_power_of_2(out_tokens.shape[1]),
        )

    # ---- proposal
    def propose(self, *, req_pool_indices: torch.Tensor, prefix_lens: torch.Tensor, draft_tokens: torch.Tensor,
                max_prefix_len: Optional[int] = None) -> None:
        """Overwrite draft_tokens[:, 1:] in place where a long enough n-gram match exists.

        draft_tokens[:, 0] is the bonus token at position prefix_lens (not yet in the history).
        max_prefix_len: a host-side upper bound on prefix_lens (no device sync); the scan covers only
        [0, max_prefix_len) instead of the full history width. None scans the full width."""
        bs = draft_tokens.shape[0]
        if bs == 0:
            return
        if self._partial.shape[0] < bs:
            self._partial = torch.empty((bs, self.num_blocks), dtype=torch.int64, device=self.device)
            self._used = torch.zeros((bs,), dtype=torch.int32, device=self.device)
        width = self.width if max_prefix_len is None else min(max(int(max_prefix_len), 1), self.width)
        num_blocks = triton.cdiv(width, self.BLOCK)
        ring_blocks = triton.cdiv(min(self._head, self.RING), self.BLOCK)
        num_draft = draft_tokens.shape[1] - 1
        _ngram_match_kernel[(bs, num_blocks + ring_blocks)](
            self.hist, self.hist.stride(0), req_pool_indices, prefix_lens, draft_tokens, draft_tokens.stride(0),
            self._partial, self._partial.stride(0), MAX_MATCH, self.ring, self._rtag, self._ctag, num_blocks,
            RING=self.RING, BLOCK=self.BLOCK, NUM_DRAFT=num_draft,
        )
        num_blocks += ring_blocks
        _ngram_apply_kernel[(bs,)](
            self.hist, self.hist.stride(0), self.width, req_pool_indices, prefix_lens,
            self._partial, self._partial.stride(0), num_blocks, draft_tokens, draft_tokens.stride(0), self._used,
            self._prev, MIN_MATCH, MIN_MATCH_ON_TRACK, MIN_MATCH_AFTER_MISS, MISS_ACCEPT, self.ring, RING=self.RING,
            NB_POW2=triton.next_power_of_2(self.num_blocks), NUM_DRAFT=num_draft,
            DRAFT_POW2=triton.next_power_of_2(num_draft),
        )

    def override_proposal_probs(self, *, draft_tokens: torch.Tensor, candidate_ids: torch.Tensor,
                                q_rows: torch.Tensor) -> None:
        """Sampled verify: n-gram rows get q = one-hot(draft token) at every position (exact speculative sampling).
        candidate_ids/q_rows: [bs, gamma, K]; every K slot carries the same token with q = 1 (no conflicting writes)."""
        bs = draft_tokens.shape[0]
        used = self._used[:bs].bool().view(bs, 1, 1)
        tokens = draft_tokens[:, 1:].unsqueeze(-1).to(candidate_ids.dtype).expand_as(candidate_ids)
        candidate_ids.copy_(torch.where(used, tokens, candidate_ids))
        q_rows.copy_(torch.where(used, torch.ones_like(q_rows), q_rows))
