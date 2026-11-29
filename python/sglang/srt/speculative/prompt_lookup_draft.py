# Changes (T049): vectorized delta history, per-position sentinels, validated proposals.
# Changes (T047): descriptive Python names and kernel design notes; native tokens unchanged.
# Copyright 2026 atabak-eghbal. Licensed under the Apache License 2.0.
# T044: greedy-only, draft-confirmed short matches; long-match precedence and history retained.
# T024: maintain request history even when batch policy disables copy proposals.
"""Prompt-lookup drafting from the conversation itself, alongside the DFlash drafter.

Repeated text can extend beyond the drafter's compact window. Per request, when the last MIN_MATCH committed tokens occur earlier in the same request's tokens, the 7 tokens
that followed the most recent such occurrence replace DFlash's 7 drafts for that step; otherwise DFlash's drafts stay.
It additionally tries 8-token matches when no 12-token match exists, only for greedy requests and
only when the first two continuation tokens agree with DFlash. The target model still verifies every draft, so outputs are unchanged under greedy decoding. Everything runs on the
GPU with a match and apply launch per eligible step from a per-request token history (rows = req_to_token rows), with no host sync.
Selected after DFlash drafting when batch policy permits proposals;
otherwise only history is updated and DFlash drafts remain unchanged.
"""
from __future__ import annotations


from dataclasses import dataclass
import weakref
from operator import index
from array import array

import torch
import triton
import triton.language as tl

# Require a long exact suffix, or a shorter suffix confirmed by two DFlash tokens.
MIN_MATCH = 12
_SHORT_MATCH = 8
_CONFIRM = 2
_BLOCK = 1024


@triton.jit
def _match_kernel(hist_ptr, hist_stride, rows_ptr, prefix_ptr, draft_ptr, draft_stride, best_ptr,
                  eligible_ptr, NUM_ROWS: tl.constexpr, VOCAB_SIZE: tl.constexpr,
                  MIN_MATCH: tl.constexpr, NUM_DRAFTS: tl.constexpr, BLOCK: tl.constexpr):
    """Find the latest long suffix, program (batch slot, BLOCK-token chunk).

    History is int32 [request rows,hist_stride]; drafts are strided [B,1+D]
    integer ids. Integer row/prefix vectors choose the committed span.
    Each lane tests one end; int32 atomic_max writes best[B]. No float casts.
    """
    b = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    row = tl.load(rows_ptr + b).to(tl.int64)
    plen = tl.load(prefix_ptr + b).to(tl.int64)
    if (row < 0) | (row >= NUM_ROWS) | (plen < 0) | (plen >= hist_stride - NUM_DRAFTS):
        return
    if tl.load(eligible_ptr + row) == 0:
        return
    n = plen + 1
    if (n < MIN_MATCH + NUM_DRAFTS) | (start > n - NUM_DRAFTS):
        return
    base = hist_ptr + row * hist_stride
    bonus = tl.load(draft_ptr + b * draft_stride)
    if (bonus < 0) | (bonus >= VOCAB_SIZE):
        return
    ends = start + tl.arange(0, BLOCK)
    # e + NUM_DRAFTS <= n keeps every read below n - 1 (the bonus token is taken from draft_tokens, not the history)
    ok = (ends >= MIN_MATCH) & (ends + NUM_DRAFTS <= n)
    got = tl.load(base + ends - 1, mask=ok, other=-1)
    ok = ok & (got == bonus)
    for m in tl.static_range(1, MIN_MATCH):
        want = tl.load(base + n - 1 - m)
        got = tl.load(base + ends - 1 - m, mask=ok, other=-1)
        ok = ok & (want >= 0) & (want < VOCAB_SIZE) & (got == want)
    cand = tl.max(tl.where(ok, ends, -1), axis=0)
    if cand >= 0:
        tl.atomic_max(best_ptr + b, cand.to(tl.int32))


@triton.jit
def _match_confirmed_kernel(hist_ptr, hist_stride, rows_ptr, prefix_ptr, draft_ptr, draft_stride, best_ptr,
                  eligible_ptr, NUM_ROWS: tl.constexpr, VOCAB_SIZE: tl.constexpr,
                            MIN_MATCH: tl.constexpr, SHORT_MATCH: tl.constexpr, CONFIRM: tl.constexpr,
                            NUM_DRAFTS: tl.constexpr, BLOCK: tl.constexpr):
    """Prefer a long suffix, otherwise a DFlash-confirmed short suffix.

    Program (batch slot, BLOCK-token chunk) reads strided integer history
    and [B,1+D] drafts. Each lane tests one end; score hist_stride+end gives
    long matches precedence over short end scores in int32 atomic_max.
    Confirmation reads older tokens only; no floating-point boundaries.
    """
    b = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    row = tl.load(rows_ptr + b).to(tl.int64)
    plen = tl.load(prefix_ptr + b).to(tl.int64)
    if (row < 0) | (row >= NUM_ROWS) | (plen < 0) | (plen >= hist_stride - NUM_DRAFTS):
        return
    if tl.load(eligible_ptr + row) == 0:
        return
    n = plen + 1
    if (n < SHORT_MATCH + NUM_DRAFTS) | (start > n - NUM_DRAFTS):
        return
    base = hist_ptr + row * hist_stride
    drow = draft_ptr + b * draft_stride
    bonus = tl.load(drow)
    if (bonus < 0) | (bonus >= VOCAB_SIZE):
        return
    ends = start + tl.arange(0, BLOCK)
    short_ok = (ends >= SHORT_MATCH) & (ends + NUM_DRAFTS <= n)
    got = tl.load(base + ends - 1, mask=short_ok, other=-1)
    short_ok = short_ok & (got == bonus)
    for m in tl.static_range(1, SHORT_MATCH):
        want = tl.load(base + n - 1 - m)
        got = tl.load(base + ends - 1 - m, mask=short_ok, other=-1)
        short_ok = short_ok & (want >= 0) & (want < VOCAB_SIZE) & (got == want)
    long_ok = short_ok & (ends >= MIN_MATCH) & (n >= MIN_MATCH + NUM_DRAFTS)
    for m in tl.static_range(SHORT_MATCH, MIN_MATCH):
        want = tl.load(base + n - 1 - m, mask=n >= MIN_MATCH, other=-1)
        got = tl.load(base + ends - 1 - m, mask=long_ok, other=-1)
        long_ok = long_ok & (want >= 0) & (want < VOCAB_SIZE) & (got == want)
    for j in tl.static_range(CONFIRM):
        want = tl.load(drow + 1 + j)
        got = tl.load(base + ends + j, mask=short_ok, other=-1)
        short_ok = short_ok & (want >= 0) & (want < VOCAB_SIZE) & (got == want)
    score = tl.max(tl.where(long_ok, hist_stride + ends, tl.where(short_ok, ends, -1)), axis=0)
    if score >= 0:
        tl.atomic_max(best_ptr + b, score.to(tl.int32))


@triton.jit
def _apply_kernel(hist_ptr, hist_stride, width, rows_ptr, prefix_ptr, draft_ptr, draft_stride, best_ptr,
                  eligible_ptr, NUM_ROWS: tl.constexpr, VOCAB_SIZE: tl.constexpr,
                  NUM_DRAFTS: tl.constexpr, DPAD: tl.constexpr):
    """Publish a complete valid continuation, otherwise preserve stock drafts.

    Validate before every int32 narrowing and pointer access. A sentinel cannot
    reach the target embedding; even stale/corrupt candidate metadata fails closed.
    """
    b = tl.program_id(0)
    best = tl.load(best_ptr + b)
    tl.store(best_ptr + b, -1)
    row = tl.load(rows_ptr + b).to(tl.int64)
    plen = tl.load(prefix_ptr + b).to(tl.int64)
    if (row < 0) | (row >= NUM_ROWS) | (plen < 0) | (plen >= width - NUM_DRAFTS):
        return
    if tl.load(eligible_ptr + row) == 0:
        return
    base = hist_ptr + row * hist_stride
    drow = draft_ptr + b * draft_stride
    bonus = tl.load(drow)
    offs = tl.arange(0, DPAD)
    dmask = offs < NUM_DRAFTS
    drafts = tl.load(drow + 1 + offs, mask=dmask, other=0)
    bad = tl.max(tl.where(dmask & ((drafts < 0) | (drafts >= VOCAB_SIZE)), 1, 0), axis=0)
    if (bonus < 0) | (bonus >= VOCAB_SIZE) | (bad > 0):
        tl.store(eligible_ptr + row, 0)
        return
    tl.store(base + plen, bonus.to(tl.int32))
    if best >= 0:
        best = tl.where(best >= hist_stride, best - hist_stride, best)
        if (best >= 0) & (best + NUM_DRAFTS <= plen + 1):
            candidate = tl.load(base + best + offs, mask=dmask, other=0)
            invalid = tl.max(tl.where(dmask & ((candidate < 0) | (candidate >= VOCAB_SIZE)), 1, 0), axis=0)
            if invalid == 0:
                drafts = candidate.to(drafts.dtype)
                tl.store(drow + 1 + offs, drafts, mask=dmask)
    tl.store(base + plen + 1 + offs, drafts.to(tl.int32), mask=dmask)


@dataclass
class _RecordedPrompt:
    owner: weakref.ReferenceType
    ids: array
    origin: object
    output: object
    origin_len: int
    output_len: int
    retractions: int
    committed: int
    session: object
    eligible: bool


class NgramDraftHistory:
    """Per-request token history on the GPU and the prompt-lookup proposal."""

    def __init__(self, *, num_rows: int, width: int, num_drafts: int, device, vocab_size: int) -> None:
        self.vocab_size = index(vocab_size)
        if not (0 < self.vocab_size <= (1 << 31) and 0 < num_rows < (1 << 31)
                and 0 < num_drafts < width < (1 << 30)):
            raise ValueError("lookup dimensions exceed safe int32 encoding")
        self.width = int(width)
        self.num_drafts = int(num_drafts)
        self.tokens = torch.full((num_rows, self.width), -1, dtype=torch.int32, device=device)
        # per batch slot: most recent match end, -1 = none (the apply kernel resets it every step)
        self._best = torch.full((num_rows,), -1, dtype=torch.int32, device=device)
        self._recorded = [None] * num_rows
        self._eligible_cpu = [0] * num_rows
        self._eligible = torch.zeros((num_rows,), dtype=torch.int32, device=device)
        # One pinned allocation, two call-sized lanes: the overlap scheduler drains
        # forward N before launching N+2. A lane remains immutable until its DMA ends.
        self._staging = torch.empty((2, num_rows * (self.width + 1)), dtype=torch.int32,
                                    device="cpu", pin_memory=True)
        self._staging_done = [torch.cuda.Event(), torch.cuda.Event()]
        self._staging_busy = [False, False]
        self._staging_lane = 0

    def warmup(self) -> None:
        """Compile serving dtype variants before traffic, using only synthetic row 0.

        Triton specializes on pointer dtypes/alignment and scalar strides, not batch
        size. Scratch buffers have the serving buffers' alignment and draft stride.
        The resets are ordered on the same stream; no host synchronization is needed.
        """
        self._eligible[0].fill_(1)
        self.tokens[0].fill_(0)
        for draft_dtype in (torch.int32, torch.int64):
            drafts = torch.full((1, 1 + self.num_drafts), 0, dtype=draft_dtype, device=self.tokens.device)
            for row_dtype in (torch.int32, torch.int64):
                rows = torch.zeros((1,), dtype=row_dtype, device=self.tokens.device)
                for prefix_dtype in (torch.int32, torch.int64):
                    prefix = torch.full((1,), max(0, min(self.width - self.num_drafts - 1, 2 * MIN_MATCH)),
                                        dtype=prefix_dtype, device=self.tokens.device)
                    for allow_short in (False, True):
                        self.propose(draft_tokens=drafts, req_pool_indices=rows, prefix_lens=prefix,
                                     allow_short_proposals=allow_short)
        self._eligible[0].fill_(0)
        self.tokens[0].fill_(-1)
        self._best.fill_(-1)

    def _token(self, token) -> int:
        """Never narrow raw ids: even an arbitrary-size Python int maps safely."""
        try:
            value = index(token)
            return value if not isinstance(token, bool) and 0 <= value < self.vocab_size else -1
        except Exception:
            return -1

    def _cpu_tokens(self, sequence, start, end):
        """Vectorize only this new span; release buffer views before arrays grow.

        Scheduler token arrays are signed int64. Sanitization happens before the
        int32 conversion. The unusual non-buffer path retains arbitrary-int and
        malformed-ID safety without imposing a Python loop on normal prompts.
        """
        if isinstance(sequence, array) and sequence.typecode in ("q", "i"):
            dtype = torch.int64 if sequence.typecode == "q" else torch.int32
            values = torch.frombuffer(sequence, dtype=dtype, count=end - start,
                                      offset=start * sequence.itemsize)
            return torch.where((values >= 0) & (values < self.vocab_size), values, -1).to(torch.int32)
        return torch.tensor([self._token(token) for token in sequence[start:end]],
                            dtype=torch.int32, device="cpu")

    def _prefix_matches(self, origin, output, recorded, count):
        """A replaced container has no append guarantee; compare its prefix in C.

        Same-array appends never call this. Independent requests start fresh;
        there is no cross-request prefix lookup or hash-based cache.
        """
        boundary = min(count, len(origin))
        for values, start, end, offset in ((origin, 0, boundary, 0), (output, 0, count - boundary, boundary)):
            if end > start:
                previous = torch.frombuffer(recorded, dtype=torch.int32, count=end - start, offset=offset * recorded.itemsize)
                if not torch.equal(self._cpu_tokens(values, start, end), previous):
                    return False
        return True

    def record_prompts(self, reqs) -> None:
        """Stage sanitized deltas; unexpected request data disables only its row.

        MM placeholders are int64 hashes, not vocabulary ids. Store -1 at each
        invalid position; other spans in the same request remain usable.
        The pinned lanes own both eligibility and history until their DMA ends.
        """
        packed, copies, updates = [], [], []
        seen, blocked = set(), set()
        for req in reqs:
            try:
                row = index(req.kv.req_pool_idx)
            except Exception:
                continue  # no usable request row; device-side bounds guards apply
            if not 0 <= row < len(self._recorded):
                continue
            if row in seen:
                blocked.add(row)
                continue
            seen.add(row)
            try:
                owner = weakref.ref(req)
                origin, output = req.origin_input_ids, req.output_ids
                n = min(len(origin) + len(output), self.width)
                retractions = index(getattr(req, "retraction_count", 0))
                committed = index(getattr(req.kv, "kv_committed_len", 0))
                if committed < 0 or retractions < 0:
                    raise ValueError("negative request progress")
                prev = self._recorded[row]
                same_owner = prev is not None and prev.owner() is req
                session = getattr(req, "session", None)
                # The base streaming-session append shares this exact array and
                # trims only beyond its committed prefix. No token equality or
                # row-number guess authorizes reuse across independent requests.
                continuation = (prev is not None and prev.session is not None
                                and prev.session() is session and session.streaming
                                and origin is prev.origin and prev.output_len == 0
                                and session.committed_origin_len >= prev.origin_len)
                reset = (not (same_owner or continuation) or n < len(prev.ids)
                         or same_owner and (retractions != prev.retractions or committed < prev.committed))
                start = 0 if reset else len(prev.ids)
                origin_appended = (not reset and origin is prev.origin and len(origin) >= prev.origin_len
                                   and prev.output_len == 0)
                if not reset and (origin is not prev.origin or output is not prev.output
                                  or (len(origin) != prev.origin_len and not origin_appended)
                                  or len(output) < prev.output_len):
                    if not continuation and not self._prefix_matches(origin, output, prev.ids, start):
                        start = 0  # replaced/rewritten input needs a fresh validated prefix
                delta = []
                if start < min(n, len(origin)):
                    delta.append(self._cpu_tokens(origin, start, min(n, len(origin))))
                out_start, out_end = max(0, start - len(origin)), max(0, n - len(origin))
                if out_start < out_end:
                    delta.append(self._cpu_tokens(output, out_start, out_end))
                if sum(part.numel() for part in delta) != n - start:
                    raise ValueError("inconsistent token sequence")
                eligible = True
                session_ref = weakref.ref(session) if session is not None else None
            except Exception:
                # Optional lookup must not turn malformed host metadata into a
                # failed request. CUDA failures are outside this data-only guard.
                blocked.add(row)
                continue
            if delta:
                copies.append((row, start, n, sum(part.numel() for part in packed)))
                packed.extend(delta)
            updates.append((row, owner, origin, output, prev, reset, start, delta,
                            retractions, committed, session_ref, eligible))

        flags = list(self._eligible_cpu)
        for row, *rest in updates:
            flags[row] = int(rest[-1])
        for row in blocked:
            flags[row] = 0
            self._recorded[row] = None
        if copies or flags != self._eligible_cpu:
            lane = self._staging_lane
            done = self._staging_done[lane]
            if self._staging_busy[lane] and not done.query():
                done.synchronize()
            count = len(flags)
            src = self._staging[lane, :count + sum(part.numel() for part in packed)]
            src[:count].copy_(torch.tensor(flags, dtype=torch.int32, device="cpu"))
            offset = count
            for part in packed:
                src[offset:offset + part.numel()].copy_(part)
                offset += part.numel()
            self._eligible.copy_(src[:count], non_blocking=True)
            for row, start, n, offset in copies:
                self.tokens[row, start:n].copy_(src[count + offset:count + offset + n - start], non_blocking=True)
            done.record(torch.cuda.current_stream(self.tokens.device))
            self._staging_busy[lane] = True
            self._staging_lane = 1 - lane
            self._eligible_cpu = flags

        for row, owner, origin, output, prev, reset, start, delta, retractions, committed, session_ref, eligible in updates:
            if row in blocked:
                continue
            ids = array("i") if reset else prev.ids
            del ids[start:]
            for part in delta:
                ids.frombytes(part.numpy().tobytes())
            self._recorded[row] = _RecordedPrompt(
                owner, ids, origin, output, len(origin), len(output), retractions, committed, session_ref, eligible)

    def propose(self, *, draft_tokens: torch.Tensor, req_pool_indices: torch.Tensor, prefix_lens: torch.Tensor,
                allow_proposals: bool = True, allow_short_proposals: bool = False) -> None:
        """draft_tokens [bs, 1 + num_drafts] (bonus token, then DFlash drafts), modified in place for requests with a
        MIN_MATCH-token match; prefix_lens [bs] = committed tokens before the bonus token.
        Short matches require an explicit greedy-only opt-in from the worker.
        When batch policy disallows proposals, only record the unmodified DFlash block.
        The next bonus overwrites rejected drafts; only committed prefixes are searched."""
        integer_dtypes = (torch.int32, torch.int64)
        if (len(draft_tokens.shape) != 2 or draft_tokens.shape[1] != 1 + self.num_drafts
                or draft_tokens.dtype not in integer_dtypes or draft_tokens.device != self.tokens.device
                or draft_tokens.stride(1) != 1):
            return
        bs = draft_tokens.shape[0]
        if bs > self._best.numel():
            return
        for vector in (req_pool_indices, prefix_lens):
            if (len(vector.shape) != 1 or vector.shape[0] != bs or vector.stride(0) != 1
                    or vector.dtype not in integer_dtypes or vector.device != self.tokens.device):
                return
        if bs == 0:
            return
        if allow_proposals:
            grid = (bs, triton.cdiv(self.width, _BLOCK))
            # Metadata-only guards retain v7 for unsupported encodings or draft widths.
            if (allow_short_proposals and 0 < _SHORT_MATCH < MIN_MATCH
                    and self.num_drafts > _CONFIRM and self.tokens.stride(0) < (1 << 30)):
                _match_confirmed_kernel[grid](
                    self.tokens, self.tokens.stride(0), req_pool_indices, prefix_lens, draft_tokens,
                    draft_tokens.stride(0), self._best, self._eligible, NUM_ROWS=len(self._recorded),
                    VOCAB_SIZE=self.vocab_size, MIN_MATCH=MIN_MATCH, SHORT_MATCH=_SHORT_MATCH,
                    CONFIRM=_CONFIRM, NUM_DRAFTS=self.num_drafts, BLOCK=_BLOCK)
            else:
                _match_kernel[grid](self.tokens, self.tokens.stride(0), req_pool_indices, prefix_lens, draft_tokens,
                                    draft_tokens.stride(0), self._best, self._eligible, NUM_ROWS=len(self._recorded),
                    VOCAB_SIZE=self.vocab_size, MIN_MATCH=MIN_MATCH, NUM_DRAFTS=self.num_drafts,
                                    BLOCK=_BLOCK)
        _apply_kernel[(bs,)](self.tokens, self.tokens.stride(0), self.width, req_pool_indices, prefix_lens,
                             draft_tokens, draft_tokens.stride(0), self._best, self._eligible, NUM_ROWS=len(self._recorded),
                             VOCAB_SIZE=self.vocab_size, NUM_DRAFTS=self.num_drafts,
                             DPAD=triton.next_power_of_2(self.num_drafts))
