"""Prompt lookup for DFLASH: replace a row's draft with a copy from its own context.

Each request keeps its token ids (prompt + committed output) in a GPU table indexed by
``req_pool_idx``. Before verify, for every row we find the longest suffix of the row's
context (ending at the current anchor token) that also occurs earlier in the same row
(prompt lookup decoding, Saxena 2023; the longest-suffix rule of SuffixDecoding,
Oliaro et al. 2024). If it is at least ``min_match`` tokens long, the ``block - 1`` tokens
that followed the latest such occurrence replace the drafter's tokens for that row.
Verification is unchanged, so greedy outputs are unaffected.

Only the request's own tokens are searched: there is no cross-request state.
"""

from __future__ import annotations

from collections import deque
from typing import List, Optional, Sequence

import torch
import triton
import triton.language as tl

_CHUNK = 2048
_LEN_SHIFT = 20  # key = match_len << 20 | end; positions must stay below 2**20


@triton.jit
def _suffix_match_kernel(
    table_ptr,
    table_stride,
    rows_ptr,
    anchor_pos_ptr,
    best_ptr,
    DEPTH: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    CHUNK: tl.constexpr,
    LEN_SHIFT: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.program_id(1)
    row = tl.load(rows_ptr + r).to(tl.int64)
    base = table_ptr + row * table_stride
    a = tl.load(anchor_pos_ptr + r).to(tl.int32)  # index of the anchor token
    # Candidate ends e: row[e - 1] matches the anchor and row[e : e + DEPTH] is known.
    hi = a + 1 - DEPTH
    ends = c * CHUNK + 1 + tl.arange(0, CHUNK)
    live = ends <= hi
    if c * CHUNK + 1 <= hi:
        anchor = tl.load(base + a)
        tok = tl.load(base + ends - 1, mask=live, other=-1)
        alive = live & (tok == anchor)
        length = alive.to(tl.int32)
        k = 1
        while (k < MAX_MATCH) & (tl.max(alive.to(tl.int32), axis=0) > 0):
            want = tl.load(base + a - k, mask=a - k >= 0, other=-2)
            pos = ends - 1 - k
            ok = alive & (pos >= 0)
            tok = tl.load(base + pos, mask=ok, other=-1)
            alive = ok & (tok == want)
            length += alive.to(tl.int32)
            k += 1
        key = (length << LEN_SHIFT) | ends
        key = tl.where(length > 0, key, 0)
        tl.atomic_max(best_ptr + r, tl.max(key, axis=0))


class DFlashPromptLookup:
    """Per-request token table plus the batched longest-suffix match."""

    def __init__(
        self,
        num_rows: int,
        max_len: int,
        block_size: int,
        device: torch.device,
        min_match: int = 8,
        max_match: int = 64,
    ):
        if max_len >= 1 << _LEN_SHIFT:
            raise ValueError(f"prompt lookup supports contexts below {1 << _LEN_SHIFT}")
        self.table = torch.zeros((num_rows, max_len + 1), dtype=torch.int32, device=device)
        self.max_len = max_len
        self.depth = block_size - 1
        self.min_match = max(2, min_match)
        self.max_match = max(self.min_match, max_match)
        self.device = device
        self._steps = torch.arange(block_size, device=device)
        # Per-row epoch: bumped whenever a different context starts writing the row.
        self._row_epoch = [0] * num_rows
        self._pin = self.device.type == "cuda" and torch.cuda.is_available()
        self._inflight: deque = deque()  # (event, pinned buffer) until the copy is done

    def _written_prefix(self, row: int, req, ids, n: int) -> int:
        """How many leading tokens of row ``row`` already equal ``ids[:n]`` (0 if unknown).

        A request's fill array is append-only while the array object lives
        (``Req.refresh_fill_ids``); a rebuild makes a new array, retraction bumps
        ``retraction_count``, and any other writer of the row bumps its epoch.
        GPU writes (``write_tokens``) only land at or past the last extend's end.
        """
        mark = getattr(req, "_dflash_lookup_mark", None)
        if (
            mark is not None
            and mark[0] == row
            and mark[1] is ids
            and mark[2] == getattr(req, "retraction_count", 0)
            and mark[3] == self._row_epoch[row]
        ):
            return min(mark[4], n)
        return 0

    def write_prompts(self, rows: Sequence[int], reqs: Sequence) -> None:
        """Host -> table: the context (``get_fill_ids()``) of each request that just ran an extend.

        Only tokens not already in the row are uploaded, through one pinned buffer and
        async copies on the current stream, so the host never waits on the GPU.
        """
        while self._inflight and self._inflight[0][0].query():
            self._inflight.popleft()
        plan = []
        total = 0
        for row, req in zip(rows, reqs):
            ids = req.full_untruncated_fill_ids
            n = min(len(ids), req.extend_end, self.max_len)
            dllm = getattr(req, "is_dllm", None)
            reuse = not (dllm is not None and dllm())  # DLLM rewrites fill ids in place
            start = self._written_prefix(row, req, ids, n) if reuse else 0
            if start == 0:
                self._row_epoch[row] += 1
            rc = getattr(req, "retraction_count", 0)
            req._dflash_lookup_mark = (row, ids, rc, self._row_epoch[row], n) if reuse else None
            if n > start:
                plan.append((row, ids, start, n, total))
                total += n - start
        if not total:
            return
        staging = torch.empty(total, dtype=torch.int32, pin_memory=self._pin)
        for row, ids, start, n, off in plan:
            host = torch.frombuffer(ids, dtype=torch.int64, count=n - start, offset=start * 8)
            staging[off : off + n - start].copy_(host)
            del host  # release the buffer export so the array can grow again
        for row, ids, start, n, off in plan:
            self.table[row, start:n].copy_(staging[off : off + n - start], non_blocking=self._pin)
        if self._pin:
            event = torch.cuda.Event()
            event.record()
            self._inflight.append((event, staging))

    def write_tokens(
        self, rows: torch.Tensor, start: torch.Tensor, tokens: torch.Tensor, counts: torch.Tensor
    ) -> None:
        """table[rows[i], start[i] + j] = tokens[i, j] for j < counts[i]."""
        width = tokens.shape[1]
        cols = start.view(-1, 1).to(torch.int64) + self._steps[:width].view(1, -1)
        keep = (self._steps[:width].view(1, -1) < counts.view(-1, 1)) & (cols < self.max_len)
        cols = torch.where(keep, cols, self.max_len)  # spare column absorbs masked writes
        r = rows.view(-1, 1).to(torch.int64).expand_as(cols)
        self.table[r, cols] = tokens.to(torch.int32)

    def propose(
        self, rows: torch.Tensor, anchor_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (tokens [bs, depth] int64, hit [bs] bool)."""
        bs = rows.shape[0]
        best = torch.zeros(bs, dtype=torch.int32, device=self.device)
        max_pos = int(self.max_len)
        grid = (bs, triton.cdiv(max_pos, _CHUNK))
        _suffix_match_kernel[grid](
            self.table,
            self.table.stride(0),
            rows,
            anchor_pos,
            best,
            DEPTH=self.depth,
            MAX_MATCH=self.max_match,
            CHUNK=_CHUNK,
            LEN_SHIFT=_LEN_SHIFT,
        )
        length = best >> _LEN_SHIFT
        end = (best & ((1 << _LEN_SHIFT) - 1)).to(torch.int64)
        hit = length >= self.min_match
        cols = (end.view(-1, 1) + self._steps[: self.depth].view(1, -1)).clamp_(max=self.max_len)
        tokens = self.table[rows.view(-1, 1).to(torch.int64), cols].to(torch.int64)
        return tokens, hit


def build_prompt_lookup(
    req_to_token_pool_size: int,
    context_len: int,
    block_size: int,
    device: torch.device,
    min_match: int,
    max_match: int,
) -> Optional[DFlashPromptLookup]:
    if context_len + 1 >= 1 << _LEN_SHIFT:
        return None
    return DFlashPromptLookup(
        req_to_token_pool_size, context_len + 1, block_size, device, min_match, max_match
    )


__all__: List[str] = ["DFlashPromptLookup", "build_prompt_lookup"]
