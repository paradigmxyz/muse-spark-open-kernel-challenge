"""Prompt lookup for the DFLASH verify block: on a greedy step, a request whose own
tokens hold a long enough earlier copy of their latest suffix proposes the tokens
that followed that copy in place of the draft's, at the same verify width.

Each request-pool row keeps the request's token ids on the device: the prompt, seeded at
prefill from the host's fill ids, then each step's anchor and committed tokens. A row
also keeps its owner, the request pool's generation for the row when it was seeded
(ReqToTokenPool.req_generation, bumped on every row allocation and never reused), and
how many leading positions that owner has written. The matcher reads a row only when
its owner is the row's current generation, and only below min(seq_len + 1, written),
so it never reads a position another request wrote. Nothing here draws a random number,
syncs the host, or changes a captured shape: the draft still runs every step, the
verify keeps its width, and the greedy accept commits only tokens the target itself
predicts.
"""

from array import array
from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.utils import async_h2d, is_pin_memory_available

# Match lengths tried, longest first among those that match (the set the rule was
# priced with).
MATCH_LENGTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
# A proposal replaces the draft only when its match is at least this long. Equal to
# Muse's 8-token verify width; not derived from it.
MIN_MATCH = 8
# History positions one match program scans: a power of two for tl.arange, chosen and
# not tuned.
SCAN_BLOCK = 1024
# Bounds the table's share of the KV pool, which it comes out of; above this size the
# lookup stays off.
MAX_TABLE_BYTES = 256 << 20


def table_bytes(pool_rows: int, max_len: int, width: int) -> int:
    """Device bytes a PromptLookup with these sizes allocates."""
    cols = int(max_len) + 2 * int(width) + 1
    per_row = 4 * cols + 8 + 8 + 4 * len(MATCH_LENGTHS) + 4 * 3
    return int(pool_rows) * per_row + 4 * len(MATCH_LENGTHS)


@triton.jit
def _match_kernel(
    hist_ptr,
    hist_stride,
    rows_ptr,
    lens_ptr,
    ns_ptr,
    best_ptr,
    NUM_N: tl.constexpr,
    MAX_N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """best[b, i]: the latest end e <= L - 2 whose n_i tokens end the row, L = lens[b].
    Every load is below L, and L = 0 skips the row."""
    b = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    known = tl.load(lens_ptr + b)
    if start <= known - 2:
        base = hist_ptr + tl.load(rows_ptr + b).to(tl.int64) * hist_stride
        ends = start + tl.arange(0, BLOCK)
        alive = ends <= known - 2
        run = tl.zeros([BLOCK], dtype=tl.int32)
        for k in range(MAX_N):
            tail = known - 1 - k
            take = alive & (ends - k >= 0) & (tail >= 0)
            got = tl.load(base + (ends - k), mask=take, other=-1)
            want = tl.load(base + tl.maximum(tail, 0), mask=tail >= 0, other=-2)
            alive = take & (got == want)
            run += alive.to(tl.int32)
        for i in tl.static_range(NUM_N):
            n = tl.load(ns_ptr + i)
            hit = tl.max(tl.where((run >= n) & (ends <= known - 2), ends, -1), axis=0)
            if hit >= 0:
                tl.atomic_max(best_ptr + b * NUM_N + i, hit)


@triton.jit
def _propose_kernel(
    hist_ptr,
    hist_stride,
    rows_ptr,
    lens_ptr,
    ns_ptr,
    best_ptr,
    draft_ptr,
    draft_stride,
    fired_ptr,
    match_ptr,
    src_ptr,
    min_match,
    NUM_N: tl.constexpr,
    NUM_N_POW2: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_POW2: tl.constexpr,
):
    """Per row: the longest match, its latest end, and the draft's copy if it fires."""
    b = tl.program_id(0)
    known = tl.load(lens_ptr + b)
    idx = tl.arange(0, NUM_N_POW2)
    inside = idx < NUM_N
    ns = tl.load(ns_ptr + idx, mask=inside, other=0)
    best = tl.load(best_ptr + b * NUM_N + idx, mask=inside, other=-1)
    ok = inside & (best >= 0) & (ns <= known - 1)
    top = tl.max(tl.where(ok, idx, -1), axis=0)
    n = tl.sum(tl.where(idx == top, ns, 0), axis=0)
    end = tl.sum(tl.where(idx == top, best, 0), axis=0)
    fired = (top >= 0) & (n >= min_match) & (known - 1 - end >= WIDTH - 1)
    cols = tl.arange(0, WIDTH_POW2)
    take = fired & (cols < WIDTH - 1)
    base = hist_ptr + tl.load(rows_ptr + b).to(tl.int64) * hist_stride
    copy = tl.load(base + end + 1 + cols, mask=take, other=0)
    tl.store(draft_ptr + b * draft_stride + 1 + cols, copy.to(tl.int64), mask=take)
    tl.store(fired_ptr + b, fired.to(tl.int32))
    tl.store(match_ptr + b, tl.where(top >= 0, n, 0))
    tl.store(src_ptr + b, tl.where(top >= 0, end, -1))


class PromptLookup:
    """Per-row token history and the lookup proposer for one DFLASH worker."""

    def __init__(
        self,
        *,
        pool_rows: int,
        max_len: int,
        width: int,
        device,
        generation: torch.Tensor,
        min_match: int = MIN_MATCH,
    ):
        # The request pool's per-row generation (a host tensor), read at each seed and
        # step.
        self.generation = generation
        self.width = int(width)
        self.min_match = int(min_match)
        self.device = torch.device(device)
        # One spare column past every reachable position takes the writes a step masks
        # out.
        self.cols = int(max_len) + 2 * self.width + 1
        self.spare = self.cols - 1
        self.hist = torch.zeros(
            (int(pool_rows), self.cols), dtype=torch.int32, device=self.device
        )
        # Generation 0 is no request's: a row's generation is at least 1 once allocated.
        self.owner = torch.zeros(
            (int(pool_rows),), dtype=torch.int64, device=self.device
        )
        self.written = torch.zeros(
            (int(pool_rows),), dtype=torch.int64, device=self.device
        )
        self.ns = torch.tensor(MATCH_LENGTHS, dtype=torch.int32, device=self.device)
        # Per-step outputs, made once with the table; a step still makes small
        # temporaries (the owners copy, row and length vectors, the write indices).
        self._best = torch.empty(
            (int(pool_rows), len(MATCH_LENGTHS)), dtype=torch.int32, device=self.device
        )
        self._fired = torch.empty(
            (int(pool_rows),), dtype=torch.int32, device=self.device
        )
        self._match = torch.empty(
            (int(pool_rows),), dtype=torch.int32, device=self.device
        )
        self._src = torch.empty(
            (int(pool_rows),), dtype=torch.int32, device=self.device
        )
        # Host side: the generation each row was last seeded under, and up to where.
        self._row_owner: dict = {}
        self._seeded: dict = {}

    # Seeding, at prefill.
    def seed(
        self,
        rows: List[int],
        fills: List[array],
        prefix_lens: List[int],
        ends: List[int],
    ) -> None:
        """Write each request's fill ids [0, end) into its row under its generation.
        Only [prefix, end) is written when this allocation already wrote [0, prefix)."""
        upd_rows, upd_owner, upd_written = [], [], []
        gens = self.generation[list(rows)].tolist() if rows else []
        for row, owner, fill, prefix, end in zip(rows, gens, fills, prefix_lens, ends):
            row, prefix = int(row), int(prefix)
            end = min(int(end), len(fill), self.cols - 1)
            if self._row_owner.get(row) == owner and self._seeded.get(row) == prefix:
                start = prefix
            else:
                self._row_owner[row] = owner
                start = 0
            if end > start:
                if isinstance(fill, array) and fill.itemsize == 8:
                    ids = torch.frombuffer(fill, dtype=torch.int64)[start:end]
                else:
                    ids = torch.tensor(list(fill[start:end]), dtype=torch.int64)
                staged = torch.empty(
                    (end - start,),
                    dtype=torch.int32,
                    pin_memory=is_pin_memory_available(self.device),
                )
                staged.copy_(ids)
                self.hist[row, start:end].copy_(staged, non_blocking=True)
            self._seeded[row] = end
            upd_rows.append(row)
            upd_owner.append(owner)
            upd_written.append(end)
        if upd_rows:
            r = async_h2d(upd_rows, dtype=torch.int64, device=self.device)
            self.owner[r] = async_h2d(upd_owner, dtype=torch.int64, device=self.device)
            self.written[r] = async_h2d(
                upd_written, dtype=torch.int64, device=self.device
            )

    def owners(self, rows: List[int]) -> torch.Tensor:
        """The current generation of each request's row, on the device."""
        return async_h2d(
            self.generation[list(rows)].tolist(), dtype=torch.int64, device=self.device
        )

    # Each decode step.
    def _write(self, rows, owners, start, values, count):
        """Write values at start where the request owns the row, else to the spare.
        The request's own write needs start not past what it has written."""
        bs, w = values.shape
        mine = (self.owner[rows] == owners) & (start <= self.written[rows])
        j = torch.arange(w, device=self.device).unsqueeze(0)
        keep = mine.unsqueeze(1) & (j < count.unsqueeze(1))
        cols = torch.where(keep, start.unsqueeze(1) + j, torch.full_like(j, self.spare))
        self.hist[rows.unsqueeze(1).expand(bs, w), cols] = values.to(torch.int32)
        grown = torch.maximum(self.written[rows], start + count)
        self.written[rows] = torch.where(mine, grown, self.written[rows])

    def propose(
        self,
        *,
        rows: torch.Tensor,
        owners: torch.Tensor,
        seq_lens: torch.Tensor,
        anchors: torch.Tensor,
        draft_tokens: torch.Tensor,
        swap: bool,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Write the anchor; with swap, copy matches over the draft -> (fired, n, e)."""
        bs = int(rows.shape[0])
        rows = rows.to(torch.int64)
        seq_lens = seq_lens.to(torch.int64)
        one = torch.ones_like(seq_lens)
        self._write(rows, owners, seq_lens, anchors.view(bs, 1), one)
        if not swap:
            return None
        known = seq_lens + 1
        ready = (self.owner[rows] == owners) & (self.written[rows] >= known)
        lens = torch.where(ready, known, torch.zeros_like(known)).to(torch.int32)
        best = self._best[:bs]
        best.fill_(-1)
        fired, match, src = self._fired[:bs], self._match[:bs], self._src[:bs]
        rows32 = rows.to(torch.int32)
        _match_kernel[(bs, triton.cdiv(self.cols, SCAN_BLOCK))](
            self.hist,
            self.hist.stride(0),
            rows32,
            lens,
            self.ns,
            best,
            NUM_N=len(MATCH_LENGTHS),
            MAX_N=max(MATCH_LENGTHS),
            BLOCK=SCAN_BLOCK,
        )
        _propose_kernel[(bs,)](
            self.hist,
            self.hist.stride(0),
            rows32,
            lens,
            self.ns,
            best,
            draft_tokens,
            draft_tokens.stride(0),
            fired,
            match,
            src,
            self.min_match,
            NUM_N=len(MATCH_LENGTHS),
            NUM_N_POW2=triton.next_power_of_2(len(MATCH_LENGTHS)),
            WIDTH=self.width,
            WIDTH_POW2=triton.next_power_of_2(self.width),
        )
        return fired, match, src

    def append(
        self,
        *,
        rows: torch.Tensor,
        owners: torch.Tensor,
        seq_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Write the committed tokens out_tokens[:, :commit_len] at seq_len + 1 on."""
        self._write(
            rows.to(torch.int64),
            owners,
            seq_lens.to(torch.int64) + 1,
            out_tokens,
            commit_lens.to(torch.int64),
        )
