"""Prompt-lookup proposals for DFlash decoding.

Agentic and coding requests often copy long spans of their own context (file
contents, tool output, code written earlier). Each decode step looks up the
longest suffix of a request's tokens, up to ``ncmp`` of them, among its earlier
tokens. When the match is long enough, the tokens that followed it replace the
drafter's proposal for that request's verify block. Only the request's own
prompt and output tokens are used.

Verification is unchanged, so the proposal cannot change what is committed:
greedy verification commits a drafted token only where it equals the target's
argmax, and under sampling a looked-up block is a point mass (q = 1) for the
speculative sampling accept, which then takes each token with its target
probability and, on rejection, samples from the target distribution with that
token removed. Only the drafter's sparse q rows need the point masses; see
``point_mass_proposals``.

The token history lives on the device, one row per ``req_to_token`` row, and
the decode step keeps it current with device ops only, so the lookup adds no
host synchronization. The match lengths reach the host two steps later through
pinned memory; while no request has matched for a while, only every few steps
look up (``LookupSchedule``). Everything here is plain torch.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclasses.dataclass(frozen=True)
class PromptLookupConfig:
    # Longest suffix compared; also the longest match a step can report.
    ncmp: int = 16
    # Shortest match whose continuation replaces the drafter's block, for
    # greedy requests and for sampled ones (a looked-up token is accepted with
    # its target probability, so sampled requests need a surer match).
    min_match: int = 8
    min_match_sampled: int = 16

    @classmethod
    def from_env(cls) -> PromptLookupConfig:
        from sglang.srt.environ import envs

        return cls(
            ncmp=max(1, envs.SGLANG_DFLASH_PROMPT_LOOKUP_NCMP.get()),
            min_match=max(1, envs.SGLANG_DFLASH_PROMPT_LOOKUP_MIN_MATCH.get()),
            min_match_sampled=max(
                1, envs.SGLANG_DFLASH_PROMPT_LOOKUP_MIN_MATCH_SAMPLED.get()
            ),
        )


def host_token_ids(seqs: Iterable[Sequence[int]]) -> np.ndarray:
    """The concatenated token ids as int32, with anything outside int32 (such as
    multimodal pad values) as -1, which never matches and is never proposed."""
    parts = [np.asarray(s, dtype=np.int64).reshape(-1) for s in seqs]
    ids = np.concatenate(parts) if parts else np.zeros((0,), dtype=np.int64)
    bad = (ids < 0) | (ids > np.iinfo(np.int32).max)
    return np.where(bad, -1, ids).astype(np.int32)


def is_fatal_error(exc: BaseException) -> bool:
    """Errors a step must not survive on one rank alone: running out of device
    memory, device faults. Stock code hitting them stops the server too, so
    prompt lookup re-raises them instead of turning itself off on one rank."""
    fatal = (getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError),)
    if hasattr(torch, "AcceleratorError"):
        fatal += (torch.AcceleratorError,)
    return isinstance(exc, fatal)


class LookupSchedule:
    """Which decode steps run the lookup: every step while one of the last
    ``quiet`` lookups found a match of ``threshold`` tokens, else every
    ``probe``-th step, so a batch without copies pays for few lookups. Fed only
    with the matches every rank reads alike."""

    def __init__(self, threshold: int, quiet: int = 8, probe: int = 8) -> None:
        self.threshold, self.quiet, self.probe = threshold, quiet, probe
        self.misses = 0  # lookups in a row without such a match
        self.skipped = 0  # steps since the last lookup

    def next_step(self, matches: Optional[Dict[object, int]]) -> bool:
        """Whether this step looks up, given the matches of the step before the
        previous one (``MatchRing``; None when that step did not look up)."""
        if matches is not None:
            hit = any(m >= self.threshold for m in matches.values())
            self.misses = 0 if hit else self.misses + 1
        run = self.misses < self.quiet or self.skipped + 1 >= self.probe
        self.skipped = 0 if run else self.skipped + 1
        return run


class PromptLookupTable:
    """Token history and lookup scratch for up to ``rows`` requests.

    Column ``pad + p`` of row r holds the token at position p of the request
    that owns req_to_token row r. The ``pad`` leading columns hold -1, so a
    suffix compare never reads before position 0, and the last column absorbs
    writes past the end of a row. Scratch is allocated here, once, so a step
    allocates nothing large.
    """

    def __init__(
        self, *, rows: int, positions: int, max_bs: int, ncmp: int, device
    ) -> None:
        self.ncmp = int(ncmp)
        self.pad = self.ncmp
        self.positions = int(positions)
        self.width = self.pad + self.positions + 1
        self.max_bs = int(max_bs)
        self.device = torch.device(device)
        self.tokens = torch.full(
            (int(rows), self.width), -1, dtype=torch.int32, device=self.device
        )
        cells = self.max_bs * self.width
        self._gathered = torch.empty((cells,), dtype=torch.int32, device=self.device)
        self._match = torch.empty((cells,), dtype=torch.int32, device=self.device)
        self._alive = torch.empty((cells,), dtype=torch.bool, device=self.device)
        self._equal = torch.empty((cells,), dtype=torch.bool, device=self.device)
        self._arange = torch.arange(self.width, dtype=torch.int32, device=self.device)
        self._back = torch.arange(self.ncmp, dtype=torch.int64, device=self.device)
        # req_to_token row -> rid whose tokens the row holds.
        self.owner: Dict[int, object] = {}

    @property
    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.tokens,
                self._gathered,
                self._match,
                self._alive,
                self._equal,
            )
        )

    def fill(self, row: int, ids: np.ndarray) -> None:
        """Give the row to a new owner: its host-known tokens, then -1 up to the
        end of the row, so no earlier owner's token stays behind."""
        n = min(int(ids.shape[0]), self.positions)
        self.tokens[row, self.pad + n :].fill_(-1)
        if n == 0:
            return
        src = torch.from_numpy(np.ascontiguousarray(ids[:n]))
        if self.device.type == "cuda":
            # Staged in pinned memory, so the copy is enqueued on the stream
            # instead of waiting for it like a pageable copy (which still works).
            try:
                src = src.pin_memory()
            except RuntimeError:
                pass
        self.tokens[row, self.pad : self.pad + n].copy_(src, non_blocking=True)

    def write_last(self, rows: torch.Tensor, last: torch.Tensor, ids: torch.Tensor):
        """tokens[rows, position last] = ids (the step's bonus tokens)."""
        cols = (last.to(torch.int64) + self.pad).clamp_(max=self.width - 1)
        self.tokens.index_put_((rows.to(torch.int64), cols), ids.to(torch.int32))

    def write_after(self, rows: torch.Tensor, last: torch.Tensor, ids: torch.Tensor):
        """tokens[rows, last + 1 + j] = ids[:, j] (a step's committed tokens; the
        columns past the commit are rewritten before they are ever read)."""
        steps = torch.arange(ids.shape[1], dtype=torch.int64, device=ids.device)
        cols = last.to(torch.int64)[:, None] + (self.pad + 1) + steps[None, :]
        cols = cols.clamp_(max=self.width - 1)
        self.tokens.index_put_(
            (rows.to(torch.int64)[:, None].expand_as(cols), cols), ids.to(torch.int32)
        )

    def lookup(
        self, rows: torch.Tensor, last: torch.Tensor, span: int, out_len: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(m, cont) per request i (table row rows[i], current position last[i]):

        m[i] is the longest match, at most ncmp, of the tokens ending at
        last[i] against the tokens ending at an earlier position e < last[i];
        cont[i] are the out_len tokens after the latest such e, repeating
        tokens e+1..last[i] where the copy runs into last[i]. ``span`` is a host
        bound on last + 1 over the batch. Device ops only, all in bounds.
        """
        n = int(rows.shape[0])
        if n > self.max_bs:
            raise ValueError(f"prompt lookup scratch holds {self.max_bs} rows, got {n}")
        pad, ncmp = self.pad, self.ncmp
        span = max(1, min(int(span), self.positions))
        rows = rows.to(torch.int64)
        last = last.to(torch.int64)

        cols = pad + span
        hist = self._gathered[: n * cols].view(n, cols)
        torch.index_select(self.tokens[:, :cols], 0, rows, out=hist)

        # The suffix, newest first; a position before 0 or an unknown token
        # (-1) becomes -2, which matches nothing.
        idx = (last + pad)[:, None] - self._back[None, :]
        idx = idx.clamp(0, cols - 1)
        suffix = torch.gather(hist, 1, idx)
        suffix = torch.where(
            (idx >= pad) & (suffix >= 0), suffix, torch.full_like(suffix, -2)
        )

        match = self._match[: n * span].view(n, span)
        alive = self._alive[: n * span].view(n, span)
        equal = self._equal[: n * span].view(n, span)
        torch.eq(hist[:, pad : pad + span], suffix[:, 0:1], out=alive)
        match.copy_(alive)
        for k in range(1, ncmp):
            torch.eq(hist[:, pad - k : pad - k + span], suffix[:, k : k + 1], out=equal)
            alive.logical_and_(equal)
            match.add_(alive)

        positions = self._arange[:span][None, :]
        # Only earlier end positions count; masked ones read -1.
        torch.ge(positions, last[:, None], out=alive)
        match.masked_fill_(alive, -1)
        best = match.amax(dim=1)
        torch.eq(match, best[:, None], out=equal)
        torch.where(equal, positions, torch.full_like(positions, -1), out=match)
        end = match.amax(dim=1).to(torch.int64)

        # Keep the gather in bounds even for rows without a match.
        end = torch.minimum(end, last - 1).clamp_(min=0)
        period = (last - end).clamp_(min=1)
        steps = torch.arange(out_len, dtype=torch.int64, device=rows.device)
        cidx = (end + 1 + pad)[:, None] + steps[None, :] % period[:, None]
        cont = torch.gather(hist, 1, cidx.clamp_(0, cols - 1))
        return best.clamp(min=0), cont


def point_mass_proposals(
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    use_lookup: torch.Tensor,
    tokens: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The drafter's sparse proposal rows with the requests ``use_lookup`` marks
    turned into point masses on their proposed ``tokens``.

    candidate_ids / q_rows: [bs, gamma, top_k]; tokens: [bs, gamma]. Every top-k
    slot of a looked-up position carries its token with q = 1, so scattering
    them into a zeroed dense q writes exactly one 1.0 per position, and the
    cleanup scatter over the same ids zeroes it again.
    """
    mask = use_lookup.view(-1, 1, 1)
    ids = torch.where(
        mask,
        tokens.to(candidate_ids.dtype).unsqueeze(-1).expand_as(candidate_ids),
        candidate_ids,
    )
    q = torch.where(mask, torch.ones_like(q_rows), q_rows)
    return ids, q


def lookup_block(
    table: PromptLookupTable,
    *,
    rows: torch.Tensor,
    last: torch.Tensor,
    span: int,
    drafts: torch.Tensor,
    greedy: torch.Tensor,
    config: PromptLookupConfig,
    vocab_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(block, use_lookup, match): ``drafts`` [bs, gamma] with the rows of
    requests whose match reaches their threshold (greedy: min_match, sampled:
    min_match_sampled) replaced by the looked-up continuation, and the match
    lengths."""
    gamma = int(drafts.shape[1])
    match, cont = table.lookup(rows, last, span, gamma)
    need = torch.where(
        greedy,
        torch.full_like(match, config.min_match),
        torch.full_like(match, config.min_match_sampled),
    )
    use = (match >= need) & ((cont >= 0) & (cont < vocab_size)).all(dim=1)
    block = torch.where(use[:, None], cont.to(drafts.dtype), drafts)
    return block, use, match


class MatchRing:
    """Each request's match length at an earlier step, for choosing whether
    this step looks up. A step copies its matches to pinned memory after the
    lookup; ``lag`` steps later a step waits on that copy's event (data that is
    complete, so every rank reads the same) and reads them by rid. With the
    default lag of 2 the copy belongs to a step whose device work is already
    done while the host prepares a step ahead of the device, so the wait does
    not hold the host back."""

    def __init__(self, capacity: int, device, lag: int = 2) -> None:
        device = torch.device(device)
        cuda = device.type == "cuda"
        self.lag = max(1, int(lag))
        slots = self.lag + 1
        self._host = [
            torch.zeros((int(capacity),), dtype=torch.int32, pin_memory=cuda)
            for _ in range(slots)
        ]
        self._events = [torch.cuda.Event() if cuda else None for _ in range(slots)]
        self._rids: List[Optional[list]] = [None] * slots
        self._step = 0  # takes so far: one per decode step, before its push

    def push(self, match: torch.Tensor, rids: Sequence) -> None:
        slot = self._step % len(self._host)
        n = len(rids)
        self._host[slot][:n].copy_(match.to(torch.int32), non_blocking=True)
        if self._events[slot] is not None:
            self._events[slot].record()
        self._rids[slot] = list(rids)

    def take(self) -> Optional[Dict[object, int]]:
        """Called once per step, before that step's push: the matches pushed
        ``lag`` steps ago, by rid, or None when that step pushed nothing."""
        self._step += 1
        slot = (self._step - self.lag) % len(self._host)
        rids = self._rids[slot]
        if rids is None:
            return None
        self._rids[slot] = None
        if self._events[slot] is not None:
            self._events[slot].synchronize()
        return dict(zip(rids, self._host[slot][: len(rids)].tolist()))
