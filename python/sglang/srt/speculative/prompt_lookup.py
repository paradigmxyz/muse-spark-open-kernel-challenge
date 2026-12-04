"""Prompt-lookup drafting: continue the latest earlier occurrence of a request's last tokens.

When a request repeats text it has already seen (code being edited, paths, identifiers),
the tokens that followed the earlier occurrence are a strong guess for what comes next.
`PromptLookupIndex` keeps, per request row and on the model's device, the request's
tokens and a hash table from n-gram to the end of its latest occurrence, so a lookup is
a few gathers per step: no host round trip, and every TP rank derives the same drafts.
"""

from __future__ import annotations

from typing import Tuple

import torch

from sglang.srt.utils.common import flatten_arrays_to_int64_tensor

# Odd 64-bit multipliers (splitmix64's), as signed int64; arbitrary beyond mixing well.
_KEY_MULTIPLIER = -4658895280553007687
_MIX_MULTIPLIER = -7046029254386353131


class PromptLookupIndex:
    def __init__(
        self,
        *,
        num_rows: int,
        max_len: int,
        num_drafts: int,
        device: torch.device,
        ngram_size: int = 3,
        max_match_len: int = 8,
        table_bits: int = 18,
    ) -> None:
        if not 1 <= ngram_size <= max_match_len:
            raise ValueError(
                f"ngram_size {ngram_size} must be in [1, max_match_len {max_match_len}]"
            )
        self.ngram_size = ngram_size
        self.max_match_len = max_match_len
        self.num_drafts = num_drafts
        self.max_len = max_len
        self._table_size = 1 << table_bits
        self._slot_shift = 64 - table_bits
        # [num_rows, max_len + pad] token ids; a row is valid below its request's context
        # length. The pad takes what a step writes past max_len, so that no two columns
        # of one write land on the same element (their order would be undefined).
        pad = max(max_match_len, num_drafts + 1)
        self._last_col = max_len + pad - 1
        self.tokens = torch.zeros(
            (num_rows, max_len + pad), dtype=torch.int32, device=device
        )
        # [num_rows, table_size] end index (one past the last token) of the latest n-gram
        # hashed to the slot; 0 is empty. A colliding later n-gram evicts an earlier one.
        self.table = torch.zeros(
            (num_rows, self._table_size), dtype=torch.int32, device=device
        )
        # [num_rows] tokens the index holds for the row's request; 0 until it is loaded.
        # A row whose request skipped a load or an append stops matching and is left alone.
        self.ctx_lens = torch.zeros(num_rows, dtype=torch.int64, device=device)
        self._offsets = torch.arange(pad, device=device)

    @staticmethod
    def num_bytes(
        *, num_rows: int, max_len: int, num_drafts: int, max_match_len: int, table_bits: int
    ) -> int:
        """Device memory of an index: the token rows and the hash tables."""
        pad = max(max_match_len, num_drafts + 1)
        return 4 * num_rows * (max_len + pad + (1 << table_bits))

    def _slots(self, grams: torch.Tensor) -> torch.Tensor:
        """Table slot of each n-gram in `grams` ([..., ngram_size] int64)."""
        keys = grams[..., 0]
        for k in range(1, self.ngram_size):
            keys = keys * _KEY_MULTIPLIER + grams[..., k]
        return ((keys * _MIX_MULTIPLIER) >> self._slot_shift) & (self._table_size - 1)

    def load(self, *, row: int, tokens: torch.Tensor) -> None:
        """Replace one row's history with `tokens` ([num_tokens], on device) and index it."""
        num_tokens = min(tokens.numel(), self.max_len)
        tokens = tokens[:num_tokens].to(torch.int64)
        self.tokens[row, :num_tokens] = tokens
        table = self.table[row]
        table.zero_()
        if num_tokens < self.ngram_size:
            return
        grams = tokens.unfold(0, self.ngram_size, 1)
        ends = torch.arange(
            self.ngram_size, num_tokens + 1, dtype=torch.int32, device=tokens.device
        )
        # amax keeps the latest occurrence and, unlike a plain scatter, does not depend
        # on the write order, so every TP rank builds the same table.
        table.scatter_reduce_(0, self._slots(grams), ends, reduce="amax")

    def set_last_tokens(
        self, *, rows: torch.Tensor, positions: torch.Tensor, tokens: torch.Tensor
    ) -> None:
        """Write each row's newest token at `positions` ([bs]); it ends the row's context."""
        rows = rows.to(torch.int64)
        positions = positions.to(torch.int64).clamp(min=0, max=self._last_col)
        self.tokens[rows, positions] = tokens.to(torch.int32)
        self.ctx_lens[rows] = positions + 1

    def append(
        self,
        *,
        rows: torch.Tensor,
        starts: torch.Tensor,
        tokens: torch.Tensor,
        num_tokens: torch.Tensor,
    ) -> None:
        """Write `tokens` ([bs, width]) at `starts` and index what the first `num_tokens` complete.

        Columns at or beyond `num_tokens[b]` are scratch: they are stored, lie beyond the
        row's context length, and are overwritten by the next call. The n-gram ending at
        `starts[b] + j` is indexed for j < num_tokens[b], which leaves the row's newest
        n-gram out so that the next lookup cannot return itself. A row whose context does
        not end at `starts[b]` is not this request's history and is not advanced.
        """
        rows_1d = rows.to(torch.int64)
        starts = starts.to(torch.int64)
        num_tokens = num_tokens.to(torch.int64)
        in_sync = self.ctx_lens[rows_1d] == starts
        self.ctx_lens[rows_1d] = torch.where(
            in_sync, starts + num_tokens, self.ctx_lens[rows_1d]
        )
        rows = rows_1d[:, None]
        width = tokens.shape[1]
        offsets = self._offsets[:width]
        ends = starts[:, None] + offsets
        self.tokens[rows, ends.clamp(max=self._last_col)] = tokens.to(torch.int32)
        gram_positions = ends[:, :, None] - self.ngram_size + self._offsets[: self.ngram_size]
        gram_positions = gram_positions.clamp(min=0, max=self._last_col)
        grams = self.tokens[rows[:, :, None], gram_positions].to(torch.int64)
        indexed = (
            (offsets < num_tokens[:, None])
            & in_sync[:, None]
            & (ends >= self.ngram_size)
            & (ends < self.max_len)
        )
        # Skipped columns write 0, which amax ignores.
        values = torch.where(indexed, ends, 0).to(torch.int32)
        slots = rows * self._table_size + self._slots(grams)
        self.table.view(-1).scatter_reduce_(
            0, slots.reshape(-1), values.reshape(-1), reduce="amax"
        )

    def propose(
        self, *, rows: torch.Tensor, ctx_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Drafts that continue the latest earlier occurrence of each row's last tokens.

        `ctx_lens` ([bs]) counts the row's tokens including the one the drafts follow.
        Returns `(drafts [bs, num_drafts] int32, match_lens [bs] int32)`. `match_lens` is
        how many trailing tokens the earlier occurrence shares with the context, capped at
        max_match_len, and 0 when there is no occurrence; drafts are meaningless then. A
        continuation that runs into the context's end repeats from its start, which
        extends a loop of any period.
        """
        rows = rows.to(torch.int64)
        ctx_lens = ctx_lens.to(torch.int64)
        back_offsets = self._offsets[: self.max_match_len]
        suffix_positions = ctx_lens[:, None] - 1 - back_offsets
        suffix = self.tokens[
            rows[:, None], suffix_positions.clamp(min=0, max=self._last_col)
        ]
        grams = suffix[:, : self.ngram_size].flip(-1).to(torch.int64)
        ends = self.table[rows, self._slots(grams)].to(torch.int64)
        earlier_positions = ends[:, None] - 1 - back_offsets
        earlier = self.tokens[
            rows[:, None], earlier_positions.clamp(min=0, max=self._last_col)
        ]
        same = (earlier == suffix) & (earlier_positions >= 0)
        match_lens = same.to(torch.int32).cumprod(dim=1).sum(dim=1, dtype=torch.int32)
        # The table is hashed, so a slot can hold another n-gram: require the n-gram itself.
        found = (
            (ends < ctx_lens)
            & (match_lens >= self.ngram_size)
            & (self.ctx_lens[rows] == ctx_lens)
        )
        match_lens = torch.where(found, match_lens, 0)
        periods = (ctx_lens - ends).clamp(min=1)
        positions = ends[:, None] + self._offsets[: self.num_drafts] % periods[:, None]
        drafts = self.tokens[rows[:, None], positions.clamp(min=0, max=self._last_col)]
        return drafts, match_lens


# Shortest repeat that replaces the draft model's proposal, and the table size per request.
# Arbitrary starting points; no measurement behind them yet.
_NGRAM_SIZE = 4
_MAX_MATCH_LEN = 8
_TABLE_BITS = 18


class PromptLookupDrafter:
    """Swaps prompt-lookup drafts into a chain verify block where a request repeats itself.

    A verify block is `[bs, 1 + num_drafts]`: the bonus token, then the drafts that follow it.
    The verify decides what is accepted, so a swapped-in draft can change how many tokens a
    step commits but never which tokens the request outputs.

    Under tensor parallelism every rank holds its own drafter and must swap in the same
    drafts. They are integer functions of the request's tokens and of values the ranks
    already share, so they agree as long as every rank runs every call: a rank must not
    skip or drop the lookup on its own.
    """

    @staticmethod
    def memory_gb(*, num_rows: int, max_len: int, num_drafts: int) -> float:
        return (
            PromptLookupIndex.num_bytes(
                num_rows=num_rows,
                max_len=max_len,
                num_drafts=num_drafts,
                max_match_len=_MAX_MATCH_LEN,
                table_bits=_TABLE_BITS,
            )
            / (1 << 30)
        )

    def __init__(
        self,
        *,
        num_rows: int,
        max_len: int,
        num_drafts: int,
        device: torch.device,
        pin_memory: bool,
    ) -> None:
        self._pin_memory = pin_memory
        self._index = PromptLookupIndex(
            num_rows=num_rows,
            max_len=max_len,
            num_drafts=num_drafts,
            device=device,
            ngram_size=_NGRAM_SIZE,
            max_match_len=_MAX_MATCH_LEN,
            table_bits=_TABLE_BITS,
        )

    def load_requests(
        self,
        *,
        reqs,
        rows: torch.Tensor,
        seq_lens: torch.Tensor,
        bonus_tokens: torch.Tensor,
    ) -> None:
        """Index each prefilled request's tokens and place its first bonus token after them."""
        fill_ids = [req.get_fill_ids() for req in reqs]
        # One pinned staging copy for the batch: it is enqueued on the current stream
        # instead of waiting for it like a pageable copy.
        tokens = flatten_arrays_to_int64_tensor(
            fill_ids, self._index.tokens.device, self._pin_memory
        )
        start = 0
        for req, ids in zip(reqs, fill_ids):
            self._index.load(
                row=req.kv.req_pool_idx, tokens=tokens[start : start + len(ids)]
            )
            start += len(ids)
        self._index.set_last_tokens(rows=rows, positions=seq_lens, tokens=bonus_tokens)

    def swap_in(
        self, *, rows: torch.Tensor, prefix_lens: torch.Tensor, verify_tokens: torch.Tensor
    ) -> None:
        """Overwrite the drafts of the rows whose context ends in a repeat, in place.

        A repeat of a few tokens is often coincidence, so the lookup only takes over a
        row when it agrees with the draft model on the first draft; it then supplies
        the later positions, where the draft model is least reliable.
        """
        drafts, match_lens = self._index.propose(rows=rows, ctx_lens=prefix_lens + 1)
        use = (match_lens > 0) & (drafts[:, 0] == verify_tokens[:, 1])
        verify_tokens[:, 1:] = torch.where(
            use[:, None], drafts.to(verify_tokens.dtype), verify_tokens[:, 1:]
        )

    def commit(
        self,
        *,
        rows: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Record a verify step: `out_tokens[b, :commit_lens[b]]` follow row b's bonus token."""
        self._index.append(
            rows=rows,
            starts=prefix_lens.to(torch.int64) + 1,
            tokens=out_tokens,
            num_tokens=commit_lens,
        )
