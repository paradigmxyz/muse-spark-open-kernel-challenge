"""Prompt lookup beside the DFLASH draft model.

Each decode step DFLASH drafts ``block_size - 1`` tokens after the request's
last committed token (the anchor) and the target model verifies them. When the
request's most recent tokens, anchor included, already occurred earlier in the
same request -- its prompt, which carries earlier conversation turns, or its
own output -- the tokens that followed that earlier occurrence are a strong
proposal (edited code, quoted tool output, repeated tool calls). For every
request with a match of at least ``MIN_MATCH`` tokens, this module replaces the
DFLASH proposal row of the verify input with that continuation. Requests
without such a match verify DFLASH's row unchanged, and the draft model itself
runs exactly as without this module.

Correctness does not depend on the proposal. The target verifies every row and
the stock accept rule commits tokens:

* Greedy: the committed tokens are the target's argmax chain whatever the
  proposal; only how many of them one step commits changes.
* Target-only sampling (DFLASH's own drafts are point masses too): a
  deterministic proposal accepted with probability p(token), with the residual
  sampled otherwise, leaves the target distribution unchanged.
* A sampled candidate selector verifies against the q rows it drew its chain
  from, which would not describe a copied row; the worker therefore does not
  call ``propose`` on such steps (``commit`` still runs to keep rows current).

State: one int32 row per ``req_to_token`` row, holding the request's tokens.
It is written when a request's prefill runs (from the request's own token ids)
and appended with the committed tokens after each verify. A row is read only
while its length equals the request's committed length, and rows whose
``req_to_token_pool.req_generation`` changed since they were written (a new
request in the slot) are marked unreadable before the step reads them, so a
reused slot never exposes another request's tokens.
"""

from __future__ import annotations

import logging
from array import array
from typing import TYPE_CHECKING, List, Optional, Sequence

import torch

from sglang.kernels.ops.speculative.prompt_lookup import (
    FILL_META_FIELDS,
    prompt_lookup_commit,
    prompt_lookup_fill,
    prompt_lookup_propose,
)
from sglang.srt.environ import envs
from sglang.srt.utils import async_h2d
from sglang.srt.utils.common import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

logger = logging.getLogger(__name__)


class DFlashPromptLookup:
    # A match must cover at least this many trailing tokens (anchor included).
    MIN_MATCH = 12
    # Matches are measured up to this length; longer ones tie on recency.
    MAX_MATCH = 32

    def __init__(
        self,
        *,
        req_to_token_pool: ReqToTokenPool,
        block_size: int,
        device: torch.device,
        vocab_size: Optional[int] = None,
    ):
        rows, width = req_to_token_pool.req_to_token.shape
        self._pool = req_to_token_pool
        self._device = device
        self.block_size = int(block_size)
        # Prompts may hold ids the model never emits (e.g. multimodal pad
        # values); a copy containing one is not proposed.
        self.vocab_size = int(vocab_size) if vocab_size else (1 << 31) - 1
        # One verify block of headroom past the longest sequence.
        self.hist = torch.zeros(
            (rows, width + self.block_size), dtype=torch.int32, device=device
        )
        self.hist_len = torch.full((rows,), -1, dtype=torch.int32, device=device)
        # Per-request scratch of the propose kernel; it leaves both zeroed.
        self._best = torch.zeros((rows,), dtype=torch.int64, device=device)
        self._ticket = torch.zeros((rows,), dtype=torch.int32, device=device)
        # Host view of what each row holds: the pool generation it was written
        # for, and the length of its last prefill write (-1: none usable).
        self._written_generation = torch.full((rows,), -1, dtype=torch.int64)
        self._written_len: List[int] = [-1] * rows

    @classmethod
    def maybe_create(
        cls,
        *,
        req_to_token_pool: Optional[ReqToTokenPool],
        block_size: int,
        device: torch.device,
        vocab_size: Optional[int] = None,
        tp_group=None,
    ) -> Optional["DFlashPromptLookup"]:
        """Build the lookup, or None when it is switched off or cannot run.

        With ``tp_group``, the decision is the minimum over the group: every
        rank must verify the same rows, so one rank whose self-check fails
        turns the lookup off on all of them.
        """
        if not envs.SGLANG_DFLASH_PROMPT_LOOKUP.get() or block_size < 2:
            return None
        lookup = cls._create_local(
            req_to_token_pool=req_to_token_pool,
            block_size=block_size,
            device=device,
            vocab_size=vocab_size,
        )
        if tp_group is not None and tp_group.world_size > 1:
            enabled = torch.tensor(int(lookup is not None), dtype=torch.int32)
            torch.distributed.all_reduce(
                enabled, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
            )
            if lookup is not None and not int(enabled.item()):
                logger.warning(
                    "DFLASH prompt lookup disabled: not available on every TP rank."
                )
                lookup = None
        return lookup

    @classmethod
    def _create_local(
        cls,
        *,
        req_to_token_pool: Optional[ReqToTokenPool],
        block_size: int,
        device: torch.device,
        vocab_size: Optional[int],
    ) -> Optional["DFlashPromptLookup"]:
        if (
            req_to_token_pool is None
            or getattr(req_to_token_pool, "req_to_token", None) is None
            or getattr(req_to_token_pool, "req_generation", None) is None
        ):
            logger.info("DFLASH prompt lookup disabled: no request pool to index.")
            return None
        rows, width = req_to_token_pool.req_to_token.shape
        nbytes = rows * (width + int(block_size)) * 4
        limit = envs.SGLANG_DFLASH_PROMPT_LOOKUP_MAX_MB.get() << 20
        if nbytes > limit:
            logger.info(
                "DFLASH prompt lookup disabled: its token table would take %.1f MB "
                "(limit SGLANG_DFLASH_PROMPT_LOOKUP_MAX_MB=%d).",
                nbytes / (1 << 20),
                limit >> 20,
            )
            return None
        lookup = cls(
            req_to_token_pool=req_to_token_pool,
            block_size=block_size,
            device=device,
            vocab_size=vocab_size,
        )
        try:
            lookup._self_check()
        except Exception as e:
            logger.warning("DFLASH prompt lookup disabled: self-check failed: %s", e)
            return None
        logger.info(
            "DFLASH prompt lookup enabled: %d rows x %d tokens (%.1f MB).",
            rows,
            width + int(block_size),
            nbytes / (1 << 20),
        )
        return lookup

    def _self_check(self) -> None:
        """Compile the kernels and check them once on the pool's padding row 0,
        which no request owns, before serving starts."""
        period = self.MAX_MATCH
        seq_len = 2 * period - 1
        if seq_len + self.block_size > self.hist.shape[1] or period > self.vocab_size:
            return
        tokens = [t % period for t in range(seq_len + 1)]
        device = self._device
        # The same dtypes and layouts as a decode step (int64 row ids and
        # lengths) and a prefill write, so serving compiles nothing new.
        row = torch.zeros((1,), dtype=torch.int64, device=device)
        prefix_lens = torch.full((1,), seq_len, dtype=torch.int64, device=device)
        self._stage_and_fill(
            [(0, 0, 0, seq_len, seq_len)], [array("q", tokens[:seq_len])], seq_len
        )
        draft = torch.full(
            (1, self.block_size), -1, dtype=torch.int64, device=device
        )
        draft[0, 0] = tokens[seq_len]
        self.propose(req_pool_indices=row, prefix_lens=prefix_lens, draft_tokens=draft)
        # The anchor is the last token of the second period: the proposal is
        # the start of the next one.
        expected = [tokens[seq_len]] + [
            (seq_len + 1 + j) % period for j in range(self.block_size - 1)
        ]
        commit_lens = torch.full((1,), 2, dtype=torch.int32, device=device)
        self.commit(
            req_pool_indices=row,
            prefix_lens=prefix_lens,
            draft_tokens=draft,
            commit_lens=commit_lens,
        )
        got = draft[0].tolist()
        got_len = int(self.hist_len[0])
        self.hist[0].zero_()
        self.hist_len[0] = -1
        if got != expected or got_len != seq_len + 2:
            raise RuntimeError(f"proposal {got} (expected {expected}), length {got_len}")

    def record_extend(self, batch: ScheduleBatch) -> None:
        """Write the tokens of this prefill (or prefill chunk) into the rows of
        its requests. A request whose row already holds its tokens up to the
        chunk start (an earlier chunk of the same prefill) gets only the new
        chunk; otherwise the whole prefix is written, including any part whose
        KV came from the prefix cache.
        """
        generation = self._pool.req_generation
        width = int(self.hist.shape[1])
        metas = []
        pieces = []
        num_tokens = 0
        max_count = 0
        for req, prefix_len, extend_len in zip(
            batch.reqs, batch.prefix_lens, batch.extend_lens, strict=True
        ):
            row = req.kv.req_pool_idx
            end = int(prefix_len) + int(extend_len)
            ids = req.full_untruncated_fill_ids
            row_generation = int(generation[row])
            same_owner = int(self._written_generation[row]) == row_generation
            self._written_generation[row] = row_generation
            if end > len(ids) or end + self.block_size > width:
                # The host does not hold every token of this row (or it would
                # not fit): leave the row unreadable.
                metas.append((row, 0, 0, 0, -1))
                self._written_len[row] = -1
                continue
            continues = same_owner and self._written_len[row] == prefix_len
            start = int(prefix_len) if continues else 0
            count = end - start
            if count > 0:
                pieces.append(ids[start:end])
            metas.append((row, start, num_tokens, count, end))
            num_tokens += count
            max_count = max(max_count, count)
            self._written_len[row] = end
        if metas:
            self._stage_and_fill(metas, pieces, max_count)

    def _stage_and_fill(
        self, metas: List[tuple], pieces: List[Sequence[int]], max_count: int
    ) -> None:
        """One pinned staging buffer (metadata, then tokens), one copy, one launch."""
        # Pad the metadata to 16 bytes so the token part keeps one alignment.
        meta_len = -(-len(metas) * FILL_META_FIELDS // 4) * 4
        num_tokens = sum(len(piece) for piece in pieces)
        pin = is_pin_memory_available(self._device)
        staging = torch.empty((meta_len + num_tokens,), dtype=torch.int32, pin_memory=pin)
        staging[: len(metas) * FILL_META_FIELDS].copy_(
            torch.tensor(metas, dtype=torch.int32).view(-1)
        )
        offset = meta_len
        for piece in pieces:
            count = len(piece)
            if isinstance(piece, array) and piece.typecode == "q":
                # A fresh slice owned here: read it without a Python-level copy.
                values = torch.frombuffer(piece, dtype=torch.int64)
            else:
                values = torch.as_tensor(piece, dtype=torch.int64)
            staging[offset : offset + count].copy_(values)
            offset += count
        staged = staging.to(self._device, non_blocking=pin)
        prompt_lookup_fill(
            self.hist,
            self.hist_len,
            staged[: len(metas) * FILL_META_FIELDS].view(len(metas), FILL_META_FIELDS),
            staged[meta_len:],
            max_count,
        )

    def begin_decode_step(self, batch: ScheduleBatch, bs: int) -> bool:
        """Mark rows that changed owners since they were written as unreadable.

        Returns whether this step can use prompt lookup at all; when it
        cannot, neither ``propose`` nor ``commit`` may run, which leaves every
        row of the batch unreadable from the next step on.
        """
        rows = batch.req_pool_indices_cpu
        if rows is None or rows.numel() != bs or bs > self._best.numel():
            return False
        current = self._pool.req_generation[rows]
        stale = current != self._written_generation[rows]
        if bool(stale.any()):
            stale_rows = rows[stale]
            self._written_generation[stale_rows] = current[stale]
            stale_list = stale_rows.tolist()
            for row in stale_list:
                self._written_len[row] = -1
            # index_fill_ with a pinned-copied index enqueues without a host sync.
            self.hist_len.index_fill_(
                0, async_h2d(stale_list, dtype=torch.int64, device=self._device), -1
            )
        return True

    def propose(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> None:
        """Replace the proposal row (columns 1..) of every request in
        ``draft_tokens`` [bs, block_size] that has a long enough match."""
        prompt_lookup_propose(
            self.hist,
            self.hist_len,
            self._best,
            self._ticket,
            req_pool_indices,
            prefix_lens,
            draft_tokens,
            self.MIN_MATCH,
            self.MAX_MATCH,
            self.vocab_size,
        )

    def commit(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Append the tokens this verify committed (the anchor and the accepted
        proposals, ``draft_tokens[b, :commit_lens[b]]``)."""
        prompt_lookup_commit(
            self.hist,
            self.hist_len,
            req_pool_indices,
            prefix_lens,
            draft_tokens,
            commit_lens,
        )
