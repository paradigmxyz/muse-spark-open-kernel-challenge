"""Request-local lookup extension of the DFlash verify block.

Opt-in with ``--speculative-dflash-lookup-extend``. When a DFlash block
``[anchor, d1 .. d(B-1)]`` together with the ``min_match - B`` tokens before the
anchor equals an earlier span of the *same* request's tokens (prompt plus
generated tokens), the ``B`` tokens that followed that span are verified as a
second block right after the drafted one, so one target pass can commit up to
``2B`` tokens instead of ``B``.

How the longer verify runs without new CUDA graphs: the second block of a
request is verified as an extra *pseudo request* of the same verify batch. It
shares the request's ``req_to_token`` row, starts at position ``P + B`` and
has ``seq_lens = P + B``, so its causal attention reads the first block's keys,
which every attention layer stores before it attends. A batch of ``bs``
requests of which ``n`` extend is one ordinary ``B``-token verify of ``bs + n``
rows, served by the captured graph of that batch size. Requests that do not
extend are untouched rows of the same batch.

Acceptance is the unchanged greedy prefix check on the concatenated
``2B``-token chain. Extension candidates that did not come from a lookup hit
are -1, which never equals a target argmax, so a request whose lookup missed
(or whose extension is wrong at its first token) commits exactly the tokens,
bonus and lengths of a plain ``B``-token step.

With ``--speculative-dflash-lookup-max-blocks N`` a request can carry up to
``N`` extension rows; row ``k`` verifies the continuation's tokens
``P + kB .. P + kB + B - 1`` as a pseudo request with ``seq_lens = P + kB``.
Row ``k`` is accepted only if the whole chain before it was, so a miss
anywhere commits what the shorter chain would have committed.

How many rows a request gets is decided on the host from the previous
processed step's hint, carried to the host with the step's other results
(nothing here synchronizes the device): 0 unless that step's lookup hit and its
drafted block was accepted in full; then one more row than that step had when
all of its rows were accepted in full (at most ``N``), else one.
"""

from __future__ import annotations

import logging
from array import array
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import torch

from sglang.kernels.ops.speculative.dflash_lookup import (
    lookup_commit,
    lookup_continuation,
    lookup_scan,
    write_token_rows,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch

logger = logging.getLogger(__name__)



def _token_array_prefix(req: "Req", length: int) -> torch.Tensor:
    """The request's first ``length`` token ids as an int64 CPU tensor."""
    ids = req.full_untruncated_fill_ids
    if len(ids) < length:
        ids = req.origin_input_ids + req.output_ids
    if length == 0:
        return torch.empty((0,), dtype=torch.int64)
    if isinstance(ids, array) and ids.typecode == "q":
        return torch.frombuffer(ids, dtype=torch.int64, count=length)
    return torch.tensor(list(ids[:length]), dtype=torch.int64)


class DFlashLookupExtension:
    """Token table, lookup and extension planning for one DFlash worker."""

    def __init__(
        self,
        *,
        block_size: int,
        min_match: int,
        device,
        max_blocks: int = 1,
        log_enabled: bool = False,
    ) -> None:
        if min_match < block_size:
            raise ValueError(
                "--speculative-dflash-lookup-min-match must be at least the block "
                f"size ({block_size}); got {min_match}."
            )
        if max_blocks < 1:
            raise ValueError(
                f"--speculative-dflash-lookup-max-blocks must be >= 1; got {max_blocks}."
            )
        self.block_size = int(block_size)
        self.min_match = int(min_match)
        self.max_blocks = int(max_blocks)
        self._zero_rows: Optional[torch.Tensor] = None
        self.device = device
        self.table: Optional[torch.Tensor] = None
        # Per-request end of this step's match, -1 between steps.
        self._best: Optional[torch.Tensor] = None
        # Counters for the log line (host side, from processed results).
        self.num_steps = 0
        self.num_extended_steps = 0
        self.num_extended_rows = 0
        self.num_rows_ext_accepted = 0
        self.num_ext_tokens_accepted = 0
        self.num_rows = 0
        self.num_hinted_rows = 0
        self.num_deep_rows = 0
        self.num_deep_tokens_accepted = 0
        self.log_interval = 500
        self.next_log_step = self.log_interval
        self.skip_reasons: set = set()
        self.log_enabled = log_enabled

    def ensure_table(self, req_to_token: torch.Tensor) -> torch.Tensor:
        if self.table is None:
            # One int32 row per req_to_token row, as wide as it.
            self.table = torch.full(
                tuple(req_to_token.shape), -1, dtype=torch.int32, device=self.device
            )
        return self.table

    # -- table writes ----------------------------------------------------

    def record_extend(
        self,
        *,
        batch: "ScheduleBatch",
        req_to_token: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        extend_lens_dev: torch.Tensor,
        num_extend_tokens: int,
        sampled_ids: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> None:
        """Write a prefill's tokens, its cached prefix (once per request row)
        and the token it sampled."""
        table = self.ensure_table(req_to_token)
        rows = batch.req_pool_indices.to(torch.int64)
        # The extended tokens, from the device copy the forward used.
        token_rows = torch.repeat_interleave(
            rows, extend_lens_dev.to(torch.int64), output_size=num_extend_tokens
        )
        table[token_rows, positions.to(torch.int64)] = input_ids.to(torch.int32)

        # The cached prefix of a request whose row this table has not seen.
        prefix_reqs = []
        for req, prefix_len in zip(batch.reqs, batch.prefix_lens):
            row = req.kv.req_pool_idx
            if req.spec_lookup_table_row != row and prefix_len > 0:
                prefix_reqs.append((row, int(prefix_len), req))
            req.spec_lookup_table_row = row
        if prefix_reqs:
            from sglang.srt.utils.common import is_pin_memory_available

            total = sum(length for _, length, _ in prefix_reqs)
            pin = is_pin_memory_available(self.device)
            host = torch.empty((total,), dtype=torch.int32, pin_memory=pin)
            meta = torch.empty((2 * len(prefix_reqs),), dtype=torch.int64, pin_memory=pin)
            offset = 0
            for i, (row, length, req) in enumerate(prefix_reqs):
                host[offset : offset + length].copy_(_token_array_prefix(req, length))
                meta[i] = row
                meta[len(prefix_reqs) + i] = length
                offset += length
            tokens = host.to(self.device, non_blocking=pin)
            meta = meta.to(self.device, non_blocking=pin)
            lens = meta[len(prefix_reqs) :]
            prefix_rows = torch.repeat_interleave(
                meta[: len(prefix_reqs)], lens, output_size=total
            )
            starts = torch.cumsum(lens, 0) - lens
            pos = torch.arange(total, device=self.device) - torch.repeat_interleave(
                starts, lens, output_size=total
            )
            table[prefix_rows, pos] = tokens

        # The sampled token sits at seq_len; a non-final chunk's is overwritten
        # by the next chunk.
        write_token_rows(table, rows, seq_lens, sampled_ids.view(-1, 1))

    # -- per decode step ---------------------------------------------------

    def scan(
        self,
        *,
        rows: torch.Tensor,
        anchor_pos: torch.Tensor,
        block_tokens: torch.Tensor,
        max_anchor_pos: int,
    ) -> None:
        """Find this step's matches (one kernel, before the verify)."""
        assert self.table is not None
        bs = block_tokens.shape[0]
        if self._best is None or self._best.numel() < bs:
            self._best = torch.full(
                (max(bs, 64),), -1, dtype=torch.int64, device=self.device
            )
        lookup_scan(
            self.table,
            rows,
            anchor_pos,
            block_tokens,
            self._best,
            self.min_match,
            max_anchor_pos,
        )

    def continuation(
        self,
        *,
        rows: torch.Tensor,
        anchor_pos: torch.Tensor,
        block_tokens: torch.Tensor,
        num_blocks: int = 1,
    ):
        """``(ext [bs, num_blocks * B], hit [bs])`` after :meth:`scan`; ext is
        -1 on a miss."""
        return lookup_continuation(
            self.table,
            rows,
            anchor_pos,
            block_tokens,
            self._best,
            num_blocks * self.block_size,
        )

    def commit(
        self,
        *,
        rows: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
        ext_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Write the committed tokens (drafts then bonus) after each anchor and
        return the per-request int32 hint for the next step (see the module
        docstring). ``ext_rows`` holds each request's extension rows this step
        (None: none). Columns past a row's commit hold padding, past every
        position a later lookup reads before it is overwritten."""
        bs = out_tokens.shape[0]
        if ext_rows is None:
            if self._zero_rows is None or self._zero_rows.numel() < bs:
                self._zero_rows = torch.zeros(
                    (max(bs, 64),), dtype=torch.int32, device=self.device
                )
            ext_rows = self._zero_rows
        return lookup_commit(
            self.table,
            rows,
            prefix_lens,
            out_tokens,
            commit_lens,
            self._best,
            self.block_size,
            ext_rows,
            self.max_blocks,
        )

    def choose_rows(
        self, reqs: Sequence["Req"], capacity: int
    ) -> Tuple[List[int], List[int]]:
        """Extension rows for this step as ``(request index, k)`` lists,
        ``k = 1..`` per request, from the requests' hints. Lower ``k`` first
        across the batch, so a request's rows stay contiguous and ``capacity``
        spare graph rows are shared before any request gets a second row."""
        want = [min(int(req.spec_extend_hint), self.max_blocks) for req in reqs]
        ext_req: List[int] = []
        ext_k: List[int] = []
        for k in range(1, self.max_blocks + 1):
            for i, w in enumerate(want):
                if w >= k:
                    if len(ext_req) >= capacity:
                        return ext_req, ext_k
                    ext_req.append(i)
                    ext_k.append(k)
        return ext_req, ext_k

    def note_step(
        self, num_extended: int, num_hinted: int, batch_size: int, num_deep: int = 0
    ) -> None:
        """``num_extended``: extension rows this step (all ``k``); ``num_deep``:
        those with ``k >= 2``."""
        self.num_steps += 1
        self.num_deep_rows += num_deep
        self.num_rows += batch_size
        self.num_hinted_rows += num_hinted
        if num_extended:
            self.num_extended_steps += 1
            self.num_extended_rows += num_extended
        if self.num_steps >= self.next_log_step:
            self.next_log_step = self.num_steps + self.log_interval
            self.log_stats()

    def note_skip(self, reason: str) -> None:
        if reason not in self.skip_reasons:
            self.skip_reasons.add(reason)
            if self.log_enabled:
                logger.info("DFLASH lookup extension skipped a step: %s.", reason)

    def log_stats(self) -> None:
        if not self.log_enabled:
            return
        logger.info(
            "DFLASH lookup extension: steps=%d rows=%d hinted_rows=%d "
            "extended_steps=%d extension_rows=%d rows_with_accepted_extension=%d "
            "accepted_extension_tokens=%d extension_rows_beyond_first=%d "
            "accepted_tokens_beyond_first=%d",
            self.num_steps,
            self.num_rows,
            self.num_hinted_rows,
            self.num_extended_steps,
            self.num_extended_rows,
            self.num_rows_ext_accepted,
            self.num_ext_tokens_accepted,
            self.num_deep_rows,
            self.num_deep_tokens_accepted,
        )


def scatter_chain(
    base: torch.Tensor,
    ext_req: torch.Tensor,
    ext_k: torch.Tensor,
    ext: torch.Tensor,
    fill,
    width: int,
) -> torch.Tensor:
    """``[bs, width]`` chain: ``base [bs, B]`` in columns ``0..B-1`` and each
    extension row ``i`` (``ext [n, B]``) in columns ``ext_k[i] * B ..`` of
    request ``ext_req[i]``; ``fill`` elsewhere."""
    bs, block = base.shape
    out = torch.full((bs, width), fill, dtype=base.dtype, device=base.device)
    out[:, :block] = base
    if ext_req.numel():
        cols = ext_k.unsqueeze(1) * block + torch.arange(block, device=base.device)
        out[ext_req.unsqueeze(1), cols] = ext.to(base.dtype)
    return out


def chain_row_index(
    bs: int, block: int, ext_req: torch.Tensor, ext_k: torch.Tensor, width: int
) -> torch.Tensor:
    """Flat index into the verify batch (``bs`` rows, then the ``n`` extension
    rows in order, ``B`` tokens each) of every ``[bs, width]`` chain position.
    Positions without a row point at the request's first token; they lie past
    its commit and are never written."""
    device = ext_req.device
    offsets = torch.arange(block, device=device)
    first = torch.arange(bs, device=device).unsqueeze(1) * block
    src = first.expand(bs, width).clone()
    src[:, :block] = first + offsets
    n = ext_req.numel()
    if n:
        cols = ext_k.unsqueeze(1) * block + offsets
        src[ext_req.unsqueeze(1), cols] = (
            bs * block + torch.arange(n, device=device).unsqueeze(1) * block + offsets
        )
    return src
