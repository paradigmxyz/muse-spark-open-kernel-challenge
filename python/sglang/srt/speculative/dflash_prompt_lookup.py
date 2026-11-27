"""Prompt lookup beside DFLASH: what follows the latest earlier match of a suffix."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Dict

import numpy as np
import torch
import triton
import triton.language as tl

from sglang.srt.runtime_context import get_spec
from sglang.srt.utils import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

# Arbitrary: 64 programs of 1024 lanes stride over each row.
_BLOCK = 1024
NUM_SPLITS = 64
# Suffix tokens compared unrolled; past them a lane block stops once no lane matches.
_UNROLL = 8


class PromptLookupDrafter:
    """Each request's tokens on the device, one row per ``req_to_token`` row."""

    def __init__(self, runner, block_size: int):
        spec, req_to_token_pool, device = get_spec(), runner.req_to_token_pool, runner.device
        self.min_match = spec.speculative_dflash_prompt_lookup
        self.max_ngram = max(spec.speculative_dflash_prompt_lookup_max_ngram, self.min_match)
        self.vocab_size = runner.model_config.vocab_size
        num_rows = req_to_token_pool.req_to_token.shape[0]
        # -1 = no token. A commit writes a whole block past the last token.
        width = req_to_token_pool.max_context_len + 2 * block_size
        self.tokens = torch.full((num_rows, width), -1, dtype=torch.int32, device=device)
        self._best = torch.empty((num_rows, 2 * NUM_SPLITS), dtype=torch.int64, device=device)
        self._pin = is_pin_memory_available(device)
        # Rows refill on a request's first step there: no other request's tokens remain.
        self._owners: Dict[int, weakref.ref] = {}

    def draft(
        self, batch: ScheduleBatch, bonus_pos: torch.Tensor, bonus_tokens: torch.Tensor,
        drafts: torch.Tensor,
    ) -> None:
        """Records bonus tokens; greedy batches take history matches as ``drafts``."""
        for req in batch.reqs:
            row = req.kv.req_pool_idx
            owner = self._owners.get(row)
            if owner is not None and owner() is req:
                continue
            self._owners[row] = weakref.ref(req)
            ids = np.concatenate((req.origin_input_ids, req.output_ids)).astype(np.int64)
            # Multimodal pad ids keep their positions but never match.
            ids = np.where((ids >= 0) & (ids < self.vocab_size), ids, -1)
            host = torch.from_numpy(ids.astype(np.int32))
            if self._pin:
                host = host.pin_memory()
            self.tokens[row, : len(ids)].copy_(host, non_blocking=self._pin)
        # Sampled verification needs the draft distribution of every draft.
        sampling_info = batch.sampling_info
        if not (sampling_info is None or sampling_info.is_all_greedy):
            rows = batch.req_pool_indices.to(torch.int64)
            self.tokens[rows, bonus_pos.to(torch.int64)] = bonus_tokens.to(torch.int32)
            return
        prompt_lookup(
            self.tokens, batch.req_pool_indices, bonus_pos, bonus_tokens, drafts, self._best,
            max_ngram=self.max_ngram, min_ngram=self.min_match,
        )

    def commit(
        self, batch: ScheduleBatch, bonus_pos: torch.Tensor, out_tokens: torch.Tensor
    ) -> None:
        # out_tokens: accepted drafts, new bonus, then garbage overwritten before reads.
        bs, j = out_tokens.shape
        _commit_tokens_kernel[(bs,)](
            self.tokens, self.tokens.stride(0), batch.req_pool_indices, bonus_pos,
            out_tokens.contiguous(), J=j, JP=triton.next_power_of_2(j),
        )


@triton.jit
def _commit_tokens_kernel(tok_ptr, tok_stride, rpi_ptr, pos_ptr, out_ptr, J: tl.constexpr,
                          JP: tl.constexpr):
    # tokens[rpi[b], pos[b] + 1 + j] = int32(out[b, j])
    b = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, JP)
    row = tl.load(rpi_ptr + b).to(tl.int64)
    p = tl.load(pos_ptr + b).to(tl.int64) + 1 + j
    v = tl.load(out_ptr + b * J + j, mask=j < J)
    tl.store(tok_ptr + row * tok_stride + p, v.to(tl.int32), mask=j < J)


@triton.jit
def _prompt_lookup_scan_kernel(
    tokens_ptr, tokens_row_stride, rows_ptr, last_ptr, bonus_ptr, bonus_stride, best_ptr,
    MAX_NGRAM: tl.constexpr, MIN_NGRAM: tl.constexpr, UNROLL: tl.constexpr, BLOCK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    # Lane e scores the n-gram ending at e against the suffix ending at the bonus,
    # never read back; the best two (longest, then latest) pack as (n << 32) | e.
    b = tl.program_id(0)
    split = tl.program_id(1)
    row = tl.load(rows_ptr + b).to(tl.int64)
    last = tl.load(last_ptr + b).to(tl.int64)
    bonus = tl.load(bonus_ptr + b * bonus_stride).to(tl.int32)
    base = tokens_ptr + row * tokens_row_stride
    if split == 0:
        tl.store(base + last, bonus)
    best = tl.zeros([BLOCK], dtype=tl.int64)
    second = tl.zeros([BLOCK], dtype=tl.int64)
    start = split.to(tl.int64) * BLOCK
    while start < last:
        ends = start + tl.arange(0, BLOCK)
        alive = (ends < last) & (tl.load(base + ends, mask=ends < last, other=-2) == bonus)
        n = alive.to(tl.int64)
        # Loads masked by the matches at a group's start, not the last one, issue together.
        lead = alive
        for i in tl.static_range(1, UNROLL):
            if i < MAX_NGRAM:
                q = tl.load(base + last - i, mask=last >= i, other=-1)
                t = tl.load(base + ends - i, mask=lead & (ends >= i), other=-2)
                alive = alive & (ends >= i) & (t == q)
                n += alive.to(tl.int64)
        if MAX_NGRAM > UNROLL:
            k = last * 0 + UNROLL
            more = tl.max(alive.to(tl.int32), axis=0) > 0
            while more:
                lead = alive
                for s in tl.static_range(UNROLL):
                    alive = alive & (ends >= k + s) & (ends * 0 + k + s < MAX_NGRAM)
                    qk = tl.load(base + last - k - s, mask=last >= k + s, other=-1)
                    tk = tl.load(base + ends - k - s, mask=lead & (ends >= k + s), other=-2)
                    alive = alive & (tk == qk)
                    n += alive.to(tl.int64)
                k += UNROLL
                more = (k < MAX_NGRAM) & (tl.max(alive.to(tl.int32), axis=0) > 0)
        hit = tl.where(n >= MIN_NGRAM, (n << 32) | ends, 0)
        second = tl.maximum(second, tl.minimum(best, hit))
        best = tl.maximum(best, hit)
        start += NUM_SPLITS * BLOCK
    top = tl.max(best, axis=0)
    out = best_ptr + b * 2 * NUM_SPLITS + split
    tl.store(out, top)
    tl.store(out + NUM_SPLITS, tl.max(tl.where(best == top, second, best), axis=0))


@triton.jit
def _prompt_lookup_draft_kernel(
    tokens_ptr, tokens_row_stride, rows_ptr, last_ptr, best_ptr, drafts_ptr, drafts_row_stride,
    NUM_DRAFTS: tl.constexpr, BLOCK_D: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.load(rows_ptr + b).to(tl.int64)
    last = tl.load(last_ptr + b).to(tl.int64)
    found = tl.load(best_ptr + b * 2 * NUM_SPLITS + tl.arange(0, 2 * NUM_SPLITS))
    best = tl.max(found, axis=0)
    older = tl.max(tl.where(found == best, 0, found), axis=0)
    j = tl.arange(0, BLOCK_D)
    # Scalars enter masks as blocks: the Triton interpreter cannot AND the two.
    zeros = j.to(tl.int64) * 0
    best_j, older_j = zeros + best, zeros + older
    base = tokens_ptr + row * tokens_row_stride + 1 + j
    pos = (best_j << 32) >> 32
    ok = (j < NUM_DRAFTS) & (best_j > 0) & (pos + 1 + j <= last)
    tok = tl.load(base + pos, mask=ok, other=-1)
    # The chain ends at a position without a token (-1: multimodal padding) and where
    # an older occurrence of the same length (ending earlier, so in range) differs.
    same = ok & ((older_j >> 32) == (best_j >> 32))
    alt = tl.load(base + ((older_j << 32) >> 32), mask=same, other=-1)
    alt = tl.where(same, alt, tok)
    ok = ok & (tok >= 0) & (alt == tok)
    num_drafts = tl.min(tl.where(ok, BLOCK_D, j), axis=0)
    out = drafts_ptr + b * drafts_row_stride + j
    tl.store(out, tok.to(drafts_ptr.dtype.element_ty), mask=j < num_drafts)


def prompt_lookup(
    tokens: torch.Tensor, rows: torch.Tensor, last: torch.Tensor, bonus: torch.Tensor,
    drafts: torch.Tensor, best: torch.Tensor, *, max_ngram: int, min_ngram: int,
) -> None:
    """Stores ``bonus[b]`` at ``tokens[rows[b], last[b]]``, then overwrites the leading
    ``drafts[b]`` (unit inner stride).
    ``best``: int64 scratch, >= [bs, 2 * NUM_SPLITS]."""
    bs, num_drafts = drafts.shape
    if bs == 0:
        return
    _prompt_lookup_scan_kernel[(bs, NUM_SPLITS)](
        tokens, tokens.stride(0), rows, last, bonus, bonus.stride(0), best, MAX_NGRAM=max_ngram,
        MIN_NGRAM=min_ngram, UNROLL=_UNROLL, BLOCK=_BLOCK, NUM_SPLITS=NUM_SPLITS,
    )
    _prompt_lookup_draft_kernel[(bs,)](
        tokens, tokens.stride(0), rows, last, best, drafts, drafts.stride(0), NUM_DRAFTS=num_drafts,
        BLOCK_D=triton.next_power_of_2(num_drafts), NUM_SPLITS=NUM_SPLITS,
    )
