"""Prompt lookup beside the DFlash draft.

Each request's tokens (prompt and committed output) sit in a GPU row indexed by
req_pool_idx. Before verify, the longest earlier match of the sequence's last
tokens gives a continuation. Where it parts from DFlash's draft, a tally per
(match length, agreement depth) bucket of which chain the target took at the
first differing position decides whether the continuation replaces the draft's
tail. Verify shows the target's token there whichever chain it checked, so both
choices feed the tally; a bucket starts on DFlash and moves only on evidence.
"""

from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl

# Longer matches count as this long.
MAX_MATCH = 32
# Buckets: match length of at least 1, 2, 4, 8 or 16 tokens, times agreement depth 0, 1, 2, 3+.
NUM_DEPTHS = 4
NUM_BUCKETS = 5 * NUM_DEPTHS
# Arbitrary; 32 slices keep a 131K-token row to a few blocks per program.
_MATCH_BLOCK = 1024
_MATCH_SPLITS = 32


@triton.jit
def _lookup_splice_kernel(
    history_ptr,
    history_stride,
    rows_ptr,
    seq_lens_ptr,
    match_keys_ptr,
    arrivals_ptr,
    draft_tokens_ptr,
    draft_stride,
    tallies_ptr,
    buckets_ptr,
    depths_ptr,
    alt_tokens_ptr,
    spliced_ptr,
    candidate_ids_ptr,
    candidate_stride0,
    candidate_stride1,
    candidate_stride2,
    q_ptr,
    q_stride0,
    q_stride1,
    q_stride2,
    top_k,
    block_size,
    MAX_MATCH: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    DRAFT_BLOCK: tl.constexpr,
    NUM_DEPTHS: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_Q: tl.constexpr,
):
    r = tl.program_id(0)
    split = tl.program_id(1)
    row = tl.load(rows_ptr + r).to(tl.int64)
    # Position of the bonus token, the sequence's last.
    end = tl.load(seq_lens_ptr + r).to(tl.int32)
    base = history_ptr + row * history_stride
    last = tl.load(base + end)
    span = tl.cdiv(end, NUM_SPLITS)
    lo = split * span
    hi = tl.minimum(lo + span, end)
    best = tl.zeros((), dtype=tl.int32)
    for start in range(lo, hi, BLOCK):
        pos = start + tl.arange(0, BLOCK)
        alive = pos < hi
        alive = alive & (tl.load(base + pos, mask=alive, other=-1) == last)
        length = alive.to(tl.int32)
        k = tl.full((), 1, dtype=tl.int32)
        while (k < MAX_MATCH) & (tl.max(alive.to(tl.int32), axis=0) > 0):
            want = tl.load(base + end - k, mask=end >= k, other=-2)
            alive = alive & (pos >= k)
            alive = alive & (tl.load(base + pos - k, mask=alive, other=-1) == want)
            length += alive.to(tl.int32)
            k += 1
        # Longest match first, then the latest.
        key = tl.where(length > 0, (length << 24) | pos, 0)
        best = tl.maximum(best, tl.max(key, axis=0))
    if best > 0:
        tl.atomic_max(match_keys_ptr + r, best)
    # The last slice to arrive splices; the acq_rel atomics order the others' maxima before it.
    if tl.atomic_add(arrivals_ptr + r, 1) == NUM_SPLITS - 1:
        tl.store(arrivals_ptr + r, 0)
        key = tl.atomic_xchg(match_keys_ptr + r, 0)
        length = key >> 24
        match_end = key & 0xFFFFFF
        i = tl.arange(0, DRAFT_BLOCK)
        in_draft = (i >= 1) & (i < block_size)
        has_match = length > 0
        # A match ending next to the bonus token repeats with that period.
        period = tl.maximum(end - match_end, 1)
        copies = tl.load(
            base + match_end + 1 + (i - 1) % period,
            mask=in_draft & has_match,
            other=-1,
        ).to(tl.int64)
        drafts = tl.load(
            draft_tokens_ptr + r * draft_stride + i, mask=i < block_size, other=-1
        )
        first = tl.min(tl.where(in_draft & (copies != drafts), i, DRAFT_BLOCK), axis=0)
        depth = first - 1
        valid = has_match & (first < block_size)
        length_bucket = (
            (length >= 2).to(tl.int32)
            + (length >= 4).to(tl.int32)
            + (length >= 8).to(tl.int32)
            + (length >= 16).to(tl.int32)
        )
        bucket = tl.where(
            valid, length_bucket * NUM_DEPTHS + tl.minimum(depth, NUM_DEPTHS - 1), 0
        )
        lookup_wins = tl.load(tallies_ptr + 2 * bucket)
        dflash_wins = tl.load(tallies_ptr + 2 * bucket + 1)
        splice = valid & (lookup_wins > dflash_wins)
        take = in_draft & (i >= first) & splice
        tl.store(draft_tokens_ptr + r * draft_stride + i, copies, mask=take)
        # The chain verify does not check, at the first differing position.
        alt_token = tl.sum(tl.where(i == first, tl.where(splice, drafts, copies), 0), axis=0)
        tl.store(buckets_ptr + r, tl.where(valid, bucket, -1))
        tl.store(depths_ptr + r, depth)
        tl.store(alt_tokens_ptr + r, alt_token)
        tl.store(spliced_ptr + r, splice.to(tl.int32))
        if HAS_Q:
            # A copied token is a point mass for the sampled verify.
            j = tl.arange(0, TOP_K)
            keep = take[:, None] & (j[None, :] < top_k)
            tl.store(
                candidate_ids_ptr
                + r * candidate_stride0
                + (i[:, None] - 1) * candidate_stride1
                + j[None, :] * candidate_stride2,
                copies[:, None] + tl.zeros((DRAFT_BLOCK, TOP_K), dtype=tl.int64),
                mask=keep,
            )
            tl.store(
                q_ptr + r * q_stride0 + (i[:, None] - 1) * q_stride1 + j[None, :] * q_stride2,
                tl.full((DRAFT_BLOCK, TOP_K), 1.0, dtype=tl.float32),
                mask=keep,
            )


@triton.jit
def _commit_kernel(
    history_ptr,
    history_stride,
    rows_ptr,
    seq_lens_ptr,
    out_tokens_ptr,
    out_stride,
    commit_lens_ptr,
    tallies_ptr,
    buckets_ptr,
    depths_ptr,
    alt_tokens_ptr,
    spliced_ptr,
    DRAFT_BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    row = tl.load(rows_ptr + r).to(tl.int64)
    end = tl.load(seq_lens_ptr + r).to(tl.int64)
    base = history_ptr + row * history_stride
    num_accept = tl.load(commit_lens_ptr + r)
    i = tl.arange(0, DRAFT_BLOCK)
    keep = i < num_accept
    accept_tokens = tl.load(out_tokens_ptr + r * out_stride + i, mask=keep, other=0)
    tl.store(base + end + 1 + i, accept_tokens.to(tl.int32), mask=keep)
    bucket = tl.load(buckets_ptr + r)
    if bucket >= 0:
        depth = tl.load(depths_ptr + r)
        num_correct = num_accept - 1
        spliced = tl.load(spliced_ptr + r) != 0
        bonus_token = tl.sum(tl.where(i == num_correct, accept_tokens, 0), axis=0)
        chosen_won = num_correct > depth
        alt_won = (num_correct == depth) & (tl.load(alt_tokens_ptr + r) == bonus_token)
        lookup_won = tl.where(spliced, chosen_won, alt_won)
        dflash_won = tl.where(spliced, alt_won, chosen_won)
        tl.atomic_add(tallies_ptr + 2 * bucket, lookup_won.to(tl.int32))
        tl.atomic_add(tallies_ptr + 2 * bucket + 1, dflash_won.to(tl.int32))


class DFlashPromptLookup:
    """Token rows on the GPU and the splice of their continuations into DFlash's drafts."""

    def __init__(
        self, *, num_rows: int, max_len: int, block_size: int, device: torch.device
    ):
        self._block_size = int(block_size)
        self._draft_block = triton.next_power_of_2(self._block_size)
        # Room for a verify block past the longest sequence.
        self._history = torch.zeros(
            (num_rows, max_len + 2 * self._block_size), dtype=torch.int32, device=device
        )
        # Host view of what each row holds: the owning rid and how many prompt tokens are in.
        self._owners: List[Optional[str]] = [None] * num_rows
        self._written: List[int] = [0] * num_rows
        # [bucket, (prompt lookup took the first differing position, DFlash did)].
        self._tallies = torch.zeros((NUM_BUCKETS, 2), dtype=torch.int32, device=device)
        # Per batch slot, from the splice to the commit of one step.
        self._match_keys = torch.zeros((num_rows,), dtype=torch.int32, device=device)
        self._arrivals = torch.zeros((num_rows,), dtype=torch.int32, device=device)
        self._buckets = torch.full((num_rows,), -1, dtype=torch.int32, device=device)
        self._depths = torch.zeros((num_rows,), dtype=torch.int32, device=device)
        self._alt_tokens = torch.zeros((num_rows,), dtype=torch.int64, device=device)
        self._spliced = torch.zeros((num_rows,), dtype=torch.int32, device=device)

    def write_prefill(
        self,
        *,
        reqs,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        bonus_tokens: torch.Tensor,
    ) -> None:
        """Copy each request's new tokens into its row, then the bonus token after them."""
        for req in reqs:
            row = req.kv.req_pool_idx
            start = self._written[row] if self._owners[row] == req.rid else 0
            end = req.extend_end
            if end > start:
                tokens = torch.frombuffer(req.full_untruncated_fill_ids, dtype=torch.int64)
                # Pinned: from pageable memory a long copy waits for the stream.
                self._history[row, start:end].copy_(
                    tokens[start:end].to(torch.int32).pin_memory(), non_blocking=True
                )
            self._owners[row] = req.rid
            self._written[row] = max(start, end)
        # A chunk's bonus token is overwritten by the next chunk's tokens.
        self._history[req_pool_indices, seq_lens] = bonus_tokens.to(torch.int32)

    def splice(
        self,
        *,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        selector_sample: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Replace the tail of each draft row in place where its bucket favours the continuation."""
        bs = draft_tokens.shape[0]
        if bs == 0:
            return
        if selector_sample is None:
            candidate_ids, q = draft_tokens, self._tallies
            candidate_strides, q_strides, top_k = (0, 0, 0), (0, 0, 0), 1
        else:
            candidate_ids, q = selector_sample
            candidate_strides, q_strides = candidate_ids.stride(), q.stride()
            top_k = candidate_ids.shape[-1]
        _lookup_splice_kernel[(bs, _MATCH_SPLITS)](
            self._history,
            self._history.stride(0),
            req_pool_indices,
            seq_lens,
            self._match_keys,
            self._arrivals,
            draft_tokens,
            draft_tokens.stride(0),
            self._tallies,
            self._buckets,
            self._depths,
            self._alt_tokens,
            self._spliced,
            candidate_ids,
            *candidate_strides,
            q,
            *q_strides,
            top_k,
            self._block_size,
            MAX_MATCH=MAX_MATCH,
            BLOCK=_MATCH_BLOCK,
            NUM_SPLITS=_MATCH_SPLITS,
            DRAFT_BLOCK=self._draft_block,
            NUM_DEPTHS=NUM_DEPTHS,
            TOP_K=triton.next_power_of_2(top_k),
            HAS_Q=selector_sample is not None,
            num_warps=4,
        )

    def commit(
        self,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Append each row's committed tokens after its bonus token and score the step's buckets."""
        bs = out_tokens.shape[0]
        if bs == 0:
            return
        _commit_kernel[(bs,)](
            self._history,
            self._history.stride(0),
            req_pool_indices,
            seq_lens,
            out_tokens,
            out_tokens.stride(0),
            commit_lens,
            self._tallies,
            self._buckets,
            self._depths,
            self._alt_tokens,
            self._spliced,
            DRAFT_BLOCK=self._draft_block,
            num_warps=1,
        )

    def tallies(self) -> torch.Tensor:
        """[NUM_BUCKETS, 2] counts so far; for tests and logs."""
        return self._tallies.clone()
