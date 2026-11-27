"""Prompt lookup on top of the DFlash draft block.

Each request's tokens live in one device row, so the longest suffix match runs
on the forward stream: under overlap scheduling the host does not know the
bonus token when the next step launches. Greedy verify commits the target's
argmax whatever was proposed, so a bad proposal only costs acceptance.
"""

from typing import Dict, List

import torch
import triton
import triton.language as tl

_MAX_NGRAM = 8
_SCAN_SPLITS = 32
_SCAN_BLOCK = 1024
# Bounds the host upload at turn start and the per-step scan to tokens that are
# recent enough to be quoted back. Arbitrary; retune on real conversations.
_SCAN_WINDOW = 65536
# Arbitrary until measured: DFlash is replaced outright only on a long match;
# a shorter match only replaces the tail of a block whose head agrees with it.
_MIN_FULL_MATCH = 8
_MIN_TAIL_MATCH = 4
_MIN_HEAD_AGREE = 2


@triton.jit
def _scan_suffix_match_kernel(
    tokens_ptr,
    tokens_stride,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    keys_ptr,
    scan_window,
    MAX_NGRAM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """keys[req, split] = (match length << 32) | position of the best match.

    The last known token sits at index prefix_lens[req]: the bonus token.
    """
    req = tl.program_id(0)
    split = tl.program_id(1)
    row = tokens_ptr + tl.load(req_pool_indices_ptr + req).to(tl.int64) * tokens_stride
    last = tl.load(prefix_lens_ptr + req).to(tl.int64)
    first = tl.maximum(last - scan_window, 0)
    per_split = (last - first + NUM_SPLITS - 1) // NUM_SPLITS
    start = first + split * per_split
    end = tl.minimum(start + per_split, last)

    offsets = tl.arange(0, BLOCK)
    best = tl.zeros((BLOCK,), dtype=tl.int64)
    for base in range(start, end, BLOCK):
        positions = base + offsets
        alive = positions < end
        match_len = tl.zeros((BLOCK,), dtype=tl.int64)
        for back in tl.static_range(MAX_NGRAM):
            suffix_token = tl.load(row + last - back, mask=last >= back, other=-1)
            token = tl.load(
                row + positions - back, mask=alive & (positions >= back), other=-2
            )
            alive = alive & (token == suffix_token)
            match_len += alive.to(tl.int64)
        # Longest match first, then the most recent one.
        keys = tl.where(match_len > 0, match_len * 4294967296 + positions, 0)
        best = tl.maximum(best, keys)
    tl.store(keys_ptr + req * NUM_SPLITS + split, tl.max(best, axis=0))


@triton.jit
def _splice_lookup_kernel(
    tokens_ptr,
    tokens_stride,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    keys_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    vocab_size,
    min_full_match,
    min_tail_match,
    min_head_agree,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_POW2: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    req = tl.program_id(0)
    split_keys = tl.load(keys_ptr + req * NUM_SPLITS + tl.arange(0, NUM_SPLITS))
    best = tl.max(split_keys, axis=0)
    match_len = best >> 32
    match_pos = best & 4294967295
    row = tokens_ptr + tl.load(req_pool_indices_ptr + req).to(tl.int64) * tokens_stride
    last = tl.load(prefix_lens_ptr + req).to(tl.int64)

    # Slot 0 of the block is the bonus token, never a proposal.
    slots = tl.arange(0, BLOCK_POW2)
    is_draft = (slots >= 1) & (slots < BLOCK_SIZE)
    source = match_pos + slots
    known = is_draft & (source <= last)
    lookup = tl.load(row + source, mask=known, other=-1).to(tl.int64)
    # Multimodal pad ids are hashes, not vocabulary ids.
    known = known & (lookup >= 0) & (lookup < vocab_size)

    draft_row = draft_tokens_ptr + req * draft_tokens_stride
    draft = tl.load(draft_row + slots, mask=slots < BLOCK_SIZE, other=0)
    differs = is_draft & ((lookup != draft) | (known == 0))
    head_agree = tl.min(tl.where(differs, slots, BLOCK_SIZE), axis=0) - 1
    use_lookup = (match_len >= min_full_match) | (
        (match_len >= min_tail_match) & (head_agree >= min_head_agree)
    )
    tl.store(draft_row + slots, lookup, mask=known & use_lookup)


@triton.jit
def _commit_tokens_kernel(
    tokens_ptr,
    tokens_stride,
    tokens_width,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    out_tokens_ptr,
    out_tokens_stride,
    commit_lens_ptr,
    BLOCK_POW2: tl.constexpr,
):
    """out_tokens[req, :commit_lens[req]] follow the bonus token at prefix_lens[req]."""
    req = tl.program_id(0)
    row = tokens_ptr + tl.load(req_pool_indices_ptr + req).to(tl.int64) * tokens_stride
    start = tl.load(prefix_lens_ptr + req).to(tl.int64) + 1
    slots = tl.arange(0, BLOCK_POW2)
    live = (slots < tl.load(commit_lens_ptr + req)) & (start + slots < tokens_width)
    committed = tl.load(
        out_tokens_ptr + req * out_tokens_stride + slots, mask=live, other=0
    )
    tl.store(row + start + slots, committed.to(tl.int32), mask=live)


class DFlashPromptLookup:
    """Per-request token rows, indexed by req_pool_idx and absolute position."""

    def __init__(
        self,
        *,
        num_rows: int,
        max_seq_len: int,
        block_size: int,
        vocab_size: int,
        device: torch.device,
    ) -> None:
        self._block_size = block_size
        self._block_pow2 = triton.next_power_of_2(block_size)
        self._vocab_size = vocab_size
        self._width = max_seq_len + 2 * block_size
        self._tokens = torch.zeros(
            (num_rows, self._width), dtype=torch.int32, device=device
        )
        self._keys = torch.empty(
            (num_rows, _SCAN_SPLITS), dtype=torch.int64, device=device
        )
        self._row_owner: Dict[int, str] = {}

    def _upload_cached_prefix(self, *, reqs: List, prefix_lens: List[int]) -> None:
        """A radix hit skips the forward, so those tokens never reach the device."""
        for req, prefix_len in zip(reqs, prefix_lens):
            row = req.kv.req_pool_idx
            if self._row_owner.get(row) == req.rid:
                continue
            self._row_owner[row] = req.rid
            start = max(0, prefix_len - _SCAN_WINDOW)
            if prefix_len > start:
                # Pinned: a pageable copy would block on the step still running.
                cached = torch.frombuffer(
                    req.full_untruncated_fill_ids[start:prefix_len], dtype=torch.int64
                )
                cached = cached.to(torch.int32).pin_memory()
                self._tokens[row, start:prefix_len].copy_(cached, non_blocking=True)

    def record_prefill(
        self,
        *,
        reqs: List,
        prefix_lens: List[int],
        req_pool_indices: torch.Tensor,
        extend_lens: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        bonus_tokens: torch.Tensor,
    ) -> None:
        self._upload_cached_prefix(reqs=reqs, prefix_lens=prefix_lens)
        rows = req_pool_indices.long()
        token_rows = torch.repeat_interleave(
            rows, extend_lens, output_size=positions.numel()
        )
        self._tokens[token_rows, positions.long()] = input_ids.to(torch.int32)
        # An unfinished chunk's bonus is a throwaway; the next chunk overwrites it.
        self._tokens[rows, seq_lens.long()] = bonus_tokens.to(torch.int32)

    def splice(
        self,
        *,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> None:
        """Overwrite draft_tokens [bs, block_size] in place where lookup wins."""
        bs = draft_tokens.shape[0]
        _scan_suffix_match_kernel[(bs, _SCAN_SPLITS)](
            self._tokens,
            self._tokens.stride(0),
            req_pool_indices,
            prefix_lens,
            self._keys,
            _SCAN_WINDOW,
            MAX_NGRAM=_MAX_NGRAM,
            NUM_SPLITS=_SCAN_SPLITS,
            BLOCK=_SCAN_BLOCK,
            num_warps=4,
        )
        _splice_lookup_kernel[(bs,)](
            self._tokens,
            self._tokens.stride(0),
            req_pool_indices,
            prefix_lens,
            self._keys,
            draft_tokens,
            draft_tokens.stride(0),
            self._vocab_size,
            _MIN_FULL_MATCH,
            _MIN_TAIL_MATCH,
            _MIN_HEAD_AGREE,
            BLOCK_SIZE=self._block_size,
            BLOCK_POW2=self._block_pow2,
            NUM_SPLITS=_SCAN_SPLITS,
            num_warps=1,
        )

    def commit(
        self,
        *,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> None:
        _commit_tokens_kernel[(out_tokens.shape[0],)](
            self._tokens,
            self._tokens.stride(0),
            self._width,
            req_pool_indices,
            prefix_lens,
            out_tokens,
            out_tokens.stride(0),
            commit_lens,
            BLOCK_POW2=self._block_pow2,
            num_warps=1,
        )
