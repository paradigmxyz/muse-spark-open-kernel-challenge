from __future__ import annotations

import torch
import triton
import triton.language as tl

_POS_BITS = 26
_MAX_MATCH = 16
_SCAN_BLOCK = 256
_SCAN_PROGRAMS = 512


@triton.jit(do_not_specialize=["num_tokens", "num_slots"])
def _record_tokens_kernel(
    tok_of_loc_ptr,
    locs_ptr,
    tokens_ptr,
    num_tokens,
    num_slots,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < num_tokens
    locs = tl.load(locs_ptr + offs, mask=in_range, other=-1).to(tl.int64)
    tokens = tl.load(tokens_ptr + offs, mask=in_range, other=-1)
    valid = in_range & (locs >= 0) & (locs < num_slots)
    tl.store(tok_of_loc_ptr + locs, tokens.to(tl.int32), mask=valid)


@triton.jit
def _history_token(tok_of_loc_ptr, req_row_ptr, pos, seq_len, bonus, num_slots, mask):
    in_kv = mask & (pos >= 0) & (pos < seq_len)
    loc = tl.load(req_row_ptr + pos, mask=in_kv, other=-1).to(tl.int64)
    known = in_kv & (loc >= 0) & (loc < num_slots)
    tok = tl.load(tok_of_loc_ptr + loc, mask=known, other=-1)
    return tl.where(mask & (pos == seq_len), bonus, tok)


@triton.jit(do_not_specialize=["num_slots", "num_splits"])
def _scan_matches_kernel(
    tok_of_loc_ptr,
    req_to_token_ptr,
    req_to_token_stride,
    req_pool_indices_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    best_key_ptr,
    num_slots,
    num_splits,
    MAX_MATCH: tl.constexpr,
    POS_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    seq_len = tl.load(seq_lens_ptr + row).to(tl.int32)
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    req_row_ptr = req_to_token_ptr + req_idx * req_to_token_stride
    bonus = tl.load(draft_tokens_ptr + row * draft_tokens_stride).to(tl.int32)

    chunk = (seq_len + num_splits - 1) // num_splits
    lo = split * chunk
    hi = tl.minimum(lo + chunk, seq_len)
    best = tl.zeros((BLOCK,), dtype=tl.int32)
    for start in range(lo, hi, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        alive = offs < hi
        match_len = tl.zeros((BLOCK,), dtype=tl.int32)
        for i in tl.static_range(MAX_MATCH):
            query = _history_token(
                tok_of_loc_ptr,
                req_row_ptr,
                seq_len - i,
                seq_len,
                bonus,
                num_slots,
                seq_len >= 0,
            )
            tok = _history_token(
                tok_of_loc_ptr, req_row_ptr, offs - i, seq_len, bonus, num_slots, alive
            )
            alive = alive & (tok == query) & (query >= 0)
            match_len += alive.to(tl.int32)
        key = tl.where(match_len > 0, (match_len << POS_BITS) | offs, 0)
        best = tl.maximum(best, key)
    tl.atomic_max(best_key_ptr + row, tl.max(best, axis=0))


@triton.jit(do_not_specialize=["num_slots", "min_match"])
def _apply_matches_kernel(
    tok_of_loc_ptr,
    req_to_token_ptr,
    req_to_token_stride,
    req_pool_indices_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    verify_locs_ptr,
    verify_locs_stride,
    best_key_ptr,
    num_slots,
    min_match,
    tree_tokens_ptr,
    meta_ptr,
    meta_stride,
    POS_BITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_POW2: tl.constexpr,
    TREE: tl.constexpr = False,
):
    row = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + row).to(tl.int32)
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    req_row_ptr = req_to_token_ptr + req_idx * req_to_token_stride
    row_tokens_ptr = draft_tokens_ptr + row * draft_tokens_stride
    bonus = tl.load(row_tokens_ptr).to(tl.int32)

    key = tl.load(best_key_ptr + row)
    tl.store(best_key_ptr + row, 0)
    match_len = key >> POS_BITS
    match_end = key & ((1 << POS_BITS) - 1)
    period = tl.maximum(seq_len - match_end, 1)

    cols = tl.arange(0, BLOCK_POW2)
    draft_cols = (cols >= 1) & (cols < BLOCK_SIZE)
    src = match_end + ((cols - 1) % period) + 1
    lookup = _history_token(
        tok_of_loc_ptr, req_row_ptr, src, seq_len, bonus, num_slots, draft_cols
    )
    use = draft_cols & (match_len >= min_match) & (lookup >= 0)
    in_block = cols < BLOCK_SIZE
    drafted = tl.load(row_tokens_ptr + cols, mask=in_block, other=-1)
    put = use
    if TREE:
        # A row whose own lookup fires verifies the stock lookup chain; every other row its tree.
        fired = match_len >= min_match
        tree = tl.load(tree_tokens_ptr + row * BLOCK_SIZE + cols, mask=draft_cols, other=0)
        drafted = tl.where(draft_cols & ~fired, tree.to(drafted.dtype), drafted)
        put = use | (draft_cols & ~fired)
        node = meta_ptr + row * BLOCK_SIZE + cols
        on = in_block & fired
        tl.store(node, tl.maximum(cols - 1, 0), mask=on)
        tl.store(node + meta_stride, cols, mask=on)
        tl.store(node + 2 * meta_stride, (2 << cols) - 1, mask=on)
    block = tl.where(use, lookup.to(drafted.dtype), drafted)
    tl.store(row_tokens_ptr + cols, block, mask=put)

    locs = tl.load(
        verify_locs_ptr + row * verify_locs_stride + cols, mask=in_block, other=-1
    ).to(tl.int64)
    valid = in_block & (locs >= 0) & (locs < num_slots)
    tl.store(tok_of_loc_ptr + locs, block.to(tl.int32), mask=valid)


class DFlashPromptLookup:
    def __init__(self, *, num_slots: int, device: torch.device):
        self._num_slots = int(num_slots)
        self._tok_of_loc = torch.full(
            (self._num_slots,), -1, dtype=torch.int32, device=device
        )
        self._best_key = torch.zeros((0,), dtype=torch.int32, device=device)

    def record(self, *, locs: torch.Tensor, tokens: torch.Tensor) -> None:
        num_tokens = int(locs.numel())
        if num_tokens == 0:
            return
        block = 1024
        _record_tokens_kernel[(triton.cdiv(num_tokens, block),)](
            self._tok_of_loc,
            locs.contiguous(),
            tokens.contiguous(),
            num_tokens,
            self._num_slots,
            BLOCK=block,
        )

    def propose_and_record(
        self,
        *,
        draft_tokens: torch.Tensor,
        verify_locs: torch.Tensor,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        min_match: int,
        tree=None,
    ) -> None:
        bs, block_size = draft_tokens.shape
        assert draft_tokens.stride(1) == 1 and verify_locs.stride(1) == 1
        if bs > self._best_key.numel():
            self._best_key = torch.zeros(
                (bs,), dtype=torch.int32, device=draft_tokens.device
            )
        assert req_to_token.shape[1] < (1 << _POS_BITS), req_to_token.shape
        num_splits = max(1, _SCAN_PROGRAMS // bs)
        common = (
            req_to_token,
            req_to_token.stride(0),
            req_pool_indices,
            seq_lens,
            draft_tokens,
            draft_tokens.stride(0),
        )
        _scan_matches_kernel[(bs, num_splits)](
            self._tok_of_loc,
            *common,
            self._best_key,
            self._num_slots,
            num_splits,
            MAX_MATCH=_MAX_MATCH,
            POS_BITS=_POS_BITS,
            BLOCK=_SCAN_BLOCK,
        )
        _apply_matches_kernel[(bs,)](
            self._tok_of_loc,
            *common,
            verify_locs,
            verify_locs.stride(0),
            self._best_key,
            self._num_slots,
            min_match,
            *(tree or (draft_tokens, draft_tokens)),
            0 if tree is None else tree[1].stride(0),
            POS_BITS=_POS_BITS,
            BLOCK_SIZE=block_size,
            BLOCK_POW2=triton.next_power_of_2(block_size),
            TREE=tree is not None,
        )
