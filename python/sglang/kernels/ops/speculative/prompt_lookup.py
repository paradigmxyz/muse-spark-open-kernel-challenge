"""Triton kernels for the prompt-lookup assist of block drafters.

Reference semantics: ``sglang.srt.speculative.prompt_lookup_assist``.
"""

import torch
import triton
import triton.language as tl

# The scan kernel compares exactly this many trailing tokens.
MIN_MATCH_LEN = 3
MAX_MATCH_LEN = 16
# Arbitrary; one request's history is scanned by this many programs.
NUM_SCAN_SEGMENTS = 16
# Bits of a match key that hold the end position + 1; histories are shorter than this.
MATCH_END_BITS = 24
SCAN_CHUNK = 1024


# The epoch changes every call, so it must not be specialized on its value.
@triton.jit(do_not_specialize=["epoch"])
def _lookup_scan_kernel(
    history_ptr,
    slots_ptr,
    prefix_lens_ptr,
    bonus_tokens_ptr,
    match_keys_ptr,
    history_row_stride,
    bonus_tokens_stride,
    epoch,
    NUM_SEGMENTS: tl.constexpr,
    CHUNK: tl.constexpr,
    MIN_MATCH: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    END_BITS: tl.constexpr,
):
    row = tl.program_id(0)
    segment = tl.program_id(1)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    prefix_len = tl.load(prefix_lens_ptr + row).to(tl.int64)
    row_ptr = history_ptr + slot * history_row_stride

    # The suffix is the bonus token and the two committed tokens before it.
    suffix_0 = tl.load(bonus_tokens_ptr + row * bonus_tokens_stride).to(tl.int32)
    suffix_1 = tl.load(row_ptr + prefix_len - 1, mask=prefix_len >= 1, other=-1)
    suffix_2 = tl.load(row_ptr + prefix_len - 2, mask=prefix_len >= 2, other=-1)

    segment_len = tl.cdiv(prefix_len, NUM_SEGMENTS)
    segment_start = segment * segment_len
    segment_end = tl.minimum(segment_start + segment_len, prefix_len)
    offsets = tl.arange(0, CHUNK)
    # (match length, end position + 1) of the best occurrence; 0 is none.
    best = tl.full((), 0, tl.int64)
    for start in range(segment_start, segment_end, CHUNK):
        ends = start + offsets
        live = (ends < segment_end) & (ends >= 2)
        token_0 = tl.load(row_ptr + ends, mask=live, other=-1)
        token_1 = tl.load(row_ptr + ends - 1, mask=live, other=-1)
        token_2 = tl.load(row_ptr + ends - 2, mask=live, other=-1)
        hit = (
            live & (token_0 == suffix_0) & (token_1 == suffix_1) & (token_2 == suffix_2)
        )
        # Prefer the occurrence whose preceding context agrees longest, then the latest.
        match_lens = tl.full((CHUNK,), MIN_MATCH, tl.int64)
        extends = hit
        for back in tl.static_range(MIN_MATCH, MAX_MATCH):
            current = tl.load(
                row_ptr + prefix_len - back, mask=prefix_len >= back, other=-2
            )
            in_row = extends & (ends >= back)
            earlier = tl.load(row_ptr + ends - back, mask=in_row, other=-1)
            extends = in_row & (earlier == current)
            match_lens += extends.to(tl.int64)
        scores = (match_lens << END_BITS) | (ends + 1)
        best = tl.maximum(best, tl.max(tl.where(hit, scores, 0), axis=0))

    # A key from an earlier epoch is smaller than any key of this one.
    key = ((tl.full((), 0, tl.int64) + epoch) << 32) | best
    tl.atomic_max(match_keys_ptr + row, key, mask=best > 0)


# The epoch changes every call, so it must not be specialized on its value.
@triton.jit(do_not_specialize=["epoch"])
def _lookup_splice_kernel(
    history_ptr,
    slots_ptr,
    prefix_lens_ptr,
    bonus_tokens_ptr,
    drafts_ptr,
    match_keys_ptr,
    wins_ptr,
    block_tokens_ptr,
    cells_out_ptr,
    first_differs_out_ptr,
    lookup_at_out_ptr,
    draft_at_out_ptr,
    history_row_stride,
    history_width,
    bonus_tokens_stride,
    drafts_row_stride,
    block_tokens_row_stride,
    epoch,
    num_drafts,
    BLOCK: tl.constexpr,
    MIN_MATCH: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    END_BITS: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    prefix_len = tl.load(prefix_lens_ptr + row).to(tl.int64)
    row_ptr = history_ptr + slot * history_row_stride
    bonus_token = tl.load(bonus_tokens_ptr + row * bonus_tokens_stride).to(tl.int64)

    key = tl.load(match_keys_ptr + row)
    has_match = (key >> 32) == epoch
    match_end = (key & ((1 << END_BITS) - 1)) - 1

    draft_ids = tl.arange(0, BLOCK)
    in_block = draft_ids < num_drafts
    lookup_positions = match_end + 1 + draft_ids
    # Position prefix_len is the bonus token, which is not in the history yet.
    lookup_valid = in_block & has_match & (lookup_positions <= prefix_len)
    lookup_drafts = tl.load(
        row_ptr + lookup_positions,
        mask=lookup_valid & (lookup_positions < prefix_len),
        other=0,
    ).to(tl.int64)
    lookup_drafts = tl.where(lookup_positions == prefix_len, bonus_token, lookup_drafts)

    backs = tl.arange(0, MAX_MATCH)
    extends = (backs >= MIN_MATCH) & has_match & (match_end - backs >= 0)
    earlier = tl.load(row_ptr + match_end - backs, mask=extends, other=-1)
    current = tl.load(row_ptr + prefix_len - backs, mask=extends, other=-2)
    stops = (backs >= MIN_MATCH) & (earlier != current)
    match_len = tl.min(tl.where(stops, backs, MAX_MATCH), axis=0)
    bucket = tl.where(has_match, match_len - MIN_MATCH, 0)

    drafts = tl.load(
        drafts_ptr + row * drafts_row_stride + draft_ids, mask=in_block, other=0
    ).to(tl.int64)
    differs = lookup_valid & (lookup_drafts != drafts)
    first_differs = tl.min(tl.where(differs, draft_ids, num_drafts), axis=0)
    at_first = draft_ids == first_differs

    # One win cell per (match length, draft position of the first disagreement).
    cell = bucket * num_drafts + tl.minimum(first_differs, num_drafts - 1)
    lookup_wins = tl.load(wins_ptr + cell * 2)
    drafter_wins = tl.load(wins_ptr + cell * 2 + 1)
    prefer_lookup = has_match & (lookup_wins > drafter_wins)
    chosen = tl.where(prefer_lookup & lookup_valid, lookup_drafts, drafts)

    tl.store(
        block_tokens_ptr + row * block_tokens_row_stride + 1 + draft_ids,
        chosen,
        mask=in_block,
    )
    tl.store(
        row_ptr + prefix_len, bonus_token.to(tl.int32), mask=prefix_len < history_width
    )
    block_positions = prefix_len + 1 + draft_ids
    tl.store(
        row_ptr + block_positions,
        chosen.to(tl.int32),
        mask=in_block & (block_positions < history_width),
    )
    tl.store(cells_out_ptr + row, cell.to(tl.int32))
    tl.store(first_differs_out_ptr + row, first_differs.to(tl.int32))
    tl.store(
        lookup_at_out_ptr + row, tl.sum(tl.where(at_first, lookup_drafts, 0), axis=0)
    )
    tl.store(draft_at_out_ptr + row, tl.sum(tl.where(at_first, drafts, 0), axis=0))


@triton.jit
def _lookup_observe_kernel(
    block_tokens_ptr,
    num_correct_drafts_ptr,
    bonus_tokens_ptr,
    cells_ptr,
    first_differs_ptr,
    lookup_at_ptr,
    draft_at_ptr,
    wins_ptr,
    block_tokens_row_stride,
    num_correct_drafts_stride,
    bonus_tokens_stride,
    num_drafts,
):
    row = tl.program_id(0)
    first_differs = tl.load(first_differs_ptr + row)
    num_correct_drafts = tl.load(
        num_correct_drafts_ptr + row * num_correct_drafts_stride
    ).to(tl.int32)
    # The target's token at a draft position is known up to the first rejection.
    scored = (first_differs < num_drafts) & (num_correct_drafts >= first_differs)
    chosen_at = tl.load(
        block_tokens_ptr + row * block_tokens_row_stride + 1 + first_differs,
        mask=scored,
        other=0,
    ).to(tl.int64)
    bonus_token = tl.load(bonus_tokens_ptr + row * bonus_tokens_stride).to(tl.int64)
    target_token = tl.where(num_correct_drafts > first_differs, chosen_at, bonus_token)

    cell = tl.load(cells_ptr + row)
    lookup_won = scored & (tl.load(lookup_at_ptr + row) == target_token)
    drafter_won = scored & (tl.load(draft_at_ptr + row) == target_token)
    tl.atomic_add(wins_ptr + cell * 2, lookup_won.to(tl.int32))
    tl.atomic_add(wins_ptr + cell * 2 + 1, drafter_won.to(tl.int32))


def lookup_splice(
    *,
    history: torch.Tensor,
    slots: torch.Tensor,
    prefix_lens: torch.Tensor,
    bonus_tokens: torch.Tensor,
    drafts: torch.Tensor,
    match_keys: torch.Tensor,
    wins: torch.Tensor,
    block_tokens: torch.Tensor,
    cells_out: torch.Tensor,
    first_differs_out: torch.Tensor,
    lookup_at_out: torch.Tensor,
    draft_at_out: torch.Tensor,
    epoch: int,
) -> None:
    """Write ``block_tokens[:, 1:]`` from ``drafts`` with lookups spliced in.

    ``history`` is [num_slots, max_len] int32 and gains the block; ``match_keys``
    is [bs] int64 scratch that persists across calls with a growing ``epoch``.
    """
    batch_size, num_drafts = drafts.shape
    if batch_size == 0:
        return
    _lookup_scan_kernel[(batch_size, NUM_SCAN_SEGMENTS)](
        history,
        slots,
        prefix_lens,
        bonus_tokens,
        match_keys,
        history.stride(0),
        bonus_tokens.stride(0),
        epoch,
        NUM_SEGMENTS=NUM_SCAN_SEGMENTS,
        CHUNK=SCAN_CHUNK,
        MIN_MATCH=MIN_MATCH_LEN,
        MAX_MATCH=MAX_MATCH_LEN,
        END_BITS=MATCH_END_BITS,
        num_warps=4,
    )
    _lookup_splice_kernel[(batch_size,)](
        history,
        slots,
        prefix_lens,
        bonus_tokens,
        drafts,
        match_keys,
        wins,
        block_tokens,
        cells_out,
        first_differs_out,
        lookup_at_out,
        draft_at_out,
        history.stride(0),
        history.shape[1],
        bonus_tokens.stride(0),
        drafts.stride(0),
        block_tokens.stride(0),
        epoch,
        num_drafts,
        BLOCK=triton.next_power_of_2(num_drafts),
        MIN_MATCH=MIN_MATCH_LEN,
        MAX_MATCH=MAX_MATCH_LEN,
        END_BITS=MATCH_END_BITS,
        num_warps=1,
    )


def lookup_observe(
    *,
    block_tokens: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    bonus_tokens: torch.Tensor,
    cells: torch.Tensor,
    first_differs: torch.Tensor,
    lookup_at: torch.Tensor,
    draft_at: torch.Tensor,
    wins: torch.Tensor,
) -> None:
    """Credit the lookup or the drafter at each block's first disagreement."""
    batch_size = num_correct_drafts.shape[0]
    if batch_size == 0:
        return
    _lookup_observe_kernel[(batch_size,)](
        block_tokens,
        num_correct_drafts,
        bonus_tokens,
        cells,
        first_differs,
        lookup_at,
        draft_at,
        wins,
        block_tokens.stride(0),
        num_correct_drafts.stride(0),
        bonus_tokens.stride(0),
        block_tokens.shape[1] - 1,
        num_warps=1,
    )
