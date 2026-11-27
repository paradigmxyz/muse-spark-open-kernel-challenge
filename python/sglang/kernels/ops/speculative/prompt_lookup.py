import math
from typing import Optional
import torch
import triton
import triton.language as tl
SCAN_CHUNK = 1024
KEY_SHIFT = 24
MAX_HISTORY_WIDTH = 1 << KEY_SHIFT
NUM_WIN_COUNTERS = 128
NUM_STATS = 41
RAGGED_MARK = 1 << 32
@triton.jit(do_not_specialize_on_alignment=["req_pool_indices_ptr", "prefix_lens_ptr"])
def _suffix_match_scan_kernel(token_history_ptr, req_pool_indices_ptr, prefix_lens_ptr, bonus_tokens_ptr,
        chunk_keys_ptr, history_row_stride, bonus_tokens_stride, chunk_keys_row_stride, MAX_MATCH: tl.constexpr,
        CHUNK: tl.constexpr, SHIFT: tl.constexpr, RANK_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    prefix_len = tl.load(prefix_lens_ptr + row).to(tl.int32)
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    bonus_token = tl.load(bonus_tokens_ptr + row * bonus_tokens_stride).to(tl.int32)
    row_ptr = token_history_ptr + req_idx * history_row_stride
    ends = chunk * CHUNK + tl.arange(0, CHUNK)
    alive = ends < prefix_len
    alive = alive & (tl.load(row_ptr + ends, mask=alive, other=-1) == bonus_token)
    match_lens = alive.to(tl.int32)
    for k in tl.static_range(1, MAX_MATCH):
        suffix_token = tl.load(row_ptr + tl.maximum(prefix_len - k, 0))
        alive = alive & (ends >= k) & (prefix_len >= k)
        alive = alive & (tl.load(row_ptr + ends - k, mask=alive, other=-1) == suffix_token)
        match_lens += alive.to(tl.int32)
    run = match_lens > 0
    for c in tl.static_range(1, RANK_BLOCK):
        token = tl.load(row_ptr + ends + c, mask=run & (ends + c < prefix_len), other=-1)
        token = tl.where(ends + c == prefix_len, bonus_token, token)
        run &= token == tl.load(bonus_tokens_ptr + row * bonus_tokens_stride + c)
        match_lens += 2 * run.to(tl.int32)
    keys = tl.where(match_lens > 0, (match_lens << SHIFT) | ends, 0)
    tl.store(chunk_keys_ptr + row * chunk_keys_row_stride + chunk, tl.max(keys, axis=0))
@triton.jit(do_not_specialize=["num_chunks"], do_not_specialize_on_alignment=["req_pool_indices_ptr",
    "prefix_lens_ptr"])
def _prompt_lookup_propose_kernel(token_history_ptr, req_pool_indices_ptr, prefix_lens_ptr, chunk_keys_ptr,
        win_counters_ptr, draft_tokens_ptr, confidence_ptr, drafter_tokens_ptr, lookup_tokens_ptr, match_buckets_ptr,
        history_row_stride, chunk_keys_row_stride, draft_tokens_row_stride, confidence_row_stride, saved_row_stride,
        history_width, num_chunks, block_size, min_match, override_floor, ragged_log2_threshold,
        MAX_CHUNKS: tl.constexpr, BLOCK_SIZE: tl.constexpr, SHIFT: tl.constexpr, HAS_CONFIDENCE: tl.constexpr,
        RANKED: tl.constexpr, MARK: tl.constexpr):
    row = tl.program_id(0)
    chunk_ids = tl.arange(0, MAX_CHUNKS)
    keys = tl.load(chunk_keys_ptr + row * chunk_keys_row_stride + chunk_ids, mask=chunk_ids < num_chunks, other=0)
    best_key = tl.max(keys, axis=0)
    match_len = best_key >> SHIFT
    match_end = best_key & ((1 << SHIFT) - 1)
    usable = match_len >= min_match
    prefix_len = tl.load(prefix_lens_ptr + row).to(tl.int32)
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    row_ptr = token_history_ptr + req_idx * history_row_stride
    cols = tl.arange(0, BLOCK_SIZE)
    row_mask = cols < block_size
    draft_row_ptr = draft_tokens_ptr + row * draft_tokens_row_stride
    drafter_tokens = tl.load(draft_row_ptr + cols, mask=row_mask, other=0)
    bonus_token = tl.load(draft_row_ptr).to(tl.int32)
    source = match_end + cols
    has_lookup = row_mask & (cols >= 1) & usable & (source <= prefix_len)
    lookup_tokens = tl.load(row_ptr + source, mask=has_lookup & (source < prefix_len), other=0)
    lookup_tokens = tl.where(source == prefix_len, bonus_token, lookup_tokens)
    lookup_tokens = tl.where(has_lookup, lookup_tokens, -1)
    differ = (cols >= 1) & (lookup_tokens != drafter_tokens)
    agree = tl.min(tl.where(differ, cols, BLOCK_SIZE), axis=0) - 1
    confidence = 1.0
    if HAS_CONFIDENCE:
        confidence = tl.load(confidence_ptr + row * confidence_row_stride + agree, mask=agree < block_size - 1,
            other=1.0)
    confidence_bin = tl.minimum(-2.0 * tl.log2(tl.maximum(1.0 - confidence, 1e-6)), 9.0).to(tl.int32)
    if RANKED:
        match_len -= 2 * agree
    length_bin = ((match_len >= 2).to(tl.int32) + (match_len >= 4) + (match_len >= 8) + (match_len >= 16))
    bucket = (length_bin * 4 + tl.minimum(agree, 3)) * 10 + confidence_bin
    bucket = tl.where(usable, bucket, -1)
    win_counter = tl.load(win_counters_ptr + tl.maximum(bucket, 0) // 2)
    override = usable & (win_counter >= override_floor)
    proposed = tl.where(override & has_lookup, lookup_tokens.to(tl.int64), drafter_tokens)
    verified = proposed
    if HAS_CONFIDENCE:
        slot_confidence = tl.load(confidence_ptr + row * confidence_row_stride + cols - 1, mask=row_mask & (cols >= 1),
            other=1.0)
        dead = tl.cumsum(tl.log2(slot_confidence), axis=0) < ragged_log2_threshold
        verified = tl.where(dead & ~override, proposed + MARK, proposed)
    tl.store(draft_row_ptr + cols, verified, mask=row_mask)
    saved_offset = row * saved_row_stride + cols
    tl.store(drafter_tokens_ptr + saved_offset, drafter_tokens.to(tl.int32), mask=row_mask)
    tl.store(lookup_tokens_ptr + saved_offset, lookup_tokens, mask=row_mask)
    tl.store(match_buckets_ptr + row, bucket)
    positions = prefix_len + cols
    tl.store(row_ptr + positions, proposed.to(tl.int32), mask=row_mask & (positions < history_width))
@triton.jit(do_not_specialize=["batch_size"], do_not_specialize_on_alignment=["target_top1_ptr", "accept_lens_ptr"])
def _prompt_lookup_update_kernel(drafter_tokens_ptr, lookup_tokens_ptr, match_buckets_ptr, target_top1_ptr,
        accept_lens_ptr, win_counters_ptr, stats_ptr, saved_row_stride, target_row_stride, batch_size, block_size,
        counter_clamp, ROWS: tl.constexpr, BLOCK_SIZE: tl.constexpr, NUM_COUNTERS: tl.constexpr):
    cols = tl.arange(0, BLOCK_SIZE)[None, :]
    for row_start in range(0, batch_size, ROWS):
        row_ids = row_start + tl.arange(0, ROWS)
        rows = row_ids[:, None]
        row_mask = row_ids < batch_size
        draft_mask = (rows < batch_size) & (cols < block_size - 1)
        buckets = tl.load(match_buckets_ptr + row_ids, mask=row_mask, other=-1)
        accept_lens = tl.load(accept_lens_ptr + row_ids, mask=row_mask, other=0).to(tl.int32)
        saved_offset = rows * saved_row_stride + cols + 1
        drafter_tokens = tl.load(drafter_tokens_ptr + saved_offset, mask=draft_mask, other=-1)
        lookup_tokens = tl.load(lookup_tokens_ptr + saved_offset, mask=draft_mask, other=-1)
        target_top1 = tl.load(target_top1_ptr + rows * target_row_stride + cols, mask=draft_mask, other=-2).to(tl.int32)
        known = draft_mask & (cols <= accept_lens[:, None])
        num_known = tl.sum(known.to(tl.int32), axis=1)
        lookup_path = tl.where(lookup_tokens >= 0, lookup_tokens, drafter_tokens)
        drafter_correct = tl.min(tl.where(known & (drafter_tokens != target_top1), cols, BLOCK_SIZE), axis=1)
        lookup_correct = tl.min(tl.where(known & (lookup_path != target_top1), cols, BLOCK_SIZE), axis=1)
        drafter_correct = tl.minimum(drafter_correct, num_known)
        lookup_correct = tl.minimum(lookup_correct, num_known)
        matched = buckets >= 0
        lookup_wins = (lookup_correct > drafter_correct).to(tl.int32)
        drafter_wins = (lookup_correct < drafter_correct).to(tl.int32)
        tl.atomic_add(win_counters_ptr + buckets // 2, lookup_wins - drafter_wins, mask=matched)
        bin_stats_ptr = stats_ptr + 1 + (buckets % 10) * 4
        tl.atomic_add(bin_stats_ptr, matched.to(tl.int64), mask=matched)
        tl.atomic_add(bin_stats_ptr + 1, lookup_wins.to(tl.int64), mask=matched)
        tl.atomic_add(bin_stats_ptr + 2, drafter_wins.to(tl.int64), mask=matched)
        tl.atomic_add(bin_stats_ptr + 3, accept_lens.to(tl.int64), mask=matched)
    tl.debug_barrier()
    counter_ptrs = win_counters_ptr + tl.arange(0, NUM_COUNTERS)
    counters = tl.load(counter_ptrs)
    tl.store(counter_ptrs, tl.minimum(tl.maximum(counters, -counter_clamp), counter_clamp))
    tl.store(stats_ptr, tl.load(stats_ptr) + batch_size)
def num_scan_chunks(history_len: int) -> int:
    return max(1, -(-history_len // SCAN_CHUNK))
def prompt_lookup_propose(*, token_history: torch.Tensor, req_pool_indices: torch.Tensor, prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor, confidence: Optional[torch.Tensor], chunk_keys: torch.Tensor,
        win_counters: torch.Tensor, drafter_tokens_out: torch.Tensor, lookup_tokens_out: torch.Tensor,
        match_buckets_out: torch.Tensor, max_prefix_len: int, max_match: int, min_match: int, override_floor: int,
        ranked: bool = False, ragged_threshold: float = 0.0) -> None:
    bs, block_size = draft_tokens.shape
    if bs == 0:
        return
    total_chunks = chunk_keys.shape[1]
    num_chunks = min(total_chunks, num_scan_chunks(max_prefix_len))
    _suffix_match_scan_kernel[(bs, num_chunks)](token_history, req_pool_indices, prefix_lens, draft_tokens, chunk_keys,
        token_history.stride(0), draft_tokens.stride(0), chunk_keys.stride(0), MAX_MATCH=max_match, CHUNK=SCAN_CHUNK,
        SHIFT=KEY_SHIFT, RANK_BLOCK=block_size if ranked else 1, num_warps=4)
    _prompt_lookup_propose_kernel[(bs,)](token_history, req_pool_indices, prefix_lens, chunk_keys, win_counters,
        draft_tokens, draft_tokens if confidence is None else confidence, drafter_tokens_out, lookup_tokens_out,
        match_buckets_out, token_history.stride(0), chunk_keys.stride(0), draft_tokens.stride(0),
        0 if confidence is None else confidence.stride(0), drafter_tokens_out.stride(0), token_history.shape[1],
        num_chunks, block_size, min_match, override_floor, math.log2(ragged_threshold) if ragged_threshold > 0
        else -math.inf, MAX_CHUNKS=triton.next_power_of_2(total_chunks), BLOCK_SIZE=triton.next_power_of_2(block_size),
        SHIFT=KEY_SHIFT, HAS_CONFIDENCE=confidence is not None, RANKED=ranked, MARK=RAGGED_MARK, num_warps=1)
def prompt_lookup_update(*, drafter_tokens: torch.Tensor, lookup_tokens: torch.Tensor, match_buckets: torch.Tensor,
        target_top1: torch.Tensor, accept_lens: torch.Tensor, win_counters: torch.Tensor, stats: torch.Tensor,
        counter_clamp: int) -> None:
    bs, block_size = target_top1.shape
    _prompt_lookup_update_kernel[(1,)](drafter_tokens, lookup_tokens, match_buckets, target_top1, accept_lens,
        win_counters, stats, drafter_tokens.stride(0), target_top1.stride(0), bs, block_size, counter_clamp, ROWS=64,
        BLOCK_SIZE=triton.next_power_of_2(block_size), NUM_COUNTERS=NUM_WIN_COUNTERS, num_warps=1)
