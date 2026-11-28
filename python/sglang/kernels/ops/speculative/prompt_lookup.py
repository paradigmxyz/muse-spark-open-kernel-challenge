import torch
import triton
import triton.language as tl
_SEARCH_BLOCK = 256
SEARCH_PROGRAMS = 128
@triton.jit
def _token_at(table_ptr, table_size, req_to_token_row_ptr, pos, mask):
	slot = tl.load(req_to_token_row_ptr + pos, mask=mask, other=0).to(tl.int64)
	known = mask & (slot >= 0) & (slot < table_size - 1)
	return tl.load(table_ptr + slot, mask=known, other=-1)
_INTS = ["table_size", "req_to_token_stride", "req_pool_indices_stride", "seq_lens_stride", "bonus_stride"]
_PTRS = ["table_ptr", "req_to_token_ptr", "req_pool_indices_ptr", "seq_lens_ptr", "bonus_ptr", "best_ptr"]
@triton.jit(do_not_specialize=_INTS + ["max_search"], do_not_specialize_on_alignment=_PTRS)
def _prompt_lookup_search_kernel(table_ptr, table_size, req_to_token_ptr, req_to_token_stride, req_pool_indices_ptr, req_pool_indices_stride, seq_lens_ptr, seq_lens_stride, bonus_ptr, bonus_stride, best_ptr, max_search, max_match: tl.constexpr, min_match: tl.constexpr, BLOCK: tl.constexpr, MATCH_BLOCK: tl.constexpr, NUM_PROGRAMS: tl.constexpr):
	row = tl.program_id(0)
	pid = tl.program_id(1)
	req = tl.load(req_pool_indices_ptr + row * req_pool_indices_stride).to(tl.int64)
	seq_len = tl.load(seq_lens_ptr + row * seq_lens_stride).to(tl.int64)
	bonus = tl.load(bonus_ptr + row * bonus_stride).to(tl.int32)
	r2t = req_to_token_ptr + req * req_to_token_stride
	best = tl.full((), -1, tl.int64)
	second = tl.full((), -1, tl.int64)
	offs = tl.arange(0, BLOCK)
	back = tl.arange(0, MATCH_BLOCK)
	suffix = _token_at(table_ptr, table_size, r2t, seq_len - 1 - back, seq_len - 1 - back >= 0)
	first = tl.maximum(seq_len - max_search, 0)
	for start in range(first + pid * BLOCK, seq_len, NUM_PROGRAMS * BLOCK):
		j = start + offs
		alive = j < seq_len
		cur = _token_at(table_ptr, table_size, r2t, j, alive)
		alive = alive & (cur == bonus)
		length = alive.to(tl.int32)
		k = tl.full((), 1, tl.int64)
		while (k < max_match) & (tl.max(alive.to(tl.int32), axis=0) > 0):
			want = tl.sum(tl.where(back == k - 1, suffix, 0), axis=0)
			ok = alive & (j - k >= 0) & (want >= 0)
			got = _token_at(table_ptr, table_size, r2t, j - k, ok)
			alive = ok & (got == want)
			length += alive.to(tl.int32)
			k += 1
		score = tl.where(length >= min_match, (length.to(tl.int64) << 32) | j.to(tl.int64), -1)
		top = tl.max(score, axis=0)
		rest = tl.max(tl.where(score == top, -1, score), axis=0)
		second = tl.maximum(tl.maximum(second, tl.minimum(best, top)), rest)
		best = tl.maximum(best, top)
	tl.store(best_ptr + row * 2 * NUM_PROGRAMS + pid, best)
	tl.store(best_ptr + (row * 2 + 1) * NUM_PROGRAMS + pid, second)
@triton.jit(do_not_specialize=_INTS, do_not_specialize_on_alignment=_PTRS + ["draft_ptr", "match_len_ptr", "agree_len_ptr"])
def _prompt_lookup_draft_kernel(table_ptr, table_size, req_to_token_ptr, req_to_token_stride, req_pool_indices_ptr, req_pool_indices_stride, seq_lens_ptr, seq_lens_stride, bonus_ptr, bonus_stride, best_ptr, draft_ptr, match_len_ptr, agree_len_ptr, num_draft: tl.constexpr, NUM_PROGRAMS: tl.constexpr, DRAFT_BLOCK: tl.constexpr):
	row = tl.program_id(0)
	req = tl.load(req_pool_indices_ptr + row * req_pool_indices_stride).to(tl.int64)
	seq_len = tl.load(seq_lens_ptr + row * seq_lens_stride).to(tl.int64)
	bonus = tl.load(bonus_ptr + row * bonus_stride)
	r2t = req_to_token_ptr + req * req_to_token_stride
	scores = tl.load(best_ptr + row * 2 * NUM_PROGRAMS + tl.arange(0, 2 * NUM_PROGRAMS))
	best = tl.max(scores, axis=0)
	second = tl.max(tl.where(scores == best, -1, scores), axis=0)
	found = best >= 0
	end = tl.where(found, best & 0xFFFFFFFF, 0)
	tl.store(match_len_ptr + row, tl.where(found, (best >> 32).to(tl.int32), 0))
	period = tl.maximum(seq_len - end, 1)
	i = tl.arange(0, DRAFT_BLOCK)
	pos = end + 1 + i
	pos = tl.where(pos > seq_len, pos - ((pos - seq_len - 1) // period + 1) * period, pos)
	known = found & (pos < seq_len) & (i < num_draft)
	tok = _token_at(table_ptr, table_size, r2t, pos, known).to(tl.int64)
	tl.store(draft_ptr + row * num_draft + i, tl.where(known & (tok >= 0), tok, bonus), mask=i < num_draft)
	pos2 = (second & 0xFFFFFFFF) + 1 + i
	known2 = (second >= 0) & (end + 1 + i < seq_len) & (pos2 < seq_len) & (i < num_draft)
	same = known2 & (_token_at(table_ptr, table_size, r2t, pos2, known2).to(tl.int64) == tok) & (tok >= 0)
	tl.store(agree_len_ptr + row, tl.min(tl.where(same, num_draft, i), axis=0).to(tl.int32))
@triton.jit(do_not_specialize=["table_size", "n"], do_not_specialize_on_alignment=["loc_ptr", "tokens_ptr"])
def _prompt_lookup_record_kernel(table_ptr, table_size, loc_ptr, tokens_ptr, n, BLOCK: tl.constexpr):
	i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
	mask = i < n
	slot = tl.minimum(tl.maximum(tl.load(loc_ptr + i, mask=mask, other=0).to(tl.int64), 0), table_size - 1)
	tok = tl.load(tokens_ptr + i, mask=mask, other=0).to(tl.int64)
	tl.store(table_ptr + slot, tl.where((tok >= 0) & (tok <= 0x7FFFFFFF), tok, -1).to(tl.int32), mask=mask)
def prompt_lookup_record(*, token_table, cache_loc, tokens):
	n = cache_loc.numel()
	_prompt_lookup_record_kernel[(triton.cdiv(n, 1024),)](token_table, token_table.shape[0], cache_loc, tokens, n, BLOCK=1024)
def prompt_lookup_draft(*, token_table, req_to_token, req_pool_indices, seq_lens, bonus_tokens, num_draft, max_match, min_match, max_search, draft_out, match_len_out, agree_len_out, best_buf):
	bs = int(seq_lens.shape[0])
	if bs == 0:
		return
	common = (token_table, token_table.shape[0], req_to_token, req_to_token.stride(0), req_pool_indices, req_pool_indices.stride(0), seq_lens, seq_lens.stride(0), bonus_tokens, bonus_tokens.stride(0), best_buf)
	_prompt_lookup_search_kernel[(bs, SEARCH_PROGRAMS)](*common, max_search, max_match=max_match, min_match=min_match, BLOCK=_SEARCH_BLOCK, MATCH_BLOCK=triton.next_power_of_2(max_match), NUM_PROGRAMS=SEARCH_PROGRAMS, num_warps=4)
	_prompt_lookup_draft_kernel[(bs,)](*common, draft_out, match_len_out, agree_len_out, num_draft=num_draft, NUM_PROGRAMS=SEARCH_PROGRAMS, DRAFT_BLOCK=triton.next_power_of_2(num_draft), num_warps=1)
