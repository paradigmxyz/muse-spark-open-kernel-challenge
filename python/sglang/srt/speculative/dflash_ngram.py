import array
import weakref

import torch
import triton
import triton.language as tl

_POS_BITS = 25
_SCAN_BLOCK = 1024
_MIN_MATCH = 4
_MAX_N = 63


@triton.jit
def _ngram_scan_kernel(
	table_ptr, table_stride, rows_ptr, cur_ptr, best_ptr, next_ptr, min_match, MAX_N: tl.constexpr, POS_BITS: tl.constexpr, BLOCK: tl.constexpr,
):
	b = tl.program_id(0)
	start = tl.program_id(1) * BLOCK
	cur = tl.load(cur_ptr + b).to(tl.int64)
	if start >= cur:
		return
	row = tl.load(rows_ptr + b).to(tl.int64)
	base = table_ptr + row * table_stride
	ends = start + tl.arange(0, BLOCK)
	alive = ends < cur
	last = tl.load(base + cur)
	toks = tl.load(base + ends, mask=alive, other=0)
	alive = alive & (toks == last)
	if tl.max(alive.to(tl.int32), axis=0) == 0:
		return
	match_lens = alive.to(tl.int32)
	for i in tl.static_range(1, MAX_N):
		has_ref = cur >= i
		ref = tl.load(base + tl.maximum(cur - i, 0))
		idx = ends - i
		ok = alive & (idx >= 0) & has_ref
		prev = tl.load(base + idx, mask=ok, other=0)
		alive = ok & (prev == ref)
		match_lens += alive.to(tl.int32)
	sure = match_lens >= min_match
	nxt = tl.load(base + ends + 1, mask=sure, other=0)
	tl.atomic_min(next_ptr + 2 * b, tl.min(tl.where(sure, nxt, 2147483647), axis=0))
	tl.atomic_max(next_ptr + 2 * b + 1, tl.max(tl.where(sure, nxt, -1), axis=0))
	keys = tl.where(match_lens > 0, (match_lens << POS_BITS) | ends.to(tl.int32), -1)
	tl.atomic_max(best_ptr + b, tl.max(keys, axis=0))


@triton.jit
def _ngram_select_kernel(
	table_ptr, table_stride, rows_ptr, cur_ptr, prefill_lens_ptr, best_ptr, next_ptr, draft_ptr, draft_stride, cand_ptr,
	cand_stride, q_ptr, q_stride, min_match, HAS_SELECTOR: tl.constexpr, NUM_DRAFTS: tl.constexpr,
	BLOCK_K: tl.constexpr, TOP_K: tl.constexpr, POS_BITS: tl.constexpr,
):
	b = tl.program_id(0)
	cur = tl.load(cur_ptr + b).to(tl.int64)
	row = tl.load(rows_ptr + b).to(tl.int64)
	key = tl.load(best_ptr + b)
	found = key >= 0
	match_len = tl.where(found, key >> POS_BITS, 0)
	tl.store(best_ptr + b, -1)
	end = (key & ((1 << POS_BITS) - 1)).to(tl.int64)
	prompt_len = tl.load(prefill_lens_ptr + row)
	agree = tl.load(next_ptr + 2 * b) == tl.load(next_ptr + 2 * b + 1)
	tl.store(next_ptr + 2 * b, 2147483647)
	tl.store(next_ptr + 2 * b + 1, -1)
	if found & (match_len >= min_match) & (cur != prompt_len) & ((agree & (end < prompt_len)) | (match_len >= 16)):
		period = tl.maximum(cur - end, 1)
		ks = tl.arange(0, BLOCK_K)
		kmask = ks < NUM_DRAFTS
		pos = end + 1 + ks
		over = pos - cur
		pos = tl.where(over > 0, pos - ((over + period - 1) // period) * period, pos)
		toks = tl.load(table_ptr + row * table_stride + pos, mask=kmask, other=0).to(tl.int64)
		tl.store(draft_ptr + b * draft_stride + 1 + ks, toks, mask=kmask)
		if HAS_SELECTOR:
			js = tl.arange(0, TOP_K)
			offs = ks[:, None] * TOP_K + js[None, :]
			m2 = kmask[:, None]
			tl.store(cand_ptr + b * cand_stride + offs, tl.broadcast_to(toks[:, None], (BLOCK_K, TOP_K)), mask=m2)
			tl.store(q_ptr + b * q_stride + offs, tl.full((BLOCK_K, TOP_K), 1.0, tl.float32), mask=m2)


@triton.jit
def _ngram_commit_kernel(
	table_ptr, table_stride, table_len, rows_ptr, prefix_lens_ptr, out_tokens_ptr, out_tokens_stride, commit_lens_ptr, BLOCK: tl.constexpr,
):
	b = tl.program_id(0)
	row = tl.load(rows_ptr + b).to(tl.int64)
	prefix_len = tl.load(prefix_lens_ptr + b).to(tl.int64)
	commit_len = tl.load(commit_lens_ptr + b)
	cols = tl.arange(0, BLOCK)
	pos = prefix_len + 1 + cols
	mask = (cols < commit_len) & (pos < table_len)
	toks = tl.load(out_tokens_ptr + b * out_tokens_stride + cols, mask=mask, other=0)
	tl.store(table_ptr + row * table_stride + pos, toks.to(tl.int32), mask=mask)


def _pinned_int32(parts):
	host = torch.empty((sum(len(p) for p in parts),), dtype=torch.int32, pin_memory=True)
	offset = 0
	for part in parts:
		if len(part) == 0:
			continue
		if isinstance(part, array.array) and part.typecode == "q":
			src = torch.frombuffer(part, dtype=torch.int64)
		else:
			src = torch.tensor(part, dtype=torch.int64)
		host[offset : offset + len(part)].copy_(src)
		offset += len(part)
	return host


class DFlashNgramProposer:
	def __init__(self, *, device, num_drafts, max_bs):
		self.device = device
		self.num_drafts = int(num_drafts)
		self._table = None
		self._prefill_lens = None
		self._num_tiles = 0
		self._row_owner = {}
		self._best_keys = None
		self._ensure_capacity(max(int(max_bs), 1))

	def _ensure_table(self, req_to_token):
		if self._table is None:
			num_rows, max_len = req_to_token.shape
			if max_len >= (1 << _POS_BITS):
				raise ValueError(f"DFLASH n-gram table supports < {1 << _POS_BITS} positions, got {max_len}.")
			self._table = torch.zeros((num_rows, max_len), dtype=torch.int32, device=self.device)
			self._prefill_lens = torch.full((num_rows,), -1, dtype=torch.int32, device=self.device)
			self._num_tiles = triton.cdiv(max_len, _SCAN_BLOCK)

	def _ensure_capacity(self, bs):
		if self._best_keys is not None and bs <= self._best_keys.shape[0]:
			return
		self._best_keys = torch.full((bs,), -1, dtype=torch.int32, device=self.device)
		self._next = torch.tensor([2147483647, -1], dtype=torch.int32, device=self.device).repeat(bs, 1)

	def record_prefill(
		self, *, reqs, prefix_lens, extend_lens, req_pool_indices, seq_lens, bonus_tokens,
	):
		table = self._table
		for req, prefix_len, extend_len in zip(reqs, prefix_lens, extend_lens, strict=True):
			row = int(req.kv.req_pool_idx)
			end = int(prefix_len) + int(extend_len)
			owner = self._row_owner.get(row)
			start = min(owner[1] if owner is not None and owner[0]() is req else 0, int(prefix_len))
			if end > start:
				n_in = len(req.origin_input_ids)
				parts = [req.origin_input_ids[start:min(end, n_in)]] if start < n_in else []
				if end > n_in:
					parts.append(req.output_ids[max(start - n_in, 0) : end - n_in])
				host = _pinned_int32(parts)
				table[row, start : start + host.numel()].copy_(host, non_blocking=True)
			self._row_owner[row] = (weakref.ref(req), end)
		if bonus_tokens.numel() > 0:
			rows = req_pool_indices.to(torch.int64)
			table[rows, seq_lens.to(torch.int64)] = bonus_tokens.to(torch.int32)
			self._prefill_lens[rows] = seq_lens.to(torch.int32)

	def propose_into(
		self, *, req_pool_indices, prefix_lens, draft_tokens,
		selector_sample, scan_stream=None,
	):
		assert self._table is not None
		bs = int(draft_tokens.shape[0])
		if bs > self._best_keys.shape[0]:
			scan_stream = None
		self._ensure_capacity(bs)
		table = self._table
		with torch.cuda.stream(scan_stream):
			_ngram_scan_kernel[(bs, self._num_tiles)](
				table, table.stride(0), req_pool_indices, prefix_lens, self._best_keys, self._next, _MIN_MATCH,
				MAX_N=_MAX_N, POS_BITS=_POS_BITS, BLOCK=_SCAN_BLOCK, num_warps=4,
			)
		if scan_stream is not None:
			torch.cuda.current_stream().wait_stream(scan_stream)
		if selector_sample is not None:
			cand, q = selector_sample
			assert cand.is_contiguous() and q.is_contiguous() and cand.shape[1] == self.num_drafts
			top_k = int(cand.shape[2])
			cand_stride, q_stride = cand.stride(0), q.stride(0)
		else:
			cand = q = draft_tokens
			top_k, cand_stride, q_stride = 1, 0, 0
		_ngram_select_kernel[(bs,)](
			table, table.stride(0), req_pool_indices, prefix_lens, self._prefill_lens, self._best_keys, self._next,
			draft_tokens, draft_tokens.stride(0), cand, cand_stride, q, q_stride, _MIN_MATCH,
			HAS_SELECTOR=selector_sample is not None, NUM_DRAFTS=self.num_drafts,
			BLOCK_K=triton.next_power_of_2(self.num_drafts), TOP_K=top_k, POS_BITS=_POS_BITS, num_warps=1,
		)

	def record_commit(self, *, req_pool_indices, prefix_lens, out_tokens, commit_lens):
		bs, width = out_tokens.shape
		if bs == 0:
			return
		table = self._table
		_ngram_commit_kernel[(bs,)](
			table, table.stride(0), table.shape[1], req_pool_indices, prefix_lens, out_tokens, out_tokens.stride(0),
			commit_lens, BLOCK=triton.next_power_of_2(width), num_warps=1,
		)
