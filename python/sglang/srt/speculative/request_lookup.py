# Request lookup for DFlash: draft a block from the request's own tokens on a long match.
import logging
import numpy as np
import torch
import triton
import triton.language as tl
from sglang.srt.runtime_context import get_disagg, get_parallel, max_speculative_num_draft_tokens
from sglang.srt.utils import get_available_gpu_memory
logger = logging.getLogger(__name__)
MAX_MATCH = 16
MIN_MATCH = 12
SHORT_MIN_MATCH = 5
SHORT_MAX_PROB = tl.constexpr(0.5)
SCAN_BLOCK = 1024
MAX_FREE_FRACTION = 8
@triton.jit
def _lookup_scan_kernel(
	hist_ptr,
	hist_stride,
	rows_ptr,
	anchor_pos_ptr,
	block_ptr,
	block_stride,
	key_ptr,
	MAX_LEN: tl.constexpr,
	BLOCK: tl.constexpr,
):
	r = tl.program_id(0)
	n = tl.load(anchor_pos_ptr + r).to(tl.int64)
	start = tl.program_id(1).to(tl.int64) * BLOCK
	if start < n:
		row = hist_ptr + tl.load(rows_ptr + r).to(tl.int64) * hist_stride
		j = start + tl.arange(0, BLOCK)
		alive = j < n
		length = tl.zeros([BLOCK], dtype=tl.int64)
		for i in tl.static_range(MAX_LEN):
			if i == 0:
				t = tl.load(block_ptr + r * block_stride).to(tl.int32)
			else:
				t = tl.load(row + n - i, mask=n > i, other=-1)
			tok = tl.load(row + j - i, mask=(j >= i) & (j < n), other=-2)
			alive = alive & (tok == t)
			length += alive
		key = tl.where(length > 0, (length << 32) | j, 0)
		tl.atomic_max(key_ptr + r, tl.max(key, axis=0))
@triton.jit
def _lookup_apply_kernel(
	hist_ptr,
	hist_stride,
	hist_width,
	rows_ptr,
	anchor_pos_ptr,
	block_ptr,
	block_stride,
	key_ptr,
	min_match_ptr,
	vocab_size,
	cand_ptr,
	lattice_ptr,
	short_min,
	next_ptr,
	next_ok_ptr,
	BLOCK_SIZE: tl.constexpr,
	SLOTS: tl.constexpr,
	MAX_LEN: tl.constexpr,
	TOP_K: tl.constexpr,
	NEXT: tl.constexpr,
):
	r = tl.program_id(0)
	n = tl.load(anchor_pos_ptr + r).to(tl.int64)
	row = hist_ptr + tl.load(rows_ptr + r).to(tl.int64) * hist_stride
	key = tl.load(key_ptr + r)
	tl.store(key_ptr + r, 0)
	end = key & 0xFFFFFFFF
	use = (key >> 32) >= tl.load(min_match_ptr + r)
	short = ((key >> 32) >= short_min) & (tl.load(min_match_ptr + r) <= MAX_LEN)
	k = tl.arange(0, SLOTS)
	slot = (k >= 1) & (k < BLOCK_SIZE)
	cur = tl.load(block_ptr + r * block_stride + k, mask=k < BLOCK_SIZE, other=0)
	anchor = tl.load(block_ptr + r * block_stride)
	src = end + 1 + (k - 1) % tl.maximum(n - end, 1)
	prop = tl.load(row + src, mask=(use | short) & slot & (src < n), other=0).to(tl.int64)
	prop = tl.where(src == n, anchor, prop)
	valid = slot & (prop >= 0) & (prop < vocab_size)
	leave = tl.min(tl.where(valid & (prop != cur), k, BLOCK_SIZE), axis=0)
	short = short & (leave < BLOCK_SIZE)
	c = tl.arange(0, TOP_K)
	at = (r * (BLOCK_SIZE - 1) + leave - 1) * TOP_K
	tok = tl.sum(tl.where(k == leave - 1, cur, 0))
	prev = tl.sum(tl.where(tl.load(cand_ptr + at - TOP_K + c, mask=short & (leave > 1), other=-1) == tok, c, 0))
	e = tl.load(lattice_ptr + (at + prev) * TOP_K + c, mask=short, other=0.0).to(tl.float32)
	e = tl.exp(e - tl.max(e, axis=0))
	hit = tl.load(cand_ptr + at + c, mask=short, other=-1) == tl.sum(tl.where(k == leave, cur, 0))
	use = use | (short & (tl.sum(tl.where(hit, e, 0.0)) / tl.sum(e) <= SHORT_MAX_PROB))
	new = tl.where(use & valid, prop, cur)
	tl.store(block_ptr + r * block_stride + k, new, mask=slot)
	tl.store(row + n + k, new, mask=(k < BLOCK_SIZE) & (n + k < hist_width))
	if NEXT:
		next_src = end + 1 + (k + BLOCK_SIZE - 1) % tl.maximum(n - end, 1)
		next_prop = tl.load(row + next_src, mask=use & (k < BLOCK_SIZE) & (next_src < n), other=0).to(tl.int64)
		next_prop = tl.where(next_src == n, anchor, next_prop)
		next_valid = (k >= BLOCK_SIZE) | ((next_prop >= 0) & (next_prop < vocab_size))
		next_ok = use & (tl.min(next_valid.to(tl.int32), axis=0) > 0)
		tl.store(next_ptr + r * BLOCK_SIZE + k, tl.where(next_ok, next_prop, anchor), mask=k < BLOCK_SIZE)
		tl.store(next_ok_ptr + r, next_ok.to(tl.int64))
		next_pos = n + BLOCK_SIZE + k
		tl.store(row + next_pos, next_prop, mask=next_ok & (k < BLOCK_SIZE) & (next_pos < hist_width))
def _pinned(t):
	try: return t.pin_memory()
	except RuntimeError: return t
class RequestLookup:
	@classmethod
	def create(cls, *, req_to_token_pool, block_size, vocab_size, device, gpu_id):
		if get_disagg().disaggregation_mode == "decode":
			logger.info("DFLASH request lookup: off (disaggregated decode)")
			return None
		rows, width = req_to_token_pool.req_to_token.shape
		need = rows * (width + max(block_size, max_speculative_num_draft_tokens() or 0)) * 4
		group = get_parallel().tp_group
		distributed = group.world_size > 1
		free = get_available_gpu_memory(device, gpu_id, distributed=distributed, empty_cache=False, cpu_group=group.cpu_group if distributed else None) * 2**30
		if need * MAX_FREE_FRACTION > free:
			logger.info("DFLASH request lookup: off (rows would take %.1f MB of %.1f MB free)", need / 2**20, free / 2**20)
			return None
		lookup = cls(req_to_token_pool, block_size, vocab_size, device)
		ok = torch.tensor([lookup._build()], dtype=torch.int32)
		if distributed: torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
		if not ok.item():
			logger.info("DFLASH request lookup: off (kernel build failed)")
			return None
		return lookup
	def __init__(self, req_to_token_pool, block_size, vocab_size, device):
		self.pool = req_to_token_pool
		self.block_size = int(block_size)
		self.vocab_size = int(vocab_size)
		rows, width = req_to_token_pool.req_to_token.shape
		self.width = int(width) + max(self.block_size, max_speculative_num_draft_tokens() or 0)
		self.hist = torch.zeros((rows, self.width), dtype=torch.int32, device=device)
		self.key = torch.zeros((rows,), dtype=torch.int64, device=device)
		self.min_on = torch.full((rows,), MIN_MATCH, dtype=torch.int32, device=device)
		self.min_off = torch.full((rows,), MAX_MATCH + 1, dtype=torch.int32, device=device)
		self.row_gen = np.full((rows,), -1, dtype=np.int64)
		self.next_block = torch.zeros((rows, self.block_size), dtype=torch.int64, device=device)
		self.next_ok = torch.zeros((rows,), dtype=torch.int64, device=device)
		self._served_notes = []
		self._served_bufs = [_pinned(torch.zeros((rows,), dtype=torch.int64)) for _ in range(3)]
		self._served_note_ct = 0
	def _build(self, lattice=None):
		z = self.key.new_zeros((1, self.block_size))
		try:
			self._launch(1, z, z[0, :1], z[0, :1], self.min_on, lattice)
			return True
		except Exception as err:
			logger.warning("DFLASH request lookup: kernel build failed: %r", err)
			return False
	def write_prefill(self, reqs, req_pool_indices, prefix_lens, extend_lens, input_ids, positions):
		gen = self.pool.req_generation
		for req, start in zip(reqs, prefix_lens):
			slot = req.kv.req_pool_idx
			g = int(gen[slot])
			if self.row_gen[slot] != g:
				fill = req.full_untruncated_fill_ids
				if len(fill) < start: continue
				if start > 0:
					src = np.asarray(fill[:start], dtype=np.int32)
					self.hist[slot, :start].copy_(_pinned(torch.from_numpy(src)), non_blocking=True)
			self.row_gen[slot] = g
		total = int(sum(extend_lens))
		if total > 0:
			lens = _pinned(torch.tensor(extend_lens, dtype=torch.int64))
			rows = torch.repeat_interleave(req_pool_indices.to(torch.int64), lens.to(req_pool_indices.device, non_blocking=True), output_size=total)
			self.hist[rows, positions[:total].to(torch.int64)] = input_ids[:total].to(torch.int32)
	def note_served(self, slots):
		notes = self._served_notes
		served_slots = None
		if len(notes) == 2:
			note_slots, flags = notes[0]
			served_slots = note_slots[flags[: len(note_slots)].numpy() != 0]
		flags = self._served_bufs[self._served_note_ct % 3]
		self._served_note_ct += 1
		flags[: len(slots)].copy_(self.next_ok[: len(slots)], non_blocking=True)
		self._served_notes = notes[-1:] + [(slots, flags)]
		return served_slots
	def propose(self, draft_tokens, anchor_pos, req_pool_indices, reqs, greedy, lattice=None):
		bs = draft_tokens.shape[0]
		if bs == 0: return
		min_match = self.min_on if greedy else self.min_off
		if greedy:
			slots = [req.kv.req_pool_idx for req in reqs]
			ok = len(slots) == bs and self.row_gen[slots] == self.pool.req_generation.numpy()[slots]
			if not np.any(ok): min_match = self.min_off
			elif not np.all(ok):
				min_match = torch.from_numpy(np.where(ok, MIN_MATCH, MAX_MATCH + 1).astype(np.int32))
				min_match = _pinned(min_match).to(draft_tokens.device, non_blocking=True)
		if req_pool_indices.data_ptr() % 16: req_pool_indices = req_pool_indices.clone()
		if anchor_pos.data_ptr() % 16: anchor_pos = anchor_pos.clone()
		self._launch(bs, draft_tokens, anchor_pos, req_pool_indices, min_match, lattice)
	def _launch(self, bs, draft_tokens, anchor_pos, req_pool_indices, min_match, lattice):
		cand, scores = lattice or (self.key, self.key[:1])
		has_next = self.next_block is not None and self.next_block.shape[1] == self.block_size
		if min_match is not self.min_off:
			_lookup_scan_kernel[(bs, triton.cdiv(self.width, SCAN_BLOCK))](self.hist, self.hist.stride(0), req_pool_indices, anchor_pos, draft_tokens, draft_tokens.stride(0), self.key, MAX_LEN=MAX_MATCH, BLOCK=SCAN_BLOCK, num_warps=4)
		_lookup_apply_kernel[(bs,)](self.hist, self.hist.stride(0), self.width, req_pool_indices, anchor_pos, draft_tokens, draft_tokens.stride(0), self.key, min_match, self.vocab_size, cand, scores, SHORT_MIN_MATCH if lattice else MAX_MATCH + 1, self.next_block if has_next else self.key, self.next_ok if has_next else self.key,
			BLOCK_SIZE=self.block_size, SLOTS=triton.next_power_of_2(self.block_size), MAX_LEN=MAX_MATCH, TOP_K=scores.shape[-1], NEXT=has_next, num_warps=1)
