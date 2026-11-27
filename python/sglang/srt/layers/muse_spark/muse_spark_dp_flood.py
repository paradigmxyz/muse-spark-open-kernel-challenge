
from __future__ import annotations

import contextlib
import copy
import itertools
import math

import torch

_borrow_set: frozenset = frozenset()
_GRAIN = 2 << 20


def flood_borrow_begin(groups):
	global _borrow_set
	from sglang.srt.model_executor.runner_utils.pool import graph_pool_borrow_largest_run, graph_pool_borrow_stream

	chosen = []
	s = graph_pool_borrow_stream()
	if s is None or s == torch.cuda.current_stream():
		room = graph_pool_borrow_largest_run() - (128 << 20)
		for name, nbytes in groups:
			need = -(-nbytes // _GRAIN) * _GRAIN
			if 0 < need <= room:
				chosen.append(name)
				room -= need
	_borrow_set = frozenset(chosen)


def flood_borrow_end():
	global _borrow_set
	_borrow_set = frozenset()


def flood_alloc(shapes, dtype, device, user, group):
	global _borrow_set
	if group in _borrow_set:
		from sglang.srt.model_executor.runner_utils.pool import borrow_graph_pool

		try:
			with borrow_graph_pool(user=user):
				return [torch.empty(shape, dtype=dtype, device=device) for shape in shapes]
		except torch.OutOfMemoryError:
			_borrow_set = frozenset()
	return [torch.empty(shape, dtype=dtype, device=device) for shape in shapes]


_ep_borrow = [False]


@contextlib.contextmanager
def flood_ep_window(on):
	_ep_borrow[0] = on
	try:
		yield
	finally:
		_ep_borrow[0] = False


def flood_ep_call(fn):
	if not _ep_borrow[0]:
		return fn()
	from sglang.srt.model_executor.runner_utils.pool import borrow_graph_pool, graph_pool_borrow_stream

	s = graph_pool_borrow_stream()
	if s is not None and s != torch.cuda.current_stream():
		return fn()
	try:
		with borrow_graph_pool(user="DP flood bf16 experts"):
			return fn()
	except torch.OutOfMemoryError:
		_ep_borrow[0] = False
		return fn()


def last_rows_batch(fb):
	v = copy.copy(fb)
	r = len(fb.extend_seq_lens_cpu)
	v.extend_seq_lens = torch.ones(r, dtype=fb.extend_seq_lens.dtype, device=fb.extend_seq_lens.device)
	v.extend_seq_lens_cpu = [1] * r
	if fb.extend_logprob_start_lens_cpu is not None:
		v.extend_logprob_start_lens_cpu = [1] * r
	return v


class FloodBlock:
	__slots__ = ("lo", "hi", "fb", "meta", "swa")

	def __init__(self, lo, hi, fb, meta, swa):
		self.lo, self.hi, self.fb, self.meta, self.swa = lo, hi, fb, meta, swa


def split_flood_batch(fb, backend, chunk):
	ext, pre = [int(x) for x in fb.extend_seq_lens_cpu], [int(x) for x in fb.extend_prefix_lens_cpu]
	full, dev = backend.forward_metadata, fb.input_ids.device
	starts = [0, *itertools.accumulate(ext)]
	blocks = []
	for lo in range(0, starts[-1], chunk):
		hi = lo + chunk
		idx = [i for i in range(len(ext)) if starts[i] < hi and starts[i + 1] > lo]
		a, b = idx[0], idx[-1] + 1
		sub_ext = [min(starts[i + 1], hi) - max(starts[i], lo) for i in idx]
		sub_pre = [pre[i] + max(starts[i], lo) - starts[i] for i in idx]
		kv = [p + e for p, e in zip(sub_pre, sub_ext)]

		def t(v, like, dtype=None):
			dtype = dtype or (like.dtype if like is not None else torch.int32)
			return torch.tensor(v, dtype=dtype, pin_memory=True).to(dev, non_blocking=True)

		sub = copy.copy(fb)
		sub.batch_size = len(idx)
		sub.input_ids, sub.positions, sub.out_cache_loc = fb.input_ids[lo:hi], fb.positions[lo:hi], fb.out_cache_loc[lo:hi]
		sub.req_pool_indices = fb.req_pool_indices[a:b]
		sub.extend_num_tokens = hi - lo
		sub.extend_seq_lens_cpu, sub.extend_prefix_lens_cpu = sub_ext, sub_pre
		sub.extend_seq_lens, sub.extend_prefix_lens = t(sub_ext, fb.extend_seq_lens), t(sub_pre, fb.extend_prefix_lens)
		sub.extend_start_loc = t([0, *itertools.accumulate(sub_ext)][:-1], fb.extend_start_loc)
		sub.seq_lens = t(kv, fb.seq_lens)
		sub.seq_lens_cpu = None if fb.seq_lens_cpu is None else torch.tensor(kv, dtype=fb.seq_lens_cpu.dtype)
		sub.seq_lens_sum = sum(kv)
		if fb.extend_logprob_start_lens_cpu is not None:
			sub.extend_logprob_start_lens_cpu = [
				min(max(int(fb.extend_logprob_start_lens_cpu[i]) - (max(starts[i], lo) - starts[i]), 0), e) for i, e in zip(idx, sub_ext)]
		for name in ("top_logprobs_nums", "token_ids_logprobs", "orig_seq_lens", "req_pool_indices_cpu"):
			if (v := getattr(fb, name)) is not None:
				setattr(sub, name, v[a:b])
		if fb.global_num_token_non_padded_cpu is not None:
			sub.global_num_token_non_padded_cpu = hi - lo
		m = copy.copy(full)
		m.page_table = full.page_table[a:b]
		if full.swa_page_table is not None:
			m.swa_page_table = full.swa_page_table[a:b]
		m.cache_seqlens_int32 = t(kv, None, torch.int32)
		m.cu_seqlens_q = t([0, *itertools.accumulate(sub_ext)], None, torch.int32)
		m.cu_seqlens_k = t([0, *itertools.accumulate(kv)], None, torch.int32)
		m.max_seq_len_q, m.max_seq_len_k = max(sub_ext), max(kv)
		m.prefill_plans = None
		swa = None if full.swa_out_cache_loc is None else full.swa_out_cache_loc[lo:hi]
		blocks.append(FloodBlock(lo, hi, sub, m, swa))
	return blocks


def install_block(backend, blk):
	m = blk.meta
	if blk.swa is not None:
		static = backend._extend_swa_loc
		n = blk.swa.shape[0]
		if static is not None and n <= static.shape[0]:
			static[n:].zero_()
			static[:n].copy_(blk.swa)
			m.swa_out_cache_loc = static[:n]
		else:
			m.swa_out_cache_loc = blk.swa
	backend.forward_metadata = m


class FloodOutput:

	def __init__(self, blocks, shard, hidden, taps):
		self.blocks, self.shard, self.hidden, self.taps = blocks, shard, hidden, taps

	def context(self, project):
		sh = self.shard
		if project is None:
			return [torch.cat([sh.all_gather(t[i]) for t in self.taps]) for i in range(len(self.taps[0]))]
		own = [t[0] for t in self.taps]
		self.taps = None
		shape = (self.blocks[-1].hi, own[0].shape[1])
		flood_borrow_begin([("ctx", math.prod(shape) * own[0].element_size())])
		(ctx,) = flood_alloc([shape], own[0].dtype, own[0].device, user="DP flood context", group="ctx")
		flood_borrow_end()
		for b, o in zip(self.blocks, own):
			sh.group.all_gather_into_tensor(ctx[b.lo : b.hi], o.contiguous())
		project.mark(ctx)
		return [ctx]

	def last_rows(self, last):
		sh, h0 = self.shard, self.hidden[0]
		out = h0.new_empty((len(last), h0.shape[1]))
		for b, h in zip(self.blocks, self.hidden):
			pos = [i for i, r in enumerate(last) if b.lo <= r < b.hi]
			if not pos:
				continue
			dev = h.device
			sel = torch.tensor([last[i] - b.lo for i in pos], dtype=torch.int64, pin_memory=True).to(dev, non_blocking=True)
			mine = h.index_select(0, sel % sh.own_rows)
			every = mine.new_empty((sh.world * len(pos), h.shape[1]))
			sh.group.all_gather_into_tensor(every, mine)
			picked = every.view(sh.world, len(pos), h.shape[1])[sel // sh.own_rows, torch.arange(len(pos), device=dev)]
			out.index_copy_(0, torch.tensor(pos, dtype=torch.int64, pin_memory=True).to(dev, non_blocking=True), picked)
		return out

	def rows(self):
		sh, h0 = self.shard, self.hidden[0]
		out = h0.new_empty((self.blocks[-1].hi, h0.shape[1]))
		for b, h in zip(self.blocks, self.hidden):
			sh.group.all_gather_into_tensor(out[b.lo : b.hi], h.contiguous())
		return out
