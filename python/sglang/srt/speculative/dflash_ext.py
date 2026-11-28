import bisect
from types import SimpleNamespace
import numpy as np
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.speculative.fused_kv_materialize import _fused_norm_rope_kernel_stacked
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, compute_position
from sglang.srt.model_executor.runner_utils.pool import get_or_create_global_graph_memory_pool, graph_pool_capture_scope
from sglang.srt.runtime_context import get_parallel, get_schedule
from sglang.srt.utils import async_h2d

MAX_MATCH = 16
MIN_MATCH = 12
MIN_ON = tl.constexpr(MIN_MATCH)
SHORT_MIN_MATCH = tl.constexpr(5)
SHORT_MAX_PROB = tl.constexpr(0.5)
CAL_MIN = tl.constexpr(2)
CAL_P = tl.constexpr(10)
CAL_PRIOR = tl.constexpr(32.0)
SCAN_BLOCK = 1024


@triton.jit
def _lookup_scan_kernel(
	hist_ptr,
	hist_stride,
	rows_ptr,
	anchor_pos_ptr,
	block_ptr,
	block_stride,
	key_ptr,
	cur_bs,
	prev_bs,
	ev_ptr,
	cal_ptr,
	commit_ptr,
	out_ptr,
	out_stride,
	MAX_LEN: tl.constexpr,
	BLOCK: tl.constexpr,
	PREV: tl.constexpr,
):
	r = tl.program_id(0)
	if PREV:
		if (tl.program_id(1) == 0) & (r < prev_bs):
			mb = tl.load(ev_ptr + r * 6)
			if mb >= 0:
				tl.store(ev_ptr + r * 6, -1)
				leave = tl.load(ev_ptr + r * 6 + 2)
				if tl.load(commit_ptr + r).to(tl.int64) >= leave:
					t = tl.load(out_ptr + r * out_stride + leave - 1)
					cell = cal_ptr + (mb * CAL_P + tl.load(ev_ptr + r * 6 + 1)) * 3
					tl.atomic_add(cell, 1)
					tl.atomic_add(cell + 1, (tl.load(ev_ptr + r * 6 + 3) == t).to(tl.int64))
					tl.atomic_add(cell + 2, (tl.load(ev_ptr + r * 6 + 4) == t).to(tl.int64))
	n = tl.load(anchor_pos_ptr + r, mask=r < cur_bs, other=0).to(tl.int64)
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
	cal_ptr,
	ev_ptr,
	next_ptr,
	next_ok_ptr,
	BLOCK_SIZE: tl.constexpr,
	SLOTS: tl.constexpr,
	MAX_LEN: tl.constexpr,
	TOP_K: tl.constexpr,
	CAL: tl.constexpr,
):
	r = tl.program_id(0)
	n = tl.load(anchor_pos_ptr + r).to(tl.int64)
	row = hist_ptr + tl.load(rows_ptr + r).to(tl.int64) * hist_stride
	key = tl.load(key_ptr + r)
	tl.store(key_ptr + r, 0)
	end = key & 0xFFFFFFFF
	mlen = key >> 32
	use = mlen >= tl.load(min_match_ptr + r)
	gate = (mlen >= CAL_MIN) & (tl.load(min_match_ptr + r) <= MAX_LEN)
	if not CAL:
		gate = mlen < 0
	k = tl.arange(0, SLOTS)
	slot = (k >= 1) & (k < BLOCK_SIZE)
	cur = tl.load(block_ptr + r * block_stride + k, mask=k < BLOCK_SIZE, other=0)
	anchor = tl.load(block_ptr + r * block_stride)
	src = end + 1 + (k - 1) % tl.maximum(n - end, 1)
	prop = tl.load(row + src, mask=(use | gate) & slot & (src < n), other=0).to(tl.int64)
	prop = tl.where(src == n, anchor, prop)
	valid = slot & (prop >= 0) & (prop < vocab_size)
	leave = tl.min(tl.where(valid & (prop != cur), k, BLOCK_SIZE), axis=0)
	if CAL:
		gate = gate & (leave < BLOCK_SIZE)
		c = tl.arange(0, TOP_K)
		at = (r * (BLOCK_SIZE - 1) + leave - 1) * TOP_K
		tok = tl.sum(tl.where(k == leave - 1, cur, 0))
		prev = tl.sum(tl.where(tl.load(cand_ptr + at - TOP_K + c, mask=gate & (leave > 1), other=-1) == tok, c, 0))
		e = tl.load(lattice_ptr + (at + prev) * TOP_K + c, mask=gate, other=0.0).to(tl.float32)
		e = tl.exp(e - tl.max(e, axis=0))
		hit = tl.load(cand_ptr + at + c, mask=gate, other=-1) == tl.sum(tl.where(k == leave, cur, 0))
		pd = tl.sum(tl.where(hit, e, 0.0)) / tl.sum(e)
		mb = (tl.minimum(mlen, MAX_LEN) - CAL_MIN).to(tl.int32)
		pb = tl.minimum((pd * CAL_P).to(tl.int32), CAL_P - 1)
		cell = cal_ptr + (tl.maximum(mb, 0) * CAL_P + pb) * 3
		cnt = tl.load(cell, mask=gate, other=0).to(tl.float32)
		lok = tl.load(cell + 1, mask=gate, other=0).to(tl.float32)
		dok = tl.load(cell + 2, mask=gate, other=0).to(tl.float32)
		ql0 = tl.where(mlen >= MIN_ON, 1.0, tl.where(mlen >= SHORT_MIN_MATCH, SHORT_MAX_PROB, 0.0))
		qd0 = (pb.to(tl.float32) + 0.5) / CAL_P
		ql = (lok + CAL_PRIOR * ql0) / (cnt + CAL_PRIOR)
		qd = (dok + CAL_PRIOR * qd0) / (cnt + CAL_PRIOR)
		use = tl.where(gate, ql > qd, use)
		tl.store(ev_ptr + r * 6 + 0, tl.where(gate, mb, -1).to(tl.int64))
		tl.store(ev_ptr + r * 6 + 1, pb.to(tl.int64))
		tl.store(ev_ptr + r * 6 + 2, leave.to(tl.int64))
		tl.store(ev_ptr + r * 6 + 3, tl.sum(tl.where(k == leave, prop, 0)).to(tl.int64))
		tl.store(ev_ptr + r * 6 + 4, tl.sum(tl.where(k == leave, cur, 0)).to(tl.int64))
		tl.store(ev_ptr + r * 6 + 5, use.to(tl.int64))
	new = tl.where(use & valid, prop, cur)
	tl.store(block_ptr + r * block_stride + k, new, mask=slot)
	tl.store(row + n + k, new, mask=(k < BLOCK_SIZE) & (n + k < hist_width))
	src = end + 1 + (k + BLOCK_SIZE - 1) % tl.maximum(n - end, 1)
	prop = tl.where(src == n, anchor, tl.load(row + src, mask=use & (k < BLOCK_SIZE) & (src < n), other=0).to(tl.int64))
	ok = use & (tl.min(((k >= BLOCK_SIZE) | ((prop >= 0) & (prop < vocab_size))).to(tl.int32), axis=0) > 0)
	tl.store(next_ptr + r * BLOCK_SIZE + k, tl.where(ok, prop, anchor), mask=k < BLOCK_SIZE)
	tl.store(next_ok_ptr + r, ok.to(tl.int64))
	tl.store(row + n + BLOCK_SIZE + k, prop, mask=ok & (k < BLOCK_SIZE) & (n + BLOCK_SIZE + k < hist_width))


class RequestLookup:
	def __init__(self, pool, block_size, vocab_size, device):
		self.pool, self.block_size, self.vocab_size = pool, block_size, vocab_size
		rows, width = pool.req_to_token.shape
		self.width = width + block_size
		self.hist = torch.zeros((rows, self.width), dtype=torch.int32, device=device)
		self.key = torch.zeros((rows,), dtype=torch.int64, device=device)
		self.min_on = torch.full((rows,), MIN_MATCH, dtype=torch.int32, device=device)
		self.min_off = torch.full((rows,), MAX_MATCH + 1, dtype=torch.int32, device=device)
		self.row_gen = np.full((rows,), -1, dtype=np.int64)
		self.cal = torch.zeros((MAX_MATCH - CAL_MIN.value + 1, CAL_P.value, 3), dtype=torch.int64, device=device)
		self.ev = torch.full((rows, 6), -1, dtype=torch.int64, device=device)
		self.ev_bs, self.pending = -1, None
		self.next_block = torch.zeros((rows, block_size), dtype=torch.int64, device=device)
		self.next_ok, self.notes, self.ct = self.key.new_zeros(rows), [], 0
		self.rings = [torch.zeros(rows, dtype=torch.int64).pin_memory() for _ in range(3)]
		z = self.key.new_zeros((16, block_size))
		for b in (1, 2, 16):
			for p in (0, 1, 2, 16):
				for m in (self.min_on, self.min_off):
					self.pending = (z[:p, 0].int(), z[:p], p) if p else None
					self._launch(b, z[:b], z[:b, 0], z[:b, 0], m, None)

	def write_prefill(self, reqs, req_pool_indices, prefix_lens, extend_lens, input_ids, positions):
		gen = self.pool.req_generation
		for req, start in zip(reqs, prefix_lens):
			slot = req.kv.req_pool_idx
			g = int(gen[slot])
			if self.row_gen[slot] != g:
				fill = req.full_untruncated_fill_ids
				if len(fill) < start:
					continue
				if start > 0:
					self.hist[slot, :start].copy_(torch.from_numpy(np.asarray(fill[:start], dtype=np.int32)).pin_memory(), non_blocking=True)
			self.row_gen[slot] = g
		total = int(sum(extend_lens))
		if total > 0:
			lens = torch.tensor(extend_lens, dtype=torch.int64).pin_memory().to(req_pool_indices.device, non_blocking=True)
			rows = torch.repeat_interleave(req_pool_indices.to(torch.int64), lens, output_size=total)
			self.hist[rows, positions[:total].to(torch.int64)] = input_ids[:total].to(torch.int32)

	def propose(self, draft_tokens, anchor_pos, req_pool_indices, reqs, greedy, lattice=None):
		bs = draft_tokens.shape[0]
		if bs == 0:
			return
		min_match = self.min_on if greedy else self.min_off
		if greedy:
			slots = [req.kv.req_pool_idx for req in reqs]
			ok = len(slots) == bs and self.row_gen[slots] == self.pool.req_generation.numpy()[slots]
			if not np.any(ok):
				min_match = self.min_off
			elif not np.all(ok):
				min_match = torch.from_numpy(np.where(ok, MIN_MATCH, MAX_MATCH + 1).astype(np.int32)).pin_memory().to(draft_tokens.device, non_blocking=True)
		if req_pool_indices.data_ptr() % 16:
			req_pool_indices = req_pool_indices.clone()
		if anchor_pos.data_ptr() % 16:
			anchor_pos = anchor_pos.clone()
		self._launch(bs, draft_tokens, anchor_pos, req_pool_indices, min_match, lattice)
		self.ev_bs = -1 if lattice is None else bs

	def record_outcome(self, commit_lens, out_tokens, bs):
		if self.ev_bs == bs > 0:
			self.ev_bs, self.pending = -1, (commit_lens, out_tokens, bs)

	def _launch(self, bs, draft_tokens, anchor_pos, req_pool_indices, min_match, lattice):
		cand, scores = lattice or (self.key, self.key[:1])
		pend, self.pending = self.pending, None
		commit, out, pbs = pend or (self.key, self.key.view(-1, 1), 0)
		sb = 0 if min_match is self.min_off else bs
		if sb or pend:
			_lookup_scan_kernel[(max(sb, pbs), triton.cdiv(self.width, SCAN_BLOCK) if sb else 1)](
				self.hist,
				self.hist.stride(0),
				req_pool_indices,
				anchor_pos,
				draft_tokens,
				draft_tokens.stride(0),
				self.key,
				sb,
				pbs,
				self.ev,
				self.cal,
				commit,
				out,
				out.stride(0),
				MAX_LEN=MAX_MATCH,
				BLOCK=SCAN_BLOCK,
				PREV=pend is not None,
				num_warps=4,
			)
		_lookup_apply_kernel[(bs,)](
			self.hist,
			self.hist.stride(0),
			self.width,
			req_pool_indices,
			anchor_pos,
			draft_tokens,
			draft_tokens.stride(0),
			self.key,
			min_match,
			self.vocab_size,
			cand,
			scores,
			self.cal,
			self.ev,
			self.next_block,
			self.next_ok,
			BLOCK_SIZE=self.block_size,
			SLOTS=triton.next_power_of_2(self.block_size),
			MAX_LEN=MAX_MATCH,
			TOP_K=scores.shape[-1],
			CAL=lattice is not None,
			num_warps=1,
		)


class DFlashWorkerExt:
	_ctx_kv_graphs = _kv_layout = _request_lookup = _lattice = _graph_block_embed = None

	def can_fold_verify(self, new_batch, running_batch):
		n = new_batch.extend_num_tokens + self.block_size * running_batch.batch_size()
		if n > 2560 and (new_batch.extend_num_tokens <= 2560 or n > get_schedule().chunked_prefill_size):
			return False
		for b in (new_batch, running_batch):
			si = b.sampling_info
			if (
				b.return_logprob
				or b.has_grammar
				or b.return_hidden_states
				or b.input_embeds is not None
				or not si.is_all_greedy
				or si.has_custom_logit_processor
				or si.logit_bias is not None
			):
				return False
		return all(
			r.beam_group is None
			and r.multimodal_inputs is None
			and not r.return_sampling_mask
			and r.sampling_params.repetition_penalty == 1.0
			and r.sampling_params.frequency_penalty == r.sampling_params.presence_penalty == 0.0
			for r in new_batch.reqs + running_batch.reqs
		)

	def _forward_folded_verify(self, batch, on_publish):
		B, nt, dev = self.block_size, len(batch.decoding_reqs), self.device
		nw = len(batch.reqs) - nt
		new_lens = batch.extend_lens[:nw]
		m = sum(new_lens)
		self._wait_for_fused_hicache_load(batch)
		prefix = batch.seq_lens[nw:] - B
		tails = SimpleNamespace(
			seq_lens=prefix,
			seq_lens_cpu=batch.seq_lens_cpu[nw:] - B,
			req_pool_indices=batch.req_pool_indices[nw:],
			reqs=batch.decoding_reqs,
			sampling_info=None,
			can_run_decode_cuda_graph=batch.can_run_decode_cuda_graph,
		)
		draft, tail_pos, tail_loc_2d, tail_plan = self._draft_block(tails, SimpleNamespace(bonus_tokens=batch.input_ids[m:], nxt_kv_lens_cpu=None))
		batch.input_ids = torch.cat([batch.input_ids[:m], draft.reshape(-1)])
		rows = torch.cat([torch.tensor(new_lens).cumsum(0) - 1, torch.arange(m, m + nt * B)]).pin_memory().to(dev, non_blocking=True)
		out = self.target_worker.forward_batch_generation(
			batch, is_verify=True, capture_hidden_mode=CaptureHiddenMode.FULL, return_kv_loc_plan=True, logits_select_index=rows
		)
		plan, out.kv_loc_plan = out.kv_loc_plan, None
		lo, lp, si = out.logits_output, self._target_logits_processor, batch.sampling_info
		if si.penalizer_orchestrator is not None:
			si.update_penalties()
		verify_predict = lp.deferred_argmax(lo.next_token_logits[nw:])
		logits = lp.finish_deferred_gather(lo.next_token_logits[:nw])
		if si.acc_additive_penalties is not None and nw:
			logits.add_(si.acc_additive_penalties[:nw].to(logits.dtype))
		predict = torch.cat([logits.argmax(-1), verify_predict])
		_, commit_lens, bonus, out_tokens, tail_seq_lens = self._accept_block(
			candidates=draft, next_token_logits=None, sampling_info=None, draft_input=None, prefix_lens=prefix, bs=nt, target_predict=predict[nw:]
		)
		self._request_lookup.record_outcome(commit_lens, out_tokens, nt)
		seq_lens = torch.cat([batch.seq_lens[:nw], tail_seq_lens.to(batch.seq_lens.dtype)])
		if on_publish is not None:
			on_publish(seq_lens)
		ctx_lens = async_h2d(new_lens, dtype=torch.int32, device=dev)
		pos, _ = compute_position(
			self.model_runner.prefill_attention_backend_str, async_h2d(batch.prefix_lens[:nw], dtype=torch.int32, device=dev), ctx_lens, m
		)
		self._request_lookup.write_prefill(batch.reqs[:nw], batch.req_pool_indices[:nw], batch.prefix_lens[:nw], new_lens, batch.input_ids, pos)
		hidden, loc = lo.hidden_states, self._draft_write_ids(tail_plan)
		self._append_target_hidden_to_draft_kv_by_loc(target_hidden=hidden[:m], cache_loc=self._draft_write_ids(plan)[:m], positions=pos, extend_lens=ctx_lens)
		self._append_target_hidden_to_draft_kv_by_loc(
			target_hidden=hidden[m : m + nt * B], cache_loc=loc, cache_loc_2d=loc.view(tail_loc_2d.shape), positions=tail_pos, commit_lens=commit_lens
		)
		lo.hidden_states = lo.next_token_logits = None
		return GenerationBatchResult(
			logits_output=lo,
			next_token_ids=torch.cat([predict[:nw], out_tokens.reshape(-1)]),
			accept_lens=commit_lens,
			can_run_cuda_graph=out.can_run_cuda_graph,
			speculative_num_draft_tokens=B,
			new_seq_lens=seq_lens,
			next_draft_input=self._make_next_draft_input_decode(bonus_tokens=torch.cat([predict[:nw], bonus]), new_seq_lens=seq_lens),
		)

	def _materialize_to_pool(self, ctx_hidden, positions, loc, commit_lens=None):
		h, n = self._fused_kv_helper, ctx_hidden.shape[0]
		if self._kv_layout is None:
			pool = self.draft_model_runner.token_to_kv_pool.swa_kv_pool
			ids = [l.self_attn.attn.layer_id - pool.start_layer for l in self.draft_model.layers]
			bufs = [pool.k_buffer[i] for i in ids] + [pool.v_buffer[i] for i in ids]
			self._kv_layout = bufs[0], torch.tensor([(b.data_ptr() - bufs[0].data_ptr()) // b.element_size() for b in bufs], device=self.device)
		k0, offs = self._kv_layout
		kv = torch.mm(ctx_hidden, h.flat_kv_weight_t).view(n, h.n_layers, -1)
		cs = h._ensure_rope_cache(h.max_position_hint)
		strides = (kv.stride(0), kv.stride(1), h.k_norm_weights.stride(0), cs.stride(0), 0, *k0.stride()[:2], 0, *k0.stride()[:2])
		dims = (n, h.n_layers, h.num_kv_heads, h.head_dim, h.kv_size, h.rotary_dim, h.rotary_dim // 2, triton.next_power_of_2(h.head_dim))
		pool = (loc.reshape(-1), commit_lens, offs, offs[h.n_layers :], loc.shape[-1], 1 if commit_lens is None else 2)
		_fused_norm_rope_kernel_stacked[(n, h.num_kv_heads, h.n_layers)](kv, h.k_norm_weights, h.eps_values, cs, positions, k0, k0, *strides, *dims, *pool)

	def _capture_ctx_kv_graphs(self):
		r, m, B = self.draft_model_runner, self.draft_model, self.block_size
		bss = sorted(r.decode_cuda_graph_capture_bs)
		n, graphs = bss[-1] * B, {}
		hid = torch.zeros(n, m.num_context_features * m.config.hidden_size, dtype=r.dtype, device=self.device)
		pos, loc = torch.zeros(2, n, dtype=torch.int64, device=self.device)
		cl = torch.zeros(bss[-1], dtype=torch.int32, device=self.device)
		with torch.inference_mode(), get_parallel().tp_group.graph_capture() as ctx:
			for bs in reversed(bss):
				body = lambda: self._materialize_to_pool(m.project_target_hidden(hid[: bs * B]), pos[: bs * B], loc[: bs * B].view(bs, B), cl[:bs])
				body(), body()
				g = graphs[bs] = torch.cuda.CUDAGraph()
				with graph_pool_capture_scope(), torch.cuda.graph(g, pool=get_or_create_global_graph_memory_pool(torch.cuda), stream=ctx.stream):
					body()
		self._ctx_kv_graphs = graphs, bss, hid, pos, loc, cl

	def _replay_ctx_kv(self, hidden, positions, cache_loc, commit_lens):
		graphs, bss, hid, pos, loc, cl = self._ctx_kv_graphs
		bs = commit_lens.shape[0]
		i = bisect.bisect_left(bss, bs)
		if i == len(bss) or hidden.shape[1] != hid.shape[1]:
			return False
		for buf, x in ((hid, hidden), (pos, positions), (loc, cache_loc), (cl, commit_lens)):
			buf[: x.shape[0]].copy_(x)
		cl[bs : bss[i]].zero_()
		graphs[bss[i]].replay()
		return True

	def _attach_graph_block_embed(self):
		from sglang.srt.speculative.dflash_worker_v2 import _resolve_dflash_embedding_module

		if self._noise_embed_scale != 1.0:
			return
		embed, B = _resolve_dflash_embedding_module(self.draft_model, self.target_worker.model_runner.model), self.block_size
		with torch.inference_mode():
			mask = embed(torch.tensor([self._mask_token_id], device=self.device))

		def block_embed(input_ids):
			anchors = embed(input_ids.view(-1, B)[:, 0].contiguous())
			return torch.cat((anchors[:, None], mask.expand(anchors.shape[0], B - 1, -1)), 1).flatten(0, 1)

		self._graph_block_embed = self.draft_model.forward_embed = block_embed
