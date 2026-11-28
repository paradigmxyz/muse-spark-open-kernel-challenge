import logging

import torch
import triton
import triton.language as tl

from sglang.srt.runtime_context import get_flags

logger = logging.getLogger(__name__)

TOKEN_TREE_FAN = 4


# fmt: off
@triton.jit
def token_tree_kernel(
	scores_ptr, candidates_ptr, anchor_ptr, tokens_ptr, parent_ptr, depth_ptr, visible_ptr, anchor_stride, SLOTS: tl.constexpr, TOP_K: tl.constexpr,
	ROWS: tl.constexpr, FAN: tl.constexpr, FRONT: tl.constexpr, RANK_BITS: tl.constexpr,
):
	b = tl.program_id(0).to(tl.int64)
	rows = tl.arange(0, ROWS)
	front = tl.arange(0, FRONT)
	ks = tl.arange(0, TOP_K)
	neg = -float("inf")
	f_lp = tl.full((FRONT,), neg, tl.float32)
	f_slot = tl.zeros((FRONT,), tl.int32)
	f_cand = tl.zeros((FRONT,), tl.int32)
	f_parent = tl.zeros((FRONT,), tl.int32)
	f_rank = tl.zeros((FRONT,), tl.int32)
	f_live = tl.zeros((FRONT,), tl.int32)
	n_slot = tl.zeros((ROWS,), tl.int32)
	n_cand = tl.zeros((ROWS,), tl.int32)
	n_parent = tl.zeros((ROWS,), tl.int32)
	n_key = tl.zeros((ROWS,), tl.int64)
	# A nonfinite expanded score or no live best node: the request verifies its chain.
	bad = tl.full((), 0, tl.int32)
	lattice = scores_ptr + b * (SLOTS * TOP_K * TOP_K)
	for step in tl.static_range(ROWS):
		if step == 0:
			row_ok = True
			row_slot = 0
			row_cand = 0
			row_lp = 0.0
			row_node = 0
		else:
			best = tl.max(tl.where(f_live != 0, f_lp, neg), axis=0)
			pick = tl.min(tl.where((f_live != 0) & (f_lp == best), front, FRONT), axis=0)
			hit = front == pick
			bad = bad | (pick == FRONT).to(tl.int32)
			slot = tl.sum(tl.where(hit, f_slot, 0), axis=0)
			cand = tl.sum(tl.where(hit, f_cand, 0), axis=0)
			parent = tl.sum(tl.where(hit, f_parent, 0), axis=0)
			rank = tl.sum(tl.where(hit, f_rank, 0), axis=0)
			f_live = tl.where(hit, 0, f_live)
			depth = slot + 1
			parent_key = tl.sum(tl.where(rows == parent, n_key, 0), axis=0)
			shift = (RANK_BITS * (ROWS - 1 - depth)).to(tl.int64)
			key = parent_key | (rank.to(tl.int64) << shift)
			node = rows == step
			n_slot = tl.where(node, slot, n_slot)
			n_cand = tl.where(node, cand, n_cand)
			n_parent = tl.where(node, parent, n_parent)
			n_key = tl.where(node, key, n_key)
			row_ok = depth < SLOTS
			row_slot = depth
			row_cand = cand
			row_lp = best
			row_node = step
		if step < ROWS - 1:
			scores = tl.load(lattice + (row_slot * TOP_K + row_cand) * TOP_K + ks, mask=(ks < TOP_K) & row_ok, other=0.0)
			nonfinite = tl.max(((scores != scores) | (tl.abs(scores) == float("inf"))).to(tl.int32), axis=0)
			if step == 0:
				bad = bad | nonfinite
			else:
				bad = bad | (nonfinite & row_ok.to(tl.int32))
			ahead = (scores[None, :] > scores[:, None]) | ((scores[None, :] == scores[:, None]) & (ks[None, :] < ks[:, None]))
			order = tl.sum(ahead.to(tl.int32), axis=1)
			top = tl.max(scores, axis=0)
			total = 0.0
			for k in tl.static_range(FAN):
				total += tl.sum(tl.where(order == k, tl.exp(scores - top), 0.0), axis=0)
			lse = tl.log(total)
			base = FAN * step
			child = front - base
			in_fan = (child >= 0) & (child < FAN)
			pick_c = in_fan[:, None] & (order[None, :] == child[:, None])
			c_score = tl.sum(tl.where(pick_c, scores[None, :], 0.0), axis=1)
			c_index = tl.sum(tl.where(pick_c, ks[None, :], 0), axis=1)
			f_lp = tl.where(in_fan, row_lp + ((c_score - top) - lse), f_lp)
			f_slot = tl.where(in_fan, row_slot, f_slot)
			f_cand = tl.where(in_fan, c_index, f_cand)
			f_parent = tl.where(in_fan, row_node, f_parent)
			f_rank = tl.where(in_fan, child + 1, f_rank)
			f_live = tl.where(in_fan & row_ok, 1, f_live)
	pre = tl.sum((n_key[None, :] < n_key[:, None]).to(tl.int32), axis=1)
	# No valid ranking: an in-order chain, row 0 at depth -1, no candidate read; verify_rows
	# then installs the stock draft.
	chain = bad != 0
	pre = tl.where(chain, rows, pre)
	n_parent = tl.where(chain, rows - 1, n_parent)
	visible = tl.where(rows == 0, 1, 0)
	for r in tl.static_range(1, ROWS):
		par = tl.sum(tl.where(rows == r, n_parent, 0), axis=0)
		par_bits = tl.sum(tl.where(rows == par, visible, 0), axis=0)
		own = tl.sum(tl.where(rows == r, pre, 0), axis=0)
		visible = tl.where(rows == r, par_bits | (1 << own), visible)
	parent_pre = tl.sum(tl.where(rows[None, :] == n_parent[:, None], pre[None, :], 0), axis=1)
	parent_pre = tl.where(rows == 0, -1, parent_pre)
	tokens = tl.load(candidates_ptr + (b * SLOTS + n_slot) * TOP_K + n_cand, mask=(rows > 0) & ~chain, other=0)
	anchor = tl.load(anchor_ptr + b * anchor_stride)
	tokens = tl.where(rows == 0, anchor, tokens)
	depth_out = tl.where(rows == 0, 0, n_slot + 1)
	depth_out = tl.where(chain, tl.where(rows == 0, -1, rows), depth_out)
	out = b * ROWS + pre
	tl.store(tokens_ptr + out, tokens)
	tl.store(parent_ptr + out, parent_pre)
	tl.store(depth_ptr + out, depth_out)
	tl.store(visible_ptr + out, visible)


@triton.jit
def token_tree_rows_kernel(
	tokens_ptr, parent_ptr, depth_ptr, visible_ptr, draft_ptr, proposed_ptr, prefix_lens_ptr, positions_ptr, draft_stride, proposed_stride, ROWS: tl.constexpr,
):
	b = tl.program_id(0).to(tl.int64)
	rows = tl.arange(0, ROWS)
	out = b * ROWS + rows
	draft = tl.load(draft_ptr + b * draft_stride + rows)
	proposed = tl.load(proposed_ptr + b * proposed_stride + rows - 1, mask=rows > 0, other=0)
	# draft off the drafter's walk, or no valid ranking (row 0 at depth -1): the chain
	chain = (tl.sum(((rows > 0) & (draft != proposed)).to(tl.int32), axis=0) > 0) | (tl.load(depth_ptr + b * ROWS) < 0)
	tokens = tl.where(chain, draft, tl.load(tokens_ptr + out))
	depth = tl.where(chain, rows, tl.load(depth_ptr + out))
	tl.store(tokens_ptr + out, tokens)
	tl.store(parent_ptr + out, tl.where(chain, rows - 1, tl.load(parent_ptr + out)))
	tl.store(depth_ptr + out, depth)
	tl.store(visible_ptr + out, tl.where(chain, (2 << rows) - 1, tl.load(visible_ptr + out)))
	tl.store(positions_ptr + out, tl.load(prefix_lens_ptr + b).to(tl.int64) + depth)


@triton.jit
def token_tree_suffix_kernel(
	visible_ptr, depth_ptr, seq_lens_ptr, page_table_ptr, window_table_ptr, prefix_lens_ptr, full_slots_ptr, full_lens_ptr, window_slots_ptr, window_lens_ptr,
	page_stride, window_stride, window, ROWS: tl.constexpr, EDGE: tl.constexpr, WINDOW_COLS: tl.constexpr, HAS_WINDOW: tl.constexpr,
):
	b = tl.program_id(0).to(tl.int64)
	rows = tl.arange(0, ROWS)
	edge = tl.arange(0, EDGE)
	prefix = tl.load(seq_lens_ptr + b).to(tl.int64)
	tl.store(prefix_lens_ptr + b, prefix.to(tl.int32))
	full = tl.load(page_table_ptr + b * page_stride + prefix + rows)
	if HAS_WINDOW:
		own_window = tl.load(window_table_ptr + b * window_stride + prefix + rows)
	for i in tl.static_range(ROWS):
		bits_i = tl.load(visible_ptr + b * ROWS + i)
		bit = (bits_i >> rows) & 1
		index = tl.cumsum(bit, axis=0) - bit
		count = tl.sum(bit, axis=0)
		out = (b * ROWS + i) * ROWS
		tl.store(full_slots_ptr + out + index, full, mask=bit != 0)
		tl.store(full_lens_ptr + b * ROWS + i, count)
		if HAS_WINDOW:
			depth_i = tl.load(depth_ptr + b * ROWS + i).to(tl.int64)
			first = tl.maximum(prefix + depth_i - window, 0)
			last = tl.maximum(prefix + i - window, 0)
			edges = tl.maximum(last - first, 0)
			edge_ok = edge < edges
			edge_slots = tl.load(window_table_ptr + b * window_stride + first + edge, mask=edge_ok, other=0)
			w_out = (b * ROWS + i) * WINDOW_COLS
			tl.store(window_slots_ptr + w_out + edge, edge_slots, mask=edge_ok)
			tl.store(window_slots_ptr + w_out + edges + index, own_window, mask=bit != 0)
			tl.store(window_lens_ptr + b * ROWS + i, (edges + count).to(tl.int32))


@triton.jit
def token_tree_accept_kernel(
	tokens_ptr, parent_ptr, depth_ptr, visible_ptr, target_top1_ptr, prefix_lens_ptr, req_pool_indices_ptr, req_to_token_ptr,
	accept_lens_ptr, commit_lens_ptr, bonus_ids_ptr, out_tokens_ptr, new_seq_lens_ptr, order_ptr, slots_ptr, req_to_token_stride, ROWS: tl.constexpr,
):
	b = tl.program_id(0).to(tl.int64)
	rows = tl.arange(0, ROWS)
	base = b * ROWS
	tokens = tl.load(tokens_ptr + base + rows)
	parent = tl.maximum(tl.load(parent_ptr + base + rows), 0)
	depth = tl.load(depth_ptr + base + rows)
	visible = tl.load(visible_ptr + base + rows)
	top1 = tl.load(target_top1_ptr + base + rows)
	parent_top1 = tl.load(target_top1_ptr + base + parent)
	match = (tokens == parent_top1) | (rows == 0)
	match_bits = tl.sum(tl.where(match, 1 << rows, 0), axis=0)
	# matching rows form one path; the last in preorder is the deepest
	valid = (visible & ~match_bits) == 0
	leaf = tl.max(tl.where(valid, rows, 0), axis=0)
	at_leaf = rows == leaf
	accept = tl.sum(tl.where(at_leaf, depth, 0), axis=0)
	bonus = tl.sum(tl.where(at_leaf, top1, 0), axis=0)
	path = tl.sum(tl.where(at_leaf, visible, 0), axis=0)
	on_path = ((path >> rows) & 1) != 0
	key = tl.where(on_path, rows, ROWS + rows)
	dest = tl.sum((key[None, :] < key[:, None]).to(tl.int32), axis=1)
	to_dest = dest[:, None] == rows[None, :]
	order = tl.sum(tl.where(to_dest, rows[:, None], 0), axis=0)
	shifted = tl.sum(tl.where(dest[:, None] == rows[None, :] + 1, tokens[:, None], 0), axis=0)
	out_tokens = tl.where(rows == accept, bonus, tl.where(rows < ROWS - 1, shifted, 0))
	prefix = tl.load(prefix_lens_ptr + b).to(tl.int64)
	req = tl.load(req_pool_indices_ptr + b).to(tl.int64)
	table = req_to_token_ptr + req * req_to_token_stride + prefix + rows
	reserved = tl.load(table)
	slots = tl.sum(tl.where(to_dest, reserved[:, None], 0), axis=0)
	tl.store(table, slots)
	tl.store(slots_ptr + base + rows, slots.to(tl.int64))
	tl.store(order_ptr + base + rows, order.to(tl.int64))
	tl.store(out_tokens_ptr + base + rows, out_tokens)
	tl.store(accept_lens_ptr + b, accept.to(tl.int32))
	tl.store(commit_lens_ptr + b, (accept + 1).to(tl.int32))
	tl.store(bonus_ids_ptr + b, bonus)
	tl.store(new_seq_lens_ptr + b, prefix + accept + 1)
# fmt: on


class DFlashTokenTree:
	def __init__(self, *, rows, fan, window, max_bs, device):
		self.rows, self.fan, self.window = int(rows), int(fan), int(window)
		self.max_bs = int(max_bs)
		shape, i32, i64 = (self.max_bs, self.rows), torch.int32, torch.int64

		def zeros(dtype, size=shape):
			return torch.zeros(size, dtype=dtype, device=device)

		self.tokens = zeros(i64)
		self.parent = zeros(i32)
		self.depth = zeros(i32)
		self.visible = zeros(i32)
		offsets = torch.arange(self.rows, dtype=i32, device=device)
		self.chain_depth = offsets.expand(shape).contiguous()
		self.chain_visible = ((2 << offsets) - 1).expand(shape).contiguous()
		self.positions = zeros(i64)
		self.order = zeros(i64)
		self.slots = zeros(i64)
		tokens = self.max_bs * self.rows
		self.prefix_lens = zeros(i32, (self.max_bs,))
		self.full_slots = zeros(i32, (tokens, self.rows))
		self.full_lens = torch.ones((tokens,), dtype=i32, device=device)
		self.window_slots = zeros(i32, (tokens, 2 * self.rows))
		self.window_lens = torch.ones((tokens,), dtype=i32, device=device)

	def draft(self, candidate_ids, scores, anchor_ids):
		bs, slots, top_k = candidate_ids.shape
		rows, fan = slots + 1, self.fan
		token_tree_kernel[(bs,)](
			scores.contiguous(), candidate_ids.contiguous(), anchor_ids, self.tokens[:bs], self.parent[:bs], self.depth[:bs], self.visible[:bs],
			anchor_ids.stride(0), SLOTS=slots, TOP_K=top_k, ROWS=rows, FAN=fan, FRONT=triton.next_power_of_2(fan * rows), RANK_BITS=fan.bit_length(),
			num_warps=1,
		)

	def verify_rows(self, *, bs, prefix_lens, draft_tokens, draft_next):
		token_tree_rows_kernel[(bs,)](
			self.tokens[:bs], self.parent[:bs], self.depth[:bs], self.visible[:bs], draft_tokens, draft_next, prefix_lens, self.positions[:bs],
			draft_tokens.stride(0), draft_next.stride(0), ROWS=self.rows, num_warps=1,
		)
		return self.tokens[:bs], self.positions[:bs].view(-1)

	def build_suffix_tables(self, *, bs, active, seq_lens, page_table, window_table):
		visible, depth = ((self.visible, self.depth) if active else (self.chain_visible, self.chain_depth))
		n = bs * self.rows
		has_window = window_table is not None and self.window >= 0
		token_tree_suffix_kernel[(bs,)](
			visible[:bs], depth[:bs], seq_lens[:bs], page_table, window_table if has_window else page_table, self.prefix_lens[:bs], self.full_slots[:n],
			self.full_lens[:n], self.window_slots[:n], self.window_lens[:n], page_table.stride(0), window_table.stride(0) if has_window else 0, self.window,
			ROWS=self.rows, EDGE=triton.next_power_of_2(self.rows), WINDOW_COLS=2 * self.rows, HAS_WINDOW=has_window, num_warps=1,
		)

	def suffix(self, sliding, num_tokens):
		if sliding:
			return self.window_slots[:num_tokens], self.window_lens[:num_tokens]
		return self.full_slots[:num_tokens], self.full_lens[:num_tokens]

	def accept(self, *, bs, target_top1, prefix_lens, req_pool_indices, req_to_token, outputs):
		token_tree_accept_kernel[(bs,)](
			self.tokens[:bs], self.parent[:bs], self.depth[:bs], self.visible[:bs], target_top1.reshape(bs, self.rows).contiguous(), prefix_lens,
			req_pool_indices, req_to_token, *outputs, self.order[:bs], self.slots[:bs], req_to_token.stride(0), ROWS=self.rows, num_warps=1,
		)

	def path_rows(self, bs, hidden, cache_loc):
		order = self.order[:bs]
		hidden = hidden.gather(1, order[:, :, None].expand(-1, -1, hidden.shape[-1]))
		return hidden, cache_loc.view(bs, self.rows).gather(1, order).view(-1)


def _verify_backend(attn_backend):
	from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
	from sglang.srt.model_executor.forward_batch_info import ForwardMode

	backend = attn_backend
	while isinstance(backend, HybridAttnBackend):
		backend = backend._select_backend(ForwardMode.TARGET_VERIFY)
	return backend


def _unsupported_reason(worker):
	from sglang.srt.layers.dp_attention import get_parallel

	rows = int(worker.block_size)
	if worker.selector is None or worker._is_domino or worker.lilicorr is not None:
		return "no DFlash2 selector walk", -1
	if rows not in (2, 4, 8, 16) or worker.selector.top_k < 2:
		return f"block size {rows}, top_k {worker.selector.top_k}", -1
	if worker.page_size != 1 or get_parallel().attn_dp_enabled:
		return "page size > 1 or dp attention", -1
	if worker._need_mamba_verify_commit:
		return "mamba verify commit", -1
	model = worker.model_runner.model
	from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
	from sglang.srt.layers.radix_attention import RadixAttention

	backend = _verify_backend(worker.model_runner.attn_backend)
	if not (
		type(backend) is FlashAttentionBackend
		and backend.fa_impl_ver == 3
		and backend.topk <= 1
		and not backend.use_mla
		and not backend.fa_skip_kv_cache
		and not backend.kv_cache_is_mxfp8
		and backend._kv_shard_pool is None
		and not backend.kv_index_translator.is_translating
	):
		return f"verify backend {type(backend).__name__}", -1
	windows = set()
	for layer in model.modules():
		if not isinstance(layer, RadixAttention):
			continue
		if (layer.k_scale is not None or layer.v_scale is not None or layer.logit_cap or layer.is_cross_attention or layer.head_dim != layer.v_head_dim):
			return f"attention layer {layer.layer_id}", -1
		if layer.sliding_window_size > -1:
			windows.add(int(layer.sliding_window_size))
	if len(windows) > 1 or (windows and min(windows) < rows):
		return f"sliding windows {sorted(windows)}", -1
	return None, (windows.pop() if windows else -1)


def bind_dflash_token_tree(worker):
	if not (get_flags().muse_spark_sm90):
		return None
	reason, window = _unsupported_reason(worker)
	if reason is not None:
		logger.info("DFLASH token tree off (%s).", reason)
		return None
	tree = DFlashTokenTree(
		rows=worker.block_size, fan=min(TOKEN_TREE_FAN, worker.selector.top_k), window=window, max_bs=worker.model_runner.req_to_token_pool.size,
		device=worker.device,
	)
	_verify_backend(worker.model_runner.attn_backend).dflash_token_tree = tree
	logger.info("DFLASH token tree on: %d rows, fan %d, sliding window %d.", tree.rows, tree.fan, tree.window)
	return tree
