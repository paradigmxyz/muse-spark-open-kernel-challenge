import functools
import math
import torch
import triton
import triton.language as tl
_BLOCK_M, _BLOCK_N, _TILE_COST = 192, 160, 16
_MAX_BATCH_SPLITS = 5
@functools.lru_cache(maxsize=4096)
def plan_batch_splits(q_lens, k_len, q_heads, kv_heads, num_sm):
	if k_len <= 0 or q_heads % kv_heads:
		return None
	tiles = sum(math.ceil(n * (q_heads // kv_heads) / _BLOCK_M) for n in q_lens) * kv_heads
	blocks = math.ceil(k_len / _BLOCK_N)
	def cost(s):
		return math.ceil(tiles * s / num_sm) * (math.ceil(blocks / s) + _TILE_COST)
	auto = 1
	if tiles < 0.8 * num_sm:
		auto = math.ceil(blocks / math.ceil(1.1 * tiles * blocks / num_sm))
	best = min(range(1, _MAX_BATCH_SPLITS + 1), key=lambda s: (cost(s), s))
	if best == 1 or cost(best) > 0.9 * cost(auto):
		return None
	return best, num_sm - 2 * math.ceil(1.1 * tiles * best)
@functools.lru_cache(maxsize=None)
def _hopper_num_sm(device):
	props = torch.cuda.get_device_properties(device)
	return props.multi_processor_count if props.major == 9 else 0
def fa3_extend_splits(*, q, k_cache, page_table, cu_seqlens_q, max_seqlen_q, window_size, sm_margin, q_lens=None):
	if (k_cache is not None and q is not None and sm_margin == 0 and window_size == (-1, -1) and page_table is not None and max_seqlen_q is not None and k_cache.shape[1] == 1 and k_cache.element_size() == 1 and q.shape[-1] == 64 and q.device.type == "cuda" and (num_sm := _hopper_num_sm(q.device))):
		rows = page_table.shape[0]
		if rows == 1 and not torch.cuda.is_current_stream_capturing():
			return 0, sm_margin
		if cu_seqlens_q is not None and 1 < max_seqlen_q and max_seqlen_q * (q.shape[-2] // k_cache.shape[-2]) <= _BLOCK_M:
			return 0, -num_sm * sum(rows * k_cache.shape[-2] >= t * num_sm for t in (0.30, 0.54, 0.87))
		elif q_lens is not None and max(q_lens) == max_seqlen_q and not torch.cuda.is_current_stream_capturing():
			plan = plan_batch_splits(q_lens=q_lens, k_len=page_table.shape[1], q_heads=q.shape[-2], kv_heads=k_cache.shape[-2], num_sm=num_sm)
			if plan is not None:
				return plan
	return 0, sm_margin
@triton.jit(do_not_specialize=["table_stride", "window", "max_keys"])
def _gather_kv_kernel(k_src, v_src, page_table, table_stride, cu_seqlens_q, window, seq_lens, k_dst, v_dst, kept_lens, max_keys, WORDS: tl.constexpr, BLOCK: tl.constexpr, BLOCK_N: tl.constexpr):
	seq = tl.program_id(1)
	pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
	n = tl.load(seq_lens + seq)
	first = tl.maximum(n - (tl.load(cu_seqlens_q + seq + 1) - tl.load(cu_seqlens_q + seq)) - window, 0) // BLOCK_N * BLOCK_N
	first = tl.where(window >= 0, first, 0)
	if tl.program_id(0) == 0:
		tl.store(kept_lens + seq, n - first)
	keep = pos < tl.minimum(n - first, max_keys)
	slot = tl.load(page_table + seq * table_stride + first + pos, mask=keep, other=0).to(tl.int64)
	word = tl.arange(0, WORDS)[None, :]
	src, dst = slot[:, None] * WORDS + word, (seq * max_keys + pos)[:, None].to(tl.int64) * WORDS + word
	inside = (pos < max_keys)[:, None]
	tl.store(k_dst + dst, tl.load(k_src + src, mask=keep[:, None], other=0), mask=inside)
	tl.store(v_dst + dst, tl.load(v_src + src, mask=keep[:, None], other=0), mask=inside)
def contiguous_kv_cache(k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, window, max_keys):
	batch = page_table.shape[0]
	k_rows = k_cache.new_empty((batch, max_keys, *k_cache.shape[-2:]))
	v_rows = torch.empty_like(k_rows)
	kept_lens = torch.empty_like(cache_seqlens)
	block = 64
	_gather_kv_kernel[(triton.cdiv(max_keys, block), batch)](k_cache.view(torch.int64), v_cache.view(torch.int64), page_table, page_table.stride(0), cu_seqlens_q, window, cache_seqlens, k_rows.view(torch.int64), v_rows.view(torch.int64), kept_lens, max_keys, WORDS=k_cache[0].nbytes // 8, BLOCK=block, BLOCK_N=_BLOCK_N)
	return k_rows, v_rows, kept_lens
