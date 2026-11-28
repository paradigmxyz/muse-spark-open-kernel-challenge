import torch
import triton
import triton.language as tl

from sglang.kernels.ops.layernorm._muse_spark_tuning import start_check
from sglang.srt.utils.common import print_info_once

FP8 = torch.float8_e4m3fn
MIN_ROWS = 8192
STAGE_ROWS = 1 << 17
WINDOW_MARGIN = 0
GATHER_ROWS = 64
CHECK_SHAPES = ((9000, 23000), (700, 1500))
CHECK_WINDOW = 2047


class _State:
	words = None
	heads = None


@triton.jit(do_not_specialize=["table_stride", "width", "back"])
def _gather_kernel(k_src, v_src, k_stride, v_stride, table, table_stride, seqlens, cu_q, k_dst, v_dst, width, back, BLOCK: tl.constexpr, WORDS: tl.constexpr):
	# Request b's rows [start, length) to stage rows b * width + row; start = the first
	# row of its earliest query minus `back` (a sliding window), or 0.
	b = tl.program_id(1)
	r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
	length = tl.load(seqlens + b)
	new = tl.load(cu_q + b + 1) - tl.load(cu_q + b)
	start = tl.maximum(length - new - back, 0)
	valid = (r >= start) & (r < length)
	slot = tl.load(table + b.to(tl.int64) * table_stride + r, mask=valid, other=0)
	slot = slot.to(tl.int64)[:, None]
	cols = tl.arange(0, WORDS)[None, :]
	dst = (b.to(tl.int64) * width + r)[:, None] * WORDS + cols
	k = tl.load(k_src + slot * k_stride + cols, mask=valid[:, None])
	tl.store(k_dst + dst, k, mask=valid[:, None])
	v = tl.load(v_src + slot * v_stride + cols, mask=valid[:, None])
	tl.store(v_dst + dst, v, mask=valid[:, None])


def _words(cache):
	if cache.dtype != FP8 or cache.dim() != 4 or cache.shape[1] != 1:
		return None
	heads, dim = cache.shape[2:]
	if cache.stride(3) != 1 or cache.stride(2) != dim or cache.stride(0) % 16:
		return None
	if (heads, dim) != _State.heads or cache.storage_offset() % 16:
		return None
	flat = torch.as_strided(cache, (cache.shape[0], heads * dim), (cache.stride(0), 1))
	return flat.view(torch.int32), cache.stride(0) // 4


def gather(table, seqlens, cu_q, k_cache, v_cache, batch, width, back):
	k, v = _words(k_cache), _words(v_cache)
	if k is None or v is None:
		return None
	words = _State.words[0].shape[1]
	_gather_kernel[(triton.cdiv(width, GATHER_ROWS), batch)](
		k[0], v[0], k[1], v[1], table, table.stride(0), seqlens, cu_q, *_State.words, width, back, BLOCK=GATHER_ROWS, WORDS=words, num_warps=4,
	)
	shape = (batch, width, *_State.heads)
	return tuple(w[: batch * width].view(FP8).view(shape) for w in _State.words)


class Plan:
	__slots__ = ("table", "swa_table", "seqlens", "cu_q", "batch", "width")

	def __init__(self, metadata, batch, width):
		self.table, self.swa_table = metadata.page_table, metadata.swa_page_table
		self.seqlens, self.cu_q = metadata.cache_seqlens_int32, metadata.cu_seqlens_q
		self.batch, self.width = batch, width

	def apply(self, key_cache, value_cache, page_table, window_left):
		if _State.words is None or page_table is None:
			return key_cache, value_cache, page_table
		if page_table is not self.table and page_table is not self.swa_table:
			return key_cache, value_cache, page_table
		back = window_left + WINDOW_MARGIN if window_left >= 0 else 1 << 30
		try:
			staged = gather(page_table, self.seqlens, self.cu_q, key_cache, value_cache, self.batch, self.width, back)
		except Exception as exc:
			_verdict(f"gather raised {type(exc).__name__}: {exc}")
			staged = None
		if staged is None:
			_note("cache layout")
			return key_cache, value_cache, page_table
		return (*staged, None)


def _note(outcome):
	print_info_once(f"fa3_dense: {outcome}")


def plan(backend, forward_batch, metadata):
	if _State.words is None or torch.cuda.is_current_stream_capturing():
		return None
	new, old = forward_batch.extend_seq_lens_cpu, forward_batch.extend_prefix_lens_cpu
	if new is None or old is None or sum(new) < MIN_ROWS:
		return None
	batch = forward_batch.batch_size
	width = max(p + n for p, n in zip(old, new))
	tables = [t for t in (metadata.page_table, metadata.swa_page_table) if t is not None]
	fits = (
		backend.fa_impl_ver == 3
		and backend.page_size == 1
		and not backend.kv_cache_is_mxfp8
		and metadata.page_table is not None
		and all(t.dtype == torch.int32 and t.stride(1) == 1 for t in tables)
		and all(t.shape[0] >= batch and t.shape[1] >= width for t in tables)
		and metadata.cache_seqlens_int32.dtype == torch.int32
		and metadata.cu_seqlens_q.dtype == torch.int32
		and metadata.local_attn_metadata is None
		and metadata.swa_spec_metadata is None
	)
	if not fits:
		_note("pass with unfit metadata: paged call")
		return None
	if batch * width > STAGE_ROWS:
		_note(f"pass larger than the stage ({batch} x {width}): paged call")
		return None
	_note("dense K / V on")
	return Plan(metadata, batch, width)


def _verdict(reason):
	if reason is not None:
		_State.words = None
	device = torch.cuda.current_device() if torch.cuda.is_available() else 0
	text = "enabled" if reason is None else f"stock ({reason})"
	print_info_once(f"fa3_dense on cuda:{device}: {text}; stage {STAGE_ROWS} keys")


def check(device):
	from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

	heads_q, (heads_kv, dim) = 8 * _State.heads[0], _State.heads
	gen = torch.Generator(device=device).manual_seed(1117)
	news, lens = zip(*CHECK_SHAPES)
	slots, width = 2 * sum(lens), max(lens)
	cache = torch.randn((slots + 1, 2, 1, heads_kv, dim), generator=gen, device=device)
	cache = cache.to(FP8)
	cache.view(torch.uint8)[slots] = 0x7F
	k_cache, v_cache = cache.unbind(1)
	table = torch.full((2, width + 64), slots, dtype=torch.int32, device=device)
	for b, n in enumerate(lens):
		table[b, :n] = torch.randperm(slots, generator=gen, device=device)[:n]
	q = torch.randn((sum(news), heads_q, dim), generator=gen, device=device).to(FP8)
	seqlens, cu_q, cu_k = (torch.tensor(x, dtype=torch.int32, device=device) for x in (lens, (0, news[0], sum(news)), (0, lens[0], sum(lens))))
	for words in _State.words:
		rows = words.view(FP8)
		rows.copy_(torch.randn(rows.shape, generator=gen, device=device))
	args = dict(cache_seqlens=seqlens, cu_seqlens_q=cu_q, cu_seqlens_k_new=cu_k)
	args.update(max_seqlen_q=max(news), softmax_scale=dim**-0.5, causal=True)

	def paged(window, k=k_cache, v=v_cache, t=table):
		return flash_attn_with_kvcache(q, k, v, page_table=t, window_size=window, **args)

	def dense(window):
		back = window[0] + WINDOW_MARGIN if window[0] >= 0 else 1 << 30
		stage = gather(table, seqlens, cu_q, k_cache, v_cache, 2, width, back)
		return paged(window, *stage, None)

	return start_check("fa3_dense", ((-1, -1), (CHECK_WINDOW, 0)), dense, paged)


def prepare(device, kv_heads, head_dim):
	if _State.heads is not None:
		return
	reason = None
	try:
		_State.heads = (kv_heads, head_dim)
		words = kv_heads * head_dim // 4
		buf = torch.zeros((2, STAGE_ROWS, words), dtype=torch.int32, device=device)
		_State.words = buf.unbind(0)
		reason = check(device)
		for w in _State.words:
			w.zero_()
	except Exception as exc:
		reason = f"stage or check raised {type(exc).__name__}: {exc}"
	_verdict(reason)
