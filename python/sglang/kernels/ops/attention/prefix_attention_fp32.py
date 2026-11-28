from __future__ import annotations

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl


class LaunchConfig(NamedTuple):
	block_n: int
	num_warps: int
	num_stages: int
	split_ctas: int
	split_keys: int
	combine_splits: int
	combine_warps: int
	whole_waves: bool = False


FULL = LaunchConfig(128, 4, 3, 2, 256, 64, 1, True)
WINDOW = (LaunchConfig(64, 4, 3, 2, 64, 32, 1), LaunchConfig(128, 4, 4, 2, 256, 16, 1), LaunchConfig(128, 4, 4, 2, 512, 16, 1))


def launch_config(window_keys, bs, kv_heads, sms):
	fits = (c for c in WINDOW if triton.cdiv(window_keys, c.split_keys) * bs * kv_heads <= c.split_ctas * sms)
	return next(fits, WINDOW[-1]) if window_keys > 0 else FULL


@functools.lru_cache(maxsize=None)
def _sm_count(device):
	return torch.cuda.get_device_properties(device).multi_processor_count


@triton.jit
def prefix_attention_fp32_kernel(
	q_ptr, k_ptr, v_ptr, page_table_ptr, seqlens_ptr, o_ptr, lse_ptr, scale_log2, left, right, splits, page_stride, kv_stride_p, kv_stride_s, kv_stride_h,
	ROWS: tl.constexpr, GROUP: tl.constexpr, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr,
	DOT: tl.constexpr, STEADY: tl.constexpr,
):
	split, kv_head, req = tl.program_id(0), tl.program_id(1), tl.program_id(2)
	heads, tokens = tl.num_programs(1) * GROUP, tl.num_programs(2) * ROWS
	m = tl.arange(0, BLOCK_M)
	m_ok = m < ROWS * GROUP
	row = m // GROUP
	head = kv_head * GROUP + m % GROUP
	token = req * ROWS + row
	d = tl.arange(0, BLOCK_D)
	qo = (token * heads + head)[:, None] * HEAD_DIM + d[None, :]
	qo_ok = m_ok[:, None] & (d < HEAD_DIM)[None, :]
	q = tl.load(q_ptr + qo, mask=qo_ok, other=0.0).to(DOT)

	prefix = tl.load(seqlens_ptr + req).to(tl.int32)
	if STEADY:
		# An unbounded window: every row sees the keys [0, prefix); padded rows see none.
		lo = tl.where(m_ok, 0, prefix)
		hi = tl.zeros([BLOCK_M], tl.int32) + prefix
		first = 0
	else:
		# Row i sits at key prefix - ROWS + i (FA3's alignment, no causal mask).
		at = prefix - ROWS + row
		lo = tl.where(m_ok, tl.where(left >= 0, tl.maximum(at - left, 0), 0), prefix)
		hi = tl.where(right >= 0, tl.minimum(at + right + 1, prefix), prefix)
		first = tl.min(lo, 0)
	chunk = tl.cdiv(tl.cdiv(prefix - first, splits), BLOCK_N) * BLOCK_N
	start = first + split * chunk
	end = tl.minimum(start + chunk, prefix)

	m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
	l_i = tl.zeros([BLOCK_M], tl.float32)
	acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
	tail = start
	if STEADY:
		# An unbounded window sees every key below the prefix: the split's whole tiles load and attend unmasked
		# (padded rows only compute rows that are never stored); the last partial tile takes the masked loop.
		# Tile i + 1's K / V and tile i + 2's page indices are loaded before tile i's dots, at positions clamped
		# into the whole tiles.
		whole = tl.maximum(end - start, 0) // BLOCK_N
		tail = start + whole * BLOCK_N
		last = tl.maximum(tail - 1, 0)
		n = tl.arange(0, BLOCK_N)
		pages = page_table_ptr + req * page_stride
		head_kv = kv_head * kv_stride_h
		some = (n < BLOCK_N) & (whole > 0)
		pos = tl.minimum(start + n, last)
		page = tl.load(pages + pos // PAGE, mask=some, other=0)
		kv_first = (page.to(tl.int64) * kv_stride_p + (pos % PAGE) * kv_stride_s + head_kv)[:, None] + d[None, :]
		k_next = tl.load(k_ptr + kv_first, mask=some[:, None], other=0.0)
		v_next = tl.load(v_ptr + kv_first, mask=some[:, None], other=0.0)
		pos = tl.minimum(start + BLOCK_N + n, last)
		page = tl.load(pages + pos // PAGE, mask=some, other=0)
		for i in range(0, whole):
			k_tile, v_tile = k_next, v_next
			# The addresses stay out of the loop-carried values (an int64 tile would hold 64 registers a thread).
			kv_next = (page.to(tl.int64) * kv_stride_p + (pos % PAGE) * kv_stride_s + head_kv)[:, None] + d[None, :]
			k_next = tl.load(k_ptr + kv_next)
			v_next = tl.load(v_ptr + kv_next)
			pos = tl.minimum(start + (i + 2) * BLOCK_N + n, last)
			page = tl.load(pages + pos // PAGE)
			s = tl.dot(q, tl.trans(k_tile.to(DOT))) * scale_log2
			m_new = tl.maximum(m_i, tl.max(s, 1))
			m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
			p = tl.exp2(s - m_use[:, None])
			alpha = tl.exp2(m_i - m_use)
			l_i = l_i * alpha + tl.sum(p, 1)
			acc = acc * alpha[:, None] + tl.dot(p.to(DOT), v_tile.to(DOT))
			m_i = m_new
	for n0 in range(tail, end, BLOCK_N):
		pos = n0 + tl.arange(0, BLOCK_N)
		live = pos < end
		page = tl.load(page_table_ptr + req * page_stride + pos // PAGE, mask=live)
		kv = page.to(tl.int64) * kv_stride_p + (pos % PAGE) * kv_stride_s
		kv = (kv + kv_head * kv_stride_h)[:, None] + d[None, :]
		kv_ok = live[:, None] & (d < HEAD_DIM)[None, :]
		k = tl.load(k_ptr + kv, mask=kv_ok, other=0.0).to(DOT)
		s = tl.dot(q, tl.trans(k)) * scale_log2
		seen = (pos[None, :] >= lo[:, None]) & (pos[None, :] < hi[:, None])
		s = tl.where(seen & live[None, :], s, float("-inf"))
		m_new = tl.maximum(m_i, tl.max(s, 1))
		m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
		p = tl.exp2(s - m_use[:, None])
		alpha = tl.exp2(m_i - m_use)
		l_i = l_i * alpha + tl.sum(p, 1)
		v = tl.load(v_ptr + kv, mask=kv_ok, other=0.0).to(DOT)
		acc = acc * alpha[:, None] + tl.dot(p.to(DOT), v)
		m_i = m_new
	o = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
	lse = tl.where(l_i > 0, (m_i + tl.log2(l_i)) * 0.6931471805599453, float("-inf"))
	tl.store(o_ptr + split * tokens * heads * HEAD_DIM + qo, o, mask=qo_ok)
	tl.store(lse_ptr + (split * heads + head) * tokens + token, lse, mask=m_ok)


@triton.jit
def _merge_chunk(top, total, acc, x, vals):
	# Logits x [N] with rows vals [N, D] join the running FP32 max / sum / weighted sum.
	top_new = tl.maximum(top, tl.max(x, 0))
	top_use = tl.where(top_new == float("-inf"), 0.0, top_new)
	alpha = tl.exp(top - top_use)
	w = tl.exp(x - top_use)
	return (top_new, total * alpha + tl.sum(w, 0), acc * alpha + tl.sum(w[:, None] * vals, 0))


@triton.jit
def _norm_gate(o, g, eps, HEAD_DIM: tl.constexpr):
	# norm_gate.cuh's math on the rounded attention output x: x * rsqrt(mean(x^2) + eps) * sigmoid(g) in FP32, then
	# the one rounding at the store.
	x = o.to(tl.bfloat16).to(tl.float32)
	rstd = tl.rsqrt(tl.sum(x * x, 0) / HEAD_DIM + eps)
	return x * rstd * (1.0 / (1.0 + tl.exp(-g.to(tl.float32))))


@triton.jit
def prefix_attention_combine_kernel(
	o_part_ptr, lse_part_ptr, o_ptr, lse_ptr, q_ptr, k_ptr, v_ptr, suffix_ptr, suffix_lens_ptr, splits, scale, lse_stride_s, lse_stride_h, lse_stride_t,
	suffix_stride, kv_stride_p, kv_stride_s, kv_stride_h, o_stride_t, o_stride_h, gate_ptr, gate_stride_t, gate_stride_g, gate_heads, eps, GROUP: tl.constexpr,
	PAGE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr, CHUNK: tl.constexpr, SUFFIX: tl.constexpr, GATE: tl.constexpr,
):
	token, head = tl.program_id(0), tl.program_id(1)
	tokens, heads = tl.num_programs(0), tl.num_programs(1)
	d = tl.arange(0, BLOCK_D)
	d_ok = d < HEAD_DIM
	at = (token * heads + head) * HEAD_DIM + d
	top = tl.full([], float("-inf"), tl.float32)
	total = tl.full([], 0.0, tl.float32)
	acc = tl.zeros([BLOCK_D], tl.float32)
	for c in range(0, splits, CHUNK):
		sc = c + tl.arange(0, CHUNK)
		live = sc < splits
		lse_c = tl.load(lse_part_ptr + sc * lse_stride_s + head * lse_stride_h + token * lse_stride_t, mask=live, other=float("-inf"))
		o_c = tl.load(o_part_ptr + sc[:, None] * tokens * heads * HEAD_DIM + at[None, :], mask=live[:, None] & d_ok[None, :], other=0.0)
		top, total, acc = _merge_chunk(top, total, acc, lse_c, o_c)
	if SUFFIX:
		# The row's suffix keys (physical slots) join the same FP32 sums; out takes the one rounding.
		j = tl.arange(0, SUFFIX)
		live = j < tl.load(suffix_lens_ptr + token)
		slot = tl.load(suffix_ptr + token * suffix_stride + j, mask=live, other=0)
		kv = (slot // PAGE).to(tl.int64) * kv_stride_p + slot % PAGE * kv_stride_s
		kv = (kv + head // GROUP * kv_stride_h)[:, None] + d[None, :]
		kv_ok = live[:, None] & d_ok[None, :]
		q = tl.load(q_ptr + at, mask=d_ok, other=0.0).to(tl.float32)
		k = tl.load(k_ptr + kv, mask=kv_ok, other=0.0).to(tl.float32)
		s = tl.where(live, tl.sum(k * q[None, :], 1) * scale, float("-inf"))
		v = tl.load(v_ptr + kv, mask=kv_ok, other=0.0).to(tl.float32)
		top, total, acc = _merge_chunk(top, total, acc, s, v)
	# total is 0 without keys (o 0, lse -inf).
	o = acc / tl.where(total != 0, total, 1.0)
	if GATE:
		# The gate row of (token, head): [T, groups, gate_heads * D] with any token / group strides.
		group = head // gate_heads
		g_at = (token.to(tl.int64) * gate_stride_t + group * gate_stride_g + (head - group * gate_heads) * HEAD_DIM)
		o = _norm_gate(o, tl.load(gate_ptr + g_at + d, mask=d_ok, other=0.0), eps, HEAD_DIM)
	tl.store(o_ptr + token * o_stride_t + head * o_stride_h + d, o, mask=d_ok)
	# The merged FP32 LSE (natural log), the suffix keys included when there are any.
	top = tl.where(top == float("-inf"), 0.0, top)
	lse = tl.where(total != 0, top + tl.log(total), float("-inf"))
	tl.store(lse_ptr + head * tokens + token, lse)


def prefix_attention_fp32(q, k_cache, v_cache, page_table, cache_seqlens, window, softmax_scale, softcap, suffix, out=None, return_lse=False, norm_gate=None):
	tokens, heads, dim = q.shape
	bs, (_, page, kv_heads, _) = cache_seqlens.shape[0], k_cache.shape
	rows, group = tokens // bs, heads // kv_heads
	if out is None:
		fp8 = v_cache.element_size() == 1
		out = q.new_empty(q.shape, dtype=torch.bfloat16 if fp8 else v_cache.dtype)
	slots, lens = suffix
	dense = [page_table.stride(1), cache_seqlens.stride(0), slots.stride(1), lens.stride(0), out.stride(2)]
	if (
		softcap
		or rows * bs != tokens
		or group * kv_heads != heads
		or k_cache.stride() != v_cache.stride()
		or k_cache.stride(3) != 1
		or any(x != 1 for x in dense)
	):
		raise NotImplementedError(
			f"prefix_attention_fp32: q {tuple(q.shape)}, {bs} requests, k_cache "
			f"{tuple(k_cache.shape)} {k_cache.stride()}, softcap {softcap}, "
			f"strides {dense}."
		)
	gate = None
	if norm_gate is not None:
		g = norm_gate[0].view(tokens, -1, norm_gate[0].shape[-1])
		gate = (g, g.stride(0), g.stride(1), g.shape[-1] // dim, float(norm_gate[1]))
	q = q.contiguous()
	cfg = launch_config(window[0] + rows if window[0] >= 0 else 0, bs, kv_heads, _sm_count(q.device))
	keys = page_table.shape[1] * page
	if window[0] >= 0:
		keys = min(keys, window[0] + rows)
	ctas = cfg.split_ctas * _sm_count(q.device)
	by_sm = (ctas // (bs * kv_heads) if cfg.whole_waves else triton.cdiv(ctas, bs * kv_heads))
	splits = max(1, min(by_sm, triton.cdiv(keys, cfg.split_keys)))
	lse = q.new_empty((heads, tokens), dtype=torch.float32)
	part = (q.new_empty((splits, tokens, heads, dim), dtype=torch.float32), q.new_empty((splits, heads, tokens), dtype=torch.float32))
	block_d = triton.next_power_of_2(dim)
	prefix_attention_fp32_kernel[(splits, kv_heads, bs)](
		q, k_cache, v_cache, page_table, cache_seqlens, *part, softmax_scale * 1.4426950408889634, window[0], window[1], splits, page_table.stride(0),
		*k_cache.stride()[:3], ROWS=rows, GROUP=group, BLOCK_M=max(16, triton.next_power_of_2(rows * group)), HEAD_DIM=dim, BLOCK_D=block_d, PAGE=page,
		BLOCK_N=cfg.block_n, DOT=tl.bfloat16 if torch.bfloat16 in (q.dtype, k_cache.dtype) else tl.float16,
		STEADY=window[0] < 0 and window[1] < 0 and block_d == dim, num_warps=cfg.num_warps, num_stages=cfg.num_stages,
	)
	gate_args = (lens, 0, 0, 1, 0.0) if gate is None else gate
	prefix_attention_combine_kernel[(tokens, heads)](
		*part, out, lse, q, k_cache, v_cache, slots, lens, splits, softmax_scale, *part[1].stride(), slots.stride(0), *k_cache.stride()[:3], out.stride(0),
		out.stride(1), *gate_args, GROUP=group, PAGE=page, HEAD_DIM=dim, BLOCK_D=block_d, CHUNK=min(cfg.combine_splits, triton.next_power_of_2(splits)),
		SUFFIX=triton.next_power_of_2(slots.shape[1]), GATE=gate is not None, num_warps=cfg.combine_warps,
	)
	return (out, lse) if return_lse else out
