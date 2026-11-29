import ctypes

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl

GROUP = 8
BLOCK_N = 64
LOG2E = 1.4426950408889634
TREE = None


@triton.jit
def _attend_tile(q, k, v, m_i, l_i, acc, kp, qpos, kvalid, scale_log2, window, bits, blk, MASKED: tl.constexpr, WIN: tl.constexpr):
	s = tl.dot(q, tl.trans(k))
	if MASKED:
		ok = kvalid[None, :] & ((kp[None, :] < blk) | (bits[:, None] >> (kp[None, :] - blk & 31) & 1 != 0))
		if WIN:
			ok = ok & (kp[None, :] >= qpos[:, None] - window)
		s = tl.where(ok, s, float("-inf"))
	m_new = tl.maximum(m_i, tl.max(s, 1))
	alpha = tl.math.exp2((m_i - m_new) * scale_log2)
	p = tl.math.exp2(s * scale_log2 - (m_new * scale_log2)[:, None])
	l_i = l_i * alpha + tl.sum(p, 1)
	acc = tl.dot(p.to(tl.float16), v.to(tl.float16), acc * alpha[:, None])
	return m_new, l_i, acc


@triton.jit
def _masked_tile(q, k_ptr, v_ptr, pt_row, n0, c1, qpos, m_i, l_i, acc, row_stride, kv_col, scale_log2, window, bits, blk,
				 D: tl.constexpr, PAGE: tl.constexpr, BLOCK: tl.constexpr, WIN: tl.constexpr):
	kp = n0 + tl.arange(0, BLOCK)
	kvalid = kp < c1
	page = tl.load(pt_row + kp // PAGE, mask=kvalid, other=0)
	row = (page.to(tl.int64) * PAGE + kp % PAGE) * row_stride + kv_col
	cols = tl.arange(0, D)[None, :]
	live = kvalid[:, None]
	k = tl.load((k_ptr + row)[:, None] + cols, mask=live, other=0.0)
	v = tl.load((v_ptr + row)[:, None] + cols, mask=live, other=0.0)
	return _attend_tile(q, k, v, m_i, l_i, acc, kp, qpos, kvalid, scale_log2, window, bits, blk, True, WIN)


@triton.jit
def _full_gqa_split_kernel(
	q_ptr, k_ptr, v_ptr, pt_ptr, seq_ptr, o_ptr, lse_ptr, pt_stride, row_stride, scale_log2, num_tokens, num_splits,
	window, anc_ptr, Q_LEN: tl.constexpr, GROUP_SIZE: tl.constexpr, NUM_Q_HEADS: tl.constexpr, D: tl.constexpr,
	PAGE: tl.constexpr, BLOCK: tl.constexpr, WIN: tl.constexpr = False, PDL: tl.constexpr = False, TREE: tl.constexpr = False,
):
	kvh = tl.program_id(0)
	split = tl.program_id(1)
	b = tl.program_id(2)
	ROWS: tl.constexpr = Q_LEN * GROUP_SIZE
	rows = tl.arange(0, ROWS)
	qi = rows // GROUP_SIZE
	head = kvh * GROUP_SIZE + rows % GROUP_SIZE
	tok = b * Q_LEN + qi
	out_row = (split * num_tokens + tok) * NUM_Q_HEADS + head
	if PDL:
		tl.extra.cuda.gdc_wait()
	end = tl.load(seq_ptr + b)
	if WIN:
		lo = tl.maximum(end - Q_LEN - window, 0)
		chunk = tl.cdiv(tl.cdiv(end - lo, num_splits), BLOCK) * BLOCK
		c0 = lo + split * chunk
		edge = c0 < end - 1 - window
		m0 = tl.where(edge, c0 + BLOCK, c0)
	else:
		chunk = tl.cdiv(tl.cdiv(end, num_splits), BLOCK) * BLOCK
		c0 = split * chunk
		m0 = c0
	c1 = tl.minimum(c0 + chunk, end)
	full_hi = tl.minimum(c1, end - Q_LEN + 1)
	e = m0 + tl.maximum(full_hi - m0, 0) // BLOCK * BLOCK
	pt_row = pt_ptr + b.to(tl.int64) * pt_stride
	page = tl.load(pt_row + (m0 + tl.arange(0, BLOCK)) // PAGE, mask=m0 + tl.arange(0, BLOCK) < e, other=0)
	if c0 >= end:
		tl.store(lse_ptr + out_row, tl.full([ROWS], float("-inf"), tl.float32))
		return
	d = tl.arange(0, D)
	q = tl.load(q_ptr + (tok * NUM_Q_HEADS + head).to(tl.int64)[:, None] * D + d[None, :])
	qpos = end - Q_LEN + qi
	bits = (2 << qi) - 1
	if TREE:
		bits = tl.load(anc_ptr + tok)
		qpos = end - Q_LEN - 1 + tl.extra.cuda.libdevice.popc(bits)
	m_i = tl.full([ROWS], -1.0e30, tl.float32)
	l_i = tl.zeros([ROWS], tl.float32)
	acc = tl.zeros([ROWS, D], tl.float32)
	kv_col = kvh * D
	if WIN:
		if edge:
			m_i, l_i, acc = _masked_tile(q, k_ptr, v_ptr, pt_row, c0, c1, qpos, m_i, l_i, acc, row_stride, kv_col,
										 scale_log2, window, bits, end - Q_LEN, D, PAGE, BLOCK, WIN)
	for n0 in range(m0, e, BLOCK):
		kp = n0 + tl.arange(0, BLOCK)
		row = (page.to(tl.int64) * PAGE + kp % PAGE) * row_stride + kv_col
		page = tl.load(pt_row + (kp + BLOCK) // PAGE, mask=kp + BLOCK < e, other=0)
		k = tl.load((k_ptr + row)[:, None] + d[None, :])
		v = tl.load((v_ptr + row)[:, None] + d[None, :])
		m_i, l_i, acc = _attend_tile(q, k, v, m_i, l_i, acc, kp, qpos, kp < c1, scale_log2, window, bits, 0, False, False)
	for n0 in range(e, c1, BLOCK):
		m_i, l_i, acc = _masked_tile(q, k_ptr, v_ptr, pt_row, n0, c1, qpos, m_i, l_i, acc, row_stride, kv_col,
									 scale_log2, window, bits, end - Q_LEN, D, PAGE, BLOCK, False)
	if PDL:
		tl.extra.cuda.gdc_launch_dependents()
	has = l_i > 0.0
	inv = tl.where(has, 1.0 / l_i, 0.0)
	tl.store(o_ptr + out_row.to(tl.int64)[:, None] * D + d[None, :], acc * inv[:, None])
	tl.store(lse_ptr + out_row, tl.where(has, m_i * scale_log2 + tl.math.log2(l_i), float("-inf")))


@triton.jit
def _norm_gate_cuh(x, g, eps):
	x8, col, s = tl.reshape(x, (8, 8)), tl.arange(0, 8)[None, :], tl.zeros([8], tl.float32)
	for e in tl.static_range(8):
		v = tl.sum(tl.where(col == e, x8, 0.0), 1)
		s = tl.fma(v, v, s)
	s = tl.sum(tl.reshape(s, (2, 4)), 0)
	s = tl.sum(tl.reshape(s, (2, 2)), 0)
	s = tl.sum(tl.reshape(s, (1, 2)), 1)
	rstd = tl.inline_asm_elementwise("rsqrt.approx.f32 $0, $1;", "=f,f", [tl.fma(s, 0.015625, eps)], tl.float32, True, 1)
	sig = tl.inline_asm_elementwise("{.reg .f32 t, u; mul.f32 t, $1, 0fBFB8AA3B; ex2.approx.f32 t, t; add.f32 t, t, 0f3F800000; "
									"mov.f32 u, 0f3F800000; div.approx.f32 $0, u, t;}", "=f,f", [g], tl.float32, True, 1)
	return x * rstd * sig


@triton.jit
def _combine_norm_gate_kernel(
	o_ptr, lse_ptr, gate_ptr, out_ptr, gate_stride, num_rows, num_splits, eps, NUM_Q_HEADS: tl.constexpr,
	D: tl.constexpr, BLOCK_S: tl.constexpr, PDL: tl.constexpr = False, NORM_GATE: tl.constexpr = True, RELEASE: tl.constexpr = False, EXACT: tl.constexpr = False,
):
	row = tl.program_id(0)
	sp = tl.arange(0, BLOCK_S)
	d = tl.arange(0, D)
	live = sp < num_splits
	tok = row // NUM_Q_HEADS
	head = row % NUM_Q_HEADS
	if PDL:
		tl.extra.cuda.gdc_wait()
	if RELEASE:
		tl.extra.cuda.gdc_launch_dependents()
	if NORM_GATE:
		g = tl.load(gate_ptr + tok.to(tl.int64) * gate_stride + head * D + d).to(tl.float32)
	lse = tl.load(lse_ptr + sp * num_rows + row, mask=live, other=float("-inf"))
	mx = tl.max(lse, 0)
	w = tl.math.exp2(lse - tl.where(mx == float("-inf"), 0.0, mx))
	o = tl.load(o_ptr + (sp.to(tl.int64) * num_rows + row)[:, None] * D + d[None, :], mask=(live & (w > 0.0))[:, None], other=0.0)
	wsum = tl.sum(w, 0)
	acc = tl.sum(w[:, None] * o, 0)
	x = (acc * tl.where(wsum > 0.0, 1.0 / wsum, 0.0)).to(tl.bfloat16).to(tl.float32)
	if NORM_GATE and EXACT:
		x = _norm_gate_cuh(x, g, eps)
	elif NORM_GATE:
		rstd = tl.math.rsqrt(tl.sum(x * x, 0) / D + eps)
		x = x * rstd * tl.sigmoid(g)
	tl.store(out_ptr + row.to(tl.int64) * D + d, x.to(tl.bfloat16))


def supported(*, head_dim, num_q_heads, num_kv_heads, q_len, page_size):
	rows = q_len * GROUP
	return (
		head_dim in (64, 128) and num_q_heads == num_kv_heads * GROUP and 16 <= rows <= 128 and rows & (rows - 1) == 0
		and page_size > 0 and page_size & (page_size - 1) == 0
	)


def num_splits_for(*, batch, num_kv_heads, num_sms, window_keys=0):
	if window_keys:
		return max(1, min(3 * num_sms // max(1, batch * num_kv_heads), -(-window_keys // BLOCK_N)))
	for waves in (1, 2, 3):
		splits = min(4 * waves * num_sms // max(1, batch * num_kv_heads), 128)
		if splits * batch * num_kv_heads >= 3.8 * waves * num_sms or splits == 128:
			return splits
	return max(1, min(4 * num_sms // max(1, batch * num_kv_heads), 128))


@cache_once
def _carveout_max_shared(function):
	return ctypes.CDLL("libcuda.so.1").cuFuncSetAttribute(ctypes.c_void_p(function), 9, 100)


def full_gqa_attention_norm_gate(
	q, k_cache, v_cache, page_table,
	cache_seqlens, gate, *, num_q_heads, num_kv_heads, q_len,
	page_size, softmax_scale, eps, num_sms, window_left=-1, out=None, tree=None, exact=False,
):
	pdl = {"PDL": True, "launch_pdl": True} if window_left >= 0 and is_arch_support_pdl() else {}
	tokens, d = q.shape[0], q.shape[-1]
	batch = cache_seqlens.shape[0]
	num_splits = num_splits_for(batch=batch, num_kv_heads=num_kv_heads, num_sms=num_sms, window_keys=window_left + q_len if window_left >= 0 else 0)
	q = q.contiguous()
	rows_k = k_cache.view(-1, num_kv_heads * d)
	rows_v = v_cache.view(-1, num_kv_heads * d)
	o_part = q.new_empty((num_splits, tokens, num_q_heads, d), dtype=torch.float32)
	lse_part = o_part.new_empty((num_splits, tokens, num_q_heads))
	out = q.new_empty((tokens, num_q_heads * d), dtype=torch.bfloat16) if out is None else out
	_full_gqa_split_kernel[(num_kv_heads, num_splits, batch)](
		q, rows_k, rows_v, page_table, cache_seqlens, o_part, lse_part, page_table.stride(0), rows_k.stride(0), softmax_scale * LOG2E, tokens, num_splits,
		window_left, cache_seqlens if tree is None else tree, Q_LEN=q_len, GROUP_SIZE=GROUP, NUM_Q_HEADS=num_q_heads, D=d, PAGE=page_size, BLOCK=BLOCK_N,
		WIN=window_left >= 0, TREE=tree is not None, num_warps=4, num_stages=4, **pdl,
	)
	num_rows = tokens * num_q_heads
	release = bool(pdl) and gate is not None and tokens <= 64 and not exact
	combine = _combine_norm_gate_kernel[(num_rows,)](
		o_part, lse_part, out if gate is None else gate, out, 0 if gate is None else gate.stride(0), num_rows, num_splits, eps,
		NUM_Q_HEADS=num_q_heads, D=d, BLOCK_S=triton.next_power_of_2(num_splits), NORM_GATE=gate is not None, RELEASE=release, EXACT=exact, num_warps=1, **pdl,
	)
	if release:
		_carveout_max_shared(combine.function)
	return out
