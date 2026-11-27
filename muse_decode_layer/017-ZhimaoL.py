# okc: problem=muse_decode_layer
# Attribution: the MoE kernel used for T 17..512 is derived from vjeux/okc-2026 (Copyright vjeux, Apache-2.0) and substantially modified here (deterministic split-unit FP32 summation, fused pre-expert norm, extension to T 17..56, a fix for a no-local-route hang, layer integration). The KPERM3 weight layout and the T >= 192 boundary-norm layout follow ideas from alygg77/okc-muse-spark-kernels commit 6cae49a6 (Copyright 2026 alygg77, Apache-2.0) and vjeux/okc-2026. The T <= 32 boundary norm reproduces the reduction order of SGLang's muse_spark_norm_residual_cluster kernel (Apache-2.0) so that its numerics match the baseline. All other kernels in this file are our own work. This file is licensed under the Apache License 2.0.
import math
import types
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
import concurrent.futures as _lv_cf
import threading as _lv_th
import os as _lv_os
_lv_os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
_LV_WORKERS = min(12, max(4, _lv_os.cpu_count() or 4))
_LV_DEFERRED = []
class _LvExt:
	_pool = _lv_cf.ThreadPoolExecutor(max_workers=_LV_WORKERS)
	def __init__(self, **kw):
		self._kw = kw
		self._f = None
		_LV_DEFERRED.append(self)
	def _start(self):
		if self._f is None:
			self._f = _LvExt._pool.submit(load_inline, **self._kw)
			_LV_FUTS.append(self._f)
	def __getattr__(self, name):
		self._start()
		return getattr(self._f.result(), name)
_LV_FUTS = []
_LV_FN = {}
_LV_PAIR = []
def _lv_main():
	return _lv_th.current_thread() is _lv_th.main_thread()
def _lv_submit(fn):
	_LV_FN[fn.__name__] = f_ = _LvExt._pool.submit(fn)
	_LV_FUTS.append(f_)
def _lv_wait_fn(name):
	f_ = _LV_FN.get(name)
	if f_ is not None and _lv_main():
		f_.result()
def _lv_pair():
	if _LV_PAIR or not _lv_main():
		return
	_LV_PAIR.extend(_LvExt._pool.submit(fn_) for fn_ in (_svsd_ext,))
	for f_ in _LV_PAIR:
		f_.result()
from triton.tools.tensor_descriptor import TensorDescriptor
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.norm_residual import (
	_cluster_num_threads as _sgl_bnd_threads,
	cluster_size_for_num_tokens as _sgl_bnd_cluster,
	fused_norm_residual as _sgl_bnd_kernel,
)
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
	_post_expert_norm_weighted_sum_kernel,
	fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
	MuseSpark1xNormPreservingResidualConnection,
	MuseSpark1xRMSNorm,
	MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
SW_ATTN_V3_SLIDE = True
SW_ATTN_FSB1 = True
SW_ATTN_FI = True
SW_PRE_NORM = True
SW_ROUTER_SMALL = True
SW_BND_CLUSTER = True
SW_PROJ_G12 = True
SW_PJ = True
SW_ROUTER_MID = True
SW_ROUTER_CHAIN = True
SW_RTK = True
SW_M3 = True
SW_FFN1 = True
HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROUTER_MULT = 0.1767766952966369
ROUTE_EPS = 1e-15
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_THETA = 500_000.0
ROUTER_FP32_MAX_TOKENS = 8
LOG2E = 1.4426950408889634
@triton.jit
def _qkv_fuse_kernel(
	qkv_ptr,
	q_out_ptr,
	k_cache_ptr,
	v_cache_ptr,
	pos_ptr,
	loc_ptr,
	k_scale_ptr,
	v_scale_ptr,
	inv_freq_ptr,
	stride_qkv,
	HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
	ROPE: tl.constexpr, EPS: tl.constexpr,
):
	t = tl.program_id(0)
	h = tl.program_id(1)
	i = tl.arange(0, D // 2)
	base = qkv_ptr + t.to(tl.int64) * stride_qkv + h * D
	xe = tl.load(base + 2 * i).to(tl.float32)
	xo = tl.load(base + 2 * i + 1).to(tl.float32)
	if h < HQ + HKV:
		ssq = (tl.sum(xe * xe, 0) + tl.sum(xo * xo, 0)) / D
		r = tl.math.rsqrt(ssq + EPS)
		xe = xe * r
		xo = xo * r
		if ROPE:
			pos = tl.load(pos_ptr + t).to(tl.float32)
			ang = pos * tl.load(inv_freq_ptr + i)
			cos = tl.cos(ang)
			sin = tl.sin(ang)
			re = xe * cos - xo * sin
			xo = xe * sin + xo * cos
			xe = re
	if h < HQ:
		out = q_out_ptr + t.to(tl.int64) * (HQ * D) + h * D
		tl.store(out + 2 * i, xe.to(q_out_ptr.dtype.element_ty))
		tl.store(out + 2 * i + 1, xo.to(q_out_ptr.dtype.element_ty))
	else:
		loc = tl.load(loc_ptr + t).to(tl.int64)
		if h < HQ + HKV:
			scale = tl.load(k_scale_ptr)
			out = k_cache_ptr + loc * (HKV * D) + (h - HQ) * D
		else:
			scale = tl.load(v_scale_ptr)
			out = v_cache_ptr + loc * (HKV * D) + (h - HQ - HKV) * D
		xe = xe / scale
		xo = xo / scale
		tl.store(out + 2 * i, xe.to(k_cache_ptr.dtype.element_ty))
		tl.store(out + 2 * i + 1, xo.to(k_cache_ptr.dtype.element_ty))
@triton.jit
def _router_top8_kernel(
	part_ptr,
	bias_ptr,
	ls_ptr,
	ids_ptr, w_ptr, lids_ptr,
	T, mult, eps,
	NE: tl.constexpr, SK: tl.constexpr, TOPK: tl.constexpr,
	LOCAL: tl.constexpr, BT: tl.constexpr,
):
	pid = tl.program_id(0)
	rows = pid * BT + tl.arange(0, BT)
	cols = tl.arange(0, NE)
	mask_r = rows < T
	logits = tl.zeros((BT, NE), dtype=tl.float32)
	for s in range(SK):
		logits += tl.load(part_ptr + s * T * NE + rows[:, None] * NE + cols[None, :],
						  mask=mask_r[:, None], other=0.0)
	scores = tl.sigmoid(logits * mult)
	biased = scores + tl.load(bias_ptr + cols)[None, :]
	ls = tl.load(ls_ptr).to(tl.int32)
	slot = tl.arange(0, TOPK)
	ids = tl.zeros((BT, TOPK), dtype=tl.int32)
	picked = tl.zeros((BT, TOPK), dtype=tl.float32)
	for j in tl.static_range(TOPK):
		arg = tl.argmax(biased, axis=1).to(tl.int32)
		sc = tl.sum(tl.where(cols[None, :] == arg[:, None], scores, 0.0), axis=1)
		ids = tl.where(slot[None, :] == j, arg[:, None], ids)
		picked = tl.where(slot[None, :] == j, sc[:, None], picked)
		biased = tl.where(cols[None, :] == arg[:, None], -1e30, biased)
	weights = picked / (tl.sum(picked, axis=1)[:, None] + eps)
	lid = (ids - ls + NE) % NE
	lid = tl.where(lid < LOCAL, lid, -1)
	off = rows[:, None] * TOPK + slot[None, :]
	tl.store(ids_ptr + off, ids, mask=mask_r[:, None])
	tl.store(w_ptr + off, weights, mask=mask_r[:, None])
	tl.store(lids_ptr + off, lid, mask=mask_r[:, None])
@triton.jit
def _unpool_slice_kernel(
	x_ptr,
	w_ptr,
	out_ptr,
	T, K, stride_out,
	BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
	pid_n = tl.program_id(0)
	rows = tl.arange(0, BT)
	cols = pid_n * BN + tl.arange(0, BN)
	acc = tl.zeros((BT, BN), dtype=tl.float32)
	for kk in range(0, K, BK):
		ko = kk + tl.arange(0, BK)
		a = tl.load(x_ptr + rows[:, None] * K + ko[None, :], mask=rows[:, None] < T, other=0.0)
		b = tl.load(w_ptr + cols[:, None] * K + ko[None, :])
		acc = tl.dot(a, tl.trans(b), acc)
	tl.store(out_ptr + rows[:, None] * stride_out + cols[None, :],
			 acc.to(out_ptr.dtype.element_ty), mask=rows[:, None] < T)
@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, out_ptr, N, EPS,
					BLOCK: tl.constexpr):
	row = tl.program_id(0)
	offs = tl.arange(0, BLOCK)
	m = offs < N
	x = tl.load(x_ptr + row * N + offs, mask=m, other=0.0).to(tl.float32)
	rms = tl.rsqrt(tl.sum(x * x) / N + EPS)
	w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
	tl.store(out_ptr + row * N + offs, (x * rms * w).to(tl.bfloat16), mask=m)
@triton.jit
def _router_fused(x_ptr, hi_ptr, lo_ptr, out_ptr, M,
				  N: tl.constexpr, K: tl.constexpr,
				  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
				  SPLIT_K: tl.constexpr):
	pid_n = tl.program_id(0)
	pid_k = tl.program_id(1)
	k_per = K // SPLIT_K
	k_start = pid_k * k_per
	offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
	offs_m = tl.arange(0, BLOCK_M)
	m_mask = offs_m < M
	acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
	for k0 in range(k_start, k_start + k_per, BLOCK_K):
		offs_k = k0 + tl.arange(0, BLOCK_K)
		x_t = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
					  mask=m_mask[:, None], other=0.0)
		wh = tl.load(hi_ptr + offs_n[:, None] * K + offs_k[None, :])
		wl = tl.load(lo_ptr + offs_n[:, None] * K + offs_k[None, :])
		acc += tl.dot(x_t, tl.trans(wh), out_dtype=tl.float32)
		acc += tl.dot(x_t, tl.trans(wl), out_dtype=tl.float32)
	tl.atomic_add(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
				  mask=m_mask[:, None])
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
RMS_EPS = 1e-5
FP8 = torch.float8_e4m3fn
LOG2E = 1.4426950408889634
@triton.jit
def _fcos(ang):
	a64 = ang.to(tl.float64)
	r = (a64 - 6.283185307179586 * tl.floor(a64 * 0.15915494309189535 + 0.5)).to(tl.float32)
	return tl.inline_asm_elementwise("cos.approx.ftz.f32 $0, $1;", "=r,r", [r], dtype=tl.float32,
									 is_pure=True, pack=1)
@triton.jit
def _fsin(ang):
	a64 = ang.to(tl.float64)
	r = (a64 - 6.283185307179586 * tl.floor(a64 * 0.15915494309189535 + 0.5)).to(tl.float32)
	return tl.inline_asm_elementwise("sin.approx.ftz.f32 $0, $1;", "=r,r", [r], dtype=tl.float32,
									 is_pure=True, pack=1)
_NORMS = {}
_ROPE = {}
ROPE_POSITIONS = 1 << 21
def _qk_norm(hq, hkv, d):
	key = (hq, hkv, d)
	if key not in _NORMS:
		_NORMS[key] = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=RMS_EPS)
	return _NORMS[key]
def _cos_sin(theta, d, device):
	cache = _ROPE.get(theta)
	if cache is None:
		inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
		freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
		cache = _ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
	return cache
def _full_fa3(data, cfg, table=None):
	batch, length = cfg["batch"], cfg["q_len"]
	hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
	tokens = batch * length
	qkv = data["qkv"].view(tokens, -1)
	device = qkv.device
	if cfg["rope_theta"]:
		q, k = _qk_norm(hq, hkv, d)(qkv, data["positions"], _cos_sin(cfg["rope_theta"], d, device))
	else:
		q, k = _qk_norm(hq, hkv, d)(qkv)
	v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
	k_cache, v_cache = data["k_cache"], data["v_cache"]
	scaled = cfg["kv_scale"] != 1.0
	k = k.reshape(tokens, hkv * d)
	if scaled:
		k, v = k / data["k_scale"], v / data["v_scale"]
	store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
				k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
				data["cache_loc"], reserved_skip_index=-1)
	window = cfg["window"]
	descale = {}
	if scaled:
		descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
					   v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
	out = flash_attn_with_kvcache(
		q=q.view(tokens, hq, d).to(FP8),
		k_cache=k_cache,
		v_cache=v_cache,
		page_table=data["page_table"] if table is None else table,
		cache_seqlens=data["cache_seqlens"],
		cu_seqlens_q=data["cu_seqlens_q"],
		max_seqlen_q=length,
		softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
		causal=True,
		window_size=(window - 1, 0) if window else (-1, -1),
		scheduler_metadata=data["scheduler_metadata"],
		**descale,
	)
	if isinstance(out, tuple):
		out = out[0]
	gate = qkv[:, (hq + 2 * hkv) * d:]
	o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=RMS_EPS,
					  has_norm=True)
	return o.view(batch, length, hq * d)
@triton.jit
def _sliding_prep(
	qkv_ptr, q_ws_ptr, k_cache_ptr, v_cache_ptr,
	cache_loc_ptr, seq_lens_ptr,
	qkv_stride,
	rcp_k_scale, rcp_v_scale, qk_factor, rope_coef,
	EPS: tl.constexpr,
	L: tl.constexpr, GROUP: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
	GROUP_Q: tl.constexpr, HKV_Q: tl.constexpr,
	HAS_ROPE: tl.constexpr, D: tl.constexpr, BLOCK_R: tl.constexpr,
):
	t = tl.program_id(0)
	b = t // L
	l = t % L
	seq = tl.load(seq_lens_ptr + b)
	pos = seq + l
	offs_r = tl.arange(0, BLOCK_R)
	offs_d = tl.arange(0, D)
	R: tl.constexpr = HQ + 2 * HKV
	rmask = offs_r < R
	is_q = offs_r < HQ
	is_v = (offs_r >= HQ + HKV) & rmask
	base = qkv_ptr + t * qkv_stride + offs_r[:, None] * D
	x = tl.load(base + offs_d[None, :], mask=rmask[:, None], other=0.).to(tl.float32)
	rn = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
	rn = tl.where(is_q, rn * qk_factor, rn)
	rn = tl.where(is_v, 1.0, rn)
	y = x * rn[:, None]
	if HAS_ROPE:
		inv_freq = tl.exp2((offs_d // 2).to(tl.float32) * rope_coef)
		sign = tl.where(offs_d % 2 == 0, -1.0, 1.0)
		xp = tl.load(base + (offs_d[None, :] ^ 1), mask=rmask[:, None], other=0.).to(tl.float32)
		ang = pos.to(tl.float32) * inv_freq
		rot = (x * _fcos(ang)[None, :] + xp * sign[None, :] * _fsin(ang)[None, :]) * rn[:, None]
		y = tl.where(is_v[:, None], y, rot)
	q_rows = (b * HKV_Q + offs_r // GROUP_Q) * (L * GROUP_Q) + l * GROUP_Q + offs_r % GROUP_Q
	tl.store(q_ws_ptr + q_rows[:, None] * D + offs_d[None, :], y.to(tl.bfloat16), mask=is_q[:, None])
	loc = tl.load(cache_loc_ptr + t)
	kv_head = tl.where(is_v, offs_r - HQ - HKV, offs_r - HQ)
	kv_off = loc.to(tl.int64) * (HKV * D) + kv_head * D
	k8 = (y * rcp_k_scale).to(tl.float8e4nv)
	v8 = (y * rcp_v_scale).to(tl.float8e4nv)
	is_k = rmask & (offs_r >= HQ) & (offs_r < HQ + HKV)
	tl.store(k_cache_ptr + kv_off[:, None] + offs_d[None, :], k8, mask=is_k[:, None])
	tl.store(v_cache_ptr + kv_off[:, None] + offs_d[None, :], v8, mask=is_v[:, None])
@triton.jit
def _sliding_split(
	q_ws_ptr, k_cache_ptr, v_cache_ptr,
	seq_lens_ptr, page_table_ptr,
	ws_acc_ptr, ws_m_ptr, ws_l_ptr,
	pt_stride,
	alpha_log2e,
	L: tl.constexpr, GROUP: tl.constexpr, HKV: tl.constexpr,
	WINDOW: tl.constexpr, PAGE: tl.constexpr,
	S: tl.constexpr, CHUNK: tl.constexpr,
	D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
	pid = tl.program_id(0)
	b = pid // (HKV * S)
	h = (pid // S) % HKV
	s = pid % S
	LG: tl.constexpr = L * GROUP
	offs_m = tl.arange(0, BLOCK_M)
	offs_d = tl.arange(0, D)
	row_ok = offs_m < LG
	l_r = tl.minimum(offs_m // GROUP, L - 1)
	seq = tl.load(seq_lens_ptr + b)
	pos_r = seq + l_r
	lo_r = pos_r - (WINDOW - 1)
	q = tl.load(q_ws_ptr + ((b * HKV + h) * LG + offs_m)[:, None] * D + offs_d[None, :],
				mask=row_ok[:, None], other=0.)
	m_i = tl.full([BLOCK_M], -1e30, tl.float32)
	l_i = tl.zeros([BLOCK_M], tl.float32)
	acc = tl.zeros([BLOCK_M, D], tl.float32)
	n0 = tl.maximum(seq - (WINDOW - 1), 0)
	hi = seq + L
	slice_lo = n0 + s * CHUNK
	slice_hi = tl.minimum(hi, slice_lo + CHUNK)
	offs_n = slice_lo + tl.arange(0, BLOCK_N)
	nm = offs_n < slice_hi
	if PAGE == 1:
		phys = tl.load(page_table_ptr + b * pt_stride + offs_n, mask=nm, other=0)
	else:
		pg = tl.load(page_table_ptr + b * pt_stride + offs_n // PAGE, mask=nm, other=0)
		phys = pg * PAGE + offs_n % PAGE
	row64 = phys.to(tl.int64) * (HKV * D) + h * D
	kc = tl.load(k_cache_ptr + row64[:, None] + offs_d[None, :], mask=nm[:, None], other=0.)
	vc = tl.load(v_cache_ptr + row64[:, None] + offs_d[None, :], mask=nm[:, None], other=0.)
	n_iters = tl.cdiv(slice_hi - slice_lo, BLOCK_N)
	for i in range(n_iters):
		offs_nn = offs_n + BLOCK_N
		nmn = offs_nn < slice_hi
		if PAGE == 1:
			physn = tl.load(page_table_ptr + b * pt_stride + offs_nn, mask=nmn, other=0)
		else:
			pgn = tl.load(page_table_ptr + b * pt_stride + offs_nn // PAGE, mask=nmn, other=0)
			physn = pgn * PAGE + offs_nn % PAGE
		row64n = physn.to(tl.int64) * (HKV * D) + h * D
		kcn = tl.load(k_cache_ptr + row64n[:, None] + offs_d[None, :], mask=nmn[:, None], other=0.)
		vcn = tl.load(v_cache_ptr + row64n[:, None] + offs_d[None, :], mask=nmn[:, None], other=0.)
		sc = tl.dot(q, tl.trans(kc.to(tl.bfloat16))) * alpha_log2e
		vis = nm[None, :] & (offs_n[None, :] >= lo_r[:, None]) & (offs_n[None, :] <= pos_r[:, None])
		sc = tl.where(vis, sc, -float("inf"))
		m_new = tl.maximum(m_i, tl.max(sc, 1))
		p = tl.exp2(sc - m_new[:, None])
		corr = tl.exp2(m_i - m_new)
		l_i = l_i * corr + tl.sum(p, 1)
		acc = acc * corr[:, None] + tl.dot(p.to(tl.bfloat16), vc.to(tl.bfloat16))
		m_i = m_new
		offs_n, nm, kc, vc = offs_nn, nmn, kcn, vcn
	pbase = pid * LG
	tl.store(ws_m_ptr + pbase + offs_m, m_i, mask=row_ok)
	tl.store(ws_l_ptr + pbase + offs_m, l_i, mask=row_ok)
	tl.store(ws_acc_ptr + (pbase + offs_m)[:, None] * D + offs_d[None, :], acc, mask=row_ok[:, None])
@triton.jit
def _sliding_split_merged(
	q_ws_ptr, k_cache_ptr, v_cache_ptr,
	seq_lens_ptr, page_table_ptr,
	ws_acc_ptr, ws_m_ptr, ws_l_ptr,
	pt_stride,
	alpha_log2e,
	L: tl.constexpr, GROUP: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
	WINDOW: tl.constexpr, PAGE: tl.constexpr,
	S: tl.constexpr, CHUNK: tl.constexpr,
	D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
	pid = tl.program_id(0)
	b = pid // S
	s = pid % S
	LG: tl.constexpr = L * HQ
	WK: tl.constexpr = HKV * D
	offs_m = tl.arange(0, BLOCK_M)
	offs_d = tl.arange(0, D)
	row_ok = offs_m < LG
	l_r = tl.minimum(offs_m // HQ, L - 1)
	hd = (offs_m % HQ) // GROUP
	seq = tl.load(seq_lens_ptr + b)
	pos_r = seq + l_r
	lo_r = pos_r - (WINDOW - 1)
	q = tl.load(q_ws_ptr + (b * LG + offs_m)[:, None] * D + offs_d[None, :],
				mask=row_ok[:, None], other=0.)
	m_i = tl.full([BLOCK_M], -1e30, tl.float32)
	l_i = tl.zeros([BLOCK_M], tl.float32)
	acc = tl.zeros([BLOCK_M, D], tl.float32)
	n0 = tl.maximum(seq - (WINDOW - 1), 0)
	hi = seq + L
	slice_lo = n0 + s * CHUNK
	slice_hi = tl.minimum(hi, slice_lo + CHUNK)
	for n in range(slice_lo, slice_hi, BLOCK_N):
		offs_n = n + tl.arange(0, BLOCK_N)
		nm = offs_n < slice_hi
		if PAGE == 1:
			phys = tl.load(page_table_ptr + b * pt_stride + offs_n, mask=nm, other=0)
		else:
			pg = tl.load(page_table_ptr + b * pt_stride + offs_n // PAGE, mask=nm, other=0)
			phys = pg * PAGE + offs_n % PAGE
		row64 = phys.to(tl.int64) * WK
		sc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
		for hh in tl.static_range(HKV):
			kh = tl.load(k_cache_ptr + row64[:, None] + hh * D + offs_d[None, :],
						 mask=nm[:, None], other=0.)
			sch = tl.dot(q, tl.trans(kh.to(tl.bfloat16)))
			sc = tl.where(hd[:, None] == hh, sch, sc)
		sc = sc * alpha_log2e
		vis = nm[None, :] & (offs_n[None, :] >= lo_r[:, None]) & (offs_n[None, :] <= pos_r[:, None])
		sc = tl.where(vis, sc, -float("inf"))
		m_new = tl.maximum(m_i, tl.max(sc, 1))
		p = tl.exp2(sc - m_new[:, None])
		corr = tl.exp2(m_i - m_new)
		l_i = l_i * corr + tl.sum(p, 1)
		acc = acc * corr[:, None]
		for hh in tl.static_range(HKV):
			vh = tl.load(v_cache_ptr + row64[:, None] + hh * D + offs_d[None, :],
						 mask=nm[:, None], other=0.)
			ph = tl.where(hd[:, None] == hh, p, 0.).to(tl.bfloat16)
			acc += tl.dot(ph, vh.to(tl.bfloat16))
		m_i = m_new
	pbase = pid * LG
	tl.store(ws_m_ptr + pbase + offs_m, m_i, mask=row_ok)
	tl.store(ws_l_ptr + pbase + offs_m, l_i, mask=row_ok)
	tl.store(ws_acc_ptr + (pbase + offs_m)[:, None] * D + offs_d[None, :], acc, mask=row_ok[:, None])
@triton.jit
def _sliding_decode_split(
	qkv_ptr, k_cache_ptr, v_cache_ptr,
	cache_loc_ptr, seq_lens_ptr, page_table_ptr,
	ws_acc_ptr, ws_m_ptr, ws_l_ptr,
	qkv_stride, pt_stride,
	alpha_log2e, rcp_k_scale, rcp_v_scale, qk_factor, rope_coef,
	EPS: tl.constexpr,
	GROUP: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
	WINDOW: tl.constexpr, PAGE: tl.constexpr, HAS_ROPE: tl.constexpr,
	S: tl.constexpr, CHUNK: tl.constexpr,
	D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr,
):
	pid = tl.program_id(0)
	b = pid // S
	s = pid % S
	offs_m = tl.arange(0, BLOCK_M)
	offs_d = tl.arange(0, D)
	row_ok = offs_m < HQ
	hd = offs_m // GROUP
	seq = tl.load(seq_lens_ptr + b)
	base_q = qkv_ptr + b * qkv_stride + offs_m[:, None] * D
	x = tl.load(base_q + offs_d[None, :], mask=row_ok[:, None], other=0.).to(tl.float32)
	rn = tl.rsqrt(tl.sum(x * x, 1) / D + EPS) * qk_factor
	if HAS_ROPE:
		inv_freq = tl.exp2((offs_d // 2).to(tl.float32) * rope_coef)
		sign = tl.where(offs_d % 2 == 0, -1.0, 1.0)
		xp = tl.load(base_q + (offs_d[None, :] ^ 1), mask=row_ok[:, None], other=0.).to(tl.float32)
		ang = seq.to(tl.float32) * inv_freq
		cosv = _fcos(ang)
		sinv = _fsin(ang) * sign
		q = (x * cosv[None, :] + xp * sinv[None, :]) * rn[:, None]
	else:
		q = x * rn[:, None]
	q = q.to(tl.bfloat16)
	m_i = tl.full([BLOCK_M], -1e30, tl.float32)
	l_i = tl.zeros([BLOCK_M], tl.float32)
	acc = tl.zeros([BLOCK_M, D], tl.float32)
	WK: tl.constexpr = HKV * D
	n0 = tl.maximum(seq - (WINDOW - 1), 0)
	slice_lo = n0 + s * CHUNK
	slice_hi = tl.minimum(seq, slice_lo + CHUNK)
	for n in range(slice_lo, slice_hi, BLOCK_N):
		offs_n = n + tl.arange(0, BLOCK_N)
		nm = offs_n < slice_hi
		if PAGE == 1:
			phys = tl.load(page_table_ptr + b * pt_stride + offs_n, mask=nm, other=0)
		else:
			pg = tl.load(page_table_ptr + b * pt_stride + offs_n // PAGE, mask=nm, other=0)
			phys = pg * PAGE + offs_n % PAGE
		row64 = phys.to(tl.int64) * WK
		sc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
		for hh in tl.static_range(HKV):
			kh = tl.load(k_cache_ptr + row64[:, None] + hh * D + offs_d[None, :],
						 mask=nm[:, None], other=0.)
			sch = tl.dot(q, tl.trans(kh.to(tl.bfloat16)))
			sc = tl.where(hd[:, None] == hh, sch, sc)
		sc = tl.where(nm[None, :], sc * alpha_log2e, -float("inf"))
		m_new = tl.maximum(m_i, tl.max(sc, 1))
		p = tl.exp2(sc - m_new[:, None])
		corr = tl.exp2(m_i - m_new)
		l_i = l_i * corr + tl.sum(p, 1)
		acc = acc * corr[:, None]
		for hh in tl.static_range(HKV):
			vh = tl.load(v_cache_ptr + row64[:, None] + hh * D + offs_d[None, :],
						 mask=nm[:, None], other=0.)
			ph = tl.where(hd[:, None] == hh, p, 0.).to(tl.bfloat16)
			acc += tl.dot(ph, vh.to(tl.bfloat16))
		m_i = m_new
	if s == 0:
		offs_h = tl.arange(0, BLOCK_H)
		hm = offs_h < HKV
		base_k = qkv_ptr + b * qkv_stride + (HQ + offs_h)[:, None] * D
		kx = tl.load(base_k + offs_d[None, :], mask=hm[:, None], other=0.).to(tl.float32)
		krn = tl.rsqrt(tl.sum(kx * kx, 1) / D + EPS)
		if HAS_ROPE:
			kxp = tl.load(base_k + (offs_d[None, :] ^ 1), mask=hm[:, None], other=0.).to(tl.float32)
			kn = (kx * cosv[None, :] + kxp * sinv[None, :]) * krn[:, None]
		else:
			kn = kx * krn[:, None]
		k8 = (kn * rcp_k_scale).to(tl.float8e4nv)
		loc = tl.load(cache_loc_ptr + b)
		kvbase = loc.to(tl.int64) * WK + offs_h[:, None] * D
		tl.store(k_cache_ptr + kvbase + offs_d[None, :], k8, mask=hm[:, None])
		vx = tl.load(qkv_ptr + b * qkv_stride + ((HQ + HKV + offs_h)[:, None] * D) + offs_d[None, :],
					 mask=hm[:, None], other=0.).to(tl.float32)
		v8 = (vx * rcp_v_scale).to(tl.float8e4nv)
		tl.store(v_cache_ptr + kvbase + offs_d[None, :], v8, mask=hm[:, None])
		k8f = k8.to(tl.float32)
		v8f = v8.to(tl.float32)
		s_new = tl.zeros([BLOCK_M], tl.float32)
		v_sel = tl.zeros([BLOCK_M, D], tl.float32)
		for hh in tl.static_range(HKV):
			onek = tl.sum(tl.where(offs_h[:, None] == hh, k8f, 0.), 0)
			onev = tl.sum(tl.where(offs_h[:, None] == hh, v8f, 0.), 0)
			sh = tl.sum(q.to(tl.float32) * onek[None, :], 1) * alpha_log2e
			s_new = tl.where(hd == hh, sh, s_new)
			v_sel = tl.where((hd == hh)[:, None], onev[None, :], v_sel)
		m_new = tl.maximum(m_i, s_new)
		p1 = tl.exp2(s_new - m_new)
		corr = tl.exp2(m_i - m_new)
		l_i = l_i * corr + p1
		acc = acc * corr[:, None] + p1[:, None] * v_sel
		m_i = m_new
	pbase = pid * HQ
	tl.store(ws_m_ptr + pbase + offs_m, m_i, mask=row_ok)
	tl.store(ws_l_ptr + pbase + offs_m, l_i, mask=row_ok)
	tl.store(ws_acc_ptr + (pbase + offs_m)[:, None] * D + offs_d[None, :], acc, mask=row_ok[:, None])
@triton.jit
def _sliding_fused(
	q_ws_ptr, k_cache_ptr, v_cache_ptr,
	seq_lens_ptr, page_table_ptr,
	ws_acc_ptr, ws_m_ptr, ws_l_ptr, counter_ptr,
	qkv_ptr, out_ptr,
	pt_stride, qkv_stride, out_stride, gate_col0,
	alpha_log2e, v_scale,
	EPS: tl.constexpr,
	L: tl.constexpr, GROUP: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
	WINDOW: tl.constexpr, PAGE: tl.constexpr,
	S: tl.constexpr, CHUNK: tl.constexpr, BLOCK_S: tl.constexpr,
	D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
	pid = tl.program_id(0)
	b = pid // S
	s = pid % S
	LG: tl.constexpr = L * HQ
	WK: tl.constexpr = HKV * D
	offs_m = tl.arange(0, BLOCK_M)
	offs_d = tl.arange(0, D)
	row_ok = offs_m < LG
	l_r = tl.minimum(offs_m // HQ, L - 1)
	hd = (offs_m % HQ) // GROUP
	seq = tl.load(seq_lens_ptr + b)
	pos_r = seq + l_r
	lo_r = pos_r - (WINDOW - 1)
	q = tl.load(q_ws_ptr + (b * LG + offs_m)[:, None] * D + offs_d[None, :],
				mask=row_ok[:, None], other=0.)
	m_i = tl.full([BLOCK_M], -1e30, tl.float32)
	l_i = tl.zeros([BLOCK_M], tl.float32)
	acc = tl.zeros([BLOCK_M, D], tl.float32)
	n0 = tl.maximum(seq - (WINDOW - 1), 0)
	hi = seq + L
	slice_lo = n0 + s * CHUNK
	slice_hi = tl.minimum(hi, slice_lo + CHUNK)
	for n in range(slice_lo, slice_hi, BLOCK_N):
		offs_n = n + tl.arange(0, BLOCK_N)
		nm = offs_n < slice_hi
		if PAGE == 1:
			phys = tl.load(page_table_ptr + b * pt_stride + offs_n, mask=nm, other=0)
		else:
			pg = tl.load(page_table_ptr + b * pt_stride + offs_n // PAGE, mask=nm, other=0)
			phys = pg * PAGE + offs_n % PAGE
		row64 = phys.to(tl.int64) * WK
		sc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
		for hh in tl.static_range(HKV):
			kh = tl.load(k_cache_ptr + row64[:, None] + hh * D + offs_d[None, :],
						 mask=nm[:, None], other=0.)
			sch = tl.dot(q, tl.trans(kh.to(tl.bfloat16)))
			sc = tl.where(hd[:, None] == hh, sch, sc)
		sc = sc * alpha_log2e
		vis = nm[None, :] & (offs_n[None, :] >= lo_r[:, None]) & (offs_n[None, :] <= pos_r[:, None])
		sc = tl.where(vis, sc, -float("inf"))
		m_new = tl.maximum(m_i, tl.max(sc, 1))
		p = tl.exp2(sc - m_new[:, None])
		corr = tl.exp2(m_i - m_new)
		l_i = l_i * corr + tl.sum(p, 1)
		acc = acc * corr[:, None]
		for hh in tl.static_range(HKV):
			vh = tl.load(v_cache_ptr + row64[:, None] + hh * D + offs_d[None, :],
						 mask=nm[:, None], other=0.)
			ph = tl.where(hd[:, None] == hh, p, 0.).to(tl.bfloat16)
			acc += tl.dot(ph, vh.to(tl.bfloat16))
		m_i = m_new
	pbase = pid * LG
	tl.store(ws_m_ptr + pbase + offs_m, m_i, mask=row_ok, cache_modifier=".cg")
	tl.store(ws_l_ptr + pbase + offs_m, l_i, mask=row_ok, cache_modifier=".cg")
	tl.store(ws_acc_ptr + (pbase + offs_m)[:, None] * D + offs_d[None, :], acc,
			 mask=row_ok[:, None], cache_modifier=".cg")
	ticket = tl.atomic_add(counter_ptr + b, 1, sem="acq_rel", scope="gpu")
	if ticket == S - 1:
		offs_s = tl.arange(0, BLOCK_S)
		base = b * S * LG
		sm = (offs_s[:, None] < S) & row_ok[None, :]
		m_all = tl.load(ws_m_ptr + base + offs_s[:, None] * LG + offs_m[None, :],
						mask=sm, other=-1e30, cache_modifier=".cg")
		l_all = tl.load(ws_l_ptr + base + offs_s[:, None] * LG + offs_m[None, :],
						mask=sm, other=0., cache_modifier=".cg")
		m_star = tl.max(m_all, 0)
		den = tl.sum(tl.exp2(m_all - m_star[None, :]) * l_all, 0)
		num = tl.zeros([BLOCK_M, D], tl.float32)
		for s2 in tl.static_range(S):
			w = tl.exp2(tl.load(ws_m_ptr + base + s2 * LG + offs_m, mask=row_ok, other=-1e30,
								cache_modifier=".cg") - m_star)
			a = tl.load(ws_acc_ptr + (base + s2 * LG + offs_m)[:, None] * D + offs_d[None, :],
						mask=row_ok[:, None], other=0., cache_modifier=".cg")
			num += w[:, None] * a
		o = num * (v_scale / den)[:, None]
		orms = tl.rsqrt(tl.sum(o * o, 1) / D + EPS)
		tok_r = b * L + l_r
		qcol = (offs_m % HQ) * D
		g = tl.load(qkv_ptr + tok_r[:, None] * qkv_stride + (gate_col0 + qcol[:, None]) + offs_d[None, :],
					mask=row_ok[:, None], other=0.).to(tl.float32)
		o = o * orms[:, None] * tl.sigmoid(g)
		tl.store(out_ptr + tok_r[:, None] * out_stride + qcol[:, None] + offs_d[None, :],
				 o.to(tl.bfloat16), mask=row_ok[:, None])
@triton.jit
def _sliding_combine(
	ws_acc_ptr, ws_m_ptr, ws_l_ptr, qkv_ptr, out_ptr,
	qkv_stride, out_stride, gate_col0, v_scale,
	EPS: tl.constexpr, L: tl.constexpr, GROUP: tl.constexpr,
	HKV: tl.constexpr, S: tl.constexpr, BLOCK_S: tl.constexpr,
	TILES: tl.constexpr,
	D: tl.constexpr, BLOCK_M: tl.constexpr,
):
	pid = tl.program_id(0)
	bh = pid // TILES
	t = pid % TILES
	b = bh // HKV
	h = bh % HKV
	LG: tl.constexpr = L * GROUP
	offs_m = t * BLOCK_M + tl.arange(0, BLOCK_M)
	offs_d = tl.arange(0, D)
	offs_s = tl.arange(0, BLOCK_S)
	row_ok = offs_m < LG
	l_r = tl.minimum(offs_m // GROUP, L - 1)
	qhead = h * GROUP + (offs_m % GROUP)
	base = bh * S * LG
	sm = (offs_s[:, None] < S) & row_ok[None, :]
	m_all = tl.load(ws_m_ptr + base + offs_s[:, None] * LG + offs_m[None, :], mask=sm, other=-1e30)
	l_all = tl.load(ws_l_ptr + base + offs_s[:, None] * LG + offs_m[None, :], mask=sm, other=0.)
	m_star = tl.max(m_all, 0)
	den = tl.sum(tl.exp2(m_all - m_star[None, :]) * l_all, 0)
	num = tl.zeros([BLOCK_M, D], tl.float32)
	for s in tl.static_range(S):
		w = tl.exp2(tl.load(ws_m_ptr + base + s * LG + offs_m, mask=row_ok, other=-1e30) - m_star)
		a = tl.load(ws_acc_ptr + (base + s * LG + offs_m)[:, None] * D + offs_d[None, :],
					mask=row_ok[:, None], other=0.)
		num += w[:, None] * a
	o = num * (v_scale / den)[:, None]
	orms = tl.rsqrt(tl.sum(o * o, 1) / D + EPS)
	tok_r = b * L + l_r
	qcol = qhead * D
	g = tl.load(qkv_ptr + tok_r[:, None] * qkv_stride + (gate_col0 + qcol[:, None]) + offs_d[None, :],
				mask=row_ok[:, None], other=0.).to(tl.float32)
	o = o * orms[:, None] * tl.sigmoid(g)
	tl.store(out_ptr + tok_r[:, None] * out_stride + qcol[:, None] + offs_d[None, :],
			 o.to(tl.bfloat16), mask=row_ok[:, None])
_CNT = {}
def _counter(kind, n, S, device):
	key = (kind, n, S, str(device))
	c = _CNT.get(key)
	if c is None:
		c = _CNT[key] = torch.zeros((n,), dtype=torch.int32, device=device)
	return c
@triton.jit
def _sl_decode_f(
	qkv_ptr, k_cache_ptr, v_cache_ptr,
	cache_loc_ptr, seq_lens_ptr, page_table_ptr,
	ws_acc_ptr, ws_m_ptr, ws_l_ptr, counter_ptr, out_ptr,
	qkv_stride, pt_stride, out_stride, gate_col0,
	alpha_log2e, rcp_k_scale, rcp_v_scale, qk_factor, rope_coef, v_scale,
	EPS: tl.constexpr,
	GROUP: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
	WINDOW: tl.constexpr, PAGE: tl.constexpr, HAS_ROPE: tl.constexpr,
	S: tl.constexpr, CHUNK: tl.constexpr, SC: tl.constexpr, ACC16: tl.constexpr,
	D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr,
):
	pid = tl.program_id(0)
	b = pid // S
	s = pid % S
	offs_m = tl.arange(0, BLOCK_M)
	offs_d = tl.arange(0, D)
	row_ok = offs_m < HQ
	hd = offs_m // GROUP
	seq = tl.load(seq_lens_ptr + b)
	base_q = qkv_ptr + b * qkv_stride + offs_m[:, None] * D
	x = tl.load(base_q + offs_d[None, :], mask=row_ok[:, None], other=0.).to(tl.float32)
	rn = tl.rsqrt(tl.sum(x * x, 1) / D + EPS) * qk_factor
	if HAS_ROPE:
		inv_freq = tl.exp2((offs_d // 2).to(tl.float32) * rope_coef)
		sign = tl.where(offs_d % 2 == 0, -1.0, 1.0)
		xp = tl.load(base_q + (offs_d[None, :] ^ 1), mask=row_ok[:, None], other=0.).to(tl.float32)
		ang = seq.to(tl.float32) * inv_freq
		cosv = _fcos(ang)
		sinv = _fsin(ang) * sign
		q = (x * cosv[None, :] + xp * sinv[None, :]) * rn[:, None]
	else:
		q = x * rn[:, None]
	q = q.to(tl.bfloat16)
	WK: tl.constexpr = HKV * D
	offs_d2 = tl.arange(0, HKV * D)
	idx_m = tl.broadcast_to((offs_d2 % D)[None, :], (BLOCK_M, HKV * D))
	qp = tl.where((offs_d2[None, :] // D) == hd[:, None], tl.gather(q, idx_m, 1), 0.)
	m_i = tl.full([BLOCK_M], -1e30, tl.float32)
	l_i = tl.zeros([BLOCK_M], tl.float32)
	acc2 = tl.zeros([BLOCK_M, HKV * D], tl.float32)
	n0 = tl.maximum(seq - (WINDOW - 1), 0)
	slice_lo = n0 + s * CHUNK
	slice_hi = tl.minimum(seq, slice_lo + CHUNK)
	for n in range(slice_lo, slice_hi, BLOCK_N):
		offs_n = n + tl.arange(0, BLOCK_N)
		nm = offs_n < slice_hi
		if PAGE == 1:
			phys = tl.load(page_table_ptr + b * pt_stride + offs_n, mask=nm, other=0)
		else:
			pg = tl.load(page_table_ptr + b * pt_stride + offs_n // PAGE, mask=nm, other=0)
			phys = pg * PAGE + offs_n % PAGE
		row64 = phys.to(tl.int64) * WK
		kfull = tl.load(k_cache_ptr + row64[:, None] + offs_d2[None, :], mask=nm[:, None], other=0.)
		sc = tl.dot(qp, tl.trans(kfull.to(tl.bfloat16)))
		sc = tl.where(nm[None, :], sc * alpha_log2e, -float("inf"))
		m_new = tl.maximum(m_i, tl.max(sc, 1))
		p = tl.exp2(sc - m_new[:, None])
		corr = tl.exp2(m_i - m_new)
		l_i = l_i * corr + tl.sum(p, 1)
		vfull = tl.load(v_cache_ptr + row64[:, None] + offs_d2[None, :], mask=nm[:, None], other=0.)
		acc2 = acc2 * corr[:, None] + tl.dot(p.to(tl.bfloat16), vfull.to(tl.bfloat16))
		m_i = m_new
	acc = tl.gather(acc2, hd[:, None] * D + offs_d[None, :], 1)
	if s == 0:
		offs_h = tl.arange(0, BLOCK_H)
		hm = offs_h < HKV
		base_k = qkv_ptr + b * qkv_stride + (HQ + offs_h)[:, None] * D
		kx = tl.load(base_k + offs_d[None, :], mask=hm[:, None], other=0.).to(tl.float32)
		krn = tl.rsqrt(tl.sum(kx * kx, 1) / D + EPS)
		if HAS_ROPE:
			kxp = tl.load(base_k + (offs_d[None, :] ^ 1), mask=hm[:, None], other=0.).to(tl.float32)
			kn = (kx * cosv[None, :] + kxp * sinv[None, :]) * krn[:, None]
		else:
			kn = kx * krn[:, None]
		k8 = (kn * rcp_k_scale).to(tl.float8e4nv)
		loc = tl.load(cache_loc_ptr + b)
		kvbase = loc.to(tl.int64) * WK + offs_h[:, None] * D
		tl.store(k_cache_ptr + kvbase + offs_d[None, :], k8, mask=hm[:, None])
		vx = tl.load(qkv_ptr + b * qkv_stride + ((HQ + HKV + offs_h)[:, None] * D) + offs_d[None, :],
					 mask=hm[:, None], other=0.).to(tl.float32)
		v8 = (vx * rcp_v_scale).to(tl.float8e4nv)
		tl.store(v_cache_ptr + kvbase + offs_d[None, :], v8, mask=hm[:, None])
		k8f = k8.to(tl.float32)
		v8f = v8.to(tl.float32)
		s_new = tl.zeros([BLOCK_M], tl.float32)
		v_sel = tl.zeros([BLOCK_M, D], tl.float32)
		for hh in tl.static_range(HKV):
			onek = tl.sum(tl.where(offs_h[:, None] == hh, k8f, 0.), 0)
			onev = tl.sum(tl.where(offs_h[:, None] == hh, v8f, 0.), 0)
			sh = tl.sum(q.to(tl.float32) * onek[None, :], 1) * alpha_log2e
			s_new = tl.where(hd == hh, sh, s_new)
			v_sel = tl.where((hd == hh)[:, None], onev[None, :], v_sel)
		m_new = tl.maximum(m_i, s_new)
		p1 = tl.exp2(s_new - m_new)
		corr = tl.exp2(m_i - m_new)
		l_i = l_i * corr + p1
		acc = acc * corr[:, None] + p1[:, None] * v_sel
		m_i = m_new
	pbase = pid * HQ
	tl.store(ws_m_ptr + pbase + offs_m, m_i, mask=row_ok, cache_modifier=".cg")
	tl.store(ws_l_ptr + pbase + offs_m, l_i, mask=row_ok, cache_modifier=".cg")
	if ACC16:
		tl.store(ws_acc_ptr + (pbase + offs_m)[:, None] * D + offs_d[None, :],
				 acc.to(tl.bfloat16), mask=row_ok[:, None], cache_modifier=".cg")
	else:
		tl.store(ws_acc_ptr + (pbase + offs_m)[:, None] * D + offs_d[None, :], acc,
				 mask=row_ok[:, None], cache_modifier=".cg")
	ticket = tl.atomic_add(counter_ptr + b, 1, sem="acq_rel", scope="gpu")
	if ticket % S == S - 1:
		base = b * S * HQ
		m_run = tl.full([BLOCK_M], -1e30, tl.float32)
		den = tl.zeros([BLOCK_M], tl.float32)
		num = tl.zeros([BLOCK_M, D], tl.float32)
		for s0 in range(0, S, SC):
			offs_s = s0 + tl.arange(0, SC)
			sm2 = (offs_s[:, None] < S) & row_ok[None, :]
			mc = tl.load(ws_m_ptr + base + offs_s[:, None] * HQ + offs_m[None, :],
						 mask=sm2, other=-1e30, cache_modifier=".cg")
			lc = tl.load(ws_l_ptr + base + offs_s[:, None] * HQ + offs_m[None, :],
						 mask=sm2, other=0., cache_modifier=".cg")
			m_new2 = tl.maximum(m_run, tl.max(mc, 0))
			r2 = tl.exp2(m_run - m_new2)
			w = tl.exp2(mc - m_new2[None, :])
			den = den * r2 + tl.sum(w * lc, 0)
			a3 = tl.load(ws_acc_ptr + (base + offs_s[:, None, None] * HQ + offs_m[None, :, None]) * D
						 + offs_d[None, None, :],
						 mask=sm2[:, :, None], other=0., cache_modifier=".cg").to(tl.float32)
			num = num * r2[:, None] + tl.sum(w[:, :, None] * a3, 0)
			m_run = m_new2
		o = num * (v_scale / den)[:, None]
		orms = tl.rsqrt(tl.sum(o * o, 1) / D + EPS)
		qcol = offs_m * D
		g = tl.load(qkv_ptr + b * qkv_stride + gate_col0 + qcol[:, None] + offs_d[None, :],
					mask=row_ok[:, None], other=0.).to(tl.float32)
		o = o * orms[:, None] * tl.sigmoid(g)
		tl.store(out_ptr + b * out_stride + qcol[:, None] + offs_d[None, :],
				 o.to(tl.bfloat16), mask=row_ok[:, None])
@triton.jit
def _sl_verify_f2(
	q_ws_ptr, k_cache_ptr, v_cache_ptr,
	seq_lens_ptr, page_table_ptr,
	ws_acc_ptr, ws_m_ptr, ws_l_ptr, counter_ptr, qkv_ptr, out_ptr,
	pt_stride, qkv_stride, out_stride, gate_col0,
	alpha_log2e, v_scale,
	EPS: tl.constexpr,
	L: tl.constexpr, GROUP: tl.constexpr, HKV: tl.constexpr,
	WINDOW: tl.constexpr, PAGE: tl.constexpr,
	S: tl.constexpr, CHUNK: tl.constexpr, SC: tl.constexpr, ACC16: tl.constexpr,
	D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
	pid = tl.program_id(0)
	b = pid // (HKV * S)
	h = (pid // S) % HKV
	s = pid % S
	LG: tl.constexpr = L * GROUP
	offs_m = tl.arange(0, BLOCK_M)
	offs_d = tl.arange(0, D)
	row_ok = offs_m < LG
	l_r = tl.minimum(offs_m // GROUP, L - 1)
	seq = tl.load(seq_lens_ptr + b)
	pos_r = seq + l_r
	lo_r = pos_r - (WINDOW - 1)
	q = tl.load(q_ws_ptr + ((b * HKV + h) * LG + offs_m)[:, None] * D + offs_d[None, :],
				mask=row_ok[:, None], other=0.)
	m_i = tl.full([BLOCK_M], -1e30, tl.float32)
	l_i = tl.zeros([BLOCK_M], tl.float32)
	acc = tl.zeros([BLOCK_M, D], tl.float32)
	n0 = tl.maximum(seq - (WINDOW - 1), 0)
	hi = seq + L
	slice_lo = n0 + s * CHUNK
	slice_hi = tl.minimum(hi, slice_lo + CHUNK)
	offs_n = slice_lo + tl.arange(0, BLOCK_N)
	nm = offs_n < slice_hi
	if PAGE == 1:
		phys = tl.load(page_table_ptr + b * pt_stride + offs_n, mask=nm, other=0)
	else:
		pg = tl.load(page_table_ptr + b * pt_stride + offs_n // PAGE, mask=nm, other=0)
		phys = pg * PAGE + offs_n % PAGE
	row64 = phys.to(tl.int64) * (HKV * D) + h * D
	kc = tl.load(k_cache_ptr + row64[:, None] + offs_d[None, :], mask=nm[:, None], other=0.)
	vc = tl.load(v_cache_ptr + row64[:, None] + offs_d[None, :], mask=nm[:, None], other=0.)
	n_iters = tl.cdiv(slice_hi - slice_lo, BLOCK_N)
	for i in range(n_iters):
		offs_nn = offs_n + BLOCK_N
		nmn = offs_nn < slice_hi
		if PAGE == 1:
			physn = tl.load(page_table_ptr + b * pt_stride + offs_nn, mask=nmn, other=0)
		else:
			pgn = tl.load(page_table_ptr + b * pt_stride + offs_nn // PAGE, mask=nmn, other=0)
			physn = pgn * PAGE + offs_nn % PAGE
		row64n = physn.to(tl.int64) * (HKV * D) + h * D
		kcn = tl.load(k_cache_ptr + row64n[:, None] + offs_d[None, :], mask=nmn[:, None], other=0.)
		vcn = tl.load(v_cache_ptr + row64n[:, None] + offs_d[None, :], mask=nmn[:, None], other=0.)
		sc = tl.dot(q, tl.trans(kc.to(tl.bfloat16))) * alpha_log2e
		vis = nm[None, :] & (offs_n[None, :] >= lo_r[:, None]) & (offs_n[None, :] <= pos_r[:, None])
		sc = tl.where(vis, sc, -float("inf"))
		m_new = tl.maximum(m_i, tl.max(sc, 1))
		p = tl.exp2(sc - m_new[:, None])
		corr = tl.exp2(m_i - m_new)
		l_i = l_i * corr + tl.sum(p, 1)
		acc = acc * corr[:, None] + tl.dot(p.to(tl.bfloat16), vc.to(tl.bfloat16))
		m_i = m_new
		offs_n, nm, kc, vc = offs_nn, nmn, kcn, vcn
	pbase = pid * LG
	tl.store(ws_m_ptr + pbase + offs_m, m_i, mask=row_ok, cache_modifier=".cg")
	tl.store(ws_l_ptr + pbase + offs_m, l_i, mask=row_ok, cache_modifier=".cg")
	if ACC16:
		tl.store(ws_acc_ptr + (pbase + offs_m)[:, None] * D + offs_d[None, :],
				 acc.to(tl.bfloat16), mask=row_ok[:, None], cache_modifier=".cg")
	else:
		tl.store(ws_acc_ptr + (pbase + offs_m)[:, None] * D + offs_d[None, :], acc,
				 mask=row_ok[:, None], cache_modifier=".cg")
	ticket = tl.atomic_add(counter_ptr + b * HKV + h, 1, sem="acq_rel", scope="gpu")
	if ticket % S == S - 1:
		base = (b * HKV + h) * S * LG
		m_run = tl.full([BLOCK_M], -1e30, tl.float32)
		den = tl.zeros([BLOCK_M], tl.float32)
		num = tl.zeros([BLOCK_M, D], tl.float32)
		for s0 in range(0, S, SC):
			offs_s = s0 + tl.arange(0, SC)
			sm2 = (offs_s[:, None] < S) & row_ok[None, :]
			mc = tl.load(ws_m_ptr + base + offs_s[:, None] * LG + offs_m[None, :],
						 mask=sm2, other=-1e30, cache_modifier=".cg")
			lc = tl.load(ws_l_ptr + base + offs_s[:, None] * LG + offs_m[None, :],
						 mask=sm2, other=0., cache_modifier=".cg")
			m_new2 = tl.maximum(m_run, tl.max(mc, 0))
			r2 = tl.exp2(m_run - m_new2)
			w = tl.exp2(mc - m_new2[None, :])
			den = den * r2 + tl.sum(w * lc, 0)
			a3 = tl.load(ws_acc_ptr + (base + offs_s[:, None, None] * LG + offs_m[None, :, None]) * D
						 + offs_d[None, None, :],
						 mask=sm2[:, :, None], other=0., cache_modifier=".cg").to(tl.float32)
			num = num * r2[:, None] + tl.sum(w[:, :, None] * a3, 0)
			m_run = m_new2
		o = num * (v_scale / den)[:, None]
		orms = tl.rsqrt(tl.sum(o * o, 1) / D + EPS)
		tok_r = b * L + l_r
		qcol = (h * GROUP + offs_m % GROUP) * D
		g = tl.load(qkv_ptr + tok_r[:, None] * qkv_stride + (gate_col0 + qcol[:, None]) + offs_d[None, :],
					mask=row_ok[:, None], other=0.).to(tl.float32)
		o = o * orms[:, None] * tl.sigmoid(g)
		tl.store(out_ptr + tok_r[:, None] * out_stride + qcol[:, None] + offs_d[None, :],
				 o.to(tl.bfloat16), mask=row_ok[:, None])
@triton.jit
def _sl_verify_b1(
	q_ws_ptr, k_cache_ptr, v_cache_ptr,
	cache_loc_ptr, seq_lens_ptr, page_table_ptr,
	ws_acc_ptr, ws_m_ptr, ws_l_ptr, counter_ptr, qkv_ptr, out_ptr,
	pt_stride, qkv_stride, out_stride, gate_col0,
	alpha_log2e, v_scale,
	EPS: tl.constexpr,
	L: tl.constexpr, GROUP: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
	WINDOW: tl.constexpr, PAGE: tl.constexpr,
	TH: tl.constexpr,
	S: tl.constexpr, CHUNK: tl.constexpr, SC: tl.constexpr, ACC16: tl.constexpr,
	D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_L: tl.constexpr,
):
	pid = tl.program_id(0)
	th = pid // S
	s = pid % S
	TOK: tl.constexpr = L // TH
	WK: tl.constexpr = HKV * D
	offs_m = tl.arange(0, BLOCK_M)
	offs_d = tl.arange(0, D)
	offs_d2 = tl.arange(0, HKV * D)
	l_r = th * TOK + offs_m // HQ
	qh = offs_m % HQ
	hd = qh // GROUP
	seq = tl.load(seq_lens_ptr)
	pos_r = seq + l_r
	lo_r = pos_r - (WINDOW - 1)
	ws_row = hd * (L * GROUP) + l_r * GROUP + qh % GROUP
	q = tl.load(q_ws_ptr + ws_row[:, None] * D + offs_d[None, :])
	idx_m = tl.broadcast_to((offs_d2 % D)[None, :], (BLOCK_M, HKV * D))
	qp = tl.where((offs_d2[None, :] // D) == hd[:, None], tl.gather(q, idx_m, 1), 0.)
	m_i = tl.full([BLOCK_M], -1e30, tl.float32)
	l_i = tl.zeros([BLOCK_M], tl.float32)
	acc2 = tl.zeros([BLOCK_M, HKV * D], tl.float32)
	n0 = tl.maximum(seq - (WINDOW - 1), 0)
	slice_lo = n0 + s * CHUNK
	slice_hi = tl.minimum(seq, slice_lo + CHUNK)
	for n in range(slice_lo, slice_hi, BLOCK_N):
		offs_n = n + tl.arange(0, BLOCK_N)
		nm = offs_n < slice_hi
		if PAGE == 1:
			phys = tl.load(page_table_ptr + offs_n, mask=nm, other=0)
		else:
			pg = tl.load(page_table_ptr + offs_n // PAGE, mask=nm, other=0)
			phys = pg * PAGE + offs_n % PAGE
		row64 = phys.to(tl.int64) * WK
		kfull = tl.load(k_cache_ptr + row64[:, None] + offs_d2[None, :], mask=nm[:, None], other=0.)
		sc = tl.dot(qp, tl.trans(kfull.to(tl.bfloat16))) * alpha_log2e
		vis = nm[None, :] & (offs_n[None, :] >= lo_r[:, None]) & (offs_n[None, :] <= pos_r[:, None])
		sc = tl.where(vis, sc, -float("inf"))
		m_new = tl.maximum(m_i, tl.max(sc, 1))
		p = tl.exp2(sc - m_new[:, None])
		corr = tl.exp2(m_i - m_new)
		l_i = l_i * corr + tl.sum(p, 1)
		vfull = tl.load(v_cache_ptr + row64[:, None] + offs_d2[None, :], mask=nm[:, None], other=0.)
		acc2 = acc2 * corr[:, None] + tl.dot(p.to(tl.bfloat16), vfull.to(tl.bfloat16))
		m_i = m_new
	if s == 0:
		offs_j = tl.arange(0, BLOCK_L)
		jm = offs_j < L
		locs = tl.load(cache_loc_ptr + offs_j, mask=jm, other=0)
		jbase = locs.to(tl.int64) * WK
		kj = tl.load(k_cache_ptr + jbase[:, None] + offs_d2[None, :], mask=jm[:, None], other=0.)
		scj = tl.dot(qp, tl.trans(kj.to(tl.bfloat16))) * alpha_log2e
		vis = jm[None, :] & (offs_j[None, :] <= l_r[:, None])
		scj = tl.where(vis, scj, -float("inf"))
		m_new = tl.maximum(m_i, tl.max(scj, 1))
		pj = tl.exp2(scj - m_new[:, None])
		corr = tl.exp2(m_i - m_new)
		l_i = l_i * corr + tl.sum(pj, 1)
		vj = tl.load(v_cache_ptr + jbase[:, None] + offs_d2[None, :], mask=jm[:, None], other=0.)
		acc2 = acc2 * corr[:, None] + tl.dot(pj.to(tl.bfloat16), vj.to(tl.bfloat16))
		m_i = m_new
	acc = tl.gather(acc2, hd[:, None] * D + offs_d[None, :], 1)
	pbase = pid * BLOCK_M
	tl.store(ws_m_ptr + pbase + offs_m, m_i, cache_modifier=".cg")
	tl.store(ws_l_ptr + pbase + offs_m, l_i, cache_modifier=".cg")
	if ACC16:
		tl.store(ws_acc_ptr + (pbase + offs_m)[:, None] * D + offs_d[None, :],
				 acc.to(tl.bfloat16), cache_modifier=".cg")
	else:
		tl.store(ws_acc_ptr + (pbase + offs_m)[:, None] * D + offs_d[None, :], acc,
				 cache_modifier=".cg")
	ticket = tl.atomic_add(counter_ptr + th, 1, sem="acq_rel", scope="gpu")
	if ticket % S == S - 1:
		base = th * S * BLOCK_M
		m_run = tl.full([BLOCK_M], -1e30, tl.float32)
		den = tl.zeros([BLOCK_M], tl.float32)
		num = tl.zeros([BLOCK_M, D], tl.float32)
		for s0 in range(0, S, SC):
			offs_s = s0 + tl.arange(0, SC)
			sm2 = offs_s[:, None] < S
			mc = tl.load(ws_m_ptr + base + offs_s[:, None] * BLOCK_M + offs_m[None, :],
						 mask=sm2, other=-1e30, cache_modifier=".cg")
			lc = tl.load(ws_l_ptr + base + offs_s[:, None] * BLOCK_M + offs_m[None, :],
						 mask=sm2, other=0., cache_modifier=".cg")
			m_new2 = tl.maximum(m_run, tl.max(mc, 0))
			r2 = tl.exp2(m_run - m_new2)
			w = tl.exp2(mc - m_new2[None, :])
			den = den * r2 + tl.sum(w * lc, 0)
			a3 = tl.load(ws_acc_ptr + (base + offs_s[:, None, None] * BLOCK_M + offs_m[None, :, None]) * D
						 + offs_d[None, None, :],
						 mask=sm2[:, :, None], other=0., cache_modifier=".cg").to(tl.float32)
			num = num * r2[:, None] + tl.sum(w[:, :, None] * a3, 0)
			m_run = m_new2
		o = num * (v_scale / den)[:, None]
		orms = tl.rsqrt(tl.sum(o * o, 1) / D + EPS)
		tok_r = l_r
		qcol = qh * D
		g = tl.load(qkv_ptr + tok_r[:, None] * qkv_stride + (gate_col0 + qcol[:, None]) + offs_d[None, :]).to(tl.float32)
		o = o * orms[:, None] * tl.sigmoid(g)
		tl.store(out_ptr + tok_r[:, None] * out_stride + qcol[:, None] + offs_d[None, :],
				 o.to(tl.bfloat16))
TUNE = {"BLOCK_N": None, "CTA_TARGET": 256, "num_warps": None, "num_stages": 3,
		"combine_rows": 16, "combine_warps": 4, "manual_pipe": True, "merged": None,
		"max_s": 16, "atomic": False, "decode2": True, "fused": True, "sc": 8,
		"acc16": True}
TUNE_BY = {
	(1, 1): {"num_warps": 8, "sc": 16},
	(1, 16): {"BLOCK_N": 64, "num_warps": 8, "sc": 16},
	(1, 32): {"num_warps": 8},
	(8, 1): {"BLOCK_N": 64},
	(8, 16): {"BLOCK_N": 64},
	(8, 32): {"BLOCK_N": 64},
}
_PARTS = None
def _knobs(L, B):
	c = dict(TUNE)
	c.update(TUNE_BY.get((L, B), {}))
	return c
def _sliding(data, cfg):
	B, L = cfg["batch"], cfg["q_len"]
	HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
	group = HQ // HKV
	W = cfg["window"]
	qkv = data["qkv"].view(B * L, -1)
	out = torch.empty((B, L, HQ * D), dtype=torch.bfloat16, device=qkv.device)
	kv_scale = cfg["kv_scale"]
	theta = cfg["rope_theta"]
	kn = _knobs(L, B)
	if (kn.get("fused", True) and _PARTS is None and HQ == 16 and HKV == 2 and D == 64
			and L in (1, 8)):
		theta_coef = (-2.0 * math.log2(theta) / D) if theta else 0.0
		BNf = kn["BLOCK_N"] or 128
		acc_dt = torch.bfloat16 if kn.get("acc16", True) else torch.float32
		if L == 1:
			S = max(1, min(math.ceil(W / BNf), math.ceil(kn["CTA_TARGET"] / B), kn["max_s"]))
			chunk = BNf * math.ceil(W / (S * BNf))
			P = B * S
			ws_acc = torch.empty((P * HQ, D), dtype=acc_dt, device=qkv.device)
			ws_m = torch.empty((P * HQ,), dtype=torch.float32, device=qkv.device)
			ws_l = torch.empty((P * HQ,), dtype=torch.float32, device=qkv.device)
			counter = _counter("sd", B, S, qkv.device)
			_sl_decode_f[(P,)](
				qkv, data["k_cache"], data["v_cache"],
				data["cache_loc"], data["seq_lens"], data["page_table"],
				ws_acc, ws_m, ws_l, counter, out,
				qkv.stride(0), data["page_table"].stride(0), HQ * D, (HQ + 2 * HKV) * D,
				cfg["sm_scale"] * kv_scale * LOG2E,
				1.0 / kv_scale, 1.0 / kv_scale, cfg["qk_scale_factor"], theta_coef, kv_scale,
				EPS=RMS_EPS,
				GROUP=group, HQ=HQ, HKV=HKV,
				WINDOW=W, PAGE=cfg["page_size"], HAS_ROPE=bool(theta),
				S=S, CHUNK=chunk, SC=kn["sc"], ACC16=kn.get("acc16", True),
				D=D,
				BLOCK_M=max(16, triton.next_power_of_2(HQ)),
				BLOCK_N=BNf,
				BLOCK_H=triton.next_power_of_2(HKV),
				num_warps=kn["num_warps"] or 4, num_stages=kn["num_stages"],
			)
			return out
		span = W - 1 + L
		S = max(1, min(math.ceil(span / BNf), math.ceil(kn["CTA_TARGET"] / (B * HKV)), kn["max_s"]))
		chunk = BNf * math.ceil(span / (S * BNf))
		LG = L * group
		P = B * HKV * S
		q_ws = torch.empty((B * HKV * LG, D), dtype=torch.bfloat16, device=qkv.device)
		ws_acc = torch.empty((P * LG, D), dtype=acc_dt, device=qkv.device)
		ws_m = torch.empty((P * LG,), dtype=torch.float32, device=qkv.device)
		ws_l = torch.empty((P * LG,), dtype=torch.float32, device=qkv.device)
		counter = _counter("sv", B * HKV, S, qkv.device)
		br = triton.next_power_of_2(HQ + 2 * HKV)
		_sliding_prep[(B * L,)](
			qkv, q_ws, data["k_cache"], data["v_cache"],
			data["cache_loc"], data["seq_lens"],
			qkv.stride(0),
			1.0 / kv_scale, 1.0 / kv_scale,
			cfg["qk_scale_factor"], theta_coef,
			EPS=RMS_EPS,
			L=L, GROUP=group, HQ=HQ, HKV=HKV,
			GROUP_Q=group, HKV_Q=HKV,
			HAS_ROPE=bool(theta), D=D, BLOCK_R=br,
			num_warps=4 if br <= 64 else 8, num_stages=1,
		)
		if B == 1 and kn.get("b1", False):
			BNb = kn.get("b1_bn", 64)
			TH = kn.get("b1_th", 2)
			Sb = kn.get("b1_s") or max(1, min(math.ceil(W / BNb), 32))
			chunk_b = BNb * math.ceil(W / (Sb * BNb))
			BM = (L // TH) * HQ
			wb_acc = torch.empty((TH * Sb * BM, D), dtype=acc_dt, device=qkv.device)
			wb_m = torch.empty((TH * Sb * BM,), dtype=torch.float32, device=qkv.device)
			wb_l = torch.empty((TH * Sb * BM,), dtype=torch.float32, device=qkv.device)
			counter_b = _counter("svb", TH, Sb, qkv.device)
			_sl_verify_b1[(TH * Sb,)](
				q_ws, data["k_cache"], data["v_cache"],
				data["cache_loc"], data["seq_lens"], data["page_table"],
				wb_acc, wb_m, wb_l, counter_b, qkv, out,
				data["page_table"].stride(0), qkv.stride(0), HQ * D, (HQ + 2 * HKV) * D,
				cfg["sm_scale"] * kv_scale * LOG2E, kv_scale,
				EPS=RMS_EPS,
				L=L, GROUP=group, HQ=HQ, HKV=HKV,
				WINDOW=W, PAGE=cfg["page_size"],
				TH=TH, S=Sb, CHUNK=chunk_b, SC=min(kn["sc"], 4), ACC16=kn.get("acc16", True),
				D=D, BLOCK_M=BM, BLOCK_N=BNb,
				BLOCK_L=max(16, triton.next_power_of_2(L)),
				num_warps=kn.get("b1_warps", 8), num_stages=kn["num_stages"],
			)
			return out
		_sl_verify_f2[(P,)](
			q_ws, data["k_cache"], data["v_cache"],
			data["seq_lens"], data["page_table"],
			ws_acc, ws_m, ws_l, counter, qkv, out,
			data["page_table"].stride(0), qkv.stride(0), HQ * D, (HQ + 2 * HKV) * D,
			cfg["sm_scale"] * kv_scale * LOG2E, kv_scale,
			EPS=RMS_EPS,
			L=L, GROUP=group, HKV=HKV,
			WINDOW=W, PAGE=cfg["page_size"],
			S=S, CHUNK=chunk, SC=min(kn["sc"], 4), ACC16=kn.get("acc16", True),
			D=D,
			BLOCK_M=max(16, triton.next_power_of_2(LG)),
			BLOCK_N=BNf,
			num_warps=kn["num_warps"] or 4, num_stages=kn["num_stages"],
		)
		return out
	merged = HKV * D <= 128 and L * HQ <= 128
	if kn["merged"] is not None:
		merged = merged and kn["merged"]
	group_l, hkv_l = (HQ, 1) if merged else (group, HKV)
	LG = L * group_l
	BN = kn["BLOCK_N"] or (128 if L == 1 else 64)
	span = W - 1 + L
	S = max(1, min(math.ceil(span / BN), math.ceil(kn["CTA_TARGET"] / (B * hkv_l)), kn["max_s"]))
	chunk = BN * math.ceil(span / (S * BN))
	warps = kn["num_warps"] or (8 if merged and L * HQ >= 128 else 4)
	atomic = merged and kn["atomic"]
	decode2 = merged and L == 1 and kn["decode2"]
	P = B * hkv_l * S
	q_ws = torch.empty((B * hkv_l * LG, D), dtype=torch.bfloat16, device=qkv.device)
	ws_acc = torch.empty((P * LG, D), dtype=torch.float32, device=qkv.device)
	ws_m = torch.empty((P * LG,), dtype=torch.float32, device=qkv.device)
	ws_l = torch.empty((P * LG,), dtype=torch.float32, device=qkv.device)
	if decode2:
		theta_coef = (-2.0 * math.log2(theta) / D) if theta else 0.0
		if _PARTS in (None, "phase1"):
			_sliding_decode_split[(P,)](
				qkv, data["k_cache"], data["v_cache"],
				data["cache_loc"], data["seq_lens"], data["page_table"],
				ws_acc, ws_m, ws_l,
				qkv.stride(0), data["page_table"].stride(0),
				cfg["sm_scale"] * kv_scale * LOG2E,
				1.0 / kv_scale, 1.0 / kv_scale, cfg["qk_scale_factor"], theta_coef,
				EPS=RMS_EPS,
				GROUP=group, HQ=HQ, HKV=HKV,
				WINDOW=W, PAGE=cfg["page_size"], HAS_ROPE=bool(theta),
				S=S, CHUNK=chunk,
				D=D,
				BLOCK_M=max(16, triton.next_power_of_2(HQ)),
				BLOCK_N=BN,
				BLOCK_H=triton.next_power_of_2(HKV),
				num_warps=warps, num_stages=kn["num_stages"],
			)
		if _PARTS in (None, "combine"):
			cm = min(kn["combine_rows"], max(16, triton.next_power_of_2(LG)))
			tiles = math.ceil(LG / cm)
			_sliding_combine[(B * tiles,)](
				ws_acc, ws_m, ws_l, qkv, out,
				qkv.stride(0), HQ * D, (HQ + 2 * HKV) * D, kv_scale,
				EPS=RMS_EPS, L=L, GROUP=group_l, HKV=hkv_l,
				S=S, BLOCK_S=triton.next_power_of_2(S), TILES=tiles,
				D=D, BLOCK_M=cm,
				num_warps=kn["combine_warps"], num_stages=1,
			)
		return out
	if _PARTS in (None, "prep"):
		br = triton.next_power_of_2(HQ + 2 * HKV)
		_sliding_prep[(B * L,)](
			qkv, q_ws, data["k_cache"], data["v_cache"],
			data["cache_loc"], data["seq_lens"],
			qkv.stride(0),
			1.0 / kv_scale, 1.0 / kv_scale,
			cfg["qk_scale_factor"],
			(-2.0 * math.log2(theta) / D) if theta else 0.0,
			EPS=RMS_EPS,
			L=L, GROUP=group, HQ=HQ, HKV=HKV,
			GROUP_Q=group_l, HKV_Q=hkv_l,
			HAS_ROPE=bool(theta), D=D, BLOCK_R=br,
			num_warps=4 if br <= 64 else 8, num_stages=1,
		)
	if atomic and _PARTS is None:
		counter = torch.zeros((B,), dtype=torch.int32, device=qkv.device)
		_sliding_fused[(P,)](
			q_ws, data["k_cache"], data["v_cache"],
			data["seq_lens"], data["page_table"],
			ws_acc, ws_m, ws_l, counter,
			qkv, out,
			data["page_table"].stride(0), qkv.stride(0), HQ * D, (HQ + 2 * HKV) * D,
			cfg["sm_scale"] * kv_scale * LOG2E, kv_scale,
			EPS=RMS_EPS,
			L=L, GROUP=group, HQ=HQ, HKV=HKV,
			WINDOW=W, PAGE=cfg["page_size"],
			S=S, CHUNK=chunk, BLOCK_S=triton.next_power_of_2(S),
			D=D,
			BLOCK_M=max(16, triton.next_power_of_2(LG)),
			BLOCK_N=BN,
			num_warps=warps, num_stages=kn["num_stages"],
		)
		return out
	if _PARTS in (None, "phase1"):
		if merged:
			_sliding_split_merged[(P,)](
				q_ws, data["k_cache"], data["v_cache"],
				data["seq_lens"], data["page_table"],
				ws_acc, ws_m, ws_l,
				data["page_table"].stride(0),
				cfg["sm_scale"] * kv_scale * LOG2E,
				L=L, GROUP=group, HQ=HQ, HKV=HKV,
				WINDOW=W, PAGE=cfg["page_size"],
				S=S, CHUNK=chunk,
				D=D,
				BLOCK_M=max(16, triton.next_power_of_2(LG)),
				BLOCK_N=BN,
				num_warps=warps, num_stages=kn["num_stages"],
			)
		else:
			_sliding_split[(P,)](
				q_ws, data["k_cache"], data["v_cache"],
				data["seq_lens"], data["page_table"],
				ws_acc, ws_m, ws_l,
				data["page_table"].stride(0),
				cfg["sm_scale"] * kv_scale * LOG2E,
				L=L, GROUP=group, HKV=HKV,
				WINDOW=W, PAGE=cfg["page_size"],
				S=S, CHUNK=chunk,
				D=D,
				BLOCK_M=max(16, triton.next_power_of_2(LG)),
				BLOCK_N=BN,
				num_warps=warps, num_stages=kn["num_stages"],
			)
	if _PARTS in (None, "combine"):
		cm = min(kn["combine_rows"], max(16, triton.next_power_of_2(LG)))
		tiles = math.ceil(LG / cm)
		_sliding_combine[(B * hkv_l * tiles,)](
			ws_acc, ws_m, ws_l, qkv, out,
			qkv.stride(0), HQ * D, (HQ + 2 * HKV) * D, kv_scale,
			EPS=RMS_EPS, L=L, GROUP=group_l, HKV=hkv_l,
			S=S, BLOCK_S=triton.next_power_of_2(S), TILES=tiles,
			D=D, BLOCK_M=cm,
			num_warps=kn["combine_warps"], num_stages=1,
		)
	return out
_SM_COUNT = {}
def _sm_count(device):
	key = str(device)
	if key not in _SM_COUNT:
		_SM_COUNT[key] = torch.cuda.get_device_properties(device).multi_processor_count
	return _SM_COUNT[key]
def _wst_ok(cfg):
	return (cfg["page_size"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
			and cfg["head_dim"] == 64 and 1 <= cfg["q_len"] <= 8)
_BDX1_CPP = """void bdx1(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor lens, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, double smqk, double rcp_k, double rcp_v, double eps, int64_t B, int64_t G, int64_t bw, torch::Tensor sums, torch::Tensor done, torch::Tensor uns, torch::Tensor cls, torch::Tensor cflag, torch::Tensor out, int64_t dbg);
int64_t smem_bytes();"""
_BDX1_ST = {}
_BDX1_VS = {}
BDX1 = True
_BDX1_BW = 2

from string import Template
_MOEX_B0 = r'''#include <stdint.h>
namespace pbo {
#define PBO __device__ __forceinline__
PBO unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
PBO void mbar_init(unsigned bar, unsigned count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
PBO void mbar_expect_tx(unsigned bar, unsigned bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
PBO void mbar_wait(unsigned bar, unsigned phase) {
	asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
							 :: "r"(bar), "r"(phase) : "memory");
}
PBO void tma_2d(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar, uint64_t pol) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
							 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
PBO void tma_2d_nohint(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
							 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
PBO void tma_store_2d(const CUtensorMap* map, int c0, int c1, unsigned src) {
	asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];"
							 :: "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
PBO uint64_t policy_evict_first() {
	uint64_t p;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
	return p;
}
PBO uint64_t desc_sw128(unsigned saddr) {
	return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
PBO void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
PBO void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> PBO void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
PBO unsigned pack_bf16x2(float a, float b) {
	const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
	return *reinterpret_cast<const unsigned*>(&p);
}
PBO void stsm_x4_trans(unsigned addr, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
							 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
'''
_MOEX_B1 = r'''DINL void mbar_arrive(unsigned bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
	asm volatile(
		"{\n.reg .pred p;\nWAIT_%=:\n"
		"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
		"@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void bulk_g2s(unsigned dst, const void* src, unsigned bytes, unsigned bar, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
'''
_MOEX_B2 = r'''#pragma unroll
	 for (int c4 = 0; c4 < 4; c4++) {
		uint2 const raw = qraw[e][c4];
		__nv_bfloat162 const u0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
		__nv_bfloat162 const u1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
		x[e][4 * c4 + 0] = __bfloat162float(u0.x); x[e][4 * c4 + 1] = __bfloat162float(u0.y);
		x[e][4 * c4 + 2] = __bfloat162float(u1.x); x[e][4 * c4 + 3] = __bfloat162float(u1.y);
#pragma unroll
		for (int i = 0; i < 4; i++) ss += x[e][4 * c4 + i] * x[e][4 * c4 + i];
	 }
	 ss += __shfl_xor_sync(0xffffffffu, ss, 1);
	 ss += __shfl_xor_sync(0xffffffffu, ss, 2);
	 float const rn = rsqrtf(ss * (1.0f / V_D) + eps);
	 if (SLIDE) {
		float const pf = (float)(seq + tok);
#pragma unroll
		for (int c4 = 0; c4 < 4; c4++)
#pragma unroll
		 for (int i2 = 0; i2 < 2; i2++) {
			float sn, cs;
			v_sincos_cw32(pf * (i2 ? qfr[c4].y : qfr[c4].x), &sn, &cs);
			float const ev = x[e][4 * c4 + 2 * i2] * rn, od = x[e][4 * c4 + 2 * i2 + 1] * rn;
			x[e][4 * c4 + 2 * i2] = ev * cs - od * sn;
			x[e][4 * c4 + 2 * i2 + 1] = ev * sn + od * cs;
		 }
	 } else {
#pragma unroll
		for (int i = 0; i < 16; i++) x[e][i] *= rn;
	 }
	}
#pragma unroll
	for (int ks = 0; ks < 2; ks++)
#pragma unroll
	 for (int e = 0; e < 2; e++)
#pragma unroll
		for (int hi = 0; hi < 2; hi++) {
		 int const c4 = 2 * ks + hi;
		 qf[ks][e + 2 * hi] = v_e4m3x2(x[e][4 * c4], x[e][4 * c4 + 1]) | (v_e4m3x2(x[e][4 * c4 + 2], x[e][4 * c4 + 3]) << 16);
		}
 }
 if (dbgp) {
	uint32_t qq = qf[0][0] ^ qf[1][3];
	if (tid == 0) dbgp[((long long)b * NS + s) * 8 + 7] = v_now() + (qq == 0x12345678u ? 1 : 0);
 }
#endif
'''
_MOEX_B3 = r'''#define GXT __device__ __forceinline__
GXT uint4 ldw(const uint4* p) {
	uint4 r;
	asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
			: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
	return r;
}
GXT void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
	asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
			"{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
GXT uint32_t andor(uint32_t a, uint32_t b, uint32_t c) {
	uint32_t d;
	asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
	return d;
}
GXT void g12_dec(uint32_t la, uint32_t lb, uint32_t x, uint32_t km, uint32_t kc, uint32_t& a0, uint32_t& a1,
								 uint32_t& a2, uint32_t& a3) {
	const uint32_t ha = andor(x, km, kc);
	const uint32_t hb = andor(__funnelshift_l(x, x, 4), km, kc);
	a0 = __byte_perm(la, ha, 0x5140);
	a1 = __byte_perm(la, ha, 0x7362);
	a2 = __byte_perm(lb, hb, 0x5140);
	a3 = __byte_perm(lb, hb, 0x7362);
}
template <int R, int G, int EM>
constexpr int nthreads() { return R * G * 32 + (EM == 2 ? 128 : 0); }
template <int R, int G, int MT, int EM>
constexpr int smem_bytes() {
	return G * MT * (R * 16 + 4) * 4 + (EM == 2 ? 2 * MT * (R * 16 + 4) * 4 + R * 32 * 8 : 0);
}
template <int NB> __device__ __forceinline__ void gxt_join() { asm volatile("barrier.sync 1, %0;" :: "n"(NB) : "memory"); }
'''
_MOEX_B4 = r'''DINL void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DINL uint64_t desc_sw128(unsigned saddr) {
	return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
DINL void wgmma_ss_n8(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
		: "l"(da), "l"(db), "r"(acc));
}
DINL void wgmma_rs_n8(float* d, const unsigned* a, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
DINL void wgmma_ss_n16(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
		: "l"(da), "l"(db), "r"(acc));
}
'''
_MOEX_B5 = r'''__device__ __forceinline__ void g_ldsm4t(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* p) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(g_u32(p)));
}
__device__ __forceinline__ void g_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
																			uint32_t b0, uint32_t b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
							 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
							 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void g_cvt4(uint32_t w, uint32_t& lo, uint32_t& hi) {
	asm("{\n .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.rn.f16x2.e4m3x2 %0, a;\n cvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
			: "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ uint32_t g_prmt(uint32_t x) {
	uint32_t r;
	asm("prmt.b32 %0, %1, 0, 0x3120;" : "=r"(r) : "r"(x));
	return r;
}
__device__ __forceinline__ uint32_t g_movt(uint32_t x) {
	uint32_t r;
	asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
	return r;
}
__device__ __forceinline__ uint32_t g_h2(float lo, float hi) {
	__half2 v = __floats2half2_rn(lo, hi);
	return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ float g_ex2(float x) {
	float y;
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}
'''
_MOEX_B6 = r'''DINL void red_add_f4(float* p, float4 v) {
	asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DINL void st_release_gpu(unsigned* p, unsigned v) {
	asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DINL unsigned ld_acquire_gpu(const unsigned* p) {
	unsigned v;
	asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
	return v;
}
'''
_MOEX_B7 = r'''DINL void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL void named_bar_sync_d(int id, int n) { asm volatile("barrier.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL unsigned cluster_ctarank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DINL void cluster_sync_all() {
	asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DINL unsigned mapa_u32(unsigned addr, unsigned rank) {
	unsigned r;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
	return r;
}
'''
_MOEX_B8 = r'''DINL void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int NR> DINL void wg_fence_acc(float* acc) {
#pragma unroll
	for (int i = 0; i < NR; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
}
DINL uint64_t desc_sw128(unsigned saddr) {
	return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
DINL void wgmma_n8(float* d, uint64_t da, uint64_t db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\nwgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
		: "l"(da), "l"(db), "r"(1));
}
DINL void wgmma_n16(float* d, uint64_t da, uint64_t db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
		: "l"(da), "l"(db), "r"(1));
}
'''
_MOEX_B9 = r'''template <int NT> DINL void wgmma_nt(float* d, uint64_t da, uint64_t db) {
	if constexpr (NT == 256) wgmma_n256(d, da, db);
	else if constexpr (NT == 128) wgmma_n128(d, da, db);
	else if constexpr (NT == 64) wgmma_n64(d, da, db);
	else if constexpr (NT == 32) wgmma_n32(d, da, db);
	else if constexpr (NT == 16) wgmma_n16(d, da, db);
	else wgmma_n8(d, da, db);
}
constexpr int RNE = 256;
constexpr int RK = 8192;
constexpr int NKT = RK / 64;
constexpr int PADF = 4;
constexpr int RING_MAX = 200704;
constexpr int CNT_FLAG = 1024;
template <int T> __host__ __device__ constexpr int wg_sst() { return 16384 + T * 128; }
template <int T, int S> __host__ __device__ constexpr int wg_nst() {
	return (NKT / S) * wg_sst<T>() <= RING_MAX ? NKT / S : RING_MAX / wg_sst<T>();
}
template <int T> __host__ __device__ constexpr int wg_part() { return T * (64 + PADF) * 4; }
template <int T, int S> __host__ __device__ constexpr int wg_baroff() {
	return wg_nst<T, S>() * wg_sst<T>() > wg_part<T>() ? wg_nst<T, S>() * wg_sst<T>() : wg_part<T>();
}
'''
_MOEX_B10 = r'''#define DINL __device__ __forceinline__
DINL unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DINL void mbar_init(unsigned bar, unsigned count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
'''
_MOEX_B11 = r'''		const float4* P4 = reinterpret_cast<const float4*>(P);
		__nv_bfloat16* orow = out + (size_t)rt * BN;
		for (int u = ctid; u < ntok * (BN / 8); u += 256) {
			const int t = u / (BN / 8), cc = u % (BN / 8);
			const int tg = tt * BT + 8 * jb + t;
			if (tg < M) store_bf16x8(orow + (size_t)tg * N + 8 * cc, f4scale(P4[t * RW3 + 2 * cc], wscale), f4scale(P4[t * RW3 + 2 * cc + 1], wscale));
		}
		return;
	}
'''
_MOEX_B12 = r'''							unsigned bxs[PD_CAPB], bxc[PD_CAPB];
							unsigned short bv[PD_CAPB][BT / 32];
#pragma unroll
							for (int b = 0; b < PD_CAPB; b++) {
								const int e = e0 + b * PD_CAPW < eb ? e0 + b * PD_CAPW : e0;
								const int k = ED[e].x & 0xFFFF, kl = k & 63, j = (k >> 6) - (sb + i) * KPS;
								bxs[b] = stp + WSB + j * XKT + (((kl >> 3) ^ (lane & 7)) << 4) + (kl & 7) * 2;
								bxc[b] = xcolb + (unsigned)lane * 128u + ((((unsigned)e >> 3) ^ (unsigned)(lane & 7)) << 4) + (unsigned)(e & 7) * 2u;
							}
#pragma unroll
							for (int b = 0; b < PD_CAPB; b++)
#pragma unroll
								for (int q = 0; q < BT / 32; q++) bv[b][q] = lds_u16(bxs[b] + (lane + 32 * q) * 128);
#pragma unroll
							for (int b = 0; b < PD_CAPB; b++)
#pragma unroll
								for (int q = 0; q < BT / 32; q++) sts_u16(bxc[b] + q * 4096, bv[b][q]);
						}
'''
_MOEX_B13 = r'''	const float4* w0 = reinterpret_cast<const float4*>(ws) + (size_t)tile * SK * (BT * QW);
	float4 w[SK > 1 ? SK - 1 : 1][MAXU];
#pragma unroll
	for (int r = 0; r < SK - 1; r++) {
		const int rr = r < ks ? r : r + 1;
#pragma unroll
		for (int j = 0; j < MAXU; j++) {
			const int u = ctid + j * 256;
			w[r][j] = (u < (tb - ta) * QW) ? __ldcg(w0 + (size_t)rr * (BT * QW) + ta * QW + u) : make_float4(0.f, 0.f, 0.f, 0.f);
		}
	}
#pragma unroll
	for (int r = 0; r < SK - 1; r++)
#pragma unroll
		for (int j = 0; j < MAXU; j++) v[j] = f4add(v[j], w[r][j]);
#pragma unroll
	for (int j = 0; j < MAXU; j++) {
		const int u = ctid + j * 256;
		const int tg = tt * BT + ta + u / QW;
		if (u < (tb - ta) * QW && tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(v[j], wscale));
	}
'''
_MOEX_B14 = r'''}
DINL void tma_2d(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
				:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DINL uint64_t policy_evict_first() {
	uint64_t p;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
	return p;
}
'''
_MOEX_B15 = r'''				wg_fence(); \
				_Pragma("unroll") \
				for (int j = 0; j < KPS; j++) { \
					_Pragma("unroll") \
					for (int q = 0; q < 4; q++) \
						wgmma_rs_bt<BTW>(acc, BK + 16 * j + 4 * q, desc_sw128(st_ + WSB + j * XKT + xoffw + q * 32),\
										(ps >= 0 || j > 0 || q > 0) ? 1 : 0); \
				} \
'''
_MOEX_B16 = r'''		cluster_sync_all();
		const unsigned zr = cluster_ctarank();
		const int ta = (int)zr * BT / CK, tb = ((int)zr + 1) * BT / CK;
		constexpr int MAXU = (((BT + CK - 1) / CK) * QW + 255) / 256;
		constexpr int UB = MAXU < 8 ? MAXU : 8;
		float4 v[MAXU];
#pragma unroll
		for (int j0 = 0; j0 < MAXU; j0 += UB) {
			float4 w[CK][UB];
#pragma unroll
			for (int j = j0; j < j0 + UB && j < MAXU; j++) {
				const int u = ctid + j * 256;
				const unsigned off = base + (unsigned)(((ta + u / QW) * RW + u % QW) * 16);
#pragma unroll
				for (int r = 0; r < CK; r++)
					w[r][j - j0] = (u < (tb - ta) * QW) ? ld_cluster_f4(mapa_u32(off, (unsigned)r))
'''
_MOEX_B17 = r'''#pragma unroll
		for (int i = 0; i < 16 * KPS; i++) { fence_u(bA[i]); fence_u(bB[i]); }
	} else {
		int ps = -1;
		for (int i = ALT ? cw : 0; i < KTS; i += STEP) {
			const int s = i % NST;
			mbar_wait(fullb + 8 * s, (unsigned)(i / NST) & 1u);
			if (MODE == 0 || MODE == 4 || MODE == 5) {
				const unsigned st = base + s * SST;
				wg_fence();
#pragma unroll
				for (int j = 0; j < KPS; j++) {
#pragma unroll
					for (int q = 0; q < 4; q++)
						wgmma_bt<BTW>(acc, desc_sw128(st + j * WKT + arow + q * 32),
'''
_MOEX_B18 = r'''DINL float4 f4add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
DINL void store_bf16x4(__nv_bfloat16* p, float4 v) {
	__nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
	uint2 pk;
	pk.x = *reinterpret_cast<unsigned*>(&lo);
	pk.y = *reinterpret_cast<unsigned*>(&hi);
	*reinterpret_cast<uint2*>(p) = pk;
}
constexpr int PADF = 4;
#define PJ_FW 4
constexpr int RING_BUDGET = 225280;
constexpr int MAXST = 16;
template <int BT> __host__ __device__ constexpr int maxe_for() { return BT <= 32 ? 64 : BT <= 64 ? 48 : 32; }
constexpr int MAXE = 64;
'''
_MOEX_B19 = r'''	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr;
'''
_MOEX_B20 = r'''			for (int j = j0; j < j0 + UB && j < MAXU; j++) {
				v[j] = w[0][j - j0];
#pragma unroll
				for (int r = 1; r < CK; r++) v[j] = f4add(v[j], w[r][j - j0]);
			}
		}
#pragma unroll
		for (int j = 0; j < MAXU; j++) {
			const int u = ctid + j * 256;
			const int tg = tt * BT + ta + u / QW;
			if (u < (tb - ta) * QW && tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(v[j], wscale));
		}
		cluster_sync_all();
		return;
	}
	named_bar_sync(1, 256);
	if (SK == 1) {
'''
_MOEX_B21 = r'''#pragma unroll
		for (int j = 0; j < J; j++) {
			const int q = (j * S + S - 1) / J, qb = J * q / S, jj = j - qb;
			if (q == ks) {
#pragma unroll
				for (int r = 0; r < S - 1; r++) {
					acc[4 * j] += pv[jj][r].x; acc[4 * j + 1] += pv[jj][r].y;
					acc[4 * j + 2] += pv[jj][r].z; acc[4 * j + 3] += pv[jj][r].w;
				}
#pragma unroll
				for (int h = 0; h < 2; h++)
#pragma unroll
					for (int e = 0; e < 2; e++) P[(8 * jj + 2 * c + e) * PR3 + r0 + 8 * h] = acc[4 * j + 2 * h + e];
			}
		}
		named_bar_sync(1, 256);
'''
_MOEX_B22 = r'''DINL uint4 lds128(unsigned a) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
	return v;
}
DINL void g12_dec(unsigned la, unsigned lb, unsigned x, unsigned m, unsigned c, unsigned* a) {
	const unsigned ha = (x & m) | c;
	const unsigned hb = (__funnelshift_l(x, x, 4) & m) | c;
	a[0] = __byte_perm(la, ha, 0x5140);
	a[1] = __byte_perm(la, ha, 0x7362);
	a[2] = __byte_perm(lb, hb, 0x5140);
	a[3] = __byte_perm(lb, hb, 0x7362);
}
'''
_MOEX_B23 = r'''	b0 *= inv; b1 *= inv;
	float ss = b0 * b0 + b1 * b1;
#pragma unroll
	for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
	float const rn = rsqrtf(ss * (1.0f / V_D) + eps);
	float const s0 = 1.f / (1.f + __expf(-__bfloat162float(g2.x)));
	float const s1 = 1.f / (1.f + __expf(-__bfloat162float(g2.y)));
	*reinterpret_cast<__nv_bfloat162*>(out + ((long long)b * V_L + tok) * (V_HQ * V_D) + hq * V_D + 2 * lane) =
		__floats2bfloat162_rn(b0 * rn * s0, b1 * rn * s1);
'''
_MOEX_B24 = r'''		constexpr int PR3 = BN + PADF, RW3 = PR3 / 4;
		const int jb = J * ks / S, je = J * (ks + 1) / S, ntok = 8 * (je - jb);
		const int r0 = cw * 64 + ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
		float* P = reinterpret_cast<float*>(sm);
'''
_MOEX_B25 = r'''	attr[0].val.clusterDim.y = 1;
	attr[0].val.clusterDim.z = 1;
	attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[1].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 2;
'''
_MOEX_B26 = r'''			if (ctid == 0) {
				const unsigned old = atom_add_acqrel_gpu(cnt + tile, 1u);
				if (old % (unsigned)S != (unsigned)(S - 1)) {
					const unsigned target = old - old % (unsigned)S + (unsigned)S;
					while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
				}
			}
			named_bar_sync_d(1, 256);
'''
_MOEX_B27 = r'''	static PFN_cuTensorMapEncodeTiled_v12000 f = nullptr;
	if (!f) {
		void* p = nullptr;
		cudaDriverEntryPointQueryResult q;
		cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
'''
_MOEX_B28 = r'''				ph = npre == NST ? 1u : 0u;
			}
			for (int i = npre; i < KTS; i++) {
				if (PJ_FW > 0 && i == PJ_FW && i < NST) mbar_wait(fullb, 0);
				if (i >= NST) mbar_wait(emptyb + 8 * s, ph ^ 1);
				const unsigned st = base + s * SST, fb = fullb + 8 * s;
				if (MODE == 4) { mbar_arrive(fb); if (++s == NST) { s = 0; ph ^= 1; } continue; }
				if (MODE == 5) {
					mbar_expect_tx(fb, WSB);
'''
_MOEX_B29 = r''' cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3((unsigned)NS, 64, 1);
 cfg.blockDim = dim3(256, 1, 1);
 cfg.dynamicSmemBytes = smem;
 cudaLaunchAttribute attr[1];
 attr[0].id = cudaLaunchAttributeClusterDimension;
 attr[0].val.clusterDim.x = (unsigned)NS;
 attr[0].val.clusterDim.y = 1;
 attr[0].val.clusterDim.z = 1;
 cfg.attrs = attr;
 cfg.numAttrs = 1;
 int ncl = -1;
'''
_MOEX_B30 = r'''	p.pre_w = reinterpret_cast<const __nv_bfloat16*>(pre_w.data_ptr());
	p.alpha = alpha.data_ptr<float>();
	p.beta = beta.data_ptr<float>();
	p.post_eps = (float)post_eps;
	p.pre_eps = (float)pre_eps;
'''
_MOEX_B31 = r'''			float mxA = fmaxf(__low2float(mA2), __high2float(mA2)), mxB = fmaxf(__low2float(mB2), __high2float(mB2));
			mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
			mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
			mxA *= c2; mxB *= c2;
'''
_MOEX_B32 = r'''DINL unsigned atom_add_release_gpu(unsigned* p, unsigned v) {
	unsigned old;
	asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
	return old;
}
'''
_MOEX_B33 = r'''			const int ea = ROFF[16 * wid], eb = ROFF[16 * wid + 16];
			if (ea < eb) {
				for (int rr = 16 * wid; rr < 16 * wid + 16; rr++) {
					const int ra = ROFF[rr], rb_ = ROFF[rr + 1];
					if (ra == rb_) continue;
					float v[TPL];
#pragma unroll
					for (int p = 0; p < TPL; p++) v[p] = P[(lane + 32 * p) * PR3 + rr];
					for (int e = ra; e < rb_; e++) {
'''
_MOEX_B34 = r'''	__nv_bfloat16* __restrict__ out = reinterpret_cast<__nv_bfloat16*>(outv);
	static_assert(CK == 1 || SK == 1, "DSMEM and global split-K are exclusive");
	static_assert(EPI == 0 || CK == 1, "router epilogue reduces by red.add");
	constexpr int EPR = EPI == 2 ? 1 : EPI;
	static_assert(BN == 64 || BN == 128, "BN");
	constexpr int S = CK * SK;
'''
_MOEX_B35 = r'''		return;
	}
	const int ta = ks * BT / SK, tb = (ks + 1) * BT / SK;
	constexpr int MAXU = (((BT + SK - 1) / SK) * QW + 255) / 256;
	float4 v[MAXU];
#pragma unroll
	for (int j = 0; j < MAXU; j++) {
		const int u = ctid + j * 256;
		v[j] = (u < (tb - ta) * QW) ? P4[(ta + u / QW) * RW + u % QW] : make_float4(0.f, 0.f, 0.f, 0.f);
	}
'''
_MOEX_B36 = r'''	constexpr int NCW = ALT ? 4 : 8;
	extern __shared__ char smem_raw[];
	const unsigned sraw = smem_u32(smem_raw);
	const unsigned base = (sraw + 1023u) & ~1023u;
	char* sm = smem_raw + (base - sraw);
	const unsigned fullb = base + BAROFF, emptyb = fullb + MAXST * 8, recvb = emptyb + MAXST * 8;
	const unsigned escb = recvb + 16;
'''
_MOEX_B37 = r'''			const float4 a0 = __ldg(reinterpret_cast<const float4*>(p.alpha) + 2 * idx);
			const float4 a1 = __ldg(reinterpret_cast<const float4*>(p.alpha) + 2 * idx + 1);
			const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta) + 2 * idx);
			const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta) + 2 * idx + 1);
'''
_MOEX_B38 = r'''}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
'''
_MOEX_B39 = r'''#pragma unroll
					for (int h = 0; h < 2; h++)
#pragma unroll
						for (int e = 0; e < 2; e++) P[(8 * jj + 2 * c + e) * PR3 + r0 + 8 * h] = acc[4 * j + 2 * h + e];
				}
			}
'''
_MOEX_B40 = r'''	constexpr float INV_2PI = 0.15915494309189535f;
	constexpr float C1 = 6.2831854820251465f;
	constexpr float C2 = -1.7484555314695172e-07f;
	constexpr float C3 = -7.105427357601002e-15f;
	float const q = rintf(ang * INV_2PI);
	float const r = fmaf(-q, C3, fmaf(-q, C2, fmaf(-q, C1, ang)));
	__sincosf(r, sn, cs);
}
'''
_MOEX_B41 = r'''}
DINL void tma_2d(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
				 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
'''
_MOEX_B42 = r'''									 a_f, (int)window, (float)qk_scale, (float)alpha, (float)k_rscale,
									 (float)v_rscale, (float)eps, a_ws, reinterpret_cast<unsigned long long*>(dbgp),
									 reinterpret_cast<unsigned int*>(tick), reinterpret_cast<__nv_bfloat16*>(out),
									 (float)v_scale);
'''
_MOEX_B43 = r'''									 uint32_t b0, uint32_t b1) {
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
			 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
'''
_MOEX_B44 = r'''	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(N / BN, (M + BT - 1) / BT, CK * SK);
	cfg.blockDim = dim3(384);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute attr[2];
	attr[0].id = cudaLaunchAttributeClusterDimension;
'''
_MOEX_B45 = r'''		for (int rr = 0; rr < 2; rr++) {
			float ss = 0.f;
#pragma unroll
			for (int i = 0; i < 16; i++) ss += x[rr][i] * x[rr][i];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			const float rn = rsqrtf(ss * (1.0f / 64) + eps);
'''
_MOEX_B46 = r'''		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	const int tile = tt * gridDim.x + rt;
	unsigned* gen_s = reinterpret_cast<unsigned*>(sm + BAROFF + 2 * MAXST * 8 + 8);
	if (EPR == 1 && tid == 32) *gen_s = atomicAdd(cnt + tile, 1u) / (unsigned)S;
'''
_MOEX_B47 = r'''	float4* wsl = reinterpret_cast<float4*>(ws) + (size_t)(tile * SK + ks) * (BT * QW);
#pragma unroll 4
	for (int u = ctid; u < BT * QW; u += 256) {
		const int t = u / QW;
		if (t < ta || t >= tb) __stcg(wsl + u, P4[t * RW + u % QW]);
	}
	named_bar_sync(1, 256);
'''
_MOEX_B48 = r''' double const a = (double)ang;
 float const r = (float)(a - 6.283185307179586 * floor(a * 0.15915494309189535 + 0.5));
 __sincosf(r, sn, cs);
}
'''
_MOEX_B49 = r'''		for (int u = ctid; u < BT * QW; u += 256) {
			const int tg = tt * BT + u / QW;
			if (tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(P4[(u / QW) * RW + u % QW], wscale));
		}
'''
_MOEX_T0 = Template(r'''${V0}__global__ void __launch_bounds__(256, 1)
${V1}		 const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
		 uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache, const float* __restrict__ inv_freq,
		 int window, float qk_scale, float alpha, float k_rscale, float v_rscale, float eps,
		 float* __restrict__ ws, unsigned long long* __restrict__ dbgp, unsigned int* __restrict__ tick,
		 __nv_bfloat16* __restrict__ out, float v_scale) {
 extern __shared__ uint8_t smem_raw[];
${V2} int const s = (int)blockIdx.x, NS = (int)gridDim.x, b = (int)blockIdx.y;
 int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 int const kvh = warp >> 2, wi = warp & 3;
 int const g = lane >> 2, c = lane & 3, pg = g_pi(g);
 bool const ntcta = (s == NS - 1);
 const __nv_bfloat16* qrow = qkv + (long long)b * G_QKVW;
${V3} int const seq = seq_lens[b];
${V4} float4 const fa = *reinterpret_cast<const float4*>(inv_freq + 8 * c);
 float4 const fb = *reinterpret_cast<const float4*>(inv_freq + 8 * c + 4);
${V5} long long newrow = 0;
${V6} int const lo = max(0, seq - window + 1);
 int const n = seq - lo;
 int const chunk = (((n + NS - 1) / NS) + 15) / 16 * 16;
 int const p0 = min(seq, lo + s * chunk), p1 = min(seq, p0 + chunk);
 int const ntiles = (p1 - p0 + G_TR - 1) / G_TR;
${V7} const int* ptb = page_table + (long long)b * pt_stride;
${V8}#pragma unroll
${V9} }
${V10} }
${V11}#pragma unroll
 for (int it = 0; it < G_ST; it++) {
	if (it < ntiles) {
${V12}	}
${V13} }
 uint32_t qb[4][2];
 {
	uint32_t const w[8] = {qa.x, qa.y, qa.z, qa.w, qc.x, qc.y, qc.z, qc.w};
	float x[16];
	float ss = 0.f;
#pragma unroll
	for (int i = 0; i < 8; i++) {
	 __nv_bfloat162 const h = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
	 x[2 * i] = __bfloat162float(h.x); x[2 * i + 1] = __bfloat162float(h.y);
	 ss += x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1];
	}
	ss += __shfl_xor_sync(0xffffffffu, ss, 1);
	ss += __shfl_xor_sync(0xffffffffu, ss, 2);
	float const rn = rsqrtf(ss * (1.0f / G_D) + eps) * qk_scale;
	float const fq[8] = {fa.x, fa.y, fa.z, fa.w, fb.x, fb.y, fb.z, fb.w};
	float const pf = (float)seq;
#pragma unroll
	for (int i = 0; i < 8; i++) {
	 float sn, cs;
	 g_sincos(pf * fq[i], &sn, &cs);
	 float const e = x[2 * i] * rn, o = x[2 * i + 1] * rn;
	 x[2 * i] = __bfloat162float(__float2bfloat16(e * cs - o * sn)) * alpha;
	 x[2 * i + 1] = __bfloat162float(__float2bfloat16(e * sn + o * cs)) * alpha;
	}
#pragma unroll
	for (int st = 0; st < 4; st++) { qb[st][0] = g_h2(x[4 * st], x[4 * st + 1]); qb[st][1] = g_h2(x[4 * st + 2], x[4 * st + 3]); }
 }
 float o[4][4];
#pragma unroll
 for (int mt = 0; mt < 4; mt++) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
 float m0 = G_MINIT, m1 = G_MINIT, l0 = 0.f, l1 = 0.f;
 long long const nonew[G_L] = {-1};
 if (ntcta) {
${V14}	if (warp < 4) {
	 int const kh = warp >> 1, isv = warp & 1;
	 float x0 = __bfloat162float(nx.x), x1 = __bfloat162float(nx.y);
	 if (!isv) {
		float const rn = rsqrtf(g_wsum(x0 * x0 + x1 * x1) * (1.0f / G_D) + eps);
		float sn, cs;
		g_sincos((float)seq * inv_freq[lane], &sn, &cs);
		float const e = x0 * rn, od = x1 * rn;
		x0 = (e * cs - od * sn) * k_rscale; x1 = (e * sn + od * cs) * k_rscale;
	 } else {
		x0 *= v_rscale; x1 *= v_rscale;
	 }
	 __nv_fp8x2_storage_t const q8 = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
${V15}	 *reinterpret_cast<__nv_fp8x2_storage_t*>(dst) = q8;
	 *reinterpret_cast<__nv_fp8x2_storage_t*>((isv ? v_cache : k_cache) + newrow * G_RB + kh * G_D + 2 * lane) = q8;
	}
${V16} }
 for (int it = 0; it < ntiles; it++) {
	int const stg = it % G_ST;
${V17}	long long const tp = p0 + (long long)it * G_TR;
${V18}			 m0, m1, l0, l1);
	__syncthreads();
	int const nt = it + G_ST;
	if (nt < ntiles) {
${V19}	}
${V20} }
${V21}#pragma unroll
 for (int o2 = 4; o2 < 32; o2 <<= 1) {
	l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
	l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
 }
${V22} __syncthreads();
 float (*po)[8][G_PO] = reinterpret_cast<float (*)[8][G_PO]>(&sm.kt[0][0]);
${V23}#pragma unroll
${V24} }
 __syncthreads();
${V25} {
	int const hq = tid >> 4, dq = (tid & 15) * 4, kh = hq >> 3, hl = hq & 7;
${V26}#pragma unroll
${V27}#pragma unroll
${V28}#pragma unroll
${V29}	}
${V30} }
${V31}}
''')
_MOEX_T1 = Template(r'''template <int R, int G, int SPW, int U, int MT, int EM>
__global__ void __launch_bounds__(nthreads<R, G, EM>(), 1)
${V0}	constexpr int NP = 3, NT = MT / 8;
	constexpr int ROWS = R * 16, RS = ROWS + 4;
	static_assert(MT == 16, "gxt: MT 16");
	static_assert(SPW % U == 0 && SPW > U, "gxt: SPW");
	static_assert(EM == 1 || EM == 2, "gxt: EM");
	static_assert((MT * ROWS / 4) <= R * G * 32, "one float4 of the tile per streaming thread");
	extern __shared__ __align__(16) unsigned char smem_raw[];
	float* red = reinterpret_cast<float*>(smem_raw);
	float* cor = red + G * MT * RS;
	const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
	const int K = nc * 64;
	const int rb = blockIdx.x;
${V1}	if constexpr (EM == 2) {
${V2}		if (w == R * G) {
			for (int i = lane; i < 2 * MT * RS; i += 32) cor[i] = 0.f;
			int2 e4[R];
#pragma unroll
			for (int rr = 0; rr < R; ++rr) {
				const int2* a = pt + (size_t)(rb * R + rr) * 32 + lane;
				asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(e4[rr].x), "=r"(e4[rr].y) : "l"(a));
			}
			int2* lst = reinterpret_cast<int2*>(cor + 2 * MT * RS);
			int nesc = 0;
#pragma unroll
			for (int rr = 0; rr < R; ++rr) {
				const unsigned row = (unsigned)e4[rr].x >> 16;
				const bool ok = row < 16u;
				const unsigned em = __ballot_sync(0xffffffffu, ok);
				const int pos = __popc(em & ((1u << lane) - 1u));
				if (ok) lst[nesc + pos] = make_int2((int)(((16 * rr + (int)row) << 16) | (e4[rr].x & 0xFFFF)), e4[rr].y);
				nesc += __popc(em);
			}
			__syncwarp();
${V3}			const int h = lane >> 4, tk = min(lane & 15, m - 1);
			float* corh = cor + h * MT * RS;
			for (int e0 = 0; e0 < nesc; e0 += 32) {
				float xv[16];
				int2 d[16];
#pragma unroll
				for (int i = 0; i < 16; ++i) {
					const int e = e0 + h + 2 * i;
					d[i] = (e < nesc) ? lst[e] : make_int2(0, 0);
				}
#pragma unroll
				for (int i = 0; i < 16; ++i) {
					const int e = e0 + h + 2 * i;
${V4}				}
#pragma unroll
				for (int i = 0; i < 16; ++i) {
					const int e = e0 + h + 2 * i;
					if (e < nesc) corh[(lane & 15) * RS + (d[i].x >> 16)] += (__int_as_float(d[i].y) - vdec) * xv[i];
				}
			}
${V5}			return;
		}
	}
	const int g = lane >> 2, t = lane & 3;
	const int r = w % R, gk = w / R;
	const int rt = rb * R + r;
	const int c0 = gk * SPW;
	int2 en = make_int2((int)0xFFFF0000, 0);
	if constexpr (EM == 1) {
		const int2* a = pt + (size_t)rt * 32 + lane;
		asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(en.x), "=r"(en.y) : "l"(a));
	}
	const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
	const uint4* xp[NT];
#pragma unroll
	for (int q = 0; q < NT; ++q) {
		const int tok = min(8 * q + g, m - 1);
		xp[q] = reinterpret_cast<const uint4*>(xh + (size_t)tok * K) + (size_t)c0 * 8 + 2 * t;
	}
	uint4 buf[U][NP];
	uint4 xb[U][NT][2];
#pragma unroll
	for (int u = 0; u < U; ++u) {
#pragma unroll
		for (int q = 0; q < NP; ++q) buf[u][q] = ldw(p + (size_t)u * (NP * 32) + q * 32);
${V6}#pragma unroll
		for (int q = 0; q < NT; ++q) {
${V7}		}
	}
	float acc[NT][4];
#pragma unroll
	for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
	auto step = [&](auto uc, int s) {
		constexpr int u = decltype(uc)::value;
#pragma unroll
		for (int j = 0; j < 4; ++j) {
			const uint32_t la = j < 2 ? (j == 0 ? buf[u][0].x : buf[u][0].z) : (j == 2 ? buf[u][1].x : buf[u][1].z);
			const uint32_t lb = j < 2 ? (j == 0 ? buf[u][0].y : buf[u][0].w) : (j == 2 ? buf[u][1].y : buf[u][1].w);
			const uint32_t xx = j == 0 ? buf[u][2].x : j == 1 ? buf[u][2].y : j == 2 ? buf[u][2].z : buf[u][2].w;
			uint32_t a0, a1, a2, a3;
			g12_dec(la, lb, xx, km, kc, a0, a1, a2, a3);
#pragma unroll
			for (int q = 0; q < NT; ++q) {
				const uint4 xv = xb[u][q][j >> 1];
				mma16816(acc[q], a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
			}
		}
		if (s + U < SPW) {
#pragma unroll
			for (int q = 0; q < NP; ++q) buf[u][q] = ldw(p + (size_t)(s + U) * (NP * 32) + q * 32);
#pragma unroll
			for (int q = 0; q < NT; ++q) {
${V8}			}
		}
	};
	auto block = [&](int s0) {
		step(std::integral_constant<int, 0>{}, s0);
		if constexpr (U > 1) step(std::integral_constant<int, 1>{}, s0 + 1);
		if constexpr (U > 2) step(std::integral_constant<int, 2>{}, s0 + 2);
		if constexpr (U > 3) step(std::integral_constant<int, 3>{}, s0 + 3);
	};
	static_assert(U >= 1 && U <= 4, "gxt: U");
#pragma unroll 1
	for (int s0 = 0; s0 < SPW - U; s0 += U) block(s0);
	const int h = lane >> 4, tk = lane & 15;
	float xg[8];
	int erw[8];
	float ewt[8];
	int nesc = 0;
	unsigned emask = 0u;
	if constexpr (EM == 1) {
		const unsigned erow = (unsigned)en.x >> 16;
		const int ek = en.x & 0xFFFF;
		const bool mine = erow < 16u && ek >= c0 * 64 && ek < (c0 + SPW) * 64;
		emask = __ballot_sync(0xffffffffu, mine);
		nesc = __popc(emask);
		const int tkc = min(tk, m - 1);
#pragma unroll
		for (int i = 0; i < 8; ++i) {
			const unsigned pos = __fns(emask, 0, h * 8 + i + 1);
			const int src = pos < 32u ? (int)pos : 0;
			const int ke = __shfl_sync(0xffffffffu, ek, src);
			const int rsh = __shfl_sync(0xffffffffu, (int)erow, src);
			ewt[i] = __shfl_sync(0xffffffffu, __int_as_float(en.y), src);
			erw[i] = pos < 32u ? rsh : -1;
			xg[i] = pos < 32u ? __bfloat162float(__ldg(xh + (size_t)tkc * K + ke)) : 0.f;
		}
	}
	block(SPW - U);
	float* rw = red + gk * MT * RS + 16 * r;
#pragma unroll
	for (int q = 0; q < NT; ++q) {
		const int t0 = 8 * q + 2 * t;
		rw[t0 * RS + g] = acc[q][0];
		rw[(t0 + 1) * RS + g] = acc[q][1];
		rw[t0 * RS + g + 8] = acc[q][2];
		rw[(t0 + 1) * RS + g + 8] = acc[q][3];
	}
	if constexpr (EM == 1) {
		__syncwarp();
#pragma unroll
		for (int hh = 0; hh < 2; ++hh) {
			if (h == hh) {
#pragma unroll
				for (int i = 0; i < 8; ++i)
					if (erw[i] >= 0) rw[tk * RS + erw[i]] += (ewt[i] - vdec) * xg[i];
			}
			__syncwarp();
		}
		if (nesc > 16) {
			const unsigned erow = (unsigned)en.x >> 16;
			const int ek = en.x & 0xFFFF;
			for (int jj = 16; jj < nesc; ++jj) {
				const int src = (int)__fns(emask, 0, jj + 1);
				const int ke = __shfl_sync(0xffffffffu, ek, src);
				const int re = __shfl_sync(0xffffffffu, (int)erow, src);
				const float we = __shfl_sync(0xffffffffu, __int_as_float(en.y), src);
				if (lane < MT) rw[lane * RS + re] += (we - vdec) * __bfloat162float(__ldg(xh + (size_t)min(lane, m - 1) * K + ke));
				__syncwarp();
			}
		}
	}
${V9}	const int i4 = threadIdx.x;
	if (i4 < MT * ROWS / 4) {
		const int tok = i4 / (ROWS / 4);
		const int row4 = (i4 % (ROWS / 4)) * 4;
		float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (int q = 0; q < G; ++q) {
			const float4 a = *reinterpret_cast<const float4*>(red + q * MT * RS + tok * RS + row4);
			v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
		}
		if constexpr (EM == 2) {
			const float4 a = *reinterpret_cast<const float4*>(cor + tok * RS + row4);
			const float4 c = *reinterpret_cast<const float4*>(cor + MT * RS + tok * RS + row4);
			v.x += a.x + c.x; v.y += a.y + c.y; v.z += a.z + c.z; v.w += a.w + c.w;
		}
${V10}		if (tok < m) {
${V11}			uint2 pk;
			pk.x = *reinterpret_cast<uint32_t*>(&lo);
			pk.y = *reinterpret_cast<uint32_t*>(&hi);
			*reinterpret_cast<uint2*>(y + (size_t)tok * n + (size_t)rb * ROWS + row4) = pk;
		}
${V12}	}
}
''')
_MOEX_T2 = Template(r'''template <int T, int S, int NPRE>
${V0}	constexpr int E = 64, WSB = 16384;
	constexpr int SST = wg_sst<T>();
	constexpr int KTS = NKT / S;
	constexpr int BAROFF = wg_baroff<T, S>();
${V1}	constexpr int PR = E + PADF, RW = PR / 4, QW = E / 4;
	constexpr int BUFD = 32 * B1F_R * 4;
${V2}	extern __shared__ char smem_raw[];
	const unsigned sraw = smem_u32(smem_raw);
	const unsigned base = (sraw + 1023u) & ~1023u;
	char* sm = smem_raw + (base - sraw);
	const unsigned fullb = base + BAROFF;
${V3}	unsigned* gen_s = reinterpret_cast<unsigned*>(sm + BAROFF + 8 * 64);
${V4}	float2* rst = reinterpret_cast<float2*>(sm + BAROFF + 768);
	const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
	const int et = blockIdx.x, tt = blockIdx.y, ks = blockIdx.z;
	const int tile = tt * gridDim.x + et;
${V5}	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid == 0) {
${V6}		mbar_init(rstb, 4);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
${V7}	const FormW fw = form_w<KTS>(fp, kb, tid);
${V8}	if (wg == 0) {
		if (tid < 32) {
${V9}			asm volatile("griddepcontrol.wait;" ::: "memory");
${V10}			if (lane == 0) {
${V11}				for (int i = NPRE; i < KTS; i++) {
					mbar_expect_tx(fullb + 8 * i, WSB);
					bulk_g2s(base + i * SST, wsrc + (size_t)i * WSB, WSB, fullb + 8 * i, pol);
				}
			}
			const unsigned cp = __ldcg(fp.ctl + 32) & 1u;
			{
				const int NC = gridDim.x * gridDim.y * gridDim.z, L = (ks * gridDim.y + tt) * gridDim.x + et;
				double2* z = reinterpret_cast<double2*>(fp.mg + (size_t)(cp ^ 1u) * BUFD);
				for (int c = lane * NC + L; c < BUFD / 2; c += 32 * NC) z[c] = make_double2(0.0, 0.0);
			}
			if (et == 0 && tt == 0 && ks == 0 && lane == 0) {
				fp.ctl[0] = cp ^ 1u;
				fp.ctl[2] += 1u;
			}
		} else {
${V12}		}
${V13}		mbar_wait(rstb, 0u);
${V14}${V15}		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
		named_bar_sync(4, 256);
		return;
	}
	const int ctid = tid - 128;
	float acc[T / 2];
#pragma unroll
	for (int i = 0; i < T / 2; i++) acc[i] = 0.f;
	wg_fence_acc<T / 2>(acc);
	asm volatile("griddepcontrol.wait;" ::: "memory");
	{
		constexpr int NK = T / 16;
		const int cw = ctid >> 5, rl = lane >> 3, cpy = lane & 7;
		const unsigned cp = __ldcg(fp.ctl + 32) & 1u;
		double2 v[NK][2][2];
#pragma unroll
		for (int k = 0; k < NK; k++) {
			const int row = 16 * k + 4 * cw + rl;
			const double2* g0 = reinterpret_cast<const double2*>(fp.mg + ((size_t)row * B1F_R + cpy) * 4);
#pragma unroll
			for (int b = 0; b < 2; b++) {
				v[k][b][0] = __ldcg(g0 + (size_t)b * (BUFD / 2));
				v[k][b][1] = __ldcg(g0 + (size_t)b * (BUFD / 2) + 1);
			}
		}
${V16}#pragma unroll
		for (int k = 0; k < NK; k++) {
			double a0 = cp ? v[k][1][0].x : v[k][0][0].x, a1 = cp ? v[k][1][0].y : v[k][0][0].y;
			double a2 = cp ? v[k][1][1].x : v[k][0][1].x, a3 = cp ? v[k][1][1].y : v[k][0][1].y;
#pragma unroll
			for (int o = 4; o >= 1; o >>= 1) {
				a0 += __shfl_xor_sync(0xffffffffu, a0, o);
				a1 += __shfl_xor_sync(0xffffffffu, a1, o);
				a2 += __shfl_xor_sync(0xffffffffu, a2, o);
				a3 += __shfl_xor_sync(0xffffffffu, a3, o);
			}
			const int row = 16 * k + 4 * cw + rl;
			if (cpy == 0) {
				float2 rp = make_float2(0.f, 0.f);
				if (tt * T + row < M) {
					const float f0 = (float)a0, f1 = (float)a1, f2 = (float)a2, f3 = (float)a3;
					rp.x = rsqrtf(f0 * (1.0f / 8192.0f) + fp.post_eps);
					const float pre_sum = fmaf(rp.x, fmaf(rp.x, f3, 2.0f * f2), f1);
					rp.y = rsqrtf(fmaxf(pre_sum, 0.0f) * (1.0f / 8192.0f) + fp.pre_eps);
				}
				rst[row] = rp;
			}
		}
${V17}		__syncwarp();
		if (lane == 0) mbar_arrive(rstb);
	}
${V18}	mbar_wait(rstb, 0u);
${V21}${V22}	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	named_bar_sync(4, 256);
${V23}	{
#pragma unroll 1
		for (int i = 0; i < KTS; i++) {
			const unsigned st = base + i * SST;
			mbar_wait(fullb + 8 * i, 0u);
			wg_fence();
			wg_fence_acc<T / 2>(acc);
#pragma unroll
			for (int q = 0; q < 4; q++)
				wgmma_nt<T>(acc, desc_sw128(st + q * 32), desc_sw128(st + WSB + q * 32));
#pragma unroll
			for (int q = 0; q < 4; q++)
				wgmma_nt<T>(acc, desc_sw128(st + 8192 + q * 32), desc_sw128(st + WSB + q * 32));
			wg_commit();
		}
		wg_wait<0>();
		wg_fence_acc<T / 2>(acc);
	}
	named_bar_sync(1, 128);
	float* P = reinterpret_cast<float*>(sm);
	{
		const int r0 = ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
#pragma unroll
		for (int j = 0; j < T / 8; j++)
#pragma unroll
			for (int h = 0; h < 2; h++)
#pragma unroll
				for (int e = 0; e < 2; e++)
					P[(8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
	}
	named_bar_sync(3, 128);
	const float4* P4 = reinterpret_cast<const float4*>(P);
	const int rows = min(T, M - tt * T);
	for (int u = ctid; u < rows * QW; u += 128)
		red_add_f4(out + (size_t)(tt * T + u / QW) * RNE + et * E + 4 * (u % QW), P4[(u / QW) * RW + u % QW]);
${V24}}
''')
_MOEX_I3 = r'''template <int NU>
__device__ __forceinline__ void g_tile(const uint8_t* __restrict__ K, const uint8_t* __restrict__ V, int u0, int ustep,
																			 int kvh, int c, int pg, int lane, bool edge, long long trow, long long lim,
																			 bool excl, const long long (&nr)[G_L], const uint32_t (&qb)[4][2],
																			 float (&o)[4][4], float& m0, float& m1, float& l0, float& l1) {
	float sc[NU][4];
#pragma unroll
	for (int ui = 0; ui < NU; ui++) {
		int const u = u0 + ui * ustep;
		int const rA = 16 * u + pg;
		int const off = ((kvh * 4 + c) ^ pg) << 4;
		uint4 const ka = *reinterpret_cast<const uint4*>(K + rA * G_RB + off);
		uint4 const kb = *reinterpret_cast<const uint4*>(K + (rA + 8) * G_RB + off);
		float x0[4] = {0.f, 0.f, 0.f, 0.f}, x1[4] = {0.f, 0.f, 0.f, 0.f};
		uint32_t a0, a1, a2, a3;
		g_cvt4(ka.x, a0, a2); g_cvt4(kb.x, a1, a3); g_mma(x0, a0, a1, a2, a3, qb[0][0], qb[0][1]);
		g_cvt4(ka.y, a0, a2); g_cvt4(kb.y, a1, a3); g_mma(x1, a0, a1, a2, a3, qb[1][0], qb[1][1]);
		g_cvt4(ka.z, a0, a2); g_cvt4(kb.z, a1, a3); g_mma(x0, a0, a1, a2, a3, qb[2][0], qb[2][1]);
		g_cvt4(ka.w, a0, a2); g_cvt4(kb.w, a1, a3); g_mma(x1, a0, a1, a2, a3, qb[3][0], qb[3][1]);
#pragma unroll
		for (int e = 0; e < 4; e++) sc[ui][e] = x0[e] + x1[e];
		if (edge) {
			long long const rowA = trow + rA, rowB = rowA + 8;
			bool vA = rowA < lim, vB = rowB < lim;
			if (excl) {
#pragma unroll
				for (int i = 0; i < G_L; i++) { vA = vA && rowA != nr[i]; vB = vB && rowB != nr[i]; }
			}
			if (!vA) { sc[ui][0] = -INFINITY; sc[ui][1] = -INFINITY; }
			if (!vB) { sc[ui][2] = -INFINITY; sc[ui][3] = -INFINITY; }
		}
	}
	float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
	for (int ui = 0; ui < NU; ui++) {
		mx0 = fmaxf(mx0, fmaxf(sc[ui][0], sc[ui][2]));
		mx1 = fmaxf(mx1, fmaxf(sc[ui][1], sc[ui][3]));
	}
#pragma unroll
	for (int o2 = 4; o2 < 32; o2 <<= 1) {
		mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
		mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
	}
	float const n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
	float const f0 = g_ex2(m0 - n0), f1 = g_ex2(m1 - n1);
	m0 = n0; m1 = n1;
	float s0 = 0.f, s1 = 0.f;
	uint32_t pb[NU][2];
#pragma unroll
	for (int ui = 0; ui < NU; ui++) {
		float const p0 = g_ex2(sc[ui][0] - n0), p1 = g_ex2(sc[ui][1] - n1);
		float const p2 = g_ex2(sc[ui][2] - n0), p3 = g_ex2(sc[ui][3] - n1);
		s0 += p0 + p2; s1 += p1 + p3;
		pb[ui][0] = g_movt(g_h2(p0, p1));
		pb[ui][1] = g_movt(g_h2(p2, p3));
	}
	l0 = l0 * f0 + s0; l1 = l1 * f1 + s1;
#pragma unroll
	for (int mt = 0; mt < 4; mt++) { o[mt][0] *= f0; o[mt][1] *= f1; o[mt][2] *= f0; o[mt][3] *= f1; }
	int const mi = lane >> 3, pr = g_pi(lane & 7);
#pragma unroll
	for (int ui = 0; ui < NU; ui++) {
		int const u = u0 + ui * ustep;
		const uint8_t* vrow = V + (16 * u + (mi & 1) * 8 + pr) * G_RB;
#pragma unroll
		for (int jp = 0; jp < 2; jp++) {
			int const ch = kvh * 4 + 2 * jp + (mi >> 1);
			uint32_t y0, y1, y2, y3;
			g_ldsm4t(y0, y1, y2, y3, vrow + ((ch ^ pr) << 4));
			uint32_t e0, d0, e1, d1, e2, d2, e3, d3;
			g_cvt4(g_prmt(y0), e0, d0); g_cvt4(g_prmt(y1), e1, d1);
			g_cvt4(g_prmt(y2), e2, d2); g_cvt4(g_prmt(y3), e3, d3);
			g_mma(o[2 * jp], e0, e2, e1, e3, pb[ui][0], pb[ui][1]);
			g_mma(o[2 * jp + 1], d0, d2, d1, d3, pb[ui][0], pb[ui][1]);
		}
	}
}
'''
_MOEX_T4 = Template(r'''${V0} int const hq = tid >> 4, dq = (tid & 15) * 4;
${V1} for (int pb = 0; pb < NS; pb += 8) {
	float2 ml[8];
	float4 ov[8];
#pragma unroll
	for (int j = 0; j < 8; j++) {
	 int const p = pb + j;
${V2}		const float* rp = ws + (((long long)b * NS + p) * G_HQ + hq) * 72;
		ml[j] = __ldcg(reinterpret_cast<const float2*>(rp + G_D));
		ov[j] = __ldcg(reinterpret_cast<const float4*>(rp + dq));
${V3}	 } else {
		ml[j] = make_float2(G_MINIT, 0.f); ov[j] = make_float4(0.f, 0.f, 0.f, 0.f);
	 }
	}
	float Mn = M;
#pragma unroll
	for (int j = 0; j < 8; j++) Mn = fmaxf(Mn, ml[j].x);
	float const sc = g_ex2(M - Mn);
	Ls *= sc; a0 *= sc; a1 *= sc; a2 *= sc; a3 *= sc;
#pragma unroll
	for (int j = 0; j < 8; j++) {
	 float const w = g_ex2(ml[j].x - Mn);
	 Ls += ml[j].y * w; a0 += ov[j].x * w; a1 += ov[j].y * w; a2 += ov[j].z * w; a3 += ov[j].w * w;
	}
	M = Mn;
 }
${V4} float const inv = v_scale / Ls;
 a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
 float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
 for (int o2 = 1; o2 < 16; o2 <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
 float const rn = rsqrtf(ss * (1.0f / G_D) + eps);
 __nv_bfloat162 const g01 = *reinterpret_cast<const __nv_bfloat162*>(&graw.x);
 __nv_bfloat162 const g23 = *reinterpret_cast<const __nv_bfloat162*>(&graw.y);
 float const s0 = 1.f / (1.f + __expf(-__bfloat162float(g01.x))), s1 = 1.f / (1.f + __expf(-__bfloat162float(g01.y)));
 float const s2 = 1.f / (1.f + __expf(-__bfloat162float(g23.x))), s3 = 1.f / (1.f + __expf(-__bfloat162float(g23.y)));
 __nv_bfloat162 const r01 = __floats2bfloat162_rn(a0 * rn * s0, a1 * rn * s1);
 __nv_bfloat162 const r23 = __floats2bfloat162_rn(a2 * rn * s2, a3 * rn * s3);
 uint2 r;
 r.x = *reinterpret_cast<const uint32_t*>(&r01);
 r.y = *reinterpret_cast<const uint32_t*>(&r23);
 *reinterpret_cast<uint2*>(out + (long long)b * (G_HQ * G_D) + hq * G_D + dq) = r;
${V5}}
''')
_MOEX_T5 = Template(r'''template <int S>
${V0}												 const float* __restrict__ bias, const int* __restrict__ ls_ptr,
												 int* __restrict__ ids, float* __restrict__ wts,
${V1} asm volatile("griddepcontrol.wait;" ::: "memory");
 const int lane = threadIdx.x & 31;
 const int t = blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
${V2} float sc[8], b[8];
 int ls0 = 0;
 if constexpr (S <= 2) {
	float pv[8][S], bv[8];
#pragma unroll
	for (int j = 0; j < 8; ++j)
#pragma unroll
	 for (int s = 0; s < S; ++s) pv[j][s] = __ldcg(P + (long)s * ss + (long)t * st + lane + 32 * j);
#pragma unroll
	for (int j = 0; j < 8; ++j)
#pragma unroll
	 for (int s = 0; s < S; ++s) const_cast<float*>(P)[(long)s * ss + (long)t * st + lane + 32 * j] = 0.f;
#pragma unroll
	for (int j = 0; j < 8; ++j) bv[j] = __ldcg(bias + lane + 32 * j);
	ls0 = ls_ptr[0];
#pragma unroll
	for (int j = 0; j < 8; ++j) {
	 float l = 0.f;
#pragma unroll
	 for (int s = 0; s < S; ++s) l += pv[j][s];
	 sc[j] = 1.f / (1.f + __expf(-l * mult));
	 b[j] = sc[j] + bv[j];
	}
 } else {
#pragma unroll
 for (int j = 0; j < 8; ++j) {
	const int e = lane + 32 * j;
	float v[S];
#pragma unroll
	for (int s = 0; s < S; ++s) v[s] = __ldcg(P + (long)s * ss + (long)t * st + e);
	float l = 0.f;
#pragma unroll
	for (int s = 0; s < S; ++s) l += v[s];
	sc[j] = 1.f / (1.f + __expf(-l * mult));
	b[j] = sc[j] + bias[e];
 }
 }
 int pe = 0;
 float ps = 0.f;
#pragma unroll 1
 for (int r = 0; r < 8; ++r) {
	float bv = b[0];
	int bj = 0;
#pragma unroll
	for (int j = 1; j < 8; ++j)
	 if (b[j] > bv) { bv = b[j]; bj = j; }
	int be = lane + 32 * bj;
${V3}	}
	const int wl = be & 31, wj = be >> 5;
	float mine = 0.f;
#pragma unroll
	for (int j = 0; j < 8; ++j) {
	 if (j == wj) {
		mine = sc[j];
		if (lane == wl) b[j] = -INFINITY;
	 }
	}
	const float s_r = __shfl_sync(0xffffffffu, mine, wl);
	if (lane == r) { pe = be; ps = s_r; }
 }
 float tot = 0.f;
#pragma unroll
 for (int i = 0; i < 8; ++i) tot += __shfl_sync(0xffffffffu, ps, i);
 if (lane < 8) {
	const long o = (long)t * 8 + lane;
	ids[o] = pe;
	wts[o] = ps / (tot + eps);
	const int lid = (pe - (S <= 2 ? ls0 : ls_ptr[0]) + 256) % 256;
	lids[o] = lid < local ? lid : -1;
 }
${V4}}
''')
_MOEX_T6 = Template(r'''${V0}		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
${V1}}
''')
_MOEX_T7 = Template(r'''${V0}	static constexpr int NS = R * 32 * MT;
	static constexpr int PP = (NS + NTHR - 1) / NTHR;
	int2 en[PP];
	unsigned xr[PP];
	PBD void load(const int2* __restrict__ pt, int rt0) {
#pragma unroll
		for (int j = 0; j < PP; ++j) {
			const int pid = threadIdx.x + j * NTHR;
			if (pid < NS) {
				const int r = pid / (32 * MT), e = (pid / MT) % 32;
				const int2* a = pt + (size_t)(rt0 + r) * 32 + e;
				asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(en[j].x), "=r"(en[j].y) : "l"(a));
			} else {
				en[j] = make_int2((int)0xFFFF0000, 0);
			}
		}
	}
	PBD void gather(const __nv_bfloat16* __restrict__ xh, int m, int K) {
#pragma unroll
		for (int j = 0; j < PP; ++j) {
			const int pid = threadIdx.x + j * NTHR;
			const int tk = pid % MT;
			const unsigned row = (unsigned)en[j].x >> 16;
			if (pid < NS && row < 16u && tk < m) {
				const unsigned* a = reinterpret_cast<const unsigned*>(xh + (size_t)tk * K + (en[j].x & 0xFFFE));
				asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(xr[j]) : "l"(a));
			} else {
				xr[j] = 0u;
			}
		}
	}
${V1}#pragma unroll
		for (int j = 0; j < PP; ++j) {
			const int pid = threadIdx.x + j * NTHR;
			if (pid < NS) {
				const int tk = pid % MT, re = pid / MT;
				if (tk == 0) srow[re] = (int)((unsigned)en[j].x >> 16);
				const unsigned xh16 = (en[j].x & 1) ? (xr[j] >> 16) : (xr[j] & 0xFFFFu);
${V2}			}
		}
	}
${V3}#pragma unroll 8
${V4}		return s;
	}
};
''')
_MOEX_T8 = Template(r'''template <int T, int S, int NPRE>
${V0}	TORCH_CHECK(M >= 1 && M <= T && M <= 32 && out.size(0) == M && out.size(1) == rt::RNE, "rt_form: shape");
${V1}	static bool set = false;
	if (!set) {
		TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "rt_form: smem");
		set = true;
	}
	cudaLaunchConfig_t lc = {};
	lc.gridDim = dim3(rt::RNE / 64, (M + T - 1) / T, S);
	lc.blockDim = dim3(256);
	lc.dynamicSmemBytes = smem;
	lc.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute la[1];
	la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	la[0].val.programmaticStreamSerializationAllowed = 1;
	lc.attrs = la;
	lc.numAttrs = 1;
${V2}																						(unsigned*)cnt.data_ptr<int>(), M, fp);
	TORCH_CHECK(le == cudaSuccess, "rt_form: launch failed ", cudaGetErrorString(le));
}
''')
_MOEX_T9 = Template(r'''${V0}		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
${V1}}
''')
_MOEX_T10 = Template(r'''${V0}		asm volatile(
${V1}				"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
${V2}				: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
					"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
					"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
					"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
${V3}					"+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
				: "l"(db), "n"(1));
}
''')
_MOEX_I11 = r'''DINL void wgmma_rs_n64(float* d, const unsigned* a, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
'''
_MOEX_I12 = r'''DINL void wgmma_ss_n64(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
		: "l"(da), "l"(db), "r"(acc));
}
'''
_MOEX_I13 = r'''DINL void wgmma_n64(float* d, uint64_t da, uint64_t db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
		: "l"(da), "l"(db), "r"(1));
}
'''
_MOEX_I14 = r'''DINL void wgmma_rs_n32(float* d, const unsigned* a, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
'''
_MOEX_T15 = Template(r'''${V0}	static PFN_cuTensorMapEncodeTiled_v12000 f = nullptr;
	if (!f) {
		void* p = nullptr;
		cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
		cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
		cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
${V1}		f = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
	}
	return f;
}
''')
_MOEX_I16 = r'''DINL void wgmma_ss_n32(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
		: "l"(da), "l"(db), "r"(acc));
}
'''
_MOEX_I17 = r'''DINL void wgmma_n32(float* d, uint64_t da, uint64_t db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
		: "l"(da), "l"(db), "r"(1));
}
'''
_MOEX_I18 = r'''DINL void wgmma_rs_n16(float* d, const unsigned* a, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
'''
_MOEX_I19 = r'''template <int BT> DINL void wgmma_rs_bt(float* d, const unsigned* a, uint64_t db, int acc) {
	if constexpr (BT == 256) wgmma_rs_n256(d, a, db, acc);
	else if constexpr (BT == 128) wgmma_rs_n128(d, a, db, acc);
	else if constexpr (BT == 64) wgmma_rs_n64(d, a, db, acc);
	else if constexpr (BT == 32) wgmma_rs_n32(d, a, db, acc);
	else if constexpr (BT == 16) wgmma_rs_n16(d, a, db, acc);
	else wgmma_rs_n8(d, a, db, acc);
}
'''
_MOEX_I20 = r'''template <int BT> DINL void wgmma_bt(float* d, uint64_t da, uint64_t db, int acc) {
	if constexpr (BT == 256) wgmma_ss_n256(d, da, db, acc);
	else if constexpr (BT == 128) wgmma_ss_n128(d, da, db, acc);
	else if constexpr (BT == 64) wgmma_ss_n64(d, da, db, acc);
	else if constexpr (BT == 32) wgmma_ss_n32(d, da, db, acc);
	else if constexpr (BT == 16) wgmma_ss_n16(d, da, db, acc);
	else wgmma_ss_n8(d, da, db, acc);
}
'''
_MOEX_T21 = Template(r'''${V0}		if constexpr (USE_LS) {
		 sA = __hadd2(sA, __hadd2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wA & 0xFFFFu), __NV_E4M3)),
															__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wA >> 16), __NV_E4M3))));
		 sB = __hadd2(sB, __hadd2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wB & 0xFFFFu), __NV_E4M3)),
															__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wB >> 16), __NV_E4M3))));
		}
	 }
	 if constexpr (USE_LS) {
		lsr[0] += __low2float(sA) + __high2float(sA);
		lsr[1] += __low2float(sB) + __high2float(sB);
	 }
${V1}''')
_MOEX_T22 = Template(r'''${V0}		named_bar_sync(1, 256);
		mbar_wait(escb, 0);
		const int ne = esc_off[rt * S + ks + 1] - esc_off[rt * S + ks];
		const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
${V1}		if (BT <= 32) {
			for (int u = ctid; u < ne * BT; u += 256) {
				const int e = u / BT, t = u % BT;
				const int2 d = ED[e];
${V2}				atomicAdd(P + t * PR + (d.x >> 16), fmaf(__int_as_float(d.y), xv, -3.0517578125e-05f * xv));
			}
		} else if (ctid < BT) {
			const int t = ctid;
			for (int e = 0; e < ne; e++) {
				const int2 d = ED[e];
${V3}				P[t * PR + (d.x >> 16)] += fmaf(__int_as_float(d.y), xv, -3.0517578125e-05f * xv);
			}
		}
	}
''')
_MOEX_T23 = Template(r'''${V0}			const int e0 = esc_off[rt * S + ks], ne = esc_off[rt * S + ks + 1] - e0;
			int2* ED = reinterpret_cast<int2*>(sm + AREG);
			for (int u = lane; u < ne; u += 32) ED[u] = make_int2(esc_rk[e0 + u], __float_as_int(esc_w[e0 + u]));
			__syncwarp();
			if (lane == 0) {
				if (pdlw) asm volatile("griddepcontrol.wait;" ::: "memory");
				asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmxe) : "memory");
				mbar_expect_tx(escb, (unsigned)(ne * BT * 16));
				for (int e = 0; e < ne; e++)
					tma_2d(base + AREG + MAXE * 8 + e * BT * 16, &tmxe, (ED[e].x & 0xFFFF) & ~7, tt * BT, escb);
			}
		}
''')
_MOEX_T24 = Template(r'''${V0}			float4 s0, s1;
			const float* sp0 = p.stream + post_off + (size_t)(8 * idx);
			const float* sp1 = sp0 + 4;
			asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
									 : "=f"(s0.x), "=f"(s0.y), "=f"(s0.z), "=f"(s0.w) : "l"(sp0) : "memory");
			asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
									 : "=f"(s1.x), "=f"(s1.y), "=f"(s1.z), "=f"(s1.w) : "l"(sp1) : "memory");
${V1}		}
''')
_MOEX_T25 = Template(r'''		for (int j = 0; j < J; j++) {
${V0}			const int q = (j * S + S - 1) / J, qb = J * q / S;
			if (q != ks) {
				const size_t unit = ((size_t)(tile * S + q) * S + ks) * (JQ * 256) + (size_t)(j - qb) * 256 + ctid;
				if constexpr (XB == 0)
					__stcg(ws4 + unit, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
				else
					__stcg(ws2 + unit, make_uint2(pack_bf16x2(acc[4 * j], acc[4 * j + 1]), pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3])));
			}
		}
''')
_MOEX_I26 = r'''			for (int r = 0; r < S - 1; r++) {
				const int w = r < ks ? r : r + 1;
				const size_t unit = ((size_t)(tile * S + ks) * S + w) * (JQ * 256) + (size_t)jj * 256 + ctid;
				if constexpr (XB == 0) {
					pv[jj][r] = (jb + jj < je) ? __ldcg(ws4 + unit) : make_float4(0.f, 0.f, 0.f, 0.f);
				} else {
					const uint2 u = (jb + jj < je) ? __ldcg(ws2 + unit) : make_uint2(0u, 0u);
					const float2 a = unpack_bf16x2(u.x), b = unpack_bf16x2(u.y);
					pv[jj][r] = make_float4(a.x, a.y, b.x, b.y);
				}
			}
'''
_MOEX_I27 = r'''	if (EPR == 1) {
		named_bar_sync(1, 256);
		if (ctid == 0) {
			const unsigned want = *gen_s + 1u;
			while ((int)(ld_acquire_gpu(cnt + 2048 + tile) - want) < 0) { }
		}
		named_bar_sync_d(1, 256);
		float* of = reinterpret_cast<float*>(outv);
		for (int u = ctid; u < BT * QW; u += 256) {
			const int tg = tt * BT + u / QW;
			if (tg < M) red_add_f4(of + (size_t)tg * N + rt * BN + 4 * (u % QW), P4[(u / QW) * RW + u % QW]);
		}
		return;
	}
'''
_MOEX_T28 = Template(r'''		if (EPR == 1 && ks == 0 && tid >= 32) {
			float* of = reinterpret_cast<float*>(outv);
			const int rows = min(BT, M - tt * BT);
			for (int u = tid - 32; u < rows * (BN / 4); u += 96)
				*reinterpret_cast<float4*>(of + (size_t)(tt * BT + u / (BN / 4)) * N + rt * BN + 4 * (u % (BN / 4))) =
					make_float4(0.f, 0.f, 0.f, 0.f);
			__threadfence();
${V0}			if (tid == 32) st_release_gpu(cnt + 2048 + tile, *gen_s + 1u);
		}
''')
_MOEX_I29 = r'''			for (int c4 = 0; c4 < 4; c4++) {
				const __nv_bfloat162 u0 = *reinterpret_cast<const __nv_bfloat162*>(&raw[rr][c4].x);
				const __nv_bfloat162 u1 = *reinterpret_cast<const __nv_bfloat162*>(&raw[rr][c4].y);
				x[rr][4 * c4 + 0] = __bfloat162float(u0.x); x[rr][4 * c4 + 1] = __bfloat162float(u0.y);
				x[rr][4 * c4 + 2] = __bfloat162float(u1.x); x[rr][4 * c4 + 3] = __bfloat162float(u1.y);
			}
'''
_MOEX_I30 = r'''		if (ctid == 0) {
			const unsigned old = atom_add_acqrel_gpu(cnt + tile, 1u);
			if (old % (unsigned)S != (unsigned)(S - 1)) {
				const unsigned target = old - old % (unsigned)S + (unsigned)S;
				while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
			}
		}
'''
_B1F_GXT_SRC = "".join([
r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
namespace gxt {
''',
_MOEX_B3,
r'''#define B1F_R 8
struct MomP { const float* s; const float* alpha; const float* beta; double* mg; const unsigned* par; unsigned* cur; };
__device__ __forceinline__ void b1f_cp16(float* dst, const float* src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void b1f_red_f64(double* p, double v) {
	asm volatile("red.relaxed.gpu.global.add.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory");
}
''',
_MOEX_T1.substitute(V0=r'''gxt_mom_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,
			const int2* __restrict__ pt, float vdec, float oscale, int nc, int m, int n, uint32_t km, uint32_t kc,
			const MomP mp) {
	const unsigned b1f_p = __ldcg(mp.par) & 1u;
''', V1=r'''	asm volatile("griddepcontrol.launch_dependents;");
	float* ms = reinterpret_cast<float*>(smem_raw + smem_bytes<R, G, MT, EM>());
''', V2=r'''		if (w > R * G + 1) return;
		if (w == R * G + 1) {
			for (int i = lane; i < MT * ROWS / 4; i += 32) {
				const int tk = i / (ROWS / 4), c4 = (i % (ROWS / 4)) * 4;
				if (tk < m) b1f_cp16(ms + tk * ROWS + c4, mp.s + (size_t)tk * n + (size_t)rb * ROWS + c4);
				else *reinterpret_cast<float4*>(ms + tk * ROWS + c4) = make_float4(0.f, 0.f, 0.f, 0.f);
			}
			for (int i = lane; i < ROWS / 4; i += 32) {
				b1f_cp16(ms + MT * ROWS + 4 * i, mp.alpha + (size_t)rb * ROWS + 4 * i);
				b1f_cp16(ms + MT * ROWS + ROWS + 4 * i, mp.beta + (size_t)rb * ROWS + 4 * i);
			}
			asm volatile("cp.async.wait_all;" ::: "memory");
			gxt_join<R * G * 32 + (EM == 2 ? 64 : 0)>();
			return;
		}
''', V3=r'''''', V4=r'''					xv[i] = (e < nesc) ? __bfloat162float(__ldg(xh + (size_t)tk * K + (d[i].x & 0xFFFF))) : 0.f;
''', V5=r'''			gxt_join<R * G * 32 + (EM == 2 ? 64 : 0)>();
''', V6=r'''''', V7=r'''			xb[u][q][0] = __ldg(xp[q] + u * 8);
			xb[u][q][1] = __ldg(xp[q] + u * 8 + 1);
''', V8=r'''				xb[u][q][0] = __ldg(xp[q] + (s + U) * 8);
				xb[u][q][1] = __ldg(xp[q] + (s + U) * 8 + 1);
''', V9=r'''	gxt_join<R * G * 32 + (EM == 2 ? 64 : 0)>();
''', V10=r'''		__nv_bfloat162 lo = __floats2bfloat162_rn(v.x * oscale, v.y * oscale);
		__nv_bfloat162 hi = __floats2bfloat162_rn(v.z * oscale, v.w * oscale);
''', V11=r'''''', V12=r'''		float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
		if (tok < m) {
			const float2 bl = __bfloat1622float2(lo), bh = __bfloat1622float2(hi);
			const float bb[4] = {bl.x, bl.y, bh.x, bh.y};
#pragma unroll
			for (int j = 0; j < 4; ++j) {
				const float res = ms[MT * ROWS + row4 + j] * ms[tok * ROWS + row4 + j];
				const float sb = ms[MT * ROWS + ROWS + row4 + j] * bb[j];
				p0 = fmaf(bb[j], bb[j], p0);
				p1 = fmaf(res, res, p1);
				p2 = fmaf(res, sb, p2);
				p3 = fmaf(sb, sb, p3);
			}
		}
#pragma unroll
		for (int o = 8; o >= 1; o >>= 1) {
			p0 += __shfl_xor_sync(0xffffffffu, p0, o);
			p1 += __shfl_xor_sync(0xffffffffu, p1, o);
			p2 += __shfl_xor_sync(0xffffffffu, p2, o);
			p3 += __shfl_xor_sync(0xffffffffu, p3, o);
		}
		if ((i4 & 15) < 4 && tok < m) {
			const int q = i4 & 3;
			b1f_red_f64(mp.mg + (size_t)b1f_p * (32 * B1F_R * 4) + ((size_t)tok * B1F_R + (blockIdx.x & (B1F_R - 1))) * 4 + q,
									(double)(q == 0 ? p0 : q == 1 ? p1 : q == 2 ? p2 : p3));
		}
		if (blockIdx.x == 0 && i4 == 0) {
			*mp.cur = b1f_p;
			mp.cur[1] += 1u;
		}
'''),
r'''#define TRIGW 1
#define LDCA 1
__device__ __forceinline__ uint4 opd16_ldx(const uint4* p) {
	if (LDCA) return __ldca(p);
	uint4 r;
	asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
	return r;
}
''',
_MOEX_T1.substitute(V0=r'''gxt_mom_pd_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,
			const int2* __restrict__ pt, float vdec, float oscale, int nc, int m, int n, uint32_t km, uint32_t kc,
			const MomP mp) {
	const unsigned b1f_p = __ldcg(mp.par) & 1u;
''', V1=r'''	float* ms = reinterpret_cast<float*>(smem_raw + smem_bytes<R, G, MT, EM>());
''', V2=r'''		if (w > R * G + 1) return;
		if (w == R * G + 1) {
			for (int i = lane; i < MT * ROWS / 4; i += 32) {
				const int tk = i / (ROWS / 4), c4 = (i % (ROWS / 4)) * 4;
				if (tk < m) b1f_cp16(ms + tk * ROWS + c4, mp.s + (size_t)tk * n + (size_t)rb * ROWS + c4);
				else *reinterpret_cast<float4*>(ms + tk * ROWS + c4) = make_float4(0.f, 0.f, 0.f, 0.f);
			}
			for (int i = lane; i < ROWS / 4; i += 32) {
				b1f_cp16(ms + MT * ROWS + 4 * i, mp.alpha + (size_t)rb * ROWS + 4 * i);
				b1f_cp16(ms + MT * ROWS + ROWS + 4 * i, mp.beta + (size_t)rb * ROWS + 4 * i);
			}
			asm volatile("cp.async.wait_all;" ::: "memory");
			gxt_join<R * G * 32 + (EM == 2 ? 64 : 0)>();
			return;
		}
''', V3=r'''			asm volatile("griddepcontrol.wait;" ::: "memory");
''', V4=r'''					xv[i] = (e < nesc) ? __bfloat162float(__ldcg(xh + (size_t)tk * K + (d[i].x & 0xFFFF))) : 0.f;
''', V5=r'''			gxt_join<R * G * 32 + (EM == 2 ? 64 : 0)>();
''', V6=r'''	}
	if (TRIGW) asm volatile("griddepcontrol.launch_dependents;");
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (!TRIGW) asm volatile("griddepcontrol.launch_dependents;");
#pragma unroll
	for (int u = 0; u < U; ++u) {
''', V7=r'''			xb[u][q][0] = opd16_ldx(xp[q] + u * 8);
			xb[u][q][1] = opd16_ldx(xp[q] + u * 8 + 1);
''', V8=r'''				xb[u][q][0] = opd16_ldx(xp[q] + (s + U) * 8);
				xb[u][q][1] = opd16_ldx(xp[q] + (s + U) * 8 + 1);
''', V9=r'''	gxt_join<R * G * 32 + (EM == 2 ? 64 : 0)>();
''', V10=r'''		__nv_bfloat162 lo = __floats2bfloat162_rn(v.x * oscale, v.y * oscale);
		__nv_bfloat162 hi = __floats2bfloat162_rn(v.z * oscale, v.w * oscale);
''', V11=r'''''', V12=r'''		float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
		if (tok < m) {
			const float2 bl = __bfloat1622float2(lo), bh = __bfloat1622float2(hi);
			const float bb[4] = {bl.x, bl.y, bh.x, bh.y};
#pragma unroll
			for (int j = 0; j < 4; ++j) {
				const float res = ms[MT * ROWS + row4 + j] * ms[tok * ROWS + row4 + j];
				const float sb = ms[MT * ROWS + ROWS + row4 + j] * bb[j];
				p0 = fmaf(bb[j], bb[j], p0);
				p1 = fmaf(res, res, p1);
				p2 = fmaf(res, sb, p2);
				p3 = fmaf(sb, sb, p3);
			}
		}
#pragma unroll
		for (int o = 8; o >= 1; o >>= 1) {
			p0 += __shfl_xor_sync(0xffffffffu, p0, o);
			p1 += __shfl_xor_sync(0xffffffffu, p1, o);
			p2 += __shfl_xor_sync(0xffffffffu, p2, o);
			p3 += __shfl_xor_sync(0xffffffffu, p3, o);
		}
		if ((i4 & 15) < 4 && tok < m) {
			const int q = i4 & 3;
			b1f_red_f64(mp.mg + (size_t)b1f_p * (32 * B1F_R * 4) + ((size_t)tok * B1F_R + (blockIdx.x & (B1F_R - 1))) * 4 + q,
									(double)(q == 0 ? p0 : q == 1 ? p1 : q == 2 ? p2 : p3));
		}
		if (blockIdx.x == 0 && i4 == 0) {
			*mp.cur = b1f_p;
			mp.cur[1] += 1u;
		}
'''),
r'''}
static int g_gxt_mom_pdl = 0;
void gxt_mom_pdl(int64_t v) { g_gxt_mom_pdl = (int)v; }
void gxt_mom_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m, int64_t n,
										int64_t k, at::Tensor s, at::Tensor alpha, at::Tensor beta, at::Tensor mg, at::Tensor ctl) {
	auto st = at::cuda::getCurrentCUDAStream();
	const int nc = (int)(k / 64);
	TORCH_CHECK(nc == 4 * 4 && n == 8192 && m >= 1 && m <= 16, "gxt_mom: shape");
	TORCH_CHECK(s.dtype() == at::kFloat && s.is_contiguous() && s.size(0) >= m && s.size(1) == n, "gxt_mom: s");
	TORCH_CHECK(alpha.dtype() == at::kFloat && beta.dtype() == at::kFloat && alpha.numel() == n && beta.numel() == n, "gxt_mom: alpha / beta");
	TORCH_CHECK(mg.dtype() == at::kDouble && mg.is_contiguous() && mg.numel() >= 2 * 32 * B1F_R * 4, "gxt_mom: mg");
	TORCH_CHECK(ctl.dtype() == at::kInt && ctl.is_contiguous() && ctl.numel() >= 64, "gxt_mom: ctl");
	auto kfn = gxt::gxt_mom_k<4, 4, 4, 2, 16, 2>;
	const int smem = gxt::smem_bytes<4, 4, 16, 2>() + (16 * 64 + 2 * 64) * 4;
	static int set_ = 0;
	if (set_ < smem) {
		TORCH_CHECK(cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "gxt_mom smem");
		set_ = smem;
	}
	const gxt::MomP mp{s.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(), mg.data_ptr<double>(),
										 (const unsigned*)ctl.data_ptr<int>(), (unsigned*)ctl.data_ptr<int>() + 32};
	if (g_gxt_mom_pdl) {
		auto kpd = gxt::gxt_mom_pd_k<4, 4, 4, 2, 16, 2>;
		static int setpd_ = 0;
		if (setpd_ < smem) {
			TORCH_CHECK(cudaFuncSetAttribute(kpd, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "gxt_mom_pd smem");
			setpd_ = smem;
		}
		cudaLaunchConfig_t cfg_ = {};
		cfg_.gridDim = dim3((unsigned)(n / (4 * 16)));
		cfg_.blockDim = dim3((unsigned)gxt::nthreads<4, 4, 2>());
		cfg_.dynamicSmemBytes = smem;
		cfg_.stream = st;
		cudaLaunchAttribute at_[2];
		at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		at_[0].val.programmaticStreamSerializationAllowed = 1;
		at_[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
		at_[1].val.sharedMemCarveout = 25;
		cfg_.attrs = at_;
		cfg_.numAttrs = g_gxt_mom_pdl == 2 ? 2 : 1;
		TORCH_CHECK(cudaLaunchKernelEx(&cfg_, kpd, (const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)y.data_ptr(),
				(const int2*)pt.data_ptr(), (float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u, mp) == cudaSuccess,
				"gxt_mom_pd launch");
	} else {
		kfn<<<(unsigned)(n / (4 * 16)), gxt::nthreads<4, 4, 2>(), smem, st>>>(
				(const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)y.data_ptr(),
				(const int2*)pt.data_ptr(), (float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u, mp);
	}
	TORCH_CHECK(cudaGetLastError() == cudaSuccess, "gxt_mom launch");
}
''',
])
_B1F_OKP_SRC = "".join([
r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
#include <cuda.h>
#include <cuda_bf16.h>
''',
_MOEX_B0,
r'''PBO void wgmma_ss_n32(float* d, uint64_t da, uint64_t db, int acc) {
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
				: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
				: "l"(da), "l"(db), "r"(acc));
}
template <int N> PBO void wgmma_ss_n(float* d, uint64_t da, uint64_t db, int acc) {
	static_assert(N == 32, "okp_o32: n32 only");
	wgmma_ss_n32(d, da, db, acc);
}
PBO unsigned cluster_rank() {
	unsigned r;
	asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
	return r;
}
PBO void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
PBO void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
PBO void mbar_arrive(unsigned bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
PBO void mbar_arrive_peer(unsigned bar, unsigned cta) {
	asm volatile("{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [ra];\n}\n"
							 :: "r"(bar), "r"(cta) : "memory");
}
PBO void tma_3d(unsigned dst, const CUtensorMap* map, int c0, int c1, int c2, unsigned bar, uint64_t pol) {
	asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
							 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol) : "memory");
}
PBO void tma_2d_mc_nohint(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar, uint16_t mask) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
							 " [%0], [%1, {%2, %3}], [%4], %5;"
							 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
PBO void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
}
namespace pf {
using namespace pbo;
PBO void grid_dep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
PBO void grid_dep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
#define B1F_R 8
struct MomP { const float* s; const float* alpha; const float* beta; double* mg; const unsigned* par; unsigned* cur; int m; };
PBO void b1f_bulk_g2s(unsigned dst, const void* src, unsigned bytes, unsigned bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
PBO void b1f_red_f64(double* p, double v) {
	asm volatile("red.relaxed.gpu.global.add.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory");
}
PBO uint4 b1f_lds128(unsigned a) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
	return v;
}
template <int BN, int XST, int MC, int TRG, int WL, int PR>
__global__ void __launch_bounds__(160, 1) okp_mom_k(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx,
																								const __grid_constant__ CUtensorMap to, unsigned long long* __restrict__ tl,
																								const char* __restrict__ wt, const MomP mp) {
	static_assert(BN == 32 && MC == 0 && PR == 0 && XST == 16, "b1f: okp_mom is okp<32, 16, 0, 1, 0, 0>");
	unsigned b1f_p = 0u;
	constexpr int NKT = 16, WB = 64 * 128, XB = BN * 128, NWG = 4;
	constexpr int J = BN / 8;
	static_assert(BN % 16 == 0 && BN <= 256 && XST >= 2 && XST <= NKT, "okp config");
	static_assert(NKT * WB + XST * XB + 8 * (NWG + 2 * XST) + 1024 <= 232448, "okp smem");
	static_assert(BN * 128 <= NKT * WB, "okp: the epilogue tile must fit the W region");
	extern __shared__ __align__(1024) char smem_raw[];
	const unsigned base = (smem_u32(smem_raw) + 1023u) & ~1023u;
	const unsigned xbase = base + NKT * WB;
	const unsigned wfull = xbase + XST * XB, xfull = wfull + 8 * NWG, xempty = xfull + 8 * XST;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int n0 = blockIdx.x * 64;
	constexpr int MS = ((NKT * WB + XST * XB + 8 * (NWG + 2 * XST)) + 15) & ~15;
	const float* ms = reinterpret_cast<const float*>(smem_raw + (base - smem_u32(smem_raw)) + MS);
	const unsigned msa = base + MS, mmb = msa + (BN * 64 + 128) * 4;
	const unsigned rank = MC ? cluster_rank() : 0u;
	if (warp == 4) {
		if (lane == 0) {
			for (int g = 0; g < NWG; g++) mbar_init(wfull + 8 * g, 1);
			for (int s = 0; s < XST; s++) {
				mbar_init(xfull + 8 * s, 1);
				mbar_init(xempty + 8 * s, MC ? 2 : 1);
			}
			mbar_init(mmb, 1);
			asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
			const uint64_t pw = policy_evict_first();
#pragma unroll 1
			for (int g = 0; g < NWG; g++) {
				mbar_expect_tx(wfull + 8 * g, 4 * WB);
				if constexpr (WL == 0) {
#pragma unroll
					for (int j = 0; j < 4; j++) tma_2d(base + (4 * g + j) * WB, &tw, 64 * (4 * g + j), n0, wfull + 8 * g, pw);
				} else if constexpr (WL == 1) {
					tma_3d(base + 4 * g * WB, &tw, 0, n0, 4 * g, wfull + 8 * g, pw);
				} else {
					asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
											 :: "r"(base + 4 * g * WB), "l"(wt + ((size_t)blockIdx.x * NKT + 4 * g) * WB), "r"(4 * WB), "r"(wfull + 8 * g), "l"(pw) : "memory");
				}
			}
			mbar_expect_tx(mmb, (unsigned)(mp.m * 256 + 512));
			for (int t = 0; t < mp.m; t++) b1f_bulk_g2s(msa + t * 256, mp.s + (size_t)t * 8192 + n0, 256, mmb);
			b1f_bulk_g2s(msa + BN * 256, mp.alpha + n0, 256, mmb);
			b1f_bulk_g2s(msa + BN * 256 + 256, mp.beta + n0, 256, mmb);
		}
		__syncwarp();
	}
	if constexpr (MC) {
		cluster_arrive();
		cluster_wait();
	} else {
		__syncthreads();
	}
	if (warp == 4) {
		if (lane == 0) {
			grid_dep_wait();
#pragma unroll 1
			for (int i = 0; i < (PR ? 0 : NKT); i++) {
				const int s = i % XST;
				if (i >= XST) mbar_wait(xempty + 8 * s, (unsigned)(((i / XST) - 1) & 1));
				mbar_expect_tx(xfull + 8 * s, XB);
				if constexpr (MC) tma_2d_mc_nohint(xbase + s * XB + rank * (XB / 2), &tx, 64 * i, (int)rank * (BN / 2), xfull + 8 * s, (uint16_t)3);
				else tma_2d_nohint(xbase + s * XB, &tx, 64 * i, 0, xfull + 8 * s);
			}
		}
		__syncwarp();
	} else if constexpr (PR == 1) {
		for (int g = 0; g < NWG; g++) mbar_wait(wfull + 8 * g, 0u);
	} else {
		float acc[BN / 2];
#pragma unroll
		for (int q = 0; q < BN / 2; q++) acc[q] = 0.f;
		if constexpr (XST == NKT) {
#pragma unroll 1
			for (int g = 0; g < NWG; g++) {
				mbar_wait(wfull + 8 * g, 0u);
#pragma unroll
				for (int j = 0; j < 4; j++) mbar_wait(xfull + 8 * (4 * g + j), 0u);
				if (g == 0) b1f_p = __ldcg(mp.par) & 1u;
				__syncwarp();
				wg_fence();
#pragma unroll
				for (int j = 0; j < 4; j++) {
					const unsigned wst = base + (4 * g + j) * WB, xst = xbase + (4 * g + j) * XB;
#pragma unroll
					for (int kk = 0; kk < 4; kk++) wgmma_ss_n<BN>(acc, desc_sw128(wst + kk * 32), desc_sw128(xst + kk * 32), 1);
				}
				wg_commit();
			}
			if constexpr (TRG) grid_dep_launch();
		} else {
#pragma unroll 1
		for (int i = 0; i < NKT; i++) {
			const int s = i % XST;
			if ((i & 3) == 0) mbar_wait(wfull + 8 * (i >> 2), 0u);
			mbar_wait(xfull + 8 * s, (unsigned)((i / XST) & 1));
			__syncwarp();
			wg_fence();
			const unsigned wst = base + i * WB, xst = xbase + s * XB;
#pragma unroll
			for (int kk = 0; kk < 4; kk++) wgmma_ss_n<BN>(acc, desc_sw128(wst + kk * 32), desc_sw128(xst + kk * 32), 1);
			wg_commit();
			if constexpr (TRG) {
				if (i == NKT - 1) grid_dep_launch();
			}
			wg_wait<1>();
			if (tid == 0 && i >= 1) {
				const int sp = (i - 1) % XST;
				mbar_arrive(xempty + 8 * sp);
				if constexpr (MC) mbar_arrive_peer(xempty + 8 * sp, rank ^ 1u);
			}
		}
		}
		wg_wait<0>();
		{
			const int w4 = tid >> 5, mi = lane >> 3, rr = lane & 7;
			const int q = 2 * w4 + (mi & 1);
#pragma unroll
			for (int j0 = 0; j0 < J; j0 += 2) {
				const int t = 8 * (j0 + (mi >> 1)) + rr;
				stsm_x4_trans(base + (unsigned)(t * 128 + ((q ^ rr) << 4)), pack_bf16x2(acc[4 * j0], acc[4 * j0 + 1]),
											pack_bf16x2(acc[4 * j0 + 2], acc[4 * j0 + 3]), pack_bf16x2(acc[4 * j0 + 4], acc[4 * j0 + 5]),
											pack_bf16x2(acc[4 * j0 + 6], acc[4 * j0 + 7]));
			}
		}
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
		named_sync(1, 128);
		if (tid == 0) {
			tma_store_2d(&to, n0, 0, base);
			asm volatile("cp.async.bulk.commit_group;" ::: "memory");
			asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
		}
		{
			mbar_wait(mmb, 0u);
			const int t = tid >> 2, part = tid & 3;
			float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
			if (t < mp.m) {
#pragma unroll
				for (int qq = 0; qq < 2; qq++) {
					const int q = 2 * part + qq;
					const uint4 v = b1f_lds128(base + (unsigned)(t * 128 + ((q ^ (t & 7)) << 4)));
					const unsigned vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
					for (int e = 0; e < 4; e++) {
						const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv[e]));
						const float bb[2] = {b2.x, b2.y};
#pragma unroll
						for (int h = 0; h < 2; h++) {
							const int c = 8 * q + 2 * e + h;
							const float res = ms[BN * 64 + c] * ms[t * 64 + c];
							const float sb = ms[BN * 64 + 64 + c] * bb[h];
							p0 = fmaf(bb[h], bb[h], p0);
							p1 = fmaf(res, res, p1);
							p2 = fmaf(res, sb, p2);
							p3 = fmaf(sb, sb, p3);
						}
					}
				}
			}
#pragma unroll
			for (int o = 2; o >= 1; o >>= 1) {
				p0 += __shfl_xor_sync(0xffffffffu, p0, o);
				p1 += __shfl_xor_sync(0xffffffffu, p1, o);
				p2 += __shfl_xor_sync(0xffffffffu, p2, o);
				p3 += __shfl_xor_sync(0xffffffffu, p3, o);
			}
			if (t < mp.m)
				b1f_red_f64(mp.mg + (size_t)b1f_p * (32 * B1F_R * 4) + ((size_t)t * B1F_R + (blockIdx.x & (B1F_R - 1))) * 4 + part,
										(double)(part == 0 ? p0 : part == 1 ? p1 : part == 2 ? p2 : p3));
			if (blockIdx.x == 0 && tid == 0) {
				*mp.cur = b1f_p;
				mp.cur[1] += 1u;
			}
		}
	}
	if constexpr (MC) {
		__syncwarp();
		cluster_arrive();
		cluster_wait();
	}
}
template <int BN, int XST> constexpr int okp_smem() { return 16 * 64 * 128 + XST * BN * 128 + 8 * (4 + 2 * XST) + 1024 + 64; }
}
static PFN_cuTensorMapEncodeTiled_v12000 okp_encode_fn() {
''',
_MOEX_B27,
r'''		TORCH_CHECK(p != nullptr, "okp: no cuTensorMapEncodeTiled");
		f = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
	}
	return f;
}
static CUtensorMap okp_map(void* ptr, int cols, int rows, int box_rows) {
	CUtensorMap mp;
	cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
	cuuint64_t gstr[1] = {(cuuint64_t)cols * 2};
	cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
	cuuint32_t es[2] = {1, 1};
	const CUresult r = okp_encode_fn()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, gdim, gstr, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
																		 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "okp: tensor map encode ", (int)r);
	return mp;
}
void okp_mom_launch(at::Tensor x, at::Tensor w, at::Tensor out, at::Tensor s, at::Tensor alpha, at::Tensor beta, at::Tensor mg,
										at::Tensor ctl) {
	const int m = (int)x.size(0);
	TORCH_CHECK(m >= 1 && m <= 32 && x.size(1) == 1024 && w.size(0) == 8192 && w.size(1) == 1024 && out.size(0) == m
							&& out.size(1) == 8192 && x.is_contiguous() && w.is_contiguous() && out.is_contiguous()
							&& x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16
							&& (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0
							&& (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15) == 0, "okp_mom: shape / dtype / alignment");
	TORCH_CHECK(s.scalar_type() == at::kFloat && s.is_contiguous() && s.size(0) >= m && s.size(1) == 8192
							&& (reinterpret_cast<uintptr_t>(s.data_ptr()) & 15) == 0, "okp_mom: s");
	TORCH_CHECK(alpha.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat && alpha.numel() == 8192 && beta.numel() == 8192
							&& (reinterpret_cast<uintptr_t>(alpha.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(beta.data_ptr()) & 15) == 0,
							"okp_mom: alpha / beta");
	TORCH_CHECK(mg.scalar_type() == at::kDouble && mg.is_contiguous() && mg.numel() >= 2 * 32 * B1F_R * 4, "okp_mom: mg");
	TORCH_CHECK(ctl.scalar_type() == at::kInt && ctl.is_contiguous() && ctl.numel() >= 64, "okp_mom: ctl");
	auto kfn = pf::okp_mom_k<32, 16, 0, 1, 0, 0>;
	constexpr int smem = pf::okp_smem<32, 16>() + 32 * 64 * 4 + 2 * 64 * 4 + 64;
	static bool set_ = false;
	if (!set_) { TORCH_CHECK(cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "okp_mom smem"); set_ = true; }
	const CUtensorMap tw = okp_map(w.data_ptr(), 1024, 8192, 64), tx = okp_map(x.data_ptr(), 1024, m, 32),
										to = okp_map(out.data_ptr(), 8192, m, 32);
	const pf::MomP mp{s.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(), mg.data_ptr<double>(),
										(const unsigned*)ctl.data_ptr<int>(), (unsigned*)ctl.data_ptr<int>() + 32, m};
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(128); cfg.blockDim = dim3(160); cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = 1;
	TORCH_CHECK(cudaLaunchKernelEx(&cfg, kfn, tw, tx, to, (unsigned long long*)nullptr, (const char*)nullptr, mp) == cudaSuccess, "okp_mom launch");
}
''',
])
_B1F_RTK_SRC = "".join([
r'''#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
namespace rt {
''',
_MOEX_B10,
_MOEX_B1,
r'''				:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
''',
_MOEX_B14,
r'''DINL void named_bar_sync(int id, int n) { asm volatile("barrier.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL void named_bar_arrive(int id, int n) { asm volatile("barrier.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
''',
_MOEX_B6,
r'''DINL uint4 lds128(unsigned addr) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
	return v;
}
''',
_MOEX_B8,
_MOEX_I17,
_MOEX_I13,
_MOEX_T9.substitute(V0=r'''DINL void wgmma_n128(float* d, uint64_t da, uint64_t db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
''', V1=r'''		: "l"(da), "l"(db), "r"(1));
'''),
_MOEX_T6.substitute(V0=r'''DINL void wgmma_n256(float* d, uint64_t da, uint64_t db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
''', V1=r'''		: "l"(da), "l"(db), "r"(1));
'''),
_MOEX_B9,
r'''#define B1F_R 8
struct FormP {
	const float* alpha; const float* beta; const __nv_bfloat16* qw; double* mg; unsigned* ctl; unsigned long long* tl;
	const __nv_bfloat16* b; const float* s; __nv_bfloat16* xo; float* nso; float post_eps, pre_eps;
};
DINL float2 rbf2(float2 v) { return __bfloat1622float2(__float22bfloat162_rn(v)); }
DINL void sts128(unsigned a, uint4 v) {
	asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DINL uint4 ldcg128(const void* p) {
	uint4 v;
	asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
	return v;
}
template <int T, int S> __host__ __device__ constexpr int form_smem() { return wg_baroff<T, S>() + 1024 + 1024; }
template <int KTS> struct FormMap {
	static constexpr int LG = KTS == 4 ? 2 : 3, RG = 32 / KTS;
	DINL static int j(int u) { return u & 7; }
	DINL static int i(int u) { return (u >> 3) & (KTS - 1); }
	DINL static int g(int u) { return u >> (3 + LG); }
};
struct FormW { float a[8], b[8]; unsigned q[4]; };
template <int KTS>
DINL FormW form_w(const FormP& fp, int kb, int u) {
	const int c0 = kb + 64 * FormMap<KTS>::i(u) + 8 * FormMap<KTS>::j(u);
	const float4 a0 = __ldg(reinterpret_cast<const float4*>(fp.alpha + c0)), a1 = __ldg(reinterpret_cast<const float4*>(fp.alpha + c0) + 1);
	const float4 b0 = __ldg(reinterpret_cast<const float4*>(fp.beta + c0)), b1 = __ldg(reinterpret_cast<const float4*>(fp.beta + c0) + 1);
	const uint4 q = __ldg(reinterpret_cast<const uint4*>(fp.qw + c0));
	FormW w;
	w.a[0] = a0.x; w.a[1] = a0.y; w.a[2] = a0.z; w.a[3] = a0.w; w.a[4] = a1.x; w.a[5] = a1.y; w.a[6] = a1.z; w.a[7] = a1.w;
	w.b[0] = b0.x; w.b[1] = b0.y; w.b[2] = b0.z; w.b[3] = b0.w; w.b[4] = b1.x; w.b[5] = b1.y; w.b[6] = b1.z; w.b[7] = b1.w;
	w.q[0] = q.x; w.q[1] = q.y; w.q[2] = q.z; w.q[3] = q.w;
	return w;
}
template <int T, int KTS> struct FormIn {
	static constexpr int NR = T / FormMap<KTS>::RG;
	uint4 s0[NR], s1[NR], bw[NR];
};
template <int T, int KTS>
DINL void form_load_s(FormIn<T, KTS>& in, const FormP& fp, int M, int row0, int kb, int u) {
	using Mp = FormMap<KTS>;
	const int col = kb + 64 * Mp::i(u) + 8 * Mp::j(u);
#pragma unroll
	for (int v = 0; v < FormIn<T, KTS>::NR; v++) {
		const int gr = row0 + Mp::g(u) + Mp::RG * v;
		if (gr < M) {
			const uint4* p = reinterpret_cast<const uint4*>(fp.s + (size_t)gr * RK + col);
			in.s0[v] = __ldg(p);
			in.s1[v] = __ldg(p + 1);
		} else {
			in.s0[v] = make_uint4(0u, 0u, 0u, 0u);
			in.s1[v] = make_uint4(0u, 0u, 0u, 0u);
		}
	}
}
template <int T, int KTS>
DINL void form_load_b(FormIn<T, KTS>& in, const FormP& fp, int M, int row0, int kb, int u) {
	using Mp = FormMap<KTS>;
	const int col = kb + 64 * Mp::i(u) + 8 * Mp::j(u);
#pragma unroll
	for (int v = 0; v < FormIn<T, KTS>::NR; v++) {
		const int gr = row0 + Mp::g(u) + Mp::RG * v;
		in.bw[v] = gr < M ? ldcg128(fp.b + (size_t)gr * RK + col) : make_uint4(0u, 0u, 0u, 0u);
	}
}
template <int T, int KTS, int SST, int WSB>
DINL void form_x(unsigned base, const float2* rst, const FormIn<T, KTS>& in, const FormW& fw, const FormP& fp, int M, int row0,
								 int kb, int et, int u) {
	using Mp = FormMap<KTS>;
	const int j = Mp::j(u), i = Mp::i(u), g = Mp::g(u);
	const unsigned st = base + i * SST + WSB;
	const bool own = (i & 3) == et;
	const int col = kb + 64 * i + 8 * j;
#pragma unroll
	for (int v = 0; v < FormIn<T, KTS>::NR; v++) {
		const int r = g + Mp::RG * v;
		const unsigned bwv[4] = {in.bw[v].x, in.bw[v].y, in.bw[v].z, in.bw[v].w};
		const float sv[8] = {__uint_as_float(in.s0[v].x), __uint_as_float(in.s0[v].y), __uint_as_float(in.s0[v].z), __uint_as_float(in.s0[v].w),
												 __uint_as_float(in.s1[v].x), __uint_as_float(in.s1[v].y), __uint_as_float(in.s1[v].z), __uint_as_float(in.s1[v].w)};
		const float2 rp = rst[r];
		unsigned ov[4];
		float nsv[8];
#pragma unroll
		for (int q = 0; q < 4; q++) {
			const float2 res = make_float2(fw.a[2 * q] * sv[2 * q], fw.a[2 * q + 1] * sv[2 * q + 1]);
			const float2 val = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bwv[q]));
			const float2 nb = rbf2(make_float2(val.x * rp.x, val.y * rp.x));
			const float2 up = make_float2(fmaf(fw.b[2 * q], nb.x, res.x), fmaf(fw.b[2 * q + 1], nb.y, res.y));
			nsv[2 * q] = up.x;
			nsv[2 * q + 1] = up.y;
			float2 nz = make_float2(up.x * rp.y, up.y * rp.y);
			const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fw.q[q]));
			nz.x *= wf.x;
			nz.y *= wf.y;
			const __nv_bfloat162 o2 = __float22bfloat162_rn(nz);
			ov[q] = *reinterpret_cast<const unsigned*>(&o2);
		}
		const uint4 xv = make_uint4(ov[0], ov[1], ov[2], ov[3]);
		sts128(st + (unsigned)r * 128u + (unsigned)((j ^ (r & 7)) << 4), xv);
		const int gr = row0 + r;
		if (own && gr < M) {
			*reinterpret_cast<uint4*>(fp.xo + (size_t)gr * RK + col) = xv;
			uint4* np = reinterpret_cast<uint4*>(fp.nso + (size_t)gr * RK + col);
			np[0] = make_uint4(__float_as_uint(nsv[0]), __float_as_uint(nsv[1]), __float_as_uint(nsv[2]), __float_as_uint(nsv[3]));
			np[1] = make_uint4(__float_as_uint(nsv[4]), __float_as_uint(nsv[5]), __float_as_uint(nsv[6]), __float_as_uint(nsv[7]));
		}
	}
}
''',
_MOEX_T2.substitute(V0=r'''__global__ void __launch_bounds__(256, 1) rwg_form_k(const char* __restrict__ wp, float* __restrict__ out,
											 unsigned* __restrict__ cnt, int M, const __grid_constant__ FormP fp) {
''', V1=r'''''', V2=r'''	static_assert(NKT % S == 0 && wg_nst<T, S>() == KTS && (KTS == 4 || KTS == 8), "b1f12: every stage resident, KTS 4 / 8");
	static_assert(T == 16 || T == 32, "b1f12: T 16 / 32");
	static_assert(B1F_R == 8, "b1f12: the moment read maps 8 copies to 8 lanes");
	static_assert(form_smem<T, S>() <= 232448, "b1f12: smem");
	static_assert(NPRE >= 0 && NPRE <= KTS, "b1f12: W stages before the wait");
''', V3=r'''''', V4=r'''	const unsigned rstb = base + BAROFF + 528;
''', V5=r'''	const int kb = ks * KTS * 64, row0 = tt * T;
''', V6=r'''		for (int s = 0; s < KTS; s++) mbar_init(fullb + 8 * s, 1);
''', V7=r'''	const char* wsrc = wp + ((size_t)et * NKT + (size_t)ks * KTS) * WSB;
	if (tid == 0) {
		const uint64_t pol = policy_evict_first();
		for (int i = 0; i < NPRE; i++) {
			mbar_expect_tx(fullb + 8 * i, WSB);
			bulk_g2s(base + i * SST, wsrc + (size_t)i * WSB, WSB, fullb + 8 * i, pol);
		}
	}
''', V8=r'''	FormIn<T, KTS> in;
	form_load_s<T, KTS>(in, fp, M, row0, kb, tid);
''', V9=r'''''', V10=r'''			form_load_b<T, KTS>(in, fp, M, row0, kb, tid);
''', V11=r'''				const uint64_t pol = policy_evict_first();
''', V12=r'''			asm volatile("griddepcontrol.wait;" ::: "memory");
			form_load_b<T, KTS>(in, fp, M, row0, kb, tid);
''', V13=r'''''', V14=r'''''', V15=r'''		form_x<T, KTS, SST, WSB>(base, rst, in, fw, fp, M, row0, kb, et, tid);
''', V16=r'''		form_load_b<T, KTS>(in, fp, M, row0, kb, tid);
''', V17=r'''''', V18=r'''''', V21=r'''''', V22=r'''	form_x<T, KTS, SST, WSB>(base, rst, in, fw, fp, M, row0, kb, et, tid);
''', V23=r'''''', V24=r''''''),
r'''template <int T, int S> __host__ __device__ constexpr int form_soff_t() { return wg_baroff<T, S>() + 1024; }
template <int T, int S> __host__ __device__ constexpr int form_smem_t() { return form_soff_t<T, S>() + (NKT / S) * T * 256 + 1024; }
DINL void tma_store_2d(const CUtensorMap* map, int c0, int c1, unsigned src) {
	asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];"
							 :: "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
template <int T, int KTS, int SST, int WSB, int SOFF>
DINL void form_x_t(unsigned base, const float2* rst, int u, const FormW& fw) {
	using Mp = FormMap<KTS>;
	const int j = Mp::j(u), i = Mp::i(u), g = Mp::g(u);
	const unsigned st = base + i * SST;
	constexpr int NR = T / Mp::RG, CH = NR < 4 ? NR : 4;
	static_assert(NR % CH == 0, "b1f10: row chunks");
#pragma unroll
	for (int c = 0; c < NR / CH; c++) {
		uint4 bw[CH], s0[CH], s1[CH];
		float2 rpv[CH];
		unsigned xa[CH], sa[CH];
#pragma unroll
		for (int v = 0; v < CH; v++) {
			const int r = g + Mp::RG * (c * CH + v);
			xa[v] = st + WSB + (unsigned)r * 128u + (unsigned)((j ^ (r & 7)) << 4);
			sa[v] = base + SOFF + (unsigned)((i * T + r) * 256 + j * 32);
			bw[v] = lds128(xa[v]);
			s0[v] = lds128(sa[v]);
			s1[v] = lds128(sa[v] + 16);
			rpv[v] = rst[r];
		}
#pragma unroll
		for (int v = 0; v < CH; v++) {
			const unsigned bwv[4] = {bw[v].x, bw[v].y, bw[v].z, bw[v].w};
			const float sv[8] = {__uint_as_float(s0[v].x), __uint_as_float(s0[v].y), __uint_as_float(s0[v].z), __uint_as_float(s0[v].w),
													 __uint_as_float(s1[v].x), __uint_as_float(s1[v].y), __uint_as_float(s1[v].z), __uint_as_float(s1[v].w)};
			const float2 rp = rpv[v];
			unsigned ov[4];
			float nsv[8];
#pragma unroll
			for (int q = 0; q < 4; q++) {
				const float2 res = make_float2(fw.a[2 * q] * sv[2 * q], fw.a[2 * q + 1] * sv[2 * q + 1]);
				const float2 val = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bwv[q]));
				const float2 nb = rbf2(make_float2(val.x * rp.x, val.y * rp.x));
				const float2 up = make_float2(fmaf(fw.b[2 * q], nb.x, res.x), fmaf(fw.b[2 * q + 1], nb.y, res.y));
				nsv[2 * q] = up.x;
				nsv[2 * q + 1] = up.y;
				float2 nz = make_float2(up.x * rp.y, up.y * rp.y);
				const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fw.q[q]));
				nz.x *= wf.x;
				nz.y *= wf.y;
				const __nv_bfloat162 o2 = __float22bfloat162_rn(nz);
				ov[q] = *reinterpret_cast<const unsigned*>(&o2);
			}
			sts128(xa[v], make_uint4(ov[0], ov[1], ov[2], ov[3]));
			sts128(sa[v], make_uint4(__float_as_uint(nsv[0]), __float_as_uint(nsv[1]), __float_as_uint(nsv[2]), __float_as_uint(nsv[3])));
			sts128(sa[v] + 16, make_uint4(__float_as_uint(nsv[4]), __float_as_uint(nsv[5]), __float_as_uint(nsv[6]), __float_as_uint(nsv[7])));
		}
	}
}
''',
_MOEX_T2.substitute(V0=r'''__global__ void __launch_bounds__(256, 1) rwg_form_tk(const __grid_constant__ CUtensorMap tmb, const __grid_constant__ CUtensorMap tms,
											 const __grid_constant__ CUtensorMap tmo, const __grid_constant__ CUtensorMap tmn,
											 const char* __restrict__ wp, float* __restrict__ out, unsigned* __restrict__ cnt, int M,
											 const __grid_constant__ FormP fp) {
''', V1=r'''	constexpr int SOFF = form_soff_t<T, S>();
''', V2=r'''	static_assert(NKT % S == 0 && wg_nst<T, S>() == KTS && (KTS == 4 || KTS == 8), "b1f15 tk: every stage resident, KTS 4 / 8");
	static_assert(T == 16 || T == 32, "b1f15 tk: T 16 / 32");
	static_assert(B1F_R == 8, "b1f15 tk: the moment read maps 8 copies to 8 lanes");
	static_assert(form_smem_t<T, S>() <= 232448, "b1f15 tk: smem");
	static_assert(NPRE >= 0 && NPRE <= KTS, "b1f15 tk: W stages before the wait");
''', V3=r'''	const unsigned bbar = base + BAROFF + 256;
''', V4=r'''	const unsigned sbar = base + BAROFF + 520, rstb = base + BAROFF + 528;
''', V5=r'''	const int kb = ks * KTS * 64;
''', V6=r'''		for (int s = 0; s < KTS; s++) {
			mbar_init(fullb + 8 * s, 1);
			mbar_init(bbar + 8 * s, 1);
		}
		mbar_init(sbar, 1);
''', V7=r'''''', V8=r'''''', V9=r'''			const uint64_t pol = policy_evict_first();
			const char* wsrc = wp + ((size_t)et * NKT + (size_t)ks * KTS) * WSB;
			if (lane == 0) {
				asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmb) : "memory");
				mbar_expect_tx(sbar, KTS * T * 256);
				for (int i = 0; i < KTS; i++) tma_2d(base + SOFF + i * T * 256, &tms, kb + 64 * i, tt * T, sbar);
				for (int i = 0; i < NPRE; i++) {
					mbar_expect_tx(fullb + 8 * i, WSB);
					bulk_g2s(base + i * SST, wsrc + (size_t)i * WSB, WSB, fullb + 8 * i, pol);
				}
			}
			__syncwarp();
''', V10=r'''''', V11=r'''				for (int i = 0; i < KTS; i++) {
					mbar_expect_tx(bbar + 8 * i, T * 128);
					tma_2d(base + i * SST + WSB, &tmb, kb + 64 * i, tt * T, bbar + 8 * i);
				}
''', V12=r'''''', V13=r'''		mbar_wait(sbar, 0u);
''', V14=r'''		mbar_wait(bbar + 8 * FormMap<KTS>::i(tid), 0u);
''', V15=r'''		form_x_t<T, KTS, SST, WSB, SOFF>(base, rst, tid, fw);
''', V16=r'''''', V17=r'''''', V18=r'''	mbar_wait(sbar, 0u);
''', V21=r'''	mbar_wait(bbar + 8 * FormMap<KTS>::i(tid), 0u);
''', V22=r'''	form_x_t<T, KTS, SST, WSB, SOFF>(base, rst, tid, fw);
''', V23=r'''	if (ctid == 0) {
#pragma unroll
		for (int i = et; i < KTS; i += 4) {
			tma_store_2d(&tmo, kb + 64 * i, tt * T, base + i * SST + WSB);
			tma_store_2d(&tmn, kb + 64 * i, tt * T, base + SOFF + (unsigned)(i * T * 256));
		}
		asm volatile("cp.async.bulk.commit_group;" ::: "memory");
	}
''', V24=r'''	if (ctid == 0) {
		asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
	}
'''),
r'''}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
''',
_MOEX_T15.substitute(V0=r'''static PFN_cuTensorMapEncodeTiled_v12000 rt_encode_fn() {
''', V1=r'''		TORCH_CHECK(p != nullptr, "rt: cuTensorMapEncodeTiled unavailable");
'''),
r'''static CUtensorMap rt_form_map(void* ptr, CUtensorMapDataType dt, int esz, int rows, int box_rows, CUtensorMapSwizzle sw) {
	CUtensorMap tm;
	cuuint64_t gdim[2] = {(cuuint64_t)rt::RK, (cuuint64_t)rows};
	cuuint64_t gstr[1] = {(cuuint64_t)rt::RK * esz};
	cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
	cuuint32_t es[2] = {1, 1};
	const CUresult r = rt_encode_fn()(&tm, dt, 2, ptr, gdim, gstr, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
																		CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "rt_form: tensor map encode failed ", (int)r);
	return tm;
}
''',
_MOEX_T8.substitute(V0=r'''static void rt_run_form_t(const torch::Tensor& b, const torch::Tensor& s, const torch::Tensor& xo, const torch::Tensor& nso,
												const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& cnt, const rt::FormP& fp) {
	const int M = (int)b.size(0);
''', V1=r'''	const CUtensorMap tmb = rt_form_map(b.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, T, CU_TENSOR_MAP_SWIZZLE_128B);
	const CUtensorMap tms = rt_form_map(s.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, T, CU_TENSOR_MAP_SWIZZLE_NONE);
	const CUtensorMap tmo = rt_form_map(xo.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, T, CU_TENSOR_MAP_SWIZZLE_128B);
	const CUtensorMap tmn = rt_form_map(nso.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, T, CU_TENSOR_MAP_SWIZZLE_NONE);
	auto fn = rt::rwg_form_tk<T, S, NPRE>;
	constexpr int smem = rt::form_smem_t<T, S>();
''', V2=r'''	const cudaError_t le = cudaLaunchKernelEx(&lc, fn, tmb, tms, tmo, tmn, (const char*)wp.data_ptr(), out.data_ptr<float>(),
'''),
_MOEX_T8.substitute(V0=r'''static void rt_run_form(const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& cnt, int M, const rt::FormP& fp) {
''', V1=r'''	auto fn = rt::rwg_form_k<T, S, NPRE>;
	constexpr int smem = rt::form_smem<T, S>();
''', V2=r'''	const cudaError_t le = cudaLaunchKernelEx(&lc, fn, (const char*)wp.data_ptr(), out.data_ptr<float>(),
'''),
r'''void rt_wg_form(torch::Tensor b, torch::Tensor s, torch::Tensor xo, torch::Tensor nso, torch::Tensor wp, torch::Tensor out,
								torch::Tensor cnt, torch::Tensor alpha, torch::Tensor beta, torch::Tensor qw, torch::Tensor mg, torch::Tensor ctl,
								torch::Tensor tl, double post_eps, double pre_eps, int64_t cfg_id) {
	const int M = (int)b.size(0);
	auto a16 = [](const torch::Tensor& t) { return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0; };
	TORCH_CHECK(b.dtype() == at::kBFloat16 && b.is_contiguous() && b.size(1) == rt::RK && a16(b), "rt_form: b");
	TORCH_CHECK(s.dtype() == at::kFloat && s.is_contiguous() && s.size(0) == M && s.size(1) == rt::RK && a16(s), "rt_form: s");
	TORCH_CHECK(xo.dtype() == at::kBFloat16 && xo.is_contiguous() && xo.size(0) == M && xo.size(1) == rt::RK && a16(xo), "rt_form: xo");
	TORCH_CHECK(nso.dtype() == at::kFloat && nso.is_contiguous() && nso.size(0) == M && nso.size(1) == rt::RK && a16(nso), "rt_form: nso");
	TORCH_CHECK(alpha.dtype() == at::kFloat && beta.dtype() == at::kFloat && alpha.numel() == rt::RK && beta.numel() == rt::RK
							&& alpha.is_contiguous() && beta.is_contiguous() && a16(alpha) && a16(beta), "rt_form: alpha / beta");
	TORCH_CHECK(qw.dtype() == at::kBFloat16 && qw.numel() == rt::RK && qw.is_contiguous() && a16(qw), "rt_form: qw");
	TORCH_CHECK(mg.dtype() == at::kDouble && mg.is_contiguous() && mg.numel() >= 2 * 32 * B1F_R * 4
							&& (reinterpret_cast<uintptr_t>(mg.data_ptr()) & 127) == 0, "rt_form: mg");
	TORCH_CHECK(ctl.dtype() == at::kInt && ctl.is_contiguous() && ctl.numel() >= 64, "rt_form: ctl");
	TORCH_CHECK(tl.numel() == 0 || (tl.dtype() == at::kLong && tl.numel() >= 64 * 4 * 32), "rt_form: tl");
	TORCH_CHECK(cnt.dtype() == at::kInt && cnt.numel() >= rt::CNT_FLAG + 4, "rt_form: cnt");
	const rt::FormP fp{alpha.data_ptr<float>(), beta.data_ptr<float>(), (const __nv_bfloat16*)qw.data_ptr(), mg.data_ptr<double>(),
										 (unsigned*)ctl.data_ptr<int>(), tl.numel() ? (unsigned long long*)tl.data_ptr<int64_t>() : nullptr,
										 (const __nv_bfloat16*)b.data_ptr(), s.data_ptr<float>(), (__nv_bfloat16*)xo.data_ptr(), nso.data_ptr<float>(),
										 (float)post_eps, (float)pre_eps};
	switch (cfg_id) {
		case 1616: rt_run_form<16, 16, 0>(wp, out, cnt, M, fp); break;
		case 9616: rt_run_form<16, 16, 8>(wp, out, cnt, M, fp); break;
		case 1632: rt_run_form<16, 32, 0>(wp, out, cnt, M, fp); break;
		case 5632: rt_run_form<16, 32, 4>(wp, out, cnt, M, fp); break;
		case 3632: rt_run_form<16, 32, 2>(wp, out, cnt, M, fp); break;
		case 3216: rt_run_form<32, 16, 0>(wp, out, cnt, M, fp); break;
		case 11216: rt_run_form<32, 16, 8>(wp, out, cnt, M, fp); break;
		case 3232: rt_run_form<32, 32, 0>(wp, out, cnt, M, fp); break;
		case 7232: rt_run_form<32, 32, 4>(wp, out, cnt, M, fp); break;
		case 51632: rt_run_form_t<16, 32, 0>(b, s, xo, nso, wp, out, cnt, fp); break;
		case 53232: rt_run_form_t<32, 32, 0>(b, s, xo, nso, wp, out, cnt, fp); break;
		case 54232: rt_run_form_t<32, 32, 1>(b, s, xo, nso, wp, out, cnt, fp); break;
		default: TORCH_CHECK(false, "rt_form: unknown cfg ", cfg_id);
	}
}
''',
])
_BDX1_SRC = "".join([
r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#define G_RB 128
#define G_L 1
#define G_D 64
__device__ __forceinline__ uint32_t g_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#define X_NW 8
#define X_D 2
#define X_ST 0
#define X_V2 1
''',
_MOEX_B5,
r'''__device__ __forceinline__ int g_pi(int g) { return (g >> 1) | ((g & 1) << 2); }
''',
_MOEX_I3,
r'''#define X_CH 32
#define X_CB (X_CH * 256)
#define X_PM 2
#define X_SW 1040
#define X_PO 68
#define X_CS 1056
struct XSmem {
	char ring[X_NW][X_D][X_CB];
	float po[X_PM][X_NW][16][X_PO];
	float red[X_PM][X_SW];
	uint32_t qf[X_PM][2][32][8];
	__nv_bfloat16 gate[X_PM][1024];
	uint8_t nrow[X_PM][2][128];
	int pinfo[X_PM][4];
	unsigned ufl, lastm, claim;
};
__device__ __forceinline__ int x_ldidx(const int* p) { int v; asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(0x12F0000000000000ull)); return v; }
__device__ __forceinline__ void x_cpa16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void x_cpa16e(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(0x12F0000000000000ull) : "memory"); }
__device__ __forceinline__ void x_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void x_waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__global__ void __launch_bounds__(X_NW * 32, 1) bdx1_kernel(
		const __nv_bfloat16* __restrict__ qkv, int qkv_stride, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
		const int* __restrict__ pt, int pt_stride, const int* __restrict__ lens, const long long* __restrict__ cache_loc,
		const float* __restrict__ k_scale, const float* __restrict__ v_scale, float smqk_log2e, float rcp_k, float rcp_v, float eps,
		int B, int bw, float* __restrict__ sums, unsigned* __restrict__ done, unsigned* __restrict__ uns, float* __restrict__ cls,
		unsigned* __restrict__ cflag, __nv_bfloat16* __restrict__ out, unsigned long long* __restrict__ dbg) {
	extern __shared__ __align__(1024) char smraw[];
	XSmem& sm = *reinterpret_cast<XSmem*>(smraw);
	int* sP = reinterpret_cast<int*>(smraw + sizeof(XSmem));
	const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
	const int c = blockIdx.x, G = gridDim.x;
	if (w == 0) {
		int run = 0;
#pragma unroll 1
		for (int cb = 0; cb < B; cb += 32) {
			const int bb = cb + lane;
			const int t = bb < B ? (lens[bb] + 1 + X_CH - 1) / X_CH : 0;
			int x = t;
#pragma unroll
			for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
			if (bb < B) sP[bb + 1] = run + x;
			run += __shfl_sync(0xffffffffu, x, 31);
		}
		if (lane == 0) sP[0] = 0;
	}
	if (tid == 0) { sm.ufl = 0u; sm.lastm = 0u; }
	__syncthreads();
	const int T = sP[B];
	const long long W = (long long)T + (long long)bw * B;
	const int Ge = (int)min((long long)G, W);
	if (c >= Ge) return;
	auto VV = [&](int bb) { return sP[bb] + bw * bb; };
	const unsigned Wu = (unsigned)W, Geu = (unsigned)Ge;
	auto cof = [&](int v) { return (int)(((unsigned)(v + 1) * Geu - 1u) / Wu); };
	const int v0 = (int)(((unsigned)c * Wu) / Geu), v1 = (int)(((unsigned)(c + 1) * Wu) / Geu);
	int b0;
	{
		int lo_ = 0, hi_ = B - 1;
		while (lo_ < hi_) { const int mid = (lo_ + hi_ + 1) >> 1; if (VV(mid) <= v0) lo_ = mid; else hi_ = mid - 1; }
		b0 = lo_;
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	const float qk2f = k_scale[0] * smqk_log2e;
	const int g = lane >> 2, cq = lane & 3, pg = g_pi(g);
	const int sub = lane >> 3, ch = lane & 7;
	const long long nonew[1] = {-1};
	uint32_t ringb = g_u32(&sm.ring[w][0][0]);
	int bcur = b0;
#pragma unroll 1
	while (true) {
		int gn = 0, pb0 = 0, pb1 = 0, pt0 = 0, pt1 = 0, J1 = 0, J2 = 0, ptot0 = 1, ptot1 = 1;
#pragma unroll 1
		for (; bcur < B && VV(bcur) + bw < v1 && gn < X_PM; bcur++) {
			const int r0 = VV(bcur) + bw, x0 = max(v0, r0), x1 = min(v1, VV(bcur + 1));
			if (x1 <= x0) continue;
			if (gn == 0) { pb0 = bcur; pt0 = x0 - r0; J1 = x1 - x0; ptot0 = lens[bcur] + 1; }
			else { pb1 = bcur; pt1 = x0 - r0; J2 = J1 + (x1 - x0); ptot1 = lens[bcur] + 1; }
			if (tid == 0) sm.pinfo[gn][3] = (x1 == VV(bcur + 1)) ? 1 : 0;
			gn++;
		}
		if (gn == 0) break;
		if (gn == 1) { pb1 = pb0; pt1 = pt0; J2 = J1; ptot1 = ptot0; }
		auto pbq = [&](int p) { return p ? pb1 : pb0; };
		const int J = J2;
		const int myn = J > w ? (J - w + X_NW - 1) / X_NW : 0;
		auto chunk_at = [&](int j, int& p, int& bb, int& pos0, int& tot_) {
			const bool s1 = j >= J1;
			p = s1 ? 1 : 0;
			bb = s1 ? pb1 : pb0;
			pos0 = (s1 ? pt1 + (j - J1) : pt0 + j) * X_CH;
			tot_ = s1 ? ptot1 : ptot0;
		};
		int nxt[8];
		auto fetch_j = [&](int j, int (&iv)[8]) {
			int p, bb, pos0, tot_;
			chunk_at(j, p, bb, pos0, tot_);
			const int last = tot_ - 1;
			const int* prow = pt + (long)bb * pt_stride;
#pragma unroll
			for (int i = 0; i < 8; i++) iv[i] = x_ldidx(prow + min(pos0 + sub + 4 * i, last));
		};
		auto fetch_idx = [&](int k, int (&iv)[8]) { fetch_j(w + k * X_NW, iv); };
		auto issue_s = [&](int stage, const int (&iv)[8]) {
			const uint32_t st = ringb + (uint32_t)(stage * X_CB);
#pragma unroll
			for (int i = 0; i < 8; i++) {
				const int rr = sub + 4 * i;
				const uint32_t off = rr * 128 + ((ch ^ (rr & 7)) << 4);
				x_cpa16e(st + off, kc + (long)iv[i] * 128 + ch * 16);
				x_cpa16e(st + X_CH * 128 + off, vc + (long)iv[i] * 128 + ch * 16);
			}
		};
		auto issue = [&](int k, const int (&iv)[8]) { issue_s(k % X_D, iv); };
		const int j0 = w, j1 = w + X_NW;
		int nx1[8];
		if (j0 < J) fetch_j(j0, nxt);
		if (j1 < J) fetch_j(j1, nx1);
		if (tid == 0) sm.claim = 2 * X_NW;
		if (w < 2 * gn) {
			const int p = w >> 1, h = w & 1, bb = pbq(p);
			const __nv_bfloat16* qp = qkv + (long)bb * qkv_stride + (h * 8 + g) * 64 + 16 * cq;
			const uint4 qa = *reinterpret_cast<const uint4*>(qp), qc = *reinterpret_cast<const uint4*>(qp + 8);
			const unsigned wd[8] = {qa.x, qa.y, qa.z, qa.w, qc.x, qc.y, qc.z, qc.w};
			float x[16], ss = 0.f;
#pragma unroll
			for (int i = 0; i < 8; i++) {
				const __nv_bfloat162 hh = *reinterpret_cast<const __nv_bfloat162*>(&wd[i]);
				x[2 * i] = __bfloat162float(hh.x); x[2 * i + 1] = __bfloat162float(hh.y);
				ss += x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1];
			}
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			const float rn = rsqrtf(ss * (1.0f / 64) + eps) * qk2f;
			uint4 f0, f1;
			f0.x = g_h2(x[0] * rn, x[1] * rn); f0.y = g_h2(x[2] * rn, x[3] * rn); f0.z = g_h2(x[4] * rn, x[5] * rn); f0.w = g_h2(x[6] * rn, x[7] * rn);
			f1.x = g_h2(x[8] * rn, x[9] * rn); f1.y = g_h2(x[10] * rn, x[11] * rn); f1.z = g_h2(x[12] * rn, x[13] * rn); f1.w = g_h2(x[14] * rn, x[15] * rn);
			*reinterpret_cast<uint4*>(&sm.qf[p][h][lane][0]) = f0;
			*reinterpret_cast<uint4*>(&sm.qf[p][h][lane][4]) = f1;
		} else if (w >= 4 && w < 4 + gn) {
			const int p = w - 4, bb = pbq(p);
			const int r0_ = VV(bb) + bw;
			const bool holds = min(v1, VV(bb + 1)) == VV(bb + 1) && max(v0, r0_) < VV(bb + 1);
			if (holds) {
				const int u = lane >> 3, isv = u >> 1, kh = u & 1, d0 = (lane & 7) * 8;
				const uint4 raw = *reinterpret_cast<const uint4*>(qkv + (long)bb * qkv_stride + (16 + 2 * isv + kh) * 64 + d0);
				const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
				float x[8], ss = 0.f;
#pragma unroll
				for (int i = 0; i < 4; i++) { x[2 * i] = __bfloat162float(p2[i].x); x[2 * i + 1] = __bfloat162float(p2[i].y); }
#pragma unroll
				for (int i = 0; i < 8; i++) ss += x[i] * x[i];
				ss += __shfl_xor_sync(0xffffffffu, ss, 1);
				ss += __shfl_xor_sync(0xffffffffu, ss, 2);
				ss += __shfl_xor_sync(0xffffffffu, ss, 4);
				const float sc = isv ? rcp_v : rsqrtf(ss * (1.0f / 64) + eps) * rcp_k;
				uint2 q8v;
				q8v.x = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[0] * sc, x[1] * sc), __NV_SATFINITE, __NV_E4M3)
							| ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[2] * sc, x[3] * sc), __NV_SATFINITE, __NV_E4M3) << 16);
				q8v.y = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[4] * sc, x[5] * sc), __NV_SATFINITE, __NV_E4M3)
							| ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[6] * sc, x[7] * sc), __NV_SATFINITE, __NV_E4M3) << 16);
				*reinterpret_cast<uint2*>(&sm.nrow[p][isv][kh * 64 + d0]) = q8v;
				uint8_t* dst = (isv ? vc : kc) + cache_loc[bb] * 128 + kh * 64 + d0;
				*reinterpret_cast<uint2*>(dst) = q8v;
			}
		} else if (w >= 6 && w < 6 + gn) {
			const int p = w - 6, bb = pbq(p);
			const char* gsrc = reinterpret_cast<const char*>(qkv + (long)bb * qkv_stride + (16 + 2 * 2) * 64);
#pragma unroll
			for (int i = 0; i < 4; i++) x_cpa16(g_u32(reinterpret_cast<char*>(&sm.gate[p][0]) + (lane + 32 * i) * 16), gsrc + (lane + 32 * i) * 16);
			x_commit();
		}
		if (j0 < J) issue_s(0, nxt);
		x_commit();
		if (j1 < J) issue_s(1, nx1);
		x_commit();
		__syncthreads();
		uint32_t qb0[4][2], qb1[4][2];
		float o0[4][4], o1[4][4];
		float m00 = -1.0e30f, m01 = -1.0e30f, l00 = 0.f, l01 = 0.f, m10 = -1.0e30f, m11 = -1.0e30f, l10 = 0.f, l11 = 0.f;
		int curp = -1;
		unsigned touched = 0u;
		auto flush = [&](int p) {
#pragma unroll
			for (int o2 = 4; o2 < 32; o2 <<= 1) {
				l00 += __shfl_xor_sync(0xffffffffu, l00, o2); l01 += __shfl_xor_sync(0xffffffffu, l01, o2);
				l10 += __shfl_xor_sync(0xffffffffu, l10, o2); l11 += __shfl_xor_sync(0xffffffffu, l11, o2);
			}
			float (*po)[X_PO] = sm.po[p][w];
#pragma unroll
			for (int mt = 0; mt < 4; mt++) {
				const int dA = 32 * (mt >> 1) + 2 * g + (mt & 1), dB = dA + 16;
				po[2 * cq][dA] = o0[mt][0]; po[2 * cq + 1][dA] = o0[mt][1]; po[2 * cq][dB] = o0[mt][2]; po[2 * cq + 1][dB] = o0[mt][3];
				po[8 + 2 * cq][dA] = o1[mt][0]; po[8 + 2 * cq + 1][dA] = o1[mt][1]; po[8 + 2 * cq][dB] = o1[mt][2]; po[8 + 2 * cq + 1][dB] = o1[mt][3];
			}
			if (g == 0) {
				po[2 * cq][64] = m00; po[2 * cq][65] = l00; po[2 * cq + 1][64] = m01; po[2 * cq + 1][65] = l01;
				po[8 + 2 * cq][64] = m10; po[8 + 2 * cq][65] = l10; po[8 + 2 * cq + 1][64] = m11; po[8 + 2 * cq + 1][65] = l11;
			}
			touched |= 1u << p;
		};
		auto start = [&](int p) {
			const uint4 a0 = *reinterpret_cast<const uint4*>(&sm.qf[p][0][lane][0]), a1 = *reinterpret_cast<const uint4*>(&sm.qf[p][0][lane][4]);
			const uint4 c0 = *reinterpret_cast<const uint4*>(&sm.qf[p][1][lane][0]), c1 = *reinterpret_cast<const uint4*>(&sm.qf[p][1][lane][4]);
			qb0[0][0] = a0.x; qb0[0][1] = a0.y; qb0[1][0] = a0.z; qb0[1][1] = a0.w; qb0[2][0] = a1.x; qb0[2][1] = a1.y; qb0[3][0] = a1.z; qb0[3][1] = a1.w;
			qb1[0][0] = c0.x; qb1[0][1] = c0.y; qb1[1][0] = c0.z; qb1[1][1] = c0.w; qb1[2][0] = c1.x; qb1[2][1] = c1.y; qb1[3][0] = c1.z; qb1[3][1] = c1.w;
#pragma unroll
			for (int mt = 0; mt < 4; mt++) {
				o0[mt][0] = o0[mt][1] = o0[mt][2] = o0[mt][3] = 0.f;
				o1[mt][0] = o1[mt][1] = o1[mt][2] = o1[mt][3] = 0.f;
			}
			m00 = m01 = m10 = m11 = -1.0e30f; l00 = l01 = l10 = l11 = 0.f;
			curp = p;
		};
		auto consume = [&](int j, int stage) {
			int p, bb, pos0, tot;
			chunk_at(j, p, bb, pos0, tot);
			if (p != curp) { if (curp >= 0) flush(curp); start(p); }
			char* stg = &sm.ring[w][stage][0];
			const int nr = tot - 1 - pos0;
			if (nr >= 0 && nr < X_CH && (sm.pinfo[p][3] & 1)) {
				if (lane < 16) {
					const int isv = lane >> 3, cc = lane & 7;
					*reinterpret_cast<uint4*>(stg + isv * X_CH * 128 + nr * 128 + ((cc ^ (nr & 7)) << 4)) =
							*reinterpret_cast<const uint4*>(&sm.nrow[p][isv][cc * 16]);
				}
				__syncwarp();
			}
			const uint8_t* kt = reinterpret_cast<const uint8_t*>(stg);
			const bool edge = pos0 + X_CH > tot;
			g_tile<2>(kt, kt + X_CH * 128, 0, 1, 0, cq, pg, lane, edge, (long long)pos0, (long long)tot, false, nonew, qb0, o0, m00, m01, l00, l01);
			g_tile<2>(kt, kt + X_CH * 128, 0, 1, 1, cq, pg, lane, edge, (long long)pos0, (long long)tot, false, nonew, qb1, o1, m10, m11, l10, l11);
		};
		auto claim = [&]() {
			int v = 0;
			if (lane == 0) v = (int)atomicAdd(&sm.claim, 1u);
			v = __shfl_sync(0xffffffffu, v, 0);
			return v < J ? v : J;
		};
		int jc = j0 < J ? j0 : J, jq = j1 < J ? j1 : J;
		int jn = jq < J ? claim() : J;
		if (jn < J) fetch_j(jn, nxt);
		int sg = 0;
#pragma unroll 1
		while (jc < J) {
			x_waitg<1>();
			__syncwarp();
			consume(jc, sg);
			__syncwarp();
			if (jn < J) issue_s(sg, nxt);
			x_commit();
			const int jnew = jn < J ? claim() : J;
			if (jnew < J) fetch_j(jnew, nxt);
			jc = jq; jq = jn; jn = jnew; sg ^= 1;
		}
		if (curp >= 0) flush(curp);
#pragma unroll
		for (int p = 0; p < X_PM; p++) {
			if (p < gn && !(touched & (1u << p))) {
				float (*po)[X_PO] = sm.po[p][w];
				for (int i = lane; i < 16 * X_PO; i += 32) (&po[0][0])[i] = (i % X_PO == 64) ? -1.0e30f : 0.f;
			}
		}
		asm volatile("cp.async.wait_all;" ::: "memory");
		__syncthreads();
		asm volatile("griddepcontrol.launch_dependents;");
		const float vsc = v_scale[0];
		float mA[X_PM][4], mM[X_PM], mL[X_PM];
		const int r = tid >> 4, dq = (tid & 15) * 4;
		if (tid < 256) {
#pragma unroll
			for (int p = 0; p < X_PM; p++) {
				if (p >= gn) continue;
				float M = -1.0e30f;
#pragma unroll
				for (int ww = 0; ww < X_NW; ww++) M = fmaxf(M, sm.po[p][ww][r][64]);
				float Ls = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
				for (int ww = 0; ww < X_NW; ww++) {
					const float wt = g_ex2(sm.po[p][ww][r][64] - M);
					Ls += sm.po[p][ww][r][65] * wt;
					const float4 v = *reinterpret_cast<const float4*>(&sm.po[p][ww][r][dq]);
					a[0] += v.x * wt; a[1] += v.y * wt; a[2] += v.z * wt; a[3] += v.w * wt;
				}
				mM[p] = M; mL[p] = Ls;
#pragma unroll
				for (int j = 0; j < 4; j++) mA[p][j] = a[j];
				const bool safe = (Ls == 0.f) || (M >= -96.f && M <= 96.f);
				if (!safe) atomicOr(&sm.ufl, 1u << p);
			}
		}
		__syncthreads();
		const unsigned ufl = sm.ufl;
		if (tid < 256) {
#pragma unroll
			for (int p = 0; p < X_PM; p++) {
				if (p >= gn) continue;
				const int bb = pbq(p);
				if (!(ufl & (1u << p))) {
					const float sc = g_ex2(mM[p]);
					*reinterpret_cast<float4*>(&sm.red[p][r * 64 + dq]) = make_float4(mA[p][0] * sc, mA[p][1] * sc, mA[p][2] * sc, mA[p][3] * sc);
					if (dq == 0) sm.red[p][1024 + r] = mL[p] * sc;
				} else {
					float* sp = cls + (long)(c + bb) * X_CS;
					*reinterpret_cast<float4*>(sp + r * 64 + dq) = make_float4(mA[p][0], mA[p][1], mA[p][2], mA[p][3]);
					if (dq == 0) { sp[1024 + r] = mM[p]; sp[1040 + r] = mL[p]; }
				}
			}
		}
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
		__syncthreads();
		if (lane == 0 && w < gn) {
			const int p = w, bb = pbq(p);
			if (!(ufl & (1u << p))) {
				asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
										 :: "l"(sums + (long)bb * X_SW), "r"(g_u32(&sm.red[p][0])), "r"(X_SW * 4) : "memory");
				asm volatile("cp.async.bulk.commit_group;" ::: "memory");
				asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
				asm volatile("fence.proxy.async.global;" ::: "memory");
			} else {
				cflag[c + bb] = 1u;
				atomicAdd(uns + bb, 1u);
			}
			const int cf = cof(VV(bb) + bw), cl = cof(VV(bb + 1) - 1);
			const unsigned inc = c == cf ? 257u - (unsigned)(cl - cf + 1) : 1u;
			unsigned old;
			asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(done + bb), "r"(inc) : "memory");
			if (((old + inc) & 255u) == 0u) atomicOr(&sm.lastm, 1u << p);
		}
		__syncthreads();
		const unsigned lastm = sm.lastm;
		if (lastm && tid < 256) {
#pragma unroll 1
			for (int p = 0; p < gn; p++) {
				if (!(lastm & (1u << p))) continue;
				const int bb = pbq(p);
				float* sb = sums + (long)bb * X_SW;
				const float4 v = __ldcg(reinterpret_cast<const float4*>(sb + r * 64 + dq));
				float A0 = v.x, A1 = v.y, A2 = v.z, A3 = v.w, Lt = __ldcg(sb + 1024 + r), Mt = 0.f;
				const unsigned nu = __ldcg(uns + bb);
				if (nu) {
					const int cf = cof(VV(bb) + bw), cl = cof(VV(bb + 1) - 1);
					for (int cc = cf; cc <= cl; cc++) {
						if (__ldcg(cflag + cc + bb) == 0u) continue;
						const float* sp = cls + (long)(cc + bb) * X_CS;
						const float m_ = __ldcg(sp + 1024 + r), l_ = __ldcg(sp + 1040 + r);
						const float4 ov = __ldcg(reinterpret_cast<const float4*>(sp + r * 64 + dq));
						const float Mn = fmaxf(Mt, m_), w0 = g_ex2(Mt - Mn), w1 = g_ex2(m_ - Mn);
						Lt = Lt * w0 + l_ * w1;
						A0 = A0 * w0 + ov.x * w1; A1 = A1 * w0 + ov.y * w1; A2 = A2 * w0 + ov.z * w1; A3 = A3 * w0 + ov.w * w1;
						Mt = Mn;
					}
				}
				const float inv = vsc / Lt;
				A0 *= inv; A1 *= inv; A2 *= inv; A3 *= inv;
				float ss = A0 * A0 + A1 * A1 + A2 * A2 + A3 * A3;
#pragma unroll
				for (int o2 = 1; o2 < 16; o2 <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
				const float rn = rsqrtf(ss * (1.0f / 64) + eps);
				const uint2 gr = *reinterpret_cast<const uint2*>(&sm.gate[p][r * 64 + dq]);
				const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&gr.x), g23 = *reinterpret_cast<const __nv_bfloat162*>(&gr.y);
				const float s0 = 1.f / (1.f + __expf(-__bfloat162float(g01.x))), s1 = 1.f / (1.f + __expf(-__bfloat162float(g01.y)));
				const float s2 = 1.f / (1.f + __expf(-__bfloat162float(g23.x))), s3 = 1.f / (1.f + __expf(-__bfloat162float(g23.y)));
				const __nv_bfloat162 r01 = __floats2bfloat162_rn(A0 * rn * s0, A1 * rn * s1), r23 = __floats2bfloat162_rn(A2 * rn * s2, A3 * rn * s3);
				uint2 rr;
				rr.x = *reinterpret_cast<const uint32_t*>(&r01); rr.y = *reinterpret_cast<const uint32_t*>(&r23);
				*reinterpret_cast<uint2*>(out + (long)bb * 1024 + r * 64 + dq) = rr;
				*reinterpret_cast<float4*>(sb + r * 64 + dq) = make_float4(0.f, 0.f, 0.f, 0.f);
				if (dq == 0) sb[1024 + r] = 0.f;
				if (nu && tid == 0) {
					const int cf = cof(VV(bb) + bw), cl = cof(VV(bb + 1) - 1);
					for (int cc = cf; cc <= cl; cc++) cflag[cc + bb] = 0u;
					uns[bb] = 0u;
				}
			}
		}
		if (bcur >= B || VV(bcur) + bw >= v1) break;
		__syncthreads();
		if (tid == 0) { sm.ufl = 0u; sm.lastm = 0u; }
		__syncthreads();
	}
}
void bdx1(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor lens, torch::Tensor cache_loc,
					torch::Tensor k_scale, torch::Tensor v_scale, double smqk, double rcp_k, double rcp_v, double eps, int64_t B, int64_t G,
					int64_t bw, torch::Tensor sums, torch::Tensor done, torch::Tensor uns, torch::Tensor cls, torch::Tensor cflag,
					torch::Tensor out, int64_t dbg) {
	const int smem = (int)sizeof(XSmem) + 4 * ((int)B + 1) + 16;
	static int set = 0;
	if (smem > set) { cudaFuncSetAttribute(bdx1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set = smem; }
	cudaLaunchConfig_t cfgx_ = {};
	cfgx_.gridDim = dim3((unsigned)G);
	cfgx_.blockDim = dim3(X_NW * 32);
	cfgx_.dynamicSmemBytes = smem;
	cfgx_.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute atx_[1];
	atx_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	atx_[0].val.programmaticStreamSerializationAllowed = 1;
	cfgx_.attrs = atx_;
	cfgx_.numAttrs = 1;
	cudaLaunchKernelEx(&cfgx_, bdx1_kernel,
			reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int)qkv.stride(0), reinterpret_cast<uint8_t*>(kc.data_ptr()),
			reinterpret_cast<uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(), (int)pt.stride(0), lens.data_ptr<int>(),
			reinterpret_cast<const long long*>(cache_loc.data_ptr()), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (float)smqk,
			(float)rcp_k, (float)rcp_v, (float)eps, (int)B, (int)bw, sums.data_ptr<float>(), reinterpret_cast<unsigned*>(done.data_ptr()),
			reinterpret_cast<unsigned*>(uns.data_ptr()), cls.data_ptr<float>(), reinterpret_cast<unsigned*>(cflag.data_ptr()),
			reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), reinterpret_cast<unsigned long long*>(dbg));
	cudaError_t e = cudaGetLastError();
	TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
''',
])
_BF256_SRC = "".join([
r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace pbf256 {
#define PBF256 __device__ __forceinline__
PBF256 unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
PBF256 void mbar_init(unsigned bar, unsigned cnt) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt));
}
PBF256 void mbar_expect_tx(unsigned bar, unsigned bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
PBF256 void mbar_arrive(unsigned bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
PBF256 void mbar_wait(unsigned bar, unsigned phase) {
	asm volatile(
			"{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
			:: "r"(bar), "r"(phase) : "memory");
}
PBF256 void named_bar_sync(int id, int cnt) {
	asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(cnt) : "memory");
}
template <int NREG> PBF256 void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(NREG)); }
template <int NREG> PBF256 void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(NREG)); }
PBF256 uint64_t policy_evict_first() {
	uint64_t p;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
	return p;
}
PBF256 void tma_2d(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar, uint64_t pol) {
	asm volatile(
			"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
			:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
PBF256 void tma_2d_nohint(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar) {
	asm volatile(
			"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
			:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
PBF256 void tma_store_2d(const CUtensorMap* map, int c0, int c1, unsigned src) {
	asm volatile(
			"cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];"
			:: "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
PBF256 void tma_reduce_add_2d(const CUtensorMap* map, int c0, int c1, unsigned src) {
	asm volatile(
			"cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
			:: "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
PBF256 unsigned atom_add_release_gpu(unsigned* ptr, unsigned val) {
	unsigned old;
	asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
	return old;
}
PBF256 unsigned ld_acquire_gpu(const unsigned* ptr) {
	unsigned v;
	asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
	return v;
}
PBF256 uint64_t desc_sw128(unsigned saddr) {
	return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
PBF256 void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
PBF256 void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> PBF256 void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N>
PBF256 void wg_fence_acc(float (&d)[N]) {
#pragma unroll
	for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
PBF256 void stsm_x4_trans(unsigned saddr, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
							 :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
PBF256 unsigned pack_bf16x2(float a, float b) {
	__nv_bfloat162 v = __floats2bfloat162_rn(a, b);
	unsigned u;
	memcpy(&u, &v, sizeof(u));
	return u;
}
PBF256 void wgmma_ss_n256(float d[128], uint64_t da, uint64_t db, int scale_d) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
			"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
			"%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
			"%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
			"%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
			"%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
			"%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
			"%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
			"%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
			"%128, %129, p, 1, 1, 0, 0;\n}\n"
			: "+f"(d[0]),   "+f"(d[1]),   "+f"(d[2]),   "+f"(d[3]),   "+f"(d[4]),   "+f"(d[5]),   "+f"(d[6]),   "+f"(d[7]),
				"+f"(d[8]),   "+f"(d[9]),   "+f"(d[10]),  "+f"(d[11]),  "+f"(d[12]),  "+f"(d[13]),  "+f"(d[14]),  "+f"(d[15]),
				"+f"(d[16]),  "+f"(d[17]),  "+f"(d[18]),  "+f"(d[19]),  "+f"(d[20]),  "+f"(d[21]),  "+f"(d[22]),  "+f"(d[23]),
				"+f"(d[24]),  "+f"(d[25]),  "+f"(d[26]),  "+f"(d[27]),  "+f"(d[28]),  "+f"(d[29]),  "+f"(d[30]),  "+f"(d[31]),
				"+f"(d[32]),  "+f"(d[33]),  "+f"(d[34]),  "+f"(d[35]),  "+f"(d[36]),  "+f"(d[37]),  "+f"(d[38]),  "+f"(d[39]),
				"+f"(d[40]),  "+f"(d[41]),  "+f"(d[42]),  "+f"(d[43]),  "+f"(d[44]),  "+f"(d[45]),  "+f"(d[46]),  "+f"(d[47]),
				"+f"(d[48]),  "+f"(d[49]),  "+f"(d[50]),  "+f"(d[51]),  "+f"(d[52]),  "+f"(d[53]),  "+f"(d[54]),  "+f"(d[55]),
				"+f"(d[56]),  "+f"(d[57]),  "+f"(d[58]),  "+f"(d[59]),  "+f"(d[60]),  "+f"(d[61]),  "+f"(d[62]),  "+f"(d[63]),
				"+f"(d[64]),  "+f"(d[65]),  "+f"(d[66]),  "+f"(d[67]),  "+f"(d[68]),  "+f"(d[69]),  "+f"(d[70]),  "+f"(d[71]),
				"+f"(d[72]),  "+f"(d[73]),  "+f"(d[74]),  "+f"(d[75]),  "+f"(d[76]),  "+f"(d[77]),  "+f"(d[78]),  "+f"(d[79]),
				"+f"(d[80]),  "+f"(d[81]),  "+f"(d[82]),  "+f"(d[83]),  "+f"(d[84]),  "+f"(d[85]),  "+f"(d[86]),  "+f"(d[87]),
				"+f"(d[88]),  "+f"(d[89]),  "+f"(d[90]),  "+f"(d[91]),  "+f"(d[92]),  "+f"(d[93]),  "+f"(d[94]),  "+f"(d[95]),
				"+f"(d[96]),  "+f"(d[97]),  "+f"(d[98]),  "+f"(d[99]),  "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
				"+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
				"+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
				"+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
			: "l"(da), "l"(db), "r"(scale_d));
}
template <int ST>
constexpr int ok256_smem() { return ST * (8192 + 32768) + ST * 16 + 1024; }
template <int ST, bool PDL>
__global__ void __launch_bounds__(128, 1)
ok256_k(const __grid_constant__ CUtensorMap tw64,
				const __grid_constant__ CUtensorMap tx256,
				const __grid_constant__ CUtensorMap to256) {
	constexpr int NKT = 16;
	constexpr int WB = 8192, XB = 32768, SB = WB + XB;
	extern __shared__ __align__(1024) char smem_raw[];
	const unsigned base = (smem_u32(smem_raw) + 1023u) & ~1023u;
	const unsigned bars = base + ST * SB;
	const int tid = threadIdx.x;
	const int rt = (int)blockIdx.x;
	const int n0 = rt * 64;
	const int w_row_base = rt * (NKT * 64);
	const uint64_t pw = policy_evict_first();
	if constexpr (PDL) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid == 0) {
		asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tw64) : "memory");
		asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tx256) : "memory");
		asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&to256) : "memory");
		for (int s = 0; s < ST; s++) mbar_init(bars + 8 * s, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		if constexpr (PDL) {
			for (int s = 0; s < ST; s++) {
				const unsigned st = base + s * SB, b = bars + 8 * s;
				mbar_expect_tx(b, SB);
				tma_2d(st, &tw64, 0, w_row_base + s * 64, b, pw);
			}
			asm volatile("griddepcontrol.wait;" ::: "memory");
			for (int s = 0; s < ST; s++) {
				const unsigned st = base + s * SB, b = bars + 8 * s;
				tma_2d_nohint(st + WB, &tx256, s * 64, 0, b);
			}
		} else {
			for (int s = 0; s < ST; s++) {
				const unsigned st = base + s * SB, b = bars + 8 * s;
				mbar_expect_tx(b, SB);
				tma_2d(st, &tw64, 0, w_row_base + s * 64, b, pw);
				tma_2d_nohint(st + WB, &tx256, s * 64, 0, b);
			}
		}
	}
	__syncthreads();
	float acc[128];
#pragma unroll
	for (int i = 0; i < 128; i++) acc[i] = 0.f;
	wg_fence_acc(acc);
#pragma unroll 1
	for (int i = 0; i < NKT; i++) {
		const int s = i % ST;
		const unsigned st = base + s * SB;
		mbar_wait(bars + 8 * s, (unsigned)((i / ST) & 1));
		wg_fence_acc(acc);
		wg_fence();
#pragma unroll
		for (int kk = 0; kk < 4; kk++) {
			wgmma_ss_n256(acc, desc_sw128(st + kk * 32), desc_sw128(st + WB + kk * 32), (i | kk) ? 1 : 0);
		}
		wg_commit();
		if constexpr (PDL) {
			if (i == NKT - 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		}
		wg_fence_acc(acc);
		wg_wait<1>();
		const int next_k = i - 1 + ST;
		if (i >= 1 && next_k < NKT && tid == 0) {
			const int ps = (i - 1) % ST;
			const unsigned pst = base + ps * SB, pb = bars + 8 * ps;
			mbar_expect_tx(pb, SB);
			tma_2d(pst, &tw64, 0, w_row_base + next_k * 64, pb, pw);
			tma_2d_nohint(pst + WB, &tx256, next_k * 64, 0, pb);
		}
	}
	wg_wait<0>();
	wg_fence_acc(acc);
	__syncthreads();
	const int warp = tid >> 5, lane = tid & 31;
	const int mi = lane >> 3, rr = lane & 7;
	const int q = 2 * warp + (mi & 1);
#pragma unroll
	for (int j0 = 0; j0 < 32; j0 += 2) {
		const int t = 8 * (j0 + (mi >> 1)) + rr;
		const unsigned saddr = base + (unsigned)(t * 128 + ((q ^ rr) << 4));
		stsm_x4_trans(saddr,
									pack_bf16x2(acc[4 * j0 + 0], acc[4 * j0 + 1]),
									pack_bf16x2(acc[4 * j0 + 2], acc[4 * j0 + 3]),
									pack_bf16x2(acc[4 * j0 + 4], acc[4 * j0 + 5]),
									pack_bf16x2(acc[4 * j0 + 6], acc[4 * j0 + 7]));
	}
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	__syncthreads();
	if (tid == 0) {
		tma_store_2d(&to256, n0, 0, base);
		asm volatile("cp.async.bulk.commit_group;" ::: "memory");
		asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
	}
}
template <int ST>
constexpr int rs256_smem() { return ST * (16384 + 32768) + ST * 16 + 16 + 1024; }
template <int ST, int SK, int DEFER_Z>
__global__ void __launch_bounds__(384, 1)
rs256_k(const __grid_constant__ CUtensorMap tw128,
				const __grid_constant__ CUtensorMap tx256,
				const __grid_constant__ CUtensorMap to256,
				__nv_bfloat16* __restrict__ out,
				unsigned* __restrict__ cnt,
				int M, int N, int NKT) {
	constexpr int WB = 16384, XB = 32768, SB = WB + XB;
	extern __shared__ __align__(1024) char smem_raw[];
	const unsigned base = (smem_u32(smem_raw) + 1023u) & ~1023u;
	const unsigned fullb = base + ST * SB;
	const unsigned emptyb = fullb + ST * 8;
	const unsigned zb = emptyb + ST * 8;
	const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
	const int rt = (int)blockIdx.x, ks = (int)blockIdx.y;
	const int n0 = rt * 128;
	const int k_lo = (NKT * ks) / SK;
	const int k_hi = (NKT * (ks + 1)) / SK;
	const int k_cnt = k_hi - k_lo;
	if (tid == 0) {
		for (int s = 0; s < ST; s++) {
			mbar_init(fullb + 8 * s, 1);
			mbar_init(emptyb + 8 * s, 8);
		}
		mbar_init(zb, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	if (wg == 0) {
		reg_dec<40>();
		if (tid == 0) {
			asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tw128) : "memory");
			asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tx256) : "memory");
			asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&to256) : "memory");
			const uint64_t pw = policy_evict_first();
			const int w_row_base = (rt * NKT + k_lo) * 128;
			for (int i = 0; i < k_cnt; i++) {
				const int s = i % ST;
				if (i >= ST) mbar_wait(emptyb + 8 * s, (unsigned)(((i - ST) / ST) & 1));
				const unsigned st = base + s * SB, fb = fullb + 8 * s;
				mbar_expect_tx(fb, SB);
				tma_2d(st, &tw128, 0, w_row_base + i * 128, fb, pw);
				tma_2d_nohint(st + 16384, &tx256, (k_lo + i) * 64, 0, fb);
			}
		} else if (tid >= 64) {
			if constexpr (DEFER_Z == 1) {
				if (k_cnt > 0) mbar_wait(fullb, 0);
			}
			const int r_lo = (M * ks) / SK, r_hi = (M * (ks + 1)) / SK;
			const int rows = r_hi - r_lo;
			for (int u = tid - 64; u < rows * 16; u += 64) {
				*reinterpret_cast<uint4*>(out + (size_t)(r_lo + (u >> 4)) * N + n0 + ((u & 15) << 3)) =
						make_uint4(0u, 0u, 0u, 0u);
			}
			named_bar_sync(4, 64);
			if (tid == 64) {
				const unsigned old = atom_add_release_gpu(cnt + rt, 1u);
				const unsigned want = old - (old % (unsigned)SK) + (unsigned)SK;
				while ((int)(ld_acquire_gpu(cnt + rt) - want) < 0) __nanosleep(150);
				mbar_arrive(zb);
			}
		}
	} else {
		reg_inc<168>();
		const int cw = wg - 1;
		const int ctid = tid - 128;
		const int w4 = (tid >> 5) & 3;
		float acc[128];
#pragma unroll
		for (int q = 0; q < 128; q++) acc[q] = 0.f;
		wg_fence_acc(acc);
#pragma unroll 1
		for (int i = 0; i < k_cnt; i++) {
			const int s = i % ST;
			const unsigned st = base + s * SB;
			const unsigned wst = st + (unsigned)(cw * 8192);
			mbar_wait(fullb + 8 * s, (unsigned)((i / ST) & 1));
			wg_fence_acc(acc);
			wg_fence();
#pragma unroll
			for (int kk = 0; kk < 4; kk++) {
				wgmma_ss_n256(acc, desc_sw128(wst + kk * 32), desc_sw128(st + 16384u + kk * 32), (i | kk) ? 1 : 0);
			}
			wg_commit();
			wg_fence_acc(acc);
			wg_wait<1>();
			if (i >= 1 && lane == 0) mbar_arrive(emptyb + 8 * ((i - 1) % ST));
		}
		wg_wait<0>();
		wg_fence_acc(acc);
		named_bar_sync(1, 256);
		const unsigned ebase = base + (unsigned)(cw * 32768);
		const int mi = lane >> 3, rr = lane & 7;
		const int q = 2 * w4 + (mi & 1);
#pragma unroll
		for (int j0 = 0; j0 < 32; j0 += 2) {
			const int t = 8 * (j0 + (mi >> 1)) + rr;
			const unsigned saddr = ebase + (unsigned)(t * 128 + ((q ^ rr) << 4));
			stsm_x4_trans(saddr,
										pack_bf16x2(acc[4 * j0 + 0], acc[4 * j0 + 1]),
										pack_bf16x2(acc[4 * j0 + 2], acc[4 * j0 + 3]),
										pack_bf16x2(acc[4 * j0 + 4], acc[4 * j0 + 5]),
										pack_bf16x2(acc[4 * j0 + 6], acc[4 * j0 + 7]));
		}
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
		if (cw == 0) {
			named_bar_sync(2, 128);
			if (ctid == 0) {
				mbar_wait(zb, 0);
				asm volatile("fence.proxy.async.global;" ::: "memory");
				tma_reduce_add_2d(&to256, n0, 0, ebase);
				asm volatile("cp.async.bulk.commit_group;" ::: "memory");
				asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
			}
		} else {
			named_bar_sync(3, 128);
			if (ctid == 128) {
				mbar_wait(zb, 0);
				asm volatile("fence.proxy.async.global;" ::: "memory");
				tma_reduce_add_2d(&to256, n0 + 64, 0, ebase);
				asm volatile("cp.async.bulk.commit_group;" ::: "memory");
				asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
			}
		}
	}
}
}
static PFN_cuTensorMapEncodeTiled_v12000 bf256_encode_fn() {
''',
_MOEX_B27,
r'''		TORCH_CHECK(p != nullptr, "bf256: no cuTensorMapEncodeTiled");
		f = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
	}
	return f;
}
static CUtensorMap bf256_map(void* ptr, int cols, int rows, int box_rows, CUtensorMapL2promotion l2p) {
	CUtensorMap m;
	cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
	cuuint64_t gstr[1] = {(cuuint64_t)cols * 2};
	cuuint32_t box[2] = {64u, (cuuint32_t)box_rows};
	cuuint32_t es[2] = {1u, 1u};
	const CUresult r = bf256_encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, gdim, gstr, box, es,
																			 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
																			 l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "bf256: tensor map encode ", (int)r);
	return m;
}
at::Tensor bf256_encode_w(at::Tensor wt, int64_t box_rows) {
	auto t = at::empty({(int64_t)sizeof(CUtensorMap)}, at::dtype(at::kByte));
	CUtensorMap m = bf256_map(wt.data_ptr(), 64, (int)wt.size(0), (int)box_rows, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
	memcpy(t.data_ptr(), &m, sizeof(CUtensorMap));
	return t;
}
constexpr int BF256_OK_SMEM = pbf256::ok256_smem<5>();
constexpr int BF256_RS_SMEM = pbf256::rs256_smem<4>();
void bf256_init() {
	bf256_encode_fn();
	TORCH_CHECK(cudaFuncSetAttribute(pbf256::ok256_k<5, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF256_OK_SMEM) == cudaSuccess,
							"bf256 ok pdl smem");
	TORCH_CHECK(cudaFuncSetAttribute(pbf256::ok256_k<5, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF256_OK_SMEM) == cudaSuccess,
							"bf256 ok smem");
	TORCH_CHECK(cudaFuncSetAttribute(pbf256::rs256_k<4, 7, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF256_RS_SMEM) == cudaSuccess,
							"bf256 rs smem");
}
void bf256_o_launch(at::Tensor x, at::Tensor tw_buf, at::Tensor out, int64_t pdl) {
	const int m = (int)x.size(0);
	TORCH_CHECK(m >= 1 && m <= 256 && x.size(1) == 1024 && out.size(0) == m && out.size(1) == 8192, "bf256 o shape");
	const CUtensorMap& tw = *reinterpret_cast<const CUtensorMap*>(tw_buf.data_ptr());
	CUtensorMap tx = bf256_map(x.data_ptr(), 1024, m, 256, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
	CUtensorMap to = bf256_map(out.data_ptr(), 8192, m, 256, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
	if (pdl) {
		cudaLaunchConfig_t cfg = {};
		cfg.gridDim = dim3(128u);
		cfg.blockDim = dim3(128u);
		cfg.dynamicSmemBytes = BF256_OK_SMEM;
		cfg.stream = at::cuda::getCurrentCUDAStream();
		cudaLaunchAttribute attr[1];
		attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		attr[0].val.programmaticStreamSerializationAllowed = 1;
		cfg.attrs = attr;
		cfg.numAttrs = 1;
		TORCH_CHECK(cudaLaunchKernelEx(&cfg, pbf256::ok256_k<5, true>, tw, tx, to) == cudaSuccess, "bf256 o pdl launch");
	} else {
		pbf256::ok256_k<5, false><<<128u, 128, BF256_OK_SMEM, at::cuda::getCurrentCUDAStream()>>>(tw, tx, to);
		TORCH_CHECK(cudaGetLastError() == cudaSuccess, "bf256 o launch");
	}
}
void bf256_qkv_launch(at::Tensor x, at::Tensor tw_buf, at::Tensor out, at::Tensor cnt) {
	const int m = (int)x.size(0);
	const CUtensorMap& tw = *reinterpret_cast<const CUtensorMap*>(tw_buf.data_ptr());
	CUtensorMap tx = bf256_map(x.data_ptr(), 8192, m, 256, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
	CUtensorMap to = bf256_map(out.data_ptr(), 2304, m, 256, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
	pbf256::rs256_k<4, 7, 1><<<dim3(18u, 7u), 384, BF256_RS_SMEM, at::cuda::getCurrentCUDAStream()>>>(
			tw, tx, to, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
			reinterpret_cast<unsigned*>(cnt.data_ptr<int>()), m, 2304, 128);
	TORCH_CHECK(cudaGetLastError() == cudaSuccess, "bf256 qkv launch");
}
''',
])
_BVX_SRC = "".join([
r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_fp16.h>
#define DINL __device__ __forceinline__
DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }
DINL void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_f(float& x)    { asm volatile("" : "+f"(x)); }
template <int N> DINL void fence_ubank(unsigned (&b)[N]) {
#pragma unroll
		for (int i = 0; i < N; i++) fence_u(b[i]);
}
template <int N> DINL void fence_fbank(float (&b)[N]) {
#pragma unroll
		for (int i = 0; i < N; i++) fence_f(b[i]);
}
DINL unsigned long long make_desc_sw128(unsigned saddr) {
		return (unsigned long long)((saddr >> 4) & 0x3FFF)
				 | (1ull << 16)
				 | ((unsigned long long)(1024 >> 4) << 32)
				 | (1ull << 62);
}
template <int ACC>
DINL void wgmma_qk(unsigned* d, unsigned* a, unsigned long long db) {
		asm volatile(
				"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
				"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
				"%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
				"{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
				: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
					"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
					"+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
					"+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
					"+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
				: "l"(db), "n"(ACC));
}
''',
_MOEX_T10.substitute(V0=r'''DINL void wgmma_pv(float* d, unsigned* a, unsigned long long db) {
''', V1=r'''				"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3\n"
''', V2=r'''				"%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
				"{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
''', V3=r''''''),
r'''DINL __half2 u32h2(unsigned v) { return *reinterpret_cast<__half2*>(&v); }
DINL unsigned h2u32(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }
DINL unsigned prmt(unsigned a, unsigned b, unsigned sel) {
		unsigned r;
		asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
		return r;
}
constexpr int KIMG = 16384;
constexpr int RAWB = 16384;
constexpr unsigned NEG = 0xFC00;
#define M_INIT (-30000.0f)
DINL void mask_lohi(unsigned (&s)[32], int limA, int limB, int lowA, int lowB, int t) {
#pragma unroll
		for (int j = 0; j < 16; j++) {
				int k0 = 2 * t + 8 * j;
				if (k0 > limA || k0 < lowA)         s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
				if (k0 + 1 > limA || k0 + 1 < lowA) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
				if (k0 > limB || k0 < lowB)         s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
				if (k0 + 1 > limB || k0 + 1 < lowB) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
		}
}
''',
_MOEX_T10.substitute(V0=r'''DINL void wgmma_pv72(float* d, unsigned* a, unsigned long long db) {
''', V1=r'''				"{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3\n"
''', V2=r'''				"%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
				"{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
''', V3=r'''					"+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
'''),
r'''constexpr int VIMG9 = 9216;
constexpr int STG2 = KIMG + RAWB;
DINL void wgmma_qkw(unsigned* d, unsigned* a, unsigned long long db) {
		asm volatile(
				"{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
				"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
				"%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
				"{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
				: "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
					"=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
					"=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
					"=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
				: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
DINL bool softmax_sch_a(unsigned (&s)[32], float (&m)[2], float (&al)[2], __half2 (&kc)[2], float qk2f,
												__half2 qk8h2, int diag, int limA, int limB, int t) {
		if (diag) {
#pragma unroll
				for (int j = 0; j < 16; j++) {
						int k0 = 2 * t + 8 * j;
						if (k0 > limA)     s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
						if (k0 + 1 > limA) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
						if (k0 > limB)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
						if (k0 + 1 > limB) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
				}
		}
		__half2 t0v[8], t1v[8];
#pragma unroll
		for (int j = 0; j < 8; j++) {
				t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
				t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
		}
#pragma unroll
		for (int st = 4; st > 0; st >>= 1)
#pragma unroll
				for (int j = 0; j < 8; j++) if (j < st) {
						t0v[j] = __hmax2(t0v[j], t0v[j + st]);
						t1v[j] = __hmax2(t1v[j], t1v[j + st]);
				}
		const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
		const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
		al[0] = 1.0f; al[1] = 1.0f;
		const bool ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
		const bool moved = !__all_sync(0xFFFFFFFFu, ok);
		if (moved) {
				float r0 = f0, r1 = f1;
				r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
				r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
				r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
				r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
				const float mn0 = ceilf(fmaxf(m[0], r0 * qk2f) * 8.0f) * 0.125f;
				const float mn1 = ceilf(fmaxf(m[1], r1 * qk2f) * 8.0f) * 0.125f;
				al[0] = exp2f(m[0] - mn0);
				al[1] = exp2f(m[1] - mn1);
				m[0] = mn0; m[1] = mn1;
				kc[0] = __float2half2_rn(1144.0f - 8.0f * mn0);
				kc[1] = __float2half2_rn(1144.0f - 8.0f * mn1);
		}
		const __half2 h1024 = __float2half2_rn(1024.0f);
#pragma unroll
		for (int j = 0; j < 32; j++)
				s[j] = h2u32(__hmax2(__hfma2(u32h2(s[j]), qk8h2, kc[j & 1]), h1024));
		return moved;
}
#include <cuda_bf16.h>
#include <cuda_fp8.h>
__device__ __forceinline__ void eng_bal_row(const float* __restrict__ ws_acc, const float* __restrict__ ws_m, const float* __restrict__ ws_l,
																						long recb, int pst, int r, int dq, int np, float vsc, uint4 graw, float eps,
																						__nv_bfloat16* __restrict__ op, unsigned gmask) {
		const __nv_bfloat16* wsb = reinterpret_cast<const __nv_bfloat16*>(ws_acc);
		float M = -1e30f, Ls = 0.f, a[8];
#pragma unroll
		for (int i = 0; i < 8; i++) a[i] = 0.f;
#pragma unroll 1
		for (int p0 = 0; p0 < np; p0 += 6) {
				float mv[6], lv[6];
				uint4 xv[6];
#pragma unroll
				for (int p = 0; p < 6; p++) {
						if (p0 + p < np) {
								const long row = recb + (long)(p0 + p) * pst + r;
								mv[p] = __ldcg(ws_m + row);
								lv[p] = __ldcg(ws_l + row);
								xv[p] = __ldcg(reinterpret_cast<const uint4*>(wsb + row * 64 + dq));
						} else {
								mv[p] = -1e30f; lv[p] = 0.f; xv[p] = make_uint4(0u, 0u, 0u, 0u);
						}
				}
				float Mc = M;
#pragma unroll
				for (int p = 0; p < 6; p++) Mc = fmaxf(Mc, mv[p]);
				const float sc = exp2f(M - Mc);
				Ls *= sc;
#pragma unroll
				for (int i = 0; i < 8; i++) a[i] *= sc;
				M = Mc;
#pragma unroll
				for (int p = 0; p < 6; p++) {
						const float w = exp2f(mv[p] - M);
						Ls += lv[p] * w;
						const __nv_bfloat162* u = reinterpret_cast<const __nv_bfloat162*>(&xv[p]);
#pragma unroll
						for (int i = 0; i < 4; i++) { a[2 * i] += w * __bfloat162float(u[i].x); a[2 * i + 1] += w * __bfloat162float(u[i].y); }
				}
		}
		const float inv = vsc / Ls;
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 8; i++) { a[i] *= inv; ss += a[i] * a[i]; }
#pragma unroll
		for (int o2 = 1; o2 < 8; o2 <<= 1) ss += __shfl_xor_sync(gmask, ss, o2);
		const float rn = rsqrtf(ss * (1.0f / 64.f) + eps);
		const __nv_bfloat162* g = reinterpret_cast<const __nv_bfloat162*>(&graw);
		uint4 o;
		unsigned* ou = reinterpret_cast<unsigned*>(&o);
#pragma unroll
		for (int i = 0; i < 4; i++) {
				const float s0 = 1.f / (1.f + __expf(-__bfloat162float(g[i].x))), s1 = 1.f / (1.f + __expf(-__bfloat162float(g[i].y)));
				const __nv_bfloat162 rr = __floats2bfloat162_rn(a[2 * i] * rn * s0, a[2 * i + 1] * rn * s1);
				ou[i] = *reinterpret_cast<const unsigned*>(&rr);
		}
		*reinterpret_cast<uint4*>(op) = o;
}
__device__ __forceinline__ void eng_bal_fold(const int* __restrict__ ctr, const float* __restrict__ ws_acc, const float* __restrict__ ws_m,
																						 const float* __restrict__ ws_l, const __nv_bfloat16* __restrict__ qkv, int qkv_stride,
																						 int gate_col0, __nv_bfloat16* __restrict__ out, float vsc, float eps,
																						 int fb, int wg, int j, int nb, int np, long recb, int L, int t128) {
		const int LG = L * 8;
		const int nk = j < LG ? (LG - j + nb - 1) / nb : 0;
		if (nk <= 0) return;
		const int kk = t128 >> 3, dq = (t128 & 7) * 8;
		if (t128 == 0) {
				unsigned v;
				do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory"); } while (v & 255u);
		}
		asm volatile("barrier.sync %0, 128;" :: "r"(4 + wg) : "memory");
		const unsigned gm = 0xffu << (t128 & 24);
		for (int k = kk; k < nk; k += 16) {
				const int r = j + k * nb;
				const long tok_r = (long)fb * L + (r >> 3);
				const int qcol = (wg * 8 + (r & 7)) * 64 + dq;
				const uint4 graw = *reinterpret_cast<const uint4*>(qkv + tok_r * qkv_stride + gate_col0 + qcol);
				__nv_bfloat16* op = out + tok_r * (16 * 64) + qcol;
				eng_bal_row(ws_acc, ws_m, ws_l, recb, 2 * LG, r, dq, np, vsc, graw, eps, op, gm);
		}
}
#define V_ST 0
#define V_QE 0
#define V_PF 0
#define V_LN 3
#define V_RD 1
#define V_UW 1
#define V_MK 1
#define V_PL 1
#define V_NST3 0
#define V_FB 0
#define V_NOCOOP 0
#define V_B1_FOLD 0
#define V_EISS 0
#define V_LDSM 1
#define V_ILV 1
#define V_SLIDE_EN 0
#define V_IV1 1
#define V_CPA_L2 1
#include <stdexcept>
#include <type_traits>
#define V_STG (2 * 2 * STG2)
#define V_IMG (2 * 4 * VIMG9)
constexpr int VIMG8 = 8192;
#define BV_NST 2
#define BV_STG V_STG
#define BV_IMG V_IMG
struct VSm {
	unsigned char nrow[2][8][2][128];
	int np, ntl;
};
DINL int v_ldidx(const int* p) { int v; asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
template <int N> DINL void v_waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DINL void v_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
DINL void bv_sincos(float ang, float* sn, float* cs) {
	const double a = (double)ang;
	const float r = (float)(a - 6.283185307179586 * floor(a * 0.15915494309189535 + 0.5));
	__sincosf(r, sn, cs);
}
DINL bool bv_softmax_sch_a_slide(unsigned (&s)[32], float (&m)[2], float (&al)[2], __half2 (&kc)[2], float qk2f,
																 __half2 qk8h2, int diag, int limA, int limB, int lowA, int lowB, int t) {
	if (diag) mask_lohi(s, limA, limB, lowA, lowB, t);
	__half2 t0v[8], t1v[8];
#pragma unroll
	for (int j = 0; j < 8; j++) {
		t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
		t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
	}
#pragma unroll
	for (int st = 4; st > 0; st >>= 1)
#pragma unroll
		for (int j = 0; j < 8; j++) if (j < st) {
			t0v[j] = __hmax2(t0v[j], t0v[j + st]);
			t1v[j] = __hmax2(t1v[j], t1v[j + st]);
		}
	const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
	const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
	al[0] = 1.0f; al[1] = 1.0f;
	const bool ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
	const bool moved = !__all_sync(0xFFFFFFFFu, ok);
	if (moved) {
		float r0 = f0, r1 = f1;
		r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
		r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
		r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
		r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
		const float mn0 = ceilf(fmaxf(m[0], r0 * qk2f) * 8.0f) * 0.125f;
		const float mn1 = ceilf(fmaxf(m[1], r1 * qk2f) * 8.0f) * 0.125f;
		al[0] = exp2f(m[0] - mn0);
		al[1] = exp2f(m[1] - mn1);
		m[0] = mn0; m[1] = mn1;
		kc[0] = (mn0 <= M_INIT) ? __float2half2_rn(-60000.0f) : __float2half2_rn(1144.0f - 8.0f * mn0);
		kc[1] = (mn1 <= M_INIT) ? __float2half2_rn(-60000.0f) : __float2half2_rn(1144.0f - 8.0f * mn1);
	}
	const __half2 h1024 = __float2half2_rn(1024.0f);
#pragma unroll
	for (int j = 0; j < 32; j++)
		s[j] = h2u32(__hmax2(__hfma2(u32h2(s[j]), qk8h2, kc[j & 1]), h1024));
	return moved;
}
struct VHead {
	unsigned qf[8];
	float m[2], al[2];
	__half2 kc[2];
	float acc[36];
	unsigned pk[16];
	bool resc;
	DINL static void load(uint2 (&raw)[2][4], const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int b, int L, int hd, int tok0, int hq, int t) {
#pragma unroll
		for (int rr = 0; rr < 2; rr++) {
			const int tok = tok0 + rr;
			const __nv_bfloat16* qp = qkv + ((long)b * L + tok) * qkv_stride + (hd * 8 + hq) * 64 + 4 * t;
#pragma unroll
			for (int c4 = 0; c4 < 4; c4++) raw[rr][c4] = tok < L ? *reinterpret_cast<const uint2*>(qp + 16 * c4) : make_uint2(0u, 0u);
		}
	}
	DINL void build(const uint2 (&raw)[2][4], float eps) {
		float x[2][16];
#pragma unroll
		for (int rr = 0; rr < 2; rr++)
#pragma unroll
''',
_MOEX_I29,
r'''#pragma unroll
''',
_MOEX_B45,
r'''#pragma unroll
			for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
				for (int hi2 = 0; hi2 < 2; hi2++) {
					const int c4 = 2 * sl2 + hi2;
					qf[4 * sl2 + rr + 2 * hi2] =
							(unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[rr][4 * c4] * rn, x[rr][4 * c4 + 1] * rn), __NV_SATFINITE, __NV_E4M3)
							| ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[rr][4 * c4 + 2] * rn, x[rr][4 * c4 + 3] * rn), __NV_SATFINITE, __NV_E4M3) << 16);
				}
		}
		m[0] = m[1] = M_INIT;
		kc[0] = kc[1] = __float2half2_rn(-60000.0f);
#pragma unroll
		for (int i = 0; i < 36; i++) acc[i] = 0.f;
#pragma unroll
		for (int i = 0; i < 16; i++) pk[i] = 0u;
		resc = false;
	}
	DINL void qk(unsigned (&s_)[32], unsigned long long dq) {
		wgmma_fence();
		wgmma_qkw(s_, qf, dq);
		wgmma_qk<1>(s_, qf + 4, dq + 2);
		wgmma_commit();
	}
	DINL void pv(unsigned long long dv) {
		fence_fbank(acc);
		fence_ubank(pk);
		wgmma_fence();
#pragma unroll
		for (int js = 0; js < 4; js++) wgmma_pv72(acc, pk + 4 * js, dv + 2 * js);
		wgmma_commit();
	}
	DINL void build_rope(const uint2 (&raw)[2][4], float eps, int seqb, int tok0, int t, const float* __restrict__ inv_freq) {
		float2 qfr[4];
#pragma unroll
		for (int c4 = 0; c4 < 4; c4++) qfr[c4] = *reinterpret_cast<const float2*>(inv_freq + 8 * c4 + 2 * t);
		float x[2][16];
#pragma unroll
		for (int rr = 0; rr < 2; rr++)
#pragma unroll
''',
_MOEX_I29,
r'''#pragma unroll
''',
_MOEX_B45,
r'''			const float pf = (float)(seqb + tok0 + rr);
#pragma unroll
			for (int c4 = 0; c4 < 4; c4++)
#pragma unroll
				for (int i2 = 0; i2 < 2; i2++) {
					float sn, cs;
					bv_sincos(pf * (i2 ? qfr[c4].y : qfr[c4].x), &sn, &cs);
					const float ev = x[rr][4 * c4 + 2 * i2] * rn, od = x[rr][4 * c4 + 2 * i2 + 1] * rn;
					x[rr][4 * c4 + 2 * i2]     = ev * cs - od * sn;
					x[rr][4 * c4 + 2 * i2 + 1] = ev * sn + od * cs;
				}
#pragma unroll
			for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
				for (int hi2 = 0; hi2 < 2; hi2++) {
					const int c4 = 2 * sl2 + hi2;
					qf[4 * sl2 + rr + 2 * hi2] =
							(unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[rr][4 * c4], x[rr][4 * c4 + 1]), __NV_SATFINITE, __NV_E4M3)
							| ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[rr][4 * c4 + 2], x[rr][4 * c4 + 3]), __NV_SATFINITE, __NV_E4M3) << 16);
				}
		}
		m[0] = m[1] = M_INIT;
		kc[0] = kc[1] = __float2half2_rn(-60000.0f);
#pragma unroll
		for (int i = 0; i < 36; i++) acc[i] = 0.f;
#pragma unroll
		for (int i = 0; i < 16; i++) pk[i] = 0u;
		resc = false;
	}
	DINL void sm_a(unsigned (&s_)[32], float qk2f, __half2 qk8h2, int diag, int limA, int limB, int t) {
		resc = softmax_sch_a(s_, m, al, kc, qk2f, qk8h2, diag, limA, limB, t);
	}
	DINL void sm_a_slide(unsigned (&s_)[32], float qk2f, __half2 qk8h2, int diag, int limA, int limB, int lowA, int lowB, int t) {
		resc = bv_softmax_sch_a_slide(s_, m, al, kc, qk2f, qk8h2, diag, limA, limB, lowA, lowB, t);
	}
	DINL void pv6(unsigned long long dv, unsigned long long dones) {
		fence_fbank(acc);
		fence_ubank(pk);
		wgmma_fence();
#pragma unroll
		for (int js = 0; js < 4; js++) {
			wgmma_pv(acc, pk + 4 * js, dv + 2 * js);
			asm volatile(
					"{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
					"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3\n"
					"{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
					: "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]),
						"+r"(pk[4 * js + 0]), "+r"(pk[4 * js + 1]), "+r"(pk[4 * js + 2]), "+r"(pk[4 * js + 3])
					: "l"(dones), "n"(1));
		}
		wgmma_commit();
	}
	DINL void sm_b(unsigned (&s_)[32]) {
		if (resc) {
#pragma unroll
			for (int j = 0; j < 9; j++) {
				acc[4 * j]     *= al[0]; acc[4 * j + 1] *= al[0];
				acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
			}
		}
#pragma unroll
		for (int js = 0; js < 4; js++) {
			pk[4 * js]     = prmt(s_[8 * js],     s_[8 * js + 2], 0x6420);
			pk[4 * js + 1] = prmt(s_[8 * js + 1], s_[8 * js + 3], 0x6420);
			pk[4 * js + 2] = prmt(s_[8 * js + 4], s_[8 * js + 6], 0x6420);
			pk[4 * js + 3] = prmt(s_[8 * js + 5], s_[8 * js + 7], 0x6420);
		}
	}
	DINL void stage(char* img, float* __restrict__ ws_m, float* __restrict__ ws_l, long rbase, int tok0, int hq, int t, int L) {
#pragma unroll
		for (int rr = 0; rr < 2; rr++) {
			const int tok = tok0 + rr;
			if (tok >= L) continue;
			const int r = tok * 8 + hq;
#pragma unroll
			for (int j = 0; j < 8; j++)
				*reinterpret_cast<__nv_bfloat162*>(img + r * 144 + (8 * j + 2 * t) * 2) = __floats2bfloat162_rn(acc[4 * j + 2 * rr], acc[4 * j + 2 * rr + 1]);
			if (t == 0) { ws_m[rbase + r] = m[rr]; ws_l[rbase + r] = acc[32 + 2 * rr]; }
		}
	}
	DINL void stage_f32(float* sbuf, int tok0, int hq, int t, int L) const {
#pragma unroll
		for (int rr = 0; rr < 2; rr++) {
			const int tok = tok0 + rr;
			if (tok >= L) continue;
			const int r = tok * 8 + hq;
#pragma unroll
			for (int j = 0; j < 8; j++)
				*reinterpret_cast<float2*>(sbuf + r * 68 + 8 * j + 2 * t) = make_float2(acc[4 * j + 2 * rr], acc[4 * j + 2 * rr + 1]);
			if (t == 0) { sbuf[r * 68 + 64] = m[rr]; sbuf[r * 68 + 65] = acc[32 + 2 * rr]; }
		}
	}
};
using BVSmT = VSm;
DINL void bv_cpa16h(unsigned dst, const void* src, uint64_t pol) {
	asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
DINL void bv_cpa16(unsigned dst, const void* src) {
	asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
DINL void v_vtrans_ldsm(unsigned rb_u32, unsigned vimg_u32, unsigned vld_off, unsigned vst_off, unsigned, unsigned) {
	const unsigned sel0 = (threadIdx.x & 16) ? 0x7531u : 0x6420u, sel1 = sel0 ^ 0x1111u;
#pragma unroll
	for (int p = 0; p < 4; p++) {
		unsigned x0, x1, x2, x3;
		asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
								 : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(rb_u32 + vld_off + 4096u * p));
		const unsigned y0 = prmt(x0, x1, sel0), y1 = prmt(x0, x1, sel1);
		const unsigned y2 = prmt(x2, x3, sel0), y3 = prmt(x2, x3, sel1);
		asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
								 :: "r"(vimg_u32 + (vst_off ^ (32u * p))), "r"(y0), "r"(y1), "r"(y2), "r"(y3) : "memory");
	}
}
__device__ __forceinline__ void bv_wg_fold(
		const int* __restrict__ ctr, const float* __restrict__ ws_acc, const float* __restrict__ ws_m,
		const __nv_bfloat16* __restrict__ qkv, int qkv_stride,
		int gate_col0, __nv_bfloat16* __restrict__ out, float vsc, float eps,
		int fb, int wg, int r0, int nfold, int np, long recb, int L, int t128, char* sscratch) {
	const int LG = L * 8;
	if (r0 >= LG) return;
	float gs0 = 0.f, gs1 = 0.f;
	if (t128 < 32) {
		const long tok_r0 = (long)fb * L + (r0 >> 3);
		const int qcol0 = (wg * 8 + (r0 & 7)) * 64 + 2 * t128;
		const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv + tok_r0 * qkv_stride + gate_col0 + qcol0);
		gs0 = 1.f / (1.f + __expf(-__bfloat162float(g2.x)));
		gs1 = 1.f / (1.f + __expf(-__bfloat162float(g2.y)));
	}
	if (t128 == 0) {
		unsigned v;
		do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory"); } while (v & 255u);
	}
	asm volatile("barrier.sync %0, 128;" :: "r"(4 + wg) : "memory");
	float* racc = reinterpret_cast<float*>(sscratch);
	float2* rml = reinterpret_cast<float2*>(sscratch + 4096);
	const int sg = t128 >> 3, l8 = t128 & 7, dq = l8 * 8;
	const unsigned gm = 0xffu << (t128 & 24);
	const int pst = 2 * LG;
	const __nv_bfloat16* wsb = reinterpret_cast<const __nv_bfloat16*>(ws_acc);
	const float2* ws_ml = reinterpret_cast<const float2*>(ws_m);
	for (int r = r0; r < LG; r += nfold) {
		float M = -1e30f, Ls = 0.f, a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
		auto burst9 = [&](int p0) {
			float mv[9], lv[9];
			uint4 xv[9];
#pragma unroll
			for (int u = 0; u < 9; u++) {
				const int p = p0 + 16 * u;
				if (p < np) {
					const long row = recb + (long)p * pst + r;
					float2 ml = make_float2(-1e30f, 0.f);
					if (l8 == 0) ml = __ldcg(ws_ml + row);
					mv[u] = __shfl_sync(gm, ml.x, 0, 8);
					lv[u] = __shfl_sync(gm, ml.y, 0, 8);
					xv[u] = __ldcg(reinterpret_cast<const uint4*>(wsb + row * 64 + dq));
				} else {
					mv[u] = -1e30f; lv[u] = 0.f; xv[u] = make_uint4(0u, 0u, 0u, 0u);
				}
			}
			float Mc = M;
#pragma unroll
			for (int u = 0; u < 9; u++) Mc = fmaxf(Mc, mv[u]);
			if (p0 >= 16) {
				const float sc = exp2f(M - Mc);
				Ls *= sc;
#pragma unroll
				for (int i = 0; i < 8; i++) a[i] *= sc;
			}
			M = Mc;
#pragma unroll
			for (int u = 0; u < 9; u++) {
				const float wgt = exp2f(mv[u] - M);
				Ls += lv[u] * wgt;
				const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&xv[u]);
#pragma unroll
				for (int i = 0; i < 4; i++) {
					a[2 * i]     += wgt * __bfloat162float(bf[i].x);
					a[2 * i + 1] += wgt * __bfloat162float(bf[i].y);
				}
			}
		};
		if (np <= 144) {
			burst9(sg);
		} else {
#pragma unroll 1
			for (int p0 = sg; p0 < np; p0 += 144) burst9(p0);
		}
		*reinterpret_cast<float4*>(racc + sg * 68 + dq)     = make_float4(a[0], a[1], a[2], a[3]);
		*reinterpret_cast<float4*>(racc + sg * 68 + dq + 4) = make_float4(a[4], a[5], a[6], a[7]);
		if (l8 == 0) rml[sg] = make_float2(M, Ls);
		asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");
		if (t128 < 32) {
			float2 mlw[16], aw[16];
			float M2 = -1e30f;
#pragma unroll
			for (int i = 0; i < 16; i++) {
				mlw[i] = rml[i];
				aw[i]  = *reinterpret_cast<const float2*>(racc + i * 68 + 2 * t128);
				M2 = fmaxf(M2, mlw[i].x);
			}
			float L2 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
			for (int i = 0; i < 16; i++) {
				const float wt = exp2f(mlw[i].x - M2);
				L2 += mlw[i].y * wt;
				b0 += aw[i].x * wt;
				b1 += aw[i].y * wt;
			}
			const float inv = vsc / L2;
			b0 *= inv; b1 *= inv;
			float ss = b0 * b0 + b1 * b1;
#pragma unroll
			for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
			const float rn = rsqrtf(ss * (1.0f / 64.f) + eps);
			const long tok_r = (long)fb * L + (r >> 3);
			const int qcol = (wg * 8 + (r & 7)) * 64 + 2 * t128;
			float s0 = gs0, s1 = gs1;
			if (r != r0) {
				const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv + tok_r * qkv_stride + gate_col0 + qcol);
				s0 = 1.f / (1.f + __expf(-__bfloat162float(g2.x)));
				s1 = 1.f / (1.f + __expf(-__bfloat162float(g2.y)));
			}
			*reinterpret_cast<__nv_bfloat162*>(out + tok_r * (16 * 64) + qcol) =
					__floats2bfloat162_rn(b0 * rn * s0, b1 * rn * s1);
		}
		if (r + nfold < LG) asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");
	}
}
template <bool CMRG = true, bool B1_FOLD = false, bool SLIDE = false>
__global__ void __launch_bounds__(256, 1) bvx_kernel(
		const __nv_bfloat16* __restrict__ qkv, int qkv_stride, unsigned char* __restrict__ kc, unsigned char* __restrict__ vc,
		const int* __restrict__ pt, int pt_stride, const int* __restrict__ lens, const long long* __restrict__ cache_loc,
		const float* __restrict__ k_scale, const float* __restrict__ v_scale, float smqk_log2e, float rcp_k, float rcp_v, float eps,
		int B, int L, int bw, int window, const float* __restrict__ inv_freq,
		float* __restrict__ ws_acc, float* __restrict__ ws_m, float* __restrict__ ws_l, int* __restrict__ tickets,
		__nv_bfloat16* __restrict__ out, unsigned long long* __restrict__ dbg) {
	extern __shared__ __align__(1024) char smem[];
	BVSmT& sm = *reinterpret_cast<BVSmT*>(smem + BV_STG + BV_IMG);
	int* sP = reinterpret_cast<int*>(smem + BV_STG + BV_IMG + sizeof(BVSmT));
	int* sL = sP + B + 1;
	int* pre = sL + B;
	unsigned short* pb = reinterpret_cast<unsigned short*>(pre + B + 1);
	unsigned short* pta = pb + B;
	unsigned short* ptb = pta + B;
	const int tid = threadIdx.x;
	const int w = __shfl_sync(0xffffffffu, tid >> 7, 0);
	asm volatile("griddepcontrol.launch_dependents;");
	const int t128 = tid & 127, wiw = t128 >> 5, lane = tid & 31, t = lane & 3, hq = lane >> 2;
	const int c = blockIdx.x, G = gridDim.x, LG = L * 8, tok0 = 2 * wiw;
	char* ring = smem + w * BV_NST * STG2;
	char* vimgs = smem + BV_STG + w * 4 * VIMG9;
	const unsigned ringb = (unsigned)__cvta_generic_to_shared(ring);
	const unsigned vimgb = (unsigned)__cvta_generic_to_shared(vimgs);
	auto ones = [&](int img) {
		*reinterpret_cast<uint2*>(vimgs + img * VIMG9 + 8192 + t128 * 8) = t128 < 16 ? make_uint2(0x38383838u, 0x38383838u) : make_uint2(0u, 0u);
	};
	auto init_vimgs = [&]() {
#pragma unroll
		for (int img = 0; img < 4; img++) ones(img);
		for (int i = t128; i < 4 * 512; i += 128)
			*reinterpret_cast<uint4*>(vimgs + (i >> 9) * VIMG9 + (i & 511) * 16) = make_uint4(0u, 0u, 0u, 0u);
		fence_proxy_async();
	};
	if constexpr (B1_FOLD) {
	} else {
		init_vimgs();
		if (tid < 32) {
			int run = 0;
#pragma unroll 1
			for (int cb = 0; cb < B; cb += 32) {
				const int bb = cb + lane;
				const int sq = bb < B ? lens[bb] : 0;
				const int lo_b = (SLIDE && bb < B) ? (max(0, sq - window + 1) >> 7) : 0;
				const int tl = bb < B ? (((sq + L + 127) >> 7) - lo_b) : 0;
				int x = tl;
#pragma unroll
				for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
				if (bb < B) { sP[bb + 1] = run + x; sL[bb] = sq; }
				run += __shfl_sync(0xffffffffu, x, 31);
			}
			if (lane == 0) sP[0] = 0;
		}
		__syncthreads();
	}
	const int T = sP[B];
	const int Ge = min(G, T);
	if (c >= Ge) return;
	const int W = T + bw * B;
	auto VV = [&](int bb) { return sP[bb] + bw * bb; };
	auto cof = [&](int v) { return (int)(((unsigned)(v + 1) * (unsigned)Ge - 1u) / (unsigned)W); };
	if constexpr (!B1_FOLD) {
		const int v0 = (int)(((unsigned)c * (unsigned)W) / (unsigned)Ge);
		const int v1 = (int)(((unsigned)(c + 1) * (unsigned)W) / (unsigned)Ge);
		if (tid == 0) {
			int lo_ = 0, hi_ = B - 1;
			while (lo_ < hi_) { const int mid = (lo_ + hi_ + 1) >> 1; if (VV(mid) <= v0) lo_ = mid; else hi_ = mid - 1; }
			int np = 0, ntl = 0;
			for (int bb = lo_; bb < B && VV(bb) + bw < v1; bb++) {
				const int r0 = VV(bb) + bw, x0 = max(v0, r0), x1 = min(v1, VV(bb + 1));
				if (x1 <= x0) continue;
				const int lo_b = SLIDE ? (max(0, sL[bb] - window + 1) >> 7) : 0;
				pb[np] = (unsigned short)bb;
				pta[np] = (unsigned short)(lo_b + (x0 - r0));
				ptb[np] = (unsigned short)(lo_b + (x1 - r0));
				pre[np] = ntl;
				ntl += x1 - x0;
				np++;
			}
			pre[np] = ntl;
			sm.np = np; sm.ntl = ntl;
		}
		__syncthreads();
	}
	const int np = sm.np, ntl = sm.ntl;
	if (ntl == 0) return;
	asm volatile("griddepcontrol.wait;" ::: "memory");
	const int myn = (ntl + 1 - w) >> 1;
	auto cnt = [&](int x) { return (x + 1 - w) >> 1; };
	const int ch = t128 & 7, rb = t128 >> 3;
	int iv1 = 0;
	int fp = 0, fend = pre[1], fkoff = (int)pta[0], ftot = sL[pb[0]] + L;
	const int* fprow = pt + (long)pb[0] * pt_stride;
	auto fetch = [&](int k) {
		const int j = w + 2 * k;
		while (j >= fend) {
			fp++;
			const int b = (int)pb[fp];
			fend = pre[fp + 1]; fkoff = (int)pta[fp] - pre[fp]; ftot = sL[b] + L; fprow = pt + (long)b * pt_stride;
		}
		const int p0 = (j + fkoff) * 128;
		const int f_off = (wiw << 2) | (lane & 3) | ((lane & 28) << 2);
		iv1 = v_ldidx(fprow + (p0 + 128 <= ftot ? (p0 + f_off) : min(p0 + f_off, ftot - 1)));
	};
	uint64_t kvpol_;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(kvpol_));
	auto issue = [&](int sg) {
		const unsigned st = ringb + sg * STG2;
		const unsigned kd = st + rb * 128 + ((ch ^ (rb & 7)) << 4);
#pragma unroll
		for (int i = 0; i < 8; i++) {
			const int idx = __shfl_sync(0xffffffffu, iv1, (i << 2) | (lane >> 3));
			const unsigned ro = (unsigned)idx * 8u + (unsigned)ch;
			bv_cpa16h(kd + 2048u * i, kc + (size_t)ro * 16u, kvpol_);
			bv_cpa16h(kd + KIMG + 2048u * i, vc + (size_t)ro * 16u, kvpol_);
		}
	};
	auto refill = [&](int k, int sg) {
		if (k + BV_NST < myn) issue(sg);
		v_commit();
		if (k + BV_NST + 1 < myn) fetch(k + BV_NST + 1);
	};
	auto nr_load = [&](int b, uint4 (&nraw)[2]) {
#pragma unroll
		for (int ps = 0; ps < 2; ps++) {
			const int nu = 16 * ps + (t128 >> 3), nd0 = (t128 & 7) * 8;
			const int ntok = nu >> 2, nisv = (nu >> 1) & 1, nkh = nu & 1;
			nraw[ps] = ntok < L ? *reinterpret_cast<const uint4*>(qkv + ((long)b * L + ntok) * qkv_stride + (16 + 2 * nisv + nkh) * 64 + nd0)
													: make_uint4(0u, 0u, 0u, 0u);
		}
	};
	auto nr_build = [&](int b, int seqb, const uint4 (&nraw)[2]) {
		float4 nfr = make_float4(0.f, 0.f, 0.f, 0.f);
		if constexpr (SLIDE) {
			if (inv_freq) nfr = *reinterpret_cast<const float4*>(inv_freq + (t128 & 7) * 4);
		}
#pragma unroll
		for (int ps = 0; ps < 2; ps++) {
			const int nu = 16 * ps + (t128 >> 3), nd0 = (t128 & 7) * 8;
			const int ntok = nu >> 2, nisv = (nu >> 1) & 1, nkh = nu & 1;
			const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&nraw[ps]);
			float x[8];
#pragma unroll
			for (int i = 0; i < 4; i++) { x[2 * i] = __bfloat162float(p2[i].x); x[2 * i + 1] = __bfloat162float(p2[i].y); }
			float ss = 0.f;
#pragma unroll
			for (int i = 0; i < 8; i++) ss += x[i] * x[i];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			ss += __shfl_xor_sync(0xffffffffu, ss, 4);
			if (ntok < L) {
				if constexpr (SLIDE) {
					if (!nisv && inv_freq) {
						const float krn = rsqrtf(ss * (1.0f / 64) + eps);
						const float pf = (float)(seqb + ntok);
						const float fr[4] = {nfr.x, nfr.y, nfr.z, nfr.w};
#pragma unroll
						for (int i2 = 0; i2 < 4; i2++) {
							float sn, cs;
							bv_sincos(pf * fr[i2], &sn, &cs);
							const float ev = x[2 * i2] * krn, od = x[2 * i2 + 1] * krn;
							x[2 * i2]     = (ev * cs - od * sn) * rcp_k;
							x[2 * i2 + 1] = (ev * sn + od * cs) * rcp_k;
						}
					} else {
						const float sc = nisv ? rcp_v : rsqrtf(ss * (1.0f / 64) + eps) * rcp_k;
#pragma unroll
						for (int i = 0; i < 8; i++) x[i] *= sc;
					}
				} else {
					const float sc = nisv ? rcp_v : rsqrtf(ss * (1.0f / 64) + eps) * rcp_k;
#pragma unroll
					for (int i = 0; i < 8; i++) x[i] *= sc;
				}
				uint2 q8v;
				q8v.x = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[0], x[1]), __NV_SATFINITE, __NV_E4M3)
							| ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[2], x[3]), __NV_SATFINITE, __NV_E4M3) << 16);
				q8v.y = (unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[4], x[5]), __NV_SATFINITE, __NV_E4M3)
							| ((unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[6], x[7]), __NV_SATFINITE, __NV_E4M3) << 16);
				*reinterpret_cast<uint2*>((nisv ? vc : kc) + cache_loc[(long)b * L + ntok] * 128 + nkh * 64 + nd0) = q8v;
				*reinterpret_cast<uint2*>(&sm.nrow[w][ntok][nisv][nkh * 64 + nd0]) = q8v;
			}
		}
	};
	if (myn > 0) { fetch(0); issue(0); }
	v_commit();
	if (myn > 1) { fetch(1); issue(1); }
	v_commit();
	if (myn > 2) fetch(2);
	if (V_PF) {
		const int nl = np * L * 36;
		for (int i = tid; i < nl; i += 256) {
			const int pp = i / (L * 36), rem = i - pp * (L * 36), tok = rem / 36, ln = rem - tok * 36;
			asm volatile("prefetch.global.L2 [%0];" :: "l"(qkv + ((long)pb[pp] * L + tok) * qkv_stride + ln * 64));
		}
	}
	const float qk2f = k_scale[0] * smqk_log2e;
	const __half2 qk8h2 = __float2half2_rn(8.0f * qk2f);
	unsigned vld0, vst0;
	constexpr unsigned vsel0 = 0u, vsel1 = 0u;
	{
		const int m_ = lane >> 3, r_ = lane & 7;
		const int d_ = 16 * wiw + 2 * r_ + ((m_ ^ (r_ >> 2)) & 1);
		vld0 = KIMG + lane * 128 + ((wiw ^ r_) << 4);
		vst0 = d_ * 128 + (((m_ >> 1) ^ (d_ & 7)) << 4);
	}
	auto dq = [&](int sg, int h) { return make_desc_sw128(ringb + sg * STG2 + 64 * h); };
	auto dv = [&](int buf, int h) { return make_desc_sw128(vimgb + (buf * 2 + h) * VIMG9); };
	auto dv0 = [&]() { return make_desc_sw128(vimgb); };
	auto dv8 = [&](int h) { return make_desc_sw128(vimgb + h * VIMG8); };
	auto vtr_h = [&](int sg, int h) {
		v_vtrans_ldsm(ringb + sg * STG2, vimgb + (sg * 2 + h) * VIMG9, vld0 ^ (64u * h), vst0, vsel0, vsel1);
	};
	auto vtr = [&](int sg) {
		vtr_h(sg, 0);
		vtr_h(sg, 1);
		fence_proxy_async();
		asm volatile("bar.sync %0, 128;" :: "r"(1 + w) : "memory");
	};
	if constexpr (B1_FOLD) {
		init_vimgs();
	} else {
	}
	using BVHeadT = VHead;
	BVHeadT H0, H1;
	if constexpr (B1_FOLD) {
	} else {
	}
#pragma unroll 1
	for (int p = 0; p < np; p++) {
		const int b = (int)pb[p], seqb = sL[b], tot = seqb + L, hi = min(tot, (int)ptb[p] * 128);
		const bool pnew = (int)ptb[p] * 128 > seqb;
		const int vA = min(hi - 1, seqb + tok0), vB = min(hi - 1, seqb + tok0 + 1);
		const int wA = SLIDE ? max(0, seqb + tok0 - window + 1) : 0;
		const int wB = SLIDE ? max(0, seqb + tok0 + 1 - window + 1) : 0;
		const int ka = cnt(pre[p]), kb = cnt(pre[p + 1]);
		const int pkoff = (int)pta[p] - pre[p] + w;
		if (kb > ka && !((V_QE || B1_FOLD) && p == 0)) {
			uint2 q0[2][4], q1[2][4];
			uint4 nr[2];
			VHead::load(q0, qkv, qkv_stride, b, L, 0, tok0, hq, t);
			VHead::load(q1, qkv, qkv_stride, b, L, 1, tok0, hq, t);
			if (pnew) nr_load(b, nr);
			if constexpr (SLIDE) {
				if (inv_freq) {
					H0.build_rope(q0, eps, seqb, tok0, t, inv_freq);
					H1.build_rope(q1, eps, seqb, tok0, t, inv_freq);
				} else {
					H0.build(q0, eps);
					H1.build(q1, eps);
				}
			} else {
				H0.build(q0, eps);
				H1.build(q1, eps);
			}
			if (pnew) nr_build(b, seqb, nr);
		}
		auto land = [&](int k, int sg, int& limA, int& limB, int& lowA, int& lowB, int& diag) {
			v_waitg<BV_NST - 1>();
			asm volatile("bar.sync %0, 128;" :: "r"(1 + w) : "memory");
			const int p0 = (pkoff + 2 * k) * 128;
			if (pnew && p0 + 127 >= seqb) {
				char* st = ring + sg * STG2;
				const int r0 = max(0, seqb - p0);
				for (int i = r0 * 8 + t128; i < 128 * 8; i += 128) {
					const int r = i >> 3, cc = i & 7, pos = p0 + r;
					uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = kv;
					if (pos < tot) {
						kv = *reinterpret_cast<const uint4*>(&sm.nrow[w][pos - seqb][0][cc * 16]);
						vv = *reinterpret_cast<const uint4*>(&sm.nrow[w][pos - seqb][1][cc * 16]);
					}
					*reinterpret_cast<uint4*>(st + r * 128 + ((cc ^ (r & 7)) << 4)) = kv;
					*reinterpret_cast<uint4*>(st + KIMG + r * 128 + ((cc ^ (r & 7)) << 4)) = vv;
				}
				asm volatile("bar.sync %0, 128;" :: "r"(1 + w) : "memory");
			}
			fence_proxy_async();
			limA = vA - p0; limB = vB - p0;
			if constexpr (SLIDE) {
				lowA = wA - p0; lowB = wB - p0;
				diag = (limA < 127) | (limB < 127) | (lowA > 0) | (lowB > 0);
			} else {
				lowA = 0; lowB = 0;
				diag = (limA < 127) | (limB < 127);
			}
		};
		auto run_sm_a_unmasked = [&](BVHeadT& H, unsigned (&s_)[32]) {
			if constexpr (SLIDE) H.sm_a_slide(s_, qk2f, qk8h2, 0, 127, 127, 0, 0, t);
			else H.sm_a(s_, qk2f, qk8h2, 0, 127, 127, t);
		};
		auto run_sm_a = [&](BVHeadT& H, unsigned (&s_)[32], bool msk, int diag, int limA, int limB, int lowA, int lowB) {
			if constexpr (SLIDE) {
				if (msk) H.sm_a_slide(s_, qk2f, qk8h2, diag, limA, limB, lowA, lowB, t);
				else H.sm_a_slide(s_, qk2f, qk8h2, 0, 127, 127, 0, 0, t);
			} else {
				if (msk) H.sm_a(s_, qk2f, qk8h2, diag, limA, limB, t);
				else H.sm_a(s_, qk2f, qk8h2, 0, 127, 127, t);
			}
		};
		if (kb > ka) {
			int kmin = 0;
			if constexpr (!SLIDE) {
				const int X = min(hi, seqb + 1) - 128 * (pkoff + 1);
				kmin = X < 0 ? 0 : X / 256 + 1;
			}
			const int k0 = ka + 1 - V_PL;
			const int km = V_MK ? min(kb, max(k0, kmin)) : k0;
			auto body = [&](int k, auto masked) {
				constexpr bool MSK = decltype(masked)::value;
				const int sg = k & 1;
				int limA, limB, lowA, lowB, diag;
				land(k, sg, limA, limB, lowA, lowB, diag);
				unsigned s[32];
				H0.qk(s, dq(sg, 0));
				H0.pv(dv(sg ^ 1, 0));
				H1.pv(dv(sg ^ 1, 1));
				vtr_h(sg, 0);
				wgmma_wait<2>();
				fence_ubank(s);
				if constexpr (MSK) run_sm_a(H0, s, true, diag, limA, limB, lowA, lowB);
				else run_sm_a_unmasked(H0, s);
				fence_ubank(s);
				wgmma_wait<1>();
				fence_fbank(H0.acc); fence_ubank(H0.pk);
				H0.sm_b(s);
				fence_ubank(s);
				H1.qk(s, dq(sg, 1));
				vtr_h(sg, 1);
				fence_proxy_async();
				wgmma_wait<0>();
				asm volatile("bar.sync %0, 128;" :: "r"(1 + w) : "memory");
				fence_ubank(s);
				fence_fbank(H1.acc); fence_ubank(H1.pk);
				refill(k, sg);
				if constexpr (MSK) run_sm_a(H1, s, true, diag, limA, limB, lowA, lowB);
				else run_sm_a_unmasked(H1, s);
				fence_ubank(s);
				H1.sm_b(s);
			};
#pragma unroll 1
			for (int k = k0; k < km; k++) body(k, std::false_type{});
#pragma unroll 1
			for (int k = km; k < kb; k++) body(k, std::true_type{});
			H0.pv(dv((kb - 1) & 1, 0));
			H1.pv(dv((kb - 1) & 1, 1));
			wgmma_wait<0>();
			fence_fbank(H0.acc); fence_fbank(H1.acc);
			if constexpr (CMRG) {
				H0.stage_f32(reinterpret_cast<float*>(vimgs + 0 * 2 * VIMG9), tok0, hq, t, L);
				H1.stage_f32(reinterpret_cast<float*>(vimgs + 1 * 2 * VIMG9), tok0, hq, t, L);
			}
		} else {
		}
		if constexpr (CMRG) {
			const int ka_w0 = (pre[p] + 1) >> 1, kb_w0 = (pre[p + 1] + 1) >> 1;
			const int ka_w1 = pre[p] >> 1,       kb_w1 = pre[p + 1] >> 1;
			const bool has0 = (kb_w0 > ka_w0),   has1 = (kb_w1 > ka_w1);
			const long rbase = ((long)(c + b) * 2 + w) * LG;
			__nv_bfloat16* gdst = reinterpret_cast<__nv_bfloat16*>(ws_acc) + rbase * 64;
			const int r8 = t128 >> 3, l8 = t128 & 7, d0 = l8 * 8;
			__syncthreads();
			{
				const float* s0p = reinterpret_cast<const float*>(smem + BV_STG + (0 * 4 + w * 2) * VIMG9);
				const float* s1p = reinterpret_cast<const float*>(smem + BV_STG + (1 * 4 + w * 2) * VIMG9);
				for (int r = r8; r < LG; r += 16) {
					float M = -1.0e30f, L_ = 0.f;
					float4 oA, oB;
					if (has0 && has1) {
						const float m0 = s0p[r * 68 + 64], l0 = s0p[r * 68 + 65];
						const float m1 = s1p[r * 68 + 64], l1 = s1p[r * 68 + 65];
						M = fmaxf(m0, m1);
						const float c0 = exp2f(m0 - M), c1 = exp2f(m1 - M);
						L_ = l0 * c0 + l1 * c1;
						const float4 a0 = *reinterpret_cast<const float4*>(s0p + r * 68 + d0);
						const float4 b0 = *reinterpret_cast<const float4*>(s0p + r * 68 + d0 + 4);
						const float4 a1 = *reinterpret_cast<const float4*>(s1p + r * 68 + d0);
						const float4 b1 = *reinterpret_cast<const float4*>(s1p + r * 68 + d0 + 4);
						oA = make_float4(a0.x * c0 + a1.x * c1, a0.y * c0 + a1.y * c1, a0.z * c0 + a1.z * c1, a0.w * c0 + a1.w * c1);
						oB = make_float4(b0.x * c0 + b1.x * c1, b0.y * c0 + b1.y * c1, b0.z * c0 + b1.z * c1, b0.w * c0 + b1.w * c1);
					} else if (has0) {
						M = s0p[r * 68 + 64]; L_ = s0p[r * 68 + 65];
						oA = *reinterpret_cast<const float4*>(s0p + r * 68 + d0);
						oB = *reinterpret_cast<const float4*>(s0p + r * 68 + d0 + 4);
					} else if (has1) {
						M = s1p[r * 68 + 64]; L_ = s1p[r * 68 + 65];
						oA = *reinterpret_cast<const float4*>(s1p + r * 68 + d0);
						oB = *reinterpret_cast<const float4*>(s1p + r * 68 + d0 + 4);
					} else {
						oA = make_float4(0.f, 0.f, 0.f, 0.f);
						oB = make_float4(0.f, 0.f, 0.f, 0.f);
					}
					uint4 pk8;
					*reinterpret_cast<__nv_bfloat162*>(&pk8.x) = __floats2bfloat162_rn(oA.x, oA.y);
					*reinterpret_cast<__nv_bfloat162*>(&pk8.y) = __floats2bfloat162_rn(oA.z, oA.w);
					*reinterpret_cast<__nv_bfloat162*>(&pk8.z) = __floats2bfloat162_rn(oB.x, oB.y);
					*reinterpret_cast<__nv_bfloat162*>(&pk8.w) = __floats2bfloat162_rn(oB.z, oB.w);
					*reinterpret_cast<uint4*>(gdst + (long)r * 64 + d0) = pk8;
					if constexpr (B1_FOLD) {
						if (l8 == 0) reinterpret_cast<float2*>(ws_m)[rbase + r] = make_float2(M, L_);
					} else {
						if (l8 == 0) { ws_m[rbase + r] = M; ws_l[rbase + r] = L_; }
					}
				}
			}
			if (p + 1 < np) {
				__syncthreads();
				init_vimgs();
			}
		}
	}
	asm volatile("bar.sync %0, 128;" :: "r"(4 + w) : "memory");
	if (t128 == 0) {
		if constexpr (B1_FOLD) {
			if (np > 0) {
				const int ab = (int)pb[0];
				const int cf = cof(VV(ab) + bw), cl = cof(VV(ab + 1) - 1);
				const unsigned inc = (c == cl) ? (unsigned)(256 - (cl - cf + 1) + 1) : 1u;
				asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(tickets + ab * 2 + w), "r"(inc) : "memory");
			}
		} else {
			asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll 1
			for (int p = 0; p < np; p++) {
				const int ab = (int)pb[p];
				const int cf = cof(VV(ab) + bw), cl = cof(VV(ab + 1) - 1);
				const unsigned inc = (c == cl) ? (unsigned)(256 - (cl - cf + 1) + 1) : 1u;
				asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(tickets + ab * 2 + w), "r"(inc) : "memory");
			}
		}
	}
	const float vsc = v_scale[0];
#pragma unroll 1
	for (int p = 0; p < np; p++) {
		const int fb = (int)pb[p];
		const int cf = cof(VV(fb) + bw), cl = cof(VV(fb + 1) - 1);
		const int nb = cl - cf + 1, j = c - cf;
		const int jlo = nb >= 3 ? 1 : 0, jhi = nb >= 3 ? nb - 2 : nb - 1;
		if (j < jlo || j > jhi) continue;
		if constexpr (B1_FOLD) {
			bv_wg_fold(tickets + fb * 2 + w, ws_acc, ws_m, qkv, qkv_stride, (16 + 2 * 2) * 64, out, vsc, eps,
								 fb, w, j - jlo, jhi - jlo + 1, nb, ((long)(cf + fb) * 2 + w) * LG, L, t128, ring);
		} else {
			eng_bal_fold(tickets + fb * 2 + w, ws_acc, ws_m, ws_l, qkv, qkv_stride, (16 + 2 * 2) * 64, out, vsc, eps, fb, w, j - jlo, jhi - jlo + 1,
									 nb, ((long)(cf + fb) * 2 + w) * LG, L, t128);
		}
	}
}
void bvx(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor lens, torch::Tensor cache_loc,
				 torch::Tensor k_scale, torch::Tensor v_scale, double smqk, double rcp_k, double rcp_v, double eps, int64_t B, int64_t L,
				 int64_t G, int64_t bw, int64_t window, int64_t inv_freq_ptr, torch::Tensor ws_acc, torch::Tensor ws_m, torch::Tensor ws_l,
				 torch::Tensor tickets, torch::Tensor out, int64_t dbg) {
	const int smem = BV_STG + BV_IMG + (int)sizeof(BVSmT) + ((18 * (int)B + 8 + 15) & ~15);
	TORCH_CHECK(smem <= 232448, "bvx: B too large for smem");
	auto stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)G, 1, 1);
	cfg.blockDim = dim3(256, 1, 1);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = stream;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeCooperative;
	attr[0].val.cooperative = 1;
	const bool pdl_ = (dbg == 1);
	if (pdl_) dbg = 0;
	cudaLaunchAttribute attr2[2];
	attr2[0] = attr[0];
	attr2[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr2[1].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = pdl_ ? attr2 : attr;
	cfg.numAttrs = (V_NOCOOP ? 0 : 1) + (pdl_ ? 1 : 0);
	const float* inv_f = reinterpret_cast<const float*>(inv_freq_ptr);
	static int set0 = 0;
	if (smem > set0) { cudaFuncSetAttribute(bvx_kernel<true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set0 = smem; }
	cudaError_t e = cudaLaunchKernelEx(&cfg, bvx_kernel<true, false, false>, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int)qkv.stride(0),
			reinterpret_cast<unsigned char*>(kc.data_ptr()), reinterpret_cast<unsigned char*>(vc.data_ptr()), pt.data_ptr<int>(), (int)pt.stride(0),
			lens.data_ptr<int>(), reinterpret_cast<const long long*>(cache_loc.data_ptr()), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
			(float)smqk, (float)rcp_k, (float)rcp_v, (float)eps, (int)B, (int)L, (int)bw, 0, (const float*)nullptr,
			reinterpret_cast<float*>(ws_acc.data_ptr()), ws_m.data_ptr<float>(), ws_l.data_ptr<float>(), tickets.data_ptr<int>(),
			reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), reinterpret_cast<unsigned long long*>(dbg));
	TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
''',
])
_LNB_SRC = "".join([
r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace lnb {
constexpr int H = 8192, NT = 128, CS = 8, NW = NT / 32;
struct Params {
	const __nv_bfloat16* branch; const float* stream; __nv_bfloat16* out; float* new_stream; float* router;
	const __nv_bfloat16* post_w; const __nv_bfloat16* pre_w; const float* alpha; const float* beta;
	float post_eps, pre_eps;
	int T;
	float* rstd_out; const float* s1; const __nv_bfloat16* o1; const float* a1; const float* b1; const float* rstd1;
};
__device__ __forceinline__ float2 bf2f(unsigned u) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u)); }
__device__ __forceinline__ unsigned f2bf(float2 v) { __nv_bfloat162 b = __float22bfloat162_rn(v); return *reinterpret_cast<unsigned*>(&b); }
__device__ __forceinline__ float2 rbf(float2 v) { return bf2f(f2bf(v)); }
__device__ __forceinline__ float wsum32(float v) {
#pragma unroll
	for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
	return v;
}
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
template <int N>
__device__ __forceinline__ float bfly_sum(const float* s) {
	static_assert(N == 4 || N == 8 || N == 16 || N == 32, "bfly_sum: N in 4 / 8 / 16 / 32");
	constexpr int LOG2N = N == 4 ? 2 : N == 8 ? 3 : N == 16 ? 4 : 5;
	float a[N];
#pragma unroll
	for (int i = 0; i < N; i += 4) {
		const float4 f = *reinterpret_cast<const float4*>(s + i);
		a[i] = f.x; a[i + 1] = f.y; a[i + 2] = f.z; a[i + 3] = f.w;
	}
#pragma unroll
	for (int k = 0; k < LOG2N; ++k) {
#pragma unroll
		for (int l = 0; l < (N >> (k + 1)); ++l) a[l] = a[l] + a[l + (N >> (k + 1))];
	}
	return a[0];
}
struct Red {
	float warp_sums[4][NW];
	alignas(16) float partials[CS][4];
	alignas(8) unsigned long long barrier;
};
template <bool kInputScale, bool kPostW, bool kRouter, bool kSplit>
__global__ void __launch_bounds__(NT) lnb_kernel(const __grid_constant__ Params p) {
	unsigned rank;
	asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
	const int row = (int)blockIdx.x / CS;
	const size_t base = (size_t)row * H;
	const int idx = (int)rank * NT + (int)threadIdx.x;
	__shared__ Red red;
	if (threadIdx.x == 0) {
		const unsigned b = smem_u32(&red.barrier);
		asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"((CS - 1) * 16) : "memory");
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	if (p.T <= 8) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	uint4 pw = make_uint4(0u, 0u, 0u, 0u);
	if (kPostW) pw = __ldg(reinterpret_cast<const uint4*>(p.post_w) + idx);
	const uint4 qw = __ldg(reinterpret_cast<const uint4*>(p.pre_w) + idx);
	const float4 s0 = __ldcg(reinterpret_cast<const float4*>(p.stream + base) + 2 * idx);
	const float4 s1 = __ldcg(reinterpret_cast<const float4*>(p.stream + base) + 2 * idx + 1);
	const float4 a0 = __ldg(reinterpret_cast<const float4*>(p.alpha) + 2 * idx);
	const float4 a1 = __ldg(reinterpret_cast<const float4*>(p.alpha) + 2 * idx + 1);
	const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta) + 2 * idx);
	const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta) + 2 * idx + 1);
	const float2 sv[4] = {make_float2(s0.x, s0.y), make_float2(s0.z, s0.w), make_float2(s1.x, s1.y), make_float2(s1.z, s1.w)};
	const float2 av[4] = {make_float2(a0.x, a0.y), make_float2(a0.z, a0.w), make_float2(a1.x, a1.y), make_float2(a1.z, a1.w)};
	const float2 bv[4] = {make_float2(b0.x, b0.y), make_float2(b0.z, b0.w), make_float2(b1.x, b1.y), make_float2(b1.z, b1.w)};
	const unsigned pwv[4] = {pw.x, pw.y, pw.z, pw.w};
	float2 res[4];
	float residual_sum = 0.f;
#pragma unroll
	for (int q = 0; q < 4; ++q) {
		res[q] = make_float2(av[q].x * sv[q].x, av[q].y * sv[q].y);
		residual_sum = fmaf(res[q].x, res[q].x, residual_sum);
		residual_sum = fmaf(res[q].y, res[q].y, residual_sum);
	}
	{
		const unsigned h = __float_as_uint(residual_sum) ^ qw.x ^ qw.w ^ pw.x ^ __float_as_uint(b0.x) ^ __float_as_uint(b1.w);
		if (h != 0x7f7f7f7fu || p.pre_eps >= 0.f) asm volatile("griddepcontrol.wait;" ::: "memory");
	}
	const uint4 bw = __ldcg(reinterpret_cast<const uint4*>(p.branch + base) + idx);
	const unsigned bwv[4] = {bw.x, bw.y, bw.z, bw.w};
	float2 val[4], pwf[4];
	float branch_sum = 0.f, cross_sum = 0.f, sb_sum = 0.f;
#pragma unroll
	for (int q = 0; q < 4; ++q) {
		float2 v = bf2f(bwv[q]);
		pwf[q] = kPostW ? bf2f(pwv[q]) : make_float2(1.f, 1.f);
		if (kInputScale && kPostW) {
			v.x *= pwf[q].x;
			v.y *= pwf[q].y;
			v = rbf(v);
		}
		float2 mv = v;
		if (!kInputScale && kPostW) { mv.x *= pwf[q].x; mv.y *= pwf[q].y; }
		const float2 sb = make_float2(bv[q].x * mv.x, bv[q].y * mv.y);
		val[q] = v;
		branch_sum = fmaf(v.x, v.x, branch_sum);
		branch_sum = fmaf(v.y, v.y, branch_sum);
		cross_sum = fmaf(res[q].x, sb.x, cross_sum);
		cross_sum = fmaf(res[q].y, sb.y, cross_sum);
		sb_sum = fmaf(sb.x, sb.x, sb_sum);
		sb_sum = fmaf(sb.y, sb.y, sb_sum);
	}
	if (p.T > 8) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	float v0 = branch_sum, v1 = residual_sum, v2 = cross_sum, v3 = sb_sum;
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	v0 = wsum32(v0); v1 = wsum32(v1); v2 = wsum32(v2); v3 = wsum32(v3);
	if (lane == 0) {
		red.warp_sums[0][warp] = v0; red.warp_sums[1][warp] = v1; red.warp_sums[2][warp] = v2; red.warp_sums[3][warp] = v3;
	}
	__syncthreads();
	static_assert(NW == 4, "lnb CTA level: 4 warps");
	v0 = bfly_sum<NW>(red.warp_sums[0]);
	v1 = bfly_sum<NW>(red.warp_sums[1]);
	v2 = bfly_sum<NW>(red.warp_sums[2]);
	v3 = bfly_sum<NW>(red.warp_sums[3]);
	asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
	if ((int)threadIdx.x < CS && threadIdx.x != rank) {
		unsigned rd, rb;
		const unsigned dst = smem_u32(&red.partials[rank][0]), bar = smem_u32(&red.barrier);
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(dst), "r"(threadIdx.x));
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(threadIdx.x));
		asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
								 :: "r"(rd), "f"(v0), "f"(v1), "f"(v2), "f"(v3), "r"(rb) : "memory");
	}
	{
		const unsigned b = smem_u32(&red.barrier);
		unsigned ready = 0;
		while (!ready) {
			asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\t"
									 "selp.b32 %0, 1, 0, p;\n\t}" : "=r"(ready) : "r"(b) : "memory");
		}
	}
	static_assert(CS == 8, "lnb cluster level: 8 CTAs");
	{
		const float4* pp = reinterpret_cast<const float4*>(red.partials);
		const int rk = (int)rank, s = (int)threadIdx.x & 3;
		auto ld = [&](int q) { return q == rk ? make_float4(0.f, 0.f, 0.f, 0.f) : pp[q]; };
		auto add4 = [](float4 x, float4 y) { return make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w); };
		float4 h = add4(ld(s), ld(s + 4));
		h.x += __shfl_xor_sync(0xffffffffu, h.x, 2, 4); h.y += __shfl_xor_sync(0xffffffffu, h.y, 2, 4);
		h.z += __shfl_xor_sync(0xffffffffu, h.z, 2, 4); h.w += __shfl_xor_sync(0xffffffffu, h.w, 2, 4);
		v0 += h.x + __shfl_xor_sync(0xffffffffu, h.x, 1, 4);
		v1 += h.y + __shfl_xor_sync(0xffffffffu, h.y, 1, 4);
		v2 += h.z + __shfl_xor_sync(0xffffffffu, h.z, 1, 4);
		v3 += h.w + __shfl_xor_sync(0xffffffffu, h.w, 1, 4);
	}
	constexpr float kInv = 1.0f / static_cast<float>(H);
	const float post_rstd = rsqrtf(v0 * kInv + p.post_eps);
	const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, v3, 2.0f * v2), v1);
	const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * kInv + p.pre_eps);
	const unsigned qwv[4] = {qw.x, qw.y, qw.z, qw.w};
	unsigned ov[4];
	float2 ns[4], rt[4];
#pragma unroll
	for (int q = 0; q < 4; ++q) {
		float2 nb = val[q];
		nb.x *= post_rstd;
		nb.y *= post_rstd;
		if (!kInputScale && kPostW) { nb.x *= pwf[q].x; nb.y *= pwf[q].y; }
		nb = rbf(nb);
		const float2 up = make_float2(fmaf(bv[q].x, nb.x, res[q].x), fmaf(bv[q].y, nb.y, res[q].y));
		ns[q] = up;
		float2 nz = make_float2(up.x * pre_rstd, up.y * pre_rstd);
		const float2 wf = bf2f(qwv[q]);
		nz.x *= wf.x;
		nz.y *= wf.y;
		ov[q] = f2bf(nz);
		rt[q] = nz;
	}
	reinterpret_cast<uint4*>(p.out + base)[idx] = make_uint4(ov[0], ov[1], ov[2], ov[3]);
	reinterpret_cast<float4*>(p.new_stream + base)[2 * idx] = make_float4(ns[0].x, ns[0].y, ns[1].x, ns[1].y);
	reinterpret_cast<float4*>(p.new_stream + base)[2 * idx + 1] = make_float4(ns[2].x, ns[2].y, ns[3].x, ns[3].y);
	if (kRouter && !kSplit) {
		reinterpret_cast<float4*>(p.router + base)[2 * idx] = make_float4(rt[0].x, rt[0].y, rt[1].x, rt[1].y);
		reinterpret_cast<float4*>(p.router + base)[2 * idx + 1] = make_float4(rt[2].x, rt[2].y, rt[3].x, rt[3].y);
	}
	if (kRouter && kSplit) {
		unsigned hv[4], lv[4];
#pragma unroll
		for (int q = 0; q < 4; ++q) {
			hv[q] = f2bf(rt[q]);
			const float2 hf = bf2f(hv[q]);
			lv[q] = f2bf(make_float2(rt[q].x - hf.x, rt[q].y - hf.y));
		}
		__nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(p.router);
		reinterpret_cast<uint4*>(sp + base)[idx] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
		reinterpret_cast<uint4*>(sp + (size_t)(p.T + row) * H)[idx] = make_uint4(lv[0], lv[1], lv[2], lv[3]);
	}
}
template <int NT1, int MIN_BLOCKS, bool kPrefetchW, bool kPreloadStream, bool kInputScale, bool kPostW, bool kRouter, int kA2>
__device__ __forceinline__ void lnb1_body(const Params& p) {
	static_assert(kA2 != 1 || (kPreloadStream && !kInputScale && !kPostW && !kRouter), "a2: x-only b1 config");
	static_assert(kA2 != 2 || (!kPrefetchW && !kPreloadStream && kInputScale && kPostW && !kRouter), "a2: recompute b2 config");
	static_assert(!(kInputScale && kPreloadStream), "A.4: never preload stream on ffn_boundary");
	constexpr int kPacks = H / (NT1 * 8);
	constexpr int NW1 = NT1 / 32;
	const int tid = (int)threadIdx.x;
	const int lane = tid & 31, warp = tid >> 5;
	const size_t base = (size_t)blockIdx.x * H;
	__shared__ float smem[2 * NW1];
	uint4 pw[(kPostW && (kPrefetchW || kInputScale)) ? kPacks : 1];
	uint4 qw[kPrefetchW ? kPacks : 1];
	float2 av[kPrefetchW ? kPacks : 1][4];
	float2 bv[kPrefetchW ? kPacks : 1][4];
	float2 sv[(kPrefetchW || kPreloadStream) ? kPacks : 1][4];
	unsigned h = 0u;
#pragma unroll
	for (int k = 0; k < kPacks; ++k) {
		const int idx = tid + k * NT1;
		if constexpr (kPostW && (kPrefetchW || kInputScale)) {
			pw[k] = __ldg(reinterpret_cast<const uint4*>(p.post_w) + idx);
			h ^= pw[k].x ^ pw[k].w;
		}
		if constexpr (kPrefetchW) {
			qw[k] = __ldg(reinterpret_cast<const uint4*>(p.pre_w) + idx);
''',
_MOEX_B37,
r'''			av[k][0] = make_float2(a0.x, a0.y);
			av[k][1] = make_float2(a0.z, a0.w);
			av[k][2] = make_float2(a1.x, a1.y);
			av[k][3] = make_float2(a1.z, a1.w);
			bv[k][0] = make_float2(b0.x, b0.y);
			bv[k][1] = make_float2(b0.z, b0.w);
			bv[k][2] = make_float2(b1.x, b1.y);
			bv[k][3] = make_float2(b1.z, b1.w);
			h ^= __float_as_uint(a0.x) ^ __float_as_uint(a1.w) ^ qw[k].x ^ qw[k].w ^ __float_as_uint(b0.x) ^ __float_as_uint(b1.w);
		}
		if constexpr (kPreloadStream) {
			float4 s0, s1;
			const float* sp0 = p.stream + base + (size_t)(8 * idx);
			const float* sp1 = sp0 + 4;
			asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
									 : "=f"(s0.x), "=f"(s0.y), "=f"(s0.z), "=f"(s0.w) : "l"(sp0));
			asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
									 : "=f"(s1.x), "=f"(s1.y), "=f"(s1.z), "=f"(s1.w) : "l"(sp1));
			sv[k][0] = make_float2(s0.x, s0.y);
			sv[k][1] = make_float2(s0.z, s0.w);
			sv[k][2] = make_float2(s1.x, s1.y);
			sv[k][3] = make_float2(s1.z, s1.w);
			h ^= __float_as_uint(s0.x) ^ __float_as_uint(s1.w);
		}
	}
	size_t post_off = base;
	if (h != 0x7f7f7f7fu || p.pre_eps >= 0.f) {
		asm volatile("griddepcontrol.wait;" : "+l"(post_off) :: "memory");
	}
	uint4 bvals[kPacks];
	float sum_sq = 0.f;
#pragma unroll
	for (int k = 0; k < kPacks; ++k) {
		const int idx = tid + k * NT1;
		uint4 bw;
		const __nv_bfloat16* bp = p.branch + post_off + (size_t)(8 * idx);
		asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
								 : "=r"(bw.x), "=r"(bw.y), "=r"(bw.z), "=r"(bw.w) : "l"(bp) : "memory");
''',
_MOEX_T24.substitute(V0=r'''		if constexpr (!kPreloadStream && kPrefetchW) {
''', V1=r'''			sv[k][0] = make_float2(s0.x, s0.y);
			sv[k][1] = make_float2(s0.z, s0.w);
			sv[k][2] = make_float2(s1.x, s1.y);
			sv[k][3] = make_float2(s1.z, s1.w);
'''),
r'''		const unsigned bwv[4] = {bw.x, bw.y, bw.z, bw.w};
		if constexpr (kInputScale && kPostW) {
			const unsigned pwv[4] = {pw[k].x, pw[k].y, pw[k].z, pw[k].w};
			unsigned bqv[4];
#pragma unroll
			for (int q = 0; q < 4; ++q) {
				float2 v = bf2f(bwv[q]);
				const float2 pwf = bf2f(pwv[q]);
				v.x *= pwf.x;
				v.y *= pwf.y;
				bqv[q] = f2bf(v);
				v = bf2f(bqv[q]);
				sum_sq = fmaf(v.x, v.x, sum_sq);
				sum_sq = fmaf(v.y, v.y, sum_sq);
			}
			bvals[k] = make_uint4(bqv[0], bqv[1], bqv[2], bqv[3]);
		} else {
			bvals[k] = bw;
#pragma unroll
			for (int q = 0; q < 4; ++q) {
				const float2 v = bf2f(bwv[q]);
				sum_sq = fmaf(v.x, v.x, sum_sq);
				sum_sq = fmaf(v.y, v.y, sum_sq);
			}
		}
	}
	sum_sq = wsum32(sum_sq);
	if (lane == 0) smem[warp] = sum_sq;
	__syncthreads();
	sum_sq = wsum32(lane < NW1 ? smem[lane] : 0.f);
	const float post_rstd = rsqrtf(sum_sq / static_cast<float>(H) + p.post_eps);
	if constexpr (kA2 == 1) {
		if (tid == 0) p.rstd_out[blockIdx.x] = post_rstd;
	}
	float2 ups[kPacks][4];
	float pre_sum_sq = 0.f;
#pragma unroll
	for (int k = 0; k < kPacks; ++k) {
		const int idx = tid + k * NT1;
		const unsigned bqv[4] = {bvals[k].x, bvals[k].y, bvals[k].z, bvals[k].w};
		float2 skv[4];
		if constexpr (kPrefetchW || kPreloadStream) {
#pragma unroll
			for (int q = 0; q < 4; ++q) skv[q] = sv[k][q];
		} else if constexpr (kA2 == 2) {
			float4 s0, s1;
			const float* sp0 = p.s1 + post_off + (size_t)(8 * idx);
			const float* sp1 = sp0 + 4;
			asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
									 : "=f"(s0.x), "=f"(s0.y), "=f"(s0.z), "=f"(s0.w) : "l"(sp0) : "memory");
			asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
									 : "=f"(s1.x), "=f"(s1.y), "=f"(s1.z), "=f"(s1.w) : "l"(sp1) : "memory");
			uint4 ow;
			const __nv_bfloat16* op0 = p.o1 + post_off + (size_t)(8 * idx);
			asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
									 : "=r"(ow.x), "=r"(ow.y), "=r"(ow.z), "=r"(ow.w) : "l"(op0) : "memory");
			const float4 x0 = __ldg(reinterpret_cast<const float4*>(p.a1) + 2 * idx);
			const float4 x1 = __ldg(reinterpret_cast<const float4*>(p.a1) + 2 * idx + 1);
			const float4 y0 = __ldg(reinterpret_cast<const float4*>(p.b1) + 2 * idx);
			const float4 y1 = __ldg(reinterpret_cast<const float4*>(p.b1) + 2 * idx + 1);
			const float r1 = p.rstd1[blockIdx.x];
			const float2 sx[4] = {make_float2(s0.x, s0.y), make_float2(s0.z, s0.w), make_float2(s1.x, s1.y), make_float2(s1.z, s1.w)};
			const float2 ax[4] = {make_float2(x0.x, x0.y), make_float2(x0.z, x0.w), make_float2(x1.x, x1.y), make_float2(x1.z, x1.w)};
			const float2 bx[4] = {make_float2(y0.x, y0.y), make_float2(y0.z, y0.w), make_float2(y1.x, y1.y), make_float2(y1.z, y1.w)};
			const unsigned owv[4] = {ow.x, ow.y, ow.z, ow.w};
#pragma unroll
			for (int q = 0; q < 4; ++q) {
				float2 nb1 = bf2f(owv[q]);
				nb1.x = __fmul_rn(nb1.x, r1);
				nb1.y = __fmul_rn(nb1.y, r1);
				nb1 = rbf(nb1);
				skv[q] = make_float2(__fmaf_rn(ax[q].x, sx[q].x, __fmul_rn(bx[q].x, nb1.x)),
														 __fmaf_rn(ax[q].y, sx[q].y, __fmul_rn(bx[q].y, nb1.y)));
			}
''',
_MOEX_T24.substitute(V0=r'''		} else {
''', V1=r'''			skv[0] = make_float2(s0.x, s0.y);
			skv[1] = make_float2(s0.z, s0.w);
			skv[2] = make_float2(s1.x, s1.y);
			skv[3] = make_float2(s1.z, s1.w);
'''),
r'''		float2 akv[4], bkv[4];
		if constexpr (kPrefetchW) {
#pragma unroll
			for (int q = 0; q < 4; ++q) {
				akv[q] = av[k][q];
				bkv[q] = bv[k][q];
			}
		} else {
''',
_MOEX_B37,
r'''			akv[0] = make_float2(a0.x, a0.y);
			akv[1] = make_float2(a0.z, a0.w);
			akv[2] = make_float2(a1.x, a1.y);
			akv[3] = make_float2(a1.z, a1.w);
			bkv[0] = make_float2(b0.x, b0.y);
			bkv[1] = make_float2(b0.z, b0.w);
			bkv[2] = make_float2(b1.x, b1.y);
			bkv[3] = make_float2(b1.z, b1.w);
		}
		uint4 pwk;
		if constexpr (!kInputScale && kPostW && !kPrefetchW) {
			pwk = __ldg(reinterpret_cast<const uint4*>(p.post_w) + idx);
		}
		float2 ns[4];
#pragma unroll
		for (int q = 0; q < 4; ++q) {
			float2 nb = bf2f(bqv[q]);
			nb.x *= post_rstd;
			nb.y *= post_rstd;
			if constexpr (!kInputScale && kPostW) {
				unsigned pwq;
				if constexpr (kPrefetchW) {
					pwq = (q == 0 ? pw[k].x : (q == 1 ? pw[k].y : (q == 2 ? pw[k].z : pw[k].w)));
				} else {
					pwq = (q == 0 ? pwk.x : (q == 1 ? pwk.y : (q == 2 ? pwk.z : pwk.w)));
				}
				const float2 pwf = bf2f(pwq);
				nb.x *= pwf.x;
				nb.y *= pwf.y;
			}
			nb = rbf(nb);
			const float2 up = make_float2(
					akv[q].x * skv[q].x + bkv[q].x * nb.x,
					akv[q].y * skv[q].y + bkv[q].y * nb.y);
			ns[q] = up;
			ups[k][q] = up;
			pre_sum_sq = fmaf(up.x, up.x, pre_sum_sq);
			pre_sum_sq = fmaf(up.y, up.y, pre_sum_sq);
		}
		if constexpr (kA2 != 1) {
			reinterpret_cast<float4*>(p.new_stream + base)[2 * idx] = make_float4(ns[0].x, ns[0].y, ns[1].x, ns[1].y);
			reinterpret_cast<float4*>(p.new_stream + base)[2 * idx + 1] = make_float4(ns[2].x, ns[2].y, ns[3].x, ns[3].y);
		}
	}
	pre_sum_sq = wsum32(pre_sum_sq);
	if (lane == 0) smem[NW1 + warp] = pre_sum_sq;
	__syncthreads();
	pre_sum_sq = wsum32(lane < NW1 ? smem[NW1 + lane] : 0.f);
	const float pre_rstd = rsqrtf(pre_sum_sq / static_cast<float>(H) + p.pre_eps);
#pragma unroll
	for (int k = 0; k < kPacks; ++k) {
		const int idx = tid + k * NT1;
		uint4 qwk;
		if constexpr (kPrefetchW) {
			qwk = qw[k];
		} else {
			qwk = __ldg(reinterpret_cast<const uint4*>(p.pre_w) + idx);
		}
		const unsigned qwv[4] = {qwk.x, qwk.y, qwk.z, qwk.w};
		unsigned ov[4];
		float2 rt[4];
#pragma unroll
		for (int q = 0; q < 4; ++q) {
			float2 nz = make_float2(ups[k][q].x * pre_rstd, ups[k][q].y * pre_rstd);
			const float2 wf = bf2f(qwv[q]);
			nz.x *= wf.x;
			nz.y *= wf.y;
			ov[q] = f2bf(nz);
			rt[q] = nz;
		}
		reinterpret_cast<uint4*>(p.out + base)[idx] = make_uint4(ov[0], ov[1], ov[2], ov[3]);
		if constexpr (kRouter) {
			reinterpret_cast<float4*>(p.router + base)[2 * idx] = make_float4(rt[0].x, rt[0].y, rt[1].x, rt[1].y);
			reinterpret_cast<float4*>(p.router + base)[2 * idx + 1] = make_float4(rt[2].x, rt[2].y, rt[3].x, rt[3].y);
		}
	}
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
template <int NT1, int MIN_BLOCKS, bool kPrefetchW, bool kPreloadStream, bool kInputScale, bool kPostW, bool kRouter, int kA2>
__global__ void __launch_bounds__(NT1, MIN_BLOCKS) lnb1_kernel(const __grid_constant__ Params p) {
	lnb1_body<NT1, MIN_BLOCKS, kPrefetchW, kPreloadStream, kInputScale, kPostW, kRouter, kA2>(p);
}
__global__ void __maxnreg__(48) lnb1x48_kernel(const __grid_constant__ Params p) {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	lnb1_body<512, 2, false, true, false, false, false, 1>(p);
}
}
static int g_lnb_cap = 0;
void lnb_cap_next(int64_t kb) { g_lnb_cap = (int)kb; }
void lnb1x_launch(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor rstd_out, at::Tensor pre_w, at::Tensor alpha,
									at::Tensor beta, double post_eps, double pre_eps) {
	const int M = (int)branch.size(0);
	TORCH_CHECK(branch.size(1) == lnb::H && stream.size(1) == lnb::H && pre_w.numel() == lnb::H && alpha.numel() == lnb::H
							&& beta.numel() == lnb::H && rstd_out.numel() == M && rstd_out.dtype() == at::kFloat, "lnb1x: shape");
	lnb::Params p = {};
	p.branch = reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr());
	p.stream = stream.data_ptr<float>();
	p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
	p.new_stream = nullptr;
	p.router = nullptr;
	p.T = M;
	p.post_w = nullptr;
''',
_MOEX_B30,
r'''	p.rstd_out = rstd_out.data_ptr<float>();
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)M);
	cfg.blockDim = dim3(512u);
	cfg.dynamicSmemBytes = 0;
''',
_MOEX_B19,
r'''	cfg.numAttrs = 1;
	cudaError_t e = cudaLaunchKernelEx(&cfg, lnb::lnb1x48_kernel, p);
	TORCH_CHECK(e == cudaSuccess, "lnb1x launch: ", cudaGetErrorString(e));
}
void lnb1r_launch(at::Tensor branch, at::Tensor out, at::Tensor new_stream, at::Tensor post_w, at::Tensor pre_w, at::Tensor alpha,
									at::Tensor beta, double post_eps, double pre_eps, at::Tensor s1, at::Tensor o1, at::Tensor a1, at::Tensor b1,
									at::Tensor rstd1) {
	const int M = (int)branch.size(0);
	TORCH_CHECK(branch.size(1) == lnb::H && s1.size(0) == M && s1.size(1) == lnb::H && o1.size(0) == M && o1.size(1) == lnb::H
							&& post_w.numel() == lnb::H && pre_w.numel() == lnb::H && alpha.numel() == lnb::H && beta.numel() == lnb::H
							&& a1.numel() == lnb::H && b1.numel() == lnb::H && rstd1.numel() == M, "lnb1r: shape");
	lnb::Params p = {};
	p.branch = reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr());
	p.stream = nullptr;
	p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
	p.new_stream = new_stream.data_ptr<float>();
	p.router = nullptr;
	p.T = M;
	p.post_w = reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr());
''',
_MOEX_B30,
r'''	p.s1 = s1.data_ptr<float>();
	p.o1 = reinterpret_cast<const __nv_bfloat16*>(o1.data_ptr());
	p.a1 = a1.data_ptr<float>();
	p.b1 = b1.data_ptr<float>();
	p.rstd1 = rstd1.data_ptr<float>();
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)M);
	cfg.blockDim = dim3(512u);
	cfg.dynamicSmemBytes = 0;
''',
_MOEX_B19,
r'''	cfg.numAttrs = 1;
	cudaError_t e = cudaLaunchKernelEx(&cfg, lnb::lnb1_kernel<512, 2, false, false, true, true, false, 2>, p);
	TORCH_CHECK(e == cudaSuccess, "lnb1r launch: ", cudaGetErrorString(e));
}
void lnb_launch(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor new_stream, at::Tensor router,
								at::Tensor post_w, at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps, double pre_eps,
								int64_t input_scale, int64_t want_router, int64_t split) {
	const int M = (int)branch.size(0);
	TORCH_CHECK(branch.size(1) == lnb::H && stream.size(1) == lnb::H && pre_w.numel() == lnb::H && alpha.numel() == lnb::H
							&& beta.numel() == lnb::H, "lnb: shape");
	lnb::Params p;
	p.branch = reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr());
	p.stream = stream.data_ptr<float>();
	p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
	p.new_stream = new_stream.data_ptr<float>();
	p.router = want_router ? reinterpret_cast<float*>(router.data_ptr()) : nullptr;
	p.T = M;
	const bool pw = post_w.numel() == lnb::H;
	p.post_w = pw ? reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()) : nullptr;
''',
_MOEX_B30,
r'''	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)(M * lnb::CS));
	cfg.blockDim = dim3(lnb::NT);
	cfg.dynamicSmemBytes = 0;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute attr[2];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = lnb::CS;
''',
_MOEX_B25,
r'''	cudaLaunchAttribute attr3[3];
	attr3[0] = attr[0];
	attr3[1] = attr[1];
	attr3[2].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
	attr3[2].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing;
	if (M >= 2 && M <= 8 && input_scale && pw && !want_router) {  // default policy packs these clusters up to 7 CTAs / SM on idle SMs (~+1 us in half the reps)
		cfg.attrs = attr3;
		cfg.numAttrs = 3;
	}
	if (g_lnb_cap > 0 && M >= 17) {
		static int capset = 0;
		const int cb = g_lnb_cap * 1024;
		if (capset != cb) {
			cudaFuncSetAttribute(lnb::lnb_kernel<true, true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, cb);
			cudaFuncSetAttribute(lnb::lnb_kernel<false, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, cb);
			cudaFuncSetAttribute(lnb::lnb_kernel<false, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, cb);
			cudaFuncSetAttribute(lnb::lnb_kernel<false, false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, cb);
			capset = cb;
		}
		cfg.dynamicSmemBytes = cb;
	}
	g_lnb_cap = 0;
	cudaError_t e;
	TORCH_CHECK(!split || (want_router && router.scalar_type() == at::kBFloat16 && router.size(0) == 2 * M), "lnb: split");
	if (input_scale && pw && !want_router) e = cudaLaunchKernelEx(&cfg, lnb::lnb_kernel<true, true, false, false>, p);
	else if (!input_scale && !pw && want_router && split) e = cudaLaunchKernelEx(&cfg, lnb::lnb_kernel<false, false, true, true>, p);
	else if (!input_scale && !pw && want_router) e = cudaLaunchKernelEx(&cfg, lnb::lnb_kernel<false, false, true, false>, p);
	else if (!input_scale && !pw && !want_router) e = cudaLaunchKernelEx(&cfg, lnb::lnb_kernel<false, false, false, false>, p);
	else { TORCH_CHECK(false, "lnb: unsupported boundary configuration"); }
	TORCH_CHECK(e == cudaSuccess, "lnb launch: ", cudaGetErrorString(e));
}
''',
])
_LP_GXT_SRC = "".join([
r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#define MBXB_PF 1
namespace gxt {
''',
_MOEX_B3,
_MOEX_T1.substitute(V0=r'''gxt_pd_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,
			const int2* __restrict__ pt, float vdec, float oscale, int nc, int m, int n, uint32_t km, uint32_t kc) {
''', V1=r'''	asm volatile("griddepcontrol.launch_dependents;");
''', V2=r'''		if (w > R * G) return;
''', V3=r'''			asm volatile("griddepcontrol.wait;" ::: "memory");
''', V4=r'''					xv[i] = (e < nesc) ? __bfloat162float(__ldcg(xh + (size_t)tk * K + (d[i].x & 0xFFFF))) : 0.f;
''', V5=r'''			gxt_join<R * G * 32 + (EM == 2 ? 32 : 0)>();
''', V6=r'''	}
	if constexpr (MBXB_PF > 0) {
		static_assert(U + MBXB_PF <= SPW, "MBX-B: PF");
		if (lane == 0)
			asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wp + ((size_t)rt * nc + c0 + U) * (NP * 32)),
									 "r"((unsigned)(MBXB_PF * NP * 32 * 16)) : "memory");
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
	for (int u = 0; u < U; ++u) {
''', V7=r'''			xb[u][q][0] = __ldca(xp[q] + u * 8);
			xb[u][q][1] = __ldca(xp[q] + u * 8 + 1);
''', V8=r'''				xb[u][q][0] = __ldca(xp[q] + (s + U) * 8);
				xb[u][q][1] = __ldca(xp[q] + (s + U) * 8 + 1);
''', V9=r'''	gxt_join<R * G * 32 + (EM == 2 ? 32 : 0)>();
''', V10=r'''''', V11=r'''			__nv_bfloat162 lo = __floats2bfloat162_rn(v.x * oscale, v.y * oscale);
			__nv_bfloat162 hi = __floats2bfloat162_rn(v.z * oscale, v.w * oscale);
''', V12=r''''''),
r'''}
static int g_gxt_pref = -1;
void gxt_pref_next(int64_t v) { g_gxt_pref = (int)v; }
void gxt_pd_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m,
									 int64_t n, int64_t k, int64_t R, int64_t G, int64_t SPW, int64_t U, int64_t MT, int64_t EM, int64_t xsm) {
	const int nc = (int)(k / 64);
	TORCH_CHECK(R == 4 && G == 4 && SPW == 16 && U == 2 && MT == 16 && EM == 2, "gxt_pd: config");
	TORCH_CHECK(nc == G * SPW && n % (16 * R) == 0 && m >= 1 && m <= MT, "gxt_pd: shape");
	auto kfn = gxt::gxt_pd_k<4, 4, 16, 2, 16, 2>;
	const int smem = xsm > gxt::smem_bytes<4, 4, 16, 2>() ? (int)xsm : gxt::smem_bytes<4, 4, 16, 2>();
	static int set_ = 0;
	if (set_ < smem) {
		TORCH_CHECK(cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "gxt_pd smem");
		set_ = smem;
	}
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)(n / (4 * 16)));
	cfg.blockDim = dim3((unsigned)gxt::nthreads<4, 4, 2>());
	cfg.dynamicSmemBytes = smem;
''',
_MOEX_B19,
r'''	cudaLaunchAttribute attr2[2];
	attr2[0] = attr[0];
	attr2[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
	attr2[1].val.sharedMemCarveout = (unsigned)(g_gxt_pref < 0 ? 0 : g_gxt_pref);
	cfg.attrs = attr2;
	cfg.numAttrs = g_gxt_pref >= 0 ? 2 : 1;
	g_gxt_pref = -1;
	const cudaError_t e = cudaLaunchKernelEx(&cfg, kfn, (const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
																					 (__nv_bfloat16*)y.data_ptr(), (const int2*)pt.data_ptr(), (float)vdec, (float)oscale,
																					 nc, (int)m, (int)n, 0x87878787u, 0x38383838u);
	TORCH_CHECK(e == cudaSuccess, "gxt_pd launch: ", cudaGetErrorString(e));
}
''',
])
_M128W_SRC = "".join([
r'''#define PD_EM5 (EM == 5 || EM == 9)
#define PD_CAPB 2
#define PD_CAPW ((SK >= 7 && XB == 2 && PD_EM5) ? 2 : 1)
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
namespace pj {
''',
_MOEX_B10,
_MOEX_B1,
r'''				 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
''',
_MOEX_B41,
r'''DINL void tma_2d_mcast(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar, unsigned short mask) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
				 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
DINL void mbar_arrive_remote(unsigned bar_cluster) {
	asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster) : "memory");
}
DINL unsigned short lds_u16(unsigned a) {
	unsigned short v;
	asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
	return v;
}
DINL void sts_u16(unsigned a, unsigned short v) { asm volatile("st.shared.u16 [%0], %1;" :: "r"(a), "h"(v) : "memory"); }
DINL void sts128(unsigned a, uint4 v) {
	asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DINL uint64_t policy_evict_first() {
	uint64_t p;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
	return p;
}
''',
_MOEX_B7,
r'''DINL float4 ld_cluster_f4(unsigned addr) {
	float4 v;
	asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
				 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
	return v;
}
''',
_MOEX_B32,
r'''DINL unsigned atom_add_acqrel_gpu(unsigned* p, unsigned v) {
	unsigned old;
	asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
	return old;
}
''',
_MOEX_B6,
r'''DINL void bulk_reduce_add_f32(void* gdst, unsigned ssrc, unsigned bytes) {
	asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
				 :: "l"(gdst), "r"(ssrc), "r"(bytes) : "memory");
}
DINL void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DINL void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DINL void tma_reduce_add_2d(const CUtensorMap* map, int c0, int c1, unsigned src) {
	asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
				 :: "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
DINL void stsm_x4_trans(unsigned addr, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
				 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DINL void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DINL void st_relaxed_b64(void* p, unsigned long long v) {
	asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
DINL unsigned long long ld_relaxed_b64(const void* p) {
	unsigned long long v;
	asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
	return v;
}
constexpr unsigned long long XL_SENT = 0xFFFFFFFFFFFFFFFFull;
constexpr unsigned long long XL_CANON = 0x7FFF7FFF7FFF7FFFull;
template <int N> DINL void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> DINL void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }
''',
_MOEX_B4,
_MOEX_I18,
_MOEX_I16,
_MOEX_I14,
_MOEX_I12,
_MOEX_I11,
_MOEX_T9.substitute(V0=r'''DINL void wgmma_ss_n128(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
''', V1=r'''		: "l"(da), "l"(db), "r"(acc));
'''),
_MOEX_T9.substitute(V0=r'''DINL void wgmma_rs_n128(float* d, const unsigned* a, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
''', V1=r'''		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
'''),
_MOEX_T6.substitute(V0=r'''DINL void wgmma_ss_n256(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
''', V1=r'''		: "l"(da), "l"(db), "r"(acc));
'''),
_MOEX_T6.substitute(V0=r'''DINL void wgmma_rs_n256(float* d, const unsigned* a, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
''', V1=r'''		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
'''),
_MOEX_I19,
_MOEX_B22,
r'''DINL void g13_dec(unsigned la, unsigned lb, unsigned x, unsigned ea, unsigned eb, unsigned m, unsigned c, unsigned* a) {
	const unsigned ha = (((x & 0xF7F7F7F7u) | (ea & 0x08080808u)) & m) | c;
	const unsigned xr = __funnelshift_l(x, x, 4);
	const unsigned hb = (((xr & 0xF7F7F7F7u) | (eb & 0x08080808u)) & m) | c;
	a[0] = __byte_perm(la, ha, 0x5140);
	a[1] = __byte_perm(la, ha, 0x7362);
	a[2] = __byte_perm(lb, hb, 0x5140);
	a[3] = __byte_perm(lb, hb, 0x7362);
}
DINL unsigned lds32(unsigned a) {
	unsigned v;
	asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
	return v;
}
DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
''',
_MOEX_I20,
r'''DINL float4 f4scale(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
DINL unsigned pack_bf16x2(float a, float b) {
	const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
	return *reinterpret_cast<const unsigned*>(&p);
}
DINL uint4 pack_bf16x8(float4 a, float4 b) {
	return make_uint4(pack_bf16x2(a.x, a.y), pack_bf16x2(a.z, a.w), pack_bf16x2(b.x, b.y), pack_bf16x2(b.z, b.w));
}
DINL float2 unpack_bf16x2(unsigned u) {
	const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&u);
	return __bfloat1622float2(p);
}
DINL void unpack_bf16x8(uint4 u, float4& a, float4& b) {
	const float2 p0 = unpack_bf16x2(u.x), p1 = unpack_bf16x2(u.y), p2 = unpack_bf16x2(u.z), p3 = unpack_bf16x2(u.w);
	a = make_float4(p0.x, p0.y, p1.x, p1.y); b = make_float4(p2.x, p2.y, p3.x, p3.y);
}
DINL void store_bf16x8(__nv_bfloat16* p, float4 a, float4 b) {
	*reinterpret_cast<uint4*>(p) = pack_bf16x8(a, b);
}
''',
_MOEX_B18,
r'''constexpr int MAXE2 = 64;
constexpr int META_BYTES = 1024, META_SOFF = 512, META_WMASK = 800, META_MASK = 896, META_NE = 904;
constexpr int META3_BYTES = 3072, META3_ROFF = 2048, META3_NE = 2576, XC3_BYTES = 16384;
constexpr int META4_BYTES = 4096, M4_SOFF = 512, M4_GIDX = 784, M4_MASK = 952, M4_NE = 960, M4_NET = 964, M4_EDT = 1024,
			  M4_ROFF = 3072, MXV_OFF = 32768;
constexpr int META8_BYTES = 3072, M8_KOFF = 2048, XD8_OFF = 3072, XF8_OFF = 3584, KC8_OFF = 3648, NE8_OFF = 3776, XE8_OFF = 4096;
template <int BT, int S> __host__ __device__ constexpr int tpc_for() { return ((BT / 8 + S - 1) / S) * 8; }
template <int BT, int WF, int EM = 0> __host__ __device__ constexpr int xe_bytes() {
	return WF == 0 ? 0 : EM == 8 ? XE8_OFF + BT * 128 : EM >= 5 ? META_BYTES + BT * 128 + (EM == 7 ? 64 : 0) : EM == 4 ? META4_BYTES + MAXE2 * BT * 2 : EM == 3 ? META3_BYTES + XC3_BYTES : EM == 2 ? META_BYTES + MAXE2 * BT * 2
		 : EM == 1 ? MAXE2 * 8 + MAXE2 * BT * 2 + 1024 : MAXE * 8 + maxe_for<BT>() * BT * 16;
}
template <int BT, int BN, int KPS, int WF = 0, int XT = KPS> __host__ __device__ constexpr int sst_bytes() {
	return KPS * (WF == 2 ? 0 : WF == 3 ? BN * 104 : WF ? BN * 96 : BN * 128) + XT * BT * 128;
}
template <int BT, int BN, int KPS, int WF = 0, int XT = KPS, int EM = 0> __host__ __device__ constexpr int nst_for() {
	return (RING_BUDGET - xe_bytes<BT, WF, EM>()) / sst_bytes<BT, BN, KPS, WF, XT>() > MAXST
		 ? MAXST : (RING_BUDGET - xe_bytes<BT, WF, EM>()) / sst_bytes<BT, BN, KPS, WF, XT>();
}
template <int BT, int BN> __host__ __device__ constexpr int part_bytes() { return BT * (BN + PADF) * 4; }
template <int BT, int BN, int CK> __host__ __device__ constexpr int recv_bytes() {
	return 0 * CK;
}
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS, int EM = 0> __host__ __device__ constexpr int areg_bytes() {
	return nst_for<BT, BN, KPS, WF, XT, EM>() * sst_bytes<BT, BN, KPS, WF, XT>() > part_bytes<BT, BN>() + recv_bytes<BT, BN, CK>()
		 ? nst_for<BT, BN, KPS, WF, XT, EM>() * sst_bytes<BT, BN, KPS, WF, XT>() : part_bytes<BT, BN>() + recv_bytes<BT, BN, CK>();
}
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS, int EM = 0> __host__ __device__ constexpr int bar_off() {
	return areg_bytes<BT, BN, KPS, CK, WF, XT, EM>() + xe_bytes<BT, WF, EM>();
}
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS, int EM = 0> __host__ __device__ constexpr int smem_bytes() {
	return bar_off<BT, BN, KPS, CK, WF, XT, EM>() + 2 * MAXST * 8 + 48 + 1024;
}
template <int BT, int BN, int KPS, int CK, int SK, int MODE, int EPI = 0, int WF = 0, int TS = 0, int EM = 0, int XM = 1,
		  int XB = 0, int IL = 0>
__global__ void __launch_bounds__(384, 1) pj_gemm(const __grid_constant__ CUtensorMap tmx,
												  const __grid_constant__ CUtensorMap tmxe,
												  const char* __restrict__ wp,
												  void* __restrict__ outv,
												  float* __restrict__ ws,
												  unsigned* __restrict__ cnt,
												  int M, int N, int NKT, int NKX,
												  unsigned long long* __restrict__ tbuf,
												  const int* __restrict__ esc_rk, const float* __restrict__ esc_w,
												  const int* __restrict__ esc_off, float wscale, unsigned dm,
												  unsigned dc, const __nv_bfloat16* __restrict__ xg,
												  int pdlw) {
''',
_MOEX_B34,
r'''	static_assert(EM == 0 || EM >= 10 || ((WF == 1 || WF == 3) && BN == 128 && TS == 0 && EPI == 0), "EM 1/2: 12-bit BN 128, both WGs on every stage");
	static_assert(XB == 0 || (SK > 1 && EPI == 0 && BN % 8 == 0), "XB 1: bf16 partials in the global split-K exchange");
	static_assert(XB != 2 || ((EM == 5 || EM == 9) && CK == 1 && XM == 1 && BN == 128 && TS == 0), "XB 2: bf16 reduce-add epilogue on the EM 5 path");
	if constexpr ((BT == 32 && SK == 2) || SK == 7 || SK == 4) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	static_assert(PD_CAPW == 1 || (PD_CAPW == 2 && PD_CAPB > 0 && PD_EM5 && XB == 2), "[proj-def] second capture warp: XB 2, EM 5 / 9");
	static_assert(EM != 3 || ((WF == 1 || WF == 3) && BN == 128 && TS == 0 && EPI == 0 && CK == 1 && SK > 1 && XM == 1 && BT % 8 == 0),
				  "EM 3: 12-bit BN 128, global split-K, register-direct exchange");
	static_assert(IL == 0 || EM == 3, "IL: interleaved k-tiles need per-row-tile escape metadata (EM 3)");
	static_assert(EM != 4 || ((WF == 1 || WF == 3) && BN == 128 && TS == 0 && EPI == 0 && CK == 1 && SK > 1 && XM == 1 && BT % 8 == 0),
				  "EM 4: 12-bit BN 128, global split-K, register-direct exchange with escape slices");
	static_assert((EM != 10 && EM != 11 && EM != 12) || (WF == 0 && BN == 128 && TS == 0 && EPI == 0 && CK == 1 && SK > 1 && BT % 8 == 0 && IL == 0),
				  "EM 10: register-direct split-K exchange, BN 128, no escapes");
	static_assert(EM < 5 || EM >= 10 || ((WF == 1 || WF == 3) && BN == 128 && TS == 0 && EPI == 0 && CK == 1 && SK > 1 && XM == 1 && BT % 8 == 0 && IL == 0),
				  "EM 5/6: 12-bit BN 128, global split-K, tensor-core escape fix");
	constexpr int XCOL_OFF = EM == 8 ? XE8_OFF : EM >= 5 ? META_BYTES : EM == 4 ? META4_BYTES : EM == 3 ? META3_BYTES : EM == 2 ? META_BYTES : MAXE2 * 8;
	constexpr int SOFF_OFF = EM == 2 ? META_SOFF : MAXE2 * 8 + MAXE2 * BT * 2;
	static_assert(XM == 1 || (XM == 2 && CK == 1 && EPI == 0 && WF != 2 && BT % 16 == 0), "XM 2: x multicast pair along grid x");
	static_assert(EPI != 2 || (KPS == 2 && WF == 0), "router EPI 2: (hi, lo) k-tile pair per stage");
	static_assert(nst_for<BT, BN, KPS, WF, (EPI == 2 ? 1 : KPS), EM>() >= 3,
				  "ring too shallow: a stage is released only after its consumer issues the next one (deadlock at 2)");
	constexpr int XT = EPI == 2 ? 1 : KPS;
	constexpr int NST = nst_for<BT, BN, KPS, WF, XT, EM>();
	constexpr int WKT = WF == 2 ? 0 : WF == 3 ? BN * 104 : WF ? BN * 96 : BN * 128, XKT = BT * 128;
	constexpr unsigned VDZ = WF == 3 ? 0xB000u : 0xB800u;
	static_assert(WF != 2 || (BN == 64 && KPS == 1 && TS == 0 && EPI == 0),
				  "WF 2 (register-streamed 12-bit W): BN 64, alternating WGs, one k-tile per stage");
	constexpr int AREG = areg_bytes<BT, BN, KPS, CK, WF, XT, EM>();
	constexpr int WSB = KPS * WKT, SST = WSB + XT * XKT;
	constexpr int BAROFF = bar_off<BT, BN, KPS, CK, WF, XT, EM>();
	constexpr int PR = BN + PADF;
	constexpr int RW = PR / 4, QW = BN / 4;
	constexpr bool TSP = BN == 64 && TS == 1;
	constexpr int BTW = TSP ? BT / 2 : BT;
	constexpr bool ALT = BN == 64 && !TSP;
	constexpr int STEP = ALT ? 2 : 1;
''',
_MOEX_B36,
r'''	const unsigned capb = escb + 8;
	const unsigned zb = recvb + 32;
	const unsigned xfb = EM == 8 ? base + AREG + XF8_OFF : base + AREG + META_BYTES + BT * 128;
	const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
	const unsigned xpeer = XM > 1 ? (cluster_ctarank() ^ 1u) : 0u;
	const unsigned xcolb = base + AREG + XCOL_OFF;
	const int rt = blockIdx.x, tt = blockIdx.y, ks = blockIdx.z;
	const int nstg = NKT / KPS;
	const int sb = (int)(((long)nstg * ks) / S), se = (int)(((long)nstg * (ks + 1)) / S);
	const int g0 = IL ? ks : sb, gs = IL ? S : 1;
	const int KTS = IL ? (nstg - ks + S - 1) / S : se - sb;
	if (tid == 0) {
		for (int s = 0; s < NST; s++) {
			mbar_init(fullb + 8 * s, 1);
			mbar_init(emptyb + 8 * s, (NCW + (EM == 2 || (EM >= 4 && EM < 10) ? (PD_EM5 ? PD_CAPW : 1) : 0)) * XM);
		}
		mbar_init(recvb, 1);
		mbar_init(capb, EM == 3 ? 3 : PD_EM5 ? PD_CAPW : 1);
		if (WF >= 1) mbar_init(escb, 1);
		if (XB == 2) mbar_init(zb, 1);
		if (EM == 7 || EM == 8) for (int c4 = 0; c4 < 4; c4++) mbar_init(xfb + 8 * c4, 1);
''',
_MOEX_B46,
r'''	if constexpr (XM > 1) cluster_sync_all();
	__syncthreads();
	if (wg == 0) {
		reg_dec<40>();
		if (tid == 0) {
			asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmx) : "memory");
			uint64_t pol;
			if constexpr (BT == 128 && SK == 4) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
			else pol = policy_evict_first();
			const char* wsrc = wp + ((size_t)rt * NKT + (size_t)g0 * KPS) * WKT;
			const int t0 = tt * BT;
			const unsigned xr = XM > 1 ? cluster_ctarank() : 0u;
			int s = 0;
			unsigned ph = 0;
			if constexpr (EM == 8) {
				int2* KC = reinterpret_cast<int2*>(sm + AREG + KC8_OFF);
				const int* KOFF = reinterpret_cast<const int*>(sm + AREG + M8_KOFF);
				int D8 = (nstg / S) / 4;
				if (nstg / S - D8 < NST) D8 = 0;
				const int F8 = KTS - D8;
				unsigned* tk = cnt + 2048 + tile;
				const unsigned TPC8 = (unsigned)(S * D8 + S);
				const char* wsr = wp + (size_t)rt * NKT * WKT;
				unsigned tkt = 0u, tbase = 0u;
				int cpool = 0;
				bool meta = false;
				int i = 0;
				for (;; i++) {
					int g;
					if (i < F8) {
						g = sb + i;
					} else {
						if (D8 == 0) break;
						if (i == F8) { tkt = atomicAdd(tk, 1u); tbase = tkt - tkt % TPC8; }
						const unsigned loc = tkt - tbase;
						if (loc >= (unsigned)(S * D8)) break;
						const int r8 = (int)(loc % (unsigned)S), d8 = (int)(loc / (unsigned)S);
						g = (int)(((long)nstg * (r8 + 1)) / S) - D8 + d8;
						tkt = atomicAdd(tk, 1u);
					}
					if (i >= NST) mbar_wait(emptyb + 8 * s, ph ^ 1);
					int cp = 0;
					if (i >= NST) {
						if (!meta) { mbar_wait(escb, 0); meta = true; }
						cp = i <= F8 ? KOFF[(sb + i) * KPS] - KOFF[sb * KPS] : cpool;
						if (i >= F8) cpool = cp + KOFF[(g + 1) * KPS] - KOFF[g * KPS];
					}
					const unsigned st = base + s * SST, fb = fullb + 8 * s;
					KC[s] = make_int2(g, cp);
					if (MODE == 4) { mbar_arrive(fb); if (++s == NST) { s = 0; ph ^= 1; } continue; }
					mbar_expect_tx(fb, MODE == 2 ? WSB : SST);
					bulk_g2s(st, wsr + (size_t)g * KPS * WKT, WSB, fb, pol);
					if (MODE != 2) {
#pragma unroll
						for (int j = 0; j < KPS; j++) tma_2d(st + WSB + j * XKT, &tmx, ((g * KPS + j) % NKX) * 64, t0, fb);
					}
					if (++s == NST) { s = 0; ph ^= 1; }
				}
				if (i >= NST) mbar_wait(emptyb + 8 * s, ph ^ 1);
				KC[s] = make_int2(-1, 0);
				mbar_arrive(fullb + 8 * s);
			} else {
			int npre = 0;
			if (pdlw && MODE == 0 && EPI == 0) {
				npre = KTS < NST ? KTS : NST;
				{ constexpr int G1C = (BT == 32 && SK == 2) ? 2 : PJ_FW; if (npre > G1C) npre = G1C; }
				for (int i = 0; i < npre; i++) {
					const unsigned st = base + i * SST, fb = fullb + 8 * i;
					mbar_expect_tx(fb, SST);
					if (WSB) bulk_g2s(st, wsrc + (size_t)i * gs * WSB, WSB, fb, pol);
				}
				asm volatile("griddepcontrol.wait;" ::: "memory");
				for (int i = 0; i < npre; i++) {
					const unsigned st = base + i * SST, fb = fullb + 8 * i;
#pragma unroll
					for (int j = 0; j < KPS; j++) {
						if constexpr (XM > 1)
							tma_2d_mcast(st + WSB + j * XKT + xr * (BT / XM) * 128u, &tmx, (((g0 + i * gs) * KPS + j) % NKX) * 64,
										 t0 + (int)xr * (BT / XM), fb, (unsigned short)((1u << XM) - 1u));
						else
							tma_2d(st + WSB + j * XKT, &tmx, (((g0 + i * gs) * KPS + j) % NKX) * 64, t0, fb);
					}
				}
				s = npre == NST ? 0 : npre;
''',
_MOEX_B28,
r'''					bulk_g2s(st, wsrc + (size_t)i * gs * WSB, WSB, fb, pol);
					if (++s == NST) { s = 0; ph ^= 1; }
					continue;
				}
				mbar_expect_tx(fb, MODE == 2 ? WSB : SST);
				if (WSB) bulk_g2s(st, wsrc + (size_t)i * gs * WSB, WSB, fb, pol);
				if (MODE != 2) {
					if (EPI == 2) {
						tma_2d(st + WSB, &tmx, (sb + i) * 64, t0, fb);
					} else {
#pragma unroll
						for (int j = 0; j < KPS; j++) {
							if constexpr (XM > 1)
								tma_2d_mcast(st + WSB + j * XKT + xr * (BT / XM) * 128u, &tmx, (((g0 + i * gs) * KPS + j) % NKX) * 64,
											 t0 + (int)xr * (BT / XM), fb, (unsigned short)((1u << XM) - 1u));
							else
								tma_2d(st + WSB + j * XKT, &tmx, (((g0 + i * gs) * KPS + j) % NKX) * 64, t0, fb);
						}
					}
				}
				if (++s == NST) { s = 0; ph ^= 1; }
			}
			}
		}
		if (EM == 3 && (tid >> 5) >= 1) {
			constexpr int TPC = tpc_for<BT, S>(), TPL = (TPC + 31) / 32, UB = TPL > 1 ? 4 : 8;
			const int cwp = (tid >> 5) - 1;
			if (cwp == 0 && lane == 0) {
				mbar_expect_tx(escb, META3_BYTES);
				bulk_g2s(base + AREG, reinterpret_cast<const char*>(esc_rk) + (size_t)rt * META3_BYTES, META3_BYTES, escb,
						 policy_evict_first());
			}
			mbar_wait(escb, 0);
			const int ne = *reinterpret_cast<const int*>(sm + AREG + META3_NE);
			const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
			if (pdlw) asm volatile("griddepcontrol.wait;" ::: "memory");
			const unsigned short* xs = reinterpret_cast<const unsigned short*>(xg);
			const int J = BT / 8, jb = J * ks / S, je = J * (ks + 1) / S;
			const int ntok = 8 * (je - jb);
			const int tg0 = tt * BT + 8 * jb;
			for (int e0 = cwp; e0 < ne; e0 += 3 * UB) {
				unsigned short v[UB][TPL];
#pragma unroll
				for (int u = 0; u < UB; u++) {
					const int e = e0 + 3 * u;
					const int k = e < ne ? (ED[e].x & 0xFFFF) : 0;
#pragma unroll
					for (int p = 0; p < TPL; p++) {
						const int t = lane + 32 * p;
						v[u][p] = (e < ne && t < ntok && tg0 + t < M) ? __ldg(xs + (size_t)(tg0 + t) * NKX * 64 + k) : (unsigned short)0;
					}
				}
#pragma unroll
				for (int u = 0; u < UB; u++) {
					const int e = e0 + 3 * u;
					if (e < ne) {
#pragma unroll
						for (int p = 0; p < TPL; p++) {
							const int t = lane + 32 * p;
							if (t < TPC) sts_u16(xcolb + (unsigned)(e * TPC + t) * 2u, v[u][p]);
						}
					}
				}
			}
			__syncwarp();
			if (lane == 0) mbar_arrive(capb);
		} else if (EM == 8 && (tid >> 5) == 1) {
			if (lane == 0) {
				mbar_expect_tx(escb, META8_BYTES);
				bulk_g2s(base + AREG, reinterpret_cast<const char*>(esc_rk) + (size_t)rt * META8_BYTES, META8_BYTES, escb,
						 policy_evict_first());
			}
			for (int u = lane; u < BT * 8; u += 32) sts128(xcolb + (unsigned)u * 16u, make_uint4(0u, 0u, 0u, 0u));
			mbar_wait(escb, 0);
			const int2* EDT = reinterpret_cast<const int2*>(sm + AREG);
			const int* KOFF = reinterpret_cast<const int*>(sm + AREG + M8_KOFF);
			int2* XD = reinterpret_cast<int2*>(sm + AREG + XD8_OFF);
			const int2* KC = reinterpret_cast<const int2*>(sm + AREG + KC8_OFF);
			int s = 0, slot = 0;
			unsigned ph = 0;
			for (;;) {
				mbar_wait(fullb + 8 * s, ph);
				const int g = KC[s].x;
				if (g < 0) break;
				const int ea = KOFF[g * KPS], eb = KOFF[(g + 1) * KPS];
				const unsigned stp = base + s * SST;
				for (int e = ea; e < eb && slot < 64; e++) {
					const int2 d = EDT[e];
					const int k = d.x & 0xFFFF, kl = k & 63, j = (k >> 6) - g * KPS;
					const unsigned xs = stp + WSB + j * XKT + (((kl >> 3) ^ (lane & 7)) << 4) + (kl & 7) * 2;
					const unsigned xc = xcolb + (unsigned)lane * 128u + ((((unsigned)slot >> 3) ^ (unsigned)(lane & 7)) << 4) + (unsigned)(slot & 7) * 2u;
#pragma unroll
					for (int q = 0; q < BT / 32; q++) sts_u16(xc + q * 4096, lds_u16(xs + (lane + 32 * q) * 128));
					if (lane == 0) XD[slot] = d;
					slot++;
					if ((slot & 15) == 0) {
						asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
						__syncwarp();
						if (lane == 0) mbar_arrive(xfb + 8 * ((slot >> 4) - 1));
					}
				}
				__syncwarp();
				if (lane == 0) mbar_arrive(emptyb + 8 * s);
				if (++s == NST) { s = 0; ph ^= 1; }
			}
			if (lane == 0) *reinterpret_cast<int*>(sm + AREG + NE8_OFF) = slot;
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			__syncwarp();
			if (lane == 0) mbar_arrive(capb);
		} else if ((EM == 2 || (EM >= 4 && EM != 8 && EM < 10)) && (tid >> 5) == 1) {
			constexpr int MB = EM == 4 ? META4_BYTES : META_BYTES;
			if (lane == 0) {
				mbar_expect_tx(escb, MB);
				bulk_g2s(base + AREG, reinterpret_cast<const char*>(esc_rk) + (size_t)(rt * S + ks) * MB, MB, escb,
						 policy_evict_first());
			}
			if constexpr (EM >= 5) {
				for (int u = lane; u < BT * 8; u += 32) sts128(xcolb + (unsigned)u * 16u, make_uint4(0u, 0u, 0u, 0u));
			}
			if constexpr (PD_EM5 && PD_CAPW == 2 && XB == 2) asm volatile("bar.arrive 8, 64;" ::: "memory");
			mbar_wait(escb, 0);
			const unsigned long long emask = *reinterpret_cast<const unsigned long long*>(sm + AREG + (EM == 4 ? M4_MASK : META_MASK));
			const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
			const int* SOFF = reinterpret_cast<const int*>(sm + AREG + (EM == 4 ? M4_SOFF : META_SOFF));
			int s = 0;
			unsigned ph = 0;
			for (int i = 0; i < KTS; i++) {
				mbar_wait(fullb + 8 * s, ph);
				if ((emask >> i) & 1ull) {
					const unsigned stp = base + s * SST;
					if constexpr (PD_EM5 && PD_CAPB > 0) {
						const int ea = SOFF[i], eb = SOFF[i + 1];
						for (int e0 = ea + 0; e0 < eb; e0 += PD_CAPB * PD_CAPW) {
''',
_MOEX_B12,
r'''					} else
					for (int e = SOFF[i]; e < SOFF[i + 1]; e++) {
						const int k = ED[e].x & 0xFFFF, kl = k & 63, j = (k >> 6) - (sb + i) * KPS;
						const unsigned xs = stp + WSB + j * XKT + (((kl >> 3) ^ (lane & 7)) << 4) + (kl & 7) * 2;
						if constexpr (EM >= 5) {
							const unsigned xc = xcolb + (unsigned)lane * 128u + ((((unsigned)e >> 3) ^ (unsigned)(lane & 7)) << 4) + (unsigned)(e & 7) * 2u;
#pragma unroll
							for (int q = 0; q < BT / 32; q++) sts_u16(xc + q * 4096, lds_u16(xs + (lane + 32 * q) * 128));
							if constexpr (EM == 7) {
								if (((e + 1) & 15) == 0 && e < 64) {
									asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
									__syncwarp();
									if (lane == 0) mbar_arrive(xfb + 8 * (e >> 4));
								}
							}
						} else {
							const unsigned xc = xcolb + (unsigned)(e * BT + lane) * 2u;
#pragma unroll
							for (int q = 0; q < BT / 32; q++) sts_u16(xc + q * 64, lds_u16(xs + (lane + 32 * q) * 128));
						}
					}
				}
				__syncwarp();
				if (lane == 0) {
					mbar_arrive(emptyb + 8 * s);
					if constexpr (XM > 1) mbar_arrive_remote(mapa_u32(emptyb + 8 * s, xpeer));
				}
				if (++s == NST) { s = 0; ph ^= 1; }
			}
			if constexpr (EM >= 5) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			__syncwarp();
			if (lane == 0) mbar_arrive(capb);
		} else if (EM == 1 && (tid >> 5) == 1) {
			const int* eo = esc_off + (size_t)rt * (nstg + 1);
			const int e0 = eo[sb], ne = eo[se] - e0;
			int2* ED = reinterpret_cast<int2*>(sm + AREG);
			int* SOFF = reinterpret_cast<int*>(sm + AREG + MAXE2 * 8 + MAXE2 * BT * 2);
			for (int u = lane; u < ne; u += 32) ED[u] = make_int2(esc_rk[e0 + u], __float_as_int(esc_w[e0 + u]));
			for (int u = lane; u <= KTS; u += 32) SOFF[u] = eo[sb + u] - e0;
			__syncwarp();
			if (lane == 0) mbar_arrive(escb);
''',
_MOEX_T23.substitute(V0=r'''		} else if (WF >= 1 && (tid >> 5) == 1) {
'''),
r'''		if (XB == 2 && tid >= 64) {
			constexpr int JJ = BT / 8;
			const int jb = JJ * ks / S, je = JJ * (ks + 1) / S;
			const int rows = max(0, min(8 * je, M - tt * BT) - 8 * jb);
			for (int u = tid - 64; u < rows * (BN / 8); u += 64)
				*reinterpret_cast<uint4*>(out + (size_t)(tt * BT + 8 * jb + u / (BN / 8)) * N + rt * BN + 8 * (u % (BN / 8))) =
					make_uint4(0u, 0u, 0u, 0u);
			named_bar_sync(4, 64);
			if (tid == 64) {
				const unsigned old = atom_add_release_gpu(cnt + tile, 1u);
				const unsigned want = old - old % (unsigned)S + (unsigned)S;
				while ((int)(ld_acquire_gpu(cnt + tile) - want) < 0) __nanosleep(500);
				mbar_arrive(zb);
			}
			if constexpr (PD_EM5 && PD_CAPW == 2 && XB == 2) {
				if ((tid >> 5) == 3) {
					mbar_wait(escb, 0);
					const unsigned long long emask = *reinterpret_cast<const unsigned long long*>(sm + AREG + META_MASK);
					const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
					const int* SOFF = reinterpret_cast<const int*>(sm + AREG + META_SOFF);
					named_bar_sync(8, 64);
					int s = 0;
					unsigned ph = 0;
					for (int i = 0; i < KTS; i++) {
						mbar_wait(fullb + 8 * s, ph);
						if ((emask >> i) & 1ull) {
							const unsigned stp = base + s * SST;
						const int ea = SOFF[i], eb = SOFF[i + 1];
						for (int e0 = ea + 1; e0 < eb; e0 += PD_CAPB * PD_CAPW) {
''',
_MOEX_B12,
r'''						}
						__syncwarp();
						if (lane == 0) mbar_arrive(emptyb + 8 * s);
						if (++s == NST) { s = 0; ph ^= 1; }
					}
					asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
					__syncwarp();
					if (lane == 0) mbar_arrive(capb);
				}
			}
		}
''',
_MOEX_T28.substitute(V0=r'''			named_bar_sync_d(2, 96);
'''),
r'''		__syncwarp();
		if (CK > 1) { cluster_sync_all(); cluster_sync_all(); }
		if constexpr (XM > 1) cluster_sync_all();
		return;
	}
	reg_inc<232>();
	const int cw = wg - 1;
	const int ctid = tid - 128;
	const int2* EDc = reinterpret_cast<const int2*>(sm + AREG);
	const int* SOFFc = reinterpret_cast<const int*>(sm + AREG + SOFF_OFF);
#define PJ_RELEASE(PS) { if ((PS) >= 0 && lane == 0) { mbar_arrive(emptyb + 8 * (PS)); \
						 if constexpr (XM > 1) mbar_arrive_remote(mapa_u32(emptyb + 8 * (PS), xpeer)); } }
	const unsigned arow = BN == 128 ? (unsigned)cw * 8192u : 0u;
	const unsigned xoffw = TSP ? (unsigned)cw * (BT / 2) * 128u : 0u;
	float acc[BTW / 2];
	int xn_ = 0;
#pragma unroll
	for (int i = 0; i < BTW / 2; i++) acc[i] = 0.f;
	if constexpr (WF == 2) {
		constexpr int PD = 6;
		const uint4* wl = reinterpret_cast<const uint4*>(wp) +
						  ((size_t)(rt * 4 + ((tid >> 5) & 3)) * NKT * 96 + lane);
		const int ktb = sb * KPS;
		const int nq = (KTS - cw + 1) / 2;
		uint4 fw[PD][3];
#pragma unroll
		for (int d = 0; d < PD; d++)
			if (d < nq) {
				const uint4* a = wl + (size_t)(ktb + cw + 2 * d) * 96;
				fw[d][0] = __ldcs(a); fw[d][1] = __ldcs(a + 32); fw[d][2] = __ldcs(a + 64);
			}
		unsigned bA[16], bB[16];
		int ps = -1;
#define PJ_LS_STAGE(Q, D, BK) \
		{ \
			const int i_ = cw + 2 * (Q); \
			const int s_ = i_ % NST; \
			g12_dec(fw[D][0].x, fw[D][0].y, fw[D][2].x, dm, dc, BK + 0); \
			g12_dec(fw[D][0].z, fw[D][0].w, fw[D][2].y, dm, dc, BK + 4); \
			g12_dec(fw[D][1].x, fw[D][1].y, fw[D][2].z, dm, dc, BK + 8); \
			g12_dec(fw[D][1].z, fw[D][1].w, fw[D][2].w, dm, dc, BK + 12); \
			if ((Q) + PD < nq) { \
				const uint4* a_ = wl + (size_t)(ktb + cw + 2 * ((Q) + PD)) * 96; \
				fw[D][0] = __ldcs(a_); fw[D][1] = __ldcs(a_ + 32); fw[D][2] = __ldcs(a_ + 64); \
			} \
			_Pragma("unroll") \
			for (int r_ = 0; r_ < 16; r_++) fence_u(BK[r_]); \
			mbar_wait(fullb + 8 * s_, (unsigned)(i_ / NST) & 1u); \
			const unsigned st_ = base + s_ * SST; \
			wg_fence(); \
			_Pragma("unroll") \
			for (int q = 0; q < 4; q++) \
				wgmma_rs_bt<BT>(acc, BK + 4 * q, desc_sw128(st_ + q * 32), (ps >= 0 || q > 0) ? 1 : 0); \
			wg_commit(); \
			wg_wait<1>(); \
			PJ_RELEASE(ps); \
			ps = s_; \
		}
		int q0 = 0;
		for (; q0 + PD <= nq; q0 += PD) {
#pragma unroll
			for (int d = 0; d < PD; d += 2) {
				PJ_LS_STAGE(q0 + d, d, bA)
				PJ_LS_STAGE(q0 + d + 1, d + 1, bB)
			}
		}
#pragma unroll
		for (int d = 0; d < PD; d += 2) {
			if (q0 + d + 1 < nq) {
				PJ_LS_STAGE(q0 + d, d, bA)
				PJ_LS_STAGE(q0 + d + 1, d + 1, bB)
			} else if (q0 + d < nq) {
				PJ_LS_STAGE(q0 + d, d, bA)
			}
		}
#undef PJ_LS_STAGE
		wg_wait<0>();
#pragma unroll
		for (int i = 0; i < 16; i++) { fence_u(bA[i]); fence_u(bB[i]); }
	} else if constexpr (WF == 1 || WF == 3) {
		const unsigned rowoff = (unsigned)(((BN == 128 ? cw * 4 : 0) + ((tid >> 5) & 3)) * (WF == 3 ? 1664 : 1536) + lane * 16);
		unsigned bA[16 * KPS], bB[16 * KPS];
		unsigned cA[8], cB[8];
		int ps = -1;
		int xnf_ = 0;
		const int* SOFF7 = reinterpret_cast<const int*>(sm + AREG + META_SOFF);
		const int c7 = lane & 3, r07 = cw * 64 + ((tid >> 5) & 3) * 16 + (lane >> 2);
		if constexpr (EM == 7) {
			mbar_wait(escb, 0);
			xnf_ = *reinterpret_cast<const int*>(sm + AREG + META_NE) >> 4;
		}
		if constexpr (EM == 8) xnf_ = 4;
		unsigned da9[4][4], dz9[4][4];
		int nch9 = 0;
		if constexpr (EM == 9) {
			mbar_wait(escb, 0);
			const int ne9 = *reinterpret_cast<const int*>(sm + AREG + META_NE);
			nch9 = (ne9 + 15) >> 4;
#pragma unroll
			for (int ch = 0; ch < 4; ch++) {
#pragma unroll
				for (int q = 0; q < 4; q++) { da9[ch][q] = 0u; dz9[ch][q] = 0u; }
#pragma unroll
				for (int hk = 0; hk < 2; hk++)
#pragma unroll
					for (int el = 0; el < 2; el++) {
						const int e = 16 * ch + 8 * hk + 2 * c7 + el;
						const int2 d = EDc[e];
						const int r = e < ne9 ? (int)((unsigned)d.x >> 16) : -1;
						const unsigned wb = (unsigned)d.y >> 16, sh = 16u * (unsigned)el;
						if (r == r07) { da9[ch][2 * hk] |= wb << sh; dz9[ch][2 * hk] |= VDZ << sh; }
						if (r == r07 + 8) { da9[ch][2 * hk + 1] |= wb << sh; dz9[ch][2 * hk + 1] |= VDZ << sh; }
					}
			}
		}
		const int2* KC8 = reinterpret_cast<const int2*>(sm + AREG + KC8_OFF);
		const int2* EDx = reinterpret_cast<const int2*>(sm + AREG + (EM == 8 ? XD8_OFF : 0));
#define PJ_RS_STAGE(I, BK, CR) \
		{ \
			const int s_ = (I) % NST; \
			mbar_wait(fullb + 8 * s_, (unsigned)((I) / NST) & 1u); \
			if constexpr (EM == 8) { if (KC8[s_].x < 0) break; } \
			const unsigned st_ = base + s_ * SST; \
			_Pragma("unroll") \
			for (int j = 0; j < KPS; j++) { \
				const unsigned wa = st_ + j * WKT + rowoff; \
				const uint4 p0 = lds128(wa), p1 = lds128(wa + 512), p2 = lds128(wa + 1024); \
				if constexpr (WF == 3) { \
					const unsigned ev_ = lds32(wa + 1536 - 12 * lane); \
					g13_dec(p0.x, p0.y, p2.x, ev_ << 3, ev_ << 2, dm, dc, BK + 16 * j + 0); \
					g13_dec(p0.z, p0.w, p2.y, ev_ << 1, ev_, dm, dc, BK + 16 * j + 4); \
					g13_dec(p1.x, p1.y, p2.z, ev_ >> 1, ev_ >> 2, dm, dc, BK + 16 * j + 8); \
					g13_dec(p1.z, p1.w, p2.w, ev_ >> 3, ev_ >> 4, dm, dc, BK + 16 * j + 12); \
				} else { \
				g12_dec(p0.x, p0.y, p2.x, dm, dc, BK + 16 * j + 0); \
				g12_dec(p0.z, p0.w, p2.y, dm, dc, BK + 16 * j + 4); \
				g12_dec(p1.x, p1.y, p2.z, dm, dc, BK + 16 * j + 8); \
				g12_dec(p1.z, p1.w, p2.w, dm, dc, BK + 16 * j + 12); \
				} \
			} \
			_Pragma("unroll") \
			for (int r_ = 0; r_ < 16 * KPS; r_++) fence_u(BK[r_]); \
			bool xg_ = false; \
			if constexpr (EM == 7) xg_ = xn_ < xnf_ && SOFF7[(I)] >= 16 * (xn_ + 1); \
										 \
			if (xg_) { \
				const int xc_ = xn_++; \
				mbar_wait(xfb + 8 * xc_, 0u); \
				_Pragma("unroll") \
				for (int q = 0; q < 8; q++) CR[q] = 0u; \
				_Pragma("unroll") \
				for (int hk = 0; hk < 2; hk++) \
					_Pragma("unroll") \
					for (int el = 0; el < 2; el++) { \
						const int2 d_ = EDx[16 * xc_ + 8 * hk + 2 * c7 + el]; \
						const int rr_ = (int)((unsigned)d_.x >> 16); \
						const unsigned sh_ = 16u * (unsigned)el, wb_ = (unsigned)d_.y >> 16; \
						if (rr_ == r07) { CR[2 * hk] |= wb_ << sh_; CR[4 + 2 * hk] |= VDZ << sh_; } \
						if (rr_ == r07 + 8) { CR[2 * hk + 1] |= wb_ << sh_; CR[5 + 2 * hk] |= VDZ << sh_; } \
					} \
				_Pragma("unroll") \
				for (int r_ = 0; r_ < 8; r_++) fence_u(CR[r_]); \
''',
_MOEX_B15,
r'''				wgmma_rs_bt<BTW>(acc, CR, desc_sw128(xcolb + xc_ * 32), 1); \
				wgmma_rs_bt<BTW>(acc, CR + 4, desc_sw128(xcolb + xc_ * 32), 1); \
				wg_commit(); \
				wg_wait<1>(); \
			} else { \
''',
_MOEX_B15,
r'''				wg_commit(); \
				wg_wait<1>(); \
			} \
			if constexpr (EM == 1) { \
						\
				const int ea_ = SOFFc[(I)], eb_ = SOFFc[(I) + 1]; \
				for (int e_ = ea_ + (ctid >> 5); e_ < eb_; e_ += 8) { \
					const int k_ = EDc[e_].x & 0xFFFF, kl_ = k_ & 63, j_ = (k_ >> 6) - (sb + (I)) * KPS; \
					const unsigned xs_ = st_ + WSB + j_ * XKT + (((kl_ >> 3) ^ (lane & 7)) << 4) + (kl_ & 7) * 2; \
					const unsigned xc_ = xcolb + (unsigned)(e_ * BT + lane) * 2u; \
					_Pragma("unroll") \
					for (int q_ = 0; q_ < BT / 32; q_++) sts_u16(xc_ + q_ * 64, lds_u16(xs_ + (lane + 32 * q_) * 128)); \
				} \
			} \
			PJ_RELEASE(ps); \
			ps = s_; \
		}
		if constexpr (EM == 1) mbar_wait(escb, 0);
		if constexpr (EM == 8) {
			for (int i = 0;; i += 2) {
				PJ_RS_STAGE(i, bA, cA)
				PJ_RS_STAGE(i + 1, bB, cB)
			}
		} else {
			int i = ALT ? cw : 0;
			for (; i + STEP < KTS; i += 2 * STEP) {
				PJ_RS_STAGE(i, bA, cA)
				PJ_RS_STAGE(i + STEP, bB, cB)
			}
			if (i < KTS) do { PJ_RS_STAGE(i, bA, cA) } while (0);
		}
#undef PJ_RS_STAGE
		if constexpr (EM == 9) {
			if (nch9 > 0 && (MODE == 0 || MODE == 4)) {
				mbar_wait(capb, 0);
#pragma unroll
				for (int ch = 0; ch < 4; ch++)
#pragma unroll
					for (int q = 0; q < 4; q++) { fence_u(da9[ch][q]); fence_u(dz9[ch][q]); }
				wg_fence();
#pragma unroll
				for (int ch = 0; ch < 4; ch++) {
					if (ch < nch9) {
					wgmma_rs_bt<BTW>(acc, dz9[ch], desc_sw128(xcolb + ch * 32), 1);
					wgmma_rs_bt<BTW>(acc, da9[ch], desc_sw128(xcolb + ch * 32), 1);
					}
				}
				wg_commit();
			}
			wg_wait<0>();
#pragma unroll
			for (int ch = 0; ch < 4; ch++)
#pragma unroll
				for (int q = 0; q < 4; q++) { fence_u(da9[ch][q]); fence_u(dz9[ch][q]); }
		} else {
			wg_wait<0>();
		}
		if constexpr (EM == 7 || EM == 8) {
#pragma unroll
			for (int r_ = 0; r_ < 8; r_++) { fence_u(cA[r_]); fence_u(cB[r_]); }
		}
''',
_MOEX_B17,
r'''									  desc_sw128(st + WSB + (EPI == 2 ? 0 : j) * XKT + xoffw + q * 32),
									 (ps >= 0 || j > 0 || q > 0) ? 1 : 0);
				}
				wg_commit();
				wg_wait<1>();
				PJ_RELEASE(ps);
				ps = s;
			} else {
				if (lane == 0) {
					mbar_arrive(emptyb + 8 * s);
					if constexpr (XM > 1) mbar_arrive_remote(mapa_u32(emptyb + 8 * s, xpeer));
				}
			}
		}
		if (MODE == 0 || MODE == 4 || MODE == 5) wg_wait<0>();
	}
	if constexpr (EM >= 5) {
		constexpr int J = BT / 8, JQ = (J + S - 1) / S;
''',
_MOEX_B24,
r'''		if (MODE == 0 || MODE == 4 || MODE == 5) wg_wait<0>();
		if constexpr (EM < 10) mbar_wait(escb, 0);
		if constexpr (EM == 8) mbar_wait(capb, 0);
		const int ne = EM >= 10 ? 0 : *reinterpret_cast<const int*>(sm + AREG + (EM == 8 ? NE8_OFF : META_NE));
		const int2* EDf = reinterpret_cast<const int2*>(sm + AREG + (EM == 8 ? XD8_OFF : 0));
		const int xn0 = (EM == 7 || EM == 8) ? xn_ : 0;
		if (EM != 9 && EM < 10 && ((ne + 15) >> 4) > xn0 && (MODE == 0 || MODE == 4)) {
			const int nch = (ne + 15) >> 4;
			unsigned da[4][4], dz[4][4];
#pragma unroll
			for (int ch = 0; ch < 4; ch++) {
#pragma unroll
				for (int q = 0; q < 4; q++) { da[ch][q] = 0u; dz[ch][q] = 0u; }
				if (ch >= xn0 && ch < nch) {
#pragma unroll
					for (int hk = 0; hk < 2; hk++)
#pragma unroll
						for (int el = 0; el < 2; el++) {
							const int e = 16 * ch + 8 * hk + 2 * c + el;
							const int2 d = EDf[e < 64 ? e : 63];
							const int r = e < ne ? (int)((unsigned)d.x >> 16) : -1;
							const unsigned wb = (unsigned)d.y >> 16;
							const unsigned sh = 16u * (unsigned)el;
							if (r == r0) { da[ch][2 * hk] |= wb << sh; dz[ch][2 * hk] |= VDZ << sh; }
							if (r == r0 + 8) { da[ch][2 * hk + 1] |= wb << sh; dz[ch][2 * hk + 1] |= VDZ << sh; }
						}
				}
			}
			mbar_wait(capb, 0);
			wg_fence();
#pragma unroll
			for (int ch = 0; ch < 4; ch++) {
				if (ch >= xn0 && ch < nch) {
					wgmma_rs_bt<BTW>(acc, da[ch], desc_sw128(xcolb + ch * 32), 1);
					wgmma_rs_bt<BTW>(acc, dz[ch], desc_sw128(xcolb + ch * 32), 1);
				}
			}
			wg_commit();
			wg_wait<0>();
#pragma unroll
			for (int ch = 0; ch < 4; ch++)
#pragma unroll
				for (int q = 0; q < 4; q++) { fence_u(da[ch][q]); fence_u(dz[ch][q]); }
		}
		if constexpr (XB == 2) {
			mbar_wait(capb, 0);
			named_bar_sync(1, 256);
			{
				const int w4 = (tid >> 5) & 3, mi = lane >> 3, rr = lane & 7;
				const int q = 2 * w4 + (mi & 1);
				const unsigned bx = base + (unsigned)cw * (BT * 128);
#pragma unroll
				for (int j0 = 0; j0 < J; j0 += 2) {
					const int t = 8 * (j0 + (mi >> 1)) + rr;
					stsm_x4_trans(bx + (unsigned)(t * 128 + ((q ^ rr) << 4)),
								  pack_bf16x2(acc[4 * j0] * wscale, acc[4 * j0 + 1] * wscale),
								  pack_bf16x2(acc[4 * j0 + 2] * wscale, acc[4 * j0 + 3] * wscale),
								  pack_bf16x2(acc[4 * j0 + 4] * wscale, acc[4 * j0 + 5] * wscale),
								  pack_bf16x2(acc[4 * j0 + 6] * wscale, acc[4 * j0 + 7] * wscale));
				}
			}
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			named_bar_sync(5 + cw, 128);
			asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
			if ((tid & 127) == 0) {
				mbar_wait(zb, 0);
				asm volatile("fence.proxy.async.global;" ::: "memory");
				tma_reduce_add_2d(&tmxe, rt * BN + 64 * cw, tt * BT, base + (unsigned)cw * (BT * 128));
				bulk_commit();
				bulk_wait_read0();
			}
			return;
		}
		if constexpr (EM == 11 || EM == 12) {
			float4* gb = reinterpret_cast<float4*>(ws) + (size_t)tile * J * 256;
			named_bar_sync(1, 256);
			if constexpr (EM == 11) {
				float4* Ps = reinterpret_cast<float4*>(sm);
#pragma unroll
				for (int j = 0; j < J; j++) {
					const int q = (j * S + S - 1) / J;
					if (q != ks) Ps[j * 256 + ctid] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
				}
				asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
				named_bar_sync(1, 256);
				if (ctid == 0) {
					for (int q = 0; q < S; q++) {
						if (q == ks) continue;
						const int qb = J * q / S, qe = J * (q + 1) / S;
						if (qe > qb) bulk_reduce_add_f32(gb + (size_t)qb * 256, base + (unsigned)qb * 4096u, (unsigned)(qe - qb) * 4096u);
					}
					bulk_commit();
					bulk_wait0();
					asm volatile("fence.proxy.async.global;" ::: "memory");
				}
			} else {
#pragma unroll
				for (int j = 0; j < J; j++) {
					const int q = (j * S + S - 1) / J;
					if (q != ks) red_add_f4(reinterpret_cast<float*>(gb + (size_t)j * 256 + ctid),
											make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
				}
				named_bar_sync(1, 256);
			}
''',
_MOEX_B26,
r'''			float4 pv[JQ];
#pragma unroll
			for (int jj = 0; jj < JQ; jj++) pv[jj] = (jb + jj < je) ? __ldcg(gb + (size_t)(jb + jj) * 256 + ctid) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
			for (int jj = 0; jj < JQ; jj++) if (jb + jj < je) __stcg(gb + (size_t)(jb + jj) * 256 + ctid, make_float4(0.f, 0.f, 0.f, 0.f));
#pragma unroll
			for (int j = 0; j < J; j++) {
				const int q = (j * S + S - 1) / J, qb = J * q / S, jj = j - qb;
				if (q == ks) {
					acc[4 * j] += pv[jj].x; acc[4 * j + 1] += pv[jj].y; acc[4 * j + 2] += pv[jj].z; acc[4 * j + 3] += pv[jj].w;
''',
_MOEX_B39,
r'''		} else if constexpr (EM == 5 || EM == 7 || EM == 8 || EM == 9 || EM == 10) {
			float4* ws4 = reinterpret_cast<float4*>(ws);
			uint2* ws2 = reinterpret_cast<uint2*>(ws);
#pragma unroll
			for (int j = 0; j < J; j++) {
				const int q = (j * S + S - 1) / J, qb = J * q / S;
				if (q != ks) {
					const size_t unit = ((size_t)(tile * S + q) * S + ks) * (JQ * 256) + (size_t)(j - qb) * 256 + ctid;
					if constexpr (XB == 0)
						__stcg(ws4 + unit, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
					else
						__stcg(ws2 + unit, make_uint2(pack_bf16x2(acc[4 * j], acc[4 * j + 1]), pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3])));
				}
			}
			named_bar_sync(1, 256);
''',
_MOEX_B26,
r'''			using PU = typename std::conditional<XB == 0, float4, uint2>::type;
			PU pv[JQ][S - 1];
#pragma unroll
			for (int jj = 0; jj < JQ; jj++)
#pragma unroll
				for (int r = 0; r < S - 1; r++) {
					const int w = r < ks ? r : r + 1;
					const size_t unit = ((size_t)(tile * S + ks) * S + w) * (JQ * 256) + (size_t)jj * 256 + ctid;
					if constexpr (XB == 0)
						pv[jj][r] = (jb + jj < je) ? __ldcg(ws4 + unit) : make_float4(0.f, 0.f, 0.f, 0.f);
					else
						pv[jj][r] = (jb + jj < je) ? __ldcg(ws2 + unit) : make_uint2(0u, 0u);
				}
#pragma unroll
			for (int j = 0; j < J; j++) {
				const int q = (j * S + S - 1) / J, qb = J * q / S, jj = j - qb;
				if (q == ks) {
#pragma unroll
					for (int r = 0; r < S - 1; r++) {
						float4 p4;
						if constexpr (XB == 0) {
							p4 = pv[jj][r];
						} else {
							const float2 a = unpack_bf16x2(pv[jj][r].x), b = unpack_bf16x2(pv[jj][r].y);
							p4 = make_float4(a.x, a.y, b.x, b.y);
						}
						acc[4 * j] += p4.x; acc[4 * j + 1] += p4.y; acc[4 * j + 2] += p4.z; acc[4 * j + 3] += p4.w;
					}
''',
_MOEX_B39,
r'''		} else {
			constexpr int UPG = XB ? 1 : 2;
			unsigned long long* wsu = reinterpret_cast<unsigned long long*>(ws);
#pragma unroll
			for (int j = 0; j < J; j++) {
				const int q = (j * S + S - 1) / J, qb = J * q / S;
				if (q != ks) {
					const size_t unit = (((size_t)(tile * S + q) * S + ks) * (JQ * 256) + (size_t)(j - qb) * 256 + ctid) * UPG;
					if constexpr (XB == 1) {
						unsigned long long v = (unsigned long long)pack_bf16x2(acc[4 * j], acc[4 * j + 1]) |
											   ((unsigned long long)pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3]) << 32);
						if (v == XL_SENT) v = XL_CANON;
						st_relaxed_b64(wsu + unit, v);
					} else {
#pragma unroll
						for (int hh = 0; hh < 2; hh++) {
							unsigned long long v = (unsigned long long)__float_as_uint(acc[4 * j + 2 * hh]) |
												   ((unsigned long long)__float_as_uint(acc[4 * j + 2 * hh + 1]) << 32);
							if (v == XL_SENT) v = 0x7FFFFFFF7FFFFFFFull;
							st_relaxed_b64(wsu + unit + hh, v);
						}
					}
				}
			}
			constexpr int NU = JQ * (S - 1) * UPG;
			static_assert(NU <= 64, "EM 6: pending mask");
			unsigned long long pv[NU];
			unsigned long long pend = 0ull;
#pragma unroll
			for (int jj = 0; jj < JQ; jj++)
#pragma unroll
				for (int r = 0; r < S - 1; r++)
#pragma unroll
					for (int hh = 0; hh < UPG; hh++) {
						const int w = r < ks ? r : r + 1, i = (jj * (S - 1) + r) * UPG + hh;
						const size_t unit = (((size_t)(tile * S + ks) * S + w) * (JQ * 256) + (size_t)jj * 256 + ctid) * UPG + hh;
						if (jb + jj < je) {
							pv[i] = ld_relaxed_b64(wsu + unit);
							if (pv[i] == XL_SENT) pend |= 1ull << i;
						} else {
							pv[i] = 0ull;
						}
					}
			while (pend) {
#pragma unroll
				for (int jj = 0; jj < JQ; jj++)
#pragma unroll
					for (int r = 0; r < S - 1; r++)
#pragma unroll
						for (int hh = 0; hh < UPG; hh++) {
							const int w = r < ks ? r : r + 1, i = (jj * (S - 1) + r) * UPG + hh;
							if ((pend >> i) & 1ull) {
								const size_t unit = (((size_t)(tile * S + ks) * S + w) * (JQ * 256) + (size_t)jj * 256 + ctid) * UPG + hh;
								pv[i] = ld_relaxed_b64(wsu + unit);
								if (pv[i] != XL_SENT) pend &= ~(1ull << i);
							}
						}
			}
#pragma unroll
			for (int jj = 0; jj < JQ; jj++)
#pragma unroll
				for (int r = 0; r < S - 1; r++)
#pragma unroll
					for (int hh = 0; hh < UPG; hh++) {
						const int w = r < ks ? r : r + 1;
						const size_t unit = (((size_t)(tile * S + ks) * S + w) * (JQ * 256) + (size_t)jj * 256 + ctid) * UPG + hh;
						if (jb + jj < je) st_relaxed_b64(wsu + unit, XL_SENT);
					}
			named_bar_sync_d(1, 256);
#pragma unroll
			for (int j = 0; j < J; j++) {
				const int q = (j * S + S - 1) / J, qb = J * q / S, jj = j - qb;
				if (q == ks) {
#pragma unroll
					for (int r = 0; r < S - 1; r++) {
						float4 p4;
						if constexpr (XB == 1) {
							const unsigned long long u = pv[(jj * (S - 1) + r)];
							const float2 a = unpack_bf16x2((unsigned)u), b = unpack_bf16x2((unsigned)(u >> 32));
							p4 = make_float4(a.x, a.y, b.x, b.y);
						} else {
							const unsigned long long u0 = pv[(jj * (S - 1) + r) * 2], u1 = pv[(jj * (S - 1) + r) * 2 + 1];
							p4 = make_float4(__uint_as_float((unsigned)u0), __uint_as_float((unsigned)(u0 >> 32)),
											 __uint_as_float((unsigned)u1), __uint_as_float((unsigned)(u1 >> 32)));
						}
						acc[4 * j] += p4.x; acc[4 * j + 1] += p4.y; acc[4 * j + 2] += p4.z; acc[4 * j + 3] += p4.w;
					}
''',
_MOEX_B39,
r'''		}
		named_bar_sync(1, 256);
''',
_MOEX_B11,
r'''	if constexpr (EM == 4) {
		constexpr int J = BT / 8, JQ = (J + S - 1) / S, TPC = JQ * 8, TPL = (TPC + 31) / 32, TC = TPC / 8;
''',
_MOEX_B24,
r'''		float4* ws4 = reinterpret_cast<float4*>(ws);
		uint2* ws2 = reinterpret_cast<uint2*>(ws);
		const size_t ntiles = (size_t)gridDim.x * gridDim.y;
		uint4* wsx = reinterpret_cast<uint4*>(ws) + ntiles * (size_t)(S * S * JQ * (XB ? 128 : 256));
		const int ne_own = *reinterpret_cast<const int*>(sm + AREG + M4_NE);
		const int ne_tile = *reinterpret_cast<const int*>(sm + AREG + M4_NET);
		const unsigned short* GIDX = reinterpret_cast<const unsigned short*>(sm + AREG + M4_GIDX);
		const unsigned xcb = base + AREG + XCOL_OFF, mxvb = base + MXV_OFF;
		if (MODE == 0 || MODE == 4 || MODE == 5) wg_wait<0>();
#pragma unroll
''',
_MOEX_T25.substitute(V0=r''''''),
r'''		mbar_wait(escb, 0);
		mbar_wait(capb, 0);
		for (int u = ctid; u < ne_own * S * TC; u += 256) {
			const int i = u / (S * TC), rem = u % (S * TC), q = rem / TC, cc = rem % TC;
			const int qb = J * q / S;
			const uint4 v = lds128(xcb + (unsigned)(i * BT + 8 * qb + 8 * cc) * 2u);
			__stcg(wsx + ((size_t)(tile * S + q) * 256 + GIDX[i]) * TC + cc, v);
		}
		named_bar_sync(1, 256);
''',
_MOEX_I30,
r'''		named_bar_sync_d(1, 256);
		constexpr int EU = (256 * TC + 255) / 256;
		uint4 ev[EU];
#pragma unroll
		for (int k = 0; k < EU; k++) {
			const int u = ctid + k * 256;
			ev[k] = (u < ne_tile * TC) ? __ldcg(wsx + ((size_t)(tile * S + ks) * 256) * TC + u) : make_uint4(0u, 0u, 0u, 0u);
		}
		float4 pv[JQ][S - 1];
#pragma unroll
		for (int jj = 0; jj < JQ; jj++)
#pragma unroll
''',
_MOEX_I26,
r'''#pragma unroll
		for (int k = 0; k < EU; k++) {
			const int u = ctid + k * 256;
			if (u < ne_tile * TC) sts128(mxvb + (unsigned)u * 16u, ev[k]);
		}
''',
_MOEX_B21,
r'''		{
			const int wid = cw * 4 + ((tid >> 5) & 3);
			const int* ROFF = reinterpret_cast<const int*>(sm + AREG + M4_ROFF);
			const int2* EDT = reinterpret_cast<const int2*>(sm + AREG + M4_EDT);
			const unsigned short* MXV = reinterpret_cast<const unsigned short*>(sm + MXV_OFF);
''',
_MOEX_B33,
r'''						const int2 d = EDT[e];
						const float we = __int_as_float(d.y) - 3.0517578125e-05f;
#pragma unroll
						for (int p = 0; p < TPL; p++) {
							const int t = lane + 32 * p;
							const unsigned short xu = t < TPC ? MXV[e * TPC + t] : (unsigned short)0;
							v[p] = fmaf(we, __uint_as_float((unsigned)xu << 16), v[p]);
						}
					}
#pragma unroll
					for (int p = 0; p < TPL; p++) P[(lane + 32 * p) * PR3 + rr] = v[p];
				}
			}
		}
		named_bar_sync(1, 256);
''',
_MOEX_B11,
r'''	if constexpr (EM == 3) {
		constexpr int J = BT / 8, JQ = (J + S - 1) / S, TPC = JQ * 8, TPL = (TPC + 31) / 32;
''',
_MOEX_B24,
r'''		float4* ws4 = reinterpret_cast<float4*>(ws);
		uint2* ws2 = reinterpret_cast<uint2*>(ws);
		if (MODE == 0 || MODE == 4 || MODE == 5) wg_wait<0>();
#pragma unroll
''',
_MOEX_T25.substitute(V0=r'''			constexpr int dummy = 0; (void)dummy;
'''),
r'''		named_bar_sync(1, 256);
''',
_MOEX_I30,
r'''		named_bar_sync_d(1, 256);
		float4 pv[JQ][S - 1];
#pragma unroll
		for (int jj = 0; jj < JQ; jj++)
#pragma unroll
''',
_MOEX_I26,
_MOEX_B21,
r'''		mbar_wait(escb, 0);
		mbar_wait(capb, 0);
		{
			const int wid = cw * 4 + ((tid >> 5) & 3);
			const int* ROFF = reinterpret_cast<const int*>(sm + AREG + META3_ROFF);
			const unsigned short* XC = reinterpret_cast<const unsigned short*>(sm + AREG + META3_BYTES);
''',
_MOEX_B33,
r'''						const int2 d = EDc[e];
						const float we = __int_as_float(d.y) - 3.0517578125e-05f;
#pragma unroll
						for (int p = 0; p < TPL; p++) {
							const int t = lane + 32 * p;
							const unsigned short xu = t < TPC ? XC[e * TPC + t] : (unsigned short)0;
							v[p] = fmaf(we, __uint_as_float((unsigned)xu << 16), v[p]);
						}
					}
#pragma unroll
					for (int p = 0; p < TPL; p++) P[(lane + 32 * p) * PR3 + rr] = v[p];
				}
			}
		}
		named_bar_sync(1, 256);
''',
_MOEX_B11,
r'''	if constexpr (EM == 2) {
		mbar_wait(escb, 0);
		mbar_wait(capb, 0);
		const int wid = cw * 4 + ((tid >> 5) & 3);
		unsigned long long wm = reinterpret_cast<const unsigned long long*>(sm + AREG + META_WMASK)[wid];
		const __nv_bfloat162* XC2 = reinterpret_cast<const __nv_bfloat162*>(sm + AREG + XCOL_OFF);
		while (wm) {
			const int e = __ffsll((long long)wm) - 1;
			wm &= wm - 1ull;
			const int2 d = EDc[e];
			const int rl = (d.x >> 16) & 15;
			const float we = __int_as_float(d.y) - 3.0517578125e-05f;
			if ((lane >> 2) == (rl & 7)) {
				const __nv_bfloat162* xc = XC2 + e * (BT / 2) + (lane & 3);
				if (rl & 8) {
#pragma unroll
					for (int j = 0; j < BT / 8; j++) {
						const float2 xv = __bfloat1622float2(xc[4 * j]);
						acc[4 * j + 2] = fmaf(we, xv.x, acc[4 * j + 2]);
						acc[4 * j + 3] = fmaf(we, xv.y, acc[4 * j + 3]);
					}
				} else {
#pragma unroll
					for (int j = 0; j < BT / 8; j++) {
						const float2 xv = __bfloat1622float2(xc[4 * j]);
						acc[4 * j + 0] = fmaf(we, xv.x, acc[4 * j + 0]);
						acc[4 * j + 1] = fmaf(we, xv.y, acc[4 * j + 1]);
					}
				}
			}
		}
	}
	named_bar_sync(1, 256);
	float* P = reinterpret_cast<float*>(sm);
	{
		const int r0 = (BN == 128 ? cw * 64 : 0) + ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
		const int tw0 = TSP ? cw * BTW : 0;
		if (!ALT || cw == 1) {
#pragma unroll
			for (int j = 0; j < BTW / 8; j++)
#pragma unroll
				for (int h = 0; h < 2; h++)
#pragma unroll
					for (int e = 0; e < 2; e++)
						P[(tw0 + 8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
		}
		if (ALT) {
			named_bar_sync(1, 256);
			if (cw == 0) {
#pragma unroll
				for (int j = 0; j < BT / 8; j++)
#pragma unroll
					for (int h = 0; h < 2; h++)
#pragma unroll
						for (int e = 0; e < 2; e++)
							P[(8 * j + 2 * c + e) * PR + r0 + 8 * h] += acc[4 * j + 2 * h + e];
			}
		}
	}
	if (EM == 1) {
		named_bar_sync(1, 256);
		const int ne = SOFFc[KTS];
		const __nv_bfloat16* XC = reinterpret_cast<const __nv_bfloat16*>(sm + AREG + MAXE2 * 8);
		if (ctid < BT) {
			const int t = ctid;
			for (int e = 0; e < ne; e++) {
				const int2 d = EDc[e];
				const float xv = __bfloat162float(XC[e * BT + t]);
				P[t * PR + (d.x >> 16)] += fmaf(__int_as_float(d.y), xv, -3.0517578125e-05f * xv);
			}
		}
''',
_MOEX_T22.substitute(V0=r'''	} else if (WF >= 1 && EM == 0) {
''', V1=r'''		const __nv_bfloat16* XBX = reinterpret_cast<const __nv_bfloat16*>(sm + AREG + MAXE * 8);
''', V2=r'''				const float xv = __bfloat162float(XBX[(e * BT + t) * 8 + (d.x & 7)]);
''', V3=r'''				const float xv = __bfloat162float(XBX[(e * BT + t) * 8 + (d.x & 7)]);
'''),
r'''	const float4* P4 = reinterpret_cast<const float4*>(P);
	__nv_bfloat16* orow = out + (size_t)rt * BN;
''',
_MOEX_I27,
r'''	if (CK > 1) {
''',
_MOEX_B16,
r'''														 : make_float4(0.f, 0.f, 0.f, 0.f);
			}
#pragma unroll
''',
_MOEX_B20,
_MOEX_B49,
r'''		if constexpr (XM > 1) cluster_sync_all();
''',
_MOEX_B35,
r'''	if constexpr (XB == 1) {
		constexpr int QH = QW / 2;
		constexpr int MAXU2 = (((BT + SK - 1) / SK) * QH + 255) / 256;
		uint4* wsl = reinterpret_cast<uint4*>(ws) + (size_t)(tile * SK + ks) * (BT * QH);
#pragma unroll 4
		for (int u = ctid; u < BT * QH; u += 256) {
			const int t = u / QH, c = u % QH;
			if (t < ta || t >= tb) __stcg(wsl + u, pack_bf16x8(P4[t * RW + 2 * c], P4[t * RW + 2 * c + 1]));
		}
		named_bar_sync(1, 256);
		if (ctid == 0) {
			const unsigned old = atom_add_release_gpu(cnt + tile, 1u);
			const unsigned target = old - old % (unsigned)SK + (unsigned)SK;
			while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
		}
		named_bar_sync_d(1, 256);
		const uint4* w0 = reinterpret_cast<const uint4*>(ws) + (size_t)tile * SK * (BT * QH);
		uint4 w[SK - 1][MAXU2];
#pragma unroll
		for (int r = 0; r < SK - 1; r++) {
			const int rr = r < ks ? r : r + 1;
#pragma unroll
			for (int j = 0; j < MAXU2; j++) {
				const int u = ctid + j * 256;
				w[r][j] = (u < (tb - ta) * QH) ? __ldcg(w0 + (size_t)rr * (BT * QH) + ta * QH + u) : make_uint4(0u, 0u, 0u, 0u);
			}
		}
#pragma unroll
		for (int j = 0; j < MAXU2; j++) {
			const int u = ctid + j * 256;
			const int t = ta + u / QH, c = u % QH;
			if (u < (tb - ta) * QH) {
				float4 a = P4[t * RW + 2 * c], b = P4[t * RW + 2 * c + 1];
#pragma unroll
				for (int r = 0; r < SK - 1; r++) {
					float4 pa, pb;
					unpack_bf16x8(w[r][j], pa, pb);
					a = f4add(a, pa); b = f4add(b, pb);
				}
				const int tg = tt * BT + t;
				if (tg < M) store_bf16x8(orow + (size_t)tg * N + 8 * c, f4scale(a, wscale), f4scale(b, wscale));
			}
		}
		if constexpr (XM > 1) cluster_sync_all();
		return;
	}
''',
_MOEX_B47,
r'''	if (ctid == 0) {
		const unsigned old = atom_add_release_gpu(cnt + tile, 1u);
		const unsigned target = old - old % (unsigned)SK + (unsigned)SK;
		while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
	}
	named_bar_sync_d(1, 256);
''',
_MOEX_B13,
r'''	if constexpr (XM > 1) cluster_sync_all();
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
static bool g_m128w_pdl = false;
void m128w_pdl_next() { g_m128w_pdl = true; }
''',
_MOEX_T15.substitute(V0=r'''static PFN_cuTensorMapEncodeTiled_v12000 m128_encode_fn() {
''', V1=r'''		TORCH_CHECK(p != nullptr, "m128: cuTensorMapEncodeTiled unavailable");
'''),
r'''template <int BT, int BN, int KPS, int CK, int SK, int EM, int XM, int XB, int IL, int WF>
static void m128_run(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& ws,
					 torch::Tensor& cnt, const torch::Tensor& meta, double wscale) {
	const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
	const int NKT = (int)wp.size(1);
	constexpr int S = CK * SK, JQ = (BT / 8 + S - 1) / S, TPC = JQ * 8;
	TORCH_CHECK(N % (BN * XM) == 0 && K % 64 == 0 && NKT == K / 64 && NKT % KPS == 0 && (NKT / KPS) >= S, "m128: shape");
	TORCH_CHECK((size_t)(N / BN) * ((M + BT - 1) / BT) * (S * S * JQ * 1024 + S * 256 * TPC * 2 / 4) <= (size_t)ws.numel(), "m128: ws");
	TORCH_CHECK((N / BN) * ((M + BT - 1) / BT) <= 2048, "m128: cnt");
	const size_t need = EM == 8 ? (size_t)(N / BN) * 768 : (size_t)(N / BN) * S * (EM >= 5 ? 256 : 1024);
	TORCH_CHECK(meta.numel() >= need && meta.is_contiguous() && meta.dtype() == torch::kInt32, "m128: metadata");
	CUtensorMap tm;
	cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)M};
	cuuint64_t gstr[1] = {(cuuint64_t)K * 2};
	cuuint32_t box[2] = {64, (cuuint32_t)(BT / XM)};
	cuuint32_t es[2] = {1, 1};
	const CUresult r = m128_encode_fn()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, box, es,
										CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
										CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "m128: tensor map encode failed ", (int)r);
	auto fn = pj::pj_gemm<BT, BN, KPS, CK, SK, 0, 0, WF, 0, EM, XM, XB, IL>;
	constexpr int smem = pj::smem_bytes<BT, BN, KPS, CK, WF, KPS, EM>();
	static bool set = false;
	if (!set) {
		TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
					"m128: smem attribute");
		set = true;
	}
''',
_MOEX_B44,
r'''	attr[0].val.clusterDim.x = XM;
	attr[0].val.clusterDim.y = 1;
	attr[0].val.clusterDim.z = CK;
	const int pdl_now = g_m128w_pdl ? 1 : 0;
	g_m128w_pdl = false;
	attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[1].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 1 + pdl_now;
	CUtensorMap tmo = tm;
	if constexpr (XB == 2) {
		cuuint64_t odim[2] = {(cuuint64_t)N, (cuuint64_t)M};
		cuuint64_t ostr[1] = {(cuuint64_t)N * 2};
		cuuint32_t obox[2] = {64, (cuuint32_t)BT};
		const CUresult ro = m128_encode_fn()(&tmo, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), odim, ostr, obox, es,
											 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
											 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
		TORCH_CHECK(ro == CUDA_SUCCESS, "m128: out tensor map encode failed ", (int)ro);
		TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kBFloat16 && ((uintptr_t)out.data_ptr()) % 16 == 0, "m128: out");
	}
	const cudaError_t e = cudaLaunchKernelEx(&cfg, fn, tm, tmo, (const char*)wp.data_ptr(), out.data_ptr(),
											 ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(), M, N, NKT, NKT,
											 (unsigned long long*)nullptr, meta.data_ptr<int>(), (const float*)nullptr,
											 (const int*)nullptr, (float)wscale, WF == 3 ? 0x8F8F8F8Fu : 0x87878787u, WF == 3 ? 0x30303030u : 0x38383838u,
											 (const __nv_bfloat16*)x.data_ptr(), pdl_now);
	TORCH_CHECK(e == cudaSuccess, "m128: launch failed ", cudaGetErrorString(e));
}
void m128w_launch(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
				 torch::Tensor meta, double wscale, int64_t cfg_id) {
	switch (cfg_id) {
		case 6: m128_run<128, 128, 1, 1, 4, 9, 1, 2, 0, 1>(x, wp, out, ws, cnt, meta, wscale); break;
		case 7: m128_run<128, 128, 1, 1, 7, 9, 1, 2, 0, 1>(x, wp, out, ws, cnt, meta, wscale); break;
		case 8: m128_run<128, 128, 1, 1, 2, 9, 1, 2, 0, 1>(x, wp, out, ws, cnt, meta, wscale); break;
		case 9: m128_run<32, 128, 1, 1, 7, 9, 1, 2, 0, 1>(x, wp, out, ws, cnt, meta, wscale); break;
		case 10: m128_run<32, 128, 2, 1, 4, 9, 1, 2, 0, 1>(x, wp, out, ws, cnt, meta, wscale); break;
		case 11: m128_run<32, 128, 2, 1, 2, 9, 1, 2, 0, 1>(x, wp, out, ws, cnt, meta, wscale); break;
		default: TORCH_CHECK(false, "m128: unknown cfg ", cfg_id);
	}
}
''',
])
_OK_SRC = "".join([
r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
''',
_MOEX_B0,
r'''PBO void wgmma_ss_n128(float* d, uint64_t da, uint64_t db, int acc) {
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
				: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
				: "l"(da), "l"(db), "r"(acc));
}
template <int N> PBO void wgmma_ss_n(float* d, uint64_t da, uint64_t db, int acc) { wgmma_ss_n128(d, da, db, acc); }
template <int BN, int ST>
__global__ void __launch_bounds__(128, 1) ok_k(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx,
																							 const __grid_constant__ CUtensorMap to) {
	constexpr int NKT = 16;
	constexpr int WB = 64 * 128, XB = BN * 128, SB = WB + XB;
	constexpr int NI = ST < NKT ? ST : NKT;
	constexpr int J = BN / 8;
	static_assert(ST >= 2 && BN % 16 == 0 && BN <= 256, "ok_k config");
	extern __shared__ __align__(1024) char smem_raw[];
	const unsigned base = (smem_u32(smem_raw) + 1023u) & ~1023u;
	const unsigned fullb = base + ST * SB;
	const int tid = threadIdx.x, lane = tid & 31;
	const int n0 = blockIdx.x * 64;
	const uint64_t pw = policy_evict_first();
	if (tid == 0) {
		for (int s = 0; s < ST; s++) mbar_init(fullb + 8 * s, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
		for (int i = 0; i < NI; i++) {
			const unsigned st = base + i * SB, fb = fullb + 8 * i;
			mbar_expect_tx(fb, SB);
			tma_2d(st, &tw, 64 * i, n0, fb, pw);
		}
		asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
		for (int i = 0; i < NI; i++) tma_2d_nohint(base + i * SB + WB, &tx, 64 * i, 0, fullb + 8 * i);
	}
	__syncthreads();
	float acc[BN / 2];
#pragma unroll
	for (int q = 0; q < BN / 2; q++) acc[q] = 0.f;
#pragma unroll 1
	for (int i = 0; i < NKT; i++) {
		const int s = i % ST;
		const unsigned st = base + s * SB;
		mbar_wait(fullb + 8 * s, (unsigned)((i / ST) & 1));
		wg_fence();
#pragma unroll
		for (int kk = 0; kk < 4; kk++) wgmma_ss_n<BN>(acc, desc_sw128(st + kk * 32), desc_sw128(st + WB + kk * 32), (i | kk) ? 1 : 0);
		wg_commit();
		if constexpr (ST < NKT) {
			wg_wait<1>();
			const int r = i - 1 + ST;
			if (tid == 0 && i >= 1 && r < NKT) {
				const int sr = (i - 1) % ST;
				const unsigned str = base + sr * SB, fbr = fullb + 8 * sr;
				mbar_expect_tx(fbr, SB);
				tma_2d(str, &tw, 64 * r, n0, fbr, pw);
				tma_2d_nohint(str + WB, &tx, 64 * r, 0, fbr);
			}
		}
	}
	wg_wait<0>();
	{
		const int w4 = tid >> 5, mi = lane >> 3, rr = lane & 7;
		const int q = 2 * w4 + (mi & 1);
#pragma unroll
		for (int j0 = 0; j0 < J; j0 += 2) {
			const int t = 8 * (j0 + (mi >> 1)) + rr;
			stsm_x4_trans(base + (unsigned)(t * 128 + ((q ^ rr) << 4)), pack_bf16x2(acc[4 * j0], acc[4 * j0 + 1]),
										pack_bf16x2(acc[4 * j0 + 2], acc[4 * j0 + 3]), pack_bf16x2(acc[4 * j0 + 4], acc[4 * j0 + 5]),
										pack_bf16x2(acc[4 * j0 + 6], acc[4 * j0 + 7]));
		}
	}
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	__syncthreads();
	if (tid == 0) {
		tma_store_2d(&to, n0, 0, base);
		asm volatile("cp.async.bulk.commit_group;" ::: "memory");
		asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
	}
}
template <int BN, int ST> constexpr int ok_smem() { return ST * (64 * 128 + BN * 128) + 8 * ST + 1024 + 64; }
}
static PFN_cuTensorMapEncodeTiled_v12000 ok_encode_fn() {
''',
_MOEX_B27,
r'''		TORCH_CHECK(p != nullptr, "ok: no cuTensorMapEncodeTiled");
		f = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
	}
	return f;
}
static CUtensorMap ok_map(void* ptr, int cols, int rows, int box_rows) {
	CUtensorMap m;
	cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
	cuuint64_t gstr[1] = {(cuuint64_t)cols * 2};
	cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
	cuuint32_t es[2] = {1, 1};
	const CUresult r = ok_encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, gdim, gstr, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
																		CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "ok: tensor map encode ", (int)r);
	return m;
}
constexpr int OK_SMEM = pbo::ok_smem<128, 8>();
void ok_init() {
	ok_encode_fn();
	TORCH_CHECK(cudaFuncSetAttribute(pbo::ok_k<128, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, OK_SMEM) == cudaSuccess, "ok smem");
}
void ok_launch(at::Tensor x, at::Tensor w, at::Tensor out) {
	const int m = (int)x.size(0);
	TORCH_CHECK(m >= 1 && m <= 128 && x.size(1) == 1024 && w.size(0) == 8192 && w.size(1) == 1024 && out.size(0) == m && out.size(1) == 8192,
							"ok: shape");
	CUtensorMap tw = ok_map(w.data_ptr(), 1024, 8192, 64), tx = ok_map(x.data_ptr(), 1024, m, 128), to = ok_map(out.data_ptr(), 8192, m, 128);
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(128u);
	cfg.blockDim = dim3(128u);
	cfg.dynamicSmemBytes = OK_SMEM;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at_[1];
	at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	at_[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at_;
	cfg.numAttrs = 1;
	TORCH_CHECK(cudaLaunchKernelEx(&cfg, pbo::ok_k<128, 8>, tw, tx, to) == cudaSuccess, "ok launch");
}
''',
])
_PB_SRC = "".join([
r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>
namespace pb {
#define PBD __device__ __forceinline__
PBD uint4 ldw(const uint4* p) {
	uint4 r;
	asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
	return r;
}
PBD void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
	asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
PBD uint32_t andor(uint32_t a, uint32_t b, uint32_t c) {
	uint32_t d;
	asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
	return d;
}
PBD void g12_dec(uint32_t la, uint32_t lb, uint32_t x, uint32_t km, uint32_t kc, uint32_t& a0, uint32_t& a1,
								 uint32_t& a2, uint32_t& a3) {
	const uint32_t ha = andor(x, km, kc);
	const uint32_t hb = andor(__funnelshift_l(x, x, 4), km, kc);
	a0 = __byte_perm(la, ha, 0x5140);
	a1 = __byte_perm(la, ha, 0x7362);
	a2 = __byte_perm(lb, hb, 0x5140);
	a3 = __byte_perm(lb, hb, 0x7362);
}
''',
_MOEX_T7.substitute(V0=r'''template <int R, int MT, int NTHR, bool HAS_SUB = false>
struct EscR {
	using ScT = float;
''', V1=r'''	PBD void stage(int* srow, float* sc, float vdec) const {
''', V2=r'''				sc[re * MT + tk] = (__int_as_float(en[j].y) - vdec) * __int_as_float(xh16 << 16);
''', V3=r'''	PBD static float fix(const int* srow, const float* sc, int r, int tok, int row) {
		float s = 0.f;
''', V4=r'''		for (int e = 0; e < 32; ++e)
			if (srow[r * 32 + e] == row) s += sc[(r * 32 + e) * MT + tok];
'''),
_MOEX_T7.substitute(V0=r'''template <int R, int MT, int NTHR>
struct EscR<R, MT, NTHR, true> {
	using ScT = float2;
''', V1=r'''	PBD void stage(int* srow, float2* sc, float vdec) const {
''', V2=r'''				const float xv = __int_as_float(xh16 << 16);
				sc[re * MT + tk] = make_float2(-vdec * xv, __int_as_float(en[j].y) * xv);
''', V3=r'''	PBD static float fix(float s, const int* srow, const float2* sc, int r, int tok, int row) {
''', V4=r'''		for (int e = 0; e < 32; ++e) {
			if (srow[r * 32 + e] == row) {
				const float2 c = sc[(r * 32 + e) * MT + tok];
				s = __fadd_rn(__fadd_rn(s, c.x), c.y);
			}
		}
'''),
r'''template <int R, int KS, int SPW, int U, int MT, int XJ, int MINB, bool HAS_SUB = false, bool TE = false>
__global__ void __launch_bounds__(R * KS * 32, MINB)
g1k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,
		const int2* __restrict__ pt, float vdec, float oscale, int nc, int m, int n, uint32_t km, uint32_t kc) {
	if constexpr (TE) {
		asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	}
	constexpr int NP = 3, NTHR = R * KS * 32;
	static_assert(SPW % U == 0, "SPW % U");
	static_assert(MT == 1 || MT == 8, "MT 1 or 8");
	const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
	const int g = lane >> 2, t = lane & 3;
	const int r = w % R, kg = w / R;
	const int rt0 = blockIdx.x * R, rt = rt0 + r;
	const int c0 = kg * SPW;
	const int K = nc * 64;
	const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
	const int tok = MT == 1 ? 0 : min(g, m - 1);
	const uint4* xp = reinterpret_cast<const uint4*>(xh + (size_t)tok * K) + (size_t)c0 * 8 + 2 * t;
	using EscT = EscR<R, MT, NTHR, HAS_SUB>;
	__shared__ float red[R][KS][MT][16];
	__shared__ int s_row[R * 32];
	__shared__ typename EscT::ScT s_c[R * 32 * MT];
	uint4 buf[U][NP];
	uint4 xb[XJ ? 1 : U][2];
#pragma unroll
	for (int u = 0; u < U; ++u) {
#pragma unroll
		for (int q = 0; q < NP; ++q) buf[u][q] = ldw(p + (size_t)u * (NP * 32) + q * 32);
		if constexpr (!XJ) {
			xb[u][0] = __ldg(xp + u * 8);
			xb[u][1] = __ldg(xp + u * 8 + 1);
		}
	}
	EscT esc;
	esc.load(pt, rt0);
	float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
	for (int s0 = 0; s0 < SPW; s0 += U) {
#pragma unroll
		for (int u = 0; u < U; ++u) {
			const int s = s0 + u;
			if (u == (SPW > U ? 0 : U / 2) && s0 == SPW - U) esc.gather(xh, m, K);
			uint4 x0, x1;
			if constexpr (XJ) {
				x0 = __ldg(xp + s * 8);
				x1 = __ldg(xp + s * 8 + 1);
			} else {
				x0 = xb[u][0];
				x1 = xb[u][1];
			}
			const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];
			uint32_t d0, d1, d2, d3;
			g12_dec(a.x, a.y, xx.x, km, kc, d0, d1, d2, d3);
			mma16816(acc[0], d0, d1, d2, d3, x0.x, x0.y);
			g12_dec(a.z, a.w, xx.y, km, kc, d0, d1, d2, d3);
			mma16816(acc[1], d0, d1, d2, d3, x0.z, x0.w);
			g12_dec(b.x, b.y, xx.z, km, kc, d0, d1, d2, d3);
			mma16816(acc[0], d0, d1, d2, d3, x1.x, x1.y);
			g12_dec(b.z, b.w, xx.w, km, kc, d0, d1, d2, d3);
			mma16816(acc[1], d0, d1, d2, d3, x1.z, x1.w);
			if (s + U < SPW) {
#pragma unroll
				for (int q = 0; q < NP; ++q) buf[u][q] = ldw(p + (size_t)(s + U) * (NP * 32) + q * 32);
				if constexpr (!XJ) {
					xb[u][0] = __ldg(xp + (s + U) * 8);
					xb[u][1] = __ldg(xp + (s + U) * 8 + 1);
				}
			}
		}
	}
	if constexpr (MT == 1) {
		if (t == 0) {
			red[r][kg][0][g] = acc[0][0] + acc[1][0];
			red[r][kg][0][g + 8] = acc[0][2] + acc[1][2];
		}
	} else {
		red[r][kg][2 * t][g] = acc[0][0] + acc[1][0];
		red[r][kg][2 * t + 1][g] = acc[0][1] + acc[1][1];
		red[r][kg][2 * t][g + 8] = acc[0][2] + acc[1][2];
		red[r][kg][2 * t + 1][g + 8] = acc[0][3] + acc[1][3];
	}
	esc.stage(s_row, s_c, vdec);
	__syncthreads();
	for (int i = threadIdx.x; i < R * m * 16; i += NTHR) {
		const int rr = i / (m * 16), tk = (i / 16) % m, row = i & 15;
		float sum = 0.f;
#pragma unroll
		for (int q = 0; q < KS; ++q) sum += red[rr][q][tk][row];
		if constexpr (!HAS_SUB) sum += EscT::fix(s_row, s_c, rr, tk, row);
		else sum = EscT::fix(sum, s_row, s_c, rr, tk, row);
		y[(size_t)tk * n + (size_t)(rt0 + rr) * 16 + row] = __float2bfloat16(sum * oscale);
	}
	if constexpr (!TE) {
		asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	}
}
}
void pb_g1k_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m, int64_t n,
									 int64_t k, int64_t has_sub, int64_t te) {
	const int nc = (int)(k / 64);
	TORCH_CHECK(nc == 16 * 8 && n % 32 == 0 && m >= 1 && m <= 8, "pb_g1k: shape");
	auto st = at::cuda::getCurrentCUDAStream();
	const unsigned gd = (unsigned)(n / 32);
	if (te == 0) {
		if (!has_sub)
			pb::g1k<2, 16, 8, 2, 8, 0, 1, false, false><<<gd, 1024, 0, st>>>(
					(const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)y.data_ptr(), (const int2*)pt.data_ptr(),
					(float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u);
		else
			pb::g1k<2, 16, 8, 2, 8, 0, 1, true, false><<<gd, 1024, 0, st>>>(
					(const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)y.data_ptr(), (const int2*)pt.data_ptr(),
					(float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u);
	} else {
		if (!has_sub)
			pb::g1k<2, 16, 8, 2, 8, 0, 1, false, true><<<gd, 1024, 0, st>>>(
					(const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)y.data_ptr(), (const int2*)pt.data_ptr(),
					(float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u);
		else
			pb::g1k<2, 16, 8, 2, 8, 0, 1, true, true><<<gd, 1024, 0, st>>>(
					(const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)y.data_ptr(), (const int2*)pt.data_ptr(),
					(float)vdec, (float)oscale, nc, (int)m, (int)n, 0x87878787u, 0x38383838u);
	}
	TORCH_CHECK(cudaGetLastError() == cudaSuccess, "pb_g1k launch");
}
''',
])
_PJ_SRC = "".join([
r'''#define PJ_XCH 2
#define PJ_ESCD 1
#define PJ_XCH_MAXE 0
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
static bool g_pj_pdl = false;
static const __nv_bfloat16* g_pj_fold_w = nullptr;
static float* g_pj_fold_ssq = nullptr;
static int g_pj_fold_used = 0;
namespace pj {
''',
_MOEX_B10,
_MOEX_B1,
r'''				:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DINL void st_async_f4(unsigned addr_cluster, float4 v, unsigned bar_cluster) {
	asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
				:: "r"(addr_cluster), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar_cluster) : "memory");
}
DINL void cluster_arrive_rel() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DINL void cluster_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DINL void mbar_wait_cl(unsigned bar, unsigned phase) {
	asm volatile(
		"{\n.reg .pred p;\nWAITC_%=:\n"
		"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
		"@!p bra WAITC_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
''',
_MOEX_B14,
_MOEX_B7,
r'''DINL float4 ld_cluster_f4(unsigned addr) {
	float4 v;
	asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
				: "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
	return v;
}
''',
_MOEX_B32,
_MOEX_B6,
r'''template <int N> DINL void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> DINL void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }
''',
_MOEX_B4,
_MOEX_I18,
_MOEX_I16,
_MOEX_I14,
_MOEX_I12,
_MOEX_I11,
_MOEX_T9.substitute(V0=r'''DINL void wgmma_ss_n128(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
''', V1=r'''		: "l"(da), "l"(db), "r"(acc));
'''),
_MOEX_T9.substitute(V0=r'''DINL void wgmma_rs_n128(float* d, const unsigned* a, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
''', V1=r'''		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
'''),
_MOEX_T6.substitute(V0=r'''DINL void wgmma_ss_n256(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
''', V1=r'''		: "l"(da), "l"(db), "r"(acc));
'''),
_MOEX_T6.substitute(V0=r'''DINL void wgmma_rs_n256(float* d, const unsigned* a, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
''', V1=r'''		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
'''),
_MOEX_I19,
_MOEX_B22,
r'''DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
''',
_MOEX_I20,
r'''DINL float4 f4scale(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
''',
_MOEX_B18,
r'''template <int BT, int WF> __host__ __device__ constexpr int xe_bytes() { return WF ? MAXE * 8 + maxe_for<BT>() * BT * 16 : 0; }
template <int BT, int BN, int KPS, int WF = 0, int XT = KPS> __host__ __device__ constexpr int sst_bytes() {
	return KPS * (WF ? BN * 96 : BN * 128) + XT * BT * 128;
}
template <int BT, int CK> __host__ __device__ constexpr bool xch_on() { return PJ_XCH != 0 && CK > 1 && BT <= 32; }
template <int BT, int BN, int CK> __host__ __device__ constexpr int xch_recv() { return !xch_on<BT, CK>() ? 0 : PJ_XCH == 1 ? CK * BT * BN * 4 : (CK - 1) * BT * BN * 4; }
template <int BT, int CK> __host__ __device__ constexpr int xch_budget() { return (PJ_XCH == 2 && xch_on<BT, CK>()) ? 232448 - 2 * MAXST * 8 - 48 - 1024 : RING_BUDGET; }
template <int BT, int BN, int KPS, int WF = 0, int XT = KPS, int CKR = 1> __host__ __device__ constexpr int nst_for() {
	return (xch_budget<BT, CKR>() - xe_bytes<BT, WF>() - xch_recv<BT, BN, CKR>()) / sst_bytes<BT, BN, KPS, WF, XT>() > MAXST
		? MAXST : (xch_budget<BT, CKR>() - xe_bytes<BT, WF>() - xch_recv<BT, BN, CKR>()) / sst_bytes<BT, BN, KPS, WF, XT>();
}
template <int BT, int BN> __host__ __device__ constexpr int part_bytes() { return BT * (BN + PADF) * 4; }
template <int BT, int BN, int CK> __host__ __device__ constexpr int recv_bytes() {
	return 0 * CK;
}
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS> __host__ __device__ constexpr int areg_bytes() {
	return nst_for<BT, BN, KPS, WF, XT, CK>() * sst_bytes<BT, BN, KPS, WF, XT>() > part_bytes<BT, BN>() + recv_bytes<BT, BN, CK>()
		? nst_for<BT, BN, KPS, WF, XT, CK>() * sst_bytes<BT, BN, KPS, WF, XT>() : part_bytes<BT, BN>() + recv_bytes<BT, BN, CK>();
}
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS> __host__ __device__ constexpr int bar_off() {
	return areg_bytes<BT, BN, KPS, CK, WF, XT>() + xe_bytes<BT, WF>();
}
template <int BT, int BN, int KPS, int CK, int WF = 0, int XT = KPS> __host__ __device__ constexpr int smem_bytes() {
	return bar_off<BT, BN, KPS, CK, WF, XT>() + 2 * MAXST * 8 + 48 + xch_recv<BT, BN, CK>() + 1024;
}
template <int BT, int BN, int KPS, int CK, int SK, int MODE, int EPI = 0, int WF = 0, int TS = 0, int FOLD = 0>
__global__ void __launch_bounds__(384, 1) pj_gemm(const __grid_constant__ CUtensorMap tmx,
												 const __grid_constant__ CUtensorMap tmxe,
												 const char* __restrict__ wp,
												 void* __restrict__ outv,
												 float* __restrict__ ws,
												 unsigned* __restrict__ cnt,
												 int M, int N, int NKT, int NKX,
												 unsigned long long* __restrict__ tbuf,
												 const int* __restrict__ esc_rk, const float* __restrict__ esc_w,
												 const int* __restrict__ esc_off, float wscale, unsigned dm,
												 unsigned dc, const __nv_bfloat16* __restrict__ xg, int pdlw,
												 const __nv_bfloat16* __restrict__ fw, float* __restrict__ fssq) {
	static_assert(FOLD == 0 || (xch_on<BT, CK>() && BT * (BN / 4) == 256 && SK == 1 && EPI == 0),
								"pj fold: the DSMEM-exchange store, one 16-lane group per token row");
''',
_MOEX_B34,
r'''	static_assert(EPI != 2 || (KPS == 2 && WF == 0), "router EPI 2: (hi, lo) k-tile pair per stage");
	static_assert(nst_for<BT, BN, KPS, WF, (EPI == 2 ? 1 : KPS), CK>() >= 3,
				 "ring too shallow: a stage is released only after its consumer issues the next one (deadlock at 2)");
	constexpr int XT = EPI == 2 ? 1 : KPS;
	constexpr int NST = nst_for<BT, BN, KPS, WF, XT, CK>();
	constexpr int WKT = WF ? BN * 96 : BN * 128, XKT = BT * 128;
	constexpr int AREG = areg_bytes<BT, BN, KPS, CK, WF, XT>();
	constexpr int WSB = KPS * WKT, SST = WSB + XT * XKT;
	constexpr int BAROFF = bar_off<BT, BN, KPS, CK, WF, XT>();
	constexpr int PR = BN + PADF;
	constexpr int RW = PR / 4, QW = BN / 4;
	constexpr bool TSP = BN == 64 && TS == 1;
	constexpr int BTW = TSP ? BT / 2 : BT;
	constexpr bool ALT = BN == 64 && !TSP;
	constexpr int STEP = ALT ? 2 : 1;
	constexpr bool ESCD = PJ_ESCD != 0 && WF == 1 && BT <= 32 && BN == 64 && EPR == 0;
	constexpr int ESCD_MAXNE = 48;
''',
_MOEX_B36,
r'''	const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
	const int rt = blockIdx.x, tt = blockIdx.y, ks = blockIdx.z;
	const int nstg = NKT / KPS;
	const int sb = (int)(((long)nstg * ks) / S), se = (int)(((long)nstg * (ks + 1)) / S);
	const int KTS = se - sb;
	if (tid == 0) {
		for (int s = 0; s < NST; s++) {
			mbar_init(fullb + 8 * s, 1);
			mbar_init(emptyb + 8 * s, NCW);
		}
		mbar_init(recvb, 1);
		if (WF == 1) mbar_init(escb, 1);
		if (ESCD) mbar_init(recvb + 32, 1);
''',
_MOEX_B46,
r'''	__syncthreads();
	if (xch_on<BT, CK>()) cluster_arrive_rel();
	if (wg == 0) {
		reg_dec<40>();
		if (tid == 0) {
			asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmx) : "memory");
			const uint64_t pol = policy_evict_first();
			const char* wsrc = wp + ((size_t)rt * NKT + (size_t)sb * KPS) * WKT;
			const int t0 = tt * BT;
			int s = 0;
			unsigned ph = 0;
			int npre = 0;
			if (pdlw && MODE == 0 && EPI == 0) {
				npre = KTS < NST ? KTS : NST;
				if (PJ_FW > 0 && npre > PJ_FW) npre = PJ_FW;
				for (int i = 0; i < npre; i++) {
					mbar_expect_tx(fullb + 8 * i, SST);
					bulk_g2s(base + i * SST, wsrc + (size_t)i * WSB, WSB, fullb + 8 * i, pol);
				}
				asm volatile("griddepcontrol.wait;" ::: "memory");
				for (int i = 0; i < npre; i++) {
#pragma unroll
					for (int j = 0; j < KPS; j++)
						tma_2d(base + i * SST + WSB + j * XKT, &tmx, (((sb + i) * KPS + j) % NKX) * 64, t0, fullb + 8 * i);
				}
				s = npre == NST ? 0 : npre;
''',
_MOEX_B28,
r'''					bulk_g2s(st, wsrc + (size_t)i * WSB, WSB, fb, pol);
					if (++s == NST) { s = 0; ph ^= 1; }
					continue;
				}
				mbar_expect_tx(fb, MODE == 2 ? WSB : SST);
				bulk_g2s(st, wsrc + (size_t)i * WSB, WSB, fb, pol);
				if (MODE != 2) {
					if (EPI == 2) {
						tma_2d(st + WSB, &tmx, (sb + i) * 64, t0, fb);
					} else {
#pragma unroll
						for (int j = 0; j < KPS; j++)
							tma_2d(st + WSB + j * XKT, &tmx, (((sb + i) * KPS + j) % NKX) * 64, t0, fb);
					}
				}
				if (++s == NST) { s = 0; ph ^= 1; }
			}
		}
''',
_MOEX_T23.substitute(V0=r'''		if (WF == 1 && (tid >> 5) == 1) {
'''),
r'''		if constexpr (ESCD) {
			if (tid >= 32) named_bar_sync(4, 96);
			if (tid >= 64) {
				const int ne = esc_off[rt * S + ks + 1] - esc_off[rt * S + ks];
				if (ne > 0 && ne <= ESCD_MAXNE && PJ_ESCD != 2) {
					const int j = tid - 64;
					const int2* ED = reinterpret_cast<const int2*>(sm + AREG);
					const __nv_bfloat16* XB = reinterpret_cast<const __nv_bfloat16*>(sm + AREG + MAXE * 8);
					float* DW = reinterpret_cast<float*>(sm + AREG + MAXE * 8 + ESCD_MAXNE * BT * 16);
					const int* EDx = reinterpret_cast<const int*>(ED);
					unsigned long long msk = 0ull;
#pragma unroll 4
					for (int e = 0; e < ne; e++) msk |= (unsigned long long)((EDx[2 * e] >> 16) == j) << e;
					mbar_wait(escb, 0);
#pragma unroll 1
					for (int t0 = 0; t0 < BT; t0 += 8) {
						float d[8];
#pragma unroll
						for (int t = 0; t < 8; t++) d[t] = 0.f;
						unsigned long long mm = msk;
						while (mm) {
							const int e = __ffsll((long long)mm) - 1;
							mm &= mm - 1ull;
							const int2 de = ED[e];
							const float wv = __int_as_float(de.y);
#pragma unroll
							for (int t = 0; t < 8; t++) {
								const float xv = __bfloat162float(XB[(e * BT + t0 + t) * 8 + (de.x & 7)]);
								d[t] += fmaf(wv, xv, -3.0517578125e-05f * xv);
							}
						}
#pragma unroll
						for (int t = 0; t < 8; t++) DW[(t0 + t) * BN + j] = d[t];
					}
				}
				named_bar_sync(5, 64);
				if (tid == 64) {
					mbar_arrive(recvb + 32);
				}
			}
		}
''',
_MOEX_T28.substitute(V0=r'''			named_bar_sync(2, 96);
'''),
r'''		__syncwarp();
		if (CK > 1) { if (xch_on<BT, CK>()) cluster_wait_acq(); else { cluster_sync_all(); cluster_sync_all(); } }
		return;
	}
	reg_inc<232>();
	const int cw = wg - 1;
	const int ctid = tid - 128;
	const int ne_c = ESCD ? esc_off[rt * S + ks + 1] - esc_off[rt * S + ks] : 0;
	const bool dla = ESCD && PJ_ESCD != 2 && ne_c > 0 && ne_c <= ESCD_MAXNE;
	const unsigned arow = BN == 128 ? (unsigned)cw * 8192u : 0u;
	const unsigned xoffw = TSP ? (unsigned)cw * (BT / 2) * 128u : 0u;
	float acc[BTW / 2];
#pragma unroll
	for (int i = 0; i < BTW / 2; i++) acc[i] = 0.f;
	if constexpr (WF == 1) {
		const unsigned rowoff = (unsigned)(((BN == 128 ? cw * 4 : 0) + ((tid >> 5) & 3)) * 1536 + lane * 16);
		unsigned bA[16 * KPS], bB[16 * KPS];
		int ps = -1;
#define PJ_RS_STAGE(I, BK) \
				{ \
						const int s_ = (I) % NST; \
						mbar_wait(fullb + 8 * s_, (unsigned)((I) / NST) & 1u); \
						const unsigned st_ = base + s_ * SST; \
						_Pragma("unroll") \
						for (int j = 0; j < KPS; j++) { \
								const unsigned wa = st_ + j * WKT + rowoff; \
								const uint4 p0 = lds128(wa), p1 = lds128(wa + 512), p2 = lds128(wa + 1024); \
								g12_dec(p0.x, p0.y, p2.x, dm, dc, BK + 16 * j + 0); \
								g12_dec(p0.z, p0.w, p2.y, dm, dc, BK + 16 * j + 4); \
								g12_dec(p1.x, p1.y, p2.z, dm, dc, BK + 16 * j + 8); \
								g12_dec(p1.z, p1.w, p2.w, dm, dc, BK + 16 * j + 12); \
						} \
						_Pragma("unroll") \
						for (int r_ = 0; r_ < 16 * KPS; r_++) fence_u(BK[r_]); \
						wg_fence(); \
						_Pragma("unroll") \
						for (int j = 0; j < KPS; j++) { \
								_Pragma("unroll") \
								for (int q = 0; q < 4; q++) \
										wgmma_rs_bt<BTW>(acc, BK + 16 * j + 4 * q, desc_sw128(st_ + WSB + j * XKT + xoffw + q * 32), \
																		(ps >= 0 || j > 0 || q > 0) ? 1 : 0); \
						} \
						wg_commit(); \
						wg_wait<1>(); \
						if (ps >= 0 && lane == 0) mbar_arrive(emptyb + 8 * ps); \
						ps = s_; \
				}
		int i = ALT ? cw : 0;
		for (; i + STEP < KTS; i += 2 * STEP) {
			PJ_RS_STAGE(i, bA)
			PJ_RS_STAGE(i + STEP, bB)
		}
		if (i < KTS) PJ_RS_STAGE(i, bA)
#undef PJ_RS_STAGE
		wg_wait<0>();
''',
_MOEX_B17,
r'''									 desc_sw128(st + WSB + (EPI == 2 ? 0 : j) * XKT + xoffw + q * 32),
									(ps >= 0 || j > 0 || q > 0) ? 1 : 0);
				}
				wg_commit();
				wg_wait<1>();
				if (ps >= 0 && lane == 0) mbar_arrive(emptyb + 8 * ps);
				ps = s;
			} else {
				if (lane == 0) mbar_arrive(emptyb + 8 * s);
			}
		}
		if (MODE == 0 || MODE == 4 || MODE == 5) wg_wait<0>();
	}
	named_bar_sync(1, 256);
	float* P = reinterpret_cast<float*>(sm);
	{
		const int r0 = (BN == 128 ? cw * 64 : 0) + ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
		const int tw0 = TSP ? cw * BTW : 0;
		if constexpr (ALT && ESCD) {
			float dv[BTW / 2];
#pragma unroll
			for (int i = 0; i < BTW / 2; i++) dv[i] = 0.f;
			if (cw == 1) {
#pragma unroll
				for (int j = 0; j < BTW / 8; j++)
#pragma unroll
					for (int h = 0; h < 2; h++)
#pragma unroll
						for (int e = 0; e < 2; e++)
							P[(tw0 + 8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
			} else if (dla) {
				const float* DL = reinterpret_cast<const float*>(sm + AREG + MAXE * 8 + ESCD_MAXNE * BT * 16);
				mbar_wait(recvb + 32, 0);
#pragma unroll
				for (int j = 0; j < BTW / 8; j++)
#pragma unroll
					for (int h = 0; h < 2; h++)
#pragma unroll
						for (int e = 0; e < 2; e++)
							dv[4 * j + 2 * h + e] = DL[(tw0 + 8 * j + 2 * c + e) * BN + r0 + 8 * h];
			}
			named_bar_sync(1, 256);
			if (cw == 0) {
#pragma unroll
				for (int j = 0; j < BT / 8; j++)
#pragma unroll
					for (int h = 0; h < 2; h++)
#pragma unroll
						for (int e = 0; e < 2; e++) {
							const int idx = (8 * j + 2 * c + e) * PR + r0 + 8 * h;
							const int k = 4 * j + 2 * h + e;
							P[idx] = (P[idx] + dv[k]) + acc[k];
						}
			}
		} else {
			if (!ALT || cw == 1) {
				if constexpr (ESCD) {
					const float* DL = reinterpret_cast<const float*>(sm + AREG + MAXE * 8 + ESCD_MAXNE * BT * 16);
					float dv[BTW / 2];
#pragma unroll
					for (int i = 0; i < BTW / 2; i++) dv[i] = 0.f;
					if (dla) {
						mbar_wait(recvb + 32, 0);
#pragma unroll
						for (int j = 0; j < BTW / 8; j++)
#pragma unroll
							for (int h = 0; h < 2; h++)
#pragma unroll
								for (int e = 0; e < 2; e++)
									dv[4 * j + 2 * h + e] = DL[(tw0 + 8 * j + 2 * c + e) * BN + r0 + 8 * h];
					}
#pragma unroll
					for (int j = 0; j < BTW / 8; j++)
#pragma unroll
						for (int h = 0; h < 2; h++)
#pragma unroll
							for (int e = 0; e < 2; e++)
								P[(tw0 + 8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e] + dv[4 * j + 2 * h + e];
				} else {
#pragma unroll
					for (int j = 0; j < BTW / 8; j++)
#pragma unroll
						for (int h = 0; h < 2; h++)
#pragma unroll
							for (int e = 0; e < 2; e++)
								P[(tw0 + 8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
				}
			}
			if (ALT) {
				named_bar_sync(1, 256);
				if (cw == 0) {
#pragma unroll
					for (int j = 0; j < BT / 8; j++)
#pragma unroll
						for (int h = 0; h < 2; h++)
#pragma unroll
							for (int e = 0; e < 2; e++)
								P[(8 * j + 2 * c + e) * PR + r0 + 8 * h] += acc[4 * j + 2 * h + e];
				}
			}
		}
	}
''',
_MOEX_T22.substitute(V0=r'''	if (WF == 1 && !(ESCD && ne_c <= ESCD_MAXNE)) {
''', V1=r'''		const __nv_bfloat16* XB = reinterpret_cast<const __nv_bfloat16*>(sm + AREG + MAXE * 8);
''', V2=r'''				const float xv = __bfloat162float(XB[(e * BT + t) * 8 + (d.x & 7)]);
''', V3=r'''				const float xv = __bfloat162float(XB[(e * BT + t) * 8 + (d.x & 7)]);
'''),
r'''	const float4* P4 = reinterpret_cast<const float4*>(P);
	__nv_bfloat16* orow = out + (size_t)rt * BN;
''',
_MOEX_I27,
r'''	if (CK > 1) {
	 if constexpr (xch_on<BT, CK>()) {
		named_bar_sync(1, 256);
		cluster_wait_acq();
		const unsigned zr = cluster_ctarank();
		constexpr unsigned SLOTOFF = (unsigned)BAROFF + 2u * MAXST * 8u + 48u;
		constexpr int PBX = BT * BN * 4;
		if (zr != 0) {
			const unsigned dst = mapa_u32(base + SLOTOFF + (unsigned)((zr - 1) * PBX), 0u);
			const unsigned bar = mapa_u32(recvb, 0u);
			for (int u = ctid; u < BT * QW; u += 256) st_async_f4(dst + 16u * u, P4[(u / QW) * RW + u % QW], bar);
			return;
		}
		if (ctid == 0) mbar_expect_tx(recvb, (unsigned)((CK - 1) * PBX));
		constexpr int NP4 = (BT * QW + 255) / 256;
		float4 vp[NP4];
#pragma unroll
		for (int q = 0; q < NP4; q++) {
			const int u = ctid + q * 256;
			if (u < BT * QW) vp[q] = P4[(u / QW) * RW + u % QW];
		}
		mbar_wait_cl(recvb, 0);
		if constexpr (EPI == 0 && SK == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		const float4* slots = reinterpret_cast<const float4*>(sm + SLOTOFF);
#pragma unroll
		for (int q = 0; q < NP4; q++) {
			const int u = ctid + q * 256;
			if (u < BT * QW) {
				float4 v = vp[q];
#pragma unroll
				for (int r = 1; r < CK; r++) v = f4add(v, slots[(r - 1) * (BT * QW) + u]);
				const int tg = tt * BT + u / QW;
				if constexpr (FOLD != 0) {
					const float4 s = f4scale(v, wscale);
					const float b0 = __bfloat162float(__float2bfloat16(s.x)), b1 = __bfloat162float(__float2bfloat16(s.y));
					const float b2 = __bfloat162float(__float2bfloat16(s.z)), b3 = __bfloat162float(__float2bfloat16(s.w));
					float q2 = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
					const uint2 wr = *reinterpret_cast<const uint2*>(fw + rt * BN + 4 * (u % QW));
					const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
					const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
					if (tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), make_float4(b0 * w01.x, b1 * w01.y, b2 * w23.x, b3 * w23.y));
#pragma unroll
					for (int o = 8; o >= 1; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
					if ((ctid & 15) == 0 && tg < M) atomicAdd(fssq + tg, q2);
				} else {
				if (tg < M) store_bf16x4(orow + (size_t)tg * N + 4 * (u % QW), f4scale(v, wscale));
				}
			}
		}
		return;
	 }
''',
_MOEX_B16,
r'''														: make_float4(0.f, 0.f, 0.f, 0.f);
			}
#pragma unroll
''',
_MOEX_B20,
r'''		if constexpr (EPI == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
''',
_MOEX_B49,
_MOEX_B35,
_MOEX_B47,
r'''	if (ctid == 0) {
		const unsigned old = atom_add_release_gpu(cnt + tile, 1u);
		const unsigned target = old - old % (unsigned)SK + (unsigned)SK;
		while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
	}
	named_bar_sync_d(1, 256);
''',
_MOEX_B13,
r'''}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
''',
_MOEX_T15.substitute(V0=r'''static PFN_cuTensorMapEncodeTiled_v12000 pj_encode_fn() {
''', V1=r'''		TORCH_CHECK(p != nullptr, "pj: cuTensorMapEncodeTiled unavailable");
'''),
r'''template <int BT, int BN, int KPS, int CK, int SK, int EPI, int WF, int TS, int FOLD = 0>
static void pj_run(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& ws,
				 torch::Tensor& cnt, const torch::Tensor& erk, const torch::Tensor& ew, const torch::Tensor& eoff,
				 double wscale, const __nv_bfloat16* fw = nullptr, float* fssq = nullptr) {
	const int M = (int)x.size(0), KX = (int)x.size(1), N = (int)out.size(1);
	const int NKT = (int)wp.size(1), NKX = KX / 64;
	TORCH_CHECK(N % BN == 0 && KX % 64 == 0 && NKT % KPS == 0 && (NKT / KPS) >= CK * SK, "pj: shape");
	TORCH_CHECK(EPI >= 1 ? NKT == 2 * NKX : NKT == NKX, "pj: K");
	TORCH_CHECK(EPI >= 1 || SK == 1 || (size_t)(N / BN) * ((M + BT - 1) / BT) * SK * BT * BN <= (size_t)ws.numel(),
				"pj: ws");
	TORCH_CHECK((SK == 1 && EPI == 0) || (N / BN) * ((M + BT - 1) / BT) <= 2048, "pj: cnt");
	CUtensorMap tm, tme;
	cuuint64_t gdim[2] = {(cuuint64_t)KX, (cuuint64_t)M};
	cuuint64_t gstr[1] = {(cuuint64_t)KX * 2};
	cuuint32_t box[2] = {64, (cuuint32_t)BT};
	cuuint32_t es[2] = {1, 1};
	CUresult r = pj_encode_fn()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, box, es,
								CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
								CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "pj: tensor map encode failed ", (int)r);
	tme = tm;
	if (WF == 1) {
		cuuint32_t boxe[2] = {8, (cuuint32_t)BT};
		r = pj_encode_fn()(&tme, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, boxe, es,
						 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
						 CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
		TORCH_CHECK(r == CUDA_SUCCESS, "pj: escape tensor map encode failed ", (int)r);
	}
	TORCH_CHECK(WF == 0 || eoff.numel() == (N / BN) * CK * SK + 1, "pj: escape offsets");
	auto fn = pj::pj_gemm<BT, BN, KPS, CK, SK, 0, EPI, WF, TS, FOLD>;
	constexpr int smem = pj::smem_bytes<BT, BN, KPS, CK, WF, (EPI == 2 ? 1 : KPS)>();
	static bool set = false;
	if (!set) {
		TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
					"pj: smem attribute");
		set = true;
	}
''',
_MOEX_B44,
r'''	attr[0].val.clusterDim.x = 1;
	attr[0].val.clusterDim.y = 1;
	attr[0].val.clusterDim.z = CK;
	cfg.attrs = attr;
	const int pdl_now = g_pj_pdl ? 1 : 0;
	g_pj_pdl = false;
	attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[1].val.programmaticStreamSerializationAllowed = 1;
	cfg.numAttrs = 1 + pdl_now;
	const cudaError_t e = cudaLaunchKernelEx(&cfg, fn, tm, tme, (const char*)wp.data_ptr(), out.data_ptr(),
											ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(), M, N, NKT, NKX,
											(unsigned long long*)nullptr, erk.data_ptr<int>(), ew.data_ptr<float>(),
											eoff.data_ptr<int>(), (float)wscale, 0x87878787u, 0x38383838u,
											(const __nv_bfloat16*)x.data_ptr(), pdl_now, fw, fssq);
	TORCH_CHECK(e == cudaSuccess, "pj: launch failed ", cudaGetErrorString(e));
}
void pj_pdl_next() { g_pj_pdl = true; }
void pj_fold_next(torch::Tensor w, torch::Tensor ssq) {
	g_pj_fold_w = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
	g_pj_fold_ssq = ssq.data_ptr<float>();
	g_pj_fold_used = 0;
}
int64_t pj_fold_used() { const int u = g_pj_fold_used; g_pj_fold_w = nullptr; g_pj_fold_ssq = nullptr; g_pj_fold_used = 0; return u; }
void pj_launch(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
			 torch::Tensor erk, torch::Tensor ew, torch::Tensor eoff, double wscale, int64_t cfg_id) {
	switch (cfg_id) {
		case 1:
			if (g_pj_fold_w != nullptr) {
				TORCH_CHECK(x.size(0) <= 32 && out.is_contiguous(), "pj fold: T <= 32, contiguous y");
				const __nv_bfloat16* fw_ = g_pj_fold_w; float* fs_ = g_pj_fold_ssq;
				g_pj_fold_w = nullptr; g_pj_fold_ssq = nullptr; g_pj_fold_used = 1;
				pj_run<16, 64, 4, 2, 1, 0, 1, 0, 1>(x, wp, out, ws, cnt, erk, ew, eoff, wscale, fw_, fs_);
			} else pj_run<16, 64, 4, 2, 1, 0, 1, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale);
			break;
		case 2: pj_run<16, 64, 2, 3, 1, 0, 1, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
		case 3: pj_run<16, 64, 4, 1, 1, 0, 1, 0>(x, wp, out, ws, cnt, erk, ew, eoff, wscale); break;
		default: TORCH_CHECK(false, "pj: unknown cfg ", cfg_id);
	}
}
''',
])
_PK_SRC = "".join([
r'''#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace pk {
''',
_MOEX_B10,
r'''DINL void mbar_arrive(unsigned bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_arrive_remote(unsigned bar_cluster) {
	asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
	asm volatile(
		"{\n.reg .pred p;\nWAIT_%=:\n"
		"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
		"@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
''',
_MOEX_B41,
r'''DINL void tma_2d_mc(unsigned dst, const CUtensorMap* map, int c0, int c1, unsigned bar, unsigned short mask) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
				 " [%0], [%1, {%2, %3}], [%4], %5;"
				 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
DINL void tma_store_2d(const CUtensorMap* map, unsigned src, int c0, int c1) {
	asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
				 :: "l"((uint64_t)map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
DINL void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DINL void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DINL void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
''',
_MOEX_B7,
_MOEX_B32,
r'''DINL unsigned ld_acquire_gpu(const unsigned* p) {
	unsigned v;
	asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
	return v;
}
template <int N> DINL void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> DINL void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }
DINL void wg_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DINL void stmatrix_x4(unsigned addr, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
				 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DINL unsigned pack_bf16(float a, float b) {
	__nv_bfloat162 v = __floats2bfloat162_rn(a, b);
	return *reinterpret_cast<unsigned*>(&v);
}
DINL uint64_t desc_sw128(unsigned saddr) {
	return (uint64_t)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
''',
_MOEX_T9.substitute(V0=r'''DINL void wgmma_ss_n128(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
''', V1=r'''		: "l"(da), "l"(db), "r"(acc));
'''),
r'''template <int BN> DINL void wgmma_bn(float* d, uint64_t da, uint64_t db, int acc) {
	static_assert(BN == 128, "lv: BN 128 only");
	wgmma_ss_n128(d, da, db, acc);
}
constexpr int TT = 128;
constexpr int SMEM_MAX = 232448 - 1024 - 256;
template <int BN, int KPS> __host__ __device__ constexpr int stage_bytes() { return KPS * (TT + BN) * 128; }
template <int BN, int KPS> __host__ __device__ constexpr int nst_for() {
	return SMEM_MAX / stage_bytes<BN, KPS>() > 8 ? 8 : SMEM_MAX / stage_bytes<BN, KPS>();
}
template <int BN, int KPS> __host__ __device__ constexpr int smem_bytes() {
	return nst_for<BN, KPS>() * stage_bytes<BN, KPS>() + 1024 + 256;
}
template <int BN, int MC, int MODE, int KPS = 1, int FENCE = 0>
__global__ void __launch_bounds__(384, 1) pk_gemm(const __grid_constant__ CUtensorMap tmx,
												  const __grid_constant__ CUtensorMap tmw,
												  const __grid_constant__ CUtensorMap tmo,
												  float* __restrict__ ws, unsigned* __restrict__ cnt,
												  int M, int N, int NKT, int S,
												  unsigned long long* __restrict__ tbuf) {
	constexpr int XB = TT * 128, WB = BN * 128, SB = stage_bytes<BN, KPS>(), WH = WB / MC;
	constexpr int NST = nst_for<BN, KPS>();
	constexpr int NJ = BN / 8;
	constexpr int NCH = (BN + 63) / 64;
	static_assert(NST >= 3, "ring");
	static_assert(MC == 1 || MC == 2, "cluster");
	static_assert(BN % (8 * MC) == 0, "W half box rows");
	static_assert(BN % 64 == 0, "64-column TMA store chunks must not cross into the next tile");
	extern __shared__ char smem_raw[];
	const unsigned sraw = smem_u32(smem_raw);
	const unsigned base = (sraw + 1023u) & ~1023u;
	const unsigned fullb = base + NST * SB, emptyb = fullb + 8 * NST, infob = emptyb + 8 * NST;
	unsigned* info = reinterpret_cast<unsigned*>(smem_raw + (infob - sraw));
	const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
	const int tn = blockIdx.x, tm = blockIdx.y, ks = blockIdx.z;
	const int n0 = tn * BN, m0 = tm * TT;
	const int nsg = NKT / KPS, sg0 = (nsg * ks) / S, nk = (nsg * (ks + 1)) / S - sg0, kt0 = sg0 * KPS;
	const unsigned crank = MC > 1 ? cluster_ctarank() : 0u;
	if (tid == 0) {
		for (int s = 0; s < NST; s++) {
			mbar_init(fullb + 8 * s, 1);
			mbar_init(emptyb + 8 * s, 8 * MC);
		}
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	if (MC > 1) cluster_sync_all(); else __syncthreads();
	if (wg == 0) {
		reg_dec<40>();
		if (tid == 0) {
			asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmx) : "memory");
			asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmw) : "memory");
			for (int i = 0; i < nk; i++) {
				const int s = i % NST;
				if (i >= NST) mbar_wait(emptyb + 8 * s, ((i / NST) & 1) ^ 1);
				const unsigned fb = fullb + 8 * s, st = base + s * SB;
				if (MODE == 4) { mbar_arrive(fb); continue; }
				mbar_expect_tx(fb, SB);
				for (int j = 0; j < KPS; j++) {
					const int kc = (kt0 + i * KPS + j) * 64;
					tma_2d(st + j * XB, &tmx, kc, m0, fb);
					if (MC > 1) tma_2d_mc(st + KPS * XB + j * WB + crank * WH, &tmw, kc, n0 + (int)crank * (BN / MC), fb,
										  (unsigned short)3);
					else tma_2d(st + KPS * XB + j * WB, &tmw, kc, n0, fb);
				}
			}
		}
		__syncwarp();
		if (MC > 1) cluster_sync_all();
		return;
	}
	reg_inc<232>();
	const int c = wg - 1, warp = (tid >> 5) & 3, gw = c * 4 + warp;
	const int ctid = tid & 127;
	if (ctid == 0 && c == 0) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmo) : "memory");
	float acc[BN / 2];
	const unsigned peer = MC > 1 ? (crank ^ 1u) : 0u;
	for (int i = 0; i < nk; i++) {
		const int s = i % NST;
		mbar_wait(fullb + 8 * s, (i / NST) & 1);
		const unsigned xs = base + s * SB + c * 64 * 128, wsm = base + s * SB + KPS * XB;
		wg_fence();
#pragma unroll
		for (int j = 0; j < KPS; j++) {
#pragma unroll
			for (int q = 0; q < 4; q++)
				wgmma_bn<BN>(acc, desc_sw128(xs + j * XB + q * 32), desc_sw128(wsm + j * WB + q * 32),
							 (i | j | q) ? 1 : 0);
		}
		wg_commit();
		wg_wait<1>();
		if (i > 0 && lane == 0) {
			const unsigned eb = emptyb + 8 * ((i - 1) % NST);
			mbar_arrive(eb);
			if (MC > 1) mbar_arrive_remote(mapa_u32(eb, peer));
		}
	}
	wg_wait<0>();
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (lane == 0 && nk > 0) {
		const unsigned eb = emptyb + 8 * ((nk - 1) % NST);
		mbar_arrive(eb);
		if (MC > 1) mbar_arrive_remote(mapa_u32(eb, peer));
	}
	if (nk == 0) {
#pragma unroll
		for (int j = 0; j < BN / 2; j++) acc[j] = 0.f;
	}
	const int tile = tm * gridDim.x + tn;
	const bool owner = (gw % S) == ks || MODE == 7;
	if (S > 1 && MODE != 7) {
		if (!owner) {
			float4* dst = reinterpret_cast<float4*>(ws) + (((size_t)tile * 8 + gw) * S + ks) * (NJ * 32) + lane;
#pragma unroll
			for (int j = 0; j < NJ; j++)
				__stcg(dst + j * 32, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
			if (FENCE) __threadfence();
		}
		named_bar_sync(1, 256);
		if (tid == 128) {
			const unsigned old = atom_add_release_gpu(cnt + tile, 1u);
			info[0] = old - old % (unsigned)S + (unsigned)S;
		}
		named_bar_sync_d(1, 256);
		if (owner) {
			const unsigned target = info[0];
			if (lane == 0)
				while ((int)(ld_acquire_gpu(cnt + tile) - target) < 0) { }
			__syncwarp();
			const float4* src = reinterpret_cast<const float4*>(ws) + ((size_t)tile * 8 + gw) * S * (NJ * 32) + lane;
			for (int r = 0; r < S; r++) {
				if (r == ks) continue;
				const float4* p = src + (size_t)r * (NJ * 32);
#pragma unroll
				for (int j = 0; j < NJ; j++) {
					const float4 v = __ldcg(p + j * 32);
					acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
				}
			}
		}
	}
	if (S == 1 || MODE == 7) named_bar_sync(1, 256);
	if (owner && MODE != 6 && m0 + gw * 16 < M) {
		const unsigned stg = base + gw * (NCH * 2048);
#pragma unroll
		for (int cc = 0; cc < NCH; cc++) {
#pragma unroll
			for (int jj = 0; jj < 4; jj++) {
				const int j0 = cc * 8 + 2 * jj;
				if (j0 < NJ) {
					const unsigned r0 = pack_bf16(acc[4 * j0 + 0], acc[4 * j0 + 1]);
					const unsigned r1 = pack_bf16(acc[4 * j0 + 2], acc[4 * j0 + 3]);
					const unsigned r2 = j0 + 1 < NJ ? pack_bf16(acc[4 * j0 + 4], acc[4 * j0 + 5]) : 0u;
					const unsigned r3 = j0 + 1 < NJ ? pack_bf16(acc[4 * j0 + 6], acc[4 * j0 + 7]) : 0u;
					const int mi = lane >> 3, row = (mi & 1) * 8 + (lane & 7);
					const int u = 2 * jj + (mi >> 1);
					stmatrix_x4(stg + cc * 2048 + row * 128 + ((u ^ (row & 7)) << 4), r0, r1, r2, r3);
				}
			}
		}
		fence_async_smem();
		__syncwarp();
		if (lane == 0) {
#pragma unroll
			for (int cc = 0; cc < NCH; cc++)
				if (n0 + cc * 64 < N) tma_store_2d(&tmo, stg + cc * 2048, n0 + cc * 64, m0 + gw * 16);
			bulk_commit();
			bulk_wait0();
		}
	}
	if (MC > 1) cluster_sync_all();
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
''',
_MOEX_T15.substitute(V0=r'''static PFN_cuTensorMapEncodeTiled_v12000 pk_encode_fn() {
''', V1=r'''		TORCH_CHECK(p != nullptr, "pk: cuTensorMapEncodeTiled unavailable");
'''),
r'''static CUtensorMap pk_map(const torch::Tensor& t, int rows, int cols, int brows) {
	CUtensorMap m;
	cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
	cuuint64_t gstr[1] = {(cuuint64_t)cols * 2};
	cuuint32_t box[2] = {64, (cuuint32_t)brows};
	cuuint32_t es[2] = {1, 1};
	const CUresult r = pk_encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), gdim, gstr, box, es,
									  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
									  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "pk: tensor map encode failed ", (int)r);
	return m;
}
template <int BN, int MC>
static void pk_run(const torch::Tensor& x, const torch::Tensor& w, torch::Tensor& out, torch::Tensor& ws,
				   torch::Tensor& cnt, int S) {
	const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
	const int ntn = N / BN, ntm = (M + 127) / 128;
	TORCH_CHECK(w.size(1) == K && out.size(0) == M && out.size(1) == N && N % BN == 0 && K % 64 == 0, "pk: shape");
	TORCH_CHECK(ntm == MC && ntn * ntm * S <= 132 && (K / 64) >= S, "pk: grid");
	TORCH_CHECK(S == 1 || (size_t)ntn * ntm * 8 * S * 16 * BN <= (size_t)ws.numel(), "pk: ws");
	TORCH_CHECK(ntn * ntm <= cnt.numel(), "pk: cnt");
	const CUtensorMap tx = pk_map(x, M, K, 128), tw = pk_map(w, N, K, BN / MC), to = pk_map(out, M, N, 16);
	auto fn = pk::pk_gemm<BN, MC, 0, 1>;
	constexpr int smem = pk::smem_bytes<BN, 1>();
	static bool set = false;
	if (!set) {
		TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
					"pk: smem attribute");
		set = true;
	}
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(ntn, ntm, S);
	cfg.blockDim = dim3(384);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = 1;
	attr[0].val.clusterDim.y = MC;
	attr[0].val.clusterDim.z = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 1;
	const cudaError_t e = cudaLaunchKernelEx(&cfg, fn, tx, tw, to, ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
											 M, N, K / 64, S, (unsigned long long*)nullptr);
	TORCH_CHECK(e == cudaSuccess, "pk: launch failed ", cudaGetErrorString(e));
}
void pk_launch(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t bn,
			   int64_t s) {
	const bool two = x.size(0) > 128;
	TORCH_CHECK(bn == 128 && two, "pk: BN 128, m > 128");
	pk_run<128, 2>(x, w, out, ws, cnt, (int)s);
}
''',
])
_RTK_SRC = "".join([
r'''#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
namespace rt {
''',
_MOEX_B10,
_MOEX_B1,
r'''				:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DINL void bulk_g2s_nohint(unsigned dst, const void* src, unsigned bytes, unsigned bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
				:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
''',
_MOEX_B14,
r'''DINL void named_bar_sync(int id, int n) { asm volatile("barrier.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL void named_bar_arrive(int id, int n) { asm volatile("barrier.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
''',
_MOEX_B6,
_MOEX_B8,
_MOEX_I17,
_MOEX_I13,
_MOEX_T9.substitute(V0=r'''DINL void wgmma_n128(float* d, uint64_t da, uint64_t db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
''', V1=r'''		: "l"(da), "l"(db), "r"(1));
'''),
_MOEX_T6.substitute(V0=r'''DINL void wgmma_n256(float* d, uint64_t da, uint64_t db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
''', V1=r'''		: "l"(da), "l"(db), "r"(1));
'''),
_MOEX_B9,
r'''template <int T, int S> __host__ __device__ constexpr int wg_smem() { return wg_baroff<T, S>() + 512 + 1024; }
template <int T, int S, int PDL>
__global__ void __launch_bounds__(256, 1) rwg_k(const __grid_constant__ CUtensorMap tmx, const char* __restrict__ wp,
											 float* __restrict__ out, unsigned* __restrict__ cnt, int M) {
	constexpr int E = 64, WSB = 16384;
	constexpr int SST = wg_sst<T>();
	constexpr int NST = wg_nst<T, S>();
	constexpr int KTS = NKT / S;
	constexpr int BAROFF = wg_baroff<T, S>();
	constexpr int PR = E + PADF, RW = PR / 4, QW = E / 4;
	static_assert(NKT % S == 0 && NST >= 1 && NST <= 32, "S");
	static_assert(T == 8 || T == 16 || T == 32 || T == 64 || T == 128 || T == 256, "T");
	extern __shared__ char smem_raw[];
	const unsigned sraw = smem_u32(smem_raw);
	const unsigned base = (sraw + 1023u) & ~1023u;
	char* sm = smem_raw + (base - sraw);
	const unsigned fullb = base + BAROFF, emptyb = fullb + 8 * 32;
	unsigned* gen_s = reinterpret_cast<unsigned*>(sm + BAROFF + 8 * 64);
	const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
	const int et = blockIdx.x, tt = blockIdx.y, ks = blockIdx.z;
	const int tile = tt * gridDim.x + et;
	if constexpr ((PDL & 2) != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid == 0) {
		for (int s = 0; s < NST; s++) {
			mbar_init(fullb + 8 * s, 1);
			mbar_init(emptyb + 8 * s, 4);
		}
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	if (wg == 0) {
		if (tid == 0) {
			asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmx) : "memory");
			const uint64_t pol = policy_evict_first();
			const char* wsrc = wp + ((size_t)et * NKT + (size_t)ks * KTS) * WSB;
			int s = 0;
			unsigned ph = 0;
			int i0 = 0;
			if constexpr ((PDL & 1) != 0) {
				constexpr int NPA = KTS < NST ? KTS : NST, NPL = (PDL >> 4) & 15;
				constexpr int NPRE = NPL == 0 ? NPA : NPL == 15 ? 0 : (NPL < NPA ? NPL : NPA);
				for (int i = 0; i < NPRE; i++) {
					mbar_expect_tx(fullb + 8 * i, SST);
					if constexpr (T == 64 && S == 8) bulk_g2s_nohint(base + i * SST, wsrc + (size_t)i * WSB, WSB, fullb + 8 * i);
					else bulk_g2s(base + i * SST, wsrc + (size_t)i * WSB, WSB, fullb + 8 * i, pol);
				}
				asm volatile("griddepcontrol.wait;" ::: "memory");
				for (int i = 0; i < NPRE; i++) tma_2d(base + i * SST + WSB, &tmx, (ks * KTS + i) * 64, tt * T, fullb + 8 * i);
				i0 = NPRE;
				s = NPRE % NST;
				ph = (unsigned)(NPRE / NST) & 1u;
			}
			for (int i = i0; i < KTS; i++) {
				if (i >= NST) mbar_wait(emptyb + 8 * s, ph ^ 1);
				const unsigned st = base + s * SST, fb = fullb + 8 * s;
				mbar_expect_tx(fb, SST);
				if constexpr (T == 64 && S == 8) bulk_g2s_nohint(st, wsrc + (size_t)i * WSB, WSB, fb);
				else bulk_g2s(st, wsrc + (size_t)i * WSB, WSB, fb, pol);
				tma_2d(st + WSB, &tmx, (ks * KTS + i) * 64, tt * T, fb);
				if (++s == NST) { s = 0; ph ^= 1; }
			}
		} else if (tid >= 32) {
			if (tid == 32) *gen_s = atomicAdd(cnt + tile, 1u) / (unsigned)S;
			named_bar_sync(2, 96);
			const unsigned g = *gen_s;
			if (ks == 0) {
				const int rows = min(T, M - tt * T);
				for (int u = tid - 32; u < rows * QW; u += 96)
					*reinterpret_cast<float4*>(out + (size_t)(tt * T + u / QW) * RNE + et * E + 4 * (u % QW)) =
						make_float4(0.f, 0.f, 0.f, 0.f);
				named_bar_sync(2, 96);
				if (tid == 32) st_release_gpu(cnt + CNT_FLAG + tile, g + 1u);
			}
			if (tid == 32) {
				while ((int)(ld_acquire_gpu(cnt + CNT_FLAG + tile) - (g + 1u)) < 0) { }
			}
			named_bar_arrive(3, 96 + 128);
		}
		return;
	}
	const int ctid = tid - 128;
	float acc[T / 2];
#pragma unroll
	for (int i = 0; i < T / 2; i++) acc[i] = 0.f;
	wg_fence_acc<T / 2>(acc);
	{
		int ps = -1;
		for (int i = 0; i < KTS; i++) {
			const int s = i % NST;
			mbar_wait(fullb + 8 * s, (unsigned)(i / NST) & 1u);
			const unsigned st = base + s * SST;
			wg_fence();
			wg_fence_acc<T / 2>(acc);
#pragma unroll
			for (int q = 0; q < 4; q++)
				wgmma_nt<T>(acc, desc_sw128(st + q * 32), desc_sw128(st + WSB + q * 32));
#pragma unroll
			for (int q = 0; q < 4; q++)
				wgmma_nt<T>(acc, desc_sw128(st + 8192 + q * 32), desc_sw128(st + WSB + q * 32));
			wg_commit();
			wg_wait<1>();
			wg_fence_acc<T / 2>(acc);
			if (ps >= 0 && lane == 0) mbar_arrive(emptyb + 8 * ps);
			ps = s;
		}
		wg_wait<0>();
		wg_fence_acc<T / 2>(acc);
	}
	named_bar_sync(1, 128);
	float* P = reinterpret_cast<float*>(sm);
	{
		const int r0 = ((tid >> 5) & 3) * 16 + (lane >> 2), c = lane & 3;
#pragma unroll
		for (int j = 0; j < T / 8; j++)
#pragma unroll
			for (int h = 0; h < 2; h++)
#pragma unroll
				for (int e = 0; e < 2; e++)
					P[(8 * j + 2 * c + e) * PR + r0 + 8 * h] = acc[4 * j + 2 * h + e];
	}
	named_bar_sync(3, 96 + 128);
	const float4* P4 = reinterpret_cast<const float4*>(P);
	const int rows = min(T, M - tt * T);
	for (int u = ctid; u < rows * QW; u += 128)
		red_add_f4(out + (size_t)(tt * T + u / QW) * RNE + et * E + 4 * (u % QW), P4[(u / QW) * RW + u % QW]);
}
''',
_MOEX_T5.substitute(V0=r'''__global__ void __launch_bounds__(1024) t8w_k(const float* __restrict__ P, long ss, long st,
''', V1=r'''												 int* __restrict__ lids, float mult, float eps, int local, int T) {
''', V2=r''' if (t >= T) return;
''', V3=r'''#pragma unroll
	for (int o = 16; o > 0; o >>= 1) {
	 const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
	 const int oe = __shfl_xor_sync(0xffffffffu, be, o);
	 if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
''', V4=r''''''),
r'''#define F2P_JOB_W 4
#define F2P_ENT_W 92
#define F2P_POS_W 1628
#define F2P_RMAX 3072
__device__ __forceinline__ unsigned f2p_same(int e) {
	const int key = e + 1;
	unsigned mm = 0xffffffffu;
#pragma unroll
	for (int b = 0; b < 6; ++b) {
		const int bit = (key >> b) & 1;
		const unsigned bb = __ballot_sync(0xffffffffu, bit);
		mm &= bit ? bb : ~bb;
	}
	return mm;
}
__device__ __noinline__ void f2p_tables(const int* __restrict__ lids, int M, int* __restrict__ rtab, int* __restrict__ done) {
	__shared__ int s_last, s_cnt[32];
	__shared__ signed char s_l[F2P_RMAX];
	__shared__ unsigned short s_wc[F2P_RMAX / 32][32];
	__shared__ unsigned short s_cb[F2P_RMAX / 32][32];
	__shared__ __align__(16) short s_pos[F2P_RMAX], s_ent[F2P_RMAX];
	__shared__ int s_part[32][32];
	__shared__ unsigned char s_rk[F2P_RMAX];
	const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, NT = blockDim.x;
	__syncthreads();
	if (tid == 0) {
		int prev;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(done) : "memory");
		s_last = (prev == (int)gridDim.x - 1);
	}
	__syncthreads();
	if (!s_last) return;
	const int R = M * 8, NC = (R + 31) >> 5;
	if ((reinterpret_cast<uintptr_t>(lids) & 15u) != 0u) {
		constexpr int SMAX = (F2P_RMAX + 127) / 128;
		int v[SMAX];
#pragma unroll
		for (int k = 0; k < SMAX; ++k) { const int j = tid + k * NT; v[k] = j < R ? __ldcg(lids + j) : -1; }
#pragma unroll
		for (int k = 0; k < SMAX; ++k) { const int j = tid + k * NT; if (j < R) s_l[j] = (signed char)v[k]; }
	} else {
		constexpr int VMAX = (F2P_RMAX / 4 + 127) / 128;
		int4 v[VMAX];
		const int nv = R >> 2;
#pragma unroll
		for (int k = 0; k < VMAX; ++k) {
			const int j = tid + k * NT;
			v[k] = j < nv ? __ldcg(reinterpret_cast<const int4*>(lids) + j) : make_int4(-1, -1, -1, -1);
		}
#pragma unroll
		for (int k = 0; k < VMAX; ++k) {
			const int j = tid + k * NT;
			if (j < nv) {
				s_l[4 * j] = (signed char)v[k].x; s_l[4 * j + 1] = (signed char)v[k].y;
				s_l[4 * j + 2] = (signed char)v[k].z; s_l[4 * j + 3] = (signed char)v[k].w;
			}
		}
	}
	for (int k = tid; k < NC * 32; k += NT) s_wc[k >> 5][k & 31] = 0;
	__syncthreads();
	const int NW = NT >> 5;
#pragma unroll 4
	for (int c = w; c < NC; c += NW) {
		const int i = c * 32 + lane;
		const int e = i < R ? (int)s_l[i] : -1;
		const unsigned mm = f2p_same(e);
		const int rk = __popc(mm & ((1u << lane) - 1u));
		if (i < R) s_rk[i] = (unsigned char)rk;
		if (e >= 0 && rk == 0) s_wc[c][e] = (unsigned short)__popc(mm);
	}
	__syncthreads();
	{
		const int per = (NC + NW - 1) / NW, c0 = w * per, c1 = min(NC, c0 + per);
		int sum = 0;
		for (int c = c0; c < c1; ++c) sum += s_wc[c][lane];
		s_part[w][lane] = sum;
		__syncthreads();
		int run = 0;
		for (int v = 0; v < w; ++v) run += s_part[v][lane];
		for (int c = c0; c < c1; ++c) { s_cb[c][lane] = (unsigned short)run; run += s_wc[c][lane]; }
		if (w == NW - 1) s_cnt[lane] = run;
	}
	__syncthreads();
	const int cnt_l = s_cnt[lane];
	int inc_l = cnt_l;
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) {
		const int x = __shfl_up_sync(0xffffffffu, inc_l, d);
		if (lane >= d) inc_l += x;
	}
	const int off_l = inc_l - cnt_l, eloc = __shfl_sync(0xffffffffu, inc_l, 31);
#pragma unroll 4
	for (int c = w; c < NC; c += NW) {
		const int i = c * 32 + lane;
		const int e = i < R ? (int)s_l[i] : -1;
		const int oe = __shfl_sync(0xffffffffu, off_l, e & 31);
		if (e >= 0) {
			const int q = oe + (int)s_cb[c][e] + (int)s_rk[i];
			s_pos[i] = (short)q;
			s_ent[q] = (short)i;
		} else if (i < R) {
			s_pos[i] = (short)-1;
		}
	}
	__syncthreads();
	{
		const int npv = R >> 3, nev = (eloc + 7) >> 3;
		int4* gp = reinterpret_cast<int4*>(rtab + F2P_POS_W);
		int4* ge = reinterpret_cast<int4*>(rtab + F2P_ENT_W);
		const int4* sp = reinterpret_cast<const int4*>(s_pos);
		const int4* se = reinterpret_cast<const int4*>(s_ent);
		for (int k = tid; k < npv; k += NT) gp[k] = sp[k];
		for (int k = tid; k < nev; k += NT) ge[k] = se[k];
	}
	if (w == 0) {
		const int c = cnt_l, o = off_l;
		const int nf = c > 8 ? (c + 63) / 64 : 0, ns = (c >= 1 && c <= 8) ? 1 : 0;
		int fi = nf, si = ns;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			const int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
			if (lane >= d) { fi += v1; si += v2; }
		}
		const int njF = __shfl_sync(0xffffffffu, fi, 31), njS = __shfl_sync(0xffffffffu, si, 31);
		unsigned* job = reinterpret_cast<unsigned*>(rtab + F2P_JOB_W);
		const int fb = fi - nf, sb = njF + si - ns;
		for (int k = 0; k < nf; ++k)
			job[fb + k] = (unsigned)lane | ((unsigned)min(64, c - 64 * k) << 8) | ((unsigned)(o + 64 * k) << 16);
		if (ns) job[sb] = (unsigned)lane | ((unsigned)c << 8) | ((unsigned)o << 16);
		if (lane == 0) {
			rtab[0] = M | (eloc << 16);
			rtab[1] = njF | (njS << 16);
			rtab[2] = (int)gridDim.x;
			rtab[3] = 0;
			*done = 0;
		}
	}
}
''',
_MOEX_T5.substitute(V0=r'''__global__ void __launch_bounds__(1024) t8w_f2_k(const float* __restrict__ P, long ss, long st,
''', V1=r'''												 int* __restrict__ lids, float mult, float eps, int local, int T,
												 int* __restrict__ f2tab, int* __restrict__ f2done) {
''', V2=r''' if (t < T) {
''', V3=r'''	{
	 const float bk = (bv == 0.f) ? 0.f : bv;
	 const unsigned u = __float_as_uint(bk);
	 const unsigned k = (bk != bk) ? 0u : ((u & 0x80000000u) ? ~u : (u | 0x80000000u));
	 const unsigned km = __reduce_max_sync(0xffffffffu, k);
	 be = (int)__reduce_min_sync(0xffffffffu, k == km ? (unsigned)be : 0xffffffffu);
''', V4=r''' }
 if (f2tab) f2p_tables(lids, T, f2tab, f2done);
'''),
r'''}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
''',
_MOEX_T15.substitute(V0=r'''static PFN_cuTensorMapEncodeTiled_v12000 rt_encode_fn() {
''', V1=r'''		TORCH_CHECK(p != nullptr, "rt: cuTensorMapEncodeTiled unavailable");
'''),
r'''template <int T, int S, int PDL>
static void rt_run_wg(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& cnt) {
	const int M = (int)x.size(0);
	TORCH_CHECK(x.size(1) == rt::RK && out.size(0) == M && out.size(1) == rt::RNE, "rt: shape");
	TORCH_CHECK(4 * ((M + T - 1) / T) <= rt::CNT_FLAG, "rt: tiles");
	CUtensorMap tm;
	cuuint64_t gdim[2] = {(cuuint64_t)rt::RK, (cuuint64_t)M};
	cuuint64_t gstr[1] = {(cuuint64_t)rt::RK * 2};
	cuuint32_t box[2] = {64, (cuuint32_t)T};
	cuuint32_t es[2] = {1, 1};
	const CUresult r = rt_encode_fn()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, box, es,
									 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
									 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "rt: tensor map encode failed ", (int)r);
	auto fn = rt::rwg_k<T, S, PDL>;
	constexpr int smem = (rt::wg_smem<T, S>() > 117760 ? rt::wg_smem<T, S>() : 117760);
	static bool set = false;
	if (!set) {
		TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
					"rt: smem attribute");
		set = true;
	}
	if (PDL != 0) {
		cudaLaunchConfig_t lc = {};
		lc.gridDim = dim3(rt::RNE / 64, (M + T - 1) / T, S);
		lc.blockDim = dim3(256);
		lc.dynamicSmemBytes = smem;
		lc.stream = at::cuda::getCurrentCUDAStream();
		cudaLaunchAttribute la[1];
		la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		la[0].val.programmaticStreamSerializationAllowed = 1;
		lc.attrs = la;
		lc.numAttrs = 1;
		const cudaError_t le = cudaLaunchKernelEx(&lc, fn, tm, (const char*)wp.data_ptr(), out.data_ptr<float>(),
																							(unsigned*)cnt.data_ptr<int>(), M);
		TORCH_CHECK(le == cudaSuccess, "rt: pdl launch failed ", cudaGetErrorString(le));
		return;
	}
	fn<<<dim3(rt::RNE / 64, (M + T - 1) / T, S), 256, smem, at::cuda::getCurrentCUDAStream()>>>(
		tm, (const char*)wp.data_ptr(), out.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(), M);
	const cudaError_t e = cudaGetLastError();
	TORCH_CHECK(e == cudaSuccess, "rt: launch failed ", cudaGetErrorString(e));
}
void rt_wg(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor cnt, int64_t cfg_id) {
	switch (cfg_id) {
		case 1: rt_run_wg<16, 32, 0>(x, wp, out, cnt); break;
		case 2: rt_run_wg<32, 16, 0>(x, wp, out, cnt); break;
		case 3: rt_run_wg<64, 16, 0>(x, wp, out, cnt); break;
		case 4: rt_run_wg<64, 8, 0>(x, wp, out, cnt); break;
		case 12: rt_run_wg<64, 8, 65>(x, wp, out, cnt); break;
		case 11: rt_run_wg<64, 16, 65>(x, wp, out, cnt); break;
		case 9: rt_run_wg<16, 32, 1>(x, wp, out, cnt); break;
		case 25: rt_run_wg<16, 32, 3>(x, wp, out, cnt); break;
		case 26: rt_run_wg<32, 16, 3>(x, wp, out, cnt); break;
		default: TORCH_CHECK(false, "rt: unknown wg cfg ", cfg_id);
	}
}
static int* g_f2p_tab = nullptr;
static int* g_f2p_done = nullptr;
static int g_t8_nob = 0;
void rt_t8_nob_next() { g_t8_nob = 1; }
void rt_f2_set(torch::Tensor rtab, torch::Tensor done) {
	TORCH_CHECK(rtab.numel() == 3164 && rtab.scalar_type() == at::kInt && done.numel() >= 1 && done.scalar_type() == at::kInt,
							"rt_f2_set: rtab int32 [3164], done int32");
	g_f2p_tab = rtab.data_ptr<int>(); g_f2p_done = done.data_ptr<int>();
}
void rt_t8w(torch::Tensor P, int64_t S, int64_t ss, int64_t st_, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids,
						torch::Tensor wts, torch::Tensor lids, int64_t T, double mult, double eps, int64_t local, int64_t nw, int64_t pdl) {
	TORCH_CHECK(bias.numel() == 256 && nw >= 1 && nw <= 32, "rt_t8w: 256 experts, 1..32 tokens per CTA");
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)((T + nw - 1) / nw));
	cfg.blockDim = dim3((unsigned)(32 * nw));
	cfg.dynamicSmemBytes = 0;
''',
_MOEX_B19,
r'''	cfg.numAttrs = pdl ? 1 : 0;
	const float* p = P.data_ptr<float>();
	const float* b = bias.data_ptr<float>();
	const int* l = ls.data_ptr<int>();
	int* i = ids.data_ptr<int>();
	float* w = wts.data_ptr<float>();
	int* li = lids.data_ptr<int>();
	int* f2t = g_f2p_tab;
	int* f2d = g_f2p_done;
	g_f2p_tab = g_f2p_done = nullptr;
	TORCH_CHECK(f2t == nullptr || T * 8 <= 3072, "rt_t8w: F2 tables need T <= 384");
	const int nob_ = g_t8_nob;
	g_t8_nob = 0;
	cudaError_t e = cudaErrorInvalidValue;
	if (f2t || nob_) switch (S) {
		case 1: e = cudaLaunchKernelEx(&cfg, rt::t8w_f2_k<1>, p, (long)ss, (long)st_, b, l, i, w, li, (float)mult, (float)eps, (int)local, (int)T, f2t, f2d); break;
		case 2: e = cudaLaunchKernelEx(&cfg, rt::t8w_f2_k<2>, p, (long)ss, (long)st_, b, l, i, w, li, (float)mult, (float)eps, (int)local, (int)T, f2t, f2d); break;
		default: TORCH_CHECK(false, "rt_t8w: S");
	}
	else switch (S) {
		case 1: e = cudaLaunchKernelEx(&cfg, rt::t8w_k<1>, p, (long)ss, (long)st_, b, l, i, w, li, (float)mult, (float)eps, (int)local, (int)T); break;
		case 2: e = cudaLaunchKernelEx(&cfg, rt::t8w_k<2>, p, (long)ss, (long)st_, b, l, i, w, li, (float)mult, (float)eps, (int)local, (int)T); break;
		default: TORCH_CHECK(false, "rt_t8w: S");
	}
	TORCH_CHECK(e == cudaSuccess, "rt_t8w launch: ", cudaGetErrorString(e));
}
''',
])
_SVSD_SRC = "".join([
r'''#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <stdexcept>
namespace cg = cooperative_groups;
#define W_TILE 80
#define W_ST 2
#define G_ST 6
#define G_HINT 0
#define G_CLUSTER 0
#define F_GRAN 128
#define FDG_RED 2
#undef G_ST
#define G_ST 4
namespace fdgns {
#define G_HQ 16
#define G_HKV 2
#define G_D 64
#define G_GRP 8
#define G_QKVW ((2 * G_HQ + 2 * G_HKV) * G_D)
#define G_RB 128
#define G_TR 128
#define G_NCW 8
#define G_NT ((G_NCW + 1) * 32)
#define G_L 1
#define G_MINIT (-1.0e30f)
#define G_PO 68
struct G2Smem {
	uint8_t kt[G_ST][G_TR * G_RB];
	uint8_t vt[G_ST][G_TR * G_RB];
	uint8_t nk[16 * G_RB];
	uint8_t nv[16 * G_RB];
	float cp[G_HQ][G_PO];
	alignas(8) unsigned long long full[G_ST];
	alignas(8) unsigned long long empty[G_ST];
	alignas(16) uint8_t gate[2048];
};
__device__ __forceinline__ uint32_t g_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(unsigned long long* b, uint32_t n) {
	asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(g_u32(b)), "r"(n));
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(g_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, uint32_t parity) {
	asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
							 :: "r"(g_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int x, int y, unsigned long long* bar,
																			uint64_t pol) {
	(void)pol;
	asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.tile [%0], [%1, {%2, %3}], [%4];"
							 :: "r"(g_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(g_u32(bar)) : "memory");
}
''',
_MOEX_B5,
r'''__device__ __forceinline__ float g_wsum(float x) {
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
	return x;
}
__device__ __forceinline__ int g_pi(int g) { return (g >> 1) | ((g & 1) << 2); }
''',
_MOEX_I3,
r'''__device__ __forceinline__ uint64_t f_pol_first() {
	uint64_t p;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
	return p;
}
__device__ __forceinline__ void f_cpa16(void* dst, const void* src, uint64_t pol) {
	uint32_t sd = g_u32(dst);
	asm volatile("" : "+r"(sd));
	(void)pol;
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd), "l"(src) : "memory");
}
#define F_MW 8
#define F_MP 17
__device__ __forceinline__ void fdg_red_zero(float* __restrict__ ws, int b, unsigned ep, int s, int NS, int tid) {
	constexpr int RW = G_HQ * G_PO;
	float4* z = reinterpret_cast<float4*>(ws + (size_t)b * 2 * FDG_RED * RW + (size_t)((ep & 1u) ^ 1u) * FDG_RED * RW);
	int const n4 = FDG_RED * RW / 4, per = (n4 + NS - 1) / NS, zi = s * per + tid;
	if (tid < per && zi < n4) z[zi] = make_float4(0.f, 0.f, 0.f, 0.f);
}
__global__ void __launch_bounds__(256, 1)
fdg_kernel(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ page_table, int pt_stride,
					 const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
					 uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
					 float qk_scale, float alpha, float k_rscale, float v_rscale, float eps,
					 float* __restrict__ ws, unsigned long long* __restrict__ dbgp, unsigned int* __restrict__ eng_tick,
					 __nv_bfloat16* __restrict__ eng_out, float eng_vs) {
	extern __shared__ uint8_t smem_raw[];
	G2Smem& sm = *reinterpret_cast<G2Smem*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
	int const s = (int)blockIdx.x, NS = (int)gridDim.x, b = (int)blockIdx.y;
	int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	int const kvh = warp >> 2, wi = warp & 3;
	int const g = lane >> 2, c = lane & 3, pg = g_pi(g);
	bool const ntcta = (s == NS - 1);
	const __nv_bfloat16* qrow = qkv + (long long)b * G_QKVW;
	int const seq = __ldg(seq_lens + b);
	__shared__ unsigned eng_fep;
	if (eng_tick && tid == 0) {
		unsigned old;
		const unsigned einc = s == 0 ? 257u - (unsigned)NS : 1u;
		asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(eng_tick + b), "r"(einc) : "memory");
		eng_fep = (old >> 8) + 1u;
	}
	long long newrow = 0;
	if (ntcta && warp < 4) newrow = cache_loc[b];
	int Nsh = pt_stride;
	asm volatile("" : "+r"(Nsh));
	int const chunk = (((Nsh + NS - 1) / NS) + F_GRAN - 1) / F_GRAN * F_GRAN;
	int const p0 = min(Nsh, s * chunk), p1 = min(Nsh, p0 + chunk);
	int const ntiles = (p1 - p0 + G_TR - 1) / G_TR;
	const int* ptb = page_table + (long long)b * pt_stride;
	int const gch = tid & 7, grs = tid >> 3;
	uint64_t const fpol = f_pol_first();
	static_assert(G_ST == 4, "fdg G_ST");
	int rws[5][4];
#pragma unroll
	for (int pair = 0; pair < 2; pair++) {
		int const it_l = 2 * pair + (lane >> 4), k_l = (lane >> 2) & 3;
		int const pos_l = p0 + it_l * G_TR + 32 * k_l + 4 * warp + (lane & 3);
		int const pg = (it_l < ntiles && pos_l < p1) ? __ldg(ptb + pos_l) : -1;
#pragma unroll
		for (int dh = 0; dh < 2; dh++)
#pragma unroll
			for (int k = 0; k < 4; k++)
				rws[2 * pair + dh][k] = __shfl_sync(0xffffffffu, pg, (dh << 4) | (k << 2) | (lane >> 3));
	}
	{
		int const pos_l = p0 + 4 * G_TR + 32 * ((lane >> 2) & 3) + 4 * warp + (lane & 3);
		int const pg = (lane < 16 && 4 < ntiles && pos_l < p1) ? __ldg(ptb + pos_l) : -1;
#pragma unroll
		for (int k = 0; k < 4; k++)
			rws[4][k] = __shfl_sync(0xffffffffu, pg, (k << 2) | (lane >> 3));
	}
	auto fdp_issue = [&](int it) {
		if (it < ntiles) {
#pragma unroll
			for (int k = 0; k < 4; k++) {
				int const gi = grs + 32 * k;
				int const off = gi * G_RB + ((gch ^ (gi & 7)) << 4);
				if (rws[it][k] >= 0) {
					f_cpa16(&sm.kt[it][0] + off, k_cache + (long long)rws[it][k] * G_RB + gch * 16, fpol);
					f_cpa16(&sm.vt[it][0] + off, v_cache + (long long)rws[it][k] * G_RB + gch * 16, fpol);
				} else {
					*reinterpret_cast<uint4*>(&sm.kt[it][0] + off) = make_uint4(0u, 0u, 0u, 0u);
					*reinterpret_cast<uint4*>(&sm.vt[it][0] + off) = make_uint4(0u, 0u, 0u, 0u);
				}
			}
		}
		asm volatile("cp.async.commit_group;" ::: "memory");
	};
	fdp_issue(0);
	fdp_issue(1);
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;");
	uint2 const fdp_gate = *reinterpret_cast<const uint2*>(qrow + (G_HQ + 2 * G_HKV) * G_D + (tid >> 4) * G_D + (tid & 15) * 4);
	const __nv_bfloat16* qp = qrow + (kvh * G_GRP + g) * G_D + 16 * c;
	uint4 const qa = *reinterpret_cast<const uint4*>(qp), qc = *reinterpret_cast<const uint4*>(qp + 8);
	__nv_bfloat162 nx = __floats2bfloat162_rn(0.f, 0.f);
	if (ntcta && warp < 4) {
		int const kh = warp >> 1, isv = warp & 1;
		nx = *reinterpret_cast<const __nv_bfloat162*>(qrow + (G_HQ + (isv ? G_HKV : 0) + kh) * G_D + 2 * lane);
	}
	fdp_issue(2);
	fdp_issue(3);
	int const plim = min(p1, seq);
	uint32_t qb[4][2];
	{
		uint32_t const w[8] = {qa.x, qa.y, qa.z, qa.w, qc.x, qc.y, qc.z, qc.w};
		float x[16];
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 8; i++) {
			__nv_bfloat162 const h = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
			x[2 * i] = __bfloat162float(h.x); x[2 * i + 1] = __bfloat162float(h.y);
			ss += x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1];
		}
		ss += __shfl_xor_sync(0xffffffffu, ss, 1);
		ss += __shfl_xor_sync(0xffffffffu, ss, 2);
		float const rn = rsqrtf(ss * (1.0f / G_D) + eps);
#pragma unroll
		for (int i = 0; i < 16; i++) x[i] = __bfloat162float(__float2bfloat16(x[i] * rn * qk_scale)) * alpha;
#pragma unroll
		for (int st = 0; st < 4; st++) { qb[st][0] = g_h2(x[4 * st], x[4 * st + 1]); qb[st][1] = g_h2(x[4 * st + 2], x[4 * st + 3]); }
	}
	float o[4][4];
#pragma unroll
	for (int mt = 0; mt < 4; mt++) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
	float m0 = G_MINIT, m1 = G_MINIT, l0 = 0.f, l1 = 0.f;
	long long const nonew[G_L] = {-1};
	if (ntcta) {
		reinterpret_cast<uint4*>(sm.nk)[tid] = make_uint4(0u, 0u, 0u, 0u);
		__syncthreads();
		if (warp < 4) {
			int const kh = warp >> 1, isv = warp & 1;
			float x0 = __bfloat162float(nx.x), x1 = __bfloat162float(nx.y);
			if (!isv) {
				float const rn = rsqrtf(g_wsum(x0 * x0 + x1 * x1) * (1.0f / G_D) + eps);
				x0 *= rn * k_rscale; x1 *= rn * k_rscale;
			} else {
				x0 *= v_rscale; x1 *= v_rscale;
			}
			__nv_fp8x2_storage_t const q8 = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
			uint8_t* dst = (isv ? sm.nv : sm.nk) + (((kh * 4 + (lane >> 3)) << 4) + ((2 * lane) & 15));
			*reinterpret_cast<__nv_fp8x2_storage_t*>(dst) = q8;
			*reinterpret_cast<__nv_fp8x2_storage_t*>((isv ? v_cache : k_cache) + newrow * G_RB + kh * G_D + 2 * lane) = q8;
		}
		__syncthreads();
		if (wi == 0) g_tile<1>(sm.nk, sm.nv, 0, 0, kvh, c, pg, lane, true, 0, 1, false, nonew, qb, o, m0, m1, l0, l1);
	}
	for (int it = 0; it < ntiles; it++) {
		int const stg = it % G_ST;
		asm volatile("cp.async.wait_group %0;" :: "n"(G_ST - 1) : "memory");
		__syncthreads();
		if (it == 0) fdg_red_zero(ws, b, eng_fep, s, NS, tid);
		long long const tp = p0 + (long long)it * G_TR;
		g_tile<2>(&sm.kt[stg][0], &sm.vt[stg][0], wi, 4, kvh, c, pg, lane, tp + G_TR > plim, tp, plim, false, nonew, qb, o,
							m0, m1, l0, l1);
		__syncthreads();
		int const nt = it + G_ST;
		if (nt < ntiles) {
#pragma unroll
			for (int k = 0; k < 4; k++) {
				int const gi = grs + 32 * k;
				int const pos = p0 + nt * G_TR + gi;
				int const off = gi * G_RB + ((gch ^ (gi & 7)) << 4);
				int const row = (nt == 4) ? rws[4][k] : ((pos < p1) ? __ldg(ptb + pos) : -1);
				if (row >= 0) {
					f_cpa16(&sm.kt[stg][0] + off, k_cache + (long long)row * G_RB + gch * 16, fpol);
					f_cpa16(&sm.vt[stg][0] + off, v_cache + (long long)row * G_RB + gch * 16, fpol);
				} else {
					*reinterpret_cast<uint4*>(&sm.kt[stg][0] + off) = make_uint4(0u, 0u, 0u, 0u);
					*reinterpret_cast<uint4*>(&sm.vt[stg][0] + off) = make_uint4(0u, 0u, 0u, 0u);
				}
			}
		}
		asm volatile("cp.async.commit_group;" ::: "memory");
	}
	if (ntiles == 0) { __syncthreads(); fdg_red_zero(ws, b, eng_fep, s, NS, tid); }
#pragma unroll
	for (int o2 = 4; o2 < 32; o2 <<= 1) {
		l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
		l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
	}
	asm volatile("cp.async.wait_all;" ::: "memory");
	__syncthreads();
	float (*po)[8][G_PO] = reinterpret_cast<float (*)[8][G_PO]>(&sm.kt[0][0]);
#pragma unroll
	for (int mt = 0; mt < 4; mt++) {
		int const dA = 32 * (mt >> 1) + 2 * g + (mt & 1), dB = dA + 16;
		po[warp][2 * c][dA] = o[mt][0]; po[warp][2 * c + 1][dA] = o[mt][1];
		po[warp][2 * c][dB] = o[mt][2]; po[warp][2 * c + 1][dB] = o[mt][3];
	}
	if (g == 0) {
		po[warp][2 * c][G_D] = m0; po[warp][2 * c][G_D + 1] = l0;
		po[warp][2 * c + 1][G_D] = m1; po[warp][2 * c + 1][G_D + 1] = l1;
	}
	__syncthreads();
	{
		int const hq = tid >> 4, dq = (tid & 15) * 4, kh = hq >> 3, hl = hq & 7;
		float M = G_MINIT;
#pragma unroll
		for (int w = 0; w < 4; w++) M = fmaxf(M, po[kh * 4 + w][hl][G_D]);
		float Ls = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
		for (int w = 0; w < 4; w++) {
			float const wt = g_ex2(po[kh * 4 + w][hl][G_D] - M);
			Ls += po[kh * 4 + w][hl][G_D + 1] * wt;
#pragma unroll
			for (int j = 0; j < 4; j++) a[j] += po[kh * 4 + w][hl][dq + j] * wt;
		}
		{
			int const B_ = (int)gridDim.y;
			unsigned const ep = eng_fep, par = ep & 1u;
			constexpr int RW = G_HQ * G_PO;
			float* const sums = ws + (size_t)b * 2 * FDG_RED * RW;
			float* const slots = ws + (size_t)B_ * 2 * FDG_RED * RW;
			unsigned* const sflag = reinterpret_cast<unsigned*>(slots + (size_t)B_ * NS * RW);
			unsigned* const done = eng_tick + B_;
			unsigned* const unsafe = eng_tick + 2 * B_ + 2 * b;
			bool const safe = (Ls == 0.f) || (M >= -96.f && M <= 96.f);
			int const uns = __syncthreads_or(!safe);
			if (!uns) {
				float const sc = g_ex2(M);
				*reinterpret_cast<float4*>(&sm.cp[hq][dq]) = make_float4(a[0] * sc, a[1] * sc, a[2] * sc, a[3] * sc);
				if ((tid & 15) == 0) *reinterpret_cast<float4*>(&sm.cp[hq][G_D]) = make_float4(Ls * sc, 0.f, 0.f, 0.f);
			} else {
				float* wp = slots + (((size_t)b * NS + s) * G_HQ + hq) * G_PO;
				*reinterpret_cast<float4*>(wp + dq) = make_float4(a[0], a[1], a[2], a[3]);
				if ((tid & 15) == 0) *reinterpret_cast<float2*>(wp + G_D) = make_float2(M, Ls);
			}
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			__syncthreads();
			__shared__ unsigned eng_rlast;
			if (tid == 0) {
				if (!uns) {
					float* dst = sums + ((size_t)par * FDG_RED + (size_t)(s % FDG_RED)) * RW;
					asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
											 :: "l"(dst), "r"(g_u32(&sm.cp[0][0])), "r"(RW * 4) : "memory");
					asm volatile("cp.async.bulk.commit_group;" ::: "memory");
					asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
					asm volatile("fence.proxy.async.global;" ::: "memory");
				} else {
					sflag[(size_t)b * NS + s] = ep;
					atomicAdd(unsafe + par, 1u);
				}
				unsigned old;
				const unsigned dinc = s == 0 ? 257u - (unsigned)NS : 1u;
				asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(done + b), "r"(dinc) : "memory");
				eng_rlast = ((old + dinc) & 255u) == 0u;
			}
			__syncthreads();
			if (eng_rlast) {
				float A0 = 0.f, A1 = 0.f, A2 = 0.f, A3 = 0.f, Lt = 0.f, Mt = 0.f;
#pragma unroll
				for (int k = 0; k < FDG_RED; k++) {
					const float* rp = sums + ((size_t)par * FDG_RED + k) * RW + hq * G_PO;
					float4 const v = __ldcg(reinterpret_cast<const float4*>(rp + dq));
					A0 += v.x; A1 += v.y; A2 += v.z; A3 += v.w;
					Lt += __ldcg(rp + G_D);
				}
				if (__ldcg(unsafe + par) != 0u) {
					for (int p = 0; p < NS; p++) {
						if (__ldcg(sflag + (size_t)b * NS + p) != ep) continue;
						const float* wp = slots + (((size_t)b * NS + p) * G_HQ + hq) * G_PO;
						float2 const ml = __ldcg(reinterpret_cast<const float2*>(wp + G_D));
						float4 const ov = __ldcg(reinterpret_cast<const float4*>(wp + dq));
						float const Mn = fmaxf(Mt, ml.x), w0 = g_ex2(Mt - Mn), w1 = g_ex2(ml.x - Mn);
						Lt = Lt * w0 + ml.y * w1;
						A0 = A0 * w0 + ov.x * w1; A1 = A1 * w0 + ov.y * w1; A2 = A2 * w0 + ov.z * w1; A3 = A3 * w0 + ov.w * w1;
						Mt = Mn;
					}
				}
				uint2 const eng_rg = fdp_gate;
				float const inv = eng_vs / Lt;
				A0 *= inv; A1 *= inv; A2 *= inv; A3 *= inv;
				float ss = A0 * A0 + A1 * A1 + A2 * A2 + A3 * A3;
#pragma unroll
				for (int o2 = 1; o2 < 16; o2 <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
				float const rn = rsqrtf(ss * (1.0f / G_D) + eps);
				__nv_bfloat162 const g01 = *reinterpret_cast<const __nv_bfloat162*>(&eng_rg.x);
				__nv_bfloat162 const g23 = *reinterpret_cast<const __nv_bfloat162*>(&eng_rg.y);
				float const s0 = 1.f / (1.f + __expf(-__bfloat162float(g01.x))), s1 = 1.f / (1.f + __expf(-__bfloat162float(g01.y)));
				float const s2 = 1.f / (1.f + __expf(-__bfloat162float(g23.x))), s3 = 1.f / (1.f + __expf(-__bfloat162float(g23.y)));
				__nv_bfloat162 const r01 = __floats2bfloat162_rn(A0 * rn * s0, A1 * rn * s1);
				__nv_bfloat162 const r23 = __floats2bfloat162_rn(A2 * rn * s2, A3 * rn * s3);
				uint2 rr;
				rr.x = *reinterpret_cast<const uint32_t*>(&r01);
				rr.y = *reinterpret_cast<const uint32_t*>(&r23);
				*reinterpret_cast<uint2*>(eng_out + (long long)b * (G_HQ * G_D) + hq * G_D + dq) = rr;
				if (tid == 0) unsafe[par ^ 1u] = 0u;
			}
		}
	}
	if (!FDG_RED && eng_tick && s < G_HQ) {
		int const hq = s;
		unsigned const ep = eng_fep;
		__nv_bfloat162 const g2 = *reinterpret_cast<const __nv_bfloat162*>(
				qkv + (long long)b * G_QKVW + (G_HQ + 2 * G_HKV) * G_D + hq * G_D + 2 * lane);
		const unsigned long long* llw = reinterpret_cast<const unsigned long long*>(ws);
		const unsigned long long* llm = llw + (long long)gridDim.y * NS * G_HQ * 32;
		float (*red)[32][4] = reinterpret_cast<float (*)[32][4]>(&sm.vt[0][0]);
		float M = G_MINIT, Ls = 0.f, a0 = 0.f, a1 = 0.f;
		for (int base = warp; base < NS; base += F_MW * F_MP) {
			unsigned long long dw[F_MP], mw0[F_MP], mw1[F_MP];
			unsigned pend = 0u;
#pragma unroll
			for (int j = 0; j < F_MP; j++) if (base + j * F_MW < NS) pend |= 1u << j;
			while (pend) {
#pragma unroll
				for (int j = 0; j < F_MP; j++) {
					if (pend & (1u << j)) {
						long long const rec = ((long long)b * NS + base + j * F_MW) * G_HQ + hq;
						asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(dw[j]) : "l"(llw + rec * 32 + lane) : "memory");
						asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(mw0[j]), "=l"(mw1[j]) : "l"(llm + rec * 2) : "memory");
					}
				}
#pragma unroll
				for (int j = 0; j < F_MP; j++)
					if ((pend & (1u << j)) && (unsigned)(dw[j] >> 32) == ep && (unsigned)(mw0[j] >> 32) == ep && (unsigned)(mw1[j] >> 32) == ep)
						pend &= ~(1u << j);
			}
			float Mn = M;
#pragma unroll
			for (int j = 0; j < F_MP; j++) if (base + j * F_MW < NS) Mn = fmaxf(Mn, __uint_as_float((unsigned)mw0[j]));
			float const sc = g_ex2(M - Mn);
			Ls *= sc; a0 *= sc; a1 *= sc;
#pragma unroll
			for (int j = 0; j < F_MP; j++) {
				if (base + j * F_MW < NS) {
					float const wt = g_ex2(__uint_as_float((unsigned)mw0[j]) - Mn);
					unsigned const x = (unsigned)dw[j];
					__nv_bfloat162 const u = *reinterpret_cast<const __nv_bfloat162*>(&x);
					Ls += __uint_as_float((unsigned)mw1[j]) * wt; a0 += __bfloat162float(u.x) * wt; a1 += __bfloat162float(u.y) * wt;
				}
			}
			M = Mn;
		}
		red[warp][lane][0] = M; red[warp][lane][1] = Ls; red[warp][lane][2] = a0; red[warp][lane][3] = a1;
		__syncthreads();
		if (warp == 0) {
			float M2 = G_MINIT;
#pragma unroll
			for (int w = 0; w < F_MW; w++) M2 = fmaxf(M2, red[w][lane][0]);
			float L2 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
			for (int w = 0; w < F_MW; w++) {
				float const wt = g_ex2(red[w][lane][0] - M2);
				L2 += red[w][lane][1] * wt; b0 += red[w][lane][2] * wt; b1 += red[w][lane][3] * wt;
			}
			float const inv = eng_vs / L2;
			b0 *= inv; b1 *= inv;
			float const rn = rsqrtf(g_wsum(b0 * b0 + b1 * b1) * (1.0f / G_D) + eps);
			float const s0 = 1.f / (1.f + __expf(-__bfloat162float(g2.x)));
			float const s1 = 1.f / (1.f + __expf(-__bfloat162float(g2.y)));
			*reinterpret_cast<__nv_bfloat162*>(eng_out + (long long)b * (G_HQ * G_D) + hq * G_D + 2 * lane) =
					__floats2bfloat162_rn(b0 * rn * s0, b1 * rn * s1);
		}
	}
}
__global__ void __launch_bounds__(F_MW * 32, 1)
fdgm_kernel(const float* __restrict__ ws, int NS, const __nv_bfloat16* __restrict__ qkv,
						__nv_bfloat16* __restrict__ out, float v_scale, float eps) {
	asm volatile("griddepcontrol.launch_dependents;");
	__shared__ float red[F_MW][32][4];
	int const hq = (int)blockIdx.x, b = (int)blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
	__nv_bfloat162 const g2 = *reinterpret_cast<const __nv_bfloat162*>(
			qkv + (long long)b * G_QKVW + (G_HQ + 2 * G_HKV) * G_D + hq * G_D + 2 * lane);
	float M = G_MINIT, Ls = 0.f, a0 = 0.f, a1 = 0.f;
	for (int base = warp; base < NS; base += F_MW * F_MP) {
		float2 ml[F_MP], ov[F_MP];
#pragma unroll
		for (int j = 0; j < F_MP; j++) {
			int const p = base + j * F_MW;
			if (p < NS) {
				const float* rp = ws + (((long long)b * NS + p) * G_HQ + hq) * G_PO;
				ml[j] = __ldcg(reinterpret_cast<const float2*>(rp + G_D));
				ov[j] = __ldcg(reinterpret_cast<const float2*>(rp + 2 * lane));
			} else {
				ml[j] = make_float2(G_MINIT, 0.f); ov[j] = make_float2(0.f, 0.f);
			}
		}
		float Mn = M;
#pragma unroll
		for (int j = 0; j < F_MP; j++) Mn = fmaxf(Mn, ml[j].x);
		float const sc = g_ex2(M - Mn);
		Ls *= sc; a0 *= sc; a1 *= sc;
#pragma unroll
		for (int j = 0; j < F_MP; j++) {
			float const wt = g_ex2(ml[j].x - Mn);
			Ls += ml[j].y * wt; a0 += ov[j].x * wt; a1 += ov[j].y * wt;
		}
		M = Mn;
	}
	red[warp][lane][0] = M; red[warp][lane][1] = Ls; red[warp][lane][2] = a0; red[warp][lane][3] = a1;
	__syncthreads();
	if (warp == 0) {
		float M2 = G_MINIT;
#pragma unroll
		for (int w = 0; w < F_MW; w++) M2 = fmaxf(M2, red[w][lane][0]);
		float L2 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
		for (int w = 0; w < F_MW; w++) {
			float const wt = g_ex2(red[w][lane][0] - M2);
			L2 += red[w][lane][1] * wt; b0 += red[w][lane][2] * wt; b1 += red[w][lane][3] * wt;
		}
		float const inv = v_scale / L2;
		b0 *= inv; b1 *= inv;
		float const rn = rsqrtf(g_wsum(b0 * b0 + b1 * b1) * (1.0f / G_D) + eps);
		float const s0 = 1.f / (1.f + __expf(-__bfloat162float(g2.x)));
		float const s1 = 1.f / (1.f + __expf(-__bfloat162float(g2.y)));
		*reinterpret_cast<__nv_bfloat162*>(out + (long long)b * (G_HQ * G_D) + hq * G_D + 2 * lane) =
				__floats2bfloat162_rn(b0 * rn * s0, b1 * rn * s1);
	}
}
void fdg_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc,
								int64_t k_cache, int64_t v_cache, int64_t out, int64_t B, int64_t NS, double qk_scale, double alpha,
								double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp, int64_t stream, int64_t tick) {
	static bool configured = false;
	if (!configured) {
		cudaFuncSetAttribute(fdg_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(G2Smem) + 1024);
		cudaFuncSetAttribute(fdg_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
		configured = true;
	}
	cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
	const __nv_bfloat16* a_qkv = reinterpret_cast<const __nv_bfloat16*>(qkv);
	float* a_ws = reinterpret_cast<float*>(ws);
	{
		cudaLaunchConfig_t cfg = {};
		cfg.gridDim = dim3((unsigned)NS, (unsigned)B, 1);
		cfg.blockDim = dim3(256, 1, 1);
		cfg.dynamicSmemBytes = sizeof(G2Smem) + 1024;
		cfg.stream = st;
		cudaLaunchAttribute attr[1];
		attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		attr[0].val.programmaticStreamSerializationAllowed = 1;
		cfg.attrs = attr;
		cfg.numAttrs = 1;
		cudaError_t e = cudaLaunchKernelEx(&cfg, fdg_kernel,
			a_qkv, reinterpret_cast<const int*>(page_table), (int)pt_stride, reinterpret_cast<const int*>(seq_lens),
			reinterpret_cast<const long long*>(cache_loc), reinterpret_cast<uint8_t*>(k_cache),
			reinterpret_cast<uint8_t*>(v_cache), (float)qk_scale, (float)alpha, (float)k_rscale, (float)v_rscale,
			(float)eps, a_ws, reinterpret_cast<unsigned long long*>(dbgp), reinterpret_cast<unsigned int*>(tick),
			reinterpret_cast<__nv_bfloat16*>(out), (float)v_scale);
		if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
	}
	if (tick) return;
	fdgm_kernel<<<dim3(G_HQ, (unsigned)B), F_MW * 32, 0, st>>>(a_ws, (int)NS, a_qkv,
																															reinterpret_cast<__nv_bfloat16*>(out), (float)v_scale,
																															(float)eps);
}
}
#undef F_GRAN
#undef F_MP
#undef F_MW
#undef G_CLUSTER
#undef G_D
#undef G_GRP
#undef G_HINT
#undef G_HKV
#undef G_HQ
#undef G_L
#undef G_MINIT
#undef G_NCW
#undef G_NT
#undef G_PO
#undef G_QKVW
#undef G_RB
#undef G_ST
#undef G_TR
void muse_fdg_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t out, int64_t B, int64_t NS, double qk_scale, double alpha, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp, int64_t stream, int64_t tick) { fdgns::fdg_launch(qkv, page_table, pt_stride, seq_lens, cache_loc, k_cache, v_cache, out, B, NS, qk_scale, alpha, k_rscale, v_rscale, v_scale, eps, ws, dbgp, stream, tick); }
#undef G_ST
#define G_ST 4
#define G_HINT 0
#define G_WSHINT 0
#define G_CLUSTER 0
#define S_HINT 2
#define SDF_DSMEM_CLUSTER 0
#define SDF_T 1
namespace sdfns {
#define G_HQ 16
#define G_HKV 2
#define G_D 64
#define G_GRP 8
#define G_QKVW ((2 * G_HQ + 2 * G_HKV) * G_D)
#define G_RB 128
#define G_TR 128
#define G_NCW 8
#define G_NT ((G_NCW + 1) * 32)
#define G_L 1
#define G_MINIT (-1.0e30f)
#define G_PO 68
struct G2Smem {
 uint8_t kt[G_ST][G_TR * G_RB];
 uint8_t vt[G_ST][G_TR * G_RB];
 uint8_t nk[16 * G_RB];
 uint8_t nv[16 * G_RB];
 float cp[G_HQ][G_PO];
 alignas(8) unsigned long long full[G_ST];
 alignas(8) unsigned long long empty[G_ST];
 alignas(8) unsigned long long mrx;
 alignas(16) float rcv[24][G_PO];
};
__device__ __forceinline__ uint32_t g_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(unsigned long long* b, uint32_t n) {
 asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(g_u32(b)), "r"(n));
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, uint32_t bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(g_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, uint32_t parity) {
 asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
			 :: "r"(g_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int x, int y, unsigned long long* bar,
									 uint64_t pol) {
 asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.tile [%0], [%1, {%2, %3}], [%4];"
			 :: "r"(g_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(g_u32(bar)) : "memory");
}
__device__ __forceinline__ void g_ldsm4t(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* p) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
			 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(g_u32(p)));
}
__device__ __forceinline__ void g_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
''',
_MOEX_B43,
r'''__device__ __forceinline__ void g_cvt4(uint32_t w, uint32_t& lo, uint32_t& hi) {
 asm("{\n .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.rn.f16x2.e4m3x2 %0, a;\n cvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
	 : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ uint32_t g_prmt(uint32_t x) {
 uint32_t r;
 asm("prmt.b32 %0, %1, 0, 0x3120;" : "=r"(r) : "r"(x));
 return r;
}
__device__ __forceinline__ uint32_t g_movt(uint32_t x) {
 uint32_t r;
 asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
 return r;
}
__device__ __forceinline__ uint32_t g_h2(float lo, float hi) {
 __half2 v = __floats2half2_rn(lo, hi);
 return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ float g_ex2(float x) {
 float y;
 asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
 return y;
}
__device__ __forceinline__ float g_wsum(float x) {
#pragma unroll
 for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
 return x;
}
__device__ __forceinline__ int g_pi(int g) { return (g >> 1) | ((g & 1) << 2); }
template <int NU>
__device__ __forceinline__ void g_tile(const uint8_t* __restrict__ K, const uint8_t* __restrict__ V, int u0, int ustep,
									 int kvh, int c, int pg, int lane, bool edge, long long trow, long long lim,
									 bool excl, const long long (&nr)[G_L], const uint32_t (&qb)[4][2],
									 float (&o)[4][4], float& m0, float& m1, float& l0, float& l1) {
 float sc[NU][4];
#pragma unroll
 for (int ui = 0; ui < NU; ui++) {
	int const u = u0 + ui * ustep;
	int const rA = 16 * u + pg;
	int const off = ((kvh * 4 + c) ^ pg) << 4;
	uint4 const ka = *reinterpret_cast<const uint4*>(K + rA * G_RB + off);
	uint4 const kb = *reinterpret_cast<const uint4*>(K + (rA + 8) * G_RB + off);
	float x0[4] = {0.f, 0.f, 0.f, 0.f}, x1[4] = {0.f, 0.f, 0.f, 0.f};
	uint32_t a0, a1, a2, a3;
	g_cvt4(ka.x, a0, a2); g_cvt4(kb.x, a1, a3); g_mma(x0, a0, a1, a2, a3, qb[0][0], qb[0][1]);
	g_cvt4(ka.y, a0, a2); g_cvt4(kb.y, a1, a3); g_mma(x1, a0, a1, a2, a3, qb[1][0], qb[1][1]);
	g_cvt4(ka.z, a0, a2); g_cvt4(kb.z, a1, a3); g_mma(x0, a0, a1, a2, a3, qb[2][0], qb[2][1]);
	g_cvt4(ka.w, a0, a2); g_cvt4(kb.w, a1, a3); g_mma(x1, a0, a1, a2, a3, qb[3][0], qb[3][1]);
#pragma unroll
	for (int e = 0; e < 4; e++) sc[ui][e] = x0[e] + x1[e];
	if (edge) {
	 long long const rowA = trow + rA, rowB = rowA + 8;
	 bool vA = rowA < lim, vB = rowB < lim;
	 if (excl) {
#pragma unroll
		for (int i = 0; i < G_L; i++) { vA = vA && rowA != nr[i]; vB = vB && rowB != nr[i]; }
	 }
	 if (!vA) { sc[ui][0] = -INFINITY; sc[ui][1] = -INFINITY; }
	 if (!vB) { sc[ui][2] = -INFINITY; sc[ui][3] = -INFINITY; }
	}
 }
 float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
 for (int ui = 0; ui < NU; ui++) {
	mx0 = fmaxf(mx0, fmaxf(sc[ui][0], sc[ui][2]));
	mx1 = fmaxf(mx1, fmaxf(sc[ui][1], sc[ui][3]));
 }
#pragma unroll
 for (int o2 = 4; o2 < 32; o2 <<= 1) {
	mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
	mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
 }
 float const n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
 float const f0 = g_ex2(m0 - n0), f1 = g_ex2(m1 - n1);
 m0 = n0; m1 = n1;
 float s0 = 0.f, s1 = 0.f;
 uint32_t pb[NU][2];
#pragma unroll
 for (int ui = 0; ui < NU; ui++) {
	float const p0 = g_ex2(sc[ui][0] - n0), p1 = g_ex2(sc[ui][1] - n1);
	float const p2 = g_ex2(sc[ui][2] - n0), p3 = g_ex2(sc[ui][3] - n1);
	s0 += p0 + p2; s1 += p1 + p3;
	pb[ui][0] = g_movt(g_h2(p0, p1));
	pb[ui][1] = g_movt(g_h2(p2, p3));
 }
 l0 = l0 * f0 + s0; l1 = l1 * f1 + s1;
#pragma unroll
 for (int mt = 0; mt < 4; mt++) { o[mt][0] *= f0; o[mt][1] *= f1; o[mt][2] *= f0; o[mt][3] *= f1; }
 int const mi = lane >> 3, pr = g_pi(lane & 7);
#pragma unroll
 for (int ui = 0; ui < NU; ui++) {
	int const u = u0 + ui * ustep;
	const uint8_t* vrow = V + (16 * u + (mi & 1) * 8 + pr) * G_RB;
#pragma unroll
	for (int jp = 0; jp < 2; jp++) {
	 int const ch = kvh * 4 + 2 * jp + (mi >> 1);
	 uint32_t y0, y1, y2, y3;
	 g_ldsm4t(y0, y1, y2, y3, vrow + ((ch ^ pr) << 4));
	 uint32_t e0, d0, e1, d1, e2, d2, e3, d3;
	 g_cvt4(g_prmt(y0), e0, d0); g_cvt4(g_prmt(y1), e1, d1);
	 g_cvt4(g_prmt(y2), e2, d2); g_cvt4(g_prmt(y3), e3, d3);
	 g_mma(o[2 * jp], e0, e2, e1, e3, pb[ui][0], pb[ui][1]);
	 g_mma(o[2 * jp + 1], d0, d2, d1, d3, pb[ui][0], pb[ui][1]);
	}
 }
}
__device__ __forceinline__ void s_cpa16(void* dst, const void* src, uint64_t pol) {
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(g_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ uint64_t s_pol_first() {
 uint64_t p = 0;
 return p;
}
__device__ __forceinline__ void s_st4(float* dst, float4 v) {
 uint64_t pol;
 asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
 asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;"
			 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}
__device__ __forceinline__ void g_sincos(float ang, float* sn, float* cs) {
''',
_MOEX_B48,
_MOEX_T4.substitute(V0=r'''__device__ __forceinline__ void sdf_merge_tail(const float* __restrict__ ws, int b, int NS, unsigned int* __restrict__ tick,
											 const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
											 float v_scale, float eps, int tid) {
 __shared__ int s_last;
 __threadfence();
 __syncthreads();
 if (tid == 0) {
	unsigned const tinc = blockIdx.x == 0 ? 257u - (unsigned)NS : 1u;
	unsigned const old = atomicAdd(&tick[b], tinc);
	s_last = ((old + tinc) & 255u) == 0u;
 }
 __syncthreads();
 if (!s_last) return;
 __threadfence();
''', V1=r''' uint2 const graw = *reinterpret_cast<const uint2*>(qkv + (long long)b * G_QKVW + (G_HQ + 2 * G_HKV) * G_D + hq * G_D + dq);
 float M = G_MINIT, Ls = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
''', V2=r'''	 if (p < NS) {
''', V3=r'''''', V4=r'''''', V5=r''''''),
r'''#define ENG_TAIL 8
''',
_MOEX_T4.substitute(V0=r'''__device__ __forceinline__ void eng_fold_out(const float* __restrict__ ws, int b, int s, int NS, uint2 graw, __nv_bfloat16* __restrict__ out,
											float v_scale, float eps, int tid, float M, float Ls, float a0, float a1, float a2, float a3) {
''', V1=r''' float const oM = M, oL = Ls;
 float4 const oA = make_float4(a0, a1, a2, a3);
 M = G_MINIT; Ls = 0.f; a0 = 0.f; a1 = 0.f; a2 = 0.f; a3 = 0.f;
 if (NS == 4) {
	float2 ml[4];
	float4 ov[4];
#pragma unroll
	for (int j = 0; j < 4; j++) {
	 if (j != s) {
		const float* rp = ws + (((long long)b * 4 + j) * G_HQ + hq) * 72;
		ml[j] = __ldcg(reinterpret_cast<const float2*>(rp + G_D));
		ov[j] = __ldcg(reinterpret_cast<const float4*>(rp + dq));
	 } else {
		ml[j] = make_float2(oM, oL); ov[j] = oA;
	 }
	}
	float const Mn = fmaxf(M, fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x)));
#pragma unroll
	for (int j = 0; j < 4; j++) {
	 float const w = g_ex2(ml[j].x - Mn);
	 Ls += ml[j].y * w; a0 += ov[j].x * w; a1 += ov[j].y * w; a2 += ov[j].z * w; a3 += ov[j].w * w;
	}
	M = Mn;
 } else
''', V2=r'''	 if (p < NS && p != s) {
''', V3=r'''	 } else if (p == s) {
		ml[j] = make_float2(oM, oL); ov[j] = oA;
''', V4=r'''''', V5=r''''''),
r'''__device__ __forceinline__ void eng_tail(const float* __restrict__ ws, int b, int s, int NS, unsigned int* __restrict__ tick,
										uint2 graw, __nv_bfloat16* __restrict__ out, float v_scale, float eps, int tid,
										float M, float Ls, float a0, float a1, float a2, float a3) {
 __shared__ int eng_last;
 __syncthreads();
 if (tid == 0) {
	unsigned old;
	const unsigned tinc = s == 0 ? 257u - (unsigned)NS : 1u;
	asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(tick + b), "r"(tinc) : "memory");
	eng_last = ((old + tinc) & 255u) == 0u;
 }
 __syncthreads();
 if (!eng_last) return;
 eng_fold_out(ws, b, s, NS, graw, out, v_scale, eps, tid, M, Ls, a0, a1, a2, a3);
}
__device__ __forceinline__ int s6_owner(int hq, int NS) {
 int o = (hq * NS) / 16;
 if (((o + 1) * 16) / NS <= hq) o++;
 return o;
}
''',
_MOEX_T0.substitute(V0=r'''template <bool CLUSTER>
''', V1=r'''sdf_kernel(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ page_table, int pt_stride,
''', V2=r''' G2Smem* smp = reinterpret_cast<G2Smem*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
 if constexpr (CLUSTER) smp = reinterpret_cast<G2Smem*>(smem_raw + ((1024u - (g_u32(smem_raw) & 1023u)) & 1023u));
 G2Smem& sm = *smp;
 const bool tE_ = gridDim.y >= 12 && gridDim.y <= 32;
''', V3=r''' uint2 eng_graw = make_uint2(0u, 0u);
 if constexpr (CLUSTER) {
	int const h0 = (s * G_HQ) / NS, nh = ((s + 1) * G_HQ) / NS - h0;
	if (tid == 0) {
	 uint32_t const mb = g_u32(&sm.mrx);
	 asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
	 asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(NS * nh * (G_D + 2) * 4) : "memory");
	}
	asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
 }
''', V4=r'''''', V5=r'''''', V6=r''' if (ntcta && warp < 4) newrow = cache_loc[b];
''', V7=r''' int const ntr = (p1 - p0) - (ntiles - 1) * G_TR;
 bool const ntslot = !CLUSTER && ntcta && ntiles > 0 && ntiles <= G_ST && ntr < G_TR;
''', V8=r''' int const gch = tid & 7, grs = tid >> 3;
 uint64_t const gpol = s_pol_first();
 int rws[G_ST][4];
''', V9=r''' for (int it = 0; it < G_ST; it++)
#pragma unroll
	for (int k = 0; k < 4; k++) {
	 int const pos = p0 + it * G_TR + grs + 32 * k;
	 rws[it][k] = (it < ntiles && pos < p1) ? ptb[pos] : -1;
	}
 asm volatile("griddepcontrol.wait;" ::: "memory");
 if constexpr (CLUSTER) {
	int const h0 = (s * G_HQ) / NS, nh = ((s + 1) * G_HQ) / NS - h0;
	if (tid < nh * 16)
	 eng_graw = __ldcg(reinterpret_cast<const uint2*>(qrow + (G_HQ + 2 * G_HKV) * G_D + (h0 + (tid >> 4)) * G_D + (tid & 15) * 4));
 } else {
	if (tick) eng_graw = __ldcg(reinterpret_cast<const uint2*>(qrow + (G_HQ + 2 * G_HKV) * G_D + (tid >> 4) * G_D + (tid & 15) * 4));
''', V10=r''' const __nv_bfloat16* qp = qrow + (kvh * G_GRP + g) * G_D + 16 * c;
 uint4 const qa = __ldcg(reinterpret_cast<const uint4*>(qp)), qc = __ldcg(reinterpret_cast<const uint4*>(qp + 8));
 __nv_bfloat162 nx = __floats2bfloat162_rn(0.f, 0.f);
 if (ntcta && warp < 4) {
	int const kh = warp >> 1, isv = warp & 1;
	unsigned const nxw = __ldcg(reinterpret_cast<const unsigned*>(qrow + (G_HQ + (isv ? G_HKV : 0) + kh) * G_D + 2 * lane));
	nx = *reinterpret_cast<const __nv_bfloat162*>(&nxw);
''', V11=r'''''', V12=r'''#pragma unroll
	 for (int k = 0; k < 4; k++) {
		int const gi = grs + 32 * k;
		int const off = gi * G_RB + ((gch ^ (gi & 7)) << 4);
		if (rws[it][k] >= 0) {
		 s_cpa16(&sm.kt[it][0] + off, k_cache + (long long)rws[it][k] * G_RB + gch * 16, gpol);
		 s_cpa16(&sm.vt[it][0] + off, v_cache + (long long)rws[it][k] * G_RB + gch * 16, gpol);
		} else if (!(ntslot && it == ntiles - 1 && gi == ntr)) {
		 *reinterpret_cast<uint4*>(&sm.kt[it][0] + off) = make_uint4(0u, 0u, 0u, 0u);
		 *reinterpret_cast<uint4*>(&sm.vt[it][0] + off) = make_uint4(0u, 0u, 0u, 0u);
		}
	 }
''', V13=r'''	asm volatile("cp.async.commit_group;" ::: "memory");
''', V14=r'''	if (!ntslot) {
	 reinterpret_cast<uint4*>(sm.nk)[tid] = make_uint4(0u, 0u, 0u, 0u);
	 __syncthreads();
	}
''', V15=r'''	 uint8_t* dst = ntslot ? (isv ? &sm.vt[ntiles - 1][0] : &sm.kt[ntiles - 1][0]) + ntr * G_RB +
													 ((((kh * 4 + (lane >> 3)) ^ (ntr & 7))) << 4) + ((2 * lane) & 15)
												 : (isv ? sm.nv : sm.nk) + ((((kh * 4 + (lane >> 3)) ^ 0) << 4) + ((2 * lane) & 15));
''', V16=r'''	if (!ntslot) {
	 __syncthreads();
	 if (wi == 0) g_tile<1>(sm.nk, sm.nv, 0, 0, kvh, c, pg, lane, true, 0, 1, false, nonew, qb, o, m0, m1, l0, l1);
	}
''', V17=r'''	asm volatile("cp.async.wait_group %0;" :: "n"(G_ST - 1) : "memory");
	__syncthreads();
	if (tE_ && it == ntiles - 1) asm volatile("griddepcontrol.launch_dependents;");
''', V18=r'''	long long const tlim = (ntslot && it == ntiles - 1) ? (long long)p1 + 1 : (long long)p1;
	g_tile<2>(&sm.kt[stg][0], &sm.vt[stg][0], wi, 4, kvh, c, pg, lane, tp + G_TR > tlim, tp, tlim, false, nonew, qb, o,
''', V19=r'''#pragma unroll
	 for (int k = 0; k < 4; k++) {
		int const gi = grs + 32 * k;
		int const pos = p0 + nt * G_TR + gi;
		int const off = gi * G_RB + ((gch ^ (gi & 7)) << 4);
		if (pos < p1) {
		 long long const row = ptb[pos];
		 s_cpa16(&sm.kt[stg][0] + off, k_cache + row * G_RB + gch * 16, gpol);
		 s_cpa16(&sm.vt[stg][0] + off, v_cache + row * G_RB + gch * 16, gpol);
		} else {
		 *reinterpret_cast<uint4*>(&sm.kt[stg][0] + off) = make_uint4(0u, 0u, 0u, 0u);
		 *reinterpret_cast<uint4*>(&sm.vt[stg][0] + off) = make_uint4(0u, 0u, 0u, 0u);
		}
	 }
''', V20=r'''	asm volatile("cp.async.commit_group;" ::: "memory");
''', V21=r''' if (!(tE_ && ntiles > 0))
 asm volatile("griddepcontrol.launch_dependents;");
''', V22=r''' asm volatile("cp.async.wait_all;" ::: "memory");
''', V23=r''' if constexpr (CLUSTER) {
''', V24=r'''	for (int h = 0; h < 2; h++) {
	 int const d0 = 32 * h + 2 * g;
	 *reinterpret_cast<float2*>(&po[warp][2 * c][d0]) = make_float2(o[2 * h][0], o[2 * h + 1][0]);
	 *reinterpret_cast<float2*>(&po[warp][2 * c + 1][d0]) = make_float2(o[2 * h][1], o[2 * h + 1][1]);
	 *reinterpret_cast<float2*>(&po[warp][2 * c][d0 + 16]) = make_float2(o[2 * h][2], o[2 * h + 1][2]);
	 *reinterpret_cast<float2*>(&po[warp][2 * c + 1][d0 + 16]) = make_float2(o[2 * h][3], o[2 * h + 1][3]);
	}
	if (g == 0) {
	 *reinterpret_cast<float2*>(&po[warp][2 * c][G_D]) = make_float2(m0, l0);
	 *reinterpret_cast<float2*>(&po[warp][2 * c + 1][G_D]) = make_float2(m1, l1);
	}
 } else {
#pragma unroll
	for (int mt = 0; mt < 4; mt++) {
	 int const dA = 32 * (mt >> 1) + 2 * g + (mt & 1), dB = dA + 16;
	 po[warp][2 * c][dA] = o[mt][0]; po[warp][2 * c + 1][dA] = o[mt][1];
	 po[warp][2 * c][dB] = o[mt][2]; po[warp][2 * c + 1][dB] = o[mt][3];
	}
	if (g == 0) {
	 po[warp][2 * c][G_D] = m0; po[warp][2 * c][G_D + 1] = l0;
	 po[warp][2 * c + 1][G_D] = m1; po[warp][2 * c + 1][G_D + 1] = l1;
	}
''', V25=r''' float eng_M = G_MINIT, eng_L = 0.f, eng_a0 = 0.f, eng_a1 = 0.f, eng_a2 = 0.f, eng_a3 = 0.f;
''', V26=r'''	float M = G_MINIT, Ls = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
	if constexpr (CLUSTER) {
	 float2 mlw[4];
	 float4 ovw[4];
''', V27=r'''	 for (int w = 0; w < 4; w++) {
		mlw[w] = *reinterpret_cast<const float2*>(&po[kh * 4 + w][hl][G_D]);
		ovw[w] = *reinterpret_cast<const float4*>(&po[kh * 4 + w][hl][dq]);
	 }
	 M = fmaxf(fmaxf(mlw[0].x, mlw[1].x), fmaxf(mlw[2].x, mlw[3].x));
''', V28=r'''	 for (int w = 0; w < 4; w++) {
		float const wt = g_ex2(mlw[w].x - M);
		Ls += mlw[w].y * wt;
		a[0] += ovw[w].x * wt; a[1] += ovw[w].y * wt; a[2] += ovw[w].z * wt; a[3] += ovw[w].w * wt;
	 }
	} else {
''', V29=r'''	 for (int w = 0; w < 4; w++) M = fmaxf(M, po[kh * 4 + w][hl][G_D]);
#pragma unroll
	 for (int w = 0; w < 4; w++) {
		float const wt = g_ex2(po[kh * 4 + w][hl][G_D] - M);
		Ls += po[kh * 4 + w][hl][G_D + 1] * wt;
#pragma unroll
		for (int j = 0; j < 4; j++) a[j] += po[kh * 4 + w][hl][dq + j] * wt;
	 }
''', V30=r'''	if constexpr (CLUSTER) {
	 eng_M = M; eng_L = Ls; eng_a0 = a[0]; eng_a1 = a[1]; eng_a2 = a[2]; eng_a3 = a[3];
	} else {
	 float* wp = ws + (((long long)b * NS + s) * G_HQ + hq) * 72;
	 s_st4(wp + dq, make_float4(a[0], a[1], a[2], a[3]));
	 if ((tid & 15) < 2) s_st4(wp + G_D + 4 * (tid & 15), (tid & 15) == 0 ? make_float4(M, Ls, 0.f, 0.f) : make_float4(0.f, 0.f, 0.f, 0.f));
	 eng_M = M; eng_L = Ls; eng_a0 = a[0]; eng_a1 = a[1]; eng_a2 = a[2]; eng_a3 = a[3];
	}
''', V31=r''' if constexpr (CLUSTER) {
	int const hq = tid >> 4, dq = (tid & 15) * 4;
	int const own = s6_owner(hq, NS), row = s * 3 + (hq - (own * G_HQ) / NS);
	asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
	{
	 uint32_t dst, mbr;
	 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(g_u32(&sm.rcv[row][dq])), "r"(own));
	 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mbr) : "r"(g_u32(&sm.mrx)), "r"(own));
	 asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
				 :: "r"(dst), "f"(eng_a0), "f"(eng_a1), "f"(eng_a2), "f"(eng_a3), "r"(mbr) : "memory");
	 if ((tid & 15) == 0) {
		uint32_t dm;
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dm) : "r"(g_u32(&sm.rcv[row][G_D])), "r"(own));
		asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
					:: "r"(dm), "f"(eng_M), "f"(eng_L), "r"(mbr) : "memory");
	 }
	}
	int const h0 = (s * G_HQ) / NS, nh = ((s + 1) * G_HQ) / NS - h0;
	if (tid < nh * 16) {
	 __nv_bfloat162 const g01 = *reinterpret_cast<const __nv_bfloat162*>(&eng_graw.x);
	 __nv_bfloat162 const g23 = *reinterpret_cast<const __nv_bfloat162*>(&eng_graw.y);
	 float const s0 = 1.f / (1.f + __expf(-__bfloat162float(g01.x))), s1 = 1.f / (1.f + __expf(-__bfloat162float(g01.y)));
	 float const s2 = 1.f / (1.f + __expf(-__bfloat162float(g23.x))), s3 = 1.f / (1.f + __expf(-__bfloat162float(g23.y)));
	 mb_wait(&sm.mrx, 0);
	 int const k = tid >> 4, hqo = h0 + k;
	 unsigned const hm = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
	 float Ls = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
	 if (NS == 6) {
		float2 ml[6];
		float4 ov[6];
#pragma unroll
		for (int p = 0; p < 6; p++) {
		 ml[p] = *reinterpret_cast<const float2*>(&sm.rcv[p * 3 + k][G_D]);
		 ov[p] = *reinterpret_cast<const float4*>(&sm.rcv[p * 3 + k][dq]);
		}
		float const Mn = fmaxf(fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x)), fmaxf(ml[4].x, ml[5].x));
#pragma unroll
		for (int p = 0; p < 6; p++) {
		 float const w = g_ex2(ml[p].x - Mn);
		 Ls += ml[p].y * w; a0 += ov[p].x * w; a1 += ov[p].y * w; a2 += ov[p].z * w; a3 += ov[p].w * w;
		}
	 } else {
		float2 ml[8];
		float4 ov[8];
#pragma unroll
		for (int p = 0; p < 8; p++) {
		 int const pp = p < NS ? p : 0;
		 ml[p] = *reinterpret_cast<const float2*>(&sm.rcv[pp * 3 + k][G_D]);
		 ov[p] = *reinterpret_cast<const float4*>(&sm.rcv[pp * 3 + k][dq]);
		 if (p >= NS) ml[p] = make_float2(G_MINIT, 0.f);
		}
		float Mn = G_MINIT;
#pragma unroll
		for (int p = 0; p < 8; p++) Mn = fmaxf(Mn, ml[p].x);
#pragma unroll
		for (int p = 0; p < 8; p++) {
		 float const w = p < NS ? g_ex2(ml[p].x - Mn) : 0.f;
		 Ls += ml[p].y * w; a0 += ov[p].x * w; a1 += ov[p].y * w; a2 += ov[p].z * w; a3 += ov[p].w * w;
		}
	 }
	 float const inv = v_scale / Ls;
	 a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
	 float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
	 for (int o2 = 1; o2 < 16; o2 <<= 1) ss += __shfl_xor_sync(hm, ss, o2);
	 float const rn = rsqrtf(ss * (1.0f / G_D) + eps);
	 __nv_bfloat162 const r01 = __floats2bfloat162_rn(a0 * rn * s0, a1 * rn * s1);
	 __nv_bfloat162 const r23 = __floats2bfloat162_rn(a2 * rn * s2, a3 * rn * s3);
	 uint2 r;
	 r.x = *reinterpret_cast<const uint32_t*>(&r01);
	 r.y = *reinterpret_cast<const uint32_t*>(&r23);
	 *reinterpret_cast<uint2*>(out + (long long)b * (G_HQ * G_D) + hqo * G_D + dq) = r;
	}
 } else if (tick) {
	eng_tail(ws, b, s, NS, tick, eng_graw, out, v_scale, eps, tid, eng_M, eng_L, eng_a0, eng_a1, eng_a2, eng_a3);
 }
'''),
_MOEX_T0.substitute(V0=r'''''', V1=r'''sdft_kernel(const __grid_constant__ CUtensorMap tmk, const __grid_constant__ CUtensorMap tmv,
		 const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ page_table, int pt_stride,
''', V2=r''' G2Smem& sm = *reinterpret_cast<G2Smem*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
''', V3=r'''''', V4=r''' const __nv_bfloat16* qp = qrow + (kvh * G_GRP + g) * G_D + 16 * c;
 uint4 const qa = *reinterpret_cast<const uint4*>(qp), qc = *reinterpret_cast<const uint4*>(qp + 8);
''', V5=r''' __nv_bfloat162 nx = __floats2bfloat162_rn(0.f, 0.f);
''', V6=r''' if (ntcta && warp < 4) {
	int const kh = warp >> 1, isv = warp & 1;
	nx = *reinterpret_cast<const __nv_bfloat162*>(qrow + (G_HQ + (isv ? G_HKV : 0) + kh) * G_D + 2 * lane);
	newrow = cache_loc[b];
 }
''', V7=r'''''', V8=r''' int const gr = tid & 127;
 const CUtensorMap* gmap = (tid < 128) ? &tmk : &tmv;
 int prw[G_ST];
''', V9=r''' for (int it = 0; it < G_ST; it++) {
	int const pos = p0 + it * G_TR + gr;
	prw[it] = (it < ntiles && pos < p1) ? ptb[pos] : -1;
''', V10=r''' if (tid == 0) {
	for (int st = 0; st < G_ST; st++) mb_init(&sm.full[st], 1);
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
''', V11=r''' __syncthreads();
''', V12=r'''	 if (tid == 0) mb_expect(&sm.full[it], 2 * G_TR * G_RB);
	 tma2d((tid < 128 ? &sm.kt[it][0] : &sm.vt[it][0]) + gr * G_RB, gmap, 0, prw[it], &sm.full[it], 0ull);
''', V13=r'''''', V14=r'''	reinterpret_cast<uint4*>(sm.nk)[tid] = make_uint4(0u, 0u, 0u, 0u);
	__syncthreads();
''', V15=r'''	 uint8_t* dst = (isv ? sm.nv : sm.nk) + ((((kh * 4 + (lane >> 3)) ^ 0) << 4) + ((2 * lane) & 15));
''', V16=r'''	__syncthreads();
	if (wi == 0) g_tile<1>(sm.nk, sm.nv, 0, 0, kvh, c, pg, lane, true, 0, 1, false, nonew, qb, o, m0, m1, l0, l1);
''', V17=r'''	mb_wait(&sm.full[stg], (it / G_ST) & 1);
''', V18=r'''	g_tile<2>(&sm.kt[stg][0], &sm.vt[stg][0], wi, 4, kvh, c, pg, lane, tp + G_TR > p1, tp, p1, false, nonew, qb, o,
''', V19=r'''	 int const pos = p0 + nt * G_TR + gr;
	 int const row = (pos < p1) ? ptb[pos] : -1;
	 if (tid == 0) mb_expect(&sm.full[stg], 2 * G_TR * G_RB);
	 tma2d((tid < 128 ? &sm.kt[stg][0] : &sm.vt[stg][0]) + gr * G_RB, gmap, 0, row, &sm.full[stg], 0ull);
''', V20=r'''''', V21=r'''''', V22=r'''''', V23=r'''''', V24=r''' for (int mt = 0; mt < 4; mt++) {
	int const dA = 32 * (mt >> 1) + 2 * g + (mt & 1), dB = dA + 16;
	po[warp][2 * c][dA] = o[mt][0]; po[warp][2 * c + 1][dA] = o[mt][1];
	po[warp][2 * c][dB] = o[mt][2]; po[warp][2 * c + 1][dB] = o[mt][3];
 }
 if (g == 0) {
	po[warp][2 * c][G_D] = m0; po[warp][2 * c][G_D + 1] = l0;
	po[warp][2 * c + 1][G_D] = m1; po[warp][2 * c + 1][G_D + 1] = l1;
''', V25=r'''''', V26=r'''	float M = G_MINIT;
''', V27=r'''	for (int w = 0; w < 4; w++) M = fmaxf(M, po[kh * 4 + w][hl][G_D]);
	float Ls = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
''', V28=r'''	for (int w = 0; w < 4; w++) {
	 float const wt = g_ex2(po[kh * 4 + w][hl][G_D] - M);
	 Ls += po[kh * 4 + w][hl][G_D + 1] * wt;
''', V29=r'''	 for (int j = 0; j < 4; j++) a[j] += po[kh * 4 + w][hl][dq + j] * wt;
''', V30=r'''	float* wp = ws + (((long long)b * NS + s) * G_HQ + hq) * 72;
	s_st4(wp + dq, make_float4(a[0], a[1], a[2], a[3]));
	if ((tid & 15) < 2) s_st4(wp + G_D + 4 * (tid & 15), (tid & 15) == 0 ? make_float4(M, Ls, 0.f, 0.f) : make_float4(0.f, 0.f, 0.f, 0.f));
''', V31=r''' if (tick) sdf_merge_tail(ws, b, NS, tick, qkv, out, v_scale, eps, tid);
'''),
r'''__global__ void __launch_bounds__(64, 1)
sdfm_kernel(const float* __restrict__ ws, int NS, const __nv_bfloat16* __restrict__ qkv,
			__nv_bfloat16* __restrict__ out, float v_scale, float eps) {
 __shared__ float red[2][32][4];
 int const hq = (int)blockIdx.x, b = (int)blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 __nv_bfloat162 const g2 = *reinterpret_cast<const __nv_bfloat162*>(
	 qkv + (long long)b * G_QKVW + (G_HQ + 2 * G_HKV) * G_D + hq * G_D + 2 * lane);
 float M = G_MINIT, Ls = 0.f, a0 = 0.f, a1 = 0.f;
 for (int base = warp; base < NS; base += 2 * 16) {
	float2 ml[16], ov[16];
#pragma unroll
	for (int j = 0; j < 16; j++) {
	 int const p = base + 2 * j;
	 if (p < NS) {
		const float* rp = ws + (((long long)b * NS + p) * G_HQ + hq) * 72;
		ml[j] = __ldcg(reinterpret_cast<const float2*>(rp + G_D));
		ov[j] = __ldcg(reinterpret_cast<const float2*>(rp + 2 * lane));
	 } else {
		ml[j] = make_float2(G_MINIT, 0.f); ov[j] = make_float2(0.f, 0.f);
	 }
	}
	float Mn = M;
#pragma unroll
	for (int j = 0; j < 16; j++) Mn = fmaxf(Mn, ml[j].x);
	float const sc = g_ex2(M - Mn);
	Ls *= sc; a0 *= sc; a1 *= sc;
#pragma unroll
	for (int j = 0; j < 16; j++) {
	 float const wt = g_ex2(ml[j].x - Mn);
	 Ls += ml[j].y * wt; a0 += ov[j].x * wt; a1 += ov[j].y * wt;
	}
	M = Mn;
 }
 red[warp][lane][0] = M; red[warp][lane][1] = Ls; red[warp][lane][2] = a0; red[warp][lane][3] = a1;
 __syncthreads();
 if (warp == 0) {
	float const M2 = fmaxf(red[0][lane][0], red[1][lane][0]);
	float const w0 = g_ex2(red[0][lane][0] - M2), w1 = g_ex2(red[1][lane][0] - M2);
	float const L2 = red[0][lane][1] * w0 + red[1][lane][1] * w1;
	float b0 = red[0][lane][2] * w0 + red[1][lane][2] * w1, b1 = red[0][lane][3] * w0 + red[1][lane][3] * w1;
	float const inv = v_scale / L2;
	b0 *= inv; b1 *= inv;
	float const rn = rsqrtf(g_wsum(b0 * b0 + b1 * b1) * (1.0f / G_D) + eps);
	float const s0 = 1.f / (1.f + __expf(-__bfloat162float(g2.x)));
	float const s1 = 1.f / (1.f + __expf(-__bfloat162float(g2.y)));
	*reinterpret_cast<__nv_bfloat162*>(out + (long long)b * (G_HQ * G_D) + hq * G_D + 2 * lane) =
		__floats2bfloat162_rn(b0 * rn * s0, b1 * rn * s1);
 }
}
static PFN_cuTensorMapEncodeTiled_v12000 s_encode() {
 static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
 if (!fn) {
	void* p = nullptr;
	cudaDriverEntryPointQueryResult q;
	cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
	if (!p) throw std::runtime_error("cuTensorMapEncodeTiled not found");
	fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
 }
 return fn;
}
static CUtensorMap s_rowmap(const void* base, int64_t nrows) {
 CUtensorMap m{};
 cuuint64_t dims[2] = {(cuuint64_t)G_RB, (cuuint64_t)nrows};
 cuuint64_t strides[1] = {(cuuint64_t)G_RB};
 cuuint32_t box[2] = {G_RB, 1};
 cuuint32_t es[2] = {1, 1};
 CUresult r = s_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims, strides, box, es,
						 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
						 CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 if (r != CUDA_SUCCESS) throw std::runtime_error("sdf: row map encode failed");
 return m;
}
void sdf_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc,
				int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS,
				int64_t window, double qk_scale, double alpha, double k_rscale, double v_rscale, double v_scale,
				double eps, int64_t ws, int64_t dbgp, int64_t nrows, int64_t use_tma, int64_t tick, int64_t stream) {
 static bool configured = false;
 if (!configured) {
	cudaFuncSetAttribute(sdf_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(G2Smem) + 1024);
	cudaFuncSetAttribute(sdf_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(G2Smem) + 1024);
	cudaFuncSetAttribute(sdft_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(G2Smem) + 1024);
	configured = true;
 }
 cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
 const __nv_bfloat16* a_qkv = reinterpret_cast<const __nv_bfloat16*>(qkv);
 const int* a_pt = reinterpret_cast<const int*>(page_table);
 const int* a_sl = reinterpret_cast<const int*>(seq_lens);
 const long long* a_loc = reinterpret_cast<const long long*>(cache_loc);
 uint8_t* a_k = reinterpret_cast<uint8_t*>(k_cache);
 uint8_t* a_v = reinterpret_cast<uint8_t*>(v_cache);
 const float* a_f = reinterpret_cast<const float*>(inv_freq);
 float* a_ws = reinterpret_cast<float*>(ws);
 if (use_tma == 2) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)NS, (unsigned)B, 1);
	cfg.blockDim = dim3(256, 1, 1);
	cfg.dynamicSmemBytes = sizeof(G2Smem) + 1024;
	cfg.stream = st;
	cudaLaunchAttribute attr[2];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = (unsigned)NS;
''',
_MOEX_B25,
r'''	cudaError_t e = cudaLaunchKernelEx(&cfg, sdf_kernel<true>, a_qkv, a_pt, (int)pt_stride, a_sl, a_loc, a_k, a_v,
''',
_MOEX_B42,
r'''	if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
	return;
 }
 if (use_tma) {
	CUtensorMap tmk = s_rowmap(a_k, nrows), tmv = s_rowmap(a_v, nrows);
	sdft_kernel<<<dim3((unsigned)NS, (unsigned)B), 256, sizeof(G2Smem) + 1024, st>>>(
		tmk, tmv, a_qkv, a_pt, (int)pt_stride, a_sl, a_loc, a_k, a_v, a_f, (int)window, (float)qk_scale, (float)alpha,
		(float)k_rscale, (float)v_rscale, (float)eps, a_ws, reinterpret_cast<unsigned long long*>(dbgp),
		reinterpret_cast<unsigned int*>(tick), reinterpret_cast<__nv_bfloat16*>(out), (float)v_scale);
 } else {
	cudaLaunchConfig_t pcfg = {};
	pcfg.gridDim = dim3((unsigned)NS, (unsigned)B, 1);
	pcfg.blockDim = dim3(256, 1, 1);
	pcfg.dynamicSmemBytes = sizeof(G2Smem) + 1024;
	pcfg.stream = st;
	cudaLaunchAttribute pattr[1];
	pattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	pattr[0].val.programmaticStreamSerializationAllowed = 1;
	pcfg.attrs = pattr;
	pcfg.numAttrs = 1;
	cudaError_t pe = cudaLaunchKernelEx(&pcfg, sdf_kernel<false>, a_qkv, a_pt, (int)pt_stride, a_sl, a_loc, a_k, a_v,
''',
_MOEX_B42,
r'''	if (pe != cudaSuccess) throw std::runtime_error(cudaGetErrorString(pe));
 }
 if (!tick)
	sdfm_kernel<<<dim3(G_HQ, (unsigned)B), 64, 0, st>>>(a_ws, (int)NS, a_qkv, reinterpret_cast<__nv_bfloat16*>(out),
													 (float)v_scale, (float)eps);
}
std::vector<int64_t> sdf_occ(int64_t NS) {
 int const smem = (int)sizeof(G2Smem) + 1024;
 cudaFuncSetAttribute(sdf_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
''',
_MOEX_B29,
r''' cudaOccupancyMaxActiveClusters(&ncl, (void*)sdf_kernel<true>, &cfg);
 return {ncl};
}
}
#undef ENG_TAIL
#undef G_CLUSTER
#undef G_D
#undef G_GRP
#undef G_HINT
#undef G_HKV
#undef G_HQ
#undef G_L
#undef G_MINIT
#undef G_MP
#undef G_MW
#undef G_NCW
#undef G_NT
#undef G_PFGATE
#undef G_PO
#undef G_QKVW
#undef G_RB
#undef G_ST
#undef G_TR
#undef G_WSHINT
#undef S_HINT
#undef SDF_DSMEM_CLUSTER
std::vector<int64_t> muse_sdf_occ(int64_t NS) { return sdfns::sdf_occ(NS); }
void muse_sdf_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS, int64_t window, double qk_scale, double alpha, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp, int64_t nrows, int64_t use_tma, int64_t tick, int64_t stream) { sdfns::sdf_launch(qkv, page_table, pt_stride, seq_lens, cache_loc, k_cache, v_cache, inv_freq, out, B, NS, window, qk_scale, alpha, k_rscale, v_rscale, v_scale, eps, ws, dbgp, nrows, use_tma, tick, stream); }
#define V_ST 5
#define V_GRAN 128
#define V_TH 8.0f
#define V_PROF 0
#define V_ABL 0
#define V_CL2 1
#define V_SCL 1
#define V_NK2 1
#define V_CL3 1
#define V_NK3 1
#define V_IS 2
#define V_POG 72
#define V_PBF 1
#define V_MLS 1
#define V_FA3 5
#define V_FA3_PROF 0
#define V_FA3_VLATE 0
#define V_FA3_PROF2 0
#define V_FA3_NOPRO 0
#define V_FA3_PREDBG 0
#define V_FA3_EDUM 0
#define V_FA3_VSSS 3
#define V_FA3_SVIS 1
namespace vfgns {
namespace cg = cooperative_groups;
#define V_P2 0
#define V_RR 0
#define V_MINB 1
#define V_CL4 0
#define V_PDL 0
#define V_NKE 0
#define V_PROF3 0
#define V_FMASK 0
#define V_GPF 0
#define V_MRG2 0
#define V_CLB 1216
#define V_FUSEDM 0
#define V_PROF2 0
#define V_LS 0
#define V_DYN 0
#define V_DLA 2
#define V_NT (256 + (V_DYN ? 32 : 0))
#define V_L 8
#define V_HQ 16
#define V_HKV 2
#define V_D 64
#define V_QKVW ((2 * V_HQ + 2 * V_HKV) * V_D)
#define V_PO 68
#define V_PREC (V_PBF ? 40 : V_POG)
#define V_TTAIL 0
#define V_FM3 0
#define V_MOFF (V_PBF ? 32 : V_D)
#define V_MINIT (-1.0e30f)
#define V_TILE 16384
struct VSmem {
 uint8_t kt[V_ST][V_TILE];
 uint8_t vt[V_ST][V_TILE];
 uint8_t nk[4096];
 uint8_t nv[4096];
 uint8_t pt[2][2][8192];
 float al[2][64];
 float al2[2][2][64];
 unsigned long long mbm;
 unsigned long long dfull[V_ST], dempty[V_ST];
 int tix[V_ST];
 __device__ __forceinline__ uint8_t* scl_mrb() { return &kt[3][0]; }
};
__device__ __forceinline__ uint32_t v_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned long long v_now() {
 unsigned long long t;
 asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
 return t;
}
__device__ __forceinline__ uint64_t v_pol_first() {
 uint64_t p;
 asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
 return p;
}
__device__ __forceinline__ void v_cpa16(void* dst, const void* src) {
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(v_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void v_fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void v_wgbar(int h) { asm volatile("bar.sync %0, 128;" :: "r"(2 + h) : "memory"); }
__device__ __forceinline__ void v_allbar() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ bool v_wgbar_or(int h, bool v) {
 uint32_t r;
 asm volatile("{\n .reg .pred p, q;\n setp.ne.u32 q, %1, 0;\n bar.red.or.pred p, %2, 128, q;\n selp.u32 %0, 1, 0, p;\n}\n"
			 : "=r"(r) : "r"((uint32_t)v), "r"(2 + h) : "memory");
 return r != 0;
}
__device__ __forceinline__ float v_ex2(float x) {
 float y;
 asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
 return y;
}
__device__ __forceinline__ uint32_t v_prmt(uint32_t a, uint32_t b, uint32_t sel) {
 uint32_t r;
 asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
 return r;
}
__device__ __forceinline__ uint32_t v_e4m3x2(float lo, float hi) {
 return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float2 v_e4m3x2_dec(uint32_t two) {
 __half2_raw const h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xFFFFu), __NV_E4M3);
 return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
__device__ __forceinline__ void v_ldsm4t(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
			 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void v_sincos(float ang, float* sn, float* cs) {
''',
_MOEX_B48,
r'''__device__ __forceinline__ void v_sincos_cw32(float ang, float* sn, float* cs) {
''',
_MOEX_B40,
r'''__device__ __forceinline__ unsigned long long v_desc(uint32_t saddr) {
 return (unsigned long long)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) | (1ull << 62);
''',
_MOEX_B38,
r'''template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void v_fence_f32(float (&x)[N]) {
#pragma unroll
 for (int i = 0; i < N; i++) asm volatile("" : "+f"(x[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void v_fence_u32(uint32_t (&x)[N]) {
#pragma unroll
 for (int i = 0; i < N; i++) asm volatile("" : "+r"(x[i]) :: "memory");
}
__device__ __forceinline__ void v_fence_u16(uint32_t (&x)[4][4]) {
#pragma unroll
 for (int i = 0; i < 4; i++)
#pragma unroll
	for (int j = 0; j < 4; j++) asm volatile("" : "+r"(x[i][j]) :: "memory");
}
#define V_QK16_OUT "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
__device__ __forceinline__ void wg_qk16_0(uint32_t (&d)[32], const uint32_t (&a)[4], unsigned long long db) {
 asm volatile(
	 "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
	 "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n" V_QK16_OUT ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
	 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
		"=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
		"=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
		"=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
	 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wg_qk16_1(uint32_t (&d)[32], const uint32_t (&a)[4], unsigned long long db) {
 asm volatile(
	 "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
	 "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n" V_QK16_OUT ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
	 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
		"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
		"+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
		"+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
	 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wg_qk4_0(uint32_t (&d)[8], const uint32_t (&a)[4], unsigned long long db) {
 asm volatile(
	 "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
	 "wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3\n{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
	 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
	 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wg_qk4_1(uint32_t (&d)[8], const uint32_t (&a)[4], unsigned long long db) {
 asm volatile(
	 "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
	 "wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3\n{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
	 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
	 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ __half2 v_h2(uint32_t v) { return *reinterpret_cast<__half2*>(&v); }
__device__ __forceinline__ uint32_t v_u(__half2 v) { return *reinterpret_cast<uint32_t*>(&v); }
__device__ __forceinline__ void wg_pv(float (&d)[32], const uint32_t (&a)[4], unsigned long long db) {
 asm volatile(
	 "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
	 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3\n"
	 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
	 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
	 "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
	 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
		"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
		"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
		"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
	 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}
template <bool SLIDE, bool CL, bool SCLT = false, bool L2PW = false, bool PW0 = false>
__global__ void __launch_bounds__(V_NT, V_MINB)
vfg_kernel(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ page_table, int pt_stride,
		 const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
		 uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache, const float* __restrict__ inv_freq,
		 int window, float c2, float k_rscale, float v_rscale, float eps, float* __restrict__ ws,
		 unsigned long long* __restrict__ dbgp, __nv_bfloat16* __restrict__ out, float v_scale,
		 unsigned int* __restrict__ tick) {
 extern __shared__ uint8_t smem_raw[];
 VSmem& sm = *reinterpret_cast<VSmem*>(smem_raw + ((1024u - (v_u32(smem_raw) & 1023u)) & 1023u));
 int const s = (int)blockIdx.x, NS = (int)gridDim.x, b = (int)blockIdx.y;
 int const tid = threadIdx.x, lane = tid & 31;
 int const h = tid >> 7;
 int const w = (tid >> 5) & 3;
 int const g = lane >> 2, t = lane & 3;
 bool const ntcta = (s == NS - 1);
#define V_STAMP(i) do { if (dbgp && tid == 0) dbgp[((long long)b * NS + s) * 8 + (i)] = v_now(); } while (0)
 V_STAMP(0);
 __nv_bfloat162 gpre = __float2bfloat162_rn(0.f);
 if constexpr (CL) {
	unsigned const qr = cg::this_cluster().block_rank();
	int const R = 8 * (int)qr + (tid >> 5), tok = R >> 4, hq = R & 15;
	gpre = *reinterpret_cast<const __nv_bfloat162*>(
		qkv + ((long long)b * V_L + tok) * V_QKVW + (V_HQ + 2 * V_HKV) * V_D + hq * V_D + 2 * lane);
	if (tid == 0) {
	 uint32_t const mb = v_u32(&sm.mbm);
	 asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
	 asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(V_CL4 ? 16 * (8 * 128 + 8 * 4 + 8 * 4) : V_CL3 ? 16 * V_CLB : 16 * 8 * V_PO * 4) : "memory");
	}
	asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
 }
 if constexpr (SLIDE && !CL && SCLT) {
	if (tick == reinterpret_cast<unsigned int*>(1)) {
	 int const r0 = 8 * ((s * 16) / NS), r1 = 8 * (((s + 1) * 16) / NS);
	 if (tid == 0) {
		uint32_t const mb = v_u32(&sm.mbm);
		asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"((NS - 1) * (r1 - r0) * 144) : "memory");
	 }
	 asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	}
 }
 int const seq = seq_lens[b];
 int const lo = SLIDE ? max(0, seq - window + 1) : 0;
 int const n = seq - lo;
 int const chunk = (((n + NS - 1) / NS) + V_GRAN - 1) / V_GRAN * V_GRAN;
 int const p0 = min(seq, lo + s * chunk), p1 = min(seq, p0 + chunk);
 int const ntiles = (p1 - p0 + 127) >> 7;
 const int* ptb = page_table + (long long)b * pt_stride;
 if constexpr (PW0) asm volatile("griddepcontrol.wait;" ::: "memory");
 static_assert(!L2PW || (!SLIDE && !CL && !SCLT), "L2PW is exclusively for full non-cluster verify");
 uint2 qraw[2][4];
 if constexpr (!L2PW) {
#pragma unroll
	for (int e = 0; e < 2; e++) {
	 const __nv_bfloat16* qp = qkv + ((long long)b * V_L + 2 * w + e) * V_QKVW + (8 * h + g) * V_D;
#pragma unroll
	 for (int c4 = 0; c4 < 4; c4++) qraw[e][c4] = *reinterpret_cast<const uint2*>(qp + 16 * c4 + 4 * t);
	}
 }
 int const nu = tid >> 3, nd0 = (tid & 7) * 8;
 int const ntok = nu >> 2, nisv = (nu >> 1) & 1, nkh = nu & 1;
 uint4 nraw = make_uint4(0u, 0u, 0u, 0u);
 long long ncrow = 0;
 if (ntcta) {
	if constexpr (!L2PW) {
	 nraw = *reinterpret_cast<const uint4*>(qkv + ((long long)b * V_L + ntok) * V_QKVW + (V_HQ + nisv * V_HKV + nkh) * V_D + nd0);
	}
	ncrow = cache_loc[(long long)b * V_L + ntok];
 }
 float2 qfr[4] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f), make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
 float4 nfr = make_float4(0.f, 0.f, 0.f, 0.f);
 if (SLIDE) {
#pragma unroll
	for (int c4 = 0; c4 < 4; c4++) qfr[c4] = *reinterpret_cast<const float2*>(inv_freq + 8 * c4 + 2 * t);
	if (ntcta) nfr = *reinterpret_cast<const float4*>(inv_freq + nd0 / 2);
 }
 long long nk_crow = 0;
 float nk_ifr = 0.f;
 __nv_bfloat162 nk_kraw = __float2bfloat162_rn(0.f), nk_vraw = nk_kraw, nk_qraw = nk_kraw;
 if constexpr (CL) {
	unsigned const qr = cg::this_cluster().block_rank();
	int const ktok = (int)qr >> 1, kkh = (int)qr & 1;
	{
	 int const wj = tid >> 5;
	 nk_kraw = *reinterpret_cast<const __nv_bfloat162*>(qkv + ((long long)b * V_L + wj) * V_QKVW + (V_HQ + kkh) * V_D + 2 * lane);
	 nk_vraw = *reinterpret_cast<const __nv_bfloat162*>(qkv + ((long long)b * V_L + wj) * V_QKVW + (V_HQ + V_HKV + kkh) * V_D + 2 * lane);
	 nk_qraw = *reinterpret_cast<const __nv_bfloat162*>(qkv + ((long long)b * V_L + ktok) * V_QKVW + (8 * kkh + wj) * V_D + 2 * lane);
	}
	nk_crow = cache_loc[(long long)b * V_L + ktok];
	nk_ifr = inv_freq[lane];
 }
 uint32_t qf[2][4];
 int const gch = tid & 7, grs = tid >> 3;
 constexpr int VIS = CL ? V_ST : (SLIDE ? V_FA3_SVIS : V_IS);
 int rws[V_ST][4];
 if constexpr (!(V_DYN && !SLIDE && !CL)) {
#pragma unroll
	for (int it = 0; it < V_ST; it++)
#pragma unroll
	 for (int k = 0; k < 4; k++) {
		int const pos = p0 + it * 128 + grs + 32 * k;
		rws[it][k] = (it < ntiles && pos < p1) ? ptb[pos] : -1;
	 }
#if V_QFIRST
	static_assert(!L2PW, "L2PW requires !V_QFIRST");
 {
	float x[2][16];
#pragma unroll
	for (int e = 0; e < 2; e++) {
	 int const tok = 2 * w + e;
	 float ss = 0.f;
''',
_MOEX_B2,
r'''	if (dbgp) {
	 int sm_ = 0;
#pragma unroll
	 for (int it = 0; it < V_ST; it++)
#pragma unroll
		for (int k = 0; k < 4; k++) sm_ += rws[it][k];
	 if (tid == 0) dbgp[((long long)b * NS + s) * 8 + 5] = v_now() + (sm_ == 0x7fffffff ? 1 : 0);
	}
#pragma unroll
	for (int it = 0; it < VIS; it++) {
	 if (it < ntiles) {
#pragma unroll
		for (int k = 0; k < 4; k++) {
		 int const gi = grs + 32 * k;
		 int const off = gi * 128 + ((gch ^ (gi & 7)) << 4);
		 if (rws[it][k] >= 0) {
			v_cpa16(&sm.kt[it][0] + off, k_cache + (long long)rws[it][k] * 128 + gch * 16);
			v_cpa16(&sm.vt[it][0] + off, v_cache + (long long)rws[it][k] * 128 + gch * 16);
		 } else {
			*reinterpret_cast<uint4*>(&sm.kt[it][0] + off) = make_uint4(0u, 0u, 0u, 0u);
			*reinterpret_cast<uint4*>(&sm.vt[it][0] + off) = make_uint4(0u, 0u, 0u, 0u);
		 }
		}
	 }
	 asm volatile("cp.async.commit_group;" ::: "memory");
	}
 }
 if constexpr (!(V_DYN && !SLIDE && !CL)) V_STAMP(6);
 if constexpr (SLIDE && !CL && SCLT) {
	if (tick == reinterpret_cast<unsigned int*>(1)) {
	 int const r0 = 8 * ((s * 16) / NS), r1 = 8 * (((s + 1) * 16) / NS);
	 for (int R = r0 + tid; R < r1; R += 256)
		asm volatile("prefetch.global.L2 [%0];" :: "l"(qkv + ((long long)b * V_L + (R >> 4)) * V_QKVW + (V_HQ + 2 * V_HKV) * V_D + (R & 15) * V_D));
	}
 }
#if !V_QFIRST
 if constexpr (L2PW) {
	asm volatile("griddepcontrol.wait;" : "+l"(qkv) :: "memory");
#pragma unroll
	for (int e = 0; e < 2; e++) {
	 const __nv_bfloat16* qp = qkv + ((long long)b * V_L + 2 * w + e) * V_QKVW + (8 * h + g) * V_D;
#pragma unroll
	 for (int c4 = 0; c4 < 4; c4++) qraw[e][c4] = __ldcg(reinterpret_cast<const uint2*>(qp + 16 * c4 + 4 * t));
	}
	if (ntcta) {
	 nraw = __ldcg(reinterpret_cast<const uint4*>(qkv + ((long long)b * V_L + ntok) * V_QKVW + (V_HQ + nisv * V_HKV + nkh) * V_D + nd0));
	}
 }
 {
	float x[2][16];
#pragma unroll
	for (int e = 0; e < 2; e++) {
	 int const tok = 2 * w + e;
	 float ss = 0.f;
''',
_MOEX_B2,
r''' if (ntcta && !(CL && V_NK2 && V_CL2)) {
	for (int i = tid; i < 2 * 4096 / 16; i += 256) {
	 int const row = (i & 255) >> 3;
	 if (row >= V_L) reinterpret_cast<uint4*>(i < 256 ? sm.nk : sm.nv)[i & 255] = make_uint4(0u, 0u, 0u, 0u);
	}
	int const d0 = nd0, tok = ntok, isv = nisv, kh = nkh;
	uint4 const raw = nraw;
	float x[8];
	{
	 __nv_bfloat162 const* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
	 for (int i = 0; i < 4; i++) { x[2 * i] = __bfloat162float(p2[i].x); x[2 * i + 1] = __bfloat162float(p2[i].y); }
	}
	float ss = 0.f;
#pragma unroll
	for (int i = 0; i < 8; i++) ss += x[i] * x[i];
	ss += __shfl_xor_sync(0xffffffffu, ss, 1);
	ss += __shfl_xor_sync(0xffffffffu, ss, 2);
	ss += __shfl_xor_sync(0xffffffffu, ss, 4);
	if (!isv) {
	 float const rn = rsqrtf(ss * (1.0f / V_D) + eps);
#pragma unroll
	 for (int i = 0; i < 8; i++) x[i] *= rn;
	 if (SLIDE) {
		float const pf = (float)(seq + tok);
#pragma unroll
		for (int i2 = 0; i2 < 4; i2++) {
		 float sn, cs;
		 v_sincos_cw32(pf * (i2 == 0 ? nfr.x : i2 == 1 ? nfr.y : i2 == 2 ? nfr.z : nfr.w), &sn, &cs);
		 float const ev = x[2 * i2], od = x[2 * i2 + 1];
		 x[2 * i2] = ev * cs - od * sn; x[2 * i2 + 1] = ev * sn + od * cs;
		}
	 }
#pragma unroll
	 for (int i = 0; i < 8; i++) x[i] *= k_rscale;
	} else {
#pragma unroll
	 for (int i = 0; i < 8; i++) x[i] *= v_rscale;
	}
	uint2 q8;
	q8.x = v_e4m3x2(x[0], x[1]) | (v_e4m3x2(x[2], x[3]) << 16);
	q8.y = v_e4m3x2(x[4], x[5]) | (v_e4m3x2(x[6], x[7]) << 16);
	*reinterpret_cast<uint2*>((isv ? v_cache : k_cache) + ncrow * 128 + kh * 64 + d0) = q8;
	int const cb = kh * 64 + d0;
	*reinterpret_cast<uint2*>((isv ? sm.nv : sm.nk) + tok * 128 + ((((cb >> 4) ^ (tok & 7))) << 4) + (cb & 15)) = q8;
 }
 if constexpr (CL) {
	unsigned const qr = cg::this_cluster().block_rank();
	int const ktok = (int)qr >> 1, kkh = (int)qr & 1, wj = tid >> 5;
	float* kdec = reinterpret_cast<float*>(sm.nk);
	float* qdec = kdec + 8 * 65;
	float* vdec = qdec + 8 * 65;
	float2 kv = __bfloat1622float2(nk_kraw), qv = __bfloat1622float2(nk_qraw);
	float2 const vv = __bfloat1622float2(nk_vraw);
	float ks = kv.x * kv.x + kv.y * kv.y, qs = qv.x * qv.x + qv.y * qv.y;
#pragma unroll
	for (int o2 = 16; o2 > 0; o2 >>= 1) {
	 ks += __shfl_xor_sync(0xffffffffu, ks, o2);
	 qs += __shfl_xor_sync(0xffffffffu, qs, o2);
	}
	float const krn = rsqrtf(ks * (1.0f / V_D) + eps), qrn = rsqrtf(qs * (1.0f / V_D) + eps);
	float sk, ck, sq, cq;
	v_sincos_cw32((float)(seq + wj) * nk_ifr, &sk, &ck);
	v_sincos_cw32((float)(seq + ktok) * nk_ifr, &sq, &cq);
	kv.x *= krn; kv.y *= krn; qv.x *= qrn; qv.y *= qrn;
	uint32_t const k8 = v_e4m3x2((kv.x * ck - kv.y * sk) * k_rscale, (kv.x * sk + kv.y * ck) * k_rscale);
	uint32_t const q8 = v_e4m3x2(qv.x * cq - qv.y * sq, qv.x * sq + qv.y * cq);
	uint32_t const v8 = v_e4m3x2(vv.x * v_rscale, vv.y * v_rscale);
	if (wj == ktok) {
	 *reinterpret_cast<uint16_t*>(k_cache + nk_crow * 128 + kkh * 64 + 2 * lane) = (uint16_t)k8;
	 *reinterpret_cast<uint16_t*>(v_cache + nk_crow * 128 + kkh * 64 + 2 * lane) = (uint16_t)v8;
	}
	float2 const kd = v_e4m3x2_dec(k8), qd = v_e4m3x2_dec(q8), vd = v_e4m3x2_dec(v8);
	kdec[wj * 65 + 2 * lane] = kd.x; kdec[wj * 65 + 2 * lane + 1] = kd.y;
	qdec[wj * 65 + 2 * lane] = qd.x; qdec[wj * 65 + 2 * lane + 1] = qd.y;
	*reinterpret_cast<float2*>(vdec + wj * 64 + 2 * lane) = vd;
 }
 constexpr bool USE_LS = (V_LS != 0) || (!SLIDE);
 float o[32];
 std::conditional_t<USE_LS, float[1], float[32]> la;
#pragma unroll
 for (int i = 0; i < 32; i++) {
	o[i] = 0.f;
	if constexpr (!USE_LS) la[i] = 0.f;
 }
 float mref[2] = {V_MINIT, V_MINIT};
 float lsr[2] = {0.f, 0.f};
 int const tokA = 2 * w, tokB = 2 * w + 1;
 int const lowA = SLIDE ? seq + tokA - window + 1 : -0x40000000;
 int const lowB = SLIDE ? seq + tokB - window + 1 : -0x40000000;
 uint32_t const pt_base = v_u32(&sm.pt[h][0][0]);
 uint32_t const ones[4] = {0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u};
 __half2 const c8h = __float2half2_rn(8.f * c2);
 __half2 const lo2 = __float2half2_rn(1024.f);
 V_STAMP(1);
 auto tile = [&](auto nj8c, uint32_t kaddr, uint32_t vaddr, int tbase, int tlim, bool isnew) {
	constexpr int NJ8 = decltype(nj8c)::value;
	uint32_t sc[2 * NJ8];
	uint32_t const kb = kaddr + 64 * h;
	wg_fence();
	if constexpr (NJ8 == 16) { wg_qk16_0(sc, qf[0], v_desc(kb)); wg_qk16_1(sc, qf[1], v_desc(kb + 32)); }
	else { wg_qk4_0(sc, qf[0], v_desc(kb)); wg_qk4_1(sc, qf[1], v_desc(kb + 32)); }
	wg_commit();
	wg_wait0();
	bool const edge = !(V_ABL & 256) && (isnew || (tbase + 8 * NJ8 > tlim) || (SLIDE && (tbase < lowB)));
	if (edge) {
#pragma unroll
	 for (int j8 = 0; j8 < NJ8; j8++)
#pragma unroll
		for (int e = 0; e < 2; e++) {
		 int const pos = tbase + 8 * j8 + 2 * t + e;
		 bool vA = pos < tlim && pos >= lowA, vB = pos < tlim && pos >= lowB;
		 if (isnew) { vA = vA && (pos - seq) <= tokA; vB = vB && (pos - seq) <= tokB; }
		 uint32_t const keep = e ? 0x0000FFFFu : 0xFFFF0000u, neg = e ? 0xFC000000u : 0x0000FC00u;
		 if (!vA) sc[2 * j8] = (sc[2 * j8] & keep) | neg;
		 if (!vB) sc[2 * j8 + 1] = (sc[2 * j8 + 1] & keep) | neg;
		}
	}
	__half2 mA2 = v_h2(sc[0]), mB2 = v_h2(sc[1]);
#pragma unroll
	for (int j8 = 1; j8 < NJ8; j8++) { mA2 = __hmax2(mA2, v_h2(sc[2 * j8])); mB2 = __hmax2(mB2, v_h2(sc[2 * j8 + 1])); }
	float mxA = fmaxf(__low2float(mA2), __high2float(mA2)), mxB = fmaxf(__low2float(mB2), __high2float(mB2));
	mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
	mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
	mxA *= c2; mxB *= c2;
	float alA = 1.f, alB = 1.f;
	bool resc = false;
	if (mxA > mref[0] + 8.5f) {
	 float const nm = ceilf(mxA * 8.f) * 0.125f - 8.f;
	 resc = mref[0] > -1.0e29f; alA = v_ex2(mref[0] - nm); mref[0] = nm; lsr[0] *= alA;
	}
	if (mxB > mref[1] + 8.5f) {
	 float const nm = ceilf(mxB * 8.f) * 0.125f - 8.f;
	 resc = resc || mref[1] > -1.0e29f; alB = v_ex2(mref[1] - nm); mref[1] = nm; lsr[1] *= alB;
	}
	__half2 const bA = __float2half2_rn(mref[0] > -1.0e29f ? 1080.f - 8.f * mref[0] : -60000.f);
	__half2 const bB = __float2half2_rn(mref[1] > -1.0e29f ? 1080.f - 8.f * mref[1] : -60000.f);
#pragma unroll
	for (int j8 = 0; j8 < NJ8; j8++) {
	 sc[2 * j8] = v_u(__hmax2(__hfma2(v_h2(sc[2 * j8]), c8h, bA), lo2));
	 sc[2 * j8 + 1] = v_u(__hmax2(__hfma2(v_h2(sc[2 * j8 + 1]), c8h, bB), lo2));
	}
	{
	 int const rA = 16 * w + g, rB = rA + 8;
	 __half2 sA = __float2half2_rn(0.f), sB = sA;
#pragma unroll
''',
_MOEX_T21.substitute(V0=r'''	 for (int jj = 0; jj < NJ8 / 2; jj++) {
		uint32_t const wA = v_prmt(sc[4 * jj], sc[4 * jj + 2], 0x6420), wB = v_prmt(sc[4 * jj + 1], sc[4 * jj + 3], 0x6420);
		*reinterpret_cast<uint32_t*>(&sm.pt[h][0][0] + rA * 128 + ((jj ^ (rA & 7)) << 4) + 4 * t) = wA;
		*reinterpret_cast<uint32_t*>(&sm.pt[h][0][0] + rB * 128 + ((jj ^ (rB & 7)) << 4) + 4 * t) = wB;
''', V1=r'''	 if (t == 0) { sm.al[h][rA] = alA; sm.al[h][rB] = alB; }
	}
'''),
r'''	v_fence_async();
	bool const anyresc = v_wgbar_or(h, resc);
	if (anyresc) {
#pragma unroll
	 for (int jj = 0; jj < 8; jj++) {
		float2 const a2 = *reinterpret_cast<const float2*>(&sm.al[h][8 * jj + 2 * t]);
		o[4 * jj + 0] *= a2.x; o[4 * jj + 1] *= a2.y; o[4 * jj + 2] *= a2.x; o[4 * jj + 3] *= a2.y;
		if constexpr (!USE_LS) { la[4 * jj + 0] *= a2.x; la[4 * jj + 1] *= a2.y; la[4 * jj + 2] *= a2.x; la[4 * jj + 3] *= a2.y; }
	 }
	}
	uint32_t va[NJ8 / 4][4];
#pragma unroll
	for (int ks = 0; ks < NJ8 / 4; ks++) {
	 int const key = 32 * ks + 8 * (lane >> 3) + (lane & 7);
	 uint32_t r0, r1, r2, r3;
	 v_ldsm4t(r0, r1, r2, r3, vaddr + key * 128 + ((((4 * h + w) ^ (key & 7))) << 4));
	 va[ks][0] = v_prmt(r0, r1, 0x6420); va[ks][1] = v_prmt(r0, r1, 0x7531);
	 va[ks][2] = v_prmt(r2, r3, 0x6420); va[ks][3] = v_prmt(r2, r3, 0x7531);
	}
	wg_fence();
#pragma unroll
	for (int ks = 0; ks < NJ8 / 4; ks++) wg_pv(o, va[ks], v_desc(pt_base + 32 * ks));
	if constexpr (!USE_LS) {
#pragma unroll
	 for (int ks = 0; ks < NJ8 / 4; ks++) wg_pv(la, ones, v_desc(pt_base + 32 * ks));
	}
	wg_commit();
	wg_wait0();
	v_wgbar(h);
 };
 if (ntcta && !(V_ABL & 16) && !(CL && V_NK2 && V_CL2)) {
	v_fence_async();
	v_allbar();
	tile(std::integral_constant<int, 4>{}, v_u32(sm.nk), v_u32(sm.nv), seq, seq + V_L, true);
 }
 if (ntiles > 0) {
	constexpr int VISS = (VIS == V_ST) ? V_FA3_VSSS : VIS;
	static_assert(VISS >= 1 && VISS <= V_ST - 2 || VIS < V_ST, "ring lag");
	uint32_t sc[2][32];
	uint32_t va[2][4][4];
	auto gissue = [&](int j) {
	 {
		int const nt = j + VISS;
		if (nt >= VIS && nt < ntiles) {
		 int const nst = nt % V_ST;
		 uint32_t const sk = v_u32(&sm.kt[0][0]) + (uint32_t)nst * (uint32_t)V_TILE + (uint32_t)(grs * 128 + ((gch ^ (grs & 7)) << 4));
		 uint32_t const dv = v_u32(&sm.vt[0][0]) - v_u32(&sm.kt[0][0]);
#pragma unroll
		 for (int k = 0; k < 4; k++) {
			int row = -1;
			if (nt < V_ST) {
#pragma unroll
			 for (int q = VIS; q < V_ST; q++) row = (q == nt) ? rws[q][k] : row;
			} else {
			 int const pos = p0 + nt * 128 + grs + 32 * k;
			 row = pos < p1 ? ptb[pos] : -1;
			}
			uint32_t const sz = row >= 0 ? 16u : 0u;
			long long const ro = (long long)(row >= 0 ? row : 0) * 128 + gch * 16;
			asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sk + 4096u * k), "l"(k_cache + ro), "r"(sz) : "memory");
			asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sk + dv + 4096u * k), "l"(v_cache + ro), "r"(sz) : "memory");
		 }
		}
		asm volatile("cp.async.commit_group;" ::: "memory");
	 }
	};
	auto data_wait = [&](int j) {
	 if (j < VIS) asm volatile("cp.async.wait_group %0;" :: "n"(VIS - 1) : "memory");
	 else asm volatile("cp.async.wait_group %0;" :: "n"(VISS - 1) : "memory");
	 v_fence_async();
	 v_allbar();
	 if (j == 0) V_STAMP(2);
	 if constexpr (SLIDE) gissue(j);
	};
	auto issue_qk = [&](uint32_t (&s)[32], int j) {
	 uint32_t const kb = v_u32(&sm.kt[j % V_ST][0]) + 64 * h;
	 wg_fence();
	 wg_qk16_0(s, qf[0], v_desc(kb));
	 wg_qk16_1(s, qf[1], v_desc(kb + 32));
	 wg_commit();
	};
	auto issue_pv = [&](uint32_t (&a)[4][4], int buf) {
	 v_fence_f32(o); if constexpr (!USE_LS) v_fence_f32(la); v_fence_u16(a);
	 uint32_t const pd = v_u32(&sm.pt[h][buf][0]);
	 wg_fence();
#pragma unroll
	 for (int ks = 0; ks < 4; ks++) wg_pv(o, a[ks], v_desc(pd + 32 * ks));
	 if constexpr (!USE_LS) {
#pragma unroll
		for (int ks = 0; ks < 4; ks++) wg_pv(la, ones, v_desc(pd + 32 * ks));
	 }
	 wg_commit();
	};
	auto vfrags = [&](uint32_t (&a)[4][4], int j) {
	 uint32_t const vb = v_u32(&sm.vt[j % V_ST][0]);
#pragma unroll
	 for (int ks = 0; ks < 4; ks++) {
		int const key = 32 * ks + 8 * (lane >> 3) + (lane & 7);
		uint32_t r0, r1, r2, r3;
		v_ldsm4t(r0, r1, r2, r3, vb + key * 128 + ((((4 * h + w) ^ (key & 7))) << 4));
		a[ks][0] = v_prmt(r0, r1, 0x6420); a[ks][1] = v_prmt(r0, r1, 0x7531);
		a[ks][2] = v_prmt(r2, r3, 0x6420); a[ks][3] = v_prmt(r2, r3, 0x7531);
	 }
	 v_fence_u16(a);
	};
	auto softmax_store = [&](uint32_t (&s)[32], int j, int buf) -> bool {
	 int const tbase = p0 + j * 128, tlim = p1;
	 bool const edge = (tbase + 128 > tlim) || (SLIDE && (tbase < lowB));
	 if (edge) {
#pragma unroll
		for (int j8 = 0; j8 < 16; j8++)
#pragma unroll
		 for (int e = 0; e < 2; e++) {
			int const pos = tbase + 8 * j8 + 2 * t + e;
			bool const vA = pos < tlim && pos >= lowA, vB = pos < tlim && pos >= lowB;
			uint32_t const keep = e ? 0x0000FFFFu : 0xFFFF0000u, neg = e ? 0xFC000000u : 0x0000FC00u;
			if (!vA) s[2 * j8] = (s[2 * j8] & keep) | neg;
			if (!vB) s[2 * j8 + 1] = (s[2 * j8 + 1] & keep) | neg;
		 }
	 }
	 __half2 mA2, mB2;
	 if constexpr (SLIDE) {
	 __half2 tA[8], tB[8];
#pragma unroll
	 for (int i = 0; i < 8; i++) { tA[i] = __hmax2(v_h2(s[4 * i]), v_h2(s[4 * i + 2])); tB[i] = __hmax2(v_h2(s[4 * i + 1]), v_h2(s[4 * i + 3])); }
#pragma unroll
	 for (int i = 0; i < 4; i++) { tA[i] = __hmax2(tA[i], tA[i + 4]); tB[i] = __hmax2(tB[i], tB[i + 4]); }
#pragma unroll
	 for (int i = 0; i < 2; i++) { tA[i] = __hmax2(tA[i], tA[i + 2]); tB[i] = __hmax2(tB[i], tB[i + 2]); }
	 mA2 = __hmax2(tA[0], tA[1]); mB2 = __hmax2(tB[0], tB[1]);
	 } else {
		mA2 = v_h2(s[0]); mB2 = v_h2(s[1]);
#pragma unroll
		for (int j8 = 1; j8 < 16; j8++) { mA2 = __hmax2(mA2, v_h2(s[2 * j8])); mB2 = __hmax2(mB2, v_h2(s[2 * j8 + 1])); }
	 }
	 float mxA = fmaxf(__low2float(mA2), __high2float(mA2)), mxB = fmaxf(__low2float(mB2), __high2float(mB2));
	 mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
	 mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
	 mxA *= c2; mxB *= c2;
	 float alA = 1.f, alB = 1.f;
	 bool resc = false;
	 if (mxA > mref[0] + 8.5f) {
		float const nm = ceilf(mxA * 8.f) * 0.125f - 8.f;
		resc = mref[0] > -1.0e29f; alA = v_ex2(mref[0] - nm); mref[0] = nm; if constexpr (USE_LS) lsr[0] *= alA;
	 }
	 if (mxB > mref[1] + 8.5f) {
		float const nm = ceilf(mxB * 8.f) * 0.125f - 8.f;
		resc = resc || mref[1] > -1.0e29f; alB = v_ex2(mref[1] - nm); mref[1] = nm; if constexpr (USE_LS) lsr[1] *= alB;
	 }
	 __half2 const bA = __float2half2_rn(mref[0] > -1.0e29f ? 1080.f - 8.f * mref[0] : -60000.f);
	 __half2 const bB = __float2half2_rn(mref[1] > -1.0e29f ? 1080.f - 8.f * mref[1] : -60000.f);
#pragma unroll
	 for (int j8 = 0; j8 < 16; j8++) {
		s[2 * j8] = v_u(__hmax2(__hfma2(v_h2(s[2 * j8]), c8h, bA), lo2));
		s[2 * j8 + 1] = v_u(__hmax2(__hfma2(v_h2(s[2 * j8 + 1]), c8h, bB), lo2));
	 }
	 uint8_t* ptw = &sm.pt[h][buf][0];
	 int const rA = 16 * w + g, rB = rA + 8;
	 __half2 sA = __float2half2_rn(0.f), sB = sA;
#pragma unroll
''',
_MOEX_T21.substitute(V0=r'''	 for (int jj = 0; jj < 8; jj++) {
		uint32_t const wA = v_prmt(s[4 * jj], s[4 * jj + 2], 0x6420);
		uint32_t const wB = v_prmt(s[4 * jj + 1], s[4 * jj + 3], 0x6420);
		*reinterpret_cast<uint32_t*>(ptw + rA * 128 + ((jj ^ (rA & 7)) << 4) + 4 * t) = wA;
		*reinterpret_cast<uint32_t*>(ptw + rB * 128 + ((jj ^ (rB & 7)) << 4) + 4 * t) = wB;
''', V1=r'''	 if (t == 0) { sm.al2[h][buf][rA] = alA; sm.al2[h][buf][rB] = alB; }
	 v_fence_async();
	 return v_wgbar_or(h, resc);
	};
'''),
r'''	auto rescale = [&](bool anyresc, int buf) {
	 if (anyresc) {
#pragma unroll
		for (int jj = 0; jj < 8; jj++) {
		 float2 const a2 = *reinterpret_cast<const float2*>(&sm.al2[h][buf][8 * jj + 2 * t]);
		 o[4 * jj + 0] *= a2.x; o[4 * jj + 1] *= a2.y; o[4 * jj + 2] *= a2.x; o[4 * jj + 3] *= a2.y;
		 if constexpr (!USE_LS) { la[4 * jj + 0] *= a2.x; la[4 * jj + 1] *= a2.y; la[4 * jj + 2] *= a2.x; la[4 * jj + 3] *= a2.y; }
		}
	 }
	};
	auto mid = [&](auto pc, int j) {
	 constexpr int P = decltype(pc)::value, Q = P ^ 1;
	 issue_pv(va[Q], Q);
	 wg_wait<1>();
	 v_fence_u32(sc[P]);
	 vfrags(va[P], j);
	 bool const anyresc = softmax_store(sc[P], j, P);
	 wg_wait<0>();
	 v_fence_f32(o); if constexpr (!USE_LS) v_fence_f32(la);
	 rescale(anyresc, P);
	 data_wait(j + 1);
	 issue_qk(sc[Q], j + 1);
	};
	auto last = [&](auto pc, int j) {
	 constexpr int P = decltype(pc)::value, Q = P ^ 1;
	 issue_pv(va[Q], Q);
	 wg_wait<1>();
	 v_fence_u32(sc[P]);
	 vfrags(va[P], j);
	 bool const anyresc = softmax_store(sc[P], j, P);
	 wg_wait<0>();
	 v_fence_f32(o); if constexpr (!USE_LS) v_fence_f32(la);
	 rescale(anyresc, P);
	 issue_pv(va[P], P);
	 wg_wait<0>();
	 v_fence_f32(o); if constexpr (!USE_LS) v_fence_f32(la);
	};
	data_wait(0);
	issue_qk(sc[0], 0);
	if constexpr (!SLIDE) gissue(0);
	wg_wait<0>();
	v_fence_u32(sc[0]);
	{
	 bool const anyresc = softmax_store(sc[0], 0, 0);
	 rescale(anyresc, 0);
	}
	vfrags(va[0], 0);
	for (int j = 1; j < ntiles; j++) {
	 data_wait(j);
	 issue_qk(sc[0], j);
	 issue_pv(va[0], (j + 1) & 1);
	 if constexpr (!SLIDE) gissue(j);
	 wg_wait<1>();
	 v_fence_u32(sc[0]);
	 bool const anyresc = softmax_store(sc[0], j, j & 1);
	 wg_wait<0>();
	 v_fence_f32(o); if constexpr (!USE_LS) v_fence_f32(la);
	 rescale(anyresc, j & 1);
	 vfrags(va[0], j);
	}
	issue_pv(va[0], (ntiles - 1) & 1);
	wg_wait<0>();
	v_fence_f32(o); if constexpr (!USE_LS) v_fence_f32(la);
 }
 V_STAMP(3);
 if constexpr (SLIDE && !CL && !SCLT) {
	if (tick == nullptr) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 }
 asm volatile("cp.async.wait_all;" ::: "memory");
 if constexpr (USE_LS) {
	lsr[0] += __shfl_xor_sync(0xffffffffu, lsr[0], 1); lsr[0] += __shfl_xor_sync(0xffffffffu, lsr[0], 2);
	lsr[1] += __shfl_xor_sync(0xffffffffu, lsr[1], 1); lsr[1] += __shfl_xor_sync(0xffffffffu, lsr[1], 2);
 }
 if constexpr (CL) {
	cg::cluster_group cluster = cg::this_cluster();
	unsigned const q = cluster.block_rank();
	static_assert(V_ST >= 4, "cluster merge buffers live in ring stages 0..3");
	float (*mrg)[8][V_PO] = reinterpret_cast<float (*)[8][V_PO]>(&sm.kt[1][0]);
	__syncthreads();
	int const rlw_ = tid >> 5;
	float nk_m = V_MINIT, nk_l = 0.f, nk_o0 = 0.f, nk_o1 = 0.f;
	auto nk_run = [&]() {
	{
	 int const ktok = (int)q >> 1, kkh = (int)q & 1, wj = tid >> 5;
	 float* kdec = reinterpret_cast<float*>(sm.nk);
	 float* qdec = kdec + 8 * 65;
	 float* vdec = qdec + 8 * 65;
	 float* pp = vdec + 8 * 64;
	 if (!(V_ABL & 64)) {
		int const j = lane & 7, d0 = 16 * (lane >> 3);
		float d = 0.f;
#pragma unroll
		for (int i = 0; i < 16; i++) d += qdec[rlw_ * 65 + d0 + i] * kdec[j * 65 + d0 + i];
		d += __shfl_xor_sync(0xffffffffu, d, 8);
		d += __shfl_xor_sync(0xffffffffu, d, 16);
		float const sj = j <= ktok ? c2 * d : V_MINIT;
		float mx = sj;
		mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
		mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
		mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
		float const pj = j <= ktok ? v_ex2(sj - mx) : 0.f;
		float sl = pj;
		sl += __shfl_xor_sync(0xffffffffu, sl, 1);
		sl += __shfl_xor_sync(0xffffffffu, sl, 2);
		sl += __shfl_xor_sync(0xffffffffu, sl, 4);
		nk_m = mx; nk_l = sl;
		if (lane < 8) pp[rlw_ * 8 + lane] = pj;
		__syncwarp();
#pragma unroll
		for (int jj = 0; jj < V_L; jj++) {
		 float const p = pp[rlw_ * 8 + jj];
		 float2 const v = *reinterpret_cast<const float2*>(vdec + jj * 64 + 2 * lane);
		 nk_o0 += p * v.x; nk_o1 += p * v.y;
		}
	 }
	}
	};
	float* po = reinterpret_cast<float*>(&sm.vt[0][0]);
	uint8_t* const pob = &sm.vt[0][0];
	uint8_t* const mrb = &sm.kt[1][0];
	if (!(V_ABL & 32) && !V_CL4) {
	if (t == 0) {
	 int const rA = 16 * w + g, rB = rA + 8;
	 int const RA = (rA >> 3) * V_HQ + 8 * h + (rA & 7), RB = (rB >> 3) * V_HQ + 8 * h + (rB & 7);
	 *reinterpret_cast<float*>(pob + (RA >> 3) * V_CLB + 1152 + (RA & 7) * 4) = mref[0];
	 *reinterpret_cast<float*>(pob + (RB >> 3) * V_CLB + 1152 + (RB & 7) * 4) = mref[1];
	}
#pragma unroll
	for (int jj = 0; jj < 8; jj++)
#pragma unroll
	 for (int e = 0; e < 2; e++) {
		int const nq = 8 * jj + 2 * t + e;
		int const R = (nq >> 3) * V_HQ + 8 * h + (nq & 7);
		*reinterpret_cast<__nv_bfloat162*>(pob + (R >> 3) * V_CLB + (R & 7) * 144 + (16 * w + 2 * g) * 2) =
			__floats2bfloat162_rn(o[4 * jj + e], o[4 * jj + 2 + e]);
		if constexpr (!USE_LS) { if (w == 0 && g == 0) *reinterpret_cast<float*>(pob + (R >> 3) * V_CLB + 1184 + (R & 7) * 4) = la[4 * jj + e]; }
	 }
	}
	v_fence_async();
	__syncthreads();
	asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
	if (lane < 2 && !V_CL4) {
	 int const r = 2 * (tid >> 5) + lane;
	 uint32_t dst, mbr;
	 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(v_u32(mrb + q * V_CLB)), "r"(r));
	 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mbr) : "r"(v_u32(&sm.mbm)), "r"(r));
	 asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
				 :: "r"(dst), "r"(v_u32(pob + r * V_CLB)), "r"(V_CLB), "r"(mbr) : "memory");
	 asm volatile("cp.async.bulk.commit_group;" ::: "memory");
	}
	nk_run();
	if (dbgp && tid == 0) dbgp[((long long)b * NS + s) * 8 + 5] = v_now();
	asm volatile("{\n.reg .pred p;\nCLW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra CLW_%=;\n}\n"
				:: "r"(v_u32(&sm.mbm)) : "memory");
	if (dbgp && tid == 0) dbgp[((long long)b * NS + s) * 8 + 6] = v_now();
	int const rl = tid >> 5, R = 8 * (int)q + rl, tok = R >> 4, hq = R & 15;
	__nv_bfloat162 const g2 = gpre;
	float M = V_MINIT;
	if (V_ABL & 128) {
	 *reinterpret_cast<__nv_bfloat162*>(out + ((long long)b * V_L + tok) * (V_HQ * V_D) + hq * V_D + 2 * lane) =
		 __floats2bfloat162_rn(0.f, 0.f);
	 if (lane < 2) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
	 return;
	}
#pragma unroll
	for (int src = 0; src < 16; src++) M = fmaxf(M, *reinterpret_cast<const float*>(mrb + src * V_CLB + 1152 + rl * 4));
	float L2 = 0.f, b0 = 0.f, b1 = 0.f;
	M = fmaxf(M, nk_m);
	{
	 float const wt = v_ex2(nk_m - M);
	 L2 = nk_l * wt; b0 = nk_o0 * wt; b1 = nk_o1 * wt;
	}
#pragma unroll
	for (int src = 0; src < 16; src++) {
	 uint8_t const* blk = mrb + src * V_CLB;
	 float const wt = v_ex2(*reinterpret_cast<const float*>(blk + 1152 + rl * 4) - M);
	 float2 const ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(blk + rl * 144 + 4 * lane));
	 L2 += *reinterpret_cast<const float*>(blk + 1184 + rl * 4) * wt; b0 += ov.x * wt; b1 += ov.y * wt;
	}
	float const inv = v_scale / L2;
''',
_MOEX_B23,
r'''	V_STAMP(4);
	if (lane < 2 && !V_CL4) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
	return;
 }
 if constexpr (SLIDE && !CL && SCLT) {
	if (tick == reinterpret_cast<unsigned int*>(1)) {
	 constexpr int PRB = 144;
	 constexpr int BLK = 8 * PRB;
	 int const BPO = (16 + NS - 1) / NS;
	 uint8_t* const stg_h = &sm.pt[h][0][0];
	 uint8_t* const mrb = sm.scl_mrb();
	 int const t128 = tid & 127;
	 asm volatile("bar.sync %0, 128;" :: "r"(12 + h) : "memory");
	 if (t == 0) {
		*reinterpret_cast<float*>(stg_h + (2 * w * 8 + g) * PRB + 128) = mref[0];
		*reinterpret_cast<float*>(stg_h + ((2 * w + 1) * 8 + g) * PRB + 128) = mref[1];
	 }
#pragma unroll
	 for (int jj = 0; jj < 8; jj++)
#pragma unroll
		for (int e = 0; e < 2; e++) {
		 int const rl = 2 * t + e;
		 *reinterpret_cast<__nv_bfloat162*>(stg_h + (jj * 8 + rl) * PRB + (8 * w + g) * 4) =
				 __floats2bfloat162_rn(o[4 * jj + e], o[4 * jj + 2 + e]);
		 if constexpr (!USE_LS) { if (w == 0 && g == 0) *reinterpret_cast<float*>(stg_h + (jj * 8 + rl) * PRB + 132) = la[4 * jj + e]; }
		}
	 v_fence_async();
	 asm volatile("bar.sync %0, 128;" :: "r"(12 + h) : "memory");
	 asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
	 int const b0s = (s * 16) / NS, b1s = ((s + 1) * 16) / NS;
	 int const fnr = 8 * (b1s - b0s), fr0 = 8 * b0s;
	 if (t128 < 8) {
		int const blk = 2 * t128 + h;
		if (blk < b0s || blk >= b1s) {
		 int const o0 = (blk * NS) >> 4;
		 int const own = (((o0 + 1) * 16) / NS <= blk) ? (o0 + 1) : o0;
		 int const b0 = (own * 16) / NS;
		 uint32_t dst, mbr;
		 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(v_u32(mrb + (s * BPO + (blk - b0)) * BLK)), "r"(own));
		 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mbr) : "r"(v_u32(&sm.mbm)), "r"(own));
		 asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
					 :: "r"(dst), "r"(v_u32(stg_h + t128 * BLK)), "r"(BLK), "r"(mbr) : "memory");
		 asm volatile("cp.async.bulk.commit_group;" ::: "memory");
		}
	 }
	 for (int blk = b0s + (((b0s & 1) != h) ? 1 : 0); blk < b1s; blk += 2) {
		if (t128 < 72)
		 reinterpret_cast<uint4*>(mrb + (s * BPO + (blk - b0s)) * BLK)[t128] =
				 reinterpret_cast<const uint4*>(stg_h + (blk >> 1) * BLK)[t128];
	 }
	 int const k = 4 * (tid >> 5) + ((lane >> 3) & 3), l8 = lane & 7;
	 unsigned const hm = 0xffu << (lane & 24);
	 int const Rg = fr0 + (k < fnr ? k : 0);
	 uint4 const graw = *reinterpret_cast<const uint4*>(qkv + ((long long)b * V_L + (Rg >> 4)) * V_QKVW + (V_HQ + 2 * V_HKV) * V_D + (Rg & 15) * V_D + 8 * l8);
	 if (fnr > 0) {
		asm volatile("{\n.reg .pred p;\nSCW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra SCW_%=;\n}\n"
					:: "r"(v_u32(&sm.mbm)) : "memory");
	 }
	 __syncthreads();
	 if (k < fnr) {
		float ms[8], ls[8];
		uint4 ov[8];
#pragma unroll
		for (int p = 0; p < 8; p++) {
		 const uint8_t* rw = mrb + ((p < NS ? p : 0) * BPO * 8 + k) * PRB;
		 ms[p] = p < NS ? *reinterpret_cast<const float*>(rw + 128) : V_MINIT;
		 ls[p] = *reinterpret_cast<const float*>(rw + 132);
		 ov[p] = *reinterpret_cast<const uint4*>(rw + 16 * l8);
		}
		float M = V_MINIT;
#pragma unroll
		for (int p = 0; p < 8; p++) M = fmaxf(M, ms[p]);
		float Ls = 0.f, a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
		for (int p = 0; p < 8; p++) {
		 float const wt = v_ex2(ms[p] - M);
		 Ls += ls[p] * wt;
		 uint32_t const u[4] = {ov[p].x, ov[p].y, ov[p].z, ov[p].w};
#pragma unroll
		 for (int q = 0; q < 4; q++) {
			float2 const f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[q]));
			a[2 * q] += f.x * wt; a[2 * q + 1] += f.y * wt;
		 }
		}
		int const R = fr0 + k, tok = R >> 4, hq = R & 15;
		float const inv = v_scale / Ls;
		float ss = 0.f;
#pragma unroll
		for (int q = 0; q < 8; q++) { a[q] *= inv; ss += a[q] * a[q]; }
#pragma unroll
		for (int o2 = 1; o2 < 8; o2 <<= 1) ss += __shfl_xor_sync(hm, ss, o2);
		float const rn = rsqrtf(ss * (1.0f / V_D) + eps);
		uint32_t const gw[4] = {graw.x, graw.y, graw.z, graw.w};
		uint32_t rw4[4];
#pragma unroll
		for (int q = 0; q < 4; q++) {
		 float2 const gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[q]));
		 __nv_bfloat162 const r2 = __floats2bfloat162_rn(a[2 * q] * rn / (1.f + __expf(-gf.x)), a[2 * q + 1] * rn / (1.f + __expf(-gf.y)));
		 rw4[q] = *reinterpret_cast<const uint32_t*>(&r2);
		}
		*reinterpret_cast<uint4*>(out + ((long long)b * V_L + tok) * (V_HQ * V_D) + hq * V_D + 8 * l8) = make_uint4(rw4[0], rw4[1], rw4[2], rw4[3]);
	 }
	 if (t128 < 8) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
	 asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
	 return;
	}
 }
 float* wsb = ws + ((long long)b * NS + s) * (V_L * V_HQ) * V_PREC;
 float* mlh = reinterpret_cast<float*>(&sm.pt[h][0][0]);
#define V_MLW(R, j) mlh[(R) * 2 + (j)]
 if (t == 0) {
	int const rA = 16 * w + g, rB = rA + 8;
	int const RA = (rA >> 3) * V_HQ + 8 * h + (rA & 7), RB = (rB >> 3) * V_HQ + 8 * h + (rB & 7);
	V_MLW(RA, 0) = mref[0];
	V_MLW(RB, 0) = mref[1];
	if constexpr (USE_LS) {
	 V_MLW(RA, 1) = lsr[0];
	 V_MLW(RB, 1) = lsr[1];
	}
 }
#pragma unroll
 for (int jj = 0; jj < 8; jj++)
#pragma unroll
	for (int e = 0; e < 2; e++) {
	 int const nq = 8 * jj + 2 * t + e;
	 int const R = (nq >> 3) * V_HQ + 8 * h + (nq & 7);
	 if (V_PBF)
		reinterpret_cast<__nv_bfloat162*>(wsb + R * V_PREC)[8 * w + g] = __floats2bfloat162_rn(o[4 * jj + e], o[4 * jj + 2 + e]);
	 else if (!(V_ABL & 512))
		*reinterpret_cast<float2*>(wsb + R * V_PREC + 16 * w + 2 * g) = make_float2(o[4 * jj + e], o[4 * jj + 2 + e]);
	 if constexpr (!USE_LS) { if (!V_LS && w == 0 && g == 0) V_MLW(R, 1) = la[4 * jj + e]; }
	}
 __syncthreads();
 {
	int const R = tid >> 1, hf = tid & 1;
	const float* src = reinterpret_cast<const float*>(&sm.pt[(R & 15) >> 3][0][0]) + 2 * R;
	float4 const v = hf == 0 ? make_float4(src[0], src[1], 0.f, 0.f) : make_float4(0.f, 0.f, 0.f, 0.f);
	*reinterpret_cast<float4*>(wsb + R * V_PREC + V_MOFF + 4 * hf) = v;
 }
#undef V_MLW
 V_STAMP(4);
}
#define V_MW 8
#define V_MP 3
__global__ void __launch_bounds__(V_MW * 32, 1)
vfgm_kernel(const float* __restrict__ ws, int NS, const __nv_bfloat16* __restrict__ qkv,
			__nv_bfloat16* __restrict__ out, float v_scale, float eps) {
 asm volatile("griddepcontrol.launch_dependents;");
 __shared__ float red[V_MW][32][4];
 int const R = (int)blockIdx.x, b = (int)blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 int const tok = R / V_HQ, hq = R % V_HQ;
 __nv_bfloat162 const g2 = *reinterpret_cast<const __nv_bfloat162*>(
	 qkv + ((long long)b * V_L + tok) * V_QKVW + (V_HQ + 2 * V_HKV) * V_D + hq * V_D + 2 * lane);
 {
	__shared__ unsigned s_pin_;
	const unsigned gw_ = *reinterpret_cast<const unsigned*>(&g2);
	if (gw_ == 0x9e3779b9u) *(volatile unsigned*)&s_pin_ = gw_;
 }
 asm volatile("griddepcontrol.wait;" ::: "memory");
 float M = V_MINIT, Ls = 0.f, a0 = 0.f, a1 = 0.f;
 for (int base = warp; base < NS; base += V_MW * V_MP) {
	float2 ml[V_MP], ov[V_MP];
#pragma unroll
	for (int j = 0; j < V_MP; j++) {
	 int const p = base + j * V_MW;
	 if (p < NS) {
		const float* rp = ws + (((long long)b * NS + p) * (V_L * V_HQ) + R) * V_PREC;
		ml[j] = __ldcg(reinterpret_cast<const float2*>(rp + V_MOFF));
		if (V_PBF) {
		 unsigned const u = __ldcg(reinterpret_cast<const unsigned*>(rp) + lane);
		 ov[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
		} else {
		 ov[j] = __ldcg(reinterpret_cast<const float2*>(rp + 2 * lane));
		}
	 } else {
		ml[j] = make_float2(V_MINIT, 0.f); ov[j] = make_float2(0.f, 0.f);
	 }
	}
	float Mn = M;
#pragma unroll
	for (int j = 0; j < V_MP; j++) Mn = fmaxf(Mn, ml[j].x);
	float const sc = v_ex2(M - Mn);
	Ls *= sc; a0 *= sc; a1 *= sc;
#pragma unroll
	for (int j = 0; j < V_MP; j++) {
	 float const wt = v_ex2(ml[j].x - Mn);
	 Ls += ml[j].y * wt; a0 += ov[j].x * wt; a1 += ov[j].y * wt;
	}
	M = Mn;
 }
 red[warp][lane][0] = M; red[warp][lane][1] = Ls; red[warp][lane][2] = a0; red[warp][lane][3] = a1;
 __syncthreads();
 if (warp == 0) {
	float M2 = V_MINIT;
#pragma unroll
	for (int i = 0; i < V_MW; i++) M2 = fmaxf(M2, red[i][lane][0]);
	float L2 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
	for (int i = 0; i < V_MW; i++) {
	 float const wt = v_ex2(red[i][lane][0] - M2);
	 L2 += red[i][lane][1] * wt; b0 += red[i][lane][2] * wt; b1 += red[i][lane][3] * wt;
	}
	float const inv = v_scale / L2;
''',
_MOEX_B23,
r''' }
}
__global__ void __launch_bounds__(256, 4)
vfgm2_kernel(const float* __restrict__ ws, int NS, const __nv_bfloat16* __restrict__ qkv,
			__nv_bfloat16* __restrict__ out, float v_scale, float eps) {
 int const tok = (int)blockIdx.x, b = (int)blockIdx.y, tid = threadIdx.x;
 int const hq = tid >> 4, dq = (tid & 15) * 4, R = tok * V_HQ + hq;
 uint2 const graw = *reinterpret_cast<const uint2*>(qkv + ((long long)b * V_L + tok) * V_QKVW + (V_HQ + 2 * V_HKV) * V_D + hq * V_D + dq);
 __nv_bfloat162 const g01 = *reinterpret_cast<const __nv_bfloat162*>(&graw.x);
 __nv_bfloat162 const g23 = *reinterpret_cast<const __nv_bfloat162*>(&graw.y);
 float const s0 = 1.f / (1.f + __expf(-__bfloat162float(g01.x))), s1 = 1.f / (1.f + __expf(-__bfloat162float(g01.y)));
 float const s2 = 1.f / (1.f + __expf(-__bfloat162float(g23.x))), s3 = 1.f / (1.f + __expf(-__bfloat162float(g23.y)));
 asm volatile("griddepcontrol.wait;" :: "f"(s0), "f"(s1), "f"(s2), "f"(s3) : "memory");
 asm volatile("griddepcontrol.launch_dependents;");
 float M = V_MINIT, Ls = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
 if (NS == 4) {
	const float* rp0 = ws + ((long long)b * 4 * (V_L * V_HQ) + R) * V_PREC;
	constexpr long long PSTR = (long long)(V_L * V_HQ) * V_PREC;
	float2 ml[4];
	float4 ov[4];
#pragma unroll
	for (int j = 0; j < 4; j++) {
	 const float* rp = rp0 + j * PSTR;
	 ml[j] = __ldcg(reinterpret_cast<const float2*>(rp + V_MOFF));
	 if (V_PBF) {
		uint2 const u = __ldcg(reinterpret_cast<const uint2*>(rp) + (dq >> 2));
		float2 const f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
		float2 const f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
		ov[j] = make_float4(f0.x, f0.y, f1.x, f1.y);
	 } else {
		ov[j] = __ldcg(reinterpret_cast<const float4*>(rp + dq));
	 }
	}
	M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
#pragma unroll
	for (int j = 0; j < 4; j++) {
	 float const wt = v_ex2(ml[j].x - M);
	 Ls += ml[j].y * wt; a0 += ov[j].x * wt; a1 += ov[j].y * wt; a2 += ov[j].z * wt; a3 += ov[j].w * wt;
	}
 } else {
	for (int pb = 0; pb < NS; pb += 4) {
	 float2 ml[4];
	 float4 ov[4];
#pragma unroll
	 for (int j = 0; j < 4; j++) {
		int const p = pb + j;
		if (p < NS) {
		 const float* rp = ws + (((long long)b * NS + p) * (V_L * V_HQ) + R) * V_PREC;
		 ml[j] = __ldcg(reinterpret_cast<const float2*>(rp + V_MOFF));
		 if (V_PBF) {
			uint2 const u = __ldcg(reinterpret_cast<const uint2*>(rp) + (dq >> 2));
			float2 const f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
			float2 const f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
			ov[j] = make_float4(f0.x, f0.y, f1.x, f1.y);
		 } else {
			ov[j] = __ldcg(reinterpret_cast<const float4*>(rp + dq));
		 }
		} else {
		 ml[j] = make_float2(V_MINIT, 0.f); ov[j] = make_float4(0.f, 0.f, 0.f, 0.f);
		}
	 }
	 float Mn = M;
#pragma unroll
	 for (int j = 0; j < 4; j++) Mn = fmaxf(Mn, ml[j].x);
	 float const sc = v_ex2(M - Mn);
	 Ls *= sc; a0 *= sc; a1 *= sc; a2 *= sc; a3 *= sc;
#pragma unroll
	 for (int j = 0; j < 4; j++) {
		float const wt = v_ex2(ml[j].x - Mn);
		Ls += ml[j].y * wt; a0 += ov[j].x * wt; a1 += ov[j].y * wt; a2 += ov[j].z * wt; a3 += ov[j].w * wt;
	 }
	 M = Mn;
	}
 }
 float const inv = v_scale / Ls;
 a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
 float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
 for (int o2 = 1; o2 < 16; o2 <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
 float const rn = rsqrtf(ss * (1.0f / V_D) + eps);
 __nv_bfloat162 const r01 = __floats2bfloat162_rn(a0 * rn * s0, a1 * rn * s1);
 __nv_bfloat162 const r23 = __floats2bfloat162_rn(a2 * rn * s2, a3 * rn * s3);
 uint2 r;
 r.x = *reinterpret_cast<const uint32_t*>(&r01);
 r.y = *reinterpret_cast<const uint32_t*>(&r23);
 *reinterpret_cast<uint2*>(out + ((long long)b * V_L + tok) * (V_HQ * V_D) + hq * V_D + dq) = r;
}
void vfg_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc,
				int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS, int64_t window,
				double c2, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp,
				int64_t tick, int64_t stream) {
 const bool pw0_ = (dbgp == 1);
 if (pw0_) dbgp = 0;
 static bool configured = false;
 if (!configured) {
	int const sm = (int)sizeof(VSmem) + 1024;
	cudaFuncSetAttribute(vfg_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
	cudaFuncSetAttribute(vfg_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
	cudaFuncSetAttribute(vfg_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
	cudaFuncSetAttribute(vfg_kernel<true, true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
	configured = true;
 }
 cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
 const __nv_bfloat16* a_qkv = reinterpret_cast<const __nv_bfloat16*>(qkv);
 float* a_ws = reinterpret_cast<float*>(ws);
 __nv_bfloat16* a_out = reinterpret_cast<__nv_bfloat16*>(out);
 const int* a_pt = reinterpret_cast<const int*>(page_table);
 const int* a_sl = reinterpret_cast<const int*>(seq_lens);
 const long long* a_cl = reinterpret_cast<const long long*>(cache_loc);
 uint8_t* a_k = reinterpret_cast<uint8_t*>(k_cache);
 uint8_t* a_v = reinterpret_cast<uint8_t*>(v_cache);
 const float* a_f = reinterpret_cast<const float*>(inv_freq);
 unsigned long long* a_d = reinterpret_cast<unsigned long long*>(dbgp);
 dim3 grid((unsigned)NS, (unsigned)B);
 size_t const smem = sizeof(VSmem) + 1024;
 if (window > 0 && B == 1 && NS == 16) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = grid;
	cfg.blockDim = dim3(256, 1, 1);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = st;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = 16;
	attr[0].val.clusterDim.y = 1;
	attr[0].val.clusterDim.z = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 1;
	cudaError_t e = cudaLaunchKernelEx(&cfg, vfg_kernel<true, true>, a_qkv, a_pt, (int)pt_stride, a_sl, a_cl, a_k, a_v,
									 a_f, (int)window, (float)c2, (float)k_rscale, (float)v_rscale, (float)eps, a_ws,
									 a_d, a_out, (float)v_scale, (unsigned int*)nullptr);
	if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
	return;
 }
 if (V_SCL && tick == 1 && window > 0 && B >= 2) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = grid;
	cfg.blockDim = dim3(256, 1, 1);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = st;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = (unsigned)NS;
	attr[0].val.clusterDim.y = 1;
	attr[0].val.clusterDim.z = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 1;
	static bool sclc = false;
	if (!sclc) { cudaFuncSetAttribute(vfg_kernel<true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); sclc = true; }
	cudaError_t e = cudaLaunchKernelEx(&cfg, vfg_kernel<true, false, true>, a_qkv, a_pt, (int)pt_stride, a_sl, a_cl, a_k, a_v, a_f,
									 (int)window, (float)c2, (float)k_rscale, (float)v_rscale, (float)eps, a_ws, a_d, a_out,
									 (float)v_scale, reinterpret_cast<unsigned int*>(1));
	if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
	return;
 }
 const bool pdl_l2pw = (tick == 2 && window == 0);
 if (pdl_l2pw) tick = 0;
 unsigned int* a_t = reinterpret_cast<unsigned int*>(tick);
 if (a_t && V_FM3 && NS == 1) {
	if (window > 0)
	 vfg_kernel<true, false><<<grid, 256, smem, st>>>(a_qkv, a_pt, (int)pt_stride, a_sl, a_cl, a_k, a_v, a_f, (int)window,
		 (float)c2, (float)k_rscale, (float)v_rscale, (float)eps, a_ws, a_d, a_out, (float)v_scale, a_t);
	else
	 vfg_kernel<false, false><<<grid, V_NT, smem, st>>>(a_qkv, a_pt, (int)pt_stride, a_sl, a_cl, a_k, a_v, a_f, 0,
		 (float)c2, (float)k_rscale, (float)v_rscale, (float)eps, a_ws, a_d, a_out, (float)v_scale, a_t);
	return;
 }
 if (a_t && !V_TTAIL) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = grid;
	cfg.blockDim = dim3(256, 1, 1);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = st;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeCooperative;
	attr[0].val.cooperative = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 1;
	cudaError_t e = window > 0
		? cudaLaunchKernelEx(&cfg, vfg_kernel<true, false>, a_qkv, a_pt, (int)pt_stride, a_sl, a_cl, a_k, a_v, a_f,
							(int)window, (float)c2, (float)k_rscale, (float)v_rscale, (float)eps, a_ws, a_d, a_out,
							(float)v_scale, a_t)
		: cudaLaunchKernelEx(&cfg, vfg_kernel<false, false>, a_qkv, a_pt, (int)pt_stride, a_sl, a_cl, a_k, a_v, a_f, 0,
							(float)c2, (float)k_rscale, (float)v_rscale, (float)eps, a_ws, a_d, a_out, (float)v_scale,
							a_t);
	if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
	return;
 }
 if (window > 0 && V_TTAIL && NS <= 16 && a_t) {
	vfg_kernel<true, false><<<grid, 256, smem, st>>>(a_qkv, a_pt, (int)pt_stride, a_sl, a_cl, a_k, a_v, a_f, (int)window,
		(float)c2, (float)k_rscale, (float)v_rscale, (float)eps, a_ws, a_d, a_out, (float)v_scale, a_t);
	return;
 }
 if (pdl_l2pw) {
	static bool pdlc = false;
	if (!pdlc) { cudaFuncSetAttribute(vfg_kernel<false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); pdlc = true; }
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = grid;
	cfg.blockDim = dim3(V_NT, 1, 1);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = st;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 1;
	cudaError_t e = cudaLaunchKernelEx(&cfg, vfg_kernel<false, false, false, true>, a_qkv, a_pt, (int)pt_stride, a_sl, a_cl, a_k, a_v, a_f, 0,
									 (float)c2, (float)k_rscale, (float)v_rscale, (float)eps, a_ws, a_d, a_out, (float)v_scale, (unsigned int*)nullptr);
	if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
 } else if (window > 0 && pw0_) {
	static bool pw0c = false;
	if (!pw0c) { cudaFuncSetAttribute(vfg_kernel<true, false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); pw0c = true; }
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = grid;
	cfg.blockDim = dim3(256, 1, 1);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = st;
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 1;
	cudaError_t e = cudaLaunchKernelEx(&cfg, vfg_kernel<true, false, false, false, true>, a_qkv, a_pt, (int)pt_stride, a_sl, a_cl, a_k, a_v, a_f,
		(int)window, (float)c2, (float)k_rscale, (float)v_rscale, (float)eps, a_ws, a_d, a_out, (float)v_scale, (unsigned int*)nullptr);
	if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
 } else if (window > 0)
	vfg_kernel<true, false><<<grid, 256, smem, st>>>(a_qkv, a_pt, (int)pt_stride, a_sl, a_cl, a_k, a_v, a_f, (int)window,
		(float)c2, (float)k_rscale, (float)v_rscale, (float)eps, a_ws, a_d, a_out, (float)v_scale, (unsigned int*)nullptr);
 else
	vfg_kernel<false, false><<<grid, V_NT, smem, st>>>(a_qkv, a_pt, (int)pt_stride, a_sl, a_cl, a_k, a_v, a_f, 0,
		(float)c2, (float)k_rscale, (float)v_rscale, (float)eps, a_ws, a_d, a_out, (float)v_scale, (unsigned int*)nullptr);
 if (V_ABL & 32) return;
 if (NS >= 32)
	{
	 cudaLaunchConfig_t gcfg = {};
	 gcfg.blockDim = dim3(V_MW * 32, 1, 1);
	 gcfg.gridDim = dim3(V_L * V_HQ, (unsigned)B, 1);
	 gcfg.dynamicSmemBytes = 0;
	 gcfg.stream = st;
	 cudaLaunchAttribute gattr[1];
	 gattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	 gattr[0].val.programmaticStreamSerializationAllowed = 1;
	 gcfg.attrs = gattr;
	 gcfg.numAttrs = 1;
	 int const ns_g = (int)NS;
	 float const vs_g = (float)v_scale, ep_g = (float)eps;
	 cudaError_t ge = cudaLaunchKernelEx(&gcfg, vfgm_kernel, a_ws, ns_g, a_qkv, a_out, vs_g, ep_g);
	 if (ge != cudaSuccess) throw std::runtime_error(cudaGetErrorString(ge));
	}
 else {
	cudaLaunchConfig_t mcfg = {};
	mcfg.blockDim = dim3(256, 1, 1);
	mcfg.gridDim = dim3(V_L, (unsigned)B, 1);
	mcfg.dynamicSmemBytes = 0;
	mcfg.stream = st;
	cudaLaunchAttribute mattr[1];
	mattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	mattr[0].val.programmaticStreamSerializationAllowed = 1;
	mcfg.attrs = mattr;
	mcfg.numAttrs = 1;
	int const ns_i = (int)NS;
	float const vs_f = (float)v_scale, ep_f = (float)eps;
	cudaError_t me = cudaLaunchKernelEx(&mcfg, vfgm2_kernel, a_ws, ns_i, a_qkv, a_out, vs_f, ep_f);
	if (me != cudaSuccess) throw std::runtime_error(cudaGetErrorString(me));
 }
}
std::vector<int64_t> vfg_occ(int64_t NS) {
 int const smem = (int)sizeof(VSmem) + 1024;
 cudaFuncSetAttribute(vfg_kernel<true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
''',
_MOEX_B29,
r''' cudaError_t e1 = cudaOccupancyMaxActiveClusters(&ncl, (void*)vfg_kernel<true, false, true>, &cfg);
 cudaFuncAttributes fa;
 cudaFuncGetAttributes(&fa, vfg_kernel<true, false, true>);
 return {ncl, fa.numRegs, smem, (int64_t)fa.localSizeBytes, (int64_t)e1};
}
#define P_NKEARLY 1
#define P_CSPREAD 1
#define P_FMASK2 1
#define P_HMRG 0
#define P_JPV 0
#define P_NOMRG 0
#define P_BLK (P_NOMRG ? 1216 : 608)
#define P_CLB 608
#define P_SP 68
#undef P_BLK
#undef P_CLB
#undef P_CLK
#undef P_CSPREAD
#undef P_FMASK2
#undef P_HMRG
#undef P_JPV
#undef P_NKEARLY
#undef P_NOMRG
#undef P_SP
#undef P_TCK
#define ATTN_VPP 1
namespace b1vp2 {
#define VP2_PUSH 1
#define VP2_LATEQ 0
#define VP2_ST 0
#define VP2_QSM 1
#define VP2_LWG0 1
#define VP2_MLB 0
#define VP2_P64 1
#define VP2_NOTF 0
#define VP2_STRM 0
#define VP2_WG1A 1
#define Q_BLK 608
#define Q_TX 544
struct VP2Smem {
	uint8_t kt[128 * 128];
	uint8_t vt[128 * 128];
	uint8_t pt[64 * 128];
	uint8_t stg[64 * 144];
	uint8_t mrb[16 * Q_BLK];
	float2 tab[256];
	float kdec[8 * 65];
	float qdec[4 * 65];
	float vdec[8 * 64];
	float pp[4 * 8];
	float lrow[64];
	uint8_t qs[64 * 160];
	alignas(16) uint32_t nks[128 * 8];
	alignas(8) unsigned long long mbm;
	alignas(8) unsigned long long mbml;
	alignas(8) unsigned long long mbs[16];
};
__global__ void __launch_bounds__(256, 1)
vp2_kernel(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ page_table,
					 const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
					 uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache, const float* __restrict__ inv_freq,
					 int window, float c2, float k_rscale, float v_rscale, float eps,
					 unsigned long long* __restrict__ dbgp, __nv_bfloat16* __restrict__ out, float v_scale) {
	asm volatile("griddepcontrol.launch_dependents;");
	extern __shared__ uint8_t smem_raw[];
	VP2Smem& sm = *reinterpret_cast<VP2Smem*>(smem_raw + ((1024u - (v_u32(smem_raw) & 1023u)) & 1023u));
	int const tid = threadIdx.x, lane = tid & 31;
	int const wg = tid >> 7;
	int const w = (tid >> 5) & 3;
	int const g = lane >> 2, t = lane & 3;
	unsigned const r = cg::this_cluster().block_rank();
	int const hk = (int)blockIdx.x >> 4;
	int const otok = (int)r >> 1, oh0 = 8 * hk + 4 * ((int)r & 1);
	__nv_bfloat162 gpre = __float2bfloat162_rn(0.f);
	int const seq = __ldg(seq_lens);
	float const nk_ifr = __ldg(inv_freq + lane);
	if (tid == 0) {
		uint32_t const mb = v_u32(&sm.mbm);
		asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(VP2_MLB ? 16 * 512 : 16 * Q_TX) : "memory");
	}
	asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	int const lo = max(0, seq - window + 1);
	int const n = seq - lo;
	int const chunk = (((n + 15) / 16) + 127) / 128 * 128;
	int const p0 = min(seq, lo + (int)r * chunk), p1 = min(seq, p0 + chunk);
	int const ntiles = (p1 - p0 + 127) >> 7;
	__nv_bfloat162 nk_kraw[2], nk_vraw[2], nk_qraw = __float2bfloat162_rn(0.f);
	long long nk_crow = 0;
	int const gch = tid & 7, grs = tid >> 3;
	{
		int rws[4];
		{
			int const pos_l = p0 + 4 * (tid >> 5) + (lane & 3) + 32 * (lane >> 2);
			int const pg = (lane < 16 && ntiles > 0 && pos_l < p1) ? __ldg(page_table + pos_l) : -1;
	{
	 __shared__ unsigned s_pin_;
	 if ((unsigned)pg == 0x9e3779b9u) *(volatile unsigned*)&s_pin_ = (unsigned)pg;
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (wg == 1) {
#pragma unroll
		for (int i = 0; i < 2; i++) {
			int const j = w + 4 * i;
			unsigned const kw_ = __ldcg(reinterpret_cast<const unsigned*>(qkv + (long long)j * V_QKVW + (V_HQ + hk) * V_D + 2 * lane));
			unsigned const vw_ = __ldcg(reinterpret_cast<const unsigned*>(qkv + (long long)j * V_QKVW + (V_HQ + V_HKV + hk) * V_D + 2 * lane));
			nk_kraw[i] = *reinterpret_cast<const __nv_bfloat162*>(&kw_);
			nk_vraw[i] = *reinterpret_cast<const __nv_bfloat162*>(&vw_);
		}
		unsigned const qw_ = __ldcg(reinterpret_cast<const unsigned*>(qkv + (long long)otok * V_QKVW + (oh0 + w) * V_D + 2 * lane));
		nk_qraw = *reinterpret_cast<const __nv_bfloat162*>(&qw_);
		nk_crow = cache_loc[otok];
	} else {
		int const qrow = tid >> 1, qh = tid & 1;
		const uint4* const qsrc = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(qkv)
				+ 2 * ((long long)(qrow >> 3) * V_QKVW + (8 * hk + (qrow & 7)) * V_D) + 64 * qh);
		uint4 qv_[4];
#pragma unroll
		for (int c = 0; c < 4; c++) qv_[c] = __ldcg(qsrc + c);
#pragma unroll
		for (int c = 0; c < 4; c++) *reinterpret_cast<uint4*>(sm.qs + qrow * 160 + 64 * qh + 16 * c) = qv_[c];
		unsigned const gw_ = __ldcg(reinterpret_cast<const unsigned*>(qkv + (long long)otok * V_QKVW + (V_HQ + 2 * V_HKV) * V_D
																																	+ (oh0 + w) * V_D + 2 * lane));
		gpre = *reinterpret_cast<const __nv_bfloat162*>(&gw_);
	}
#pragma unroll
			for (int k = 0; k < 4; k++) rws[k] = __shfl_sync(0xffffffffu, pg, (k << 2) | (lane >> 3));
		}
#pragma unroll
		for (int k = 0; k < 4; k++) {
			int const gi = grs + 32 * k;
			int const off = gi * 128 + ((gch ^ (gi & 7)) << 4);
			int const sz = rws[k] >= 0 ? 16 : 0;
			long long const r_ = rws[k] >= 0 ? (long long)rws[k] : 0ll;
			{ uint64_t const p_ = v_pol_first(); uint32_t sk_ = v_u32(sm.kt + off), sv_ = v_u32(sm.vt + off); asm volatile("" : "+r"(sk_), "+r"(sv_));
				asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" :: "r"(sk_), "l"(k_cache + r_ * 128 + gch * 16), "r"(sz), "l"(p_) : "memory");
				asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" :: "r"(sv_), "l"(v_cache + r_ * 128 + gch * 16), "r"(sz), "l"(p_) : "memory"); }
		}
		asm volatile("cp.async.commit_group;" ::: "memory");
	}
	{
		float sn_, cs_;
		v_sincos((float)(seq + (tid >> 5)) * nk_ifr, &sn_, &cs_);
		sm.tab[tid] = make_float2(cs_, sn_);
	}
	asm volatile("cp.async.wait_group 1;" ::: "memory");
	__syncthreads();
	uint32_t qf[2][4];
	if (wg == 0) {
		float x[2][16];
#pragma unroll
		for (int e = 0; e < 2; e++) {
			int const tok = 2 * w + e;
			float ss = 0.f;
#pragma unroll
			for (int c4 = 0; c4 < 4; c4++) {
				uint2 const raw = *reinterpret_cast<const uint2*>(sm.qs + (8 * tok + g) * 160 + 32 * c4 + 8 * t);
				__nv_bfloat162 const u0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
				__nv_bfloat162 const u1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
				x[e][4 * c4 + 0] = __bfloat162float(u0.x); x[e][4 * c4 + 1] = __bfloat162float(u0.y);
				x[e][4 * c4 + 2] = __bfloat162float(u1.x); x[e][4 * c4 + 3] = __bfloat162float(u1.y);
#pragma unroll
				for (int i = 0; i < 4; i++) ss += x[e][4 * c4 + i] * x[e][4 * c4 + i];
			}
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			float const rn = rsqrtf(ss * (1.0f / V_D) + eps);
#pragma unroll
			for (int c4 = 0; c4 < 4; c4++)
#pragma unroll
				for (int i2 = 0; i2 < 2; i2++) {
					float2 const t2_ = sm.tab[tok * 32 + 8 * c4 + 2 * t + i2];
					float const cs = t2_.x, sn = t2_.y;
					float const ev = x[e][4 * c4 + 2 * i2] * rn, od = x[e][4 * c4 + 2 * i2 + 1] * rn;
					x[e][4 * c4 + 2 * i2] = ev * cs - od * sn;
					x[e][4 * c4 + 2 * i2 + 1] = ev * sn + od * cs;
				}
		}
#pragma unroll
		for (int ks = 0; ks < 2; ks++)
#pragma unroll
			for (int e = 0; e < 2; e++)
#pragma unroll
				for (int hi = 0; hi < 2; hi++) {
					int const c4 = 2 * ks + hi;
					qf[ks][e + 2 * hi] = v_e4m3x2(x[e][4 * c4], x[e][4 * c4 + 1]) | (v_e4m3x2(x[e][4 * c4 + 2], x[e][4 * c4 + 3]) << 16);
				}
	} else {
#pragma unroll
		for (int i = 0; i < 2; i++) {
			int const j = w + 4 * i;
			float2 kv = __bfloat1622float2(nk_kraw[i]);
			float2 const vv = __bfloat1622float2(nk_vraw[i]);
			float ks = kv.x * kv.x + kv.y * kv.y;
#pragma unroll
			for (int o2 = 16; o2 > 0; o2 >>= 1) ks += __shfl_xor_sync(0xffffffffu, ks, o2);
			float const krn = rsqrtf(ks * (1.0f / V_D) + eps);
			float2 const tk_ = sm.tab[j * 32 + lane];
			float const ck = tk_.x, sk = tk_.y;
			kv.x *= krn; kv.y *= krn;
			uint32_t const k8 = v_e4m3x2((kv.x * ck - kv.y * sk) * k_rscale, (kv.x * sk + kv.y * ck) * k_rscale);
			uint32_t const v8 = v_e4m3x2(vv.x * v_rscale, vv.y * v_rscale);
			if (j == otok && (r & 1) == 0) {
				*reinterpret_cast<uint16_t*>(k_cache + nk_crow * 128 + hk * 64 + 2 * lane) = (uint16_t)k8;
				*reinterpret_cast<uint16_t*>(v_cache + nk_crow * 128 + hk * 64 + 2 * lane) = (uint16_t)v8;
			}
			float2 const kd = v_e4m3x2_dec(k8), vd = v_e4m3x2_dec(v8);
			sm.kdec[j * 65 + 2 * lane] = kd.x; sm.kdec[j * 65 + 2 * lane + 1] = kd.y;
			*reinterpret_cast<float2*>(sm.vdec + j * 64 + 2 * lane) = vd;
		}
		{
			float2 qv = __bfloat1622float2(nk_qraw);
			float qs = qv.x * qv.x + qv.y * qv.y;
#pragma unroll
			for (int o2 = 16; o2 > 0; o2 >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o2);
			float const qrn = rsqrtf(qs * (1.0f / V_D) + eps);
			float2 const tq_ = sm.tab[otok * 32 + lane];
			float const cq = tq_.x, sq = tq_.y;
			qv.x *= qrn; qv.y *= qrn;
			uint32_t const q8 = v_e4m3x2(qv.x * cq - qv.y * sq, qv.x * sq + qv.y * cq);
			float2 const qd = v_e4m3x2_dec(q8);
			sm.qdec[w * 65 + 2 * lane] = qd.x; sm.qdec[w * 65 + 2 * lane + 1] = qd.y;
		}
	}
	asm volatile("cp.async.wait_group 0;" ::: "memory");
	v_fence_async();
	__syncthreads();
	asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
	uint8_t* const mrb = sm.mrb;
	uint32_t const mbpush = v_u32(&sm.mbm);
	if (wg == 0) {
		float mref[2] = {V_MINIT, V_MINIT};
		float lA = 0.f, lB = 0.f;
		uint32_t pwA[8], pwB[8];
		int const tokA = 2 * w, tokB = 2 * w + 1;
		int const lowA = seq + tokA - window + 1, lowB = seq + tokB - window + 1;
		if (ntiles > 0) {
			uint32_t sc[32];
			uint32_t const kb = v_u32(sm.kt) + 64 * hk;
			wg_fence();
			wg_qk16_0(sc, qf[0], v_desc(kb));
			wg_qk16_1(sc, qf[1], v_desc(kb + 32));
			wg_commit();
			wg_wait0();
			int const tbase = p0, tlim = p1;
			if (tbase < lowB) {
#pragma unroll
				for (int e = 0; e < 2; e++) {
					int const pos = tbase + 2 * t + e;
					uint32_t const keep = e ? 0x0000FFFFu : 0xFFFF0000u, neg = e ? 0xFC000000u : 0x0000FC00u;
					if (pos < lowA) sc[0] = (sc[0] & keep) | neg;
					if (pos < lowB) sc[1] = (sc[1] & keep) | neg;
				}
			}
			if (tbase + 128 > tlim) {
#pragma unroll
				for (int j8 = 0; j8 < 16; j8++)
#pragma unroll
					for (int e = 0; e < 2; e++) {
						uint32_t const keep = e ? 0x0000FFFFu : 0xFFFF0000u, neg = e ? 0xFC000000u : 0x0000FC00u;
						if (tbase + 8 * j8 + 2 * t + e >= tlim) {
							sc[2 * j8] = (sc[2 * j8] & keep) | neg;
							sc[2 * j8 + 1] = (sc[2 * j8 + 1] & keep) | neg;
						}
					}
			}
			__half2 mA2 = v_h2(sc[0]), mB2 = v_h2(sc[1]);
#pragma unroll
			for (int j8 = 1; j8 < 16; j8++) { mA2 = __hmax2(mA2, v_h2(sc[2 * j8])); mB2 = __hmax2(mB2, v_h2(sc[2 * j8 + 1])); }
''',
_MOEX_B31,
r'''			if (mxA > mref[0] + 8.5f) mref[0] = ceilf(mxA * 8.f) * 0.125f - 8.f;
			if (mxB > mref[1] + 8.5f) mref[1] = ceilf(mxB * 8.f) * 0.125f - 8.f;
			__half2 const c8h = __float2half2_rn(8.f * c2);
			__half2 const lo2 = __float2half2_rn(1024.f);
			__half2 const bA = __float2half2_rn(mref[0] > -1.0e29f ? 1080.f - 8.f * mref[0] : -60000.f);
			__half2 const bB = __float2half2_rn(mref[1] > -1.0e29f ? 1080.f - 8.f * mref[1] : -60000.f);
#pragma unroll
			for (int j8 = 0; j8 < 16; j8++) {
				sc[2 * j8] = v_u(__hmax2(__hfma2(v_h2(sc[2 * j8]), c8h, bA), lo2));
				sc[2 * j8 + 1] = v_u(__hmax2(__hfma2(v_h2(sc[2 * j8 + 1]), c8h, bB), lo2));
			}
			{
				int const rA = 16 * w + g, rB = rA + 8;
#pragma unroll
				for (int jj = 0; jj < 8; jj++) {
					uint32_t const wA = v_prmt(sc[4 * jj], sc[4 * jj + 2], 0x6420), wB = v_prmt(sc[4 * jj + 1], sc[4 * jj + 3], 0x6420);
					pwA[jj] = wA; pwB[jj] = wB;
					*reinterpret_cast<uint32_t*>(sm.pt + rA * 128 + ((jj ^ (rA & 7)) << 4) + 4 * t) = wA;
					*reinterpret_cast<uint32_t*>(sm.pt + rB * 128 + ((jj ^ (rB & 7)) << 4) + 4 * t) = wB;
				}
			}
		}
		v_fence_async();
		__threadfence_block();
		asm volatile("bar.arrive 1, 256;" ::: "memory");
		if (ntiles > 0) {
#pragma unroll
			for (int jj = 0; jj < 8; jj++) {
				asm volatile("" : "+r"(pwA[jj]), "+r"(pwB[jj]));
				float2 const a0 = v_e4m3x2_dec(pwA[jj]), a1 = v_e4m3x2_dec(pwA[jj] >> 16);
				float2 const c0 = v_e4m3x2_dec(pwB[jj]), c1 = v_e4m3x2_dec(pwB[jj] >> 16);
				lA += (a0.x + a0.y) + (a1.x + a1.y);
				lB += (c0.x + c0.y) + (c1.x + c1.y);
			}
			lA += __shfl_xor_sync(0xffffffffu, lA, 1); lA += __shfl_xor_sync(0xffffffffu, lA, 2);
			lB += __shfl_xor_sync(0xffffffffu, lB, 1); lB += __shfl_xor_sync(0xffffffffu, lB, 2);
		}
		if (t == 0) {
			uint32_t d0, d1, b0, b1;
			int const owA = 4 * w + (g >> 2), owB = owA + 2, rib = g & 3;
			uint32_t const mbsrc = mbpush;
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d0) : "r"(v_u32(mrb + r * Q_BLK + 576 + rib * 8)), "r"(owA));
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b0) : "r"(mbsrc), "r"(owA));
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d1) : "r"(v_u32(mrb + r * Q_BLK + 576 + rib * 8)), "r"(owB));
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b1) : "r"(mbsrc), "r"(owB));
			asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(d0), "f"(mref[0]), "f"(lA), "r"(b0) : "memory");
			asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(d1), "f"(mref[1]), "f"(lB), "r"(b1) : "memory");
		}
		float nk_m = V_MINIT, nk_l = 0.f, nk_o0 = 0.f, nk_o1 = 0.f;
		{
			int const j = lane & 7, dq = 16 * (lane >> 3);
			float d = 0.f;
#pragma unroll
			for (int i = 0; i < 16; i++) d += sm.qdec[w * 65 + dq + i] * sm.kdec[j * 65 + dq + i];
			d += __shfl_xor_sync(0xffffffffu, d, 8);
			d += __shfl_xor_sync(0xffffffffu, d, 16);
			float const sj = j <= otok ? c2 * d : V_MINIT;
			float mx = sj;
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
			float const pj = j <= otok ? v_ex2(sj - mx) : 0.f;
			float sl = pj;
			sl += __shfl_xor_sync(0xffffffffu, sl, 1);
			sl += __shfl_xor_sync(0xffffffffu, sl, 2);
			sl += __shfl_xor_sync(0xffffffffu, sl, 4);
			nk_m = mx; nk_l = sl;
			if (lane < 8) sm.pp[w * 8 + lane] = pj;
			__syncwarp();
#pragma unroll
			for (int jj = 0; jj < V_L; jj++) {
				float const p = sm.pp[w * 8 + jj];
				float2 const v = *reinterpret_cast<const float2*>(sm.vdec + jj * 64 + 2 * lane);
				nk_o0 += p * v.x; nk_o1 += p * v.y;
			}
		}
		float s0_sig = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gpre.x)));
		float s1_sig = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gpre.y)));
		asm volatile("" : "+f"(s0_sig), "+f"(s1_sig));
{
		asm volatile("{\n.reg .pred p;\nPHW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra PHW_%=;\n}\n"
								 :: "r"(v_u32(&sm.mbm)) : "memory");
			int const sl = lane & 15;
			float2 const ml_ = *reinterpret_cast<const float2*>(mrb + sl * Q_BLK + 576 + w * 8);
			float const ms = ml_.x, ls = ml_.y;
			float M = fmaxf(ms, nk_m);
#pragma unroll
			for (int o2 = 1; o2 < 16; o2 <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
			float const ws = v_ex2(ms - M);
			float L2 = ls * ws;
#pragma unroll
			for (int o2 = 1; o2 < 16; o2 <<= 1) L2 += __shfl_xor_sync(0xffffffffu, L2, o2);
			float const wn = v_ex2(nk_m - M);
			L2 += nk_l * wn;
			float b0 = nk_o0 * wn, b1 = nk_o1 * wn;
#pragma unroll
			for (int src = 0; src < 16; src++) {
				float const wt = __shfl_sync(0xffffffffu, ws, src);
				float2 const ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(mrb + src * Q_BLK + w * 144 + 4 * lane));
				b0 += ov.x * wt; b1 += ov.y * wt;
			}
			float const inv = __fdividef(v_scale, L2);
			b0 *= inv; b1 *= inv;
			float ss = b0 * b0 + b1 * b1;
#pragma unroll
			for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
			float const rn = rsqrtf(ss * (1.0f / V_D) + eps);
			*reinterpret_cast<__nv_bfloat162*>(out + (long long)otok * (V_HQ * V_D) + (oh0 + w) * V_D + 2 * lane) =
					__floats2bfloat162_rn(b0 * rn * s0_sig, b1 * rn * s1_sig);
		}
	} else {
		float o[32], la[32];
#pragma unroll
		for (int i = 0; i < 32; i++) { o[i] = 0.f; la[i] = 0.f; }
		uint32_t va[4][4];
		if (ntiles > 0) {
			uint32_t const vaddr = v_u32(sm.vt);
#pragma unroll
			for (int ks = 0; ks < 4; ks++) {
				int const key = 32 * ks + 8 * (lane >> 3) + (lane & 7);
				uint32_t r0, r1, r2, r3;
				v_ldsm4t(r0, r1, r2, r3, vaddr + key * 128 + ((((4 * hk + w) ^ (key & 7))) << 4));
				va[ks][0] = v_prmt(r0, r1, 0x6420); va[ks][1] = v_prmt(r0, r1, 0x7531);
				va[ks][2] = v_prmt(r2, r3, 0x6420); va[ks][3] = v_prmt(r2, r3, 0x7531);
			}
		}
		asm volatile("bar.sync 1, 256;" ::: "memory");
		if (ntiles > 0) {
			uint32_t const ones[4] = {0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u};
			uint32_t const pb = v_u32(sm.pt);
			wg_fence();
#pragma unroll
			for (int ks = 0; ks < 4; ks++) wg_pv(o, va[ks], v_desc(pb + 32 * ks));
			wg_commit();
			wg_wait0();
		}
#pragma unroll
		for (int jj = 0; jj < 8; jj++) {
			int const ow = 2 * jj + (t >> 1);
			uint32_t mbr;
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mbr) : "r"(mbpush), "r"(ow));
			__nv_bfloat162 const v0h = __floats2bfloat162_rn(o[4 * jj], o[4 * jj + 2]);
			__nv_bfloat162 const v1h = __floats2bfloat162_rn(o[4 * jj + 1], o[4 * jj + 3]);
			uint32_t const v0 = *reinterpret_cast<const uint32_t*>(&v0h), v1 = *reinterpret_cast<const uint32_t*>(&v1h);
			uint32_t const oth = __shfl_xor_sync(0xffffffffu, (g & 1) ? v0 : v1, 4);
			uint32_t const lo = (g & 1) ? oth : v0, hi = (g & 1) ? v1 : oth;
			int const rib = 2 * (t & 1) + (g & 1);
			uint32_t dst;
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(v_u32(mrb + r * Q_BLK + rib * 144 + (16 * w + 2 * (g & ~1)) * 2)), "r"(ow));
			asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
									 :: "r"(dst), "r"(lo), "r"(hi), "r"(mbr) : "memory");
		}
	}
}
void vp2_launch(int64_t qkv, int64_t page_table, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache,
								int64_t inv_freq, int64_t out, int64_t window, double c2, double k_rscale, double v_rscale,
								double v_scale, double eps, int64_t dbgp, int64_t stream) {
	static bool configured = false;
	int const smem = (int)sizeof(VP2Smem) + 1024;
	if (!configured) {
		cudaFuncSetAttribute(vp2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
		cudaFuncSetAttribute(vp2_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
		{
			int ncl = 0;
			if (smem > 66 * 1024 && smem + 1024 <= 132 * 1024
					&& cudaFuncSetAttribute(vp2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 120 * 1024) == cudaSuccess) {
				cudaLaunchConfig_t oc = {};
				oc.gridDim = dim3(32, 1, 1);
				oc.blockDim = dim3(256, 1, 1);
				oc.dynamicSmemBytes = 120 * 1024;
				cudaLaunchAttribute oa[1];
				oa[0].id = cudaLaunchAttributeClusterDimension;
				oa[0].val.clusterDim.x = 16;
				oa[0].val.clusterDim.y = 1;
				oa[0].val.clusterDim.z = 1;
				oc.attrs = oa;
				oc.numAttrs = 1;
				if (cudaOccupancyMaxActiveClusters(&ncl, (void*)vp2_kernel, &oc) != cudaSuccess) ncl = 0;
				cudaFuncSetAttribute(vp2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
			}
			if (ncl >= 2) cudaFuncSetAttribute(vp2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 25);
			(void)cudaGetLastError();
		}
		configured = true;
	}
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(32, 1, 1);
	cfg.blockDim = dim3(256, 1, 1);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = reinterpret_cast<cudaStream_t>(stream);
	cudaLaunchAttribute attr[2];
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = 16;
''',
_MOEX_B25,
r'''	cudaError_t e = cudaLaunchKernelEx(&cfg, vp2_kernel, reinterpret_cast<const __nv_bfloat16*>(qkv),
																		 reinterpret_cast<const int*>(page_table), reinterpret_cast<const int*>(seq_lens),
																		 reinterpret_cast<const long long*>(cache_loc), reinterpret_cast<uint8_t*>(k_cache),
																		 reinterpret_cast<uint8_t*>(v_cache), reinterpret_cast<const float*>(inv_freq),
																		 (int)window, (float)c2, (float)k_rscale, (float)v_rscale, (float)eps,
																		 reinterpret_cast<unsigned long long*>(dbgp), reinterpret_cast<__nv_bfloat16*>(out),
																		 (float)v_scale);
	if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
#undef Q_BLK
#undef Q_TX
#undef VP2_PUSH
#undef VP2_LATEQ
#undef VP2_ST
#undef VP2_QSM
#undef VP2_LWG0
#undef VP2_MLB
#undef VP2_P64
#undef VP2_NOTF
#undef VP2_STRM
}
}
void muse_vp2_launch(int64_t qkv, int64_t page_table, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t window, double c2, double k_rscale, double v_rscale, double v_scale, double eps, int64_t dbgp, int64_t stream) { vfgns::b1vp2::vp2_launch(qkv, page_table, seq_lens, cache_loc, k_cache, v_cache, inv_freq, out, window, c2, k_rscale, v_rscale, v_scale, eps, dbgp, stream); }
#undef V_ABL
#undef V_CL2
#undef V_CL3
#undef V_CL4
#undef V_CLB
#undef V_D
#undef V_DLA
#undef V_DYN
#undef V_FM3
#undef V_FMASK
#undef V_FS
#undef V_FUSEDM
#undef V_GPF
#undef V_GRAN
#undef V_HKV
#undef V_HQ
#undef V_IS
#undef V_L
#undef V_LS
#undef V_MINB
#undef V_MINIT
#undef V_MLS
#undef V_MLW
#undef V_MOFF
#undef V_MP
#undef V_MRG2
#undef V_MW
#undef V_NK2
#undef V_NK3
#undef V_NKE
#undef V_NT
#undef V_P2
#undef V_PBF
#undef V_PDL
#undef V_PO
#undef V_POG
#undef V_PREC
#undef V_PROF
#undef V_PROF2
#undef V_PROF3
#undef V_QK16_OUT
#undef V_QKVW
#undef V_RR
#undef V_ST
#undef V_STAMP
#undef V_TH
#undef V_TILE
#undef V_TTAIL
#undef V_QK16_OUT
void muse_vfg_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS, int64_t window, double c2, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp, int64_t stream) { vfgns::vfg_launch(qkv, page_table, pt_stride, seq_lens, cache_loc, k_cache, v_cache, inv_freq, out, B, NS, window, c2, k_rscale, v_rscale, v_scale, eps, ws, dbgp, 0, stream); }
void muse_vfgs_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS, int64_t window, double c2, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp, int64_t stream) { vfgns::vfg_launch(qkv, page_table, pt_stride, seq_lens, cache_loc, k_cache, v_cache, inv_freq, out, B, NS, window, c2, k_rscale, v_rscale, v_scale, eps, ws, dbgp, 1, stream); }
void muse_vfgp_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS, int64_t window, double c2, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp, int64_t stream) { vfgns::vfg_launch(qkv, page_table, pt_stride, seq_lens, cache_loc, k_cache, v_cache, inv_freq, out, B, NS, window, c2, k_rscale, v_rscale, v_scale, eps, ws, dbgp, 2, stream); }
std::vector<int64_t> muse_vfg_occ(int64_t NS) { return vfgns::vfg_occ(NS); }
namespace b1sdl {
#define SL_HQ 16
#define SL_HKV 2
#define SL_D 64
#define SL_RB 128
#define SL_PO 68
#define SL_CS 16
#define SL_TR 128
#define SL_NW 4
#define SL_NT (SL_NW * 32)
#define SL_NU (SL_TR / 16 / SL_NW)
#define SL_RPP (SL_NT / 4)
#define SL_NPASS (SL_TR / SL_RPP)
#define SL_TPH (SL_NT / 8)
#define SL_DPT (SL_D / SL_TPH)
#define SL_BLKB ((SL_D + 2) * 4)
#define SL_MINIT (-1.0e30f)
__device__ __forceinline__ uint32_t sl_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void sl_cpa16(void* dst, const void* src) {
 uint64_t p;
 uint32_t sd = sl_u32(dst);
 asm volatile("" : "+r"(sd));
 asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
 asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(sd), "l"(src), "l"(p) : "memory");
}
__device__ __forceinline__ void sl_ldsm4t(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* p) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
			 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(sl_u32(p)));
}
__device__ __forceinline__ void sl_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
''',
_MOEX_B43,
r'''__device__ __forceinline__ void sl_cvt4(uint32_t w, uint32_t& lo, uint32_t& hi) {
 asm("{\n .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.rn.f16x2.e4m3x2 %0, a;\n cvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
	 : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ uint32_t sl_prmt(uint32_t x) {
 uint32_t r;
 asm("prmt.b32 %0, %1, 0, 0x3120;" : "=r"(r) : "r"(x));
 return r;
}
__device__ __forceinline__ uint32_t sl_movt(uint32_t x) {
 uint32_t r;
 asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
 return r;
}
__device__ __forceinline__ uint32_t sl_h2(float lo, float hi) {
 __half2 v = __floats2half2_rn(lo, hi);
 return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ float sl_ex2(float x) {
 float y;
 asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
 return y;
}
__device__ __forceinline__ float sl_wsum(float x) {
#pragma unroll
 for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
 return x;
}
__device__ __forceinline__ int sl_pi(int g) { return (g >> 1) | ((g & 1) << 2); }
__device__ __forceinline__ void sl_sincos(float ang, float* sn, float* cs) {
''',
_MOEX_B48,
r'''__device__ __forceinline__ void sl_tile(const uint8_t* __restrict__ K, const uint8_t* __restrict__ V, int u0, int ustep,
										int kvh, int c, int pg, int lane, bool edge, int lim,
										const uint32_t (&qb)[4][2], float (&o)[4][4], float& m0, float& m1,
										float& l0, float& l1) {
 float sc[SL_NU][4];
#pragma unroll
 for (int ui = 0; ui < SL_NU; ui++) {
	int const u = u0 + ui * ustep;
	int const rA = 16 * u + pg;
	int const off = ((kvh * 4 + c) ^ pg) << 4;
	uint4 const ka = *reinterpret_cast<const uint4*>(K + rA * SL_RB + off);
	uint4 const kb = *reinterpret_cast<const uint4*>(K + (rA + 8) * SL_RB + off);
	float x0[4] = {0.f, 0.f, 0.f, 0.f}, x1[4] = {0.f, 0.f, 0.f, 0.f};
	uint32_t a0, a1, a2, a3;
	sl_cvt4(ka.x, a0, a2); sl_cvt4(kb.x, a1, a3); sl_mma(x0, a0, a1, a2, a3, qb[0][0], qb[0][1]);
	sl_cvt4(ka.y, a0, a2); sl_cvt4(kb.y, a1, a3); sl_mma(x1, a0, a1, a2, a3, qb[1][0], qb[1][1]);
	sl_cvt4(ka.z, a0, a2); sl_cvt4(kb.z, a1, a3); sl_mma(x0, a0, a1, a2, a3, qb[2][0], qb[2][1]);
	sl_cvt4(ka.w, a0, a2); sl_cvt4(kb.w, a1, a3); sl_mma(x1, a0, a1, a2, a3, qb[3][0], qb[3][1]);
#pragma unroll
	for (int e = 0; e < 4; e++) sc[ui][e] = x0[e] + x1[e];
	if (edge) {
	 if (!(rA < lim)) { sc[ui][0] = -INFINITY; sc[ui][1] = -INFINITY; }
	 if (!(rA + 8 < lim)) { sc[ui][2] = -INFINITY; sc[ui][3] = -INFINITY; }
	}
 }
 float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
 for (int ui = 0; ui < SL_NU; ui++) {
	mx0 = fmaxf(mx0, fmaxf(sc[ui][0], sc[ui][2]));
	mx1 = fmaxf(mx1, fmaxf(sc[ui][1], sc[ui][3]));
 }
#pragma unroll
 for (int o2 = 4; o2 < 32; o2 <<= 1) {
	mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
	mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
 }
 float const n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
 float const f0 = sl_ex2(m0 - n0), f1 = sl_ex2(m1 - n1);
 m0 = n0; m1 = n1;
 float s0 = 0.f, s1 = 0.f;
 uint32_t pb[SL_NU][2];
#pragma unroll
 for (int ui = 0; ui < SL_NU; ui++) {
	float const p0 = sl_ex2(sc[ui][0] - n0), p1 = sl_ex2(sc[ui][1] - n1);
	float const p2 = sl_ex2(sc[ui][2] - n0), p3 = sl_ex2(sc[ui][3] - n1);
	s0 += p0 + p2; s1 += p1 + p3;
	pb[ui][0] = sl_movt(sl_h2(p0, p1));
	pb[ui][1] = sl_movt(sl_h2(p2, p3));
 }
 l0 = l0 * f0 + s0; l1 = l1 * f1 + s1;
#pragma unroll
 for (int mt = 0; mt < 4; mt++) { o[mt][0] *= f0; o[mt][1] *= f1; o[mt][2] *= f0; o[mt][3] *= f1; }
 int const mi = lane >> 3, pr = sl_pi(lane & 7);
#pragma unroll
 for (int ui = 0; ui < SL_NU; ui++) {
	int const u = u0 + ui * ustep;
	const uint8_t* vrow = V + (16 * u + (mi & 1) * 8 + pr) * SL_RB;
#pragma unroll
	for (int jp = 0; jp < 2; jp++) {
	 int const ch = kvh * 4 + 2 * jp + (mi >> 1);
	 uint32_t y0, y1, y2, y3;
	 sl_ldsm4t(y0, y1, y2, y3, vrow + ((ch ^ pr) << 4));
	 uint32_t e0, d0, e1, d1, e2, d2, e3, d3;
	 sl_cvt4(sl_prmt(y0), e0, d0); sl_cvt4(sl_prmt(y1), e1, d1);
	 sl_cvt4(sl_prmt(y2), e2, d2); sl_cvt4(sl_prmt(y3), e3, d3);
	 sl_mma(o[2 * jp], e0, e2, e1, e3, pb[ui][0], pb[ui][1]);
	 sl_mma(o[2 * jp + 1], d0, d2, d1, d3, pb[ui][0], pb[ui][1]);
	}
 }
}
struct SlSmem {
 uint8_t kt[SL_TR * SL_RB];
 uint8_t vt[SL_TR * SL_RB];
 float po[SL_NW][8][SL_PO];
 float mrg[SL_CS][SL_PO];
 alignas(8) unsigned long long mbm;
};
__global__ void __launch_bounds__(SL_NT, 1)
sdl_kernel(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table,
		 const long long* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
		 const float* __restrict__ inv_freq, __nv_bfloat16* __restrict__ out, int window, float qk_scale,
		 float alpha, float k_rscale, float v_rscale, float v_scale, float eps) {
 asm volatile("griddepcontrol.launch_dependents;");
 extern __shared__ __align__(1024) uint8_t smem_raw[];
 SlSmem& sm = *reinterpret_cast<SlSmem*>(smem_raw);
 int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 int const h = (int)blockIdx.x / SL_CS;
 int const r = (int)cg::this_cluster().block_rank();
 int const g = lane >> 2, c = lane & 3, pg = sl_pi(g);
 if (r < 8 && tid == 0) {
	uint32_t const mb = sl_u32(&sm.mbm);
	asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(SL_CS * SL_BLKB) : "memory");
 }
 asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
 int const seq = __ldg(seq_lens);
 float4 const fr0 = *reinterpret_cast<const float4*>(inv_freq + 8 * c);
 float4 const fr1 = *reinterpret_cast<const float4*>(inv_freq + 8 * c + 4);
 float const nfr = inv_freq[lane];
 long long newrow = 0;
 if (warp < 2) newrow = cache_loc[0];
 int const lo = max(0, seq - (window - 1));
 int const p0 = lo + r * SL_TR;
 int const nl = min(SL_TR, seq + 1 - p0);
 int const gl = tid & 3, gr = tid >> 2;
 int idx[SL_NPASS];
#pragma unroll
 for (int k = 0; k < SL_NPASS; k++) {
	int const row = gr + SL_RPP * k, pos = p0 + row;
	idx[k] = (row < nl && pos < seq) ? __ldg(page_table + pos) : -1;
 }
 asm volatile("griddepcontrol.wait;" ::: "memory");
 const __nv_bfloat16* qp = qkv + (8 * h + g) * SL_D + 16 * c;
 uint4 const qa = __ldcg(reinterpret_cast<const uint4*>(qp)), qc = __ldcg(reinterpret_cast<const uint4*>(qp + 8));
 __nv_bfloat162 nx = __float2bfloat162_rn(0.f);
 if (warp < 2) {
	unsigned const nxw = __ldcg(reinterpret_cast<const unsigned*>(qkv + (SL_HQ + (warp ? SL_HKV : 0) + h) * SL_D + 2 * lane));
	nx = *reinterpret_cast<const __nv_bfloat162*>(&nxw);
 }
 float gmul0 = 0.f, gmul1 = 0.f;
 if (r < 8 && warp == 0) {
	unsigned const gpw = __ldcg(reinterpret_cast<const unsigned*>(qkv + (SL_HQ + 2 * SL_HKV) * SL_D + (8 * h + r) * SL_D + 2 * lane));
	__nv_bfloat162 const gpre = *reinterpret_cast<const __nv_bfloat162*>(&gpw);
	gmul0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gpre.x)));
	gmul1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gpre.y)));
 }
#pragma unroll
 for (int k = 0; k < SL_NPASS; k++) {
	int const row = gr + SL_RPP * k;
	int const off = row * SL_RB + (((4 * h + gl) ^ (row & 7)) << 4);
	if (idx[k] >= 0) {
	 long long const src = (long long)idx[k] * SL_RB + h * SL_D + gl * 16;
	 sl_cpa16(sm.kt + off, k_cache + src);
	 sl_cpa16(sm.vt + off, v_cache + src);
	} else if (!(row < nl && p0 + row == seq)) {
	 *reinterpret_cast<uint4*>(sm.kt + off) = make_uint4(0u, 0u, 0u, 0u);
	 *reinterpret_cast<uint4*>(sm.vt + off) = make_uint4(0u, 0u, 0u, 0u);
	}
 }
 asm volatile("cp.async.commit_group;" ::: "memory");
 uint32_t qb[4][2];
 {
	uint32_t const w[8] = {qa.x, qa.y, qa.z, qa.w, qc.x, qc.y, qc.z, qc.w};
	float x[16];
	float ss = 0.f;
#pragma unroll
	for (int i = 0; i < 8; i++) {
	 __nv_bfloat162 const t2 = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
	 x[2 * i] = __bfloat162float(t2.x); x[2 * i + 1] = __bfloat162float(t2.y);
	 ss += x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1];
	}
	ss += __shfl_xor_sync(0xffffffffu, ss, 1);
	ss += __shfl_xor_sync(0xffffffffu, ss, 2);
	float const rn = rsqrtf(ss * (1.0f / SL_D) + eps);
	float const fr[8] = {fr0.x, fr0.y, fr0.z, fr0.w, fr1.x, fr1.y, fr1.z, fr1.w};
	float const pf = (float)seq;
#pragma unroll
	for (int j = 0; j < 8; j++) {
	 float sn, cs;
	 sl_sincos(pf * fr[j], &sn, &cs);
	 float const ev = x[2 * j] * rn * qk_scale, od = x[2 * j + 1] * rn * qk_scale;
	 x[2 * j] = __bfloat162float(__float2bfloat16(ev * cs - od * sn)) * alpha;
	 x[2 * j + 1] = __bfloat162float(__float2bfloat16(ev * sn + od * cs)) * alpha;
	}
#pragma unroll
	for (int st = 0; st < 4; st++) { qb[st][0] = sl_h2(x[4 * st], x[4 * st + 1]); qb[st][1] = sl_h2(x[4 * st + 2], x[4 * st + 3]); }
 }
 int const nrow = seq - p0;
 if (nrow >= 0 && nrow < SL_TR && warp < 2) {
	float x0 = __bfloat162float(nx.x), x1 = __bfloat162float(nx.y), y0, y1;
	if (warp == 0) {
	 float const rn = rsqrtf(sl_wsum(x0 * x0 + x1 * x1) * (1.0f / SL_D) + eps);
	 x0 *= rn; x1 *= rn;
	 float sn, cs;
	 sl_sincos((float)seq * nfr, &sn, &cs);
	 y0 = (x0 * cs - x1 * sn) * k_rscale;
	 y1 = (x1 * cs + x0 * sn) * k_rscale;
	} else {
	 y0 = x0 * v_rscale; y1 = x1 * v_rscale;
	}
	__nv_fp8x2_storage_t const q8 = __nv_cvt_float2_to_fp8x2(make_float2(y0, y1), __NV_SATFINITE, __NV_E4M3);
	uint8_t* dst = (warp ? sm.vt : sm.kt) + nrow * SL_RB + (((4 * h + (lane >> 3)) ^ (nrow & 7)) << 4) + ((2 * lane) & 15);
	*reinterpret_cast<__nv_fp8x2_storage_t*>(dst) = q8;
	*reinterpret_cast<__nv_fp8x2_storage_t*>((warp ? v_cache : k_cache) + newrow * SL_RB + h * SL_D + 2 * lane) = q8;
 }
 asm volatile("cp.async.wait_group 0;" ::: "memory");
 __syncthreads();
 float o[4][4];
#pragma unroll
 for (int mt = 0; mt < 4; mt++) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
 float m0 = SL_MINIT, m1 = SL_MINIT, l0 = 0.f, l1 = 0.f;
 if (nl > 0) sl_tile(sm.kt, sm.vt, warp, SL_NW, h, c, pg, lane, nl < SL_TR, nl, qb, o, m0, m1, l0, l1);
#pragma unroll
 for (int o2 = 4; o2 < 32; o2 <<= 1) {
	l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
	l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
 }
#pragma unroll
 for (int mt = 0; mt < 4; mt++) {
	int const dA = 32 * (mt >> 1) + 2 * g + (mt & 1), dB = dA + 16;
	sm.po[warp][2 * c][dA] = o[mt][0]; sm.po[warp][2 * c + 1][dA] = o[mt][1];
	sm.po[warp][2 * c][dB] = o[mt][2]; sm.po[warp][2 * c + 1][dB] = o[mt][3];
 }
 if (g == 0) {
	sm.po[warp][2 * c][SL_D] = m0; sm.po[warp][2 * c][SL_D + 1] = l0;
	sm.po[warp][2 * c + 1][SL_D] = m1; sm.po[warp][2 * c + 1][SL_D + 1] = l1;
 }
 __syncthreads();
 {
	int const hd = tid / SL_TPH, d0 = (tid % SL_TPH) * SL_DPT;
	float Mc = SL_MINIT, Lc = 0.f, a[SL_DPT];
#pragma unroll
	for (int w = 0; w < SL_NW; w++) Mc = fmaxf(Mc, sm.po[w][hd][SL_D]);
#pragma unroll
	for (int j = 0; j < SL_DPT; j++) a[j] = 0.f;
#pragma unroll
	for (int w = 0; w < SL_NW; w++) {
	 float const wt = sl_ex2(sm.po[w][hd][SL_D] - Mc);
	 Lc += sm.po[w][hd][SL_D + 1] * wt;
#pragma unroll
	 for (int j = 0; j < SL_DPT; j++) a[j] += sm.po[w][hd][d0 + j] * wt;
	}
	asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
	int const ow = hd;
	uint32_t dst, mbr;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(sl_u32(&sm.mrg[r][d0])), "r"(ow));
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mbr) : "r"(sl_u32(&sm.mbm)), "r"(ow));
	asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
				:: "r"(dst), "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]), "r"(mbr) : "memory");
	if (tid % SL_TPH == 0) {
	 uint32_t dml;
	 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(sl_u32(&sm.mrg[r][SL_D])), "r"(ow));
	 asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
				 :: "r"(dml), "f"(Mc), "f"(Lc), "r"(mbr) : "memory");
	}
 }
 if (r < 8 && warp == 0) {
	asm volatile("{\n.reg .pred p;\nSLW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra SLW_%=;\n}\n"
				:: "r"(sl_u32(&sm.mbm)) : "memory");
	int const sl = lane & (SL_CS - 1);
	float2 const ml_ = *reinterpret_cast<const float2*>(&sm.mrg[sl][SL_D]);
	float const ms = ml_.x, ls = ml_.y;
	float M = ms;
#pragma unroll
	for (int o2 = 1; o2 < SL_CS; o2 <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
	float const ws = sl_ex2(ms - M);
	float L = ls * ws;
#pragma unroll
	for (int o2 = 1; o2 < SL_CS; o2 <<= 1) L += __shfl_xor_sync(0xffffffffu, L, o2);
	float b0 = 0.f, b1 = 0.f;
#pragma unroll
	for (int s = 0; s < SL_CS; s++) {
	 float const wt = __shfl_sync(0xffffffffu, ws, s);
	 float2 const ov = *reinterpret_cast<const float2*>(&sm.mrg[s][2 * lane]);
	 b0 += ov.x * wt; b1 += ov.y * wt;
	}
	float const inv = __fdividef(v_scale, L);
	b0 *= inv; b1 *= inv;
	float const rn = rsqrtf(sl_wsum(b0 * b0 + b1 * b1) * (1.0f / SL_D) + eps);
	*reinterpret_cast<__nv_bfloat162*>(out + (8 * h + r) * SL_D + 2 * lane) =
		__floats2bfloat162_rn(b0 * rn * gmul0, b1 * rn * gmul1);
 }
}
void sdl_launch(int64_t qkv, int64_t seq_lens, int64_t page_table, int64_t cache_loc, int64_t k_cache, int64_t v_cache,
				int64_t inv_freq, int64_t out, int64_t window, double qk_scale, double alpha, double k_rscale,
				double v_rscale, double v_scale, double eps, int64_t stream) {
 static bool configured = false;
 int const smem = (int)sizeof(SlSmem);
 if (!configured) {
	cudaFuncSetAttribute(sdl_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
	cudaFuncSetAttribute(sdl_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
	configured = true;
 }
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3(2 * SL_CS, 1, 1);
 cfg.blockDim = dim3(SL_NT, 1, 1);
 cfg.dynamicSmemBytes = smem;
 cfg.stream = reinterpret_cast<cudaStream_t>(stream);
 cudaLaunchAttribute attr[2];
 attr[0].id = cudaLaunchAttributeClusterDimension;
 attr[0].val.clusterDim.x = SL_CS;
 attr[0].val.clusterDim.y = 1;
 attr[0].val.clusterDim.z = 1;
 attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attr[1].val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = attr;
 cfg.numAttrs = 2;
 cudaError_t e = cudaLaunchKernelEx(&cfg, sdl_kernel, reinterpret_cast<const __nv_bfloat16*>(qkv),
									reinterpret_cast<const int*>(seq_lens), reinterpret_cast<const int*>(page_table),
									reinterpret_cast<const long long*>(cache_loc), reinterpret_cast<uint8_t*>(k_cache),
									reinterpret_cast<uint8_t*>(v_cache), reinterpret_cast<const float*>(inv_freq),
									reinterpret_cast<__nv_bfloat16*>(out), (int)window, (float)qk_scale, (float)alpha,
									(float)k_rscale, (float)v_rscale, (float)v_scale, (float)eps);
 if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
#undef SL_HQ
#undef SL_HKV
#undef SL_D
#undef SL_RB
#undef SL_PO
#undef SL_CS
#undef SL_TR
#undef SL_NW
#undef SL_NT
#undef SL_NU
#undef SL_RPP
#undef SL_NPASS
#undef SL_TPH
#undef SL_DPT
#undef SL_BLKB
#undef SL_MINIT
}
void muse_b1_sdl_launch(int64_t qkv, int64_t seq_lens, int64_t page_table, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t window, double qk_scale, double alpha, double k_rscale, double v_rscale, double v_scale, double eps, int64_t stream) { b1sdl::sdl_launch(qkv, seq_lens, page_table, cache_loc, k_cache, v_cache, inv_freq, out, window, qk_scale, alpha, k_rscale, v_rscale, v_scale, eps, stream); }
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdexcept>
#include <vector>
#define VX_PDL 1
#define VX_TRIG 1
#define VX_NEGCTL 0
#define VX_STAGE16 1
#define VX_STAGE32 2
#define VX_PUSH16 1
#define VX_GONLY 0
namespace vx9 {
constexpr int L = 8, HQ = 16, HKV = 2, D = 64;
constexpr int QKVW = (2 * HQ + 2 * HKV) * D;
constexpr int NST = 4;
constexpr int TB = 128 * 128;
constexpr int VTB = 72 * 128;
constexpr int NIMG = 2;
constexpr int MAXU = 64;
constexpr int RXR = 110;
constexpr int NT = 384;
constexpr float MINIT = -1.0e30f;
struct Smem {
	uint8_t k[NST][TB];
	uint8_t v[NST][TB];
	uint8_t img[2][NIMG][VTB];
	uint8_t nimg[2][VTB];
	uint8_t nk[32 * 128];
	float po[MAXU][64];
	__nv_bfloat16 rx[RXR][64];
	float rxm[RXR], rxl[RXR];
	float pom[MAXU], pol[MAXU];
	int flag;
	unsigned long long full[NST], vfull[2][NIMG], vempty[2][NIMG];
};
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t ph) {
	asm volatile("{\n.reg .pred p;\nVXW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra VXW_%=;\n}\n"
							 :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void cpa_arrive(uint32_t bar) {
	asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 ldg_v4(const void* p) {
	uint4 r;
	asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
	return r;
}
__device__ __forceinline__ uint2 ldg_v2(const void* p) {
	uint2 r;
	asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p) : "memory");
	return r;
}
__device__ __forceinline__ long long ldg_s64(const void* p) {
	long long r;
	asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(r) : "l"(p) : "memory");
	return r;
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
	uint32_t r;
	asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
	return r;
}
__device__ __forceinline__ float ex2(float x) {
	float y;
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}
__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi) {
	return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void sincos_cw32(float ang, float* sn, float* cs) {
''',
_MOEX_B40,
r'''__device__ __forceinline__ __half2 h2(uint32_t v) { return *reinterpret_cast<__half2*>(&v); }
__device__ __forceinline__ uint32_t u2(__half2 v) { return *reinterpret_cast<uint32_t*>(&v); }
__device__ __forceinline__ unsigned long long desc128(uint32_t a) {
	return (unsigned long long)((a >> 4) & 0x3FFF) | (1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) | (1ull << 62);
''',
_MOEX_B38,
r'''template <int N> __device__ __forceinline__ void fence_f(float (&x)[N]) {
#pragma unroll
	for (int i = 0; i < N; i++) asm volatile("" : "+f"(x[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void fence_u(uint32_t (&x)[N]) {
#pragma unroll
	for (int i = 0; i < N; i++) asm volatile("" : "+r"(x[i]) :: "memory");
}
#define VX_D32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define VX_O32(d) "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), \
	"=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]), \
	"=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), \
	"=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
#define VX_P32(d) "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), \
	"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), \
	"+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), \
	"+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
__device__ __forceinline__ void qk128_0(uint32_t (&d)[32], const uint32_t (&a)[4], unsigned long long db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
							 "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n" VX_D32 ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
							 : VX_O32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void qk128_1(uint32_t (&d)[32], const uint32_t (&a)[4], unsigned long long db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
							 "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n" VX_D32 ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
							 : VX_P32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void qk32_0(uint32_t (&d)[8], const uint32_t (&a)[4], unsigned long long db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
							 "wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3\n{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
							 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void qk32_1(uint32_t (&d)[8], const uint32_t (&a)[4], unsigned long long db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
							 "wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3\n{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
							 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void pv72(float (&d)[36], const uint32_t (&a)[4], unsigned long long db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
							 "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3\n"
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,"
							 "%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
							 "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
							 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
								 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
								 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
								 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
								 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ uint32_t sw128(int n, int k) { return (uint32_t)(n * 128 + ((((k >> 4) ^ n) & 7) << 4) + (k & 15)); }
template <int C>
__global__ void __launch_bounds__(NT, 1)
vx9_kernel(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ page_table, int pt_stride,
					 const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc, uint8_t* __restrict__ k_cache,
					 uint8_t* __restrict__ v_cache, const float* __restrict__ inv_freq, int window, float c2, float k_rscale,
					 float v_rscale, float v_scale, float eps, __nv_bfloat16* __restrict__ out,
					 __nv_bfloat16* __restrict__ ws_o, float* __restrict__ ws_ml, int* __restrict__ tickets,
					 unsigned long long* __restrict__ dbg) {
	extern __shared__ uint8_t smem_raw[];
	Smem& sm = *reinterpret_cast<Smem*>(smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u));
	constexpr int NS = C == 2 ? 4 : 6, G = NS / C;
	int const s = (int)blockIdx.x, b = (int)blockIdx.y;
	int const kr_ = s % C, grp = s / C;
	int const tid = threadIdx.x, lane = tid & 31;
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	int const seq = seq_lens[b];
	int const lo = max(0, seq - window + 1);
	int const n = seq - lo;
	int const chunk = (((n + NS - 1) / NS) + 127) / 128 * 128;
	int const p0 = min(seq, lo + s * chunk), p1 = min(seq, p0 + chunk);
	int const nt = (p1 - p0 + 127) >> 7;
	bool const last = (s == NS - 1);
	const int* ptb = page_table + (long long)b * pt_stride;
	constexpr int UPO = (128 + C - 1) / C, NPS = (UPO + 31) / 32;
	auto u0of = [](int r) { return (128 * r + C - 1) / C; };
	int const u0 = u0of(kr_), u1 = u0of(kr_ + 1);
	if (tid == 0) {
#pragma unroll
		for (int i = 0; i < NST; i++) mbar_init(su32(&sm.full[i]), 128);
#pragma unroll
		for (int h = 0; h < 2; h++)
#pragma unroll
			for (int i = 0; i < NIMG; i++) { mbar_init(su32(&sm.vfull[h][i]), 128); mbar_init(su32(&sm.vempty[h][i]), 1); }
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	if (nt > NST) __trap();
	__syncthreads();
	cluster_arrive_relaxed();
	if (tid < 128) {
		int const kk0 = tid >> 3, c = tid & 7;
		int rows[NST][8];
#pragma unroll
		for (int jj = 0; jj < NST; jj++)
#pragma unroll
			for (int i = 0; i < 8; i++) {
				int const pos = p0 + 128 * jj + 16 * i + kk0;
				rows[jj][i] = (jj < nt && pos < p1) ? __ldg(ptb + pos) : -1;
			}
		uint64_t kvp9_;
		asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(kvp9_));
		auto issue = [&](int jj) {
			uint32_t const kb = su32(sm.k[jj]), vb = su32(sm.v[jj]);
#pragma unroll
			for (int i = 0; i < 8; i++) {
				int const key = 16 * i + kk0, row = rows[jj][i];
				uint32_t const sz = row >= 0 ? 16u : 0u;
				long long const go = (long long)(row >= 0 ? row : 0) * 128 + c * 16;
				uint32_t const so = (uint32_t)(key * 128 + ((c ^ (key & 7)) << 4));
				asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" :: "r"(kb + so), "l"(k_cache + go), "r"(sz), "l"(kvp9_) : "memory");
				asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" :: "r"(vb + so), "l"(v_cache + go), "r"(sz), "l"(kvp9_) : "memory");
			}
			cpa_arrive(su32(&sm.full[jj]));
		};
		auto vtile = [&](int jj) {
			int const im = jj % NIMG;
			if (jj >= NIMG) {
				mbar_wait(su32(&sm.vempty[0][im]), ((jj / NIMG) - 1) & 1);
				mbar_wait(su32(&sm.vempty[1][im]), ((jj / NIMG) - 1) & 1);
			}
			const uint8_t* vs = sm.v[jj];
#pragma unroll
			for (int rr = 0; rr < 2; rr++) {
				int const it = tid + 128 * rr;
				int const h = it >> 7, kg = it & 31, dc = (it >> 5) & 3, cc = 4 * h + dc;
				int const blk = kg >> 3, hi = (kg >> 2) & 1, t4 = kg & 3;
				int const k0 = 32 * blk + 16 * hi + 2 * t4;
				uint8_t* vt = sm.img[h][im];
				uint4 const r0 = *reinterpret_cast<const uint4*>(vs + k0 * 128 + ((cc ^ (k0 & 7)) << 4));
				uint4 const r1 = *reinterpret_cast<const uint4*>(vs + (k0 + 1) * 128 + ((cc ^ ((k0 + 1) & 7)) << 4));
				uint4 const r2 = *reinterpret_cast<const uint4*>(vs + (k0 + 8) * 128 + ((cc ^ ((k0 + 8) & 7)) << 4));
				uint4 const r3 = *reinterpret_cast<const uint4*>(vs + (k0 + 9) * 128 + ((cc ^ ((k0 + 9) & 7)) << 4));
				uint32_t const* w0 = reinterpret_cast<const uint32_t*>(&r0);
				uint32_t const* w1 = reinterpret_cast<const uint32_t*>(&r1);
				uint32_t const* w2 = reinterpret_cast<const uint32_t*>(&r2);
				uint32_t const* w3 = reinterpret_cast<const uint32_t*>(&r3);
				int const kc = 4 * kg;
#pragma unroll
				for (int wd = 0; wd < 4; wd++) {
					uint32_t const a01 = prmt(w0[wd], w1[wd], 0x5140), b01 = prmt(w0[wd], w1[wd], 0x7362);
					uint32_t const a23 = prmt(w2[wd], w3[wd], 0x5140), b23 = prmt(w2[wd], w3[wd], 0x7362);
					int const n0 = 16 * dc + 4 * wd;
					*reinterpret_cast<uint32_t*>(vt + sw128(n0 + 0, kc)) = prmt(a01, a23, 0x5410);
					*reinterpret_cast<uint32_t*>(vt + sw128(n0 + 1, kc)) = prmt(a01, a23, 0x7632);
					*reinterpret_cast<uint32_t*>(vt + sw128(n0 + 2, kc)) = prmt(b01, b23, 0x5410);
					*reinterpret_cast<uint32_t*>(vt + sw128(n0 + 3, kc)) = prmt(b01, b23, 0x7632);
				}
			}
			fence_async();
			mbar_arrive(su32(&sm.vfull[0][im]));
			mbar_arrive(su32(&sm.vfull[1][im]));
		};
		auto landed = [&](int jj) {
			mbar_wait(su32(&sm.full[jj]), 0);
		};
		constexpr int STG = C == 6 ? VX_STAGE16 : VX_STAGE32;
		int j0 = 0;
#pragma unroll
		for (int jj = 0; jj < NST; jj++)
			if (jj < STG && jj < nt) issue(jj);
		if (nt > STG) {
			landed(0);
			vtile(0);
#pragma unroll
			for (int jj = 0; jj < NST; jj++)
				if (jj >= STG && jj < nt) issue(jj);
			j0 = 1;
		}
		for (int jj = j0; jj < nt; jj++) {
			landed(jj);
			vtile(jj);
		}
		cluster_wait();
		cluster_arrive_release();
		cluster_wait();
	} else {
		int const h = (tid >> 7) - 1, ct = tid & 127, w = ct >> 5, g = lane >> 2, t = lane & 3;
		{
			uint32_t const ones = 0x38383838u;
			uint32_t* ni = reinterpret_cast<uint32_t*>(sm.nimg[h]);
			for (int i = ct; i < 64 * 32; i += 128) ni[i] = 0u;
			for (int i = ct; i < 8 * 32; i += 128) ni[64 * 32 + i] = ones;
#pragma unroll
			for (int im = 0; im < NIMG; im++)
				for (int i = ct; i < 8 * 32; i += 128) reinterpret_cast<uint32_t*>(sm.img[h][im])[64 * 32 + i] = ones;
			if (ct < 96) {
				int const row = 8 + (ct >> 2), ch = 4 * h + (ct & 3);
				*reinterpret_cast<uint4*>(sm.nk + row * 128 + ((ch ^ (row & 7)) << 4)) = make_uint4(0u, 0u, 0u, 0u);
			}
			fence_async();
			named_bar(2 + h, 128);
		}
		asm volatile("griddepcontrol.wait;" ::: "memory");
		int const mt = tid - 128, mdq = mt & 7;
		uint4 gr[NPS];
#pragma unroll
		for (int ps = 0; ps < NPS; ps++) {
			int const u = u0 + 32 * ps + (mt >> 3);
			gr[ps] = make_uint4(0u, 0u, 0u, 0u);
			if (u < u1) {
				int const hh = u >> 6, r = u & 63, tok = 2 * (r >> 4) + ((r >> 3) & 1), hq = 8 * hh + (r & 7);
				gr[ps] = ldg_v4(qkv + ((long long)b * L + tok) * QKVW + (HQ + 2 * HKV) * D + hq * D + 8 * mdq);
			}
		}
		uint2 qraw[2][4];
#pragma unroll
		for (int e = 0; e < 2; e++)
#pragma unroll
			for (int c4 = 0; c4 < 4; c4++) qraw[e][c4] = ldg_v2(qkv + ((long long)b * L + 2 * w + e) * QKVW + (8 * h + g) * D + 16 * c4 + 4 * t);
		uint2 frr[4];
#pragma unroll
		for (int c4 = 0; c4 < 4; c4++) frr[c4] = ldg_v2(inv_freq + 8 * c4 + 2 * t);
		int const ntok = ct >> 4, nisv = (ct >> 3) & 1, nd0 = (ct & 7) * 8;
		uint4 nraw = make_uint4(0u, 0u, 0u, 0u), nfr = make_uint4(0u, 0u, 0u, 0u);
		long long ncrow = 0;
		if (last) {
			nraw = ldg_v4(qkv + ((long long)b * L + ntok) * QKVW + (HQ + nisv * HKV + h) * D + nd0);
			ncrow = ldg_s64(cache_loc + (long long)b * L + ntok);
			nfr = ldg_v4(inv_freq + nd0 / 2);
		}
		float sg[NPS][8];
#pragma unroll
		for (int ps = 0; ps < NPS; ps++) {
			__nv_bfloat162 const* g2 = reinterpret_cast<const __nv_bfloat162*>(&gr[ps]);
#pragma unroll
			for (int i = 0; i < 4; i++) {
				sg[ps][2 * i] = __frcp_rn(1.f + __expf(-__bfloat162float(g2[i].x)));
				sg[ps][2 * i + 1] = __frcp_rn(1.f + __expf(-__bfloat162float(g2[i].y)));
			}
		}
#pragma unroll
		for (int ps = 0; ps < NPS; ps++) fence_f(sg[ps]);
		uint32_t qf[2][4];
		{
			float x[2][16];
#pragma unroll
			for (int e = 0; e < 2; e++) {
				int const tok = 2 * w + e;
				float ss = 0.f;
#pragma unroll
				for (int c4 = 0; c4 < 4; c4++) {
					uint2 const raw = qraw[e][c4];
					__nv_bfloat162 const q0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
					__nv_bfloat162 const q1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
					x[e][4 * c4 + 0] = __bfloat162float(q0.x); x[e][4 * c4 + 1] = __bfloat162float(q0.y);
					x[e][4 * c4 + 2] = __bfloat162float(q1.x); x[e][4 * c4 + 3] = __bfloat162float(q1.y);
#pragma unroll
					for (int i = 0; i < 4; i++) ss += x[e][4 * c4 + i] * x[e][4 * c4 + i];
				}
				ss += __shfl_xor_sync(0xffffffffu, ss, 1);
				ss += __shfl_xor_sync(0xffffffffu, ss, 2);
				float const rn = rsqrtf(ss * (1.0f / D) + eps);
				float const pf = (float)(seq + tok);
#pragma unroll
				for (int c4 = 0; c4 < 4; c4++) {
					float2 const fr = make_float2(__uint_as_float(frr[c4].x), __uint_as_float(frr[c4].y));
#pragma unroll
					for (int i2 = 0; i2 < 2; i2++) {
						float sn, cs;
						sincos_cw32(pf * (i2 ? fr.y : fr.x), &sn, &cs);
						float const ev = x[e][4 * c4 + 2 * i2] * rn, od = x[e][4 * c4 + 2 * i2 + 1] * rn;
						x[e][4 * c4 + 2 * i2] = ev * cs - od * sn;
						x[e][4 * c4 + 2 * i2 + 1] = ev * sn + od * cs;
					}
				}
			}
#pragma unroll
			for (int ks = 0; ks < 2; ks++)
#pragma unroll
				for (int e = 0; e < 2; e++)
#pragma unroll
					for (int hi2 = 0; hi2 < 2; hi2++) {
						int const c4 = 2 * ks + hi2;
						qf[ks][e + 2 * hi2] = e4m3x2(x[e][4 * c4], x[e][4 * c4 + 1]) | (e4m3x2(x[e][4 * c4 + 2], x[e][4 * c4 + 3]) << 16);
					}
		}
		if (last) {
			int const tok = ntok, isv = nisv, d0 = nd0;
			uint4 const raw = nraw;
			long long const crow = ncrow;
			float x[8];
			{
				__nv_bfloat162 const* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
				for (int i = 0; i < 4; i++) { x[2 * i] = __bfloat162float(p2[i].x); x[2 * i + 1] = __bfloat162float(p2[i].y); }
			}
			float ss = 0.f;
#pragma unroll
			for (int i = 0; i < 8; i++) ss += x[i] * x[i];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			ss += __shfl_xor_sync(0xffffffffu, ss, 4);
			if (!isv) {
				float const rn = rsqrtf(ss * (1.0f / D) + eps);
#pragma unroll
				for (int i = 0; i < 8; i++) x[i] *= rn;
				float const pf = (float)(seq + tok);
				float4 const fr = make_float4(__uint_as_float(nfr.x), __uint_as_float(nfr.y), __uint_as_float(nfr.z), __uint_as_float(nfr.w));
#pragma unroll
				for (int i2 = 0; i2 < 4; i2++) {
					float sn, cs;
					sincos_cw32(pf * (i2 == 0 ? fr.x : i2 == 1 ? fr.y : i2 == 2 ? fr.z : fr.w), &sn, &cs);
					float const ev = x[2 * i2], od = x[2 * i2 + 1];
					x[2 * i2] = ev * cs - od * sn; x[2 * i2 + 1] = ev * sn + od * cs;
				}
#pragma unroll
				for (int i = 0; i < 8; i++) x[i] *= k_rscale;
			} else {
#pragma unroll
				for (int i = 0; i < 8; i++) x[i] *= v_rscale;
			}
			uint2 q8;
			q8.x = e4m3x2(x[0], x[1]) | (e4m3x2(x[2], x[3]) << 16);
			q8.y = e4m3x2(x[4], x[5]) | (e4m3x2(x[6], x[7]) << 16);
			*reinterpret_cast<uint2*>((isv ? v_cache : k_cache) + crow * 128 + h * 64 + d0) = q8;
			if (!isv) {
				*reinterpret_cast<uint2*>(sm.nk + sw128(tok, h * 64 + d0)) = q8;
			} else {
				int const kc = 4 * (tok >> 1) + (tok & 1);
				uint8_t const* by = reinterpret_cast<const uint8_t*>(&q8);
#pragma unroll
				for (int i = 0; i < 8; i++) sm.nimg[h][sw128(d0 + i, kc)] = by[i];
			}
			fence_async();
			named_bar(2 + h, 128);
		}
		float o[36];
#pragma unroll
		for (int i = 0; i < 36; i++) o[i] = 0.f;
		float mref[2] = {MINIT, MINIT};
		int const tokA = 2 * w, tokB = 2 * w + 1;
		int const lowA = seq + tokA - window + 1, lowB = seq + tokB - window + 1;
		__half2 const c8h = __float2half2_rn(8.f * c2);
		__half2 const lo2 = __float2half2_rn(1024.f);
		auto softmax = [&](auto nj8c, auto& sc, int tbase, int tlim, bool isnew, auto& a) {
			constexpr int NJ8 = decltype(nj8c)::value;
			bool const edge = isnew || (tbase + 8 * NJ8 > tlim) || (tbase < lowB);
			if (edge) {
#pragma unroll
				for (int j8 = 0; j8 < NJ8; j8++)
#pragma unroll
					for (int e = 0; e < 2; e++) {
						int const kl = 8 * j8 + 2 * t + e, pos = tbase + kl;
						bool vA, vB;
						if (isnew) { vA = kl < L && kl <= tokA; vB = kl < L && kl <= tokB; }
						else { vA = pos < tlim && pos >= lowA; vB = pos < tlim && pos >= lowB; }
						uint32_t const keep = e ? 0x0000FFFFu : 0xFFFF0000u, neg = e ? 0xFC000000u : 0x0000FC00u;
						if (!vA) sc[2 * j8] = (sc[2 * j8] & keep) | neg;
						if (!vB) sc[2 * j8 + 1] = (sc[2 * j8 + 1] & keep) | neg;
					}
			}
			__half2 mA2 = h2(sc[0]), mB2 = h2(sc[1]);
#pragma unroll
			for (int j8 = 1; j8 < NJ8; j8++) { mA2 = __hmax2(mA2, h2(sc[2 * j8])); mB2 = __hmax2(mB2, h2(sc[2 * j8 + 1])); }
''',
_MOEX_B31,
r'''			float alA = 1.f, alB = 1.f;
			bool resc = false;
			if (mxA > mref[0] + 8.5f) { float const nm = ceilf(mxA * 8.f) * 0.125f - 8.f; alA = ex2(mref[0] - nm); mref[0] = nm; resc = true; }
			if (mxB > mref[1] + 8.5f) { float const nm = ceilf(mxB * 8.f) * 0.125f - 8.f; alB = ex2(mref[1] - nm); mref[1] = nm; resc = true; }
			if (resc) {
#pragma unroll
				for (int jj = 0; jj < 9; jj++) { o[4 * jj] *= alA; o[4 * jj + 1] *= alA; o[4 * jj + 2] *= alB; o[4 * jj + 3] *= alB; }
			}
			__half2 const bA = __float2half2_rn(mref[0] > -1.0e29f ? 1080.f - 8.f * mref[0] : -60000.f);
			__half2 const bB = __float2half2_rn(mref[1] > -1.0e29f ? 1080.f - 8.f * mref[1] : -60000.f);
#pragma unroll
			for (int j8 = 0; j8 < NJ8; j8++) {
				sc[2 * j8] = u2(__hmax2(__hfma2(h2(sc[2 * j8]), c8h, bA), lo2));
				sc[2 * j8 + 1] = u2(__hmax2(__hfma2(h2(sc[2 * j8 + 1]), c8h, bB), lo2));
			}
#pragma unroll
			for (int ks = 0; ks < NJ8 / 4; ks++) {
				a[ks][0] = prmt(sc[8 * ks + 0], sc[8 * ks + 2], 0x6420);
				a[ks][1] = prmt(sc[8 * ks + 1], sc[8 * ks + 3], 0x6420);
				a[ks][2] = prmt(sc[8 * ks + 4], sc[8 * ks + 6], 0x6420);
				a[ks][3] = prmt(sc[8 * ks + 5], sc[8 * ks + 7], 0x6420);
			}
		};
		uint32_t a[4][4], an[1][4];
#pragma unroll
		for (int i = 0; i < 4; i++) { an[0][i] = 0u;
#pragma unroll
			for (int k2 = 0; k2 < 4; k2++) a[k2][i] = 0u; }
		auto fence_a = [&]() {
#pragma unroll
			for (int k2 = 0; k2 < 4; k2++) fence_u(a[k2]);
			fence_u(an[0]);
		};
		if (last) {
			uint32_t sc[8];
			uint32_t const kb = su32(sm.nk) + 64 * h;
			wg_fence();
			qk32_0(sc, qf[0], desc128(kb));
			qk32_1(sc, qf[1], desc128(kb + 32));
			wg_commit();
			wg_wait0();
			fence_u(sc); fence_f(o); fence_a();
			softmax(std::integral_constant<int, 4>{}, sc, seq, seq + L, true, an);
			fence_f(o);
			wg_fence();
			pv72(o, an[0], desc128(su32(sm.nimg[h])));
			wg_commit();
		}
		int prev = -1;
		for (int jj = 0; jj < nt; jj++) {
			mbar_wait(su32(&sm.full[jj]), 0);
			fence_async();
			uint32_t sc[32];
			uint32_t const kb = su32(sm.k[jj]) + 64 * h;
			wg_fence();
			qk128_0(sc, qf[0], desc128(kb));
			qk128_1(sc, qf[1], desc128(kb + 32));
			wg_commit();
			wg_wait0();
			fence_u(sc); fence_f(o); fence_a();
			if (prev >= 0 && ct == 0) mbar_arrive(su32(&sm.vempty[h][prev % NIMG]));
			softmax(std::integral_constant<int, 16>{}, sc, p0 + 128 * jj, p1, false, a);
			int const im = jj % NIMG;
			mbar_wait(su32(&sm.vfull[h][im]), (jj / NIMG) & 1);
			uint32_t const vb = su32(sm.img[h][im]);
			fence_f(o);
			wg_fence();
#pragma unroll
			for (int ks = 0; ks < 4; ks++) pv72(o, a[ks], desc128(vb + 32 * ks));
			wg_commit();
			prev = jj;
		}
		wg_wait0();
		fence_f(o); fence_a();
		if (prev >= 0 && ct == 0) mbar_arrive(su32(&sm.vempty[h][prev % NIMG]));
		cluster_wait();
#pragma unroll
		for (int e = 0; e < 2; e++) {
			int const r = 16 * w + g + 8 * e, u = 64 * h + r;
			int own = 0;
			for (int x = 1; x < C; x++) if (u >= u0of(x)) own = x;
			float const mm = mref[e], ll = o[32 + 2 * e];
			uint32_t P[8];
#pragma unroll
			for (int jj = 0; jj < 8; jj++) {
				__nv_bfloat162 const v = __floats2bfloat162_rn(o[4 * jj + 2 * e], o[4 * jj + 2 * e + 1]);
				P[jj] = *reinterpret_cast<const uint32_t*>(&v);
			}
			auto sel4 = [](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int i) { return i == 0 ? a0 : i == 1 ? a1 : i == 2 ? a2 : a3; };
			uint32_t lo[4], hi[4];
			lo[0] = sel4(P[0], P[1], P[2], P[3], t);
			hi[0] = sel4(P[4], P[5], P[6], P[7], t);
#pragma unroll
			for (int k = 1; k < 4; k++) {
				lo[k] = __shfl_xor_sync(0xffffffffu, sel4(P[0], P[1], P[2], P[3], t ^ k), k);
				hi[k] = __shfl_xor_sync(0xffffffffu, sel4(P[4], P[5], P[6], P[7], t ^ k), k);
			}
			uint32_t cl[4], ch[4];
#pragma unroll
			for (int pp = 0; pp < 4; pp++) { cl[pp] = sel4(lo[0], lo[1], lo[2], lo[3], pp ^ t); ch[pp] = sel4(hi[0], hi[1], hi[2], hi[3], pp ^ t); }
			if (own == kr_) {
#pragma unroll
				for (int jj = 0; jj < 8; jj++)
					*reinterpret_cast<float2*>(&sm.po[u - u0][8 * jj + 2 * t]) = make_float2(o[4 * jj + 2 * e], o[4 * jj + 2 * e + 1]);
				if (t == 0) { sm.pom[u - u0] = mm; sm.pol[u - u0] = ll; }
			} else {
				int const slot = kr_ < own ? kr_ : kr_ - 1, ri = slot * UPO + (u - u0of(own));
				uint32_t ro, rm, rl;
				asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ro) : "r"(su32(&sm.rx[ri][0])), "r"(own));
				asm volatile("st.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(ro + 16 * t), "r"(cl[0]), "r"(cl[1]), "r"(cl[2]), "r"(cl[3]) : "memory");
				asm volatile("st.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(ro + 16 * (t + 4)), "r"(ch[0]), "r"(ch[1]), "r"(ch[2]), "r"(ch[3]) : "memory");
				if (t == 0) {
					asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rm) : "r"(su32(&sm.rxm[ri])), "r"(own));
					asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rl) : "r"(su32(&sm.rxl[ri])), "r"(own));
					asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rm), "f"(mm) : "memory");
					asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rl), "f"(ll) : "memory");
				}
			}
		}
		cluster_arrive_release();
		cluster_wait();
		float acc[NPS][8], Ms[NPS], Ls[NPS];
#pragma unroll
		for (int ps = 0; ps < NPS; ps++) {
			int const u = u0 + 32 * ps + (mt >> 3);
			Ms[ps] = MINIT; Ls[ps] = 0.f;
#pragma unroll
			for (int i = 0; i < 8; i++) acc[ps][i] = 0.f;
			if (u < u1) {
				int const lu = u - u0;
				float const m0 = sm.pom[lu];
				float M = m0;
#pragma unroll
				for (int sl = 0; sl < C - 1; sl++) M = fmaxf(M, sm.rxm[sl * UPO + lu]);
				{
					float const sc0 = m0 > -1.0e29f ? ex2(m0 - M) : 0.f;
					float4 const x0 = *reinterpret_cast<const float4*>(&sm.po[lu][8 * mdq]);
					float4 const x1 = *reinterpret_cast<const float4*>(&sm.po[lu][8 * mdq + 4]);
					acc[ps][0] = sc0 * x0.x; acc[ps][1] = sc0 * x0.y; acc[ps][2] = sc0 * x0.z; acc[ps][3] = sc0 * x0.w;
					acc[ps][4] = sc0 * x1.x; acc[ps][5] = sc0 * x1.y; acc[ps][6] = sc0 * x1.z; acc[ps][7] = sc0 * x1.w;
					Ls[ps] = sc0 * sm.pol[lu];
				}
#pragma unroll
				for (int sl = 0; sl < C - 1; sl++) {
					float const mp = sm.rxm[sl * UPO + lu];
					if (mp <= -1.0e29f) continue;
					float const sc = ex2(mp - M);
					uint4 const uu = *reinterpret_cast<const uint4*>(&sm.rx[sl * UPO + lu][8 * mdq]);
					__nv_bfloat162 const* b2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
#pragma unroll
					for (int i = 0; i < 4; i++) { acc[ps][2 * i] += sc * __bfloat162float(b2[i].x); acc[ps][2 * i + 1] += sc * __bfloat162float(b2[i].y); }
					Ls[ps] += sc * sm.rxl[sl * UPO + lu];
				}
				Ms[ps] = M;
			}
		}
		bool fin = true;
		if (G == 2) {
#pragma unroll
			for (int ps = 0; ps < NPS; ps++) {
				int const u = u0 + 32 * ps + (mt >> 3);
				if (u < u1) {
					long long const wi = ((long long)(b * 2 + grp) * 128 + u);
					uint32_t pw[4];
#pragma unroll
					for (int i = 0; i < 4; i++) {
						__nv_bfloat162 const v = __floats2bfloat162_rn(acc[ps][2 * i], acc[ps][2 * i + 1]);
						pw[i] = *reinterpret_cast<const uint32_t*>(&v);
					}
					asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(ws_o + wi * 64 + 8 * mdq), "r"(pw[0]), "r"(pw[1]), "r"(pw[2]),
											 "r"(pw[3]) : "memory");
					if (mdq == 0) { ws_ml[wi * 2] = Ms[ps]; ws_ml[wi * 2 + 1] = Ls[ps]; }
				}
			}
			named_bar(1, 256);
			if (mt == 0) {
				int old;
				asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(&tickets[b * C + kr_]) : "memory");
				sm.flag = (old == G - 1);
				if (old == G - 1) tickets[b * C + kr_] = 0;
			}
			named_bar(1, 256);
			fin = sm.flag != 0;
			if (fin) {
#pragma unroll
				for (int ps = 0; ps < NPS; ps++) {
					int const u = u0 + 32 * ps + (mt >> 3);
					if (u < u1) {
						long long const wo = ((long long)(b * 2 + (1 - grp)) * 128 + u);
						float const mp = __ldcg(ws_ml + wo * 2), lp = __ldcg(ws_ml + wo * 2 + 1);
						uint4 const uu = __ldcg(reinterpret_cast<const uint4*>(ws_o + wo * 64 + 8 * mdq));
						float const M = fmaxf(Ms[ps], mp);
						float const s0 = Ms[ps] > -1.0e29f ? ex2(Ms[ps] - M) : 0.f, s1 = mp > -1.0e29f ? ex2(mp - M) : 0.f;
						__nv_bfloat162 const* b2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
#pragma unroll
						for (int i = 0; i < 4; i++) {
							float const m0 = __bfloat162float(__float2bfloat16_rn(acc[ps][2 * i]));
							float const m1 = __bfloat162float(__float2bfloat16_rn(acc[ps][2 * i + 1]));
							acc[ps][2 * i] = __fadd_rn(__fmul_rn(s0, m0), __fmul_rn(s1, __bfloat162float(b2[i].x)));
							acc[ps][2 * i + 1] = __fadd_rn(__fmul_rn(s0, m1), __fmul_rn(s1, __bfloat162float(b2[i].y)));
						}
						Ls[ps] = __fadd_rn(__fmul_rn(s0, Ls[ps]), __fmul_rn(s1, lp));
						Ms[ps] = M;
					}
				}
			}
		}
		if (fin) {
#pragma unroll
			for (int ps = 0; ps < NPS; ps++) {
				int const u = u0 + 32 * ps + (mt >> 3);
				bool const ok = u < u1;
				float const inv = ok ? v_scale / Ls[ps] : 0.f;
				float ss = 0.f;
#pragma unroll
				for (int i = 0; i < 8; i++) { acc[ps][i] *= inv; ss += acc[ps][i] * acc[ps][i]; }
				ss += __shfl_xor_sync(0xffffffffu, ss, 1);
				ss += __shfl_xor_sync(0xffffffffu, ss, 2);
				ss += __shfl_xor_sync(0xffffffffu, ss, 4);
				float const rn = rsqrtf(ss * (1.0f / D) + eps);
				if (ok) {
					int const hh = u >> 6, r = u & 63, tok = 2 * (r >> 4) + ((r >> 3) & 1), hq = 8 * hh + (r & 7);
					uint32_t rw[4];
#pragma unroll
					for (int i = 0; i < 4; i++) {
						__nv_bfloat162 const v = __floats2bfloat162_rn(acc[ps][2 * i] * rn * sg[ps][2 * i], acc[ps][2 * i + 1] * rn * sg[ps][2 * i + 1]);
						rw[i] = *reinterpret_cast<const uint32_t*>(&v);
					}
					asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(out + ((long long)b * L + tok) * (HQ * D) + hq * D + 8 * mdq),
											 "r"(rw[0]), "r"(rw[1]), "r"(rw[2]), "r"(rw[3]) : "memory");
				}
			}
		}
	}
}
}
void muse_vx9_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache,
										 int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS, int64_t C, int64_t window, double c2,
										 double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws_o, int64_t ws_ml, int64_t tickets, int64_t dbg,
										 int64_t stream) {
	using namespace vx9;
	if (!((NS == 4 && C == 2) || (NS == 6 && C == 6))) throw std::runtime_error("vx9: (NS, C) must be (4, 2) or (6, 6)");
	int const smem = (int)sizeof(Smem) + 1024;
	static bool attr = false;
	if (!attr) {
		cudaFuncSetAttribute(vx9_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
		cudaFuncSetAttribute(vx9_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
		attr = true;
	}
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)NS, (unsigned)B, 1);
	cfg.blockDim = dim3(NT, 1, 1);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = (cudaStream_t)stream;
	cudaLaunchAttribute la[2];
	la[0].id = cudaLaunchAttributeClusterDimension;
	la[0].val.clusterDim.x = (unsigned)C;
	la[0].val.clusterDim.y = 1;
	la[0].val.clusterDim.z = 1;
	la[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	la[1].val.programmaticStreamSerializationAllowed = VX_PDL;
	cfg.attrs = la;
	cfg.numAttrs = 2;
	auto go = [&](auto kern) {
		return cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, (const int*)page_table, (int)pt_stride, (const int*)seq_lens,
															(const long long*)cache_loc, (uint8_t*)k_cache, (uint8_t*)v_cache, (const float*)inv_freq, (int)window,
															(float)c2, (float)k_rscale, (float)v_rscale, (float)v_scale, (float)eps, (__nv_bfloat16*)out,
															(__nv_bfloat16*)ws_o, (float*)ws_ml, (int*)tickets, (unsigned long long*)dbg);
	};
	cudaError_t e = C == 2 ? go(vx9_kernel<2>) : go(vx9_kernel<6>);
	if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
std::vector<int64_t> muse_vx9_occ(int64_t C) {
	using namespace vx9;
	int const smem = (int)sizeof(Smem) + 1024;
	if (C != 2 && C != 6) return {-1, (int64_t)smem, -1};
	cudaFuncSetAttribute(vx9_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
	cudaFuncSetAttribute(vx9_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)(C == 2 ? 4 : 6), 32, 1);
	cfg.blockDim = dim3(NT, 1, 1);
	cfg.dynamicSmemBytes = smem;
	cudaLaunchAttribute la[1];
	la[0].id = cudaLaunchAttributeClusterDimension;
	la[0].val.clusterDim.x = (unsigned)C;
	la[0].val.clusterDim.y = 1;
	la[0].val.clusterDim.z = 1;
	cfg.attrs = la;
	cfg.numAttrs = 1;
	int ncl = -1;
	cudaError_t e = C == 2 ? cudaOccupancyMaxActiveClusters(&ncl, vx9_kernel<2>, &cfg) : cudaOccupancyMaxActiveClusters(&ncl, vx9_kernel<6>, &cfg);
	return {(int64_t)ncl, (int64_t)smem, (int64_t)e};
}
''',
])
_BDX1_EXT = _LvExt(name="cmuse_bdx1_x1b_ly_okp_w7_w7c_643f98_b0_f2kvp_bmBP", cpp_sources=_BDX1_CPP, cuda_sources=_BDX1_SRC, functions=["bdx1"],
				   extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
def _bdx1_ext():
	return _BDX1_EXT
def _bdx1_ok(cfg):
	return (BDX1 and cfg["q_len"] == 1 and not cfg["window"] and cfg["batch"] >= 2 and not cfg["rope_theta"]
			and cfg["page_size"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64)
def _bdx1_full(data, cfg):
	B = cfg["batch"]
	qkv = data["qkv"].view(B, -1)
	dev = qkv.device
	G = _sm_count(dev)
	key = (B, str(dev))
	s = _BDX1_ST.get(key)
	if s is None:
		s = _BDX1_ST[key] = {
			"sums": torch.zeros((B * 1040,), dtype=torch.float32, device=dev),
			"done": torch.zeros((B,), dtype=torch.int32, device=dev),
			"uns": torch.zeros((B,), dtype=torch.int32, device=dev),
			"cls": torch.zeros(((G + B) * 1056,), dtype=torch.float32, device=dev),
			"cflag": torch.zeros((G + B,), dtype=torch.int32, device=dev),
		}
	kv_scale = float(cfg["kv_scale"])
	vk = (kv_scale, str(dev))
	vs = _BDX1_VS.get(vk)
	if vs is None:
		vs = _BDX1_VS[vk] = torch.tensor([kv_scale], dtype=torch.float32, device=dev)
	out = torch.empty((B, 1, 16 * 64), dtype=torch.bfloat16, device=dev)
	smqk = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
	_bdx1_ext().bdx1(qkv, data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), data["page_table"],
					 data["seq_lens"], data["cache_loc"], data["k_scale"], vs, smqk, 1.0 / kv_scale, 1.0 / kv_scale, RMS_EPS,
					 B, G, _BDX1_BW, s["sums"], s["done"], s["uns"], s["cls"], s["cflag"], out, 0)
	return out
Z19_OKP = True
def _okp_ok(x, w, tokens):
	return (Z19_OKP and 17 <= tokens <= 32 and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] == 1024
			and x.is_contiguous() and x.data_ptr() % 16 == 0 and w.dtype == torch.bfloat16 and tuple(w.shape) == (8192, 1024)
			and w.is_contiguous() and w.data_ptr() % 16 == 0)
_OK_CPP = "void ok_init();\nvoid ok_launch(at::Tensor x, at::Tensor w, at::Tensor out);\n"
_OK_EXT = _LvExt(name="cokc_pb_ok128_4fff1a2a_kOTMQk", cpp_sources=[_OK_CPP], cuda_sources=[_OK_SRC], functions=["ok_init", "ok_launch"],
				 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
_PB_CPP = "void pb_g1k_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m, int64_t n, int64_t k, int64_t has_sub, int64_t te);\n"
_PB_EXT = _LvExt(name="cokc_pb_g1k_w12_ad02ace9", cpp_sources=[_PB_CPP], cuda_sources=[_PB_SRC], functions=["pb_g1k_launch"],
				 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
def _pb_qkv_mm(x, tokens, state, te=0):
	if not (SW_PROJ_G12 and 2 <= tokens <= 8 and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()):
		return None
	pk = state.get("g12_qkv_gate")
	m, k = x.shape
	if pk is None or m != tokens or k != 8192 or pk["K"] != 8192 or pk["N"] % 32 != 0:
		return None
	out = torch.empty((m, pk["N"]), dtype=torch.bfloat16, device=x.device)
	_PB_EXT.pb_g1k_launch(pk["packed"], x, out, pk["pt"], _g12c.VDEC, 2.0 ** -pk["ks"], m, pk["N"], k, 1 if pk.get("has_sub", False) else 0, int(te))
	return out
_BF256_CPP = (
	"at::Tensor bf256_encode_w(at::Tensor wt, int64_t box_rows);\n"
	"void bf256_init();\n"
	"void bf256_o_launch(at::Tensor x, at::Tensor tw_buf, at::Tensor out, int64_t pdl);\n"
	"void bf256_qkv_launch(at::Tensor x, at::Tensor tw_buf, at::Tensor out, at::Tensor cnt);\n"
)
_BF256_EXT = _LvExt(name="cokc_pbf256_l3_b4eeec6d", cpp_sources=[_BF256_CPP], cuda_sources=[_BF256_SRC],
					functions=["bf256_encode_w", "bf256_init", "bf256_o_launch", "bf256_qkv_launch"],
					extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
_W9_EN_O256 = True
_W9_EN_QKV256 = True
def _bf256_prepare(state):
	_BF256_EXT.bf256_init()
	dense = state.get("dense", {})
	wo = dense.get("o")
	if wo is not None and wo.is_cuda and wo.dtype == torch.bfloat16 and wo.dim() == 2 and tuple(wo.shape) == (8192, 1024):
		wto = wo.contiguous().view(128, 64, 16, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)
		state["bf256_o"] = (wto, _BF256_EXT.bf256_encode_w(wto, 64))
	wq = dense.get("qkv_gate")
	if wq is not None and wq.is_cuda and wq.dtype == torch.bfloat16 and wq.dim() == 2 and tuple(wq.shape) == (2304, 8192):
		wtq = wq.contiguous().view(18, 2, 64, 128, 64).permute(0, 3, 1, 2, 4).contiguous().view(-1, 64)
		state["bf256_qkv"] = (wtq, _BF256_EXT.bf256_encode_w(wtq, 128))
		state["bf256_cnt"] = torch.zeros(32, dtype=torch.int32, device=wq.device)
def _bf256_o_mm(x, tokens, state):
	if not (_W9_EN_O256 and 244 <= tokens <= 256 and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()):
		return None
	po = state.get("bf256_o")
	if po is None or tuple(x.shape) != (tokens, 1024) or (x.data_ptr() % 16 != 0):
		return None
	out = torch.empty((tokens, 8192), dtype=torch.bfloat16, device=x.device)
	_BF256_EXT.bf256_o_launch(x, po[1], out, 1)
	return out
def _bf256_qkv_mm(x, tokens, state):
	if tokens == 256:
		lt = _lv_lt_mm(x, "qkv_gate", state)
		if lt is not None:
			return lt
	if not (_W9_EN_QKV256 and 193 <= tokens <= 256 and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()):
		return None
	pq = state.get("bf256_qkv")
	if pq is None or tuple(x.shape) != (tokens, 8192) or (x.data_ptr() % 16 != 0):
		return None
	out = torch.empty((tokens, 2304), dtype=torch.bfloat16, device=x.device)
	_BF256_EXT.bf256_qkv_launch(x, pq[1], out, state["bf256_cnt"])
	return out
def _ok128_ok(x, w, tokens):
	return (103 <= tokens <= 128 and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] == 1024
			and x.is_contiguous() and x.data_ptr() % 16 == 0 and w.dtype == torch.bfloat16 and tuple(w.shape) == (8192, 1024)
			and w.is_contiguous() and w.data_ptr() % 16 == 0)
_BVX_CPP = """void bvx(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor lens, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, double smqk, double rcp_k, double rcp_v, double eps, int64_t B, int64_t L, int64_t G, int64_t bw, int64_t window, int64_t inv_freq_ptr, torch::Tensor ws_acc, torch::Tensor ws_m, torch::Tensor ws_l, torch::Tensor tickets, torch::Tensor out, int64_t dbg);"""
_BVX_ST = {}
_BVX_VS = {}
BVX = True
_BVX_BW = 8
_BVX_BW32 = 9
_BVX_EXT = _LvExt(name="cmuse_bvx_w11_361345d5_p01630f08_kOTMQk_b0_f3km_smBV", cpp_sources=_BVX_CPP, cuda_sources=_BVX_SRC, functions=["bvx"],
				  extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
def _bvx_ext():
	return _BVX_EXT
def _bvx_ok(cfg):
	return (BVX and 2 <= cfg["q_len"] <= 8 and not cfg["window"] and 2 <= cfg["batch"] <= 512 and not cfg["rope_theta"]
			and cfg["page_size"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64)
def _bvx_full(data, cfg):
	B, L = cfg["batch"], cfg["q_len"]
	qkv = data["qkv"].view(B * L, -1)
	dev = qkv.device
	G = _sm_count(dev)
	LG = L * 8
	key = (B, L, G, str(dev))
	s = _BVX_ST.get(key)
	if s is None:
		nrow = (G + B) * 4 * LG
		s = _BVX_ST[key] = {
			"accb": torch.zeros((nrow, 64), dtype=torch.bfloat16, device=dev),
			"m": torch.zeros((nrow,), dtype=torch.float32, device=dev),
			"l": torch.zeros((nrow,), dtype=torch.float32, device=dev),
			"tick": torch.zeros((2 * B,), dtype=torch.int32, device=dev),
		}
	kv_scale = float(cfg["kv_scale"])
	vk = (kv_scale, str(dev))
	vs = _BVX_VS.get(vk)
	if vs is None:
		vs = _BVX_VS[vk] = torch.tensor([kv_scale], dtype=torch.float32, device=dev)
	out = torch.empty((B, L, 16 * 64), dtype=torch.bfloat16, device=dev)
	smqk = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
	bw = _BVX_BW32 if (_BVX_BW32 > 0 and B >= 24) else _BVX_BW
	_bvx_ext().bvx(qkv, data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), data["page_table"], data["seq_lens"],
				   data["cache_loc"], data["k_scale"], vs, smqk, 1.0 / kv_scale, 1.0 / kv_scale, RMS_EPS, B, L, G, bw,
				   0, 0, s["accb"], s["m"], s["l"], s["tick"], out, 1)
	return out
def _full_wst(data, cfg, kn):
	if _bdx1_ok(cfg):
		return _bdx1_full(data, cfg)
	if _bvx_ok(cfg):
		return _bvx_full(data, cfg)
	return _full_fa3(data, cfg)
TUNE_FULL = {"path": None, "S": None, "CTA_TARGET": 512, "BLOCK_N": 128,
			 "num_warps": 4, "num_stages": 3, "bucket_log": 13, "pb": 8192, "fp8": False,
			 "pb_scatter": 1024, "hist": "histo", "scatter_sort": True,
			 "combine_rows": 16, "combine_warps": 4, "combine_stages": 3, "sc": 8,
			 "split_combine_at": 32, "spp": 16,
			 "fused": True, "scatter": "atomic", "det_tile": 1024, "det_warps": 8,
			 "acc16": True, "xqa_tile": 128, "xqa_nsub": None, "xqa_min_b": 2,
			 "wst_s": None, "wst_cfg": 34, "wst_min_b": 2}
TUNE_FULL_BY = {
	(1, 1): {"S": 256, "BLOCK_N": 64, "tail": False,
			 "combine_rows": 8, "combine_warps": 2},
	(1, 16): {"path": "wst", "wst_cfg": 54},
	(1, 32): {"path": "wst", "wst_cfg": 54},
	(8, 1): {"path": "wst", "wst_s": 132},
	(8, 16): {"path": "wst", "wst_cfg": 54},
	(8, 32): {"path": "wst", "wst_cfg": 54},
}
def _full_knobs(L, B):
	c = dict(TUNE_FULL)
	if L == 1 and B >= c["xqa_min_b"] and (L, B) not in TUNE_FULL_BY:
		c["path"] = "wst"
		c["wst_cfg"] = 54
	if L == 8 and B >= c["wst_min_b"] and (L, B) not in TUNE_FULL_BY:
		c["path"] = "wst"
		c["wst_cfg"] = 54
	if 2 <= L <= 7 and (L, B) not in TUNE_FULL_BY:
		c["path"] = "wst"
		c["wst_cfg"] = 54
	c.update(TUNE_FULL_BY.get((L, B), {}))
	return c
def _full_v2(data, cfg):
	B, L = cfg["batch"], cfg["q_len"]
	HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
	group = HQ // HKV
	qkv = data["qkv"].view(B * L, -1)
	device = qkv.device
	kv_scale = cfg["kv_scale"]
	kn = _full_knobs(L, B)
	path = kn["path"] or "stream"
	if path == "fa3":
		return _full_fa3(data, cfg)
	if path == "wst":
		if _wst_ok(cfg):
			return _full_wst(data, cfg, kn)
		return _full_fa3(data, cfg)
	return _full_fa3(data, cfg)
_SVSD_CPP = """#include <vector>
void muse_vx9_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS, int64_t C, int64_t window, double c2, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws_o, int64_t ws_ml, int64_t tickets, int64_t dbg, int64_t stream);
std::vector<int64_t> muse_vx9_occ(int64_t C);
void muse_b1_sdl_launch(int64_t qkv, int64_t seq_lens, int64_t page_table, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t window, double qk_scale, double alpha, double k_rscale, double v_rscale, double v_scale, double eps, int64_t stream);
void muse_fdg_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t out, int64_t B, int64_t NS, double qk_scale, double alpha, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp, int64_t stream, int64_t tick);
std::vector<int64_t> muse_sdf_occ(int64_t NS);
void muse_sdf_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS, int64_t window, double qk_scale, double alpha, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp, int64_t nrows, int64_t use_tma, int64_t tick, int64_t stream);
void muse_vfg_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS, int64_t window, double c2, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp, int64_t stream);
void muse_vfgs_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS, int64_t window, double c2, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp, int64_t stream);
void muse_vfgp_launch(int64_t qkv, int64_t page_table, int64_t pt_stride, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t B, int64_t NS, int64_t window, double c2, double k_rscale, double v_rscale, double v_scale, double eps, int64_t ws, int64_t dbgp, int64_t stream);
std::vector<int64_t> muse_vfg_occ(int64_t NS);
void muse_vp2_launch(int64_t qkv, int64_t page_table, int64_t seq_lens, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t inv_freq, int64_t out, int64_t window, double c2, double k_rscale, double v_rscale, double v_scale, double eps, int64_t dbgp, int64_t stream);"""
_SVSD_EXT = {}
_SVSD_FREQ = {}
_SVSD_WS = {}
SDF_CL = False
SDF_CL6 = True
_SVSD_TICK = {}
_FD2_WS = {}
_FD2_TICK = {}
_FD2_SMS = {}
FDG_RED = 2
def _svsd_ext():
	if "m" not in _SVSD_EXT:
		_lv_pair()
		if "m" in _SVSD_EXT:
			return _SVSD_EXT["m"]
		import os
		if os.environ.get("TORCH_CUDA_ARCH_LIST") != "9.0a":
			os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
		from torch.utils.cpp_extension import load_inline
		_SVSD_EXT["m"] = load_inline(
			name="cmuse_svsd_w12_9c7f0e9c_p01630f08_pb95f79d8_x989dc9831_p64033b83_gu4c_lF_b0v_f3km_cvVK_smVP", cpp_sources=_SVSD_CPP, cuda_sources=_SVSD_SRC,
			functions=['muse_vx9_launch', 'muse_vx9_occ', 'muse_b1_sdl_launch', 'muse_fdg_launch', 'muse_sdf_launch', 'muse_sdf_occ', 'muse_vfg_launch', 'muse_vfgs_launch', 'muse_vfgp_launch', 'muse_vfg_occ', 'muse_vp2_launch'],
			extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
							   "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
							   "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"],
			verbose=False)
	return _SVSD_EXT["m"]
def _b1_sdl_ok(cfg):
	return (cfg["window"] > 0 and cfg["window"] <= 2048 and cfg["q_len"] == 1 and cfg["batch"] == 1
			and cfg["page_size"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
			and cfg["head_dim"] == 64 and bool(cfg["rope_theta"]))
def _b1_sdl(data, cfg):
	qkv = data["qkv"]
	device = qkv.device
	mod = _svsd_ext()
	out = torch.empty((1, 1, 16 * 64), dtype=torch.bfloat16, device=device)
	fkey = (float(cfg["rope_theta"]), str(device))
	if fkey not in _SVSD_FREQ:
		_SVSD_FREQ[fkey] = (1.0 / (cfg["rope_theta"] ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
	kvs = float(cfg["kv_scale"])
	alpha = float(cfg["sm_scale"]) * kvs * LOG2E
	mod.muse_b1_sdl_launch(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["page_table"].data_ptr(),
						   data["cache_loc"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
						   _SVSD_FREQ[fkey].data_ptr(), out.data_ptr(), int(cfg["window"]),
						   float(cfg["qk_scale_factor"]), alpha, 1.0 / kvs, 1.0 / kvs, kvs, RMS_EPS,
						   torch.cuda.current_stream().cuda_stream)
	return out
def _fd2_ok(cfg):
	return (cfg["window"] == 0 and cfg["q_len"] == 1 and cfg["batch"] == 1 and cfg["page_size"] == 1
			and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64)
def _sdf_ok(cfg):
	return (cfg["window"] > 0 and cfg["window"] <= 2048 and cfg["q_len"] == 1 and cfg["batch"] >= 2
			and cfg["page_size"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
			and cfg["head_dim"] == 64 and bool(cfg["rope_theta"]))
def _sdf_sliding(data, cfg):
	B = cfg["batch"]
	qkv = data["qkv"]
	device = qkv.device
	mod = _svsd_ext()
	dkey = str(device)
	if dkey not in _FD2_SMS:
		_FD2_SMS[dkey] = torch.cuda.get_device_properties(device).multi_processor_count
	ns = max(1, _FD2_SMS[dkey] // B)
	if SDF_CL6 and 12 <= B <= 16:
		ns = 6
	out = torch.empty((B, 1, 16 * 64), dtype=torch.bfloat16, device=device)
	fkey = (float(cfg["rope_theta"]), dkey)
	if fkey not in _SVSD_FREQ:
		_SVSD_FREQ[fkey] = (1.0 / (cfg["rope_theta"] ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
	wkey = ("sdf", B, ns, dkey)
	if wkey not in _SVSD_WS:
		_SVSD_WS[wkey] = torch.zeros((B * ns * 16 * 72,), dtype=torch.float32, device=device)
		_SVSD_TICK[wkey] = torch.zeros((B,), dtype=torch.int32, device=device)
	pt = data["page_table"]
	kvs = float(cfg["kv_scale"])
	alpha = float(cfg["sm_scale"]) * kvs * LOG2E
	use = 0
	if (SDF_CL and ns in (4, 8)) or (SDF_CL6 and ns == 6):
		okey = ("sdfocc", ns, dkey)
		if okey not in _SVSD_WS:
			_SVSD_WS[okey] = int(mod.muse_sdf_occ(ns)[0])
		if _SVSD_WS[okey] >= B:
			use = 2
	mod.muse_sdf_launch(qkv.data_ptr(), pt.data_ptr(), pt.stride(0), data["seq_lens"].data_ptr(),
						data["cache_loc"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
						_SVSD_FREQ[fkey].data_ptr(), out.data_ptr(), B, ns, int(cfg["window"]),
						float(cfg["qk_scale_factor"]), alpha, 1.0 / kvs, 1.0 / kvs, kvs, RMS_EPS,
						_SVSD_WS[wkey].data_ptr(), 0, data["k_cache"].shape[0] * data["k_cache"].shape[1], use,
						_SVSD_TICK[wkey].data_ptr(), torch.cuda.current_stream().cuda_stream)
	return out
def _fd2_full(data, cfg):
	B = cfg["batch"]
	qkv = data["qkv"]
	device = qkv.device
	mod = _svsd_ext()
	dkey = str(device)
	if dkey not in _FD2_SMS:
		_FD2_SMS[dkey] = torch.cuda.get_device_properties(device).multi_processor_count
	ns = max(1, _FD2_SMS[dkey] // B)
	out = torch.empty((B, 1, 16 * 64), dtype=torch.bfloat16, device=device)
	rkey = ("fdgred", B, ns, dkey)
	if rkey not in _FD2_WS:
		_FD2_WS[rkey] = torch.zeros((B * 2 * FDG_RED * 16 * 68 + B * ns * 16 * 68 + B * ns,), dtype=torch.float32, device=device)
		_FD2_TICK[rkey] = torch.zeros((4 * B,), dtype=torch.int32, device=device)
	wsp = _FD2_WS[rkey].data_ptr()
	tick = _FD2_TICK[rkey].data_ptr()
	pt = data["page_table"]
	kvs = float(cfg["kv_scale"])
	alpha = float(cfg["sm_scale"]) * kvs * LOG2E
	mod.muse_fdg_launch(qkv.data_ptr(), pt.data_ptr(), pt.stride(0), data["seq_lens"].data_ptr(),
						data["cache_loc"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
						out.data_ptr(), B, ns, float(cfg["qk_scale_factor"]), alpha, 1.0 / kvs, 1.0 / kvs, kvs,
						RMS_EPS, wsp, 0, torch.cuda.current_stream().cuda_stream, tick)
	return out
_VFG_WS = {}
VFG_SCL = True
VFG_SLIDE_B1 = True
def _vfg_ok(cfg):
	if not (cfg["q_len"] == 8 and cfg["page_size"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
			and cfg["head_dim"] == 64):
		return False
	if cfg["window"] == 0:
		return cfg["batch"] == 1
	return (VFG_SLIDE_B1 or cfg["batch"] >= 2) and cfg["window"] <= 2048 and bool(cfg["rope_theta"])
def _vph_ok(cfg):
	return (cfg["q_len"] == 8 and cfg["batch"] == 1 and cfg["page_size"] == 1 and cfg["num_q_heads"] == 16
			and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64 and 0 < cfg["window"] <= 2048
			and bool(cfg["rope_theta"]))
def _vph(data, cfg):
	qkv = data["qkv"]
	device = qkv.device
	mod = _svsd_ext()
	dkey = str(device)
	out = torch.empty((1, 8, 16 * 64), dtype=torch.bfloat16, device=device)
	fkey = (float(cfg["rope_theta"]), dkey)
	if fkey not in _SVSD_FREQ:
		_SVSD_FREQ[fkey] = (1.0 / (cfg["rope_theta"] ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
	kvs = float(cfg["kv_scale"])
	c2 = float(cfg["qk_scale_factor"]) * float(cfg["sm_scale"]) * kvs * LOG2E
	mod.muse_vp2_launch(qkv.data_ptr(), data["page_table"].data_ptr(), data["seq_lens"].data_ptr(),
						data["cache_loc"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
						_SVSD_FREQ[fkey].data_ptr(), out.data_ptr(), int(cfg["window"]), c2, 1.0 / kvs, 1.0 / kvs, kvs,
						RMS_EPS, 0, torch.cuda.current_stream().cuda_stream)
	return out
_VX9_R16 = True
_VX9_R32 = False
_VX9_WS = {}
def _vx9m(data, cfg):
	B = cfg["batch"]
	NS, C = (4, 2) if B >= 27 else (6, 6)
	qkv = data["qkv"]
	device = qkv.device
	mod = _svsd_ext()
	dkey = str(device)
	fkey = (float(cfg["rope_theta"]), dkey)
	if fkey not in _SVSD_FREQ:
		_SVSD_FREQ[fkey] = (1.0 / (cfg["rope_theta"] ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
	wkey = (B, C, dkey)
	if wkey not in _VX9_WS:
		_VX9_WS[wkey] = (torch.empty((B * 2 * 128 * 64,), dtype=torch.bfloat16, device=device),
						 torch.empty((B * 2 * 128 * 2,), dtype=torch.float32, device=device),
						 torch.zeros((B * C * 3,), dtype=torch.int32, device=device))
	ws_o, ws_ml, tick = _VX9_WS[wkey]
	pt = data["page_table"]
	kvs = float(cfg["kv_scale"])
	c2 = float(cfg["qk_scale_factor"]) * float(cfg["sm_scale"]) * kvs * LOG2E
	out = torch.empty((B, 8, 16 * 64), dtype=torch.bfloat16, device=device)
	mod.muse_vx9_launch(qkv.data_ptr(), pt.data_ptr(), pt.stride(0), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
						data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), _SVSD_FREQ[fkey].data_ptr(), out.data_ptr(), B, NS, C,
						int(cfg["window"]), c2, 1.0 / kvs, 1.0 / kvs, kvs, RMS_EPS, ws_o.data_ptr(), ws_ml.data_ptr(), tick.data_ptr(),
						0, torch.cuda.current_stream().cuda_stream)
	return out
def _vfg(data, cfg, pdl=False):
	B = cfg["batch"]
	if cfg["window"] and ((_VX9_R32 and 27 <= B <= 32) or (_VX9_R16 and 12 <= B <= 16)):
		return _vx9m(data, cfg)
	qkv = data["qkv"]
	device = qkv.device
	mod = _svsd_ext()
	dkey = str(device)
	if dkey not in _FD2_SMS:
		_FD2_SMS[dkey] = torch.cuda.get_device_properties(device).multi_processor_count
	ns = 16 if (B == 1 and cfg["window"]) else max(1, _FD2_SMS[dkey] // B)
	scl = VFG_SCL and cfg["window"] and 12 <= B <= 16 and cfg["window"] + 8 <= 3 * 128 * 6
	if scl:
		okey = ("vfgocc", 6, dkey)
		if okey not in _VFG_WS:
			_VFG_WS[okey] = int(mod.muse_vfg_occ(6)[0])
		scl = _VFG_WS[okey] >= B
	if scl:
		ns = 6
	out = torch.empty((B, 8, 16 * 64), dtype=torch.bfloat16, device=device)
	window = int(cfg["window"])
	freq = 0
	if window:
		fkey = (float(cfg["rope_theta"]), dkey)
		if fkey not in _SVSD_FREQ:
			_SVSD_FREQ[fkey] = (1.0 / (cfg["rope_theta"] ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
		freq = _SVSD_FREQ[fkey].data_ptr()
	wkey = (B, ns, dkey)
	if wkey not in _VFG_WS:
		_VFG_WS[wkey] = torch.empty((B * ns * 128 * 72,), dtype=torch.float32, device=device)
	pt = data["page_table"]
	kvs = float(cfg["kv_scale"])
	c2 = float(cfg["qk_scale_factor"]) * float(cfg["sm_scale"]) * kvs * LOG2E
	(mod.muse_vfgs_launch if scl else (mod.muse_vfgp_launch if pdl else mod.muse_vfg_launch))(qkv.data_ptr(), pt.data_ptr(), pt.stride(0), data["seq_lens"].data_ptr(),
						data["cache_loc"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), freq,
						out.data_ptr(), B, ns, window, c2, 1.0 / kvs, 1.0 / kvs, kvs, RMS_EPS,
						_VFG_WS[wkey].data_ptr(), (1 if (window and B >= 31 and not scl and not pdl) else 0), torch.cuda.current_stream().cuda_stream)
	return out
def _gemm(x, w):
	return _bf16_gemm_dispatch_impl(x, w, None)
def _param(w):
	return nn.Parameter(w.contiguous(), requires_grad=False)
def _norm(cls, w, size, eps, **kw):
	norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
	if w is not None:
		norm.weight = _param(w)
		norm.precompute_effective_weight()
	return norm
def _residual(w):
	gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
	gate.gate = _param(w)
	gate.precompute_coefficients()
	return gate
def _marlin_bank(weights):
	device = weights["w13"].device
	layer = types.SimpleNamespace(
		quant_config=types.SimpleNamespace(group_size=16),
		moe_runner_config=types.SimpleNamespace(is_gated=True),
		intermediate_size_per_partition=weights["w13"].shape[1] // 2,
		params_dtype=torch.bfloat16,
		w13_weight=weights["w13"].contiguous(),
		w2_weight=weights["w2"].contiguous(),
		w13_weight_scale=weights["w13_sf"].contiguous(),
		w2_weight_scale=weights["w2_sf"].contiguous(),
		w13_weight_scale_2=weights["w13_gs"].contiguous(),
		w2_weight_scale_2=weights["w2_gs"].contiguous(),
	)
	prepare_moe_nvfp4_layer_for_marlin(layer)
	return {
		"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
		"w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
		"size_n": layer.intermediate_size_per_partition,
		"workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
	}
def _inv_freq_for(state, theta, dim, device):
	key = (float(theta), int(dim))
	t = state["rope_cache"].get(key)
	if t is None:
		t = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
		state["rope_cache"][key] = t.contiguous()
		t = state["rope_cache"][key]
	return t
NKC = 64
_EM2 = ((9, 25), (6, 22), (0, 16), (3, 19))
_SG2 = ((15, 31), (12, 28), (13, 29), (14, 30))
def rd_pack_codes(w_u8, MT, dq=2):
	E, R, KB = w_u8.shape
	assert KB == 2048 and R % (16 * MT) == 0
	TGS = R // (16 * MT)
	out = torch.empty((E, TGS, NKC, MT, 32, 16), dtype=torch.uint8, device=w_u8.device)
	for e in range(E):
		w = w_u8[e]
		nib = torch.stack((w & 0xF, w >> 4), dim=-1).view(R, 4096)
		v = nib.view(TGS, MT, 2, 8, NKC, 4, 2, 4, 2)
		if dq == 2:
			v = v.permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(TGS, NKC, MT, 32, 4, 4, 2).to(torch.int32)
			u = torch.zeros((TGS, NKC, MT, 32, 4), dtype=torch.int32, device=w_u8.device)
			for r in range(4):
				for l in range(2):
					n = v[..., r, l]
					u |= (n & 7) << _EM2[r][l]
					u |= ((n >> 3) & 1) << _SG2[r][l]
			out[e] = u.view(torch.uint8).view(TGS, NKC, MT, 32, 16)
		else:
			v = v.permute(0, 4, 1, 3, 7, 5, 8, 2, 6).reshape(TGS, NKC, MT, 32, 4, 4, 2)
			out[e] = (v[..., 0] | (v[..., 1] << 4)).reshape(TGS, NKC, MT, 32, 16)
	return out
def rd_pack_sf(sf_u8, MT):
	E, R, KG = sf_u8.shape
	assert KG == 256
	TGS = R // (16 * MT)
	v = sf_u8.view(E, TGS, MT, 2, 8, 32, 2, 4)
	return v.permute(0, 1, 5, 2, 4, 6, 7, 3).contiguous()
_B3 = (((6, 7, 8, 15), (22, 23, 24, 31)),
	   ((28, 29, 30, 5), (12, 13, 14, 21)),
	   ((25, 26, 27, 2), (9, 10, 11, 18)),
	   ((4, 0, 1, 3), (20, 16, 17, 19)))
def _bitpack(v, dq):
	u = torch.zeros(v.shape[:-2], dtype=torch.int32, device=v.device)
	for r in range(4):
		for l in range(2):
			n = v[..., r, l]
			if dq == 3:
				for i, pos in enumerate(_B3[r][l]):
					u |= ((n >> i) & 1) << pos
			else:
				u |= (n & 7) << _EM2[r][l]
				u |= ((n >> 3) & 1) << _SG2[r][l]
	return u
def rd_pack_codes_k(w_u8, MT, dq=3):
	E, R, KB = w_u8.shape
	assert KB == 2048 and R % (16 * MT) == 0
	TGS = R // (16 * MT)
	out = torch.empty((E, TGS, NKC, MT, 32, 16), dtype=torch.uint8, device=w_u8.device)
	for e in range(E):
		w = w_u8[e]
		nib = torch.stack((w & 0xF, w >> 4), dim=-1).view(R, 4096)
		v = nib.view(TGS, MT, 2, 8, NKC, 4, 4, 2, 2)
		v = v.permute(0, 4, 1, 3, 5, 6, 7, 2, 8).reshape(TGS, NKC, MT, 32, 4, 4, 2).to(torch.int32)
		out[e] = _bitpack(v, dq).view(torch.uint8).view(TGS, NKC, MT, 32, 16)
	return out
def _e5m3(sf_u8):
	s = sf_u8.view(torch.float8_e4m3fn).float()
	m, ex = torch.frexp(s)
	f = ((m * 2 - 1) * 8).round().to(torch.int32)
	return ((ex.to(torch.int32) + 21) << 3) | f
E_Q6 = True
E_QGS = 3
def rd_pack_sf_q6(sf_u8, gs=E_QGS):
	E, R, KG = sf_u8.shape
	assert KG == 256 and R % 16 == 0
	TGS = R // 16
	cd = _e5m3(sf_u8.view(E, TGS, 1, 2, 8, 32, 2, 4).permute(0, 1, 5, 2, 4, 7, 6, 3).contiguous())
	if bool((cd < 192).any()) or bool((cd > 255).any()):
		return None
	f = (cd & 63).to(torch.int64).reshape(E, TGS, 8, 4, 32, 2, 2).permute(0, 1, 2, 4, 3, 5, 6).reshape(E, TGS, 8, 32, 8, 2)
	z = f[..., 6, :] | (f[..., 7, :] << 6)
	X = []
	for j in range(3):
		hw = (f[..., 2 * j, :] << 4) | (f[..., 2 * j + 1, :] << 10) | ((z >> (4 * j)) & 15)
		X.append(hw[..., 0] | (hw[..., 1] << 16))
	if gs == 4:
		X.append(torch.zeros_like(X[0]))
	X = torch.stack(X, dim=3)
	return torch.where(X >= 2 ** 31, X - 2 ** 32, X).to(torch.int32).contiguous()
def rd_pack_sf_k(sf_u8, MT, dq=3):
	E, R, KG = sf_u8.shape
	assert KG == 256
	TGS = R // (16 * MT)
	v = sf_u8.view(E, TGS, MT, 2, 8, 32, 2, 4)
	v = v.permute(0, 1, 5, 2, 4, 7, 6, 3).contiguous()
	if dq != 3:
		return v.view(E, TGS, 32, MT, 32, 4)
	cd = _e5m3(v)
	a = (cd[..., 0, 0] << 4) | (cd[..., 0, 1] << 20)
	b = (cd[..., 1, 0] << 4) | (cd[..., 1, 1] << 20)
	b = ((b >> 8) & 0x00FFFFFF) | (b << 24)
	return (a | b).view(E, TGS, 32, MT, 32)
from string import Template
_MOELO_B0 = r'''		const bool hot = hot_min > 0 && ce >= hot_min;
		const int np = hot ? 0 : (ce + tpp - 1) / tpp;
		int wsum = 0;
		for (int p = 0; p < np; p++) {
			const int nt = (min(tpp, ce - p * tpp) + 7) >> 3;
			wsum += (cwp >> ((nt <= 1) ? 0 : (nt == 2) ? 10 : 20)) & 1023;
		}
		int cs = ce, ns = np, ws = wsum, hs = hot ? 1 : 0;
#pragma unroll
		for (int o = 1; o < 32; o <<= 1) {
			const int a1 = __shfl_up_sync(0xffffffffu, cs, o);
			const int a2 = __shfl_up_sync(0xffffffffu, ns, o);
			const int a3 = __shfl_up_sync(0xffffffffu, ws, o);
			const int a4 = __shfl_up_sync(0xffffffffu, hs, o);
			if (tid >= o) { cs += a1; ns += a2; ws += a3; hs += a4; }
		}
		off[ee] = cs - ce;
		if (hot) {
			sm[META_N + 1 + (hs - 1)] = ls + ee;
			sm[META_N + 1 + HMAX + (hs - 1)] = ce;
			sm[META_N + 1 + 2 * HMAX + (hs - 1)] = cs - ce;
		}
		const int nh = __shfl_sync(0xffffffffu, hs, 31);
		if (tid == 0) sm[META_N] = nh;
		int a = ns - np, wrun = ws - wsum;
		for (int p = 0; p < np && a < ACTMAX; p++, a++) {
			const int cp_ = min(tpp, ce - p * tpp);
			const int ntp = (cp_ + 7) >> 3;
			const int w = (cwp >> ((ntp <= 1) ? 0 : (ntp == 2) ? 10 : 20)) & 1023;
			sm[1 + a] = ls + ee;
			sm[1 + ACTMAX + a] = cp_;
			sm[1 + 2 * ACTMAX + a] = cs - ce + p * tpp;
			sm[1 + 3 * ACTMAX + a] = w;
			sm[1 + 4 * ACTMAX + a] = wrun;
			wrun += w;
		}
		const int na = min(__shfl_sync(0xffffffffu, ns, 31), ACTMAX);
		const int wt = __shfl_sync(0xffffffffu, ws, 31);
		if (tid == 0) { sm[0] = na; sm[1 + 4 * ACTMAX + na] = wt; }
	}
	__syncthreads();
'''
_MOELO_B1 = r'''					 reinterpret_cast<const uint4*>(sfs.data_ptr()), (const float*)gs.data_ptr<float>(),
					 (const float*)pw.data_ptr<float>(), (const int*)ids.data_ptr<int>(), meta.data_ptr<int>(),
					 sor.data_ptr<int>(), ssq.data_ptr<float>(),
					 reinterpret_cast<unsigned long long*>(flag.data_ptr<int64_t>()),
					 reinterpret_cast<const __half*>(bsrc.data_ptr()), reinterpret_cast<__half*>(dst.data_ptr()),
					 part.data_ptr<float>(), tcnt.data_ptr<int>(), mk_mul(BF), cwp,
'''
_MOELO_B2 = r'''#endif
	}
	static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
'''
_MOELO_B3 = r'''		const unsigned ic = (unsigned)cw[lo] * (NKC / PD);
		const unsigned w = ((unsigned)(x - (long long)cpw[lo] * GPE) + ic / 2) / ic;
		return lo * TG + (int)min(w, (unsigned)TG);
	};
	auto cost_of_item = [&](int it) -> long long {
		if (it >= n_act * TG) return C;
		const int a = it / TG;
		return (long long)cpw[a] * GPE + (long long)(it % TG) * cw[a] * (NKC / PD);
	};
	const int pool_p = POOL ? item_of_cost(C * (1000 - POOL) / 1000) : n_act * TG;
	const long long CS = POOL ? cost_of_item(pool_p) : C;
	auto cut = [&](int bb) -> long long {
		return (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)bb, (double)grid));
	};
'''
_MOELO_B4 = r'''#pragma unroll
  for (int j = 0; j < 4; ++j) {
   const uint32_t la = j < 2 ? (j == 0 ? buf[0].x : buf[0].z) : (j == 2 ? buf[1].x : buf[1].z);
   const uint32_t lb = j < 2 ? (j == 0 ? buf[0].y : buf[0].w) : (j == 2 ? buf[1].y : buf[1].w);
   const uint32_t xx = j == 0 ? buf[2].x : j == 1 ? buf[2].y : j == 2 ? buf[2].z : buf[2].w;
   g12_dec(la, lb, xx, km, kc, A[u][j][0], A[u][j][1], A[u][j][2], A[u][j][3]);
  }
 }
#pragma unroll
 for (int u = 0; u < U; ++u) {
#pragma unroll
  for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(A[u][j][0]), "+r"(A[u][j][1]), "+r"(A[u][j][2]), "+r"(A[u][j][3]));
 }
'''
_MOELO_B5 = r'''  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  if (dly > 0) {
   unsigned long long t0_, t_;
   asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0_));
   do { __nanosleep(64); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); } while (t_ - t0_ < (unsigned long long)dly);
  }
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
'''
_MOELO_B6 = r''' {
  unsigned ready = 0;
  while (!ready) {
   asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.b32 %0, 1, 0, p;\n\t}"
                : "=r"(ready) : "r"(bar) : "memory");
  }
 }
'''
_MOELO_B7 = r'''		int lo = 0, hi = n_act - 1;
		while (lo < hi) {
			const int mid = (lo + hi + 1) >> 1;
			if ((long long)cpw[mid] * GPE <= x) lo = mid; else hi = mid - 1;
		}
'''
_MOELO_B8 = r'''#pragma unroll
 for (int j = 0; j < Esc2<MAXP, MT, NTHR>::PP; ++j) {
  const int pid = threadIdx.x + j * NTHR, e = pid / MT, tk = pid % MT;
  if (e < MAXP) {
   const unsigned xh16 = (pch.en[j].x & 1) ? (pch.xr[j] >> 16) : (pch.xr[j] & 0xFFFFu);
   s_c[e * MT + tk] = (__int_as_float(pch.en[j].y) - vdec) * __int_as_float(xh16 << 16);
  }
 }
 __syncthreads();
'''
_MOELO_B9 = r'''      reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()),
      (float)vdec, (float)oscale, nc, (int)m, (int)n, (int)ldy, 0x87878787u, 0x38383838u,
      (const __nv_bfloat16*)nullptr, (float*)nullptr);
'''
_MOELO_B11 = r''' __syncthreads();
 asm volatile("griddepcontrol.launch_dependents;");
#pragma unroll
 for (int j = 0; j < Esc2<MAXP, MT, NTHR>::PP; ++j) {
  const int pid = threadIdx.x + j * NTHR, e = pid / MT;
  if (e < MAXP && pid % MT == 0) s_row[e] = (int)((unsigned)pch.en[j].x >> 16);
 }
 __syncthreads();
 unsigned emask = 0u;
'''
_CUDA_SRC_T0 = Template(r'''${V0}																				int& seq, WgsPend& pd) {
	const int tid = threadIdx.x, lane = tid & 31;
	const int warp = WARP_IDX(tid);
	const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
	constexpr int UBL = PB ? 4 : 5;
	const uint32_t k16c = 16u + p.zero;
	const uint32_t mc3 = 0x1084u + p.zero;
#if OKC_SC6
	const uint32_t c6 = 0x60006000u + p.zero;
#endif
	const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
${V1}	constexpr int FCI = (GS == 4 && OKC_WGSFCI > 1) ? 1 : OKC_WGSFCI;
	uint32_t af[2][GS][4];
	int prev = -1;
${V2}	const unsigned char* pc0 = ring + wg * WGS_PIECE;
	auto stage = [&](auto first) {
		constexpr bool FIRST = decltype(first)::value;
${V3}${V15}${V4}#pragma unroll
		for (int lg = 0; lg < 4; ++lg) {
			const uint4 cwg = cwn;
${V5}			if (lg < 3) {
${V20}			} else if (lane == 0) {
${V6}			}
#pragma unroll
			for (int h = 0; h < 4 / GS; ++h) {
				const int ci = lg * (4 / GS) + h;
#pragma unroll
				for (int jj = 0; jj < GS; ++jj) {
					const int js = h * GS + jj;
					const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
					uint32_t r0, r1, r2, r3;
					dq4m(q, mc3, r0, r1, r2, r3);
#if OKC_SC6
					const uint32_t sgp = sq6[js];
#else
					const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
					const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
#endif
					af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
					af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
				}
				wg_fence();
#pragma unroll
				for (int jj = 0; jj < GS; ++jj) {
					if (FIRST && ci == 0 && jj == 0)
${V7}					else
${V8}				}
				wg_commit();
${V21}${V17}${V9}#if !L2NOFLUSH
				if (FIRST && ci == FCI && pd.kind) wgs_flush<PB>(p, S, pd);
#endif
			}
		}
${V10}	};
	stage(std::true_type{});
#pragma unroll 1
	for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
	wg_wait<0>();
${V18}	if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
	if (slot >= 0) {
		if (s0 != 0) {
			float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
${V11}#pragma unroll
			for (int nt = 0; nt < NTT; ++nt)
${V12}										 "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
			asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
			if (wp == 0) l2_post_w(&S.wglast[wg], L2EV_FLAG | (PB << 28) | (slot * 4 + wg + 1));
			return;
		}
#pragma unroll 1
		for (int k = (int)blockIdx.x + 1; k <= slot; ++k) {
#pragma unroll 1
			for (int nt0 = 0; nt0 < NTT; nt0 += 4) {
				const int nb = (NTT - nt0) < 4 ? (NTT - nt0) : 4;
				const int pq = L2WQ(seq);
				const int pws = (WGS_NS == 4) ? (pq & 3) : (pq % WGS_NS);
				const uint32_t ppar = (WGS_NS == 4) ? (((uint32_t)pq >> 2) & 1u) : ((uint32_t)(pq / WGS_NS) & 1u);
				wgs_wait(S.bars + BW_F + pws, ppar, 6000000 + pq);
				const int pxs = (WGS_NX == 4) ? (pq & 3) : (WGS_NX == 2) ? (pq & 1) : (pq % WGS_NX);
				wgs_wait(S.bars + BX_F + pxs, (WGS_NX == 4) ? (((uint32_t)pq >> 2) & 1u) : (WGS_NX == 2) ? (((uint32_t)pq >> 1) & 1u)
																										 : ((uint32_t)(pq / WGS_NX) & 1u), 6500000 + pq);
				const float* sp4 = reinterpret_cast<const float*>(ring + pws * UNIT_BYTES + wg * nb * 2048) + wt * 4;
#pragma unroll
				for (int nt = 0; nt < NTT; ++nt) {
					if (nt >= nt0 && nt < nt0 + nb) {
						const float4 v = *reinterpret_cast<const float4*>(sp4 + (nt - nt0) * 512);
						d[nt][0] += v.x; d[nt][1] += v.y; d[nt][2] += v.z; d[nt][3] += v.w;
					}
				}
				{
					float* zb = wgs_fix(p, PB) + (size_t)(k * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
					for (int nt = 0; nt < NTT; ++nt)
${V13}				}
				__syncwarp();
				if (lane == 0) mbar_arrive1(S.bars + BW_E + pws);
				if (lane == 0) mbar_arrive1(S.bars + BX_E + pxs);
				seq += L2PSTEP;
			}
		}
	}
#if LF_DTON
	if constexpr (LFD) {
		const int jd = u >> UBL, r16d = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
		for (int nt = 0; nt < NTT; ++nt) lf_epi_add(p, S, jd, r16d, nt, d[nt]);
		return;
	}
#endif
	const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
	for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
	if (!PB) {
		asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
		if (wp == 0) l2_post_w(&S.wglast[wg], 1 + j * 16 + ((u & ((1 << UBL) - 1)) >> 1));
	}
}''')
CUDA_SRC = "".join([
r'''#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_WGSPAIR 0
#if defined(OKC_WGSPDLFIN) && OKC_WGSPDLFIN && !(defined(OKC_FINTRIG) && OKC_FINTRIG)
#define OKC_HOT 1
#else
#define OKC_HOT 0
#endif
#define OKC_HOTGS 1
#define OKC_HOTMAX 88
#define OKC_WGSHA 258, 284, 310, 336, 363, 389, 414, 440
#define OKC_WGSHB 217, 239, 261, 282, 305, 326, 348, 371
#define OKC_F2 1
#define F2_ON (OKC_F2 && OKC_WGS)
#define F2_TAB ((OKC_F2 == 1 || OKC_F2 == 2 || OKC_F2 == 4) && OKC_WGS)
#define F2_NOGATH (OKC_F2 == 4 && OKC_WGS)
#define F2_EARLY (OKC_F2 == 2 && OKC_WGS)
#define F2_JOB_W 4
#define F2_ENT_W 92
#define F2_POS_W 1628
#define OKC_F2NPRE 3
#define OKC_USE_TMA 1
#define OKC_WGSFINSS 1
#define OKC_WGSDESC0 1
#define OKC_WGSSC2 1
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define FAST1_ARCH 1
#else
#define FAST1_ARCH 0
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#define OKC_DYN 1
#define OKC_DYNK 4
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#define OKC_TINY 0
#define OKC_EARLYN 1
#define OKC_BIGM 64
#define OKC_XPF 0
#define OKC_FATSTATIC 1
#define OKC_WS 0
#define OKC_WGSX 0
#define OKC_L2P2A 1
#define OKC_L2P2B 1
#define OKC_L2P2C 1
#define L2HELPER (OKC_L2PST2 && (OKC_L2P2A || OKC_L2P2B || OKC_L2P2C))
#define L2NOFLUSH (OKC_L2PST2 && OKC_L2P2A && OKC_L2P2C)
#define L2WQ(s) (s)
#define L2PSTEP 1
#define OKC_TBTRIG 0
#define OKC_TBYT 0
#define OKC_LFTRIG 2
#define OKC_LFGATH 0
#define OKC_LFDT 8
#define OKC_LFDTF 100
#define OKC_LFDTM 64
#if defined(OKC_FINTRIG) && OKC_FINTRIG
#define LF_DTON 0
#else
#define LF_DTON (OKC_LFDT != 0)
#endif
#define OKC_TBABX 0
#if OKC_TBTRIG && EARLYFIN_ON
#error "[tb-build] OKC_TBTRIG replaces EARLYFIN's trigger: build it with OKC_EARLYFIN 0"
#endif
#define TB_YROW(q) (OKC_TBYT ? (int)S.ent[(q)] : (q))
#define L2EV_FLAG (1 << 29)
#define L2EV_EXIT 0x7FFFFFFF
#define L2OI_PENDING (-2)
#define SILU_DIV(a, b) __fdividef((a), (b))
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#define OKC_NOLOAD 0
#ifndef OKC_SC6
#define OKC_SC6 0
#endif
namespace okc {
__device__ __forceinline__ void dp_red_f32(float* a, float v) {
	asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" ::"l"(__cvta_generic_to_global(a)), "f"(v) : "memory");
}
__device__ __forceinline__ void dp_red_s32(int* a, int v) {
	asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(__cvta_generic_to_global(a)), "r"(v) : "memory");
}
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
	asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
	asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
constexpr int NTL = NT + (OKC_WGS ? (OKC_WGS_SETREG ? 128 : 64) : OKC_WS ? 32 : 0);
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("barrier.sync 2, %0;\n" ::"n"(NT + 64 - (F2_EARLY ? 32 : 0)) : "memory")
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
constexpr int FT_T = OKC_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
	const uint4* wA; const uint4* sA; const float* gsA;
	const uint4* wB; const uint4* sB; const float* gsB;
	const uint32_t* lut; const __nv_bfloat16* normw;
	const unsigned char* wAf; const unsigned char* wBf;
	const unsigned char* wAu; const unsigned char* wBu;
	const unsigned char* wAn; const unsigned char* wBn;
	const unsigned char* wAs; const unsigned char* wBs;
	__nv_bfloat16* xA; __nv_bfloat16* xB;
	int* xready;
	int* doneAs;
	short* gpos;
	uint32_t zero;
	const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
	int M, lo, nloc;
	int* ctr;
	int* doneA;
	__nv_bfloat16* inter;
	float* ybuf;
	float* ss;
	float* ss1;
	__nv_bfloat16* out;
	unsigned long long* dbg;
	const __nv_bfloat16* prew;
	const int* rtab;
};
struct Smem {
	uint32_t lut[256];
	float red[1][1][1][RED_W];
	uint64_t bars[24];
	int wglast[4];
	int l2oi[2];
	int l2pause;
	int wcp[JMAX + 1];
	int wcpB[JMAX + 1];
	int jrow[JMAX + 1];
	uint32_t wtot;
	uint32_t wtotB;
	int wgr[4];
	int seq, fseq, preissued, preissuedB;
	int fcnt[32];
	void* xbuf_ptr;
	int cnt[64], off[64];
	int wc[NW][32];
	int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
	int njF, njS, unit;
	int gen;
	float* ssp;
	int uslot[8];
	int dync[JMAX];
	int unit_next, unit_next2;
	signed char eid[EMAX];
	short ent[EMAX];
	short pos[EMAX];
};
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
	const int p = a * c;
	int q = __float2int_rz((float)p * rG);
	if (q * G > p) --q;
	else if ((q + 1) * G <= p) ++q;
	return q;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
	__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
	return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
	__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
	return *reinterpret_cast<uint32_t*>(&r);
}
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ int ld_acquire(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
	return v;
}
__device__ __forceinline__ void dq4m(uint32_t q, uint32_t mc, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	constexpr uint32_t M = 0x81C081C0u;
	r0 = q & M;
	r1 = __funnelshift_l(q, q, 10) & M;
	r2 = __funnelshift_l(q, q, 13) & M;
	r3 = ((q & 0x001B001Bu) * mc) & M;
}
#define sc6m(v) (((v) & 0x03F003F0u) | c6)
#define SC6_LD(slot) const uint32_t s6w = *reinterpret_cast<const uint32_t*>(pc + 8192 + (wp * 32 + lane) * 4), \
 s6h = *reinterpret_cast<const unsigned short*>(pc + 8704 + (wp * 32 + lane) * 2); \
 const uint32_t s6g = __byte_perm(s6h, s6w, 0x6140u), sq6[4] = {sc6m(s6w), sc6m(s6w >> 6), sc6m(s6g << 4), sc6m(s6g >> 2)};
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
	const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
	const int E = p.M * 8;
	const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
	const int i0 = warp * CH, i1 = min(E, i0 + CH);
	if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
	{
		constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
		int4 ev[LPT];
		const int E4 = E >> 2;
#pragma unroll
		for (int k = 0; k < LPT; ++k) {
			const int i4 = tid + k * NT;
			ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
		}
#pragma unroll
		for (int k = 0; k < LPT; ++k) {
			const int i4 = tid + k * NT;
			if (i4 < E4) {
				const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
				char4 c;
				c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
				c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
				c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
				c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
				*reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
			}
		}
	}
	CTA_SYNC();
	for (int base = i0; base < i1; base += 32) {
		const int i = base + lane;
		const int e = (i < i1) ? (int)S.eid[i] : -1;
		const unsigned peers = __match_any_sync(0xffffffffu, e);
		if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
	}
	CTA_SYNC();
	if (warp == 0) {
		int c[NW];
		int tot = 0;
#pragma unroll
		for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
		int incl = tot;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
		int off = incl - tot;
		S.cnt[lane] = tot;
		S.off[lane] = off;
		int o2 = off;
#pragma unroll
		for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
		const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
		const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
		int fi = nfj, si = nsj;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
			if (lane >= d) { fi += v1; si += v2; }
		}
		const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
		int fj = fi - nfj, sj = nfTot + si - nsj;
		for (int q = 0; q < nfj; ++q) {
			S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
		}
		if (nsj) {
			S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot;
		}
		if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
		__syncwarp();
	}
	CTA_SYNC();
	early_issue(p, S);
	for (int base = i0; base < i1; base += 32) {
		const int i = base + lane;
		const int e = (i < i1) ? (int)S.eid[i] : -1;
		const unsigned peers = __match_any_sync(0xffffffffu, e);
		if (e >= 0) {
			const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
			S.ent[q] = (short)i;
			S.pos[i] = (short)q;
		} else if (i < i1) {
			S.pos[i] = -1;
		}
		__syncwarp();
		if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
		__syncwarp();
	}
	CTA_SYNC();
}
#if OKC_WGS && OKC_HOT
#endif
#if F2_TAB
__device__ bool rtab_load(const Params& p, Smem& S, const int4 hdr, const unsigned jw, const uint4 ev0) {
	const int tid = threadIdx.x;
	constexpr int NE4 = EMAX / 8, LE = 1;
	const uint4 ev[1] = {ev0};
	const int eloc = hdr.x >> 16, njf = hdr.y & 0xFFFF, njs = (int)((unsigned)hdr.y >> 16);
	if ((hdr.x & 0xFFFF) != p.M || njf + njs > JMAX || eloc > EMAX) return false;
	if (tid < njf + njs) { S.jE[tid] = (int)(jw & 255u); S.jC[tid] = (int)((jw >> 8) & 255u); S.jS[tid] = (int)(jw >> 16); }
#pragma unroll
	for (int k = 0; k < LE; ++k) {
		const int i4 = tid + k * NT;
		if (i4 < NE4 && i4 * 8 < eloc) {
			unsigned* d = reinterpret_cast<unsigned*>(&S.ent[i4 * 8]);
			d[0] = ev[k].x; d[1] = ev[k].y; d[2] = ev[k].z; d[3] = ev[k].w;
		}
	}
	if (tid == 0) { S.njF = njf; S.njS = njs; S.preissued = -1; S.preissuedB = 0; }
	CTA_SYNC();
	return true;
}
#endif
__device__ __forceinline__ float probe_q(float v) {
	return v;
}
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC, UNIT_G = OKC_SC6 ? 35840 : UNIT_BYTES;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ uint4 z2_l128(uint32_t a) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
	return v;
}
__device__ __forceinline__ uint2 z2_l64(uint32_t a) {
	uint2 v;
	asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
	return v;
}
__device__ __forceinline__ uint32_t z2_l32(uint32_t a) {
	uint32_t v;
	asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a));
	return v;
}
__device__ __forceinline__ uint32_t z2_l16(uint32_t a) {
	unsigned short v;
	asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(a));
	return (uint32_t)v;
}
__device__ __forceinline__ void z2_arrive(uint32_t a) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile(
			"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
			::"r"(smem_u32(bar)), "r"(parity) : "memory");
#else
	asm volatile(
			"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
			::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
	const int rbs = PB ? RB_B : RB_A;
	const int njF = S.njF;
	const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
	const size_t blk = (size_t)S.jE[j] * rbs + rb;
	const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
							 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
	for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
	asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
	if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
#else
	ring_issue<PB>(p, S, v, slot, bar);
#endif
}
constexpr int X1P = 512 + 8;
#if SKDYN
#else
#endif
constexpr int NSF = OKC_NSF;
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
	return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
	return;
#endif
	if (OKC_FATSTATIC && S.njF > 0) {
		if (threadIdx.x == 0) S.preissued = 0;
		return;
	}
	const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
	const float rG = __fdividef(1.f, (float)gridDim.x);
	const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
	unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
	const int n = min(OKC_EARLYN, v1 - v0);
	if (threadIdx.x == NT - 32) {
		asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
		for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
		S.preissued = n > 0 ? n : 0;
	}
#else
	const int n = min(OKC_NS, v1 - v0);
	for (int i = 0; i < n; ++i) ring_issue_all<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
	if (threadIdx.x == 0) S.preissued = n > 0 ? n : 0;
#endif
}
#define OKC_WGSNX 3
constexpr int WGS_NS = 3;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = OKC_SC6 ? 8960 : 9216;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
#if OKC_HOT
__device__ __forceinline__ int wgs_ntt(int cnt) { return cnt > FT_T ? (OKC_HOTMAX >> 3) : (cnt + 7) >> 3; }
#endif
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
	return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
#if OKC_HOT
__device__ __forceinline__ float* wgs_hfix(const Params& p, int pb) {
	return reinterpret_cast<float*>(p.inter + (size_t)128 * HD) + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
#endif
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
	return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
	unsigned long long r = 0;
	for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
	return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
#if OKC_HOT
constexpr unsigned long long wgs_pack16(const int (&c)[8], int o) {
	unsigned long long r = 0;
	for (int i = 0; i < 4; ++i) r |= (unsigned long long)(c[o + i] & 0xFFFF) << (16 * i);
	return r;
}
constexpr int WGS_CHA[8] = {OKC_WGSHA};
constexpr int WGS_CHB[8] = {OKC_WGSHB};
constexpr unsigned long long WGS_PHA0 = wgs_pack16(WGS_CHA, 0), WGS_PHA1 = wgs_pack16(WGS_CHA, 4);
constexpr unsigned long long WGS_PHB0 = wgs_pack16(WGS_CHB, 0), WGS_PHB1 = wgs_pack16(WGS_CHB, 4);
#endif
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
#if OKC_HOT
	if (cnt > FT_T) {
		const int k = (OKC_HOTMAX >> 3) - 9;
		return (int)(((pb ? (k < 4 ? WGS_PHB0 : WGS_PHB1) : (k < 4 ? WGS_PHA0 : WGS_PHA1)) >> (16 * (k & 3))) & 0xFFFFull);
	}
#endif
	return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define OKC_KPERM3 1
#define OKC_WGSPR 1
#define OKC_WGSDFIN 2
#define OKC_WGSFCI 3
#define OKC_WGSGS 2
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
	(void)tag;
	mbar_wait(bar, parity);
}
template <int NTT> struct WGSMMA;
#if OKC_HOT
template <int NTT> struct WGSMMAH;
template <> struct WGSMMAH<9> {
	static __device__ __forceinline__ void mma0(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
	static __device__ __forceinline__ void mma(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
};
template <> struct WGSMMAH<10> {
	static __device__ __forceinline__ void mma0(float (&d)[10][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
	static __device__ __forceinline__ void mma(float (&d)[10][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
};
template <> struct WGSMMAH<11> {
	static __device__ __forceinline__ void mma0(float (&d)[11][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, %48, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]), "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
	static __device__ __forceinline__ void mma(float (&d)[11][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, %48, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
};
#endif
template <> struct WGSMMA<1> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
''',
_MOELO_B2,
r'''		asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
};
template <> struct WGSMMA<2> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
''',
_MOELO_B2,
r'''		asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
};
template <> struct WGSMMA<3> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
''',
_MOELO_B2,
r'''		asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
};
template <> struct WGSMMA<4> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
''',
_MOELO_B2,
r'''		asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
};
template <> struct WGSMMA<5> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
''',
_MOELO_B2,
r'''		asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
};
template <> struct WGSMMA<6> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
''',
_MOELO_B2,
r'''		asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
};
template <> struct WGSMMA<7> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
''',
_MOELO_B2,
r'''		asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
};
template <> struct WGSMMA<8> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
		asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
''',
_MOELO_B2,
r'''		asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
	}
};
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
	const int ue = ((g1 - 1) >> 4) << 4;
	return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ __forceinline__ void wgs_u2jub(const Smem& S, int ubl, int u_ord, int& j, int& ub, int& prole) {
	j = u_ord >> ubl; ub = u_ord & ((1 << ubl) - 1); prole = 0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1);
__device__ __forceinline__ void tb_kord_tables(Smem& S) {
	const int lane = threadIdx.x & 31, nj = S.njF + S.njS;
	const uint32_t G = gridDim.x, tot = S.wtot;
	uint32_t* tab = reinterpret_cast<uint32_t*>(&S.eid[0]);
#pragma unroll 1
	const int bj0 = S.wgr[2] >> 8, bj1 = S.wgr[3] > S.wgr[2] ? ((S.wgr[3] - 1) >> 8) + 1 : bj0;
	for (int j = bj0; j < bj1; ++j) {
		const uint32_t cs = (uint32_t)wgs_cost(0, S.jC[j]);
		const uint32_t xa = (uint32_t)S.wcp[j] + (uint32_t)lane * 16u * cs;
		const uint32_t ya = xa * G, yb = (xa + 16u * cs) * G - 1u;
		const uint32_t ca = ya / tot, cb = yb / tot;
		const uint32_t key = (ca == cb) ? (yb - cb * tot) : tot;
		const uint32_t k0 = __shfl_sync(0xffffffffu, key, (2 * lane) & 31), k1 = __shfl_sync(0xffffffffu, key, (2 * lane + 1) & 31);
		const uint32_t r = k0 > k1 ? k0 : k1;
		int rank = 0;
#pragma unroll
		for (int o = 0; o < 16; ++o) {
			const uint32_t ro = __shfl_sync(0xffffffffu, r, o);
			rank += (ro < r || (ro == r && o < lane)) ? 1 : 0;
		}
		const uint32_t lo = (lane < 16 && rank < 8) ? ((uint32_t)lane << (4 * rank)) : 0u;
		const uint32_t hi = (lane < 16 && rank >= 8) ? ((uint32_t)lane << (4 * (rank - 8))) : 0u;
		const uint32_t wlo = __reduce_or_sync(0xffffffffu, lo), whi = __reduce_or_sync(0xffffffffu, hi);
		if (lane == 0) { tab[2 * j] = wlo; tab[2 * j + 1] = whi; }
	}
	if (lane == 0) {
		const int g0 = S.wgr[2], g1 = S.wgr[3];
		uint32_t e0 = 0xFFFFFFF0u, e1 = 0xFFFFFFF0u;
		if (g1 > g0) {
#pragma unroll 1
			for (int w = 0; w < 2; ++w) {
				const int U = w ? ((g1 - 1) >> 4) : (g0 >> 4), uend = (U + 1) << 4;
				int a0 = g0, a1 = g1, cc = (int)blockIdx.x;
#pragma unroll 1
				while (a1 < uend && cc + 1 < (int)G) { ++cc; wgs_range(S, nj, 1, cc, (int)G, a0, a1); }
				const uint32_t ev = ((uint32_t)U << 4) | (uint32_t)(a0 > (U << 4) ? a0 - (U << 4) : 0);
				if (w) e1 = ev; else e0 = ev;
			}
		}
		tab[2 * JMAX] = e0;
		tab[2 * JMAX + 1] = e1;
	}
	__syncwarp();
}
__device__ __forceinline__ int tb_kst(const Smem& S, int pb, int j, int st, int g0, int g1, int u_ord) {
	(void)g0; (void)g1;
	if (!pb) return st;
	const uint32_t* tab = reinterpret_cast<const uint32_t*>(&S.eid[0]);
	const uint32_t ef = tab[2 * JMAX], el = tab[2 * JMAX + 1];
	const int k = ((int)(ef >> 4) == u_ord) ? (int)(ef & 15u) : (((int)(el >> 4) == u_ord) ? (int)(el & 15u) : 0);
	const int r = (st - k) & 15;
	return (int)((tab[2 * j + (r >> 3)] >> (4 * (r & 7))) & 15u);
}
#define TB_KST(S, pb, j, st) tb_kst((S), (pb), (j), (st), g0, g1, u_ord)
#if F2_EARLY && !(OKC_WGSPR && OKC_GATHB)
#error "[moe-hi F2] early W needs the x producer's ranges (OKC_WGSPR) and the batched gather (OKC_GATHB)"
#endif
#if F2_TAB && !(OKC_WGS && OKC_WGSFINSS && OKC_WGSPDLFIN)
#error "[moe-hi F2] the tables path is ported for the WGS + WGSFINSS + WGSPDLFIN builds (S.pos is not filled)"
#endif
#if LF_DTON
constexpr int LF_SPC = 16 / (OKC_LFDT ? OKC_LFDT : 1);
#define LF_NJB(S) ((S).fcnt[0])
#define LF_DTJ(S) ((S).fcnt[1])
#define LF_Q(S, i) ((S).fcnt[8 + ((i) & 7)])
__device__ __forceinline__ int lf_dt_split(const Params& p, const Smem& S) {
	const int nj = S.njF + S.njS;
	if (p.M < OKC_LFDTM) return nj;
	uint32_t tot = 0;
	for (int j = 0; j < nj; ++j) tot += (uint32_t)wgs_cost(1, S.jC[j]);
	const uint32_t want = tot * (uint32_t)OKC_LFDTF / 1000u;
	uint32_t acc = 0;
	int j0 = nj;
	while (j0 > 1 && acc < want && S.jC[j0 - 1] <= 8) { --j0; acc += (uint32_t)wgs_cost(1, S.jC[j0]); }
	return j0;
}
__device__ __forceinline__ int lf_dt_next(const Smem& S, int i) {
	int e;
	for (;;) {
		asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(e) : "r"(smem_u32(&LF_Q(S, i))) : "memory");
		if ((e >> 16) == ((i + 1) & 0x7FFF)) break;
		__nanosleep(20);
	}
	return (e & 0xFFFF) - 1;
}
__device__ __forceinline__ void lf_dt_pub(Smem& S, int i, int k) {
	asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&LF_Q(S, i))), "r"((((i + 1) & 0x7FFF) << 16) | (k + 1)) : "memory");
}
__device__ __forceinline__ void lf_epi_add(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
	const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
	const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
	const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
	const float gsc = p.gsB[e] * TWO62;
	const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
	for (int h = 0; h < 2; ++h) {
		const int tk = tok0 + h;
		if (tk < cnt) {
			float* y = p.ybuf + (size_t)TB_YROW(jst + tk) * HD + n0;
			asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(y), "f"(d4[h] * w0) : "memory");
			asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(y + 8), "f"(d4[2 + h] * w1) : "memory");
		}
	}
}
template <bool BIG>
#endif
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if F2_EARLY
	asm volatile("barrier.sync 12, %0;\n" ::"n"(NT + 64) : "memory");
#else
	WS_JOIN();
#endif
	if ((threadIdx.x & 31) != 0) return;
	int ws = 0, n = 0;
	uint32_t wph = 0;
#pragma unroll 1
	for (int pb = 0; pb < 2; ++pb) {
		const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
		const int ubl = pb ? 4 : 5;
		const unsigned char* base = pb ? p.wBs : p.wAs;
#if F2_EARLY
		if (pb == 0) {
			const int n0 = (g1 - g0) < OKC_F2NPRE ? (g1 - g0) : OKC_F2NPRE;
			asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.preissued)), "r"(n0) : "memory");
		}
#endif
#pragma unroll 1
		for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
			if (gs == g1) gs = g0;
			const int u_ord = gs >> 4, st = gs & 15;
			int j, ub, prole;
			wgs_u2jub(S, ubl, u_ord, j, ub, prole);
			const int kst = TB_KST(S, pb, j, st);
			if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
#if OKC_HOT
			if (S.jC[j] > FT_T) {
				asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(S.bars + BW_F + ws)) : "memory");
				if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
				++n;
				if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1500000 + gs);
			}
#endif
#if F2_EARLY && OKC_F2NPRE < 3
			if (n == OKC_F2NPRE) {
				int rel;
				do {
					asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(rel) : "r"(smem_u32(&S.preissuedB)) : "memory");
				} while (rel == 0);
			}
#endif
			if (n >= 1 && n <= 1 && n < WGS_NS) wgs_wait(S.bars + BW_F + (n - 1), 0u, 9800000 + n);
			uint64_t* bar = S.bars + BW_F + ws;
			const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + kst)) * (size_t)UNIT_G;
			asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_G) : "memory");
			(void)prole;
			asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
									 ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_G), "r"(smem_u32(bar)) L2H_ARG : "memory");
			if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
		}
		{
			int info;
			do {
				asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(info) : "r"(smem_u32(&S.l2oi[pb])) : "memory");
			} while (info == L2OI_PENDING);
			if (info >= 0) {
				const int klast = info & 0xFFFF, ntt = info >> 16;
#pragma unroll 1
				for (int k = (int)blockIdx.x + 1; k <= klast; ++k) {
					int* fl = wgs_cnt(p, pb) + k * 4;
					uint32_t f0, f1, f2, f3;
#pragma unroll 1
					for (;;) {
						asm volatile("ld.acquire.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
												 : "=r"(f0), "=r"(f1), "=r"(f2), "=r"(f3) : "l"(fl) : "memory");
						if (f0 != 0u && f1 != 0u && f2 != 0u && f3 != 0u) break;
						__nanosleep(32);
					}
					asm volatile("fence.proxy.async.global;\n" ::: "memory");
#pragma unroll 1
					for (int nt0 = 0; nt0 < ntt; nt0 += 4) {
						const int nb = (ntt - nt0) < 4 ? (ntt - nt0) : 4;
						if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 7000000 + n);
						uint64_t* bar = S.bars + BW_F + ws;
						asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(4 * nb * 2048) : "memory");
						for (int w = 0; w < 4; ++w)
							asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
													 ::"r"(smem_u32(ring + ws * UNIT_BYTES + w * nb * 2048)),
#if OKC_HOT
														 "l"(nt0 < WGS_NT ? wgs_fix(p, pb) + (size_t)(k * 4 + w) * WGS_FIXW + nt0 * 512
																							: wgs_hfix(p, pb) + (size_t)(k * 4 + w) * WGS_FIXW + (nt0 - WGS_NT) * 512), "r"(nb * 2048),
#else
														 "l"(wgs_fix(p, pb) + (size_t)(k * 4 + w) * WGS_FIXW + nt0 * 512), "r"(nb * 2048),
#endif
														 "r"(smem_u32(bar)) : "memory");
						if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
						++n;
					}
					*reinterpret_cast<int4*>(fl) = make_int4(0, 0, 0, 0);
				}
			}
		}
	}
#if LF_DTON
	if constexpr (BIG) {
		const int j0 = LF_NJB(S), nch = (S.njF + S.njS - j0) * 16 * OKC_LFDT;
		if (nch > 0) { while (ld_acquire(p.ctr + 7) < (int)gridDim.x) __nanosleep(64); }
		int knext = nch > 0 ? atomicAdd(p.ctr + 6, 1) : 0;
#pragma unroll 1
		for (int i = 0;; ++i) {
			const int k = knext < nch ? knext : -1;
			lf_dt_pub(S, i, k);
			if (k < 0) break;
			knext = atomicAdd(p.ctr + 6, 1);
			const int du = k / OKC_LFDT, j = j0 + (du >> 4), ub = du & 15, st0 = (k % OKC_LFDT) * LF_SPC;
#pragma unroll 1
			for (int st = st0; st < st0 + LF_SPC; ++st, ++n) {
				if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 9500000 + n);
				uint64_t* bar = S.bars + BW_F + ws;
				const unsigned char* src = p.wBs + ((size_t)(((S.jE[j] << 4) + ub) * 16 + st)) * (size_t)UNIT_G;
				asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_G) : "memory");
				asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
										 ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_G), "r"(smem_u32(bar)) L2H_ARG : "memory");
				if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
			}
		}
	}
#endif
	if (n > 0) {
		const int lw = ws == 0 ? WGS_NS - 1 : ws - 1;
		const uint32_t lph = ws == 0 ? (wph ^ 1u) : wph;
		if (OKC_LFTRIG == 2) wgs_wait(S.bars + BW_F + lw, lph, 9300000);
		else wgs_wait(S.bars + BW_E + lw, lph, 9400000);
	}
	asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
#if LF_DTON
template <bool BIG>
#endif
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
	asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
	wgs_ranges(p, S);
	__syncwarp();
#if F2_EARLY
	__threadfence_block();
	asm volatile("barrier.arrive 12, %0;\n" ::"n"(NT + 64) : "memory");
#endif
	__threadfence_block();
	asm volatile("barrier.arrive 10, 64;\n" ::: "memory");
	WS_JOIN();
	if ((threadIdx.x & 31) != 0) return;
	unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
	int xs = 0, n = 0;
	uint32_t xph = 0;
#pragma unroll 1
	for (int pb = 0; pb < 2; ++pb) {
		const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
		const int ubl = pb ? 4 : 5;
		const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
		int curj = -1, npad = 8, rdy0 = -1, rdy1 = -1;
		const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
		for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
			if (gs == g1) gs = g0;
			const int u_ord = gs >> 4, st = gs & 15;
			int j, ub_unused, prole_unused;
			wgs_u2jub(S, ubl, u_ord, j, ub_unused, prole_unused);
			const int kst = TB_KST(S, pb, j, st);
			if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
			if (j != curj) {
				curj = j;
				npad = ((S.jC[j] + 7) >> 3) << 3;
				jb = xsrc + (size_t)S.jrow[j] * HD;
				if (!pb && !(OKC_WGSX & 8) && j != rdy0 && j != rdy1) {
#if !F2_NOGATH
					while (ld_acquire(p.xready + j) < npad) __nanosleep(32);
#endif
					rdy1 = rdy0; rdy0 = j;
				}
			}
			if (pb && !(OKC_WGSX & 8) && !OKC_TBABX) { while (ld_acquire(p.doneAs + j * 16 + kst) < 8) __nanosleep(32); }
#if OKC_HOT
			if (npad > FT_T) {
				const uint32_t hb = (uint32_t)npad * 256u;
#pragma unroll 1
				for (int hh = 0; hh < 2; ++hh) {
					if (hh) { ++n; if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2500000 + gs); }
					uint64_t* hbar = S.bars + BX_F + xs;
					asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(hbar)), "r"(hb) : "memory");
					asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
											 ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)(2 * kst + hh) * npad * 128), "r"(hb), "r"(smem_u32(hbar)) : "memory");
					if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
				}
				continue;
			}
#endif
			uint64_t* bar = S.bars + BX_F + xs;
			const uint32_t bytes = (uint32_t)npad * 512u;
			asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
			asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
									 ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)kst * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
			if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
		}
		{
			int info;
			do {
				asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(info) : "r"(smem_u32(&S.l2oi[pb])) : "memory");
			} while (info == L2OI_PENDING);
			const int cnt = info >= 0 ? ((info & 0xFFFF) - (int)blockIdx.x) * (((info >> 16) + 3) >> 2) : 0;
#pragma unroll 1
			for (int i = 0; i < cnt; ++i) {
				if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 8000000 + n);
				asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(S.bars + BX_F + xs)) : "memory");
				if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
				++n;
			}
		}
	}
#if LF_DTON
	if constexpr (BIG) {
		const int j0 = LF_NJB(S);
#pragma unroll 1
		for (int i = 0;; ++i) {
			const int k = lf_dt_next(S, i);
			if (k < 0) break;
			const int du = k / OKC_LFDT, j = j0 + (du >> 4), st0 = (k % OKC_LFDT) * LF_SPC;
			const int npad = ((S.jC[j] + 7) >> 3) << 3;
			const __nv_bfloat16* jb = p.xB + (size_t)S.jrow[j] * HD;
#pragma unroll 1
			for (int st = st0; st < st0 + LF_SPC; ++st, ++n) {
				if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 9600000 + n);
				while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32);
				uint64_t* bar = S.bars + BX_F + xs;
				const uint32_t bytes = (uint32_t)npad * 512u;
				asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
				asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
										 ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
				if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
			}
		}
	}
#endif
}
__device__ void wgs_gather(const Params& p, Smem& S) {
	const int tid = threadIdx.x, nj = S.njF + S.njS;
	const int R = S.jrow[nj];
	const float rG = __fdividef(1.f, (float)gridDim.x);
	const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
	int j = 0;
#if defined(OKC_FINTRIG) && OKC_FINTRIG
	constexpr int GB = 2;
#else
	constexpr int GB = OKC_GATHB;
#endif
	const uint4 pfw = [&] {
		const int G = tid & 31;
		const unsigned* w32 = reinterpret_cast<const unsigned*>(p.prew + (tid >> 5) * 256) + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
		return make_uint4(__ldg(w32), __ldg(w32 + 32), __ldg(w32 + 64), __ldg(w32 + 96));
	}();
	float* const pfs = reinterpret_cast<float*>(&S.wc[0][0]);
	const int pfl = tid & 31, pfwid = tid >> 5;
	for (int qb = q0; qb < q1; qb += GB) {
		uint4 v[GB];
		uint4* d[GB];
#pragma unroll
		for (int k = 0; k < GB; ++k) {
			const int q = qb + k;
			d[k] = nullptr;
			if (q < q1) {
				while (S.jrow[j + 1] <= q) ++j;
				const int r = q - S.jrow[j], cnt = S.jC[j];
				if (r < cnt) {
					const int ntt = (cnt + 7) >> 3;
#if OKC_HOT
					d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + (cnt > FT_T
								 ? (((((tid >> 5) * 2 + ((tid >> 4) & 1)) * ntt + (r >> 3)) * 16 + (tid & 15)) * 8 + (r & 7))
								 : ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7)));
#else
					d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
#endif
					{
						const int G = tid & 31;
						const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
																	 + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
						v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
					}
				}
			}
		}
#if F2_EARLY
		if (qb == q0) asm volatile("barrier.arrive 12, %0;\n" ::"n"(NT + 64) : "memory");
#endif
		{
			float sp[GB];
#pragma unroll
			for (int k = 0; k < GB; ++k) {
				sp[k] = 0.f;
				if (d[k]) {
					const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
#pragma unroll
					for (int q = 0; q < 4; ++q) {
						const float2 f = __bfloat1622float2(y2[q]);
						sp[k] = fmaf(f.x, f.x, sp[k]);
						sp[k] = fmaf(f.y, f.y, sp[k]);
					}
#pragma unroll
					for (int o = 16; o > 0; o >>= 1) sp[k] += __shfl_xor_sync(0xffffffffu, sp[k], o);
					if (pfl == 0) pfs[k * NW + pfwid] = sp[k];
				}
			}
			CTA_SYNC();
			const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&pfw);
#pragma unroll
			for (int k = 0; k < GB; ++k) {
				if (d[k]) {
					const float* ws = pfs + k * NW;
					const float a = (((ws[0] + ws[8]) + (ws[4] + ws[12])) + ((ws[2] + ws[10]) + (ws[6] + ws[14])))
												+ (((ws[1] + ws[9]) + (ws[5] + ws[13])) + ((ws[3] + ws[11]) + (ws[7] + ws[15])));
					const float rr = rsqrtf(a / 4096.f + 1e-5f);
					const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
					uint4 ov;
					__nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
					for (int q = 0; q < 4; ++q) {
						const float2 f = __bfloat1622float2(y2[q]);
						const float2 wf = __bfloat1622float2(w2[q]);
						o2[q] = __floats2bfloat162_rn(f.x * rr * wf.x, f.y * rr * wf.y);
					}
					v[k] = ov;
				}
			}
		}
		if (qb + GB < q1) CTA_SYNC();
#pragma unroll
		for (int k = 0; k < GB; ++k)
			if (d[k]) *d[k] = v[k];
	}
#if F2_EARLY
	if (q0 >= q1) asm volatile("barrier.arrive 12, %0;\n" ::"n"(NT + 64) : "memory");
#endif
	CTA_SYNC();
	if (tid == 0) {
#if F2_EARLY
		{
			int n0;
			do {
				asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(n0) : "r"(smem_u32(&S.preissued)) : "memory");
			} while (n0 < 0);
			for (int k = 0; k < n0; ++k) wgs_wait(S.bars + BW_F + k, 0u, 9100000 + k);
		}
#endif
		int jj = 0;
		for (int q = q0; q < q1;) {
			while (S.jrow[jj + 1] <= q) ++jj;
			const int e = min(q1, S.jrow[jj + 1]);
			asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
			q = e;
		}
#if F2_EARLY && OKC_F2NPRE < 3
		asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.preissuedB)), "r"(1) : "memory");
#endif
	}
}
#if OKC_LFGATH && F2_TAB && OKC_PRENF && OKC_KPERM3 && OKC_GATHB && OKC_WGSPDLFIN && OKC_WGSFINSS
__device__ void lf_gather(const Params& p, Smem& S) {
	const int tid = threadIdx.x, nj = S.njF + S.njS;
	for (int j0 = 0; j0 < nj; j0 += NT / 128) {
		const int j = j0 + (tid >> 7), r = tid & 127;
		if (j < nj && r < S.jC[j]) S.pos[S.jS[j] + r] = (short)((j << 7) | r);
	}
	for (int j = tid; j < JMAX; j += NT) S.forder[j] = 0;
	CTA_SYNC();
	const float rG = __fdividef(1.f, (float)gridDim.x);
	const int t0 = muldiv_g(p.M, blockIdx.x, gridDim.x, rG), t1 = muldiv_g(p.M, blockIdx.x + 1, gridDim.x, rG);
	constexpr int GB = OKC_GATHB;
	const int G = tid & 31;
	const int kofs = (tid >> 5) * 256;
	const int kp = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
	const uint4 pfw = [&] {
		const unsigned* w32 = reinterpret_cast<const unsigned*>(p.prew + kofs) + kp;
		return make_uint4(__ldg(w32), __ldg(w32 + 32), __ldg(w32 + 64), __ldg(w32 + 96));
	}();
	float* const pfs = reinterpret_cast<float*>(&S.wc[0][0]);
	const int pfl = tid & 31, pfwid = tid >> 5;
	uint4* const xA4 = reinterpret_cast<uint4*>(p.xA);
	for (int tb = t0; tb < t1; tb += GB) {
		uint4 v[GB], pq[GB];
#pragma unroll
		for (int k = 0; k < GB; ++k) {
			const int t = tb + k;
			if (t < t1) {
				const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)t * HD + kofs) + kp;
				v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
				pq[k] = __ldg(reinterpret_cast<const uint4*>(p.gpos + t * 8));
			}
		}
		float sp[GB];
#pragma unroll
		for (int k = 0; k < GB; ++k) {
			sp[k] = 0.f;
			if (tb + k < t1) {
				const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
#pragma unroll
				for (int q = 0; q < 4; ++q) {
					const float2 f = __bfloat1622float2(y2[q]);
					sp[k] = fmaf(f.x, f.x, sp[k]);
					sp[k] = fmaf(f.y, f.y, sp[k]);
				}
#pragma unroll
				for (int o = 16; o > 0; o >>= 1) sp[k] += __shfl_xor_sync(0xffffffffu, sp[k], o);
				if (pfl == 0) pfs[k * NW + pfwid] = sp[k];
			}
		}
		CTA_SYNC();
		const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&pfw);
#pragma unroll
		for (int k = 0; k < GB; ++k) {
			if (tb + k < t1) {
				const float* ws = pfs + k * NW;
				const float a = (((ws[0] + ws[8]) + (ws[4] + ws[12])) + ((ws[2] + ws[10]) + (ws[6] + ws[14])))
											+ (((ws[1] + ws[9]) + (ws[5] + ws[13])) + ((ws[3] + ws[11]) + (ws[7] + ws[15])));
				const float rr = rsqrtf(a / 4096.f + 1e-5f);
				const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
				uint4 ov;
				__nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
				for (int q = 0; q < 4; ++q) {
					const float2 f = __bfloat1622float2(y2[q]);
					const float2 wf = __bfloat1622float2(w2[q]);
					o2[q] = __floats2bfloat162_rn(f.x * rr * wf.x, f.y * rr * wf.y);
				}
				const unsigned pw[4] = {pq[k].x, pq[k].y, pq[k].z, pq[k].w};
#pragma unroll
				for (int sl = 0; sl < 8; ++sl) {
					const int q = (int)(short)(unsigned short)(pw[sl >> 1] >> (16 * (sl & 1)));
					if (q >= 0) {
						const int jr = S.pos[q], j = jr >> 7, r = jr & 127, cnt = S.jC[j], ntt = (cnt + 7) >> 3;
#if OKC_HOT
						xA4[(size_t)S.jrow[j] * 512 + (cnt > FT_T
								? (((((tid >> 5) * 2 + ((tid >> 4) & 1)) * ntt + (r >> 3)) * 16 + (tid & 15)) * 8 + (r & 7))
								: ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7)))] = ov;
#else
						xA4[(size_t)S.jrow[j] * 512 + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7))] = ov;
#endif
						if (tid == 0) S.forder[j] += 1;
					}
				}
			}
		}
		if (tb + GB < t1) CTA_SYNC();
	}
	CTA_SYNC();
	if (tid < 32) {
		for (int j = tid; j < nj; j += 32) {
			const int c = S.forder[j] + (blockIdx.x == 0 ? (((S.jC[j] + 7) >> 3) << 3) - S.jC[j] : 0);
			if (c) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + j), "r"(c) : "memory");
		}
	}
}
#endif
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
	const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
	const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
	if (!PB) {
		const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
		const float gsc = p.gsA[e] * TWO62;
		__nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int tk = nt * 8 + 2 * t + h;
			if (tk < cnt) {
				const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
				const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
#if OKC_HOT
				const size_t xo = cnt > FT_T
						? (size_t)((((col >> 7) * ntt + (tk >> 3)) * 16 + ((col & 127) >> 3)) * 64 + (tk & 7) * 8)
						: (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8);
				st_keep_bf16(xb + xo, __float2bfloat16(probe_q(v)));
#else
				st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
										 __float2bfloat16(probe_q(v)));
#endif
			}
		}
	} else {
		const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
		const float gsc = p.gsB[e] * TWO62;
		const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int tk = tok0 + h;
			if (tk < cnt) {
				st_keep_f32(p.ybuf + ((size_t)TB_YROW(jst + tk) * HD + n0), d4[h] * w0);
				st_keep_f32(p.ybuf + ((size_t)TB_YROW(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
			}
		}
	}
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1);
#if L2HELPER
__device__ __forceinline__ void l2_post(int* box, int ev) {
	const uint32_t a = smem_u32(box);
	int cur;
	do {
		asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];\n" : "=r"(cur) : "r"(a) : "memory");
	} while (cur != 0);
	asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(a), "r"(ev) : "memory");
}
__device__ __forceinline__ void l2_post_w(int* box, int ev) {
	const uint32_t a = smem_u32(box);
	int cur;
	do {
		asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];\n" : "=r"(cur) : "r"(a) : "memory");
	} while (__any_sync(0xffffffffu, cur != 0));
	if ((threadIdx.x & 31) == 0) asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(a), "r"(ev) : "memory");
	__syncwarp();
}
__device__ __forceinline__ void l2_issue(const Params& p, int e) {
	if (e == 0) return;
	if (e & L2EV_FLAG) {
		int* f = wgs_cnt(p, (e >> 28) & 1) + ((e & 0x0FFFFFFF) - 1);
		asm volatile("st.relaxed.gpu.global.b32 [%0], %1;\n" ::"l"(f), "r"(1) : "memory");
	} else {
		asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + (e - 1)), "r"(1) : "memory");
	}
}
__device__ __forceinline__ int l2_owner_info(const Smem& S, int pb) {
	const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], ul = (g1 - 1) >> 4;
	if (!(g1 > g0 && (g1 & 15) != 0 && (ul << 4) >= g0)) return -1;
	int j, ub, pr;
	wgs_u2jub(S, pb ? 4 : 5, ul, j, ub, pr);
	const int klast = wgs_cta_of(S, pb, (ul << 4) + 15, (int)gridDim.x);
#if OKC_HOT
	return klast | (wgs_ntt(S.jC[j]) << 16);
#else
	return klast | (((S.jC[j] + 7) >> 3) << 16);
#endif
}
#if LF_DTON
template <bool BIG>
#endif
__device__ __forceinline__ void wgs_rhelper(const Params& p, Smem& S) {
	asm volatile("barrier.sync 11, 64;\n" ::: "memory");
	asm volatile("barrier.sync 10, 64;\n" ::: "memory");
	tb_kord_tables(S);
	if ((threadIdx.x & 31) == 0) {
		const int i0 = l2_owner_info(S, 0), i1 = l2_owner_info(S, 1);
		asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.l2oi[0])), "r"(i0) : "memory");
		asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.l2oi[1])), "r"(i1) : "memory");
	}
#if LF_DTON
	if constexpr (BIG) {
		const int lane = threadIdx.x & 31, j0 = LF_NJB(S), nj = S.njF + S.njS;
		if (j0 < nj) {
			int rtot = 0;
			for (int j = j0; j < nj; ++j) rtot += S.jC[j];
			for (int i = (int)blockIdx.x * 32 + lane; i < rtot * (HD / 4); i += (int)gridDim.x * 32) {
				int r = i / (HD / 4), j = j0;
				while (r >= S.jC[j]) { r -= S.jC[j]; ++j; }
				reinterpret_cast<float4*>(p.ybuf + (size_t)TB_YROW(S.jS[j] + r) * HD)[i % (HD / 4)] = make_float4(0.f, 0.f, 0.f, 0.f);
			}
			__syncwarp();
			if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.ctr + 7), "r"(1) : "memory");
		}
	}
#endif
	if ((threadIdx.x & 31) != 0) return;
	int done = 0;
#pragma unroll 1
	for (;;) {
		int ev[4] = {0, 0, 0, 0};
		bool any = false, dn = false;
#pragma unroll
		for (int w = 0; w < 4; ++w) {
			if ((done >> w) & 1) continue;
			int v;
			asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.wglast[w])) : "memory");
			if (v == 0) continue;
			asm volatile("st.relaxed.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.wglast[w])), "r"(0) : "memory");
			if (v == L2EV_EXIT) { done |= 1 << w; } else { ev[w] = v; any = true; dn |= !(v & L2EV_FLAG); }
		}
		if (any) {
			asm volatile("fence.release.gpu;\n" ::: "memory");
#pragma unroll
			for (int w = 0; w < 4; ++w) l2_issue(p, ev[w]);
		} else if (done == 15) {
			break;
		} else {
			__nanosleep(64);
		}
	}
}
#endif
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
	if (pd.kind == 0) return;
	const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
	constexpr int UBL = PB ? 4 : 5;
	const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
	asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
	if (pd.kind == 4) {
		if (wt == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;\n" ::"l"(wgs_cnt(p, PB) + pd.slot * 4 + wg), "r"(1) : "memory");
		pd.kind = 0;
		return;
	}
	if (pd.kind == 1) {
		if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
		pd.kind = 0;
		return;
	}
	int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
	constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
	if constexpr (DF) {
	if (pd.kind == 2) {
		if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
		pd.kind = 0;
		return;
	}
	if (wp == 0) {
		for (;;) {
			int rdy_ = 0;
			if ((tid & 31) == 0) rdy_ = (ld_acquire(fc) >= 16 - pd.nst);
			if (__any_sync(0xffffffffu, rdy_)) break;
			__nanosleep(32);
		}
	}
	asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
	pd.kind = 0;
	} else {
	if (wt == 0) {
		int old;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
		S.wglast[wg] = old + pd.nst == 16;
	}
	asm volatile("barrier.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
	const bool last = S.wglast[wg];
	pd.kind = 0;
	if (!last) return;
	}
	float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
	const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
	for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
		float4 v[2];
#pragma unroll
		for (int k = 0; k < 2; ++k)
			if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
		for (int k = 0; k < 2; ++k)
			if (nt0 + k < ntt) {
				*reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
				const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
				wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
			}
	}
	if (wt == 0) *fc = 0;
	if (!PB) {
		asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
		if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
	}
}
#if LF_DTON
template <bool PB, int NTT, bool LFD = false>
#else
template <bool PB, int NTT>
#endif
''',
_CUDA_SRC_T0.substitute(V0=r'''__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
''', V1=r'''	float d[WGS_NT][4];
	constexpr int GS = (OKC_WGS_GS4_LO && NTT <= 4) ? 4 : OKC_WGSGS;
''', V2=r'''	const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
	uint32_t z2pb = 0u;
	const uint32_t z2rb = smem_u32(ring), z2t = (uint32_t)(wg * WGS_PIECE + (wp * 32 + lane) * 16),
	 z2t4 = (uint32_t)(wg * WGS_PIECE + 8192 + (wp * 32 + lane) * 4), z2t2 = (uint32_t)(wg * WGS_PIECE + 8704 + (wp * 32 + lane) * 2),
	 z2t8 = (uint32_t)(wg * WGS_PIECE + 8192 + (wp * 32 + lane) * 8);
''', V3=r'''		const int ws = seq % WGS_NS, xs = seq % WGS_NX;
		wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
		const uint32_t z2sb = z2rb + (uint32_t)(ws * UNIT_BYTES);
		const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
''', V4=r'''#if OKC_SC6
		const uint32_t s6w = z2_l32(z2t4 + z2sb), s6h = z2_l16(z2t2 + z2sb);
		const uint32_t s6g = __byte_perm(s6h, s6w, 0x6140u), sq6[4] = {sc6m(s6w), sc6m(s6w >> 6), sc6m(s6g << 4), sc6m(s6g >> 2)};
#else
		uint2 scn = z2_l64(z2t8 + z2sb);
#endif
		wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
		if (!FIRST) wg_wait<1>();
''', V5=r'''#if !OKC_SC6
			const uint2 scg = scn;
#endif
''', V6=r'''				mbar_arrive1(S.bars + BW_E + ws);
''', V7=r'''						WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
''', V8=r'''						WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
														 xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
''', V9=r'''''', V10=r'''		z2pb = smem_u32(S.bars + BX_E + xs);
		++seq;
''', V11=r'''''', V12=r'''				asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
''', V13=r'''						if (nt >= nt0 && nt < nt0 + nb) *reinterpret_cast<float4*>(zb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
''', V15=r'''		uint4 cwn = z2_l128(z2t + z2sb);
''', V20=r'''				cwn = z2_l128(z2t + z2sb + (uint32_t)((lg + 1) * 2048));
''', V21=r'''				if (FIRST || lg != 3 || h != 4 / GS - 1) wg_wait<1>();
''', V17=r'''				if (ci == 0) {
					if (!FIRST) {
						if (lane == 0) z2_arrive(z2pb);
					} else if (prev >= 0) {
						if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
						prev = -1;
					}
				}
''', V18=r'''	if (lane == 0) z2_arrive(z2pb);
'''),
r'''
#if OKC_HOT
#if LF_DTON
template <bool PB, int NTT, bool LFD = false>
#else
template <bool PB, int NTT>
#endif
''',
_CUDA_SRC_T0.substitute(V0=r'''__device__ __forceinline__ void wgs_seg_hot(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
''', V1=r'''	float d[NTT][4];
	constexpr int GS = OKC_HOTGS;
''', V2=r'''	const uint64_t xd0 = wg_desc(xring_s, 128, 2048);
''', V3=r'''		const int ws = seq % WGS_NS, xs = ws, ws1 = ws == WGS_NS - 1 ? 0 : ws + 1, xs1 = ws1;
		const uint32_t par = (uint32_t)(seq / WGS_NS) & 1u, par1 = par ^ (uint32_t)(ws == WGS_NS - 1);
		wgs_wait(S.bars + BW_F + ws, par, 3000000 + seq);
		wgs_wait(S.bars + BW_F + ws1, par1, 3500000 + seq);
		if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);
		const unsigned char* pc = pc0 + ws1 * UNIT_BYTES;
		wgs_wait(S.bars + BX_F + xs, par, 4000000 + seq);
		wgs_wait(S.bars + BX_F + xs1, par1, 4500000 + seq);
		const uint64_t xdA = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4)), xdB = xd0 + (uint64_t)(uint32_t)(xs1 * (WGS_XS >> 4));
''', V4=r'''#if OKC_SC6
		SC6_LD(ws1)
#else
		const uint2 scg = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#endif
''', V5=r'''''', V6=r'''				mbar_arrive1(S.bars + BW_E + ws1);
''', V7=r'''						WGSMMAH<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xdA);
''', V8=r'''						WGSMMAH<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
															(lg < 2 ? xdA : xdB) + (uint64_t)((((lg & 1) * 4) + h * GS + jj) * 16));
''', V9=r'''				if (lg == 2 && h == 0) {
					if (lane == 0) mbar_arrive1(S.bars + BX_E + xs);
				}
''', V10=r'''		prev = xs1;
		seq += 2;
''', V11=r'''			float* hfb = wgs_hfix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
''', V12=r'''				asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(nt < WGS_NT ? fb + nt * 512 : hfb + (nt - WGS_NT) * 512), "f"(d[nt][0]), "f"(d[nt][1]),
''', V13=r'''						if (nt < WGS_NT && nt >= nt0 && nt < nt0 + nb) *reinterpret_cast<float4*>(zb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
''', V15=r'''		uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
''', V20=r'''				cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
''', V21=r'''				wg_wait<1>();
''', V17=r'''				if (ci == 0) {
					if (prev >= 0) {
						if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
						prev = -1;
					}
				}
''', V18=r'''	if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
'''),
r'''
#endif
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
	constexpr int UBL = PB ? 4 : 5;
	WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
	for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
		if (gs >= ge) {
			const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
			if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
		}
		const int u_ord = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
		const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? wgs_cta_of(S, PB, (u_ord << 4) + 15, gridDim.x) : (int)blockIdx.x);
		int j, ub, prole_unused;
		wgs_u2jub(S, UBL, u_ord, j, ub, prole_unused);
		const int u = (j << UBL) | ub;
		const int ntt = (S.jC[j] + 7) >> 3;
#if OKC_HOT
		if (S.jC[j] > FT_T) {
			wgs_seg_hot<PB, (OKC_HOTMAX >> 3)>(p, S, ring, u, s0, s1, slot, seq, pd);
		} else
#endif
		switch (ntt) {
			case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
		}
		gs += s1 - s0;
	}
#if !L2NOFLUSH
	wgs_flush<PB>(p, S, pd);
#endif
}
#if LF_DTON
__device__ __forceinline__ void lf_dt_phase(const Params& p, Smem& S, unsigned char* ring, int& seq) {
	WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
	for (int i = 0;; ++i) {
		const int k = lf_dt_next(S, i);
		if (k < 0) break;
		const int du = k / OKC_LFDT, s0 = (k % OKC_LFDT) * LF_SPC;
		wgs_seg<true, 1, true>(p, S, ring, ((LF_DTJ(S) + (du >> 4)) << 4) | (du & 15), s0, s0 + LF_SPC, -2, seq, pd);
	}
}
#endif
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
	const int* pre = pb ? S.wcpB : S.wcp;
	int lo = 0, hi = nj;
	while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
	const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
	return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
	if (nj == 0) { g0 = g1 = 0; return; }
	const uint32_t tot = pb ? S.wtotB : S.wtot;
	g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
	g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
	const int ln = threadIdx.x & 31, nj = S.njF + S.njS;
#if LF_DTON
	if (ln == 0) LF_NJB(S) = lf_dt_split(p, S);
#endif
	uint32_t ca = 0, cb = 0;
	for (int j0 = 0; j0 < nj; j0 += 32) {
		const int j = j0 + ln;
		const uint32_t a = j < nj ? (uint32_t)wgs_cost(0, S.jC[j]) << 9 : 0u, b = j < nj ? (uint32_t)wgs_cost(1, S.jC[j]) << 8 : 0u;
		uint32_t ia = a, ib = b;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			const uint32_t ta = __shfl_up_sync(0xffffffffu, ia, d), tb = __shfl_up_sync(0xffffffffu, ib, d);
			if (ln >= d) { ia += ta; ib += tb; }
		}
		if (j < nj) { S.wcp[j] = (int)(ca + ia - a); S.wcpB[j] = (int)(cb + ib - b); }
		ca += __shfl_sync(0xffffffffu, ia, 31); cb += __shfl_sync(0xffffffffu, ib, 31);
	}
	__syncwarp();
	if (ln == 0) {
		S.wcp[nj] = (int)ca; S.wcpB[nj] = (int)cb; S.wtot = ca; S.wtotB = cb;
#if LF_DTON
		S.wtotB = (uint32_t)S.wcpB[LF_NJB(S)];
#endif
	}
	__syncwarp();
	if (ln < 4) {
		const int pb = ln >> 1, c = (int)blockIdx.x + (ln & 1), G = (int)gridDim.x;
		S.wgr[ln] = nj == 0 ? 0 : ((ln & 1) && c == G) ? nj << (9 - pb) : wgs_stage_at(S, nj, pb, (pb ? S.wtotB : S.wtot) * (uint32_t)c / (uint32_t)G);
	}
	__syncwarp();
#if LF_DTON
	if (ln == 0) {
		const int gend = LF_NJB(S) << 8;
		if (S.wgr[3] > gend) S.wgr[3] = gend;
		if (S.wgr[2] > S.wgr[3]) S.wgr[2] = S.wgr[3];
	}
	__syncwarp();
#endif
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
	const uint32_t tot = pb ? S.wtotB : S.wtot;
	const int* pre = pb ? S.wcpB : S.wcp;
	const int j = s >> (9 - pb);
	const uint32_t xe = (uint32_t)pre[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
	int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
	if (c > G - 1) c = G - 1;
	while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
	while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
	return c;
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
	Smem& S = *reinterpret_cast<Smem*>(smem_raw);
	__nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
	const int tid = threadIdx.x;
	if (tid < 64 && p.prew != nullptr) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.prew + tid * 64) : "memory");
#if F2_TAB
	int4 rt_h = make_int4(0, 0, 0, 0);
	unsigned rt_jw = 0u;
	uint4 rt_ev = make_uint4(0u, 0u, 0u, 0u);
	if (tid < NT && p.rtab) {
		rt_h = __ldcg(reinterpret_cast<const int4*>(p.rtab));
		if (tid < JMAX) rt_jw = __ldcg(reinterpret_cast<const unsigned*>(p.rtab) + F2_JOB_W + tid);
		if (tid < EMAX / 8) rt_ev = __ldcg(reinterpret_cast<const uint4*>(p.rtab + F2_ENT_W) + tid);
	}
#endif
	if (p.M <= 16) asm volatile("griddepcontrol.wait;\n" ::: "memory");
	if (tid >= NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && (OKC_WGS_SETREG > 0)
		asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
		if (tid >= NT + 64) {
#if L2HELPER
#if LF_DTON
			if (tid < NT + 96) wgs_rhelper<BIG>(p, S);
#else
			if (tid < NT + 96) wgs_rhelper(p, S);
#endif
#endif
			return;
		}
#endif
#if LF_DTON
		if (tid < NT + 32) wgs_wproducer<BIG>(p, S, reinterpret_cast<unsigned char*>(xbuf));
		else wgs_xproducer<BIG>(p, S, reinterpret_cast<unsigned char*>(xbuf));
#else
		if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
		else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
#endif
		return;
	}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && (OKC_WGS_SETREG > 0)
	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(OKC_WGS_SETREG) : "memory");
#endif
#if FAST1_ON
	if (tid >= NT - 32) {
		const int ln = tid & 31;
		uint32_t m = 0;
		const int E8 = p.M * 8;
		const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
		if (ln == 0) {
			for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
			asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
		}
		if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
		if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
		for (int i = ln + 64; i < E8; i += 32) {
			const int e = __ldg(p.topk_ids + i) - p.lo;
			if (e >= 0 && e < p.nloc) m |= 1u << e;
		}
		m = __reduce_or_sync(0xffffffffu, m);
		if (ln == 0) {
			const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
			const float rG = __fdividef(1.f, (float)gridDim.x);
			const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
			const int n = min(OKC_FAST1, v1 - v0);
			asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
			for (int i = 0; i < n; ++i) {
				const int v = v0 + i;
				const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
				const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
				unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
				asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
				asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
										 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
			}
			S.preissued = n > 0 ? n : 0;
		}
	}
#endif
	for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
		asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
	for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {
		const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
		uint32_t b;
		if (ex == 15 && mt == 7) {
			b = 0xFFFFu;
		} else {
			float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
			v *= 0x1p64f;
			b = __float_as_uint(sgn ? -v : v) >> 16;
		}
		S.lut[i] = b | (b << 16);
	}
	if (tid == 0) {
#if !FAST1_ON
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
		for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
		for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, NT);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
		S.preissued = 0;
#endif
		S.seq = 0;
		S.fseq = 0;
#if LF_DTON
		if (BIG) for (int q = 0; q < 8; ++q) LF_Q(S, q) = 0;
#endif
		S.preissuedB = 0;
		S.wglast[0] = S.wglast[1] = S.wglast[2] = S.wglast[3] = 0;
		S.l2oi[0] = S.l2oi[1] = L2OI_PENDING;
		S.l2pause = 0;
		S.xbuf_ptr = xbuf;
	}
#if SKDYN
	for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
#if L2HELPER
	if (tid < 32) {
		__threadfence_block();
		asm volatile("barrier.arrive 11, 64;\n" ::: "memory");
	}
#endif
#if F2_TAB
	bool f2ok = false;
	if (p.rtab) f2ok = rtab_load(p, S, rt_h, rt_jw, rt_ev);
	if (!f2ok) route(p, S);
#else
	constexpr bool f2ok = false;
	asm volatile("griddepcontrol.wait;\n" ::: "memory");
	route(p, S);
#endif
#if OKC_WGS && OKC_HOT
#endif
	__threadfence_block();
	asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
	if (blockIdx.x == 0 && !OKC_TBYT && !f2ok) {
		const uint32_t* sp = reinterpret_cast<const uint32_t*>(S.pos);
		uint32_t* dp = reinterpret_cast<uint32_t*>(p.gpos);
		for (int i = tid; i < p.M * 4; i += NT) dp[i] = sp[i];
		if (p.M <= 16) asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
	}
	if (tid < 32) {
		const int nj = S.njF + S.njS;
		int carry = 0;
		for (int j0 = 0; j0 < nj; j0 += 32) {
			const int j = j0 + tid;
			const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
			int incl = v;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
			if (j < nj) S.jrow[j] = carry + incl - v;
			carry += __shfl_sync(0xffffffffu, incl, 31);
		}
		if (tid == 0) S.jrow[nj] = carry;
	}
#if LF_DTON
	if (BIG && tid == 32) LF_DTJ(S) = lf_dt_split(p, S);
#endif
	CTA_SYNC();
	if (p.M > 16) asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if !F2_NOGATH
#define LF_WGS_GATHER() wgs_gather(p, S)
#if OKC_LFGATH && F2_TAB && OKC_PRENF && OKC_KPERM3 && OKC_GATHB && OKC_WGSPDLFIN && OKC_WGSFINSS
	if (BIG && f2ok) lf_gather(p, S); else LF_WGS_GATHER();
#else
	LF_WGS_GATHER();
#endif
#endif
	WS_JOIN();
	{
		unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
		int seq = 0;
		wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
		wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
#if LF_DTON
		if constexpr (BIG) lf_dt_phase(p, S, ring, seq);
#endif
	}
	asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if L2HELPER
	{
		const int l2wg = WARP_IDX(tid) >> 2;
		asm volatile("bar.sync %0, 128;\n" ::"r"(3 + l2wg) : "memory");
		if ((tid & 127) == 0) l2_post(&S.wglast[l2wg], L2EV_EXIT);
	}
#endif
	return;
}
#ifndef OKC_FINTRIG
#define OKC_FINTRIG 0
#endif
__global__ void __launch_bounds__(NT, 2) wgs_fin_k(
		const float* __restrict__ ybuf,
		const short* __restrict__ gpos,
		const float* __restrict__ topk_w,
		__nv_bfloat16* __restrict__ out,
		int* __restrict__ xready,
		int* __restrict__ doneAs,
		int M,
		const int* __restrict__ topk_ids, int lo, int nloc, unsigned long long* __restrict__ tbdbg
		, const int* __restrict__ lfrtab
#if LF_DTON
		, int* __restrict__ lfctr
#endif
		)
{
#if OKC_FINTRIG && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
	__shared__ __align__(16) float red[8 * 20];
	__shared__ __align__(16) float yhi[2 * HD];
	const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
	const int tk0 = (int)blockIdx.x;
	float tw0 = 0.f;
	if (tk0 < M && lane < 8) tw0 = __ldg(topk_w + tk0 * 8 + lane);
	int4 lfh = make_int4(0, 0, 0, 0);
	uint4 lfpv = make_uint4(0u, 0u, 0u, 0u);
	if (lfrtab != nullptr && tk0 < M) {
		lfh = __ldcg(reinterpret_cast<const int4*>(lfrtab));
		lfpv = __ldcg(reinterpret_cast<const uint4*>(gpos + tk0 * 8));
	}
	const bool lfok = lfrtab != nullptr && (lfh.x & 0xFFFF) == M
										&& (lfh.y & 0xFFFF) + (int)((unsigned)lfh.y >> 16) <= JMAX && (lfh.x >> 16) <= EMAX;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
	if ((lfpv.x ^ lfpv.w ^ __float_as_uint(tw0)) != 0x9E3779B9u || M > 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
	for (int tk = tk0; tk < M; tk += (int)gridDim.x) {
		const float twl = (tk == tk0) ? tw0 : ((lane < 8) ? __ldg(topk_w + tk * 8 + lane) : 0.f);
		const uint4 pv = (tk == tk0 && lfok) ? lfpv : __ldcg(reinterpret_cast<const uint4*>(gpos + tk * 8));
		const unsigned long long plo = ((unsigned long long)pv.y << 32) | pv.x;
		const unsigned long long phi = ((unsigned long long)pv.w << 32) | pv.z;
		unsigned vm = 0u;
#pragma unroll
		for (int sl = 0; sl < 8; ++sl) {
			const int q = (int)(short)(unsigned short)((sl < 4 ? plo : phi) >> (16 * (sl & 3)));
			if (q >= 0) vm |= (1u << sl);
		}
#define TB_Q(sl) ((int)(short)(unsigned short)(((sl) < 4 ? plo : phi) >> (16 * ((sl) & 3))))
		uint4 o = make_uint4(0u, 0u, 0u, 0u);
		if (vm != 0u) {
			const int nv = __popc(vm);
			float4 ac0 = make_float4(0.f, 0.f, 0.f, 0.f), bc0 = ac0;
			float4 ac1 = ac0, bc1 = ac0, ac2 = ac0, bc2 = ac0, ac3 = ac0, bc3 = ac0;
			int sl0 = 0, sl1 = 0, sl2 = 0, sl3 = 0;
			if (nv > 0) {
				sl0 = (__ffs(vm) - 1);
				const int q0 = TB_Q(sl0);
				const float4* s0 = reinterpret_cast<const float4*>(ybuf + (size_t)q0 * HD) + tid * 2;
				ac0 = __ldca(s0); bc0 = __ldca(s0 + 1);
			}
			if (nv > 1) {
				sl1 = (__ffs((vm & (vm - 1u))) - 1);
				const int q1 = TB_Q(sl1);
				const float4* s1 = reinterpret_cast<const float4*>(ybuf + (size_t)q1 * HD) + tid * 2;
				ac1 = __ldca(s1); bc1 = __ldca(s1 + 1);
			}
			if (nv > 2) {
				sl2 = (__ffs(((vm & (vm - 1u)) & ((vm & (vm - 1u)) - 1u))) - 1);
				const int q2 = TB_Q(sl2);
				const float4* s2 = reinterpret_cast<const float4*>(ybuf + (size_t)q2 * HD) + tid * 2;
				ac2 = __ldca(s2); bc2 = __ldca(s2 + 1);
			}
			if (nv > 3) {
				sl3 = (__ffs((((vm & (vm - 1u)) & ((vm & (vm - 1u)) - 1u)) & (((vm & (vm - 1u)) & ((vm & (vm - 1u)) - 1u)) - 1u))) - 1);
				const int q3 = TB_Q(sl3);
				const float4* s3 = reinterpret_cast<const float4*>(ybuf + (size_t)q3 * HD) + tid * 2;
				ac3 = __ldca(s3); bc3 = __ldca(s3 + 1);
			}
			unsigned mh = (vm & (vm - 1u)) & ((vm & (vm - 1u)) - 1u);
			mh &= mh - 1u; mh &= mh - 1u;
			const int sl4 = __ffs(mh) - 1; mh &= mh - 1u;
			const int sl5 = __ffs(mh) - 1; mh &= mh - 1u;
			const int sl6 = __ffs(mh) - 1; mh &= mh - 1u;
			const int sl7 = __ffs(mh) - 1;
#define H1CPA(h, sl) { const float* gsrc = ybuf + (size_t)TB_Q(sl) * HD + tid * 8; const uint32_t dst = smem_u32(yhi + (size_t)(h) * HD + tid * 8); \
	asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gsrc) : "memory"); \
	asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(dst + 16u), "l"(gsrc + 4) : "memory"); }
			if (__builtin_expect(nv > 4, 0)) {
				H1CPA(0, sl4)
				if (nv > 5) H1CPA(1, sl5)
				asm volatile("cp.async.commit_group;\n" ::: "memory");
			}
#undef H1CPA
			{
#define H1BF(a, b, c, d, o, s0, s1, s2, s3) { const bool u16 = (lane & 16) != 0, u8 = (lane & 8) != 0; \
	const float x0 = __shfl_xor_sync(0xffffffffu, u16 ? a : c, 16), x1 = __shfl_xor_sync(0xffffffffu, u16 ? b : d, 16); \
	const float k0 = (u16 ? c : a) + x0, k1 = (u16 ? d : b) + x1; \
	float m = (u8 ? k1 : k0) + __shfl_xor_sync(0xffffffffu, u8 ? k0 : k1, 8); \
	m += __shfl_xor_sync(0xffffffffu, m, 4); m += __shfl_xor_sync(0xffffffffu, m, 2); m += __shfl_xor_sync(0xffffffffu, m, 1); \
	const int rk = lane >> 3; \
	if ((lane & 7) == 0 && (o) + rk < nv) red[(rk == 0 ? s0 : rk == 1 ? s1 : rk == 2 ? s2 : s3) * 20 + warp] = m; }
#define H1PS0(a, b) __fmaf_rn(b.w, b.w, __fmaf_rn(b.z, b.z, __fmaf_rn(b.y, b.y, __fmaf_rn(b.x, b.x, __fmaf_rn(a.w, a.w, __fmaf_rn(a.z, a.z, __fmaf_rn(a.x, a.x, __fmul_rn(a.y, a.y))))))))
#define H1PS(a, b) __fmaf_rn(b.w, b.w, __fmaf_rn(b.z, b.z, __fmaf_rn(b.y, b.y, __fmaf_rn(b.x, b.x, __fmaf_rn(a.w, a.w, __fmaf_rn(a.z, a.z, __fmaf_rn(a.y, a.y, __fmul_rn(a.x, a.x))))))))
				const float p0 = H1PS0(ac0, bc0), p1 = H1PS(ac1, bc1), p2 = H1PS(ac2, bc2), p3 = H1PS(ac3, bc3);
#undef H1PS0
				H1BF(p0, p1, p2, p3, 0, sl0, sl1, sl2, sl3)
			}
#define H1LD(k, sl, a, b) float4 a, b; if ((k) < 6) { const float4* ls_ = reinterpret_cast<const float4*>(yhi + (size_t)((k) - 4) * HD + tid * 8); a = ls_[0]; b = ls_[1]; } \
	else { const float4* src_ = reinterpret_cast<const float4*>(ybuf + (size_t)TB_Q(sl) * HD) + tid * 2; a = __ldca(src_); b = __ldca(src_ + 1); }
			if (__builtin_expect(nv > 4, 0)) {
				asm volatile("cp.async.wait_group 0;\n" ::: "memory");
				float p4, p5 = 0.f, p6 = 0.f, p7 = 0.f;
				{ H1LD(4, sl4, a, b) p4 = H1PS(a, b); }
				if (nv > 5) { H1LD(5, sl5, a, b) p5 = H1PS(a, b); }
				if (nv > 6) { H1LD(6, sl6, a, b) p6 = H1PS(a, b); }
				if (nv > 7) { H1LD(7, sl7, a, b) p7 = H1PS(a, b); }
				H1BF(p4, p5, p6, p7, 4, sl4, sl5, sl6, sl7)
			}
			__syncthreads();
			float r_lane = 0.f;
			if (lane < 8 && ((vm >> lane) & 1u)) {
				float tsum = 0.f;
#pragma unroll
				for (int w = 0; w < NW; w += 4) {
					const float4 q = *reinterpret_cast<const float4*>(red + lane * 20 + w);
					tsum += q.x; tsum += q.y; tsum += q.z; tsum += q.w;
				}
				r_lane = twl * rsqrtf(tsum * (1.f / HD) + 1e-8f);
			}
			float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f, acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;
			const float rq0 = __shfl_sync(0xffffffffu, r_lane, sl0), rq1 = __shfl_sync(0xffffffffu, r_lane, sl1);
			const float rq2 = __shfl_sync(0xffffffffu, r_lane, sl2), rq3 = __shfl_sync(0xffffffffu, r_lane, sl3);
			if (nv > 0) {
				const float r = rq0;
				acc0 += r * ac0.x; acc1 += r * ac0.y; acc2 += r * ac0.z; acc3 += r * ac0.w;
				acc4 += r * bc0.x; acc5 += r * bc0.y; acc6 += r * bc0.z; acc7 += r * bc0.w;
			}
			if (nv > 1) {
				const float r = rq1;
				acc0 += r * ac1.x; acc1 += r * ac1.y; acc2 += r * ac1.z; acc3 += r * ac1.w;
				acc4 += r * bc1.x; acc5 += r * bc1.y; acc6 += r * bc1.z; acc7 += r * bc1.w;
			}
			if (nv > 2) {
				const float r = rq2;
				acc0 += r * ac2.x; acc1 += r * ac2.y; acc2 += r * ac2.z; acc3 += r * ac2.w;
				acc4 += r * bc2.x; acc5 += r * bc2.y; acc6 += r * bc2.z; acc7 += r * bc2.w;
			}
			if (nv > 3) {
				const float r = rq3;
				acc0 += r * ac3.x; acc1 += r * ac3.y; acc2 += r * ac3.z; acc3 += r * ac3.w;
				acc4 += r * bc3.x; acc5 += r * bc3.y; acc6 += r * bc3.z; acc7 += r * bc3.w;
			}
			if (__builtin_expect(nv > 4, 0)) {
				const float rq4 = __shfl_sync(0xffffffffu, r_lane, sl4), rq5 = __shfl_sync(0xffffffffu, r_lane, nv > 5 ? sl5 : 0);
				const float rq6 = __shfl_sync(0xffffffffu, r_lane, nv > 6 ? sl6 : 0), rq7 = __shfl_sync(0xffffffffu, r_lane, nv > 7 ? sl7 : 0);
#define H1ACC(r, a, b) acc0 += r * a.x; acc1 += r * a.y; acc2 += r * a.z; acc3 += r * a.w; acc4 += r * b.x; acc5 += r * b.y; acc6 += r * b.z; acc7 += r * b.w;
				{ H1LD(4, sl4, a, b) H1ACC(rq4, a, b) }
				if (nv > 5) { H1LD(5, sl5, a, b) H1ACC(rq5, a, b) }
				if (nv > 6) { H1LD(6, sl6, a, b) H1ACC(rq6, a, b) }
				if (nv > 7) { H1LD(7, sl7, a, b) H1ACC(rq7, a, b) }
#undef H1ACC
			}
#undef H1LD
#undef H1PS
#undef H1BF
			const __nv_bfloat162 v0 = __floats2bfloat162_rn(acc0, acc1);
			const __nv_bfloat162 v1 = __floats2bfloat162_rn(acc2, acc3);
			const __nv_bfloat162 v2 = __floats2bfloat162_rn(acc4, acc5);
			const __nv_bfloat162 v3 = __floats2bfloat162_rn(acc6, acc7);
			o = make_uint4(*reinterpret_cast<const uint32_t*>(&v0),
										 *reinterpret_cast<const uint32_t*>(&v1),
										 *reinterpret_cast<const uint32_t*>(&v2),
										 *reinterpret_cast<const uint32_t*>(&v3));
		}
		*reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
		if (vm != 0u && tk + (int)gridDim.x < M) __syncthreads();
	}
#undef TB_Q
	{
		const int gid = tk0 * NT + tid, gstr = (int)gridDim.x * NT;
		for (int i = gid; i < JMAX; i += gstr) xready[i] = 0;
		for (int i = gid; i < JMAX * 16; i += gstr) doneAs[i] = 0;
	}
#if LF_DTON
	if (tk0 == 0 && tid == 0) { lfctr[6] = 0; lfctr[7] = 0; }
#endif
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes() {
	size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
	return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
	size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
	size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
	return base + (xa > xb ? xa : xb);
}
static int g_okc_pdl = 0;
void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
						 torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
	okc::Params p;
	p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
	p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
	p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
	p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
	p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
	if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
	else { p.wAn = p.wAf; p.wBn = p.wBf; }
	TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
	TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
							"OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
	p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
	p.zero = 0;
	p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
	p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
	TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
	int* ib = (int*)scratch[0].data_ptr();
	p.ctr = ib; p.doneA = ib + 8;
	p.ss = (float*)scratch[1].data_ptr();
	TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
	p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
	p.ybuf = p.ss + okc::EMAX;
	p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
	TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
							"OKC_WGS needs xA / xB after inter (scratch[2])");
	p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
	p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
	p.xready = ib + 8 + 512;
	p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
	p.gpos = reinterpret_cast<short*>(p.inter + 64 * okc::HD);
	p.out = (__nv_bfloat16*)out.data_ptr();
	p.dbg = (scratch.size() > 3 && scratch[3].numel() > 0) ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
	p.rtab = (scratch.size() > 4 && scratch[4].numel() > 0) ? (const int*)scratch[4].data_ptr() : nullptr;
#if F2_ON
	TORCH_CHECK((p.rtab != nullptr || OKC_F2 == 1 || OKC_F2 == 3) && (p.rtab == nullptr || p.M <= okc::MMAX),
							"OKC_F2: the routing table (scratch[4]) with M <= MMAX");
#if F2_TAB
	if (p.rtab) p.gpos = reinterpret_cast<short*>(const_cast<int*>(p.rtab) + F2_POS_W);
#endif
#endif
	p.prew = w.size() > 14 ? (const __nv_bfloat16*)w[14].data_ptr() : nullptr;
	TORCH_CHECK(w.size() > 14 && w[14].numel() == okc::HD && w[14].scalar_type() == at::kBFloat16 && w[14].is_contiguous()
							&& ((uintptr_t)w[14].data_ptr() & 15) == 0, "OKC_PRENF: w[14] = pren's weight (bf16 [4096], 16 B aligned)");
	static bool attr = false;
	size_t sm = okc_smem_bytes();
	if (!attr) {
		cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
		cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
		(void)e0; (void)e1;
		attr = true;
	}
	cudaStream_t st = at::cuda::getCurrentCUDAStream();
	{
		if (g_okc_pdl) {
			cudaLaunchConfig_t cfg0 = {};
			cfg0.gridDim = dim3((unsigned)grid);
			cfg0.blockDim = dim3(okc::NTL);
			cfg0.dynamicSmemBytes = sm;
			cfg0.stream = st;
			cudaLaunchAttribute at0[1];
			at0[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
			at0[0].val.programmaticStreamSerializationAllowed = 1;
			cfg0.attrs = at0;
			cfg0.numAttrs = 1;
			if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg0, okc::moe_fused<true>, p);
			else cudaLaunchKernelEx(&cfg0, okc::moe_fused<false>, p);
		} else {
			if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
			else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
		}
		cudaLaunchConfig_t cfg1 = {};
		cfg1.gridDim = dim3((unsigned)(p.M > 0 ? p.M : 1));
		cfg1.blockDim = dim3(okc::NT);
		cfg1.dynamicSmemBytes = 0;
		cfg1.stream = st;
		cudaLaunchAttribute at1[1];
		at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		at1[0].val.programmaticStreamSerializationAllowed = 1;
		cfg1.attrs = at1;
		cfg1.numAttrs = 1;
		cudaLaunchKernelEx(&cfg1, okc::wgs_fin_k, p.ybuf, p.gpos, p.topk_w, p.out, p.xready, p.doneAs, p.M, p.topk_ids, p.lo, p.nloc, p.dbg
											 , p.rtab
#if LF_DTON
											 , p.ctr
#endif
											 );
	}
}
''',
])
RDM_PIPE_SRC = "".join([
r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DINL __device__ __forceinline__
constexpr int NKC = 64;
DINL uint4 ldw(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
		: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DINL uint4 ldb(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
		: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DINL void red4(float* p, const float v[4]) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
		:: "l"(p), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
}
DINL void l2pf(const void* p, unsigned bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
DINL uint2 ldb64(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
DINL unsigned u4c(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
struct Mul { unsigned m1, m4, m5, m8, m9, m12, mc, md, q6; };
template <int DQ>
DINL void dqA(unsigned t, unsigned r[4], const Mul& m) {
  if (DQ == 3) {
  r[0] = t & 0x81C081C0u;
  r[1] = __funnelshift_l(t, t, 10) & 0x81C081C0u;
  r[2] = __funnelshift_l(t, t, 13) & 0x81C081C0u;
  r[3] = ((t & 0x001B001Bu) * m.mc) & 0x81C081C0u;
  } else if (DQ == 2) {
  r[0] = t & 0x8E008E00u;
  r[1] = (t * m.m8) & 0x8E008E00u;
  r[2] = ((t & 0x20072007u) * m.mc) & 0x8E008E00u;
  r[3] = ((t & 0x40384038u) * m.md) & 0x8E008E00u;
  } else {
	unsigned d0, d1, d2;
	if (DQ == 0) {
	  d0 = ((t << 9) & 0x0E000E00u) | ((t << 12) & 0x80008000u);
	  d1 = ((t << 5) & 0x0E000E00u) | ((t << 8)  & 0x80008000u);
	  d2 = ((t << 1) & 0x0E000E00u) | ((t << 4)  & 0x80008000u);
	} else {
	  d0 = ((t * m.m9) & 0x0E000E00u) | ((t * m.m12) & 0x80008000u);
	  d1 = ((t * m.m5) & 0x0E000E00u) | ((t * m.m8)  & 0x80008000u);
	  d2 = ((t * m.m1) & 0x0E000E00u) | ((t * m.m4)  & 0x80008000u);
	}
	r[0] = d0; r[1] = d2; r[2] = d1;
	r[3] = ((t >> 3) & 0x0E000E00u) | (t & 0x80008000u);
  }
}
DINL unsigned sfcvt(unsigned short v) {
  unsigned r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}
DINL unsigned hmul2u(unsigned a, unsigned b) {
  __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
  return *reinterpret_cast<unsigned*>(&r);
}
DINL unsigned hlo2(unsigned s) {
  __half2 h = __low2half2(*reinterpret_cast<__half2*>(&s));
  return *reinterpret_cast<unsigned*>(&h);
}
DINL unsigned hhi2(unsigned s) {
  __half2 h = __high2half2(*reinterpret_cast<__half2*>(&s));
  return *reinterpret_cast<unsigned*>(&h);
}
DINL void mma16816(float c[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
		 unsigned b0, unsigned b1) {
  asm volatile(
	"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
	"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
	: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
	: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DINL void mma16816bf(float c[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
		  unsigned b0, unsigned b1) {
  asm volatile(
	"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
	"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
	: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
	: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DINL unsigned bmul2u(unsigned a, unsigned b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<unsigned*>(&r);
}
DINL unsigned blo2(unsigned s) {
  __nv_bfloat162 h = __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s));
  return *reinterpret_cast<unsigned*>(&h);
}
DINL unsigned bhi2(unsigned s) {
  __nv_bfloat162 h = __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s));
  return *reinterpret_cast<unsigned*>(&h);
}
DINL unsigned sfbf(unsigned w, int odd) {
  const unsigned v = odd ? __funnelshift_l(w, w, 8) : w;
  return (v & 0x0FF00FF0u) | 0x70007000u;
}
#define E_QGS 3
#define E_SGO(x) ((BF == 2) ? (((x) & 63) >> 3) * (E_QGS * 32) : (((x) & 63) >> 1) * SSTR32)
DINL unsigned q6z(unsigned x0, unsigned x1, unsigned x2) {
  return (x0 & 0x000F000Fu) | ((x1 & 0x000F000Fu) << 4) | ((x2 & 0x000F000Fu) << 8);
}
DINL unsigned q6s(int k, unsigned x0, unsigned x1, unsigned x2, unsigned z) {
  const unsigned v = k == 0 ? x0 : k == 1 ? (x0 >> 6) : k == 2 ? x1 : k == 3 ? (x1 >> 6) : k == 4 ? x2 : k == 5 ? (x2 >> 6) : k == 6 ? (z << 4) : (z >> 2);
  return (v & 0x03F003F0u) | 0x7C007C00u;
}
DINL int ld_acq(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DINL unsigned ldw32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
#define DP_RED_SSQ(p, v) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"((float*)(p)), "f"((float)(v)) : "memory")
#define PFOLD_EPS 1e-5f
#define RGX1_PDL 1
#include <cuda_bf16.h>
#include <type_traits>
constexpr int HD = 4096;
constexpr int ELMAX = 32;
constexpr int ACTMAX = 192;
constexpr int META_N = 2 + 5 * ACTMAX;
constexpr int HMAX = ELMAX;
constexpr int META_H = META_N + 1 + 3 * HMAX;
constexpr int META_T = META_H + ACTMAX;
constexpr int META_HW = 1280, HWT_VMAX = 64, HWT_NPMAX = 96;
constexpr int RW3_DW = 12;
constexpr unsigned long long RW3_TAG = 0x5Aull << 56;
DINL void st_rlx64(unsigned long long* p, unsigned long long v) {
	asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
DINL unsigned long long ld_rlx64(const unsigned long long* p) {
	unsigned long long v;
	asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
	return v;
}
template <int TG, int PD, int NW, int POOL = 0>
DINL void skc_ranges(const int* sm, int b, int grid, int wid, int& i0o, int& i1o, int& u0o, int& u1o,
					 int* ppo = nullptr) {
	constexpr int GPE = TG * (NKC / PD);
	const int n_act = sm[0];
	const int* cw = sm + 1 + 3 * ACTMAX;
	const int* cpw = sm + 1 + 4 * ACTMAX;
	const long long C = (long long)cpw[n_act] * GPE;
	auto grp_of_cost = [&](long long x) -> int {
		if (x >= C) return n_act * GPE;
''',
_MOELO_B7,
r'''		return lo * GPE + (int)(((unsigned)(x - (long long)cpw[lo] * GPE) + (unsigned)cw[lo] - 1u) / (unsigned)cw[lo]);
	};
	auto item_of_cost = [&](long long x) -> int {
		if (x >= C) return n_act * TG;
''',
_MOELO_B7,
_MOELO_B3,
r'''	const int i0 = item_of_cost(cut(b));
	const int i1 = item_of_cost(cut(b + 1));
	const long long x0 = cost_of_item(i0), x1 = cost_of_item(i1);
	int u0 = (wid == 0) ? i0 * 64 : grp_of_cost(x0 + (x1 - x0) * wid / NW) * PD;
	int u1 = (wid == NW - 1) ? i1 * 64 : grp_of_cost(x0 + (x1 - x0) * (wid + 1) / NW) * PD;
	u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
	i0o = i0; i1o = i1; u0o = u0; u1o = u1;
	if (ppo != nullptr) *ppo = pool_p;
}
DINL bool rw3_uniform(const int* sm, int& c0) {
	const int n_act = sm[0];
	const int* cw = sm + 1 + 3 * ACTMAX;
	c0 = cw[0];
	bool ok = true;
	for (int a = (int)(threadIdx.x & 31); a < n_act; a += 32) ok &= (cw[a] == c0);
	return __all_sync(0xffffffffu, ok);
}
template <int TG, int PD, int NW, int POOL>
DINL void rw3_closed(int n_act, int c0, int b, int grid, int wid, int& i0o, int& i1o, int& u0o, int& u1o, int& ppo) {
	constexpr int GPE = TG * (NKC / PD);
	const unsigned ic = (unsigned)c0 * (NKC / PD);
	const long long C = (long long)n_act * c0 * GPE;
	const int NI = n_act * TG;
	auto item_of = [&](long long x) -> int { return (x >= C) ? NI : min((int)(((unsigned)x + ic / 2) / ic), NI); };
	auto grp_of = [&](long long x) -> int {
		return (x >= C) ? n_act * GPE : (int)(((unsigned)x + (unsigned)c0 - 1u) / (unsigned)c0);
	};
	const int pool_p = POOL ? item_of(C * (1000 - POOL) / 1000) : NI;
	const long long CS = (long long)pool_p * ic;
	const long long xa = (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)b, (double)grid));
	const long long xb = (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)(b + 1), (double)grid));
	const int i0 = item_of(xa), i1 = item_of(xb);
	const long long x0 = (long long)i0 * ic, x1 = (long long)i1 * ic;
	int u0 = (wid == 0) ? i0 * 64 : grp_of(x0 + (x1 - x0) * wid / NW) * PD;
	int u1 = (wid == NW - 1) ? i1 * 64 : grp_of(x0 + (x1 - x0) * (wid + 1) / NW) * PD;
	u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
	i0o = i0; i1o = i1; u0o = u0; u1o = u1; ppo = pool_p;
}
constexpr int rw3_lg(int v) { return v <= 1 ? 0 : 1 + rw3_lg(v >> 1); }
template <int TG, int PD, int NW, int POOL = 0>
DINL void skc_ranges_wp(const int* sm, int b, int grid, int wid, int& i0o, int& i1o, int& u0o, int& u1o,
						int* ppo = nullptr) {
	constexpr int GPE = TG * (NKC / PD);
	constexpr int LG = rw3_lg(GPE);
	const int n_act = sm[0];
	if (n_act > 64) { skc_ranges<TG, PD, NW, POOL>(sm, b, grid, wid, i0o, i1o, u0o, u1o, ppo); return; }
	{
		int c0_, pp_;
		if (rw3_uniform(sm, c0_)) {
			rw3_closed<TG, PD, NW, POOL>(n_act, c0_, b, grid, wid, i0o, i1o, u0o, u1o, pp_);
			if (ppo != nullptr) *ppo = pp_;
			return;
		}
	}
	const int lane = threadIdx.x & 31;
	const int* cw = sm + 1 + 3 * ACTMAX;
	const int* cpw = sm + 1 + 4 * ACTMAX;
	const long long C = (long long)cpw[n_act] * GPE;
	const int pA = (lane < n_act) ? cpw[lane] : 0x7fffffff;
	const int pB = (lane + 32 < n_act) ? cpw[lane + 32] : 0x7fffffff;
	auto ent = [&](long long x) -> int {
		const int xq = (int)(x >> LG);
		return __popc(__ballot_sync(0xffffffffu, pA <= xq)) + __popc(__ballot_sync(0xffffffffu, pB <= xq)) - 1;
	};
	auto item_of = [&](long long x) -> int {
		const int lo = ent(min(x, C - 1));
		const unsigned ic = (unsigned)cw[lo] * (NKC / PD);
		const unsigned w = ((unsigned)(x - (long long)cpw[lo] * GPE) + ic / 2) / ic;
		const int r = lo * TG + (int)min(w, (unsigned)TG);
		return (x >= C) ? n_act * TG : r;
	};
	auto cost_of = [&](int it) -> long long {
		const int a = min(it / TG, n_act - 1);
		const long long r = (long long)cpw[a] * GPE + (long long)(it % TG) * cw[a] * (NKC / PD);
		return (it >= n_act * TG) ? C : r;
	};
	auto grp_of = [&](long long x) -> int {
		const int lo = ent(min(x, C - 1));
		const int r = lo * GPE + (int)(((unsigned)(x - (long long)cpw[lo] * GPE) + (unsigned)cw[lo] - 1u) / (unsigned)cw[lo]);
		return (x >= C) ? n_act * GPE : r;
	};
	const int pool_p = POOL ? item_of(C * (1000 - POOL) / 1000) : n_act * TG;
	const long long CS = POOL ? cost_of(pool_p) : C;
	const long long xa = (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)b, (double)grid));
	const long long xb = (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)(b + 1), (double)grid));
	const int i0 = item_of(xa), i1 = item_of(xb);
	const long long x0 = cost_of(i0), x1 = cost_of(i1);
	const int g0 = grp_of(x0 + (x1 - x0) * wid / NW), g1 = grp_of(x0 + (x1 - x0) * (wid + 1) / NW);
	int u0 = (wid == 0) ? i0 * 64 : g0 * PD;
	int u1 = (wid == NW - 1) ? i1 * 64 : g1 * PD;
	u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
	i0o = i0; i1o = i1; u0o = u0; u1o = u1;
	if (ppo != nullptr) *ppo = pool_p;
}
template <int MT, int PD, int NW, int POOL = 0>
DINL void rw3_publish_all(const int* sm, unsigned long long* desc, int grid) {
	constexpr int TG = 256 / MT;
	constexpr int GPE = TG * (NKC / PD);
	const int n_act = sm[0];
	const int* cw = sm + 1 + 3 * ACTMAX;
	const int* cpw = sm + 1 + 4 * ACTMAX;
	const long long C = (long long)cpw[n_act] * GPE;
	auto search = [&](long long x) -> int {
''',
_MOELO_B7,
r'''		return lo;
	};
	auto grp_of_cost = [&](long long x) -> int {
		if (x >= C) return n_act * GPE;
		const int lo = search(x);
		return lo * GPE + (int)(((unsigned)(x - (long long)cpw[lo] * GPE) + (unsigned)cw[lo] - 1u) / (unsigned)cw[lo]);
	};
	auto item_of_cost = [&](long long x) -> int {
		if (x >= C) return n_act * TG;
		const int lo = search(x);
''',
_MOELO_B3,
r'''	auto ent = [&](int a) -> unsigned long long {
		return RW3_TAG | (unsigned long long)((unsigned)(a & 0xFF) | ((unsigned)(sm[1 + a] & 0xFF) << 8) |
											  ((unsigned)(sm[1 + ACTMAX + a] & 0xFF) << 16) |
											  ((unsigned)(sm[1 + 2 * ACTMAX + a] & 0xFF) << 24)) |
			   ((unsigned long long)(unsigned)((sm[1 + 2 * ACTMAX + a] >> 8) & 0xFF) << 32);
	};
	for (int b = (int)threadIdx.x; b < grid; b += (int)blockDim.x) {
		const int i0 = item_of_cost(cut(b)), i1 = item_of_cost(cut(b + 1));
		const long long x0 = cost_of_item(i0), x1 = cost_of_item(i1);
		unsigned long long* d = desc + (size_t)b * RW3_DW;
		int prev = i0 * 64;
#pragma unroll 1
		for (int w = 0; w < NW; w++) {
			const int g1 = (w == NW - 1) ? i1 * 64 : grp_of_cost(x0 + (x1 - x0) * (w + 1) / NW) * PD;
			int u0 = max(prev, i0 * 64);
			const int u1 = min(max(g1, u0), i1 * 64);
			prev = g1;
			st_rlx64(d + 1 + w, RW3_TAG | ((unsigned long long)(unsigned)u1 << 24) | (unsigned long long)(unsigned)u0);
		}
		const int a0 = i0 / TG, a1 = (i1 > i0) ? min((i1 - 1) / TG, a0 + 1) : a0;
		st_rlx64(d + 9, ent(a0));
		st_rlx64(d + 10, ent(a1));
		st_rlx64(d + 11, RW3_TAG | ((unsigned long long)(unsigned)pool_p << 8) | (unsigned long long)(unsigned)(n_act & 0xFF));
		st_rlx64(d, RW3_TAG | ((unsigned long long)(unsigned)i1 << 24) | (unsigned long long)(unsigned)i0);
	}
}
struct FpNone { DINL void operator()() const {} };
template <int TG, int PD, int NW>
DINL void fp_ranges(int n_act, int b, int grid, int wid, int& u0, int& u1) {
	const unsigned NI = (unsigned)n_act * TG;
	const unsigned i0 = NI * (unsigned)b / (unsigned)grid, i1 = NI * (unsigned)(b + 1) / (unsigned)grid;
	const unsigned G = (i1 - i0) * (NKC / PD);
	const unsigned g0 = G * (unsigned)wid / NW, g1 = G * (unsigned)(wid + 1) / NW;
	u0 = (int)(i0 * 64 + g0 * PD); u1 = (int)(i0 * 64 + g1 * PD);
}
template <int TG, int PD, int NW, int POOL>
DINL void fpt_ranges(int n_act, int wtot, int wfull, int ab, int np, int wb, int wl, int b, int grid, int wid,
					 int& u0o, int& u1o, int& ppo) {
	constexpr unsigned GPE = TG * (NKC / PD), IPU = NKC / PD;
	auto divc = [&](unsigned x, unsigned c) -> unsigned { return c == 8u ? x / 8u : c == 12u ? x / 12u : x / 14u; };
	const unsigned C = (unsigned)wtot * GPE;
	auto lane_of_entry = [&](int a) -> int { return 31 - __clz(__ballot_sync(0xffffffffu, np > 0 && ab <= a)); };
	auto ent = [&](unsigned x, int& a, unsigned& cpa, unsigned& cwa) {
		const unsigned xq = x / GPE;
		const int ee = 31 - __clz(__ballot_sync(0xffffffffu, np > 0 && (unsigned)wb <= xq));
		const int abe = __shfl_sync(0xffffffffu, ab, ee), npe = __shfl_sync(0xffffffffu, np, ee);
		const int wbe = __shfl_sync(0xffffffffu, wb, ee), wle = __shfl_sync(0xffffffffu, wl, ee);
		const int p = min((int)divc(xq - (unsigned)wbe, (unsigned)wfull), npe - 1);
		a = abe + p; cpa = (unsigned)(wbe + p * wfull); cwa = (p == npe - 1) ? (unsigned)wle : (unsigned)wfull;
	};
	auto item_of = [&](unsigned x) -> int {
		int a; unsigned cpa, cwa;
		ent(min(x, C - 1), a, cpa, cwa);
		const unsigned ic = cwa * IPU;
		const unsigned w = divc((x - cpa * GPE + ic / 2) / IPU, cwa);
		return (x >= C) ? n_act * TG : a * TG + (int)min(w, (unsigned)TG);
	};
	auto cost_of = [&](int it) -> unsigned {
		const int a = min(it / TG, n_act - 1);
		const int ee = lane_of_entry(a);
		const int abe = __shfl_sync(0xffffffffu, ab, ee), npe = __shfl_sync(0xffffffffu, np, ee);
		const int wbe = __shfl_sync(0xffffffffu, wb, ee), wle = __shfl_sync(0xffffffffu, wl, ee);
		const int p = a - abe;
		const unsigned cpa = (unsigned)(wbe + p * wfull), cwa = (p == npe - 1) ? (unsigned)wle : (unsigned)wfull;
		return (it >= n_act * TG) ? C : cpa * GPE + (unsigned)(it % TG) * cwa * IPU;
	};
	auto grp_of = [&](unsigned x) -> int {
		int a; unsigned cpa, cwa;
		ent(min(x, C - 1), a, cpa, cwa);
		return (x >= C) ? n_act * (int)GPE : a * (int)GPE + (int)divc(x - cpa * GPE + cwa - 1u, cwa);
	};
	const int pool_p = POOL ? item_of((unsigned)((unsigned long long)C * (1000 - POOL) / 1000)) : n_act * TG;
	const unsigned CS = POOL ? cost_of(pool_p) : C;
	const unsigned xa = CS * (unsigned)b / (unsigned)grid, xb = CS * (unsigned)(b + 1) / (unsigned)grid;
	const int i0 = item_of(xa), i1 = item_of(xb);
	const unsigned x0 = cost_of(i0), x1 = cost_of(i1);
	const int g0 = grp_of(x0 + (x1 - x0) * (unsigned)wid / NW), g1 = grp_of(x0 + (x1 - x0) * (unsigned)(wid + 1) / NW);
	int u0 = (wid == 0) ? i0 * 64 : g0 * PD;
	int u1 = (wid == NW - 1) ? i1 * 64 : g1 * PD;
	u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
	u0o = u0; u1o = u1; ppo = pool_p;
}
template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int FUSE,
		  int BPF, int WD = 0, int PF = 0, typename LATE = FpNone>
DINL void rg_body(
	const uint4* __restrict__ codes, const uint4* __restrict__ sfs, const float* __restrict__ gs,
	const float* __restrict__ pw, const int* __restrict__ tok_of_slot,
	const __half* __restrict__ bsrc, __half* __restrict__ dst, float* __restrict__ part,
	int* __restrict__ tcnt, float* __restrict__ ssq, const Mul& mul, int cwp,
	const __half* __restrict__ zrow, const int* sm, float* skp, int* su0, int* su1, int* sci,
	const int* done, unsigned long long* __restrict__ desc = nullptr, const int* __restrict__ meta_g = nullptr,
	const int* __restrict__ hcnt = nullptr, int hneed = 0, LATE late = LATE{}, int fp_nact = 0, int fp_ab = 0,
	int fp_np = 0, int fp_ls = 0, int fp_wb = 0, int fp_wl = 0, int fp_wtot = 0, int fp_wfull = 0, const float* sgsa = nullptr, const float* spwp = nullptr,
	const float* pssq = nullptr, int pntok = 0) {
	constexpr int TG = (KIND == 1 ? 512 : 256) / MT;
	constexpr int CSTR = MT * 32, SSTR = MT * 8;
	constexpr int ISTR_C = NKC * CSTR, ISTR_S = (NKC / 2) * SSTR;
	static_assert(BF != 2 || (MT == 1 && PD == 8), "q6 scales: MT 1, PD 8");
	constexpr int SSTR32 = MT * 32, ISTR_S32 = (BF == 2) ? (NKC / 8) * E_QGS * 32 : (NKC / 2) * SSTR32;
	constexpr int SQW = (BF == 2) ? 3 : PD / 2;
	constexpr float GSF = BF ? 128.f : 16384.f;
	const unsigned* sfs32 = reinterpret_cast<const unsigned*>(sfs);
	constexpr int GPE = TG * (NKC / PD);
	const int n_act = (FUSE == 8) ? fp_nact : sm[0];
	const int* cw = sm + 1 + 3 * ACTMAX;
	const int* cpw = sm + 1 + 4 * ACTMAX;
	const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
	const int g = lane >> 2, c = lane & 3;
	const long long nwt = (long long)gridDim.x * NW;
	const long long gw = (long long)blockIdx.x * NW + wid;
	const long long C = (long long)cpw[n_act] * GPE;
	auto grp_of_cost = [&](long long x) -> int {
		if (x >= C) return n_act * GPE;
''',
_MOELO_B7,
r'''		return lo * GPE + (int)(((unsigned)(x - (long long)cpw[lo] * GPE) + (unsigned)cw[lo] - 1u) / (unsigned)cw[lo]);
	};
	int u0, u1;
	constexpr int POOL = (WD >= 100) ? WD : 0;
	int pool_p = 0;
	constexpr int SKP = SKC ? MT * NTMAX * 128 : 1;
	if (SKC) {
		auto item_of_cost = [&](long long x) -> int {
			if (x >= C) return n_act * TG;
			int lo = 0, hi = n_act - 1;
			while (lo < hi) {
				const int mid = (lo + hi + 1) >> 1;
				if ((long long)cpw[mid] * GPE <= x) lo = mid; else hi = mid - 1;
			}
			const unsigned ic = (unsigned)cw[lo] * (NKC / PD);
			const unsigned w = ((unsigned)(x - (long long)cpw[lo] * GPE) + ic / 2) / ic;
			return lo * TG + (int)min(w, (unsigned)TG);
		};
		auto cost_of_item = [&](int it) -> long long {
			if (it >= n_act * TG) return C;
			const int a = it / TG;
			return (long long)cpw[a] * GPE + (long long)(it % TG) * cw[a] * (NKC / PD);
		};
		pool_p = POOL ? item_of_cost(C * (1000 - POOL) / 1000) : n_act * TG;
		const long long CS = POOL ? cost_of_item(pool_p) : C;
		auto cut = [&](int b) -> long long {
			if (WD <= 1 || POOL) return (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)b, (double)gridDim.x));
			const int h = gridDim.x / 2;
			const long long ws = (b <= h) ? (long long)b * (1000 + WD)
										  : (long long)h * (1000 + WD) + (long long)(b - h) * (1000 - WD);
			const long long wt = (long long)h * (1000 + WD) + (long long)(gridDim.x - h) * (1000 - WD);
			return C * ws / wt;
		};
		if constexpr (FUSE == 4 && KIND == 2) {
			u0 = su0[wid]; u1 = su1[wid];
			pool_p = sci[1];
		} else if constexpr (FUSE == 8 && KIND == 1) {
			if constexpr (NTMAX == 1 && POOL == 0)
				fp_ranges<TG, PD, NW>(n_act, max((int)blockIdx.x - 1, 0), (int)gridDim.x - 1, wid, u0, u1);
			else
				fpt_ranges<TG, PD, NW, POOL>(n_act, fp_wtot, fp_wfull, fp_ab, fp_np, fp_wb, fp_wl,
											 max((int)blockIdx.x - 1, 0), (int)gridDim.x - 1, wid, u0, u1, pool_p);
			if (blockIdx.x == 0) { u0 = 0; u1 = 0; }
			if (lane == 0) { su0[wid] = u0; su1[wid] = u1; }
		} else if constexpr (FUSE == 4 && KIND == 1) {
			int i0_, i1_;
			skc_ranges_wp<TG, PD, NW, POOL>(sm, max((int)blockIdx.x - 1, 0), (int)gridDim.x - 1, wid, i0_, i1_, u0, u1,
											&pool_p);
			if (blockIdx.x == 0) { u0 = 0; u1 = 0; }
			if (lane == 0) { su0[wid] = u0; su1[wid] = u1; }
		} else {
		const int bp = (WD == 1) ? (int)(((long long)blockIdx.x * 97) % gridDim.x) : (int)blockIdx.x;
		const int i0 = item_of_cost(cut(bp));
		const int i1 = item_of_cost(cut(bp + 1));
		if (FUSE == 1 && threadIdx.x == 0) { sci[0] = i0; sci[1] = i1; }
		const long long x0 = cost_of_item(i0), x1 = cost_of_item(i1);
		u0 = (wid == 0) ? i0 * 64 : grp_of_cost(x0 + (x1 - x0) * wid / NW) * PD;
		u1 = (wid == NW - 1) ? i1 * 64 : grp_of_cost(x0 + (x1 - x0) * (wid + 1) / NW) * PD;
		u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
		if (lane == 0) { su0[wid] = u0; su1[wid] = u1; }
		}
	} else {
		u0 = grp_of_cost(C * gw / nwt) * PD; u1 = grp_of_cost(C * (gw + 1) / nwt) * PD;
		if (u0 >= u1) return;
	}
	auto cbase = [&](int item) {
		return codes + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_C + lane;
	};
	auto sbase = [&](int item) {
		return sfs + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_S + g;
	};
	auto sbase32 = [&](int item) {
		return sfs32 + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_S32 + lane;
	};
	uint4 wq[PD][MT];
	uint4 sq[PD / 2][MT];
	unsigned sq32[PD / 2][MT];
	auto ring_fill = [&](int ua) {
		const uint4* cb = cbase(ua >> 6) + (ua & 63) * CSTR;
#pragma unroll
		for (int p = 0; p < PD; p++)
#pragma unroll
			for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(cb + p * CSTR + mt * 32);
		if (BF) {
			const unsigned* sb = sbase32(ua >> 6) + E_SGO(ua);
#pragma unroll
			for (int p = 0; p < SQW; p++)
#pragma unroll
				for (int mt = 0; mt < MT; mt++) sq32[p][mt] = ldw32(sb + p * SSTR32 + mt * 32);
		} else {
			const uint4* sb = sbase(ua >> 6) + ((ua & 63) >> 1) * SSTR;
#pragma unroll
			for (int p = 0; p < PD / 2; p++)
#pragma unroll
				for (int mt = 0; mt < MT; mt++) sq[p][mt] = ldw(sb + p * SSTR + mt * 8);
		}
	};
	if constexpr (FUSE == 8 && KIND == 1) {
		if constexpr (PF == 2) {
#pragma unroll
			for (int p = 0; p < PD; p++)
#pragma unroll
				for (int mt = 0; mt < MT; mt++) wq[p][mt] = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
			for (int p = 0; p < PD / 2; p++)
#pragma unroll
				for (int mt = 0; mt < MT; mt++) sq32[p][mt] = 0u;
		} else
		if (u0 < u1) {
			const int it0 = u0 >> 6;
			const int ex = fp_ls + 31 - __clz(__ballot_sync(0xffffffffu, fp_np > 0 && fp_ab <= it0 / TG));
			const uint4* cb = codes + ((size_t)ex * TG + (it0 % TG)) * ISTR_C + lane + (u0 & 63) * CSTR;
#pragma unroll
			for (int p = 0; p < PD; p++)
#pragma unroll
				for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(cb + p * CSTR + mt * 32);
			const unsigned* sb = sfs32 + ((size_t)ex * TG + (it0 % TG)) * ISTR_S32 + lane + E_SGO(u0);
#pragma unroll
			for (int p = 0; p < SQW; p++)
#pragma unroll
				for (int mt = 0; mt < MT; mt++) sq32[p][mt] = ldw32(sb + p * SSTR32 + mt * 32);
		}
	} else
	if (u0 < u1) {
		const uint4* cb = cbase(u0 >> 6) + (u0 & 63) * CSTR;
#pragma unroll
		for (int p = 0; p < PD; p++)
#pragma unroll
			for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(cb + p * CSTR + mt * 32);
		if (BF) {
			const unsigned* sb = sbase32(u0 >> 6) + E_SGO(u0);
#pragma unroll
			for (int p = 0; p < SQW; p++)
#pragma unroll
				for (int mt = 0; mt < MT; mt++) sq32[p][mt] = ldw32(sb + p * SSTR32 + mt * 32);
		} else {
			const uint4* sb = sbase(u0 >> 6) + ((u0 & 63) >> 1) * SSTR;
#pragma unroll
			for (int p = 0; p < PD / 2; p++)
#pragma unroll
				for (int mt = 0; mt < MT; mt++) sq[p][mt] = ldw(sb + p * SSTR + mt * 8);
		}
	}
	if constexpr (FUSE == 8 && KIND == 1) {
		late();
		if (blockIdx.x == 0) rw3_publish_all<MT, PD, NW, POOL>(sm, desc, (int)gridDim.x);
	}
	if constexpr (FUSE == 4 && KIND == 1) {
		if (blockIdx.x == 0) rw3_publish_all<MT, PD, NW, POOL>(sm, desc, (int)gridDim.x);
	}
	if (PDL && ((KIND == 2 && (FUSE == 0 || FUSE == 4)) || (RGX1_PDL && KIND == 1 && FUSE == 8)))
		asm volatile("griddepcontrol.wait;" ::: "memory");
	float* pfw_p = nullptr;
	if constexpr (KIND == 1 && FUSE == 8 && PF) {
		__shared__ float pfw_s[NW][32];
		pfw_p = &pfw_s[0][0];
		if (pssq != nullptr && lane < pntok) {
			const unsigned d_ = (unsigned)__cvta_generic_to_shared(&pfw_s[wid][lane]);
			asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d_), "l"(pssq + lane) : "memory");
		}
	}
	if constexpr (FUSE == 5 && KIND == 2) { while (ld_acq(hcnt) < hneed) __nanosleep(32); }
	if constexpr (FUSE == 4 && KIND == 2) asm volatile("griddepcontrol.launch_dependents;");
	int pf_item = -1;
	int ready_a = -1;
	const uint4* pf_c = codes;
	const uint4* pf_s = sfs;
	const unsigned* pf_s32 = sfs32;
	float acc[MT][NTMAX][4];
	float acc1[MT][NTMAX][4];
#pragma unroll
	for (int mt = 0; mt < MT; mt++)
#pragma unroll
		for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
			for (int j = 0; j < 4; j++) acc1[mt][nt][j] = 0.f;
	const uint4* brow[NTMAX];
	int cur_item = -1, cnt = 0, off = 0, NT = 1;
	float gsc = 0.f;
	const uint4* bs4 = reinterpret_cast<const uint4*>(bsrc);
	const uint4* zr4 = reinterpret_cast<const uint4*>(zrow) + c * 2;
	auto body = [&](auto ntc, int u) {
		constexpr int NTc = decltype(ntc)::value;
		constexpr bool STEPB = (NTc > 2);
		const int kc0 = u & 63;
		const uint4* bb[NTc];
#pragma unroll
		for (int nt = 0; nt < NTc; nt++) bb[nt] = brow[nt] + kc0 * 8;
		const bool rf = (u + PD < u1);
		constexpr bool LEANR = (POOL == 0 || FUSE == 5);
		const uint4* wbase = (LEANR && !rf) ? codes + lane : pf_c + ((u + PD) & 63) * CSTR;
		const uint4* sbase_ = (LEANR && !rf) ? sfs + g : pf_s + (((u + PD) & 63) >> 1) * SSTR;
		const unsigned* sbase32_ = (LEANR && !rf) ? sfs32 + lane : pf_s32 + E_SGO(u + PD);
		constexpr int NCH = STEPB ? 1 : NTc;
		uint4 bnx[NCH][2];
		unsigned zq[MT];
#pragma unroll
		for (int p = 0; p < PD; p++) {
			uint4 bq[NCH][2];
			if (!STEPB) {
				if (BPF) {
					if (p == 0) {
#pragma unroll
						for (int nt = 0; nt < NCH; nt++) {
							bnx[nt][0] = ldb(bb[nt]);
							bnx[nt][1] = ldb(bb[nt] + 1);
						}
					}
#pragma unroll
					for (int nt = 0; nt < NCH; nt++) { bq[nt][0] = bnx[nt][0]; bq[nt][1] = bnx[nt][1]; }
					if (p + 1 < PD) {
#pragma unroll
						for (int nt = 0; nt < NCH; nt++) {
							bnx[nt][0] = ldb(bb[nt] + (p + 1) * 8);
							bnx[nt][1] = ldb(bb[nt] + (p + 1) * 8 + 1);
						}
					}
				} else {
#pragma unroll
				for (int nt = 0; nt < NCH; nt++) {
					bq[nt][0] = ldb(bb[nt] + p * 8);
					bq[nt][1] = ldb(bb[nt] + p * 8 + 1);
				}
				}
			}
			unsigned bsl[BF ? MT : 1], bsh[BF ? MT : 1];
			if (BF) {
#pragma unroll
				for (int mt = 0; mt < MT; mt++) {
					if (BF == 2 && p == 0) zq[mt] = q6z(sq32[0][mt], sq32[1][mt], sq32[2 % (PD / 2)][mt]);
					const unsigned S = (BF == 2) ? q6s(p, sq32[0][mt], sq32[1][mt], sq32[2 % (PD / 2)][mt], zq[mt]) : sfbf(sq32[p >> 1][mt], p & 1);
					bsl[mt] = blo2(S); bsh[mt] = bhi2(S);
				}
			}
#pragma unroll
			for (int b = 0; b < 4; b++) {
				uint2 bs[STEPB ? NTc : 1];
				if (STEPB) {
#pragma unroll
					for (int nt = 0; nt < NTc; nt++)
						bs[nt] = ldb64(reinterpret_cast<const uint2*>(bb[nt] + p * 8) + b);
				}
#pragma unroll
				for (int mt = 0; mt < MT; mt++) {
					const unsigned t = u4c(wq[p][mt], b);
					unsigned a0, a1, a2, a3;
					if (BF) {
						unsigned d[4];
						dqA<3>(t, d, mul);
						a0 = bmul2u(d[0], bsl[BF ? mt : 0]); a1 = bmul2u(d[1], bsh[BF ? mt : 0]);
						a2 = bmul2u(d[2], bsl[BF ? mt : 0]); a3 = bmul2u(d[3], bsh[BF ? mt : 0]);
					} else {
					const unsigned s16 = u4c(sq[p >> 1][mt], (p & 1) * 2 + (b >> 1));
					unsigned d[4];
					dqA<2>(t, d, mul);
					const unsigned s2 = sfcvt((unsigned short)(s16 >> ((b & 1) * 16)));
					const unsigned sl = hlo2(s2), sh = hhi2(s2);
					a0 = hmul2u(d[0], sl); a1 = hmul2u(d[1], sh);
					a2 = hmul2u(d[2], sl); a3 = hmul2u(d[3], sh);
					}
#pragma unroll
					for (int nt = 0; nt < NTc; nt++) {
						unsigned b0, b1;
						if (STEPB) {
							b0 = bs[STEPB ? nt : 0].x;
							b1 = bs[STEPB ? nt : 0].y;
						} else {
							const uint4& bv = bq[STEPB ? 0 : nt][b >> 1];
							b0 = (b & 1) ? bv.z : bv.x;
							b1 = (b & 1) ? bv.w : bv.y;
						}
						if (BF) mma16816bf((b & 1) ? acc1[mt][nt] : acc[mt][nt], a0, a1, a2, a3, b0, b1);
						else mma16816((b & 1) ? acc1[mt][nt] : acc[mt][nt], a0, a1, a2, a3, b0, b1);
					}
				}
			}
			if (LEANR || rf) {
#pragma unroll
				for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(wbase + p * CSTR + mt * 32);
				if (p & 1) {
					if (BF) {
						if (BF != 2 || (p >> 1) < 3 || E_QGS == 4) {
#pragma unroll
						for (int mt = 0; mt < MT; mt++)
							sq32[p >> 1][mt] = ldw32(sbase32_ + (p >> 1) * SSTR32 + mt * 32);
						}
					} else {
#pragma unroll
					for (int mt = 0; mt < MT; mt++)
						sq[p >> 1][mt] = ldw(sbase_ + (p >> 1) * SSTR + mt * 8);
					}
				}
			}
		}
	};
	int pend0 = -1, pend1 = -1, pov0 = 0, pov1 = 0;
	auto epi = [&](int item) {
		const int a = item / TG, tg = item % TG;
		const int cnt_e = sm[1 + ACTMAX + a], off_e = sm[1 + 2 * ACTMAX + a];
		const int nte = (cnt_e + 7) >> 3;
		const float gs_e = (sgsa != nullptr) ? sgsa[sm[1 + a]] : gs[sm[1 + a]] * GSF;
		if (KIND == 1) {
			float rqa_[NTMAX][2];
			if constexpr (FUSE == 8 && PF) {
				if (pssq != nullptr) { asm volatile("cp.async.wait_all;" ::: "memory"); __syncwarp(); }
			}
#pragma unroll
			for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
				for (int l = 0; l < 2; l++) {
					rqa_[nt][l] = 1.f;
					if constexpr (FUSE == 8 && PF) {
						if (pssq != nullptr && nt < nte) {
							const int pq_ = nt * 8 + 2 * c + l;
							const int tq_ = (pq_ < cnt_e) ? tok_of_slot[off_e + pq_] : 0;
							rqa_[nt][l] = rsqrtf(pfw_p[wid * 32 + (tq_ & 31)] * (1.f / HD) + PFOLD_EPS);
						}
					}
				}
#pragma unroll
			for (int mt = 0; mt < MT; mt++) {
				const int T = tg * MT + mt;
				const int nb = (T >> 3) * 64 + (g >> 1) * 16 + ((T >> 1) & 3) * 4 + (T & 1) * 2 + (g & 1);
#pragma unroll
				for (int nt = 0; nt < NTMAX; nt++)
					if (nt < nte) {
#pragma unroll
						for (int l = 0; l < 2; l++) {
							const int pos = nt * 8 + 2 * c + l;
							if (pos < cnt_e) {
								const float hg = (FUSE == 8 && PF) ? acc[mt][nt][l] * gs_e * rqa_[nt][l] : acc[mt][nt][l] * gs_e,
											hu = (FUSE == 8 && PF) ? acc[mt][nt][2 + l] * gs_e * rqa_[nt][l] : acc[mt][nt][2 + l] * gs_e;
								const float v = hg / (1.f + __expf(-hg)) * hu;
								if (BF)
									reinterpret_cast<__nv_bfloat16*>(dst)[(size_t)(off_e + pos) * HD + T * 8 + g] =
										__float2bfloat16_rn(v);
								else
								dst[(size_t)(off_e + pos) * HD + nb] = __float2half_rn(v);
							}
						}
					}
			}
		} else {
			float ssl[NTMAX][2];
#pragma unroll
			for (int nt = 0; nt < NTMAX; nt++) { ssl[nt][0] = 0.f; ssl[nt][1] = 0.f; }
#pragma unroll
			for (int mt = 0; mt < MT; mt++) {
				const int R0 = (tg * MT + mt) * 16 + g, R1 = R0 + 8;
				const float p0 = ((spwp != nullptr) ? spwp[R0] : pw[R0]) * gs_e, p1 = ((spwp != nullptr) ? spwp[R1] : pw[R1]) * gs_e;
#pragma unroll
				for (int nt = 0; nt < NTMAX; nt++)
					if (nt < nte) {
#pragma unroll
						for (int l = 0; l < 2; l++) {
							const int pos = nt * 8 + 2 * c + l;
							const float z0 = acc[mt][nt][l] * p0, z1 = acc[mt][nt][2 + l] * p1;
							if (pos < cnt_e) {
								if (BF) {
									__nv_bfloat16* db = reinterpret_cast<__nv_bfloat16*>(dst);
									db[(size_t)(off_e + pos) * HD + R0] = __float2bfloat16_rn(z0);
									db[(size_t)(off_e + pos) * HD + R1] = __float2bfloat16_rn(z1);
								} else {
								dst[(size_t)(off_e + pos) * HD + R0] = __float2half_rn(z0);
								dst[(size_t)(off_e + pos) * HD + R1] = __float2half_rn(z1);
								}
							}
							ssl[nt][l] += z0 * z0 + z1 * z1;
						}
					}
			}
#pragma unroll
			for (int nt = 0; nt < NTMAX; nt++)
				if (nt < nte) {
#pragma unroll
					for (int l = 0; l < 2; l++) {
						float v = ssl[nt][l];
						v += __shfl_xor_sync(0xffffffffu, v, 4);
						v += __shfl_xor_sync(0xffffffffu, v, 8);
						v += __shfl_xor_sync(0xffffffffu, v, 16);
						const int pos = nt * 8 + 2 * c + l;
						if (g == 0 && pos < cnt_e) DP_RED_SSQ(ssq + off_e + pos, v);
					}
				}
		}
	};
	auto epiZ = [&](int item) {
		const int a = item / TG, tg = item % TG;
		const int cnt_e = sm[1 + ACTMAX + a], off_e = sm[1 + 2 * ACTMAX + a];
		const int nte = (cnt_e + 7) >> 3;
		const float gs_e = (sgsa != nullptr) ? sgsa[sm[1 + a]] : gs[sm[1 + a]] * GSF;
		const int k = g & 3;
		float* zf = reinterpret_cast<float*>(dst);
#pragma unroll
		for (int mt = 0; mt < MT; mt++) {
			const int R0 = (tg * MT + mt) * 16 + g;
			const float p0 = pw[R0] * gs_e, p1 = pw[R0 + 8] * gs_e;
#pragma unroll
			for (int nt = 0; nt < NTMAX; nt++)
				if (nt < nte) {
					float a0 = acc[mt][nt][0] * p0, a1 = acc[mt][nt][1] * p0;
					float a2 = acc[mt][nt][2] * p1, a3 = acc[mt][nt][3] * p1;
					{
						const float s0 = (k & 2) ? a0 : a2, s1 = (k & 2) ? a1 : a3;
						const float r0 = __shfl_xor_sync(0xffffffffu, s0, 8);
						const float r1 = __shfl_xor_sync(0xffffffffu, s1, 8);
						if (k & 2) { a0 = r0; a1 = r1; } else { a2 = r0; a3 = r1; }
					}
					{
						const float s0 = (k & 1) ? a0 : a1, s1 = (k & 1) ? a2 : a3;
						const float r0 = __shfl_xor_sync(0xffffffffu, s0, 4);
						const float r1 = __shfl_xor_sync(0xffffffffu, s1, 4);
						if (k & 1) { a0 = r0; a2 = r1; } else { a1 = r0; a3 = r1; }
					}
					const int pos = nt * 8 + 2 * c + (k & 1);
					if (pos < cnt_e) {
						const float v[4] = {a0, a1, a2, a3};
						red4(zf + (size_t)(off_e + pos) * HD + (tg * MT + mt) * 16 + (k >> 1) * 8 + (g & 4), v);
					}
				}
		}
	};
#pragma unroll 1
	for (int u = u0; u < u1; u += PD) {
		const int item = u >> 6;
		if (item != cur_item) {
			cur_item = item;
			const int a = item / TG;
			if (FUSE == 2 && a != ready_a) {
				while (ld_acq(done + a) < 512 / MT) __nanosleep(32);
				ready_a = a;
			}
			cnt = sm[1 + ACTMAX + a];
			off = sm[1 + 2 * ACTMAX + a];
			NT = (cnt + 7) >> 3;
			gsc = gs[sm[1 + a]] * GSF;
#pragma unroll
			for (int nt = 0; nt < NTMAX; nt++) {
				const int pos = nt * 8 + g;
				brow[nt] = (pos < cnt)
					? bs4 + (size_t)(KIND == 1 ? tok_of_slot[off + pos] : off + pos) * (HD / 8) + c * 2
					: zr4;
			}
#pragma unroll
			for (int mt = 0; mt < MT; mt++)
#pragma unroll
				for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
					for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
		}
		if (L2P > 0 && lane == 0 && u + L2P < u1) {
			const int up = u + L2P, ip = up >> 6;
			l2pf(cbase(ip) - lane + (up & 63) * CSTR, PD * CSTR * 16);
			l2pf(sbase(ip) - g + ((up & 63) >> 1) * SSTR, (PD / 2) * SSTR * 16);
		}
		const int un = u + PD;
		if (un < u1 && (un >> 6) != pf_item) {
			pf_item = un >> 6;
			pf_c = cbase(pf_item);
			if (BF) pf_s32 = sbase32(pf_item);
			else pf_s = sbase(pf_item);
		}
		if (NTMAX == 1 || NT == 1) body(std::integral_constant<int, 1>{}, u);
		else if (NTMAX == 2 || NT == 2) body(std::integral_constant<int, (NTMAX > 1 ? 2 : 1)>{}, u);
		else body(std::integral_constant<int, (NTMAX > 2 ? 4 : 1)>{}, u);
#pragma unroll
		for (int mt = 0; mt < MT; mt++)
#pragma unroll
			for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
				for (int j = 0; j < 4; j++) { acc[mt][nt][j] += acc1[mt][nt][j]; acc1[mt][nt][j] = 0.f; }
		if (((u + PD) & 63) != 0 && u + PD < u1) continue;
		if (ZF && KIND == 2) {
			epiZ(item);
#pragma unroll
			for (int mt = 0; mt < MT; mt++)
#pragma unroll
				for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
					for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
			continue;
		}
		const int istart = item << 6;
		if (istart >= u0 && istart + 64 <= u1) {
			epi(item);
			continue;
		}
		if (SKC) {
			float* q = skp + ((SKC ? wid : 0) * 2 + (istart < u0 ? 0 : 1)) * SKP + lane * 4;
#pragma unroll
			for (int mt = 0; mt < MT; mt++)
#pragma unroll
				for (int nt = 0; nt < NTMAX; nt++)
					if (nt < NT)
						*reinterpret_cast<float4*>(q + (mt * NTMAX + nt) * 128) =
							make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
			continue;
		}
		float* pp = part + ((size_t)item * (MT * NTMAX * 32) + lane) * 4;
#pragma unroll
		for (int mt = 0; mt < MT; mt++)
#pragma unroll
			for (int nt = 0; nt < NTMAX; nt++)
				if (nt < NT) red4(pp + (mt * NTMAX + nt) * 128, acc[mt][nt]);
		const int ov = min(u1, istart + 64) - max(u0, istart);
		if (istart < u0) { pend0 = item; pov0 = ov; } else { pend1 = item; pov1 = ov; }
	}
	if (SKC) {
		__syncthreads();
		if (u0 < u1 && (u0 & 63) != 0 && ((u0 >> 6) << 6) + 64 <= u1) {
			const int item = u0 >> 6, istart = item << 6;
			const int ntk = (sm[1 + ACTMAX + item / TG] + 7) >> 3;
#pragma unroll
			for (int mt = 0; mt < MT; mt++)
#pragma unroll
				for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
					for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
			for (int w = wid; w >= 0; w--) {
				const int a0 = su0[w], a1 = su1[w];
				if (a0 >= a1) continue;
				if (a1 <= istart) break;
				const float* q = skp + ((SKC ? w : 0) * 2 + (istart < a0 ? 0 : 1)) * SKP + lane * 4;
#pragma unroll
				for (int mt = 0; mt < MT; mt++)
#pragma unroll
					for (int nt = 0; nt < NTMAX; nt++)
						if (nt < ntk) {
							const float4 v = *reinterpret_cast<const float4*>(q + (mt * NTMAX + nt) * 128);
							acc[mt][nt][0] += v.x; acc[mt][nt][1] += v.y; acc[mt][nt][2] += v.z; acc[mt][nt][3] += v.w;
						}
			}
			epi(item);
		}
		if (POOL) {
			constexpr int UPW = NKC / NW;
			int* qc = const_cast<int*>(done);
			const int NI = n_act * TG;
			if constexpr (FUSE == 4 && KIND == 2) {
				int* smw = const_cast<int*>(sm);
				for (int a = pool_p / TG + (int)threadIdx.x; a < n_act; a += NW * 32) {
					smw[1 + a] = __ldcg(meta_g + 1 + a);
					smw[1 + ACTMAX + a] = __ldcg(meta_g + 1 + ACTMAX + a);
					smw[1 + 2 * ACTMAX + a] = __ldcg(meta_g + 1 + 2 * ACTMAX + a);
				}
			}
			for (;;) {
				__syncthreads();
				if (threadIdx.x == 0) sci[0] = pool_p + atomicAdd(qc, 1);
				__syncthreads();
				const int it = sci[0];
				if (it >= NI) break;
				u0 = it * 64 + wid * UPW;
				u1 = u0 + UPW;
				ring_fill(u0);
				{
					const int a = it / TG;
					cnt = sm[1 + ACTMAX + a];
					off = sm[1 + 2 * ACTMAX + a];
					NT = (cnt + 7) >> 3;
#pragma unroll
					for (int nt = 0; nt < NTMAX; nt++) {
						const int pos = nt * 8 + g;
						brow[nt] = (pos < cnt)
							? bs4 + (size_t)(KIND == 1 ? tok_of_slot[off + pos] : off + pos) * (HD / 8) + c * 2
							: zr4;
					}
#pragma unroll
					for (int mt = 0; mt < MT; mt++)
#pragma unroll
						for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
							for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
					pf_c = cbase(it);
					if (BF) pf_s32 = sbase32(it); else pf_s = sbase(it);
				}
#pragma unroll 1
				for (int u = u0; u < u1; u += PD) {
					if (NTMAX == 1 || NT == 1) body(std::integral_constant<int, 1>{}, u);
					else if (NTMAX == 2 || NT == 2) body(std::integral_constant<int, (NTMAX > 1 ? 2 : 1)>{}, u);
					else body(std::integral_constant<int, (NTMAX > 2 ? 4 : 1)>{}, u);
#pragma unroll
								for (int mt = 0; mt < MT; mt++)
#pragma unroll
									for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
										for (int j = 0; j < 4; j++) { acc[mt][nt][j] += acc1[mt][nt][j]; acc1[mt][nt][j] = 0.f; }
				}
				float* q = skp + (wid * 2) * SKP + lane * 4;
#pragma unroll
				for (int mt = 0; mt < MT; mt++)
#pragma unroll
					for (int nt = 0; nt < NTMAX; nt++)
						if (nt < NT)
							*reinterpret_cast<float4*>(q + (mt * NTMAX + nt) * 128) =
								make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
				__syncthreads();
				if (wid == 0) {
#pragma unroll
					for (int mt = 0; mt < MT; mt++)
#pragma unroll
						for (int nt = 0; nt < NTMAX; nt++)
							if (nt < NT) {
								float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
								for (int w = 0; w < NW; w++) {
									const float4 x4 = *reinterpret_cast<const float4*>(
										skp + (w * 2) * SKP + lane * 4 + (mt * NTMAX + nt) * 128);
									v.x += x4.x; v.y += x4.y; v.z += x4.z; v.w += x4.w;
								}
								acc[mt][nt][0] = v.x; acc[mt][nt][1] = v.y; acc[mt][nt][2] = v.z; acc[mt][nt][3] = v.w;
							}
					epi(it);
				}
			}
		}
		return;
	}
	if (pend0 < 0 && pend1 < 0) return;
	__threadfence();
	__syncwarp();
	int old0 = 0, old1 = 0;
	if (lane == 0) {
		if (pend0 >= 0) old0 = atomicAdd(tcnt + pend0, pov0);
		if (pend1 >= 0) old1 = atomicAdd(tcnt + pend1, pov1);
	}
	old0 = __shfl_sync(0xffffffffu, old0, 0);
	old1 = __shfl_sync(0xffffffffu, old1, 0);
	const bool last0 = pend0 >= 0 && old0 + pov0 == 64, last1 = pend1 >= 0 && old1 + pov1 == 64;
	if (!last0 && !last1) return;
	__threadfence();
#pragma unroll
	for (int k = 0; k < 2; k++) {
		if (!(k ? last1 : last0)) continue;
		const int item = k ? pend1 : pend0;
		const int a = item / TG;
		const int ntk = (sm[1 + ACTMAX + a] + 7) >> 3;
		float* pp = part + ((size_t)item * (MT * NTMAX * 32) + lane) * 4;
#pragma unroll
		for (int mt = 0; mt < MT; mt++)
#pragma unroll
			for (int nt = 0; nt < NTMAX; nt++)
				if (nt < ntk) {
					float* q = pp + (mt * NTMAX + nt) * 128;
#pragma unroll
					for (int j = 0; j < 4; j++) {
						acc[mt][nt][j] = __ldcg(q + j);
						__stcg(q + j, 0.f);
					}
				}
		if (lane == 0) tcnt[item] = 0;
		epi(item);
	}
}
static Mul mk_mul(int bf = 0) { return Mul{2u, 16u, 32u, 8u, 512u, 4096u, bf ? 0x1084u : 0x204u, 0x42u, 0x7C007C00u}; }
''',
])
_MH6_CUDA = "".join([
r'''#define DP_RED_SSQ(p, v) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"((float*)(p)), "f"((float)(v)) : "memory")
constexpr int HW_VMAX = 64;
''',
])
_RW3_SRC_T0 = Template(r'''template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int BPF,
		 int WD, int QRM = 1>
${V0}	const uint4* __restrict__ codes, const uint4* __restrict__ sfs, const float* __restrict__ gs,
	const float* __restrict__ pw, const int* __restrict__ ids, int* __restrict__ meta, int* __restrict__ sor,
	float* __restrict__ ssq, unsigned long long* __restrict__ desc, const __half* __restrict__ bsrc,
	__half* __restrict__ dst, float* __restrict__ part, int* __restrict__ tcnt, Mul mul, int cwp,
${V1}	constexpr int POOL = (WD >= 100) ? WD : 0;
	constexpr int SKP = SKC ? MT * NTMAX * 128 : 1;
	constexpr int TG2 = 256 / MT;
	__shared__ int sm[META_H];
	__shared__ int stos[KIND == 1 ? NW * 32 * QRM : 1];
	__shared__ __align__(16) float skp[SKC ? NW : 1][2][SKP];
	__shared__ int su0[SKC ? NW : 1], su1[SKC ? NW : 1];
	__shared__ int sgrab[2];
	__shared__ unsigned long long dw[KIND == 2 ? RW3_DW : 1];
	const int tid = threadIdx.x;
	constexpr bool EP2ON = (POOL > 0);
	__shared__ float sgsa[256];
	__shared__ __align__(16) float spw[(EP2ON && KIND == 2) ? HD : 4];
	if (EP2ON) {
		constexpr float GSF_ = BF ? 128.f : 16384.f;
		if (tid < 64) {
			const float4 v = __ldg(reinterpret_cast<const float4*>(gs) + tid);
			sgsa[4 * tid] = v.x * GSF_; sgsa[4 * tid + 1] = v.y * GSF_; sgsa[4 * tid + 2] = v.z * GSF_; sgsa[4 * tid + 3] = v.w * GSF_;
		}
		if constexpr (KIND == 2)
			for (int i = tid; i < HD / 4; i += NW * 32)
				reinterpret_cast<float4*>(spw)[i] = __ldg(reinterpret_cast<const float4*>(pw) + i);
	}
	if constexpr (KIND == 1) {
		const int nx = RGX1_PDL ? 0 : (n_routes / TK) * (HD * 2 / 128), nz = HD * 2 / 128, ng = 256 * 4 / 128;
		for (int l = (int)blockIdx.x * (NW * 32) + tid; l < nx + nz + ng; l += (int)gridDim.x * (NW * 32))
			pf_l2(l < nx ? (const void*)((const char*)bsrc + (size_t)l * 128)
				 : l < nx + nz ? (const void*)((const char*)zrow + (size_t)(l - nx) * 128)
				 : (const void*)((const char*)gs + (size_t)(l - nx - nz) * 128));
	} else {
		for (int l = (int)blockIdx.x * (NW * 32) + tid; l < HD * 4 / 128 + 256 * 4 / 128; l += (int)gridDim.x * (NW * 32))
			pf_l2(l < HD * 4 / 128 ? (const void*)((const char*)pw + (size_t)l * 128)
				 : (const void*)((const char*)gs + (size_t)(l - HD * 4 / 128) * 128));
	}
	constexpr bool FPK = (KIND == 1 && NTMAX <= 2);
	if constexpr (FPK) {
		constexpr int TPP = 8 * NTMAX;
		__shared__ int scnt[ELMAX];
		__shared__ int fwc[NW * QRM][ELMAX];
		const int lane = tid & 31, wid = tid >> 5;
		for (int i = tid; i < NW * QRM * ELMAX; i += NW * 32) (&fwc[0][0])[i] = 0;
		if (tid < ELMAX) scnt[tid] = 0;
${V2}		int e[QRM];
#pragma unroll
		for (int q = 0; q < QRM; q++) {
			e[q] = -1;
			const int r = q * NW * 32 + tid;
			if (r < n_routes) { const int v = __ldcg(ids + r) - ls; if (v >= 0 && v < lc) e[q] = v; }
		}
		__syncthreads();
#pragma unroll
		for (int q = 0; q < QRM; q++) if (e[q] >= 0) atomicAdd(&scnt[e[q]], 1);
		__syncthreads();
		const int cw1 = cwp & 1023, cw2 = (cwp >> 10) & 1023, cw3 = (cwp >> 20) & 1023;
		const int fcnt = scnt[lane];
		const int fnp = (fcnt + TPP - 1) / TPP;
		const int wfull = (NTMAX == 1) ? cw1 : cw2;
		const int ntl = (fcnt - (fnp - 1) * TPP + 7) >> 3;
		const int fwl = (fnp == 0) ? 0 : (ntl <= 1 ? cw1 : ntl == 2 ? cw2 : cw3);
		const int fW = (fnp == 0) ? 0 : (fnp - 1) * wfull + fwl;
		int sa = fnp, sc = fcnt, sw = fW;
#pragma unroll
		for (int o = 1; o < 32; o <<= 1) {
			const int a1 = __shfl_up_sync(0xffffffffu, sa, o), c1 = __shfl_up_sync(0xffffffffu, sc, o);
			const int w1 = __shfl_up_sync(0xffffffffu, sw, o);
			if (lane >= o) { sa += a1; sc += c1; sw += w1; }
		}
		const int fab = sa - fnp, fcoff = sc - fcnt, fwb = sw - fW;
		const int n_act = min(__shfl_sync(0xffffffffu, sa, 31), ACTMAX);
		const int wtot = __shfl_sync(0xffffffffu, sw, 31);
		asm volatile("griddepcontrol.launch_dependents;");
		if (n_act == 0) {
			if (blockIdx.x == 0) {
				for (int i = tid; i < n_routes; i += NW * 32) sor[i] = -1;
				if (tid == 0) { meta[0] = 0; meta[META_N] = 0; }
				__syncthreads();
				for (int i = tid; i < (int)gridDim.x * RW3_DW; i += NW * 32) st_rlx64(desc + i, RW3_TAG);
			}
			if (PDL && RGX1_PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
			return;
		}
		auto late = [&]() {
			if (wid == 0) {
				for (int p = 0; p < fnp; p++) {
					const int a = fab + p;
					if (a < ACTMAX) {
						const int cp = min(TPP, fcnt - p * TPP), nt = (cp + 7) >> 3;
						sm[1 + a] = ls + lane;
						sm[1 + ACTMAX + a] = cp;
						sm[1 + 2 * ACTMAX + a] = fcoff + p * TPP;
						sm[1 + 3 * ACTMAX + a] = nt <= 1 ? cw1 : nt == 2 ? cw2 : cw3;
						sm[1 + 4 * ACTMAX + a] = fwb + p * wfull;
					}
				}
				if (lane == 0) { sm[0] = n_act; sm[1 + 4 * ACTMAX + n_act] = wtot; sm[META_N] = 0; }
			}
			int lr[QRM];
#pragma unroll
			for (int q = 0; q < QRM; q++) {
				const unsigned m = __match_any_sync(0xffffffffu, e[q]);
				lr[q] = __popc(m & ((1u << lane) - 1u));
				if (e[q] >= 0 && lr[q] == 0) fwc[q * NW + wid][e[q]] = __popc(m);
			}            __syncthreads();
			if (tid < ELMAX) {
				int ce = 0;
#pragma unroll
				for (int w = 0; w < NW * QRM; w++) { const int t = fwc[w][tid]; fwc[w][tid] = ce; ce += t; }
			}
			__syncthreads();
#pragma unroll
			for (int q = 0; q < QRM; q++) {
				const int r = q * NW * 32 + tid;
				const int offe = __shfl_sync(0xffffffffu, fcoff, e[q] >= 0 ? e[q] : 0);
				int slot = -1;
				if (e[q] >= 0) { slot = offe + fwc[q * NW + wid][e[q]] + lr[q]; stos[slot] = r / TK; }
				if (blockIdx.x == 0 && r < n_routes) sor[r] = slot;
			}
			if (blockIdx.x == 0) {
				for (int i = tid; i < n_routes; i += NW * 32) ssq[i] = 0.f;
			}
			__syncthreads();
			if (blockIdx.x == 0)
				for (int i = tid; i <= META_N; i += NW * 32) meta[i] = sm[i];
		};
${V3}			codes, sfs, gs, pw, (const int*)stos, bsrc, dst, part, tcnt, ssq, mul, cwp, zrow, sm, &skp[0][0][0],
			su0, su1, sgrab, POOL ? (const int*)(tcnt + KIND - 1) : meta + META_H + KIND - 1, desc, meta, nullptr, 0,
${V4}		return;
	} else
	if constexpr (KIND == 1) {
		if constexpr (QRM == 1)
			route_lean<NW * 32>(ids, n_routes, TK, ls, lc, tpp, cwp, hot_min, sm, stos, blockIdx.x == 0 ? sor : nullptr);
		else
			route_lean_mq<NW * 32, QRM>(ids, n_routes, TK, ls, lc, tpp, cwp, hot_min, sm, stos,
										blockIdx.x == 0 ? sor : nullptr);
		if (blockIdx.x == 0) {
			for (int i = tid; i < META_H; i += NW * 32) meta[i] = sm[i];
			for (int i = tid; i < n_routes; i += NW * 32) ssq[i] = 0.f;
		}
		asm volatile("griddepcontrol.launch_dependents;");
		if (sm[0] == 0) {
			if (blockIdx.x == 0)
				for (int i = tid; i < (int)gridDim.x * RW3_DW; i += NW * 32) st_rlx64(desc + i, RW3_TAG);
			return;
		}
	} else {
		if (tid < RW3_DW) {
			unsigned long long* d = desc + (size_t)blockIdx.x * RW3_DW + tid;
			unsigned long long v = ld_rlx64(d);
			while ((v >> 56) != (RW3_TAG >> 56)) { __nanosleep(32); v = ld_rlx64(d); }
			dw[tid] = v;
			st_rlx64(d, 0ull);
		}
		__syncthreads();
		const int i0 = (int)(dw[0] & 0xFFFFFFull), i1 = (int)((dw[0] >> 24) & 0xFFFFFFull);
		const int n_act2 = (int)(dw[11] & 0xFFull), pool_p2 = (int)((dw[11] >> 8) & 0xFFFFFFull);
		if (n_act2 == 0) {
			if (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
			return;
		}
		if (!POOL && i0 >= i1) return;
		const int a0 = i0 / TG2, a1 = (i1 > i0) ? (i1 - 1) / TG2 : a0;
		if (i0 >= i1) {
		} else if (a1 <= a0 + 1) {
			if (tid < 2) {
				const unsigned e = (unsigned)dw[9 + tid];
				const int a = (int)(e & 0xFFu);
				sm[1 + a] = (int)((e >> 8) & 0xFFu);
				sm[1 + ACTMAX + a] = (int)((e >> 16) & 0xFFu);
				sm[1 + 2 * ACTMAX + a] = (int)(e >> 24) | ((int)((dw[9 + tid] >> 32) & 0xFFull) << 8);
			}
		} else {
			asm volatile("griddepcontrol.wait;" ::: "memory");
			for (int a = a0 + tid; a <= a1; a += NW * 32) {
				sm[1 + a] = __ldcg(meta + 1 + a);
				sm[1 + ACTMAX + a] = __ldcg(meta + 1 + ACTMAX + a);
				sm[1 + 2 * ACTMAX + a] = __ldcg(meta + 1 + 2 * ACTMAX + a);
			}
		}
		if (tid < NW) {
			su0[tid] = (int)(dw[1 + tid] & 0xFFFFFFull);
			su1[tid] = (int)((dw[1 + tid] >> 24) & 0xFFFFFFull);
		}
		if (tid == 0) { sm[0] = n_act2; sgrab[1] = pool_p2; }
		__syncthreads();
	}
	rg_body<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, 4, BPF, WD>(
		codes, sfs, gs, pw, KIND == 1 ? (const int*)stos : (const int*)nullptr, bsrc, dst, part, tcnt, ssq, mul, cwp,
		zrow, sm, &skp[0][0][0], su0, su1, sgrab, POOL ? (const int*)(tcnt + KIND - 1) : meta + META_H + KIND - 1, desc,
		meta, nullptr, 0, FpNone{}, 0, 0, 0, 0, 0, 0, 0, 0, EP2ON ? (const float*)sgsa : (const float*)nullptr,
		(EP2ON && KIND == 2) ? (const float*)spw : (const float*)nullptr);
}''')
_RW3_SRC_T1 = Template(r'''template <int BF>
${V0}	const int* __restrict__ slot_of_route, const float* __restrict__ tw,
	const float* __restrict__ ssq, const __half* __restrict__ zb,
${V1}	asm volatile("griddepcontrol.launch_dependents;");
	const int t = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x;
	__shared__ int sl[8];
	__shared__ float tws[8];
	if (tid < TK) { sl[tid] = __ldcg(slot_of_route + t * TK + tid); tws[tid] = tw[t * TK + tid]; }
	__syncthreads();
	int slr[8];
	float twr[8];
#pragma unroll
	for (int j = 0; j < 8; j++) { slr[j] = (j < TK) ? sl[j] : -1; twr[j] = (j < TK) ? tws[j] : 0.f; }
	if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
	if (t == 0 && cb == 0 && tid < 2) flag[tid] = 0;
${V2}	const int c0 = cb * ((int)blockDim.x * 8) + tid * 8;
	float ssv[8];
#pragma unroll
	for (int j = 0; j < 8; j++) ssv[j] = (slr[j] >= 0) ? ssq[slr[j]] : 0.f;
	uint4 v[8];
#pragma unroll
	for (int j = 0; j < 8; j++) {
		v[j] = make_uint4(0u, 0u, 0u, 0u);
		if (slr[j] >= 0) v[j] = *reinterpret_cast<const uint4*>(zb + (size_t)slr[j] * HD + c0);
	}
	float acc[8];
#pragma unroll
	for (int k = 0; k < 8; k++) acc[k] = 0.f;
#pragma unroll
	for (int j = 0; j < 8; j++) {
		if (slr[j] >= 0) {
			const float cf = twr[j] * rsqrtf(ssv[j] * (1.f / HD) + 1e-8f);
			const unsigned w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
			for (int q = 0; q < 4; q++) {
				const float2 f = BF ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[q]))
									: __half22float2(*reinterpret_cast<const __half2*>(&w[q]));
				acc[2 * q] += cf * f.x; acc[2 * q + 1] += cf * f.y;
			}
		}
	}
	uint4 o;
	__nv_bfloat162 p0 = __floats2bfloat162_rn(acc[0], acc[1]), p1 = __floats2bfloat162_rn(acc[2], acc[3]);
	__nv_bfloat162 p2 = __floats2bfloat162_rn(acc[4], acc[5]), p3 = __floats2bfloat162_rn(acc[6], acc[7]);
	o.x = *reinterpret_cast<unsigned*>(&p0); o.y = *reinterpret_cast<unsigned*>(&p1);
	o.z = *reinterpret_cast<unsigned*>(&p2); o.w = *reinterpret_cast<unsigned*>(&p3);
	*reinterpret_cast<uint4*>(out + (size_t)t * HD + c0) = o;
}''')
RW3_SRC = "".join([
r'''constexpr int RW3_RMAX = 1024;
static const float* g_rgx_pssq = nullptr;
static float* g_rk3x_pssq = nullptr;
void rgx_fold_next(torch::Tensor p) { g_rgx_pssq = p.data_ptr<float>(); }
void rk3x_fold_next(torch::Tensor p) { g_rk3x_pssq = p.data_ptr<float>(); }
static bool g_rgx_pdl1 = false;
static unsigned* g_rgx_tk;
void rgx_pdl1_next(torch::Tensor t) { g_rgx_pdl1 = true; g_rgx_tk = t.numel() == 24 ? (unsigned*)t.data_ptr<int>() : nullptr; }
static bool g_rgx_fwz = false;
void rgx_fwz_next() { g_rgx_fwz = true; }
DINL void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
template <int NTHR>
DINL void route_lean(const int* __restrict__ ids, int n_routes, int TK, int ls, int lc, int tpp, int cwp,
					int hot_min, int* sm, int* stos, int* sor) {
	constexpr int NWR = NTHR / 32;
	__shared__ int wc[NWR][ELMAX];
	__shared__ int off[ELMAX];
	const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
	for (int i = tid; i < NWR * ELMAX; i += NTHR) (&wc[0][0])[i] = 0;
	int e = -1;
	if (tid < n_routes) { const int v = __ldcg(ids + tid) - ls; if (v >= 0 && v < lc) e = v; }
	const unsigned m = __match_any_sync(0xffffffffu, e);
	const int lr = __popc(m & ((1u << lane) - 1u));
	__syncthreads();
	if (e >= 0 && lr == 0) wc[wid][e] = __popc(m);
	__syncthreads();
	if (tid < 32) {
		const int ee = tid;
		int ce = 0;
#pragma unroll
		for (int w = 0; w < NWR; w++) { const int t = wc[w][ee]; wc[w][ee] = ce; ce += t; }
''',
_MOELO_B0,
r'''	int slot = -1;
	if (e >= 0) { slot = off[e] + wc[wid][e] + lr; stos[slot] = tid / TK; }
	if (sor != nullptr && tid < n_routes) sor[tid] = slot;
}
template <int NTHR, int QRM>
DINL void route_lean_mq(const int* __restrict__ ids, int n_routes, int TK, int ls, int lc, int tpp, int cwp,
						int hot_min, int* sm, int* stos, int* sor) {
	constexpr int NWR = NTHR / 32;
	constexpr int NVW = NWR * QRM;
	__shared__ int wc[NVW][ELMAX];
	__shared__ int off[ELMAX];
	const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
	const int nq = min(QRM, (n_routes + NTHR - 1) / NTHR);
	for (int i = tid; i < NVW * ELMAX; i += NTHR) (&wc[0][0])[i] = 0;
	int e[QRM], lr[QRM];
	unsigned m[QRM];
#pragma unroll
	for (int q = 0; q < QRM; q++) {
		e[q] = -1;
		const int r = q * NTHR + tid;
		if (q < nq && r < n_routes) { const int v = __ldcg(ids + r) - ls; if (v >= 0 && v < lc) e[q] = v; }
	}
#pragma unroll
	for (int q = 0; q < QRM; q++) {
		m[q] = __match_any_sync(0xffffffffu, e[q]);
		lr[q] = __popc(m[q] & ((1u << lane) - 1u));
	}
	__syncthreads();
#pragma unroll
	for (int q = 0; q < QRM; q++)
		if (e[q] >= 0 && lr[q] == 0) wc[q * NWR + wid][e[q]] = __popc(m[q]);
	__syncthreads();
	if (tid < 32) {
		const int ee = tid;
		int ce = 0;
		for (int w = 0; w < nq * NWR; w++) { const int t = wc[w][ee]; wc[w][ee] = ce; ce += t; }
''',
_MOELO_B0,
r'''#pragma unroll
	for (int q = 0; q < QRM; q++) {
		const int r = q * NTHR + tid;
		int slot = -1;
		if (e[q] >= 0) { slot = off[e[q]] + wc[q * NWR + wid][e[q]] + lr[q]; stos[slot] = r / TK; }
		if (sor != nullptr && q < nq && r < n_routes) sor[r] = slot;
	}
}
''',
_RW3_SRC_T0.substitute(V0=r'''__global__ void __launch_bounds__(NW * 32, OCC) rgx_kernel(
''', V1=r'''	const __half* __restrict__ zrow, int n_routes, int TK, int ls, int lc, int tpp, int hot_min) {
''', V2=r'''''', V3=r'''		rg_body<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, 8, BPF, WD>(
''', V4=r'''			late, n_act, fab, fnp, ls, fwb, fwl, wtot, wfull, EP2ON ? (const float*)sgsa : (const float*)nullptr, nullptr);
'''),
r'''
''',
_RW3_SRC_T0.substitute(V0=r'''__global__ void __launch_bounds__(NW * 32, OCC) rgx_kernel_pf(
''', V1=r'''	const __half* __restrict__ zrow, int n_routes, int TK, int ls, int lc, int tpp, int hot_min,
	const float* __restrict__ pssq) {
''', V2=r'''''', V3=r'''		rg_body<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, 8, BPF, WD, 1>(
''', V4=r'''			late, n_act, fab, fnp, ls, fwb, fwl, wtot, wfull, EP2ON ? (const float*)sgsa : (const float*)nullptr, nullptr,
			pssq, n_routes / TK);
'''),
r'''
''',
_RW3_SRC_T0.substitute(V0=r'''__global__ void __launch_bounds__(NW * 32, OCC) rgx_kernel_pf1(
''', V1=r'''	const __half* __restrict__ zrow, int n_routes, int TK, int ls, int lc, int tpp, int hot_min,
	const float* __restrict__ pssq) {
''', V2=r'''		asm volatile("griddepcontrol.wait;" ::: "memory");
''', V3=r'''		rg_body<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, 8, BPF, WD, 1>(
''', V4=r'''			late, n_act, fab, fnp, ls, fwb, fwl, wtot, wfull, EP2ON ? (const float*)sgsa : (const float*)nullptr, nullptr,
			pssq, n_routes / TK);
'''),
r'''
''',
_RW3_SRC_T0.substitute(V0=r'''__global__ void __launch_bounds__(NW * 32, OCC) rgx_kernel_pfz(
''', V1=r'''	const __half* __restrict__ zrow, int n_routes, int TK, int ls, int lc, int tpp, int hot_min,
	const float* __restrict__ pssq) {
''', V2=r'''''', V3=r'''		rg_body<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, 8, BPF, WD, 2>(
''', V4=r'''			late, n_act, fab, fnp, ls, fwb, fwl, wtot, wfull, EP2ON ? (const float*)sgsa : (const float*)nullptr, nullptr,
			pssq, n_routes / TK);
'''),
r'''
template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int BPF,
		 int WD, int QRM = 1, int PF = 0>
void launch_rgx(torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw, torch::Tensor ids,
				torch::Tensor meta, torch::Tensor sor, torch::Tensor ssq, torch::Tensor flag, torch::Tensor bsrc,
				torch::Tensor dst, torch::Tensor part, torch::Tensor tcnt, int nblk, int cwp, torch::Tensor zrow,
				int n_routes, int TK, int ls, int lc, int tpp, int hot_min) {
	auto kern = rgx_kernel<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, BPF, WD, QRM>;
	const float* pq_ = (KIND == 1 && PF) ? g_rgx_pssq : nullptr;
	if (KIND == 1 && PF) g_rgx_pssq = nullptr;
	TORCH_CHECK(!PF || (pq_ != nullptr && n_routes / TK <= 32), "rgx fold variant: needs pre_ssq, T <= 32");
	TORCH_CHECK(KIND == 2 || n_routes <= NW * 32 * QRM, "rgx: routes per call above this variant's routing");
	TORCH_CHECK(cwp == (8 | (12 << 10) | (14 << 20)), "rgx: FPT assumes the RD_CW unit-cost classes");
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)nblk);
	cfg.blockDim = dim3(NW * 32);
	cfg.dynamicSmemBytes = 0;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute attr[2];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	attr[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
	attr[1].val.sharedMemCarveout = (n_routes > 8 * TK) ? 25 : 50;
	cfg.attrs = attr;
	cfg.numAttrs = (KIND == 2 || (RGX1_PDL && KIND == 1 && NTMAX <= 2 && n_routes > 16 * TK)) ? 1
							 : (RGX1_PDL && KIND == 1 && NTMAX <= 2 && n_routes > TK) ? 2 : 0;
	if constexpr (PF) {
	const bool p1_ = g_rgx_pdl1 && KIND == 1 && n_routes == TK;
	const bool z_ = g_rgx_fwz && KIND == 1 && n_routes == TK;
	g_rgx_pdl1 = false;
	g_rgx_fwz = false;
	if (p1_) {
	cfg.numAttrs = 1;
	cudaLaunchKernelEx(&cfg, rgx_kernel_pf1<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, BPF, WD, QRM>, reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>()),
''',
_MOELO_B1,
r'''					 reinterpret_cast<const __half*>(zrow.data_ptr()), n_routes, TK, ls, lc, tpp, hot_min, pq_);
	} else if (z_) {
	cudaLaunchKernelEx(&cfg, rgx_kernel_pfz<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, BPF, WD, QRM>, reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>()),
''',
_MOELO_B1,
r'''					 reinterpret_cast<const __half*>(zrow.data_ptr()), n_routes, TK, ls, lc, tpp, hot_min, pq_);
	} else
	cudaLaunchKernelEx(&cfg, rgx_kernel_pf<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, BPF, WD, QRM>, reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>()),
''',
_MOELO_B1,
r'''					 reinterpret_cast<const __half*>(zrow.data_ptr()), n_routes, TK, ls, lc, tpp, hot_min, pq_);
	} else {
	cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>()),
''',
_MOELO_B1,
r'''					 reinterpret_cast<const __half*>(zrow.data_ptr()), n_routes, TK, ls, lc, tpp, hot_min);
	}
}
void rgx(int64_t vid, torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw, torch::Tensor ids,
		torch::Tensor meta, torch::Tensor sor, torch::Tensor ssq, torch::Tensor flag, torch::Tensor bsrc,
		torch::Tensor dst, torch::Tensor part, torch::Tensor tcnt, int64_t nblk, int64_t cwp, torch::Tensor zrow,
		int64_t n_routes, int64_t TK, int64_t ls, int64_t lc, int64_t tpp, int64_t hot_min) {
	TORCH_CHECK(n_routes <= RW3_RMAX, "rgx: too many routes");
	switch (vid) {
//@@RGXSWITCH@@
		default: TORCH_CHECK(false, "bad rgx variant");
	}
}
''',
_RW3_SRC_T1.substitute(V0=r'''__global__ void __launch_bounds__(256) rk3x_kernel(
''', V1=r'''	__nv_bfloat16* __restrict__ out, int* __restrict__ flag, int TK, int pdl) {
''', V2=r''''''),
r'''
''',
_RW3_SRC_T1.substitute(V0=r'''__global__ void __launch_bounds__(256) rk3x_kernel_pf(
''', V1=r'''	__nv_bfloat16* __restrict__ out, int* __restrict__ flag, int TK, int pdl, float* __restrict__ pssq) {
''', V2=r'''	if (cb == 0 && tid == 0) pssq[t] = 0.f;
'''),
r'''
void rk3x(torch::Tensor slot_of_route, torch::Tensor tw, torch::Tensor ssq, torch::Tensor zb,
		 torch::Tensor out, torch::Tensor flag, int64_t TK, int64_t pdl, int64_t bf) {
	const int M = (int)out.size(0);
	TORCH_CHECK(TK <= 8, "rk3x: TK <= 8");
	float* pq_ = g_rk3x_pssq;
	g_rk3x_pssq = nullptr;
	cudaLaunchConfig_t cfg = {};
	const int nt_ = M <= 8 ? 64 : 256;
	cfg.gridDim = dim3((unsigned)M, HD / (8 * nt_));
	cfg.blockDim = dim3(nt_);
	cfg.dynamicSmemBytes = 0;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr;
	cfg.numAttrs = pdl ? 1 : 0;
	const __half* zp = reinterpret_cast<const __half*>(zb.data_ptr());
	__nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
	if (bf)
		{
		if (pq_ != nullptr)
		cudaLaunchKernelEx(&cfg, rk3x_kernel_pf<1>, (const int*)slot_of_route.data_ptr<int>(),
						 (const float*)tw.data_ptr<float>(), (const float*)ssq.data_ptr<float>(), zp, op,
						 flag.data_ptr<int>(), (int)TK, (int)pdl, pq_);
		else
		cudaLaunchKernelEx(&cfg, rk3x_kernel<1>, (const int*)slot_of_route.data_ptr<int>(),
						 (const float*)tw.data_ptr<float>(), (const float*)ssq.data_ptr<float>(), zp, op,
						 flag.data_ptr<int>(), (int)TK, (int)pdl);
		}
	else
		{
		if (pq_ != nullptr)
		cudaLaunchKernelEx(&cfg, rk3x_kernel_pf<0>, (const int*)slot_of_route.data_ptr<int>(),
						 (const float*)tw.data_ptr<float>(), (const float*)ssq.data_ptr<float>(), zp, op,
						 flag.data_ptr<int>(), (int)TK, (int)pdl, pq_);
		else
		cudaLaunchKernelEx(&cfg, rk3x_kernel<0>, (const int*)slot_of_route.data_ptr<int>(),
						 (const float*)tw.data_ptr<float>(), (const float*)ssq.data_ptr<float>(), zp, op,
						 flag.data_ptr<int>(), (int)TK, (int)pdl);
		}
}
#define RGV_NS 2
#define RGV_NCW 8
#define RGV_NH 1
#define RGV_PWS 1
#define RGV_BTMA 1
#define RGV_BT1 1
namespace rgvc {
constexpr int NCW = RGV_NCW;
constexpr int UPW = NKC / NCW;
constexpr int NH = RGV_NH;
constexpr int NWT = NCW + 1 + NH + 1;
constexpr int NTH = NWT * 32;
constexpr int NP = 4;
constexpr int TILE_C = NKC * 32;
constexpr int TILE_S = (NKC / 2) * 32;
constexpr int STG = TILE_C * 16 + TILE_S * 4;
constexpr int RMAX = NTH - 32;
constexpr int GRID = 132;
}
DINL unsigned rgv_sa(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DINL void rgv_mbinit(uint64_t* b, int n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(rgv_sa(b)), "r"(n) : "memory"); }
DINL void rgv_expect(uint64_t* b, unsigned tx) {
	asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(rgv_sa(b)), "r"(tx) : "memory");
}
DINL void rgv_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(rgv_sa(b)) : "memory"); }
DINL void rgv_wait(uint64_t* b, unsigned ph) {
	asm volatile("{\n .reg .pred p;\n RGVW_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra RGVW_%=;\n}"
							 :: "r"(rgv_sa(b)), "r"(ph) : "memory");
}
DINL void rgv_tma(void* dst, const void* src, unsigned bytes, uint64_t* b) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(rgv_sa(dst)), "l"(src), "r"(bytes), "r"(rgv_sa(b)) : "memory");
}
DINL void rgv_tmah(void* dst, const void* src, unsigned bytes, uint64_t* b, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
							 :: "r"(rgv_sa(dst)), "l"(src), "r"(bytes), "r"(rgv_sa(b)), "l"(pol) : "memory");
}
DINL uint4 rgv_lds128(const void* p) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(rgv_sa(p)));
	return v;
}
DINL unsigned rgv_lds32(const void* p) {
	unsigned v;
	asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(rgv_sa(p)));
	return v;
}
#define RGO_TSMAX 128
#define RGO_CMAX 64
#define RGO_WD_NS 200000000ull
__device__ unsigned g_rgo_st[4 + RGO_CMAX];
DINL unsigned rgo_ldacq(const unsigned* p) {
	unsigned v;
	asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
	return v;
}
DINL void rgo_redrel(unsigned* p, unsigned v) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DINL void rgo_redrlx(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DINL unsigned long long rgo_ld64(const void* p) {
	unsigned long long v;
	asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
	return v;
}
DINL void rgo_bst(void* gdst, const void* ssrc, unsigned bytes) {
	asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(gdst), "r"(rgv_sa(ssrc)), "r"(bytes) : "memory");
}
DINL void rgo_bcommit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DINL void rgo_bwait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DINL void rgo_fpa_cta() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DINL void rgo_fpa_glb() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DINL int rgo_t13b(int ne, int b, int G) {
	if (G == 132 && ((0xf9e1fde0u >> ((ne - 1) & 31)) & 1u)) {
		const unsigned P13 = (unsigned)(ne - 1) * 512u, P2 = (unsigned)(ne - 1) * 256u, tot = P13 + P2 + 768u, ub = (unsigned)b;
		return (int)((tot * ub) / 132u - (P13 * ub) / 132u - (P2 * ub) / 132u - (256u * ub) / 132u);
	}
	return (512 * b) / G;
}
template <int NS, int PF, int PDL1, int SQ = 0>
__global__ void __launch_bounds__(rgvc::NTH, 1) rgo_kernel(
	const uint4* __restrict__ c13, const unsigned* __restrict__ f13, const uint4* __restrict__ c2, const unsigned* __restrict__ f2,
	const float* __restrict__ gs13, const float* __restrict__ gs2, const float* __restrict__ pw, const int* __restrict__ ids,
	int* __restrict__ meta, int* __restrict__ sor, float* __restrict__ ssq, const __nv_bfloat16* __restrict__ xin,
	__nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ zb, Mul mul, const __nv_bfloat16* __restrict__ zrow,
	int n_routes, int TK, int ls, int lc, const float* __restrict__ pssq, unsigned* __restrict__ gst, unsigned* tkp) {
	constexpr int NCW = rgvc::NCW, UPW = rgvc::UPW, NWT = rgvc::NWT, NTH = rgvc::NTH, NP = rgvc::NP;
	constexpr int TILE_C = rgvc::TILE_C, TILE_S = rgvc::TILE_S, STG = rgvc::STG, RMAX = rgvc::RMAX;
	constexpr int TSMAX = RGO_TSMAX;
	extern __shared__ __align__(128) unsigned char rgv_dsm[];
	__shared__ __align__(8) uint64_t full[NS], empty[NS], pfull[NP], pfree[NP], wfull, bfull, bfree;
	__shared__ int sm[META_H];
	__shared__ int stos[RMAX];
	__shared__ int scnt[ELMAX];
	__shared__ int fwc[NWT - 1][ELMAX];
	float4* part = reinterpret_cast<float4*>(rgv_dsm + (size_t)NS * STG);
	constexpr int PBYTES = NP * NCW * 32 * 16;
	unsigned char* bbuf = rgv_dsm + (size_t)NS * STG + PBYTES;
	float* swt = reinterpret_cast<float*>(bbuf + 8 * 8192);
	__nv_bfloat16* istg = reinterpret_cast<__nv_bfloat16*>(swt + 512 + HD);
	const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, c = lane & 3;
	const int b = (int)blockIdx.x, G = (int)gridDim.x;
	uint64_t pol_;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_));
	if (tid < NS) { rgv_mbinit(&full[tid], 1); rgv_mbinit(&empty[tid], NCW); }
	if (tid >= 32 && tid < 32 + NP) { rgv_mbinit(&pfull[tid - 32], NCW); rgv_mbinit(&pfree[tid - 32], 1); }
	if (tid == 33 + NP) rgv_mbinit(&wfull, 1);
	if (tid == 34 + NP) rgv_mbinit(&bfull, 1);
	if (tid == 35 + NP) rgv_mbinit(&bfree, NCW);
	if (tid <= 35 + NP) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	auto issue = [&](int s, int kind, int ex, int t) {
		const size_t tile = (size_t)ex * (kind == 1 ? 512 : 256) + t;
		const uint4* cp = (kind == 1) ? c13 : c2;
		const unsigned* fp = (kind == 1) ? f13 : f2;
		constexpr int TSB = SQ ? 8 * E_QGS * 32 * 4 : TILE_S * 4;
		rgv_expect(&full[s], (unsigned)(TILE_C * 16 + TSB));
		rgv_tmah(rgv_dsm + (size_t)s * STG, cp + tile * TILE_C, TILE_C * 16, &full[s], pol_);
		rgv_tmah(rgv_dsm + (size_t)s * STG + TILE_C * 16, fp + tile * (TSB / 4), TSB, &full[s], pol_);
	};
	auto issueW = [&]() {
		rgv_expect(&wfull, (unsigned)(2048 + HD * 4));
		rgv_tma(swt, gs13, 1024u, &wfull);
		rgv_tma(swt + 256, gs2, 1024u, &wfull);
		rgv_tma(swt + 512, pw, (unsigned)(HD * 4), &wfull);
	};
	auto issueB = [&](int kind, int a_) {
		const int cnt_ = sm[1 + ACTMAX + a_], off_ = sm[1 + 2 * ACTMAX + a_];
		rgv_expect(&bfull, (unsigned)(cnt_ * 8192));
		if (kind == 2) rgv_tma(bbuf, inter + (size_t)off_ * HD, (unsigned)(cnt_ * 8192), &bfull);
		else for (int r = 0; r < cnt_; r++) rgv_tma(bbuf + (size_t)r * 8192, xin + (size_t)stos[off_ + r] * HD, 8192u, &bfull);
	};
	{
		const int nz = HD * 2 / 128;
		for (int l = b * NTH + tid; l < nz; l += G * NTH) pf_l2((const char*)zrow + (size_t)l * 128);
	}
	for (int i = tid; i < (NWT - 1) * ELMAX; i += NTH) (&fwc[0][0])[i] = 0;
	if (tid < ELMAX) scnt[tid] = 0;
	__shared__ unsigned s_sp;
	unsigned long long w = 0;
	bool spec = false, wi = false;
	int nfi = 0;
	auto spOK = [&]() -> bool {
		if (wid == 0) {
			const bool m = __all_sync(~0u, lane >= n_routes || __ldcg(ids + lane) == (int)w);
			if (lane == 0) s_sp = m;
		}
		__syncthreads();
		return s_sp;
	};
	auto spReset = [&]() {
		if (wid == NCW && lane == 0 && nfi) {
			rgv_wait(&full[0], 0u);
			asm volatile("mbarrier.inval.shared.b64 [%0];" :: "r"(rgv_sa(&full[0])) : "memory");
			rgv_mbinit(&full[0], 1);
			asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		}
		nfi = 0;
		spec = false;
		for (int i = tid; i < (NWT - 1) * ELMAX; i += NTH) (&fwc[0][0])[i] = 0;
		if (tid < ELMAX) scnt[tid] = 0;
		__syncthreads();
	};
	if constexpr (PDL1) {
		if (wid == 0) {
			bool ok = false;
			if (tkp) {
				const unsigned ein = (unsigned)rgo_ld64(tkp + 2);
				uint64_t t0, t1;
				asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
				do {
					if (lane < n_routes) w = rgo_ld64((const unsigned long long*)(tkp + 8) + lane);
					ok = __all_sync(~0u, lane >= n_routes || (unsigned)(w >> 32) == ein);
					asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
				} while (!ok && t1 - t0 < 4000 && (__nanosleep(32), true));
#ifdef RGO_SPEC_BAD
				if (lane == 0) w ^= 1ull;
#endif
			}
			if (lane == 0) s_sp = ok;
		}
		__syncthreads();
		spec = s_sp;
		if (!spec) asm volatile("griddepcontrol.wait;" ::: "memory");
	}
rt_:
	int e = -1;
	if constexpr (PDL1) { if (tid < n_routes) { const int v = (spec ? (int)w : __ldcg(ids + tid)) - ls; if (v >= 0 && v < lc) e = v; } }
	else { if (tid < n_routes) { const int v = __ldcg(ids + tid) - ls; if (v >= 0 && v < lc) e = v; } }
	__syncthreads();
	if (e >= 0) atomicAdd(&scnt[e], 1);
	__syncthreads();
	constexpr int CW1 = 8;
	const int fcnt = scnt[lane];
	const int fnp = (fcnt + 7) >> 3;
	const int fW = fnp * CW1;
	int sa = fnp, sc = fcnt, sw = fW;
#pragma unroll
	for (int o = 1; o < 32; o <<= 1) {
		const int a1 = __shfl_up_sync(0xffffffffu, sa, o), c1 = __shfl_up_sync(0xffffffffu, sc, o);
		const int w1 = __shfl_up_sync(0xffffffffu, sw, o);
		if (lane >= o) { sa += a1; sc += c1; sw += w1; }
	}
	const int fab = sa - fnp, fcoff = sc - fcnt, fwb = sw - fW;
	const int ne = min(__shfl_sync(0xffffffffu, sa, 31), ACTMAX);
	if (ne > ELMAX) __trap();
	const int wtot = __shfl_sync(0xffffffffu, sw, 31);
	if (ne == 0) {
		if constexpr (PDL1) { asm volatile("griddepcontrol.wait;" ::: "memory"); if (spec && !spOK()) { spReset(); goto rt_; } }
		if (b == 0) {
			for (int i = tid; i < n_routes; i += NTH) sor[i] = -1;
			if (tid == 0) { meta[0] = 0; meta[META_N] = 0; }
			__syncthreads();
			if (tid == 0) __threadfence();
			__syncthreads();
		}
		asm volatile("griddepcontrol.launch_dependents;");
		asm volatile("griddepcontrol.wait;" ::: "memory");
		return;
	}
	const unsigned P13 = (unsigned)(ne - 1) * 512u, P2 = (unsigned)(ne - 1) * 256u;
	const int i13a = (int)((P13 * (unsigned)b) / (unsigned)G), n13a = (int)((P13 * (unsigned)(b + 1)) / (unsigned)G) - i13a;
	const int t13b = rgo_t13b(ne, b, G), n13b = rgo_t13b(ne, b + 1, G) - t13b;
	const int i2a = (int)((P2 * (unsigned)b) / (unsigned)G), n2a = (int)((P2 * (unsigned)(b + 1)) / (unsigned)G) - i2a;
	const int t2b = (256 * b) / G, n2b = (256 * (b + 1)) / G - t2b;
	const int n13 = n13a + n13b, n = n13 + n2a + n2b;
	auto dec = [&](int j, int& kind, int& a, int& t) {
		if (j < n13a) { const int it = i13a + j; kind = 1; a = it >> 9; t = it & 511; }
		else if (j < n13) { kind = 1; a = ne - 1; t = t13b + (j - n13a); }
		else if (j < n13 + n2a) { const int it = i2a + (j - n13); kind = 2; a = it >> 8; t = it & 255; }
		else { kind = 2; a = ne - 1; t = t2b + (j - n13 - n2a); }
	};
	auto firstRing = [&]() {
		const int nf = min(RGV_BT1 ? 1 : NS, n);
		for (int j = 0; j < nf; j++) {
			int kind, a, t;
			dec(j, kind, a, t);
			const int el = 31 - __clz(__ballot_sync(0xffffffffu, fnp > 0 && fab <= a));
			if (lane == 0) issue(j, kind, ls + el, t);
		}
		if constexpr (PDL1) nfi = nf;
		if (RGV_PWS && lane == 0 && !(PDL1 && wi)) { issueW(); wi = true; }
	};
	if (wid == NCW) firstRing();
	if constexpr (PDL1) { asm volatile("griddepcontrol.wait;" ::: "memory"); if (spec && !spOK()) { spReset(); goto rt_; } }
	if (wid == 0) {
		for (int p = 0; p < fnp; p++) {
			const int a = fab + p;
			if (a < ACTMAX) {
				sm[1 + a] = ls + lane;
				sm[1 + ACTMAX + a] = min(8, fcnt - p * 8);
				sm[1 + 2 * ACTMAX + a] = fcoff + p * 8;
				sm[1 + 3 * ACTMAX + a] = CW1;
				sm[1 + 4 * ACTMAX + a] = fwb + p * CW1;
			}
		}
		if (lane == 0) { sm[0] = ne; sm[1 + 4 * ACTMAX + ne] = wtot; sm[META_N] = 0; }
	}
	{
		const unsigned m = __match_any_sync(0xffffffffu, e);
		const int lr = __popc(m & ((1u << lane) - 1u));
		if (e >= 0 && lr == 0) fwc[wid][e] = __popc(m);
		__syncthreads();
		if (tid < ELMAX) {
			int ce = 0;
			for (int w = 0; w < NWT - 1; w++) { const int tt = fwc[w][tid]; fwc[w][tid] = ce; ce += tt; }
		}
		__syncthreads();
		const int offe = __shfl_sync(0xffffffffu, fcoff, e >= 0 ? e : 0);
		int slot = -1;
		if (e >= 0) { slot = offe + fwc[wid][e] + lr; stos[slot] = tid / TK; }
		if (b == 0 && tid < n_routes) sor[tid] = slot;
		if (b == 0) for (int i = tid; i < n_routes; i += NTH) ssq[i] = 0.f;
		__syncthreads();
		if (b == 0) for (int i = tid; i <= META_N; i += NTH) meta[i] = sm[i];
	}
	__syncthreads();
	if (b == 0) {
		if (tid == 0) {
			__threadfence();
		}
		__syncthreads();
	}
	asm volatile("griddepcontrol.launch_dependents;");
		auto pollReady = [&](int a_) {
			const bool last = (a_ == ne - 1);
			int nw = 0;
			if (last) nw = G;
			else {
				bool w0 = false;
				for (int q0 = 0; q0 < G; q0 += 32) {
					const int q = q0 + lane;
					bool wr = false;
					if (q < G) {
						const int lo = (int)((P13 * (unsigned)q) / (unsigned)G), hi = (int)((P13 * (unsigned)(q + 1)) / (unsigned)G);
						wr = lo < (a_ + 1) * 512 && hi > a_ * 512;
					}
					const unsigned m = __ballot_sync(0xffffffffu, wr);
					nw += __popc(m);
					if (q0 == 0) w0 = (m & 1u) != 0u;
				}
				if (!w0) nw += 1;
			}
			if (lane == 0) {
				unsigned long long t_beg;
				asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_beg));
				while (rgo_ldacq(gst + 4 + a_) < (unsigned)nw) {
					__nanosleep(64);
					unsigned long long t_now;
					asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_now));
					if (t_now - t_beg > RGO_WD_NS) __trap();
				}
			}
			if (lane == 0) rgo_fpa_glb();
			if (last && lane == 0) {
				const unsigned tk = atomicAdd(gst + 1, 1u);
				if (tk == (unsigned)G - 1u) {
					for (int a = 0; a < ne; a++) atomicExch(gst + 4 + a, 0u);
					atomicExch(gst + 1, 0u); atomicAdd(gst, 1u);
				}
			}
			__syncwarp();
		};
	if (wid == NCW) {
		asm volatile("griddepcontrol.wait;" ::: "memory");
		int pk, pa, t0_;
		dec(0, pk, pa, t0_);
		if (lane == 0) issueB(pk, pa);
		int nsw = 1;
		const int j0 = min(RGV_BT1 ? 1 : NS, n);
		for (int j = 1; j < n; j++) {
			int kind, a, t;
			dec(j, kind, a, t);
			const bool nsh = (kind != pk || a != pa);
			if (j >= j0) {
				const int s = j % NS;
				if (j >= NS) rgv_wait(&empty[s], (unsigned)(((j / NS) - 1) & 1));
				if (lane == 0) issue(s, kind, sm[1 + a], t);
			}
			if (nsh) { pk = kind; pa = a; nsw++; }
		}
	} else if (wid == NCW + 2) {
		asm volatile("griddepcontrol.wait;" ::: "memory");
		int pk, pa, t0_;
		dec(0, pk, pa, t0_);
		int nsw = 1;
		for (int j = 1; j < n; j++) {
			int kind, a, t;
			dec(j, kind, a, t);
			if (kind != pk || a != pa) {
				rgv_wait(&bfree, (unsigned)((nsw - 1) & 1));
				if (kind == 2) pollReady(a);
				if (lane == 0) issueB(kind, a);
				pk = kind; pa = a; nsw++;
			}
		}
	} else if (wid == NCW + 1) {
		asm volatile("griddepcontrol.wait;" ::: "memory");
		int pk = 0, pa = -1, cnt = 0, off = 0, t0 = 0, tend = 0, ksh = 0;
		float gse = 0.f, rq0 = 1.f, rq1 = 1.f;
		if (RGV_PWS) rgv_wait(&wfull, 0u);
		auto publish = [&]() {
			rgo_fpa_cta();
			__syncwarp();
			ksh++;
			if (lane == 0) {
				for (int r = 0; r < cnt; r++)
					rgo_bst(inter + (size_t)(off + r) * HD + (size_t)t0 * 8, istg + (size_t)r * TSMAX * 8, (unsigned)(tend - t0) * 16u);
				rgo_bcommit();
				rgo_bwait0();
				rgo_fpa_glb();
				rgo_redrel(gst + 4 + pa, 1u);
			}
			__syncwarp();
		};
		for (int j = 0; j < n; j++) {
			const int sl = j % NP;
			int kind, a, t;
			dec(j, kind, a, t);
			if (kind != pk || a != pa) {
				pk = kind; pa = a; t0 = t;
				cnt = sm[1 + ACTMAX + a];
				off = sm[1 + 2 * ACTMAX + a];
				gse = (RGV_PWS ? swt[(kind == 1 ? 0 : 256) + sm[1 + a]] : __ldg((kind == 1 ? gs13 : gs2) + sm[1 + a])) * 128.f;
				rq0 = 1.f; rq1 = 1.f;
				if (PF && kind == 1) {
					const int q0 = 2 * c, q1 = 2 * c + 1;
					rq0 = rsqrtf(__ldcg(pssq + (q0 < cnt ? stos[off + q0] : 0)) * (1.f / HD) + PFOLD_EPS);
					rq1 = rsqrtf(__ldcg(pssq + (q1 < cnt ? stos[off + q1] : 0)) * (1.f / HD) + PFOLD_EPS);
				}
			}
			tend = t + 1;
			rgv_wait(&pfull[sl], (unsigned)((j / NP) & 1));
			float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll 4
			for (int q = 0; q < NCW; q++) {
				const float4 v = part[(sl * NCW + q) * 32 + lane];
				s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
			}
			__syncwarp();
			if (lane == 0) rgv_arrive(&pfree[sl]);
			if (kind == 1) {
#pragma unroll
				for (int l = 0; l < 2; l++) {
					const int pos = 2 * c + l;
					if (pos < cnt) {
						const float rq = PF ? (l ? rq1 : rq0) : 1.f;
						const float hg = (l ? s1 : s0) * gse * rq;
						const float hu = (l ? s3 : s2) * gse * rq;
						const float v = hg / (1.f + __expf(-hg)) * hu;
						istg[((size_t)pos * TSMAX + (t - t0)) * 8 + g] = __float2bfloat16_rn(v);
					}
				}
			} else {
				const int R0 = t * 16 + g, R1 = R0 + 8;
				const float p0 = (RGV_PWS ? swt[512 + R0] : __ldg(pw + R0)) * gse, p1 = (RGV_PWS ? swt[512 + R1] : __ldg(pw + R1)) * gse;
#pragma unroll
				for (int l = 0; l < 2; l++) {
					const int pos = 2 * c + l;
					const float z0 = (l ? s1 : s0) * p0, z1 = (l ? s3 : s2) * p1;
					if (pos < cnt) {
						zb[(size_t)(off + pos) * HD + R0] = __float2bfloat16_rn(z0);
						zb[(size_t)(off + pos) * HD + R1] = __float2bfloat16_rn(z1);
					}
					float v = z0 * z0 + z1 * z1;
					v += __shfl_xor_sync(0xffffffffu, v, 4);
					v += __shfl_xor_sync(0xffffffffu, v, 8);
					v += __shfl_xor_sync(0xffffffffu, v, 16);
					if (g == 0 && pos < cnt) DP_RED_SSQ(ssq + off + pos, v);
				}
			}
			if (kind == 1) {
				bool endsh = (j + 1 == n);
				if (!endsh) { int k2, a2, t2; dec(j + 1, k2, a2, t2); endsh = (k2 != 1 || a2 != a); }
				if (endsh) publish();
			}
		}
	} else {
		asm volatile("griddepcontrol.wait;" ::: "memory");
		if (b == 0 && tid == 0)
			for (int a = 1; a < ne - 1; a++) rgo_redrlx(gst + 4 + a, 1u);
		uint4 bq[UPW][2];
		int pk = 0, pa = -1, nsw = 0;
		for (int j = 0; j < n; j++) {
			const int s = j % NS, sl = j % NP;
			int kind, a, t;
			dec(j, kind, a, t);
			if (kind != pk || a != pa) {
				rgv_wait(&bfull, (unsigned)(nsw & 1));
				const int cnt_ = sm[1 + ACTMAX + a];
#pragma unroll
				for (int u = 0; u < UPW; u++) {
					if (g < cnt_) {
						const unsigned char* p = bbuf + (size_t)g * 8192 + ((size_t)(wid * UPW + u) * 8 + c * 2) * 16;
						bq[u][0] = rgv_lds128(p); bq[u][1] = rgv_lds128(p + 16);
					} else { bq[u][0] = make_uint4(0u, 0u, 0u, 0u); bq[u][1] = make_uint4(0u, 0u, 0u, 0u); }
				}
				__syncwarp();
				if (lane == 0) rgv_arrive(&bfree);
				nsw++;
				pk = kind; pa = a;
			}
			float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
			rgv_wait(&full[s], (unsigned)((j / NS) & 1));
			const unsigned char* sc = rgv_dsm + (size_t)s * STG;
			const unsigned char* ss = sc + TILE_C * 16;
			uint4 w[UPW];
			unsigned S2[UPW / 2];
#pragma unroll
			for (int u = 0; u < UPW; u++) {
				const int un = wid * UPW + u;
				w[u] = rgv_lds128(sc + ((size_t)un * 32 + lane) * 16);
				if (SQ) { if (u < 3) S2[u] = rgv_lds32(ss + ((size_t)(wid * E_QGS + u) * 32 + lane) * 4); }
				else if ((u & 1) == 0) S2[u >> 1] = rgv_lds32(ss + ((size_t)(un >> 1) * 32 + lane) * 4);
			}
			__syncwarp();
			if (lane == 0) rgv_arrive(&empty[s]);
			const unsigned zq = SQ ? q6z(S2[0], S2[1], S2[2]) : 0u;
#pragma unroll
			for (int u = 0; u < UPW; u++) {
				const unsigned S = SQ ? ((q6s(u, S2[0], S2[1], S2[2], zq) & 0x03F003F0u) | mul.q6) : sfbf(S2[u >> 1], u & 1), bsl = blo2(S), bsh = bhi2(S);
#pragma unroll
				for (int k = 0; k < 4; k++) {
					unsigned d[4];
					dqA<3>(u4c(w[u], k), d, mul);
					const unsigned a0_ = bmul2u(d[0], bsl), a1_ = bmul2u(d[1], bsh), a2_ = bmul2u(d[2], bsl), a3_ = bmul2u(d[3], bsh);
					const uint4& bv = bq[u][k >> 1];
					mma16816bf((k & 1) ? acc1 : acc0, a0_, a1_, a2_, a3_, (k & 1) ? bv.z : bv.x, (k & 1) ? bv.w : bv.y);
				}
			}
			if (j >= NP) rgv_wait(&pfree[sl], (unsigned)(((j / NP) - 1) & 1));
			part[(sl * NCW + wid) * 32 + lane] =
					make_float4(acc0[0] + acc1[0], acc0[1] + acc1[1], acc0[2] + acc1[2], acc0[3] + acc1[3]);
			__syncwarp();
			if (lane == 0) rgv_arrive(&pfull[sl]);
		}
	}
}
template <int NS, int PF, int PDL1, int SQ = 0>
static void rgo_launch(const uint4* c13, const unsigned* f13, const uint4* c2, const unsigned* f2, const float* gs13,
											 const float* gs2, const float* pw, const int* ids, int* meta, int* sor, float* ssq,
											 const __nv_bfloat16* x, __nv_bfloat16* inter, __nv_bfloat16* zb, const __nv_bfloat16* zr, int n_routes,
											 int TK, int ls, int lc, const float* pq, unsigned* gst, bool pdl, unsigned* tkp = nullptr) {
	auto kern = rgo_kernel<NS, PF, PDL1, SQ>;
	constexpr int smem = NS * rgvc::STG + rgvc::NP * rgvc::NCW * 32 * 16 + 8 * 8192 + (512 + HD) * 4 + 8 * RGO_TSMAX * 16;
	static bool init_ = false;
	if (!init_) {
		TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "rgo: smem");
		int dev = 0, nsm = 0, nb = 0;
		TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess,
								"rgo: device query");
		TORCH_CHECK(nsm == rgvc::GRID, "rgo: needs exactly ", rgvc::GRID, " SMs (one co-resident CTA each), device has ", nsm);
		TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, rgvc::NTH, smem) == cudaSuccess && nb >= 1,
								"rgo: one CTA per SM does not fit");
		init_ = true;
	}
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)rgvc::GRID);
	cfg.blockDim = dim3((unsigned)rgvc::NTH);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute attr[1];
	attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	attr[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = attr;
	cfg.numAttrs = pdl ? 1 : 0;
	TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, c13, f13, c2, f2, gs13, gs2, pw, ids, meta, sor, ssq, x, inter, zb, mk_mul(1), zr,
																 n_routes, TK, ls, lc, pq, gst, tkp) == cudaSuccess, "rgo: launch");
}
void rgo(torch::Tensor c13, torch::Tensor f13, torch::Tensor c2, torch::Tensor f2, torch::Tensor gs13, torch::Tensor gs2,
				 torch::Tensor pw, torch::Tensor ids, torch::Tensor meta, torch::Tensor sor, torch::Tensor ssq, torch::Tensor x,
				 torch::Tensor inter, torch::Tensor zb, torch::Tensor zrow, int64_t n_routes, int64_t TK, int64_t ls, int64_t lc, int64_t sq) {
	TORCH_CHECK(n_routes <= 8 * TK && n_routes <= rgvc::RMAX && TK >= 1 && TK <= 8, "rgo: T <= 8 only");
	TORCH_CHECK(!sq || (f13.numel() * f13.element_size() * 32 == c13.numel() * c13.element_size() * E_QGS &&
		f2.numel() * f2.element_size() * 32 == c2.numel() * c2.element_size() * E_QGS), "rgo: q6 scale image size");
	const float* pq = g_rgx_pssq; g_rgx_pssq = nullptr;
	const bool p1 = g_rgx_pdl1 && pq != nullptr && n_routes == TK; g_rgx_pdl1 = false;
	TORCH_CHECK(!g_rgx_fwz, "rgo: no FWZ variant"); g_rgx_fwz = false;
	static unsigned* gsts[64] = {};
	int dev_ = 0;
	TORCH_CHECK(cudaGetDevice(&dev_) == cudaSuccess && dev_ < 64, "rgo: device");
	if (gsts[dev_] == nullptr) TORCH_CHECK(cudaGetSymbolAddress((void**)&gsts[dev_], g_rgo_st) == cudaSuccess, "rgo: state");
	unsigned* gst = gsts[dev_];
	const uint4* c13p = reinterpret_cast<const uint4*>(c13.data_ptr<uint8_t>());
	const unsigned* f13p = reinterpret_cast<const unsigned*>(f13.data_ptr());
	const uint4* c2p = reinterpret_cast<const uint4*>(c2.data_ptr<uint8_t>());
	const unsigned* f2p = reinterpret_cast<const unsigned*>(f2.data_ptr());
	const float* g13 = gs13.data_ptr<float>();
	const float* g2 = gs2.data_ptr<float>();
	const float* wp = pw.data_ptr<float>();
	const int* ip = ids.data_ptr<int>();
	int* mp = meta.data_ptr<int>();
	int* sp = sor.data_ptr<int>();
	float* qp = ssq.data_ptr<float>();
	const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
	__nv_bfloat16* hp = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
	__nv_bfloat16* zp = reinterpret_cast<__nv_bfloat16*>(zb.data_ptr());
	const __nv_bfloat16* zr = reinterpret_cast<const __nv_bfloat16*>(zrow.data_ptr());
	const int nr = (int)n_routes, tk = (int)TK, l0 = (int)ls, l1 = (int)lc;
	const bool pdl = p1 || nr > tk;
	if (sq) {
	if (pq != nullptr && p1) rgo_launch<RGV_NS, 1, 1, 1>(c13p, f13p, c2p, f2p, g13, g2, wp, ip, mp, sp, qp, xp, hp, zp, zr, nr, tk, l0, l1, pq, gst, pdl, g_rgx_tk);
	else if (pq != nullptr) rgo_launch<RGV_NS, 1, 0, 1>(c13p, f13p, c2p, f2p, g13, g2, wp, ip, mp, sp, qp, xp, hp, zp, zr, nr, tk, l0, l1, pq, gst, pdl);
	else rgo_launch<RGV_NS, 0, 0, 1>(c13p, f13p, c2p, f2p, g13, g2, wp, ip, mp, sp, qp, xp, hp, zp, zr, nr, tk, l0, l1, nullptr, gst, pdl);
	} else {
	if (pq != nullptr && p1) rgo_launch<RGV_NS, 1, 1>(c13p, f13p, c2p, f2p, g13, g2, wp, ip, mp, sp, qp, xp, hp, zp, zr, nr, tk, l0, l1, pq, gst, pdl, g_rgx_tk);
	else if (pq != nullptr) rgo_launch<RGV_NS, 1, 0>(c13p, f13p, c2p, f2p, g13, g2, wp, ip, mp, sp, qp, xp, hp, zp, zr, nr, tk, l0, l1, pq, gst, pdl);
	else rgo_launch<RGV_NS, 0, 0>(c13p, f13p, c2p, f2p, g13, g2, wp, ip, mp, sp, qp, xp, hp, zp, zr, nr, tk, l0, l1, nullptr, gst, pdl);
	}
}
''',
])
_G12_SRC_T0 = Template(r'''template <int S>
${V0}                         const float* __restrict__ bias, const int* __restrict__ ls_ptr,
                         int* __restrict__ ids, float* __restrict__ wts,
${V1} asm volatile("griddepcontrol.wait;" ::: "memory");
 const int lane = threadIdx.x & 31;
 const int t = blockIdx.x * 8 + (threadIdx.x >> 5);
${V2} float sc[8], b[8];
 int ls0 = 0;
 if constexpr (S <= 2) {
  float pv[8][S], bv[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
   for (int s = 0; s < S; ++s) pv[j][s] = __ldcg(P + (long)s * ss + (long)t * st + lane + 32 * j);
#pragma unroll
  for (int j = 0; j < 8; ++j) bv[j] = __ldcg(bias + lane + 32 * j);
  ls0 = ls_ptr[0];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
   float l = 0.f;
#pragma unroll
   for (int s = 0; s < S; ++s) l += pv[j][s];
   sc[j] = 1.f / (1.f + __expf(-l * mult));
   b[j] = sc[j] + bv[j];
  }
 } else {
#pragma unroll
 for (int j = 0; j < 8; ++j) {
  const int e = lane + 32 * j;
  float v[S];
#pragma unroll
  for (int s = 0; s < S; ++s) v[s] = __ldcg(P + (long)s * ss + (long)t * st + e);
  float l = 0.f;
#pragma unroll
  for (int s = 0; s < S; ++s) l += v[s];
  sc[j] = 1.f / (1.f + __expf(-l * mult));
  b[j] = sc[j] + bias[e];
 }
 }
 int pe = 0;
 float ps = 0.f;
#pragma unroll 1
 for (int r = 0; r < 8; ++r) {
  float bv = b[0];
  int bj = 0;
#pragma unroll
  for (int j = 1; j < 8; ++j)
   if (b[j] > bv) { bv = b[j]; bj = j; }
  int be = lane + 32 * bj;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
   const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
   const int oe = __shfl_xor_sync(0xffffffffu, be, o);
   if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
  }
  const int wl = be & 31, wj = be >> 5;
  float mine = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
   if (j == wj) {
    mine = sc[j];
    if (lane == wl) b[j] = -INFINITY;
   }
  }
  const float s_r = __shfl_sync(0xffffffffu, mine, wl);
  if (lane == r) { pe = be; ps = s_r; }
 }
 float tot = 0.f;
#pragma unroll
 for (int i = 0; i < 8; ++i) tot += __shfl_sync(0xffffffffu, ps, i);
 if (lane < 8) {
  const long o = (long)t * 8 + lane;
  ids[o] = pe;
  wts[o] = ps / (tot + eps);
  const int lid = (pe - (S <= 2 ? ls0 : ls_ptr[0]) + 256) % 256;
  lids[o] = lid < local ? lid : -1;
 }
${V3}}''')
_G12_SRC = "".join([
r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cooperative_groups.h>
#define DEV __device__ __forceinline__
DEV void g12_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
static bool g_nopdl = false;
void g12_nopdl_next() { g_nopdl = true; }
static const __nv_bfloat16* g_fold_w = nullptr;
static float* g_fold_ssq = nullptr;
static int g_fold_used = 0;
void g12_fold_next(at::Tensor w, at::Tensor ssq) {
 g_fold_w = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
 g_fold_ssq = ssq.data_ptr<float>();
 g_fold_used = 0;
}
int64_t g12_fold_used() { const int u = g_fold_used; g_fold_w = nullptr; g_fold_ssq = nullptr; g_fold_used = 0; return u; }
template <typename... KA, typename... A>
static void g12_launch(void (*kern)(KA...), dim3 g, dim3 b, size_t sh, cudaStream_t st, A... args) {
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = g;
 cfg.blockDim = b;
 cfg.dynamicSmemBytes = sh;
 cfg.stream = st;
 cudaLaunchAttribute attr[1];
 attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attr[0].val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = attr;
 cfg.numAttrs = g_nopdl ? 0 : 1;
 g_nopdl = false;
 const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);
 TORCH_CHECK(e == cudaSuccess, "g12 launch: ", cudaGetErrorString(e));
}
template <int LDM>
DEV uint4 ldw(const uint4* p) {
 uint4 r;
 if constexpr (LDM == 0) {
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
    : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
 } else if constexpr (LDM == 1) {
  r = __ldcs(p);
 } else {
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
    : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
 }
 return r;
}
DEV void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
         uint32_t b0, uint32_t b1) {
 asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
   "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t andor(uint32_t a, uint32_t b, uint32_t c) {
 uint32_t d;
 asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
 return d;
}
DEV void g12_dec(uint32_t la, uint32_t lb, uint32_t x, uint32_t km, uint32_t kc, uint32_t& a0,
        uint32_t& a1, uint32_t& a2, uint32_t& a3) {
 const uint32_t ha = andor(x, km, kc);
 const uint32_t hb = andor(__funnelshift_l(x, x, 4), km, kc);
 a0 = __byte_perm(la, ha, 0x5140);
 a1 = __byte_perm(la, ha, 0x7362);
 a2 = __byte_perm(lb, hb, 0x5140);
 a3 = __byte_perm(lb, hb, 0x7362);
}
DEV void g12_frag(uint32_t la, uint32_t lb, uint32_t x, uint32_t b0, uint32_t b1, uint32_t km,
         uint32_t kc, float (&acc)[4]) {
 uint32_t a0, a1, a2, a3;
 g12_dec(la, lb, x, km, kc, a0, a1, a2, a3);
 mma16816(acc, a0, a1, a2, a3, b0, b1);
}
template <int MAXP, int MT, int NTHR>
struct Esc2 {
 static constexpr int PP = (MAXP * MT + NTHR - 1) / NTHR;
 int2 en[PP];
 unsigned xr[PP];
 DEV void load(const int2* __restrict__ pt, int rt) {
#pragma unroll
  for (int j = 0; j < PP; ++j) {
   const int pid = threadIdx.x + j * NTHR;
   const int e = pid / MT;
   if (e < MAXP) {
    const int2* a = pt + (size_t)rt * MAXP + e;
    asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(en[j].x), "=r"(en[j].y) : "l"(a));
   } else {
    en[j] = make_int2((int)0xFFFF0000, 0);
   }
  }
 }
 DEV void gather(const __nv_bfloat16* __restrict__ xh, int m, int K) {
#pragma unroll
  for (int j = 0; j < PP; ++j) {
   const int pid = threadIdx.x + j * NTHR;
   const int tk = pid % MT;
   const unsigned r = (unsigned)en[j].x >> 16;
   if (r < 16u && tk < m) {
    const unsigned* a = reinterpret_cast<const unsigned*>(xh + (size_t)tk * K + (en[j].x & 0xFFFE));
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(xr[j]) : "l"(a));
   } else {
    xr[j] = 0u;
   }
  }
 }
 DEV void stage(int* srow, float* sc, float vdec) {
#pragma unroll
  for (int j = 0; j < PP; ++j) {
   const int pid = threadIdx.x + j * NTHR;
   const int e = pid / MT, tk = pid % MT;
   if (e < MAXP) {
    if (tk == 0) srow[e] = (int)((unsigned)en[j].x >> 16);
    const unsigned xh16 = (en[j].x & 1) ? (xr[j] >> 16) : (xr[j] & 0xFFFFu);
    sc[e * MT + tk] = (__int_as_float(en[j].y) - vdec) * __int_as_float(xh16 << 16);
   }
  }
 }
 DEV float fix_warp(float vdec) const {
  const int lane = threadIdx.x & 31;
  const unsigned r = (unsigned)en[0].x >> 16;
  const unsigned xh16 = (en[0].x & 1) ? (xr[0] >> 16) : (xr[0] & 0xFFFFu);
  const float c = (r < 16u) ? (__int_as_float(en[0].y) - vdec) * __int_as_float(xh16 << 16) : 0.f;
  const int rr = (r < 16u) ? (int)r : -1;
  float s = 0.f;
#pragma unroll
  for (int e = 0; e < MAXP; ++e) {
   const int re = __shfl_sync(0xffffffffu, rr, e);
   const float ce = __shfl_sync(0xffffffffu, c, e);
   s += (re == lane) ? ce : 0.f;
  }
  return s;
 }
 DEV static float fix(const int* srow, const float* sc, int tok, int row) {
  float s = 0.f;
#pragma unroll 8
  for (int e = 0; e < MAXP; ++e)
   if (srow[e] == row) s += sc[e * MT + tok];
  return s;
 }
};
template <bool G12, int KS, int SPW, int U, int LDM, int MODE, int MAXP>
__global__ void __launch_bounds__(KS * 32, KS >= 16 ? 2 : 1)
gemv_k(const uint4* __restrict__ wp, const uint4* __restrict__ xg,
   const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,
   const int2* __restrict__ pt, float vdec, float oscale, int nc,
   unsigned* __restrict__ sink, uint32_t km, uint32_t kc) {
 constexpr int NP = G12 ? 3 : 4;
 const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
 const int g = lane >> 2, t = lane & 3;
 const int rt = blockIdx.x;
 const int c0 = w * SPW;
 const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
 const uint4* xp = xg + (size_t)c0 * 8 + 2 * t;
 __shared__ float red[KS][16];
 uint4 buf[U][NP];
 uint4 xb[U][2];
 Esc2<(MAXP > 0 ? MAXP : 1), 1, KS * 32> pch;
#pragma unroll
 for (int u = 0; u < U; ++u) {
#pragma unroll
  for (int q = 0; q < NP; ++q) buf[u][q] = ldw<LDM>(p + (size_t)u * (NP * 32) + q * 32);
 }
 if constexpr (MODE == 0 && MAXP > 0) pch.load(pt, rt);
 g12_pdl_wait();
#pragma unroll
 for (int u = 0; u < U; ++u) {
  if constexpr (MODE == 0 || MODE == 3) {
   xb[u][0] = __ldcg(xp + u * 8);
   xb[u][1] = __ldcg(xp + u * 8 + 1);
  }
 }
 if constexpr (MODE == 0 && MAXP > 0) pch.gather(xh, 1, nc * 64);
 float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
 unsigned xo = 0;
#pragma unroll 1
 for (int s0 = 0; s0 < SPW; s0 += U) {
#pragma unroll
  for (int u = 0; u < U; ++u) {
   const int s = s0 + u;
   if constexpr (MODE == 2) {
    const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];
    uint32_t d0, d1, d2, d3;
    g12_dec(a.x, a.y, xx.x, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;
    g12_dec(a.z, a.w, xx.y, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;
    g12_dec(b.x, b.y, xx.z, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;
    g12_dec(b.z, b.w, xx.w, km, kc, d0, d1, d2, d3); xo ^= d0 ^ d1 ^ d2 ^ d3;
   } else if constexpr (MODE == 3) {
    const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];
    mma16816(acc[0], a.x, a.y, xx.x, xx.y, xb[u][0].x, xb[u][0].y);
    mma16816(acc[1], a.z, a.w, xx.z, xx.w, xb[u][0].z, xb[u][0].w);
    mma16816(acc[0], b.x, b.y, a.x ^ b.z, b.w, xb[u][1].x, xb[u][1].y);
    mma16816(acc[1], b.z, b.w, a.y ^ b.x, xx.w, xb[u][1].z, xb[u][1].w);
   } else if constexpr (MODE == 0) {
    if constexpr (G12) {
     const uint4 a = buf[u][0], b = buf[u][1], xx = buf[u][2];
     g12_frag(a.x, a.y, xx.x, xb[u][0].x, xb[u][0].y, km, kc, acc[0]);
     g12_frag(a.z, a.w, xx.y, xb[u][0].z, xb[u][0].w, km, kc, acc[1]);
     g12_frag(b.x, b.y, xx.z, xb[u][1].x, xb[u][1].y, km, kc, acc[0]);
     g12_frag(b.z, b.w, xx.w, xb[u][1].z, xb[u][1].w, km, kc, acc[1]);
    } else {
     mma16816(acc[0], buf[u][0].x, buf[u][0].y, buf[u][0].z, buf[u][0].w, xb[u][0].x, xb[u][0].y);
     mma16816(acc[1], buf[u][1].x, buf[u][1].y, buf[u][1].z, buf[u][1].w, xb[u][0].z, xb[u][0].w);
     mma16816(acc[0], buf[u][2].x, buf[u][2].y, buf[u][2].z, buf[u][2].w, xb[u][1].x, xb[u][1].y);
     mma16816(acc[1], buf[u][3].x, buf[u][3].y, buf[u][3].z, buf[u][3].w, xb[u][1].z, xb[u][1].w);
    }
   } else {
#pragma unroll
    for (int q = 0; q < NP; ++q) xo ^= buf[u][q].x ^ buf[u][q].y ^ buf[u][q].z ^ buf[u][q].w;
   }
   if (s + U < SPW) {
#pragma unroll
    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<LDM>(p + (size_t)(s + U) * (NP * 32) + q * 32);
    if constexpr (MODE == 0 || MODE == 3) {
     xb[u][0] = __ldcg(xp + (s + U) * 8);
     xb[u][1] = __ldcg(xp + (s + U) * 8 + 1);
    }
   }
  }
 }
 asm volatile("griddepcontrol.launch_dependents;");
 if constexpr (MODE == 1 || MODE == 2) {
  if (xo == 0x9e3779b9u) sink[0] = xo;
  return;
 } else {
  const float r0 = acc[0][0] + acc[1][0];
  const float r1 = acc[0][2] + acc[1][2];
  if (t == 0) {
   red[w][g] = r0;
   red[w][g + 8] = r1;
  }
  __syncthreads();
  if (w == 0) {
   float s = 0.f;
#pragma unroll
   for (int i = 0; i < KS; ++i) s += red[i][lane & 15];
   if constexpr (MODE == 0 && MAXP > 0) s += pch.fix_warp(vdec);
   if (lane < 16) y[(size_t)rt * 16 + lane] = __float2bfloat16(s * oscale);
  }
 }
}
template <int XL>
DEV uint4 gk_ldx(const uint4* p) {
 if constexpr (XL == 2) {
  uint4 r;
  asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
 } else if constexpr (XL != 0) return __ldg(p);
 else return __ldcg(p);
}
template <bool G12, int KS, int SPW, int U, int MT, int XL = 0, int PC = 0>
__global__ void __launch_bounds__(KS * 32, KS >= 16 ? 2 : 1)
gemm_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh,
   __nv_bfloat16* __restrict__ y, const int2* __restrict__ pt, float vdec, float oscale,
   int nc, int m, int n, int ldy, uint32_t km, uint32_t kc, const __nv_bfloat16* __restrict__ fw,
   float* __restrict__ fssq) {
 constexpr int NP = G12 ? 3 : 4;
 constexpr int NT = MT / 8;
 constexpr int MAXP = G12 ? 32 : 0;
 const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
 const int g = lane >> 2, t = lane & 3;
 const int rt = blockIdx.x;
 const int c0 = w * SPW;
 const int K = nc * 64;
 const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
 const uint4* xp[NT];
#pragma unroll
 for (int q = 0; q < NT; ++q) {
  const int tok = min(8 * q + g, m - 1);
  xp[q] = reinterpret_cast<const uint4*>(xh + (size_t)tok * K) + (size_t)c0 * 8 + 2 * t;
 }
 __shared__ float red[KS][MT][16];
 __shared__ int s_row[(MAXP > 0 ? MAXP : 1)];
 __shared__ float s_c[(MAXP > 0 ? MAXP : 1) * MT];
 uint4 buf[U][NP];
 uint4 xb[U][NT][2];
 Esc2<(MAXP > 0 ? MAXP : 1), MT, KS * 32> pch;
 if constexpr (PC != 0) {
  const unsigned long long wt_ = (unsigned long long)PC * (unsigned)rt;
  if (wt_ > 0) {
   unsigned long long t0_, t_;
   asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0_));
   do { __nanosleep(64); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); } while (t_ - t0_ < wt_);
  }
 }
#pragma unroll
 for (int u = 0; u < U; ++u) {
#pragma unroll
  for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)u * (NP * 32) + q * 32);
 }
 if constexpr (MAXP > 0) pch.load(pt, rt);
 if (nc > 0) g12_pdl_wait();
#pragma unroll
 for (int u = 0; u < U; ++u) {
#pragma unroll
  for (int q = 0; q < NT; ++q) {
   xb[u][q][0] = gk_ldx<XL>(xp[q] + u * 8);
   xb[u][q][1] = gk_ldx<XL>(xp[q] + u * 8 + 1);
  }
 }
 if constexpr (MAXP > 0 && XL != 1) pch.gather(xh, m, K);
 float acc[NT][4];
#pragma unroll
 for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
#pragma unroll 1
 for (int s0 = 0; s0 < SPW; s0 += U) {
#pragma unroll
  for (int u = 0; u < U; ++u) {
   const int s = s0 + u;
   if constexpr (MAXP > 0 && XL == 1) { if (u == 0 && s0 == SPW - U) pch.gather(xh, m, K); }
#pragma unroll
   for (int j = 0; j < 4; ++j) {
    uint32_t a0, a1, a2, a3;
    if constexpr (G12) {
     const uint32_t la = j < 2 ? (j == 0 ? buf[u][0].x : buf[u][0].z) : (j == 2 ? buf[u][1].x : buf[u][1].z);
     const uint32_t lb = j < 2 ? (j == 0 ? buf[u][0].y : buf[u][0].w) : (j == 2 ? buf[u][1].y : buf[u][1].w);
     const uint32_t xx = j == 0 ? buf[u][2].x : j == 1 ? buf[u][2].y : j == 2 ? buf[u][2].z : buf[u][2].w;
     g12_dec(la, lb, xx, km, kc, a0, a1, a2, a3);
    } else {
     a0 = buf[u][j].x; a1 = buf[u][j].y; a2 = buf[u][j].z; a3 = buf[u][j].w;
    }
#pragma unroll
    for (int q = 0; q < NT; ++q) {
     const uint4 xv = xb[u][q][j >> 1];
     mma16816(acc[q], a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
    }
   }
   if (s + U < SPW) {
#pragma unroll
    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)(s + U) * (NP * 32) + q * 32);
#pragma unroll
    for (int q = 0; q < NT; ++q) {
     xb[u][q][0] = gk_ldx<XL>(xp[q] + (s + U) * 8);
     xb[u][q][1] = gk_ldx<XL>(xp[q] + (s + U) * 8 + 1);
    }
   }
  }
 }
 asm volatile("griddepcontrol.launch_dependents;");
#pragma unroll
 for (int q = 0; q < NT; ++q) {
  red[w][8 * q + 2 * t][g] = acc[q][0];
  red[w][8 * q + 2 * t + 1][g] = acc[q][1];
  red[w][8 * q + 2 * t][g + 8] = acc[q][2];
  red[w][8 * q + 2 * t + 1][g + 8] = acc[q][3];
 }
 if constexpr (MAXP > 0) pch.stage(s_row, s_c, vdec);
 const float fwr_ = (fw != nullptr) ? __bfloat162float(fw[(size_t)rt * 16 + (threadIdx.x & 15)]) : 0.f;
 __syncthreads();
 if (fw == nullptr) {
 for (int i = threadIdx.x; i < m * 16; i += KS * 32) {
  const int tok = i >> 4, row = i & 15;
  float sum = 0.f;
#pragma unroll
  for (int ww = 0; ww < KS; ++ww) sum += red[ww][tok][row];
  if constexpr (MAXP > 0) sum += pch.fix(s_row, s_c, tok, row);
  y[(size_t)tok * ldy + (size_t)rt * 16 + row] = __float2bfloat16(sum * oscale);
 }
 } else {
  for (int i0 = 0; i0 < m * 16; i0 += KS * 32) {
   const int i = i0 + (int)threadIdx.x;
   float q2 = 0.f;
   if (i < m * 16) {
    const int tok = i >> 4, row = i & 15;
    float sum = 0.f;
#pragma unroll
    for (int ww = 0; ww < KS; ++ww) sum += red[ww][tok][row];
    if constexpr (MAXP > 0) sum += pch.fix(s_row, s_c, tok, row);
    const float yb = __bfloat162float(__float2bfloat16(sum * oscale));
    q2 = yb * yb;
    y[(size_t)tok * ldy + (size_t)rt * 16 + row] = __float2bfloat16(yb * fwr_);
   }
#pragma unroll
   for (int o = 8; o >= 1; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
   if ((threadIdx.x & 15) == 0 && i < m * 16) atomicAdd(fssq + (i >> 4), q2);
  }
 }
}
#define GTV_MINB16 1
template <int KS, int SPW, int RT, int MT>
__global__ void __launch_bounds__(KS * 32, KS == 8 ? (MT == 8 ? 4 : 2) : GTV_MINB16)
gtv_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,
      const int2* __restrict__ pt, float vdec, float oscale, int nc, int m, int n, int ldy, uint32_t km, uint32_t kc,
      int dly) {
 constexpr int NP = 3, NT = MT / 8, MAXP = 32, U = SPW;
 extern __shared__ __align__(128) uint4 gsm[];
 __shared__ __align__(8) unsigned long long gbar;
 __shared__ float red[KS][MT][16];
 __shared__ int s_row[MAXP];
 __shared__ float s_c[MAXP * MT];
 const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
 const int g = lane >> 2, t = lane & 3;
 const int rt0 = blockIdx.x * RT;
 const int c0 = w * SPW;
 const int K = nc * 64;
 const unsigned bar = (unsigned)__cvta_generic_to_shared(&gbar);
 const unsigned bytes = (unsigned)(nc * RT) * 1536u;
 if (threadIdx.x == 0) {
''',
_MOELO_B5,
r'''  const char* src = reinterpret_cast<const char*>(wp + (size_t)rt0 * nc * 96);
  const unsigned dst = (unsigned)__cvta_generic_to_shared(gsm);
  for (unsigned off = 0; off < bytes; off += 24576u) {
   const unsigned sz = min(24576u, bytes - off);
   asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                :: "r"(dst + off), "l"(src + off), "r"(sz), "r"(bar) : "memory");
  }
 }
 const uint4* xp[NT];
#pragma unroll
 for (int q = 0; q < NT; ++q) {
  const int tok = min(8 * q + g, m - 1);
  xp[q] = reinterpret_cast<const uint4*>(xh + (size_t)tok * K) + (size_t)c0 * 8 + 2 * t;
 }
 Esc2<MAXP, MT, KS * 32> pch[RT];
#pragma unroll
 for (int tt = 0; tt < RT; ++tt) pch[tt].load(pt, rt0 + tt);
 __syncthreads();
 asm volatile("griddepcontrol.launch_dependents;");
 if (nc > 0) g12_pdl_wait();
 uint4 xb[U][NT][2];
#pragma unroll
 for (int u = 0; u < U; ++u) {
#pragma unroll
  for (int q = 0; q < NT; ++q) {
   xb[u][q][0] = __ldcg(xp[q] + u * 8);
   xb[u][q][1] = __ldcg(xp[q] + u * 8 + 1);
  }
 }
#pragma unroll
 for (int tt = 0; tt < RT; ++tt) pch[tt].gather(xh, m, K);
''',
_MOELO_B6,
r'''#pragma unroll 1
 for (int tt = 0; tt < RT; ++tt) {
  const int rt = rt0 + tt;
  float acc[NT][4];
#pragma unroll
  for (int q = 0; q < NT; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
#pragma unroll
  for (int u = 0; u < U; ++u) {
   uint4 buf[NP];
#pragma unroll
   for (int q = 0; q < NP; ++q) buf[q] = gsm[(size_t)(tt * nc + c0 + u) * (NP * 32) + q * 32 + lane];
#pragma unroll
   for (int j = 0; j < 4; ++j) {
    uint32_t a0, a1, a2, a3;
    const uint32_t la = j < 2 ? (j == 0 ? buf[0].x : buf[0].z) : (j == 2 ? buf[1].x : buf[1].z);
    const uint32_t lb = j < 2 ? (j == 0 ? buf[0].y : buf[0].w) : (j == 2 ? buf[1].y : buf[1].w);
    const uint32_t xx = j == 0 ? buf[2].x : j == 1 ? buf[2].y : j == 2 ? buf[2].z : buf[2].w;
    g12_dec(la, lb, xx, km, kc, a0, a1, a2, a3);
#pragma unroll
    for (int q = 0; q < NT; ++q) {
     const uint4 xv = xb[u][q][j >> 1];
     mma16816(acc[q], a0, a1, a2, a3, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
    }
   }
  }
  if (tt > 0) __syncthreads();
#pragma unroll
  for (int q = 0; q < NT; ++q) {
   red[w][8 * q + 2 * t][g] = acc[q][0];
   red[w][8 * q + 2 * t + 1][g] = acc[q][1];
   red[w][8 * q + 2 * t][g + 8] = acc[q][2];
   red[w][8 * q + 2 * t + 1][g + 8] = acc[q][3];
  }
  pch[tt].stage(s_row, s_c, vdec);
  __syncthreads();
  for (int i = threadIdx.x; i < m * 16; i += KS * 32) {
   const int tok = i >> 4, row = i & 15;
   float sum = 0.f;
#pragma unroll
   for (int ww = 0; ww < KS; ++ww) sum += red[ww][tok][row];
   sum += pch[tt].fix(s_row, s_c, tok, row);
   y[(size_t)tok * ldy + (size_t)rt * 16 + row] = __float2bfloat16(sum * oscale);
  }
 }
}
template <int MAXP>
__global__ void __maxnreg__(112)
gtv_pd_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,
         const int2* __restrict__ pt, float vdec, float oscale, uint32_t km, uint32_t kc, int dly,
         const char* __restrict__ pfa, int pfn) {
 constexpr int NC = 16, MT = 8, U = 4, NP = 3, K = NC * 64, NTHR = 128;
 constexpr unsigned bytes = NC * 1536u;
 extern __shared__ __align__(128) uint4 gsm[];
 __shared__ __align__(8) unsigned long long gbar;
 __shared__ float red[8][MT][16];
 __shared__ int s_row[MAXP];
 __shared__ float s_c[MAXP * MT];
 const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
 const int g = lane >> 2, t = lane & 3;
 const int rt = blockIdx.x;
 const unsigned bar = (unsigned)__cvta_generic_to_shared(&gbar);
 if (threadIdx.x == 0) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  if (dly > 0) {
   const unsigned long long wt_ = (unsigned long long)(dly & 0xFFFFF) + (unsigned long long)(dly >> 20) * (unsigned)rt;
   unsigned long long t0_, t_;
   asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0_));
   if (wt_ > 0)
    do { __nanosleep(64); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); } while (t_ - t0_ < wt_);
  }
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"((unsigned)__cvta_generic_to_shared(gsm)), "l"(reinterpret_cast<const char*>(wp + (size_t)rt * NC * 96)),
                  "r"(bytes), "r"(bar) : "memory");
 }
 const uint4* xp = reinterpret_cast<const uint4*>(xh) + (size_t)(w * U) * 8 + 2 * t;
 Esc2<MAXP, MT, NTHR> pch;
 pch.load(pt, rt);
''',
_MOELO_B11,
r''' if (threadIdx.x < 16) {
#pragma unroll
  for (int e = 0; e < MAXP; ++e) emask |= (s_row[e] == (int)threadIdx.x ? 1u : 0u) << e;
 }
''',
_MOELO_B6,
r''' uint32_t A[U][4][4];
#pragma unroll
 for (int u = 0; u < U; ++u) {
  uint4 buf[NP];
#pragma unroll
  for (int q = 0; q < NP; ++q) buf[q] = gsm[(size_t)(w * U + u) * (NP * 32) + q * 32 + lane];
''',
_MOELO_B4,
r''' {
  __shared__ unsigned s_pin_;
  unsigned x_ = 0u;
#pragma unroll
  for (int u = 0; u < U; ++u)
#pragma unroll
   for (int j = 0; j < 4; ++j) x_ ^= A[u][j][0] ^ A[u][j][1] ^ A[u][j][2] ^ A[u][j][3];
  if (x_ == 0x9e3779b9u) *(volatile unsigned*)&s_pin_ = x_;
 }
 g12_pdl_wait();
 if (threadIdx.x == 0) {
  for (int i = blockIdx.x; i < pfn; i += gridDim.x)
   asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(pfa + (long long)i * 32768), "r"(32768) : "memory");
 }
 uint4 xb[U][2];
#pragma unroll
 for (int u = 0; u < U; ++u) {
  xb[u][0] = __ldcg(xp + u * 8);
  xb[u][1] = __ldcg(xp + u * 8 + 1);
 }
 pch.gather(xh, 1, K);
 float acc[2][4];
#pragma unroll
 for (int h = 0; h < 2; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
#pragma unroll
 for (int u = 0; u < 2; ++u) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int uu = 2 * h + u;
    const uint4 xv = xb[uu][j >> 1];
    mma16816(acc[h], A[uu][j][0], A[uu][j][1], A[uu][j][2], A[uu][j][3], (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
   }
  }
 }
#pragma unroll
 for (int h = 0; h < 2; ++h) {
  red[2 * w + h][2 * t][g] = acc[h][0];
  red[2 * w + h][2 * t + 1][g] = acc[h][1];
  red[2 * w + h][2 * t][g + 8] = acc[h][2];
  red[2 * w + h][2 * t + 1][g + 8] = acc[h][3];
 }
''',
_MOELO_B8,
r''' if (threadIdx.x < 16) {
  const int row = threadIdx.x;
  float sum = 0.f;
#pragma unroll
  for (int ww = 0; ww < 8; ++ww) sum += red[ww][0][row];
  float s = 0.f;
  for (unsigned mm = emask; mm; mm &= mm - 1u) s += s_c[(__ffs(mm) - 1) * MT];
  sum += s;
  y[(size_t)rt * 16 + row] = __float2bfloat16(sum * oscale);
 }
}
void gtv_pf_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m,
        int64_t n, int64_t k, int64_t ks, int64_t ldy, int64_t dly, int64_t pfa, int64_t pfn) {
 const int nc = (int)(k / 64);
 TORCH_CHECK(m == 1 && ks == 8 && nc == 16 && dly >= 0 && n % 16 == 0, "gtv_pf: T = 1 o only");
 const int smem = nc * 1536;
 auto st = at::cuda::getCurrentCUDAStream();
 static bool set = false;
 if (!set) {
  TORCH_CHECK(cudaFuncSetAttribute(gtv_pd_k<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
              "gtv_pd: smem attribute");
  set = true;
 }
 g12_launch(gtv_pd_k<32>, dim3((unsigned)(n / 16)), dim3(128), (size_t)smem, st,
     reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
     reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()),
     (float)vdec, (float)oscale, 0x87878787u, 0x38383838u, (int)dly, reinterpret_cast<const char*>(pfa), (int)pfn);
}
template <int MAXP>
__global__ void __launch_bounds__(512, 1)
gtv_upd_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ xh, __nv_bfloat16* __restrict__ y,
          const int2* __restrict__ pt, float vdec, float oscale, int m, int ldy, uint32_t km, uint32_t kc, int dly) {
 constexpr int KS = 16, U = 4, NC = KS * U, MT = 8, NP = 3, K = NC * 64, NTHR = KS * 32;
 constexpr unsigned bytes = NC * 1536u;
 extern __shared__ __align__(128) uint4 gsm[];
 __shared__ __align__(8) unsigned long long gbar;
 __shared__ float red[KS][MT][16];
 __shared__ int s_row[MAXP];
 __shared__ float s_c[MAXP * MT];
 const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
 const int g = lane >> 2, t = lane & 3;
 const int rt = blockIdx.x;
 const int c0 = w * U;
 const unsigned bar = (unsigned)__cvta_generic_to_shared(&gbar);
 if (threadIdx.x == 0) {
''',
_MOELO_B5,
r'''  const char* src = reinterpret_cast<const char*>(wp + (size_t)rt * NC * 96);
  const unsigned dst = (unsigned)__cvta_generic_to_shared(gsm);
#pragma unroll 1
  for (unsigned off = 0; off < bytes; off += 24576u) {
   const unsigned sz = min(24576u, bytes - off);
   asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                :: "r"(dst + off), "l"(src + off), "r"(sz), "r"(bar) : "memory");
  }
 }
 const int tok_l = min(g, m - 1);
 const uint4* xp = reinterpret_cast<const uint4*>(xh + (size_t)tok_l * K) + (size_t)c0 * 8 + 2 * t;
 Esc2<MAXP, MT, NTHR> pch;
 pch.load(pt, rt);
''',
_MOELO_B11,
r''' if (threadIdx.x < m * 16) {
  const int row = threadIdx.x & 15;
#pragma unroll
  for (int e = 0; e < MAXP; ++e) emask |= (s_row[e] == row ? 1u : 0u) << e;
 }
''',
_MOELO_B6,
r''' uint32_t A[U][4][4];
#pragma unroll
 for (int u = 0; u < U; ++u) {
  uint4 buf[NP];
#pragma unroll
  for (int q = 0; q < NP; ++q) buf[q] = gsm[(size_t)(c0 + u) * (NP * 32) + q * 32 + lane];
''',
_MOELO_B4,
r''' {
  __shared__ unsigned s_pin_;
  unsigned x_ = 0u;
#pragma unroll
  for (int u = 0; u < U; ++u)
#pragma unroll
   for (int j = 0; j < 4; ++j) x_ ^= A[u][j][0] ^ A[u][j][1] ^ A[u][j][2] ^ A[u][j][3];
  if (x_ == 0x9e3779b9u) *(volatile unsigned*)&s_pin_ = x_;
 }
 g12_pdl_wait();
 uint4 xb[U][2];
#pragma unroll
 for (int u = 0; u < U; ++u) {
  xb[u][0] = __ldcg(xp + u * 8);
  xb[u][1] = __ldcg(xp + u * 8 + 1);
 }
 pch.gather(xh, m, K);
 float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
 for (int u = 0; u < U; ++u) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
   const uint4 xv = xb[u][j >> 1];
   mma16816(acc, A[u][j][0], A[u][j][1], A[u][j][2], A[u][j][3], (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
  }
 }
 red[w][2 * t][g] = acc[0];
 red[w][2 * t + 1][g] = acc[1];
 red[w][2 * t][g + 8] = acc[2];
 red[w][2 * t + 1][g + 8] = acc[3];
''',
_MOELO_B8,
r''' if (threadIdx.x < m * 16) {
  const int tok = threadIdx.x >> 4, row = threadIdx.x & 15;
  float sum = 0.f;
#pragma unroll
  for (int ww = 0; ww < KS; ++ww) sum += red[ww][tok][row];
  float s = 0.f;
  for (unsigned mm = emask; mm; mm &= mm - 1u) s += s_c[(__ffs(mm) - 1) * MT + tok];
  sum += s;
  y[(size_t)tok * ldy + (size_t)rt * 16 + row] = __float2bfloat16(sum * oscale);
 }
}
void gtv_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m,
        int64_t n, int64_t k, int64_t ks, int64_t ldy, int64_t dly) {
 const int nc = (int)(k / 64);
 const int RTv = dly < 0 ? 2 : 1;
 if (dly < 0) dly = -dly - 1;
 const int mt = m <= 8 ? 8 : m <= 16 ? 16 : 32;
 TORCH_CHECK(m <= 32, "gtv: m <= 32");
 const int smem = nc * 1536 * RTv;
 auto st = at::cuda::getCurrentCUDAStream();
#define GT(KS_, SPW_, RT_, MT_) \
  if (ks == KS_ && nc == KS_ * SPW_ && RTv == RT_ && (n / 16) % RT_ == 0 && mt == MT_) { \
    static bool set = false; \
    if (!set) { \
      TORCH_CHECK(cudaFuncSetAttribute(gtv_k<KS_, SPW_, RT_, MT_>, cudaFuncAttributeMaxDynamicSharedMemorySize,\
                  smem) == cudaSuccess, "gtv: smem attribute"); \
      set = true; \
    } \
    g12_launch(gtv_k<KS_, SPW_, RT_, MT_>, dim3((unsigned)(n / 16 / RT_)), dim3(KS_ * 32), (size_t)smem, st,\
        reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), \
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()), \
        (float)vdec, (float)oscale, nc, (int)m, (int)n, (int)ldy, 0x87878787u, 0x38383838u, (int)dly); \
    return; \
  }
 if (ks == 16 && nc == 64 && RTv == 1 && mt == 8 && n % 16 == 0) {
  static bool set = false;
  if (!set) {
   TORCH_CHECK(cudaFuncSetAttribute(gtv_upd_k<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
               "gtv_upd: smem attribute");
   set = true;
  }
  g12_launch(gtv_upd_k<32>, dim3((unsigned)(n / 16)), dim3(512), (size_t)smem, st,
      reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()),
      (float)vdec, (float)oscale, (int)m, (int)ldy, 0x87878787u, 0x38383838u, (int)dly);
  return;
 }
 GT(8, 2, 1, 8) GT(16, 4, 1, 8)
#undef GT
 TORCH_CHECK(false, "no gtv instantiation ks=", ks, " nc=", nc);
}
__global__ void g12_decode_k(const uint4* __restrict__ wp, uint16_t* __restrict__ out, int N, int K,
              uint32_t km, uint32_t kc) {
 const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
 const int NC = K / 64;
 if (idx >= (long)(N / 16) * NC * 32) return;
 const int lane = idx & 31;
 const long rc = idx >> 5;
 const int c = rc % NC, rt = rc / NC;
 const uint4* p = wp + rc * 96 + lane;
 const uint4 a = p[0], b = p[32], xx = p[64];
 const uint32_t L[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
 const uint32_t X[4] = {xx.x, xx.y, xx.z, xx.w};
 const int g = lane >> 2, t = lane & 3;
 const long r0 = (long)(16 * rt + g) * K, r1 = r0 + 8L * K;
#pragma unroll
 for (int j = 0; j < 4; ++j) {
  uint32_t a0, a1, a2, a3;
  g12_dec(L[2 * j], L[2 * j + 1], X[j], km, kc, a0, a1, a2, a3);
  const int kk = 64 * c + 16 * t + 4 * j;
  out[r0 + kk] = a0 & 0xFFFF; out[r0 + kk + 1] = a0 >> 16;
  out[r1 + kk] = a1 & 0xFFFF; out[r1 + kk + 1] = a1 >> 16;
  out[r0 + kk + 2] = a2 & 0xFFFF; out[r0 + kk + 3] = a2 >> 16;
  out[r1 + kk + 2] = a3 & 0xFFFF; out[r1 + kk + 3] = a3 >> 16;
 }
}
template <bool G12, int KS, int SPW, int U, int LDM, int MODE>
static void launch_t(const at::Tensor& wp, const at::Tensor& x, at::Tensor& y, const at::Tensor& pt,
          double vdec, double oscale, int n, int k, at::Tensor& sink) {
 auto st = at::cuda::getCurrentCUDAStream();
 constexpr int MP = (G12 && MODE == 0) ? 32 : 0;
 g12_launch(gemv_k<G12, KS, SPW, U, LDM, MODE, MP>, dim3(n / 16), dim3(KS * 32), 0, st,
   reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const uint4*>(x.data_ptr()),
   reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
   reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
   reinterpret_cast<const int2*>(pt.data_ptr()), (float)vdec, (float)oscale, k / 64,
   reinterpret_cast<unsigned*>(sink.data_ptr()), 0x87878787u, 0x38383838u);
}
void gemv_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,
        int64_t n, int64_t k, int64_t g12, int64_t ks, int64_t u, int64_t ldm, int64_t mode,
        at::Tensor sink) {
 const int nc = (int)(k / 64);
#define C(G, KS_, SPW_, U_, L_, M_) \
  if (g12 == G && ks == KS_ && nc == KS_ * SPW_ && u == U_ && ldm == L_ && mode == M_) { \
    launch_t<G, KS_, SPW_, U_, L_, M_>(wp, x, y, pt, vdec, oscale, (int)n, (int)k, sink); \
    return; \
  }
 C(1,8,16,4,0,0) C(1,16,1,1,0,0) C(1,16,4,4,0,0)
#undef C
 TORCH_CHECK(false, "no instantiation for g12=", g12, " ks=", ks, " nc=", nc, " u=", u,
       " ldm=", ldm, " mode=", mode);
}
void gemm_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,
        int64_t m, int64_t n, int64_t k, int64_t g12, int64_t ks, int64_t u, int64_t mt,
        int64_t ldy) {
 const int nc = (int)(k / 64);
 auto st = at::cuda::getCurrentCUDAStream();
 const __nv_bfloat16* fw_ = g_fold_w;
 float* fs_ = g_fold_ssq;
 g_fold_w = nullptr;
 g_fold_ssq = nullptr;
 if (fw_ != nullptr) { TORCH_CHECK(ldy == n && m <= 32, "g12 fold: contiguous y"); g_fold_used = 1; }
#define D(G, KS_, SPW_, U_, MT_) \
  if (g12 == G && ks == KS_ && nc == KS_ * SPW_ && u == U_ && mt == MT_) { \
    g12_launch(gemm_k<G, KS_, SPW_, U_, MT_>, dim3((unsigned)(n / 16)), dim3(KS_ * 32), 0, st, \
        reinterpret_cast<const uint4*>(wp.data_ptr()), \
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), \
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()), \
        (float)vdec, (float)oscale, nc, (int)m, (int)n, (int)ldy, 0x87878787u, 0x38383838u, fw_, fs_); \
    return; \
  }
 D(1,8,2,2,8) D(1,8,16,2,16) D(1,16,4,2,8) D(1,16,8,2,8)
#undef D
 TORCH_CHECK(false, "no gemm instantiation g12=", g12, " ks=", ks, " nc=", nc, " u=", u, " mt=", mt);
}
void gemm_kx_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,
        int64_t m, int64_t n, int64_t k, int64_t ks, int64_t u, int64_t ldy, int64_t pace) {
 const int nc = (int)(k / 64);
 if (m >= 2 && m <= 8 && ks == 8 && nc == 16 && u == 2 && n % 16 == 0) {
  if (pace == 1)
  g12_launch(gemm_k<true, 8, 2, 2, 8, 2, 3>, dim3((unsigned)(n / 16)), dim3(8 * 32), 0, at::cuda::getCurrentCUDAStream(),
''',
_MOELO_B9,
r'''  else
  g12_launch(gemm_k<true, 8, 2, 2, 8, 2>, dim3((unsigned)(n / 16)), dim3(8 * 32), 0, at::cuda::getCurrentCUDAStream(),
''',
_MOELO_B9,
r'''  return;
 }
 if (!g_nopdl || m < 2 || m > 8 || ks != 16 || nc != 128 || u != 2 || n % 16) {
  gemm_launch(wp, x, y, pt, vdec, oscale, m, n, k, 1, ks, u, 8, ldy);
  return;
 }
 auto st = at::cuda::getCurrentCUDAStream();
 const __nv_bfloat16* fw_ = g_fold_w;
 float* fs_ = g_fold_ssq;
 g_fold_w = nullptr;
 g_fold_ssq = nullptr;
 if (fw_ != nullptr) { TORCH_CHECK(ldy == n, "g12 fold: contiguous y"); g_fold_used = 1; }
 g12_launch(gemm_k<true, 16, 8, 2, 8, 1>, dim3((unsigned)(n / 16)), dim3(16 * 32), 0, st,
     reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
     reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const int2*>(pt.data_ptr()),
     (float)vdec, (float)oscale, nc, (int)m, (int)n, (int)ldy, 0x87878787u, 0x38383838u, fw_, fs_);
}
void decode_launch(at::Tensor wp, at::Tensor out, int64_t n, int64_t k) {
 long tot = (n / 16) * (k / 64) * 32;
 g12_decode_k<<<(unsigned)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
   reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()),
   (int)n, (int)k, 0x87878787u, 0x38383838u);
}
__device__ __forceinline__ float rt_lo(unsigned u) { return __int_as_float(u << 16); }
__device__ __forceinline__ float rt_hi(unsigned u) { return __int_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float rt_dot8f(uint4 w, float4 a, float4 b, float acc) {
 acc = fmaf(rt_lo(w.x), a.x, acc);
 acc = fmaf(rt_hi(w.x), a.y, acc);
 acc = fmaf(rt_lo(w.y), a.z, acc);
 acc = fmaf(rt_hi(w.y), a.w, acc);
 acc = fmaf(rt_lo(w.z), b.x, acc);
 acc = fmaf(rt_hi(w.z), b.y, acc);
 acc = fmaf(rt_lo(w.w), b.z, acc);
 acc = fmaf(rt_hi(w.w), b.w, acc);
 return acc;
}
constexpr unsigned L3PF_NSH = 256;
constexpr unsigned L3PF_GRID = 264;
constexpr unsigned long long L3PF_SPIN_NS = 10000ull;
__device__ __forceinline__ unsigned long long l3pf_gt() {
 unsigned long long t;
 asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
 return t;
}
__device__ __forceinline__ void l3pf_bulk(const char* p, unsigned n) {
 asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(n) : "memory");
}
__device__ __forceinline__ unsigned l3pf_expert(unsigned m, unsigned a) {
#pragma unroll 1
 for (; a > 0u; --a) m &= m - 1u;
 return (unsigned)(__ffs(m) - 1);
}
template <int PFM, int STP>
__device__ __forceinline__ void l3pf_tail(unsigned* __restrict__ pfe, unsigned pe0, const char* __restrict__ c13,
                                          const char* __restrict__ s13, unsigned sh, unsigned lane, bool pfon,
                                          unsigned long long* __restrict__ st) {
 const unsigned long long* tw = reinterpret_cast<const unsigned long long*>(pfe + 2);
 const unsigned want = pe0 + 1u;
 const unsigned long long t0 = l3pf_gt();
 unsigned long long v[8];
 bool ok = false;
#pragma unroll 1
 for (;;) {
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v[0]) : "l"(tw) : "memory");
  if ((unsigned)(v[0] >> 32) == want) {
#pragma unroll
   for (int j = 1; j < 8; ++j) asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v[j]) : "l"(tw + j) : "memory");
   ok = true;
#pragma unroll
   for (int j = 1; j < 8; ++j) ok = ok && (unsigned)(v[j] >> 32) == want;
   if (ok) break;
  }
  if (l3pf_gt() - t0 > L3PF_SPIN_NS) break;
  __nanosleep(500);
 }
 if (!ok) return;
 unsigned m = 0u;
#pragma unroll
 for (int j = 0; j < 8; ++j) {
  const int lv = (int)(unsigned)v[j];
  m |= (unsigned)(lv >= 0 && lv < 32) << (lv & 31);
 }
 const unsigned n_act = __popc(m);
 if (n_act == 0u) return;
 constexpr unsigned TG = 512, NW = 8, PD = 8, GR = L3PF_GRID - 1;
 if constexpr (PFM == 1) {
  constexpr unsigned NQ = GR * NW;
  const unsigned q0 = NQ * sh / L3PF_NSH, q1 = NQ * (sh + 1u) / L3PF_NSH, NI = n_act * TG;
#pragma unroll 1
  for (unsigned q = q0 + lane; q < q1; q += 32u) {
   const unsigned b = q / NW, wid = q % NW;
   const unsigned i0 = NI * b / GR, i1 = NI * (b + 1u) / GR;
   const unsigned G = (i1 - i0) * 8u;
   const unsigned g0 = G * wid / NW, g1 = G * (wid + 1u) / NW;
   if (g0 < g1) {
    const unsigned u0 = i0 * 64u + g0 * PD, it = u0 >> 6;
    const size_t item = (size_t)l3pf_expert(m, it / TG) * TG + it % TG;
    if (pfon) {
     l3pf_bulk(c13 + item * 32768u + (u0 & 63u) * 512u, PD * 512u);
     l3pf_bulk(s13 + item * 4096u + ((u0 & 63u) >> 1) * 128u, (PD / 2u) * 128u);
    }
   }
  }
 } else if constexpr (PFM == 2) {
  const unsigned NI = n_act * TG, i0 = NI * sh / L3PF_NSH, i1 = NI * (sh + 1u) / L3PF_NSH;
#pragma unroll 1
  for (unsigned it = i0 + lane; it < i1; it += 32u) {
   const size_t item = (size_t)l3pf_expert(m, it / TG) * TG + it % TG;
   if (pfon) {
    l3pf_bulk(c13 + item * 32768u, 32768u);
    l3pf_bulk(s13 + item * 4096u, 4096u);
   }
  }
 }
 if (lane == 0u) asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(pfe + 1), "r"(1u) : "memory");
}
template <int KS, int SPW, int U, int FD, int PFM, int TRG, int FNX, int STP>
__global__ void __launch_bounds__(KS * 32, 2) ffn2pf_k(
  const uint4* __restrict__ wp, const uint4* __restrict__ xg, const __nv_bfloat16* __restrict__ xh,
  __nv_bfloat16* __restrict__ y, const int2* __restrict__ pt, float vdec, float oscale, int nc, uint32_t km,
  uint32_t kc, const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ xn, float* __restrict__ ssq,
  float neps, int N, const uint4* __restrict__ Wr, float* __restrict__ P, int kvec,
  const float* __restrict__ bias, const int* __restrict__ ls_ptr, int* __restrict__ ids,
  float* __restrict__ wts, int* __restrict__ lids, float mult, float reps, int local,
  unsigned* __restrict__ tickets, int NPB, const float4* __restrict__ xr, unsigned* __restrict__ pfe,
 const char* __restrict__ c13, const char* __restrict__ s13, int pfg, int pfon, unsigned long long* __restrict__ pfs) {
 constexpr int NTH = KS * 32;
 constexpr int SKR = 16;
 const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
 __shared__ float red[KS][16];
 __shared__ float rs[16];
 __shared__ unsigned s_last;
 __shared__ float wv[8];
 __shared__ int we[8];
 __shared__ float pick_s[8];
 __shared__ int pick_e[8];
 __shared__ unsigned s_pe0;
 constexpr bool TG = PFM == 0 && FNX == 0 && FD != 0;
 unsigned long long* Pt = reinterpret_cast<unsigned long long*>(P);
 unsigned ep = 0u;
 __shared__ unsigned s_ein;
 if constexpr (TG) { if ((int)blockIdx.x == NPB) { if (threadIdx.x == 0) s_ein = atomicAdd(tickets + 2, 1u) + 1u; __syncthreads(); } }
 if constexpr (TRG != 0) asm volatile("griddepcontrol.launch_dependents;");
 if ((int)blockIdx.x == NPB) {
  if constexpr (TG) {
  } else if constexpr (FNX == 0) {
   if (threadIdx.x == 0) {
    while (atomicAdd(&tickets[0], 0u) < (unsigned)NPB) __nanosleep(64);
   }
   __syncthreads();
   __threadfence();
  } else if constexpr (FNX == 1) {
   if (threadIdx.x == 0) {
    unsigned tv;
#pragma unroll 1
    for (;;) {
     asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(tv) : "l"(tickets) : "memory");
     if (tv >= (unsigned)NPB) break;
     __nanosleep(64);
    }
   }
   __syncthreads();
  }
  const int e = threadIdx.x;
  float pv[SKR];
#pragma unroll
  for (int s2 = 0; s2 < SKR; ++s2) pv[s2] = TG ? 0.f : __ldcg(P + (size_t)s2 * 256 + e);
  float be_ = 0.f;
  int ls_ = 0;
  if constexpr (TG) {
   asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(ep) : "l"(tickets) : "memory");
   asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(be_) : "l"(bias + e) : "memory");
   asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(ls_) : "l"(ls_ptr) : "memory");
   for (unsigned ok = 0u; !ok;) {
    ok = 1u;
#pragma unroll
    for (int s2 = 0; s2 < SKR; ++s2) {
     unsigned long long v;
     asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(Pt + (size_t)s2 * 256 + e) : "memory");
     pv[s2] = __uint_as_float((unsigned)v);
     ok &= (unsigned)(v >> 32) == ep + 1u;
    }
    if (!ok) __nanosleep(128);
   }
  }
  float l = 0.f;
#pragma unroll
  for (int s2 = 0; s2 < SKR; ++s2) l += pv[s2];
  const float sc = 1.f / (1.f + __expf(-l * mult));
  float b = sc + (TG ? be_ : bias[e]);
  if constexpr (FNX == 2) { if (b != b) b = -1e30f; }
#pragma unroll 1
  for (int r = 0; r < 8; ++r) {
   float bv = b;
   int be = e;
#pragma unroll
   for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oe = __shfl_xor_sync(0xffffffffu, be, o);
    if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
   }
   if (lane == 0) { wv[w] = bv; we[w] = be; }
   __syncthreads();
   if (w == 0) {
    float x = lane < 8 ? wv[lane] : -INFINITY;
    int xe = lane < 8 ? we[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
     const float ox = __shfl_xor_sync(0xffffffffu, x, o);
     const int oxe = __shfl_xor_sync(0xffffffffu, xe, o);
     if (ox > x || (ox == x && oxe < xe)) { x = ox; xe = oxe; }
    }
    if (lane == 0) pick_e[r] = xe;
   }
   __syncthreads();
   if (e == pick_e[r]) { pick_s[r] = sc; b = -INFINITY; }
  }
  __syncthreads();
  if (e < 8) {
   float tot = 0.f;
#pragma unroll
   for (int i = 0; i < 8; ++i) tot += pick_s[i];
   const int id = pick_e[e];
   ids[e] = id;
   wts[e] = pick_s[e] / (tot + reps);
   const int lid = (id - (TG ? ls_ : ls_ptr[0]) + 256) % 256;
   const int lidv = lid < local ? lid : -1;
   lids[e] = lidv;
   if constexpr (TG) asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"((unsigned long long*)(tickets + 8) + e), "l"((unsigned long long)s_ein << 32 | (unsigned)lidv));
   if constexpr (PFM != 0) {
    unsigned pe;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(pe) : "l"(pfe) : "memory");
    const unsigned long long tw = ((unsigned long long)(pe + 1u) << 32) | (unsigned long long)(unsigned)lidv;
    asm volatile("red.relaxed.gpu.global.max.u64 [%0], %1;" :: "l"(reinterpret_cast<unsigned long long*>(pfe + 2) + e),
                 "l"(tw) : "memory");
   }
  }
  if constexpr (PFM != 0) {
   __syncthreads();
   if (e == 0) {
    tickets[0] = 0u;
    if constexpr (FNX == 0) __threadfence();
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(pfe), "r"(1u) : "memory");
   }
  } else {
   if (e == 0) tickets[0] = TG ? ep + 1u : 0u;
  }
  return;
 }
 constexpr int NP = 3;
 const int g = lane >> 2, t = lane & 3;
 const int rt = blockIdx.x;
 const int c0 = w * SPW;
 const uint4* p = wp + ((size_t)rt * nc + c0) * (NP * 32) + lane;
 const uint4* xp = xg + (size_t)c0 * 8 + 2 * t;
 __nv_bfloat16 fw_ = __float2bfloat16(0.f);
 if constexpr (FD != 0) { if (w == 0 && lane < 16) fw_ = nw[(size_t)rt * 16 + lane]; }
 uint4 buf[U][NP];
 uint4 xb[U][2];
 Esc2<32, 1, KS * 32> pch;
 {
  const int sk = blockIdx.x % SKR;
  const int kchunk = kvec / SKR, k0 = sk * kchunk;
  uint4 hv[2][2], lv[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
   const int j = (blockIdx.x / SKR) * 16 + 2 * w + i;
   const uint4* hp = Wr + (size_t)(2 * j) * kvec + k0;
#pragma unroll
   for (int u = 0; u < 2; ++u) {
    hv[i][u] = __ldcs(hp + lane + 32 * u);
    lv[i][u] = __ldcs(hp + kvec + lane + 32 * u);
   }
  }
  if constexpr (TG) {
   asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(ep) : "l"(tickets) : "memory");
   pch.load(pt, rt);
   if ((ep ^ (unsigned)pch.en[0].x) != 0x7f7f7f7fu || nc > 0) asm volatile("griddepcontrol.wait;" ::: "memory");
  } else asm volatile("griddepcontrol.wait;" ::: "memory");
  float4 xa[2], xb4[2];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
   if constexpr (TG) {
    const float4* q_ = xr + 2 * (size_t)(k0 + lane + 32 * u);
    asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(xa[u].x), "=f"(xa[u].y), "=f"(xa[u].z), "=f"(xa[u].w) : "l"(q_));
    asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(xb4[u].x), "=f"(xb4[u].y), "=f"(xb4[u].z), "=f"(xb4[u].w) : "l"(q_ + 1));
   } else {
   xa[u] = __ldcg(xr + 2 * (size_t)(k0 + lane + 32 * u));
   xb4[u] = __ldcg(xr + 2 * (size_t)(k0 + lane + 32 * u) + 1);
   }
  }
  if constexpr (TG) {
#pragma unroll
 for (int u = 0; u < U; ++u) {
  xb[u][0] = __ldcg(xp + u * 8);
  xb[u][1] = __ldcg(xp + u * 8 + 1);
 }
 pch.gather(xh, 1, nc * 64);
#pragma unroll
 for (int u = 0; u < U; ++u) {
#pragma unroll
  for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)u * (NP * 32) + q * 32);
 }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
   float acc[2];
#pragma unroll
   for (int u = 0; u < 2; ++u)
    acc[u] = rt_dot8f(lv[i][u], xa[u], xb4[u], rt_dot8f(hv[i][u], xa[u], xb4[u], 0.f));
   float v = acc[0] + acc[1];
#pragma unroll
   for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
   if (lane == 0) {
    const size_t pi = (size_t)sk * 256 + (blockIdx.x / SKR) * 16 + 2 * w + i;
    if constexpr (TG) asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(Pt + pi), "l"(((unsigned long long)(ep + 1u) << 32) | __float_as_uint(v)) : "memory");
    else P[pi] = v;
   }
  }
 }
 if constexpr (!TG) {
#pragma unroll
 for (int u = 0; u < U; ++u) {
#pragma unroll
  for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)u * (NP * 32) + q * 32);
 }
 }
 if constexpr (!TG) pch.load(pt, rt);
 if (PFM != 0 && threadIdx.x == 0) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(pfe) : "memory");
  s_pe0 = v;
 }
 if constexpr (!TG) {
 __threadfence();
 __syncthreads();
 if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(&tickets[0]), "r"(1u) : "memory");
 }
 if constexpr (!TG) {
#pragma unroll
 for (int u = 0; u < U; ++u) {
  xb[u][0] = __ldcg(xp + u * 8);
  xb[u][1] = __ldcg(xp + u * 8 + 1);
 }
 pch.gather(xh, 1, nc * 64);
 }
 float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
 for (int s0 = 0; s0 < SPW; s0 += U) {
#pragma unroll
  for (int u = 0; u < U; ++u) {
   const int s = s0 + u;
   const uint4 a = buf[u][0], bb = buf[u][1], xx = buf[u][2];
   g12_frag(a.x, a.y, xx.x, xb[u][0].x, xb[u][0].y, km, kc, acc[0]);
   g12_frag(a.z, a.w, xx.y, xb[u][0].z, xb[u][0].w, km, kc, acc[1]);
   g12_frag(bb.x, bb.y, xx.z, xb[u][1].x, xb[u][1].y, km, kc, acc[0]);
   g12_frag(bb.z, bb.w, xx.w, xb[u][1].z, xb[u][1].w, km, kc, acc[1]);
   if (s + U < SPW) {
#pragma unroll
    for (int q = 0; q < NP; ++q) buf[u][q] = ldw<0>(p + (size_t)(s + U) * (NP * 32) + q * 32);
    xb[u][0] = __ldcg(xp + (s + U) * 8);
    xb[u][1] = __ldcg(xp + (s + U) * 8 + 1);
   }
  }
 }
 const float r0 = acc[0][0] + acc[1][0];
 const float r1 = acc[0][2] + acc[1][2];
 if (t == 0) {
  red[w][g] = r0;
  red[w][g + 8] = r1;
 }
 __syncthreads();
 if constexpr (PFM != 0) {
  if (w != 0) {
   if (w == 1 && (int)blockIdx.x >= NPB - (int)L3PF_NSH)
    l3pf_tail<PFM, STP>(pfe, s_pe0, c13, s13, (unsigned)((int)blockIdx.x - (NPB - (int)L3PF_NSH)), (unsigned)lane,
                        pfon != 0, pfs + (size_t)blockIdx.x * 8);
   return;
  }
 }
 if (w == 0) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < KS; ++i) s += red[i][lane & 15];
  s += pch.fix_warp(vdec);
  float sq = 0.f;
  if (lane < 16) {
   const __nv_bfloat16 o = __float2bfloat16(s * oscale);
   const float f = __bfloat162float(o);
   if constexpr (FD != 0) y[(size_t)rt * 16 + lane] = __float2bfloat16(f * __bfloat162float(fw_));
   else y[(size_t)rt * 16 + lane] = o;
   sq = f * f;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if (lane == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(ssq), "f"(sq) : "memory");
 }
 if constexpr (FD != 0) return;
 __threadfence();
 __syncthreads();
 if (threadIdx.x == 0) s_last = (atomicAdd(&tickets[1], 1u) == (unsigned)NPB - 1u) ? 1u : 0u;
 __syncthreads();
 if (!s_last) return;
 __threadfence();
 const float rstd = rsqrtf(__ldcg(ssq) / (float)N + neps);
 {
  const int base = threadIdx.x * 16;
  const uint4* yv = reinterpret_cast<const uint4*>(y + base);
  const uint4* wv4 = reinterpret_cast<const uint4*>(nw + base);
  const uint4 ya = __ldcg(yv), yb = __ldcg(yv + 1);
  const uint4 wa = __ldg(wv4), wb = __ldg(wv4 + 1);
  const __nv_bfloat162* y2[2] = {reinterpret_cast<const __nv_bfloat162*>(&ya), reinterpret_cast<const __nv_bfloat162*>(&yb)};
  const __nv_bfloat162* w2[2] = {reinterpret_cast<const __nv_bfloat162*>(&wa), reinterpret_cast<const __nv_bfloat162*>(&wb)};
  uint4 oa, ob;
  __nv_bfloat162* o2[2] = {reinterpret_cast<__nv_bfloat162*>(&oa), reinterpret_cast<__nv_bfloat162*>(&ob)};
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
   for (int q = 0; q < 4; ++q) {
    const float2 yf = __bfloat1622float2(y2[h][q]);
    const float2 wf = __bfloat1622float2(w2[h][q]);
    o2[h][q] = __floats2bfloat162_rn(yf.x * rstd * wf.x, yf.y * rstd * wf.y);
   }
  uint4* xv4 = reinterpret_cast<uint4*>(xn + base);
  xv4[0] = oa;
  xv4[1] = ob;
 }
 __syncthreads();
 if (threadIdx.x == 0) {
  *ssq = 0.f;
  tickets[1] = 0u;
 }
}
static bool g_ffn2_fold = false;
void ffn2pf_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t k,
        int64_t ks, int64_t u, at::Tensor nw, at::Tensor xn, at::Tensor ssq, double neps, at::Tensor Wr,
        at::Tensor P, at::Tensor bias, at::Tensor ls, at::Tensor ids, at::Tensor wts, at::Tensor lids,
        double mult, double reps, int64_t local, at::Tensor tickets, at::Tensor xr, at::Tensor pfe, at::Tensor c13,
        at::Tensor s13, int64_t pfg, int64_t mode, at::Tensor pfs) {
 TORCH_CHECK(xr.scalar_type() == at::kFloat && xr.is_contiguous() && xr.numel() == k, "ffn2: fp32 router x");
 TORCH_CHECK(ks == 8 && u == 4 && k == 8192 && y.numel() == 4096 && xn.numel() == 4096 && nw.numel() == 4096 &&
       Wr.size(0) == 512 && Wr.size(1) == 8192 && P.numel() == 2 * 16 * 256 && ids.numel() == 8 &&
       reinterpret_cast<uintptr_t>(nw.data_ptr()) % 16 == 0, "ffn2: shapes / alignment");
 TORCH_CHECK(pfe.scalar_type() == at::kInt && pfe.is_contiguous() && pfe.numel() >= 18 &&
       reinterpret_cast<uintptr_t>(pfe.data_ptr()) % 8 == 0, "ffn2pf: epoch / issuing counters + 8 tagged lid words");
 TORCH_CHECK(pfs.scalar_type() == at::kLong && pfs.is_contiguous() && pfs.numel() >= (int64_t)257 * 8, "ffn2pf: stamp buffer");
 TORCH_CHECK(local == 32 && pfg == 264 && (mode == 1 || mode == 2 || mode == 3 || (mode >= 5 && mode <= 9)) &&
       lids.scalar_type() == at::kInt && lids.numel() == 8 && lids.is_contiguous(), "ffn2pf: T = 1 tier 0 (8 local ids)");
 TORCH_CHECK(c13.is_contiguous() && c13.numel() * c13.element_size() == (int64_t)32 * 512 * 32768 &&
       s13.is_contiguous() && s13.numel() * s13.element_size() == (int64_t)32 * 512 * 4096 &&
       reinterpret_cast<uintptr_t>(c13.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(s13.data_ptr()) % 16 == 0,
       "ffn2pf: rgx tier-0 W13 images (32 experts x 512 items x 32 KB codes / 4 KB scale words)");
 const int NPB = 4096 / 16;
 auto st = at::cuda::getCurrentCUDAStream();
 g_ffn2_fold = false;
 const int pfon = (mode == 1 || mode == 2) ? 1 : 0;
 g12_launch((mode == 1 || mode == 5) ? ffn2pf_k<8, 16, 4, 1, 1, 0, 1, 0> : mode == 2 ? ffn2pf_k<8, 16, 4, 1, 2, 0, 1, 0>
      : mode == 3 ? ffn2pf_k<8, 16, 4, 1, 0, 1, 0, 0> : mode == 6 ? ffn2pf_k<8, 16, 4, 1, 0, 0, 1, 0>
      : mode == 7 ? ffn2pf_k<8, 16, 4, 1, 1, 0, 0, 1> : mode == 8 ? ffn2pf_k<8, 16, 4, 1, 1, 0, 1, 1>
      : ffn2pf_k<8, 16, 4, 1, 0, 0, 2, 0>,
      dim3((unsigned)(NPB + 1)), dim3(256), 0, st,
      reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const uint4*>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
      reinterpret_cast<const int2*>(pt.data_ptr()), (float)vdec, (float)oscale, (int)(k / 64), 0x87878787u,
      0x38383838u, reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(xn.data_ptr()), ssq.data_ptr<float>(), (float)neps, 4096,
      reinterpret_cast<const uint4*>(Wr.data_ptr()), P.data_ptr<float>(), (int)(k >> 3), bias.data_ptr<float>(),
      ls.data_ptr<int>(), ids.data_ptr<int>(), wts.data_ptr<float>(), lids.data_ptr<int>(), (float)mult,
      (float)reps, (int)local, reinterpret_cast<unsigned*>(tickets.data_ptr<int>()), NPB,
      reinterpret_cast<const float4*>(xr.data_ptr<float>()), reinterpret_cast<unsigned*>(pfe.data_ptr<int>()),
      reinterpret_cast<const char*>(c13.data_ptr()), reinterpret_cast<const char*>(s13.data_ptr()), (int)pfg, pfon,
      reinterpret_cast<unsigned long long*>(pfs.data_ptr<int64_t>()));
}
''',
_G12_SRC_T0.substitute(V0=r'''__global__ void __launch_bounds__(256) rt_top8w_k(const float* __restrict__ P, long ss, long st,
''', V1=r'''                         int* __restrict__ lids, float mult, float eps, int local, int T) {
''', V2=r''' if (t >= T) return;
''', V3=r''''''),
r'''
#define F2P_JOB_W 4
#define F2P_ENT_W 92
#define F2P_POS_W 1628
#define F2P_RMAX 3072
#define F2P_HOTMAX 88
#define F2P_HOT_MIN_M 133
__device__ __forceinline__ unsigned f2p_same(int e) {
  const int key = e + 1;
  unsigned mm = 0xffffffffu;
#pragma unroll
  for (int b = 0; b < 6; ++b) {
    const int bit = (key >> b) & 1;
    const unsigned bb = __ballot_sync(0xffffffffu, bit);
    mm &= bit ? bb : ~bb;
  }
  return mm;
}
__device__ __noinline__ void f2p_tables(const int* __restrict__ lids, int M, int* __restrict__ rtab, int* __restrict__ done) {
  __shared__ int s_last, s_cnt[32];
  __shared__ signed char s_l[F2P_RMAX];
  __shared__ unsigned short s_wc[F2P_RMAX / 32][32];
  __shared__ unsigned short s_cb[F2P_RMAX / 32][32];
  __shared__ __align__(16) short s_pos[F2P_RMAX], s_ent[F2P_RMAX];
  __shared__ int s_part[32][32];
  __shared__ unsigned char s_rk[F2P_RMAX];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, NT = blockDim.x;
  __syncthreads();
  if (tid == 0) {
    int prev;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(done) : "memory");
    s_last = (prev == (int)gridDim.x - 1);
  }
  __syncthreads();
  if (!s_last) return;
  const int R = M * 8, NC = (R + 31) >> 5;
  if ((reinterpret_cast<uintptr_t>(lids) & 15u) != 0u) {
    constexpr int SMAX = (F2P_RMAX + 127) / 128;
    int v[SMAX];
#pragma unroll
    for (int k = 0; k < SMAX; ++k) { const int j = tid + k * NT; v[k] = j < R ? __ldcg(lids + j) : -1; }
#pragma unroll
    for (int k = 0; k < SMAX; ++k) { const int j = tid + k * NT; if (j < R) s_l[j] = (signed char)v[k]; }
  } else {
    constexpr int VMAX = (F2P_RMAX / 4 + 127) / 128;
    int4 v[VMAX];
    const int nv = R >> 2;
#pragma unroll
    for (int k = 0; k < VMAX; ++k) {
      const int j = tid + k * NT;
      v[k] = j < nv ? __ldcg(reinterpret_cast<const int4*>(lids) + j) : make_int4(-1, -1, -1, -1);
    }
#pragma unroll
    for (int k = 0; k < VMAX; ++k) {
      const int j = tid + k * NT;
      if (j < nv) {
        s_l[4 * j] = (signed char)v[k].x; s_l[4 * j + 1] = (signed char)v[k].y;
        s_l[4 * j + 2] = (signed char)v[k].z; s_l[4 * j + 3] = (signed char)v[k].w;
      }
    }
  }
  for (int k = tid; k < NC * 32; k += NT) s_wc[k >> 5][k & 31] = 0;
  __syncthreads();
  const int NW = NT >> 5;
#pragma unroll 4
  for (int c = w; c < NC; c += NW) {
    const int i = c * 32 + lane;
    const int e = i < R ? (int)s_l[i] : -1;
    const unsigned mm = f2p_same(e);
    const int rk = __popc(mm & ((1u << lane) - 1u));
    if (i < R) s_rk[i] = (unsigned char)rk;
    if (e >= 0 && rk == 0) s_wc[c][e] = (unsigned short)__popc(mm);
  }
  __syncthreads();
  {
    const int per = (NC + NW - 1) / NW, c0 = w * per, c1 = min(NC, c0 + per);
    int sum = 0;
    for (int c = c0; c < c1; ++c) sum += s_wc[c][lane];
    s_part[w][lane] = sum;
    __syncthreads();
    int run = 0;
    for (int v = 0; v < w; ++v) run += s_part[v][lane];
    for (int c = c0; c < c1; ++c) { s_cb[c][lane] = (unsigned short)run; run += s_wc[c][lane]; }
    if (w == NW - 1) s_cnt[lane] = run;
  }
  __syncthreads();
  const int cnt_l = s_cnt[lane];
  int inc_l = cnt_l;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int x = __shfl_up_sync(0xffffffffu, inc_l, d);
    if (lane >= d) inc_l += x;
  }
  const int off_l = inc_l - cnt_l, eloc = __shfl_sync(0xffffffffu, inc_l, 31);
#pragma unroll 4
  for (int c = w; c < NC; c += NW) {
    const int i = c * 32 + lane;
    const int e = i < R ? (int)s_l[i] : -1;
    const int oe = __shfl_sync(0xffffffffu, off_l, e & 31);
    if (e >= 0) {
      const int q = oe + (int)s_cb[c][e] + (int)s_rk[i];
      s_pos[i] = (short)q;
      s_ent[q] = (short)i;
    } else if (i < R) {
      s_pos[i] = (short)-1;
    }
  }
  __syncthreads();
  {
    const int npv = R >> 3, nev = (eloc + 7) >> 3;
    int4* gp = reinterpret_cast<int4*>(rtab + F2P_POS_W);
    int4* ge = reinterpret_cast<int4*>(rtab + F2P_ENT_W);
    const int4* sp = reinterpret_cast<const int4*>(s_pos);
    const int4* se = reinterpret_cast<const int4*>(s_ent);
    for (int k = tid; k < npv; k += NT) gp[k] = sp[k];
    for (int k = tid; k < nev; k += NT) ge[k] = se[k];
  }
  if (w == 0) {
    const int c = cnt_l, o = off_l;
    const int nf0 = c > 8 ? (c + 63) / 64 : 0, ns = (c >= 1 && c <= 8) ? 1 : 0;
    const int mh = (c + F2P_HOTMAX - 1) / F2P_HOTMAX;
    const bool hs = M >= F2P_HOT_MIN_M && c > 64 && mh < nf0;
    const int nf = hs ? mh : nf0;
    int fi = nf, si = ns;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int njF = __shfl_sync(0xffffffffu, fi, 31), njS = __shfl_sync(0xffffffffu, si, 31);
    unsigned* job = reinterpret_cast<unsigned*>(rtab + F2P_JOB_W);
    const int fb = fi - nf, sb = njF + si - ns;
    for (int k = 0; k < nf; ++k) {
      if (hs) {
        const int a = (k * c) / nf, b = ((k + 1) * c) / nf;
        job[fb + k] = (unsigned)lane | ((unsigned)(b - a) << 8) | ((unsigned)(o + a) << 16);
        continue;
      }
      job[fb + k] = (unsigned)lane | ((unsigned)min(64, c - 64 * k) << 8) | ((unsigned)(o + 64 * k) << 16);
    }
    if (ns) job[sb] = (unsigned)lane | ((unsigned)c << 8) | ((unsigned)o << 16);
    if (lane == 0) {
      rtab[0] = M | (eloc << 16);
      rtab[1] = njF | (njS << 16);
      rtab[2] = (int)gridDim.x;
      rtab[3] = 0;
      *done = 0;
    }
  }
}
''',
_G12_SRC_T0.substitute(V0=r'''__global__ void __launch_bounds__(256) rt_top8w_f2_k(const float* __restrict__ P, long ss, long st,
''', V1=r'''                         int* __restrict__ lids, float mult, float eps, int local, int T,
                         int* __restrict__ f2tab, int* __restrict__ f2done) {
''', V2=r''' if (t < T) {
''', V3=r''' }
 if (f2tab) f2p_tables(lids, T, f2tab, f2done);
'''),
r'''
static int* g_f2p_tab = nullptr;
static int* g_f2p_done = nullptr;
void rt_top8w_f2_set(at::Tensor rtab, at::Tensor done) {
  TORCH_CHECK(rtab.numel() == 3164 && rtab.scalar_type() == at::kInt && done.numel() >= 1 && done.scalar_type() == at::kInt,
              "rt_top8w_f2_set: rtab int32 [3164], done int32");
  g_f2p_tab = rtab.data_ptr<int>(); g_f2p_done = done.data_ptr<int>();
}
void rt_top8w_launch(at::Tensor P, int64_t S, int64_t ss, int64_t st_, at::Tensor bias, at::Tensor ls, at::Tensor ids,
          at::Tensor wts, at::Tensor lids, int64_t T, double mult, double eps, int64_t local) {
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3((unsigned)((T + 7) / 8));
 cfg.blockDim = dim3(256);
 cfg.dynamicSmemBytes = 0;
 cfg.stream = at::cuda::getCurrentCUDAStream();
 cudaLaunchAttribute attr[1];
 attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attr[0].val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = attr;
 cfg.numAttrs = 1;
 const float* p = P.data_ptr<float>();
 const float* b = bias.data_ptr<float>();
 const int* l = ls.data_ptr<int>();
 int* i = ids.data_ptr<int>();
 float* w = wts.data_ptr<float>();
 int* li = lids.data_ptr<int>();
 TORCH_CHECK(bias.numel() == 256, "rt_top8w: 256 experts");
 int* f2t = g_f2p_tab;
 int* f2d = g_f2p_done;
 g_f2p_tab = g_f2p_done = nullptr;
 TORCH_CHECK(f2t == nullptr || T * 8 <= 3072, "rt_top8w: F2 tables need T <= 384");
 cudaError_t e = cudaErrorInvalidValue;
 if (f2t) switch (S) {
  case 1: e = cudaLaunchKernelEx(&cfg, rt_top8w_f2_k<1>, p, (long)ss, (long)st_, b, l, i, w, li, (float)mult, (float)eps, (int)local, (int)T, f2t, f2d); break;
  case 2: e = cudaLaunchKernelEx(&cfg, rt_top8w_f2_k<2>, p, (long)ss, (long)st_, b, l, i, w, li, (float)mult, (float)eps, (int)local, (int)T, f2t, f2d); break;
  case 16: e = cudaLaunchKernelEx(&cfg, rt_top8w_f2_k<16>, p, (long)ss, (long)st_, b, l, i, w, li, (float)mult, (float)eps, (int)local, (int)T, f2t, f2d); break;
  default: TORCH_CHECK(false, "rt_top8w: S");
 }
 else switch (S) {
  case 1: e = cudaLaunchKernelEx(&cfg, rt_top8w_k<1>, p, (long)ss, (long)st_, b, l, i, w, li, (float)mult, (float)eps, (int)local, (int)T); break;
  case 2: e = cudaLaunchKernelEx(&cfg, rt_top8w_k<2>, p, (long)ss, (long)st_, b, l, i, w, li, (float)mult, (float)eps, (int)local, (int)T); break;
  case 16: e = cudaLaunchKernelEx(&cfg, rt_top8w_k<16>, p, (long)ss, (long)st_, b, l, i, w, li, (float)mult, (float)eps, (int)local, (int)T); break;
  default: TORCH_CHECK(false, "rt_top8w: S");
 }
 TORCH_CHECK(e == cudaSuccess, "rt_top8w launch: ", cudaGetErrorString(e));
}
__global__ void __launch_bounds__(512) pren_k(const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ w,
                       __nv_bfloat16* __restrict__ out, float eps) {
 constexpr int N = 4096;
 __shared__ float wsum[16];
 __shared__ float s_r;
 const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
 const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w) + tid);
 if ((wv.x ^ wv.w) != 0x7f7f7f7fu || eps > 0.f) asm volatile("griddepcontrol.wait;" ::: "memory");
 asm volatile("griddepcontrol.launch_dependents;");
 const uint4 yv = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)t * N) + tid);
 const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
 float2 f[4];
 float s = 0.f;
#pragma unroll
 for (int q = 0; q < 4; ++q) {
  f[q] = __bfloat1622float2(y2[q]);
  s = fmaf(f[q].x, f[q].x, s);
  s = fmaf(f[q].y, f[q].y, s);
 }
#pragma unroll
 for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
 if (lane == 0) wsum[wid] = s;
 __syncthreads();
 if (wid == 0) {
  float a = lane < 16 ? wsum[lane] : 0.f;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
  if (lane == 0) s_r = rsqrtf(a / (float)N + eps);
 }
 __syncthreads();
 const float r = s_r;
 const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
 uint4 ov;
 __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
 for (int q = 0; q < 4; ++q) {
  const float2 wf = __bfloat1622float2(w2[q]);
  o2[q] = __floats2bfloat162_rn(f[q].x * r * wf.x, f[q].y * r * wf.y);
 }
 reinterpret_cast<uint4*>(out + (size_t)t * N)[tid] = ov;
}
static int g_pren_dsm = 0;
void pren_dsm_next(int64_t v) { g_pren_dsm = (int)v; }
void pren_launch(at::Tensor y, at::Tensor w, at::Tensor out, double eps) {
 TORCH_CHECK(y.scalar_type() == at::kBFloat16 && y.dim() == 2 && y.size(1) == 4096 && y.is_contiguous() &&
       w.scalar_type() == at::kBFloat16 && w.numel() == 4096 && out.is_contiguous() &&
       out.sizes() == y.sizes() && reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0 &&
       reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0 &&
       reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "pren: shapes / alignment");
 const int dsm_ = g_pren_dsm; g_pren_dsm = 0;
 if (dsm_ > 0) { static int set_ = 0; if (set_ < dsm_) {
   TORCH_CHECK(cudaFuncSetAttribute(pren_k, cudaFuncAttributeMaxDynamicSharedMemorySize, dsm_) == cudaSuccess, "pren: smem attribute");
   set_ = dsm_; } }
 g12_launch(pren_k, dim3((unsigned)y.size(0)), dim3(512), (size_t)dsm_, at::cuda::getCurrentCUDAStream(),
      reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
}
''',
])
PIPE_CPP = ""
RGF_KEYS = ("NW", "OCC", "MT", "PD", "L2P", "NTM")
RGP_KEYS = ("NW", "OCC", "MT", "PD", "NTM")
RGR_KEYS = ("KIND", "NW", "OCC", "MT", "PD", "L2P", "NTM", "BPF")
RG_KEYS = ("KIND", "NW", "OCC", "MT", "PD", "L2P", "PDL", "NTM", "BF", "ZF", "SKC", "BPF", "WD")
def pipe_source(rg_variants, rgf_variants=(), rgr_variants=(), rgp_variants=()):
	sw = []
	for i, d in enumerate(rg_variants):
		targs = ", ".join(str(d.get(k, 0)) for k in RG_KEYS)
		sw.append(f"        case {i}: launch_rg<{targs}>(codes, sfs, gs, pw, meta, tok_of_slot, bsrc, "
				  f"dst, part, tcnt, ssq, (int)nblk, (int)cwp, zrow); break;")
	swf = []
	for i, d in enumerate(rgf_variants):
		targs = ", ".join(str(d.get(k, 0)) for k in RGF_KEYS)
		swf.append(f"        case {i}: launch_rgf<{targs}>(c13, s13, c2, s2, gs13, gs2, pw, meta, tok_of_slot, x, "
				   f"interb, zb, ssq, (int)nblk, (int)cwp, zrow); break;")
	swr = []
	for i, d in enumerate(rgr_variants):
		targs = ", ".join(str(d.get(k, 0)) for k in RGR_KEYS)
		swr.append(f"        case {i}: launch_rgr<{targs}>(codes, sfs, gs, pw, ids, meta, sor, bsrc, dst, ssq, "
				   f"(int)nblk, (int)cwp, zrow, (int)TK, (int)ls, (int)lc, (int)tpp, (int)hot_min); break;")
	swp = []
	for i, d in enumerate(rgp_variants):
		targs = ", ".join(str(d.get(k, 0)) for k in RGP_KEYS)
		swp.append(f"        case {i}: launch_rgp<{targs}>(c13, s13, c2, s2, gs13, gs2, pw, ids, tw, x, interb, zb, out, "
				   f"gbar, (int)nblk, (int)cwp, zrow, (int)TK, (int)ls, (int)lc, (int)tpp, tsb); break;")
	return (RDM_PIPE_SRC.replace("//@@RGSWITCH@@", "\n".join(sw)).replace("//@@RGFSWITCH@@", "\n".join(swf))
			.replace("//@@RGRSWITCH@@", "\n".join(swr)).replace("//@@RGPSWITCH@@", "\n".join(swp)))
def w13_tile_perm(t, I=4096):
	E, R2, X = t.shape
	v = t.view(E, 2, I // 8, 8, X)
	return v.permute(0, 2, 1, 3, 4).reshape(E, R2, X).contiguous()
def _fold_scales(w_u8, sf_u8):
	neg = (sf_u8 & 0x80) != 0
	zero = (sf_u8 & 0x7F) == 0
	w = w_u8.reshape(*w_u8.shape[:-1], 256, 8)
	w = torch.where(neg.unsqueeze(-1), w ^ 0x88, w)
	w = torch.where(zero.unsqueeze(-1), torch.zeros_like(w), w)
	sf = torch.where(zero, torch.full_like(sf_u8, 0x38), sf_u8 & 0x7F)
	return w.reshape(w_u8.shape).contiguous(), sf.contiguous()
def rd_prepare(weights, mts=(1,), bf=0):
	w13 = weights["w13"].view(torch.uint8)
	sf13 = weights["w13_sf"].view(torch.uint8)
	w2 = weights["w2"].view(torch.uint8)
	sf2 = weights["w2_sf"].view(torch.uint8)
	dev = w13.device
	st = {}
	w13p, sf13p = w13_tile_perm(w13), w13_tile_perm(sf13)
	if bf:
		w13p, sf13p = _fold_scales(w13p, sf13p)
		w2b, sf2b = _fold_scales(w2.contiguous(), sf2.contiguous())
	for mt in sorted(set(mts)):
		if bf:
			st[f"rd_c13_m{mt}"] = rd_pack_codes_k(w13p, mt, dq=3)
			st[f"rd_s13_m{mt}"] = rd_pack_sf_k(sf13p, mt, dq=3)
			st[f"rd_c2_m{mt}"] = rd_pack_codes_k(w2b, mt, dq=3)
			st[f"rd_s2_m{mt}"] = rd_pack_sf_k(sf2b, mt, dq=3)
		else:
			st[f"rd_c13_m{mt}"] = rd_pack_codes(w13p, mt, dq=2)
			st[f"rd_s13_m{mt}"] = rd_pack_sf(sf13p, mt)
			st[f"rd_c2_m{mt}"] = rd_pack_codes(w2.contiguous(), mt, dq=2)
			st[f"rd_s2_m{mt}"] = rd_pack_sf(sf2.contiguous(), mt)
	if bf and E_Q6:
		q13 = rd_pack_sf_q6(sf13p)
		q2 = rd_pack_sf_q6(sf2b) if q13 is not None else None
		if q13 is not None and q2 is not None:
			st["rd_s13_q6"], st["rd_s2_q6"] = q13, q2
	del w13p, sf13p
	if bf:
		del w2b, sf2b
	st["rd_gs13"] = torch.nn.functional.pad(weights["w13_gs"].float().flatten(),
											(0, max(0, 256 - weights["w13_gs"].numel()))).contiguous()
	st["rd_gs2"] = torch.nn.functional.pad(weights["w2_gs"].float().flatten(),
										   (0, max(0, 256 - weights["w2_gs"].numel()))).contiguous()
	st["rd_pw"] = (1.0 + weights["post_norm_w"].float()).contiguous()
	A, RM = RD_ACTMAX, RD_RMAX
	st["rd_part1"] = torch.zeros(A * 512 * 4 * 128, dtype=torch.float32, device=dev)
	st["rd_tcnt1"] = torch.zeros(A * 512, dtype=torch.int32, device=dev)
	st["rd_part2"] = torch.zeros(A * 256 * 4 * 128, dtype=torch.float32, device=dev)
	st["rd_tcnt2"] = torch.zeros(A * 256, dtype=torch.int32, device=dev)
	st["rd_meta"] = torch.zeros(1280 + 455, dtype=torch.int32, device=dev)
	assert 2 + 5 * A + 1 + 3 * 32 + A <= 1280, "HWT: META_HW"
	st["rd_tos"] = torch.zeros(RM, dtype=torch.int32, device=dev)
	st["rd_sor"] = torch.zeros(RM, dtype=torch.int32, device=dev)
	st["rd_ssq"] = torch.zeros(RM, dtype=torch.float32, device=dev)
	st["rd_zero"] = torch.zeros(4096, dtype=torch.float16, device=dev)
	st["rd_gbar"] = torch.zeros(2, dtype=torch.int32, device=dev)
	return st
RD_CW = 8 | (12 << 10) | (14 << 20)
RD_ACTMAX = 192
RD_RMAX = 2048
_RD_MS = frozenset(range(1, 257))
_RD_TIERS = [(1, 6), (16, 0), (28, 2), (256, 4)]
_RD_CFG = (dict(KIND=1, NW=8, OCC=2, MT=1, PD=8, L2P=0, PDL=1, NTM=1, BF=1, ZF=0, SKC=1, BPF=0, WD=0, HOT=0),
		   dict(KIND=2, NW=8, OCC=2, MT=1, PD=8, L2P=0, PDL=1, NTM=1, BF=1, ZF=0, SKC=1, BPF=0, WD=0),
		   dict(KIND=1, NW=8, OCC=2, MT=1, PD=8, L2P=0, PDL=1, NTM=2, BF=1, ZF=0, SKC=1, BPF=0, WD=0, HOT=0),
		   dict(KIND=2, NW=8, OCC=2, MT=1, PD=8, L2P=0, PDL=1, NTM=2, BF=1, ZF=0, SKC=1, BPF=0, WD=0),
		   dict(KIND=1, NW=8, OCC=2, MT=2, PD=4, L2P=0, PDL=1, NTM=2, BF=1, ZF=0, SKC=1, BPF=0, WD=150, HOT=0),
		   dict(KIND=2, NW=8, OCC=2, MT=2, PD=4, L2P=0, PDL=1, NTM=2, BF=1, ZF=0, SKC=1, BPF=0, WD=150),
		   dict(KIND=1, NW=8, OCC=2, MT=1, PD=4, L2P=0, PDL=1, NTM=1, BF=1, ZF=0, SKC=1, BPF=0, WD=0, HOT=0),
		   dict(KIND=2, NW=8, OCC=2, MT=1, PD=4, L2P=0, PDL=1, NTM=1, BF=1, ZF=0, SKC=1, BPF=0, WD=0))
_RD_CFG_EXT = _RD_CFG + tuple(dict(c, PDL=0) for c in _RD_CFG)
_RD_OVL_OFF = len(_RD_CFG)
_MH6_CPP = ""
_MH6_CFLAGS = ['-O3', '--use_fast_math', '-gencode=arch=compute_90a,code=sm_90a']
def hw_alloc(st, dev):
	import torch
	rows = 2048 + 16 * 64
	if "hw_ximg" not in st:
		st["hw_ximg"] = torch.zeros((rows, 4096), dtype=torch.bfloat16, device=dev)
		st["hw_iimg"] = torch.zeros((rows, 4096), dtype=torch.bfloat16, device=dev)
		st["hw_part"] = torch.zeros(2 * 64 * 32 * 16 * 32 * 64, dtype=torch.float32, device=dev)
		st["hw_tcnt"] = torch.zeros(2 * 64 * 64, dtype=torch.int32, device=dev)
	return st
def hw5b_pack(st):
	import torch
	for kind, R in (("13", 8192), ("2", 4096)):
		if f"hw5b_c{kind}" in st:
			continue
		c = st[f"rd_c{kind}_m1"]
		s = st[f"rd_s{kind}_m1"]
		E = c.shape[0]
		NRB = R // 256
		cc = c.reshape(E, NRB, 16, 64, 512).permute(0, 1, 3, 2, 4).reshape(E, NRB, 32, 2 * 16 * 512)
		ss = s.reshape(E, NRB, 16, 32, 32).permute(0, 1, 3, 2, 4).contiguous().view(torch.uint8).reshape(E, NRB, 32, 16 * 32 * 4)
		st[f"hw5b_c{kind}"] = torch.cat([cc, ss], dim=-1).contiguous()
		st[f"hw5b_s{kind}"] = s
		torch.cuda.synchronize()
	return st
def hw5b_alloc(st, dev):
	hw_alloc(st, dev)
	return hw5b_pack(st)
_MW_MMIN = 128
RW3_RMAX = 1024
RW3_CPP = (
		'void rgx(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);\n'
		'void rk3x(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);\n'
		'void rgx_fold_next(torch::Tensor);\n'
		'void rk3x_fold_next(torch::Tensor);\n'
		'void rgx_pdl1_next(torch::Tensor);\n'
		'void rgx_fwz_next();\n'
		'void rgo(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t);\n'
	)
def rw3_source(cfgs):
	cases = []
	for i, d in enumerate(cfgs):
		targs = ", ".join(str(d.get(k, 0)) for k in RG_KEYS)
		cases.append(f"        case {i}: launch_rgx<{targs}>(codes, sfs, gs, pw, ids, meta, sor, ssq, flag, bsrc, dst, "
					 f"part, tcnt, (int)nblk, (int)cwp, zrow, (int)n_routes, (int)TK, (int)ls, (int)lc, (int)tpp, "
					 f"(int)hot_min); break;")
	if len(cfgs) > 4:
		targs = ", ".join(str(cfgs[4].get(k, 0)) for k in RG_KEYS) + ", 4"
		cases.append(f"        case 6: launch_rgx<{targs}>(codes, sfs, gs, pw, ids, meta, sor, ssq, flag, bsrc, dst, "
					 f"part, tcnt, (int)nblk, (int)cwp, zrow, (int)n_routes, (int)TK, (int)ls, (int)lc, (int)tpp, "
					 f"(int)hot_min); break;")
	targs = ", ".join(str(cfgs[0].get(k, 0)) for k in RG_KEYS) + ", 1, 1"
	cases.append(f"        case 7: launch_rgx<{targs}>(codes, sfs, gs, pw, ids, meta, sor, ssq, flag, bsrc, dst, "
				 f"part, tcnt, (int)nblk, (int)cwp, zrow, (int)n_routes, (int)TK, (int)ls, (int)lc, (int)tpp, "
				 f"(int)hot_min); break;")
	if len(_RD_CFG) > 6:
		for cn, cf, ex in ((8, _RD_CFG[6], ", 1, 1"), (9, _RD_CFG[7], "")):
			targs = ", ".join(str(cf.get(k, 0)) for k in RG_KEYS) + ex
			cases.append(f"        case {cn}: launch_rgx<{targs}>(codes, sfs, gs, pw, ids, meta, sor, ssq, flag, bsrc, dst, "
					 f"part, tcnt, (int)nblk, (int)cwp, zrow, (int)n_routes, (int)TK, (int)ls, (int)lc, (int)tpp, "
					 f"(int)hot_min); break;")
	for cn, cf, ex in ((10, dict(cfgs[0], BF=2), ", 1, 1"), (11, dict(cfgs[1], BF=2), ""), (12, dict(cfgs[0], BF=2), "")):
		targs = ", ".join(str(cf.get(k, 0)) for k in RG_KEYS) + ex
		cases.append(f"        case {cn}: launch_rgx<{targs}>(codes, sfs, gs, pw, ids, meta, sor, ssq, flag, bsrc, dst, "
				 f"part, tcnt, (int)nblk, (int)cwp, zrow, (int)n_routes, (int)TK, (int)ls, (int)lc, (int)tpp, "
				 f"(int)hot_min); break;")
	return RW3_SRC.replace("//@@RGXSWITCH@@", "\n".join(cases))
for _k in (0, 2, 4, 6):
	_a, _b = _RD_CFG[_k], _RD_CFG[_k + 1]
	assert all(_a[f] == _b[f] for f in ("NW", "OCC", "MT", "PD", "WD")) and _a["NW"] == 8 and _b["SKC"] == 1
	assert _b["WD"] == 0 or _b["WD"] >= 100
SW_RGV = True
RGV_TMAX = 8
def rw3_forward(ext, st, x, ids, tw, ls, lc, TK, k):
	pf = st.pop("pfold_on", False)
	a, b = _RD_CFG[k], _RD_CFG[k + 1]
	M = x.shape[0]
	R = M * TK
	dev = x.device
	interb = st["rw3_interb"][:R] if ("rw3_interb" in st and R <= st["rw3_interb"].shape[0]) else torch.empty((R, 4096), dtype=torch.bfloat16, device=dev)
	zb = st["rw3_zb"][:R] if ("rw3_zb" in st and R <= st["rw3_zb"].shape[0]) else torch.empty((R, 4096), dtype=torch.bfloat16, device=dev)
	out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
	tpp = 8 * a["NTM"]
	if pf:
		assert k in (0, 6) and R <= 256, "pfold: tier 0 / 6 only"
		ext.rgx_fold_next(st["pre_ssq"])
		if M == 1 and L3PF_MODE == 3:
			ext.rgx_pdl1_next(_FFN1[x.device][0] if x.device in _FFN1 else ids[:0])
		elif M == 1 and L3PF_MODE == 4:
			ext.rgx_fwz_next()
	if SW_RGV and k in (0, 6) and R <= 576 and M <= RGV_TMAX and a["MT"] == 1 and b["MT"] == 1:
		q6 = "rd_s13_q6" in st
		ext.rgo(st["rd_c13_m1"], st["rd_s13_q6" if q6 else "rd_s13_m1"], st["rd_c2_m1"], st["rd_s2_q6" if q6 else "rd_s2_m1"], st["rd_gs13"], st["rd_gs2"], st["rd_pw"], ids,
				st["rd_meta"], st["rd_sor"], st["rd_ssq"], x, interb, zb, st["rd_zero"], R, TK, ls, lc, int(q6))
	else:
		q6 = "rd_s13_q6" in st and k == 0 and R <= 256
		ext.rgx(((10 if pf else 12) if q6 else (8 if k == 6 else 7) if pf else k if R <= 256 else 6), st[f"rd_c13_m{a['MT']}"], st["rd_s13_q6" if q6 else f"rd_s13_m{a['MT']}"], st["rd_gs13"], st["rd_pw"], ids, st["rd_meta"],
				st["rd_sor"], st["rd_ssq"], st["rw3_desc"], x, interb, st["rd_part1"], st["rw3_pool"], 132 * a["OCC"],
				RD_CW, st["rd_zero"], R, TK, ls, lc, tpp, 0)
		ext.rgx((11 if q6 else 9 if k == 6 else k + 1), st[f"rd_c2_m{b['MT']}"], st["rd_s2_q6" if q6 else f"rd_s2_m{b['MT']}"], st["rd_gs2"], st["rd_pw"], ids, st["rd_meta"],
				st["rd_sor"], st["rd_ssq"], st["rw3_desc"], interb, zb, st["rd_part2"], st["rw3_pool"], 132 * b["OCC"],
				RD_CW, st["rd_zero"], R, TK, ls, lc, tpp, 0)
	if pf:
		ext.rk3x_fold_next(st["pre_ssq"])
	ext.rk3x(st["rd_sor"], tw, st["rd_ssq"], zb, out, st["rw3_pool"], TK, b["PDL"], 1)
	return out
_RD_EXT = None
def _rd_ext():
	global _RD_EXT
	if _RD_EXT is None:
		_lv_wait_fn("_rd_ext")
		if _RD_EXT is not None:
			return _RD_EXT
		from torch.utils.cpp_extension import load_inline
		import hashlib
		_RD_EXT = load_inline(name="crdmmxhwt_w9_058ce034_p10f8cd91b_p01630f08_eq6g3_mC2_c1bwsbc_d2efa_bmSP2_" + hashlib.md5(("rdm_pipe_v18w_rw3n_" + "_".join(
								  str(d.get(k, 0)) for d in _RD_CFG_EXT for k in RG_KEYS) + "_hot6_b0b8661629p6f1_p3").encode()).hexdigest()[:16],
							  cpp_sources=PIPE_CPP + "\n" + _MH6_CPP + "\n" + RW3_CPP,
							  cuda_sources=pipe_source(list(_RD_CFG_EXT)) + _MH6_CUDA + rw3_source(list(_RD_CFG[:6])),
							  functions=['rgx', 'rk3x', 'rgx_fold_next', 'rgx_pdl1_next', 'rgx_fwz_next', 'rk3x_fold_next', 'rgo'],
							  extra_cuda_cflags=_MH6_CFLAGS,
							  verbose=False)
	return _RD_EXT
_lv_submit(_rd_ext)
def _rd_ok(M, H, I, EL, TK):
	return (M in _RD_MS and H == 4096 and I == 4096 and EL <= 32 and 1 <= TK <= 16
			and M * TK <= RD_RMAX)
def _rd_path(x, ids, tw, ls, EL, TK, weights):
	M = x.shape[0]
	k = next((i for mx, i in _RD_TIERS if M <= mx), _RD_TIERS[-1][1])
	assert k in (0, 2, 4, 6) and M * TK <= RW3_RMAX and "rw3_pool" in weights and _RD_CFG[k]["BF"] == 1, "rd: rw3 form only"
	return rw3_forward(_rd_ext(), weights, x, ids, tw, ls, EL, TK, k)
_G12_CPP = (
		'void gemv_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,\n                 int64_t n, int64_t k, int64_t g12, int64_t ks, int64_t u, int64_t ldm, int64_t mode,\n                 at::Tensor sink);\n'
		'void decode_launch(at::Tensor wp, at::Tensor out, int64_t n, int64_t k);\n'
		'void gemm_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale,\n                 int64_t m, int64_t n, int64_t k, int64_t g12, int64_t ks, int64_t u, int64_t mt,\n                 int64_t ldy);\n'
		'void gemm_kx_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m, int64_t n, int64_t k, int64_t ks, int64_t u, int64_t ldy, int64_t pace);\n'
		'void ffn2pf_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t k, int64_t ks, int64_t u, at::Tensor nw, at::Tensor xn, at::Tensor ssq, double neps, at::Tensor Wr, at::Tensor P, at::Tensor bias, at::Tensor ls, at::Tensor ids, at::Tensor wts, at::Tensor lids, double mult, double reps, int64_t local, at::Tensor tickets, at::Tensor xr, at::Tensor pfe, at::Tensor c13, at::Tensor s13, int64_t pfg, int64_t mode, at::Tensor pfs);\n'
		'void rt_top8w_launch(at::Tensor P, int64_t S, int64_t ss, int64_t st_, at::Tensor bias, at::Tensor ls, at::Tensor ids,\n                     at::Tensor wts, at::Tensor lids, int64_t T, double mult, double eps, int64_t local);\n'
		'void rt_top8w_f2_set(at::Tensor rtab, at::Tensor done);\n'
		'void g12_nopdl_next();\n'
		'void g12_fold_next(at::Tensor w, at::Tensor ssq);\n'
		'int64_t g12_fold_used();\n'
		'void pren_dsm_next(int64_t v);\n'
		'void pren_launch(at::Tensor y, at::Tensor w, at::Tensor out, double eps);\n'
		'void gtv_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m, int64_t n, int64_t k, int64_t ks, int64_t ldy, int64_t dly);\n'
		'void gtv_pf_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, int64_t m, int64_t n, int64_t k, int64_t ks, int64_t ldy, int64_t dly, int64_t pfa, int64_t pfn);\n'
	)
_g12_ext = _LvExt(
	name='cokc_g12_w9_b1cc5473_p01630f08_jUPk_b0_c2KbmSP2',
	cpp_sources=[_G12_CPP],
	cuda_sources=[_G12_SRC],
	functions=['gemv_launch', 'gemm_launch', 'decode_launch', 'ffn2pf_launch', 'pren_launch', 'pren_dsm_next', 'g12_nopdl_next', 'g12_fold_next', 'g12_fold_used', 'rt_top8w_launch', 'rt_top8w_f2_set', 'gtv_launch', 'gemm_kx_launch', 'gtv_pf_launch'],
	extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
	verbose=False,
)
_G12_MAXP = 32
_G12_M1 = {'pooler': (8, 4), 'qkv_gate': (8, 4), 'o': (16, 1), 'unpooler': (16, 4)}
_G12_M8 = {'pooler': (16, 2), 'qkv_gate': (16, 2), 'o': (8, 2), 'unpooler': (16, 2)}
_G12_M16 = {}
_PN_KX = {'o', 'pooler', 'qkv_gate'}
_GTV = {'o': 8, 'unpooler': 16}
_GTV_DLY = {}
_OPD16 = {}
_OKX_PACE = {}
_GTV_RT = {}
def _g12_codec_factory():
	import torch
	ELO_SCALED = 112
	VDEC = 2.0 ** -15
	_ROWOFF = (0, 0, 8, 8, 0, 0, 8, 8)
	_KOFS = (0, 1, 0, 1, 2, 3, 2, 3)
	_KNAT = (0, 1, 0, 1, 8, 9, 8, 9)
	def _u16(w):
		return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
	def _to_i32(v):
		v = v & 0xFFFFFFFF
		return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
	def exp_stats(w):
		u = _u16(w)
		e = (u >> 7) & 0xFF
		mag = u & 0x7FFF
		h = torch.bincount(e.flatten(), minlength=256).cpu().long()
		zeros = int((mag == 0).sum())
		den = int(((e == 0) & (mag != 0)).sum())
		hh = h.clone()
		hh[0] = 0
		hh[255] = 0
		c = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(hh, 0)])
		best, elo = -1, 1
		for lo in range(1, 240):
			cnt = int(c[lo + 16] - c[lo])
			if cnt > best:
				best, elo = cnt, lo
		nz = h.clone()
		nz[0] = 0
		used = (nz > 0).nonzero().flatten().tolist()
		ent = 0.0
		p = nz.double() / max(1, int(nz.sum()))
		ent = float(-(p[p > 0] * p[p > 0].log2()).sum())
		return dict(hist=h, zeros=zeros, denormals=den, elo=elo, esc=w.numel() - best,
					emin=used[0] if used else 0, emax=used[-1] if used else 0, exp_entropy=ent)
	def _gather_index(N, K, device, natural=False):
		NT, NC = N // 16, K // 64
		ar = lambda n: torch.arange(n, device=device, dtype=torch.long)
		rt = ar(NT).view(NT, 1, 1, 1, 1)
		c = ar(NC).view(1, NC, 1, 1, 1)
		l = ar(32).view(1, 1, 32, 1, 1)
		j = ar(4).view(1, 1, 1, 4, 1)
		rowoff = torch.tensor(_ROWOFF, device=device).view(1, 1, 1, 1, 8)
		row = 16 * rt + (l >> 2) + rowoff
		if natural:
			kn = torch.tensor(_KNAT, device=device).view(1, 1, 1, 1, 8)
			k = 64 * c + 16 * j + 2 * (l & 3) + kn
		else:
			kofs = torch.tensor(_KOFS, device=device).view(1, 1, 1, 1, 8)
			k = 64 * c + 16 * (l & 3) + 4 * j + kofs
		return row * K + k
	def encode(w, elo=None, natural=False):
		N, K = w.shape
		assert N % 16 == 0 and K % 64 == 0
		st = exp_stats(w)
		if elo is None:
			elo = st["elo"]
		ks = ELO_SCALED - elo
		u = _u16(w)
		e = (u >> 7) & 0xFF
		inwin = (e >= elo) & (e <= elo + 15)
		es = e + ks
		us = (u & 0x807F) | (es << 7)
		lowb = torch.where(inwin, us & 0xFF, torch.zeros_like(us))
		s = torch.where(inwin, (us >> 15) & 1, torch.zeros_like(us))
		h = torch.where(inwin, ((us >> 8) & 0x7F) - 56, torch.zeros_like(us))
		assert int(h.min()) >= 0 and int(h.max()) <= 7
		G = _gather_index(N, K, w.device, natural)
		lg = lowb.flatten().long()[G]
		sg = s.flatten().long()[G]
		hg = h.flatten().long()[G]
		LA = lg[..., 0] | lg[..., 1] << 8 | lg[..., 2] << 16 | lg[..., 3] << 24
		LB = lg[..., 4] | lg[..., 5] << 8 | lg[..., 6] << 16 | lg[..., 7] << 24
		X = torch.zeros_like(LA)
		for i in range(4):
			byte = sg[..., i] << 7 | hg[..., 4 + ((i + 1) & 3)] << 4 | sg[..., 4 + i] << 3 | hg[..., i]
			X = X | byte << (8 * i)
		p0 = torch.stack([LA[..., 0], LB[..., 0], LA[..., 1], LB[..., 1]], -1)
		p1 = torch.stack([LA[..., 2], LB[..., 2], LA[..., 3], LB[..., 3]], -1)
		p2 = X
		packed = _to_i32(torch.stack([p0, p1, p2], dim=2))
		esc = (~inwin).nonzero()
		wtrue = w[esc[:, 0], esc[:, 1]].float() * (2.0 ** ks)
		return dict(packed=packed.contiguous(), ks=ks, elo=elo, N=N, K=K, esc_rc=esc,
					esc_w=wtrue, stats=st, natural=natural)
	def decode_ref(enc):
		N, K, ks = enc["N"], enc["K"], enc["ks"]
		P = enc["packed"].long() & 0xFFFFFFFF
		L = torch.cat([P[:, :, 0], P[:, :, 1]], -1)
		X = P[:, :, 2]
		LA = L[..., 0::2]
		LB = L[..., 1::2]
		HA = (X & 0x87878787) | 0x38383838
		XR = ((X << 4) | (X >> 28)) & 0xFFFFFFFF
		HB = (XR & 0x87878787) | 0x38383838
		vals = []
		for i in range(4):
			vals.append(((HA >> (8 * i)) & 0xFF) << 8 | ((LA >> (8 * i)) & 0xFF))
		for i in range(4):
			vals.append(((HB >> (8 * i)) & 0xFF) << 8 | ((LB >> (8 * i)) & 0xFF))
		dec = torch.stack(vals, -1)
		return _finish(enc, dec.flatten(), _gather_index(N, K, P.device, enc.get("natural", False)).flatten())
	def _finish(enc, dec_flat, idx_flat):
		N, K, ks = enc["N"], enc["K"], enc["ks"]
		out = torch.empty(N * K, dtype=torch.long, device=dec_flat.device)
		e = (dec_flat >> 7) & 0xFF
		orig = (dec_flat & 0x807F) | ((e - ks) << 7)
		out[idx_flat] = orig
		out = out.view(N, K)
		rc = enc["esc_rc"]
		if len(rc):
			wt = (enc["esc_w"] * (2.0 ** -ks)).to(torch.bfloat16)
			out[rc[:, 0], rc[:, 1]] = _u16(wt).long()
		o16 = torch.where(out >= 32768, out - 65536, out).to(torch.int16)
		return o16.view(torch.bfloat16)
	def patch_blocks(enc, rows_per_cta, maxp):
		N = enc["N"]
		nb = N // rows_per_cta
		dev = enc["packed"].device
		blk = torch.zeros((nb, maxp, 2), dtype=torch.long, device=dev)
		blk[:, :, 0] = 0xFFFF << 16
		rc = enc["esc_rc"]
		worst = 0
		if len(rc):
			wb = enc["esc_w"].view(torch.int32).long() & 0xFFFFFFFF
			r, k = rc[:, 0], rc[:, 1]
			b = r // rows_per_cta
			cnt = torch.bincount(b, minlength=nb)
			worst = int(cnt.max())
			if worst > maxp:
				raise RuntimeError(f"a CTA has {worst} escapes > {maxp}")
			start = torch.cumsum(cnt, 0) - cnt
			pos = torch.arange(len(r), device=dev) - start[b]
			blk[b, pos, 0] = ((r - b * rows_per_cta) << 16) | k
			blk[b, pos, 1] = wb
		return _to_i32(blk).contiguous(), worst
	def pack_bf16_frag(w):
		N, K = w.shape
		G = _gather_index(N, K, w.device)
		ug = _u16(w).flatten().long()[G]
		RA0 = ug[..., 0] | ug[..., 1] << 16
		RA1 = ug[..., 2] | ug[..., 3] << 16
		RB0 = ug[..., 4] | ug[..., 5] << 16
		RB1 = ug[..., 6] | ug[..., 7] << 16
		words = torch.stack([RA0, RA1, RB0, RB1], -1)
		return _to_i32(words.permute(0, 1, 3, 2, 4)).contiguous()
	return types.SimpleNamespace(_u16=_u16, _to_i32=_to_i32, exp_stats=exp_stats, _gather_index=_gather_index, encode=encode, decode_ref=decode_ref, _finish=_finish, patch_blocks=patch_blocks, pack_bf16_frag=pack_bf16_frag, VDEC=VDEC)
_g12c = _g12_codec_factory()
def _g12_pack(w):
	N, K = w.shape
	if N % 16 or K % 64 or K > 65536:
		return None
	enc = _g12c.encode(w)
	try:
		pt, worst = _g12c.patch_blocks(enc, 16, _G12_MAXP)
	except RuntimeError:
		return None
	out = torch.empty((N, K), dtype=torch.int16, device=w.device)
	_g12_ext.decode_launch(enc["packed"], out, N, K)
	dec = out.view(-1).to(torch.int32).long() & 0xFFFF
	ok = torch.equal(_g12c._finish(enc, dec, torch.arange(N * K, device=w.device)), w)
	del out, dec
	if not ok:
		return None
	ew_ = enc["esc_w"].float()
	has_sub = bool((ew_.numel() > 0) and (((ew_ != 0.0) & ((ew_.abs() < 4.6566128730773926e-10) | (ew_.abs() >= 256.0))).any().item() or ((w != 0) & (w.abs() < 1.1754943508222875e-38)).any().item()))
	return {"packed": enc["packed"], "pt": pt, "ks": enc["ks"], "N": N, "K": K, "has_sub": has_sub}
def _g12_bucket(m):
	return 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else None
_G12_SITES = ('o', 'pooler', 'qkv_gate', 'unpooler')
_LP_GXT_CPP = ('void gxt_pd_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, '
			   'int64_t m, int64_t n, int64_t k, int64_t R, int64_t G, int64_t SPW, int64_t U, int64_t MT, int64_t EM, '
			   'int64_t xsm);\nvoid gxt_pref_next(int64_t v);')
_lp_gxt_ext = _LvExt(name='cokc_lp_gxt_4251bd_p01630f08_p64033b83_c3pf1_m16G1', cpp_sources=[_LP_GXT_CPP], cuda_sources=[_LP_GXT_SRC],
						  functions=['gxt_pd_launch', 'gxt_pref_next'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
						  verbose=False)
_LP_GXT_CFG = {'unpooler': (4, 4, 16, 2, 16, 2), 'o': (4, 4, 4, 2, 16, 2)}
_LP_GXT_PD = True
_M16_GXTPREF = [-1]
def _lp_gxt(x, name, pk):
	c = _LP_GXT_CFG.get(name)
	if c is None:
		return None
	m, k = x.shape
	n = pk["N"]
	if not (9 <= m <= c[4] and k // 64 == c[1] * c[2] and n % (16 * c[0]) == 0 and x.data_ptr() % 16 == 0):
		return None
	if not (_LP_GXT_PD and name == 'unpooler'):
		return None
	if _M16_GXTPREF[0] >= 0:
		_lp_gxt_ext.gxt_pref_next(_M16_GXTPREF[0])
		_M16_GXTPREF[0] = -1
	y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
	fn = _lp_gxt_ext.gxt_pd_launch
	fn(pk["packed"], x, y, pk["pt"], _g12c.VDEC, 2.0 ** -pk["ks"], m, n, k, *c[:6], c[6] if len(c) > 6 else 0)
	return y
def _pn_pf1(state):
	pf = state.get("_pn_pf1")
	if pf is None and SW_FFN1 and "router_pairs" in state and "g12_pooler" in state:
		rp = state["router_pairs"]
		nb = rp.numel() * rp.element_size()
		if rp.is_contiguous() and nb % 32768 == 0 and rp.data_ptr() % 16 == 0:
			pf = state["_pn_pf1"] = (rp.data_ptr(), nb // 32768)
	return pf
def _g12_mm(x, name, state, n=None, out=None):
	pk = (state.get("g12_" + name))
	if pk is None or x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
		return None
	m, k = x.shape
	n = pk["N"] if n is None else n
	if pk["K"] != k or n > pk["N"] or n % 16 or m < 1:
		return None
	if out is not None and (out.dtype != torch.bfloat16 or out.dim() != 2 or out.shape[0] != m
							or out.shape[1] < n or out.stride(1) != 1):
		return None
	nc = k // 64
	osc = 2.0 ** -pk["ks"]
	gk = _GTV.get(name) if (m <= 8 and (name != "o" or m == 1)) else None
	if gk is not None and nc % gk == 0 and (nc // gk) in (2, 4):
		y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device) if out is None else out
		d_ = _GTV_DLY.get((name, m == 1), 0)
		if _GTV_RT.get((name, m == 1), 1) == 2:
			d_ = -1 - d_
		pf_ = _pn_pf1(state) if (name == "o" and m == 1 and gk == 8 and nc == 16 and d_ >= 0) else None
		if pf_ is not None:
			_g12_ext.gtv_pf_launch(pk["packed"], x, y, pk["pt"], _g12c.VDEC, osc, m, n, k, gk, y.stride(0), d_,
								   pf_[0], 0)
		else:
			_g12_ext.gtv_launch(pk["packed"], x, y, pk["pt"], _g12c.VDEC, osc, m, n, k, gk, y.stride(0), d_)
		return y
	if m == 1:
		ent = _G12_M1.get(name)
		if ent is None or nc % ent[0] or (nc // ent[0]) % ent[1]:
			return None
		y = torch.empty((1, n), dtype=torch.bfloat16, device=x.device) if out is None else out
		_g12_ext.gemv_launch(pk["packed"], x, y, pk["pt"], _g12c.VDEC, osc, n, k, 1, ent[0], ent[1], 0, 0, y)
		return y
	b = _g12_bucket(m)
	if b == 16 and out is None and n == pk["N"]:
		_lpy = _lp_gxt(x, name, pk)
		if _lpy is not None:
			return _lpy
	tab = _G12_M8 if b == 8 else _G12_M16 if b == 16 else {}
	if name in tab:
		ks, u = tab[name]
		if nc % ks or (nc // ks) % u:
			return None
		y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device) if out is None else out
		if b == 8 and name in _PN_KX:
			_g12_ext.gemm_kx_launch(pk["packed"], x, y, pk["pt"], _g12c.VDEC, osc, m, n, k, ks, u, y.stride(0), _OKX_PACE.get(name, 0))
		else:
			return None
		return y
	return None
@triton.jit
def _router_fused_m(x_ptr, hi_ptr, lo_ptr, out_ptr, M,
					N: tl.constexpr, K: tl.constexpr,
					BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
					BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
	pid_n = tl.program_id(0)
	pid_k = tl.program_id(1)
	pid_m = tl.program_id(2)
	k_per = K // SPLIT_K
	k_start = pid_k * k_per
	offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
	offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
	m_mask = offs_m < M
	acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
	for k0 in range(k_start, k_start + k_per, BLOCK_K):
		offs_k = k0 + tl.arange(0, BLOCK_K)
		x_t = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
					  mask=m_mask[:, None], other=0.0)
		wh = tl.load(hi_ptr + offs_n[:, None] * K + offs_k[None, :])
		wl = tl.load(lo_ptr + offs_n[:, None] * K + offs_k[None, :])
		acc += tl.dot(x_t, tl.trans(wh), out_dtype=tl.float32)
		acc += tl.dot(x_t, tl.trans(wl), out_dtype=tl.float32)
	tl.atomic_add(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
				  mask=m_mask[:, None])
_ROUTER_MID = {16: (32, 256, 16, 4, 3), 32: (32, 256, 16, 4, 3), 128: (16, 128, 8, 8, 3)}
_ROUTER_MID_M = (32, 128, 8, 4, 3)
def _router_mid(x, tokens, ne, hidden, state):
	hi, lo = state["router_hi"], state["router_lo"]
	if (hi.shape != (ne, hidden) or x.dtype != torch.bfloat16 or not x.is_contiguous()
			or tokens < 9 or tokens > 256):
		return None
	if tokens <= 128:
		BN, BK, SK, nw, ns = _ROUTER_MID[16 if tokens <= 16 else 32 if tokens <= 32 else 128]
		if ne % BN or hidden % (SK * BK):
			return None
		logits = torch.zeros((tokens, ne), dtype=torch.float32, device=x.device)
		_router_fused[(ne // BN, SK)](x, hi, lo, logits, tokens, N=ne, K=hidden,
									  BLOCK_M=max(16, triton.next_power_of_2(tokens)),
									  BLOCK_N=BN, BLOCK_K=BK, SPLIT_K=SK, num_warps=nw, num_stages=ns)
		return logits
	BN, BK, SK, nw, ns = _ROUTER_MID_M
	if ne % BN or hidden % (SK * BK):
		return None
	logits = torch.zeros((tokens, ne), dtype=torch.float32, device=x.device)
	_router_fused_m[(ne // BN, SK, triton.cdiv(tokens, 128))](x, hi, lo, logits, tokens, N=ne, K=hidden,
															BLOCK_M=128, BLOCK_N=BN, BLOCK_K=BK,
															SPLIT_K=SK, num_warps=nw, num_stages=ns)
	return logits
def _router_chain(x, tokens, ne, hidden, top_k, local, state, ls, ids, wts, lids, L0=None):
	_F2P_GO[0] = None
	hi, lo = state["router_hi"], state["router_lo"]
	if (not SW_ROUTER_CHAIN or ne != 256 or top_k != 8 or tokens < 1 or tokens > 256 or x.dtype != torch.bfloat16
			or not x.is_contiguous() or x.dim() != 2 or hi.shape != (ne, hidden) or hidden % 4096
			or ids.dtype != torch.int32 or lids.dtype != torch.int32 or wts.dtype != torch.float32):
		return None
	if 9 <= tokens <= 256:
		L = _rtk_logits(x, state, tokens, 1 if (_RT256_PDL and (tokens >= 192 or 103 <= tokens <= 128)) else 0) if L0 is None else L0
		if L is not None:
			hv = state.get("hy_vj") if _F2P_MIN_T <= tokens <= globals().get("_F2_MAX_T", 256) else None
			rt = hv.get("rtab") if isinstance(hv, dict) else None
			_nob = rt is not None and _PW_RP and 17 <= tokens <= 32 and L0 is not None and 32 in _LP_RT_T8
			if _nob:
				rt = None
			if rt is not None:
				if rt.device not in _F2P_DONE:
					_F2P_DONE[rt.device] = torch.zeros(4, dtype=torch.int32, device=rt.device)
				_F2P[0] = (rt, _F2P_DONE[rt.device])
			try:
				if _nob:
					_rtk_ext.rt_t8_nob_next()
				_lp_top8w(L0, 16 if tokens <= 16 else 32 if tokens <= 32 else 0, L, 1, L.numel(), L.stride(0),
						  state["router_bias"], ls, ids, wts, lids, tokens, ROUTER_MULT, ROUTE_EPS, local)
			finally:
				_F2P[0] = None
			_F2P_GO[0] = tokens if rt is not None else None
			return L
	return None
_FFN1 = {}
SW_F1FOLD = True
L3PF_MODE = 3
_L3PF_E = {}
_L3PF_S = {}
_L3PF_P = {}
def _f1fold_ok(local, top_k, state):
	if _vj_takes(1, local, top_k, state):
		return False
	pw = state.get("pre_expert_w_c")
	if not (SW_F1FOLD and SW_PFOLD and SW_PRE_NORM and "pre_ssq" in state and "rd_meta" in state and "rw3_pool" in state
			and local == 32 and top_k == 8 and pw is not None and pw.numel() == 4096 and _rd_ok(1, 4096, 4096, local, top_k)
			and 1 < _MW_MMIN and top_k <= RW3_RMAX):
		return False
	k = next((i for mx, i in _RD_TIERS if 1 <= mx), _RD_TIERS[-1][1])
	return k in (0, 6) and _RD_CFG[k]["BF"] == 1
def _ffn1(x_in, tokens, ne, hidden, top_k, local, state, ls, ids, wts, lids, xr=None):
	pk = (state.get("g12_pooler"))
	pw = state.get("pre_expert_w_c")
	if (not SW_FFN1 or pk is None or pw is None or tokens != 1 or ne != 256 or top_k != 8 or hidden != 8192
			or x_in.dtype != torch.bfloat16 or not x_in.is_contiguous() or pk["K"] != hidden or pk["N"] != 4096
			or pw.dtype != torch.bfloat16 or pw.numel() != 4096 or _G12_M1.get("pooler") != (8, 4)
			or state["router_pairs"].shape != (2 * ne, hidden) or ids.dtype != torch.int32
			or xr is None or xr.dtype != torch.float32 or not xr.is_contiguous() or xr.numel() != hidden):
		return None
	dev = x_in.device
	buf = _FFN1.get(dev)
	if buf is None:
		buf = _FFN1[dev] = (torch.zeros(24, dtype=torch.int32, device=dev),
							torch.zeros(1, dtype=torch.float32, device=dev), torch.zeros(2 * 16 * ne, dtype=torch.float32, device=dev))
	y = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
	xn = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
	P = buf[2]
	_L3PF_P[dev] = P
	fold = _f1fold_ok(local, top_k, state)
	_l3pf = L3PF_MODE if (L3PF_MODE in (1, 2, 3, 5, 6, 7, 8, 9) and fold and local == 32 and "rd_c13_m1" in state and "rd_s13_m1" in state) else 0
	if not _l3pf:
		return None
	if _l3pf:
		pfe = _L3PF_E.get(dev)
		if pfe is None:
			pfe = _L3PF_E[dev] = torch.zeros(18, dtype=torch.int32, device=dev)
		pfs = _L3PF_S.get(dev)
		if pfs is None:
			pfs = _L3PF_S[dev] = torch.zeros(257 * 8, dtype=torch.int64, device=dev)
		_g12_ext.ffn2pf_launch(pk["packed"], x_in, y, pk["pt"], _g12c.VDEC, 2.0 ** -pk["ks"], hidden, 8, 4, pw, xn,
							   state["pre_ssq"], RMS_EPS, state["router_pairs"], P, state["router_bias"],
							   ls, ids, wts, lids, ROUTER_MULT, ROUTE_EPS, local, buf[0], xr, pfe,
							   state["rd_c13_m1"], state["rd_s13_m1"], 132 * _RD_CFG[0]["OCC"], _l3pf, pfs)
	if fold:
		state["pfold_on"] = True
		return y
	return xn
_BND_MAX_CLUSTER = 8
B1F_TMAX = 32
B1F = True
_B1F_CFG = {16: 1632, 32: 54232}
_B1F_CFGS = (1616, 9616, 1632, 5632, 3216, 11216, 3232, 7232, 51632, 53232, 3632, 54232)
def _b1f_bufs(state):
	bf = state.get("b1f22")
	if bf is None and not torch.cuda.is_current_stream_capturing():
		dev = state["dense"]["o"].device
		bf = {"mg": torch.zeros(2 * 32 * 8 * 4, dtype=torch.float64, device=dev),
			  "ctl": torch.zeros(64, dtype=torch.int32, device=dev), "lg": torch.zeros((32, 256), dtype=torch.float32, device=dev),
			  "cnt": {c: torch.zeros(2048, dtype=torch.int32, device=dev) for c in _B1F_CFGS},
			  "tl": torch.empty(0, dtype=torch.int64, device=dev)}
		state["b1f22"] = bf
	return bf
def _b1f_ready(o, tokens, state):
	if not (B1F and 9 <= tokens <= B1F_TMAX and SW_ROUTER_CHAIN and SW_RTK and SW_BND_CLUSTER and "rt_wg" in state):
		return False
	if tokens <= 16 and not (SW_PROJ_G12 and _LP_RT_MODE.get(16) == 3 and "g12_o" in state
							 and _LP_GXT_CFG.get("o") == (4, 4, 4, 2, 16, 2)):
		return False
	if tokens > 16 and not (_LP_RT_MODE.get(32) == 3 and _okp_ok(o, state["dense"]["o"], tokens)):
		return False
	mod = state["attn_boundary"]
	if (not mod.jit_selected() or mod._post_norm_is_input_scale or mod._post_norm.has_weight
			or not mod._pre_norm.has_weight or not getattr(mod, "_use_residual_gate", True)):
		return False
	if not (o.dtype == torch.bfloat16 and o.is_contiguous() and o.data_ptr() % 16 == 0 and o.shape[1] == 1024):
		return False
	return _b1f_bufs(state) is not None
def _b1f_o(o, tokens, state, s):
	m, k = o.shape
	bf = state["b1f22"]
	mod = state["attn_boundary"]
	mod._ensure_cached_weights(torch.bfloat16)
	if tokens > 16:
		y = torch.empty((tokens, 8192), dtype=torch.bfloat16, device=o.device)
		_b1f_okp_ext.okp_mom_launch(o, state["dense"]["o"], y, s, mod._cc_alpha, mod._cc_beta, bf["mg"], bf["ctl"])
		return y, bf
	pk = state["g12_o"]
	y = torch.empty((m, pk["N"]), dtype=torch.bfloat16, device=o.device)
	_b1f_gxt_ext.gxt_mom_pdl(1 if _OPD16.get("on", 0) else 2)  # PDL twin also at d16 f: two plain launches at graph nodes 1, 2 delay the first kernel ~1.7 us
	# 2 (d16 f) = PDL + explicit 25 % carveout: gxt_mom_pd then stays out of bdx1's 228 KB TPC partners (inherited carveout, slow LDG x)
	_b1f_gxt_ext.gxt_mom_launch(pk["packed"], o, y, pk["pt"], _g12c.VDEC, 2.0 ** -pk["ks"], m, pk["N"], k, s,
							   mod._cc_alpha, mod._cc_beta, bf["mg"], bf["ctl"])
	return y, bf
def _b1f_router(b, bf, s, tokens, state):
	mod = state["attn_boundary"]
	x = torch.empty((tokens, 8192), dtype=torch.bfloat16, device=b.device)
	ns = torch.empty((tokens, 8192), dtype=torch.float32, device=b.device)
	out = bf["lg"][:tokens]
	big = tokens > 16
	cfg = _B1F_CFG[32 if big else 16] if (big or not _OPD16.get("on", 0)) else 3632
	_b1f_rtk_ext.rt_wg_form(b, s, x, ns, state["rt_wg"], out, bf["cnt"][cfg], mod._cc_alpha, mod._cc_beta,
							mod._cc_pre_weight, bf["mg"], bf["ctl"], bf["tl"], mod._post_norm.eps, mod._pre_norm.eps, cfg)
	_LP_RT_PPDL[0] = True
	return x, ns, out
_BND_CS = {32: 8}
_LNB_CPP = ('void lnb_launch(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor new_stream, at::Tensor router, at::Tensor post_w, at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps, double pre_eps, int64_t input_scale, int64_t want_router, int64_t split);\n'
			'void lnb1x_launch(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor rstd_out, at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps, double pre_eps);\n'
			'void lnb1r_launch(at::Tensor branch, at::Tensor out, at::Tensor new_stream, at::Tensor post_w, at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps, double pre_eps, at::Tensor s1, at::Tensor o1, at::Tensor a1, at::Tensor b1, at::Tensor rstd1);\nvoid lnb_cap_next(int64_t kb);')
_LNB_SPLIT = [False]
_lnb_ext = _LvExt(name='cokc_lnb_lca2_b3468017_p01630f08_p64033b83_bmLB_cvLC', cpp_sources=[_LNB_CPP], cuda_sources=[_LNB_SRC], functions=['lnb_launch', 'lnb1x_launch', 'lnb1r_launch', 'lnb_cap_next'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
def _lnb_ok(mod, stream, branch, router_dtype):
	if branch.dim() != 2 or branch.shape[1] != 8192 or branch.dtype != torch.bfloat16 or stream.dtype != torch.float32:
		return False
	if not (branch.is_contiguous() and stream.is_contiguous() and stream.shape == branch.shape):
		return False
	if not mod._use_residual_gate or mod._cc_alpha.numel() != 8192 or mod._cc_beta.numel() != 8192:
		return False
	if not mod._pre_norm.has_weight or mod._cc_pre_weight.numel() != 8192 or router_dtype not in (None, torch.float32):
		return False
	pw = bool(mod._post_norm.has_weight)
	key = (bool(mod._post_norm_is_input_scale), pw, router_dtype is not None)
	return key in ((True, True, False), (False, False, True), (False, False, False)) and (not pw or mod._cc_post_weight.numel() == 8192)
_LNB_CAP = [0]
def _lnb_run(mod, stream, branch, want_router, cap=0):
	out = torch.empty_like(branch)
	ns = torch.empty_like(stream)
	m = branch.shape[0]
	split = bool(want_router and _LNB_SPLIT[0] and 2 <= m <= 8)
	rout = (torch.empty((2 * m, 8192), dtype=torch.bfloat16, device=branch.device) if split
			else torch.empty_like(stream) if want_router else None)
	pw = mod._cc_post_weight if mod._post_norm.has_weight else mod._cc_pre_weight[:0]
	if cap:
		_lnb_ext.lnb_cap_next(cap)
	_lnb_ext.lnb_launch(branch, stream, out, ns, rout if want_router else ns, pw, mod._cc_pre_weight, mod._cc_alpha,
						mod._cc_beta, mod._post_norm.eps, mod._pre_norm.eps, int(bool(mod._post_norm_is_input_scale)),
						int(want_router), int(split))
	return out, ns, rout
def _lnb1_ok(mod, stream, branch, router_dtype):
	if branch.dim() != 2 or branch.shape[1] != 8192 or branch.dtype != torch.bfloat16 or stream.dtype != torch.float32:
		return False
	if not (branch.is_contiguous() and stream.is_contiguous() and stream.shape == branch.shape):
		return False
	if (branch.data_ptr() % 16 != 0) or (stream.data_ptr() % 16 != 0):
		return False
	if not mod._use_residual_gate or mod._cc_alpha.numel() != 8192 or mod._cc_beta.numel() != 8192:
		return False
	if not mod._pre_norm.has_weight or mod._cc_pre_weight.numel() != 8192 or router_dtype not in (None, torch.float32):
		return False
	pw = bool(mod._post_norm.has_weight)
	if bool(mod._post_norm_is_input_scale) and not pw:
		return False
	return not pw or mod._cc_post_weight.numel() == 8192
A2 = True
class _A2NS:
	__slots__ = ("s", "o", "rstd", "a", "b")
	def __init__(self, s, o, rstd, a, b):
		self.s, self.o, self.rstd, self.a, self.b = s, o, rstd, a, b
def _a2_b1_ok(mod, stream, branch, router_dtype):
	return (A2 and router_dtype is None and not mod._post_norm_is_input_scale and not mod._post_norm.has_weight
			and stream.dtype == torch.float32 and branch.dtype == torch.bfloat16)
def _a2_b2_ok(mod):
	return (mod is not None and mod.jit_selected() and bool(mod._post_norm_is_input_scale) and bool(mod._post_norm.has_weight)
			and mod._pre_norm.has_weight and getattr(mod, "_use_residual_gate", False))
def _lnb1x_run(mod, stream, branch):
	out = torch.empty_like(branch)
	rstd = torch.empty((branch.shape[0],), dtype=torch.float32, device=branch.device)
	_lnb_ext.lnb1x_launch(branch, stream, out, rstd, mod._cc_pre_weight, mod._cc_alpha, mod._cc_beta,
						  mod._post_norm.eps, mod._pre_norm.eps)
	return out, _A2NS(stream, branch, rstd, mod._cc_alpha, mod._cc_beta), None
def _lnb1r_run(mod, h, branch):
	mod._ensure_cached_weights(torch.bfloat16)
	assert (branch.dim() == 2 and tuple(branch.shape) == tuple(h.s.shape) and branch.dtype == torch.bfloat16 and branch.is_contiguous()
			and branch.data_ptr() % 16 == 0 and _a2_b2_ok(mod)), "a2: boundary 2 cannot take the recompute"
	out = torch.empty_like(branch)
	ns = torch.empty_like(h.s)
	_lnb_ext.lnb1r_launch(branch, out, ns, mod._cc_post_weight, mod._cc_pre_weight, mod._cc_alpha, mod._cc_beta,
						  mod._post_norm.eps, mod._pre_norm.eps, h.s, h.o, h.a, h.b, h.rstd)
	return out, ns, None
def _boundary(mod, stream, branch, branch_dtype=torch.bfloat16, router_dtype=None, a2=None):
	_cap = _LNB_CAP[0]
	_LNB_CAP[0] = 0
	if isinstance(stream, _A2NS):
		return _lnb1r_run(mod, stream, branch)
	m, H = branch.shape
	if (router_dtype not in (None, torch.float32) or branch_dtype != torch.bfloat16
			or not mod.jit_selected()
			or not mod._triton_supported(stream, branch, branch_dtype, router_dtype, None)):
		return mod(stream, branch, branch_dtype=branch_dtype, router_dtype=router_dtype)
	if SW_BND_CLUSTER and m >= 192:
		mod._ensure_cached_weights(branch_dtype)
		if _lnb1_ok(mod, stream, branch, router_dtype):
			if a2 is not None and _a2_b1_ok(mod, stream, branch, router_dtype) and _a2_b2_ok(a2):
				return _lnb1x_run(mod, stream, branch)
	cs = (_BND_CS.get(m) or min(_sgl_bnd_cluster(m), _BND_MAX_CLUSTER))
	while cs > 1 and _sgl_bnd_threads(H, cs) is None:
		cs //= 2
	if cs <= 1:
		return mod(stream, branch, branch_dtype=branch_dtype, router_dtype=router_dtype)
	mod._ensure_cached_weights(branch_dtype)
	if cs == 8 and _lnb_ok(mod, stream, branch, router_dtype):
		return _lnb_run(mod, stream, branch, router_dtype is not None, cap=_cap)
	out, new_stream, rout = _sgl_bnd_kernel(
		branch, stream, mod._post_norm.eps, mod._pre_norm.eps,
		post_norm_is_input_scale=mod._post_norm_is_input_scale,
		post_weight=mod._cc_post_weight if mod._post_norm.has_weight else None,
		pre_weight=mod._cc_pre_weight if mod._pre_norm.has_weight else None,
		alpha=mod._cc_alpha if mod._use_residual_gate else None,
		beta=mod._cc_beta if mod._use_residual_gate else None,
		want_router=router_dtype is not None, pre_norm_bf16=False, cluster_size=cs)
	return out, new_stream, rout
def _router_chain32(xr, tokens, ne, hidden, top_k, local, state, ls, ids, wts, lids, L0=None):
	hi, lo = state["router_hi"], state["router_lo"]
	if (xr is not None and xr.dtype == torch.bfloat16 and xr.dim() == 2 and 2 <= tokens <= 8 and ne == 256
			and top_k == 8 and tuple(xr.shape) == (2 * tokens, hidden)):
		L = _rtk_logits(xr, state, 2 * tokens) if L0 is None else L0
		assert L is not None, "rtm: rt_wg route"
		_lp_top8w(L0, 8, L, 2, tokens * ne, ne, state["router_bias"], ls, ids, wts, lids, tokens,
				  ROUTER_MULT, ROUTE_EPS, local)
		return L
	if (not SW_M3 or xr is None or ne != 256 or top_k != 8 or not 1 <= tokens <= 8 or xr.dtype != torch.float32
			or not xr.is_contiguous() or tuple(xr.shape) != (tokens, hidden) or hi.shape != (ne, hidden)
			or hidden % 4096 or state["router_pairs"].shape != (2 * ne, hidden) or ids.dtype != torch.int32
			or lids.dtype != torch.int32 or wts.dtype != torch.float32):
		return None
	return None
_PJ_CPP = 'void pj_pdl_next();\nvoid pj_fold_next(torch::Tensor w, torch::Tensor ssq);\nint64_t pj_fold_used();\nvoid pj_launch(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, torch::Tensor erk, torch::Tensor ew, torch::Tensor eoff, double wscale, int64_t cfg_id);\n'
_pj_ext = _LvExt(
	name="cokc_pj_xrfw_ebfbd10b_p01630f08_b0_h4K1",
	cpp_sources=[_PJ_CPP],
	cuda_sources=[_PJ_SRC],
	functions=["pj_launch", "pj_pdl_next", "pj_fold_next", "pj_fold_used"],
	extra_cuda_cflags=["-O3", "-Xptxas", "--register-usage-level=8", "-gencode=arch=compute_90a,code=sm_90a"],
	verbose=False,
)
_PJ_CFGS = [(16, 64, 1, 1, 32, 1, 0, 0), (16, 64, 4, 2, 1, 0, 1, 0), (16, 64, 2, 3, 1, 0, 1, 0), (16, 64, 4, 1, 1, 0, 1, 0), (32, 64, 2, 2, 1, 0, 1, 0), (32, 64, 2, 3, 1, 0, 1, 0), (32, 64, 2, 1, 16, 1, 0, 0), (32, 64, 2, 1, 1, 0, 1, 0), (128, 64, 2, 2, 1, 0, 0, 1), (128, 64, 2, 3, 1, 0, 0, 1), (128, 64, 2, 1, 32, 1, 0, 0), (64, 64, 2, 1, 8, 2, 0, 0)]
_PJ_CNT = 4096
_PJ_MAX_CTAS = 132
def _pj_bucket(m):
	return (1 if m == 1 else 8 if 2 <= m <= 8 else 16 if 9 <= m <= 16 else 32 if 17 <= m <= 32
			else 64 if 33 <= m <= 64 else 128 if 65 <= m <= 128 else 256 if 129 <= m <= 256 else None)
def _pj_swz(bn, device):
	return torch.arange(8, device=device).view(1, 8) ^ (torch.arange(bn, device=device).view(bn, 1) & 7)
def _pj_pack(w, bn):
	N, K = w.shape
	if N % bn or K % 64 or w.dtype != torch.bfloat16:
		return None
	nt, nk = N // bn, K // 64
	idx = _pj_swz(bn, w.device).view(1, 1, bn, 8, 1).expand(nt, nk, bn, 8, 8)
	pk = torch.gather(w.contiguous().view(nt, bn, nk, 8, 8).permute(0, 2, 1, 3, 4), 3, idx).contiguous()
	back = torch.gather(pk, 3, idx).permute(0, 2, 1, 3, 4).reshape(N, K)
	return pk if torch.equal(back, w) else None
def _pj12_pack(w, bn):
	N, K = w.shape
	if N % bn or K % 64 or w.dtype != torch.bfloat16:
		return None
	enc = _g12c.encode(w, natural=True)
	if not torch.equal(_g12c.decode_ref(enc), w):
		return None
	pk = enc["packed"].view(N // bn, bn // 16, K // 64, 3, 32, 4).permute(0, 2, 1, 3, 4, 5).contiguous()
	return pk, enc
def _pj12_escapes(enc, bn, s, kps):
	N, K = enc["N"], enc["K"]
	rc, wv = enc["esc_rc"], enc["esc_w"]
	dev = enc["packed"].device
	nstg = (K // 64) // kps
	sb = torch.tensor([nstg * i // s for i in range(s + 1)], device=dev)
	rb = rc[:, 0] // bn
	ksi = torch.searchsorted(sb, (rc[:, 1] // 64) // kps, right=True) - 1
	key = rb * s + ksi
	order = torch.argsort(key * K + rc[:, 1])
	rk = (((rc[:, 0] - rb * bn) << 16) | rc[:, 1])[order].to(torch.int32).contiguous()
	ew = wv[order].float().contiguous()
	cnt = torch.bincount(key, minlength=(N // bn) * s)
	off = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), torch.cumsum(cnt, 0)]).to(torch.int32)
	return rk, ew, off.contiguous(), int(cnt.max()) if len(cnt) else 0
def _pj12_maxe(bt):
	return 64 if bt <= 32 else 48 if bt <= 64 else 32
_PJ_USE = {('pooler', 16): 1, ('qkv_gate', 16): 2, ('unpooler', 16): 3}
_PJ_PACKS = [('pooler', 64), ('qkv_gate', 64)]
_PJ_PACKS12 = [('pooler', 64, [1, 4]), ('qkv_gate', 64, [2, 5]), ('unpooler', 64, [3, 7])]
_PJ_WSN = 64
SW_M128W = True
_M128W_CPP = 'void m128w_pdl_next();\nvoid m128w_launch(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, torch::Tensor meta, double wscale, int64_t cfg_id);\n'
_m128w_ext = _LvExt(name="cokc_m128w_xrfw_34770aef_p01630f08_b0_f3km_y1F1_cvLCQ", cpp_sources=[_M128W_CPP], cuda_sources=[_M128W_SRC], functions=["m128w_pdl_next", "m128w_launch"],
						 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
_M128W_CFGS = [(128, 128, 1, 1, 4, 5, 1, 1, 0, 3), (128, 128, 1, 1, 7, 5, 1, 1, 0, 3), (128, 128, 1, 1, 2, 5, 1, 1, 0, 3), (128, 128, 1, 1, 4, 5, 1, 2, 0, 3), (128, 128, 1, 1, 7, 5, 1, 2, 0, 3), (128, 128, 1, 1, 2, 5, 1, 2, 0, 3), (128, 128, 1, 1, 4, 9, 1, 2, 0, 1), (128, 128, 1, 1, 7, 9, 1, 2, 0, 1), (128, 128, 1, 1, 2, 9, 1, 2, 0, 1), (32, 128, 1, 1, 7, 9, 1, 2, 0, 1), (32, 128, 2, 1, 4, 9, 1, 2, 0, 1), (32, 128, 2, 1, 2, 9, 1, 2, 0, 1)]
_M128W_ROUTES = {'pooler': ((17, 32, 10), (65, 128, 6)), 'qkv_gate': ((17, 32, 9), (65, 128, 7)), 'unpooler': ((17, 32, 11), (65, 128, 8))}
_M128W_CNT = 4096
_M128W_MAX_CTAS = 132
_M128W_META_WORDS = 256
_M128W_MAXE_OWN = 64
def _m128w_meta5(enc, bn, s, kps):
	N, K = enc["N"], enc["K"]
	rc, wv = enc["esc_rc"], enc["esc_w"]
	dev = enc["packed"].device
	nrb, nstg = N // bn, (K // 64) // kps
	blocks = torch.zeros((nrb * s, _M128W_META_WORDS), dtype=torch.int32, device=dev)
	if len(rc) == 0:
		return blocks, 0
	r_all, k_all = rc[:, 0].long(), rc[:, 1].long()
	wbits = wv.float().contiguous().view(torch.int32)
	rb_all = r_all // bn
	sbk = torch.tensor([nstg * i // s for i in range(s + 1)], device=dev)
	ksi = torch.searchsorted(sbk, (k_all // 64) // kps, right=True) - 1
	key = rb_all * s + ksi
	order = torch.argsort((key * K + k_all) * bn + (r_all - rb_all * bn))
	r_s, k_s, w_s, key_s = r_all[order] - rb_all[order] * bn, k_all[order], wbits[order], key[order]
	cnt = torch.bincount(key_s, minlength=nrb * s)
	start = torch.cumsum(cnt, 0) - cnt
	worst = int(cnt.max())
	if worst > _M128W_MAXE_OWN:
		return blocks, worst
	pos = torch.arange(len(order), device=dev) - start[key_s]
	blocks[key_s, 2 * pos] = ((r_s << 16) | k_s).to(torch.int32)
	blocks[key_s, 2 * pos + 1] = w_s
	stg_local = (k_s // 64) // kps - sbk[ksi[order]]
	kts_max = max(nstg * (i + 1) // s - nstg * i // s for i in range(s))
	assert kts_max <= 64
	sc = torch.zeros((nrb * s, kts_max), dtype=torch.long, device=dev)
	sc.index_put_((key_s, stg_local), torch.ones_like(key_s), accumulate=True)
	soff = torch.cat([torch.zeros((nrb * s, 1), dtype=torch.long, device=dev), torch.cumsum(sc, 1)], 1)
	blocks[:, 128:128 + kts_max + 1] = soff.to(torch.int32)
	bitw = 1 << torch.arange(kts_max, device=dev, dtype=torch.long)
	mask = ((sc > 0).long() * bitw).sum(1)
	lo, hi = mask & 0xFFFFFFFF, (mask >> 32) & 0xFFFFFFFF
	blocks[:, 224] = torch.where(lo >= (1 << 31), lo - (1 << 32), lo).to(torch.int32)
	blocks[:, 225] = torch.where(hi >= (1 << 31), hi - (1 << 32), hi).to(torch.int32)
	blocks[:, 226] = cnt.to(torch.int32)
	return blocks.contiguous(), worst
def _g13_gather(N, K, dev):
	NT, NC = N // 16, K // 64
	ar = lambda n: torch.arange(n, device=dev, dtype=torch.long)
	rt, c, l, j = ar(NT).view(NT, 1, 1, 1, 1), ar(NC).view(1, NC, 1, 1, 1), ar(32).view(1, 1, 32, 1, 1), ar(4).view(1, 1, 1, 4, 1)
	row = 16 * rt + (l >> 2) + torch.tensor((0, 0, 8, 8, 0, 0, 8, 8), device=dev).view(1, 1, 1, 1, 8)
	k = 64 * c + 16 * j + 2 * (l & 3) + torch.tensor((0, 1, 0, 1, 8, 9, 8, 9), device=dev).view(1, 1, 1, 1, 8)
	return row * K + k
def _g13_u16(w):
	return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
def _g13_i32(v):
	v = v & 0xFFFFFFFF
	return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def _g13_encode(w):
	N, K = w.shape
	dev = w.device
	u = _g13_u16(w)
	e = (u >> 7) & 0xFF
	h = torch.bincount(e.flatten(), minlength=256).cpu().long()
	h[0] = 0
	h[255] = 0
	cs = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(h, 0)])
	elo = int(torch.argmax(cs[33:256] - cs[1:224])) + 1
	ks = 96 - elo
	inwin = (e >= elo) & (e <= elo + 31)
	us = (u & 0x807F) | (((e + ks) & 0xFF) << 7)
	low = torch.where(inwin, us & 0xFF, torch.zeros_like(us))
	s = torch.where(inwin, (us >> 15) & 1, torch.zeros_like(us))
	hh = torch.where(inwin, ((us >> 8) & 0x7F) - 48, torch.zeros_like(us))
	if int(hh.min()) < 0 or int(hh.max()) > 15:
		return None
	G = _g13_gather(N, K, dev)
	lg, sg, hg = low.flatten().long()[G], s.flatten().long()[G], hh.flatten().long()[G]
	h3, hl = hg >> 3, hg & 7
	LA = lg[..., 0] | lg[..., 1] << 8 | lg[..., 2] << 16 | lg[..., 3] << 24
	LB = lg[..., 4] | lg[..., 5] << 8 | lg[..., 6] << 16 | lg[..., 7] << 24
	X = torch.zeros_like(LA)
	for i in range(4):
		X = X | (sg[..., i] << 7 | hl[..., 4 + ((i + 1) & 3)] << 4 | sg[..., 4 + i] << 3 | hl[..., i]) << (8 * i)
	E = torch.zeros_like(LA[..., 0])
	for j in range(4):
		for b in range(4):
			E = E | (h3[..., j, b] << (8 * b + 2 * j)) | (h3[..., j, 4 + b] << (8 * b + 2 * j + 1))
	p0 = torch.stack([LA[..., 0], LB[..., 0], LA[..., 1], LB[..., 1]], -1)
	p1 = torch.stack([LA[..., 2], LB[..., 2], LA[..., 3], LB[..., 3]], -1)
	packed = _g13_i32(torch.stack([p0, p1, X], dim=2))
	esc = (~inwin).nonzero()
	wv = w[esc[:, 0], esc[:, 1]].float() * (2.0 ** ks)
	return dict(packed=packed.contiguous(), eplane=_g13_i32(E).contiguous(), ks=ks, N=N, K=K, esc_rc=esc, esc_w=wv)
def _g13_decode_ref(enc):
	N, K, ks = enc["N"], enc["K"], enc["ks"]
	P = enc["packed"].long() & 0xFFFFFFFF
	L = torch.cat([P[:, :, 0], P[:, :, 1]], -1)
	X = P[:, :, 2]
	E = enc["eplane"].long() & 0xFFFFFFFF
	LA, LB = L[..., 0::2], L[..., 1::2]
	M3 = 0x08080808
	sh = lambda v, n: ((v << n) if n >= 0 else (v >> -n)) & 0xFFFFFFFF
	vals = []
	for j in range(4):
		x = X[..., j]
		xr = ((x << 4) | (x >> 28)) & 0xFFFFFFFF
		ea, eb = sh(E, 3 - 2 * j), sh(E, 2 - 2 * j)
		ha = (((x & ~M3 & 0xFFFFFFFF) | (ea & M3)) & 0x8F8F8F8F) | 0x30303030
		hb = (((xr & ~M3 & 0xFFFFFFFF) | (eb & M3)) & 0x8F8F8F8F) | 0x30303030
		v = [((ha >> (8 * b)) & 0xFF) << 8 | ((LA[..., j] >> (8 * b)) & 0xFF) for b in range(4)]
		v += [((hb >> (8 * b)) & 0xFF) << 8 | ((LB[..., j] >> (8 * b)) & 0xFF) for b in range(4)]
		vals.append(torch.stack(v, -1))
	dec = torch.stack(vals, 3).flatten()
	idx = _g13_gather(N, K, P.device).flatten()
	ee = (dec >> 7) & 0xFF
	orig = (dec & 0x807F) | (((ee - ks) & 0xFF) << 7)
	out = torch.empty(N * K, dtype=torch.long, device=dec.device)
	out[idx] = orig
	out = out.view(N, K)
	rc = enc["esc_rc"]
	if len(rc):
		out[rc[:, 0], rc[:, 1]] = _g13_u16((enc["esc_w"] * (2.0 ** -ks)).to(torch.bfloat16)).long()
	return torch.where(out >= 32768, out - 65536, out).to(torch.int16).view(torch.bfloat16)
def _pj13_pack(w, bn):
	N, K = w.shape
	if N % bn or K % 64 or w.dtype != torch.bfloat16:
		return None
	enc = _g13_encode(w)
	if enc is None or not torch.equal(_g13_decode_ref(enc), w):
		return None
	NT, NC = N // 16, K // 64
	slab = torch.cat([enc["packed"].view(NT, NC, 384), enc["eplane"].view(NT, NC, 32)], -1)
	pk = slab.view(N // bn, bn // 16, NC, 416).permute(0, 2, 1, 3).contiguous()
	return pk, enc
def _m128w_prepare(state):
	dense = state.get("dense", {})
	dev = dense["pooler"].device if "pooler" in dense else torch.device("cuda")
	if torch.cuda.get_device_properties(dev).multi_processor_count < _M128W_MAX_CTAS:
		return
	wsn = 64
	_pack_cache = {}
	for layer, specs in _M128W_ROUTES.items():
		for (mlo, mhi, cid) in specs:
			bt, bn, kps, ck, sk, em, xm, xb, il, wf = _M128W_CFGS[cid]
			s = ck * sk
			w = dense.get(layer)
			if w is None or w.dtype != torch.bfloat16 or w.shape[0] % (bn * xm) or w.shape[1] % (64 * kps) or em == 8:
				continue
			pkey = (layer, bn, wf)
			if pkey not in _pack_cache:
				_pack_cache[pkey] = _pj13_pack(w, bn) if wf == 3 else _pj12_pack(w, bn)
			r = _pack_cache[pkey]
			if r is None:
				continue
			pk, enc = r
			meta, worst_own = _m128w_meta5(enc, bn, s, kps)
			if worst_own > _M128W_MAXE_OWN:
				continue
			state["m128w_w_%s" % layer] = pk
			state["m128w_e_%d_%s" % (cid, layer)] = (meta, 2.0 ** -enc["ks"])
			jq = (bt // 8 + s - 1) // s
			tiles = (w.shape[0] // bn) * ((mhi + bt - 1) // bt)
			wsn = max(wsn, tiles * (s * s * jq * 1024 + s * 256 * (jq * 8) * 2 // 4))
	state["m128w_ws"] = torch.full((wsn,), -1, dtype=torch.int32, device=dev).view(torch.float32)
	state["m128w_cnt"] = torch.zeros(len(_M128W_CFGS) * _M128W_CNT, dtype=torch.int32, device=dev)
	pkn = max([1] + [(dense[nm_].shape[0] // r_[2]) * 2 * 8 * r_[3] * 16 * r_[2] for nm_, r_ in _PK_ROUTES.items()
					 if nm_ in dense and r_[3] > 1])
	state["pk_ws"] = torch.empty(pkn, dtype=torch.float32, device=dev)
	state["pk_cnt"] = torch.zeros(_PK_CNT, dtype=torch.int32, device=dev)
def _m128w_mm(x, name, state, w):
	specs = _M128W_ROUTES.get(name)
	if not SW_M128W or specs is None or "m128w_ws" not in state:
		return None
	m, k = x.shape
	n = w.shape[0]
	cid = next((c_ for lo_, hi_, c_ in specs if lo_ <= m <= hi_), None)
	if cid is None:
		return None
	bt, bn, kps, ck, sk, em, xm, xb, il, wf = _M128W_CFGS[cid]
	wp = state.get("m128w_w_%s" % name)
	esc = state.get("m128w_e_%d_%s" % (cid, name))
	if (wp is None or esc is None or not x.is_contiguous() or x.dtype != torch.bfloat16 or x.data_ptr() % 16
			or n % (bn * xm) or n != wp.shape[0] * bn or k != wp.shape[1] * 64 or ((k // 64) // kps) < ck * sk
			or (n // bn) * ((m + bt - 1) // bt) * ck * sk > _M128W_MAX_CTAS):
		return None
	out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
	meta, wsc = esc
	if (name == "unpooler" and _PJ_PDL_UNP and m <= 128) or (name == "pooler" and _LP_RT_PPDL[0]):
		_m128w_ext.m128w_pdl_next()
	_LNB_CAP[0] = 60 if (name == "unpooler" and bt == 32 and sk == 2) else 0
	_m128w_ext.m128w_launch(x, wp, out, state["m128w_ws"], state["m128w_cnt"][cid * _M128W_CNT:(cid + 1) * _M128W_CNT],
							meta, wsc, cid)
	return out
_PK_CPP = 'void pk_launch(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t bn, int64_t s);'
_pk_ext = _LvExt(name='cokc_pk_lv_d23bb7_p01630f08_kOTMQk_b0', cpp_sources=[_PK_CPP], cuda_sources=[_PK_SRC], functions=['pk_launch'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
_PK_ROUTES = {'pooler': (241, 256, 128, 2, 0)}
_PK_CNT = 256
def _pk_mm(x, name, state, w):
	r = _PK_ROUTES.get(name)
	if r is None or 'pk_ws' not in state:
		return None
	m, k = x.shape
	n = w.shape[0]
	mlo, mhi, bn, s, co = r
	nt = (n // bn) * 2
	if not (mlo <= m <= mhi and w.dtype == torch.bfloat16 and w.is_contiguous() and w.data_ptr() % 16 == 0
			and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0 and w.shape[1] == k
			and n % bn == 0 and k % 64 == 0 and k // 64 >= s and nt * s <= 132 and co + nt <= state['pk_cnt'].numel()
			and (s == 1 or nt * 8 * s * 16 * bn <= state['pk_ws'].numel())):
		return None
	out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
	_pk_ext.pk_launch(x, w, out, state['pk_ws'], state['pk_cnt'][co:], bn, s)
	return out
_LT_CPP = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <vector>

#define LTC(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, "cublasLt failed: ", #x)

static cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) LTC(cublasLtCreate(&h));
  return h;
}

struct LtDesc { cublasLtMatmulDesc_t op = nullptr; cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr; };

// layout bit 0: row-order descriptors (A = x [m][k], B = W); bit 1: W given transposed (Wt [k][n], no transpose op)
static LtDesc& lt_desc(int m, int n, int k, int layout) {
  static std::map<std::tuple<int, int, int, int>, LtDesc> cache;
  auto key = std::make_tuple(m, n, k, layout);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  LtDesc d;
  LTC(cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const bool row = layout & 1, tw = layout & 2;
  cublasOperation_t ta, tb;
  if (row) {
    ta = CUBLAS_OP_N;
    tb = tw ? CUBLAS_OP_N : CUBLAS_OP_T;
    LTC(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, m, k, k));
    LTC(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, tw ? k : n, tw ? n : k, tw ? n : k));
    LTC(cublasLtMatrixLayoutCreate(&d.d, CUDA_R_16BF, m, n, n));
    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    for (auto l : {d.a, d.b, d.d}) LTC(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o)));
  } else {
    ta = tw ? CUBLAS_OP_N : CUBLAS_OP_T;
    tb = CUBLAS_OP_N;
    LTC(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, tw ? n : k, tw ? k : n, tw ? n : k));
    LTC(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k));
    LTC(cublasLtMatrixLayoutCreate(&d.d, CUDA_R_16BF, n, m, n));
  }
  LTC(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LTC(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  return cache.emplace(key, d).first->second;
}

// cfg = {algo id, tile, split-K, reduction, swizzle, custom option, stages, inner shape, cluster shape}
static bool lt_algo(const std::vector<int64_t>& c, cublasLtMatmulAlgo_t* a) {
  if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             CUDA_R_16BF, (int)c[0], a) != CUBLAS_STATUS_SUCCESS)
    return false;
  for (int i = 1; i < 9; i++) {
    auto at = (cublasLtMatmulAlgoConfigAttributes_t)i;
    cublasStatus_t s;
    if (i >= 7) { uint16_t v = (uint16_t)c[i]; s = cublasLtMatmulAlgoConfigSetAttribute(a, at, &v, sizeof(v)); }
    else { uint32_t v = (uint32_t)c[i]; s = cublasLtMatmulAlgoConfigSetAttribute(a, at, &v, sizeof(v)); }
    if (s != CUBLAS_STATUS_SUCCESS) return false;
  }
  return true;
}

int64_t lt_version() { return (int64_t)cublasLtGetVersion(); }

int64_t lt_check(int64_t m, int64_t n, int64_t k, int64_t layout, std::vector<int64_t> cfg) {
  auto& d = lt_desc((int)m, (int)n, (int)k, (int)layout);
  cublasLtMatmulAlgo_t a;
  if (!lt_algo(cfg, &a)) return -1;
  cublasLtMatmulHeuristicResult_t res = {};
  if (cublasLtMatmulAlgoCheck(lt_handle(), d.op, d.a, d.b, d.d, d.d, &a, &res) != CUBLAS_STATUS_SUCCESS) return -1;
  if (res.state != CUBLAS_STATUS_SUCCESS) return -1;
  return (int64_t)res.workspaceSize;
}

void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t layout, std::vector<int64_t> cfg, torch::Tensor ws) {
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  auto& d = lt_desc(m, n, k, (int)layout);
  cublasLtMatmulAlgo_t a;
  TORCH_CHECK(lt_algo(cfg, &a), "lt: config");
  const float alpha = 1.f, beta = 0.f;
  const void* A = (layout & 1) ? x.data_ptr() : w.data_ptr();
  const void* B = (layout & 1) ? w.data_ptr() : x.data_ptr();
  LTC(cublasLtMatmul(lt_handle(), d.op, &alpha, A, d.a, B, d.b, &beta, out.data_ptr(), d.d, out.data_ptr(), d.d, &a,
                     ws.data_ptr(), (size_t)ws.numel(), at::cuda::getCurrentCUDAStream()));
}
'''
_lt_ext = _LvExt(name="cokc_lv_lt256_v1", cpp_sources=[_LT_CPP], functions=["lt_version", "lt_check", "lt_run"],
				 with_cuda=True, extra_cflags=["-O3"], extra_ldflags=["-lcublasLt"], verbose=False)
_LT_VERSION = 130101
_LT_ROUTES = {("unpooler", 256): (3, (66, 20, 1, 0, 0, 4, 35, 0, 2)), ("qkv_gate", 256): (0, (66, 124, 1, 0, 0, 0, 35, 0, 2))}
def _lv_lt_prepare(state):
	routes, need = {}, 1 << 20
	try:
		if _lt_ext.lt_version() == _LT_VERSION:
			for (name, t), (lay, cfg) in _LT_ROUTES.items():
				w = state["dense"].get(name)
				if w is None or w.dtype != torch.bfloat16 or w.dim() != 2 or not w.is_cuda:
					continue
				n, k = int(w.shape[0]), int(w.shape[1])
				ws = _lt_ext.lt_check(t, n, k, lay, list(cfg))
				if ws < 0:
					continue
				routes[(name, t)] = (lay, list(cfg), w.t().contiguous() if lay & 2 else w.contiguous(), n, k)
				need = max(need, ws)
	except Exception:
		routes = {}
	if routes:
		state["lv_lt"] = {"routes": routes, "ws": torch.empty(need, dtype=torch.uint8, device="cuda")}
		torch.cuda.synchronize()
def _lv_lt_mm(x, name, state):
	lt = state.get("lv_lt")
	if lt is None:
		return None
	r = lt["routes"].get((name, x.shape[0]))
	if (r is None or x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != r[4] or not x.is_contiguous()
			or x.data_ptr() % 16):
		return None
	out = torch.empty((x.shape[0], r[3]), dtype=torch.bfloat16, device=x.device)
	_lt_ext.lt_run(x, r[2], out, r[0], r[1], lt["ws"])
	return out
def _pj_or_gemm(x, name, state, w):
	_lto = _lv_lt_mm(x, name, state)
	if _lto is not None:
		return _lto
	m, k = x.shape
	if name in _M128W_ROUTES:
		_mwo = _m128w_mm(x, name, state, w)
		if _mwo is not None:
			return _mwo
	cid = (_PJ_USE.get((name, _pj_bucket(m))))
	if cid is not None and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0:
		bt, bn, kps, ck, sk, epi, wf = _PJ_CFGS[cid][:7]
		esc = state.get("pj12e_%d_%s" % (cid, name)) if wf == 1 else None
		wp = state.get("pj%d_%s" % (bn, name)) if wf == 0 else (state.get("pj12_%d_%s" % (bn, name)) if esc else None)
		n = w.shape[0]
		ctas = (n // bn) * ((m + bt - 1) // bt) * ck * sk
		if (wp is not None and "pj_ws" in state and n % bn == 0 and n <= wp.shape[0] * bn
				and k == wp.shape[1] * 64 and (k // 64 // kps) >= ck * sk and (sk == 1 or ctas <= _PJ_MAX_CTAS)):
			out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
			if esc is not None:
				erk, ew, eoff, wsc = esc
			else:
				erk, ew, eoff, wsc = state["pj_dummy_i"], state["pj_dummy_f"], state["pj_dummy_i"], 1.0
			if (name == "unpooler" and _PJ_PDL_UNP) or (name == "pooler" and _LP_RT_PPDL[0]):
				_pj_ext.pj_pdl_next()
			_pj_ext.pj_launch(x, wp, out, state["pj_ws"], state["pj_cnt"][cid * _PJ_CNT:(cid + 1) * _PJ_CNT],
							  erk, ew, eoff, wsc, cid)
			return out
	_pko = _pk_mm(x, name, state, w)
	if _pko is not None:
		return _pko
	return _gemm(x, w)
_RTK_CPP = ("void rt_wg(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor cnt, int64_t cfg_id);\n"
			"void rt_t8w(torch::Tensor P, int64_t S, int64_t ss, int64_t st_, torch::Tensor bias, torch::Tensor ls, "
			"torch::Tensor ids, torch::Tensor wts, torch::Tensor lids, int64_t T, double mult, double eps, int64_t local, "
			"int64_t nw, int64_t pdl);\n"
			"void rt_f2_set(torch::Tensor rtab, torch::Tensor done);\nvoid rt_t8_nob_next();\n")
_rtk_ext = _LvExt(
	name="cokc_rtk_RP009403b729_p01630f08_p64033b83_b0_rz_g1t3_r3b",
	cpp_sources=[_RTK_CPP],
	cuda_sources=[_RTK_SRC],
	functions=["rt_wg", "rt_t8w", "rt_f2_set", "rt_t8_nob_next"],
	extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
	verbose=False,
)
_RTK_WG = {16: (1, 16, 32), 32: (2, 32, 16), 128: (3, 64, 16), 256: (4, 64, 8)}
_RTK_CNT = 2048
_PJ_PDL_UNP = True
_RTK_MAX_CTAS = 132
def _rt_pack_wg(hi, lo):
	n, k = hi.shape
	if n != 256 or k != 8192:
		return None
	sw = (torch.arange(8, device=hi.device).view(1, 8) ^ (torch.arange(64, device=hi.device).view(64, 1) & 7))
	idx = sw.view(1, 1, 1, 64, 8, 1).expand(4, 128, 2, 64, 8, 8)
	src = torch.stack([hi, lo], 0).view(2, 4, 64, 128, 8, 8).permute(1, 3, 0, 2, 4, 5)
	pk = torch.gather(src, 4, idx).contiguous()
	back = torch.gather(pk, 4, idx).permute(2, 0, 3, 1, 4, 5).reshape(2, 256, 8192)
	return pk if (torch.equal(back[0], hi) and torch.equal(back[1], lo)) else None
_RT256_PDL = True
def _rtk_logits(x, state, m, pdl=0):
	pk = state.get("rt_wg")
	if (pk is None or not SW_RTK or x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[0] != m
			or x.shape[1] != 8192 or not x.is_contiguous() or x.data_ptr() % 16):
		return None
	edges = sorted(_RTK_WG)
	for i, edge in enumerate(edges):
		if (edges[i - 1] if i else 1) < m <= edge:
			cid, t, s = _RTK_WG[edge]
			if 4 * ((m + t - 1) // t) * s > _RTK_MAX_CTAS:
				return None
			out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
			_rtk_ext.rt_wg(x, pk, out, state["rt_cnt"][cid * _RTK_CNT:(cid + 1) * _RTK_CNT],
						   cid + (8 * pdl if (cid <= 4) else 0))
			return out
	return None
def _prepare_pre_m128w(weights):
	device = weights["qkv_gate"].device
	router = weights["router"]
	hi = router.to(torch.bfloat16)
	lo = (router - hi.float()).to(torch.bfloat16)
	pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
	next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
	post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
					  post_norm_gain_center_type="one", residual_id=1)
	post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
					 is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
	post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
						is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
	state = {
		"dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
		"router": router.contiguous(),
		"router_hi": hi.contiguous(),
		"router_lo": lo.contiguous(),
		"router_hi_t": hi.t().contiguous(),
		"router_lo_t": lo.t().contiguous(),
		"router_bias": weights["router_bias"].float().contiguous(),
		"unpool_slice": weights["unpooler"][:UNPOOL_SLICE].contiguous(),
		"o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
		"attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
		"ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
		"pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
		"pre_expert_w_c": (weights["pre_expert_norm"] + 1.0).contiguous(),
		"post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
		"bank": _marlin_bank(weights),
		"side_stream": torch.cuda.Stream(device),
		"moe_hot_stream": torch.cuda.Stream(device),
		"moe_cold_stream": torch.cuda.Stream(device),
		"rope_cache": {},
		"ffn_buf": {},
		"_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
	}
	pairs = torch.empty((hi.shape[0] * 2, hi.shape[1]), dtype=torch.bfloat16, device=device)
	pairs[0::2] = state["router_hi"]
	pairs[1::2] = state["router_lo"]
	state["router_pairs"] = pairs.contiguous()
	if (weights["w13"].shape[-1] == 2048 and weights["w2"].shape[-1] == 2048
			and weights["w13"].shape[1] == 8192 and weights["w2"].shape[1] == 4096
			and weights["w13"].shape[0] == 32):
		state.update(rd_prepare(dict(weights, post_norm_w=weights["post_expert_norm"]),
								sorted({c["MT"] for c in _RD_CFG}), bf=_RD_CFG[0]["BF"]))
		hw5b_alloc(state, device)
		state["rw3_flag"] = torch.zeros(4, dtype=torch.int32, device=device)
		state["rw3_desc"] = torch.zeros(1024 * 12, dtype=torch.int64, device=device)
		state["rw3_pool"] = torch.zeros(4, dtype=torch.int32, device=device)
		state["rw3_interb"] = torch.empty((2048, 4096), dtype=torch.bfloat16, device=device)
		state["rw3_zb"] = torch.empty((2048, 4096), dtype=torch.bfloat16, device=device)
		state["pre_ssq"] = torch.zeros(256, dtype=torch.float32, device=device)
		_vjw = dict(weights, post_norm_w=weights["post_expert_norm"])
		if _HY_VJ_T and _hy_vj_ok(_vjw):
			state["hy_vj"] = _vj_prepare(_vjw)
	for name in _G12_SITES:
		pk = _g12_pack(state["dense"][name])
		if pk is not None:
			state["g12_" + name] = pk
	if SW_PJ and torch.cuda.get_device_properties(device).multi_processor_count >= _PJ_MAX_CTAS:
		for name_, bn_ in _PJ_PACKS:
			pk_ = _pj_pack(state["dense"][name_], bn_)
			if pk_ is not None:
				state["pj%d_%s" % (bn_, name_)] = pk_
		for name_, bn_, cids_ in _PJ_PACKS12:
			r_ = _pj12_pack(state["dense"][name_], bn_)
			if r_ is None:
				continue
			state["pj12_%d_%s" % (bn_, name_)], enc_ = r_
			for cid_ in cids_:
				bt_, _, kps_, ck_, sk_ = _PJ_CFGS[cid_][:5]
				rk_, ew_, off_, worst_ = _pj12_escapes(enc_, bn_, ck_ * sk_, kps_)
				if worst_ <= _pj12_maxe(bt_):
					state["pj12e_%d_%s" % (cid_, name_)] = (rk_, ew_, off_, 2.0 ** -enc_["ks"])
		state["pj_dummy_i"] = torch.zeros(2, dtype=torch.int32, device=device)
		state["pj_dummy_f"] = torch.zeros(2, dtype=torch.float32, device=device)
		state["pj_ws"] = torch.empty(_PJ_WSN, dtype=torch.float32, device=device)
		state["pj_cnt"] = torch.zeros(len(_PJ_CFGS) * _PJ_CNT, dtype=torch.int32, device=device)
	if SW_RTK and torch.cuda.get_device_properties(device).multi_processor_count >= _RTK_MAX_CTAS:
		pk_ = _rt_pack_wg(state["router_hi"], state["router_lo"])
		if pk_ is not None:
			state["rt_wg"] = pk_
			state["rt_cnt"] = torch.zeros((4 + 1) * _RTK_CNT, dtype=torch.int32, device=device)
	_inv_freq_for(state, ROPE_THETA, 64, device)
	torch.cuda.synchronize()
	return state
def _experts(x, topk_weights, local_ids, state):
	bank = state["bank"]
	num_tokens, size_k = x.shape
	size_n = bank["size_n"]
	gemm1_n = 2 * size_n
	top_k = local_ids.shape[1]
	for block_size_m in BLOCK_SIZE_M_CANDIDATES:
		if num_tokens * top_k / LOCAL_EXPERTS / block_size_m < 0.9:
			break
	sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
	cache2 = torch.empty((num_tokens * top_k, size_n), device=x.device, dtype=x.dtype)
	cache13 = torch.empty((num_tokens * top_k * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
	cache1 = cache13[: num_tokens * top_k * gemm1_n].view(-1, gemm1_n)
	cache3 = cache13[: num_tokens * top_k * size_k].view(-1, size_k)
	common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
				  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
				  use_fp32_reduce=True, is_zp_float=False)
	ws = bank["workspace"]
	cache1 = moe_wna16_marlin_gemm(
		x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
		sorted_ids, block_experts, n_padded, topk_weights, top_k=top_k,
		size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
	silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
	y = moe_wna16_marlin_gemm(
		cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
		sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
		size_m=num_tokens * top_k, size_n=size_k, size_k=size_n, **common).view(num_tokens, top_k, size_k)
	out = torch.empty((num_tokens, size_k), dtype=y.dtype, device=y.device)
	bh = triton.next_power_of_2(size_k)
	_post_expert_norm_weighted_sum_kernel[(num_tokens,)](
		y, state["post_expert_w"], topk_weights, out, local_ids,
		TOPK=top_k, H=size_k, eps=POST_NORM_EPS,
		APPLY_NORM=True, HAS_WEIGHT=True, WEIGHT_FIRST=True, HAS_IDS=True,
		BLOCK_H=bh, num_warps=8 if bh >= 4096 else 4, num_stages=2,
	)
	return out
	raise AssertionError("unreached at T 1..512")
_B1F_OKP_CPP = ('void okp_mom_launch(at::Tensor x, at::Tensor w, at::Tensor out, at::Tensor s, at::Tensor alpha, '
				'at::Tensor beta, at::Tensor mg, at::Tensor ctl);')
_b1f_okp_ext = _LvExt(name='cokc_b1f_okp_c7f9a3fb_b0', cpp_sources=[_B1F_OKP_CPP], cuda_sources=[_B1F_OKP_SRC],
					  functions=['okp_mom_launch'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
					  verbose=False)
_B1F_GXT_CPP = ('void gxt_mom_launch(at::Tensor wp, at::Tensor x, at::Tensor y, at::Tensor pt, double vdec, double oscale, '
				'int64_t m, int64_t n, int64_t k, at::Tensor s, at::Tensor alpha, at::Tensor beta, at::Tensor mg, at::Tensor ctl);\n'
				'void gxt_mom_pdl(int64_t v);')
_B1F_RTK_CPP = ('void rt_wg_form(torch::Tensor b, torch::Tensor s, torch::Tensor xo, torch::Tensor nso, torch::Tensor wp, '
				'torch::Tensor out, torch::Tensor cnt, torch::Tensor alpha, torch::Tensor beta, torch::Tensor qw, torch::Tensor mg, '
				'torch::Tensor ctl, torch::Tensor tl, double post_eps, double pre_eps, int64_t cfg_id);')
_b1f_gxt_ext = _LvExt(name='cokc_b1f_gxt_fadb8e8a_p01630f08_smGM', cpp_sources=[_B1F_GXT_CPP], cuda_sources=[_B1F_GXT_SRC],
					  functions=['gxt_mom_launch', 'gxt_mom_pdl'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
					  verbose=False)
_b1f_rtk_ext = _LvExt(name='cokc_b1f_rtk_bd269e3c_p01630f08_p64033b83_b0_rz_h2r2s_h3rf1', cpp_sources=[_B1F_RTK_CPP], cuda_sources=[_B1F_RTK_SRC],
					  functions=['rt_wg_form'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
					  verbose=False)
_LP_RT_MODE = {16: 3, 8: 1, 32: 3}
_LP_RT_POOL = {16, 32}
_LP_RT_PPDL = [False]
_LP_RT_T8 = {16: (16, 0), 32: (4, 0)}
_F2P = [None]
_F2P_DONE = {}
_F2P_GO = [None]
_PW_RP = True
_F2P_MIN_T = 16
def _lp_top8w(L0, b, *a):
	c = _LP_RT_T8.get(b) if L0 is not None else None
	f2 = _F2P[0]
	if c is None:
		if f2 is not None:
			_g12_ext.rt_top8w_f2_set(*f2)
		_g12_ext.rt_top8w_launch(*a)
	else:
		if f2 is not None:
			_rtk_ext.rt_f2_set(*f2)
		_rtk_ext.rt_t8w(*a, c[0], c[1])
def _lp_rt_main(xb, xr, tokens, hidden, ne, top_k, state):
	_LP_RT_PPDL[0] = False
	if not (SW_ROUTER_CHAIN and SW_RTK and ne == 256 and top_k == 8):
		return None
	if 2 <= tokens <= 8:
		if not (xr is not None and xr.dtype == torch.bfloat16 and xr.dim() == 2
				and tuple(xr.shape) == (2 * tokens, hidden)):
			return None
		x, m, b = xr, 2 * tokens, 8
	elif 9 <= tokens <= 32:
		x, m, b = xb, tokens, 16 if tokens <= 16 else 32
	else:
		return None
	mode = _LP_RT_MODE.get(b, 0)
	L = _rtk_logits(x, state, m, 0 if mode & 4 else mode) if mode else None
	_LP_RT_PPDL[0] = L is not None and b in _LP_RT_POOL
	return L
SW_PFOLD = True
SW_PF16 = True
SW_L3F = True
_L3F_N = [0]
def _pfold_arm(tokens, local, top_k, state):
	if _vj_takes(tokens, local, top_k, state):
		return None
	pw = state.get("pre_expert_w_c")
	if not (SW_PFOLD and SW_PRE_NORM and 2 <= tokens <= 16 and "pre_ssq" in state and "rd_meta" in state
			and "rw3_pool" in state and local == 32 and top_k == 8 and pw is not None and pw.numel() == 4096
			and pw.dtype == torch.bfloat16 and pw.is_contiguous() and _rd_ok(tokens, 4096, 4096, local, top_k)
			and tokens < _MW_MMIN and tokens * top_k <= RW3_RMAX):
		return None
	k = next((i for mx, i in _RD_TIERS if tokens <= mx), _RD_TIERS[-1][1])
	if k not in (0, 2, 4) or _RD_CFG[k]["BF"] != 1:
		return None
	if tokens <= 8:
		_g12_ext.g12_fold_next(pw, state["pre_ssq"])
		return "g12"
	if SW_PF16 and SW_PJ and _PJ_USE.get(("pooler", 16)) == 1 and pw.data_ptr() % 16 == 0:
		_pj_ext.pj_fold_next(pw, state["pre_ssq"])
		return "pj"
	return None
def _pfold_done(armed, state):
	if armed is None:
		return False
	used = bool(_g12_ext.g12_fold_used()) if armed == "g12" else bool(_pj_ext.pj_fold_used())
	if used:
		state["pfold_on"] = True
	return used
RB_P64 = True
RB_P64_SLIDE_MAXB = 1
_RB_P1 = {}
def _rb_p1_ok(cfg, length, batch):
	c1 = dict(cfg, page_size=1)
	if not (c1["num_q_heads"] == 16 and c1["num_kv_heads"] == 2 and c1["head_dim"] == 64):
		return False
	if c1["window"] > 0:
		return (batch <= RB_P64_SLIDE_MAXB and SW_ATTN_V3_SLIDE and length <= 8
				and (_b1_sdl_ok(c1) or _vph_ok(c1) or _vfg_ok(c1) or _sdf_ok(c1)))
	if SW_ATTN_FSB1 and (_fd2_ok(c1) or _vfg_ok(c1)):
		return True
	if ((SW_ATTN_FSB1 and batch == 1 and length in (1, 8))
			or (SW_ATTN_FI and length == 1 and batch > 1 and cfg["kv_scale"] == 1.0)
			or (SW_ATTN_FI and length == 8 and batch >= 2)
			or (SW_ATTN_FI and 2 <= length <= 7)):
		return (_full_knobs(length, batch)["path"] or "stream") == "wst" and _wst_ok(c1)
	return False
def _rb_p1_view(data, cfg):
	pt, P = data["page_table"], cfg["page_size"]
	key = (tuple(pt.shape), P, str(pt.device))
	buf = _RB_P1.get(key)
	if buf is None:
		buf = _RB_P1[key] = (torch.empty((pt.shape[0], pt.shape[1] * P), dtype=pt.dtype, device=pt.device),
							 torch.arange(P, dtype=pt.dtype, device=pt.device))
	tab, ar = buf
	torch.add(ar, pt.unsqueeze(-1), alpha=P, out=tab.view(pt.shape[0], pt.shape[1], P))
	kc, vc = data["k_cache"], data["v_cache"]
	c1 = dict(cfg, page_size=1)
	v = dict(data, page_table=tab, config=c1)
	v["k_cache"] = kc.view(-1, 1, kc.shape[-2], kc.shape[-1])
	v["v_cache"] = vc.view(-1, 1, vc.shape[-2], vc.shape[-1])
	return v, c1
def kernel_fn(data, state):
	cfg = data["config"]
	batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
	hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
	hidden = cfg["hidden"]
	device = data["attn_input"].device
	dense = state["dense"]
	small = tokens <= 8
	acfg, adat = cfg, data
	if RB_P64 and cfg["page_size"] > 1 and _rb_p1_ok(cfg, length, batch):
		adat, acfg = _rb_p1_view(data, cfg)
	_v1f_want_pdl = (
		cfg["window"] == 0 and not cfg["rope_theta"] and SW_ATTN_FSB1
		and tokens == 8 and batch == 1 and length == 8 and _vfg_ok(acfg)
	)
	_v1f_armed = False
	qkv = _bf256_qkv_mm(data["attn_input"], tokens, state)
	if qkv is None and cfg["window"] == 0:
		qkv = _pb_qkv_mm(data["attn_input"], tokens, state, te=1 if _v1f_want_pdl else 0)
		_v1f_armed = (_v1f_want_pdl and qkv is not None)
	if qkv is None:
		if 2 <= tokens <= 8:
			_g12_ext.g12_nopdl_next()
		qkv = _g12_mm(data["attn_input"], "qkv_gate", state)
		if qkv is None:
			qkv = _pj_or_gemm(data["attn_input"], "qkv_gate", state, dense["qkv_gate"])
	window = cfg["window"]
	tp8 = (hq == 16 and hkv == 2 and d == 64 and acfg["page_size"] == 1)
	attn_v3 = None
	if (SW_ATTN_V3_SLIDE and window > 0 and length <= 8
			and hq % hkv == 0 and (d & (d - 1)) == 0):
		attn_v3 = (_b1_sdl if _b1_sdl_ok(acfg)
				   else _vph if _vph_ok(acfg)
				   else _vfg if _vfg_ok(acfg)
				   else _sdf_sliding if _sdf_ok(acfg)
				   else _sliding)
	elif window == 0 and SW_ATTN_FSB1 and _fd2_ok(acfg):
		attn_v3 = _fd2_full
	elif window == 0 and SW_ATTN_FSB1 and _vfg_ok(acfg):
		attn_v3 = _vfg
	elif window == 0 and tp8 and (
			(SW_ATTN_FSB1 and batch == 1 and length in (1, 8))
			or (SW_ATTN_FI and length == 1 and batch > 1 and cfg["kv_scale"] == 1.0)
			or (SW_ATTN_FI and length == 8 and batch >= 2)
			or (SW_ATTN_FI and 2 <= length <= 7)):
		attn_v3 = _full_v2
	if attn_v3 is not None:
		adata = dict(adat)
		adata["qkv"] = qkv
		if _v1f_armed and attn_v3 is _vfg:
			o = _vfg(adata, acfg, pdl=True).view(tokens, hq * d)
		else:
			o = attn_v3(adata, acfg).view(tokens, hq * d)
	else:
		q_fp8 = torch.empty((tokens, hq, d), dtype=FP8, device=device)
		rope = bool(cfg["rope_theta"])
		inv_freq = _inv_freq_for(state, cfg["rope_theta"] or ROPE_THETA, d, device)
		_qkv_fuse_kernel[(tokens, hq + 2 * hkv)](
			qkv, q_fp8, data["k_cache"], data["v_cache"],
			data["positions"], data["cache_loc"], data["k_scale"], data["v_scale"], inv_freq,
			qkv.stride(0),
			HQ=hq, HKV=hkv, D=d, ROPE=rope, EPS=RMS_EPS,
			num_warps=1,
		)
		descale = {}
		if cfg["kv_scale"] != 1.0:
			descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
						   v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
		out = flash_attn_with_kvcache(
			q=q_fp8,
			k_cache=data["k_cache"],
			v_cache=data["v_cache"],
			page_table=data["page_table"],
			cache_seqlens=data["cache_seqlens"],
			cu_seqlens_q=data["cu_seqlens_q"],
			max_seqlen_q=length,
			softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
			causal=True,
			window_size=(window - 1, 0) if window else (-1, -1),
			scheduler_metadata=data["scheduler_metadata"],
			**descale,
		)
		if isinstance(out, tuple):
			out = out[0]
		gate = qkv[:, hq * d + 2 * hkv * d:]
		o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
	_GTV_DLY[("o", True)] = 5242880 if window > 0 else 0
	_GTV_DLY[("o", False)] = 1200 if window > 0 else 0
	_OPD16["on"] = 1 if window > 0 else 0
	_OKX_PACE["o"] = (1 if window > 0 else 0)
	_b1f_mom = None
	if _okp_ok(o, dense["o"], tokens) and _b1f_ready(o, tokens, state):
		attn_output, _b1f_mom = _b1f_o(o, tokens, state, data["stream"])
	elif _ok128_ok(o, dense["o"], tokens):
		attn_output = torch.empty((tokens, 8192), dtype=torch.bfloat16, device=o.device)
		_OK_EXT.ok_launch(o, dense["o"], attn_output)
	elif 244 <= tokens <= 256 and _W9_EN_O256:
		attn_output = _bf256_o_mm(o, tokens, state)
		if attn_output is None:
			attn_output = _pj_or_gemm(o, "o", state, dense["o"])
	elif _b1f_ready(o, tokens, state):
		attn_output, _b1f_mom = _b1f_o(o, tokens, state, data["stream"])
	else:
		attn_output = _g12_mm(o, "o", state)
		if attn_output is None:
			attn_output = _pj_or_gemm(o, "o", state, dense["o"])
	ne, top_k, local = cfg["n_experts"], cfg["top_k"], cfg["local_experts"]
	_b1f = _b1f_mom is not None
	r_mode = 0
	if SW_ROUTER_SMALL and small:
		if tokens == 1 and state["router_pairs"].shape == (2 * ne, hidden) \
				and hidden % (16 * 256 * 2) == 0 and (ne * 16) % 2 == 0:
			r_mode = 1
		elif ne % 32 == 0 and hidden % (16 * 256) == 0 and state["router_hi"].shape == (ne, hidden):
			r_mode = 2
	split_router = tokens > ROUTER_FP32_MAX_TOKENS
	if _b1f:
		ffn_input, stream, _b1f_L = _b1f_router(attn_output, _b1f_mom, data["stream"], tokens, state)
		router_input = None
	else:
		ffn_input, stream, router_input = _boundary(
			state["attn_boundary"], data["stream"], attn_output, branch_dtype=torch.bfloat16,
			router_dtype=torch.float32 if (SW_M3 or r_mode == 0) and not split_router else None,
			a2=state["ffn_boundary"])
	topk_ids = torch.empty((tokens, top_k), dtype=torch.int32, device=device)
	topk_weights = torch.empty((tokens, top_k), dtype=torch.float32, device=device)
	local_ids = torch.empty((tokens, top_k), dtype=torch.int32, device=device)
	x = (_ffn1(ffn_input, tokens, ne, hidden, top_k, local, state, data["local_start"], topk_ids,
			   topk_weights, local_ids, xr=router_input) if (tokens == 1 and r_mode == 1) else None)
	_l3f = None
	if x is None:
		main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
		if SW_L3F and 2 <= tokens <= 8 and not _b1f:
			_l3s = state.get("l3f_stream")
			if _l3s is None and not torch.cuda.is_current_stream_capturing():
				_l3s = state["l3f_stream"] = torch.cuda.Stream(device)
			if _l3s is not None:
				_l3s.wait_stream(main_stream)
				_l3f = (main_stream, _l3s)
		_lpL = _b1f_L if _b1f else _lp_rt_main(ffn_input, router_input, tokens, hidden, ne, top_k, state)
		side_stream.wait_stream(main_stream)
		with torch.cuda.stream(side_stream):
			logits = _router_chain32(router_input, tokens, ne, hidden, top_k, local, state, data["local_start"],
									 topk_ids, topk_weights, local_ids, L0=_lpL)
			if logits is None:
				logits = (_router_chain(ffn_input, tokens, ne, hidden, top_k, local, state, data["local_start"],
										topk_ids, topk_weights, local_ids, L0=_lpL)
						  if (split_router or r_mode != 0) else None)
			if logits is None:
				logits = (_router_mid(ffn_input, tokens, ne, hidden, state)
						  if split_router and SW_ROUTER_MID else None)
				if logits is not None:
					pass
				elif split_router:
					logits = torch.mm(ffn_input, state["router_hi_t"], out_dtype=torch.float32)
					logits += torch.mm(ffn_input, state["router_lo_t"], out_dtype=torch.float32)
				elif r_mode == 2:
					logits = torch.zeros((tokens, ne), dtype=torch.float32, device=device)
					_router_fused[(ne // 32, 16)](
						ffn_input, state["router_hi"], state["router_lo"], logits,
						tokens, N=ne, K=hidden,
						BLOCK_M=max(16, triton.next_power_of_2(tokens)),
						BLOCK_N=32, BLOCK_K=256, SPLIT_K=16,
						num_warps=4, num_stages=3)
				else:
					logits = F.linear(router_input, state["router"])
				_router_top8_kernel[(triton.cdiv(tokens, 8),)](
					logits, state["router_bias"], data["local_start"],
					topk_ids, topk_weights, local_ids,
					tokens, ROUTER_MULT, ROUTE_EPS,
					NE=ne, SK=1, TOPK=top_k, LOCAL=local, BT=8,
					num_warps=4,
				)
		if _l3f is not None:
			torch.cuda.set_stream(_l3f[1])
			main_stream = _l3f[1]
			_L3F_N[0] += 1
			if not torch.cuda.is_current_stream_capturing():
				for _t in (ffn_input, topk_ids, topk_weights, local_ids):
					_t.record_stream(_l3f[1])
		_pf = _pfold_arm(tokens, local, top_k, state)
		if 2 <= tokens <= 8 and not _LP_RT_PPDL[0]:
			_g12_ext.g12_nopdl_next()
		expert_input = _g12_mm(ffn_input, "pooler", state)
		if expert_input is None:
			expert_input = _pj_or_gemm(ffn_input, "pooler", state, dense["pooler"])
		_pf = _pfold_done(_pf, state)
		pw = state.get("pre_expert_w_c")
		if (SW_PRE_NORM and pw is not None and expert_input.dtype == torch.bfloat16
				and expert_input.shape[1] == pw.shape[0]):
			_vjf = (not _pf and _vj_takes(tokens, local, top_k, state) and _vj_prenf_ok(state)
					and expert_input.shape[1] == 4096 and expert_input.is_contiguous() and pw.numel() == 4096
					and pw.dtype == torch.bfloat16 and pw.is_contiguous() and pw.data_ptr() % 16 == 0
					and not state.get("pfold_on"))
			if _vjf:
				state["vj_prenf_w"] = pw
			x = expert_input if (_pf or _vjf) else torch.empty_like(expert_input)
			if _pf or _vjf:
				pass
			elif (expert_input.shape[1] == 4096 and expert_input.is_contiguous() and pw.numel() == 4096
					and expert_input.data_ptr() % 16 == 0 and pw.data_ptr() % 16 == 0):
				if 2 <= tokens <= 8:
					_g12_ext.pren_dsm_next(210 * 1024)
				_g12_ext.pren_launch(expert_input, pw, x, RMS_EPS)
			else:
				_rmsnorm_kernel[(tokens,)](
					expert_input, pw, x, expert_input.shape[1], RMS_EPS,
					BLOCK=triton.next_power_of_2(expert_input.shape[1]),
					num_warps=8, num_stages=1)
		else:
			x = state["pre_expert_norm"](expert_input)
		main_stream.wait_stream(side_stream)
		if not torch.cuda.is_current_stream_capturing():
			for t in (ffn_input, logits, topk_ids, topk_weights, local_ids):
				t.record_stream(side_stream)
	d_exp = x.shape[1]
	if (_vj_takes(tokens, local, top_k, state) and x.dtype == torch.bfloat16 and d_exp == 4096
			and not state.get("pfold_on")):
		_M16_GXTPREF[0] = 25 if tokens <= 16 else -1
		expert_output = _vj_kernel_fn({"hidden_states": x.contiguous(), "topk_ids": local_ids,
									   "topk_weights": topk_weights, "prenf": state.pop("vj_prenf_w", None),
									   "config": {"local_start": 0, "local_count": local}}, state["hy_vj"])
	elif ("rd_meta" in state and local == 32 and x.dtype == torch.bfloat16 and tokens <= 16
			and _rd_ok(tokens, d_exp, 4096, local, top_k)):
		expert_output = _rd_path(x.contiguous(), local_ids.int().contiguous(),
								 topk_weights.float().contiguous(), 0, local, top_k, state)
	else:
		expert_output = _experts(x, topk_weights, local_ids, state)
	assert not state.get("pfold_on"), "pfold: the MoE did not take rw3_forward"
	assert "vj_prenf_w" not in state, "[layer] z19 L-E1b: pren was folded but the vjeux path did not run"
	if tokens <= SLICED_UNPOOL_MAX_TOKENS:
		buf = state["ffn_buf"].get(tokens)
		if buf is None:
			buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
			state["ffn_buf"][tokens] = buf
		n_sl, k_sl = state["unpool_slice"].shape
		if _g12_mm(expert_output, "unpooler", state, n=n_sl, out=buf) is not None:
			pass
		else:
			_unpool_slice_kernel[(UNPOOL_SLICE // 16,)](
				expert_output, state["unpool_slice"], buf,
				tokens, expert_output.shape[1], buf.stride(0),
				BT=16, BN=16, BK=512,
				num_warps=4, num_stages=5,
			)
		ffn_output = buf
	else:
		ffn_output = _g12_mm(expert_output, "unpooler", state)
		if ffn_output is None:
			ffn_output = _pj_or_gemm(expert_output, "unpooler", state, dense["unpooler"])
	next_attn_input, stream, _ = _boundary(state["ffn_boundary"], stream, ffn_output,
										   branch_dtype=torch.bfloat16)
	if _l3f is not None:
		_l3f[0].wait_stream(_l3f[1])
		torch.cuda.set_stream(_l3f[0])
		if not torch.cuda.is_current_stream_capturing():
			for _t in (next_attn_input, stream):
				_t.record_stream(_l3f[0])
	return next_attn_input, stream, topk_ids
from torch.utils.cpp_extension import load_inline
CPP_SRC = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
'''
PDL = False
PRMT_SCALES = True
SC6 = 1
def _scales_prmt_exact(*sfs):
	for sf in sfs:
		b = sf.contiguous().view(torch.uint8)
		if bool(((b < 0x08) | (b > 0x7E)).any()):
			return False
	return True
_EXTS = {}
MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")
MAIN_DEFINES = tuple(MAIN_DEFINES) + ('-DOKC_PRENF=1', '-DOKC_PRENWPF=1', '-DOKC_GATHB=4', '-DOKC_WGSPDLFIN=1', '-DOKC_WGS_SETREG=112', '-DOKC_WGS_GS4_LO=1', '-DOKC_L2PST=1', '-DOKC_WGSREORD=0', '-DOKC_L2PST2=1', '-DOKC_L2P2X=1', '-DOKC_L2P2Z=1', '-DOKC_TBKORD=2')
MAIN_PDLFIN_DEFINES = tuple(MAIN_DEFINES) + ()
F2 = 1
_F2_MAX_T = 256
F2_PRODUCER = None
_F2_EMPTY = {}
MAIN_DEFINES = tuple(MAIN_DEFINES) + ('-DOKC_FINTRIG=1',)
MAIN_PDLFIN_MIN_M = 133
TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")
TINY_MAX_M = 4
TINY2_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1')
TINY2_MAX_M = 8
MID_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1')
MID_MAX_M = 16
ALT_SRCS = {}
MAIN_NS = 3
_EXT_LOCK = _lv_th.Lock()
_EXT_KLOCKS = {}
def _ext_unlocked(defines=None):
	defines = tuple(MAIN_DEFINES if defines is None else defines)
	if DQ7 and "-DOKC_DQ7=1" not in defines:
		defines = defines + ("-DOKC_DQ7=1",)
	if defines not in _EXTS:
		src = CUDA_SRC
		defs = [d for d in defines if not d.startswith("@")]
		if torch.cuda.get_device_capability()[0] < 9:
			defs = [d for d in defs if not d.startswith("-DOKC_NS=") and not d.startswith("-DOKC_NSF=")]
		for d in defines:
			if d.startswith("@"):
				src = ALT_SRCS[d[1:]]
		major, minor = torch.cuda.get_device_capability()
		arch = f"{major}{minor}" + ("a" if major == 9 else "")
		tag = "_".join(d.replace("=", "").replace("-DOKC_", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"
		_EXTS[defines] = load_inline(
			name=f"okc_moe_l3_q2RP0000_p01630f08_q6_h1_{tag}_sm{arch}",
			cpp_sources=CPP_SRC,
			cuda_sources=src,
			functions=["okc_run", "okc_set_pdl"],
			extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
							   *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={MAIN_NS if major >= 9 else 1}"]),
							   f"-DOKC_FNST={4 if major >= 9 else 3}",
							   *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],
			verbose=False,
		)
		_EXTS[defines].okc_set_pdl((1 if tuple(defines[:len(MAIN_PDLFIN_DEFINES)]) == tuple(MAIN_PDLFIN_DEFINES) else 0))
	return _EXTS[defines]
def _ext(defines=None):
	_k = tuple(MAIN_DEFINES if defines is None else defines)
	if DQ7 and "-DOKC_DQ7=1" not in _k:
		_k = _k + ("-DOKC_DQ7=1",)
	if _k in _EXTS:
		return _EXTS[_k]
	with _EXT_LOCK:
		if _k in _EXTS:
			return _EXTS[_k]
		_kl = _EXT_KLOCKS.setdefault(_k, _lv_th.Lock())
	with _kl:
		return _ext_unlocked(_k)
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]
DQ7 = True
def _stored_pos():
	pos = {}
	for R in range(4):
		for up in range(2):
			outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
			for b, o in outb.items():
				d = (0, 28, 22, 18 if b == 2 else 26)[R]
				pos[(R, up, b)] = (o + d) % 32
	assert sorted(pos.values()) == list(range(32))
	return pos
_POS = _stored_pos()
def _stored_pos3():
	pos = {}
	for R in range(4):
		for up in range(2):
			outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
			for b, o in outb.items():
				d = (0, 22, 19, (30, 25, 25, 20)[b])[R]
				pos[(R, up, b)] = (o + d) % 32
	assert sorted(pos.values()) == list(range(32))
	return pos
_POS3 = _stored_pos3()
def _pack_codes(codes, rows):
	c = codes.index_select(0, rows)
	R = c.shape[0]
	nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
	nb = R // 16
	n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)
	n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
	word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
	for Rg, (h, j0) in enumerate(_REG_HJ):
		for up in range(2):
			code = n[..., h, j0 + up]
			for b in range(4):
				word |= ((code >> b) & 1) << _POS[(Rg, up, b)]
	word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
	return word.contiguous().view(-1)
def _pack_scales(sf, rows):
	s = sf.view(torch.uint8).index_select(0, rows)
	R = s.shape[0]
	nb = R // 16
	s = s.view(nb, 2, 8, 8, 8, 4)
	s = s.permute(0, 3, 2, 5, 4, 1)
	return s.contiguous().view(-1)
def _fat_order(codes, scales):
	nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
	c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
	c = c.view(torch.uint8).view(nub, 16, 32768)
	s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
	return torch.cat([c, s], dim=2).contiguous().view(-1)
def _unit_order(codes, scales):
	nblk = codes.numel() // (8 * 8 * 32 * 4)
	c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
	s = scales.contiguous().view(nblk, 4096)
	return torch.cat([c, s], dim=1).contiguous().view(-1)
def _pack_codes_nat(codes, rows):
	c = codes.index_select(0, rows)
	R = c.shape[0]
	nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
	nb = R // 16
	n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
	n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
	word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
	P = (_POS3)
	for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
		for up in range(2):
			code = n[..., h, q, up]
			for b in range(4):
				word |= ((code >> b) & 1) << P[(Rg, up, b)]
	word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
	return word.contiguous().view(-1)
def _kperm_src():
	p = torch.arange(256)
	s, c = p >> 4, p & 15
	lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
	k = 16 * (4 * t + j) + 4 * lg + i
	return k
def _kperm_codes(codes):
	R, K = codes.shape[0], codes.shape[1] * 2
	nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
	nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
	return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
def _kperm_rows(rowsA):
	r = rowsA.view(-1, 2, 8)
	gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
	P = torch.arange(gate.numel(), device=rowsA.device)
	cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
	return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)
def _sc6_piece(s):
	b = s.reshape(-1, 128, 4, 2).to(torch.int64) & 63
	a, c = b[..., 0], b[..., 1]
	w = (a[..., 0] << 4) | (a[..., 1] << 10) | (c[..., 0] << 20) | (c[..., 1] << 26) | (a[..., 3] >> 2) | ((c[..., 3] >> 2) << 16)
	h = a[..., 2] | ((a[..., 3] & 3) << 6) | (c[..., 2] << 8) | ((c[..., 3] & 3) << 14)
	wb = torch.stack([(w >> (8 * i)) & 255 for i in range(4)], -1).reshape(-1, 512)
	hb = torch.stack([(h >> (8 * i)) & 255 for i in range(2)], -1).reshape(-1, 256)
	return torch.cat([wb, hb], 1).to(torch.uint8).view(*s.shape[:-1], -1)
def _sc6_exact(*sfs):
	return all(bool(((b >= 0x40) & (b <= 0x7E)).all()) for b in (sf.contiguous().view(torch.uint8) for sf in sfs))
def _wgs_copy(codes, sf, rows, q6=False):
	wn = _pack_codes_nat((_kperm_codes(codes)), rows)
	R = rows.numel()
	nb, nub = R // 16, R // 256
	w = wn.view(nb, 8, 8, 8, 4, 4)
	w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
	w = w.view(nub, 4, 4, 16, 4, 4, 32)
	w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
	cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
	s = sf.view(torch.uint8).index_select(0, rows)
	s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
	s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
	if q6:
		s = _sc6_piece(s)
	return torch.cat([cb, s], dim=3).contiguous().view(-1)
def _main_defines(sfx):
	return MAIN_DEFINES
def _wgs_on():
	return any("-DOKC_WGS=1" in tuple(d) for d in (MAIN_DEFINES, TINY_DEFINES, TINY2_DEFINES, MID_DEFINES))
def _vj_prepare(weights):
	dev = weights["w13"].device
	lo, cnt = 0, 32
	I = weights["w13"].shape[1] // 2
	H = weights["w2"].shape[1]
	assert I == 4096 and H == 4096
	assert weights["post_norm_w"].dtype == torch.bfloat16
	assert weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32
	rb = torch.arange(I // 8, device=dev)
	g = torch.arange(8, device=dev)
	rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
	rowsB = torch.arange(H, device=dev)
	wA, sA, wB, sB = [], [], [], []
	for e in range(lo, lo + cnt):
		wA.append(_pack_codes(weights["w13"][e], rowsA))
		sA.append(_pack_scales(weights["w13_sf"][e], rowsA))
		wB.append(_pack_codes(weights["w2"][e], rowsB))
		sB.append(_pack_scales(weights["w2_sf"][e], rowsB))
	lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
		   * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
	lut = (lut | (lut << 16)).to(torch.int32)
	state = {
		"w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),
			  torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),
			  lut.contiguous(), weights["post_norm_w"].contiguous(),
			  torch.cat([_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_fat_order(a, b) for a, b in zip(wB, sB)]),
			  torch.cat([_unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_unit_order(a, b) for a, b in zip(wB, sB)])],
		"lo": lo, "cnt": cnt, "scratch": _make_scratch(dev), "w6_scratch": _make_scratch(dev),
		"rtab": torch.zeros(3164, dtype=torch.int32, device=dev),
		"f2dbg": torch.zeros(16384 + 512, dtype=torch.int64, device=dev),
		"grid": torch.cuda.get_device_properties(dev).multi_processor_count,
	}
	if _wgs_on():
		rowsAk = (_kperm_rows(rowsA))
		state["w"].append(torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], rowsAk) for e in range(lo, lo + cnt)]))
		state["w"].append(torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))
	prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
	q6 = bool(prmt and SC6 and _wgs_on() and _sc6_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt]))
	state["sfx"] = (("-DOKC_PRMTSC=1",) + (("-DOKC_SC6=1",) if q6 else ())) if prmt else ()
	if q6:
		state["w_q6"] = state["w"][:12] + [torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], rowsAk, True) for e in range(lo, lo + cnt)]),
										   torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB, True) for e in range(lo, lo + cnt)])]
		state["sfx_big"] = ("-DOKC_PRMTSC=1",)
	mods = []
	if state["sfx"] and MAIN_PDLFIN_MIN_M <= 57:
		mods.append(tuple(MAIN_PDLFIN_DEFINES) + state["sfx"])
	elif state["sfx"]:
		mods.append(tuple(_main_defines(state["sfx"])) + state["sfx"])
		mods.append(tuple(MAIN_PDLFIN_DEFINES) + state.get("sfx_big", state["sfx"]))
	for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES):
		if d and (state["sfx"] or "-DOKC_WGS=1" not in tuple(d)):
			mods.append(tuple(d) + state["sfx"])
	for _vf in [_LvExt._pool.submit(_ext, d) for d in mods]:
		_vf.result()
	torch.cuda.synchronize()
	return state
MMAX = 384
EMAX = MMAX * 8
JMAX = 32 + EMAX // 64 + 8
WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)
def _make_scratch(dev):
	return [torch.zeros(8 + 1024 + EMAX, dtype=torch.int32, device=dev),
			torch.zeros(EMAX + EMAX * 4096 + WGS_FIXF, dtype=torch.float32, device=dev),
			torch.zeros((EMAX + 2 * WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev)]
def _vj_kernel_fn(data, state):
	cfg = data["config"]
	x = data["hidden_states"].contiguous()
	M = x.shape[0]
	assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
	ids = data["topk_ids"].to(torch.int32).contiguous()
	if ids.data_ptr() & 15:
		ids = ids.clone()
	tw = data["topk_weights"].to(torch.float32).contiguous()
	out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
	sfx = state.get("sfx", ())
	if TINY_DEFINES and M <= TINY_MAX_M:
		ext = _ext(tuple(TINY_DEFINES) + sfx)
	elif TINY2_DEFINES and M <= TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES)):
		ext = _ext(tuple(TINY2_DEFINES) + sfx)
	elif MID_DEFINES and M <= MID_MAX_M:
		ext = _ext(tuple(MID_DEFINES) + sfx)
	elif sfx and M >= MAIN_PDLFIN_MIN_M:
		ext = _ext(tuple(MAIN_PDLFIN_DEFINES) + state.get("sfx_big", sfx))
	else:
		ext = _ext(tuple(_main_defines(sfx)) + sfx)
	pf = data.get("prenf")
	wb = state.get("w_q6", state["w"]) if M < MAIN_PDLFIN_MIN_M else state["w"]
	wl = wb if pf is None else list(wb) + [pf]
	scr = state.get("w6_scratch", state["scratch"])
	_f2go = F2_PRODUCER is not None or _F2P_GO[0] == M
	_F2P_GO[0] = None
	if F2 and globals().get("_F2P_MIN_T", 17) <= M <= min(MMAX, _F2_MAX_T) and _f2go:
		if x.device not in _F2_EMPTY:
			_F2_EMPTY[x.device] = torch.empty(0, dtype=torch.int64, device=x.device)
		scr = list(scr) + [(_F2_EMPTY[x.device]), state["rtab"]]
	for m0 in range(0, M, MMAX):
		m1 = min(M, m0 + MMAX)
		ext.okc_run(wl, scr, x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
					state["lo"], state["cnt"], state["grid"])
	return out
_HY_VJ_T = ((1, 8), (57, 1 << 30),)
_HY_VJ_T = ((16, 512),)
TINY_DEFINES = TINY2_DEFINES = MID_DEFINES = ()
def _hy_vj_ok(weights):
	w13, w2 = weights["w13"], weights["w2"]
	return (w13.dim() == 3 and w13.shape[0] >= 32 and tuple(w13.shape[1:]) == (8192, 2048)
			and w2.dim() == 3 and tuple(w2.shape[1:]) == (4096, 2048)
			and weights["post_norm_w"].dtype == torch.bfloat16
			and weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32)
def _vj_prenf_ok(state):
	vs = state.get("hy_vj")
	return vs is not None and "-DOKC_PRENF=1" in tuple(_main_defines(vs.get("sfx", ())))
def _vj_takes(tokens, local, top_k, state):
	return ("hy_vj" in state and bool(state["hy_vj"]["sfx"]) and local == 32 and top_k == 8
			and any(lo <= tokens <= hi for lo, hi in _HY_VJ_T))
def prepare(weights):
	_OK_EXT.ok_init()
	state = _prepare_pre_m128w(weights)
	_m128w_prepare(state)
	_LNB_SPLIT[0] = "rt_wg" in state
	_lv_lt_prepare(state)
	_bf256_prepare(state)
	_b1f_bufs(state)
	return state
def _lv_join():
	if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9:
		_s = ("-DOKC_PRMTSC=1",) + (("-DOKC_SC6=1",) if SC6 else ())
		_d1 = tuple(_main_defines(_s)) + _s
		_d2 = tuple(MAIN_PDLFIN_DEFINES) + _s[:1]
		for _md in ((_d1,) if _d2 == _d1 else (_d1, _d2)):
			_LV_FUTS.append(_LvExt._pool.submit(_ext, _md))
	for _e in sorted(_LV_DEFERRED, key=lambda x: sum(len(s) for s in x._kw.get("cuda_sources", ())), reverse=True):
		_e._start()
	for f_ in _LV_FUTS:
		f_.result()
	for k_, v_ in list(globals().items()):
		if isinstance(v_, _LvExt):
			globals()[k_] = v_._f.result()
_lv_join()
