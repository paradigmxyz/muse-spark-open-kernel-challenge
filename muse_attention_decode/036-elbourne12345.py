# okc: problem=muse_attention_decode
"""muse_attention_decode board twin: the attention stage of the decode-layer file S20X 7e4d864c under this problem's
interface, to measure on this board what our current decode layer's attention kernels read.

Everything between the interface classes below and the "XB board twin" section at the end is copied verbatim from that
file (the top-level definitions its attention stage reaches: _attention and its fused kernels bd / mad (Triton), vf and
vfp (sm_90a wgmma, verify blocks) and fd (full-layer decode, stream-K), the split combine _comb with the RMSNorm x
sigmoid(gate) epilogue, the v1 path (SGLang FusedQKNorm prologue + FA3 + FusedRMSNormGate), the ARCH-P p1att_pd_fx twin
the layer serves at d1 full, d16 sliding and d32 sliding, the PDL variants, and the validation the layer runs on each
kernel family). Nothing in those kernels changed: FP8 E4M3 cache read and written as FP8, queries rounded to E4M3 where
FA3 does (QF8 plans) or kept finer, FP32 online softmax, BF16 output, every key of the window / context attended. fd and
vfp load the FP8 cache under an L2 evict_first policy (one createpolicy before the loop; a cache hint only).

The section at the end adds only the interface: this problem has no prepare() hook, so the first kernel_fn call made
outside a CUDA-graph capture runs a one-time setup on synthetic inputs only (the layer's own builds, the layer's
validation of each pinned kernel family, and the ARCH-P twin's check against the head's plan at its shapes); the plan per
scored shape is pinned to the plan the layer ran in its judged run (S20X's judged [picks] attn line), the PDL variant per
shape to its judged [pdl] picks, and kernel_fn feeds this problem's qkv [B, L, 2304] to the layer's _attention as its
[B * L, 2304] view and returns the norm-gated heads as bfloat16 [B, L, 1024].
"""

import ctypes
import math
import tempfile
import threading
import time
from typing import TypedDict
import torch
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from torch import nn
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.muse_spark_layers import (
	MuseSpark1xNormPreservingResidualConnection,
	MuseSpark1xRMSNorm,
	MuseSpark1xRMSNormWithInputScale,
)
try:
	from sgl_kernel.flash_attn import get_scheduler_metadata
except Exception:
	get_scheduler_metadata = None


class Config(TypedDict):
    batch: int            # B
    q_len: int            # L: 1 for decode, 8 for a speculative verify block (causal inside it)
    num_q_heads: int      # Hq: 16 per GPU under TP8
    num_kv_heads: int     # Hkv: 2; each serves Hq / Hkv query heads
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers; 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)


class Inputs(TypedDict):
    qkv: torch.Tensor          # bfloat16 [B, L, (2*Hq + 2*Hkv)*64]: q | keys | values | gate logits
    positions: torch.Tensor    # int64 [B*L], each new token's position (seq_lens[b] + i)
    cache_loc: torch.Tensor    # int64 [B*L], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 [], value = e4m3 * v_scale
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    config: Config


# ---------------------------------------------------------------------------------------------------------------
# The layer file's attention stage (verbatim top-level definitions, in the layer file's order)
# ---------------------------------------------------------------------------------------------------------------


HIDDEN = 8192


RMS_EPS = 1e-5


FP8 = torch.float8_e4m3fn


N_EXPERTS = 256


TOP_K = 8


LOCAL_EXPERTS = 32


ROPE_POSITIONS = 1 << 21


ROPE_THETA = 500_000.0


NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 16, 2, 64


Q_N, KV_N = NUM_Q_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM


QKV_N = 2 * Q_N + 2 * KV_N


LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192),
	"unpooler": (8192, 4096), "router": (256, 8192)}


BUCKETS = (1, 8, 16, 32, 128, 256)


CM_BUILD_DEADLINE_SECONDS = 200


PROJ_FIXED = {
	("router", 1): [('rf32n', (1, 8, 256, 4, 8, 4)), ('rf32', (1, 16, 256, 8, 4, 4)), ('rf32n', (1, 16, 256, 8, 4, 4))],
	("router", 8): [('rf32', (8, 4, 256, 2, 6, 4)), ('rf32', (8, 8, 64, 8, 8, 4))],
	("router", 16): [("router_big", (32, 16, 128, 16, 4, 4, 0)), ("router_big", (32, 32, 128, 16, 4, 4, 0))],
	("router", 32): [("router_big", (32, 32, 128, 16, 4, 4, 0))],
	("router", 128): [("router_big", (32, 128, 64, 16, 4, 4, 0)), ("router_big", (64, 128, 64, 32, 4, 8, 1)),
	("router_big", (64, 64, 64, 16, 4, 4, 0))],
	("router", 256): [("router_big", (32, 128, 64, 16, 4, 4, 0)), ("router_big", (64, 128, 64, 16, 4, 8, 1))],
	("qkv_gate", 1): [("deep_stream", ("gemv", 2, 512, 1, 1, 8, 2)), ("swapab", (64, 16, 128, 4, 5, 4, "tma"))],
	("qkv_gate", 8): [("swapab", (64, 16, 128, 4, 5, 4, "tma_rp")), ("swapab", (64, 16, 128, 4, 5, 4, "tma"))],
	("qkv_gate", 16): [("swapab", (64, 16, 128, 4, 5, 4, "tma"))],
	("qkv_gate", 32): [("swapab", (64, 32, 128, 4, 4, 4, "tma"))],
	("pooler", 1): [("deep_stream", ("gemv", 16, 256, 1, 1, 10, 4)), ("deep_stream", ("mma", 32, 256, 1, 0, 8, 4))],
	("pooler", 8): [("deep_stream", ("mma", 32, 256, 1, 0, 8, 4)), ("deep_stream", ("mma", 32, 256, 1, 1, 8, 4))],
	("pooler", 16): [("deep_stream", ("mma", 32, 256, 1, 1, 8, 4))],
	("pooler", 32): [("swapab", (64, 32, 128, 2, 8, 4, "tma_rp")), ("swapab", (64, 32, 128, 2, 8, 4, "tma"))],
	("pooler", 128): [("swapab", (64, 128, 64, 2, 8, 4, "tma_rp"))],
	("unpooler", 1): [("deep_stream", ("gemv", 4, 512, 1, 1, 8, 4)), ("deep_stream", ("gemv", 8, 512, 1, 1, 9, 4))],
	("unpooler", 8): [("gemm", (64, 128, 8, 4, 4))],
	("unpooler", 16): [("deep_stream", ("mma", 64, 256, 1, 1, 6, 4))],
	("unpooler", 32): [("swapab", (64, 32, 128, 1, 8, 4, "tma_rp")), ("swapab", (64, 32, 128, 1, 8, 4, "tma"))],
	("unpooler", 128): [("swapab", (64, 128, 64, 1, 8, 4, "tma_rp"))],
	("o", 1): [("deep_stream", ("gemv", 32, 256, 1, 1, 5, 4)), ("gemm", (64, 128, 1, 4, 4))],
	("o", 8): [("swapab", (64, 16, 128, 1, 9, 4, "tma"))],
	("o", 16): [("swapab", (64, 16, 128, 1, 9, 4, "tma"))],
	("o", 32): [("swapab", (64, 32, 128, 1, 8, 4, "tma"))],
}


PROJ_PIN = {('qkv_gate', 1): ('deep_stream', ('gemv', 2, 512, 1, 1, 8, 2)), ('pooler', 8): ('swapab', (64, 16, 128, 1, 10, 4, 'tma')), ('pooler', 16): ('swapab', (64, 16, 256, 1, 5, 4, 'tma_rp')), ('pooler', 32): ('swapab', (64, 32, 128, 1, 7, 4, 'tma_rp'))}


PROJ_PIN.update({('unpooler', 16): ('swapab', (64, 16, 256, 1, 5, 4, 'tma_rp')), ('unpooler', 32): ('swapab', (64, 32, 256, 1, 4, 4, 'tma_rp'))})


PROJ_PIN[('unpooler', 1)] = ('deep_stream', ('gemv', 8, 512, 1, 1, 14, 4))


PROJ_PIN.update({('o', 32): ('swapab', (64, 32, 256, 1, 4, 4, 'tma'))})


for _k, _v in PROJ_PIN.items():
	if _v is None:
		PROJ_FIXED.pop(_k, None)
	else:
		PROJ_FIXED[_k] = [_v] + [_e for _e in PROJ_FIXED.get(_k, []) if _e != _v]


BP_FIXED = {('qkv_gate', 128): [('bp', (1, 64, 128, 64, 3, 8, 4, 1)), ('bp', (1, 64, 128, 64, 3, 7, 4, 1))], ('pooler', 128): [('bp', (1, 64, 128, 64, 2, 6, 4, 1)), ('bp', (1, 64, 128, 64, 2, 7, 4, 1)), ('bp', (1, 64, 128, 128, 2, 4, 4, 1))], ('unpooler', 128): [('bp', (1, 64, 128, 128, 1, 4, 4, 1))], ('o', 128): [('bp', (0, 128, 64, 64, 1, 8, 4, 1))], ('pooler', 256): [('bp', (0, 128, 64, 64, 1, 6, 4, 1)), ('bp', (0, 128, 64, 64, 1, 7, 4, 1)), ('bp', (0, 128, 64, 64, 1, 8, 4, 1))], ('unpooler', 256): [('bp', (0, 128, 128, 64, 1, 6, 4, 1)), ('bp', (0, 128, 128, 64, 1, 6, 8, 1))], ('o', 256): [('bp', (0, 128, 128, 64, 1, 6, 4, 1))], ('router', 128): [('router_big', (32, 128, 64, 16, 2, 4, 0)), ('router_big', (64, 128, 64, 16, 2, 8, 0)), ('router_big', (32, 128, 32, 16, 4, 4, 0)), ('router_big', (32, 128, 64, 16, 4, 4, 0))], ('router', 256): [('router_big', (32, 128, 64, 8, 2, 4, 0)), ('router_big', (32, 128, 64, 16, 2, 4, 0)), ('router_big', (32, 128, 32, 8, 4, 4, 0)), ('router_big', (64, 128, 64, 16, 4, 8, 1))]}


for _k, _v in BP_FIXED.items():
	PROJ_FIXED[_k] = list(_v) + [_e for _e in PROJ_FIXED.get(_k, []) if _e not in _v]


for _k in [('router', 128), ('router', 256)]:
	PROJ_FIXED[_k] = list(BP_FIXED[_k])


PDL_CFG = {"mode": 0, "kinds": None, "pf": {"ds": 0, "sw": 0}, "attn_early": 0, "moe0": 0, "side_hi": 0, "bnd_force": 0}


def _pdl_kw(kind: str, pf_key=None, wraw=None, rows=None, end=False) -> dict:
	mode = PDL_CFG["mode"]
	kinds = PDL_CFG["kinds"]
	if not mode or (kinds is not None and kind.split("_")[0] not in kinds
		and not (kind == "attn_e" and "attnE" in kinds)):
		return {}
	kw = {"launch_pdl": True, "PDL": mode}
	if rows is not None and rows <= int(PDL_CFG.get("early_max_t", 32)):
		kw["PDL_C"] = 1
	if kind == "attn_e" and PDL_CFG.get("attn_early"):
		kw["PDL_E"] = 1
	if end and mode >= 2 and PDL_CFG.get("qkv_end"):
		kw["PDL_END"] = 1
	if pf_key is not None:
		pf = int(PDL_CFG["pf"].get(pf_key, 0))
		if pf > 0 and (not pf_key.startswith("sw") or wraw is not None):
			kw["PDL_PF"] = pf
			if pf_key.startswith("sw"):
				kw["WRAW"] = wraw
	return kw


@triton.jit(do_not_specialize=["n_rows", "kv_rows"])
def _qk_pro(QKV, Q8, KC, VC, POS, COS_SIN, LOC, eps, n_rows, kv_rows,
	NQ: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
	BLOCK_M: tl.constexpr, HAS_ROPE: tl.constexpr, MAXPOS: tl.constexpr, PDL: tl.constexpr = 0):
	if PDL >= 2:
		tl.extra.cuda.gdc_launch_dependents()
	if PDL >= 1:
		tl.extra.cuda.gdc_wait()
	HEADS: tl.constexpr = NQ + 2 * NKV
	pid = tl.program_id(0)
	rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
	row_mask = rows < n_rows
	rows = tl.where(row_mask, rows, 0)
	cols = tl.arange(0, D)
	token = rows // HEADS
	head = rows % HEADS
	is_q = head < NQ
	is_k = (head >= NQ) & (head < NQ + NKV)
	is_v = head >= NQ + NKV
	mask = row_mask[:, None] & (cols < D)[None, :]
	src = token * W + head * D
	raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
	x = raw.to(tl.float32)
	var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
	rstd = tl.rsqrt(var + eps)
	x = x * rstd[:, None]
	if HAS_ROPE:
		x = x.to(tl.bfloat16).to(tl.float32)
		partner = cols ^ 1
		xp = tl.load(QKV + src[:, None] + partner[None, :], mask=mask, other=0.0).to(tl.float32)
		xp = (xp * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
		pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
		pos = tl.minimum(tl.maximum(pos, 0), MAXPOS - 1)
		freq = cols // 2
		cos = tl.load(COS_SIN + pos[:, None] * D + freq[None, :], mask=mask, other=1.0)
		sin = tl.load(COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=mask, other=0.0)
		is_even = (cols % 2 == 0)[None, :]
		x = tl.where(is_even, x * cos - xp * sin, xp * sin + x * cos)
	xb = x.to(tl.bfloat16)
	val = tl.where(is_v[:, None], raw, xb).to(tl.float32)
	f8 = val.to(tl.float8e4nv, fp_downcast_rounding="rtne")
	q_dst = tl.where(is_q, token * (NQ * D) + head * D, 0)
	tl.store(Q8 + q_dst[:, None] + cols[None, :], f8, mask=mask & is_q[:, None])
	loc = tl.load(LOC + token, mask=row_mask, other=0).to(tl.int64)
	live = (loc >= 0) & (loc < kv_rows)
	loc = tl.where(live, loc, 0)
	kv_head = tl.where(is_v, head - NQ - NKV, tl.where(is_k, head - NQ, 0))
	kv_dst = loc * (NKV * D) + kv_head * D
	tl.store(KC + kv_dst[:, None] + cols[None, :], f8, mask=mask & (is_k & live)[:, None])
	tl.store(VC + kv_dst[:, None] + cols[None, :], f8, mask=mask & (is_v & live)[:, None])


PRO_HEADS = NUM_Q_HEADS + 2 * NUM_KV_HEADS


def launch_prologue(state, qkv, positions, cache_loc, k_cache, v_cache, rope: bool, cfg):
	bm, warps = cfg
	tokens = qkv.shape[0]
	q8 = torch.empty((tokens, NUM_Q_HEADS, HEAD_DIM), device=qkv.device, dtype=FP8)
	kc = k_cache.view(-1, KV_N)
	vc = v_cache.view(-1, KV_N)
	n_rows = tokens * PRO_HEADS
	cos_sin = state["cos_sin"]
	_qk_pro[(triton.cdiv(n_rows, bm),)](
		qkv, q8, kc, vc, positions, cos_sin, cache_loc, RMS_EPS, n_rows, kc.shape[0],
		NQ=NUM_Q_HEADS, NKV=NUM_KV_HEADS, D=HEAD_DIM, W=QKV_N, BLOCK_M=bm, HAS_ROPE=rope,
		MAXPOS=cos_sin.shape[0], num_warps=warps, **_pdl_kw("glue"))
	return q8


def _prologue_ok(qkv, data, tokens) -> bool:
	k_cache, v_cache = data["k_cache"], data["v_cache"]
	pos, loc = data["positions"], data["cache_loc"]
	return (qkv.is_contiguous() and tuple(qkv.shape) == (tokens, QKV_N) and qkv.dtype == torch.bfloat16
		and pos.dtype == torch.int64 and pos.is_contiguous() and pos.numel() == tokens
		and loc.dtype == torch.int64 and loc.is_contiguous() and loc.numel() == tokens
		and k_cache.dtype == FP8 and v_cache.dtype == FP8 and k_cache.is_contiguous()
		and v_cache.is_contiguous() and tuple(k_cache.shape[-2:]) == (NUM_KV_HEADS, HEAD_DIM)
		and k_cache.shape == v_cache.shape)


@triton.jit
def _ngate(O, QKV, OUT, eps, HQ: tl.constexpr, D: tl.constexpr, W: tl.constexpr, GOFF: tl.constexpr, PDL: tl.constexpr = 0):
	if PDL >= 2:
		tl.extra.cuda.gdc_launch_dependents()
	if PDL >= 1:
		tl.extra.cuda.gdc_wait()
	t = tl.program_id(0)
	h = tl.arange(0, HQ)
	d = tl.arange(0, D)
	off = h[:, None] * D + d[None, :]
	x = tl.load(O + t * (HQ * D) + off).to(tl.float32)
	g = tl.load(QKV + t * W + GOFF + off).to(tl.float32)
	rstd = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
	y = x * rstd[:, None] / (1.0 + tl.exp(-g))
	tl.store(OUT + t * (HQ * D) + off, y.to(tl.bfloat16))


GATE_OFF = 2 * Q_N + 2 * KV_N - Q_N


def _ngate_ok(o, qkv) -> bool:
	return (o.dim() == 2 and tuple(o.shape[1:]) == (Q_N,) and o.dtype == torch.bfloat16 and o.is_contiguous()
		and qkv.dim() == 2 and tuple(qkv.shape) == (o.shape[0], QKV_N) and qkv.dtype == torch.bfloat16
		and qkv.is_contiguous())


def launch_ngate(o, qkv, warps):
	out = torch.empty_like(o)
	_ngate[(o.shape[0],)](o, qkv, out, RMS_EPS, HQ=NUM_Q_HEADS, D=HEAD_DIM, W=QKV_N, GOFF=GATE_OFF,
		num_warps=warps, **_pdl_kw("glue"))
	return out


@triton.jit
def _mad_rows(qkv_ptr, pos_ptr, rope_ptr, NPOS, tok, col, valid, d,
	W_QKV: tl.constexpr, ROPE: tl.constexpr):
	base = qkv_ptr + tok.to(tl.int64)[:, None] * W_QKV + col[:, None]
	x = tl.load(base + d[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16).to(tl.float32)
	inv = tl.rsqrt(tl.sum(x * x, 1) / 64.0 + 1e-5)
	x = x * inv[:, None]
	if ROPE:
		dp = d + 1 - 2 * (d % 2)
		xp = tl.load(base + dp[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16).to(tl.float32) * inv[:, None]
		p = tl.load(pos_ptr + tok, mask=valid, other=0)
		p = tl.minimum(tl.maximum(p, 0), NPOS - 1).to(tl.int64)
		half = d // 2
		cs = tl.load(rope_ptr + p[:, None] * 64 + half[None, :])
		sn = tl.load(rope_ptr + p[:, None] * 64 + 32 + half[None, :])
		sign = (2 * (d % 2) - 1).to(tl.float32)
		x = x * cs + sign[None, :] * xp * sn
	return x


@triton.jit
def _mad_rope_rows(rope_ptr, p, NPOS, d):
	p = tl.minimum(tl.maximum(p, 0), NPOS - 1).to(tl.int64)
	half = d // 2
	cs = tl.load(rope_ptr + p[:, None] * 64 + half[None, :])
	sn = tl.load(rope_ptr + p[:, None] * 64 + 32 + half[None, :])
	return cs, sn


@triton.jit
def _b1_l2(pa, ok, NBYTES: tl.constexpr):
	tl.inline_asm_elementwise("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $3, 0;\n\t"
		"@p prefetch.global.L2 [$1];\n\tmov.u32 $0, $2;\n\t}",
		"=r,l,r,r", [pa, tl.full(pa.shape, NBYTES, tl.int32), ok.to(tl.int32)],
		dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _mad_rows_pre(qkv_ptr, cs, sn, tok, col, valid, d, W_QKV: tl.constexpr, ROPE: tl.constexpr):
	base = qkv_ptr + tok.to(tl.int64)[:, None] * W_QKV + col[:, None]
	x = tl.load(base + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
	inv = tl.rsqrt(tl.sum(x * x, 1) / 64.0 + 1e-5)
	x = x * inv[:, None]
	if ROPE:
		dp = d + 1 - 2 * (d % 2)
		xp = tl.load(base + dp[None, :], mask=valid[:, None], other=0.0).to(tl.float32) * inv[:, None]
		sign = (2 * (d % 2) - 1).to(tl.float32)
		x = x * cs + sign[None, :] * xp * sn
	return x


@triton.jit
def _qcast(x, QF8: tl.constexpr):
	if QF8:
		y = x.to(tl.float8e4nv)
	else:
		y = x.to(tl.float16)
	return y


@triton.jit
def _mad_update(q, k8, v8, ok, sc, m, l, acc, QF8: tl.constexpr):
	if QF8:
		s = tl.dot(q, tl.trans(k8))
	else:
		s = tl.dot(q, tl.trans(k8.to(tl.float16)))
	s = tl.where(ok, s * sc, float("-inf"))
	m_new = tl.maximum(m, tl.max(s, 1))
	alpha = tl.exp2(m - m_new)
	p = tl.exp2(s - m_new[:, None])
	l = l * alpha + tl.sum(p, 1)
	acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v8.to(tl.float16))
	return m_new, l, acc


@triton.jit
def _mad_epilogue(o, g, out_ptr, tok, qh, valid, d, OUT_W: tl.constexpr):
	inv = tl.rsqrt(tl.sum(o * o, 1) / 64.0 + 1e-5)
	y = o * inv[:, None] / (1.0 + tl.exp(-g.to(tl.float32)))
	tl.store(out_ptr + tok.to(tl.int64)[:, None] * OUT_W + qh[:, None] * 64 + d[None, :], y.to(tl.bfloat16),
		mask=valid[:, None])


@triton.jit
def _mad_store_part(wacc_ptr, wml_ptr, slot, r, d, m, l, acc, MP: tl.constexpr):
	tl.store(wacc_ptr + (slot * MP + r)[:, None] * 64 + d[None, :], acc)
	tl.store(wml_ptr + slot * (2 * MP) + r, m)
	tl.store(wml_ptr + slot * (2 * MP) + MP + r, l)


@triton.jit
def _mad_merge(wacc_ptr, wml_ptr, base, s0, SPLITS, r, d, M, LS, A, MP: tl.constexpr, SC1: tl.constexpr,
	STRIDE: tl.constexpr, HP: tl.constexpr):
	s = s0 + tl.arange(0, SC1)
	ok = s < SPLITS
	slot = (base + s).to(tl.int64) * STRIDE + HP
	ml = slot[:, None] * (2 * MP) + r[None, :]
	ms = tl.load(wml_ptr + ml, mask=ok[:, None], other=-1.0e30, cache_modifier=".cg")
	ls = tl.load(wml_ptr + ml + MP, mask=ok[:, None], other=0.0, cache_modifier=".cg")
	aoff = ((slot[:, None] * MP + r[None, :]) * 64)[:, :, None] + d[None, None, :]
	acc = tl.load(wacc_ptr + aoff, mask=ok[:, None, None], other=0.0, cache_modifier=".cg")
	mn = tl.maximum(M, tl.max(ms, 0))
	a = tl.exp2(M - mn)
	w = tl.exp2(ms - mn[None, :])
	LS = LS * a + tl.sum(w * ls, 0)
	A = A * a[:, None] + tl.sum(w[:, :, None] * acc, 0)
	return mn, LS, A


@triton.jit(do_not_specialize=["SPLITS", "MAXP", "WIN", "NPOS"])
def _mad_attn(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, rope_ptr,
	out_ptr, wacc_ptr, wml_ptr, cnt_ptr, SPLITS, MAXP, WIN, NPOS, qk_scale,
	HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, MP: tl.constexpr,
	LP: tl.constexpr, PAGE: tl.constexpr, ROPE: tl.constexpr, BN: tl.constexpr,
	EPI: tl.constexpr, PF: tl.constexpr, LM: tl.constexpr, QF8: tl.constexpr, PDL: tl.constexpr = 0, PDL_E: tl.constexpr = 0):
	if PDL >= 2:
		tl.extra.cuda.gdc_launch_dependents()
	if PDL >= 1 and PDL_E == 0:
		tl.extra.cuda.gdc_wait()
	G: tl.constexpr = HQ // HKV
	NPAIR: tl.constexpr = HKV // 2
	W_QKV: tl.constexpr = (2 * HQ + 2 * HKV) * 64
	ROW: tl.constexpr = HKV * 64
	SC1: tl.constexpr = (63 + MP) // MP
	split = tl.program_id(0)
	bp = tl.program_id(1)
	b = bp // NPAIR
	kh0 = 2 * (bp % NPAIR)
	d = tl.arange(0, 64)
	r = tl.arange(0, MP)
	nn = tl.arange(0, BN)
	rvalid = r < G * L
	rj = tl.minimum(r // G, L - 1)
	tok = b * L + rj
	qh0 = kh0 * G + r % G
	qh1 = qh0 + G

	if PF == 2:
		cw = tl.arange(0, LP)
		ctokw = b * L + tl.minimum(cw, L - 1)
		pq = tl.load(pos_ptr + tok, mask=rvalid, other=0)
		pk = tl.load(pos_ptr + ctokw, mask=cw < L, other=0)
		ksw = tl.load(ks_ptr)
		vsw = tl.load(vs_ptr)
		locw = tl.load(loc_ptr + ctokw, mask=cw < L, other=0).to(tl.int64)
	seq = tl.load(seq_ptr + b)
	lo_b = tl.maximum(seq - WIN + 1, 0)
	row_lo = seq + rj - WIN + 1
	per = tl.cdiv(seq - lo_b, SPLITS)
	chunk = tl.cdiv(per, BN) * BN
	t_lo = lo_b + split * chunk
	t_hi = tl.minimum(t_lo + chunk, seq)
	n_tiles = tl.cdiv(tl.maximum(t_hi - t_lo, 0), BN)
	pt_row = pt_ptr + b.to(tl.int64) * MAXP
	if PF == 1:
		tt = t_lo + nn
		okc = tt < t_hi
		pg = tl.load(pt_row + tt // PAGE, mask=okc, other=0)
		tn = tt + BN
		okn2 = tn < t_hi
		pgn = tl.load(pt_row + tn // PAGE, mask=okn2, other=0)
		off = (pg.to(tl.int64) * PAGE + tt % PAGE)[:, None] * ROW + kh0 * 64 + d[None, :]
		k0 = tl.load(kc_ptr + off, mask=okc[:, None], other=0.0)
		k1 = tl.load(kc_ptr + off + 64, mask=okc[:, None], other=0.0)
		v0 = tl.load(vc_ptr + off, mask=okc[:, None], other=0.0)
		v1 = tl.load(vc_ptr + off + 64, mask=okc[:, None], other=0.0)
	if PF == 2:
		ttw = t_lo + nn
		okw = ttw < t_hi
		pgw = tl.load(pt_row + ttw // PAGE, mask=okw, other=0)
		offw = (pgw.to(tl.int64) * PAGE + ttw % PAGE)[:, None] * ROW + kh0 * 64 + d[None, :]
		k0w = tl.load(kc_ptr + offw, mask=okw[:, None], other=0.0)
		k1w = tl.load(kc_ptr + offw + 64, mask=okw[:, None], other=0.0)
		v0w = tl.load(vc_ptr + offw, mask=okw[:, None], other=0.0)
		v1w = tl.load(vc_ptr + offw + 64, mask=okw[:, None], other=0.0)
		if ROPE:
			csq, snq = _mad_rope_rows(rope_ptr, pq, NPOS, d)
			csk, snk = _mad_rope_rows(rope_ptr, pk, NPOS, d)
		else:
			csq = 0.0
			snq = 0.0
			csk = 0.0
			snk = 0.0

	if PDL >= 1 and PDL_E == 1:
		tl.extra.cuda.gdc_wait()
	if PF == 2:
		q0 = _qcast(_mad_rows_pre(qkv_ptr, csq, snq, tok, qh0 * 64, rvalid, d, W_QKV, ROPE), QF8)
		q1 = _qcast(_mad_rows_pre(qkv_ptr, csq, snq, tok, qh1 * 64, rvalid, d, W_QKV, ROPE), QF8)
	else:
		q0 = _qcast(_mad_rows(qkv_ptr, pos_ptr, rope_ptr, NPOS, tok, qh0 * 64, rvalid, d, W_QKV, ROPE), QF8)
		q1 = _qcast(_mad_rows(qkv_ptr, pos_ptr, rope_ptr, NPOS, tok, qh1 * 64, rvalid, d, W_QKV, ROPE), QF8)
	if EPI != 0:
		gsrc = qkv_ptr + tok.to(tl.int64)[:, None] * W_QKV + (HQ + 2 * HKV) * 64 + d[None, :]
		g0 = tl.load(gsrc + qh0[:, None] * 64, mask=rvalid[:, None], other=0.0)
		g1 = tl.load(gsrc + qh1[:, None] * 64, mask=rvalid[:, None], other=0.0)
	if PF == 2:
		ks = ksw
		vs = vsw
	else:
		ks = tl.load(ks_ptr)
		vs = tl.load(vs_ptr)
	sc = qk_scale * ks
	m0 = tl.full([MP], -1.0e30, tl.float32)
	l0 = tl.zeros([MP], dtype=tl.float32)
	a0 = tl.zeros([MP, 64], dtype=tl.float32)
	m1 = tl.full([MP], -1.0e30, tl.float32)
	l1 = tl.zeros([MP], dtype=tl.float32)
	a1 = tl.zeros([MP, 64], dtype=tl.float32)

	if split == SPLITS - 1:
		c = tl.arange(0, LP)
		cvalid = c < L
		ctok = b * L + tl.minimum(c, L - 1)
		zc = tl.zeros([LP], dtype=tl.int32)
		if PF == 2:
			kn0 = _mad_rows_pre(qkv_ptr, csk, snk, ctok, zc + (HQ + kh0) * 64, cvalid, d, W_QKV, ROPE)
			kn1 = _mad_rows_pre(qkv_ptr, csk, snk, ctok, zc + (HQ + kh0 + 1) * 64, cvalid, d, W_QKV, ROPE)
		else:
			kn0 = _mad_rows(qkv_ptr, pos_ptr, rope_ptr, NPOS, ctok, zc + (HQ + kh0) * 64, cvalid, d, W_QKV, ROPE)
			kn1 = _mad_rows(qkv_ptr, pos_ptr, rope_ptr, NPOS, ctok, zc + (HQ + kh0 + 1) * 64, cvalid, d, W_QKV, ROPE)
		k80 = (kn0 / ks).to(tl.float8e4nv)
		k81 = (kn1 / ks).to(tl.float8e4nv)
		vsrc = qkv_ptr + ctok.to(tl.int64)[:, None] * W_QKV + (HQ + HKV) * 64 + kh0 * 64 + d[None, :]
		v80 = (tl.load(vsrc, mask=cvalid[:, None], other=0.0).to(tl.float32) / vs).to(tl.float8e4nv)
		v81 = (tl.load(vsrc + 64, mask=cvalid[:, None], other=0.0).to(tl.float32) / vs).to(tl.float8e4nv)
		if PF == 2:
			loc = locw
		else:
			loc = tl.load(loc_ptr + ctok, mask=cvalid, other=0).to(tl.int64)
		dst = loc[:, None] * ROW + kh0 * 64 + d[None, :]
		tl.store(kc_ptr + dst, k80, mask=cvalid[:, None])
		tl.store(kc_ptr + dst + 64, k81, mask=cvalid[:, None])
		tl.store(vc_ptr + dst, v80, mask=cvalid[:, None])
		tl.store(vc_ptr + dst + 64, v81, mask=cvalid[:, None])
		okn = cvalid[None, :] & (c[None, :] <= rj[:, None])
		m0, l0, a0 = _mad_update(q0, k80, v80, okn, sc, m0, l0, a0, QF8)
		m1, l1, a1 = _mad_update(q1, k81, v81, okn, sc, m1, l1, a1, QF8)

	if PF == 1:
		for _ in range(0, n_tiles):
			offn = (pgn.to(tl.int64) * PAGE + tn % PAGE)[:, None] * ROW + kh0 * 64 + d[None, :]
			k0n = tl.load(kc_ptr + offn, mask=okn2[:, None], other=0.0)
			k1n = tl.load(kc_ptr + offn + 64, mask=okn2[:, None], other=0.0)
			v0n = tl.load(vc_ptr + offn, mask=okn2[:, None], other=0.0)
			v1n = tl.load(vc_ptr + offn + 64, mask=okn2[:, None], other=0.0)
			t2 = tn + BN
			ok2 = t2 < t_hi
			pg2 = tl.load(pt_row + t2 // PAGE, mask=ok2, other=0)
			vis = okc[None, :] & (tt[None, :] >= row_lo[:, None])
			m0, l0, a0 = _mad_update(q0, k0, v0, vis, sc, m0, l0, a0, QF8)
			m1, l1, a1 = _mad_update(q1, k1, v1, vis, sc, m1, l1, a1, QF8)
			tt = tn
			okc = okn2
			k0 = k0n
			k1 = k1n
			v0 = v0n
			v1 = v1n
			tn = t2
			okn2 = ok2
			pgn = pg2
	else:
		if PF == 2:
			visw = okw[None, :] & (ttw[None, :] >= row_lo[:, None])
			m0, l0, a0 = _mad_update(q0, k0w, v0w, visw, sc, m0, l0, a0, QF8)
			m1, l1, a1 = _mad_update(q1, k1w, v1w, visw, sc, m1, l1, a1, QF8)
		for it in range(PF // 2, n_tiles):
			tt = t_lo + it * BN + nn
			okc = tt < t_hi
			if LM == 1:
				n2 = tl.arange(0, 2 * BN)
				tt2 = t_lo + it * BN + n2 // 2
				ok2 = tt2 < t_hi
				pg2 = tl.load(pt_row + tt2 // PAGE, mask=ok2, other=0)
				off2 = (pg2.to(tl.int64) * PAGE + tt2 % PAGE) * ROW + kh0 * 64 + (n2 % 2) * 64
				kk = tl.load(kc_ptr + off2[:, None] + d[None, :], mask=ok2[:, None], other=0.0)
				vv = tl.load(vc_ptr + off2[:, None] + d[None, :], mask=ok2[:, None], other=0.0)
				k0, k1 = tl.split(tl.permute(tl.reshape(kk, (BN, 2, 64)), (0, 2, 1)))
				v0, v1 = tl.split(tl.permute(tl.reshape(vv, (BN, 2, 64)), (0, 2, 1)))
			else:
				pg = tl.load(pt_row + tt // PAGE, mask=okc, other=0)
				off = (pg.to(tl.int64) * PAGE + tt % PAGE)[:, None] * ROW + kh0 * 64 + d[None, :]
				k0 = tl.load(kc_ptr + off, mask=okc[:, None], other=0.0)
				k1 = tl.load(kc_ptr + off + 64, mask=okc[:, None], other=0.0)
				v0 = tl.load(vc_ptr + off, mask=okc[:, None], other=0.0)
				v1 = tl.load(vc_ptr + off + 64, mask=okc[:, None], other=0.0)
			vis = okc[None, :] & (tt[None, :] >= row_lo[:, None])
			m0, l0, a0 = _mad_update(q0, k0, v0, vis, sc, m0, l0, a0, QF8)
			m1, l1, a1 = _mad_update(q1, k1, v1, vis, sc, m1, l1, a1, QF8)

	if EPI == 2:
		_mad_epilogue(a0 / l0[:, None] * vs, g0, out_ptr, tok, qh0, rvalid, d, HQ * 64)
		_mad_epilogue(a1 / l1[:, None] * vs, g1, out_ptr, tok, qh1, rvalid, d, HQ * 64)
	else:
		slot = (bp * SPLITS + split).to(tl.int64) * 2
		_mad_store_part(wacc_ptr, wml_ptr, slot, r, d, m0, l0, a0, MP)
		_mad_store_part(wacc_ptr, wml_ptr, slot + 1, r, d, m1, l1, a1, MP)
		if EPI == 1:
			tl.debug_barrier()
			arrived = tl.atomic_add(cnt_ptr + bp, 1, sem="acq_rel", scope="gpu")
			if arrived == SPLITS - 1:
				M0 = tl.full([MP], -1.0e30, tl.float32)
				S0 = tl.zeros([MP], dtype=tl.float32)
				A0 = tl.zeros([MP, 64], dtype=tl.float32)
				M1 = tl.full([MP], -1.0e30, tl.float32)
				S1 = tl.zeros([MP], dtype=tl.float32)
				A1 = tl.zeros([MP, 64], dtype=tl.float32)
				for s0 in range(0, SPLITS, SC1):
					M0, S0, A0 = _mad_merge(wacc_ptr, wml_ptr, bp * SPLITS, s0, SPLITS, r, d, M0, S0, A0,
						MP, SC1, 2, 0)
					M1, S1, A1 = _mad_merge(wacc_ptr, wml_ptr, bp * SPLITS, s0, SPLITS, r, d, M1, S1, A1,
						MP, SC1, 2, 1)
				_mad_epilogue(A0 / S0[:, None] * vs, g0, out_ptr, tok, qh0, rvalid, d, HQ * 64)
				_mad_epilogue(A1 / S1[:, None] * vs, g1, out_ptr, tok, qh1, rvalid, d, HQ * 64)
				tl.store(cnt_ptr + bp, 0)


@triton.jit(do_not_specialize=["SPLITS", "MAXP", "WIN", "NPOS"])
def _bd_dec(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, rope_ptr,
	out_ptr, wacc_ptr, wml_ptr, cnt_ptr, SPLITS, MAXP, WIN, NPOS, qk_scale,
	HQ: tl.constexpr, HKV: tl.constexpr, PAGE: tl.constexpr, ROPE: tl.constexpr,
	BN: tl.constexpr, EPI: tl.constexpr, PF: tl.constexpr, QF8: tl.constexpr, PDL: tl.constexpr = 0, PDL_E: tl.constexpr = 0,
	LMS: tl.constexpr = 0):
	if PDL >= 2:
		tl.extra.cuda.gdc_launch_dependents()
	if PDL >= 1 and PDL_E == 0:
		tl.extra.cuda.gdc_wait()
	G: tl.constexpr = HQ // HKV
	MP: tl.constexpr = 2 * G
	NPAIR: tl.constexpr = HKV // 2
	W_QKV: tl.constexpr = (2 * HQ + 2 * HKV) * 64
	ROW: tl.constexpr = HKV * 64
	SC1: tl.constexpr = LMS + (LMS == 0) * ((63 + MP) // MP)
	NTW: tl.constexpr = (PF == 2) * 1 + (PF == 3) * 2 + (PF == 4) * 4
	split = tl.program_id(0)
	bp = tl.program_id(1)
	b = bp // NPAIR
	kh0 = 2 * (bp % NPAIR)
	r = tl.arange(0, MP)
	c = tl.arange(0, 128)
	d = tl.arange(0, 64)
	nn = tl.arange(0, BN)
	hc = c // 64
	dc = c % 64
	sel = (r // G)[:, None] == hc[None, :]
	qcol = (kh0 * G + r) * 64
	b64 = b.to(tl.int64)
	qbase = qkv_ptr + b64 * W_QKV

	if PF >= 2:
		pw = tl.load(pos_ptr + b)
		ksw = tl.load(ks_ptr)
		vsw = tl.load(vs_ptr)
		locw = tl.load(loc_ptr + b)
	seq = tl.load(seq_ptr + b)
	lo_b = tl.maximum(seq - WIN + 1, 0)
	per = tl.cdiv(seq - lo_b, SPLITS)
	chunk = tl.cdiv(per, BN) * BN
	t_lo = lo_b + split * chunk
	t_hi = tl.minimum(t_lo + chunk, seq)
	n_tiles = tl.cdiv(tl.maximum(t_hi - t_lo, 0), BN)
	pt_row = pt_ptr + b64 * MAXP
	if PF == 1:
		tt = t_lo + nn
		okc = tt < t_hi
		pg = tl.load(pt_row + tt // PAGE, mask=okc, other=0)
		tn = tt + BN
		okn2 = tn < t_hi
		pgn = tl.load(pt_row + tn // PAGE, mask=okn2, other=0)
		off = (pg.to(tl.int64) * PAGE + tt % PAGE)[:, None] * ROW + kh0 * 64 + c[None, :]
		kt = tl.load(kc_ptr + off, mask=okc[:, None], other=0.0)
		vt = tl.load(vc_ptr + off, mask=okc[:, None], other=0.0)
	if NTW > 0:
		ttw = t_lo + nn
		okw = ttw < t_hi
		pgw = tl.load(pt_row + ttw // PAGE, mask=okw, other=0)
		if PF >= 3:
			ttw1 = ttw + BN
			okw1 = ttw1 < t_hi
			pgw1 = tl.load(pt_row + ttw1 // PAGE, mask=okw1, other=0)
		if PF >= 4:
			ttw2 = ttw + 2 * BN
			okw2 = ttw2 < t_hi
			pgw2 = tl.load(pt_row + ttw2 // PAGE, mask=okw2, other=0)
			ttw3 = ttw + 3 * BN
			okw3 = ttw3 < t_hi
			pgw3 = tl.load(pt_row + ttw3 // PAGE, mask=okw3, other=0)
		offw = (pgw.to(tl.int64) * PAGE + ttw % PAGE)[:, None] * ROW + kh0 * 64 + c[None, :]
		ktw = tl.load(kc_ptr + offw, mask=okw[:, None], other=0.0)
		vtw = tl.load(vc_ptr + offw, mask=okw[:, None], other=0.0)
		if PF >= 3:
			offw1 = (pgw1.to(tl.int64) * PAGE + ttw1 % PAGE)[:, None] * ROW + kh0 * 64 + c[None, :]
			ktw1 = tl.load(kc_ptr + offw1, mask=okw1[:, None], other=0.0)
			vtw1 = tl.load(vc_ptr + offw1, mask=okw1[:, None], other=0.0)
		if PF >= 4:
			offw2 = (pgw2.to(tl.int64) * PAGE + ttw2 % PAGE)[:, None] * ROW + kh0 * 64 + c[None, :]
			ktw2 = tl.load(kc_ptr + offw2, mask=okw2[:, None], other=0.0)
			vtw2 = tl.load(vc_ptr + offw2, mask=okw2[:, None], other=0.0)
			offw3 = (pgw3.to(tl.int64) * PAGE + ttw3 % PAGE)[:, None] * ROW + kh0 * 64 + c[None, :]
			ktw3 = tl.load(kc_ptr + offw3, mask=okw3[:, None], other=0.0)
			vtw3 = tl.load(vc_ptr + offw3, mask=okw3[:, None], other=0.0)
	if PF == 5:
		ttp = t_lo + tl.arange(0, 256)
		okp = ttp < t_hi
		pgp = tl.load(pt_row + ttp // PAGE, mask=okp, other=0)
		rowp = (pgp.to(tl.int64) * PAGE + ttp % PAGE) * ROW + kh0 * 64
		_b1_l2(kc_ptr + rowp, okp, 2 * 64)
		_b1_l2(vc_ptr + rowp, okp, 2 * 64)
	if PF >= 2:
		if ROPE:
			pw = tl.minimum(tl.maximum(pw, 0), NPOS - 1).to(tl.int64)
			csw = tl.load(rope_ptr + pw * 64 + dc // 2)
			snw = tl.load(rope_ptr + pw * 64 + 32 + dc // 2)

	if PDL >= 1 and PDL_E == 1:
		tl.extra.cuda.gdc_wait()
	xq = tl.load(qbase + qcol[:, None] + dc[None, :], mask=sel, other=0.0).to(tl.float32)
	if PF >= 2:
		lastw = (c < 128) & (split == SPLITS - 1)
		kinw = tl.load(qbase + (HQ + kh0) * 64 + c, mask=lastw, other=0.0)
		vinw = tl.load(qbase + (HQ + HKV + kh0) * 64 + c, mask=lastw, other=0.0)
		if ROPE:
			xpw = tl.load(qbase + qcol[:, None] + (dc + 1 - 2 * (dc % 2))[None, :], mask=sel, other=0.0)
			kpw = tl.load(qbase + (HQ + kh0) * 64 + (c + 1 - 2 * (c % 2)), mask=lastw, other=0.0)
	inv = tl.rsqrt(tl.sum(xq * xq, 1) / 64.0 + 1e-5)
	xq = xq * inv[:, None]
	cs = tl.zeros([128], dtype=tl.float32)
	sn = tl.zeros([128], dtype=tl.float32)
	sg = (2 * (dc % 2) - 1).to(tl.float32)
	if ROPE:
		dp = dc + 1 - 2 * (dc % 2)
		if PF >= 2:
			xp = xpw.to(tl.float32) * inv[:, None]
		else:
			xp = tl.load(qbase + qcol[:, None] + dp[None, :], mask=sel, other=0.0).to(tl.float32) * inv[:, None]
		if PF >= 2:
			cs = csw
			sn = snw
		else:
			p = tl.load(pos_ptr + b)
			p = tl.minimum(tl.maximum(p, 0), NPOS - 1).to(tl.int64)
			cs = tl.load(rope_ptr + p * 64 + dc // 2)
			sn = tl.load(rope_ptr + p * 64 + 32 + dc // 2)
		xq = xq * cs[None, :] + sg[None, :] * xp * sn[None, :]
	q = _qcast(xq, QF8)
	if EPI == 1:
		g64 = tl.load(qbase + (HQ + 2 * HKV) * 64 + qcol[:, None] + d[None, :])
	if EPI == 2:
		gbd = tl.load(qbase + (HQ + 2 * HKV) * 64 + qcol[:, None] + dc[None, :], mask=sel, other=0.0)
	if PF >= 2:
		ks = ksw
		vs = vsw
	else:
		ks = tl.load(ks_ptr)
		vs = tl.load(vs_ptr)
	sc = qk_scale * ks
	m = tl.full([MP], -1.0e30, tl.float32)
	l = tl.zeros([MP], dtype=tl.float32)
	acc = tl.zeros([MP, 128], dtype=tl.float32)

	if split == SPLITS - 1:
		if PF >= 2:
			kin = kinw.to(tl.float32)
		else:
			kin = tl.load(qbase + (HQ + kh0) * 64 + c).to(tl.float32)
		sq = kin * kin
		i0 = tl.rsqrt(tl.sum(tl.where(hc == 0, sq, 0.0), 0) / 64.0 + 1e-5)
		i1 = tl.rsqrt(tl.sum(tl.where(hc == 0, 0.0, sq), 0) / 64.0 + 1e-5)
		ik = tl.where(hc == 0, i0, i1)
		kn = kin * ik
		if ROPE:
			cp = c + 1 - 2 * (c % 2)
			if PF >= 2:
				kp = kpw.to(tl.float32) * ik
			else:
				kp = tl.load(qbase + (HQ + kh0) * 64 + cp).to(tl.float32) * ik
			kn = kn * cs + sg * kp * sn
		k8 = (kn / ks).to(tl.float8e4nv)
		if PF >= 2:
			v8 = (vinw.to(tl.float32) / vs).to(tl.float8e4nv)
		else:
			v8 = (tl.load(qbase + (HQ + HKV + kh0) * 64 + c).to(tl.float32) / vs).to(tl.float8e4nv)
		if PF >= 2:
			loc = locw
		else:
			loc = tl.load(loc_ptr + b)
		dst = loc * ROW + kh0 * 64 + c
		tl.store(kc_ptr + dst, k8)
		tl.store(vc_ptr + dst, v8)
		s_new = tl.sum(q.to(tl.float32) * k8.to(tl.float32)[None, :], 1) * sc
		m_new = tl.maximum(m, s_new)
		alpha = tl.exp2(m - m_new)
		pn = tl.exp2(s_new - m_new)
		l = l * alpha + pn
		acc = acc * alpha[:, None] + pn[:, None] * v8.to(tl.float32)[None, :]
		m = m_new

	if PF == 1:
		for _ in range(0, n_tiles):
			offn = (pgn.to(tl.int64) * PAGE + tn % PAGE)[:, None] * ROW + kh0 * 64 + c[None, :]
			ktn = tl.load(kc_ptr + offn, mask=okn2[:, None], other=0.0)
			vtn = tl.load(vc_ptr + offn, mask=okn2[:, None], other=0.0)
			t2 = tn + BN
			ok2 = t2 < t_hi
			pg2 = tl.load(pt_row + t2 // PAGE, mask=ok2, other=0)
			m, l, acc = _mad_update(q, kt, vt, okc[None, :], sc, m, l, acc, QF8)
			okc = okn2
			kt = ktn
			vt = vtn
			tn = t2
			okn2 = ok2
			pgn = pg2
	else:
		if NTW > 0:
			m, l, acc = _mad_update(q, ktw, vtw, okw[None, :], sc, m, l, acc, QF8)
		if NTW >= 2:
			m, l, acc = _mad_update(q, ktw1, vtw1, okw1[None, :], sc, m, l, acc, QF8)
		if NTW >= 4:
			m, l, acc = _mad_update(q, ktw2, vtw2, okw2[None, :], sc, m, l, acc, QF8)
			m, l, acc = _mad_update(q, ktw3, vtw3, okw3[None, :], sc, m, l, acc, QF8)
		for it in range(NTW, n_tiles):
			tt = t_lo + it * BN + nn
			okc = tt < t_hi
			pg = tl.load(pt_row + tt // PAGE, mask=okc, other=0)
			off = (pg.to(tl.int64) * PAGE + tt % PAGE)[:, None] * ROW + kh0 * 64 + c[None, :]
			kt = tl.load(kc_ptr + off, mask=okc[:, None], other=0.0)
			vt = tl.load(vc_ptr + off, mask=okc[:, None], other=0.0)
			m, l, acc = _mad_update(q, kt, vt, okc[None, :], sc, m, l, acc, QF8)

	if EPI == 2:
		o = tl.where(sel, acc / l[:, None] * vs, 0.0)
		io = tl.rsqrt(tl.sum(o * o, 1) / 64.0 + 1e-5)
		y = o * io[:, None] / (1.0 + tl.exp(-gbd.to(tl.float32)))
		tl.store(out_ptr + b64 * (HQ * 64) + qcol[:, None] + dc[None, :], y.to(tl.bfloat16), mask=sel)
	else:
		slot = (bp * SPLITS + split).to(tl.int64)
		tl.store(wacc_ptr + (slot * MP + r)[:, None] * 64 + dc[None, :], acc, mask=sel)
		tl.store(wml_ptr + slot * (2 * MP) + r, m)
		tl.store(wml_ptr + slot * (2 * MP) + MP + r, l)
		if EPI == 1:
			tl.debug_barrier()
			arrived = tl.atomic_add(cnt_ptr + bp, 1, sem="acq_rel", scope="gpu")
			if arrived == SPLITS - 1:
				MM = tl.full([MP], -1.0e30, tl.float32)
				SS = tl.zeros([MP], dtype=tl.float32)
				AA = tl.zeros([MP, 64], dtype=tl.float32)
				for s0 in range(0, SPLITS, SC1):
					MM, SS, AA = _mad_merge(wacc_ptr, wml_ptr, bp * SPLITS, s0, SPLITS, r, d, MM, SS, AA,
						MP, SC1, 1, 0)
				_mad_epilogue(AA / SS[:, None] * vs, g64, out_ptr, b + 0 * r, kh0 * G + r, r < MP, d, HQ * 64)
				tl.store(cnt_ptr + bp, 0)


@triton.jit(do_not_specialize=["SPLITS"])
def _comb(qkv_ptr, out_ptr, wacc_ptr, wml_ptr, vs_ptr, SPLITS,
	HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, MP: tl.constexpr,
	SC: tl.constexpr, BDL: tl.constexpr, PDL: tl.constexpr = 0, ZQ: tl.constexpr = 0, GSL: tl.constexpr = 0):
	if PDL >= 2:
		tl.extra.cuda.gdc_launch_dependents()
	if PDL >= 1:
		tl.extra.cuda.gdc_wait()
	G: tl.constexpr = HQ // HKV
	NPAIR: tl.constexpr = HKV // 2
	W_QKV: tl.constexpr = (2 * HQ + 2 * HKV) * 64
	t = tl.program_id(0)
	qh = tl.program_id(1)
	b = t // L
	kvh = qh // G
	bp = b * NPAIR + kvh // 2
	if BDL:
		r = qh - (kvh // 2) * (2 * G)
	else:
		r = (t % L) * G + qh % G
	d = tl.arange(0, 64)
	t64 = t.to(tl.int64)
	g = tl.load(qkv_ptr + t64 * W_QKV + (HQ + 2 * HKV) * 64 + qh * 64 + d).to(tl.bfloat16).to(tl.float32)
	if GSL:
		gm = (d >= 0) & (qh >= GSL)
		gp = (qkv_ptr + W_QKV).to(tl.pointer_type(tl.float32)) + (qh - GSL) * 64 + d
		GW: tl.constexpr = (HQ - GSL) * 64
		s0 = tl.load(gp, mask=gm, other=0.0)
		s1 = tl.load(gp + GW, mask=gm, other=0.0)
		s2 = tl.load(gp + 2 * GW, mask=gm, other=0.0)
		s3 = tl.load(gp + 3 * GW, mask=gm, other=0.0)
		s4 = tl.load(gp + 4 * GW, mask=gm, other=0.0)
		s5 = tl.load(gp + 5 * GW, mask=gm, other=0.0)
		s6 = tl.load(gp + 6 * GW, mask=gm, other=0.0)
		s7 = tl.load(gp + 7 * GW, mask=gm, other=0.0)
	vsc = tl.load(vs_ptr)
	si = tl.arange(0, SC)
	M = -1.0e30
	LS = 0.0
	A = tl.zeros([64], dtype=tl.float32)
	for c0 in range(0, SPLITS, SC):
		s = c0 + si
		ok = s < SPLITS
		if BDL:
			slot = (bp * SPLITS + s).to(tl.int64)
		else:
			slot = (bp * SPLITS + s).to(tl.int64) * 2 + kvh % 2
		ms = tl.load(wml_ptr + slot * (2 * MP) + r, mask=ok, other=-1.0e30)
		ls = tl.load(wml_ptr + slot * (2 * MP) + MP + r, mask=ok, other=0.0)
		acc = tl.load(wacc_ptr + (slot * MP + r)[:, None] * 64 + d[None, :], mask=ok[:, None], other=0.0)
		mc = tl.max(ms, 0)
		w = tl.exp2(ms - mc)
		lc = tl.sum(w * ls, 0)
		ac = tl.sum(w[:, None] * acc, 0)
		mn = tl.maximum(M, mc)
		f1 = tl.exp2(M - mn)
		f2 = tl.exp2(mc - mn)
		LS = LS * f1 + lc * f2
		A = A * f1 + ac * f2
		M = mn
	if GSL:
		gs = ((((((s0 + s1) + s2) + s3) + s4) + s5) + s6) + s7
		g = tl.where(gm, gs.to(tl.bfloat16).to(tl.float32), g)
	o = A / LS * vsc
	inv = tl.rsqrt(tl.sum(o * o, 0) / 64.0 + 1e-5)
	y = o * inv / (1.0 + tl.exp(-g))
	tl.store(out_ptr + t64 * (HQ * 64) + qh * 64 + d, y.to(tl.bfloat16))
	if ZQ:
		tl.debug_barrier()
		tl.store(qkv_ptr + t64 * W_QKV + (HQ + 2 * HKV) * 64 + qh * 64 + d, tl.zeros([64], tl.float32))

		if ZQ == 2:
			tl.store(qkv_ptr + t64 * W_QKV + qh * 64 + d, tl.zeros([64], tl.float32))
			if qh % G == 0:
				tl.store(qkv_ptr + t64 * W_QKV + (HQ + kvh) * 64 + d, tl.zeros([64], tl.float32))
				tl.store(qkv_ptr + t64 * W_QKV + (HQ + HKV + kvh) * 64 + d, tl.zeros([64], tl.float32))


@triton.jit(do_not_specialize=["B", "NCTA"])
def _comb2(qkv_ptr, out_ptr, wacc_ptr, wml_ptr, vs_ptr, seq_ptr, B, NCTA,
	HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, BP: tl.constexpr, MP: tl.constexpr,
	SC: tl.constexpr, PDL: tl.constexpr = 0, ZQ: tl.constexpr = 0):
	if PDL >= 2:
		tl.extra.cuda.gdc_launch_dependents()
	if PDL >= 1:
		tl.extra.cuda.gdc_wait()
	G: tl.constexpr = HQ // HKV
	W_QKV: tl.constexpr = (2 * HQ + 2 * HKV) * 64
	t = tl.program_id(0)
	qh = tl.program_id(1)
	b = t // L
	kvh = qh // G
	r = (t % L) * G + qh % G
	d = tl.arange(0, 64)
	t64 = t.to(tl.int64)
	g = tl.load(qkv_ptr + t64 * W_QKV + (HQ + 2 * HKV) * 64 + qh * 64 + d).to(tl.bfloat16).to(tl.float32)
	vsc = tl.load(vs_ptr)
	bi = tl.arange(0, BP)
	sq = tl.load(seq_ptr + bi, mask=bi < B, other=0)
	tiles = tl.where(bi < B, (sq + 8 + 127) // 128, 0)
	T = tl.sum(tiles, 0)
	tsb = tl.sum(tl.where(bi < b, tiles, 0), 0)
	tsb1 = tsb + tl.sum(tl.where(bi == b, tiles, 0), 0)
	cf = tl.minimum(NCTA - 1, ((tsb + 1) * NCTA - 1) // T)
	cl = tl.minimum(NCTA - 1, (tsb1 * NCTA - 1) // T)
	si = tl.arange(0, SC)
	M = -1.0e30
	LS = 0.0
	A = tl.zeros([64], dtype=tl.float32)
	for c0 in range(cf, cl + 1, SC):
		c = c0 + si
		ok = (c <= cl) & ((c + 1) * T // NCTA > c * T // NCTA)
		slot = (c + b).to(tl.int64) * HKV + kvh
		ms = tl.load(wml_ptr + slot * (2 * MP) + r, mask=ok, other=-1.0e30)
		ls = tl.load(wml_ptr + slot * (2 * MP) + MP + r, mask=ok, other=0.0)
		acc = tl.load(wacc_ptr + (slot * MP + r)[:, None] * 64 + d[None, :], mask=ok[:, None], other=0.0)
		mc = tl.max(ms, 0)
		w = tl.exp2(ms - mc)
		lc = tl.sum(w * ls, 0)
		ac = tl.sum(w[:, None] * acc, 0)
		mn = tl.maximum(M, mc)
		f1 = tl.exp2(M - mn)
		f2 = tl.exp2(mc - mn)
		LS = LS * f1 + lc * f2
		A = A * f1 + ac * f2
		M = mn
	o = A / LS * vsc
	inv = tl.rsqrt(tl.sum(o * o, 0) / 64.0 + 1e-5)
	y = o * inv / (1.0 + tl.exp(-g))
	tl.store(out_ptr + t64 * (HQ * 64) + qh * 64 + d, y.to(tl.bfloat16))
	if ZQ:
		tl.debug_barrier()
		tl.store(qkv_ptr + t64 * W_QKV + (HQ + 2 * HKV) * 64 + qh * 64 + d, tl.zeros([64], tl.float32))


LOG2E = 1.4426950408889634


MAD_MAX_SPLITS = 1024


MAD_COUNTERS = 1 << 16


MAD_WINDOW = 2048


MAD_QK_SCALE_FACTOR = 5.4730064863875


MAD_SM_SCALE = 0.125


MAD_TOL = 2e-2


MAD_FIELDS = ("positions", "cache_loc", "seq_lens", "page_table", "k_cache", "v_cache", "k_scale", "v_scale")


ATTN_TUNE_CTX = 80000


ATTN_TUNE_SHAPES = ((False, 8, 32), (False, 8, 16), (False, 1, 32), (False, 1, 16), (False, 1, 1), (False, 8, 1),
	(True, 1, 1), (True, 1, 16), (True, 1, 32), (True, 8, 1), (True, 8, 16), (True, 8, 32))


ATTN_AGENTIC = 0.075


def _mad_pow2(n: int) -> int:
	return 1 << max(0, (int(n) - 1).bit_length())


def _mad_geom(cfg):
	hq, hkv, length = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["q_len"]
	g = hq // hkv
	return g, max(16, _mad_pow2(g * length)), max(16, _mad_pow2(length))


def _mad_view(data, qkv):
	cfg = data["config"]
	batch, length = cfg["batch"], cfg["q_len"]
	if (qkv.dim() != 2 or qkv.shape[0] != batch * length or not qkv.is_contiguous()
		or qkv.dtype not in (torch.bfloat16, torch.float32)):
		return None
	view = {name: data[name] for name in MAD_FIELDS}
	view["qkv"] = qkv.view(batch, length, qkv.shape[1])
	view["config"] = cfg
	return view


def _mad_supported(adata) -> bool:
	cfg = adata["config"]
	hq, hkv, d, length = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["q_len"]
	batch, page, window = cfg["batch"], cfg["page_size"], cfg["window"]
	if d != HEAD_DIM or hkv < 2 or hkv % 2 or hq % hkv or not 1 <= length <= 16 or (hq // hkv) * length > 128:
		return False
	if window and window < length or page < 1 or batch < 1:
		return False
	if batch * (hkv // 2) > 65535:
		return False
	qkv, kc, vc = adata["qkv"], adata["k_cache"], adata["v_cache"]
	if qkv.dtype not in (torch.bfloat16, torch.float32) or tuple(qkv.shape) != (batch, length, (2 * hq + 2 * hkv) * d):
		return False
	if not qkv.is_contiguous():
		return False
	for c in (kc, vc):
		if c.dtype != FP8 or c.dim() != 4 or tuple(c.shape[1:]) != (page, hkv, d) or not c.is_contiguous():
			return False
	if kc.shape != vc.shape:
		return False
	pt = adata["page_table"]
	if pt.dtype != torch.int32 or pt.dim() != 2 or pt.shape[0] != batch or not pt.is_contiguous():
		return False
	for name, dt, n in (("positions", torch.int64, batch * length), ("cache_loc", torch.int64, batch * length),
		("seq_lens", torch.int32, batch), ("k_scale", torch.float32, 1),
		("v_scale", torch.float32, 1)):
		t = adata[name]
		if t.dtype != dt or t.numel() != n or not t.is_contiguous():
			return False
	return True


def _mad_plan_ok(cfg, plan) -> bool:
	g = cfg["num_q_heads"] // cfg["num_kv_heads"]
	if int(plan["pf"]) not in ((0, 1, 2, 3, 4, 5) if plan["kern"] == "bd" else (0, 1, 2)):
		return False
	if plan["kern"] == "bd":
		return (cfg["q_len"] == 1 and 16 <= 2 * g <= 128 and _mad_pow2(2 * g) == 2 * g
			and int(plan["lm"]) in (0, 1, 2, 4, 8, 16))
	if plan["kern"] == "mad":
		return not (plan["lm"] and plan["pf"])
	if str(plan["kern"]).startswith("vf"):
		return _vf_ok(cfg, plan)
	if plan["kern"] == "fd":
		return _fd_ok(cfg, plan)
	return False


def _mad_family(cfg, plan):
	return (plan["kern"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["q_len"], cfg["page_size"],
		bool(cfg["window"]), bool(cfg["rope_theta"]), plan["bn"], plan["warps"], plan["stages"], plan["epi"],
		plan["pf"], plan["lm"], plan["qf8"])


def _mad_fam_name(fam) -> str:
	kern, hq, hkv, length, page, win, rope, bn, warps, stages, epi, pf, lm, qf8 = fam
	return (f"{kern}{'sw' if win else 'fu'}{hq}/{hkv}L{length}p{page}b{bn}w{warps}s{stages}e{epi}"
		f"{'P' if pf == 1 else ('L2' if pf == 5 else ('W' + ('' if pf == 2 else str(1 << (pf - 2))) if pf else ''))}{('M' + str(lm)) if lm and kern == 'bd' else ('S' if lm else '')}"
		f"{'8' if qf8 else ''}")


def _mad_plan_name(plan) -> str:
	pf, lm = plan['pf'], plan['lm']
	return (f"{plan['kern']}b{plan['bn']}w{plan['warps']}s{plan['stages']}e{plan['epi']}"
		f"{'P' if pf == 1 else ('L2' if pf == 5 else ('W' + ('' if pf == 2 else str(1 << (pf - 2))) if pf else ''))}"
		f"{('M' + str(lm)) if lm and plan['kern'] == 'bd' else ('S' if lm else '')}{'8' if plan['qf8'] else ''}x{plan['splits']}")


def _mad_mk(kern, bn, warps, stages, epi, splits, pf=1, lm=0, qf8=0):
	return {"kern": kern, "bn": bn, "warps": warps, "stages": stages, "epi": epi, "splits": splits,
		"pf": pf, "lm": lm, "qf8": qf8}


def _mad_comb_sc(splits: int) -> int:
	return 64 if splits <= 64 else 256


def _mad_shape_key(cfg, max_keys: int):
	return (bool(cfg["window"]), cfg["q_len"], cfg["batch"], cfg["page_size"], cfg["num_q_heads"],
		cfg["num_kv_heads"], int(round(math.log2(max(2, max_keys)))))


def launch_mad(state, adata, plan):
	cfg = adata["config"]
	if str(plan["kern"]).startswith("vf"):
		return launch_vf(state, adata, plan)
	if plan["kern"] == "fd":
		return launch_fd(state, adata, plan)
	batch, length, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
	g, mp, lp = _mad_geom(cfg)
	npair = hkv // 2
	kern = plan["kern"]
	splits, epi = int(plan["splits"]), int(plan["epi"])
	if (not 1 <= splits <= MAD_MAX_SPLITS or (epi == 2 and splits != 1) or epi not in (0, 1, 2)
		or not _mad_plan_ok(cfg, plan)):
		raise ValueError(f"bad attention plan {plan}")
	if kern == "bd":
		mp = 2 * g
		slots = batch * npair * splits
	else:
		slots = batch * npair * splits * 2
	qkv = adata["qkv"]
	dev = qkv.device
	out = torch.empty((batch, length, hq * HEAD_DIM), dtype=torch.bfloat16, device=dev)
	dummy_f32, cnt = state["dummy_f32"], state["dummy_i32"]
	if epi == 2:
		wacc = wml = dummy_f32
	else:
		wacc = torch.empty(slots * mp * HEAD_DIM, dtype=torch.float32, device=dev)
		wml = torch.empty(slots * 2 * mp, dtype=torch.float32, device=dev)
	if epi == 1:
		cnt = state["mad"]["cnt"]
		if cnt is None or batch * npair > cnt.numel():
			raise ValueError("too many (request, pair) tiles for the counter buffer")
	rope = state["cos_sin"] if cfg["rope_theta"] else dummy_f32
	window = cfg["window"]
	pt = adata["page_table"]
	qk_scale = float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E
	args = (qkv, adata["positions"], adata["cache_loc"], adata["seq_lens"], pt, adata["k_cache"], adata["v_cache"],
		adata["k_scale"], adata["v_scale"], rope, out, wacc, wml, cnt,
		splits, pt.shape[1], window if window else (1 << 30), rope.shape[0], qk_scale)
	if kern == "bd":
		state["mad"]["last_k"] = _bd_dec[(splits, batch * npair)](
			*args, HQ=hq, HKV=hkv, PAGE=cfg["page_size"], ROPE=bool(cfg["rope_theta"]), BN=plan["bn"], EPI=epi,
			PF=int(plan["pf"]), QF8=int(plan["qf8"]), num_warps=plan["warps"], num_stages=plan["stages"], **_pdl_kw("attn_e"),
			**({"LMS": int(plan["lm"])} if plan["lm"] else {}))
	else:
		state["mad"]["last_k"] = _mad_attn[(splits, batch * npair)](
			*args, HQ=hq, HKV=hkv, L=length, MP=mp, LP=lp, PAGE=cfg["page_size"], ROPE=bool(cfg["rope_theta"]),
			BN=plan["bn"], EPI=epi, PF=int(plan["pf"]), LM=int(plan["lm"]), QF8=int(plan["qf8"]),
			num_warps=plan["warps"], num_stages=plan["stages"], **_pdl_kw("attn_e"))
	if epi == 0:
		sc = _mad_comb_sc(splits)
		_comb[(batch * length, hq)](qkv, out, wacc, wml, adata["v_scale"], splits,
			HQ=hq, HKV=hkv, L=length, MP=mp, SC=sc, BDL=int(kern == "bd"), GSL=_bal_gsl(qkv),
			num_warps=4 if sc <= 64 else 8, num_stages=1, **_pdl_kw("attn"))
	return out


ROB_MIN_LK = 14


def _rob_scored_keys():
	return {(bool(w), l, b, 1, NUM_Q_HEADS, NUM_KV_HEADS, int(round(math.log2(max(2, _mad_tune_max_pages(b, l))))))
		for w, l, b in ATTN_TUNE_SHAPES}


def _rob_near(mad, key):
	win, length, batch, page, hq, hkv, lk = key
	if lk < ROB_MIN_LK or batch < 1:
		return None
	scored = mad.get("rob_scored")
	if scored is None:
		scored = mad["rob_scored"] = _rob_scored_keys()
	if key in scored:
		return None
	best = None
	for k in scored:
		if k in mad["plans"] and k[0] == win and k[1] == length and k[3] == page and k[4] == hq and k[5] == hkv:
			d = (abs(math.log2(batch) - math.log2(k[2])), -k[2], abs(lk - k[6]))
			if best is None or d < best[0]:
				best = (d, k)
	return None if best is None else mad["plans"][best[1]]


def _mad_plan(state, data, qkv):
	mad = state["mad"]
	if not mad["plans"]:
		return None
	adata = _mad_view(data, qkv)
	if adata is None or not _mad_supported(adata):
		return None
	cfg = data["config"]
	key = _mad_shape_key(cfg, adata["page_table"].shape[1] * cfg["page_size"])
	plan = mad["plans"][key] if key in mad["plans"] else _rob_near(mad, key)
	if plan is None or not _mad_plan_ok(cfg, plan) or _mad_family(cfg, plan) not in mad["valid"]:
		return None
	if plan["epi"] == 1 and (mad["cnt"] is None or cfg["batch"] * (cfg["num_kv_heads"] // 2) > mad["cnt"].numel()):
		return None
	return adata, plan


VF_CUDA_SRC = r"""#define VF5_SYM(n) okc_r7vf_##n

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define OKC_DEV __device__ __forceinline__

namespace vf5 {

struct Params {
  const uint8_t* q8;
  const uint8_t* kc;
  const uint8_t* vc;
  const int* seqlens;
  const int* pt;
  const float* ks;
  float* wacc;
  float* wml;
  int maxp, splits, page, win;
  float qk_scale;
  int* cnt;
  const uint16_t* qkv;
  uint16_t* out;
  const float* vs;
  int chunk;
};

OKC_DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OKC_DEV void cp16(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
OKC_DEV uint64_t pol_ef() { uint64_t q; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(q)); return q; }
OKC_DEV void cp16h(uint32_t dst, const void* src, int sz, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(sz), "l"(pol) : "memory");
}
OKC_DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> OKC_DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
OKC_DEV void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
OKC_DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
OKC_DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> OKC_DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
OKC_DEV void reg_fence(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
OKC_DEV void reg_fence4(uint32_t* r) {
  asm volatile("" : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]) :: "memory");
}
OKC_DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
OKC_DEV void cvt4(uint32_t x, uint32_t& y0, uint32_t& y1) {
  asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.rn.f16x2.e4m3x2 %0, lo;\ncvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
      : "=r"(y0), "=r"(y1) : "r"(x));
}
OKC_DEV uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
OKC_DEV uint32_t hadd2(uint32_t a, uint32_t b) {
  uint32_t r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
OKC_DEV float h2sum(uint32_t a) {
  __half2 h = *reinterpret_cast<__half2*>(&a); float2 f = __half22float2(h); return f.x + f.y;
}
OKC_DEV uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
OKC_DEV void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
OKC_DEV uint64_t mk_desc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t sw) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)((lbo >> 4) & 0x3FFF) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFF) << 32;
  d |= (uint64_t)sw << 62;
  return d;
}
OKC_DEV int ld_nc32(const int* p) {
  int v; asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
OKC_DEV void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
OKC_DEV void griddep_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
template <int N> OKC_DEV void wgmma_q(float* d, uint64_t ad, uint64_t bd, int sd);
}
namespace vf5 {

OKC_DEV void wgmma_ss64(float* d, uint64_t adesc, uint64_t bdesc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
template <> OKC_DEV void wgmma_q<64>(float* d, uint64_t ad, uint64_t bd, int sd) { wgmma_ss64(d, ad, bd, sd); }

OKC_DEV void wgmma_pv(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
}
namespace vf5 {


OKC_DEV float x1_div(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
OKC_DEV uint32_t x1_e4(float lo, float hi) {
  unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
template <int E>
OKC_DEV void x1_row(uint32_t src, uint32_t rp, int l, float* y) {
  float x[E], c[E / 2], s[E / 2], q[E / 2];
  uint32_t w[E / 2];
  if constexpr (E == 16) {
    const uint4 a = lds128(src + l * 32), b = lds128(src + l * 32 + 16);
    const uint4 c0 = lds128(rp + l * 32), c1 = lds128(rp + l * 32 + 16), s0 = lds128(rp + 128 + l * 32), s1 = lds128(rp + 144 + l * 32);
    const uint32_t t[24] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w,
                            s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) { w[k] = t[k]; c[k] = __uint_as_float(t[8 + k]); s[k] = __uint_as_float(t[16 + k]); }
  } else {
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w[0]) : "r"(src + l * 4));
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(c[0]) : "r"(rp + l * 4));
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(s[0]) : "r"(rp + 128 + l * 4));
  }
#pragma unroll
  for (int k = 0; k < E / 2; ++k) {
    x[2 * k] = __uint_as_float(w[k] << 16);
    x[2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u);
    q[k] = __fmaf_rn(x[2 * k], x[2 * k], __fmul_rn(x[2 * k + 1], x[2 * k + 1]));
  }
#pragma unroll
  for (int d = 1; d < E / 2; d <<= 1)
#pragma unroll
    for (int k = 0; k < E / 2; k += 2 * d) q[k] = __fadd_rn(q[k], q[k + d]);
  float a = q[0];
#pragma unroll
  for (int o = 32 / E; o >= 1; o >>= 1) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, o));
  float inv;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(__fadd_rn(x1_div(a, 64.f), 1e-5f)));
#pragma unroll
  for (int k = 0; k < E / 2; ++k) {
    const float u = __fmul_rn(inv, x[2 * k]), v = __fmul_rn(inv, x[2 * k + 1]);
    y[2 * k] = __fmaf_rn(u, c[k], -__fmul_rn(v, s[k]));
    y[2 * k + 1] = __fmaf_rn(v, c[k], __fmul_rn(u, s[k]));
  }
}
OKC_DEV uint32_t x1_bf(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
OKC_DEV void x1_put(uint32_t stg, int tid, const float4* x) {
#pragma unroll
  for (int m = 0; m < 5; ++m) {
    const int u = tid + 128 * m;
    const float4 a = x[2 * m], c = x[2 * m + 1];
    sts128(m < 4 ? stg + (u >> 3) * 128 + (u & 7) * 16 : stg + 10240 + (tid >> 3) * 128 + (tid & 7) * 16,
           make_uint4(x1_bf(a.x, a.y), x1_bf(a.z, a.w), x1_bf(c.x, c.y), x1_bf(c.z, c.w)));
  }
}
template <int XM>
OKC_DEV void x1_stage(const Params& p, uint32_t stg, int b, int h, int tid, float4* x1f) {
  if constexpr ((XM & 16) != 0) {
    const float* qf = reinterpret_cast<const float*>(p.qkv) + (long long)b * 8 * 2304;
#pragma unroll
    for (int m = 0; m < 5; ++m) {
      const int u = tid + 128 * m, r = u >> 3;
      const float4* s = reinterpret_cast<const float4*>(m < 4 ? qf + (r >> 3) * 2304 + (h * 8 + (r & 7)) * 64 + (u & 7) * 8
                                                         : qf + ((tid >> 3) & 7) * 2304 + (16 + (tid >> 6) * 2 + h) * 64 + (tid & 7) * 8);
      x1f[2 * m] = __ldcg(s);
      x1f[2 * m + 1] = __ldcg(s + 1);
    }
  } else {
    const uint8_t* qk = reinterpret_cast<const uint8_t*>(p.qkv) + (long long)b * 8 * 4608;
  #pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int u = tid + 128 * m, r = u >> 3, c = u & 7;
      cp16(stg + r * 128 + c * 16, qk + (r >> 3) * 4608 + (h * 8 + (r & 7)) * 128 + c * 16, 16);
    }
    cp16(stg + 10240 + (tid >> 3) * 128 + (tid & 7) * 16, qk + ((tid >> 3) & 7) * 4608 + (16 + (tid >> 6) * 2 + h) * 128 + (tid & 7) * 16, 16);
  }
  if (tid < 4) cp16(stg + 12288 + tid * 16, reinterpret_cast<const long long*>(p.cnt) + b * 8 + tid * 2, 16);
}
OKC_DEV void x1_rope(const Params& p, uint32_t stg, int tid, long long ps) {
  ps = ps < 0 ? 0 : (ps >= p.page ? (long long)p.page - 1 : ps);
  cp16(stg + 8192 + (tid >> 4) * 256 + (tid & 15) * 16, reinterpret_cast<const uint8_t*>(p.out) + ps * 256 + (tid & 15) * 16, 16);
}
OKC_DEV void x1_prep(const Params& p, uint32_t stg, uint32_t q_base, uint8_t* qg, int b, int h, int tid, int k_lo,
                     int k_hi, float ks, float vs) {
#pragma unroll
  for (int ps = 0; ps < 2; ++ps) {
    const int r = ps * 32 + (tid >> 2), l = tid & 3;
    float y[16];
    x1_row<16>(stg + r * 128, stg + 8192 + (r >> 3) * 256, l, y);
    uint32_t v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = x1_e4(y[4 * k], y[4 * k + 1]) | (x1_e4(y[4 * k + 2], y[4 * k + 3]) << 16);
    if (qg != nullptr) *reinterpret_cast<uint4*>(qg + (((long long)b * 8 + (r >> 3)) * 16 + h * 8 + (r & 7)) * 64 + l * 16) = make_uint4(v[0], v[1], v[2], v[3]);
    else sts128(q_base + r * 64 + ((l ^ ((r >> 1) & 3)) << 4), make_uint4(v[0], v[1], v[2], v[3]));
  }
  if (k_lo >= k_hi) return;
#pragma unroll
  for (int ps = 0; ps < 2; ++ps) {
    const int tk = ps * 4 + (tid >> 5), l = tid & 31;
    float y[2];
    x1_row<2>(stg + 10240 + tk * 128, stg + 8192 + tk * 256, l, y);
    long long lo;
    asm volatile("ld.shared.b64 %0, [%1];" : "=l"(lo) : "r"(stg + 12288 + tk * 8));
    if (tk >= k_lo && tk < k_hi && lo >= 0 && lo < p.chunk)
      *reinterpret_cast<unsigned short*>((uint8_t*)p.kc + lo * 128 + h * 64 + l * 2) = x1_e4(x1_div(y[0], ks), x1_div(y[1], ks));
  }
  const int tk = tid >> 4, d0 = (tid & 15) * 4;
  long long lo;
  uint32_t w0, w1;
  asm volatile("ld.shared.b64 %0, [%1];" : "=l"(lo) : "r"(stg + 12288 + tk * 8));
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(stg + 11264 + tk * 128 + d0 * 2));
  if (tk >= k_lo && tk < k_hi && lo >= 0 && lo < p.chunk)
    *reinterpret_cast<uint32_t*>((uint8_t*)p.vc + lo * 128 + h * 64 + d0) =
        x1_e4(x1_div(__uint_as_float(w0 << 16), vs), x1_div(__uint_as_float(w0 & 0xffff0000u), vs)) |
        (x1_e4(x1_div(__uint_as_float(w1 << 16), vs), x1_div(__uint_as_float(w1 & 0xffff0000u), vs)) << 16);
}

template <int HT> OKC_DEV void cpk(uint32_t dst, const void* src, int sz) {
  if (HT) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
  else cp16(dst, src, sz);
}

template <int BN, int ST, int NV, int PAGE1, int MINB, int LAZY, int DEC, int MRG, int HT = 0, int XM = 0, int PW = 0>
__global__ void __launch_bounds__(128, MINB) vf5_attn(const Params p) {
  constexpr int PVW = 0;
  constexpr int L = 8, HQ = 16, G = 8;
  constexpr int KB = BN * 64;
  constexpr int VB = BN * 128;
  constexpr int NA = BN / 2;
  constexpr int KPT = BN / 32;
  constexpr int NK = BN / 16;
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  const uint32_t v16_base = smem_u32(sm);
  const uint32_t ks_base = v16_base + NV * VB;
  const uint32_t v8_base = ks_base + ST * KB;
  const uint32_t q_base = v8_base + ST * KB;
  int h = blockIdx.x, split = blockIdx.y, b = blockIdx.z;
  if constexpr ((XM & 8) != 0) {
    const int x1L = blockIdx.x + 2 * (blockIdx.y + gridDim.y * blockIdx.z), x1N = 2 * gridDim.z;
    h = (x1L % x1N) & 1;
    split = x1L / x1N;
    b = (x1L % x1N) >> 1;
  }
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  long long x1ps = 0;
  float x1ks = 0.f, x1vs = 0.f;
  if constexpr ((XM & 4) != 0) { x1ps = reinterpret_cast<const long long*>(p.q8)[b * L + (tid >> 4)]; x1ks = __ldg(p.ks); x1vs = __ldg(p.vs); }
  const int seq0 = __ldg(p.seqlens + b);
  float4 x1f[10];
  if constexpr ((XM & 4) != 0) x1_stage<XM>(p, v16_base, b, h, tid, x1f);
  const int seqt = seq0 + L;
  const int lo = p.win > 0 ? max(seq0 - p.win + 1, 0) : 0;
  int chunk, nsp;
  if (MRG == 2) {
    int tot = 0, mx = 0;
    for (int i2 = lane; i2 < (int)gridDim.z; i2 += 32) {
      const int s0 = __ldg(p.seqlens + i2);
      const int k2 = s0 + L - (p.win > 0 ? max(s0 - p.win + 1, 0) : 0);
      tot += k2;
      mx = max(mx, k2);
    }
#pragma unroll
    for (int o2 = 16; o2 >= 1; o2 >>= 1) {
      tot += __shfl_xor_sync(0xffffffffu, tot, o2);
      mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
    }
    const int nom = (int)gridDim.z * p.chunk;
    int c0 = (tot + nom - 1) / nom;
    c0 = max(c0, (mx + (int)gridDim.y - 1) / (int)gridDim.y);
    chunk = (c0 + BN - 1) / BN * BN;
    nsp = (seqt - lo + chunk - 1) / chunk;
  } else if (MRG) {
    chunk = p.chunk;
    nsp = (seqt - lo + chunk - 1) / chunk;
    if (split >= nsp) return;
  } else {
    const int per = (seqt - lo + p.splits - 1) / p.splits;
    chunk = (per + BN - 1) / BN * BN;
    nsp = p.splits;
  }
  const int t_lo = lo + split * chunk;
  const int t_hi = min(t_lo + chunk, seqt);
  const int ntile = t_hi > t_lo ? (t_hi - t_lo + BN - 1) / BN : 0;
  const int* ptb = p.pt + (long long)b * p.maxp;
  const int lkey = tid >> 2, lc = tid & 3;
  const uint32_t kdst = ks_base + lkey * 64 + ((lc ^ ((lkey >> 1) & 3)) << 4);
  const uint32_t v8a = v8_base + lkey * 64 + lc * 16;
  const uint32_t v16a = v16_base + lkey * 128 + (((2 * lc) ^ (lkey & 7)) << 4);
  const uint32_t v16b = v16_base + lkey * 128 + (((2 * lc + 1) ^ (lkey & 7)) << 4);
  const uint8_t* kbase = p.kc + h * 64 + lc * 16;
  const uint8_t* vbase = p.vc + h * 64 + lc * 16;

  int pg[KPT];
  auto fetch_pg = [&](int tile) {
#pragma unroll
    for (int m = 0; m < KPT; ++m) {
      const int t = t_lo + tile * BN + lkey + 32 * m;
      if (t < t_hi) pg[m] = PAGE1 ? ld_nc32(ptb + t) : ld_nc32(ptb + t / p.page) * p.page + t % p.page;
      else pg[m] = -1;
    }
  };
  auto issue = [&](int st) {
#pragma unroll
    for (int m = 0; m < KPT; ++m) {
      const bool ok = pg[m] >= 0;
      const long long off = ok ? (long long)pg[m] * 128 : 0;
      cpk<HT>(kdst + st * KB + m * 2048, kbase + off, ok ? 16 : 0);
      cpk<HT>(v8a + st * KB + m * 2048, vbase + off, ok ? 16 : 0);
    }
  };

  if constexpr (!(XM & 4) && !(PW & 1)) {
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const int q = tid + 128 * m, r = q >> 2, c = q & 3;
    const uint8_t* src = p.q8 + ((long long)(b * L + (r >> 3)) * HQ + h * G + (r & 7)) * 64 + c * 16;
    cp16(q_base + r * 64 + ((c ^ ((r >> 1) & 3)) << 4), src, 16);
  }
  }
  const float sc = p.qk_scale * __ldg(p.ks);
  float o[32];
  if constexpr (!(XM & 4)) {
#pragma unroll
  for (int i = 0; i < 32; ++i) { o[i] = 0.f; reg_fence(o[i]); }
  }
  float mA = -1.0e30f, mB = -1.0e30f, lA = 0.f, lB = 0.f;
  const int jA = 2 * w, jB = 2 * w + 1;
  uint32_t pa[NK][4];
  if constexpr (!(XM & 4)) {
#pragma unroll
  for (int kk = 0; kk < NK; ++kk) { pa[kk][0] = pa[kk][1] = pa[kk][2] = pa[kk][3] = 0u; reg_fence4(pa[kk]); }
  }
  const uint64_t qd0 = mk_desc(q_base, 16, 512, 2);
  const uint64_t kd0 = mk_desc(ks_base, 16, 512, 2);
  const uint64_t vd0 = mk_desc(v16_base, 16, 1024, 1);

  int x1tn = 1 << 30;
  if constexpr ((XM & 4) != 0) {
    const int x1lo = max(t_lo, seq0), x1hi = min(t_hi, seqt);
    x1tn = x1hi > x1lo ? (x1lo - t_lo) / BN : (1 << 30);
    const bool x1e = ntile > 0 && x1tn < ST - 1;
    auto x1pre = [&](bool early) {
      {
        if constexpr ((XM & 16) != 0) x1_put(v16_base, tid, x1f);
        if (early) cp_wait<0>(); else cp_wait<ST - 1>();
        __syncthreads();
        x1_prep(p, v16_base, q_base, nullptr, b, h, tid, x1lo - seq0, x1hi - seq0, x1ks, x1vs);
        if (early) __threadfence();
        __syncthreads();
      }
    };
    if (x1e) { x1_rope(p, v16_base, tid, x1ps); cp_commit(); x1pre(true); }
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
      if (s < ntile) {
        fetch_pg(s);
        if (s == 0) {
          if (!x1e) { x1_rope(p, v16_base, tid, x1ps); cp_commit(); }
        }
        issue(s);
      }
      cp_commit();
    }
    if (ST - 1 < ntile) fetch_pg(ST - 1);
    if (ntile > 0 && !x1e) x1pre(false);
#pragma unroll
    for (int i = 0; i < 32; ++i) { o[i] = 0.f; reg_fence(o[i]); }
#pragma unroll
    for (int kk = 0; kk < NK; ++kk) { pa[kk][0] = pa[kk][1] = pa[kk][2] = pa[kk][3] = 0u; reg_fence4(pa[kk]); }
  } else {
    if constexpr ((PW & 1) != 0) {
      const bool pn = ntile > 0 && t_lo + (ST - 1) * BN > seq0;
#pragma unroll
      for (int s = 0; s < ST - 1; ++s) {
        if (s < ntile && t_lo + (s + 1) * BN <= seq0) { fetch_pg(s); issue(s); }
        cp_commit();
      }
      if (!pn && ST - 1 < ntile) fetch_pg(ST - 1);
      griddep_wait();
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int q = tid + 128 * m, r = q >> 2, c = q & 3;
        const uint8_t* src = p.q8 + ((long long)(b * L + (r >> 3)) * HQ + h * G + (r & 7)) * 64 + c * 16;
        cp16(q_base + r * 64 + ((c ^ ((r >> 1) & 3)) << 4), src, 16);
      }
      if (pn) {
#pragma unroll
        for (int s = 0; s < ST - 1; ++s) {
          if (s < ntile && t_lo + (s + 1) * BN > seq0) { fetch_pg(s); issue(s); }
        }
        if (ST - 1 < ntile) fetch_pg(ST - 1);
      }
      cp_commit();
    } else {
#pragma unroll
      for (int s = 0; s < ST - 1; ++s) {
        if (s < ntile) { fetch_pg(s); issue(s); }
        cp_commit();
      }
      if (ST - 1 < ntile) fetch_pg(ST - 1);
    }
  }

  int st = 0, buf = 0;
  auto issue_next = [&](int i) {
    const int nx = i + ST - 1;
    int sn = st - 1;
    if (sn < 0) sn += ST;
    if (nx < ntile) issue(sn);
    cp_commit();
    if (nx + 1 < ntile) fetch_pg(nx + 1);
  };
  for (int i = 0; i < ntile; ++i) {
    if (NV == 1) wg_wait<0>();
    if constexpr ((XM & 4) != 0) {
      if (i + ST - 1 == x1tn) __threadfence();
    }
    if constexpr ((PW & 1) != 0) {
      if (i == 0) cp_wait<0>(); else cp_wait<ST - 2>();
    } else cp_wait<ST - 2>();
    if (NV < 3) {
      __syncthreads();
      issue_next(i);
    }
#pragma unroll
    for (int m = 0; m < KPT; ++m) {
      const uint4 x = lds128(v8a + st * KB + m * 2048);
      uint4 y0, y1;
      cvt4(x.x, y0.x, y0.y); cvt4(x.y, y0.z, y0.w); cvt4(x.z, y1.x, y1.y); cvt4(x.w, y1.z, y1.w);
      sts128(v16a + buf * VB + m * 4096, y0);
      sts128(v16b + buf * VB + m * 4096, y1);
    }
    fence_async();
    __syncthreads();
    if (NV == 3) issue_next(i);
    float s[NA];
    {
      const uint64_t kd = kd0 + (uint64_t)((st * KB) >> 4);
      wg_fence();
      wgmma_q<BN>(s, qd0, kd, 0);
      wgmma_q<BN>(s, qd0 + 2, kd + 2, 1);
      wg_commit();
      wg_wait<0>();
    }
#pragma unroll
    for (int e = 0; e < NA; ++e) reg_fence(s[e]);
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);
    if (!PVW) {
#pragma unroll
      for (int kk = 0; kk < NK; ++kk) reg_fence4(pa[kk]);
    }
    const int tb = t_lo + i * BN;
    if ((tb + BN > t_hi) || (tb + BN - 1 > seq0) || (p.win > 0 && tb < seq0 + L - p.win)) {
#pragma unroll
      for (int e = 0; e < NA; ++e) {
        const int pos = tb + (e >> 2) * 8 + 2 * t4 + (e & 1);
        const int j = (e & 2) ? jB : jA;
        const bool vis = pos < t_hi && pos <= seq0 + j && (p.win <= 0 || pos > seq0 + j - p.win);
        if (!vis) s[e] = -INFINITY;
      }
    }
    float mxA, mxB;
    {
      float ta[NA / 4], tb2[NA / 4];
#pragma unroll
      for (int e = 0; e < NA; e += 4) { ta[e / 4] = fmaxf(s[e], s[e + 1]); tb2[e / 4] = fmaxf(s[e + 2], s[e + 3]); }
#pragma unroll
      for (int w2 = NA / 8; w2 >= 1; w2 /= 2) {
#pragma unroll
        for (int k = 0; k < w2; ++k) { ta[k] = fmaxf(ta[k], ta[k + w2]); tb2[k] = fmaxf(tb2[k], tb2[k + w2]); }
      }
      mxA = ta[0]; mxB = tb2[0];
    }
    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
    const float cA = mxA * sc, cB = mxB * sc;
    uint32_t hA = 0u, hB = 0u;
    auto exps = [&]() {
      const float nmA = -mA, nmB = -mB;
#pragma unroll
      for (int kk = 0; kk < NK; ++kk) {
        const int e = 8 * kk;
        pa[kk][0] = pack_h2(ex2(fmaf(s[e + 0], sc, nmA)), ex2(fmaf(s[e + 1], sc, nmA)));
        pa[kk][1] = pack_h2(ex2(fmaf(s[e + 2], sc, nmB)), ex2(fmaf(s[e + 3], sc, nmB)));
        pa[kk][2] = pack_h2(ex2(fmaf(s[e + 4], sc, nmA)), ex2(fmaf(s[e + 5], sc, nmA)));
        pa[kk][3] = pack_h2(ex2(fmaf(s[e + 6], sc, nmB)), ex2(fmaf(s[e + 7], sc, nmB)));
        if (kk == 0) {
          hA = hadd2(pa[0][0], pa[0][2]);
          hB = hadd2(pa[0][1], pa[0][3]);
        } else {
          hA = hadd2(hA, hadd2(pa[kk][0], pa[kk][2]));
          hB = hadd2(hB, hadd2(pa[kk][1], pa[kk][3]));
        }
      }
    };
    if (DEC && LAZY) exps();
    const bool upd = LAZY ? __any_sync(0xffffffffu, (cA > mA + 8.f) || (cB > mB + 8.f)) : true;
    if (upd) {
      const float nA = fmaxf(mA, cA), nB = fmaxf(mB, cB);
      const float alA = ex2(mA - nA), alB = ex2(mB - nB);
      mA = nA; mB = nB;
      lA *= alA; lB *= alB;
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        o[e] *= alA; o[e + 1] *= alA; o[e + 2] *= alB; o[e + 3] *= alB;
      }
      if (DEC && LAZY) exps();
    }
    if (!(DEC && LAZY)) exps();
    lA += h2sum(hA);
    lB += h2sum(hB);
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);
    {
      const uint64_t vd = vd0 + (uint64_t)((buf * VB) >> 4);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < NK; ++kk) wgmma_pv(o, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], vd + kk * 128);
      wg_commit();
    }
    if (PVW) wg_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);
    if (!PVW) {
#pragma unroll
      for (int kk = 0; kk < NK; ++kk) reg_fence4(pa[kk]);
    }
    st = (st + 1 == ST) ? 0 : st + 1;
    buf = (buf + 1 == NV) ? 0 : buf + 1;
  }
  wg_wait<0>();
  cp_wait<0>();
  if constexpr ((PW & 8) != 0) griddep_trigger();
#pragma unroll
  for (int e = 0; e < 32; ++e) reg_fence(o[e]);
  lA += __shfl_xor_sync(0xffffffffu, lA, 1);
  lA += __shfl_xor_sync(0xffffffffu, lA, 2);
  lB += __shfl_xor_sync(0xffffffffu, lB, 1);
  lB += __shfl_xor_sync(0xffffffffu, lB, 2);
  const long long slot = ((long long)b * p.splits + split) * 2 + h;
  const int rA = 16 * w + g, rB = rA + 8;
  float* acc = p.wacc + slot * 4096;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    *reinterpret_cast<float2*>(acc + rA * 64 + 8 * i + 2 * t4) = make_float2(o[4 * i], o[4 * i + 1]);
    *reinterpret_cast<float2*>(acc + rB * 64 + 8 * i + 2 * t4) = make_float2(o[4 * i + 2], o[4 * i + 3]);
  }
  if (t4 == 0) {
    float* ml = p.wml + slot * 128;
    ml[rA] = mA; ml[rB] = mB; ml[64 + rA] = lA; ml[64 + rB] = lB;
  }
  if (MRG == 1) {
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(p.cnt + b * 2 + h, 1) == nsp - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const int r = tid >> 1, hf = tid & 1;
    const long long base = (long long)b * p.splits * 2 + h;
    float M = -1.0e30f, LS = 0.f, A[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) A[k] = 0.f;
    for (int s2 = 0; s2 < nsp; ++s2) {
      const long long sl = base + 2LL * s2;
      const float ms = __ldcg(p.wml + sl * 128 + r), ls = __ldcg(p.wml + sl * 128 + 64 + r);
      const float mn = fmaxf(M, ms);
      const float a = ex2(M - mn), wt = ex2(ms - mn);
      LS = LS * a + ls * wt;
      const float4* src = reinterpret_cast<const float4*>(p.wacc + sl * 4096 + r * 64 + hf * 32);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 v = __ldcg(src + k);
        A[4 * k] = A[4 * k] * a + v.x * wt; A[4 * k + 1] = A[4 * k + 1] * a + v.y * wt;
        A[4 * k + 2] = A[4 * k + 2] * a + v.z * wt; A[4 * k + 3] = A[4 * k + 3] * a + v.w * wt;
      }
      M = mn;
    }
    const float f = __ldg(p.vs) / LS;
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) { A[k] *= f; ss += A[k] * A[k]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    constexpr int HKV = 2, W_QKV = (2 * HQ + 2 * HKV) * 64;
    const long long tok = (long long)b * L + (r >> 3);
    const int qh = h * G + (r & 7);
    const uint4* gsrc = reinterpret_cast<const uint4*>(p.qkv + tok * W_QKV + (HQ + 2 * HKV) * 64 + qh * 64 + hf * 32);
    uint4* dst = reinterpret_cast<uint4*>(p.out + tok * (HQ * 64) + qh * 64 + hf * 32);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint4 gv = __ldg(gsrc + k);
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
      uint32_t ow[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float g0 = __uint_as_float(gw[j] << 16), g1 = __uint_as_float(gw[j] & 0xFFFF0000u);
        const float y0 = A[8 * k + 2 * j] * inv / (1.f + __expf(-g0));
        const float y1 = A[8 * k + 2 * j + 1] * inv / (1.f + __expf(-g1));
        __nv_bfloat162 hb = __floats2bfloat162_rn(y0, y1);
        ow[j] = *reinterpret_cast<uint32_t*>(&hb);
      }
      dst[k] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    if (tid == 0) p.cnt[b * 2 + h] = 0;
  }
}

OKC_DEV void wgmma_pv8(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
OKC_DEV uint32_t pack_e4m3x4(float x0, float x1, float x2, float x3) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
}
template <int HINT> OKC_DEV void cp16kv(uint32_t dst, const void* src, int sz) {
  if (HINT) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
  else cp16(dst, src, sz);
}
OKC_DEV void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
OKC_DEV void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

struct KInfo { const void* fn; int bn, st, nv, page1, minb, lazy, smem; };
#define VF5X_K(BN, ST, NV, P1, MB, LZ, DC, MG, HT, XM) \
  {(const void*)vf5_attn<BN, ST, NV, P1, MB, LZ, DC, MG, HT, XM>, BN, ST, NV, (XM & 4) ? 2 : P1, MB, LZ, (NV) * (BN) * 128 + 2 * (ST) * (BN) * 64 + 4096 + 1024},
#define VF5_K(BN, ST, NV, P1, MB, LZ, DC, MG) \
  {(const void*)vf5_attn<BN, ST, NV, P1, MB, LZ, DC, MG>, BN, ST, NV, P1, MB, LZ, (NV) * (BN) * 128 + 2 * (ST) * (BN) * 64 + 4096 + 1024},
#define VF5H_K(BN, ST, NV, P1, MB, LZ, DC, MG) \
  {(const void*)vf5_attn<BN, ST, NV, P1, MB, LZ, DC, MG, 1>, BN, ST, NV, P1, MB, LZ, (NV) * (BN) * 128 + 2 * (ST) * (BN) * 64 + 4096 + 1024},
#define VF5W_K(BN, ST, NV, P1, MB, HT, XM, PW, SM) \
  {(const void*)vf5_attn<BN, ST, NV, P1, MB, 1, 0, 0, HT, XM, PW>, BN, ST, NV, ((XM) & 4) ? 2 : P1, MB, 1, SM},
static const KInfo KTAB[] = {
VF5_K(64, 3, 2, 1, 4, 1, 0, 0)
VF5_K(64, 2, 2, 1, 5, 1, 0, 0)
VF5_K(64, 3, 1, 1, 5, 1, 0, 0)
VF5_K(64, 3, 3, 1, 4, 1, 0, 0)
{0},
{0},
VF5H_K(64, 3, 3, 1, 4, 1, 0, 0)
VF5H_K(64, 3, 1, 1, 5, 1, 0, 0)
{0},
VF5X_K(64, 2, 2, 1, 4, 1, 0, 0, 1, 12)
VF5X_K(64, 2, 2, 1, 5, 1, 0, 0, 1, 12)
VF5X_K(64, 2, 2, 1, 4, 1, 0, 0, 1, 28)
VF5W_K(64, 4, 2, 1, 4, 0, 0, 9, 54272)
};
static const int NKTAB = sizeof(KTAB) / sizeof(KTAB[0]);
}

extern "C" int VF5_SYM(count)() { return vf5::NKTAB; }
extern "C" int VF5_SYM(info)(int id, int* out) {
  if (id < 0 || id >= vf5::NKTAB) return -1;
  const vf5::KInfo& k = vf5::KTAB[id];
  if (!k.fn) return -3;
  out[0] = k.bn; out[1] = k.st; out[2] = k.nv; out[3] = k.page1; out[4] = k.minb; out[5] = k.lazy; out[6] = k.smem;
  cudaError_t e = cudaFuncSetAttribute(k.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, k.smem);
  if (e != cudaSuccess) { (void)cudaGetLastError(); return 1000 + (int)e; }
  cudaFuncAttributes fa;
  e = cudaFuncGetAttributes(&fa, k.fn);
  if (e != cudaSuccess) { (void)cudaGetLastError(); return 2000 + (int)e; }
  out[7] = fa.numRegs; out[8] = (int)fa.localSizeBytes;
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k.fn, 128, k.smem) != cudaSuccess) (void)cudaGetLastError();
  out[9] = nb;
  return 0;
}
extern "C" int VF5_SYM(launch)(int id, int B, const void* q8, const void* kc, const void* vc, const void* seqlens,
                               const void* pt, const void* ks, void* wacc, void* wml, int maxp, int splits, int page,
                               int win, float qk_scale, void* stream, void* cnt, const void* qkv, void* out,
                               const void* vs, int chunk, int pdl) {
  if (id < 0 || id >= vf5::NKTAB) return -1;
  const vf5::KInfo& k = vf5::KTAB[id];
  if (k.page1 == 1 && page != 1) return -2;
  vf5::Params prm;
  prm.q8 = (const uint8_t*)q8; prm.kc = (const uint8_t*)kc; prm.vc = (const uint8_t*)vc;
  prm.seqlens = (const int*)seqlens; prm.pt = (const int*)pt; prm.ks = (const float*)ks;
  prm.wacc = (float*)wacc; prm.wml = (float*)wml;
  prm.maxp = maxp; prm.splits = splits; prm.page = page; prm.win = win; prm.qk_scale = qk_scale;
  prm.cnt = (int*)cnt; prm.qkv = (const uint16_t*)qkv; prm.out = (uint16_t*)out; prm.vs = (const float*)vs;
  prm.chunk = chunk;
  void* args[] = {&prm};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2, splits, B); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = (size_t)k.smem;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = pdl ? 1 : 0;
  cudaError_t e = cudaLaunchKernelExC(&cfg, k.fn, args);
  if (e != cudaSuccess) (void)cudaGetLastError();
  return (int)e;
}
namespace vf5 {
struct VfpParams {
  const uint8_t* q8;
  const uint8_t* kc;
  const uint8_t* vc;
  const int* seqlens;
  const int* pt;
  const float* ks;
  float* wacc;
  float* wml;
  int B, maxp;
  float qk_scale;
};
constexpr int VFP_ST = 4, VFP_NVT = 3, VFP_PD = 3, VFP_PGR = 4, VFP_DLAG = 2, VFP_BN = 128, VFP_BMAX = 64;
constexpr int VFP_KVB = VFP_BN * 128;
constexpr int VFP_STG = 2 * VFP_KVB;
constexpr int VFP_VTH = 64 * 128;
constexpr int VFP_VTS = 2 * VFP_VTH;
constexpr int VFP_QH = 64 * 64;
constexpr int VFP_SMEM = VFP_ST * VFP_STG + VFP_NVT * VFP_VTS + 2 * VFP_QH + VFP_PGR * VFP_BN * 4 +
                         8 * (2 * VFP_ST + VFP_NVT) + 4 * (VFP_BMAX + 1) + 1024;
static_assert(VFP_PGR >= VFP_PD + 1 && VFP_PGR >= VFP_ST && VFP_PD >= VFP_DLAG + 1, "vfp ring sizes");

OKC_DEV void vfp_mb_init(uint32_t a, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
OKC_DEV void vfp_mb_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(a) : "memory");
}
OKC_DEV void vfp_mb_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(a), "r"(ph) : "memory");
}
OKC_DEV void vfp_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
OKC_DEV void vfp_cp4(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
OKC_DEV void vfp_ldsm_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
OKC_DEV void vfp_stsm(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
OKC_DEV void vfp_pv(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
OKC_DEV uint32_t vfp_pack4(float x0, float x1, float x2, float x3) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
}
OKC_DEV void vfp_qk(float* d, uint64_t ad, uint64_t bd, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(ad), "l"(bd), "r"(sd));
}

struct VfpCur { int b, t0, t1, seqt; };
OKC_DEV int vfp_find(const int* ts, int B, int t) {
  int l = 0, hh = B - 1;
  while (l < hh) {
    const int m = (l + hh + 1) >> 1;
    if (ts[m] <= t) l = m; else hh = m - 1;
  }
  return l;
}
OKC_DEV void vfp_cur_init(VfpCur& u, const VfpParams& p, const int* ts, int t) {
  u.b = vfp_find(ts, p.B, t);
  u.t0 = ts[u.b];
  u.t1 = ts[u.b + 1];
  u.seqt = __ldg(p.seqlens + u.b) + 8;
}
OKC_DEV void vfp_cur_adv(VfpCur& u, const VfpParams& p, const int* ts, int t) {
  while (t >= u.t1) {
    ++u.b;
    u.t0 = u.t1;
    u.t1 = ts[u.b + 1];
    u.seqt = __ldg(p.seqlens + u.b) + 8;
  }
}

OKC_DEV void vfp_softmax(float (&s)[64], float sc, int key0, int seq0, int jA, int jB, int t4, float& mA, float& mB,
                         float& lA, float& lB, bool& np, float& nsA, float& nsB) {
  if (key0 + 127 > seq0) {
#pragma unroll
    for (int e = 0; e < 64; ++e) {
      const int pos = key0 + 8 * (e >> 2) + 2 * t4 + (e & 1);
      const int j = (e & 2) ? jB : jA;
      if (pos > seq0 + j) s[e] = -INFINITY;
    }
  }
  float a0 = fmaxf(s[0], s[1]), a1 = fmaxf(s[4], s[5]), a2 = fmaxf(s[8], s[9]), a3 = fmaxf(s[12], s[13]);
  float b0 = fmaxf(s[2], s[3]), b1 = fmaxf(s[6], s[7]), b2 = fmaxf(s[10], s[11]), b3 = fmaxf(s[14], s[15]);
#pragma unroll
  for (int e = 16; e < 64; e += 16) {
    a0 = fmaxf(a0, fmaxf(s[e], s[e + 1])); a1 = fmaxf(a1, fmaxf(s[e + 4], s[e + 5]));
    a2 = fmaxf(a2, fmaxf(s[e + 8], s[e + 9])); a3 = fmaxf(a3, fmaxf(s[e + 12], s[e + 13]));
    b0 = fmaxf(b0, fmaxf(s[e + 2], s[e + 3])); b1 = fmaxf(b1, fmaxf(s[e + 6], s[e + 7]));
    b2 = fmaxf(b2, fmaxf(s[e + 10], s[e + 11])); b3 = fmaxf(b3, fmaxf(s[e + 14], s[e + 15]));
  }
  float mxA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
  float mxB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
  mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
  mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
  mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
  const float cA = mxA * sc, cB = mxB * sc;
  np = __any_sync(0xffffffffu, (cA > mA) || (cB > mB));
  nsA = 1.f; nsB = 1.f;
  if (np) {
    const float nA = fmaxf(mA, cA), nB = fmaxf(mB, cB);
    nsA = ex2(mA - nA); nsB = ex2(mB - nB);
    mA = nA; mB = nB;
    lA *= nsA; lB *= nsB;
  }
  const float nmA = 8.f - mA, nmB = 8.f - mB;
  float sA = 0.f, sB = 0.f;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int e = 16 * kk;
#pragma unroll
    for (int j = 0; j < 16; ++j) s[e + j] = ex2(fmaf(s[e + j], sc, (j & 2) ? nmB : nmA));
    sA += ((s[e] + s[e + 1]) + (s[e + 4] + s[e + 5])) + ((s[e + 8] + s[e + 9]) + (s[e + 12] + s[e + 13]));
    sB += ((s[e + 2] + s[e + 3]) + (s[e + 6] + s[e + 7])) + ((s[e + 10] + s[e + 11]) + (s[e + 14] + s[e + 15]));
  }
  lA += sA;
  lB += sB;
}
OKC_DEV void vfp_convert(const float (&s)[64], uint32_t (&pa)[4][4]) {
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int e = 16 * kk;
    pa[kk][0] = vfp_pack4(s[e], s[e + 1], s[e + 4], s[e + 5]);
    pa[kk][1] = vfp_pack4(s[e + 2], s[e + 3], s[e + 6], s[e + 7]);
    pa[kk][2] = vfp_pack4(s[e + 8], s[e + 9], s[e + 12], s[e + 13]);
    pa[kk][3] = vfp_pack4(s[e + 10], s[e + 11], s[e + 14], s[e + 15]);
  }
}

__global__ void __launch_bounds__(384, 1) vfp_attn(const VfpParams p) {
  constexpr int BN = VFP_BN, L = 8, HQ = 16, G = 8;
  constexpr int ST = VFP_ST, NVT = VFP_NVT, PD = VFP_PD, PGR = VFP_PGR, DLAG = VFP_DLAG;
  constexpr int KVB = VFP_KVB, STG = VFP_STG, VTH = VFP_VTH, VTS = VFP_VTS, QH = VFP_QH;
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  const uint32_t st_base = smem_u32(sm);
  const uint32_t vt_base = st_base + ST * STG;
  const uint32_t q_base = vt_base + NVT * VTS;
  const uint32_t pg_base = q_base + 2 * QH;
  const uint32_t fb = pg_base + PGR * BN * 4;
  const uint32_t eb = fb + 8 * ST;
  const uint32_t vb = eb + 8 * ST;
  int* ts = reinterpret_cast<int*>(sm + (vb + 8 * NVT - st_base));
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int B = p.B;
  if (w == 0) {
    int carry = 0;
    if (lane == 0) ts[0] = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int x = b < B ? (__ldg(p.seqlens + b) + 8 + BN - 1) / BN : 0;
#pragma unroll
      for (int o2 = 1; o2 < 32; o2 <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o2);
        if (lane >= o2) x += y;
      }
      if (b < B) ts[b + 1] = carry + x;
      carry += __shfl_sync(0xffffffffu, x, 31);
    }
  }
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      vfp_mb_init(fb + 8 * s, 128);
      vfp_mb_init(eb + 8 * s, 8);
    }
#pragma unroll
    for (int v = 0; v < NVT; ++v) vfp_mb_init(vb + 8 * v, 8);
  }
  __syncthreads();
  const int T = ts[B];
  const int N = gridDim.x, c = blockIdx.x;
  const int lo = (int)((long long)c * T / N), hi = (int)((long long)(c + 1) * T / N);
  const int ntl = hi - lo;
  if (ntl <= 0) return;

  if (w < 4) {
    const int prow = tid >> 3, pch = tid & 7;
    const uint64_t pef = pol_ef();
    VfpCur gc, pc;
    vfp_cur_init(gc, p, ts, lo);
    pc = gc;
    auto issue_pg = [&](int jp) {
      const int t = lo + jp;
      vfp_cur_adv(gc, p, ts, t);
      const int key = (t - gc.t0) * BN + tid;
      const bool ok = key < gc.seqt;
      const int* src = p.pt + (long long)gc.b * p.maxp + (ok ? key : 0);
      vfp_cp4(pg_base + ((jp % PGR) * BN + tid) * 4, src, ok ? 4 : 0);
    };
    auto issue_kv = [&](int j) {
      const int t = lo + j;
      vfp_cur_adv(pc, p, ts, t);
      const int key0 = (t - pc.t0) * BN;
      const uint32_t kb = st_base + (j % ST) * STG;
      const int r0 = 8 * prow;
      const uint4 ia = lds128(pg_base + ((j % PGR) * BN + r0) * 4);
      const uint4 ib = lds128(pg_base + ((j % PGR) * BN + r0 + 4) * 4);
      const int idv[8] = {(int)ia.x, (int)ia.y, (int)ia.z, (int)ia.w, (int)ib.x, (int)ib.y, (int)ib.z, (int)ib.w};
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const int rr = r0 + m;
        const bool ok = key0 + rr < pc.seqt;
        const long long off = ok ? (long long)idv[m] * 128 + pch * 16 : 0;
        const uint32_t dst = kb + rr * 128 + ((pch ^ (rr & 7)) << 4);
        cp16h(dst, p.kc + off, ok ? 16 : 0, pef);
        cp16h(dst + KVB, p.vc + off, ok ? 16 : 0, pef);
      }
    };
    auto transpose = [&](int u) {
      const uint32_t src = st_base + (u % ST) * STG + KVB;
      const uint32_t dst0 = vt_base + (u % NVT) * VTS;
      const int jm = lane >> 3, rr = lane & 7;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int job = w + 4 * k;
        const int gq = job & 7, hd = (job >> 3) & 1, hh = job >> 4;
        const int key = 16 * gq + 8 * (jm & 1) + rr;
        const int cc = 4 * hd + 2 * hh + (jm >> 1);
        uint32_t r0, r1, r2, r3;
        vfp_ldsm_t(src + key * 128 + ((cc ^ (key & 7)) << 4), r0, r1, r2, r3);
        const int n = 32 * hh + 16 * (jm >> 1) + 2 * rr + (jm & 1);
        vfp_stsm(dst0 + hd * VTH + n * 128 + ((gq ^ (n & 7)) << 4), __byte_perm(r0, r1, 0x6420),
                 __byte_perm(r0, r1, 0x7531), __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
      }
    };
#pragma unroll 1
    for (int jp = 0; jp < PD; ++jp)
      if (jp < ntl) issue_pg(jp);
    cp_commit();
    cp_wait<0>();
    vfp_bar_sync(1, 128);
#pragma unroll 1
    for (int j = 0; j < ntl + DLAG; ++j) {
      if (j < ntl) {
        if (j >= ST) vfp_mb_wait(eb + 8 * (j % ST), (uint32_t)(((j / ST) - 1) & 1));
        issue_kv(j);
        if (j + PD < ntl) issue_pg(j + PD);
      }
      cp_commit();
      cp_wait<DLAG>();
      vfp_bar_sync(1, 128);
      const int u = j - DLAG;
      if (u >= 0) {
        if (u >= NVT) vfp_mb_wait(vb + 8 * (u % NVT), (uint32_t)(((u / NVT) - 1) & 1));
        transpose(u);
        fence_async();
        vfp_mb_arrive(fb + 8 * (u % ST));
      }
    }
    return;
  }

  const int h = (w - 4) >> 2, wl = w & 3, tq = tid - 128 * (1 + h), g = lane >> 2, t4 = lane & 3;
  const float sc = p.qk_scale * __ldg(p.ks);
  const uint32_t qh = q_base + h * QH;
  const uint64_t qd0 = mk_desc(qh, 16, 512, 2);
  const uint64_t kd0 = mk_desc(st_base + 64 * h, 16, 1024, 1);
  const uint64_t vd0 = mk_desc(vt_base + h * VTH, 16, 1024, 1);
  const int jA = 2 * wl, jB = 2 * wl + 1;
  VfpCur cu;
  vfp_cur_init(cu, p, ts, lo);
  float o[32], s[64];
  uint32_t pa[4][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    pa[kk][0] = pa[kk][1] = pa[kk][2] = pa[kk][3] = 0u;
    reg_fence4(pa[kk]);
  }
  float mA = -1.0e30f, mB = -1.0e30f, lA = 0.f, lB = 0.f;
  int i = 0;
#pragma unroll 1
  while (i < ntl) {
    vfp_cur_adv(cu, p, ts, lo + i);
    const int b = cu.b;
    const int iend = min(ntl, cu.t1 - lo);
    const int seq0 = cu.seqt - L;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int q = tq + 128 * m, r = q >> 2, c4 = q & 3;
      const uint8_t* src = p.q8 + ((long long)(b * L + (r >> 3)) * HQ + h * G + (r & 7)) * 64 + c4 * 16;
      cp16(qh + r * 64 + ((c4 ^ ((r >> 1) & 3)) << 4), src, 16);
    }
    cp_commit();
    cp_wait<0>();
    fence_async();
    vfp_bar_sync(2 + h, 128);
#pragma unroll
    for (int e = 0; e < 32; ++e) { o[e] = 0.f; reg_fence(o[e]); }
    mA = -1.0e30f; mB = -1.0e30f; lA = 0.f; lB = 0.f;
    {
      const int si = i % ST;
      vfp_mb_wait(fb + 8 * si, (uint32_t)((i / ST) & 1));
      const uint64_t kd = kd0 + (uint64_t)((si * STG) >> 4);
      wg_fence();
      vfp_qk(s, qd0, kd, 0);
      vfp_qk(s, qd0 + 2, kd + 2, 1);
      wg_commit();
      wg_wait<0>();
#pragma unroll
      for (int e = 0; e < 64; ++e) reg_fence(s[e]);
      __syncwarp();
      if (lane == 0) vfp_mb_arrive(eb + 8 * si);
      bool np;
      float nsA, nsB;
      vfp_softmax(s, sc, (lo + i - cu.t0) * BN, seq0, jA, jB, t4, mA, mB, lA, lB, np, nsA, nsB);
      vfp_convert(s, pa);
      ++i;
    }
#pragma unroll 1
    for (; i < iend; ++i) {
      const int si = i % ST, vp = (i - 1) % NVT;
      vfp_mb_wait(fb + 8 * si, (uint32_t)((i / ST) & 1));
      {
        const uint64_t kd = kd0 + (uint64_t)((si * STG) >> 4);
        wg_fence();
        vfp_qk(s, qd0, kd, 0);
        vfp_qk(s, qd0 + 2, kd + 2, 1);
        wg_commit();
        const uint64_t vd = vd0 + (uint64_t)((vp * VTS) >> 4);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) vfp_pv(o, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], vd + 2 * kk);
        wg_commit();
      }
      wg_wait<1>();
#pragma unroll
      for (int e = 0; e < 64; ++e) reg_fence(s[e]);
      __syncwarp();
      if (lane == 0) vfp_mb_arrive(eb + 8 * si);
      bool np = false;
      float nsA = 1.f, nsB = 1.f;
      vfp_softmax(s, sc, (lo + i - cu.t0) * BN, seq0, jA, jB, t4, mA, mB, lA, lB, np, nsA, nsB);
      wg_wait<0>();
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(o[e]);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) reg_fence4(pa[kk]);
      __syncwarp();
      if (lane == 0) vfp_mb_arrive(vb + 8 * vp);
      if (np) {
#pragma unroll
        for (int e = 0; e < 32; e += 4) {
          o[e] *= nsA; o[e + 1] *= nsA; o[e + 2] *= nsB; o[e + 3] *= nsB;
        }
      }
      vfp_convert(s, pa);
    }
    {
      const uint64_t vd = vd0 + (uint64_t)((((iend - 1) % NVT) * VTS) >> 4);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) vfp_pv(o, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], vd + 2 * kk);
      wg_commit();
      wg_wait<0>();
    }
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);
    __syncwarp();
    if (lane == 0) vfp_mb_arrive(vb + 8 * ((iend - 1) % NVT));
    lA += __shfl_xor_sync(0xffffffffu, lA, 1);
    lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1);
    lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    const long long slot = (long long)(c + b) * 2 + h;
    float* acc = p.wacc + slot * 4096;
    const int rA = 16 * wl + g, rB = rA + 8;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      *reinterpret_cast<float2*>(acc + rA * 64 + 8 * q + 2 * t4) = make_float2(o[4 * q], o[4 * q + 1]);
      *reinterpret_cast<float2*>(acc + rB * 64 + 8 * q + 2 * t4) = make_float2(o[4 * q + 2], o[4 * q + 3]);
    }
    if (t4 == 0) {
      float* ml = p.wml + slot * 128;
      ml[rA] = mA; ml[rB] = mB; ml[64 + rA] = lA; ml[64 + rB] = lB;
    }
  }
}
}

extern "C" int VF5_SYM(infop)(int* out) {
  out[0] = vf5::VFP_SMEM;
  cudaError_t e = cudaFuncSetAttribute((const void*)vf5::vfp_attn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       vf5::VFP_SMEM);
  if (e != cudaSuccess) { (void)cudaGetLastError(); return 1000 + (int)e; }
  cudaFuncAttributes fa;
  e = cudaFuncGetAttributes(&fa, (const void*)vf5::vfp_attn);
  if (e != cudaSuccess) { (void)cudaGetLastError(); return 2000 + (int)e; }
  out[1] = fa.numRegs; out[2] = (int)fa.localSizeBytes;
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)vf5::vfp_attn, 384, vf5::VFP_SMEM) != cudaSuccess)
    (void)cudaGetLastError();
  out[3] = nb;
  return 0;
}
extern "C" int VF5_SYM(launchp)(int B, const void* q8, const void* kc, const void* vc, const void* seqlens,
                                const void* pt, const void* ks, void* wacc, void* wml, int maxp, int nctas, int page,
                                float qk_scale, void* stream) {
  if (page != 1) return -2;
  if (B < 1 || B > vf5::VFP_BMAX || nctas < 1) return -3;
  vf5::VfpParams prm;
  prm.q8 = (const uint8_t*)q8; prm.kc = (const uint8_t*)kc; prm.vc = (const uint8_t*)vc;
  prm.seqlens = (const int*)seqlens; prm.pt = (const int*)pt; prm.ks = (const float*)ks;
  prm.wacc = (float*)wacc; prm.wml = (float*)wml;
  prm.B = B; prm.maxp = maxp; prm.qk_scale = qk_scale;
  void* args[] = {&prm};
  cudaError_t e = cudaLaunchKernel((const void*)vf5::vfp_attn, dim3(nctas), dim3(384), args, (size_t)vf5::VFP_SMEM,
                                   (cudaStream_t)stream);
  if (e != cudaSuccess) (void)cudaGetLastError();
  return (int)e;
}
"""


VF_INSTANCES = ((64, 3, 2, 4, 1, 0), (64, 2, 2, 5, 1, 0), (64, 3, 1, 5, 1, 0), (64, 3, 3, 4, 1, 0), (64, 3, 3, 4, 1, 0), (64, 3, 3, 5, 1, 0), (64, 3, 3, 4, 1, 0), (64, 3, 1, 5, 1, 0), (128, 4, 3, 1, 1, 0), (64, 2, 2, 4, 1, 0), (64, 2, 2, 5, 1, 0), (64, 2, 2, 4, 1, 0))


_VF = {"builder": None, "lib": None, "ok": {}, "why": None}


VFP_KID = 8


VFX_KID = 9


VF_CNT_OFFSET = 1 << 15


def _vf_build() -> str:
	from torch.utils.cpp_extension import load_inline
	bdir = tempfile.mkdtemp(prefix="okc_dl7_vf_")
	kw = dict(name="okc_dl7_vf", cpp_sources="", cuda_sources=VF_CUDA_SRC, extra_cflags=["-O2"],
		extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
		build_directory=bdir, verbose=False, is_python_module=False, with_cuda=True)
	try:
		return load_inline(no_implicit_headers=True, **kw)
	except TypeError:
		return load_inline(**kw)


class _VfBuilder:
	def __init__(self):
		self.res, self.err, self.secs = None, None, None
		self.thread = threading.Thread(target=self._work, daemon=True)
		self.thread.start()

	def _work(self):
		t = time.perf_counter()
		try:
			self.res = _vf_build()
		except BaseException as e:
			self.err = e
		self.secs = time.perf_counter() - t

	def alive(self) -> bool:
		return self.thread.is_alive()


def _vf_start():
	try:
		if _VF["builder"] is None:
			_VF["builder"] = _VfBuilder()
	except Exception as e:
		_VF["why"] = f"start {type(e).__name__}"


def _vf_join(t0: float):
	bld = _VF["builder"]
	if bld is None or _VF["lib"] is not None:
		return
	bld.thread.join(max(0.0, t0 + CM_BUILD_DEADLINE_SECONDS - time.perf_counter()))
	if bld.alive() or bld.res is None:
		_VF["why"] = "build running" if bld.alive() else f"build {type(bld.err).__name__}: {_err_text(bld.err)[:200]}"
		print(f"[vf] not available: {_VF['why']}", flush=True)
		return
	try:
		lib = ctypes.CDLL(bld.res)
		v, i = ctypes.c_void_p, ctypes.c_int
		lib.okc_r7vf_info.argtypes = [i, ctypes.POINTER(ctypes.c_int)]
		lib.okc_r7vf_info.restype = i
		lib.okc_r7vf_launch.argtypes = [i, i, v, v, v, v, v, v, v, v, i, i, i, i, ctypes.c_float, v, v, v, v, v, i, i]
		lib.okc_r7vf_launch.restype = i
		lib.okc_r7vf_count.restype = i
		n = lib.okc_r7vf_count()
		info = []
		for kid in range(n):
			arr = (ctypes.c_int * 10)()
			rc = lib.okc_r7vf_info(kid, arr)
			if rc == 0 and arr[8] == 0 and arr[9] >= 1 and kid >= 12:
				_VF.setdefault("w", {})[kid] = 1
			elif rc == 0 and arr[8] == 0 and arr[9] >= 1:
				_VF["ok"][kid] = {"regs": arr[7], "occ": arr[9]}
			info.append(f"{kid}:{VF_INSTANCES[kid] if kid < len(VF_INSTANCES) else '?'} rc{rc} r{arr[7]} l{arr[8]} o{arr[9]}")
		try:
			lib.okc_r7vf_infop.argtypes = [ctypes.POINTER(ctypes.c_int)]
			lib.okc_r7vf_infop.restype = i
			lib.okc_r7vf_launchp.argtypes = [i, v, v, v, v, v, v, v, v, i, i, i, ctypes.c_float, v]
			lib.okc_r7vf_launchp.restype = i
			arr = (ctypes.c_int * 10)()
			rc = lib.okc_r7vf_infop(arr)
			if rc == 0 and arr[2] == 0 and arr[3] >= 1:
				_VF["ok"][VFP_KID] = {"regs": arr[1], "occ": arr[3]}
			info.append(f"{VFP_KID}:vfp rc{rc} r{arr[1]} l{arr[2]} o{arr[3]}")
		except Exception as e:
			info.append(f"{VFP_KID}:vfp {type(e).__name__}")
		_VF["lib"] = lib
		print(f"[vf] built in {bld.secs:.0f}s, joined at {time.perf_counter() - t0:.0f}s: " + " ".join(info), flush=True)
	except Exception as e:
		_VF["why"] = f"load {type(e).__name__}: {_err_text(e)[:200]}"
		print(f"[vf] {_VF['why']}", flush=True)


def _vf_kid(plan):
	kern = plan.get("kern", "")
	if not kern.startswith("vf"):
		return None
	try:
		kid = int(kern[2:])
	except ValueError:
		return None
	return kid if kid in _VF["ok"] else None


def _vf_ok(cfg, plan) -> bool:
	return (_VF["lib"] is not None and _vf_kid(plan) is not None and cfg["q_len"] == 8
		and cfg["batch"] * 2 + VF_CNT_OFFSET <= MAD_COUNTERS
		and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
		and 1 <= int(plan["splits"]) <= MAD_MAX_SPLITS and int(plan["epi"]) == 0
		and (_vf_kid(plan) != VFP_KID or (not cfg["window"] and cfg["page_size"] == 1 and cfg["batch"] <= 64))
		and (_vf_kid(plan) < VFX_KID or (cfg["window"] and cfg["rope_theta"] and cfg["page_size"] == 1)))


@triton.jit(do_not_specialize=["NPOS", "kv_rows"])
def _vf_pro(qkv_ptr, pos_ptr, rope_ptr, loc_ptr, q8_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, NPOS, kv_rows,
	HQ: tl.constexpr, HKV: tl.constexpr, ROPE: tl.constexpr, PDL: tl.constexpr = 0, ZQ: tl.constexpr = 0):
	if PDL >= 2:
		tl.extra.cuda.gdc_launch_dependents()
	if PDL >= 1:
		tl.extra.cuda.gdc_wait()
	W_QKV: tl.constexpr = (2 * HQ + 2 * HKV) * 64
	ROW: tl.constexpr = HKV * 64
	t = tl.program_id(0)
	d = tl.arange(0, 64)
	r = tl.arange(0, HQ)
	q = _mad_rows(qkv_ptr, pos_ptr, rope_ptr, NPOS, t + 0 * r, r * 64, r < HQ, d, W_QKV, ROPE)
	tl.store(q8_ptr + t.to(tl.int64) * (HQ * 64) + r[:, None] * 64 + d[None, :], q.to(tl.float8e4nv))
	c = tl.arange(0, HKV)
	kn = _mad_rows(qkv_ptr, pos_ptr, rope_ptr, NPOS, t + 0 * c, (HQ + c) * 64, c < HKV, d, W_QKV, ROPE)
	ks = tl.load(ks_ptr)
	vs = tl.load(vs_ptr)
	v = tl.load(qkv_ptr + t.to(tl.int64) * W_QKV + (HQ + HKV + c[:, None]) * 64 + d[None, :]).to(tl.bfloat16).to(tl.float32)
	if ZQ:
		tl.debug_barrier()
		z = tl.arange(0, 32)
		tl.store(qkv_ptr + t.to(tl.int64) * W_QKV + z[:, None] * 64 + d[None, :], tl.zeros([32, 64], tl.float32),
			mask=z[:, None] < HQ + 2 * HKV)
	loc = tl.load(loc_ptr + t).to(tl.int64)
	live = (loc >= 0) & (loc < kv_rows)
	dst = tl.where(live, loc, 0) * ROW + c[:, None] * 64 + d[None, :]
	tl.store(kc_ptr + dst, (kn / ks).to(tl.float8e4nv), mask=live)
	tl.store(vc_ptr + dst, (v / vs).to(tl.float8e4nv), mask=live)


def launch_vf(state, adata, plan):
	cfg = adata["config"]
	if not _vf_ok(cfg, plan):
		raise ValueError(f"bad vf plan {plan}")
	batch, length, hq, hkv, d = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], 64
	tokens = batch * length
	qkv = adata["qkv"]
	k_cache, v_cache = adata["k_cache"], adata["v_cache"]
	dev = qkv.device
	rope = state["cos_sin"] if cfg["rope_theta"] else state["dummy_f32"]
	kid = _vf_kid(plan)
	if kid >= VFX_KID and (adata["cache_loc"].data_ptr() | qkv.data_ptr()) % 16:
		kid = 1
	if kid >= VFX_KID and qkv.dtype == torch.float32:
		kid = 11 if kid == 9 and 11 in _VF["ok"] else 1
	if kid < VFX_KID:
		q8 = torch.empty((tokens, hq, d), dtype=FP8, device=dev)
		_vf_pro[(tokens,)](qkv, adata["positions"], rope, adata["cache_loc"], q8, k_cache, v_cache,
			adata["k_scale"], adata["v_scale"], rope.shape[0], k_cache.view(-1, hkv * d).shape[0],
			HQ=hq, HKV=hkv, ROPE=bool(cfg["rope_theta"]), num_warps=2, ZQ=int(qkv.dtype == torch.float32),
			**_pdl_kw("attn"))
	if kid == VFP_KID:
		return _vfp_launch(adata, cfg, q8, tokens, hq, hkv, length)
	bn, mrg = VF_INSTANCES[kid][0], VF_INSTANCES[kid][5]
	pt = adata["page_table"]
	window = cfg["window"]
	if mrg:
		chunk = int(plan["splits"]) * bn
		max_keys = (window + length) if window else pt.shape[1] * cfg["page_size"]
		grid_y = -(-max_keys // chunk)
		cnt = state["mad"]["cnt"]
		if cnt is None or batch * 2 + VF_CNT_OFFSET > cnt.numel():
			raise ValueError("too many (request, head) tiles for the counter buffer")
		cnt = cnt[VF_CNT_OFFSET:]
	else:
		chunk, grid_y, cnt = 0, int(plan["splits"]), state["dummy_i32"]
	w7 = None
	if kid == 1 and not window and batch == 1 and length == 8 and cfg["page_size"] == 1:
		grid_y = 256
		if _pdl_kw("attn") and 12 in _VF.get("w", ()):
			w7 = 12
	if grid_y > 65535:
		raise ValueError("vf grid too large")
	slots = batch * grid_y * 2
	wacc = torch.empty(slots * 4096, dtype=torch.float32, device=dev)
	wml = torch.empty(slots * 128, dtype=torch.float32, device=dev)
	out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
	qk_scale = float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E
	pg, ob = cfg["page_size"], out
	if kid >= VFX_KID:
		q8, pg, ob, cnt, chunk = adata["positions"], rope.shape[0], rope, adata["cache_loc"], k_cache.view(-1, hkv * d).shape[0]
	rc = _VF["lib"].okc_r7vf_launch(
		kid if w7 is None else w7, batch, q8.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), adata["seq_lens"].data_ptr(),
		pt.data_ptr(), adata["k_scale"].data_ptr(), wacc.data_ptr(), wml.data_ptr(), pt.shape[1], grid_y,
		pg, window if window else 0, qk_scale, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
		cnt.data_ptr(), qkv.data_ptr(), ob.data_ptr(), adata["v_scale"].data_ptr(), chunk, int(w7 is not None))
	if rc != 0:
		raise RuntimeError(f"vf launch failed with CUDA error {rc}")
	if not mrg:
		sc, nw = (16, 1) if grid_y <= 64 else (256, 8)
		_comb[(tokens, hq)](qkv, out, wacc, wml, adata["v_scale"], grid_y, HQ=hq, HKV=hkv, L=length, MP=64, SC=sc,
			BDL=0, num_warps=nw, num_stages=1, ZQ=int(qkv.dtype == torch.float32) * (2 if kid >= VFX_KID else 1),
			**_pdl_kw("attn"))
	return out


_VFP_NSM = {}


def _vfp_launch(adata, cfg, q8, tokens, hq, hkv, length):
	batch = cfg["batch"]
	qkv, pt = adata["qkv"], adata["page_table"]
	dev = qkv.device
	n = _VFP_NSM.get(dev.index)
	if n is None:
		n = _VFP_NSM[dev.index] = torch.cuda.get_device_properties(dev).multi_processor_count
	slots = (n + batch) * 2
	wacc = torch.empty(slots * 4096, dtype=torch.float32, device=dev)
	wml = torch.empty(slots * 128, dtype=torch.float32, device=dev)
	out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
	qk_scale = float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E
	rc = _VF["lib"].okc_r7vf_launchp(
		batch, q8.data_ptr(), adata["k_cache"].data_ptr(), adata["v_cache"].data_ptr(), adata["seq_lens"].data_ptr(),
		pt.data_ptr(), adata["k_scale"].data_ptr(), wacc.data_ptr(), wml.data_ptr(), pt.shape[1], n,
		cfg["page_size"], qk_scale, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
	if rc != 0:
		raise RuntimeError(f"vfp launch failed with CUDA error {rc}")
	_comb2[(tokens, hq)](qkv, out, wacc, wml, adata["v_scale"], adata["seq_lens"], batch, n, HQ=hq, HKV=hkv, L=length,
		BP=triton.next_power_of_2(batch), MP=64, SC=8, num_warps=1, num_stages=1,
		ZQ=int(qkv.dtype == torch.float32), **_pdl_kw("attn"))
	return out


FD_CUDA_SRC = r"""#define FD_SYM(n) okc_r8fd_##n

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define FDD __device__ __forceinline__

namespace fd8 {

struct Params {
  const uint16_t* qkv;
  uint8_t* kc;
  uint8_t* vc;
  const int* seq;
  const int* pt;
  const long long* loc;
  const float* ks;
  const float* vs;
  uint16_t* out;
  float* wacc;
  float* wml;
  int* cnt;
  int B, maxp, kv_rows, pdl, early;
  float qk_scale;
  int def;
};

FDD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FDD void cp16(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
FDD void cp16h(uint32_t dst, const void* src, int sz, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(sz), "l"(pol) : "memory");
}
FDD void cp4(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
FDD void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> FDD void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
FDD void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
FDD void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
FDD float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
FDD int ld_nc32(const int* p) { int v; asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
FDD void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
FDD void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
FDD void mma_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
FDD void mma_f16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
FDD uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(a), "r"(sel)); return r;
}
FDD uint32_t cvt_lo(uint32_t x) {
  uint32_t y;
  asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %1;\ncvt.rn.f16x2.e4m3x2 %0, lo;\n}\n" : "=r"(y) : "r"(x));
  return y;
}
FDD uint32_t cvt_hi(uint32_t x) {
  uint32_t y;
  asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %1;\ncvt.rn.f16x2.e4m3x2 %0, hi;\n}\n" : "=r"(y) : "r"(x));
  return y;
}
FDD uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
FDD uint32_t e4x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return (uint32_t)r;
}
FDD float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
FDD float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

#define NEG_INF __int_as_float(0xff800000)
constexpr int HQ = 16, W_QKV = 2304, K_OFF = 1024, V_OFF = 1152, G_OFF = 1280;

template <int NW, int KPW, int ST>
struct Geo {
  static constexpr int NT = NW * 32;
  static constexpr int BN = NW * KPW;
  static constexpr int KVB = BN * 128;
  static constexpr int STAGE = 2 * KVB + 2048;
  static constexpr int PGR = 2 * ST - 2;
  static constexpr int RPP = NT / 8;
  static constexpr int NPASS = BN / RPP;
  static constexpr int SMEM0 = ST * STAGE + PGR * BN * 4;
  static_assert(KPW == 32 || KPW == 16, "KPW");
  static_assert(NW * 4096 <= 2 * KVB && NW * 128 <= 2048, "merge scratch");
};

template <int NW, int KPW, int ST, int MRG>
__global__ void __launch_bounds__(NW * 32, 1) fd_attn(const Params p) {
  using GE = Geo<NW, KPW, ST>;
  constexpr int NB = KPW / 8, NKQ = KPW / 16;
  constexpr int NT = GE::NT, BN = GE::BN, KVB = GE::KVB, STAGE = GE::STAGE, PGR = GE::PGR;
  constexpr int RPP = GE::RPP, NPASS = GE::NPASS;
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int B = p.B;
  int* pgr = reinterpret_cast<int*>(sm + ST * STAGE);
  int* s_seq = pgr + PGR * BN;
  int* s_ts = s_seq + B;
  int& s_flag = s_ts[B + 1];
  const uint32_t sm0 = smem_u32(sm);
  const uint32_t pgr0 = smem_u32(pgr);
  uint64_t pef;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pef));
  if (p.pdl >= 2) griddep_launch();

  if (w == 0) {
    int carry = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      const int s = b < B ? ld_nc32(p.seq + b) : 0;
      const int n = b < B ? (s + BN) / BN : 0;
      if (b < B) s_seq[b] = s;
      int x = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (b < B) s_ts[b] = carry + x - n;
      carry += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) s_ts[B] = carry;
  }
  __syncthreads();
  const int T = s_ts[B];
  const int N = gridDim.x, c = blockIdx.x;
  const int lo = (int)((long long)c * T / N), hi = (int)((long long)(c + 1) * T / N);
  const int ntl = hi - lo;
  if (ntl <= 0) {
    if (MRG == 0 && tid < 128) {
      const int r = tid >> 3, d0 = (tid & 7) * 8;
      float4* dst = reinterpret_cast<float4*>(p.wacc + ((long long)c * 16 + r) * 64 + d0);
      dst[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      dst[1] = make_float4(0.f, 0.f, 0.f, 0.f);
      if ((tid & 7) == 0) { p.wml[(long long)c * 32 + r] = -1.0e30f; p.wml[(long long)c * 32 + 16 + r] = 0.f; }
    }
    return;
  }
  auto find = [&](int t) {
    int l = 0, h = B - 1;
    while (l < h) {
      const int m = (l + h + 1) >> 1;
      if (s_ts[m] <= t) l = m; else h = m - 1;
    }
    return l;
  };
  const bool u32 = p.def != 0 && (long long)(T + 1) * N < 2147483647LL;
  const bool fdv = p.def != 0 && N <= T;
  auto cta_of = [&](int t) {
    if (u32) return (int)(((unsigned)(t + 1) * (unsigned)N - 1u) / (unsigned)T);
    return (int)(((long long)(t + 1) * N - 1) / T);
  };
  const int b_first = find(lo);
  int gb = b_first, pb = b_first, cb = b_first;

  auto issue_pg = [&](int jp) {
    if (BN < NT && tid >= BN) return;
    const int t = lo + jp;
    while (t >= s_ts[gb + 1]) ++gb;
    const int key = (t - s_ts[gb]) * BN + tid;
    const bool ok = key <= s_seq[gb];
    const int* src = p.pt + (long long)gb * p.maxp + (ok ? key : 0);
    cp4(pgr0 + ((jp % PGR) * BN + tid) * 4, src, ok ? 4 : 0);
  };
  const int prow = tid >> 3, pch = tid & 7;
  auto issue_kv = [&](int jt, bool meta) {
    const int t = lo + jt;
    while (t >= s_ts[pb + 1]) ++pb;
    const int key0 = (t - s_ts[pb]) * BN, last = s_seq[pb];
    const int* pgs = pgr + (jt % PGR) * BN;
    const uint32_t kb = sm0 + (jt % ST) * STAGE;
#pragma unroll
    for (int i = 0; i < NPASS; ++i) {
      const int rr = prow + RPP * i;
      const bool ok = key0 + rr <= last;
      if (!meta && key0 + rr == last) continue;
      const long long off = ok ? (long long)pgs[rr] * 128 + pch * 16 : 0;
      const uint32_t dst = kb + rr * 128 + ((pch ^ (rr & 7)) << 4);
      cp16h(dst, p.kc + off, ok ? 16 : 0, pef);
      cp16h(dst + KVB, p.vc + off, ok ? 16 : 0, pef);
    }
    if (meta && tid < 128 && (jt == 0 || t == s_ts[pb])) {
      const uint16_t* src = p.qkv + (long long)pb * W_QKV + (tid >> 3) * 64 + (tid & 7) * 8;
      cp16(kb + 2 * KVB + tid * 16, src, 16);
    }
  };

#pragma unroll 1
  for (int jp = 0; jp < PGR; ++jp)
    if (jp < ntl) issue_pg(jp);
  cp_commit();
  cp_wait<0>();
  __syncthreads();
  const int npro = ntl < ST - 1 ? ntl : ST - 1;
  const bool early = p.early != 0 || p.pdl == 0;
  if (early) {
#pragma unroll 1
    for (int jt = 0; jt < ST - 1; ++jt) {
      if (jt < ntl) issue_kv(jt, false);
      cp_commit();
    }
  }
  if (p.pdl >= 1) griddep_wait();
  if (!early) {
#pragma unroll 1
    for (int jt = 0; jt < ST - 1; ++jt) {
      if (jt < ntl) issue_kv(jt, false);
      cp_commit();
    }
  }
  {
    const float ks = __ldg(p.ks), vs = __ldg(p.vs);
    const int b_last = find(hi - 1);
#pragma unroll 1
    for (int b = b_first; b <= b_last; ++b) {
      const int tl_ = s_ts[b + 1] - 1;
      if (tl_ < lo || tl_ >= hi) continue;
      if (w < 4) {
        const int h = w & 1;
        const bool isk = w < 2;
        const uint32_t x = __ldg(reinterpret_cast<const uint32_t*>(p.qkv + (long long)b * W_QKV + (isk ? K_OFF : V_OFF)
                                                                   + h * 64 + 2 * lane));
        float x0 = bf_lo(x), x1 = bf_hi(x);
        uint32_t q;
        if (isk) {
          float ss = x0 * x0 + x1 * x1;
#pragma unroll
          for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
          const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          q = e4x2((x0 * inv) / ks, (x1 * inv) / ks);
        } else {
          q = e4x2(x0 / vs, x1 / vs);
        }
        const long long lc = __ldg(p.loc + b);
        if (lc >= 0 && lc < p.kv_rows) {
          uint8_t* dst = (isk ? p.kc : p.vc) + lc * 128 + h * 64 + 2 * lane;
          *reinterpret_cast<uint16_t*>(dst) = (uint16_t)q;
        }
        const int jl = tl_ - lo;
        if (jl < npro) {
          const int rr = s_seq[b] - (tl_ - s_ts[b]) * BN;
          const int cbyte = h * 64 + 2 * lane;
          *reinterpret_cast<uint16_t*>(sm + jl * STAGE + (isk ? 0 : KVB) + rr * 128 + ((((cbyte >> 4) ^ (rr & 7))) << 4)
                                       + (cbyte & 15)) = (uint16_t)q;
        }
      }
    }
    if (tid < 128) {
#pragma unroll 1
      for (int jt = 0; jt < npro; ++jt) {
        const int t = lo + jt, b = find(t);
        if (jt == 0 || t == s_ts[b]) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.qkv + (long long)b * W_QKV + (tid >> 3) * 64 + (tid & 7) * 8));
          *reinterpret_cast<uint4*>(sm + jt * STAGE + 2 * KVB + tid * 16) = v;
        }
      }
    }
    __threadfence();
    __syncthreads();
  }

  const float sc = p.qk_scale * __ldg(p.ks);
  float o[4][2][4];
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b2 = 0; b2 < 2; ++b2)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[a][b2][e] = 0.f;
  float m_lo = -1.0e30f, m_hi = -1.0e30f, l_lo = 0.f, l_hi = 0.f;
  uint32_t qa[4][2];
#pragma unroll
  for (int a = 0; a < 4; ++a) qa[a][0] = qa[a][1] = 0u;
  uint4 gpre = make_uint4(0u, 0u, 0u, 0u);
  int npend = 0, pb0 = 0, pp0 = 0, pb1 = 0, pp1 = 0;

#pragma unroll 1
  for (int j = 0; j < ntl; ++j) {
    cp_wait<ST - 2>();
    __syncthreads();
    {
      const int jt = j + ST - 1;
      if (jt < ntl) issue_kv(jt, true);
      const int jp = j + PGR;
      if (jp < ntl) issue_pg(jp);
      cp_commit();
    }
    const int s = j % ST;
    const int t = lo + j;
    while (t >= s_ts[cb + 1]) ++cb;
    const uint32_t kbase = sm0 + s * STAGE;
    if (j == 0 || t == s_ts[cb]) {
      const uint8_t* qs = sm + s * STAGE + 2 * KVB;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float x[16];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const uint2 v = *reinterpret_cast<const uint2*>(qs + ((h * 8 + g) * 64 + 16 * jj + 4 * t4) * 2);
          x[4 * jj] = bf_lo(v.x); x[4 * jj + 1] = bf_hi(v.x); x[4 * jj + 2] = bf_lo(v.y); x[4 * jj + 3] = bf_hi(v.y);
        }
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
          for (int part = 0; part < 2; ++part) {
            const int jj = 2 * kk + part;
            const uint32_t lo16 = e4x2(x[4 * jj] * inv, x[4 * jj + 1] * inv);
            const uint32_t hi16 = e4x2(x[4 * jj + 2] * inv, x[4 * jj + 3] * inv);
            qa[2 * h + kk][part] = lo16 | (hi16 << 16);
          }
        }
      }
      if (tid < 128)
        gpre = __ldg(reinterpret_cast<const uint4*>(p.qkv + (long long)cb * W_QKV + G_OFF + (tid >> 3) * 64 + (tid & 7) * 8));
    }
    const int key0 = (t - s_ts[cb]) * BN;
    const int nval = s_seq[cb] + 1 - key0;

    float sa[NB][4];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      sa[nb][0] = sa[nb][1] = sa[nb][2] = sa[nb][3] = 0.f;
      const int kr = KPW * w + 8 * nb + (lane & 7);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int ch = 4 * hf + (lane >> 3);
        uint32_t r0, r1, r2, r3;
        ldsm4(kbase + kr * 128 + ((ch ^ (kr & 7)) << 4), r0, r1, r2, r3);
        if (hf == 0) {
          mma_e4m3(sa[nb], qa[0][0], 0u, qa[0][1], 0u, r0, r1);
          mma_e4m3(sa[nb], qa[1][0], 0u, qa[1][1], 0u, r2, r3);
        } else {
          mma_e4m3(sa[nb], 0u, qa[2][0], 0u, qa[2][1], r0, r1);
          mma_e4m3(sa[nb], 0u, qa[3][0], 0u, qa[3][1], r2, r3);
        }
      }
    }
    float mx_lo = NEG_INF, mx_hi = NEG_INF;
    const bool part = nval < BN;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float v = sa[nb][e] * sc;
        if (part && KPW * w + 8 * nb + 2 * t4 + (e & 1) >= nval) v = NEG_INF;
        sa[nb][e] = v;
      }
      mx_lo = fmaxf(mx_lo, fmaxf(sa[nb][0], sa[nb][1]));
      mx_hi = fmaxf(mx_hi, fmaxf(sa[nb][2], sa[nb][3]));
    }
    mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 1));
    mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
    mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 1));
    mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));
    const float mn_lo = fmaxf(m_lo, mx_lo), mn_hi = fmaxf(m_hi, mx_hi);
    const float al_lo = ex2(m_lo - mn_lo), al_hi = ex2(m_hi - mn_hi);
    m_lo = mn_lo; m_hi = mn_hi;
    float ps_lo = 0.f, ps_hi = 0.f;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      sa[nb][0] = ex2(sa[nb][0] - mn_lo); sa[nb][1] = ex2(sa[nb][1] - mn_lo);
      sa[nb][2] = ex2(sa[nb][2] - mn_hi); sa[nb][3] = ex2(sa[nb][3] - mn_hi);
      ps_lo += sa[nb][0] + sa[nb][1];
      ps_hi += sa[nb][2] + sa[nb][3];
    }
    l_lo = l_lo * al_lo + ps_lo;
    l_hi = l_hi * al_hi + ps_hi;
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
      for (int b2 = 0; b2 < 2; ++b2) {
        o[a][b2][0] *= al_lo; o[a][b2][1] *= al_lo; o[a][b2][2] *= al_hi; o[a][b2][3] *= al_hi;
      }
#pragma unroll
    for (int kq = 0; kq < NKQ; ++kq) {
      const uint32_t pA0 = pack_h2(sa[2 * kq][0], sa[2 * kq][1]);
      const uint32_t pA2 = pack_h2(sa[2 * kq + 1][0], sa[2 * kq + 1][1]);
      const uint32_t pB1 = pack_h2(sa[2 * kq][2], sa[2 * kq][3]);
      const uint32_t pB3 = pack_h2(sa[2 * kq + 1][2], sa[2 * kq + 1][3]);
      const int kr = KPW * w + 16 * kq + 8 * ((lane >> 3) & 1) + (lane & 7);
      const uint32_t vrow = kbase + KVB + kr * 128;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int q2 = 0; q2 < 2; ++q2) {
          const int ch = 4 * h + 2 * q2 + (lane >> 4);
          uint32_t r0, r1, r2, r3;
          ldsm4t(vrow + ((ch ^ (kr & 7)) << 4), r0, r1, r2, r3);
          const uint32_t e0 = prmt(r0, 0x3120u), e1 = prmt(r1, 0x3120u);
          const uint32_t e2 = prmt(r2, 0x3120u), e3 = prmt(r3, 0x3120u);
          const int cl = 2 * q2;
          if (h == 0) {
            mma_f16(o[cl][0], pA0, 0u, pA2, 0u, cvt_lo(e0), cvt_lo(e1));
            mma_f16(o[cl][1], pA0, 0u, pA2, 0u, cvt_hi(e0), cvt_hi(e1));
            mma_f16(o[cl + 1][0], pA0, 0u, pA2, 0u, cvt_lo(e2), cvt_lo(e3));
            mma_f16(o[cl + 1][1], pA0, 0u, pA2, 0u, cvt_hi(e2), cvt_hi(e3));
          } else {
            mma_f16(o[cl][0], 0u, pB1, 0u, pB3, cvt_lo(e0), cvt_lo(e1));
            mma_f16(o[cl][1], 0u, pB1, 0u, pB3, cvt_hi(e0), cvt_hi(e1));
            mma_f16(o[cl + 1][0], 0u, pB1, 0u, pB3, cvt_lo(e2), cvt_lo(e3));
            mma_f16(o[cl + 1][1], 0u, pB1, 0u, pB3, cvt_hi(e2), cvt_hi(e3));
          }
        }
      }
    }

    if (j == ntl - 1 || t + 1 == s_ts[cb + 1]) {
      float lq_lo = l_lo + __shfl_xor_sync(0xffffffffu, l_lo, 1);
      lq_lo += __shfl_xor_sync(0xffffffffu, lq_lo, 2);
      float lq_hi = l_hi + __shfl_xor_sync(0xffffffffu, l_hi, 1);
      lq_hi += __shfl_xor_sync(0xffffffffu, lq_hi, 2);
      __syncthreads();
      float* so = reinterpret_cast<float*>(sm + s * STAGE);
      float* sml = reinterpret_cast<float*>(sm + s * STAGE + 2 * KVB);
#pragma unroll
      for (int a = 0; a < 4; ++a) {
        *reinterpret_cast<float4*>(so + (w * 16 + g) * 64 + 16 * a + 4 * t4) =
            make_float4(o[a][0][0], o[a][1][0], o[a][0][1], o[a][1][1]);
        *reinterpret_cast<float4*>(so + (w * 16 + 8 + g) * 64 + 16 * a + 4 * t4) =
            make_float4(o[a][0][2], o[a][1][2], o[a][0][3], o[a][1][3]);
      }
      if (t4 == 0) {
        sml[w * 32 + g] = m_lo; sml[w * 32 + 8 + g] = m_hi;
        sml[w * 32 + 16 + g] = lq_lo; sml[w * 32 + 24 + g] = lq_hi;
      }
      __syncthreads();
      const int b = cb;
      const int r = (tid >> 3) & 15, d0 = (tid & 7) * 8;
      float M = -1.0e30f, L = 0.f, A[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) A[i] = 0.f;
      if (tid < 128) {
#pragma unroll
        for (int ww = 0; ww < NW; ++ww) M = fmaxf(M, sml[ww * 32 + r]);
#pragma unroll
        for (int ww = 0; ww < NW; ++ww) {
          const float f = ex2(sml[ww * 32 + r] - M);
          L += sml[ww * 32 + 16 + r] * f;
          const float4 u0 = *reinterpret_cast<const float4*>(so + (ww * 16 + r) * 64 + d0);
          const float4 u1 = *reinterpret_cast<const float4*>(so + (ww * 16 + r) * 64 + d0 + 4);
          A[0] += u0.x * f; A[1] += u0.y * f; A[2] += u0.z * f; A[3] += u0.w * f;
          A[4] += u1.x * f; A[5] += u1.y * f; A[6] += u1.z * f; A[7] += u1.w * f;
        }
      }
      const int cf = cta_of(s_ts[b]), cl2 = cta_of(s_ts[b + 1] - 1);
      const int parts = N > T ? s_ts[b + 1] - s_ts[b] : cl2 - cf + 1;
      bool epi = false;
      if (MRG == 0) {
        if (tid < 128) {
          float4* dst = reinterpret_cast<float4*>(p.wacc + ((long long)c * 16 + r) * 64 + d0);
          dst[0] = make_float4(A[0], A[1], A[2], A[3]);
          dst[1] = make_float4(A[4], A[5], A[6], A[7]);
          if ((tid & 7) == 0) { p.wml[(long long)c * 32 + r] = M; p.wml[(long long)c * 32 + 16 + r] = L; }
        }
      } else if (parts == 1) {
        epi = true;
      } else {
        const long long slot = (long long)c + b;
        if (tid < 128) {
          float4* dst = reinterpret_cast<float4*>(p.wacc + (slot * 16 + r) * 64 + d0);
          dst[0] = make_float4(A[0], A[1], A[2], A[3]);
          dst[1] = make_float4(A[4], A[5], A[6], A[7]);
          if ((tid & 7) == 0) { p.wml[slot * 32 + r] = M; p.wml[slot * 32 + 16 + r] = L; }
        }
        if (npend == 0) { pb0 = b; pp0 = parts; } else { pb1 = b; pp1 = parts; }
        ++npend;
      }
      if (epi && tid < 128) {
        const float vsc = __ldg(p.vs);
        float y[8], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { y[i] = A[i] / L * vsc; ss += y[i] * y[i]; }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const uint32_t gw[4] = {gpre.x, gpre.y, gpre.z, gpre.w};
        uint32_t ow[4];
#pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) {
          const float y0 = y[2 * k2] * inv / (1.f + __expf(-bf_lo(gw[k2])));
          const float y1 = y[2 * k2 + 1] * inv / (1.f + __expf(-bf_hi(gw[k2])));
          __nv_bfloat162 hb = __floats2bfloat162_rn(y0, y1);
          ow[k2] = *reinterpret_cast<uint32_t*>(&hb);
        }
        *reinterpret_cast<uint4*>(p.out + (long long)b * 1024 + r * 64 + d0) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
      }
#pragma unroll
      for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b2 = 0; b2 < 2; ++b2)
#pragma unroll
          for (int e = 0; e < 4; ++e) o[a][b2][e] = 0.f;
      m_lo = m_hi = -1.0e30f;
      l_lo = l_hi = 0.f;
    }
  }
  cp_wait<0>();
  if (MRG == 1 && npend > 0) {
    constexpr int NT_ = NW * 32;
    const bool par = NT_ >= 256;
    const int hf0 = par && npend == 2 ? (tid >> 7) : 0;
    const int lt = tid & 127;
    uint4 gq = make_uint4(0u, 0u, 0u, 0u);
    if (par && (npend == 2 || tid < 128))
      gq = __ldg(reinterpret_cast<const uint4*>(p.qkv + (long long)(hf0 ? pb1 : pb0) * W_QKV + G_OFF + ((lt >> 3) & 15) * 64 + (lt & 7) * 8));
    __threadfence();
    __syncthreads();
    if (tid == 0) s_flag = (atomicAdd(p.cnt + pb0, 1) == pp0 - 1);
    if (tid == 32 && npend == 2) s_ts[B + 2] = (atomicAdd(p.cnt + pb1, 1) == pp1 - 1);
    __syncthreads();
#pragma unroll 1
    for (int it = 0; it < (par ? 1 : npend); ++it) {
      const int hf = par ? hf0 : it;
      const bool act = par ? (npend == 2 || tid < 128) : (tid < 128);
      const int bq = hf ? pb1 : pb0;
      const int r = (lt >> 3) & 15, d0 = (lt & 7) * 8;
      const bool lastq = hf ? (s_ts[B + 2] != 0) : (s_flag != 0);
      const bool real = act && lastq;
      const bool dry = act && !lastq && p.def == 10;
      constexpr int MB2 = 12;
      if (real || dry) {
        if (real) {
          __threadfence();
        }
        float M = -1.0e30f, L = 0.f, A[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) A[i] = 0.f;
        const int cfq = real ? cta_of(s_ts[bq]) : 0, clq = real ? cta_of(s_ts[bq + 1] - 1) : MB2 - 1;
        const long long own = (long long)c + bq;
        const bool walk = real ? fdv : true;
        const int tend = s_ts[bq + 1];
        int ccw = cfq;
#pragma unroll 1
        for (int tq = s_ts[bq]; walk ? ccw <= clq : tq < tend;) {
          long long sl[MB2];
#pragma unroll
          for (int u = 0; u < MB2; ++u) {
            sl[u] = -1;
            if (walk) {
              if (ccw <= clq) { sl[u] = real ? (long long)ccw + bq : own; ++ccw; }
            } else if (u == 0) {
              const int cc = cta_of(tq);
              tq = (int)((long long)(cc + 1) * T / N);
              sl[u] = (long long)cc + bq;
            }
          }
          float ms[MB2], ls[MB2];
          float4 u0[MB2], u1[MB2];
#pragma unroll
          for (int u = 0; u < MB2; ++u) {
            const long long q = sl[u] < 0 ? sl[0] : sl[u];
            ms[u] = __ldcg(p.wml + q * 32 + r);
            ls[u] = __ldcg(p.wml + q * 32 + 16 + r);
            u0[u] = __ldcg(reinterpret_cast<const float4*>(p.wacc + (q * 16 + r) * 64 + d0));
            u1[u] = __ldcg(reinterpret_cast<const float4*>(p.wacc + (q * 16 + r) * 64 + d0 + 4));
          }
#pragma unroll
          for (int u = 0; u < MB2; ++u) {
            if (sl[u] < 0) break;
            const float mn = fmaxf(M, ms[u]);
            const float fa = ex2(M - mn), fw = ex2(ms[u] - mn);
            L = L * fa + ls[u] * fw;
            A[0] = A[0] * fa + u0[u].x * fw; A[1] = A[1] * fa + u0[u].y * fw; A[2] = A[2] * fa + u0[u].z * fw;
            A[3] = A[3] * fa + u0[u].w * fw; A[4] = A[4] * fa + u1[u].x * fw; A[5] = A[5] * fa + u1[u].y * fw;
            A[6] = A[6] * fa + u1[u].z * fw; A[7] = A[7] * fa + u1[u].w * fw;
            M = mn;
          }
        }
        if (real && lt == 0) p.cnt[bq] = 0;
        if (!par) gq = __ldg(reinterpret_cast<const uint4*>(p.qkv + (long long)bq * W_QKV + G_OFF + r * 64 + d0));
        const float vsc = __ldg(p.vs);
        float y[8], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { y[i] = A[i] / L * vsc; ss += y[i] * y[i]; }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const uint32_t gw[4] = {gq.x, gq.y, gq.z, gq.w};
        uint32_t ow[4];
#pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) {
          const float y0 = y[2 * k2] * inv / (1.f + __expf(-bf_lo(gw[k2])));
          const float y1 = y[2 * k2 + 1] * inv / (1.f + __expf(-bf_hi(gw[k2])));
          __nv_bfloat162 hb = __floats2bfloat162_rn(y0, y1);
          ow[k2] = *reinterpret_cast<uint32_t*>(&hb);
        }
        if (real || L < 0.f)
          *reinterpret_cast<uint4*>(p.out + (long long)bq * 1024 + r * 64 + d0) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
      }
    }
  }
}

struct KInfo { const void* fn; int nw, kpw, st, mrg, smem0, nt; };
#define FD_K(NW, KPW, ST, MRG) {(const void*)fd_attn<NW, KPW, ST, MRG>, NW, KPW, ST, MRG, Geo<NW, KPW, ST>::SMEM0, NW * 32},
static const KInfo KTAB[] = {
FD_KTAB_ENTRIES
};
static const int NKTAB = sizeof(KTAB) / sizeof(KTAB[0]);
static const int SMEM_MAX = 232448;
}

extern "C" int FD_SYM(count)() { return fd8::NKTAB; }
extern "C" int FD_SYM(info)(int id, int* out) {
  if (id < 0 || id >= fd8::NKTAB) return -1;
  const fd8::KInfo& k = fd8::KTAB[id];
  out[0] = k.nw; out[1] = k.st; out[2] = k.mrg; out[3] = k.smem0;
  cudaError_t e = cudaFuncSetAttribute(k.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, fd8::SMEM_MAX);
  if (e != cudaSuccess) { (void)cudaGetLastError(); return 1000 + (int)e; }
  cudaFuncAttributes fa;
  e = cudaFuncGetAttributes(&fa, k.fn);
  if (e != cudaSuccess) { (void)cudaGetLastError(); return 2000 + (int)e; }
  out[4] = fa.numRegs; out[5] = (int)fa.localSizeBytes;
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k.fn, k.nt, k.smem0 + 8 * 33 + 16) != cudaSuccess)
    (void)cudaGetLastError();
  out[6] = nb;
  return 0;
}
extern "C" int FD_SYM(launch)(int id, int N, int B, const void* qkv, void* kc, void* vc, const void* seq, const void* pt,
                              const void* loc, const void* ks, const void* vs, void* out, void* wacc, void* wml,
                              void* cnt, int maxp, int kv_rows, float qk_scale, int pdl, int early, int def,
                              void* stream) {
  if (id < 0 || id >= fd8::NKTAB) return -1;
  const fd8::KInfo& k = fd8::KTAB[id];
  const size_t smem = (size_t)k.smem0 + 8 * (size_t)(B + 1) + 16;
  if (smem > (size_t)fd8::SMEM_MAX || N < 1 || B < 1) return -2;
  fd8::Params prm;
  prm.qkv = (const uint16_t*)qkv; prm.kc = (uint8_t*)kc; prm.vc = (uint8_t*)vc;
  prm.seq = (const int*)seq; prm.pt = (const int*)pt; prm.loc = (const long long*)loc;
  prm.ks = (const float*)ks; prm.vs = (const float*)vs; prm.out = (uint16_t*)out;
  prm.wacc = (float*)wacc; prm.wml = (float*)wml; prm.cnt = (int*)cnt;
  prm.B = B; prm.maxp = maxp; prm.kv_rows = kv_rows; prm.pdl = pdl; prm.early = early; prm.qk_scale = qk_scale; prm.def = def;
  void* args[] = {&prm};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N);
  cfg.blockDim = dim3(k.nt);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  const cudaError_t le = cudaLaunchKernelExC(&cfg, k.fn, args);
  if (le != cudaSuccess) (void)cudaGetLastError();
  return (int)le;
}
"""


FD_INSTANCES = ((8, 32, 3, 1), (4, 32, 3, 1), (8, 16, 6, 1), (8, 16, 3, 1), (4, 32, 6, 0), (4, 32, 3, 0), (8, 16, 6, 0), (8, 16, 3, 0))


_FD = {"builder": None, "lib": None, "ok": {}, "why": None}


FD_CNT_OFFSET = 3 << 14


FD_MAX_BATCH = 512


def _fd_source() -> str:
	ents = "\n".join(f"FD_K({nw}, {kpw}, {st}, {mg})" for nw, kpw, st, mg in FD_INSTANCES)
	return FD_CUDA_SRC.replace("FD_KTAB_ENTRIES", ents)


def _fd_build() -> str:
	from torch.utils.cpp_extension import load_inline
	bdir = tempfile.mkdtemp(prefix="okc_dl8_fd_")
	kw = dict(name="okc_dl8_fd", cpp_sources="", cuda_sources=_fd_source(), extra_cflags=["-O2"],
		extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
		build_directory=bdir, verbose=False, is_python_module=False, with_cuda=True)
	try:
		return load_inline(no_implicit_headers=True, **kw)
	except TypeError:
		return load_inline(**kw)


class _FdBuilder(_VfBuilder):
	def _work(self):
		t = time.perf_counter()
		try:
			self.res = _fd_build()
		except BaseException as e:
			self.err = e
		self.secs = time.perf_counter() - t


def _fd_start():
	try:
		if _FD["builder"] is None:
			_FD["builder"] = _FdBuilder()
	except Exception as e:
		_FD["why"] = f"start {type(e).__name__}"


def _fd_join(t0: float):
	bld = _FD["builder"]
	if bld is None or _FD["lib"] is not None:
		return
	bld.thread.join(max(0.0, t0 + CM_BUILD_DEADLINE_SECONDS - time.perf_counter()))
	if bld.alive() or bld.res is None:
		_FD["why"] = "build running" if bld.alive() else f"build {type(bld.err).__name__}: {_err_text(bld.err)[:300]}"
		print(f"[fd] not available: {_FD['why']}", flush=True)
		return
	try:
		lib = ctypes.CDLL(bld.res)
		v, i = ctypes.c_void_p, ctypes.c_int
		lib.okc_r8fd_info.argtypes = [i, ctypes.POINTER(ctypes.c_int)]
		lib.okc_r8fd_info.restype = i
		lib.okc_r8fd_launch.argtypes = [i, i, i, v, v, v, v, v, v, v, v, v, v, v, v, i, i, ctypes.c_float, i, i, i, v]
		lib.okc_r8fd_launch.restype = i
		lib.okc_r8fd_count.restype = i
		n = lib.okc_r8fd_count()
		info = []
		for kid in range(n):
			arr = (ctypes.c_int * 8)()
			rc = lib.okc_r8fd_info(kid, arr)
			if rc == 0 and arr[5] == 0 and arr[6] >= 1:
				_FD["ok"][kid] = {"regs": arr[4], "occ": arr[6]}
			info.append(f"{kid}:{FD_INSTANCES[kid] if kid < len(FD_INSTANCES) else '?'} rc{rc} r{arr[4]} l{arr[5]} o{arr[6]}")
		_FD["lib"] = lib
		print(f"[fd] built in {bld.secs:.0f}s, joined at {time.perf_counter() - t0:.0f}s: " + " ".join(info), flush=True)
	except Exception as e:
		_FD["why"] = f"load {type(e).__name__}: {_err_text(e)[:200]}"
		print(f"[fd] {_FD['why']}", flush=True)


def _fd_kid(plan):
	if plan.get("kern") != "fd":
		return None
	nw = int(plan["warps"])
	if nw < 1 or int(plan["bn"]) % nw:
		return None
	key = (nw, int(plan["bn"]) // nw, int(plan["stages"]), int(plan["epi"]))
	if key not in FD_INSTANCES:
		return None
	kid = FD_INSTANCES.index(key)
	return kid if kid in _FD["ok"] else None


def _fd_ok(cfg, plan) -> bool:
	return (_FD["lib"] is not None and _fd_kid(plan) is not None and cfg["q_len"] == 1 and cfg["page_size"] == 1
		and not cfg["window"] and not cfg["rope_theta"] and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
		and cfg["head_dim"] == 64 and 1 <= cfg["batch"] <= FD_MAX_BATCH
		and cfg["batch"] + FD_CNT_OFFSET <= MAD_COUNTERS and 1 <= int(plan["splits"]) <= MAD_MAX_SPLITS
		and (int(plan["epi"]) == 1 or cfg["batch"] == 1) and int(plan.get("lm", 0)) in (0, 1, 2, 10))


FD_DEF = 0


def _fd_def(plan) -> int:
	lm = int(plan.get("lm", 0))
	return FD_DEF if (lm == 0 and int(plan["epi"]) == 1) else lm


def launch_fd(state, adata, plan):
	cfg = adata["config"]
	if not _fd_ok(cfg, plan):
		raise ValueError(f"bad fd plan {plan}")
	batch, hq, hkv = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"]
	kid = _fd_kid(plan)
	n = int(plan["splits"])
	mrg = int(plan["epi"])
	qkv = adata["qkv"]
	dev = qkv.device
	kc, vc = adata["k_cache"], adata["v_cache"]
	pt = adata["page_table"]
	slots = n + batch if mrg else n
	wacc = torch.empty(slots * 16 * 64, dtype=torch.float32, device=dev)
	wml = torch.empty(slots * 32, dtype=torch.float32, device=dev)
	out = torch.empty((batch, 1, hq * HEAD_DIM), dtype=torch.bfloat16, device=dev)
	cnt = state["mad"]["cnt"]
	if mrg and (cnt is None or batch + FD_CNT_OFFSET > cnt.numel()):
		raise ValueError("too many sequences for the counter buffer")
	cnt_ptr = cnt[FD_CNT_OFFSET:].data_ptr() if mrg else state["dummy_i32"].data_ptr()
	kw = _pdl_kw("attn_e")
	pdl, early = int(kw.get("PDL", 0)), int(kw.get("PDL_E", 0))
	qk_scale = float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E
	rc = _FD["lib"].okc_r8fd_launch(
		kid, n, batch, qkv.data_ptr(), kc.data_ptr(), vc.data_ptr(), adata["seq_lens"].data_ptr(), pt.data_ptr(),
		adata["cache_loc"].data_ptr(), adata["k_scale"].data_ptr(), adata["v_scale"].data_ptr(), out.data_ptr(),
		wacc.data_ptr(), wml.data_ptr(), cnt_ptr, pt.shape[1], kc.numel() // (hkv * HEAD_DIM), qk_scale, pdl, early,
		_fd_def(plan), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
	if rc != 0:
		raise RuntimeError(f"fd launch failed with code {rc}")
	if not mrg:
		sc = _mad_comb_sc(n)
		_comb[(batch, hq)](qkv, out, wacc, wml, adata["v_scale"], n, HQ=hq, HKV=hkv, L=1, MP=16, SC=sc, BDL=1,
			num_warps=4 if sc <= 64 else 8, num_stages=1, **_pdl_kw("attn"))
	return out


def _fd_val_cases(epi: int):
	if epi == 0:
		return [([7], 1.0, 3), ([4000], 1.0 / 64, 8), ([3000], 1.0, 132), ([1], 1.0 / 64, 1), ([255], 1.0, 2)]
	return [([7, 900, 3000], 1.0, 3), ([4000, 63, 1], 1.0 / 64, 8),
		([300, 5000, 2, 127, 128, 129, 255, 256], 1.0, 132), ([20000, 1, 19000], 1.0 / 64, 5),
		([1000, 2000], 1.0, 1)]


BNDC_CFGS = {1108: (8, 128, 1)}


F12_WARPS = 8


def _bucket(m: int):
	for b in BUCKETS:
		if m <= b:
			return b
	return None


def _sglang_prologue(state, qkv, positions, cache_loc, k_cache, v_cache, k_scale, v_scale, scaled: bool,
	rope: bool, tokens: int, hq=NUM_Q_HEADS, hkv=NUM_KV_HEADS, d=HEAD_DIM):
	if rope:
		q, k = state["qk_norm"](qkv, positions, state["cos_sin"])
	else:
		q, k = state["qk_norm"](qkv)
	v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
	k = k.reshape(tokens, hkv * d)
	if scaled:
		k, v = k / k_scale, v / v_scale
	store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
		k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
		cache_loc, reserved_skip_index=-1)
	return q.view(tokens, hq, d).to(FP8)


def _rob_model(cfg) -> bool:
	return ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == (NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM)
		and cfg["hidden"] == HIDDEN)


def _attention(state, data, qkv, tokens: int, bucket, mode=None):
	cfg = data["config"]
	if mode is None and (bucket is not None or _rob_model(cfg)):
		picked = _mad_plan(state, data, qkv)
		if picked is not None:
			return launch_mad(state, picked[0], picked[1]).view(tokens, -1)
	elif isinstance(mode, dict):
		adata = _mad_view(data, qkv)
		if adata is None or not _mad_supported(adata):
			raise ValueError("the fused attention kernel does not take this step")
		return launch_mad(state, adata, mode).view(tokens, -1)
	batch, length = cfg["batch"], cfg["q_len"]
	hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
	fuse = state["fuse"]
	k_cache, v_cache = data["k_cache"], data["v_cache"]
	scaled = cfg["kv_scale"] != 1.0
	rope = bool(cfg["rope_theta"])
	pro_cfg = fuse["prologue"].get((rope, bucket)) if (bucket is not None and not scaled) else None
	if pro_cfg is not None and _prologue_ok(qkv, data, tokens):
		q8 = launch_prologue(state, qkv, data["positions"], data["cache_loc"], k_cache, v_cache, rope, pro_cfg)
	else:
		q8 = _sglang_prologue(state, qkv, data["positions"], data["cache_loc"], k_cache, v_cache,
			data["k_scale"], data["v_scale"], scaled, rope, tokens, hq, hkv, d)
	gate = qkv[:, hq * d + 2 * hkv * d:]
	window = cfg["window"]
	descale = {}
	if scaled:
		descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
			v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
	out = flash_attn_with_kvcache(
		q=q8,
		k_cache=k_cache,
		v_cache=v_cache,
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
	o = out.reshape(tokens, hq * d).to(torch.bfloat16)
	ng = fuse["ngate"].get(bucket) if bucket is not None else None
	if ng is not None and _ngate_ok(o, qkv):
		return launch_ngate(o, qkv, ng)
	return state["o_norm_gate"](o, gate)


def _err_text(e: Exception) -> str:
	if hasattr(e, "src") and hasattr(e, "error_message"):
		node = getattr(e, "node", None)
		where = f"kernel line {node.lineno} " if hasattr(node, "lineno") else ""
		msg = where + str(e.error_message or repr(e.__cause__))
	else:
		msg = str(e) or repr(e)
	return " ".join(msg.split())[:300]


def _kernel_facts(kernel) -> str:
	try:
		ptx = kernel.asm.get("ptx", "")
		return (f"smem={kernel.metadata.shared} regs={kernel.n_regs} spills={kernel.n_spills} "
			f"tma={ptx.count('cp.async.bulk.tensor')} cp16={ptx.count('cp.async.cg.shared.global')} "
			f"ld16b={ptx.count('ld.global.b16')} wgmma={'wgmma.mma_async' in ptx}")
	except Exception as e:
		return f"facts {type(e).__name__}"


def _err_deep(e: Exception) -> str:
	inner, seen = e, 0
	while seen < 8 and getattr(inner, "__cause__", None) is not None and hasattr(inner.__cause__, "src"):
		inner, seen = inner.__cause__, seen + 1
	return _err_text(inner)


def _mad_t_rms(x):
	return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS)


def _mad_t_rope(x, pos, theta):
	inv_freq = 1.0 / (theta ** (torch.arange(0, HEAD_DIM, 2, device=x.device).float() / HEAD_DIM))
	ang = (pos.float()[..., None] * inv_freq).to(x.dtype)
	cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
	even, odd = x[..., 0::2], x[..., 1::2]
	return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _mad_rows_of(t, n):
	return t.view(torch.uint8)[n].view(FP8)


def _mad_ref(adata, qdtype=torch.bfloat16, acc=torch.float32):
	cfg = adata["config"]
	B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
	g, page, window = hq // hkv, cfg["page_size"], cfg["window"]
	qkv = adata["qkv"].to(acc).view(B, L, -1)
	q_in, k_in, v_in, gate = qkv.split([hq * 64, hkv * 64, hkv * 64, hq * 64], -1)
	pos = adata["seq_lens"].long()[:, None] + torch.arange(L, device=qkv.device)
	q = _mad_t_rms(q_in.reshape(B, L, hq, 64))
	k = _mad_t_rms(k_in.reshape(B, L, hkv, 64))
	if cfg["rope_theta"]:
		q, k = _mad_t_rope(q, pos, cfg["rope_theta"]), _mad_t_rope(k, pos, cfg["rope_theta"])
	if qdtype == torch.bfloat16:
		q = (q * cfg["qk_scale_factor"]).float().to(torch.bfloat16).to(acc)
	else:
		q = q.float().to(qdtype).to(acc) * cfg["qk_scale_factor"]
	v = v_in.reshape(B, L, hkv, 64)
	ks, vs = adata["k_scale"].to(acc), adata["v_scale"].to(acc)
	k_new = (k / ks).float().to(FP8).to(acc) * ks
	v_new = (v / vs).float().to(FP8).to(acc) * vs
	kf = adata["k_cache"].view(-1, hkv, 64)
	vf = adata["v_cache"].view(-1, hkv, 64)
	out = torch.empty((B, L, hq, 64), device=qkv.device, dtype=acc)
	for b in range(B):
		seq = int(adata["seq_lens"][b])
		first = max(0, seq - window + 1) if window else 0
		t = torch.arange(first, seq, device=qkv.device)
		rows = adata["page_table"][b].long()[t // page] * page + t % page
		keys = torch.cat([_mad_rows_of(kf, rows).float().to(acc) * ks, k_new[b]])
		vals = torch.cat([_mad_rows_of(vf, rows).float().to(acc) * vs, v_new[b]])
		tt = torch.cat([t, seq + torch.arange(L, device=qkv.device)])
		p = pos[b][:, None]
		vis = tt[None, :] <= p
		if window:
			vis &= tt[None, :] > p - window
		att = torch.einsum("lkgd,tkd->lkgt", q[b].view(L, hkv, g, 64), keys) * cfg["sm_scale"]
		att = att.masked_fill(~vis[:, None, None, :], float("-inf")).softmax(-1)
		out[b] = torch.einsum("lkgt,tkd->lkgd", att, vals).reshape(L, hq, 64)
	out = _mad_t_rms(out) * torch.sigmoid(gate.reshape(B, L, hq, 64))
	return out.reshape(B, L, hq * 64), k, v


def _mad_rel(a, b) -> float:
	e = float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))
	return e if e == e else float("inf")


def _mad_row_err(out, ref) -> float:
	o, r = out.float().reshape(-1, 64), ref.float().reshape(-1, 64)
	if not bool(torch.isfinite(o).all()):
		return float("inf")
	rn = r.norm(dim=-1)
	return float(((o - r).norm(dim=-1) / torch.maximum(rn, 0.1 * rn.mean()).clamp(min=1e-12)).max())


def _mad_check(adata, out, ref=None, tol=MAD_TOL):
	ref_out, k32, v32 = ref[:3] if ref is not None else _mad_ref(adata)
	err, worst = _mad_rel(out, ref_out), _mad_row_err(out, ref_out)
	if not (err <= tol and worst <= 5 * tol) and ref is not None and len(ref) > 3:
		err, worst = _mad_rel(out, ref[3]), _mad_row_err(out, ref[3])
	if not (err <= tol and worst <= 5 * tol):
		return f"out err {err:.2e} worst row {worst:.2e}"
	hkv = adata["config"]["num_kv_heads"]
	loc = adata["cache_loc"]
	for name, cache, want, scale in (("k", adata["k_cache"], k32, adata["k_scale"]),
		("v", adata["v_cache"], v32, adata["v_scale"])):
		got = _mad_rows_of(cache.view(-1, hkv * 64), loc).float().view_as(want) * scale.float()
		exp = (want.float() / scale.float()).to(FP8).float() * scale.float()
		e = _mad_rel(got, exp)
		if not e <= 2e-2:
			return f"new {name} rows err {e:.2e}"
	return None


def _mad_refs(adata, qf8: bool):
	ref = _mad_ref(adata)
	if qf8:
		ref = ref + (_mad_ref(adata, FP8)[0],)
	return ref


def _mad_scheduler(cache_seqlens, cu_seqlens_q, hq, hkv, page, length, window):
	if window or length != 1 or get_scheduler_metadata is None:
		return None
	return get_scheduler_metadata(
		batch_size=cache_seqlens.shape[0], max_seqlen_q=1, max_seqlen_k=int(cache_seqlens.max()),
		num_heads=hq, num_heads_k=hkv, headdim=HEAD_DIM, cache_seqlens=cache_seqlens, qkv_dtype=FP8,
		cu_seqlens_q=cu_seqlens_q, page_size=page, causal=True, num_splits=0)


def _mad_fill(shape, scale, device, gen):
	t = torch.empty(shape, dtype=FP8, device=device)
	flat = t.view(-1, shape[-1])
	step = 1 << 22
	for at in range(0, flat.shape[0], step):
		n = min(step, flat.shape[0] - at)
		flat[at:at + n] = (torch.randn((n, shape[-1]), generator=gen, device=device) / scale).to(FP8)
	return t


def _mad_synth(seqs, length, window, theta, page, hq, hkv, kv_scale, max_pages, device, seed, cache=None,
	edges=False):
	gen = torch.Generator(device=device).manual_seed(seed)
	B = len(seqs)
	L = length
	seq_lens = torch.tensor(seqs, dtype=torch.int64, device=device)
	pages_per = [-(-(s + L) // page) for s in seqs]
	total = B * max_pages
	if max(pages_per) > max_pages:
		raise ValueError("synthetic lengths exceed the page table")
	perm = torch.randperm(total, generator=gen, device=device).to(torch.int32)
	page_table = torch.full((B, max_pages), -1, dtype=torch.int32, device=device)
	o = 0
	for b, n in enumerate(pages_per):
		page_table[b, :n] = perm[o:o + n]
		o += n
	if cache is None:
		k_cache = _mad_fill((total, page, hkv, 64), kv_scale, device, gen)
		v_cache = _mad_fill((total, page, hkv, 64), kv_scale, device, gen)
	else:
		if cache[0].numel() < total * page * hkv * 64:
			raise ValueError("the shared synthetic cache is too small")
		k_cache = cache[0].view(-1)[: total * page * hkv * 64].view(total, page, hkv, 64)
		v_cache = cache[1].view(-1)[: total * page * hkv * 64].view(total, page, hkv, 64)
	q = (2 * torch.randn((B, L, hq, 64), generator=gen, device=device)).to(torch.bfloat16)
	if edges:
		qn = _mad_t_rms(q[:, 0].float())
		if theta:
			qn = _mad_t_rope(qn, seq_lens, theta)
		planted = (qn[:, :: hq // hkv] / kv_scale).to(FP8)
		kflat = k_cache.view(-1, hkv * 64).view(torch.uint8)
		for b in range(B):
			p = seqs[b]
			for t in ([p - window + 1, p - window] if window else [0]):
				if 0 <= t < p:
					kflat[int(page_table[b, t // page]) * page + t % page] = planted[b].reshape(-1).view(torch.uint8)
		if window and L > 1:
			qj = _mad_t_rms(q.float())
			if theta:
				qj = _mad_t_rope(qj, seq_lens[:, None] + torch.arange(L, device=device), theta)
			qj = (qj[:, :, :: hq // hkv] / kv_scale).to(FP8)
			for b in range(B):
				for j in range(1, L):
					t = seqs[b] + j - window
					if 0 <= t < seqs[b]:
						kflat[int(page_table[b, t // page]) * page + t % page] = qj[b, j].reshape(-1).view(torch.uint8)
	k_new = (2 * torch.randn((B, L, hkv, 64), generator=gen, device=device)).to(torch.bfloat16)
	v_new = torch.randn((B, L, hkv, 64), generator=gen, device=device).to(torch.bfloat16)
	gate = torch.randn((B, L, hq * 64), generator=gen, device=device).to(torch.bfloat16)
	qkv = torch.cat([q.flatten(2), k_new.flatten(2), v_new.flatten(2), gate], -1).contiguous()
	pos = seq_lens[:, None] + torch.arange(L, device=device)
	cache_loc = (torch.gather(page_table.long(), 1, pos // page) * page + pos % page).reshape(-1)
	cache_seqlens = (seq_lens + L).to(torch.int32)
	cu = torch.arange(0, B * L + 1, L, dtype=torch.int32, device=device)
	return {"qkv": qkv, "positions": pos.reshape(-1).contiguous(), "cache_loc": cache_loc.contiguous(),
		"cache_seqlens": cache_seqlens, "cu_seqlens_q": cu,
		"scheduler_metadata": _mad_scheduler(cache_seqlens, cu, hq, hkv, page, L, window),
		"k_cache": k_cache, "v_cache": v_cache,
		"k_scale": torch.tensor(kv_scale, dtype=torch.float32, device=device),
		"v_scale": torch.tensor(kv_scale, dtype=torch.float32, device=device),
		"page_table": page_table, "seq_lens": seq_lens.to(torch.int32),
		"config": {"batch": B, "q_len": L, "tokens": B * L, "hidden": HIDDEN, "num_q_heads": hq,
		"num_kv_heads": hkv, "head_dim": 64, "page_size": page, "window": window,
		"rope_theta": theta, "qk_scale_factor": MAD_QK_SCALE_FACTOR, "sm_scale": MAD_SM_SCALE,
		"kv_scale": kv_scale, "n_experts": N_EXPERTS, "top_k": TOP_K,
		"local_experts": LOCAL_EXPERTS}}


def _mad_val_cases(fam):
	kern, hq, hkv, length, page, win, rope, bn, warps, stages, epi, pf, lm, qf8 = fam
	if kern == "fd":
		return _fd_val_cases(epi)
	if win:
		seqs = [[5, 2047, 2700], [2048, 300, 4100], [1, 2049, 2900 + length]]
	else:
		seqs = [[7, 900, 3000], [4000, 63, 1]]
	split_opts = [1, 1, 1] if epi == 2 else [3, 8, 1]
	scales = [1.0, 1.0 / 64, 1.0]
	return [(s, scales[i % 3], split_opts[i % 3]) for i, s in enumerate(seqs)]


def _mad_reset_counters(state):
	try:
		cnt = state["mad"].get("cnt")
		if cnt is not None:
			cnt.zero_()
			torch.cuda.synchronize()
	except Exception as e:
		print(f"[attn] counter reset {type(e).__name__}", flush=True)


def _mad_counters_dirty(state) -> bool:
	cnt = state["mad"].get("cnt")
	return cnt is not None and bool(int(cnt.count_nonzero()))


def _mad_validate(state, fam) -> bool:
	mad = state["mad"]
	if fam in mad["valid"]:
		return True
	if fam in mad["bad"]:
		return False
	kern, hq, hkv, length, page, win, rope, bn, warps, stages, epi, pf, lm, qf8 = fam
	tc = time.perf_counter()
	try:
		for i, (seqs, scale, splits) in enumerate(_mad_val_cases(fam)):
			max_pages = -(-(max(seqs) + length + 70) // page)
			adata = _mad_synth(seqs, length, MAD_WINDOW if win else 0, ROPE_THETA if rope else 0.0, page, hq, hkv,
				scale, max_pages, state["dev"], seed=1000 + 17 * i + length, edges=True)
			plan = _mad_mk(kern, bn, warps, stages, epi, splits, pf, lm, qf8)
			ref = _mad_refs(adata, bool(qf8))
			for _ in range(2):
				out = launch_mad(state, adata, plan)
				torch.cuda.synchronize()
				why = _mad_check(adata, out, ref)
				if why is not None:
					raise RuntimeError(f"case {i} {seqs} scale {scale:g} splits {splits}: {why}")
			if epi == 1 and _mad_counters_dirty(state):
				raise RuntimeError("counters not reset")
	except Exception as e:
		mad["bad"].add(fam)
		_mad_reset_counters(state)
		print(f"[attn] val {_mad_fam_name(fam)} FAIL {type(e).__name__}: {_err_deep(e)}", flush=True)
		return False
	mad["valid"].add(fam)
	try:
		if int(fam[11]) >= 2 or (fam[0] == "bd" and fam[12]):
			print(f"[attn] fam {_mad_fam_name(fam)} {_kernel_facts(mad.get('last_k'))}", flush=True)
	except Exception:
		pass
	mad.setdefault("val_s", []).append(time.perf_counter() - tc)
	return True


def _mad_tune_lengths(batch: int, gen_seed: int, ctx=None):
	ctx = ATTN_TUNE_CTX if ctx is None else ctx
	if batch == 1:
		return [ctx]
	g = torch.Generator().manual_seed(gen_seed)
	u = torch.rand((batch,), generator=g)
	longest = math.ceil(ctx * (1 + ATTN_AGENTIC))
	return [int(x) for x in (ctx * (1 + ATTN_AGENTIC * (2 * u - 1))).long().clamp(1, longest)]


def _mad_tune_max_pages(batch: int, length: int, ctx=None):
	ctx = ATTN_TUNE_CTX if ctx is None else ctx
	longest = ctx if batch == 1 else math.ceil(ctx * (1 + ATTN_AGENTIC))
	return longest + length


def _mad_drop_dirty(state):
	mad = state["mad"]
	try:
		torch.cuda.synchronize()
		if _mad_counters_dirty(state):
			print("[attn] counters dirty: EPI 1 plans dropped", flush=True)
			mad["cnt"].zero_()
			mad["valid"] = {f for f in mad["valid"] if f[10] != 1}
			mad["plans"] = {k: p for k, p in mad["plans"].items() if p is None or p["epi"] != 1}
			torch.cuda.synchronize()
	except Exception as e:
		print(f"[attn] counter check {type(e).__name__}: {_err_text(e)}", flush=True)
		mad["plans"] = {k: p for k, p in mad["plans"].items() if p is None or p["epi"] != 1}


PDL_OFF = {"mode": 0, "kinds": None, "pf": {"ds": 0, "sw": 0}, "attn_early": 0, "moe0": 0, "side_hi": 0,
	"bnd_force": 0}


PDL_VARIANTS = {"off": dict(PDL_OFF)}


PDL_VARIANTS.update({"m2aem": {"mode": 2, "attn_early": 1, "moe0": 1}, "m2aemb": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16}, "m2aemh": {"mode": 2, "attn_early": 1, "moe0": 1, "side_hi": 1}, "x_na_b": {"mode": 2, "moe0": 1, "bnd_force": 16, "kinds": ["ds", "bnd", "glue", "router", "swapab", "gemm"]}})


PDL_VARIANTS.update({"x_ne_b": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "kinds": ["ds", "bnd", "glue", "router", "swapab", "gemm", "attn_e"]}})


PDL_VARIANTS.update({
	"m2aemb_pg": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "pg": ["o"], "qkv_end": 1},
	"m2aem_pg": {"mode": 2, "attn_early": 1, "moe0": 1, "pg": ["o"], "qkv_end": 1},
	"m2aemb_pgn": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "pg": ["o"]},
	"m2aem_pgn": {"mode": 2, "attn_early": 1, "moe0": 1, "pg": ["o"]},
	"m2aemb_pgp": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "pg": ["o", "pooler"], "qkv_end": 1},
	"m2aem_pgp": {"mode": 2, "attn_early": 1, "moe0": 1, "pg": ["o", "pooler"], "qkv_end": 1},
	"m2aemb_e": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "qkv_end": 1},
	"m2aemb_pgr": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "pg": ["o"], "qkv_end": 1, "rpre": 1},
	"m2aemb_pgpr": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "pg": ["o", "pooler"], "qkv_end": 1,
	"rpre": 1},
	"m2aemb_pgrh": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "pg": ["o"], "qkv_end": 1, "rpre": 1,
	"side_hi": 1},
	"m2aemb_pgprh": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "pg": ["o", "pooler"], "qkv_end": 1,
	"rpre": 1, "side_hi": 1},
	"m2aemb_pgrn": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "pg": ["o"], "rpre": 1},
	"m2aemb_pgs": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "pg": ["o"], "qkv_end": 1, "bnd_s": 1},
	"m2aemb_pgps": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "pg": ["o", "pooler"], "qkv_end": 1,
	"bnd_s": 1},
	"x_ne_b_pg": {"mode": 2, "attn_early": 1, "moe0": 1, "bnd_force": 16, "pg": ["o"], "qkv_end": 1,
	"kinds": ["ds", "bnd", "glue", "router", "swapab", "gemm", "attn_e"]},
	"x_na_b_pg": {"mode": 2, "moe0": 1, "bnd_force": 16, "pg": ["o"], "qkv_end": 1,
	"kinds": ["ds", "bnd", "glue", "router", "swapab", "gemm"]},
})


PDL_VARIANTS.update({"x_na_bA": {"mode": 2, "moe0": 1, "bnd_force": 16, "attn_early": 1,
	"kinds": ["ds", "bnd", "glue", "router", "swapab", "gemm", "attn"]},
	"x_na_bE": {"mode": 2, "moe0": 1, "bnd_force": 16, "attn_early": 1,
	"kinds": ["ds", "bnd", "glue", "router", "swapab", "gemm", "attnE"]}})


for _n in ('m2aemb_pgrn', 'm2aemb_pgr', 'x_na_bE', 'm2aemb', 'x_na_b', 'x_ne_b', 'm2aem'):
	PDL_VARIANTS[_n + "_c"] = dict(PDL_VARIANTS[_n], bndc=min(BNDC_CFGS))


PDL_TUNE_VARIANT = 'm2aem'


PDL_PRIOR = {(True, 1, 1): 'm2aemb_pgr', (False, 1, 1): 'm2aemb_pgr', (True, 1, 16): 'm2aem_pg', (False, 1, 16): 'off', (True, 1, 32): 'off', (False, 1, 32): 'off', (True, 8, 1): 'x_na_b', (False, 8, 1): 'm2aemb', (True, 8, 16): 'off', (False, 8, 16): 'off', (True, 8, 32): 'off', (False, 8, 32): 'off'}


PDL_PRIOR[(True, 8, 1)] = 'x_na_bE'


PDL_PRIOR[(True, 1, 1)] = 'm2aemb_pgrn'


def _pdl_set(name: str):
	v = PDL_VARIANTS[name]
	PDL_CFG.clear()
	PDL_CFG.update(json_copy(PDL_OFF))
	PDL_CFG.update(json_copy(v))


def json_copy(v):
	out = {}
	for k, x in v.items():
		if isinstance(x, dict):
			x = dict(x)
		elif k == "kinds" and x is not None:
			x = set(x)
		elif isinstance(x, list):
			x = tuple(x)
		out[k] = x
	return out


def _pdl_key(cfg):
	return (bool(cfg["window"]), int(cfg["q_len"]), int(cfg["batch"]))


def _pdl_select(state, cfg):
	p = state.get("pdl")
	if p is None:
		_pdl_set("off")
		return
	key = _pdl_key(cfg)
	name = p["shape"].get(key)
	if name is None:
		win, length, batch = key
		bucket = _bucket(length * batch)
		near = [(abs(b - batch), k) for k, n in p["shape"].items()
			for (w, l, b) in [k] if w == win and l == length and _bucket(l * b) == bucket]
		if not near:
			near = [(0, n[-1]) for n in sorted((_bucket(l * b) != bucket != 8, abs(math.log2(l * b / (length * max(1, batch)))),
				-l * b, (w, l, b)) for w, l, b in p["shape"] if w == win and b >= 1)[:1]]
		name = p["shape"][min(near)[1]] if near else p["default"]
	_pdl_set(name if name in PDL_VARIANTS else "off")


PDL_PRIOR_C = {}


for _k, _v in (PDL_PRIOR.items() if 1 else ()):
	if _k[1] * _k[2] <= 8 and _v != "off" and _v in PDL_VARIANTS and _k not in ():
		PDL_VARIANTS.setdefault(_v + "_c", dict(PDL_VARIANTS[_v], bndc=min(BNDC_CFGS)))
		PDL_PRIOR_C[_k] = _v + "_c"


PDL_VARIANTS['m2aem_c16'] = dict(PDL_VARIANTS['m2aem'], bndc=1108)


PDL_PRIOR_C.update({(False, 1, 16): 'm2aem_c16', (True, 1, 32): 'm2aem_c16', (False, 1, 32): 'm2aem_c16'})


PDL_VARIANTS['m2aemb_pgrn_cq1'] = dict(PDL_VARIANTS['m2aemb_pgrn_c'], pace=1)


PDL_PRIOR[(True, 1, 1)], PDL_PRIOR_C[(True, 1, 1)] = 'm2aemb_pgrn_c', 'm2aemb_pgrn_cq1'


PDL_VARIANTS['m2aemb_pgr_cq1'] = dict(PDL_VARIANTS['m2aemb_pgr_c'], pace=1)


PDL_PRIOR[(False, 1, 1)], PDL_PRIOR_C[(False, 1, 1)] = 'm2aemb_pgr_c', 'm2aemb_pgr_cq1'


PDL_PRIOR_C[(False, 1, 1)] = 'm2aemb_pgrn_cq1'


PDL_VARIANTS['fr32_sw16'] = dict(PDL_VARIANTS['m2aem_pg'], pf={'ds': 0, 'sw': 8, 'sw:pooler': 4}, pfl=['o', 'pooler'])


PDL_VARIANTS['fr32_fu16'] = dict(PDL_VARIANTS['m2aem_c16'], pf={'ds': 0, 'sw': 8, 'sw:pooler': 4}, pfl=['pooler'])


PDL_VARIANTS['fr32_sw32'] = dict(PDL_VARIANTS['m2aem_c16'], pf={'ds': 0, 'sw': 8}, pfl=['o', 'pooler'])


PDL_VARIANTS['fr32_fu32'] = dict(PDL_VARIANTS['m2aem_c16'], pf={'ds': 0, 'sw': 8}, pfl=['pooler'])


PDL_VARIANTS['hdx_v1sw'] = dict(PDL_VARIANTS['x_na_bE_c'], side_hi=1)


PDL_VARIANTS['hdx_v1fu'] = dict(PDL_VARIANTS['m2aemb_c'], side_hi=1)


PDL_PRIOR_C.update({(True, 8, 1): 'hdx_v1sw', (False, 8, 1): 'hdx_v1fu'})


PDL_PRIOR.update({(True, 1, 16): 'm2aem_pg', (False, 1, 16): 'm2aem_c16', (True, 1, 32): 'm2aem_c16', (False, 1, 32): 'm2aem_c16'})


PDL_PRIOR_C.update({(True, 1, 16): 'fr32_sw16', (False, 1, 16): 'fr32_fu16', (True, 1, 32): 'fr32_sw32', (False, 1, 32): 'fr32_fu32'})


PDL_VARIANTS['hdx_sw16c'] = dict(PDL_VARIANTS['m2aem_c16'], pf={'ds': 0, 'sw': 8, 'sw:pooler': 4}, pfl=['o', 'pooler'])


PDL_VARIANTS['fr32_fu32o'] = dict(PDL_VARIANTS['fr32_fu32'], pfl=['o', 'pooler'])


PDL_PRIOR_C.update({(True, 1, 16): 'hdx_sw16c', (False, 1, 32): 'fr32_fu32o', (True, 8, 16): 'm2aem_c16', (False, 8, 16): 'm2aem_c16'})


_AP_P1ATT_PD_FX_KEYS = {(True, 1, 1): 0, (False, 1, 1): 1, (True, 1, 16): 2, (False, 1, 16): 3, (True, 1, 32): 4,
	(False, 1, 32): 5, (True, 8, 1): 6, (False, 8, 1): 7, (True, 8, 16): 8, (False, 8, 16): 9,
	(True, 8, 32): 10, (False, 8, 32): 11}


_AP_P1ATT_PD_FX_IDX_KEY = {v: k for k, v in _AP_P1ATT_PD_FX_KEYS.items()}


_AP_P1ATT_PD_FX_NAMES = ("d1sw", "d1fu", "d16sw", "d16fu", "d32sw", "d32fu", "v1sw", "v1fu", "v16sw", "v16fu", "v32sw",
	"v32fu")


_AP_P1ATT_PD_FX_SERVE = {"attn": (1, 2, 4)}


_AP_P1ATT_PD2_PLAN = ((4, 4, 0, 1), 8, 4)


_AP_P1ATT_PD2_KID = 16


_AP_P1ATT_PD_FX = {"state": None, "weights": None, "ctx": None, "mode": None, "st": {}, "active": {}, "checks": [],
	"failed": None, "fallback": [], "build": None, "prep_s": 0.0, "check_s": 0.0}


_AP_P1ATT_PD_FX_PLAN = {1: ((4, 5, 0, 1), 132, 3), 4: ((4, 2, 0, 0), 8, 1)}


_AP_P1ATT_PD_FX_INST = tuple(dict.fromkeys(p[0] for p in _AP_P1ATT_PD_FX_PLAN.values()))


_AP_P1ATT_PD_FX_LIB = {}


AP_P1ATT_PD_FX_PD_CUDA_SRC = r'''#define PD_SYM(n) okc_archpd_##n
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define FDD __device__ __forceinline__
namespace pdk{
struct Params{
const uint16_t*qkv;
uint8_t*kc;
uint8_t*vc;
const int*seq;
const int*pt;
const long long*loc;
const long long*pos;
const float*rope;
const float*ks;
const float*vs;
uint16_t*out;
float*wacc;
float*wml;
int*cnt;
unsigned long long*st;
int B,S,R,maxp,kv_rows,win,npos,rope_on,pdl,early;
float qk_scale;
};
FDD uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
FDD void cp16(uint32_t dst,const void*src,int sz){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src),"r"(sz):"memory");
}
FDD void cp4(uint32_t dst,const void*src,int sz){
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"::"r"(dst),"l"(src),"r"(sz):"memory");
}
FDD void cp_commit(){asm volatile("cp.async.commit_group;\n":::"memory");}
template<int N>FDD void cp_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N):"memory");}
FDD void griddep_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}
FDD void griddep_launch(){asm volatile("griddepcontrol.launch_dependents;\n":::"memory");}
FDD float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}
FDD int ld_nc32(const int*p){int v;asm volatile("ld.global.nc.b32 %0, [%1];":"=r"(v):"l"(p));return v;}
FDD unsigned long long gtime(){
unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;
}
FDD unsigned smid_(){unsigned r;asm volatile("mov.u32 %0, %%smid;":"=r"(r));return r;}
FDD void ldsm4(uint32_t a,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
:"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(a));
}
FDD void ldsm4t(uint32_t a,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
:"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(a));
}
FDD void mma_e4m3(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
"{%0, %1, %2, %3};\n"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
:"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
FDD void mma_f16(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
"{%0, %1, %2, %3};\n"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
:"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
FDD uint32_t prmt(uint32_t a,uint32_t sel){
uint32_t r;asm("prmt.b32 %0, %1, 0, %2;":"=r"(r):"r"(a),"r"(sel));return r;
}
FDD uint32_t cvt_lo(uint32_t x){
uint32_t y;
asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %1;\ncvt.rn.f16x2.e4m3x2 %0, lo;\n}\n":"=r"(y):"r"(x));
return y;
}
FDD uint32_t cvt_hi(uint32_t x){
uint32_t y;
asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %1;\ncvt.rn.f16x2.e4m3x2 %0, hi;\n}\n":"=r"(y):"r"(x));
return y;
}
FDD uint32_t pack_h2(float lo,float hi){
uint32_t r;asm("cvt.rn.f16x2.f32 %0, %1, %2;":"=r"(r):"f"(hi),"f"(lo));return r;
}
FDD uint32_t e4x2(float lo,float hi){
uint16_t r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(r):"f"(hi),"f"(lo));return(uint32_t)r;
}
FDD float bf_lo(uint32_t w){return __uint_as_float(w<<16);}
FDD float bf_hi(uint32_t w){return __uint_as_float(w&0xFFFF0000u);}
#define NEG_INF __int_as_float(0xff800000)
constexpr int W_QKV=2304,K_OFF=1024,V_OFF=1152,G_OFF=1280;
constexpr int MAXK=2048;
template<int NW,int ST>
struct Geo{
static constexpr int NT=NW*32;
static constexpr int BN=NW*32;
static constexpr int KVB=BN*128;
static constexpr int STAGE=2*KVB;
static constexpr int RPP=NT/8;
static constexpr int NPASS=BN/RPP;
static constexpr int OFF_Q=ST*STAGE;
static constexpr int OFF_G=OFF_Q+2048;
static constexpr int OFF_NR=OFF_G+2048;
static constexpr int OFF_ML=OFF_NR+256;
static constexpr int OFF_PG=OFF_ML+NW*128;
static constexpr int OFF_MISC=OFF_PG+MAXK*4;
static constexpr int SMEM=OFF_MISC+64;
static_assert(NW*4096<=STAGE,"warp-merge scratch");
static_assert(NT*40<=STAGE,"finalize scratch");
};
FDD void epi8(const Params&p,const uint8_t*sm_g,int b,int r,int d0,float L,const float*A,bool live,
float vsc){
float y[8],ss=0.f;
#pragma unroll
for(int i=0;i<8;++i){y[i]=A[i]/L*vsc;ss+=y[i]*y[i];}
ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
ss+=__shfl_xor_sync(0xffffffffu,ss,4);
if(!live)return;
const float inv=rsqrtf(ss*(1.f/64.f)+1e-5f);
const uint4 gv=*reinterpret_cast<const uint4*>(sm_g+(r*64+d0)*2);
const uint32_t gw[4]={gv.x,gv.y,gv.z,gv.w};
uint32_t ow[4];
#pragma unroll
for(int k2=0;k2<4;++k2){
const float y0=y[2*k2]*inv/(1.f+__expf(-bf_lo(gw[k2])));
const float y1=y[2*k2+1]*inv/(1.f+__expf(-bf_hi(gw[k2])));
__nv_bfloat162 hb=__floats2bfloat162_rn(y0,y1);
ow[k2]=*reinterpret_cast<uint32_t*>(&hb);
}
*reinterpret_cast<uint4*>(p.out+(long long)b*1024+r*64+d0)=make_uint4(ow[0],ow[1],ow[2],ow[3]);
}
template<int NW,int ST,int MRG,int FS>
__global__ void __launch_bounds__(NW*32,1)pd_attn(const Params p){
using GE=Geo<NW,ST>;
static_assert(FS||ST>=2,"ST 1 needs the full-stage prologue");
static_assert(MRG==0,"trimmed: MRG 0 (partials for the head's _comb) only");
constexpr int PRO=FS?ST:ST-1;
constexpr int NB=4,NKQ=2;
constexpr int NT=GE::NT,BN=GE::BN,KVB=GE::KVB,STAGE=GE::STAGE,RPP=GE::RPP,NPASS=GE::NPASS;
extern __shared__ __align__(16)uint8_t sm[];
const int tid=threadIdx.x,w=tid>>5,lane=tid&31,g=lane>>2,t4=lane&3;
const int s=blockIdx.x,b=blockIdx.y,S=p.S;
const uint32_t sm0=smem_u32(sm);
int*pgs=reinterpret_cast<int*>(sm+GE::OFF_PG);
unsigned long long*stp=(p.st!=nullptr&&tid==0)?p.st+((long long)b*S+s)*16:nullptr;
if(stp){stp[0]=gtime();stp[15]=smid_();}
if(p.pdl>=2)griddep_launch();
const int seq=ld_nc32(p.seq+b);
const float vs_r=__ldg(p.vs),ks_r=__ldg(p.ks);
const int lo_b=p.win>0?max(seq-p.win+1,0):0;
const int n=seq-lo_b;
const int per=(n+S-1)/S;
const int t_lo=lo_b+s*per;
const int ncached=max(min(t_lo+per,seq)-t_lo,0);
const bool last=(s==S-1);
const int nkeys=ncached+(last?1:0);
const int ntl=(nkeys+BN-1)/BN;
const int jn=last?ncached/BN:-1;
const int*ptb=p.pt+(long long)b*p.maxp+t_lo;
for(int i=tid;i<ncached;i+=NT)cp4(smem_u32(pgs+i),ptb+i,4);
cp_commit();
cp_wait<0>();
__syncthreads();
if(stp)stp[1]=gtime();
const int prow=tid>>3,pch=tid&7;
auto issue_kv=[&](int jt,bool meta){
const uint32_t kb=sm0+(jt%ST)*STAGE;
#pragma unroll
for(int i=0;i<NPASS;++i){
const int rr=prow+RPP*i;
const int li=jt*BN+rr;
const uint32_t dst=kb+rr*128+((pch^(rr&7))<<4);
if(li<ncached){
const long long off=(long long)pgs[li]*128+pch*16;
cp16(dst,p.kc+off,16);
cp16(dst+KVB,p.vc+off,16);
}else if(last&&li==ncached){
if(meta){
const uint4 kv=*reinterpret_cast<const uint4*>(sm+GE::OFF_NR+pch*16);
const uint4 vv=*reinterpret_cast<const uint4*>(sm+GE::OFF_NR+128+pch*16);
*reinterpret_cast<uint4*>(sm+(jt%ST)*STAGE+rr*128+((pch^(rr&7))<<4))=kv;
*reinterpret_cast<uint4*>(sm+(jt%ST)*STAGE+KVB+rr*128+((pch^(rr&7))<<4))=vv;
}
}else{
cp16(dst,p.kc,0);
cp16(dst+KVB,p.vc,0);
}
}
};
const bool early=p.early==1||p.pdl==0;
const int pro_a=(p.early>=2&&p.pdl!=0)?p.early-2:PRO;
if(early&&p.pdl!=0){
#pragma unroll 1
for(int jt=0;jt<PRO;++jt){
if(jt<ntl)issue_kv(jt,false);
cp_commit();
}
}
float rc[8],rs[8];
float c_r=1.f,s_r=0.f;
#pragma unroll
for(int i=0;i<8;++i){rc[i]=1.f;rs[i]=0.f;}
if(p.rope_on){
long long pq=__ldg(p.pos+b);
pq=pq<0?0:(pq>=p.npos?p.npos-1:pq);
const float*rr0=p.rope+pq*64;
#pragma unroll
for(int jj=0;jj<4;++jj)
#pragma unroll
for(int u=0;u<2;++u){
rc[2*jj+u]=__ldg(rr0+8*jj+2*t4+u);
rs[2*jj+u]=__ldg(rr0+32+8*jj+2*t4+u);
}
if(last&&w<2){c_r=__ldg(rr0+lane);s_r=__ldg(rr0+32+lane);}
}
if(p.pdl>=1)griddep_wait();
if(stp)stp[2]=gtime();
const uint16_t*qb=p.qkv+(long long)b*W_QKV;
uint2 qr[2][4];
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int jj=0;jj<4;++jj)
qr[h][jj]=__ldg(reinterpret_cast<const uint2*>(qb+(h*8+g)*64+16*jj+4*t4));
uint4 gv=make_uint4(0u,0u,0u,0u);
if(tid<128)gv=__ldg(reinterpret_cast<const uint4*>(qb+G_OFF)+tid);
uint32_t xr=0u;
const bool nrw=last&&w<4;
if(nrw)xr=__ldg(reinterpret_cast<const uint32_t*>(qb+(w<2?K_OFF:V_OFF)+(w&1)*64+2*lane));
if(!(early&&p.pdl!=0)){
#pragma unroll 1
for(int jt=0;jt<PRO&&jt<pro_a;++jt){
if(jt<ntl)issue_kv(jt,false);
cp_commit();
}
}
if(tid<128)*reinterpret_cast<uint4*>(sm+GE::OFF_G+tid*16)=gv;
if(nrw){
const int h=w&1;
const bool isk=w<2;
const float ks=ks_r,vs=vs_r;
float x0=bf_lo(xr),x1=bf_hi(xr);
uint32_t q8;
if(isk){
float ss=x0*x0+x1*x1;
#pragma unroll
for(int o=16;o>=1;o>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o);
const float inv=rsqrtf(ss*(1.f/64.f)+1e-5f);
float e=x0*inv,od=x1*inv;
if(p.rope_on){const float e2=e*c_r-od*s_r;od=e*s_r+od*c_r;e=e2;}
q8=e4x2(e/ks,od/ks);
}else{
q8=e4x2(x0/vs,x1/vs);
}
const long long lc=__ldg(p.loc+b);
if(lc>=0&&lc<p.kv_rows)
*reinterpret_cast<uint16_t*>((isk?p.kc:p.vc)+lc*128+h*64+2*lane)=(uint16_t)q8;
*reinterpret_cast<uint16_t*>(sm+GE::OFF_NR+(isk?0:128)+h*64+2*lane)=(uint16_t)q8;
}
__syncthreads();
if(last&&jn<PRO&&jn<ntl&&tid<16){
const int rr=ncached-jn*BN,ch=tid&7;
const uint4 v=*reinterpret_cast<const uint4*>(sm+GE::OFF_NR+(tid>>3)*128+ch*16);
*reinterpret_cast<uint4*>(sm+(jn%ST)*STAGE+(tid>>3)*KVB+rr*128+((ch^(rr&7))<<4))=v;
}
uint32_t qa[4][2];
{
#pragma unroll
for(int h=0;h<2;++h){
float x[16];
#pragma unroll
for(int jj=0;jj<4;++jj){
const uint2 v=qr[h][jj];
x[4*jj]=bf_lo(v.x);x[4*jj+1]=bf_hi(v.x);x[4*jj+2]=bf_lo(v.y);x[4*jj+3]=bf_hi(v.y);
}
float ss=0.f;
#pragma unroll
for(int i=0;i<16;++i)ss+=x[i]*x[i];
ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
const float inv=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int i=0;i<16;++i)x[i]*=inv;
if(p.rope_on){
#pragma unroll
for(int jj=0;jj<4;++jj){
#pragma unroll
for(int u=0;u<2;++u){
const float c=rc[2*jj+u],sn=rs[2*jj+u];
const float e=x[4*jj+2*u],od=x[4*jj+2*u+1];
x[4*jj+2*u]=e*c-od*sn;
x[4*jj+2*u+1]=e*sn+od*c;
}
}
}
#pragma unroll
for(int kk=0;kk<2;++kk){
#pragma unroll
for(int part=0;part<2;++part){
const int jj=2*kk+part;
const uint32_t lo16=e4x2(x[4*jj],x[4*jj+1]);
const uint32_t hi16=e4x2(x[4*jj+2],x[4*jj+3]);
qa[2*h+kk][part]=lo16|(hi16<<16);
}
}
}
}
if(stp)stp[3]=gtime();
if(!(early&&p.pdl!=0)&&pro_a<PRO){
#pragma unroll 1
for(int jt=pro_a;jt<PRO;++jt){
if(jt<ntl)issue_kv(jt,false);
cp_commit();
}
}
const float sc=p.qk_scale*ks_r;
float o[4][2][4];
#pragma unroll
for(int a=0;a<4;++a)
#pragma unroll
for(int b2=0;b2<2;++b2)
#pragma unroll
for(int e=0;e<4;++e)o[a][b2][e]=0.f;
float m_lo=-1.0e30f,m_hi=-1.0e30f,l_lo=0.f,l_hi=0.f;
#pragma unroll 1
for(int j=0;j<ntl;++j){
if constexpr(FS){if(j==0)cp_wait<ST-1>();else cp_wait<ST-2>();}else cp_wait<ST-2>();
__syncthreads();
if(stp&&j==0)stp[4]=gtime();
{
const int jt=j+ST-1;
if(!FS||j>0){
if(jt<ntl)issue_kv(jt,true);
cp_commit();
}
}
const int sg_=j%ST;
const uint32_t kbase=sm0+sg_*STAGE;
const int nval=nkeys-j*BN;
float sa[NB][4];
#pragma unroll
for(int nb=0;nb<NB;++nb){
sa[nb][0]=sa[nb][1]=sa[nb][2]=sa[nb][3]=0.f;
const int kr=32*w+8*nb+(lane&7);
#pragma unroll
for(int hf=0;hf<2;++hf){
const int ch=4*hf+(lane>>3);
uint32_t r0,r1,r2,r3;
ldsm4(kbase+kr*128+((ch^(kr&7))<<4),r0,r1,r2,r3);
if(hf==0){
mma_e4m3(sa[nb],qa[0][0],0u,qa[0][1],0u,r0,r1);
mma_e4m3(sa[nb],qa[1][0],0u,qa[1][1],0u,r2,r3);
}else{
mma_e4m3(sa[nb],0u,qa[2][0],0u,qa[2][1],r0,r1);
mma_e4m3(sa[nb],0u,qa[3][0],0u,qa[3][1],r2,r3);
}
}
}
float mx_lo=NEG_INF,mx_hi=NEG_INF;
const bool part=nval<BN;
#pragma unroll
for(int nb=0;nb<NB;++nb){
#pragma unroll
for(int e=0;e<4;++e){
float v=sa[nb][e]*sc;
if(part&&32*w+8*nb+2*t4+(e&1)>=nval)v=NEG_INF;
sa[nb][e]=v;
}
mx_lo=fmaxf(mx_lo,fmaxf(sa[nb][0],sa[nb][1]));
mx_hi=fmaxf(mx_hi,fmaxf(sa[nb][2],sa[nb][3]));
}
mx_lo=fmaxf(mx_lo,__shfl_xor_sync(0xffffffffu,mx_lo,1));
mx_lo=fmaxf(mx_lo,__shfl_xor_sync(0xffffffffu,mx_lo,2));
mx_hi=fmaxf(mx_hi,__shfl_xor_sync(0xffffffffu,mx_hi,1));
mx_hi=fmaxf(mx_hi,__shfl_xor_sync(0xffffffffu,mx_hi,2));
const float mn_lo=fmaxf(m_lo,mx_lo),mn_hi=fmaxf(m_hi,mx_hi);
const float al_lo=ex2(m_lo-mn_lo),al_hi=ex2(m_hi-mn_hi);
m_lo=mn_lo;m_hi=mn_hi;
float ps_lo=0.f,ps_hi=0.f;
#pragma unroll
for(int nb=0;nb<NB;++nb){
sa[nb][0]=ex2(sa[nb][0]-mn_lo);sa[nb][1]=ex2(sa[nb][1]-mn_lo);
sa[nb][2]=ex2(sa[nb][2]-mn_hi);sa[nb][3]=ex2(sa[nb][3]-mn_hi);
ps_lo+=sa[nb][0]+sa[nb][1];
ps_hi+=sa[nb][2]+sa[nb][3];
}
l_lo=l_lo*al_lo+ps_lo;
l_hi=l_hi*al_hi+ps_hi;
#pragma unroll
for(int a=0;a<4;++a)
#pragma unroll
for(int b2=0;b2<2;++b2){
o[a][b2][0]*=al_lo;o[a][b2][1]*=al_lo;o[a][b2][2]*=al_hi;o[a][b2][3]*=al_hi;
}
#pragma unroll
for(int kq=0;kq<NKQ;++kq){
const uint32_t pA0=pack_h2(sa[2*kq][0],sa[2*kq][1]);
const uint32_t pA2=pack_h2(sa[2*kq+1][0],sa[2*kq+1][1]);
const uint32_t pB1=pack_h2(sa[2*kq][2],sa[2*kq][3]);
const uint32_t pB3=pack_h2(sa[2*kq+1][2],sa[2*kq+1][3]);
const int kr=32*w+16*kq+8*((lane>>3)&1)+(lane&7);
const uint32_t vrow=kbase+KVB+kr*128;
#pragma unroll
for(int h=0;h<2;++h){
#pragma unroll
for(int q2=0;q2<2;++q2){
const int ch=4*h+2*q2+(lane>>4);
uint32_t r0,r1,r2,r3;
ldsm4t(vrow+((ch^(kr&7))<<4),r0,r1,r2,r3);
const uint32_t e0=prmt(r0,0x3120u),e1=prmt(r1,0x3120u);
const uint32_t e2=prmt(r2,0x3120u),e3=prmt(r3,0x3120u);
const int cl=2*q2;
if(h==0){
mma_f16(o[cl][0],pA0,0u,pA2,0u,cvt_lo(e0),cvt_lo(e1));
mma_f16(o[cl][1],pA0,0u,pA2,0u,cvt_hi(e0),cvt_hi(e1));
mma_f16(o[cl+1][0],pA0,0u,pA2,0u,cvt_lo(e2),cvt_lo(e3));
mma_f16(o[cl+1][1],pA0,0u,pA2,0u,cvt_hi(e2),cvt_hi(e3));
}else{
mma_f16(o[cl][0],0u,pB1,0u,pB3,cvt_lo(e0),cvt_lo(e1));
mma_f16(o[cl][1],0u,pB1,0u,pB3,cvt_hi(e0),cvt_hi(e1));
mma_f16(o[cl+1][0],0u,pB1,0u,pB3,cvt_lo(e2),cvt_lo(e3));
mma_f16(o[cl+1][1],0u,pB1,0u,pB3,cvt_hi(e2),cvt_hi(e3));
}
}
}
}
}
cp_wait<0>();
if(stp)stp[5]=gtime();
float lq_lo=l_lo+__shfl_xor_sync(0xffffffffu,l_lo,1);
lq_lo+=__shfl_xor_sync(0xffffffffu,lq_lo,2);
float lq_hi=l_hi+__shfl_xor_sync(0xffffffffu,l_hi,1);
lq_hi+=__shfl_xor_sync(0xffffffffu,lq_hi,2);
__syncthreads();
const int sfin=ntl>0?(ntl-1)%ST:0;
float*so=reinterpret_cast<float*>(sm+sfin*STAGE);
float*sml=reinterpret_cast<float*>(sm+GE::OFF_ML);
#pragma unroll
for(int a=0;a<4;++a){
*reinterpret_cast<float4*>(so+(w*16+g)*64+16*a+4*t4)=
make_float4(o[a][0][0],o[a][1][0],o[a][0][1],o[a][1][1]);
*reinterpret_cast<float4*>(so+(w*16+8+g)*64+16*a+4*t4)=
make_float4(o[a][0][2],o[a][1][2],o[a][0][3],o[a][1][3]);
}
if(t4==0){
sml[w*32+g]=m_lo;sml[w*32+8+g]=m_hi;
sml[w*32+16+g]=lq_lo;sml[w*32+24+g]=lq_hi;
}
__syncthreads();
const int r=(tid>>3)&15,d0=(tid&7)*8;
float M=-1.0e30f,L=0.f,A[8];
#pragma unroll
for(int i=0;i<8;++i)A[i]=0.f;
if(tid<128){
#pragma unroll
for(int ww=0;ww<NW;++ww)M=fmaxf(M,sml[ww*32+r]);
#pragma unroll
for(int ww=0;ww<NW;++ww){
const float f=ex2(sml[ww*32+r]-M);
L+=sml[ww*32+16+r]*f;
const float4 u0=*reinterpret_cast<const float4*>(so+(ww*16+r)*64+d0);
const float4 u1=*reinterpret_cast<const float4*>(so+(ww*16+r)*64+d0+4);
A[0]+=u0.x*f;A[1]+=u0.y*f;A[2]+=u0.z*f;A[3]+=u0.w*f;
A[4]+=u1.x*f;A[5]+=u1.y*f;A[6]+=u1.z*f;A[7]+=u1.w*f;
}
}
if(S==1){
if(tid<128)epi8(p,sm+GE::OFF_G,b,r,d0,L,A,true,vs_r);
if(stp)stp[8]=gtime();
return;
}
const long long slot=(long long)b*S+s;
if(tid<128){
float4*dst=reinterpret_cast<float4*>(p.wacc+(slot*16+r)*64+d0);
dst[0]=make_float4(A[0],A[1],A[2],A[3]);
dst[1]=make_float4(A[4],A[5],A[6],A[7]);
if((tid&7)==0){p.wml[slot*32+r]=M;p.wml[slot*32+16+r]=L;}
}
if(MRG==0){
if(stp)stp[6]=gtime();
return;
}
}
struct KInfo{const void*fn;int nw,st,mrg,smem,nt,fs;};
#define PD_K(NW, ST, MRG, FS) {(const void*)pd_attn<NW, ST, MRG, FS>, NW, ST, MRG, Geo<NW, ST>::SMEM, NW * 32, FS},
static const KInfo KTAB[]={
PD_K(4,5,0,1)
PD_K(4,2,0,0)
};
static const int NKTAB=sizeof(KTAB)/sizeof(KTAB[0]);
static const KInfo KPD2[]={
PD_K(4,4,0,1)
};
static const KInfo*kget(int id){return id==16?KPD2:(id>=0&&id<NKTAB?KTAB+id:nullptr);}
}
extern "C" int PD_SYM(info)(int id,int*out){
const pdk::KInfo*kp=pdk::kget(id);
if(!kp)return-1;
const pdk::KInfo&k=*kp;
out[0]=k.nw;out[1]=k.st;out[2]=k.mrg;out[3]=k.smem;out[7]=k.fs;
cudaError_t e=cudaFuncSetAttribute(k.fn,cudaFuncAttributeMaxDynamicSharedMemorySize,k.smem);
if(e!=cudaSuccess){(void)cudaGetLastError();return 1000+(int)e;}
cudaFuncAttributes fa;
e=cudaFuncGetAttributes(&fa,k.fn);
if(e!=cudaSuccess){(void)cudaGetLastError();return 2000+(int)e;}
out[4]=fa.numRegs;out[5]=(int)fa.localSizeBytes;
int nb=0;
if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,k.fn,k.nt,k.smem)!=cudaSuccess)(void)cudaGetLastError();
out[6]=nb;
return 0;
}
extern "C" int PD_SYM(launch)(int id,int S,int B,int R,const void*qkv,void*kc,void*vc,const void*seq,
const void*pt,const void*loc,const void*pos,const void*rope,const void*ks,
const void*vs,void*out,void*wacc,void*wml,void*cnt,void*stamps,int maxp,
int kv_rows,int win,int npos,int rope_on,float qk_scale,int pdl,int early,
int max_keys,void*stream){
const pdk::KInfo*kp=pdk::kget(id);
if(!kp)return-1;
const pdk::KInfo&k=*kp;
if(S<1||B<1||(max_keys+S-1)/S>pdk::MAXK)return-2;
pdk::Params prm;
prm.qkv=(const uint16_t*)qkv;prm.kc=(uint8_t*)kc;prm.vc=(uint8_t*)vc;
prm.seq=(const int*)seq;prm.pt=(const int*)pt;prm.loc=(const long long*)loc;prm.pos=(const long long*)pos;
prm.rope=(const float*)rope;prm.ks=(const float*)ks;prm.vs=(const float*)vs;prm.out=(uint16_t*)out;
prm.wacc=(float*)wacc;prm.wml=(float*)wml;prm.cnt=(int*)cnt;prm.st=(unsigned long long*)stamps;
prm.B=B;prm.S=S;prm.R=R;prm.maxp=maxp;prm.kv_rows=kv_rows;prm.win=win;prm.npos=npos;
prm.rope_on=rope_on;prm.pdl=pdl;prm.early=early;prm.qk_scale=qk_scale;
void*args[]={&prm};
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(S,B);
cfg.blockDim=dim3(k.nt);
cfg.dynamicSmemBytes=k.smem;
cfg.stream=(cudaStream_t)stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=pdl?1:0;
cudaError_t le=cudaLaunchKernelExC(&cfg,k.fn,args);
if(le!=cudaSuccess){(void)cudaGetLastError();return(int)le;}
return 0;
}
'''


class _ap_p1att_pd_fx_Call:
	__slots__ = ("slot", "idx", "name", "data", "state", "cfg", "tokens", "head")

	def __init__(self, slot, idx, data, state, head):
		self.slot, self.idx, self.name, self.data, self.state, self.head = (slot, idx, _AP_P1ATT_PD_FX_NAMES[idx], data,
			state, head)
		self.cfg = data["config"]
		self.tokens = int(self.cfg["tokens"])

	def pdl_kw(self, kind, **kw):
		return _pdl_kw(kind, **kw)

	@property
	def stream(self):
		return int(torch.cuda.current_stream().cuda_stream)


def _ap_p1att_pd_fx_index(cfg):
	try:
		if (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["hidden"]) != (
			NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, HIDDEN):
			return None
		if int(cfg["page_size"]) != 1 or float(cfg["kv_scale"]) != 1.0:
			return None
		return _AP_P1ATT_PD_FX_KEYS.get((bool(cfg["window"]), int(cfg["q_len"]), int(cfg["batch"])))
	except Exception:
		return None


def _ap_p1att_pd_fx_tensors(obj, out=None):
	out = [] if out is None else out
	if isinstance(obj, torch.Tensor):
		out.append(obj)
	elif isinstance(obj, (tuple, list)):
		for o in obj:
			_ap_p1att_pd_fx_tensors(o, out)
	elif isinstance(obj, dict):
		for o in obj.values():
			_ap_p1att_pd_fx_tensors(o, out)
	return out


def _ap_p1att_pd_fx_activate(drop=()):
	active = {}
	for s, sh in _AP_P1ATT_PD_FX_SERVE.items():
		for i in sh:
			if (s, i) not in drop:
				active.setdefault(i, set()).add(s)
	_AP_P1ATT_PD_FX["active"] = {i: frozenset(v) for i, v in active.items() if v}


def _ap_p1att_pd_fx_off(why):
	_AP_P1ATT_PD_FX["failed"] = why
	_AP_P1ATT_PD_FX["active"] = {}
	print(f"[ap] p1att_pd_fx: {why}: the head's code everywhere", flush=True)


def _ap_p1att_pd_fx_build_start():
	box = {"err": None, "secs": None}

	def _work():
		t = time.perf_counter()
		try:
			_ap_p1att_pd_fx_build()
		except BaseException as e:
			box["err"] = e
		box["secs"] = time.perf_counter() - t
	th = threading.Thread(target=_work, daemon=True)
	box["thread"] = th
	_AP_P1ATT_PD_FX["build"] = box
	th.start()


def _ap_p1att_pd_fx_attach(state):
	t = time.perf_counter()
	try:
		b = _AP_P1ATT_PD_FX["build"]
		if b is not None:
			b["thread"].join(300.0)
			if b["thread"].is_alive():
				raise RuntimeError("build() still runs after 300 s")
			if b["err"] is not None:
				raise RuntimeError(f"build() failed: {type(b['err']).__name__}: {str(b['err'])[-800:]}")
		_AP_P1ATT_PD_FX["st"] = {"attn": _ap_p1att_pd_fx_prepare(_AP_P1ATT_PD_FX["weights"], state)}
		torch.cuda.synchronize()
	except Exception as e:
		_ap_p1att_pd_fx_off(f"adapter build / prepare failed: {type(e).__name__}: {str(e)[-800:]}")
	_AP_P1ATT_PD_FX["prep_s"] = time.perf_counter() - t


def _ap_p1att_pd_fx_slot(slot, head, *args):
	c = _AP_P1ATT_PD_FX["ctx"]
	if c is None or slot not in c[1]:
		return head()
	idx, _, data, state = c
	il = _ap_p1att_pd_fx_Call(slot, idx, data, state, head)
	if _AP_P1ATT_PD_FX["mode"] == "check":
		return _ap_p1att_pd_fx_check_one(slot, il, args)
	return _ap_p1att_pd_fx_launch_attn(_AP_P1ATT_PD_FX["st"].get(slot), il, *args)


def _ap_p1att_pd_fx_rel(a, b):
	a, b = a.double(), b.double()
	d = float((a - b).norm())
	n = float(b.norm())
	return d / n if n > 0 else (0.0 if d == 0 else float("inf")), float((a - b).abs().max()) if a.numel() else 0.0


def _ap_p1att_pd_fx_bits(t):
	t = t.detach().reshape(-1).contiguous()
	return t.view(torch.uint8) if t.numel() else t


def _ap_p1att_pd_fx_cmp(got, want):
	gt, wt = _ap_p1att_pd_fx_tensors(got), _ap_p1att_pd_fx_tensors(want)
	if len(gt) != len(wt):
		return False, float("inf"), float("inf"), 1.0, f"{len(gt)} tensors vs the head's {len(wt)}"
	bit, rel, mx, idm = True, 0.0, 0.0, 0.0
	for k, (g, w) in enumerate(zip(gt, wt)):
		if g.shape != w.shape or g.dtype != w.dtype:
			return False, float("inf"), float("inf"), 1.0, f"tensor {k}: {tuple(g.shape)} {g.dtype} vs {tuple(w.shape)} {w.dtype}"
		if torch.equal(_ap_p1att_pd_fx_bits(g), _ap_p1att_pd_fx_bits(w)):
			continue
		bit = False
		if not g.is_floating_point():
			idm = max(idm, float((g != w).float().mean()))
			continue
		gf, wf = g.float(), w.float()
		fin_w, fin_g = torch.isfinite(wf), torch.isfinite(gf)
		if bool((fin_w & ~fin_g).any()):
			return False, float("inf"), float("inf"), idm, f"tensor {k}: non-finite where the head's is finite"
		m = fin_w & fin_g
		r, mm = _ap_p1att_pd_fx_rel(gf[m], wf[m])
		rel, mx = max(rel, r), max(mx, mm)
	return bit, rel, mx, idm, ""


def _ap_p1att_pd_fx_check_one(slot, il, args):
	st = _AP_P1ATT_PD_FX["st"].get(slot)
	data = il.data
	loc = data["cache_loc"]
	kv = (data["k_cache"].view(-1, NUM_KV_HEADS * HEAD_DIM), data["v_cache"].view(-1, NUM_KV_HEADS * HEAD_DIM))
	before = tuple(c[loc].clone() for c in kv)

	def _restore():
		for c, bf in zip(kv, before):
			c[loc] = bf

	def _grab(res):
		return (_ap_p1att_pd_fx_tensors(res)[0].clone(),) + tuple(c[loc].clone() for c in kv)

	torch.cuda.synchronize()
	ref_c = _grab(il.head())
	torch.cuda.synchronize()
	_restore()
	torch.cuda.synchronize()
	out = _ap_p1att_pd_fx_launch_attn(st, il, *args)
	torch.cuda.synchronize()
	got = _grab(out)
	bit, rel, mx, idm, why = _ap_p1att_pd_fx_cmp(got, ref_c)
	hh = None
	if not bit and not why:
		res_after = got
		_restore()
		ref2 = _grab(il.head())
		torch.cuda.synchronize()
		hb, hrel, _, hidm, _ = _ap_p1att_pd_fx_cmp(ref2, ref_c)
		hh = (hb, hrel, hidm)
		for c, r in zip(kv, res_after[1:]):
			c[loc] = r
		torch.cuda.synchronize()
	tol, id_tol = _AP_P1ATT_PD_FX_TOL, 0.02
	ok = bit or (not why and (rel <= tol or (hh is not None and rel <= 4 * hh[1]))
		and (idm <= id_tol or (hh is not None and idm <= 4 * hh[2])))
	rec = {"slot": slot, "idx": il.idx, "bitwise": bit, "rel": rel, "ok": True}
	try:
		adata = _mad_view(data, args[1])
		if adata is None:
			raise ValueError("qkv is not the fused kernels' view")
		ref3 = _mad_refs(adata, True)
		o = _ap_p1att_pd_fx_tensors(out)[0].view(adata["config"]["batch"], adata["config"]["q_len"], -1)
		r = _mad_check(adata, o, ref3, MAD_TOL)
		rec["mad"] = r or "ok"
		if r is not None:
			ok = False
	except Exception as e:
		rec["mad"] = f"error {type(e).__name__}: {str(e)[:200]}"
		ok = False
	rec["ok"] = bool(ok)
	_AP_P1ATT_PD_FX["checks"].append(rec)
	print(f"[ap] check {slot} #{il.idx} {il.name}: {'bitwise' if bit else f'rel {rel:.2e}'} (tol {tol:g})"
		+ (f" ids {idm:.3f}" if idm else "") + (f" head-vs-head {hh[1]:.2e}" if hh else "")
		+ f" attention check {rec['mad']}" + (f" {why}" if why else "")
		+ (" ok" if ok else " FAIL: the head's code at this shape"), flush=True)
	return out


_AP_P1ATT_PD_FX_TOL = 0.15


def _ap_p1att_pd_fx_build():
	from torch.utils.cpp_extension import load_inline
	kw = dict(name="okc_ilpd", cpp_sources="", cuda_sources=AP_P1ATT_PD_FX_PD_CUDA_SRC, extra_cflags=["-O2"],
		extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
		build_directory=tempfile.mkdtemp(prefix="okc_ilpd_"), verbose=False, is_python_module=False,
		with_cuda=True)
	try:
		_AP_P1ATT_PD_FX_LIB["so"] = load_inline(no_implicit_headers=True, **kw)
	except TypeError:
		_AP_P1ATT_PD_FX_LIB["so"] = load_inline(**kw)


def _ap_p1att_pd_fx_prepare(weights, state):
	lib = ctypes.CDLL(_AP_P1ATT_PD_FX_LIB["so"])
	v, i = ctypes.c_void_p, ctypes.c_int
	lib.okc_archpd_launch.argtypes = [i, i, i, i] + [v] * 15 + [i, i, i, i, i, ctypes.c_float, i, i, i, v]
	lib.okc_archpd_launch.restype = i
	lib.okc_archpd_info.argtypes = [i, ctypes.POINTER(ctypes.c_int)]
	lib.okc_archpd_info.restype = i
	facts = {}
	for kid, inst in enumerate(_AP_P1ATT_PD_FX_INST):
		arr = (ctypes.c_int * 8)()
		rc = lib.okc_archpd_info(kid, arr)
		if rc != 0 or arr[6] < 1:
			raise RuntimeError(f"pd instance {inst}: info rc {rc}, occupancy {arr[6]}")
		facts[inst] = {"kid": kid, "smem": arr[3], "regs": arr[4], "local": arr[5], "occ": arr[6]}
	arr = (ctypes.c_int * 8)()
	rc = lib.okc_archpd_info(_AP_P1ATT_PD2_KID, arr)
	if rc == 0 and arr[6] >= 1 and (arr[0], arr[1], arr[2], arr[7]) == _AP_P1ATT_PD2_PLAN[0]:
		facts[_AP_P1ATT_PD2_PLAN[0]] = {"kid": _AP_P1ATT_PD2_KID, "smem": arr[3], "regs": arr[4], "local": arr[5],
			"occ": arr[6]}
	else:
		print(f"[ap] u6 pd2: pd instance {_AP_P1ATT_PD2_PLAN[0]}: info rc {rc}, {list(arr)}: the head's code at #2",
			flush=True)
	print(f"[il] p1att_pd: pd instances {facts}", flush=True)
	return {"lib": lib, "facts": facts, "cnt": torch.zeros(256, dtype=torch.int32, device=state["dev"])}


def _ap_p1att_pd_fx_launch_attn(st, il, data, qkv):
	cfg = data["config"]
	inst, S, early = _AP_P1ATT_PD2_PLAN if il.idx == 2 else _AP_P1ATT_PD_FX_PLAN[il.idx]
	kc, vc, pt = data["k_cache"], data["v_cache"], data["page_table"]
	win = int(cfg["window"])
	maxk = min(pt.shape[1], win) if win else pt.shape[1]
	if -(-maxk // S) > 2048:
		S = -(-maxk // 2048)
	kid = st["facts"][inst]["kid"]
	B = cfg["batch"]
	dev = qkv.device
	out = torch.empty((B, 1, 1024), dtype=torch.bfloat16, device=dev)
	wacc = torch.empty(B * S * 16 * 64, dtype=torch.float32, device=dev)
	wml = torch.empty(B * S * 32, dtype=torch.float32, device=dev)
	cs = il.state["cos_sin"]
	qk_scale = float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) * LOG2E
	pdl = 2 if il.pdl_kw("attn_e") else 0
	rc = st["lib"].okc_archpd_launch(
		kid, S, B, -1, qkv.data_ptr(), kc.data_ptr(), vc.data_ptr(), data["seq_lens"].data_ptr(), pt.data_ptr(),
		data["cache_loc"].data_ptr(), data["positions"].data_ptr(), cs.data_ptr(), data["k_scale"].data_ptr(),
		data["v_scale"].data_ptr(), out.data_ptr(), wacc.data_ptr(), wml.data_ptr(), st["cnt"].data_ptr(), None,
		pt.shape[1], kc.numel() // 128, win, cs.shape[0], 1 if cfg["rope_theta"] else 0, qk_scale, pdl, early, maxk,
		ctypes.c_void_p(il.stream))
	if rc != 0:
		raise RuntimeError(f"pd launch rc {rc} at #{il.idx}")
	sc = _mad_comb_sc(S)
	_comb[(B, 16)](qkv, out, wacc, wml, data["v_scale"], S, HQ=16, HKV=2, L=1, MP=16, SC=sc, BDL=1, GSL=_bal_gsl(qkv),
		num_warps=4 if sc <= 64 else 8, num_stages=1, **_pdl_kw("attn"))
	return out.view(il.tokens, -1)


def _red_vf(p):
	k = None if p is None else _vf_kid(p[1])
	return k is not None and (k == VFP_KID or not VF_INSTANCES[k][5])


_red_att0 = _attention


_RED_SEEN = set()


def _attention(state, data, qkv, tokens: int, bucket, mode=None):
	if qkv.dtype == torch.float32:
		k = (tokens, bool(data["config"]["window"]))
		if mode is not None or not _red_vf(_mad_plan(state, data, qkv)):
			q = qkv.to(torch.bfloat16)
			qkv.zero_()
			qkv = q
			k = k + ("guard",)
		if k not in _RED_SEEN:
			_RED_SEEN.add(k)
			print(f"[red] {'guard (BF16 copy, zeroed)' if len(k) > 2 else 'served'} qkv_gate/128 at {tokens} tokens"
				f" window {k[1]}", flush=True)
	return _red_att0(state, data, qkv, tokens, bucket, mode)


BAL_SHAPES = (0, 1)


_BAL = {"ok": 0, "pend": None, "buf": None, "used": 0, "gsl": 0, "tail": 0, "seen": set()}


def _bal_gsl(qkv):
	if _BAL["pend"] is None or qkv.data_ptr() != _BAL["pend"]:
		return 0
	_BAL["used"] = 1
	return _BAL["gsl"]


def _bal_fill(qkv):
	n = LAYERS["qkv_gate"][0]
	s = _BAL["buf"][n:].view(torch.float32).view(F12_WARPS, -1)
	v = s[0].clone()
	for k in range(1, F12_WARPS):
		v += s[k]
	qkv.view(-1)[n - v.numel():n] = v.to(torch.bfloat16)
	_BAL["pend"], _BAL["used"] = None, 2


def _bal_sel(state, data):
	cfg = data["config"]
	i = _ap_p1att_pd_fx_index(cfg) if state.get("bal") and cfg["tokens"] == 1 else None
	if i not in BAL_SHAPES:
		return 0
	if state is _AP_P1ATT_PD_FX["state"] and "attn" in (_AP_P1ATT_PD_FX["active"] or {}).get(i, ()):
		return 1
	p = _mad_plan(state, data, torch.empty((1, LAYERS["qkv_gate"][0]), dtype=torch.bfloat16, device="meta"))
	return int(p is not None and p[1]["kern"] == "bd" and p[1]["epi"] == 0)


_bal_att0 = _attention


def _attention(state, data, qkv, tokens: int, bucket, mode=None):
	if _BAL["pend"] == qkv.data_ptr() and (mode is not None or not _bal_sel(state, data)):
		_bal_fill(qkv)
	return _bal_att0(state, data, qkv, tokens, bucket, mode)
# ---------------------------------------------------------------------------------------------------------------
# XB board twin: this problem's interface around the layer file's attention stage (new code; everything above is the
# layer file's)
# ---------------------------------------------------------------------------------------------------------------

# The plan the layer ran per scored shape (sliding?, q_len, batch) in S20X's judged run: the "[picks] attn" line of
# job dd4a395422fa4d5e. Names are _mad_plan_name(plan); _xa_plan parses them back and checks the round trip.
XA_PICKS = {(False, 8, 32): "vf8b128w4s4e08x132", (False, 8, 16): "vf8b128w4s4e08x132",
            (False, 1, 32): "fdb256w8s3e1S8x132", (False, 1, 16): "fdb256w8s3e1S8x132",
            (False, 1, 1): "bdb64w4s5e0x132", (False, 8, 1): "vf1b64w4s2e08x330",
            (True, 1, 1): "bdb64w8s1e0Wx32", (True, 1, 16): "bdb64w4s3e0x16", (True, 1, 32): "bdb64w4s5e1x8",
            (True, 8, 1): "madb32w4s1e0W8x64", (True, 8, 16): "vf9b64w4s2e08x10", (True, 8, 32): "vf10b64w4s2e08x10"}
# The PDL variant per scored shape: the judged "[pdl] picks" line of the same run (stage P).
XA_PDL = {(True, 1, 1): "m2aemb_pgrn_cq1", (False, 1, 1): "m2aemb_pgrn_cq1", (True, 1, 16): "hdx_sw16c",
          (False, 1, 16): "fr32_fu16", (True, 1, 32): "fr32_sw32", (False, 1, 32): "fr32_fu32o",
          (True, 8, 1): "hdx_v1sw", (False, 8, 1): "hdx_v1fu", (True, 8, 16): "m2aem_c16", (False, 8, 16): "m2aem_c16",
          (True, 8, 32): "off", (False, 8, 32): "off"}
# fd plans carry the FD_PLANS 'def' as lm ('S' in the name): the judged fd pick is FD_PLANS group [[0, 132, 10]].
XA_FD_LM = 10
_XA = {"state": None, "why": None, "qk_norm": {}}


def _xa_plan(name: str) -> dict:
    """A plan dict from its _mad_plan_name (the inverse of the layer's naming; checked by the round trip)."""
    import re as _re
    m = _re.fullmatch(r"(bd|mad|fd|vf\d+)b(\d+)w(\d+)s(\d+)e(\d)(P|L2|W[24]?)?(M\d+|S)?(8)?x(\d+)", name)
    if m is None:
        raise ValueError(f"plan name {name}")
    kern, bn, warps, stages, epi, pfs, lms, q8, splits = m.groups()
    if pfs is None:
        pf = 0
    elif pfs == "P":
        pf = 1
    elif pfs == "L2":
        pf = 5
    elif pfs == "W":
        pf = 2
    else:
        pf = 2 + int(math.log2(int(pfs[1:])))
    lm = 0 if lms is None else (int(lms[1:]) if lms.startswith("M") else (XA_FD_LM if kern == "fd" else 1))
    plan = _mad_mk(kern, int(bn), int(warps), int(stages), int(epi), int(splits), pf, lm, 1 if q8 else 0)
    if _mad_plan_name(plan) != name:
        raise ValueError(f"plan name {name} parses to {_mad_plan_name(plan)}")
    return plan


def _xa_cfg(cfg) -> dict:
    """This problem's config with the two fields the layer's config adds (tokens, hidden)."""
    c = dict(cfg)
    c["tokens"] = int(cfg["batch"]) * int(cfg["q_len"])
    c["hidden"] = HIDDEN
    return c


def _xa_model_cfg(win: bool, length: int, batch: int) -> dict:
    return {"batch": batch, "q_len": length, "tokens": batch * length, "hidden": HIDDEN, "num_q_heads": NUM_Q_HEADS,
            "num_kv_heads": NUM_KV_HEADS, "head_dim": HEAD_DIM, "page_size": 1, "window": MAD_WINDOW if win else 0,
            "rope_theta": ROPE_THETA if win else 0.0, "qk_scale_factor": MAD_QK_SCALE_FACTOR, "sm_scale": MAD_SM_SCALE,
            "kv_scale": 1.0}


def _xa_qk_norm(hq: int, hkv: int):
    """SGLang's FusedQKNorm for a head layout (the layer builds the model's 16 / 2 one; the dp tests use 128 / 16)."""
    key = (int(hq), int(hkv))
    if key not in _XA["qk_norm"]:
        _XA["qk_norm"][key] = FusedQKNorm(head_dim=HEAD_DIM, num_q_heads=key[0], num_kv_heads=key[1], eps=RMS_EPS)
    return _XA["qk_norm"][key]


def _xa_state(dev) -> dict:
    """The attention part of the layer's prepare() state (_baseline_state + prepare's state.update)."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=dev) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=dev), inv_freq)
    state = {"dev": dev,
             "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
             "qk_norm": _xa_qk_norm(NUM_Q_HEADS, NUM_KV_HEADS),
             "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
             "side_stream": torch.cuda.Stream(dev),
             "side_stream_hi": torch.cuda.Stream(dev, priority=torch.cuda.Stream.priority_range()[1]),
             "dummy_f32": torch.zeros(1, device=dev, dtype=torch.float32),
             "dummy_i32": torch.zeros(1, device=dev, dtype=torch.int32),
             "plan": {}, "front": {},
             "mad": {"plans": {}, "valid": set(), "bad": set(), "picks": [], "val_s": [],
                     "cnt": torch.zeros(MAD_COUNTERS, device=dev, dtype=torch.int32)},
             "fuse": {"prologue": {}, "attn_bnd": {}, "ffn_bnd": {}, "lid": False, "route": {}, "rmsn": {},
                      "ngate": {}}}
    del freqs
    # the layer's state after its _tune: stage P's per-shape picks, default "off" (_tune's last PDL line)
    state["pdl"] = {"shape": dict(XA_PDL), "default": "off", "forced_off": set()}
    return state


def _xa_scored_data(state, win: bool, length: int, batch: int, seed: int):
    """A synthetic step at a scored shape (ctx 80000, agentic lengths above batch 1, page 1), the layer's stage E draw."""
    seqs = _mad_tune_lengths(batch, seed)
    return _mad_synth(seqs, length, MAD_WINDOW if win else 0, ROPE_THETA if win else 0.0, 1, NUM_Q_HEADS, NUM_KV_HEADS,
                      1.0, _mad_tune_max_pages(batch, length), state["dev"], seed=seed)


def _xa_setup(dev):
    t0 = time.perf_counter()
    _vf_start()
    _fd_start()
    _AP_P1ATT_PD_FX.update(state=None, checks=[], fallback=[], failed=None, weights=None, prep_s=0.0, check_s=0.0)
    _ap_p1att_pd_fx_activate()
    _ap_p1att_pd_fx_build_start()
    state = _xa_state(dev)
    # (the layer's _pdl_probe runs on its boundary / norm kernels, which this file does not carry; it passed in the
    # judged runs, whose per-shape picks XA_PDL are)
    _pdl_set(PDL_TUNE_VARIANT)  # the layer's stages A-F (stage E's validations among them) run under its tune variant
    for name, join in (("vf", _vf_join), ("fd", _fd_join)):
        try:
            join(t0)
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] join {type(e).__name__}: {_err_text(e)}", flush=True)
    mad = state["mad"]
    scored = {(k[0], k[1], k[2]): k for k in _rob_scored_keys()}
    lines = []
    for key, name in XA_PICKS.items():
        try:
            plan = _xa_plan(name)
            cfg = _xa_model_cfg(*key)
            if not _mad_plan_ok(cfg, plan):
                raise ValueError("plan does not cover the layout")
            ok = _mad_validate(state, _mad_family(cfg, plan))
            if ok:
                mad["plans"][scored[key]] = plan
            lines.append(f"{'sw' if key[0] else 'fu'}L{key[1]}B{key[2]}:{name}:{'ok' if ok else 'FAIL'}")
        except Exception as e:  # noqa: BLE001
            lines.append(f"{'sw' if key[0] else 'fu'}L{key[1]}B{key[2]}:{name}:{type(e).__name__}")
            print(f"[xb] plan {key} {name}: {type(e).__name__}: {_err_text(e)}", flush=True)
    _mad_drop_dirty(state)
    print(f"[xb] attention plans (S20X judged picks): {' '.join(lines)} | {len(mad['plans'])} / 12 pinned at "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    # ARCH-P twin: its build joined and its prepare run (as _ap_p1att_pd_fx_attach before the layer's tuner); then, as
    # the layer's post-tuner checks (_ap_p1att_pd_fx_checks) do on stage F's inputs, each served shape runs the layer's
    # check mode on one synthetic step of that shape (stage E's draw): the twin stays only within its bar (rel L2 0.15
    # or 4x the head's own spread) and the head's attention check.
    _AP_P1ATT_PD_FX["state"] = state
    _ap_p1att_pd_fx_attach(state)
    drop = set()
    for idx in sorted(_AP_P1ATT_PD_FX["active"]):
        n0 = len(_AP_P1ATT_PD_FX["checks"])
        _AP_P1ATT_PD_FX["mode"] = "check"  # the layer's own check: head, cache rows restored, twin, compared
        try:
            data = _xa_scored_data(state, *_AP_P1ATT_PD_FX_IDX_KEY[idx], seed=7700 + 13 * idx)
            _xa_call(state, data)
            torch.cuda.synchronize()
            del data
        except Exception as e:  # noqa: BLE001
            print(f"[xb] ap check #{idx} failed to run ({type(e).__name__}: {_err_text(e)}): the head's code here",
                  flush=True)
            drop |= {(s, idx) for s in _AP_P1ATT_PD_FX["active"][idx]}
        finally:
            _AP_P1ATT_PD_FX["mode"] = None
        recs = _AP_P1ATT_PD_FX["checks"][n0:]
        drop |= {(c["slot"], idx) for c in recs if not c["ok"]}
        if not recs:
            drop |= {(s, idx) for s in _AP_P1ATT_PD_FX["active"][idx]}
    if drop:
        _ap_p1att_pd_fx_activate(drop)
    print("[xb] p1att_pd_fx: active " + (" ".join(f"#{i}:{'+'.join(sorted(v))}" for i, v in
                                                    sorted(_AP_P1ATT_PD_FX["active"].items())) or "none"), flush=True)
    _mad_reset_counters(state)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(f"[xb] setup done in {time.perf_counter() - t0:.0f}s", flush=True)
    return state


def _xa_call(state, data):
    """The layer's attention slot for one step: kernel_fn's PDL select, the ARCH-P context (as its kernel_fn hook
    sets it), then _ap_p1att_pd_fx_slot("attn", _attention ...) exactly as the layer's kernel_fn calls it."""
    cfg = data["config"]
    batch, length = int(cfg["batch"]), int(cfg["q_len"])
    tokens = batch * length
    qkv = data["qkv"].reshape(tokens, data["qkv"].shape[-1])
    _pdl_select(state, cfg)
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    bucket = _bucket(tokens)
    if (hq, hkv, d) != (NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM):
        bucket = None  # not this model's shape (the dp tests): the layer's SGLang path, with this layout's QK norm
        state = dict(state, qk_norm=_xa_qk_norm(hq, hkv))
    idx = _ap_p1att_pd_fx_index(cfg)
    act = _AP_P1ATT_PD_FX["active"].get(idx) if idx is not None else None
    if bucket is None:
        act = None
    prev = _AP_P1ATT_PD_FX["ctx"]
    _AP_P1ATT_PD_FX["ctx"] = (idx, act, data, state) if act else None
    try:
        o = _ap_p1att_pd_fx_slot("attn", lambda: _attention(state, data, qkv, tokens, bucket), data, qkv)
    finally:
        _AP_P1ATT_PD_FX["ctx"] = prev
    return o.view(batch, length, hq * d)


def _xa_capturing() -> bool:
    try:
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    except Exception:  # noqa: BLE001
        return True


def kernel_fn(data: Inputs) -> torch.Tensor:
    if _XA["state"] is None:
        if _xa_capturing():
            raise RuntimeError("the first call is inside a graph capture: no setup possible")
        _XA["state"] = _xa_setup(data["qkv"].device)
    step = dict(data)
    step["config"] = _xa_cfg(data["config"])
    return _xa_call(_XA["state"], step)
