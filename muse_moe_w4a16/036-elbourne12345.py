# okc: problem=muse_moe_w4a16
"""muse_moe_w4a16 board twin: the MoE engine of the decode-layer file S20X 7e4d864c under this problem's interface, to
measure on this board what our current decode layer's MoE kernels read.

Everything between the interface classes below and the "XB board twin" section at the end is copied verbatim from
that file: the top-level definitions the MoE stage reaches (its CUDA sources and builds, the expert families
Marlin / cuda3 / cuda7 / cuda9 as tuner candidates, and the layer's pins ct1a (T 1), kct8a2 (T 2-8), ct32x (T 16 / 32),
plk -> ct128x dx_moe (T 33-320), their repacks, the MoE tuner _tune_moe with MOE_PIN / MOE_SWITCH / MOE_GUARD, and the
T > 256 split). Nothing in those kernels changed: NVFP4 weights repacked losslessly in prepare() and dequantized inside
the kernels, BF16 activations, FP32 accumulation, the post-expert norm from the FP32 accumulators with (1 + w) in FP32.

Differences from the layer, all interface: at T 1 ct1a runs its board form (it finishes in-kernel; the layer hands its
FP32 slots to the unpooler's kernel, and folds the pre-expert norm); at T 128 / 256 dx_moe runs without the layer's
pre-expert norm fold and without its unpooler prefetch, since this board has neither step. The MoE stage runs under one
PDL variant (m2aem) at every load, where the layer picks one per shape.

The section at the end adds only that interface: it slices this GPU's 32 experts (local_start 0, local_count 32 under
EP8, the one bank baseline.py prepares) out of the 256-expert weights, renames post_norm_w to the layer's
post_expert_norm, maps the global topk_ids to local ids the way the layer does (expert_map[(id - local_start) % 256]),
and tunes on routings drawn the way this problem's inputs are drawn (top-8 of uniform router scores plus a
heavy-tailed expert popularity, ids rotated so experts 0-31 are the busiest GPU's) instead of the layer's profiles.
kernel_fn runs the tuned expert family on the given hidden_states / topk_ids / topk_weights and returns
bfloat16 [M, 4096].
"""

import ctypes
import math
import tempfile
import threading
import time
import types
from typing import TypedDict
import torch
import triton
import triton.language as tl
from sgl_kernel.scalar_type import scalar_types
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
	fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
try:
	from triton.tools.tensor_descriptor import TensorDescriptor
except Exception:
	TensorDescriptor = None
import re as _isa_re


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int           # tokens, M
    d_hidden: int     # H = 4096
    d_expert: int     # I = 4096
    n_experts: int    # 256
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32
    top_k: int        # 8
    sharding: str     # "ep8"


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


# ---------------------------------------------------------------------------------------------------------------
# the layer file's MoE engine (verbatim top-level definitions from the layer file.py, in the layer file's order)
# ---------------------------------------------------------------------------------------------------------------


HIDDEN = 8192


POST_NORM_EPS = 1e-8


N_EXPERTS = 256


TOP_K = 8


LOCAL_EXPERTS = 32


D_EXPERT = 4096


UNPOOL_SLICE = HIDDEN // 8


BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)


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
	expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
	expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
	return {
		"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
		"w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
		"expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
		"workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
		}


BUCKETS = (1, 8, 16, 32, 128, 256)


HARD_STOP_SECONDS = 212


CM_BUILD_DEADLINE_SECONDS = 200


PREPARE_JOIN_SECONDS = 236


TUNE_REPS = 50


MOE_TUNE_TOKENS = (1, 8, 16, 32, 128, 256)


MOE_LOAD_SCALES = (1.0, 0.65, 1.5)


MOE_SWITCH = 0.97


MOE_GUARD = 1.02


MOE_TOL = 1e-2


MOE_TOL_SUB = 5e-2


MOE_PICK_MEAN = ()


MOE_PIN = {}


U1_PART = 31


MOE_BUILD_LIMIT = 3.0


MOE_PROFILES = {
	1: (1.0, 1.0, 0.5, 0.1),
	8: (4.4, 2.6, 1.9, 1.4, 1.1, 0.9, 0.6, 0.4, 0.3, 0.1),
	16: (10.9, 6.9, 4.6, 2.9, 1.9, 1.2, 0.9, 0.6, 0.3, 0.1, 0.1),
	32: (21.4, 12.8, 8.9, 5.3, 3.5, 2.4, 1.6, 1.1, 0.7, 0.5, 0.3, 0.2, 0.1),
	128: (55.8, 34.1, 26.2, 18.0, 14.6, 10.9, 8.8, 7.3, 5.9, 4.6, 3.8, 3.0, 2.5, 1.9, 1.6, 1.3, 1.0, 0.8,
	0.6, 0.4, 0.2, 0.1),
	256: (107.8, 67.4, 52.6, 39.6, 29.8, 22.0, 18.0, 14.6, 11.2, 9.6, 7.7, 6.2, 5.2, 4.0, 3.1, 2.5, 2.1,
	1.8, 1.4, 1.2, 0.8, 0.7, 0.4, 0.2, 0.1),
}


MOE_MARLIN_ALT = {16: (16,), 32: (8,), 128: (16,), 256: (16,)}


CM_DIM = 4096


CM_SMEM_MAX = 232448


CM3_CONFIGS = {
	1: (((2, 8, 16, 6), (1, 8, 16, 8), 0, 8, 1), ((2, 8, 16, 6), (1, 8, 16, 8), 16, 8, 1),
	((2, 8, 16, 6), (1, 8, 16, 8), 16, 4, 1), ((2, 8, 16, 6), (2, 4, 16, 8), 16, 8, 1)),
	8: (((2, 8, 16, 6), (2, 8, 16, 6), 0, 4, 1), ((2, 8, 16, 6), (2, 8, 16, 6), 16, 4, 1),
	((2, 8, 16, 6), (2, 8, 16, 6), 16, 2, 1), ((2, 8, 16, 6), (2, 4, 16, 8), 16, 4, 1)),
	16: (((2, 8, 16, 6), (2, 8, 16, 6), 0, 2, 1), ((2, 8, 16, 6), (2, 8, 16, 6), 16, 1, 1),
	((2, 8, 16, 6), (2, 8, 16, 6), 16, 4, 1), ((2, 8, 16, 6), (1, 8, 16, 8), 16, 2, 1)),
	32: (((2, 8, 16, 6), (2, 8, 16, 6), 0, 1, 1), ((2, 8, 16, 6), (2, 8, 16, 6), 16, 2, 1),
	((2, 8, 16, 6), (2, 16, 8, 8), 16, 1, 1), ((2, 16, 8, 8), (2, 8, 16, 6), 16, 1, 1)),
	128: (((2, 8, 16, 6), (2, 8, 16, 6), 0, 1, 1), ((2, 8, 16, 6), (2, 8, 16, 6), 8, 2, 1),
	((2, 16, 8, 8), (2, 16, 8, 8), 8, 1, 1), ((2, 16, 8, 8), (2, 8, 16, 6), 8, 1, 1),
	((2, 8, 16, 6), (2, 16, 8, 8), 8, 1, 1)),
	256: (((2, 32, 8, 4), (2, 32, 8, 4), 0, 1, 1), ((2, 16, 8, 8), (2, 16, 8, 8), 8, 1, 1),
	((2, 8, 16, 6), (2, 8, 16, 6), 8, 1, 1), ((2, 16, 8, 8), (2, 32, 8, 4), 8, 1, 1)),
}


CM3_COMPILED = {(1, 4): 16, (2, 4): 16, (1, 8): 16, (2, 8): 16, (1, 16): 16, (2, 16): 8, (2, 32): 8, (4, 32): 8}


CM3_PMAX = 2048


PICK_PIN = {'proj': {'qkv_gate/128': 'bp1x64x128x64x3x8x4x1', 'unpooler/128': 'bp1x64x128x128x1x4x4x1', 'o/128': 'bp0x128x64x64x1x8x4x1'}, 'front': {'8': 'fz8x3x8x1x2x0x73728/rf8x4x256x2x6x4/side', '128': 'bp1x64x128x64x2x6x4x1/rb32x128x64x16x2x4x0/side', '256': 'bp0x128x64x64x1x6x4x1/rb32x128x64x8x2x4x0/side'}, 'fuse': {'bnd.a1': '1108', 'bnd.a16': '1108', 'bnd.a256': '16', 'bnd.a32': '1108', 'bnd.a8': '1108', 'bnd.f1': '1108', 'bnd.f16': '1108', 'bnd.f32': '1108', 'bnd.f8': '1108', 'ngate.8': 'sg', 'ngate.16': 'sg', 'ngate.32': 'sg', 'rmsn.8': '8', 'rmsn.1': '4', 'rmsn.16': '8', 'rmsn.128': '8', 'ngate.1': '4', 'bnd.f256': 'sg', 'rmsn.256': '4'}, 'moe': {}, 'attn': {}}


PICK_PIN_GUARD = 1.25


PICK_PIN.setdefault('proj', {}).update({'unpooler/256': 'bp0x128x128x64x1x6x4x1', 'o/256': 'bp0x128x128x64x1x6x4x1'})


PICK_PIN.setdefault('fuse', {}).update({'ngate.128': '4', 'ngate.256': '4', 'rmsn.32': '4'})


PICK_PIN.setdefault('attn', {}).update({'swL8B16': 'vf9b64w4s2e08x10', 'swL8B32': 'vf10b64w4s2e08x10'})


_PP_F12 = {"proj": {"qkv_gate/1": "qkv_gate", "pooler/1": "pooler", "router/1": "pooler"}, "front": {"1": "pooler"}}


def _pp_get(state, stage: str, key: str):
	want = PICK_PIN.get(stage, {}).get(key)
	if want is not None and (state.get("f12") or {}).get(_PP_F12.get(stage, {}).get(key)) is not None:
		return None
	return want


def _pp_note(state, stage: str, key: str, want, ok: bool, why: str = ""):
	try:
		pp = state.setdefault("_pp", {"kept": 0, "miss": []})
		if ok:
			pp["kept"] += 1
		else:
			pp["miss"].append(f"{stage}:{key}:{want}:{why}")
	except Exception:
		pass


def _pp_moe(state, tokens: int, times, base, best):
	try:
		return _pp_moe_(state, str(tokens), times, base, best)
	except Exception as e:
		_pp_note(state, "moe", str(tokens), "?", False, f"err:{type(e).__name__}")
		return best


def _pp_moe_(state, key: str, times, base, best):
	want = _pp_get(state, "moe", key)
	if want is None:
		return best
	inf = float("inf")
	hits = [c for c, ts in times.items()
		if _moe_choice_name(c) == want and len(ts) == len(base) and all(t < inf for t in ts)]
	if hits and times[hits[0]][0] <= times[best][0] * PICK_PIN_GUARD:
		_pp_note(state, "moe", key, want, True)
		return hits[0]
	_pp_note(state, "moe", key, want, False, "slow" if hits else "unvalidated")
	return best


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


CANDIDATES_gemm = {}


for _b in (1, 8, 16, 32):
	CANDIDATES_gemm[("router", _b)] = [(32, 128, 16, 4, 4), (32, 256, 16, 3, 4)]
	CANDIDATES_gemm[("qkv_gate", _b)] = [(64, 256, 4, 3, 4), (64, 128, 4, 4, 4)]
	CANDIDATES_gemm[("pooler", _b)] = [(128, 128, 4, 3, 8), (32, 256, 1, 4, 4), (64, 128, 4, 4, 4)]
	CANDIDATES_gemm[("o", _b)] = [(64, 256, 1, 3, 4), (64, 128, 1, 4, 4)]


for _b in (1, 8):
	CANDIDATES_gemm[("unpooler", _b)] = [(64, 128, 8, 4, 4), (32, 256, 4, 4, 4)]


for _b in (16, 32):
	CANDIDATES_gemm[("unpooler", _b)] = [(32, 256, 1, 4, 4)]


CANDIDATES_gemm[("router", 128)] = [(64, 128, 16, 3, 4), (64, 128, 8, 3, 4)]


CANDIDATES_gemm[("router", 256)] = [(64, 128, 8, 3, 4), (64, 128, 16, 3, 4)]


_Q16 = [(64, 16, 128, 4, 5, 4, "tma"),
	(64, 16, 64, 11, 7, 4, "tmau_rp"),
	(64, 16, 64, 11, 7, 4, "tmau"),
	(64, 16, 128, 1, 10, 4, "sk_rp"),
	(64, 16, 128, 1, 10, 4, "sk"),
	(64, 16, 64, 2, 10, 4, "sk_rp"),
	(64, 16, 128, 4, 5, 4, "tma_rp"),
	(64, 16, 64, 4, 11, 4, "tma")]


_Q32 = [(64, 32, 128, 4, 4, 4, "tma"),
	(64, 32, 64, 11, 6, 4, "tmau_rp"),
	(64, 32, 64, 11, 6, 4, "tmau"),
	(64, 32, 128, 1, 8, 4, "sk_rp"),
	(64, 32, 64, 2, 9, 4, "sk_rp"),
	(64, 32, 64, 4, 9, 4, "tma_rp")]


_P16 = [(64, 16, 128, 2, 10, 4, "tma_rp"),
	(64, 16, 128, 1, 10, 4, "tma"),
	(64, 16, 64, 4, 11, 4, "tma_rp"),
	(64, 16, 128, 1, 10, 4, "sk_rp"),
	(64, 16, 64, 2, 10, 4, "sk_rp")]


_P32 = [(64, 32, 128, 2, 8, 4, "tma"),
	(64, 32, 128, 2, 8, 4, "tma_rp"),
	(64, 32, 64, 4, 9, 4, "tma_rp"),
	(64, 32, 128, 1, 8, 4, "sk_rp"),
	(64, 32, 64, 2, 9, 4, "sk_rp")]


_U16 = [(64, 16, 128, 1, 10, 4, "tma_rp"),
	(64, 16, 64, 1, 20, 4, "tma_rp"),
	(64, 16, 128, 1, 10, 4, "sk_rp")]


_U32 = [(64, 32, 128, 1, 8, 4, "tma"),
	(64, 32, 128, 1, 8, 4, "tma_rp"),
	(64, 32, 64, 1, 17, 4, "tma_rp"),
	(64, 32, 128, 1, 8, 4, "sk_rp")]


_S8 = [(64, 16, 128, 8, 5, 4, "tma"),
	(64, 16, 128, 4, 9, 4, "tma"),
	(64, 16, 128, 1, 5, 4, "sk_rp")]


_O16 = [(64, 16, 128, 1, 9, 4, "tma"),
	(64, 16, 128, 1, 9, 4, "sk_rp")]


_O32 = [(64, 32, 128, 1, 8, 4, "tma"),
	(64, 32, 128, 1, 9, 4, "tma"),
	(64, 32, 128, 1, 8, 4, "sk_rp")]


_P128 = [(64, 128, 64, 2, 8, 4, "tma_rp"),
	(64, 128, 64, 1, 8, 4, "sk_rp")]


_Q128 = [(64, 128, 64, 1, 8, 4, "sk_rp"),
	(64, 128, 64, 4, 4, 4, "tma_rp")]


_U128 = [(64, 128, 64, 1, 8, 4, "tma_rp"),
	(64, 128, 64, 1, 8, 4, "sk_rp")]


_O128 = [(64, 128, 64, 1, 8, 4, "tma")]


CANDIDATES_swapab = {}


for _b in (1, 8, 16):
	CANDIDATES_swapab[("qkv_gate", _b)] = list(_Q16)
	CANDIDATES_swapab[("o", _b)] = list(_O16)


for _b in (8, 16):
	CANDIDATES_swapab[("pooler", _b)] = list(_P16)


CANDIDATES_swapab[("qkv_gate", 32)] = list(_Q32)


CANDIDATES_swapab[("pooler", 32)] = list(_P32)


CANDIDATES_swapab[("o", 32)] = list(_O32)


CANDIDATES_swapab[("unpooler", 8)] = list(_S8)


CANDIDATES_swapab[("unpooler", 16)] = list(_U16)


CANDIDATES_swapab[("unpooler", 32)] = list(_U32)


CANDIDATES_swapab[("pooler", 128)] = list(_P128)


CANDIDATES_swapab[("qkv_gate", 128)] = list(_Q128)


CANDIDATES_swapab[("unpooler", 128)] = list(_U128)


CANDIDATES_swapab[("o", 128)] = list(_O128)


_A2 = {"on": False, "last": None, "x": None, "buckets": (128, 256), "served": set()}


@triton.jit(do_not_specialize=["n"])
def _lid(IDS, LS, OUT, n, BLOCK: tl.constexpr, NE: tl.constexpr, NL: tl.constexpr, PDL: tl.constexpr = 0):
	if PDL >= 2:
		tl.extra.cuda.gdc_launch_dependents()
	if PDL >= 1:
		tl.extra.cuda.gdc_wait()
	offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
	m = offs < n
	ids = tl.load(IDS + offs, mask=m, other=0)
	ls = tl.load(LS)
	d = (ids - ls) % NE
	d = tl.where(d < 0, d + NE, d)
	tl.store(OUT + offs, tl.where(d < NL, d, -1), mask=m)


LID_BLOCK = 2048


def launch_lid(topk_ids, local_start):
	n = topk_ids.numel()
	out = torch.empty(topk_ids.shape, device=topk_ids.device, dtype=torch.int32)
	_lid[(triton.cdiv(n, LID_BLOCK),)](topk_ids, local_start, out, n, BLOCK=LID_BLOCK, NE=N_EXPERTS,
		NL=LOCAL_EXPERTS, num_warps=4, **_pdl_kw("glue"))
	return out


@triton.jit
def _rmsn(X, W, OUT, eps, N: tl.constexpr, PDL: tl.constexpr = 0, PDL_C: tl.constexpr = 0):
	row = tl.program_id(0)
	offs = tl.arange(0, N)
	if PDL >= 1 and PDL_C == 1:
		w = tl.load(W + offs)
	if PDL >= 2:
		tl.extra.cuda.gdc_launch_dependents()
	if PDL >= 1:
		tl.extra.cuda.gdc_wait()
	x = tl.load(X + row * N + offs).to(tl.float32)
	if PDL == 0 or PDL_C == 0:
		w = tl.load(W + offs)
	rstd = tl.rsqrt(tl.sum(x * x, 0) / N + eps)
	tl.store(OUT + row * N + offs, (x * rstd * w).to(tl.bfloat16))


def _rmsn_ok(x) -> bool:
	return x.dim() == 2 and x.shape[1] == D_EXPERT and x.dtype == torch.bfloat16 and x.is_contiguous()


def launch_rmsn(state, x, warps):
	out = torch.empty_like(x)
	p = state["rmsn"]
	_rmsn[(x.shape[0],)](x, p["w"], out, p["eps"], N=D_EXPERT, num_warps=warps, **_pdl_kw("glue", rows=x.shape[0]))
	return out


def _bucket(m: int):
	for b in BUCKETS:
		if m <= b:
			return b
	return None


def _block_size_m(num_tokens: int) -> int:
	for block_size_m in BLOCK_SIZE_M_CANDIDATES:
		if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
			break
	return block_size_m


def _local_ids(state, topk_ids, local_start, bucket):
	if (state["fuse"]["lid"] and bucket is not None and topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
		and local_start.dtype == torch.int32 and local_start.numel() == 1):
		return launch_lid(topk_ids, local_start)
	return state["bank"]["expert_map"][(topk_ids - local_start) % N_EXPERTS].contiguous()


def _marlin_configs(state, tokens: int):
	return list(MOE_MARLIN_ALT.get(tokens, ()))


def _marlin_prep(state, topk_ids, local_ids, local_start, tokens: int, cfg):
	sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, cfg, N_EXPERTS)
	return local_ids, sorted_ids, block_experts, n_padded


def _marlin_compute(state, x, topk_weights, p, cfg):
	y, topk_weights, local_ids = _marlin_y(state, x, topk_weights, p, cfg)
	return fused_post_expert_norm_weighted_sum(
		y, topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True,
		slot_expert_ids=local_ids)


def _marlin_y(state, x, topk_weights, p, cfg):
	local_ids, sorted_ids, block_experts, n_padded = p
	block_size_m = cfg
	bank = state["bank"]
	num_tokens, size_k = x.shape
	size_n = bank["size_n"]
	gemm1_n = 2 * size_n
	topk_weights = topk_weights.to(torch.float32).contiguous()
	cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
	cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
	cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
	cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
	common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
		b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
		use_fp32_reduce=True, is_zp_float=False)
	ws = bank["workspace"]
	cache1 = moe_wna16_marlin_gemm(
		x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
		sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
		size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
	silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
	y = moe_wna16_marlin_gemm(
		cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
		sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
		size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
	return y, topk_weights, local_ids


def _marlin_name(cfg) -> str:
	return f"b{cfg}"


def _cm_ceil_div(a: int, b: int) -> int:
	return (a + b - 1) // b


def _cm_ssl(sd: int) -> int:
	return _cm_ceil_div(sd, 8)


_CM_RUNTIME = {}


def _cm_stream() -> int:
	return torch.cuda.current_stream().cuda_stream


_CM_PLACE = ((0, 0, 6, 15), (0, 1, 22, 31), (0, 2, 3, 12), (0, 3, 19, 28),
	(1, 0, 9, 14), (1, 1, 25, 30), (1, 2, 0, 13), (1, 3, 16, 29))


def _cm_rows_perm(mode: int, dev) -> torch.Tensor:
	if mode == 0:
		mi = torch.arange(CM_DIM // 8, device=dev).view(-1, 1)
		r = torch.arange(16, device=dev).view(1, 16)
		return torch.where(r < 8, 8 * mi + r, CM_DIM + 8 * mi + (r - 8)).reshape(-1)
	return torch.arange(CM_DIM, device=dev)


def _cm_repack_codes(w: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
	mtiles = perm.numel() // 16
	wp = w[perm]
	codes = torch.stack((wp & 15, wp >> 4), dim=-1).reshape(mtiles, 2, 8, 64, 4, 4, 4).to(torch.int64)
	word = torch.zeros((mtiles, 8, 64, 4, 4), dtype=torch.int64, device=w.device)
	for h, r, es, ss in _CM_PLACE:
		v = codes[:, h, :, :, :, :, r]
		word |= ((v & 7) << es) | ((v >> 3) << ss)
	word = word.permute(0, 2, 1, 3, 4).reshape(mtiles, 64, 32, 4)
	word = torch.where(word >= 2 ** 31, word - 2 ** 32, word)
	return word.to(torch.int32).contiguous()


def _cm_repack_scales(sf: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
	mtiles = perm.numel() // 16
	s = sf.view(torch.uint8)[perm].reshape(mtiles, 2, 8, 8, 8, 4)
	return s.permute(0, 3, 2, 5, 4, 1).reshape(mtiles, 8, 32, 16).contiguous()


CUDA_SRC_U1 = r"""#include <cuda_runtime.h>
#include <stdint.h>
#define DEVI static __device__ __forceinline__

namespace okcu1 {
constexpr int KD = 4096;
constexpr int TOPK = 8;
constexpr float POST_EPS = 1e-8f;
DEVI float rsqrtf_(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI uint16_t f2bf(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(r) : "f"(x));
  return r;
}
DEVI float bf2f(uint16_t v) { return __uint_as_float(((uint32_t)v) << 16); }
}

namespace okcu1 {
constexpr int XR = 8;
constexpr int XTH = 256;
constexpr int XN = 1024;
template <int PREW>
__global__ void __launch_bounds__(XTH, 1) u1x_unp_kernel(const uint16_t* __restrict__ W, const uint16_t* yb,
                                                         const float* ssp, const float* __restrict__ nw,
                                                         uint16_t* out, int G, int pdl, const int* ids,
                                                         const float* twp, const int* lsp, int local_start) {
  __shared__ float s_cf[TOPK];
  __shared__ float s_red[XTH / 32][XR];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ka = 8 * tid, kb = KD / 2 + 8 * tid;
  const uint16_t* wr = W + (size_t)blockIdx.x * XR * KD;
  uint4 w[XR][2];
  float4 nv[4];
  auto ldw = [&]() {
#pragma unroll
    for (int r = 0; r < XR; ++r) {
      w[r][0] = __ldg(reinterpret_cast<const uint4*>(wr + (size_t)r * KD + ka));
      w[r][1] = __ldg(reinterpret_cast<const uint4*>(wr + (size_t)r * KD + kb));
    }
    nv[0] = __ldg(reinterpret_cast<const float4*>(nw + ka));
    nv[1] = __ldg(reinterpret_cast<const float4*>(nw + ka + 4));
    nv[2] = __ldg(reinterpret_cast<const float4*>(nw + kb));
    nv[3] = __ldg(reinterpret_cast<const float4*>(nw + kb + 4));
  };
  const float* tl = ssp + (size_t)G * TOPK;
  int E = 0;
  float twl = 0.f;
  if (PREW & 1) ldw();
  if (pdl >= 2) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (pdl) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (!(PREW & 1)) ldw();
  if (!(PREW & 2)) {
    E = (int)__ldcg(tl + TOPK);
    twl = lane < TOPK ? __ldcg(tl + lane) : 0.f;
  }
  uint4 y[TOPK][2];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    y[s][0] = make_uint4(0u, 0u, 0u, 0u);
    y[s][1] = make_uint4(0u, 0u, 0u, 0u);
    if (s < E) {
      y[s][0] = __ldcg(reinterpret_cast<const uint4*>(yb + (size_t)s * KD + ka));
      y[s][1] = __ldcg(reinterpret_cast<const uint4*>(yb + (size_t)s * KD + kb));
    }
  }
  if (warp == 0) {
    float p[TOPK];
#pragma unroll
    for (int s = 0; s < TOPK; ++s) p[s] = 0.f;
    for (unsigned base = 0; base < (unsigned)G; base += 160) {
      float4 u[5][2];
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        const unsigned c = base + lane + 32u * i;
        u[i][0] = make_float4(0.f, 0.f, 0.f, 0.f);
        u[i][1] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < (unsigned)G) {
          const float4* q4 = reinterpret_cast<const float4*>(ssp + c * TOPK);
          u[i][0] = __ldcg(q4);
          u[i][1] = __ldcg(q4 + 1);
        }
      }
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        p[0] += u[i][0].x; p[1] += u[i][0].y; p[2] += u[i][0].z; p[3] += u[i][0].w;
        p[4] += u[i][1].x; p[5] += u[i][1].y; p[6] += u[i][1].z; p[7] += u[i][1].w;
      }
    }
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
      float v = p[s];
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
      const float cf = __shfl_sync(0xffffffffu, twl, s) * rsqrtf_(v * (1.f / KD) + POST_EPS);
      if (lane == s) s_cf[s] = cf;
    }
  }
  __syncthreads();
  float xv[16];
  {
    float acc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.f;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
      if (s < E) {
        const float cf = s_cf[s];
        const uint32_t yw[8] = {y[s][0].x, y[s][0].y, y[s][0].z, y[s][0].w, y[s][1].x, y[s][1].y, y[s][1].z, y[s][1].w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[2 * i] += cf * bf2f((uint16_t)(yw[i] & 0xffffu));
          acc[2 * i + 1] += cf * bf2f((uint16_t)(yw[i] >> 16));
        }
      }
    }
    const float nwv[16] = {nv[0].x, nv[0].y, nv[0].z, nv[0].w, nv[1].x, nv[1].y, nv[1].z, nv[1].w,
                           nv[2].x, nv[2].y, nv[2].z, nv[2].w, nv[3].x, nv[3].y, nv[3].z, nv[3].w};
#pragma unroll
    for (int j = 0; j < 16; ++j) xv[j] = bf2f(f2bf(acc[j] * nwv[j]));
  }
  float dt[XR];
#pragma unroll
  for (int r = 0; r < XR; ++r) {
    const uint32_t ww[8] = {w[r][0].x, w[r][0].y, w[r][0].z, w[r][0].w, w[r][1].x, w[r][1].y, w[r][1].z, w[r][1].w};
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      t += bf2f((uint16_t)(ww[i] & 0xffffu)) * xv[2 * i];
      t += bf2f((uint16_t)(ww[i] >> 16)) * xv[2 * i + 1];
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) t += __shfl_xor_sync(0xffffffffu, t, d);
    dt[r] = t;
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < XR; ++r) s_red[warp][r] = dt[r];
  }
  __syncthreads();
  if (tid < XR) {
    float t = 0.f;
#pragma unroll
    for (int v = 0; v < XTH / 32; ++v) t += s_red[v][tid];
    out[(size_t)blockIdx.x * XR + tid] = f2bf(t);
  }
}
}

static const void* u1x_fn(int prew) {
  return prew == 1 ? (const void*)okcu1::u1x_unp_kernel<1> : nullptr;
}

extern "C" int okc_u1x_attrs(int prew, int* out4) {
  cudaFuncAttributes fa;
  if (!u1x_fn(prew)) return -1;
  cudaError_t e = cudaFuncGetAttributes(&fa, u1x_fn(prew));
  if (e != cudaSuccess) { (void)cudaGetLastError(); return (int)e; }
  out4[0] = fa.numRegs;
  out4[1] = (int)fa.localSizeBytes;
  out4[2] = fa.maxThreadsPerBlock;
  out4[3] = (int)fa.sharedSizeBytes;
  return 0;
}

extern "C" int okc_u1x_unp(const void* W, const void* yb, const void* ssp, const void* nw, void* out, int G, int pdl,
                           int prew, const void* ids, const void* tw, const void* lsp, int local_start, void* stream) {
  if (G < 1 || G > 512 || pdl < 0 || pdl > 2 || !u1x_fn(prew) || ((prew & 2) && (!ids || !tw)) ||
      (((size_t)W | (size_t)yb | (size_t)ssp | (size_t)nw) & 15)) return -1;
  const uint16_t* w_ = (const uint16_t*)W;
  const uint16_t* y_ = (const uint16_t*)yb;
  const float* s_ = (const float*)ssp;
  const float* n_ = (const float*)nw;
  uint16_t* o_ = (uint16_t*)out;
  const int* i_ = (const int*)ids;
  const float* t_ = (const float*)tw;
  const int* l_ = (const int*)lsp;
  void* argv[] = {(void*)&w_, (void*)&y_, (void*)&s_, (void*)&n_, (void*)&o_, (void*)&G, (void*)&pdl,
                  (void*)&i_, (void*)&t_, (void*)&l_, (void*)&local_start};
  cudaLaunchConfig_t cfg;
  cfg.gridDim = dim3((unsigned)(okcu1::XN / okcu1::XR), 1, 1);
  cfg.blockDim = dim3((unsigned)okcu1::XTH, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = pdl ? attr : nullptr;
  cfg.numAttrs = pdl ? 1u : 0u;
  cudaError_t e = cudaLaunchKernelExC(&cfg, u1x_fn(prew), argv);
  if (e != cudaSuccess) { (void)cudaGetLastError(); return (int)e; }
  return 0;
}
"""


def _cm_build_part(part: int) -> str:
	from torch.utils.cpp_extension import load_inline
	if part < 2:
		raise ValueError(f"no build part {part}")
	elif part < 4:
		tag, src, defs = "moe3", CM3_CUDA_SRC, f"#define OKC_PART {part}\n"
	elif part < 6:
		tag, src, defs = "moe3w", CM3_CUDA_SRC, f"#define OKC_PART {part - 2}\n#define OKC_WIDE 1\n"
	elif part < 10:
		raise ValueError(f"no build part {part}")
	elif part == U1_PART:
		tag, src, defs = "moeu1", CUDA_SRC_U1, ""
	elif any(part in sp["parts"] for sp in CM7_SPECS.values()):
		sp = next(sp for sp in CM7_SPECS.values() if part in sp["parts"])
		tag, src = sp["tag"], globals()[sp["src"]]
		defs = f"#define OKC_PART {6 + sp['parts'].index(part)}\n" + _cmv_renames(sp)
		if sp.get("x8"):
			defs += f"#define OKC_X8_MT {X8_MT}\n"
	else:
		raise ValueError(f"no build part {part}")
	bdir = tempfile.mkdtemp(prefix=f"okc_dl4_{tag}_{part}_")
	kw = dict(name=f"okc_dl4_{tag}_p{part}", cpp_sources="", cuda_sources=defs + src,
		extra_cflags=["-O2"],
		extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a" if part in (U1_PART,)
		else "-gencode=arch=compute_90,code=sm_90"],
		build_directory=bdir, verbose=False, is_python_module=False, with_cuda=True)
	try:
		return load_inline(no_implicit_headers=True, **kw)
	except TypeError:
		return load_inline(**kw)


class _CmBuilder:

	def __init__(self, parts):
		self.parts = tuple(parts)
		self.res, self.err, self.secs = {}, {}, {}
		self.threads = [threading.Thread(target=self._work, args=(p,), daemon=True) for p in self.parts]
		for th in self.threads:
			th.start()

	def _work(self, part):
		t = time.perf_counter()
		try:
			self.res[part] = _cm_build_part(part)
		except BaseException as e:
			self.err[part] = e
		self.secs[part] = time.perf_counter() - t

	def alive(self) -> bool:
		return any(th.is_alive() for th in self.threads)

	def wait(self, deadline: float) -> bool:
		for th in self.threads:
			th.join(max(0.0, deadline - time.perf_counter()))
		return all(p in self.res for p in self.parts)

	def secs_text(self) -> str:
		return " ".join(f"p{p}={s:.0f}s" for p, s in sorted(self.secs.items()))


def _cm_parts_report(builder, parts, what: str) -> str:
	secs = builder.secs_text()
	why = []
	for p in parts:
		if p in builder.err:
			e = builder.err[p]
			print(f"[moe] {what} build p{p} failed ({secs}) {type(e).__name__}: {_err_text(e)}", flush=True)
			why.append(f"p{p} {type(e).__name__}: {_err_text(e)[:120]}")
		elif p not in builder.res:
			print(f"[moe] {what} build p{p} not done by the deadline ({secs})", flush=True)
			why.append(f"p{p} not done by the deadline")
	return "; ".join(why) + f" ({secs})"


def _cm_join(state, t0: float):
	builder = state.get("cm_builder")
	if builder is not None:
		if builder.alive():
			builder.wait(t0 + CM_BUILD_DEADLINE_SECONDS)
		state["_join"] = f"builds {list(builder.parts)} joined at {time.perf_counter() - t0:.0f}s"
		print(f"[moe] builds {list(builder.parts)} joined at {time.perf_counter() - t0:.0f}s ({builder.secs_text()})"
			+ (" - some still running: their families are off" if builder.alive() else ""), flush=True)
	for name, key, load in (("cuda3", "cm3", _cm3_load),
		("u1", "cmu1", _u1_load)) + tuple(
		(f, CM7_SPECS[f]["key"], (lambda st, f=f: _cmv_load(st, f))) for f in CM7_SPECS):
		try:
			load(state)
		except Exception as e:
			state[f"{key}_failed"] = True
			state[f"{key}_why"] = f"load {type(e).__name__}: {_err_text(e)[:160]}"
			print(f"[moe] {name} load {type(e).__name__}: {_err_text(e)}", flush=True)


def _cm_check(weights):
	w13, w2 = weights["w13"], weights["w2"]
	if (tuple(w13.shape) != (LOCAL_EXPERTS, 2 * CM_DIM, CM_DIM // 2) or tuple(w2.shape) != (LOCAL_EXPERTS, CM_DIM, CM_DIM // 2)
		or w13.dtype != torch.uint8 or w2.dtype != torch.uint8 or D_EXPERT != CM_DIM):
		raise ValueError(f"unsupported expert shapes {tuple(w13.shape)} {tuple(w2.shape)}")
	for name in ("w13_sf", "w2_sf"):
		b = weights[name].view(torch.uint8)
		lo, hi = int(b.min()), int(b.max())
		if lo < 0x08 or hi > 0x7E:
			raise ValueError(f"{name} has E4M3 bytes outside [0x08, 0x7E] ({lo:#x}..{hi:#x})")
	for name in ("w13_gs", "w2_gs"):
		if weights[name].numel() != LOCAL_EXPERTS:
			raise ValueError(f"{name} is not one scale per local expert")


CM3_CUDA_SRC = r"""#ifndef OKC_EMU
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DYN_SMEM(name) extern __shared__ __align__(16) unsigned char name[]
#define DEVI static __device__ __forceinline__
#define OKC_COUNT(i)
#endif

#ifndef OKC_PART
#define OKC_PART 2
#endif
#ifndef OKC_KD
#define OKC_KD 4096
#endif
#ifndef OKC_WIDE
#define OKC_WIDE 0
#endif
#if OKC_WIDE
#define okc3 okc3w
#endif

namespace okc3 {

constexpr int NE = 32;
constexpr int KD = OKC_KD;
constexpr int NCH = KD / 64;
constexpr int NSG = NCH / 8;
constexpr int TOPK = 8;
constexpr int PMAX = 2048;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float POST_EPS = 1e-8f;
static_assert(KD % 512 == 0 && KD >= 512, "K must be a multiple of 512");

struct GemmArgs {
  const uint4* codes;
  const uint4* scales;
  const float* gs;
  const uint16_t* x;
  void* out;
  const int* ids;
  float* ss;
  const float* nw;
  int P;
  int local_start;
  int sd;
  int ssl;
  int pdl;
  int pf;
};

struct CombArgs {
  const int* ids;
  const float* tw;
  const float* ss;
  const float* y;
  const float* nw;
  uint16_t* out;
  int local_start;
  int pdl;
  int cs;
};

#ifndef OKC_EMU
DEVI uint32_t smem_u32(const void* p) {
  uint32_t r;
  asm volatile("{\n .reg .u64 t;\n cvta.to.shared.u64 t, %1;\n cvt.u32.u64 %0, t;\n}\n" : "=r"(r) : "l"(p));
  return r;
}
DEVI void cp_cg16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
DEVI void cp_ca16(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
DEVI void cp_wait_dyn(int n) {
  switch (n) {
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    case 7: cp_wait<7>(); break;
    case 8: cp_wait<8>(); break;
    case 9: cp_wait<9>(); break;
    case 10: cp_wait<10>(); break;
    case 11: cp_wait<11>(); break;
    case 12: cp_wait<12>(); break;
    case 13: cp_wait<13>(); break;
    case 14: cp_wait<14>(); break;
    case 15: cp_wait<15>(); break;
    case 16: cp_wait<16>(); break;
    case 17: cp_wait<17>(); break;
    case 18: cp_wait<18>(); break;
    case 19: cp_wait<19>(); break;
    case 20: cp_wait<20>(); break;
    case 21: cp_wait<21>(); break;
    case 22: cp_wait<22>(); break;
    default: cp_wait<0>(); break;
  }
}
DEVI void bar_sync() { asm volatile("bar.sync 0;\n" ::: "memory"); }
DEVI void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEVI void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEVI uint32_t ballot(int p) {
  uint32_t r;
  asm volatile("{\n .reg .pred q;\n setp.ne.s32 q, %1, 0;\n vote.sync.ballot.b32 %0, q, 0xffffffff;\n}\n"
               : "=r"(r) : "r"(p));
  return r;
}
DEVI int popc(uint32_t v) {
  uint32_t r;
  asm("popc.b32 %0, %1;\n" : "=r"(r) : "r"(v));
  return (int)r;
}
DEVI int shfl_idx(int v, int src) {
  int r;
  asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;\n" : "=r"(r) : "r"(v), "r"(src));
  return r;
}
DEVI int shfl_up(int v, int d) {
  int r;
  asm volatile("shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;\n" : "=r"(r) : "r"(v), "r"(d));
  return r;
}
DEVI float shfl_xor_f(float v, int m) {
  float r;
  asm volatile("{\n .reg .b32 a, b;\n mov.b32 a, %1;\n shfl.sync.bfly.b32 b, a, %2, 0x1f, 0xffffffff;\n"
               " mov.b32 %0, b;\n}\n" : "=f"(r) : "f"(v), "r"(m));
  return r;
}
DEVI uint32_t match_any(int v) { return __match_any_sync(0xffffffffu, v); }
DEVI void syncwarp() { __syncwarp(0xffffffffu); }
DEVI int lowest_lane(uint32_t m) { return __ffs((int)m) - 1; }
DEVI void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
DEVI uint32_t bf2_scale(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVI void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                   uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI float ex2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI float rsqrtf_(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI uint16_t f2bf(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(r) : "f"(x));
  return r;
}
DEVI uint32_t f2bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI void red_add_f32(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(p), "f"(v) : "memory");
}
#endif

DEVI int imin(int a, int b) { return a < b ? a : b; }

DEVI int warp_incl_scan(int v, int lane) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int u = shfl_up(v, d);
    if (lane >= d) v += u;
  }
  return v;
}

template <int TG>
DEVI void task_info(int tau, int incl_t, int texcl, int ge, int ce, int pexcl, int& e, int& rb, int& nv,
                    int& pb) {
  e = popc(ballot(incl_t <= tau));
  const int tex = shfl_idx(texcl, e);
  const int gee = shfl_idx(ge, e);
  const int cee = shfl_idx(ce, e);
  const int pex = shfl_idx(pexcl, e);
  const int loc = tau - tex;
  rb = loc / gee;
  const int gidx = loc - rb * gee;
  const int rem = cee - gidx * TG;
  nv = rem < TG ? rem : TG;
  pb = pex + gidx * TG;
}

DEVI int range_lo(int w, int L8, int W) { return 8 * (int)(((long long)w * L8) / W); }

DEVI void route_cta(const int* ids, int P, int local_start, int* s_lst, unsigned char* s_e, int* s_w,
                    int* s_cnt, int* s_off) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int W = blockDim.x >> 5;
  for (int i = tid; i < W * 32; i += blockDim.x) s_w[i] = 0;
  bar_sync();
  const int seg = (P + W - 1) / W;
  const int p0 = warp * seg;
  const int p1 = imin(P, p0 + seg);
  for (int base = p0; base < p1; base += 32) {
    const int p = base + lane;
    int e = NE;
    if (p < p1) {
      const int v = ids[p] - local_start;
      if ((unsigned)v < (unsigned)NE) e = v;
      s_e[p] = (unsigned char)e;
    }
    const uint32_t m = match_any(e);
    if (e < NE && lane == lowest_lane(m)) s_w[warp * 32 + e] += popc(m);
    syncwarp();
  }
  bar_sync();
  if (warp == 0) {
    int run = 0;
    for (int w = 0; w < W; ++w) {
      const int c = s_w[w * 32 + lane];
      s_w[w * 32 + lane] = run;
      run += c;
    }
    const int inc = warp_incl_scan(run, lane);
    s_cnt[lane] = run;
    s_off[lane] = inc - run;
  }
  bar_sync();
  for (int base = p0; base < p1; base += 32) {
    const int p = base + lane;
    const int e = (p < p1) ? (int)s_e[p] : NE;
    const uint32_t m = match_any(e);
    if (e < NE) {
      const int r = popc(m & ((1u << lane) - 1u));
      s_lst[s_off[e] + s_w[warp * 32 + e] + r] = p;
    }
    syncwarp();
    if (e < NE && lane == lowest_lane(m)) s_w[warp * 32 + e] += popc(m);
    syncwarp();
  }
  bar_sync();
}

template <int MODE, int MT, int TG, int MAXW>
__global__ void __launch_bounds__(MAXW * 32, 1) gemm3(const GemmArgs a) {
  constexpr int NT = (TG + 7) / 8;
  constexpr int MTILES = (MODE == 0) ? (KD / 8) : (KD / 16);
  constexpr int RBN = MTILES / MT;
  constexpr int XSH = (MODE == 0) ? 3 : 0;
  constexpr int XHS = (TG < 8) ? TG * 64 : 512;
  constexpr int XNB = 2 * XHS;
  constexpr int PSLOT = MT * NT * 512;
  static_assert(MTILES % MT == 0 && (TG == 4 || TG % 8 == 0), "tile shape");
  OKC_DYN_SMEM(smem_raw);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int W = blockDim.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int SD = a.sd, SSL = a.ssl, P = a.P;
  const uint4* const g_codes = a.codes;
  const uint4* const g_scales = a.scales;
  const float* const g_gs = a.gs;
  const uint16_t* const g_x = a.x;
  void* const g_out = a.out;
  float* const g_ss = a.ss;
  const float* const g_nw = a.nw;

  const int PP = (P + 3) & ~3;
  const int PP16 = (P + 15) & ~15;
  int* const s_lst = reinterpret_cast<int*>(smem_raw);
  unsigned char* const s_e = smem_raw + 4 * PP;
  int* const s_w = reinterpret_cast<int*>(smem_raw + 4 * PP + PP16);
  int* const s_cnt = s_w + 32 * W;
  int* const s_off = s_cnt + 32;
  unsigned char* const rings = smem_raw + 4 * PP + PP16 + 128 * W + 256;
  const int ring_bytes = 512 * MT * (SD + SSL) + SD * NT * XNB;
  unsigned char* const wreg = rings + warp * ring_bytes;
  unsigned char* const sreg = wreg + SD * MT * 512;
  unsigned char* const xreg = sreg + SSL * MT * 512;
  const uint32_t wreg_u = smem_u32(wreg);
  const uint32_t sreg_u = smem_u32(sreg);
  const uint32_t xreg_u = smem_u32(xreg);

  route_cta(a.ids, P, a.local_start, s_lst, s_e, s_w, s_cnt, s_off);

  const int ce = s_cnt[lane];
  const int ge = (ce + TG - 1) / TG;
  const int te = ge * RBN;
  const int incl_t = warp_incl_scan(te, lane);
  const int incl_c = warp_incl_scan(ce, lane);
  const int NB = shfl_idx(incl_t, 31);
  const int pexcl = incl_c - ce;
  const int texcl = incl_t - te;
  const int G = gridDim.x;
  const int b0 = (int)(((long long)blockIdx.x * NB) / G);
  const int b1 = (int)(((long long)(blockIdx.x + 1) * NB) / G);
  const int L8 = (b1 - b0) * NSG;
  const int qs = range_lo(warp, L8, W);
  const int qe = range_lo(warp + 1, L8, W);

  if (MODE == 1 && a.pf > 0 && qs < qe) {
    int pe, prb, pnv, ppb;
    task_info<TG>(b0 + qs / NCH, incl_t, texcl, ge, ce, pexcl, pe, prb, pnv, ppb);
    const size_t mt0 = (size_t)pe * MTILES + (size_t)prb * MT;
    const uint4* pc = g_codes + mt0 * (NCH * 32) + lane;
    const uint4* psc = g_scales + mt0 * (NSG * 32) + lane;
    const int c0 = qs % NCH;
    const int c1 = imin(NCH, c0 + imin(a.pf, qe - qs));
    for (int c = c0; c < c1; ++c) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        prefetch_l2(pc + (m * NCH + c) * 32);
        if ((c & 7) == 0) prefetch_l2(psc + (m * NSG + (c >> 3)) * 32);
      }
    }
  }
  if (a.pdl) griddep_wait();
  griddep_launch();
  if (MODE == 0 && blockIdx.x == 0) {
    for (int p = threadIdx.x; p < P; p += blockDim.x) g_ss[p] = 0.f;
  }

  const int D = SD - 1;

  const uint4* p_code = g_codes;
  const uint4* p_scale = g_scales;
  const uint16_t* p_x[NT];
  int p_v[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) { p_x[n] = g_x; p_v[n] = 0; }
  int p_slot = 0;

  int c_mt = 0, c_nv = 0, c_pb = 0, c_ntv = 0, c_bl = 0, c_z = 0;
  float c_gs = 0.f;
  float c_nw[MT][2];
#pragma unroll
  for (int m = 0; m < MT; ++m) { c_nw[m][0] = 1.f; c_nw[m][1] = 1.f; }
  int c_slot = 0;
  float acc[MT][NT][4];
  float acc0[MT][NT][4];
  int has0 = 0, hasl = 0, lslot = 0;
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) { acc[m][n][i] = 0.f; acc0[m][n][i] = 0.f; }
  uint4 sv[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) sv[m] = make_uint4(0u, 0u, 0u, 0u);

  auto begin_block = [&](int tau) {
    int e, rb, nv, pb;
    task_info<TG>(tau, incl_t, texcl, ge, ce, pexcl, e, rb, nv, pb);
    c_mt = rb * MT;
    c_nv = nv;
    c_pb = pb;
    c_ntv = (nv + 7) >> 3;
    c_gs = g_gs[e] * 256.f;
    if (MODE == 1) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int h0 = 16 * (c_mt + m) + g;
        c_nw[m][0] = g_nw[h0];
        c_nw[m][1] = g_nw[h0 + 8];
      }
    }
  };

  auto epilogue = [&](const float (&A)[MT][NT][4]) {
    if (MODE == 0) {
      uint16_t* inter = reinterpret_cast<uint16_t*>(g_out);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int col = 8 * (c_mt + m) + g;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          if (NT == 1 || n < c_ntv) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int jj = 8 * n + 2 * t + h;
              if (jj < c_nv) {
                const int pair = s_lst[c_pb + jj];
                const float hg = A[m][n][h] * c_gs;
                const float hu = A[m][n][2 + h] * c_gs;
                const float sgate = hg / (1.f + ex2f(-hg * LOG2E));
                inter[(size_t)pair * KD + col] = f2bf(sgate * hu);
              }
            }
          }
        }
      }
    } else {
      float* yo = reinterpret_cast<float*>(g_out);
      float ssp[NT][2];
#pragma unroll
      for (int n = 0; n < NT; ++n) { ssp[n][0] = 0.f; ssp[n][1] = 0.f; }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int h0 = 16 * (c_mt + m) + g;
        const float n0 = c_nw[m][0], n1 = c_nw[m][1];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          if (NT == 1 || n < c_ntv) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int jj = 8 * n + 2 * t + h;
              if (jj < c_nv) {
                const int pair = s_lst[c_pb + jj];
                const float y0 = A[m][n][h] * c_gs;
                const float y1 = A[m][n][2 + h] * c_gs;
                yo[(size_t)pair * KD + h0] = y0;
                yo[(size_t)pair * KD + h0 + 8] = y1;
                const float q0 = y0 * n0, q1 = y1 * n1;
                ssp[n][h] += q0 * q0 + q1 * q1;
              }
            }
          }
        }
      }
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (NT == 1 || n < c_ntv) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float v = ssp[n][h];
            v += shfl_xor_f(v, 4);
            v += shfl_xor_f(v, 8);
            v += shfl_xor_f(v, 16);
            const int jj = 8 * n + 2 * t + h;
            if (g == 0 && jj < c_nv) red_add_f32(g_ss + s_lst[c_pb + jj], v);
          }
        }
      }
    }
  };

  auto issue = [&](int q, bool may_start) {
    if (q < qe) {
      const int c = q % NCH;
      if (may_start && (c == 0 || q == qs)) {
        int e, rb, nv, pb;
        task_info<TG>(b0 + q / NCH, incl_t, texcl, ge, ce, pexcl, e, rb, nv, pb);
        const size_t mt0 = (size_t)e * MTILES + (size_t)rb * MT;
        p_code = g_codes + mt0 * (NCH * 32) + lane;
        p_scale = g_scales + mt0 * (NSG * 32) + lane;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const int j = 8 * n + g;
          p_v[n] = (j < TG) && (j < nv);
          const int row = p_v[n] ? (s_lst[pb + j] >> XSH) : 0;
          p_x[n] = g_x + (size_t)row * KD + 16 * t;
        }
      }
      const uint32_t wd = wreg_u + (uint32_t)(p_slot * MT * 512 + lane * 16);
#pragma unroll
      for (int m = 0; m < MT; ++m) cp_cg16(wd + m * 512, p_code + (m * NCH + c) * 32);
      if (may_start && (c & 7) == 0) {
        const int sl = (q >> 3) % SSL;
        const uint32_t sdst = sreg_u + (uint32_t)(sl * MT * 512 + lane * 16);
#pragma unroll
        for (int m = 0; m < MT; ++m) cp_cg16(sdst + m * 512, p_scale + (m * NSG + (c >> 3)) * 32);
      }
      const uint32_t xd = xreg_u + (uint32_t)(p_slot * NT * XNB + lane * 16);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (p_v[n]) {
          const uint16_t* s = p_x[n] + 64 * c;
          cp_ca16(xd + n * XNB, s);
          cp_ca16(xd + n * XNB + XHS, s + 8);
        }
      }
      p_slot = (p_slot + 1 == SD) ? 0 : p_slot + 1;
    }
    cp_commit();
  };

  auto consume = [&](int q, bool even) {
    const int c = q % NCH;
    if (even && (c == 0 || q == qs)) {
      begin_block(b0 + q / NCH);
      c_z = (c == 0);
      c_bl = q / NCH;
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.f;
    }
    const unsigned char* wp = wreg + c_slot * MT * 512 + lane * 16;
    uint4 cw[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) cw[m] = *reinterpret_cast<const uint4*>(wp + m * 512);
    if (even) {
      if ((c & 7) == 0) {
        const unsigned char* sp = sreg + ((q >> 3) % SSL) * MT * 512 + lane * 16;
#pragma unroll
        for (int m = 0; m < MT; ++m) sv[m] = *reinterpret_cast<const uint4*>(sp + m * 512);
      } else if ((c & 7) == 4) {
#pragma unroll
        for (int m = 0; m < MT; ++m) { sv[m].x = sv[m].z; sv[m].y = sv[m].w; }
      }
    }
#if OKC_WIDE
    const uint32_t kk = 2u * (uint32_t)(c & 1);
    const uint32_t selg = kk * 0x0101u + 0x4040u;
    const uint32_t selh = selg + 0x0101u;
    const bool yword = (c & 2) != 0;
    uint32_t sg[MT], sh[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const uint32_t sw = yword ? sv[m].y : sv[m].x;
      sg[m] = prmt(sw, 0u, selg) * 16u + 0x76007600u;
      sh[m] = prmt(sw, 0u, selh) * 16u + 0x76007600u;
    }
#else
    const uint32_t kk = 2u * (uint32_t)(c & 3);
    const uint32_t selg = kk * 0x0101u + (kk | 8u) * 0x1010u;
    const uint32_t selh = selg + 0x1111u;
    uint32_t sg[MT], sh[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      sg[m] = prmt(sv[m].x, sv[m].y, selg) * 16u + 0x77007700u;
      sh[m] = prmt(sv[m].x, sv[m].y, selh) * 16u + 0x77007700u;
    }
#endif
    uint4 xv[NT][2];
    const unsigned char* xp = xreg + c_slot * NT * XNB + lane * 16;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      if (8 * n + g < c_nv && 8 * n + g < TG) {
        xv[n][0] = *reinterpret_cast<const uint4*>(xp + n * XNB);
        xv[n][1] = *reinterpret_cast<const uint4*>(xp + n * XNB + XHS);
      } else {
        xv[n][0] = make_uint4(0u, 0u, 0u, 0u);
        xv[n][1] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t A[MT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint32_t w = (j == 0) ? cw[m].x : (j == 1) ? cw[m].y : (j == 2) ? cw[m].z : cw[m].w;
        const uint32_t o1 = w & 0x81C081C0u;
        const uint32_t o2 = (w << 3) & 0x81C081C0u;
        const uint32_t o3 = ((w >> 3) & 0x01C001C0u) | ((w << 1) & 0x80008000u);
        const uint32_t o4 = ((w << 6) & 0x01C001C0u) | ((w << 2) & 0x80008000u);
        A[m][0] = bf2_scale(o1, sg[m]);
        A[m][1] = bf2_scale(o3, sh[m]);
        A[m][2] = bf2_scale(o2, sg[m]);
        A[m][3] = bf2_scale(o4, sh[m]);
      }
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (NT == 1 || n < c_ntv) {
          const uint4 xb = xv[n][j >> 1];
          const uint32_t b0r = (j & 1) ? xb.z : xb.x;
          const uint32_t b1r = (j & 1) ? xb.w : xb.y;
#pragma unroll
          for (int m = 0; m < MT; ++m) mma16816(acc[m][n], A[m][0], A[m][1], A[m][2], A[m][3], b0r, b1r);
        }
      }
    }
    c_slot = (c_slot + 1 == SD) ? 0 : c_slot + 1;
    if (!even && (c == NCH - 1 || q == qe - 1)) {
      if (c_z && c == NCH - 1) {
        epilogue(acc);
      } else if (q != qe - 1) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
          for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc0[m][n][i] = acc[m][n][i];
        has0 = 1;
      } else {
        hasl = 1;
        lslot = (c_bl == qs / NCH) ? 0 : 1;
      }
    }
  };

  for (int q = qs; q < qs + D - 1; ++q) issue(q, true);
  for (int q = qs; q < qe; q += 2) {
    issue(q + D - 1, true);
    cp_wait_dyn(D - 1);
    consume(q, true);
    issue(q + D, false);
    cp_wait_dyn(D - 1);
    consume(q + 1, false);
  }
  cp_wait<0>();

  float* const slot0 = reinterpret_cast<float*>(wreg);
  float* const slot1 = reinterpret_cast<float*>(wreg + PSLOT);
  if (has0) {
    OKC_COUNT(5);
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) slot0[((m * NT + n) * 4 + i) * 32 + lane] = acc0[m][n][i];
  }
  if (hasl) {
    OKC_COUNT(6);
    float* const dst = lslot ? slot1 : slot0;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[((m * NT + n) * 4 + i) * 32 + lane] = acc[m][n][i];
  }
  bar_sync();
  if (qs < qe && (qs % NCH) != 0 && (qs / NCH + 1) * NCH <= qe) {
    const int bl = qs / NCH;
    const int bs0 = bl * NCH, bs1 = bs0 + NCH;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.f;
    for (int w2 = 0; w2 < W; ++w2) {
      const int s2 = range_lo(w2, L8, W), e2 = range_lo(w2 + 1, L8, W);
      if (s2 < e2 && s2 < bs1 && e2 > bs0) {
        const float* src =
            reinterpret_cast<const float*>(rings + w2 * ring_bytes + ((s2 / NCH == bl) ? 0 : PSLOT));
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
          for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] += src[((m * NT + n) * 4 + i) * 32 + lane];
      }
    }
    begin_block(b0 + bl);
    epilogue(acc);
    OKC_COUNT(7);
  }
}

#if OKC_PART == 2
__global__ void __launch_bounds__(512) combine3(const CombArgs a) {
  OKC_DYN_SMEM(smem_raw);
  float* const s_coef = reinterpret_cast<float*>(smem_raw);
  int* const s_loc = reinterpret_cast<int*>(smem_raw + 32);
  const int cs = a.cs;
  const int tkn = blockIdx.x / cs, part = blockIdx.x - tkn * cs;
  const int tid = threadIdx.x;
  const int p = tkn * TOPK + tid;
  int loc = 0;
  float tw = 0.f;
  if (tid < TOPK) {
    const int e = a.ids[p] - a.local_start;
    loc = (unsigned)e < (unsigned)NE ? 1 : 0;
    tw = a.tw[p];
  }
  if (a.pdl) griddep_wait();
  griddep_launch();
  if (tid < TOPK) {
    float cf = 0.f;
    if (loc) cf = tw * rsqrtf_(a.ss[p] * (1.f / KD) + POST_EPS);
    s_coef[tid] = cf;
    s_loc[tid] = loc;
  }
  bar_sync();
  const int col = part * (KD / cs) + tid * 8;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  for (int s = 0; s < TOPK; ++s) {
    if (s_loc[s]) {
      const float cf = s_coef[s];
      const float4* yr = reinterpret_cast<const float4*>(a.y + (size_t)(tkn * TOPK + s) * KD + col);
      const float4 v0 = yr[0], v1 = yr[1];
      acc[0] += cf * v0.x; acc[1] += cf * v0.y; acc[2] += cf * v0.z; acc[3] += cf * v0.w;
      acc[4] += cf * v1.x; acc[5] += cf * v1.y; acc[6] += cf * v1.z; acc[7] += cf * v1.w;
    }
  }
  const float4* nr = reinterpret_cast<const float4*>(a.nw + col);
  const float4 n0 = nr[0], n1 = nr[1];
  uint4 o;
  o.x = f2bf2(acc[0] * n0.x, acc[1] * n0.y);
  o.y = f2bf2(acc[2] * n0.z, acc[3] * n0.w);
  o.z = f2bf2(acc[4] * n1.x, acc[5] * n1.y);
  o.w = f2bf2(acc[6] * n1.z, acc[7] * n1.w);
  *reinterpret_cast<uint4*>(a.out + (size_t)tkn * KD + col) = o;
}
#endif

}

#ifndef OKC_EMU
static cudaError_t okc_ret(cudaError_t e) {
  if (e != cudaSuccess) (void)cudaGetLastError();
  return e;
}

template <typename A>
static int okc_launch_t(void (*fn)(const A), int grid, int block, int smem, void* stream, const A& args_in,
                        int pdl) {
  A args = args_in;
  void* argv[] = {(void*)&args};
  cudaLaunchConfig_t cfg;
  cfg.gridDim = dim3((unsigned)grid, 1, 1);
  cfg.blockDim = dim3((unsigned)block, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = pdl ? attr : nullptr;
  cfg.numAttrs = pdl ? 1u : 0u;
  return (int)okc_ret(cudaLaunchKernelExC(&cfg, (const void*)fn, argv));
}

template <typename A>
static int okc_set_smem(void (*fn)(const A), int smem) {
  return (int)okc_ret(cudaFuncSetAttribute((const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
}

template <typename A>
static int okc_get_attrs(void (*fn)(const A), int* out4) {
  cudaFuncAttributes fa;
  const cudaError_t err = okc_ret(cudaFuncGetAttributes(&fa, (const void*)fn));
  if (err) return (int)err;
  out4[0] = fa.numRegs;
  out4[1] = (int)fa.localSizeBytes;
  out4[2] = fa.maxThreadsPerBlock;
  out4[3] = (int)fa.sharedSizeBytes;
  return 0;
}
#endif

#if OKC_PART == 2
#define OKC_MODE 0
#if OKC_WIDE
#define OKC_SYM(n) okc_moe_v3wa_##n
#else
#define OKC_SYM(n) okc_moe_v3a_##n
#endif
#else
#define OKC_MODE 1
#if OKC_WIDE
#define OKC_SYM(n) okc_moe_v3wb_##n
#else
#define OKC_SYM(n) okc_moe_v3b_##n
#endif
#endif

typedef void (*okc3_gemm_t)(const okc3::GemmArgs);

static okc3_gemm_t okc3_gemm_fn(int mt, int tg, int* maxw) {
  *maxw = 16;
  if (mt == 1 && tg == 4) return okc3::gemm3<OKC_MODE, 1, 4, 16>;
  if (mt == 2 && tg == 4) return okc3::gemm3<OKC_MODE, 2, 4, 16>;
  if (mt == 1 && tg == 8) return okc3::gemm3<OKC_MODE, 1, 8, 16>;
  if (mt == 2 && tg == 8) return okc3::gemm3<OKC_MODE, 2, 8, 16>;
  if (mt == 1 && tg == 16) return okc3::gemm3<OKC_MODE, 1, 16, 16>;
  *maxw = 8;
  if (mt == 2 && tg == 16) return okc3::gemm3<OKC_MODE, 2, 16, 8>;
  if (mt == 2 && tg == 32) return okc3::gemm3<OKC_MODE, 2, 32, 8>;
  if (mt == 4 && tg == 32) return okc3::gemm3<OKC_MODE, 4, 32, 8>;
  *maxw = 0;
  return nullptr;
}

extern "C" int OKC_SYM(gemm_setup)(int mt, int tg, int smem) {
  int maxw = 0;
  const okc3_gemm_t fn = okc3_gemm_fn(mt, tg, &maxw);
  if (!fn) return -1;
  return okc_set_smem(fn, smem);
}

extern "C" int OKC_SYM(gemm_attrs)(int mt, int tg, int* out4) {
  int maxw = 0;
  const okc3_gemm_t fn = okc3_gemm_fn(mt, tg, &maxw);
  if (!fn) return -1;
  return okc_get_attrs(fn, out4);
}

extern "C" int OKC_SYM(gemm_launch)(int mt, int tg, const void* codes, const void* scales, const void* gs,
                                    const void* x, void* out, const void* ids, void* ss, const void* nw,
                                    int P, int local_start, int sd, int ssl, int pdl, int pf, int grid,
                                    int warps, int smem, void* stream) {
  int maxw = 0;
  const okc3_gemm_t fn = okc3_gemm_fn(mt, tg, &maxw);
  if (!fn) return -1;
  const int nt = (tg + 7) / 8;
  const int xnb = tg < 8 ? tg * 128 : 1024;
  const int ring = 512 * mt * (sd + ssl) + sd * nt * xnb;
  const int head = 4 * ((P + 3) & ~3) + ((P + 15) & ~15) + 128 * warps + 256;
  if (sd < 4 || sd > 24 || (sd & 1) || ssl < 1 || ssl * 8 < sd || warps < 1 || warps > maxw || grid < 1 ||
      P < 1 || P > okc3::PMAX || pf < 0 || 2 * mt * nt * 512 > ring || head + warps * ring > smem)
    return -2;
  okc3::GemmArgs a;
  a.codes = (const uint4*)codes;
  a.scales = (const uint4*)scales;
  a.gs = (const float*)gs;
  a.x = (const uint16_t*)x;
  a.out = out;
  a.ids = (const int*)ids;
  a.ss = (float*)ss;
  a.nw = (const float*)nw;
  a.P = P;
  a.local_start = local_start;
  a.sd = sd;
  a.ssl = ssl;
  a.pdl = pdl;
  a.pf = pf;
  return okc_launch_t(fn, grid, warps * 32, smem, stream, a, pdl);
}

#if OKC_PART == 2
extern "C" int OKC_SYM(combine_launch)(const void* ids, const void* tw, const void* ss, const void* y,
                                       const void* nw, void* out, int m, int local_start, int cs, int pdl,
                                       void* stream) {
  if (m < 1 || !(cs == 1 || cs == 2 || cs == 4 || cs == 8) || okc3::KD / cs / 8 < okc3::TOPK) return -2;
  okc3::CombArgs a;
  a.ids = (const int*)ids;
  a.tw = (const float*)tw;
  a.ss = (const float*)ss;
  a.y = (const float*)y;
  a.nw = (const float*)nw;
  a.out = (uint16_t*)out;
  a.local_start = local_start;
  a.pdl = pdl;
  a.cs = cs;
  return okc_launch_t(okc3::combine3, m * cs, okc3::KD / cs / 8, 64, stream, a, pdl);
}
#endif
"""


def _cm3_ring(cfg) -> int:
	mt, tg, w, sd = cfg
	nt = _cm_ceil_div(tg, 8)
	xnb = tg * 128 if tg < 8 else 1024
	return 512 * mt * (sd + _cm_ssl(sd)) + sd * nt * xnb


def _cm3_smem(cfg, p: int) -> int:
	mt, tg, w, sd = cfg
	return 4 * ((p + 3) & ~3) + ((p + 15) & ~15) + 128 * w + 256 + w * _cm3_ring(cfg)


def _cm3_cfg_ok(cfg) -> bool:
	if not (isinstance(cfg, tuple) and len(cfg) == 4):
		return False
	mt, tg, w, sd = cfg
	maxw = CM3_COMPILED.get((mt, tg))
	if maxw is None or not (1 <= w <= maxw and sd % 2 == 0 and 4 <= sd <= 24):
		return False
	return 2 * mt * _cm_ceil_div(tg, 8) * 512 <= _cm3_ring(cfg)


class _Cm3Lib:

	def __init__(self, path_a: str, path_b: str, wide: int = 0):
		self.wide = int(wide)
		pre = "okc_moe_v3w" if self.wide else "okc_moe_v3"
		self.dll = (ctypes.CDLL(path_a), ctypes.CDLL(path_b))
		v, i = ctypes.c_void_p, ctypes.c_int
		self._combine = self._fn(0, f"{pre}a_combine_launch", [v, v, v, v, v, v, i, i, i, i, v])
		gemm_args = [i, i, v, v, v, v, v, v, v, v, i, i, i, i, i, i, i, i, i, v]
		self._gemm = (self._fn(0, f"{pre}a_gemm_launch", gemm_args),
			self._fn(1, f"{pre}b_gemm_launch", gemm_args))
		self._setup = (self._fn(0, f"{pre}a_gemm_setup", [i, i, i]),
			self._fn(1, f"{pre}b_gemm_setup", [i, i, i]))
		attr_args = [i, i, ctypes.POINTER(ctypes.c_int)]
		self._attrs = (self._fn(0, f"{pre}a_gemm_attrs", attr_args),
			self._fn(1, f"{pre}b_gemm_attrs", attr_args))

	def _fn(self, part, name, argtypes):
		f = getattr(self.dll[part], name)
		f.argtypes = argtypes
		f.restype = ctypes.c_int
		return f

	@staticmethod
	def _check(rc: int, what: str):
		if rc != 0:
			raise RuntimeError(f"{what} failed with CUDA error {rc}")

	def setup(self, mode: int, mt: int, tg: int, smem: int):
		self._check(self._setup[mode](mt, tg, smem), f"v3 setup m{mode} {mt}x{tg}")

	def attrs(self, mode: int, mt: int, tg: int):
		arr = (ctypes.c_int * 4)()
		self._check(self._attrs[mode](mt, tg, arr), f"v3 attrs m{mode} {mt}x{tg}")
		return tuple(arr)

	def gemm(self, mode, cfg, bank, x, out, ids, ss, p, pdl, pf):
		if bank["enc"] != self.wide:
			raise RuntimeError(f"bank scale encoding {bank['enc']} vs a library built for {self.wide}")
		mt, tg, w, sd = cfg
		codes, scales, gs = ((bank["c13"], bank["s13"], bank["gs13"]) if mode == 0
			else (bank["c2"], bank["s2"], bank["gs2"]))
		self._check(self._gemm[mode](mt, tg, codes.data_ptr(), scales.data_ptr(), gs.data_ptr(), x.data_ptr(),
			out.data_ptr(), ids.data_ptr(), ss.data_ptr(), bank["nw"].data_ptr(),
			p, bank["start"], sd, _cm_ssl(sd), int(pdl), int(pf), bank["sms"], w,
			_cm3_smem(cfg, p), _cm_stream()), f"v3 gemm m{mode} {cfg}")

	def combine(self, ids, tw, ss, y, nw, out, m, start, cs, pdl):
		self._check(self._combine(ids.data_ptr(), tw.data_ptr(), ss.data_ptr(), y.data_ptr(), nw.data_ptr(),
			out.data_ptr(), m, start, int(cs), int(pdl), _cm_stream()), "v3 combine")


def _cm3_e4m3_split():
	bins, mans = [0] * 128, [0] * 128
	for a in range(1, 127):
		if a >= 8:
			bins[a], mans[a] = (a >> 3) - 7, a & 7
		else:
			p = a.bit_length() - 1
			bins[a], mans[a] = p - 9, (a << (3 - p)) & 7
	return bins, mans


_CM3_E4M3_BIN, _CM3_E4M3_MAN = _cm3_e4m3_split()


def _cm3_scale_bias(enc: int, t: int) -> int:
	return 9 if enc else 7 + t


def _cm3_scale_lut(enc: int, t: int):
	bias, lim = _cm3_scale_bias(enc, t), (18 if enc else 16)
	lut = [0] * 128
	for a in range(1, 128):
		k = _CM3_E4M3_BIN[a] + bias
		lut[a] = ((k << 3) | _CM3_E4M3_MAN[a]) if (a < 127 and 0 <= k < lim) else 255
	return lut


def _cm3_tensor_shifts(sf: torch.Tensor):
	a = sf.view(torch.uint8) & 0x7F
	if bool((a == 0x7F).any()):
		raise ValueError("NaN block scales")
	hi = a.amax(dim=(1, 2)).tolist()
	lo = torch.where(a == 0, torch.full_like(a, 127), a).amin(dim=(1, 2)).tolist()
	out = []
	for l, h in zip(lo, hi):
		if h == 0:
			out.append(0)
			continue
		t = max(0, -7 - _CM3_E4M3_BIN[l])
		out.append(t if _CM3_E4M3_BIN[h] + 7 + t <= 15 else None)
	return out


def _cm3_scale_plan(weights, start: int, count: int):
	sl = slice(start, start + count)
	w13, w2 = weights["w13"], weights["w2"]
	if count != 32 or tuple(w13.shape[1:]) != (2 * CM_DIM, CM_DIM // 2) or tuple(w2.shape[1:]) != (CM_DIM, CM_DIM // 2):
		raise ValueError(f"unsupported shapes {tuple(w13.shape)} {tuple(w2.shape)} count {count}")
	for name, rows in (("w13_sf", 2 * CM_DIM), ("w2_sf", CM_DIM)):
		sf = weights[name]
		if sf.dtype != torch.float8_e4m3fn or tuple(sf.shape[1:]) != (rows, CM_DIM // 16):
			raise ValueError(f"unsupported {name} {sf.dtype} {tuple(sf.shape)}")
	t13, t2 = _cm3_tensor_shifts(weights["w13_sf"][sl]), _cm3_tensor_shifts(weights["w2_sf"][sl])
	enc = int(any(t is None for t in t13 + t2))
	if not enc:
		for name, ts in (("w13_gs", t13), ("w2_gs", t2)):
			g = weights[name][sl].to(torch.float32)
			f = torch.tensor([2.0 ** -t for t in ts], dtype=torch.float32, device=g.device)
			ge = g * f
			if not (bool(torch.isfinite(ge).all()) and bool(torch.equal(ge / f, g))
				and bool(((ge == 0) | (ge.abs() >= 2.0 ** -126)).all())):
				enc = 1
	if enc:
		t13, t2 = [0] * count, [0] * count
	return enc, t13, t2


def _cm3_encode_expert(w: torch.Tensor, sf: torch.Tensor, enc: int, t: int):
	b = sf.view(torch.uint8)
	a = b & 0x7F
	bias = _cm3_scale_bias(enc, t)
	u = torch.tensor(_cm3_scale_lut(enc, t), dtype=torch.uint8, device=b.device)[a.long()]
	zero = a == 0
	neg = (b & 0x80) != 0
	if bool(zero.any()) or bool(neg.any()):
		r = w.shape[0]
		wv = w.view(r, -1, 8)
		wv = torch.where(neg[..., None], wv ^ 0x88, wv)
		wv = torch.where(zero[..., None], torch.zeros_like(wv), wv)
		w = wv.reshape(r, -1).contiguous()
	k = (u >> 3).to(torch.int32) - bias
	dec = (((k + 127) << 23) | ((u & 7).to(torch.int32) << 20)).view(torch.float32)
	if bool((u[~zero] == 255).any()) or not bool(torch.where(zero, True, dec == sf.float().abs()).all()):
		raise ValueError(f"scale encoding {enc}/{t} is not exact")
	return w, u


def _cm3_lib_key(enc: int) -> str:
	return "lib3w" if enc else "lib3"


def _cm3_load(state):
	enc = state.get("cm3_enc")
	if enc is None:
		return None
	key = _cm3_lib_key(enc)
	lib3 = _CM_RUNTIME.get(key)
	if lib3 is not None or state.get("cm3_failed"):
		return lib3
	builder = state.get("cm_builder")
	pa, pb = (4, 5) if enc else (2, 3)
	if builder is None or pa not in builder.parts:
		return None
	if not (pa in builder.res and pb in builder.res):
		state["cm3_failed"] = True
		state["cm3_why"] = _cm_parts_report(builder, (pa, pb), "cuda3")
		return None
	try:
		lib3 = _Cm3Lib(builder.res[pa], builder.res[pb], enc)
		facts, attrs = [], {}
		for mode in (0, 1):
			for mt, tg in CM3_COMPILED:
				lib3.setup(mode, mt, tg, CM_SMEM_MAX)
				regs, local, _, _ = lib3.attrs(mode, mt, tg)
				attrs[(mode, mt, tg)] = (int(regs), int(local))
				facts.append(f"m{mode}:{mt}x{tg} r{regs}" + (f" spill{local}B" if local else ""))
		_CM_RUNTIME[key] = lib3
		_CM_RUNTIME[key + "_attrs"] = attrs
		_CM_RUNTIME[key + "_facts"] = " ".join(facts)
		_CM_RUNTIME[key + "_secs"] = secs = " ".join(f"p{p}={builder.secs[p]:.0f}s" for p in (pa, pb))
		print(f"[moe] cuda3{'w' if enc else ''} built ({secs}) " + " ".join(facts), flush=True)
	except Exception as e:
		state["cm3_failed"] = True
		state["cm3_why"] = f"load {type(e).__name__}: {_err_text(e)[:160]}"
		print(f"[moe] cuda3 load failed {type(e).__name__}: {_err_text(e)}", flush=True)
		return None
	return lib3


def _cm3_runtime(bank):
	key = _cm3_lib_key(bank["enc"])
	return _CM_RUNTIME.get(key), _CM_RUNTIME.get(key + "_attrs", {})


def _cm3_setup(state, weights):
	splan = state.get("cm3_splan")
	if splan is None:
		raise ValueError("no cuda3 build was started (unsupported weights or the build failed to start)")
	enc, t13, t2 = splan
	n = LOCAL_EXPERTS
	shared = state.get("cm_bank")
	if enc == 0 and not any(t13) and not any(t2) and shared is not None:
		bank = dict(shared)
	else:
		w13, w2 = weights["w13"], weights["w2"]
		dev = w13.device
		p13, p2 = _cm_rows_perm(0, dev), _cm_rows_perm(1, dev)
		c13 = torch.empty((n, CM_DIM // 8, 64, 32, 4), dtype=torch.int32, device=dev)
		s13 = torch.empty((n, CM_DIM // 8, 8, 32, 16), dtype=torch.uint8, device=dev)
		c2 = torch.empty((n, CM_DIM // 16, 64, 32, 4), dtype=torch.int32, device=dev)
		s2 = torch.empty((n, CM_DIM // 16, 8, 32, 16), dtype=torch.uint8, device=dev)
		for e in range(n):
			wc, u = _cm3_encode_expert(w13[e], weights["w13_sf"][e], enc, t13[e])
			c13[e] = _cm_repack_codes(wc, p13)
			s13[e] = _cm_repack_scales(u, p13)
			wc, u = _cm3_encode_expert(w2[e], weights["w2_sf"][e], enc, t2[e])
			c2[e] = _cm_repack_codes(wc, p2)
			s2[e] = _cm_repack_scales(u, p2)
		f13 = torch.tensor([2.0 ** -t for t in t13], dtype=torch.float32, device=dev)
		f2 = torch.tensor([2.0 ** -t for t in t2], dtype=torch.float32, device=dev)
		sms = torch.cuda.get_device_properties(dev).multi_processor_count if dev.type == "cuda" else 132
		bank = {"c13": c13, "s13": s13, "c2": c2, "s2": s2,
			"gs13": (weights["w13_gs"].to(torch.float32).reshape(-1) * f13).contiguous(),
			"gs2": (weights["w2_gs"].to(torch.float32).reshape(-1) * f2).contiguous(),
			"nw": (weights["post_expert_norm"].float().reshape(-1) + 1.0).contiguous(),
			"sms": int(sms)}
	bank.update(start=0, count=n, enc=int(enc), t13=list(t13), t2=list(t2),
		shared=shared is not None and bank["c13"] is shared["c13"])
	state["cm3_bank"] = bank


def _cm3_plan_ok(cfg, pairs: int) -> bool:
	if not (isinstance(cfg, tuple) and len(cfg) == 5):
		return False
	g1, g2, pf, cs, pdl = cfg
	return (1 <= pairs <= CM3_PMAX and cs in (1, 2, 4, 8) and 0 <= pf <= 64 and pdl in (0, 1)
		and all(_cm3_cfg_ok(g) and _cm3_smem(g, pairs) <= CM_SMEM_MAX for g in (g1, g2)))


def _cm3_configs(state, tokens: int):
	bank = state.get("cm3_bank")
	if bank is None or tokens not in CM3_CONFIGS:
		return []
	lib3, attrs = _cm3_runtime(bank)
	if lib3 is None:
		return []
	pairs = TOP_K * tokens
	return [c for c in CM3_CONFIGS[tokens] if _cm3_plan_ok(c, pairs)
		and not any(attrs.get((mode, g[0], g[1]), (0, 0))[1] for mode, g in ((0, c[0]), (1, c[1])))]


def _cm3_prep(state, topk_ids, local_ids, local_start, tokens: int, cfg):
	if (local_ids.dtype != torch.int32 or not local_ids.is_contiguous() or tuple(local_ids.shape) != (tokens, TOP_K)):
		raise ValueError("cuda3 moe: local ids must be contiguous int32 [T, 8]")
	return (local_ids,)


def _cm3_compute(state, x, topk_weights, p, cfg):
	(local_ids,) = p
	g1, g2, pf, cs, pdl = cfg
	bank = state["cm3_bank"]
	lib3, _ = _cm3_runtime(bank)
	tokens = local_ids.shape[0]
	pairs = TOP_K * tokens
	if x.dtype != torch.bfloat16 or tuple(x.shape) != (tokens, CM_DIM):
		raise ValueError("cuda3 moe: x must be BF16 [T, 4096]")
	if not x.is_contiguous() or x.data_ptr() % 16:
		x = x.contiguous().clone()
	tw = topk_weights.to(torch.float32).contiguous()
	dev = x.device
	ss = torch.empty(pairs, dtype=torch.float32, device=dev)
	inter = torch.empty((pairs, CM_DIM), dtype=torch.bfloat16, device=dev)
	y = torch.empty((pairs, CM_DIM), dtype=torch.float32, device=dev)
	out = torch.empty((tokens, CM_DIM), dtype=torch.bfloat16, device=dev)
	lib3.gemm(0, g1, bank, x, inter, local_ids, ss, pairs, 0, 0)
	lib3.gemm(1, g2, bank, inter, y, local_ids, ss, pairs, pdl, pf)
	lib3.combine(local_ids, tw, ss, y, bank["nw"], out, tokens, 0, cs, pdl)
	return out


def _cm3_name(cfg) -> str:
	def one(g):
		mt, tg, w, sd = g
		return f"{mt}x{tg}w{w}s{sd}"
	g1, g2, pf, cs, pdl = cfg
	return f"{one(g1)}+{one(g2)}/p{pf}c{cs}" + ("" if pdl else "/nopdl")


def _cm5_ssl(sd: int, sf: int) -> int:
	return (1 if sd <= 8 else 2) if sf == 1 else _cm_ssl(sd)


def _cm5_ring(cfg, sf: int) -> int:
	mt, tg, w, sd = cfg
	nt = _cm_ceil_div(tg, 8)
	xnb = tg * 128 if tg < 8 else 1024
	ssl = _cm5_ssl(sd, sf)
	scale = 640 * mt * ssl + 32 * mt if sf == 1 else 512 * mt * ssl
	return 512 * mt * sd + scale + sd * nt * xnb


def _cm5_acc0s(cfg, sf: int = 0, bal: int = 0, big: bool = False) -> int:
	mt, tg = cfg[0], cfg[1]
	nt = _cm_ceil_div(tg, 8)
	return 512 * mt * nt if (mt * nt >= 16 or (sf == 2 and (mt * nt == 4 or (
		big and mt * nt == 8 and tg >= 16 and bal in (7, 9, 11))))) else 0


def _cm5_smem(cfg, p: int, sf: int, bal: int = 0, big: bool = False) -> int:
	mt, tg, w, sd = cfg
	return (4 * ((p + 3) & ~3) + ((p + 15) & ~15) + 128 * w + 256
		+ w * (_cm5_ring(cfg, sf) + _cm5_acc0s(cfg, sf, bal, big)))


class _Cm5Lib:

	def _fn(self, part, name, argtypes):
		f = getattr(self.dll[part], name)
		f.argtypes = argtypes
		f.restype = ctypes.c_int
		return f

	@staticmethod
	def _check(rc: int, what: str):
		if rc != 0:
			raise RuntimeError(f"{what} failed with CUDA error {rc}")

	def setup(self, mode: int, mt: int, tg: int, sf: int, smem: int, bal: int = 0):
		self._check(self._setup[mode](mt, tg, sf, bal, smem), f"cuda5 setup m{mode} {mt}x{tg} sf{sf} bal{bal}")

	def attrs(self, mode: int, mt: int, tg: int, sf: int, bal: int = 0):
		arr = (ctypes.c_int * 4)()
		self._check(self._attrs[mode](mt, tg, sf, bal, arr), f"cuda5 attrs m{mode} {mt}x{tg} sf{sf} bal{bal}")
		return tuple(arr)

	def gemm(self, mode, cfg, sf, bank, x, out, ids, ss, p, pdl, pf, bal=0, skth=0, warm=0):
		if bank["enc"] != 0:
			raise RuntimeError("v3.1 kernels take only the standard scale encoding")
		mt, tg, w, sd = cfg
		sfc = sd if sf == 2 else sf
		if sf == 1:
			f5 = bank.get("f5")
			if f5 is None:
				raise RuntimeError("no 5-bit scale plane for this bank")
			codes, gs = (bank["c13"], bank["gs13"]) if mode == 0 else (bank["c2"], bank["gs2"])
			scales, hi, esc = f5[mode]
			sp, hp, ep = scales.data_ptr(), hi.data_ptr(), esc.data_ptr()
		else:
			k13, k2 = ((("c13x", "c2x") if getattr(self, "x8", False) and mt >= X8_MT else ("c13p", "c2p"))
				if sf == 2 else ("c13", "c2"))
			codes, scales, gs = ((bank[k13], bank["s13"], bank["gs13"]) if mode == 0
				else (bank[k2], bank["s2"], bank["gs2"]))
			sp, hp, ep = scales.data_ptr(), None, None
		wp, cp, cap = None, None, 0
		if bal == 2:
			wsl, cnt = bank["skws"][mode], bank["skcnt"][mode]
			wp, cp, cap = wsl.data_ptr(), cnt.data_ptr(), cnt.numel()
		self._check(self._gemm[mode](mt, tg, sfc, bal, codes.data_ptr(), sp, hp, ep, gs.data_ptr(), x.data_ptr(),
			out.data_ptr(), ids.data_ptr(), ss.data_ptr(), bank["nw"].data_ptr(), wp, cp,
			p, bank["start"], sd, _cm5_ssl(sd, sf), int(pdl), int(pf), bank["sms"],
			w, cap, int(skth), int(warm),
			_cm5_smem(cfg, p, sf, bal, getattr(self, "big", False)), _cm_stream()),
			f"cuda5 gemm m{mode} {cfg} sf{sf} bal{bal}")

	def combine(self, ids, tw, ss, y, nw, out, m, start, cs, pdl):
		self._check(self._combine(ids.data_ptr(), tw.data_ptr(), ss.data_ptr(), y.data_ptr(), nw.data_ptr(),
			out.data_ptr(), m, start, int(cs), int(pdl), _cm_stream()), "cuda5 combine")


def _cm5_p2_codes(c: torch.Tensor) -> torch.Tensor:
	out = torch.empty_like(c)
	for i in range(c.shape[0]):
		x = c[i]
		out[i] = (x & ~0x60006000) | ((x & 0x20002000) << 1) | ((x & 0x40004000) >> 1)
	return out


X8_MT = 4


X7C_T = [1073741824, 528, 3, 536870916, 1073741832, 8192, 2112, 4224, 1073742080, 4624, 1, 1057, 33554432, 2162688, 134217728, 34635776, 16384, 34607104, 196608, 270336, 540672, 536870912, 138412032, 276824064, 16793600, 303038464, 65536, 69271552, 512, 33, 2048, 2147484176]


def _x7c_codes(c: torch.Tensor) -> torch.Tensor:
	M = 0x81C081C0
	U = 0xFFFFFFFF
	out = torch.empty_like(c)
	for i in range(c.shape[0]):
		w = c[i].to(torch.int64) & U
		x = torch.zeros_like(w)
		for k, t in enumerate(X7C_T):
			x ^= ((w >> k) & 1) * t
		h = ((x << 5) | (x >> 27)) & U
		y = x ^ h
		q3 = (((y & 0x0E040E04) << 13) | ((y & 0x0E040E04) >> 19)) & U
		q4 = (y & 0x10381038) << 3
		if not (torch.equal(x & M, w & M) and torch.equal(q3, ((w << 26) | (w >> 6)) & U & M)
			and torch.equal(h & M, (w << 4) & M) and torch.equal(q4, ((w << 6) ^ (w >> 2)) & M)):
			raise RuntimeError("X7C encoding does not decode back")
		out[i] = torch.where(x >= 2 ** 31, x - 2 ** 32, x).to(c.dtype)
	return out


def _x8_codes(c: torch.Tensor) -> torch.Tensor:
	M = 0x81C081C0
	U = 0xFFFFFFFF
	out = torch.empty_like(c)
	for i in range(c.shape[0]):
		w = c[i].to(torch.int64) & U
		p1 = w & M
		p2 = (w << 3) & M
		t = (w & 0x2E002E00) * 0x20000004
		p3 = ((t & U) & 0x84008400) | (((t >> 32) & U) & (U ^ 0x84008400))
		p4 = ((w & 0x40074007) * 66) & M
		del t
		base = p1 | (((p3 << 6) | (p3 >> 26)) & U) | (p2 >> 4)
		b = lambda x, k: (x >> k) & 1
		w25 = b(p4, 31)
		w17 = b(p4, 23) ^ w25
		w9 = b(p4, 15) ^ w17
		w1 = b(p4, 7) ^ w9
		x = (base | b(p4, 6) ^ b(base, 8) | (w1 << 1) | (w9 << 9) | ((b(p4, 8) ^ b(base, 2)) << 10)
			| ((b(p4, 22) ^ b(base, 24)) << 16) | (w17 << 17) | (w25 << 25) | ((b(p4, 24) ^ b(base, 18)) << 26))
		q3 = (((x << 26) | (x >> 6)) & U) & M
		q2 = (x << 4) & M
		q4 = ((x << 6) ^ (x >> 2)) & M
		if not (torch.equal(x & M, p1) and torch.equal(q3, p3) and torch.equal(q2, p2) and torch.equal(q4, p4)):
			raise RuntimeError("X8 encoding does not decode back")
		out[i] = torch.where(x >= 2 ** 31, x - 2 ** 32, x).to(c.dtype)
	return out


CM5_SF = 2


def _cm5_name(cfg) -> str:
	bal, skth = cfg[5], cfg[6]
	return _cm3_name(cfg[:5]) + (f"/b{bal}" if bal else "") + (f"t{skth}" if skth else "")


CM9_CUDA_SRC = r"""#ifndef OKC_EMU
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DYN_SMEM(name) extern __shared__ __align__(16) unsigned char name[]
#define DEVI static __device__ __forceinline__
#define OKC_COUNT(i)
#endif

#ifndef OKC_PART
#define OKC_PART 6
#endif
#ifndef OKC_X8_MT
#define OKC_X8_MT 4
#endif
#ifndef OKC_KD
#define OKC_KD 4096
#endif
#define OKC_HAS_SF1 (OKC_KD % 1024 == 0 && OKC_KD <= 4096)

namespace okc31 {


constexpr int NE = 32;
constexpr int KD = OKC_KD;
constexpr int NCH = KD / 64;
constexpr int NSG = NCH / 8;
constexpr int NG16 = NCH / 16;
constexpr int TOPK = 8;
constexpr int PMAX = 2048;
constexpr int NESC = 4;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float POST_EPS = 1e-8f;
static_assert(KD % 512 == 0 && KD >= 512, "K must be a multiple of 512");

struct GemmArgs {
  const uint4* codes;
  const uint4* scales;
  const uint4* hi;
  const uint4* esc;
  const float* gs;
  const uint16_t* x;
  uint16_t* out;
  const int* ids;
  float* ss;
  const float* nw;
  int P;
  int local_start;
  int sd;
  int ssl;
  int pdl;
  int pf;
  float* skws;
  int* skcnt;
  int warm;
  int skth;
  unsigned mul3;
  unsigned mul4;
};

struct CombArgs {
  const int* ids;
  const float* tw;
  const float* ss;
  const uint16_t* y;
  const float* nw;
  uint16_t* out;
  int local_start;
  int pdl;
  int cs;
};

#ifndef OKC_EMU
DEVI uint32_t smem_u32(const void* p) {
  uint32_t r;
  asm volatile("{\n .reg .u64 t;\n cvta.to.shared.u64 t, %1;\n cvt.u32.u64 %0, t;\n}\n" : "=r"(r) : "l"(p));
  return r;
}
DEVI void cp_cg16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
DEVI void cp_ca16(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
DEVI uint4 ld_v4(const void* p) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
DEVI void cp_wait_dyn(int n) {
  switch (n) {
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    case 7: cp_wait<7>(); break;
    case 8: cp_wait<8>(); break;
    case 9: cp_wait<9>(); break;
    case 10: cp_wait<10>(); break;
    case 11: cp_wait<11>(); break;
    case 12: cp_wait<12>(); break;
    case 13: cp_wait<13>(); break;
    case 14: cp_wait<14>(); break;
    case 15: cp_wait<15>(); break;
    case 16: cp_wait<16>(); break;
    case 17: cp_wait<17>(); break;
    case 18: cp_wait<18>(); break;
    case 19: cp_wait<19>(); break;
    case 20: cp_wait<20>(); break;
    case 21: cp_wait<21>(); break;
    case 22: cp_wait<22>(); break;
    default: cp_wait<0>(); break;
  }
}
DEVI void bar_sync() { asm volatile("bar.sync 0;\n" ::: "memory"); }
DEVI void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEVI void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEVI uint32_t ballot(int p) {
  uint32_t r;
  asm volatile("{\n .reg .pred q;\n setp.ne.s32 q, %1, 0;\n vote.sync.ballot.b32 %0, q, 0xffffffff;\n}\n"
               : "=r"(r) : "r"(p));
  return r;
}
DEVI int popc(uint32_t v) {
  uint32_t r;
  asm("popc.b32 %0, %1;\n" : "=r"(r) : "r"(v));
  return (int)r;
}
DEVI int shfl_idx(int v, int src) {
  int r;
  asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;\n" : "=r"(r) : "r"(v), "r"(src));
  return r;
}
DEVI int shfl_up(int v, int d) {
  int r;
  asm volatile("shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;\n" : "=r"(r) : "r"(v), "r"(d));
  return r;
}
DEVI float shfl_xor_f(float v, int m) {
  float r;
  asm volatile("{\n .reg .b32 a, b;\n mov.b32 a, %1;\n shfl.sync.bfly.b32 b, a, %2, 0x1f, 0xffffffff;\n"
               " mov.b32 %0, b;\n}\n" : "=f"(r) : "f"(v), "r"(m));
  return r;
}
DEVI uint32_t match_any(int v) { return __match_any_sync(0xffffffffu, v); }
DEVI void syncwarp() { __syncwarp(0xffffffffu); }
DEVI int lowest_lane(uint32_t m) { return __ffs((int)m) - 1; }
DEVI void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
DEVI uint32_t bf2_scale(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVI uint32_t bf2_scale_l(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n"
      " fma.rn.bf16x2 %0, %1, t, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVI uint32_t bf2_scale_h(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n"
      " fma.rn.bf16x2 %0, %1, t, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVI void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                   uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI float ex2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI float rsqrtf_(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI uint16_t f2bf(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(r) : "f"(x));
  return r;
}
DEVI uint32_t f2bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float bf2f_lo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bf2f_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
DEVI void red_add_f32(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(p), "f"(v) : "memory");
}
DEVI int atom_add_s32(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
DEVI float ld_cg_f32(const float* p) {
  float r;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(r) : "l"(p) : "memory");
  return r;
}
#endif

DEVI int imin(int a, int b) { return a < b ? a : b; }

DEVI int warp_incl_scan(int v, int lane) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int u = shfl_up(v, d);
    if (lane >= d) v += u;
  }
  return v;
}

template <int TG>
DEVI void task_info(int tau, int incl_t, int texcl, int ge, int ce, int pexcl, int& e, int& rb, int& nv,
                    int& pb) {
  e = popc(ballot(incl_t <= tau));
  const int tex = shfl_idx(texcl, e);
  const int gee = shfl_idx(ge, e);
  const int cee = shfl_idx(ce, e);
  const int pex = shfl_idx(pexcl, e);
  const int loc = tau - tex;
  rb = loc / gee;
  const int gidx = loc - rb * gee;
  const int rem = cee - gidx * TG;
  nv = rem < TG ? rem : TG;
  pb = pex + gidx * TG;
}

DEVI int imax(int a, int b) { return a > b ? a : b; }

template <int K> struct IC { static constexpr int value = K; };

DEVI int muldiv(unsigned a, unsigned b, unsigned d) { return (int)((a * b) / d); }
DEVI int range_lo(int w, int LU, int W, int U, int lo) { return lo + U * muldiv((unsigned)w, (unsigned)LU, (unsigned)W); }
DEVI int range_lo_w(int w, int LU, int W, int U, int lo, int wa, int wb) {
  const int r = W & 3;
  const int nh = (w >> 2) * r + imin(w & 3, r), nhw = ((W >> 2) + 1) * r;
  return lo + U * muldiv((unsigned)(wa * nh + wb * (w - nh)), (unsigned)LU, (unsigned)(wa * nhw + wb * (W - nhw)));
}

#ifndef OKC_CWA
#define OKC_CWA 7
#endif
#ifndef OKC_CWB
#define OKC_CWB 1
#endif
DEVI int cw_count(long long r, int ge, int rbn, int ipg, int F, int L, int rowcost) {
  if (ge == 0 || r < 0) return 0;
  const int rbc2 = 2 * rowcost;
  if (r >= (long long)rbc2 * rbn) return rbn * ge * ipg;
  const int ri = (int)r;
  const int q = ri / rbc2;
  const int r1 = ri - q * rbc2;
  const int nf = (ge - 1) * ipg;
  int c = 0;
  if (r1 >= F) c = imin(nf, (r1 - F) / (2 * F) + 1);
  const int r2 = r1 - 2 * nf * F - L;
  if (r2 >= 0) c += imin(ipg, r2 / (2 * L) + 1);
  return q * ge * ipg + c;
}
DEVI long long cw_prefix2(int k, int ge, int rbn, int ipg, int F, int rowc) {
  if (ge == 0 || k <= 0) return 0;
  k = imin(k, rbn * ge);
  const int rb = k / ge, g = k - rb * ge;
  return 2LL * ((long long)rb * ipg * rowc + (long long)g * ipg * F);
}
DEVI long long cw_upre2(int k, int ge, int rbn, int NU, int F, int L, int rowc) {
  if (ge == 0 || k <= 0) return 0;
  const int per_rb = ge * NU;
  k = imin(k, rbn * per_rb);
  const int rb = k / per_rb, rem = k - rb * per_rb;
  const int g = rem / NU, j = rem - g * NU;
  return 2LL * ((long long)rb * NU * rowc + (long long)g * NU * F + (long long)j * (g == ge - 1 ? L : F));
}

DEVI void route_cta(const int* ids, int P, int local_start, int* s_lst, unsigned char* s_e, int* s_w,
                    int* s_cnt, int* s_off) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int W = blockDim.x >> 5;
  const int NWS = (P + 31) >> 5;
  if (NWS <= W && NWS <= 8) {
    int e = NE;
    uint32_t m = 0u;
    if (warp < NWS) {
      const int p = warp * 32 + lane;
      s_w[warp * 32 + lane] = 0;
      if (p < P) {
        const int v = ids[p] - local_start;
        if ((unsigned)v < (unsigned)NE) e = v;
      }
      m = match_any(e);
      syncwarp();
      if (e < NE && lane == lowest_lane(m)) s_w[warp * 32 + e] = popc(m);
    }
    bar_sync();
    if (warp == 0) {
      int cw[8];
#pragma unroll
      for (int w = 0; w < 8; ++w) cw[w] = (w < NWS) ? s_w[w * 32 + lane] : 0;
      int run = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w < NWS) s_w[w * 32 + lane] = run;
        run += cw[w];
      }
      const int inc = warp_incl_scan(run, lane);
      s_cnt[lane] = run;
      s_off[lane] = inc - run;
    }
    bar_sync();
    if (warp < NWS && e < NE) {
      const int r = popc(m & ((1u << lane) - 1u));
      s_lst[s_off[e] + s_w[warp * 32 + e] + r] = warp * 32 + lane;
    }
    bar_sync();
    return;
  }
  for (int i = tid; i < W * 32; i += blockDim.x) s_w[i] = 0;
  bar_sync();
  const int seg = (P + W - 1) / W;
  const int p0 = warp * seg;
  const int p1 = imin(P, p0 + seg);
  for (int base = p0; base < p1; base += 32) {
    const int p = base + lane;
    int e = NE;
    if (p < p1) {
      const int v = ids[p] - local_start;
      if ((unsigned)v < (unsigned)NE) e = v;
      s_e[p] = (unsigned char)e;
    }
    const uint32_t m = match_any(e);
    if (e < NE && lane == lowest_lane(m)) s_w[warp * 32 + e] += popc(m);
    syncwarp();
  }
  bar_sync();
  if (warp == 0) {
    int run = 0;
    for (int w = 0; w < W; ++w) {
      const int c = s_w[w * 32 + lane];
      s_w[w * 32 + lane] = run;
      run += c;
    }
    const int inc = warp_incl_scan(run, lane);
    s_cnt[lane] = run;
    s_off[lane] = inc - run;
  }
  bar_sync();
  for (int base = p0; base < p1; base += 32) {
    const int p = base + lane;
    const int e = (p < p1) ? (int)s_e[p] : NE;
    const uint32_t m = match_any(e);
    if (e < NE) {
      const int r = popc(m & ((1u << lane) - 1u));
      s_lst[s_off[e] + s_w[warp * 32 + e] + r] = p;
    }
    syncwarp();
    if (e < NE && lane == lowest_lane(m)) s_w[warp * 32 + e] += popc(m);
    syncwarp();
  }
  bar_sync();
}

template <int NGMAX>
DEVI void route_cta_fast(const int* ids, int P, int local_start, int* s_lst, unsigned char* s_e, int* s_w,
                         int* s_cnt, int* s_off) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int W = blockDim.x >> 5;
  const int NWS = (P + 31) >> 5;
  const int seg = (P + W - 1) / W;
  if ((NWS <= W && NWS <= 8) || seg > 32 * NGMAX) {
    route_cta(ids, P, local_start, s_lst, s_e, s_w, s_cnt, s_off);
    return;
  }
  const int p0 = warp * seg;
  const int p1 = imin(P, p0 + seg);
  int ev[NGMAX];
#pragma unroll
  for (int k = 0; k < NGMAX; ++k) {
    const int p = p0 + 32 * k + lane;
    ev[k] = (p < p1) ? ids[p] : 0;
  }
  for (int i = tid; i < W * 32; i += blockDim.x) s_w[i] = 0;
  bar_sync();
  int pos[NGMAX];
#pragma unroll
  for (int k = 0; k < NGMAX; ++k) {
    const int base = p0 + 32 * k;
    int e = NE;
    pos[k] = 0;
    if (base < p1) {
      const int p = base + lane;
      if (p < p1) {
        const int v = ev[k] - local_start;
        if ((unsigned)v < (unsigned)NE) e = v;
      }
      const uint32_t m = match_any(e);
      const int run = (e < NE) ? s_w[warp * 32 + e] : 0;
      pos[k] = run + popc(m & ((1u << lane) - 1u));
      syncwarp();
      if (e < NE && lane == lowest_lane(m)) s_w[warp * 32 + e] = run + popc(m);
      syncwarp();
    }
    ev[k] = e;
  }
  bar_sync();
  if (warp == 0) {
    int run = 0;
    for (int w = 0; w < W; ++w) {
      const int c = s_w[w * 32 + lane];
      s_w[w * 32 + lane] = run;
      run += c;
    }
    const int inc = warp_incl_scan(run, lane);
    s_cnt[lane] = run;
    s_off[lane] = inc - run;
  }
  bar_sync();
#pragma unroll
  for (int k = 0; k < NGMAX; ++k) {
    const int e = ev[k];
    if (e < NE) s_lst[s_off[e] + s_w[warp * 32 + e] + pos[k]] = p0 + 32 * k + lane;
  }
  bar_sync();
}

DEVI void expand5(uint32_t N, uint32_t H, uint32_t& X, uint32_t& Y) {
  X = (N & 0x0F0F0F0Fu) | (H & 0x10101010u) | 0x60606060u;
  Y = ((N >> 4) & 0x0F0F0F0Fu) | ((H << 4) & 0x10101010u) | 0x60606060u;
}
DEVI void patch5(const unsigned char* slot, int c, int lane, uint32_t& X, uint32_t& Y) {
#pragma unroll
  for (int k = 0; k < NESC; ++k) {
    const uint32_t w = *reinterpret_cast<const uint32_t*>(slot + 4 * k);
    const int ch = (int)((w >> 8) & 63u);
    if ((w >> 31) && (int)((w >> 15) & 31u) == lane && (ch >> 2) == (c >> 2)) {
      const int j = 2 * (ch & 3) + (int)((w >> 14) & 1u);
      const uint32_t sh = 8u * (uint32_t)(j & 3);
      const uint32_t keep = ~(0xFFu << sh), put = (w & 0xFFu) << sh;
      if (j < 4) X = (X & keep) | put;
      else Y = (Y & keep) | put;
      OKC_COUNT(8);
    }
  }
}

template <int MODE, int MT, int TG, int MAXW, int SF, int BALP, int SDC = 0>
__global__ void __launch_bounds__(MAXW * 32, 1) gemm31(const GemmArgs a) {
  constexpr bool CWS = BALP == 6;
  constexpr bool CW = BALP == 5 || CWS;
  constexpr bool RR = BALP == 7 || BALP == 9 || BALP == 11;
  constexpr bool SMW = BALP == 11;
  constexpr int BAL = RR ? (BALP == 9 ? 1 : 0) : BALP >= 3 ? (BALP == 5 ? 0 : CWS ? 2 : BALP - 3) : BALP;
  static_assert(BALP < 3 || (SDC == 4 && SF == 0), "unrolled loop: v4 SD 4 builds only");
  static_assert(BALP <= 7 || BALP == 9 || BALP == 11, "work split");
  constexpr bool V4 = SDC > 0;
  constexpr bool X8 = V4 && MT >= OKC_X8_MT;
  static_assert(SDC == 0 || (SF == 0 && SDC >= 4 && SDC % 2 == 0), "v4: SF 0, even SD >= 4");
  constexpr int NT = (TG + 7) / 8;
  constexpr int MTILES = (MODE == 0) ? (KD / 8) : (KD / 16);
  constexpr int RBN = MTILES / MT;
  constexpr int XSH = (MODE == 0) ? 3 : 0;
  constexpr int XHS = (TG < 8) ? TG * 64 : 512;
  constexpr int XNB = 2 * XHS;
  constexpr int PSLOT = MT * NT * 512;
  constexpr bool BIG = RR && TG >= 16;
  constexpr bool ACC0S = (V4 && (MT * NT == 4 || (MT * NT == 8 && BIG))) || MT * NT >= 16;
  static_assert(MTILES % MT == 0 && (TG == 4 || TG % 8 == 0), "tile shape");
  static_assert(SF == 0 || (NCH % 16 == 0 && NCH <= 64), "5-bit plane: K a multiple of 1024, at most 4096");
  static_assert(BAL >= 0 && BAL <= 2 && (SF == 0 || BAL == 0), "balanced splits: SF 0 only");
  constexpr bool UNR4 = V4 && SDC == 4 && BALP >= 3;
  constexpr int U = (BAL && !CW) ? (UNR4 ? 4 : 2) : 8;
  OKC_DYN_SMEM(smem_raw);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int W = blockDim.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int SD = V4 ? SDC : a.sd, SSL = V4 ? (SDC + 7) / 8 : a.ssl, P = a.P;
  const uint32_t mul3 = a.mul3, mul4 = a.mul4;
  const uint4* const g_codes = a.codes;
  const uint4* const g_scales = a.scales;
  const uint4* const g_hi = a.hi;
  const uint4* const g_esc = a.esc;
  const float* const g_gs = a.gs;
  const float r_gs = g_gs[threadIdx.x & 31];
  const uint16_t* const g_x = a.x;
  uint16_t* const g_out = a.out;
  float* const g_ss = a.ss;
  const float* const g_nw = a.nw;
  float* const g_skws = a.skws;
  int* const g_skcnt = a.skcnt;

  const int PP = (P + 3) & ~3;
  const int PP16 = (P + 15) & ~15;
  int* const s_lst = reinterpret_cast<int*>(smem_raw);
  unsigned char* const s_e = smem_raw + 4 * PP;
  int* const s_w = reinterpret_cast<int*>(smem_raw + 4 * PP + PP16);
  int* const s_cnt = s_w + 32 * W;
  int* const s_off = s_cnt + 32;
  unsigned char* const rings = smem_raw + 4 * PP + PP16 + 128 * W + 256;
  const int scale_bytes = SF ? (640 * MT * SSL + 32 * MT) : (512 * MT * SSL);
  const int ring_bytes = 512 * MT * SD + scale_bytes + SD * NT * XNB;
  unsigned char* const wreg = rings + warp * ring_bytes;
  unsigned char* const sreg = wreg + SD * MT * 512;
  unsigned char* const hreg = sreg + SSL * MT * 512;
  unsigned char* const ereg = hreg + SSL * MT * 128;
  unsigned char* const xreg = sreg + scale_bytes;
  unsigned char* const dreg = rings + W * ring_bytes + warp * PSLOT;
  const uint32_t wreg_u = smem_u32(wreg);
  const uint32_t sreg_u = smem_u32(sreg);
  const uint32_t hreg_u = smem_u32(hreg);
  const uint32_t ereg_u = smem_u32(ereg);
  const uint32_t xreg_u = smem_u32(xreg);

  if (MODE == 0 && a.pdl) griddep_wait();
  route_cta_fast<8>(a.ids, P, a.local_start, s_lst, s_e, s_w, s_cnt, s_off);

  const int ce = s_cnt[lane];
  const int ge = (ce + TG - 1) / TG;
  const int te = ge * RBN;
  const int incl_t = warp_incl_scan(te, lane);
  const int incl_c = warp_incl_scan(ce, lane);
  const int NB = shfl_idx(incl_t, 31);
  const int pexcl = incl_c - ce;
  const int texcl = incl_t - te;
  const int G = gridDim.x;
  int b0, lo, hi;
  bool sk = false;
  if (BAL == 2) {
    const int per = (NB + G - 1) / G;
    sk = (unsigned)per * (unsigned)G * 100u > (unsigned)NB * (unsigned)(100 + a.skth);
  }
  constexpr int NU = NCH / U;
  constexpr int CWF = OKC_CWA + OKC_CWB * NT;
  int cw_L = CWF, cw_row = 0;
  long long cw_ex2 = 0, cw_tot = 0;
  if (CW) {
    const int nvl = ce - (ge - 1) * TG;
    cw_L = OKC_CWA + OKC_CWB * (ge > 0 ? (nvl + 7) / 8 : 1);
    cw_row = ge > 0 ? (ge - 1) * CWF + cw_L : 0;
    const int ecost = RBN * NU * cw_row;
    const int inc = warp_incl_scan(ecost, lane);
    cw_ex2 = 2LL * (inc - ecost);
    cw_tot = shfl_idx(inc, 31);
  }
  auto psum2 = [&](int u) -> long long {
    long long v = cw_upre2(u - texcl * NU, ge, RBN, NU, CWF, cw_L, cw_row);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
  };
  auto ucount = [&](long long t) -> int {
    const int c = cw_count(t - cw_ex2, ge, RBN, NU, CWF, cw_L, NU * cw_row);
    return shfl_idx(warp_incl_scan(c, lane), 31);
  };
  auto cta_u = [&](int i) -> int {
    if (i <= 0) return 0;
    if (i >= G) return NB * NU;
    return ucount((2LL * i * cw_tot - 1) / G);
  };
  int cw_u0 = 0, cw_u1 = 0;
  if (CWS) {
    cw_u0 = cta_u((int)blockIdx.x);
    cw_u1 = cta_u((int)blockIdx.x + 1);
    b0 = cw_u0 / NU;
    lo = (cw_u0 - b0 * NU) * U;
    hi = (cw_u1 - b0 * NU) * U;
  } else if (CW) {
    auto cta_lo = [&](int i) -> int {
      if (i <= 0) return 0;
      const long long t = (2LL * i * cw_tot - 1) / G;
      const int c = cw_count(t - cw_ex2, ge, RBN, 1, NU * CWF, NU * cw_L, NU * cw_row);
      return shfl_idx(warp_incl_scan(c, lane), 31);
    };
    b0 = cta_lo((int)blockIdx.x);
    const int b1 = (int)blockIdx.x + 1 >= G ? NB : cta_lo((int)blockIdx.x + 1);
    lo = 0;
    hi = (b1 - b0) * NCH;
  } else if (sk) {
    const unsigned T2 = (unsigned)NB * (NCH / 2);
    const int Q0 = 2 * muldiv(blockIdx.x, T2, G);
    const int Q1 = 2 * muldiv(blockIdx.x + 1, T2, G);
    b0 = Q0 / NCH;
    lo = Q0 - b0 * NCH;
    hi = Q1 - b0 * NCH;
  } else if (RR) {
    const int per = NB / G, rem = NB - per * G, bi = (int)blockIdx.x;
    b0 = 0;
    lo = 0;
    hi = (per + (bi < rem ? 1 : 0)) * NCH;
  } else {
    const int per = NB / G, rem = NB - per * G, bi = (int)blockIdx.x;
    b0 = bi * per + imin(bi, rem);
    const int b1 = b0 + per + (bi < rem ? 1 : 0);
    lo = 0;
    hi = (b1 - b0) * NCH;
  }
  auto gblk = [&](int lb) -> int { return RR ? (int)blockIdx.x + lb * G : b0 + lb; };
  const int LU = (hi - lo) / U;
  const int smw_a = (SMW && a.skth > 0) ? (a.skth >> 5) : 1, smw_b = (SMW && a.skth > 0) ? (a.skth & 31) : 1;
  int qs, qe;
  if (CW) {
    const int ua = b0 * NU + lo / U, ub = b0 * NU + hi / U;
    const long long P0x2 = psum2(ua), P1x2 = psum2(ub);
    auto warp_lo = [&](int w) -> int {
      if (w <= 0) return lo;
      if (w >= W) return hi;
      const long long T = (long long)W * P0x2 + (long long)w * (P1x2 - P0x2);
      return U * ucount((T - 1) / W) - b0 * NCH;
    };
    qs = warp_lo(warp);
    qe = warp_lo(warp + 1);
    if (lane == 0) {
      s_w[warp] = qs;
      if (warp == W - 1) s_w[W] = qe;
    }
  } else {
    qs = SMW ? range_lo_w(warp, LU, W, U, lo, smw_a, smw_b) : range_lo(warp, LU, W, U, lo);
    qe = SMW ? range_lo_w(warp + 1, LU, W, U, lo, smw_a, smw_b) : range_lo(warp + 1, LU, W, U, lo);
  }

  if (MODE == 1 && a.pf > 0 && qs < qe) {
    int pe, prb, pnv, ppb;
    task_info<TG>(gblk(qs / NCH), incl_t, texcl, ge, ce, pexcl, pe, prb, pnv, ppb);
    const size_t mt0 = (size_t)pe * MTILES + (size_t)prb * MT;
    const uint4* pc = g_codes + mt0 * (NCH * 32) + lane;
    const int c0 = qs % NCH;
    const int c1 = imin(NCH, c0 + imin(a.pf, qe - qs));
    for (int c = c0; c < c1; ++c) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        prefetch_l2(pc + (m * NCH + c) * 32);
        if (SF == 0) {
          if ((c & 7) == 0 || (BAL != 0 && c == c0))
            prefetch_l2(g_scales + mt0 * (NSG * 32) + lane + (m * NSG + (c >> 3)) * 32);
        } else if ((c & 15) == 0 || c == c0) {
          prefetch_l2(g_scales + mt0 * (NG16 * 32) + lane + (m * NG16 + (c >> 4)) * 32);
          prefetch_l2(g_hi + (mt0 + m) * (NG16 * 8) + (c >> 4) * 8 + (lane & 7));
        }
      }
    }
  }
  const bool pre = MODE == 1 && V4 && a.pdl && (a.warm & 1);
  if (!pre) {
    if (a.pdl) griddep_wait();
    griddep_launch();
  }
  if (MODE == 0 && blockIdx.x == 0) {
    for (int p = threadIdx.x; p < P; p += blockDim.x) g_ss[p] = 0.f;
  }

  const int D = SD - 1;

  const uint4* p_code = g_codes;
  const uint4* p_scale = g_scales;
  const uint4* p_hi = g_hi;
  const uint16_t* p_x[NT];
  int p_v[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) { p_x[n] = g_x; p_v[n] = 0; }
  int p_slot = 0;

  int c_mt = 0, c_nv = 0, c_pb = 0, c_ntv = 0, c_bl = 0, c_z = 0, c_esc = 0;
  float c_gs = 0.f;
  float c_nw[MT][2];
#pragma unroll
  for (int m = 0; m < MT; ++m) { c_nw[m][0] = 1.f; c_nw[m][1] = 1.f; }
  int c_slot = 0;
  float acc[MT][NT][4];
  float acc0[MT][NT][4];
  int has0 = 0, hasl = 0, lslot = 0;
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) { acc[m][n][i] = 0.f; acc0[m][n][i] = 0.f; }
  uint4 sv[MT];
  uint4 nv5[MT];
  uint32_t hv5[MT];
  uint2 sv2[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) sv2[m] = make_uint2(0u, 0u);
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    sv[m] = make_uint4(0u, 0u, 0u, 0u);
    nv5[m] = make_uint4(0u, 0u, 0u, 0u);
    hv5[m] = 0u;
  }

  auto begin_block = [&](int tau) {
    int e, rb, nv, pb;
    task_info<TG>(tau, incl_t, texcl, ge, ce, pexcl, e, rb, nv, pb);
    c_mt = rb * MT;
    c_nv = nv;
    c_pb = pb;
    c_ntv = BIG ? __shfl_sync(0xffffffffu, (nv + 7) >> 3, 0) : (nv + 7) >> 3;
    c_gs = __shfl_sync(0xffffffffu, r_gs, e) * 256.f;
    if (MODE == 1) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int h0 = 16 * (c_mt + m) + g;
        c_nw[m][0] = g_nw[h0];
        c_nw[m][1] = g_nw[h0 + 8];
      }
    }
  };

  auto epilogue = [&](const float (&A)[MT][NT][4]) {
    if (MODE == 0) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int col = 8 * (c_mt + m) + g;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          if (NT == 1 || n < c_ntv) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int jj = 8 * n + 2 * t + h;
              if (jj < c_nv) {
                const int pair = s_lst[c_pb + jj];
                const float hg = A[m][n][h] * c_gs;
                const float hu = A[m][n][2 + h] * c_gs;
                const float sgate = hg / (1.f + ex2f(-hg * LOG2E));
                g_out[(size_t)pair * KD + col] = f2bf(sgate * hu);
              }
            }
          }
        }
      }
    } else {
      float ssp[NT][2];
#pragma unroll
      for (int n = 0; n < NT; ++n) { ssp[n][0] = 0.f; ssp[n][1] = 0.f; }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int h0 = 16 * (c_mt + m) + g;
        const float n0 = c_nw[m][0], n1 = c_nw[m][1];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          if (NT == 1 || n < c_ntv) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int jj = 8 * n + 2 * t + h;
              if (jj < c_nv) {
                const int pair = s_lst[c_pb + jj];
                const float y0 = A[m][n][h] * c_gs;
                const float y1 = A[m][n][2 + h] * c_gs;
                g_out[(size_t)pair * KD + h0] = f2bf(y0);
                g_out[(size_t)pair * KD + h0 + 8] = f2bf(y1);
                const float q0 = y0 * n0, q1 = y1 * n1;
                ssp[n][h] += q0 * q0 + q1 * q1;
              }
            }
          }
        }
      }
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (NT == 1 || n < c_ntv) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float v = ssp[n][h];
            v += shfl_xor_f(v, 4);
            v += shfl_xor_f(v, 8);
            v += shfl_xor_f(v, 16);
            const int jj = 8 * n + 2 * t + h;
            if (g == 0 && jj < c_nv) red_add_f32(g_ss + s_lst[c_pb + jj], v);
          }
        }
      }
    }
  };

  auto issue = [&](int q, bool may_start, auto kc, int part = 3) {
    constexpr int KI = decltype(kc)::value;
    if (KI >= 0) may_start = (KI == 0);
    if (q < qe) {
      const int c = (int)((unsigned)q % NCH);
      if ((part & 1) && may_start && (c == 0 || q == qs)) {
        int e, rb, nv, pb;
        task_info<TG>(gblk((int)((unsigned)q / NCH)), incl_t, texcl, ge, ce, pexcl, e, rb, nv, pb);
        const size_t mt0 = (size_t)e * MTILES + (size_t)rb * MT;
        p_code = g_codes + mt0 * (NCH * 32) + lane;
        if (SF == 0) {
          p_scale = g_scales + mt0 * (NSG * 32) + lane;
        } else {
          p_scale = g_scales + mt0 * (NG16 * 32) + lane;
          p_hi = g_hi + (mt0 + (size_t)(lane >> 3)) * (NG16 * 8) + (lane & 7);
          if (lane < MT)
            cp_cg16(ereg_u + (uint32_t)(((((int)((unsigned)q / NCH)) & 1) * MT + lane) * 16), g_esc + mt0 + lane);
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const int j = 8 * n + g;
          p_v[n] = (j < TG) && (j < nv);
          const int row = p_v[n] ? (s_lst[pb + j] >> XSH) : 0;
          p_x[n] = g_x + (size_t)row * KD + 16 * t;
        }
      }
      const int slot = KI >= 0 ? KI : p_slot;
      const uint32_t wd = wreg_u + (uint32_t)(slot * MT * 512 + lane * 16);
      if (part & 1) {
#pragma unroll
      for (int m = 0; m < MT; ++m) cp_cg16(wd + m * 512, p_code + (m * NCH + c) * 32);
      if (SF == 0) {
        if (may_start && (c & 7) == 0) {
          const int sl = (int)(((unsigned)q >> 3) % (unsigned)SSL);
          const uint32_t sdst = sreg_u + (uint32_t)(sl * MT * 512 + lane * 16);
#pragma unroll
          for (int m = 0; m < MT; ++m) cp_cg16(sdst + m * 512, p_scale + (m * NSG + (c >> 3)) * 32);
        }
      } else if (may_start && ((c & 15) == 0 || q == qs)) {
        const int sl = (int)(((unsigned)q >> 4) % (unsigned)SSL);
        const uint32_t sdst = sreg_u + (uint32_t)(sl * MT * 512 + lane * 16);
#pragma unroll
        for (int m = 0; m < MT; ++m) cp_cg16(sdst + m * 512, p_scale + (m * NG16 + (c >> 4)) * 32);
        if (lane < 8 * MT)
          cp_cg16(hreg_u + (uint32_t)(sl * MT * 128 + lane * 16), p_hi + (c >> 4) * 8);
      }
      }
      if (part & 2) {
      const uint32_t xd = xreg_u + (uint32_t)(slot * NT * XNB + lane * 16);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (p_v[n]) {
          const uint16_t* s = p_x[n] + 64 * c;
          cp_ca16(xd + n * XNB, s);
          cp_ca16(xd + n * XNB + XHS, s + 8);
        }
      }
      }
      if (KI < 0) p_slot = (p_slot + 1 == SD) ? 0 : p_slot + 1;
    }
    cp_commit();
  };

  auto consume = [&](int q, bool even, auto kc) {
    constexpr int KC = decltype(kc)::value;
    const int c = (int)((unsigned)q % NCH);
    if (SF == 1 && even && ((c & 15) == 0 || q == qs)) syncwarp();
    if (even && (KC <= 0) && (c == 0 || q == qs)) {
      begin_block(gblk((int)((unsigned)q / NCH)));
      c_z = (c == 0);
      c_bl = (int)((unsigned)q / NCH);
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.f;
      if (SF == 1) {
        const unsigned char* es = ereg + (((int)((unsigned)q / NCH)) & 1) * MT * 16;
        uint32_t any = 0u;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          const uint4 ev = *reinterpret_cast<const uint4*>(es + m * 16);
          any |= ev.x | ev.y | ev.z | ev.w;
        }
        c_esc = (int)(any >> 31);
        if (c_esc) OKC_COUNT(9);
      }
    }
    const int cslot = KC >= 0 ? KC : c_slot;
    const unsigned char* wp = wreg + cslot * MT * 512 + lane * 16;
    uint4 cw[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) cw[m] = *reinterpret_cast<const uint4*>(wp + m * 512);
    if (V4) {
      if (even && KC <= 0) {
        if ((c & 7) == 0) {
          const unsigned char* sp = sreg + ((int)(((unsigned)q >> 3) % (unsigned)SSL)) * MT * 512 + lane * 16;
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            sv[m] = *reinterpret_cast<const uint4*>(sp + m * 512);
            sv2[m] = make_uint2(sv[m].x, sv[m].y);
          }
        } else if ((c & 7) == 4 || (BAL != 0 && q == qs && (c & 4))) {
#pragma unroll
          for (int m = 0; m < MT; ++m) sv2[m] = make_uint2(sv[m].z, sv[m].w);
        } else if (BAL != 0 && q == qs) {
#pragma unroll
          for (int m = 0; m < MT; ++m) sv2[m] = make_uint2(sv[m].x, sv[m].y);
        }
      }
    } else if (SF == 0) {
      if (even) {
        if ((c & 7) == 0) {
          const unsigned char* sp = sreg + ((int)(((unsigned)q >> 3) % (unsigned)SSL)) * MT * 512 + lane * 16;
#pragma unroll
          for (int m = 0; m < MT; ++m) sv[m] = *reinterpret_cast<const uint4*>(sp + m * 512);
        } else if ((c & 7) == 4 || (BAL != 0 && q == qs && (c & 4))) {
#pragma unroll
          for (int m = 0; m < MT; ++m) { sv[m].x = sv[m].z; sv[m].y = sv[m].w; }
        }
      }
    } else if (even) {
      if ((c & 15) == 0 || q == qs) {
        const int sl = (int)(((unsigned)q >> 4) % (unsigned)SSL);
        const int s0 = (c >> 2) & 3;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          nv5[m] = *reinterpret_cast<const uint4*>(sreg + (sl * MT + m) * 512 + lane * 16);
          hv5[m] = *reinterpret_cast<const uint32_t*>(hreg + (sl * MT + m) * 128 + lane * 4);
          if (s0 == 2) {
            nv5[m].x = nv5[m].z;
            nv5[m].y = nv5[m].w;
            hv5[m] >>= 2;
          }
        }
      }
      if ((c & 3) == 0) {
        const unsigned char* es = ereg + (((int)((unsigned)q / NCH)) & 1) * MT * 16;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          expand5(nv5[m].x, hv5[m], sv[m].x, sv[m].y);
          if (c_esc) patch5(es + m * 16, c, lane, sv[m].x, sv[m].y);
          nv5[m].x = nv5[m].y;
          nv5[m].y = nv5[m].z;
          nv5[m].z = nv5[m].w;
          hv5[m] >>= 1;
        }
      }
    }
    const uint32_t kk = 2u * (uint32_t)(KC >= 0 ? KC : (c & 3));
    const uint32_t selg = kk * 0x0101u + (kk | 8u) * 0x1010u;
    const uint32_t selh = selg + 0x1111u;
    uint32_t sg[MT], sh[MT];
    if (V4) {
      const uint32_t sel4 = kk * 0x1111u + 0x9180u;
#pragma unroll
      for (int m = 0; m < MT; ++m) { sg[m] = prmt(sv2[m].x, sv2[m].y, sel4) * 16u + 0x77007700u; sh[m] = sg[m]; }
    } else {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        sg[m] = prmt(sv[m].x, sv[m].y, selg) * 16u + 0x77007700u;
        sh[m] = prmt(sv[m].x, sv[m].y, selh) * 16u + 0x77007700u;
      }
    }
    uint4 xv[NT][2];
    const unsigned char* xp = xreg + cslot * NT * XNB + lane * 16;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      if (BIG || (8 * n + g < c_nv && 8 * n + g < TG)) {
        xv[n][0] = *reinterpret_cast<const uint4*>(xp + n * XNB);
        xv[n][1] = *reinterpret_cast<const uint4*>(xp + n * XNB + XHS);
      } else {
        xv[n][0] = make_uint4(0u, 0u, 0u, 0u);
        xv[n][1] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t A[MT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint32_t w = (j == 0) ? cw[m].x : (j == 1) ? cw[m].y : (j == 2) ? cw[m].z : cw[m].w;
        const uint32_t o1 = w & 0x81C081C0u;
        const uint32_t o2 = (w << 3) & 0x81C081C0u;
        const uint32_t o3 = ((w >> 3) & 0x01C001C0u) | ((w << 1) & 0x80008000u);
        const uint32_t o4 = ((w << 6) & 0x01C001C0u) | ((w << 2) & 0x80008000u);
        if (V4) {
          uint32_t p1, p2, p3, p4;
          if constexpr (X8) {
            p1 = w & 0x81C081C0u;
            p3 = __funnelshift_l(w, w, 26) & 0x81C081C0u;
            p2 = (w << 4) & 0x81C081C0u;
            p4 = ((w << 6) ^ (w >> 2)) & 0x81C081C0u;
          } else {
            p1 = w & 0x81C081C0u;
            p2 = (w << 3) & 0x81C081C0u;
            uint32_t plo, phi;
            asm("{\n .reg .u64 t;\n mul.wide.u32 t, %2, %3;\n mov.b64 {%0, %1}, t;\n}\n"
                : "=r"(plo), "=r"(phi) : "r"(w & 0x2E002E00u), "r"(mul3));
            asm("lop3.b32 %0, %1, %2, %3, 0xE2;\n" : "=r"(p3) : "r"(plo), "n"(0x84008400u), "r"(phi));
            p4 = ((w & 0x40074007u) * mul4) & 0x81C081C0u;
          }
          A[m][0] = bf2_scale_l(p1, sg[m]);
          A[m][1] = bf2_scale_h(p3, sg[m]);
          A[m][2] = bf2_scale_l(p2, sg[m]);
          A[m][3] = bf2_scale_h(p4, sg[m]);
        } else {
          A[m][0] = bf2_scale(o1, sg[m]);
          A[m][1] = bf2_scale(o3, sh[m]);
          A[m][2] = bf2_scale(o2, sg[m]);
          A[m][3] = bf2_scale(o4, sh[m]);
        }
      }
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (NT == 1 || (BIG && n == 0) || n < c_ntv) {
          const uint4 xb = xv[n][j >> 1];
          const uint32_t b0r = (j & 1) ? xb.z : xb.x;
          const uint32_t b1r = (j & 1) ? xb.w : xb.y;
#pragma unroll
          for (int m = 0; m < MT; ++m) mma16816(acc[m][n], A[m][0], A[m][1], A[m][2], A[m][3], b0r, b1r);
        }
      }
    }
    if (KC < 0) c_slot = (c_slot + 1 == SD) ? 0 : c_slot + 1;
    if (!even && (KC < 0 || KC == 3) && (c == NCH - 1 || q == qe - 1)) {
      if (c_z && c == NCH - 1) {
        epilogue(acc);
      } else if (q != qe - 1) {
        if (ACC0S) {
          float* const d0 = reinterpret_cast<float*>(dreg);
#pragma unroll
          for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
              for (int i = 0; i < 4; ++i) d0[((m * NT + n) * 4 + i) * 32 + lane] = acc[m][n][i];
        } else {
#pragma unroll
          for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
              for (int i = 0; i < 4; ++i) acc0[m][n][i] = acc[m][n][i];
        }
        has0 = 1;
      } else {
        hasl = 1;
        lslot = (c_bl == qs / NCH) ? 0 : 1;
      }
    }
  };

  if (pre) {
    for (int q = qs; q < qs + D - 1; ++q) issue(q, true, IC<-1>(), 1);
    p_slot = 0;
  } else {
    for (int q = qs; q < qs + D - 1; ++q) issue(q, true, IC<-1>());
  }
  if (SF == 0 && BAL != 0 && qs < qe && (qs & 7) != 0) {
    int e, rb, nv, pb;
    task_info<TG>(gblk(qs / NCH), incl_t, texcl, ge, ce, pexcl, e, rb, nv, pb);
    const uint4* const ps =
        g_scales + ((size_t)e * MTILES + (size_t)rb * MT) * (NSG * 32) + lane + ((qs % NCH) >> 3) * 32;
#pragma unroll
    for (int m = 0; m < MT; ++m) sv[m] = ld_v4(ps + m * NSG * 32);
  }
  if (pre) {
    griddep_wait();
    griddep_launch();
    for (int q = qs; q < qs + D - 1; ++q) issue(q, false, IC<-1>(), 2);
  }
  if constexpr (UNR4) {
    for (int q = qs; q < qe; q += 4) {
      issue(q + 2, true, IC<2>());
      cp_wait<2>();
      consume(q, true, IC<0>());
      issue(q + 3, false, IC<3>());
      cp_wait<2>();
      consume(q + 1, false, IC<1>());
      issue(q + 4, true, IC<0>());
      cp_wait<2>();
      consume(q + 2, true, IC<2>());
      issue(q + 5, false, IC<1>());
      cp_wait<2>();
      consume(q + 3, false, IC<3>());
    }
  } else {
    for (int q = qs; q < qe; q += 2) {
      issue(q + D - 1, true, IC<-1>());
      if (V4) cp_wait<(SDC >= 2 ? SDC - 2 : 0)>(); else cp_wait_dyn(D - 1);
      consume(q, true, IC<-1>());
      issue(q + D, false, IC<-1>());
      if (V4) cp_wait<(SDC >= 2 ? SDC - 2 : 0)>(); else cp_wait_dyn(D - 1);
      consume(q + 1, false, IC<-1>());
    }
  }
  cp_wait<0>();

  auto slot0_of = [&](int w2) -> float* {
    return reinterpret_cast<float*>(ACC0S ? rings + W * ring_bytes + w2 * PSLOT : rings + w2 * ring_bytes);
  };
  auto slot1_of = [&](int w2) -> float* {
    return reinterpret_cast<float*>(rings + w2 * ring_bytes + (ACC0S ? 0 : PSLOT));
  };
  if (has0 && !ACC0S) {
    OKC_COUNT(5);
    float* const dst = slot0_of(warp);
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[((m * NT + n) * 4 + i) * 32 + lane] = acc0[m][n][i];
  }
  if (has0 && ACC0S) OKC_COUNT(5);
  if (hasl) {
    OKC_COUNT(6);
    float* const dst = lslot ? slot1_of(warp) : slot0_of(warp);
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[((m * NT + n) * 4 + i) * 32 + lane] = acc[m][n][i];
  }
  const bool fin = BAL < 2 && qs < qe && (qs % NCH) != 0 && (qs / NCH + 1) * NCH <= qe;
  if (fin) begin_block(gblk(qs / NCH));
  bar_sync();
  auto sum_pieces = [&](int bl) {
    const int bs0 = bl * NCH, bs1 = bs0 + NCH;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.f;
    const int ls = CW ? s_w[imin(lane, W)] : SMW ? range_lo_w(imin(lane, W), LU, W, U, lo, smw_a, smw_b)
                                             : range_lo(imin(lane, W), LU, W, U, lo);
    const int le = CW ? s_w[imin(lane + 1, W)] : SMW ? range_lo_w(imin(lane + 1, W), LU, W, U, lo, smw_a, smw_b)
                                                 : range_lo(imin(lane + 1, W), LU, W, U, lo);
    uint32_t touch = ballot(ls < le && ls < bs1 && le > bs0);
    const uint32_t first = ballot(ls / NCH == bl);
    while (touch) {
      const int w2 = __ffs((int)touch) - 1;
      touch &= touch - 1u;
      const float* src = ((first >> w2) & 1u) ? slot0_of(w2) : slot1_of(w2);
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[m][n][i] += src[((m * NT + n) * 4 + i) * 32 + lane];
    }
  };
  if (BAL < 2) {
    if (fin) {
      const int bl = qs / NCH;
      sum_pieces(bl);
      epilogue(acc);
      OKC_COUNT(7);
    }
  } else {
    auto sk_handoff = [&](int bl) -> bool {
      constexpr int PF = MT * NT * 128;
      const int B = b0 + bl, bs0 = bl * NCH;
      const unsigned T2 = (unsigned)NB * (NCH / 2);
      float own[MT][NT][4];
      float* const dst = g_skws + ((size_t)blockIdx.x * 2 + (bl == 0 ? 0 : 1)) * PF + lane;
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            own[m][n][i] = acc[m][n][i];
            dst[((m * NT + n) * 4 + i) * 32] = acc[m][n][i];
          }
      syncwarp();
      int jlo, jhi;
      if (CWS) {
        auto cta_of = [&](int u) -> int {
          const long long mid2 = (psum2(u) + psum2(u + 1)) >> 1;
          return (int)(((long long)G * mid2) / (2LL * cw_tot));
        };
        jlo = cta_of(B * NU);
        jhi = cta_of(B * NU + NU - 1);
      } else {
        const unsigned u0 = (unsigned)B * (NCH / 2);
        jlo = (int)(((u0 + 1) * (unsigned)G - 1) / T2);
        jhi = (int)(((u0 + NCH / 2) * (unsigned)G - 1) / T2);
      }
      const int mine = imin(bs0 + NCH, hi) - imax(bs0, lo);
      int old = 0;
      if (lane == 0) old = atom_add_s32(g_skcnt + jlo, mine);
      syncwarp();
      old = shfl_idx(old, 0);
      OKC_COUNT(10);
      if (old + mine != NCH) return false;
      if (lane == 0) g_skcnt[jlo] = 0;
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.f;
      for (int j = jlo; j <= jhi; ++j) {
        const int q0 = CWS ? U * cta_u(j) : 2 * muldiv(j, T2, G);
        const int q1 = CWS ? U * cta_u(j + 1) : 2 * muldiv(j + 1, T2, G);
        if (q0 == q1) continue;
        if (j == (int)blockIdx.x) {
#pragma unroll
          for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
              for (int i = 0; i < 4; ++i) acc[m][n][i] += own[m][n][i];
        } else {
          const float* const src = g_skws + ((size_t)j * 2 + (q0 / NCH == B ? 0 : 1)) * PF + lane;
#pragma unroll
          for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
              for (int i = 0; i < 4; ++i) acc[m][n][i] += ld_cg_f32(src + ((m * NT + n) * 4 + i) * 32);
        }
      }
      OKC_COUNT(11);
      return true;
    };
#pragma unroll 1
    for (int r = 0; r < 2; ++r) {
      int bl = -1;
      if (qs < qe) {
        const int b = qs / NCH;
        if (r == 0) {
          const int eb = imin(b * NCH + NCH, hi);
          if (eb <= qe && !(qs == b * NCH && eb == b * NCH + NCH)) bl = b;
        } else if (qe == hi && (hi % NCH) != 0 && (qe - 1) / NCH != b) {
          bl = (qe - 1) / NCH;
        }
      }
      if (bl < 0) continue;
      sum_pieces(bl);
      if ((bl * NCH < lo || bl * NCH + NCH > hi) && !sk_handoff(bl)) continue;
      begin_block(b0 + bl);
      epilogue(acc);
      OKC_COUNT(7);
    }
  }
}

#if OKC_PART == 6
__global__ void __launch_bounds__(512) combine31(const CombArgs a) {
  OKC_DYN_SMEM(smem_raw);
  float* const s_coef = reinterpret_cast<float*>(smem_raw);
  int* const s_loc = reinterpret_cast<int*>(smem_raw + 32);
  const int cs = a.cs;
  const int tkn = blockIdx.x / cs, part = blockIdx.x - tkn * cs;
  const int tid = threadIdx.x;
  const int p = tkn * TOPK + tid;
  int loc = 0;
  float tw = 0.f;
  if (tid < TOPK) {
    const int e = a.ids[p] - a.local_start;
    loc = (unsigned)e < (unsigned)NE ? 1 : 0;
    tw = a.tw[p];
    s_loc[tid] = loc;
  }
  bar_sync();
  if (a.pdl) griddep_wait();
  griddep_launch();
  const int col = part * (KD / cs) + tid * 8;
  uint4 v[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    v[s] = make_uint4(0u, 0u, 0u, 0u);
    if (s_loc[s]) v[s] = ld_v4(a.y + (size_t)(tkn * TOPK + s) * KD + col);
  }
  if (tid < TOPK) {
    float cf = 0.f;
    if (loc) cf = tw * rsqrtf_(a.ss[p] * (1.f / KD) + POST_EPS);
    s_coef[tid] = cf;
  }
  bar_sync();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    if (s_loc[s]) {
      const float cf = s_coef[s];
      acc[0] += cf * bf2f_lo(v[s].x); acc[1] += cf * bf2f_hi(v[s].x);
      acc[2] += cf * bf2f_lo(v[s].y); acc[3] += cf * bf2f_hi(v[s].y);
      acc[4] += cf * bf2f_lo(v[s].z); acc[5] += cf * bf2f_hi(v[s].z);
      acc[6] += cf * bf2f_lo(v[s].w); acc[7] += cf * bf2f_hi(v[s].w);
    }
  }
  const float4* nr = reinterpret_cast<const float4*>(a.nw + col);
  const float4 n0 = nr[0], n1 = nr[1];
  uint4 o;
  o.x = f2bf2(acc[0] * n0.x, acc[1] * n0.y);
  o.y = f2bf2(acc[2] * n0.z, acc[3] * n0.w);
  o.z = f2bf2(acc[4] * n1.x, acc[5] * n1.y);
  o.w = f2bf2(acc[6] * n1.z, acc[7] * n1.w);
  *reinterpret_cast<uint4*>(a.out + (size_t)tkn * KD + col) = o;
}
#endif

}

#ifndef OKC_EMU
static cudaError_t okc_ret(cudaError_t e) {
  if (e != cudaSuccess) (void)cudaGetLastError();
  return e;
}

template <typename A>
static int okc_launch_t(void (*fn)(const A), int grid, int block, int smem, void* stream, const A& args_in,
                        int pdl) {
  A args = args_in;
  void* argv[] = {(void*)&args};
  cudaLaunchConfig_t cfg;
  cfg.gridDim = dim3((unsigned)grid, 1, 1);
  cfg.blockDim = dim3((unsigned)block, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = pdl ? attr : nullptr;
  cfg.numAttrs = pdl ? 1u : 0u;
  return (int)okc_ret(cudaLaunchKernelExC(&cfg, (const void*)fn, argv));
}

template <typename A>
static int okc_set_smem(void (*fn)(const A), int smem) {
  return (int)okc_ret(cudaFuncSetAttribute((const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
}

template <typename A>
static int okc_get_attrs(void (*fn)(const A), int* out4) {
  cudaFuncAttributes fa;
  const cudaError_t err = okc_ret(cudaFuncGetAttributes(&fa, (const void*)fn));
  if (err) return (int)err;
  out4[0] = fa.numRegs;
  out4[1] = (int)fa.localSizeBytes;
  out4[2] = fa.maxThreadsPerBlock;
  out4[3] = (int)fa.sharedSizeBytes;
  return 0;
}
#endif

#if OKC_PART == 6
#define OKC_MODE 0
#define OKC_SYM(n) okc_moe_v31a_##n
#else
#define OKC_MODE 1
#define OKC_SYM(n) okc_moe_v31b_##n
#endif

typedef void (*okc31_gemm_t)(const okc31::GemmArgs);


#if OKC_HAS_SF1
#define OKC_SF1_FN(MT_, TG_, W_) okc31::gemm31<OKC_MODE, MT_, TG_, W_, 1, 0>
#else
#define OKC_SF1_FN(MT_, TG_, W_) nullptr
#endif
#define OKC_BAL_FN(MT_, TG_, W_) (bal == 2 ? okc31::gemm31<OKC_MODE, MT_, TG_, W_, 0, 2> : bal == 1 ? okc31::gemm31<OKC_MODE, MT_, TG_, W_, 0, 1> : okc31::gemm31<OKC_MODE, MT_, TG_, W_, 0, 0>)
#define OKC_PICK(MT_, TG_, W_) if (mt == MT_ && tg == TG_) { *maxw = W_; return sf ? OKC_SF1_FN(MT_, TG_, W_) : OKC_BAL_FN(MT_, TG_, W_); }

#define OKC_PICK4B(MT_, TG_, SD_, W_, B_) if (mt == MT_ && tg == TG_ && sf == SD_ && bal == B_) { *maxw = W_; return okc31::gemm31<OKC_MODE, MT_, TG_, W_, 0, B_, SD_>; }
#define OKC_PICK4K(MT_, TG_, SD_, W_, K_, B_) if (mt == MT_ && tg == TG_ && sf == SD_ && bal == K_) { *maxw = W_; return okc31::gemm31<OKC_MODE, MT_, TG_, W_, 0, B_, SD_>; }
static okc31_gemm_t okc31_gemm_fn(int mt, int tg, int sf, int bal, int* maxw) {
  *maxw = 0;
  if (sf >= 4) {
    OKC_PICK4B(4, 16, 4, 8, 7)
    OKC_PICK4B(4, 16, 4, 10, 11)
    return nullptr;
  }
  *maxw = 0;
  return nullptr;
}

extern "C" int OKC_SYM(gemm_setup)(int mt, int tg, int sf, int bal, int smem) {
  int maxw = 0;
  const okc31_gemm_t fn = okc31_gemm_fn(mt, tg, sf, bal, &maxw);
  if (!fn) return -1;
  return okc_set_smem(fn, smem);
}

extern "C" int OKC_SYM(gemm_attrs)(int mt, int tg, int sf, int bal, int* out4) {
  int maxw = 0;
  const okc31_gemm_t fn = okc31_gemm_fn(mt, tg, sf, bal, &maxw);
  if (!fn) return -1;
  return okc_get_attrs(fn, out4);
}

extern "C" int OKC_SYM(gemm_launch)(int mt, int tg, int sf, int bal, const void* codes, const void* scales,
                                    const void* hi, const void* esc, const void* gs, const void* x, void* out,
                                    const void* ids, void* ss, const void* nw, void* skws, void* skcnt, int P,
                                    int local_start, int sd, int ssl, int pdl, int pf, int grid, int warps,
                                    int skcap, int skth, int warm, int smem, void* stream) {
  int maxw = 0;
  const okc31_gemm_t fn = okc31_gemm_fn(mt, tg, sf, bal, &maxw);
  if (!fn) return -1;
  const int nt = (tg + 7) / 8;
  const int xnb = tg < 8 ? tg * 128 : 1024;
  const int pslot = 512 * mt * nt;
  const int acc0s = (mt * nt >= 16 || (sf >= 4 && (mt * nt == 4 || (mt * nt == 8 && tg >= 16 && (bal == 7 || bal == 9 || bal == 11)))))
                    ? pslot : 0;
  const int scale_bytes = sf == 1 ? 640 * mt * ssl + 32 * mt : 512 * mt * ssl;
  const int ring = 512 * mt * sd + scale_bytes + sd * nt * xnb;
  const int head = 4 * ((P + 3) & ~3) + ((P + 15) & ~15) + 128 * warps + 256;
  const int ssl_ok = sf == 1 ? (ssl >= (sd <= 8 ? 1 : 2) && sd <= okc31::NCH) : (ssl * 8 >= sd && (sf < 4 || sd == sf));
  if (sd < 4 || sd > 24 || (sd & 1) || ssl < 1 || ssl > 3 || !ssl_ok || warps < 1 || warps > maxw || grid < 1 ||
      P < 1 || P > okc31::PMAX || pf < 0 || (acc0s ? pslot : 2 * pslot) > ring ||
      head + warps * (ring + acc0s) > smem || (sf == 1 && (!scales || !hi || !esc)) ||
      ((bal == 2 || bal == 8) && (!skws || !skcnt || grid > skcap || mt * nt * 128 > 2048 || skth < 0)) ||
      grid > ((bal == 2 || bal == 8) ? 448 : 4096))
    return -2;
  okc31::GemmArgs a;
  a.codes = (const uint4*)codes;
  a.scales = (const uint4*)scales;
  a.hi = (const uint4*)hi;
  a.esc = (const uint4*)esc;
  a.gs = (const float*)gs;
  a.x = (const uint16_t*)x;
  a.out = (uint16_t*)out;
  a.ids = (const int*)ids;
  a.ss = (float*)ss;
  a.nw = (const float*)nw;
  a.P = P;
  a.local_start = local_start;
  a.sd = sd;
  a.ssl = ssl;
  a.pdl = pdl;
  a.pf = pf;
  a.skws = (float*)skws;
  a.skcnt = (int*)skcnt;
  a.skth = skth;
  a.warm = warm;
  a.mul3 = 0x20000004u;
  a.mul4 = 66u;
  return okc_launch_t(fn, grid, warps * 32, smem, stream, a, pdl);
}

#if OKC_PART == 6
extern "C" int OKC_SYM(combine_launch)(const void* ids, const void* tw, const void* ss, const void* y,
                                       const void* nw, void* out, int m, int local_start, int cs, int pdl,
                                       void* stream) {
  if (m < 1 || !(cs == 1 || cs == 2 || cs == 4 || cs == 8) || okc31::KD / cs / 8 < okc31::TOPK) return -2;
  okc31::CombArgs a;
  a.ids = (const int*)ids;
  a.tw = (const float*)tw;
  a.ss = (const float*)ss;
  a.y = (const uint16_t*)y;
  a.nw = (const float*)nw;
  a.out = (uint16_t*)out;
  a.local_start = local_start;
  a.pdl = pdl;
  a.cs = cs;
  return okc_launch_t(okc31::combine31, m * cs, okc31::KD / cs / 8, 64, stream, a, pdl);
}
#endif
"""


def _cmx(b, h, *ops):
	import hashlib as _hl
	s = "".join(b[o[0]:o[1]] if isinstance(o, tuple) else o for o in ops)
	if _hl.sha256(s.encode()).hexdigest() != h:
		raise RuntimeError("_cmx: composed CUDA source differs from the original (sha256)")
	return s


CM7_CUDA_SRC = _cmx(CM9_CUDA_SRC, 'd92a5b3c2d5d410a5b47fbba798dfd4d31a6b911060efe31a176e8b4849d66b9', (0, 7753), (9267, 11809), (13646, 14618), '  constexpr int BAL = BALP >= 3 ? BALP - 3 : BALP;\n', (14893, 14983), (15052, 15514), (15553, 15585), 'MT * NT == 4) || MT * NT >= 16;\n', (15644, 15977), '  constexpr int U = BAL ? (UNR4 ? 4 : 2) : 8;\n', (16032, 17870), '  route_cta', (17889, 18452), '  if (sk) {\n', (20124, 20345), (20501, 20709), (20795, 20827), '  const int qs =', (21521, 21554), 'const int qe =', (21617, 21652), (21656, 21726), '    task_info<TG>(b0 + qs / NCH', (21758, 24032), '    c_ntv = (nv + 7) >> 3;\n', (24110, 26815), '        task_info<TG>(b0 + (int)((unsigned)q / NCH', (26866, 29386), '      begin_block(b0 + ', (29409, 29434), ';\n', (29437, 33186), '      if', (33202, 33239), ' {\n', (33243, 35152), '        if (NT == 1 || n < c_ntv) {\n', (35207, 36630), '    task_info<TG>(b0 + qs / NCH', (36662, 38880), '  if (fin) begin_block(b0 + qs / NCH);\n', (38920, 39184), '    const int ls =', (39335, 39373), ', le =', (39538, 40819), (41124, 41181), 'const int', (41182, 41237), 'const int', (41238, 41293), (41301, 41809), '        const int q0 =', (41852, 41898), (41923, 47328), (47502, 47612), '    OKC_PICK4B(4, 8, 4, 16, 3)\n    OKC_PICK4B(4, 8, 4, 16, 4)\n    OKC_PICK4B(2, 8, 4, 16, 4)\n', (47676, 48968), 'mt * nt == 4)) ? pslot : 0;\n', (49087, 49711), '      (bal == 2', (49740, 49832), 'bal == 2 ? 448 : 4096))\n', (49870, 51208))


CM7_SPECS = {
	'cuda7': {'x8': True, 'lib': 'lib7', 'key': 'cm7', 'parts': (13, 14), 'tag': 'moe7', 'sym': 'okc7', 'pre': 'v7', 'src': 'CM7_CUDA_SRC', 'compiled': {(4, 8, 4): 16, (2, 8, 4): 16},
	'bals': {(4, 8, 4): (3, 4), (2, 8, 4): (4,)},
	'swept': {1: (((4, 8, 12, 4), (2, 8, 12, 4), 0, 4, 1, 4, 0, 1), ((4, 8, 12, 4), (2, 8, 12, 4), 0, 8, 1, 4, 0, 1), ((4, 8, 12, 4), (2, 8, 12, 4), 0, 2, 1, 4, 0, 1)), 8: (((2, 8, 16, 4), (2, 8, 16, 4), 4, 4, 1, 4, 0, 1), ((2, 8, 16, 4), (4, 8, 12, 4), 4, 2, 1, 4, 0, 1), ((2, 8, 16, 4), (4, 8, 12, 4), 8, 2, 1, 4, 0, 1)), 16: (((4, 8, 12, 4), (4, 8, 12, 4), 4, 2, 1, 4, 0, 1), ((4, 8, 12, 4), (2, 8, 16, 4), 4, 4, 1, 4, 0, 1), ((4, 8, 12, 4), (4, 8, 12, 4), 4, 1, 1, 4, 0, 1)), 32: (((4, 8, 12, 4), (4, 8, 12, 4), 4, 2, 1, 3, 0, 1), ((4, 8, 12, 4), (4, 8, 12, 4), 4, 2, 1, 4, 0, 1), ((4, 8, 12, 4), (4, 8, 12, 4), 0, 2, 1, 3, 0, 1))}},
}


CM7_SPECS['cuda9'] = {'x8': True, 'big': True, 'lib': 'lib9', 'key': 'cm9', 'parts': (17, 18), 'tag': 'moe9', 'sym': 'okc9', 'pre': 'v9', 'src': 'CM9_CUDA_SRC', 'compiled': {(4, 16, 4): 10}, 'bals': {(4, 16, 4): (7, 11)}, 'swept': {128: (((4, 16, 10, 4), (4, 16, 10, 4), 4, 2, 1, 11, 100, 0), ((4, 16, 8, 4), (4, 16, 8, 4), 4, 2, 1, 7, 0, 0)), 256: (((4, 16, 8, 4), (4, 16, 8, 4), 8, 4, 1, 7, 0, 0), ((4, 16, 8, 4), (4, 16, 8, 4), 8, 2, 1, 7, 0, 0), ((4, 16, 8, 4), (4, 16, 8, 4), 4, 2, 1, 7, 0, 0))}, 'lazy': True}


_L11_L = r'''  constexpr bool LEAN3 = (OKC_LEAN11 && BALP == 11) && UNR4 && BIG && RR && BAL == 0 && SF == 0 && SDC == 4;
  if constexpr (LEAN3) {
    // BET3 LEAN11 v3: v2 + one merged q + 4 / q + 5 issue block per step (_r14/BET3/lean/lean3.py).
    using u64 = unsigned long long;
    const int lc0 = (int)((unsigned)qs % NCH);
    u64 lc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) lc[m] = (u64)(p_code + (m * NCH + lc0) * 32);
    u64 ls = (u64)p_scale;
    u64 lx[NT];
    int lv[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      lx[n] = (u64)(p_x[n] + 64 * lc0);
      lv[n] = p_v[n];
    }
    const uint32_t lwb = wreg_u + (uint32_t)(lane * 16);
    const uint32_t lxb = xreg_u + (uint32_t)(lane * 16);
    auto lcod = [&](auto kk, auto ss) {
      constexpr int K = decltype(kk)::value, SL = decltype(ss)::value;
#pragma unroll
      for (int m = 0; m < MT; ++m) cp_cg16(lwb + (uint32_t)((SL * MT + m) * 512), (const void*)(lc[m] + (u64)(K * 512)));
    };
    auto lxin = [&](auto kk, auto ss) {
      constexpr int K = decltype(kk)::value, SL = decltype(ss)::value;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (lv[n]) {
          cp_ca16(lxb + (uint32_t)((SL * NT + n) * XNB), (const void*)(lx[n] + (u64)(K * 128)));
          cp_ca16(lxb + (uint32_t)((SL * NT + n) * XNB + XHS), (const void*)(lx[n] + (u64)(K * 128 + 16)));
        }
      }
    };
    for (int q = qs; q < qe; q += 4) {
      const int q4 = q + 4;
      lcod(IC<2>(), IC<2>());
      lxin(IC<2>(), IC<2>());
      cp_commit();
      cp_wait<2>();
      consume(q, true, IC<0>());
      lcod(IC<3>(), IC<3>());
      lxin(IC<3>(), IC<3>());
      cp_commit();
      cp_wait<2>();
      consume(q + 1, false, IC<1>());
      if (q4 < qe) {
        const int c4 = (int)((unsigned)q4 % NCH);
        if ((c4 & 7) == 0) {
          if (c4 == 0) {
            int e, rb, nv, pb;
            task_info<TG>(gblk((int)((unsigned)q4 / NCH)), incl_t, texcl, ge, ce, pexcl, e, rb, nv, pb);
            const size_t mt0 = (size_t)e * MTILES + (size_t)rb * MT;
            const uint4* const pc = g_codes + mt0 * (NCH * 32) + lane;
#pragma unroll
            for (int m = 0; m < MT; ++m) lc[m] = (u64)(pc + m * NCH * 32) - 4u * 512u;
            ls = (u64)(g_scales + mt0 * (NSG * 32) + lane);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
              const int j = 8 * n + g;
              lv[n] = (j < TG) && (j < nv);
              const int row = lv[n] ? (s_lst[pb + j] >> XSH) : 0;
              lx[n] = (u64)(g_x + (size_t)row * KD + 16 * t) - 4u * 128u;
            }
          }
          const uint32_t sdst = sreg_u + (uint32_t)((int)(((unsigned)q4 >> 3) % (unsigned)SSL) * MT * 512 + lane * 16);
          const u64 sp = ls + (u64)((c4 >> 3) * 512);
#pragma unroll
          for (int m = 0; m < MT; ++m) cp_cg16(sdst + m * 512, (const void*)(sp + (u64)(m * NSG * 512)));
        }
        lcod(IC<4>(), IC<0>());
        lxin(IC<4>(), IC<0>());
        cp_commit();
        lcod(IC<5>(), IC<1>());
        lxin(IC<5>(), IC<1>());
        cp_commit();
      } else {
        cp_commit();
        cp_commit();
      }
      cp_wait<3>();
      consume(q + 2, true, IC<2>());
      cp_wait<2>();
      consume(q + 3, false, IC<3>());
#pragma unroll
      for (int m = 0; m < MT; ++m) lc[m] += 4u * 512u;
#pragma unroll
      for (int n = 0; n < NT; ++n) lx[n] += 4u * 128u;
    }
  } else if constexpr (UNR4) {
'''


def _l11(s):
	if s.count('  if constexpr (UNR4) {\n') != 1:
		raise RuntimeError('LEAN11: CM9 anchor drift')
	return '#ifndef OKC_LEAN11\n#define OKC_LEAN11 1\n#endif\n' + s.replace('  if constexpr (UNR4) {\n', _L11_L)


CM9_CUDA_SRC = _l11(CM9_CUDA_SRC)


QXR_TMIN = 96


QXR_C9 = ((4, 16, 10, 4), (4, 16, 10, 4), 4, 2, 1, 11, 100, 0)


def _cmv_renames(spec) -> str:
	pre = spec["pre"]
	pairs = [("okc31", spec["sym"])] + [(f"okc_moe_v31{h}_{f}", f"okc_moe_{pre}{h}_{f}")
		for h in "ab" for f in ("gemm_setup", "gemm_attrs", "gemm_launch", "combine_launch")]
	return "".join(f"#define {a} {b}\n" for a, b in pairs)


class _CmVLib(_Cm5Lib):

	def __init__(self, path_a: str, path_b: str, pre: str, x8: bool = False, big: bool = False):
		self.x8 = bool(x8)
		self.big = bool(big)
		self.dll = (ctypes.CDLL(path_a), ctypes.CDLL(path_b))
		v, i = ctypes.c_void_p, ctypes.c_int
		self._combine = self._fn(0, f"okc_moe_{pre}a_combine_launch", [v, v, v, v, v, v, i, i, i, i, v])
		gemm_args = [i, i, i, i] + [v] * 12 + [i] * 12 + [v]
		self._gemm = (self._fn(0, f"okc_moe_{pre}a_gemm_launch", gemm_args),
			self._fn(1, f"okc_moe_{pre}b_gemm_launch", gemm_args))
		self._setup = (self._fn(0, f"okc_moe_{pre}a_gemm_setup", [i] * 5),
			self._fn(1, f"okc_moe_{pre}b_gemm_setup", [i] * 5))
		attr_args = [i, i, i, i, ctypes.POINTER(ctypes.c_int)]
		self._attrs = (self._fn(0, f"okc_moe_{pre}a_gemm_attrs", attr_args),
			self._fn(1, f"okc_moe_{pre}b_gemm_attrs", attr_args))


def _cmv_load(state, fam: str):
	spec = CM7_SPECS[fam]
	lk, key = spec["lib"], spec["key"]
	lib = _CM_RUNTIME.get(lk)
	if lib is not None or state.get(f"{key}_failed"):
		return lib
	builder = state.get("cm_builder")
	pa, pb = spec["parts"]
	if builder is None or pa not in builder.parts:
		return None
	if not (pa in builder.res and pb in builder.res):
		state[f"{key}_failed"] = True
		state[f"{key}_why"] = _cm_parts_report(builder, (pa, pb), fam)
		return None
	try:
		lib = _CmVLib(builder.res[pa], builder.res[pb], spec["pre"], spec.get("x8", False), spec.get("big", False))
		facts, attrs = [], {}
		if spec.get("lazy"):
			facts.append("lazy")
		for mode in (() if spec.get("lazy") else (0, 1)):
			for (mt, tg, sd), bl in spec["bals"].items():
				for bal in bl:
					lib.setup(mode, mt, tg, sd, CM_SMEM_MAX, bal)
					regs, local, _, _ = lib.attrs(mode, mt, tg, sd, bal)
					attrs[(mode, mt, tg, sd, bal)] = (int(regs), int(local))
					facts.append(f"m{mode}:{mt}x{tg}d{sd}{f'b{bal}' if bal else ''} r{regs}"
						+ (f" spill{local}B" if local else ""))
		_CM_RUNTIME[lk] = lib
		_CM_RUNTIME[lk + "_attrs"] = attrs
		_CM_RUNTIME[lk + "_facts"] = " ".join(facts)
		_CM_RUNTIME[lk + "_secs"] = secs = " ".join(f"p{p}={builder.secs[p]:.0f}s" for p in (pa, pb))
		print(f"[moe] {fam} built ({secs}) " + " ".join(facts), flush=True)
	except Exception as e:
		state[f"{key}_failed"] = True
		state[f"{key}_why"] = f"load {type(e).__name__}: {_err_text(e)[:160]}"
		print(f"[moe] {fam} load failed {type(e).__name__}: {_err_text(e)}", flush=True)
		return None
	return lib


def _cmv_setup(state, weights, fam: str):
	spec = CM7_SPECS[fam]
	if _CM_RUNTIME.get(spec["lib"]) is None and spec["parts"][0] not in getattr(state.get("cm_builder"), "parts", ()):
		raise ValueError(f"no {fam} build was started (unsupported weights or the build failed to start)")
	bank = state.get("cm3_bank")
	if bank is None:
		raise ValueError(f"no cuda3 bank ({fam} runs on it)")
	if bank["enc"] != 0:
		raise ValueError(f"these weights need the wide scale decode, which {fam} is not built for")
	if "skws" not in bank:
		sms, dev = int(bank["sms"]), bank["nw"].device
		bank["skws"] = torch.zeros((2, sms, 2, 2048), dtype=torch.float32, device=dev)
		bank["skcnt"] = torch.zeros((2, sms), dtype=torch.int32, device=dev)
	if "c13p" not in bank:
		bank["c13p"], bank["c2p"] = _cm5_p2_codes(bank["c13"]), _cm5_p2_codes(bank["c2"])
	if spec.get("x8") and "c13x" not in bank and not state.get("x8_failed"):
		try:
			tx = time.perf_counter()
			bank["c13x"], bank["c2x"] = _x8_codes(bank["c13p"]), _x8_codes(bank["c2p"])
			print(f"[moe] X8 codes ({time.perf_counter() - tx:.1f}s)", flush=True)
		except Exception as e:
			bank.pop("c13x", None)
			bank.pop("c2x", None)
			state["x8_failed"] = True
			print(f"[moe] X8 codes failed {type(e).__name__}: {_err_text(e)} (cuda7 MT >= {X8_MT} plans off)",
				flush=True)
	state[f"{spec['key']}_bank"] = bank


def _cmv_cfg_ok(cfg, spec, bal: int = 0) -> bool:
	if not (isinstance(cfg, tuple) and len(cfg) == 4):
		return False
	mt, tg, w, sd = cfg
	maxw = spec["compiled"].get((mt, tg, sd))
	if maxw is None or not (1 <= w <= maxw and sd % 2 == 0 and 4 <= sd <= 24):
		return False
	pslot = 512 * mt * _cm_ceil_div(tg, 8)
	return (pslot if _cm5_acc0s(cfg, CM5_SF, bal, spec.get("big", False)) else 2 * pslot) <= _cm5_ring(cfg, CM5_SF)


def _cmv_plan_ok(cfg, pairs: int, fam: str) -> bool:
	spec = CM7_SPECS[fam]
	if not (isinstance(cfg, tuple) and len(cfg) == 8):
		return False
	g1, g2, pf, cs, pdl, bal, skth, warm = cfg
	return (1 <= pairs <= CM3_PMAX and cs in (1, 2, 4, 8) and 0 <= pf <= 64 and pdl in (0, 1) and warm in (0, 1)
		and bal in (0, 1, 3, 4, 5, 7, 9, 11) and (skth == 0 or (bal == 11 and 0 < skth <= 1000))
		and all(isinstance(g, tuple) and len(g) == 4 and bal in spec["bals"].get((g[0], g[1], g[3]), ())
		for g in (g1, g2))
		and (bal == 11 or all(g[2] <= 8 for g in (g1, g2) if (g[0], g[1], g[3]) == (4, 16, 4)))
		and all(_cmv_cfg_ok(g, spec, bal) and _cm5_smem(g, pairs, CM5_SF, bal, spec.get("big", False)) <= CM_SMEM_MAX
		for g in (g1, g2)))


def _cmv_name(cfg) -> str:
	return _cm5_name(cfg[:7]) + ("/w" if cfg[7] else "")


def _cmv_configs(state, tokens: int, fam: str):
	spec = CM7_SPECS[fam]
	lk = spec["lib"]
	if state.get(f"{spec['key']}_bank") is None or tokens not in spec["swept"] or _CM_RUNTIME.get(lk) is None:
		return []
	attrs = _CM_RUNTIME.get(lk + "_attrs", {})
	pairs = TOP_K * tokens
	x8_off = spec.get("x8") and state[f"{spec['key']}_bank"].get("c13x") is None
	return [c for c in spec["swept"][tokens] if _cmv_plan_ok(c, pairs, fam)
		and not (x8_off and max(c[0][0], c[1][0]) >= X8_MT)
		and (spec.get("lazy") or not any(attrs.get((mode, g[0], g[1], g[3], c[5]), (0, 1))[1]
		for mode, g in ((0, c[0]), (1, c[1]))))]


def _cmv_lazy_setup(lib, spec, gs, bal: int):
	lk = spec["lib"]
	attrs = _CM_RUNTIME.setdefault(lk + "_attrs", {})
	for mode, g in gs:
		k = (mode, g[0], g[1], g[3], bal)
		if k not in attrs:
			lib.setup(mode, g[0], g[1], g[3], CM_SMEM_MAX, bal)
			regs, local, _, _ = lib.attrs(mode, g[0], g[1], g[3], bal)
			attrs[k] = (int(regs), int(local))
			_CM_RUNTIME[lk + "_facts"] = (_CM_RUNTIME.get(lk + "_facts", "") + f" m{mode}:{g[0]}x{g[1]}d{g[3]}b{bal} r{regs}"
				+ (f" spill{local}B" if local else "")).strip()
		if attrs[k][1]:
			raise RuntimeError(f"{spec['tag']} m{mode} {g} bal{bal} spills {attrs[k][1]} B")


def _cmv_compute(state, x, topk_weights, p, cfg, fam: str):
	(local_ids,) = p
	g1, g2, pf, cs, pdl, bal, skth, warm = cfg
	spec = CM7_SPECS[fam]
	bank = state[f"{spec['key']}_bank"]
	lib = _CM_RUNTIME[spec["lib"]]
	if spec.get("lazy"):
		_cmv_lazy_setup(lib, spec, ((0, g1), (1, g2)), bal)
	tokens = local_ids.shape[0]
	pairs = TOP_K * tokens
	if x.dtype != torch.bfloat16 or tuple(x.shape) != (tokens, CM_DIM):
		raise ValueError(f"{fam} moe: x must be BF16 [T, 4096]")
	if not x.is_contiguous() or x.data_ptr() % 16:
		x = x.contiguous().clone()
	tw = topk_weights.to(torch.float32).contiguous()
	dev = x.device
	ss = torch.empty(pairs, dtype=torch.float32, device=dev)
	inter = torch.empty((pairs, CM_DIM), dtype=torch.bfloat16, device=dev)
	y = torch.empty((pairs, CM_DIM), dtype=torch.bfloat16, device=dev)
	out = torch.empty((tokens, CM_DIM), dtype=torch.bfloat16, device=dev)
	lib.gemm(0, g1, CM5_SF, bank, x, inter, local_ids, ss, pairs, int(PDL_CFG.get("moe0", 0) and PDL_CFG["mode"] > 0), 0, bal, skth)
	lib.gemm(1, g2, CM5_SF, bank, inter, y, local_ids, ss, pairs, pdl, pf, bal, skth, warm)
	lib.combine(local_ids, tw, ss, y, bank["nw"], out, tokens, 0, cs, pdl)
	return out


def _cmv_family(fam: str) -> dict:
	return {"setup": lambda state, weights: _cmv_setup(state, weights, fam),
		"configs": lambda state, tokens: _cmv_configs(state, tokens, fam),
		"prep": _cm3_prep,
		"compute": lambda state, x, topk_weights, p, cfg: _cmv_compute(state, x, topk_weights, p, cfg, fam),
		"name": _cmv_name}


MOE_FAMILIES = {
	"marlin": {"setup": None, "configs": _marlin_configs, "prep": _marlin_prep, "compute": _marlin_compute,
	"name": _marlin_name},
	"cuda3": {"setup": _cm3_setup, "configs": _cm3_configs, "prep": _cm3_prep, "compute": _cm3_compute,
	"name": _cm3_name},
}


for _fam in CM7_SPECS:
	MOE_FAMILIES[_fam] = _cmv_family(_fam)


class _LibU1:

	def __init__(self, path: str, sms: int):
		self.dll = ctypes.CDLL(path)
		self.sms = int(sms)
		if not 72 <= self.sms <= 512:
			raise RuntimeError(f"U1 needs 72..512 SMs, have {self.sms}")


def _u1_load(state):
	lib = _CM_RUNTIME.get("libu1")
	if lib is not None or state.get("cmu1_failed"):
		return lib
	builder = state.get("cm_builder")
	if builder is None or U1_PART not in builder.parts:
		return None
	if U1_PART not in builder.res:
		state["cmu1_failed"] = True
		state["cmu1_why"] = _cm_parts_report(builder, (U1_PART,), "u1")
		return None
	try:
		dev = torch.device("cuda")
		lib = _LibU1(builder.res[U1_PART], torch.cuda.get_device_properties(dev).multi_processor_count)
		_CM_RUNTIME["libu1"] = lib
		print(f"[moe] u1 lib built (p{U1_PART}={builder.secs.get(U1_PART, 0):.0f}s): u1x_unp only, U1 retired",
			flush=True)
	except Exception as e:
		state["cmu1_failed"] = True
		state["cmu1_why"] = f"load {type(e).__name__}: {_err_text(e)[:160]}"
		print(f"[moe] u1 load failed {type(e).__name__}: {_err_text(e)}", flush=True)
		return None
	return lib


U1_PRE = 2


_U1PJ = {"cu": None, "legal": 0, "fall": 0}


class _U1pjKP(ctypes.Structure):
	_fields_ = [("func", ctypes.c_void_p), ("gx", ctypes.c_uint), ("gy", ctypes.c_uint), ("gz", ctypes.c_uint),
		("bx", ctypes.c_uint), ("by", ctypes.c_uint), ("bz", ctypes.c_uint), ("smem", ctypes.c_uint),
		("kp", ctypes.c_void_p), ("extra", ctypes.c_void_p), ("kern", ctypes.c_void_p), ("ctx", ctypes.c_void_p)]


class _U1pjED(ctypes.Structure):
	_fields_ = [("fp", ctypes.c_ubyte), ("tp", ctypes.c_ubyte), ("ty", ctypes.c_ubyte), ("res", ctypes.c_ubyte * 5)]


def _u1pj_cu():
	if _U1PJ["cu"] is None:
		cu = ctypes.CDLL("libcuda.so.1")
		vp, sz, P = ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER
		cu.cuGraphGetNodes.argtypes = [vp, vp, P(sz)]
		cu.cuGraphNodeGetType.argtypes = [vp, P(ctypes.c_int)]
		cu.cuGraphKernelNodeGetParams_v2.argtypes = [vp, vp]
		cu.cuGraphGetEdges_v2.argtypes = [vp, vp, vp, vp, P(sz)]
		for fn in ("cuFuncGetParamInfo", "cuKernelGetParamInfo"):
			if hasattr(cu, fn):
				getattr(cu, fn).argtypes = [vp, sz, P(sz), P(sz)]
		if hasattr(cu, "cuStreamGetCaptureInfo_v3"):
			cu.cuStreamGetCaptureInfo_v3.argtypes = [vp, P(ctypes.c_int), P(ctypes.c_uint64), P(vp), P(vp), P(vp), P(sz)]
		else:
			cu.cuStreamGetCaptureInfo_v2.argtypes = [vp, P(ctypes.c_int), P(ctypes.c_uint64), P(vp), P(vp), P(sz)]
		cu.cuGraphAddEmptyNode.argtypes = [P(vp), vp, vp, sz]
		if hasattr(cu, "cuStreamUpdateCaptureDependencies_v2"):
			cu.cuStreamUpdateCaptureDependencies_v2.argtypes = [vp, vp, vp, sz, ctypes.c_uint]
		else:
			cu.cuStreamUpdateCaptureDependencies.argtypes = [vp, vp, sz, ctypes.c_uint]
		_U1PJ["cu"] = cu
	return _U1PJ["cu"]


def _u1pj_tip(cu, stream):
	st, cid, g, deps, n = ctypes.c_int(0), ctypes.c_uint64(0), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_size_t(0)
	if hasattr(cu, "cuStreamGetCaptureInfo_v3"):
		rc = cu.cuStreamGetCaptureInfo_v3(ctypes.c_void_p(stream), ctypes.byref(st), ctypes.byref(cid), ctypes.byref(g),
			ctypes.byref(deps), ctypes.byref(ctypes.c_void_p()), ctypes.byref(n))
	else:
		rc = cu.cuStreamGetCaptureInfo_v2(ctypes.c_void_p(stream), ctypes.byref(st), ctypes.byref(cid), ctypes.byref(g),
			ctypes.byref(deps), ctypes.byref(n))
	if rc != 0 or st.value != 1:
		raise RuntimeError(f"capture info rc {rc} status {st.value}")
	arr = ctypes.cast(deps, ctypes.POINTER(ctypes.c_void_p))
	return g.value, [arr[i] for i in range(n.value)]


def _u1pj_args(cu, node):
	ty = ctypes.c_int(-1)
	cu.cuGraphNodeGetType(ctypes.c_void_p(node), ctypes.byref(ty))
	if ty.value != 0:
		return ty.value, None
	kp = _U1pjKP()
	if cu.cuGraphKernelNodeGetParams_v2(ctypes.c_void_p(node), ctypes.byref(kp)) != 0:
		return 0, None
	info, h = None, None
	if kp.func and hasattr(cu, "cuFuncGetParamInfo"):
		info, h = cu.cuFuncGetParamInfo, kp.func
	elif kp.kern and hasattr(cu, "cuKernelGetParamInfo"):
		info, h = cu.cuKernelGetParamInfo, kp.kern
	if kp.kp and info is not None:
		lay = []
		for j in range(1024):
			off, size = ctypes.c_size_t(0), ctypes.c_size_t(0)
			if info(ctypes.c_void_p(h), j, ctypes.byref(off), ctypes.byref(size)) != 0:
				break
			lay.append(size.value)
		if not lay:
			return 0, None
		pp = ctypes.cast(ctypes.c_void_p(kp.kp), ctypes.POINTER(ctypes.c_void_p))
		return 0, [ctypes.string_at(pp[j], s) if s else b"" for j, s in enumerate(lay)]
	if kp.extra:
		ex = ctypes.cast(ctypes.c_void_p(kp.extra), ctypes.POINTER(ctypes.c_void_p))
		buf, bsz, i = None, None, 0
		while i < 16 and ex[i]:
			if ex[i] == 1:
				buf = ex[i + 1]
			elif ex[i] == 2:
				bsz = ctypes.cast(ctypes.c_void_p(ex[i + 1]), ctypes.POINTER(ctypes.c_size_t))[0]
			i += 2
		if buf and bsz:
			return 0, [ctypes.string_at(buf, bsz)]
	return 0, None


def _u1pj_names(blobs, ranges):
	for b in blobs:
		for o in range(0, len(b) - 7, 4):
			w = int.from_bytes(b[o:o + 8], "little")
			if any(lo <= w < hi for lo, hi in ranges):
				return True
	return False


def _u1pj_legal(cu, g, deps, ranges):
	n = ctypes.c_size_t(0)
	if cu.cuGraphGetNodes(ctypes.c_void_p(g), None, ctypes.byref(n)) != 0:
		return False
	arr = (ctypes.c_void_p * max(1, n.value))()
	if cu.cuGraphGetNodes(ctypes.c_void_p(g), arr, ctypes.byref(n)) != 0:
		return False
	nodes = [arr[i] for i in range(n.value)]
	ne = ctypes.c_size_t(0)
	if cu.cuGraphGetEdges_v2(ctypes.c_void_p(g), None, None, None, ctypes.byref(ne)) != 0:
		return False
	edges = []
	if ne.value:
		fr, to, ed = (ctypes.c_void_p * ne.value)(), (ctypes.c_void_p * ne.value)(), (_U1pjED * ne.value)()
		if cu.cuGraphGetEdges_v2(ctypes.c_void_p(g), fr, to, ed, ctypes.byref(ne)) != 0:
			return False
		edges = [(fr[j], to[j], int(ed[j].ty), int(ed[j].fp)) for j in range(ne.value)]
	anc, todo = set(deps), list(deps)
	while todo:
		x = todo.pop()
		for f, t, _, _ in edges:
			if t == x and f not in anc:
				anc.add(f)
				todo.append(f)
	dset = set(deps)
	for x in nodes:
		ty, blobs = _u1pj_args(cu, x)
		if ty in (5, 6, 7, 10, 11):
			continue
		if ty == 0 and blobs is not None and not _u1pj_names(blobs, ranges):
			continue
		if ty != 0 and x in dset:
			continue
		if not any(f == x and e == 0 and p == 0 and t in anc for f, t, e, p in edges):
			return False
	return True


def _u1_pre(ids, tw, lsp):
	if U1_PRE <= 0 or not torch.cuda.is_current_stream_capturing():
		return 0
	try:
		cu = _u1pj_cu()
		stream = torch.cuda.current_stream(ids.device).cuda_stream
		g, deps = _u1pj_tip(cu, stream)
		ranges = []
		for t in (ids, tw) + ((lsp,) if lsp is not None else ()):
			s = t.untyped_storage()
			ranges.append((s.data_ptr(), s.data_ptr() + s.nbytes()))
		new, sw = [], 0
		for d in deps:
			ty, blobs = _u1pj_args(cu, d)
			if ty == 0 and (blobs is None or _u1pj_names(blobs, ranges)):
				e = ctypes.c_void_p()
				if cu.cuGraphAddEmptyNode(ctypes.byref(e), ctypes.c_void_p(g), (ctypes.c_void_p * 1)(d), 1) != 0:
					raise RuntimeError("cuGraphAddEmptyNode failed")
				new.append(e.value)
				sw += 1
			else:
				new.append(d)
		if sw:
			arr = (ctypes.c_void_p * len(new))(*new)
			if hasattr(cu, "cuStreamUpdateCaptureDependencies_v2"):
				rc = cu.cuStreamUpdateCaptureDependencies_v2(ctypes.c_void_p(stream), arr, None, len(new), 1)
			else:
				rc = cu.cuStreamUpdateCaptureDependencies(ctypes.c_void_p(stream), arr, len(new), 1)
			if rc != 0:
				raise RuntimeError(f"cuStreamUpdateCaptureDependencies rc {rc}")
		ok = _u1pj_legal(cu, g, new, ranges)
		why = f"{len(deps)} deps, {sw} joined, {'LEGAL' if ok else 'not legal'}"
	except Exception as e:
		ok, why = False, f"{type(e).__name__}: {str(e)[:120]}"
	k = "legal" if ok else "fall"
	if not _U1PJ[k]:
		print(f"[u1] pre-wait join: {why} -> pre {int(U1_PRE) if ok else 0}", flush=True)
	_U1PJ[k] += 1
	return int(U1_PRE) if ok else 0


PLK_ENG_ON = True


PLK_ENG_ID = 54


PLK_ENG_TOKENS = (128, 256,)


PLK_ENG_PDL = 1


PLK_ROWS_MAX = 5120


PLK_X7INV = [2112, 4224, 256, 34635776, 138412032, 276824064, 16777216, 2147484176, 33554432, 2162688, 134217728, 536870912, 512, 33, 2048, 8192, 2, 536870916, 1073741832, 1057, 131072, 270336, 540672, 69271552, 1073741824, 528, 1, 4096, 16384, 34603008, 65536, 268435456]


_PLK = {"builder": None, "lib": None, "why": None, "info": None}


def _plk_pack(C, S, kind, x8t, wlut):
	dev = C.device
	nt = C.shape[0] // 64
	t = torch.arange(nt, device=dev).view(nt, 1, 1)
	wq = torch.arange(4, device=dev).view(1, 4, 1)
	ln = torch.arange(32, device=dev).view(1, 1, 32)
	if kind == 13:
		rlo = 32 * t + 8 * wq + ln // 4
		rhi = rlo + 4096
	else:
		rlo = 64 * t + 16 * wq + ln // 4
		rhi = rlo + 8
	rlo5, rhi5 = rlo.view(nt, 1, 4, 32, 1), rhi.view(nt, 1, 4, 32, 1)
	q5 = (torch.arange(32, device=dev) & 3).view(1, 1, 1, 32, 1)
	c5 = torch.arange(64, device=dev).view(1, 64, 1, 1, 1)
	s5 = torch.arange(4, device=dev).view(1, 1, 1, 1, 4)
	Ci, Si = C.long(), S.long()
	bi = 32 * c5 + 8 * q5 + 2 * s5
	vec = Ci[rlo5, bi] | (Ci[rhi5, bi] << 8) | (Ci[rlo5, bi + 1] << 16) | (Ci[rhi5, bi + 1] << 24)
	gi = 4 * c5 + q5
	sl, sh = Si[rlo5, gi], Si[rhi5, gi]
	vec = vec ^ torch.where((sl & 0x80) != 0, 0x00880088, 0) ^ torch.where((sh & 0x80) != 0, 0x88008800, 0)
	vec = vec & torch.where((sl & 0x7F) == 0, 0xFF00FF00, 0xFFFFFFFF) & torch.where((sh & 0x7F) == 0, 0x00FF00FF, 0xFFFFFFFF)
	w = torch.zeros_like(vec)
	for i in range(32):
		w ^= ((vec >> i) & 1) * x8t[i]
	w32 = (w - ((w >> 31) & 1) * (1 << 32)).to(torch.int32)
	sv = wlut[sl & 0x7F] | (wlut[sh & 0x7F] << 8)
	sv = (sv - (sv >= 32768).long() * 65536).to(torch.int16).view(nt, 64, 4 * 32)
	tb = torch.cat([w32.contiguous().view(nt, 64, 512).view(torch.uint8), sv.contiguous().view(torch.uint8)], dim=2)
	return tb.view(nt // 4, 4, 64, 2304).permute(0, 2, 1, 3).contiguous()


def _plk_wide_u(b):
	b &= 0x7F
	e, m = b >> 3, b & 7
	if e == 0:
		k = m.bit_length() - 1
		return ((k - 9 + 9) << 3) | (((m << 3) >> k) - 8)
	return ((e - 7 + 9) << 3) | m


def _plk_setup(state, weights):
	dev = state["dev"]
	t = time.perf_counter()
	wlut = torch.tensor([0x48] + [_plk_wide_u(b) for b in range(1, 128)], dtype=torch.int64, device=dev)
	with torch.no_grad():
		A13 = torch.empty((32, 32, 64, 4, 2304), dtype=torch.uint8, device=dev)
		A2 = torch.empty((32, 16, 64, 4, 2304), dtype=torch.uint8, device=dev)
		for e in range(32):
			A13[e] = _plk_pack(weights["w13"][e].view(torch.uint8), weights["w13_sf"][e].view(torch.uint8), 13,
				PLK_X7INV, wlut)
			A2[e] = _plk_pack(weights["w2"][e].view(torch.uint8), weights["w2_sf"][e].view(torch.uint8), 2, PLK_X7INV,
				wlut)
	state["plk"] = {
		"A13": A13, "A2": A2,
		"gs13": (weights["w13_gs"].float().reshape(-1) * 256.0).contiguous(),
		"gs2": (weights["w2_gs"].float().reshape(-1) * 256.0).contiguous(),
		"nw": (weights["post_expert_norm"].float().reshape(-1) + 1.0).contiguous(),
		"XB": torch.zeros(PLK_ROWS_MAX * 8192, dtype=torch.uint8, device=dev),
		"IB": torch.zeros(PLK_ROWS_MAX * 8192, dtype=torch.uint8, device=dev),
		"Y": torch.zeros((PLK_ROWS_MAX, 4096), dtype=torch.bfloat16, device=dev),
		"SSP": torch.zeros(PLK_ROWS_MAX * 16, dtype=torch.float32, device=dev),
		"p2r": torch.zeros(2048, dtype=torch.int32, device=dev),
		"p2s": torch.zeros(2048, dtype=torch.int32, device=dev),
		"ctr": torch.zeros(256, dtype=torch.int32, device=dev),
		"sms": torch.cuda.get_device_properties(dev).multi_processor_count,
		}
	torch.cuda.synchronize()
	print(f"[plk] repack {time.perf_counter() - t:.1f}s (906 MB)", flush=True)


def _plk_configs(state, tokens: int):
	if state.get("plk") is None or tokens not in PLK_ENG_TOKENS or _plk_lib() is None:
		return []
	return [PLK_ENG_ID]


def _plk_name(cfg) -> str:
	return f"e{cfg}"


def _plk_compute(state, x, topk_weights, p, cfg):
	raise RuntimeError("plk: engine e54 retired; the CT128X block serves this family")


MOE_FAMILIES["plk"] = {"setup": _plk_setup, "configs": _plk_configs, "prep": _cm3_prep, "compute": _plk_compute,
	"name": _plk_name}


if PLK_ENG_ON:
	for _t in PLK_ENG_TOKENS:
		MOE_PIN[_t] = ("plk", PLK_ENG_ID)


MOE_DEFAULT = "marlin"


def _moe_ready(state, choice) -> bool:
	fam = choice[0]
	if fam == "cuda3":
		bank = state.get("cm3_bank")
		return bank is not None and _cm3_runtime(bank)[0] is not None
	if fam in CM7_SPECS:
		spec = CM7_SPECS[fam]
		return _CM_RUNTIME.get(spec["lib"]) is not None and state.get(f"{spec['key']}_bank") is not None
	if fam == "plk":
		return _PLK["lib"] is not None and state.get("plk") is not None
	return True


def _moe_fits(choice, tokens: int) -> bool:
	fam, cfg = choice
	pairs = TOP_K * tokens
	if fam == "cuda3":
		return _cm3_plan_ok(cfg, pairs)
	if fam in CM7_SPECS:
		return _cmv_plan_ok(cfg, pairs, fam)
	return False


ROB_MOE_NEAR = (8, 256)


ROB_MOE_FAMS = ("cuda3", "cuda31", "cuda4", "cuda7", "cuda9", "cuda10")


def _moe_choice(state, tokens: int):
	choice = state["moe_plan"].get(tokens)
	if choice is not None and not _moe_ready(state, choice):
		choice = None
	if choice is None and tokens not in state["moe_plan"]:
		bucket = _bucket(tokens)
		near = state["moe_plan"].get(bucket) if bucket is not None else None
		if bucket in ROB_MOE_NEAR and tokens not in {l * b for _, l, b in LAYER_SHAPES}:
			tuned = [t for t in state["moe_plan"] if isinstance(t, int) and t >= 1]
			if tuned:
				tn = min(tuned, key=lambda t: (abs(math.log2(t) - math.log2(tokens)), -t))
				cand = state["moe_plan"][tn]
				if cand[0] in ROB_MOE_FAMS and _moe_ready(state, cand) and _moe_fits(cand, tokens):
					near = cand
		if (near is not None and near[0] in ("cuda3", "cuda31", "cuda4", "cuda7", "cuda9", "cuda10") and _moe_ready(state, near)
			and _moe_fits(near, tokens)):
			choice = near
	return choice or (MOE_DEFAULT, _block_size_m(tokens))


def _moe_choice_name(choice) -> str:
	fam, cfg = choice
	return ("" if fam == MOE_DEFAULT else f"{fam}:") + MOE_FAMILIES[fam]["name"](cfg)


def _moe_prep(state, topk_ids, local_ids, local_start, tokens: int, bucket, choice=None):
	if choice is None and ROB_MOE_ROWS < tokens <= PLKX_TMAX:
		c256 = state["moe_plan"].get(256)
		if c256 is not None and c256[0] == "plk" and _moe_ready(state, c256) \
			and (CT128X["lib"] or {}).get(PLKX_TMAX) is not None:
			choice = c256
			if tokens not in _PLKX_SEEN:
				_PLKX_SEEN.add(tokens)
				print(f"[plkx] T {tokens}: {_moe_choice_name(c256)} in one pass (the {PLKX_TMAX} build)", flush=True)
	if choice is None and ROB_MOE_ROWS < tokens <= 2 * ROB_MOE_ROWS:
		blocks = _rob_moe_blocks(state, tokens)
		if blocks is not None:
			if local_ids is None:
				local_ids = _local_ids(state, topk_ids, local_start, bucket)
			return ("rob_split", None, [(lo, hi, _moe_prep(state, topk_ids[lo:hi], local_ids[lo:hi], local_start, hi - lo,
				_bucket(hi - lo), ch)) for lo, hi, ch in blocks])
	fam, cfg = choice if choice is not None else _moe_choice(state, tokens)
	no_lid = MOE_FAMILIES[fam].get("no_lid")
	if local_ids is None and not (no_lid is not None and no_lid(state, topk_ids, local_start, tokens)):
		local_ids = _local_ids(state, topk_ids, local_start, bucket)
	return fam, cfg, MOE_FAMILIES[fam]["prep"](state, topk_ids, local_ids, local_start, tokens, cfg)


ROB_MOE_ROWS = 256


def _rob_moe_blocks(state, tokens: int):
	if not state["moe_plan"]:
		return None
	out = []
	for lo in range(0, tokens, ROB_MOE_ROWS):
		hi = min(tokens, lo + ROB_MOE_ROWS)
		ch = _moe_choice(state, hi - lo)
		if ch[0] == MOE_DEFAULT or not _moe_ready(state, ch):
			return None
		out.append((lo, hi, ch))
	return out


def _moe_compute(state, x, topk_weights, prep):
	fam, cfg, p = prep
	a2 = _A2["x"]
	if a2 is not None and a2[0] == x.data_ptr() and fam not in _KIT_A2_FAMS:
		_A2["x"] = None
		x = _pre_expert_norm(state, x, _bucket(x.shape[0]))
	if fam == "rob_split":
		return torch.cat([_moe_compute(state, x[lo:hi], topk_weights[lo:hi], pp) for lo, hi, pp in p])
	return MOE_FAMILIES[fam]["compute"](state, x, topk_weights, p, cfg)


def _pre_expert_norm(state, x, bucket):
	warps = state["fuse"]["rmsn"].get(bucket) if bucket is not None else None
	if warps is not None and _rmsn_ok(x):
		return launch_rmsn(state, x, warps)
	return state["pre_expert_norm"](x)


def _bench_us(fn, flush, reps=TUNE_REPS):
	side = torch.cuda.Stream()
	side.wait_stream(torch.cuda.current_stream())
	with torch.cuda.stream(side):
		fn()
		fn()
	torch.cuda.current_stream().wait_stream(side)
	graph = torch.cuda.CUDAGraph()
	with torch.cuda.graph(graph):
		out = fn()
	for _ in range(10):
		flush.sum()
		graph.replay()
	torch.cuda.synchronize()
	start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
	times = []
	for _ in range(reps):
		flush.sum()
		start.record()
		graph.replay()
		end.record()
		end.synchronize()
		times.append(start.elapsed_time(end) * 1e3)
	times.sort()
	return times[len(times) // 2], out, graph


def _rel_err(out, ref) -> float:
	err = float((out.double() - ref).norm() / ref.norm())
	return err if err == err else float("inf")


def _err_text(e: Exception) -> str:
	if hasattr(e, "src") and hasattr(e, "error_message"):
		node = getattr(e, "node", None)
		where = f"kernel line {node.lineno} " if hasattr(node, "lineno") else ""
		msg = where + str(e.error_message or repr(e.__cause__))
	else:
		msg = str(e) or repr(e)
	return " ".join(msg.split())[:300]


def _probe():
	p = torch.cuda.get_device_properties(0)
	print(f"[probe] torch {torch.__version__} triton {triton.__version__} {p.name} "
		f"sms={p.multi_processor_count} tensor_descriptor={TensorDescriptor is not None}", flush=True)


def _flush_buffer(dev):
	return torch.zeros(64 * 2**20, device=dev, dtype=torch.float32)


def _err_deep(e: Exception) -> str:
	inner, seen = e, 0
	while seen < 8 and getattr(inner, "__cause__", None) is not None and hasattr(inner.__cause__, "src"):
		inner, seen = inner.__cause__, seen + 1
	return _err_text(inner)


def _note_err(seen, tag, e):
	key = (type(e).__name__, _err_deep(e)[:120])
	if key not in seen:
		seen.add(key)
		print(f"[tune] err {tag} {type(e).__name__}: {_err_deep(e)}", flush=True)


def _tune_lid(state, flush):
	dev = state["dev"]
	emap = state["bank"]["expert_map"]

	def ref(ids, ls):
		return emap[(ids - ls) % N_EXPERTS]

	for t in (1, 8, 256):
		for start in (0, 96, 224):
			ids = torch.randint(0, N_EXPERTS, (t, TOP_K), device=dev, dtype=torch.int32)
			ls = torch.full((1,), start, device=dev, dtype=torch.int32)
			if not torch.equal(launch_lid(ids, ls), ref(ids, ls)):
				raise ValueError(f"local ids differ at T={t} local_start={start}")
	ids = torch.randint(0, N_EXPERTS, (256, TOP_K), device=dev, dtype=torch.int32)
	ls = torch.full((1,), 32, device=dev, dtype=torch.int32)
	t_sg = _bench_us(lambda: ref(ids, ls).contiguous(), flush)[0]
	tm, out, graph = _bench_us(lambda: launch_lid(ids, ls), flush)
	if not torch.equal(out, ref(ids, ls)):
		raise ValueError("local ids differ after graph replays")
	ids.copy_(torch.randint(0, N_EXPERTS, (256, TOP_K), device=dev, dtype=torch.int32))
	ls.fill_(192)
	graph.replay()
	torch.cuda.synchronize()
	if not torch.equal(out, ref(ids, ls)):
		raise ValueError("local ids differ with new inputs in the captured storage")
	return tm, t_sg


LAYER_SHAPES = tuple((win, length, batch) for length in (1, 8) for batch in (1, 16, 32) for win in (True, False))


def _moe_profile(tokens: int):
	if tokens in MOE_PROFILES:
		return MOE_PROFILES[tokens]
	near = min(MOE_PROFILES, key=lambda k: abs(math.log(k / tokens)))
	return tuple(c * tokens / near for c in MOE_PROFILES[near])


def _moe_routing(dev, tokens: int, scale: float, seed: int, local_start: int):
	g = torch.Generator().manual_seed(seed)
	span = N_EXPERTS - LOCAL_EXPERTS
	ids = LOCAL_EXPERTS + (torch.arange(tokens)[:, None] * TOP_K + torch.arange(TOP_K)[None, :]) % span
	used = torch.zeros(tokens, dtype=torch.long)
	experts = torch.randperm(LOCAL_EXPERTS, generator=g)
	for j, c in enumerate(_moe_profile(tokens)[:LOCAL_EXPERTS]):
		c = c * scale
		n = int(c) + int(float(torch.rand((), generator=g)) < c - int(c))
		free = (used < TOP_K).nonzero().flatten()
		n = min(n, int(free.numel()))
		if n <= 0:
			continue
		pick = free[torch.randperm(int(free.numel()), generator=g)[:n]]
		ids[pick, used[pick]] = int(experts[j])
		used[pick] += 1
	return ((ids + local_start) % N_EXPERTS).to(torch.int32).contiguous().to(dev)


def _moe_inputs(state, dev, tokens: int, scale: float, seed: int):
	start = LOCAL_EXPERTS * (1 + seed % 6)
	ids = _moe_routing(dev, tokens, scale, seed, start)
	ls = torch.full((1,), start, device=dev, dtype=torch.int32)
	gen = torch.Generator(device=dev).manual_seed(seed)
	x = torch.randn((tokens, D_EXPERT), generator=gen, device=dev).to(torch.bfloat16)
	w = torch.rand((tokens, TOP_K), generator=gen, device=dev) + 0.1
	w = (w / w.sum(-1, keepdim=True)).float().contiguous()
	local_ids = state["bank"]["expert_map"][(ids - ls) % N_EXPERTS].contiguous()
	return x, w, ids, local_ids, ls


def _moe_run(state, inp, tokens: int, choice):
	x, w, ids, local_ids, ls = inp
	return _moe_compute(state, x, w, _moe_prep(state, ids, local_ids, ls, tokens, None, choice=choice))


def _tune_moe(state, t0: float, flush, seen):
	dev = state["dev"]
	lines = []
	inf = float("inf")
	for tokens in MOE_TUNE_TOKENS:
		if time.perf_counter() - t0 > HARD_STOP_SECONDS:
			lines.append(f"{tokens}:time")
			continue
		default = (MOE_DEFAULT, _block_size_m(tokens))
		cands = [default]
		for fam, spec in MOE_FAMILIES.items():
			if fam not in state["moe_ok"]:
				continue
			try:
				for cfg in spec["configs"](state, tokens):
					if (fam, cfg) not in cands:
						cands.append((fam, cfg))
			except Exception as e:
				_note_err(seen, f"moe/{tokens} {fam} configs", e)
		if len(cands) == 1:
			lines.append(f"{tokens}:{_moe_choice_name(default)}")
			continue
		times = {c: [] for c in cands}
		for i, scale in enumerate(MOE_LOAD_SCALES):
			seed = 4242 + 7 * tokens + i
			inp = _moe_inputs(state, dev, tokens, scale, seed)
			alt = _moe_inputs(state, dev, tokens, scale, seed + 1000)
			ref = alt_ref = None
			for c in cands:
				if times[c] and times[c][-1] == inf:
					times[c].append(inf)
					continue
				try:
					tc = time.perf_counter()
					_moe_run(state, inp, tokens, c)
					torch.cuda.synchronize()
					if time.perf_counter() - tc > MOE_BUILD_LIMIT and c[0] == MOE_DEFAULT:
						print(f"[moe] {_moe_choice_name(c)} took {time.perf_counter() - tc:.1f}s eager: stage stopped",
							flush=True)
						lines.append(f"{tokens}:build")
						return lines
					t, out, graph = _bench_us(lambda: _moe_run(state, inp, tokens, c), flush)
					if ref is None:
						ref = out.double()
						alt_ref = _moe_run(state, alt, tokens, c).double()
					else:
						err = _rel_err(out, ref)
						if not err <= _CM_RUNTIME.get("moe_tol", MOE_TOL):
							raise ValueError(f"differs from Marlin: {err:.1e}")
						keep = [v.clone() for v in inp]
						try:
							for dst, src in zip(inp, alt):
								dst.copy_(src)
							graph.replay()
							torch.cuda.synchronize()
							err = _rel_err(out, alt_ref)
						finally:
							for dst, src in zip(inp, keep):
								dst.copy_(src)
						if not err <= _CM_RUNTIME.get("moe_tol", MOE_TOL):
							raise ValueError(f"new step differs from Marlin: {err:.1e}")
					del graph
				except Exception as e:
					times[c].append(inf)
					_note_err(seen, f"moe/{tokens} {_moe_choice_name(c)}", e)
					if c == default:
						break
					continue
				times[c].append(t)
		best = default
		base = times[default]

		def key(ts):
			return math.exp(sum(math.log(t) for t in ts) / len(ts)) if tokens in MOE_PICK_MEAN else ts[0]
		if len(base) == len(MOE_LOAD_SCALES) and all(t < inf for t in base):
			for c, ts in times.items():
				if c == default or len(ts) != len(base) or not all(t < inf for t in ts):
					continue
				if ts[0] <= base[0] * MOE_SWITCH and all(tc <= td * MOE_GUARD for tc, td in zip(ts[1:], base[1:])):
					if best == default or key(ts) < key(times[best]):
						best = c
			pin = MOE_PIN.get(tokens)
			if pin is not None and pin in times and len(times[pin]) == len(base) and all(t < inf for t in times[pin]):
				best = pin
			best = _pp_moe(state, tokens, times, base, best)
			if best != default:
				alt = None
				for c, ts in times.items():
					if (c[0] in (best[0], MOE_DEFAULT) or len(ts) != len(base) or not all(t < inf for t in ts)
						or not (ts[0] <= base[0] * MOE_SWITCH
						and all(tc <= td * MOE_GUARD for tc, td in zip(ts[1:], base[1:])))):
						continue
					if alt is None or key(ts) < key(times[alt]):
						alt = c
				if alt is not None:
					state.setdefault("moe_alt", {})[tokens] = alt
		if best != default:
			state["moe_plan"][tokens] = best
		report = " ".join(f"{_moe_choice_name(c)}:" + "/".join(f"{t:.0f}" for t in ts) for c, ts in times.items() if ts)
		lines.append(f"{tokens}:{_moe_choice_name(best)}{'' if best == default else '*'}")
		alt_c = state.get("moe_alt", {}).get(tokens)
		alt_s = f" alt {_moe_choice_name(alt_c)}" if alt_c is not None else ""
		print(f"[moe] {tokens} pick {_moe_choice_name(best)}{alt_s} (sglang {_moe_choice_name(default)}) | {report}",
			flush=True)
	return lines


PDL_OFF = {"mode": 0, "kinds": None, "pf": {"ds": 0, "sw": 0}, "attn_early": 0, "moe0": 0, "side_hi": 0,
	"bnd_force": 0}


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


PICK_PIN['proj']['o/8'] = 'sw64x16x128x1x9x4xtma'


def _cm_build_plan(weights):
	parts, splan = [], None
	_CM_RUNTIME["moe_tol"] = MOE_TOL
	try:
		_cm_check(weights)
	except Exception as e:
		print(f"[moe] cuda path off: {type(e).__name__}: {_err_text(e)}", flush=True)
		if any(int(weights[n].view(torch.uint8).min()) < 8 for n in ("w13_sf", "w2_sf")):
			_CM_RUNTIME["moe_tol"] = MOE_TOL_SUB
	try:
		if D_EXPERT != CM_DIM or weights["w13_gs"].numel() != LOCAL_EXPERTS or weights["w2_gs"].numel() != LOCAL_EXPERTS:
			raise ValueError("unsupported expert width or global scales")
		splan = _cm3_scale_plan(weights, 0, LOCAL_EXPERTS)
		if _CM_RUNTIME.get(_cm3_lib_key(splan[0])) is None:
			parts += [4, 5] if splan[0] else [2, 3]
		for _sp in CM7_SPECS.values():
			if not splan[0] and _CM_RUNTIME.get(_sp["lib"]) is None:
				parts += list(_sp["parts"])
		if not splan[0] and _CM_RUNTIME.get("libu1") is None:
			parts += [U1_PART]
		shifted = [t for t in splan[1] + splan[2] if t]
		if splan[0] or shifted:
			print(f"[moe] cuda3 scales: {'wide decode' if splan[0] else 'standard decode'}"
				+ (f", {len(shifted)} shifted tensors (t <= {max(shifted)})" if shifted else ""), flush=True)
	except Exception as e:
		splan = None
		print(f"[moe] cuda3 path off: {type(e).__name__}: {_err_text(e)}", flush=True)
	return parts, splan


_ISA_PARTS = ('route',)


_ISA_RC = 0


_ISA_LOG = []


_ISA_RCALL = "(a.ids, P, a.local_start, s_lst, s_e, s_w, s_cnt, s_off);"


_ISA_ROUTE_COMMON = (
	("DEVI void route_cta(const int* ids, int P, int local_start, int* s_lst, unsigned char* s_e, int* s_w,\n"
	"                    int* s_cnt, int* s_off) {\n",
	"template <int RT = 0>\n"
	"DEVI void route_cta(const int* ids, int P, int local_start, int* s_lst, unsigned char* s_e, int* s_w,\n"
	"                    int* s_cnt, int* s_off) {\n"),
	("  const int NWS = (P + 31) >> 5;\n  if (NWS <= W && NWS <= 8) {\n",
	"  const int NWS = (P + 31) >> 5;\n  if (RT == 1 || (RT == 0 && NWS <= W && NWS <= 8)) {\n"),
	("template <int MODE, int MT, int TG, int MAXW, int SF, int BALP, int SDC = 0>\n"
	"__global__ void __launch_bounds__(MAXW * 32, 1) gemm31(const GemmArgs a) {\n",
	"template <int MODE, int MT, int TG, int MAXW, int SF, int BALP, int SDC = 0, int RTC = 0>\n"
	"__global__ void __launch_bounds__(MAXW * 32, 1) gemm31(const GemmArgs a) {\n"),
	("}\n\n#if OKC_PART == 6\n__global__ void __launch_bounds__(512) combine31(",
	"  if constexpr (RTC >= 4) {\n    if (a.P < 0) {\n      OKC_RC_DEAD\n    }\n  }\n"
	"}\n\n#if OKC_PART == 6\n__global__ void __launch_bounds__(512) combine31("),
	("#define OKC_PICK4B(MT_, TG_, SD_, W_, B_) if (mt == MT_ && tg == TG_ && sf == SD_ && bal == B_) { *maxw = W_; "
	"return okc31::gemm31<OKC_MODE, MT_, TG_, W_, 0, B_, SD_>; }\n",
	"#define OKC_PICK4B(MT_, TG_, SD_, W_, B_) if (mt == MT_ && tg == TG_ && sf == SD_ && bal == B_) { *maxw = W_; "
	"return rt == OKC_RTK ? okc31::gemm31<OKC_MODE, MT_, TG_, W_, 0, B_, SD_, OKC_RTC> : "
	"okc31::gemm31<OKC_MODE, MT_, TG_, W_, 0, B_, SD_>; }\n"),
	("static okc31_gemm_t okc31_gemm_fn(int mt, int tg, int sf, int bal, int* maxw) {\n",
	"static okc31_gemm_t okc31_gemm_fn(int mt, int tg, int sf, int bal, int* maxw, int rt = 0) {\n"),
	("  return okc_set_smem(fn, smem);\n",
	"  {\n    const okc31_gemm_t fnr = okc31_gemm_fn(mt, tg, sf, bal, &maxw, OKC_RTK);\n"
	"    if (fnr && fnr != fn) {\n      const int er = okc_set_smem(fnr, smem);\n      if (er) return er;\n    }\n  }\n"
	"  return okc_set_smem(fn, smem);\n"),
	("  return okc_launch_t(fn, grid, warps * 32, smem, stream, a, pdl);\n",
	"  const int rt_nws = (P + 31) >> 5, rt_seg = (P + warps - 1) / warps;\n"
	"  const int rt = (rt_nws <= warps && rt_nws <= 8) ? 1 : (rt_seg <= 32 * 8 ? 2 : 0);\n"
	"  const okc31_gemm_t fnr = rt == OKC_RTK ? okc31_gemm_fn(mt, tg, sf, bal, &maxw, rt) : nullptr;\n"
	"  return okc_launch_t(fnr ? fnr : fn, grid, warps * 32, smem, stream, a, pdl);\n"),
)


_ISA_ROUTE_FAST = (
	("template <int NGMAX>\nDEVI void route_cta_fast(", "template <int NGMAX, int RT = 0>\nDEVI void route_cta_fast("),
	("  if ((NWS <= W && NWS <= 8) || seg > 32 * NGMAX) {\n"
	"    route_cta(ids, P, local_start, s_lst, s_e, s_w, s_cnt, s_off);\n",
	"  if (RT == 1 || (RT == 0 && ((NWS <= W && NWS <= 8) || seg > 32 * NGMAX))) {\n"
	"    route_cta<RT == 1 ? 1 : 0>(ids, P, local_start, s_lst, s_e, s_w, s_cnt, s_off);\n"),
	("  route_cta_fast<8>" + _ISA_RCALL + "\n", "  route_cta_fast<8, RTC % 4>" + _ISA_RCALL + "\n"),
)


_ISA_ROUTE_CTA = (("  route_cta" + _ISA_RCALL + "\n", "  route_cta<RTC % 4>" + _ISA_RCALL + "\n"),)


_ISA_MODS = {
	"CM7_CUDA_SRC": (1, False, "route_cta<3>" + _ISA_RCALL),
	"CM9_CUDA_SRC": (2, True, "route_cta<0>" + _ISA_RCALL),
}


def _isa_rx(a):
	parts = a.split("\n")
	rx = ""
	for k, line in enumerate(parts):
		rx += _isa_re.escape(line)
		if k < len(parts) - 1:
			rx += r"[ \t]*(?://[^\n]*)?\n"
			if k < len(parts) - 2 or parts[-1]:
				rx += r"(?:[ \t]*//[^\n]*\n)*"
	return rx


def _isa_apply(s, edits):
	for a, b in edits:
		if s.count(a) == 1:
			s = s.replace(a, b)
			continue
		if s.count(a) > 1:
			return None, a
		ms = list(_isa_re.finditer(_isa_rx(a), s))
		if len(ms) != 1:
			return None, a
		s = s[:ms[0].start()] + b + s[ms[0].end():]
	return s, None


def _isa_patch():
	g = globals()
	if "route" in _ISA_PARTS:
		for nm, (rtk, fast, dead) in _ISA_MODS.items():
			src = g.get(nm)
			if not isinstance(src, str):
				_ISA_LOG.append(f"{nm}: absent (head source kept)")
				continue
			edits = _ISA_ROUTE_COMMON + (_ISA_ROUTE_FAST if fast else _ISA_ROUTE_CTA)
			out, miss = _isa_apply(src, edits)
			if out is None:
				_ISA_LOG.append(f"{nm}: anchor miss {miss[:60]!r} (head source kept)")
				continue
			pre = (f"#define OKC_RTK {rtk}\n#define OKC_RTC {rtk + (4 if _ISA_RC else 0)}\n"
				f"#define OKC_RC_DEAD {dead}\n")
			g[nm] = pre + out
			_ISA_LOG.append(f"{nm}: RT {rtk}{' + Rc' if _ISA_RC else ''}")


_isa_patch()


print("[isa] " + "; ".join(_ISA_LOG), flush=True)


def _rob_aln_patch():
	g = globals()
	k0 = "  const int PP16 = (P + 15) & ~15;\n"
	k1 = "  const int PP16 = (P + 31) & ~31;\n"
	h0 = "const int head = 4 * ((P + 3) & ~3) + ((P + 15) & ~15) + 128 * warps + 256;"
	h1 = "const int head = 4 * ((P + 3) & ~3) + ((P + 31) & ~31) + 128 * warps + 256;"
	log = []
	for nm in ("CM7_CUDA_SRC", "CM9_CUDA_SRC"):
		s = g.get(nm)
		if not isinstance(s, str):
			continue
		if s.count(k0) == 1 and s.count(h0) == 1:
			g[nm] = s.replace(k0, k1).replace(h0, h1)
			log.append(nm)
		else:
			log.append(f"{nm} kept ({s.count(k0)}/{s.count(h0)})")
	return log


_ROB_ALN_LOG = _rob_aln_patch()


_rob_aln_cm5_smem0 = _cm5_smem


def _cm5_smem(cfg, p: int, sf: int, bal: int = 0, big: bool = False) -> int:
	return _rob_aln_cm5_smem0(cfg, p, sf, bal, big) + (((p + 31) & ~31) - ((p + 15) & ~15))


print("[aln] rings 32-B aligned: " + ", ".join(_ROB_ALN_LOG), flush=True)


_plkn_choice0 = _moe_choice


def _moe_choice(state, tokens: int):
	plan = state["moe_plan"]
	b = _bucket(tokens)
	cur = plan.get(b) if tokens not in plan and 33 <= tokens <= 256 else None
	if cur is None or cur[0] != "plk" or not _moe_ready(state, cur):
		return _plkn_choice0(state, tokens)
	c9 = ("cuda9", QXR_C9)
	ch = c9 if tokens < QXR_TMIN and _moe_ready(state, c9) and _moe_fits(c9, tokens) else cur
	if (tokens, ch[0]) not in _PLKN_SEEN:
		_PLKN_SEEN.add((tokens, ch[0]))
		print(f"[plkn] T {tokens}: {_moe_choice_name(ch)} (untuned; bucket {b} pick {_moe_choice_name(cur)})", flush=True)
	return ch


_PLKN_SEEN = set()


_M816_PLANS = {8: ('cuda7', ((2, 8, 16, 4), (2, 8, 16, 4), 0, 2, 1, 4, 0, 1))}


def _m816_apply():
	out = []
	for b, (fam, cfg) in _M816_PLANS.items():
		sp = CM7_SPECS.get(fam)
		if sp is None:
			out.append(f"{b}: {fam} absent (pin kept)")
			continue
		sw = dict(sp["swept"])
		sw[b] = (cfg,) + tuple(c for c in sw.get(b, ()) if c != cfg)
		sp["swept"] = sw
		MOE_PIN[b] = (fam, cfg)
		out.append(f"{b}: {fam} pf{cfg[2]} cs{cfg[3]}")
	return "pins " + ", ".join(out)


print("[m816] " + _m816_apply(), flush=True)


_SK816_E = (("  if (MODE == 0 && a.pdl) griddep_wait();", "  if (MODE == 0 && a.pdl && !(a.warm & 3)) griddep_wait();"),
	("  const bool pre = MODE == 1 && V4 && a.pdl && (a.warm & 1);",
	"  const bool pre = (MODE == 1 || (a.warm & 1)) && V4 && a.pdl && (a.warm & 1);"),
	("  if (MODE == 0 && blockIdx.x == 0) {\n    for (int p = threadIdx.x; p < P; p += blockDim.x) g_ss[p] = 0.f;\n  }\n",
	"  if (MODE == 0 && !pre && blockIdx.x == 0) {\n    for (int p = threadIdx.x; p < P; p += blockDim.x) g_ss[p] = 0.f;\n  }\n"),
	("  if (pre) {\n    griddep_wait();\n    griddep_launch();\n",
	"  if (pre) {\n    griddep_wait();\n    griddep_launch();\n    if (MODE == 0 && blockIdx.x == 0)\n"
	"      for (int p = threadIdx.x; p < P; p += blockDim.x) g_ss[p] = 0.f;\n"))


def _sk816_src():
	g, log = globals(), []
	for nm in ("CM7_CUDA_SRC",):
		s = g.get(nm)
		n = [s.count(a) if isinstance(s, str) else -1 for a, _ in _SK816_E]
		if n == [1] * len(_SK816_E):
			for a, b in _SK816_E:
				s = s.replace(a, b)
			g[nm] = s
			log.append(nm + " ok")
		else:
			log.append(f"{nm} kept {n}")
	return log


_SK816_LOG = _sk816_src()


def _sk816_join(lid):
	try:
		cu = _u1pj_cu()
		st = torch.cuda.current_stream(lid.device).cuda_stream
		g, deps = _u1pj_tip(cu, st)
		s = lid.untyped_storage()
		R = [(s.data_ptr(), s.data_ptr() + s.nbytes())]
		new, sw = [], 0
		for d in deps:
			ty, bl = _u1pj_args(cu, d)
			if ty == 0 and (bl is None or _u1pj_names(bl, R)):
				e = ctypes.c_void_p()
				if cu.cuGraphAddEmptyNode(ctypes.byref(e), ctypes.c_void_p(g), (ctypes.c_void_p * 1)(d), 1) != 0:
					raise RuntimeError("cuGraphAddEmptyNode")
				new.append(e.value)
				sw += 1
			else:
				new.append(d)
		if sw:
			a = (ctypes.c_void_p * len(new))(*new)
			f = getattr(cu, "cuStreamUpdateCaptureDependencies_v2", None)
			rc = f(ctypes.c_void_p(st), a, None, len(new), 1) if f else cu.cuStreamUpdateCaptureDependencies(ctypes.c_void_p(st), a, len(new), 1)
			if rc != 0:
				raise RuntimeError(f"update rc {rc}")
		ok = _u1pj_legal(cu, g, new, R)
		why = f"{len(deps)} deps {sw} joined"
		return ok, why
	except Exception as e:
		return False, f"{type(e).__name__}: {str(e)[:100]}"


T1X_PREW = 1


_T1X = {"ctx": 0, "pend": None, "rt": None, "fn": None, "seen": set()}


def _t1x_log(k, msg):
	if k not in _T1X["seen"]:
		_T1X["seen"].add(k)
		print(f"[t1x] {msg}", flush=True)


def _t1x_fn():
	lib = _CM_RUNTIME.get("libu1")
	if _T1X["fn"] is None and lib is not None:
		f, a, r = getattr(lib.dll, "okc_u1x_unp", None), (ctypes.c_int * 4)(), -1
		if f is not None:
			f.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
			r = lib.dll.okc_u1x_attrs(T1X_PREW, a)
		_T1X["fn"] = f if r == 0 and a[1] == 0 else False
		_t1x_log(0, f"u1x_unp prew{T1X_PREW} r{a[0]} l{a[1]} rc{r} -> {'on' if _T1X['fn'] else 'off'}")
	return _T1X["fn"] or None


CT128X_CUDA_SRC = r"""#include <cuda_runtime.h>
#include <stdint.h>
#define DEVI static __device__ __forceinline__
#define DX_LB 0
#define DX_ORD 0
#ifndef DX_SPLIT
#define DX_SPLIT 0
#endif
#ifndef DX_KP
#define DX_KP 0
#endif
#ifndef DX_KW
#define DX_KW 16
#endif
#define DX_PWW 4
#ifndef DX_TB
#define DX_TB (DX_CMB2 ? 128 : 0)
#endif
#ifndef DX_HS
#define DX_HS 0
#endif
#define DX_N128 0
#define DX_ACCM 1
#ifndef DX_CMB2
#define DX_CMB2 0
#endif
#define DX_EWJ 3
#ifndef DX_EWL
#define DX_EWL 0
#endif
#ifndef DX_WDH
#define DX_WDH DX_EWL
#endif
#define GEMM_FN DEVI

#ifndef DX_TMAX
#define DX_TMAX 256
#endif
namespace dx {
constexpr int KD = 4096;
constexpr int TMAX = DX_TMAX;
constexpr int TM = DX_TB ? DX_TB : TMAX;
constexpr int CTK = TM > 128 ? 2 : 1;
constexpr int MAXS = 64;
constexpr int NCH = 64;
constexpr int SC = DX_SC;
constexpr int SU = DX_SU;
static_assert(SC % SU == 0, "SU divides SC");
constexpr int FD = 4;
constexpr uint32_t CHB = 9216u;
constexpr int NMAXA = DX_N128 ? 128 : DX_WMASK >= 32 ? 96 : DX_WMASK >= 16 ? 80 : DX_WMASK >= 8 ? 64 : DX_WMASK >= 4 ? 48 : DX_WMASK >= 2 ? 32 : 16;
__host__ __device__ constexpr int sc_of(int n) { return (DX_HS && n > 64) ? DX_SC / 2 : DX_SC; }
constexpr int BWID = DX_HS ? (NMAXA > 64 ? (NMAXA / 2 > 64 ? NMAXA / 2 : 64) : NMAXA) : NMAXA;
constexpr uint32_t BSTG = (uint32_t)SC * BWID * 128u;
static_assert(!DX_HS || (DX_SC % 2) == 0, "half stages need an even SC");
constexpr int SA = (DX_ARING_KB * 1024) / (SC * (int)CHB);
constexpr int SB = (DX_BRING_KB * 1024) / (int)BSTG;
constexpr uint32_t ARING = (uint32_t)SA * SC * CHB;
constexpr uint32_t BRING = (uint32_t)SB * BSTG;
static_assert(SA >= 2 && SB >= 2, "rings");
static_assert(!DX_EW || DX_CFULL, "R2B EW: written for one full barrier per stage");
static_assert(!DX_EAR || (DX_HS ? DX_SC / 2 : DX_SC) >= 2, "R2B EAR: a stage of >= 2 chunks");
static_assert(!DX_EWL || (DX_EW && DX_EWJ >= 3), "R2B EWL: the test sits at the stage's last chunk");
static_assert(!DX_EWL || DX_WDH, "R2B EWL: needs the chunk words across stages (DX_WDH 1)");
static_assert(((NCH / 2) % DX_SC) == 0, "a K half is whole stages");
#if DX_KP
constexpr int KQH = 2, KPMAX = 396;
static_assert(DX_ORD == 0 && DX_HE && ((NCH / 2) % DX_SC) == 0 && (NCH / 2 / DX_SC) >= SA, "E1");
#endif
static_assert(!DX_CFULL || SA == SB, "one full barrier per stage needs equal A / B stage counts");
static_assert((NCH / SC) >= SA, "an item spans at least the A ring");
constexpr int ROWS_MAX = 5120;
constexpr long long SPIN_MAX = 1ll << 26;
constexpr int NST = 19;

constexpr int WMASK = DX_WMASK;
constexpr int PWW = DX_PWW;
constexpr int COFF = PWW == 4 ? 128 : 0;
constexpr int CWOFF = COFF / 32;
constexpr bool SMR = PWW == 4;
__host__ __device__ constexpr int wm_max(int m) { return DX_N128 ? 128 : m >= 32 ? 96 : m >= 16 ? 80 : m >= 8 ? 64 : m >= 4 ? 48 : m >= 2 ? 32 : 16; }
template <int NWG> struct Shape;
template <> struct Shape<4> { static constexpr int MB = 1, NMAX = wm_max(DX_WMASK), RC = 112, PR = 32; };
template <> struct Shape<2> { static constexpr int MB = 2, NMAX = wm_max(DX_WMASK), RC = 232, PR = 40; };

struct Args {
  const uint8_t* A13;
  const uint8_t* A2;
  const float* gs13;
  const float* gs2;
  const float* nw;
  const uint16_t* x;
  const int* lid;
  const float* tw;
  uint8_t* XB;
  uint8_t* IB;
  uint16_t* Y;
  float* SSP;
  int* ctr;
  uint16_t* out;
  unsigned long long* st;
  int T, ctok;
  const float* psq;
  const float* pnw;
  float peps;
  int pnft;
  const uint8_t* pfb;
  const uint32_t* pfr;
  int pfn, pfq;
  const int* lsp;
#if DX_KP
  int kr;
#endif
};

struct __align__(16) Sm {
  uint64_t afull[SA], aempty[SA], bfull[SB], bempty[SB], ifull[FD], iempty[FD], hfull[FD], gdone;
  int fifo[FD];
  int ktk[FD], hrel[FD];
  int cnt[32];
  uint32_t mask[32][TM / 32];
  int s_e[MAXS], s_n[MAXS], s_cnt[MAXS], s_row0[MAXS], s_rk0[MAXS];
  int e_w[32];
  int nslot, rows;
  uint8_t perm[MAXS];
  unsigned long long pft[3];
  int pfn[3];
  long long pfk[3];
  long long pk0;
  int8_t lid8[TM * 8];
  float red[16][NMAXA];
  float ccoef[16];
  int crow[16];
  int qlast;
  int* cb;
  int* cbo;
#if DX_KP
  int kl;
  int ku0[16], kof[16];
  float css[16][16];
  float kss[16];
#endif
};

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
DEVI uint32_t bf2_scale_l(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n"
      " fma.rn.bf16x2 %0, %1, t, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVI uint32_t bf2_scale_h(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n"
      " fma.rn.bf16x2 %0, %1, t, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVI uint32_t rotl_shf(uint32_t w, uint32_t n) {
  uint32_t d;
  asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(w), "r"(n));
  return d;
}
DEVI uint32_t lop3_x7a(uint32_t x, uint32_t y) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(d) : "r"(x), "r"(y), "n"(0x10381038u));
  return d;
}
DEVI uint32_t lop3_x7b(uint32_t x, uint32_t y) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(d) : "r"(x), "r"(y), "n"(0x0E040E04u));
  return d;
}
DEVI uint32_t scale_pair(uint32_t sv) { return prmt(sv, 0u, 0x4140u) * 16u + 0x76007600u; }
DEVI void decode_x7c(uint32_t w, uint32_t sg, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t h = rotl_shf(w, 5u);
  const uint32_t p1 = w & M;
  const uint32_t p2 = h & M;
  uint32_t pa;
  asm("shl.b32 %0, %1, 3;" : "=r"(pa) : "r"(lop3_x7a(w, h)));
  const uint32_t pb = rotl_shf(lop3_x7b(w, h), 13u);
  a0 = bf2_scale_l(p1, sg); a1 = bf2_scale_h(pb, sg); a2 = bf2_scale_l(p2, sg); a3 = bf2_scale_h(pa, sg);
}
DEVI uint4 lds128s(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEVI uint32_t lds16s(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return (uint32_t)v;
}
DEVI uint32_t wsel(const uint4& W, int j) { return j == 0 ? W.x : j == 1 ? W.y : j == 2 ? W.z : W.w; }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K>
DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
template <int NF>
DEVI void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < NF; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEVI uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
template <int N>
DEVI void wg_rs(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b);
template <>
__device__ __forceinline__ void wg_rs<8>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<16>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<32>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<48>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<64>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<24>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<40>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<56>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<72>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<88>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %49, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, %48, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<80>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<96>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<112>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %61, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
template <>
__device__ __forceinline__ void wg_rs<128>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(1));
}
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
DEVI void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}
DEVI void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t tx) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(tx)
               : "memory");
}
DEVI bool mbar_wait(uint32_t bar, uint32_t parity) {
#pragma unroll 1
  for (int i = 0; i < (1 << 22); ++i) {
    uint32_t ok;
    asm volatile("{\n .reg .pred q;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\n selp.u32 %0, 1, 0, q;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    if (ok) return true;
  }
  return false;
}
DEVI bool uni_any(bool c) { return __any_sync(0xffffffffu, c) != 0; }
DEVI bool uni_all(bool c) { return __all_sync(0xffffffffu, c) != 0; }
DEVI bool mbar_wait_c(uint32_t bar, uint32_t parity) {
#pragma unroll 1
  for (int i = 0; i < (1 << 22); ++i) {
    uint32_t ok;
    asm volatile("{\n .reg .pred q;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\n selp.u32 %0, 1, 0, q;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    if (uni_all(ok != 0u)) return true;
  }
  return false;
}
DEVI uint32_t mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred q;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\n selp.u32 %0, 1, 0, q;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
DEVI uint32_t mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred q;\n mbarrier.test_wait.parity.shared::cta.b64 q, [%1], %2;\n selp.u32 %0, 1, 0, q;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI uint64_t pol_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI int ld_acq(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI void red_rel_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEVI bool spin_ge(const int* p, int v) {
  #pragma unroll 1
  for (long long i = 0; i < SPIN_MAX; ++i) {
    if (ld_acq(p) >= v) return true;
    __nanosleep(64);
  }
  return false;
}
DEVI void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
DEVI void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
template <int NCT>
DEVI void cons_bar() { asm volatile("bar.sync 1, %0;" :: "n"(NCT) : "memory"); }
DEVI uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
DEVI float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bf_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
DEVI uint32_t pack_bf2(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
DEVI void stamp(const Args&, int) {}

__host__ __device__ constexpr bool w_ok(int w) {
  return w == 128 ? DX_N128 != 0
       : w == 8 ? DX_N8 != 0
       : (w % 16) == 0 ? (w <= 96 && ((WMASK >> (w / 16 - 1)) & 1) != 0)
       : (w >= 24 && w <= 88 && ((DX_XW >> ((w - 24) / 16)) & 1) != 0 && w < wm_max(WMASK));
}
__host__ __device__ constexpr int w_cnt(int w) { return w < 8 ? 0 : (w_ok(w) ? 1 : 0) + w_cnt(w - 8); }
template <int NMAX> __host__ __device__ constexpr int cls_n() { return w_cnt(128); }
__host__ __device__ constexpr uint64_t cls_w_tab() {
  uint64_t t = 0;
  int ci = 0;
  for (int w = 128; w >= 8; w -= 8)
    if (w_ok(w)) { t |= (uint64_t)(w / 8 - 1) << (4 * ci); ++ci; }
  for (; ci < 16; ++ci) t |= (uint64_t)1 << (4 * ci);
  return t;
}
__host__ __device__ constexpr uint64_t cls_of_tab() {
  uint64_t t = 0;
  for (int j = 0; j < 16; ++j) {
    int ci = 0, best = 0;
    for (int w = 128; w >= 8; w -= 8)
      if (w_ok(w)) { if (w >= 8 * (j + 1)) best = ci; ++ci; }
    t |= (uint64_t)best << (4 * j);
  }
  return t;
}
constexpr uint64_t CLS_W_TAB = cls_w_tab(), CLS_OF_TAB = cls_of_tab();
template <int NMAX> DEVI int cls_w(int ci) {
  return (unsigned)ci < 16u ? 8 * (int)((CLS_W_TAB >> (4 * ci)) & 15u) + 8 : 16;
}
template <int NMAX> DEVI int cls_of(int c) {
  const int j = c <= 8 ? 0 : c > 128 ? 15 : (c - 1) >> 3;
  return (int)((CLS_OF_TAB >> (4 * j)) & 15u);
}

DEVI int tok_of_rank(const Sm& S_, int e, int r) {
  uint32_t mw = 0u;
  int wb = 0, rr = 0, pre = 0;
#pragma unroll
  for (int w = 0; w < TM / 32; ++w) {
    const uint32_t m = S_.mask[e][w];
    const int pc = __popc(m);
    if (r >= pre && r < pre + pc) { mw = m; wb = w * 32; rr = r - pre; }
    pre += pc;
  }
  return mw ? wb + (int)__fns(mw, 0u, rr + 1) : 0;
}

template <int NMAX, int NTH>
DEVI void route(Sm& S_, const Args& a) {
  constexpr int NCL = cls_n<NMAX>();
  constexpr int NI = (8 * TM + NTH - 1) / NTH;
  static_assert(DX_ORD == 0 && MAXS == 64, "F1: identity perm, slots lane and lane + 32");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int T = a.T, P = T * 8;
  int ep = 0;
  if (tid == 0) ep = *(volatile const int*)(a.ctr + 2);
  const int lsv = __ldg(a.lsp);
  int idv[NI];
#pragma unroll
  for (int j = 0; j < NI; ++j) {
    const int i = tid + j * NTH;
    idv[j] = i < P ? a.lid[i] : 0;
  }
#pragma unroll
  for (int j = 0; j < NI; ++j) {
    const int i = tid + j * NTH;
    if (i < P) {
      int v = (idv[j] - lsv) & 255;
      v = v < 32 ? v : -1;
      S_.lid8[i] = (int8_t)v;
      if ((unsigned)v < 32u) {
        const int t = i >> 3;
        atomicOr(&S_.mask[v][t >> 5], 1u << (t & 31));
      }
    }
  }
  if (tid == 0) {
    ep /= (int)gridDim.x;
    S_.cb = a.ctr + 256 * (1 + (ep & 1));
    S_.cbo = a.ctr + 256 * (1 + ((ep + 1) & 1));
  }
  __syncthreads();
  if (warp == 0) {
    int c = 0;
#pragma unroll
    for (int w = 0; w < TM / 32; ++w) c += __popc(S_.mask[lane][w]);
    S_.cnt[lane] = c;
    const int e = lane;
    const int k = c ? (c + NMAX - 1) / NMAX : 0;
#if DX_SPLIT == 1
    int w = k ? (c + k - 1) / k : 0;
    {
      const int lb = c - w * (k - 1), lf = c - NMAX * (k - 1);
      const int cb = k ? (k - 1) * (100 + (3 * cls_w<NMAX>(cls_of<NMAX>(w))) / 2) + 100 + (3 * cls_w<NMAX>(cls_of<NMAX>(lb))) / 2 : 0;
      const int cf = k ? (k - 1) * (100 + (3 * NMAX) / 2) + 100 + (3 * cls_w<NMAX>(cls_of<NMAX>(lf))) / 2 : 0;
      if (k > 1 && cf < cb) w = NMAX;
    }
#else
    const int w = k ? (c + k - 1) / k : 0;
#endif
    const int last = c - w * (k - 1);
    const int cw = k ? cls_of<NMAX>(w) : -1, cl = k ? cls_of<NMAX>(last) : -1;
    int sbase = 0, rbase = 0;
#if DX_KP
    int nnar = 0;
#endif
    constexpr int NW2 = (NCL + 1) / 2;
    uint32_t pv[NW2], pi[NW2], pt[NW2];
#pragma unroll
    for (int j = 0; j < NW2; ++j) {
      uint32_t x = 0u;
      if (k) {
        if ((cw >> 1) == j) x += (uint32_t)(k - 1) << (16 * (cw & 1));
        if ((cl >> 1) == j) x += 1u << (16 * (cl & 1));
      }
      pv[j] = x; pi[j] = x;
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
#pragma unroll
      for (int j = 0; j < NW2; ++j) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, pi[j], o);
        if (lane >= o) pi[j] += y;
      }
#pragma unroll
    for (int j = 0; j < NW2; ++j) pt[j] = __shfl_sync(0xffffffffu, pi[j], 31);
    int bw = 0, rw = 0, nw = 0, bl = 0, rl = 0, nl = 0;
#pragma unroll
    for (int ci = 0; ci < NCL; ++ci) {
      const int C = cls_w<NMAX>(ci);
      const int sh = 16 * (ci & 1);
      const int v = (int)((pv[ci >> 1] >> sh) & 0xFFFFu);
      const int excl = (int)((pi[ci >> 1] >> sh) & 0xFFFFu) - v, tot = (int)((pt[ci >> 1] >> sh) & 0xFFFFu);
      if (ci == cw) { bw = sbase + excl; rw = rbase + excl * C; nw = C; }
      if (ci == cl) { bl = sbase + excl; rl = rbase + excl * C; nl = C; }
#if DX_KP
      if (C <= DX_KW) nnar += tot;
#endif
      sbase += tot;
      rbase += tot * C;
    }
#pragma unroll 1
    for (int idx = 0; idx < k; ++idx) {
      const bool isLast = idx == k - 1, sep = isLast && cl != cw;
      const int s = sep ? bl : bw + idx;
      if (s < MAXS) {
        S_.s_e[s] = e;
        S_.s_n[s] = sep ? nl : nw;
        S_.s_row0[s] = sep ? rl : rw + idx * nw;
        S_.s_rk0[s] = w * idx;
        S_.s_cnt[s] = isLast ? last : w;
      }
    }
    S_.e_w[e] = w;
    const bool ovf = sbase > MAXS || rbase > ROWS_MAX;
    const int ns = ovf ? 0 : sbase;
    if (lane < ns) S_.perm[lane] = (uint8_t)lane;
    if (lane + 32 < ns) S_.perm[lane + 32] = (uint8_t)(lane + 32);
    if (lane == 0) {
      S_.nslot = ns;
      S_.rows = ovf ? 0 : rbase;
      if (ovf && blockIdx.x == 0) atomicOr(a.ctr + 3, 2);
#if DX_KP
      S_.kl = ovf ? 0 : max(0, min(min(a.kr, 16 * nnar), KPMAX));
#endif
    }
  }
  __syncthreads();
}
#if DX_KP
__device__ float g_ks[792 * 4096];
#endif
DEVI void item_dec(const Sm& S_, int it, int NS, int L, int& mode, int& s, int& u, int& h, int& pr) {
  h = 0; pr = -1;
  if (it < 32 * NS) { mode = 0; s = S_.perm[it >> 5]; u = it & 31; return; }
  int q = it - 32 * NS;
  const int F = 16 * NS - L;
  if (q < F) {
    mode = 1;
  } else {
    const int r = q - F;
    pr = r >> 1; h = r & 1; q = F + pr; mode = 2;
  }
  s = S_.perm[q >> 4]; u = q & 15;
}
DEVI int slot_of(const Sm& S_, int e, int r) {
  const int rk = (r / S_.e_w[e]) * S_.e_w[e];
  const int NS = S_.nslot;
  for (int s = 0; s < NS; ++s)
    if (S_.s_e[s] == e && S_.s_rk0[s] == rk) return s;
  return -1;
}

DEVI uint32_t a2_scale(uint32_t u, float rs, const float2 w) {
  const float lo = (__uint_as_float(u << 16) * rs) * w.x, hi = (__uint_as_float(u & 0xffff0000u) * rs) * w.y;
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
DEVI void gather(Sm& S_, const Args& a, int wl, int nw) {
  const int lane = threadIdx.x & 31, NS = S_.nslot, rows = S_.rows;
  const int uu = lane & 7, cq = lane >> 3;
  for (int wu = wl * (int)gridDim.x + (int)blockIdx.x; wu < rows * 4; wu += (int)gridDim.x * nw) {
    const int row = wu >> 2, qtr = wu & 3;
    const int r0 = lane < NS ? S_.s_row0[lane] : ROWS_MAX, r1 = lane + 32 < NS ? S_.s_row0[lane + 32] : ROWS_MAX;
    const int s = __popc(__ballot_sync(0xffffffffu, r0 <= row)) + __popc(__ballot_sync(0xffffffffu, r1 <= row)) - 1;
    const int n = row - S_.s_row0[s], N = S_.s_n[s], e = S_.s_e[s];
    if (n >= S_.s_cnt[s]) continue;
    const int tok = tok_of_rank(S_, e, S_.s_rk0[s] + n);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(a.x + (size_t)tok * KD) + uu;
    uint8_t* const dst = a.XB + (size_t)S_.s_row0[s] * 8192u + (size_t)n * 128u + (size_t)((uu ^ (n & 7)) << 4);
    uint4 o[4];
    const bool a2 = a.psq != nullptr;
    float q = 0.f;
    float2 wv[16];
    if (a2) {
      const float2 qv = __ldcg(reinterpret_cast<const float2*>(a.psq + tok * 64) + lane);
      q = qv.x + qv.y;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int wb = 32 * (16 * qtr + cq + 4 * i) + uu;
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[4 * i + j] = __ldg(reinterpret_cast<const float2*>(a.pnw) + wb + 8 * j);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = 16 * qtr + cq + 4 * i;
      const uint32_t* sc = src + 32 * c;
      o[i].x = __ldg(sc); o[i].y = __ldg(sc + 8); o[i].z = __ldg(sc + 16); o[i].w = __ldg(sc + 24);
    }
    if (a2) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) q += __shfl_down_sync(0xffffffffu, q, off);
      q = __shfl_sync(0xffffffffu, q, 0);
      const float rs = rsqrtf(q * (1.0f / (float)KD) + a.peps);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        o[i].x = a2_scale(o[i].x, rs, wv[4 * i]);
        o[i].y = a2_scale(o[i].y, rs, wv[4 * i + 1]);
        o[i].z = a2_scale(o[i].z, rs, wv[4 * i + 2]);
        o[i].w = a2_scale(o[i].w, rs, wv[4 * i + 3]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = 16 * qtr + cq + 4 * i;
      *reinterpret_cast<uint4*>(dst + (size_t)c * (N * 128u)) = o[i];
    }
  }
  fence_proxy_async();
}

template <int NG>
DEVI void epi13(const float* acc, int nb, float g, uint8_t* ob, int lke, int od, int q, int cnt) {
#pragma unroll
  for (int i = 0; i < NG; ++i) {
    float h[2];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const float gt = acc[4 * i + b] * g, up = acc[4 * i + 2 + b] * g;
      h[b] = __fdividef(gt, 1.f + __expf(-gt)) * up;
    }
    const float rv = __shfl_xor_sync(0xffffffffu, od ? h[0] : h[1], 4);
    const int n = nb + 8 * i + 2 * q + od;
    const uint32_t w = od ? pack_bf2(rv, h[1]) : pack_bf2(h[0], rv);
    const int off = n * 128 + ((((lke >> 3) ^ (n & 7))) << 4) + ((lke & 7) << 1);
    if (n < cnt) *reinterpret_cast<uint32_t*>(ob + off) = w;
  }
}
template <int NG, int MB, int NA>
DEVI void epi2(const float (&acc)[MB][NA], int ao, int nb, float g, uint16_t* Y, int row0, int u, int cw, int wq, int lane,
               const float* nw, int od, int q, int cnt, float* red) {
  float sacc[NG][2];
#pragma unroll
  for (int i = 0; i < NG; ++i) { sacc[i][0] = 0.f; sacc[i][1] = 0.f; }
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int tile = u * 4 + cw * MB + mb;
    const int r0 = 64 * tile + 16 * wq + (lane >> 2), r1 = r0 + 8;
    const float nw0 = nw[r0], nw1 = nw[r1];
#pragma unroll
    for (int i = 0; i < NG; ++i) {
      float y[2][2];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        y[0][b] = acc[mb][ao + 4 * i + b] * g;
        y[1][b] = acc[mb][ao + 4 * i + 2 + b] * g;
        const float v0 = y[0][b] * nw0, v1 = y[1][b] * nw1;
        sacc[i][b] += v0 * v0 + v1 * v1;
      }
      const int n = nb + 8 * i + 2 * q + od;
      uint16_t* yr = Y + (size_t)(row0 + n) * KD;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float rv = __shfl_xor_sync(0xffffffffu, od ? y[h][0] : y[h][1], 4);
        const uint32_t w = od ? pack_bf2(rv, y[h][1]) : pack_bf2(y[h][0], rv);
        const int r = (h ? r1 : r0) & ~1;
        if (n < cnt) *reinterpret_cast<uint32_t*>(yr + r) = w;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < NG; ++i)
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      float v = sacc[i][b];
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      if (lane < 4) red[nb + 8 * i + 2 * q + b] = v;
    }
}

template <int NWG> struct Regs {
  static constexpr int MB = Shape<NWG>::MB, AW = Shape<NWG>::NMAX / 2;
  float acc[MB][AW];
  uint32_t A[2][MB][4][4];
};
template <int NWG, int KQ, int TL, bool MM = false, int W8 = 0, int T8 = 0>
GEMM_FN void gemm_item(Sm& S_, const Args& a, int mode, int s, int u, uint32_t aring, uint32_t bring, uint32_t& sa,
                    uint32_t& pa, uint32_t& sb, uint32_t& pb, int& err, Regs<NWG>& R, int d, unsigned long long* pf,
                    int kpr) {
  constexpr int MB = Shape<NWG>::MB, NCT = 128 * NWG, NCW = 4 * NWG;
  constexpr int W = W8 ? 8 : 32 * KQ + 16 * TL + 8 * T8;
  constexpr int WB = (W + 15) / 16 - 1;
  constexpr bool K2 = false;
  constexpr bool NB1 = !K2 && W >= 16 && ((DX_NAB1 >> WB) & 1);
  constexpr int NAB = (W >= 80 || NB1 || K2) ? 1 : 2;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cw = (warp - CWOFF) >> 2, wq = (warp - CWOFF) & 3;
  const uint32_t athr = (uint32_t)(cw * MB * 2304 + wq * 512 + lane * 16);
  const uint32_t sthr = (uint32_t)(cw * MB * 2304 + 2048 + wq * 64 + lane * 2);
  const uint32_t afull = smem_u32(S_.afull), aempty = smem_u32(S_.aempty);
  const uint32_t bfull = smem_u32(S_.bfull), bempty = smem_u32(S_.bempty);
  (void)R;
  auto& acc = R.acc;
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
#pragma unroll
    for (int i = 0; i < W / 2; ++i) acc[mb][i] = 0.f;
  constexpr int GA = (MM && W <= 16) ? DX_ACCM : 1;
  float accx[GA > 1 ? GA - 1 : 1][MB][W / 2];
#pragma unroll
  for (int g = 0; g < GA - 1; ++g)
#pragma unroll
    for (int mb = 0; mb < MB; ++mb)
#pragma unroll
      for (int i = 0; i < W / 2; ++i) accx[g][mb][i] = 0.f;
  (void)accx;
  uint32_t A[NAB][MB][4][4];
  uint32_t sbp = 0;
  constexpr bool EWW = DX_EW && DX_CFULL && ((MM ? (DX_EW & 2) : (DX_EW & 1)) != 0);
  uint32_t aok = 0u;
  uint4 Wd[MB];
  uint32_t sg[MB];
  {
    const int e_ = S_.s_e[s];
    const float* gp = (mode == 0 ? a.gs13 : a.gs2) + e_;
    asm volatile("prefetch.global.L1 [%0];" :: "l"(gp));
    if (mode != 0) {
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const int tile = u * 4 + cw * MB + mb;
        asm volatile("prefetch.global.L1 [%0];" :: "l"(a.nw + 64 * tile + 16 * wq + (lane >> 2)));
      }
    }
  }
  constexpr bool KG = DX_KG && !MM && !NB1 && !K2;
  constexpr bool EBR_ = DX_EBR && !MM && NAB == 1 && !KG && !K2;
  uint32_t AK[2][MB][4];
  (void)AK;
  constexpr int SCI = sc_of(W), SUI = SU < SCI ? SU : SCI;
  constexpr bool EWLW = EWW && ((DX_EWL & 1) || ((DX_EWL & 2) && !MM && SCI <= 2) || ((DX_EWL & 4) && !MM && SCI > 2) ||
                                ((DX_EWL & 8) && MM));
  if constexpr (!EWLW) {
    asm("mov.u32 %0, %0;" : "+r"(aring));
    asm("mov.u32 %0, %0;" : "+r"(bring));
  }
  const bool m2_ = uni_any(mode == 2);
  const int nst = (m2_ ? NCH / 2 : NCH) / SCI;
#if DX_HS
  uint32_t bh_[4], sbo_ = 0u;
  if constexpr (MM) {
    static_assert(W == 8 || W == 16, "R44 U1: the hoisted B bases");
    sbo_ = sa * BSTG;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t unit = W == 8 ? (uint32_t)(2 * kk + 2 * (lane >> 4) + ((lane >> 3) & 1)) : (uint32_t)(2 * kk + ((lane >> 3) & 1));
      const uint32_t row = W == 8 ? (uint32_t)(lane & 7) : (uint32_t)(((lane >> 4) << 3) + (lane & 7));
      bh_[kk] = bring + row * 128u + ((unit ^ (uint32_t)(lane & 7)) << 4);
    }
  }
#endif
#pragma unroll 1
  for (int t = 0; t < nst; ++t) {
    const uint32_t bar_ = afull + 8u * sa;
    if constexpr (!EWLW) {
      if (!uni_all(mbar_try(bar_, pa) != 0u)) { if (!uni_any(err != 0) && !mbar_wait_c(bar_, pa)) err = 1; }
    } else if (!aok) {
      if (!uni_any(err != 0) && !mbar_wait_c(bar_, pa)) err = 1;
    }
    const bool ewl_ = EWLW && aok;
    aok = 0u;
    const uint32_t ast = aring + sa * (SC * CHB);
    const uint64_t dB = desc_sw128(bring + sb * BSTG);
    if (!ewl_) {
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        Wd[mb] = lds128s(ast + mb * 2304 + athr);
        sg[mb] = scale_pair(lds16s(ast + mb * 2304 + sthr));
      }
    }
#pragma unroll 1
    for (int h = 0; h < SCI / SUI; ++h) {
#pragma unroll
    for (int j = 0; j < SUI; ++j) {
      const int ci = h * SUI + j;
      uint32_t (&Aj)[MB][4][4] = A[j % NAB];
      if constexpr (!KG && !K2) {
#pragma unroll
      for (int mb = 0; mb < MB; ++mb)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          decode_x7c(wsel(Wd[mb], kk), sg[mb], Aj[mb][kk][0], Aj[mb][kk][1], Aj[mb][kk][2], Aj[mb][kk][3]);
      }
      const uint64_t d0 = dB + (uint64_t)(((uint32_t)ci * ((uint32_t)W * 128u)) >> 4);
      if constexpr (MM) {
        const uint32_t bch = bring + sa * BSTG + (uint32_t)ci * ((uint32_t)W * 128u) +
                             (uint32_t)((((lane >> 4) << 3) + (lane & 7)) * 128);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t ux = (uint32_t)((((2 * kk) + ((lane >> 3) & 1)) ^ (lane & 7)) << 4);
          if constexpr (W == 8) {
            static_assert(MB == 1 && GA == 1, "R44 U1: N8 x4");
            if ((kk & 1) == 0) {
#if DX_HS
              uint32_t b0, b1, b2, b3;
              ldsm_x4(bh_[kk] + sbo_ + (uint32_t)ci * ((uint32_t)W * 128u), b0, b1, b2, b3);
#else
              const uint32_t ux4 = (uint32_t)((((2 * kk + 2 * (lane >> 4)) + ((lane >> 3) & 1)) ^ (lane & 7)) << 4);
              uint32_t b0, b1, b2, b3;
              ldsm_x4(bring + sa * BSTG + (uint32_t)ci * ((uint32_t)W * 128u) + (uint32_t)((lane & 7) * 128) + ux4, b0, b1, b2, b3);
#endif
              mma16816(&acc[0][0], Aj[0][kk][0], Aj[0][kk][1], Aj[0][kk][2], Aj[0][kk][3], b0, b1);
              mma16816(&acc[0][0], Aj[0][kk + 1][0], Aj[0][kk + 1][1], Aj[0][kk + 1][2], Aj[0][kk + 1][3], b2, b3);
            }
          } else
          if constexpr ((W % 16) == 8) {
            uint32_t b0, b1;
            ldsm_x2(bch + (uint32_t)((W / 16) * 2048) + ux, b0, b1);
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
              float* ad = (GA > 1 && (kk % GA) != 0) ? &accx[(kk % GA) - 1][mb][0] : &acc[mb][0];
              mma16816(&ad[8 * (W / 16)], Aj[mb][kk][0], Aj[mb][kk][1], Aj[mb][kk][2], Aj[mb][kk][3], b0, b1);
            }
          }
#pragma unroll
          for (int p = 0; p < W / 16; ++p) {
            uint32_t b0, b1, b2, b3;
#if DX_HS
            ldsm_x4(bh_[kk] + sbo_ + (uint32_t)ci * ((uint32_t)W * 128u) + (uint32_t)(p * 2048), b0, b1, b2, b3);
#else
            ldsm_x4(bch + (uint32_t)(p * 2048) + ux, b0, b1, b2, b3);
#endif
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
              float* ad = (GA > 1 && (kk % GA) != 0) ? &accx[(kk % GA) - 1][mb][0] : &acc[mb][0];
              mma16816(&ad[8 * p], Aj[mb][kk][0], Aj[mb][kk][1], Aj[mb][kk][2], Aj[mb][kk][3], b0, b1);
              mma16816(&ad[8 * p + 4], Aj[mb][kk][0], Aj[mb][kk][1], Aj[mb][kk][2], Aj[mb][kk][3], b2, b3);
            }
          }
        }
        (void)d0;
      } else if constexpr (KG) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t (&Ak)[MB][4] = AK[kk & 1];
#pragma unroll
          for (int mb = 0; mb < MB; ++mb)
            decode_x7c(wsel(Wd[mb], kk), sg[mb], Ak[mb][0], Ak[mb][1], Ak[mb][2], Ak[mb][3]);
          wg_fence();
#pragma unroll
          for (int mb = 0; mb < MB; ++mb)
            wg_rs<W>(acc[mb], Ak[mb][0], Ak[mb][1], Ak[mb][2], Ak[mb][3], d0 + (uint64_t)(2 * kk));
          wg_commit();
          if (kk < 3) wg_wait<1>();
        }
      } else {
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          wg_rs<W>(acc[mb], Aj[mb][kk][0], Aj[mb][kk][1], Aj[mb][kk][2], Aj[mb][kk][3], d0 + (uint64_t)(2 * kk));
        }
      wg_commit();
      }
      if (ci + 1 < SCI) {
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          Wd[mb] = lds128s(ast + (uint32_t)(ci + 1) * CHB + mb * 2304 + athr);
          sg[mb] = scale_pair(lds16s(ast + (uint32_t)(ci + 1) * CHB + mb * 2304 + sthr));
        }
        if (DX_EAR && ci + 2 == SCI) {
          __syncwarp();
          if (lane == 0) mbar_arrive((MM || EBR_) ? bar_ + (aempty - afull) : aempty + 8u * sa);
        }
      } else if (!DX_EAR) {
        __syncwarp();
        if (lane == 0) mbar_arrive(aempty + 8u * sa);
      }
      if constexpr (EWLW) {
        constexpr int EWJ_ = DX_EWJ < SCI - 1 ? DX_EWJ : SCI - 1;
        if (ci == EWJ_ && t + 1 < nst) {
          const uint32_t sn = sa + 1u == (uint32_t)SA ? 0u : sa + 1u, pn = sa + 1u == (uint32_t)SA ? pa ^ 1u : pa;
          aok = uni_all(mbar_test(afull + 8u * sn, pn) != 0u) ? 1u : 0u;
          if (EWLW && EWJ_ == SCI - 1 && aok) {
            const uint32_t astn = aring + sn * (SC * CHB);
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
              Wd[mb] = lds128s(astn + mb * 2304 + athr);
              sg[mb] = scale_pair(lds16s(astn + mb * 2304 + sthr));
            }
          }
        }
      }
      if constexpr (MM) {
        if (ci == SCI - 1) {
          __syncwarp();
          if (lane == 0) mbar_arrive(bar_ + (bempty - afull));
        }
      } else {
      if constexpr (NAB == 2 || KG || K2) wg_wait<1>(); else wg_wait<0>();
      if constexpr (EBR_) {
        if (ci == SCI - 1) {
          __syncwarp();
          if (lane == 0) mbar_arrive(bar_ + (bempty - afull));
        }
      } else if (ci == 0 && t > 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(bempty + 8u * sbp);
      }
      }
    }
    }
    sbp = sb;
#if DX_HS
    if constexpr (MM) { sbo_ += BSTG; if (sbo_ == (uint32_t)SB * BSTG) sbo_ = 0u; }
#endif
    if (++sa == (uint32_t)SA) { sa = 0; pa ^= 1u; }
    if constexpr (!MM) { if (++sb == (uint32_t)SB) { sb = 0; pb ^= 1u; } }
  }
  if constexpr (MM) {
    static_assert(SA == 3 && SB == 3 && (NCH / SCI) % 6 % 2 == 0 && (NCH / SCI) % 6 != 0 && (NCH / 2 / SCI) % 6 % 2 == 0 && (NCH / 2 / SCI) % 6 != 0, "R44 U1: sb's closed form");
    if ((m2_ ? (NCH / 2 / SCI) % 6 : (NCH / SCI) % 6) == 2) { pb ^= sb != 0u ? 1u : 0u; sb = sb == 0u ? 2u : sb - 1u; }
    else { pb ^= sb != 2u ? 1u : 0u; sb = sb == 2u ? 0u : sb + 1u; }
  }
  if constexpr (GA > 1) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb)
#pragma unroll
      for (int i = 0; i < W / 2; ++i) {
        float v = acc[mb][i];
#pragma unroll
        for (int g = 0; g < GA - 1; ++g) v += accx[g][mb][i];
        acc[mb][i] = v;
      }
  }
  if constexpr (!MM) {
  wg_wait<0>();
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    fence_acc<W / 2>(acc[mb]);
  }
  __syncwarp();
  if (!EBR_ && lane == 0) mbar_arrive(bempty + 8u * sbp);
  }
  (void)kpr;
}

struct Ep {
  float g, nw0, nw1;
  uint8_t* ob;
  float* red;
#if DX_KP
  float* kp;
  int fu;
#endif
  int lke, od, q, cnt, row0, r0, r1;
};
DEVI void epi2g(const float* acc, int nb, const Ep& x, uint16_t* Y, int lane) {
  float sacc[2];
#pragma unroll
  for (int b = 0; b < 2; ++b) sacc[b] = 0.f;
  float y[2][2];
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    y[0][b] = acc[b] * x.g;
    y[1][b] = acc[2 + b] * x.g;
    const float v0 = y[0][b] * x.nw0, v1 = y[1][b] * x.nw1;
    sacc[b] += v0 * v0 + v1 * v1;
  }
  const int n = nb + 2 * x.q + x.od;
  uint16_t* yr = Y + (size_t)(x.row0 + n) * KD;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float rv = __shfl_xor_sync(0xffffffffu, x.od ? y[h][0] : y[h][1], 4);
    const uint32_t w = x.od ? pack_bf2(rv, y[h][1]) : pack_bf2(y[h][0], rv);
    const int r = (h ? x.r1 : x.r0) & ~1;
    if (n < x.cnt) *reinterpret_cast<uint32_t*>(yr + r) = w;
  }
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    float v = sacc[b];
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    if (lane < 4) x.red[nb + 2 * x.q + b] = v;
  }
}
#if DX_KP
DEVI void epikg(const float* acc, int nb, const Ep& x) {
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int n = nb + 2 * x.q + b;
    if (n < x.cnt) {
      x.kp[n * 256 + x.fu] = acc[b] * x.g;
      x.kp[n * 256 + x.fu + 8] = acc[2 + b] * x.g;
    }
  }
}
#endif
DEVI void ep_pre(Sm& S_, const Args& a, int mode, int s, int u, int d, int W, Ep& x) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cw = (warp - CWOFF) >> 2, wq = (warp - CWOFF) & 3;
  const int e = S_.s_e[s];
  x.row0 = S_.s_row0[s];
  x.cnt = S_.s_cnt[s];
  x.q = lane & 3;
  x.od = (lane >> 2) & 1;
  if (mode == 0) {
    x.g = a.gs13[e];
    const int tile = u * 4 + cw;
    const int j = 32 * tile + 8 * wq + (lane >> 2);
    const int c2 = j >> 6, p = j & 63;
    const int lk = ((p >> 2) & 3) * 16 + ((p >> 1) & 1) * 8 + (p >> 4) * 2 + (p & 1);
    x.ob = a.IB + (size_t)x.row0 * 8192u + (size_t)c2 * ((uint32_t)W * 128u);
    x.lke = lk & ~1;
    return;
  }
  x.g = a.gs2[e];
#if DX_KP
  if (W <= DX_KW && mode == 2) {
    const int rp = *(volatile const int*)&S_.fifo[d] - 48 * S_.nslot + S_.kl;
    x.kp = g_ks + (size_t)rp * 4096u;
    x.fu = 64 * cw + 16 * wq + (lane >> 2);
    return;
  }
#endif
  (void)d;
  x.red = &S_.red[warp - CWOFF][0];
  const int tile = u * 4 + cw;
  x.r0 = 64 * tile + 16 * wq + (lane >> 2);
  x.r1 = x.r0 + 8;
  x.nw0 = a.nw[x.r0];
  x.nw1 = a.nw[x.r1];
}
#define EP_E13(i) E13_##i: if constexpr (Shape<NWG>::NMAX > 8 * i) epi13<1>(&R.acc[0][4 * i], 8 * i, ep.g, ep.ob, ep.lke, ep.od, ep.q, ep.cnt);
#define EP_E2(i) E2_##i: if constexpr (Shape<NWG>::NMAX > 8 * i) epi2g(&R.acc[0][4 * i], 8 * i, ep, a.Y, lane);
#define EP_EK(i) EK_##i: epikg(&R.acc[0][4 * i], 8 * i, ep);
#if DX_KP
#define EP_KGO(i) if (mode == 2) goto EK_##i;
#else
#define EP_KGO(i)
#endif

#if DX_KP
DEVI int kp_u0(const Sm& S_, int s) { return min(16, max(0, 16 * (S_.nslot - s) - S_.kl)); }
#endif
#if DX_KP
template <int NCT>
DEVI bool kp_pre(Sm& S_, const Args& a) {
  const int ct = threadIdx.x - COFF, u = ct >> 5, lane = threadIdx.x & 31, col = ct * 8;
  uint32_t m = 0u;
#pragma unroll
  for (int j = 0; j < 8 * CTK; ++j) m |= (S_.ku0[j] < 16 ? 1u : 0u) << j;
  m = __shfl_sync(0xffffffffu, m, 0);
  if (!m) return false;
  const float4 n0 = *reinterpret_cast<const float4*>(a.nw + col), n1 = *reinterpret_cast<const float4*>(a.nw + col + 4);
#pragma unroll 1
  while (m) {
    const int j = __ffs(m) - 1;
    m &= m - 1u;
    float s2 = 0.f;
    if (u >= S_.ku0[j]) {
      const float* p = g_ks + S_.kof[j] + u * 8192 + 8 * lane;
      float4 y0 = __ldcg(reinterpret_cast<const float4*>(p)), y1 = __ldcg(reinterpret_cast<const float4*>(p + 4));
#pragma unroll
      for (int h = 1; h < KQH; ++h) {
        const float4 z0 = __ldcg(reinterpret_cast<const float4*>(p + h * 4096)), z1 = __ldcg(reinterpret_cast<const float4*>(p + h * 4096 + 4));
        y0.x += z0.x; y0.y += z0.y; y0.z += z0.z; y0.w += z0.w; y1.x += z1.x; y1.y += z1.y; y1.z += z1.z; y1.w += z1.w;
      }
      uint4 o;
      o.x = pack_bf2(y0.x, y0.y); o.y = pack_bf2(y0.z, y0.w); o.z = pack_bf2(y1.x, y1.y); o.w = pack_bf2(y1.z, y1.w);
      *reinterpret_cast<uint4*>(a.Y + (size_t)S_.crow[j] * KD + col) = o;
      const float v[8] = {y0.x * n0.x, y0.y * n0.y, y0.z * n0.z, y0.w * n0.w, y1.x * n1.x, y1.y * n1.y, y1.z * n1.z, y1.w * n1.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) s2 += v[k] * v[k];
    }
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o2);
    if (lane == 0 && u >= S_.ku0[j]) S_.css[j][u] = s2;
  }
  cons_bar<NCT>();
  return true;
}
#endif
template <int NCT>
DEVI void combine_item(Sm& S_, const Args& a, int ci, int& err) {
  const int ct = threadIdx.x - COFF;
  const int t0 = ci * a.ctok, nt = min(a.T, t0 + a.ctok) - t0;
#if DX_CMB2
  static_assert(NCT * 8 == KD, "CMB2: one 8-column pass per consumer thread");
  int crow = -1;
  float twv = 0.f;
#if DX_KP
  int ku0 = 16;
#endif
  if (ct < 8 * CTK) {
    const int tt = ct >> 3, t = t0 + tt, j = ct & 7;
    if (tt < nt) {
      const int e = (int)S_.lid8[t * 8 + j];
      if ((unsigned)e < 32u) {
        int r = __popc(S_.mask[e][t >> 5] & ((1u << (t & 31)) - 1u));

#pragma unroll 1
        for (int w = 0; w < (t >> 5); ++w) r += __popc(S_.mask[e][w]);
        const int s = slot_of(S_, e, r);
        if (s < 0) {
          err = 1;
        } else {
          crow = S_.s_row0[s] + (r - S_.s_rk0[s]);
          twv = a.tw[t * 8 + j];
#if DX_KP
          ku0 = kp_u0(S_, s);
          S_.kof[ct] = (16 * (s - S_.nslot) + S_.kl) * 8192 + (r - S_.s_rk0[s]) * 256;
          if (!spin_ge(S_.cb + 128 + s, 32 - ku0)) err = 1;
#else
          if (!spin_ge(S_.cb + 128 + s, 16)) err = 1;
#endif
        }
      }
    }
    S_.crow[ct] = crow;
#if DX_KP
    S_.ku0[ct] = crow >= 0 ? ku0 : 16;
#endif
  }
  cons_bar<NCT>();
#if DX_KP
  kp_pre<NCT>(S_, a);
#endif
  {
    const int col = ct * 8;
    uint4 v[CTK][8];
#pragma unroll
    for (int tt = 0; tt < CTK; ++tt)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int row = S_.crow[8 * tt + j];
        v[tt][j] = make_uint4(0u, 0u, 0u, 0u);
        if (row >= 0) v[tt][j] = __ldcg(reinterpret_cast<const uint4*>(a.Y + (size_t)row * KD + col));
      }
    if (ct < 8 * CTK) {
      float cf = 0.f;
      if (crow >= 0) {
        float ss = 0.f;
#pragma unroll
#if DX_KP
        for (int k = 0; k < 16; ++k) ss += k < ku0 ? __ldcg(a.SSP + (size_t)crow * 16 + k) : S_.css[ct][k];
#else
        for (int k = 0; k < 16; ++k) ss += __ldcg(a.SSP + (size_t)crow * 16 + k);
#endif
        cf = twv * rsqrtf(ss * (1.f / KD) + 1e-8f);
      }
      S_.ccoef[ct] = cf;
    }
    const float4 n0 = *reinterpret_cast<const float4*>(a.nw + col);
    const float4 n1 = *reinterpret_cast<const float4*>(a.nw + col + 4);
    cons_bar<NCT>();
    float acc[CTK][8];
#pragma unroll
    for (int tt = 0; tt < CTK; ++tt)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[tt][i] = 0.f;
#pragma unroll
    for (int tt = 0; tt < CTK; ++tt)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int row = S_.crow[8 * tt + j];
        if (row >= 0) {
          const float cf = S_.ccoef[8 * tt + j];
          const uint4 vv = v[tt][j];
          acc[tt][0] += cf * bf_lo(vv.x); acc[tt][1] += cf * bf_hi(vv.x);
          acc[tt][2] += cf * bf_lo(vv.y); acc[tt][3] += cf * bf_hi(vv.y);
          acc[tt][4] += cf * bf_lo(vv.z); acc[tt][5] += cf * bf_hi(vv.z);
          acc[tt][6] += cf * bf_lo(vv.w); acc[tt][7] += cf * bf_hi(vv.w);
        }
      }
#pragma unroll
    for (int tt = 0; tt < CTK; ++tt) {
      if (tt < nt) {
        uint4 o;
        o.x = pack_bf2(acc[tt][0] * n0.x, acc[tt][1] * n0.y);
        o.y = pack_bf2(acc[tt][2] * n0.z, acc[tt][3] * n0.w);
        o.z = pack_bf2(acc[tt][4] * n1.x, acc[tt][5] * n1.y);
        o.w = pack_bf2(acc[tt][6] * n1.z, acc[tt][7] * n1.w);
        *reinterpret_cast<uint4*>(a.out + (size_t)(t0 + tt) * KD + col) = o;
      }
    }
  }
  cons_bar<NCT>();
  return;
#endif
  if (ct < 16) {
    const int tt = ct >> 3, t = t0 + tt, j = ct & 7;
    float cf = 0.f;
    int row = -1;
    if (tt < nt) {
      const int e = (int)S_.lid8[t * 8 + j];
      if ((unsigned)e < 32u) {
        int r = __popc(S_.mask[e][t >> 5] & ((1u << (t & 31)) - 1u));

#pragma unroll 1
        for (int w = 0; w < (t >> 5); ++w) r += __popc(S_.mask[e][w]);
        const int s = slot_of(S_, e, r);
        if (s < 0) {
          err = 1;
        } else {
          row = S_.s_row0[s] + (r - S_.s_rk0[s]);
          if (!spin_ge(S_.cb + 128 + s, 16)) err = 1;
          float ss = 0.f;
#pragma unroll
          for (int k = 0; k < 16; ++k) ss += __ldcg(a.SSP + (size_t)row * 16 + k);
          cf = a.tw[t * 8 + j] * rsqrtf(ss * (1.f / KD) + 1e-8f);
        }
      }
    }
    S_.ccoef[ct] = cf;
    S_.crow[ct] = row;
  }
  cons_bar<NCT>();
  for (int col = ct * 8; col < KD; col += NCT * 8) {
    float acc[2][8];
#pragma unroll
    for (int tt = 0; tt < 2; ++tt)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[tt][i] = 0.f;
#pragma unroll
    for (int tt = 0; tt < 2; ++tt)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int row = S_.crow[8 * tt + j];
        if (row >= 0) {
          const float cf = S_.ccoef[8 * tt + j];
          const uint4 v = __ldcg(reinterpret_cast<const uint4*>(a.Y + (size_t)row * KD + col));
          acc[tt][0] += cf * bf_lo(v.x); acc[tt][1] += cf * bf_hi(v.x);
          acc[tt][2] += cf * bf_lo(v.y); acc[tt][3] += cf * bf_hi(v.y);
          acc[tt][4] += cf * bf_lo(v.z); acc[tt][5] += cf * bf_hi(v.z);
          acc[tt][6] += cf * bf_lo(v.w); acc[tt][7] += cf * bf_hi(v.w);
        }
      }
    const float4 n0 = *reinterpret_cast<const float4*>(a.nw + col);
    const float4 n1 = *reinterpret_cast<const float4*>(a.nw + col + 4);
#pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      if (tt < nt) {
        uint4 o;
        o.x = pack_bf2(acc[tt][0] * n0.x, acc[tt][1] * n0.y);
        o.y = pack_bf2(acc[tt][2] * n0.z, acc[tt][3] * n0.w);
        o.z = pack_bf2(acc[tt][4] * n1.x, acc[tt][5] * n1.y);
        o.w = pack_bf2(acc[tt][6] * n1.z, acc[tt][7] * n1.w);
        *reinterpret_cast<uint4*>(a.out + (size_t)(t0 + tt) * KD + col) = o;
      }
    }
  }
  cons_bar<NCT>();
}

template <int NWG>
__global__ void __launch_bounds__(DX_LB ? DX_LB : 128 * NWG + 32 * PWW, 1) dx_moe(const __grid_constant__ Args a) {
  constexpr int NMAX = Shape<NWG>::NMAX, RC = Shape<NWG>::RC, PR = Shape<NWG>::PR;
  constexpr int NCW = 4 * NWG, NCT = 128 * NWG, NTH = NCT + 32 * PWW;
  extern __shared__ __align__(1024) uint8_t dsm[];
  __shared__ Sm S_;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t s0 = smem_u32(dsm);
  const uint32_t base = (s0 + 1023u) & ~1023u;
  const uint32_t bring = base, aring = base + BRING;
  if (tid == 0) stamp(a, 0);
  if (tid == 32) {
    prefetch_l2(reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(a.lsp) & ~(uintptr_t)15), 16u);
    prefetch_l2(a.ctr, blockIdx.x == 0 ? 3072u : 16u);
  }
  if (tid == 0) {
    for (int s = 0; s < SA; ++s) { mbar_init(smem_u32(&S_.afull[s]), DX_CFULL ? 2u : 1u); mbar_init(smem_u32(&S_.aempty[s]), (uint32_t)NCW); }
    for (int s = 0; s < SB; ++s) { mbar_init(smem_u32(&S_.bfull[s]), 1u); mbar_init(smem_u32(&S_.bempty[s]), (uint32_t)NCW); }
    for (int d = 0; d < FD; ++d) {
      mbar_init(smem_u32(&S_.ifull[d]), 1u);
      mbar_init(smem_u32(&S_.iempty[d]), (uint32_t)NCW + 1u + (DX_HE ? 1u : 0u));
      mbar_init(smem_u32(&S_.hfull[d]), (uint32_t)NCW);
    }
    {
      mbar_init(smem_u32(&S_.gdone), 1u);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 32 * (TM / 32); i += NTH) (&S_.mask[0][0])[i] = 0u;
  if (tid < 32) S_.cnt[tid] = 0;
  if (tid < 3) { S_.pft[tid] = 0ull; S_.pfn[tid] = 0; S_.pfk[tid] = 0; }
  __syncthreads();
  griddep_wait();
  route<NMAX, NTH>(S_, a);
  if (tid == 0) for (int i = blockIdx.x; i < 256; i += gridDim.x) S_.cbo[i] = 0;
  if (tid == 0) stamp(a, 1);
  int err = 0;
  const int NS = S_.nslot;
#if DX_KP
  const int KL = S_.kl;
#else
  const int KL = 0;
#endif
  const int IG = 48 * NS + KL;
  const int NC = (a.T + a.ctok - 1) / a.ctok;
  const int Itot = IG + NC;
  const int pw = PWW == 4 ? warp : warp - NCW;
  if (PWW == 4 ? warp >= 4 : warp < NCW) goto CONS_;
  {
    if constexpr (!DX_LB && SMR) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(PR));
    if (pw == 0 && lane == 0) {
      uint32_t sa = 0, pa = 0;
      int tt = 0;
      unsigned long long pw = 0ull;
      if (!mbar_wait(smem_u32(&S_.gdone), 0u)) err = 1;
      int it = atomicAdd(S_.cb + 0, 1);
      for (int k = 0;; ++k) {
        const int d = k % FD;
        if (k >= FD && !mbar_wait(smem_u32(&S_.iempty[d]), (uint32_t)(((k / FD) - 1) & 1))) err = 1;
        *(volatile int*)&S_.fifo[d] = it < Itot ? it : -1;
        mbar_arrive(smem_u32(&S_.ifull[d]));
        if (it >= Itot) break;
        if (it >= IG && !mbar_wait(smem_u32(&S_.iempty[d]), (uint32_t)((k / FD) & 1))) err = 1;
        const int nxt = atomicAdd(S_.cb + 0, 1);
        if (it < IG) {
          int mode, s, u, h, pr;
          item_dec(S_, it, NS, KL, mode, s, u, h, pr);
          const int e = S_.s_e[s];
          const uint8_t* src = mode == 0 ? a.A13 + (size_t)(e * 32 + u) * NCH * CHB
                                         : a.A2 + ((size_t)(e * 16 + u) * NCH + (size_t)h * (NCH / 2)) * CHB;
          const int sci = sc_of(S_.s_n[s]);
          const int nst = (mode == 2 ? NCH / 2 : NCH) / sci;
#pragma unroll 1
          for (int t = 0; t < nst; ++t) {
            if (tt >= SA && !mbar_wait(smem_u32(&S_.aempty[sa]), pa ^ 1u)) err = 1;
            mbar_expect_tx(smem_u32(&S_.afull[sa]), sci * CHB);
            bulk_g2s_ef(aring + sa * (SC * CHB), src + (size_t)t * (sci * CHB), sci * CHB, smem_u32(&S_.afull[sa]),
                        pol_evict_first());
            if (++sa == (uint32_t)SA) { sa = 0; pa ^= 1u; }
            ++tt;
          }
        }
        it = nxt;
      }
      if (a.pfn > 0) {
        const int share = (a.pfn + (int)gridDim.x - 1) / (int)gridDim.x;
        int i = atomicAdd(S_.cb + 200, share);

#pragma unroll 1
        for (int k2 = 0; k2 < share && i < a.pfn; ++k2, ++i)
          prefetch_l2(a.pfb + (size_t)a.pfr[2 * i] * 16u, a.pfr[2 * i + 1]);
      }
      if (err) atomicOr(a.ctr + 3, 1);
    } else if (pw == 1 && lane == 0) {
      bool gat = false;
      int bt = 0;
      uint32_t sb = 0, pb = 0;
      for (int k = 0;; ++k) {
        const int d = k % FD;
        if (!mbar_wait(smem_u32(&S_.ifull[d]), (uint32_t)((k / FD) & 1))) { err = 1; break; }
        const int it = *(volatile int*)&S_.fifo[d];
        if (it < 0) break;
        if (it < IG) {
          int mode, s, u, h, pr;
          item_dec(S_, it, NS, KL, mode, s, u, h, pr);
          (void)u; (void)pr;
          const int N = S_.s_n[s];
          const int sci = sc_of(N);
          const int nst = (mode == 2 ? NCH / 2 : NCH) / sci;
          const uint8_t* srcb;
          if (mode == 0) {
            if (!gat) {
              if (!spin_ge(S_.cb + 1, (int)gridDim.x)) err = 1;
              fence_proxy_async();
              gat = true;
            }
            srcb = a.XB + (size_t)S_.s_row0[s] * 8192u;
          } else {
            if (!spin_ge(S_.cb + 64 + s, 32)) err = 1;
            fence_proxy_async();
            srcb = a.IB + (size_t)S_.s_row0[s] * 8192u + (size_t)h * (NCH / 2) * (size_t)N * 128u;
          }
          const uint32_t stg = (uint32_t)sci * (uint32_t)N * 128u;
#pragma unroll 1
          for (int t = 0; t < nst; ++t) {
            if (bt >= SB && !mbar_wait(smem_u32(&S_.bempty[sb]), pb ^ 1u)) err = 1;
            mbar_expect_tx(smem_u32(DX_CFULL ? &S_.afull[sb] : &S_.bfull[sb]), stg);
            bulk_g2s(bring + sb * BSTG, srcb + (size_t)t * stg, stg, smem_u32(DX_CFULL ? &S_.afull[sb] : &S_.bfull[sb]));
            if (++sb == (uint32_t)SB) { sb = 0; pb ^= 1u; }
            ++bt;
          }
        }
        mbar_arrive(smem_u32(&S_.iempty[d]));
      }
      if (err) atomicOr(a.ctr + 3, 1);
    } else if (DX_HE && (PWW >= 3 ? (pw == 2 && lane == 0) : (pw == 0 && lane == 16))) {
      for (int k = 0;; ++k) {
        const int d = k % FD;
        const uint32_t ph = (uint32_t)((k / FD) & 1);
        if (!mbar_wait(smem_u32(&S_.ifull[d]), ph)) { err = 1; break; }
        const int it = *(volatile int*)&S_.fifo[d];
        if (it < 0) break;
        if (it < IG) {
          if (!mbar_wait(smem_u32(&S_.hfull[d]), ph)) err = 1;
          int mode, s, u, h, pr;
          item_dec(S_, it, NS, KL, mode, s, u, h, pr);
#if DX_KP
          {
#else
          if (mode != 2 || *(volatile int*)&S_.hrel[d]) {
#endif
            __threadfence();
            red_rel_add(S_.cb + (mode == 0 ? 64 : 128) + s, 1);
          }
        }
        mbar_arrive(smem_u32(&S_.iempty[d]));
      }
      if (err) atomicOr(a.ctr + 3, 1);
    }
    return;
  }
  CONS_:
  gather(S_, a, warp - CWOFF, NCW);
  cons_bar<NCT>();
  if (tid == COFF) { __threadfence(); red_rel_add(S_.cb + 1, 1); stamp(a, 2); mbar_arrive(smem_u32(&S_.gdone)); }
  if constexpr (!DX_LB && SMR) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RC));
  uint32_t sa = 0, pa = 0, sb = 0, pb = 0;
  Regs<NWG> R;
  unsigned long long pf[3] = {0ull, 0ull, 0ull};
  int first = 1, firstc = 1;
  for (int k = 0;; ++k) {
    const int d = k % FD;
    if (!mbar_wait_c(smem_u32(&S_.ifull[d]), (uint32_t)((k / FD) & 1))) { err = 1; break; }
    const int it = *(volatile int*)&S_.fifo[d];
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&S_.iempty[d]));
    if (uni_any(it < 0)) break;
    if (first && tid == COFF) { stamp(a, 3); first = 0; }
    if (uni_any(it < IG)) {
      int mode, s, u, h, pr;
      item_dec(S_, it, NS, KL, mode, s, u, h, pr);
      (void)h;
      const int mpr = mode == 2 ? pr : -1;
      Ep ep;
      const unsigned long long ti = 0ull;
      const int wd_ = S_.s_n[s];
#if DX_CMB2
      static_assert(!w_ok(72) && !w_ok(80) && !w_ok(88) && !w_ok(96), "a width this tree does not serve");
      if (uni_any(wd_ > 16)) {
        if (uni_any(wd_ > 32)) {
          if (uni_any(wd_ == 64)) { if constexpr ((WMASK & 8) != 0) { gemm_item<NWG, 2, 0>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 64, ep); if (mode == 0) goto E13_7; goto E2_7; } }
          else if (uni_any(wd_ == 56)) { if constexpr (w_ok(56)) { gemm_item<NWG, 1, 1, false, 0, 1>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 56, ep); if (mode == 0) goto E13_6; goto E2_6; } }
          else if (uni_any(wd_ == 48)) { if constexpr ((WMASK & 4) != 0) { gemm_item<NWG, 1, 1>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 48, ep); if (mode == 0) goto E13_5; goto E2_5; } }
          else if (uni_any(wd_ == 40)) { if constexpr (w_ok(40)) { gemm_item<NWG, 1, 0, false, 0, 1>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 40, ep); if (mode == 0) goto E13_4; goto E2_4; } }
        }
        else if (uni_any(wd_ == 32)) { if constexpr ((WMASK & 2) != 0) { gemm_item<NWG, 1, 0, (DX_MMA & 2) != 0>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 32, ep); if (mode == 0) goto E13_3; goto E2_3; } }
        else if (uni_any(wd_ == 24)) { if constexpr (w_ok(24)) { gemm_item<NWG, 0, 1, (DX_MMA & 4) != 0, 0, 1>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 24, ep); if (mode == 0) goto E13_2; goto E2_2; } }
      }
      else if (uni_any(wd_ == 16)) { if constexpr ((WMASK & 1) != 0) { gemm_item<NWG, 0, 1, (DX_MMA & 1) != 0>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 16, ep); if (mode == 0) goto E13_1; EP_KGO(1) goto E2_1; } }
      else if (uni_any(wd_ == 8)) { if constexpr (DX_N8 != 0) { gemm_item<NWG, 0, 0, DX_N8 == 2, 1>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 8, ep); if (mode == 0) goto E13_0; EP_KGO(0) goto E2_0; } }
#else
      static_assert(!w_ok(72) && !w_ok(80) && !w_ok(88), "a width this tree does not serve");
      if (uni_any(wd_ > 16)) {
        if (uni_any(wd_ > 24)) {
          if (uni_any(wd_ == 48)) { if constexpr ((WMASK & 4) != 0) { gemm_item<NWG, 1, 1>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 48, ep); if (mode == 0) goto E13_5; goto E2_5; } }
          else if (uni_any(wd_ == 40)) { if constexpr (w_ok(40)) { gemm_item<NWG, 1, 0, false, 0, 1>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 40, ep); if (mode == 0) goto E13_4; goto E2_4; } }
          else if (uni_any(wd_ == 32)) { if constexpr ((WMASK & 2) != 0) { gemm_item<NWG, 1, 0, (DX_MMA & 2) != 0>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 32, ep); if (mode == 0) goto E13_3; goto E2_3; } }
          else if (uni_any(wd_ == 56)) { if constexpr (w_ok(56)) { gemm_item<NWG, 1, 1, false, 0, 1>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 56, ep); if (mode == 0) goto E13_6; goto E2_6; } }
          else if (uni_any(wd_ == 64)) { if constexpr ((WMASK & 8) != 0) { gemm_item<NWG, 2, 0>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 64, ep); if (mode == 0) goto E13_7; goto E2_7; } }
          else if (uni_any(wd_ == 96)) { if constexpr ((WMASK & 32) != 0) { gemm_item<NWG, 3, 0>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 96, ep); if (mode == 0) goto E13_11; goto E2_11; } }
        }
        else if (uni_any(wd_ == 24)) { if constexpr (w_ok(24)) { gemm_item<NWG, 0, 1, (DX_MMA & 4) != 0, 0, 1>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 24, ep); if (mode == 0) goto E13_2; goto E2_2; } }
      }
      else if (uni_any(wd_ == 16)) { if constexpr ((WMASK & 1) != 0) { gemm_item<NWG, 0, 1, (DX_MMA & 1) != 0>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 16, ep); if (mode == 0) goto E13_1; EP_KGO(1) goto E2_1; } }
      else if (uni_any(wd_ == 8)) { if constexpr (DX_N8 != 0) { gemm_item<NWG, 0, 0, DX_N8 == 2, 1>(S_, a, mode, s, u, aring, bring, sa, pa, sb, pb, err, R, d, pf, mpr); ep_pre(S_, a, mode, s, u, d, 8, ep); if (mode == 0) goto E13_0; EP_KGO(0) goto E2_0; } }
#endif
      goto EP_DONE;
      EP_E13(15) EP_E13(14) EP_E13(13) EP_E13(12) EP_E13(11) EP_E13(10) EP_E13(9) EP_E13(8)
      EP_E13(7) EP_E13(6) EP_E13(5) EP_E13(4) EP_E13(3) EP_E13(2) EP_E13(1) EP_E13(0)
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&S_.hfull[d]));
      goto EP_DONE;
      EP_E2(15) EP_E2(14) EP_E2(13) EP_E2(12) EP_E2(11) EP_E2(10) EP_E2(9) EP_E2(8)
      EP_E2(7) EP_E2(6) EP_E2(5) EP_E2(4) EP_E2(3) EP_E2(2) EP_E2(1) EP_E2(0)
      cons_bar<NCT>();
      {
        const int ct = tid - COFF;
        if (ct < S_.s_n[s]) {
          float v = 0.f;
#pragma unroll
          for (int w = 0; w < NCW; ++w) v += S_.red[w][ct];
          a.SSP[(size_t)(ep.row0 + ct) * 16 + u] = v;
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&S_.hfull[d]));
#if DX_KP
      goto EP_DONE;
      EP_EK(1) EP_EK(0)
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&S_.hfull[d]));
#endif
      EP_DONE:
      if ((DX_KP ? mode >= 1 : mode == 1) && tid == COFF && it == IG - 1) stamp(a, 5);
    } else {
      if (tid == COFF && it == IG) stamp(a, 6);
      if (firstc && tid == COFF) { stamp(a, 7); firstc = 0; }
      combine_item<NCT>(S_, a, it - IG, err);
    }
  }
  if (err) atomicOr(a.ctr + 3, 1);
  cons_bar<NCT>();
  if (tid == COFF) {
    stamp(a, NST - 1);
    atomicAdd(a.ctr + 2, 1);
  }
}
}

static int g_smem = 0;
#if DX_KP
static int g_kr = 0;
#endif
static struct { const void* b; const void* r; int n, q; } g_pf = {nullptr, nullptr, 0, 0};
extern "C" {
int dx_setup() {
  g_smem = (int)(dx::ARING + dx::BRING + 1024);
  cudaError_t e = cudaFuncSetAttribute(dx::dx_moe<DX_NWG>, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem);
  return (int)e;
}
int dx_attrs(int v, int* out) {
  cudaFuncAttributes fa;
  (void)v;
  cudaError_t e = cudaFuncGetAttributes(&fa, dx::dx_moe<DX_NWG>);
  out[0] = fa.numRegs; out[1] = (int)fa.localSizeBytes; out[2] = (int)fa.sharedSizeBytes; out[3] = g_smem;
  return (int)e;
}
int dx_launch3(int v, const void* A13, const void* A2, const void* gs13, const void* gs2, const void* nw, const void* x,
               const void* lid, const void* tw, void* XB, void* IB, void* Y, void* SSP, void* ctr, void* out, void* st,
               int T, int grid, int pdl, void* stream, const void* psq, const void* pnw, float peps, int pnft,
               const void* lsp);
int dx_launch(int v, const void* A13, const void* A2, const void* gs13, const void* gs2, const void* nw, const void* x,
              const void* lid, const void* tw, void* XB, void* IB, void* Y, void* SSP, void* ctr, void* out, void* st,
              int T, int grid, int pdl, void* stream, const void* psq, const void* pnw, float peps, int pnft) {
  return dx_launch3(v, A13, A2, gs13, gs2, nw, x, lid, tw, XB, IB, Y, SSP, ctr, out, st, T, grid, pdl, stream, psq, pnw,
                    peps, pnft, nullptr);
}
int dx_launch3(int v, const void* A13, const void* A2, const void* gs13, const void* gs2, const void* nw, const void* x,
               const void* lid, const void* tw, void* XB, void* IB, void* Y, void* SSP, void* ctr, void* out, void* st,
               int T, int grid, int pdl, void* stream, const void* psq, const void* pnw, float peps, int pnft,
               const void* lsp) {
  if (DX_GID && lsp == nullptr) return -4;
  if (T < 1 || T > dx::TM) return -2;
  if (psq != nullptr && (pnw == nullptr || pnft != 64)) return -3;
  dx::Args a;
  a.A13 = (const uint8_t*)A13; a.A2 = (const uint8_t*)A2; a.gs13 = (const float*)gs13; a.gs2 = (const float*)gs2;
  a.nw = (const float*)nw; a.x = (const uint16_t*)x; a.lid = (const int*)lid; a.tw = (const float*)tw;
  a.XB = (uint8_t*)XB; a.IB = (uint8_t*)IB; a.Y = (uint16_t*)Y; a.SSP = (float*)SSP; a.ctr = (int*)ctr;
  a.out = (uint16_t*)out; a.st = (unsigned long long*)st; a.T = T; a.ctok = T > 128 ? 2 : 1;

  a.psq = (const float*)psq; a.pnw = (const float*)pnw; a.peps = peps; a.pnft = pnft; a.lsp = (const int*)lsp;
  a.pfb = (const uint8_t*)g_pf.b; a.pfr = (const uint32_t*)g_pf.r; a.pfn = g_pf.b != nullptr ? g_pf.n : 0; a.pfq = g_pf.q;
#if DX_KP
  a.kr = g_kr;
#endif
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  (void)v;
  cfg.blockDim = dim3(128 * DX_NWG + 32 * DX_PWW);
  cfg.dynamicSmemBytes = g_smem;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, dx::dx_moe<DX_NWG>, a);
  if (e != cudaSuccess) { (void)cudaGetLastError(); return (int)e; }
  return 0;
}
#if DX_KP
int dx_kp(int kr) { g_kr = kr; return dx::KPMAX; }
#endif
int dx_launch5(int v, const void* A13, const void* A2, const void* gs13, const void* gs2, const void* nw, const void* x,
               const void* lid, const void* tw, void* XB, void* IB, void* Y, void* SSP, void* ctr, void* out, void* st,
               int T, int grid, int pdl, void* stream, const void* psq, const void* pnw, float peps, int pnft,
               const void* lsp, const void* pfb, const void* pfr, int pfn, int pfq) {
  g_pf.b = pfb; g_pf.r = pfr; g_pf.n = pfn; g_pf.q = pfq;
  const int rc = dx_launch3(v, A13, A2, gs13, gs2, nw, x, lid, tw, XB, IB, Y, SSP, ctr, out, st, T, grid, pdl, stream, psq,
                            pnw, peps, pnft, lsp);
  g_pf.b = nullptr; g_pf.r = nullptr; g_pf.n = 0; g_pf.q = 0;
  return rc;
}
}
"""


CT128X_DEFS = {128: {'DX_NWG': 4, 'DX_WMASK': 15, 'DX_MMA': 1, 'DX_NATIVE': 1, 'DX_SU': 4, 'DX_PROF': 0, 'DX_HE': 1, 'DX_SC': 4, 'DX_CFULL': 1, 'DX_ARING_KB': 108, 'DX_BRING_KB': 96, 'DX_PE': 1, 'DX_N8': 2, 'DX_KG': 1, 'DX_CQ1': 1, 'DX_AWG': 1, 'DX_EF': 1, 'DX_NAB1': 14, 'DX_CV': 1, 'DX_RST': 1, 'DX_SPLIT': 1, 'DX_XW': 7, 'DX_RT2': 1, 'DX_GID': 1, 'DX_EPO': 1, 'DX_CMB2': 1, 'DX_EW': 3, 'DX_EBR': 1, 'DX_EAR': 1, 'DX_WDH': 1, 'DX_UPF': 1, 'DX_KP': 1, 'DX_KQ': 2}, 256: {'DX_NWG': 4, 'DX_WMASK': 47, 'DX_MMA': 1, 'DX_NATIVE': 1, 'DX_SU': 4, 'DX_PROF': 0, 'DX_HE': 1, 'DX_SC': 4, 'DX_CFULL': 1, 'DX_ARING_KB': 108, 'DX_BRING_KB': 96, 'DX_PE': 1, 'DX_N8': 2, 'DX_KG': 1, 'DX_CQ1': 1, 'DX_AWG': 1, 'DX_EF': 1, 'DX_NAB1': 14, 'DX_CV': 1, 'DX_RST': 1, 'DX_HS': 1, 'DX_XW': 7, 'DX_RT2': 1, 'DX_GID': 1, 'DX_EPO': 1, 'DX_EW': 3, 'DX_EWL': 2, 'DX_EBR': 1, 'DX_EAR': 1, 'DX_UPF': 1}}


PLKX_TMAX = 320


CT128X_DEFS[PLKX_TMAX] = dict(CT128X_DEFS[256], DX_TMAX=PLKX_TMAX)


_PLKX_SEEN = set()


CT128X = {"lib": {}, "why": None, "builder": {}, "ctr": {}, "calls": 0, "a2": 0, "gid": 0, "ls0": None}


_ct128x_setup0 = _plk_setup


_ct128x_prep0 = MOE_FAMILIES["plk"]["prep"]


_ct128x_nolid0 = MOE_FAMILIES["plk"].get("no_lid")


def _ct128x_build(b):
	from torch.utils.cpp_extension import load_inline
	bdir = tempfile.mkdtemp(prefix=f"okc_ct128x_{b}_")
	src = "".join(f"#define {k} {v}\n" for k, v in CT128X_DEFS[b].items()) + CT128X_CUDA_SRC
	kw = dict(name=f"okc_ct128x_67c0c1909fd4_{b}", cpp_sources="", cuda_sources=src, extra_cflags=["-O2"],
		extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
		build_directory=bdir, verbose=False, is_python_module=False, with_cuda=True)
	try:
		return load_inline(no_implicit_headers=True, **kw)
	except TypeError:
		return load_inline(**kw)


class _Ct128xBuilder:
	def __init__(self, b):
		self.b = b
		self.res, self.err, self.secs = None, None, None
		self.thread = threading.Thread(target=self._work, daemon=True)
		self.thread.start()

	def _work(self):
		t = time.perf_counter()
		try:
			self.res = _ct128x_build(self.b)
		except BaseException as e:
			self.err = e
		self.secs = time.perf_counter() - t


def _plk_setup(state, weights):
	_ct128x_setup0(state, weights)
	for b in CT128X_DEFS:
		if b not in CT128X["builder"]:
			CT128X["builder"][b] = _Ct128xBuilder(b)
		CT128X["ctr"][b] = torch.zeros(1024, dtype=torch.int32, device=state["dev"])
	if CT128X["ls0"] is None:
		CT128X["ls0"] = torch.zeros(1, dtype=torch.int32, device=state["dev"])


def _ct128x_load1(b, bld, wait_s):
	bld.thread.join(max(0.0, wait_s))
	if bld.thread.is_alive() or bld.res is None:
		CT128X["why"] = (f"{b}: build running" if bld.thread.is_alive()
			else f"{b}: build {type(bld.err).__name__}: {_err_text(bld.err)[:300]}")
		print(f"[ct128x] not available: {CT128X['why']}", flush=True)
		return None
	try:
		lib = ctypes.CDLL(bld.res)
		v, i = ctypes.c_void_p, ctypes.c_int
		lib.dx_launch3.argtypes = [i] + [v] * 15 + [i, i, i, v] + [v, v, ctypes.c_float, i, v]
		lib.dx_launch3.restype = i
		lib.dx_launch5.argtypes = [i] + [v] * 15 + [i, i, i, v] + [v, v, ctypes.c_float, i, v] + [v, v, i, i]
		lib.dx_launch5.restype = i
		lib.dx_setup.restype = i
		lib.dx_attrs.argtypes = [i, v]
		lib.dx_attrs.restype = i
		rc = lib.dx_setup()
		if CT128X_DEFS[b].get("DX_KP"):
			lib.dx_kp.argtypes = [i]
			lib.dx_kp(CT128X_KR[b])
		a = (ctypes.c_int * 4)()
		rc2 = lib.dx_attrs(0, a)
		if rc != 0 or rc2 != 0 or a[1] != 0:
			raise RuntimeError(f"setup rc {rc} attrs rc {rc2} regs {a[0]} local {a[1]}")
		print(f"[ct128x] {b} built in {bld.secs:.0f}s: regs {a[0]} local {a[1]} static {a[2]} dyn {a[3]} "
			f"defs {CT128X_DEFS[b]}", flush=True)
	except Exception as e:
		CT128X["why"] = f"{b}: load {type(e).__name__}: {_err_text(e)[:300]}"
		print(f"[ct128x] load failed: {CT128X['why']}", flush=True)
		return None
	return lib


def _plk_lib(wait_s: float = 200.0):
	if _PLK["lib"] is not None or _PLK["why"] is not None:
		return _PLK["lib"]
	if not CT128X["builder"]:
		return None
	libs = {}
	for b, bld in sorted(CT128X["builder"].items()):
		lib = _ct128x_load1(b, bld, wait_s)
		if lib is None and b > 256:
			print(f"[plk] the {b} build is off ({CT128X['why']}): T 257-{b} keep the ROB split", flush=True)
			CT128X["why"] = None
			continue
		if lib is None:
			_PLK["why"] = CT128X["why"]
			print(f"[plk] not available: {_PLK['why']} (no e54: buckets 128 / 256 fall to stage D's next exact candidate)",
				flush=True)
			return None
		libs[b] = lib
	if {b for b in libs if b <= 256} != {b for b in CT128X_DEFS if b <= 256}:
		_PLK["why"] = f"builds {sorted(libs)} != {sorted(CT128X_DEFS)}"
		return None
	CT128X["lib"] = libs
	_PLK["lib"] = libs
	_PLK["info"] = {"ct128x": sorted(libs)}
	return libs


def _ct128x_gid_lib(tokens):
	if tokens < 33 or tokens > PLKX_TMAX or not CT128X["lib"]:
		return None
	b = 128 if tokens <= 128 else 256 if tokens <= 256 else PLKX_TMAX
	return CT128X["lib"].get(b) if CT128X_DEFS.get(b, {}).get("DX_GID") else None


CT128X_KR = {128: 264}


CT128X_UPF = {128: [8, 0], 256: [16, 0]}


CT128X["upf"] = {}


def _ct128x_upf(state, b):
	cfgu = CT128X_UPF.get(b)
	if not cfgu or not CT128X_DEFS[b].get("DX_UPF"):
		return None
	ent = state.get("plan", {}).get(("unpooler", b))
	key = (b, id(ent))
	hit = CT128X["upf"].get(b)
	if hit is not None and hit[0] == key:
		return hit[1]
	if torch.cuda.is_current_stream_capturing() or ent is None or ent.get("kind") != "bp":
		return hit[1] if hit is not None else None
	swap, ba, bb, bk, split, stages, warps, rp = ent["cfg"]
	n, k = ent["n"], ent["k"]
	bw = ba if swap else bb
	nwt, KB = n // bw, k // bk
	kbb = bw * bk * 2
	P = min(int(cfgu[0]), KB)
	base = ent["w_src"].base
	if rp:
		rng = [(((i * KB + kb) * kbb) // 16, kbb) for kb in range(P) for i in range(nwt)]
	else:
		rng = [(((i * bw + r) * k * 2) // 16, P * bk * 2) for i in range(nwt) for r in range(bw)]
	t = torch.tensor(rng, dtype=torch.int32, device=state["dev"]).contiguous()
	val = (base, t, len(rng), int(cfgu[1]))
	CT128X["upf"][b] = (key, val)
	print(f"[ct128d] upf {b}: unpooler cfg {ent['cfg']} P {P} ranges {len(rng)} "
		f"{sum(x[1] for x in rng) / 2**20:.1f} MB q {cfgu[1]}", flush=True)
	return val


def _plk_no_lid(state, topk_ids, local_start, tokens: int) -> bool:
	if (_ct128x_gid_lib(tokens) is not None and isinstance(topk_ids, torch.Tensor) and topk_ids.is_cuda
		and topk_ids.dtype == torch.int32 and topk_ids.is_contiguous() and tuple(topk_ids.shape) == (tokens, TOP_K)
		and isinstance(local_start, torch.Tensor) and local_start.is_cuda and local_start.dtype == torch.int32
		and local_start.numel() == 1 and local_start.is_contiguous()):
		return True
	return bool(_ct128x_nolid0 is not None and _ct128x_nolid0(state, topk_ids, local_start, tokens))


def _plk_prep(state, topk_ids, local_ids, local_start, tokens: int, cfg):
	if local_ids is None:
		return ("gid", topk_ids, local_start)
	return _ct128x_prep0(state, topk_ids, local_ids, local_start, tokens, cfg)


def _plk_compute(state, x, topk_weights, p, cfg):
	if isinstance(p[0], str):
		_, ids, lsp = p
	else:
		(ids,) = p
		lsp = None
	tokens = ids.shape[0]
	b = 128 if tokens <= 128 else 256 if tokens <= 256 else PLKX_TMAX
	lib = CT128X["lib"].get(b) if CT128X["lib"] else None
	if lib is None or tokens < 33 or tokens > PLKX_TMAX:
		raise RuntimeError(f"ct128x: no build serves T {tokens}")
	gid = bool(CT128X_DEFS[b].get("DX_GID"))
	if gid and lsp is None:
		lsp = CT128X["ls0"]
	if not gid and lsp is not None:
		ids, lsp = _local_ids(state, ids, lsp, b), None
	pk = state["plk"]
	if x.dtype != torch.bfloat16 or tuple(x.shape) != (tokens, CM_DIM):
		raise ValueError("ct128x moe: x must be BF16 [33 <= T <= 320, 4096]")
	if not x.is_contiguous() or x.data_ptr() % 16:
		x = x.contiguous().clone()
	tw = topk_weights.to(torch.float32).contiguous()
	lid = ids.contiguous()
	out = torch.empty((tokens, CM_DIM), dtype=torch.bfloat16, device=x.device)
	P = lambda t_: ctypes.c_void_p(t_.data_ptr())
	a2 = _A2["x"]
	_A2["x"] = None
	if a2 is not None and a2[0] == x.data_ptr():
		a2x = (P(a2[1]), P(state["rmsn"]["w"]), float(state["rmsn"]["eps"]), int(a2[2]))
		CT128X["a2"] += 1
	else:
		a2x = (None, None, 0.0, 0)
	if gid:
		CT128X["gid"] += 1
	upf = _ct128x_upf(state, b)
	pfx = (P(upf[0]), P(upf[1]), upf[2], min(upf[3], int(pk["sms"]))) if upf is not None else (None, None, 0, 0)
	if upf is not None:
		CT128X["upfn"] = CT128X.get("upfn", 0) + 1
	rc = lib.dx_launch5(0, P(pk["A13"]), P(pk["A2"]), P(pk["gs13"]), P(pk["gs2"]), P(pk["nw"]), P(x), P(lid), P(tw),
		P(pk["XB"]), P(pk["IB"]), P(pk["Y"]), P(pk["SSP"]), P(CT128X["ctr"][b]), P(out), None,
		tokens, pk["sms"], int(PLK_ENG_PDL), ctypes.c_void_p(_cm_stream()), *a2x,
		(P(lsp) if gid else None), *pfx)
	if rc != 0:
		raise RuntimeError(f"ct128x launch failed with CUDA error {rc}")
	CT128X["calls"] += 1
	if CT128X["calls"] in (1, 2, 1000):
		print(f"[ct128x] served T {tokens} by the {b} build (call {CT128X['calls']}, a2 {CT128X['a2']}, "
			f"gid {CT128X['gid']}, upf {CT128X.get('upfn', 0)})", flush=True)
	return out


MOE_FAMILIES["plk"]["setup"] = _plk_setup


MOE_FAMILIES["plk"]["compute"] = _plk_compute


MOE_FAMILIES["plk"]["prep"] = _plk_prep


MOE_FAMILIES["plk"]["no_lid"] = _plk_no_lid


print(f"[ct128x] block registered (e54 retired): plk at T 33-320 (the {PLKX_TMAX} build: T 257-320) -> ct128x "
	f"(defs {CT128X_DEFS})", flush=True)


CT32X_CUDA_SRC = r"""#include <cuda_runtime.h>
#include <stdint.h>

namespace ct32a {
#define DEVI static __device__ __forceinline__

constexpr int NE = 32;
constexpr int KD = 4096;
constexpr int NCH = 64;
constexpr int NMT = 8;
constexpr int KH = 2;
constexpr int NCW = NMT * KH;
constexpr int SIGW = NCW + 1;
constexpr int NWARP = NCW + 2;
constexpr int NTH = 32 * NWARP;
constexpr int SK = 8;
constexpr int SKW = SK / KH;
constexpr int NKS = NCH / SK;
constexpr int CODE_B = SK * 512;
constexpr int SC_B = 512;
constexpr int OFF_SC = NMT * CODE_B;
constexpr int OFF_B = OFF_SC + NMT * SC_B;
constexpr int TGM = 32;
constexpr int NTM = TGM / 8;
constexpr int BROW = SK * 128 + 16;
static __host__ __device__ __forceinline__ int tg_of(int T) { return T > 16 ? 32 : 16; }
static __host__ __device__ __forceinline__ int stage_bytes(int T) { return OFF_B + tg_of(T) * BROW; }
static __host__ __device__ __forceinline__ int part_bytes(int T) { return NMT * (tg_of(T) / 8) * 4 * 32 * 4; }
constexpr int MT13 = 512, MT2 = 256;
constexpr int I13 = MT13 / NMT, I2 = MT2 / NMT;
constexpr int MAXST = 4;
constexpr int LMAX = 256;
constexpr int NSS = I2;
constexpr int C13 = 0, C2 = 32, CEXIT = 64, CCLAIM = 65;
constexpr int QD = 4;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float POST_EPS = 1e-8f;
constexpr unsigned SPIN_CAP = 1u << 24;
static_assert(SKW == 4 && NTM == 4, "v16 layout");

struct Tail {
  unsigned long long full[MAXST];
  unsigned long long empty[MAXST];
  unsigned long long idone[2];
  unsigned long long ifree[2];
  unsigned long long qfull[QD];
  int q[QD];
  int misc[16];
  float cf[8];
  int tab[8][32];
  int tlp[LMAX];
  uint16_t pair[LMAX];
  float ssw[2][NMT][TGM];
};
enum { T_EX = 0, T_CNT, T_OFF, T_GE, T_I13, T_I2, T_EIDX, T_MASK };
enum { MS_E = 0, MS_L, MS_N13, MS_N2, MS_LS };

struct Args {
  const uint4* r13; const float* gs13;
  const uint4* r2; const float* gs2;
  const uint16_t* x;
  const int* ids;
  const float* tw;
  const int* lsp;
  const float* nw;
  uint16_t* inter;
  uint16_t* y;
  float* ssp;
  int* cnt;
  int* err;
  uint16_t* out;
  unsigned long long* st;
  int T;
  int nst;
  int flags;
};

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
DEVI bool mbar_try(uint32_t bar, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  return ok != 0;
}
DEVI void mbar_wait(uint32_t bar, uint32_t par) {
  while (!mbar_try(bar, par)) {}
}
DEVI void mbar_wait_h(uint32_t bar, uint32_t par) {
  uint32_t ok;
  do asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                  : "=r"(ok) : "r"(bar), "r"(par), "r"(1048576u) : "memory");
  while (!ok);
}
DEVI void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void tma_load_pol(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
DEVI int ld_acquire(const int* p) {
  int r;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(r) : "l"(p) : "memory");
  return r;
}
DEVI float ldcg_f(const float* p) {
  float r;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(r) : "l"(p));
  return r;
}
DEVI uint32_t ldcg_u32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
  return r;
}
DEVI void named_sync(int id, int n) {
  __syncwarp();
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
DEVI void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEVI void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEVI unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
DEVI uint32_t bf2_scale_l(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n"
      " fma.rn.bf16x2 %0, %1, t, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVI uint32_t bf2_scale_h(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n"
      " fma.rn.bf16x2 %0, %1, t, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVI void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI float ex2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI float rsqrtf_(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI uint16_t f2bf(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(r) : "f"(x));
  return r;
}
DEVI uint32_t f2bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bf_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
DEVI uint32_t lop3_x7a(uint32_t x, uint32_t y) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(d) : "r"(x), "r"(y), "n"(0x10381038u));
  return d;
}
DEVI uint32_t lop3_x7b(uint32_t x, uint32_t y) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(d) : "r"(x), "r"(y), "n"(0x0E040E04u));
  return d;
}
DEVI void decode_x8(uint32_t w, uint32_t sg, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t h = __funnelshift_l(w, w, 5);
  const uint32_t pc = lop3_x7b(w, h);
  a0 = bf2_scale_l(w & 0x81C081C0u, sg);
  a1 = bf2_scale_h(__funnelshift_l(pc, pc, 13), sg);
  a2 = bf2_scale_l(h & 0x81C081C0u, sg);
  a3 = bf2_scale_h(lop3_x7a(w, h) << 3, sg);
}
constexpr unsigned FULL = 0xffffffffu;

template <int K> struct IC { static constexpr int value = K; };

template <int MO, int NV, int HF>
DEVI void half_step(float (&acc)[NTM][2][4], const unsigned char* bq, uint32_t w0, uint32_t w1, uint32_t sg,
                    uint32_t& mo_x) {
  uint4 xh[NV];
#pragma unroll
  for (int n = 0; n < NV; ++n) xh[n] = *reinterpret_cast<const uint4*>(bq + n * 8 * BROW + HF * 16);
  uint32_t A0, A1, A2, A3;
  decode_x8(w0, sg, A0, A1, A2, A3);
#pragma unroll
  for (int n = 0; n < NV; ++n) {
    if (MO == 3) mo_x ^= A0 ^ A1 ^ A2 ^ A3 ^ xh[n].x ^ xh[n].y;
    else mma16816(acc[n][0], A0, A1, A2, A3, xh[n].x, xh[n].y);
  }
  decode_x8(w1, sg, A0, A1, A2, A3);
#pragma unroll
  for (int n = 0; n < NV; ++n) {
    if (MO == 3) mo_x ^= A0 ^ A1 ^ A2 ^ A3 ^ xh[n].z ^ xh[n].w;
    else mma16816(acc[n][NV <= 2 ? 1 : 0], A0, A1, A2, A3, xh[n].z, xh[n].w);
  }
}

struct It {
  int ph, ei, e, band, nv, lp0, ge;
};

template <int MO, int NR>
__global__ void __launch_bounds__(NTH, 1) ct32a_kernel(const Args a) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int nst = NR == 2 ? 4 : a.nst;
  const int tg = tg_of(a.T);
  const int sbytes = stage_bytes(a.T);
  Tail* const tl = reinterpret_cast<Tail*>(smem + (size_t)nst * sbytes);
  float* const part = reinterpret_cast<float*>(smem + (size_t)nst * sbytes + sizeof(Tail));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int G = gridDim.x, cta = blockIdx.x;
  const int T = a.T;
  if (tid == 32) {
    for (int q = 0; q < QD; ++q) mbar_init(smem_u32(&tl->qfull[q]), 1);
    for (int s = 0; s < nst; ++s) {
      mbar_init(smem_u32(&tl->full[s]), 1);
      mbar_init(smem_u32(&tl->empty[s]), NCW);
    }
    for (int b = 0; b < 2; ++b) {
      mbar_init(smem_u32(&tl->idone[b]), NCW);
      mbar_init(smem_u32(&tl->ifree[b]), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid < 16) tl->misc[tid] = 0;
  const bool prew = (a.flags & 2) != 0, late = (a.flags & 4) != 0;
  if (!prew) griddep_wait();
  if (!late) griddep_launch();

  if (warp == 0) {
    const int ls = a.lsp[0];
    int lid[8];
    uint32_t em = 0u;
    int dup = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) lid[k] = -1;
    if (lane < T) {
      const int4 i0 = *reinterpret_cast<const int4*>(a.ids + 8 * lane);
      const int4 i1 = *reinterpret_cast<const int4*>(a.ids + 8 * lane + 4);
      const int v[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int l = (v[k] - ls) & 255;
        if (l < NE) {
          if ((em >> l) & 1u) dup = 1;
          lid[k] = l;
          em |= 1u << l;
        }
      }
    }
    uint32_t mym = 0u;
#pragma unroll 4
    for (int e = 0; e < NE; ++e) {
      const uint32_t b = __ballot_sync(FULL, (em >> e) & 1u);
      if (lane == e) mym = b;
    }
    const int c = __popc(mym);
    const uint32_t pres = __ballot_sync(FULL, c > 0);
    const int ntc = (c + 7) >> 3;
    const uint32_t m4 = __ballot_sync(FULL, ntc == 4), m3 = __ballot_sync(FULL, ntc == 3);
    const uint32_t m2 = __ballot_sync(FULL, ntc == 2), m1 = __ballot_sync(FULL, ntc == 1);
    const uint32_t blw = (1u << lane) - 1u;
    const int eidx = ntc == 4 ? __popc(m4 & blw)
                   : ntc == 3 ? __popc(m4) + __popc(m3 & blw)
                   : ntc == 2 ? __popc(m4 | m3) + __popc(m2 & blw)
                              : __popc(m4 | m3 | m2) + __popc(m1 & blw);
    const int ge = (c + tg - 1) / tg;
    int ic = c, i13 = ge * I13, i2 = ge * I2;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int u0 = __shfl_up_sync(FULL, ic, d), u1 = __shfl_up_sync(FULL, i13, d), u2 = __shfl_up_sync(FULL, i2, d);
      if (lane >= d) { ic += u0; i13 += u1; i2 += u2; }
    }
    tl->tab[T_MASK][lane] = (int)mym;
    tl->tab[T_EIDX][lane] = c > 0 ? eidx : -1;
    if (c > 0) {
      tl->tab[T_EX][eidx] = lane;
      tl->tab[T_CNT][eidx] = c;
      tl->tab[T_OFF][eidx] = ic - c;
      tl->tab[T_GE][eidx] = ge;
      tl->tab[T_I13][eidx] = (eidx + 1) * I13;
      tl->tab[T_I2][eidx] = (eidx + 1) * I2;
      if (ge != 1 && a.err) atomicOr(a.err, 64);
    }
    if (lane == 31) {
      tl->misc[MS_E] = __popc(pres);
      tl->misc[MS_L] = ic;
      tl->misc[MS_N13] = i13;
      tl->misc[MS_N2] = i2;
      tl->misc[MS_LS] = ls;
    }
    const int offl = ic - c;
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int l = lid[k];
      const int o = __shfl_sync(FULL, offl, l < 0 ? 0 : l);
      if (lane < T) {
        const int p = 8 * lane + k;
        if (l >= 0) {
          const uint32_t mk = (uint32_t)tl->tab[T_MASK][l];
          const int pos = o + __popc(mk & ((1u << lane) - 1u));
          tl->pair[pos] = (uint16_t)p;
          tl->tlp[p] = pos | (tl->tab[T_EIDX][l] << 16);
        } else {
          tl->tlp[p] = -1;
        }
      }
    }
    if (dup && a.err) atomicOr(a.err, 1);
  }
  __syncthreads();

  const int E = tl->misc[MS_E];
  const int N13 = tl->misc[MS_N13], N2 = tl->misc[MS_N2];
  const int N = N13 + N2;

  auto item_info = [&](int i) -> It {
    It it;
    it.ph = i >= N13 ? 1 : 0;
    const int li = it.ph ? i - N13 : i;
    const int inc = lane < E ? tl->tab[it.ph ? T_I2 : T_I13][lane] : 0x7fffffff;
    const int ei = __popc(__ballot_sync(FULL, inc <= li));
    const int incp = __shfl_sync(FULL, inc, ei > 0 ? ei - 1 : 0);
    const int excl = ei > 0 ? incp : 0;
    it.ei = ei;
    it.ge = tl->tab[T_GE][ei];
    const int loc = li - excl;
    it.band = it.ge == 1 ? loc : loc / it.ge;
    const int grp = loc - it.band * it.ge;
    const int c = tl->tab[T_CNT][ei];
    it.lp0 = tl->tab[T_OFF][ei] + grp * tg;
    it.nv = c - grp * tg < tg ? c - grp * tg : tg;
    it.e = tl->tab[T_EX][ei];
    return it;
  };
  auto next_item = [&](int u) -> int {
    mbar_wait(smem_u32(&tl->qfull[u & (QD - 1)]), (uint32_t)((u / QD) & 1));
    return tl->q[u & (QD - 1)];
  };

  if (warp == 0) {
    uint64_t pol = 0;
    const bool usepol = (a.flags & 1) != 0;
    if (usepol) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    int slot = 0, rnd = 0;
    bool waited = !prew;
    if (lane == 0 && waited) fence_proxy_async_global();
    __syncwarp();
    int cur = cta;
    for (int u = 0;; ++u) {
      const int i = cur < N ? cur : -1;
      int nxt = 0;
      if (lane == 0) {
        tl->q[u & (QD - 1)] = i;
        mbar_arrive(smem_u32(&tl->qfull[u & (QD - 1)]));
        if (i >= 0) nxt = G + atomicAdd(a.cnt + CCLAIM, 1);
      }
      __syncwarp();
      if (i < 0) break;
      const It it = item_info(i);
      if (it.ph) {
        if (lane == 0) {
          unsigned n = 0;
          while (ld_acquire(a.cnt + C13 + it.ei) < I13 * it.ge) {
            if (++n > SPIN_CAP) { if (a.err) atomicOr(a.err, 2); break; }
          }
          fence_proxy_async_global();
        }
        __syncwarp();
      }
      const uint4* rsrc = (it.ph ? a.r2 + (size_t)(it.e * I2 + it.band) * NKS * (OFF_B / 16)
                                 : a.r13 + (size_t)(it.e * I13 + it.band) * NKS * (OFF_B / 16));
      const int j = lane;
      const uint16_t* bsrc = a.x;
      if (j >= 0 && j < it.nv)
        bsrc = it.ph ? a.inter + (size_t)(it.lp0 + j) * KD : a.x + (size_t)(tl->pair[it.lp0 + j] >> 3) * KD;
      int s0 = 0;
      if (!waited) {
        const int npre = it.ph ? 0 : (nst < NKS ? nst : NKS);
        if (lane == 0) {
          for (int s = 0; s < npre; ++s) {
            const uint32_t fb = smem_u32(&tl->full[s]);
            const uint32_t base = smem_u32(smem + (size_t)s * sbytes);
            mbar_expect_tx(fb, (uint32_t)(OFF_B + it.nv * (SK * 128)));
            if (usepol) tma_load_pol(base, rsrc + (size_t)s * (OFF_B / 16), OFF_B, fb, pol);
            else tma_load(base, rsrc + (size_t)s * (OFF_B / 16), OFF_B, fb);
          }
        }
        __syncwarp();
        griddep_wait();
        if (lane == 0) fence_proxy_async_global();
        __syncwarp();
        waited = true;
        for (int s = 0; s < npre; ++s) {
          const uint32_t fb = smem_u32(&tl->full[s]);
          const uint32_t base = smem_u32(smem + (size_t)s * sbytes);
          if (j >= 0 && j < it.nv) tma_load(base + OFF_B + j * BROW, bsrc + s * (SK * 64), SK * 128, fb);
        }
        __syncwarp();
        s0 = npre;
        slot = npre == nst ? 0 : npre;
        rnd = npre == nst ? 1 : 0;
      }
      for (int s = s0; s < NKS; ++s) {
        if (rnd > 0) {
          mbar_wait_h(smem_u32(&tl->empty[slot]), (uint32_t)((rnd - 1) & 1));
          __syncwarp();
        }
        const uint32_t fb = smem_u32(&tl->full[slot]);
        const uint32_t base = smem_u32(smem + (size_t)slot * sbytes);
        if (lane == 0) {
          mbar_expect_tx(fb, (uint32_t)(OFF_B + it.nv * (SK * 128)));
          if (usepol) tma_load_pol(base, rsrc + (size_t)s * (OFF_B / 16), OFF_B, fb, pol);
          else tma_load(base, rsrc + (size_t)s * (OFF_B / 16), OFF_B, fb);
        }
        __syncwarp();
        if (j >= 0 && j < it.nv) tma_load(base + OFF_B + j * BROW, bsrc + s * (SK * 64), SK * 128, fb);
        __syncwarp();
        if (++slot == nst) { slot = 0; ++rnd; }
      }
      cur = __shfl_sync(FULL, nxt, 0);
    }
  } else if (warp <= NCW) {
    const int cw = warp - 1;
    const int mg = cw % NMT, hh = cw / NMT;
    const int c0 = hh * SKW;
    int slot = 0, rnd = 0, nf = 0;
    uint32_t mo_x = 0u;
    for (int u = 0;; ++u) {
      const int i = next_item(u);
      if (i < 0) break;
      const It it = item_info(i);
      const float gsc = (it.ph ? a.gs2[it.e] : a.gs13[it.e]) * 256.f;
      const int mi = it.band * NMT + mg;
      float n0 = 1.f, n1 = 1.f;
      if (it.ph) { n0 = a.nw[16 * mi + g]; n1 = a.nw[16 * mi + g + 8]; }
      float acc[NTM][2][4];
#pragma unroll
      for (int n = 0; n < NR; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) { acc[n][0][q] = 0.f; acc[n][1][q] = 0.f; }
      auto stages = [&](auto ntv) {
        constexpr int NV = decltype(ntv)::value;
#pragma unroll 1
        for (int s = 0; s < NKS; ++s) {
          mbar_wait(smem_u32(&tl->full[slot]), NR == 2 ? (uint32_t)rnd : (uint32_t)(rnd & 1));
          const unsigned char* sb = smem + (size_t)slot * sbytes;
          const uint2 sv2 = *reinterpret_cast<const uint2*>(sb + OFF_SC + mg * SC_B + lane * 16 + hh * 8);
          const uint32_t sx = sv2.x, sy = sv2.y;
          const unsigned char* bp = sb + OFF_B + g * BROW + c0 * 128 + t * 32;
          const unsigned char* cp = sb + mg * CODE_B + c0 * 512 + lane * 16;
#pragma unroll
          for (int ci = 0; ci < SKW; ++ci) {
            const uint4 cwd = *reinterpret_cast<const uint4*>(cp + ci * 512);
            if (MO) {
              mo_x ^= cwd.x ^ cwd.y ^ cwd.z ^ cwd.w ^ sx;
#pragma unroll
              for (int n = 0; n < NV; ++n)
                mo_x ^= reinterpret_cast<const uint4*>(bp + n * 8 * BROW + ci * 128)->x ^
                        reinterpret_cast<const uint4*>(bp + n * 8 * BROW + ci * 128 + 16)->w;
              continue;
            }
            const uint32_t sg = prmt(sx, sy, 0x9180u + (uint32_t)ci * 0x2222u) * 16u + 0x77007700u;
            half_step<MO, NV, 0>(acc, bp + ci * 128, cwd.x, cwd.y, sg, mo_x);
            half_step<MO, NV, 1>(acc, bp + ci * 128, cwd.z, cwd.w, sg, mo_x);
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(smem_u32(&tl->empty[slot]));
          if (++slot == nst) { slot = 0; rnd = NR == 2 ? rnd ^ 1 : rnd + 1; }
        }
      };
      const int ntv = (it.nv + 7) >> 3;
      if (ntv == 4) stages(IC<4>());
      else if (ntv == 3) stages(IC<3>());
      else if (ntv == 2) stages(IC<2>());
      else stages(IC<1>());
      if (MO) acc[0][0][0] = __uint_as_float(mo_x & 0x007fffffu);
      float R[NTM][4];
#pragma unroll
      for (int n = 0; n < NR; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) R[n][q] = acc[n][0][q] + acc[n][1][q];
      const int oh = hh ^ 1;
#pragma unroll
      for (int n = 0; n < NR; ++n)
        if (n < ntv) {
          float* const pp = part + ((n * NMT + mg) * 4 + hh * 2) * 32 + lane;
          pp[0] = hh ? R[n][0] : R[n][1];
          pp[32] = hh ? R[n][2] : R[n][3];
        }
      named_sync(1 + mg, 64);
      float F[NTM][2];
#pragma unroll
      for (int n = 0; n < NR; ++n) {
        F[n][0] = hh ? R[n][1] : R[n][0];
        F[n][1] = hh ? R[n][3] : R[n][2];
        if (n < ntv) {
          const float* const pp = part + ((n * NMT + mg) * 4 + oh * 2) * 32 + lane;
          F[n][0] = F[n][0] + pp[0];
          F[n][1] = F[n][1] + pp[32];
        }
      }
      {
        const int b = nf & 1;
        if (nf >= 2) mbar_wait(smem_u32(&tl->ifree[b]), (uint32_t)(((nf >> 1) - 1) & 1));
        if (!MO) {
          if (it.ph == 0) {
#pragma unroll
            for (int n = 0; n < NR; ++n) {
              const int jj = 8 * n + 2 * t + hh;
              if (jj < it.nv) {
                const float hg = F[n][0] * gsc, hu = F[n][1] * gsc;
                const float sgt = __fdividef(hg, 1.f + ex2f(-hg * LOG2E));
                a.inter[(size_t)(it.lp0 + jj) * KD + 8 * mi + g] = f2bf(sgt * hu);
              }
            }
          } else {
#pragma unroll
            for (int n = 0; n < NR; ++n) {
              const int jj = 8 * n + 2 * t + hh;
              float qq = 0.f;
              if (jj < it.nv) {
                const float y0 = F[n][0] * gsc, y1 = F[n][1] * gsc;
                a.y[(size_t)(it.lp0 + jj) * KD + 16 * mi + g] = f2bf(y0);
                a.y[(size_t)(it.lp0 + jj) * KD + 16 * mi + g + 8] = f2bf(y1);
                const float q0 = y0 * n0, q1 = y1 * n1;
                qq = q0 * q0 + q1 * q1;
              }
              qq += __shfl_xor_sync(FULL, qq, 4);
              qq += __shfl_xor_sync(FULL, qq, 8);
              qq += __shfl_xor_sync(FULL, qq, 16);
              if (g == 0) tl->ssw[b][mg][8 * n + 2 * t + hh] = qq;
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&tl->idone[b]));
      }
      ++nf;
    }
  } else {
    int nf = 0;
    for (int u = 0;; ++u) {
      const int i = next_item(u);
      if (i < 0) break;
      const It it = item_info(i);
      const int b = nf & 1;
      mbar_wait_h(smem_u32(&tl->idone[b]), (uint32_t)((nf >> 1) & 1));
      if (it.ph == 0) {
        if (lane == 0) { __threadfence(); atomicAdd(a.cnt + C13 + it.ei, 1); }
      } else {
        if (lane < it.nv) {
          float v = 0.f;
#pragma unroll
          for (int m = 0; m < NMT; ++m) v += tl->ssw[b][m][lane];
          a.ssp[(size_t)(it.lp0 + lane) * NSS + it.band] = v;
        }
        __syncwarp();
        if (lane == 0) { __threadfence(); atomicAdd(a.cnt + C2 + it.ei, 1); }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&tl->ifree[b]));
      ++nf;
    }
  }

  if (prew) griddep_wait();
  if (late) griddep_launch();
  __syncthreads();
  for (int uu = G - 1 - cta; uu < 4 * T; uu += G) {
    const int tk = uu >> 2, qtr = uu & 3;
    if (warp < 8 && lane == 0) {
      const int v = tl->tlp[8 * tk + warp];
      if (v >= 0) {
        const int ei = v >> 16;
        const int target = I2 * tl->tab[T_GE][ei];
        unsigned n = 0;
        while (ld_acquire(a.cnt + C2 + ei) < target) {
          if (++n > SPIN_CAP) { if (a.err) atomicOr(a.err, 16); break; }
        }
      }
    }
    __syncthreads();
    const int col = qtr * 1024 + (warp & 15) * 64 + lane * 2;
    int vk[8];
    uint32_t yv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      vk[k] = tl->tlp[8 * tk + k];
      yv[k] = (warp < 16 && vk[k] >= 0) ? ldcg_u32(a.y + (size_t)(vk[k] & 0xffff) * KD + col) : 0u;
    }
    const float2 nv2 = warp < 16 ? *reinterpret_cast<const float2*>(a.nw + col) : make_float2(0.f, 0.f);
    if (warp < 8) {
      const int v = tl->tlp[8 * tk + warp];
      float cf = 0.f;
      if (v >= 0) {
        const float twv = a.tw[8 * tk + warp];
        float ss = ldcg_f(a.ssp + (size_t)(v & 0xffff) * NSS + lane);
        ss += __shfl_xor_sync(FULL, ss, 16);
        ss += __shfl_xor_sync(FULL, ss, 8);
        ss += __shfl_xor_sync(FULL, ss, 4);
        ss += __shfl_xor_sync(FULL, ss, 2);
        ss += __shfl_xor_sync(FULL, ss, 1);
        cf = twv * rsqrtf_(ss * (1.f / KD) + POST_EPS);
      }
      if (lane == 0) tl->cf[warp] = cf;
    }
    __syncthreads();
    if (warp < 16) {
      float o0 = 0.f, o1 = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (vk[k] < 0) continue;
        const float cf = tl->cf[k];
        o0 += cf * bf_lo(yv[k]);
        o1 += cf * bf_hi(yv[k]);
      }
      *reinterpret_cast<uint32_t*>(a.out + (size_t)tk * KD + col) = f2bf2(o0 * nv2.x, o1 * nv2.y);
    }
    __syncthreads();
  }

  __syncthreads();
  if (warp == 0) {
    int old = 0;
    if (lane == 0) old = atomicAdd(a.cnt + CEXIT, 1);
    old = __shfl_sync(FULL, old, 0);
    if (old == G - 1)
      for (int i = lane; i <= CCLAIM; i += 32) a.cnt[i] = 0;
  }
}

}

static int g_attr_set[2] = {0, 0};
static int ct32a_smem_n(int nst, int T) {
  return nst * ct32a::stage_bytes(T) + (int)sizeof(ct32a::Tail) + ct32a::part_bytes(T);
}

template <int MO, int NR>
static int ct32a_launch_t(const ct32a::Args& args_in, int grid, int pdl, void* stream) {
  const int smem = 232448;
  if (!g_attr_set[MO + (NR == 2)]) {
    if (cudaFuncSetAttribute(ct32a::ct32a_kernel<MO, NR>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
      (void)cudaGetLastError();
      return 3;
    }
    g_attr_set[MO + (NR == 2)] = 1;
  }
  ct32a::Args args = args_in;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid, 1, 1);
  cfg.blockDim = dim3(ct32a::NTH, 1, 1);
  cfg.dynamicSmemBytes = ct32a_smem_n(args.nst, args.T);
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, ct32a::ct32a_kernel<MO, NR>, args);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return 100 + (int)e;
  }
  return 0;
}

extern "C" int ct32a_launch(const void* c13, const void* s13, const void* gs13, const void* c2, const void* s2,
                            const void* gs2, const void* x, const void* ids, const void* tw, const void* lsp,
                            const void* nw, void* inter, void* y, void* ssp, void* cnt, void* err, void* out, void* st,
                            int T, int grid, int pdl, int mo, void* stream) {
  (void)s13; (void)s2;
  const int knob = mo >> 2;
  mo &= 3;
  int nst = knob & 7;
  if (nst == 0) nst = T > 16 ? 3 : 4;
  if (T <= 16 && nst != 4) return 2;
  if (T < 1 || T > 32 || grid < 1 || mo || nst < 2 || nst > ct32a::MAXST) return 2;
  if (ct32a_smem_n(nst, T) > 232448) return 4;
  ct32a::Args a;
  a.r13 = (const uint4*)c13; a.gs13 = (const float*)gs13; a.r2 = (const uint4*)c2; a.gs2 = (const float*)gs2;
  a.x = (const uint16_t*)x; a.ids = (const int*)ids; a.tw = (const float*)tw; a.lsp = (const int*)lsp;
  a.nw = (const float*)nw; a.inter = (uint16_t*)inter; a.y = (uint16_t*)y; a.ssp = (float*)ssp;
  a.cnt = (int*)cnt; a.err = (int*)err; a.out = (uint16_t*)out; a.st = (unsigned long long*)st; a.T = T;
  a.nst = nst; a.flags = ((knob & 8) ? 0 : 1) | ((knob & 64) ? 2 : 0) | ((knob & 128) ? 4 : 0);
  return T <= 16 ? ct32a_launch_t<0, 2>(a, grid, pdl, stream) : ct32a_launch_t<0, ct32a::NTM>(a, grid, pdl, stream);
}

extern "C" int ct32a_attrs(int mo, int* regs, int* local, int* maxthr) {
  cudaFuncAttributes fa;
  (void)mo;
  const cudaError_t e = cudaFuncGetAttributes(&fa, ct32a::ct32a_kernel<0, ct32a::NTM>);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return 1;
  }
  *regs = fa.numRegs;
  *local = (int)fa.localSizeBytes;
  *maxthr = fa.maxThreadsPerBlock;
  return 0;
}
"""


CT32X_PART = 97


CT32X_CFG = (1, 256)


CT32X_CFG_B = {16: CT32X_CFG, 32: (1, 256)}


CT32X_PREW_MO = (64 | 256) << 2


CT32X_BUCKETS = (16, 32)


_ct32x_build_part0 = _cm_build_part


_ct32x_plan0 = _cm_build_plan


_ct32x_join0 = _cm_join


_ct32x_ready0 = _moe_ready


_ct32x_choice0 = _moe_choice


def _cm_build_part(part: int) -> str:
	if part != CT32X_PART:
		return _ct32x_build_part0(part)
	from torch.utils.cpp_extension import load_inline
	bdir = tempfile.mkdtemp(prefix=f"okc_dl4_ct32x_{part}_")
	kw = dict(name=f"okc_dl4_ct32x_p{part}", cpp_sources="", cuda_sources=CT32X_CUDA_SRC, extra_cflags=["-O2"],
		extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
		build_directory=bdir, verbose=False, is_python_module=False, with_cuda=True)
	try:
		return load_inline(no_implicit_headers=True, **kw)
	except TypeError:
		return load_inline(**kw)


def _cm_build_plan(weights):
	parts, splan = _ct32x_plan0(weights)
	if splan is not None and not splan[0] and _CM_RUNTIME.get("libct32x") is None:
		parts = list(parts) + [CT32X_PART]
	return parts, splan


def _ct32x_load(state):
	lib = _CM_RUNTIME.get("libct32x")
	if lib is not None or state.get("ct32x_failed"):
		return lib
	builder = state.get("cm_builder")
	if builder is None or CT32X_PART not in builder.parts:
		return None
	if CT32X_PART not in builder.res:
		state["ct32x_failed"] = True
		print(f"[moe] ct32x not built: {_cm_parts_report(builder, (CT32X_PART,), 'ct32x')}", flush=True)
		return None
	V, I = ctypes.c_void_p, ctypes.c_int
	lib = ctypes.CDLL(builder.res[CT32X_PART])
	lib.ct32a_launch.argtypes = [V] * 18 + [I] * 4 + [V]
	lib.ct32a_launch.restype = I
	lib.ct32a_attrs.argtypes = [I, ctypes.POINTER(I), ctypes.POINTER(I), ctypes.POINTER(I)]
	lib.ct32a_attrs.restype = I
	r, l, m = I(), I(), I()
	rc = lib.ct32a_attrs(0, ctypes.byref(r), ctypes.byref(l), ctypes.byref(m))
	if rc or l.value > 64:
		raise RuntimeError(f"ct32x attrs rc {rc} local {l.value}")
	_CM_RUNTIME["libct32x"] = lib
	print(f"[moe] ct32x built (p{CT32X_PART}={builder.secs.get(CT32X_PART, 0):.0f}s) regs {r.value} local {l.value} "
		f"threads {m.value}",
		flush=True)
	return lib


def _cm_join(state, t0: float):
	_ct32x_join0(state, t0)
	try:
		_ct32x_load(state)
	except Exception as e:
		state["ct32x_failed"] = True
		print(f"[moe] ct32x load {type(e).__name__}: {_err_text(e)}", flush=True)


def _ct32x_merge(codes, scales):
	ne_, mt = codes.shape[0], codes.shape[1]
	ni = mt // 8
	c = codes.view(torch.uint8).reshape(ne_, ni, 8, 8, 8, 512).permute(0, 1, 3, 2, 4, 5).reshape(ne_, ni, 8, 32768)
	sc = scales.view(torch.uint8).reshape(ne_, ni, 8, 8, 512).permute(0, 1, 3, 2, 4).reshape(ne_, ni, 8, 4096)
	return torch.cat((c, sc), dim=-1).contiguous()


def _ct32x_setup(state, weights):
	if _CM_RUNTIME.get("libct32x") is None and CT32X_PART not in getattr(state.get("cm_builder"), "parts", ()):
		raise ValueError("no ct32x build was started")
	bank = None
	for k in ("cm9_bank", "cm10_bank", "cm7_bank", "cm3_bank"):
		b = state.get(k)
		if b is not None and b.get("c13x") is not None and b.get("c2x") is not None:
			bank = b
			break
	if bank is None:
		raise ValueError("no X8 bank (ct32x repacks c13x / c2x)")
	dev = bank["nw"].device
	r13, r2 = _ct32x_merge(_x7c_codes(bank["c13x"]), bank["s13"]), _ct32x_merge(_x7c_codes(bank["c2x"]), bank["s2"])
	state["ct32x"] = {"bank": bank, "r13": r13, "r2": r2,
		"inter": torch.zeros((256, 4096), dtype=torch.bfloat16, device=dev),
		"y": torch.zeros((256, 4096), dtype=torch.bfloat16, device=dev),
		"ssp": torch.zeros((256 * 32,), dtype=torch.float32, device=dev),
		"cnt": torch.zeros((72,), dtype=torch.int32, device=dev),
		"err": torch.zeros((4,), dtype=torch.int32, device=dev),
		"sms": int(torch.cuda.get_device_properties(dev).multi_processor_count)}
	print(f"[moe] ct32x bank repacked: r13 {tuple(r13.shape)} r2 {tuple(r2.shape)}, buckets {CT32X_BUCKETS}", flush=True)


def _ct32x_configs(state, tokens: int):
	if tokens not in CT32X_BUCKETS or state.get("ct32x") is None or _CM_RUNTIME.get("libct32x") is None:
		return []
	return [CT32X_CFG_B.get(tokens, CT32X_CFG)]


def _ct32x_no_lid(state, topk_ids, local_start, tokens: int) -> bool:
	return (_CM_RUNTIME.get("libct32x") is not None and 1 <= tokens <= 32 and topk_ids.dtype == torch.int32
		and topk_ids.is_contiguous() and torch.is_tensor(local_start))


def _ct32x_prep(state, topk_ids, local_ids, local_start, tokens: int, cfg):
	ids = topk_ids
	passthrough = True
	if ids.dtype != torch.int32 or not ids.is_contiguous() or ids.data_ptr() % 16:
		ids = ids.to(torch.int32).contiguous().clone()
		passthrough = False
	if not torch.is_tensor(local_start):
		local_start = torch.full((1,), int(local_start), dtype=torch.int32, device=ids.device)
		passthrough = False
	elif local_start.dtype != torch.int32 or not local_start.is_contiguous():
		local_start = local_start.to(torch.int32).contiguous()
		passthrough = False
	return ids, local_start, passthrough


_CT32X_J = {}


def _ct32x_join(ids, lst):
	if not torch.cuda.is_current_stream_capturing():
		return False, "not capturing"
	try:
		cu = _u1pj_cu()
		st = torch.cuda.current_stream(ids.device).cuda_stream
		g, deps = _u1pj_tip(cu, st)
		R = []
		for t in (ids, lst):
			u = t.untyped_storage()
			R.append((u.data_ptr(), u.data_ptr() + u.nbytes()))
		new, sw = [], 0
		for d in deps:
			ty, bl = _u1pj_args(cu, d)
			if ty == 0 and (bl is None or _u1pj_names(bl, R)):
				e = ctypes.c_void_p()
				if cu.cuGraphAddEmptyNode(ctypes.byref(e), ctypes.c_void_p(g), (ctypes.c_void_p * 1)(d), 1) != 0:
					raise RuntimeError("cuGraphAddEmptyNode")
				new.append(e.value)
				sw += 1
			else:
				new.append(d)
		if sw:
			a = (ctypes.c_void_p * len(new))(*new)
			f = getattr(cu, "cuStreamUpdateCaptureDependencies_v2", None)
			rc = f(ctypes.c_void_p(st), a, None, len(new), 1) if f else cu.cuStreamUpdateCaptureDependencies(
				ctypes.c_void_p(st), a, len(new), 1)
			if rc != 0:
				raise RuntimeError(f"update rc {rc}")
		ok = _u1pj_legal(cu, g, new, R)
		return ok, f"{len(deps)} deps {sw} joined"
	except Exception as e:
		return False, f"{type(e).__name__}: {str(e)[:100]}"


def _ct32x_compute(state, x, topk_weights, p, cfg):
	ids, lst, passthrough = p
	sc = state["ct32x"]
	bank = sc["bank"]
	lib = _CM_RUNTIME["libct32x"]
	T = int(x.shape[0])
	if not x.is_contiguous() or x.data_ptr() % 16:
		x = x.contiguous().clone()
	tw = topk_weights
	if tw.dtype != torch.float32 or not tw.is_contiguous() or tw.data_ptr() % 16:
		tw = tw.to(torch.float32).contiguous().clone()
	out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=x.device)
	mo = int(cfg[1])
	if mo & CT32X_PREW_MO:
		ok, why = _ct32x_join(ids, lst) if passthrough else (False, "ids / local_start copied here")
		k = (T, bool(ok), why.split(":")[0])
		if k not in _CT32X_J:
			print(f"[moe] ct32x T {T} PREW join {'LEGAL' if ok else 'fall'}: {why}", flush=True)
		_CT32X_J[k] = _CT32X_J.get(k, 0) + 1
		if not ok:
			mo &= ~CT32X_PREW_MO
	P = lambda t: ctypes.c_void_p(t.data_ptr())
	rc = lib.ct32a_launch(P(sc["r13"]), P(bank["s13"]), P(bank["gs13"]), P(sc["r2"]), P(bank["s2"]), P(bank["gs2"]),
		P(x), P(ids), P(tw), P(lst), P(bank["nw"]), P(sc["inter"]), P(sc["y"]), P(sc["ssp"]),
		P(sc["cnt"]), P(sc["err"]), P(out), None, T, sc["sms"], int(cfg[0]),
		mo,
		ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
	if rc:
		raise RuntimeError(f"ct32x launch rc {rc}")
	return out


def _ct32x_name(cfg) -> str:
	return f"ct32x_p{cfg[0]}m{cfg[1]}"


def _moe_ready(state, choice) -> bool:
	if choice[0] == "ct32x":
		return _CM_RUNTIME.get("libct32x") is not None and state.get("ct32x") is not None
	return _ct32x_ready0(state, choice)


def _moe_choice(state, tokens: int):
	ch = _ct32x_choice0(state, tokens)
	if ch[0] == MOE_DEFAULT and 9 <= tokens <= 32 and tokens not in state["moe_plan"]:
		b = _bucket(tokens)
		near = state["moe_plan"].get(b) if b in CT32X_BUCKETS else None
		if near is not None and near[0] == "ct32x" and _moe_ready(state, near):
			return near
	return ch


MOE_FAMILIES["ct32x"] = {"setup": _ct32x_setup, "configs": _ct32x_configs, "prep": _ct32x_prep,
	"compute": _ct32x_compute, "name": _ct32x_name, "no_lid": _ct32x_no_lid}


for _b in CT32X_BUCKETS:
	MOE_PIN[_b] = ("ct32x", CT32X_CFG_B.get(_b, CT32X_CFG))


print(f"[ct32x] family registered, MOE_PIN " + ", ".join(f"{_b}: {_ct32x_name(CT32X_CFG_B.get(_b, CT32X_CFG))}" for _b in CT32X_BUCKETS), flush=True)


_KIT_FAMS = {}


_KIT_A2_FAMS = {"plk"}


_kit_build_part0, _kit_plan0, _kit_join0 = _cm_build_part, _cm_build_plan, _cm_join


_kit_ready0, _kit_fits0, _kit_choice0, _kit_pp0 = _moe_ready, _moe_fits, _moe_choice, _pp_moe


class _KitFam:

	def __init__(self, name, buckets, part, cu):
		self.name, self.buckets, self.part, self.cu = name, tuple(buckets), part, cu
		self.control = {b: MOE_PIN.get(b) for b in self.buckets}
		self.hooks, self.defs, self.arch, self._lib, self.why, self._seen = {}, {}, "sm_90a", None, None, set()

	def lib(self):
		return self._lib

	def ptr(self, t):
		return ctypes.c_void_p(None if t is None else t.data_ptr())

	def stream(self):
		return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

	def pdl0(self):
		return int(PDL_CFG.get("moe0", 0) and PDL_CFG["mode"] > 0)

	def log(self, msg, key=None):
		k = msg if key is None else key
		if k not in self._seen:
			self._seen.add(k)
			print(f"[kit] {self.name}: {msg}", flush=True)

	def g(self, name):
		return globals()[name]

	def serves(self, tokens: int) -> bool:
		f = self.hooks.get("tokens")
		return bool(f(tokens)) if f is not None else tokens in self.buckets

	def ready(self, state) -> bool:
		if not state.get("kit_ok_" + self.name) or (self.cu is not None and self._lib is None):
			return False
		f = self.hooks.get("ready")
		return bool(f(state)) if f is not None else True


def _cm_build_part(part: int) -> str:
	rec = next((r for r in _KIT_FAMS.values() if r.part == part), None)
	if rec is None:
		return _kit_build_part0(part)
	from torch.utils.cpp_extension import load_inline
	defs = "".join(f"#define {k} {v}\n" for k, v in rec.defs.items())
	kw = dict(name=f"okc_kit_{rec.name}_p{part}", cpp_sources="", cuda_sources=defs + rec.cu, extra_cflags=["-O2"],
		extra_cuda_cflags=["-O3", "-std=c++17", f"-gencode=arch=compute_{rec.arch[3:]},code={rec.arch}"],
		build_directory=tempfile.mkdtemp(prefix=f"okc_kit_{rec.name}_"), verbose=False, is_python_module=False,
		with_cuda=True)
	try:
		return load_inline(no_implicit_headers=True, **kw)
	except TypeError:
		return load_inline(**kw)


def _cm_build_plan(weights):
	parts, splan = _kit_plan0(weights)
	if splan is not None and not splan[0]:
		parts = list(parts) + [r.part for r in _KIT_FAMS.values() if r.cu is not None and r._lib is None and r.part not in parts]
	return parts, splan


def _cm_join(state, t0: float):
	_kit_join0(state, t0)
	builder = state.get("cm_builder")
	for rec in _KIT_FAMS.values():
		if rec.cu is None or rec._lib is not None:
			continue
		try:
			if builder is None or rec.part not in builder.parts:
				raise RuntimeError("its build was not started")
			if rec.part not in builder.res:
				raise RuntimeError(_cm_parts_report(builder, (rec.part,), rec.name))
			lib = ctypes.CDLL(builder.res[rec.part])
			f = rec.hooks.get("load")
			msg = f(lib) if f is not None else None
			rec._lib = lib
			print(f"[kit] {rec.name} built (p{rec.part}={builder.secs.get(rec.part, 0):.0f}s)" + (f": {msg}" if msg else ""),
				flush=True)
		except Exception as e:
			rec.why = f"load {type(e).__name__}: {_err_text(e)[:300]}"
			print(f"[kit] {rec.name} off: {rec.why}", flush=True)


def _moe_ready(state, choice) -> bool:
	rec = _KIT_FAMS.get(choice[0])
	return rec.ready(state) if rec is not None else _kit_ready0(state, choice)


def _moe_fits(choice, tokens: int) -> bool:
	rec = _KIT_FAMS.get(choice[0])
	return rec.serves(tokens) if rec is not None else _kit_fits0(choice, tokens)


def _moe_choice(state, tokens: int):
	plan = state["moe_plan"]
	if tokens in plan:
		return _kit_choice0(state, tokens)
	b = _bucket(tokens)
	cur = plan.get(b) if b is not None else None
	rec = _KIT_FAMS.get(cur[0]) if cur is not None else None
	if rec is not None and rec.serves(tokens) and rec.ready(state):
		rec.log(f"T {tokens} (untuned, bucket {b}) served", key=("near", tokens))
		return cur
	saved = {}
	for bb, c in list(plan.items()):
		r = _KIT_FAMS.get(c[0]) if isinstance(c, tuple) else None
		ctl = r.control.get(bb) if r is not None else None
		if ctl is not None and _kit_ready0(state, ctl):
			saved[bb] = c
			plan[bb] = ctl
	try:
		ch = _kit_choice0(state, tokens)
	finally:
		plan.update(saved)
	if b in saved:
		_KIT_FAMS[saved[b][0]].log(f"T {tokens} (untuned, bucket {b}): control path {_moe_choice_name(ch)}", key=("ctl", tokens))
	return ch


def _pp_moe(state, tokens: int, times, base, best):
	best = _kit_pp0(state, tokens, times, base, best)
	pin = MOE_PIN.get(tokens)
	rec = _KIT_FAMS.get(pin[0]) if pin is not None else None
	if rec is not None and best != pin:
		ctl, inf = rec.control.get(tokens), float("inf")
		ok = ctl is not None and ctl in times and len(times[ctl]) == len(base) and all(t < inf for t in times[ctl])
		print(f"[kit] {rec.name} T {tokens}: NOT validated in stage D (stage D picked {_moe_choice_name(best)}); "
			+ (f"control {_moe_choice_name(ctl)} kept" if ok else "control not validated either"), flush=True)
		if ok:
			return ctl
	return best


def _kit_family(rec):
	h = rec.hooks

	def setup(state, weights):
		if rec.cu is not None and rec.part not in getattr(state.get("cm_builder"), "parts", ()):
			raise ValueError("no KIT build was started (the head's plan is not the standard decode)")
		if h.get("setup") is not None:
			h["setup"](state, weights)
		state["kit_ok_" + rec.name] = True
		print(f"[kit] {rec.name} setup ok", flush=True)

	def configs(state, tokens: int):
		return [0] if tokens in rec.buckets and rec.ready(state) else []

	def prep(state, topk_ids, local_ids, local_start, tokens: int, cfg):
		if h.get("prep") is not None:
			return h["prep"](state, topk_ids, local_ids, local_start, tokens)
		ids = topk_ids if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous() else topk_ids.to(torch.int32).contiguous()
		if not torch.is_tensor(local_start):
			local_start = torch.full((1,), int(local_start), dtype=torch.int32, device=ids.device)
		elif local_start.dtype != torch.int32 or not local_start.is_contiguous():
			local_start = local_start.to(torch.int32).contiguous()
		return ids, local_start

	def compute(state, x, topk_weights, p, cfg):
		if h.get("compute") is not None:
			return h["compute"](state, x, topk_weights, p)
		ids, lst = p
		T = int(x.shape[0])
		if x.dtype != torch.bfloat16 or tuple(x.shape) != (T, D_EXPERT):
			raise ValueError(f"kit {rec.name}: x must be BF16 [T, {D_EXPERT}]")
		if not x.is_contiguous() or x.data_ptr() % 16:
			x = x.contiguous().clone()
		tw = (topk_weights if topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
			else topk_weights.to(torch.float32).contiguous())
		out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=x.device)
		r = h["run"](state, x, ids, tw, lst, out)
		return out if r is None else r

	fam = {"setup": setup, "configs": configs, "prep": prep, "compute": compute, "name": lambda cfg: f"k{cfg}"}
	if not h.get("lid"):
		fam["no_lid"] = lambda state, topk_ids, local_start, tokens: rec.ready(state)
	return fam


def _kit_register(rec):
	h = rec.hooks
	if not isinstance(h, dict) or ("run" not in h and "compute" not in h) or (("prep" in h) != ("compute" in h)):
		raise ValueError(f"kit {rec.name}: make(kit) must return a dict with run, or with prep and compute")
	rec.defs, rec.arch = dict(h.get("defs") or {}), h.get("arch", "sm_90a")
	MOE_FAMILIES[rec.name] = _kit_family(rec)
	_KIT_FAMS[rec.name] = rec
	if h.get("a2"):
		_KIT_A2_FAMS.add(rec.name)
	for b in rec.buckets:
		MOE_PIN[b] = (rec.name, 0)
	print(f"[kit] family {rec.name} registered at buckets {list(rec.buckets)} (control {rec.control}; "
		f"lid {bool(h.get('lid'))}, a2 {bool(h.get('a2'))}, cu {'p' + str(rec.part) if rec.cu is not None else 'none'})",
		flush=True)


KIT_KCT8A2_CUDA_SRC = r"""#include <cuda_runtime.h>
#include <stdint.h>

#ifndef CT8A_KH
#define CT8A_KH 2
#endif
#ifndef CT8A_MPW
#define CT8A_MPW 1
#endif

namespace ct8a {
#define DEVI static __device__ __forceinline__

constexpr int NE = 32;
constexpr int KD = 4096;
constexpr int NCH = 64;
constexpr int NMT = 8;
constexpr int KH = CT8A_KH;
constexpr int MPW = CT8A_MPW;
constexpr int NMG = NMT / MPW;
constexpr int NCW = NMG * KH;
constexpr int NTH = 32 * (NCW + 2);
constexpr int SK = 8;
constexpr int SKW = SK / KH;
constexpr int NKS = NCH / SK;
constexpr int CODE_B = SK * 512;
constexpr int SC_B = (SK / 8) * 512;
constexpr int BROW = SK * 128 + 16;
constexpr int OFF_SC = NMT * CODE_B;
constexpr int OFF_B = OFF_SC + NMT * SC_B;
constexpr int STAGE_B = OFF_B + 8 * BROW;
constexpr int MT13 = 512, MT2 = 256;
constexpr int I13 = MT13 / NMT, I2 = MT2 / NMT;
constexpr int NPART = KH > 1 ? KH - 1 : 1;
constexpr int NB = 4;
static_assert(MT2 == 32 * 8, "the finalize reads 8 m-tile slots per lane");
static_assert(NMT % MPW == 0 && SK % KH == 0, "warp layout");
static_assert(SKW == 8 || SKW <= 4, "scale half select");
static_assert(NMG + 1 <= 15, "named barriers 1..NMG, 15 all");
static_assert(NCW * 4 >= 64, "the finalize covers 64 pairs with 4 per consumer warp");
static_assert(OFF_B == 36864, "36 KB A block");
constexpr int MAXST = 8;
constexpr float POST_EPS = 1e-8f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr int C_EXIT = 40, C_DONE = 41, MAXG = 136, NCNT = 64;
constexpr unsigned SPIN_CAP = 1u << 22;

struct Args {
  const uint4* r13; const float* gs13;
  const uint4* r2; const float* gs2;
  const uint16_t* x;
  const int* ids;
  const float* tw;
  const int* lsp;
  const float* nw;
  uint16_t* inter;
  uint16_t* y;
  float* ssp;
  int* cnt;
  int* err;
  uint16_t* out;
  unsigned long long* st;
  int T;
  int nst;
  int flags;
};

struct Tail {
  unsigned long long full[MAXST];
  unsigned long long empty[MAXST];
  unsigned long long idone[NB];
  unsigned long long ifree[NB];
  int E, pad0, pad1, pad2;
  int exp_[32];
  int ne[32];
  uint32_t mk0[32], mk1[32];
  signed char pl[32][8];
  signed char lid[64];
  signed char rank[64];
  float ssw[NB][NMT][8];
  float cfa[64];
  float twv[64];
  float part[2][NPART][NMT][4][32];
};
constexpr int TAIL_B = (int)((sizeof(Tail) + 127) / 128 * 128);

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
DEVI bool mbar_try(uint32_t bar, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  return ok != 0;
}
DEVI void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void tma_load_pol(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI int atom_add_acq_rel(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
DEVI void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
DEVI void named_bar(int id, int n) {
  __syncwarp();
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
DEVI void cta_bar() {
  __syncwarp();
  __syncthreads();
}
DEVI unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return t;
}
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
DEVI uint32_t bf2_scale_l(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n"
      " fma.rn.bf16x2 %0, %1, t, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVI uint32_t bf2_scale_h(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n"
      " fma.rn.bf16x2 %0, %1, t, %3;\n}\n" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
DEVI void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI float ex2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI float rsqrtf_(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI uint16_t f2bf(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(r) : "f"(x));
  return r;
}
DEVI uint32_t f2bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float bf2f_lo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bf2f_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }

DEVI uint32_t lop3_x7a(uint32_t x, uint32_t y) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(d) : "r"(x), "r"(y), "n"(0x10381038u));
  return d;
}
DEVI uint32_t lop3_x7b(uint32_t x, uint32_t y) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(d) : "r"(x), "r"(y), "n"(0x0E040E04u));
  return d;
}
DEVI void decode_x8(uint32_t w, uint32_t sg, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t h = __funnelshift_l(w, w, 5);
  const uint32_t pc = lop3_x7b(w, h);
  a0 = bf2_scale_l(w & 0x81C081C0u, sg);
  a1 = bf2_scale_h(__funnelshift_l(pc, pc, 13), sg);
  a2 = bf2_scale_l(h & 0x81C081C0u, sg);
  a3 = bf2_scale_h(lop3_x7a(w, h) << 3, sg);
}

DEVI void bar_arrive_n(int id, int n) {
  __syncwarp();
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t par) {
  while (!mbar_try(bar, par)) {}
}
DEVI void mbar_wait_h(uint32_t bar, uint32_t par) {
  uint32_t ok;
  do asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                  : "=r"(ok) : "r"(bar), "r"(par), "r"(1048576u) : "memory");
  while (!ok);
}

#define CT8_STAMP(k, who)                                                   \
  do {                                                                      \
    if (a.st != nullptr && threadIdx.x == (who)) a.st[(size_t)blockIdx.x * 8 + (k)] = gtime(); \
  } while (0)

DEVI int gs_of(int NI, int G, int flags) {
  if ((flags & (1 << 4)) == 0) return G;
  const int R = NI / G, L = NI - R * G;
  if (L == 0) return G;
  const int g2 = (NI + R) / (R + 1);
  return g2 >= 100 + 4 * ((flags >> 5) & 7) ? g2 : G;
}

DEVI bool get_unit(int u, int c, int G, int NI, int qmax, bool bal, int& i, int& m0, int& nm) {
  if (c >= G) return false;
  const int R = NI / G, L = NI - R * G;
  m0 = 0; nm = NMT;
  if (u < R) { i = c + u * G; return true; }
  if (L == 0) return false;
  if (bal) {
    const int lo = (NMT * L * c) / G, hi = (NMT * L * (c + 1)) / G;
    const int k = u - R;
    const int li = lo / NMT + k;
    const int a0 = max(lo, li * NMT), a1 = min(hi, li * NMT + NMT);
    if (a1 <= a0) return false;
    i = R * G + li;
    m0 = a0 - li * NMT;
    nm = a1 - a0;
    return true;
  }
  if (u > R) return false;
  int q = 1;
  while (2 * q <= qmax && L * 2 * q <= G) q *= 2;
  if (c >= L * q) return false;
  i = R * G + c / q;
  nm = NMT / q;
  m0 = (c % q) * nm;
  return true;
}

template <int MEMONLY>
__global__ void __launch_bounds__(NTH, 1) ct8a_kernel(const Args a) {
  extern __shared__ __align__(128) unsigned char smem[];
  Tail* const tl = reinterpret_cast<Tail*>(smem + (size_t)a.nst * STAGE_B);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = gridDim.x, cta = blockIdx.x;
  const int T = a.T, P = 8 * T, nst = a.nst;
  const int qlog = (a.flags >> 16) & 3;
  const int qmax = qlog ? (1 << qlog) : 1;
  const bool bal = (a.flags & (1 << 18)) != 0;
  const bool prew = (a.flags & 0x1000) != 0;

  const int itid = (a.flags & (1 << 24)) ? 32 * (NCW + 1) : 0;
  if (tid == 0) tl->pad0 = 0;
  if (tid == itid) {
    for (int s = 0; s < nst; ++s) {
      mbar_init(smem_u32(&tl->full[s]), 1);
      mbar_init(smem_u32(&tl->empty[s]), NCW);
    }
    for (int b = 0; b < NB; ++b) {
      mbar_init(smem_u32(&tl->idone[b]), NMG);
      mbar_init(smem_u32(&tl->ifree[b]), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (!prew) asm volatile("griddepcontrol.wait;\n" ::: "memory");

  if (warp == 0) {
    const int p0 = lane, p1 = lane + 32;
    int v0 = 0, v1 = 0;
    if (p0 < P) v0 = a.ids[p0];
    if (p1 < P) v1 = a.ids[p1];
    const int ls = *a.lsp;
    tl->mk0[lane] = 0u;
    tl->mk1[lane] = 0u;
    int e0 = -1, e1 = -1;
    if (p0 < P) { const int v = (v0 - ls) & 255; e0 = v < NE ? v : -1; }
    if (p1 < P) { const int v = (v1 - ls) & 255; e1 = v < NE ? v : -1; }
    tl->lid[p0] = (signed char)e0;
    tl->lid[p1] = (signed char)e1;
    const uint32_t g0 = __match_any_sync(0xffffffffu, e0);
    const uint32_t g1 = __match_any_sync(0xffffffffu, e1);
    __syncwarp();
    const uint32_t below = (1u << lane) - 1u;
    if (e0 >= 0 && (g0 & below) == 0u) tl->mk0[e0] = g0;
    if (e1 >= 0 && (g1 & below) == 0u) tl->mk1[e1] = g1;
    __syncwarp();
    const uint32_t M0 = tl->mk0[lane], M1 = tl->mk1[lane];
    const int c = __popc(M0) + __popc(M1);
    const uint32_t touched = __ballot_sync(0xffffffffu, c > 0);
    const int k = __popc(touched & below);
    if (c > 0) {
      tl->exp_[k] = lane;
      tl->ne[k] = c < 8 ? c : 8;
      int j = 0;
      uint32_t m = M0;
      while (m) { const int b = __ffs(m) - 1; m &= m - 1; if (j < 8) { tl->pl[k][j] = (signed char)b; tl->rank[b] = (signed char)j; } ++j; }
      m = M1;
      while (m) { const int b = __ffs(m) - 1; m &= m - 1; if (j < 8) { tl->pl[k][j] = (signed char)(32 + b); tl->rank[32 + b] = (signed char)j; } ++j; }
      if (j > 8) tl->pad0 = 1;
    }
    if (lane == 0) tl->E = __popc(touched);
  }
  cta_bar();
  if (prew && warp != 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int trig = (a.flags >> 13) & 3;
  if (trig == 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int E = tl->E;
  const int NI = (I13 + I2) * E;
  const int Gs = gs_of(NI, G, a.flags);

  if (warp == 0) {
    uint64_t pol = 0;
    const bool usepol = (a.flags & 1) != 0;
    if (usepol) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    int slot = 0, rnd = 0;
    int npre = 0;
    if (prew) {
      int i, m0, nm;
      if (get_unit(0, cta, Gs, NI, qmax, bal, i, m0, nm) && i < I13 * E) {
        const int k = i / I13, grp = i - k * I13;
        const int e = tl->exp_[k], ne = tl->ne[k];
        const uint4* rsrc = a.r13 + (size_t)(e * I13 + grp) * NKS * (OFF_B / 16);
        npre = nst < NKS ? nst : NKS;
        if (lane == 0) {
          for (int s = 0; s < npre; ++s) {
            const uint32_t fb = smem_u32(&tl->full[s]);
            const uint32_t base = smem_u32(smem + (size_t)s * STAGE_B);
            const uint4* sp = rsrc + (size_t)s * (OFF_B / 16);
            if (nm == NMT) {
              mbar_expect_tx(fb, (uint32_t)(OFF_B + ne * (SK * 128)));
              if (usepol) tma_load_pol(base, sp, OFF_B, fb, pol);
              else tma_load(base, sp, OFF_B, fb);
            } else {
              mbar_expect_tx(fb, (uint32_t)(nm * (CODE_B + SC_B) + ne * (SK * 128)));
              tma_load(base + m0 * CODE_B, sp + m0 * (CODE_B / 16), nm * CODE_B, fb);
              tma_load(base + OFF_SC + m0 * SC_B, sp + (OFF_SC + m0 * SC_B) / 16, nm * SC_B, fb);
            }
          }
        }
      }
      asm volatile("griddepcontrol.wait;\n" ::: "memory");
      if (lane == 0 && tl->pad0) atomicExch(a.err + 1, 1);
    } else {
      if (lane == 0 && tl->pad0) atomicExch(a.err + 1, 1);
    }
    fence_proxy_async_global();
    __syncwarp();
    for (int u = 0;; ++u) {
      int i, m0, nm;
      if (!get_unit(u, cta, Gs, NI, qmax, bal, i, m0, nm)) break;
      const int kind = i >= I13 * E;
      const int ii = kind ? i - I13 * E : i;
      const int k = kind ? ii / I2 : ii / I13;
      const int grp = kind ? ii - k * I2 : ii - k * I13;
      const int e = tl->exp_[k], ne = tl->ne[k];
      if (kind) {
        if (lane == 0) {
          unsigned it = 0;
          while (ld_acquire(a.cnt + e) < MT13) {
            if (++it > SPIN_CAP) { atomicExch(a.err, 1); break; }
            __nanosleep(32);
          }
        }
        __syncwarp();
        fence_proxy_async_global();
        __syncwarp();
      }
      const uint4* rsrc = kind ? a.r2 + (size_t)(e * I2 + grp) * NKS * (OFF_B / 16)
                               : a.r13 + (size_t)(e * I13 + grp) * NKS * (OFF_B / 16);
      for (int s = 0; s < NKS; ++s) {
        const bool pre = (u == 0 && s < npre);
        if (rnd > 0) {
          const uint32_t eb = smem_u32(&tl->empty[slot]);
          mbar_wait_h(eb, (uint32_t)((rnd - 1) & 1));
          __syncwarp();
        }
        const uint32_t fb = smem_u32(&tl->full[slot]);
        const uint32_t base = smem_u32(smem + (size_t)slot * STAGE_B);
        if (lane == 0 && !pre) {
          const uint4* sp = rsrc + (size_t)s * (OFF_B / 16);
          if (nm == NMT) {
            mbar_expect_tx(fb, (uint32_t)(OFF_B + ne * (SK * 128)));
            if (usepol) tma_load_pol(base, sp, OFF_B, fb, pol);
            else tma_load(base, sp, OFF_B, fb);
          } else {
            mbar_expect_tx(fb, (uint32_t)(nm * (CODE_B + SC_B) + ne * (SK * 128)));
            tma_load(base + m0 * CODE_B, sp + m0 * (CODE_B / 16), nm * CODE_B, fb);
            tma_load(base + OFF_SC + m0 * SC_B, sp + (OFF_SC + m0 * SC_B) / 16, nm * SC_B, fb);
          }
        }
        __syncwarp();
        if (lane >= 16 && lane < 16 + ne) {
          const int j = lane - 16;
          const int pr = tl->pl[k][j];
          const uint16_t* bsrc = kind ? a.inter + (size_t)pr * KD + s * (SK * 64) : a.x + (size_t)(pr >> 3) * KD + s * (SK * 64);
          tma_load(base + OFF_B + j * BROW, bsrc, SK * 128, fb);
        }
        __syncwarp();
        if (++slot == nst) { slot = 0; ++rnd; }
      }
    }
  } else if (warp <= NCW) {
    const int cw = warp - 1;
    const int mg = cw % NMG, hh = cw / NMG;
    const int c0 = hh * SKW;
    const int g = lane >> 2, t = lane & 3;
    const bool hiHalf = ((c0 >> 2) & 1) != 0;
    const int scoff = OFF_SC + (c0 >> 3) * 512 + lane * 16;
    const uint32_t selb = (uint32_t)(2 * (c0 & 3)) * 0x1111u + 0x9180u;
    int slot = 0, rnd = 0, n = 0;
    for (int u = 0;; ++u) {
      int i, m0, nm;
      if (!get_unit(u, cta, Gs, NI, qmax, bal, i, m0, nm)) break;
      const bool act = (mg * MPW >= m0) && (mg * MPW < m0 + nm);
      const int kind = i >= I13 * E;
      const int ii = kind ? i - I13 * E : i;
      const int k = kind ? ii / I2 : ii / I13;
      const int grp = kind ? ii - k * I2 : ii - k * I13;
      const int e = tl->exp_[k], ne = tl->ne[k];
      if (!act) {
        for (int s = 0; s < NKS; ++s) {
          mbar_wait(smem_u32(&tl->full[slot]), (uint32_t)(rnd & 1));
          __syncwarp();
          if (lane == 0) mbar_arrive(smem_u32(&tl->empty[slot]));
          if (++slot == nst) { slot = 0; ++rnd; }
        }
        if (hh == 0) {
          const int b = n & (NB - 1);
          if (n >= NB) mbar_wait(smem_u32(&tl->ifree[b]), (uint32_t)(((n / NB) - 1) & 1));
          __syncwarp();
          if (lane == 0) mbar_arrive(smem_u32(&tl->idone[b]));
        }
        ++n;
        continue;
      }
      const float gsc = (kind ? a.gs2[e] : a.gs13[e]) * 256.f;
      float nwv[MPW][2];
#pragma unroll
      for (int m = 0; m < MPW; ++m) {
        nwv[m][0] = 1.f; nwv[m][1] = 1.f;
        if (kind && hh == 0) {
          const int mi = grp * NMT + mg * MPW + m;
          nwv[m][0] = a.nw[16 * mi + g];
          nwv[m][1] = a.nw[16 * mi + g + 8];
        }
      }
      float acc[MPW][2][4];
#pragma unroll
      for (int m = 0; m < MPW; ++m)
#pragma unroll
        for (int q = 0; q < 4; ++q) { acc[m][0][q] = 0.f; acc[m][1][q] = 0.f; }
      for (int s = 0; s < NKS; ++s) {
        mbar_wait(smem_u32(&tl->full[slot]), (uint32_t)(rnd & 1));
        const unsigned char* sbase = smem + (size_t)slot * STAGE_B;
        if constexpr (!MEMONLY) {
          uint32_t sx[MPW], sy[MPW];
          uint4 sv4[MPW];
#pragma unroll
          for (int m = 0; m < MPW; ++m) {
            sv4[m] = *reinterpret_cast<const uint4*>(sbase + scoff + (mg * MPW + m) * SC_B);
            sx[m] = hiHalf ? sv4[m].z : sv4[m].x;
            sy[m] = hiHalf ? sv4[m].w : sv4[m].y;
          }
          const unsigned char* bp = sbase + OFF_B + g * BROW + c0 * 128 + t * 32;
          const unsigned char* cp = sbase + (mg * MPW) * CODE_B + c0 * 512 + lane * 16;
#pragma unroll
          for (int ci = 0; ci < SKW; ++ci) {
            const uint4 xb0 = *reinterpret_cast<const uint4*>(bp + ci * 128);
            const uint4 xb1 = *reinterpret_cast<const uint4*>(bp + ci * 128 + 16);
#pragma unroll
            for (int m = 0; m < MPW; ++m) {
              const uint4 cwd = *reinterpret_cast<const uint4*>(cp + m * CODE_B + ci * 512);
              uint32_t sg;
              if constexpr (SKW == 8) {
                sg = prmt((ci >> 2) ? sv4[m].z : sv4[m].x, (ci >> 2) ? sv4[m].w : sv4[m].y,
                          (uint32_t)(2 * (ci & 3)) * 0x1111u + 0x9180u) * 16u + 0x77007700u;
              } else {
                sg = prmt(sx[m], sy[m], selb + (uint32_t)ci * 0x2222u) * 16u + 0x77007700u;
              }
              const uint32_t wv[4] = {cwd.x, cwd.y, cwd.z, cwd.w};
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                uint32_t A0, A1, A2, A3;
                decode_x8(wv[j], sg, A0, A1, A2, A3);
                const uint32_t b0 = (j & 1) ? ((j & 2) ? xb1.z : xb0.z) : ((j & 2) ? xb1.x : xb0.x);
                const uint32_t b1 = (j & 1) ? ((j & 2) ? xb1.w : xb0.w) : ((j & 2) ? xb1.y : xb0.y);
                mma16816(acc[m][j & 1], A0, A1, A2, A3, b0, b1);
              }
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&tl->empty[slot]));
        if (++slot == nst) { slot = 0; ++rnd; }
      }
      float A[MPW][4];
#pragma unroll
      for (int m = 0; m < MPW; ++m)
#pragma unroll
        for (int q = 0; q < 4; ++q) A[m][q] = acc[m][0][q] + acc[m][1][q];
      const int pb = u & 1;
      if constexpr (KH > 1) {
        if (hh > 0) {
#pragma unroll
          for (int m = 0; m < MPW; ++m)
#pragma unroll
            for (int q = 0; q < 4; ++q) tl->part[pb][hh - 1][mg * MPW + m][q][lane] = A[m][q];
          bar_arrive_n(1 + mg, 32 * KH);
        } else {
          named_bar(1 + mg, 32 * KH);
#pragma unroll
          for (int h2 = 0; h2 < KH - 1; ++h2)
#pragma unroll
            for (int m = 0; m < MPW; ++m)
#pragma unroll
              for (int q = 0; q < 4; ++q) A[m][q] = A[m][q] + tl->part[pb][h2][mg * MPW + m][q][lane];
        }
      }
      const int b = n & (NB - 1);
      if (hh == 0) {
        if (n >= NB) mbar_wait(smem_u32(&tl->ifree[b]), (uint32_t)(((n / NB) - 1) & 1));
        if (kind == 0) {
#pragma unroll
          for (int m = 0; m < MPW; ++m) {
            const int mi = grp * NMT + mg * MPW + m;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int j = 2 * t + h;
              if (j < ne) {
                const int pr = tl->pl[k][j];
                const float hg = A[m][h] * gsc;
                const float hu = A[m][2 + h] * gsc;
                const float sgate = hg / (1.f + ex2f(-hg * LOG2E));
                a.inter[(size_t)pr * KD + 8 * mi + g] = f2bf(sgate * hu);
              }
            }
          }
        } else {
#pragma unroll
          for (int m = 0; m < MPW; ++m) {
            const int mt = mg * MPW + m;
            const int mi = grp * NMT + mt;
            float q[2] = {0.f, 0.f};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int j = 2 * t + h;
              if (j < ne) {
                const int pr = tl->pl[k][j];
                const float y0 = A[m][h] * gsc;
                const float y1 = A[m][2 + h] * gsc;
                const int r0 = 16 * mi + g;
                a.y[(size_t)pr * KD + r0] = f2bf(y0);
                a.y[(size_t)pr * KD + r0 + 8] = f2bf(y1);
                const float u0 = y0 * nwv[m][0], u1 = y1 * nwv[m][1];
                q[h] = u0 * u0 + u1 * u1;
              }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              q[h] += __shfl_xor_sync(0xffffffffu, q[h], 4);
              q[h] += __shfl_xor_sync(0xffffffffu, q[h], 8);
              q[h] += __shfl_xor_sync(0xffffffffu, q[h], 16);
            }
            if (g == 0) { tl->ssw[b][mt][2 * t] = q[0]; tl->ssw[b][mt][2 * t + 1] = q[1]; }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&tl->idone[b]));
      }
      ++n;
    }
  } else {
    if (lane < P) tl->twv[lane] = a.tw[lane];
    if (lane + 32 < P) tl->twv[lane + 32] = a.tw[lane + 32];
    int n = 0;
    for (int u = 0;; ++u) {
      int i, m0, nm;
      if (!get_unit(u, cta, Gs, NI, qmax, bal, i, m0, nm)) break;
      const int kind = i >= I13 * E;
      const int ii = kind ? i - I13 * E : i;
      const int k = kind ? ii / I2 : ii / I13;
      const int grp = kind ? ii - k * I2 : ii - k * I13;
      const int e = tl->exp_[k], ne = tl->ne[k];
      const int b = n & (NB - 1);
      mbar_wait_h(smem_u32(&tl->idone[b]), (uint32_t)((n / NB) & 1));
      if (kind == 0) {
        if (lane == 0) red_release_add(a.cnt + e, nm);
      } else {
        for (int q = lane; q < ne * nm; q += 32) {
          const int j = q / nm, r = q - j * nm;
          a.ssp[((size_t)e * 8 + j) * MT2 + grp * NMT + m0 + r] = tl->ssw[b][m0 + r][j];
        }
        __syncwarp();
        if (lane == 0) red_release_add(a.cnt + C_DONE, nm);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&tl->ifree[b]));
      ++n;
    }
  }

  cta_bar();
  if (trig == 2) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const bool tf = (a.flags & (1 << 22)) != 0;
  const bool finw = tf ? (cta < 16 * T) : (cta < KD / 32);
  const int tk = tf ? (cta >> 4) : (lane >> 2);
  const int col = tf ? (256 * (cta & 15) + 8 * lane) : (32 * cta + 8 * (lane & 3));
  float4 nm0 = make_float4(0.f, 0.f, 0.f, 0.f), nm1 = nm0;
  if (warp == 0 && finw) {
    const float4* nr = reinterpret_cast<const float4*>(a.nw + col);
    nm0 = nr[0];
    nm1 = nr[1];
  }
  if (tid == 0) {
    const int target = MT2 * E;
    unsigned it = 0;
    const bool sp = (a.flags & (1 << 25)) != 0;
    while (ld_acquire(a.cnt + C_DONE) < target) {
      if (++it > SPIN_CAP) { atomicExch(a.err + 2, 1); break; }
      if (!sp) __nanosleep(40);
    }
  }
  cta_bar();
  if (trig == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (warp == NCW + 1) {
    int last = 0;
    if (lane == 0) last = (atom_add_acq_rel(a.cnt + C_EXIT, 1) == G - 1) ? 1 : 0;
    last = __shfl_sync(0xffffffffu, last, 0);
    if (last) {
      for (int q = lane; q < NCNT; q += 32) a.cnt[q] = 0;
    }
  } else if (finw) {
    uint4 v[8];
    if (warp == 0) {
#pragma unroll
      for (int s2 = 0; s2 < 8; ++s2) {
        v[s2] = make_uint4(0u, 0u, 0u, 0u);
        if (tk < T && tl->lid[8 * tk + s2] >= 0) v[s2] = __ldcg(reinterpret_cast<const uint4*>(a.y + (size_t)(8 * tk + s2) * KD + col));
      }
    } else if (tf) {
      if (warp <= 8) {
        const int pr = 8 * tk + warp - 1;
        const int le = tl->lid[pr];
        if (le >= 0) {
          const float4* sp = reinterpret_cast<const float4*>(a.ssp + ((size_t)le * 8 + tl->rank[pr]) * MT2 + NMT * lane);
          const float4 p0 = __ldcg(sp), p1 = __ldcg(sp + 1);
          float q = p0.x;
          q += p0.y; q += p0.z; q += p0.w;
          q += p1.x; q += p1.y; q += p1.z; q += p1.w;
          q += __shfl_xor_sync(0xffffffffu, q, 16);
          q += __shfl_xor_sync(0xffffffffu, q, 8);
          q += __shfl_xor_sync(0xffffffffu, q, 4);
          q += __shfl_xor_sync(0xffffffffu, q, 2);
          q += __shfl_xor_sync(0xffffffffu, q, 1);
          if (lane == 0) tl->cfa[pr] = tl->twv[pr] * rsqrtf_(q * (1.f / KD) + POST_EPS);
        }
      }
    } else if (warp <= NCW) {
      float4 part[4][2];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int pr = warp - 1 + NCW * r;
        part[r][0] = make_float4(0.f, 0.f, 0.f, 0.f);
        part[r][1] = part[r][0];
        if (pr < P) {
          const int le = tl->lid[pr];
          if (le >= 0) {
            const float4* sp = reinterpret_cast<const float4*>(a.ssp + ((size_t)le * 8 + tl->rank[pr]) * MT2 + NMT * lane);
            part[r][0] = __ldcg(sp);
            part[r][1] = __ldcg(sp + 1);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int pr = warp - 1 + NCW * r;
        if (pr < P && tl->lid[pr] >= 0) {
          float q = part[r][0].x;
          q += part[r][0].y; q += part[r][0].z; q += part[r][0].w;
          q += part[r][1].x; q += part[r][1].y; q += part[r][1].z; q += part[r][1].w;
          q += __shfl_xor_sync(0xffffffffu, q, 16);
          q += __shfl_xor_sync(0xffffffffu, q, 8);
          q += __shfl_xor_sync(0xffffffffu, q, 4);
          q += __shfl_xor_sync(0xffffffffu, q, 2);
          q += __shfl_xor_sync(0xffffffffu, q, 1);
          if (lane == 0) tl->cfa[pr] = tl->twv[pr] * rsqrtf_(q * (1.f / KD) + POST_EPS);
        }
      }
    }
    named_bar(1, 32 * (NCW + 1));
    if (warp == 0 && tk < T) {
      float acc[8];
#pragma unroll
      for (int q2 = 0; q2 < 8; ++q2) acc[q2] = 0.f;
#pragma unroll
      for (int s2 = 0; s2 < 8; ++s2) {
        if (tl->lid[8 * tk + s2] >= 0) {
          const float cf = tl->cfa[8 * tk + s2];
          acc[0] += cf * bf2f_lo(v[s2].x); acc[1] += cf * bf2f_hi(v[s2].x);
          acc[2] += cf * bf2f_lo(v[s2].y); acc[3] += cf * bf2f_hi(v[s2].y);
          acc[4] += cf * bf2f_lo(v[s2].z); acc[5] += cf * bf2f_hi(v[s2].z);
          acc[6] += cf * bf2f_lo(v[s2].w); acc[7] += cf * bf2f_hi(v[s2].w);
        }
      }
      uint4 o;
      o.x = f2bf2(acc[0] * nm0.x, acc[1] * nm0.y);
      o.y = f2bf2(acc[2] * nm0.z, acc[3] * nm0.w);
      o.z = f2bf2(acc[4] * nm1.x, acc[5] * nm1.y);
      o.w = f2bf2(acc[6] * nm1.z, acc[7] * nm1.w);
      *reinterpret_cast<uint4*>(a.out + (size_t)tk * KD + col) = o;
    }
  }
}

template <int MO>
static int launch_t(const Args& a, int grid, size_t smem, cudaStream_t stream, int pdl) {
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(ct8a_kernel<MO>, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
    if (e != cudaSuccess) return 200 + (int)e;
    e = cudaFuncSetAttribute(ct8a_kernel<MO>, cudaFuncAttributePreferredSharedMemoryCarveout,
                             (int)cudaSharedmemCarveoutMaxShared);
    if (e != cudaSuccess) return 300 + (int)e;
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, ct8a_kernel<MO>, a);
  return e == cudaSuccess ? 0 : 100 + (int)e;
}

template <int MO>
static int attrs_t(int* regs, int* local) {
  cudaFuncAttributes fa;
  cudaError_t e = cudaFuncGetAttributes(&fa, ct8a_kernel<MO>);
  if (e != cudaSuccess) return 100 + (int)e;
  *regs = fa.numRegs; *local = (int)fa.localSizeBytes;
  return 0;
}

}

extern "C" int ct8a_smem(int nst) { return nst * ct8a::STAGE_B + ct8a::TAIL_B; }
extern "C" int ct8a_ssp_floats() { return 32 * 8 * ct8a::MT2; }

extern "C" int ct8a_launch(const void* r13, const void* gs13, const void* r2, const void* gs2, const void* x,
                           const void* ids, const void* tw, const void* lsp, const void* nw, void* inter, void* y,
                           void* ssp, void* gpart, void* cnt, void* err, void* out, void* st, int T, int nst, int flags,
                           int mo, int grid, int pdl, void* stream) {
  using namespace ct8a;
  (void)gpart;
  if (T < 1 || T > 8 || nst < 2 || nst > MAXST || grid > MAXG) return 1;
  if (r13 == nullptr || r2 == nullptr) return 3;
  Args a;
  a.r13 = (const uint4*)r13; a.gs13 = (const float*)gs13; a.r2 = (const uint4*)r2; a.gs2 = (const float*)gs2;
  a.x = (const uint16_t*)x; a.ids = (const int*)ids; a.tw = (const float*)tw; a.lsp = (const int*)lsp;
  a.nw = (const float*)nw; a.inter = (uint16_t*)inter; a.y = (uint16_t*)y; a.ssp = (float*)ssp;
  a.cnt = (int*)cnt; a.err = (int*)err; a.out = (uint16_t*)out;
  a.st = (unsigned long long*)st; a.T = T; a.nst = nst; a.flags = flags;
  const size_t smem = (size_t)ct8a_smem(nst);
  if (smem > 232448) return 4;
  cudaStream_t s = (cudaStream_t)stream;
  if (mo == 0) return launch_t<0>(a, grid, smem, s, pdl);
  if (mo == 1) return launch_t<1>(a, grid, smem, s, pdl);
  return 2;
}

extern "C" int ct8a_regs(int mo, int* regs, int* local, int* maxthr) {
  using namespace ct8a;
  *maxthr = NTH;
  if (mo == 0) return attrs_t<0>(regs, local);
  if (mo == 1) return attrs_t<1>(regs, local);
  return 2;
}
#define F2PAD_N 2048
template <int N> __global__ void f2pad_k(float* p) {
#pragma unroll
  for (int i = 0; i < N; ++i) p[threadIdx.x + 32 * i] = p[threadIdx.x + 32 * i] * 1.0001f + 0.5f;
}
extern "C" int f2pad_load(int* regs) {
  cudaFuncAttributes a;
  cudaError_t e = cudaFuncGetAttributes(&a, f2pad_k<F2PAD_N>);
  *regs = e == cudaSuccess ? a.numRegs : -1;
  return (int)e;
}
"""


def _kit_make_kct8a2(kit):
	NST, QLOG, TRIG, PREW, MAXG = 3, 3, 2, 1, 136
	EXTRA = (1 << 22) | (1 << 24) | (1 << 25) | (1 << 4) | (6 << 5)
	BASE = 1 | (QLOG << 16) | (TRIG << 13) | EXTRA
	ws = {}

	def load(lib):
		V, I = ctypes.c_void_p, ctypes.c_int
		lib.f2pad_load.argtypes = [ctypes.POINTER(I)]
		lib.f2pad_load.restype = I
		_pr = I()
		print(f"[f2pad] n 2048 rc {lib.f2pad_load(ctypes.byref(_pr))} regs {_pr.value}", flush=True)
		lib.ct8a_launch.argtypes = [V] * 17 + [I] * 6 + [V]
		lib.ct8a_launch.restype = I
		lib.ct8a_regs.argtypes = [I, ctypes.POINTER(I), ctypes.POINTER(I), ctypes.POINTER(I)]
		lib.ct8a_regs.restype = I
		lib.ct8a_ssp_floats.restype = I
		r, l, m = I(), I(), I()
		rc = lib.ct8a_regs(0, ctypes.byref(r), ctypes.byref(l), ctypes.byref(m))
		if rc or l.value:
			raise RuntimeError(f"ct8a attrs rc {rc} local {l.value}")
		if lib.ct8a_ssp_floats() > ws["ssp"].numel():
			raise RuntimeError("ct8a ssp scratch too small")
		return f"regs {r.value} local {l.value} threads {m.value} nst {NST} flags {BASE:#x} prew {PREW}"

	def merge(codes, scales):
		ne_, ni = codes.shape[0], codes.shape[1] // 8
		c = codes.view(torch.uint8).view(ne_, ni, 8, 8, 8, 512).permute(0, 1, 3, 2, 4, 5).reshape(ne_, ni, 8, 32768)
		sc = scales.view(torch.uint8).view(ne_, ni, 8, 8, 512).permute(0, 1, 3, 2, 4).reshape(ne_, ni, 8, 4096)
		return torch.cat((c, sc), dim=-1).contiguous()

	def setup(state, weights):
		bank = state.get("cm7_bank")
		if bank is None or bank.get("c13x") is None or bank.get("c2x") is None:
			raise ValueError("no cuda7 X8 bank (ct8a repacks c13x / c2x)")
		dev = bank["nw"].device
		z = lambda n, dt: torch.zeros(n, dtype=dt, device=dev)
		ws.update(bank=bank, r13=merge(_x7c_codes(bank["c13x"]), bank["s13"]), r2=merge(_x7c_codes(bank["c2x"]), bank["s2"]),
			inter=z((64, 4096), torch.bfloat16), y=z((64, 4096), torch.bfloat16), ssp=z(32 * 8 * 256, torch.float32),
			cnt=z(256, torch.int32), err=z(4, torch.int32),
			sms=min(MAXG, torch.cuda.get_device_properties(dev).multi_processor_count))

	def run(state, x, ids, tw, lst, out):
		b, P = ws["bank"], kit.ptr
		pdl = kit.pdl0()
		fl = BASE
		if PREW and pdl and torch.cuda.is_current_stream_capturing():
			ok1, why1 = kit.g("_sk816_join")(ids)
			ok2, why2 = kit.g("_sk816_join")(lst) if ok1 else (False, "-")
			kit.log(f"join {'LEGAL' if ok1 and ok2 else 'fall'}: ids {why1} / lst {why2}", key=("join", ok1 and ok2))
			if ok1 and ok2:
				fl |= 0x1000
		rc = kit.lib().ct8a_launch(P(ws["r13"]), P(b["gs13"]), P(ws["r2"]), P(b["gs2"]), P(x), P(ids), P(tw), P(lst),
			P(b["nw"]), P(ws["inter"]), P(ws["y"]), P(ws["ssp"]), None, P(ws["cnt"]),
			P(ws["err"]), P(out), None, int(x.shape[0]), NST, fl, 0, ws["sms"], pdl, kit.stream())
		if rc:
			raise RuntimeError(f"ct8a_launch rc {rc}")
		_u8_mark(out, ws["cnt"])

	return {"load": load, "setup": setup, "run": run, "tokens": lambda T: 2 <= T <= 8}


_kit_r = _KitFam("kct8a2", (8,), 80, KIT_KCT8A2_CUDA_SRC)


_kit_r.hooks = _kit_make_kct8a2(_kit_r)


_kit_register(_kit_r)


del _kit_r


CT1A_CUDA_SRC = r"""#include <cuda_runtime.h>
#include <stdint.h>
#define DEVI static __device__ __forceinline__

namespace ct1a {
constexpr int KD = 4096;
constexpr int NE = 32;
constexpr int NEXP = 256;
constexpr int TOPK = 8;
constexpr int MT13 = 512;
constexpr int MT2 = 256;
constexpr int TCODE = 32768;
constexpr int TSC = 4096;
constexpr int TBYTES = TCODE + TSC;
constexpr int NRB4 = 4;
constexpr int DNMAX = 2;
constexpr int HW = KD / 2;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float POST_EPS = 1e-8f;
constexpr unsigned SPIN_CAP = 1u << 26;
constexpr unsigned FULLM = 0xffffffffu;

template <int NCW, int NST, int NRB = NRB4>
struct Lay {
  static constexpr int OFF_RING = 0;
  static constexpr int OFF_RED = OFF_RING + NST * TBYTES;
  static constexpr int OFF_YS = OFF_RED + NRB * NCW * 64;
  static constexpr int OFF_SSM = OFF_YS + 8 * 16 * DNMAX * 2;
  static constexpr int OFF_BAR = OFF_SSM + 8 * DNMAX * 4;
  static constexpr int NBAR = 5 * NST + 2 * NRB + 8 + 2 + 8;
  static constexpr int TOTAL = OFF_BAR + NBAR * 8;
  static constexpr int OFF_PNE = (TOTAL + 127) / 128 * 128;
  static constexpr int TOTAL_PNE = OFF_PNE + 64 + KD * 2 + KD * 4;
};

struct Args {
  const unsigned char* c13;
  const unsigned char* s13;
  const unsigned char* c2;
  const unsigned char* s2;
  const float* gs13;
  const float* gs2;
  const float* nw;
  const uint16_t* x;
  const int* ids;
  const float* tw;
  const int* lsp;
  int local_start;
  uint16_t* out;
  unsigned long long* hbuf;
  uint16_t* ybuf;
  float* ssp;
  unsigned* sync;
  int mode;
  int pdl;
  int trig;
  const unsigned char* pfp;
  unsigned long long pfb;
  unsigned long long* trace;
  int dbg;
  uint32_t mul3, mul4;
  uint32_t mulhi;
  uint32_t mul8, mul2b, mul5;
  uint32_t ms20, ms12;
  int pfw;
  int endpoll;
  int owngate;
  int pollns;
  int nostream;
  int nocomp;
  int nofence;
  int nore;
  int nofull;
  int early;
  int fastdiv;
  int nosleep;
  int rssp;
  int qb;
  int pre_on;
  int pre;
  const float* pw;
  float peps;
  int pne;
};

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
DEVI void ct_trap() { asm volatile("trap;\n"); }
DEVI bool mbar_test(uint32_t bar, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  return ok != 0;
}
DEVI void mbar_wait(uint32_t bar, uint32_t par) {
  for (unsigned it = 0;; ++it) {
    uint32_t ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(par) : "memory");
    if (ok) return;
    if (it > SPIN_CAP) ct_trap();
  }
}
DEVI void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI uint4 lds128(uint32_t ad) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(ad));
  return v;
}
DEVI uint2 lds64(uint32_t ad) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(ad));
  return v;
}
DEVI void sts32f(uint32_t ad, float v) { asm volatile("st.shared.f32 [%0], %1;\n" ::"r"(ad), "f"(v) : "memory"); }
DEVI unsigned ld_relaxed(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI void red_relaxed_add(unsigned* p, unsigned v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
DEVI void st_relaxed_b64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" ::"l"(p), "l"(v) : "memory");
}
DEVI void st_relaxed_u32(void* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
DEVI void ld_relaxed_2x64(const unsigned long long* p, uint32_t& d0, uint32_t& t0, uint32_t& d1, uint32_t& t1) {
  unsigned long long u0, u1;
  asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];\n" : "=l"(u0), "=l"(u1) : "l"(p) : "memory");
  d0 = (uint32_t)u0; t0 = (uint32_t)(u0 >> 32);
  d1 = (uint32_t)u1; t1 = (uint32_t)(u1 >> 32);
}
DEVI void ld_relaxed_v4(const float* p, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "l"(p) : "memory");
}
DEVI uint32_t ldv_nc_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI uint4 ldv_nc_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)
               : "memory");
  return v;
}
DEVI void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI float ex2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI float rsqrtf_(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI uint16_t f2bf(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(r) : "f"(x));
  return r;
}
DEVI float bf2f(uint16_t v) { return __uint_as_float(((uint32_t)v) << 16); }

template <int XD>
DEVI void decode_raw(uint32_t w, uint32_t mul3, uint32_t mul4, uint32_t mulhi, uint32_t& a0, uint32_t& a1,
                     uint32_t& a2, uint32_t& a3) {
  (void)mul4; (void)mulhi;
  uint32_t h, pa, pc;
  asm("shf.l.wrap.b32 %0, %1, %1, %2;\n" : "=r"(h) : "r"(w), "r"(5));
  asm("lop3.b32 %0, %1, %2, %3, 0x28;\n" : "=r"(pa) : "r"(w), "r"(h), "n"(0x10381038u));
  asm("lop3.b32 %0, %1, %2, %3, 0x28;\n" : "=r"(pc) : "r"(w), "r"(h), "n"(0x0E040E04u));
  asm("shf.l.wrap.b32 %0, %1, %1, %2;\n" : "=r"(a1) : "r"(pc), "r"(13));
  a0 = w & 0x81C081C0u;
  a2 = h & 0x81C081C0u;
  a3 = pa * mul3;
}
DEVI void mbar_wait_u(uint32_t bar, uint32_t par) {
  asm volatile("{\n .reg .pred p;\n$Lu:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra $Lu;\n}\n"
               ::"r"(bar), "r"(par) : "memory");
}
DEVI float sc_f32(uint32_t sh) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(sh), "r"(0x07F00000u), "r"(0x38000000u));
  return __uint_as_float(r);
}
DEVI uint32_t bf2_mul_2p64(uint32_t v) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(v), "r"(0x5F805F80u));
  return r;
}

struct Route {
  int E;
  int e;
  float tw;
  int b13, n13, st13;
  int nst13, nst;
  int d0, dn;
};
struct RouteIn {
  int id, ls;
  float w;
};
DEVI RouteIn route_load(const Args& a, int lane) {
  RouteIn ri;
  ri.id = 0; ri.w = 0.f;
  ri.ls = a.lsp ? (int)ldv_nc_u32(a.lsp) : a.local_start;
  if (lane < TOPK) {
    ri.id = (int)ldv_nc_u32(a.ids + lane);
    ri.w = __uint_as_float(ldv_nc_u32(a.tw + lane));
  }
  return ri;
}
DEVI Route route_make(const RouteIn& ri, int lane) {
  Route r;
  int v = -1;
  if (lane < TOPK) {
    v = (ri.id - ri.ls) % NEXP;
    if (v < 0) v += NEXP;
  }
  const bool loc = lane < TOPK && (unsigned)v < (unsigned)NE;
  const uint32_t m = __ballot_sync(FULLM, loc);
  r.E = __popc(m);
  const int src = lane < r.E ? (int)__fns(m, 0, lane + 1) : 0;
  r.e = __shfl_sync(FULLM, v, src);
  r.tw = __shfl_sync(FULLM, ri.w, src);
  if (lane >= r.E) { r.e = 0; r.tw = 0.f; }
  constexpr unsigned G = 128u;
  const unsigned c = blockIdx.x;
  r.d0 = (int)((c * (unsigned)MT2) / G);
  r.dn = (int)(((c + 1u) * (unsigned)MT2) / G) - r.d0;
  const unsigned tot = (unsigned)(MT13 + MT2) * (unsigned)r.E;
  const int Tc = (int)((c * tot) / G), Tc1 = (int)(((c + 1u) * tot) / G);
  const int Wc = Tc - r.E * r.d0, Wc1 = Tc1 - r.E * (r.d0 + r.dn);
  r.b13 = 0;
  r.n13 = 0;
  if (lane < r.E) {
    r.b13 = (Wc + lane) / r.E;
    r.n13 = (Wc1 + lane) / r.E - r.b13;
  }
  int incl = r.n13;
#pragma unroll
  for (int d = 1; d < 8; d <<= 1) {
    const int u = __shfl_up_sync(FULLM, incl, d);
    if (lane >= d) incl += u;
  }
  r.st13 = incl - r.n13;
  r.nst13 = r.E ? Wc1 - Wc : 0;
  r.nst = r.nst13 + r.E * r.dn;
  return r;
}
struct RouteS { int E, dn, nst13, nst; };
DEVI RouteIn route_load_l(const Args& a, int lane) {
  RouteIn ri;
  ri.id = 0; ri.w = 0.f; ri.ls = 0;
  if (lane < TOPK) {
    ri.ls = a.lsp ? (int)ldv_nc_u32(a.lsp) : a.local_start;
    ri.id = (int)ldv_nc_u32(a.ids + lane);
  }
  return ri;
}
DEVI RouteS route_lean(const RouteIn& ri, int lane) {
  RouteS r;
  int v = -1;
  if (lane < TOPK) {
    v = (ri.id - ri.ls) % NEXP;
    if (v < 0) v += NEXP;
  }
  const bool loc = lane < TOPK && (unsigned)v < (unsigned)NE;
  r.E = __popc(__ballot_sync(FULLM, loc));
  constexpr unsigned G = 128u;
  const unsigned c = blockIdx.x;
  const int d0 = (int)((c * (unsigned)MT2) / G);
  r.dn = (int)(((c + 1u) * (unsigned)MT2) / G) - d0;
  const unsigned tot = (unsigned)(MT13 + MT2) * (unsigned)r.E;
  const int Tc = (int)((c * tot) / G), Tc1 = (int)(((c + 1u) * tot) / G);
  const int Wc = Tc - r.E * d0, Wc1 = Tc1 - r.E * (d0 + r.dn);
  r.nst13 = r.E ? Wc1 - Wc : 0;
  r.nst = r.nst13 + r.E * r.dn;
  return r;
}
DEVI void stage_of(const Route& r, int k, int lane, int& dn, int& s, int& tile, int& jl) {
  if (k < r.nst13) {
    dn = 0;
    s = __popc(__ballot_sync(FULLM, lane < r.E && r.st13 + r.n13 <= k));
    tile = __shfl_sync(FULLM, r.b13, s & 31) + k - __shfl_sync(FULLM, r.st13, s & 31);
    jl = 0;
  } else {
    dn = 1;
    const int kd = k - r.nst13;
    s = kd / r.dn;
    jl = kd - s * r.dn;
    tile = r.d0 + jl;
  }
}
DEVI void issue_quarter(const Args& a, uint32_t ring_u32, uint32_t full0, int sl, int dn, int e, int tile, int q) {
  const size_t mt = (size_t)e * (dn ? MT2 : MT13) + (size_t)tile;
  const unsigned char* cs = (dn ? a.c2 : a.c13) + mt * TCODE;
  const unsigned char* ss = (dn ? a.s2 : a.s13) + mt * TSC;
  const uint32_t dst = ring_u32 + (uint32_t)sl * TBYTES;
  const uint32_t fb = full0 + 8u * (uint32_t)(4 * sl + q);
  mbar_expect_tx(fb, (uint32_t)(TCODE / 4 + TSC / 4));
  tma_load(dst + q * (TCODE / 4), cs + q * (TCODE / 4), (uint32_t)(TCODE / 4), fb);
  tma_load(dst + TCODE + q * (TSC / 4), ss + q * (TSC / 4), (uint32_t)(TSC / 4), fb);
}

template <int CPW>
DEVI void h_issue(const Args& a, int s, int warp, int lane, uint32_t (&d)[4], uint32_t (&tg)[4]) {
  const unsigned long long* p = a.hbuf + (size_t)s * HW + (size_t)warp * (CPW * 32) + lane * 4;
  ld_relaxed_2x64(p, d[0], tg[0], d[1], tg[1]);
  ld_relaxed_2x64(p + 2, d[2], tg[2], d[3], tg[3]);
}
template <int XD>
DEVI void groups_bd_reg(const uint4 (&cw)[4], uint32_t swa, uint32_t swb, const uint32_t (&b)[4][8], uint32_t mul3,
                        uint32_t mul4, uint32_t mulhi, float (&res)[4]) {
  float ag = 0.f, ag8 = 0.f;
#pragma unroll
  for (int gi = 0; gi < 2; ++gi) {
    const uint32_t wv[8] = {cw[2 * gi].x, cw[2 * gi].y, cw[2 * gi].z, cw[2 * gi].w,
                            cw[2 * gi + 1].x, cw[2 * gi + 1].y, cw[2 * gi + 1].z, cw[2 * gi + 1].w};
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      uint32_t a0, a1, a2, a3;
      decode_raw<XD>(wv[q], mul3, mul4, mulhi, a0, a1, a2, a3);
      mma16816(d, a0, a1, a2, a3, b[2 * gi][q], b[2 * gi + 1][q]);
    }
    const uint32_t sw = gi ? swb : swa;
    ag = fmaf(sc_f32(sw * 1048576u), d[0], ag);
    ag = fmaf(sc_f32(sw * 4096u), d[1], ag);
    ag8 = fmaf(sc_f32(sw * 16u), d[2], ag8);
    ag8 = fmaf(sc_f32(sw >> 4), d[3], ag8);
  }
  ag += __shfl_xor_sync(FULLM, ag, 1);
  ag += __shfl_xor_sync(FULLM, ag, 2);
  ag8 += __shfl_xor_sync(FULLM, ag8, 1);
  ag8 += __shfl_xor_sync(FULLM, ag8, 2);
  res[0] = ag;
  res[1] = ag;
  res[2] = ag8;
  res[3] = ag8;
}
DEVI void bd_place(int lane, int gi, const uint32_t (&blk)[8], uint32_t (&b)[4][8]) {
  const int g = lane >> 2, t = lane & 3;
  const bool on = (g & 3) == t;
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const uint32_t v = on ? bf2_mul_2p64(blk[q]) : 0u;
    b[2 * gi][q] = g < 4 ? v : 0u;
    b[2 * gi + 1][q] = g < 4 ? 0u : v;
  }
}
template <int CPW>
DEVI void h_finish_bd(const Args& a, int s, int warp, int lane, uint32_t tag, uint32_t (&d)[4], uint32_t (&tg)[4],
                      uint32_t (&b)[CPW][8]) {
  static_assert(CPW == 4, "h slice layout assumes NCW 16");
  for (unsigned it = 0;; ++it) {
    const bool ok = tg[0] == tag && tg[1] == tag && tg[2] == tag && tg[3] == tag;
    if (__all_sync(FULLM, ok)) break;
    if (it > SPIN_CAP) ct_trap();
    h_issue<CPW>(a, s, warp, lane, d, tg);
  }
  const int g = lane >> 2;
#pragma unroll
  for (int gi = 0; gi < 2; ++gi) {
    uint32_t blk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) blk[k] = __shfl_sync(FULLM, d[k & 3], 16 * gi + 2 * g + (k >> 2));
    bd_place(lane, gi, blk, b);
  }
}

DEVI uint32_t pne_x(uint32_t v, float r, float wl, float wh) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(__uint_as_float(v & 0xffff0000u) * r * wh),
      "f"(__uint_as_float(v << 16) * r * wl));
  return d;
}

template <int NCW, int NST, int DEC, int RW, int XD, int LEAN, int NRB = NRB4>
__global__ void __launch_bounds__((NCW + 2 + RW) * 32, 1) ct1a_kernel(const Args a) {
  static_assert(NST == 2 && DEC == 1 && RW == 1 && XD == 0 && LEAN == 1, "port text: code 1001216 only");
  static_assert(RW == 1 || RW == 2, "R warps");
  static_assert(NCW == 16, "consumer warps");
  constexpr int CPW = 64 / NCW;
  constexpr float GMUL = DEC ? 1180591620717411303424.f : 256.f;
  using L = Lay<NCW, NST, NRB>;
  extern __shared__ __align__(1024) unsigned char smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned char* const ring = smem + L::OFF_RING;
  float* const red = reinterpret_cast<float*>(smem + L::OFF_RED);
  uint16_t* const ys = reinterpret_cast<uint16_t*>(smem + L::OFF_YS);
  float* const ssm = reinterpret_cast<float*>(smem + L::OFF_SSM);
  const uint32_t full0 = smem_u32(smem + L::OFF_BAR);
  const uint32_t empty0 = full0 + 32u * NST, rfull0 = empty0 + 8u * NST, rempty0 = rfull0 + 8u * NRB;
  const uint32_t hready0 = rempty0 + 8u * NRB, dbar = hready0 + 64u, sready = dbar + 8u, own0 = sready + 8u;
  const uint32_t ring_u32 = smem_u32(ring);
  constexpr unsigned G = 128u;
  const unsigned cta = blockIdx.x;

  const bool prew = a.pdl && a.pre_on && warp == NCW;
  if (a.pne && warp < NCW) {
    const uint32_t d = smem_u32(smem + L::OFF_PNE + 64 + KD * 2) + 4u * (256u * warp + 8u * lane);
    const float* s = a.pw + 256 * warp + 8 * lane;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d + 16u), "l"(s + 4) : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  if (a.pdl && !prew) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  RouteIn ri;
  ri.id = 0; ri.w = 0.f; ri.ls = 0;
  if (warp < NCW) ri = route_load_l(a, lane);
  else ri = route_load(a, lane);
  unsigned v15 = 0u, vs = 0u;
  if (lane == 0 && !prew) v15 = ld_relaxed(a.sync + 15);
  if (warp == NCW + 2 && lane < 8) vs = ld_relaxed(a.sync + lane);
  uint32_t bx[CPW][8];
  uint4 xr[CPW][2];
  if (warp < NCW) {
    if (a.pne) {
      xr[0][0] = ldv_nc_v4(a.x + 256 * warp + 8 * lane);
    } else {
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) {
        xr[gi][0] = make_uint4(0u, 0u, 0u, 0u);
        xr[gi][1] = make_uint4(0u, 0u, 0u, 0u);
        if (((lane >> 2) & 3) == (lane & 3)) {
          const uint16_t* xp = a.x + (size_t)(2 * warp + gi) * 128 + (lane >> 2) * 16;
          xr[gi][0] = ldv_nc_v4(xp);
          xr[gi][1] = ldv_nc_v4(xp + 8);
        }
      }
    }
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < NRB; ++i) {
      mbar_init(rfull0 + 8u * i, (uint32_t)NCW);
      mbar_init(rempty0 + 8u * i, 1u);
    }
    for (int i = 0; i < 8; ++i) mbar_init(hready0 + 8u * i, 1u);
    mbar_init(dbar, (uint32_t)RW);
    mbar_init(sready, 1u);
    for (int i = 0; i < 8; ++i) mbar_init(own0 + 8u * i, 1u);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (warp == NCW) {
    if (lane == 0) {
      for (int i = 0; i < 4 * NST; ++i) mbar_init(full0 + 8u * i, 1u);
      for (int i = 0; i < NST; ++i) mbar_init(empty0 + 8u * i, (uint32_t)NCW);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncwarp();
    const Route r0 = route_make(ri, lane);
    const int k1 = r0.nst < NST ? r0.nst : NST;
    const int pq = prew ? a.pre : 64;
    for (int k = 0; k < k1; ++k) {
      int dn, s, tile, jl;
      stage_of(r0, k, lane, dn, s, tile, jl);
      const int e = __shfl_sync(FULLM, r0.e, s & 31);
      if (lane < 4 && 4 * k + lane < pq) {
        issue_quarter(a, ring_u32, full0, k, dn, e, tile, lane);
      }
      __syncwarp();
    }
    if (prew) {
      asm volatile("griddepcontrol.wait;\n" ::: "memory");
      for (int k = pq >> 2; k < k1; ++k) {
        int dn, s, tile, jl;
        stage_of(r0, k, lane, dn, s, tile, jl);
        const int e = __shfl_sync(FULLM, r0.e, s & 31);
        if (lane < 4 && 4 * k + lane >= pq) issue_quarter(a, ring_u32, full0, k, dn, e, tile, lane);
        __syncwarp();
      }
    }
  }
  __syncthreads();
  if (warp < NCW) {
    if (a.pne) {
      const uint32_t pv[4] = {xr[0][0].x, xr[0][0].y, xr[0][0].z, xr[0][0].w};
      float s2 = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float lo = __uint_as_float(pv[k] << 16), hi = __uint_as_float(pv[k] & 0xffff0000u);
        s2 = fmaf(lo, lo, s2);
        s2 = fmaf(hi, hi, s2);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(FULLM, s2, o);
      float* const ssq = reinterpret_cast<float*>(smem + L::OFF_PNE);
      if (lane == 0) ssq[warp] = s2;
      asm volatile("bar.sync 1, %0;\n" ::"r"(NCW * 32) : "memory");
      float sq = 0.f;
#pragma unroll
      for (int i = 0; i < NCW / 4; ++i) {
        const float4 v = reinterpret_cast<const float4*>(ssq)[i];
        sq += v.x; sq += v.y; sq += v.z; sq += v.w;
      }
      const float rs = rsqrtf_(sq * (1.f / KD) + a.peps);
      uint16_t* const xs = reinterpret_cast<uint16_t*>(smem + L::OFF_PNE + 64) + 256 * warp;
      asm volatile("cp.async.wait_all;\n" ::: "memory");
      const float* const pws = reinterpret_cast<const float*>(smem + L::OFF_PNE + 64 + KD * 2) + 256 * warp + 8 * lane;
      const uint4 pw0 = *reinterpret_cast<const uint4*>(pws), pw1 = *reinterpret_cast<const uint4*>(pws + 4);
      *reinterpret_cast<uint4*>(xs + 8 * lane) =
          make_uint4(pne_x(pv[0], rs, __uint_as_float(pw0.x), __uint_as_float(pw0.y)),
                     pne_x(pv[1], rs, __uint_as_float(pw0.z), __uint_as_float(pw0.w)),
                     pne_x(pv[2], rs, __uint_as_float(pw1.x), __uint_as_float(pw1.y)),
                     pne_x(pv[3], rs, __uint_as_float(pw1.z), __uint_as_float(pw1.w)));
      __syncwarp();
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) {
        xr[gi][0] = make_uint4(0u, 0u, 0u, 0u);
        xr[gi][1] = make_uint4(0u, 0u, 0u, 0u);
        if (((lane >> 2) & 3) == (lane & 3)) {
          const uint4* xp = reinterpret_cast<const uint4*>(xs + gi * 128 + (lane >> 2) * 16);
          xr[gi][0] = xp[0];
          xr[gi][1] = xp[1];
        }
      }
    }
    {
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) {
        const uint32_t blk[8] = {xr[gi][0].x, xr[gi][0].y, xr[gi][0].z, xr[gi][0].w,
                                 xr[gi][1].x, xr[gi][1].y, xr[gi][1].z, xr[gi][1].w};
        bd_place(lane, gi, blk, bx);
      }
    }
  }
  const unsigned epoch = __shfl_sync(FULLM, v15, 0) / G;
  const uint32_t tag = epoch + 1u;

  if (warp == NCW) {
    const Route r = route_make(ri, lane);
    for (int k = r.nst < NST ? r.nst : NST; k < r.nst; ++k) {
      const int sl = k % NST;
      if (k >= NST) mbar_wait(empty0 + 8u * sl, (uint32_t)(((k / NST) - 1) & 1));
      int dn, s, tile, jl;
      stage_of(r, k, lane, dn, s, tile, jl);
      const int e = __shfl_sync(FULLM, r.e, s & 31);
      if (lane < 4) issue_quarter(a, ring_u32, full0, sl, dn, e, tile, lane);
      __syncwarp();
    }
    return;
  }

  if (warp == NCW + 1 || (RW == 2 && warp == NCW + 3)) {
    const int rid = warp == NCW + 1 ? 0 : 1;
    const Route r = route_make(ri, lane);
    const float nwr = lane < 16 * r.dn ? __ldg(a.nw + 16 * r.d0 + lane) : 0.f;
    const float gs13 = lane < r.E ? __ldg(a.gs13 + r.e) * GMUL : 0.f;
    const float gs2 = lane < r.E ? __ldg(a.gs2 + r.e) * GMUL : 0.f;
    mbar_wait(sready, 0u);
    for (int k = rid; k < r.nst; k += RW) {
      const int rb = k % NRB;
      int dn, s, tile, jl;
      stage_of(r, k, lane, dn, s, tile, jl);
      mbar_wait(rfull0 + 8u * rb, (uint32_t)((k / NRB) & 1));
      float v = 0.f;
      {
        const int w0 = (lane >> 4) * (NCW / 2);
#pragma unroll
        for (int ww = 0; ww < NCW / 2; ++ww) v += red[(rb * NCW + w0 + ww) * 16 + (lane & 15)];
      }
      v += __shfl_down_sync(FULLM, v, 16);
      __syncwarp();
      if (lane == 0) mbar_arrive(rempty0 + 8u * rb);
      if (!dn) {
        const float gsc = __shfl_sync(FULLM, gs13, s & 31);
        const float vu = __shfl_sync(FULLM, v, (lane + 8) & 31);
        uint32_t hb = 0u;
        if (lane < 8) {
          const float hg = v * gsc, hu = vu * gsc;
          const float sgate = hg / (1.f + ex2f(-hg * LOG2E));
          hb = f2bf(sgate * hu);
        }
        const uint32_t hn = __shfl_down_sync(FULLM, hb, 1);
        if (lane < 8 && !(lane & 1))
          st_relaxed_b64(a.hbuf + (size_t)s * HW + 4 * tile + (lane >> 1),
                         (unsigned long long)(hb | (hn << 16)) | ((unsigned long long)tag << 32));
        const int st = __shfl_sync(FULLM, r.st13, s & 31), n = __shfl_sync(FULLM, r.n13, s & 31);
        __syncwarp();
        if (k == st + n - 1 && lane == 0) {
          red_relaxed_add(a.sync + s, 1u);
          mbar_arrive(own0 + 8u * s);
        }
      } else {
        const float gsc = __shfl_sync(FULLM, gs2, s & 31);
        const float nwv = __shfl_sync(FULLM, nwr, (16 * jl + lane) & 31);
        float sq = 0.f;
        if (lane < 16) {
          const float y = v * gsc;
          const uint16_t yb = f2bf(y);
          ys[s * 16 * DNMAX + 16 * jl + lane] = yb;
          if (a.mode == 1) a.ybuf[(size_t)s * KD + 16 * tile + lane] = yb;
          const float qv = y * nwv;
          sq = qv * qv;
        }
#pragma unroll
        for (int d = 8; d >= 1; d >>= 1) sq += __shfl_xor_sync(FULLM, sq, d);
        if (lane == 0) ssm[s * DNMAX + jl] = sq;
        __syncwarp();
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(dbar);
    return;
  }

  if (warp == NCW + 2) {
    if (a.pdl && a.trig == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    const Route r = route_make(ri, lane);
    const unsigned tgt = (vs / G + 1u) * G;
    asm volatile("" ::"r"(tgt));
    if (lane < r.E && r.n13 == 0) red_relaxed_add(a.sync + lane, 1u);
    __syncwarp();
    if (lane == 0) mbar_arrive(sready);
    const float nws = (a.mode == 0 && lane < 16 * r.dn) ? __ldg(a.nw + 16 * r.d0 + lane) : 0.f;
    for (int s = 0; s < r.E; ++s) {
      const unsigned ts = __shfl_sync(FULLM, tgt, s);
      for (unsigned it = 0;; ++it) {
        int ok = 0;
        if (lane == 0) ok = (int)(ld_relaxed(a.sync + s) - ts) >= 0;
        if (__shfl_sync(FULLM, ok, 0)) break;
        if (it > SPIN_CAP) ct_trap();
      }
      if (lane == 0) {
        mbar_arrive(hready0 + 8u * s);
      }
    }
    if (a.mode == 1 && a.pfp && a.pfb >= 16ull) {
      const unsigned long long U = a.pfb >> 4;
      const unsigned long long lo = (U * cta) / G, hi = (U * (cta + 1ull)) / G;
      for (unsigned long long u = lo + 256ull * (unsigned long long)lane; u < hi; u += 256ull * 32ull) {
        const unsigned long long n = hi - u < 256ull ? hi - u : 256ull;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(a.pfp + 16ull * u),
                     "r"((unsigned)(16ull * n)) : "memory");
      }
    }
    if (r.E > 0) mbar_wait(dbar, 0u);
    float pme = 0.f;
    if (lane < r.E)
      for (int jj = 0; jj < r.dn; ++jj) pme += ssm[lane * DNMAX + jj];
    if (a.mode == 1) {
      if (lane < TOPK) a.ssp[cta * TOPK + lane] = pme;
      if (cta == 0) {
        if (lane < TOPK) a.ssp[G * TOPK + lane] = r.tw;
        if (lane == TOPK) a.ssp[G * TOPK + TOPK] = (float)r.E;
      }
      __syncwarp();
      if (lane == 0) {
        red_relaxed_add(a.sync + 15, 1u);
      }
      return;
    }
    const unsigned par = (epoch & 1u) ^ 1u;
    if (lane < TOPK) st_relaxed_u32(a.ssp + cta * TOPK + lane, (__float_as_uint(pme) & 0x7fffffffu) | (par << 31));
    __syncwarp();
    if (lane == 0) red_relaxed_add(a.sync + 15, 1u);
    float p[TOPK];
#pragma unroll
    for (int s = 0; s < TOPK; ++s) p[s] = 0.f;
    {
      uint32_t u[4][8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const unsigned c = lane + 32u * i;
#pragma unroll
        for (int j = 0; j < 8; ++j) u[i][j] = par << 31;
        if (c < G) {
          ld_relaxed_v4(a.ssp + c * TOPK, u[i][0], u[i][1], u[i][2], u[i][3]);
          ld_relaxed_v4(a.ssp + c * TOPK + 4, u[i][4], u[i][5], u[i][6], u[i][7]);
        }
      }
      for (unsigned it = 0;; ++it) {
        bool ok = true;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int j = 0; j < 8; ++j) ok = ok && ((u[i][j] >> 31) == par);
        if (__all_sync(FULLM, ok)) break;
        if (it > SPIN_CAP) ct_trap();
        __nanosleep(96);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const unsigned c = lane + 32u * i;
          if (c < G) {
            ld_relaxed_v4(a.ssp + c * TOPK, u[i][0], u[i][1], u[i][2], u[i][3]);
            ld_relaxed_v4(a.ssp + c * TOPK + 4, u[i][4], u[i][5], u[i][6], u[i][7]);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) p[j] += __uint_as_float(u[i][j] & 0x7fffffffu);
    }
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
      float v = p[s];
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) v += __shfl_xor_sync(FULLM, v, d);
      const float cf = __shfl_sync(FULLM, r.tw, s) * rsqrtf_(v * (1.f / KD) + POST_EPS);
      if (s < r.E && lane < 16 * r.dn) acc += cf * bf2f(ys[s * 16 * DNMAX + lane]);
    }
    if (lane < 16 * r.dn) a.out[16 * r.d0 + lane] = f2bf(acc * nws);
    return;
  }

  if constexpr (LEAN == 1 && DEC) {
    const RouteS r = route_lean(ri, lane);
    const uint32_t m3 = 8u, m4 = 64u;
    const uint32_t fq0 = full0 + 8u * (uint32_t)(warp >> 2);
    const uint32_t cad0 = ring_u32 + (uint32_t)((2 * warp) * 1024 + lane * 32);
    const uint32_t sad0 = ring_u32 + (uint32_t)(TCODE + ((warp * CPW) >> 3) * 512 + lane * 16 + (((warp * CPW) >> 2) & 1) * 8);
    const uint32_t rad0 = smem_u32(red) + 4u * (uint32_t)(warp * 16 + (lane >> 2));
    int hcur = -1, hpf = -1;
    uint32_t hd[4], ht[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) { hd[q] = 0u; ht[q] = 0u; }
    const int n13 = r.nst13, nst = r.nst, dnn = r.dn;
    uint32_t sl = 0u, par = 0u;
    auto stage = [&](int k) {
      mbar_wait_u(fq0 + 32u * sl, par);
      const uint32_t so = sl * (uint32_t)TBYTES;
      uint4 cw[CPW];
      cw[0] = lds128(cad0 + so);
      cw[1] = lds128(cad0 + so + 16u);
      cw[2] = lds128(cad0 + so + 1024u);
      cw[3] = lds128(cad0 + so + 1040u);
      const uint2 sc2 = lds64(sad0 + so);
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8u * sl);
      par ^= sl;
      sl ^= 1u;
      float res[4];
      groups_bd_reg<0>(cw, sc2.x, sc2.y, bx, m3, m4, 0u, res);
      const uint32_t rb = (uint32_t)k & (uint32_t)(NRB - 1);
      mbar_wait_u(rempty0 + 8u * rb, (uint32_t)(((k / NRB) - 1) & 1));
      if ((lane & 3) == 0) {
        const uint32_t ra = rad0 + rb * (uint32_t)(NCW * 64);
        sts32f(ra, res[0]);
        sts32f(ra + 32u, res[2]);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(rfull0 + 8u * rb);
    };
    static_assert((NRB & (NRB - 1)) == 0, "NRB power of 2");
    for (int k = 0; k < n13; ++k) {
      stage(k);
      if (hpf < 0 && r.E > 0 && mbar_test(hready0, 0u)) {
        h_issue<CPW>(a, 0, warp, lane, hd, ht);
        hpf = 0;
      }
    }
    for (int k = n13; k < nst; ++k) {
      const int kd = k - n13;
      const int s = dnn == 2 ? (kd >> 1) : (dnn == 1 ? kd : kd / dnn);
      if (s != hcur) {
        if (hpf != s) {
          mbar_wait(hready0 + 8u * s, 0u);
          h_issue<CPW>(a, s, warp, lane, hd, ht);
        }
        h_finish_bd<CPW>(a, s, warp, lane, tag, hd, ht, bx);
        hcur = s;
        hpf = -1;
        if (s + 1 < r.E && mbar_test(hready0 + 8u * (s + 1), 0u)) {
          h_issue<CPW>(a, s + 1, warp, lane, hd, ht);
          hpf = s + 1;
        }
      }
      stage(k);
      if (hpf < 0 && hcur + 1 < r.E && mbar_test(hready0 + 8u * (hcur + 1), 0u)) {
        h_issue<CPW>(a, hcur + 1, warp, lane, hd, ht);
        hpf = hcur + 1;
      }
    }
    return;
  }

}

}

typedef void (*ct1a_fn_t)(const ct1a::Args);
static ct1a_fn_t ct1a_fn(int code) {
  switch (code) {
    case 1001216: return ct1a::ct1a_kernel<16, 2, 1, 1, 0, 1>;
    default: return nullptr;
  }
}
static int ct1a_smem(int code) {
  switch (code) {
    case 1001216: return ct1a::Lay<16, 2>::TOTAL;
    default: return 0;
  }
}
static int ct1a_smem_pne(int code) {
  switch (code) {
    case 1001216: return ct1a::Lay<16, 2>::TOTAL_PNE;
    default: return 0;
  }
}
static const void* g_ct1a_pw = nullptr;
static float g_ct1a_peps = 0.f;

extern "C" int ct1a_pne(const void* pw, float peps) {
  if (!pw || (((unsigned long long)(size_t)pw) & 15ull)) return -1;
  g_ct1a_pw = pw;
  g_ct1a_peps = peps;
  return 0;
}

template <int N> __global__ void ct1a_szpad_k(float* p) {
#pragma unroll
  for (int i = 0; i < N; ++i) p[threadIdx.x + 32 * i] = p[threadIdx.x + 32 * i] * 1.0001f + 0.5f;
}
extern "C" int ct1a_attrs(int code, int* out5) {
  ct1a_fn_t f = ct1a_fn(code);
  if (!f) return -1;
  cudaFuncAttributes fa;
  cudaError_t e = cudaFuncGetAttributes(&fa, (const void*)f);
  if (e != cudaSuccess) { (void)cudaGetLastError(); return (int)e; }
  cudaFuncAttributes fp;
  if (cudaFuncGetAttributes(&fp, ct1a_szpad_k<144>) != cudaSuccess) (void)cudaGetLastError();
  out5[0] = fa.numRegs;
  out5[1] = (int)fa.localSizeBytes;
  out5[2] = fa.maxThreadsPerBlock;
  out5[3] = (int)fa.sharedSizeBytes;
  out5[4] = ct1a_smem(code);
  return 0;
}

extern "C" int ct1a_setup(int code) {
  ct1a_fn_t f = ct1a_fn(code);
  if (!f) return -1;
  cudaError_t e = cudaFuncSetAttribute((const void*)f, cudaFuncAttributeMaxDynamicSharedMemorySize, ct1a_smem_pne(code));
  if (e != cudaSuccess) { (void)cudaGetLastError(); return (int)e; }
  return 0;
}

extern "C" int ct1a_launch(int code, const void* c13, const void* s13, const void* c2, const void* s2, const void* gs13,
                           const void* gs2, const void* nw, const void* x, const void* ids, const void* tw,
                           const void* lsp, int local_start, void* out, void* hbuf, void* ybuf, void* ssp, void* sync,
                           int grid, int mode, int pdl, int trig, const void* pfp, long long pfb, void* trace, int dbg,
                           void* stream) {
  ct1a_fn_t f = ct1a_fn(code);
  if (((dbg >> 14) & 1)) grid = 128;
  if (grid != 128) return -1;
  if (!f || grid < 128 || grid > 160 || mode < 0 || mode > 1 || (mode == 1 && !ybuf) || (mode == 0 && !out) ||
      pfb < 0 || (pfb & 15) || (((unsigned long long)(size_t)pfp) & 15ull))
    return -1;
  ct1a::Args a;
  a.c13 = (const unsigned char*)c13; a.s13 = (const unsigned char*)s13;
  a.c2 = (const unsigned char*)c2; a.s2 = (const unsigned char*)s2;
  a.gs13 = (const float*)gs13; a.gs2 = (const float*)gs2; a.nw = (const float*)nw;
  a.x = (const uint16_t*)x; a.ids = (const int*)ids; a.tw = (const float*)tw;
  a.lsp = (const int*)lsp; a.local_start = local_start;
  a.out = (uint16_t*)out; a.hbuf = (unsigned long long*)hbuf; a.ybuf = (uint16_t*)ybuf;
  a.ssp = (float*)ssp; a.sync = (unsigned*)sync;
  a.mode = mode; a.pdl = pdl; a.trig = pdl ? trig : 0;
  a.pfp = (const unsigned char*)pfp; a.pfb = pfp ? (unsigned long long)pfb : 0ull;
  a.trace = (unsigned long long*)trace; a.dbg = dbg & 0xff;
  a.mul3 = 8u; a.mul4 = 64u; a.mulhi = 1u << 30;
  a.mul8 = 8u; a.mul2b = 4u; a.mul5 = 32u;
  a.ms20 = 1u << 20; a.ms12 = 1u << 12;
  a.pfw = (dbg >> 9) & 1;
  a.endpoll = (dbg >> 10) & 1;
  a.owngate = (dbg >> 11) & 1;
  a.pollns = ((dbg >> 12) & 3) == 0 ? 0 : (16 << (2 * ((dbg >> 12) & 3)));
  a.nostream = (dbg >> 15) & 1;
  a.nocomp = (dbg >> 16) & 1;
  a.nofence = (dbg >> 17) & 1;
  a.nore = (dbg >> 18) & 1;
  a.nofull = (dbg >> 19) & 1;
  a.early = (dbg >> 20) & 1;
  a.fastdiv = (dbg >> 21) & 1;
  a.nosleep = (dbg >> 22) & 1;
  a.pre = ((dbg >> 23) & 1) ? ((((dbg >> 26) & 15) == 0) ? 64 : ((((dbg >> 26) & 15) == 15) ? 0 : ((dbg >> 26) & 15))) : 0;
  a.pre_on = (dbg >> 23) & 1;
  a.rssp = (dbg >> 24) & 1;
  a.qb = (dbg >> 25) & 1;
  a.pne = (dbg >> 30) & 1;
  a.pw = (const float*)g_ct1a_pw;
  a.peps = g_ct1a_peps;
  if (a.pne && (!a.pw || !x)) return -1;
  void* argv[] = {(void*)&a};
  cudaLaunchConfig_t cfg;
  cfg.gridDim = dim3((unsigned)grid, 1, 1);
  cfg.blockDim = dim3((unsigned)((code % 100 + 2 + ((code / 10000) % 10 + 1)) * 32), 1, 1);
  cfg.dynamicSmemBytes = (size_t)(a.pne ? ct1a_smem_pne(code) : ct1a_smem(code));
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = pdl ? attr : nullptr;
  cfg.numAttrs = pdl ? 1u : 0u;
  cudaError_t e = cudaLaunchKernelExC(&cfg, (const void*)f, argv);
  if (e != cudaSuccess) { (void)cudaGetLastError(); return (int)e; }
  return 0;
}
"""


CT1A_PART = 96


CT1A_CODE, CT1A_DBG, CT1A_BANK = 1001216, 143803392, "bd"


CT1A_HOFF, CT1A_PF = 1, 1


_CT1A = {"ctx": 0, "pend": None, "rt": None, "seen": set(), "pne": False, "px": None}


_ct1a_build_part0 = _cm_build_part


_ct1a_plan0 = _cm_build_plan


_ct1a_join0 = _cm_join


_ct1a_ready0 = _moe_ready


def _ct1a_log(k, msg):
	if k not in _CT1A["seen"]:
		_CT1A["seen"].add(k)
		print(f"[ct1a] {msg}", flush=True)


def _cm_build_part(part: int) -> str:
	if part != CT1A_PART:
		return _ct1a_build_part0(part)
	from torch.utils.cpp_extension import load_inline
	bdir = tempfile.mkdtemp(prefix=f"okc_dl4_ct1a_{part}_")
	kw = dict(name=f"okc_dl4_ct1a_p{part}", cpp_sources="", cuda_sources="#define CT1A_PROBE 0\n" + CT1A_CUDA_SRC,
		extra_cflags=["-O2"], extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
		build_directory=bdir, verbose=False, is_python_module=False, with_cuda=True)
	try:
		return load_inline(no_implicit_headers=True, **kw)
	except TypeError:
		return load_inline(**kw)


def _cm_build_plan(weights):
	parts, splan = _ct1a_plan0(weights)
	if splan is not None and not splan[0] and _CM_RUNTIME.get("libct1a") is None:
		parts = list(parts) + [CT1A_PART]
	return parts, splan


def _ct1a_load(state):
	lib = _CM_RUNTIME.get("libct1a")
	if lib is not None or state.get("ct1a_failed"):
		return lib
	builder = state.get("cm_builder")
	if builder is None or CT1A_PART not in builder.parts:
		return None
	if CT1A_PART not in builder.res:
		state["ct1a_failed"] = True
		print(f"[moe] ct1a not built: {_cm_parts_report(builder, (CT1A_PART,), 'ct1a')}", flush=True)
		return None
	V, I = ctypes.c_void_p, ctypes.c_int
	lib = ctypes.CDLL(builder.res[CT1A_PART])
	lib.ct1a_attrs.argtypes = [I, ctypes.POINTER(I)]
	lib.ct1a_attrs.restype = I
	lib.ct1a_setup.argtypes = [I]
	lib.ct1a_setup.restype = I
	lib.ct1a_launch.argtypes = [I] + [V] * 11 + [I] + [V] * 5 + [I] * 4 + [V, ctypes.c_longlong, V, I, V]
	lib.ct1a_launch.restype = I
	a = (I * 5)()
	rc = lib.ct1a_setup(CT1A_CODE) or lib.ct1a_attrs(CT1A_CODE, a)
	if rc or a[1]:
		raise RuntimeError(f"ct1a setup / attrs rc {rc} local {a[1]}")
	_CM_RUNTIME["libct1a"] = lib
	print(f"[moe] ct1a built (p{CT1A_PART}={builder.secs.get(CT1A_PART, 0):.0f}s) code {CT1A_CODE} regs {a[0]} "
		f"local {a[1]} threads {a[2]} smem {a[4]}", flush=True)
	return lib


def _cm_join(state, t0: float):
	_ct1a_join0(state, t0)
	try:
		_ct1a_load(state)
	except Exception as e:
		state["ct1a_failed"] = True
		print(f"[moe] ct1a load {type(e).__name__}: {_err_text(e)}", flush=True)


_CT1A_PLACE = ((0, 0, 6, 15), (0, 1, 22, 31), (0, 2, 3, 12), (0, 3, 19, 28), (1, 0, 9, 14), (1, 1, 25, 30),
	(1, 2, 0, 13), (1, 3, 16, 29))


def _ct1a_codes_one(wq, perm):
	mt = perm.numel() // 16
	wp = wq[perm]
	codes = torch.stack((wp & 15, wp >> 4), dim=-1).reshape(mt, 2, 8, 32, 2, 4, 8, 2).to(torch.int64)
	word = torch.zeros((mt, 32, 8, 4, 8), dtype=torch.int64, device=wq.device)
	for h_, r_, es, ss in _CT1A_PLACE:
		v = codes[:, h_, :, :, r_ >> 1, :, :, r_ & 1].permute(0, 2, 1, 3, 4)
		word |= ((v & 7) << es) | ((v >> 3) << ss)
	word = word.reshape(mt, 32, 32, 8)
	return torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)


def _ct1a_scales_one(sf, perm):
	mt = perm.numel() // 16
	s_ = sf.view(torch.uint8)[perm].reshape(mt, 2, 8, 8, 4, 4, 2)
	return s_.permute(0, 3, 2, 5, 4, 1, 6).reshape(mt, 8, 32, 16).contiguous()


def _ct1a_scr(dev, sms):
	return {"hbuf": torch.zeros((TOP_K, 2048), dtype=torch.int64, device=dev),
		"ybuf": torch.zeros((TOP_K, CM_DIM), dtype=torch.bfloat16, device=dev),
		"ssp": torch.zeros(((sms + 2) * TOP_K,), dtype=torch.float32, device=dev),
		"sync": torch.zeros(16, dtype=torch.int32, device=dev)}


def _ct1a_setup(state, weights):
	if _CM_RUNTIME.get("libct1a") is None and CT1A_PART not in getattr(state.get("cm_builder"), "parts", ()):
		raise ValueError("no ct1a build was started")
	cb = state.get("cm3_bank")
	if cb is None or cb.get("enc") != 0 or cb.get("c13x") is None:
		raise ValueError("no standard-decode X8 bank (ct1a checks against c13x / s13 and reads gs13 / gs2 / nw)")
	n = cb["c13x"].shape[0]
	dev = cb["nw"].device
	bank = {}
	for nm, wk, sk, mode in (("13", "w13", "w13_sf", 0), ("2", "w2", "w2_sf", 1)):
		perm = _cm_rows_perm(mode, dev)
		c = torch.stack([_ct1a_codes_one(weights[wk][e], perm) for e in range(n)])
		c = _x7c_codes(_x8_codes(_cm5_p2_codes(c))).contiguous()
		sc = torch.stack([_ct1a_scales_one(weights[sk][e], perm) for e in range(n)])
		ref_sc = cb["s" + nm]
		if not torch.equal(torch.sort(sc.reshape(n, -1), dim=1)[0], torch.sort(ref_sc.reshape(n, -1), dim=1)[0]):
			raise RuntimeError(f"ct1a bank: w{nm} scale bytes are not the cuda3 bank's (per expert multiset)")
		bank["c" + nm + "x"], bank["s" + nm] = c, sc
	for k in ("gs13", "gs2", "nw"):
		bank[k] = cb[k]
	sms = torch.cuda.get_device_properties(dev).multi_processor_count
	grid = 128 if (CT1A_DBG >> 14) & 1 else sms
	state["ct1a"] = {"bank": bank, "sms": sms, "grid": grid, "hand": _ct1a_scr(dev, sms), "board": _ct1a_scr(dev, sms)}
	print(f"[moe] ct1a bank {CT1A_BANK}: c13 {tuple(bank['c13x'].shape)} c2 {tuple(bank['c2x'].shape)} grid {grid}",
		flush=True)


def _ct1a_configs(state, tokens: int):
	if tokens != 1 or state.get("ct1a") is None or _CM_RUNTIME.get("libct1a") is None or state["ct1a"]["sms"] < 128:
		return []
	return [CT1A_CODE]


def _ct1a_no_lid(state, topk_ids, local_start, tokens: int) -> bool:
	return (_CM_RUNTIME.get("libct1a") is not None and tokens == 1 and topk_ids.dtype == torch.int32
		and topk_ids.is_contiguous() and torch.is_tensor(local_start))


def _ct1a_prep(state, topk_ids, local_ids, local_start, tokens: int, cfg):
	ids = topk_ids if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous() else topk_ids.to(torch.int32).contiguous()
	if not torch.is_tensor(local_start):
		local_start = torch.full((1,), int(local_start), dtype=torch.int32, device=ids.device)
	return ids, local_start.to(torch.int32).contiguous()


def _ct1a_compute(state, x, topk_weights, p, cfg):
	ids, lsp = p
	pne = _CT1A["px"] is not None and _CT1A["px"] == x.data_ptr()
	_CT1A["px"] = None
	sc, lib = state["ct1a"], _CM_RUNTIME["libct1a"]
	bank = sc["bank"]
	if tuple(ids.shape) != (1, TOP_K) or x.dtype != torch.bfloat16 or tuple(x.shape) != (1, CM_DIM):
		raise ValueError("ct1a moe: T = 1, ids int32 [1, 8], x BF16 [1, 4096]")
	if not x.is_contiguous() or x.data_ptr() % 16:
		x = x.contiguous().clone()
	tw = topk_weights.to(torch.float32).contiguous()
	w = state["dense"]["unpooler"]
	pdl = int(PDL_CFG.get("moe0", 0) and PDL_CFG["mode"] > 0)
	hoff = bool(CT1A_HOFF and _CT1A["ctx"] and _CT1A["pend"] is None and _t1x_fn() and w.dtype == torch.bfloat16
		and w.is_contiguous() and tuple(w.shape) == (8 * UNPOOL_SLICE, CM_DIM) and w.data_ptr() % 16 == 0)
	dbg = CT1A_DBG | ((1 << 30) if pne else 0)
	pre = 0
	if (dbg >> 23) & 1:
		pre = _u1_pre(ids, tw, lsp) if pdl else 0
		if not pre:
			dbg &= ~(1 << 23)
	P = lambda t: ctypes.c_void_p(t.data_ptr())
	s = sc["hand" if hoff else "board"]
	pfb = (2 * UNPOOL_SLICE * CM_DIM) // (2 if CT1A_PF == 2 else 1) if (hoff and CT1A_PF) else 0
	out = None if hoff else torch.empty((1, CM_DIM), dtype=torch.bfloat16, device=x.device)
	rc = lib.ct1a_launch(int(cfg), P(bank["c13x"]), P(bank["s13"]), P(bank["c2x"]), P(bank["s2"]), P(bank["gs13"]),
		P(bank["gs2"]), P(bank["nw"]), P(x), P(ids), P(tw), P(lsp), 0,
		P(out) if out is not None else None, P(s["hbuf"]), P(s["ybuf"]), P(s["ssp"]), P(s["sync"]),
		sc["sms"], 1 if hoff else 0, pdl, 0, P(w) if pfb else None, pfb, None, dbg,
		ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream))
	if rc:
		raise RuntimeError(f"ct1a launch rc {rc}")
	_ct1a_log((1, hoff, pdl, dbg), f"{'slot hand-off to u1x_unp' if hoff else 'board form'}: code {cfg} dbg {dbg} "
		f"pdl {pdl} pre {pre} grid {sc['grid']} pf {pfb}")
	if not hoff:
		return out
	pend = torch.empty((1, CM_DIM), dtype=torch.bfloat16, device=x.device)
	_CT1A["pend"], _CT1A["rt"] = pend, (ids, tw, lsp)
	return pend


def _ct1a_name(cfg) -> str:
	return f"ct1a_c{cfg}d{CT1A_DBG}{CT1A_BANK}"


def _moe_ready(state, choice) -> bool:
	if choice[0] == "ct1a":
		return _CM_RUNTIME.get("libct1a") is not None and state.get("ct1a") is not None
	return _ct1a_ready0(state, choice)


_ct1a_mc0 = _moe_compute


def _moe_compute(state, x, topk_weights, prep):
	if _CT1A["px"] is not None and prep[0] != "ct1a":
		if _CT1A["px"] == x.data_ptr():
			x = _pre_expert_norm(state, x, 1)
		_CT1A["px"] = None
	return _ct1a_mc0(state, x, topk_weights, prep)


MOE_FAMILIES["ct1a"] = {"setup": _ct1a_setup, "configs": _ct1a_configs, "prep": _ct1a_prep, "compute": _ct1a_compute,
	"name": _ct1a_name, "no_lid": _ct1a_no_lid}


MOE_PIN[1] = ("ct1a", CT1A_CODE)


_U8 = {"builder": None, "lib": None, "pend": None, "w": None}


def _u8_mark(out, cnt):
	_U8["pend"] = (out, cnt)


# ---------------------------------------------------------------------------------------------------------------
# XB board twin (+ state['dense'] placeholder): this problem's interface around the layer file's MoE engine (new code, = MOEBOARD's tail of Oct 27;
# everything above is the layer file's)
# ---------------------------------------------------------------------------------------------------------------

MB_LOCAL = (0, 32)    # (local_start, local_count): this GPU's experts under EP8, the one bank baseline.py prepares
# Tuner routings: "board" = drawn as this problem's inputs are (generate_input's "normal" draw, busiest GPU),
# "layer" = the layer's own layer profiles (MOE_PROFILES at MOE_LOAD_SCALES).
MB_TUNE = "board"
MB_POPULARITY = 0.03  # scale of the draw's heavy-tailed per-expert popularity (TASK.md: real routers' skew)
# the layer picks a family on its first load only (MOE_PICK_MEAN = ()); this problem draws a fresh routing per replay, so
# the board tuner picks on the geometric mean of its three routings (the same _tune_moe knob, here on).
MB_PICK_MEAN = True
# PDL variant of the MoE stage: the layer tunes its MoE families under "m2aem" (the first expert GEMM and the local-id
# kernel launched with programmatic dependent launch); the board file runs them the same way.
MB_PDL = "m2aem"
MB_PDL_VARIANTS = {"off": dict(PDL_OFF), "m2aem": dict(PDL_OFF, mode=2, attn_early=1, moe0=1)}
if MB_TUNE == "board" and MB_PICK_MEAN:
    MOE_PICK_MEAN = tuple(MOE_TUNE_TOKENS)


def _mb_pdl(name: str):
    PDL_CFG.clear()
    PDL_CFG.update(json_copy(MB_PDL_VARIANTS[name]))


def _mb_local_weights(weights, start: int, count: int) -> dict:
    """This GPU's experts [start, start + count) in the layer's weight names (the engine is built for 32 local
    experts, one global scale each, and reads the post-expert norm weight as post_expert_norm)."""
    sl = slice(start, start + count)
    lw = {k: weights[k][sl].contiguous() for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
    lw["post_expert_norm"] = weights["post_norm_w"].contiguous()
    return lw


_moe_inputs_layer = _moe_inputs


def _mb_moe_inputs(state, dev, tokens: int, scale: float, seed: int):
    """One tuning routing drawn as this problem's inputs are: top-8 of uniform router scores plus a heavy-tailed
    (Student-t, 2 dof) per-expert popularity, expert ids rotated by multiples of 32 so this GPU's experts have the
    most pairs of any GPU; weights the normalized top-8 scores. `scale` (the layer's load scale) only varies the seed."""
    seed = int(seed) * 7919 + int(round(1000 * scale))
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((tokens, D_EXPERT), generator=gen, device=dev).to(torch.bfloat16)
    scores = torch.rand((tokens, N_EXPERTS), generator=gen, device=dev)
    z = torch.randn((N_EXPERTS,), generator=gen, device=dev)
    u = torch.rand((N_EXPERTS,), generator=gen, device=dev).clamp(min=1e-12)
    scores = scores + MB_POPULARITY * z / (-u.log()).sqrt()
    vals, ids = scores.topk(TOP_K, dim=-1)
    start, count = state["local"]
    pairs = torch.bincount((ids // count).flatten(), minlength=N_EXPERTS // count)
    ids = ((ids - count * pairs.argmax() + start) % N_EXPERTS).to(torch.int32).contiguous()
    w = (vals / vals.sum(-1, keepdim=True)).float().contiguous()
    ls = state["ls"].clone()
    local_ids = state["bank"]["expert_map"][(ids - ls) % N_EXPERTS].contiguous()
    return x, w, ids, local_ids, ls


def _moe_inputs(state, dev, tokens: int, scale: float, seed: int):
    if MB_TUNE == "board":
        return _mb_moe_inputs(state, dev, tokens, scale, seed)
    return _moe_inputs_layer(state, dev, tokens, scale, seed)


def _mb_warm(state, seen) -> bool:
    """the layer's _warm_sglang 'experts' step: first calls of the expert path, and Marlin's eager time at block 16
    (stage D, the MoE tuner, runs only when that is quick)."""
    dev = state["dev"]
    tokens = 2
    ids = torch.arange(TOP_K, device=dev, dtype=torch.int32).repeat(tokens, 1).contiguous()
    ls = state["ls"]
    w = torch.full((tokens, TOP_K), 1.0 / TOP_K, device=dev, dtype=torch.float32)
    x = torch.randn(tokens, D_EXPERT, device=dev).to(torch.bfloat16)
    marlin_s = float("inf")
    tc = time.perf_counter()
    try:
        prep = _moe_prep(state, ids, None, ls, tokens, None)
        _moe_compute(state, x, w, prep)
        torch.cuda.synchronize()
        local_ids = prep[2][0]
        t1 = time.perf_counter()
        _moe_compute(state, x, w, _moe_prep(state, ids, local_ids, ls, tokens, None, choice=(MOE_DEFAULT, 16)))
        torch.cuda.synchronize()
        marlin_s = time.perf_counter() - t1
    except Exception as e:
        _note_err(seen, "warm experts", e)
    quick = marlin_s <= MOE_BUILD_LIMIT
    print(f"[warm] experts {time.perf_counter() - tc:.1f}s (Marlin b16 {marlin_s:.2f}s)"
          f"{'' if quick else ': Marlin slow at block 16, MoE tuner off'}", flush=True)
    return quick


def _mb_tune(state, t0: float):
    flush = _flush_buffer(state["dev"])
    seen = set()
    try:
        _cm_join(state, t0)
    except Exception as e:
        print(f"[moe] join {type(e).__name__}: {_err_text(e)}", flush=True)
    quick = _mb_warm(state, seen)
    try:
        tm, t_sg = _tune_lid(state, flush)
        state["fuse"]["lid"] = tm <= t_sg + 0.5
        print(f"[fuse] lid {'on' if state['fuse']['lid'] else 'off'} {tm:.2f}us vs sg {t_sg:.2f}us", flush=True)
    except Exception as e:
        _note_err(seen, "lid", e)
    moe_lines = ["off"]
    if quick:
        try:
            moe_lines = _tune_moe(state, t0, flush, seen)
        except Exception as e:
            state["moe_plan"].clear()
            moe_lines = ["stopped"]
            print(f"[moe] stopped {type(e).__name__}: {_err_deep(e)}", flush=True)
    libs = " | ".join(f"{f} lib {'on' if _CM_RUNTIME.get(CM7_SPECS[f]['lib']) is not None else 'off'}" for f in CM7_SPECS)
    print(f"[picks] moe {' '.join(moe_lines)} | tune {MB_TUNE} pick-mean {int(bool(MOE_PICK_MEAN))} pdl {MB_PDL} | "
          f"lid {'on' if state['fuse']['lid'] else 'off'} | {state.get('_join', 'no builds')} | {libs}", flush=True)


def prepare(weights: Weights):
    t0 = time.perf_counter()
    start, count = MB_LOCAL
    lw = _mb_local_weights(weights, start, count)
    parts, splan = _cm_build_plan(lw)
    builder = None
    if parts:
        try:
            builder = _CmBuilder(parts)
        except Exception as e:
            print(f"[moe] build start failed {type(e).__name__}: {_err_text(e)}", flush=True)
    dev = lw["w13"].device
    state = {"dev": dev, "local": (start, count), "ls": torch.full((1,), start, dtype=torch.int32, device=dev),
             "bank": _marlin_bank(lw),
             # SGLang's bound (1 + w) of the post-expert norm (the Marlin fallback's fused weighted sum reads it)
             "post_expert_w": (lw["post_expert_norm"].float() + 1.0).to(torch.bfloat16),
             # the layer's _baseline_state streams (qxa, QXR2e at T 128, runs its hot part on the side stream)
             "side_stream": torch.cuda.Stream(dev),
             "side_stream_hi": torch.cuda.Stream(dev, priority=torch.cuda.Stream.priority_range()[1]),
             # ct1a's compute reads state["dense"]["unpooler"] before its hand-off test; the board has no unpooler, so a
             # placeholder (the hand-off runs only inside the layer's kernel_fn: off here, ct1a finishes in-kernel)
             "dense": {"unpooler": torch.empty(0, dtype=torch.bfloat16, device=dev)},
             "plan": {}, "moe_plan": {}, "moe_ok": {MOE_DEFAULT}, "fuse": {"lid": False},
             "cm_builder": builder, "cm3_splan": splan, "cm3_enc": None if splan is None else int(splan[0])}
    try:
        _probe()
    except Exception as e:
        print(f"[probe] failed {type(e).__name__}: {_err_text(e)}", flush=True)
    for name, spec in MOE_FAMILIES.items():
        if name == MOE_DEFAULT:
            continue
        try:
            if spec["setup"] is not None:
                spec["setup"](state, lw)
            state["moe_ok"].add(name)
        except Exception as e:
            print(f"[prepare] moe family {name} {type(e).__name__}: {_err_deep(e)}", flush=True)
    del lw
    print(f"[prepare] setup done at {time.perf_counter() - t0:.0f}s", flush=True)
    state["pdl"] = MB_PDL
    _mb_pdl(MB_PDL)
    try:
        _mb_tune(state, t0)
    except Exception as e:
        state["moe_plan"].clear()
        print(f"[tune] stopped {type(e).__name__}: {_err_text(e)}", flush=True)
    for key in ("cm_builder", "cm3_splan", "moe_alt"):
        state.pop(key, None)
    if builder is not None and builder.alive():
        builder.wait(t0 + PREPARE_JOIN_SECONDS)
        print(f"[moe] waited for the unused build: {'still running' if builder.alive() else 'done'} at "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
    state["moe_plan"] = {t: c for t, c in state["moe_plan"].items() if _moe_ready(state, c)}
    print("[picks] final moe " + " ".join(f"{t}:{_moe_choice_name(c)}" for t, c in sorted(state["moe_plan"].items())),
          flush=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(f"[prepare] done in {time.perf_counter() - t0:.0f}s", flush=True)
    return state


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    x = data["hidden_states"]
    tokens = int(x.shape[0])
    if (int(cfg["local_start"]), int(cfg["local_count"])) != state["local"]:
        raise ValueError(f"only the EP8 bank {state['local']} is prepared (as in baseline.py)")
    ids = data["topk_ids"]
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    tw = data["topk_weights"]
    if tw.dtype != torch.float32 or not tw.is_contiguous():
        tw = tw.to(torch.float32).contiguous()
    _mb_pdl(state["pdl"])
    prep = _moe_prep(state, ids, None, state["ls"], tokens, _bucket(tokens))
    return _moe_compute(state, x, tw, prep)
