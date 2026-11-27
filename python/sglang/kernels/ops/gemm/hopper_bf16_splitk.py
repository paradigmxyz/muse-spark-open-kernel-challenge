from __future__ import annotations

import ctypes
import functools
import logging
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
	from triton.tools.tensor_descriptor import TensorDescriptor

	_support_tensor_descriptor = True
except:
	_support_tensor_descriptor = False

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.layernorm import _muse_spark_tuning as fused_op_tuning
from sglang.kernels.spec import KernelBackend

logger = logging.getLogger(__name__)

_MIN_M = 2
_MAX_M = 32
_CONFIG_DIR = fused_op_tuning._CONFIG_DIR
_TILE_KEYS = ("kernel", "block_n", "block_m", "block_k", "split_k", "num_warps", "num_stages")
_precompile_error: str | None = None
_NUM_TICKETS = 65536


@triton.jit
def _win_reduce(P, Y, MN: tl.constexpr, SPLIT: tl.constexpr, BLOCK: tl.constexpr, USE_PDL: tl.constexpr = False):
	if USE_PDL:
		tl.extra.cuda.gdc_wait()
	idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
	s = tl.arange(0, SPLIT)
	value = tl.load(P + s[:, None] * MN + idx[None, :], idx[None, :] < MN, 0)
	# FP32 partials and FP32 tree reduction; only the final store rounds.
	tl.store(Y + idx, tl.sum(value, axis=0), idx < MN)


@triton.jit
def _fused_mm(
	X, W, P, C, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, SXM: tl.constexpr, SXK: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
	BK: tl.constexpr, SPLIT: tl.constexpr, USE_PDL: tl.constexpr = False,
):
	# The last of the SPLIT CTAs of a tile sums the FP32 partials in split order.
	if USE_PDL:
		tl.extra.cuda.gdc_wait()
	pid = tl.program_id(0)
	sid = tl.program_id(1)
	mt: tl.constexpr = tl.cdiv(M, BM)
	tile_n = pid // mt
	mi = (pid % mt) * BM + tl.arange(0, BM)
	steps: tl.constexpr = tl.cdiv(tl.cdiv(K, BK), SPLIT)
	kk = sid * (steps * BK) + tl.arange(0, BK)
	wi = tile_n * BN + tl.arange(0, BN)
	value = tl.zeros((BN, BM), tl.float32)
	for _ in range(steps):
		w = tl.load(W + wi[:, None] * K + kk[None, :], (wi[:, None] < N) & (kk[None, :] < K), 0)
		x = tl.load(X + mi[:, None] * SXM + kk[None, :] * SXK, (mi[:, None] < M) & (kk[None, :] < K), 0)
		value = tl.dot(w, tl.trans(x), value)
		kk += BK
	ni = tile_n * BN + tl.arange(0, BN)
	mask = (ni[:, None] < N) & (mi[None, :] < M)
	off = mi[None, :] * N + ni[:, None]
	if SPLIT == 1:
		tl.store(Y + off, value.to(Y.dtype.element_ty), mask)
	else:
		tl.store(P + sid * M * N + off, value, mask)
		# Every thread's partial store precedes the release of the ticket.
		tl.debug_barrier()
		ticket = tl.atomic_add(C + pid, 1, sem="acq_rel", scope="gpu")
		if ticket == SPLIT - 1:
			total = tl.zeros((BN, BM), tl.float32)
			for s in tl.static_range(SPLIT):
				total += tl.load(P + s * M * N + off, mask, 0.0, cache_modifier=".cg")
			tl.store(Y + off, total.to(Y.dtype.element_ty), mask)
			tl.atomic_xchg(C + pid, 0, sem="relaxed", scope="gpu")


@triton.jit
def _tma_mm(
	w_desc, x_desc, P, C, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
	USE_PDL: tl.constexpr = False,
):
	# SPLIT > 1 leaves the FP32 partials to _win_reduce (C is _fused_mm's, unread here).
	if USE_PDL:
		tl.extra.cuda.gdc_wait()
	pid = tl.program_id(0)
	sid = tl.program_id(1)
	mt: tl.constexpr = tl.cdiv(M, BM)
	tn = pid // mt
	mo = (pid % mt) * BM
	no = tn * BN
	steps: tl.constexpr = tl.cdiv(tl.cdiv(K, BK), SPLIT)
	k = sid * (steps * BK)
	acc = tl.zeros((BN, BM), tl.float32)
	for _ in range(steps):
		w = w_desc.load([no, k])
		x = x_desc.load([mo, k])
		acc = tl.dot(w, tl.trans(x), acc)
		k += BK
	ni = no + tl.arange(0, BN)
	mi = mo + tl.arange(0, BM)
	mask = (ni[:, None] < N) & (mi[None, :] < M)
	off = mi[None, :] * N + ni[:, None]
	if SPLIT == 1:
		tl.store(Y + off, acc.to(Y.dtype.element_ty), mask)
	else:
		tl.store(P + sid * M * N + off, acc, mask)


_TILE_DEFAULTS = {"block_n": 64, "block_k": 128, "num_warps": 4}


@functools.cache
def _tile(device_index, m, n, k):
	"""The rule's _TILE_KEYS values (over _TILE_DEFAULTS and 16-row M tiles through M 16, then 32), or None: no rule,
    or more output tiles than tickets."""
	rule = fused_op_tuning.first_rule(_CONFIG_DIR, "hopper_bf16_splitk", device_index=device_index, m=m, n=n, k=k)
	if rule is None:
		return None
	rule = {**_TILE_DEFAULTS, "block_m": 16 if m <= 16 else 32, **rule}
	tile = tuple(rule[key] for key in _TILE_KEYS)
	return tile if -(-n // tile[1]) * -(-m // tile[2]) <= _NUM_TICKETS else None


@functools.cache
def _tickets(device):
	return torch.zeros(_NUM_TICKETS, dtype=torch.int32, device=device)


_WEIGHT_DESCRIPTORS: dict = {}


def _weight_descriptor(weight, bn, bk):
	key = (weight.data_ptr(), tuple(weight.shape), bn, bk)
	descriptor = _WEIGHT_DESCRIPTORS.get(key)
	if descriptor is None:
		descriptor = TensorDescriptor.from_tensor(weight, [bn, bk])
		_WEIGHT_DESCRIPTORS[key] = descriptor
	return descriptor


def use_hopper_bf16_splitk(x, weight):
	n, k = weight.shape
	m = x.numel() // k
	return (
		_support_tensor_descriptor
		and _precompile_error is None
		and get_fused_op_backend() in (None, KernelBackend.TRITON)
		and _MIN_M <= m <= _MAX_M
		and x.shape[-1] == k
		and x.is_cuda
		and weight.device == x.device
		and x.dtype == weight.dtype == torch.bfloat16
		and x.is_contiguous()
		and weight.is_contiguous()
		and not x.is_neg()
		and not weight.is_neg()
		and x.data_ptr() % 16 == 0
		and weight.data_ptr() % 16 == 0
		and _tile(x.device.index, m, n, k) is not None
	)


def hopper_bf16_splitk(x, weight):
	tile = _tile(x.device.index, x.shape[0], *weight.shape)
	return _splitk(x, weight, tile, _tickets(x.device))


def _splitk(x, weight, tile, ticket):
	kind, bn, bm, bk, split, warps, stages = tile
	m, k = x.shape
	n = weight.shape[0]
	out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
	part = out
	if split > 1:
		part = torch.empty((split, m, n), device=x.device, dtype=torch.float32)
	grid = (triton.cdiv(n, bn) * triton.cdiv(m, bm), split)
	shared = (part, ticket, out, m, n, k)
	dims, options = (bn, bm, bk, split), {"num_warps": warps, "num_stages": stages}
	pdl = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
	if kind == "fused_reduce":
		_fused_mm[grid](x, weight, *shared, *x.stride(), *dims, **options, **pdl)
		return out
	wd = _weight_descriptor(weight, bn, bk)
	xd = TensorDescriptor.from_tensor(x, [bm, bk])
	_tma_mm[grid](wd, xd, *shared, *dims, **options, **pdl)
	if split > 1:
		block = 128 if m * n < 16384 else 256
		_win_reduce[(triton.cdiv(m * n, block),)](part, out, m * n, split, block, num_warps=4, **pdl)
	return out


def _check_error(x, weight, y):
	matmul = torch.backends.cuda.matmul
	reduced = matmul.allow_bf16_reduced_precision_reduction
	matmul.allow_bf16_reduced_precision_reduction = False
	try:
		want = F.linear(x, weight).float()
		mass = F.linear(x.abs(), weight.abs()).float()
	finally:
		matmul.allow_bf16_reduced_precision_reduction = reduced
	ulp = torch.exp2(torch.floor(torch.log2(want.abs().clamp_min(2.0**-126))) - 7)
	bound = 2 * ulp + mass * (weight.shape[1] * 2.0**-24)
	bad = int((~((y.float() - want).abs() <= bound)).sum())
	return None if bad == 0 else f"{bad} of {y.numel()} outputs off F.linear"


def precompile_hopper_bf16_splitk(weights):
	global _precompile_error
	start, launches, device = time.perf_counter(), 0, None
	try:
		for weight in {(tuple(w.shape), w.device): w for w in weights}.values():
			device = weight.device
			gen = torch.Generator(device=device).manual_seed(1111)
			f32 = {"dtype": torch.float32, "device": device}
			for m in range(_MIN_M, _MAX_M + 1):
				x = torch.randn((m, weight.shape[1]), generator=gen, **f32)
				x = x.to(weight.dtype)
				if use_hopper_bf16_splitk(x, weight):
					error = _check_error(x, weight, hopper_bf16_splitk(x, weight))
					launches += 1
					if error is not None:
						shape = tuple(weight.shape)
						_precompile_error = f"check at M {m}, weight {shape}: {error}"
						break
			if _precompile_error is not None:
				break
	except Exception as exc:
		torch.cuda.synchronize(device)
		_precompile_error = f"precompile raised {type(exc).__name__}: {exc}"
	if _precompile_error is not None:
		logger.warning("gemm.hopper_bf16_splitk off on this rank, F.linear: %s", _precompile_error)
	fused_op_tuning.log_verdict(
		"gemm.hopper_bf16_splitk", _CONFIG_DIR, _precompile_error, None if device is None else device.index,
		f"; {launches} launches precompiled in {time.perf_counter() - start:.1f} s",
	)
	return launches


OP = "gemm.hopper_bf16_cublaslt"
_COMPUTE_32F, _R_32F, _R_16BF, _OP_N, _OP_T = 68, 0, 14, 0, 1
_TRANSA, _TRANSB = 3, 4
_TILE, _SPLITK, _REDUCTION, _SWIZZLE, _CUSTOM, _STAGES, _INNER, _CLUSTER = range(1, 9)
_STAGES_AUTO = 35
_SCHEDULER_BYTES = 64
_ALIGN = 256

_vp, _int, _ref = ctypes.c_void_p, ctypes.c_int, ctypes.byref


class _Algo(ctypes.Structure):
	_fields_ = [("data", ctypes.c_uint64 * 8)]


class _CheckResult(ctypes.Structure):
	_fields_ = [("algo", _Algo), ("workspace_size", ctypes.c_size_t), ("state", ctypes.c_int), ("waves", ctypes.c_float), ("reserved", ctypes.c_int * 4)]


def _call(status):
	if status != 0:
		raise RuntimeError(f"cuBLASLt status {status}")


@functools.cache
def _library():
	lib = ctypes.CDLL(f"libcublasLt.so.{torch.version.cuda.split('.')[0]}")
	p, i, sz, u64 = ctypes.POINTER, _int, ctypes.c_size_t, ctypes.c_uint64
	lib.cublasLtGetVersion.restype = sz
	lib.cublasLtCreate.argtypes = [p(_vp)]
	lib.cublasLtMatmulDescCreate.argtypes = [p(_vp), i, i]
	lib.cublasLtMatmulDescSetAttribute.argtypes = [_vp, i, _vp, sz]
	lib.cublasLtMatrixLayoutCreate.argtypes = [p(_vp), i, u64, u64, ctypes.c_int64]
	lib.cublasLtMatmulAlgoInit.argtypes = [_vp, i, i, i, i, i, i, i, p(_Algo)]
	lib.cublasLtMatmulAlgoConfigSetAttribute.argtypes = [p(_Algo), i, _vp, sz]
	lib.cublasLtMatmulAlgoCheck.argtypes = [_vp] * 6 + [p(_Algo), p(_CheckResult)]
	lib.cublasLtMatmul.argtypes = [_vp] * 12 + [p(_Algo), _vp, sz, _vp]
	return lib


class _Plan:
	def __init__(self, handle, m, n, k, algo_id, row):
		lib = _library()
		self.matmul, self.handle = lib.cublasLtMatmul, handle
		self.desc, self.a, self.b, self.d = _vp(), _vp(), _vp(), _vp()
		_call(lib.cublasLtMatmulDescCreate(_ref(self.desc), _COMPUTE_32F, _R_32F))
		set_op = lib.cublasLtMatmulDescSetAttribute
		for attr, op in ((_TRANSA, _OP_T), (_TRANSB, _OP_N)):
			_call(set_op(self.desc, attr, _ref(_int(op)), 4))
		new_layout = lib.cublasLtMatrixLayoutCreate
		for layout, rows, cols in ((self.a, k, n), (self.b, k, m), (self.d, n, m)):
			_call(new_layout(_ref(layout), _R_16BF, rows, cols, rows))
		self.algo = _Algo()
		algo = self.algo_ref = _ref(self.algo)
		types = (_COMPUTE_32F, _R_32F, _R_16BF, _R_16BF, _R_16BF, _R_16BF)
		_call(lib.cublasLtMatmulAlgoInit(handle, *types, algo_id, algo))
		tile, custom, cluster = (int(v) for v in row)
		u32, u16 = ctypes.c_uint32, ctypes.c_uint16
		set_config = lib.cublasLtMatmulAlgoConfigSetAttribute
		for attr, value in (
			(_TILE, u32(tile)), (_SPLITK, u32(1)), (_REDUCTION, u32(0)), (_SWIZZLE, u32(0)), (_CUSTOM, u32(custom)), (_STAGES, u32(_STAGES_AUTO)),
			(_INNER, u16(0)), (_CLUSTER, u16(cluster)),
		):
			_call(set_config(algo, attr, _ref(value), ctypes.sizeof(value)))
		result = _CheckResult()
		operands = (self.desc, self.a, self.b, self.d, self.d)
		_call(lib.cublasLtMatmulAlgoCheck(handle, *operands, algo, _ref(result)))
		if result.workspace_size > _SCHEDULER_BYTES:
			raise RuntimeError(f"needs {result.workspace_size} B of workspace")
		self.alpha, self.beta = _ref(ctypes.c_float(1.0)), _ref(ctypes.c_float(0.0))

	def run(self, x, weight):
		shape = (x.shape[0], weight.shape[0])
		out = torch.empty(shape, dtype=torch.bfloat16, device=x.device)
		y, stream = out.data_ptr(), torch.cuda.current_stream(x.device).cuda_stream
		product = (self.alpha, weight.data_ptr(), self.a, x.data_ptr(), self.b)
		result = (self.beta, y, self.d, y, self.d)
		rest = (self.algo_ref, None, 0, stream)
		_call(self.matmul(self.handle, self.desc, *product, *result, *rest))
		return out


_plans: dict[tuple[int, int, int, int], _Plan] = {}
_prepared: dict[int, str | None] = {}


def _key_ms(key):
	try:
		return [int(key)]
	except ValueError:
		try:
			ms = [int(m) for m in key.split()]
		except ValueError:
			ms = []
		if len(ms) < 2:
			raise
		return ms


def _rows(device_index, n, k):
	rule = fused_op_tuning.first_rule(_CONFIG_DIR, "hopper_bf16_cublaslt", device_index=device_index, n=n, k=k, version=int(_library().cublasLtGetVersion()))
	if rule is None:
		return 0, {}
	algo = int(rule["algo"])
	return algo, {m: row for key, row in rule["m"].items() for m in _key_ms(key)}


def _check(plan, m, weight):
	from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

	for seed in (0x5EED, 0xF00D):
		gen = torch.Generator(device=weight.device).manual_seed(seed + m)
		like = {"device": weight.device, "dtype": weight.dtype}
		x = torch.randn((m, weight.shape[1]), generator=gen, **like)
		want = bf16_gemm_dispatch(x, weight, None)
		got = plan.run(x, weight)
		if not torch.equal(got.view(torch.int16), want.view(torch.int16)):
			return f"M {m}: {int((got != want).sum())} outputs differ from stock"
	return None


def _platform_unfit(device):
	if not (device.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(device) == (9, 0)):
		return "not sm_90"
	if fused_op_tuning.deterministic_inference():
		return "deterministic inference"
	if not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction:
		return "BF16 reduced-precision reduction off"
	if get_fused_op_backend() not in (None, KernelBackend.TRITON):
		return f"fused-op backend {get_fused_op_backend()}"
	return None


def _unfit(device):
	from sglang.srt.layers.quantization.unquant import get_bf16_gemm_backend

	reason = _platform_unfit(device)
	backend = get_bf16_gemm_backend()
	if reason is None and not backend.is_gemv():
		reason = f"BF16 GEMM backend {backend.value}, not gemv"
	return reason


def _prepare_device(device, shapes):
	index = device.index
	start, on, misses = time.perf_counter(), 0, []
	reason = _unfit(device)
	if reason is None:
		try:
			with torch.cuda.device(device):
				handle = _vp()
				_call(_library().cublasLtCreate(_ref(handle)))
				for (n, k), weight in sorted(shapes.items()):
					algo_id, rows = _rows(index, n, k)
					for m, row in sorted(rows.items()):
						try:
							plan = _Plan(handle, m, n, k, algo_id, row)
							error = _check(plan, m, weight)
						except RuntimeError as exc:
							error = f"M {m}: {exc}"
						if error is None:
							_plans[(index, m, n, k)] = plan
							on += 1
						else:
							misses.append(f"{n}x{k} {error}")
				torch.cuda.synchronize(device)
				torch.cuda.empty_cache()
		except Exception as exc:
			torch.cuda.synchronize(device)
			for key in [key for key in _plans if key[0] == index]:
				del _plans[key]
			on = 0
			reason = f"prepare raised {type(exc).__name__}: {exc}"
		if misses:
			logger.warning("%s: stock at %s", OP, "; ".join(misses))
		if reason is None and not on:
			reason = "no checked row for these weights"
	_prepared[index] = reason
	seconds = time.perf_counter() - start
	note = f"; {on} rows bit for bit, no workspace, in {seconds:.1f} s" if on else ""
	fused_op_tuning.log_verdict(OP, _CONFIG_DIR, reason, index, note)


def prepare_hopper_bf16_cublaslt(weights):
	by_device: dict[int, dict[tuple[int, int], torch.Tensor]] = {}
	for weight in weights:
		if weight.dim() == 2 and fused_op_tuning.plain(weight, torch.bfloat16, align=1):
			shapes = by_device.setdefault(weight.device.index, {})
			shapes.setdefault(tuple(weight.shape), weight)
	for index, shapes in sorted(by_device.items()):
		if index not in _prepared:
			_prepare_device(torch.device("cuda", index), shapes)
	if _plans:
		from sglang.srt.layers.quantization import unquant

		unquant._hopper_bf16_cublaslt = hopper_bf16_cublaslt


def hopper_bf16_cublaslt(x, weight):
	if not x.is_cuda:
		return None
	n, k = weight.shape
	m = x.numel() // k
	index = x.device.index
	plan = _plans.get((index, m, n, k))
	if plan is None or not (
		x.dtype == weight.dtype == torch.bfloat16
		and x.shape[-1] == k
		and weight.device == x.device
		and index == torch.cuda.current_device()
		and x.is_contiguous()
		and weight.is_contiguous()
		and not x.is_neg()
		and not weight.is_neg()
		and x.data_ptr() % _ALIGN == 0
		and weight.data_ptr() % _ALIGN == 0
		and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
	):
		return None
	try:
		return plan.run(x.view(m, k), weight).view(*x.shape[:-1], n)
	except RuntimeError as exc:
		_plans.clear()
		logger.warning("%s off, stock: %s", OP, exc)
		return None
