from __future__ import annotations

import logging
import time
from functools import cache, wraps
from pathlib import Path

import torch

from sglang.kernels.fused_op import BaseFusedOp, get_fused_op_backend
from sglang.kernels.jit.utils import load_jit
from sglang.kernels.ops.layernorm import _muse_spark_tuning as fused_op_tuning
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

logger = logging.getLogger(__name__)

_KERNEL_DIMS = (256, 32, 8, 4096, 4096)
COLD_CHUNK_ROUTES = 32
HOT_MIN_DENSITY = 32
MAX_DENSITY = 64
M_MAX = MAX_DENSITY * _KERNEL_DIMS[1] // _KERNEL_DIMS[2]
_CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "muse_spark_fp4_experts"
NO_HOT_CHUNKS = 2**31 - 1
NORM_EPS = 1e-8
_HEADER_INTS = 8
_CHUNK_INTS = 4 * 128
_BANK = (
	("w13_weight", torch.int32, (32, 256, 16384)), ("w13_weight_scale", None, (32, 256, 8192)), ("w13_weight_scale_2", torch.bfloat16, (32,)),
	("w2_weight", torch.int32, (32, 256, 8192)), ("w2_weight_scale", None, (32, 256, 4096)), ("w2_weight_scale_2", torch.bfloat16, (32,)),
)

_workspaces = {}
_fp4_repack = {"off": None, "planned": False}
_FP4_MARKER = "fp4_kperm3"
_CSRC = "muse_spark/fp4_experts/"


def _once(build):
	built, failures = {}, {}

	@wraps(build)
	def call(*args, **kwargs):
		key = (args, tuple(sorted(kwargs.items())))
		if key in failures:
			raise failures[key].with_traceback(None)
		if key not in built:
			try:
				built[key] = build(*args, **kwargs)
			except Exception as exc:
				failures[key] = exc
				raise
		return built[key]

	return call


def _load(name, header, wrappers, *key, **flags):
	return load_jit(name, _FP4_MARKER, *key, cuda_files=[_CSRC + header], cuda_wrappers=wrappers, **flags)


def _prefill(*names):
	return [(name, f"muse_spark_prefill::{name}") for name in names]


@_once
def _jit_module():
	wrappers = [("setup", "MuseSparkSmallMExperts::setup"), ("fp4_kperm3", "muse_spark_fp4::kperm_bank")]
	return _load("muse_spark_small_m_experts", "bank_check.cuh", wrappers)


OP = "moe.muse_spark_fp4_experts"
_FUSED_STATE_INTS = 2 + 128
_built = set()
_on = set()
_ROWS_M_MAX = {8: 8, 16: 32, 32: 256}


@_once
def _fused_module(rows=0):
	name = (f"MuseSparkSmallMExpertsFusedRows<{rows}>" if rows else "MuseSparkSmallMExpertsFused")
	wrappers = [("setup", f"{name}::setup"), ("run", f"{name}::run")]
	return _load("muse_spark_small_m_experts_fused", "chunk_kernel.cuh", wrappers, *([f"rows{rows}"] if rows else []))


@cache
def _log_rows_off(device, rows, reason):
	logger.warning("%s: chunk instance rows=%d off on %s, stock for its M: %s", OP, rows, device, reason)


def _rule(local_experts, top_k, m, device, kernel="chunk"):
	rule = fused_op_tuning.first_rule(_CONFIG_DIR, OP.rpartition(".")[2], device_index=device.index, local_experts=local_experts, top_k=top_k, m=m)
	return rule if rule is not None and rule["kernel"] == kernel else None


def _fused_rule(experts, m, device):
	return _rule(experts.num_local_experts, experts.top_k, m, device)


def _device():
	return torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0)


def _sm90():
	return _device_capability() == (9, 0)


@cache
def _log_off(reason):
	logger.warning("moe.muse_spark_fp4_experts off, stock Marlin chain: %s", reason)


def fp4_repack_off(reason):
	if _fp4_repack["off"] is None:
		_fp4_repack["off"] = reason
		logger.warning("moe.muse_spark_fp4_experts: FP4 bank stays in Marlin's layout: %s", reason)
	_fp4_repack["planned"] = False


def planned_fp4_layout():
	return 2 if _fp4_repack["planned"] and _fp4_repack["off"] is None else 0


def _build_layout():
	if _fp4_repack["off"] is None:
		try:
			_jit_module()
			_fp4_repack["planned"] = True
			return 2
		except Exception as exc:
			fp4_repack_off(f"layout-2 decode build raised {type(exc).__name__}: {exc}")
	return 0


def _device_has_rules(experts):
	device = _device()
	return any(_fused_rule(experts, m, device) is not None for m in range(1, M_MAX + 1))


def layer_supported(experts):
	return _layer_unfit(experts, tile=False) is None


def _dense_map(experts):
	expert_map, offset = experts._expert_map, experts.local_expert_offset
	if expert_map is None or tuple(expert_map.shape) != (_KERNEL_DIMS[0],):
		return False
	expected = torch.full_like(expert_map, -1)
	expected[offset : offset + 32] = torch.arange(32, dtype=expert_map.dtype, device=expert_map.device)
	return torch.equal(expert_map, expected)


def bank_refusal(experts, on_device=True):
	if on_device and not _dense_map(experts):
		return "EP map is not stock's for this rank"
	device = experts._expert_map.device
	for name, dtype, shape in _BANK:
		t = getattr(experts, name)
		if (not isinstance(t, torch.Tensor) or tuple(t.shape) != shape or t.device != device):
			return f"{name} is not {shape} on {device}"
		if not t.is_contiguous() or t.data_ptr() % 16:
			return f"{name} is not contiguous and 16-byte aligned"
		if t.element_size() != 1 if dtype is None else t.dtype != dtype:
			return f"{name} is {t.dtype}, not {dtype or 'one byte a scale'}"
	for name in ("w13_weight_scale", "w2_weight_scale") if on_device else ():
		scales = getattr(experts, name).view(torch.uint8)
		if not bool(((scales & 0x80) != 0).all()):
			low = int(((scales & 0x80) == 0).sum())
			return (f"{low} of {scales.numel()} {name} bytes are below 2^-6 (bit 7 clear)")
	return None


_bank_refusals = {}


def allocate_workspace(device):
	if device in _workspaces:
		return
	rows = 8 * M_MAX
	try:
		if not _build_layout():
			return
		with torch.cuda.device(device):
			bad = _jit_module().setup()
		if bad:
			_log_off(f"FP4 decode self-test: {bad} words differ")
			return
	except Exception as exc:
		_log_off(f"setup raised {type(exc).__name__}: {exc}")
		return
	try:
		_workspaces[device] = {
			"i32": torch.zeros((_HEADER_INTS + _CHUNK_INTS + 2 * rows,), dtype=torch.int32, device=device),
			"bf16": torch.empty((rows, 4096), dtype=torch.bfloat16, device=device), "f32": torch.empty((rows, 2, 4096), dtype=torch.float32, device=device),
			"xp": torch.empty((M_MAX, 4096), dtype=torch.bfloat16, device=device), "state": torch.zeros((_FUSED_STATE_INTS,), dtype=torch.int32, device=device),
		}
	except torch.cuda.OutOfMemoryError:
		torch.cuda.empty_cache()
		_log_off("no memory for the 82 MiB workspace")
		return
	for n in sorted(_built):
		try:
			with torch.cuda.device(device):
				occupancy = _fused_module(n).setup()
			if occupancy > 0:
				_on.add((device, n))
			else:
				_log_rows_off(device, n, f"setup returned {occupancy}")
		except Exception as exc:
			_log_rows_off(device, n, f"setup raised {type(exc).__name__}: {exc}")


def _bank_codes_fit(experts):
	for name, dtype, shape in (_BANK[0], _BANK[2], _BANK[3], _BANK[5]):
		t = getattr(experts, name)
		if t.dtype != dtype or tuple(t.shape) != shape or not t.is_contiguous():
			return False
	return True


def _marlin_fp4_off(e, device):
	try:
		from sglang.kernels.ops.moe import moe_wna16_marlin

		is_ep = e._expert_map is not None
		with torch.cuda.device(device):
			bad = moe_wna16_marlin._jit_moe_wna16_marlin_fp4_repack_module(torch.bfloat16, is_ep, False, not is_ep, False, not is_ep).fp4_repack_check()
		return f"stock Marlin's layout-2 self-test: {bad} words differ" if bad else None
	except Exception as exc:
		return f"stock Marlin's layout-2 build raised {type(exc).__name__}: {exc}"


@torch.no_grad()
def repack_fp4_banks(layers):
	layers = [e for e in layers if not e._fp4_layout and e.fp4_experts.supported and _bank_codes_fit(e)]
	if not layers:
		return
	device = layers[0].w13_weight.device
	if device not in _workspaces:
		fp4_repack_off("the layout-2 decode is not set up on the device")
	elif planned_fp4_layout():
		why = _marlin_fp4_off(layers[0], device)
		if why is not None:
			fp4_repack_off(why)
	if not planned_fp4_layout():
		return
	t, done, module = time.perf_counter(), [], _jit_module()
	try:
		with torch.cuda.device(device):
			for e in layers:
				for codes, scales, rows in ((e.w13_weight, e.w13_weight_scale, 1), (e.w2_weight, e.w2_weight_scale, 0)):
					sv = scales.view(torch.uint8)
					entry = [codes, sv, rows, False]
					done.append(entry)
					module.fp4_kperm3(codes, sv, 1, rows)
					entry[3] = True
			torch.cuda.synchronize(device)
	except Exception as exc:
		with torch.cuda.device(device):
			for codes, scales, rows, moved in reversed(done):
				if moved:
					module.fp4_kperm3(codes, scales, 0, rows)
			torch.cuda.synchronize(device)
		fp4_repack_off(f"the repack raised {type(exc).__name__}: {exc}")
		return
	for e in layers:
		e._fp4_layout = 2
	logger.info("moe.muse_spark_fp4_experts: %d FP4 banks on %s repacked to layout 2 in %.1f ms", len(layers), device, 1e3 * (time.perf_counter() - t))


def _fits(t, dtype, shape, device):
	return (t is not None and t.dtype == dtype and tuple(t.shape) == shape and t.is_contiguous() and t.device == device and t.data_ptr() % 16 == 0)


def _inputs_fit(experts, x, scores, ids, post_norm):
	if experts._post_expert_norm is not post_norm:
		experts.set_post_expert_norm(post_norm)
	m = x.shape[0]
	return (
		experts._post_expert_norm_weight_first
		and _fits(experts._post_expert_norm_weight, torch.bfloat16, (4096,), x.device)
		and x.dim() == 2
		and x.shape[1] == 4096
		and x.dtype == torch.bfloat16
		and (not x.is_contiguous() or x.data_ptr() % 16 == 0)
		and ids.shape == (m, 8)
		and scores.shape == (m, 8)
	)


def _jit_admitted(op, args):
	taken, op._admitted = getattr(op, "_admitted", None), None
	if taken is not None and all(a is b for a, b in zip(taken, args[1:4])):
		return True
	admitted = op.backend_eligible(KernelBackend.JIT, *args)
	op._admitted = None
	return admitted


_MIN_TOKENS = 257
_ALIGN = 128
_ROUTES_PER_PART = 2048
_LAUNCH_DEFAULTS = {"grid_cap": 0, "partial_tile_rule": -1, "dqf_up": 0}
_OWN_MIN_TOKENS = 9216
_NCCL_CTAS = 24
_SM90 = CapabilityRequirement.cuda(min_sm=(9, 0), max_sm=(9, 0))


@_once
def _experts_module():
	wrappers = _prefill(
		"route_cuda", "post_norm_contig_direct_scaled_cuda", "dqf_setup", "dqf_bank_maps", "dqf_run_mapped", "dqf_run_mailbox", "mbox_post_norm_cuda",
	) + [("fp4_repack_check", "muse_spark_fp4::self_test")]
	module = _load("muse_spark_norm_gather_experts", "tile_kernel.cuh", wrappers, extra_cuda_cflags=["-O3"])
	module.dqf_setup()
	if module.fp4_repack_check():
		raise RuntimeError("layout-2 self-test: words decode differently")
	return module


@_once
def _norm_gather_module():
	wrappers = _prefill("gather_norm_cuda", "gather_norm_slots_cuda")
	return _load("muse_spark_expert_norm_gather", "gather_norm.cuh", wrappers, extra_cuda_cflags=["-O3"])


@_once
def _dqf_up_module():
	wrappers = _prefill("dqf_up_setup", "dqf_up_bank_maps", "dqf_up_run", "dqf_up_run_mailbox")
	module = _load("muse_spark_dqf_up", "dqf_up_gemm.cuh", wrappers, extra_cuda_cflags=["-O3"])
	module.dqf_up_setup()
	return module


class _Mailbox:
	def __init__(self, group, rows):
		from torch._C._distributed_c10d import _SymmetricMemory

		device = torch.device("cuda", torch.cuda.current_device())
		self.world, self.rank, self.rows = group.world_size, group.rank_in_group, rows
		data = rows * 8 * 4096 * 2
		buf = _SymmetricMemory.empty_strided_p2p((data + 256,), [1], torch.uint8, device, group.cpu_group.group_name)
		buf.zero_()
		ptrs = [int(p) for p in _SymmetricMemory.rendezvous(buf).buffer_ptrs]
		self.box = buf[:data].view(torch.bfloat16).view(rows * 8, 4096)
		self.flags = buf[data : data + 4 * self.world].view(torch.int32)
		self.ctl = buf[data + 128 : data + 136].view(torch.int32)
		self.ptrs = torch.tensor(ptrs + [p + data for p in ptrs], dtype=torch.int64)
		self.own = torch.zeros((4,), dtype=torch.int32, device=device)
		self.own_ptrs = torch.tensor([self.box.data_ptr(), self.own.data_ptr() + 8], dtype=torch.int64)
		torch.cuda.synchronize()
		torch.distributed.barrier(group=group.cpu_group)


_mailbox = {"box": None, "asked": False, "took": False, "own": None}


def allocate_mailbox(group, max_tokens, ready):
	if _mailbox["box"] is None and group.world_size > 1 and max_tokens > 0:
		from sglang.srt.utils.cuda_vmm_utils import all_ranks_ok

		if not all_ranks_ok(group.cpu_group, ready):
			logger.warning("expert mailbox off: a rank has no tile kernels")
			return
		rows = -(-max_tokens // group.world_size)
		_mailbox["box"] = _Mailbox(group, rows)
		logger.info("expert mailbox: %d rows a rank, %d MiB", rows, rows >> 4)


def request_mailbox():
	_mailbox["asked"] = True


def mailbox_took():
	took = _mailbox["took"]
	_mailbox.update(asked=False, took=False, own=None)
	return took


class _ErrorFlag:
	def __init__(self, device):
		self.err = torch.zeros((1,), dtype=torch.int32, device=device)
		self.used = False


_ERR_TEXT = (
	"moe.muse_spark_fp4_experts: a tile GEMM barrier wait passed 5 s and "
	"aborted its call; this forward's expert outputs are incomplete, so this rank stops"
)
_FLAGS = {}


def _error_flag(device_index):
	if device_index not in _FLAGS:
		_FLAGS[device_index] = _ErrorFlag(torch.device("cuda", device_index))
	return _FLAGS[device_index]


def assert_no_aborted_call(device):
	flag = _FLAGS.get(device.index)
	if flag is not None and flag.used:
		flag.used = False
		torch._assert_async(flag.err[0] == 0, _ERR_TEXT)


class MuseSparkFp4Experts(BaseFusedOp):
	op = OP
	priority = (KernelBackend.JIT,)
	capabilities = {KernelBackend.JIT: frozenset({_SM90})}

	def __init__(self, experts):
		super().__init__()
		object.__setattr__(self, "_experts", experts)
		self._bank_ok = None
		reason = None if layer_supported(experts) else "not sm_90, dims or backend"
		if reason is None and not _device_has_rules(experts):
			reason = "no rule for the layer"
		self.eligible = reason is None
		if self.eligible and not _build_layout():
			reason = f"the bank stays in Marlin's layout: {_fp4_repack['off']}"
		self.supported = reason is None
		if self.supported:
			device = _device()
			rules = [_fused_rule(experts, m, device) for m in range(1, M_MAX + 1)]
			for n in sorted({r.get("rows", 0) for r in rules if r is not None}):
				try:
					_fused_module(n)
					_built.add(n)
				except Exception as exc:
					reason = f"build raised {type(exc).__name__}: {exc}"
					_log_rows_off(device, n, reason)
			if _built:
				reason = None
		fused_op_tuning.log_verdict(OP, _CONFIG_DIR, reason, note=" (chunk kernel)")

		self._tile_fit, self._off = False, "not the Marlin backend"
		if not experts.use_marlin:
			return
		reason = _layer_unfit(experts) or (None if planned_fp4_layout() else "the bank stays in Marlin's layout")
		if reason is None:
			try:
				self._tile_init(_layer_dims(experts), torch.cuda.current_device())
			except Exception as exc:
				reason = f"kernel build failed: {type(exc).__name__}: {exc}"
		fused_op_tuning.log_verdict(self.op, _CONFIG_DIR, reason, note=" (tile kernels)")
		if reason not in (None, "not CUDA sm_90"):
			logger.warning("%s: stock path (%s)", self.op, reason)
		self._tile_fit, self._off = reason is None, reason

	def _tile_init(self, dims, device_index):
		(_, self.num_local_experts, self.top_k, self.hidden_size, self.intermediate_size) = dims
		self._module, self._norm_module = _experts_module(), _norm_gather_module()
		self._flag = _error_flag(device_index)
		self._maps = None
		self._bank_key = None
		self._off = None
		self._rms_norm_cls = None
		self._up, self._up_maps = None, None
		try:
			self._up = _dqf_up_module()
		except Exception as exc:
			self._dqf_up_off("build", exc)

	def _dqf_up_off(self, what, exc):
		self._up, self._up_maps = None, None
		logger.warning("%s: one-launch tile GEMMs off, two tile launches serve (%s raised %s: %s)", self.op, what, type(exc).__name__, exc)

	def backend_eligible(self, backend, experts, x, scores, ids, post_norm, *args):
		tokens, self._admitted = x.shape[0], None
		if not (
			backend is KernelBackend.JIT
			and self._off is None
			and experts._fp4_layout == 2
			and tokens >= _MIN_TOKENS
			and super().backend_eligible(backend)
			and self._launch(tokens, x.device) is not None
		):
			return False
		device = experts._expert_map.device
		if not (
			_inputs_fit(experts, x, scores, ids, post_norm)
			and x.device == device
			and ids.dtype == torch.int32
			and ids.device == device
			and scores.dtype == torch.float32
			and scores.device == device
			and self._bank_maps(experts) is not None
		):
			return False
		self._admitted = (x, scores, ids)
		return True

	def forward_jit(self, experts, x, scores, ids, post_norm, pre_expert_norm=None):
		admitted = _jit_admitted(self, (experts, x, scores, ids, post_norm))
		norm = self._gather_norm(pre_expert_norm, x.device) if admitted else None
		if norm is not None:
			try:
				return self._run(experts, x.contiguous(), scores, ids, norm)
			except Exception as exc:
				if _mailbox["asked"] and _mailbox["box"] is not None:
					raise
				self._off = f"call raised {type(exc).__name__}: {exc}"
				logger.warning("%s: stock path from now on (%s)", self.op, self._off)
		return self.forward_cuda(experts, x, scores, ids, post_norm, pre_expert_norm)

	def forward_cuda(self, experts, x, scores, ids, post_norm, pre_expert_norm=None, chunk=True):
		if pre_expert_norm is not None:
			x = pre_expert_norm(x)
		args = (x, scores, ids, post_norm)
		if chunk and self._chunk_fits(*args):
			return self._chunk_run(*args)
		return experts._forward_marlin_chain(*args)

	def forward_native(self, experts, *args, **kwargs):
		chunk = not self.is_torch_compile and get_fused_op_backend() is None
		return self.forward_cuda(experts, *args, **kwargs, chunk=chunk)

	def _rows(self, m, device):
		rule = _fused_rule(self._experts, m, device)
		n = (None if rule is None or self._experts._fp4_layout != 2 else rule.get("rows", 0))
		return n if (device, n) in _on and m <= _ROWS_M_MAX.get(n, M_MAX) else None

	def check_bank(self):
		if self.supported and self._bank_ok is None:
			reason = bank_refusal(self._experts)
			self._bank_ok = reason is None
			if reason:
				_bank_refusals[reason] = n = _bank_refusals.get(reason, 0) + 1
				logger.warning("%s off on a layer, stock Marlin chain (%d layers so far): %s", self.op, n, reason)

	def _chunk_fits(self, x, scores, ids, post_norm):
		m, device = x.shape[0], x.device
		if not (self.supported and super().backend_eligible(KernelBackend.JIT) and 1 <= m <= M_MAX and self._rows(m, device) is not None):
			return False
		if self._bank_ok is None:
			if torch.cuda.is_current_stream_capturing():
				return False
			self.check_bank()
		experts = self._experts
		if experts._post_expert_norm is not post_norm:
			experts.set_post_expert_norm(post_norm)
		return (
			self._bank_ok
			and experts._post_expert_norm_eps == NORM_EPS
			and _inputs_fit(experts, x, scores, ids, post_norm)
			and experts.w13_weight.device == device
			and ids.dtype in (torch.int32, torch.int64)
			and scores.is_floating_point()
		)

	def _chunk_run(self, x, scores, ids, post_norm):
		experts = self._experts
		m = x.shape[0]
		device = x.device
		n = self._rows(m, device)
		rows = 8 * m
		hot = rows >= HOT_MIN_DENSITY * experts.num_local_experts
		ws = _workspaces[device]
		i32 = ws["i32"]
		tok = _HEADER_INTS + _CHUNK_INTS
		pos = tok + 8 * M_MAX
		out = torch.empty_like(x, memory_format=torch.contiguous_format)
		args = (
			x.contiguous(), ids.to(torch.int32).contiguous(), scores.to(torch.float32).contiguous(), experts.w13_weight,
			experts.w13_weight_scale.view(torch.uint8), experts.w13_weight_scale_2, experts.w2_weight, experts.w2_weight_scale.view(torch.uint8),
			experts.w2_weight_scale_2, experts._post_expert_norm_weight, i32[_HEADER_INTS:tok], i32[4:8], i32[tok : tok + rows], i32[pos : pos + rows],
			ws["bf16"][:rows], ws["f32"][:rows], out, ws["xp"][:m],
		)
		hot_t = COLD_CHUNK_ROUTES if hot else NO_HOT_CHUNKS
		try:
			_fused_module(n).run(*args, ws["state"], experts.local_expert_offset, hot_t)
		except Exception as exc:
			_on.discard((device, n))
			_log_rows_off(device, n, f"call raised {type(exc).__name__}: {exc}")
			return experts._forward_marlin_chain(x, scores, ids, post_norm)
		return out

	def _launch(self, tokens, device):
		rule = _rule(self.num_local_experts, self.top_k, tokens, device, "tile")
		return None if rule is None else {**_LAUNCH_DEFAULTS, **rule}

	def _gather_norm(self, norm, device):
		if self._rms_norm_cls is None:
			from sglang.srt.layers.muse_spark.muse_spark_layers import (MuseSpark1xRMSNorm,)

			self._rms_norm_cls = MuseSpark1xRMSNorm
		if type(norm) is not self._rms_norm_cls:
			return None
		gamma = norm._get_effective_weight()
		if _fits(gamma, torch.bfloat16, (self.hidden_size,), device):
			return gamma, norm.eps
		return None

	def _bank_maps(self, experts):
		key = tuple(_data_ptr(getattr(experts, name)) for name, _, _ in _BANK)
		if key == self._bank_key:
			return self._maps
		reason = bank_refusal(experts, on_device=False)
		if reason is not None:
			self._off = reason
			logger.warning("%s: stock path (%s)", self.op, reason)
			return None
		maps = []
		for mode, name in enumerate(("w13_weight", "w2_weight")):
			codes, scales = getattr(experts, name), getattr(experts, name + "_scale")
			out = torch.empty((6 * 128,), dtype=torch.uint8, device="cpu")
			self._module.dqf_bank_maps(codes, scales.view(torch.uint8), mode, out)
			maps.append(out)
		self._up_maps = None
		if self._up is not None:
			try:
				out = torch.empty((4 * 128,), dtype=torch.uint8, device="cpu")
				self._up.dqf_up_bank_maps(
					experts.w13_weight, experts.w13_weight_scale.view(torch.uint8), experts.w2_weight, experts.w2_weight_scale.view(torch.uint8), out,
				)
				self._up_maps = out
			except Exception as exc:
				self._dqf_up_off("bank maps", exc)
		self._maps, self._bank_key = tuple(maps), key
		return self._maps

	def own_shard_first(self, x, topk_scores, topk_ids, pre_expert_norm, tokens):
		box, experts, device = _mailbox["box"], self._experts, x.device
		if not (box is not None and tokens > _OWN_MIN_TOKENS and not torch.cuda.is_current_stream_capturing()):
			return
		norm = self._gather_norm(pre_expert_norm, device)
		if (
			x.shape[0] != -(-tokens // box.world)
			or x.shape[0] > box.rows
			or norm is None
			or self._off is not None
			or experts._fp4_layout != 2
			or self._bank_maps(experts) is None
			or self._launch(x.shape[0], device) is None
			or self._launch(tokens, device) is None
		):
			return
		x.record_stream(torch.cuda.current_stream())
		self._run(experts, x, topk_scores, topk_ids, norm, tokens)

	def _run(self, experts, x, topk_scores, topk_ids, norm, whole=0):
		module, flag = self._module, self._flag
		flag.used = True
		tokens, topk, local = x.shape[0], self.top_k, self.num_local_experts
		hidden, inter = self.hidden_size, self.intermediate_size
		launch = self._launch(tokens, x.device)
		grid_cap, tail_rule = launch["grid_cap"], launch["partial_tile_rule"]
		if whole:
			grid_cap = (torch.cuda.get_device_properties(x.device).multi_processor_count - _NCCL_CTAS)
		rows = tokens * topk + local * _ALIGN
		device = x.device
		local_ids = torch.empty((tokens, topk), dtype=torch.int32, device=device)
		weights = torch.empty((tokens, topk), dtype=torch.float32, device=device)
		ints = torch.empty((3, local), dtype=torch.int32, device=device)
		box = _mailbox["box"] if _mailbox["asked"] or whole else None
		shard = (tokens if whole else -(-tokens // box.world)) if box is not None else 0
		if box is not None and shard > box.rows:
			box = None
		up = None
		if launch["dqf_up"] and self._up_maps is not None and not whole:
			up = self._up
		ctr = torch.empty((2 if up is None else 3 + rows // _ALIGN,), dtype=torch.int32, device=device)
		tail = (flag.err, ctr, grid_cap, tail_rule)
		part = torch.empty(((tokens * topk + _ROUTES_PER_PART - 1) // _ROUTES_PER_PART, local), dtype=torch.int32, device=device)
		own = _mailbox["own"] if box is not None and not whole else None
		ids = topk_ids.contiguous()
		if whole or own is not None:
			ids = ids.clone()
			if whole:
				ids[min(max(whole - box.rank * tokens, 0), tokens) :] = -1
			else:
				ids[box.rank * shard : (box.rank + 1) * shard] = -1
		module.route_cuda(ids, topk_scores.contiguous(), experts._expert_map, local_ids, weights, ints, part, ctr)
		counts, cursor, starts = ints[0], ints[1], ints[2]
		packed = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
		row_of = torch.empty((tokens, topk), dtype=torch.int32, device=device)
		if box is None:
			self._norm_module.gather_norm_cuda(x, norm[0], norm[1], local_ids, cursor, starts, counts, packed, row_of)
		else:
			slot_of = torch.empty((rows,), dtype=torch.int32, device=device)
			self._norm_module.gather_norm_slots_cuda(x, norm[0], norm[1], local_ids, cursor, starts, counts, packed, row_of, slot_of, shard)
		w13_scale_2, w2_scale_2 = experts.w13_weight_scale_2, experts.w2_weight_scale_2
		act = torch.empty((rows, inter), dtype=torch.bfloat16, device=device)
		down = boxed = None
		if up is not None:
			try:
				if box is None:
					up.dqf_up_run(packed, act, self._up_maps, counts, starts, w13_scale_2, flag.err, ctr, grid_cap, 1)
					down = packed
				else:
					up.dqf_up_run_mailbox(
						packed, act, self._up_maps, counts, starts, w13_scale_2, w2_scale_2, slot_of, box.ptrs, box.ctl, box.rank, flag.err, ctr, grid_cap, 1,
					)
					boxed = True
			except Exception as exc:
				self._dqf_up_off("the launch", exc)
		if down is None and boxed is None:
			module.dqf_run_mapped(packed, self._maps[0], counts, starts, w13_scale_2, act, 0, *tail)
		del packed
		norm_w, eps = experts._post_expert_norm_weight, experts._post_expert_norm_eps
		if box is not None:
			if boxed is None:
				table = ((box.own_ptrs, box.own, 0) if whole else (box.ptrs, box.ctl, box.rank))
				module.dqf_run_mailbox(act, self._maps[1], counts, starts, w2_scale_2, slot_of, *table, *tail)
			del act
			if whole:
				_mailbox["own"] = torch.cuda.current_stream().record_event()
				return None
			out = torch.empty((shard, hidden), dtype=torch.bfloat16, device=device)
			if own is not None:
				torch.cuda.current_stream().wait_event(own)
				_mailbox["own"] = None
			module.mbox_post_norm_cuda(box.box, box.flags, box.ctl, topk_ids.contiguous(), weights, norm_w, out, eps, box.rank * shard, flag.err)
			_mailbox["took"] = True
			return out
		if down is None:
			down = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
			module.dqf_run_mapped(act, self._maps[1], counts, starts, w2_scale_2, down, 1, *tail)
		del act
		out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
		module.post_norm_contig_direct_scaled_cuda(down, row_of, weights, norm_w, out, eps, local_ids, w2_scale_2)
		return out


def _data_ptr(t):
	return t.data_ptr() if isinstance(t, torch.Tensor) else None


def _layer_dims(experts):
	return (experts.global_num_experts, experts.num_local_experts, experts.top_k, experts.hidden_size, experts.intermediate_size_per_partition)


def _device_capability():
	return torch.cuda.get_device_capability() if torch.cuda.is_available() else None


def _layer_unfit(experts, tile=True):
	if not (_device_capability() == (9, 0) if tile else _sm90()):
		return "not CUDA sm_90"
	# Not bitwise stock's chain (the SiLU): a request's bits would depend on its batch.
	if tile and fused_op_tuning.deterministic_inference():
		return "deterministic inference"
	if not experts.use_marlin:
		return "not the Marlin backend"
	if _layer_dims(experts) != _KERNEL_DIMS:
		return f"dims {_layer_dims(experts)}, not {_KERNEL_DIMS}"
	offset, expert_map = experts.local_expert_offset, experts._expert_map
	if offset % 32 or not 0 <= offset <= 224:
		return f"local expert offset {offset}"
	if tile and not (expert_map is not None and expert_map.dtype == torch.int32 and expert_map.is_contiguous() and _dense_map(experts)):
		return "EP map is not dense for this rank"
	return None
