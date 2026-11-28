from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.fused_op import BaseFusedOp, register_fused_op
from sglang.kernels.ops.layernorm import _muse_spark_tuning as tuning
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

_SM90 = frozenset({CapabilityRequirement.cuda(min_sm=(9, 0), max_sm=(9, 0))})
_N = 4096
_EPS = 1e-5
POOL_RMS_NORM_MAX_ROWS = 256
_CHECK_ROWS = (1, 2, 8, 64, 129, 256)
_CONFIG_DIR = tuning._CONFIG_DIR


def _launch(x):
	return tuning.first_rule(_CONFIG_DIR, "muse_spark_pool_rms_norm", device_index=x.device.index, n=x.shape[1], m=x.shape[0])


@triton.jit
def _norm_torch(X, W, Y, PDL: tl.constexpr):
	"""Serving launches it with PDL; the TRITON_INTERPRET test without."""
	row = tl.program_id(0)
	d = tl.arange(0, 4096)
	if PDL:
		tl.extra.cuda.gdc_launch_dependents()
		tl.extra.cuda.gdc_wait()
	# W after the wait: the kernel before may write it.
	w = tl.load(W + d).to(tl.float32)
	base = X + row * 4096
	# torch's order: t = lane + 32 warp sums fma(v, v, acc) at 512 j + 4 t + ii (j < 8, ii < 4), exact
	t = tl.arange(0, 128)
	acc = tl.zeros((128,), tl.float32)
	for j in tl.static_range(8):
		for ii in tl.static_range(4):
			v = tl.load(base + j * 512 + t * 4 + ii).to(tl.float32)
			acc += v * v
	# shfl_down 16..1 per warp, then warps (0 + 2) + (1 + 3).
	a = tl.reshape(acc, (4, 2, 2, 2, 2, 2))
	a = tl.sum(a, 1)
	a = tl.sum(a, 1)
	a = tl.sum(a, 1)
	a = tl.sum(a, 1)
	a = tl.sum(a, 1)
	a = tl.sum(tl.reshape(a, (2, 2)), 0)
	s = tl.sum(a, 0)
	# s / 4096 is exact; rsqrt.approx as rsqrtf; w * (rstd * x) in FP32, one BF16 rounding.
	rstd = tl.rsqrt(s * 0.000244140625 + 1.0e-5)
	x = tl.load(base + d).to(tl.float32)
	tl.store(Y + row * 4096 + d, (x * rstd * w).to(tl.bfloat16))


class MuseSparkPoolRMSNormOp(BaseFusedOp):
	op = "layernorm.muse_spark_pool_rms_norm"
	priority = (KernelBackend.TRITON,)
	capabilities = {KernelBackend.TRITON: _SM90}

	def backend_eligible(self, backend, x, weight, eps):
		return super().backend_eligible(backend, x, weight, eps) and (
			backend is not KernelBackend.TRITON
			or eps == _EPS
			and x.dim() == 2
			and 0 < x.shape[0] <= POOL_RMS_NORM_MAX_ROWS
			and tuning.plain(x, torch.bfloat16, (x.shape[0], _N))
			and tuning.plain(weight, torch.bfloat16, (_N,))
			and weight.device == x.device
			and _launch(x) is not None
		)

	def forward_native(self, x, weight, eps):
		return F.rms_norm(x, (x.shape[-1],), weight, eps).to(x.dtype)

	def forward_triton(self, x, weight, eps):
		if not self.backend_eligible(KernelBackend.TRITON, x, weight, eps):
			return self.forward_native(x, weight, eps)
		return self.run_kernel(x, weight)

	def run_kernel(self, x, weight):
		out = torch.empty_like(x)
		warps = _launch(x)["num_warps"]
		_norm_torch[(x.shape[0],)](x, weight, out, True, num_warps=warps, launch_pdl=True)
		return out


_POOL_RMS_NORM = register_fused_op(MuseSparkPoolRMSNormOp(), __name__, "_POOL_RMS_NORM")


def log_verdict(reason):
	tuning.log_verdict(MuseSparkPoolRMSNormOp.op, _CONFIG_DIR, reason)


def _cases(device):
	gen = torch.Generator(device=device).manual_seed(1111)
	f32 = {"dtype": torch.float32, "device": device}
	w = (1 + 0.1 * torch.randn(_N, generator=gen, **f32)).to(torch.bfloat16)
	for rows in _CHECK_ROWS:
		x = torch.randn((rows, _N), generator=gen, **f32).to(torch.bfloat16)
		if _launch(x) is not None:
			yield x, w


@functools.cache
def check(device):
	return tuning.start_check(
		MuseSparkPoolRMSNormOp.op, _cases(device), lambda case: _POOL_RMS_NORM.run_kernel(*case),
		lambda case: F.rms_norm(case[0], (_N,), case[1], _EPS).to(torch.bfloat16), device, catch=(Exception,),
	)


def muse_spark_pool_rms_norm(x, weight, eps):
	return _POOL_RMS_NORM(x, weight, eps)


def _on_sm90():
	from sglang.srt.utils.common import get_device_capability, is_cuda

	return is_cuda() and get_device_capability() == (9, 0)


def supported(pre_expert_proj):
	if pre_expert_proj is None:
		return False
	sm90 = _on_sm90()
	device = torch.device("cuda", torch.cuda.current_device()) if sm90 else None
	reason = check(device) if sm90 else "not sm_90"
	log_verdict(reason)
	return reason is None


def norm_pooler_output(expert_input, norm):
	if expert_input.shape[0] > POOL_RMS_NORM_MAX_ROWS or torch.compiler.is_compiling():
		return None
	return muse_spark_pool_rms_norm(expert_input, norm._get_effective_weight(), norm.eps)
