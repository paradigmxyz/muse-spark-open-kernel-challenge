import functools
from typing import Optional
import torch
from sglang.kernels.jit.utils import is_arch_support_pdl
enabled = False
_compiled = {}
@functools.cache
def _tactic(m, n, k):
	from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import default_tactic
	try:
		tactic = default_tactic(m, n, k)
	except ValueError:
		return None
	return tactic if tactic.stages >= 3 else None
def _cute(t, rows_dynamic=False):
	from cutlass.cute.runtime import from_dlpack
	t = from_dlpack(t.detach(), assumed_align=32)
	if rows_dynamic:
		t = t.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
	return t
def gemm(x, weight):
	import cuda.bindings.driver as cuda
	m, k, n = x.numel() // x.shape[-1], x.shape[-1], weight.shape[0]
	strided_ok = m <= 16 and weight.stride(-1) == 1 and weight.stride(0) % 16 == 0
	if not (enabled and 1 <= m <= 32 and x.dtype == weight.dtype == torch.bfloat16 and x.is_contiguous() and (weight.is_contiguous() or strided_ok) and all(t.data_ptr() % 32 == 0 for t in (x, weight))):
		return None
	tactic = _tactic(m, n, k)
	key = (x.device.index, n, k, weight.stride(0), tactic)
	if tactic is None or (key not in _compiled and torch.cuda.is_current_stream_capturing()):
		return None
	out = torch.empty((m, n), dtype=x.dtype, device=x.device)
	args = (_cute(weight), _cute(x.view(m, k), True), _cute(out[0]), _cute(out, True))
	stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
	if key not in _compiled:
		from cutlass.cute import experimental as cute_ext
		from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (CpAsyncWarpSplitKKernel)
		kernel = CpAsyncWarpSplitKKernel(tactic, is_arch_support_pdl(), False)
		_compiled[key] = cute_ext.compile(kernel, *args, stream)
	_compiled[key](*args, stream)
	return out.view(*x.shape[:-1], n)
