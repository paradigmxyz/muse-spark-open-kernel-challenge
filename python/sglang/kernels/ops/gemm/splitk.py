import torch
import triton
import triton.language as tl


@triton.jit
def _sum_cast(p_ptr, o_ptr, n, S: tl.constexpr, BLOCK: tl.constexpr):
	offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
	m = offs < n
	acc = tl.load(p_ptr + offs, mask=m, other=0.0)
	for s in tl.static_range(1, S):
		acc += tl.load(p_ptr + s * n + offs, mask=m, other=0.0)
	tl.store(o_ptr + offs, acc.to(tl.bfloat16), mask=m)


def partials(x, w, splits):
	m, k = x.shape
	n, h = w.shape[0], k // splits
	return torch.bmm(x.view(m, splits, h).transpose(0, 1), w.view(n, splits, h).transpose(0, 1).transpose(1, 2), out_dtype=torch.float32)


def splitk_gemm(x, w, splits):
	m, n = x.shape[0], w.shape[0]
	part = partials(x, w, splits)
	out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
	_sum_cast[(triton.cdiv(m * n, 2048),)](part, out, m * n, S=splits, BLOCK=2048, num_warps=4)
	return out
