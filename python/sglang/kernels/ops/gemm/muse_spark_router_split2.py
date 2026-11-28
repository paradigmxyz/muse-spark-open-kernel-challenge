from typing import Dict, Tuple
import torch
import triton
import triton.language as tl
MAX_TOKENS = 256
_PARTIAL_FLOATS = 1 << 19
_scratch: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
@triton.jit(do_not_specialize=["M"])
def _kernel(x, w, part, count, out, M, K: tl.constexpr, E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr):
	n, m, s = tl.program_id(0), tl.program_id(1), tl.program_id(2)
	rm = m * BM + tl.arange(0, BM)
	rn = n * BN + tl.arange(0, BN)
	rk = s * (K // SPLIT) + tl.arange(0, BK)
	xp = x + rm[:, None] * K + rk[None, :]
	wp = w + rk[:, None] * (2 * E) + rn[None, :]
	hi = tl.zeros((BM, BN), tl.float32)
	lo = tl.zeros((BM, BN), tl.float32)
	for _ in range(K // SPLIT // BK):
		a = tl.load(xp, mask=rm[:, None] < M, other=0.0)
		hi = tl.dot(a, tl.load(wp), hi)
		lo = tl.dot(a, tl.load(wp + E), lo)
		xp += BK
		wp += BK * 2 * E
	tile = m * tl.num_programs(0) + n
	r = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
	p = part + (tile * SPLIT + s) * 2 * BM * BN + r
	tl.store(p, hi)
	tl.store(p + BM * BN, lo)
	tl.debug_barrier()
	if tl.atomic_add(count + tile, 1, sem="acq_rel") == SPLIT - 1:
		hi = tl.zeros((BM, BN), tl.float32)
		lo = tl.zeros((BM, BN), tl.float32)
		for i in range(SPLIT):
			q = part + (tile * SPLIT + i) * 2 * BM * BN + r
			hi += tl.load(q, cache_modifier=".cg")
			lo += tl.load(q + BM * BN, cache_modifier=".cg")
		o = out + rm[:, None] * E + rn[None, :]
		tl.store(o, hi + lo, mask=rm[:, None] < M)
		tl.atomic_xchg(count + tile, 0)
def _config(m):
	if m <= 32:
		return max(16, triton.next_power_of_2(m)), 32, 8, 128
	if m <= 64:
		return 64, 16, 8, 256
	return 64, 32, 8 if m <= 128 else 4, 128
def router_split2_supported(x, hilo):
	return (x.is_cuda and x.dtype == hilo.dtype == torch.bfloat16 and x.dim() == 2 and 1 <= x.shape[0] <= MAX_TOKENS and x.shape[1] == hilo.shape[0] and x.shape[1] % 2048 == 0 and hilo.shape[1] % 64 == 0 and hilo.shape[1] <= 512 and x.is_contiguous() and hilo.is_contiguous())
def router_split2(x, hilo):
	m, k = x.shape
	e = hilo.shape[1] // 2
	assert m <= MAX_TOKENS
	bm, bn, split, bk = _config(m)
	if x.device not in _scratch:
		_scratch[x.device] = (torch.empty(_PARTIAL_FLOATS, dtype=torch.float32, device=x.device), torch.zeros(64, dtype=torch.int32, device=x.device))
	part, count = _scratch[x.device]
	out = torch.empty(m, e, dtype=torch.float32, device=x.device)
	stages = min(4, (200 << 10) // ((bm + 2 * bn) * bk * 2))
	_kernel[(e // bn, triton.cdiv(m, bm), split)](x, hilo, part, count, out, m, K=k, E=e, BM=bm, BN=bn, BK=bk, SPLIT=split, num_warps=4, num_stages=stages)
	return out
