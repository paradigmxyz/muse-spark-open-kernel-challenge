import torch
import triton
import triton.language as tl

MAX_TOKENS, SPLIT, BN, BK = 32, 16, 32, 64
_WIDE = {**dict.fromkeys(range(33, 129), 32), **dict.fromkeys(range(241, 257), 64)}
_workspaces = {}


@triton.jit
def _router_splitk_kernel(
	x_ptr,
	w_ptr,
	out_ptr,
	part_ptr,
	cnt_ptr,
	M,
	K: tl.constexpr,
	E: tl.constexpr,
	BM: tl.constexpr,
	BN: tl.constexpr,
	BK: tl.constexpr,
	SPLIT: tl.constexpr,
	MAXM: tl.constexpr,
):
	tile, split = tl.program_id(0), tl.program_id(1)
	tl.extra.cuda.gdc_launch_dependents()
	rm, rn = tl.program_id(2) * BM + tl.arange(0, BM), tile * BN + tl.arange(0, BN)
	rk = split * (K // SPLIT) + tl.arange(0, BK)
	x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
	w_ptrs = w_ptr + rk[:, None] * (2 * E) + rn[None, :]
	hi = tl.zeros((BM, BN), tl.float32)
	lo = tl.zeros((BM, BN), tl.float32)
	for _ in range(K // SPLIT // BK):
		a = tl.load(x_ptrs, mask=rm[:, None] < M, other=0.0)
		hi = tl.dot(a, tl.load(w_ptrs), hi)
		lo = tl.dot(a, tl.load(w_ptrs + E), lo)
		x_ptrs += BK
		w_ptrs += BK * 2 * E
	mask, offs = rm[:, None] < M, rm[:, None] * E + rn[None, :]
	tl.store(part_ptr + split * MAXM * E + offs, hi + lo, mask=mask)
	tl.debug_barrier()
	cnt = cnt_ptr + tl.program_id(2) * tl.num_programs(0) + tile
	if tl.atomic_add(cnt, 1, sem="acq_rel") == SPLIT - 1:
		acc = tl.zeros((BM, BN), tl.float32)
		for s in tl.static_range(SPLIT):
			acc += tl.load(part_ptr + s * MAXM * E + offs, mask=mask, other=0.0, cache_modifier=".cg")
		tl.store(out_ptr + offs, acc, mask=mask)
		tl.store(cnt, 0)


def prepare(k, e, device):
	hilo = torch.zeros(k, 2 * e, dtype=torch.bfloat16, device=device)
	for m in (16, 32, 128, 256):
		router_splitk(torch.zeros(m, k, dtype=torch.bfloat16, device=device), hilo)
	torch.cuda.synchronize(device)


def router_splitk(x, hilo):
	(m, k), e = x.shape, hilo.shape[1] // 2
	if m > MAX_TOKENS and m not in _WIDE:
		return None
	ws = _workspaces.get(x.device)
	if ws is None:
		ws = _workspaces[x.device] = (torch.empty(8 * 256 * e, dtype=torch.float32, device=x.device), torch.zeros(e // 16, dtype=torch.int32, device=x.device))
	out = torch.empty(m, e, dtype=torch.float32, device=x.device)
	bm, bn, bk, split, maxm, stages = (max(16, triton.next_power_of_2(m)), BN, BK, SPLIT, MAX_TOKENS, 3) if m <= MAX_TOKENS else (64, _WIDE[m], 128, 8, 256, 4)
	_router_splitk_kernel[(e // bn, split, triton.cdiv(m, bm))](
		x, hilo, out, ws[0], ws[1], m, K=k, E=e, BM=bm, BN=bn, BK=bk, SPLIT=split, MAXM=maxm, num_warps=4, num_stages=stages
	)
	return out
