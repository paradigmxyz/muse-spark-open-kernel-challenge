import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl

Config = tuple[int, int, int, int, bool, int, int]

@triton.jit
def _prefetch_slice_l2(w_ptr, pid_n, k0, pid_m, num_pid_m, K: tl.constexpr, BLOCK_N: tl.constexpr, LINES: tl.constexpr):
	line = tl.arange(0, LINES)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
	rows = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
	ptrs = w_ptr + rows[None, :] * K + k0 + tl.arange(0, LINES)[:, None] * 64
	tl.inline_asm_elementwise(
		"{\n.reg .pred p;\nsetp.ne.b32 p, $2, 0;\n@p prefetch.global.L2 [$1];\nmov.u32 $0, 0;\n}", "=r,l,r",
		[ptrs, (line % num_pid_m == pid_m).to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1,
	)


@triton.jit
def _skinny_gemm_kernel(
	x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, M, stride_xm, stride_om, K: tl.constexpr,
	BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr, SWAP_AB: tl.constexpr,
	TWO_W: tl.constexpr, USE_PDL: tl.constexpr, PREFETCH_W: tl.constexpr,
):
	if USE_PDL:
		if PREFETCH_W:
			ks = tl.program_id(1) * (K // SPLIT_K)
			pid_m0, n_m = tl.program_id(2), tl.num_programs(2)
			_prefetch_slice_l2(w_ptr, tl.program_id(0), ks, pid_m0, n_m, K, BLOCK_N, PREFETCH_W)
			if TWO_W:
				_prefetch_slice_l2(w2_ptr, tl.program_id(0), ks, pid_m0, n_m, K, BLOCK_N, PREFETCH_W)
		tl.extra.cuda.gdc_wait()
		if not TWO_W:
			tl.extra.cuda.gdc_launch_dependents()
	pid_n = tl.program_id(0)
	pid_s = tl.program_id(1)
	pid_m = tl.program_id(2)
	K_PER_SPLIT: tl.constexpr = K // SPLIT_K
	k0 = pid_s * K_PER_SPLIT

	offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
	offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
	offs_k = k0 + tl.arange(0, BLOCK_K)
	w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
	x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
	if TWO_W:
		w2_ptrs = w2_ptr + offs_n[:, None] * K + offs_k[None, :]
	m_mask = offs_m[:, None] < M

	acc = tl.zeros((BLOCK_N, BLOCK_M) if SWAP_AB else (BLOCK_M, BLOCK_N), dtype=tl.float32)
	for _ in range(0, K_PER_SPLIT, BLOCK_K):
		xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
		wt = tl.load(w_ptrs, eviction_policy="evict_first")
		acc = tl.dot(wt, tl.trans(xt), acc) if SWAP_AB else tl.dot(xt, tl.trans(wt), acc)
		if TWO_W:
			w2t = tl.load(w2_ptrs, eviction_policy="evict_first")
			acc = tl.dot(w2t, tl.trans(xt), acc) if SWAP_AB else tl.dot(xt, tl.trans(w2t), acc)
			w2_ptrs += BLOCK_K
		x_ptrs += BLOCK_K
		w_ptrs += BLOCK_K

	o_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None] if SWAP_AB else out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
	o_mask = offs_m[None, :] < M if SWAP_AB else m_mask

	if SPLIT_K == 1:
		tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=o_mask)
	else:
		TILE: tl.constexpr = BLOCK_N * BLOCK_M
		num_tiles = tl.num_programs(0) * tl.num_programs(2)
		tile_id = pid_m * tl.num_programs(0) + pid_n
		loc = tl.arange(0, acc.shape[0])[:, None] * acc.shape[1] + tl.arange(0, acc.shape[1])[None, :]
		tl.store(ws_ptr + (pid_s * num_tiles + tile_id).to(tl.int64) * TILE + loc, acc)
		tl.debug_barrier()
		count = tl.atomic_add(cnt_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
		if count == SPLIT_K - 1:
			total = tl.load(ws_ptr + tile_id.to(tl.int64) * TILE + loc, cache_modifier=".cg")
			for s in range(1, SPLIT_K):
				total += tl.load(ws_ptr + (s * num_tiles + tile_id).to(tl.int64) * TILE + loc, cache_modifier=".cg")
			tl.store(o_ptrs, total.to(out_ptr.dtype.element_ty), mask=o_mask)
			tl.atomic_xchg(cnt_ptr + tile_id, 0, sem="relaxed", scope="gpu")


_scratch = {}
_retired_scratch = []
_COUNTERS = 8192


def _get_scratch(device, slot, ws_elems):
	key = (device, slot)
	entry = _scratch.get(key)
	if entry is None or entry[0].numel() < ws_elems:
		if entry is not None:
			_retired_scratch.append(entry)
		entry = (torch.empty(max(ws_elems, 1), dtype=torch.float32, device=device), torch.zeros(_COUNTERS, dtype=torch.int32, device=device))
		_scratch[key] = entry
	return entry


def skinny_gemm(
	x, w, config, w2=None,
	out=None, out_dtype=None, prefetch_lines=0,
):
	m, k = x.shape
	n = w.shape[0]
	two_w = w2 is not None
	block_m, block_n, block_k, split_k, swap_ab, num_warps, num_stages = config
	assert n % block_n == 0 and k % (split_k * block_k) == 0, (m, n, k, config)
	if out is None:
		out = torch.empty((m, n), dtype=out_dtype or x.dtype, device=x.device)
	grid_m = triton.cdiv(m, block_m)
	ws, cnt = _get_scratch(x.device, (n, k, two_w), split_k * grid_m * block_m * n) if split_k > 1 else (out, out)
	use_pdl = is_arch_support_pdl()
	lines = min(prefetch_lines, k // split_k // 64) if use_pdl else 0
	_skinny_gemm_kernel[(n // block_n, split_k, grid_m)](
		x, w, w2 if two_w else w, out, ws, cnt, m, x.stride(0), out.stride(0), K=k, BLOCK_M=block_m,
		BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k, SWAP_AB=swap_ab, TWO_W=two_w, USE_PDL=use_pdl,
		num_warps=num_warps, num_stages=num_stages, launch_pdl=use_pdl, PREFETCH_W=1 << lines.bit_length() - 1 if lines else 0,
	)
	return out


_DISPATCH = {
	(256, 8192, True): (
		(16, (16, 32, 128, 16, True, 2, 4)), (32, (32, 16, 128, 16, True, 2, 4)), (64, (64, 16, 128, 8, True, 4, 4)),
		(128, (64, 32, 256, 8, False, 4, 3)), (256, (64, 64, 128, 8, False, 4, 4)),
	),
	(256, 8192, False): ((32, (32, 16, 128, 8, True, 4, 4)), (128, (64, 32, 128, 8, False, 4, 4))),
	(512, 8192, False): ((16, (16, 32, 256, 8, True, 2, 4)), (32, (16, 32, 256, 8, True, 2, 3))),
	(1024, 4096, False): ((16, (16, 16, 128, 8, True, 2, 4)), (32, (16, 64, 128, 4, True, 4, 4))),
	(1280, 8192, False): ((8, (16, 16, 128, 8, True, 2, 4)), (16, (16, 32, 128, 8, True, 4, 4)), (32, (32, 64, 128, 4, True, 4, 4))),
	(2304, 8192, False): ((8, (16, 64, 128, 4, True, 4, 4)), (16, (16, 64, 128, 4, True, 4, 4)), (32, (32, 64, 128, 4, True, 4, 4))),
	(4096, 8192, False): (
		(8, (16, 32, 512, 1, True, 2, 4)), (16, (16, 32, 512, 1, True, 2, 4)), (32, (32, 64, 128, 4, True, 4, 3)), (64, (64, 64, 128, 2, True, 4, 4)),
	),
	(7168, 8192, False): ((8, (16, 32, 256, 1, True, 4, 4)), (16, (16, 32, 256, 1, True, 4, 3)), (32, (32, 64, 256, 1, True, 4, 4))),
	(8192, 1024, False): (
		(8, (16, 64, 128, 1, True, 4, 6)), (16, (16, 64, 128, 1, True, 4, 4)), (32, (32, 64, 128, 1, True, 4, 4)), (64, (64, 64, 128, 1, True, 4, 4)),
	),
}

_UNALIGNED_M = {(64, 64, 128, 8, False, 4, 4): (64, 32, 128, 8, False, 4, 3)}

_PREFETCH = {(2304, 8192, False): (32, 4), (1024, 4096, False): (32, 8), (256, 8192, True): (32, 8), (8192, 1024, False): (64, 2)}

_LT_MAX_M = {(2304, 8192): 232, (1024, 4096): 256}

_ready = set()


def _prefetch_lines(m, n, k, two_w):
	max_m, lines = _PREFETCH.get((n, k, two_w), (0, 0))
	return lines if m <= max_m else 0


def _prepare(n, k, two_w, device):
	key = (device, n, k, two_w)
	if key in _ready:
		return
	w = torch.zeros((n, k), dtype=torch.bfloat16, device=device)
	out_dtype = torch.float32 if two_w else torch.bfloat16
	for max_m, config in _DISPATCH[(n, k, two_w)]:
		x = torch.zeros((max_m, k), dtype=torch.bfloat16, device=device)
		for lines in sorted({0, _prefetch_lines(max_m, n, k, two_w)}):
			skinny_gemm(x, w, config, w2=w if two_w else None, out_dtype=out_dtype, prefetch_lines=lines)
	_ready.add(key)


def graph_linear(
	x, w, w2=None, out_dtype=None, out=None,
):
	if x.dim() != 2 or w.dim() != 2 or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
		return None
	m, k = x.shape
	n = w.shape[0]
	two_w = w2 is not None
	if (n, k, two_w) not in _DISPATCH or torch.compiler.is_compiling():
		return None
	if not (
		w.shape[1] == k and w.is_contiguous() and x.stride(1) == 1 and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0
		and w.data_ptr() % 16 == 0 and x.device == w.device and (w2 is None or (w2.shape == w.shape and w2.dtype == w.dtype and w2.is_contiguous()))
		and (out is None or (out.shape == (m, n) and out.dtype == (out_dtype or x.dtype) and out.is_contiguous() and out.data_ptr() % 16 == 0))
	):
		return None
	if not torch.cuda.is_current_stream_capturing():
		_prepare(n, k, two_w, x.device)
		return None
	if (x.device, n, k, two_w) not in _ready:
		return None
	config = next((_UNALIGNED_M.get(c, c) if m % 16 else c for max_m, c in _DISPATCH[(n, k, two_w)] if m <= max_m), None)
	if config is None:
		if two_w or m > _LT_MAX_M.get((n, k), 0) or (out_dtype or x.dtype) != x.dtype:
			return None
		from sglang.srt.layers.muse_spark.muse_spark_prefill_sp import _PICK, mm_out

		return mm_out(x, w, out if out is not None else x.new_empty(m, n)) if m in _PICK[(n, k)] else None
	return skinny_gemm(x, w, config, w2=w2, out=out, out_dtype=out_dtype, prefetch_lines=_prefetch_lines(m, n, k, two_w))
