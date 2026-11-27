import dataclasses
import functools
import logging
from ctypes import CDLL, byref, c_char, c_float, c_int, c_int32, c_int64, c_size_t, c_uint16, c_uint32, c_uint64, c_void_p, sizeof

import torch
from cuda.bindings import runtime as rt
from torch.distributed._symmetric_memory import (
	_fused_all_gather_matmul_impl, _get_backend_stream as _side_stream, get_symm_mem_workspace as _workspace, reduce_partials,
)
from triton import jit, language as tl

from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication.muse_spark_boundary_comm_fused import all_gather_rmsnorm, all_gather_wide
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import _get_flat_tid, _local_ld_128, _multimem_st_128, all_gather_inner, create_state
from sglang.srt.layers.muse_spark.muse_spark_dp_flood import flood_alloc
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

logger = logging.getLogger(__name__)

_C32F, _R32F, _RBF16, _TRANSA, _TRANSB, _MAX_WS = 68, 0, 14, 3, 4, 1
_SM_TARGET, _SPLITK_NUM, _REDUCTION_SCHEME = 15, 2, 3
_TILE = ((1, c_uint32), (8, c_uint16), (5, c_uint32))
_PICK = {
	(2304, 8192): {
		64: (313, 2, 1), 184: (15, 2, 0), 192: (15, 2, 0), 200: (317, 2, 1), 208: (317, 2, 1), 232: (318, 2, 1),
		384: 2, 392: 1, 400: 3, 416: 2, 424: 2, 432: 2, 440: 1, 448: 2, 464: 2, 472: 1, 480: 2, 488: 1, 504: 1, 576: -1, 1344: -1, 1728: -1, 4096: (240, 5, 6), 7168: (503, 5, 7),
	},
	(1024, 4096): {
		160: (313, 2, 1), 176: (12, 2, 0), 184: (12, 2, 0), 192: (12, 2, 0), 200: (314, 3, 1), 208: (13, 2, 1), 224: (13, 2, 1), 232: (12, 2, 0),
		240: (104, 2, 0), 248: (12, 5, 0), 256: (12, 5, 0),
	},
	(8192, 1024): {352: 3, 384: 3, 416: 2, 448: 3, 480: 3, 512: 2, 4096: 3},
	(4096, 8192): {160: -1, 5376: (503, 5, 7), 7168: (504, 3, 5)},
	(8192, 8192): {7168: (504, 3, 5)},
	(8192, 4096): {7168: (504, 3, 5)},
}


def _ok(status):
	if status:
		raise RuntimeError("cuBLASLt status %d" % status)


@functools.cache
def _lt():
	maps = [ln.split()[-1] for ln in open("/proc/self/maps") if "libcublasLt.so" in ln]
	lib = CDLL(maps[0] if maps else "libcublasLt.so.%s" % torch.version.cuda.split(".")[0])
	handle = c_void_p()
	_ok(lib.cublasLtCreate(byref(handle)))
	return lib, handle, c_float(1.0), c_float(0.0)


@functools.cache
def _plan(m, n, k, ldx, ldw, ldd, sms):
	idx = 0 if sms else _PICK.get((n, k), {}).get(m, 0)
	tile, idx = (idx, 0) if isinstance(idx, tuple) else ((), idx)
	if idx < 0:
		return None
	(lib, handle, _, _), ref = _lt(), byref
	desc, pref, count = c_void_p(), c_void_p(), c_int(0)
	_ok(lib.cublasLtMatmulDescCreate(ref(desc), _C32F, _R32F))
	for attr, op in ((_TRANSA, 1), (_TRANSB, 0)) + (((_SM_TARGET, sms),) if sms else ()):
		_ok(lib.cublasLtMatmulDescSetAttribute(desc, attr, ref(c_int32(op)), c_size_t(4)))
	lay = [c_void_p() for _ in range(3)]
	for d, (r, c, ld) in zip(lay, ((k, n, ldw), (k, m, ldx), (n, m, ldd))):
		_ok(lib.cublasLtMatrixLayoutCreate(ref(d), _RBF16, c_uint64(r), c_uint64(c), c_int64(ld)))
	_ok(lib.cublasLtMatmulPreferenceCreate(ref(pref)))
	_ok(lib.cublasLtMatmulPreferenceSetAttribute(pref, _MAX_WS, ref(c_uint64(0)), c_size_t(8)))
	res = (c_char * (96 * 8))()
	st = lib.cublasLtMatmulAlgoGetHeuristic(handle, desc, lay[0], lay[1], lay[2], lay[2], pref, 8, res, ref(count))
	lib.cublasLtMatmulPreferenceDestroy(pref)
	if st or idx >= count.value:
		return None
	algo = (c_char * 64).from_buffer_copy(res, 96 * idx)
	for (attr, ct), val in zip(_TILE, tile):
		_ok(lib.cublasLtMatmulAlgoConfigSetAttribute(ref(algo), attr, ref(ct(val)), c_size_t(sizeof(ct))))
	if sms:
		for attr, most in ((_SPLITK_NUM, 1), (_REDUCTION_SCHEME, 0)):
			val, size = c_uint32(0), c_size_t(0)
			st = lib.cublasLtMatmulAlgoConfigGetAttribute(ref(algo), attr, ref(val), c_size_t(4), ref(size))
			if st or val.value > most:
				return None
	return desc, lay, algo


def mm_out(x, w, out, sms=0):
	if x.dtype == w.dtype == out.dtype == torch.bfloat16 and x.shape[0] and x.stride(1) == w.stride(1) == out.stride(1) == 1:
		plan = _plan(x.shape[0], w.shape[0], x.shape[1], x.stride(0), w.stride(0), out.stride(0), sms)
		if plan is not None:
			(desc, (lw, lx, ld), algo), (lib, handle, one, zero) = plan, _lt()
			if not lib.cublasLtMatmul(
				handle, desc, byref(one), c_void_p(w.data_ptr()), lw, c_void_p(x.data_ptr()), lx, byref(zero), c_void_p(out.data_ptr()), ld,
				c_void_p(out.data_ptr()), ld, algo, None, c_size_t(0), c_void_p(torch.cuda.current_stream().cuda_stream)):
				return out
	return torch.mm(x, w.t(), out=out)


def linear(x, w):
	return mm_out(x, w, x.new_empty((x.shape[0], w.shape[0])))


MIN_TOKENS = 576
FUSED_MIN_TOKENS = 3072
GATHER_MAX_TOKENS = 8192
HALVES_MIN_TOKENS = 1024
HALVES_STORE_PROGRAMS = 8
_MULTICAST_THREADS = 256
_MULTICAST_PROGRAM_THREADS = 1024


def _per_device(make):
	make = cache_once(make)
	return lambda: make(torch.accelerator.current_device_index())


@_per_device
def _sm_count(dev) -> int:
	return torch.cuda.get_device_properties(dev).multi_processor_count


@jit(do_not_specialize=["row0", "n_chunks"])
def _multicast_rows(x, mc, row0, n_chunks, H: tl.constexpr, NT: tl.constexpr):
	start = tl.program_id(0) * NT
	while start < n_chunks:
		chunk = start + _get_flat_tid()
		mask = chunk < n_chunks
		a, b, c, d = _local_ld_128(x.to(tl.pointer_type(tl.uint64)) + chunk * 2, mask)
		at = row0.to(tl.int64) * (H // 8) + chunk
		_multimem_st_128(mc.to(tl.int64).to(tl.pointer_type(tl.uint64)) + at * 2, a, b, c, d, mask)
		start += tl.num_programs(0) * NT


@jit(do_not_specialize=["rows", "rank"])
def _sum_rows(parts, ids, out, rows, rank, per_rank, H: tl.constexpr, K: tl.constexpr, W: tl.constexpr, RUNS: tl.constexpr):
	r, h = tl.program_id(0), tl.arange(0, H)
	t = rank * rows + r
	owner = tl.load(ids + t * K + tl.arange(0, K))
	if not RUNS:
		owner //= per_rank
	acc = tl.zeros([H], tl.float32)
	for src in tl.static_range(W):
		live = tl.max((owner == src).to(tl.int32), 0) > 0
		acc += tl.load(parts[src] + t * H + h, mask=live, other=0.0).to(tl.float32)
	tl.store(out + r * H + h, acc.to(tl.bfloat16))


@_per_device
def _pull_events(dev):
	return [torch.Event(device=torch.device("cuda", dev)) for _ in range(2)]


@_per_device
def _gather_stream(dev):
	return torch.cuda.Stream(device=dev)


def _memcpy2d(dst, src, pitch, width, height, stream):
	err = rt.cudaMemcpy2DAsync(dst, pitch, src, pitch, width, height, rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream.cuda_stream)[0]
	if err != rt.cudaError_t.cudaSuccess:
		raise RuntimeError("cudaMemcpy2DAsync: %s" % (err,))


def _capturing(stream):
	return rt.cudaStreamIsCapturing(stream.cuda_stream)[1] == rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive


class PrefillTokenShard:
	def __init__(self, tp_group, num_tokens, symm_group_name):
		self.group, self.world, self.rank = tp_group, tp_group.world_size, tp_group.rank_in_group
		self.num_tokens, self.own_rows, self.symm_group = num_tokens, num_tokens // self.world, symm_group_name
		self.fused_group = symm_group_name if num_tokens >= FUSED_MIN_TOKENS else None
		self._staged = self._gathering = False

	@staticmethod
	def supports(num_tokens, world):
		return MIN_TOKENS <= num_tokens <= PrefillTokenShard.push[3] and num_tokens % world == 0

	@staticmethod
	def reserve(group_name, hidden_size, max_tokens):
		_pull_events()
		return _workspace(group_name, 2 * hidden_size * max_tokens).multicast_ptr != 0

	@property
	def shards_input(self):
		return self.num_tokens > GATHER_MAX_TOKENS

	def own(self, full):
		lo = self.rank * self.own_rows
		return full[lo : lo + self.own_rows]

	def embed_own(self, ids, embed):
		idx, width = embed.shard_indices, embed.weight.shape[1]
		if (idx.added_vocab_end_index != idx.added_vocab_start_index or embed.weight.dtype != torch.bfloat16
				or embed.output_dtype not in (None, torch.bfloat16) or embed.tp_size != self.world):
			return self.own(embed(ids))
		handle = _workspace(self.symm_group, 2 * self.own_rows * width)
		rows = handle.get_buffer(self.rank, (self.own_rows, width), torch.bfloat16, 0).zero_()
		handle.barrier(channel=0)
		_push_embed[(self.num_tokens,)](
			ids, embed.weight, handle.buffer_ptrs_dev, idx.org_vocab_start_index, idx.org_vocab_end_index, self.own_rows, H=width, num_warps=8)
		handle.barrier(channel=0)
		return rows

	def all_gather(self, own):
		own = own.contiguous()
		out = own.new_empty((self.num_tokens, *own.shape[1:]))
		self.group.all_gather_into_tensor(out, own)
		return out

	def gather_rows(self, own, rows):
		if rows.shape[0] == 0:
			return own.new_empty((0, *own.shape[1:]))
		mine = own.index_select(0, rows % self.own_rows)
		every = mine.new_empty((self.world * rows.shape[0], *mine.shape[1:]))
		self.group.all_gather_into_tensor(every, mine)
		return every.view(self.world, *mine.shape)[rows // self.own_rows, torch.arange(rows.shape[0], device=rows.device)]

	def gather(self, own, pooled=False):
		own = own.contiguous()
		if pooled:
			self.pending = own
			return self.push[0][: own.numel() * self.world].view(self.num_tokens, -1)
		handle = _workspace(self.symm_group, own.nbytes * self.world)
		out = handle.get_buffer(self.rank, (self.num_tokens, *own.shape[1:]), own.dtype, 0)
		if self._multicasts(own):
			self._multicast_own(handle, own)
			handle.barrier(channel=0)
		else:
			torch.ops.symm_mem.multimem_all_gather_out(own, self.symm_group, out)
		return out

	def _multicasts(self, own):
		return own.dim() == 2 and own.dtype == torch.bfloat16 and own.is_contiguous() and own.data_ptr() % 16 == 0 and own.shape[1] % 8 == 0

	def _multicast_own(self, handle, own, programs=0):
		n_chunks = own.numel() // 8
		nt = _MULTICAST_PROGRAM_THREADS if programs else _MULTICAST_THREADS
		_multicast_rows[(programs or -(-n_chunks // nt),)](
			own, handle.multicast_ptr, self.rank * self.own_rows, n_chunks, H=own.shape[1], NT=nt, num_warps=nt // 32)

	def gathers_in_halves(self, own):
		return self.num_tokens >= HALVES_MIN_TOKENS and self.world % 2 == 0 and self._multicasts(own)

	def gather_linear_halves(self, own, weight):
		handle = _workspace(self.symm_group, own.nbytes * self.world)
		x = handle.get_buffer(self.rank, (self.num_tokens, own.shape[1]), own.dtype, 0)
		out = own.new_empty((self.num_tokens, weight.shape[0]))
		half, lower = self.num_tokens // 2, self.rank < self.world // 2
		main, side = torch.accelerator.current_stream(), _side_stream()
		arrived = _pull_events()[0]
		if lower:
			self._multicast_own(handle, own)
		handle.barrier(channel=0)
		side.wait_stream(main)
		mm_out(x[:half], weight, out[:half], _sm_count() - HALVES_STORE_PROGRAMS)
		with side:
			if not lower:
				self._multicast_own(handle, own, HALVES_STORE_PROGRAMS)
			handle.barrier(channel=1)
			arrived.record(side)
		main.wait_event(arrived)
		torch.mm(x[half:], weight.t(), out=out[half:])
		return out

	def moe_out(self, width):
		return self.push[1].get_buffer(self.rank, (self.num_tokens, width), torch.bfloat16)

	def moe_reduce_scatter(self, output, topk_ids, per_rank, runs):
		out = self.moe_out(output.shape[1])
		if output.data_ptr() != out.data_ptr():
			out.copy_(output)
		hdl, rows = self.push[1], self.own_rows
		hdl.barrier()
		parts = tuple(hdl.get_buffer(i, (out.numel(),), out.dtype) for i in range(self.world))
		own = out.new_empty((rows, out.shape[1]))
		_sum_rows[(rows,)](parts, topk_ids if runs is None else runs, own, rows, self.rank, per_rank, H=out.shape[1], K=topk_ids.shape[1], W=self.world,
						   RUNS=runs is not None, num_warps=32)
		return own

	def gather_slot(self, width):
		return _workspace(self.fused_group, 2 * self.own_rows * width).get_buffer(self.rank, (self.own_rows, width), torch.bfloat16, 0)

	def gather_matmul(self, own, weight):
		handle = _workspace(self.fused_group, own.nbytes)
		if own.data_ptr() != handle.buffer_ptrs[self.rank]:
			_, (out,) = _fused_all_gather_matmul_impl(
				lambda a, _, out: mm_out(a, weight, out), own.contiguous(), [weight.t()], None, [{}], [own.dtype], 0, self.fused_group, False)
			return out
		world, rank, rows = self.world, self.rank, self.own_rows
		out, peers = flood_alloc([(self.num_tokens, weight.shape[0]), (world - 1, *own.shape)], own.dtype, own.device, user="DP flood attention", group="attn")
		main, side = torch.accelerator.current_stream(), _side_stream()
		pulled = _pull_events()
		handle.barrier(channel=0)
		side.wait_stream(main)
		mm_out(own, weight, out[rank * rows : (rank + 1) * rows])
		for step in range(1, world):
			src = (rank + step) % world
			with side:
				peers[step - 1].copy_(handle.get_buffer(src, own.shape, own.dtype, 0))
				pulled[step % 2].record(side)
			main.wait_event(pulled[step % 2])
			mm_out(peers[step - 1], weight, out[src * rows : (src + 1) * rows])
		return out

	def matmul_reduce_scatter(self, x, weight):
		x, b = x.contiguous(), weight.t()
		world, rank, rows = self.world, self.rank, self.own_rows
		shape = (world, rows, b.shape[1])
		handle = _workspace(self.symm_group, x.element_size() * world * rows * b.shape[1])
		main, side = torch.accelerator.current_stream(), _side_stream()
		handle.barrier(channel=0)
		side.wait_stream(main)
		for step in range(1, world):
			dst = (rank + step) % world
			with main if step % 2 == 0 else side:
				out = handle.get_buffer(dst, shape, x.dtype, 0)[rank]
				mm_out(x[dst * rows : (dst + 1) * rows], weight, out)
		partials = handle.get_buffer(rank, shape, x.dtype, 0)
		mm_out(x[rank * rows : (rank + 1) * rows], weight, partials[rank])
		main.wait_stream(side)
		handle.barrier(channel=0)
		return reduce_partials(partials, dim=0, reduce_op="sum", output_dtype=x.dtype, group_size=world)

	push = (None, None, 0, 0)

	@staticmethod
	def bind_push(pooler, width, top_k, per_rank):
		nbytes = pooler.max_tokens * (2 * width + 8 * top_k)
		buf, hdl = pooler.borrow_buffer("token-sharded prefill", nbytes)
		PrefillTokenShard.push = (buf.view(torch.bfloat16), hdl, per_rank, pooler.max_tokens)

	oproj = None

	@staticmethod
	def bind_oproj(world, linears, max_tokens):
		out, cols = linears[0].weight.shape
		rows = max_tokens // world
		x_off = rows * out
		w_off = x_off + rows * world * cols
		if (any(lin.weight.dtype != torch.bfloat16 or lin.weight.shape != (out, cols) for lin in linears)
				or rows * (out - cols) <= out * cols or w_off + out * world * cols > out * max_tokens):
			return
		_gather_stream()
		PrefillTokenShard.oproj = (tuple(linears), out, cols, x_off, w_off)

	@property
	def oproj_from_weights(self):
		if self.oproj is None:
			return False
		out, cols = self.oproj[1:3]
		return self.own_rows * (out - cols) > out * cols

	def _ws(self):
		return _workspace(self.symm_group, 0)

	def _oproj_stage(self, layer):
		linears, out, cols, _, w_off = self.oproj
		if layer < len(linears):
			ws = self._ws()
			_push_cols[((out + 7) // 8,)](linears[layer].weight, ws.buffer_ptrs_dev + 8 * self.rank, out, w_off + self.rank * cols, self.world * cols, C=cols, W=1)
			self._staged = True

	def _oproj_gather(self):
		_, out, cols, _, w_off = self.oproj
		world, width, ptrs, side = self.world, 2 * cols, self._ws().buffer_ptrs, _gather_stream()
		side.wait_stream(torch.cuda.current_stream())
		for step in range(1, world):
			src = (self.rank + step) % world
			off = 2 * w_off + src * width
			_memcpy2d(ptrs[self.rank] + off, ptrs[src] + off, world * width, width, out, side)
		self._gathering = True

	def oproj_begin(self):
		self._oproj_stage(0)
		self._staged = False
		self._ws().barrier(channel=0)
		self._oproj_gather()

	def oproj_send(self, norm_gate, x, gate):
		ptrs, world, _, off, ld = self.oproj_slots()
		return None if norm_gate.forward_scatter(x, gate, (ptrs, world, off, ld)) else norm_gate(x, gate)

	def oproj_slots(self):
		cols, x_off = self.oproj[2:4]
		return self._ws().buffer_ptrs_dev, self.world, self.own_rows, x_off + self.rank * cols, self.world * cols

	def oproj_fill(self, norm_gate, x, gate, n):
		cols, x_off = self.oproj[2:4]
		if x is not None:
			x = torch.cat((x, x.new_zeros(self.num_tokens - n, cols))) if n < self.num_tokens else x
			if (x := self.oproj_send(norm_gate, x, gate)) is not None:
				self._oproj_push(x)
			return
		ws, rows = self._ws(), self.own_rows
		for owner in range(n // rows, self.world):
			ws.get_buffer(owner, (rows, self.world * cols), torch.bfloat16, x_off)[max(n - owner * rows, 0) :, self.rank * cols : (self.rank + 1) * cols].zero_()

	def _oproj_push(self, x):
		ptrs, world, rows, off, ld = self.oproj_slots()
		_push_cols[(world * ((rows + 7) // 8),)](x.contiguous(), ptrs, rows, off, ld, C=self.oproj[2], W=world)

	def oproj_exchange(self, x, layer, stage_next=True):
		_, out, cols, x_off, w_off = self.oproj
		ws = self._ws()
		if self._gathering:
			main, side = torch.cuda.current_stream(), _gather_stream()
			if _capturing(side) or not _capturing(main):
				main.wait_stream(side)
			self._gathering = False
		if x is not None:
			self._oproj_push(x)
		ws.barrier(channel=0)
		rows_in = ws.get_buffer(self.rank, (self.own_rows, self.world * cols), torch.bfloat16, x_off)
		y = linear(rows_in, ws.get_buffer(self.rank, (out, self.world * cols), torch.bfloat16, w_off))
		if stage_next:
			self._oproj_stage(layer + 1)
		return y

	def oproj_flush(self):
		if self._staged:
			self._staged = False
			self._ws().barrier(channel=0)
			self._oproj_gather()

	def all_gather_routing(self, weights, ids):
		buf, hdl, per_rank, _ = self.push
		own, t, k, self.pending = self.pending, self.num_tokens, ids.shape[1], None
		gather, self._staged = self._staged, False
		_push_rows[(self.own_rows,)](own, weights, ids, hdl.buffer_ptrs_dev, self.rank * self.own_rows, t, own.shape[1], k, self.world, per_rank)
		hdl.barrier()
		if gather:
			self._oproj_gather()
		meta = buf[t * own.shape[1] :][: 4 * t * k]
		return meta.view(torch.float32)[: t * k].view(t, k), meta.view(torch.int32)[t * k :].view(t, k)


@jit(do_not_specialize=["lo", "hi", "rows"])
def _push_embed(ids, table, ptrs, lo, hi, rows, H: tl.constexpr):
	t, h = tl.program_id(0), tl.arange(0, H)
	i = tl.load(ids + t)
	if (i >= lo) & (i < hi):
		dst = tl.load(ptrs.to(tl.pointer_type(tl.int64)) + t // rows).to(tl.pointer_type(tl.bfloat16))
		tl.store(dst + (t % rows) * H + h, tl.load(table + (i - lo).to(tl.int64) * H + h) + 0.0)


@jit(do_not_specialize=["row0", "t"])
def _push_rows(x, w, ids, ptrs, row0, t, H: tl.constexpr, K: tl.constexpr, W: tl.constexpr, E: tl.constexpr):
	r, h, k = tl.program_id(0), tl.arange(0, H), tl.arange(0, K)
	v, wv, iv = tl.load(x + r * H + h), tl.load(w + r * K + k), tl.load(ids + r * K + k)
	row = row0 + r
	for j in tl.static_range(W):
		d = (r + j) % W
		base = tl.load(ptrs.to(tl.pointer_type(tl.int64)) + d)
		tl.store((base + t * 2 * H).to(tl.pointer_type(tl.float32)) + row * K + k, wv)
		tl.store((base + t * (2 * H + 4 * K)).to(tl.pointer_type(tl.int32)) + row * K + k, iv)
		if tl.max((iv // E == d).to(tl.int32), 0) > 0:
			tl.store(base.to(tl.pointer_type(tl.bfloat16)) + row * H + h, v)


@jit(do_not_specialize=["rows"])
def _push_cols(x, ptrs, rows, off, ld, C: tl.constexpr, W: tl.constexpr):
	pid = tl.program_id(0)
	d, r = pid % W, (pid // W) * 8 + tl.arange(0, 8)
	c, m = tl.arange(0, C), (r < rows)[:, None]
	v = tl.load(x + (d * rows + r).to(tl.int64)[:, None] * C + c[None, :], mask=m)
	base = tl.load(ptrs.to(tl.pointer_type(tl.int64)) + d)
	dst = tl.multiple_of(base, 16).to(tl.pointer_type(tl.bfloat16)) + off
	tl.store(dst + r.to(tl.int64)[:, None] * ld + c[None, :], v, mask=m)


PUSH_MAX_TOKENS = 256


class MuseSparkProjectionShard:
	def __init__(self, tp_group, *, hidden_sizes, max_tokens):
		self._comm = comm = tp_group.ca_comm
		self.world_size, self.rank, self.max_tokens = comm.world_size, comm.rank, max_tokens
		if self.rank != tp_group.rank_in_group:
			raise RuntimeError("custom AR rank must match the TP rank")
		widest = max(hidden_sizes)
		state = create_state(group=tp_group.device_group, rank_in_group=tp_group.rank_in_group, max_tokens=max_tokens, hidden_size=widest)
		if int(state.symm_mem_hdl.multicast_ptr) == 0:
			raise RuntimeError("multimem gather needs a multicast mapping")
		self._mm_states = {}
		for n in set(hidden_sizes):
			rows = max_tokens * widest // n
			self._mm_states[n] = dataclasses.replace(state, max_token_num=rows, hidden_dim=n, comm_buff=state.comm_buff.view(-1)[: rows * n].view(rows, n))

	@classmethod
	def maybe_create(cls, tp_group, *, hidden_sizes, max_tokens):
		from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2

		comm = tp_group.ca_comm
		if (not isinstance(comm, CustomAllReduceV2) or comm.disabled or not comm.has_multicast or comm.config.num_push_blocks < 2
				or comm.max_push_size * comm.world_size < PUSH_MAX_TOKENS * max(hidden_sizes) * 2 or any(n % (comm.world_size * 8) for n in hidden_sizes)):
			logger.info("Muse Spark sharded pooler/unpooler unavailable")
			return None
		try:
			shard = cls(tp_group, hidden_sizes=hidden_sizes, max_tokens=max_tokens)
		except Exception as e:
			logger.warning("Muse Spark sharded pooler/unpooler disabled: %s", e)
			shard = None
		ok = torch.tensor([int(shard is not None)], device="cpu")
		torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group)
		return shard if int(ok.item()) else None

	def borrow_buffer(self, user, nbytes):
		st = self._mm_states[max(self._mm_states)]
		buf = st.comm_buff.view(-1).view(torch.uint8)
		if nbytes > buf.numel() or buf.data_ptr() != st.symm_mem_hdl.buffer_ptrs[self.rank]:
			raise ValueError(f"{user}: no {nbytes} bytes at the start of the projection gather buffer")
		return buf[:nbytes], st.symm_mem_hdl

	def supports(self, x, weight):
		return 0 < x.shape[0] <= self.max_tokens and x.dim() == 2 and x.dtype == weight.dtype == torch.bfloat16 and weight.is_contiguous()

	def linear(self, x, weight):
		n, local = weight.shape[0], self._local_columns(x, weight)
		if x.shape[0] > PUSH_MAX_TOKENS:
			return all_gather_inner(self._mm_states[n], local.contiguous(), tp_hidden_dim=n, safe=False)
		return all_gather_wide(self._comm, local, x.new_empty(x.shape[0], n))

	def linear_rmsnorm(self, x, weight, norm_weight, eps, defer):
		if x.shape[0] > PUSH_MAX_TOKENS or norm_weight.dtype != torch.bfloat16 or not norm_weight.is_contiguous():
			return None
		local = self._local_columns(x, weight)
		out = x.new_empty(x.shape[0], weight.shape[0])
		gather = functools.partial(all_gather_rmsnorm, self._comm, local, norm_weight, out, eps)
		if not defer:
			return gather()
		gather(split=1)
		return functools.partial(gather, split=2)

	def _local_columns(self, x, weight):
		n_local = weight.shape[0] // self.world_size
		return bf16_gemm_dispatch(x, weight[self.rank * n_local : (self.rank + 1) * n_local], None)
