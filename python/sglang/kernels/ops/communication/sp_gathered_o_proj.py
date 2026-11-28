# Sequence-parallel o_proj with gathered weights for long Muse Spark SP prefills (NVLink, Hopper).
import functools
from typing import List
import torch
from cuda.bindings import driver as _drv
from sglang.srt.utils.common import temp_set_env
@functools.lru_cache(maxsize=1)
def _push_rows_kernel():
	import triton
	import triton.language as tl
	@triton.jit(do_not_specialize=["num_tokens", "rows", "rank"])
	def push_rows(x_ptr, dst_bases_ptr, num_tokens, rows, rank, TP: tl.constexpr, K: tl.constexpr,
				  BR: tl.constexpr, BK: tl.constexpr):
		r = tl.program_id(0) * BR + tl.arange(0, BR)
		p = (tl.program_id(1) + rank + 1) % TP
		src = p * rows + r
		dst = tl.load(dst_bases_ptr + p).to(tl.pointer_type(tl.bfloat16))
		in_rows = (r < rows)[:, None]
		for k0 in tl.static_range(0, K, BK):
			c = k0 + tl.arange(0, BK)[None, :]
			in_cols = c < K
			v = tl.load(x_ptr + src[:, None].to(tl.int64) * K + c, mask=in_rows & in_cols & (src < num_tokens)[:, None],
						other=0.0)
			tl.store(dst + (r[:, None].to(tl.int64) * TP + rank) * K + c, v, mask=in_rows & in_cols)
	return push_rows
def _copy_2d(*, dst, dst_pitch, src, src_pitch, width, height):
	m = _drv.CUDA_MEMCPY2D()
	m.srcMemoryType = m.dstMemoryType = _drv.CUmemorytype.CU_MEMORYTYPE_DEVICE
	m.srcDevice = src
	m.srcPitch = src_pitch
	m.dstDevice = dst
	m.dstPitch = dst_pitch
	m.WidthInBytes = width
	m.Height = height
	return m
class SymmBuffersRefused(RuntimeError):
	pass
def _agree(cpu_group, err):
	ok = torch.tensor([err is None], dtype=torch.int32)
	torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN, group=cpu_group)
	if err is not None: raise SymmBuffersRefused(str(err)) from err
	if not ok.item(): raise SymmBuffersRefused("refused on another rank")
class SpGatheredOProj:
	def __init__(self, *, weights, group, cpu_group, max_tokens):
		with temp_set_env(TORCH_SYMM_MEM_DISABLE_MULTICAST="1"):
			self._init_buffers(weights=weights, group=group, cpu_group=cpu_group, max_tokens=max_tokens)
	def _init_buffers(self, *, weights, group, cpu_group, max_tokens):
		import torch.distributed._symmetric_memory as symm_mem
		self.tp = group.size()
		self.rank = group.rank()
		hidden, local_in = weights[0].shape
		self.hidden, self.local_in = hidden, local_in
		dev, dt = weights[0].device, weights[0].dtype
		self.max_rows = -(-max_tokens // self.tp) * self.tp
		self.num_layers = len(weights)
		err = None
		try:
			self.wstack = symm_mem.empty((len(weights), hidden, local_in), dtype=dt, device=dev)
			self.att = symm_mem.empty((2, self.max_rows, local_in), dtype=dt, device=dev)
		except Exception as e: err = e
		_agree(cpu_group, err)
		try:
			self._wh = symm_mem.rendezvous(self.wstack, group.group_name)
			self._ah = symm_mem.rendezvous(self.att, group.group_name)
			self._build_push()
		except Exception as e: err = e
		_agree(cpu_group, err)
		for i, w in enumerate(weights):
			self.wstack[i].copy_(w)
			w.data = self.wstack[i]
		self.gw = torch.empty((2, hidden, self.tp, local_in), dtype=dt, device=dev)
		self._w_ptrs = list(self._wh.buffer_ptrs)
		self._streams = [torch.cuda.Stream(device=dev) for _ in range(max(1, self.tp - 1))]
		self._wstream = torch.cuda.Stream(device=dev)
		self._w_events: List[List[torch.cuda.Event]] = [[], []]
		self._w_layer = [-1, -1]
		self._pending = None
		torch.cuda.synchronize(dev)
		self._ah.barrier(channel=0)
		torch.cuda.synchronize(dev)
		torch.cuda.empty_cache()
	def _issue(self, copies, streams=None):
		start = torch.cuda.Event()
		start.record()
		streams = streams or self._streams
		events = []
		for i, m in enumerate(copies):
			s = streams[i % len(streams)]
			s.wait_event(start)
			err = _drv.cuMemcpy2DAsync(m, _drv.CUstream(s.cuda_stream))[0]
			if err != _drv.CUresult.CUDA_SUCCESS: raise RuntimeError(f"CUDA driver call failed: {err}")
			e = torch.cuda.Event()
			e.record(s)
			events.append(e)
		return events
	def prefetch(self, layer, one_stream=False, own_last=False):
		if self._pending == layer: self._pending = None
		b = layer & 1
		if self._w_layer[b] == layer: return
		row = self.local_in * self.wstack.element_size()
		base = self.gw[b].data_ptr()
		copies = [_copy_2d(dst=base + p * row, dst_pitch=self.tp * row, src=self._w_ptrs[p] + layer * self.hidden * row, src_pitch=row, width=row, height=self.hidden) for p in ((self.rank + step) % self.tp for step in (range(1, self.tp + 1) if own_last else range(self.tp)))]
		self._w_events[b] = self._issue(copies, [self._wstream] if one_stream else None)
		self._w_layer[b] = layer
	def issue_pending(self, own_last=False):
		if self._pending is None: return
		self.prefetch(self._pending, one_stream=True, own_last=own_last)
	def skip(self, layer):
		cur = torch.cuda.current_stream()
		for e in self._w_events[layer & 1]: cur.wait_event(e)
		self._ah.barrier(channel=1 + (layer & 1), timeout_ms=10_000)
	def _build_push(self):
		slot_bytes = self.max_rows * self.local_in * self.att.element_size()
		self._push_dst = torch.tensor([[ptr + slot * slot_bytes for ptr in self._ah.buffer_ptrs] for slot in range(2)], dtype=torch.int64, device=self.att.device)
		self._store_rows(self._push_dst[0, self.rank].repeat(self.tp), self.att[0, :0], 1)
	def _store_rows(self, dst, x, rows):
		x = x.contiguous()
		_push_rows_kernel()[(-(-rows // 16), self.tp)](x, dst, x.shape[0], rows, self.rank, TP=self.tp, K=self.local_in, BR=16, BK=256, num_warps=4)
	def _push_rows(self, slot, x, rows):
		self._store_rows(self._push_dst[slot], x, rows)
		self._ah.barrier(channel=1 + slot, timeout_ms=10_000)
	def forward(self, *, layer: int, x: torch.Tensor, fetch_mode: int = 0) -> torch.Tensor:
		slot = layer & 1
		self.prefetch(layer)
		num_tokens = x.shape[0]
		rows = -(-num_tokens // self.tp)
		padded = rows * self.tp
		self._push_rows(slot, x, rows)
		a = self.att[slot, :padded]
		cur = torch.cuda.current_stream()
		for e in self._w_events[slot]: cur.wait_event(e)
		self._w_layer[slot] = -1
		out = torch.mm(a.view(rows, self.tp * self.local_in), self.gw[slot].view(self.hidden, -1).t())
		if layer + 1 < self.num_layers:
			if fetch_mode == 1: self._pending = layer + 1
			else: self.prefetch(layer + 1)
		return out
