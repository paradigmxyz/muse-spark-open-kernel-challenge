from typing import List
import torch
from cuda.bindings import driver as _drv
from sglang.srt.utils.common import temp_set_env


class SymmBuffersRefused(RuntimeError):
	pass


def _agree(cpu_group, err):
	from sglang.srt.distributed.parallel_state import all_ranks_ok

	if not all_ranks_ok(cpu_group, err is None):
		raise SymmBuffersRefused(str(err or "refused on another rank")) from err


class SpGatheredOProj:
	def __init__(self, *, weights, group, cpu_group, max_tokens):
		with temp_set_env(TORCH_SYMM_MEM_DISABLE_MULTICAST="1"):
			import torch.distributed._symmetric_memory as symm_mem

			self.tp, self.rank = group.size(), group.rank()
			self.hidden, self.local_in = hidden, local_in = weights[0].shape
			dev, dt = weights[0].device, weights[0].dtype
			self.max_rows = -(-max_tokens // self.tp) * self.tp
			self.num_layers = len(weights)
			err = None
			try:
				self.wstack = symm_mem.empty((len(weights), hidden, local_in), dtype=dt, device=dev)
				self.att = symm_mem.empty((2, self.max_rows, local_in), dtype=dt, device=dev)
			except Exception as e:  # noqa: BLE001  reported below, on every rank
				err = e
			_agree(cpu_group, err)
			try:
				self._wh = symm_mem.rendezvous(self.wstack, group.group_name)
				self._ah = symm_mem.rendezvous(self.att, group.group_name)
				slot_bytes = self.max_rows * local_in * self.att.element_size()
				self._push_dst = torch.tensor(
					[[ptr + slot * slot_bytes for ptr in self._ah.buffer_ptrs] for slot in range(2)], dtype=torch.int64, device=self.att.device
				)
			except Exception as e:  # noqa: BLE001
				err = e
			_agree(cpu_group, err)
			for i, w in enumerate(weights):
				self.wstack[i].copy_(w)
				w.data = self.wstack[i]
			self.gw = torch.empty((2, hidden, self.tp, local_in), dtype=dt, device=dev)
			self._w_ptrs = list(self._wh.buffer_ptrs)
			self._streams = [torch.cuda.Stream(device=dev) for _ in range(max(1, self.tp - 1))]
			self._wstream = torch.cuda.Stream(device=dev)
			self._w_events: List[List[torch.cuda.Event]] = [[], []]
			self._ev = [[torch.cuda.Event() for _ in range(self.tp + 1)] for _ in range(2)]
			self._w_layer = [-1, -1]
			self._pending = None
			torch.cuda.synchronize(dev)
			self._ah.barrier(channel=0)
			torch.cuda.synchronize(dev)
			torch.cuda.empty_cache()

	def prefetch(self, layer, one_stream=False, own_last=False):
		if self._pending == layer:
			self._pending = None
		b = layer & 1
		if self._w_layer[b] == layer:
			return
		row = self.local_in * self.wstack.element_size()
		base = self.gw[b].data_ptr()
		start, *ev = self._ev[b]
		start.record()
		streams = [self._wstream] if one_stream else self._streams
		for s in streams:
			s.wait_event(start)
		for i, p in enumerate((self.rank + step) % self.tp for step in range(own_last, self.tp + own_last)):
			m = _drv.CUDA_MEMCPY2D()
			m.srcMemoryType = m.dstMemoryType = _drv.CUmemorytype.CU_MEMORYTYPE_DEVICE
			m.dstDevice, m.dstPitch, m.srcDevice = base + p * row, self.tp * row, self._w_ptrs[p] + layer * self.hidden * row
			m.srcPitch = m.WidthInBytes = row
			m.Height = self.hidden
			_drv.cuMemcpy2DAsync(m, _drv.CUstream(streams[i % len(streams)].cuda_stream))
		for e, s in zip(ev, streams):
			e.record(s)
		self._w_events[b] = ev[: len(streams)]
		self._w_layer[b] = layer

	def issue_pending(self, own_last=False):
		if self._pending is not None:
			self.prefetch(self._pending, one_stream=True, own_last=own_last)

	def skip(self, layer):
		for e in self._w_events[layer & 1]:
			torch.cuda.current_stream().wait_event(e)
		self._ah.barrier(channel=1 + (layer & 1))

	def forward(self, *, layer, x, gate):
		from sglang.kernels.ops.layernorm.muse_spark_norm_gate_jit import _grouped_gate_view, _jit_module
		from sglang.kernels.spec import KernelBackend

		slot = layer & 1
		self.prefetch(layer)
		rows = -(-x.shape[0] // self.tp)
		padded = rows * self.tp
		op, g = gate
		if padded < 65536 and op.backend_eligible(KernelBackend.JIT, x, g):
			d = op._head_dim
			_jit_module(x.dtype, d).rms_norm_gate(
				x.view(-1, d),
				_grouped_gate_view(x, g, d),
				op._effective_weight,
				x.view(-1, d),
				x.shape[1] // d,
				float(op._eps),
				True,
				-1,
				self._push_dst[slot],
				self.rank,
			)
		else:
			y = torch.nn.functional.pad(op(x, g), (0, 0, 0, padded - x.shape[0]))
			for p in range(self.tp):
				peer = self._ah.get_buffer(p, self.att.shape, self.att.dtype)[slot, :padded].view(rows, self.tp, -1)
				peer[:, self.rank] = y[p * rows : (p + 1) * rows]
		self._ah.barrier(channel=1 + slot)
		cur = torch.cuda.current_stream()
		for e in self._w_events[slot]:
			cur.wait_event(e)
		self._w_layer[slot] = -1
		out = torch.mm(self.att[slot, :padded].view(rows, self.tp * self.local_in), self.gw[slot].view(self.hidden, -1).t())
		if layer + 1 < self.num_layers:
			self._pending = layer + 1
		return out
