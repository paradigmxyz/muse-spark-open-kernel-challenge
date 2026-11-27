# Expandable segments for eager forwards and prefill batches only, in a pool of their own.
from __future__ import annotations
import functools
import threading
from contextlib import contextmanager
from typing import Optional
import torch
from sglang.srt.runtime_context import get_exec
_OPT_IN_ARCHITECTURE_PREFIXES = ("MuseSpark",)
def _has_cuda_driver_bindings():
	try: from cuda.bindings import driver
	except ImportError: return False
	return True
def _set_expandable(on):
	torch._C._accelerator_setAllocatorSettings(f"expandable_segments:{on}")
class _EagerForwardMemory:
	def __init__(self):
		self.armed = False
		self.pool: Optional[torch.cuda.MemPool] = None
		self.active = False
		self.captures = 0
		self.lock = threading.Lock()
	def arm(self, architectures):
		graphs = torch.cuda.graphs
		if (self.armed or not any(arch.startswith(_OPT_IN_ARCHITECTURE_PREFIXES) for arch in architectures or ()) or not torch.cuda.is_available() or not _has_cuda_driver_bindings() or torch.version.hip or get_exec().features.enable_memory_saver or torch._C._accelerator_getAllocatorSettings() or not hasattr(graphs, "register_graph_capture_start_hook")
			or not hasattr(graphs, "register_graph_capture_end_hook")): return
		graphs.register_graph_capture_start_hook(self._capture_start)
		graphs.register_graph_capture_end_hook(self._capture_end)
		self.armed = True
		torch.cuda.empty_cache()
	def _capture_start(self, graph):
		with self.lock:
			self.captures += 1
			if self.active: _set_expandable(False)
	def _capture_end(self, graph):
		with self.lock:
			self.captures -= 1
			if self.active and self.captures == 0: _set_expandable(True)
	def _enter(self):
		with self.lock:
			if not self.armed or self.active or self.captures: return False
			self.active = True
			_set_expandable(True)
			return True
	def _exit(self):
		with self.lock:
			_set_expandable(False)
			self.active = False
	@contextmanager
	def scope(self, enabled):
		if not enabled or torch.cuda.is_current_stream_capturing() or not self._enter():
			yield
			return
		try:
			if self.pool is None: self.pool = torch.cuda.MemPool(use_on_oom=True)
			with torch.cuda.use_mem_pool(self.pool): yield
		finally: self._exit()
	def release(self):
		with self.lock:
			if not self.active and not self.captures: self.pool = None
_state = _EagerForwardMemory()
def arm_eager_forward_memory(architectures):
	_state.arm(architectures)
def eager_forward_memory(enabled=True):
	return _state.scope(enabled)
def eager_forward_memory_for_prefill(run_batch):
	@functools.wraps(run_batch)
	def wrapper(self, batch, *args, **kwargs):
		prefill = _state.armed and (batch.forward_mode.is_extend_or_draft_extend_or_mixed() or batch.return_logprob)
		with _state.scope(prefill): return run_batch(self, batch, *args, **kwargs)
	return wrapper
def eager_forward_memory_armed():
	return _state.armed
def release_eager_forward_memory():
	_state.release()
