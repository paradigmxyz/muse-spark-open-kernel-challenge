import functools
import threading
from contextlib import contextmanager
import torch


class _State:
	armed = active = False
	captures = 0
	pool = None


_lock = threading.Lock()


def _set_expandable(on):
	torch._C._accelerator_setAllocatorSettings(f"expandable_segments:{on}")


def _capture_hook(delta):
	def hook(graph):
		with _lock:
			_State.captures += delta
			if _State.active and (delta > 0 or _State.captures == 0):
				_set_expandable(delta < 0)

	return hook


def arm_eager_forward_memory(architectures):
	if _State.armed or not any(a.startswith("MuseSpark") for a in architectures or ()) or torch._C._accelerator_getAllocatorSettings():
		return
	torch.cuda.graphs.register_graph_capture_start_hook(_capture_hook(1))
	torch.cuda.graphs.register_graph_capture_end_hook(_capture_hook(-1))
	_State.armed = True
	torch.cuda.empty_cache()


@contextmanager
def eager_forward_memory(enabled=True):
	with _lock:
		entered = enabled and _State.armed and not _State.active and not _State.captures and not torch.cuda.is_current_stream_capturing()
		if entered:
			_State.active = True
			_set_expandable(True)
	if not entered:
		yield
		return
	try:
		if _State.pool is None:
			_State.pool = torch.cuda.MemPool(use_on_oom=True)
		with torch.cuda.use_mem_pool(_State.pool):
			yield
	finally:
		with _lock:
			_set_expandable(False)
			_State.active = False


def eager_forward_memory_for_prefill(run_batch):

	@functools.wraps(run_batch)
	def wrapper(self, batch, *args, **kwargs):
		with eager_forward_memory(batch.forward_mode.is_extend_or_draft_extend_or_mixed() or batch.return_logprob):
			return run_batch(self, batch, *args, **kwargs)

	return wrapper


def release_eager_forward_memory():
	with _lock:
		if not _State.active and not _State.captures:
			_State.pool = None


def eager_forward_memory_armed():
	return _State.armed
