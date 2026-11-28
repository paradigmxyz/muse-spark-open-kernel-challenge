from __future__ import annotations
import itertools
from typing import Optional, Sequence
import torch
from sglang.kernels.jit.utils import cache_once, empty_sentinel, load_jit
from sglang.kernels.ops.moe.nvfp4_moe_sm90 import BorrowedExperts, _MAX_BORROWED as _DVKX_MAX_BORROWED
_MAX_BORROWED = 2
_MOVE_COST_ROUTES = 128
_MIN_ROUTES_PER_RANK = 512
_MIN_BLOCK_N = 64
_FINE_MIN_ROUTES_PER_EXPERT = 256
_layer_index = itertools.count()
_CHUNKS = 64
_MAX_PIECES = 64
@cache_once
def _jit_module():
	return load_jit(
		"ep_balance",
		cuda_files=["moe/ep_balance.cuh"],
		cuda_wrappers=[("plan", "ep_balance_plan"), ("timestamp", "ep_balance_timestamp")],
	)
class RankSpeedFeedback:
	def __init__(self, group, device):
		import torch.distributed._symmetric_memory as symm_mem
		num_ranks = group.size()
		self.stamps = symm_mem.empty(4, dtype=torch.int64, device=device)
		self.stamps.zero_()
		self._handle = symm_mem.rendezvous(self.stamps, group.group_name)
		self.peer_stamps = torch.tensor([int(p) for p in self._handle.buffer_ptrs], dtype=torch.int64, device=device)
		self.last_load = torch.zeros(2 * num_ranks, dtype=torch.int64, device=device)
		self.time_per_load = torch.zeros(num_ranks, dtype=torch.float32, device=device)
@cache_once
def _speed_feedback(group, device):
	from sglang.srt.runtime_context import get_exec
	return None if get_exec().deterministic.enable_deterministic_inference else RankSpeedFeedback(group, device)
def ep_balance_supported():
	from sglang.srt.runtime_context import get_parallel
	if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
		return False
	return get_parallel().nnodes == 1 and torch.distributed.is_available()
@cache_once
def _borrowed_buffers(device, shapes, dtypes):
	return tuple(torch.empty((_MAX_BORROWED, *shape), dtype=dtype, device=device) for shape, dtype in zip(shapes, dtypes))
class ExpertPeerWeights:
	def __init__(self, *, tensors, global_scales, group):
		import torch.distributed._symmetric_memory as symm_mem
		device = tensors[0].device
		offsets, total = [], 0
		for t in tensors:
			offsets.append(total)
			total += (t.numel() * t.element_size() + 1023) // 1024 * 1024
		buffer = symm_mem.empty(total, dtype=torch.uint8, device=device)
		self.tensors = []
		for t, off in zip(tensors, offsets):
			view = buffer[off : off + t.numel() * t.element_size()].view(t.dtype).view(t.shape)
			view.copy_(t)
			self.tensors.append(view)
		handle = symm_mem.rendezvous(buffer, group.group_name)
		bases = [int(p) for p in handle.buffer_ptrs]
		self.num_ranks = group.size()
		self.rank = group.rank()
		self.rank_base = torch.tensor([[base + off for base in bases] for off in offsets], dtype=torch.int64, device=device)
		self.expert_bytes = tuple(t[0].numel() * t.element_size() for t in tensors)
		w13 = self.expert_bytes[0]
		assert self.expert_bytes == (w13, w13 // 8, w13 // 2, w13 // 16) and w13 % 128 == 0, self.expert_bytes
		self.num_local = tensors[0].shape[0]
		gathered = []
		for scale in global_scales:
			full = scale.new_empty((self.num_ranks * scale.shape[0],))
			torch.distributed.all_gather_into_tensor(full, scale.contiguous(), group=group)
			gathered.append(full)
		self.global_scales = torch.stack(gathered)
		self.workspace = torch.empty((_CHUNKS + 1) * self.num_ranks * self.num_local + 1 + 5 * _MAX_PIECES, dtype=torch.int32, device=device)
		self._borrowed_buffers = _borrowed_buffers(device, tuple(tuple(t.shape[1:]) for t in tensors), tuple(t.dtype for t in tensors))
		self.use_replicas(None)
		self._pull_done = torch.zeros(3, dtype=torch.int32, device=device)
		_jit_module()
		self._feedback = _speed_feedback(group, device)
		self._layer = next(_layer_index)
		self._timed = False
		self._buffer = buffer
		self._handle = handle
	def use_replicas(self, replicas):
		self.replicas = replicas
		slots = _MAX_BORROWED + (0 if replicas is None else min(replicas.replicas, _DVKX_MAX_BORROWED - _MAX_BORROWED))
		self._pull = torch.cat([torch.zeros((4, slots), dtype=torch.int64), torch.tensor([[b[s].data_ptr() for s in range(_MAX_BORROWED)] + [0] * (slots - _MAX_BORROWED) for b in self._borrowed_buffers], dtype=torch.int64)]).to(self.rank_base.device)
	def stamp(self, *, end):
		if self._timed:
			_jit_module().timestamp(self._feedback.stamps, 2 * (self._layer % 2) + int(end))
	def balance(self, topk_ids, *, block_n, owners, pulls=True):
		if topk_ids.numel() < _MIN_ROUTES_PER_RANK * self.num_ranks or block_n < _MIN_BLOCK_N:
			return None
		fine = owners and topk_ids.numel() / (self.num_ranks * self.num_local) >= _FINE_MIN_ROUTES_PER_EXPERT
		self._timed = fine and self._feedback is not None
		device = topk_ids.device
		slots = self._pull.shape[1]
		local_ids = torch.empty(topk_ids.shape, dtype=torch.int32, device=device)
		borrowed_scale = torch.empty((2, slots), dtype=torch.bfloat16, device=device)
		borrowed_owner = torch.empty((slots,), dtype=torch.int32, device=device)
		feedback = self._feedback if fine else None
		_jit_module().plan(
			topk_ids.to(torch.int32).contiguous(), self.rank, self.num_ranks, block_n, _MOVE_COST_ROUTES if pulls else 1 << 30, self.rank_base, *self.expert_bytes, self.global_scales, self.workspace, local_ids, self._pull, borrowed_scale, borrowed_owner, *((feedback.peer_stamps, feedback.last_load, feedback.time_per_load) if feedback is not None else [empty_sentinel(device, torch.int64)] * 3),
			self._layer, fine, *([empty_sentinel(device, torch.int64)] * 3 if self.replicas is None else (self.replicas.state, self.replicas.tables, self.replicas.gs)), slots - _MAX_BORROWED
		)
		self._pull_done.zero_()
		codes13, scales13, codes2, scales2 = self._pull[4:]
		return local_ids, BorrowedExperts(codes13, scales13, borrowed_scale[0], codes2, scales2, borrowed_scale[1], owner_tags=borrowed_owner, pull=self._pull if pulls else None, pull_done=self._pull_done)
