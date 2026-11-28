from __future__ import annotations
import logging
import time
from typing import Optional
import torch
import torch.distributed as dist
from sglang.kernels.ops.moe.nvfp4_moe_sm90 import _MAX_LOCAL_EXPERTS, _PLAN_MAX_ROUTES, _dvkx_module
from sglang.srt.layers.moe.ep_balance import ExpertPeerWeights
from sglang.srt.runtime_context import get_parallel, get_schedule
logger = logging.getLogger(__name__)
ReplicaPlan = tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]
def replica_placement(popularity, *, world, replicas, previous=None):
	n_local = len(popularity[0])
	positions = []
	for o in range(world):
		top = popularity[o][:replicas]
		kept = [j if j in top else None for j in previous[o]] if previous is not None else [None] * len(top)
		newcomers = iter(j for j in top if j not in kept)
		positions.append([next(newcomers) if j is None else j for j in kept])
	holder, slot = [-1] * (world * n_local), [-1] * (world * n_local)
	count = [0] * world
	for o in range(world):
		for i, j in enumerate(positions[o]):
			h = (o + 1 + i % (world - 1)) % world
			holder[o * n_local + j], slot[o * n_local + j] = h, count[h]
			count[h] += 1
	return holder, slot, positions
class LayerReplicas:
	def __init__(self, peers, *, replicas):
		self.world, self.rank, self.n_local, self.replicas = peers.num_ranks, peers.rank, peers.num_local, replicas
		device = peers.tensors[0].device
		self._sizes = peers.expert_bytes
		offsets = [sum(self._sizes[:t]) for t in range(4)]
		blob = sum(self._sizes)
		self._handle = peers._handle
		self._peer_offsets = (peers.rank_base[:, 0] - peers.rank_base[0, 0]).tolist()
		self.copies = torch.empty((replicas, blob), dtype=torch.uint8, device=device)
		self._every_gs = peers.global_scales.view(2, self.world, self.n_local)
		self.state = torch.zeros((3, self.world * self.n_local), dtype=torch.int32, device=device)
		self.activity = self.state[2]
		copy_ptrs = [self.copies.data_ptr() + offset for offset in offsets]
		tables = [t.data_ptr() for t in peers.tensors] + list(self._sizes) + copy_ptrs + [blob] * 4
		self.tables = torch.tensor(tables, dtype=torch.int64, device=device)
		self.gs = torch.zeros(2 * (self.n_local + replicas), dtype=torch.int16, device=device)
		self.gs[: 2 * self.n_local] = self._every_gs[:, self.rank].reshape(-1).view(torch.int16)
		self._copy_gs = self.gs[2 * self.n_local :].view(2, replicas)
		self._outputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
		self._positions: Optional[list[list[int]]] = None
		self._held = [-1] * replicas
		self._place([list(range(self.n_local))] * self.world)
	def _place(self, popularity):
		holder, slot, self._positions = replica_placement(popularity, world=self.world, replicas=self.replicas, previous=self._positions)
		pulled = 0
		for e, h in enumerate(holder):
			if h != self.rank or self._held[slot[e]] == e:
				continue
			owner, j = divmod(e, self.n_local)
			for dst, offset in zip(self.copies[slot[e]].split(self._sizes), self._peer_offsets):
				dst.copy_(self._handle.get_buffer(owner, dst.shape, torch.uint8, offset + j * dst.numel()))
			self._copy_gs[:, slot[e]] = self._every_gs[:, owner, j].view(torch.int16)
			self._held[slot[e]] = e
			pulled += 1
		self.state[:2] = torch.tensor([holder, slot], dtype=torch.int32)
		return pulled
	def replace_by_activity(self, activity):
		n = self.n_local
		pulled = self._place([sorted(range(n), key=lambda j: (-activity[o * n + j], j)) for o in range(self.world)])
		self.activity.zero_()
		return pulled
	def plan(self, topk_ids):
		stream = torch.cuda.current_stream().cuda_stream
		if stream not in self._outputs:
			self._outputs[stream] = (torch.empty(_PLAN_MAX_ROUTES, dtype=torch.int32, device=topk_ids.device), torch.empty((4, _MAX_LOCAL_EXPERTS), dtype=torch.int64, device=topk_ids.device), torch.empty((2, _MAX_LOCAL_EXPERTS), dtype=torch.int16, device=topk_ids.device))
		plan, slot_ptrs, slot_gs = self._outputs[stream]
		_dvkx_module().plan(topk_ids, self.state, self.tables, self.gs, plan, slot_ptrs, slot_gs, self.rank, self.n_local)
		return plan[: topk_ids.numel()].view(topk_ids.shape), (slot_ptrs, slot_gs)
class EpReplicaRefresher:
	def __init__(self):
		self.layers: list[LayerReplicas] = []
		self._passes = 0
		self._next = 64
		self.budget: Optional[int] = None
		self.reduced = False
	def on_forward_pass_end(self):
		if not self.layers:
			return
		self._passes += 1
		if self._passes == 1:
			for layer in self.layers:
				layer.activity.zero_()
		if self._passes < self._next or torch.cuda.is_current_stream_capturing():
			return
		self._next = self._passes * 4 if self._passes < 16384 else self._passes + 16384
		torch.cuda.synchronize()
		t0 = time.perf_counter()
		counts = torch.stack([layer.activity for layer in self.layers])
		dist.broadcast(counts, group=get_parallel().moe_ep_group.device_group, group_src=0)
		pulled = sum(layer.replace_by_activity(row) for layer, row in zip(self.layers, counts.tolist()))
		torch.cuda.synchronize()
		logger.info("EP expert copies re-placed after %d forward passes: %d of %d pulled in %.1f ms", self._passes, pulled, sum(layer.replicas for layer in self.layers), (time.perf_counter() - t0) * 1e3)
ep_replica_refresher = EpReplicaRefresher()
def build_layer_replicas(peers, *, replicas):
	if replicas <= 0:
		return None
	refresher = ep_replica_refresher
	if refresher.budget is None:
		free, total = torch.cuda.mem_get_info()
		refresher.budget = max(0, free - int(total * (1 - get_schedule().mem_fraction_static))) // 2
	wanted, blob = min(replicas, peers.num_local), sum(peers.expert_bytes)
	device = peers.tensors[0].device
	affordable = torch.tensor([min(wanted, refresher.budget // blob)], dtype=torch.int32, device=device)
	ep_group = get_parallel().moe_ep_group.device_group
	dist.all_reduce(affordable, op=dist.ReduceOp.MIN, group=ep_group)
	count = int(affordable.item())
	if count < wanted and not refresher.reduced:
		refresher.reduced = True
		logger.info("EP expert copies: %d instead of %d per layer from MoE layer %d on, within half of the KV cache's memory", count, wanted, len(refresher.layers))
	if count == 0:
		return None
	refresher.budget -= count * blob
	torch.cuda.synchronize()
	dist.barrier(group=ep_group)
	layer = LayerReplicas(peers, replicas=count)
	refresher.layers.append(layer)
	return layer
