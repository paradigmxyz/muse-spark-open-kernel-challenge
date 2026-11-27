
from __future__ import annotations

import math

import torch

from sglang.kernels.ops.moe.nvfp4_small_moe import LOCAL_EXPERTS, _big_module, finalize_routes, plan_big_routing
from sglang.srt.layers.moe.dwdp.layout import DwdpExpertLayout
from sglang.srt.layers.moe.dwdp.weight_manager import DWDPWeightManager
from sglang.srt.layers.muse_spark.muse_spark_dp_flood import flood_alloc
from sglang.srt.utils.cuda_vmm_utils import tensor_from_pointer

ADDR_FIELDS = ("w13", "w13_scale", "w2", "w2_scale", "w13_global_scale", "w2_global_scale")
DEPTH = 2
PAD = 256


def _calls(rows, ids, banks):
	n, k = ids.shape
	h, w = n // 2, rows.shape[1]
	cap = (n - h) * k
	xs, inter, outs = flood_alloc([(cap + PAD, w), (cap + PAD, w), (n * k, w)], rows.dtype, rows.device, user="DP flood experts", group="moe")
	view = lambda b, r: tensor_from_pointer(b.data_ptr(), r * w * 2, shape=(r, w), dtype=b.dtype, device_id=b.device.index)  # noqa: E731
	b = torch.where((ids >= 0) & (ids < banks * LOCAL_EXPERTS), ids // LOCAL_EXPERTS, banks)
	two = ((b.reshape(-1, 1) == torch.arange(banks + 1, device=ids.device, dtype=b.dtype)).sum(0) > cap)[b[h:].long()]
	neg = torch.full_like(ids[h:], -1)
	return [(rows, torch.cat([ids[:h], torch.where(two, neg, ids[h:])]), view(xs, n * k), view(inter, n * k), outs),
			(rows[h:], torch.where(two, ids[h:], neg), view(xs, cap), view(inter, cap), outs[h * k :])], (xs, inter)


class _BankSlots:

	def __init__(self, *, bank, steps, owners):
		self.device_id = bank.w13.device.index
		self._slot_of = {step: i % DEPTH for i, step in enumerate(steps)}
		self._owner = owners
		self._fields = [(f, (LOCAL_EXPERTS, *getattr(bank, f).shape[1:]), getattr(bank, f).dtype) for f in bank.__struct_fields__]
		self._type = type(bank)
		self._slots = None

	def ensure(self):
		if self._slots is not None:
			return
		sizes = [-(-math.prod(s) * torch.empty((), dtype=d).element_size() // 512) * 512 for _, s, d in self._fields]
		(buf,) = flood_alloc([(DEPTH * sum(sizes),)], torch.uint8, torch.device("cuda", self.device_id), user="DP flood slots", group="slots")
		self._slots, off = [], 0
		for _ in range(DEPTH):
			views = {}
			for (f, s, d), n in zip(self._fields, sizes):
				views[f] = buf[off : off + math.prod(s) * torch.empty((), dtype=d).element_size()].view(d).view(s)
				off += n
			self._slots.append(self._type(**views))

	def drop(self):
		self._slots = None

	@property
	def live(self):
		return self._slots is not None

	def buffer_index_for_layer(self, step):
		return self._slot_of[step]

	def get_remote_slices(self, step, name):
		first = self._owner[step] * LOCAL_EXPERTS
		return [(getattr(self.bank(step), name), first, first + LOCAL_EXPERTS)]

	def bank(self, step):
		return self._slots[self._slot_of[step]]

	@property
	def nbytes(self):
		return DEPTH * sum(math.prod(s) * torch.empty((), dtype=d).element_size() for _, s, d in self._fields)


class DwdpFloodExperts:

	BLOCKS, MIN_BLOCKS = 4, 4

	def __init__(self, bank_addrs, local_banks, rank, world):
		self.rank, self.world, self.local_banks = rank, world, local_banks
		layout = DwdpExpertLayout(num_routed_experts=world * LOCAL_EXPERTS, dwdp_size=world, dwdp_rank=rank)
		device_id = local_banks[0].w13.device.index
		steps, owners, views = [], {}, {}
		for layer, (bank, addrs) in enumerate(zip(local_banks, bank_addrs)):
			for j in range(1, world):
				step, owner = layer * world + j, (rank + j) % world
				steps.append(step)
				owners[step] = owner
				for name, addr in zip(ADDR_FIELDS, addrs[owner]):
					local = getattr(bank, name)[:LOCAL_EXPERTS]
					views[(owner, step, name)] = tensor_from_pointer(addr, local.nbytes, shape=local.shape, dtype=local.dtype, device_id=device_id)
		self.slots = _BankSlots(bank=local_banks[0], steps=steps, owners=owners)
		self.manager = DWDPWeightManager(weight_buffer=self.slots, peer_views=views, peer_ranges=layout.peer_ranges, moe_layer_indices=steps,
										 weight_names=list(ADDR_FIELDS), dwdp_rank=rank, dwdp_size=world)
		self._steps = steps
		self._next = len(steps)

	def borrow_groups(self, rows, width, top_k, itemsize):
		return [("moe", (2 * ((rows - rows // 2) * top_k + PAD) + rows * top_k) * width * itemsize), ("slots", self.slots.nbytes)]

	def run(self, layer, x, scores, ids, norm_weight, eps,
			next_layer=None, weight_first=True):
		if not weight_first:
			raise RuntimeError("DWDP flood experts: weight-first post norm only")
		if layer == 0:
			self.slots.ensure()
			self.manager._copy_stream.wait_stream(torch.cuda.current_stream())
			self.manager.prefetch_first_layers()
			self._next = 0
		calls, keep = _calls(x, ids, self.world)
		for j in range(self.world):
			owner, step = (self.rank + j) % self.world, layer * self.world + j
			if j:
				if self._next >= len(self._steps) or self._steps[self._next] != step:
					raise RuntimeError(f"DP flood: layer {layer} out of the prefetch order")
				self._next += 1
				self.manager.wait_prefetch(step)
			w = self.local_banks[layer] if j == 0 else self.slots.bank(step)
			for r, cids, xs, inter, outs in calls:
				_big_module().experts(r, xs, inter, outs, *(getattr(w, f) for f in w.__struct_fields__),
									  plan_big_routing(cids, local_start=owner * LOCAL_EXPERTS).work, 1)
			if j:
				self.manager.record_compute_and_prefetch_next(step)
		if next_layer is None and self._next == len(self._steps):
			self.slots.drop()
		del keep
		outs = calls[0][4]
		live = torch.where(ids < self.world * LOCAL_EXPERTS, 0, -1).to(torch.int32)
		out = outs.new_empty((ids.shape[0], outs.shape[1]))
		return finalize_routes(outs, scores.to(torch.float32).contiguous(), live, norm_weight, eps, out)
