from __future__ import annotations

import ctypes
import logging

import torch

from sglang.kernels.ops.moe.nvfp4_small_moe import BANK_FIELDS, LOCAL_EXPERTS, STAGE_ROWS, StagePlan, StageRun, stage_src
from sglang.srt.layers.muse_spark.muse_spark_expert_rebalance import _COST, _kind

logger = logging.getLogger(__name__)

COPY_ROW_US = 120.0
COPY_SM_US = 7.3
PLAN_MOVE_US = 1.0


def _stage_plan(row):
	_, _, (a_hit, a_unit, a_pad, a_route) = row
	u = a_pad + a_route
	if u <= 0:
		return None
	return StagePlan(pen=round(COPY_SM_US / u), hide=round(STAGE_ROWS * COPY_ROW_US / u), chunk=round(a_unit / u),
					 hit=round(a_hit / u), gain=max(1, round(PLAN_MOVE_US / u)))


class EpStage:
	def __init__(self, bank_addrs, rows, own_buf, own_addrs, rank):
		self.rows, self.own_buf, self.bank_addrs = rows, own_buf, bank_addrs
		self.src = [stage_src(layer, rows, own_addrs, rank) for layer in bank_addrs]
		self.plans = [_stage_plan(row) for row in _COST]

	def plan_for(self, num_tokens):
		return self.plans[_kind(num_tokens, _COST)] or self.plans[-1]

	def own_rows(self, own, width):
		return self.own_buf[: own * width].view(own, width)

	def run(self, layer, ids):
		return StageRun(ids=ids, rows=self.rows, src=self.src[layer])

	@classmethod
	def maybe_create(cls, moes, tp_group, symm_group, max_tokens, width):
		from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary, cudaIpcMemHandle_t

		group, world, rank = tp_group.cpu_group, tp_group.world_size, tp_group.rank_in_group
		banks = [getattr(getattr(m, "experts", None), "tile_bank", None) for m in moes]
		ok = world == 8 and bool(moes) and all(b is not None and b.w2_global_scale.shape[0] >= LOCAL_EXPERTS for b in banks) and max_tokens % world == 0
		handles, mine, lib = {}, [], None
		if ok:
			try:
				lib, cuda = CudaRTLibrary(), ctypes.CDLL("libcuda.so.1")
				for bank in banks:
					row = []
					for f in BANK_FIELDS:
						ptr, base, size = getattr(bank, f).data_ptr(), ctypes.c_uint64(), ctypes.c_size_t()
						if cuda.cuMemGetAddressRange_v2(ctypes.byref(base), ctypes.byref(size), ctypes.c_uint64(ptr)):
							raise RuntimeError("cuMemGetAddressRange failed")
						if base.value not in handles:
							handles[base.value] = bytes(lib.cudaIpcGetMemHandle(ctypes.c_void_p(base.value)))
						row.append((base.value, ptr - base.value))
					mine.append(row)
			except Exception as e:
				logger.warning("Muse EP staging off: the expert banks cannot be shared (%s)", e)
				ok = False
		flag = torch.tensor([int(ok)], dtype=torch.int32)
		torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group)
		if not int(flag.item()):
			return None
		every = []
		for r in range(world):
			box = [(handles, mine) if r == rank else None]
			torch.distributed.broadcast_object_list(box, src=torch.distributed.get_global_rank(group, r), group=group)
			every.append(box[0])
		opened, bank_addrs = {}, []
		for i in range(len(moes)):
			layer = []
			for r, (hs, rows) in enumerate(every):
				addrs = []
				for base, off in rows[i]:
					if r != rank and (r, base) not in opened:
						opened[(r, base)] = lib.cudaIpcOpenMemHandle(cudaIpcMemHandle_t.from_buffer_copy(hs[base])).value
					addrs.append((base if r == rank else opened[(r, base)]) + off)
				layer.append(addrs)
			bank_addrs.append(layer)
		b0 = banks[0]
		dev = b0.w13.device
		rows = type(b0)(**{f: torch.empty((STAGE_ROWS, *getattr(b0, f).shape[1:]), dtype=getattr(b0, f).dtype, device=dev) for f in b0.__struct_fields__})
		import torch.distributed._symmetric_memory as symm_mem

		own_buf = symm_mem.empty(max_tokens // world * width, dtype=torch.bfloat16, device=dev)
		handle = symm_mem.rendezvous(own_buf, symm_group)
		own_addrs = [int(a) for a in handle.buffer_ptrs]
		mb = (sum(getattr(rows, f).nbytes for f in rows.__struct_fields__) + own_buf.nbytes) / 1e6
		logger.info("Muse EP staging: %d layers, %d peer bank allocations mapped, %.1f MB", len(moes), len(opened), mb)
		return cls(bank_addrs, rows, own_buf, own_addrs, rank)
