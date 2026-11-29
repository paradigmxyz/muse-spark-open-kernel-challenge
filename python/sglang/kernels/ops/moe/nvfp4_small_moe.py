from __future__ import annotations


import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit

LOCAL_EXPERTS = 32
TOP_K = 8
COUNTERS = 160
BIG_MIN_TOKENS = 80
_PLAN_ROUTES = 4096
_PLAN_COUNTS = 512
STAGE_ROWS = 2
MAX_MOVES = 8 * STAGE_ROWS
BANK_FIELDS = ("w13", "w13_scale", "w2", "w2_scale", "w13_global_scale", "w2_global_scale")


@cache_once
def _module():
	return load_jit(
		"muse_nvfp4_small_moe", cuda_files=["gemm/nvfp4_small_moe/nvfp4_small_moe.cuh"],
		cuda_wrappers=[(name, f"MuseNvfp4SmallMoe::{name}") for name in ("plan", "experts")],
	)


class TileRoutingPlan(msgspec.Struct, frozen=True):
	local_ids: torch.Tensor
	counters: torch.Tensor

	def tensors(self):
		return self.local_ids, self.counters

	def run(self, *, hidden_states, bank):
		x = hidden_states.contiguous()
		tokens, hidden = x.shape
		top_k = self.local_ids.shape[1]
		out = x.new_empty((tokens, top_k, hidden))
		if tokens:
			h = x.new_empty((tokens * top_k, hidden))
			_module().experts(x, self.local_ids.view(-1), self.counters, *(getattr(bank, f) for f in bank.__struct_fields__), h, out.view(-1, hidden))
		return out


def plan_tile_routing(topk_ids, *, local_start, replicas=None):
	ids = topk_ids.to(torch.int32).contiguous()
	local_ids = torch.empty_like(ids)
	counters = ids.new_empty(COUNTERS)
	if ids.numel() > 0:
		_module().plan(ids.view(-1), local_ids.view(-1), counters, *(replicas or (ids[:0].view(-1),) * 2), local_start)
	return TileRoutingPlan(local_ids, counters)


_CODE_BIT = (((6, 7, 8, 15), (22, 23, 24, 31), (12, 13, 14, 21), (28, 29, 30, 5)), ((9, 10, 11, 18), (25, 26, 27, 2), (3, 4, 0, 1), (19, 20, 16, 17)))


def _tile_rows(rows, gated, device):
	t = torch.arange(rows // 16, device=device).view(-1, 1, 1)
	h = torch.arange(2, device=device).view(1, 2, 1)
	g = torch.arange(8, device=device).view(1, 1, 8)
	return (h * (rows // 2) + 8 * t + g if gated else 16 * t + 8 * h + g).reshape(-1)


@torch.no_grad()
def pack_tile_codes(codes, *, gated):
	E, R, K2 = codes.shape
	dev = codes.device
	spread = [[[sum(((v >> b) & 1) << pos[b] for b in range(4)) for v in range(16)] for pos in by_h] for by_h in _CODE_BIT]
	spread = torch.tensor(spread, dtype=torch.uint32).view(torch.int32).to(dev)
	rows = _tile_rows(R, gated, dev)
	out = torch.empty_like(codes)
	for e in range(E):
		src = codes[e][rows]
		nib = torch.stack((src & 15, src >> 4), dim=-1).long().view(R // 16, 2, 8, K2 // 32, 4, 4, 4).permute(0, 3, 2, 4, 5, 1, 6)
		word = torch.zeros(nib.shape[:-2], dtype=torch.int32, device=dev)
		for h in range(2):
			for j in range(4):
				word |= spread[h, j][nib[..., h, j]]
		out[e] = word.reshape(-1).view(torch.uint8).view(R, K2)
	return out


@torch.no_grad()
def pack_tile_scales(scales, *, gated):
	E, R, K16 = scales.shape
	rows = _tile_rows(R, gated, scales.device)
	q = scales.view(torch.uint8)[:, rows].view(E, R // 32, 2, 2, 8, K16 // 4, 4)
	return q.permute(0, 1, 5, 4, 6, 2, 3).reshape(E, R, K16).view(scales.dtype)


class BigRoutingPlan(msgspec.Struct, frozen=True):
	local_ids: torch.Tensor
	work: torch.Tensor

	def tensors(self):
		return self.local_ids, self.work

	def runs(self):
		at, end = _work_layout(self.local_ids.numel())
		return self.work[at:end].view(self.local_ids.shape)

	def run(self, *, hidden_states, bank, stage=None):
		routed = hidden_states.dim() == 3
		x = hidden_states.contiguous()
		if x.data_ptr() % 16:
			x = x.clone()
		num_tokens, hidden = x.shape[0], x.shape[-1]
		routes = num_tokens * TOP_K
		inter = x.new_empty((routes, bank.w2.shape[2] * 2))
		out = x.new_empty((num_tokens, TOP_K, hidden))
		xs = x if routed else out
		args = (
			xs.view(routes, hidden)[:num_tokens] if routed else x, xs.view(routes, hidden), inter, out.view(routes, hidden),
			*(getattr(bank, f) for f in bank.__struct_fields__), self.work, int(not routed),
		)
		if stage is None:
			_big_module().experts(*args)
		else:
			r = stage.rows
			_big_module().experts_staged(*args, stage.ids.reshape(-1), r.w13, r.w13_scale, r.w13_global_scale, r.w2, r.w2_scale, r.w2_global_scale, stage.src)
		return out


@cache_once
def _big_module():
	return load_jit(
		"muse_moe_fp4_persist", cuda_files=["muse_spark/moe_fp4_persist.cuh"],
		cuda_wrappers=[(name, f"MuseMoePersist::{name}") for name in ("plan", "experts", "experts_staged", "finalize")],
	)


def finalize_routes(
	expert_outputs, scores, slot_ids, norm_weight, eps, out,
):
	_big_module().finalize(expert_outputs, norm_weight, scores, slot_ids, out, eps)
	return out


def module_builds():
	return [_module, _big_module]


def _work_layout(routes):
	moves = (2 * routes + 5 * (routes // 128 + LOCAL_EXPERTS + 5 + STAGE_ROWS) + 4 + 3) & ~3
	runs = moves + 4 * MAX_MOVES + 4 + 2 + STAGE_ROWS
	return runs, runs + routes


class StagePlan(msgspec.Struct, frozen=True):
	pen: int
	hide: int
	chunk: int
	hit: int
	gain: int


class StageRun(msgspec.Struct, frozen=True):
	ids: torch.Tensor
	rows: object
	src: torch.Tensor


def stage_src(bank_addrs, stage_rows, own_rows_addrs, rank):
	import struct

	vals = [int(a) for r in bank_addrs for a in r]
	vals += [getattr(stage_rows, f).data_ptr() for f in BANK_FIELDS]
	vals += [int(a) for a in own_rows_addrs]
	raw = struct.pack("<62Q3i4x", *vals, 0, rank, 1)
	return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


def plan_big_routing(topk_ids, *, local_start, replicas=None, stage=None):
	ids = topk_ids.reshape(-1).to(torch.int32)
	n = ids.numel()
	local_ids = ids.new_empty(topk_ids.shape)
	work = ids.new_empty(_work_layout(n)[1])
	part = work.new_empty(_PLAN_COUNTS * -(-n // _PLAN_ROUTES) if n > _PLAN_ROUTES else 0)
	_big_module().plan(
		ids.contiguous(), local_ids.view(-1), work, part, *(replicas or (ids[:0],) * 2), local_start, int(stage is not None),
		*((stage.pen, stage.hide, stage.chunk, stage.hit, stage.gain) if stage is not None else (0, 0, 0, 0, 1)),
	)
	return BigRoutingPlan(local_ids, work)
