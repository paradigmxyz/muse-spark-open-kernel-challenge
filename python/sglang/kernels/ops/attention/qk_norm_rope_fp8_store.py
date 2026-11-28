from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import (FusedQKNorm, _triton_config)
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

FP8 = torch.float8_e4m3fn
HEAD_DIM, Q_HEADS, KV_HEADS = 64, 16, 2
Q_SIZE, KV_SIZE = Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
V_COLUMNS = slice(Q_SIZE + KV_SIZE, Q_SIZE + 2 * KV_SIZE)
STOCK_SUM_LANES = {4: 32, 8: 16, 16: 8, 32: 8}


def _stock_sum_lanes(tokens):
	return STOCK_SUM_LANES.get(_triton_config(tokens * (Q_HEADS + KV_HEADS))[0])


@cache_once
def _jit_module():
	return load_jit(
		"qk_norm_rope_fp8_store", cuda_files=["attention/qk_norm_rope_fp8_store.cuh"], cuda_wrappers=[("qk_norm_rope_fp8_store", "QKNormRopeFP8Store::run")],
	)


def _index_ok(t, tokens):
	return t.dtype == torch.int64 and t.dim() == 1 and t.shape[0] >= tokens


class QKNormRopeFP8Store(BaseFusedOp):
	op = "attention.qk_norm_rope_fp8_store"
	priority = (KernelBackend.JIT,)
	capabilities = {KernelBackend.JIT: frozenset({CapabilityRequirement.cuda(min_sm=(9, 0), max_sm=(9, 0))})}

	def __init__(self, eps):
		super().__init__()
		self._eps = eps
		self._nan_rule: Optional[int] = None
		self._stock_qk_norm = FusedQKNorm(head_dim=HEAD_DIM, num_q_heads=Q_HEADS, num_kv_heads=KV_HEADS, eps=eps)

	@staticmethod
	def jit_supports(num_q_heads, num_kv_heads, head_dim):
		return (num_q_heads, num_kv_heads, head_dim) == (Q_HEADS, KV_HEADS, HEAD_DIM)

	def enable_jit(self, nan_rule):
		self._nan_rule = nan_rule

	def forward_native(self, qkv, positions, cos_sin_cache, k_cache, v_cache, cache_loc, q_out):
		q, k = self._stock_qk_norm.forward_native(qkv, positions, cos_sin_cache)
		rows = cache_loc[: qkv.shape[0]].long()
		live = rows != 0
		for cache, value in ((k_cache, k), (v_cache, qkv[:, V_COLUMNS])):
			cache.view(torch.uint8)[rows[live]] = value.to(FP8).view(torch.uint8)[live]
		return q_out.copy_(q.to(FP8).view(q_out.shape))

	def forward_cuda(self, qkv, positions, cos_sin_cache, k_cache, v_cache, cache_loc, q_out):
		from sglang.kernels.ops.kvcache.kvcache import store_cache

		tokens = qkv.shape[0]
		q, k = self._stock_qk_norm(qkv, positions, cos_sin_cache)
		store_cache(
			k.reshape(tokens, -1).to(FP8).view(torch.uint8), qkv[:, V_COLUMNS].to(FP8).view(torch.uint8), k_cache.view(torch.uint8), v_cache.view(torch.uint8),
			cache_loc[:tokens],
		)
		return q_out.copy_(q.to(FP8).view(q_out.shape))

	def forward_jit(self, qkv, positions, cos_sin_cache, k_cache, v_cache, cache_loc, q_out):
		rope = positions is not None
		_jit_module().qk_norm_rope_fp8_store(
			qkv, positions if rope else qkv, cos_sin_cache if rope else qkv, cache_loc, q_out, k_cache, v_cache, self._eps, rope, self._nan_rule,
			_stock_sum_lanes(qkv.shape[0]),
		)
		return q_out

	def backend_eligible(self, backend, qkv, positions, cos_sin_cache, k_cache, v_cache, cache_loc, q_out):
		if not super().backend_eligible(backend, qkv):
			return False
		if backend is not KernelBackend.JIT:
			return True
		tokens = qkv.shape[0]
		return (
			self._nan_rule is not None
			and _stock_sum_lanes(tokens) is not None
			and qkv.dtype == torch.bfloat16
			and qkv.dim() == 2
			and not qkv.is_neg()
			and qkv.shape[1] >= Q_SIZE + 2 * KV_SIZE
			and qkv.stride(1) == 1
			and qkv.stride(0) % 8 == 0
			and qkv.data_ptr() % 16 == 0
			and q_out.dtype == FP8
			and q_out.is_contiguous()
			and q_out.numel() == tokens * Q_SIZE
			and all(c.dtype == FP8 and c.shape[1:] == (KV_SIZE,) and c.is_contiguous() for c in (k_cache, v_cache))
			and _index_ok(cache_loc, tokens)
			and cache_loc.is_contiguous()
			and (
				positions is None
				or (
					_index_ok(positions, tokens)
					and positions.shape[0] == tokens
					and positions.is_contiguous()
					and cos_sin_cache.dtype == torch.float32
					and cos_sin_cache.dim() == 2
					and cos_sin_cache.shape[1] == HEAD_DIM
					and cos_sin_cache.is_contiguous()
				)
			)
		)


def fp8_e4m3_nan_rule(device):
	bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
	bits = torch.stack([bits.roll(shift) for shift in range(8)]).view(torch.bfloat16)
	tokens = bits.numel() // KV_SIZE
	qkv = torch.zeros((tokens, V_COLUMNS.stop), dtype=torch.bfloat16, device=device)
	qkv[:, V_COLUMNS] = bits.view(tokens, KV_SIZE)
	loc = torch.arange(1, tokens + 1, device=device)
	q = torch.empty((tokens, Q_SIZE), dtype=FP8, device=device)
	caches = torch.empty((4, tokens + 1, KV_SIZE), dtype=FP8, device=device)
	for rule in range(3):
		_jit_module().qk_norm_rope_fp8_store(qkv, qkv, qkv, loc, q, caches[0], caches[1 + rule], 1.0, False, rule, 8)
	modes = caches[1:, 1:].reshape(3, -1).view(torch.uint8)
	want = bits.to(FP8).view(torch.uint8).view(-1)
	nan = torch.isnan(bits).view(-1)
	bad = int((modes[0][~nan] != want[~nan]).sum())
	fits = [m for m in range(3) if torch.equal(modes[m][nan], want[nan])]
	if bad or not fits:
		return None, f"E4M3 cast differs from torch: {bad} casts, NaN rules {fits}"
	return fits[0], None


def check_against_stock(op, *, tokens, cos_sin_cache, device):
	rope = cos_sin_cache is not None
	gen = torch.Generator(device=device).manual_seed(11 + 2 * tokens + int(rope))
	qkv = torch.randn((tokens, 2 * Q_SIZE + 2 * KV_SIZE), generator=gen, device=device)
	qkv *= torch.exp2(torch.randint(-14, 9, (tokens, 1), generator=gen, device=device).float())
	qkv[0].zero_()
	qkv[1, : Q_SIZE + KV_SIZE] *= 1e-30
	qkv[2, V_COLUMNS] = torch.tensor([470.0, -470.0, 464.0, -480.0, 1e30, -0.0, 3e-3, -1e-6] * (KV_SIZE // 8), device=device)
	qkv = qkv.to(torch.bfloat16)
	qkv[2, V_COLUMNS].view(torch.int16)[120:124] = torch.tensor([0x7F80, -128, 0x7FC1, -63], dtype=torch.int16, device=device)
	positions = None
	if rope:
		top = cos_sin_cache.shape[0]
		positions = torch.randint(0, top, (tokens,), generator=gen, device=device)
		positions[:3] = torch.tensor([0, 1, top - 1], device=device)
	rows = tokens + 37
	rest = torch.randperm(rows - 1, generator=gen, device=device)[: tokens - 1] + 1
	zero = torch.zeros(1, dtype=rest.dtype, device=device)
	loc = torch.cat((rest[:5], zero, rest[5:]))
	loc[-3:] = 0
	shape = (rows, KV_SIZE)
	caches = [torch.randint(0, 256, shape, generator=gen, device=device, dtype=torch.int32) .to(torch.uint8) .view(FP8) for _ in range(2)]
	want = [c.clone() for c in caches]
	q_want = torch.empty((tokens, Q_SIZE), dtype=FP8, device=device)
	q_got = torch.empty_like(q_want)
	op.forward_cuda(qkv, positions, cos_sin_cache, *want, loc, q_want)
	op.forward_jit(qkv, positions, cos_sin_cache, *caches, loc, q_got)
	torch.cuda.synchronize()
	diffs = [int((a.view(torch.uint8) != b.view(torch.uint8)).sum()) for a, b in ((q_want, q_got), (want[0], caches[0]), (want[1], caches[1]))]
	if any(diffs):
		return (f"T{tokens} {'rope' if rope else 'no-rope'} not bit-identical to the stock " f"chain: q {diffs[0]}, k {diffs[1]}, v {diffs[2]} bytes")
	return None


__all__ = ["QKNormRopeFP8Store", "check_against_stock", "fp8_e4m3_nan_rule"]
