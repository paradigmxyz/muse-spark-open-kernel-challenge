import math

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

UNIT_Q, TILE_KEYS, GROUP = 24, 128, 8
SPLITS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64)
CTA_TILES, MERGE_TILES, MERGE_BYTES_PER_TILE = 3.0, 4.0, 3e12 * 1.2e-6


@cache_once
def module():
	return load_jit("muse_spark_prefill_attn", cuda_files=["attention/muse_spark_prefill_attn.cuh"], cuda_wrappers=[("run", "MuseSparkPrefillAttn::run")])


def plan(extend_lens, prefix_lens, *, window_left, num_kv_heads, num_sms, device, owners=None):
	units, start = [], 0
	for req, (n, pre) in enumerate(zip(extend_lens, prefix_lens)):
		for q0 in range(0, n, UNIT_Q):
			lo = max(0, pre + q0 - window_left) if window_left >= 0 else 0
			owner = 0 if owners is None else ((start + q0) // owners[2] - owners[0]) % owners[1]
			units.append((-(-(pre + min(q0 + UNIT_Q, n) - lo) // TILE_KEYS), req, q0, owner))
		start += n
	units.sort(key=lambda u: (-u[0], u[3]))
	tiles = [u[0] for u in units]
	ctas, rows = len(units) * num_kv_heads, sum(extend_lens) * num_kv_heads * GROUP

	def makespan(s):
		per = [-(-t // s) + CTA_TILES for t in tiles]
		span = max(max(per), -(-ctas * s // num_sms) * sum(per) / len(per))
		return span + (s > 1) * (MERGE_TILES + rows * (264 * s + 128) / MERGE_BYTES_PER_TILE)

	splits = 1 if ctas >= 2 * num_sms else min((s for s in SPLITS if s <= tiles[0]), key=makespan)
	return torch.tensor([u[1:3] for u in units], dtype=torch.int32, pin_memory=True).to(device, non_blocking=True), splits


def inputs_supported(q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, out, gate=None):
	def cache_ok(c):
		return (
			c.dtype == torch.float8_e4m3fn and c.dim() >= 3 and tuple(c.shape[-2:]) == (q.shape[1] // GROUP, 64) and c.stride()[-2:] == (64, 1)
			and all(d == 1 for d in c.shape[1:-2]) and c.stride(0) % 16 == 0 and c.data_ptr() % 16 == 0
		)

	return (
		q.dtype == torch.float8_e4m3fn and q.dim() == 3 and q.shape[1] % GROUP == 0 and q.shape[2] == 64 and q.is_contiguous() and q.data_ptr() % 16 == 0
		and cache_ok(k_cache) and cache_ok(v_cache) and page_table.dtype == torch.int32 and page_table.dim() == 2 and page_table.stride(-1) == 1
		and all(t.dtype == torch.int32 and t.dim() == 1 and t.is_contiguous() for t in (cache_seqlens, cu_seqlens_q))
		and (out is None or (out.dtype == torch.bfloat16 and out.is_contiguous() and out.data_ptr() % 16 == 0))
		and (gate is None or (gate.dtype == torch.bfloat16 and gate.dim() == 2 and gate.shape[1] == q.shape[1] * 64 and gate.stride(1) == 1
							  and gate.stride(0) % 8 == 0 and gate.data_ptr() % 16 == 0))
	)


def prefill_attention(q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, units, splits, *, num_tokens, softmax_scale,
					  window_left, out, gate=None, eps=0.0, slots=None):
	width = q.shape[1] // GROUP * 64
	k_rows, v_rows = (c.as_strided((c.shape[0], width), (c.stride(0), 1)) for c in (k_cache, v_cache))
	rows = num_tokens * q.shape[1] if splits > 1 else 0
	ws_o, ws_ml = (q.new_empty((splits, rows, w), dtype=torch.float32) for w in (64, 2))
	module().run(q, k_rows, v_rows, page_table, cache_seqlens, cu_seqlens_q, units, out, ws_o, ws_ml,
				 q.new_empty((0, 0), dtype=torch.bfloat16) if gate is None else gate, num_tokens, splits, window_left,
				 softmax_scale * math.log2(math.e), eps, *(slots or (0, 0, 0, 0, 0)))
	return out
