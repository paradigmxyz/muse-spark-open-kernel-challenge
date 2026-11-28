import math
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

TILE_M = 192


def plan_num_splits(q_lens, k_lens, num_sms, sm_margin):
	tiles = [(2 * math.ceil(q * 8 / TILE_M), math.ceil(k / 160), max(1, math.ceil((k - q / 2) / 160))) for q, k in zip(q_lens, k_lens) if q > 0]
	if not tiles:
		return None
	work = sum(m * n for m, n, _ in tiles)

	def predicted_time(cap, grid):
		per_cta = max(1, math.ceil(1.1 * work / grid))
		splits = [max(1, min(cap, math.ceil(n / per_cta), nm)) if cap > 1 else 1 for _, n, nm in tiles]
		units = sum(m * s for (m, _, _), s in zip(tiles, splits))
		cost = sum(m * (nm + 3 * s) for (m, _, nm), s in zip(tiles, splits))
		return math.ceil(units / num_sms) * cost / units + 0.55 * max(0, grid - units) / num_sms

	m0, n0, own_grid, static = 2 * math.ceil(max(q_lens) * 8 / TILE_M), math.ceil(max(k_lens) / 160), num_sms - sm_margin, 1
	if m0 < 0.8 * own_grid and n0 > 4:
		eff = [m0 * s / own_grid / math.ceil(m0 * s / own_grid) for s in range(1, min(128, own_grid, n0) + 1)]
		static = next(s for s, e in enumerate(eff, 1) if e >= 0.85 * max(eff))
	best, best_time = None, 0.93 * predicted_time(static, own_grid)
	for cap in (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16):
		if cap * sum(q_lens) > 16384:
			break
		grid = max(num_sms, math.ceil(1.1 * work / max(1, math.ceil(max(n for _, n, _ in tiles) / cap))))
		if (t := predicted_time(cap, grid)) < best_time:
			best, best_time = (cap, num_sms - grid), t
	return best


VERIFY_TOKENS, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 8, 16, 2, 64
NORM_EPS = 1e-5


def plan_verify_attention(batch, width, num_sms, window):
	gp = 2 * num_sms if 2 * num_sms <= 48 * batch else num_sms
	if window:
		width = min(width, window)
		gp = min(16, max(1, num_sms // batch)) * batch
	if batch > 128 or gp < batch or batch * width < 64 * gp:
		return None
	return gp


def _jit(name, cuda_file, entry, **kwargs):
	try:
		return load_jit(name, cuda_files=[cuda_file], cuda_wrappers=[("run", entry)], extra_cuda_cflags=["-O3"], **kwargs)
	except Exception:  # noqa: BLE001
		return None


@cache_once
def available():
	return _jit("muse_spark_verify_attention", "muse_spark/verify_attention.cuh", "sglang::MuseSparkVerifyAttention::run", extra_dependencies=["cutlass"])


@cache_once
def _scratch(device):
	sms = torch.cuda.get_device_properties(device).multi_processor_count
	f32 = dict(dtype=torch.float32, device=device)
	return sms, torch.empty(4 * sms * 64 * 64, **f32), torch.empty(4 * sms * 64 * 2, **f32)


def plannable(batch, width, window, device):
	sms = torch.cuda.get_device_properties(device).multi_processor_count
	return plan_verify_attention(batch, width, sms, window) is not None


def early_release(batch):
	return batch <= 4


def verify_attention(*, q8, qkv, cache_seqlens, page_table, k_cache, v_cache, sm_scale, window, max_context=0, early=False, gated=True):
	sms, part_o, part_ml = _scratch(q8.device)
	batch = cache_seqlens.shape[0]
	gp = plan_verify_attention(batch, page_table.shape[1], sms, window)
	if gp is None:
		return None
	wfix = 0
	if batch == 1 and max_context > 0:
		wfix = 64 * -(-(min(max_context, window + VERIFY_TOKENS) if window else max_context) // (64 * gp))
	qkv = q8 if qkv is None else qkv
	out = torch.empty(q8.shape[0], NUM_Q_HEADS * HEAD_DIM, dtype=torch.bfloat16, device=q8.device)
	available().run(qkv, q8, cache_seqlens, page_table, k_cache, v_cache, out, part_o, part_ml, gp, window, sm_scale, wfix, int(early), int(gated))
	return out


@cache_once
def module():
	return _jit("muse_spark_prefill_attention", "muse_spark_prefill/attention.cuh", "sglang::MuseSparkPrefillAttention::run", extra_dependencies=["cutlass"])


def split(q_lens, prefix_lens):
	riders = [r <= 16 for r in q_lens]
	single = riders.count(False) == 1
	min_rows = 256 if any(riders) and max(q_lens) < 8192 else 384 if all(r >= 384 or v for r, v in zip(q_lens, riders)) else 768
	own = [min_rows <= r <= p and r + p > 20480 and (r < 8192 or single) for r, p in zip(q_lens, prefix_lens)]
	if not any(own):
		return None
	apart = riders.count(True) >= 8 and not single
	runs, i = [], 0
	while i < len(own):
		j = i + 1
		while not own[i] and j < len(own) and not own[j] and not (apart and riders[j] != riders[i]):
			j += 1
		runs.append((i, j, own[i]))
		i = j
	return runs


def runs(backend, forward_batch, metadata):
	if metadata.stream_k_runs is None:
		rows, prefix, seqs = forward_batch.extend_seq_lens_cpu, forward_batch.extend_prefix_lens_cpu, forward_batch.seq_lens_cpu
		parts = (
			rows
			and prefix is not None
			and seqs is not None
			and not forward_batch.forward_mode.is_target_verify()
			and metadata is not backend.full_cg_prefill_metadata
			and not torch.cuda.is_current_stream_capturing()
			and split(rows, prefix)
		)
		sms = -backend._split_kv_sm_margin
		metadata.stream_k_runs = []
		for i, j, own in parts or ():
			r0, fa3 = sum(rows[:i]), None
			if not own:
				mq = max(rows[i:j])
				margin = -sms if mq >= 384 else 0
				plan = plan_num_splits(rows[i:j], seqs[i:j].tolist(), sms, margin) or (backend.num_splits, margin)
				cu_q, cu_k = metadata.cu_seqlens_q[i : j + 1] - r0, metadata.cu_seqlens_k[i : j + 1] - metadata.cu_seqlens_k[i]
				fa3 = dict(cu_seqlens_q=cu_q, cu_seqlens_k_new=cu_k, max_seqlen_q=mq, num_splits=plan[0], sm_margin=plan[1])
			metadata.stream_k_runs.append((r0, r0 + sum(rows[i:j]), i, j, rows[i] + prefix[i], fa3))
	return metadata.stream_k_runs


def extend(q, key_cache, value_cache, page_table, cache_seqlens, scale, runs, out, sms):
	q = q.contiguous().view(-1, 16, 64)
	o = out if out is not None else q.new_empty(q.shape, dtype=torch.bfloat16)
	for r0, r1, i, j, slen, fa3 in runs:
		if fa3 is not None and fa3["max_seqlen_q"] == 8 and r1 - r0 == 8 * (j - i) and available() is not None:
			vo = verify_attention(
				q8=q[r0:r1].reshape(r1 - r0, -1),
				qkv=None,
				cache_seqlens=cache_seqlens[i:j],
				page_table=page_table[i:j],
				k_cache=key_cache.view(-1, 2, 64),
				v_cache=value_cache.view(-1, 2, 64),
				sm_scale=scale,
				window=0,
				gated=False,
			)
			if vo is not None:
				o[r0:r1].copy_(vo.view(r1 - r0, 16, 64))
				continue
		if fa3 is None:
			scratch = torch.empty((-(-slen // 128) << 15) + 116736 * sms + 32 * -(-(r1 - r0) // 24) + 16, dtype=torch.uint8, device=q.device)
			module().run(q[r0:r1], key_cache, value_cache, page_table[i], o[r0:r1], scratch, scale, slen, sms)
		else:
			kv = dict(k_cache=key_cache, v_cache=value_cache, page_table=page_table[i:j], cache_seqlens=cache_seqlens[i:j])
			flash_attn_with_kvcache(q=q[r0:r1], **kv, **fa3, softmax_scale=scale, causal=True, out=o[r0:r1], ver=3)
	return o
