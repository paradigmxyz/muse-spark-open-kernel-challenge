import dataclasses
import logging
from typing import Any, Optional

import torch

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

logger = logging.getLogger(__name__)

# KV-tile rows the SM90 kernels may load below a sliding window's first row
# (FA3 / FA4 tiles hold at most 176 rows at head dim 128).
TILE_SLACK = 256


@dataclasses.dataclass
class DraftWindowState:
	owner: Optional[Any] = None
	keep_rows: int = 0
	cache: Optional[Any] = None

	@property
	def retain_window(self):
		return self.keep_rows - 1 if self.keep_rows else 0


STATE = DraftWindowState()

# fmt: off
# fmt: on


def _swa_ids_refusal(kvc):
	from sglang.srt.configs.model_config import AttentionArch
	from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
	from sglang.srt.runtime_context import (get_disagg, get_flags, get_memory, get_model, get_parallel, get_spec)
	from sglang.srt.speculative.dflash_utils import (get_dflash_attention_sliding_window_size, get_dflash_layer_types)
	from sglang.srt.speculative.draft_worker_common import (resolve_draft_worker_attention_backend,)
	from sglang.srt.utils.common import is_float4_e2m1fn_x2

	draft_config = kvc.spec_aux_config.draft_model_config
	draft = getattr(draft_config, "hf_config", None)
	if not get_flags().muse_spark_sm90:
		return "not sm90"
	if kvc.is_draft_worker or not kvc.spec_algorithm.is_dflash() or draft is None:
		return "not a target"
	if not kvc.is_hybrid_swa or kvc.is_hybrid_swa_compress:
		return "not paged hybrid SWA"
	if not kvc.layer_info.full_attention_layer_ids:
		return "all SWA"
	types = get_dflash_layer_types(draft) or ()
	window = get_dflash_attention_sliding_window_size(draft)
	if not types or set(types) != {"sliding_attention"}:
		return "full draft layer"
	if kvc.sliding_window_size is None or not 0 < window <= kvc.sliding_window_size:
		return f"windows {window}, {kvc.sliding_window_size}"
	if get_memory().enable_unified_memory or get_memory().hicache_storage_backend:
		return "unified or storage"
	if kvc.page_size != 1 or get_parallel().attn_dcp_size != 1:
		return f"page {kvc.page_size} dcp {get_parallel().attn_dcp_size}"
	if get_parallel().attn_dp_enabled or get_disagg().disaggregation_mode != "null":
		return "dp or disagg"
	if get_spec().speculative_draft_window_size is not None:
		return "compact cache"
	if kvc.model_config.is_encoder_decoder:
		return "encoder-decoder"
	backend = resolve_draft_worker_attention_backend()
	if isinstance(draft, dict):
		archs = draft.get("architectures") or ()
	else:
		archs = getattr(draft, "architectures", None) or ()
	if backend not in ("fa3", "fa4") or "DiffusionGemmaForBlockDiffusion" in archs:
		return f"backend {backend}"
	if getattr(draft_config, "attention_arch", None) == AttentionArch.MLA:
		return "MLA draft"
	try:
		dtype_str, dtype = configure_kv_cache_dtype(
			server_args_kv_cache_dtype=get_model().kv_cache_dtype, model=None, model_dtype=draft_config.dtype, is_draft_worker=True, is_dflash=True,
			speculative_draft_attention_backend=backend, speculative_draft_kv_cache_dtype=get_spec().speculative_draft_kv_cache_dtype,
		)
	except ValueError as e:
		return f"kv dtype: {e}"
	dtype_str = dtype_str or get_model().kv_cache_dtype
	if dtype_str == "mxfp8" or is_float4_e2m1fn_x2(dtype):
		return f"kv {dtype_str or dtype}"
	return None


def decide_draft_kv_swa_ids(kvc):
	reason = _swa_ids_refusal(kvc)
	on = reason is None
	logger.info("DFLASH draft KV on SWA ids %s.", "on" if on else "off: " + (reason or "switch off"))
	return on


def pool_on_swa_ids(pool):
	return bool(getattr(pool, "draft_kv_swa_ids", False))


def write_draft_kv(pool, method, layer, *args):
	if not pool_on_swa_ids(pool):
		return getattr(pool, method)(layer, *args)
	return getattr(pool.swa_kv_pool, method)(layer, *args, layer_id_override=pool.layers_mapping[layer.layer_id][0])


@dataclasses.dataclass
class KeptRows:
	index: list
	lens: list


def configure_draft_window(*, owner, draft_model, draft_pool, target_window, plain_draft, prefill_aware_swa):
	from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

	if STATE.owner is not None and STATE.owner is not owner:
		logger.info("DFLASH draft window skip off: other worker.")
		return 0
	STATE.owner = None
	STATE.keep_rows = 0
	STATE.cache = None
	window = draft_model.layers[0].self_attn.attn.sliding_window_size
	head_dims = {layer.self_attn.head_dim for layer in draft_model.layers}
	if not pool_on_swa_ids(draft_pool):
		reason = "not on SWA ids"
	elif head_dims != {128}:
		reason = f"head dims {sorted(head_dims)}"
	elif not plain_draft:
		reason = "Domino or LiLiCorr"
	elif prefill_aware_swa:
		reason = "prefill-aware SWA"
	elif (type(store := draft_pool.swa_kv_pool) is not MHATokenToKVPool or store.use_hnd or store.store_dtype not in (torch.bfloat16, torch.float16)):
		reason = f"pool {type(draft_pool).__name__}"
	elif target_window is None or target_window > window + TILE_SLACK:
		reason = f"target window {target_window}"
	else:
		reason = None
	if reason is not None:
		logger.info("DFLASH draft window skip off: %s.", reason)
		return 0
	STATE.owner = owner
	STATE.keep_rows = window + TILE_SLACK + 1
	return STATE.retain_window


def attach_radix_cache(cache, *, gates_prefix_match):
	from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

	if not STATE.keep_rows or STATE.cache is not None:
		return
	if (
		cache.is_swa_enabled
		and not cache.is_mamba_enabled
		and gates_prefix_match
		and not cache.decoder_swa_bounded_replay
		and not cache.enable_session_radix_cache
		and cache.page_size == 1
		and cache.sliding_window_size == STATE.retain_window
		and type(cache.token_to_kv_pool_allocator) is SWATokenToKVPoolAllocator
	):
		STATE.cache = cache
	logger.info(
		"DFLASH draft window skip %s: keep %d rows a segment, tree window %s.", "on" if STATE.cache is not None else "off", STATE.keep_rows,
		cache.sliding_window_size,
	)


def skip_active():
	cache = STATE.cache
	return (STATE.keep_rows > 0 and cache is not None and cache.host_memory_mode == "cache" and not cache.enable_storage and cache.linker is None)


def prompt_rows_after(batch):
	from sglang.srt.model_executor.forward_batch_info import ForwardMode

	if not (STATE.keep_rows and skip_active() and batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED) and batch.extend_lens):
		return None
	return [len(r.full_untruncated_fill_ids) - s - n for r, s, n in zip(batch.reqs, batch.prefix_lens, batch.extend_lens)]


def plan_kept_rows(owner, extend_lens, rows_after=None):
	keep = STATE.keep_rows
	if owner is not STATE.owner or not skip_active():
		return None
	after = list(rows_after or ())[: len(extend_lens)]
	after += [0] * (len(extend_lens) - len(after))
	index: list = []
	lens: list = []
	start = 0
	for n, rest in zip(extend_lens, after):
		k = 0 if rest >= keep else min(n, keep)
		index.extend(range(start + n - k, start + n))
		lens.append(k)
		start += n
	return None if lens == list(extend_lens) else KeptRows(index=index, lens=lens)


def record_skipped_rows(reqs, prefix_lens, extend_lens, kept_lens=None):
	kept_lens = kept_lens or [min(n, STATE.keep_rows) for n in extend_lens]
	for req, s, n, k in zip(reqs, prefix_lens, extend_lens, kept_lens):
		if n > k:
			kv = req.kv
			kv.draft_kv_skip_end = max(kv.draft_kv_skip_end, s + n - k)


def free_skipped_swa_slots(cache, req, up_to, finished):
	kv = req.kv
	end = kv.draft_kv_skip_end
	if end == 0 or not kv.holds_kv:
		return up_to
	ct = ComponentType.SWA
	lo = max(kv.get_evicted_seqlen(ct), kv.swa_dead_lo(cache.page_size))
	free_end = min(end, up_to if finished else max(up_to - STATE.keep_rows, 0))
	if free_end > lo:
		slots = cache.req_to_token_pool.req_to_token[kv.req_pool_idx, lo:free_end]
		cache.token_to_kv_pool_allocator.free_swa_segment(slots, start_pos=lo)
		kv.set_evicted_seqlen(ct, free_end)
	# The live SWA rows in [live_lo, end) have no draft row (rule 3).
	live_lo = max(lo, free_end)
	return up_to if live_lo >= end else live_lo
