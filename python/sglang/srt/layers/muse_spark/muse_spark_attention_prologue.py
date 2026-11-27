import logging
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.qk_norm_rope_fp8_store import (FP8, QKNormRopeFP8Store, check_against_stock, fp8_e4m3_nan_rule)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor import forward_context
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_parallel, max_prefill_buffer_tokens
from sglang.srt.utils.common import print_info_once

logger = logging.getLogger(__name__)

EXTEND_MIN_TOKENS = 512
_EDGE_T = tuple(rows // 18 for rows in (1024, 8192, 65536))
VERIFY_CHECK_TOKENS = (3, _EDGE_T[0], _EDGE_T[0] + 1, _EDGE_T[1], _EDGE_T[1] + 1)
EXTEND_CHECK_TOKENS = (EXTEND_MIN_TOKENS, EXTEND_MIN_TOKENS + 1, _EDGE_T[2], _EDGE_T[2] + 1)


_extend = SimpleNamespace(q8=None, swa_loc=None, swa_source=None)


class MuseSpark1xAttentionPrologue:
	def __init__(self, attn):
		self.op = QKNormRopeFP8Store(attn.norm_eps)
		self.enabled = ()

	@classmethod
	def for_layer(cls, attn):
		if not (
			QKNormRopeFP8Store.jit_supports(attn.num_heads, attn.num_kv_heads, attn.head_dim)
			and attn.use_o_gate
			and attn._fused_qk_norm is not None
			and not attn.attn.is_cross_attention
		):
			return None
		return cls(attn)

	def run(self, attn, positions, qkv, forward_batch):
		if not self.enabled or torch.compiler.is_compiling():
			return None
		mode = forward_batch.forward_mode
		tokens = qkv.shape[0]
		if mode.is_target_verify() and "verify" in self.enabled:
			extend = False
		elif (mode == ForwardMode.EXTEND and "extend" in self.enabled and _extend.q8 is not None and EXTEND_MIN_TOKENS <= tokens <= _extend.q8.shape[0]):
			extend = True
		else:
			return None
		backend = forward_context.get_attn_backend()
		pool = forward_context.get_token_to_kv_pool()
		reason = _runtime_reason(backend, pool, forward_batch, extend)
		if reason is None:
			*caches, loc = _write_target(backend, pool, attn.attn, forward_batch, tokens, extend)
			reason = _call_reason(attn, qkv, loc, caches)
		if reason is not None:
			print_info_once(f"Muse Spark attention prologue: stock body ({reason})")
			return None
		if extend:
			q = _extend.q8[:tokens]
		else:
			q = torch.empty((tokens, attn.q_size), dtype=FP8, device=qkv.device)
		rope = attn.rotary_emb
		width = attn.kv_size
		self.op(
			qkv, positions if rope is not None else None, rope.cos_sin_cache if rope is not None else None, caches[0].view(-1, width),
			caches[1].view(-1, width), loc, q,
		)
		_, k, v, o_gate = qkv.split([attn.q_size, attn.kv_size, attn.kv_size, attn.q_size], dim=-1)
		return q, k, v, o_gate


def _check_cases(kinds, sizes, nan_rule, entry, device):
	for attn in kinds:
		op, rope = attn.attention_prologue.op, attn.rotary_emb
		op.enable_jit(nan_rule)
		for tokens in sizes:
			error = check_against_stock(op, tokens=tokens, cos_sin_cache=rope.cos_sin_cache if rope is not None else None, device=device)
			if error is not None:
				return f"{entry} {error}"
	return None


def _tp_agree(flags):
	if not torch.distributed.is_initialized():
		return list(flags)
	from sglang.srt.disaggregation.utils import all_reduce_flags

	vote = all_reduce_flags([int(flag) for flag in flags], get_parallel().tp_group.cpu_group, torch.distributed.ReduceOp.MIN)
	return [bool(v) for v in vote]


def prepare_attention_prologues(attns):
	layers = [a for a in attns if a.attention_prologue is not None]
	if not (layers and torch.cuda.is_available()):
		return
	if torch.cuda.get_device_capability() != (9, 0):
		_tp_agree([False, False])
		return
	device = layers[0].qkv_proj.weight.device
	capacity = max_prefill_buffer_tokens()
	kinds = []
	for rope in (True, False):
		layer = next((a for a in layers if (a.rotary_emb is not None) == rope), None)
		if layer is not None:
			kinds.append(layer)
	extend_sizes = sorted({t for t in EXTEND_CHECK_TOKENS + (capacity,) if EXTEND_MIN_TOKENS <= t <= capacity})
	errors = {}
	try:
		nan_rule, error = fp8_e4m3_nan_rule(device)
		for entry, sizes in (("verify", VERIFY_CHECK_TOKENS), ("extend", extend_sizes)):
			errors[entry] = error or (
				f"prefill ceiling {capacity} < T {EXTEND_MIN_TOKENS}"
				if entry == "extend" and not sizes
				else _check_cases(kinds, sizes, nan_rule, entry, device)
			)
	except Exception as exc:
		errors = dict.fromkeys(("verify", "extend"), f"check raised {type(exc).__name__}: {exc}")
	on = [entry for entry in ("verify", "extend") if errors[entry] is None]
	if "extend" in on:
		try:
			_extend.q8, _extend.swa_loc = (
				torch.empty((capacity, layers[0].q_size), dtype=FP8, device=device), torch.zeros(capacity, dtype=torch.int64, device=device),
			)
		except torch.cuda.OutOfMemoryError as exc:
			_extend.q8 = _extend.swa_loc = _extend.swa_source = None
			errors["extend"] = f"buffers raised {type(exc).__name__}: {exc}"
			on.remove("extend")
	agreed = _tp_agree([entry in on for entry in ("verify", "extend")])
	for entry, ok in zip(("verify", "extend"), agreed):
		if entry in on and not ok:
			on.remove(entry)
			errors[entry] = "a peer rank has it off"
			if entry == "extend":
				_extend.q8 = _extend.swa_loc = _extend.swa_source = None
	for attn in layers:
		attn.attention_prologue.op.enable_jit(nan_rule if on else None)
		attn.attention_prologue.enabled = tuple(on)
	for entry in ("verify", "extend"):
		if errors[entry] is not None:
			logger.warning("Muse Spark attention prologue %s off: %s", entry, errors[entry])
	if on:
		logger.info(
			"Muse Spark attention prologue: on at %s (extend T %d..%d; checked %s, NaN "
			"rule %d)", " and ".join(on), EXTEND_MIN_TOKENS, capacity, "+".join("rope" if a.rotary_emb is not None else "no-rope" for a in kinds), nan_rule,
		)


def copy_swa_write_loc(swa_out_cache_loc):
	if _extend.swa_loc is None or swa_out_cache_loc is None:
		return
	n = swa_out_cache_loc.shape[0]
	if n > _extend.swa_loc.shape[0]:
		if _extend.swa_source is not None:
			_extend.swa_loc.zero_()
			_extend.swa_source = None
		return
	_extend.swa_loc[:n].copy_(swa_out_cache_loc)
	_extend.swa_loc[n:].zero_()
	_extend.swa_source = swa_out_cache_loc


def _runtime_reason(backend, pool, forward_batch, extend):
	from sglang.srt.layers.attention.flashattention_backend import (FlashAttentionBackend,)
	from sglang.srt.layers.cp.utils import is_cp_active

	if not (
		type(backend) is FlashAttentionBackend
		and backend.fa_impl_ver == 3
		and not backend.use_mla
		and not backend.fa_skip_kv_cache
		and backend._kv_shard_pool is None
		and not backend.kv_index_translator.is_translating
		and backend.page_size == 1
		and backend.kv_cache_dtype == FP8
		and not backend.kv_cache_is_mxfp8
		and not (extend and backend.kv_cache_dtype_str == "auto")
	):
		return "backend"
	parts = ((pool.full_kv_pool, pool.swa_kv_pool) if type(pool) is SWAKVPool else (pool,))
	if not all(type(p) is MHATokenToKVPool and not p.is_quantized_kv_cache for p in parts):
		return f"pool {type(pool).__name__}"
	if forward_batch.dcp_kv_mask is not None or is_cp_active(forward_batch):
		return "context parallel"
	return None


def _write_target(backend, pool, layer, forward_batch, tokens, extend):
	caches = pool.get_key_buffer(layer.layer_id), pool.get_value_buffer(layer.layer_id)
	swa = backend.forward_metadata.swa_out_cache_loc
	loc = KVWriteLoc.for_layer(forward_batch, layer, swa_loc=swa)
	if not (isinstance(pool, SWAKVPool) and pool.layers_mapping[layer.layer_id][1]):
		ids = loc.loc
	elif not extend:
		ids = loc.swa_loc
	elif _extend.swa_source is not None and swa is _extend.swa_source:
		ids = _extend.swa_loc[:tokens]
	else:
		ids = None
	return (*caches, ids)


def _call_reason(attn, qkv, loc, caches):
	rope = attn.rotary_emb
	if not (attn.attn.k_scale is None and attn.attn.v_scale is None and (rope is None or (not rope.is_neox_style and rope.rotary_dim == attn.head_dim))):
		return "layer config"
	if loc is None or qkv.shape[-1] != 2 * attn.q_size + 2 * attn.kv_size:
		return "input shapes"
	if any(c.shape[-2:] != (attn.num_kv_heads, attn.head_dim) for c in caches):
		return "cache layout"
	return None
