"""Gated attention for Muse Spark Open's DFLASH target-verify blocks (8 tokens per request) on Hopper over SGLang's
paged FP8 KV cache: in place of FusedQKNorm + FA3 + FusedRMSNormGate at captured batch sizes up to HOPPER_VERIFY_MAX_BATCH,
the fused kernel of muse_spark_hopper_verify_attn_kernel.py runs the whole step. Prefill / extend, draft, decode and every other shape, backend
or layer configuration stay on the stock path (hopper_verify_attention returns None).
"""

import logging
import struct

import torch

from sglang.srt.layers.muse_spark.muse_spark_hopper import (
    hopper_enabled,
    hopper_unsupported,
)
from sglang.srt.layers.muse_spark.muse_spark_hopper_verify_attn_kernel import (
    hopper_verify_attn_run,
)

LOG2E = 1.4426950408889634


HOPPER_VERIFY_MAX_BATCH = 32  # every captured DFLASH verify batch size
HOPPER_VERIFY_BLOCK = 8
HOPPER_VERIFY_SHAPE = (16, 2, 64, 1e-5)
_VERIFY_READY = set()
_VERIFY_SKIPS = {}
_VERIFY_UNIT = {}
_VERIFY_CACHED = {}
_VERIFY_ON = {"verify": False}  # hopper_verify_gate
_pf_logger = logging.getLogger(__name__)


def _verify_rank0():
    try:
        return (
            not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        )
    except Exception:  # noqa: BLE001 (logging only)
        return True


def _verify_skip(reason):
    _VERIFY_SKIPS[reason] = _VERIFY_SKIPS.get(reason, 0) + 1
    if _VERIFY_SKIPS[reason] == 1 and _verify_rank0():
        _pf_logger.info(
            "Muse Spark Hopper verify attention: stock path for a verify call (%s)",
            reason,
        )
    return None


def _verify_capturing():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:  # noqa: BLE001 (no CUDA: never capturing)
        return False


def _verify_unit(device):
    key = str(device)
    if key not in _VERIFY_UNIT:
        _VERIFY_UNIT[key] = torch.ones((), dtype=torch.float32, device=device)
    return _VERIFY_UNIT[key]


def hopper_verify_gate():
    _VERIFY_ON["verify"] = hopper_enabled("VERIFY", hopper_unsupported())


def hopper_verify_path(batch):
    return "ag" if batch <= HOPPER_VERIFY_MAX_BATCH else "s"


def _verify_cached_lens(seqlens, capturing):
    hit = _VERIFY_CACHED.get("v")
    if hit is not None and hit[0] is seqlens and hit[1] == capturing:
        return hit[2]
    lens = seqlens - HOPPER_VERIFY_BLOCK
    _VERIFY_CACHED["v"] = (seqlens, capturing, lens)
    return lens


def hopper_verify_attention(attn, positions, qkv, forward_batch, backend):
    if not _VERIFY_ON["verify"] or not forward_batch.forward_mode.is_target_verify():
        return None
    metadata = getattr(backend, "forward_metadata", None)
    seqlens = getattr(metadata, "cache_seqlens_int32", None)
    if seqlens is None or getattr(metadata, "swa_spec_metadata", None) is not None:
        return _verify_skip("metadata")
    batch = seqlens.shape[0]
    layer = attn.attn
    swa = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    path = hopper_verify_path(batch)
    if path == "s":
        return None
    if (
        getattr(backend, "speculative_num_draft_tokens", None) != HOPPER_VERIFY_BLOCK
        or (getattr(backend, "topk", 0) or 0) > 1
    ):
        return _verify_skip("verify width or topk")
    if getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None:
        return _verify_skip("ragged verify")
    if (
        type(backend).__name__ != "FlashAttentionBackend"
        or getattr(backend, "fa_impl_ver", 0) != 3
    ):
        return _verify_skip("backend")
    if (
        backend.use_mla
        or backend.kv_cache_dtype != torch.float8_e4m3fn
        or backend.attn_cp_size != 1
        or getattr(backend, "kv_cache_is_mxfp8", False)
        or backend.kv_index_translator.is_translating
        or backend._kv_shard_pool is not None
        or backend.local_attn_builder is not None
        or backend.is_prefill_aware_swa
        or getattr(backend, "fa_skip_kv_cache", False)
        or getattr(forward_batch, "dcp_kv_mask", None) is not None
    ):
        return _verify_skip("backend mode")
    page = backend.page_size
    if page < 1 or page & (page - 1):
        return _verify_skip("page size")
    hq, hkv, d, eps = HOPPER_VERIFY_SHAPE
    if (
        (attn.num_heads, attn.num_kv_heads, attn.head_dim) != (hq, hkv, d)
        or not (attn.use_qk_norm and attn.use_o_norm and attn.use_o_gate)
        or attn.norm_eps != eps
        or layer.logit_cap
        or layer.is_cross_attention
        or layer.k_scale is not None
        or layer.v_scale is not None
        or abs(layer.scaling - attn.scale_query_by * d**-0.5) > 1e-6 * layer.scaling
    ):
        return _verify_skip("layer")
    rot = attn.rotary_emb
    cos_sin, theta = None, 0.0
    if rot is not None:
        cos_sin = getattr(rot, "cos_sin_cache", None)
        if (
            type(rot).__name__ != "RotaryEmbedding"
            or rot.is_neox_style
            or rot.rotary_dim != d
            or cos_sin is None
            or cos_sin.dtype != torch.float32
            or cos_sin.dim() != 2
            or cos_sin.shape[1] != d
            or not cos_sin.is_contiguous()
            or cos_sin.device != qkv.device
        ):
            return _verify_skip("rope")
        theta = float(rot.base)
    tokens = batch * HOPPER_VERIFY_BLOCK
    if (
        qkv.dim() != 2
        or tuple(qkv.shape) != (tokens, (2 * hq + 2 * hkv) * d)
        or qkv.dtype != torch.bfloat16
        or not qkv.is_contiguous()
        or positions.dim() != 1
        or positions.shape[0] != tokens
        or positions.dtype not in (torch.int64, torch.int32)
        or seqlens.dtype != torch.int32
        or not seqlens.is_contiguous()
    ):
        return _verify_skip("qkv or positions")
    window = layer.sliding_window_size + 1 if swa else 0
    if swa and backend.use_sliding_window_kv_pool:
        table, loc = metadata.swa_page_table, metadata.swa_out_cache_loc
    else:
        table, loc = metadata.page_table, forward_batch.out_cache_loc
    if (
        table is None
        or loc is None
        or table.dtype != torch.int32
        or table.dim() != 2
        or not table.is_contiguous()
        or table.shape[0] != batch
        or loc.dtype not in (torch.int64, torch.int32)
        or loc.dim() != 1
        or loc.shape[0] < tokens
    ):
        return _verify_skip("page table or cache rows")
    k_cache, v_cache = backend.get_paged_mha_kv_cache(layer)
    if (
        k_cache.dtype != torch.float8_e4m3fn
        or v_cache.dtype != torch.float8_e4m3fn
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
        or tuple(k_cache.shape[1:]) != (page, hkv, d)
        or tuple(v_cache.shape[1:]) != (page, hkv, d)
    ):
        return _verify_skip("kv cache layout")
    if loc.dtype != torch.int64:
        return _verify_skip("cache rows not int64")
    if page != 1:
        return _verify_skip("ag: page 1 only")
    ctx = getattr(backend, "max_context_len", None)
    if not isinstance(ctx, int) or ctx < 1:
        return _verify_skip("max_context_len")
    span = -(-ctx // page)
    if table.shape[1] > span:
        return _verify_skip("page table wider than max_context_len")
    key = (path, window, rot is not None, theta, batch, page, str(qkv.device))
    capturing = _verify_capturing()
    if key not in _VERIFY_READY and capturing:
        return _verify_skip("not run before capture")
    unit = _verify_unit(qkv.device)
    out = hopper_verify_attn_run(
        qkv,
        _verify_cached_lens(seqlens, capturing),
        loc[:tokens],
        k_cache,
        v_cache,
        unit,
        unit,
        table,
        span,
        batch,
        HOPPER_VERIFY_BLOCK,
        hq,
        hkv,
        page,
        window,
        cos_sin,
        struct.unpack("f", struct.pack("f", layer.scaling))[0] * LOG2E,  # as FA3's
    )
    if key not in _VERIFY_READY and not capturing:
        _VERIFY_READY.add(key)
        if len(_VERIFY_READY) == 1 and _verify_rank0():
            _pf_logger.info(
                "Muse Spark Hopper verify attention: fused verify up to batch %d; first key %s",
                HOPPER_VERIFY_MAX_BATCH,
                key,
            )
    return out
