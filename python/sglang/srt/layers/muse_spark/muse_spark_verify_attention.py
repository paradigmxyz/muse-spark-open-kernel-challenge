# Muse Spark Open gated attention for SGLang's target-verify steps: one fused CUDA kernel per layer.
#
# Adapted by Patrick White and Claude (Anthropic), 2026-11, from vjeux/okc-2026 muse_attention_decode.py
# (commit f35a41e), Apache-2.0.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e),
# licensed under the Apache License 2.0.
# Licensed under the Apache License 2.0.
"""SGLang integration of the Muse Spark verify-attention kernel
(sglang.kernels.ops.attention.muse_spark_verify_attention).

MuseSpark1xAttention calls enabled() once per layer and forward_verify() on DFlash target-verify steps. Anything outside
the kernel's contract returns None and the caller runs the default attention path. Set
SGLANG_ENABLE_MUSE_SPARK_HOPPER_VERIFY_ATTN=0 to disable.
"""

import logging

import torch

from sglang.kernels.ops.attention.muse_spark_verify_attention import (
    HEAD_DIM,
    LOG2E,
    MAX_BATCH,
    MAX_REQUEST_PAIRS,
    MAX_SCORE_LOG2,
    QK_ROUNDING_GROWTH,
    SEQ_OFF,
    run,
)

logger = logging.getLogger(__name__)

_LOGGED = set()


def enabled(attn_module) -> bool:
    """Static checks, once per layer at construction."""
    from sglang.srt.environ import envs

    if (
        not envs.SGLANG_ENABLE_MUSE_SPARK_HOPPER_VERIFY_ATTN.get()
        or not torch.cuda.is_available()
    ):
        return False
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    m = attn_module
    # FusedQKNorm is weightless, so every score is bounded by HEAD_DIM * scaling (up to roundings): the kernel's split
    # merge needs that bound inside its range.
    max_score_log2 = HEAD_DIM * QK_ROUNDING_GROWTH * abs(m.scaling) * LOG2E
    return (
        m.head_dim == HEAD_DIM
        and m.num_heads == 8 * m.num_kv_heads
        and m.num_kv_heads % 2 == 0
        and m.use_qk_norm
        and m.use_o_gate
        and m.use_o_norm
        and abs(m.norm_eps - 1e-5) < 1e-12
        and m._fused_qk_norm is not None
        and max_score_log2 <= MAX_SCORE_LOG2
    )


def _log_once(key, msg):
    if key not in _LOGGED:
        _LOGGED.add(key)
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            logger.info("Muse Spark verify attention: %s", msg)


def forward_verify(attn_module, qkv, forward_batch, positions):
    """The fused path for a target-verify step, or None (the caller then runs the default path)."""
    if not forward_batch.forward_mode.is_target_verify():
        return None
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang.srt.model_executor.forward_context import (
        get_attn_backend,
        get_token_to_kv_pool,
    )

    backend = get_attn_backend()
    layer = attn_module.attn
    pool = get_token_to_kv_pool()
    if type(backend) is not FlashAttentionBackend or type(pool) not in (
        MHATokenToKVPool,
        SWAKVPool,
    ):
        _log_once(
            ("backend", type(backend).__name__, type(pool).__name__),
            f"default path: backend {type(backend).__name__}, pool {type(pool).__name__}",
        )
        return None
    if (
        backend.topk > 1
        or backend.use_mla
        or backend.fa_impl_ver != 3
        or backend.fa_skip_kv_cache
        or backend.kv_cache_dtype != torch.float8_e4m3fn
        or backend.kv_cache_is_mxfp8
        or backend.speculative_num_draft_tokens != SEQ_OFF
        or backend.local_attn_builder is not None
        or layer.k_scale is not None
        or layer.v_scale is not None
        or layer.logit_cap
        or getattr(forward_batch, "dcp_kv_mask", None) is not None
        or getattr(forward_batch, "_attn_output", None) is not None
        or getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None
    ):
        _log_once("cfg", "default path: unsupported backend configuration")
        return None
    if is_cp_active(forward_batch):
        return None
    md = backend.forward_metadata
    if md is None or md.swa_spec_metadata is not None or md.cache_seqlens_int32 is None:
        return None
    sliding = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    swa_pool = type(pool) is SWAKVPool and backend.use_sliding_window_kv_pool
    page_table = md.swa_page_table if (sliding and swa_pool) else md.page_table
    cache_loc = (
        md.swa_out_cache_loc if (sliding and swa_pool) else forward_batch.out_cache_loc
    )
    if page_table is None or cache_loc is None:
        return None
    B = md.cache_seqlens_int32.shape[0]
    L = SEQ_OFF
    T = qkv.shape[0]
    hq, hkv = attn_module.num_heads, attn_module.num_kv_heads
    k_cache, v_cache = backend.get_paged_mha_kv_cache(layer)
    P = backend.page_size
    if (
        T != B * L
        or B > MAX_BATCH
        or B * (hkv // 2) > MAX_REQUEST_PAIRS
        or qkv.shape[1] != (2 * hq + 2 * hkv) * HEAD_DIM
        or not qkv.is_contiguous()
        or qkv.dtype != torch.bfloat16
        or page_table.dtype != torch.int32
        or not page_table.is_contiguous()
        or cache_loc.dtype != torch.int64
        or cache_loc.shape[0] != T
        or md.cache_seqlens_int32.dtype != torch.int32
        or k_cache.dtype != torch.float8_e4m3fn
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
        or tuple(k_cache.shape[1:]) != (P, hkv, HEAD_DIM)
        or tuple(v_cache.shape[1:]) != (P, hkv, HEAD_DIM)
    ):
        _log_once(
            ("shape", sliding),
            f"default path: unsupported shapes (sliding={sliding}, T={T}, B={B}, "
            f"pt={page_table.dtype}/{page_table.is_contiguous()}, loc={cache_loc.dtype}, "
            f"kc={k_cache.dtype}/{tuple(k_cache.shape)}/{k_cache.is_contiguous()})",
        )
        return None
    window = layer.sliding_window_size + 1 if sliding else 0
    cos_sin = None
    if attn_module.rotary_emb is not None:
        # The same cache and positions the fused QK norm + RoPE reads (fp32, cos then sin halves).
        cos_sin = attn_module.rotary_emb.cos_sin_cache
        if (
            cos_sin.dtype != torch.float32
            or cos_sin.dim() != 2
            or cos_sin.shape[1] != HEAD_DIM
            or not cos_sin.is_contiguous()
            or positions.dtype != torch.int64
            or positions.shape[0] != T
        ):
            _log_once("rope", "default path: unsupported RoPE cache or positions")
            return None
    out = run(
        qkv,
        md.cache_seqlens_int32,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        B,
        hq,
        hkv,
        P,
        window,
        cos_sin,
        positions,
        float(layer.scaling),
    )
    if out is not None:
        _log_once(
            ("on", sliding),
            f"fused verify attention ON (sliding={sliding}, page_size={P}, "
            f"pool={type(pool).__name__}, B={B})",
        )
    return out
