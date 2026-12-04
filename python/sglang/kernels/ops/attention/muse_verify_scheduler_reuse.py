"""Per-forward exact FA3 scheduler reuse for the measured Muse verify geometry.

Only scheduling metadata is reused. Every attention call keeps its actual
lengths, pages, Q/K/V, scales, masks, window and numerical implementation.
"""
from __future__ import annotations

import logging
import torch

logger = logging.getLogger(__name__)

# Separate source-bound experiment: changing this to True changes only the
# scheduler work estimate, never the real length vector passed to attention.
WINDOW_AWARE_SCHEDULING = False


def cached_verify_scheduler(
    backend, metadata, forward_batch, layer, q, key_cache, value_cache,
    page_table, cache_seqlens, cu_seqlens_q, max_seqlen_q, window_size,
    causal, use_cascade_attn, use_local_attn, cp_active,
):
    if not getattr(backend, "_muse_verify_scheduler_enabled", False):
        return None
    if (not forward_batch.forward_mode.is_target_verify() or cp_active
            or use_cascade_attn or use_local_attn or not causal
            or layer.is_cross_attention or metadata.swa_spec_metadata is not None
            or metadata.pa_swa_page_table is not None):
        return None
    if window_size != (2047, 0) or max_seqlen_q != 8:
        return None
    if (q.dtype != torch.float8_e4m3fn or q.ndim != 3
            or tuple(q.shape[1:]) != (16, 64)
            or layer.tp_q_head_num != 16 or layer.tp_k_head_num != 2
            or layer.tp_v_head_num != 2 or layer.head_dim != 64 or layer.v_head_dim != 64):
        return None
    if (key_cache.ndim != 4 or value_cache.ndim != 4
            or tuple(key_cache.shape[1:]) != (1, 2, 64)
            or tuple(value_cache.shape[1:]) != (1, 2, 64)
            or key_cache.dtype != q.dtype or value_cache.dtype != q.dtype
            or key_cache.stride(-1) != 1 or value_cache.stride(-1) != 1
            or key_cache.stride(-2) != 64 or value_cache.stride(-2) != 64
            or key_cache.stride(-3) != 128 or value_cache.stride(-3) != 128):
        return None
    if (cache_seqlens is None or cu_seqlens_q is None or page_table is None
            or cache_seqlens.ndim != 1 or page_table.ndim != 2
            or cache_seqlens.dtype != torch.int32 or cu_seqlens_q.dtype != torch.int32
            or page_table.dtype != torch.int32 or not cache_seqlens.is_contiguous()
            or not cu_seqlens_q.is_contiguous()):
        return None
    batch = cache_seqlens.shape[0]
    if (not 0 < batch <= 32 or q.shape[0] != batch * 8
            or tuple(cu_seqlens_q.shape) != (batch + 1,)
            or page_table.shape[0] != batch or page_table.shape[1] <= 0
            or cache_seqlens.device != q.device or cu_seqlens_q.device != q.device
            or page_table.device != q.device or key_cache.device != q.device
            or value_cache.device != q.device):
        return None

    def tensor_identity(t):
        # Host identity/geometry only; no GPU value read or D2H synchronization.
        return (id(t), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)

    max_seqlen_k = page_table.shape[1]  # exact native paged extent for page1
    key = (tensor_identity(cache_seqlens), tensor_identity(cu_seqlens_q),
           tensor_identity(page_table), tuple(q.shape), q.dtype, q.device,
           tuple(key_cache.shape[1:]), tuple(key_cache.stride()[1:]),
           tuple(value_cache.shape[1:]), tuple(value_cache.stride()[1:]),
           layer.tp_q_head_num, layer.tp_k_head_num, layer.tp_v_head_num,
           layer.head_dim, layer.v_head_dim, float(layer.scaling), float(layer.logit_cap),
           max_seqlen_q, max_seqlen_k, window_size, causal, backend.num_splits,
           WINDOW_AWARE_SCHEDULING)
    if metadata.muse_verify_scheduler_cache is None:
        metadata.muse_verify_scheduler_cache = {}
    cache = metadata.muse_verify_scheduler_cache
    if key in cache:
        return cache[key]
    scheduler_lengths = cache_seqlens
    if WINDOW_AWARE_SCHEDULING:
        scheduler_lengths = cache_seqlens.clamp_max(window_size[0] + max_seqlen_q)
    prepared = backend._get_scheduler_metadata(
        batch_size=batch, max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
        num_heads=layer.tp_q_head_num, num_heads_k=layer.tp_k_head_num,
        headdim=layer.head_dim, headdim_v=layer.v_head_dim,
        cache_seqlens=scheduler_lengths, qkv_dtype=q.dtype,
        cu_seqlens_q=cu_seqlens_q, page_size=1, causal=causal,
        window_size=window_size, has_softcap=layer.logit_cap > 0,
        num_splits=backend.num_splits, pack_gqa=None,
    )
    cache[key] = prepared
    if torch.cuda.is_current_stream_capturing():
        # Keep all captured schedules alive even if another token bucket later
        # binds this metadata object. Replays refresh them through the recorded
        # GPU prepare node, not through Python cache contents.
        backend._muse_verify_scheduler_graph_owners.append(prepared)
    if not backend._muse_verify_scheduler_logged:
        logger.info(
            "Prepared Muse FA3 target-verify scheduler reuse: window_aware=%s "
            "B=%s Q8/H16/KV2/D64 page1; real attention lengths unchanged",
            WINDOW_AWARE_SCHEDULING, batch,
        )
        backend._muse_verify_scheduler_logged = True
    return prepared
