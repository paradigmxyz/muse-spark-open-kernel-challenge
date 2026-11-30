# Copyright 2026. Apache-2.0; see SGLang LICENSE.
"""Share FA3 scheduling within one Muse forward, recomputing on every replay."""
from contextlib import contextmanager
from typing import NamedTuple

import torch


class _Schedules(NamedTuple):
    metadata: object
    lengths: torch.Tensor
    cu: torch.Tensor
    max_q: int
    full_capacity: int
    swa_capacity: int
    full_splits: int
    swa_splits: int
    window: tuple[int, int]
    full: torch.Tensor
    swa: torch.Tensor | None


@contextmanager
def share_schedule(forward_batch):
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend, has_forward_context

    if not has_forward_context():
        yield
        return
    backend = get_attn_backend()
    if type(backend) is not FlashAttentionBackend:
        yield
        return
    previous = backend._muse_scheduler_metadata
    # A nested unsupported forward must not inherit the outer request's state.
    backend._muse_scheduler_metadata = None
    try:
        mode = forward_batch.forward_mode
        m = backend.forward_metadata
        if (
            torch.is_grad_enabled() or torch.compiler.is_compiling()
            or not (mode.is_decode() or mode.is_target_verify())
            or backend.fa_impl_ver != 3 or backend.use_mla
            or backend._get_scheduler_metadata is None
            or backend._disable_scheduler_metadata_precompute
            or backend.kv_cache_dtype != torch.float8_e4m3fn
            or backend.kv_cache_is_mxfp8 or backend.has_softcap
            or backend.topk > 1 or backend.local_attn_builder is not None
            or backend.is_prefill_aware_swa or backend.fa_skip_kv_cache
            or (backend.num_attention_heads, backend.num_kv_heads, backend.head_dim)
            != (16, 2, 64)
            or m is None or m.swa_spec_metadata is not None
            or m.cache_seqlens_int32 is None or m.cu_seqlens_q is None
            or m.page_table is None or m.page_table.ndim != 2
            or m.cache_seqlens_int32.device.type != "cuda"
            or torch.cuda.get_device_capability(m.cache_seqlens_int32.device) != (9, 0)
        ):
            yield
            return
        lengths, cu = m.cache_seqlens_int32, m.cu_seqlens_q
        swa_table = m.swa_page_table if m.swa_page_table is not None else m.page_table
        full_capacity = m.page_table.shape[1] * backend.page_size
        swa_capacity = swa_table.shape[1] * backend.page_size
        full_splits = backend.decode_num_splits if mode.is_decode() else backend.num_splits
        swa_splits = backend.num_splits
        window = (backend.sliding_window_size, 0)

        def build(capacity, window_size, splits):
            return backend._get_scheduler_metadata(
                batch_size=lengths.numel(), max_seqlen_q=m.max_seq_len_q,
                max_seqlen_k=capacity, num_heads=backend.num_attention_heads,
                num_heads_k=backend.num_kv_heads, headdim=backend.head_dim,
                cache_seqlens=lengths, qkv_dtype=backend.kv_cache_dtype,
                cu_seqlens_q=cu, page_size=backend.page_size, causal=True,
                window_size=window_size, num_splits=splits,
            )

        # Keep stock's normal-decode schedule when it already exists. All new
        # input-derived metadata is built inside this model forward and thus
        # inside its captured graph, never prepared on a previous request.
        full = m.scheduler_metadata if mode.is_decode() else None
        if full is None:
            full = build(full_capacity, (-1, -1), full_splits)
        swa = build(swa_capacity, window, swa_splits) if backend.has_swa else None
        backend._muse_scheduler_metadata = _Schedules(
            m, lengths, cu, m.max_seq_len_q, full_capacity, swa_capacity,
            full_splits, swa_splits, window, full, swa,
        )
        yield
    finally:
        backend._muse_scheduler_metadata = previous


def get_schedule(backend, metadata, layer, lengths, cu, max_q, table, window, splits, causal):
    """Decline a call whose scheduling inputs differ from this forward's scope."""
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    state = backend._muse_scheduler_metadata
    if state is None:
        return None
    if (
        not causal or metadata is not state.metadata or lengths is not state.lengths or cu is not state.cu
        or max_q != state.max_q or table is None or table.ndim != 2
        or layer.is_cross_attention or layer.logit_cap > 0
        or (layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim, layer.v_head_dim)
        != (16, 2, 64, 64)
    ):
        return None
    capacity = table.shape[1] * backend.page_size
    if window == (-1, -1) and capacity == state.full_capacity and splits == state.full_splits:
        return state.full
    if window == state.window and capacity == state.swa_capacity and splits == state.swa_splits:
        return state.swa
    return None
