import logging
from typing import Optional

import torch

from sglang.kernels.ops.attention.muse_spark_sliding_verify_attention import (
    FP8,
    MAX_BATCH,
    Q_LEN,
    VerifyKV,
    fused_attention,
)
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_memory, get_platform
from sglang.srt.utils import kernel_unavailable_reason, log_kernel_choice

logger = logging.getLogger(__name__)


def supports_layer(layer) -> bool:
    return (
        (layer.rotary_emb is not None) == (layer.attn.sliding_window_size > 0)
        and layer.head_dim == 64
        and layer.num_heads == 8 * layer.num_kv_heads
    )


def forward(layer, positions, qkv, forward_batch) -> Optional[torch.Tensor]:
    """`gated_attention` of a verify batch on FA3's KV cache, or None to fall back."""
    from sglang.srt.speculative.ragged_verify import resolve_ragged_verify_layout

    backend = get_attn_backend()
    metadata = backend.forward_metadata
    full = layer.rotary_emb is None
    table = metadata.page_table if full else metadata.swa_page_table
    loc = forward_batch.out_cache_loc if full else metadata.swa_out_cache_loc
    num_tokens = qkv.shape[0]
    if not (
        num_tokens == forward_batch.batch_size * Q_LEN
        and qkv.is_contiguous()
        and table is not None
        and table.stride(-1) == 1
        and loc is not None
        and resolve_ragged_verify_layout(forward_batch) is None
    ):
        return None
    pool = backend.token_to_kv_pool
    kv = pool.get_key_buffer(layer.layer_idx), pool.get_value_buffer(layer.layer_idx)
    view = VerifyKV(metadata.cache_seqlens_int32, table, loc[:num_tokens], *kv)
    args = qkv, positions, None if full else layer.rotary_emb.cos_sin_cache, view
    window = 0 if full else layer.attn.sliding_window_size + 1
    params = layer.num_heads, layer.num_kv_heads, window, layer.scaling, layer.norm_eps
    return fused_attention(*args, *params, tree=metadata.tree_anc)


def unsupported_reason(runner, layers) -> Optional[str]:
    reason = kernel_unavailable_reason("attention.muse_spark_sliding_verify_attention")
    if reason is not None:
        return reason
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend

    backend = runner.attn_backend
    if not isinstance(backend, FlashAttentionBackend):
        name = type(backend).__name__
        return f"needs FA3 on sm90, not {name} on sm{get_platform().device_sm}"
    if backend.topk > 1:
        return "needs topk 1 speculative drafts"
    if not layers or runner.decode_num_tokens_per_req() != Q_LEN:
        return "needs sliding-window layers and 8-token verify batches"
    if backend.page_size != 1 or not backend.use_sliding_window_kv_pool:
        return "needs a page-1 sliding-window KV pool"
    if get_memory().enable_unified_memory:
        return "needs per-layer KV buffers, not the unified memory pool"
    if backend.token_to_kv_pool.dtype != FP8:
        return "needs an FP8 E4M3 KV cache"
    return None


def select_batch_sizes(layers, runner) -> frozenset:
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        get_batch_sizes_to_capture,
    )

    reason = unsupported_reason(runner, layers)
    sizes = []
    if reason is None:
        sizes = [b for b in get_batch_sizes_to_capture(runner)[0] if b <= MAX_BATCH]
        if not sizes:
            reason = f"needs CUDA graph batch sizes up to {MAX_BATCH}"
    on = f"on for CUDA graph batch sizes {sizes}"
    log_kernel_choice(logger, "Sliding-window verify attention", reason, on)
    return frozenset(sizes)
