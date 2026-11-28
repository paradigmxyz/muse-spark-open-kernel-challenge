"""Muse Spark attention through one gated-attention kernel on SM90 FA3 verify steps."""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_disagg, get_exec, get_memory
from sglang.srt.utils.common import get_device_capability, is_cuda

if TYPE_CHECKING:
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


logger = logging.getLogger(__name__)

_disabled = False


@functools.lru_cache(maxsize=1)
def _sm90() -> bool:
    return is_cuda() and get_device_capability()[0] == 9


def _runtime_allows() -> bool:
    return not (
        get_disagg().enable_pdmux
        or get_exec().deterministic.enable_deterministic_inference
    )


def _disable(err: BaseException) -> None:
    global _disabled
    _disabled = True
    logger.warning("Muse Spark gated attention disabled, using the stock path: %s", err)


def _verify_backend(forward_batch: ForwardBatch) -> Optional[FlashAttentionBackend]:
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )

    if not forward_batch.forward_mode.is_target_verify():
        return None
    backend = get_attn_backend()
    if not isinstance(backend, FlashAttentionBackend) or backend.fa_impl_ver != 3:
        return None
    spec_info = forward_batch.spec_info
    if (
        backend.topk > 1
        or backend.use_mla
        or backend.kv_cache_is_mxfp8
        or backend.kv_cache_dtype != torch.float8_e4m3fn
        or backend.kv_index_translator.is_translating
        or backend._kv_shard_pool is not None
        or backend.fa_skip_kv_cache
        or backend.local_attn_builder is not None
        or forward_batch.dcp_kv_mask is not None
        or is_cp_active(forward_batch)
        or get_memory().enable_unified_memory
        or getattr(spec_info, "ragged_verify_layout", None) is not None
    ):
        return None
    return backend


def gated_attention_decode(
    *,
    layer: RadixAttention,
    qkv: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    rope_theta: float,
    softmax_scale: float,
    cos_sin_cache: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if _disabled or not (
        _sm90()
        and envs.SGLANG_ENABLE_MUSE_SPARK_GATED_ATTENTION_DECODE.get()
        and _runtime_allows()
    ):
        return None
    backend = _verify_backend(forward_batch)
    if backend is None or layer.is_cross_attention or positions.dtype != torch.int64:
        return None
    metadata = backend.forward_metadata
    if metadata.image_token_ranges is not None:
        return None
    sliding = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    swa_pool = sliding and backend.use_sliding_window_kv_pool
    if sliding and metadata.swa_spec_metadata is not None:
        return None
    page_table = metadata.swa_page_table if swa_pool else metadata.page_table
    write_loc = KVWriteLoc.for_layer(
        forward_batch, layer, swa_loc=metadata.swa_out_cache_loc
    )
    cache_loc = write_loc.swa_loc if swa_pool else write_loc.loc
    if page_table is None or cache_loc is None or cache_loc.dtype != torch.int64:
        return None
    for scale in (layer.k_scale, layer.v_scale):
        if scale is not None and not (
            isinstance(scale, torch.Tensor) and scale.dtype == torch.float32
        ):
            return None
    if cos_sin_cache is not None and not (
        cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.is_contiguous()
        and cos_sin_cache.device == qkv.device
        and cos_sin_cache.shape[-1] == head_dim
    ):
        return None
    q_len = backend.speculative_num_draft_tokens
    batch = forward_batch.batch_size
    if (
        qkv.shape[0] != batch * q_len
        or not qkv.is_contiguous()
        or qkv.dtype != torch.bfloat16
    ):
        return None
    try:
        from sglang.kernels.ops.attention.muse_spark_gated_attention_decode import (
            GatedAttentionUnavailable,
            gated_attention_decode_supported,
            muse_spark_gated_attention_decode,
        )
    except Exception as e:
        _disable(e)
        return None

    k_cache, v_cache = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    if not gated_attention_decode_supported(
        batch=batch,
        q_len=q_len,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=backend.page_size,
        eps=eps,
        k_cache=k_cache,
        page_table=page_table,
    ):
        return None
    try:
        return muse_spark_gated_attention_decode(
            qkv,
            metadata.cache_seqlens_int32,
            cache_loc,
            k_cache,
            v_cache,
            page_table,
            q_len=q_len,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            page_size=backend.page_size,
            window=layer.sliding_window_size + 1 if sliding else 0,
            rope_theta=rope_theta,
            softmax_scale=softmax_scale,
            k_scale=layer.k_scale,
            v_scale=layer.v_scale,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            layer_index=layer.layer_id,
        )
    except GatedAttentionUnavailable as e:
        _disable(e)
        return None
