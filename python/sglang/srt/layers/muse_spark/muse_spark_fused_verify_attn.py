"""Muse Spark's attention block of a target verify step as one Hopper kernel; anything ungated keeps stock's path."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Iterable, Optional

import torch

from sglang.kernels.ops.attention.muse_spark_attn_x1 import (
    BLOCK,
    HEAD_DIM,
    MAX_BATCH,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    QKV_WIDTH,
    TREE_CHAIN,
    attn_x_available,
    attn_x_bind,
    attn_x_forward,
    qk_norm_lanes,
)
from sglang.srt.environ import envs
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.muse_spark.muse_spark_kernel_paths import FUSED, note_path
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_memory
from sglang.srt.speculative.ragged_verify import resolve_ragged_verify_layout

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.muse_spark import MuseSpark1xAttention

logger = logging.getLogger(__name__)

SITE = "fused verify attention"
_SLIDING_WINDOW = 2047
_QK_NORM_EPS = 1e-5
_unit_scales: dict[str, torch.Tensor] = {}
_fa3_backend_type: Optional[type] = None
tree_words: Optional[torch.Tensor] = None
_verify_fused: dict[int, bool] = {}


def tree_ready(batch: int) -> bool:
    return _verify_fused.get(batch * BLOCK, False)


def _layer_reason(layer: MuseSpark1xAttention) -> Optional[str]:
    attn = layer.attn
    sliding = attn.sliding_window_size > -1
    if (
        layer.num_heads != NUM_Q_HEADS
        or layer.num_kv_heads != NUM_KV_HEADS
        or layer.head_dim != HEAD_DIM
    ):
        return "heads"
    if (
        not (layer.use_o_gate and layer.use_o_norm and layer.use_qk_norm)
        or layer.norm_eps != _QK_NORM_EPS
    ):
        return "norms"
    if (
        attn.sliding_window_size not in (-1, _SLIDING_WINDOW)
        or layer.use_rope != sliding
    ):
        return "window"
    if attn.k_scale is not None or attn.v_scale is not None or attn.logit_cap != 0:
        return "scales"
    # Weightless QK norms: |q.k| <= head_dim (x 1.13 for E4M3); the merge's unshifted 2^max stays below its 2^126 clamp.
    if attn.scaling * HEAD_DIM * 1.13 * 1.4427 > 100:
        return "scale"
    if sliding:
        cos_sin = layer.rotary_emb.cos_sin_cache
        if (
            cos_sin.dtype != torch.float32
            or not cos_sin.is_contiguous()
            or cos_sin.dim() != 2
            or cos_sin.shape[-1] != HEAD_DIM
            or cos_sin.data_ptr() % 16
        ):
            return "rope"
    return None


@torch.no_grad()
def bind_fused_verify_attention(layers: Iterable[MuseSpark1xAttention]) -> None:
    """At load: build the kernel and its workspace, record each layer's static gate."""
    global _fa3_backend_type, tree_words
    layers = list(layers)
    if not layers:
        return
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )

    _fa3_backend_type = FlashAttentionBackend
    paths: dict[str, int] = {}
    for layer in layers:
        layer_reason = _layer_reason(layer)
        device = layer.qkv_proj.weight.device
        if layer_reason is None and not attn_x_available(device):
            layer_reason = "device"
        if layer_reason is None:
            attn_x_bind(device)
            if envs.SGLANG_ENABLE_DFLASH_TREE_VERIFY.get() and tree_words is None:
                tree_words = torch.full((MAX_BATCH,), TREE_CHAIN, dtype=torch.int64, device=device)
            if str(device) not in _unit_scales:
                _unit_scales[str(device)] = torch.ones(
                    (), dtype=torch.float32, device=device
                )
        layer.fused_verify_attn_reason = layer_reason
        paths[layer_reason or FUSED] = paths.get(layer_reason or FUSED, 0) + 1
    logger.info(
        "Muse Spark %s: verify steps of %d of %d layers can take the fused path; layers per path: %s",
        SITE,
        paths.get(FUSED, 0),
        len(layers),
        paths,
    )


def _step_reason(
    layer: MuseSpark1xAttention, qkv: torch.Tensor, forward_batch: ForwardBatch
) -> Optional[str]:
    if not forward_batch.forward_mode.is_target_verify():
        return "mode"
    backend = get_attn_backend()
    if type(backend) is not _fa3_backend_type or backend.fa_impl_ver != 3:
        return "backend"
    if (
        backend.page_size != 1
        or backend.topk > 1
        or backend.use_mla
        or backend.fa_skip_kv_cache
        or backend.kv_cache_is_mxfp8
        or backend.local_attn_builder is not None
        or backend.kv_index_translator.is_translating
        or backend._kv_shard_pool is not None
        or get_memory().enable_unified_memory
    ):
        return "backend config"
    metadata = backend.forward_metadata
    if (
        forward_batch.dcp_kv_mask is not None
        or is_cp_active(forward_batch)
        or resolve_ragged_verify_layout(forward_batch) is not None
        or metadata.swa_spec_metadata is not None
        or metadata.image_token_ranges is not None
    ):
        return "batch layout"
    batch = metadata.cache_seqlens_int32.shape[0]
    if (
        metadata.max_seq_len_q != BLOCK
        or qkv.shape[0] != batch * BLOCK
        or not 0 < batch <= MAX_BATCH
        or qkv.dtype != torch.bfloat16
        or qkv.dim() != 2
        or qkv.shape[1] != QKV_WIDTH
        or metadata.cache_seqlens_int32.dtype != torch.int32
        or not metadata.cache_seqlens_int32.is_contiguous()
        or metadata.cache_seqlens_int32.device != qkv.device
    ):
        return "shape"
    if not qk_norm_lanes(qkv.shape[0]):
        return "norm layout"
    page_table, cache_loc = _kv_indices(layer, backend, forward_batch)
    if (
        page_table is None
        or cache_loc is None
        or page_table.dtype != torch.int32
        or not page_table.is_contiguous()
        or page_table.shape[0] != batch
        or page_table.device != qkv.device
        or page_table.data_ptr() % 16
        or cache_loc.dim() != 1
        or cache_loc.shape[0] < qkv.shape[0]
        or cache_loc.device != qkv.device
    ):
        return "kv indices"
    k_cache, v_cache = backend.token_to_kv_pool.get_kv_buffer(layer.layer_idx)
    for cache in (k_cache, v_cache):
        if (
            cache.dtype != torch.float8_e4m3fn
            or not cache.is_contiguous()
            or cache.device != qkv.device
            or cache.data_ptr() % 16
            or tuple(cache.shape[1:]) != (NUM_KV_HEADS, HEAD_DIM)
        ):
            return "kv cache"
    return None


def _kv_indices(
    layer: MuseSpark1xAttention, backend, forward_batch: ForwardBatch
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    metadata = backend.forward_metadata
    if layer.attn.sliding_window_size > -1 and backend.use_sliding_window_kv_pool:
        return metadata.swa_page_table, metadata.swa_out_cache_loc
    return metadata.page_table, forward_batch.out_cache_loc


def fused_verify_attention(
    layer: MuseSpark1xAttention,
    positions: torch.Tensor,
    qkv: torch.Tensor,
    forward_batch: ForwardBatch,
) -> Optional[torch.Tensor]:
    """The block's output ahead of o_proj, or None to run stock's path."""
    reason = layer.fused_verify_attn_reason or _step_reason(layer, qkv, forward_batch)
    if reason is not None:
        if reason != "mode":
            _verify_fused[qkv.shape[0]] = False
        note_path(SITE, f"stock ({reason})", qkv.shape[0])
        return None
    backend = get_attn_backend()
    page_table, cache_loc = _kv_indices(layer, backend, forward_batch)
    k_cache, v_cache = backend.token_to_kv_pool.get_kv_buffer(layer.layer_idx)
    unit = _unit_scales[str(qkv.device)]
    sliding = layer.attn.sliding_window_size > -1
    window = layer.attn.sliding_window_size + 1 if sliding else 0
    kind = "sliding window" if sliding else "full attention"
    note_path(SITE, f"{FUSED}, {kind}", qkv.shape[0])
    _verify_fused.setdefault(qkv.shape[0], True)
    return attn_x_forward(
        qkv=qkv,
        cache_seqlens=backend.forward_metadata.cache_seqlens_int32,
        cache_loc=cache_loc[: qkv.shape[0]].to(torch.int64),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        k_scale=unit,
        v_scale=unit,
        positions=positions if sliding else None,
        cos_sin_cache=layer.rotary_emb.cos_sin_cache if sliding else None,
        window=window,
        softmax_scale=layer.attn.scaling,
        tree=None if tree_words is None else tree_words[: qkv.shape[0] // BLOCK],
    )
