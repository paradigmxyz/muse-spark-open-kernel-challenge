"""Routes a Muse Spark attention layer's target-verify step to the fused Hopper kernels.

One fused kernel replaces the QK norm, RoPE, KV-cache write, FA3 attention
and the gated output norm of a verify block (8 draft tokens per request) when
a BF16 model runs the FA3 backend on an FP8 E4M3 cache of page size 1 with the
TP-sharded geometry the kernels are built for (2 KV heads per rank, 8 query
heads per KV head, head dim 64). Everything else, including the prefill and
decode modes, FA4 and a forced fused-op backend other than JIT, stays on the
stock path.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.ops.attention.muse_spark_verify_attention import (
    DRAFT_TOKENS,
    HEAD_DIM,
    MIN_BATCH,
    NUM_KV_HEADS,
    WINDOW,
    log2_softmax_scale,
    max_batch,
    new_full_workspace,
    new_sliding_slots,
    supports_device,
    verify_attention_full,
    verify_attention_sliding,
)
from sglang.kernels.spec import KernelBackend
from sglang.srt.environ import envs
from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.runtime_context import get_memory


class _DeviceBuffers:
    """The kernels' self-resetting scratch of one device, shared by every layer."""

    def __init__(self, num_kv_heads: int, device: torch.device):
        self.sliding_slots = new_sliding_slots(num_kv_heads, device)
        self.full_workspace, self.full_counters = new_full_workspace(num_kv_heads, device)


_BUFFERS: dict[tuple[int, int], _DeviceBuffers] = {}


def _device_buffers(num_kv_heads: int, device: torch.device) -> _DeviceBuffers:
    key = (device.index, num_kv_heads)
    if key not in _BUFFERS:
        _BUFFERS[key] = _DeviceBuffers(num_kv_heads, device)
    return _BUFFERS[key]


class MuseSparkVerifyAttention:
    """The fused verify attention of one layer; `forward` runs only when `eligible` said so."""

    def __init__(
        self,
        *,
        attn: RadixAttention,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        qk_norm_eps: float,
        o_norm_eps: float,
        cos_sin_cache: Optional[torch.Tensor],
    ):
        self._attn = attn
        self._sliding = attn.sliding_window_size >= 0
        self._cos_sin_cache = cos_sin_cache
        self._sm_scale_log2 = log2_softmax_scale(attn.scaling)
        self._qk_norm_eps = qk_norm_eps
        self._o_norm_eps = o_norm_eps
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
        geometry_ok = (
            head_dim == HEAD_DIM
            and num_kv_heads == NUM_KV_HEADS
            and num_q_heads == 8 * num_kv_heads
            and (not self._sliding or attn.sliding_window_size + 1 == WINDOW)
            and (self._sliding == (cos_sin_cache is not None))
            and (
                cos_sin_cache is None
                or (cos_sin_cache.dtype == torch.float32 and cos_sin_cache.shape[-1] == HEAD_DIM)
            )
        )
        self._layer_ok = (
            envs.SGLANG_ENABLE_MUSE_SPARK_VERIFY_ATTENTION.get()
            and geometry_ok
            and device is not None
            and supports_device(device)
        )
        # Allocated here, before any CUDA-graph capture; the kernels leave them ready for the next call.
        self._buffers = _device_buffers(num_kv_heads, device) if self._layer_ok else None
        self._max_batch = max_batch(device) if self._layer_ok else 0
        # The runtime's attention backend and pool exist only after the model is built.
        self._runtime_ok: Optional[bool] = None

    def eligible(self, forward_batch: ForwardBatch, qkv: torch.Tensor) -> bool:
        if not self._layer_ok or not forward_batch.forward_mode.is_target_verify():
            return False
        # The kernels read BF16 projections; a forced backend other than JIT asks
        # for the unfused QK norm and norm-gate ops, as the fused MoE honours it.
        if qkv.dtype != torch.bfloat16 or get_fused_op_backend() not in (None, KernelBackend.JIT):
            return False
        if not MIN_BATCH <= forward_batch.batch_size <= self._max_batch:
            return False
        spec_info = forward_batch.spec_info
        if spec_info is None or spec_info.ragged_verify_layout is not None:
            return False
        if self._runtime_ok is None:
            self._runtime_ok = self._resolve_runtime(forward_batch)
        return (
            self._runtime_ok
            and forward_batch.dcp_kv_mask is None
            and not is_cp_active(forward_batch)
        )

    def _resolve_runtime(self, forward_batch: ForwardBatch) -> bool:
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )

        backend = get_attn_backend()
        pool = get_token_to_kv_pool()
        # FA3 only: FA4 keeps the query in the model dtype, where these kernels use FP8 E4M3.
        return (
            type(backend) is FlashAttentionBackend
            and backend.fa_impl_ver == 3
            and backend.topk <= 1
            and backend.page_size == 1
            and backend.speculative_num_draft_tokens == DRAFT_TOKENS
            and backend.kv_cache_dtype == torch.float8_e4m3fn
            and not backend.kv_index_translator.is_translating
            and get_kv_shard_pool(pool) is None
            and not get_memory().enable_unified_memory
            and not self._attn.is_cross_attention
            and self._attn.k_scale is None
            and self._attn.v_scale is None
            and forward_batch.positions.dtype == torch.int64
            and forward_batch.out_cache_loc.dtype == torch.int64
        )

    def forward(self, qkv: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor:
        backend = get_attn_backend()
        metadata = backend.forward_metadata
        pool = get_token_to_kv_pool()
        k_cache, v_cache = pool.get_kv_buffer(self._attn.layer_id)
        if self._sliding and backend.use_sliding_window_kv_pool:
            page_table = metadata.swa_page_table
            if page_table is None:
                page_table = pool.translate_loc_from_full_to_swa(metadata.page_table).to(torch.int32)
            cache_loc = metadata.swa_out_cache_loc
        else:
            page_table = metadata.page_table
            cache_loc = forward_batch.out_cache_loc
        if self._sliding:
            return verify_attention_sliding(
                qkv,
                forward_batch.positions,
                cache_loc,
                metadata.cache_seqlens_int32,
                k_cache,
                v_cache,
                page_table,
                self._cos_sin_cache,
                self._buffers.sliding_slots,
                sm_scale_log2=self._sm_scale_log2,
                qk_norm_eps=self._qk_norm_eps,
                o_norm_eps=self._o_norm_eps,
            )
        return verify_attention_full(
            qkv,
            cache_loc,
            metadata.cache_seqlens_int32,
            k_cache,
            v_cache,
            page_table,
            self._buffers.full_workspace,
            self._buffers.full_counters,
            sm_scale_log2=self._sm_scale_log2,
            qk_norm_eps=self._qk_norm_eps,
            o_norm_eps=self._o_norm_eps,
        )
