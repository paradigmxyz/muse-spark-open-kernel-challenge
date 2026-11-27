from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.attention import muse_spark_gated_attention as jit_attn
from sglang.srt.environ import envs
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.runtime_context import get_memory
from sglang.srt.utils.common import get_device_capability, is_cuda

VERIFY_TOKENS = 8
_TREE_ROWS = 512
_tree_buffers: dict = {}


def verify_tree_buffer(device: torch.device) -> torch.Tensor:
    """Persistent [rows, 16] uint8 verify tree (ancestor mask per slot, then depth per slot), chain-initialized.

    Graph captures bake its address, whichever of the attention or the DFLASH worker touches it first.
    """
    buf = _tree_buffers.get(device)
    if buf is None:
        chain = [(2 << j) - 1 for j in range(VERIFY_TOKENS)] + list(range(VERIFY_TOKENS))
        buf = _tree_buffers[device] = torch.tensor([chain] * _TREE_ROWS, dtype=torch.uint8, device=device)
    return buf


class _TreeState:
    # Set when any target-verify layer bypasses the JIT kernel; a tree verify is then unsafe for this process.
    fallback_seen = False


def note_verify_fallback() -> None:
    _TreeState.fallback_seen = True


def tree_verify_safe() -> bool:
    return not _TreeState.fallback_seen


class MuseSparkJitAttention:

    def __init__(
        self,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        window: int,
        use_rope: bool,
        qk_scale_factor: float,
    ):
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.window = window
        self.use_rope = use_rope
        self.qk_scale_factor = qk_scale_factor
        self.sm_scale = head_dim**-0.5

    @classmethod
    def maybe_create(
        cls,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        norm_eps: float,
        window: int,
        use_rope: bool,
        qk_scale_factor: float,
    ) -> Optional[MuseSparkJitAttention]:
        if not (
            envs.SGLANG_ENABLE_MUSE_SPARK_JIT_ATTENTION.get()
            and is_cuda()
            and get_device_capability() == (9, 0)
            and norm_eps == jit_attn.NORM_EPS
            and head_dim == jit_attn.HEAD_DIM
            and num_q_heads == 8 * num_kv_heads
            and num_kv_heads % 2 == 0
        ):
            return None
        return cls(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            window=window,
            use_rope=use_rope,
            qk_scale_factor=qk_scale_factor,
        )

    def forward(
        self,
        qkv: torch.Tensor,
        *,
        attn: RadixAttention,
        forward_batch: ForwardBatch,
        cos_sin_cache: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        backend = get_attn_backend()
        if not self._covers(qkv=qkv, attn=attn, forward_batch=forward_batch, backend=backend):
            return None
        if self.use_rope and (cos_sin_cache is None or not jit_attn.rope_table_supported(cos_sin_cache)):
            return None
        metadata = backend.forward_metadata
        pool = get_token_to_kv_pool()
        k_cache, v_cache = pool.get_kv_buffer(attn.layer_id)
        if not _rows_contiguous(k_cache, v_cache, num_kv_heads=self.num_kv_heads):
            return None
        page_table, cache_loc = self._step_cache_rows(
            attn=attn, forward_batch=forward_batch, backend=backend, pool=pool
        )
        if not page_table.is_contiguous():
            return None
        return jit_attn.muse_gated_attention(
            qkv,
            _cached_lens(forward_batch=forward_batch, metadata=metadata),
            cache_loc,
            k_cache,
            v_cache,
            page_table,
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            q_len=VERIFY_TOKENS,
            page_size=1,
            window=self.window,
            cos_sin_cache=cos_sin_cache if self.use_rope else None,
            qk_scale_factor=self.qk_scale_factor,
            sm_scale=self.sm_scale,
            tree=(
                verify_tree_buffer(qkv.device)[: forward_batch.batch_size]
                if envs.SGLANG_DFLASH_TREE.get() and forward_batch.batch_size <= _TREE_ROWS
                else None
            ),
        )

    def _covers(self, *, qkv, attn: RadixAttention, forward_batch: ForwardBatch, backend) -> bool:
        if not (
            forward_batch.forward_mode.is_target_verify()
            and isinstance(backend, FlashAttentionBackend)
            and backend.topk <= 1
            and backend.speculative_num_draft_tokens == VERIFY_TOKENS
            and backend.page_size == 1
            and backend.kv_cache_dtype == torch.float8_e4m3fn
            and not backend.fa_skip_kv_cache
            and not backend.kv_index_translator.is_translating
            and backend.local_attn_builder is None
            and backend.forward_metadata.swa_spec_metadata is None
            and not get_memory().enable_unified_memory
            and not is_cp_active(forward_batch)
            and forward_batch.dcp_kv_mask is None
            and attn.k_scale is None
            and attn.v_scale is None
            and qkv.dim() == 2
            and qkv.shape[0] == forward_batch.batch_size * VERIFY_TOKENS
        ):
            return False
        if getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None:
            return False
        return jit_attn.supports(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=jit_attn.HEAD_DIM,
            q_len=VERIFY_TOKENS,
            batch=forward_batch.batch_size,
            page_size=1,
        )

    def _step_cache_rows(
        self, *, attn: RadixAttention, forward_batch: ForwardBatch, backend, pool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        metadata = backend.forward_metadata
        write = KVWriteLoc.for_layer(forward_batch, attn, swa_loc=metadata.swa_out_cache_loc)
        if self.window and backend.use_sliding_window_kv_pool:
            page_table = metadata.swa_page_table
            if page_table is None:
                page_table = pool.translate_loc_from_full_to_swa(metadata.page_table).to(torch.int32)
            cache_loc = write.swa_loc
        else:
            page_table = metadata.page_table
            cache_loc = write.loc
        if cache_loc.dtype != torch.int64:
            cache_loc = cache_loc.to(torch.int64)
        return page_table, cache_loc


def _rows_contiguous(k_cache: torch.Tensor, v_cache: torch.Tensor, *, num_kv_heads: int) -> bool:
    shape = (num_kv_heads, jit_attn.HEAD_DIM)
    return all(
        buf.dim() == 3 and tuple(buf.shape[1:]) == shape and buf.is_contiguous() and buf.element_size() == 1
        for buf in (k_cache, v_cache)
    )


def _cached_lens(*, forward_batch: ForwardBatch, metadata) -> torch.Tensor:
    if forward_batch.seq_lens.dtype == torch.int32:
        return forward_batch.seq_lens
    return metadata.cache_seqlens_int32 - VERIFY_TOKENS


__all__ = ["MuseSparkJitAttention", "VERIFY_TOKENS"]
