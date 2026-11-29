"""DFLASH draft KV on the target's sliding-window (SWA) slots.

An all-sliding-window draft reads, for a block starting at position p, only
keys at positions >= p - window_left (bidirectional or causal: same left
reach). The target's verify block starts at the same p and its SWA layers read
back as far, so the target's SWA retention, prefix matching and host transfers
already keep everything the draft reads. With a draft window no wider than the
target's, the draft K/V therefore lives in a pool indexed by the target's SWA
slots: one entry per SWA slot, freed, evicted and kept on the host tier (a
sidecar of the SWA host pool) with the target's rows. Every row the draft reads
is unchanged. Credit: the same placement is proposed in sgl-project/sglang
#46116 and #48785 (open); this implementation was written from this tree's SWA
pool, allocator map and HiCache SWA sidecar (#30393), not from their code.
Switch: SGLANG_DFLASH_DRAFT_KV_ON_SWA (default on, proven configuration only).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool, unwrap_write_loc
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

logger = logging.getLogger(__name__)


def draft_window_left(draft_hf_config: Any) -> Optional[int]:
    """window_left (HF window - 1) if every draft layer is sliding, else None."""
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_attention_sliding_window_size,
        get_dflash_layer_types,
    )

    try:
        layer_types = get_dflash_layer_types(draft_hf_config)
        if not layer_types or any(t != "sliding_attention" for t in layer_types):
            return None
        window = get_dflash_attention_sliding_window_size(draft_hf_config)
    except (ValueError, AssertionError):
        return None
    return None if window is None or window < 0 else int(window)


def _on_cuda() -> bool:
    from sglang.srt.platforms import current_platform

    return current_platform.is_cuda()


def _plain_mha_pool_class() -> bool:
    """Whether the builder would give the draft the plain multi-head pool."""
    from sglang.srt.platforms import current_platform
    from sglang.srt.runtime_context import get_memory, get_schedule

    return (
        current_platform.get_kv_pool_cls(kind="mha") is None
        and not get_memory().enable_page_major_kv_layout
        and not get_schedule().prefill_only_disable_kv_cache
    )


_SPECIAL_KV_DTYPES = ("mxfp8", "fp4", "nvfp4", "fp4_e2m1", "fp4_mx_block16")
_PLAIN_TARGET_DTYPES = (torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2)
_PLAIN_DRAFT_DTYPES = (torch.bfloat16, torch.float16)


def resolve_draft_kv_dtype(draft_model_config: Any) -> Optional[torch.dtype]:
    """The draft worker's resolved KV dtype, or None."""
    from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
    from sglang.srt.runtime_context import get_model, get_spec

    try:
        _, dtype = configure_kv_cache_dtype(
            server_args_kv_cache_dtype=get_model().kv_cache_dtype,
            speculative_draft_kv_cache_dtype=get_spec().speculative_draft_kv_cache_dtype,
            model=None,
            model_dtype=draft_model_config.dtype,
            is_draft_worker=True,
            is_dflash=True,
            speculative_draft_attention_backend=get_spec().speculative_draft_attention_backend,
        )
    except Exception:  # noqa: BLE001
        return None
    return dtype


def decline_reason(
    *,
    target_model_config: Any,
    draft_model_config: Any,
    target_sliding_window_size: Optional[int],
    draft_attn_tp_size: int,
    target_kv_dtype: Optional[torch.dtype] = None,
    draft_kv_dtype: Optional[torch.dtype] = None,
    page_size: int = 1,
) -> Optional[str]:
    """None for the proven configuration (a positive list), else why not."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import (
        get_disagg,
        get_memory,
        get_model,
        get_parallel,
        get_spec,
    )

    if not envs.SGLANG_DFLASH_DRAFT_KV_ON_SWA.get():
        return "SGLANG_DFLASH_DRAFT_KV_ON_SWA=0"
    if not _on_cuda():
        return "not a CUDA platform"
    spec = get_spec()
    if not spec.speculative_algorithm or str(spec.speculative_algorithm).upper() != "DFLASH":
        return "the speculative algorithm is not DFLASH"
    if spec.speculative_draft_window_size is not None:
        return "--speculative-draft-window-size keeps its own compact draft view"
    if spec.speculative_draft_kv_cache_dtype is not None:
        return "an explicit draft KV cache dtype"
    if str(get_model().kv_cache_dtype).lower() in _SPECIAL_KV_DTYPES:
        return "a block-scaled or FP4 KV cache"
    if target_kv_dtype not in _PLAIN_TARGET_DTYPES:
        return f"the target KV cache resolves to {target_kv_dtype}"
    if draft_kv_dtype not in _PLAIN_DRAFT_DTYPES:
        return f"the draft KV cache resolves to {draft_kv_dtype}"
    if int(page_size) != 1:
        return "a page size above one is not covered"
    if get_disagg().disaggregation_mode != "null":
        return "PD disaggregation transfers no draft window"
    memory = get_memory()
    if getattr(memory, "hicache_storage_backend", None) is not None:
        return "a storage backend behind the host tier"
    if getattr(memory, "enable_unified_cache_external_linker", False):
        return "the unified cache's external linker"
    if memory.enable_unified_memory:
        return "unified memory places drafts itself"
    if memory.enable_hisparse:
        return "HiSparse addresses the draft through its own logical space"
    if memory.disable_radix_cache:
        return "without the radix cache the SWA pool is sized per request"
    parallel = get_parallel()
    if (
        parallel.attn_dp_enabled
        or parallel.attn_dcp_size > 1
        or parallel.attn_cp_size > 1
        or parallel.pp_size > 1
    ):
        return "DP / DCP / CP attention or pipeline parallelism"
    if getattr(parallel, "enable_kv_cache_sharding", False):
        return "KV cache sharding"
    if int(draft_attn_tp_size) != int(parallel.attn_tp_size):
        return "the draft's attention TP size differs from the target's"
    if not _plain_mha_pool_class():
        return "the pool builder would not choose the plain multi-head pool"
    if not getattr(target_model_config, "is_hybrid_swa", False):
        return "the target has no sliding-window KV pool"
    if not getattr(target_model_config, "full_attention_layer_ids", None):
        # an all-window target's allocator has no full->SWA map
        return "the target has no full-attention layers"
    if (
        getattr(target_model_config, "is_deepseek_v4_arch", False)
        or getattr(target_model_config, "is_hybrid_swa_compress", False)
        or getattr(target_model_config, "attention_arch", None) is not None
        and str(getattr(target_model_config, "attention_arch")).endswith("MLA")
    ):
        return "the target's SWA pool is not the plain multi-head pool"
    if target_sliding_window_size is None or target_sliding_window_size < 0:
        return "the target declares no sliding window"
    if draft_model_config is None:
        return "no draft config"
    draft_window = draft_window_left(draft_model_config.hf_config)
    if draft_window is None:
        return "not every draft layer is sliding-window with a known window"
    if draft_window > int(target_sliding_window_size):
        return (
            f"the draft window {draft_window} exceeds the target's "
            f"{target_sliding_window_size}"
        )
    return None


def log_decision(role: str, reason: Optional[str]) -> None:
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().tp_rank != 0:
        return
    if reason is None:
        logger.info(
            "DFLASH draft KV on the target's SWA slots (%s): on; the draft pool "
            "is sized and freed with the target's sliding-window pool.",
            role,
        )
    else:
        logger.info("DFLASH draft KV keeps a full-space pool (%s): %s.", role, reason)


class DFlashDraftSWAKVPool(SWAKVPool):
    """All draft layers on the SWA side, read through the target's full->SWA
    map; full-space write locations are translated here. The full side holds
    no layer, so post-capture backing is the SWA side's."""

    @property
    def post_capture_active(self) -> bool:
        return self.swa_kv_pool.post_capture_active

    @property
    def post_capture_backed_bytes(self) -> int:
        return self.swa_kv_pool.post_capture_backed_bytes

    def finalize_backing(self, config) -> None:
        self.swa_kv_pool._finalize_backing_tokens(config.swa_max_total_num_tokens)
        self.size = int(config.full_max_total_num_tokens)
        self.size_swa = int(config.swa_max_total_num_tokens)

    def _swa(self, loc: torch.Tensor) -> torch.Tensor:
        assert self.full_to_swa_index_mapping is not None, (
            "DFLASH draft SWA pool used before the target's mapping was registered"
        )
        return self.full_to_swa_index_mapping[loc]

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
    ):
        loc, swa_loc, _ = unwrap_write_loc(loc_info)
        if swa_loc is None:
            loc_info = KVWriteLoc(loc, swa_loc=self._swa(loc), physical=True)
        super().set_kv_buffer(layer, loc_info, cache_k, cache_v, k_scale, v_scale)

    def set_kv_buffer_prefix_valid(
        self,
        layer,
        loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
    ):
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        assert is_swa_layer
        pool: MHATokenToKVPool = self.swa_kv_pool
        if loc_2d.device != self.full_to_swa_index_mapping.device:
            loc_2d = loc_2d.to(self.full_to_swa_index_mapping.device, non_blocking=True)
        pool.set_kv_buffer_prefix_valid(
            None,
            self._swa(loc_2d.to(torch.int64)),
            commit_lens,
            cache_k,
            cache_v,
            k_scale,
            v_scale,
            layer_id_override=layer_id_pool,
        )
