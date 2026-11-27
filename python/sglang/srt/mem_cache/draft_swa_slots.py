"""DFLASH draft KV on the target's sliding-window slots."""

from __future__ import annotations

import logging
from typing import Any, Optional

from sglang.srt.runtime_context import (
    attention_backends,
    get_disagg,
    get_memory,
    get_model,
    get_parallel,
    get_schedule,
    get_spec,
)

logger = logging.getLogger(__name__)

# Backends that read a sliding-window pool through the full -> swa mapping, in a captured graph too.
SWA_SLOT_DRAFT_BACKENDS = frozenset({"fa3", "fa4"})


def draft_swa_slots_decline(
    *,
    spec_algorithm,
    target_is_hybrid_swa: bool,
    target_window: Optional[int],
    draft_hf_config: Any,
) -> Optional[str]:
    """Why the DFLASH draft keeps a full-length pool, or None when it uses the
    target's SWA slots. Pure config, so the target and draft builders agree."""
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_attention_sliding_window_size,
        get_dflash_layer_types,
    )
    from sglang.srt.speculative.draft_worker_common import (
        resolve_draft_worker_attention_backend,
    )

    if not spec_algorithm.is_dflash_family():
        return "not a DFLASH draft"
    if not target_is_hybrid_swa or target_window is None or target_window < 0:
        return "target has no sliding-window pool"
    memory, disagg, spec = get_memory(), get_disagg(), get_spec()
    if memory.enable_hierarchical_cache:
        return "hierarchical cache"
    if memory.enable_unified_memory:
        return "unified memory"
    if memory.enable_unified_cache_external_linker:
        return "unified cache external linker"
    if memory.enable_page_major_kv_layout:
        return "page-major KV layout"
    if get_parallel().enable_kv_cache_sharding:
        return "KV cache sharding"
    if disagg.disaggregation_mode != "null":
        return "disaggregation"
    if disagg.enable_pdmux:
        return "PDMux"
    if disagg.disaggregation_decode_retraction_backup == "host_pool":
        return "host-pool retraction backup"
    if get_parallel().attn_dcp_size > 1:
        return "DCP"
    if spec.speculative_draft_window_size is not None:
        return "compact draft window"
    if get_model().kv_cache_dtype in ("mxfp8", "nvfp4", "fp4_mx_block16"):
        return "block-scaled KV dtype"
    if get_schedule().prefill_only_disable_kv_cache:
        return "--prefill-only-disable-kv-cache"
    # A non-FA target (trtllm_mha) lets the scheduler free SWA slots before the
    # prefill's draft KV write reads the mapping.
    if any(
        b is not None and b not in SWA_SLOT_DRAFT_BACKENDS for b in attention_backends()
    ):
        return "target attention backend is not fa3/fa4"
    backend = resolve_draft_worker_attention_backend()
    if backend not in SWA_SLOT_DRAFT_BACKENDS:
        return f"draft attention backend {backend!r} is not fa3/fa4"
    try:
        layer_types = get_dflash_layer_types(draft_hf_config)
        draft_window = get_dflash_attention_sliding_window_size(draft_hf_config)
    except Exception as e:  # noqa: BLE001
        return f"unreadable draft config ({e})"
    if not layer_types or any(t != "sliding_attention" for t in layer_types):
        return "draft has a full-attention layer"
    if draft_window is None or draft_window < 0 or draft_window > target_window:
        return f"draft window {draft_window} > target's {target_window}"
    return None


def bind_draft_pool_to_swa_slots(token_to_kv_pool, target_allocator) -> None:
    """Index the draft pool through the target's live full -> swa mapping."""
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

    assert type(target_allocator) is SWATokenToKVPoolAllocator, type(
        target_allocator
    ).__name__
    assert not target_allocator.swa_req_ring
    swa_pool = token_to_kv_pool.swa_kv_pool
    assert swa_pool.size >= target_allocator.size_swa, (
        swa_pool.size,
        target_allocator.size_swa,
    )
    token_to_kv_pool.register_mapping(target_allocator.full_to_swa_index_mapping)
    if get_parallel().tp_rank == 0:
        logger.info(
            "DFLASH draft KV on the target's SWA slots: %d rows, %d full tokens, %.2f GB",
            swa_pool.size,
            target_allocator.size_full,
            token_to_kv_pool.mem_usage,
        )


def draft_write_pool(token_to_kv_pool, target_allocator):
    if target_allocator is not None and target_allocator.dflash_draft_on_swa_slots:
        return token_to_kv_pool.swa_kv_pool
    return token_to_kv_pool
