from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sglang.srt.runtime_context import get_memory, get_model, get_parallel, get_spec

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)


def resolve_dflash_draft_cell_size(
    *,
    draft_model_config: ModelConfig,
    draft_num_layers: int,
    attn_tp_size: int,
) -> int | None:
    """Bytes/token the DFLASH draft KV pool will cost the target's pool budget.

    Resolved from the draft's own attention geometry and the KV dtype the draft
    worker will actually resolve. Returns None if anything is unresolvable,
    leaving callers on layer-count scaling.
    """
    from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
    from sglang.srt.speculative.dflash_utils import dflash_draft_cell_size_per_token

    try:
        _, draft_kv_cache_dtype = configure_kv_cache_dtype(
            server_args_kv_cache_dtype=get_model().kv_cache_dtype,
            speculative_draft_kv_cache_dtype=(
                get_spec().speculative_draft_kv_cache_dtype
            ),
            model=None,
            model_dtype=draft_model_config.dtype,
            is_draft_worker=True,
            is_dflash=True,
            speculative_draft_attention_backend=(
                get_spec().speculative_draft_attention_backend
            ),
        )
        return dflash_draft_cell_size_per_token(
            draft_model_config=draft_model_config,
            draft_num_layers=draft_num_layers,
            draft_kv_cache_dtype=draft_kv_cache_dtype,
            tp_size=attn_tp_size,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "Could not resolve DFLASH draft KV bytes/token (%s); falling back to "
            "layer-count scaling for the KV pool budget.",
            e,
        )
        return None


# Decided by the target's pool sizing and read by the draft's pool build: the same process, target first.
_draft_kv_on_swa = False


def dflash_draft_kv_on_swa() -> bool:
    return _draft_kv_on_swa


def decide_dflash_draft_kv_on_swa(kvc) -> bool:
    """Whether a DFLASH draft keeps its KV on the target's SWA slots (SGLANG_DFLASH_DRAFT_KV_ON_SWA): every draft
    layer is a sliding-window layer whose window fits the target's, so SWA eviction never frees a token the draft
    reads, and the draft costs its bytes per SWA token instead of per full token."""
    global _draft_kv_on_swa
    from sglang.srt.environ import envs
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_attention_sliding_window_size,
        get_dflash_layer_types,
    )

    if kvc.is_draft_worker:  # only the target's sizing decides
        return _draft_kv_on_swa
    _draft_kv_on_swa = False
    aux = kvc.spec_aux_config
    if not (
        envs.SGLANG_DFLASH_DRAFT_KV_ON_SWA.get()
        and kvc.spec_algorithm.is_dflash()
        and kvc.is_hybrid_swa
        and kvc.mambaish_config is None
        and not get_memory().enable_unified_memory
        and get_parallel().attn_dcp_size == 1
        and aux.draft_model_config is not None
    ):
        return False
    draft_cfg = aux.draft_model_config.hf_config
    layer_types = get_dflash_layer_types(draft_cfg) or ()
    draft_window = get_dflash_attention_sliding_window_size(draft_cfg)  # window_left: HF window - 1
    draft_window = None if draft_window is None else draft_window + 1
    target_window = getattr(kvc.model_config.hf_text_config, "sliding_window", None)
    _draft_kv_on_swa = bool(
        layer_types
        and len(layer_types) == int(aux.dflash_draft_num_layers or 0)
        and all(t == "sliding_attention" for t in layer_types)
        and draft_window is not None
        and target_window is not None
        and int(draft_window) <= int(target_window)
    )
    logger.info(
        "DFLASH draft KV on the target's SWA slots: %s (draft layers %s, draft window %s, target window %s)",
        _draft_kv_on_swa,
        list(layer_types),
        draft_window,
        target_window,
    )
    return _draft_kv_on_swa
