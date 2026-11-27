"""Window-only DFLASH KV sharing a static target SWA allocator's slot names."""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.memory_pool import (
    KVWriteLoc,
    unwrap_write_loc,
    write_loc_is_physical,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_disagg, get_memory, get_parallel, get_spec


def resolve_dflash_physical_swa(kvc) -> bool:
    """Resolve once before allocation; unsupported explicit requests fail closed."""
    if kvc.is_draft_worker:
        enabled = bool(
            kvc.memory_pool_config is not None
            and kvc.memory_pool_config.dflash_physical_swa
        )
        if enabled:
            from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

            allocator = kvc.token_to_kv_pool_allocator
            if not isinstance(allocator, SWATokenToKVPoolAllocator) or not isinstance(
                allocator.get_kvcache(), SWAKVPool
            ):
                raise ValueError(
                    "Physical DFLASH SWA requires the static target SWA allocator"
                )
            if kvc.kv_cache_dtype != torch.bfloat16:
                raise ValueError("Physical DFLASH SWA currently requires BF16 draft KV")
        return enabled
    if not get_spec().speculative_draft_physical_swa_cache:
        return False

    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.platforms import current_platform
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_attention_sliding_window_size,
        get_dflash_layer_types,
    )

    def require(condition, reason):
        if not condition:
            raise ValueError(f"--speculative-draft-physical-swa-cache: {reason}")

    require(kvc.spec_algorithm.is_dflash(), "only DFLASH is supported")
    require(current_platform.is_cuda(), "only CUDA is supported")
    require(
        kvc.is_hybrid_swa
        and kvc.mambaish_config is None
        and kvc.model_config.attention_arch == AttentionArch.MHA,
        "a hybrid-SWA MHA target is required",
    )
    require(
        bool(kvc.layer_info.full_attention_layer_ids)
        and bool(kvc.layer_info.swa_attention_layer_ids),
        "the target must contain both full and sliding attention layers",
    )
    require(
        kvc.dflash_draft_cell_size_per_token is not None
        and kvc.dflash_draft_cell_size_per_token > 0,
        "the draft KV byte geometry must be resolved before allocation",
    )
    require(
        not get_memory().enable_unified_memory, "unified-memory pools are not supported"
    )
    require(kvc.kv_shard_rank is None, "KV sharding is not supported")
    require(kvc.page_size == 1, "page size must be 1")
    require(
        kvc.attn_dp_size == kvc.pp_size == 1, "DP attention and PP are not supported"
    )
    require(
        get_parallel().attn_cp_size == get_parallel().attn_dcp_size == 1,
        "CP and DCP are not supported",
    )
    require(
        get_disagg().disaggregation_mode in (None, "null"),
        "disaggregation is not supported",
    )
    require(
        get_disagg().disaggregation_decode_retraction_backup is None,
        "CPU/host-pool retraction backing is not supported",
    )
    require(
        get_memory().hicache_storage_backend is None, "only L2 HiCache is supported"
    )
    require(
        not get_memory().enable_unified_cache_external_linker,
        "external cache linkers are not supported",
    )
    require(
        get_spec().speculative_draft_attention_backend == "fa4",
        "the explicit draft backend must be fa4",
    )
    draft = kvc.spec_aux_config.draft_model_config
    require(
        draft is not None,
        "the draft configuration must be available at target allocation",
    )
    require(draft.attention_arch == AttentionArch.MHA, "the draft must use MHA")
    require(draft.dtype == torch.bfloat16, "the draft compute dtype must be BF16")
    require(
        draft.head_dim == draft.v_head_dim, "asymmetric draft KV rows are not supported"
    )
    layer_types = get_dflash_layer_types(draft.hf_config)
    layers = kvc.spec_aux_config.dflash_draft_num_layers
    require(
        layer_types is not None
        and len(layer_types) == layers
        and all(kind == "sliding_attention" for kind in layer_types),
        "every draft layer must declare native sliding_attention",
    )
    if get_memory().enable_hierarchical_cache:
        require(
            layers <= kvc.layer_info.end_layer - kvc.layer_info.start_layer,
            "the draft depth must fit the target HiCache transfer stages",
        )
    window = get_dflash_attention_sliding_window_size(draft.hf_config)
    require(
        window is not None
        and kvc.sliding_window_size is not None
        and 0 <= window <= kvc.sliding_window_size,
        "the draft window must fit inside the target SWA retention window",
    )
    return True


class DFlashWindowKVPool(SWAKVPool):
    """Separate BF16 draft storage indexed by the target's physical SWA slots.

    The allocator, free/reuse, radix locks and HiCache slot ownership remain the
    target's. The normal SWA draft sidecar backs up these bytes with SWA indices.
    Direct materialization supplies physical SWA ids; attention supplies the
    normal KVWriteLoc full/SWA pair. No second translation is permitted here.
    """

    dflash_physical_swa = True

    def __init__(self, *, layer_ids, host_allocator, **kwargs):
        layer_ids = tuple(layer_ids)
        if kwargs["dtype"] != torch.bfloat16 or kwargs["page_size"] != 1:
            raise ValueError("DFlashWindowKVPool requires BF16 KV and page size 1")
        super().__init__(
            swa_attention_layer_ids=list(layer_ids),
            full_attention_layer_ids=[],
            **kwargs,
        )
        self.register_mapping(host_allocator.full_to_swa_index_mapping)

    def _physical_loc(self, loc_info):
        loc, swa_loc, _ = unwrap_write_loc(loc_info)
        if swa_loc is not None:
            return swa_loc
        if not write_loc_is_physical(loc_info):
            raise ValueError("Direct DFLASH window KV writes require physical SWA ids")
        return loc

    def set_kv_buffer(
        self, layer, loc_info, cache_k, cache_v, k_scale=1.0, v_scale=1.0
    ):
        layer_id, is_swa = self.layers_mapping[layer.layer_id]
        assert is_swa
        self.swa_kv_pool.set_kv_buffer(
            None,
            KVWriteLoc(self._physical_loc(loc_info), physical=True),
            cache_k,
            cache_v,
            k_scale,
            v_scale,
            layer_id_override=layer_id,
        )

    def set_kv_buffer_prefix_valid(
        self,
        layer,
        loc_2d,
        commit_lens,
        cache_k,
        cache_v,
        k_scale=1.0,
        v_scale=1.0,
    ):
        """loc_2d is already SWA-physical, selected by DFLASH's location plan."""
        layer_id, is_swa = self.layers_mapping[layer.layer_id]
        assert is_swa
        self.swa_kv_pool.set_kv_buffer_prefix_valid(
            None,
            loc_2d,
            commit_lens,
            cache_k,
            cache_v,
            k_scale,
            v_scale,
            layer_id_override=layer_id,
        )
