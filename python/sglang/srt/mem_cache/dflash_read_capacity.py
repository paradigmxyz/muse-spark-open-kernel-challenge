"""One allocation-time capability for the ordinary Muse DFlash2 read view."""
import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_context, get_disagg, get_memory, get_parallel, get_schedule, get_spec,
    process_model_config,
)
from sglang.srt.utils.common import get_device_capability


def resolve_dflash_read_prefix_capacity(runner):
    """Return a prefix capacity, never a replacement for logical context."""
    if not envs.SGLANG_DFLASH_BOUNDED_READ_METADATA.get() or not runner.is_draft_worker:
        return None
    spec = get_spec()
    memory = get_memory()
    parallel = get_parallel()
    target = get_context().config_bag("parallel")
    disagg = get_disagg()
    config = runner.model_config
    model = runner.model
    if (
        not runner.spec_algorithm.is_dflash()
        or spec.speculative_draft_window_size != 2048
        or spec.speculative_num_draft_tokens != 8 or spec.speculative_eagle_topk != 1
        or runner.draft_attention_backend != "fa4"
        or runner.dtype != torch.bfloat16 or runner.kv_cache_dtype != torch.bfloat16
        or not str(runner.device).startswith("cuda") or runner.page_size != 1
        or runner.req_to_token_pool is not None
        or runner.is_hybrid_swa or runner.is_hybrid_swa_compress or runner.use_mla_backend
        or runner.prefill_aware_swa or runner.attention_chunk_size is not None
        or config.is_encoder_decoder or config.is_local_attention_model
        or config.context_len < 2056
        or memory.enable_unified_memory or memory.enable_page_major_kv_layout
        or parallel.enable_kv_cache_sharding
        or get_schedule().prefill_only_disable_kv_cache
        or disagg.disaggregation_mode != "null" or disagg.enable_pd_role_switch or disagg.enable_pdmux
        or process_model_config().hf_config.architectures != ["MuseSparkForConditionalGeneration"]
        or type(model).__module__ != "sglang.srt.models.dflash"
        or type(model).__name__ != "DFlash2DraftModel"
        or config.hf_config.architectures != ["DFlash2DraftModel"]
        or config.hf_text_config.num_hidden_layers != 5 or len(model.layers) != 5
        or model.block_size != 8
    ):
        return None
    for layout in (target, parallel):
        if (
            layout.tp_size != 8 or layout.attn_tp_size != 8
            or layout.dp_size != 1 or layout.attn_dp_size != 1 or layout.attn_dp_enabled
            or layout.attn_cp_size != 1 or layout.dcp_size != 1 or layout.pp_size != 1
            or layout.enable_prefill_cp or layout.enable_layernorm_sp
        ):
            return None
    for layer in model.layers:
        attention = layer.self_attn
        radix = attention.attn
        if (
            attention.sliding_window_size != 2047 or radix.sliding_window_size != 2047
            or radix.attn_type.value != "encoder_only" or radix.is_cross_attention
            or radix.head_dim != 128 or radix.tp_k_head_num != 1
        ):
            return None
    return 2048 if get_device_capability() == (9, 0) else None
