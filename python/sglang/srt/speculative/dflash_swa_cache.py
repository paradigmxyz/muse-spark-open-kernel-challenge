"""Opt-in static-pool placement for an all-sliding-window DFlash draft.

Source lead: sgl-project/sglang#48785 (Apache-2.0). This pinned-baseline
FA4 prototype uses KVLocPlan and the existing SWA HiCache sidecar builder.
Storage addresses follow the target SWA allocator; K/V contents and precision
remain private to the released drafter. Unified pools and disaggregation need
separate ownership/transfer protocols and are deliberately rejected here.
"""

def all_swa_dflash_requested(*, is_draft_model, config, requested=False):
    if not requested:
        return False
    if not is_draft_model:
        return False
    if not set(config.architectures or ()).intersection(
        {"DFlashDraftModel", "DFlash2DraftModel"}
    ):
        raise ValueError("--speculative-dflash-kv-on-target-swa requires a DFLASH draft")
    kinds = getattr(config, "layer_types", None)
    layers = int(config.num_hidden_layers)
    window = getattr(config, "sliding_window", None)
    mode = getattr(config, "dflash_config", {}).get("attention_mode", "gqa")
    supported = (
        layers > 0
        and kinds is not None
        and len(kinds) == layers
        and all(kind == "sliding_attention" for kind in kinds)
        and window is not None
        and int(window) > 0
        and mode == "gqa"
    )
    if not supported:
        raise ValueError(
            "--speculative-dflash-kv-on-target-swa requires an all-sliding-window GQA draft"
        )
    return True


def validate_dflash_swa_request(*, algorithm, disable_hybrid_swa_memory):
    if algorithm != "DFLASH" or disable_hybrid_swa_memory:
        raise ValueError(
            "--speculative-dflash-kv-on-target-swa requires DFLASH and hybrid SWA memory"
        )


def validate_dflash_swa_placement(
    *, target_config, draft_window, draft_backend, memory, parallel, disagg, spec
):
    unsupported = []
    if not target_config.is_hybrid_swa or target_config.is_hybrid_swa_compress:
        unsupported.append("a plain hybrid-SWA target is required")
    if target_config.attention_arch.name != "MHA":
        unsupported.append("the target must use MHA")
    window = target_config.sliding_window_size
    if window is None or int(window) < int(draft_window):
        unsupported.append("the draft window exceeds the target window")
    if draft_backend != "fa4":
        unsupported.append("only the FA4 draft path is implemented")
    if memory.enable_unified_memory:
        unsupported.append("unified-memory ownership is not implemented")
    if memory.enable_unified_cache_external_linker:
        unsupported.append("external cache linkage is not implemented")
    if disagg.disaggregation_mode != "null":
        unsupported.append("disaggregated draft-window transfer is not implemented")
    if (
        parallel.attn_dp_enabled
        or parallel.attn_cp_size != 1
        or parallel.attn_dcp_size != 1
        or parallel.pp_size != 1
    ):
        unsupported.append("attention DP/CP/DCP and pipeline parallelism are unsupported")
    if spec.speculative_draft_window_size is not None:
        unsupported.append("compact draft windowing must be disabled")
    if unsupported:
        raise ValueError("DFLASH KV on target SWA: " + "; ".join(unsupported))
