"""Which rows of a prefill batch's layer-stack output are read after the stack.

The logits processor reads each request's last row unless the batch asks for
more: prompt logprobs, full hidden states, scoring positions or pooled output.
A batch not shown here to read only those rows counts as reading every row.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.debug_utils.dumper import dumper
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.runtime_context import get_exec, get_observability, get_parallel


def observes_every_row() -> bool:
    """Debug tensor dumps and forward hooks see every row of a module's output."""
    observability = get_observability()
    return (
        observability.debug_tensor_dump_output_folder is not None
        or bool(observability.forward_hooks)
        or dumper.may_enable
    )


def reads_beyond_last_rows(
    forward_batch: ForwardBatch, *, num_tokens: int, full_capture_stores_taps: bool
) -> Optional[str]:
    """Why rows other than each request's last one may be read; None if none are.

    ``full_capture_stores_taps``: FULL hidden capture stores the DFLASH taps of
    earlier layers, not the final rows (the logits processor's aux branch).
    """
    batch = forward_batch
    if batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
        return "forward mode"
    # Logits of a padded idle rank are read on every row, as in decode.
    if batch._original_forward_mode == ForwardMode.IDLE:
        return "idle rank"
    spec = batch.spec_algorithm
    if spec is not None and not (spec.is_none() or spec.is_dflash()):
        return "speculative algorithm"
    if (
        batch.token_indices_to_pool is not None
        or batch.multi_item_delimiter_indices is not None
    ):
        return "scoring positions"
    if (
        batch.return_pooled_hidden_states
        or batch.dimensions is not None
        or batch.decision_layouts is not None
    ):
        return "pooled output"
    if batch.return_hidden_states_before_norm:
        return "hidden states before norm"
    if batch.contains_mm_inputs():
        return "multimodal inputs"
    capture = batch.capture_hidden_mode
    if capture is None or (capture.is_full() and not full_capture_stores_taps):
        return "hidden state capture"
    lens = batch.extend_seq_lens_cpu
    if (
        lens is None
        or len(lens) != batch.batch_size
        or min(lens, default=0) < 1
        or sum(lens) != num_tokens
    ):
        return "extend lengths"
    if batch.return_logprob:
        starts = batch.extend_logprob_start_lens_cpu
        # A start before a request's last row asks for logprobs of earlier rows.
        if (
            starts is None
            or len(starts) != len(lens)
            or any(s < n - 1 for s, n in zip(starts, lens))
        ):
            return "prompt logprobs"
    return None


def fill_read_row_mask(
    mask: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    num_tokens: int,
    last_rows_only: bool,
    rows: Optional[torch.Tensor] = None,
) -> None:
    """Mark the rows read in ``mask`` (one replay bucket); padding rows stay False."""
    if last_rows_only:
        mask.zero_()
        # The logits processor's own last-row indices, from the same device lengths.
        if rows is None:
            rows = torch.cumsum(input=forward_batch.extend_seq_lens, dim=0) - 1
        mask[rows] = True
    else:
        mask[:num_tokens].fill_(True)
        mask[num_tokens:].zero_()


def attention_read_rows_layer_id(*, model_runner, layer_model) -> Optional[int]:
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.models.muse_spark import MuseSparkModel
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    parallel = get_parallel()
    if (
        type(layer_model) is not MuseSparkModel
        or type(model_runner.attn_backend) is not FlashAttentionBackend
        or parallel.attn_cp_size != 1
        or parallel.attn_dcp_size != 1
        or parallel.attn_dp_enabled
        or parallel.pp_size != 1
        or model_runner.is_draft_worker
        or model_runner.enable_elastic_ep
        or model_runner.msprobe_debugger is not None
        or model_runner.canary_manager is not None
        or get_global_experts_capturer() is not None
        or get_exec().moe.expert_distribution_recorder_mode is not None
    ):
        return None
    last = layer_model.layers[-1]
    if (
        last.mlp.sp_dispatcher is not None
        or last.mlp.use_megamoe
        or last.self_attn.attn.sliding_window_size != -1
    ):
        return None
    return last.self_attn.attn.layer_id
