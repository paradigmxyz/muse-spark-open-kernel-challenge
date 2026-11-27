"""Running DFLASH requests that verify a full draft block inside a mixed prefill batch.

The mixed batch lays out its prefill rows first and then one tail of ``tail_len``
tokens per running request ([pending token, drafts...]); a single target forward
scores both, and the worker samples the prefill rows and verifies the tails.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


def mixed_verify_eligible(batch: ScheduleBatch) -> bool:
    """Whether every row of ``batch`` samples plainly: the mixed verify samples prefill
    rows with the bare sampler and has no grammar, logprob, penalty or LoRA path."""
    info = batch.sampling_info
    penalizer = info.penalizer_orchestrator
    return not (
        batch.has_grammar
        or batch.return_logprob
        or batch.return_hidden_states
        or info.has_custom_logit_processor
        or info.has_watermark_candidates
        or info.logit_bias is not None
        or info.sampling_mask_batch_indices is not None
        or (penalizer is not None and penalizer.is_required)
        or any(
            req.lora_id is not None or req.beam_group is not None for req in batch.reqs
        )
    )


def mixed_logits_indices(
    extend_lens: List[int], num_tails: int, tail_len: int
) -> List[int]:
    """Rows of a mixed forward that need logits, in batch order: the last row of each
    prefill segment, then every row of each tail (the last ``num_tails`` segments)."""
    num_prefill = len(extend_lens) - num_tails
    indices = []
    end = 0
    for extend_len in extend_lens[:num_prefill]:
        end += extend_len
        indices.append(end - 1)
    indices.extend(range(end, end + num_tails * tail_len))
    return indices
