"""Mixed verify: the running batch's speculative verify blocks ride a prefill
batch's target forward as extra extend rows, so a prefill no longer stalls the
running requests for one forward."""

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.runtime_context import get_spec


def allows_mixed_verify(
    new_batch: ScheduleBatch, running_batch: ScheduleBatch, *, max_tokens: int
) -> bool:
    if max_tokens == 0 or running_batch.is_empty() or running_batch.is_prefill_only:
        return False
    if (
        new_batch.return_logprob
        or running_batch.return_logprob
        or new_batch.has_grammar
        or running_batch.has_grammar
        # ScheduleBatch.with_verify_rows appends plain token rows only.
        or new_batch.input_embeds is not None
        or new_batch.mamba_track_indices is not None
    ):
        return False
    num_verify_tokens = (
        get_spec().speculative_num_draft_tokens * running_batch.batch_size()
    )
    return new_batch.extend_num_tokens + num_verify_tokens <= max_tokens
