"""Prompt lookup stands aside on the first decode step after a prefill or extend.

There its key is the prompt's end plus the first generated token, and chat
templates repeat the assistant header every turn, so a match would propose an
earlier turn's reply. That step verifies the DFlash drafter's own block, as
DFlash without prompt lookup does; later steps use prompt lookup.
"""

import torch


def record_prefill_end(worker, batch) -> None:
    """Record each request's sequence length by pool slot on every prefill or extend."""
    ends = worker.__dict__.get("_prompt_lookup_prefill_ends")
    if ends is None:
        slots = worker.model_runner.req_to_token_pool.req_to_token.shape[0]
        ends = torch.zeros(
            slots, dtype=batch.seq_lens.dtype, device=batch.seq_lens.device
        )
        worker._prompt_lookup_prefill_ends = ends
    ends[batch.req_pool_indices] = batch.seq_lens


def after_first_step(worker, batch, prefix_lens):
    """Zero each lookup length at its recorded prefill end to suppress a match.

    Return ``prefix_lens`` for a missing table or a shape mismatch with the slot indices.
    """
    ends = worker.__dict__.get("_prompt_lookup_prefill_ends")
    if ends is None or prefix_lens.shape != batch.req_pool_indices.shape:
        return prefix_lens
    return prefix_lens.masked_fill(prefix_lens == ends[batch.req_pool_indices], 0)
