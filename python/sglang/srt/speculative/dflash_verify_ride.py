"""DFLASH verify blocks riding a prefill forward (--speculative-dflash-verify-in-prefill).

A DFLASH verify of a request is an extend of its draft block over its cached
prefix. When a prefill batch runs while other requests are decoding, their next
verify blocks become the last rows of its forward: one target forward serves
both batches instead of two that each read the whole model. The decode batch
keeps its DFLASH step around that forward (draft before; accept, publish, draft
KV after), and its rows their own attention call and KV write
(`FlashAttentionBackend.forward`).
"""

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocation_sizing import get_prompt_lookup_verify_tokens
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode


def verify_can_ride(prefill_batch, running_batch, block_size: int, max_num_tokens: int):
    """Whether ``running_batch``'s next verify may ride ``prefill_batch``'s
    forward. State-only: every TP rank's scheduler decides the same. The
    forward stays a plain text extend within the prefill token budget; a batch
    that needs more of it keeps the separate verify step."""
    p, r = prefill_batch, running_batch
    # A request's rows of the step: one block, or a prompt-lookup chain.
    rows = max(block_size, get_prompt_lookup_verify_tokens()) * r.batch_size()
    return (
        not r.is_empty()
        and p.forward_mode == ForwardMode.EXTEND
        and p.extend_num_tokens + rows <= max_num_tokens
        and not (p.is_prefill_only or r.is_prefill_only)
        and not (p.return_logprob or p.return_hidden_states)
        and not (p.has_grammar or r.has_grammar)
        and p.input_embeds is None
        and p.replace_embeds is None
        and p.mamba_track_indices is None
        and p.beam_tail is None
        and r.beam_tail is None
        and not any(mm is not None for mm in p.multimodal_inputs or ())
        and all(req.beam_group is None for req in r.reqs)
    )


class VerifyRideForward:
    """Stands in for a prefill batch's target forward: runs the riding decode
    batch's step (``batch.verify_ride``) with `_forward` as its target verify,
    and returns the prefill batch's result with that step's attached."""

    def __init__(self, target_worker):
        self.worker = target_worker

    def __call__(self, batch, *, capture_hidden_mode, **_):
        self.batch, self.capture_hidden_mode = batch, capture_hidden_mode
        ride, batch.verify_ride = batch.verify_ride, None
        ride_result = ride(self._forward)
        output, self.batch, self.output = self.output, None, None
        output.verify_ride_result = ride_result
        return output

    def _forward(self, *, forward_batch: ForwardBatch, **_) -> GenerationBatchResult:
        """The prefill batch's extend forward with ``forward_batch``'s verify
        blocks as its last rows: their tokens, positions and slots. Attention
        and the logits processor take the rest from ``verify_ride``."""
        batch, worker, verify = self.batch, self.worker, forward_batch
        joint = ForwardBatch.init_new(
            batch,
            worker.model_runner,
            capture_hidden_mode=self.capture_hidden_mode,
            return_hidden_states_before_norm=False,
        )
        n = joint.input_ids.shape[0]
        joint.input_ids = torch.cat([joint.input_ids, verify.input_ids])
        joint.positions = torch.cat(
            [joint.positions, verify.positions.to(joint.positions)]
        )
        joint.out_cache_loc = torch.cat(
            [joint.out_cache_loc, verify.out_cache_loc.to(joint.out_cache_loc)]
        )
        joint.verify_ride = verify
        joint._init_num_token_non_padded(
            device=verify.input_ids.device, is_draft_worker=False
        )

        worker.set_hicache_consumer(batch.hicache_consumer_index)
        output = worker.forward_batch_generation(
            batch=None, forward_batch=joint, is_verify=True, return_kv_loc_plan=True
        )
        logits_output = output.logits_output
        hidden_states = logits_output.hidden_states
        logits_output.hidden_states = hidden_states[:n]
        # The prefill batch's own tail, as its lone forward ends.
        output.next_token_ids = worker.model_runner.sample(logits_output, joint)
        self.output = output
        ride_logits, verify.ride_logits = verify.ride_logits, None
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=ride_logits, hidden_states=hidden_states[n:]
            ),
            can_run_cuda_graph=output.can_run_cuda_graph,
        )
