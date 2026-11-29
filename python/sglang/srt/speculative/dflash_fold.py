"""Fold: a prefill forward that also carries the running requests' DFLASH verify blocks.

While a prefill chunk (or a later turn's extend) runs, the running requests
otherwise wait for the whole forward. With the fold, the scheduler appends each
running request to the prefill batch as an extend row of one verify block (its
pending bonus token plus ``block_size - 1`` draft slots, at its committed
length). The batch stays EXTEND, so it keeps the prefill path (LayerNorm SP,
the breakable prefill graph). The DFLASH worker drafts those rows, runs one
target forward for all rows, samples the prefill rows and accepts the running
rows as its decode step would (`DFlashWorkerV2._forward_fold`).

Memory: the verify windows sit in the slots `prepare_for_decode` reserves for
the decode step anyway (2 blocks past the committed length), so the fold
allocates no KV. The token budget of the chunk shrinks by ``block_size`` per
running request.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Sequence

from sglang.srt.environ import envs
from sglang.srt.sampling.sampling_params import TOP_K_ALL

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)

# Architectures whose DFLASH serving the fold has been validated on.
FOLD_ARCHITECTURES = ("MuseSparkForConditionalGeneration",)


def resolve_fold_width(
    *,
    architectures: Sequence[str],
    spec_algorithm: SpeculativeAlgorithm,
    enable_overlap: bool,
    chunked_prefill_size,
    enable_mixed_chunk: bool,
    pp_size: int,
    attn_dp_enabled: bool,
    disaggregation_null: bool,
    encoder_swa_replay: bool,
    prefill_graph_full: bool,
    num_draft_tokens: int,
) -> int:
    """The verify-block width prefill batches carry, or 0 when the fold is off.

    The fold needs DFLASH under the overlap scheduler (it binds the carried
    rows to the published lengths at launch), chunked prefill, one pipeline
    stage, no attention DP, no disaggregation and no encoder SWA replay. The
    FULL prefill graph trims logits to one row per request, so it is excluded.
    Explicit --enable-mixed-chunk keeps its own one-token mixing instead. The
    architecture list also keeps out targets with mamba state (the fold does
    not run the verify-time mamba commit).
    """
    on = (
        envs.SGLANG_MUSE_FOLD.get()
        and any(a in FOLD_ARCHITECTURES for a in architectures)
        and spec_algorithm.is_dflash()
        and enable_overlap
        and chunked_prefill_size is not None
        and not enable_mixed_chunk
        and pp_size == 1
        and not attn_dp_enabled
        and disaggregation_null
        and not encoder_swa_replay
        and not prefill_graph_full
        and num_draft_tokens > 1
    )
    if not on:
        return 0
    logger.info(
        "Prefill forwards carry the running requests' DFLASH verify blocks "
        "(%d tokens per request).",
        num_draft_tokens,
    )
    return int(num_draft_tokens)


def _plain_sampling(batch: ScheduleBatch) -> bool:
    if batch.return_logprob or batch.has_grammar or batch.return_hidden_states:
        return False
    info = batch.sampling_info
    if info is None:
        return True
    orchestrator = info.penalizer_orchestrator
    return (
        info.logit_bias is None
        and not info.has_custom_logit_processor
        and info.sampling_mask_batch_indices is None
        and (orchestrator is None or not orchestrator.is_required)
        and not info.has_watermark_candidates  # slice_sampling_info keeps them whole
    )


def fold_batch_eligible(new_batch: ScheduleBatch, running_batch: ScheduleBatch) -> bool:
    """Whether `new_batch` may carry `running_batch`'s verify blocks.

    The carried rows accept through the decode path's plain sampling and the
    prefill rows sample on a row slice, so neither side may need logprobs,
    grammar, hidden states, logit bias, penalties, custom logit processors or
    sampling masks; embedding inputs and beam rows are excluded as for mixing.
    Anything else runs as today: the prefill alone, the running batch after it.
    """
    return (
        new_batch.input_embeds is None
        and _plain_sampling(new_batch)
        and _plain_sampling(running_batch)
        and all(
            r.beam_group is None and not r.return_sampling_mask
            for r in running_batch.reqs
        )
        and not any(r.return_sampling_mask for r in new_batch.reqs)
    )


def slice_sampling_info(
    info: SamplingBatchInfo, rows: slice, reqs: Sequence[Req]
) -> SamplingBatchInfo:
    """`info` restricted to `rows` (the requests `reqs`), for a batch that
    `fold_batch_eligible` admitted: no bias, penalties, grammar or masks."""

    def cut(t):
        return None if t is None else t[rows]

    params = [r.sampling_params for r in reqs]
    return dataclasses.replace(
        info,
        temperatures=cut(info.temperatures),
        top_ps=cut(info.top_ps),
        top_ks=cut(info.top_ks),
        min_ps=cut(info.min_ps),
        sampling_seed=cut(info.sampling_seed),
        rids_int=cut(info.rids_int),
        bootstrap_room_ids_int=cut(info.bootstrap_room_ids_int),
        acc_additive_penalties=cut(info.acc_additive_penalties),
        acc_scaling_penalties=cut(info.acc_scaling_penalties),
        penalizer_orchestrator=None,
        grammars=None,
        grammar_mask=None,
        is_all_greedy=all(p.top_k <= 1 for p in params),
        is_any_greedy=any(p.top_k <= 1 for p in params),
        need_top_p_sampling=any(p.top_p != 1.0 for p in params),
        need_top_k_sampling=any(p.top_k != TOP_K_ALL for p in params),
        need_min_p_sampling=any(p.min_p > 0 for p in params),
        npu_top_k_top_p_eligible=all(1 <= p.top_k <= 1024 for p in params),
    )
