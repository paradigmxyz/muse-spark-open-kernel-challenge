"""Spec-aware mixed steps for DFlash v2 (``SGLANG_ENABLE_MUSE_SPARK_SPEC_MIXED``): each decode tail of a mixed step
verifies its block ``[bonus, d1..d{B-1}]`` as a causal extend at ``committed_len + i`` instead of riding as one
token."""

from __future__ import annotations

import logging
from collections import Counter
from typing import List, NamedTuple, Optional, Sequence, Union

import torch

logger = logging.getLogger(__name__)

class SpecMixedLimits(NamedTuple):
    """Bounds from the live server args (None = unbounded); a step outside them takes the stock path."""

    max_tail_rows: Optional[int]
    max_prefill_tokens: Optional[int]

    @classmethod
    def from_server(
        cls, *, max_running_requests: Optional[int], chunked_prefill_size: Optional[int]
    ) -> "SpecMixedLimits":
        def bound(value):
            return int(value) if value is not None and int(value) > 0 else None

        return cls(max_tail_rows=bound(max_running_requests), max_prefill_tokens=bound(chunked_prefill_size))

FALLBACK_DISABLED = "disabled"
FALLBACK_NO_TAILS = "no_tails"
FALLBACK_SAMPLED = "not_all_greedy"
FALLBACK_LOGPROB = "logprob"
FALLBACK_GRAMMAR = "grammar"
FALLBACK_TOO_MANY_TAILS = "tails_over_cap"
FALLBACK_PREFILL_TOO_LONG = "prefill_over_cap"
FALLBACK_DP_ATTENTION = "dp_attention"
FALLBACK_GUARD_TRIPPED = "guard_tripped"
FALLBACK_PRECHECK = "precheck"
FALLBACK_RETURNS = "returns"  # sampling-mask / hidden-state returns: one row per request in stock


def fallback_reason(
    *,
    enabled: bool,
    n_tail: int,
    n_prefill_tokens: int,
    all_greedy: bool,
    return_logprob: bool,
    has_grammar: bool,
    attn_dp: bool,
    limits: SpecMixedLimits,
) -> Optional[str]:
    """None when this mixed step runs spec-aware, else the reason it takes the stock 1-token-tail path."""
    if not enabled:
        return FALLBACK_DISABLED
    if n_tail == 0:
        return FALLBACK_NO_TAILS
    if attn_dp:
        return FALLBACK_DP_ATTENTION
    if not all_greedy:
        return FALLBACK_SAMPLED
    if return_logprob:
        return FALLBACK_LOGPROB
    if has_grammar:
        return FALLBACK_GRAMMAR
    if limits.max_tail_rows is not None and n_tail > limits.max_tail_rows:
        return FALLBACK_TOO_MANY_TAILS
    if limits.max_prefill_tokens is not None and n_prefill_tokens > limits.max_prefill_tokens:
        return FALLBACK_PREFILL_TOO_LONG
    return None


class TailExpansion(NamedTuple):
    input_ids: torch.Tensor
    out_cache_loc: torch.Tensor
    seq_lens: torch.Tensor
    seq_lens_cpu: Optional[torch.Tensor]
    extend_lens: List[int]
    extend_num_tokens: int


def expand_tails(
    *,
    input_ids: torch.Tensor,
    out_cache_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: Optional[torch.Tensor],
    extend_lens: Sequence[int],
    draft_tokens: torch.Tensor,
    tail_cache_loc_2d: torch.Tensor,
) -> TailExpansion:
    """Grow the last ``n_tail`` one-token rows (bonus last) into ``[n_tail, B]`` verify blocks."""
    n_tail, block = draft_tokens.shape
    assert tail_cache_loc_2d.shape == draft_tokens.shape
    assert all(length == 1 for length in extend_lens[-n_tail:]), "tails must enter as 1-token rows"
    n_prefill_tokens = input_ids.shape[0] - n_tail
    grow = block - 1
    new_seq_lens = seq_lens.clone()
    new_seq_lens[-n_tail:] += grow
    new_seq_lens_cpu = None
    if seq_lens_cpu is not None:
        new_seq_lens_cpu = seq_lens_cpu.clone()
        new_seq_lens_cpu[-n_tail:] += grow
    new_extend_lens = list(extend_lens[:-n_tail]) + [block] * n_tail
    return TailExpansion(
        input_ids=torch.cat([input_ids[:n_prefill_tokens], draft_tokens.reshape(-1).to(input_ids.dtype)]),
        out_cache_loc=torch.cat(
            [out_cache_loc[:n_prefill_tokens], tail_cache_loc_2d.reshape(-1).to(out_cache_loc.dtype)]
        ),
        seq_lens=new_seq_lens,
        seq_lens_cpu=new_seq_lens_cpu,
        extend_lens=new_extend_lens,
        extend_num_tokens=sum(new_extend_lens),
    )


def kept_token_indices(*, extend_lens: Sequence[int], n_tail: int, block_size: int) -> torch.Tensor:
    """Logit rows to keep: each prefill row's last token, then every tail block position, row-major."""
    lens = torch.tensor(list(extend_lens), dtype=torch.int64)
    ends = torch.cumsum(lens, dim=0)
    n_prefill = len(extend_lens) - n_tail
    prefill_last = ends[:n_prefill] - 1
    tail_starts = ends[n_prefill:] - block_size
    tail_all = (tail_starts.unsqueeze(1) + torch.arange(block_size, dtype=torch.int64)).reshape(-1)
    return torch.cat([prefill_last, tail_all])


def mixed_result_token_ids(prefill_next: torch.Tensor, tail_out_tokens: torch.Tensor) -> torch.Tensor:
    """The result's ``next_token_ids`` layout (see the module docstring)."""
    return torch.cat([prefill_next.reshape(-1), tail_out_tokens.reshape(-1).to(prefill_next.dtype)])


def per_row_tokens(
    *, next_token_ids: Sequence[int], accept_lens: Sequence[int], n_rows: int, block_size: int
) -> List[Union[int, List[int]]]:
    """Inverse of the result layout on the scheduler side: one int per prefill row, the accepted run per tail."""
    n_tail = len(accept_lens)
    n_prefill = n_rows - n_tail
    assert len(next_token_ids) == n_prefill + n_tail * block_size
    rows: List[Union[int, List[int]]] = list(next_token_ids[:n_prefill])
    for i, accept in enumerate(accept_lens):
        start = n_prefill + i * block_size
        rows.append(list(next_token_ids[start : start + accept]))
    return rows


class _TailBatchView(NamedTuple):
    """The ScheduleBatch fields ``_draft_block`` reads, restricted to the decode tails."""

    seq_lens: torch.Tensor
    req_pool_indices: torch.Tensor
    seq_lens_cpu: Optional[torch.Tensor]
    reqs: list
    can_run_decode_cuda_graph: bool
    sampling_info: object
    has_grammar: bool


class _TailDraftInputView(NamedTuple):
    bonus_tokens: torch.Tensor
    nxt_kv_lens_cpu: Optional[torch.Tensor]
    nxt_kv_lens_sum: Optional[int]


def _worker_fallback_reason(worker, batch) -> Optional[str]:
    """Worker features the first version does not carry through a mixed step."""
    from sglang.srt.runtime_context import get_exec

    if get_exec().features.enable_encoder_swa_bounded_replay:
        return "encoder_swa_replay"
    if worker.target_worker.model_runner.prefill_aware_swa:
        # Its MIXED path marks every extend position as prefill, which would cover a tail's uncommitted drafts.
        return "prefill_aware_swa"
    if worker.lilicorr is not None or worker._is_domino:
        return "draft_variant"
    if worker.selector is not None and not worker._spec_mixed_selector_ok:
        return "selector_selftest"  # the load-time tail-draft self-test did not pass on every rank
    if not worker._can_skip_verify_logits(batch, batch.sampling_info):
        return "sampling_features"
    if batch.input_embeds is not None:
        return "input_embeds"
    return None


def run_spec_mixed_step(worker, batch, *, on_publish, stats: "SpecMixedStats"):
    """Spec-aware MIXED step, or None for the stock path; tails enter with ``seq_len = committed + 1``."""
    import copy

    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, compute_position
    from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
    from sglang.srt.runtime_context import get_parallel

    if not batch.forward_mode.is_mixed() or not batch.decoding_reqs:
        return None
    if stats.disabled:
        stats.record_fallback(FALLBACK_GUARD_TRIPPED)
        return None
    n_tail = len(batch.decoding_reqs)
    n_rows = len(batch.reqs)
    n_prefill = n_rows - n_tail
    n_prefill_tokens = int(sum(batch.extend_lens[:n_prefill]))
    reason = fallback_reason(
        enabled=worker._spec_mixed_enabled,
        n_tail=n_tail,
        n_prefill_tokens=n_prefill_tokens,
        all_greedy=batch.sampling_info is None or bool(batch.sampling_info.is_all_greedy),
        return_logprob=bool(batch.return_logprob),
        has_grammar=bool(batch.has_grammar),
        attn_dp=get_parallel().attn_dp_enabled,
        limits=worker._spec_mixed_limits,
    ) or _worker_fallback_reason(worker, batch) or (
        FALLBACK_RETURNS if getattr(batch, "return_hidden_states", False) or any(getattr(r, "return_sampling_mask", False) for r in batch.reqs)
        else None)
    if reason is None:
        from sglang.srt.managers import muse_hold_pack
        try:
            ok = _precheck(batch, n_rows, n_tail, n_prefill_tokens, block=int(worker.block_size))
        except muse_hold_pack.LOGIC as e:  # pre-collective, replicated inputs: every rank raises together
            muse_hold_pack.trip("precheck", e)
            ok = False
        reason = None if ok else FALLBACK_PRECHECK
    if reason is not None:
        stats.record_fallback(reason)
        return None

    worker._wait_for_fused_hicache_load(batch)
    worker.target_worker.set_hicache_consumer(batch.hicache_consumer_index)
    block = int(worker.block_size)

    tail_seq_lens_cpu = None if batch.seq_lens_cpu is None else batch.seq_lens_cpu[n_prefill:] - 1
    tail_view = _TailBatchView(
        seq_lens=batch.seq_lens[n_prefill:] - 1,
        req_pool_indices=batch.req_pool_indices[n_prefill:],
        seq_lens_cpu=tail_seq_lens_cpu,
        reqs=batch.reqs[n_prefill:],
        can_run_decode_cuda_graph=False,
        # Greedy-only step: None keeps the draft's per-row params at bs=n_tail (the batch's span every row).
        sampling_info=None,
        has_grammar=False,
    )
    tail_input = _TailDraftInputView(
        bonus_tokens=batch.input_ids[-n_tail:], nxt_kv_lens_cpu=None, nxt_kv_lens_sum=None
    )
    ph = STATS.phase_events(worker)
    drafted = worker._draft_block(batch=tail_view, draft_input=tail_input)
    if ph:
        ph[1].record()

    grown = expand_tails(
        input_ids=batch.input_ids,
        out_cache_loc=batch.out_cache_loc,
        seq_lens=batch.seq_lens,
        seq_lens_cpu=batch.seq_lens_cpu,
        extend_lens=batch.extend_lens,
        draft_tokens=drafted.draft_tokens,
        tail_cache_loc_2d=drafted.verify_out_cache_loc_2d,
    )
    fwd_batch = copy.copy(batch)  # the scheduler keeps its own view of this batch
    fwd_batch.input_ids = grown.input_ids
    fwd_batch.out_cache_loc = grown.out_cache_loc
    fwd_batch.seq_lens = grown.seq_lens
    fwd_batch.seq_lens_cpu = grown.seq_lens_cpu
    if grown.seq_lens_cpu is not None:
        fwd_batch.seq_lens_sum = int(grown.seq_lens_cpu.sum())
    elif batch.seq_lens_sum is not None:
        fwd_batch.seq_lens_sum = batch.seq_lens_sum + n_tail * (block - 1)
    fwd_batch.extend_lens = grown.extend_lens
    fwd_batch.extend_num_tokens = grown.extend_num_tokens
    if batch.extend_logprob_start_lens is not None:
        fwd_batch.extend_logprob_start_lens = list(batch.extend_logprob_start_lens[:n_prefill]) + [block] * n_tail
    if batch.orig_seq_lens is not None:
        orig = batch.orig_seq_lens.clone()
        orig[n_prefill:] += block - 1
        fwd_batch.orig_seq_lens = orig
    forward_batch = ForwardBatch.init_new(
        fwd_batch,
        worker.target_worker.model_runner,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        return_hidden_states_before_norm=False,
    )
    forward_batch.spec_mixed_keep_index = kept_token_indices(
        extend_lens=grown.extend_lens, n_tail=n_tail, block_size=block
    ).to(batch.input_ids.device, non_blocking=True)
    from sglang.srt.managers import muse_hold_pack
    rows = n_prefill_tokens + n_tail * block
    muse_hold_pack.MIXR[0] = n_prefill == 1 and _in_range(rows, _caps(worker.target_worker.model_runner))  # gate-replayed buckets only
    try:  # a finally, never a catch (a rank-local catch past a collective hangs TP); the scheduler also clears MIXR every step
        target_out = worker.target_worker.forward_batch_generation(
            batch=None, forward_batch=forward_batch, is_verify=True, return_kv_loc_plan=True
        )
    finally:
        muse_hold_pack.MIXR[0] = False
    if ph:
        ph[2].record()
        STATS.replayed = bool(getattr(target_out, "can_run_cuda_graph", False))
    logits_output = target_out.logits_output
    target_kv_plan, target_out.kv_loc_plan = target_out.kv_loc_plan, None

    logits = logits_output.next_token_logits
    lp = worker._target_logits_processor
    if lp is not None and lp.is_deferred_shard(logits):
        predict = lp.deferred_argmax(logits)
        logits_output.next_token_logits = None
    else:
        predict = torch.argmax(logits, dim=-1)
        worker._tp_sync.sync(SpecTpSyncSite.DFLASH_TARGET, predict)
    prefill_next, tail_predict = predict[:n_prefill], predict[n_prefill:]

    _, commit_lens, bonus, out_tokens, tail_new_seq_lens = worker._accept_block(
        candidates=drafted.draft_tokens,
        next_token_logits=None,
        sampling_info=batch.sampling_info,
        draft_input=tail_input,
        prefix_lens=drafted.prefix_lens,
        bs=n_tail,
        target_predict=tail_predict,
        predict_replicated=True,
    )
    if tail_new_seq_lens is None:
        tail_new_seq_lens = drafted.prefix_lens + commit_lens.to(drafted.prefix_lens.dtype)
    new_seq_lens = torch.cat([batch.seq_lens[:n_prefill], tail_new_seq_lens.to(batch.seq_lens.dtype)])

    if worker._ngram is not None:
        # Enqueued before publishing, which can let the scheduler release or reuse the slot.
        worker._ngram.commit(
            out_tokens=out_tokens,
            commit_lens=commit_lens,
            prefix_lens=drafted.prefix_lens,
            req_pool_indices=tail_view.req_pool_indices,
        )
    if on_publish is not None:
        on_publish(new_seq_lens)

    n_hidden = n_prefill_tokens + n_tail * block  # replay may pad the hidden rows to the bucket
    if logits_output.hidden_states is not None:
        assert logits_output.hidden_states.shape[0] >= n_hidden, (logits_output.hidden_states.shape, n_hidden)
        logits_output.hidden_states = logits_output.hidden_states[:n_hidden]
    _append_draft_kv(
        worker=worker,
        batch=batch,
        hidden=logits_output.hidden_states,
        target_kv_plan=target_kv_plan,
        drafted=drafted,
        commit_lens=commit_lens,
        n_prefill=n_prefill,
        n_prefill_tokens=n_prefill_tokens,
        compute_position=compute_position,
    )
    logits_output.hidden_states = None
    if worker._ngram is not None and n_prefill:
        worker._ngram.fill_prompts(
            reqs=batch.reqs[:n_prefill],
            prefix_lens=batch.prefix_lens[:n_prefill],
            extend_lens=batch.extend_lens[:n_prefill],
        )

    target_out.next_token_ids = mixed_result_token_ids(prefill_next, out_tokens)
    target_out.accept_lens = commit_lens
    target_out.new_seq_lens = new_seq_lens
    target_out.next_draft_input = make_draft_input_v2(
        bonus_tokens=torch.cat([prefill_next.reshape(-1), bonus.reshape(-1).to(prefill_next.dtype)]),
        new_seq_lens=new_seq_lens,
    )
    stats.active_steps += 1
    stats.tail_rows += n_tail
    if ph:
        ph[3].record()
        STATS.ph.append((ph, n_tail, n_prefill_tokens, STATS.replayed))
    return target_out


def _caps(model_runner) -> list:
    STATS.caps = sorted(getattr(getattr(model_runner, "prefill_cuda_graph_runner", None), "capture_num_tokens", None) or [])
    return STATS.caps


def _in_range(rows, caps) -> bool:  # rows' replay bucket lies inside the buckets the gate replayed (raw rows when no buckets)
    lo, hi = STATS.replay
    b = lambda n: next((c for c in caps if c >= n), n)  # noqa: E731
    return lo <= hi and b(lo) <= b(rows) <= b(hi)


def mixing_live(running_bs) -> bool:
    return not STATS.disabled and running_bs <= STATS.mix_bs


def mix_ok(*, n_prefill, prefill_tokens, running_bs, block, model_runner) -> bool:
    """Scheduler side, replicated metadata: mix this prefill with the running decoders? Burst chunks (> the largest replay bucket)
    always do (the gate's burst leg times them); a later-turn-sized step only if it will replay (one prefill row, gate-seen bucket)."""
    if not mixing_live(running_bs):
        return False
    caps, rows = _caps(model_runner), prefill_tokens + running_bs * block
    if rows > (caps[-1] if caps else 2048):
        return bool(STATS.burst)  # burst chunk: only if the gate's burst leg passed
    return n_prefill == 1 and _in_range(rows, caps)


def _ctx_cols(batch) -> int:
    rt = getattr(getattr(batch, "req_to_token_pool", None), "req_to_token", None)
    return int(rt.shape[1]) if rt is not None else 1 << 62


def _precheck(batch, n_rows, n_tail, n_prefill_tokens, block=1) -> bool:
    """V1SAFE: every input-driven raise of the step, checked BEFORE its first TP collective (_draft_block) on replicated
    scheduler metadata only, so all ranks take the same branch (a False is the stock path). After this: no raise from
    inputs, and no try/except (a rank-local catch past a collective hangs the others)."""
    n = n_prefill_tokens + n_tail
    return (n_rows > n_tail and len(batch.extend_lens) == n_rows and all(int(x) == 1 for x in batch.extend_lens[-n_tail:])
            and int(batch.input_ids.shape[0]) == n and int(batch.out_cache_loc.shape[0]) == n
            and all(r is d for r, d in zip(batch.reqs[-n_tail:], batch.decoding_reqs))
            and all(r.kv.kv_allocated_len >= r.kv.kv_committed_len + 2 * block for r in batch.decoding_reqs)  # stock's 2 x block reserve
            and max(r.kv.kv_committed_len for r in batch.decoding_reqs) + 2 * block <= _ctx_cols(batch))  # no write past the context end


def _append_draft_kv(
    *, worker, batch, hidden, target_kv_plan, drafted, commit_lens, n_prefill, n_prefill_tokens, compute_position
) -> None:
    """Target hidden states into the draft KV: every new prefill token, and each tail's committed run."""
    if hidden is None:
        raise RuntimeError("DFLASH spec-mixed step requires target hidden states, but got None.")
    device = hidden.device
    if n_prefill:
        ctx_lens = torch.tensor(batch.extend_lens[:n_prefill], dtype=torch.int32, device=device)
        prefix = torch.tensor(batch.prefix_lens[:n_prefill], dtype=torch.int32, device=device)
        positions, _ = compute_position(
            worker.model_runner.prefill_attention_backend_str, prefix, ctx_lens, n_prefill_tokens
        )
        worker._append_target_hidden_to_draft_kv_by_loc(
            target_hidden=hidden[:n_prefill_tokens],
            cache_loc=worker._draft_write_ids(target_kv_plan)[:n_prefill_tokens],
            positions=positions,
            extend_lens=ctx_lens,
        )
    tail_loc = worker._draft_write_ids(drafted.kv_loc_plan)
    worker._append_target_hidden_to_draft_kv_by_loc(
        target_hidden=hidden[n_prefill_tokens:],
        cache_loc=tail_loc,
        cache_loc_2d=tail_loc.view(drafted.verify_out_cache_loc_2d.shape),
        positions=drafted.positions,
        commit_lens=commit_lens,
    )


class SpecMixedStats:
    """Fallback / active counters (tests) and the guard that turns spec-aware mixed steps off for the process."""

    def __init__(self):
        self.active_steps = self.tail_rows = 0
        self.fallbacks: Counter = Counter()
        self.disabled = False
        self.ph, self.replayed = [], False  # boot-bounded phase split (rank 0): events draft / target / accept + ingest
        self.replay, self.mix_bs = (0, 1 << 30), 1 << 30  # per-instance open (tests); the global STATS is closed below

    def phase_events(self, worker):  # rank 0 only, never during capture; no try in this module (rank-local catches hang TP)
        if len(self.ph) >= 128 or not torch.cuda.is_available() or getattr(worker, "_target_tp_rank", 1) != 0:
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        ev[0].record()
        return ev

    def phases(self):
        out = []
        for ev, n_tail, n_pf, rep in self.ph:
            if ev[3].query():
                out.append((round(ev[0].elapsed_time(ev[1]), 2), round(ev[1].elapsed_time(ev[2]), 2), round(ev[2].elapsed_time(ev[3]), 2), n_tail, n_pf, rep))
        return out

    def trip(self, reason: str) -> None:
        if not self.disabled:
            self.disabled = True
            logger.warning("DFLASH spec-mixed DISABLED by guard: %s", reason)
            from sglang.srt.layers.muse_spark.muse_spark_xray import record

            record("spec-mixed", f"OFF guard: {reason}"[:80])

    def record_fallback(self, reason: str) -> None:
        if reason not in (FALLBACK_DISABLED, FALLBACK_NO_TAILS):
            self.fallbacks[reason] += 1

    def check_tail_commit(self, *, committed_len: int, allocated_len: int) -> None:
        """Scheduler-side invariant: a tail never commits past the spec window reserved for it."""
        if committed_len > allocated_len:
            self.trip(f"tail committed {committed_len} > allocated {allocated_len}")


STATS = SpecMixedStats()
STATS.disabled, STATS.replay, STATS.mix_bs, STATS.caps, STATS.burst = True, (0, -1), 0, [], 0  # fail-closed until the gate says ON
