import logging
import time
from typing import Callable, Optional, Sequence
logger = logging.getLogger(__name__)
TRACE = True
TRACE_INTERVAL_S = 5.0
MAX_PASS_GAP_S = 5.0
TOKEN_TARGET: Optional[int] = None
TOKEN_TARGET_MAX_HOLDS = 2
TOKEN_TARGET_MIN_RUNNING = 10
TOKEN_TARGET_SKIP_LONG = True
LONG_EXTEND_TOKENS = 8192
FREE_SLOTS: Optional[int] = None
FREE_SLOTS_MAX_HOLDS = 40
FREE_SLOTS_CAPPED_BY_WAITING = False
GROUP_ENABLED = True
GROUP_RESERVE_TOKENS = 8192
GROUP_CHUNK_CAP = 4096
GROUP_MAX_PROBES = 16
BUSY_CHUNK_CAP: Optional[int] = None
_EXTEND_MEAN_WEIGHT = 0.2
class _Interval:
    def __init__(self, *, start: float) -> None:
        self.start = start
        self.passes = self.pass_reqs = self.pass_tokens = self.pass_tokens_max = 0
        self.pass_age_sum = self.pass_age_max = 0.0
        self.fwd_sum = 0.0
        self.fwd_tokens = 0
        self.steps = self.running_sum = self.running_max = 0
        self.gap_sum = self.gap_max = 0.0
        self.stalled_steps = 0
        self.stalled_gap_sum = 0.0
        self.waiting_max = 0
        self.delays: dict = {}
        self.group_passes = self.group_reserved = 0
class SchedulerTrace:
    def __init__(self, *, enabled: bool, interval_s: float, emit: Callable[[str], None]) -> None:
        self._enabled = enabled
        self._interval_s = interval_s
        self._emit = emit
        self._interval: Optional[_Interval] = None
        self._last_step: Optional[float] = None
        self._prefill_since_step = False
        self._last_pass: Optional[tuple] = None
    def on_plan(self, *, now: float, batch, running_bs: int, waiting_len: int) -> None:
        if not self._enabled:
            return
        if self._interval is None:
            self._interval = _Interval(start=now)
        interval = self._interval
        interval.waiting_max = max(interval.waiting_max, waiting_len)
        self._close_last_pass(interval, now, idle=batch is None)
        if batch is None:
            self._last_step = None
            self._prefill_since_step = False
        elif batch.forward_mode.is_extend():
            self._on_prefill_pass(interval, batch, now)
        else:
            self._on_decode_step(interval, now, running_bs)
        if now - interval.start >= self._interval_s:
            self._flush(now)
    def on_delay(self, *, reason: str) -> None:
        if self._enabled and self._interval is not None:
            self._interval.delays[reason] = self._interval.delays.get(reason, 0) + 1
    def on_group(self, *, reserved: int) -> None:
        if self._enabled and self._interval is not None:
            self._interval.group_passes += 1
            self._interval.group_reserved += reserved
    def _on_prefill_pass(self, interval: _Interval, batch, now: float) -> None:
        tokens = batch.extend_num_tokens or 0
        interval.passes += 1
        interval.pass_reqs += len(batch.reqs)
        interval.pass_tokens += tokens
        interval.pass_tokens_max = max(interval.pass_tokens_max, tokens)
        age = oldest_age(batch.reqs, now)
        interval.pass_age_sum += age
        interval.pass_age_max = max(interval.pass_age_max, age)
        self._prefill_since_step = True
        self._last_pass = (now, tokens)
    def _close_last_pass(self, interval: _Interval, now: float, *, idle: bool) -> None:
        if self._last_pass is not None:
            started, tokens = self._last_pass
            if not idle and now - started < MAX_PASS_GAP_S:
                interval.fwd_sum += now - started
                interval.fwd_tokens += tokens
            self._last_pass = None
    def _on_decode_step(self, interval: _Interval, now: float, running_bs: int) -> None:
        interval.steps += 1
        interval.running_sum += running_bs
        interval.running_max = max(interval.running_max, running_bs)
        if self._last_step is not None:
            gap = now - self._last_step
            interval.gap_sum += gap
            interval.gap_max = max(interval.gap_max, gap)
            if self._prefill_since_step:
                interval.stalled_steps += 1
                interval.stalled_gap_sum += gap
        self._last_step = now
        self._prefill_since_step = False
    def _flush(self, now: float) -> None:
        interval, self._interval = self._interval, None
        if interval.passes or interval.steps or interval.delays:
            self._emit(self._format(interval, now - interval.start))
    @staticmethod
    def _format(i: _Interval, span: float) -> str:
        gaps = max(i.steps - 1, 1)
        plain_steps = max(gaps - i.stalled_steps, 1)
        plain_gap = (i.gap_sum - i.stalled_gap_sum) / plain_steps * 1e3
        stalled_gap = i.stalled_gap_sum / max(i.stalled_steps, 1) * 1e3
        return (
            f"[sched] {span:.1f}s prefill: passes={i.passes} reqs={i.pass_reqs} tokens={i.pass_tokens}"
            f" max={i.pass_tokens_max} fwd_ms_per_ktok={i.fwd_sum * 1e6 / max(i.fwd_tokens, 1):.1f}"
            f" oldest_age_ms mean={i.pass_age_sum / max(i.passes, 1) * 1e3:.0f}"
            f" max={i.pass_age_max * 1e3:.0f} | decode: steps={i.steps} gap_ms plain={plain_gap:.1f}"
            f" after_prefill={stalled_gap:.1f} (n={i.stalled_steps}) max={i.gap_max * 1e3:.0f}"
            f" | running mean={i.running_sum / max(i.steps, 1):.1f} max={i.running_max}"
            f" | waiting max={i.waiting_max} | delays={i.delays}"
            + (f" | group: passes={i.group_passes} reserved={i.group_reserved}" if i.group_passes else "")
        )
def oldest_age(reqs: Sequence, now: float) -> float:
    entries = [r.time_stats.wait_queue_entry_time for r in reqs if r.time_stats.wait_queue_entry_time > 0]
    return now - min(entries) if entries else 0.0
class AdmissionGate:
    def __init__(self, *, stock_delayer, log_enabled: bool) -> None:
        self._stock_delayer = stock_delayer
        self._extend_mean: Optional[float] = None
        self._holds: dict = {}
        self._failed = False
        self._group_failed = False
        self._trace_failed = False
        self.trace = SchedulerTrace(
            enabled=TRACE and log_enabled, interval_s=TRACE_INTERVAL_S, emit=logger.info
        )
        if log_enabled:
            logger.info(
                f"admission gate: grouping {'on' if GROUP_ENABLED else 'off'} (reserve {GROUP_RESERVE_TOKENS},"
                f" chunk <= {GROUP_CHUNK_CAP}); token target {TOKEN_TARGET} (holds {TOKEN_TARGET_MAX_HOLDS},"
                f" min running {TOKEN_TARGET_MIN_RUNNING}); free slots {FREE_SLOTS}; busy chunk cap {BUSY_CHUNK_CAP}"
            )
    def on_plan(self, *, batch, running_bs: int, waiting_len: int, now: Optional[float] = None) -> None:
        now = time.perf_counter() if now is None else now
        if not self._failed:
            try:
                if batch is not None and batch.forward_mode.is_extend() and batch.reqs and batch.extend_num_tokens:
                    if not (TOKEN_TARGET_SKIP_LONG and _carries_long_chunk(batch)):
                        self._observe_extend(batch.extend_num_tokens / len(batch.reqs))
            except Exception:
                self._fail()
        self._traced(self.trace.on_plan, now=now, batch=batch, running_bs=running_bs, waiting_len=waiting_len)
    def _traced(self, call: Callable, **kwargs) -> None:
        if self._trace_failed:
            return
        try:
            call(**kwargs)
        except Exception:
            self._trace_failed = True
            logger.exception("scheduler trace failed; the trace is off, the admission decisions are unchanged")
    def should_delay(
        self,
        *,
        running_bs: int,
        num_allocatable_reqs: int,
        waiting_queue: Sequence,
    ) -> bool:
        if running_bs == 0:
            return False
        if self._failed:
            return self._stock_decision(running_bs, num_allocatable_reqs)
        try:
            holds = self._prune_holds(waiting_queue)
            reason = self._free_slots_reason(running_bs, num_allocatable_reqs, len(waiting_queue), holds)
            reason = reason or self._token_target_reason(running_bs, len(waiting_queue), holds)
            if reason is not None:
                for req in waiting_queue:
                    self._holds[req.rid] = self._holds.get(req.rid, 0) + 1
                self._traced(self.trace.on_delay, reason=reason)
            return reason is not None
        except Exception:
            self._fail()
            return self._stock_decision(running_bs, num_allocatable_reqs)
    def _prune_holds(self, waiting_queue: Sequence) -> int:
        rids = {req.rid for req in waiting_queue}
        self._holds = {rid: n for rid, n in self._holds.items() if rid in rids}
        return max(self._holds.values(), default=0)
    def _fail(self) -> None:
        self._failed = True
        logger.exception("admission gate failed; using the stock free-slot check")
    def _stock_decision(self, running_bs: int, num_allocatable_reqs: int) -> bool:
        stock = self._stock_delayer
        return stock is not None and stock.should_delay(
            running_bs=running_bs, num_allocatable_reqs=num_allocatable_reqs
        )
    def _free_slots_reason(
        self, running_bs: int, num_allocatable_reqs: int, num_waiting: int, holds: int
    ) -> Optional[str]:
        if FREE_SLOTS is None:
            return "free_slots" if self._stock_decision(running_bs, num_allocatable_reqs) else None
        threshold = min(FREE_SLOTS, max(1, num_waiting)) if FREE_SLOTS_CAPPED_BY_WAITING else FREE_SLOTS
        if threshold > 1 and num_allocatable_reqs < threshold and holds < FREE_SLOTS_MAX_HOLDS:
            return "free_slots"
        return None
    def _token_target_reason(self, running_bs: int, num_waiting: int, holds: int) -> Optional[str]:
        if TOKEN_TARGET is None or self._extend_mean is None or holds >= TOKEN_TARGET_MAX_HOLDS:
            return None
        if running_bs < TOKEN_TARGET_MIN_RUNNING:
            return None
        return "token_target" if num_waiting * self._extend_mean < TOKEN_TARGET else None
    def busy_chunk_cap(self, *, running_bs: int) -> Optional[int]:
        return BUSY_CHUNK_CAP if BUSY_CHUNK_CAP and running_bs > 0 else None
    def chunk_limit(self, *, budget: int, page_size: int, waiting_queue: Sequence, tree_cache, running_bs: int = 0):
        limit = self._group_limit(budget=budget, page_size=page_size, waiting_queue=waiting_queue, tree_cache=tree_cache)
        cap = self.busy_chunk_cap(running_bs=running_bs)
        return limit if cap is None else min(cap, budget if limit is None else limit)
    def _group_limit(self, *, budget: int, page_size: int, waiting_queue: Sequence, tree_cache) -> Optional[int]:
        if not GROUP_ENABLED or self._group_failed or not waiting_queue or budget <= page_size:
            return None
        try:
            cap = min(GROUP_RESERVE_TOKENS, budget - page_size)
            reserved = 0
            for req in waiting_queue[:GROUP_MAX_PROBES]:
                need = _extend_tokens(req, tree_cache)
                if need > cap - reserved:
                    break
                reserved += need
            if reserved == 0:
                return None
            limit = budget - reserved
            if GROUP_CHUNK_CAP:
                limit = min(limit, GROUP_CHUNK_CAP)
            self._traced(self.trace.on_group, reserved=reserved)
            return max(page_size, limit // page_size * page_size)
        except Exception:
            self._group_failed = True
            logger.exception("admission gate: grouping failed; chunked prefill is stock's from now on")
            return None
    def _observe_extend(self, tokens_per_req: float) -> None:
        mean = self._extend_mean
        self._extend_mean = (
            tokens_per_req
            if mean is None
            else (1 - _EXTEND_MEAN_WEIGHT) * mean + _EXTEND_MEAN_WEIGHT * tokens_per_req
        )
def _carries_long_chunk(batch) -> bool:
    return batch.chunked_req is not None or max(batch.extend_lens or (0,)) > LONG_EXTEND_TOKENS
def _extend_tokens(req, tree_cache) -> int:
    from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    token_ids = req.origin_input_ids + req.output_ids
    tail = tree_cache.swa_reprefill_tail_tokens(req)
    limit = max(0, len(token_ids) - tail) if tail else None
    key = RadixKey(token_ids=token_ids, extra_key=req.extra_key, limit=limit, cache_salt=req.cache_salt)
    result = tree_cache.match_prefix(MatchPrefixParams(key=key))
    return len(token_ids) - result.device_prefix_len - result.host_hit_length
