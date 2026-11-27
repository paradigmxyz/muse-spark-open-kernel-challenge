"""Arrival batching for prefill admissions under decode load."""

from typing import Optional

# Default DFlash horizon in decode passes (a heuristic).
_DFLASH_DEFAULT_HORIZON = 12


def resolve_arrival_batch_horizon(
    user_value: Optional[int], is_dflash_family: bool = False
) -> Optional[int]:
    """Return the arrival-batch horizon in decode passes, or None when off (unset: on for DFlash)."""
    if user_value is not None:
        return user_value if user_value > 0 else None
    return _DFLASH_DEFAULT_HORIZON if is_dflash_family else None


class ArrivalBatchDelayer:
    """Hold prefill admissions a few decode passes so short prefills share a forward."""

    def __init__(
        self,
        *,
        horizon_passes: int,
        max_batch_reqs: int = 16,
        min_running_reqs: int = 8,
        full_running_reqs: int = 24,
        handover_passes: int = 0,
        handover_stall_pct: int = 100,
        handover_lag: int = 2,
        handover_min_running: int = 2,
        handover_blind: bool = False,
    ):
        self._horizon_passes = horizon_passes
        self._max_batch_reqs = max_batch_reqs
        self._min_running_reqs = max(min_running_reqs, 1)
        self._full_running_reqs = max(full_running_reqs, self._min_running_reqs + 1)
        # Arrivals per decode pass, EMA over ~4 horizons.
        self._ema_weight = 1.0 / (4 * horizon_passes)
        self._arrival_rate = 0.0
        self._last_queue_len = 0
        self._held_passes = 0
        # Hand-over mode: hold only while a running request is about to finish, so its next turn shares the pass.
        self._handover_passes = handover_passes
        self._handover_stall_pct = handover_stall_pct
        self._handover_lag = handover_lag
        self._handover_min_running = max(handover_min_running, 1)
        self._handover_blind = handover_blind
        self._until = 0
        self._commit_queue_len = 0
        self._commit_hit = False
        self._miss_streak = 0
        self._pass = 0
        self._watch_until = 0
        # Passes by which the follow-ups of requests that just finished are due.
        self._in_flight = []
        self._prev_running = 0
        self._prev_finish_passes = None

    @staticmethod
    def passes_to_finish(
        remaining_tokens: int, generated_tokens: int, forward_ct: int
    ) -> int:
        """Decode passes until a request reaches max_new_tokens at its rate so far."""
        if remaining_tokens <= 0:
            return 0
        if forward_ct <= 0 or generated_tokens <= forward_ct:
            return remaining_tokens
        return -(-remaining_tokens * forward_ct // generated_tokens)

    def hold_budget(self, running_bs: int) -> int:
        """Most passes one admission may be held with ``running_bs`` requests running."""
        if running_bs < self._min_running_reqs:
            return 0
        span = self._full_running_reqs - self._min_running_reqs
        ramp = self._horizon_passes * (running_bs - self._min_running_reqs) // span
        return min(ramp, self._horizon_passes)

    def observe_pass(
        self,
        *,
        queue_len: int,
        after_decode_pass: bool,
        running_bs: int = 0,
        next_finish_passes: Optional[int] = None,
    ) -> None:
        """Call once per scheduler pass, before admission, with the queue length."""
        arrivals = max(queue_len - self._last_queue_len, 0)
        if after_decode_pass:
            self._arrival_rate += self._ema_weight * (arrivals - self._arrival_rate)
        self._pass += 1
        if self._handover_passes > 0:
            flight = [due for due in self._in_flight[arrivals:] if due >= self._pass]
            left = self._prev_running - running_bs
            if (
                left > 0
                and self._prev_finish_passes is not None
                and self._prev_finish_passes <= 1
            ):
                flight += [self._pass + self._handover_lag] * left
            self._in_flight = flight[-self._max_batch_reqs :]
            self._prev_running, self._prev_finish_passes = (
                running_bs,
                next_finish_passes,
            )
        if self._watch_until:
            # Predictions are suspended; a predicted hand-over that arrives re-arms them.
            if queue_len > self._last_queue_len:
                self._miss_streak, self._watch_until = 0, 0
            elif self._pass > self._watch_until:
                self._watch_until = 0
        self._last_queue_len = queue_len

    def observe_admission(self, *, queue_len: int) -> None:
        """Call after a prefill batch left the queue."""
        self._last_queue_len = queue_len
        self._held_passes = 0
        if self._until:
            # A hold that met no arrival counts against the predictions; MISS_LIMIT in a row suspend them.
            self._miss_streak = 0 if self._commit_hit else self._miss_streak + 1
        self._until, self._commit_hit = 0, False

    MISS_LIMIT = 4

    def _handover_limit(self, running_bs: int, queue_len: int) -> int:
        """Most passes this admission may wait without costing more than it saves."""
        if running_bs < self._handover_min_running or queue_len >= self._max_batch_reqs:
            return 0
        users = running_bs + queue_len
        return min(
            self._handover_passes,
            self._handover_stall_pct * users // (100 * max(queue_len, 1)),
        )

    def _handover_delay(
        self, running_bs: int, queue_len: int, next_finish_passes: int
    ) -> bool:
        limit = self._handover_limit(running_bs, queue_len)
        if self._until and queue_len > self._commit_queue_len:
            self._commit_hit = True
        if self._held_passes >= limit:
            return False
        if self._held_passes < self._until and queue_len <= self._commit_queue_len:
            self._held_passes += 1
            return True
        wait = next_finish_passes + self._handover_lag
        if self._in_flight:
            wait = min(wait, max(self._in_flight[0] - self._pass + 1, 1))
        if self._held_passes + wait > limit:
            return False
        self._until = self._held_passes + wait
        self._commit_queue_len = queue_len
        self._held_passes += 1
        return True

    def should_delay(
        self,
        *,
        running_bs: int,
        queue_len: int,
        next_finish_passes: Optional[int] = None,
    ) -> bool:
        """``next_finish_passes``: fewest passes until a running request ends, if known."""
        if self._handover_passes > 0 and next_finish_passes is not None:
            if self._miss_streak < self.MISS_LIMIT:
                if self._handover_delay(running_bs, queue_len, next_finish_passes):
                    return True
                if not self._handover_blind:
                    return False
            wait = next_finish_passes + self._handover_lag
            if (
                self._miss_streak >= self.MISS_LIMIT
                and not self._watch_until
                and wait <= self._handover_limit(running_bs, queue_len)
            ):
                self._watch_until = self._pass + wait
        budget = self.hold_budget(running_bs)
        # Two arrival budgets (heuristic): one releases batches the hold could still grow.
        expected = 2 * self._arrival_rate * budget
        target = min(expected, self._max_batch_reqs)
        if queue_len >= target or self._held_passes >= budget:
            return False
        self._held_passes += 1
        return True
