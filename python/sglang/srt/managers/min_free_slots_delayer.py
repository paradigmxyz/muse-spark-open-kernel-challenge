from typing import Optional


def resolve_min_free_slots(
    user_value: Optional[int],
    max_running_requests: int,
    is_dflash_family: bool = False,
) -> Optional[int]:
    """Resolve the min-free-slots threshold (None = disabled).

    An explicit user value always wins, capped by max_running_requests
    (<= 1 disables). When unset, DFlash workloads fall back to the legacy
    formula (preserving the always-on behavior, disabled when
    max_running_requests < 8); other workloads stay disabled.
    """
    max_running_requests = max(0, int(max_running_requests))
    if user_value is not None:
        threshold = min(user_value, max_running_requests)
        return threshold if threshold > 1 else None
    if is_dflash_family and max_running_requests >= 8:
        return min(4, max(2, (max_running_requests + 5) // 6))
    return None


class MinFreeSlotsDelayer:
    """Delay fresh prefill admissions until at least ``min_free_slots`` running-
    request slots free up, batching them into one admission instead of one at a
    time. Useful when each admission is expensive (e.g. DFlash's draft prefill).

    Per-rank local: running-batch slots are private to each DP rank, so a rank
    with free slots does not wait for a congested peer.
    """

    def __init__(self, min_free_slots: int):
        self._min_free_slots = min_free_slots

    def should_delay(self, *, running_bs: int, num_allocatable_reqs: int) -> bool:
        return running_bs > 0 and num_allocatable_reqs < self._min_free_slots


class ShortPrefillDelayer:
    """Holds short prefills for a few passes while requests decode, so several later share one mixed chunk."""

    def __init__(self, *, max_tokens: int, max_delay_passes: int, max_running: int):
        self._max_tokens = max_tokens
        self._max_delay_passes = max_delay_passes
        self._max_running = max_running
        self._hold_start_ct = 0
        self._last_hold_ct: Optional[int] = None
        self._release_next = False

    def should_hold(
        self, *, num_waiting: int, num_decoding: int, forward_ct: int
    ) -> bool:
        if (
            self._release_next
            or num_decoding < self._max_delay_passes
            or num_waiting >= num_decoding
            or num_waiting + num_decoding >= self._max_running
        ):
            self._release_next = False
            self._last_hold_ct = None
            return False
        if self._last_hold_ct is None or forward_ct > self._last_hold_ct + 1:
            self._hold_start_ct = forward_ct
        if forward_ct - self._hold_start_ct >= self._max_delay_passes:
            self._last_hold_ct = None
            return False
        self._last_hold_ct = forward_ct
        return True

    def release_next_pass(self) -> None:
        self._release_next = True

    def holds(self, req) -> bool:
        uncached = len(req.full_untruncated_fill_ids) - req.num_matched_prefix_tokens
        return uncached <= self._max_tokens
