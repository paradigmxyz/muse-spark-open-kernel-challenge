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

    RATIO = 8
    MAX_HOLD_STEPS = 4
    def __init__(self, min_free_slots: int):
        self._min_free_slots = min_free_slots
        self._held_steps = 0
    def should_delay(self, *, running_bs: int, num_allocatable_reqs: int, num_waiting: int = 0) -> bool:
        if running_bs > 0 and num_allocatable_reqs < self._min_free_slots:
            return True
        hold = should_hold_for_ratio(running_bs, num_waiting, self._held_steps, self.RATIO, self.MAX_HOLD_STEPS)
        self._held_steps = self._held_steps + 1 if hold else 0
        return hold
def should_hold_for_ratio(running_bs: int, num_waiting: int, held_steps: int, ratio: int, max_hold_steps: int) -> bool:
    if held_steps >= max_hold_steps:
        return False
    return 0 < num_waiting and num_waiting * ratio < running_bs
