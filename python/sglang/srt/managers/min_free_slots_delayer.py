import os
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

    def __init__(self, min_free_slots: int, max_hold: Optional[int] = None):
        self._min_free_slots = min_free_slots
        # Above the DFlash default, hold one pass per wanted slot at most.
        env = os.environ.get("SGLANG_MIN_FREE_SLOTS_MAX_HOLD_PASSES")
        default = int(env or (min_free_slots > 4) * min_free_slots)
        self._max_hold = default if max_hold is None else max_hold
        self._held = 0

    def should_delay(self, *, running_bs: int, num_allocatable_reqs: int) -> bool:
        hold = running_bs > 0 and num_allocatable_reqs < self._min_free_slots
        hold &= not 0 < self._max_hold <= self._held
        self._held = self._held + 1 if hold else 0
        return hold
