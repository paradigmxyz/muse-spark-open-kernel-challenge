import math
from sglang.srt import okc_flags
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

    While decode is running it also holds them until the waiting requests are
    ``min_waiting_ratio`` of the active (waiting + running) requests, for at most
    ``max_delay_passes`` forward passes: a prefill pass has a fixed cost that the
    whole batch shares, and the held requests' decode steps are made up later.
    The hold applies only from ``gang_min_active`` active requests up (the
    scheduler passes more than half of max_running_requests): at lower load it
    adds more to a later turn's time to first token than it saves.

    Per-rank local: running-batch slots are private to each DP rank, so a rank
    with free slots does not wait for a congested peer.
    """

    def __init__(self, min_free_slots: int, min_waiting_ratio: float = 0.25, max_delay_passes: int = 24, gang_min_active: int = 0):
        self._min_free_slots = min_free_slots
        self._min_waiting_ratio = min_waiting_ratio
        self._max_delay_passes = max_delay_passes
        self._gang_min_active = gang_min_active
        self._held_since: Optional[int] = None

    def should_delay(self, *, running_bs: int, num_allocatable_reqs: int, num_waiting: int = 0, forward_ct: int = 0) -> bool:
        if running_bs <= 0:
            self._held_since = self._peak = None
            return False
        if num_allocatable_reqs < self._min_free_slots:
            return True
        active = num_waiting + running_bs
        a, self._peak = okc_flags.get("OKC_ADMIT"), max(getattr(self, "_peak", 0) or 0, active)
        a = a in ("1", "2") or a == "3" and active < self._gang_min_active and 2 * active > self._peak  # 8-pass hold
        if num_waiting <= 0 or active < self._gang_min_active * (not a) or num_waiting >= math.ceil(self._min_waiting_ratio * active):
            self._held_since = None
            return False
        if self._held_since is None:
            self._held_since = forward_ct
        if forward_ct - self._held_since >= (8 if a else self._max_delay_passes):
            self._held_since = None
            return False
        return True
