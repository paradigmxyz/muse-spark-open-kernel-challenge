from typing import Optional
from typing import Dict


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
    with free slots does not wait for a congested peer. With ``hold_passes``,
    a fresh prefill also waits up to that many passes for company while the
    arrivals expected in a pass outnumber the waiting requests.
    """

    def __init__(self, min_free_slots, hold_passes=0):
        self._min_free_slots = min_free_slots
        self._hold_passes = hold_passes
        self._rate = 0.0
        self._arrivals = self._rate_ct = self.holds = 0
        self._held: Dict[str, int] = {}
    def on_arrival(self):
        self._arrivals += 1

    def should_delay(self, *, running_bs, num_allocatable_reqs, waiting=(), forward_ct=0):
        if running_bs > 0 and num_allocatable_reqs < self._min_free_slots: return True
        passes = forward_ct - self._rate_ct
        if passes > 0:
            keep = (1 - 1 / 64) ** passes
            self._rate = self._rate * keep + self._arrivals / passes * (1 - keep)
            self._arrivals, self._rate_ct = 0, forward_ct
        if self._hold_passes <= 0: return False
        held = self._held = {r.rid: self._held.get(r.rid, 0) for r in waiting}
        n = len(held)
        if not (running_bs > 0 and 0 < n < num_allocatable_reqs and self._rate * (running_bs + n) > n and all(c < self._hold_passes for c in held.values())): return False
        for rid in held: held[rid] += 1
        self.holds += 1
        return True
