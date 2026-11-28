from collections import deque
from typing import Optional

from sglang.srt.environ import envs


class ExtendBatchingDelayer:
    """Holds short prefills while B requests decode and (B + q) x rho covers the
    queue's wait q x (a + 1) and q / arrival rate (q queued, a forwards waited)."""

    # rho: decode steps saved per request merged into an extend (~1 measured on H200).
    RATE_WINDOW_FORWARDS = 64  # The arrival rate counts receipts over ~1-2 s.
    MAX_ROWS = 32  # rho holds for decode steps of up to 32 rows; larger steps slow.

    def __init__(self, rho: float):
        self.rho = rho
        self._arrivals = deque()  # Forward counts of recent receipts.

    @classmethod
    def for_config(cls, cfg, min_free_slots: Optional[int], mlp_sync: bool):
        # Held requests would take queue slots; DP attention idles them anyway.
        if (cfg.enable_prefill_delayer or cfg.enable_priority_scheduling or mlp_sync
                or cfg.max_queued_requests is not None):
            return None
        # Holds on top of min-free-slots, auto or explicit; rho 0 turns it off.
        rho = envs.SGLANG_SPEC_EXTEND_BATCHING_RHO.get()
        return cls(rho) if min_free_slots is not None and rho > 0 else None

    def on_arrival(self, req, forward_ct: int, tree_cache) -> None:
        req.arrival_forward_ct = forward_ct
        req.arrival_uncached = req.seqlen - tree_cache.cached_prefix_len(req)
        self._arrivals.append(forward_ct)
        while self._arrivals[0] <= forward_ct - self.RATE_WINDOW_FORWARDS:
            self._arrivals.popleft()

    def should_delay(
        self, *, running_bs, num_allocatable_reqs, forward_ct, queue, token_budget
    ) -> bool:
        q = len(queue)
        # Set by on_arrival; a request queued another way has none.
        arrivals = [getattr(req, "arrival_forward_ct", None) for req in queue]
        if running_bs < 1 or q >= num_allocatable_reqs or None in arrivals:
            return False  # A held pass must decode, and a partner needs a slot.
        saving = (min(running_bs, self.MAX_ROWS) + q) * self.rho
        start = forward_ct - self.RATE_WINDOW_FORWARDS
        recent = sum(ct > start for ct in self._arrivals)
        return (
            q * (forward_ct - min(arrivals) + 1) <= saving
            and recent / self.RATE_WINDOW_FORWARDS * saving >= q
            and sum(req.arrival_uncached for req in queue) <= token_budget
        )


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
