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
        return release_queue_len(max_running_requests)
    return None


def release_queue_len(max_running_requests: int) -> int:
    return min(4, max(2, (max_running_requests + 5) // 6))


class MinFreeSlotsDelayer:
    """Delay fresh prefill admissions until at least ``min_free_slots`` running-
    request slots free up, batching them into one admission instead of one at a
    time. Useful when each admission is expensive (e.g. DFlash's draft prefill).

    On a Muse Spark target the hold ends once ``release_queue_len`` requests
    are waiting.

    Per-rank local: running-batch slots are private to each DP rank, so a rank
    with free slots does not wait for a congested peer.
    """

    def __init__(self, min_free_slots: int, max_running_requests: Optional[int] = None):
        self._min_free_slots = min_free_slots
        # Given for a Muse Spark target only; without it the hold ignores the queue.
        self._release_queue_len = (
            None
            if max_running_requests is None
            else release_queue_len(max_running_requests)
        )

    def should_delay(
        self, *, running_bs: int, num_allocatable_reqs: int, num_waiting_reqs: int = 0
    ) -> bool:
        return (
            running_bs > 0
            and num_allocatable_reqs < self._min_free_slots
            and (
                self._release_queue_len is None
                or num_waiting_reqs < self._release_queue_len
            )
        )
