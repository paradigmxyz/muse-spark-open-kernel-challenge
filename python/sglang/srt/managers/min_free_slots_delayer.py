import os
from typing import Optional, Sequence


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


def resolve_prefill_coalesce_config(
    chunked_prefill_size: Optional[int],
    is_dflash_family: bool = False,
) -> Optional[tuple[int, int, int]]:
    """Resolve deterministic DFlash small-prefill coalescing config.

    Uses strictly deterministic integer step counts (never wall-clock timers)
    so all TP ranks make identical scheduling decisions without extra sync.
    """
    if not is_dflash_family or chunked_prefill_size is None or chunked_prefill_size <= 0:
        return None
    enabled = os.environ.get("SGLANG_DFLASH_PREFILL_COALESCE", "1").strip().lower()
    if enabled in ("0", "false", "no", "off"):
        return None
    min_tokens = int(
        os.environ.get(
            "SGLANG_DFLASH_PREFILL_COALESCE_MIN_TOKENS",
            str(min(4096, max(1024, chunked_prefill_size // 4))),
        )
    )
    step_budget = int(os.environ.get("SGLANG_DFLASH_PREFILL_COALESCE_STEP_BUDGET", "96"))
    max_steps_cap = int(os.environ.get("SGLANG_DFLASH_PREFILL_COALESCE_MAX_STEPS", "6"))
    if min_tokens <= 0 or max_steps_cap <= 0:
        return None
    return (min_tokens, step_budget, max_steps_cap)


class PrefillTokenCoalescer:
    """Coalesce small uncached prefill arrivals while a decode batch is running."""

    def __init__(self, min_tokens: int, step_budget: int, max_steps_cap: int):
        self.min_tokens = min_tokens
        self.step_budget = step_budget
        self.max_steps_cap = max_steps_cap
        self._deferred_steps = 0

    def reset(self) -> None:
        self._deferred_steps = 0

    def should_delay(
        self,
        *,
        running_bs: int,
        waiting_queue: Sequence,
        waiting_prefix_matched: bool,
    ) -> bool:
        if running_bs < 2 or not waiting_queue:
            self._deferred_steps = 0
            return False

        pending_uncached = 0
        for req in waiting_queue:
            matched = req.num_matched_prefix_tokens if waiting_prefix_matched else 0
            pending_uncached += max(
                1, len(req.origin_input_ids) + len(req.output_ids) - matched
            )
            if pending_uncached >= self.min_tokens:
                self._deferred_steps = 0
                return False

        max_steps = max(2, min(self.max_steps_cap, self.step_budget // running_bs))
        if self._deferred_steps < max_steps:
            self._deferred_steps += 1
            return True

        self._deferred_steps = 0
        return False
