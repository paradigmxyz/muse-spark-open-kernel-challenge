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
class ShortPrefillHold:
	def __init__(self,chunk_tokens,short_hold_max=10,decoders_per_prompt=8):
		self._chunk_tokens=chunk_tokens
		self._short_hold_max=short_hold_max
		self._decoders_per_prompt=decoders_per_prompt
		self._work= {}
		self._age= {}
	def should_wait(self,running_bs,waiting_queue,prefill_work):
		old=self._age
		self._age= {r.rid:old.get(r.rid,-1)+1 for r in waiting_queue}
		n=len(waiting_queue)
		if not 0<n*self._decoders_per_prompt<running_bs: return False
		self._work= {r.rid:self._work[r.rid] if r.rid in self._work else prefill_work(r) for r in waiting_queue}
		return max(self._work.values())<self._chunk_tokens and max(self._age.values())<min(running_bs//n,self._short_hold_max)
	def stalls_many(self,running_bs):
		return self._decoders_per_prompt<running_bs
	@staticmethod
	def chunk_yields(chunk_left,budget,waiting_queue,prefill_work):
		return any(prefill_work(r)<min(chunk_left,budget) for r in waiting_queue)
