"""Short prefill coalescing delayer for batching concurrent arrivals."""

from __future__ import annotations

from array import array
from typing import Optional

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache, MatchPrefixParams
from sglang.srt.mem_cache.common import _req_radix_key


# fmt: off
class PrefillCoalescingDelayer:
    def __init__(self, max_decode_passes: int, min_waiting: int, max_hold_tokens: Optional[int] = None):
        self._max_decode_passes, self._min_waiting, self._max_hold_tokens = max_decode_passes, min_waiting, max_hold_tokens
    def should_delay(self, running_bs: int, wq: list, forward_ct: int) -> bool:
        hold_bad = self._max_hold_tokens is not None and any(
            r.queue_entry_new_tokens > self._max_hold_tokens or getattr(r, "seqlen", 0) > r.queue_entry_new_tokens for r in wq
        )
        return running_bs > 0 and len(wq) < self._min_waiting and not hold_bad and forward_ct - min(r.queue_entry_forward_ct for r in wq) < self._max_decode_passes
def create_prefill_coalescing_delayer(spec_algorithm) -> Optional[PrefillCoalescingDelayer]:
    mp = envs.SGLANG_PREFILL_COALESCE_MAX_DECODE_PASSES.get()
    if mp <= 0 or not spec_algorithm.is_dflash(): return None
    return PrefillCoalescingDelayer(mp, envs.SGLANG_PREFILL_COALESCE_MIN_WAITING.get(), envs.SGLANG_PREFILL_COALESCE_MAX_HOLD_TOKENS.get())
def count_uncached_tokens(tree_cache: BasePrefixCache, req) -> int:
    tids = array("q") if getattr(req, "positional_embed_overrides", None) is not None else req.origin_input_ids + req.output_ids
    mp = req._compute_max_prefix_len(req.seqlen) if hasattr(req, "_compute_max_prefix_len") else None
    m = tree_cache.match_prefix(MatchPrefixParams(key=_req_radix_key(tree_cache, req, tids, mp)))
    return max(0, req.seqlen - m.device_prefix_len - (m.host_hit_length or 0))
