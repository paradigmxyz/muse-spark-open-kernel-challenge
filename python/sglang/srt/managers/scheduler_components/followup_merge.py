import logging
from collections import deque
from dataclasses import dataclass

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.runtime_context import get_disagg, get_parallel, get_schedule
from sglang.srt.utils.common import ceil_align

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FollowupMergeConfig:
    arrival_window_passes: int = 64
    max_waiting_classified: int = 128


class FollowupMerge:
    def __init__(
        self,
        small_tokens: int,
        tree_cache=None,
        config: FollowupMergeConfig = FollowupMergeConfig(),
    ):
        self.config = config
        self._tree_cache, self._small_tokens = tree_cache, small_tokens
        self._pass = self._arrivals_sum = self._small_sum = 0
        self._last_waiting, self._chunked_rids = set(), set()
        self._arrivals = deque(maxlen=config.arrival_window_passes)
        self._seen, self._carried, self._first_decode = {}, None, []

    @classmethod
    def can_enable(cls, s, warn: bool = False) -> bool:
        if not get_schedule().followup_merge:
            return False
        da = get_disagg()
        if (
            da.disaggregation_mode != DisaggregationMode.NULL.value
            or da.enable_pdmux
            or get_parallel().pp_size > 1
        ):
            if warn:
                logger.warning("followup_merge disabled under PD/pdmux/PP.")
            return False
        if s.enable_priority_scheduling or s.schedule_policy != "fcfs":
            if warn:
                logger.warning("followup_merge disabled for non-FCFS/priority.")
            return False
        return True

    @classmethod
    def maybe_create(cls, s):
        enabled = cls.can_enable(s, warn=True)
        small_tokens = (
            s._chunked.chunk_cap or s.chunked_prefill_size or s.max_prefill_tokens
        )
        if enabled and small_tokens:
            return cls(small_tokens, s.tree_cache)
        return None

    @classmethod
    def defer(cls, s, running_batch) -> bool:
        fm = s.followup_merge
        if fm is None:
            return False
        wq, cr = s.waiting_queue, s.chunked_req
        nr = 0 if running_batch.is_prefill_only else len(running_batch.reqs)
        return fm.should_decode_first(wq, cr, nr) or fm.should_hold(
            wq, cr, nr, s.max_running_requests
        )

    @classmethod
    def reserve_room(cls, s, running_batch, pass_budget, block_m):
        fm = s.followup_merge
        if fm is None or not pass_budget or s.is_mixed_chunk:
            return pass_budget
        room = fm.chunk_pass_room(
            waiting_queue=s.waiting_queue,
            page_size=s.page_size,
            max_new_seqs=s.get_num_allocatable_reqs(
                len(running_batch.reqs), running_batch=running_batch
            ),
            chunks=len(s._chunked.active),
            pass_token_budget=pass_budget,
            prefill_tile_block_m=block_m,
            chunked_req=s.chunked_req,
        )
        if room is not None:
            s.waiting_queue, pass_budget, s._chunked.chunk_floor = room
        return pass_budget

    def begin_pass(self, waiting_queue) -> None:
        w, m = self.config.arrival_window_passes, self.config.max_waiting_classified
        self._pass += 1
        waiting = {r.rid for r in waiting_queue}
        self._seen = {rid: v for rid, v in self._seen.items() if rid in waiting}
        arrived = [r for r in waiting_queue if r.rid not in self._last_waiting]
        self._last_waiting = waiting
        small = (
            sum(self._classify(r)[1] for r in arrived) if len(waiting_queue) <= m else 0
        )
        if len(self._arrivals) == w:
            old_n, old_s = self._arrivals[0]
            self._arrivals_sum -= old_n
            self._small_sum -= old_s
        self._arrivals.append((len(arrived), small))
        self._arrivals_sum += len(arrived)
        self._small_sum += small

    def wait_for_chunk(self, waiting_queue) -> bool:
        ok = (
            self._small_sum > 0
            and not self._first_decode
            and len(waiting_queue) <= self.config.max_waiting_classified
        )
        return ok and not any(self._classify(req)[1] for req in waiting_queue)

    def should_hold(self, waiting_queue, chunked_req, num_running, max_running) -> bool:
        w, m = self.config.arrival_window_passes, self.config.max_waiting_classified
        n, nr = len(waiting_queue), num_running
        if not (0 < n <= m and chunked_req is None and 0 < nr <= max_running - n):
            return False
        for req in waiting_queue:
            first_pass, small = self._classify(req)
            if not small or self._pass - first_pass >= w:
                return False
        # EOQ hold: a prefill pass costs each running request a step and a held request waits a pass,
        # so merge small follow-ups until n reaches sqrt(2 x running x arrivals a pass, window mean).
        return n * n < 2 * nr * (self._arrivals_sum / w)

    def chunk_pass_room(
        self,
        *,
        waiting_queue,
        page_size,
        max_new_seqs,
        chunks,
        pass_token_budget,
        prefill_tile_block_m,
        chunked_req,
    ):
        small_tokens = self._small_tokens
        if (
            not waiting_queue
            or len(waiting_queue) > self.config.max_waiting_classified
            or max_new_seqs <= 0
        ):
            return None
        page_size = max(1, page_size)
        chunk_floor = min(
            small_tokens, ceil_align(max(page_size, prefill_tile_block_m), page_size)
        )
        followup_budget = min(small_tokens, pass_token_budget - chunks * chunk_floor)
        if followup_budget <= 0:
            return None
        selected, skipped, reserved = [], [], 0
        for req in waiting_queue:
            new_tokens = (
                self._new_tokens(req) if self._classify(req)[1] else small_tokens
            )
            if new_tokens >= small_tokens:
                skipped.append(req)
                continue
            charge = ceil_align(new_tokens, page_size) + page_size
            if len(selected) >= max_new_seqs or reserved + charge > followup_budget:
                break  # FCFS among the requests a room pass can run.
            selected.append(req)
            reserved += charge
        if chunked_req is None and not skipped:
            return None  # no chunk would run in this pass: plain admission
        if not selected:
            return None
        head = chunked_req or skipped[0]
        cursor = (head.rid, head.prefix_len if chunked_req is not None else -1)
        anchor, spent = self._carried or (None, 0)
        if (
            anchor is not None
            and anchor[0] == cursor[0]
            and cursor[1] - anchor[1] < small_tokens
        ):
            if spent + reserved > small_tokens:
                return None
        else:
            anchor, spent = cursor, 0
        self._carried = (anchor, spent + reserved)
        examined = len(selected) + len(skipped)
        return (
            selected + skipped + waiting_queue[examined:],
            reserved + chunks * chunk_floor,
            chunk_floor,
        )

    def only_small(self, batch, chunked_reqs) -> bool:
        small = [
            r
            for r in batch.reqs
            if r not in chunked_reqs
            and r.rid not in self._chunked_rids
            and r.extend_end - r.prefix_len < self._small_tokens
        ]
        self._chunked_rids = {r.rid for r in chunked_reqs}
        self._first_decode = small
        return len(small) == len(batch.reqs)

    def should_decode_first(self, waiting_queue, chunked_req, num_running) -> bool:
        self._first_decode = [
            r
            for r in self._first_decode
            if not (r.finished() or r.is_retracted) and len(r.output_ids) < 2
        ]
        if not self._first_decode or num_running == 0:
            self._first_decode = []
            return False
        if chunked_req is not None:
            return True
        return len(waiting_queue) <= self.config.max_waiting_classified and not all(
            self._classify(r)[1] for r in waiting_queue
        )

    def _classify(self, req):
        seen = self._seen.get(req.rid)
        if seen is None:
            if len(self._seen) >= 4 * self.config.max_waiting_classified:
                self._seen.clear()
            seen = self._seen[req.rid] = (
                self._pass,
                self._new_tokens(req) < self._small_tokens,
            )
        return seen

    def _new_tokens(self, req) -> int:
        match_kv_cache(req, self._tree_cache)
        return (
            len(req.origin_input_ids)
            + len(req.output_ids)
            - req.num_matched_prefix_tokens
        )
