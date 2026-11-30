"""Follow-up admission (candidate "admission"): while a long prefill is chunking, short waiting
requests join the next chunk's batch first and the chunk takes the rest. SGLANG_OKC_ADMISSION=0: stock."""

import logging
import os
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

SHORT_DIV = 4  # short: uncached extend under budget // 4
ROOM_DIV = 2  # followers take at most budget // 2; the chunk keeps the rest
SLACK_DIV = 32  # SP gate: 15873 of 16384 rows
SCAN_MAX = 64
LOG_INTERVAL_S = 15.0


def enabled() -> bool:
    return os.environ.get("SGLANG_OKC_ADMISSION", "1") != "0"


def ceil_page(n: int, page: int) -> int:
    return -(-n // page) * page


def max_admitted(budget: int, page: int) -> int:
    return max(1, min(16, (budget // SLACK_DIV - 1) // max(page - 1, 1) - 1))


def plan_admission(
    *, budget: int, page_size: int, remaining: Optional[int], work: Sequence[int]
) -> Optional[Tuple[List[int], Optional[int], int]]:
    """(picked indices into work, cap on the chunk or None, count held back); None: no chunk."""
    if remaining is None or remaining <= 0 or not work or budget < 4 * page_size:
        return None
    finishing = remaining <= budget
    room = budget - ceil_page(remaining, page_size) if finishing else budget // ROOM_DIV
    cap = max_admitted(budget, page_size)
    picked: List[int] = []
    reserved = held = 0
    for i, w in enumerate(work):
        if w >= budget // SHORT_DIV:
            continue
        charge = ceil_page(max(w, 1), page_size)
        if len(picked) >= cap or reserved + charge > room:
            held += 1
            continue
        picked.append(i)
        reserved += charge
    limit = None if finishing or not picked else (budget - reserved) // page_size * page_size
    return picked, limit, held


class AdmissionState:
    def __init__(self, *, rank0: bool, clock: Callable[[], float] = time.monotonic):
        self.rank0, self.clock = rank0, clock
        self.chunk_steps = self.applied = self.admitted = self.held = self.probes = 0
        self._works: Dict[str, int] = {}
        self._chunk_rid: Optional[str] = None
        self._picked: List[str] = []
        self._last_log: Optional[float] = None

    def plan(self, *, chunked_req, waiting_queue, budget, page_size, probe):
        self._picked = []
        self.chunk_steps += 1
        if chunked_req.rid != self._chunk_rid:
            self._chunk_rid, self._works = chunked_req.rid, {}
        scan = waiting_queue[:SCAN_MAX]
        work = []
        for req in scan:
            if req.rid not in self._works:
                self._works[req.rid] = int(probe(req))
                self.probes += 1
            work.append(self._works[req.rid])
        remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
        res = plan_admission(
            budget=budget, page_size=page_size, remaining=remaining, work=work
        )
        if res is None:
            return waiting_queue, None
        picked, limit, held = res
        self.held += 1 if held else 0
        if not picked:
            return waiting_queue, None
        self.applied += 1
        self._picked = [scan[i].rid for i in picked]
        chosen = set(picked)
        rest = [r for i, r in enumerate(scan) if i not in chosen]
        return [scan[i] for i in picked] + rest + waiting_queue[SCAN_MAX:], limit

    def note_batch(self, can_run_list, chunked_req) -> None:
        ran = {r.rid for r in can_run_list}
        if self._picked and chunked_req.rid in ran:
            self.admitted += sum(rid in ran for rid in self._picked)

    def line(self) -> str:
        return (
            f"[admission] chunk_steps={self.chunk_steps} applied={self.applied} "
            f"admitted={self.admitted} held={self.held} probes={self.probes}"
        )

    def maybe_log(self) -> None:
        now = self.clock()
        if self.rank0 and (self._last_log is None or now - self._last_log >= LOG_INTERVAL_S):
            self._last_log = now
            logger.info(self.line())


def create(*, rank0: bool, fcfs: bool, supported: bool) -> Optional[AdmissionState]:
    return AdmissionState(rank0=rank0) if enabled() and fcfs and supported else None
