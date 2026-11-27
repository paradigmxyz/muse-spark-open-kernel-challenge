"""HiCache staged write-back counts, logged from TP rank 0 late enough to land in a log's tail.

The staged write-back copies each staging chunk to host rows with one cudaMemcpyAsync per run
of consecutive host rows (kvcacheio/coalesced_copy.cuh) instead of one per page. This module
only counts: calls and pages through the staged path, and for the call that logs, how many
copies per tensor the coalesced copy issues for that call's host rows, against its page count.

Standard library only, so CPU tests can load this file out of the candidate diff.
"""

import logging
import time
from typing import Callable, Optional, Sequence

logger = logging.getLogger(__name__)


def coalesced_copy_count(
    first_rows: Sequence[int], *, page_size: int, chunk_pages: int
) -> int:
    """Copies per tensor for one write-back: a new copy at each chunk start and each row gap."""
    copies = 0
    for page, row in enumerate(first_rows):
        if page % chunk_pages == 0 or row != first_rows[page - 1] + page_size:
            copies += 1
    return copies


def _start_beat(line, name: str, period_s: float = 20.0) -> None:
    """Re-log ``line()`` every ``period_s`` on a daemon thread: a run ends decode-only,
    and a serve check returns only the log's last 16,000 characters."""
    import threading
    from time import sleep

    def run() -> None:
        while True:
            sleep(period_s)
            logger.info(line())

    threading.Thread(target=run, name=name, daemon=True).start()


class WriteBackStats:
    """Staged write-backs for one host pool. Plain ints, no GPU work.

    It logs on the first call and then on any call 5 s or more after its previous line, so the
    last line is at most 5 s older than the run's last write-back. ``chunk=1024`` with
    ``last_copies`` below ``last_pages`` reads as live.
    """

    def __init__(
        self,
        *,
        log: bool,
        layers: int,
        chunk_pages: int,
        page_size: int,
        log_interval_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.log = log
        self.layers = layers
        self.chunk_pages = chunk_pages
        self.page_size = page_size
        self.log_interval_s = log_interval_s
        self.clock = clock
        self.calls = 0
        self.pages = 0
        self._last_log: Optional[float] = None
        self._last_pages = self._last_copies = 0
        self._beat = False

    def record(
        self, *, num_pages: int, first_rows: Callable[[], Sequence[int]]
    ) -> None:
        """Count one write-back; ``first_rows`` is read only on a call that logs."""
        if not self.log:
            return
        if not self._beat:
            self._beat = True
            _start_beat(self.line, "okc-hicache-wb-beat")
        self.calls += 1
        self.pages += num_pages
        now = self.clock()
        if self._last_log is not None and now - self._last_log < self.log_interval_s:
            return
        self._last_log = now
        self._last_pages = num_pages
        self._last_copies = coalesced_copy_count(
            first_rows(), page_size=self.page_size, chunk_pages=self.chunk_pages
        )
        logger.info(self.line())

    def line(self) -> str:
        """Running totals; last_pages and last_copies are from the newest call that logged."""
        return (
            "[hicache-wb] layers=%d chunk=%d calls=%d pages=%d last_pages=%d last_copies=%d"
            % (
                self.layers,
                self.chunk_pages,
                self.calls,
                self.pages,
                self._last_pages,
                self._last_copies,
            )
        )
