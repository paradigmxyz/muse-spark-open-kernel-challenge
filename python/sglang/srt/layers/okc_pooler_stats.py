"""Rank-0 engagement line for the MoE pooler's path at T <= 8 tokens.

The pooler records which path it takes (gemm, gemm_ag or exact, the exact-slice
gemm_ag) at each token count up to SMALL_TOKENS
whenever its Python runs: CUDA-graph capture and eager forwards. Graph replays
skip that Python, so the model runner ticks once per target forward, ahead of
the decode-graph replay, and logs the counts at most every log_interval_s.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)

# gemm_ag.SMALL_PROJECTION_MAX_TOKENS: the token counts gemm_ag admits on any arch.
SMALL_TOKENS = 8


class PoolerStats:
    def __init__(
        self,
        log_interval_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.paths: Dict[int, str] = {}
        self.multicast: Optional[bool] = None
        self.forwards = 0
        self.small_forwards = 0
        self._log_interval_s = log_interval_s
        self._clock = clock
        self._last_log: Optional[float] = None

    def note_path(self, num_tokens: int, path: str, multicast: bool) -> None:
        self.multicast = bool(multicast)
        if 0 < num_tokens <= SMALL_TOKENS:
            self.paths[num_tokens] = path

    def note_forward(self, num_tokens: Optional[int], *, log: bool) -> None:
        if not log:
            return
        self.forwards += 1
        if num_tokens is not None and 0 < num_tokens <= SMALL_TOKENS:
            self.small_forwards += 1
        # Silent until the pooler has run once (capture or eager).
        if self.multicast is None:
            return
        now = self._clock()
        if self._last_log is not None and now - self._last_log < self._log_interval_s:
            return
        self._last_log = now
        logger.info(
            "[pooler-gemm-ag] forwards=%d small_forwards=%d paths=%s multicast=%d",
            self.forwards,
            self.small_forwards,
            self.format_paths(),
            int(self.multicast),
        )

    def format_paths(self) -> str:
        if not self.paths:
            return "none"
        return ",".join(f"{m}:{path}" for m, path in sorted(self.paths.items()))


_stats = PoolerStats()


def note_pooler_path(num_tokens: int, path: str, multicast: bool) -> None:
    _stats.note_path(num_tokens, path, multicast)


def note_pooler_forward(num_tokens: Optional[int], *, log: bool) -> None:
    _stats.note_forward(num_tokens, log=log)
