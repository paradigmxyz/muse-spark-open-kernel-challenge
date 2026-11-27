"""Block verification on by default for sampled DFLASH drafts of Muse Spark, and a line saying it ran.

Block verification accepts a draft block jointly instead of token by token. It keeps the
target distribution exact and accepts at least as many tokens in expectation, but only for
sampled proposals: a greedy draft is a point mass, where both rules accept the same prefix.
Stock keeps it behind --speculative-use-block-verification. Turning that flag's default on
would make the startup hook reject every launch that isn't EAGLE, EAGLE3, DFLASH or DSPARK, so
the default changes in the DFLASH worker instead, only for a Muse Spark target (the model it
was written for) and only where a sampled draft can use it. Other models keep stock's default.

Standard library only, so CPU tests can load this file out of the component diff.
"""

import logging
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

ACCEPT_PATHS = ("selector", "sampled", "greedy")


def resolve_block_verification(
    flag: bool, *, is_domino: bool, sampled_draft: bool, is_muse_spark: bool
) -> bool:
    """The flag as given, or on for Muse Spark where it can act: a sampled, non-Domino draft."""
    return bool(flag) or (is_muse_spark and sampled_draft and not is_domino)


class BlockVerifyStats:
    """Verify steps per accept path, logged from TP rank 0 late enough to land in a log's tail.

    ``selector`` counts steps through the selector's sampled accept, the one path block
    verification changes; ``sampled`` counts token-wise sampled accepts without a selector
    sample; ``greedy`` counts argmax accepts. Plain ints, no GPU work. It logs on the first
    step and then on any step 5 s or more after its previous line, so the last line is at most
    5 s older than the run's last verify step. ``on=1 selector>0`` reads as live.
    """

    def __init__(
        self,
        enabled: bool,
        log: bool,
        log_interval_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.enabled = bool(enabled)
        self.log = log
        self.log_interval_s = log_interval_s
        self.clock = clock
        self.counts = dict.fromkeys(ACCEPT_PATHS, 0)
        self._last_log: Optional[float] = None

    def record(self, *, selector: bool, greedy: bool) -> None:
        if not self.log:
            return
        path = "selector" if selector else "greedy" if greedy else "sampled"
        self.counts[path] += 1
        now = self.clock()
        if self._last_log is not None and now - self._last_log < self.log_interval_s:
            return
        self._last_log = now
        logger.info(
            "[block-verify] on=%d selector=%d sampled=%d greedy=%d",
            int(self.enabled),
            self.counts["selector"],
            self.counts["sampled"],
            self.counts["greedy"],
        )
