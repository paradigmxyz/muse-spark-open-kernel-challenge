"""Muse Spark kernel choices made while loading, repeated once CUDA graph capture ends.

The choices are logged between thousands of weight-loading lines; repeating them next to
the first request keeps them in a shortened startup log.
"""

from __future__ import annotations

import logging
from collections import Counter

logger = logging.getLogger(__name__)

_lines: list[tuple[int, str]] = []
# (kernel path, token range) -> expert forward calls traced in eager warmup and capture.
_expert_paths: Counter[tuple[str, str]] = Counter()


def log(source: logging.Logger, level: int, msg: str, *args: object) -> None:
    """``source.log(level, msg, *args)``, also kept for ``log_summary``."""
    source.log(level, msg, *args)
    _lines.append((level, msg % args if args else msg))


def note_expert_path(path: str, num_tokens: int) -> None:
    """Counts one expert forward call; replays of captured graphs do not run it."""
    if num_tokens <= 8:
        tokens = "1-8"
    elif num_tokens <= 512:
        tokens = "9-512"
    elif num_tokens <= 2048:
        tokens = "513-2048"
    else:
        tokens = "2049+"
    _expert_paths[(path, tokens)] += 1


def log_summary() -> None:
    """Repeats this process's kept lines and expert path counts, then forgets them."""
    for level, line in _lines:
        logger.log(level, "[muse-startup] %s", line)
    if _expert_paths:
        logger.info(
            "[muse-startup] expert forward calls in warmup and capture: %s",
            ", ".join(
                f"{path} at {tokens} tokens: {count}"
                for (path, tokens), count in sorted(_expert_paths.items())
            ),
        )
    _lines.clear()
    _expert_paths.clear()
