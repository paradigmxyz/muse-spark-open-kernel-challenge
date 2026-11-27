"""Which path each Muse Spark fused-kernel call site took (first per site logged)."""

import logging

logger = logging.getLogger(__name__)

FUSED = "fused"

_logged: set[tuple[str, str]] = set()


def note_path(site: str, path: str, num_tokens: int) -> None:
    if (site, path) not in _logged:
        _logged.add((site, path))
        logger.info(
            "Muse Spark %s: %s path (first at %d tokens)", site, path, num_tokens
        )
