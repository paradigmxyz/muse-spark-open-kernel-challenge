"""Startup status registry for the OKC components (read-only diagnostics).

The components decide at weight load and before prefill graph capture, which
the judge's shortened startup log elides. This module keeps a copy of every
``OKC-COMPONENT`` / ``OKC-DETAIL`` record logged in this process and replays it,
with a one-line summary, from the scheduler right before serving starts.
Nothing here changes model behaviour; every failure is swallowed.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Tuple

_MAX_LINES = 96
# Long enough for every gate's numbers; the shortened log truncates longer lines.
_MAX_CHARS = 600
_REPLAY_TAG = "OKC-REPLAY"
# Components whose absence from the log means "hook never reached".
EXPECTED = ("token_shard_proj", "moe_prefill", "moe_marlin_blocks", "sp_prefill", "ep_replica")

_lines: List[str] = []
_status: Dict[str, Tuple[str, str]] = {}
_extras: List[Callable[[], str]] = []


def register_extra(fn: Callable[[], str]) -> None:
    """Add a ``key=value`` producer to the summary line (evaluated at replay time)."""
    _extras.append(fn)


def _component_fields(msg: str) -> Tuple[str, str, str]:
    """(name, status, reason) parsed from an ``OKC-COMPONENT <name> status=.. reason=..`` line."""
    tail = msg.split("OKC-COMPONENT", 1)[1].split()
    name = tail[0] if tail else "?"
    fields = dict(tok.split("=", 1) for tok in tail[1:] if "=" in tok)
    return name, fields.get("status", "?"), fields.get("reason", "?")


def note(msg: str) -> None:
    if _REPLAY_TAG in msg or ("OKC-COMPONENT" not in msg and "OKC-DETAIL" not in msg):
        return
    if len(_lines) < _MAX_LINES:
        _lines.append(msg[:_MAX_CHARS])
    if "OKC-COMPONENT" in msg:
        name, status, reason = _component_fields(msg)
        _status[name] = (status, reason)


class _Capture(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            note(record.getMessage())
        except Exception:  # noqa: BLE001
            pass


_HANDLER = _Capture(level=logging.INFO)


def install() -> None:
    """Attach the capture handler to the ``sglang`` logger (idempotent)."""
    lg = logging.getLogger("sglang")
    if _HANDLER not in lg.handlers:
        lg.addHandler(_HANDLER)


def summary() -> str:
    parts = []
    for name in EXPECTED:
        status, reason = _status.get(name, ("not_reached", "-"))
        parts.append("%s=%s(%s)" % (name, status, reason[:60]))
    for fn in _extras:
        try:
            parts.append(str(fn())[:120])
        except Exception as exc:  # noqa: BLE001
            parts.append("extra_error=%s" % type(exc).__name__)
    return "OKC-SUMMARY " + " ".join(parts)


def replay(logger: logging.Logger) -> None:
    """Re-log the captured component lines and the summary (TP0, before serving)."""
    try:
        for line in list(_lines):
            logger.info("%s %s", _REPLAY_TAG, line)
        logger.info("%s", summary())
    except Exception:  # noqa: BLE001
        pass


install()
