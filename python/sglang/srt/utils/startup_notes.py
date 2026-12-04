"""Load-time decisions of optional kernel paths, for one summary line at startup.

Optional paths (a kernel behind a self-test, a stage behind a bit-identity check) decide while weights load, on
every rank, long before the server is ready. Each leaves a short note here, and the scheduler logs them together
next to its sizing summary, so the decisions can be read in one place at the end of the startup log.
"""

from typing import Dict

_MAX_NOTE_CHARS = 300

_notes: Dict[str, str] = {}


def add_startup_note(name: str, text: str) -> None:
    """Record (or replace) the decision of one optional path as one short line."""
    _notes[name] = " ".join(str(text).split())[:_MAX_NOTE_CHARS]


def startup_notes_summary() -> str:
    """"name: text; name: text" in insertion order, or "" when no path left a note."""
    return "; ".join(f"{name}: {text}" for name, text in _notes.items())
