"""okc: CUDA kernels for Muse Spark, switched per feature by ``features.json``.

Model code calls ``start()`` once (non-blocking background builds), then ``load(module)`` (the built extension or
None -> stock fallback) or ``enabled(feature)`` (flag on and its module built). ``features.json`` has ``build``
(timeout, jobs, compiler flags), ``modules`` (name -> sources under ``csrc/``, optional ``ldflags``) and ``features``
(name -> ``{"enabled": bool, "module": name, ...parameters}``); a module is built only if an enabled feature uses it.
"""

from __future__ import annotations

import logging
from types import ModuleType

from sglang.srt.okc.loader import config, enabled_modules, get_module, start_background_builds

__all__ = ["start", "load", "wait_all", "enabled", "flag", "config", "note"]

logger = logging.getLogger("sglang.srt.okc")
_noted: set = set()


def start() -> None:
    """Start background builds of every enabled module (idempotent, non-blocking)."""
    start_background_builds()


def load(name: str) -> ModuleType | None:
    """Block until every enabled module is built and agreed on by all TP ranks; the module ``name``, or None
    (stock fallback) if it is disabled or failed to build on any rank."""
    return get_module(name)


def wait_all() -> dict[str, bool]:
    """Block until every enabled module is built or has failed; returns name -> loaded (logged on one line)."""
    built = {name: load(name) is not None for name in enabled_modules()}
    logger.warning("okc modules: %s", " ".join(f"{n}={'OK' if ok else 'FAILED(stock fallback)'}" for n, ok in built.items()))
    return built


def note(feature: str, used: bool, reason: str = "") -> None:
    """Log once per distinct message that ``feature`` ran on our kernel (used) or fell back to stock (reason)."""
    key = (feature, used, reason)
    if key not in _noted:
        _noted.add(key)
        (logger.info if used else logger.warning)("okc %s: %s%s", feature, "kernel path" if used else "FALLBACK to stock: ", reason)


def flag(feature: str) -> bool:
    """The on/off flag of ``feature`` (False if absent)."""
    return bool(config()["features"].get(feature, {}).get("enabled", False))


def enabled(feature: str) -> bool:
    """True iff ``feature`` is on and its module (if any) loaded. Blocks on the build."""
    if not flag(feature):
        return False
    mod = config()["features"][feature].get("module")
    return mod is None or load(mod) is not None
