"""ENVPROBE: one startup log line about the runtime environment (logging only).

The scheduler on TP rank 0 calls ``log_startup_env_probe`` once, after the KV
cache is sized and before the server takes its first request. The line reports
what an on-disk JIT kernel cache depends on:

- the installed ``humming-kernels`` version, read from package metadata
  (``importlib.metadata``); humming itself is never imported;
- ``HOME``, and whether ``HOME`` and ``~/.humming`` are writable
  (``os.access``; nothing is created, written or removed);
- whether ``HUMMING_CACHE_DIR`` / ``HUMMING_TMP_DIR`` are set;
- the uid;
- free disk space in ``HOME`` and ``/tmp``;
- the current GPU's compute capability and name.

Every field is computed under its own ``try``; a failure becomes the field's
value (``err:<ExceptionType>``). The function as a whole is also guarded, so it
can never raise into the scheduler. It reads no tensor and changes no state
that serving uses.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from typing import Callable, List, Tuple

logger = logging.getLogger(__name__)

VERSION = 1
HUMMING_DIST = "humming-kernels"
TMP_DIR = "/tmp"
_GIB = float(1 << 30)

_logged = False


def _field(fn: Callable[[], object]) -> str:
    try:
        return str(fn())
    except Exception as e:  # noqa: BLE001 - a probe failure is a value, not an error
        return f"err:{type(e).__name__}"


def _quote(value: str) -> str:
    return json.dumps(value)


def _humming_version() -> str:
    from importlib import metadata

    try:
        return metadata.version(HUMMING_DIST)
    except metadata.PackageNotFoundError:
        return "absent"


def _home() -> str:
    home = os.environ.get("HOME")
    return "unset" if home is None else _quote(home)


def _writable(path: str) -> str:
    if not os.path.exists(path):
        return "missing"
    return "yes" if os.access(path, os.W_OK | os.X_OK) else "no"


def _home_writable() -> str:
    home = os.environ.get("HOME")
    if not home:
        return "unset"
    return _writable(home)


def _humming_dir_writable() -> str:
    home = os.environ.get("HOME")
    if not home:
        return "unset"
    return _writable(os.path.join(home, ".humming"))


def _env_set(name: str) -> str:
    value = os.environ.get(name)
    return "unset" if value is None else _quote(value)


def _free_gib(path: str) -> str:
    return f"{shutil.disk_usage(path).free / _GIB:.1f}"


def _free_home_gib() -> str:
    home = os.environ.get("HOME")
    if not home:
        return "unset"
    return _free_gib(home)


def _gpu_arch() -> str:
    import torch

    if not torch.cuda.is_available():
        return "none"
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    return f"sm{major}{minor}"


def _gpu_name() -> str:
    import torch

    if not torch.cuda.is_available():
        return "none"
    return _quote(torch.cuda.get_device_name(torch.cuda.current_device()))


def build_line() -> str:
    """The probe line, without logging it. Never raises."""
    try:
        fields: List[Tuple[str, str]] = [
            ("humming_kernels", _field(_humming_version)),
            ("home", _field(_home)),
            ("home_writable", _field(_home_writable)),
            ("humming_dir_writable", _field(_humming_dir_writable)),
            ("humming_cache_dir_env", _field(lambda: _env_set("HUMMING_CACHE_DIR"))),
            ("humming_tmp_dir_env", _field(lambda: _env_set("HUMMING_TMP_DIR"))),
            ("uid", _field(os.getuid)),
            ("free_home_gib", _field(_free_home_gib)),
            ("free_tmp_gib", _field(lambda: _free_gib(TMP_DIR))),
            ("gpu", _field(_gpu_arch)),
            ("gpu_name", _field(_gpu_name)),
        ]
        body = " ".join(f"{k}={v}" for k, v in fields)
        return f"ENVPROBE v{VERSION} {body}"
    except Exception as e:  # noqa: BLE001
        return f"ENVPROBE v{VERSION} err:{type(e).__name__}"


def log_startup_env_probe() -> None:
    """Log the probe line once per process. Never raises."""
    global _logged
    try:
        if _logged:
            return
        _logged = True
        logger.info(build_line())
    except Exception:  # noqa: BLE001 - logging only; never disturb startup
        pass
