"""One JIT build per Muse Spark extension across the TP ranks of a node.

torch's cpp_extension lock hands a failed build to the next process, which compiles it again: a
deterministic compile error then costs (ranks x build time) before every rank has fallen back, and a
transient one can leave the ranks on different paths. Here the first failure is recorded beside the
build directory and the other ranks raise it at once; a record older than a server start is ignored.

The extensions are built under the JIT cache of the stock kernels (``SGLANG_JIT_CACHE_DIR``), which
every deployment that serves this model can write; torch's own default sits in the home directory
and is not writable for every service account.
"""

from __future__ import annotations

import fcntl
import os
import stat
import tempfile
import time
from pathlib import Path

# Older failure records come from an earlier server on this node: build again.
_FAILURE_MAX_AGE_S = 1800.0


def _writable(root: Path) -> bool:
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=root):
            pass
    except OSError:
        return False
    return True


def _private(root: Path) -> bool:
    """Whether ``root`` is (now) a real directory of this user that nobody else can write or read."""
    try:
        os.makedirs(root, mode=0o700, exist_ok=True)
        status = os.lstat(root)
    except OSError:
        return False
    return stat.S_ISDIR(status.st_mode) and status.st_uid == os.getuid() and not status.st_mode & 0o077


def _build_root() -> Path:
    """The stock JIT cache if writable, else a private directory under the system temp directory."""
    from sglang.srt.environ import envs

    configured = envs.SGLANG_JIT_CACHE_DIR.get() or "~/.cache/sglang/jit"
    cache = Path(configured).expanduser() / "torch_extensions"
    if _writable(cache):
        return cache
    # The temp directory is shared with other users and the name is predictable: extensions are
    # loaded from here, so anything but this user's own closed directory is refused.
    fallback = Path(tempfile.gettempdir()) / f"sglang_torch_extensions_{os.getuid()}"
    if _private(fallback) and _writable(fallback):
        return fallback
    raise OSError(f"no usable build directory: {cache} is not writable, {fallback} is not private")


def load_inline_once(*, name: str, **kwargs):
    """torch.utils.cpp_extension.load_inline(name=name, **kwargs), with failures shared by all ranks."""
    from torch.utils.cpp_extension import load_inline

    root = _build_root()
    build_directory = root / name
    marker = root / f".{name}.muse_failed"
    with open(root / f".{name}.muse_lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if marker.exists():
                if time.time() - marker.stat().st_mtime < _FAILURE_MAX_AGE_S:
                    raise RuntimeError(
                        f"{name}: build failed on another rank: {marker.read_text(encoding='utf-8')}"
                    )
                marker.unlink()
            try:
                build_directory.mkdir(parents=True, exist_ok=True)
                return load_inline(name=name, build_directory=str(build_directory), **kwargs)
            except Exception as error:
                marker.write_text(repr(error)[:4000], encoding="utf-8")
                raise
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
