from __future__ import annotations
import fcntl
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
logger = logging.getLogger(__name__)
TIMEOUT_ENV = "SGLANG_WGS_EXT_BUILD_TIMEOUT_S"
DEFAULT_TIMEOUT_S = 1200.0
def build_root() -> Path:
 explicit = os.environ.get("TORCH_EXTENSIONS_DIR")
 if explicit:
  return Path(explicit).expanduser()
 from sglang.kernels.jit.utils.compile.cache import cache_root
 return cache_root() / "torch_extensions"
def _check_writable(root: Path, name: str) -> None:
 try:
  root.mkdir(parents=True, exist_ok=True)
  probe = root / f".probe.{os.getpid()}"
  probe.write_bytes(b"")
  probe.unlink()
 except OSError as exc:
  raise RuntimeError(
   f"cannot build the torch extension {name}: its build root {root} is not writable ({exc}). "
   "This kernel is JIT-compiled at server start and the server cannot run without it. "
   "Set TORCH_EXTENSIONS_DIR or SGLANG_JIT_CACHE_DIR to a writable directory."
  ) from exc
def _timeout_s() -> float:
 raw = os.environ.get(TIMEOUT_ENV)
 if raw is None:
  return DEFAULT_TIMEOUT_S
 value = float(raw)
 if value <= 0:
  raise ValueError(f"{TIMEOUT_ENV} must be > 0, got {raw!r}")
 return value
@contextmanager
def _build_lock(build_dir: Path, name: str, timeout_s: float) -> Iterator[None]:
 lock_path = build_dir.parent / f".{build_dir.name}.sglang.lock"
 fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
 try:
  start = time.monotonic()
  while True:
   try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    break
   except BlockingIOError:
    waited = time.monotonic() - start
    if waited > timeout_s:
     raise TimeoutError(
      f"waited {waited:.0f} s for another process to build the torch extension {name} "
      f"(lock {lock_path}); giving up. The builder is alive but not finishing: check for a hung "
      f"nvcc/ninja, or raise {TIMEOUT_ENV}."
     ) from None
    time.sleep(0.5)
  waited = time.monotonic() - start
  if waited > 1.0:
   logger.info("torch extension %s: waited %.1f s for the build lock", name, waited)
  torch_lock = build_dir / "lock"
  if torch_lock.exists():
   logger.warning("torch extension %s: removing a stale torch build lock %s", name, torch_lock)
   torch_lock.unlink(missing_ok=True)
  build_dir.mkdir(parents=True, exist_ok=True)
  yield
 finally:
  os.close(fd)
def load_inline_safe(*, name: str, **kwargs):
 from torch.utils.cpp_extension import load_inline
 if "build_directory" in kwargs:
  raise ValueError("load_inline_safe chooses the build directory itself")
 root = build_root()
 _check_writable(root, name)
 if "CCACHE_DISABLE" not in os.environ:
  os.environ.setdefault("CCACHE_DIR", str(root / "ccache"))
 build_dir = root / name
 t0 = time.monotonic()
 with _build_lock(build_dir, name, _timeout_s()):
  ext = load_inline(name=name, build_directory=str(build_dir), **kwargs)
 logger.info("torch extension %s ready in %.1f s (%s)", name, time.monotonic() - t0, build_dir)
 return ext
