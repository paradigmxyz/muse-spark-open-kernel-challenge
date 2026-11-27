"""Build and load the okc CUDA extensions (module sources under ``csrc/``, listed in ``features.json``).

An extension's name carries a hash of its sources, every ``csrc/`` header, the flags and the torch/CUDA versions, so
a source change is a new build and an unchanged tree is a cache hit on every TP rank. Builds run on a background
thread so nvcc overlaps the weight load; rank ``r`` of ``w`` builds the modules with index ``k % w == r`` first and
then loads the others, so each module is compiled once (the other ranks wait on its flock, then hit the cache).
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)

OKC_DIR = Path(__file__).resolve().parent
CSRC_DIR = OKC_DIR / "csrc"
_HEADER_SUFFIXES = (".cuh", ".h", ".hpp")


@lru_cache(maxsize=1)
def config() -> dict[str, Any]:
    """The parsed features.json."""
    with (OKC_DIR / "features.json").open() as f:
        return json.load(f)


def module_enabled(name: str) -> bool:
    """A module is built iff some enabled feature uses it."""
    return any(
        f.get("enabled", False) and f.get("module") == name
        for f in config()["features"].values()
    )


def enabled_modules() -> list[str]:
    """Modules to build, in features.json order."""
    return [n for n in config()["modules"] if module_enabled(n)]


def _flags(name: str) -> tuple[list[str], list[str]]:
    build = config()["build"]
    include = f"-I{CSRC_DIR}"
    return list(build.get("cflags", [])) + [include], list(build.get("cuda_cflags", [])) + [include]


def source_hash(name: str) -> str:
    """Hash of the module's sources, all csrc headers, its flags and the torch/CUDA build."""
    import torch

    spec = config()["modules"][name]
    own = {CSRC_DIR / s for s in spec["sources"]}
    h = hashlib.sha256()
    for p in sorted(CSRC_DIR.rglob("*")):
        # The module's own sources plus every shared header (other modules' .cu are not inputs).
        if p in own or p.suffix in _HEADER_SUFFIXES:
            h.update(p.relative_to(CSRC_DIR).as_posix().encode())
            h.update(p.read_bytes())
    h.update(json.dumps([spec["sources"], *_flags(name)]).encode())
    h.update(f"{torch.__version__}|{torch.version.cuda}".encode())
    return h.hexdigest()[:16]


def build_module(name: str) -> ModuleType:
    """Compile (or load from cache) one module; blocks. Raises on any build error."""
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    spec = config()["modules"][name]
    cflags, cuda_cflags = _flags(name)
    ext_name = f"okc_{name}_{source_hash(name)}"
    t0 = time.perf_counter()
    mod = load_extension_with_recovery(
        name=ext_name,
        sources=[str(CSRC_DIR / s) for s in spec["sources"]],
        extra_cflags=cflags,
        extra_cuda_cflags=cuda_cflags,
        extra_ldflags=list(spec.get("ldflags", ["-lcuda"])),
        with_cuda=True,
    )
    logger.info("okc: %s ready in %.1f s (%s)", name, time.perf_counter() - t0, ext_name)
    return mod


class _Builder:
    """Process-wide background builder: one future per module."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._futures: dict[str, Future] = {}

    def start(self, rank: int, world_size: int) -> None:
        with self._lock:
            names = enabled_modules()
            if self._futures or not names:
                return
            mine = [n for k, n in enumerate(names) if k % world_size == rank]
            order = mine + [n for n in names if n not in mine]
            # One worker: this rank's modules compile first, then the others are
            # cache hits (or flock waits on the rank that owns them).
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="okc-build")
            self._futures = {n: pool.submit(build_module, n) for n in order}
            logger.info("okc: rank %d/%d building %s, then loading %s", rank, world_size, mine, order[len(mine):])

    def get(self, name: str, timeout: float) -> ModuleType:
        return self._futures[name].result(timeout=timeout)


_builder = _Builder()


def _unsupported() -> str | None:
    """Why the kernels cannot run here (they are written for sm_90a and TP8/EP8 shapes), or None."""
    import torch
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    from sglang.srt.runtime_context import get_device, get_parallel

    if get_device().device != "cuda":
        return "the model is not running on CUDA"
    if torch.cuda.get_device_capability(torch.cuda.current_device()) != (9, 0):
        return "the kernels are built for sm_90a"
    par = get_parallel()
    if par.tp_size != 8 or par.moe_ep_size != 8:
        return f"the kernels are written for TP8/EP8 (tp={par.tp_size}, ep={par.moe_ep_size})"
    return None


def start_background_builds() -> None:
    """Start compiling every enabled module on a background thread, ranked by the TP group. Switch every feature off
    when this GPU or parallel layout is not the one the kernels are written for. Idempotent."""
    try:
        why = _unsupported()
    except Exception as e:  # noqa: BLE001 - never guess support or change only one rank's feature policy
        raise RuntimeError("okc: could not verify the GPU / parallel layout") from e
    if why:
        logger.warning("okc kernels off: %s", why)
        for feature in config()["features"].values():
            feature["enabled"] = False
        return
    try:
        from sglang.srt.runtime_context import get_parallel

        group = get_parallel().tp_group
        rank, world_size = group.rank_in_group, group.world_size
    except Exception:  # noqa: BLE001 - spreading the builds over ranks is an optimization; every rank can build all modules
        rank, world_size = 0, 1
    _builder.start(rank, world_size)


_results: dict[str, ModuleType | None] = {}
_agreed = False
_agreement = threading.Lock()


def _agree() -> None:
    """Once per process, before the first consumer: wait for every enabled module under one deadline, then drop each
    module that failed on ANY TP rank (one MIN all-reduce on the TP CPU group). No rank then runs stock ops where another
    runs ours, which would let ranks pick different experts for the same token."""
    global _agreed
    with _agreement:
        if _agreed:
            return
        build = config()["build"]
        names = enabled_modules()
        deadline = time.monotonic() + build.get("timeout_s", 300)
        built: dict[str, ModuleType | None] = {}
        for name in names:
            try:
                built[name] = _builder.get(name, max(1.0, deadline - time.monotonic()))
            except Exception as e:  # noqa: BLE001 - reported below
                logger.error("okc: module %r failed to build (%s: %s)", name, type(e).__name__, e)
                built[name] = None
        ok = [int(built[n] is not None) for n in names]
        try:
            import torch.distributed as dist
            from sglang.srt.runtime_context import get_parallel

            group = get_parallel().tp_group
            # A single process (no initialized process group, e.g. a test harness) has no other rank to agree with.
            if names and group.world_size > 1 and dist.is_available() and dist.is_initialized():
                import torch

                flags = torch.tensor(ok, dtype=torch.int32)
                dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=group.cpu_group)
                ok = flags.tolist()
        except Exception as e:  # noqa: BLE001 - never run mixed: without agreement every rank falls back
            logger.error("okc: module agreement across TP ranks failed (%s: %s); using stock kernels", type(e).__name__, e)
            ok = [0] * len(names)
        _results.update({n: built[n] if f else None for n, f in zip(names, ok)})
        _agreed = True
        failed = [n for n, f in zip(names, ok) if not f]
        if failed:
            message = f"okc: module(s) {failed} unavailable on at least one rank; using stock kernels for them"
            if build.get("strict", False):
                raise RuntimeError(message)
            logger.error(message)


def get_module(name: str) -> ModuleType | None:
    """The built module, or None (stock fallback) if it is disabled or failed to build on any TP rank."""
    if not module_enabled(name):
        return None
    _agree()
    return _results.get(name)
