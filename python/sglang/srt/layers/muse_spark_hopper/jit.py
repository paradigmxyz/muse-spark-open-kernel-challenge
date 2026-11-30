"""Builds the Hopper kernels (csrc/) with SGLang's JIT extension loader on threads overlapping the checkpoint load:
the experts' extension and the verify attention's, each agreed by the ranks and joined before any repack or capture.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, List, Optional, Tuple

import torch

CSRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
NAME = "sglang_muse_spark_hopper"
# One translation unit per source, so ninja compiles them in parallel.
SOURCES = ("r3.cu", "moe_v3.cu", "bindings.cpp")
# The verify attention (attn_vj.py): an extension of its own
VERIFY_NAME = NAME + "_vj"
VERIFY_SOURCES = ("attn_vj.cu", "attn_vj_bindings.cpp")
CFLAGS = ("-O3", "-std=c++20")
CUDA_FLAGS = ("-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a")
# A build still running this long after join() counts as failed.
JOIN_TIMEOUT_S = 600.0


class _Build:
    """One extension's build on a background thread."""

    def __init__(self, name: str = NAME, names: Tuple[str, ...] = SOURCES) -> None:
        self.name, self.names = name, names
        self.thread: Optional[threading.Thread] = None
        self.module: Any = None
        self.error: Optional[BaseException] = None
        self.seconds = 0.0
        self.abandoned = False  # join() timed out: a late result is dropped
        self.result: Any = None  # what join() returned: the only module the hooks use

    def sources(self) -> List[str]:
        return [os.path.join(CSRC, s) for s in self.names]

    def _compile(self, since: float) -> None:
        try:
            from sglang.srt.utils.cpp_extension_loader import (
                load_extension_with_recovery,
            )

            self.module = load_extension_with_recovery(
                self.name,
                self.sources(),
                extra_cflags=CFLAGS,
                extra_cuda_cflags=CUDA_FLAGS,
            )
        except (
            Exception
        ) as e:  # noqa: BLE001 - reported by join() and agreed on every rank
            self.error = e
        self.seconds = time.time() - since

    def start(self) -> None:
        self.thread = threading.Thread(
            target=self._compile,
            args=(time.time(),),
            name=f"{self.name}-jit",
            daemon=True,
        )
        self.thread.start()

    def join(self, timeout: float) -> Any:
        if self.thread is None or self.abandoned:
            return None
        self.thread.join(timeout)
        if self.thread.is_alive():
            self.abandoned = True
            self.error = TimeoutError(
                f"the kernel build was not done {timeout:.0f} s after join()"
            )
            return None
        self.result = self.module  # (the thread has ended: no race with it)
        return self.result


_BUILD = _Build()
_VERIFY_BUILD = _Build(VERIFY_NAME, VERIFY_SOURCES)


def _build(verify: bool) -> _Build:
    return _VERIFY_BUILD if verify else _BUILD


def _with_verify() -> bool:
    from .config import from_env

    config = from_env()
    return (
        config.verify_layer
        and config.verify_attention
        and all(os.path.isfile(p) for p in _VERIFY_BUILD.sources())
    )


def sources(verify: bool = False) -> List[str]:
    """The experts' extension's sources, or with verify the verify attention's."""
    return _build(verify).sources()


def available() -> bool:
    """A CUDA (not ROCm) sm_90 device, and every source of the experts' extension present."""
    return (
        torch.version.hip is None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and all(os.path.isfile(p) for p in sources())
    )


def start() -> bool:
    """Starts the builds once, side by side. False when this machine cannot build the kernels."""
    if _BUILD.thread is not None:
        return True
    if not available():
        return False
    _BUILD.start()
    if _with_verify():
        _VERIFY_BUILD.start()
    return True


def join(timeout: float = JOIN_TIMEOUT_S, verify: bool = False) -> Any:
    """The module (with verify, the verify attention's), or None if its build did not start, failed or timed out."""
    return _build(verify).join(timeout)


def module(verify: bool = False) -> Any:
    """The module join() returned, or None."""
    return _build(verify).result


def started(verify: bool = False) -> bool:
    return _build(verify).thread is not None


def seconds(verify: bool = False) -> float:
    """How long the build took."""
    return _build(verify).seconds


def error_text(limit: int = 1500, verify: bool = False) -> str:
    """The end of the build error (where the compiler's message is), or ""."""
    e = _build(verify).error
    return "" if e is None else f"{type(e).__name__}: {e}"[-limit:]


def agree(ok: bool) -> bool:
    """True only if every rank of the TP group says ok (a MIN all-reduce on its CPU group); every rank calls it at
    the same point, outside any capture."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return ok
    from sglang.srt.distributed import get_tp_group

    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=get_tp_group().cpu_group)
    return bool(flag.item())


def agree_all(flags: List[bool]) -> List[bool]:
    """agree() for a list: each entry True only if it is True on every rank. Every rank passes the same length."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return list(flags)
    from sglang.srt.distributed import get_tp_group

    t = torch.tensor([1 if f else 0 for f in flags], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=get_tp_group().cpu_group)
    return [bool(v) for v in t.tolist()]
