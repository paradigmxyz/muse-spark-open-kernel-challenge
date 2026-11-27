"""Registry of the optional sm_90 Muse Spark kernels, each behind an SGLANG_OPT_MUSE_SPARK_SM90_* switch.
try_call returns None (use the stock path) when a kernel is off, unsupported or failed; a failure disables it once.
A layer with sm90_owns_storage = True has no stock fallback, so every failure on it raises OwnedStorageError."""

from __future__ import annotations

import importlib
import logging
import threading
from typing import Any, Dict, Optional, Tuple

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

KERNELS: Tuple[str, ...] = ("router", "dense", "moe", "attn_verify")

# Each adapter module exposes setup(), supports(...) and run(...); imported on first use.
IMPL_MODULES: Dict[str, str] = {
    "router": "sglang.srt.layers.muse_spark.sm90_router",
    "dense": "sglang.srt.layers.muse_spark.sm90_dense",
    "moe": "sglang.srt.layers.muse_spark.sm90_moe",
    "attn_verify": "sglang.srt.layers.muse_spark.sm90_verify_attn",
}

# Read once at import.
_ENABLED: Dict[str, bool] = {
    "router": envs.SGLANG_OPT_MUSE_SPARK_SM90_ROUTER.get(),
    "dense": envs.SGLANG_OPT_MUSE_SPARK_SM90_DENSE.get(),
    "moe": envs.SGLANG_OPT_MUSE_SPARK_SM90_MOE.get(),
    "attn_verify": envs.SGLANG_OPT_MUSE_SPARK_SM90_VERIFY_ATTN.get(),
}
# Call-site guard: False means no registry work per call.
ANY: bool = any(_ENABLED.values())

_lock = threading.Lock()
_disabled: Dict[str, str] = {}
_impls: Dict[str, Any] = {}
_ready: Dict[str, bool] = {}
# Kernels that rewrote some layer's weight storage; they can no longer be disabled.
_pinned: set = set()

if ANY:
    logger.info(
        "sm_90 Muse Spark kernels enabled: %s",
        ", ".join(name for name in KERNELS if _ENABLED[name]),
    )


class OwnedStorageError(RuntimeError):
    """A kernel that owns a layer's weight storage failed; there is no fallback."""


def enabled(name: str) -> bool:
    return _ENABLED[name] and name not in _disabled


def disabled_reason(name: str) -> Optional[str]:
    return _disabled.get(name)


def ready(name: str) -> bool:
    """True once a model has set the kernel up. Hooks on layers shared with other
    models check this, so they never build a kernel a model did not ask for."""
    return bool(_ready.get(name)) and name not in _disabled


def pin(name: str) -> None:
    with _lock:
        if name in _disabled:
            raise OwnedStorageError(
                f"cannot pin the sm_90 {name} kernel: already disabled ({_disabled[name]})"
            )
        _pinned.add(name)


def disable(name: str, reason: str) -> None:
    if name in _pinned:
        raise OwnedStorageError(
            f"the sm_90 {name} kernel owns weight storage and failed: {reason}"
        )
    with _lock:
        if name in _disabled:
            return
        _disabled[name] = reason
    logger.warning(
        "Disabling the sm_90 %s kernel, falling back to the default path: %s",
        name,
        reason,
    )


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def get(name: str) -> Optional[Any]:
    if name not in IMPL_MODULES or not enabled(name):
        return None
    if _ready.get(name):
        return _impls[name]
    with _lock:
        if _ready.get(name):
            return _impls[name]
        if name in _disabled:
            return None
        try:
            impl = _impls.get(name)
            if impl is None:
                impl = importlib.import_module(IMPL_MODULES[name])
                _impls[name] = impl
            impl.setup()
            _ready[name] = True
            return impl
        except Exception as exc:
            reason = "setup failed: " + _describe(exc)
    disable(name, reason)
    return None


def _owned(args: Tuple[Any, ...]) -> bool:
    # args[0] is a layer on owning call sites and a tensor elsewhere, which has no such attribute.
    return bool(args) and getattr(args[0], "sm90_owns_storage", False) is True


def try_call(name: str, *args: Any, **kwargs: Any) -> Optional[Any]:
    if _owned(args):
        impl = get(name)
        if impl is None:
            raise OwnedStorageError(
                f"the sm_90 {name} kernel owns this layer's storage but is not ready "
                f"({disabled_reason(name)})"
            )
        if not impl.supports(*args, **kwargs):
            raise OwnedStorageError(
                f"the sm_90 {name} kernel owns this layer's storage but does not support the call"
            )
        out = impl.run(*args, **kwargs)
        if out is None:
            raise OwnedStorageError(
                f"the sm_90 {name} kernel owns this layer's storage but returned no output"
            )
        return out
    impl = get(name)
    if impl is None:
        return None
    try:
        if not impl.supports(*args, **kwargs):
            return None
        return impl.run(*args, **kwargs)
    except Exception as exc:
        disable(name, "call failed: " + _describe(exc))
        return None
