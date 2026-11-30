"""Keep the native NVFP4 expert tensors that the Marlin repack frees, for the sm90 MoE kernel.

The clones are plain attributes (native_<name>), never Parameters, so the state dict is unchanged.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

from sglang.srt.layers.muse_spark import sm90_kernels

logger = logging.getLogger(__name__)

NATIVE_NAMES = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
)
PREFIX = "native_"

_num_commits = 0


def begin(layer: Any) -> Optional[Dict[str, Any]]:
    """Clone the native tensors of a layer the MoE kernel can take; call before the Marlin repack."""
    if not sm90_kernels.enabled("moe"):
        return None
    # Any failure here leaves this layer's Marlin weights untouched, so only this layer takes the stock path.
    try:
        from sglang.srt.layers.muse_spark import sm90_moe

        native = {name: getattr(layer, name) for name in NATIVE_NAMES}
        reason = sm90_moe.ineligible(layer, native)
        if reason is None:
            # The repack may rebind or copy into the aliases, so only a clone is a safe snapshot.
            return {name: t.detach().clone() for name, t in native.items()}
    except Exception as exc:  # never crash weight loading
        reason = f"native weight snapshot failed: {type(exc).__name__}: {exc}"
    logger.warning("Muse Spark sm90 MoE: %s; stock path for this layer", reason)
    return None


def commit(layer: Any, snap: Optional[Dict[str, Any]]) -> None:
    """Attach the clones after the Marlin repack, then let the MoE kernel take the layer."""
    # Runs the verify-attention kernel's setup during weight loading, before any graph capture.
    if sm90_kernels.enabled("attn_verify"):
        sm90_kernels.get("attn_verify")
    if snap is None:
        return
    _release_cached_memory()
    try:
        for name, tensor in snap.items():
            setattr(layer, PREFIX + name, tensor)
    except Exception as exc:
        logger.warning(
            "Muse Spark sm90 MoE: native weight attach failed; stock path for this layer: %s: %s",
            type(exc).__name__,
            exc,
        )
        _drop(layer)
        return
    # Runs the kernel's setup (including its GPU self-test) once; None if that failed.
    impl = sm90_kernels.get("moe")
    if impl is None:
        _drop(layer)
        return
    # prepare_layer returns False with nothing written (it catches failures before its first
    # write into Marlin's storage); an exception means that write has happened.
    try:
        ok = bool(impl.prepare_layer(layer))
    except Exception as exc:
        raise sm90_kernels.OwnedStorageError(
            f"Muse Spark sm90 MoE: prepare_layer raised; the layer's storage may be partly rewritten: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if ok and layer.sm90_owns_storage is True:
        sm90_kernels.pin("moe")
    elif ok:
        raise sm90_kernels.OwnedStorageError(
            "Muse Spark sm90 MoE: prepare_layer returned True without sm90_owns_storage"
        )
    else:
        _drop(layer)


def _release_cached_memory() -> None:
    global _num_commits
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    _num_commits += 1
    if _num_commits % 10 == 1:
        logger.info(
            "Muse Spark sm90 MoE: layer commit %d: allocated %.2f GB, reserved %.2f GB",
            _num_commits,
            torch.cuda.memory_allocated() / 2**30,
            torch.cuda.memory_reserved() / 2**30,
        )


def _drop(layer: Any) -> None:
    for name in NATIVE_NAMES:
        attr = PREFIX + name
        if attr in layer.__dict__:
            delattr(layer, attr)
