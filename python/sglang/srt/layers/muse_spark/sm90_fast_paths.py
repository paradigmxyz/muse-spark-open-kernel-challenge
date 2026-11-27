"""Switches and fail-open state of the Muse Spark SM90 fast paths.

Each fast path has a name here. It runs only while ``enabled(name)`` holds: the master switch
``SGLANG_ENABLE_MUSE_SPARK_SM90_FAST_PATHS`` is on, its own switch is on, and it has not failed in this process.
A path that raises while it is built, loaded or first used calls ``fail_open``: one warning with the reason, and
the stock path from then on.

A path that changes what the TP ranks exchange must be decided the same way on every rank. ``sync`` is the
collective that does it: every rank calls it at the same point of model loading, and a path any rank disabled is
then disabled on all of them.
"""

from __future__ import annotations

import logging

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

S16_MOE = "s16_moe"
S16_KERNEL_IDS = "s16_kernel_ids"
MARLIN_EP_BLOCK = "marlin_ep_block"
VERIFY_ATTN = "verify_attn"
SKINNY_GEMM = "skinny_gemm"
PROJECTION_SLICE = "projection_slice"
ROUTER_SLICE = "router_slice"
AG_NORM_FUSION = "ag_norm_fusion"
DFLASH_SHARDED_FC = "dflash_sharded_fc"
DFLASH_BONUS_EMBED = "dflash_bonus_embed"
DFLASH_PROMPT_LOOKUP = "dflash_prompt_lookup"

# name -> its own switch in ``envs`` (None: only the master switch and a stock server flag).
_SWITCHES = {
    S16_MOE: "SGLANG_ENABLE_MUSE_SPARK_S16_MOE",
    S16_KERNEL_IDS: "SGLANG_ENABLE_MUSE_SPARK_S16_KERNEL_IDS",
    MARLIN_EP_BLOCK: "SGLANG_ENABLE_MUSE_SPARK_MARLIN_EP_BLOCK",
    VERIFY_ATTN: "SGLANG_ENABLE_MUSE_SPARK_VERIFY_ATTN",
    SKINNY_GEMM: "SGLANG_ENABLE_MUSE_SPARK_SKINNY_GEMM",
    PROJECTION_SLICE: "SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SLICE",
    ROUTER_SLICE: "SGLANG_ENABLE_MUSE_SPARK_ROUTER_SLICE",
    AG_NORM_FUSION: "SGLANG_ENABLE_MUSE_SPARK_SM90_AG_NORM_FUSION",
    DFLASH_SHARDED_FC: "SGLANG_ENABLE_DFLASH_SHARDED_FC",
    DFLASH_BONUS_EMBED: "SGLANG_ENABLE_DFLASH_BONUS_ONLY_EMBED",
    DFLASH_PROMPT_LOOKUP: "SGLANG_ENABLE_DFLASH_PROMPT_LOOKUP",
}

_state: dict[str, bool] = {}  # name -> enabled, resolved on first use
_failed: dict[str, str] = {}  # name -> why it was disabled in this process


def enabled(name: str) -> bool:
    state = _state.get(name)
    if state is None:
        switch = _SWITCHES[name]
        state = _state[name] = bool(
            envs.SGLANG_ENABLE_MUSE_SPARK_SM90_FAST_PATHS.get()
            and (switch is None or getattr(envs, switch).get())
        )
    return state


def disable(name: str, reason: str) -> None:
    """Turn ``name`` off for the rest of the process; the first call logs the one warning."""
    was_enabled = enabled(name)
    _state[name] = False
    if name not in _failed:
        _failed[name] = reason
        if was_enabled:
            logger.warning(
                "Muse Spark SM90 fast path '%s' is disabled, the stock path runs instead: %s", name, reason
            )


def fail_open(name: str, error: BaseException) -> None:
    disable(name, f"{type(error).__name__}: {str(error)[:400]}")


def sync(group=None) -> None:
    """Make every rank of the TP group agree on the disabled paths.

    A collective: each rank must call it at the same point (model construction and weight post-processing run the
    same steps in the same order on every rank). A single rank has nothing to agree on.
    """
    if group is None:
        from sglang.srt.runtime_context import get_parallel

        group = get_parallel().tp_group
    if group is None or group.world_size <= 1:
        return
    for rank, failed in enumerate(group.all_gather_object(dict(_failed))):
        for name, reason in failed.items():
            if name not in _failed:
                disable(name, f"rank {rank}: {reason}")
