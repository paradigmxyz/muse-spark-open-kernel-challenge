# SPDX-License-Identifier: Apache-2.0
"""In-chunk expert balancing kernels for Muse Spark SP prefill (muse_spark/moe_inchunk.cuh) and the plan's mirror."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

RANKS = 8
LOCAL_EXPERTS = 32
CLASSES = 64


@cache_once
def moe_inchunk_module(slots: int) -> Module:
    """count / plan / pull for ``slots`` replica slots per rank."""
    names = ("count", "plan", "pull")
    return load_jit(
        "muse_spark_moe_inchunk",
        slots,
        cuda_files=["muse_spark/moe_inchunk.cuh"],
        cuda_wrappers=[(name, f"msp_inchunk::{name}") for name in names],
        extra_cuda_cflags=[f"-DMSP_SLOTS={slots}"],
    )


def plan_reference(
    counts: List[int], rank: int, slots: int, pull: int
) -> Tuple[List[int], List[int]]:
    """plan_kernel in Python ints: (tab [256], src [slots]) of ``rank`` for routes per expert ``counts``."""
    experts = RANKS * LOCAL_EXPERTS
    take, sent = [CLASSES] * experts, [0] * experts
    load, used = [0] * RANKS, [0] * RANKS
    tab, src = [0] * experts, [-1] * slots
    for e in range(experts):
        if e // LOCAL_EXPERTS == rank:
            tab[e] = (e % LOCAL_EXPERTS) | CLASSES << 16
        load[e // LOCAL_EXPERTS] += counts[e] * CLASSES
    mean = sum(load) // RANKS
    cost = pull * CLASSES
    target = mean + cost
    least = max(cost, mean >> 6)
    dead = set()
    for _ in range(RANKS * slots + RANKS):
        alive = [r for r in range(RANKS) if r not in dead]
        if not alive:
            break
        source = max(alive, key=lambda r: (load[r], -r))  # first maximum
        free = [r for r in range(RANKS) if r != source and used[r] < slots]
        if not free:
            break
        to = min(free, key=lambda r: (load[r], r))  # first minimum
        amount = min(load[source] - target, target - load[to] - cost)
        if amount <= least:
            break
        best, classes, moved = -1, 0, least
        for e in range(source * LOCAL_EXPERTS, (source + 1) * LOCAL_EXPERTS):
            c = counts[e]
            if c == 0 or sent[e] >> to & 1:
                continue
            k = min(amount // c, take[e])
            if k * c > moved:
                best, classes, moved = e, k, k * c
        if best < 0:
            dead.add(source)
            continue
        take[best] -= classes
        sent[best] |= 1 << to
        load[source] -= moved
        load[to] += moved + cost
        if source == rank:
            tab[best] = (best % LOCAL_EXPERTS) | take[best] << 16
        if to == rank:
            j = used[to]
            tab[best] = (
                (LOCAL_EXPERTS + j) | take[best] << 8 | (take[best] + classes) << 16
            )
            src[j] = best
        used[to] += 1
    return tab, src
