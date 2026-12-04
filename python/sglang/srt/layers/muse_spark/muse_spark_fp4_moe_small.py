# Modified by EdDiboi, 2026-11-05: new file. Startup decision for the small-batch NVFP4 MoE engine
# (kernels/ops/moe/nvfp4_marlin_moe_small.py) used by muse_spark_fp4_moe.py.
# Modified by EdDiboi, 2026-11-07: the range is decided once from per-size timings summed over the TP
# group (numerics pass/fail stays all-ranks), and an optional pinned range (PINNED_MIN_TOKENS /
# PINNED_MAX_TOKENS) that the timing only guards against a clear loss.
# Modified by EdDiboi, 2026-11-13: keep the decision line for a repeat at the first request;
# float32 check inputs whatever the loader's default dtype.
# Modified by EdDiboi, 2026-11-14: compares first, then timings of one TP-agreed launch variant
# (PDL off and/or no split-K when the default launch fails); scratch poisoned before every
# checked call; NaN-safe gate; reference NaN no longer passes; EP local-id run compared; one
# diagnostic line naming the first failing case, tensor and index.
# Modified by EdDiboi, 2026-11-15: a fallback launch variant is adopted only when every failing
# rank's V0 rerun of its first failing case fails again (a V0 failure that does not reproduce
# turns E off on every rank); an unexpected error between the agreements becomes this rank's
# failure instead of skipping a collective; counters are checked after the local-id run too.
# Modified by EdDiboi, 2026-11-18: comment wording only.
# Modified by EdDiboi, 2026-11-19: the default launch (V0) runs without split-K, which becomes a
# fallback variant; the timing grid is every power of two (TEST_GROWTH 2).
"""Startup decision for the small-batch NVFP4 MoE engine.

Before the engine replaces Marlin's GEMMs, it is compared with the Marlin path on a
layer's real weights, and both paths are timed as CUDA-graph replays. The comparisons run
first, for the default launch (V0, no split-K); if V0 fails on any rank, every rank also
checks three launch variants with the same device code (K2 without PDL, split-K, both), and the
first variant that passes on every rank is the one timed and served, provided each failing
rank's V0 failure reproduced on a rerun (else the engine stays off). Each size's times
are summed over the TP ranks, and the engine is enabled on the batch sizes where the sums
win (or on a pinned range unless the sums show a clear loss there). The layer passes its
expert paths in as callables, so this module does not depend on the layer class. A
failed check leaves Marlin in place; a device fault or hang in the check raises, since
the CUDA context cannot be recovered.
"""

from __future__ import annotations

import functools
import logging
import math
import statistics
import time
from typing import Any, Callable, Optional

import msgspec
import torch
import torch.nn.functional as F

from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.distributed import get_tp_group

logger = logging.getLogger(__name__)

# (hidden_states [M, H] bf16, topk_scores [M, top_k], topk_ids [M, top_k], *, ids_are_local=False)
# -> (expert outputs [M, top_k, H], local expert id per route or -1). ids_are_local: topk_ids
# already hold local expert ids, as the router writes them under expert parallelism. The engine
# also takes use_pdl and split_k keywords (a Variant's launch switches).
ExpertsFn = Callable[..., tuple[torch.Tensor, torch.Tensor]]

# The check times both paths at M = min_tokens, then each TEST_GROWTH^i above it, up to the engine's
# token cap, and enables the engine on the tested range where it beats Marlin at every tested M by
# MIN_SPEEDUP, with each path's times summed over the TP ranks. Arbitrary margin over timing noise;
# the grid times every power of two (under a second of startup per size).
MIN_SPEEDUP = 1.05
TEST_GROWTH = 2
# Once set (from GPU logs of the summed per-size timings), the engine's range on every launch,
# clamped to [min_tokens, token cap]; either alone pins that end, the other end being min_tokens or
# the cap. The timing then only turns the engine off if, summed over the TP ranks, it is more than
# PINNED_MAX_SLOWDOWN slower than Marlin at a timed size in the range (the range's ends are always
# timed). The numerics check still gates it. Pin engine crossovers, not workload batch sizes. While
# both are None, the range comes from the timings, which near a crossover can differ between launches.
PINNED_MIN_TOKENS: Optional[int] = None
PINNED_MAX_TOKENS: Optional[int] = None
PINNED_MAX_SLOWDOWN = 1.05
# Routings per timed graph, so replays do not keep re-reading one expert set from L2.
TIMING_CASES = 4
# Under expert parallelism, also time routings whose local experts are this many times as popular as the
# others (load imbalance between EP ranks).
HOT_WEIGHTS = (2, 4)
NEEDS_SM90 = "needs an SM90 GPU"
# Arbitrary; the check takes a few seconds, so this only turns a hang into an error.
SELF_TEST_TIMEOUT_S = 120.0
DISABLE_HINT = "set SGLANG_OPT_MUSE_NVFP4_SMALL_BATCH_MOE=0 to skip the engine"
# Written into the engine's scratch before every checked call: a bf16 quiet NaN whose payload no
# arithmetic produces (computed NaNs are 0x7FC0), and an fp32 NaN for the split-K partials. A
# value read back unchanged was never written.
SENTINEL_BF16 = 0x7FC1
SENTINEL_FP32 = 0x7FC00ABC
# Routes per pre-job in the device planner (nvfp4_marlin_moe_small.cuh kJobTokens).
PLAN_JOB_TOKENS = 32
# Log collectors may cut long lines; the diagnostic leads the decision line so it survives a cut.
DIAG_MAX_CHARS = 600


class SmallMoeDeviceError(RuntimeError):
    """A device fault or hang in the startup check: the CUDA context is lost."""


# Errors that mean the CUDA context is lost.
DEVICE_ERRORS = (SmallMoeDeviceError,)


def wait_for_device(device: torch.device, what: str) -> None:
    """Polls the queued work instead of synchronizing, so a hung kernel ends startup with an error."""
    try:
        done = torch.cuda.Event()
        done.record(torch.cuda.current_stream(device))
        deadline = time.monotonic() + SELF_TEST_TIMEOUT_S
        while not done.query():
            if time.monotonic() > deadline:
                raise SmallMoeDeviceError(
                    f"Muse NVFP4 small-batch MoE startup check: {what} did not finish in "
                    f"{SELF_TEST_TIMEOUT_S:.0f} s (device hang); {DISABLE_HINT}"
                )
            time.sleep(0.001)
    except SmallMoeDeviceError:
        raise
    except Exception as exc:  # a CUDA error here is sticky
        raise SmallMoeDeviceError(
            f"Muse NVFP4 small-batch MoE startup check faulted the CUDA context "
            f"({what}); {DISABLE_HINT}"
        ) from exc


class SmallMoeDecision(msgspec.Struct, frozen=True):
    workspace: Any  # Nvfp4MarlinMoeWorkspace, or None when disabled
    min_tokens: int
    max_tokens: int
    # The launch switches of the variant that passed the check on every rank.
    use_pdl: bool = True
    split_k: bool = True


OFF = SmallMoeDecision(workspace=None, min_tokens=0, max_tokens=0)


class Variant(msgspec.Struct, frozen=True):
    """One launch configuration of the same device code."""

    name: str
    use_pdl: bool
    split_k: bool


# Checked in this order; V0 is the default launch, the others only run when V0 fails on a rank.
# Without split-K, a job whose activations need a k-split runs as jobs of at most 8 tokens, with no
# partial stores, fences or last-arriver sums. Each name is "V<i> <switches>"; logs print one word or both.
VARIANTS = (
    Variant(name="V0 ks1", use_pdl=True, split_k=False),
    Variant(name="V1 pdl0", use_pdl=False, split_k=False),
    Variant(name="V2 splitk", use_pdl=True, split_k=True),
    Variant(name="V3 splitk_pdl0", use_pdl=False, split_k=True),
)
# Failure kinds of one compared case; the index goes into the failure code all-reduced over TP.
FAIL_KINDS = ("exc", "x", "ids", "ref", "y", "out", "ctr", "dead", "diff", "idsL", "dev")
# Case index of a failure outside the cases (workspace or setup); codes are 1 + case * 16 + kind.
SETUP_CASE = 63
# Counts of a failing compare that every rank shares, so the logged rank's line can show another
# rank's failure: live y non-finite / sentinel / NaN / Inf elements, whole rows, 128-column blocks,
# first sorted position and channel, inter non-finite / sentinel, nonzero counters after the call.
STAT_FIELDS = ("bad", "sent", "nan", "inf", "rows", "blk", "q", "ch", "ibad", "isent", "ctr")
# Rerun results of V0's first failing case: V0 again (same or different failure), then V1..V3
# (0 = not run).
RERUN_PASS, RERUN_SAME, RERUN_DIFF, RERUN_FAIL = 1, 2, 3, 4


class RoutingShape(msgspec.Struct, frozen=True):
    hidden_size: int
    top_k: int
    num_experts: int  # global
    local_offset: int  # global id of the first local expert
    num_local_experts: int

    @property
    def expert_parallel(self) -> bool:
        return self.num_local_experts != self.num_experts


class TimingGrid(msgspec.Struct, frozen=True):
    """What the check times, the same on every TP rank: sizes x routings, each engine then Marlin."""

    token_sizes: tuple[int, ...]  # ascending
    routings: tuple[tuple[str, int], ...]  # (label, local_weight)
    pinned: Optional[tuple[int, int]]  # (min, max) from PINNED_*_TOKENS, clamped; None = unpinned

    @property
    def keys(self) -> list[tuple[int, str]]:
        return [(m, label) for m in self.token_sizes for label, _ in self.routings]


def pinned_range(min_tokens: int, cap: int) -> Optional[tuple[int, int]]:
    """The pinned range clamped to [min_tokens, cap]; None while neither end is pinned."""
    if PINNED_MIN_TOKENS is None and PINNED_MAX_TOKENS is None:
        return None
    lo = max(min_tokens, PINNED_MIN_TOKENS or min_tokens)
    hi = min(cap, cap if PINNED_MAX_TOKENS is None else PINNED_MAX_TOKENS)
    return lo, hi


def timing_grid(shape: RoutingShape, min_tokens: int, cap: int) -> TimingGrid:
    routings = [("uniform", 1)]
    if shape.expert_parallel:
        routings += [(f"hot{w}", w) for w in HOT_WEIGHTS]
    pinned = pinned_range(min_tokens, cap)
    sizes = set(test_token_sizes(min_tokens, cap))
    if pinned is not None and pinned[0] <= pinned[1]:
        sizes |= set(pinned)
    return TimingGrid(
        token_sizes=tuple(sorted(sizes)), routings=tuple(routings), pinned=pinned
    )


# (num_tokens, routing label, engine ms, Marlin ms) per grid key, in TimingGrid.keys order.
Timings = list[tuple[int, str, float, float]]


# One decision and one workspace per device, shared by every layer (they run on one stream).
_decisions: dict[int, SmallMoeDecision] = {}
_off_logged: set[int] = set()
# This process's decision as logged ("" before it is made), for startup_note().
_decision_line = ""


def startup_note() -> str:
    """This process's decision line; weight loading can scroll out of a capped server log."""
    return _decision_line


def log_off(device: torch.device, reason: str) -> None:
    global _decision_line
    _decision_line = _decision_line or f"Muse NVFP4 small-batch MoE off: {reason}"
    # Once per device at INFO, so an unexpected fallback shows in the server log; off-SM90 is expected.
    if reason == NEEDS_SM90 or device.index in _off_logged:
        logger.debug("Muse NVFP4 small-batch MoE off for this layer: %s", reason)
        return
    _off_logged.add(device.index)
    logger.info("Muse NVFP4 small-batch MoE off: %s", reason)


def decision_for_device(
    device: torch.device, decide: Callable[[], SmallMoeDecision]
) -> SmallMoeDecision:
    """The device's cached decision; the first caller runs ``decide``, at most once per device."""
    decision = _decisions.get(device.index)
    if decision is None:
        # Cached as off first, so an error in ``decide`` never repeats the check (or its collective).
        _decisions[device.index] = OFF
        decision = decide()
        _decisions[device.index] = decision
    return decision


def decide(
    device: torch.device,
    *,
    grid: TimingGrid,
    prepare: Callable[[], Any],
    start_check: Callable[[Any], "SelfCheck"],
) -> SmallMoeDecision:
    """Build the workspace, check the launch variants, agree on one over TP, time it, decide a range.

    Every rank runs the same collectives in the same order on every path. Raises
    SmallMoeDeviceError after the agreements if the check hung or faulted the device.
    """
    global _decision_line
    state = _CheckState()
    try:
        workspace = prepare()
        state.check = start_check(workspace)
        state.v0 = state.check.compare_variant(0)
    except DEVICE_ERRORS as exc:
        state.fault = exc
    except Exception as exc:
        state.error = f"startup check failed: {exc!r}"
    adopted, ladder = _agree_on_variant(state, grid)
    try:
        values, summary, diag = _time_adopted(
            state, device=device, grid=grid, adopted=adopted, ladder=ladder
        )
    except Exception as exc:  # this rank fails, but still reaches the timing agreement
        state.note_error("the check after the variant agreement", exc)
        values, summary, diag = None, state.error, f"E diag r{state.rank} unavailable"
    # Reached by every rank whatever happened above (the all-reduce runs on the CPU group).
    passed, sums, num_ranks = agree_on_timings(grid, values)
    if state.fault is not None:
        raise state.fault
    if not passed:
        if adopted is None:
            why = state.flaky or "no launch variant passed the check on every rank"
        else:
            why = "the check failed on %s" % (
                "this rank" if values is None else "another rank"
            )
        _decision_line = " | ".join(
            part for part in (f"Muse NVFP4 small-batch MoE disabled: {why}", diag, summary) if part
        )
        logger.warning("%s", _decision_line)
        return OFF
    variant = VARIANTS[adopted]
    (min_tokens, max_tokens), reason = range_from_timings(grid, sums)
    summed = " ".join(
        f"M{m} {label} {1e3 * e / num_ranks:.1f}/{1e3 * t / num_ranks:.1f}"
        for (m, label), (e, t) in zip(grid.keys, sums)
    )
    pinned = "" if grid.pinned is None else " (pinned %d..%d)" % grid.pinned
    summary = (
        f"rank mean us engine/Marlin over {num_ranks} ranks{pinned}: {summed} | "
        f"this rank: {summary}"
    )
    if max_tokens == 0:
        _decision_line = (
            f"Muse NVFP4 small-batch MoE disabled: {reason} | {diag} | {summary}"
        )
        logger.warning("%s", _decision_line)
        return OFF
    launch = "" if adopted == 0 else f" with launch {variant.name}"
    _decision_line = (
        f"Muse NVFP4 small-batch MoE on for {min_tokens} <= M <= {max_tokens}{launch} | "
        f"{diag} | {summary}"
    )
    logger.info("%s", _decision_line)
    return SmallMoeDecision(
        workspace=state.check.workspace,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        use_pdl=variant.use_pdl,
        split_k=variant.split_k,
    )


def _time_adopted(
    state: "_CheckState",
    *,
    device: torch.device,
    grid: TimingGrid,
    adopted: Optional[int],
    ladder: list[int],
) -> tuple[Optional[list[float]], str, str]:
    """This rank's timing payload (None if it cannot pass), check summary and diagnostic line."""
    timings, summary = None, state.error or state.first_failure_text()
    if state.can_pass and adopted is not None:
        try:
            timings, summary = state.check.time_variant(adopted)
            state.check.reset_scratch()
        except DEVICE_ERRORS as exc:
            state.fault = exc
        except Exception as exc:
            timings, summary = None, f"timing failed: {exc!r}"
    try:
        diag = state.diag_line(grid=grid, ladder=ladder, adopted=adopted)
    except Exception as exc:
        state.note_error("the diagnostic line", exc)
        diag = f"E diag r{state.rank} line failed: {exc!r}"[:DIAG_MAX_CHARS]
    if state.fault is None:
        try:
            wait_for_device(device, "the check's last kernels")
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        except SmallMoeDeviceError as exc:
            state.fault = exc
        except Exception as exc:  # a sticky CUDA error the poll did not see
            state.fault = SmallMoeDeviceError(
                f"Muse NVFP4 small-batch MoE startup check faulted the CUDA context; {DISABLE_HINT}"
            )
            state.fault.__cause__ = exc
    values = timing_values(grid, timings) if state.can_pass else None
    if values is None and timings is not None:
        summary = f"timings unusable | {summary}"
    if state.error and state.error not in summary:
        summary = f"{state.error} | {summary}"
    return values, summary, diag


class _CheckState:
    """This rank's progress through decide(): the check, its results and any failure."""

    def __init__(self) -> None:
        self.check: Optional[SelfCheck] = None
        self.v0: Optional[list[CaseResult]] = None
        self.fault: Optional[BaseException] = None
        self.error = ""
        # Set on every rank when some rank's V0 failure passed its rerun: the engine stays off.
        self.flaky = ""
        self.reruns = ""
        self.rerun_codes = [0] * len(VARIANTS)
        self.rank_codes: list[int] = []
        self.rank_stats: list[list[int]] = []
        self.rank_reruns: list[list[int]] = []
        self.rank = 0

    @property
    def v0_ok(self) -> bool:
        return self.v0 is not None and all(r.ok for r in self.v0)

    @property
    def can_pass(self) -> bool:
        return self.fault is None and not self.error

    def note_error(self, where: str, exc: BaseException) -> None:
        """An unexpected error on this rank: it fails the check from here on, and still runs
        every later collective with failure payloads."""
        if isinstance(exc, DEVICE_ERRORS):
            self.fault = self.fault or exc
        else:
            self.error = self.error or f"{where} failed: {exc!r}"[:300]

    def failure_code(self) -> int:
        if self.v0 is None or (self.v0_ok and not self.can_pass):
            return 1 + SETUP_CASE * 16 + (FAIL_KINDS.index("dev") if self.fault else 0)
        for index, result in enumerate(self.v0):
            if not result.ok:
                return 1 + index * 16 + FAIL_KINDS.index(result.kind)
        return 0

    def first_failure_text(self) -> str:
        for result in self.v0 or ():
            if not result.ok:
                return result.text
        return ""

    def failure_stats(self) -> list[float]:
        for result in self.v0 or ():
            if not result.ok and result.stats:
                return [float(v) for v in result.stats]
        return [0.0] * len(STAT_FIELDS)

    def other_rank_detail(self, labels: list[str]) -> str:
        """The lowest other failing rank's counts and reruns (the log keeps one rank's line)."""
        for r, code in enumerate(self.rank_codes):
            if code and r != self.rank:
                stats = " ".join(f"{k}={v}" for k, v in zip(STAT_FIELDS, self.rank_stats[r]))
                text = f"r{r} {decode_failure(code, labels)} {stats}"
                if self.rank_reruns and any(self.rank_reruns[r]):
                    names = ["rep"] + [v.name.split()[1] for v in VARIANTS[1:]]
                    words = {0: "-", RERUN_PASS: "pass", RERUN_SAME: "same", RERUN_DIFF: "diff", RERUN_FAIL: "FAIL"}
                    text += " " + " ".join(
                        f"{n}={words.get(c, c)}" for n, c in zip(names, self.rank_reruns[r])
                    )
                return text
        return ""

    def diag_line(
        self, *, grid: TimingGrid, ladder: list[int], adopted: Optional[int]
    ) -> str:
        labels = case_labels(grid)
        world = len(self.rank_codes) or 1
        failed = [
            f"{r}:{decode_failure(code, labels)}"
            for r, code in enumerate(self.rank_codes)
            if code
        ]
        verdict = (self.flaky or "off") if adopted is None else f"adopted {VARIANTS[adopted].name}"
        if not failed and adopted == 0:
            return f"E check V0 ok on {world} ranks ({len(labels)} cases)"
        head = f"E diag r{self.rank} "
        if self.v0 is None:
            head += f"setup FAIL {(self.error or repr(self.fault))[:120]}"
        elif self.v0_ok:
            head += f"V0 ok {len(self.v0)}/{len(self.v0)}"
        else:
            index = next(i for i, r in enumerate(self.v0) if not r.ok)
            result = self.v0[index]
            fails = [labels[i] for i, r in enumerate(self.v0) if not r.ok]
            listed = " ".join(fails[:4]) + (f" +{len(fails) - 4}" if len(fails) > 4 else "")
            head += (
                f"V0 FAIL #{index} {labels[index]} {result.kind} {result.detail} | "
                f"{self.reruns} | V0 fails {len(fails)}/{len(self.v0)}: {listed}"
            )
        passes = " ".join(f"{VARIANTS[i].name.split()[0]}={n}" for i, n in enumerate(ladder))
        line = f"{head} | pass/{world} {passes} | ranks fail {','.join(failed) or 'none'} | {verdict}"
        other = self.other_rank_detail(labels)
        if other:
            line += f" | {other}"
        return " ".join(line.split())[:DIAG_MAX_CHARS]


def _agree_on_variant(
    state: _CheckState, grid: TimingGrid
) -> tuple[Optional[int], list[int]]:
    """The first launch variant that passed on every rank (None if none), and the pass counts.

    One SUM all-reduce of [V0 pass, failure code per rank, failure counts per rank]; only if V0
    failed on some rank, every rank checks V1..V3 and a second SUM all-reduce of [their pass flags,
    rerun results per rank] follows. Each rank reaches both on every path (whether the second
    runs depends only on the first's sums), and an unexpected error on a rank only turns it into
    a failing rank. Each rank writes only its own slots. A fallback variant is adopted only if
    every failing rank's V0 rerun failed again; if one passed (flaky), none is adopted.
    """
    rank, world = tp_rank_and_size()
    state.rank = rank
    size = 1 + world * (1 + len(STAT_FIELDS))
    try:
        first = _first_payload(state, rank=rank, world=world)
        if len(first) != size:
            raise ValueError(f"first agreement payload has {len(first)} values, not {size}")
    except Exception as exc:
        state.note_error("the first agreement's payload", exc)
        first = [0.0] * size
        first[1 + rank] = float(1 + SETUP_CASE * 16)
    sums = all_reduce_sum(first)
    ladder = [round(sums[0])]
    try:
        _read_first_sums(state, sums=sums, world=world)
    except Exception as exc:
        state.note_error("reading the first agreement", exc)
    if ladder[0] == world:
        return 0, ladder
    passes = _check_other_variants(state)
    size = len(VARIANTS) - 1 + world * len(VARIANTS)
    try:
        second = passes + _rerun_payload(state, rank=rank, world=world)
        if len(second) != size:
            raise ValueError(f"second agreement payload has {len(second)} values, not {size}")
    except Exception as exc:
        state.note_error("the second agreement's payload", exc)
        second = [0.0] * size
    sums = all_reduce_sum(second)
    try:
        return _adopt(state, sums=sums, ladder=ladder, world=world, grid=grid), ladder
    except Exception as exc:
        state.note_error("reading the second agreement", exc)
        return None, ladder


def _first_payload(state: _CheckState, *, rank: int, world: int) -> list[float]:
    num_stats = len(STAT_FIELDS)
    codes = [0.0] * world
    codes[rank] = float(state.failure_code())
    stats = [0.0] * (world * num_stats)
    stats[rank * num_stats : (rank + 1) * num_stats] = state.failure_stats()
    return [1.0 if state.v0_ok and state.can_pass else 0.0] + codes + stats


def _read_first_sums(state: _CheckState, *, sums: list[float], world: int) -> None:
    num_stats = len(STAT_FIELDS)
    state.rank_codes = [round(c) for c in sums[1 : 1 + world]]
    state.rank_stats = [
        [round(v) for v in sums[1 + world + r * num_stats : 1 + world + (r + 1) * num_stats]]
        for r in range(world)
    ]


def _check_other_variants(state: _CheckState) -> list[float]:
    """This rank's pass flags of V1..V3, all 0 if it cannot pass; a rank whose V0 failed first
    reruns its first failing case (state.reruns, state.rerun_codes)."""
    passes = [0.0] * (len(VARIANTS) - 1)
    if not state.can_pass or state.check is None:
        return passes
    try:
        if state.v0 is not None and not state.v0_ok:
            state.reruns, state.rerun_codes = state.check.rerun_first_failure(state.v0)
        return [
            1.0 if all(r.ok for r in state.check.compare_variant(i)) else 0.0
            for i in range(1, len(VARIANTS))
        ]
    except Exception as exc:
        state.note_error("variant check", exc)
        return passes


def _rerun_payload(state: _CheckState, *, rank: int, world: int) -> list[float]:
    reruns = [0.0] * (world * len(VARIANTS))
    reruns[rank * len(VARIANTS) : (rank + 1) * len(VARIANTS)] = [float(c) for c in state.rerun_codes]
    return reruns


def _adopt(
    state: _CheckState, *, sums: list[float], ladder: list[int], world: int, grid: TimingGrid
) -> Optional[int]:
    """Read the second agreement (extends ``ladder``); the adopted variant, the same on every rank.

    A fallback variant is adopted only if every failing rank's rerun of V0's first failing case
    failed again; a rerun that passed means the failure did not reproduce, and the engine stays off.
    """
    num_other = len(VARIANTS) - 1
    ladder += [round(s) for s in sums[:num_other]]
    flat = [round(v) for v in sums[num_other:]]
    state.rank_reruns = [flat[r * len(VARIANTS) : (r + 1) * len(VARIANTS)] for r in range(world)]
    failing = [r for r, code in enumerate(state.rank_codes) if code]
    flaky = [r for r in failing if state.rank_reruns[r][0] == RERUN_PASS]
    if flaky:
        labels = case_labels(grid)
        cases = ",".join(f"r{r} {decode_failure(state.rank_codes[r], labels)}" for r in flaky)
        state.flaky = f"V0 failure did not reproduce (flaky): E off {cases}"
        return None
    if not all(state.rank_reruns[r][0] in (RERUN_SAME, RERUN_DIFF) for r in failing):
        return None
    return next((i for i, n in enumerate(ladder) if n == world), None)


def tp_rank_and_size() -> tuple[int, int]:
    if torch.distributed.is_initialized():
        group = get_tp_group()
        if group.world_size > 1:
            return group.rank_in_group, group.world_size
    return 0, 1


def all_reduce_sum(values: list[float]) -> list[float]:
    """SUM over the TP group's CPU group (unchanged on a single rank)."""
    local = torch.tensor(values, dtype=torch.float64)
    if torch.distributed.is_initialized():
        group = get_tp_group()
        if group.world_size > 1:
            torch.distributed.all_reduce(
                local, op=torch.distributed.ReduceOp.SUM, group=group.cpu_group
            )
    return local.tolist()


def case_labels(grid: TimingGrid) -> list[str]:
    """Short labels of the check's cases in run order; the same on every rank."""
    labels = [
        f"M{m}/{'h' + label[3:] if label.startswith('hot') else label[0]}"
        for m in grid.token_sizes
        for label, _ in grid.routings
    ]
    labels.append(f"conc/M{grid.token_sizes[-1]}")
    if len(grid.routings) > 1:  # expert parallel
        labels.append("remote/M16")
    return labels


def decode_failure(code: int, labels: list[str]) -> str:
    case, kind = divmod(code - 1, 16)
    label = "setup" if case == SETUP_CASE else (labels[case] if case < len(labels) else f"#{case}")
    return f"{label}.{FAIL_KINDS[kind] if kind < len(FAIL_KINDS) else kind}"


def timing_values(
    grid: TimingGrid, timings: Optional[Timings]
) -> Optional[list[float]]:
    """This rank's (engine ms, Marlin ms) per grid key, flattened; None if any is missing or bad."""
    if timings is None or [(m, label) for m, label, _, _ in timings] != grid.keys:
        return None
    values = [float(t) for _, _, e, t_m in timings for t in (e, t_m)]
    if not all(math.isfinite(t) and t > 0 for t in values):
        return None
    return values


def agree_on_timings(
    grid: TimingGrid, values: Optional[list[float]]
) -> tuple[bool, list[tuple[float, float]], int]:
    """Sum the ranks' timings over the TP group, whose all-reduce sums the MoE outputs.

    ``values`` is None on a rank whose check failed. Returns (every rank passed, summed
    (engine, Marlin) ms per grid key, number of ranks). Ranks that took different paths would
    make every step wait for the slower one, so all ranks decide from the same sums.
    """
    length = 2 * len(grid.keys)
    # [ranks that passed, timings...]; a failed rank sends zeros. The pass count reaching the
    # world size is the MIN (all-ranks) of the ranks' pass flags.
    local = torch.tensor(
        [0.0] * (1 + length) if values is None else [1.0] + values, dtype=torch.float64
    )
    num_ranks = 1
    if torch.distributed.is_initialized():
        group = get_tp_group()
        if group.world_size > 1:
            torch.distributed.all_reduce(
                local, op=torch.distributed.ReduceOp.SUM, group=group.cpu_group
            )
            num_ranks = group.world_size
    flat = local.tolist()
    passed = round(flat[0]) == num_ranks
    sums = list(zip(flat[1::2], flat[2::2]))
    return passed, sums, num_ranks


def range_from_timings(
    grid: TimingGrid, sums: list[tuple[float, float]]
) -> tuple[tuple[int, int], str]:
    """The engine's range from the summed (engine, Marlin) times per grid key; ((0, 0), why) if off."""
    by_size: dict[int, list[tuple[str, float, float]]] = {}
    for (m, label), (e, t) in zip(grid.keys, sums):
        by_size.setdefault(m, []).append((label, e, t))
    if grid.pinned is not None:
        lo, hi = grid.pinned
        if lo > hi:
            return (0, 0), f"pinned range {lo}..{hi} is empty"
        for m, rows in by_size.items():
            for label, e, t in rows:
                if lo <= m <= hi and e > PINNED_MAX_SLOWDOWN * t:
                    return (0, 0), f"pinned range {lo}..{hi} loses at M{m} {label}"
        return (lo, hi), "pinned"
    wins = [
        (m, all(t >= MIN_SPEEDUP * e for _, e, t in rows))
        for m, rows in sorted(by_size.items())
    ]
    lo, hi = winning_range(wins)
    return (lo, hi), "range" if hi else "not faster summed over ranks"


def test_token_sizes(min_tokens: int, cap: int) -> list[int]:
    """min_tokens, then the powers of TEST_GROWTH above it below cap, then cap.

    The grid is seeded from 1, so raising min_tokens only drops sizes below it: the sizes above the
    minimum stay the same.
    """
    if min_tokens >= cap:
        return [cap]
    num_tokens, sizes = 1, [min_tokens]
    while num_tokens < cap:
        if num_tokens > min_tokens:
            sizes.append(num_tokens)
        num_tokens *= TEST_GROWTH
    return sizes + [cap]


def winning_range(wins: list[tuple[int, bool]]) -> tuple[int, int]:
    """First run of consecutive winning sizes, as (smallest, largest); (0, 0) if none wins."""
    lo = hi = 0
    for num_tokens, win in wins:
        if win:
            lo, hi = lo or num_tokens, num_tokens
        elif lo:
            break
    return lo, hi


class CheckCase(msgspec.Struct, frozen=True):
    """One compared routing; keyed cases (a grid key) also carry the inputs their timing uses."""

    label: str  # summary label
    key: Optional[tuple[int, str]]
    inputs: tuple  # ((x, scores, ids), ...); the compare uses the first


class CaseResult(msgspec.Struct, frozen=True):
    ok: bool
    kind: str  # "ok" or one of FAIL_KINDS
    text: str  # the compare summary, or why it failed
    detail: str = ""  # diagnostic fields of a failure
    bad: int = 0  # non-finite live engine outputs
    first: tuple = ()  # (token, slot, channel) of the first one
    stats: tuple = ()  # STAT_FIELDS values, when describe_failure ran


class SelfCheck:
    """The engine's startup comparisons and timings on one rank, per launch variant.

    The comparisons route over global expert ids. ``local_ids`` (when the router writes local ids
    in serving) maps them, so the EP comparison also runs the local-id convention and the timings
    run on the ids serving passes (Marlin then skips its expert_map gather, as in serving).
    ``marlin_alt`` is the Marlin path with another block size (a pure FP32 reorder of ``marlin``),
    which sets the error the engine may show.
    """

    def __init__(
        self,
        shape: RoutingShape,
        grid: TimingGrid,
        *,
        engine: ExpertsFn,
        marlin: ExpertsFn,
        marlin_alt: ExpertsFn,
        device: torch.device,
        workspace: Any,
        local_ids: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("cannot run the startup check during graph capture")
        self.workspace = workspace
        self._engine, self._marlin, self._marlin_alt = engine, marlin, marlin_alt
        self._local_ids = local_ids
        self._wait = lambda what: wait_for_device(device, what)  # noqa: E731
        self._unit_weight = torch.ones(
            shape.hidden_size, dtype=torch.bfloat16, device=device
        )
        self._labels = case_labels(grid)
        self._cases = make_check_cases(shape, grid, device)
        self._results: dict[int, list[CaseResult]] = {}

    def compare_variant(self, index: int) -> list[CaseResult]:
        """V0 compares every case; other variants stop at their first failure."""
        results = []
        for case in self._cases:
            results.append(self._compare(case, VARIANTS[index]))
            if index and not results[-1].ok:
                break
        self._results[index] = results
        return results

    def rerun_first_failure(self, v0: list[CaseResult]) -> tuple[str, list[int]]:
        """V0's first failing case again, then under each other variant, each on fresh poison.

        Returns the text and one RERUN_* code per variant.
        """
        index = next(i for i, r in enumerate(v0) if not r.ok)
        first = v0[index]
        again = self._compare(self._cases[index], VARIANTS[0])
        if again.ok:
            parts, codes = ["rep=pass"], [RERUN_PASS]
        else:
            same = (again.kind, again.bad, again.first) == (first.kind, first.bad, first.first)
            parts = [f"rep={'same' if same else 'diff:' + brief(again)}"]
            codes = [RERUN_SAME if same else RERUN_DIFF]
        for variant in VARIANTS[1:]:
            result = self._compare(self._cases[index], variant)
            parts.append(f"{variant.name.split()[1]}={brief(result)}")
            codes.append(RERUN_PASS if result.ok else RERUN_FAIL)
        return " ".join(parts), codes

    def time_variant(self, index: int) -> tuple[Timings, str]:
        """Time the engine (with this variant's launch) and Marlin on every keyed case."""
        variant = VARIANTS[index]
        engine = functools.partial(
            self._engine, use_pdl=variant.use_pdl, split_k=variant.split_k
        )
        parts, timings = [], []
        for case, result in zip(self._cases, self._results[index]):
            if case.key is None:
                parts.append(f"{case.label} {result.text}")
                continue
            num_tokens, label = case.key
            cases = list(case.inputs)
            if self._local_ids is not None:
                cases = [(x, scores, self._local_ids(ids)) for x, scores, ids in cases]
            t_engine, t_marlin = time_paths(
                cases,
                engine,
                self._marlin,
                self._unit_weight,
                ids_are_local=self._local_ids is not None,
                wait=lambda what: self._wait(f"M{num_tokens} {label} {what}"),
            )
            parts.append(
                f"M{num_tokens} {label} {result.text} us {1e3 * t_engine:.1f}/{1e3 * t_marlin:.1f}"
            )
            timings.append((num_tokens, label, t_engine, t_marlin))
        self._recheck_after_timings(variant)
        return timings, " | ".join(parts)

    def _recheck_after_timings(self, variant: Variant) -> None:
        """Every compare again after the CUDA-graph captures and replays: counters a replay left
        nonzero, or outputs that changed, fail this rank's timings (the engine stays off)."""
        for case in self._cases:
            result = self._compare(case, variant)
            if not result.ok:
                raise RuntimeError(
                    f"after the timings, {case.label}: {result.kind} {result.text} {result.detail}"[:400]
                )

    def reset_scratch(self) -> None:
        """Serving starts from zeroed scratch (the check leaves sentinels in unwritten rows)."""
        clear_scratch(self.workspace)

    def _compare(self, case: CheckCase, variant: Variant) -> CaseResult:
        try:
            return compare(
                case.inputs[0],
                self._engine,
                self._marlin,
                self._marlin_alt,
                self._unit_weight,
                self._wait,
                variant=variant,
                workspace=self.workspace,
                local_ids=self._local_ids,
            )
        except DEVICE_ERRORS:
            raise
        except Exception as exc:
            return CaseResult(ok=False, kind="exc", text=repr(exc)[:200], detail=repr(exc)[:120])


def brief(result: CaseResult) -> str:
    if result.ok:
        return "pass"
    return f"FAIL({result.kind}:{result.bad})" if result.bad else f"FAIL({result.kind})"


def make_check_cases(
    shape: RoutingShape, grid: TimingGrid, device: torch.device
) -> list[CheckCase]:
    """The keyed cases in grid order, then concentrated and (EP) remote; fixed seed, so every
    rank and every launch draws the same inputs."""
    generator = torch.Generator(device=device).manual_seed(20261105)
    cases = []
    for num_tokens in grid.token_sizes:
        for label, weight in grid.routings:
            inputs = tuple(
                make_case(shape, num_tokens, "skewed", generator, device, weight)
                for _ in range(TIMING_CASES)
            )
            cases.append(
                CheckCase(label=f"M{num_tokens} {label}", key=(num_tokens, label), inputs=inputs)
            )
    # Every token on the same local experts: most routes per expert, the largest k-split under split-K.
    concentrated = make_case(shape, grid.token_sizes[-1], "concentrated", generator, device)
    cases.append(CheckCase(label="concentrated", key=None, inputs=(concentrated,)))
    if shape.expert_parallel:
        remote = make_case(shape, 16, "remote", generator, device)
        cases.append(CheckCase(label="remote", key=None, inputs=(remote,)))
    return cases


def make_case(
    shape: RoutingShape,
    num_tokens: int,
    routing: str,
    generator: torch.Generator,
    device: torch.device,
    local_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random (hidden_states, topk_scores, topk_ids) for one routing kind.

    "skewed": top_k distinct experts per token, local experts ``local_weight`` times as popular as
    the others; "concentrated": the same local experts for every token; "remote": no local expert.
    """
    # Explicit float32: weight loading runs under the model's default dtype (bfloat16).
    x = torch.randn(
        num_tokens, shape.hidden_size, dtype=torch.float32, device=device, generator=generator
    )
    x = F.rms_norm(x, (shape.hidden_size,)).to(torch.bfloat16)
    first = shape.local_offset
    if routing == "skewed":
        keys = torch.rand(
            num_tokens,
            shape.num_experts,
            dtype=torch.float32,
            device=device,
            generator=generator,
        )
        if local_weight != 1:
            # The top_k largest keys u^(1/w) are a sample without replacement weighted by w.
            local = keys[:, first : first + shape.num_local_experts]
            local.copy_(local.pow(1.0 / local_weight))
        ids = keys.topk(shape.top_k, dim=1).indices
    else:
        slots = torch.arange(shape.top_k, device=device) % shape.num_local_experts
        if routing == "remote":
            first = (first + shape.num_local_experts) % shape.num_experts
        ids = (first + slots).expand(num_tokens, -1)
    scores = (
        torch.rand(
            num_tokens, shape.top_k, dtype=torch.float32, device=device, generator=generator
        )
        + 0.1
    )
    scores = scores / scores.sum(dim=-1, keepdim=True)
    return x, scores, ids.to(torch.int32).contiguous()


def finalize(
    expert_outputs: torch.Tensor,
    scores: torch.Tensor,
    slot_ids: torch.Tensor,
    unit_weight: torch.Tensor,
) -> torch.Tensor:
    # Weight-first post-norm with a unit weight, through the finalizer both forward paths use.
    return fused_post_expert_norm_weighted_sum(
        expert_outputs,
        scores,
        norm_weight=unit_weight,
        eps=1e-8,
        weight_first=True,
        slot_expert_ids=slot_ids,
    )


def poison_scratch(workspace: Any) -> int:
    """Fill the engine's scratch with sentinels and zero its counters; returns the nonzero
    counters found first (an earlier launch left them)."""
    if workspace is None:
        return 0
    leftover = int(torch.count_nonzero(workspace.counters).item())
    workspace.inter.view(torch.int16).fill_(SENTINEL_BF16)
    workspace.expert_out.view(torch.int16).fill_(SENTINEL_BF16)
    workspace.partials.view(torch.int32).fill_(SENTINEL_FP32)
    workspace.counters.zero_()
    return leftover


def clear_scratch(workspace: Any) -> None:
    for buffer in (workspace.inter, workspace.expert_out, workspace.partials, workspace.counters):
        buffer.zero_()


def compare(
    case: tuple,
    engine: ExpertsFn,
    marlin: ExpertsFn,
    marlin_alt: ExpertsFn,
    unit_weight: torch.Tensor,
    wait: Callable[[str], None],
    *,
    variant: Variant = VARIANTS[0],
    workspace: Any = None,
    local_ids: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> CaseResult:
    """Engine vs Marlin, gated against Marlin vs Marlin with another block size (FP32 reorder).

    ``workspace`` (the engine's scratch) is poisoned before each engine call, so an output the
    engine never wrote reads as a sentinel. Every bound is written so that NaN fails it.
    """
    x, scores, ids = case
    if not bool(torch.isfinite(x).all()):
        return CaseResult(ok=False, kind="x", text="non-finite check input")
    launch = dict(use_pdl=variant.use_pdl, split_k=variant.split_k)
    leftover = poison_scratch(workspace)
    stock_y, stock_ids = marlin(x, scores, ids)
    alt_y, _ = marlin_alt(x, scores, ids)
    small_y, small_ids = engine(x, scores, ids, **launch)
    wait(f"compare at M{x.shape[0]}")  # before the first host sync below
    counters = 0 if workspace is None else int(torch.count_nonzero(workspace.counters).item())
    small_y, small_ids = small_y.clone(), small_ids.clone()
    if not torch.equal(small_ids, stock_ids.view_as(small_ids)):
        return CaseResult(ok=False, kind="ids", text="local expert ids differ from Marlin's")
    live = stock_ids.view(small_ids.shape) >= 0
    num_live = int(live.sum().item())
    inter = None if workspace is None else workspace.inter[:num_live].clone()

    def failed(kind: str, text: str, counters_after: int = counters) -> CaseResult:
        detail, bad, first, stats = describe_failure(
            small_y=small_y,
            small_ids=small_ids,
            live=live,
            inter=inter,
            stock_y=stock_y,
            leftover=leftover,
            counters=counters_after,
        )
        return CaseResult(
            ok=False, kind=kind, text=text, detail=detail, bad=bad, first=first, stats=stats
        )

    if not (bool(torch.isfinite(stock_y[live]).all()) and bool(torch.isfinite(alt_y[live]).all())):
        # The reference cannot judge the engine; the engine stays off without being blamed.
        return failed("ref", "non-finite Marlin reference")
    stock_out = finalize(stock_y, scores, stock_ids, unit_weight)
    alt_out = finalize(alt_y, scores, stock_ids, unit_weight)
    small_out = finalize(small_y, scores, small_ids, unit_weight)
    if not bool(torch.isfinite(small_y[live]).all()):
        return failed("y", "non-finite engine output")
    if not bool(torch.isfinite(small_out).all()):
        return failed("out", "non-finite engine output after the finalizer")
    if leftover or counters:
        return failed("ctr", f"split-K counters not zero (before {leftover}, after {counters})")
    dead = ~live.any(dim=1)
    if dead.any() and not small_out[dead].abs().max().item() == 0:
        return failed("dead", "tokens without a local expert must give exact zeros")
    if not live.any():
        return CaseResult(ok=True, kind="ok", text="no local routes, ok")
    ys, ya, yf = stock_y[live], alt_y[live], small_y[live]
    bitexact = (yf.view(torch.int16) == ys.view(torch.int16)).float().mean().item()
    bitexact_alt = (ya.view(torch.int16) == ys.view(torch.int16)).float().mean().item()
    rel_y, rel_y_alt = rel_l2(yf, ys), rel_l2(ya, ys)
    rel_out, rel_out_alt = rel_l2(small_out, stock_out), rel_l2(alt_out, stock_out)
    max_abs = (small_out.float() - stock_out.float()).abs().max().item()
    max_abs_alt = (alt_out.float() - stock_out.float()).abs().max().item()
    out_scale = stock_out.float().abs().max().item()
    summary = (
        f"y bitexact {bitexact:.4f} (marlin reorder {bitexact_alt:.4f}) rel_l2 y {rel_y:.2e} "
        f"({rel_y_alt:.2e}) out {rel_out:.2e} ({rel_out_alt:.2e})"
    )
    if not (
        bitexact >= 0.5
        and rel_y <= max(4 * rel_y_alt, 2e-3)
        and rel_out <= max(4 * rel_out_alt, 2e-3)
        and max_abs <= max(4 * max_abs_alt, 2**-6 * out_scale)
    ):
        return failed("diff", f"engine output differs from Marlin: {summary}")
    if local_ids is not None:
        # Serving passes router-written local ids; that convention must give the same bits.
        poison_scratch(workspace)
        local_y, local_slots = engine(x, scores, local_ids(ids), ids_are_local=True, **launch)
        wait(f"local-id compare at M{x.shape[0]}")
        local_counters = 0 if workspace is None else int(torch.count_nonzero(workspace.counters).item())
        if not (
            torch.equal(local_slots, small_ids)
            and torch.equal(local_y[live].view(torch.int16), yf.view(torch.int16))
        ):
            return failed("idsL", "local-id run differs from the global-id run")
        if local_counters:
            return failed(
                "ctr",
                f"split-K counters not zero after the local-id run ({local_counters})",
                counters_after=local_counters,
            )
    return CaseResult(ok=True, kind="ok", text=summary)


def describe_failure(
    *,
    small_y: torch.Tensor,
    small_ids: torch.Tensor,
    live: torch.Tensor,
    inter: Optional[torch.Tensor],
    stock_y: torch.Tensor,
    leftover: int,
    counters: int,
) -> tuple[str, int, tuple, tuple]:
    """(diagnostic fields, non-finite live outputs, (token, slot, channel) of the first one,
    the STAT_FIELDS values)."""
    hidden = small_y.shape[-1]
    yl = small_y[live].reshape(-1, hidden)
    bad = ~torch.isfinite(yl)
    num_bad = int(bad.sum().item())
    sent = int((yl.view(torch.int16) == SENTINEL_BF16).sum().item())
    inf = int(torch.isinf(yl).sum().item())
    rows = int(bad.all(dim=1).sum().item()) if yl.shape[0] else 0
    blocks = int(bad.any(dim=0).view(-1, 128).any(dim=1).sum().item()) if hidden % 128 == 0 else -1
    parts = [
        f"L{yl.shape[0]} y bad={num_bad}/{yl.numel()} sent={sent} nan={num_bad - sent - inf} "
        f"inf={inf} rows={rows} blk={blocks}"
    ]
    first: tuple = ()
    q = ch = -1
    if num_bad:
        row, ch = divmod(int(torch.nonzero(bad.flatten())[0].item()), hidden)
        token, slot = (int(v) for v in torch.nonzero(live)[row].tolist())
        slots = [int(v) for v in small_ids.flatten().tolist()]
        route = token * small_ids.shape[1] + slot
        q, c_e, t_job = sorted_position(slots, route)
        first = (token, slot, ch)
        parts.append(
            f"first t{token} s{slot} e{slots[route]} q{q} ch{ch} rb{ch // 128} c_e={c_e} t={t_job}"
        )
    inter_count = inter_sent = 0
    if inter is not None:
        inter_bad = ~torch.isfinite(inter)
        inter_count = int(inter_bad.sum().item())
        inter_sent = int((inter.view(torch.int16) == SENTINEL_BF16).sum().item())
        text = f"| inter bad={inter_count} sent={inter_sent}"
        if bool(inter_bad.any()):
            iq, ich = divmod(int(torch.nonzero(inter_bad.flatten())[0].item()), inter.shape[1])
            text += f" first q{iq} ch{ich}"
        parts.append(text)
    finite = yl[torch.isfinite(yl)].float().abs()
    ymax = finite.max().item() if finite.numel() else 0.0
    ref = stock_y[live].float().abs()
    refmax = ref.max().item() if ref.numel() else 0.0
    parts.append(f"| ctr {leftover}/{counters} ymax {ymax:.1e}/{refmax:.1e}")
    stats = (num_bad, sent, num_bad - sent - inf, inf, rows, blocks, q, ch, inter_count, inter_sent, counters)
    return " ".join(parts), num_bad, first, stats


def sorted_position(slots: list[int], route: int) -> tuple[int, int, int]:
    """(q, c_e, t): the route's row in the engine's expert-sorted order (a stable counting sort
    by local expert, as the device planner does), its expert's route count, and the size of the
    pre-job holding it (c_e split into ceil(c_e / 32) near-equal parts)."""
    expert = slots[route]
    offset = sum(1 for e in slots if 0 <= e < expert)
    rank = sum(1 for e in slots[:route] if e == expert)
    count = sum(1 for e in slots if e == expert)
    num_jobs = -(-count // PLAN_JOB_TOKENS)
    base, rem = divmod(count, num_jobs)
    size = 0
    for j in range(num_jobs):
        start, size = j * base + min(j, rem), base + (1 if j < rem else 0)
        if start <= rank < start + size:
            break
    return offset + rank, count, size


def time_paths(
    cases: list[tuple],
    engine: ExpertsFn,
    marlin: ExpertsFn,
    unit_weight: torch.Tensor,
    *,
    ids_are_local: bool = False,
    wait: Optional[Callable[[str], None]] = None,
) -> tuple[float, float]:
    """Mean time per case of each path, engine then Marlin, both with the stock finalizer."""

    def replay(experts: ExpertsFn) -> Callable[[], None]:
        def run() -> None:
            for x, scores, ids in cases:
                y, slot_ids = experts(x, scores, ids, ids_are_local=ids_are_local)
                finalize(y, scores, slot_ids, unit_weight)

        return run

    def timed(experts: ExpertsFn, name: str) -> float:
        path_wait = None if wait is None else lambda what: wait(f"{name} {what}")
        return median_graph_replay_ms(replay(experts), wait=path_wait) / len(cases)

    return timed(engine, "engine"), timed(marlin, "Marlin")


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a.float() - b.float()).norm().item()
    return diff / max(b.float().norm().item(), 1e-30)


def median_graph_replay_ms(
    fn: Callable[[], None],
    warmup: int = 3,
    replays: int = 15,
    wait: Optional[Callable[[str], None]] = None,
) -> float:
    """Median time of one CUDA-graph replay of ``fn``, as serving runs small batches.

    ``wait(what)``, when given, blocks until the queued work is done (or raises); it runs
    before each host synchronization, so a hang in ``fn`` cannot stall in one.
    """
    fn()  # lazy initialization (Triton compiles, allocator growth) outside the capture
    if wait is not None:
        wait("eager run")  # the capture synchronizes on entry
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        fn()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(replays)
    ]
    for _ in range(warmup):
        graph.replay()
    # Queued behind the warmup replays without a sync, so no host launch gap lands in an interval.
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    if wait is not None:
        wait("graph replays")
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) for start, end in events]
    graph.reset()
    return statistics.median(times)
