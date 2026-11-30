"""Startup-only kernel accounting for captured verify and separate draft graphs."""

import json
import pickle
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

STATUS: dict = {}


def _error(stage, exc):
    message = f"{stage}: {type(exc).__name__}"
    # Exception formatting may invoke library code during a lockstep replay.
    if exc.args and type(exc.args[0]) is str:
        message += f": {exc.args[0][:120]}"
    STATUS["prof_error"] = "; ".join(filter(None, (STATUS.get("prof_error"), message)))[
        :500
    ]


def _profiler(torch):
    return torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])


def _kernels(path):
    with path.open(encoding="utf-8") as trace:
        return [e for e in json.load(trace)["traceEvents"] if e.get("cat") == "kernel"]


TIMED_REPLAYS = 10
TOP_FULL_NAMES = 15
CATEGORIES = (
    "moe",
    "router",
    "attention",
    "comm",
    "norm_elementwise",
    "kv_store",
    "draft",
    "other",
)
CATEGORY_POLICY = (
    "Name-based lower bounds; generic GEMMs remain other. Fused kernels count once. "
    "Separate draft graphs count only as draft, never in verify totals. "
    "Durations sum GPU kernel time and can overlap across streams."
)


def _category(name, graph="verify"):
    if graph == "draft":
        return "draft"
    name = name.lower()
    if any(
        token in name
        for token in (
            "nccl",
            "all_reduce",
            "allreduce",
            "all_gather",
            "allgather",
            "reduce_scatter",
            "reducescatter",
            "broadcast",
        )
    ):
        return "comm"
    if any(
        token in name
        for token in (
            "_store_kernel",
            "kv_store",
            "reshape_and_cache",
            "concat_and_cache",
            "store_kv_cache",
        )
    ):
        return "kv_store"
    if any(
        token in name
        for token in (
            "marlin_moe::marlin",
            "muse_decode_",
            "muse_prefill",
            "fused_moe",
            "moe_align",
            "post_expert_norm_weighted_sum",
            "nvfp4_triton_moe",
            "nvfp4_humming",
        )
    ):
        return "moe"
    if any(token in name for token in ("rsk_", "router", "fused_softmax_topk")):
        return "router"
    if any(
        token in name
        for token in (
            "rmsnorm",
            "rms_norm",
            "layernorm",
            "layer_norm",
            "elementwise",
            "silu",
            "gelu",
            "activation",
            "add_kernel",
            "mul_kernel",
            "cast_kernel",
        )
    ):
        return "norm_elementwise"
    if any(
        token in name
        for token in (
            "flash_fwd",
            "flash_bwd",
            "flashattn",
            "flash_attn",
            "fmha",
            "attention",
            "attn",
            "splitkv",
        )
    ):
        return "attention"
    if "draft" in name:
        return "draft"
    return "other"


def _profile_plan(scheduler, runner, decode_experts, plan_for):
    target = getattr(runner, "decode_cuda_graph_runner", None)
    draft_runner = getattr(
        getattr(scheduler, "draft_worker", None), "draft_model_runner", None
    )
    draft = getattr(draft_runner, "decode_cuda_graph_runner", None)
    return plan_for(
        "verify", target, (1, 4, 16, 32) if decode_experts else (1, 4)
    ) + plan_for("draft", draft, (1, 4))


def _preflight(torch, path):
    # Eager kernels only: capturing a new graph here would empty the allocator
    # cache after the graph-pool borrow prewarm.
    scratch = torch.zeros(32, device="cuda")
    with _profiler(torch) as profiler:
        scratch.add_(1)
        scratch.mul_(2)
        torch.cuda.synchronize()
    profiler.export_chrome_trace(str(path))
    events = _kernels(path)
    if len(events) < 2 or not all(
        "grid" in event.get("args", {}) and "stream" in event.get("args", {})
        for event in events
    ):
        raise ValueError("profiler trace lacks kernel records with grid and stream")


def _summarize(events, *, decode_experts=False, graph="verify"):
    if not events:
        raise ValueError(f"{graph} graph trace contains no kernel events")
    intervals = []
    streams = set()
    counts = Counter()
    durations = defaultdict(float)
    for event in events:
        start, dur, args = event["ts"], event["dur"], event["args"]
        intervals.append((start, start + dur))
        streams.add(args["stream"])
        group = (event["name"], tuple(args["grid"]))
        counts[group] += 1
        durations[group] += dur

    intervals.sort()
    first = end = intervals[0][0]
    active = 0.0
    for start, stop in intervals:
        active += max(0, stop - max(start, end))
        end = max(end, stop)
    span = end - first
    top = []
    for group in sorted(durations, key=durations.get, reverse=True)[:25]:
        name, grid = group
        dims = ",".join(map(str, grid))
        top.append(f"{name[:48]}|{dims}|{counts[group]}|{durations[group]:.3f}")
    summary = {
        "kernels": len(events),
        "span_us": round(span, 3),
        "active_us": round(active, 3),
        "gap_us": round(span - active, 3),
        "streams": len(streams),
        "top": ";".join(top),
        "sum_us": round(sum(durations.values()), 3),
        "kv_store_kernels": sum(
            "_store_kernel" in name for name, _ in counts.elements()
        ),
    }
    # Keep the legacy top string/schema; full names live in a separate bounded list.
    summary["top15"] = [
        {
            "name": name,
            "grid": list(grid),
            "count": counts[(name, grid)],
            "us": round(durations[(name, grid)], 3),
            "category": _category(name, graph),
        }
        for name, grid in sorted(durations, key=lambda key: (-durations[key], key))[
            :TOP_FULL_NAMES
        ]
    ]
    categories = {category: {"count": 0, "us": 0.0} for category in CATEGORIES}
    ambiguous_count, ambiguous_us = 0, 0.0
    for (name, grid), duration in durations.items():
        category = _category(name, graph)
        categories[category]["count"] += counts[(name, grid)]
        categories[category]["us"] += duration
        if category == "other" and any(
            token in name.lower() for token in ("gemm", "cutlass", "cublas")
        ):
            ambiguous_count += counts[(name, grid)]
            ambiguous_us += duration
    for totals in categories.values():
        totals["us"] = round(totals["us"], 3)
    summary.update(
        categories=categories,
        category_policy=CATEGORY_POLICY,
        ambiguous_gemm_count=ambiguous_count,
        ambiguous_gemm_us=round(ambiguous_us, 3),
    )
    if decode_experts:
        # Attribute the full trace names before the display truncation above.
        # GPU time summed here can overlap work on another stream.
        def grouped(fragment, omit=None):
            keys = [
                key
                for key in counts
                if fragment in key[0] and (omit is None or omit not in key[0])
            ]
            return {
                "count": sum(counts[key] for key in keys),
                "us": round(sum(durations[key] for key in keys), 3),
            }

        summary["mdk"] = {
            "route": grouped("muse_decode_route"),
            "w13_silu": grouped("muse_decode_w13", omit="_split"),
            "w2": grouped("muse_decode_w2", omit="_split"),
            "w13_partial": grouped("muse_decode_w13_split"),
            "w2_partial": grouped("muse_decode_w2_split"),
            "merge_w13_silu": grouped("muse_decode_merge_w13"),
            "merge_w2": grouped("muse_decode_merge_w2"),
            "marlin": grouped("marlin_moe::Marlin"),
        }
    return summary


def _experts_backend(model):
    counts = Counter()
    for module in model.modules():
        if all(
            hasattr(module, attr)
            for attr in ("gate_up_proj", "use_trtllm", "use_triton")
        ):
            if module.use_trtllm:
                backend = "trtllm"
            elif module.use_triton:
                backend = "triton"
            else:
                backend = "loop"
            counts[backend] += 1
    return ",".join(f"{name}:{counts[name]}" for name in sorted(counts)) or "none"


def _replay(torch, steps, paths, *, gather=None):
    """Vote after scope-local copies, before any graph's TP collectives.

    Recoverable Python staging/reporting/cleanup failures preserve the CPU vote
    and graph schedule. A CUDA execution or in-graph collective failure cannot
    be recovered here: the context/group may already be poisoned or blocked.
    """
    if gather is None:
        from sglang.srt.layers.muse_spark.graph_probe import _gather_votes

        gather = _gather_votes
    exported, medians = {}, {}
    for name, bs, replay, key, ids, fresh, events in steps:
        scope = (name, bs)
        try:
            ready = False
            try:
                ids.copy_(fresh)
                # Copies can fail asynchronously. Surface errors before peers
                # enter graph kernels containing TP collectives.
                torch.cuda.synchronize()
                ready = True
            except Exception as exc:  # noqa: BLE001 - every rank must reach the readiness vote
                _error(f"{name} bs{bs} input staging", exc)
            try:
                votes = gather((scope, ready))
            except Exception as exc:  # noqa: BLE001 - a failed CPU collective cannot be repaired locally
                _error(f"{name} bs{bs} input vote", exc)
                return exported, medians
            if not ready or not votes or any(vote != (scope, True) for vote in votes):
                _error(
                    f"{name} bs{bs} input veto",
                    ValueError("peer staging failure or scope mismatch"),
                )
                continue
            replay(key, None)
            replay(key, None)
            torch.cuda.synchronize()
            profiler = None
            if paths:
                try:
                    profiler = _profiler(torch)
                    profiler.start()
                except Exception as exc:  # noqa: BLE001 - report-only failure; preserve TP replay schedule
                    profiler = None
                    _error(f"{name} bs{bs} start", exc)
            # This call must be outside every rank/profiler-dependent branch.
            try:
                replay(key, None)
                torch.cuda.synchronize()
            finally:
                if profiler is not None:
                    try:
                        profiler.stop()
                        profiler.export_chrome_trace(str(paths[scope]))
                        exported[scope] = paths[scope]
                    except Exception as exc:  # noqa: BLE001 - report-only failure; preserve TP replay schedule
                        _error(f"{name} bs{bs} stop/export", exc)
            # Recording/reporting failures must not change later TP replay order.
            timing_ok = True
            for start, stop in events:
                try:
                    start.record()
                except Exception as exc:  # noqa: BLE001 - report-only failure; preserve TP replay schedule
                    timing_ok = False
                    _error(f"{name} bs{bs} event start", exc)
                replay(key, None)
                try:
                    stop.record()
                except Exception as exc:  # noqa: BLE001 - report-only failure; preserve TP replay schedule
                    timing_ok = False
                    _error(f"{name} bs{bs} event stop", exc)
            torch.cuda.synchronize()
            if timing_ok:
                try:
                    medians[scope] = statistics.median(
                        start.elapsed_time(stop) * 1000.0 for start, stop in events
                    )
                except Exception as exc:  # noqa: BLE001 - report-only failure; preserve TP replay schedule
                    _error(f"{name} bs{bs} elapsed", exc)
        finally:
            try:
                ids.zero_()
            except Exception as exc:  # noqa: BLE001 - cleanup must not skip the next CPU readiness vote
                _error(f"{name} bs{bs} input cleanup", exc)
    return exported, medians


def _run(scheduler, resources):
    local, ok = [], False
    paths = {}
    stage = "plan"
    try:
        import torch
        from sglang.srt.layers.muse_spark.graph_probe import _plan_for, _prepare_inputs
        from sglang.srt.runtime_context import get_parallel

        leader = get_parallel().tp_rank == 0
        runner = scheduler.tp_worker.model_runner
        if leader:
            try:
                STATUS["bf16_experts_backend"] = _experts_backend(runner.model)
            except Exception as exc:  # noqa: BLE001 - report-only failure; preserve TP replay schedule
                _error("bf16 experts", exc)
        decode_experts = (
            getattr(getattr(runner, "model", None), "_mdk_status", None) is not None
        )
        plan = _profile_plan(scheduler, runner, decode_experts, _plan_for)
        steps = []
        for name, bs, backend, key, ids, fresh in _prepare_inputs(scheduler, plan):
            replay = backend.replay
            if not callable(replay):
                raise TypeError(f"bs{bs} backend has no replay method")
            events = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(TIMED_REPLAYS)
            ]
            steps.append((name, bs, replay, key, ids, fresh, events))
        # Serialize the actual keys locally so a bad key cannot break the gather.
        local = [
            (name, bs, pickle.dumps(key), tokens) for name, bs, _, key, tokens in plan
        ]
        if leader and local:
            stage = "preflight"
            directory = Path(resources.enter_context(tempfile.TemporaryDirectory()))
            paths = {
                (name, bs): directory / f"{name}-{bs}.json" for name, bs, *_ in plan
            }
            _preflight(torch, directory / "preflight.json")
        ok = bool(local)
    except Exception as exc:  # noqa: BLE001 - report-only failure; preserve TP replay schedule
        _error(stage, exc)

    try:
        from sglang.srt.layers.muse_spark.graph_probe import _gather_votes

        votes = _gather_votes((local, ok))
        if not ok or any(vote != (local, True) for vote in votes):
            STATUS.setdefault(
                "prof_error", "plan mismatch, empty plan or peer preflight failure"
            )
            return
    except Exception as exc:  # noqa: BLE001 - report-only failure; preserve TP replay schedule
        _error("vote", exc)
        return

    exported, medians = _replay(torch, steps, paths, gather=_gather_votes)
    for (name, bs), median in medians.items():
        STATUS[f"prof_{name}_bs{bs}_median_us"] = round(median, 1)
    for (name, bs), path in exported.items():
        try:
            summary = _summarize(
                _kernels(path),
                decode_experts=decode_experts and name == "verify",
                graph=name,
            )
            summary["tokens"] = next(
                tokens
                for scope, batch, _, tokens in local
                if scope == name and batch == bs
            )
            STATUS.update({f"prof_{name}_bs{bs}_{k}": v for k, v in summary.items()})
        except Exception as exc:  # noqa: BLE001 - report-only failure; preserve TP replay schedule
            _error(f"{name} bs{bs} trace", exc)


def run_graph_profile(scheduler) -> None:
    """Called once by each TP scheduler on its forward stream before serving."""
    started = time.monotonic()
    STATUS.clear()
    try:
        with ExitStack() as resources:
            _run(scheduler, resources)
    except Exception as exc:  # noqa: BLE001 - report-only failure; preserve TP replay schedule
        _error("replay/cleanup", exc)
    finally:
        STATUS["prof_seconds"] = round(time.monotonic() - started, 3)
