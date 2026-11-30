"""Load-time qualification for the Muse router. Only unanimous buckets are installed."""

import logging
import math
import statistics
import time
from dataclasses import dataclass, field
from functools import partial

import torch

STARTUP_SECONDS = 120


def candidate_rows(maximum, verify_width=None):
    # Cover uneven small SP shards and sample larger row counts geometrically.
    # Speculative batches use the actual configured width, including width one.
    rows = set(range(1, min(32, maximum) + 1))
    for start in (32, 48, verify_width or 1):
        size = start
        while 0 < size <= maximum:
            rows.add(size)
            size *= 2
    return tuple(sorted(rows))


@dataclass
class Evidence:
    modes: dict = field(default_factory=dict)
    rejected: dict = field(default_factory=dict)
    maximum: float | None = None
    mismatch: int = 0
    error: str = ""

    def record(self, key, mode, correct, maximum, mismatch):
        if math.isfinite(maximum):
            self.maximum = max(maximum, self.maximum or 0.0)
        self.mismatch += mismatch
        if not correct or not math.isfinite(maximum) or mismatch:
            self.rejected[key] = "ordered expert IDs" if mismatch else "logits"
            self.modes.pop(key, None)
        elif key not in self.rejected:
            self.modes[key] = mode


def _ranges(rows):
    runs = []
    for row in sorted(rows):
        if runs and runs[-1][1] + 1 == row:
            runs[-1][1] = row
        else:
            runs.append([row, row])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def decide(votes):
    if not votes:
        raise ValueError("empty TP vote")
    status = {
        "rsk_active": False,
        "rsk_reason": "",
        "rsk_topk_mismatch": sum(v.mismatch for v in votes),
        "rsk_selftest_maxdiff": max(
            (v.maximum for v in votes if v.maximum is not None), default=None
        ),
    }
    errors = [f"rank {i}: {v.error}" for i, v in enumerate(votes) if v.error]
    if errors:
        status["rsk_reason"] = "; ".join(errors)[:450]
        return {}, status
    from .router_splitk import MAX_ROWS

    modes = {
        k: mode
        for k, mode in votes[0].modes.items()
        if 1 <= k[1] <= MAX_ROWS and all(v.modes.get(k) == mode for v in votes)
    }
    attempted = set().union(*(v.modes.keys() | v.rejected.keys() for v in votes))
    status.update(
        rsk_active=bool(modes),
        rsk_reason=f"{len(modes)}/{len(attempted)} buckets passed on all TP ranks",
    )
    for path in ("linear", "split2"):
        status[f"rsk_{path}_rows"] = _ranges(m for p, m in modes if p == path)
    if attempted - modes.keys():
        failures = sorted({reason for v in votes for reason in v.rejected.values()})
        status["rsk_reason"] += (
            " (stock fallback: " + ", ".join(failures or ["rank disagreement"]) + ")"
        )
    return modes, status


class Plan:
    def __init__(self, modes):
        from . import router_splitk

        self.kernel = router_splitk
        self.max_rows = router_splitk.MAX_ROWS
        self.modes = modes
        self.precision = torch.get_float32_matmul_precision()
        self.tf32 = torch.backends.cuda.matmul.allow_tf32
        self.bf16_reduction = (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )

    def apply(self, path, x, w, lo=None):
        kernel = self.kernel
        if not kernel.supported(x, w, lo, path == "split2"):
            return None
        mode = self.modes.get((path, x.shape[0]))
        if (
            mode is None
            or torch.is_autocast_enabled("cuda")
            or (
                path == "linear"
                and (
                    torch.get_float32_matmul_precision() != self.precision
                    or torch.backends.cuda.matmul.allow_tf32 != self.tf32
                )
            )
            or (
                path == "split2"
                and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                != self.bf16_reduction
            )
            or x.device.index not in kernel._MODULES
        ):
            return None
        return kernel.project(x, w, lo, mode)


class GraphTimer:
    """Paired cold-weight graph replays. All synchronization is startup-only."""

    def __init__(self, device, samples=5):
        self.stream = torch.cuda.Stream(device=device)
        l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
        self.flush = torch.empty(
            max(2 * l2_bytes, 1 << 20), device=device, dtype=torch.uint8
        )
        self.flush.random_(generator=torch.Generator(device=device).manual_seed(18))
        self.samples = samples

    def pair(self, stock, fast):
        stream = self.stream
        stream.wait_stream(torch.cuda.current_stream())
        graphs, outputs, times = [], [], [[], []]
        with torch.cuda.stream(stream):
            # Warm cuBLAS handles on this stream before capturing either op.
            stock()
            fast()
            for fn in (stock, fast):
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    out = fn()
                finally:
                    graph.capture_end()
                graphs.append(graph)
                outputs.append(out)
                graph.replay()
            for sample in range(self.samples):
                for i in (0, 1) if sample % 2 == 0 else (1, 0):
                    self.flush.add_(1)
                    start, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    start.record()
                    graphs[i].replay()
                    end.record()
                    times[i].append((start, end))
        stream.synchronize()
        medians = [
            statistics.median(a.elapsed_time(b) * 1000 for a, b in pairs)
            for pairs in times
        ]
        return medians, outputs


def _check_bucket(layer, x, path, probe, timer, evidence, first):
    from . import router_splitk as kernel

    gate = layer.gate
    rows = x.shape[0]
    key = path, rows
    if key in evidence.rejected:
        return
    if path == "linear":
        mode = evidence.modes.get(key)
        if mode is None:
            mode = kernel.detect_precision(probe, rows)
        if mode is None:
            evidence.rejected[key] = "unrecognized stock precision"
            return
        stock_op = partial(gate, x)
        candidate = partial(kernel.project, x, gate.weight, None, mode)
    else:
        mode = kernel.SPLIT2
        x = x.to(torch.bfloat16)
        gate._build_split2()
        stock_op = partial(gate.forward_split2, x)
        candidate = partial(kernel.project, x, gate._split2_hi, gate._split2_lo, mode)

    def ids(logits):
        _, ordered, _ = layer._routing_op()(
            None, logits, layer.top_k, True, want_packed=True
        )
        if ordered.shape != (rows, layer.top_k) or ordered.dtype not in (
            torch.int32, torch.int64
        ):
            raise ValueError("router qualification requires ordered integer expert IDs")
        return ordered

    stock = stock_op()
    got = candidate()
    correct, maximum, mismatch = kernel.compare(got, stock, ids)
    evidence.record(key, mode, correct, maximum, mismatch)
    if first and key in evidence.modes:
        (stock_us, fast_us), (replayed_stock, replayed_fast) = timer.pair(
            stock_op, candidate
        )
        if not torch.equal(replayed_fast, got) or not torch.equal(
            replayed_stock, stock
        ):
            evidence.rejected[key] = "graph replay mismatch"
        elif not 0 < fast_us < stock_us * 0.97:
            evidence.rejected[key] = "timing"
        if key in evidence.rejected:
            del evidence.modes[key]


def _qualify(
    layers, hopper, linear_cutoff, evidence, *, deadline=None, verify_width=None
):
    from . import router_splitk as kernel

    device = layers[0].gate.weight.device
    kernel.prepare_native(device)
    generator = torch.Generator(device=device).manual_seed(18007)
    x = torch.randn(
        (kernel.MAX_ROWS, kernel.HIDDEN),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    # The serving linear router usually sees BF16 hidden states widened to FP32.
    # Exercise an independent sample of those activations as well as full FP32.
    widened = torch.randn(
        x.shape, generator=generator, device=device, dtype=torch.bfloat16
    ).float()
    probe = kernel.precision_probe(device)
    timer = GraphTimer(device)
    for layer_idx, layer in enumerate(layers):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("router qualification deadline")
        gate = layer.gate
        if (
            gate.weight.device != device
            or gate.weight.dtype != torch.float32
            or gate.weight.shape != (kernel.EXPERTS, kernel.HIDDEN)
            or not gate.weight.is_contiguous()
        ):
            raise ValueError("unsupported router weight")
        # Every published row count must agree with every real gate and bias.
        sizes = candidate_rows(kernel.MAX_ROWS, verify_width)
        previous = gate._split2_hi, gate._split2_lo, gate._split2_key
        try:
            for m in sizes:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("router qualification deadline")
                if not hopper or m <= linear_cutoff:
                    _check_bucket(
                        layer, x[:m], "linear", probe, timer, evidence, layer_idx == 0
                    )
                    _check_bucket(
                        layer, widened[:m], "linear", probe, timer, evidence, False
                    )
                if hopper:
                    # SP can select split2 from global M even for one local row.
                    _check_bucket(
                        layer, x[:m], "split2", probe, timer, evidence, layer_idx == 0
                    )
                    _check_bucket(
                        layer, widened[:m], "split2", probe, timer, evidence, False
                    )
        finally:
            gate._split2_hi, gate._split2_lo, gate._split2_key = previous


def _prewarm(layers, modes, deadline):
    """Bind the precompiled symbols and validate serving-context cuBLAS policy."""
    from . import router_splitk as kernel

    device = layers[0].gate.weight.device
    kernel.prepare_native(device)
    probe = (
        kernel.precision_probe(device)
        if any(path == "linear" for path, _ in modes)
        else None
    )
    if any(path == "split2" for path, _ in modes):
        # Stock builds these lazily; doing so at startup prevents allocations
        # and conversion kernels from first appearing during graph capture.
        for layer in layers:
            if time.monotonic() >= deadline:
                raise TimeoutError("router parent warmup deadline")
            layer.gate._build_split2()
    for (path, rows), mode in sorted(modes.items()):
        if time.monotonic() >= deadline:
            raise TimeoutError("router parent warmup deadline")
        # Grid sizes are launch arguments. The cubin has a fixed set of symbols
        # for all sizes; qualification executed each admitted shape in the child.
        if path == "linear" and kernel.detect_precision(probe, rows) != mode:
            raise ValueError("parent cuBLAS precision differs from router child")
    torch.cuda.synchronize(device)


def prepare(runner):
    # Clear any previous decision before a requalification. Neither exception
    # handling nor a local early-out may skip the CPU-group collective.
    from .prefill_gate import _gather

    evidence, layers, plan = Evidence(), [], None
    try:
        from sglang.srt.models.muse_spark import MuseSpark1xRouter
        from sglang.srt.runtime_context import get_exec

        from .router_splitk_probe import isolated

        layers = [
            layer
            for layer in runner.model.modules()
            if isinstance(getattr(layer, "gate", None), MuseSpark1xRouter)
        ]
        for layer in layers:
            layer.gate._rsk = None
        if not layers:
            raise ValueError("no Muse router layers")
        if get_exec().deterministic.enable_deterministic_inference:
            raise ValueError("batch-invariant inference enabled")
        if get_exec().moe.enable_muse_spark_fp32_router_gemv:
            raise ValueError("legacy router GEMV enabled")
        device = layers[0].gate.weight.device
        if device.type != "cuda":
            raise ValueError("requires CUDA")
        with torch.cuda.device(device), torch.no_grad():
            evidence = isolated(layers, runner.server_args, STARTUP_SECONDS)
    except Exception as exc:  # noqa: BLE001 - every rank must reach the vote
        evidence.error = f"{type(exc).__name__}: {exc}"
    try:
        modes, status = decide(_gather(evidence))
    except Exception as exc:  # noqa: BLE001 - a collective error disables dispatch
        modes, status = decide([Evidence(error=f"TP vote failed: {exc}")])
    # All ranks execute this second vote, even after an empty/failed first
    # decision. A local bind/warm failure must prevent peer hook publication.
    ready = Evidence(modes=modes)
    previous_split = []
    try:
        if modes:
            previous_split = [
                (layer.gate._split2_hi, layer.gate._split2_lo, layer.gate._split2_key)
                for layer in layers
            ]
            with torch.cuda.device(device), torch.no_grad():
                _prewarm(layers, modes, time.monotonic() + 15)
                plan = Plan(modes)
    except Exception as exc:  # noqa: BLE001 - every rank must reach readiness vote
        ready.error = f"router parent preparation: {type(exc).__name__}: {exc}"
    try:
        installed, readiness = decide(_gather(ready))
    except Exception as exc:  # noqa: BLE001 - a collective error disables dispatch
        installed, readiness = decide(
            [Evidence(error=f"TP readiness vote failed: {exc}")]
        )
    if modes and not installed:
        status.update(rsk_active=False, rsk_reason=readiness["rsk_reason"])
    added_bytes = 0
    if installed:
        plan.modes = installed
        for layer, previous in zip(layers, previous_split):
            layer.gate._rsk = plan
            for current, old in zip(
                (layer.gate._split2_hi, layer.gate._split2_lo), previous[:2]
            ):
                if current is not None and current is not old:
                    added_bytes += current.numel() * current.element_size()
    else:
        # A peer's failure also rolls back successful local warmup replicas.
        # Never retain an extra model-sized BF16 cache for a rejected flag.
        for layer, previous in zip(layers, previous_split):
            layer.gate._split2_hi, layer.gate._split2_lo, layer.gate._split2_key = (
                previous
            )
    status["rsk_parent_added_split2_bytes"] = added_bytes
    runner.model._rsk_status = status
    logging.getLogger(__name__).info("Muse router split-K %s", status)
