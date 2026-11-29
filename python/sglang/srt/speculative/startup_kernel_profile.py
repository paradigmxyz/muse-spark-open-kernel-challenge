import logging
import re
import statistics
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.muse_spark import muse_spark_expert_load

logger = logging.getLogger(__name__)

_CATEGORIES = (
    ("moe", re.compile(r"moe|marlin|nvfp4|expert", re.I)),
    ("attention", re.compile(r"flash|fmha|attn|attention", re.I)),
    (
        "comm",
        re.compile(
            r"nccl|all_?reduce|all_?gather|reduce_?scatter|cross_device|custom_?ar"
            r"|multimem|one_?shot|two_?shot|lamport",
            re.I,
        ),
    ),
    ("gemm", re.compile(r"gemm|nvjet|xmma|cutlass|cublas|matmul|splitk", re.I)),
    ("norm", re.compile(r"norm|rms", re.I)),
    ("sampling", re.compile(r"top_?k|argmax|softmax|sampl|accept|selector", re.I)),
)
_PREFILL_MIN_TOKENS = 8192
_VERIFY_SKIP = 180
_VERIFY_STEPS = 20
_TOP_KERNELS = 10
_TOP_HOST = 12


def categorize(name: str) -> str:
    for category, pattern in _CATEGORIES:
        if pattern.search(name):
            return category
    return "other"


def summarize(
    *, label: str, kernels: Dict[str, Tuple[float, int]], steps: int, wall_ms: float, host_ms: float = 0.0
) -> List[str]:
    total_us = sum(us for us, _ in kernels.values()) or 1.0
    by_category: Dict[str, float] = {}
    for name, (us, _) in kernels.items():
        category = categorize(name)
        by_category[category] = by_category.get(category, 0.0) + us
    shares = ", ".join(
        f"{c} {us / steps / 1000:.2f} ms ({100 * us / total_us:.0f}%)"
        for c, us in sorted(by_category.items(), key=lambda kv: -kv[1])
    )
    lines = [
        f"DFLASH startup profile {label}: {steps} step(s), wall {wall_ms / steps:.2f} ms/step, "
        f"worker host {host_ms / steps:.2f} ms/step, "
        f"kernels {total_us / steps / 1000:.2f} ms/step: {shares}"
    ]
    top = sorted(kernels.items(), key=lambda kv: -kv[1][0])[:_TOP_KERNELS]
    lines.append(
        f"DFLASH startup profile {label} top kernels: "
        + "; ".join(
            f"{name[:70]} {us / steps:.0f} us x{count // steps}" for name, (us, count) in top
        )
    )
    return lines


def summarize_host(*, label: str, events: Dict[str, Tuple[float, int]], steps: int, host_ms: float) -> str:
    covered_us = sum(us for us, _ in events.values())
    top = sorted(events.items(), key=lambda kv: -kv[1][0])[:_TOP_HOST]
    return (
        f"DFLASH startup profile {label} host: ops {covered_us / steps / 1000:.2f} of "
        f"{host_ms / steps:.2f} ms/step; "
        + "; ".join(f"{name[:48]} {us / steps:.0f} us x{count / steps:.1f}" for name, (us, count) in top)
    )


def _host_times(prof) -> Dict[str, Tuple[float, int]]:
    out: Dict[str, Tuple[float, int]] = {}
    for event in prof.events():
        if event.device_type != torch.autograd.DeviceType.CPU:
            continue
        us, count = out.get(event.name, (0.0, 0))
        out[event.name] = (us + event.self_cpu_time_total, count + 1)
    return out


def _kernel_times(prof) -> Dict[str, Tuple[float, int]]:
    out: Dict[str, Tuple[float, int]] = {}
    for event in prof.events():
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        us, count = out.get(event.name, (0.0, 0))
        out[event.name] = (us + event.time_range.elapsed_us(), count + 1)
    return out


def _busy_us(prof) -> float:
    """GPU time covered by at least one kernel (overlapping PDL kernels counted once)."""
    spans = sorted(
        (e.time_range.start, e.time_range.end)
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
    )
    busy, lo, hi = 0.0, None, None
    for a, b in spans:
        if hi is None or a > hi:
            busy += 0.0 if hi is None else hi - lo
            lo, hi = a, b
        else:
            hi = max(hi, b)
    return busy + (0.0 if hi is None else hi - lo)


_ALL_REDUCE = re.compile(r"all_?reduce", re.I)


def summarize_all_reduce(*, label: str, prof, steps: int) -> Optional[str]:
    calls = sorted(
        (e.time_range.start, e.time_range.elapsed_us())
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA and _ALL_REDUCE.search(e.name)
    )
    per = len(calls) // steps
    if per == 0:
        return None
    us = [d for _, d in calls[: per * steps]]
    med = [statistics.median(us[s * per + i] for s in range(steps)) for i in range(per)]
    ranked = sorted(us)
    worst = sorted(range(per), key=lambda i: -med[i])[:5]
    return (
        f"DFLASH startup profile {label} all-reduce: {per} calls/step, p50 {ranked[len(us) // 2]:.1f} us, "
        f"p90 {ranked[int(0.9 * len(us))]:.1f}, max {ranked[-1]:.1f}; median by position: first {med[0]:.1f}, "
        f"2-10 {statistics.median(med[1:10] or med):.1f}, rest {statistics.median(med[10:] or med):.1f}; "
        f"largest call per step {sum(max(us[s * per:(s + 1) * per]) for s in range(steps)) / steps:.1f} us; "
        "slowest positions " + ", ".join(f"#{i} {med[i]:.1f}" for i in worst)
    )


class StartupKernelProfile:

    def __init__(
        self,
        *,
        full_report: bool = True,
        probe_running: Callable[[], bool] = lambda: False,
        diag: bool = False,
    ):
        self._full_report = full_report
        self._probe_running = probe_running
        self._deferred: List[str] = []
        self._phase = "prefill"
        self._verify_seen = 0
        self._prof = None
        self._t0 = 0.0
        self._host_s = 0.0
        self._label = ""
        self._load_before = None
        self._diag = DiagWindows(full_report=full_report) if diag else None

    def wrap(self, forward: Callable) -> Callable:
        def profiled(batch, *args, **kwargs):
            if self._phase == "done":
                if self._diag is not None and not self._diag.off:
                    return self._diag.run(forward, batch, args, kwargs)
                return forward(batch, *args, **kwargs)
            prefill = batch.forward_mode.is_extend() or batch.is_extend_in_batch
            self._maybe_start(batch=batch, prefill=prefill)
            t0 = time.perf_counter()
            result = forward(batch, *args, **kwargs)
            if self._prof is not None:
                self._host_s += time.perf_counter() - t0
            self._maybe_stop(prefill=prefill)
            return result

        return profiled

    def _maybe_start(self, *, batch, prefill: bool) -> None:
        if self._prof is not None:
            return
        tokens = batch.extend_num_tokens or 0
        if self._phase == "prefill" and prefill and tokens >= _PREFILL_MIN_TOKENS:
            self._start(label=f"prefill ({tokens} tokens, {len(batch.reqs)} requests)")
        elif self._phase in ("verify", "host") and not prefill:
            self._verify_seen += 1
            if self._verify_seen == _VERIFY_SKIP:
                probe = ", probe running" if self._probe_running() else ""
                self._start(label=f"{self._phase} (batch {len(batch.reqs)}{probe})")

    def _start(self, *, label: str) -> None:
        try:
            torch.cuda.synchronize()
            activities = [torch.profiler.ProfilerActivity.CUDA]
            if self._phase == "host":
                activities.append(torch.profiler.ProfilerActivity.CPU)
            self._prof = torch.profiler.profile(activities=activities)
            self._prof.start()
            if self._phase == "prefill":
                self._load_before = muse_spark_expert_load.snapshot()
            self._label = label
            self._host_s = 0.0
            self._t0 = time.perf_counter()
        except Exception as e:
            logger.warning(f"DFLASH startup profile not started: {type(e).__name__}: {e}")
            self._prof, self._phase = None, "done"

    def _maybe_stop(self, *, prefill: bool) -> None:
        if self._prof is None:
            return
        if self._phase == "prefill":
            steps = 1
        elif not prefill and self._verify_seen >= _VERIFY_SKIP + _VERIFY_STEPS - 1:
            steps = _VERIFY_STEPS
        else:
            if not prefill:
                self._verify_seen += 1
            return
        try:
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - self._t0) * 1000
            self._prof.stop()
            lines = summarize(
                label=self._label,
                kernels=_kernel_times(self._prof),
                steps=steps,
                wall_ms=wall_ms,
                host_ms=self._host_s * 1000,
            )
            if self._phase == "host":
                lines = [
                    summarize_host(
                        label=self._label,
                        events=_host_times(self._prof),
                        steps=steps,
                        host_ms=self._host_s * 1000,
                    )
                ]
            elif not self._full_report:
                lines = lines[:1]
            if self._phase == "verify":
                try:
                    ar_line = summarize_all_reduce(label=self._label, prof=self._prof, steps=steps)
                except Exception as e:
                    ar_line = f"DFLASH startup profile all-reduce line failed: {type(e).__name__}: {e}"
                lines += [ar_line] if ar_line else []
            elif self._phase == "prefill" and self._load_before is not None:
                lines.append(
                    muse_spark_expert_load.report(
                        before=self._load_before, after=muse_spark_expert_load.snapshot()
                    )
                )
            if self._phase == "prefill":
                self._deferred = lines
            else:
                for line in lines:
                    logger.info(line)
        except Exception as e:
            logger.warning(f"DFLASH startup profile failed: {type(e).__name__}: {e}")
            self._phase = "done"
        self._prof = None
        if self._phase == "prefill":
            self._phase = "verify"
        elif self._phase == "verify" and self._full_report:
            self._phase = "host"
            self._verify_seen = _VERIFY_SKIP - 1
        else:
            self._phase = "done"
        if self._phase == "done":
            for line in self._deferred:
                logger.info(line)
            self._deferred = []


DIAG_WARMUP = "muse_diag"
DIAG_SKIP_STEPS = 6
DIAG_STEPS = 20


class DiagWindows:
    """Startup diagnostics driven by the muse_diag warmup, keyed by request-id tags.

    Request ids look like ``muse_diag-<tag>-<i>``. A decode tag ``bN`` is profiled once the batch holds
    exactly its N requests: a CUDA-only window (wall, kernels, all-reduce) then a CPU+CUDA window (host
    spans). The ``warm`` tag profiles one prefill forward. Turns itself off at the first batch of other
    requests once diagnostics have started, so served traffic runs unwrapped.
    """

    def __init__(self, *, full_report: bool):
        self._full_report = full_report
        self.off = False
        self._started = False
        self._window_tag: Optional[str] = None
        self._steps: Dict[str, int] = {}
        self._done = set()
        self._prof = None
        self._open_tag: Optional[str] = None
        self._t0 = 0.0
        self._host_s = 0.0
        self._busy_ms: Dict[str, float] = {}
        self._marks: List[tuple] = []
        # Printed after the last diag window: the judge keeps only the head and tail of the startup log.
        self._late: List[str] = []

    def _flush_late(self) -> None:
        for line in self._late:
            logger.info(line)
        self._late = []

    def _abort_open_window(self) -> None:
        try:
            self._prof.stop()
        except Exception:
            pass
        logger.info(f"DFLASH diag window for {self._open_tag} aborted: the batch changed before it closed")
        self._done.add(self._open_tag)
        self._prof, self._open_tag = None, None

    def _key(self, batch) -> Optional[Tuple[str, bool]]:
        reqs = getattr(batch, "reqs", None) or []
        rids = [r.rid for r in reqs]
        if not rids or not all(isinstance(r, str) and r.startswith(DIAG_WARMUP + "-") for r in rids):
            return None
        tags = {r.split("-")[1] for r in rids}
        prefill = batch.forward_mode.is_extend() or batch.is_extend_in_batch
        if len(tags) != 1:
            return ("mixed", prefill)
        tag = tags.pop()
        if tag == "warm":
            return (tag, prefill) if prefill else ("skip", prefill)
        if tag.startswith("b") and not prefill and len(rids) == int(tag[1:]):
            return (tag, False)
        return ("skip", prefill)

    def run(self, forward: Callable, batch, args, kwargs):
        key = self._key(batch)
        if self._prof is not None and (key is None or key[0] != self._open_tag):
            self._abort_open_window()
        if key is None:
            if self._started and getattr(batch, "reqs", None):
                self.off = True
                self._flush_late()
            return forward(batch, *args, **kwargs)
        self._started = True
        tag, prefill = key
        if tag in ("mixed", "skip") or tag in self._done:
            return forward(batch, *args, **kwargs)
        n = self._steps.get(tag, 0) + 1
        self._steps[tag] = n
        self._window_tag = tag
        if tag == "warm":
            return self._window(forward, batch, args, kwargs, label=f"warm extend ({batch.extend_num_tokens or 0} "
                                f"tokens, {len(batch.reqs)} requests)", cpu=False, first=True, last=True, tag=tag)
        a0, b0 = DIAG_SKIP_STEPS + 1, DIAG_SKIP_STEPS + DIAG_STEPS + 1
        label = f"step (batch {tag[1:]})"
        self._window_tag = tag
        if a0 <= n < b0:
            return self._window(forward, batch, args, kwargs, label=label, cpu=False, first=n == a0,
                                last=n == b0 - 1, tag=None)
        if b0 <= n < b0 + DIAG_STEPS:
            return self._window(forward, batch, args, kwargs, label=label, cpu=True, first=n == b0,
                                last=n == b0 + DIAG_STEPS - 1, tag=None)
        c0 = b0 + DIAG_STEPS
        if c0 <= n < c0 + DIAG_STEPS:
            return self._timed(forward, batch, args, kwargs, label=label, first=n == c0,
                               last=n == c0 + DIAG_STEPS - 1, tag=tag)
        return forward(batch, *args, **kwargs)

    def _timed(self, forward, batch, args, kwargs, *, label, first, last, tag):
        """Unprofiled steps: wall, host time in the forward, and GPU span inside / idle between forwards
        from CUDA events on the forward stream. Compared with the profiled window's GPU busy time."""
        if first:
            torch.cuda.synchronize()
            self._marks, self._t0 = [], time.perf_counter()
        enter = torch.cuda.Event(enable_timing=True)
        enter.record()
        t0 = time.perf_counter()
        result = forward(batch, *args, **kwargs)
        host_s = time.perf_counter() - t0
        leave = torch.cuda.Event(enable_timing=True)
        leave.record()
        self._marks.append((enter, leave, host_s))
        if last:
            try:
                torch.cuda.synchronize()
                n = len(self._marks)
                wall = (time.perf_counter() - self._t0) * 1000 / n
                inside = sum(a.elapsed_time(b) for a, b, _ in self._marks) / n
                between = sum(self._marks[i][1].elapsed_time(self._marks[i + 1][0]) for i in range(n - 1)) / (n - 1)
                host = sum(h for _, _, h in self._marks) * 1000 / n
                busy = self._busy_ms.get(tag)
                busy_s = f"{busy:.2f}" if busy is not None else "n/a"
                self._late.append(
                    f"DFLASH unprofiled {label}: {n} steps, wall {wall:.2f} ms/step, worker host {host:.2f}, "
                    f"GPU span in forward {inside:.2f}, GPU idle between forwards {between:.2f}; "
                    f"GPU busy when profiled {busy_s} ms/step"
                )
            except Exception as e:
                logger.warning(f"DFLASH unprofiled window failed: {type(e).__name__}: {e}")
            self._marks = []
            self._done.add(tag)
        return result

    def _window(self, forward, batch, args, kwargs, *, label, cpu, first, last, tag):
        if first:
            try:
                torch.cuda.synchronize()
                activities = [torch.profiler.ProfilerActivity.CUDA]
                if cpu:
                    activities.append(torch.profiler.ProfilerActivity.CPU)
                self._prof = torch.profiler.profile(activities=activities)
                self._prof.start()
                self._open_tag = tag if tag is not None else self._window_tag
                self._t0, self._host_s = time.perf_counter(), 0.0
            except Exception as e:
                logger.warning(f"DFLASH diag profile not started: {type(e).__name__}: {e}")
                self._prof, self.off = None, True
        t0 = time.perf_counter()
        result = forward(batch, *args, **kwargs)
        if self._prof is None:
            return result
        self._host_s += time.perf_counter() - t0
        if last:
            self._finish(label=label, cpu=cpu, steps=1 if tag == "warm" else DIAG_STEPS)
            if tag is not None:
                self._done.add(tag)
        return result

    def _finish(self, *, label: str, cpu: bool, steps: int) -> None:
        try:
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - self._t0) * 1000
            self._prof.stop()
            name = f"diag {label}"
            if cpu:
                lines = [summarize_host(label=name, events=_host_times(self._prof), steps=steps,
                                        host_ms=self._host_s * 1000)]
            else:
                lines = summarize(label=name, kernels=_kernel_times(self._prof), steps=steps, wall_ms=wall_ms,
                                  host_ms=self._host_s * 1000)
                ar = summarize_all_reduce(label=name, prof=self._prof, steps=steps)
                lines += [ar] if ar else []
                self._busy_ms[self._open_tag] = _busy_us(self._prof) / steps / 1000
            if not self._full_report:
                lines = lines[:1] if not cpu else []
            for line in lines:
                logger.info(line)
            if label.startswith("warm"):
                self._flush_late()
        except Exception as e:
            logger.warning(f"DFLASH diag profile failed: {type(e).__name__}: {e}")
            self.off = True
        self._prof, self._open_tag = None, None
