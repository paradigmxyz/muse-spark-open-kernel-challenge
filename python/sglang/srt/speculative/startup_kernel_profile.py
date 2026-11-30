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

    def __init__(self, *, full_report: bool = True, probe_running: Callable[[], bool] = lambda: False):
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

    def wrap(self, forward: Callable) -> Callable:
        def profiled(batch, *args, **kwargs):
            if self._phase == "done":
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
