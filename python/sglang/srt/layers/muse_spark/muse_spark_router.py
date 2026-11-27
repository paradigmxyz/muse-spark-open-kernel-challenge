"""Muse Spark's MoE router on Hopper kernels (``SGLANG_ENABLE_MUSE_SPARK_ROUTER_GEMM``).

With ``SGLANG_ENABLE_MUSE_SPARK_ROUTER_FP32_GEMM``, up to 8 tokens run
stock's ``muse_spark/router_gemm.cuh`` in FP32, where stock ``F.linear`` on the FP32 weight runs in TF32.
9 to 256 tokens run ``gemm/muse_spark_router.cuh``, which forms the same BF16 high and low weight
halves as stock ``forward_split2`` and accumulates both in FP32 in one pass instead of two GEMMs and
an add, reading the router weight where stock keeps it. Larger batches keep the stock path. The FP32
kernel reads the weight in [hidden, experts] order, so with its switch on each router keeps that copy.

At load, the first router's real weight runs both kernels against an FP64 reference at many widths,
twice for determinism and once more through CUDA graph replay, and each kernel build is timed against
stock with a cold L2. Routing must match across ranks, so all TP ranks then adopt the same decision;
any failure keeps the stock router everywhere.
"""

from __future__ import annotations

import logging
import statistics
from typing import Callable, Optional

import msgspec
import torch

from sglang.kernels.ops.gemm.muse_spark_router import (
    MAX_TOKENS,
    TILE_BUCKETS,
    muse_spark_router_split_bf16_gemm,
    tile_bucket,
)
from sglang.kernels.ops.gemm.muse_spark_router_gemm import (
    MAX_TOKENS as FP32_MAX_TOKENS,
)
from sglang.kernels.ops.gemm.muse_spark_router_gemm import (
    router_gemm,
)
from sglang.srt.distributed import get_tp_group
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import muse_spark_startup_report as startup_report
from sglang.srt.utils.common import get_device_capability, is_cuda

logger = logging.getLogger(__name__)

_FP32_TOKENS = (1, 3, 8)
_SPLIT_TOKENS = (9, 16, 17, 31, 32, 33, 64, 65, 100, 128, 129, 200, 255, 256)
_GRAPH_SPLIT_TOKENS = (32, 256)
# Per output, of sum |x * w|: FP32 accumulation over K = 8192 in these kernels' orders stays below
# 2^-24 (CPU emulation of both kernels); a misplaced or dropped weight is near 2^-7.
_ACCUMULATION_TOLERANCE = 2.0**-14
_TIMING_REPEATS = 20
_L2_FLUSH_BYTES = 128 << 20  # well above the H200's 50 MB L2


class RouterKernels(msgspec.Struct, frozen=True):
    """The batch sizes that run the kernels, fixed at load."""

    fp32: bool
    # Largest batch of each split-kernel build (TILE_BUCKETS) that runs it.
    split_buckets: frozenset[int]

    def runs_fp32(self, x: torch.Tensor) -> bool:
        return (
            self.fp32
            and x.dtype == torch.float32
            and x.dim() == 2
            and 0 < x.shape[0] <= FP32_MAX_TOKENS
        )

    def runs_split(self, x: torch.Tensor) -> bool:
        return (
            x.dtype == torch.bfloat16
            and x.dim() == 2
            and 0 < x.shape[0] <= MAX_TOKENS
            and tile_bucket(x.shape[0]) in self.split_buckets
            and x.is_contiguous()
        )


class _SelfTestFailure(Exception):
    pass


class _Report(msgspec.Struct, frozen=True):
    # One flag per kernel build, FP32 first: passed every check and ran faster than stock.
    flags: list[int]
    max_diff: dict[int, float]  # batch -> max |logit - stock| on random inputs
    topk_differs: int
    topk_tokens: int
    timings: list[tuple[int, float, float]]  # (batch, kernel us, stock us)


def enabled() -> bool:
    return (
        envs.SGLANG_ENABLE_MUSE_SPARK_ROUTER_GEMM.get()
        and is_cuda()
        and get_device_capability() == (9, 0)
    )


def select_kernels(
    router: torch.nn.Module, *, route_multiplier: Optional[float], top_k: int
) -> Optional[RouterKernels]:
    """Self-tests ``router`` (stock paths still active) and returns what every TP rank may run."""
    report, reason = None, None
    try:
        report = _self_test(
            router,
            route_multiplier=route_multiplier,
            top_k=top_k,
            with_fp32=envs.SGLANG_ENABLE_MUSE_SPARK_ROUTER_FP32_GEMM.get(),
        )
        flags = report.flags
    except Exception as exc:
        # Any compile, launch or check failure keeps the stock router.
        reason = f"{type(exc).__name__}: {exc}"
        flags = [0] * (1 + len(TILE_BUCKETS))
    flags = _agree_across_tp(flags)
    kernels = RouterKernels(
        fp32=bool(flags[0]),
        split_buckets=frozenset(
            bucket for (bucket, _, _), flag in zip(TILE_BUCKETS, flags[1:]) if flag
        ),
    )
    if get_tp_group().rank_in_group == 0:
        _log(kernels, report, reason)
    torch.cuda.empty_cache()
    return kernels if kernels.fp32 or kernels.split_buckets else None


def _agree_across_tp(flags: list[int]) -> list[int]:
    group = get_tp_group()
    if group.world_size == 1:
        return flags
    agreed = torch.tensor(flags, dtype=torch.int32)
    torch.distributed.all_reduce(
        agreed, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    return agreed.tolist()


def _log(
    kernels: RouterKernels, report: Optional[_Report], reason: Optional[str]
) -> None:
    if not (kernels.fp32 or kernels.split_buckets):
        if reason is None:
            reason = (
                "slower than stock at every width"
                if report is not None and not any(report.flags)
                else "disabled on another TP rank"
            )
        startup_report.log(
            logger,
            logging.WARNING,
            "[muse-router] router kernels off, keeping stock: %s",
            reason,
        )
        return
    widths = (["1-8 (FP32)"] if kernels.fp32 else []) + [
        f"<={bucket}"
        for bucket, _, _ in TILE_BUCKETS
        if bucket in kernels.split_buckets
    ]
    startup_report.log(
        logger,
        logging.INFO,
        "[muse-router] router kernels on for tokens %s; max |logit - stock| %s; "
        "top-8 differs from stock on %d of %d tokens; us kernel/stock (cold L2) %s",
        ", ".join(widths),
        ", ".join(f"{m}: {d:.2e}" for m, d in report.max_diff.items()),
        report.topk_differs,
        report.topk_tokens,
        ", ".join(f"{m}: {ours:.1f}/{stock:.1f}" for m, ours, stock in report.timings),
    )


# ===== Load-time self-test =====


def _self_test(
    router: torch.nn.Module,
    *,
    route_multiplier: Optional[float],
    top_k: int,
    with_fp32: bool,
) -> _Report:
    weight = router.weight.data
    n, k = weight.shape
    if not (
        weight.dtype == torch.float32
        and weight.is_contiguous()
        and k % 512 == 0
        and n % 64 == 0
        and n >= top_k
    ):
        raise _SelfTestFailure(f"unsupported router weight {weight.dtype} [{n}, {k}]")
    w_kn = weight.t().contiguous() if with_fp32 else None
    hi = weight.to(torch.bfloat16)
    lo = (weight - hi.float()).to(torch.bfloat16)
    split_ref = hi.double() + lo.double()
    generator = torch.Generator(device=weight.device).manual_seed(0)

    def fp32_kernel(x: torch.Tensor) -> torch.Tensor:
        return router_gemm(x, w_kn)

    def split_kernel(x: torch.Tensor) -> torch.Tensor:
        return muse_spark_router_split_bf16_gemm(x, weight)

    fp32_ref = weight.double()
    # With its switch off the FP32 kernel is never built, so it cannot disable the split kernel.
    for m in _FP32_TOKENS if with_fp32 else ():
        _check(fp32_kernel, _random_input(m, k, generator).float(), fp32_ref)
    for m in _SPLIT_TOKENS:
        _check(split_kernel, _random_input(m, k, generator), split_ref)
    _check_graph_replay(fp32_kernel if with_fp32 else None, split_kernel, k, generator)

    bias = router.e_score_correction_bias
    max_diff, differs, tokens = {}, 0, 0
    compared = [(FP32_MAX_TOKENS, fp32_kernel, router.forward)] if with_fp32 else []
    compared += [
        (32, split_kernel, router.forward_split2),
        (MAX_TOKENS, split_kernel, router.forward_split2),
    ]
    for m, kernel, stock in compared:
        x = _random_input(m, k, generator)
        x = x.float() if kernel is fp32_kernel else x
        ours, theirs = kernel(x), stock(x)
        max_diff[m] = (ours - theirs).abs().max().item()
        ids = [_top_k_ids(y, bias, route_multiplier, top_k) for y in (ours, theirs)]
        differs += int((ids[0] != ids[1]).any(dim=-1).sum().item())
        tokens += m

    timings = _time_builds(
        fp32_kernel if with_fp32 else None, split_kernel, router, k, generator
    )
    flags = [int(ours < stock) for _, ours, stock in timings]
    if not with_fp32:
        flags = [0] + flags
    return _Report(
        flags=flags,
        max_diff=max_diff,
        topk_differs=differs,
        topk_tokens=tokens,
        timings=timings,
    )


def _random_input(m: int, k: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(m, k, generator=generator, device=generator.device).to(
        torch.bfloat16
    )


def _check(
    kernel: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    w_ref: torch.Tensor,
) -> None:
    """``w_ref``: the FP64 [N, K] weight the kernel is meant to multiply by."""
    y = kernel(x)
    ref = x.double() @ w_ref.T
    sum_abs = x.double().abs() @ w_ref.abs().T
    bad = ~((y.double() - ref).abs() <= sum_abs * _ACCUMULATION_TOLERANCE)
    if bad.any():
        row, col = (int(i) for i in bad.nonzero()[0])
        raise _SelfTestFailure(
            f"M={x.shape[0]}: {int(bad.sum())} logits off, e.g. [{row}, {col}] = "
            f"{float(y[row, col])} vs FP64 {float(ref[row, col])}"
        )
    if not torch.equal(kernel(x), y):
        raise _SelfTestFailure(f"two launches at M={x.shape[0]} differ")


def _check_graph_replay(
    fp32_kernel: Optional[Callable[[torch.Tensor], torch.Tensor]],
    split_kernel: Callable[[torch.Tensor], torch.Tensor],
    k: int,
    generator: torch.Generator,
) -> None:
    cases = []
    if fp32_kernel is not None:
        cases.append(
            (fp32_kernel, _random_input(FP32_MAX_TOKENS, k, generator).float())
        )
    cases += [
        (split_kernel, _random_input(m, k, generator)) for m in _GRAPH_SPLIT_TOKENS
    ]
    eager = [kernel(x) for kernel, x in cases]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        replayed = [kernel(x) for kernel, x in cases]
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        if not all(torch.equal(r, e) for r, e in zip(replayed, eager)):
            raise _SelfTestFailure("CUDA graph replay differs from eager launches")


def _top_k_ids(
    logits: torch.Tensor,
    bias: torch.Tensor,
    route_multiplier: Optional[float],
    top_k: int,
) -> torch.Tensor:
    if route_multiplier is not None:
        logits = logits * route_multiplier
    scores = torch.sigmoid(logits) + bias
    return scores.topk(top_k, dim=-1).indices.sort(dim=-1).values


def _time_builds(
    fp32_kernel: Optional[Callable[[torch.Tensor], torch.Tensor]],
    split_kernel: Callable[[torch.Tensor], torch.Tensor],
    router: torch.nn.Module,
    k: int,
    generator: torch.Generator,
) -> list[tuple[int, float, float]]:
    """(batch, kernel us, stock us) at the largest batch of each build, FP32 (if given) first."""
    flush = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device=generator.device)
    cases = (
        [] if fp32_kernel is None else [(FP32_MAX_TOKENS, fp32_kernel, router.forward)]
    )
    cases += [(m, split_kernel, router.forward_split2) for m, _, _ in TILE_BUCKETS]
    timings = []
    for m, kernel, stock in cases:
        x = _random_input(m, k, generator)
        x = x.float() if kernel is fp32_kernel else x
        timings.append(
            (
                m,
                _median_us(lambda: kernel(x), flush),
                _median_us(lambda: stock(x), flush),
            )
        )
    return timings


def _median_us(fn: Callable[[], torch.Tensor], flush: torch.Tensor) -> float:
    fn()
    samples = []
    for _ in range(_TIMING_REPEATS):
        flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000)
    return statistics.median(samples)
