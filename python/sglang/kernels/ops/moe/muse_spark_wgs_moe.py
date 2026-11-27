"""Muse Spark NVFP4 routed experts in one persistent Hopper kernel, on Marlin-prepared weights.

For decode and target-verify batches (up to 384 tokens) this replaces the Marlin path's five launches
(`moe_align_block_size`, two `moe_wna16_marlin_gemm`, `silu_and_mul`, `fused_post_expert_norm_weighted_sum`) with
one: routing, GEMM1 + SwiGLU, GEMM2, the post-expert RMSNorm and the top-k weighted sum. It reads the weights in the
layout `prepare_moe_nvfp4_layer_for_marlin` produced, so no extra weight memory is needed and prefill keeps
using Marlin. See csrc/moe/muse_spark_wgs_moe.cuh.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
MAX_TOKENS = 384
# Smaller batches keep Marlin: the kernel's small-batch variants are not ported.
MIN_TOKENS = 17
MAX_LOCAL_EXPERTS = 32

# Mirrors of the kernel's scratch sizes (csrc/moe/muse_spark_wgs_moe.cuh).
_EMAX = MAX_TOKENS * TOP_K
_JMAX = 32 + _EMAX // 64 + 8
_SLOTS = 160
_FLAG_INTS = 4096 + 2 * _SLOTS * 4
_FIX_FLOATS = 2 * _SLOTS * 4 * 8 * 512
_ACT_ELEMS = (_EMAX + 2 * (_EMAX + 8 * _JMAX)) * HIDDEN


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_wgs_moe",
        cuda_files=["moe/muse_spark_wgs_moe.cuh"],
        cuda_wrappers=[("run", "MuseSparkWgsMoe::run")],
        # No fast math: the SwiGLU uses explicit intrinsics, and denormal flushing would change GEMM outputs.
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def available() -> bool:
    try:
        _jit_module()
        return True
    except Exception as e:  # toolchain dependent
        logger.warning("Muse Spark WGS MoE kernel unavailable, using Marlin: %s", e)
        return False


_SCRATCH: Dict[torch.device, tuple] = {}


def _scratch(device: torch.device) -> tuple:
    """Flags, stream-K partial sums and activation buffers, shared by every MoE layer on the device (the layers
    run one after another on one stream). The flags and partial sums must start zeroed; the kernel keeps them
    consistent from launch to launch, so they are allocated once, outside any CUDA graph capture."""
    s = _SCRATCH.get(device)
    if s is None:
        s = (
            torch.zeros(_FLAG_INTS, dtype=torch.int32, device=device),
            torch.zeros(_FIX_FLOATS, dtype=torch.float32, device=device),
            torch.empty(_ACT_ELEMS, dtype=torch.bfloat16, device=device),
        )
        _SCRATCH[device] = s
    return s


def scratch_ready(device: torch.device) -> bool:
    return device in _SCRATCH


def prepare(device: torch.device) -> bool:
    """Compile the kernel and allocate the scratch (call outside CUDA graph capture). False if unavailable."""
    if not available():
        return False
    _scratch(device)
    return True


_VERIFIED: Dict[torch.device, bool] = {}


def verified(device: torch.device):
    """None until the device's self-check ran, then its result."""
    return _VERIFIED.get(device)


def set_verified(device: torch.device, ok: bool) -> None:
    _VERIFIED[device] = ok


_SELF_CHECK_TOKENS = (8, 16, 32, 64, 128, 256, MAX_TOKENS)
# Prefill-sized batches, which the kernel does not serve: the tuning pass logs Marlin's time there for comparison.
_MARLIN_ONLY_TOKENS = (1024, 4096)

_RANGE: Dict[torch.device, tuple] = {}


def token_range(device: torch.device) -> tuple:
    """(lowest, highest) batch size in tokens that the kernel serves on this device."""
    return _RANGE.get(device, (MIN_TOKENS, MAX_TOKENS))


def _timed(fn, args, reps: int = 3):
    """(output, best time in us) of fn(*args) after one warm call."""
    out = fn(*args)
    best = float("inf")
    for _ in range(reps):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        out = fn(*args)
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end) * 1e3)
    return out, best


def _graph_time(fn, args, reps: int = 20) -> float:
    """Time in us of fn(*args) replayed from a private CUDA graph, which is how a served decode step runs it: GPU
    time only, without the host work between launches that an eager call adds."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        fn(*args)
    best = float("inf")
    for _ in range(3):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for _ in range(reps):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end) * 1e3 / reps)
    graph.reset()
    return best


def pick_range(times: dict, good: dict, margin: float = 0.03) -> tuple:
    """The token range to serve, from graph-replay times {tokens: (kernel us, Marlin us)} and the agreement
    {tokens: bool}. Starts from [MIN_TOKENS, MAX_TOKENS], drops sizes from either end where the kernel is slower
    than Marlin, and extends below MIN_TOKENS only where it agrees with Marlin and is faster. A size between two
    measured ones follows the larger, and no size below the smallest measured one is served. (1, 0) means no size."""

    def slower(t):
        return times[t][0] > times[t][1] * (1 + margin)

    def faster(t):
        return good.get(t, False) and times[t][0] < times[t][1] * (1 - margin)

    sizes = sorted(t for t in times if MIN_TOKENS <= t <= MAX_TOKENS)
    lo, hi = MIN_TOKENS, MAX_TOKENS
    while sizes and slower(sizes[-1]):
        sizes.pop()
        hi = sizes[-1] if sizes else 0
    while sizes and slower(sizes[0]):
        lo = sizes.pop(0) + 1
    if not sizes:
        return 1, 0
    if lo == MIN_TOKENS:
        below = sorted(t for t in times if t < MIN_TOKENS)
        while below and faster(below[-1]):
            t = below.pop()
            lo = below[-1] + 1 if below else t
    return lo, hi


def self_check(
    fused,
    reference,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    min_tokens: int,
    max_rel_l2: float = 2e-2,
    tune: bool = False,
) -> bool:
    """One-time check of the fused kernel against the reference path (outside graph capture), on the first rows of
    the given batch (tiled if it is shorter) at a range of batch sizes. False if they disagree at any size the
    caller would use (>= min_tokens), so the caller keeps the reference path. With tune (the batch must then be
    routed as when serving), it also times both paths from CUDA graphs and narrows or extends the served token
    range to where the kernel is the faster one. Logs one line: the largest relative L2 difference and the times."""
    ok = True
    good, cases, worst = {}, {}, 0.0

    def tiled(t):
        rows = torch.arange(t, device=x.device) % x.shape[0]
        return (
            x[rows].contiguous(),
            topk_ids[rows].contiguous(),
            topk_scores[rows].contiguous(),
        )

    try:
        torch.cuda.synchronize()
        for t in sorted({x.shape[0], *_SELF_CHECK_TOKENS}):
            args = tiled(t)
            out, t_fused = _timed(fused, args)
            ref, t_ref = _timed(reference, args)
            rel = float(
                (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)
            )
            good[t] = rel <= max_rel_l2 and bool(torch.isfinite(out).all())
            cases[t] = args
            ok = ok and (good[t] or t < min_tokens)
            worst = max(worst, rel) if good[t] or t >= min_tokens else worst
            logger.debug(
                "Muse Spark WGS MoE self-check at %d tokens: rel L2 vs Marlin %.3e, %.1f us vs %.1f us%s",
                t,
                rel,
                t_fused,
                t_ref,
                "" if good[t] else " (disagrees)",
            )
    except Exception as e:  # a launch or shape error: keep the reference path
        logger.warning("Muse Spark WGS MoE self-check failed, keeping Marlin: %s", e)
        return False
    if not ok:
        logger.warning(
            "Muse Spark WGS MoE disabled on %s: it disagrees with Marlin", x.device
        )
        return False
    summary = f"max rel L2 vs Marlin {worst:.3e}"
    if tune:
        try:
            times = {
                t: (_graph_time(fused, args), _graph_time(reference, args))
                for t, args in cases.items()
            }
            _RANGE[x.device] = pick_range(times, good)
            summary += "; graph-replay us, kernel/Marlin by tokens: " + " ".join(
                f"{t}:{a:.0f}/{b:.0f}" for t, (a, b) in sorted(times.items())
            )
            del cases, times
            marlin = {
                t: _graph_time(reference, tiled(t), reps=3) for t in _MARLIN_ONLY_TOKENS
            }
            summary += "; Marlin alone: " + " ".join(
                f"{t}:{a:.0f}" for t, a in marlin.items()
            )
        except Exception as e:  # keep the range found so far, or the default one
            summary += f"; graph timing failed: {e}"
        torch.cuda.empty_cache()
    logger.info(
        "Muse Spark WGS MoE self-check: %s; serving %d-%d tokens",
        summary,
        *token_range(x.device),
    )
    return ok


def muse_spark_wgs_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    local_start: int,
) -> torch.Tensor:
    """out[t] = sum over t's routes to this rank's experts of topk_weights[t, s] * RMSNorm(expert(x[t])), with the
    norm in weight-first form; x is the pre-normed [T, 4096] BF16 expert input, T <= 384."""
    out = torch.empty_like(x)
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() % 16:
        ids = ids.clone()
    flags, fix, act = _scratch(x.device)
    _jit_module().run(
        x,
        ids,
        topk_weights.to(torch.float32).contiguous(),
        w13,
        w13_scale,
        w13_global_scale,
        w2,
        w2_scale,
        w2_global_scale,
        norm_weight,
        out,
        flags,
        fix,
        act,
        int(local_start),
        float(eps),
    )
    return out
