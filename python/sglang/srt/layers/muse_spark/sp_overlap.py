"""Overlap the token-sharded prefill collectives of Muse Spark with their GEMMs.

In the residual-stream sharded region of ``models/muse_spark.py`` every layer
moves two [T, H] BF16 tensors between the TP ranks with nothing to hide behind:
the attention output projection is reduce-scattered to the row owners, and the
next layer's attention input is all-gathered for its QKV projection. Each is
split here into two row halves, so that the collective of one half runs on a
communication stream while the GEMM of the other half computes:

* reduce-scatter: half ``c`` multiplies, for every rank ``r``, the rows
  ``r * R + [c * R/2, (c + 1) * R/2)`` of the replicated input. Its product is
  laid out as the reduce-scatter wants it (block ``r`` goes to rank ``r``), and
  the reduced rows are rows ``[c * R/2, (c + 1) * R/2)`` of this rank's ``R``.
* all-gather: half ``c`` gathers rows ``[c * R/2, (c + 1) * R/2)`` of every rank,
  and the projection writes them to their token positions.

Every output row is computed from the same input row and weights, and rank
``r`` still owns the same rows; only the GEMM shape (so cuBLAS may pick another
kernel) and the message size of each collective change. All split collectives
are issued on one stream, in the same order on every rank, and joined before
the caller continues.

Whether this pays depends on how NCCL and cuBLAS share the SMs, which is not
known statically. ``calibrate`` therefore runs both paths at load on the real
projection weights, compares them, times them by CUDA graph replay on every
rank, and enables each split only from the token counts at which it matched
the plain path and was faster on all ranks.
"""

from __future__ import annotations

import contextlib
import logging
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# Row halves per split collective.
_CHUNKS = 2
# Prefill token counts timed at load: the smallest token-sharded forward up to a
# full chunk. A split runs from the smallest of them from which it won at every
# larger one.
_CALIBRATION_TOKENS = (4096, 8192, 16384)
# A split runs only where it took at most this fraction of the plain path's time
# on every rank.
_MAX_TIME_RATIO = 0.97
# Timing: rounds alternating the two paths, each round replaying a graph this
# many times back to back.
_TIMING_ROUNDS = 10
_TIMING_REPLAYS = 4
# Accepted difference from the plain path, relative to its largest magnitude:
# a few BF16 ulps of GEMM accumulation and collective summation order.
_MAX_ABS_DIFF = 2.0**-5
_MAX_REL_DIFF = 2e-3

_KINDS = ("reduce_scatter", "all_gather")

# Communication stream of the split collectives (None: splitting disabled).
_stream = None
# Smallest token count from which each split runs (0: never).
_min_tokens = {kind: 0 for kind in _KINDS}
# SMs kept free of the overlapped GEMMs for the collective's kernels (cuBLAS SM
# count target); chosen per split kind at calibration, 0 when not measured faster.
_CARVEOUT_SMS = 16
_carveout = {kind: 0 for kind in _KINDS}
# Smallest token count from which the expert region runs in row halves (0: never).
_experts_min_tokens = 0
_experts_calibrated = False
# Load-time measurements, logged once memory sizing is final (see report).
_report: List[str] = []
_calibrated = False


class SplitPlan:
    """The split collectives of one token-sharded forward and their stream."""

    __slots__ = ("stream", "reduce_scatter", "all_gather", "experts")

    def __init__(
        self, stream, reduce_scatter: bool, all_gather: bool, experts: bool = False
    ):
        self.stream = stream
        self.reduce_scatter = reduce_scatter
        self.all_gather = all_gather
        # The expert region in two row halves (MuseSpark1xMoE._forward_expert_halves).
        self.experts = experts


def plan(num_tokens: int, rows: int, world_size: int) -> Optional[SplitPlan]:
    """Which collectives of a ``num_tokens``-row forward run split, or None.

    A host-side function of the token count only, so every rank and every replay
    of a captured graph bucket takes the same path. The row blocks must be
    unpadded and split evenly, which holds for every prefill graph bucket of the
    token-sharded region.
    """
    if _stream is None or num_tokens != rows * world_size or rows % _CHUNKS:
        return None
    reduce_scatter = 0 < _min_tokens["reduce_scatter"] <= num_tokens
    all_gather = 0 < _min_tokens["all_gather"] <= num_tokens
    experts = 0 < _experts_min_tokens <= num_tokens
    if not (reduce_scatter or all_gather or experts):
        return None
    return SplitPlan(_stream, reduce_scatter, all_gather, experts)


@contextlib.contextmanager
def _sm_carveout(sms: int):
    """cuBLAS leaves ``sms`` SMs free inside the block (captured into CUDA graphs)."""
    setter = getattr(torch._C, "_set_sm_carveout_experimental", None)
    getter = getattr(torch._C, "_get_sm_carveout_experimental", None)
    if not sms or setter is None or getter is None:
        yield
        return
    previous = getter()
    setter(sms)
    try:
        yield
    finally:
        setter(previous)


def carveout_supported() -> bool:
    return hasattr(torch._C, "_set_sm_carveout_experimental") and hasattr(
        torch._C, "_get_sm_carveout_experimental"
    )


def linear_reduce_scatter(
    x: torch.Tensor, weight: torch.Tensor, group, stream, carveout: Optional[int] = None
) -> torch.Tensor:
    """This rank's rows of ``x @ weight.T`` summed over ``group``, in row halves.

    ``x`` holds every row, ``[world * R, K]``; returns ``[R, N]``, the
    reduce-scatter of ``F.linear(x, weight)``. The reduce-scatter of each half
    runs on ``stream`` while the next half multiplies.
    """
    world = group.world_size
    rows = x.shape[0] // world
    step = rows // _CHUNKS
    blocks = x.unflatten(0, (world, rows))
    weight_t = weight.t().expand(world, -1, -1)
    out = x.new_empty((rows, weight.shape[0]))
    main = torch.cuda.current_stream()
    partials = []
    sms = _carveout["reduce_scatter"] if carveout is None else carveout
    for c in range(_CHUNKS):
        half = slice(c * step, (c + 1) * step)
        # Block r of this product holds rank r's rows of the half. The first half
        # runs alone; only the second shares the GPU with a collective.
        with _sm_carveout(sms if c > 0 else 0):
            partials.append(torch.bmm(blocks[:, half], weight_t))
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            group.reduce_scatter_tensor(out[half], partials[-1].flatten(0, 1))
    # The partials stay referenced until main has waited for their collectives.
    main.wait_stream(stream)
    return out


def gather_linear(
    x: torch.Tensor, weight: torch.Tensor, group, stream, carveout: Optional[int] = None
) -> torch.Tensor:
    """``F.linear`` of the rows of ``x`` gathered over ``group``, in row halves.

    ``x`` holds this rank's ``R`` rows; returns ``[world * R, N]`` in rank order.
    The gather of the next half runs on ``stream`` while this half multiplies.
    """
    world = group.world_size
    x = x.contiguous()
    rows = x.shape[0]
    step = rows // _CHUNKS
    gathered = x.new_empty((_CHUNKS, world * step, x.shape[1]))
    out = x.new_empty((world, rows, weight.shape[0]))
    weight_t = weight.t().expand(world, -1, -1)
    main = torch.cuda.current_stream()
    sms = _carveout["all_gather"] if carveout is None else carveout

    def start_gather(c: int) -> None:
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            group.all_gather_into_tensor(gathered[c], x[c * step : (c + 1) * step])

    start_gather(0)
    for c in range(_CHUNKS):
        main.wait_stream(stream)
        if c + 1 < _CHUNKS:
            start_gather(c + 1)
        # Rows of half c of every rank, written in place into each rank's block.
        # Only the halves that run beside the next gather leave SMs free.
        with _sm_carveout(sms if c + 1 < _CHUNKS else 0):
            torch.bmm(
                gathered[c].unflatten(0, (world, step)),
                weight_t,
                out=out[:, c * step : (c + 1) * step],
            )
    return out.flatten(0, 1)


def _plain_linear_reduce_scatter(x, linear, group) -> torch.Tensor:
    output, _ = linear(x, skip_all_reduce=True)
    reduced = output.new_empty((output.shape[0] // group.world_size, output.shape[1]))
    group.reduce_scatter_tensor(reduced, output)
    return reduced


def _plain_gather_linear(x, linear, group) -> torch.Tensor:
    gathered = x.new_empty((group.world_size * x.shape[0], x.shape[1]))
    group.all_gather_into_tensor(gathered, x)
    output, _ = linear(gathered)
    return output


def _plain_bf16_linear(linear) -> bool:
    """Whether ``linear`` computes exactly ``F.linear(x, linear.weight)``."""
    from sglang.srt.layers.quantization.unquant import (
        UnquantizedLinearMethod,
        get_bf16_gemm_backend,
    )

    weight = getattr(linear, "weight", None)
    backend = get_bf16_gemm_backend()
    return (
        type(getattr(linear, "quant_method", None)) is UnquantizedLinearMethod
        and not (backend.is_cutedsl() or backend.is_gemv())
        and getattr(linear, "bias", None) is None
        and isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and weight.is_contiguous()
    )


def same_projection(linear, reference) -> bool:
    """Whether ``linear`` is built like ``reference``: class, method and weight.

    ``calibrate`` checks and times one layer's projections, while the split runs
    on every layer's, so each must be interchangeable with those.
    """
    weight = getattr(linear, "weight", None)
    reference_weight = getattr(reference, "weight", None)
    return (
        type(linear) is type(reference)
        and type(getattr(linear, "quant_method", None))
        is type(getattr(reference, "quant_method", None))
        and getattr(linear, "bias", None) is None
        and isinstance(weight, torch.Tensor)
        and isinstance(reference_weight, torch.Tensor)
        and weight.shape == reference_weight.shape
        and weight.dtype == reference_weight.dtype
        and weight.device == reference_weight.device
        and weight.is_contiguous()
    )


def _unsupported(o_proj, qkv_proj, group) -> Optional[str]:
    reason = _unsupported_comm(group)
    if reason is None and not (
        _plain_bf16_linear(o_proj) and _plain_bf16_linear(qkv_proj)
    ):
        reason = "attention projections are not plain BF16 linears"
    return reason


def _unsupported_comm(group) -> Optional[str]:
    from sglang.srt.environ import envs
    from sglang.srt.utils.common import is_cuda

    if not is_cuda():
        return "not a CUDA device"
    if group.world_size == 1 or group.pynccl_comm is None:
        return "no PyNccl communicator"
    if group.is_symmetric_memory_enabled():
        return "symmetric memory enabled"
    if envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        return "deterministic inference"
    return None


def _any_rank(flag: bool, group) -> bool:
    """Whether ``flag`` holds on any rank, agreed over the CPU group."""
    value = torch.tensor([1.0 if flag else 0.0], dtype=torch.float64, device="cpu")
    dist.all_reduce(value, op=dist.ReduceOp.MAX, group=group.cpu_group)
    return bool(value.item())


def _replay_ms(graphs, stream) -> List[float]:
    """Median time per replay of each graph, alternating between them."""
    times = [[] for _ in graphs]
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        for _ in range(_TIMING_ROUNDS):
            for graph, samples in zip(graphs, times):
                start.record()
                for _ in range(_TIMING_REPLAYS):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) / _TIMING_REPLAYS)
    return [sorted(samples)[len(samples) // 2] for samples in times]


def _measure(kind, num_tokens, o_proj, qkv_proj, group, comm, side, carve=0):
    """Compare and time one split against the plain path; all ranks together.

    Returns (plain ms, split ms, carveout split ms or None, accurate,
    description), or None on every rank
    when any rank failed. An agreement over the CPU group follows each step that
    can fail locally, so a failure on one rank never leaves the others waiting
    in a collective.
    """
    linear = o_proj if kind == "reduce_scatter" else qkv_proj
    # The reduce-scatter input holds every row, the all-gather input this rank's.
    rows = num_tokens if kind == "reduce_scatter" else num_tokens // group.world_size
    failed = False
    try:
        # On ``side``, like everything that reads it below.
        with torch.cuda.stream(side):
            generator = torch.Generator(device=linear.weight.device)
            generator.manual_seed(num_tokens + group.rank_in_group)
            x = torch.randn(
                (rows, linear.weight.shape[1]),
                generator=generator,
                dtype=torch.float32,
                device=linear.weight.device,
            ).to(torch.bfloat16)
    except Exception:
        logger.warning("SP collective overlap: setup failed.", exc_info=True)
        failed = True
    if _any_rank(failed, group):
        return None

    if kind == "reduce_scatter":
        paths = [
            lambda: _plain_linear_reduce_scatter(x, linear, group),
            lambda: linear_reduce_scatter(x, linear.weight, group, comm, 0),
        ]
        if carve:
            paths.append(
                lambda: linear_reduce_scatter(x, linear.weight, group, comm, carve)
            )
    else:
        paths = [
            lambda: _plain_gather_linear(x, linear, group),
            lambda: gather_linear(x, linear.weight, group, comm, 0),
        ]
        if carve:
            paths.append(lambda: gather_linear(x, linear.weight, group, comm, carve))
    graphs = []
    accurate, description = False, ""
    try:
        with torch.cuda.stream(side):
            reference = paths[0]()
            results = [path() for path in paths[1:]]
        side.synchronize()
        accurate, notes = True, []
        for result in results:
            delta = result.float() - reference.float()
            diff = delta.abs().max().item()
            scale = reference.float().abs().max().item()
            rel = (delta.norm() / reference.float().norm().clamp_min(1e-30)).item()
            accurate &= diff <= _MAX_ABS_DIFF * scale and rel <= _MAX_REL_DIFF
            notes.append(f"exact={torch.equal(result, reference)} max|d|={diff:.3g} of {scale:.3g}")
            del delta
        description = " / ".join(notes)
        del reference, results
        for path in paths:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph, stream=side, capture_error_mode="thread_local"
            ):
                path()
            graphs.append(graph)
    except Exception:
        logger.warning("SP collective overlap: check failed.", exc_info=True)
        failed = True
    if _any_rank(failed, group):
        return None
    times = None
    try:
        times = _replay_ms(graphs, side)
    except Exception:
        logger.warning("SP collective overlap: timing failed.", exc_info=True)
        failed = True
    if _any_rank(failed, group):
        return None
    return times[0], times[1], (times[2] if len(times) > 2 else None), accurate, description


def _decide(measured) -> dict:
    """Smallest calibrated token count from which each split won at every larger one.

    ``measured[kind]`` maps token counts to (max over ranks of split / plain time,
    accurate on every rank). A split that was inaccurate anywhere never runs.
    """
    decision = {}
    for kind in _KINDS:
        results = measured.get(kind, {})
        min_tokens = 0
        if len(results) == len(_CALIBRATION_TOKENS) and all(
            ok for _, ok in results.values()
        ):
            for num_tokens in sorted(results, reverse=True):
                if results[num_tokens][0] > _MAX_TIME_RATIO:
                    break
                min_tokens = num_tokens
        decision[kind] = min_tokens
    return decision


def _decide_one(results) -> int:
    """``_decide`` for one series {tokens: (max ratio, accurate)}."""
    return _decide({_KINDS[0]: results})[_KINDS[0]]


def _decide_carveout(split, carved) -> Tuple[dict, dict]:
    """Per kind: (min tokens, SMs left free), the carveout only when it wins.

    ``split`` and ``carved`` map kinds to {tokens: (max ratio, accurate)}. The
    carveout is taken when it enables the split from no later a token count and
    its worst-rank time is lower on the sum over the enabled token counts.
    """
    plain_min, carve_min = _decide(split), _decide(carved)
    min_tokens, sms = {}, {}
    for kind in _KINDS:
        chosen, free = plain_min[kind], 0
        start = carve_min[kind]
        if start and (not chosen or start <= chosen):
            enabled = [t for t in _CALIBRATION_TOKENS if t >= start]
            if sum(carved[kind][t][0] for t in enabled) < sum(
                split[kind][t][0] for t in enabled
            ):
                chosen, free = start, _CARVEOUT_SMS
        min_tokens[kind], sms[kind] = chosen, free
    return min_tokens, sms


def _note(line: str) -> None:
    logger.info(line)
    _report.append(line)


@torch.no_grad()
def calibrate(o_proj, qkv_proj, group) -> None:
    """Measure the split collectives at load and enable those that pay.

    Must be called by every rank of ``group`` together, before any CUDA graph is
    captured. Leaves splitting disabled on any failure; the decision is the same
    on every rank.
    """
    global _calibrated, _stream
    if _calibrated:
        return
    _calibrated = True
    try:
        reason = _unsupported(o_proj, qkv_proj, group)
    except Exception as e:
        reason = f"{type(e).__name__}: {str(e)[:200]}"
    if _any_rank(reason is not None, group):
        _note(f"SP collective overlap off: {reason or 'unsupported on another rank'}.")
        return
    lines = {kind: [] for kind in _KINDS}
    measured = {kind: {} for kind in _KINDS}
    carved = {kind: {} for kind in _KINDS}
    carve = _CARVEOUT_SMS if carveout_supported() else 0
    ratios = []
    try:
        comm = torch.cuda.Stream(priority=-1)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with group.pynccl_comm.change_state(enable=True):
            for num_tokens in _CALIBRATION_TOKENS:
                for kind in _KINDS:
                    # None means every rank failed here, so all stop together.
                    result = _measure(
                        kind, num_tokens, o_proj, qkv_proj, group, comm, side, carve
                    )
                    if result is None:
                        raise RuntimeError(f"{kind} at {num_tokens} tokens failed")
                    plain_ms, split_ms, carve_ms, accurate, description = result
                    # Without a carveout path the ratio 9 never enables it.
                    carve_ratio = carve_ms / plain_ms if carve_ms else 9.0
                    ratios.append(
                        [split_ms / plain_ms, carve_ratio, 0.0 if accurate else 1.0]
                    )
                    carve_text = f"/{carve_ms:.3f}" if carve_ms else ""
                    lines[kind].append(
                        f"{num_tokens}: {plain_ms:.3f}/{split_ms:.3f}{carve_text}"
                        f" {description}"
                    )
        # One decision on every rank: the worst ratio and accuracy over the ranks.
        worst = torch.tensor(ratios, dtype=torch.float64, device="cpu")
        dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=group.cpu_group)
        cases = [(k, t) for t in _CALIBRATION_TOKENS for k in _KINDS]
        for (kind, num_tokens), (ratio, carve_ratio, bad) in zip(
            cases, worst.tolist()
        ):
            measured[kind][num_tokens] = (ratio, bad == 0.0)
            carved[kind][num_tokens] = (carve_ratio, bad == 0.0)
    except Exception as e:
        logger.warning("SP collective overlap disabled.", exc_info=True)
        _note(f"SP collective overlap off: {type(e).__name__}: {str(e)[:200]}")
        torch.cuda.empty_cache()
        return
    min_tokens, sms = _decide_carveout(measured, carved)
    _min_tokens.update(min_tokens)
    _carveout.update(sms)
    if any(_min_tokens.values()):
        _stream = comm
    names = {"reduce_scatter": "o_proj reduce-scatter", "all_gather": "QKV all-gather"}
    _note(
        "SP collective overlap: "
        + ", ".join(
            f"{names[kind]} split from T={_min_tokens[kind]}"
            + (f" with {_carveout[kind]} SMs free" if _carveout[kind] else "")
            if _min_tokens[kind]
            else f"{names[kind]} not split"
            for kind in _KINDS
        )
        + "."
    )
    for kind in _KINDS:
        worst_ratios = " ".join(
            f"{t}:{measured[kind][t][0]:.3f}"
            + (f"/{carved[kind][t][0]:.3f}" if carve else "")
            for t in sorted(measured[kind])
        )
        _note(
            f"SP {names[kind]} at load, plain/split ms on rank {group.rank_in_group}: "
            + "; ".join(lines[kind])
            + f"; split/plain max over ranks {worst_ratios}"
        )
    torch.cuda.empty_cache()


def report() -> List[str]:
    """Lines describing the split collectives measured and chosen at load."""
    return list(_report)


def _compare(reference: torch.Tensor, result: torch.Tensor) -> Tuple[bool, str]:
    delta = result.float() - reference.float()
    diff = delta.abs().max().item()
    scale = reference.float().abs().max().item()
    rel = (delta.norm() / reference.float().norm().clamp_min(1e-30)).item()
    accurate = diff <= _MAX_ABS_DIFF * scale and rel <= _MAX_REL_DIFF
    exact = torch.equal(result, reference)
    return accurate, f"exact={exact} max|d|={diff:.3g} of {scale:.3g}"


def _measure_experts(run, num_tokens, hidden_size, dtype, group, comm, side):
    """Compare and time one MoE layer in halves against the plain path.

    Returns (plain ms, halves ms, accurate, description), or None on every rank
    when any rank failed; the same agreement as ``_measure``.
    """
    rows = num_tokens // group.world_size
    failed, graphs = False, []
    accurate, description = False, ""
    try:
        gen = torch.Generator(device="cuda")
        gen.manual_seed(4099 + group.rank_in_group)
        x = torch.randn(
            (rows, hidden_size), device="cuda", dtype=torch.float32, generator=gen
        ).to(dtype)
        paths = (lambda: run(x, None), lambda: run(x, comm))
        with torch.cuda.stream(side):
            reference, result = paths[0](), paths[1]()
        side.synchronize()
        accurate, description = _compare(reference, result)
        del reference, result
        for path in paths:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph, stream=side, capture_error_mode="thread_local"
            ):
                path()
            graphs.append(graph)
    except Exception:
        logger.warning("SP expert halves: check failed.", exc_info=True)
        failed = True
    if _any_rank(failed, group):
        return None
    times = None
    try:
        times = _replay_ms(graphs, side)
    except Exception:
        logger.warning("SP expert halves: timing failed.", exc_info=True)
        failed = True
    if _any_rank(failed, group):
        return None
    return times[0], times[1], accurate, description


@torch.no_grad()
def calibrate_experts(run, hidden_size: int, dtype, group) -> None:
    """Measure the expert region in row halves at load; enable it where it pays.

    ``run(x, stream)`` runs one MoE layer's token-sharded forward of this rank's
    rows ``x`` (``world * rows`` tokens): plain when ``stream`` is None, else in
    halves with the collectives of the other half on ``stream``. Called by every
    rank of ``group`` together, after ``calibrate`` and before any CUDA graph is
    captured; off on any failure, the same decision on every rank.
    """
    global _experts_calibrated, _experts_min_tokens, _stream
    if _experts_calibrated:
        return
    _experts_calibrated = True
    try:
        reason = _unsupported_comm(group)
    except Exception as e:
        reason = f"{type(e).__name__}: {str(e)[:200]}"
    if _any_rank(reason is not None, group):
        _note(f"SP expert halves off: {reason or 'unsupported on another rank'}.")
        return
    lines, ratios = [], []
    try:
        comm = _stream if _stream is not None else torch.cuda.Stream(priority=-1)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with group.pynccl_comm.change_state(enable=True):
            for num_tokens in _CALIBRATION_TOKENS:
                result = _measure_experts(
                    run, num_tokens, hidden_size, dtype, group, comm, side
                )
                if result is None:
                    raise RuntimeError(f"expert halves at {num_tokens} tokens failed")
                plain_ms, split_ms, accurate, description = result
                ratios.append([split_ms / plain_ms, 0.0 if accurate else 1.0])
                lines.append(f"{num_tokens}: {plain_ms:.3f}/{split_ms:.3f} {description}")
        worst = torch.tensor(ratios, dtype=torch.float64, device="cpu")
        dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=group.cpu_group)
        measured = {
            t: (ratio, bad == 0.0)
            for t, (ratio, bad) in zip(_CALIBRATION_TOKENS, worst.tolist())
        }
    except Exception as e:
        logger.warning("SP expert halves disabled.", exc_info=True)
        _note(f"SP expert halves off: {type(e).__name__}: {str(e)[:200]}")
        torch.cuda.empty_cache()
        return
    _experts_min_tokens = _decide_one(measured)
    if _experts_min_tokens:
        _stream = comm
    worst_ratios = " ".join(f"{t}:{measured[t][0]:.3f}" for t in sorted(measured))
    _note(
        "SP expert halves: "
        + (f"from T={_experts_min_tokens}" if _experts_min_tokens else "off")
        + f"; plain/halves ms on rank {group.rank_in_group}: "
        + "; ".join(lines)
        + f"; halves/plain max over ranks {worst_ratios}"
    )
    torch.cuda.empty_cache()

