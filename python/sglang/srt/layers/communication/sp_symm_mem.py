# Modified by EdDiboi, 2026-11-13: new file. Startup choice of Torch symm-mem ops for
# Muse Spark's LayerNorm SP qkv_proj/o_proj on Hopper, from 1024 rows per TP rank.
"""Startup choice of Torch symmetric-memory collectives for LayerNorm SP on Hopper.

Under LayerNorm SP, qkv_proj all-gathers its input rows before its GEMM and o_proj
reduce-scatters its output rows after its GEMM, each as an NCCL collective in series
with the GEMM. Torch's fused ops (``torch.ops.symm_mem.fused_all_gather_matmul`` and
``fused_matmul_reduce_scatter``) run the GEMM one rank's chunk of rows at a time while
copy engines move the other chunks through a symmetric workspace. Every output row is
the same GEMM, up to tiling; the reduce-scatter sums the bf16 partials in fp32 and
rounds once.

Before CUDA graph capture, every TP rank runs both projections of the first layer on
random rows at a few of the SP prefill CUDA-graph sizes: NCCL+GEMM eagerly, the fused
op eagerly and as CUDA graph replays. A projection takes the fused op (``SYMM_MEM``)
from the smallest timed size at which, on every rank, it matched NCCL+GEMM and was at
least MIN_SPEEDUP times faster, there and at every larger timed size. Otherwise, and on
any error, it keeps NCCL. Sizes with fewer than MIN_CHUNK_ROWS rows per TP rank are
never timed and always keep NCCL.
"""

from __future__ import annotations

import logging
import statistics
import time
from contextlib import nullcontext
from typing import Callable, FrozenSet, List, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.runtime_context import get_exec, get_flags, get_parallel

logger = logging.getLogger(__name__)

# Arbitrary margin over timing noise.
MIN_SPEEDUP = 1.05
# Fewest SP rows per TP rank for the fused ops, which run a GEMM per rank's chunk;
# each chunk keeps enough rows that cuBLAS has no reason to split K into bf16 partials.
MIN_CHUNK_ROWS = 1024
# Sizes timed besides the smallest and largest SP graph sizes; arbitrary.
TIMING_ROWS = (12288,)
WARMUP_RUNS = 3
TIMED_RUNS = 10
# Per-row relative L2 distance allowed from the reference. 2^-8 is one bf16 unit
# roundoff: far above isolated last-bit differences, far below a misplaced row.
ROW_TOLERANCE = 2.0**-8
# o_proj output columns judged against an fp32 reduce-scatter; bounds its memory.
REFERENCE_COLUMNS = 1024
# Arbitrary; the check takes seconds, so this only turns a device hang into an error.
TIMEOUT_S = 120.0
_NOTE_PREFIX = "SP qkv/o_proj via Torch symm-mem"
_DISABLE_HINT = "set SGLANG_ENABLE_MUSE_SPARK_SP_SYMM_MEM=0 to skip it"

_decided = False
# The decision line ("" before it is made, and with the switch off), for startup_note().
_note = ""


class SymmMemCheckHang(RuntimeError):
    pass


class _NumericsFailed(RuntimeError):
    pass


class _OpResult(msgspec.Struct, kw_only=True):
    name: str
    # SP graph sizes that take the fused op; empty keeps NCCL.
    rows: FrozenSet[int]
    # (rows, fused ms, NCCL+GEMM ms) per timed size, each the maximum over TP ranks.
    timings: List[Tuple[int, float, float]]
    # This rank's numerics at the largest and smallest timed sizes, or why the op
    # stays on NCCL.
    numerics: str = ""
    reason: str = ""


def startup_note() -> str:
    """The decision line; weight loading can scroll out of a capped server log."""
    return _note


@torch.no_grad()
def choose_attention_collectives(
    *, qkv_projs: Sequence[torch.nn.Module], o_projs: Sequence[torch.nn.Module]
) -> None:
    """Mark qkv_proj and o_proj SYMM_MEM at the SP graph sizes where the startup check
    chose the fused ops; they keep "nccl" at other sizes and after a failed check.

    Every TP rank calls it once, after loading the weights and before CUDA graph
    capture. A device hang raises, since the CUDA context is then lost.
    """
    global _decided, _note
    if _decided or not envs.SGLANG_ENABLE_MUSE_SPARK_SP_SYMM_MEM.get():
        return
    _decided = True
    if not _is_hopper(qkv_projs[0].weight.device):
        return
    graph_rows = _sp_graph_rows()
    reason = _skip_reason(qkv_projs=qkv_projs, o_projs=o_projs, graph_rows=graph_rows)
    if reason:
        _note = "%s: off (%s)" % (_NOTE_PREFIX, reason)
        logger.info("%s", _note)
        return
    started = time.perf_counter()
    results = _decide(qkv_proj=qkv_projs[0], o_proj=o_projs[0], graph_rows=graph_rows)
    for linears, result in zip((qkv_projs, o_projs), results):
        collective = layernorm_sp.SYMM_MEM if result.rows else "nccl"
        for linear in linears:
            _route(linear=linear, collective=collective, rows=result.rows)
    _note = _decision_line(results=results, seconds=time.perf_counter() - started)
    (logger.info if any(result.rows for result in results) else logger.warning)(
        "%s", _note
    )


def _is_hopper(device: torch.device) -> bool:
    # Blackwell keeps its CUTLASS collectives, other GPUs plain NCCL.
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


def _sp_graph_rows() -> List[int]:
    """Breakable prefill CUDA-graph sizes that run SP with at least MIN_CHUNK_ROWS
    rows per TP rank, ascending; else none."""
    from sglang.srt.model_executor.cuda_graph_config import Backend

    prefill = get_exec().graph.cuda_graph_config.prefill
    if prefill.backend != Backend.BREAKABLE:
        return []
    tp_size = get_parallel().tp_group.world_size
    min_rows = MIN_CHUNK_ROWS * tp_size
    # SP runs above flags.sp.min_tokens (runs_sp); these sizes need no entry padding.
    min_tokens = get_flags().sp.min_tokens
    return sorted(
        {
            rows
            for rows in prefill.bs or ()
            if rows >= min_rows and rows > min_tokens and rows % tp_size == 0
        }
    )


def _skip_reason(
    *,
    qkv_projs: Sequence[torch.nn.Module],
    o_projs: Sequence[torch.nn.Module],
    graph_rows: List[int],
) -> str:
    """Why the check cannot run ("" if it can); the same on every TP rank."""
    if envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        return "deterministic inference keeps its reduce-scatter"
    if not graph_rows:
        min_rows = MIN_CHUNK_ROWS * get_parallel().tp_group.world_size
        return "no breakable prefill CUDA graph runs SP on %d rows or more" % min_rows
    linears = [*qkv_projs, *o_projs]
    if not all(layernorm_sp.symm_mem_fused_eligible(linear) for linear in linears):
        return "no Torch symm-mem ops, or not unquantized bias-free bf16 projections"
    if any(linear._sp_collective != "nccl" for linear in linears):
        return "projections not on NCCL"
    for group in (qkv_projs, o_projs):
        if len({(linear.weight.shape, linear.weight.dtype) for linear in group}) != 1:
            return "projections of different shapes"
    return ""


def _route(linear: torch.nn.Module, *, collective: str, rows: FrozenSet[int]) -> None:
    linear._sp_collective = collective
    # Read by layernorm_sp for SYMM_MEM only: the row counts that take the fused op.
    linear._sp_symm_mem_rows = rows


def _decide(
    *, qkv_proj: torch.nn.Module, o_proj: torch.nn.Module, graph_rows: List[int]
) -> List[_OpResult]:
    """Both projections' results, agreed over the TP group; marks are left on NCCL."""
    tp_group = get_parallel().tp_group
    device = qkv_proj.weight.device
    # Different rows on every rank, the same on every launch.
    generator = torch.Generator(device=device)
    generator.manual_seed(tp_group.rank_in_group)
    cases = [_AllGatherCase(linear=qkv_proj, tp_size=tp_group.world_size)]
    cases.append(_ReduceScatterCase(linear=o_proj))
    check = _Check(device=device)
    try:
        results = check.run(cases=cases, graph_rows=graph_rows, generator=generator)
    finally:
        for case in cases:
            case.release()
        layernorm_sp.set_sp_num_tokens(0)
    check.finish()
    return results


class _Captured:
    """The fused op captured at one size, and the reference that judges it."""

    def __init__(self, *, reference: object, graph: torch.cuda.CUDAGraph, out):
        self.reference = reference
        self.graph = graph
        self.out = out

    def release(self) -> None:
        self.reference = self.out = None
        self.graph.reset()


class _Check:
    """One rank's startup check.

    Every step that can run collectives ends in a TP agreement, so all ranks take the
    same steps. A failed step keeps NCCL; a device hang on any rank stops the device
    work on every rank, which then raise.
    """

    def __init__(self, *, device: torch.device):
        self.device = device
        self.tp_group = get_parallel().tp_group
        self.fatal: Optional[BaseException] = None
        # Some rank hung: no rank runs device work any more.
        self.lost = False
        # This rank's error in the current step, for the note.
        self.failure = ""

    def run(
        self, *, cases: list, graph_rows: List[int], generator: torch.Generator
    ) -> List[_OpResult]:
        def prepare() -> None:
            for case in cases:
                case.prepare(max_rows=graph_rows[-1], generator=generator)

        def reserve() -> None:
            _reserve_workspace(cases=cases, tp_size=self.tp_group.world_size)

        # The inputs are agreed first, as the workspace rendezvous is a collective: a
        # host store exchange that wait() does not bound. If one rank fails before or
        # inside it, the others wait in the store until its timeout (minutes).
        ok = self.agree(self.attempt(what="setup", fn=prepare)[0])
        if ok:
            ok = self.agree(self.attempt(what="setup", fn=reserve)[0])
        if not ok:
            reason = self.failure_text("setup")
            return [
                _OpResult(name=case.name, rows=frozenset(), timings=[], reason=reason)
                for case in cases
            ]
        return [self.run_case(case=case, graph_rows=graph_rows) for case in cases]

    def run_case(self, case, *, graph_rows: List[int]) -> _OpResult:
        timings: List[Tuple[int, float, float]] = []
        texts: List[str] = []
        for rows in _timed_rows(graph_rows):
            timing, text = self.time_size(case=case, rows=rows)
            if timing is None:
                return _OpResult(
                    name=case.name, rows=frozenset(), timings=timings, reason=text
                )
            timings.append(timing)
            texts.append(text)
        fused_rows = _fused_rows(timings=timings, graph_rows=graph_rows)
        reason = ""
        if not fused_rows:
            reason = "not %.2fx faster at %d rows" % (MIN_SPEEDUP, timings[0][0])
        # Timed largest first. At the smallest size each GEMM chunk has the fewest
        # rows, so its cuBLAS kernel may still differ from NCCL+GEMM's.
        numerics = texts[0] if len(texts) == 1 else "%s; %s" % (texts[0], texts[-1])
        return _OpResult(
            name=case.name,
            rows=fused_rows,
            timings=timings,
            numerics=numerics,
            reason=reason,
        )

    def time_size(self, case, *, rows: int) -> Tuple[Optional[tuple], str]:
        """Check, then time, the fused op at one size: ((rows, fused ms, NCCL+GEMM ms),
        numerics), or (None, why not) unless it passed on every rank."""
        what = "%s at %d rows" % (case.name, rows)
        ok, captured = self.attempt(
            what=what, fn=lambda: self.eager_and_capture(case=case, rows=rows)
        )
        measured = None
        try:
            if not self.agree(ok):
                return None, self.failure_text(what)
            ok, measured = self.attempt(
                what=what,
                fn=lambda: self.replay_and_time(
                    case=case, rows=rows, captured=captured
                ),
            )
        finally:
            if captured is not None and not (self.lost or self.fatal):
                captured.release()
        if not self.agree(ok):
            return None, self.failure_text(what)
        numerics, fused_ms, nccl_ms = measured
        fused_ms, nccl_ms = self.reduce(
            values=[fused_ms, nccl_ms], op=torch.distributed.ReduceOp.MAX
        )
        return (rows, fused_ms, nccl_ms), numerics

    def eager_and_capture(self, case, rows: int) -> _Captured:
        with self.nccl():
            reference = case.reference(rows)
        fused = case.run(rows=rows, collective=layernorm_sp.SYMM_MEM)
        self.wait("%s eager at %d rows" % (case.name, rows))
        case.judge(out=fused, reference=reference, rows=rows)
        del fused
        graph = torch.cuda.CUDAGraph()
        # Thread-local: other threads (the NCCL watchdog) may call CUDA meanwhile.
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            out = case.run(rows=rows, collective=layernorm_sp.SYMM_MEM)
        return _Captured(reference=reference, graph=graph, out=out)

    def replay_and_time(
        self, case, rows: int, captured: _Captured
    ) -> Tuple[str, float, float]:
        # The fused op as prefill CUDA graphs run it; NCCL+GEMM eagerly, whose two
        # kernels leave no launch gaps once queued.
        fused_ms = self.median_ms(run=captured.graph.replay, what="fused replays")
        with self.nccl():
            nccl_ms = self.median_ms(
                run=lambda: case.run(rows=rows, collective="nccl"),
                what="NCCL+GEMM runs",
            )
        # Judged after the step's last collective, so a failure on one rank leaves
        # no other rank waiting in one.
        numerics = case.judge(out=captured.out, reference=captured.reference, rows=rows)
        return numerics, fused_ms, nccl_ms

    def attempt(self, what: str, fn: Callable[[], object]) -> Tuple[bool, object]:
        """(True, fn()) once its device work has finished; (False, None) after an
        error or a hang on this rank, or once any rank hung."""
        self.failure = ""
        if self.lost or self.fatal is not None:
            return False, None
        try:
            value = fn()
            self.wait(what)
            return True, value
        except SymmMemCheckHang as hang:
            self.fatal = hang
        except _NumericsFailed as failed:
            self.failure = "numerics %s" % failed
        except Exception as exc:  # noqa: BLE001 -- agreed below: NCCL on every rank
            self.failure = "%s: %r" % (what, exc)
        return False, None

    def agree(self, ok: bool) -> bool:
        """Whether the step succeeded on every rank; notes whether any rank hung."""
        all_ok, none_hung = self.reduce(
            values=[float(ok), float(self.fatal is None)],
            op=torch.distributed.ReduceOp.MIN,
        )
        self.lost = self.lost or none_hung < 1.0
        return all_ok == 1.0 and not self.lost

    def reduce(self, values: List[float], *, op) -> List[float]:
        tensor = torch.tensor(values, dtype=torch.float64)
        torch.distributed.all_reduce(tensor, op=op, group=self.tp_group.cpu_group)
        return tensor.tolist()

    def failure_text(self, what: str) -> str:
        return self.failure or "%s failed on another TP rank" % what

    def nccl(self):
        """Runs the check's NCCL collectives through pynccl, the communicator prefill
        CUDA graphs use, rather than creating the TP group's Torch NCCL communicator."""
        comm = self.tp_group.pynccl_comm
        return nullcontext() if comm is None else comm.change_state(enable=True)

    def wait(self, what: str) -> None:
        # Polls instead of synchronizing, so a hang ends startup with an error.
        done = torch.cuda.Event()
        done.record()
        deadline = time.monotonic() + TIMEOUT_S
        while not done.query():
            if time.monotonic() > deadline:
                raise SymmMemCheckHang(
                    "LayerNorm SP symm-mem check: %s did not finish in %.0f s; %s"
                    % (what, TIMEOUT_S, _DISABLE_HINT)
                )
            time.sleep(0.001)

    def median_ms(self, run: Callable[[], object], *, what: str) -> float:
        for _ in range(WARMUP_RUNS):
            run()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(TIMED_RUNS)
        ]
        # Queued without a host sync, so no launch gap lands inside an interval.
        for start, end in events:
            start.record()
            run()
            end.record()
        self.wait(what)
        return statistics.median(start.elapsed_time(end) for start, end in events)

    def finish(self) -> None:
        """Raise a hang, or free the check's memory before the KV cache is sized.

        Torch keeps the symmetric workspace, and a cuBLAS workspace for its side
        stream, even when both ops stay on NCCL: about 0.1 GB per GPU for Muse Spark.
        """
        if self.lost or self.fatal is not None:
            raise self.fatal or SymmMemCheckHang(
                "LayerNorm SP symm-mem check hung on another TP rank; " + _DISABLE_HINT
            )
        self.wait("the check")
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()


def _reserve_workspace(*, cases: list, tp_size: int) -> None:
    from torch.distributed._symmetric_memory import get_symm_mem_workspace

    # Sized for the largest SP graph size before any capture, which cannot grow it.
    get_symm_mem_workspace(
        layernorm_sp.torch_symm_mem_group_name(layernorm_sp.SYMM_MEM),
        min_size=max(case.workspace_bytes(tp_size=tp_size) for case in cases),
    )


class _AllGatherCase:
    """qkv_proj: all-gather the row shards, then the GEMM (Megatron g)."""

    name = "qkv_proj"

    def __init__(self, linear: torch.nn.Module, *, tp_size: int):
        self.linear = linear
        self.tp_size = tp_size
        self.shards: Optional[torch.Tensor] = None

    def prepare(self, *, max_rows: int, generator: torch.Generator) -> None:
        weight = self.linear.weight
        self.shards = torch.randn(
            (max_rows // self.tp_size, weight.shape[1]),
            generator=generator,
            device=weight.device,
            dtype=weight.dtype,
        )

    def workspace_bytes(self, *, tp_size: int) -> int:
        # Torch's pipelined all-gather stages this rank's shard there.
        return self.shards.numel() * self.shards.element_size()

    def run(self, rows: int, *, collective: str) -> torch.Tensor:
        _route(linear=self.linear, collective=collective, rows=frozenset((rows,)))
        layernorm_sp.set_sp_num_tokens(rows)
        return layernorm_sp.column_parallel_g_matmul(
            linear=self.linear,
            input_parallel=self.shards[: rows // self.tp_size],
            bias=None,
        )

    def reference(self, rows: int) -> torch.Tensor:
        return self.run(rows=rows, collective="nccl")

    def judge(self, out: torch.Tensor, reference: torch.Tensor, *, rows: int) -> str:
        """Equal to NCCL+GEMM up to GEMM tiling: both round the same fp32-accumulated
        products to bf16, so rows differ in isolated last bits at most."""
        worst = _row_errors(out=out, reference=reference).max().item()
        equal = (out == reference).float().mean().item()
        text = "%s at %d rows: worst row %.1e from NCCL+GEMM (bound %.1e), " % (
            self.name,
            rows,
            worst,
            ROW_TOLERANCE,
        ) + "%.2f%% bitwise equal" % (100.0 * equal)
        if not worst <= ROW_TOLERANCE:
            raise _NumericsFailed(text)
        return text

    def release(self) -> None:
        _route(linear=self.linear, collective="nccl", rows=frozenset())
        self.shards = None


class _ReduceScatterCase:
    """o_proj: the GEMM, then a reduce-scatter of its rows (Megatron g-bar)."""

    name = "o_proj"

    def __init__(self, linear: torch.nn.Module):
        self.linear = linear
        self.inputs: Optional[torch.Tensor] = None
        self.columns = min(REFERENCE_COLUMNS, linear.weight.shape[0])

    def prepare(self, *, max_rows: int, generator: torch.Generator) -> None:
        weight = self.linear.weight
        self.inputs = torch.randn(
            (max_rows, weight.shape[1]),
            generator=generator,
            device=weight.device,
            dtype=weight.dtype,
        )

    def workspace_bytes(self, *, tp_size: int) -> int:
        # Torch's pipelined reduce-scatter double-buffers one [rows / tp, N] chunk.
        chunk = self.inputs.shape[0] // tp_size * self.linear.weight.shape[0]
        return 2 * chunk * self.inputs.element_size()

    def run(self, rows: int, *, collective: str) -> torch.Tensor:
        _route(linear=self.linear, collective=collective, rows=frozenset((rows,)))
        return layernorm_sp.row_parallel_gbar_matmul(
            linear=self.linear, input_=self.inputs[:rows], bias=None
        )

    def reference(self, rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """NCCL+GEMM, and an fp32 reduce-scatter of the same bf16 partials."""
        nccl = self.run(rows=rows, collective="nccl")
        partials = self.linear.quant_method.apply(self.linear, self.inputs[:rows], None)
        exact = layernorm_sp.sp_reduce_scatter(partials[:, : self.columns].float())
        return nccl, exact

    def judge(
        self,
        out: torch.Tensor,
        reference: Tuple[torch.Tensor, torch.Tensor],
        *,
        rows: int,
    ) -> str:
        """No further from the fp32 sum than twice NCCL's own bf16 sum: the fused op
        changes only the summation order, and sums in fp32."""
        nccl, exact = reference
        out, nccl = out[:, : self.columns], nccl[:, : self.columns]
        worst = _row_errors(out=out, reference=exact).max().item()
        nccl_worst = _row_errors(out=nccl, reference=exact).max().item()
        bound = max(2.0 * nccl_worst, ROW_TOLERANCE)
        text = "%s at %d rows: worst row %.1e from an fp32 sum " % (
            self.name,
            rows,
            worst,
        ) + "(NCCL+GEMM %.1e, bound %.1e)" % (nccl_worst, bound)
        if not worst <= bound:
            raise _NumericsFailed(text)
        return text

    def release(self) -> None:
        _route(linear=self.linear, collective="nccl", rows=frozenset())
        self.inputs = None


def _row_errors(out: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Per-row relative L2 distance of ``out`` from ``reference``."""
    out, reference = out.float(), reference.float()
    return (out - reference).norm(dim=1) / reference.norm(dim=1).clamp_min(1e-30)


def _timed_rows(graph_rows: List[int]) -> List[int]:
    """The smallest and largest SP graph sizes and the TIMING_ROWS among them, largest
    first, so a failure at the largest skips the rest."""
    timed = {graph_rows[0], graph_rows[-1], *(set(TIMING_ROWS) & set(graph_rows))}
    return sorted(timed, reverse=True)


def _fused_rows(
    timings: List[Tuple[int, float, float]], *, graph_rows: List[int]
) -> FrozenSet[int]:
    """SP graph sizes from the smallest timed size at which the fused op is
    MIN_SPEEDUP times faster, there and at every larger timed size; none if it is
    not at the largest."""
    start = 0
    for rows, fused_ms, nccl_ms in sorted(timings, reverse=True):
        if nccl_ms < MIN_SPEEDUP * fused_ms:
            break
        start = rows
    return frozenset(rows for rows in graph_rows if start and rows >= start)


def _decision_line(results: List[_OpResult], *, seconds: float) -> str:
    choices = ", ".join(
        (
            "%s from %d rows (%d graph sizes)"
            % (result.name, min(result.rows), len(result.rows))
            if result.rows
            else "%s off: %s" % (result.name, result.reason)
        )
        for result in results
    )
    timings = "; ".join(
        "%s %s"
        % (
            result.name,
            ", ".join("M=%d %.3f vs %.3f ms" % timing for timing in result.timings),
        )
        for result in results
        if result.timings
    )
    numerics = "; ".join(result.numerics for result in results if result.numerics)
    return "%s: %s (%s); fused vs NCCL+GEMM, max over TP: %s; %s; check %.1f s" % (
        _NOTE_PREFIX,
        "on" if any(result.rows for result in results) else "off",
        choices,
        timings or "none",
        numerics or "no numerics",
        seconds,
    )
