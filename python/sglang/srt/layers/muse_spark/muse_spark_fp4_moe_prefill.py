# Modified by EdDiboi, 2026-11-05: new file. Startup decision for the SM90 wgmma prefill MoE
# engine (kernels/ops/moe/nvfp4_marlin_wgmma_moe.py) used by muse_spark_fp4_moe.py.
# Modified by EdDiboi, 2026-11-12: keep the decision line for a repeat at the first request.
# Modified by EdDiboi, 2026-11-13: pin the minimum token count at the crossover measured on H200.
"""Startup decision for the SM90 wgmma prefill MoE engine.

The engine runs Marlin's NVFP4 expert GEMMs at prefill sizes from the same repacked
weights. Before a layer uses it, the engine is compared with Marlin on the first eligible
layer's real weights, and both paths are timed as CUDA-graph replays. The result is one
minimum token count per process (0 = off), agreed over the TP group.
"""

from __future__ import annotations

import logging
import statistics
import time
from typing import TYPE_CHECKING, Callable, Optional

import torch

from sglang.srt.distributed import get_tp_group
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

logger = logging.getLogger(__name__)

# Smallest batch the engine may take (prefill chunks, and speculative verify batches that
# large).
MIN_TOKENS = 512
# The minimum token count on every launch; the timing then only turns the engine off if it
# loses at the largest load (None: use the check's measured minimum, which near the crossover
# can differ between launches). Measured on 8xH200 with TP 8 and EP 8 (32 local experts):
# Marlin is faster at 512 tokens, the engine from 1024 up. Keep it at least MIN_TOKENS.
PINNED_MIN_TOKENS: Optional[int] = 1024
# Token counts the check times, besides its largest load.
TIMING_TOKENS = (512, 1024, 2048, 4096)
# Arbitrary margin over timing noise.
MIN_SPEEDUP = 1.05
# Check loads, as align blocks per engine block size: past plan_kernel's 1024-block chunk,
# so its cross-chunk carries run (under EP the leading non-local blocks do too).
SELF_TEST_BLOCKS = 1100
# Arbitrary; the check takes well under a second, so this only turns a hang into an error.
SELF_TEST_TIMEOUT_S = 120.0

# Per-process decision: None = not made yet, 0 = off, else the agreed minimum token count.
_decision: Optional[int] = None
# The decision as logged ("" before it is made), for startup_note().
_decision_line = ""


class PrefillMoeHang(RuntimeError):
    pass


def startup_note() -> str:
    """This process's decision line; weight loading can scroll out of a capped server log."""
    return _decision_line


def min_tokens_for_layer(layer: MuseSpark1xFp4Experts) -> int:
    """The engine's minimum token count for a Marlin layer (0 = off).

    The first eligible layer of the process runs the check (before CUDA graph capture);
    later layers reuse its decision. A failed check or a build error leaves the engine off;
    a device fault or a hang in the check raises instead, since the CUDA context cannot be
    recovered (set SGLANG_ENABLE_MUSE_SPARK_PREFILL_WGMMA_MOE=0 to skip the engine).
    """
    global _decision, _decision_line
    if not envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_WGMMA_MOE.get():
        return 0
    device = layer.w13_weight.device
    try:
        from sglang.kernels.ops.moe import nvfp4_marlin_wgmma_moe as engine

        supported = engine.is_supported(
            device=device,
            dtype=layer.params_dtype,
            hidden_size=layer.hidden_size,
            intermediate_size=layer.intermediate_size_per_partition,
        )
    except Exception as exc:  # noqa: BLE001 -- the same on every rank
        logger.warning("Prefill wgmma MoE unavailable: %r; using Marlin.", exc)
        supported = False
    if not supported:
        _decision_line = (
            _decision_line
            or "Prefill wgmma MoE off: unsupported device or expert shape"
        )
        return 0
    if _decision is None:
        # Cached as off first, so an error in decide() never repeats the check (or its collective).
        _decision = 0
        _decision = decide(layer, device)
    return _decision


def wait_for_device(device: torch.device, what: str) -> None:
    # Polls instead of synchronizing, so a hung kernel ends init with an error.
    done = torch.cuda.Event()
    done.record(torch.cuda.current_stream(device))
    deadline = time.monotonic() + SELF_TEST_TIMEOUT_S
    while not done.query():
        if time.monotonic() > deadline:
            raise PrefillMoeHang(
                f"Prefill wgmma MoE self-test: {what} did not finish in "
                f"{SELF_TEST_TIMEOUT_S:.0f} s (device hang); set "
                "SGLANG_ENABLE_MUSE_SPARK_PREFILL_WGMMA_MOE=0 to skip the engine"
            )
        time.sleep(0.001)


@torch.no_grad()
def decide(layer: MuseSpark1xFp4Experts, device: torch.device) -> int:
    """This rank's startup check, then the minimum token count agreed over the TP group (0 = off)."""
    from sglang.kernels.ops.moe import nvfp4_marlin_wgmma_moe as engine

    global _decision_line
    local, summary = 0, ""
    # A hang or sticky fault is raised only after the collective below, so the other ranks
    # never wait in it for a rank that has already left.
    fatal: Optional[BaseException] = None
    try:
        t0 = time.perf_counter()
        engine.build_modules()
        build_s = time.perf_counter() - t0
        local, summary = self_test(layer)
        summary = f"{summary}; build {build_s:.1f} s"
    except PrefillMoeHang as hang:
        local, summary, fatal = 0, "device hang", hang
    except Exception as exc:  # noqa: BLE001 -- a failed check keeps stock Marlin
        local, summary = 0, f"setup failed: {exc!r}"
    if fatal is None:
        # Outside the except block, so its traceback no longer holds the check's tensors: give
        # their segments back before the later layers' repacks can split them.
        try:
            wait_for_device(device, "the self-test")
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        except PrefillMoeHang as hang:
            local, fatal = 0, hang
        except Exception as fault:  # noqa: BLE001 -- a sticky error, context lost
            local = 0
            fatal = RuntimeError(
                "Prefill wgmma MoE self-test faulted the CUDA context; set "
                "SGLANG_ENABLE_MUSE_SPARK_PREFILL_WGMMA_MOE=0 to skip the engine"
            )
            fatal.__cause__ = fault
    # Reached by every rank, also after a failed check, a hang or a fault, so it cannot hang.
    min_tokens = agree_on_min_tokens(local)
    if fatal is not None:
        raise fatal
    _decision_line = "Prefill wgmma MoE %s (this rank: %s; %s)" % (
        f"on for M >= {min_tokens}" if min_tokens else "off, using Marlin",
        f"M >= {local}" if local else "off",
        summary,
    )
    (logger.info if min_tokens else logger.warning)("%s", _decision_line)
    return min_tokens


def agree_on_min_tokens(min_tokens: int) -> int:
    """The largest of the ranks' minimum token counts over the TP group, 0 if any rank is off.

    The TP group all-reduces the MoE outputs, so ranks that took different paths would make
    every step wait for the slower one.
    """
    if not torch.distributed.is_initialized():
        return min_tokens
    group = get_tp_group()
    if group.world_size == 1:
        return min_tokens
    off = torch.iinfo(torch.int64).max
    value = torch.tensor([min_tokens if min_tokens > 0 else off], dtype=torch.int64)
    torch.distributed.all_reduce(
        value, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group
    )
    agreed = int(value.item())
    return 0 if agreed == off else agreed


def bf16_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    def ordered(x: torch.Tensor) -> torch.Tensor:
        bits = x.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return (ordered(a) - ordered(b)).abs()


def self_test_routing(
    layer: MuseSpark1xFp4Experts, num_tokens: int, gen: torch.Generator
) -> torch.Tensor:
    # Top-k over the global experts, so under EP about 1 - 1/ep of the slots are
    # non-local (as in serving); a few local experts get extra routes and span tiles.
    num_global, topk = layer.global_num_experts, layer.top_k
    scores = torch.rand((num_tokens, num_global), generator=gen)
    hot = layer.local_expert_offset if layer._expert_map is not None else 0
    scores[:, hot : hot + max(1, layer.num_local_experts // 8)] += 0.03
    return scores.argsort(dim=1, descending=True)[:, :topk].to(torch.int32)


def winning_suffix_start(wins: list[tuple[int, bool]]) -> int:
    """Smallest size from which every larger timed size also wins (sizes ascending); 0 if the largest loses."""
    start = 0
    for num_tokens, win in reversed(wins):
        if not win:
            break
        start = num_tokens
    return start


def min_tokens_from_timings(
    timings: list[tuple[int, float, float]], pinned: Optional[int]
) -> int:
    """This rank's minimum token count from (tokens, engine ms, Marlin ms), sizes ascending (0 = off)."""
    if not timings:
        return 0
    if pinned is not None:
        # A guard only: the pinned value unless the engine loses at the largest load.
        _, engine_ms, marlin_ms = timings[-1]
        return pinned if marlin_ms >= engine_ms else 0
    start = winning_suffix_start(
        [
            (m, marlin_ms >= MIN_SPEEDUP * engine_ms)
            for m, engine_ms, marlin_ms in timings
        ]
    )
    return max(start, MIN_TOKENS) if start else 0


@torch.no_grad()
def self_test(layer: MuseSpark1xFp4Experts) -> tuple[int, str]:
    """The engine vs Marlin B64 on this layer's weights; Marlin B16 vs B64 is the noise yardstick.

    One load per engine block size, sized to cross plan_kernel's 1024-block chunk. Numerics
    pass: finite outputs, rel-L2 <= max(2 x noise, 2e-3) and >= 99% of outputs within 2 BF16
    ulps for both. Then both production paths are timed as CUDA-graph replays. Returns this
    rank's minimum token count (0 = off) and a one-line summary.
    """
    from sglang.kernels.ops.moe import nvfp4_marlin_wgmma_moe as engine

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("cannot run the startup check during graph capture")
    device = layer.w13_weight.device
    gen = torch.Generator(device="cpu").manual_seed(0)
    topk = layer.top_k
    if topk > layer.global_num_experts:
        return 0, "top_k exceeds the expert count"
    results, loads = [], []
    for block_size in engine.SUPPORTED_BLOCK_SIZES:
        n = -(-SELF_TEST_BLOCKS * block_size // topk)
        x = torch.randn((n, layer.hidden_size), generator=gen)
        x = x.to(device=device, dtype=torch.bfloat16)
        ids = self_test_routing(layer, n, gen).to(device)
        weights = torch.ones((n, topk), dtype=torch.float32, device=device)
        loads.append((n, x, ids, weights))

        ref64, local_ids = layer._marlin_expert_outputs(
            x, weights, ids, block_size_m=64
        )
        local = local_ids.view(-1) >= 0
        ref64 = ref64.view(n * topk, -1)[local]
        ref16 = layer._marlin_expert_outputs(x, weights, ids, block_size_m=16)[0]
        noise = rel_l2(ref16.view(n * topk, -1)[local], ref64)
        bound = max(2.0 * noise, 2e-3)
        out = layer._fused_prefill_expert_outputs(x, local_ids, block_size=block_size)
        wait_for_device(device, f"U{block_size} at {n} tokens")
        out = out[local]
        finite = bool(torch.isfinite(out.float()).all().item())
        rel = rel_l2(out, ref64)
        within2 = (bf16_ulp_distance(out, ref64) <= 2).float().mean().item()
        results.append((block_size, n, finite, rel, within2, noise, bound))
        del out, ref64, ref16, local, local_ids
    summary = "; ".join(
        f"U{u} at {n} tokens: finite={f} rel_l2={rel:.3e} within_2ulp={w2:.4f} "
        f"(marlin16-vs-64 rel_l2={noise:.3e}, bound={bound:.3e})"
        for u, n, f, rel, w2, noise, bound in results
    )
    if not all(
        f and rel <= bound and w2 >= 0.99 for _, _, f, rel, w2, _, bound in results
    ):
        return 0, f"numerics FAILED: {summary}"

    # Both production paths from the same inputs, on prefixes of the largest load. Under EP
    # the router writes local expert ids (ids_are_local in muse_spark.py), so neither path
    # runs the expert_map gather in serving: map the ids once here, outside the timed graphs.
    n_max, x, ids, weights = max(loads, key=lambda load: load[0])
    del loads
    ids_are_local = layer._expert_map is not None
    if ids_are_local:
        ids = layer._expert_map[ids.to(torch.int32)]
    ids = ids.to(torch.int32).contiguous()
    sizes = sorted({m for m in TIMING_TOKENS if m < n_max} | {n_max})
    wait = lambda what: wait_for_device(device, what)  # noqa: E731
    timings = []
    for m in sizes:
        xm, idm, wm = x[:m], ids[:m], weights[:m]
        marlin_bs = layer._marlin_block_size_m(m * topk)

        def run_engine() -> None:
            layer._fused_prefill_expert_outputs(xm, idm)

        def run_marlin() -> None:
            layer._marlin_expert_outputs(
                xm, wm, idm, ids_are_local, block_size_m=marlin_bs
            )

        engine_ms = median_graph_replay_ms(
            run_engine, wait=lambda what: wait(f"engine at {m} tokens, {what}")
        )
        marlin_ms = median_graph_replay_ms(
            run_marlin, wait=lambda what: wait(f"Marlin at {m} tokens, {what}")
        )
        timings.append((m, engine_ms, marlin_ms))
    min_tokens = min_tokens_from_timings(timings, PINNED_MIN_TOKENS)
    timed = ", ".join(
        f"{m} tokens {engine_ms:.3f} ms vs Marlin {marlin_ms:.3f} ms"
        for m, engine_ms, marlin_ms in timings
    )
    pinned = "" if PINNED_MIN_TOKENS is None else f" (pinned {PINNED_MIN_TOKENS})"
    return min_tokens, f"{summary}; engine vs Marlin (graph replays){pinned}: {timed}"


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
