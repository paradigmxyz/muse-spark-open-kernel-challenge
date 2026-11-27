"""Reference sequence parallelism with local experts and rank-major collectives.

This path is opt-in through the existing layernorm-SP setting. The cost model
is an estimate; correctness and numerical approval require distributed tests.

Breakable prefill graphs capture the transformer body once per token bucket
and replay it without re-running its Python; the runner still runs the outer
model forward eagerly around the replay. A bucket therefore shards only if it
divides the TP world (no padding inside the graph), and its verdict is recorded
the first time the bucket runs so that eager tail can republish exactly the
verdict its captured collectives were built with. The tail then checks that
verdict against the rows the replayed body returned, which the graph fixes
per bucket.

The runner warms every bucket eagerly before capturing it. That warmup runs
the same kernels with the same shapes, so compilation happens there, and it
sizes the fixed-address scratch the captured collectives write into. A bucket
captured without that warmup, or needing a larger buffer while capturing,
fails instead of compiling or allocating inside the graph.
"""

import math
from dataclasses import astuple, dataclass

import torch
import torch.nn.functional as F

EAGER = "eager"
BREAKABLE = "breakable"
UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class Calibration:
    """Cost priors for sequence parallelism on NVLink with BF16 inputs.

    Price saved GEMM FLOPs and copies against ring steps, resharding and
    exit gathers. Scale traffic by (world - 1) / world and include
    padding copies. Rates are estimates; the margin covers model error,
    not a hardware guarantee on another device or interconnect.
    """

    compute_flops_s: float = 700e12
    copy_bytes_s: float = 1e12
    step_latency_s: float = 8.7e-6
    reshard_bytes_s: float = 6.7e12
    gather_bytes_s: float = 340e9
    margin: float = 1.25

    def valid(self):
        values = astuple(self)
        return all(math.isfinite(v) and v > 0 for v in values) and self.margin >= 1


DEFAULT_CALIBRATION = Calibration()


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def graph_mode():
    """Classify the current prefill execution; anything unknown is unsupported."""
    # Keep imports lazy to avoid the runner/layers import cycle. Cache modules,
    # not their state: every call still reads the current execution scope.
    modules = getattr(graph_mode, "_modules", None)
    if modules is None:
        from sglang.srt.model_executor.runner_backend_utils import breakable_cuda_graph
        from sglang.srt.model_executor.runner_utils import prefill_graph

        modules = (breakable_cuda_graph, prefill_graph)
        graph_mode._modules = modules
    breakable, prefill = modules

    # The prefill scope reads as "outside" while torch.compile traces.
    if torch.compiler.is_compiling():
        return UNSUPPORTED
    if not prefill.is_in_prefill_graph_scope():
        return EAGER
    if (
        breakable.is_in_breakable_cuda_graph()
        and not prefill.is_in_full_prefill_graph()
    ):
        return BREAKABLE
    # Full and torch.compile piecewise graphs keep the ordinary TP path.
    return UNSUPPORTED


class BucketPlan:
    """Capture plan shared by every captured token bucket of one model.

    A verdict is a pure function of the forward's shape and of construction
    state every rank agreed on, so all ranks compute the same one without
    communicating. The runner warms every bucket eagerly before capturing
    it; that breakable warmup records the verdict, and the capture and each
    replay tail return the record, never a recomputation and never a
    rank-local error: no rank can replay a layout the others did not
    capture. Eager forwards never record (callers resolve only in breakable
    scope), so a capture without its breakable warmup fails here.

    Scratch buffers have fixed addresses for the graphs that use them. Replays
    run one at a time on the forward stream, so buckets share one set sized by
    the largest warmup. A buffer is never freed while the model lives: a graph
    captured before a later warmup grew it still reads and writes it.
    """

    def __init__(self):
        self._verdicts = {}
        self._scratch = {}
        self._retained = []

    def resolve(self, key, verdict):
        """The verdict a graph bucket was captured with; recorded on warmup."""
        recorded = self._verdicts.get(key)
        if recorded is None:
            if _capturing():
                raise RuntimeError(
                    f"sequence-parallel bucket {key} is captured without a warmup"
                )
            recorded = self._verdicts[key] = bool(verdict)
        return recorded

    def scratch(self, name, shape, dtype, device):
        """A fixed-address view; it may only grow outside a capture."""
        numel = math.prod(shape)
        buffer = self._scratch.get(name)
        if (
            buffer is None
            or buffer.numel() < numel
            or buffer.dtype != dtype
            or buffer.device != torch.device(device)
        ):
            if _capturing():
                raise RuntimeError(
                    f"sequence-parallel scratch {name!r} was not sized before capture"
                )
            if buffer is not None:
                self._retained.append(buffer)
            buffer = torch.empty(numel, dtype=dtype, device=device)
            self._scratch[name] = buffer
        return buffer[:numel].view(shape)


def check_rows(sharded, rows, num_tokens, world):
    """Fail if the body's output rows disagree with the published verdict.

    A sequence-parallel body returns this rank's padded shard; any other
    forward returns every token. On a breakable replay the rows come from the
    graph captured for the bucket, so a stale or changed verdict is caught
    here instead of reaching the exit gather and the logits.
    """
    expected = -(-num_tokens // world) if sharded else num_tokens
    if rows != expected:
        raise RuntimeError(
            f"sequence-parallel verdict {bool(sharded)} expects {expected} rows "
            f"for {num_tokens} tokens, but the transformer body returned {rows}"
        )


def consensus_plan(group, requested, supported, signature):
    """Construction-only CPU consensus; no rank can silently enter alone."""
    local = (bool(requested), bool(supported), signature)
    plans = group.all_gather_object(local) if group.world_size > 1 else [local]
    reference = any(plan[0] for plan in plans)
    supported = (
        len(plans) == group.world_size
        and all(plan[0] and plan[1] for plan in plans)
        and all(plan[2] == signature for plan in plans)
    )
    return reference, supported


def shape_cost(
    m,
    hidden,
    expert_hidden,
    experts,
    topk,
    world,
    calibration,
    *,
    layers=1,
    moe_layers=1,
    taps=0,
):
    """Charge measured collective transport and padding copies.

    Pooler savings are deliberately excluded: a row-split pooler may already
    be active. Credit only unpooler/router FLOPs and row-local normalization
    traffic. Per layer, attention swaps an all-reduce for an all-gather and a
    reduce-scatter of the same bytes; an MoE layer also swaps the expert
    all-reduce for gathers of activations, scores and ids and a
    reduce-scatter, two more ring passes.
    """
    invalid = dict(saved_s=0.0, overhead_s=math.inf, scratch_bytes=0)
    if (
        min(m, hidden, expert_hidden, experts, topk) <= 0
        or world < 2
        or calibration is None
        or not calibration.valid()
        or not 0 < moe_layers <= layers
        or taps < 0
    ):
        return invalid
    rows = (m + world - 1) // world
    padded = rows * world
    avoided = max(0, m - rows)
    saved = (
        moe_layers
        * 2
        * avoided
        * hidden
        * (expert_hidden + experts)
        / calibration.compute_flops_s
        + layers * avoided * 8 * hidden / calibration.copy_bytes_s
        + moe_layers * avoided * 4 * expert_hidden / calibration.copy_bytes_s
    )
    ring = (world - 1) / world * padded
    resharded = ring * (
        layers * 4 * hidden + moe_layers * (4 * expert_hidden + 8 * topk)
    )
    exit_bytes = ring * 2 * hidden * (1 + taps)
    steps = (2 * moe_layers + 1 + bool(taps)) * (world - 1)
    copies = 0
    if padded != m:
        # Entry and exit padding, plus the padded reduce-scatter source.
        copies = 2 * (padded - m) * (hidden + expert_hidden)
        copies += moe_layers * 2 * padded * expert_hidden
    overhead = (
        steps * calibration.step_latency_s
        + resharded / calibration.reshard_bytes_s
        + exit_bytes / calibration.gather_bytes_s
        + copies / calibration.copy_bytes_s
    )
    # Plan scratch of a captured bucket: the bf16 expert-input gather is as
    # wide as the expert input (the pooler output), scores (fp32) and ids
    # (int32) are gathered too, and up to two bf16 reduce-scatter outputs
    # (one per layer parity) have the same width.
    scratch = (
        padded * (2 * expert_hidden + 8 * topk)
        + min(2, moe_layers) * rows * 2 * expert_hidden
    )
    return dict(
        saved_s=saved,
        overhead_s=overhead * calibration.margin,
        scratch_bytes=scratch,
    )


def admits(
    *,
    enabled,
    extend,
    supported,
    mode,
    dtype,
    m,
    geometry,
    world,
    calibration,
    layers=1,
    moe_layers=1,
    taps=0,
):
    """A rank-uniform policy using configuration and replicated input metadata.

    No rank-local timings, CUDA availability probes or collective retries are
    allowed here. Unknown configuration/calibration fails closed. A captured
    bucket must divide the world: the graph then shards without padding and
    pays the same cost the eager estimate charges for a padding-free shape.
    """
    if not (enabled and extend and supported and dtype == torch.bfloat16) or world < 2:
        return False
    if mode not in (EAGER, BREAKABLE) or (mode == BREAKABLE and m % world):
        return False
    estimate = shape_cost(
        m,
        *geometry,
        world,
        calibration,
        layers=layers,
        moe_layers=moe_layers,
        taps=taps,
    )
    return estimate["saved_s"] > estimate["overhead_s"]


def _buffer(scratch, name, shape, like):
    if scratch is None:
        return like.new_empty(shape)
    return scratch(name, shape, like.dtype, like.device)


def gather_rows(local, group, num_tokens, scratch=None, name="gather"):
    """AG equal padded shards, then trim before any expert computation."""
    if local.ndim != 2 or not 0 <= num_tokens <= local.shape[0] * group.world_size:
        raise ValueError("invalid sequence-parallel gather geometry")
    shape = (local.shape[0] * group.world_size, local.shape[1])
    full = _buffer(scratch, name, shape, local)
    group.all_gather_into_tensor(full, local.contiguous())
    return full[:num_tokens]


def gather_expert_inputs(local, scores, ids, group, num_tokens, scratch=None):
    """Gather activations, scores and ids; experts route on the gathered rows."""
    if local.shape[0] != scores.shape[0] or scores.shape != ids.shape:
        raise ValueError("routing and activations must have the same local rows")
    full = gather_rows(local, group, num_tokens, scratch, "expert_input")
    scores = gather_rows(scores, group, num_tokens, scratch, "scores")
    ids = gather_rows(ids, group, num_tokens, scratch, "ids")
    return full, scores, ids


def scatter_expert_output(output, group, num_tokens, scratch=None, name="output"):
    """RS only after local per-expert postnorm and weighted combination.

    Padding is reintroduced after the experts, so synthetic rows never route
    or contribute to a nonlinear expert computation. With scratch, the caller
    must consume the returned shard before the next use of ``name``.
    """
    if output.ndim != 2 or output.shape[0] != num_tokens:
        raise ValueError("expert output must contain exactly the real global rows")
    rows = (num_tokens + group.world_size - 1) // group.world_size
    padded = rows * group.world_size
    # Captured buckets divide the world, so a graph never pads or copies here.
    source = output.contiguous()
    if padded != num_tokens:
        source = F.pad(source, (0, 0, 0, padded - num_tokens))
    local = _buffer(scratch, name, (rows, output.shape[1]), output)
    group.reduce_scatter_tensor(local, source)
    return local
