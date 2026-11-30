"""Opt-in startup timing of the captured decode / speculative-verify CUDA graphs.

Runs once per TP rank, after all graphs are captured and KV is sized, before the
scheduler reports ready (``Scheduler.init_model_worker``). It replays the real
target-verify and draft graphs through their backends and records the median
GPU time per replay. Results are published through ``/server_info`` by
``moe_probe.internal_state``; serving state is untouched.

Safety:
- Captured graphs contain TP collectives, so every rank must replay the same
  graphs in the same order. Every rank builds its plan, then all ranks vote over
  the gloo CPU group. Any mismatch or local failure makes every rank skip.
- Everything that can raise in Python runs before the vote. After it, ranks only
  copy inputs, replay and record events.
- Replays use the buffers capture left behind: KV writes go to the reserved
  padding slot 0. The input-id buffer gets fixed random ids, the same on every
  rank, so tokens route to realistic experts. It is zeroed again afterwards.
"""

from __future__ import annotations

import logging
import statistics
import time

logger = logging.getLogger(__name__)

STATUS: dict = {}
BATCH_SIZES = (1, 4, 16, 32)
WARMUP_REPLAYS = 3
TIMED_REPLAYS = 15


def _plan_for(name, runner, sizes):
    """[(name, bs, runner, key, tokens)] for captured graphs of the given sizes."""
    if runner is None:
        return []
    graphs = getattr(getattr(runner, "backend", None), "_graphs", None)
    if not isinstance(graphs, dict):
        return []
    width = int(runner.captured_req_width)
    plan = []
    for bs in sizes:
        if bs not in runner.capture_bs:
            continue
        tokens = bs * width
        key = runner._make_graph_key(
            runner._capture_graph_size(bs=bs, num_tokens=tokens)
        )
        if key in graphs:
            plan.append((name, bs, runner, key, tokens))
    return plan


def _prepare_inputs(scheduler, plan):
    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(20261117)
    steps = []
    for name, bs, runner, key, tokens in plan:
        model_runner = scheduler.tp_worker.model_runner
        if name == "draft":
            model_runner = scheduler.draft_worker.draft_model_runner
        vocab = int(model_runner.model_config.vocab_size)
        if vocab <= 0:
            raise ValueError(f"{name}: non-positive model vocabulary")
        ids = runner.buffer_registry.get_slot("input_ids").buffer
        if ids is None or ids.shape[0] < tokens:
            raise RuntimeError(f"{name} bs={bs}: input_ids buffer too small")
        fresh = torch.randint(
            0, vocab, (tokens,), device=device, dtype=ids.dtype, generator=generator
        )
        steps.append((name, bs, runner.backend, key, ids[:tokens], fresh))
    # The replay guard raises while a borrowed graph-pool tensor is alive; check
    # it here, before the vote, rather than inside the lockstep replays.
    from sglang.srt.model_executor.runner_utils.pool import graph_pool_replay_scope

    with graph_pool_replay_scope():
        pass
    return steps


def _build_plan(scheduler):
    import torch

    target = getattr(scheduler.tp_worker.model_runner, "decode_cuda_graph_runner", None)
    draft_runner = getattr(
        getattr(scheduler, "draft_worker", None), "draft_model_runner", None
    )
    draft = getattr(draft_runner, "decode_cuda_graph_runner", None)
    plan = _plan_for("verify", target, BATCH_SIZES) + _plan_for("draft", draft, BATCH_SIZES)
    steps = []
    for step in _prepare_inputs(scheduler, plan):
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(TIMED_REPLAYS)
        ]
        steps.append((*step, events))
    return steps


def _gather_votes(local):
    import torch
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    votes = [None] * group.world_size
    torch.distributed.all_gather_object(votes, local, group=group.cpu_group)
    return votes


def run_graph_replay_probe(scheduler) -> None:
    """Every TP rank calls this at the same point of startup; it never raises."""
    import torch

    started = time.monotonic()
    steps, local = None, None
    try:
        steps = _build_plan(scheduler)
        local = [(name, bs) for name, bs, *_ in steps]
    except Exception as exc:
        STATUS["graph_probe_error"] = f"plan:{type(exc).__name__}"
    try:
        votes = _gather_votes(local)
    except Exception as exc:
        STATUS["graph_probe_error"] = f"vote:{type(exc).__name__}"
        return
    if not local or any(vote != local for vote in votes):
        STATUS.setdefault("graph_probe_error", "plan mismatch or empty")
        return

    # Lockstep: identical replays, in identical order, on every rank.
    torch.cuda.synchronize()
    for name, bs, backend, key, ids, fresh, events in steps:
        ids.copy_(fresh)
        for _ in range(WARMUP_REPLAYS):
            backend.replay(key, None)
        for start, stop in events:
            start.record()
            backend.replay(key, None)
            stop.record()
        ids.zero_()
    torch.cuda.synchronize()

    try:
        from sglang.srt.runtime_context import get_parallel

        for name, bs, _backend, _key, _ids, _fresh, events in steps:
            times = [start.elapsed_time(stop) * 1000.0 for start, stop in events]
            STATUS[f"graph_{name}_bs{bs}_us"] = round(statistics.median(times), 1)
        STATUS["graph_probe_seconds"] = round(time.monotonic() - started, 2)
        if get_parallel().tp_rank == 0:
            logger.info("[graph-probe] %s", STATUS)
    except Exception as exc:
        STATUS["graph_probe_error"] = f"report:{type(exc).__name__}"
