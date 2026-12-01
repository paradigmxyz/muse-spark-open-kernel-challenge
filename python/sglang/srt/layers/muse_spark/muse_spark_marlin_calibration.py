"""Startup-only, exact-parity-gated Marlin EP8 tile calibration.

No measured defaults are shipped. Timing is amortized across identical layer
shapes, but every layer checks proposed tiles against its own loaded weights.
"""

from __future__ import annotations

import gc
import json
import math
import sys
from typing import NamedTuple

import torch

from sglang.srt.layers.communication.muse_spark_gemm_ag import (
    agree_preparation_config,
    preparation_step,
)

_SHAPE_SWEEPS: dict[tuple, dict] = {}
# Verify widths for DFlash batches 2/4/8/16/32 (eight verify tokens per request).
CALIBRATION_TOKEN_COUNTS = (16, 32, 64, 128, 256)
DISTRIBUTIONS = (
    "uniform_global",
    "concentrated_local",
    "skewed_global",
    "rank_skewed_global",
)
_LOCAL_ONLY_DISTRIBUTION = 1
# Rank 0 takes 3 of every 16 routes per token pair, 1.5x the per-rank mean.
_RANK_SKEW_EVEN = (0, 0, 1, 2, 3, 4, 5, 6)


class MarlinRouting(NamedTuple):
    local_topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    sorted_token_ids: torch.Tensor
    expert_ids: torch.Tensor
    num_tokens_post_padded: torch.Tensor
    block_size_m: int

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return self[:-1]


def heuristic_block_size(num_tokens: int, topk: int, load_experts: int) -> int:
    for block_size in (8, 16, 32, 48, 64):
        if num_tokens * topk / load_experts / block_size < 0.9:
            return block_size
    return 64


def select_block_size(
    baseline: int,
    timings: dict[int, list[list[float]]],
    parity: dict[int, bool],
) -> int:
    """Require a >=2% gain in every paired rank-max timing, not just its mean."""
    for samples in timings.values():
        if not samples or any(not row for row in samples):
            raise ValueError("Calibration timing samples must not be empty")
        if any(not math.isfinite(t) or t <= 0 for row in samples for t in row):
            raise ValueError("Calibration timings must be finite and positive")
    reference = timings[baseline]
    eligible = []
    for candidate, samples in timings.items():
        if candidate == baseline or not parity.get(candidate, False):
            continue
        if len(samples) != len(reference) or any(
            len(a) != len(b) for a, b in zip(samples, reference, strict=True)
        ):
            raise ValueError("Calibration samples must have matching shapes")
        ratios = [
            a / b
            for row, ref in zip(samples, reference, strict=True)
            for a, b in zip(row, ref, strict=True)
        ]
        if max(ratios) <= 0.98:
            eligible.append((max(ratios), candidate))
    return min(eligible)[1] if eligible else baseline


def exact_active_parity(
    reference: torch.Tensor, candidate: torch.Tensor, active: torch.Tensor
) -> bool:
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        return False
    reference_active = reference[active]
    candidate_active = candidate[active]
    return torch.equal(
        reference_active.view(torch.uint8), candidate_active.view(torch.uint8)
    ) and bool(torch.isfinite(candidate_active).all().item())


def calibration_inputs(
    num_tokens: int,
    hidden_size: int,
    num_local_experts: int,
    local_expert_offset: int,
    topk: int,
    device: torch.device,
    dtype: torch.dtype,
    distribution: int,
    *,
    global_num_experts: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All routes name real experts; optionally restrict every route to this rank."""
    values = torch.arange(num_tokens * hidden_size, device=device, dtype=torch.int32)
    hidden = (((values % 251).float() - 125) / 128).to(dtype)
    hidden = hidden.view(num_tokens, hidden_size)
    tokens = torch.arange(num_tokens, device=device, dtype=torch.int32)[:, None]
    slots = torch.arange(topk, device=device, dtype=torch.int32)[None, :]
    if distribution == 0:
        starts = tokens * topk
    elif distribution == 1:
        starts = tokens * 0
    elif distribution == 2:
        starts = torch.where(tokens % 4 == 0, tokens * topk, tokens * 0)
    elif distribution == 3:
        return hidden, *_rank_skewed_routes(
            tokens, slots, topk, num_local_experts, global_num_experts
        )
    else:
        raise ValueError(f"Unknown calibration distribution {distribution}")
    expert_count = global_num_experts or num_local_experts
    offset = 0 if global_num_experts is not None else local_expert_offset
    ids = ((starts + slots) % expert_count + offset).contiguous()
    scores = (slots.float() + 1).expand(num_tokens, topk).contiguous()
    scores = scores / scores.sum(-1, keepdim=True)
    return hidden, scores, ids


def _rank_skewed_routes(tokens, slots, topk, num_local_experts, global_num_experts):
    """Even tokens double up on rank 0 and skip rank 7; odd tokens hit every rank."""
    if topk != len(_RANK_SKEW_EVEN) or global_num_experts != 8 * num_local_experts:
        raise ValueError("Rank-skewed calibration needs top-8 routes over eight ranks")
    skew = torch.tensor(_RANK_SKEW_EVEN, device=tokens.device, dtype=torch.int32)
    ranks = torch.where(tokens % 2 == 0, skew[None, :], slots)
    local = (tokens * topk + slots) % num_local_experts
    ids = (ranks * num_local_experts + local).contiguous()
    scores = (slots.float() + 1).expand(tokens.shape[0], topk).contiguous()
    return scores / scores.sum(-1, keepdim=True), ids


def _synthetic_inputs(layer, num_tokens, distribution, device, dtype):
    local_only = distribution == _LOCAL_ONLY_DISTRIBUTION
    return calibration_inputs(
        num_tokens,
        layer.hidden_size,
        layer.num_local_experts,
        layer.local_expert_offset,
        layer.top_k,
        device,
        dtype,
        distribution,
        global_num_experts=None if local_only else layer.global_num_experts,
    )


def _activation_dtype(layer) -> torch.dtype:
    """Marlin repacks NVFP4 block scales to fp8; activations use params_dtype."""
    dtype = getattr(layer, "params_dtype", None)
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Marlin calibration requires fp16/bf16 activations")
    return dtype


def _log_result(layer, group, num_tokens, measurement, winner, parity, *, reused):
    rank = torch.distributed.get_rank(group)
    if rank != 0 or (reused and winner == measurement["winner"]):
        return
    details = (
        {key: value for key, value in measurement.items() if "latency" not in key}
        if reused
        else measurement
    )
    print(
        json.dumps(
            {
                "event": "muse_marlin_calibration",
                "rank": rank,
                "local_expert_offset": layer.local_expert_offset,
                "num_tokens": num_tokens,
                "hidden_size": layer.hidden_size,
                "intermediate_size": layer.intermediate_size_per_partition,
                "activation_dtype": str(layer.params_dtype),
                "block_scale_dtype": str(layer.w13_weight_scale.dtype),
                **details,
                "proposal": measurement["winner"],
                "winner": winner,
                "exact_parity": parity,
                "timing_reused_from_first_layer": reused,
                "distributions": list(DISTRIBUTIONS),
                "required_improvement": 0.02,
            },
            sort_keys=True,
        ),
        file=sys.stderr,
        flush=True,
    )


@torch.no_grad()
def _verify_layer_proposals(layer, group, measurements, *, cpu_group) -> dict[int, int]:
    """Recheck real weights on every layer; never reuse another layer's parity."""
    table = {}
    device, dtype = layer.w13_weight.device, _activation_dtype(layer)
    for num_tokens, measurement in measurements.items():
        baseline, proposal = measurement["baseline"], measurement["winner"]
        exact = True
        if proposal != baseline:
            for distribution in range(len(DISTRIBUTIONS)):
                with preparation_step(cpu_group, f"Marlin M={num_tokens} layer parity"):
                    hidden, scores, ids = _synthetic_inputs(
                        layer, num_tokens, distribution, device, dtype
                    )
                    reference, _ = layer._marlin_expert_outputs(
                        hidden, scores, ids, block_size_m=baseline
                    )
                    candidate, _ = layer._marlin_expert_outputs(
                        hidden, scores, ids, block_size_m=proposal
                    )
                    active = (ids >= layer.local_expert_offset) & (
                        ids < layer.local_expert_offset + layer.num_local_experts
                    )
                    agreement = torch.tensor(
                        int(exact_active_parity(reference, candidate, active)),
                        device=device,
                        dtype=torch.int32,
                    )
                torch.distributed.all_reduce(
                    agreement, op=torch.distributed.ReduceOp.MIN, group=group
                )
                with preparation_step(
                    cpu_group, f"Marlin M={num_tokens} parity result"
                ):
                    exact &= bool(agreement.item())
        winner = proposal if exact else baseline
        table[num_tokens] = winner
        parity = {proposal: exact} if proposal != baseline else {}
        with preparation_step(cpu_group, f"Marlin M={num_tokens} layer result"):
            _log_result(
                layer, group, num_tokens, measurement, winner, parity, reused=True
            )
    return table


def _measure_distribution(
    layer,
    group,
    cpu_group,
    num_tokens,
    distribution,
    device,
    dtype,
    baseline,
    timings,
    local_timings,
    parity,
    cal_pool,
):
    """Consume and release each graph before reusing its pool for another."""
    hidden = scores = ids = reference = active = output = graph = None
    agreement = latency = start = end = stream = None
    try:
        with preparation_step(
            cpu_group, f"Marlin M={num_tokens} distribution={distribution} capture"
        ):
            hidden, scores, ids = _synthetic_inputs(
                layer, num_tokens, distribution, device, dtype
            )
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for block in timings:
                    for _ in range(2):
                        layer._marlin_expert_outputs(
                            hidden, scores, ids, block_size_m=block
                        )
                # This eager clone belongs to the ordinary allocator, never
                # the shared capture pool whose outputs can all alias.
                reference = layer._marlin_expert_outputs(
                    hidden, scores, ids, block_size_m=baseline
                )[0].clone()
                active = (ids >= layer.local_expert_offset) & (
                    ids < layer.local_expert_offset + layer.num_local_experts
                )
                stream.synchronize()
        for block in timings:
            with preparation_step(cpu_group, f"Marlin M={num_tokens} capture"):
                with torch.cuda.stream(stream):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=cal_pool, stream=stream):
                        output = layer._marlin_expert_outputs(
                            hidden, scores, ids, block_size_m=block
                        )[0]
                    graph.replay()
                    stream.synchronize()
                    agreement = torch.tensor(
                        int(exact_active_parity(reference, output, active)),
                        device=device,
                        dtype=torch.int32,
                    )
                torch.cuda.current_stream(device).wait_stream(stream)
                torch.cuda.synchronize(device)
                output = None
            torch.distributed.all_reduce(
                agreement, op=torch.distributed.ReduceOp.MIN, group=group
            )
            with preparation_step(cpu_group, f"Marlin M={num_tokens} sweep parity"):
                parity[block] &= bool(agreement.item())
                timings[block].append([])
                local_timings[block].append([])
            # Only this graph is live: no cross-graph replay order or workspace
            # independence is assumed when sharing the pool.
            for repeat in range(3):
                with preparation_step(cpu_group, f"Marlin M={num_tokens} timing"):
                    start, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    start.record()
                    for _ in range(8):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    local_latency = start.elapsed_time(end) / 8
                    if not math.isfinite(local_latency) or local_latency <= 0:
                        raise ValueError("Marlin timing must be finite and positive")
                    local_timings[block][-1].append(local_latency)
                    latency = torch.tensor(
                        local_latency, device=device, dtype=torch.float64
                    )
                torch.distributed.all_reduce(
                    latency, op=torch.distributed.ReduceOp.MAX, group=group
                )
                with preparation_step(
                    cpu_group, f"Marlin M={num_tokens} timing result"
                ):
                    timings[block][-1].append(latency.item())
            graph = agreement = latency = start = end = None
    finally:
        # Also clear the loop's last graph/output on partial capture failures.
        output = graph = None
        reference = active = hidden = scores = ids = None
        agreement = latency = start = end = stream = None
        cal_pool = None


@torch.no_grad()
def calibrate_layer(layer, group, cpu_group) -> dict[int, int]:
    """Bounded sweep on real weights; collectives are outside captured graphs."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Marlin calibration must run before CUDA graph capture")
    with preparation_step(cpu_group, "Marlin preflight"):
        if torch.distributed.get_world_size(group) != 8:
            raise ValueError(
                "Muse Marlin calibration requires an eight-rank TP/EP group"
            )
        if (
            torch.distributed.get_backend(cpu_group) != "gloo"
            or torch.distributed.get_backend(group) != "nccl"
        ):
            raise ValueError(
                "Marlin calibration requires Gloo control and NCCL device groups"
            )
        device = layer.w13_weight.device
        if device.type != "cuda":
            raise ValueError("Marlin calibration requires loaded CUDA weights")
        dtype = _activation_dtype(layer)
        if (
            (layer.global_num_experts, layer.num_local_experts, layer.top_k)
            != (256, 32, 8)
            or layer.hidden_size <= 0
            or layer.hidden_size % 64
            or layer.intermediate_size_per_partition <= 0
            or layer.intermediate_size_per_partition % 64
            or not 0 <= layer.local_expert_offset < layer.global_num_experts
            or layer.local_expert_offset % layer.num_local_experts
        ):
            raise ValueError("Unsupported Muse Marlin calibration dimensions")
        key = (
            device,
            dtype,
            layer.hidden_size,
            layer.intermediate_size_per_partition,
            layer.global_num_experts,
            layer.num_local_experts,
            layer.top_k,
            id(group),
        )
        cached = _SHAPE_SWEEPS.get(key)
        proposals = (
            tuple((m, row["baseline"], row["winner"]) for m, row in cached.items())
            if cached is not None
            else None
        )
    agree_preparation_config(
        cpu_group,
        "Marlin",
        (key[1:-1], CALIBRATION_TOKEN_COUNTS, DISTRIBUTIONS, proposals),
    )
    if cached is not None:
        return _verify_layer_proposals(layer, group, cached, cpu_group=cpu_group)
    table = {}
    measurements = {}
    cal_pool = None
    try:
        with preparation_step(cpu_group, "Marlin graph pool"):
            cal_pool = torch.cuda.graph_pool_handle()
        for num_tokens in CALIBRATION_TOKEN_COUNTS:
            baseline = heuristic_block_size(
                num_tokens, layer.top_k, layer.global_num_experts
            )
            timings = {block: [] for block in (8, 16, 32)}
            local_timings = {block: [] for block in timings}
            parity = {block: True for block in timings}
            for distribution in range(len(DISTRIBUTIONS)):
                _measure_distribution(
                    layer,
                    group,
                    cpu_group,
                    num_tokens,
                    distribution,
                    device,
                    dtype,
                    baseline,
                    timings,
                    local_timings,
                    parity,
                    cal_pool,
                )
            with preparation_step(cpu_group, f"Marlin M={num_tokens} selection"):
                winner = select_block_size(baseline, timings, parity)
                table[num_tokens] = winner
                measurement = {
                    "baseline": baseline,
                    "winner": winner,
                    "rank_max_latency_ms": timings,
                    "local_latency_ms": local_timings,
                }
                measurements[num_tokens] = measurement
                _log_result(
                    layer, group, num_tokens, measurement, winner, parity, reused=False
                )
    finally:
        cal_pool = None
        gc.collect()
        torch.cuda.empty_cache()
    _SHAPE_SWEEPS[key] = measurements
    return table
