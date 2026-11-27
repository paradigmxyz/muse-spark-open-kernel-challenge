"""Fail-closed qualification of the opt-in Muse small-M expert kernel.

Native launches, real-weight checks, and graph timings run in a disposable CUDA
IPC worker. A TP ballot precedes publishing any layer, so every rank agrees.
"""

import argparse
import copy
import json
import logging
import pickle
import statistics
import subprocess
import sys
import time
import weakref
from functools import partial
from types import MethodType, SimpleNamespace

from sglang.srt.layers.muse_spark.prefill_gate import _gather, ballot

MAX_TOKENS = 224
STARTUP_SECONDS = 120
BUCKETS = ((1, 1), (2, 8), (9, 32), (33, 128), (129, MAX_TOKENS))
_TILES = {}
_VALIDATED_TILES = {}
_WORKER_METRICS = {}
_WORKER_MAXDIFF = None
_PARENT_DEVICE_FREE = None


def _sample_device_memory(device):
    """Observe device-wide free bytes; this is a sampled delta, not a peak."""
    import torch

    free, _ = torch.cuda.mem_get_info(device)
    minimum = min(_WORKER_METRICS.get("mdk_child_device_free_min_bytes", free), free)
    _WORKER_METRICS["mdk_child_device_free_min_bytes"] = minimum
    _WORKER_METRICS["mdk_device_free_sample_count"] = (
        _WORKER_METRICS.get("mdk_device_free_sample_count", 0) + 1
    )
    if _PARENT_DEVICE_FREE is not None:
        _WORKER_METRICS["mdk_device_free_delta_sampled_bytes"] = max(
            0, _PARENT_DEVICE_FREE - minimum
        )
        _WORKER_METRICS["mdk_device_free_parent_baseline_bytes"] = _PARENT_DEVICE_FREE
        _WORKER_METRICS["mdk_memory_observation"] = (
            "sampled whole-device free delta during isolated qualification; "
            "includes child context and other device users; not an exact physical peak"
        )


def eligible(layer, x, decode_or_verify):
    # No runtime imports, synchronization, allocation, or mode guesses here.
    return (
        decode_or_verify
        and getattr(layer, "_mdk_meta", None) is not None
        and 0 < x.shape[0] <= MAX_TOKENS
        and any(lo <= x.shape[0] <= hi for lo, hi in layer._mdk_meta._mdk_buckets)
        and x.dtype == layer.params_dtype
        and x.is_cuda
    )


def bucket_ballot(local, gather):
    """Serve only geometric buckets measured faster on every TP rank."""
    try:
        votes = gather(sorted(local))
        shared = set(local)
        for vote in votes:
            shared.intersection_update(vote)
        if not shared:
            return "no decode token bucket passed on every TP rank", []
        return "", sorted(shared)
    except Exception as exc:  # noqa: BLE001 - optional path must fail closed
        return f"TP bucket vote failed: {exc}"[:450], []


def _fields(layer):
    import torch

    names = [
        p + s
        for p in ("w13", "w2")
        for s in ("_weight", "_weight_scale", "_weight_scale_2")
    ]
    fields = {n: getattr(layer, n).detach() for n in names}
    for name in (
        "_expert_map",
        "top_k",
        "global_num_experts",
        "num_local_experts",
        "local_expert_offset",
        "hidden_size",
        "intermediate_size_per_partition",
        "params_dtype",
    ):
        fields[name] = getattr(layer, name)
    norm = layer.post_expert_norm
    layer.set_post_expert_norm(norm)
    if layer._post_expert_norm_weight is None:
        raise ValueError("requires a post-expert RMSNorm weight")
    for name in (
        "_post_expert_norm_weight",
        "_post_expert_norm_eps",
        "_post_expert_norm_weight_first",
    ):
        fields[name] = getattr(layer, name)
    if layer.params_dtype != torch.bfloat16:
        raise ValueError("requires BF16 activations")
    fields["_nvfp4_dequant"] = getattr(layer, "_nvfp4_dequant", None)
    return fields


def _metadata(layer):
    """Reuse validated resident metadata, or validate the tile on a small repack.

    Real-weight graph comparisons below then verify the tile interpretation over
    full matrices and every local expert, without N*K int64 probe allocations.
    """
    import torch
    from sglang.srt.layers.muse_spark.nvfp4_marlin_dequant import (
        MarlinFp4Layout,
        NvFp4DequantMoE,
        discover_marlin_fp4_weight_layout,
    )
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        _repack_moe_fp4_weight_for_marlin,
    )

    h, i, e = (
        layer.hidden_size,
        layer.intermediate_size_per_partition,
        layer.num_local_experts,
    )
    if h <= 0 or i <= 0 or h % 64 or i % 64 or not 1 <= e <= 256 or layer.top_k != 8:
        raise ValueError("unsupported NVFP4 decode geometry")
    device = layer.w13_weight.device
    for prefix, n, k in (("w13", 2 * i, h), ("w2", h, i)):
        w, s = (
            getattr(layer, prefix + "_weight"),
            getattr(layer, prefix + "_weight_scale"),
        )
        if (
            w.dtype != torch.int32
            or not w.is_contiguous()
            or w.data_ptr() % 16
            or w.shape != (e, k // 16, 2 * n)
            or s.element_size() != 1
            or not s.is_contiguous()
            or s.numel() != e * n * k // 16
        ):
            raise ValueError(f"invalid processed {prefix} storage")
    existing = getattr(layer, "_nvfp4_dequant", None)
    if existing is not None:
        if (existing.layout13.n, existing.layout13.k) != (2 * i, h) or (
            existing.layout2.n,
            existing.layout2.k,
        ) != (h, i):
            raise ValueError("resident Marlin metadata axes mismatch")
        validate_layout(existing)
        return existing
    if device not in _TILES:
        empty = torch.empty(0, dtype=torch.int32, device=device)
        small = discover_marlin_fp4_weight_layout(
            lambda w: _repack_moe_fp4_weight_for_marlin(
                w, num_experts=1, size_n=128, size_k=128, perm=empty
            ),
            128,
            128,
            device,
        )
        if small is None:
            raise ValueError("bounded Marlin layout probe failed")
        _TILES[device] = small.p
    tile = _TILES[device]
    scales = []
    for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
        gs = getattr(layer, name)
        if gs.dtype != torch.bfloat16 or gs.numel() != e:
            raise ValueError(f"invalid {name}")
        gs = (gs.float() * (2.0**-119)).to(torch.bfloat16)
        if not torch.isfinite(gs).all().item():
            raise ValueError(f"non-finite {name}")
        scales.append(gs)
    meta = NvFp4DequantMoE(
        MarlinFp4Layout(tile, 2 * i, h), MarlinFp4Layout(tile, h, i), *scales
    )
    validate_layout(meta)
    return meta


def validate_layout(meta):
    """The native word decoder accepts only this measured Marlin permutation."""
    for layout in (meta.layout13, meta.layout2):
        p = layout.p
        key = id(p)
        cached = _VALIDATED_TILES.get(key)
        if cached is not None and cached() is p:
            continue
        values = p.detach().cpu().tolist()
        if len(values) != 16 or any(len(row) != 64 for row in values):
            raise ValueError("unsupported native Marlin tile shape")
        for lane in range(32):
            for warp in range(4):
                for j in range(4):
                    for half in range(2):
                        k = (lane & 3) * 2 + (j >> 1) * 8 + half
                        n = warp * 16 + (lane >> 2) + (j & 1) * 8
                        expected = 8 * (lane * 4 + warp) + (
                            (j & 1) * 2 + (j >> 1) + half * 4
                        )
                        if values[k][n] != expected:
                            raise ValueError(
                                "unknown Marlin tile permutation for native decode"
                            )
        _VALIDATED_TILES[key] = weakref.ref(p)


def _isolated(layers, args, timeout):
    from multiprocessing.reduction import ForkingPickler

    import torch
    import torch.multiprocessing  # registers CUDA IPC reducers

    device = layers[0].w13_weight.device
    torch.cuda.synchronize(device)
    baseline_free, _ = torch.cuda.mem_get_info(device)
    try:
        payload = bytes(ForkingPickler.dumps(([_fields(l) for l in layers], args)))
    except Exception as exc:
        raise RuntimeError(
            "CUDA IPC qualification unavailable (check expandable_segments or "
            f"memory-saver allocation settings): {exc}"
        ) from exc
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            __name__,
            "--device",
            str(device.index),
            "--parent-free-bytes",
            str(baseline_free),
        ],
        input=payload,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"qualification worker rc={result.returncode}: "
            + result.stderr[-600:].decode(errors="replace")
        )
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(b"MDK_RESULT "):
            return json.loads(line[len(b"MDK_RESULT ") :])
    raise RuntimeError("qualification worker returned no result")


def prepare(runner):
    state = {
        "mdk_active": False,
        "mdk_reason": "preparing",
        "mdk_calls": 0,
        "mdk_selftest_maxdiff": None,
        "mdk_qualified_buckets": [],
        "mdk_split_buckets": [],
    }
    runner.model._mdk_status = state
    runner.model._mdk_calls = None
    layers, error, maximum = [], "", None
    started = time.monotonic()
    try:
        import torch
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
            MuseSpark1xFp4Experts,
        )

        layers = [
            l for l in runner.model.modules() if isinstance(l, MuseSpark1xFp4Experts)
        ]
        for layer in layers:
            layer._mdk_meta = None
        if not layers or any(not l.use_marlin for l in layers):
            raise ValueError("requires Muse NVFP4 Marlin experts")
        if any(l.top_k != 8 for l in layers):
            raise ValueError("requires top-8 routing")
        if torch.cuda.get_device_capability(layers[0].w13_weight.device) != (9, 0):
            raise ValueError("native Muse decode requires SM90")
        if any(l.w13_weight.device != layers[0].w13_weight.device for l in layers):
            raise ValueError("all decode expert layers must reside on one CUDA device")
    except Exception as exc:  # noqa: BLE001 - optional path must fail closed
        error = f"{type(exc).__name__}: {exc}"
    error, _ = ballot((error, None), _gather)
    if not error:
        prepared = []
        try:
            result = _isolated(layers, runner.server_args, STARTUP_SECONDS)
            maximum = result.get("mdk_selftest_maxdiff")
            state.update(result)
            if not result.get("qualified", False):
                raise ValueError(result.get("reason", "qualification failed"))
            tokens = result["mdk_qualified_bucket_ids"]
            split_tokens = result.get("mdk_split_bucket_ids", [])
            import torch
            from sglang.srt.layers.muse_spark import decode_native

            device = layers[0].w13_weight.device
            decode_native.prepare_native(device)
            transport = result.get("mdk_transport", "ordinary")
            if transport not in decode_native.available_transports(device):
                raise ValueError(
                    f"qualified transport {transport} unavailable in serving process"
                )
            if split_tokens and not decode_native.available_split(device):
                split_tokens = []
                tokens = result.get("mdk_base_bucket_ids", [])
                state["mdk_split_reason"] = (
                    "split unavailable in serving process; retained qualified base buckets"
                )
            calls = torch.zeros((), dtype=torch.int64, device=device)
            for layer in layers:
                if time.monotonic() - started > STARTUP_SECONDS:
                    raise TimeoutError("decode preparation exceeded startup budget")
                meta = _metadata(layer)
                meta._mdk_calls = calls
                meta._mdk_transport = transport
                meta._mdk_split_k = False
                meta._mdk_split_buckets = ()
                prepared.append((layer, meta))
            decode_native.warm_routes(
                device, {l.num_local_experts for l in layers}, calls
            )
            if time.monotonic() - started > STARTUP_SECONDS:
                raise TimeoutError("decode route warmup exceeded startup budget")
        except Exception as exc:  # noqa: BLE001 - optional path must fail closed
            error = f"{type(exc).__name__}: {exc}"
        error, maximum = ballot((error, maximum), _gather)
        if not error:
            error, tokens = bucket_ballot(tokens, _gather)
        if not error:
            for layer, meta in prepared:
                meta._mdk_buckets = tuple(BUCKETS[b] for b in tokens)
                meta._mdk_split_buckets = tuple(
                    BUCKETS[b] for b in split_tokens if b in tokens
                )
                layer._mdk_meta = meta
            runner.model._mdk_calls = calls
            state.update(
                mdk_active=True,
                mdk_reason="passed geometric token buckets",
                mdk_qualified_buckets=[list(BUCKETS[b]) for b in tokens],
                mdk_split_buckets=[
                    list(BUCKETS[b]) for b in split_tokens if b in tokens
                ],
            )
    state["mdk_selftest_maxdiff"] = maximum
    if error:
        state.update(mdk_active=False, mdk_reason=error[:600])
        logging.getLogger(__name__).warning("Muse decode kernel disabled: %s", error)
    state.pop("qualified", None)
    state.pop("reason", None)
    state.pop("mdk_qualified_bucket_ids", None)
    state.pop("mdk_base_bucket_ids", None)
    state.pop("mdk_split_bucket_ids", None)


def _measure_pair(stock, candidate, device):
    """Alternate graph timings after identical cache eviction, outside events."""
    import torch

    evict_bytes = max(
        64 * 1024 * 1024,
        2 * getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 0),
    )
    evict = torch.zeros(evict_bytes // 4, dtype=torch.float32, device=device)
    stock()
    candidate()
    _sample_device_memory(device)
    graphs, outputs = [], []
    new_peak = 0
    for index, fn in enumerate((stock, candidate)):
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs.append(fn())
        graphs.append(graph)
        _sample_device_memory(device)
        if index:
            new_peak = torch.cuda.max_memory_allocated(device) - baseline
    samples = [[], []]
    for repeat in range(7):
        for index in (0, 1) if repeat % 2 == 0 else (1, 0):
            evict.add_(1)
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            graphs[index].replay()
            end.record()
            end.synchronize()
            samples[index].append(start.elapsed_time(end) * 1000.0)
    return statistics.median(samples[0]), statistics.median(samples[1]), new_peak


def _select_transport(layer, meta, native, shared, deadline):
    """Choose a weight transport once, then qualify that path on every layer."""
    import torch

    device = layer.w13_weight.device
    available = native.available_transports(device)
    _WORKER_METRICS["mdk_available_transports"] = list(available)
    if "bulk" not in available:
        detail = native.build_error(device, "bulk")
        _WORKER_METRICS["mdk_transport_reason"] = (
            f"ordinary selected, bulk unavailable: {detail}"
        )
        return "ordinary"
    ordinary, bulk = copy.copy(meta), copy.copy(meta)
    ordinary._mdk_transport, bulk._mdk_transport = "ordinary", "bulk"
    totals = [0.0, 0.0]
    for n, hot in ((8, False), (32, True), (128, False)):
        if time.monotonic() >= deadline:
            raise TimeoutError("decode transport selection deadline")
        x, scores, gids = shared.inputs(layer, n, 5123, hot=hot)
        gids[0, 0] = layer.local_expert_offset
        ids = shared.local_ids(layer, gids)
        expected = native.evaluate(layer, ordinary, x, ids)
        actual = native.evaluate(layer, bulk, x, ids)
        if not torch.equal(expected[ids >= 0], actual[ids >= 0]):
            raise ValueError(
                "bulk and ordinary decode transports disagree on valid rows"
            )

        def run(meta, x=x, scores=scores, gids=gids):
            mapped = shared.local_ids(layer, gids)
            return shared.combine(
                layer, native.evaluate(layer, meta, x, mapped), mapped, scores
            )

        ordinary_us, bulk_us, _ = _measure_pair(
            partial(run, ordinary), partial(run, bulk), device
        )
        _WORKER_METRICS[f"mdk_transport_bench_{n}_{int(hot)}"] = {
            "ordinary_us": ordinary_us,
            "bulk_us": bulk_us,
        }
        totals[0] += ordinary_us
        totals[1] += bulk_us
    _WORKER_METRICS["mdk_transport_reason"] = (
        "lower summed cache-evicted graph medians with identical valid outputs"
    )
    return "bulk" if totals[1] < totals[0] else "ordinary"


def _reference_check(layer, shared, x, scores, gids, ids, actual, graph):
    """Shared slot/combine envelope and deterministic graph replay check."""
    import torch

    a, _ = layer._marlin_expert_outputs(x, scores, gids, reference_block_size=16)
    b, _ = layer._marlin_expert_outputs(x, scores, gids, reference_block_size=64)
    ok, maximum = shared.noise_check(actual, a, b, ids >= 0)
    if not ok:
        return False, maximum, "expert outputs exceed paired Marlin noise"
    combined = shared.combine(layer, actual, ids, scores)
    ca, cb = (
        shared.combine(layer, a, ids, scores),
        shared.combine(layer, b, ids, scores),
    )
    ok, diff = shared.noise_check(
        combined[:, None],
        ca[:, None],
        cb[:, None],
        torch.ones((x.shape[0], 1), device=x.device, dtype=torch.bool),
    )
    maximum = max(maximum, diff)
    if not ok:
        return False, maximum, "combine exceeds paired Marlin noise"
    saved = actual.clone()
    graph.replay()
    if not torch.equal(saved[ids >= 0], actual[ids >= 0]):
        return False, maximum, "decode output is nondeterministic"
    _sample_device_memory(x.device)
    return True, maximum, "passed"


def _split_check(layer, meta, native, shared, n, seed, expert_offset=0):
    """Qualify changed reduction order against two stock Marlin tilings."""
    import torch

    x, scores, gids = shared.inputs(layer, n, seed)
    routes = torch.arange(n * 8, device=x.device).view(n, 8) + expert_offset
    gids.copy_((routes % layer.num_local_experts + layer.local_expert_offset).int())
    ids = shared.local_ids(layer, gids)
    native.evaluate(layer, meta, x, ids)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = native.evaluate(layer, meta, x, ids)
    graph.replay()
    ok, maximum, _ = _reference_check(
        layer, shared, x, scores, gids, ids, actual, graph
    )
    return ok, maximum


def _native_benchmark(layer, meta, native, shared, x, scores, gids):
    def run():
        ids = shared.local_ids(layer, gids)
        return shared.combine(layer, native.evaluate(layer, meta, x, ids), ids, scores)

    return run


def _benchmark_functions(layer, meta, native, shared, x, scores, gids, block):
    def stock():
        out, ids = layer._marlin_expert_outputs(
            x, scores, gids, reference_block_size=block
        )
        return shared.combine(layer, out, ids, scores)

    return stock, _native_benchmark(layer, meta, native, shared, x, scores, gids)


def _qualify_split(layers, native, shared, deadline):
    """Optional sparse algorithm; a numerical or speed rejection retains base."""
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import _marlin_moe_block_size_m
    from sglang.srt.runtime_context import get_exec

    first, base = layers[0]
    device = first.w13_weight.device
    accepted, maximum = [], 0.0
    if not native.available_split(device):
        detail = native.build_error(device, "split")
        _WORKER_METRICS["mdk_split_reason"] = f"split unavailable, retained base: {detail}"
        return accepted, maximum
    if any(
        l.hidden_size % 128 or l.intermediate_size_per_partition % 128
        for l, _ in layers
    ):
        _WORKER_METRICS["mdk_split_reason"] = (
            "split requires K divisible by 128; retained base"
        )
        return accepted, maximum
    for bucket_id in (0, 1):
        if time.monotonic() >= deadline - 5:
            _WORKER_METRICS["mdk_split_reason"] = (
                "optional split deadline; retained fully qualified choices"
            )
            return accepted, maximum
        lo, hi = BUCKETS[bucket_id]
        split = copy.copy(base)
        split._mdk_split_k = True
        faster = True
        for n in sorted({lo, hi}):
            for hot in (False, True):
                if time.monotonic() >= deadline - 5:
                    _WORKER_METRICS["mdk_split_reason"] = (
                        "optional split deadline; retained fully qualified choices"
                    )
                    return accepted, maximum
                x, scores, gids = shared.inputs(first, n, 8717, hot=hot)
                gids[0, 0] = first.local_expert_offset
                block = _marlin_moe_block_size_m(
                    n,
                    8,
                    first.num_local_experts,
                    first.global_num_experts,
                    expert_parallel=first._expert_map is not None,
                    ep_aware=get_exec().moe.enable_muse_spark_ep_marlin_block_size,
                )

                stock, baseline = _benchmark_functions(
                    first, base, native, shared, x, scores, gids, block
                )
                split_run = _native_benchmark(
                    first, split, native, shared, x, scores, gids
                )
                stock_us, split_us, peak = _measure_pair(stock, split_run, device)
                base_us, split_again_us, _ = _measure_pair(baseline, split_run, device)
                _WORKER_METRICS[f"mdk_split_bench_{n}_{int(hot)}"] = {
                    "marlin_us": stock_us,
                    "split_us": split_us,
                    "base_us": base_us,
                    "split_paired_base_us": split_again_us,
                    "extra_bytes": peak,
                }
                if (
                    peak > 512 * 1024 * 1024
                    or split_us > 0.97 * stock_us
                    or split_again_us > 0.97 * base_us
                ):
                    faster = False
        if not faster:
            _WORKER_METRICS[f"mdk_split_bucket_{bucket_id}_reason"] = (
                "speed or memory rejected; retained base"
            )
            continue
        valid, bucket_maximum = True, 0.0
        for index, (layer, meta) in enumerate(layers):
            if time.monotonic() >= deadline - 5:
                _WORKER_METRICS["mdk_split_reason"] = (
                    "optional split deadline; retained fully qualified choices"
                )
                return accepted, maximum
            candidate = copy.copy(meta)
            candidate._mdk_split_k = True
            # Include a packed tiny case covering every real local expert, even
            # when only the one-token bucket is elected. Larger E cycles chunks.
            checks = {(n, 0) for n in (lo, hi)}
            checks.update((8, start) for start in range(0, layer.num_local_experts, 64))
            for n, expert_offset in sorted(checks):
                try:
                    ok, diff = _split_check(
                        layer, candidate, native, shared, n, 7391 + index, expert_offset
                    )
                except ValueError:
                    ok, diff = False, 0.0
                bucket_maximum = max(bucket_maximum, diff)
                if not ok:
                    valid = False
                    break
            if not valid:
                break
        _WORKER_METRICS[f"mdk_split_bucket_{bucket_id}_maxdiff"] = bucket_maximum
        if valid:
            accepted.append(bucket_id)
            maximum = max(maximum, bucket_maximum)
            _WORKER_METRICS[f"mdk_split_bucket_{bucket_id}_reason"] = (
                "passed speed and all-layer paired Marlin noise"
            )
        else:
            _WORKER_METRICS[f"mdk_split_bucket_{bucket_id}_reason"] = (
                "numerical rejection; retained base"
            )
    _WORKER_METRICS["mdk_split_reason"] = "optional split qualification completed"
    return accepted, maximum


def _worker():
    global _WORKER_MAXDIFF
    import torch
    from sglang.srt.layers.muse_spark import decode_native as native
    from sglang.srt.layers.muse_spark import moe_prefill_kernel as shared
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
        MuseSpark1xFp4Experts,
        _marlin_moe_block_size_m,
    )
    from sglang.srt.runtime_context import get_exec, publish

    fields, args = pickle.loads(sys.stdin.buffer.read())
    _sample_device_memory(fields[0]["w13_weight"].device)
    publish(args, role="scheduler")
    maximum, metrics = 0.0, _WORKER_METRICS
    qualified_tokens = set(range(len(BUCKETS)))
    deadline = time.monotonic() + STARTUP_SECONDS - 10
    native.prepare_native(fields[0]["w13_weight"].device)
    _sample_device_memory(fields[0]["w13_weight"].device)
    transport = "ordinary"
    prepared_layers = []
    for index, field in enumerate(fields):
        if time.monotonic() >= deadline:
            raise TimeoutError("decode qualification deadline")
        layer = SimpleNamespace(**field)
        layer._marlin_expert_outputs = MethodType(
            MuseSpark1xFp4Experts._marlin_expert_outputs, layer
        )
        torch.cuda.set_device(layer.w13_weight.device)
        meta = _metadata(layer)
        _sample_device_memory(layer.w13_weight.device)
        meta._mdk_calls = torch.zeros(
            (), dtype=torch.int64, device=layer.w13_weight.device
        )
        meta._mdk_split_k = False
        meta._mdk_split_buckets = ()
        if index == 0:
            transport = _select_transport(layer, meta, native, shared, deadline)
            metrics["mdk_transport"] = transport
        meta._mdk_transport = transport
        prepared_layers.append((layer, meta))
        # All layers see every real local expert, with interleaved remote slots.
        endpoints = sorted({n for bucket in BUCKETS for n in bucket})
        cases = (
            [(n, hot) for n in endpoints for hot in (False, True)]
            if index == 0
            else [(32, False)]
        )
        for n, hot in cases:
            if time.monotonic() >= deadline:
                raise TimeoutError("decode qualification deadline")
            x, scores, gids = shared.inputs(layer, n, 8717 + index, hot=hot)
            if n == 32:
                routes = torch.arange(n * 8, device=x.device).view(n, 8)
                gids.copy_(
                    (routes % layer.num_local_experts + layer.local_expert_offset).int()
                )
            # Ensure the tiny uniform cases include a local route.
            gids[0, 0] = layer.local_expert_offset
            ids = shared.local_ids(layer, gids)
            native.evaluate(layer, meta, x, ids)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = native.evaluate(layer, meta, x, ids)
            _sample_device_memory(x.device)
            for replay in range(2):
                if replay:
                    nx, nw, ni = shared.inputs(layer, n, 992 + index, hot=not hot)
                    ni[0, 0] = layer.local_expert_offset
                    x.copy_(nx)
                    scores.copy_(nw)
                    gids.copy_(ni)
                    ids.copy_(shared.local_ids(layer, ni))
                graph.replay()
                ok, diff, reason = _reference_check(
                    layer, shared, x, scores, gids, ids, actual, graph
                )
                maximum = max(maximum, diff)
                _WORKER_MAXDIFF = maximum
                if not ok:
                    return dict(
                        qualified=False,
                        reason=f"layer {index} T={n}: {reason}",
                        mdk_selftest_maxdiff=maximum,
                        **metrics,
                    )
            del graph
            if index == 0:
                nx, nw, ni = shared.inputs(layer, n, 8717, hot=hot)
                ni[0, 0] = layer.local_expert_offset
                x.copy_(nx)
                scores.copy_(nw)
                gids.copy_(ni)
                ids.copy_(shared.local_ids(layer, ni))
                block = _marlin_moe_block_size_m(
                    n,
                    8,
                    layer.num_local_experts,
                    layer.global_num_experts,
                    expert_parallel=layer._expert_map is not None,
                    ep_aware=get_exec().moe.enable_muse_spark_ep_marlin_block_size,
                )

                stock, candidate = _benchmark_functions(
                    layer, meta, native, shared, x, scores, gids, block
                )
                stock_us, new_us, peak = _measure_pair(stock, candidate, x.device)
                metrics[f"mdk_bench_{n}_{int(hot)}"] = {
                    "marlin_us": stock_us,
                    "native_us": new_us,
                    "extra_bytes": peak,
                }
                if peak > 512 * 1024 * 1024:
                    raise ValueError("decode scratch exceeds 512 MiB")
                if new_us > 0.97 * stock_us:
                    for bucket_id, (lo, hi) in enumerate(BUCKETS):
                        if n in (lo, hi):
                            qualified_tokens.discard(bucket_id)
        torch.cuda.empty_cache()
    base_tokens = sorted(qualified_tokens)
    split_tokens, split_maximum = _qualify_split(
        prepared_layers, native, shared, deadline
    )
    qualified_tokens.update(split_tokens)
    maximum = max(maximum, split_maximum)
    _WORKER_MAXDIFF = maximum
    return dict(
        qualified=bool(qualified_tokens),
        mdk_qualified_bucket_ids=sorted(qualified_tokens),
        mdk_base_bucket_ids=base_tokens,
        mdk_split_bucket_ids=split_tokens,
        reason="no geometric bucket beats Marlin by 3% at both endpoints and routing cases"
        if not qualified_tokens
        else "passed",
        mdk_selftest_maxdiff=maximum,
        **metrics,
    )


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--parent-free-bytes", type=int, required=True)
    cli = parser.parse_args()
    # Select the rank's ordinal before CUDA IPC unpickling can initialize CUDA.
    torch.cuda.set_device(cli.device)
    _PARENT_DEVICE_FREE = cli.parent_free_bytes
    with torch.inference_mode():
        try:
            result = _worker()
        except Exception as exc:  # noqa: BLE001 - report isolated worker failure
            result = dict(
                qualified=False,
                reason=f"{type(exc).__name__}: {exc}"[:600],
                mdk_selftest_maxdiff=_WORKER_MAXDIFF,
                **_WORKER_METRICS,
            )
        print("MDK_RESULT " + json.dumps(result, allow_nan=False), flush=True)
