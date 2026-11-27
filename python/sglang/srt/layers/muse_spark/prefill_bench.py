"""Disposable real-weight qualification and report-only prefill timing worker."""

import argparse
import gc
import json
import pickle
import statistics
import subprocess
import sys
import time
from types import MethodType, SimpleNamespace

TIMEOUT_SECONDS = 120


def _fields(layer):
    layer.set_post_expert_norm(layer.post_expert_norm)
    names = [
        p + s
        for p in ("w13", "w2")
        for s in ("_weight", "_weight_scale", "_weight_scale_2")
    ]
    fields = {name: getattr(layer, name).detach() for name in names}
    for name in (
        "_expert_map",
        "top_k",
        "global_num_experts",
        "num_local_experts",
        "local_expert_offset",
        "hidden_size",
        "intermediate_size_per_partition",
        "params_dtype",
        "_post_expert_norm_weight",
        "_post_expert_norm_eps",
        "_post_expert_norm_weight_first",
    ):
        fields[name] = getattr(layer, name)
    fields["_nvfp4_dequant"] = getattr(layer, "_nvfp4_dequant", None)
    return fields


def run_isolated(layer, server_args, *, qualify=False, timeout=TIMEOUT_SECONDS):
    from multiprocessing.reduction import ForkingPickler

    import torch
    import torch.multiprocessing  # registers CUDA IPC tensor reducers

    layers = layer if isinstance(layer, list) else [layer]
    device = layers[0].w13_weight.device
    torch.cuda.synchronize(device)
    baseline, _ = torch.cuda.mem_get_info(device)
    try:
        payload = bytes(
            ForkingPickler.dumps(([_fields(l) for l in layers], server_args))
        )
    except Exception as exc:
        raise RuntimeError(
            "prefill CUDA IPC unavailable; check expandable_segments or "
            f"memory-saver allocation settings: {exc}"
        ) from exc
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            __name__,
            "--device",
            str(device.index),
            "--parent-free-bytes",
            str(baseline),
            "--qualify",
            str(int(qualify)),
        ],
        input=payload,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"prefill worker rc={result.returncode}: "
            + result.stderr[-600:].decode(errors="replace")
        )
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(b"MPK_RESULT "):
            return json.loads(line[len(b"MPK_RESULT ") :])
    raise RuntimeError("prefill worker returned no result")


def _measure(fn):
    import torch

    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    # Free eager buffers before allocating a second full 16K graph pool.
    torch.cuda.empty_cache()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    graph.replay()
    elapsed = []
    for _ in range(5):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        elapsed.append(start.elapsed_time(end) * 1000.0)
    return (
        statistics.median(elapsed),
        output.clone(),
        torch.cuda.max_memory_allocated() - baseline,
    )


def _full_combined_check(layer, mpk, x, scores, gids, output):
    """Check every combined row without overlapping full slot workspaces."""
    import torch

    references = []
    for block in (16, 64):
        slots, ids = layer._marlin_expert_outputs(
            x, scores, gids, reference_block_size=block
        )
        references.append(mpk.combine(layer, slots, ids, scores))
        del slots, ids
        gc.collect()
        torch.cuda.empty_cache()
    maximum, passed = 0.0, True
    for actual, a, b in zip(
        output.split(128), references[0].split(128), references[1].split(128)
    ):
        ok, diff = mpk.noise_check(
            actual[:, None],
            a[:, None],
            b[:, None],
            torch.ones((actual.shape[0], 1), device=x.device, dtype=torch.bool),
        )
        passed &= ok
        maximum = max(maximum, diff)
    return passed, maximum


def _worker(cli, results):
    import torch
    from sglang.srt.layers.muse_spark import moe_prefill_kernel as mpk
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
        MuseSpark1xFp4Experts,
        _marlin_moe_block_size_m,
    )
    from sglang.srt.runtime_context import get_exec, publish

    fields, args = pickle.loads(sys.stdin.buffer.read())
    publish(args, role="scheduler")
    deadline = time.monotonic() + TIMEOUT_SECONDS - 15
    device = fields[0]["w13_weight"].device
    mpk.prepare_native(device)
    maximum, shapes = 0.0, {}
    minimum_free = cli.parent_free_bytes
    for index, field in enumerate(fields):
        if time.monotonic() >= deadline:
            raise TimeoutError("prefill qualification deadline")
        layer = SimpleNamespace(**field)
        layer._marlin_expert_outputs = MethodType(
            MuseSpark1xFp4Experts._marlin_expert_outputs, layer
        )
        meta = mpk.prepare_layer(layer)
        if cli.qualify:
            ok, diff = mpk.qualify(layer, meta, capture=False)
            maximum = max(maximum, diff)
            if not ok:
                raise ValueError(
                    f"real-weight layer {index} exceeds paired Marlin noise"
                )
        if index:
            continue
        for n in mpk.QUALIFICATION_TOKENS:
            if time.monotonic() >= deadline:
                raise TimeoutError("prefill qualification deadline")
            try:
                mpk.check_memory(layer, n)
            except MemoryError as exc:
                shapes[n] = False
                results[f"mpk_bench_{n}_reason"] = str(exc)
                continue
            if cli.qualify:
                ok, diff = mpk.qualify(layer, meta, capture=True, tokens=n)
                maximum = max(maximum, diff)
                if not ok:
                    raise ValueError(f"T={n} real outputs exceed paired Marlin noise")
                gc.collect()
                torch.cuda.empty_cache()
            competitive = True
            for hot in (False, True):
                if time.monotonic() >= deadline:
                    raise TimeoutError("prefill timing deadline")
                x, scores, gids = mpk.inputs(layer, n, 986, hot=hot)
                block = _marlin_moe_block_size_m(
                    n,
                    layer.top_k,
                    layer.num_local_experts,
                    layer.global_num_experts,
                    expert_parallel=layer._expert_map is not None,
                    ep_aware=get_exec().moe.enable_muse_spark_ep_marlin_block_size,
                )

                def stock(layer=layer, x=x, scores=scores, gids=gids, block=block):
                    output, ids = layer._marlin_expert_outputs(
                        x, scores, gids, reference_block_size=block
                    )
                    return mpk.combine(layer, output, ids, scores)

                def candidate(layer=layer, meta=meta, x=x, scores=scores, gids=gids):
                    ids = mpk.local_ids(layer, gids)
                    return mpk.combine(
                        layer, mpk.evaluate(layer, meta, x, ids), ids, scores
                    )

                stock_us, stock_output, stock_peak = _measure(stock)
                del stock_output
                gc.collect()
                torch.cuda.empty_cache()
                new_us, output, new_peak = _measure(candidate)
                gc.collect()
                torch.cuda.empty_cache()
                passed, difference = _full_combined_check(
                    layer, mpk, x, scores, gids, output
                )
                maximum = max(maximum, difference)
                results["mpk_selftest_maxdiff"] = maximum
                key = f"mpk_bench_{n}_{int(hot)}_"
                results.update(
                    {
                        key + "marlin_us": stock_us,
                        key + "new_us": new_us,
                        key + "maxdiff": difference,
                        key + "marlin_tensor_peak_bytes": stock_peak,
                        key + "native_tensor_peak_bytes": new_peak,
                    }
                )
                if not hot:
                    results.update(
                        {
                            f"mpk_bench_{n}_marlin_us": stock_us,
                            f"mpk_bench_{n}_new_us": new_us,
                            f"mpk_bench_{n}_maxdiff": difference,
                        }
                    )
                if cli.qualify and not passed:
                    raise ValueError(
                        f"T={n} hot={hot}: full combined output exceeds paired Marlin noise"
                    )
                competitive &= new_us <= 0.97 * stock_us and new_peak <= stock_peak + (
                    256 << 20
                )
                free, _ = torch.cuda.mem_get_info(device)
                minimum_free = min(minimum_free, free)
                results["mpk_device_free_delta_sampled_bytes"] = max(
                    0, cli.parent_free_bytes - minimum_free
                )
                results["mpk_memory_observation"] = (
                    "sampled device free delta incl child context/other users; not an exact physical peak"
                )
                del output
                gc.collect()
                torch.cuda.empty_cache()
            shapes[n] = competitive
        if cli.qualify and not any(shapes.values()):
            break
    passed_sizes = sorted(n for n, passed in shapes.items() if passed)
    results.update(
        qualified=bool(passed_sizes) and bool(cli.qualify),
        passed_sizes=passed_sizes,
        mpk_selftest_maxdiff=maximum,
        reason="passed"
        if passed_sizes
        else "no memory-qualified shape beats Marlin by 3% for both routing cases",
    )
    return results


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--parent-free-bytes", type=int, required=True)
    parser.add_argument("--qualify", type=int, choices=(0, 1), required=True)
    cli = parser.parse_args()
    torch.cuda.set_device(cli.device)  # before unpickling CUDA IPC handles
    results = {}
    with torch.inference_mode():
        try:
            _worker(cli, results)
        except Exception as exc:  # noqa: BLE001 - optional child must fail closed
            results.update(qualified=False, reason=f"{type(exc).__name__}: {exc}"[:600])
    print("MPK_RESULT " + json.dumps(results, allow_nan=False), flush=True)
