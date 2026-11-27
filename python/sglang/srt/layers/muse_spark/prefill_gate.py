"""One startup protocol. Native compilation and test failures participate in each TP vote."""

import logging
import time


def ballot(local, gather):
    try:
        votes = gather(local)
        failures = [
            f"rank {rank}: {reason}" for rank, (reason, _) in enumerate(votes) if reason
        ]
        maximum = max((v for _, v in votes if v is not None), default=None)
        return "; ".join(failures)[:450], maximum
    except Exception as exc:  # noqa: BLE001 - optional protocol must fail closed
        return f"TP vote failed: {exc}"[:450], None


def _gather(local):
    import torch.distributed as dist
    from sglang.srt.distributed import get_tp_group

    group = get_tp_group()
    if group.world_size == 1:
        return [local]
    votes = [None] * group.world_size
    dist.all_gather_object(votes, local, group=group.cpu_group)
    return votes


def prepare(runner, serve, bench):
    state = {
        "mpk_active": False,
        "mpk_reason": "preparing",
        "mpk_calls": 0,
        "mpk_selftest_maxdiff": None,
        "mpk_scratch_bytes": 0,
    }
    runner.model._mpk_status = state
    runner.model._mpk_calls = None
    error, maximum = "", None
    started = time.monotonic()
    try:
        import torch
        from sglang.srt.distributed import get_tp_group
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
            MuseSpark1xFp4Experts,
        )

        layers = [
            layer
            for layer in runner.model.modules()
            if isinstance(layer, MuseSpark1xFp4Experts) and layer.use_marlin
        ]
        for layer in layers:
            layer._mpk_meta = None
        if not layers or torch.cuda.get_device_capability(
            layers[0].w13_weight.device
        ) != (9, 0):
            raise ValueError("requires Muse NVFP4 Marlin experts on SM90")
        if any(l.params_dtype != torch.bfloat16 or l.top_k != 8 for l in layers):
            raise ValueError("requires BF16 top-8 experts")
        if any(l.w13_weight.device != layers[0].w13_weight.device for l in layers):
            raise ValueError("prefill expert layers must use one CUDA device")
        leader = get_tp_group().rank_in_group == 0
    except Exception as exc:  # noqa: BLE001 - optional protocol must fail closed
        error = str(exc) or type(exc).__name__

    error, _ = ballot((error, None), _gather)
    if error:
        state["mpk_reason"] = error
        logging.getLogger(__name__).warning(
            "Muse prefill kernel unavailable: %s", error
        )
        return

    prepared = []
    sizes = []
    try:
        from sglang.srt.layers.muse_spark import moe_prefill_kernel as mpk
        from sglang.srt.layers.muse_spark.prefill_bench import run_isolated

        device = layers[0].w13_weight.device
        state["mpk_scratch_bytes"] = max(
            mpk.scratch_bytes(mpk.MAX_TOKENS, l.top_k, l.num_local_experts)
            for l in layers
        )
        state["mpk_working_bytes_max"] = max(
            mpk.working_bytes(l, mpk.MAX_TOKENS) for l in layers
        )
        if serve:
            # All risky native GEMMs and graph tests use the real weights in a
            # disposable CUDA IPC context. Parent compilation launches no GEMM.
            result = run_isolated(layers, runner.server_args, qualify=True)
            state.update(result)
            maximum = result.get("mpk_selftest_maxdiff")
            if not result.get("qualified", False):
                raise ValueError(result.get("reason", "isolated qualification failed"))
            sizes = result["passed_sizes"]
            if not sizes or not set(sizes).issubset(mpk.QUALIFICATION_TOKENS):
                raise ValueError("invalid prefill qualification shapes")
            mpk.prepare_native(device)
            calls = torch.zeros((), dtype=torch.int64, device=device)
            with torch.inference_mode():
                for layer in layers:
                    if time.monotonic() - started > 120:
                        raise TimeoutError("qualification exceeded 120 seconds")
                    meta = mpk.prepare_layer(layer)
                    prepared.append((layer, meta))
                mpk.warm_routes(device, layers, sizes)
            if time.monotonic() - started > 120:
                raise TimeoutError("prefill parent routing warmup exceeded 120 seconds")
            torch.cuda.empty_cache()
            if bench:
                state["mpk_bench_reason"] = "shared isolated qualification timings"
        elif bench and leader:
            # Report failure never changes independently qualified serving.
            try:
                state.update(run_isolated(layers[0], runner.server_args))
                state["mpk_bench_reason"] = state.get("reason", "completed")
            except Exception as exc:  # noqa: BLE001 - benchmark is report only
                state["mpk_bench_reason"] = f"{type(exc).__name__}: {exc}"[:600]
    except Exception as exc:  # noqa: BLE001 - optional protocol must fail closed
        error = f"{type(exc).__name__}: {exc}"

    error, maximum = ballot((error, maximum), _gather)
    state["mpk_selftest_maxdiff"] = maximum
    if serve and not error:
        try:
            for vote in _gather(sizes):
                sizes = sorted(set(sizes).intersection(vote))
            if not sizes:
                error = "no prefill shape passed on every TP rank"
        except Exception as exc:  # noqa: BLE001 - optional protocol must fail closed
            error = f"prefill shape vote failed: {exc}"[:600]
    state["mpk_prepare_seconds"] = round(time.monotonic() - started, 3)
    state.pop("qualified", None)
    state.pop("reason", None)
    state.pop("passed_sizes", None)
    if error:
        state["mpk_reason"] = error
        logging.getLogger(__name__).warning("Muse prefill kernel disabled: %s", error)
        return
    if serve:
        for layer, meta in prepared:
            meta._mpk_graph_tokens = frozenset(sizes)
            layer._mpk_meta = meta
            layer._mpk_calls = calls
        runner.model._mpk_calls = calls
        state["mpk_graph_tokens"] = sizes
    state.update(mpk_active=serve, mpk_reason="passed" if serve else "report only")
