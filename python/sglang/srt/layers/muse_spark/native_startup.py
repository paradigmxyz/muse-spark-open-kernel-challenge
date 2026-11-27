"""Agree on optional startup work before entering its TP collectives."""

import logging
import time
from contextlib import ExitStack
from importlib import import_module


def _vote(value):
    import torch.distributed as dist
    from sglang.srt.distributed import get_tp_group

    tp = get_tp_group()
    if tp.world_size == 1:
        return [value]
    votes = [None] * tp.world_size
    dist.all_gather_object(votes, value, group=tp.cpu_group)
    return votes


def run_graph_diagnostic(scheduler, module, entrypoint, device_module, stream):
    with ExitStack() as stack:
        error = ""
        try:
            run = getattr(import_module("." + module, __package__), entrypoint)
            stack.enter_context(device_module.stream(stream))
        except Exception as exc:  # noqa: BLE001 - optional work must reach the TP ballot
            error = f"{type(exc).__name__}: {exc}"[:180]
        try:
            errors = _vote(error)
        except Exception as exc:  # noqa: BLE001 - optional work must reach the TP ballot
            errors = [f"TP vote failed: {exc}"]
        if any(errors):
            logging.getLogger(__name__).warning("Muse %s skipped: %s", module, errors)
            return
        run(scheduler)


def prepare_native_gates(runner, moe):
    # The launcher supplies the same ServerArgs to the target TP group. Preserve
    # the zero-collective path for default-off and skip the separate draft model.
    specs = (
        ("mdk", "decode_gate", (moe.enable_muse_spark_moe_decode_kernel,)),
        ("rsk", "router_splitk_gate", (moe.enable_muse_spark_router_splitk,)),
        (
            "mpk",
            "prefill_gate",
            (
                moe.enable_muse_spark_moe_prefill_kernel,
                moe.muse_spark_moe_prefill_kernel_bench,
            ),
        ),
    )
    local, functions = {}, {}
    for key, module, flags in specs:
        if not any(flags):
            continue
        error = ""
        try:
            # All three gates use the ballot helpers from prefill_gate.
            import_module(".prefill_gate", __package__)
            functions[key] = import_module("." + module, __package__).prepare
        except Exception as exc:  # noqa: BLE001 - optional work must reach the TP ballot
            error = f"{type(exc).__name__}: {exc}"[:180]
        local[key] = (flags, error)
    try:
        peers = _vote(local)
    except Exception as exc:  # noqa: BLE001 - optional work must reach the TP ballot
        reason = f"native import TP vote failed: {exc}"[:300]
        peers = [{k: (flags, reason) for k, (flags, _) in local.items()}]
    for key, _, flags in specs:
        if not any(key in peer for peer in peers):
            continue
        reason = next(
            (
                f"rank {rank}: {peer[key][1]}"
                for rank, peer in enumerate(peers)
                if key in peer and peer[key][1]
            ),
            "",
        )
        if not reason and any(peer.get(key, (None,))[0] != flags for peer in peers):
            reason = "inconsistent startup flags across TP ranks"
        if reason:
            status = {
                f"{key}_active": False,
                f"{key}_reason": reason,
                f"{key}_selftest_maxdiff": None,
            }
            if key in ("mdk", "mpk"):
                status[f"{key}_calls"] = 0
            if key == "mpk":
                status["mpk_scratch_bytes"] = 0
            setattr(runner.model, f"_{key}_status", status)
            logging.getLogger(__name__).warning("Muse %s disabled: %s", key, reason)
            continue
        started = time.monotonic()
        # Each gate catches rank-local work failures before its next vote.
        functions[key](runner, *(flags if key == "mpk" else ()))
        status = getattr(runner.model, f"_{key}_status")
        status[f"{key}_prepare_seconds"] = round(time.monotonic() - started, 3)
