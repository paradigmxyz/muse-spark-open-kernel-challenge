"""Bounded CUDA-IPC router qualification in an expendable CUDA context."""

import argparse
import json
import pickle
import subprocess
import sys
import time
from types import MethodType, SimpleNamespace


def isolated(layers, args, timeout):
    from multiprocessing.reduction import ForkingPickler

    import torch
    import torch.multiprocessing

    device = layers[0].gate.weight.device
    torch.cuda.synchronize(device)
    fields = [
        {
            "gate": layer.gate,
            "top_k": layer.top_k,
            "route_scale": layer.route_scale,
            "router_multiplier": layer.router_multiplier,
            "route_eps": layer.route_eps,
        }
        for layer in layers
    ]
    settings = {
        "precision": torch.get_float32_matmul_precision(),
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "bf16_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    }
    try:
        payload = bytes(ForkingPickler.dumps((fields, args, settings)))
    except Exception as exc:
        raise RuntimeError(f"router CUDA IPC unavailable: {exc}") from exc
    # subprocess.run kills and waits for an expired child. Parent keeps CUDA
    # weights alive through the entire run, including error/timeout teardown.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            __name__,
            "--device",
            str(device.index),
            "--seconds",
            str(timeout),
        ],
        input=payload,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"router qualification child rc={result.returncode}: "
            + result.stderr[-600:].decode(errors="replace")
        )
    from .router_splitk_gate import Evidence

    for line in reversed(result.stdout.splitlines()):
        if line.startswith(b"RSK_RESULT "):
            record = json.loads(line[len(b"RSK_RESULT ") :])
            evidence = Evidence(
                maximum=record["maximum"],
                mismatch=record["mismatch"],
                error=record["error"],
            )
            evidence.modes = {(p, m): mode for p, m, mode in record["modes"]}
            evidence.rejected = {(p, m): reason for p, m, reason in record["rejected"]}
            return evidence
    raise RuntimeError("router qualification child returned no result")


def worker(seconds):
    import torch
    from sglang.srt.models.muse_spark import ROUTER_GEMM_MAX_TOKENS, MuseSpark1xMoE
    from sglang.srt.runtime_context import publish

    from .router_splitk_gate import Evidence, _qualify

    started = time.monotonic()
    fields, args, settings = pickle.loads(sys.stdin.buffer.read())
    publish(args, role="scheduler")
    torch.set_float32_matmul_precision(settings["precision"])
    torch.backends.cuda.matmul.allow_tf32 = settings["tf32"]
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = settings[
        "bf16_reduction"
    ]
    if torch.get_float32_matmul_precision() != settings["precision"]:
        raise ValueError("cannot reproduce parent float32 matmul precision")
    layers = [SimpleNamespace(**field) for field in fields]
    for layer in layers:
        layer._routing_op = MethodType(MuseSpark1xMoE._routing_op, layer)
    evidence = Evidence()
    try:
        device = layers[0].gate.weight.device
        with torch.cuda.device(device), torch.inference_mode():
            _qualify(
                layers,
                torch.cuda.get_device_capability(device) == (9, 0),
                ROUTER_GEMM_MAX_TOKENS,
                evidence,
                deadline=started + max(1, seconds - 5),
                verify_width=getattr(args, "speculative_num_draft_tokens", None),
            )
            torch.cuda.synchronize(device)
    except Exception as exc:  # noqa: BLE001 - disposable CUDA context
        evidence.error = f"{type(exc).__name__}: {exc}"[:600]
    return {
        "maximum": evidence.maximum,
        "mismatch": evidence.mismatch,
        "error": evidence.error,
        "modes": [[*key, mode] for key, mode in evidence.modes.items()],
        "rejected": [[*key, reason] for key, reason in evidence.rejected.items()],
    }


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    cli = parser.parse_args()
    # Select rank-local device before unpickling any IPC tensor.
    torch.cuda.set_device(cli.device)
    print("RSK_RESULT " + json.dumps(worker(cli.seconds), allow_nan=False), flush=True)
