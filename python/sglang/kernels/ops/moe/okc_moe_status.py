# SPDX-License-Identifier: Apache-2.0
"""Load-only diagnostics. No tensor reads, collectives, or forward hooks."""

import logging
from collections import Counter

logger = logging.getLogger(__name__)
BUILD_EVENTS = []
MODULE_REUSES = 0
STOCK_PRIME_SECONDS = 0.0
M2_FALLBACK = None


def begin_load(layers, rank):
    # Count the actual model, not a checkpoint-specific number of layers.
    report = {"rank": rank, "total": len(layers), "seen": set(),
              "backends": Counter(), "fallbacks": Counter(), "modes": Counter()}
    for layer in layers:
        object.__setattr__(layer, "_okc_load_report", report)


def finish_layer(layer):
    """Called only after successful quantization postprocessing, once per layer."""
    report = getattr(layer, "_okc_load_report", None)
    if report is None or id(layer) in report["seen"]:
        return
    report["seen"].add(id(layer))
    bank = getattr(layer, "_okc_bank", None)
    if bank is not None:
        backend = "M1-persistent+M2-grouped" if bank["prefill"] else "M1-persistent+M1-grouped"
        if bank["prefill"]:
            report["modes"].update(getattr(layer, "_okc_load_modes", ()))
        elif M2_FALLBACK is not None:
            report["fallbacks"]["M2->M1:" + M2_FALLBACK] += 1
        else:
            report["fallbacks"]["M2-disabled-by-config"] += 1
    else:
        backend = "stock-" + layer.moe_runner_backend.value
        report["fallbacks"][getattr(layer, "_okc_load_reason", "native-not-applicable-to-backend")] += 1
    report["backends"][backend] += 1
    if len(report["seen"]) != report["total"]:
        return
    enabled = sum(n for name, n in report["backends"].items() if name.startswith("M1-"))
    logger.info(
        "Muse expert load: tp_rank=%d enabled_layers=%d/%d backends=%s "
        "fallbacks=%s modes=%s process_jit_wall_s=%.3f process_stock_prime_s=%.3f "
        "process_module_cache_hits=%d process_m2_fallback=%s builds=%s "
        "runtime_stock_escape=unsupported_tensor_or_post_norm_contract (not observed at load)",
        report["rank"], enabled, report["total"], dict(report["backends"]),
        dict(report["fallbacks"]), dict(report["modes"]),
        sum(event["wall_s"] for event in BUILD_EVENTS), STOCK_PRIME_SECONDS,
        MODULE_REUSES, M2_FALLBACK, BUILD_EVENTS,
    )
